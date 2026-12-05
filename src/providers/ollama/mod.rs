//! Ollama Cloud, reached through its Anthropic-compatible Messages API with
//! an API key.
//!
//! The request goes upstream untranslated, under the model name Ollama
//! Cloud knows. A stream comes back through the observed Messages
//! pass-through: the client gets the upstream bytes unchanged, the traffic
//! capture records the events without the key, and a stream that ends
//! without `message_stop` ends in an `error` event and is recorded as
//! failed. The model list is read live from `/api/tags`.

mod catalog;
mod client;
pub mod config;
mod errors;
mod request;

use std::{
    collections::HashMap,
    sync::{Arc, Mutex, MutexGuard, OnceLock},
};

use async_trait::async_trait;
use axum::{
    Json,
    body::Body,
    http::{HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};
use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use serde_json::{Map, Value, json};

use crate::{
    anthropic::schema::{CountTokensResponse, MessagesRequest},
    provider::{CliHandlers, Provider, RequestContext},
    providers::{
        codex::native::NativeResponseOutcome,
        kimi::count_tokens,
        opencode::{
            chat::{
                ReceivePolicy, RedactedWiring, Sanitizer, StreamLabels, StreamWiring,
                TerminalPolicy, redact_every_string,
            },
            messages,
        },
        vertex::sanitize::redact_secrets,
    },
    registry::normalize_incoming_model,
};

pub(crate) use self::request::MODEL_PREFIX;
use self::{
    catalog::CatalogCache,
    client::{BodyError, Timings},
    config::{ConfigError, OllamaApiKey, OllamaSettings, SETTINGS_ENV, resolve_ollama_config},
    errors::{Hints, KEY_PAGE, KEY_SETTINGS, OllamaError},
};

/// Names in the stream's error event and traffic-capture files:
/// `Ollama Cloud Messages stream is invalid`,
/// `060-ollama-messages-stream-error` and
/// `061-ollama-messages-stream-summary`.
const STREAM_LABELS: StreamLabels = StreamLabels {
    provider: "Ollama Cloud",
    capture_stem: "ollama",
};

/// The text the monitor records for a stream that failed: the message of
/// the `error` event the pass-through ends such a stream with.
const STREAM_FAILURE: &str = "Ollama Cloud Messages stream is invalid";

/// What `ollama auth` answers while the provider is turned off.
pub const DISABLED_MESSAGE: &str = "Ollama Cloud is turned off by CCP_OLLAMA_ENABLED or ollama.enabled in config.json; set CCP_OLLAMA_ENABLED=1 to turn it on";

/// The Ollama Cloud provider. Invalid settings are kept, so a listing and a
/// request name the setting instead of the provider vanishing.
pub struct OllamaProvider {
    settings: Result<OllamaSettings, ConfigError>,
    /// Built on the first request that needs it: building loads the system
    /// root certificates, which every CLI command would otherwise pay for.
    client: OnceLock<Result<reqwest::Client, OllamaError>>,
    timings: Timings,
    catalog: Mutex<CatalogCache>,
}

impl OllamaProvider {
    /// The provider for this process's environment and `config.json`, or
    /// `None` when Ollama Cloud is turned off.
    pub fn configured() -> Option<Self> {
        load_settings().map(Self::with_settings)
    }

    /// The provider for `env`, a copy of the environment, and `file`, the
    /// `ollama` object of `config.json`, or `None` when they turn it off.
    /// Neither the process environment nor any file is read.
    pub fn from_settings(env: &HashMap<String, String>, file: Option<&Value>) -> Option<Self> {
        resolve_ollama_config(env, file).map(Self::with_settings)
    }

    /// The same provider with other deadlines.
    #[cfg(test)]
    fn with_timings(mut self, timings: Timings) -> Self {
        self.timings = timings;
        self
    }

    fn with_settings(settings: Result<OllamaSettings, ConfigError>) -> Self {
        Self {
            settings,
            client: OnceLock::new(),
            timings: Timings::default(),
            catalog: Mutex::new(CatalogCache::default()),
        }
    }

    fn client(&self, settings: &OllamaSettings) -> Result<&reqwest::Client, OllamaError> {
        self.client
            .get_or_init(|| client::build_client(&settings.base_url))
            .as_ref()
            .map_err(Clone::clone)
    }

    fn catalog(&self) -> MutexGuard<'_, CatalogCache> {
        // A poisoned lock only means another thread panicked while it held
        // the cache, whose fields are replaced whole.
        self.catalog
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Takes the configured key out of `text`; unchanged without a key.
    fn redact(&self, text: &str) -> String {
        match self.settings.as_ref().ok().and_then(|s| s.api_key.as_ref()) {
            Some(key) => redact_secrets(text, &[key.secret()]),
            None => text.to_string(),
        }
    }

    /// Answers one Messages request. `upstream_status` is set to the
    /// upstream's own status once its response headers arrive.
    async fn messages(
        &self,
        body: MessagesRequest,
        ctx: &RequestContext,
        upstream_status: &mut Option<StatusCode>,
    ) -> Result<Response, OllamaError> {
        let settings = self.settings.as_ref().map_err(errors::invalid_settings)?;
        let requested = normalize_incoming_model(body.model.as_deref().unwrap_or_default());
        let model = request::upstream_model(&requested)?;
        let key = settings.api_key.as_ref().ok_or_else(errors::missing_key)?;
        let redact = redactor(key);
        let client = self.client(settings)?;
        let prepared = request::prepare(&settings.base_url, key, &body, &model, ctx, &*redact)?;
        let stream = body.stream;
        drop(body);
        let hints = Hints {
            key_setting: key.source().setting(),
            requested_model: &requested,
        };
        let upstream = client::send(
            client
                .post(prepared.url)
                .headers(prepared.headers)
                .body(prepared.body),
            &self.timings,
            &settings.base_url,
            &hints,
            &*redact,
            upstream_status,
        )
        .await?;
        let event_stream = client::is_event_stream(upstream.headers());
        let retry_after = errors::plain_retry_after(upstream.headers(), &*redact);
        let body = client::idle_bounded(upstream.bytes_stream(), self.timings.idle);
        match (stream, event_stream) {
            (true, true) => Ok(stream_reply(body, ctx, redact)),
            // The body is not read: dropping it closes the connection.
            (false, true) => Err(errors::stream_unexpected()),
            (_, false) => buffered_reply(body, stream, ctx, &*redact, &hints, retry_after).await,
        }
    }

    /// Logs one line per Messages request: `status` is what the proxy
    /// answered, `upstreamStatus` what the upstream answered, present only
    /// when a response came back from it.
    fn log_request(
        &self,
        ctx: &RequestContext,
        model: &str,
        stream: bool,
        status: StatusCode,
        upstream_status: Option<StatusCode>,
        started: std::time::Instant,
    ) {
        let mut fields = Map::from_iter([
            ("reqId".to_string(), json!(self.redact(&ctx.req_id))),
            ("model".to_string(), json!(self.redact(model))),
            ("stream".to_string(), json!(stream)),
            ("status".to_string(), json!(status.as_u16())),
            ("ms".to_string(), json!(started.elapsed().as_millis())),
        ]);
        if let Some(upstream_status) = upstream_status {
            fields.insert(
                "upstreamStatus".to_string(),
                json!(upstream_status.as_u16()),
            );
        }
        crate::logging::create_logger("ollama").info("ollama_request", Some(fields));
    }
}

#[async_trait]
impl Provider for OllamaProvider {
    fn name(&self) -> &'static str {
        "ollama"
    }

    fn supported_models(&self) -> Vec<String> {
        self.catalog().models()
    }

    fn has_live_catalog(&self) -> bool {
        true
    }

    /// Reads the list again unless the last read is recent. Without a key
    /// nothing is read and nothing is reported.
    async fn refresh_models(&self) -> Result<Option<String>, String> {
        let settings = self.settings.as_ref().map_err(ToString::to_string)?;
        let Some(key) = settings.api_key.as_ref() else {
            return Ok(None);
        };
        if let Some(answer) = self.catalog().cached(tokio::time::Instant::now()) {
            return answer;
        }
        let read = match self.client(settings) {
            Ok(client) => catalog::fetch(client, &settings.base_url, key).await,
            Err(error) => Err(error.message),
        };
        self.catalog().record(read, tokio::time::Instant::now())
    }

    fn cli(&self) -> &'static dyn CliHandlers {
        &OllamaCli
    }

    async fn handle_messages(&self, body: MessagesRequest, ctx: RequestContext) -> Response {
        let started = std::time::Instant::now();
        let model = normalize_incoming_model(body.model.as_deref().unwrap_or_default());
        let stream = body.stream;
        let mut upstream_status = None;
        let response = match self.messages(body, &ctx, &mut upstream_status).await {
            Ok(response) => response,
            Err(error) => error
                .redacted(&|text: &str| self.redact(text))
                .into_response(),
        };
        self.log_request(
            &ctx,
            &model,
            stream,
            response.status(),
            upstream_status,
            started,
        );
        response
    }

    /// Ollama Cloud has no count_tokens endpoint, so the count is estimated
    /// here, with or without a key.
    async fn handle_count_tokens(&self, body: MessagesRequest, ctx: RequestContext) -> Response {
        if let Err(error) = &self.settings {
            return errors::invalid_settings(error).into_response();
        }
        let requested = normalize_incoming_model(body.model.as_deref().unwrap_or_default());
        let model = match request::upstream_model(&requested) {
            Ok(model) => model,
            Err(error) => {
                return error
                    .redacted(&|text: &str| self.redact(text))
                    .into_response();
            }
        };
        let input_tokens = count_tokens::count_tokens(&body);
        if let Some(monitor) = ctx.monitor.as_ref() {
            monitor.model_resolved(&ctx.req_id, self.redact(&model));
            monitor.usage_updated(&ctx.req_id, Some(input_tokens), None);
        }
        (StatusCode::OK, Json(CountTokensResponse { input_tokens })).into_response()
    }
}

/// The settings of this process: the Ollama variables of its environment
/// over the `ollama` object of `config.json`. `None` when Ollama Cloud is
/// turned off.
pub fn load_settings() -> Option<Result<OllamaSettings, ConfigError>> {
    let env: HashMap<String, String> = SETTINGS_ENV
        .into_iter()
        .filter_map(|name| {
            std::env::var(name)
                .ok()
                .map(|value| (name.to_string(), value))
        })
        .collect();
    let file = crate::config::ollama_file_config(&crate::paths::config_dir());
    resolve_ollama_config(&env, file.as_ref())
}

/// Takes `key` out of any text, verbatim or percent-encoded once.
fn redactor(key: &OllamaApiKey) -> Sanitizer {
    let secret = key.secret().to_string();
    Arc::new(move |text: &str| redact_secrets(text, &[secret.as_str()]))
}

/// The client's response to a stream read from `upstream`: its bytes passed
/// through as received up to the chunk that carries `message_stop`, the
/// events captured with `redact` applied, and the request recorded as
/// failed when the stream ends in the pass-through's own `error` event.
fn stream_reply<S, E>(upstream: S, ctx: &RequestContext, redact: Sanitizer) -> Response
where
    S: Stream<Item = Result<Bytes, E>> + Send + 'static,
    E: Send + 'static,
{
    let outcome = NativeResponseOutcome::default();
    let body = messages::stream_body_redacted(
        upstream,
        ctx.monitor.clone(),
        ctx.req_id.clone(),
        ctx.traffic.clone(),
        RedactedWiring {
            wiring: StreamWiring {
                labels: STREAM_LABELS,
                receive: ReceivePolicy {
                    terminal: TerminalPolicy::FinalAtMessageStop,
                    sanitize: Some(redact.clone()),
                },
            },
            redact,
        },
    );
    let mut response = sse_response(record_stream_failure(body, outcome.clone()));
    response.extensions_mut().insert(outcome);
    response
}

/// Records [`STREAM_FAILURE`] in `outcome` when a chunk of `body` is the
/// `error` event the pass-through ends a failed stream with, alone or after
/// the line break and empty line that close a cut frame. The pass-through
/// always sends that event as a chunk of its own. Upstream bytes are never
/// parsed here, so no upstream text reaches the monitor.
fn record_stream_failure(body: Body, outcome: NativeResponseOutcome) -> Body {
    let event = messages::invalid_stream_event(&STREAM_LABELS);
    let closed = Bytes::from([b"\n\n".as_slice(), &event].concat());
    Body::from_stream(body.into_data_stream().map(move |chunk| {
        if let Ok(bytes) = &chunk
            && (*bytes == event || *bytes == closed)
        {
            outcome.fail(STREAM_FAILURE.to_string());
        }
        chunk
    }))
}

/// Answers from a whole upstream body. A request without `stream` gets the
/// upstream JSON unchanged; an Anthropic error object becomes the error its
/// type names, with the upstream's `retry_after`, whatever was asked;
/// anything else answers a stream request with 502. The capture records the
/// upstream body and the answer with `redact` applied to every string.
async fn buffered_reply<S>(
    body: S,
    stream: bool,
    ctx: &RequestContext,
    redact: &(dyn Fn(&str) -> String + Send + Sync),
    hints: &Hints<'_>,
    retry_after: Option<HeaderValue>,
) -> Result<Response, OllamaError>
where
    S: Stream<Item = Result<Bytes, BodyError>>,
{
    let bytes = client::read_body(body).await?;
    let capture = |name: &str, value: &Value| {
        if let Some(traffic) = ctx.traffic.as_ref() {
            traffic.write_json(name, &redact_every_string(value, redact));
        }
    };
    let value = serde_json::from_slice::<Value>(&bytes).ok();
    if let Some(value) = value.as_ref() {
        capture("032-upstream-response-body", value);
    }
    match value {
        Some(value) if errors::is_error_body(&value) => {
            let error = errors::error_in_success_body(&value, retry_after, hints, redact);
            capture("051-downstream-response", &error.body());
            Err(error)
        }
        _ if stream => Err(errors::stream_expected()),
        None => Err(errors::not_json()),
        Some(value) => {
            capture("051-downstream-response", &value);
            if let Some(monitor) = ctx.monitor.as_ref() {
                monitor.usage_updated(
                    &ctx.req_id,
                    value.pointer("/usage/input_tokens").and_then(Value::as_u64),
                    value
                        .pointer("/usage/output_tokens")
                        .and_then(Value::as_u64),
                );
            }
            Ok((
                StatusCode::OK,
                [(header::CONTENT_TYPE, "application/json")],
                Bytes::from(bytes),
            )
                .into_response())
        }
    }
}

fn sse_response(body: Body) -> Response {
    (
        [
            (header::CONTENT_TYPE, "text/event-stream"),
            (header::CACHE_CONTROL, "no-cache"),
            (header::CONNECTION, "keep-alive"),
        ],
        body,
    )
        .into_response()
}

/// What `ollama auth status` prints for `resolved`, and the error it ends
/// with, if any. The key itself is never shown.
fn status_report(
    resolved: Option<Result<OllamaSettings, ConfigError>>,
) -> (Vec<String>, Option<String>) {
    match resolved {
        None => (Vec::new(), Some(DISABLED_MESSAGE.to_string())),
        Some(Err(error)) => (Vec::new(), Some(error.to_string())),
        Some(Ok(settings)) => {
            let mut lines = vec![format!(
                "API key configured: {}",
                settings.api_key.is_some()
            )];
            if let Some(key) = &settings.api_key {
                lines.push(format!("Source: {}", key.source().setting()));
            }
            lines.push(format!("Base URL: {}", settings.base_url));
            let failure = settings.api_key.is_none().then(errors::missing_key_message);
            (lines, failure)
        }
    }
}

/// What `ollama auth login` and `ollama auth device` answer.
fn login_message() -> String {
    format!(
        "Ollama Cloud uses an API key, not a login. Set {KEY_SETTINGS} to a key created at {KEY_PAGE}"
    )
}

/// What `ollama auth logout` answers.
const LOGOUT_MESSAGE: &str = "Ollama Cloud keeps no login to remove. To stop using the key, unset CCP_OLLAMA_API_KEY and OLLAMA_API_KEY and remove ollama.apiKey from config.json, or set CCP_OLLAMA_ENABLED=0";

struct OllamaCli;

impl CliHandlers for OllamaCli {
    fn login(&self) -> anyhow::Result<()> {
        anyhow::bail!("{}", login_message())
    }

    fn device(&self) -> anyhow::Result<()> {
        self.login()
    }

    fn status(&self) -> anyhow::Result<()> {
        let (lines, failure) = status_report(load_settings());
        for line in lines {
            println!("{line}");
        }
        match failure {
            Some(failure) => anyhow::bail!("{failure}"),
            None => Ok(()),
        }
    }

    fn logout(&self) -> anyhow::Result<()> {
        anyhow::bail!("{LOGOUT_MESSAGE}")
    }
}

#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;

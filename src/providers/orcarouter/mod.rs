//! OrcaRouter provider: Anthropic Messages passthrough to
//! `https://api.orcarouter.ai/v1/messages`, live catalog from `/v1/models`,
//! and API key + OAuth PKCE / device-code authentication.

pub mod auth;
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
    provider::{CliHandlers, Generation, GenerationBody, Provider, ProviderError, RequestContext},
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
    auth::{AuthStore, browser_login, device_login, logout_with, now_ms, status_report},
    catalog::CatalogCache,
    client::{BodyError, Timings},
    config::{
        ConfigError, OrcaRouterApiKey, OrcaRouterSettings, SETTINGS_ENV, resolve_orcarouter_config,
    },
    errors::{Hints, OrcaRouterError},
};

const STREAM_LABELS: StreamLabels = StreamLabels {
    provider: "OrcaRouter",
    capture_stem: "orcarouter",
};

const STREAM_FAILURE: &str = "OrcaRouter Messages stream is invalid";

/// What `orcarouter auth` answers while the provider is turned off.
pub const DISABLED_MESSAGE: &str = "OrcaRouter is turned off by CCP_ORCAROUTER_ENABLED or orcarouter.enabled in config.json; set CCP_ORCAROUTER_ENABLED=1 to turn it on";

/// The OrcaRouter provider. Invalid settings are kept so listings and requests
/// report the offending setting name instead of vanishing silently.
pub struct OrcaRouterProvider {
    settings: Result<OrcaRouterSettings, ConfigError>,
    store: AuthStore,
    client: OnceLock<Result<reqwest::Client, OrcaRouterError>>,
    timings: Timings,
    catalog: Mutex<CatalogCache>,
}

enum UpstreamReply {
    Stream {
        body: Body,
        outcome: NativeResponseOutcome,
        resolved_model: String,
    },
    Buffered(Response),
}

impl OrcaRouterProvider {
    /// The provider for this process's environment, `config.json`, and
    /// `orcarouter/auth.json`, or `None` when OrcaRouter is turned off.
    pub fn configured() -> Option<Self> {
        load_settings().map(|settings| Self::with_settings(settings, AuthStore::from_process_env()))
    }

    /// The provider for an explicit environment copy and `orcarouter` JSON
    /// block, with no credential file store (for isolated unit tests).
    pub fn from_settings(env: &HashMap<String, String>, file: Option<&Value>) -> Option<Self> {
        resolve_orcarouter_config(env, file)
            .map(|settings| Self::with_settings(settings, AuthStore::empty()))
    }

    /// The provider for explicit settings and an explicit auth store.
    pub fn from_settings_and_store(
        env: &HashMap<String, String>,
        file: Option<&Value>,
        store: AuthStore,
    ) -> Option<Self> {
        resolve_orcarouter_config(env, file).map(|settings| Self::with_settings(settings, store))
    }

    #[cfg(test)]
    fn with_timings(mut self, timings: Timings) -> Self {
        self.timings = timings;
        self
    }

    fn with_settings(settings: Result<OrcaRouterSettings, ConfigError>, store: AuthStore) -> Self {
        Self {
            settings,
            store,
            client: OnceLock::new(),
            timings: Timings::default(),
            catalog: Mutex::new(CatalogCache::default()),
        }
    }

    fn client(&self, settings: &OrcaRouterSettings) -> Result<&reqwest::Client, OrcaRouterError> {
        self.client
            .get_or_init(|| client::build_client(&settings.base_url))
            .as_ref()
            .map_err(Clone::clone)
    }

    fn catalog(&self) -> MutexGuard<'_, CatalogCache> {
        self.catalog
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn resolve_key(
        &self,
        settings: &OrcaRouterSettings,
    ) -> Result<Option<OrcaRouterApiKey>, OrcaRouterError> {
        if let Some(key) = &settings.api_key {
            return Ok(Some(key.clone()));
        }
        let stored = self
            .store
            .load()
            .map_err(|error| errors::invalid_auth_store(&error))?;
        Ok(stored.map(|auth| OrcaRouterApiKey::from_stored(auth.key)))
    }

    fn redact(&self, text: &str) -> String {
        let env_key = self
            .settings
            .as_ref()
            .ok()
            .and_then(|s| s.api_key.as_ref().map(|k| k.secret().to_string()));
        let stored_key = if env_key.is_none() {
            self.store.load().ok().flatten().map(|auth| auth.key)
        } else {
            None
        };
        match env_key.or(stored_key) {
            Some(secret) => redact_secrets(text, &[secret.as_str()]),
            None => text.to_string(),
        }
    }

    async fn send_messages(
        &self,
        body: MessagesRequest,
        ctx: &RequestContext,
        upstream_status: &mut Option<StatusCode>,
    ) -> Result<UpstreamReply, OrcaRouterError> {
        let settings = self.settings.as_ref().map_err(errors::invalid_settings)?;
        let requested = normalize_incoming_model(body.model.as_deref().unwrap_or_default());
        let model = request::upstream_model(&requested)?;
        let key = self
            .resolve_key(settings)?
            .ok_or_else(errors::missing_key)?;
        let redact = redactor(&key);
        let client = self.client(settings)?;
        let prepared = request::prepare(&settings.base_url, &key, &body, &model, ctx, &*redact)?;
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
        let header_model = request::resolved_model_header(upstream.headers(), &*redact);
        let effective_model = header_model.unwrap_or_else(|| model.clone());
        if effective_model != model
            && let Some(monitor) = ctx.monitor.as_ref()
        {
            monitor.model_resolved(&ctx.req_id, effective_model.clone());
        }
        let event_stream = client::is_event_stream(upstream.headers());
        let retry_after = errors::plain_retry_after(upstream.headers(), &*redact);
        let body = client::idle_bounded(upstream.bytes_stream(), self.timings.idle);
        match (stream, event_stream) {
            (true, true) => {
                let (sse_body, outcome) = stream_body_reply(body, ctx, redact);
                Ok(UpstreamReply::Stream {
                    body: sse_body,
                    outcome,
                    resolved_model: effective_model,
                })
            }
            (false, true) => Err(errors::stream_unexpected()),
            (_, false) => {
                let response =
                    buffered_reply(body, stream, ctx, &*redact, &hints, retry_after).await?;
                Ok(UpstreamReply::Buffered(response))
            }
        }
    }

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
        crate::logging::create_logger("orcarouter").info("orcarouter_request", Some(fields));
    }
}

#[async_trait]
impl Provider for OrcaRouterProvider {
    fn name(&self) -> &'static str {
        "orcarouter"
    }

    fn supported_models(&self) -> Vec<String> {
        self.catalog().models()
    }

    fn has_live_catalog(&self) -> bool {
        true
    }

    async fn refresh_models(&self) -> Result<Option<String>, String> {
        let settings = self.settings.as_ref().map_err(ToString::to_string)?;
        let key = self.resolve_key(settings).map_err(|err| err.message)?;
        let fingerprint = catalog::key_fingerprint(key.as_ref());
        {
            let mut cache = self.catalog();
            cache.sync_key(fingerprint);
            if key.is_none() {
                cache.clear();
                return Ok(None);
            }
            if let Some(answer) = cache.cached(tokio::time::Instant::now()) {
                return answer;
            }
        }
        let key = key.expect("checked above");
        let read = match self.client(settings) {
            Ok(client) => catalog::fetch(client, &settings.base_url, &key).await,
            Err(error) => Err(error.message),
        };
        self.catalog().record(read, tokio::time::Instant::now())
    }

    fn cli(&self) -> &'static dyn CliHandlers {
        &ORCAROUTER_CLI
    }

    async fn handle_messages(&self, body: MessagesRequest, ctx: RequestContext) -> Response {
        let started = std::time::Instant::now();
        let model = normalize_incoming_model(body.model.as_deref().unwrap_or_default());
        let stream = body.stream;
        let mut upstream_status = None;
        let response = match self.send_messages(body, &ctx, &mut upstream_status).await {
            Ok(UpstreamReply::Stream {
                body,
                outcome,
                resolved_model: _,
            }) => {
                let mut response = sse_response(body);
                response.extensions_mut().insert(outcome);
                response
            }
            Ok(UpstreamReply::Buffered(response)) => response,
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

    async fn generate_anthropic_stream(
        &self,
        mut body: MessagesRequest,
        ctx: RequestContext,
    ) -> Result<Generation, ProviderError> {
        let started = std::time::Instant::now();
        body.stream = true;
        let model = normalize_incoming_model(body.model.as_deref().unwrap_or_default());
        let mut upstream_status = None;
        let result = self.send_messages(body, &ctx, &mut upstream_status).await;
        match result {
            Ok(UpstreamReply::Stream {
                body,
                outcome: _,
                resolved_model,
            }) => {
                self.log_request(&ctx, &model, true, StatusCode::OK, upstream_status, started);
                Ok(Generation {
                    body: GenerationBody::LiveSse(body),
                    resolved_model,
                })
            }
            Ok(UpstreamReply::Buffered(_)) => {
                let err = errors::stream_expected();
                self.log_request(&ctx, &model, true, err.status, upstream_status, started);
                Err(err.into_provider_error())
            }
            Err(error) => {
                let err = error.redacted(&|text: &str| self.redact(text));
                self.log_request(&ctx, &model, true, err.status, upstream_status, started);
                Err(err.into_provider_error())
            }
        }
    }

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

pub fn load_settings() -> Option<Result<OrcaRouterSettings, ConfigError>> {
    let env: HashMap<String, String> = SETTINGS_ENV
        .into_iter()
        .filter_map(|name| {
            std::env::var(name)
                .ok()
                .map(|value| (name.to_string(), value))
        })
        .collect();
    let file = crate::config::orcarouter_file_config(&crate::paths::config_dir());
    resolve_orcarouter_config(&env, file.as_ref())
}

fn redactor(key: &OrcaRouterApiKey) -> Sanitizer {
    let secret = key.secret().to_string();
    Arc::new(move |text: &str| redact_secrets(text, &[secret.as_str()]))
}

fn stream_body_reply<S, E>(
    upstream: S,
    ctx: &RequestContext,
    redact: Sanitizer,
) -> (Body, NativeResponseOutcome)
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
    (record_stream_failure(body, outcome.clone()), outcome)
}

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

async fn buffered_reply<S>(
    body: S,
    stream: bool,
    ctx: &RequestContext,
    redact: &(dyn Fn(&str) -> String + Send + Sync),
    hints: &Hints<'_>,
    retry_after: Option<HeaderValue>,
) -> Result<Response, OrcaRouterError>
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

struct OrcaRouterCli;
static ORCAROUTER_CLI: OrcaRouterCli = OrcaRouterCli;

impl CliHandlers for OrcaRouterCli {
    fn login(&self) -> anyhow::Result<()> {
        let settings = load_settings().ok_or_else(|| anyhow::anyhow!("{DISABLED_MESSAGE}"))??;
        let store = AuthStore::from_process_env();
        let auth = browser_login(&settings.oauth_host, &store)?;
        println!(
            "OrcaRouter authentication saved in {}{}",
            store.path(),
            auth.user_id
                .as_deref()
                .map(|id| format!("\nUser ID: {id}"))
                .unwrap_or_default()
        );
        Ok(())
    }

    fn device(&self) -> anyhow::Result<()> {
        let settings = load_settings().ok_or_else(|| anyhow::anyhow!("{DISABLED_MESSAGE}"))??;
        let store = AuthStore::from_process_env();
        let auth = device_login(&settings.oauth_host, &store)?;
        println!(
            "OrcaRouter authentication saved in {}{}",
            store.path(),
            auth.user_id
                .as_deref()
                .map(|id| format!("\nUser ID: {id}"))
                .unwrap_or_default()
        );
        Ok(())
    }

    fn status(&self) -> anyhow::Result<()> {
        let store = AuthStore::from_process_env();
        let (lines, guidance, failure) =
            status_report(load_settings(), &store, now_ms(), DISABLED_MESSAGE);
        for line in lines {
            println!("{line}");
        }
        if let Some(guidance) = guidance {
            eprintln!("{guidance}");
        }
        match failure {
            Some(failure) => anyhow::bail!("{failure}"),
            None => Ok(()),
        }
    }

    fn logout(&self) -> anyhow::Result<()> {
        let resolved = load_settings();
        if resolved.is_none() {
            println!("{DISABLED_MESSAGE}");
            std::process::exit(2);
        }
        let store = AuthStore::from_process_env();
        println!("{}", logout_with(resolved, &store)?);
        Ok(())
    }
}

#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;

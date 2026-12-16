//! A vLLM server, or a gateway in front of vLLM such as LiteLLM.
//!
//! vLLM serves the Anthropic Messages API itself (`POST /v1/messages` and
//! `POST /v1/messages/count_tokens`), so requests are forwarded
//! untranslated under the model name the server knows. The model list is
//! read from the OpenAI-compatible `GET /v1/models` whenever a listing is
//! asked for, because the served models change whenever the server is
//! restarted with another `--served-model-name`. A server that cannot be
//! reached is skipped: the read gives up on the connection quickly, and
//! listings in the next [`FAILURE_TTL`] do not ask it again, so one stopped
//! server does not slow every other provider's listing.

pub mod config;

use std::{
    collections::HashMap,
    sync::{Mutex, RwLock},
    time::Duration,
};

use async_trait::async_trait;
use axum::{
    Json,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use reqwest::Client;
use serde::Deserialize;
use tokio::time::Instant;

use crate::{
    anthropic::{
        json_error,
        schema::{CountTokensResponse, MessagesRequest},
    },
    provider::{CliHandlers, Provider, RequestContext},
    providers::{anthropic_passthrough, kimi::count_tokens, lmstudio::is_loopback_origin},
};

use self::config::{SETTINGS_ENV, VllmSettings, resolve_vllm_config};

/// Every vLLM model is addressed as `vllm/<served model name>`, so its names
/// never collide with another provider's. The served name keeps its case
/// and any `/` in it, as in `vllm/Qwen/Qwen3-32B`.
pub const MODEL_PREFIX: &str = "vllm/";

/// A listing must not hang on a server that accepts the connection but does
/// not answer; a refused connection fails at once.
const CATALOG_TIMEOUT: Duration = Duration::from_secs(5);

/// How long the model-list read waits for a connection. A host whose packets
/// are dropped (a stopped VM, a firewall, a tailnet peer with nothing on the
/// port) would otherwise hold the listing for the whole [`CATALOG_TIMEOUT`].
/// A reachable server, local or across a tailnet, connects well within it.
/// Requests keep the longer connect timeout of the request client.
const CATALOG_CONNECT_TIMEOUT: Duration = Duration::from_secs(1);

/// How long a failed model-list read is answered from memory instead of
/// asking the server again.
pub(crate) const FAILURE_TTL: Duration = Duration::from_secs(30);

/// Most of a 404 body read to tell a missing route from a missing model; a
/// longer body is treated as a missing route.
const MAX_NOT_FOUND_BODY_BYTES: usize = 64 * 1024;

pub struct VllmProvider {
    upstream: Result<Upstream, String>,
    catalog: RwLock<Vec<String>>,
    last_failure: Mutex<LastFailure>,
}

struct Upstream {
    client: Client,
    /// The model-list client: the request client's settings with the
    /// shorter [`CATALOG_CONNECT_TIMEOUT`].
    catalog_client: Client,
    settings: VllmSettings,
}

/// The most recent failed model-list read, which listings repeat instead of
/// asking the server again until [`FAILURE_TTL`] has passed.
#[derive(Debug, Default)]
pub(crate) struct LastFailure(Option<(String, Instant)>);

impl LastFailure {
    /// The error to answer with instead of asking the server, while the last
    /// failure is younger than [`FAILURE_TTL`].
    pub(crate) fn skip(&self, now: Instant) -> Option<String> {
        let (error, at) = self.0.as_ref()?;
        (now.saturating_duration_since(*at) < FAILURE_TTL).then(|| {
            format!(
                "{error} (not asked again for {}s after a failed read)",
                FAILURE_TTL.as_secs()
            )
        })
    }

    /// Remembers the outcome of a read: a failure starts the skip window, a
    /// success ends it.
    pub(crate) fn record(&mut self, read: &Result<Vec<String>, String>, now: Instant) {
        self.0 = read.as_ref().err().map(|error| (error.clone(), now));
    }
}

/// The part of the OpenAI-compatible `GET /v1/models` the proxy reads.
#[derive(Deserialize)]
struct Catalog {
    data: Vec<CatalogEntry>,
}

#[derive(Deserialize)]
struct CatalogEntry {
    id: String,
}

impl VllmProvider {
    /// The provider for this process's settings, or `None` when vLLM is not
    /// turned on. Invalid settings still give a provider, so listings and
    /// requests report the setting instead of the provider vanishing.
    pub fn configured() -> Option<Self> {
        let env: HashMap<String, String> = SETTINGS_ENV
            .into_iter()
            .filter_map(|name| std::env::var(name).ok().map(|value| (name.into(), value)))
            .collect();
        let file = crate::config::vllm_file_config(&crate::paths::config_dir());
        let settings = resolve_vllm_config(&env, file.as_ref())?;
        Some(Self::new(settings.map_err(|error| error.to_string())))
    }

    pub(crate) fn new(settings: Result<VllmSettings, String>) -> Self {
        let upstream = settings.and_then(|settings| {
            let build = |connect_timeout: Duration| {
                let builder = Client::builder()
                    .redirect(reqwest::redirect::Policy::none())
                    .connect_timeout(connect_timeout);
                // A server on this machine must not be reached through a
                // system HTTP proxy; a remote one may need it.
                let builder = if is_loopback_origin(&settings.base_url) {
                    builder.no_proxy()
                } else {
                    builder
                };
                builder
                    .build()
                    .map_err(|error| format!("Could not build the vLLM HTTP client: {error}"))
            };
            Ok(Upstream {
                client: build(Duration::from_secs(10))?,
                catalog_client: build(CATALOG_CONNECT_TIMEOUT)?,
                settings,
            })
        });
        Self {
            upstream,
            catalog: RwLock::new(Vec::new()),
            last_failure: Mutex::new(LastFailure::default()),
        }
    }

    /// The last-failure record. A poisoned lock is recovered for the same
    /// reason as in [`Self::set_catalog`]: the record is replaced whole.
    fn last_failure(&self) -> std::sync::MutexGuard<'_, LastFailure> {
        self.last_failure
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn set_catalog(&self, models: Vec<String>) {
        // A poisoned lock only means another thread panicked mid-write; the
        // list it guards is replaced whole, so it is safe to keep using.
        *self
            .catalog
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = models;
    }

    async fn fetch_catalog(upstream: &Upstream) -> Result<Vec<String>, String> {
        let base = &upstream.settings.base_url;
        let response = upstream
            .authorized(upstream.catalog_client.get(format!("{base}/v1/models")))
            .timeout(CATALOG_TIMEOUT)
            .send()
            .await
            .map_err(|error| {
                // A connect timeout is both a connect and a timeout error;
                // it means nothing answered at the address, not a slow server.
                if error.is_connect() && error.is_timeout() {
                    format!(
                        "vLLM server is not reachable at {base} (no connection within {}s)",
                        CATALOG_CONNECT_TIMEOUT.as_secs()
                    )
                } else if error.is_timeout() {
                    format!(
                        "vLLM at {base} did not answer within {}s",
                        CATALOG_TIMEOUT.as_secs()
                    )
                } else {
                    format!("vLLM server is not reachable at {base}")
                }
            })?;
        let status = response.status();
        if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
            let hint = if upstream.settings.api_key.is_some() {
                "check the key in CCP_VLLM_API_KEY"
            } else {
                "set CCP_VLLM_API_KEY to the key the server was started with"
            };
            return Err(format!(
                "vLLM at {base} requires authentication (HTTP {}): {hint}",
                status.as_u16()
            ));
        }
        if !status.is_success() {
            return Err(format!("vLLM at {base} answered HTTP {}", status.as_u16()));
        }
        let catalog: Catalog = response.json().await.map_err(|error| {
            format!("vLLM at {base} returned a model list the proxy cannot read: {error}")
        })?;
        let mut models: Vec<String> = catalog
            .data
            .into_iter()
            .filter(|entry| !entry.id.is_empty())
            .map(|entry| format!("{MODEL_PREFIX}{}", entry.id))
            .collect();
        models.sort_unstable();
        models.dedup();
        Ok(models)
    }

    /// The upstream, and the served model name the request names, or the
    /// error response to send instead.
    fn resolve<'a>(
        &'a self,
        body: &MessagesRequest,
    ) -> Result<(&'a Upstream, String), Box<Response>> {
        let upstream = self.upstream.as_ref().map_err(|error| {
            Box::new(json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                error.clone(),
            ))
        })?;
        let requested = body.model.as_deref().unwrap_or_default();
        let normalized = crate::registry::normalize_incoming_model(requested);
        match normalized.strip_prefix(MODEL_PREFIX) {
            Some(name) if !name.is_empty() => Ok((upstream, name.to_string())),
            _ => Err(Box::new(json_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!(
                    "vLLM models are named {MODEL_PREFIX}<served model name>, not '{requested}'"
                ),
            ))),
        }
    }
}

impl Upstream {
    fn authorized(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        // `vllm serve --api-key` and LiteLLM both take the bearer form.
        match &self.settings.api_key {
            Some(key) => request.header(http::header::AUTHORIZATION, key.bearer_header()),
            None => request,
        }
    }

    fn server(&self) -> String {
        format!("vLLM at {}", self.settings.base_url)
    }
}

#[async_trait]
impl Provider for VllmProvider {
    fn name(&self) -> &'static str {
        "vllm"
    }

    fn supported_models(&self) -> Vec<String> {
        self.catalog
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    fn has_live_catalog(&self) -> bool {
        true
    }

    async fn refresh_models(&self) -> Result<Option<String>, String> {
        let upstream = self.upstream.as_ref().map_err(Clone::clone)?;
        // The catalog was already emptied when this failure was recorded.
        if let Some(error) = self.last_failure().skip(Instant::now()) {
            return Err(error);
        }
        let read = Self::fetch_catalog(upstream).await;
        self.last_failure().record(&read, Instant::now());
        match read {
            Ok(models) => {
                self.set_catalog(models);
                Ok(None)
            }
            Err(error) => {
                // Nothing could be read; do not keep listing an old answer.
                self.set_catalog(Vec::new());
                Err(error)
            }
        }
    }

    fn cli(&self) -> &'static dyn CliHandlers {
        &VllmAuth
    }

    async fn handle_messages(&self, body: MessagesRequest, ctx: RequestContext) -> Response {
        let (upstream, name) = match self.resolve(&body) {
            Ok(resolved) => resolved,
            Err(response) => return *response,
        };
        let url = format!("{}/v1/messages", upstream.settings.base_url);
        let request = upstream.authorized(upstream.client.post(url));
        anthropic_passthrough::forward(request, body, &name, &ctx, &upstream.server()).await
    }

    /// Forwards the count to vLLM, which tokenizes with the model's own
    /// tokenizer. A server without the endpoint (a vLLM release before the
    /// Anthropic API, or a gateway that does not route it) gets the
    /// estimate the providers without one use. vLLM also answers 404 for a
    /// model it does not serve, naming the model; that answer is passed on,
    /// so a wrong name fails here as it would on the Messages request.
    async fn handle_count_tokens(&self, body: MessagesRequest, ctx: RequestContext) -> Response {
        let (upstream, name) = match self.resolve(&body) {
            Ok(resolved) => resolved,
            Err(response) => return *response,
        };
        let input_tokens = count_tokens::count_tokens(&body);
        let url = format!("{}/v1/messages/count_tokens", upstream.settings.base_url);
        let request = upstream.authorized(upstream.client.post(url));
        let response =
            anthropic_passthrough::forward(request, body, &name, &ctx, &upstream.server()).await;
        match response.status() {
            StatusCode::METHOD_NOT_ALLOWED => {}
            StatusCode::NOT_FOUND => {
                let (parts, upstream_body) = response.into_parts();
                let bytes = axum::body::to_bytes(upstream_body, MAX_NOT_FOUND_BODY_BYTES)
                    .await
                    .unwrap_or_default();
                if bytes
                    .windows(name.len())
                    .any(|window| window == name.as_bytes())
                {
                    return Response::from_parts(parts, axum::body::Body::from(bytes));
                }
            }
            _ => return response,
        }
        if let Some(monitor) = ctx.monitor.as_ref() {
            monitor.usage_updated(&ctx.req_id, Some(input_tokens), None);
        }
        (StatusCode::OK, Json(CountTokensResponse { input_tokens })).into_response()
    }
}

struct VllmAuth;

impl CliHandlers for VllmAuth {
    fn login(&self) -> anyhow::Result<()> {
        anyhow::bail!(
            "vLLM does not need a login; set CCP_VLLM_API_KEY when its server was started with --api-key"
        )
    }
    fn device(&self) -> anyhow::Result<()> {
        self.login()
    }
    fn status(&self) -> anyhow::Result<()> {
        Ok(())
    }
    fn logout(&self) -> anyhow::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;

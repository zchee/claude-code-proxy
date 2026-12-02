//! Gemini Developer API provider and API key configuration commands.

pub mod client;
pub mod config;
mod errors;
pub mod models;
mod redact;
pub mod translate;

use std::{collections::HashMap, sync::OnceLock};

use async_trait::async_trait;
use axum::{
    Json,
    http::{StatusCode, header},
    response::{IntoResponse, Response},
};
use serde_json::Value;

use crate::anthropic::{
    json_error,
    schema::{CountTokensResponse, MessagesRequest},
};
use crate::provider::{
    CliHandlers, Generation, GenerationBody, Provider, ProviderError, ProviderErrorKind,
    RequestContext,
};
use crate::providers::{
    codex::native::NativeResponseOutcome, kimi::count_tokens, vertex::client::client_builder,
};
use crate::registry::normalize_incoming_model;

use self::config::{
    ConfigError, KEY_SETUP, ResolvedGoogleAiConfig, resolve_google_ai_config, settings_env,
};
use self::{
    client::{Reply, RequestLog, RunRequest, Timings},
    redact::Redactor,
    translate::request::{RequestError, prepare_request},
};

const DISPLAY_NAME: &str = "Gemini API";

/// The Gemini Developer API provider. Invalid settings are kept for request-time reporting.
pub struct GoogleAiProvider {
    settings: Result<ResolvedGoogleAiConfig, ConfigError>,
    client: OnceLock<Result<reqwest::Client, ProviderError>>,
    timings: Timings,
}

impl GoogleAiProvider {
    /// Loads settings without initiating authentication or network access.
    pub fn new() -> Self {
        Self::with_settings(load_settings())
    }

    /// Resolves settings from an explicit environment copy and `googleAi` object without reading either source.
    pub fn from_settings(env: &HashMap<String, String>, file: Option<&Value>) -> Self {
        Self::with_settings(resolve_google_ai_config(env, file))
    }

    /// Sets custom deadlines and retry timing for subsequent requests.
    pub fn with_timings(mut self, timings: Timings) -> Self {
        self.timings = timings;
        self
    }

    fn with_settings(settings: Result<ResolvedGoogleAiConfig, ConfigError>) -> Self {
        Self {
            settings,
            client: OnceLock::new(),
            timings: Timings::default(),
        }
    }

    fn settings(&self) -> Result<&ResolvedGoogleAiConfig, ProviderError> {
        self.settings
            .as_ref()
            .map_err(|error| invalid_request(error.to_string()))
    }

    async fn send(
        &self,
        body: MessagesRequest,
        ctx: RequestContext,
        outcome: Option<NativeResponseOutcome>,
    ) -> Result<(String, Reply), ProviderError> {
        let redactor = self
            .settings
            .as_ref()
            .ok()
            .and_then(|settings| settings.api_key.as_ref())
            .map(Redactor::new);
        let mut log = RequestLog::new(&ctx.req_id, redactor.as_ref());
        let requested = body.model.as_deref().unwrap_or_default();
        let normalized = normalize_incoming_model(requested);
        let model = log.local(models::model_id(&normalized).map_err(invalid_request))?;
        let settings = log.local(self.settings())?;
        let (key, redactor) =
            log.local(settings.api_key.as_ref().zip(redactor).ok_or_else(|| {
                ProviderError::new(
                    StatusCode::UNAUTHORIZED,
                    ProviderErrorKind::Authentication,
                    missing_key_message(),
                )
            }))?;
        log.model_resolved(model, &redactor);
        let prepared = log.local(prepare_request(&body, settings, model).map_err(|error| {
            if let RequestError::EnvelopeRejected(reason) = &error {
                log.envelope_rejected(reason.reason());
            }
            let mut mapped = errors::request_error(&error);
            mapped.message = redactor.plain(&mapped.message);
            mapped
        }))?;
        log.request(&prepared.diagnostics);
        if let Some(monitor) = &ctx.monitor {
            monitor.model_resolved(&ctx.req_id, redactor.plain(model));
        }
        let client = log.local(
            self.client
                .get_or_init(|| {
                    client_builder()
                        .redirect(reqwest::redirect::Policy::none())
                        .retry(reqwest::retry::never())
                        .build()
                        .map_err(|_| errors::transport_failure().error)
                })
                .as_ref()
                .map_err(Clone::clone),
        )?;
        let resolved_model = prepared.upstream_model.clone();
        let streamed = body.stream;
        let requested_model = requested.to_owned();
        drop(body);
        let reply = client::run(
            client,
            settings,
            RunRequest {
                key,
                timings: self.timings.clone(),
                prepared,
                requested_model,
                streamed,
                outcome,
                redactor,
                log,
            },
            ctx,
        )
        .await?;
        Ok((resolved_model, reply))
    }
}

impl Default for GoogleAiProvider {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Provider for GoogleAiProvider {
    fn name(&self) -> &'static str {
        "google-ai"
    }

    fn supported_models(&self) -> Vec<String> {
        models::advertised_models()
    }

    fn cli(&self) -> &'static dyn CliHandlers {
        &GoogleAiCli
    }

    async fn handle_messages(&self, body: MessagesRequest, ctx: RequestContext) -> Response {
        let outcome = body.stream.then(NativeResponseOutcome::default);
        match self.send(body, ctx, outcome.clone()).await {
            Ok((_, Reply::Buffered(message))) => Json(message).into_response(),
            Ok((_, Reply::Stream(body))) => {
                let mut response = (
                    [
                        (header::CONTENT_TYPE, "text/event-stream"),
                        (header::CACHE_CONTROL, "no-cache"),
                        (header::CONNECTION, "keep-alive"),
                    ],
                    body,
                )
                    .into_response();
                if let Some(outcome) = outcome {
                    response.extensions_mut().insert(outcome);
                }
                response
            }
            Err(error) => {
                let response = json_error(error.status, error.error_type(), error.message);
                match error.retry_after {
                    Some(retry_after) => {
                        ([(header::RETRY_AFTER, retry_after)], response).into_response()
                    }
                    None => response,
                }
            }
        }
    }

    async fn handle_count_tokens(&self, body: MessagesRequest, ctx: RequestContext) -> Response {
        let model = normalize_incoming_model(body.model.as_deref().unwrap_or_default());
        let model_id = match models::model_id(&model) {
            Ok(id) => id,
            Err(reason) => {
                return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", reason);
            }
        };
        if let Err(error) = self.settings() {
            return json_error(error.status, error.error_type(), error.message);
        }
        let tokens = count_tokens::count_tokens(&body);
        if let Some(monitor) = ctx.monitor.as_ref() {
            monitor.model_resolved(&ctx.req_id, model_id);
            monitor.usage_updated(&ctx.req_id, Some(tokens), None);
        }
        Json(CountTokensResponse {
            input_tokens: tokens,
        })
        .into_response()
    }

    async fn generate_anthropic_stream(
        &self,
        mut body: MessagesRequest,
        ctx: RequestContext,
    ) -> Result<Generation, ProviderError> {
        body.stream = true;
        let (resolved_model, reply) = self.send(body, ctx, None).await?;
        match reply {
            Reply::Stream(body) => Ok(Generation {
                body: GenerationBody::LiveSse(body),
                resolved_model,
            }),
            Reply::Buffered(_) => Err(errors::malformed_stream()),
        }
    }
}

fn invalid_request(reason: impl Into<String>) -> ProviderError {
    ProviderError::new(
        StatusCode::BAD_REQUEST,
        ProviderErrorKind::InvalidRequest,
        reason,
    )
}

fn load_settings() -> Result<ResolvedGoogleAiConfig, ConfigError> {
    let file = crate::config::google_ai_file_config(&crate::paths::config_dir());
    resolve_google_ai_config(&settings_env(), file.as_ref())
}

fn missing_key_message() -> String {
    format!("Gemini API key is not configured. {KEY_SETUP}")
}

struct GoogleAiCli;

impl CliHandlers for GoogleAiCli {
    fn login(&self) -> anyhow::Result<()> {
        anyhow::bail!("{DISPLAY_NAME} uses an API key. {KEY_SETUP}")
    }

    fn device(&self) -> anyhow::Result<()> {
        self.login()
    }

    fn status(&self) -> anyhow::Result<()> {
        let settings = load_settings()?;
        println!("API key configured: {}", settings.api_key.is_some());
        if let Some(source) = settings.api_key_source {
            println!("Source: {}", source.setting());
        }
        println!("Base URL: {}", settings.display_base_url());
        println!("API version: {}", settings.api_version.as_str());
        anyhow::ensure!(settings.api_key.is_some(), "{}", missing_key_message());
        Ok(())
    }

    fn logout(&self) -> anyhow::Result<()> {
        self.login()
    }
}

#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;

//! Gemini Developer API provider and API key configuration commands.

pub mod config;
pub mod models;
pub mod translate;

use async_trait::async_trait;
use axum::{
    Json,
    http::StatusCode,
    response::{IntoResponse, Response},
};

use crate::anthropic::{
    json_error,
    schema::{CountTokensResponse, MessagesRequest},
};
use crate::provider::{
    CliHandlers, Generation, Provider, ProviderError, ProviderErrorKind, RequestContext,
};
use crate::providers::kimi::count_tokens;
use crate::registry::normalize_incoming_model;

use self::config::{
    ConfigError, KEY_SETUP, ResolvedGoogleAiConfig, resolve_google_ai_config, settings_env,
};

const DISPLAY_NAME: &str = "Gemini API";
const MODEL_REQUESTS_UNAVAILABLE: &str =
    "This build does not serve google-ai provider model requests yet.";

/// The Gemini Developer API provider. Invalid settings are kept for request-time reporting.
pub struct GoogleAiProvider {
    settings: Result<ResolvedGoogleAiConfig, ConfigError>,
}

impl GoogleAiProvider {
    /// Loads settings without initiating authentication or network access.
    pub fn new() -> Self {
        Self {
            settings: load_settings(),
        }
    }

    fn settings(&self) -> Result<&ResolvedGoogleAiConfig, ProviderError> {
        self.settings
            .as_ref()
            .map_err(|error| invalid_request(error.to_string()))
    }

    fn model_request_error(&self, body: &MessagesRequest) -> ProviderError {
        let model = normalize_incoming_model(body.model.as_deref().unwrap_or_default());
        if let Err(reason) = models::model_id(&model) {
            return invalid_request(reason);
        }
        match self.settings() {
            Err(error) => error,
            Ok(settings) if settings.api_key.is_none() => ProviderError::new(
                StatusCode::UNAUTHORIZED,
                ProviderErrorKind::Authentication,
                missing_key_message(),
            ),
            Ok(_) => ProviderError::new(
                StatusCode::NOT_IMPLEMENTED,
                ProviderErrorKind::Api,
                MODEL_REQUESTS_UNAVAILABLE,
            ),
        }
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

    async fn handle_messages(&self, body: MessagesRequest, _ctx: RequestContext) -> Response {
        let error = self.model_request_error(&body);
        json_error(error.status, error.error_type(), error.message)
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
        body: MessagesRequest,
        _ctx: RequestContext,
    ) -> Result<Generation, ProviderError> {
        Err(self.model_request_error(&body))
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

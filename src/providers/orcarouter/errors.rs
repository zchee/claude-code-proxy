//! Error mapping for OrcaRouter: keeps upstream statuses, preserves known
//! Anthropic error types, carries plain `Retry-After` (or `metadata.retry_after_seconds`),
//! redacts the active API key, and scrubs terminal control characters.

use axum::{
    http::{HeaderMap, HeaderValue, StatusCode, header::RETRY_AFTER},
    response::{IntoResponse, Response},
};
use serde_json::Value;

use crate::{
    anthropic::json_error,
    provider::{ProviderError, ProviderErrorKind},
};

use super::config::ConfigError;

/// The page where an OrcaRouter account creates API keys.
pub(super) const KEY_PAGE: &str = "https://www.orcarouter.ai/console/token";

/// The settings that can supply an OrcaRouter API key, in precedence order.
pub(super) const KEY_SETTINGS: &str =
    "CCP_ORCAROUTER_API_KEY or ORCAROUTER_API_KEY, or orcarouter.apiKey in config.json";

/// The error types of the Anthropic Messages API.
const KNOWN_ERROR_TYPES: [&str; 8] = [
    "invalid_request_error",
    "authentication_error",
    "permission_error",
    "not_found_error",
    "request_too_large",
    "rate_limit_error",
    "api_error",
    "overloaded_error",
];

const MAX_RETRY_AFTER_BYTES: usize = 64;
const MAX_METADATA_RETRY_AFTER_SECS: u64 = 86_400;

/// An error response of the OrcaRouter provider.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct OrcaRouterError {
    pub(super) status: StatusCode,
    pub(super) error_type: &'static str,
    pub(super) message: String,
    pub(super) retry_after: Option<HeaderValue>,
}

impl OrcaRouterError {
    fn new(status: StatusCode, error_type: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            error_type,
            message: message.into(),
            retry_after: None,
        }
    }

    pub(super) fn redacted(mut self, redact: &dyn Fn(&str) -> String) -> Self {
        self.message = redact(&self.message);
        self
    }

    pub(super) fn body(&self) -> Value {
        serde_json::json!({
            "type": "error",
            "error": {"type": self.error_type, "message": &self.message},
        })
    }

    pub(super) fn into_provider_error(self) -> ProviderError {
        let kind = match self.error_type {
            "authentication_error" => ProviderErrorKind::Authentication,
            "permission_error" => ProviderErrorKind::Permission,
            "rate_limit_error" => ProviderErrorKind::RateLimit,
            "invalid_request_error" | "request_too_large" => ProviderErrorKind::InvalidRequest,
            _ => ProviderErrorKind::Api,
        };
        let mut err = ProviderError::new(self.status, kind, self.message);
        err.retry_after = self
            .retry_after
            .and_then(|value| value.to_str().ok().map(str::to_string));
        err
    }
}

impl IntoResponse for OrcaRouterError {
    fn into_response(self) -> Response {
        let response = json_error(self.status, self.error_type, self.message);
        match self.retry_after {
            Some(retry_after) => ([(RETRY_AFTER, retry_after)], response).into_response(),
            None => response,
        }
    }
}

/// Context used to attach actionable hints to 401 and 404/`model_not_found` answers.
#[derive(Debug, Clone, Copy)]
pub(super) struct Hints<'a> {
    pub(super) key_setting: &'a str,
    pub(super) requested_model: &'a str,
}

/// Keeps the upstream `Retry-After` only when it is short, plain ASCII
/// (seconds or HTTP-date characters) and untouched by `redact`.
pub(super) fn plain_retry_after(
    headers: &HeaderMap,
    redact: &dyn Fn(&str) -> String,
) -> Option<HeaderValue> {
    let value = headers.get(RETRY_AFTER)?;
    let bytes = value.as_bytes();
    let plain = !bytes.is_empty()
        && bytes.len() <= MAX_RETRY_AFTER_BYTES
        && bytes
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b' ' | b',' | b':'));
    if !plain {
        return None;
    }
    let text = value.to_str().ok()?;
    (redact(text) == text).then(|| value.clone())
}

/// Extracts `error.metadata.retry_after_seconds` when present as a positive bounded integer.
fn metadata_retry_after(value: Option<&Value>) -> Option<HeaderValue> {
    let secs = value?
        .pointer("/error/metadata/retry_after_seconds")
        .and_then(Value::as_u64)?;
    (1..=MAX_METADATA_RETRY_AFTER_SECS)
        .contains(&secs)
        .then(|| HeaderValue::from_str(&secs.to_string()).ok())
        .flatten()
}

/// Maps a non-success upstream answer.
pub(super) fn upstream_error(
    status: StatusCode,
    retry_after: Option<HeaderValue>,
    body: Option<&[u8]>,
    hints: &Hints<'_>,
    redact: &dyn Fn(&str) -> String,
) -> OrcaRouterError {
    let value = body.and_then(|body| serde_json::from_slice::<Value>(body).ok());
    let parsed = value.as_ref().map(error_fields).unwrap_or_default();
    let error_type = parsed.named_type.unwrap_or_else(|| type_for_status(status));
    let retry_after = retry_after.or_else(|| {
        (status == StatusCode::TOO_MANY_REQUESTS)
            .then(|| metadata_retry_after(value.as_ref()))
            .flatten()
    });
    OrcaRouterError {
        status,
        error_type,
        message: without_control_characters(&redact(&message(
            status,
            parsed.code,
            parsed.text,
            hints,
        ))),
        retry_after,
    }
}

/// Maps a 2xx answer whose JSON body carries an error envelope.
pub(super) fn error_in_success_body(
    value: &Value,
    retry_after: Option<HeaderValue>,
    hints: &Hints<'_>,
    redact: &dyn Fn(&str) -> String,
) -> OrcaRouterError {
    let parsed = error_fields(value);
    let error_type = parsed.named_type.unwrap_or("api_error");
    let status = status_for_error_type(error_type);
    let retry_after = retry_after.or_else(|| {
        (status == StatusCode::TOO_MANY_REQUESTS)
            .then(|| metadata_retry_after(Some(value)))
            .flatten()
    });
    OrcaRouterError {
        status,
        error_type,
        message: without_control_characters(&redact(&message(
            status,
            parsed.code,
            parsed.text,
            hints,
        ))),
        retry_after,
    }
}

pub(super) fn without_control_characters(text: &str) -> String {
    text.chars()
        .map(|character| {
            if character.is_control() {
                ' '
            } else {
                character
            }
        })
        .collect()
}

/// Whether `value` is an Anthropic or OpenAI-shaped upstream error object.
pub(super) fn is_error_body(value: &Value) -> bool {
    value.get("type").and_then(Value::as_str) == Some("error")
        || value
            .get("error")
            .is_some_and(|error| error.is_object() || error.is_string())
}

fn status_for_error_type(error_type: &str) -> StatusCode {
    match error_type {
        "invalid_request_error" => StatusCode::BAD_REQUEST,
        "authentication_error" => StatusCode::UNAUTHORIZED,
        "permission_error" => StatusCode::FORBIDDEN,
        "not_found_error" => StatusCode::NOT_FOUND,
        "request_too_large" => StatusCode::PAYLOAD_TOO_LARGE,
        "rate_limit_error" => StatusCode::TOO_MANY_REQUESTS,
        "overloaded_error" => overloaded(),
        _ => StatusCode::BAD_GATEWAY,
    }
}

fn type_for_status(status: StatusCode) -> &'static str {
    match status.as_u16() {
        401 => "authentication_error",
        402 | 403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        529 => "overloaded_error",
        400..=499 => "invalid_request_error",
        _ => "api_error",
    }
}

#[derive(Default)]
struct ErrorFields<'a> {
    named_type: Option<&'static str>,
    code: Option<&'a str>,
    text: Option<&'a str>,
}

/// Parses Anthropic (`{"type":"error","error":{...}}`), OpenAI/OrcaRouter
/// (`{"error":{"type","code","message"}}`), and flat (`{"error":"..."}`) shapes.
fn error_fields(value: &Value) -> ErrorFields<'_> {
    match value.get("error") {
        Some(Value::Object(error)) => {
            let named_type = error
                .get("type")
                .and_then(Value::as_str)
                .and_then(|named| KNOWN_ERROR_TYPES.into_iter().find(|known| *known == named));
            ErrorFields {
                named_type,
                code: non_blank(error.get("code")),
                text: non_blank(error.get("message")),
            }
        }
        Some(text @ Value::String(_)) => ErrorFields {
            named_type: None,
            code: None,
            text: non_blank(Some(text)),
        },
        _ => ErrorFields::default(),
    }
}

fn non_blank(value: Option<&Value>) -> Option<&str> {
    value
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
}

fn message(
    status: StatusCode,
    code: Option<&str>,
    text: Option<&str>,
    hints: &Hints<'_>,
) -> String {
    let base = match text {
        Some(text) => text.to_string(),
        None => format!("OrcaRouter answered HTTP {}", status.as_u16()),
    };
    let separator = if base.ends_with(['.', '!', '?']) {
        " "
    } else {
        ". "
    };
    if status == StatusCode::UNAUTHORIZED {
        return format!(
            "{base}{separator}Check the API key in {}, run `claude-code-proxy orcarouter auth login`, or create one at {KEY_PAGE}",
            hints.key_setting
        );
    }
    if status == StatusCode::NOT_FOUND || code == Some("model_not_found") {
        return format!(
            "{base}{separator}OrcaRouter did not find or enable {}; run `claude-code-proxy models` to list available models",
            hints.requested_model
        );
    }
    base
}

fn overloaded() -> StatusCode {
    StatusCode::from_u16(529).expect("529 is a valid status code")
}

pub(super) fn invalid_settings(error: &ConfigError) -> OrcaRouterError {
    OrcaRouterError::new(
        StatusCode::INTERNAL_SERVER_ERROR,
        "api_error",
        error.to_string(),
    )
}

pub(super) fn invalid_auth_store(error: &anyhow::Error) -> OrcaRouterError {
    OrcaRouterError::new(
        StatusCode::INTERNAL_SERVER_ERROR,
        "api_error",
        format!("Failed to read OrcaRouter credentials: {error}"),
    )
}

pub(super) fn missing_key_message() -> String {
    format!(
        "OrcaRouter API key is not configured. Run `claude-code-proxy orcarouter auth login`, or set {KEY_SETTINGS} to a key created at {KEY_PAGE}"
    )
}

pub(super) fn missing_key() -> OrcaRouterError {
    OrcaRouterError::new(
        StatusCode::UNAUTHORIZED,
        "authentication_error",
        missing_key_message(),
    )
}

pub(super) fn invalid_model(requested: &str) -> OrcaRouterError {
    OrcaRouterError::new(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        format!("OrcaRouter models are named orcarouter/<model>, not '{requested}'"),
    )
}

pub(super) fn unserialisable() -> OrcaRouterError {
    OrcaRouterError::new(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        "The request could not be serialised for OrcaRouter",
    )
}

pub(super) fn client_unavailable() -> OrcaRouterError {
    OrcaRouterError::new(
        StatusCode::INTERNAL_SERVER_ERROR,
        "api_error",
        "Could not build the OrcaRouter HTTP client",
    )
}

pub(super) fn unreachable(base_url: &str) -> OrcaRouterError {
    OrcaRouterError::new(
        StatusCode::BAD_GATEWAY,
        "api_error",
        format!("Could not reach OrcaRouter at {base_url}"),
    )
}

pub(super) fn header_timeout(seconds: f64) -> OrcaRouterError {
    OrcaRouterError::new(
        StatusCode::GATEWAY_TIMEOUT,
        "api_error",
        format!("OrcaRouter sent no response headers within {seconds}s"),
    )
}

pub(super) fn redirect(status: StatusCode, retry_after: Option<HeaderValue>) -> OrcaRouterError {
    OrcaRouterError {
        retry_after,
        ..OrcaRouterError::new(
            StatusCode::BAD_GATEWAY,
            "api_error",
            format!(
                "OrcaRouter answered with a redirect (HTTP {}); the proxy does not follow it with the API key",
                status.as_u16()
            ),
        )
    }
}

pub(super) fn idle_timeout(seconds: f64) -> OrcaRouterError {
    OrcaRouterError::new(
        StatusCode::GATEWAY_TIMEOUT,
        "api_error",
        format!("OrcaRouter sent nothing for {seconds}s while the response was read"),
    )
}

pub(super) fn body_broken() -> OrcaRouterError {
    OrcaRouterError::new(
        StatusCode::BAD_GATEWAY,
        "api_error",
        "The OrcaRouter response broke off",
    )
}

pub(super) fn too_large(limit_mib: usize) -> OrcaRouterError {
    OrcaRouterError::new(
        StatusCode::BAD_GATEWAY,
        "api_error",
        format!("The OrcaRouter response exceeds {limit_mib} MiB"),
    )
}

pub(super) fn not_json() -> OrcaRouterError {
    OrcaRouterError::new(
        StatusCode::BAD_GATEWAY,
        "api_error",
        "OrcaRouter returned a response that is not JSON",
    )
}

pub(super) fn stream_expected() -> OrcaRouterError {
    OrcaRouterError::new(
        StatusCode::BAD_GATEWAY,
        "api_error",
        "A stream was requested, but OrcaRouter returned a body that is not a stream",
    )
}

pub(super) fn stream_unexpected() -> OrcaRouterError {
    OrcaRouterError::new(
        StatusCode::BAD_GATEWAY,
        "api_error",
        "No stream was requested, but OrcaRouter returned a stream",
    )
}

#[cfg(test)]
#[path = "errors_tests.rs"]
mod tests;

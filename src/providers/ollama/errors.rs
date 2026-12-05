//! The errors the Ollama Cloud provider answers with: the ones it makes
//! itself, and the mapping of an upstream error onto an Anthropic error.
//!
//! Every message has the API key removed before it leaves the proxy, and
//! upstream text has its control characters replaced by spaces. An
//! upstream error keeps its status (a redirect becomes 502), keeps its
//! Anthropic error type when the body names a known one, and keeps its
//! `retry-after` when that is a short plain value without the key.

use axum::{
    http::{HeaderMap, HeaderValue, StatusCode, header::RETRY_AFTER},
    response::{IntoResponse, Response},
};
use serde_json::Value;

use crate::anthropic::json_error;

use super::config::ConfigError;

/// The page where an Ollama account creates API keys.
pub(super) const KEY_PAGE: &str = "https://ollama.com/settings/keys";

/// The settings that can supply the key, in the order they are read.
pub(super) const KEY_SETTINGS: &str =
    "CCP_OLLAMA_API_KEY or OLLAMA_API_KEY, or ollama.apiKey in config.json";

/// The error types of the Anthropic Messages API. An upstream body that
/// names one of them keeps it, whatever its status.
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

/// An error response of the provider: status, Anthropic error type,
/// message, and the `retry-after` value the upstream sent, if any.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct OllamaError {
    /// The status the proxy answers with.
    pub(super) status: StatusCode,
    /// The Anthropic error type.
    pub(super) error_type: &'static str,
    /// The message, with the API key removed.
    pub(super) message: String,
    /// The upstream's `retry-after`, passed on unchanged when
    /// [`plain_retry_after`] kept it.
    pub(super) retry_after: Option<HeaderValue>,
}

impl OllamaError {
    fn new(status: StatusCode, error_type: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            error_type,
            message: message.into(),
            retry_after: None,
        }
    }

    /// The same error with `redact` applied to its message.
    pub(super) fn redacted(mut self, redact: &dyn Fn(&str) -> String) -> Self {
        self.message = redact(&self.message);
        self
    }

    /// The Anthropic error body as one value, as a capture records it.
    pub(super) fn body(&self) -> Value {
        serde_json::json!({
            "type": "error",
            "error": {"type": self.error_type, "message": &self.message},
        })
    }
}

impl IntoResponse for OllamaError {
    fn into_response(self) -> Response {
        let response = json_error(self.status, self.error_type, self.message);
        match self.retry_after {
            Some(retry_after) => ([(RETRY_AFTER, retry_after)], response).into_response(),
            None => response,
        }
    }
}

/// What the hints of a 401 and a 404 name: the setting the key came from
/// and the model the client asked for.
#[derive(Debug, Clone, Copy)]
pub(super) struct Hints<'a> {
    /// The setting that supplied the key, never the key.
    pub(super) key_setting: &'a str,
    /// The model name the client sent, `[1m]` removed.
    pub(super) requested_model: &'a str,
}

/// The longest `retry-after` value passed on to the client.
const MAX_RETRY_AFTER_BYTES: usize = 64;

/// The upstream's `retry-after`, or `None` when it is absent, not plain or
/// holds the key: a value is kept only when it is not empty, at most 64
/// bytes, made of ASCII letters, digits, spaces, commas and colons, and left
/// unchanged by `redact`. Those are the characters of an HTTP date such as
/// `Sun, 06 Nov 1994 08:49:37 GMT`, and they include the digits of a number
/// of seconds, the other form HTTP defines. Anything else could carry bytes
/// a client shows unfiltered. A key may consist of the same characters, so
/// a value that `redact` would change is dropped rather than passed on.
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

/// Maps a non-success upstream answer. `body` is `None` when it could not
/// be read whole within the limits; the status alone then decides.
pub(super) fn upstream_error(
    status: StatusCode,
    retry_after: Option<HeaderValue>,
    body: Option<&[u8]>,
    hints: &Hints<'_>,
    redact: &dyn Fn(&str) -> String,
) -> OllamaError {
    // The body is read as JSON whatever its content-type says: Ollama
    // Cloud sends an Anthropic error body as `text/html` for an unknown
    // model.
    let value = body.and_then(|body| serde_json::from_slice::<Value>(body).ok());
    let (named_type, text) = value.as_ref().map(error_fields).unwrap_or_default();
    let error_type = named_type.unwrap_or_else(|| type_for_status(status));
    OllamaError {
        status,
        error_type,
        message: without_control_characters(&redact(&message(status, text, hints))),
        retry_after,
    }
}

/// Maps a success answer whose body is an Anthropic error object: the
/// status comes from its type, since a client reads errors from the status.
pub(super) fn error_in_success_body(
    value: &Value,
    retry_after: Option<HeaderValue>,
    hints: &Hints<'_>,
    redact: &dyn Fn(&str) -> String,
) -> OllamaError {
    let (named_type, text) = error_fields(value);
    let error_type = named_type.unwrap_or("api_error");
    let status = status_for_error_type(error_type);
    OllamaError {
        status,
        error_type,
        message: without_control_characters(&redact(&message(status, text, hints))),
        retry_after,
    }
}

/// `text` with every control character (below 0x20, 0x7f, and 0x80 to 0x9f)
/// replaced by a space, so upstream text shown on a terminal cannot move
/// the cursor, recolour the screen or start a new log line.
fn without_control_characters(text: &str) -> String {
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

/// Whether `value` is an Anthropic error object, `{"type": "error", ...}`.
pub(super) fn is_error_body(value: &Value) -> bool {
    value.get("type").and_then(Value::as_str) == Some("error")
}

/// The status for an Anthropic error type found in a success body. An
/// unknown type and `api_error` are an upstream failure, 502.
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

/// The Anthropic error type for an upstream status whose body names none.
fn type_for_status(status: StatusCode) -> &'static str {
    match status.as_u16() {
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        529 => "overloaded_error",
        400..=499 => "invalid_request_error",
        _ => "api_error",
    }
}

/// The known error type and the text of an upstream error body: the
/// Anthropic form `{"type": "error", "error": {"type", "message"}}`, or
/// Ollama's own `{"error": "<text>"}`.
fn error_fields(value: &Value) -> (Option<&'static str>, Option<&str>) {
    match value.get("error") {
        Some(Value::Object(error)) if is_error_body(value) => {
            let named = error
                .get("type")
                .and_then(Value::as_str)
                .and_then(|named| KNOWN_ERROR_TYPES.into_iter().find(|known| *known == named));
            (named, non_blank(error.get("message")))
        }
        Some(text @ Value::String(_)) => (None, non_blank(Some(text))),
        _ => (None, None),
    }
}

fn non_blank(value: Option<&Value>) -> Option<&str> {
    value
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
}

/// The upstream text, or the status when there is none, followed by what
/// the operator can do about a 401 or a 404.
fn message(status: StatusCode, text: Option<&str>, hints: &Hints<'_>) -> String {
    let base = match text {
        Some(text) => text.to_string(),
        None => format!("Ollama Cloud answered HTTP {}", status.as_u16()),
    };
    let separator = if base.ends_with(['.', '!', '?']) {
        " "
    } else {
        ". "
    };
    match status.as_u16() {
        401 => format!(
            "{base}{separator}Check the API key in {}, or create one at {KEY_PAGE}",
            hints.key_setting
        ),
        404 => format!(
            "{base}{separator}Ollama Cloud did not find the model of {}; run `claude-code-proxy models` to list the models it serves",
            hints.requested_model
        ),
        _ => base,
    }
}

fn overloaded() -> StatusCode {
    StatusCode::from_u16(529).expect("529 is a valid status code")
}

/// The provider is on but one of its settings is invalid.
pub(super) fn invalid_settings(error: &ConfigError) -> OllamaError {
    OllamaError::new(
        StatusCode::INTERNAL_SERVER_ERROR,
        "api_error",
        error.to_string(),
    )
}

/// The text of a request sent while no setting supplies a key.
pub(super) fn missing_key_message() -> String {
    format!(
        "Ollama Cloud API key is not configured. Set {KEY_SETTINGS} to a key created at {KEY_PAGE}"
    )
}

/// No setting supplies a key.
pub(super) fn missing_key() -> OllamaError {
    OllamaError::new(
        StatusCode::UNAUTHORIZED,
        "authentication_error",
        missing_key_message(),
    )
}

/// A model name that is not `ollama/<name>`.
pub(super) fn invalid_model(requested: &str) -> OllamaError {
    OllamaError::new(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        format!("Ollama Cloud models are named ollama/<model name>, not '{requested}'"),
    )
}

/// The request could not be serialised.
pub(super) fn unserialisable() -> OllamaError {
    OllamaError::new(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        "The request could not be serialised for Ollama Cloud",
    )
}

/// The HTTP client could not be built.
pub(super) fn client_unavailable() -> OllamaError {
    OllamaError::new(
        StatusCode::INTERNAL_SERVER_ERROR,
        "api_error",
        "Could not build the Ollama Cloud HTTP client",
    )
}

/// The connection to the upstream failed before response headers arrived.
pub(super) fn unreachable(base_url: &str) -> OllamaError {
    OllamaError::new(
        StatusCode::BAD_GATEWAY,
        "api_error",
        format!("Could not reach Ollama Cloud at {base_url}"),
    )
}

/// No response headers within the deadline.
pub(super) fn header_timeout(seconds: f64) -> OllamaError {
    OllamaError::new(
        StatusCode::GATEWAY_TIMEOUT,
        "api_error",
        format!("Ollama Cloud sent no response headers within {seconds}s"),
    )
}

/// A redirect, which is not followed: the request carries the key. The
/// upstream's `retry-after` is kept.
pub(super) fn redirect(status: StatusCode, retry_after: Option<HeaderValue>) -> OllamaError {
    OllamaError {
        retry_after,
        ..OllamaError::new(
            StatusCode::BAD_GATEWAY,
            "api_error",
            format!(
                "Ollama Cloud answered with a redirect (HTTP {}); the proxy does not follow it with the API key",
                status.as_u16()
            ),
        )
    }
}

/// A response body that sent nothing for the idle deadline.
pub(super) fn idle_timeout(seconds: f64) -> OllamaError {
    OllamaError::new(
        StatusCode::GATEWAY_TIMEOUT,
        "api_error",
        format!("Ollama Cloud sent nothing for {seconds}s while the response was read"),
    )
}

/// A response body whose connection broke off.
pub(super) fn body_broken() -> OllamaError {
    OllamaError::new(
        StatusCode::BAD_GATEWAY,
        "api_error",
        "The Ollama Cloud response broke off",
    )
}

/// A response body over the buffered limit.
pub(super) fn too_large(limit_mib: usize) -> OllamaError {
    OllamaError::new(
        StatusCode::BAD_GATEWAY,
        "api_error",
        format!("The Ollama Cloud response exceeds {limit_mib} MiB"),
    )
}

/// A response to a request without `stream` that is not JSON.
pub(super) fn not_json() -> OllamaError {
    OllamaError::new(
        StatusCode::BAD_GATEWAY,
        "api_error",
        "Ollama Cloud returned a response that is not JSON",
    )
}

/// A stream was asked for and the upstream answered with something else.
pub(super) fn stream_expected() -> OllamaError {
    OllamaError::new(
        StatusCode::BAD_GATEWAY,
        "api_error",
        "A stream was requested, but Ollama Cloud returned a body that is not a stream",
    )
}

/// No stream was asked for and the upstream answered with one.
pub(super) fn stream_unexpected() -> OllamaError {
    OllamaError::new(
        StatusCode::BAD_GATEWAY,
        "api_error",
        "No stream was requested, but Ollama Cloud returned a stream",
    )
}

#[cfg(test)]
#[path = "errors_tests.rs"]
mod tests;

//! Maps Gemini Interactions failures to Anthropic errors without I/O.

use std::time::{Duration, SystemTime};

use http::{HeaderMap, StatusCode, header::RETRY_AFTER};
use serde_json::Value;

use crate::anthropic::sse::SseEvent;
use crate::provider::{ProviderError, ProviderErrorKind};
use crate::providers::vertex::{client::UpstreamErrorDetail, status_for_error_type};

use super::config::ApiKeySource;
use super::translate::{
    reducer::Failure,
    render,
    request::RequestError,
    wire::{UpstreamError, WireError},
};

const MAX_RETRY_AFTER_SECS: u64 = 86_400;

/// What the client needs to know about a failure before accepting the response body.
pub(super) struct HttpFailure {
    /// The translated error returned to the caller if no retry takes place.
    pub error: ProviderError,
    /// Whether the request may be retried before the commit point.
    pub retryable: bool,
    /// The earliest delay the upstream asks the client to observe before retrying.
    pub wait_floor: Option<Duration>,
}

/// Context for giving actionable error messages without exposing credentials.
pub(super) struct Hints {
    /// The setting that supplied the API key, if known.
    pub key_source: Option<ApiKeySource>,
}

/// Translates a non-success HTTP response, ignoring its body if it was cut short.
pub(super) fn http_failure(
    status: StatusCode,
    headers: &HeaderMap,
    body: &[u8],
    complete: bool,
    now: SystemTime,
    hints: &Hints,
    sanitize: &dyn Fn(&str) -> String,
) -> HttpFailure {
    let detail = if complete {
        UpstreamErrorDetail::parse(body, None, &[])
    } else {
        UpstreamErrorDetail::default()
    };
    let value = complete
        .then(|| serde_json::from_slice::<Value>(body).ok())
        .flatten();
    let object = value.as_ref().and_then(|value| match value {
        Value::Array(items) => items.first()?.get("error"),
        other => other.get("error"),
    });
    let code = object
        .and_then(|object| object.get("code")?.as_str())
        .or(detail.status.as_deref());
    // Pass the original text, not Vertex's bounded copy, so the sanitizer can
    // recognize a secret even if it crosses the bound of that copy.
    let message = detail
        .message
        .as_ref()
        .and_then(|_| object?.get("message")?.as_str());
    let retry_after = retry_after_secs(headers, detail.retry_after_secs, now);
    let mut error = mapped_error(Some(status), code, message, hints, sanitize);
    if error.kind == ProviderErrorKind::RateLimit {
        error.retry_after = retry_after.map(|secs| secs.to_string());
    }
    HttpFailure {
        error,
        retryable: status.is_server_error(),
        wait_floor: retry_after.map(Duration::from_secs),
    }
}

/// A connect, send or TLS failure before response headers arrived.
pub(super) fn transport_failure() -> HttpFailure {
    HttpFailure {
        error: api_error("Could not send the request to the Gemini API."),
        retryable: true,
        wait_floor: None,
    }
}

/// Translates an upstream `error` event using its code rather than an HTTP status.
pub(super) fn upstream_event(
    error: &UpstreamError,
    hints: &Hints,
    sanitize: &dyn Fn(&str) -> String,
) -> ProviderError {
    let (code, message) = error.untrusted_code_and_message();
    mapped_error(None, code, message, hints, sanitize)
}

/// Translates a response reducer failure before writing it to the client.
pub(super) fn reduction_failure(
    failure: &Failure,
    hints: &Hints,
    sanitize: &dyn Fn(&str) -> String,
) -> ProviderError {
    match failure {
        Failure::Upstream(error) => upstream_event(error, hints, sanitize),
        Failure::Wire(WireError::Unsupported(kind, name)) => {
            api_error(format!("unsupported Gemini {kind}: {}", sanitize(name)))
        }
        Failure::Deadline => ProviderError::new(
            StatusCode::GATEWAY_TIMEOUT,
            ProviderErrorKind::Api,
            failure.to_string(),
        ),
        Failure::Status(_)
        | Failure::Wire(_)
        | Failure::Protocol(_)
        | Failure::Empty
        | Failure::EmptyIncomplete
        | Failure::Overflow
        | Failure::Broken => api_error(failure.to_string()),
    }
}

/// Translates a local request validation failure.
pub(super) fn request_error(error: &RequestError) -> ProviderError {
    ProviderError::new(
        StatusCode::BAD_REQUEST,
        ProviderErrorKind::InvalidRequest,
        error.to_string(),
    )
}

/// Reports invalid upstream SSE framing without forwarding the broken frame.
pub(super) fn malformed_stream() -> ProviderError {
    api_error("Malformed Gemini API event stream.")
}

/// Returns a bounded whole-second delay, preferring the header over RetryInfo.
pub(super) fn retry_after_secs(
    headers: &HeaderMap,
    body_delay_secs: Option<u64>,
    now: SystemTime,
) -> Option<u64> {
    let header = headers
        .get(RETRY_AFTER)
        .and_then(|value| value.to_str().ok())
        .map(str::trim);
    let delay = header.and_then(|value| {
        if value.bytes().all(|byte| byte.is_ascii_digit()) {
            return UpstreamErrorDetail::parse(b"", Some(value), &[]).retry_after_secs;
        }
        let delay = httpdate::parse_http_date(value)
            .ok()?
            .duration_since(now)
            .ok()?;
        delay
            .as_secs()
            .checked_add(u64::from(delay.subsec_nanos() != 0))
    });
    let valid = |secs: &u64| *secs <= MAX_RETRY_AFTER_SECS;
    delay
        .filter(valid)
        .or_else(|| body_delay_secs.filter(valid))
}

/// Renders an Anthropic SSE error after the stream's commit point.
pub(super) fn sse_error(error: &ProviderError) -> SseEvent {
    render::error(error.error_type(), &error.message)
}

fn mapped_error(
    http_status: Option<StatusCode>,
    code: Option<&str>,
    message: Option<&str>,
    hints: &Hints,
    sanitize: &dyn Fn(&str) -> String,
) -> ProviderError {
    let code_status = match code {
        Some(
            "invalid_request"
            | "parameter_unknown"
            | "out_of_range"
            | "failed_precondition"
            | "bad_request",
        ) => Some(StatusCode::BAD_REQUEST),
        Some("model_not_found") => Some(StatusCode::NOT_FOUND),
        Some("payload_too_large" | "request_entity_too_large") => {
            Some(StatusCode::PAYLOAD_TOO_LARGE)
        }
        Some("authentication" | "unauthorized") => Some(StatusCode::UNAUTHORIZED),
        Some("payment_required") => Some(StatusCode::PAYMENT_REQUIRED),
        Some("permission_denied" | "forbidden") => Some(StatusCode::FORBIDDEN),
        Some(
            "rate_limit_exceeded"
            | "quota_exceeded"
            | "too_many_requests"
            | "RESOURCE_EXHAUSTED"
            | "resource_exhausted",
        ) => Some(StatusCode::TOO_MANY_REQUESTS),
        _ => None,
    };
    let status = match http_status {
        // Bodies cannot reclassify throttling, timeouts, conflicts or server-side failures.
        Some(status)
            if matches!(
                status,
                StatusCode::TOO_MANY_REQUESTS | StatusCode::REQUEST_TIMEOUT | StatusCode::CONFLICT
            ) || status.is_server_error() =>
        {
            Some(status)
        }
        _ => code_status.or(http_status),
    };
    let (error_type, hint) = match status {
        Some(StatusCode::BAD_REQUEST | StatusCode::PAYLOAD_TOO_LARGE) => ("invalid_request_error", None),
        Some(StatusCode::NOT_FOUND) if code == Some("model_not_found") => (
            "invalid_request_error",
            Some("Check the model name after `google-ai/`.".to_owned()),
        ),
        Some(StatusCode::UNAUTHORIZED) => (
            "authentication_error",
            hints.key_source.map(|source| format!("Check the API key supplied by {}.", source.setting())),
        ),
        Some(StatusCode::PAYMENT_REQUIRED) => (
            "permission_error",
            Some("Gemini API prepaid credits are depleted.".to_owned()),
        ),
        Some(StatusCode::FORBIDDEN) => ("permission_error", None),
        Some(StatusCode::TOO_MANY_REQUESTS) => (
            "rate_limit_error",
            Some("If this is the Gemini API spend cap (Tier 1: $10 per 10-minute window), wait for the spending window to clear before retrying.".to_owned()),
        ),
        // Do not turn a client mistake into a 5xx that Claude Code will retry.
        _ if http_status.is_some_and(|status| {
            status.is_client_error()
                && !matches!(status, StatusCode::REQUEST_TIMEOUT | StatusCode::CONFLICT)
        }) => ("invalid_request_error", None),
        _ => ("api_error", None),
    };
    let mut message = message
        .map(sanitize)
        .filter(|text| !text.trim().is_empty())
        .unwrap_or_else(|| {
            http_status.map_or_else(
                || "Gemini API reported an error.".to_owned(),
                |status| format!("Gemini API returned HTTP {}.", status.as_u16()),
            )
        });
    if let Some(hint) = hint {
        message.truncate(message.trim_end().len());
        if !message.ends_with(['.', '?', '!']) {
            message.push('.');
        }
        message.push(' ');
        message.push_str(&hint);
    }
    let (status, kind) = status_for_error_type(error_type);
    let mut error = ProviderError::new(status, kind, message);
    error.code = code.map(|value| {
        let mut sanitized = sanitize(value);
        sanitized.truncate(sanitized.floor_char_boundary(64));
        sanitized
    });
    error
}

fn api_error(message: impl Into<String>) -> ProviderError {
    let (status, kind) = status_for_error_type("api_error");
    ProviderError::new(status, kind, message)
}

#[cfg(test)]
#[path = "errors_tests.rs"]
mod tests;

use std::cell::RefCell;
use std::time::UNIX_EPOCH;

use http::HeaderValue;
use serde_json::json;

use super::*;
use crate::providers::google_ai::{
    config::UnknownPolicy,
    translate::wire::{Classifier, Event, Frame, Status, classify_frame},
};
use crate::providers::vertex::sanitize::sanitize_vertex_text;

const NO_HINTS: Hints = Hints { key_source: None };
const MESSAGE: &str = "Synthetic upstream detail.";

fn http_error(status: u16, body: &str) -> HttpFailure {
    http_failure(
        StatusCode::from_u16(status).expect("valid fixture status"),
        &HeaderMap::new(),
        body.as_bytes(),
        true,
        UNIX_EPOCH,
        &NO_HINTS,
        &str::to_owned,
    )
}

fn classify_error_frame(data: String) -> Event {
    let event = SseEvent {
        event: Some("error".into()),
        data,
    };
    classify_frame(
        &mut Classifier::new(UnknownPolicy::Fail, 8),
        Frame::Sse(&event),
    )
    .event
}

fn upstream_error(code: &str, message: &str) -> UpstreamError {
    let event = classify_error_frame(
        json!({"event_type":"error","error":{"code":code,"message":message}}).to_string(),
    );
    let Event::UpErr(error) = event else {
        panic!("expected upstream error event, got {event:?}");
    };
    error
}

#[test]
fn maps_http_and_stream_error_codes_to_the_same_anthropic_types() {
    use ProviderErrorKind::{Api, Authentication, InvalidRequest, Permission, RateLimit};

    for (code, upstream_status, downstream_status, kind) in [
        ("invalid_request", 400, 400, InvalidRequest),
        ("parameter_unknown", 400, 400, InvalidRequest),
        ("failed_precondition", 400, 400, InvalidRequest),
        ("out_of_range", 416, 400, InvalidRequest),
        ("model_not_found", 404, 400, InvalidRequest),
        ("payload_too_large", 413, 400, InvalidRequest),
        ("authentication", 401, 401, Authentication),
        ("payment_required", 402, 403, Permission),
        ("permission_denied", 403, 403, Permission),
        ("rate_limit_exceeded", 429, 429, RateLimit),
        ("quota_exceeded", 429, 429, RateLimit),
        ("too_many_requests", 429, 429, RateLimit),
        ("RESOURCE_EXHAUSTED", 429, 429, RateLimit),
        ("api_error", 500, 502, Api),
        ("unimplemented", 501, 502, Api),
        ("service_unavailable", 503, 502, Api),
        ("deadline_exceeded", 504, 502, Api),
        ("gateway_timeout", 504, 502, Api),
    ] {
        let body = json!({"error":{"code":code,"message":MESSAGE}}).to_string();
        let http = http_error(upstream_status, &body);
        let sse = upstream_event(&upstream_error(code, MESSAGE), &NO_HINTS, &str::to_owned);
        for error in [http.error, sse] {
            assert_eq!(error.status.as_u16(), downstream_status, "{code}");
            assert_eq!(error.kind, kind, "{code}");
            assert_eq!(error.code.as_deref(), Some(code));
            assert!(error.message.starts_with(MESSAGE), "{code}: {error:?}");
        }
    }
}

#[test]
fn unknown_codes_and_non_json_bodies_fall_back_to_the_http_status() {
    for (status, kind) in [
        (400, ProviderErrorKind::InvalidRequest),
        (401, ProviderErrorKind::Authentication),
        (402, ProviderErrorKind::Permission),
        (403, ProviderErrorKind::Permission),
        (408, ProviderErrorKind::Api),
        (409, ProviderErrorKind::Api),
        (413, ProviderErrorKind::InvalidRequest),
        (429, ProviderErrorKind::RateLimit),
        (503, ProviderErrorKind::Api),
    ] {
        let with_code = http_error(status, r#"{"error":{"code":"unrecognized"}}"#);
        let non_json = http_error(status, "not a JSON response");
        for error in [with_code.error, non_json.error] {
            assert_eq!(error.kind, kind, "{status}: {error:?}");
            assert!(
                error
                    .message
                    .starts_with(&format!("Gemini API returned HTTP {status}.")),
                "{error:?}"
            );
        }
    }
    let Event::Invalid(wire) = classify_error_frame("invalid JSON".into()) else {
        panic!("non-JSON error frame did not become a wire failure");
    };
    let error = reduction_failure(&Failure::Wire(wire), &NO_HINTS, &str::to_owned);
    assert_eq!(error.status, StatusCode::BAD_GATEWAY);
    assert_eq!(error.kind, ProviderErrorKind::Api);
    assert!(!error.message.contains("invalid JSON"));
}

#[test]
fn unlisted_http_client_errors_are_invalid_requests_without_a_model_hint() {
    for (status, body) in [
        (
            404,
            r#"{"error":{"code":"not_found","message":"Wrong resource."}}"#,
        ),
        (404, ""),
        (405, ""),
        (410, ""),
        (
            418,
            r#"{"error":{"code":"unknown_error","message":"Unknown error."}}"#,
        ),
        (422, ""),
    ] {
        let failure = http_error(status, body);
        assert_eq!(
            failure.error.status,
            StatusCode::BAD_REQUEST,
            "{status}: {body}"
        );
        assert_eq!(
            failure.error.kind,
            ProviderErrorKind::InvalidRequest,
            "{status}: {body}"
        );
        assert!(!failure.retryable, "{status}: {body}");
        assert!(
            !failure.error.message.contains("google-ai/"),
            "{status}: {body}"
        );
    }
}

#[test]
fn http_request_timeout_and_conflict_are_non_retryable_api_errors() {
    for status in [408, 409] {
        for body in [
            "",
            r#"{"error":{"code":"invalid_request"}}"#,
            r#"{"error":{"code":"rate_limit_exceeded"}}"#,
            r#"{"error":{"code":"unknown_code"}}"#,
        ] {
            let failure = http_error(status, body);
            assert_eq!(
                failure.error.status,
                StatusCode::BAD_GATEWAY,
                "{status}: {body}"
            );
            assert_eq!(
                failure.error.kind,
                ProviderErrorKind::Api,
                "{status}: {body}"
            );
            assert_eq!(failure.error.retry_after, None, "{status}: {body}");
            assert!(!failure.retryable, "{status}: {body}");
        }
    }
}

#[test]
fn unknown_stream_error_codes_remain_api_errors() {
    let failure = upstream_event(
        &upstream_error("unknown_error", MESSAGE),
        &NO_HINTS,
        &str::to_owned,
    );
    assert_eq!(failure.status, StatusCode::BAD_GATEWAY);
    assert_eq!(failure.kind, ProviderErrorKind::Api);
    assert_eq!(failure.message, MESSAGE);
}

#[test]
fn authentication_error_names_the_setting_that_supplied_the_key() {
    for (source, setting) in [
        (ApiKeySource::ProxyEnv, "CCP_GOOGLE_AI_API_KEY"),
        (ApiKeySource::GeminiEnv, "GEMINI_API_KEY"),
        (ApiKeySource::File, "googleAi.apiKey"),
    ] {
        let hints = Hints {
            key_source: Some(source),
        };
        let http = http_failure(
            StatusCode::UNAUTHORIZED,
            &HeaderMap::new(),
            br#"{"error":{"code":"authentication","message":"Rejected the key."}}"#,
            true,
            UNIX_EPOCH,
            &hints,
            &str::to_owned,
        );
        let sse = upstream_event(
            &upstream_error("authentication", MESSAGE),
            &hints,
            &str::to_owned,
        );
        for error in [http.error, sse] {
            assert!(
                error
                    .message
                    .ends_with(&format!("Check the API key supplied by {setting}.")),
                "{error:?}"
            );
        }
    }
}

#[test]
fn billing_and_model_errors_add_actionable_hints() {
    for (status, code, hint) in [
        (402, "payment_required", "prepaid credits are depleted."),
        (
            404,
            "model_not_found",
            "Check the model name after `google-ai/`.",
        ),
    ] {
        let body = json!({"error":{"code":code,"message":MESSAGE}}).to_string();
        let http = http_error(status, &body);
        let sse = upstream_event(&upstream_error(code, MESSAGE), &NO_HINTS, &str::to_owned);
        for error in [http.error, sse] {
            assert!(error.message.ends_with(hint), "{error:?}");
        }
    }
}

#[test]
fn all_rate_limits_are_final_and_append_one_conditional_spend_cap_sentence() {
    for code in [
        "rate_limit_exceeded",
        "quota_exceeded",
        "too_many_requests",
        "RESOURCE_EXHAUSTED",
        "resource_exhausted",
    ] {
        let mut headers = HeaderMap::new();
        headers.insert(RETRY_AFTER, HeaderValue::from_static("4"));
        let body = json!({"error":{"code":code,"message":MESSAGE}}).to_string();
        let http = http_failure(
            StatusCode::TOO_MANY_REQUESTS,
            &headers,
            body.as_bytes(),
            true,
            UNIX_EPOCH,
            &NO_HINTS,
            &str::to_owned,
        );
        assert!(!http.retryable, "{code}");
        assert_eq!(http.error.retry_after.as_deref(), Some("4"), "{code}");
        let sse = upstream_event(&upstream_error(code, MESSAGE), &NO_HINTS, &str::to_owned);
        assert_eq!(sse.retry_after, None);
        for error in [http.error, sse] {
            assert_eq!(error.kind, ProviderErrorKind::RateLimit);
            let hint = error
                .message
                .strip_prefix(MESSAGE)
                .expect("upstream detail present")
                .trim_start();
            assert!(
                hint.starts_with(
                    "If this is the Gemini API spend cap (Tier 1: $10 per 10-minute window),"
                ),
                "{hint:?}"
            );
            assert!(
                hint.ends_with('.') && hint.matches('.').count() == 1,
                "{hint:?}"
            );
        }
    }
}

#[test]
fn retry_after_prefers_integer_then_http_date_then_retry_info_and_rejects_invalid_delays() {
    let now = UNIX_EPOCH + Duration::from_millis(250);
    for (header, retry_info, expected) in [
        (Some("7"), Some("3.5s"), Some("7")),
        (
            Some("Thu, 01 Jan 1970 00:00:05 GMT"),
            Some("30s"),
            Some("5"),
        ),
        (None, Some("3.5s"), Some("4")),
        (Some("3.5"), None, None),
        (Some("3.5"), Some("4s"), Some("4")),
        (Some("-1"), None, None),
        (Some("+1"), None, None),
        (Some("0"), Some("10s"), Some("0")),
        (Some("86400"), None, Some("86400")),
        (Some("86401"), None, None),
        (Some("Thu, 01 Jan 1970 00:00:00 GMT"), Some("6s"), Some("6")),
        (Some("Fri, 02 Jan 1970 00:00:01 GMT"), None, None),
        (None, Some("-0.25s"), None),
        (None, Some("86400.1s"), None),
    ] {
        let mut headers = HeaderMap::new();
        if let Some(header) = header {
            headers.insert(RETRY_AFTER, HeaderValue::from_static(header));
        }
        let body = json!({"error":{"details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":retry_info}]}}).to_string();
        let failure = http_failure(
            StatusCode::TOO_MANY_REQUESTS,
            &headers,
            body.as_bytes(),
            true,
            now,
            &NO_HINTS,
            &str::to_owned,
        );
        assert_eq!(
            failure.error.retry_after.as_deref(),
            expected,
            "header {header:?}, RetryInfo {retry_info:?}"
        );
    }
}

#[test]
fn only_http_server_errors_and_transport_failures_are_retryable() {
    for status in 300..=599 {
        let failure = http_error(status, "");
        assert_eq!(failure.retryable, status >= 500, "{status}");
    }
    let mut headers = HeaderMap::new();
    headers.insert(RETRY_AFTER, HeaderValue::from_static("2"));
    let failure = http_failure(
        StatusCode::SERVICE_UNAVAILABLE,
        &headers,
        b"",
        true,
        UNIX_EPOCH,
        &NO_HINTS,
        &str::to_owned,
    );
    assert!(failure.retryable);
    assert_eq!(failure.wait_floor, Some(Duration::from_secs(2)));
    assert_eq!(failure.error.retry_after, None);

    let transport = transport_failure();
    assert!(transport.retryable);
    assert_eq!(transport.wait_floor, None);
    assert_eq!(transport.error.status, StatusCode::BAD_GATEWAY);
    assert_eq!(transport.error.kind, ProviderErrorKind::Api);
}

#[test]
fn incomplete_bodies_do_not_supply_a_code_message_or_retry_info() {
    let body = br#"{"error":{"code":"authentication","message":"do not include this","details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"5s"}]}}"#;
    let no_sanitize = |_: &str| panic!("a cut body should not be passed to the sanitizer");
    let failure = http_failure(
        StatusCode::BAD_REQUEST,
        &HeaderMap::new(),
        body,
        false,
        UNIX_EPOCH,
        &NO_HINTS,
        &no_sanitize,
    );
    assert_eq!(failure.error.kind, ProviderErrorKind::InvalidRequest);
    assert_eq!(failure.error.message, "Gemini API returned HTTP 400.");
    assert_eq!(failure.error.code, None);
    assert_eq!(failure.wait_floor, None);
}

#[test]
fn every_reducer_failure_has_the_expected_status_and_kind() {
    for (failure, status, kind) in [
        (
            Failure::Upstream(upstream_error("quota_exceeded", MESSAGE)),
            StatusCode::TOO_MANY_REQUESTS,
            ProviderErrorKind::RateLimit,
        ),
        (
            Failure::Status(Status::Failed),
            StatusCode::BAD_GATEWAY,
            ProviderErrorKind::Api,
        ),
        (
            Failure::Wire(WireError::Malformed("step")),
            StatusCode::BAD_GATEWAY,
            ProviderErrorKind::Api,
        ),
        (
            Failure::Protocol("step ended before it began"),
            StatusCode::BAD_GATEWAY,
            ProviderErrorKind::Api,
        ),
        (
            Failure::Empty,
            StatusCode::BAD_GATEWAY,
            ProviderErrorKind::Api,
        ),
        (
            Failure::EmptyIncomplete,
            StatusCode::BAD_GATEWAY,
            ProviderErrorKind::Api,
        ),
        (
            Failure::Overflow,
            StatusCode::BAD_GATEWAY,
            ProviderErrorKind::Api,
        ),
        (
            Failure::Broken,
            StatusCode::BAD_GATEWAY,
            ProviderErrorKind::Api,
        ),
        (
            Failure::Deadline,
            StatusCode::GATEWAY_TIMEOUT,
            ProviderErrorKind::Api,
        ),
    ] {
        let error = reduction_failure(&failure, &NO_HINTS, &str::to_owned);
        assert_eq!((error.status, error.kind), (status, kind), "{failure:?}");
    }
}

#[test]
fn untrusted_code_message_and_discriminator_are_redacted_in_all_outputs() {
    let key = "synthetic-gemini-key-0123456789abcdef";
    let prefix = &key[..12];
    let code = format!("unknown:{key}:{prefix}");
    let message = format!("Echoed key {key} and prefix {prefix}");
    let sanitize = |text: &str| sanitize_vertex_text(text, &[key, prefix]);
    let body = json!({"error":{"code":code,"message":message}}).to_string();
    let http = http_failure(
        StatusCode::BAD_REQUEST,
        &HeaderMap::new(),
        body.as_bytes(),
        true,
        UNIX_EPOCH,
        &NO_HINTS,
        &sanitize,
    );
    let stream = upstream_event(&upstream_error(&code, &message), &NO_HINTS, &sanitize);
    let wire = reduction_failure(
        &Failure::Wire(WireError::Unsupported("step type", message)),
        &NO_HINTS,
        &sanitize,
    );
    for error in [http.error, stream, wire] {
        for text in [
            error.message.as_str(),
            error.code.as_deref().unwrap_or_default(),
            error.param.as_deref().unwrap_or_default(),
            &format!("{error:?}"),
            &sse_error(&error).data,
        ] {
            assert!(!text.contains(key), "{text:?}");
            assert!(!text.contains(prefix), "{text:?}");
        }
        assert!(error.message.contains("[redacted]"), "{error:?}");
    }
}

#[test]
fn mapper_passes_both_raw_fields_through_the_supplied_sanitizer() {
    let code = "untrusted_code";
    let inputs = RefCell::new(Vec::new());
    let sanitizer = |text: &str| {
        inputs.borrow_mut().push(text.to_owned());
        format!("sanitized({})", text.len())
    };
    let upstream = upstream_error(code, MESSAGE);
    let body = json!({"error":{"code":code,"message":MESSAGE}}).to_string();
    for error in [
        upstream_event(&upstream, &NO_HINTS, &sanitizer),
        http_failure(
            StatusCode::BAD_REQUEST,
            &HeaderMap::new(),
            body.as_bytes(),
            true,
            UNIX_EPOCH,
            &NO_HINTS,
            &sanitizer,
        )
        .error,
    ] {
        assert_eq!(error.code.as_deref(), Some("sanitized(14)"));
        assert_eq!(error.message, "sanitized(26)");
        assert!(!format!("{error:?}").contains(code));
        assert!(!sse_error(&error).data.contains(MESSAGE));
    }
    let mut seen = inputs.into_inner();
    seen.sort_unstable();
    assert_eq!(seen, [MESSAGE, MESSAGE, code, code]);
}

#[test]
fn request_validation_and_framing_errors_use_local_messages() {
    let request = RequestError::InvalidRequest("Unsupported request parameter");
    let error = request_error(&request);
    assert_eq!(error.status, StatusCode::BAD_REQUEST);
    assert_eq!(error.kind, ProviderErrorKind::InvalidRequest);
    assert_eq!(error.message, request.to_string());

    let framing = malformed_stream();
    assert_eq!(framing.status, StatusCode::BAD_GATEWAY);
    assert_eq!(framing.kind, ProviderErrorKind::Api);
    assert_eq!(framing.message, "Malformed Gemini API event stream.");
}

#[test]
fn sse_failure_uses_anthropic_error_event_and_preserves_the_error_type_and_message() {
    let event = sse_error(&upstream_event(
        &upstream_error("permission_denied", MESSAGE),
        &NO_HINTS,
        &str::to_owned,
    ));
    assert_eq!(event.event.as_deref(), Some("error"));
    let data: Value = serde_json::from_str(&event.data).expect("JSON error event");
    assert_eq!(
        data,
        json!({"type":"error","error":{"type":"permission_error","message":MESSAGE}})
    );
}

#[test]
fn upstream_error_code_is_capped_on_a_utf8_boundary_after_sanitizing() {
    let long = "x".repeat(10_000);
    let crosses_boundary = format!("{}é beyond", "x".repeat(62));
    let sanitize = |text: &str| format!("_{text}");
    for (code, expected) in [
        (long, format!("_{}", "x".repeat(63))),
        (crosses_boundary, format!("_{}", "x".repeat(62))),
    ] {
        let error = upstream_event(&upstream_error(&code, MESSAGE), &NO_HINTS, &sanitize);
        assert_eq!(error.code.as_deref(), Some(expected.as_str()));
    }
}

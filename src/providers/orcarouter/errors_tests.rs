use serde_json::json;

use super::*;

const SYNTHETIC_KEY: &str = "sk-orca-synthetic-key-0123456789-abcdefghij";

const HINTS: Hints<'static> = Hints {
    key_setting: "ORCAROUTER_API_KEY",
    requested_model: "orcarouter/anthropic/claude-opus-5",
};

fn redact(text: &str) -> String {
    crate::providers::vertex::sanitize::redact_secrets(text, &[SYNTHETIC_KEY])
}

fn status(code: u16) -> StatusCode {
    StatusCode::from_u16(code).unwrap()
}

#[test]
fn parses_anthropic_openai_gateway_and_string_error_shapes() {
    let bodies = [
        json!({"type": "error", "error": {"type": "orcarouter_api_error", "code": "bad_request_body", "message": "upstream says no"}}),
        json!({"error": {"type": "orcarouter_api_error", "code": "bad_request_body", "message": "upstream says no"}}),
        json!({"error": "upstream says no"}),
    ];
    for body in bodies {
        let error = upstream_error(
            status(400),
            None,
            Some(body.to_string().as_bytes()),
            &HINTS,
            &redact,
        );
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
        assert_eq!(error.error_type, "invalid_request_error");
        assert_eq!(error.message, "upstream says no");
    }
}

#[test]
fn preserves_known_anthropic_error_type_even_in_gateway_shape() {
    let body = json!({
        "error": {
            "message": "Prompt exceeded free limit",
            "type": "invalid_request_error",
            "code": "free_rate_limited",
            "metadata": {"reason": "err_free_prompt_cap"}
        }
    });
    let error = upstream_error(
        status(429),
        None,
        Some(body.to_string().as_bytes()),
        &HINTS,
        &redact,
    );
    assert_eq!(error.status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(error.error_type, "invalid_request_error");
    assert_eq!(error.message, "Prompt exceeded free limit");
}

#[test]
fn payment_required_maps_to_permission_error() {
    let body = json!({
        "error": {
            "message": "insufficient quota",
            "type": "orcarouter_api_error",
            "code": "insufficient_user_quota"
        }
    });
    let error = upstream_error(
        status(402),
        None,
        Some(body.to_string().as_bytes()),
        &HINTS,
        &redact,
    );
    assert_eq!(error.status, StatusCode::PAYMENT_REQUIRED);
    assert_eq!(error.error_type, "permission_error");
}

#[test]
fn unauthorized_and_model_not_found_include_actionable_hints() {
    let body_401 =
        json!({"type":"error","error":{"type":"authentication_error","message":"Invalid API key"}});
    let err_401 = upstream_error(
        status(401),
        None,
        Some(body_401.to_string().as_bytes()),
        &HINTS,
        &redact,
    );
    assert_eq!(err_401.error_type, "authentication_error");
    assert!(err_401.message.contains("ORCAROUTER_API_KEY"));
    assert!(
        err_401
            .message
            .contains("claude-code-proxy orcarouter auth login")
    );
    assert!(err_401.message.contains(KEY_PAGE));

    for (code, body) in [
        (
            404,
            json!({"error": {"message": "Not found", "type": "orcarouter_api_error"}}),
        ),
        (
            503,
            json!({"error": {"message": "No channel", "type": "orcarouter_api_error", "code": "model_not_found"}}),
        ),
    ] {
        let err = upstream_error(
            status(code),
            None,
            Some(body.to_string().as_bytes()),
            &HINTS,
            &redact,
        );
        assert!(err.message.contains("orcarouter/anthropic/claude-opus-5"));
        assert!(err.message.contains("claude-code-proxy models"));
    }
}

#[test]
fn retry_after_prefers_plain_header_and_falls_back_to_metadata() {
    let mut headers = HeaderMap::new();
    headers.insert(RETRY_AFTER, HeaderValue::from_static("12"));
    let body = json!({
        "error": {
            "message": "rate limited",
            "type": "rate_limit_error",
            "code": "free_rate_limited",
            "metadata": {"reason": "err_free_rate", "retry_after_seconds": 37}
        }
    });
    let from_header = upstream_error(
        status(429),
        plain_retry_after(&headers, &redact),
        Some(body.to_string().as_bytes()),
        &HINTS,
        &redact,
    );
    assert_eq!(
        from_header
            .retry_after
            .as_ref()
            .and_then(|v| v.to_str().ok()),
        Some("12")
    );

    let from_metadata = upstream_error(
        status(429),
        None,
        Some(body.to_string().as_bytes()),
        &HINTS,
        &redact,
    );
    assert_eq!(
        from_metadata
            .retry_after
            .as_ref()
            .and_then(|v| v.to_str().ok()),
        Some("37")
    );
}

#[test]
fn redacts_secret_and_replaces_control_characters() {
    let body = json!({"error": format!("bad key {SYNTHETIC_KEY}\nnext\x1b[31m")});
    let err = upstream_error(
        status(400),
        None,
        Some(body.to_string().as_bytes()),
        &HINTS,
        &redact,
    );
    assert!(!err.message.contains(SYNTHETIC_KEY));
    assert!(!err.message.chars().any(char::is_control));
}

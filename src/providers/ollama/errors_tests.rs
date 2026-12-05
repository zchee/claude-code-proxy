use axum::body::to_bytes;
use serde_json::json;

use super::*;

const SYNTHETIC_KEY: &str = "Synthetic-Ollama-key-0123456789-abcdefghij";

const HINTS: Hints<'static> = Hints {
    key_setting: "OLLAMA_API_KEY",
    requested_model: "ollama/glm-5.3-flash",
};

fn redact(text: &str) -> String {
    crate::providers::vertex::sanitize::redact_secrets(text, &[SYNTHETIC_KEY])
}

fn status(code: u16) -> StatusCode {
    StatusCode::from_u16(code).unwrap()
}

/// The 404 Ollama Cloud returned for an unknown model when measured. It was
/// served as `text/html; charset=utf-8`, which the mapper must not mind.
const MEASURED_NOT_FOUND: &str = r#"{"type":"error","error":{"type":"not_found_error","message":"model \"no-such-model-for-probe\" not found. Try glm-5.3-flash:cloud."},"request_id":"req_63308f983a8504b198dc0569"}"#;

/// The 401 Ollama Cloud returned for a wrong key when measured.
const MEASURED_UNAUTHORIZED: &str = r#"{"type":"error","error":{"type":"authentication_error","message":"Unauthorized"},"request_id":"req_ab2b080d3a03b9c42e6fccc6"}"#;

#[test]
fn every_status_keeps_its_value_and_takes_the_type_of_the_table_in_both_body_forms() {
    let table = [
        (400, "invalid_request_error"),
        (401, "authentication_error"),
        (402, "invalid_request_error"),
        (403, "permission_error"),
        (404, "not_found_error"),
        (408, "invalid_request_error"),
        (413, "request_too_large"),
        (422, "invalid_request_error"),
        (429, "rate_limit_error"),
        (500, "api_error"),
        (502, "api_error"),
        (503, "api_error"),
        (529, "overloaded_error"),
    ];
    // An Anthropic body whose type is not a known one, and Ollama's own form.
    let bodies = [
        json!({"type": "error", "error": {"type": "synthetic_unknown_error", "message": "upstream says no"}}),
        json!({"error": "upstream says no"}),
    ];
    for (code, expected_type) in table {
        for body in &bodies {
            let error = upstream_error(
                status(code),
                None,
                Some(body.to_string().as_bytes()),
                &HINTS,
                &redact,
            );
            assert_eq!(error.status, status(code), "{code} {body}");
            assert_eq!(error.error_type, expected_type, "{code} {body}");
            assert!(
                error.message.starts_with("upstream says no"),
                "{code} {body}: {}",
                error.message
            );
        }
    }
}

#[test]
fn a_known_type_in_an_anthropic_body_wins_over_the_status() {
    for (code, named) in [
        (400, "rate_limit_error"),
        (500, "overloaded_error"),
        (403, "not_found_error"),
        (429, "request_too_large"),
    ] {
        let body = json!({"type": "error", "error": {"type": named, "message": "synthetic"}});
        let error = upstream_error(
            status(code),
            None,
            Some(body.to_string().as_bytes()),
            &HINTS,
            &redact,
        );
        assert_eq!(error.status, status(code), "{code}");
        assert_eq!(error.error_type, named, "{code}");
    }
}

#[test]
fn a_type_named_outside_an_anthropic_envelope_is_not_trusted() {
    // `error` is an object but the body is not `type: error`.
    let body = json!({"error": {"type": "rate_limit_error", "message": "synthetic"}});
    let error = upstream_error(
        status(400),
        None,
        Some(body.to_string().as_bytes()),
        &HINTS,
        &redact,
    );
    assert_eq!(error.error_type, "invalid_request_error");
    assert_eq!(error.message, "Ollama Cloud answered HTTP 400");
}

#[test]
fn measured_bodies_keep_their_type_and_carry_the_hints() {
    let not_found = upstream_error(
        status(404),
        None,
        Some(MEASURED_NOT_FOUND.as_bytes()),
        &HINTS,
        &redact,
    );
    assert_eq!(not_found.status, StatusCode::NOT_FOUND);
    assert_eq!(not_found.error_type, "not_found_error");
    assert_eq!(
        not_found.message,
        "model \"no-such-model-for-probe\" not found. Try glm-5.3-flash:cloud. Ollama Cloud did not find the model of ollama/glm-5.3-flash; run `claude-code-proxy models` to list the models it serves"
    );

    let unauthorized = upstream_error(
        status(401),
        None,
        Some(MEASURED_UNAUTHORIZED.as_bytes()),
        &HINTS,
        &redact,
    );
    assert_eq!(unauthorized.status, StatusCode::UNAUTHORIZED);
    assert_eq!(unauthorized.error_type, "authentication_error");
    assert_eq!(
        unauthorized.message,
        "Unauthorized. Check the API key in OLLAMA_API_KEY, or create one at https://ollama.com/settings/keys"
    );
}

#[test]
fn the_key_is_taken_out_of_the_upstream_text_in_any_body_form() {
    let encoded = SYNTHETIC_KEY.replace('-', "%2D");
    for body in [
        json!({"type": "error", "error": {"type": "invalid_request_error", "message": format!("bad key {SYNTHETIC_KEY} and {encoded}")}}),
        json!({"error": format!("bad key {SYNTHETIC_KEY} and {encoded}")}),
    ] {
        for code in [400, 401, 404, 500] {
            let error = upstream_error(
                status(code),
                None,
                Some(body.to_string().as_bytes()),
                &HINTS,
                &redact,
            );
            assert!(!error.message.contains(SYNTHETIC_KEY), "{}", error.message);
            assert!(!error.message.contains(&encoded), "{}", error.message);
            assert!(
                error
                    .message
                    .starts_with("bad key [redacted] and [redacted]"),
                "{}",
                error.message
            );
        }
    }
    let in_success = error_in_success_body(
        &json!({"type": "error", "error": {"type": "api_error", "message": SYNTHETIC_KEY}}),
        None,
        &HINTS,
        &redact,
    );
    assert_eq!(in_success.message, "[redacted]");
}

#[test]
fn control_characters_in_the_upstream_text_become_spaces_after_the_key_is_removed() {
    // Escape, carriage return, line feed, tab, bell, NUL, DEL and the C1
    // control sequence introducer, around the key; a non-ASCII letter stays.
    let text =
        format!("bad\u{1b}[2J key\r\n{SYNTHETIC_KEY}\tend\u{7}\u{0}\u{7f} caf\u{e9}\u{9b}31m");
    let expected = "bad [2J key  [redacted] end    caf\u{e9} 31m";
    for body in [
        json!({"type": "error", "error": {"type": "invalid_request_error", "message": text}}),
        json!({"error": text}),
    ] {
        let error = upstream_error(
            status(400),
            None,
            Some(body.to_string().as_bytes()),
            &HINTS,
            &redact,
        );
        assert_eq!(error.message, expected, "{body}");
    }
    let in_success = error_in_success_body(
        &json!({"type": "error", "error": {"type": "api_error", "message": text}}),
        None,
        &HINTS,
        &redact,
    );
    assert_eq!(in_success.message, expected);
    // The hints that follow upstream text keep their own wording.
    let error = upstream_error(
        status(401),
        None,
        Some(json!({"error": "no\u{1b}[0m"}).to_string().as_bytes()),
        &HINTS,
        &redact,
    );
    assert_eq!(
        error.message,
        "no [0m. Check the API key in OLLAMA_API_KEY, or create one at https://ollama.com/settings/keys"
    );
}

#[test]
fn retry_after_is_kept_only_when_it_is_a_number_of_seconds_or_an_http_date() {
    let at_limit = "1".repeat(64);
    let over_limit = "1".repeat(65);
    let cases: [(&str, Option<HeaderValue>, bool); 14] = [
        ("seconds", Some(HeaderValue::from_static("17")), true),
        ("zero seconds", Some(HeaderValue::from_static("0")), true),
        (
            "an HTTP date",
            Some(HeaderValue::from_static("Sun, 06 Nov 1994 08:49:37 GMT")),
            true,
        ),
        (
            "an asctime date",
            Some(HeaderValue::from_static("Sun Nov  6 08:49:37 1994")),
            true,
        ),
        (
            "64 bytes",
            Some(HeaderValue::from_str(&at_limit).unwrap()),
            true,
        ),
        (
            "65 bytes",
            Some(HeaderValue::from_str(&over_limit).unwrap()),
            false,
        ),
        (
            "a byte of 0x80 or more",
            Some(HeaderValue::from_bytes(b"17\xc2\xa0").unwrap()),
            false,
        ),
        (
            "a date with a non-ASCII letter",
            Some(
                HeaderValue::from_bytes("Sun, 06 Nov 1994 08:49:37 GMT\u{e9}".as_bytes()).unwrap(),
            ),
            false,
        ),
        (
            "a semicolon",
            Some(HeaderValue::from_static("17; x=1")),
            false,
        ),
        (
            "a decimal point",
            Some(HeaderValue::from_static("1.5")),
            false,
        ),
        ("a minus sign", Some(HeaderValue::from_static("-1")), false),
        ("markup", Some(HeaderValue::from_static("<b>17</b>")), false),
        ("empty", Some(HeaderValue::from_static("")), false),
        ("absent", None, false),
    ];
    for (case, value, kept) in cases {
        let mut headers = HeaderMap::new();
        if let Some(value) = value.clone() {
            headers.insert(RETRY_AFTER, value);
        }
        let expected = if kept { value } else { None };
        assert_eq!(plain_retry_after(&headers, &redact), expected, "{case}");
    }
}

#[test]
fn a_retry_after_that_holds_the_key_is_dropped_and_an_ordinary_one_is_kept() {
    // `SYNTHETIC_KEY` holds `-`, which the character test drops on its own.
    // This key passes that test, so only the key can make a value drop.
    const PLAIN_KEY: &str = "Synthetic Ollama key 0123456789";
    let redact_plain_key =
        |text: &str| crate::providers::vertex::sanitize::redact_secrets(text, &[PLAIN_KEY]);
    let cases = [
        ("the key", PLAIN_KEY.to_string(), false),
        ("the key after seconds", format!("17, {PLAIN_KEY}"), false),
        ("seconds", "17".to_string(), true),
        (
            "an HTTP date",
            "Sun, 06 Nov 1994 08:49:37 GMT".to_string(),
            true,
        ),
    ];
    for (case, value, kept) in cases {
        let value = HeaderValue::from_str(&value).unwrap();
        let mut headers = HeaderMap::new();
        headers.insert(RETRY_AFTER, value.clone());
        // Under another key every value here is kept, so a drop below
        // comes from the key alone.
        assert_eq!(
            plain_retry_after(&headers, &redact),
            Some(value.clone()),
            "{case}"
        );
        assert_eq!(
            plain_retry_after(&headers, &redact_plain_key),
            kept.then_some(value),
            "{case}"
        );
    }
}

#[test]
fn a_redirect_and_an_error_in_a_success_body_keep_the_retry_after_they_are_given() {
    let seconds = HeaderValue::from_static("17");
    assert_eq!(
        redirect(StatusCode::FOUND, Some(seconds.clone())).retry_after,
        Some(seconds.clone())
    );
    let in_success = error_in_success_body(
        &json!({"type": "error", "error": {"type": "rate_limit_error", "message": "slow"}}),
        Some(seconds.clone()),
        &HINTS,
        &redact,
    );
    assert_eq!(in_success.status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(in_success.retry_after, Some(seconds));
}

#[test]
fn a_body_that_cannot_be_used_leaves_the_status_alone_to_decide() {
    let cases: [(&str, Option<&[u8]>); 6] = [
        ("cut off, too long or late", None),
        ("not JSON", Some(b"<html>gateway down</html>")),
        ("JSON without an error", Some(br#"{"message":"hello"}"#)),
        ("blank text", Some(br#"{"error":"   "}"#)),
        (
            "Anthropic form with a blank message",
            Some(br#"{"type":"error","error":{"type":"api_error","message":""}}"#),
        ),
        ("empty", Some(b"")),
    ];
    for (case, body) in cases {
        let error = upstream_error(status(503), None, body, &HINTS, &redact);
        assert_eq!(error.status, StatusCode::SERVICE_UNAVAILABLE, "{case}");
        assert_eq!(error.message, "Ollama Cloud answered HTTP 503", "{case}");
    }
    // The hints still follow the status-only text.
    let error = upstream_error(status(404), None, None, &HINTS, &redact);
    assert!(
        error
            .message
            .starts_with("Ollama Cloud answered HTTP 404. Ollama Cloud did not find the model of ollama/glm-5.3-flash"),
        "{}",
        error.message
    );
    let error = upstream_error(status(401), None, None, &HINTS, &redact);
    assert!(
        error.message.contains("OLLAMA_API_KEY"),
        "{}",
        error.message
    );
}

#[tokio::test]
async fn retry_after_reaches_the_response_and_the_body_is_anthropic_shaped() {
    let error = upstream_error(
        status(429),
        Some(HeaderValue::from_static("17")),
        Some(br#"{"error":"slow down"}"#),
        &HINTS,
        &redact,
    );
    let response = error.into_response();
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(response.headers()[RETRY_AFTER], "17");
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap()).unwrap();
    assert_eq!(
        body,
        json!({"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}})
    );

    let response = upstream_error(status(500), None, None, &HINTS, &redact).into_response();
    assert!(response.headers().get(RETRY_AFTER).is_none());
}

#[test]
fn a_success_body_of_type_error_maps_back_to_the_status_of_its_type() {
    let table = [
        ("invalid_request_error", 400, "invalid_request_error"),
        ("authentication_error", 401, "authentication_error"),
        ("permission_error", 403, "permission_error"),
        ("not_found_error", 404, "not_found_error"),
        ("request_too_large", 413, "request_too_large"),
        ("rate_limit_error", 429, "rate_limit_error"),
        ("overloaded_error", 529, "overloaded_error"),
        ("api_error", 502, "api_error"),
        ("synthetic_unknown_error", 502, "api_error"),
    ];
    for (named, code, expected_type) in table {
        let body = json!({"type": "error", "error": {"type": named, "message": "synthetic text"}});
        let error = error_in_success_body(&body, None, &HINTS, &redact);
        assert_eq!(error.status, status(code), "{named}");
        assert_eq!(error.error_type, expected_type, "{named}");
        assert!(error.message.starts_with("synthetic text"), "{named}");
        assert_eq!(status_for_error_type(named), status(code), "{named}");
    }
    // An error body without an `error` object still becomes a 502.
    let error = error_in_success_body(&json!({"type": "error"}), None, &HINTS, &redact);
    assert_eq!(error.status, StatusCode::BAD_GATEWAY);
    assert_eq!(error.message, "Ollama Cloud answered HTTP 502");
}

#[test]
fn proxy_made_errors_carry_their_status_type_and_no_value_of_a_setting() {
    let missing = missing_key();
    assert_eq!(missing.status, StatusCode::UNAUTHORIZED);
    assert_eq!(missing.error_type, "authentication_error");
    for setting in [
        "CCP_OLLAMA_API_KEY",
        "OLLAMA_API_KEY",
        "ollama.apiKey",
        KEY_PAGE,
    ] {
        assert!(missing.message.contains(setting), "{setting}");
    }

    let invalid = invalid_settings(&ConfigError {
        setting: "CCP_OLLAMA_BASE_URL",
        reason: "must use https (plain http only for a loopback host)",
    });
    assert_eq!(invalid.status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(invalid.error_type, "api_error");
    assert_eq!(
        invalid.message,
        "Invalid Ollama Cloud setting CCP_OLLAMA_BASE_URL: must use https (plain http only for a loopback host)"
    );

    for (error, code) in [
        (invalid_model("glm-5.3-flash"), 400),
        (unreachable("http://127.0.0.1:9"), 502),
        (header_timeout(0.2), 504),
        (redirect(StatusCode::FOUND, None), 502),
        (idle_timeout(300.0), 504),
        (body_broken(), 502),
        (too_large(16), 502),
        (not_json(), 502),
        (stream_expected(), 502),
        (stream_unexpected(), 502),
        (client_unavailable(), 500),
        (unserialisable(), 400),
    ] {
        assert_eq!(error.status, status(code), "{}", error.message);
        assert_eq!(
            error.error_type,
            if code == 400 {
                "invalid_request_error"
            } else {
                "api_error"
            },
            "{}",
            error.message
        );
    }
    assert_eq!(
        header_timeout(300.0).message,
        "Ollama Cloud sent no response headers within 300s"
    );
    assert_eq!(
        redirect(StatusCode::FOUND, None).message,
        "Ollama Cloud answered with a redirect (HTTP 302); the proxy does not follow it with the API key"
    );
}

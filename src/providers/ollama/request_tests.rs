use std::collections::HashMap;

use serde_json::json;

use super::*;
use crate::providers::ollama::config::resolve_ollama_config;

const SYNTHETIC_KEY: &str = "Synthetic-Ollama-key-0123456789-abcdefghij";

fn key() -> OllamaApiKey {
    let env = HashMap::from([
        ("CCP_OLLAMA_API_KEY".to_string(), SYNTHETIC_KEY.to_string()),
        (
            "CCP_OLLAMA_BASE_URL".to_string(),
            "http://127.0.0.1:9".to_string(),
        ),
    ]);
    resolve_ollama_config(&env, None)
        .expect("on")
        .expect("valid")
        .api_key
        .expect("key")
}

fn request(value: Value) -> MessagesRequest {
    serde_json::from_value(value).expect("valid request")
}

/// A request as Claude Code sends it, with the fields Ollama Cloud
/// documents as unsupported, a `system`-role entry inside `messages` as the
/// recorded Claude Code request had, and a thinking block without a
/// signature as Ollama returns them.
fn claude_code_request() -> Value {
    json!({
        "model": "ollama/glm-5.3-flash[1m]",
        "max_tokens": 1024,
        "stream": true,
        "system": [{"type": "text", "text": "be brief", "cache_control": {"type": "ephemeral"}}],
        "messages": [
            {"role": "system", "content": "synthetic reminder"},
            {"role": "user", "content": [{"type": "text", "text": "weather?", "cache_control": {"type": "ephemeral"}}]},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "use the tool"},
                {"type": "tool_use", "id": "call_ab12cd34", "name": "get_weather", "input": {"city": "Tokyo"}}
            ]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_ab12cd34", "content": "sunny"}]}
        ],
        "tools": [{"name": "get_weather", "description": "weather", "input_schema": {"type": "object"}, "defer_loading": true}],
        "tool_choice": {"type": "auto"},
        "metadata": {"user_id": "synthetic-user"},
        "thinking": {"type": "enabled", "budget_tokens": 512},
        "output_config": {"effort": "high"},
        "context_management": {"edits": []},
        "temperature": 1
    })
}

#[test]
fn the_upstream_model_drops_the_1m_hint_and_the_prefix() {
    for (requested, expected) in [
        ("ollama/glm-5.3-flash", "glm-5.3-flash"),
        ("ollama/glm-5.3-flash[1m]", "glm-5.3-flash"),
        ("ollama/glm-5.3-flash[1M]", "glm-5.3-flash"),
        ("ollama/gemma4:31b", "gemma4:31b"),
        ("ollama/gpt-oss:120b-cloud", "gpt-oss:120b-cloud"),
        ("ollama/a/b", "a/b"),
    ] {
        assert_eq!(upstream_model(requested).unwrap(), expected, "{requested}");
    }
    for requested in [
        "ollama/",
        "ollama/[1m]",
        "glm-5.3-flash",
        "Ollama/glm-5.3-flash",
        "",
    ] {
        let error = upstream_model(requested).unwrap_err();
        assert_eq!(error.status, http::StatusCode::BAD_REQUEST, "{requested}");
        assert_eq!(error.error_type, "invalid_request_error", "{requested}");
        assert_eq!(
            error.message,
            format!("Ollama Cloud models are named ollama/<model name>, not '{requested}'")
        );
    }
}

#[test]
fn the_body_is_the_request_with_only_the_model_replaced() {
    let original = claude_code_request();
    let prepared = prepare_body(&request(original.clone()), "glm-5.3-flash").unwrap();
    let mut expected = original;
    expected["model"] = json!("glm-5.3-flash");
    assert_eq!(prepared, expected);
}

#[test]
fn max_tokens_is_set_when_absent_null_or_zero_and_kept_otherwise() {
    for (max_tokens, expected) in [
        (None, 32_000),
        (Some(Value::Null), 32_000),
        (Some(json!(0)), 32_000),
        (Some(json!(1)), 1),
        (Some(json!(64_000)), 64_000),
    ] {
        let mut body = json!({
            "model": "ollama/glm-5.3-flash",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": false
        });
        if let Some(max_tokens) = max_tokens.clone() {
            body["max_tokens"] = max_tokens;
        }
        let prepared = prepare_body(&request(body), "glm-5.3-flash").unwrap();
        assert_eq!(prepared["max_tokens"], json!(expected), "{max_tokens:?}");
    }
}

#[test]
fn a_request_without_stream_is_sent_with_stream_false_and_unknown_fields_kept() {
    let prepared = prepare_body(
        &request(json!({
            "model": "ollama/glm-5.3-flash",
            "max_tokens": 10,
            "messages": [{"role": "user", "content": "hi"}],
            "synthetic_future_field": {"nested": [1, 2, 3]}
        })),
        "glm-5.3-flash",
    )
    .unwrap();
    assert_eq!(
        prepared,
        json!({
            "model": "glm-5.3-flash",
            "max_tokens": 10,
            "messages": [{"role": "user", "content": "hi"}],
            "stream": false,
            "synthetic_future_field": {"nested": [1, 2, 3]}
        })
    );
}

#[test]
fn the_headers_carry_the_key_as_a_bearer_token_and_nothing_anthropic_specific_beyond_the_version() {
    for stream in [true, false] {
        let headers = headers(&key(), stream);
        assert_eq!(
            headers[AUTHORIZATION],
            format!("Bearer {SYNTHETIC_KEY}").as_str()
        );
        assert!(headers[AUTHORIZATION].is_sensitive());
        assert_eq!(headers["anthropic-version"], "2023-06-01");
        assert_eq!(headers[CONTENT_TYPE], "application/json");
        assert_eq!(
            headers.get(ACCEPT).map(|value| value.to_str().unwrap()),
            stream.then_some("text/event-stream")
        );
        assert!(headers.get("x-api-key").is_none());
        assert!(headers.get("anthropic-beta").is_none());
        assert_eq!(headers.len(), if stream { 4 } else { 3 });
    }
    assert_eq!(
        messages_url("http://127.0.0.1:11434"),
        "http://127.0.0.1:11434/v1/messages"
    );
    assert_eq!(
        messages_url("https://ollama.com"),
        "https://ollama.com/v1/messages"
    );
}

#[test]
fn the_capture_of_the_upstream_request_has_no_authorization_and_no_key() {
    let dir = tempfile::tempdir().unwrap();
    let traffic = std::sync::Arc::new(crate::traffic::test_capture(dir.path().to_path_buf()));
    let ctx = RequestContext {
        req_id: "synthetic-request".into(),
        session_id: None,
        session_seq: None,
        provider: "ollama".into(),
        traffic: Some(traffic),
        monitor: None,
    };
    // The client wrote the key into its own text; the capture must still
    // not keep it.
    let mut body = claude_code_request();
    body["messages"][1]["content"][0]["text"] = json!(format!("my key is {SYNTHETIC_KEY}"));
    let redact =
        |text: &str| crate::providers::vertex::sanitize::redact_secrets(text, &[SYNTHETIC_KEY]);
    let prepared = prepare(
        "http://127.0.0.1:11434",
        &key(),
        &request(body.clone()),
        "glm-5.3-flash",
        &ctx,
        &redact,
    )
    .unwrap();
    assert_eq!(prepared.url, "http://127.0.0.1:11434/v1/messages");
    let sent: Value = serde_json::from_slice(&prepared.body).unwrap();
    // What is sent is the request itself, key and all: the key was the
    // client's own text.
    assert_eq!(
        sent["messages"][1]["content"][0]["text"],
        json!(format!("my key is {SYNTHETIC_KEY}"))
    );

    let files: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    assert_eq!(files.len(), 1, "{files:?}");
    let name = files[0].file_name().unwrap().to_string_lossy().to_string();
    assert!(name.contains("020-upstream-request"), "{name}");
    let text = std::fs::read_to_string(&files[0]).unwrap();
    assert!(!text.contains(SYNTHETIC_KEY), "{text}");
    assert!(
        !text.to_ascii_lowercase().contains("authorization"),
        "{text}"
    );
    let captured: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(captured["method"], "POST");
    assert_eq!(captured["url"], "http://127.0.0.1:11434/v1/messages");
    assert_eq!(
        captured["headers"],
        json!({
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
            "accept": "text/event-stream"
        })
    );
    assert_eq!(
        captured["body"]["messages"][1]["content"][0]["text"],
        "my key is [redacted]"
    );
    assert_eq!(captured["body"]["model"], "glm-5.3-flash");
}

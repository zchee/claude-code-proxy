use axum::body::to_bytes;
use serde_json::{Value, json};
use std::collections::HashMap;

use super::*;

fn request(stream: bool) -> MessagesRequest {
    serde_json::from_value(json!({
        "model": "google-ai/gemini-4-neon",
        "stream": stream,
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "Estimate these synthetic tokens."}]
    }))
    .unwrap()
}

fn context() -> RequestContext {
    RequestContext {
        req_id: "synthetic-request".into(),
        session_id: None,
        session_seq: None,
        provider: "google-ai".into(),
        traffic: None,
        monitor: None,
    }
}

async fn response_json(response: Response) -> Value {
    let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn model_requests_with_a_key_are_explicitly_unavailable() {
    let provider = GoogleAiProvider {
        settings: resolve_google_ai_config(
            &HashMap::new(),
            Some(&json!({"apiKey": "synthetic-configured-gemini-key"})),
        ),
    };

    for stream in [false, true] {
        let mut request = request(stream);
        request.model = Some("google-ai/gemini-9.not-listed[1m]".into());
        let response = provider.handle_messages(request, context()).await;
        assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);
        let body = response_json(response).await;
        assert_eq!(body["type"], "error");
        assert_eq!(body["error"]["type"], "api_error");
        assert_eq!(
            body["error"]["message"],
            "This build does not serve google-ai provider model requests yet."
        );
    }
}

#[tokio::test]
async fn model_requests_without_a_key_explain_which_key_settings_are_read() {
    let provider = GoogleAiProvider {
        settings: resolve_google_ai_config(
            &HashMap::from([(
                "GOOGLE_API_KEY".into(),
                "synthetic-ignored-gemini-key".into(),
            )]),
            None,
        ),
    };

    let response = provider.handle_messages(request(false), context()).await;

    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    let body = response_json(response).await;
    assert_eq!(body["error"]["type"], "authentication_error");
    let message = body["error"]["message"].as_str().unwrap();
    for expected in [
        "CCP_GOOGLE_AI_API_KEY",
        "GEMINI_API_KEY",
        "googleAi.apiKey",
        "GOOGLE_API_KEY is not read",
    ] {
        assert!(message.contains(expected), "{message}");
    }
    assert!(!message.contains("synthetic-ig"));
}

#[tokio::test]
async fn malformed_model_names_are_rejected_before_settings() {
    let provider = GoogleAiProvider {
        settings: resolve_google_ai_config(&HashMap::new(), Some(&json!({"clientId": false}))),
    };
    for model in ["google-ai/[1m]", "google-ai/nested/model", "gemini-4-neon"] {
        let mut body = request(false);
        body.model = Some(model.into());

        let response = provider.handle_messages(body.clone(), context()).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{model}");
        let response = response_json(response).await;
        assert_eq!(response["error"]["type"], "invalid_request_error");
        assert!(
            response["error"]["message"]
                .as_str()
                .unwrap()
                .contains("model")
        );
        assert!(!response.to_string().contains("clientId"));

        let error = provider
            .generate_anthropic_stream(body, context())
            .await
            .err()
            .unwrap();
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
        assert!(error.message.contains("model"));
        assert!(!error.message.contains("clientId"));
    }
}

#[tokio::test]
async fn requests_report_the_invalid_setting_before_authentication() {
    for (env, file, setting, reason) in [
        (
            HashMap::new(),
            json!({"clientId": true}),
            "googleAi.clientId",
            "antigravity.clientId",
        ),
        (
            HashMap::new(),
            json!({"clientSecret": null}),
            "googleAi.clientSecret",
            "antigravity.clientSecret",
        ),
        (
            HashMap::new(),
            json!({"userAgent": [false]}),
            "googleAi.userAgent",
            "antigravity.userAgent",
        ),
        (
            HashMap::from([("CCP_GOOGLE_AI_CLIENT_ID".into(), String::new())]),
            json!({}),
            "CCP_GOOGLE_AI_CLIENT_ID",
            "CCP_ANTIGRAVITY_CLIENT_ID",
        ),
        (
            HashMap::from([("CCP_GOOGLE_AI_CLIENT_SECRET".into(), String::new())]),
            json!({}),
            "CCP_GOOGLE_AI_CLIENT_SECRET",
            "CCP_ANTIGRAVITY_CLIENT_SECRET",
        ),
        (
            HashMap::from([("CCP_GOOGLE_AI_USER_AGENT".into(), String::new())]),
            json!({}),
            "CCP_GOOGLE_AI_USER_AGENT",
            "CCP_ANTIGRAVITY_USER_AGENT",
        ),
        (
            HashMap::new(),
            json!({"baseUrl": "http://example.com"}),
            "googleAi.baseUrl",
            "loopback",
        ),
        (
            HashMap::new(),
            json!({"baseUrl": "https://user@localhost"}),
            "googleAi.baseUrl",
            "user name or password",
        ),
        (
            HashMap::new(),
            json!({"baseUrl": "https://localhost?"}),
            "googleAi.baseUrl",
            "query or fragment",
        ),
        (
            HashMap::new(),
            json!({"baseUrl": "https://localhost#"}),
            "googleAi.baseUrl",
            "query or fragment",
        ),
        (
            HashMap::new(),
            json!({"baseUrl": "https://cloudcode-pa.googleapis.com"}),
            "googleAi.baseUrl",
            "renamed antigravity provider",
        ),
        (
            HashMap::new(),
            json!({"baseUrl": "https://daily-cloudcode-pa.googleapis.com"}),
            "googleAi.baseUrl",
            "renamed antigravity provider",
        ),
        (
            HashMap::new(),
            json!({"apiKey": "synthetic-invalid-key\u{0}"}),
            "googleAi.apiKey",
            "HTTP header value",
        ),
        (
            HashMap::new(),
            json!({"startTimeoutSecs": 901}),
            "googleAi.startTimeoutSecs",
            "30 to 900",
        ),
        (
            HashMap::new(),
            json!("synthetic-malformed-settings"),
            "googleAi",
            "must be a JSON object",
        ),
    ] {
        let provider = GoogleAiProvider {
            settings: resolve_google_ai_config(&env, Some(&file)),
        };

        for response in [
            provider.handle_messages(request(false), context()).await,
            provider
                .handle_count_tokens(request(false), context())
                .await,
        ] {
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{setting}");
            let body = response_json(response).await;
            assert_eq!(body["error"]["type"], "invalid_request_error");
            let message = body["error"]["message"].as_str().unwrap();
            assert!(
                message.contains(setting) && message.contains(reason),
                "{message}"
            );
            assert!(!message.contains("synthetic-malformed-settings"));
        }
    }
}

#[tokio::test]
async fn estimates_tokens_locally_with_or_without_a_key() {
    for file in [json!({}), json!({"apiKey": "synthetic-local-count-key"})] {
        let provider = GoogleAiProvider {
            settings: resolve_google_ai_config(&HashMap::new(), Some(&file)),
        };
        let expected = count_tokens::count_tokens(&request(false));

        let response = provider
            .handle_count_tokens(request(false), context())
            .await;

        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response_json(response).await,
            json!({"input_tokens": expected})
        );
    }
}

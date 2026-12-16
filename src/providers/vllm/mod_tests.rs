use std::sync::Arc;

use axum::{
    Router,
    body::Body,
    http::{HeaderMap, Request, header::CONTENT_TYPE},
    routing::{get, post},
};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

use super::*;

const KEY: &str = "synthetic-vllm-key";

/// Serves `backend` on a loopback port and returns the provider pointed at
/// it, with `KEY` as its API key.
async fn provider_for(backend: Router) -> (VllmProvider, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let task = tokio::spawn(async move { axum::serve(listener, backend).await.unwrap() });
    let env = HashMap::from([
        ("CCP_VLLM_BASE_URL".to_string(), base_url),
        ("CCP_VLLM_API_KEY".to_string(), KEY.to_string()),
    ]);
    let settings = resolve_vllm_config(&env, None).unwrap();
    (VllmProvider::new(settings.map_err(|e| e.to_string())), task)
}

/// Sends `body` to `path` of a proxy whose only provider is `provider`.
async fn send(provider: VllmProvider, path: &str, body: Value) -> (StatusCode, Value) {
    let providers: Vec<Arc<dyn Provider>> = vec![Arc::new(provider)];
    let registry = crate::Registry::from_providers(crate::config::AliasProvider::Codex, providers);
    let app = crate::server::app(Arc::new(registry));
    let request = Request::post(path)
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let response = app.oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    (status, serde_json::from_slice(&bytes).unwrap())
}

fn assert_bearer(headers: &HeaderMap) {
    assert_eq!(headers["authorization"], format!("Bearer {KEY}"));
}

#[tokio::test]
async fn forwards_messages_under_the_served_name_with_its_case_and_slashes() {
    let backend = Router::new().route(
        "/v1/messages",
        post(|headers: HeaderMap, Json(payload): Json<Value>| async move {
            assert_bearer(&headers);
            assert_eq!(headers["anthropic-version"], "2023-06-01");
            assert_eq!(payload["model"], "Qwen/Qwen3-32B");
            assert_eq!(payload["tools"][0]["name"], "get_weather");
            Json(json!({
                "id": "msg_1", "type": "message", "role": "assistant", "model": "Qwen/Qwen3-32B",
                "content": [{"type": "text", "text": "pong"}],
                "stop_reason": "end_turn", "stop_sequence": null,
                "usage": {"input_tokens": 3, "output_tokens": 1}
            }))
        }),
    );
    let (provider, task) = provider_for(backend).await;
    let (status, body) = send(
        provider,
        "/v1/messages",
        json!({
            "model": "vllm/Qwen/Qwen3-32B[1m]",
            "max_tokens": 16,
            "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
            "messages": [{"role": "user", "content": "ping"}]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["content"][0]["text"], "pong");
    task.abort();
}

/// One row of the count_tokens table: what the upstream answers, and what
/// the client gets.
struct CountCase {
    upstream_status: StatusCode,
    upstream_body: Value,
    status: StatusCode,
    /// The count the client gets; `None` for the proxy's own estimate, or,
    /// with a 404, for the upstream body passed on unchanged.
    tokens: Option<u64>,
}

#[tokio::test]
async fn counts_tokens_upstream_and_estimates_only_when_the_route_is_missing() {
    let tests = [
        (
            "success: the server counts",
            CountCase {
                upstream_status: StatusCode::OK,
                upstream_body: json!({"input_tokens": 42}),
                status: StatusCode::OK,
                tokens: Some(42),
            },
        ),
        (
            "success: no route, so estimate",
            CountCase {
                upstream_status: StatusCode::NOT_FOUND,
                upstream_body: json!({"detail": "Not Found"}),
                status: StatusCode::OK,
                tokens: None,
            },
        ),
        (
            "success: method not allowed, so estimate",
            CountCase {
                upstream_status: StatusCode::METHOD_NOT_ALLOWED,
                upstream_body: json!({"detail": "Method Not Allowed"}),
                status: StatusCode::OK,
                tokens: None,
            },
        ),
        (
            "error: an unserved model is reported, not estimated",
            CountCase {
                upstream_status: StatusCode::NOT_FOUND,
                upstream_body: json!({"error": {
                    "message": "The model `cyber-planner` does not exist.",
                    "type": "NotFoundError", "code": 404
                }}),
                status: StatusCode::NOT_FOUND,
                tokens: None,
            },
        ),
    ];
    for (name, case) in tests {
        let (upstream_status, upstream_body) = (case.upstream_status, case.upstream_body.clone());
        let backend = Router::new().route(
            "/v1/messages/count_tokens",
            post(
                move |headers: HeaderMap, Json(payload): Json<Value>| async move {
                    assert_bearer(&headers);
                    assert_eq!(payload["model"], "cyber-planner");
                    assert!(payload.get("max_tokens").is_none());
                    (upstream_status, Json(upstream_body))
                },
            ),
        );
        let (provider, task) = provider_for(backend).await;
        let (status, body) = send(
            provider,
            "/v1/messages/count_tokens",
            json!({"model": "vllm/cyber-planner", "messages": [{"role": "user", "content": "ping"}]}),
        )
        .await;
        assert_eq!(status, case.status, "{name}: {body}");
        match (case.status, case.tokens) {
            (StatusCode::OK, Some(expected)) => {
                assert_eq!(body["input_tokens"], expected, "{name}")
            }
            (StatusCode::OK, None) => {
                assert!(body["input_tokens"].as_u64().unwrap() > 0, "{name}: {body}")
            }
            _ => assert_eq!(body, case.upstream_body, "{name}"),
        }
        task.abort();
    }
}

#[tokio::test]
async fn never_follows_a_redirect_that_would_replay_the_key() {
    let backend = Router::new()
        .route(
            "/v1/messages",
            post(|| async {
                axum::response::Redirect::temporary("http://elsewhere.example/v1/messages")
            }),
        )
        .route(
            "/v1/models",
            get(|| async {
                axum::response::Redirect::temporary("http://elsewhere.example/v1/models")
            }),
        );
    let (provider, task) = provider_for(backend).await;
    let error = provider.refresh_models().await.unwrap_err();
    assert!(error.contains("answered HTTP 307"), "{error}");
    let (status, body) = send(
        provider,
        "/v1/messages",
        json!({"model": "vllm/cyber-planner", "max_tokens": 8, "messages": [{"role": "user", "content": "x"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_GATEWAY);
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("returned a redirect"),
        "{body}"
    );
    task.abort();
}

#[tokio::test]
async fn refuses_a_name_without_a_served_model() {
    let (provider, task) = provider_for(Router::new()).await;
    let (status, body) = send(
        provider,
        "/v1/messages",
        json!({"model": "vllm/", "max_tokens": 8, "messages": [{"role": "user", "content": "x"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    task.abort();
}

#[tokio::test]
async fn lists_the_served_models_and_forgets_them_when_the_server_refuses() {
    let backend = Router::new().route(
        "/v1/models",
        get(|headers: HeaderMap| async move {
            assert_bearer(&headers);
            Json(json!({"object": "list", "data": [
                {"id": "cyber-planner", "object": "model"},
                {"id": "Qwen/Qwen3-32B", "object": "model"},
                {"id": "cyber-planner", "object": "model"},
                {"id": "", "object": "model"}
            ]}))
        }),
    );
    let (provider, task) = provider_for(backend).await;
    assert!(provider.has_live_catalog());
    assert_eq!(provider.refresh_models().await, Ok(None));
    assert_eq!(
        provider.supported_models(),
        ["vllm/Qwen/Qwen3-32B", "vllm/cyber-planner"]
    );
    task.abort();

    let refusing = Router::new().route("/v1/models", get(|| async { StatusCode::UNAUTHORIZED }));
    let (refused, task) = provider_for(refusing).await;
    refused.set_catalog(vec!["vllm/stale".into()]);
    let error = refused.refresh_models().await.unwrap_err();
    assert!(
        error.contains("requires authentication (HTTP 401)"),
        "{error}"
    );
    assert!(error.contains("CCP_VLLM_API_KEY"), "{error}");
    assert!(!error.contains(KEY), "{error}");
    assert!(refused.supported_models().is_empty());
    task.abort();
}

#[tokio::test]
async fn reports_an_unreachable_server_and_an_invalid_setting() {
    // Bind and drop a listener, so the port is known to refuse connections.
    let port = {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        listener.local_addr().unwrap().port()
    };
    let env = HashMap::from([(
        "CCP_VLLM_BASE_URL".to_string(),
        format!("http://127.0.0.1:{port}"),
    )]);
    let provider = VllmProvider::new(
        resolve_vllm_config(&env, None)
            .unwrap()
            .map_err(|e| e.to_string()),
    );
    let error = provider.refresh_models().await.unwrap_err();
    assert!(
        error.starts_with("vLLM server is not reachable at http://127.0.0.1:"),
        "{error}"
    );

    let invalid = VllmProvider::new(Err("Invalid vLLM setting CCP_VLLM_BASE_URL: bad".into()));
    assert_eq!(
        invalid.refresh_models().await.unwrap_err(),
        "Invalid vLLM setting CCP_VLLM_BASE_URL: bad"
    );
    let (status, body) = send(
        invalid,
        "/v1/messages",
        json!({"model": "vllm/cyber-planner", "max_tokens": 8, "messages": [{"role": "user", "content": "x"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("CCP_VLLM_BASE_URL")
    );
}

/// One row of the failure-memory table.
struct SkipCase {
    /// Whether each recorded read, in order, failed.
    reads_failed: &'static [bool],
    /// How long after the reads the listing asks.
    after: Duration,
    skipped: bool,
}

#[test]
fn remembers_a_failed_read_only_for_the_failure_ttl() {
    let tests = [
        (
            "success: nothing failed yet",
            SkipCase {
                reads_failed: &[],
                after: Duration::ZERO,
                skipped: false,
            },
        ),
        (
            "success: a fresh failure is skipped",
            SkipCase {
                reads_failed: &[true],
                after: Duration::ZERO,
                skipped: true,
            },
        ),
        (
            "success: a failure just inside the window is skipped",
            SkipCase {
                reads_failed: &[true],
                after: FAILURE_TTL - Duration::from_millis(1),
                skipped: true,
            },
        ),
        (
            "success: an expired failure is asked again",
            SkipCase {
                reads_failed: &[true],
                after: FAILURE_TTL,
                skipped: false,
            },
        ),
        (
            "success: a later successful read ends the window",
            SkipCase {
                reads_failed: &[true, false],
                after: Duration::ZERO,
                skipped: false,
            },
        ),
    ];
    let start = Instant::now();
    for (name, case) in tests {
        let mut last = LastFailure::default();
        for &failed in case.reads_failed {
            let read = if failed {
                Err("vLLM server is not reachable at x".to_string())
            } else {
                Ok(vec!["vllm/m".to_string()])
            };
            last.record(&read, start);
        }
        let answer = last.skip(start + case.after);
        assert_eq!(answer.is_some(), case.skipped, "{name}");
        if let Some(error) = answer {
            assert!(
                error.starts_with("vLLM server is not reachable at x"),
                "{name}: {error}"
            );
            assert!(error.contains("not asked again for 30s"), "{name}: {error}");
        }
    }
}

#[tokio::test]
async fn does_not_ask_a_failing_server_again_within_the_failure_ttl() {
    let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counted = Arc::clone(&hits);
    let backend = Router::new().route(
        "/v1/models",
        get(move || {
            counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            async { StatusCode::BAD_GATEWAY }
        }),
    );
    let (provider, task) = provider_for(backend).await;
    provider.set_catalog(vec!["vllm/stale".into()]);

    let first = provider.refresh_models().await.unwrap_err();
    assert_eq!(
        first,
        format!(
            "{} answered HTTP 502",
            provider.upstream.as_ref().unwrap().server()
        )
    );
    assert!(provider.supported_models().is_empty());

    let second = provider.refresh_models().await.unwrap_err();
    assert!(second.starts_with(&first), "{second}");
    assert!(second.contains("not asked again"), "{second}");
    assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 1);
    task.abort();
}

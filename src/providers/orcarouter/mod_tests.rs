use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::{Router, body::to_bytes, extract::Request, http::HeaderMap};
use futures_util::stream;
use tokio::{net::TcpListener, task::JoinHandle};

use super::*;
use crate::{
    monitor::{MonitorHandle, RequestStatus},
    providers::grok::translate::stream::SseDecoder,
};

const SYNTHETIC_KEY: &str = "sk-orca-synthetic-key-0123456789-abcdefghij";

const MESSAGE_START: &str = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_orca_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-opus-5\",\"content\":[],\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}}\n\n";
const TEXT_BLOCK: &str = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\nevent: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\nevent: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n";
const MESSAGE_DELTA: &str = "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":4}}\n\n";
const MESSAGE_STOP: &str = "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";

fn env(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs
        .iter()
        .map(|(name, value)| ((*name).to_string(), (*value).to_string()))
        .collect()
}

fn ctx(session_id: Option<&str>, monitor: Option<MonitorHandle>) -> RequestContext {
    RequestContext {
        req_id: "req-test-1".to_string(),
        session_id: session_id.map(str::to_string),
        session_seq: None,
        provider: "orcarouter".to_string(),
        traffic: None,
        monitor,
    }
}

fn msg_req(model: &str, stream: bool) -> MessagesRequest {
    serde_json::from_value(json!({
        "model": model,
        "stream": stream,
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap()
}

#[derive(Debug, Clone)]
struct Seen {
    method: String,
    uri: String,
    headers: HeaderMap,
    body: Vec<u8>,
}

struct Upstream {
    url: String,
    seen: Arc<Mutex<Vec<Seen>>>,
    task: JoinHandle<()>,
}

impl Drop for Upstream {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl Upstream {
    async fn spawn<F, Fut>(respond: F) -> Self
    where
        F: Fn(Seen) -> Fut + Clone + Send + Sync + 'static,
        Fut: std::future::Future<Output = Response> + Send + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let recorded = seen.clone();
        let router = Router::new().fallback(move |request: Request| {
            let respond = respond.clone();
            let recorded = recorded.clone();
            async move {
                let (parts, body) = request.into_parts();
                let body = to_bytes(body, usize::MAX).await.unwrap().to_vec();
                let seen = Seen {
                    method: parts.method.to_string(),
                    uri: parts.uri.to_string(),
                    headers: parts.headers,
                    body,
                };
                recorded.lock().unwrap().push(seen.clone());
                respond(seen).await
            }
        });
        let task = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        Self { url, seen, task }
    }

    fn arrivals(&self) -> usize {
        self.seen.lock().unwrap().len()
    }

    fn requests(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }
}

#[tokio::test]
async fn keyless_provider_sends_nothing_and_counts_tokens_locally() {
    let upstream = Upstream::spawn(|_| async { StatusCode::OK.into_response() }).await;
    let provider = OrcaRouterProvider::from_settings(
        &env(&[("CCP_ORCAROUTER_BASE_URL", &upstream.url)]),
        None,
    )
    .unwrap();

    assert!(provider.refresh_models().await.unwrap().is_none());
    assert!(provider.supported_models().is_empty());

    let res = provider
        .handle_messages(msg_req("orcarouter/auto", false), ctx(None, None))
        .await;
    assert_eq!(res.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(upstream.arrivals(), 0);

    let count = provider
        .handle_count_tokens(msg_req("orcarouter/auto", false), ctx(None, None))
        .await;
    assert_eq!(count.status(), StatusCode::OK);
    assert_eq!(upstream.arrivals(), 0);
}

#[tokio::test]
async fn messages_forwards_session_header_uses_resolved_model_and_streams_sse() {
    let upstream = Upstream::spawn(|_| async {
        let sse = format!("{MESSAGE_START}{TEXT_BLOCK}{MESSAGE_DELTA}{MESSAGE_STOP}");
        (
            [
                (header::CONTENT_TYPE, "text/event-stream"),
                (
                    header::HeaderName::from_static("x-orca-resolved-model"),
                    "openai/gpt-4o-mini",
                ),
            ],
            Body::from_stream(stream::iter([Ok::<_, std::convert::Infallible>(
                Bytes::from(sse),
            )])),
        )
            .into_response()
    })
    .await;

    let provider = OrcaRouterProvider::from_settings(
        &env(&[
            ("CCP_ORCAROUTER_BASE_URL", &upstream.url),
            ("CCP_ORCAROUTER_API_KEY", SYNTHETIC_KEY),
        ]),
        None,
    )
    .unwrap();

    let monitor = MonitorHandle::default();
    monitor.request_started(
        "req-test-1",
        Some("sess-42".into()),
        None,
        crate::monitor::EndpointKind::Messages,
    );
    monitor.provider_selected("req-test-1", "orcarouter", "orcarouter/auto", None);

    let res = provider
        .handle_messages(
            msg_req("orcarouter/auto[1m]", true),
            ctx(Some("sess-42"), Some(monitor.clone())),
        )
        .await;
    assert_eq!(res.status(), StatusCode::OK);
    let body = to_bytes(res.into_body(), usize::MAX).await.unwrap();
    let events = SseDecoder::default().push(&body).unwrap();
    assert_eq!(
        events.last().and_then(|e| e.event.as_deref()),
        Some("message_stop")
    );

    let reqs = upstream.requests();
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].method, "POST");
    assert_eq!(reqs[0].uri, "/v1/messages");
    assert_eq!(
        reqs[0]
            .headers
            .get("x-orcarouter-session-id")
            .and_then(|v| v.to_str().ok()),
        Some("sess-42")
    );
    let sent: Value = serde_json::from_slice(&reqs[0].body).unwrap();
    assert_eq!(sent["model"], "orcarouter/auto");
    assert_eq!(sent["max_tokens"], 32_000);

    let snap = monitor.snapshot();
    let active = snap.active.first().unwrap();
    assert_eq!(
        active.model.as_deref(),
        Some("orcarouter/auto → openai/gpt-4o-mini")
    );
}

#[tokio::test]
async fn generate_anthropic_stream_returns_live_sse_and_resolved_model() {
    let upstream = Upstream::spawn(|_| async {
        let sse = format!("{MESSAGE_START}{TEXT_BLOCK}{MESSAGE_DELTA}{MESSAGE_STOP}");
        (
            [
                (header::CONTENT_TYPE, "text/event-stream"),
                (
                    header::HeaderName::from_static("x-orca-fallback-model"),
                    "anthropic/claude-sonnet-4.6",
                ),
            ],
            sse,
        )
            .into_response()
    })
    .await;

    let provider = OrcaRouterProvider::from_settings(
        &env(&[
            ("CCP_ORCAROUTER_BASE_URL", &upstream.url),
            ("CCP_ORCAROUTER_API_KEY", SYNTHETIC_KEY),
        ]),
        None,
    )
    .unwrap();

    let generation = provider
        .generate_anthropic_stream(
            msg_req("orcarouter/anthropic/claude-opus-5", false),
            ctx(None, None),
        )
        .await
        .unwrap();
    assert_eq!(generation.resolved_model, "anthropic/claude-sonnet-4.6");
    let GenerationBody::LiveSse(body) = generation.body else {
        panic!("expected live SSE");
    };
    let bytes = to_bytes(body, usize::MAX).await.unwrap();
    assert!(String::from_utf8_lossy(&bytes).contains("message_stop"));
}

#[tokio::test]
async fn truncated_stream_marks_outcome_failed_and_emits_error_event() {
    let upstream = Upstream::spawn(|_| async {
        (
            [(header::CONTENT_TYPE, "text/event-stream")],
            Body::from_stream(stream::iter([Ok::<_, std::convert::Infallible>(
                Bytes::from(MESSAGE_START),
            )])),
        )
            .into_response()
    })
    .await;

    let provider = OrcaRouterProvider::from_settings(
        &env(&[
            ("CCP_ORCAROUTER_BASE_URL", &upstream.url),
            ("CCP_ORCAROUTER_API_KEY", SYNTHETIC_KEY),
        ]),
        None,
    )
    .unwrap()
    .with_timings(Timings {
        response_header: Duration::from_millis(500),
        error_body: Duration::from_millis(500),
        idle: Duration::from_millis(500),
    });

    let res = provider
        .handle_messages(msg_req("orcarouter/auto", true), ctx(None, None))
        .await;
    let outcome = res
        .extensions()
        .get::<NativeResponseOutcome>()
        .unwrap()
        .clone();
    let bytes = to_bytes(res.into_body(), usize::MAX).await.unwrap();
    assert!(String::from_utf8_lossy(&bytes).contains(STREAM_FAILURE));
    assert_eq!(outcome.failure().as_deref(), Some(STREAM_FAILURE));
}

#[tokio::test]
async fn stored_login_key_drives_catalog_and_messages() {
    let upstream = Upstream::spawn(|seen| async move {
        if seen.uri == "/v1/models" {
            Json(json!({
                "object": "list",
                "data": [
                    {"id": "orcarouter/auto", "supported_endpoint_types": ["anthropic", "openai"]},
                    {"id": "anthropic/claude-opus-5", "supported_endpoint_types": ["anthropic", "openai"]}
                ]
            }))
            .into_response()
        } else {
            Json(json!({
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "anthropic/claude-opus-5",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 3, "output_tokens": 2}
            }))
            .into_response()
        }
    })
    .await;

    let store = AuthStore::in_memory();
    store
        .save(auth::StoredAuth {
            key: SYNTHETIC_KEY.into(),
            user_id: Some("99".into()),
            scope: "api".into(),
            obtained_at_ms: 1000,
            oauth_host: "https://www.orcarouter.ai".into(),
        })
        .unwrap();

    let provider = OrcaRouterProvider::from_settings_and_store(
        &env(&[("CCP_ORCAROUTER_BASE_URL", &upstream.url)]),
        None,
        store.clone(),
    )
    .unwrap();

    assert!(provider.refresh_models().await.unwrap().is_none());
    assert_eq!(
        provider.supported_models(),
        vec!["orcarouter/anthropic/claude-opus-5", "orcarouter/auto"]
    );

    let res = provider
        .handle_messages(
            msg_req("orcarouter/anthropic/claude-opus-5", false),
            ctx(None, None),
        )
        .await;
    assert_eq!(res.status(), StatusCode::OK);
    let reqs = upstream.requests();
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[0].method, "GET");
    assert_eq!(reqs[0].uri, "/v1/models");
    assert_eq!(reqs[1].method, "POST");
    assert_eq!(
        reqs[1]
            .headers
            .get(header::AUTHORIZATION)
            .unwrap()
            .to_str()
            .unwrap(),
        format!("Bearer {SYNTHETIC_KEY}")
    );
    let sent: Value = serde_json::from_slice(&reqs[1].body).unwrap();
    assert_eq!(sent["model"], "anthropic/claude-opus-5");

    // Logging out drops stored auth and clears cached models on next refresh.
    store.clear().unwrap();
    assert!(provider.refresh_models().await.unwrap().is_none());
    assert!(provider.supported_models().is_empty());

    // Confirm Monitor RequestStatus stays untouched (compile-time sanity).
    let _ = RequestStatus::Started;
}

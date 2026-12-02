use axum::{
    Router,
    body::{Body, to_bytes},
    extract::Request,
};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    future::Future,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};
use tokio::{net::TcpListener, task::JoinHandle};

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

const SYNTHETIC_KEY: &str = "Synthetic-Gemini-key-for-loopback-0123456789";
const SYNTHETIC_MODEL: &str = "google-ai/gemini-9.not-listed[1M]";

struct Upstream {
    url: String,
    count: Arc<AtomicUsize>,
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
        F: Fn(usize, Request) -> Fut + Clone + Send + Sync + 'static,
        Fut: Future<Output = Response> + Send + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let count = Arc::new(AtomicUsize::new(0));
        let arrivals = count.clone();
        let router = Router::new().fallback(move |request: Request| {
            let ordinal = arrivals.fetch_add(1, Ordering::SeqCst) + 1;
            respond(ordinal, request)
        });
        let task = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        Self { url, count, task }
    }

    fn arrivals(&self) -> usize {
        self.count.load(Ordering::SeqCst)
    }

    fn provider(&self, upstream_streaming: bool) -> GoogleAiProvider {
        GoogleAiProvider::from_settings(
            &HashMap::new(),
            Some(&json!({
                "apiKey": SYNTHETIC_KEY,
                "baseUrl": format!("{}/synthetic-prefix/", self.url),
                "apiVersion": "v1beta",
                "upstreamStreaming": upstream_streaming,
            })),
        )
        .with_timings(Timings {
            retry_wait: Some(Duration::ZERO),
            ..Timings::default()
        })
    }
}

fn synthetic_step() -> Value {
    json!({"type":"model_output","content":[{"type":"text","text":"synthetic reply"}]})
}

fn synthetic_sse_event(value: Value) -> String {
    format!("data: {value}\n\n")
}

fn synthetic_start() -> String {
    synthetic_sse_event(json!({"event_type":"step.start","index":0,"step":synthetic_step()}))
}

fn synthetic_stream() -> String {
    format!(
        "{}{}{}",
        synthetic_start(),
        synthetic_sse_event(json!({"event_type":"step.stop","index":0})),
        synthetic_sse_event(json!({"event_type":"interaction.completed","interaction": {
            "status":"completed","steps":[synthetic_step()]
        }})),
    )
}

fn synthetic_interaction() -> Value {
    json!({"status":"completed","steps":[synthetic_step()]})
}

fn sse(body: impl Into<Body>) -> Response {
    ([(header::CONTENT_TYPE, "text/event-stream")], body.into()).into_response()
}

#[tokio::test]
async fn loopback_requests_return_buffered_messages_and_live_sse_with_the_original_model() {
    for upstream_streaming in [true, false] {
        let upstream = Upstream::spawn(move |_, request| async move {
            assert_eq!(request.method(), "POST");
            assert_eq!(request.uri(), "/synthetic-prefix/v1beta/interactions");
            assert_eq!(request.headers()["x-goog-api-key"], SYNTHETIC_KEY);
            assert!(
                request
                    .headers()
                    .iter()
                    .all(|(name, value)| name == "x-goog-api-key"
                        || !value.to_str().unwrap().contains(SYNTHETIC_KEY))
            );
            let body = to_bytes(request.into_body(), 4096).await.unwrap();
            let body: Value = serde_json::from_slice(&body).unwrap();
            assert!(!body.to_string().contains(SYNTHETIC_KEY));
            assert_eq!(body["store"], false);
            assert_eq!(body["stream"], upstream_streaming);
            assert_eq!(body["model"], "gemini-9.not-listed");
            if upstream_streaming {
                sse(synthetic_stream())
            } else {
                Json(synthetic_interaction()).into_response()
            }
        })
        .await;
        let provider = upstream.provider(upstream_streaming);
        for stream in [false, true] {
            let mut request = request(stream);
            request.model = Some(SYNTHETIC_MODEL.into());
            let response = provider.handle_messages(request, context()).await;
            assert_eq!(response.status(), StatusCode::OK);
            if stream {
                assert_eq!(
                    response.headers()[header::CONTENT_TYPE],
                    "text/event-stream"
                );
                let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
                let events = crate::providers::grok::translate::stream::SseDecoder::default()
                    .push(&bytes)
                    .unwrap();
                assert_eq!(
                    events.first().unwrap().event.as_deref(),
                    Some("message_start")
                );
                let start: Value = serde_json::from_str(&events.first().unwrap().data).unwrap();
                assert_eq!(start["message"]["model"], SYNTHETIC_MODEL);
                assert_eq!(
                    events.last().unwrap().event.as_deref(),
                    Some("message_stop")
                );
            } else {
                let response = response_json(response).await;
                assert_eq!(response["model"], SYNTHETIC_MODEL);
                assert_eq!(response["content"][0]["text"], "synthetic reply");
            }
        }
        assert_eq!(upstream.arrivals(), 2);
    }
}

#[tokio::test]
async fn model_requests_without_a_key_explain_which_key_settings_are_read() {
    let provider = GoogleAiProvider::from_settings(
        &HashMap::from([(
            "GOOGLE_API_KEY".into(),
            "synthetic-ignored-gemini-key".into(),
        )]),
        None,
    );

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
    let provider =
        GoogleAiProvider::from_settings(&HashMap::new(), Some(&json!({"clientId": false})));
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
        let provider = GoogleAiProvider::from_settings(&env, Some(&file));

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
        let provider = GoogleAiProvider::from_settings(&HashMap::new(), Some(&file));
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

#[tokio::test]
async fn invalid_requests_are_rejected_without_upstream_arrivals() {
    use crate::providers::google_ai::translate::envelope::encode_envelope;
    let upstream = Upstream::spawn(|_, _| async { StatusCode::IM_A_TEAPOT.into_response() }).await;
    let base = json!({"baseUrl":upstream.url,"apiKey":SYNTHETIC_KEY});
    for name in ["clientId", "clientSecret", "userAgent"] {
        let mut file = base.clone();
        file[name] = json!(null);
        let response = GoogleAiProvider::from_settings(&HashMap::new(), Some(&file))
            .handle_messages(request(false), context())
            .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{name}");
    }
    for name in [
        "CCP_GOOGLE_AI_CLIENT_ID",
        "CCP_GOOGLE_AI_CLIENT_SECRET",
        "CCP_GOOGLE_AI_USER_AGENT",
    ] {
        let response = GoogleAiProvider::from_settings(
            &HashMap::from([(name.into(), String::new())]),
            Some(&base),
        )
        .handle_messages(request(false), context())
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{name}");
    }
    let bad_base =
        json!({"baseUrl":format!("{}/?invalid=query", upstream.url), "apiKey":SYNTHETIC_KEY});
    let response = GoogleAiProvider::from_settings(&HashMap::new(), Some(&bad_base))
        .handle_messages(request(false), context())
        .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let no_key = json!({"baseUrl":upstream.url});
    let response = GoogleAiProvider::from_settings(&HashMap::new(), Some(&no_key))
        .handle_messages(request(false), context())
        .await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    let mut malformed_model = request(false);
    malformed_model.model = Some("google-ai/nested/model".into());
    let provider = upstream.provider(true);
    let response = provider.handle_messages(malformed_model, context()).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let signature =
        encode_envelope("gemini-4-neon", &json!({"type":"model_output"}), 1024).unwrap();
    for (override_fields, expected) in [
        (
            json!({"output_config":{"format":{"type":"synthetic"}}}),
            "output_config.format.type",
        ),
        (
            json!({"messages":[{"role":"user","content":[{"type":"document","source":{"type":"url","url":"https://synthetic.invalid/doc"}}]}]}),
            "document source type",
        ),
        (
            json!({"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"https://synthetic.invalid/img"}}]}]}),
            "image block source type",
        ),
        (
            json!({"tools":[{"name":"invalid tool","input_schema":{"type":"object"}}]}),
            "invalid tool",
        ),
        (
            json!({"messages":[{"role":"assistant","content":[{"type":"thinking","thinking":"synthetic","signature":signature}]}]}),
            "invalid_step",
        ),
        (
            json!({"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":""}}]}]}),
            "requires non-empty data",
        ),
    ] {
        let mut body = serde_json::to_value(request(true)).unwrap();
        body.as_object_mut()
            .unwrap()
            .extend(override_fields.as_object().unwrap().clone());
        let response = provider
            .handle_messages(serde_json::from_value(body).unwrap(), context())
            .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{expected}");
        let body = response_json(response).await;
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains(expected),
            "{expected}: {body}"
        );
    }
    assert_eq!(upstream.arrivals(), 0);
}

#[tokio::test]
async fn upstream_failures_retry_only_before_commit_and_within_the_retry_budget() {
    let upstream = Upstream::spawn(|ordinal, _| async move {
        if ordinal == 1 {
            StatusCode::BAD_GATEWAY.into_response()
        } else if ordinal == 2 {
            sse(synthetic_sse_event(
                json!({"event_type":"error","error":{"code":"service_unavailable"}}),
            ))
        } else {
            sse(synthetic_stream())
        }
    })
    .await;
    let response = upstream
        .provider(true)
        .handle_messages(request(true), context())
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), 4096).await.unwrap();
    assert!(std::str::from_utf8(&body).unwrap().contains("message_stop"));
    assert_eq!(upstream.arrivals(), 3);

    let upstream = Upstream::spawn(|_, _| async { StatusCode::BAD_GATEWAY.into_response() }).await;
    let provider = upstream.provider(true).with_timings(Timings {
        max_retries: 2,
        retry_wait: Some(Duration::ZERO),
        ..Timings::default()
    });
    let response = provider.handle_messages(request(true), context()).await;
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(upstream.arrivals(), 3);

    let upstream = Upstream::spawn(|_, _| async {
        sse(format!("{}{}", synthetic_start(), synthetic_sse_event(json!({"event_type":"error","error":{"code":"gateway_timeout","message":"synthetic failure"}}))))
    }).await;
    let response = upstream
        .provider(true)
        .handle_messages(request(true), context())
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let outcome = response
        .extensions()
        .get::<NativeResponseOutcome>()
        .unwrap()
        .clone();
    let body = to_bytes(response.into_body(), 4096).await.unwrap();
    let body = std::str::from_utf8(&body).unwrap();
    assert!(body.contains("event: error"), "{body}");
    assert!(!body.contains("message_stop"));
    assert!(outcome.failure().unwrap().contains("synthetic failure"));
    assert_eq!(upstream.arrivals(), 1);
}

#[tokio::test]
async fn a_connection_closed_before_headers_is_retried() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let file = json!({"baseUrl":format!("http://{}", listener.local_addr().unwrap()), "apiKey":SYNTHETIC_KEY});
    let task = tokio::spawn(async move {
        for ordinal in 1..=2 {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut prefix = [0; 5];
            tokio::time::timeout(Duration::from_secs(2), socket.read_exact(&mut prefix))
                .await
                .expect("loopback request prefix timed out")
                .expect("read loopback request prefix");
            assert_eq!(&prefix, b"POST ");
            if ordinal == 2 {
                let body = synthetic_stream();
                socket.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes()).await.unwrap();
            }
        }
    });
    let provider =
        GoogleAiProvider::from_settings(&HashMap::new(), Some(&file)).with_timings(Timings {
            start_timeout: Some(Duration::from_secs(3)),
            retry_wait: Some(Duration::ZERO),
            ..Timings::default()
        });
    let response = provider.handle_messages(request(false), context()).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response_json(response).await["content"][0]["text"],
        "synthetic reply"
    );
    task.await.unwrap();
}

#[tokio::test]
async fn rate_limits_and_invalid_media_responses_are_never_retried() {
    let upstream = Upstream::spawn(|ordinal, req| async move {
        if ordinal == 1 {
            return (
                StatusCode::TOO_MANY_REQUESTS,
                [(header::RETRY_AFTER, "17")],
                Json(json!({
                    "error":{"code":"rate_limit_exceeded","message":"synthetic quota exceeded"}
                })),
            )
                .into_response();
        }
        let bytes = to_bytes(req.into_body(), 4096).await.unwrap();
        let payload: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            payload["input"][0]["content"][0]["data"],
            "!synthetic-invalid-base64!"
        );
        (
            StatusCode::BAD_REQUEST,
            Json(json!({"error":{"code":"invalid_request","message":"invalid synthetic base64"}})),
        )
            .into_response()
    })
    .await;
    let provider = upstream.provider(true);
    let response = provider.handle_messages(request(true), context()).await;
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(response.headers()[header::RETRY_AFTER], "17");
    let body = response_json(response).await;
    let message = body["error"]["message"].as_str().unwrap();
    assert!(message.contains("synthetic quota exceeded"), "{message}");
    assert!(
        message.contains("If this is the Gemini API spend cap"),
        "{message}"
    );
    assert_eq!(upstream.arrivals(), 1);
    let body = serde_json::from_value(json!({
        "model": SYNTHETIC_MODEL, "max_tokens":64,
        "messages":[{"role":"user","content":[{"type":"image","source":{
            "type":"base64","media_type":"image/png","data":"!synthetic-invalid-base64!"
        }}]}]
    }))
    .unwrap();
    let response = provider.handle_messages(body, context()).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(
        response_json(response).await["error"]["message"]
            .as_str()
            .unwrap()
            .contains("invalid synthetic base64")
    );
    assert_eq!(upstream.arrivals(), 2);
}

#[tokio::test]
async fn wait_floor_past_start_deadline_returns_the_last_error() {
    let upstream = Upstream::spawn(|_, _| async {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            [(header::RETRY_AFTER, "30")],
            Json(json!({"error":{"message":"synthetic busy"}})),
        )
            .into_response()
    })
    .await;
    let provider = upstream.provider(true).with_timings(Timings {
        start_timeout: Some(Duration::from_secs(2)),
        retry_wait: Some(Duration::ZERO),
        ..Timings::default()
    });
    let response = provider.handle_messages(request(true), context()).await;
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert!(
        response_json(response).await["error"]["message"]
            .as_str()
            .unwrap()
            .contains("synthetic busy")
    );
    assert_eq!(upstream.arrivals(), 1);
}

fn held_body(first: impl Into<axum::body::Bytes>) -> Body {
    use futures_util::{StreamExt, stream};
    let first = first.into();
    Body::from_stream(
        stream::once(async move { Ok::<_, std::convert::Infallible>(first) })
            .chain(stream::pending()),
    )
}

#[tokio::test]
async fn neither_partial_upstream_mode_emits_headers_or_ping_before_commit() {
    for streamed in [true, false] {
        let arrived = Arc::new(tokio::sync::Notify::new());
        let upstream_arrived = arrived.clone();
        let upstream = Upstream::spawn(move |_, _| {
            let upstream_arrived = upstream_arrived.clone();
            async move {
                upstream_arrived.notify_one();
                if streamed {
                    sse(held_body(synthetic_sse_event(
                        json!({"event_type":"interaction.created", "interaction":{"id":"synthetic"}}),
                    )))
                } else {
                    held_body("{\"status\":\"completed\",\"steps\":[").into_response()
                }
            }
        })
        .await;
        let provider = upstream.provider(streamed).with_timings(Timings {
            start_timeout: Some(Duration::from_secs(2)),
            ping_interval: Duration::from_millis(5),
            ..Timings::default()
        });
        let pending = provider.handle_messages(request(true), context());
        tokio::pin!(pending);
        tokio::select! {
            () = arrived.notified() => {},
            response = &mut pending => panic!("response resolved before the upstream opened: {}", response.status()),
        }
        assert!(
            tokio::time::timeout(Duration::from_millis(100), &mut pending)
                .await
                .is_err()
        );
        assert_eq!(upstream.arrivals(), 1);
        let response = pending.await;
        assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(response_json(response).await["error"]["type"], "api_error");
        assert_eq!(upstream.arrivals(), 1);
    }
}

// Keep Tokio runnable while loopback I/O registers. An idle paused runtime
// would otherwise jump to a deadline before the socket became readable.
async fn drive_without_advancing_clock<F: Future>(future: F) -> F::Output {
    tokio::pin!(future);
    let watchdog = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        if let std::task::Poll::Ready(output) = futures_util::poll!(&mut future) {
            return output;
        }
        assert!(
            std::time::Instant::now() < watchdog,
            "loopback I/O did not settle"
        );
        tokio::task::yield_now().await;
    }
}

#[tokio::test(start_paused = true)]
async fn unoverridden_start_deadline_uses_default_and_configured_settings() {
    use futures_util::poll;
    use std::task::Poll;
    use tokio::{
        sync::Notify,
        time::{Instant, advance},
    };

    let tick = Duration::from_millis(1);
    for (configured, expected) in [(None, 300), (Some(47), 47)] {
        let arrived = Arc::new(Notify::new());
        let upstream_arrived = arrived.clone();
        let upstream = Upstream::spawn(move |_, _| {
            let upstream_arrived = upstream_arrived.clone();
            async move {
                upstream_arrived.notify_one();
                sse(held_body(synthetic_sse_event(
                    json!({"event_type":"interaction.created"}),
                )))
            }
        })
        .await;
        let mut settings = json!({"apiKey": SYNTHETIC_KEY, "baseUrl": upstream.url});
        if let Some(secs) = configured {
            settings["startTimeoutSecs"] = json!(secs);
        }
        let provider = GoogleAiProvider::from_settings(&HashMap::new(), Some(&settings));
        let start = Instant::now();
        let pending = provider.handle_messages(request(true), context());
        tokio::pin!(pending);
        drive_without_advancing_clock(async {
            tokio::select! {
                () = arrived.notified() => {},
                response = &mut pending => panic!("response before upstream arrival: {}", response.status()),
            }
        }).await;
        assert_eq!(start.elapsed(), Duration::ZERO);
        let expected = Duration::from_secs(expected);
        advance(expected - tick).await;
        assert!(
            poll!(&mut pending).is_pending(),
            "response before the settings deadline {expected:?}"
        );
        advance(tick * 2).await;
        let Poll::Ready(response) = poll!(&mut pending) else {
            panic!("response stayed pending after the settings deadline {expected:?}");
        };
        assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(upstream.arrivals(), 1);
    }
}

#[tokio::test(start_paused = true)]
async fn downstream_text_restarts_the_full_ping_interval() {
    use futures_util::{StreamExt, poll, stream};
    use std::{convert::Infallible, sync::Mutex, task::Poll};
    use tokio::{
        sync::oneshot,
        time::{Instant, advance},
    };

    let (release, delta_ready) = oneshot::channel();
    let delta_ready = Arc::new(Mutex::new(Some(delta_ready)));
    let upstream = Upstream::spawn(move |_, _| {
        let delta_ready = delta_ready.lock().unwrap().take().unwrap();
        async move {
            let first = stream::iter([Ok::<_, Infallible>(synthetic_start())]);
            let delta = stream::once(async move {
                delta_ready.await.unwrap();
                Ok(synthetic_sse_event(json!({
                    "event_type":"step.delta", "index":0, "delta":{"type":"text","text":"synthetic delta"},
                })))
            });
            sse(Body::from_stream(first.chain(delta).chain(stream::pending())))
        }
    }).await;
    let interval = Duration::from_secs(10);
    let tick = Duration::from_millis(1);
    let provider = upstream.provider(true).with_timings(Timings {
        ping_interval: interval,
        ..Timings::default()
    });
    let response =
        drive_without_advancing_clock(provider.handle_messages(request(true), context())).await;
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body().into_data_stream();
    for event in [
        "message_start",
        "content_block_start",
        "content_block_delta",
    ] {
        let chunk = drive_without_advancing_clock(body.next())
            .await
            .unwrap()
            .unwrap();
        assert!(
            std::str::from_utf8(&chunk)
                .unwrap()
                .starts_with(&format!("event: {event}\n"))
        );
    }
    advance(interval - tick).await;
    assert!(
        poll!(body.next()).is_pending(),
        "early ping before the first interval"
    );

    release.send(()).unwrap();
    let chunk = drive_without_advancing_clock(body.next())
        .await
        .unwrap()
        .unwrap();
    let chunk = std::str::from_utf8(&chunk).unwrap();
    assert!(chunk.starts_with("event: content_block_delta\n") && chunk.contains("synthetic delta"));
    let last_write = Instant::now();
    advance(tick * 2).await;
    assert!(
        poll!(body.next()).is_pending(),
        "old ping deadline survived the text write"
    );
    advance(interval - tick * 3).await;
    assert_eq!(last_write.elapsed(), interval - tick);
    assert!(
        poll!(body.next()).is_pending(),
        "ping before a full interval of silence"
    );
    advance(tick * 2).await;
    let Poll::Ready(Some(Ok(chunk))) = poll!(body.next()) else {
        panic!("no ping after a full interval of silence");
    };
    assert!(chunk.starts_with(b"event: ping\n"));
    assert_eq!(upstream.arrivals(), 1);
}

#[tokio::test]
async fn oversize_stream_and_buffered_bodies_fail_before_parsing_or_eof() {
    use crate::providers::vertex::MAX_BUFFERED_RESPONSE_BYTES;
    for streamed in [true, false] {
        let upstream = Upstream::spawn(move |_, _| async move {
            if streamed {
                sse(held_body(synthetic_sse_event(
                    json!({"event_type":"synthetic_unknown", "text":"x".repeat(66000)}),
                )))
            } else {
                held_body(vec![b' '; MAX_BUFFERED_RESPONSE_BYTES + 1]).into_response()
            }
        })
        .await;
        let file = json!({"baseUrl":upstream.url,"apiKey":SYNTHETIC_KEY,"upstreamStreaming":streamed,"maxThoughtBytes":256});
        let provider =
            GoogleAiProvider::from_settings(&HashMap::new(), Some(&file)).with_timings(Timings {
                start_timeout: Some(Duration::from_secs(3)),
                ..Timings::default()
            });
        let response = provider.handle_messages(request(true), context()).await;
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        let body = response_json(response).await;
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("response buffer limit"),
            "{body}"
        );
        assert_eq!(upstream.arrivals(), 1);
    }
}

#[tokio::test]
async fn committed_stream_pings_during_silence_then_ends_with_idle_error() {
    let upstream = Upstream::spawn(|_, _| async { sse(held_body(synthetic_start())) }).await;
    let provider = upstream.provider(true).with_timings(Timings {
        ping_interval: Duration::from_millis(15),
        idle_timeout: Duration::from_millis(100),
        ..Timings::default()
    });
    let response = provider.handle_messages(request(true), context()).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), 4096).await.unwrap();
    let body = std::str::from_utf8(&body).unwrap();
    let start = body.find("event: message_start").unwrap();
    let ping = body.find("event: ping").unwrap();
    let error = body.find("event: error").unwrap();
    assert!(start < ping && ping < error, "{body}");
    assert_eq!(upstream.arrivals(), 1);
}

#[tokio::test]
async fn dropping_the_downstream_body_releases_the_held_upstream() {
    use futures_util::{StreamExt, stream};
    use tokio::sync::Notify;
    struct Dropped(Arc<Notify>);
    impl Drop for Dropped {
        fn drop(&mut self) {
            self.0.notify_one();
        }
    }
    let notified = Arc::new(Notify::new());
    let peer = notified.clone();
    let upstream = Upstream::spawn(move |_, _| {
        let peer = peer.clone();
        async move {
            let guard = Dropped(peer);
            let held =
                stream::pending::<Result<String, std::convert::Infallible>>().map(move |chunk| {
                    let _ = &guard;
                    chunk
                });
            sse(Body::from_stream(
                stream::once(async { Ok(synthetic_start()) }).chain(held),
            ))
        }
    })
    .await;
    let response = upstream
        .provider(true)
        .handle_messages(request(true), context())
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    drop(response);
    tokio::time::timeout(Duration::from_secs(2), notified.notified())
        .await
        .unwrap();
    assert_eq!(upstream.arrivals(), 1);
}

fn assert_no_key(text: &str) {
    for secret in [
        SYNTHETIC_KEY,
        &SYNTHETIC_KEY[..12],
        &SYNTHETIC_KEY.to_ascii_lowercase()[..12],
    ] {
        assert!(!text.contains(secret), "key fragment leaked");
    }
}

fn verify_capture_tree(root: &std::path::Path, all_names: &mut Vec<String>) {
    for entry in std::fs::read_dir(root).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_dir() {
            verify_capture_tree(&entry.path(), all_names);
        } else {
            let path = entry.path();
            let file_name = entry.file_name().into_string().unwrap();
            let text = std::fs::read_to_string(&path).unwrap();
            assert_no_key(&text);
            if file_name.contains("021-upstream-request-metadata") {
                let payload: Value = serde_json::from_str(&text).unwrap();
                assert_eq!(payload["headers"], json!({"x-goog-api-key":"[redacted]"}));
                assert!(
                    payload["header_names"]
                        .as_array()
                        .unwrap()
                        .contains(&json!("accept"))
                );
                assert!(!text.contains("text/event-stream"));
            }
            all_names.push(file_name);
        }
    }
}

#[tokio::test]
async fn upstream_key_echoes_are_scrubbed_from_errors_and_every_capture_file() {
    let upstream = Upstream::spawn(|ordinal, _| async move {
        let prefix = &SYNTHETIC_KEY[..12];
        match ordinal {
            1 => (StatusCode::BAD_REQUEST, Json(json!({"error":{"code":SYNTHETIC_KEY,"message":format!("echo {prefix} {SYNTHETIC_KEY}"), (SYNTHETIC_KEY): true}}))).into_response(),
            2 => sse(synthetic_sse_event(json!({"event_type":"error", "error":{"code":SYNTHETIC_KEY,"message":format!("echo {prefix} {SYNTHETIC_KEY}")}}))),
            3 => sse(format!("{}{}{}", synthetic_sse_event(json!({"event_type":"interaction.created", "interaction":{(SYNTHETIC_KEY):true}})), synthetic_start(), synthetic_sse_event(json!({"event_type":SYNTHETIC_KEY})))),
            _ => sse(format!("{}{}", synthetic_start(), synthetic_sse_event(json!({"event_type":"error", "error":{"code":SYNTHETIC_KEY,"message":format!("echo {prefix} {SYNTHETIC_KEY}")}})))),
        }
    }).await;
    let temp = tempfile::tempdir().unwrap();
    let provider = upstream.provider(true);
    for ordinal in 1..=4 {
        let root = temp.path().join(format!("synthetic-{ordinal}"));
        let mut ctx = context();
        ctx.traffic = Some(Arc::new(crate::traffic::test_capture(root.clone())));
        if ordinal == 2 {
            let result = provider
                .generate_anthropic_stream(request(false), ctx)
                .await;
            let error = result
                .err()
                .expect("upstream error before streamed response");
            assert_no_key(&format!("{error:?}"));
            assert_eq!(error.status, StatusCode::BAD_GATEWAY);
        } else {
            let response = provider.handle_messages(request(true), ctx).await;
            assert_eq!(
                response.status(),
                if ordinal == 1 {
                    StatusCode::BAD_REQUEST
                } else {
                    StatusCode::OK
                }
            );
            let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
            let text = std::str::from_utf8(&bytes).unwrap();
            assert_no_key(text);
            assert!(
                text.contains(if ordinal == 1 {
                    "invalid_request_error"
                } else {
                    "event: error"
                }),
                "{text}"
            );
        }
        let mut names = Vec::new();
        verify_capture_tree(&root, &mut names);
        for expected in [
            "020-upstream-request",
            "021-upstream-request-metadata",
            "030-upstream-response-headers",
            "061-google-ai-stream-summary",
        ] {
            assert!(
                names.iter().any(|name| name.contains(expected)),
                "{expected}: {names:?}"
            );
        }
        let expected = if ordinal == 1 {
            "031-upstream-error-body"
        } else {
            "040-upstream-event"
        };
        assert!(
            names.iter().any(|name| name.contains(expected)),
            "{expected}: {names:?}"
        );
    }
    assert_eq!(upstream.arrivals(), 4);
}

#[tokio::test]
async fn a_valid_commit_frame_is_not_lost_before_a_malformed_frame_in_the_same_chunk() {
    let upstream = Upstream::spawn(|_, _| async {
        let mut bytes = synthetic_start().into_bytes();
        bytes.extend_from_slice(b"data: \xff\n\n");
        sse(bytes)
    })
    .await;
    let response = upstream
        .provider(true)
        .handle_messages(request(true), context())
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), 4096).await.unwrap();
    let body = std::str::from_utf8(&body).unwrap();
    assert!(
        body.find("event: message_start").unwrap() < body.find("event: error").unwrap(),
        "{body}"
    );
    assert!(body.contains("Malformed Gemini API event stream"), "{body}");
    assert_eq!(upstream.arrivals(), 1);
}

#[tokio::test]
async fn generation_adapts_a_buffered_upstream_into_live_anthropic_sse() {
    let upstream =
        Upstream::spawn(|_, _| async { Json(synthetic_interaction()).into_response() }).await;
    let result = upstream
        .provider(false)
        .generate_anthropic_stream(request(false), context())
        .await
        .unwrap();
    assert_eq!(result.resolved_model, "gemini-4-neon");
    let GenerationBody::LiveSse(body) = result.body else {
        panic!("expected live SSE")
    };
    let bytes = to_bytes(body, 4096).await.unwrap();
    assert!(
        std::str::from_utf8(&bytes)
            .unwrap()
            .contains("event: message_stop")
    );
    assert_eq!(upstream.arrivals(), 1);
}

#[tokio::test(start_paused = true)]
async fn staged_terminal_survives_downstream_backpressure_past_the_idle_limit() {
    use futures_util::StreamExt;
    let upstream = Upstream::spawn(|_, _| async { sse(synthetic_stream()) }).await;
    let limit = Duration::from_secs(5);
    let provider = upstream.provider(true).with_timings(Timings {
        idle_timeout: limit,
        ..Timings::default()
    });
    let response =
        drive_without_advancing_clock(provider.handle_messages(request(true), context())).await;
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body().into_data_stream();
    let start = body.next().await.unwrap().unwrap();
    assert!(start.starts_with(b"event: message_start\n"));
    tokio::time::advance(limit * 2).await;
    let remaining = body.collect::<Vec<_>>().await;
    let remaining: Vec<_> = remaining
        .into_iter()
        .flat_map(|chunk| chunk.unwrap().to_vec())
        .collect();
    let text = std::str::from_utf8(&remaining).unwrap();
    assert!(text.contains("event: message_stop"), "{text}");
    assert!(!text.contains("event: error"), "{text}");
    assert_eq!(upstream.arrivals(), 1);
}

async fn wait_for_captured_response<F: Future>(
    mut pending: std::pin::Pin<&mut F>,
    root: &std::path::Path,
    artifact: &str,
) {
    drive_without_advancing_clock(std::future::poll_fn(|cx| {
        use std::task::Poll;
        assert!(
            pending.as_mut().poll(cx).is_pending(),
            "request resolved before {artifact}"
        );
        if std::fs::read_dir(root)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .any(|entry| entry.file_name().to_string_lossy().contains(artifact))
        {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    }))
    .await;
}

#[tokio::test(start_paused = true)]
async fn retry_waking_after_the_start_deadline_returns_the_last_failure_without_sending() {
    let upstream = Upstream::spawn(|ordinal, _| async move {
        assert_eq!(ordinal, 1, "retry sent after the start deadline");
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error":{"message":"synthetic unavailable"}})),
        )
            .into_response()
    })
    .await;
    let temp = tempfile::tempdir().unwrap();
    let mut request_context = context();
    request_context.traffic = Some(Arc::new(crate::traffic::test_capture(
        temp.path().to_owned(),
    )));
    let provider = upstream.provider(true).with_timings(Timings {
        start_timeout: Some(Duration::from_secs(10)),
        retry_wait: Some(Duration::from_secs(2)),
        ..Timings::default()
    });
    let pending = provider.handle_messages(request(true), request_context);
    tokio::pin!(pending);
    wait_for_captured_response(pending.as_mut(), temp.path(), "031-upstream-error-body").await;
    tokio::time::advance(Duration::from_secs(11)).await;
    let response = pending.await;
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(
        response_json(response).await["error"]["message"],
        "synthetic unavailable"
    );
    assert_eq!(upstream.arrivals(), 1);

    let files: Vec<_> = std::fs::read_dir(temp.path())
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    for suffix in [
        "-020-upstream-request.json",
        "-021-upstream-request-metadata.json",
    ] {
        let artifacts: Vec<_> = files
            .iter()
            .filter(|path| {
                path.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .ends_with(suffix)
            })
            .collect();
        assert_eq!(
            artifacts.len(),
            1,
            "unexpected {suffix} artifacts: {artifacts:?}"
        );
        if suffix == "-021-upstream-request-metadata.json" {
            let metadata: Value =
                serde_json::from_slice(&std::fs::read(artifacts[0]).unwrap()).unwrap();
            assert_eq!(metadata["attempt"], 1);
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_rate_limit_with_a_slow_body_preserves_the_header_status_and_retry_after() {
    let upstream = Upstream::spawn(|_, _| async {
        (
            StatusCode::TOO_MANY_REQUESTS,
            [(header::RETRY_AFTER, "23")],
            held_body("{\"error\":"),
        )
            .into_response()
    })
    .await;
    let temp = tempfile::tempdir().unwrap();
    let mut request_context = context();
    request_context.traffic = Some(Arc::new(crate::traffic::test_capture(
        temp.path().to_owned(),
    )));
    let provider = upstream.provider(true).with_timings(Timings {
        start_timeout: Some(Duration::from_secs(4)),
        ..Timings::default()
    });
    let pending = provider.handle_messages(request(true), request_context);
    tokio::pin!(pending);
    wait_for_captured_response(
        pending.as_mut(),
        temp.path(),
        "030-upstream-response-headers",
    )
    .await;
    tokio::time::advance(Duration::from_secs(5)).await;
    let response = pending.await;
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(response.headers()[header::RETRY_AFTER], "23");
    assert_eq!(
        response_json(response).await["error"]["type"],
        "rate_limit_error"
    );
    assert_eq!(upstream.arrivals(), 1);
}

#[tokio::test]
async fn punctuation_in_the_configured_key_cannot_corrupt_the_sse_error_schema() {
    const PUNCTUATION_KEY: &str = r#"{"error":{"message":"synthetic"},"type":"error"}"#;
    let upstream = Upstream::spawn(|_, incoming| async move {
        assert_eq!(incoming.headers()["x-goog-api-key"], PUNCTUATION_KEY);
        sse(format!(
            "{}{}",
            synthetic_start(),
            synthetic_sse_event(json!({"event_type":"error", "error":{
                "code":"api_error", "message":format!("synthetic echo {PUNCTUATION_KEY}")
            }}))
        ))
    })
    .await;
    let provider = GoogleAiProvider::from_settings(
        &HashMap::new(),
        Some(&json!({
            "apiKey": PUNCTUATION_KEY, "baseUrl": upstream.url,
        })),
    );
    let response = provider.handle_messages(request(true), context()).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), 4096).await.unwrap();
    let events = crate::providers::grok::translate::stream::SseDecoder::default()
        .push(&body)
        .unwrap();
    let event = events
        .iter()
        .find(|event| event.event.as_deref() == Some("error"))
        .unwrap();
    let data: Value =
        serde_json::from_str(&event.data).expect("error event must contain valid JSON");
    assert_eq!(data["type"], "error");
    assert_eq!(data["error"]["type"], "api_error");
    let message = data["error"]["message"].as_str().unwrap();
    assert!(!message.contains(PUNCTUATION_KEY) && !message.contains(&PUNCTUATION_KEY[..12]));
    assert!(message.contains("synthetic echo"), "{message}");
}

#[tokio::test]
async fn complete_comments_refresh_idle_time_but_unfinished_frames_do_not() {
    use futures_util::{StreamExt, stream};
    use std::convert::Infallible;
    let limit = Duration::from_millis(200);
    for complete in [true, false] {
        let upstream = Upstream::spawn(move |_, _| async move {
            let body = stream::iter([Ok::<_, Infallible>(synthetic_start())]).chain(stream::unfold(0, move |index| async move {
                if index == 9 { return None; }
                tokio::time::sleep(limit / 4).await;
                let frame = if index == 8 {
                    format!("{}{}", synthetic_sse_event(json!({"event_type":"step.stop","index":0})),
                        synthetic_sse_event(json!({"event_type":"interaction.completed","interaction":{"status":"completed","steps":[synthetic_step()]}})))
                } else if complete {
                    // CRLF boundaries are split across HTTP body chunks.
                    if index % 2 == 0 { ": beat\r\n\r".into() } else { "\n".into() }
                } else {
                    if index == 0 { ": unfinished".into() } else { " drip".into() }
                };
                Some((Ok(frame), index + 1))
            }));
            sse(Body::from_stream(body))
        }).await;
        let provider = upstream.provider(true).with_timings(Timings {
            idle_timeout: limit,
            ping_interval: Duration::from_millis(20),
            ..Timings::default()
        });
        let response = provider.handle_messages(request(true), context()).await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), 8192).await.unwrap();
        let text = std::str::from_utf8(&bytes).unwrap();
        assert_eq!(
            text.contains("event: message_stop"),
            complete,
            "complete={complete}: {text}"
        );
        assert_eq!(
            text.contains("event: error"),
            !complete,
            "complete={complete}: {text}"
        );
        if !complete {
            assert!(text.contains("disconnected before completing"), "{text}");
        }
        assert_eq!(upstream.arrivals(), 1);
    }
}

#[tokio::test]
async fn upstream_redirects_never_reach_the_destination_or_trigger_a_retry() {
    let destination =
        Upstream::spawn(|_, _| async { StatusCode::IM_A_TEAPOT.into_response() }).await;
    let location = format!("{}/synthetic-destination", destination.url);
    let upstream = Upstream::spawn(move |ordinal, _| {
        let location = location.clone();
        async move {
            let status = if ordinal == 1 {
                StatusCode::TEMPORARY_REDIRECT
            } else {
                StatusCode::FOUND
            };
            (status, [(header::LOCATION, location)]).into_response()
        }
    })
    .await;
    let provider = upstream.provider(true);
    for (ordinal, status) in [(1, 307), (2, 302)] {
        let response = provider.handle_messages(request(true), context()).await;
        assert_eq!(
            response.status(),
            StatusCode::BAD_GATEWAY,
            "upstream sent {status}"
        );
        let error = response_json(response).await;
        assert_eq!(error["error"]["type"], "api_error");
        assert_eq!(
            error["error"]["message"],
            format!("Gemini API returned HTTP {status}.")
        );
        assert_eq!(upstream.arrivals(), ordinal);
        assert_eq!(destination.arrivals(), 0);
    }
}

#[tokio::test(start_paused = true)]
async fn an_overdue_ping_does_not_hold_a_staged_terminal_from_a_slow_reader() {
    use futures_util::StreamExt;
    let upstream = Upstream::spawn(|_, _| async { sse(synthetic_stream()) }).await;
    let interval = Duration::from_secs(10);
    let provider = upstream.provider(true).with_timings(Timings {
        ping_interval: interval,
        ..Timings::default()
    });
    let response =
        drive_without_advancing_clock(provider.handle_messages(request(true), context())).await;
    let mut body = response.into_body().into_data_stream();
    let mut pings = 0;
    for _ in 0..12 {
        tokio::time::advance(interval * 2).await;
        let chunk = drive_without_advancing_clock(body.next())
            .await
            .unwrap()
            .unwrap();
        if chunk.starts_with(b"event: ping\n") {
            pings += 1;
            assert!(pings <= 1, "a second overdue ping held up the terminal");
        }
        assert!(!chunk.starts_with(b"event: error\n"));
        if chunk.starts_with(b"event: message_stop\n") {
            assert_eq!(upstream.arrivals(), 1);
            return;
        }
    }
    panic!("the staged terminal was never written");
}

#[tokio::test(start_paused = true)]
async fn a_zero_ping_interval_disables_pings_without_starving_input() {
    use futures_util::StreamExt;
    let upstream = Upstream::spawn(|_, _| async { sse(synthetic_stream()) }).await;
    let provider = upstream.provider(true).with_timings(Timings {
        ping_interval: Duration::ZERO,
        ..Timings::default()
    });
    let response =
        drive_without_advancing_clock(provider.handle_messages(request(true), context())).await;
    let mut body = response.into_body().into_data_stream();
    for _ in 0..12 {
        let chunk = drive_without_advancing_clock(body.next())
            .await
            .unwrap()
            .unwrap();
        assert!(!chunk.starts_with(b"event: ping\n"));
        assert!(!chunk.starts_with(b"event: error\n"));
        if chunk.starts_with(b"event: message_stop\n") {
            assert_eq!(upstream.arrivals(), 1);
            return;
        }
    }
    panic!("the staged terminal was never written");
}

async fn controllable_sse_upstream(
    first: String,
) -> (Upstream, tokio::sync::mpsc::UnboundedSender<String>) {
    use futures_util::{StreamExt, stream};
    use std::{convert::Infallible, sync::Mutex};
    let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
    let receiver = Arc::new(Mutex::new(Some(receiver)));
    let upstream = Upstream::spawn(move |_, _| {
        let receiver = receiver.lock().unwrap().take().unwrap();
        let first = first.clone();
        async move {
            let rest = stream::unfold(receiver, |mut receiver| async move {
                Some((Ok::<_, Infallible>(receiver.recv().await?), receiver))
            });
            sse(Body::from_stream(stream::iter([Ok(first)]).chain(rest)))
        }
    })
    .await;
    (upstream, sender)
}

#[tokio::test(start_paused = true)]
async fn tool_argument_frames_without_downstream_output_still_allow_regular_pings() {
    use futures_util::{StreamExt, poll};
    let step = json!({"type":"function_call","id":"synthetic_call","name":"synthetic_tool"});
    let (upstream, sender) = controllable_sse_upstream(synthetic_sse_event(json!({
        "event_type":"step.start", "index":0, "step":step,
    })))
    .await;
    let interval = Duration::from_secs(10);
    let provider = upstream.provider(true).with_timings(Timings {
        ping_interval: interval,
        ..Timings::default()
    });
    let mut request = request(true);
    request.extra.insert(
        "tools".into(),
        json!([{"name":"synthetic_tool","input_schema":{"type":"object"}}]),
    );
    let response =
        drive_without_advancing_clock(provider.handle_messages(request, context())).await;
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body().into_data_stream();
    let chunk = drive_without_advancing_clock(body.next())
        .await
        .unwrap()
        .unwrap();
    assert!(chunk.starts_with(b"event: message_start\n"));
    let tick = Duration::from_millis(1);
    for pieces in [["{\"x\":\"", "a"], ["b", "c"], ["d", "\"}"]] {
        let send_piece = |piece| {
            sender.send(synthetic_sse_event(json!({
            "event_type":"step.delta", "index":0, "delta":{"type":"arguments_delta","arguments":piece},
        }))).unwrap()
        };
        tokio::time::advance(interval / 2).await;
        send_piece(pieces[0]);
        assert!(
            poll!(body.next()).is_pending(),
            "unexpected early output for a buffered delta"
        );
        tokio::time::advance(interval / 2 - tick).await;
        assert!(
            poll!(body.next()).is_pending(),
            "ping before a full interval of silence"
        );
        send_piece(pieces[1]);
        tokio::time::advance(tick * 2).await;
        let chunk = drive_without_advancing_clock(body.next())
            .await
            .unwrap()
            .unwrap();
        assert!(
            chunk.starts_with(b"event: ping\n"),
            "expected a ping while buffering arguments: {chunk:?}"
        );
    }
    let mut completed_step = step;
    completed_step["arguments"] = json!({"x":"abcd"});
    sender
        .send(synthetic_sse_event(
            json!({"event_type":"step.stop","index":0}),
        ))
        .unwrap();
    sender
        .send(synthetic_sse_event(
            json!({"event_type":"interaction.completed","interaction":{
                "status":"completed","steps":[completed_step],
            }}),
        ))
        .unwrap();
    let bytes = drive_without_advancing_clock(async {
        let mut bytes = Vec::new();
        while let Some(chunk) = body.next().await {
            bytes.extend_from_slice(&chunk.unwrap());
        }
        bytes
    })
    .await;
    let output = std::str::from_utf8(&bytes).unwrap();
    assert!(
        output.contains("abcd") && output.contains("event: message_stop\n"),
        "{output}"
    );
    assert_eq!(upstream.arrivals(), 1);
}

#[tokio::test(start_paused = true)]
async fn an_overdue_ping_runs_after_a_buffered_argument_delta_before_more_ready_input() {
    assert_staged_tool_call_after_pause(Duration::from_secs(10), true).await;
}

#[tokio::test(start_paused = true)]
async fn zero_ping_interval_keeps_a_staged_tool_call_free_of_keepalives() {
    assert_staged_tool_call_after_pause(Duration::ZERO, false).await;
}

async fn assert_staged_tool_call_after_pause(ping_interval: Duration, expect_ping: bool) {
    use crate::providers::grok::translate::stream::SseDecoder;
    use futures_util::StreamExt;
    use tokio::time::advance;

    let step = json!({"type":"function_call","id":"synthetic_call","name":"synthetic_tool"});
    let arguments = json!({"value":"synthetic argument"});
    let mut completed_step = step.clone();
    completed_step["arguments"] = arguments.clone();
    let staged: String = [
        json!({"event_type":"step.start","index":0,"step":step}),
        json!({"event_type":"step.delta","index":0,"delta":{
            "type":"arguments_delta","arguments":arguments.to_string(),
        }}),
        json!({"event_type":"step.stop","index":0}),
        json!({"event_type":"interaction.completed","interaction":{
            "status":"completed","steps":[completed_step],
        }}),
    ]
    .into_iter()
    .map(synthetic_sse_event)
    .collect();
    let upstream = Upstream::spawn(move |_, _| {
        let staged = staged.clone();
        async move { sse(staged) }
    })
    .await;
    let provider = upstream.provider(true).with_timings(Timings {
        ping_interval,
        ..Timings::default()
    });
    let mut request = request(true);
    request.extra.insert(
        "tools".into(),
        json!([{"name":"synthetic_tool","input_schema":{"type":"object"}}]),
    );
    let response =
        drive_without_advancing_clock(provider.handle_messages(request, context())).await;
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body().into_data_stream();
    let start = drive_without_advancing_clock(body.next())
        .await
        .unwrap()
        .unwrap();
    assert!(start.starts_with(b"event: message_start\n"));

    advance(Duration::from_secs(20)).await;
    if expect_ping {
        let first = drive_without_advancing_clock(body.next())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(&first[..], b"event: ping\ndata: {\"type\":\"ping\"}\n\n");
    }
    let rest = drive_without_advancing_clock(to_bytes(Body::from_stream(body), 4096))
        .await
        .unwrap();
    let events = SseDecoder::default().push(&rest).unwrap();
    assert_eq!(
        events
            .iter()
            .filter_map(|event| event.event.as_deref())
            .collect::<Vec<_>>(),
        [
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop"
        ],
    );
    let block: Value = serde_json::from_str(&events[0].data).unwrap();
    assert_eq!(
        block["content_block"],
        json!({
            "type":"tool_use", "id":"synthetic_call", "name":"synthetic_tool", "input":{},
        })
    );
    let delta: Value = serde_json::from_str(&events[1].data).unwrap();
    assert_eq!(delta["delta"]["type"], "input_json_delta");
    assert_eq!(
        serde_json::from_str::<Value>(delta["delta"]["partial_json"].as_str().unwrap()).unwrap(),
        arguments
    );
    assert_eq!(upstream.arrivals(), 1);
}

#[tokio::test(start_paused = true)]
async fn zero_ping_interval_keeps_a_silent_stream_pending_until_the_terminal() {
    use futures_util::{StreamExt, poll};
    use tokio::time::advance;

    let (upstream, sender) = controllable_sse_upstream(synthetic_start()).await;
    let provider = upstream.provider(true).with_timings(Timings {
        ping_interval: Duration::ZERO,
        ..Timings::default()
    });
    let response =
        drive_without_advancing_clock(provider.handle_messages(request(true), context())).await;
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body().into_data_stream();
    for event in [
        "message_start",
        "content_block_start",
        "content_block_delta",
    ] {
        let chunk = drive_without_advancing_clock(body.next())
            .await
            .unwrap()
            .unwrap();
        assert!(chunk.starts_with(format!("event: {event}\n").as_bytes()));
    }

    for seconds in [0, 2, 2, 2] {
        if seconds != 0 {
            advance(Duration::from_secs(seconds)).await;
        }
        let next = poll!(body.next());
        assert!(
            next.is_pending(),
            "unexpected output from a silent upstream: {next:?}"
        );
    }
    for event in [
        json!({"event_type":"step.stop","index":0}),
        json!({"event_type":"interaction.completed","interaction":synthetic_interaction()}),
    ] {
        sender.send(synthetic_sse_event(event)).unwrap();
    }
    let bytes = drive_without_advancing_clock(to_bytes(Body::from_stream(body), 4096))
        .await
        .unwrap();
    let output = std::str::from_utf8(&bytes).unwrap();
    assert!(output.contains("event: message_stop\n"), "{output}");
    assert!(!output.contains("event: ping\n"), "{output}");
    assert!(!output.contains("event: error\n"), "{output}");
    assert_eq!(upstream.arrivals(), 1);
}

#[tokio::test(start_paused = true)]
async fn a_silent_upstream_gets_a_full_idle_budget_after_the_reader_resumes() {
    let output = resume_after_downstream_pause(false).await;
    assert!(output.contains("event: error\n"), "{output}");
    assert!(
        output.contains("disconnected before completing"),
        "{output}"
    );
    assert!(!output.contains("event: message_stop\n"), "{output}");
}

#[tokio::test(start_paused = true)]
async fn a_terminal_arriving_within_the_resumed_readers_idle_budget_completes() {
    let output = resume_after_downstream_pause(true).await;
    assert!(output.contains("event: message_stop\n"), "{output}");
    assert!(!output.contains("event: error\n"), "{output}");
}

async fn resume_after_downstream_pause(send_terminal: bool) -> String {
    use futures_util::{StreamExt, poll};
    use tokio::time::advance;

    let limit = Duration::from_secs(5);
    let tick = Duration::from_millis(1);
    let (upstream, sender) = controllable_sse_upstream(synthetic_start()).await;
    let provider = upstream.provider(true).with_timings(Timings {
        idle_timeout: limit,
        ping_interval: limit * 10,
        ..Timings::default()
    });
    let response =
        drive_without_advancing_clock(provider.handle_messages(request(true), context())).await;
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body().into_data_stream();
    for event in [
        "message_start",
        "content_block_start",
        "content_block_delta",
    ] {
        let chunk = drive_without_advancing_clock(body.next())
            .await
            .unwrap()
            .unwrap();
        assert!(chunk.starts_with(format!("event: {event}\n").as_bytes()));
    }

    advance(limit * 2).await;
    assert!(
        poll!(body.next()).is_pending(),
        "the downstream pause consumed the idle budget"
    );
    advance(limit - tick).await;
    assert!(
        poll!(body.next()).is_pending(),
        "the resumed reader did not get the full idle budget"
    );
    if send_terminal {
        sender
            .send(synthetic_sse_event(
                json!({"event_type":"step.stop","index":0}),
            ))
            .unwrap();
        sender
            .send(synthetic_sse_event(
                json!({"event_type":"interaction.completed","interaction":synthetic_interaction()}),
            ))
            .unwrap();
    } else {
        advance(tick * 2).await;
    }

    let bytes = drive_without_advancing_clock(to_bytes(Body::from_stream(body), 4096))
        .await
        .unwrap();
    assert_eq!(upstream.arrivals(), 1);
    String::from_utf8(bytes.to_vec()).unwrap()
}

#[tokio::test]
async fn exact_sse_frame_limit_distinguishes_valid_data_malformed_utf8_and_overflow() {
    let cap = 64 * 1024 + 1;
    for (over_by, invalid_utf8, expected_error) in [
        (0, false, None),
        (0, true, Some("Malformed Gemini API event stream")),
        (1, true, Some("response buffer limit")),
    ] {
        let upstream = Upstream::spawn(move |_, _| async move {
            let start = synthetic_start();
            let mut body = start.trim_end_matches('\n').as_bytes().to_vec();
            body.resize(cap + over_by - 1, b' ');
            if invalid_utf8 {
                *body.last_mut().unwrap() = 0xff;
            }
            body.extend_from_slice(b"\n\n");
            body.extend_from_slice(
                synthetic_sse_event(json!({"event_type":"step.stop","index":0})).as_bytes(),
            );
            body.extend_from_slice(
                synthetic_sse_event(json!({"event_type":"interaction.completed","interaction":{
                    "status":"completed","steps":[synthetic_step()],
                }}))
                .as_bytes(),
            );
            sse(body)
        })
        .await;
        let file = json!({"apiKey":SYNTHETIC_KEY,"baseUrl":upstream.url,"maxThoughtBytes":1});
        let provider = GoogleAiProvider::from_settings(&HashMap::new(), Some(&file));
        let response = provider.handle_messages(request(false), context()).await;
        if let Some(expected) = expected_error {
            assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
            let body = response_json(response).await;
            assert!(
                body["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains(expected),
                "{body}"
            );
        } else {
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                response_json(response).await["content"][0]["text"],
                "synthetic reply"
            );
        }
        assert_eq!(upstream.arrivals(), 1);
    }
}

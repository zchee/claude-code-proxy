use std::{
    collections::HashMap,
    net::{IpAddr, Ipv4Addr, Ipv6Addr},
    sync::Arc,
    time::Duration,
};

use axum::{
    body::{Body, to_bytes},
    http::{Method, Request, StatusCode, header},
    response::Response,
};
use claude_code_proxy::{
    Provider, RequestContext,
    anthropic::MessagesRequest,
    providers::{
        google_ai::{GoogleAiProvider, client::Timings, translate::envelope::encode_envelope},
        grok::translate::stream::SseDecoder,
        vertex::MAX_BUFFERED_RESPONSE_BYTES,
    },
    registry::Registry,
    server,
};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    sync::oneshot,
    time::timeout,
};
use tower::ServiceExt;

#[path = "support/google_ai_upstream.rs"]
mod upstream;
use upstream::{Action, Reply, Upstream, frame};

#[path = "support/google_ai_binary.rs"]
mod binary;

const IPV4: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);
const IPV6: IpAddr = IpAddr::V6(Ipv6Addr::LOCALHOST);
const MODEL: &str = "google-ai/gemini-4-neon";
const UPSTREAM_MODEL: &str = "gemini-4-neon";
const KEY: &str = "Synthetic-gemini-key-0123456789abcdef";
const KEY_SETTING: &str = "CCP_GOOGLE_AI_API_KEY";
const ENVELOPE_PREFIX: &str = "ccp:google-ai:v2:";
const TEXT_SSE: &str = include_str!("fixtures/google_ai/synthetic_text.sse");
const THOUGHT_SSE: &str = include_str!("fixtures/google_ai/synthetic_thought_and_call.sse");
const THOUGHT_JSON: &str = include_str!("fixtures/google_ai/synthetic_thought_and_call.json");
const TEST_TIMEOUT: Duration = Duration::from_secs(10);
const MIB: usize = 1024 * 1024;

fn fixture_sse(fixture: &'static str) -> Reply {
    Reply::sse(
        fixture
            .split_inclusive("\n\n")
            .chain(["\n"])
            .map(|chunk| Action::Send(chunk.into())),
    )
}

fn text_step() -> Action {
    frame(json!({"event_type":"step.start","index":0,"step":{
        "type":"model_output","content":[{"type":"text","text":"Synthetic answer"}]
    }}))
}

fn finish_text() -> [Action; 2] {
    [
        frame(json!({"event_type":"step.stop","index":0})),
        frame(
            json!({"event_type":"interaction.completed","interaction":{"status":"completed","steps":[]}}),
        ),
    ]
}

fn key_env() -> HashMap<String, String> {
    HashMap::from([(KEY_SETTING.into(), KEY.into())])
}

fn settings(upstream: &Upstream) -> Value {
    json!({"baseUrl":upstream.url(),"apiVersion":"v1"})
}

fn timings() -> Timings {
    Timings {
        start_timeout: Some(Duration::from_secs(5)),
        idle_timeout: Duration::from_secs(3),
        ping_interval: Duration::from_secs(1),
        max_retries: 3,
        retry_wait: Some(Duration::from_millis(5)),
    }
}

fn provider(upstream: &Upstream) -> GoogleAiProvider {
    GoogleAiProvider::from_settings(&key_env(), Some(&settings(upstream))).with_timings(timings())
}

fn request(stream: bool) -> Value {
    json!({"model":MODEL,"stream":stream,"max_tokens":64,"messages":[{"role":"user","content":"Synthetic prompt"}]})
}

fn request_with_lookup(stream: bool) -> Value {
    let mut body = request(stream);
    body["tools"] = json!([{"name":"lookup", "input_schema":{"type":"object"}}]);
    body
}

async fn send(provider: &GoogleAiProvider, body: Value) -> Response {
    let body: MessagesRequest = serde_json::from_value(body).expect("synthetic Messages request");
    let context = RequestContext {
        req_id: "synthetic-google-ai-request".into(),
        session_id: None,
        session_seq: None,
        provider: "google-ai".into(),
        traffic: None,
        monitor: None,
    };
    timeout(TEST_TIMEOUT, provider.handle_messages(body, context))
        .await
        .expect("downstream response headers")
}

async fn response_json(response: Response, expected: StatusCode) -> Value {
    let status = response.status();
    let body = timeout(TEST_TIMEOUT, to_bytes(response.into_body(), MIB))
        .await
        .expect("downstream body")
        .expect("read downstream body");
    assert_eq!(status, expected, "{}", String::from_utf8_lossy(&body));
    serde_json::from_slice(&body).expect("downstream JSON")
}

async fn expect_error(response: Response, status: StatusCode, kind: &str, hint: &str) -> Value {
    let body = response_json(response, status).await;
    assert_eq!(body["type"], "error", "{body}");
    assert_eq!(body["error"]["type"], kind, "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .to_ascii_lowercase()
            .contains(&hint.to_ascii_lowercase()),
        "missing {hint:?} in {body}"
    );
    body
}

async fn read_sse(mut body: Body) -> Vec<Value> {
    let mut decoder = SseDecoder::with_max_frame_bytes(10 * MIB);
    let mut output = Vec::new();
    while let Some(part) = timeout(TEST_TIMEOUT, body.frame())
        .await
        .expect("next downstream SSE bytes")
    {
        let part = part.unwrap();
        if let Some(bytes) = part.data_ref() {
            for frame in decoder.push(bytes).expect("framed downstream SSE") {
                let value: Value = serde_json::from_str(&frame.data).expect("downstream SSE JSON");
                assert_eq!(frame.event.as_deref(), value["type"].as_str(), "{value}");
                output.push(value);
            }
        }
    }
    decoder.finish().expect("clean downstream SSE termination");
    output
}

async fn response_sse(response: Response) -> Vec<Value> {
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers()[header::CONTENT_TYPE],
        "text/event-stream"
    );
    read_sse(response.into_body()).await
}

fn assert_text_events(events: &[Value], model: &str) {
    assert_eq!(
        events.first().unwrap()["type"],
        "message_start",
        "{events:?}"
    );
    assert_eq!(events[0]["message"]["model"], model, "{events:?}");
    assert!(
        events
            .iter()
            .any(|event| event["delta"]["text"] == "Synthetic answer"),
        "{events:?}"
    );
    let types: Vec<_> = events
        .iter()
        .filter(|event| event["type"] != "ping")
        .map(|event| event["type"].as_str().unwrap())
        .collect();
    assert_eq!(
        types,
        [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop"
        ],
        "{events:?}"
    );
    assert_eq!(
        events[events.len() - 2]["delta"]["stop_reason"],
        "end_turn",
        "{events:?}"
    );
}

#[tokio::test]
async fn key_is_sent_only_in_the_header_and_requested_model_names_are_preserved() {
    let upstream = Upstream::start(IPV4, (0..3).map(|_| fixture_sse(TEXT_SSE))).await;
    let provider = provider(&upstream);
    for model in [MODEL, "google-ai/gemini-4-neon[1m]"] {
        let mut body = request(true);
        body["model"] = json!(model);
        assert_text_events(&response_sse(send(&provider, body).await).await, model);
    }
    let body = response_json(send(&provider, request(false)).await, StatusCode::OK).await;
    assert_eq!(body["model"], MODEL);
    assert_eq!(
        body["content"],
        json!([{"type":"text","text":"Synthetic answer"}])
    );
    assert_eq!(body["stop_reason"], "end_turn");

    let arrivals = upstream.arrivals();
    assert_eq!(arrivals.len(), 3);
    for arrival in arrivals {
        assert_eq!(arrival.method, Method::POST);
        assert_eq!(arrival.uri.path(), "/synthetic-prefix/v1/interactions");
        assert_eq!(arrival.uri.query(), None);
        assert!(!arrival.uri.to_string().contains(&KEY[..12]));
        let key_headers: Vec<_> = arrival.headers.get_all("x-goog-api-key").iter().collect();
        assert_eq!(
            key_headers,
            [&KEY.parse::<axum::http::HeaderValue>().unwrap()]
        );
        for (name, value) in &arrival.headers {
            if name != "x-goog-api-key" {
                assert!(
                    !String::from_utf8_lossy(value.as_bytes()).contains(&KEY[..12]),
                    "unexpected key in {name}"
                );
            }
        }
        assert!(!String::from_utf8_lossy(&arrival.body).contains(&KEY[..12]));
        let sent: Value = serde_json::from_slice(&arrival.body).unwrap();
        assert_eq!(sent["model"], UPSTREAM_MODEL);
        assert_eq!(
            sent["stream"], true,
            "upstream streaming is separate from the downstream preference"
        );
        assert_eq!(sent["store"], false);
    }
}

#[tokio::test]
async fn mid_conversation_system_message_reaches_the_upstream_as_user_input() {
    let upstream = Upstream::start(IPV4, [fixture_sse(TEXT_SSE)]).await;
    let provider = provider(&upstream);
    let mut body = request(true);
    body["messages"].as_array_mut().unwrap().push(
        json!({"role":"system","content":"Synthetic reminder","clear_at":"next_user_message"}),
    );
    assert_text_events(&response_sse(send(&provider, body).await).await, MODEL);

    let arrivals = upstream.arrivals();
    assert_eq!(arrivals.len(), 1);
    let sent: Value = serde_json::from_slice(&arrivals[0].body).unwrap();
    assert_eq!(
        sent["input"],
        json!([
            {"type":"user_input","content":[{"type":"text","text":"Synthetic prompt"}]},
            {"type":"user_input","content":[{"type":"text","text":"Synthetic reminder"}]}
        ])
    );
    assert!(sent.get("system_instruction").is_none());
}

#[tokio::test]
async fn accepts_ipv4_and_ipv6_loopback_base_urls() {
    for ip in [IPV4, IPV6] {
        let upstream = Upstream::start(ip, [fixture_sse(TEXT_SSE)]).await;
        assert_text_events(
            &response_sse(send(&provider(&upstream), request(true)).await).await,
            MODEL,
        );
        assert_eq!(upstream.arrivals().len(), 1, "{ip}");
    }
}

#[tokio::test]
async fn rejects_each_legacy_setting_before_sending_any_request() {
    let upstream = Upstream::start(IPV4, []).await;
    for (field, old, new) in [
        (
            "clientId",
            "CCP_GOOGLE_AI_CLIENT_ID",
            "CCP_ANTIGRAVITY_CLIENT_ID",
        ),
        (
            "clientSecret",
            "CCP_GOOGLE_AI_CLIENT_SECRET",
            "CCP_ANTIGRAVITY_CLIENT_SECRET",
        ),
        (
            "userAgent",
            "CCP_GOOGLE_AI_USER_AGENT",
            "CCP_ANTIGRAVITY_USER_AGENT",
        ),
    ] {
        let mut config = settings(&upstream);
        config[field] = Value::Null;
        let provider =
            GoogleAiProvider::from_settings(&key_env(), Some(&config)).with_timings(timings());
        let body = expect_error(
            send(&provider, request(false)).await,
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            &format!("googleAi.{field}"),
        )
        .await;
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains(&format!("antigravity.{field}")),
            "{body}"
        );
        assert!(upstream.arrivals().is_empty(), "old file setting {field}");

        let mut env = key_env();
        env.insert(old.into(), String::new());
        let provider = GoogleAiProvider::from_settings(&env, Some(&settings(&upstream)))
            .with_timings(timings());
        let body = expect_error(
            send(&provider, request(false)).await,
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            old,
        )
        .await;
        assert!(
            body["error"]["message"].as_str().unwrap().contains(new),
            "{body}"
        );
        assert!(
            upstream.arrivals().is_empty(),
            "old environment setting {old}"
        );
    }
}

#[tokio::test]
async fn rejects_each_unsafe_base_url_before_sending_any_request() {
    let upstream = Upstream::start(IPV4, []).await;
    let base = upstream.url();
    let local = [
        base.replacen("http://", "http://synthetic:password@", 1),
        format!("{base}?synthetic=1"),
        format!("{base}#synthetic"),
    ];
    for url in local {
        let provider = GoogleAiProvider::from_settings(&key_env(), Some(&json!({"baseUrl":url})))
            .with_timings(timings());
        expect_error(
            send(&provider, request(false)).await,
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "baseUrl",
        )
        .await;
        assert!(upstream.arrivals().is_empty(), "unsafe loopback URL {url}");
    }

    // Omit the key for remote targets: if validation regresses, the request
    // fails as 401 instead of 400 without touching the network.
    for (url, hint) in [
        ("http://example.invalid", "baseUrl"),
        (
            "https://cloudcode-pa.googleapis.com",
            "renamed antigravity provider",
        ),
        (
            "https://daily-cloudcode-pa.googleapis.com",
            "renamed antigravity provider",
        ),
    ] {
        let provider =
            GoogleAiProvider::from_settings(&HashMap::new(), Some(&json!({"baseUrl":url})))
                .with_timings(timings());
        expect_error(
            send(&provider, request(false)).await,
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            hint,
        )
        .await;
        assert!(upstream.arrivals().is_empty(), "unsafe remote URL {url}");
    }
}

#[tokio::test]
async fn rejects_invalid_non_url_settings_before_sending_any_request() {
    let upstream = Upstream::start(IPV4, [fixture_sse(TEXT_SSE)]).await;
    let mut env = key_env();
    env.insert("CCP_GOOGLE_AI_BASE_URL".into(), upstream.url());
    let cases = [
        ("CCP_GOOGLE_AI_API_VERSION", "v2", "apiVersion", json!("v2")),
        (
            "CCP_GOOGLE_AI_START_TIMEOUT_SECS",
            "29",
            "startTimeoutSecs",
            json!(29),
        ),
        (
            "CCP_GOOGLE_AI_START_TIMEOUT_SECS",
            "901",
            "startTimeoutSecs",
            json!(901),
        ),
        (
            "CCP_GOOGLE_AI_UNKNOWN_POLICY",
            "ignore",
            "unknownPolicy",
            json!("ignore"),
        ),
        (
            "CCP_GOOGLE_AI_MAX_THOUGHT_BYTES",
            "0",
            "maxThoughtBytes",
            json!(0),
        ),
        (
            "CCP_GOOGLE_AI_MAX_THOUGHT_BYTES",
            "8388609",
            "maxThoughtBytes",
            json!(8 * MIB + 1),
        ),
        (
            "CCP_GOOGLE_AI_UPSTREAM_STREAMING",
            "maybe",
            "upstreamStreaming",
            json!("true"),
        ),
        (
            "CCP_GOOGLE_AI_DROP_SCHEMA_KEYWORDS",
            "format,,pattern",
            "dropSchemaKeywords",
            json!(["format", "", "pattern"]),
        ),
    ];
    for (name, value, field, file_value) in cases {
        let mut overrides = env.clone();
        overrides.insert(name.into(), value.into());
        let file = json!({(field): file_value});
        for (env, file, setting) in [
            (&overrides, None, name.to_owned()),
            (&env, Some(&file), format!("googleAi.{field}")),
        ] {
            let provider = GoogleAiProvider::from_settings(env, file).with_timings(timings());
            expect_error(
                send(&provider, request(false)).await,
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &setting,
            )
            .await;
            assert!(upstream.arrivals().is_empty(), "invalid {setting}");
        }
    }

    let provider = GoogleAiProvider::from_settings(&env, Some(&json!(["not an object"])))
        .with_timings(timings());
    expect_error(
        send(&provider, request(false)).await,
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        "googleAi: must be a JSON object",
    )
    .await;
    assert!(upstream.arrivals().is_empty(), "non-object googleAi");
}

#[tokio::test]
async fn missing_key_is_rejected_before_sending_any_request() {
    let upstream = Upstream::start(IPV4, []).await;
    let provider = GoogleAiProvider::from_settings(&HashMap::new(), Some(&settings(&upstream)))
        .with_timings(timings());
    expect_error(
        send(&provider, request(false)).await,
        StatusCode::UNAUTHORIZED,
        "authentication_error",
        "Gemini API key is not configured",
    )
    .await;
    assert!(upstream.arrivals().is_empty());
}

#[tokio::test]
async fn translator_errors_are_bad_requests_without_an_upstream_arrival() {
    let upstream = Upstream::start(IPV4, []).await;
    let provider = provider(&upstream);
    let non_thought = encode_envelope(
        UPSTREAM_MODEL,
        &json!({"type":"model_output","content":[]}),
        MIB,
    )
    .unwrap();
    for (name, extra, hint) in [
        (
            "output format",
            json!({"output_config":{"format":{"type":"text"}}}),
            "output_config.format",
        ),
        (
            "URL document",
            json!({"messages":[{"role":"user","content":[{"type":"document","source":{"type":"url","url":"https://example.invalid/synthetic.pdf"}}]}]}),
            "document source",
        ),
        (
            "URL image",
            json!({"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"https://example.invalid/synthetic.png"}}]}]}),
            "image block source",
        ),
        (
            "tool name",
            json!({"tools":[{"name":"invalid/tool","input_schema":{"type":"object"}}]}),
            "invalid/tool",
        ),
        (
            "non-thought envelope",
            json!({"messages":[{"role":"assistant","content":[{"type":"thinking","thinking":"synthetic","signature":non_thought},{"type":"tool_use","id":"synthetic-call","name":"lookup","input":{}}]}]}),
            "invalid_step",
        ),
    ] {
        let mut body = request(true);
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        expect_error(
            send(&provider, body).await,
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            hint,
        )
        .await;
        assert!(upstream.arrivals().is_empty(), "{name}");
    }
}

#[tokio::test]
async fn upstream_receives_malformed_base64_and_its_error_is_returned_as_bad_request() {
    for (block, media_type) in [("image", "image/png"), ("document", "application/pdf")] {
        let upstream = Upstream::start(
            IPV4,
            [upstream_error(
                StatusCode::BAD_REQUEST,
                "invalid_request",
                "Synthetic invalid media encoding",
            )],
        )
        .await;
        let mut body = request(false);
        body["messages"][0]["content"] = json!([{"type":block,"source":{"type":"base64","media_type":media_type,"data":"synthetic-not-base64!"}}]);
        expect_error(
            send(&provider(&upstream), body).await,
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "Synthetic invalid media encoding",
        )
        .await;
        let arrivals = upstream.arrivals();
        assert_eq!(arrivals.len(), 1, "{block}");
        assert!(
            String::from_utf8_lossy(&arrivals[0].body).contains("synthetic-not-base64!"),
            "{block}"
        );
    }
}

fn upstream_error(status: StatusCode, code: &str, message: &str) -> Reply {
    Reply::json(
        status,
        json!({"error":{"code":code,"message":message}}).to_string(),
    )
}

fn stream_error(code: &str, message: &str) -> Action {
    frame(json!({"event_type":"error","error":{"code":code,"message":message}}))
}

#[tokio::test]
async fn retries_http_failure_cut_connection_and_stream_error_before_the_first_step() {
    for (name, failure) in [
        (
            "HTTP 503",
            upstream_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "service_unavailable",
                "Synthetic temporary outage",
            ),
        ),
        (
            "cut connection",
            Reply::sse([
                Action::Send(": synthetic comment\n\n".into()),
                Action::Pause(Duration::from_millis(10)),
                Action::Cut,
            ]),
        ),
        (
            "retryable stream error",
            Reply::sse([stream_error(
                "service_unavailable",
                "Synthetic temporary outage",
            )]),
        ),
    ] {
        let upstream = Upstream::start(IPV4, [failure, fixture_sse(TEXT_SSE)]).await;
        assert_text_events(
            &response_sse(send(&provider(&upstream), request(true)).await).await,
            MODEL,
        );
        let arrivals = upstream.arrivals();
        assert_eq!(arrivals.len(), 2, "{name}");
        assert_eq!(arrivals[0].body, arrivals[1].body, "{name}");
    }
}

#[tokio::test]
async fn retry_after_wait_floor_is_respected_for_a_retryable_status() {
    let upstream = Upstream::start(
        IPV4,
        [
            upstream_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "service_unavailable",
                "Synthetic temporary outage",
            )
            .retry_after("1"),
            fixture_sse(TEXT_SSE),
        ],
    )
    .await;
    assert_text_events(
        &response_sse(send(&provider(&upstream), request(true)).await).await,
        MODEL,
    );
    let arrivals = upstream.arrivals();
    assert_eq!(arrivals.len(), 2);
    assert!(arrivals[1].at.duration_since(arrivals[0].at) >= Duration::from_secs(1));
}

#[tokio::test]
async fn failure_after_the_first_step_ends_the_stream_without_retry() {
    let upstream = Upstream::start(
        IPV4,
        [
            Reply::sse([
                text_step(),
                stream_error("service_unavailable", "Synthetic outage after start"),
            ]),
            fixture_sse(TEXT_SSE),
        ],
    )
    .await;
    let events = response_sse(send(&provider(&upstream), request(true)).await).await;
    assert_eq!(
        events.first().unwrap()["type"],
        "message_start",
        "{events:?}"
    );
    let last = events.last().unwrap();
    assert_eq!(last["type"], "error", "{events:?}");
    assert_eq!(last["error"]["type"], "api_error", "{events:?}");
    assert!(!events.iter().any(|event| event["type"] == "message_stop"));
    assert_eq!(upstream.arrivals().len(), 1);
}

#[tokio::test]
async fn retry_attempts_stop_at_the_injected_budget() {
    let upstream = Upstream::start(
        IPV4,
        (0..4)
            .map(|_| {
                upstream_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "service_unavailable",
                    "Synthetic temporary outage",
                )
            })
            .chain([fixture_sse(TEXT_SSE)]),
    )
    .await;
    let provider = provider(&upstream).with_timings(Timings {
        max_retries: 2,
        ..timings()
    });
    expect_error(
        send(&provider, request(true)).await,
        StatusCode::BAD_GATEWAY,
        "api_error",
        "Synthetic temporary outage",
    )
    .await;
    assert_eq!(upstream.arrivals().len(), 3);
}

#[tokio::test]
async fn the_start_deadline_returns_504_without_waiting_past_it_to_retry() {
    let upstream = Upstream::start(
        IPV4,
        [Reply::sse([
            Action::Send(": waiting for first step\n\n".into()),
            Action::Hold,
        ])],
    )
    .await;
    let provider = provider(&upstream).with_timings(Timings {
        start_timeout: Some(Duration::from_secs(1)),
        ..timings()
    });
    expect_error(
        send(&provider, request(true)).await,
        StatusCode::GATEWAY_TIMEOUT,
        "api_error",
        "",
    )
    .await;
    assert_eq!(upstream.arrivals().len(), 1);
}

#[tokio::test]
async fn a_retry_wait_that_cannot_fit_the_start_deadline_returns_the_last_failure() {
    let upstream = Upstream::start(
        IPV4,
        [
            upstream_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "service_unavailable",
                "Synthetic failure with wait floor",
            )
            .retry_after("8"),
            fixture_sse(TEXT_SSE),
        ],
    )
    .await;
    let provider = provider(&upstream).with_timings(Timings {
        start_timeout: Some(Duration::from_secs(2)),
        ..timings()
    });
    let response = timeout(Duration::from_secs(1), send(&provider, request(true)))
        .await
        .expect("retry cannot fit; return the error without sleeping");
    expect_error(
        response,
        StatusCode::BAD_GATEWAY,
        "api_error",
        "Synthetic failure with wait floor",
    )
    .await;
    assert_eq!(upstream.arrivals().len(), 1);
}

#[tokio::test]
async fn upstream_http_statuses_follow_the_error_table_without_retrying_client_errors() {
    let cases = [
        (
            StatusCode::BAD_REQUEST,
            "invalid_request",
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "Synthetic upstream detail",
        ),
        (
            StatusCode::UNAUTHORIZED,
            "authentication",
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            KEY_SETTING,
        ),
        (
            StatusCode::PAYMENT_REQUIRED,
            "payment_required",
            StatusCode::FORBIDDEN,
            "permission_error",
            "prepaid credits",
        ),
        (
            StatusCode::FORBIDDEN,
            "permission_denied",
            StatusCode::FORBIDDEN,
            "permission_error",
            "Synthetic upstream detail",
        ),
        (
            StatusCode::NOT_FOUND,
            "model_not_found",
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "check the model name",
        ),
        (
            StatusCode::NOT_FOUND,
            "not_found",
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "Synthetic upstream detail",
        ),
        (
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request",
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "Synthetic upstream detail",
        ),
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "api_error",
            StatusCode::BAD_GATEWAY,
            "api_error",
            "Synthetic upstream detail",
        ),
    ];
    for (status, code, expected, kind, hint) in cases {
        let attempts = if status.is_server_error() { 4 } else { 1 };
        let upstream = Upstream::start(
            IPV4,
            (0..attempts)
                .map(|_| upstream_error(status, code, "Synthetic upstream detail"))
                .chain([fixture_sse(TEXT_SSE)]),
        )
        .await;
        expect_error(
            send(&provider(&upstream), request(true)).await,
            expected,
            kind,
            hint,
        )
        .await;
        assert_eq!(
            upstream.arrivals().len(),
            attempts,
            "upstream status {status}"
        );
    }
}

#[tokio::test]
async fn rate_limit_waits_are_integer_seconds_and_spend_cap_explanation_is_conditional() {
    let http_date = (jiff::Timestamp::now() + jiff::SignedDuration::from_secs(40))
        .to_zoned(jiff::tz::TimeZone::UTC)
        .strftime("%a, %d %b %Y %H:%M:%S GMT")
        .to_string();
    for (name, code, wait, details, expected) in [
        (
            "integer",
            "rate_limit_exceeded",
            Some("23"),
            json!([]),
            Some(23..=23),
        ),
        (
            "HTTP date",
            "quota_exceeded",
            Some(http_date.as_str()),
            json!([]),
            Some(35..=40),
        ),
        (
            "RetryInfo",
            "too_many_requests",
            None,
            json!([{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"3.5s"}]),
            Some(4..=4),
        ),
        ("no wait", "RESOURCE_EXHAUSTED", None, json!([]), None),
    ] {
        let reply = Reply::json(
            StatusCode::TOO_MANY_REQUESTS,
            json!({"error":{"code":code,"message":"Synthetic limit detail","details":details}})
                .to_string(),
        );
        let reply = if let Some(value) = wait {
            reply.retry_after(value)
        } else {
            reply
        };
        let upstream = Upstream::start(IPV4, [reply, fixture_sse(TEXT_SSE)]).await;
        let response = send(&provider(&upstream), request(true)).await;
        let wait = response.headers().get(header::RETRY_AFTER).map(|value| {
            value
                .to_str()
                .unwrap()
                .parse::<u64>()
                .expect("retry-after is whole seconds")
        });
        match expected {
            Some(range) => assert!(
                wait.is_some_and(|seconds| range.contains(&seconds)),
                "{name}: expected {range:?}, got {wait:?}"
            ),
            None => assert_eq!(wait, None, "{name}"),
        }
        let body = expect_error(
            response,
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
            "Synthetic limit detail",
        )
        .await;
        let message = body["error"]["message"].as_str().unwrap();
        assert!(
            message.contains("If this is the Gemini API spend cap"),
            "{name}: {message}"
        );
        assert_eq!(message.matches("spend cap").count(), 1, "{name}: {message}");
        assert_eq!(upstream.arrivals().len(), 1, "{name}");
    }
}

#[tokio::test]
async fn valid_json_sse_frame_over_the_cap_fails_as_overflow() {
    let cap = 128;
    let mut event = json!({"event_type":"step.start","index":0,"step":{
        "type":"model_output","content":[{"type":"text","text":""}]
    }});
    // The frame includes the data field prefix and its newline, but not the blank delimiter.
    let overhead = "data: \n".len() + event.to_string().len();
    let available = cap + 64 * 1024 - overhead;
    let text = "x".repeat(available);
    event["step"]["content"][0]["text"] = json!(text);
    let at_cap = Reply::sse([frame(event.clone())].into_iter().chain(finish_text()));
    event["step"]["content"][0]["text"] = json!(format!("{text}x"));
    let over_cap = Reply::sse([frame(event)].into_iter().chain(finish_text()));
    let upstream = Upstream::start(IPV4, [at_cap, over_cap]).await;
    let mut config = settings(&upstream);
    config["maxThoughtBytes"] = json!(cap);
    let provider =
        GoogleAiProvider::from_settings(&key_env(), Some(&config)).with_timings(timings());
    let events = response_sse(send(&provider, request(true)).await).await;
    assert_eq!(events.last().unwrap()["type"], "message_stop");
    assert!(events.iter().any(|event| event["delta"]["text"] == text));
    expect_error(
        send(&provider, request(true)).await,
        StatusCode::BAD_GATEWAY,
        "api_error",
        "limit",
    )
    .await;
    assert_eq!(upstream.arrivals().len(), 2);
}

#[tokio::test]
async fn oversized_sse_fails_before_json_parse_or_end_of_frame() {
    let cap = 128;
    let padding = "x".repeat(cap + 64 * 1024);
    let invalid_json = Reply::sse([Action::Send(format!("data: {padding}\n\n").into())]);
    let unterminated = Reply::sse([
        Action::Send(format!("data: {}\n", json!({"padding":padding})).into()),
        Action::Hold,
    ]);
    let upstream = Upstream::start(IPV4, [invalid_json, unterminated]).await;
    let mut config = settings(&upstream);
    config["maxThoughtBytes"] = json!(cap);
    let provider =
        GoogleAiProvider::from_settings(&key_env(), Some(&config)).with_timings(timings());

    for scenario in ["invalid JSON", "unterminated frame on an open connection"] {
        let response = async {
            expect_error(
                send(&provider, request(true)).await,
                StatusCode::BAD_GATEWAY,
                "api_error",
                "Gemini response exceeded the response buffer limit",
            )
            .await
        };
        timeout(Duration::from_secs(3), response)
            .await
            .unwrap_or_else(|_| {
                panic!(
                    "{scenario}: exceeded the frame cap without failing before the start deadline"
                )
            });
    }
    assert_eq!(upstream.arrivals().len(), 2);
}

#[tokio::test]
async fn recovery_body_over_the_buffer_limit_fails_before_eof() {
    let prefix = Action::Send(r#"{"status":"completed","padding":""#.into());
    let chunk = bytes::Bytes::from(vec![b'x'; 64 * 1024]);
    let oversized = std::iter::repeat_with(|| Action::Send(chunk.clone()))
        .take(MAX_BUFFERED_RESPONSE_BYTES / chunk.len() + 1);
    let upstream = Upstream::start(
        IPV4,
        [Reply::new(
            StatusCode::OK,
            "application/json",
            [prefix].into_iter().chain(oversized).chain([Action::Hold]),
        )],
    )
    .await;
    let mut config = settings(&upstream);
    config["upstreamStreaming"] = json!(false);
    let provider =
        GoogleAiProvider::from_settings(&key_env(), Some(&config)).with_timings(timings());
    expect_error(
        send(&provider, request(true)).await,
        StatusCode::BAD_GATEWAY,
        "api_error",
        "limit",
    )
    .await;
    assert_eq!(upstream.arrivals().len(), 1);
}

fn app(provider: GoogleAiProvider) -> axum::Router {
    let provider: Arc<dyn Provider> = Arc::new(provider);
    let registry =
        Registry::from_providers(claude_code_proxy::config::alias_provider(), [provider]);
    server::app_with_features(Arc::new(registry), None, server::AppFeatures::default())
}

#[tokio::test]
async fn no_downstream_status_line_before_first_step_or_complete_recovery_body() {
    for recovery in [false, true] {
        let (entered, gated) = oneshot::channel();
        let (release, released) = oneshot::channel();
        let gate = Action::Gate(entered, released);
        let reply = if recovery {
            let (first, rest) = THOUGHT_JSON.split_at(THOUGHT_JSON.len() / 2);
            Reply::new(
                StatusCode::OK,
                "application/json",
                [Action::Send(first.into()), gate, Action::Send(rest.into())],
            )
        } else {
            Reply::sse(
                [
                    frame(json!({"event_type":"interaction.created","interaction":{"status":"in_progress"}})),
                    gate,
                    text_step(),
                ]
                .into_iter()
                .chain(finish_text()),
            )
        };
        let upstream = Upstream::start(IPV4, [reply]).await;
        let mut config = settings(&upstream);
        config["upstreamStreaming"] = json!(!recovery);
        let provider =
            GoogleAiProvider::from_settings(&key_env(), Some(&config)).with_timings(Timings {
                ping_interval: Duration::from_millis(15),
                ..timings()
            });
        let listener = tokio::net::TcpListener::bind((IPV4, 0)).await.unwrap();
        let address = listener.local_addr().unwrap();
        let task = tokio::spawn(async move { axum::serve(listener, app(provider)).await.unwrap() });
        let mut downstream = tokio::net::TcpStream::connect(address).await.unwrap();
        let body = request_with_lookup(true).to_string();
        downstream
            .write_all(format!("POST /v1/messages HTTP/1.1\r\nHost: {address}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes())
            .await
            .unwrap();
        timeout(TEST_TIMEOUT, gated)
            .await
            .expect("upstream reaches hold gate")
            .unwrap();
        assert!(
            timeout(Duration::from_millis(100), downstream.read_u8())
                .await
                .is_err(),
            "downstream produced bytes while upstream held the response; recovery={recovery}"
        );
        release.send(()).unwrap();
        let mut response = String::new();
        timeout(TEST_TIMEOUT, downstream.read_to_string(&mut response))
            .await
            .unwrap()
            .unwrap();
        assert!(
            response.starts_with("HTTP/1.1 200"),
            "recovery={recovery}: {response}"
        );
        assert!(
            response.contains("event: message_stop"),
            "recovery={recovery}: {response}"
        );
        assert_eq!(upstream.arrivals().len(), 1);
        task.abort();
    }
}

#[tokio::test]
async fn ping_is_written_after_commit_and_upstream_idle_timeout_terminates_the_stream() {
    let upstream = Upstream::start(IPV4, [Reply::sse([text_step(), Action::Hold])]).await;
    let provider = provider(&upstream).with_timings(Timings {
        idle_timeout: Duration::from_millis(400),
        ping_interval: Duration::from_millis(20),
        ..timings()
    });
    let response = send(&provider, request(true)).await;
    let events = timeout(Duration::from_secs(2), response_sse(response))
        .await
        .expect("the injected idle timeout ends the stream even while pings continue");
    assert_eq!(
        events.first().unwrap()["type"],
        "message_start",
        "{events:?}"
    );
    assert!(
        events.iter().any(|event| event["type"] == "ping"),
        "{events:?}"
    );
    assert_eq!(events.last().unwrap()["type"], "error", "{events:?}");
    assert_eq!(
        events.last().unwrap()["error"]["type"],
        "api_error",
        "{events:?}"
    );
    assert_eq!(upstream.arrivals().len(), 1);
}

#[tokio::test]
async fn server_rejects_a_google_ai_request_one_byte_over_64_mib() {
    const LIMIT_PLUS_ONE: usize = 64 * MIB + 1;
    let upstream = Upstream::start(IPV4, []).await;
    let mut body = request(false);
    body["padding"] = json!("");
    let mut body = body.to_string();
    let offset = body
        .find(r#""padding":"""#)
        .expect("synthetic JSON padding field")
        + r#""padding":""#.len();
    let tail = body.split_off(offset);
    body.extend(std::iter::repeat_n(
        'x',
        LIMIT_PLUS_ONE - body.len() - tail.len(),
    ));
    body.push_str(&tail);
    assert_eq!(body.len(), LIMIT_PLUS_ONE);
    let response = app(provider(&upstream))
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    expect_error(
        response,
        StatusCode::PAYLOAD_TOO_LARGE,
        "request_too_large",
        "",
    )
    .await;
    assert!(upstream.arrivals().is_empty());
}

fn streamed_content(events: &[Value]) -> Vec<Value> {
    let mut blocks: Vec<Value> = Vec::new();
    for event in events {
        match event["type"].as_str().unwrap() {
            "content_block_start" => blocks.push(event["content_block"].clone()),
            "content_block_delta" => {
                let block = &mut blocks[event["index"].as_u64().unwrap() as usize];
                let delta = &event["delta"];
                match delta["type"].as_str().unwrap() {
                    "thinking_delta" => {
                        block["thinking"] = json!(format!(
                            "{}{}",
                            block["thinking"].as_str().unwrap(),
                            delta["thinking"].as_str().unwrap()
                        ));
                    }
                    "signature_delta" => block["signature"] = delta["signature"].clone(),
                    "input_json_delta" => {
                        block["input"] =
                            serde_json::from_str(delta["partial_json"].as_str().unwrap()).unwrap()
                    }
                    unexpected => panic!("unexpected delta {unexpected}"),
                }
            }
            "error" => panic!("unexpected stream failure: {event}"),
            _ => {}
        }
    }
    blocks
}

#[tokio::test]
async fn recovery_interaction_json_and_sse_produce_the_same_thought_and_tool_blocks() {
    let upstream = Upstream::start(
        IPV4,
        [
            fixture_sse(THOUGHT_SSE),
            Reply::json(StatusCode::OK, THOUGHT_JSON),
            Reply::json(StatusCode::OK, THOUGHT_JSON),
        ],
    )
    .await;
    let provider = provider(&upstream);
    let sse = response_sse(send(&provider, request_with_lookup(true)).await).await;
    assert_eq!(sse.last().unwrap()["type"], "message_stop");
    let content = streamed_content(&sse);
    assert_eq!(content.len(), 2);
    assert_eq!(content[0]["type"], "thinking");
    assert_eq!(content[0]["thinking"], "Synthetic summary");
    assert!(
        content[0]["signature"]
            .as_str()
            .unwrap()
            .starts_with(ENVELOPE_PREFIX)
    );
    assert_eq!(
        content[1],
        json!({"type":"tool_use","id":"synthetic-call","name":"lookup","input":{"id":3}})
    );

    let mut config = settings(&upstream);
    config["upstreamStreaming"] = json!(false);
    let recovery =
        GoogleAiProvider::from_settings(&key_env(), Some(&config)).with_timings(timings());
    let buffered = response_json(
        send(&recovery, request_with_lookup(false)).await,
        StatusCode::OK,
    )
    .await;
    assert_eq!(buffered["content"], json!(content));
    assert_eq!(buffered["stop_reason"], "tool_use");
    let recovered_sse = response_sse(send(&recovery, request_with_lookup(true)).await).await;
    assert_eq!(recovered_sse.last().unwrap()["type"], "message_stop");
    assert_eq!(streamed_content(&recovered_sse), content);
    let arrivals = upstream.arrivals();
    assert_eq!(arrivals.len(), 3);
    for (arrival, stream) in arrivals.iter().zip([true, false, false]) {
        let sent: Value = serde_json::from_slice(&arrival.body).unwrap();
        assert_eq!(sent["stream"], stream);
    }
}

#[tokio::test]
async fn thought_envelopes_enforce_default_and_maximum_caps() {
    let mut interaction: Value = serde_json::from_str(THOUGHT_JSON).unwrap();
    // The raw thought fits within 1 MiB, but its full encoded envelope does not.
    interaction["steps"][0]["signature"] = json!("x".repeat(800 * 1024));
    let body = interaction.to_string();
    let upstream = Upstream::start(
        IPV4,
        [
            Reply::json(StatusCode::OK, body.clone()),
            Reply::json(StatusCode::OK, body),
        ],
    )
    .await;
    let mut config = settings(&upstream);
    config["upstreamStreaming"] = json!(false);
    let default =
        GoogleAiProvider::from_settings(&key_env(), Some(&config)).with_timings(timings());
    expect_error(
        send(&default, request_with_lookup(false)).await,
        StatusCode::BAD_GATEWAY,
        "api_error",
        "too_large",
    )
    .await;

    config["maxThoughtBytes"] = json!(8 * MIB);
    let maximum =
        GoogleAiProvider::from_settings(&key_env(), Some(&config)).with_timings(timings());
    let events = response_sse(send(&maximum, request_with_lookup(true)).await).await;
    let blocks = streamed_content(&events);
    let signature = blocks[0]["signature"].as_str().unwrap();
    assert!(signature.len() > MIB && signature.len() <= 8 * MIB);
    assert_eq!(events.last().unwrap()["type"], "message_stop");

    config["maxThoughtBytes"] = json!(8 * MIB + 1);
    let invalid =
        GoogleAiProvider::from_settings(&key_env(), Some(&config)).with_timings(timings());
    expect_error(
        send(&invalid, request(false)).await,
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        "maxThoughtBytes",
    )
    .await;
    assert_eq!(upstream.arrivals().len(), 2);
}

use std::{
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex},
    time::Duration,
};

use axum::{Router, body::to_bytes, extract::Request, http::HeaderMap};
use futures_util::stream;
use tokio::{net::TcpListener, task::JoinHandle};
use tower::ServiceExt;

use super::*;
use crate::{
    anthropic::sse::SseEvent,
    config::AliasProvider,
    monitor::{CompletedRequest, MonitorHandle, RequestStatus},
    providers::grok::translate::stream::SseDecoder,
    registry::Registry,
};

const SYNTHETIC_KEY: &str = "Synthetic-Ollama-key-0123456789-abcdefghij";

/// Upstream text of an `error` event in these scripts. It differs from
/// [`STREAM_FAILURE`], so a test can tell which of the two reached a place.
const UPSTREAM_ERROR_TEXT: &str = "Upstream is overloaded right now";

// One stream as Ollama Cloud sends it when measured: LF line endings, no
// `ping`, a thinking block without a signature, a tool call whose id is
// `call_<8 alnum>` with its whole input in one delta, `message_start` usage
// without cache counts and a `message_delta` usage with a larger input count.
const MESSAGE_START: &str = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_f5dc0c5c81aff46c1feed1da\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"glm-5.3-flash\",\"content\":[],\"usage\":{\"input_tokens\":66,\"output_tokens\":0}}}\n\n";
const THINKING: &str = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\nevent: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"The user wants the weather.\"}}\n\nevent: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n";
const TEXT: &str = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\nevent: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"Checking Tokyo.\"}}\n\nevent: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1}\n\n";
const TOOL_USE: &str = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"id\":\"call_qa9usgwi\",\"name\":\"get_weather\",\"input\":{}}}\n\nevent: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"city\\\":\\\"Tokyo\\\"}\"}}\n\nevent: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":2}\n\n";
const MESSAGE_DELTA: &str = "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"input_tokens\":187,\"cache_read_input_tokens\":0,\"output_tokens\":38}}\n\n";
const MESSAGE_STOP: &str = "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";

/// A complete upstream `error` frame.
fn upstream_error_frame() -> String {
    format!(
        "event: error\ndata: {{\"type\":\"error\",\"error\":{{\"type\":\"overloaded_error\",\"message\":\"{UPSTREAM_ERROR_TEXT}\"}}}}\n\n"
    )
}

/// Everything before `message_stop`.
fn before_stop() -> String {
    [MESSAGE_START, THINKING, TEXT, TOOL_USE, MESSAGE_DELTA].concat()
}

fn script() -> String {
    format!("{}{MESSAGE_STOP}", before_stop())
}

/// The measured answer to a request without `stream`.
const MESSAGE: &str = r#"{"id":"msg_e14c299b7435cfdc199d1ef3","type":"message","role":"assistant","model":"glm-5.3-flash","content":[{"type":"thinking","thinking":"The user has asked me to reply with the single word \"ok\"."},{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":19,"cache_read_input_tokens":0,"output_tokens":30}}"#;

/// The fixed `error` event a failed stream ends with.
fn fixed_event() -> Bytes {
    messages::invalid_stream_event(&STREAM_LABELS)
}

fn closed_fixed_event() -> Vec<u8> {
    [b"\n\n".as_slice(), &fixed_event()].concat()
}

// ---------------------------------------------------------------------------
// Settings and providers. Every provider with a key talks to a loopback
// server: the default base URL is the real service.
// ---------------------------------------------------------------------------

fn env(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs
        .iter()
        .map(|(name, value)| ((*name).to_string(), (*value).to_string()))
        .collect()
}

fn keyed_provider(base_url: &str) -> OllamaProvider {
    assert!(base_url.starts_with("http://127.0.0.1:"), "{base_url}");
    OllamaProvider::from_settings(
        &env(&[
            ("CCP_OLLAMA_API_KEY", SYNTHETIC_KEY),
            ("CCP_OLLAMA_BASE_URL", base_url),
        ]),
        None,
    )
    .expect("on")
}

fn keyless_provider(base_url: &str) -> OllamaProvider {
    OllamaProvider::from_settings(&env(&[("CCP_OLLAMA_BASE_URL", base_url)]), None).expect("on")
}

fn synthetic_key() -> OllamaApiKey {
    resolve_ollama_config(
        &env(&[
            ("CCP_OLLAMA_API_KEY", SYNTHETIC_KEY),
            ("CCP_OLLAMA_BASE_URL", "http://127.0.0.1:9"),
        ]),
        None,
    )
    .expect("on")
    .expect("valid")
    .api_key
    .expect("key")
}

/// A deadline short enough for a test to wait for. A test shortens only the
/// deadline it is about and keeps the others at their defaults, so a slow
/// machine cannot trip a deadline the test does not expect.
const SHORT: Duration = Duration::from_millis(200);

// ---------------------------------------------------------------------------
// A loopback upstream that records every request.
// ---------------------------------------------------------------------------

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
        Fut: Future<Output = Response> + Send + 'static,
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

    /// An upstream that answers every request with `status`, `content_type`
    /// and `body`.
    async fn answering(status: u16, content_type: &'static str, body: impl Into<String>) -> Self {
        let body: String = body.into();
        Self::spawn(move |_| {
            let body = body.clone();
            async move {
                (
                    StatusCode::from_u16(status).unwrap(),
                    [(header::CONTENT_TYPE, content_type)],
                    body,
                )
                    .into_response()
            }
        })
        .await
    }

    fn arrivals(&self) -> usize {
        self.seen.lock().unwrap().len()
    }

    fn requests(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }

    fn provider(&self) -> OllamaProvider {
        keyed_provider(&self.url)
    }
}

/// A port nothing listens on.
async fn closed_url() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    drop(listener);
    url
}

// ---------------------------------------------------------------------------
// The server with a monitor, as Claude Code reaches it.
// ---------------------------------------------------------------------------

fn app(provider: Arc<dyn Provider>, monitor: &MonitorHandle) -> Router {
    crate::server::app_with_monitor(
        Arc::new(Registry::from_providers(AliasProvider::Codex, [provider])),
        Some(monitor.clone()),
    )
}

struct Answer {
    status: StatusCode,
    headers: HeaderMap,
    body: Bytes,
}

impl Answer {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|error| panic!("{error}: {}", String::from_utf8_lossy(&self.body)))
    }
}

async fn send(app: Router, method: &str, path: &str, body: Option<Value>) -> Answer {
    let request = axum::http::Request::builder()
        .method(method)
        .uri(path)
        .header("content-type", "application/json")
        .header(
            "anthropic-beta",
            "claude-code-20250219,synthetic-beta-2026-01-01",
        )
        .body(body.map_or_else(Body::empty, |body| Body::from(body.to_string())))
        .unwrap();
    let response = app.oneshot(request).await.unwrap();
    let status = response.status();
    let headers = response.headers().clone();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    Answer {
        status,
        headers,
        body,
    }
}

async fn post_messages(
    provider: Arc<dyn Provider>,
    monitor: &MonitorHandle,
    body: Value,
) -> Answer {
    send(app(provider, monitor), "POST", "/v1/messages", Some(body)).await
}

/// The one request the monitor finished.
fn finished(monitor: &MonitorHandle) -> CompletedRequest {
    let state = monitor.snapshot();
    assert!(state.active.is_empty(), "{:?}", state.active);
    assert_eq!(state.recent.len(), 1, "{:?}", state.recent);
    state.recent[0].clone()
}

fn assert_completed(row: &CompletedRequest) {
    assert_eq!(row.status, RequestStatus::Completed, "{row:?}");
    assert_eq!(row.http_status, Some(200), "{row:?}");
    assert_eq!(row.error, None, "{row:?}");
    assert_eq!(row.provider.as_deref(), Some("ollama"));
}

fn assert_stream_failed(row: &CompletedRequest) {
    assert_eq!(row.status, RequestStatus::Failed, "{row:?}");
    assert_eq!(row.http_status, Some(200), "{row:?}");
    assert_eq!(row.error.as_deref(), Some(STREAM_FAILURE), "{row:?}");
    assert_eq!(row.provider.as_deref(), Some("ollama"));
}

/// The events a client's SSE parser reads from `bytes`, which must end on a
/// frame boundary.
fn events(bytes: &[u8]) -> Vec<SseEvent> {
    let mut decoder = SseDecoder::default();
    let events = decoder.push(bytes).unwrap();
    decoder.finish().unwrap();
    events
}

fn assert_ends_in_fixed_event(bytes: &[u8]) {
    let last = events(bytes).pop().expect("an event");
    assert_eq!(last.event.as_deref(), Some("error"));
    let value: Value = serde_json::from_str(&last.data).unwrap();
    assert_eq!(
        value,
        json!({"type": "error", "error": {"type": "api_error", "message": STREAM_FAILURE}})
    );
}

fn stream_request() -> Value {
    json!({
        "model": "ollama/glm-5.3-flash[1m]",
        "max_tokens": 1024,
        "stream": true,
        "system": [{"type": "text", "text": "be brief", "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Weather in Tokyo?", "cache_control": {"type": "ephemeral"}}]}],
        "tools": [{"name": "get_weather", "description": "weather", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}],
        "tool_choice": {"type": "auto"},
        "metadata": {"user_id": "synthetic-user"},
        "thinking": {"type": "enabled", "budget_tokens": 512}
    })
}

fn plain_request() -> Value {
    json!({
        "model": "ollama/glm-5.3-flash",
        "messages": [{"role": "user", "content": "Reply with the single word ok."}]
    })
}

// ---------------------------------------------------------------------------
// In-memory streams with fixed chunk boundaries, answered through
// `stream_reply` behind the real server and monitor.
// ---------------------------------------------------------------------------

type Chunk = Result<Bytes, &'static str>;

/// A provider named `ollama` that answers a Messages request with
/// [`stream_reply`] over `chunks`, as the real provider does with the
/// upstream body. `idle` puts the idle adapter in front, and `pend` keeps
/// the stream open after the last chunk.
struct Scripted {
    chunks: Mutex<Option<Vec<Chunk>>>,
    idle: Option<Duration>,
    pend: bool,
}

impl Scripted {
    fn new(chunks: Vec<Chunk>) -> Arc<Self> {
        Arc::new(Self {
            chunks: Mutex::new(Some(chunks)),
            idle: None,
            pend: false,
        })
    }
}

#[async_trait]
impl Provider for Scripted {
    fn name(&self) -> &'static str {
        "ollama"
    }

    fn supported_models(&self) -> Vec<String> {
        Vec::new()
    }

    fn has_live_catalog(&self) -> bool {
        true
    }

    fn cli(&self) -> &'static dyn CliHandlers {
        &OllamaCli
    }

    async fn handle_messages(&self, body: MessagesRequest, ctx: RequestContext) -> Response {
        let model = request::upstream_model(body.model.as_deref().unwrap_or_default()).unwrap();
        if let Some(monitor) = ctx.monitor.as_ref() {
            monitor.model_resolved(&ctx.req_id, model);
            monitor.upstream_started(&ctx.req_id);
        }
        let chunks = self.chunks.lock().unwrap().take().expect("one request");
        let upstream: Pin<Box<dyn Stream<Item = Chunk> + Send>> = if self.pend {
            Box::pin(stream::iter(chunks).chain(stream::pending()))
        } else {
            Box::pin(stream::iter(chunks))
        };
        let redact = redactor(&synthetic_key());
        match self.idle {
            Some(idle) => stream_reply(client::idle_bounded(upstream, idle), &ctx, redact),
            None => stream_reply(upstream, &ctx, redact),
        }
    }

    async fn handle_count_tokens(&self, _body: MessagesRequest, _ctx: RequestContext) -> Response {
        StatusCode::NOT_IMPLEMENTED.into_response()
    }
}

fn chunks(parts: &[&str]) -> Vec<Chunk> {
    parts
        .iter()
        .map(|part| Ok(Bytes::copy_from_slice(part.as_bytes())))
        .collect()
}

fn bytes_one_at_a_time(text: &str) -> Vec<Chunk> {
    text.bytes()
        .map(|byte| Ok(Bytes::copy_from_slice(&[byte])))
        .collect()
}

/// Scripts the stream, sends a request through the server and returns what
/// the client received and the monitor's row.
async fn run_script(provider: Arc<Scripted>) -> (Bytes, CompletedRequest) {
    let monitor = MonitorHandle::new(10);
    let answer = post_messages(provider, &monitor, stream_request()).await;
    assert_eq!(answer.status, StatusCode::OK);
    assert_eq!(answer.headers[header::CONTENT_TYPE], "text/event-stream");
    (answer.body, finished(&monitor))
}

#[tokio::test]
async fn a_successful_stream_reaches_the_client_byte_for_byte_in_any_chunking() {
    let script = script();
    let per_frame: Vec<&str> = script.split_inclusive("\n\n").collect();
    let sevens: Vec<String> = script
        .as_bytes()
        .chunks(7)
        .map(|chunk| String::from_utf8(chunk.to_vec()).unwrap())
        .collect();
    let chunkings: Vec<(&str, Vec<Chunk>)> = vec![
        ("one chunk per frame", chunks(&per_frame)),
        ("the whole stream in one chunk", chunks(&[&script])),
        (
            "seven bytes at a time",
            sevens
                .iter()
                .map(|part| Ok(Bytes::from(part.clone())))
                .collect(),
        ),
        ("one byte at a time", bytes_one_at_a_time(&script)),
    ];
    for (case, mut parts) in chunkings {
        // Anything after the chunk that carries `message_stop` is never read.
        parts.push(Err("synthetic transport error after message_stop"));
        let (body, row) = run_script(Scripted::new(parts)).await;
        assert_eq!(String::from_utf8_lossy(&body), script, "{case}");
        assert_completed(&row);
        assert_eq!(
            row.model.as_deref(),
            Some("ollama/glm-5.3-flash → glm-5.3-flash"),
            "{case}"
        );
        // `message_delta` carries the larger input count, so it is what the
        // monitor keeps however the events were split.
        assert_eq!(row.input_tokens, Some(187), "{case}");
        assert_eq!(row.output_tokens, Some(38), "{case}");
    }
}

// The usage of a stream whose prompt Ollama Cloud partly served from its
// own cache, with the counts measured: the estimate in `message_start`
// includes the cached tokens, the final count in `message_delta` leaves
// them out.
const CACHED_MESSAGE_START: &str = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_synthetic_cached\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"glm-5.3-flash\",\"content\":[],\"usage\":{\"input_tokens\":12014,\"output_tokens\":0}}}\n\n";
const CACHED_MESSAGE_DELTA: &str = "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"input_tokens\":146,\"cache_read_input_tokens\":11392,\"output_tokens\":9}}\n\n";

#[tokio::test]
async fn the_monitor_keeps_the_larger_input_count_across_chunks_and_the_last_within_one() {
    let script = [
        CACHED_MESSAGE_START,
        THINKING,
        TEXT,
        CACHED_MESSAGE_DELTA,
        MESSAGE_STOP,
    ]
    .concat();
    let rest = [THINKING, TEXT, CACHED_MESSAGE_DELTA, MESSAGE_STOP].concat();
    let cases = [
        (
            "message_start in a chunk of its own",
            chunks(&[CACHED_MESSAGE_START, &rest]),
            12014,
        ),
        ("both events in one chunk", chunks(&[&script]), 146),
    ];
    for (case, parts, input_tokens) in cases {
        let (body, row) = run_script(Scripted::new(parts)).await;
        assert_eq!(String::from_utf8_lossy(&body), script, "{case}");
        assert_completed(&row);
        assert_eq!(row.input_tokens, Some(input_tokens), "{case}");
        assert_eq!(row.output_tokens, Some(9), "{case}");
    }
}

#[tokio::test]
async fn what_follows_message_stop_in_its_chunk_is_passed_on_without_being_inspected() {
    let tails = [
        (
            "a ping event",
            "event: ping\ndata: {\"type\":\"ping\"}\n\n".to_string(),
        ),
        ("an upstream error event", upstream_error_frame()),
        ("data that is not JSON", "data: not-json\n\n".to_string()),
        (
            "a partial frame",
            "event: content_block_delta\ndata: {\"type\":\"content_bl".to_string(),
        ),
    ];
    for (case, tail) in tails {
        let first = before_stop();
        let last = format!("{MESSAGE_STOP}{tail}");
        let mut parts = chunks(&[&first, &last]);
        parts.push(Err("synthetic transport error after message_stop"));
        let (body, row) = run_script(Scripted::new(parts)).await;
        assert_eq!(
            String::from_utf8_lossy(&body),
            format!("{first}{last}"),
            "{case}"
        );
        assert_completed(&row);
        assert_eq!(row.input_tokens, Some(187), "{case}");
    }
}

#[tokio::test]
async fn a_message_stop_split_across_chunks_followed_by_an_upstream_error_succeeds() {
    let (head, tail) = MESSAGE_STOP.split_at(20);
    let first = format!("{}{head}", before_stop());
    let second = format!("{tail}{}", upstream_error_frame());
    let mut parts = chunks(&[&first, &second]);
    parts.push(Err("synthetic transport error after message_stop"));
    let (body, row) = run_script(Scripted::new(parts)).await;
    assert_eq!(String::from_utf8_lossy(&body), format!("{first}{second}"));
    assert_completed(&row);
}

#[tokio::test]
async fn a_failing_stream_ends_in_the_fixed_error_event_and_is_recorded_as_failed() {
    let cut_in_a_line = "event: content_block_delta\ndata: {\"type\":\"content_bl";
    let cut_between_lines = "event: content_block_delta\n";
    let error_frame = upstream_error_frame();
    let error_bytes = error_frame.as_bytes();
    let mut one_byte_error = chunks(&[MESSAGE_START]);
    one_byte_error.extend(bytes_one_at_a_time(&error_frame));

    // (case, chunks, what the client gets before the fixed event, whether a
    // cut frame is closed first)
    let cases: Vec<(&str, Vec<Chunk>, Vec<u8>, bool)> = vec![
        (
            "closed at a frame boundary",
            chunks(&[MESSAGE_START, THINKING]),
            [MESSAGE_START, THINKING].concat().into_bytes(),
            false,
        ),
        (
            "transport error at a frame boundary",
            {
                let mut parts = chunks(&[MESSAGE_START]);
                parts.push(Err("synthetic transport error"));
                parts
            },
            MESSAGE_START.as_bytes().to_vec(),
            false,
        ),
        (
            "closed in the middle of a line",
            chunks(&[MESSAGE_START, cut_in_a_line]),
            [MESSAGE_START, cut_in_a_line].concat().into_bytes(),
            true,
        ),
        (
            "closed at a line boundary inside a frame",
            chunks(&[MESSAGE_START, cut_between_lines]),
            [MESSAGE_START, cut_between_lines].concat().into_bytes(),
            true,
        ),
        (
            "transport error in the middle of a line",
            {
                let mut parts = chunks(&[MESSAGE_START, cut_in_a_line]);
                parts.push(Err("synthetic transport error"));
                parts
            },
            [MESSAGE_START, cut_in_a_line].concat().into_bytes(),
            true,
        ),
        (
            "an upstream error event in one chunk",
            chunks(&[MESSAGE_START, &error_frame]),
            MESSAGE_START.as_bytes().to_vec(),
            false,
        ),
        (
            "an upstream error event one byte at a time",
            one_byte_error,
            [
                MESSAGE_START.as_bytes(),
                &error_bytes[..error_bytes.len() - 1],
            ]
            .concat(),
            true,
        ),
    ];
    for (case, parts, released, closed) in cases {
        let (body, row) = run_script(Scripted::new(parts)).await;
        let expected = if closed {
            [released.as_slice(), &closed_fixed_event()].concat()
        } else {
            [released.as_slice(), &fixed_event()].concat()
        };
        assert_eq!(
            String::from_utf8_lossy(&body),
            String::from_utf8_lossy(&expected),
            "{case}"
        );
        assert_ends_in_fixed_event(&body);
        assert_stream_failed(&row);
        assert!(
            !row.error
                .as_deref()
                .unwrap_or_default()
                .contains(UPSTREAM_ERROR_TEXT),
            "{case}"
        );
    }
}

#[tokio::test]
async fn an_upstream_error_event_in_one_chunk_never_reaches_the_client() {
    let (body, row) = run_script(Scripted::new(chunks(&[
        MESSAGE_START,
        &upstream_error_frame(),
    ])))
    .await;
    assert!(
        !String::from_utf8_lossy(&body).contains(UPSTREAM_ERROR_TEXT),
        "{}",
        String::from_utf8_lossy(&body)
    );
    assert_stream_failed(&row);
}

#[tokio::test]
async fn a_stream_that_falls_silent_ends_in_the_fixed_error_event() {
    let provider = Arc::new(Scripted {
        chunks: Mutex::new(Some(chunks(&[MESSAGE_START, THINKING]))),
        idle: Some(Duration::from_millis(200)),
        pend: true,
    });
    let (body, row) = run_script(provider).await;
    assert_eq!(
        String::from_utf8_lossy(&body),
        String::from_utf8_lossy(
            &[
                [MESSAGE_START, THINKING].concat().as_bytes(),
                &fixed_event()
            ]
            .concat()
        )
    );
    assert_ends_in_fixed_event(&body);
    assert_stream_failed(&row);
}

#[tokio::test]
async fn only_the_proxys_own_error_event_records_a_failure() {
    let event = fixed_event();
    let value: Value = serde_json::from_str(&events(&event).pop().expect("an event").data).unwrap();
    assert_eq!(value["error"]["message"], STREAM_FAILURE);

    let cases: Vec<(&str, Vec<Bytes>, Option<&str>)> = vec![
        ("the fixed event", vec![event.clone()], Some(STREAM_FAILURE)),
        (
            "the fixed event after a closing blank line",
            vec![Bytes::from(closed_fixed_event())],
            Some(STREAM_FAILURE),
        ),
        (
            "an upstream error frame",
            vec![Bytes::from(upstream_error_frame())],
            None,
        ),
        (
            "the fixed event inside a larger chunk",
            vec![Bytes::from([MESSAGE_START.as_bytes(), &event].concat())],
            None,
        ),
        (
            "a whole successful stream",
            vec![Bytes::from(script())],
            None,
        ),
    ];
    for (case, parts, expected) in cases {
        let outcome = NativeResponseOutcome::default();
        let body = record_stream_failure(
            Body::from_stream(stream::iter(
                parts
                    .clone()
                    .into_iter()
                    .map(Ok::<Bytes, std::convert::Infallible>),
            )),
            outcome.clone(),
        );
        let passed = to_bytes(body, usize::MAX).await.unwrap();
        assert_eq!(passed, parts.concat(), "{case}");
        assert_eq!(outcome.failure().as_deref(), expected, "{case}");
    }
}

// ---------------------------------------------------------------------------
// The real provider against a loopback upstream.
// ---------------------------------------------------------------------------

fn sse_upstream_body(text: String) -> Response {
    ([(header::CONTENT_TYPE, "text/event-stream")], text).into_response()
}

#[tokio::test]
async fn a_stream_goes_upstream_unchanged_but_for_the_model_and_comes_back_as_sent() {
    let upstream = Upstream::spawn(|_| async { sse_upstream_body(script()) }).await;
    let monitor = MonitorHandle::new(10);
    let answer = post_messages(Arc::new(upstream.provider()), &monitor, stream_request()).await;

    assert_eq!(answer.status, StatusCode::OK);
    assert_eq!(String::from_utf8_lossy(&answer.body), script());
    let row = finished(&monitor);
    assert_completed(&row);
    assert_eq!(
        row.model.as_deref(),
        Some("ollama/glm-5.3-flash → glm-5.3-flash")
    );
    assert_eq!(row.input_tokens, Some(187));
    assert_eq!(row.output_tokens, Some(38));

    let requests = upstream.requests();
    assert_eq!(requests.len(), 1);
    let sent = &requests[0];
    assert_eq!(sent.method, "POST");
    assert_eq!(sent.uri, "/v1/messages");
    assert_eq!(
        sent.headers["authorization"],
        format!("Bearer {SYNTHETIC_KEY}").as_str()
    );
    assert_eq!(sent.headers["anthropic-version"], "2023-06-01");
    assert_eq!(sent.headers["content-type"], "application/json");
    assert_eq!(sent.headers["accept"], "text/event-stream");
    assert!(sent.headers.get("x-api-key").is_none());
    assert!(sent.headers.get("anthropic-beta").is_none());
    let mut expected = stream_request();
    expected["model"] = json!("glm-5.3-flash");
    assert_eq!(
        serde_json::from_slice::<Value>(&sent.body).unwrap(),
        expected
    );
}

#[tokio::test]
async fn a_message_without_stream_comes_back_unchanged_with_its_usage() {
    let upstream = Upstream::answering(200, "application/json", MESSAGE).await;
    let monitor = MonitorHandle::new(10);
    let answer = post_messages(Arc::new(upstream.provider()), &monitor, plain_request()).await;

    assert_eq!(answer.status, StatusCode::OK);
    assert_eq!(answer.headers[header::CONTENT_TYPE], "application/json");
    assert_eq!(String::from_utf8_lossy(&answer.body), MESSAGE);
    let row = finished(&monitor);
    assert_completed(&row);
    assert_eq!(
        row.model.as_deref(),
        Some("ollama/glm-5.3-flash → glm-5.3-flash")
    );
    assert_eq!(row.input_tokens, Some(19));
    assert_eq!(row.output_tokens, Some(30));

    let sent = &upstream.requests()[0];
    // reqwest sends its default `accept`; only a stream asks for events.
    assert_ne!(
        sent.headers
            .get("accept")
            .and_then(|value| value.to_str().ok()),
        Some("text/event-stream")
    );
    let body: Value = serde_json::from_slice(&sent.body).unwrap();
    assert_eq!(
        body,
        json!({
            "model": "glm-5.3-flash",
            "max_tokens": 32_000,
            "stream": false,
            "messages": [{"role": "user", "content": "Reply with the single word ok."}]
        })
    );
}

#[tokio::test]
async fn upstream_errors_keep_their_status_type_and_retry_after() {
    for (code, expected_type) in [
        (400, "invalid_request_error"),
        (401, "authentication_error"),
        (402, "invalid_request_error"),
        (403, "permission_error"),
        (404, "not_found_error"),
        (413, "request_too_large"),
        (429, "rate_limit_error"),
        (500, "api_error"),
        (502, "api_error"),
        (529, "overloaded_error"),
    ] {
        for body in [
            json!({"error": "synthetic upstream text"}).to_string(),
            json!({"type": "error", "error": {"type": "synthetic_unknown_error", "message": "synthetic upstream text"}, "request_id": "req_synthetic"}).to_string(),
        ] {
            let upstream = Upstream::spawn(move |_| {
                let body = body.clone();
                async move {
                    (
                        StatusCode::from_u16(code).unwrap(),
                        [
                            (header::CONTENT_TYPE, "application/json"),
                            (header::RETRY_AFTER, "7"),
                        ],
                        body,
                    )
                        .into_response()
                }
            })
            .await;
            let monitor = MonitorHandle::new(10);
            let answer =
                post_messages(Arc::new(upstream.provider()), &monitor, plain_request()).await;
            assert_eq!(answer.status.as_u16(), code);
            assert_eq!(answer.headers[header::RETRY_AFTER], "7", "{code}");
            let value = answer.json();
            assert_eq!(value["type"], "error");
            assert_eq!(value["error"]["type"], expected_type, "{code}");
            let message = value["error"]["message"].as_str().unwrap();
            assert!(message.starts_with("synthetic upstream text"), "{message}");
            let row = finished(&monitor);
            assert_eq!(row.status, RequestStatus::Failed);
            assert_eq!(row.http_status, Some(code));
        }
    }
}

#[tokio::test]
async fn the_measured_not_found_body_served_as_html_keeps_its_type_and_names_the_model() {
    let upstream = Upstream::answering(
        404,
        "text/html; charset=utf-8",
        r#"{"type":"error","error":{"type":"not_found_error","message":"model \"no-such-model\" not found. Try glm-5.3-flash:cloud."},"request_id":"req_63308f983a8504b198dc0569"}"#,
    )
    .await;
    let monitor = MonitorHandle::new(10);
    let mut body = plain_request();
    body["model"] = json!("ollama/no-such-model[1m]");
    let answer = post_messages(Arc::new(upstream.provider()), &monitor, body).await;
    assert_eq!(answer.status, StatusCode::NOT_FOUND);
    assert_eq!(
        answer.json(),
        json!({"type": "error", "error": {"type": "not_found_error", "message": "model \"no-such-model\" not found. Try glm-5.3-flash:cloud. Ollama Cloud did not find the model of ollama/no-such-model; run `claude-code-proxy models` to list the models it serves"}})
    );
    // A known type wins over the status: a 400 that names a rate limit.
    let upstream = Upstream::answering(
        400,
        "application/json",
        json!({"type": "error", "error": {"type": "rate_limit_error", "message": "slow"}})
            .to_string(),
    )
    .await;
    let answer = post_messages(
        Arc::new(upstream.provider()),
        &MonitorHandle::new(10),
        plain_request(),
    )
    .await;
    assert_eq!(answer.status, StatusCode::BAD_REQUEST);
    assert_eq!(answer.json()["error"]["type"], "rate_limit_error");
}

#[tokio::test]
async fn an_upstream_401_names_the_key_setting_and_the_key_never_comes_back() {
    let upstream = Upstream::answering(
        401,
        "application/json",
        json!({"type": "error", "error": {"type": "authentication_error", "message": format!("key {SYNTHETIC_KEY} is wrong")}}).to_string(),
    )
    .await;
    let answer = post_messages(
        Arc::new(upstream.provider()),
        &MonitorHandle::new(10),
        plain_request(),
    )
    .await;
    assert_eq!(answer.status, StatusCode::UNAUTHORIZED);
    let text = String::from_utf8_lossy(&answer.body).to_string();
    assert!(!text.contains(SYNTHETIC_KEY), "{text}");
    assert_eq!(
        answer.json()["error"]["message"],
        "key [redacted] is wrong. Check the API key in CCP_OLLAMA_API_KEY, or create one at https://ollama.com/settings/keys"
    );
}

#[tokio::test]
async fn an_error_body_that_is_too_long_or_too_late_leaves_the_status_alone() {
    // Too long: the default deadline, so only the size can drop the text.
    let long = json!({"error": "x".repeat(65 * 1024)}).to_string();
    let upstream = Upstream::answering(500, "application/json", long).await;
    let answer = post_messages(
        Arc::new(upstream.provider()),
        &MonitorHandle::new(10),
        plain_request(),
    )
    .await;
    assert_eq!(answer.status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(
        answer.json(),
        json!({"type": "error", "error": {"type": "api_error", "message": "Ollama Cloud answered HTTP 500"}})
    );

    let upstream = Upstream::spawn(|_| async {
        let late = stream::once(async {
            tokio::time::sleep(Duration::from_secs(60)).await;
            Ok::<_, std::convert::Infallible>(Bytes::from(
                json!({"error": "synthetic late text"}).to_string(),
            ))
        });
        (
            StatusCode::TOO_MANY_REQUESTS,
            [(header::CONTENT_TYPE, "application/json")],
            Body::from_stream(late),
        )
            .into_response()
    })
    .await;
    let answer = post_messages(
        Arc::new(upstream.provider().with_timings(Timings {
            error_body: SHORT,
            ..Timings::default()
        })),
        &MonitorHandle::new(10),
        plain_request(),
    )
    .await;
    assert_eq!(answer.status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        answer.json(),
        json!({"type": "error", "error": {"type": "rate_limit_error", "message": "Ollama Cloud answered HTTP 429"}})
    );
}

#[tokio::test]
async fn a_redirect_is_answered_with_502_and_not_followed() {
    let target = Upstream::answering(200, "application/json", MESSAGE).await;
    let location = format!("{}/v1/messages", target.url);
    let upstream = Upstream::spawn(move |_| {
        let location = location.clone();
        async move { (StatusCode::FOUND, [(header::LOCATION, location)]).into_response() }
    })
    .await;
    let monitor = MonitorHandle::new(10);
    let answer = post_messages(Arc::new(upstream.provider()), &monitor, plain_request()).await;
    assert_eq!(answer.status, StatusCode::BAD_GATEWAY);
    assert_eq!(answer.json()["error"]["type"], "api_error");
    assert_eq!(upstream.arrivals(), 1);
    assert_eq!(target.arrivals(), 0);
    assert_eq!(finished(&monitor).status, RequestStatus::Failed);
}

#[tokio::test]
async fn a_plain_retry_after_is_passed_on_by_every_error_made_from_an_upstream_answer() {
    let error_body =
        json!({"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}})
            .to_string();
    // (case, upstream status, upstream body, whether the request asks for a
    // stream, the status the client gets)
    let paths = [
        ("an error status", 429, error_body.clone(), false, 429),
        (
            "a success whose body is an error, no stream asked for",
            200,
            error_body.clone(),
            false,
            429,
        ),
        (
            "a success whose body is an error, a stream asked for",
            200,
            error_body,
            true,
            429,
        ),
        ("a redirect", 302, String::new(), false, 502),
    ];
    // (value sent, whether the client gets it)
    let values = [
        ("17", true),
        ("Sun, 06 Nov 1994 08:49:37 GMT", true),
        ("17; synthetic=1", false),
    ];
    for (case, code, body, stream, answered) in paths {
        for (value, kept) in values {
            let body = body.clone();
            let upstream = Upstream::spawn(move |_| {
                let body = body.clone();
                async move {
                    (
                        StatusCode::from_u16(code).unwrap(),
                        [
                            (header::CONTENT_TYPE, "application/json"),
                            (header::RETRY_AFTER, value),
                            (header::LOCATION, "http://127.0.0.1:9/v1/messages"),
                        ],
                        body,
                    )
                        .into_response()
                }
            })
            .await;
            let mut request = plain_request();
            request["stream"] = json!(stream);
            let answer = post_messages(
                Arc::new(upstream.provider()),
                &MonitorHandle::new(10),
                request,
            )
            .await;
            assert_eq!(answer.status.as_u16(), answered, "{case}: {value}");
            assert_eq!(
                answer
                    .headers
                    .get(header::RETRY_AFTER)
                    .map(|retry_after| retry_after.to_str().unwrap()),
                kept.then_some(value),
                "{case}: {value}"
            );
            assert_eq!(upstream.arrivals(), 1, "{case}: {value}");
        }
    }
}

#[tokio::test]
async fn a_retry_after_that_holds_the_key_never_reaches_the_client() {
    // A key made only of characters a plain `retry-after` may hold: the
    // shared synthetic key holds `-`, which is dropped for that alone.
    let key = "Synthetic Ollama key 0123456789";
    let error_body =
        json!({"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}})
            .to_string();
    // The two places that read the header: an error status, and a success
    // whose body is an error.
    let paths = [
        ("an error status", 429),
        ("a success whose body is an error", 200),
    ];
    // (value sent, whether the client gets it from the provider with `key`)
    let values = [
        (key.to_string(), false),
        (format!("17, {key}"), false),
        ("17".to_string(), true),
    ];
    for (case, code) in paths {
        for (value, kept) in &values {
            let body = error_body.clone();
            let sent = value.clone();
            let upstream = Upstream::spawn(move |_| {
                let body = body.clone();
                let sent = sent.clone();
                async move {
                    (
                        StatusCode::from_u16(code).unwrap(),
                        [
                            (header::CONTENT_TYPE, "application/json".to_string()),
                            (header::RETRY_AFTER, sent),
                        ],
                        body,
                    )
                        .into_response()
                }
            })
            .await;
            let keyed = OllamaProvider::from_settings(
                &env(&[
                    ("CCP_OLLAMA_API_KEY", key),
                    ("CCP_OLLAMA_BASE_URL", &upstream.url),
                ]),
                None,
            )
            .expect("on");
            // The provider with the shared synthetic key passes every value
            // on, so a drop by `keyed` comes from its key alone.
            let providers = [
                ("another key", upstream.provider(), true),
                ("the key", keyed, *kept),
            ];
            for (holder, provider, passed_on) in providers {
                let answer =
                    post_messages(Arc::new(provider), &MonitorHandle::new(10), plain_request())
                        .await;
                assert_eq!(
                    answer.status,
                    StatusCode::TOO_MANY_REQUESTS,
                    "{case}, {holder}: {value}"
                );
                assert_eq!(
                    answer
                        .headers
                        .get(header::RETRY_AFTER)
                        .map(|retry_after| retry_after.to_str().unwrap()),
                    passed_on.then_some(value.as_str()),
                    "{case}, {holder}: {value}"
                );
            }
            assert_eq!(upstream.arrivals(), 2, "{case}: {value}");
        }
    }
}

#[tokio::test]
async fn upstream_text_that_spells_the_key_with_control_characters_never_returns_it() {
    // A key may hold a space. Upstream text with a control character in its
    // place spells out the key once control characters become spaces.
    let key = "Synthetic Ollama key 0123456789";
    let spelled = key.replace(' ', "\u{1}");
    let bodies = [
        (400, json!({"error": format!("bad {spelled}")})),
        (
            200,
            json!({"type": "error", "error": {"type": "invalid_request_error", "message": format!("bad {spelled}")}}),
        ),
    ];
    for (code, body) in bodies {
        let upstream = Upstream::answering(code, "application/json", body.to_string()).await;
        let provider = OllamaProvider::from_settings(
            &env(&[
                ("CCP_OLLAMA_API_KEY", key),
                ("CCP_OLLAMA_BASE_URL", &upstream.url),
            ]),
            None,
        )
        .expect("on");
        let answer =
            post_messages(Arc::new(provider), &MonitorHandle::new(10), plain_request()).await;
        assert_eq!(answer.status, StatusCode::BAD_REQUEST, "{code}");
        let text = String::from_utf8_lossy(&answer.body).to_string();
        assert!(!text.contains(key), "{code}: {text}");
        assert_eq!(
            answer.json()["error"]["message"],
            "bad [redacted]",
            "{code}"
        );
    }
}

#[tokio::test]
async fn missing_response_headers_are_a_gateway_timeout() {
    let upstream = Upstream::spawn(|_| async {
        tokio::time::sleep(Duration::from_secs(60)).await;
        sse_upstream_body(script())
    })
    .await;
    let monitor = MonitorHandle::new(10);
    let answer = post_messages(
        Arc::new(upstream.provider().with_timings(Timings {
            response_header: SHORT,
            ..Timings::default()
        })),
        &monitor,
        stream_request(),
    )
    .await;
    assert_eq!(answer.status, StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(
        answer.json(),
        json!({"type": "error", "error": {"type": "api_error", "message": "Ollama Cloud sent no response headers within 0.2s"}})
    );
    let row = finished(&monitor);
    assert_eq!(row.status, RequestStatus::Failed);
    assert_eq!(row.http_status, Some(504));
}

#[tokio::test]
async fn an_upstream_that_cannot_be_reached_is_a_bad_gateway() {
    let url = closed_url().await;
    let answer = post_messages(
        Arc::new(keyed_provider(&url)),
        &MonitorHandle::new(10),
        plain_request(),
    )
    .await;
    assert_eq!(answer.status, StatusCode::BAD_GATEWAY);
    assert_eq!(
        answer.json()["error"]["message"],
        format!("Could not reach Ollama Cloud at {url}")
    );
}

#[tokio::test]
async fn an_upstream_that_falls_silent_is_caught_by_the_idle_deadline() {
    // A stream: what arrived passes, then the fixed event ends it.
    let upstream = Upstream::spawn(|_| async {
        let body = stream::iter([Ok::<_, std::convert::Infallible>(Bytes::from_static(
            MESSAGE_START.as_bytes(),
        ))])
        .chain(stream::pending());
        (
            [(header::CONTENT_TYPE, "text/event-stream")],
            Body::from_stream(body),
        )
            .into_response()
    })
    .await;
    let monitor = MonitorHandle::new(10);
    let answer = post_messages(
        Arc::new(upstream.provider().with_timings(Timings {
            idle: SHORT,
            ..Timings::default()
        })),
        &monitor,
        stream_request(),
    )
    .await;
    assert_eq!(answer.status, StatusCode::OK);
    assert!(answer.body.starts_with(MESSAGE_START.as_bytes()));
    assert!(answer.body.ends_with(&fixed_event()));
    assert_ends_in_fixed_event(&answer.body);
    assert_stream_failed(&finished(&monitor));

    // One JSON answer: 504.
    let upstream = Upstream::spawn(|_| async {
        let body = stream::iter([Ok::<_, std::convert::Infallible>(Bytes::from_static(b"{"))])
            .chain(stream::pending());
        (
            [(header::CONTENT_TYPE, "application/json")],
            Body::from_stream(body),
        )
            .into_response()
    })
    .await;
    let answer = post_messages(
        Arc::new(upstream.provider().with_timings(Timings {
            idle: SHORT,
            ..Timings::default()
        })),
        &MonitorHandle::new(10),
        plain_request(),
    )
    .await;
    assert_eq!(answer.status, StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(
        answer.json()["error"]["message"],
        "Ollama Cloud sent nothing for 0.2s while the response was read"
    );
}

#[tokio::test]
async fn the_kind_of_answer_follows_the_request_not_the_upstream_content_type() {
    let error_body =
        json!({"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})
            .to_string();
    // (case, request asks for a stream, upstream content type, upstream
    // body, status, error type)
    let cases = [
        (
            "a stream asked for, JSON message sent",
            true,
            "application/json",
            MESSAGE.to_string(),
            502,
            "api_error",
        ),
        (
            "a stream asked for, not JSON sent",
            true,
            "text/plain",
            "hello".to_string(),
            502,
            "api_error",
        ),
        (
            "a stream asked for, an error body sent",
            true,
            "application/json; charset=utf-8",
            error_body.clone(),
            529,
            "overloaded_error",
        ),
        (
            "no stream asked for, a stream sent",
            false,
            "text/event-stream; charset=utf-8",
            script(),
            502,
            "api_error",
        ),
        (
            "no stream asked for, not JSON sent",
            false,
            "application/json",
            "<html>".to_string(),
            502,
            "api_error",
        ),
        (
            "no stream asked for, an error body sent",
            false,
            "text/html",
            error_body.clone(),
            529,
            "overloaded_error",
        ),
    ];
    for (case, stream, content_type, body, code, expected_type) in cases {
        let upstream = Upstream::answering(200, content_type, body).await;
        let mut request = plain_request();
        request["stream"] = json!(stream);
        let monitor = MonitorHandle::new(10);
        let answer = post_messages(Arc::new(upstream.provider()), &monitor, request).await;
        assert_eq!(answer.status.as_u16(), code, "{case}");
        assert_eq!(answer.json()["error"]["type"], expected_type, "{case}");
        assert_eq!(finished(&monitor).status, RequestStatus::Failed, "{case}");
    }
}

#[tokio::test]
async fn a_message_longer_than_sixteen_mib_is_a_bad_gateway() {
    let upstream = Upstream::answering(
        200,
        "application/json",
        format!("{{\"padding\":\"{}\"}}", "x".repeat(16 * 1024 * 1024)),
    )
    .await;
    let answer = post_messages(
        Arc::new(upstream.provider()),
        &MonitorHandle::new(10),
        plain_request(),
    )
    .await;
    assert_eq!(answer.status, StatusCode::BAD_GATEWAY);
    assert_eq!(
        answer.json()["error"]["message"],
        "The Ollama Cloud response exceeds 16 MiB"
    );
}

#[tokio::test]
async fn count_tokens_is_estimated_without_any_upstream_request() {
    let upstream = Upstream::answering(500, "application/json", "{}").await;
    for provider in [upstream.provider(), keyless_provider(&upstream.url)] {
        let monitor = MonitorHandle::new(10);
        let answer = send(
            app(Arc::new(provider), &monitor),
            "POST",
            "/v1/messages/count_tokens",
            Some(stream_request()),
        )
        .await;
        assert_eq!(answer.status, StatusCode::OK);
        assert!(answer.json()["input_tokens"].as_u64().unwrap() > 0);
        let row = finished(&monitor);
        assert_eq!(
            row.model.as_deref(),
            Some("ollama/glm-5.3-flash → glm-5.3-flash")
        );
    }
    let mut bare = stream_request();
    bare["model"] = json!("ollama/");
    let answer = send(
        app(Arc::new(upstream.provider()), &MonitorHandle::new(10)),
        "POST",
        "/v1/messages/count_tokens",
        Some(bare),
    )
    .await;
    assert_eq!(answer.status, StatusCode::BAD_REQUEST);
    assert_eq!(answer.json()["error"]["type"], "invalid_request_error");
    assert_eq!(upstream.arrivals(), 0);
}

#[tokio::test]
async fn without_a_key_requests_are_refused_and_nothing_is_sent() {
    let upstream = Upstream::answering(200, "application/json", MESSAGE).await;
    let provider = Arc::new(keyless_provider(&upstream.url));

    let monitor = MonitorHandle::new(10);
    let answer = post_messages(provider.clone(), &monitor, plain_request()).await;
    assert_eq!(answer.status, StatusCode::UNAUTHORIZED);
    assert_eq!(
        answer.json(),
        json!({"type": "error", "error": {"type": "authentication_error", "message": "Ollama Cloud API key is not configured. Set CCP_OLLAMA_API_KEY or OLLAMA_API_KEY, or ollama.apiKey in config.json to a key created at https://ollama.com/settings/keys"}})
    );
    assert_eq!(finished(&monitor).http_status, Some(401));

    assert_eq!(provider.refresh_models().await, Ok(None));
    assert!(provider.supported_models().is_empty());
    let listing = send(
        app(provider.clone(), &MonitorHandle::new(10)),
        "GET",
        "/v1/models",
        None,
    )
    .await;
    assert_eq!(listing.status, StatusCode::OK);
    assert!(!String::from_utf8_lossy(&listing.body).contains("ollama/"));
    assert_eq!(upstream.arrivals(), 0);
}

#[tokio::test]
async fn an_invalid_setting_is_reported_everywhere_and_nothing_is_sent() {
    let upstream = Upstream::answering(200, "application/json", MESSAGE).await;
    let provider = Arc::new(
        OllamaProvider::from_settings(
            &env(&[
                ("CCP_OLLAMA_API_KEY", "synthetic\tkey"),
                ("CCP_OLLAMA_BASE_URL", &upstream.url),
            ]),
            None,
        )
        .expect("on"),
    );
    let expected = json!({"type": "error", "error": {"type": "api_error", "message": "Invalid Ollama Cloud setting CCP_OLLAMA_API_KEY: the API key must contain only printable ASCII characters valid in an HTTP header value"}});
    for path in ["/v1/messages", "/v1/messages/count_tokens"] {
        let answer = send(
            app(provider.clone(), &MonitorHandle::new(10)),
            "POST",
            path,
            Some(plain_request()),
        )
        .await;
        assert_eq!(answer.status, StatusCode::INTERNAL_SERVER_ERROR, "{path}");
        assert_eq!(answer.json(), expected, "{path}");
    }
    assert_eq!(
        provider.refresh_models().await,
        Err("Invalid Ollama Cloud setting CCP_OLLAMA_API_KEY: the API key must contain only printable ASCII characters valid in an HTTP header value".to_string())
    );
    assert_eq!(upstream.arrivals(), 0);
}

#[tokio::test]
async fn a_provider_that_is_turned_off_does_not_exist_and_its_names_are_unknown() {
    assert!(OllamaProvider::from_settings(&env(&[("CCP_OLLAMA_ENABLED", "0")]), None).is_none());
    assert!(
        OllamaProvider::from_settings(&HashMap::new(), Some(&json!({"enabled": false}))).is_none()
    );
    let registry = Arc::new(Registry::from_providers(
        AliasProvider::Codex,
        std::iter::empty::<Arc<dyn Provider>>(),
    ));
    for path in ["/v1/messages", "/v1/messages/count_tokens"] {
        let answer = send(
            crate::server::app_with_monitor(registry.clone(), Some(MonitorHandle::new(10))),
            "POST",
            path,
            Some(plain_request()),
        )
        .await;
        assert_eq!(answer.status, StatusCode::BAD_REQUEST, "{path}");
        assert!(
            answer.json()["error"]["message"]
                .as_str()
                .unwrap()
                .starts_with("Unknown model \"ollama/glm-5.3-flash\""),
            "{path}"
        );
    }
}

#[tokio::test]
async fn two_listings_in_a_row_read_the_model_list_once() {
    let upstream = Upstream::spawn(|seen| async move {
        assert_eq!(seen.uri, "/api/tags");
        assert_eq!(seen.method, "GET");
        axum::Json(json!({"models": [
            {"name": "glm-5.3-flash", "model": "glm-5.3-flash", "capabilities": ["completion"]},
            {"name": "clef:27b", "model": "clef:27b", "capabilities": ["decision"]}
        ]}))
        .into_response()
    })
    .await;
    let provider: Arc<dyn Provider> = Arc::new(upstream.provider());
    for _ in 0..2 {
        let listing = send(
            app(provider.clone(), &MonitorHandle::new(10)),
            "GET",
            "/v1/models",
            None,
        )
        .await;
        assert_eq!(listing.status, StatusCode::OK);
        let text = String::from_utf8_lossy(&listing.body).to_string();
        assert!(text.contains("ollama/glm-5.3-flash"), "{text}");
        assert!(!text.contains("clef"), "{text}");
    }
    assert_eq!(upstream.arrivals(), 1);
    assert_eq!(
        upstream.requests()[0].headers["authorization"],
        format!("Bearer {SYNTHETIC_KEY}").as_str()
    );
    assert_eq!(provider.supported_models(), vec!["ollama/glm-5.3-flash"]);
}

#[tokio::test]
async fn a_failed_first_listing_is_an_error_naming_the_reason() {
    let upstream = Upstream::answering(503, "application/json", "{}").await;
    let provider = upstream.provider();
    let expected = Err(format!(
        "Ollama Cloud at {} answered HTTP 503",
        upstream.url
    ));
    assert_eq!(provider.refresh_models().await, expected);
    // Answered from memory for a while: no second read.
    assert_eq!(provider.refresh_models().await, expected);
    assert_eq!(upstream.arrivals(), 1);
    assert!(provider.supported_models().is_empty());
}

#[test]
fn auth_status_reports_each_state_without_the_key() {
    let (lines, failure) = status_report(None);
    assert!(lines.is_empty());
    assert_eq!(failure.as_deref(), Some(DISABLED_MESSAGE));

    let invalid =
        resolve_ollama_config(&env(&[("CCP_OLLAMA_BASE_URL", "http://example.com")]), None);
    let (lines, failure) = status_report(invalid);
    assert!(lines.is_empty());
    assert_eq!(
        failure.as_deref(),
        Some(
            "Invalid Ollama Cloud setting CCP_OLLAMA_BASE_URL: must use https (plain http only for a loopback host)"
        )
    );

    let keyless = resolve_ollama_config(&HashMap::new(), None);
    let (lines, failure) = status_report(keyless);
    assert_eq!(
        lines,
        vec!["API key configured: false", "Base URL: https://ollama.com"]
    );
    assert_eq!(failure, Some(errors::missing_key_message()));

    let keyed = resolve_ollama_config(&env(&[("OLLAMA_API_KEY", SYNTHETIC_KEY)]), None);
    let (lines, failure) = status_report(keyed);
    assert_eq!(
        lines,
        vec![
            "API key configured: true",
            "Source: OLLAMA_API_KEY",
            "Base URL: https://ollama.com"
        ]
    );
    assert_eq!(failure, None);

    assert_eq!(
        OllamaCli.login().unwrap_err().to_string(),
        "Ollama Cloud uses an API key, not a login. Set CCP_OLLAMA_API_KEY or OLLAMA_API_KEY, or ollama.apiKey in config.json to a key created at https://ollama.com/settings/keys"
    );
    assert_eq!(
        OllamaCli.device().unwrap_err().to_string(),
        OllamaCli.login().unwrap_err().to_string()
    );
    assert_eq!(OllamaCli.logout().unwrap_err().to_string(), LOGOUT_MESSAGE);
}

/// Every file under `dir`, at any depth, with its text.
fn capture_files(dir: &std::path::Path) -> Vec<(String, String)> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            files.extend(capture_files(&path));
        } else {
            let name = path.file_name().unwrap().to_string_lossy().to_string();
            files.push((name, std::fs::read_to_string(&path).unwrap()));
        }
    }
    files
}

fn capture_context(root: std::path::PathBuf) -> RequestContext {
    RequestContext {
        req_id: "synthetic-request".into(),
        session_id: None,
        session_seq: None,
        provider: "ollama".into(),
        traffic: Some(Arc::new(crate::traffic::test_capture(root))),
        monitor: None,
    }
}

#[tokio::test]
async fn the_key_never_reaches_a_capture_file_while_the_client_gets_the_bytes_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    let redact = redactor(&synthetic_key());

    // A stream whose text delta, object key and event name carry the key.
    let leaky = format!(
        "event: content_block_delta_{SYNTHETIC_KEY}\ndata: {{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{{\"type\":\"text_delta\",\"text\":\"echo {SYNTHETIC_KEY}\",\"{SYNTHETIC_KEY}\":1}}}}\n\n"
    );
    let stream_script = format!("{MESSAGE_START}{leaky}{MESSAGE_DELTA}{MESSAGE_STOP}");
    let ctx = capture_context(dir.path().join("stream"));
    let response = stream_reply(
        stream::iter(chunks(&[&stream_script])),
        &ctx,
        redact.clone(),
    );
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(String::from_utf8_lossy(&body), stream_script);

    // One JSON message that carries the key, and a 2xx error body that does.
    let message = json!({"type": "message", "role": "assistant", "content": [{"type": "text", "text": format!("echo {SYNTHETIC_KEY}")}], "usage": {"input_tokens": 1, "output_tokens": 1}}).to_string();
    let hints = Hints {
        key_setting: "CCP_OLLAMA_API_KEY",
        requested_model: "ollama/glm-5.3-flash",
    };
    let ctx = capture_context(dir.path().join("message"));
    let answer = buffered_reply(
        stream::iter([Ok(Bytes::from(message.clone()))]),
        false,
        &ctx,
        &*redact,
        &hints,
        None,
    )
    .await
    .unwrap();
    let body = to_bytes(answer.into_body(), usize::MAX).await.unwrap();
    assert_eq!(String::from_utf8_lossy(&body), message);

    let error_body = json!({"type": "error", "error": {"type": "api_error", "message": format!("bad {SYNTHETIC_KEY}")}}).to_string();
    let ctx = capture_context(dir.path().join("error"));
    let error = buffered_reply(
        stream::iter([Ok(Bytes::from(error_body))]),
        false,
        &ctx,
        &*redact,
        &hints,
        None,
    )
    .await
    .unwrap_err();
    assert_eq!(error.message, "bad [redacted]");

    let files = capture_files(dir.path());
    let names: Vec<&str> = files.iter().map(|(name, _)| name.as_str()).collect();
    for expected in [
        "032-upstream-response-body.sse",
        "033-upstream-response-capture",
        "040-upstream-event",
        "050-downstream-event",
        "061-ollama-messages-stream-summary",
        "032-upstream-response-body.json",
        "051-downstream-response.json",
    ] {
        assert!(
            names.iter().any(|name| name.contains(expected)),
            "{expected} in {names:?}"
        );
    }
    for (name, text) in &files {
        assert!(!name.contains(SYNTHETIC_KEY), "{name}");
        assert!(!text.contains(SYNTHETIC_KEY), "{name}: {text}");
    }
    assert!(
        files
            .iter()
            .any(|(_, text)| text.contains("echo [redacted]")),
        "the captured text is kept, only the key is taken out"
    );
}

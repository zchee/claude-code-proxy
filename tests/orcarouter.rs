//! End-to-end tests of the real `claude-code-proxy` binary with OrcaRouter
//! pointed at a local loopback mock upstream and OAuth server. Every child
//! process starts from an empty environment (`env_clear()`).

use std::{
    collections::VecDeque,
    fs, io,
    net::{Ipv4Addr, SocketAddr},
    path::{Path, PathBuf},
    process::Stdio,
    sync::{Arc, Mutex},
    time::Duration,
};

use axum::{
    Router,
    body::{Body, Bytes, to_bytes},
    extract::{Request, State},
    http::{HeaderMap, HeaderValue, Method, StatusCode, header},
    response::{IntoResponse, Response},
};
use claude_code_proxy::providers::grok::translate::stream::SseDecoder;
use futures_util::stream;
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::{
    net::TcpListener,
    process::{Child, Command},
    task::JoinHandle,
    time::timeout,
};

#[path = "support/gemini_proxy_listener.rs"]
mod proxy_listener;

const TEST_TIMEOUT: Duration = Duration::from_secs(20);
const KEY: &str = "sk-orca-synthetic-test-key-0123456789abcdef";
const STREAM_FAILURE: &str = "OrcaRouter Messages stream is invalid";
const TURNED_OFF: &str = "OrcaRouter is turned off by CCP_ORCAROUTER_ENABLED or orcarouter.enabled in config.json; set CCP_ORCAROUTER_ENABLED=1 to turn it on";

const STREAM_FIXTURE: &str = concat!(
    "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_orca_e2e\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-opus-5\",\"content\":[],\"usage\":{\"input_tokens\":12,\"output_tokens\":0}}}\n\n",
    "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
    "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello from orca\"}}\n\n",
    "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
    "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":5}}\n\n",
    "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
);

#[derive(Clone, Debug)]
struct Arrival {
    method: Method,
    path: String,
    headers: HeaderMap,
    body: Bytes,
}

impl Arrival {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).expect("JSON body")
    }

    fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).and_then(|v| v.to_str().ok())
    }
}

#[derive(Clone)]
enum Action {
    Send(Bytes),
    Pause(Duration),
    Cut,
}

#[derive(Clone)]
struct Reply {
    status: StatusCode,
    headers: HeaderMap,
    actions: Vec<Action>,
}

impl Reply {
    fn sse(actions: impl IntoIterator<Item = Action>) -> Self {
        Self {
            status: StatusCode::OK,
            headers: HeaderMap::from_iter([(
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/event-stream"),
            )]),
            actions: actions.into_iter().collect(),
        }
    }

    fn sse_with_headers(
        extra: impl IntoIterator<Item = (header::HeaderName, &'static str)>,
        actions: impl IntoIterator<Item = Action>,
    ) -> Self {
        let mut headers = HeaderMap::from_iter([(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream"),
        )]);
        for (name, val) in extra {
            headers.insert(name, HeaderValue::from_static(val));
        }
        Self {
            status: StatusCode::OK,
            headers,
            actions: actions.into_iter().collect(),
        }
    }

    fn json(status: StatusCode, body: Value) -> Self {
        Self {
            status,
            headers: HeaderMap::from_iter([(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            )]),
            actions: vec![Action::Send(Bytes::from(body.to_string()))],
        }
    }

    fn redirect(status: StatusCode, location: &'static str) -> Self {
        Self {
            status,
            headers: HeaderMap::from_iter([(header::LOCATION, HeaderValue::from_static(location))]),
            actions: vec![],
        }
    }
}

fn frames(sse: &str) -> Vec<Action> {
    sse.split_inclusive("\n\n")
        .map(|chunk| Action::Send(Bytes::copy_from_slice(chunk.as_bytes())))
        .collect()
}

struct MockState {
    arrivals: Vec<Arrival>,
    models: Option<Reply>,
    messages: VecDeque<Reply>,
    device_code: VecDeque<Reply>,
    device_token: VecDeque<Reply>,
}

struct Upstream {
    origin: String,
    state: Arc<Mutex<MockState>>,
    task: JoinHandle<()>,
}

impl Drop for Upstream {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl Upstream {
    async fn start() -> Self {
        let state = Arc::new(Mutex::new(MockState {
            arrivals: Vec::new(),
            models: None,
            messages: VecDeque::new(),
            device_code: VecDeque::new(),
            device_token: VecDeque::new(),
        }));
        let shared = state.clone();
        let app = Router::new().fallback(
            move |State(st): State<Arc<Mutex<MockState>>>, req: Request| async move {
                let (parts, body) = req.into_parts();
                let body = to_bytes(body, usize::MAX).await.unwrap_or_default();
                let path = parts.uri.path().to_string();
                let arrival = Arrival {
                    method: parts.method,
                    path: path.clone(),
                    headers: parts.headers,
                    body,
                };
                let reply = {
                    let mut guard = st.lock().unwrap();
                    guard.arrivals.push(arrival);
                    match path.as_str() {
                        "/v1/models" => guard.models.clone(),
                        "/v1/messages" => guard.messages.pop_front(),
                        "/api/v1/auth/device/code" => guard.device_code.pop_front(),
                        "/api/v1/auth/device/token" => guard.device_token.pop_front(),
                        _ => {
                            return (StatusCode::NOT_FOUND, "unexpected path").into_response();
                        }
                    }
                    .unwrap_or_else(|| {
                        Reply::json(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            json!({"error": {"message": format!("no scripted reply for {path}")}}),
                        )
                    })
                };
                let actions = VecDeque::from(reply.actions);
                let stream = stream::unfold(actions, |mut actions| async move {
                    while let Some(next) = actions.pop_front() {
                        match next {
                            Action::Send(bytes) => return Some((Ok(bytes), actions)),
                            Action::Pause(duration) => tokio::time::sleep(duration).await,
                            Action::Cut => {
                                actions.clear();
                                return Some((
                                    Err(io::Error::new(io::ErrorKind::ConnectionReset, "cut")),
                                    actions,
                                ));
                            }
                        }
                    }
                    None
                });
                let mut resp = Response::new(Body::from_stream(stream));
                *resp.status_mut() = reply.status;
                *resp.headers_mut() = reply.headers;
                resp
            },
        );
        let app = app.with_state(shared);
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Self {
            origin,
            state,
            task,
        }
    }

    fn set_models(&self, reply: Reply) {
        self.state.lock().unwrap().models = Some(reply);
    }

    fn push_message(&self, reply: Reply) {
        self.state.lock().unwrap().messages.push_back(reply);
    }

    fn push_device_code(&self, reply: Reply) {
        self.state.lock().unwrap().device_code.push_back(reply);
    }

    fn push_device_token(&self, reply: Reply) {
        self.state.lock().unwrap().device_token.push_back(reply);
    }

    fn arrivals(&self) -> Vec<Arrival> {
        self.state.lock().unwrap().arrivals.clone()
    }
}

fn base_command(home: &TempDir, origin: &str) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_claude-code-proxy"));
    cmd.env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HOME", home.path())
        .env("USERPROFILE", home.path())
        .env("LOCALAPPDATA", home.path().join("state"))
        .env("XDG_STATE_HOME", home.path().join("state"))
        .env("CCP_CONFIG_DIR", home.path().join("config"))
        .env("CCP_BIND_ADDRESS", "127.0.0.1")
        .env("CCP_LMSTUDIO_ENABLED", "0")
        .env("CCP_VLLM_ENABLED", "0")
        .env("CCP_OLLAMA_ENABLED", "0")
        .env("CCP_ORCAROUTER_ENABLED", "1")
        .env("CCP_ORCAROUTER_BASE_URL", origin)
        .env("CCP_ORCAROUTER_OAUTH_HOST", origin)
        .stdin(Stdio::null())
        .kill_on_drop(true);
    cmd
}

struct CliOut {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

impl CliOut {
    fn text(&self) -> String {
        format!("{}{}", self.stdout, self.stderr)
    }
}

async fn run_cli(mut cmd: Command, args: &[&str]) -> CliOut {
    cmd.args(args);
    let out = timeout(TEST_TIMEOUT, cmd.output()).await.unwrap().unwrap();
    CliOut {
        code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

struct Proxy {
    _child: Child,
    addr: SocketAddr,
    client: reqwest::Client,
}

impl Proxy {
    async fn start(home: &TempDir, mut cmd: Command) -> Self {
        let state = home.path().join("state/claude-code-proxy");
        fs::create_dir_all(&state).unwrap();
        let stderr = home.path().join("proxy-stderr.log");
        let mut child = cmd
            .args(["serve", "--no-monitor", "--port", "0"])
            .stdout(Stdio::null())
            .stderr(fs::File::create(&stderr).unwrap())
            .spawn()
            .unwrap();
        let addr = proxy_listener::wait_for_listener(
            &mut child,
            &state.join("proxy.log"),
            &stderr,
            TEST_TIMEOUT,
        )
        .await
        .unwrap();
        let client = reqwest::ClientBuilder::new()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(TEST_TIMEOUT)
            .build()
            .unwrap();
        Self {
            _child: child,
            addr,
            client,
        }
    }

    async fn post(
        &self,
        path: &str,
        headers: &[(&str, &str)],
        body: &Value,
    ) -> (StatusCode, HeaderMap, Bytes) {
        let mut req = self.client.post(format!("http://{}{path}", self.addr));
        for (k, v) in headers {
            req = req.header(*k, *v);
        }
        let resp = req.json(body).send().await.unwrap();
        let status = resp.status();
        let hdrs = resp.headers().clone();
        let bytes = resp.bytes().await.unwrap();
        (status, hdrs, bytes)
    }

    async fn get(&self, path: &str) -> (StatusCode, Value) {
        let resp = self
            .client
            .get(format!("http://{}{path}", self.addr))
            .send()
            .await
            .unwrap();
        let status = resp.status();
        let body = resp.json::<Value>().await.unwrap();
        (status, body)
    }
}

fn msg_body(model: &str, stream: bool) -> Value {
    json!({
        "model": model,
        "max_tokens": 128,
        "stream": stream,
        "messages": [{"role": "user", "content": "hi"}]
    })
}

fn all_files_under(root: &Path) -> Vec<(PathBuf, String)> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else {
                out.push((
                    path.clone(),
                    String::from_utf8_lossy(&fs::read(&path).unwrap_or_default()).into_owned(),
                ));
            }
        }
    }
    out
}

fn assert_no_key(text: &str, where_at: &str) {
    for token in [KEY, &KEY[KEY.len() - 16..]] {
        assert!(!text.contains(token), "key leaked in {where_at}: {text}");
    }
}

#[tokio::test]
async fn turned_off_via_env_or_config_hides_provider_and_exits_two_on_auth() {
    let upstream = Upstream::start().await;
    let home = TempDir::new().unwrap();

    let mut off_env = base_command(&home, &upstream.origin);
    off_env
        .env("CCP_ORCAROUTER_ENABLED", "0")
        .env("CCP_ORCAROUTER_API_KEY", KEY);
    let models = run_cli(off_env, &["models"]).await;
    assert_eq!(models.code, Some(0));
    assert!(!models.stdout.contains("orcarouter:"), "{}", models.stdout);

    for action in ["login", "device", "status", "logout"] {
        let mut cmd = base_command(&home, &upstream.origin);
        cmd.env("CCP_ORCAROUTER_ENABLED", "0");
        let out = run_cli(cmd, &["orcarouter", "auth", action]).await;
        assert_eq!(out.code, Some(2), "{action}: {}", out.text());
        assert!(out.text().contains(TURNED_OFF), "{action}: {}", out.text());
    }

    let mut off_srv = base_command(&home, &upstream.origin);
    off_srv
        .env("CCP_ORCAROUTER_ENABLED", "0")
        .env("CCP_ORCAROUTER_API_KEY", KEY);
    let proxy = Proxy::start(&home, off_srv).await;
    let (status, _, bytes) = proxy
        .post("/v1/messages", &[], &msg_body("orcarouter/auto", false))
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let val: Value = serde_json::from_slice(&bytes).unwrap();
    assert!(
        val["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Unknown model")
    );
    assert!(upstream.arrivals().is_empty());

    // Also test config.json `orcarouter.enabled: false`.
    let config_dir = home.path().join("config");
    fs::create_dir_all(&config_dir).unwrap();
    fs::write(
        config_dir.join("config.json"),
        json!({"orcarouter": {"enabled": false, "apiKey": KEY}}).to_string(),
    )
    .unwrap();
    let mut cfg_off = Command::new(env!("CARGO_BIN_EXE_claude-code-proxy"));
    cfg_off
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HOME", home.path())
        .env("CCP_CONFIG_DIR", &config_dir)
        .env("CCP_LMSTUDIO_ENABLED", "0")
        .env("CCP_VLLM_ENABLED", "0")
        .env("CCP_OLLAMA_ENABLED", "0");
    let out = run_cli(cfg_off, &["orcarouter", "auth", "status"]).await;
    assert_eq!(out.code, Some(2));
    assert!(out.text().contains(TURNED_OFF));
}

#[tokio::test]
async fn keyless_and_invalid_settings_never_call_upstream_or_leak_secrets() {
    let upstream = Upstream::start().await;
    let home = TempDir::new().unwrap();

    let status = run_cli(
        base_command(&home, &upstream.origin),
        &["orcarouter", "auth", "status"],
    )
    .await;
    assert_eq!(status.code, Some(1), "{}", status.text());
    assert!(status.stdout.contains("Not authenticated"));
    assert!(
        status
            .stderr
            .contains("claude-code-proxy orcarouter auth login")
    );

    let models = run_cli(base_command(&home, &upstream.origin), &["models"]).await;
    assert_eq!(models.code, Some(0));
    assert!(
        models.stdout.contains("orcarouter: (no models)"),
        "{}",
        models.stdout
    );

    let proxy = Proxy::start(&home, base_command(&home, &upstream.origin)).await;
    let (st, _, bytes) = proxy
        .post("/v1/messages", &[], &msg_body("orcarouter/auto", false))
        .await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);
    assert!(String::from_utf8_lossy(&bytes).contains("claude-code-proxy orcarouter auth login"));

    let (ct_st, _, _) = proxy
        .post(
            "/v1/messages/count_tokens",
            &[],
            &msg_body("orcarouter/auto", false),
        )
        .await;
    assert_eq!(ct_st, StatusCode::OK);
    assert!(upstream.arrivals().is_empty());

    drop(proxy);
    // Invalid baseUrl (plain http non-loopback with userinfo) fails with 500 and exit 2 without echoing secret.
    let bad_url = "http://user:secret-password@api.orcarouter.ai";
    let bad_home = TempDir::new().unwrap();
    let mut bad_cli = base_command(&bad_home, &upstream.origin);
    bad_cli.env("CCP_ORCAROUTER_BASE_URL", bad_url);
    let out = run_cli(bad_cli, &["orcarouter", "auth", "status"]).await;
    assert_eq!(out.code, Some(2));
    assert!(
        out.text().contains("CCP_ORCAROUTER_BASE_URL"),
        "{}",
        out.text()
    );
    assert!(!out.text().contains("secret-password"));

    let mut bad_srv = base_command(&bad_home, &upstream.origin);
    bad_srv.env("CCP_ORCAROUTER_BASE_URL", bad_url);
    let bad_proxy = Proxy::start(&bad_home, bad_srv).await;
    let (bad_st, _, bad_bytes) = bad_proxy
        .post("/v1/messages", &[], &msg_body("orcarouter/auto", false))
        .await;
    assert_eq!(bad_st, StatusCode::INTERNAL_SERVER_ERROR);
    let body_text = String::from_utf8_lossy(&bad_bytes);
    assert!(body_text.contains("CCP_ORCAROUTER_BASE_URL"));
    assert!(!body_text.contains("secret-password"));
    assert!(upstream.arrivals().is_empty());
}

#[tokio::test]
async fn device_auth_persists_key_drives_models_and_messages_and_logout_clears() {
    let upstream = Upstream::start().await;
    let home = TempDir::new().unwrap();

    upstream.push_device_code(Reply::json(
        StatusCode::OK,
        json!({
            "device_code": "dev-code-1",
            "user_code": "WXYZ-1234",
            "verification_uri": format!("{}/device", upstream.origin),
            "interval": 1,
            "expires_in": 30
        }),
    ));
    upstream.push_device_token(Reply::json(
        StatusCode::OK,
        json!({"key": KEY, "user_id": "user-77", "scope": "api"}),
    ));

    let dev = run_cli(
        base_command(&home, &upstream.origin),
        &["orcarouter", "auth", "device"],
    )
    .await;
    assert_eq!(dev.code, Some(0), "{}", dev.text());
    assert!(dev.stdout.contains("User ID: user-77"));
    assert_no_key(&dev.text(), "device output");

    let status = run_cli(
        base_command(&home, &upstream.origin),
        &["orcarouter", "auth", "status"],
    )
    .await;
    assert_eq!(status.code, Some(0), "{}", status.text());
    assert!(status.stdout.contains("Authenticated: true"));
    assert!(status.stdout.contains("User ID: user-77"));
    assert_no_key(&status.text(), "status output");

    upstream.set_models(Reply::json(
        StatusCode::OK,
        json!({
            "object": "list",
            "data": [
                {"id": "orcarouter/auto", "supported_endpoint_types": ["openai", "anthropic"]},
                {"id": "orcarouter/fusion", "supported_endpoint_types": ["openai", "anthropic"]},
                {"id": "anthropic/claude-opus-5", "supported_endpoint_types": ["openai", "anthropic"]},
                {"id": "openai/gpt-image-1", "supported_endpoint_types": ["image-generation"]},
                {"id": "kling/kling-v3", "supported_endpoint_types": ["openai-video"]},
                {"id": "openai/text-embedding-3-small", "supported_endpoint_types": ["embeddings"]},
                {"id": "typesafe/jev-1.14", "supported_endpoint_types": ["systemone"]}
            ]
        }),
    ));
    upstream.push_message(Reply::sse_with_headers(
        [(
            header::HeaderName::from_static("x-orca-resolved-model"),
            "anthropic/claude-sonnet-4.6",
        )],
        frames(STREAM_FIXTURE),
    ));

    let proxy = Proxy::start(&home, base_command(&home, &upstream.origin)).await;
    let (st, models) = proxy.get("/v1/models").await;
    assert_eq!(st, StatusCode::OK);
    let orca_ids: Vec<&str> = models["data"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["id"].as_str())
        .filter(|id| id.starts_with("orcarouter/"))
        .collect();
    assert_eq!(
        orca_ids,
        [
            "orcarouter/anthropic/claude-opus-5",
            "orcarouter/auto",
            "orcarouter/fusion",
        ]
    );

    // Calling GET /v1/models again while cached uses cache (no extra /v1/models request).
    let model_reads_before_repeat = upstream
        .arrivals()
        .iter()
        .filter(|a| a.path == "/v1/models")
        .count();
    let (st2, _) = proxy.get("/v1/models").await;
    assert_eq!(st2, StatusCode::OK);
    let model_reads_after_repeat = upstream
        .arrivals()
        .iter()
        .filter(|a| a.path == "/v1/models")
        .count();
    assert_eq!(model_reads_after_repeat, model_reads_before_repeat);

    let (msg_st, _, msg_bytes) = proxy
        .post(
            "/v1/messages",
            &[("x-claude-code-session-id", "cc-sess-99")],
            &msg_body("orcarouter/auto[1m]", true),
        )
        .await;
    assert_eq!(msg_st, StatusCode::OK);
    let events = SseDecoder::default().push(&msg_bytes).unwrap();
    assert_eq!(
        events.last().and_then(|e| e.event.as_deref()),
        Some("message_stop")
    );

    let arrivals = upstream.arrivals();
    let device_codes: Vec<_> = arrivals
        .iter()
        .filter(|a| a.path == "/api/v1/auth/device/code")
        .collect();
    let device_tokens: Vec<_> = arrivals
        .iter()
        .filter(|a| a.path == "/api/v1/auth/device/token")
        .collect();
    let model_gets: Vec<_> = arrivals.iter().filter(|a| a.path == "/v1/models").collect();
    let message_posts: Vec<_> = arrivals
        .iter()
        .filter(|a| a.path == "/v1/messages")
        .collect();
    assert_eq!(device_codes.len(), 1);
    assert_eq!(device_codes[0].method, Method::POST);
    assert_eq!(device_tokens.len(), 1);
    assert_eq!(device_tokens[0].method, Method::POST);
    assert!(!model_gets.is_empty());
    assert!(model_gets.iter().all(|a| a.method == Method::GET));
    assert_eq!(message_posts.len(), 1);
    assert_eq!(message_posts[0].method, Method::POST);
    assert_eq!(
        message_posts[0].header("authorization"),
        Some(format!("Bearer {KEY}").as_str())
    );
    assert_eq!(
        message_posts[0].header("x-orcarouter-session-id"),
        Some("cc-sess-99")
    );
    assert_eq!(message_posts[0].json()["model"], "orcarouter/auto");

    // Logout removes auth.json and is idempotent.
    let logout1 = run_cli(
        base_command(&home, &upstream.origin),
        &["orcarouter", "auth", "logout"],
    )
    .await;
    assert_eq!(logout1.code, Some(0));
    let auth_path = home.path().join("config/orcarouter/auth.json");
    assert!(!auth_path.exists());
    let logout2 = run_cli(
        base_command(&home, &upstream.origin),
        &["orcarouter", "auth", "logout"],
    )
    .await;
    assert_eq!(logout2.code, Some(0));
}

#[tokio::test]
async fn messages_openai_routes_errors_and_capture_redaction() {
    let upstream = Upstream::start().await;
    let home = TempDir::new().unwrap();

    // 1. Buffered /v1/messages for vendor model.
    upstream.push_message(Reply::json(
        StatusCode::OK,
        json!({
            "id": "msg_buf",
            "type": "message",
            "role": "assistant",
            "model": "anthropic/claude-opus-5",
            "content": [{"type": "text", "text": "buffered ok"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 5, "output_tokens": 2}
        }),
    ));
    // 2. OpenAI /v1/chat/completions routed to orcarouter/*
    upstream.push_message(Reply::sse(frames(STREAM_FIXTURE)));
    // 3. OpenAI /v1/responses routed to orcarouter/*
    upstream.push_message(Reply::sse(frames(STREAM_FIXTURE)));
    // 4. Cut mid-stream -> emits OrcaRouter invalid stream error event
    upstream.push_message(Reply::sse(vec![
        Action::Send(Bytes::from(
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_cut\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-opus-5\",\"content\":[],\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}\n\n",
        )),
        Action::Pause(Duration::from_millis(200)),
        Action::Cut,
    ]));
    // 5. Upstream 401 containing key -> redacted + hint
    upstream.push_message(Reply::json(
        StatusCode::UNAUTHORIZED,
        json!({"error": {"message": format!("Invalid key {KEY}"), "type": "authentication_error"}}),
    ));
    // 6. Upstream 503 model_not_found -> hint
    upstream.push_message(Reply::json(
        StatusCode::SERVICE_UNAVAILABLE,
        json!({"error": {"message": "no channel", "type": "orcarouter_api_error", "code": "model_not_found"}}),
    ));
    // 7. Upstream 429 with metadata.retry_after_seconds -> Retry-After header
    upstream.push_message(Reply::json(
        StatusCode::TOO_MANY_REQUESTS,
        json!({
            "error": {
                "message": "rate limited",
                "type": "rate_limit_error",
                "code": "free_rate_limited",
                "metadata": {"reason": "err_free_rate", "retry_after_seconds": 41}
            }
        }),
    ));
    // 8. Redirect -> 502
    upstream.push_message(Reply::redirect(StatusCode::FOUND, "https://other.example/"));

    let mut srv = base_command(&home, &upstream.origin);
    srv.env("CCP_ORCAROUTER_API_KEY", KEY)
        .env("CCP_CODEX_RESPONSES_API", "1")
        .env("CCP_TRAFFIC_LOG", "1");
    let proxy = Proxy::start(&home, srv).await;

    // 1. Buffered /v1/messages
    let (st, _, bytes) = proxy
        .post(
            "/v1/messages",
            &[],
            &msg_body("orcarouter/anthropic/claude-opus-5", false),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let val: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(val["content"][0]["text"], "buffered ok");

    // 2. /v1/chat/completions
    let (st, _, bytes) = proxy
        .post(
            "/v1/chat/completions",
            &[],
            &json!({
                "model": "orcarouter/auto",
                "stream": false,
                "messages": [{"role": "user", "content": "hi"}]
            }),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{}", String::from_utf8_lossy(&bytes));
    let chat: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(chat["choices"][0]["message"]["content"], "hello from orca");

    // 3. /v1/responses
    let (st, _, bytes) = proxy
        .post(
            "/v1/responses",
            &[],
            &json!({
                "model": "orcarouter/auto",
                "stream": false,
                "input": "hi"
            }),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{}", String::from_utf8_lossy(&bytes));
    let resp: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(resp["output"][0]["content"][0]["text"], "hello from orca");

    // 4. Cut stream
    let (st, _, bytes) = proxy
        .post("/v1/messages", &[], &msg_body("orcarouter/auto", true))
        .await;
    assert_eq!(st, StatusCode::OK);
    assert!(String::from_utf8_lossy(&bytes).contains(STREAM_FAILURE));

    // 5. 401
    let (st, _, bytes) = proxy
        .post("/v1/messages", &[], &msg_body("orcarouter/auto", false))
        .await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);
    let text = String::from_utf8_lossy(&bytes);
    assert!(text.contains("CCP_ORCAROUTER_API_KEY"));
    assert_no_key(&text, "401 response");

    // 6. 503 model_not_found
    let (st, _, bytes) = proxy
        .post(
            "/v1/messages",
            &[],
            &msg_body("orcarouter/missing/model", false),
        )
        .await;
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
    assert!(String::from_utf8_lossy(&bytes).contains("claude-code-proxy models"));

    // 7. 429 metadata retry_after_seconds
    let (st, hdrs, _) = proxy
        .post("/v1/messages", &[], &msg_body("orcarouter/free", false))
        .await;
    assert_eq!(st, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(hdrs.get(header::RETRY_AFTER).unwrap(), "41");

    // 8. Redirect -> 502
    let (st, _, _) = proxy
        .post("/v1/messages", &[], &msg_body("orcarouter/auto", false))
        .await;
    assert_eq!(st, StatusCode::BAD_GATEWAY);

    // Check logs and traffic captures never contain the API key.
    let state_dir = home.path().join("state/claude-code-proxy");
    for (path, content) in all_files_under(&state_dir) {
        assert_no_key(&content, &path.display().to_string());
    }

    let reqs: Vec<_> = upstream
        .arrivals()
        .into_iter()
        .filter(|a| a.path == "/v1/messages")
        .collect();
    assert_eq!(reqs.len(), 8);
    assert_eq!(reqs[0].json()["model"], "anthropic/claude-opus-5");
    assert_eq!(reqs[1].json()["model"], "orcarouter/auto");
    assert_eq!(reqs[2].json()["model"], "orcarouter/auto");
}

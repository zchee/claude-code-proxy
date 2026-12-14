//! The real proxy binary, started from an empty environment, against a
//! scripted stand-in for Ollama Cloud on loopback that records every request
//! it receives.

use std::{
    collections::VecDeque,
    fs, io,
    net::{Ipv4Addr, SocketAddr},
    path::{Path, PathBuf},
    process::Stdio,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use axum::{
    Router,
    body::{Body, Bytes, to_bytes},
    extract::{Request, State},
    http::{HeaderMap, HeaderValue, Method, StatusCode, header},
    response::Response,
};
use futures_util::stream;
use serde_json::Value;
use tempfile::TempDir;
use tokio::{
    net::TcpListener,
    process::{Child, Command},
    task::JoinHandle,
    time::{sleep, timeout},
};

#[path = "gemini_proxy_listener.rs"]
mod proxy_listener;

/// How long one proxy start, CLI run or HTTP exchange may take.
pub(super) const TEST_TIMEOUT: Duration = Duration::from_secs(20);

/// The `/api/tags` body every stand-in answers with: one model that lists
/// `completion`, one without capabilities, and one that cannot answer a
/// Messages request.
pub(super) const TAGS: &str = r#"{"models":[{"name":"glm-5.3-flash","model":"glm-5.3-flash","capabilities":["completion","tools","thinking"]},{"name":"synthetic-embedding","model":"synthetic-embedding","capabilities":["embedding"]},{"name":"gemma4:31b","model":"gemma4:31b"}]}"#;

/// One step of a scripted upstream body.
#[derive(Clone)]
pub(super) enum Action {
    /// Hands these bytes to the connection as one chunk.
    Send(Bytes),
    /// Waits with the connection open.
    Pause(Duration),
    /// Records when it is reached: right after the previous chunk was handed
    /// to the connection.
    Mark,
    /// Breaks the connection without ending the body.
    Cut,
}

/// The answer to one request: status, content type and body script.
#[derive(Clone)]
pub(super) struct Reply {
    status: StatusCode,
    headers: HeaderMap,
    actions: Vec<Action>,
}

impl Reply {
    /// An answer with an explicit body script.
    pub(super) fn new(
        status: StatusCode,
        content_type: &'static str,
        actions: impl IntoIterator<Item = Action>,
    ) -> Self {
        Self {
            status,
            headers: HeaderMap::from_iter([(
                header::CONTENT_TYPE,
                HeaderValue::from_static(content_type),
            )]),
            actions: actions.into_iter().collect(),
        }
    }

    /// A 200 event stream.
    pub(super) fn sse(actions: impl IntoIterator<Item = Action>) -> Self {
        Self::new(StatusCode::OK, "text/event-stream", actions)
    }

    /// A whole JSON body.
    pub(super) fn json(status: StatusCode, body: impl Into<Bytes>) -> Self {
        Self::new(status, "application/json", [Action::Send(body.into())])
    }
}

/// Splits an event stream into one chunk per frame.
pub(super) fn frames(stream: &str) -> Vec<Action> {
    stream
        .split_inclusive("\n\n")
        .map(|frame| Action::Send(Bytes::copy_from_slice(frame.as_bytes())))
        .collect()
}

/// One request as the stand-in received it.
#[derive(Clone, Debug)]
pub(super) struct Arrival {
    pub(super) method: Method,
    pub(super) path: String,
    pub(super) query: Option<String>,
    pub(super) headers: HeaderMap,
    pub(super) body: Bytes,
}

impl Arrival {
    /// The body as JSON.
    pub(super) fn json(&self) -> Value {
        serde_json::from_slice(&self.body).expect("upstream request body is JSON")
    }

    /// A header as text, `None` when absent.
    pub(super) fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .get(name)
            .map(|value| value.to_str().expect("header is text"))
    }
}

/// Picks the reply to a Messages request from the request itself; `None`
/// answers 404.
type Responder = Box<dyn FnMut(&Arrival) -> Option<Reply> + Send>;

struct Script {
    messages: Responder,
    arrivals: Vec<Arrival>,
    marks: Vec<Instant>,
}

/// The stand-in for Ollama Cloud. `GET /api/tags` answers [`TAGS`];
/// `POST /v1/messages` answers what its responder picks; anything else, and
/// a Messages request the responder has no reply for, answers 404. Every
/// request is recorded first.
pub(super) struct Upstream {
    address: SocketAddr,
    script: Arc<Mutex<Script>>,
    task: JoinHandle<()>,
}

impl Upstream {
    /// Listens on a new loopback port and answers Messages requests with
    /// `messages`, one each, in order.
    pub(super) async fn start(messages: impl IntoIterator<Item = Reply>) -> Self {
        let mut queue: VecDeque<Reply> = messages.into_iter().collect();
        Self::respond(move |_| queue.pop_front()).await
    }

    /// Listens on a new loopback port and answers each Messages request with
    /// what `messages` picks for it.
    pub(super) async fn respond(
        messages: impl FnMut(&Arrival) -> Option<Reply> + Send + 'static,
    ) -> Self {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .await
            .expect("bind the upstream stand-in on loopback");
        let address = listener.local_addr().expect("upstream address");
        let script = Arc::new(Mutex::new(Script {
            messages: Box::new(messages),
            arrivals: Vec::new(),
            marks: Vec::new(),
        }));
        let app = Router::new().fallback(answer).with_state(script.clone());
        let task = tokio::spawn(async move {
            axum::serve(listener, app)
                .await
                .expect("serve the upstream stand-in");
        });
        Self {
            address,
            script,
            task,
        }
    }

    /// The base URL to configure: scheme, loopback address and port.
    pub(super) fn origin(&self) -> String {
        format!("http://{}", self.address)
    }

    /// The address alone, for building URLs the proxy must refuse.
    pub(super) fn address(&self) -> SocketAddr {
        self.address
    }

    /// Every request so far, in arrival order.
    pub(super) fn arrivals(&self) -> Vec<Arrival> {
        self.script
            .lock()
            .expect("upstream script")
            .arrivals
            .clone()
    }

    /// The requests so far to `path`.
    pub(super) fn arrivals_at(&self, path: &str) -> Vec<Arrival> {
        self.arrivals()
            .into_iter()
            .filter(|arrival| arrival.path == path)
            .collect()
    }

    /// When each [`Action::Mark`] was reached, in order.
    pub(super) fn marks(&self) -> Vec<Instant> {
        self.script.lock().expect("upstream script").marks.clone()
    }
}

impl Drop for Upstream {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn answer(State(script): State<Arc<Mutex<Script>>>, request: Request) -> Response {
    let (parts, body) = request.into_parts();
    let body = to_bytes(body, 16 * 1024 * 1024)
        .await
        .expect("read the upstream request body");
    let reply = {
        let mut guard = script.lock().expect("upstream script");
        let state = &mut *guard;
        state.arrivals.push(Arrival {
            method: parts.method.clone(),
            path: parts.uri.path().to_string(),
            query: parts.uri.query().map(str::to_string),
            headers: parts.headers,
            body,
        });
        match (parts.method, parts.uri.path()) {
            (Method::GET, "/api/tags") => Some(Reply::json(StatusCode::OK, TAGS)),
            (Method::POST, "/v1/messages") => {
                let arrival = state.arrivals.last().expect("just recorded");
                (state.messages)(arrival)
            }
            _ => None,
        }
    };
    let Some(reply) = reply else {
        return Response::builder()
            .status(StatusCode::NOT_FOUND)
            .body(Body::from("unexpected request to the upstream stand-in"))
            .expect("404 response");
    };
    let actions: VecDeque<Action> = reply.actions.into();
    let body = stream::unfold((actions, script), |(mut actions, script)| async move {
        while let Some(action) = actions.pop_front() {
            match action {
                Action::Send(bytes) => return Some((Ok(bytes), (actions, script))),
                Action::Pause(duration) => sleep(duration).await,
                Action::Mark => script
                    .lock()
                    .expect("upstream script")
                    .marks
                    .push(Instant::now()),
                Action::Cut => {
                    actions.clear();
                    let cut = io::Error::new(io::ErrorKind::ConnectionReset, "scripted cut");
                    return Some((Err(cut), (actions, script)));
                }
            }
        }
        None
    });
    let mut response = Response::new(Body::from_stream(body));
    *response.status_mut() = reply.status;
    *response.headers_mut() = reply.headers;
    response
}

/// The proxy binary with nothing inherited but `PATH`: its home, config,
/// state and logs under `home`, LM Studio off, and Ollama Cloud on at
/// `base_url`. No key is set; a test adds one, or not.
pub(super) fn command(home: &TempDir, base_url: &str) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_claude-code-proxy"));
    command
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HOME", home.path())
        .env("USERPROFILE", home.path())
        .env("LOCALAPPDATA", home.path().join("state"))
        .env("XDG_STATE_HOME", home.path().join("state"))
        .env("CCP_CONFIG_DIR", home.path().join("config"))
        .env("CCP_BIND_ADDRESS", "127.0.0.1")
        .env("CCP_LMSTUDIO_ENABLED", "0")
        .env("CCP_VLLM_ENABLED", "0")
        .env("CCP_ORCAROUTER_ENABLED", "0")
        .env("CCP_OLLAMA_ENABLED", "1")
        .env("CCP_OLLAMA_BASE_URL", base_url)
        .stdin(Stdio::null())
        .kill_on_drop(true);
    command
}

/// What a CLI run printed and how it ended.
pub(super) struct CliOutput {
    pub(super) code: Option<i32>,
    pub(super) stdout: String,
    pub(super) stderr: String,
}

impl CliOutput {
    /// Both streams, for messages and for checks that cover all output.
    pub(super) fn text(&self) -> String {
        format!("{}{}", self.stdout, self.stderr)
    }

    /// The `models` line of `provider`, if any.
    pub(super) fn line(&self, provider: &str) -> Option<&str> {
        let label = format!("{provider}:");
        self.stdout.lines().find(|line| line.starts_with(&label))
    }
}

/// Runs `command` with `args` to completion.
pub(super) async fn run(mut command: Command, args: &[&str]) -> CliOutput {
    let output = timeout(TEST_TIMEOUT, command.args(args).output())
        .await
        .unwrap_or_else(|_| panic!("{args:?} did not finish"))
        .expect("run the proxy binary");
    CliOutput {
        code: output.status.code(),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}

/// The proxy's state directory under `home`: its log and its captures.
pub(super) fn state_dir(home: &TempDir) -> PathBuf {
    home.path().join("state/claude-code-proxy")
}

/// The proxy's log: one JSON record per line.
pub(super) fn log_records(home: &TempDir) -> Vec<Value> {
    fs::read_to_string(state_dir(home).join("proxy.log"))
        .unwrap_or_default()
        .lines()
        .map(|line| serde_json::from_str(line).expect("proxy log lines are JSON"))
        .collect()
}

/// The text of every file under `root`, with its path; nothing when `root`
/// does not exist.
pub(super) fn files_under(root: &Path) -> Vec<(PathBuf, String)> {
    let mut dirs = vec![root.to_owned()];
    let mut files = Vec::new();
    while let Some(dir) = dirs.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries {
            let path = entry.expect("directory entry").path();
            if path.is_dir() {
                dirs.push(path);
            } else {
                let text =
                    String::from_utf8_lossy(&fs::read(&path).expect("read file")).into_owned();
                files.push((path, text));
            }
        }
    }
    files.sort();
    files
}

/// An answer from the proxy, with when its body ended.
pub(super) struct Answer {
    pub(super) status: StatusCode,
    pub(super) headers: HeaderMap,
    pub(super) body: Bytes,
    pub(super) ended: Instant,
}

impl Answer {
    /// The body as text.
    pub(super) fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    /// The body as JSON.
    pub(super) fn json(&self) -> Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|_| panic!("proxy answered JSON: {}", self.text()))
    }
}

/// A running `serve --no-monitor` on a port the system chose.
pub(super) struct Proxy {
    _child: Child,
    address: SocketAddr,
    client: reqwest::Client,
}

impl Proxy {
    /// Starts `command` as the server, with its stderr in
    /// `home/server-stderr.log`, and waits until it accepts connections.
    pub(super) async fn start(home: &TempDir, mut command: Command) -> Self {
        let stderr = home.path().join("server-stderr.log");
        let mut child = command
            .args(["serve", "--no-monitor", "--port", "0"])
            .stdout(Stdio::null())
            .stderr(fs::File::create(&stderr).expect("server stderr file"))
            .spawn()
            .expect("start the proxy");
        let address = proxy_listener::wait_for_listener(
            &mut child,
            &state_dir(home).join("proxy.log"),
            &stderr,
            TEST_TIMEOUT,
        )
        .await
        .expect("proxy listens");
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(TEST_TIMEOUT)
            .build()
            .expect("test client");
        Self {
            _child: child,
            address,
            client,
        }
    }

    /// `POST {path}` with `body` and the extra `headers`.
    pub(super) async fn post(&self, path: &str, headers: &[(&str, &str)], body: &Value) -> Answer {
        let mut request = self
            .client
            .post(format!("{}{path}", self.origin()))
            .json(body);
        for (name, value) in headers {
            request = request.header(*name, *value);
        }
        Self::read(request).await
    }

    /// `GET {path}`.
    pub(super) async fn get(&self, path: &str) -> Answer {
        Self::read(self.client.get(format!("{}{path}", self.origin()))).await
    }

    /// The base URL a client is given: scheme, loopback address and port.
    pub(super) fn origin(&self) -> String {
        format!("http://{}", self.address)
    }

    async fn read(request: reqwest::RequestBuilder) -> Answer {
        let response = request.send().await.expect("proxy answers");
        let status = response.status();
        let headers = response.headers().clone();
        let body = response.bytes().await.expect("read the proxy's body");
        Answer {
            status,
            headers,
            body,
            ended: Instant::now(),
        }
    }
}

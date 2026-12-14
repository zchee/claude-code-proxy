use std::{
    env,
    ffi::OsStr,
    fs,
    io::Read,
    net::Ipv4Addr,
    path::{Path, PathBuf},
    process::Stdio,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use axum::{
    Router,
    body::{Body, Bytes},
    extract::{OriginalUri, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::post,
};
use claude_code_proxy::{
    anthropic::sse::encode_sse_event, providers::grok::translate::stream::SseDecoder,
};
use futures_util::{StreamExt, stream};
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::{
    process::{Child, Command},
    task::JoinHandle,
    time::{sleep_until, timeout},
};

#[path = "gemini_proxy_listener.rs"]
mod proxy_listener;

pub(super) const MODEL: &str = "gemini/gemini-4-neon";
pub(super) const DONE: &str = "synthetic complete";
pub(super) const CALL_ID: &str = "synthetic_write";

/// Check the opt-in before resolving any executable or creating any resources.
pub(super) async fn gated(operation: impl AsyncFnOnce(PathBuf) -> Result<()>) -> Result<()> {
    if let Some(claude) = resolve_claude(
        env::var_os("CCP_GEMINI_CLIENT_CHECK").as_deref(),
        env::var_os("CCP_GEMINI_CLIENT_CHECK_CLAUDE")
            .as_deref()
            .map(Path::new),
        env::var_os("PATH").as_deref(),
    ) {
        operation(claude).await?;
    }
    Ok(())
}

/// Resolve an explicit file or the first executable on PATH that is not a shell wrapper.
pub(super) fn resolve_claude(
    gate: Option<&OsStr>,
    explicit: Option<&Path>,
    path: Option<&OsStr>,
) -> Option<PathBuf> {
    if gate != Some(OsStr::new("1")) {
        return None;
    }
    if let Some(path) = explicit {
        if !path.is_absolute() {
            eprintln!("skipping {path:?}: CCP_GEMINI_CLIENT_CHECK_CLAUDE must be absolute");
            return None;
        }
        return match resolve_candidate(path) {
            Ok(target) => Some(target),
            Err(reason) => {
                eprintln!("skipping {path:?}: {reason}");
                None
            }
        };
    }
    if let Some(path) = path {
        for dir in env::split_paths(path) {
            let candidate = dir.join(format!("claude{}", env::consts::EXE_SUFFIX));
            // Most PATH directories have no `claude` entry; report only actual candidates.
            if candidate
                .symlink_metadata()
                .is_err_and(|err| err.kind() == std::io::ErrorKind::NotFound)
            {
                continue;
            }
            match resolve_candidate(&candidate) {
                Ok(target) => return Some(target),
                Err(reason) => eprintln!("skipping {candidate:?}: {reason}"),
            }
        }
    }
    eprintln!("skipping Claude Code check: no eligible claude executable on PATH");
    None
}

fn resolve_candidate(candidate: &Path) -> Result<PathBuf> {
    let target = candidate.canonicalize()?;
    let meta = target.metadata()?;
    ensure!(meta.is_file(), "not a regular file");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        ensure!(meta.permissions().mode() & 0o111 != 0, "not executable");
    }
    let mut prefix = Vec::with_capacity(256);
    fs::File::open(&target)?
        .take(256)
        .read_to_end(&mut prefix)?;
    ensure!(
        !shell_shebang(&prefix),
        "shell launchers can override the loopback settings"
    );
    Ok(target)
}

fn shell_shebang(prefix: &[u8]) -> bool {
    let Some(line) = prefix
        .strip_prefix(b"#!")
        .and_then(|line| line.split(|&b| b == b'\n').next())
    else {
        return false;
    };
    let line = String::from_utf8_lossy(line);
    let mut words = line.split_ascii_whitespace();
    let Some(interpreter) = words.next().and_then(|word| Path::new(word).file_name()) else {
        return false;
    };
    let command = if interpreter == "env" {
        let mut skip_arg = false;
        words.find_map(|word| {
            if std::mem::take(&mut skip_arg) {
                return None;
            }
            if matches!(word, "-u" | "--unset" | "-C" | "--chdir") {
                skip_arg = true;
                return None;
            }
            let word = word.strip_prefix("--split-string=").unwrap_or(word);
            let word = word.trim_matches(['\'', '"']);
            (!word.starts_with('-') && !word.contains('='))
                .then(|| Path::new(word).file_name())
                .flatten()
        })
    } else {
        Some(interpreter)
    };
    matches!(
        command.and_then(OsStr::to_str),
        Some("sh" | "bash" | "zsh" | "dash" | "fish" | "ksh")
    )
}

/// Require a literal loopback IP and a plain HTTP origin; no DNS or redirects are needed.
pub(super) fn loopback_origin(origin: &str) -> Result<url::Url> {
    let url = url::Url::parse(origin)?;
    let loopback = match url.host() {
        Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
        Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
        _ => false,
    };
    ensure!(
        loopback
            && url.scheme() == "http"
            && url.username().is_empty()
            && url.password().is_none()
            && url.path() == "/"
            && url.query().is_none()
            && url.fragment().is_none(),
        "expected a plain HTTP loopback origin"
    );
    Ok(url)
}

/// Make a timed HTTP client that cannot use a proxy or follow a redirect.
pub(super) fn local_client() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(420))
        .build()?)
}

/// One response script. Event offsets are relative to the first poll of its body.
#[derive(Default)]
pub(super) struct Script {
    frames: Vec<(Duration, Bytes)>,
    elapsed: Duration,
}

impl Script {
    /// Wait before the next scripted frame.
    pub(super) fn delay(&mut self, duration: Duration) {
        self.elapsed += duration;
    }

    /// Emit a synthetic SSE frame at the current script offset.
    pub(super) fn event(&mut self, name: Option<&str>, data: &Value) {
        self.frames.push((
            self.elapsed,
            encode_sse_event(name, &data.to_string()).into(),
        ));
    }

    /// Emit an Interactions step with its start and stop back to back.
    pub(super) fn step(&mut self, index: usize, step: &Value) {
        self.step_start(index, step);
        self.step_stop(index);
    }

    /// Open an Interactions step.
    pub(super) fn step_start(&mut self, index: usize, step: &Value) {
        self.event(
            None,
            &json!({"event_type":"step.start","index":index,"step":step}),
        );
    }

    /// Close an Interactions step.
    pub(super) fn step_stop(&mut self, index: usize) {
        self.event(None, &json!({"event_type":"step.stop","index":index}));
    }

    /// Terminate an Interactions stream, with the streamed steps as the source of truth.
    pub(super) fn complete(&mut self, status: &str) {
        self.event(None, &json!({"event_type":"interaction.completed","interaction":{"status":status,"steps":[],"usage":{"total_input_tokens":5,"total_output_tokens":3}}}));
    }

    fn response(self, observation: Option<Arc<Mutex<Trace>>>) -> Response {
        let started = tokio::time::Instant::now();
        let last = self.frames.len().saturating_sub(1);
        let body =
            stream::iter(self.frames.into_iter().enumerate()).then(move |(index, (at, bytes))| {
                let observation = observation.clone();
                async move {
                    if !at.is_zero() {
                        sleep_until(started + at).await;
                    }
                    if index == last
                        && let Some(obs) = observation
                    {
                        obs.lock().expect("fixture trace").terminal_sent = Some(Instant::now());
                    }
                    Ok::<_, std::convert::Infallible>(bytes)
                }
            });
        (
            [(header::CONTENT_TYPE, "text/event-stream")],
            Body::from_stream(body),
        )
            .into_response()
    }
}

#[derive(Default)]
struct Trace {
    upstream: Vec<Value>,
    messages: Vec<Value>,
    downstream: Vec<(Instant, Value)>,
    terminal_sent: Option<Instant>,
}

struct FixtureState {
    evidence: PathBuf,
    target: Mutex<Option<url::Url>>,
    client: reqwest::Client,
    turns: Mutex<std::collections::VecDeque<Script>>,
    trace: Arc<Mutex<Trace>>,
}

/// Local upstream plus a transparent `/v1/messages` observer when a proxy is attached.
pub(super) struct Fixture {
    pub(super) origin: String,
    pub(super) evidence: PathBuf,
    state: Arc<FixtureState>,
    server: JoinHandle<()>,
}

impl Fixture {
    /// Listen before returning, so a client can connect without a readiness race.
    pub(super) async fn start(evidence: PathBuf, turns: Vec<Script>) -> Result<Self> {
        let listener = tokio::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await?;
        let origin = format!("http://{}", listener.local_addr()?);
        let state = Arc::new(FixtureState {
            evidence: evidence.clone(),
            target: Mutex::new(None),
            client: local_client()?,
            turns: Mutex::new(turns.into()),
            trace: Arc::default(),
        });
        let app = Router::new()
            .route("/v1beta/interactions", post(upstream))
            .route("/v1/messages", post(messages))
            .route(
                "/v1/messages/count_tokens",
                post(|| async { axum::Json(json!({"input_tokens":10})) }),
            )
            .layer(axum::extract::DefaultBodyLimit::max(8 * 1024 * 1024))
            .with_state(state.clone());
        let server = tokio::spawn(async move {
            axum::serve(listener, app)
                .await
                .expect("serve synthetic fixture");
        });
        Ok(Self {
            origin,
            evidence,
            state,
            server,
        })
    }

    /// Route Messages to the loopback proxy while continuing to serve Interactions independently.
    pub(super) fn attach_proxy(&self, origin: &str) -> Result<()> {
        *self.state.target.lock().expect("fixture target") = Some(loopback_origin(origin)?);
        Ok(())
    }

    /// Snapshot the recorded Interactions requests in arrival order.
    pub(super) fn upstream_requests(&self) -> Vec<Value> {
        self.state
            .trace
            .lock()
            .expect("fixture trace")
            .upstream
            .clone()
    }

    /// Snapshot the recorded Anthropic Messages requests in arrival order.
    pub(super) fn message_requests(&self) -> Vec<Value> {
        self.state
            .trace
            .lock()
            .expect("fixture trace")
            .messages
            .clone()
    }

    /// Snapshot the stream events observed before forwarding to the client.
    pub(super) fn downstream_events(&self) -> Vec<Value> {
        self.state
            .trace
            .lock()
            .expect("fixture trace")
            .downstream
            .iter()
            .map(|(_, v)| v.clone())
            .collect()
    }

    /// Derive the maximum inter-event gap and first response terminal-to-stop time.
    pub(super) fn buffered_metrics(&self) -> Result<(Duration, Duration)> {
        let trace = self.state.trace.lock().expect("fixture trace");
        let end = trace
            .downstream
            .iter()
            .position(|(_, v)| v["type"] == "message_stop")
            .context("no downstream message_stop")?;
        let terminal = trace.terminal_sent.context("no upstream terminal frame")?;
        let stop = trace.downstream[end]
            .0
            .checked_duration_since(terminal)
            .context("message_stop preceded the upstream terminal frame")?;
        let gap = trace.downstream[..=end]
            .windows(2)
            .map(|w| w[1].0.duration_since(w[0].0))
            .max()
            .context("too few downstream frames")?;
        Ok((gap, stop))
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.server.abort();
    }
}

fn record(evidence: &Path, kind: &str, records: &mut Vec<Value>, body: &Bytes) -> Result<()> {
    let index = records.len() + 1;
    fs::write(evidence.join(format!("{kind}-{index:03}.json")), body)?;
    records.push(serde_json::from_slice(body)?);
    Ok(())
}

fn scripted_response(state: &FixtureState, first_terminal: bool) -> Response {
    match state.turns.lock().expect("fixture turns").pop_front() {
        Some(script) => script.response(first_terminal.then(|| state.trace.clone())),
        None => (
            StatusCode::BAD_REQUEST,
            "unexpected extra synthetic request",
        )
            .into_response(),
    }
}

async fn upstream(State(state): State<Arc<FixtureState>>, body: Bytes) -> Response {
    let result = {
        let mut trace = state.trace.lock().expect("fixture trace");
        record(&state.evidence, "interactions", &mut trace.upstream, &body)
            .map(|()| trace.upstream.len() == 1)
    };
    match result {
        Ok(first) => scripted_response(&state, first),
        Err(err) => (StatusCode::BAD_REQUEST, err.to_string()).into_response(),
    }
}

async fn messages(
    State(state): State<Arc<FixtureState>>,
    OriginalUri(uri): OriginalUri,
    mut headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Err(err) = record(
        &state.evidence,
        "messages",
        &mut state.trace.lock().expect("fixture trace").messages,
        &body,
    ) {
        return (StatusCode::BAD_REQUEST, err.to_string()).into_response();
    }
    let origin = state.target.lock().expect("fixture target").clone();
    let Some(mut target) = origin else {
        return scripted_response(&state, false);
    };
    target.set_path(uri.path());
    target.set_query(uri.query());
    for name in [
        header::HOST,
        header::CONNECTION,
        header::CONTENT_LENGTH,
        header::TRANSFER_ENCODING,
    ] {
        headers.remove(name);
    }
    let res = match state
        .client
        .post(target)
        .headers(headers)
        .body(body)
        .send()
        .await
    {
        Ok(res) => res,
        Err(err) => return (StatusCode::BAD_GATEWAY, err.to_string()).into_response(),
    };
    let mut response = Response::builder().status(res.status());
    for (name, value) in res.headers() {
        if ![header::CONNECTION, header::TRANSFER_ENCODING].contains(name) {
            response = response.header(name, value);
        }
    }
    let is_sse = res
        .headers()
        .get(header::CONTENT_TYPE)
        .is_some_and(|value| value.as_bytes().starts_with(b"text/event-stream"));
    let mut decoder = SseDecoder::with_max_frame_bytes(8 * 1024 * 1024);
    let events = res.bytes_stream().map(move |bytes| {
        let bytes = bytes?;
        if is_sse {
            let events = decoder.push(&bytes)?;
            let mut trace = state.trace.lock().expect("fixture trace");
            for event in events {
                trace
                    .downstream
                    .push((Instant::now(), serde_json::from_str(&event.data)?));
            }
        }
        Ok::<_, anyhow::Error>(bytes)
    });
    response
        .body(Body::from_stream(events))
        .expect("forward proxy response")
}

/// Allocate a persistent record directory without mixing parallel or repeated runs.
pub(super) fn evidence(label: &str) -> Result<PathBuf> {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("gemini-client-check/requests");
    fs::create_dir_all(&root)?;
    let path = tempfile::Builder::new()
        .prefix(&format!("synthetic_{label}_"))
        .tempdir_in(root)?
        .keep();
    eprintln!("synthetic evidence: {}", path.display());
    Ok(path)
}

fn isolated_command(program: impl AsRef<OsStr>, home: &Path) -> Command {
    let mut child = Command::new(program);
    child
        .env_clear()
        .env("PATH", env::var_os("PATH").unwrap_or_default())
        .env("HOME", home)
        .current_dir(home)
        .stdin(Stdio::null())
        .kill_on_drop(true);
    child
}

/// Kill the local proxy automatically when the test completes or fails.
pub(super) struct Proxy {
    _child: Child,
    _home: TempDir,
}

impl Proxy {
    /// Start the real proxy against Interactions on the fixture's literal loopback address.
    pub(super) async fn start(fixture: &Fixture) -> Result<Self> {
        loopback_origin(&fixture.origin)?;
        let home = TempDir::new()?;
        let config = home.path().join("config");
        fs::create_dir(&config)?;
        let state = home.path().join("state");
        let stderr = fixture.evidence.join("proxy-stderr.log");
        let mut child = isolated_command(env!("CARGO_BIN_EXE_claude-code-proxy"), home.path())
            .args(["serve", "--no-monitor", "--port", "0"])
            .env("CCP_CONFIG_DIR", config)
            .env("USERPROFILE", home.path())
            .env("LOCALAPPDATA", &state)
            .env("XDG_STATE_HOME", &state)
            .env("CCP_BIND_ADDRESS", "127.0.0.1")
            .env("CCP_LMSTUDIO_ENABLED", "0")
            .env("CCP_VLLM_ENABLED", "0")
            .env("CCP_OLLAMA_ENABLED", "0")
            .env("CCP_ORCAROUTER_ENABLED", "0")
            .env(
                "CCP_GEMINI_API_KEY",
                "synthetic-gemini-key-0123456789abcdef",
            )
            .env("CCP_GEMINI_BASE_URL", &fixture.origin)
            .stdout(Stdio::null())
            .stderr(fs::File::create(&stderr)?)
            .spawn()?;
        let address = proxy_listener::wait_for_listener(
            &mut child,
            &state.join("claude-code-proxy/proxy.log"),
            &stderr,
            Duration::from_secs(10),
        )
        .await?;
        fixture.attach_proxy(&format!("http://{address}"))?;
        Ok(Self {
            _child: child,
            _home: home,
        })
    }
}

/// Isolated Claude Code home and session storage, shared only across an explicit resume.
pub(super) struct Claude {
    program: PathBuf,
    workspace: TempDir,
    home: TempDir,
    origin: String,
    watchdog_off: bool,
}

impl Claude {
    /// Prepare a fresh Claude Code workspace and record the installed CLI version.
    pub(super) async fn new(
        program: PathBuf,
        fixture: &Fixture,
        workspace: TempDir,
        watchdog_off: bool,
    ) -> Result<Self> {
        loopback_origin(&fixture.origin)?;
        let home = TempDir::new()?;
        fs::create_dir(home.path().join("config"))?;
        let client = Self {
            program,
            workspace,
            home,
            origin: fixture.origin.clone(),
            watchdog_off,
        };
        fs::write(
            fixture.evidence.join("claude-executable.txt"),
            client.program.as_os_str().as_encoded_bytes(),
        )?;
        let version = timeout(
            Duration::from_secs(15),
            client.command()?.arg("--version").output(),
        )
        .await
        .context("waiting for CLI version")??;
        fs::write(fixture.evidence.join("claude-version.txt"), &version.stdout)?;
        ensure!(
            version.status.success() && !version.stdout.is_empty(),
            "version check failed: {}",
            String::from_utf8_lossy(&version.stderr)
        );
        Ok(client)
    }

    fn command(&self) -> Result<Command> {
        loopback_origin(&self.origin)?;
        let mut cmd = isolated_command(&self.program, self.home.path());
        cmd.current_dir(self.workspace.path())
            .env("CLAUDE_CONFIG_DIR", self.home.path().join("config"))
            .env("ANTHROPIC_BASE_URL", &self.origin)
            .env("ANTHROPIC_API_KEY", "dummy")
            .env("DISABLE_AUTO_COMPACT", "1");
        if self.watchdog_off {
            cmd.env("CLAUDE_ENABLE_STREAM_WATCHDOG", "0");
        }
        Ok(cmd)
    }

    /// Run or resume a scripted print session, retaining CLI logs even on failure.
    pub(super) async fn print(
        &self,
        evidence: &Path,
        model: &str,
        session: &str,
        resume: bool,
    ) -> Result<()> {
        let run = if resume { "resume" } else { "print" };
        let debug = evidence.join(format!("{run}-debug.log"));
        let stdout = evidence.join(format!("{run}-stdout.json"));
        let stderr = evidence.join(format!("{run}-stderr.log"));
        let mut child = self
            .command()?
            .args([
                "-p",
                "--bare",
                "--strict-mcp-config",
                "--setting-sources",
                "",
                "--output-format",
                "json",
                "--model",
                model,
                "--tools",
                "Write",
                "--permission-mode",
                "acceptEdits",
                "--debug-file",
            ])
            .arg(&debug)
            .args([
                if resume { "--resume" } else { "--session-id" },
                session,
                "--",
                "Follow the synthetic fixture response and use the provided tool calls.",
            ])
            .stdout(fs::File::create(&stdout)?)
            .stderr(fs::File::create(&stderr)?)
            .spawn()?;
        let status = timeout(Duration::from_secs(400), child.wait())
            .await
            .with_context(|| {
                format!(
                    "CLI exceeded its local deadline; evidence: {}",
                    evidence.display()
                )
            })??;
        ensure!(
            status.success(),
            "CLI exited with {status}; evidence: {}",
            evidence.display()
        );
        let result: Value = serde_json::from_slice(&fs::read(&stdout)?)?;
        ensure!(
            result["is_error"] == false && result["result"] == DONE,
            "CLI did not finish the scripted turn; evidence: {}",
            evidence.display()
        );
        Ok(())
    }
}

/// Encode the exact envelope length used to construct a synthetic thought fixture.
pub(super) fn envelope(thought: &Value) -> String {
    use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
    use sha2::{Digest, Sha256};
    let bytes = format!(r#"{{"v":2,"model":"gemini-4-neon","step":{thought}}}"#);
    let hash = Sha256::digest(&bytes);
    format!(
        "ccp:gemini:v2:{}.{}",
        URL_SAFE_NO_PAD.encode(&bytes),
        URL_SAFE_NO_PAD.encode(&hash[..16])
    )
}

/// Build a signed thought and optionally target a boundary on the serialized envelope size.
pub(super) fn thought(envelope_bytes: Option<usize>) -> Value {
    let mut thought = json!({"type":"thought","signature":"synthetic_opaque","summary":[{"type":"text","text":"synthetic thought"}],"extra":{"fixture":true}});
    if let Some(target) = envelope_bytes {
        let base = envelope(&thought).len();
        thought["signature"] = Value::String(format!(
            "synthetic_opaque{}",
            "x".repeat((target - base) * 3 / 4)
        ));
        if envelope(&thought).len() > target {
            let signature = thought["signature"].as_str().expect("synthetic signature");
            thought["signature"] = Value::String(signature[..signature.len() - 1].to_owned());
        }
        assert!((target - 1..=target).contains(&envelope(&thought).len()));
    }
    thought
}

/// Construct a synthetic built-in tool request using a workspace-local path.
pub(super) fn write_call(id: &str, file: &Path, content: &str) -> Value {
    json!({"type":"function_call","id":id,"name":"Write","arguments":{"file_path":file,"content":content}})
}

/// Build a small Interactions success turn following the tool results.
pub(super) fn reply() -> Script {
    let mut script = Script::default();
    script.step(
        0,
        &json!({"type":"model_output","content":[{"type":"text","text":DONE}]}),
    );
    script.complete("completed");
    script
}

/// Build a direct Anthropic stream for isolation controls.
pub(super) fn anthropic_turn(model: &str, blocks: &[Value], stop: &str) -> Script {
    let mut script = Script::default();
    let mut emit = |event: &str, body: Value| script.event(Some(event), &body);
    emit(
        "message_start",
        json!({"type":"message_start","message":{"id":"msg_synthetic","type":"message","role":"assistant","model":model,"content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":1}}}),
    );
    for (index, value) in blocks.iter().enumerate() {
        let (start, deltas) = match value["type"].as_str() {
            Some("thinking") => (
                json!({"type":"thinking","thinking":"","signature":""}),
                vec![
                    json!({"type":"thinking_delta","thinking":value["thinking"]}),
                    json!({"type":"signature_delta","signature":value["signature"]}),
                ],
            ),
            Some("tool_use") => (
                json!({"type":"tool_use","id":value["id"],"name":value["name"],"input":{}}),
                vec![json!({"type":"input_json_delta","partial_json":value["input"].to_string()})],
            ),
            Some("text") => (
                json!({"type":"text","text":""}),
                vec![json!({"type":"text_delta","text":value["text"]})],
            ),
            _ => panic!("unknown synthetic Anthropic block: {value}"),
        };
        emit(
            "content_block_start",
            json!({"type":"content_block_start","index":index,"content_block":start}),
        );
        for delta in deltas {
            emit(
                "content_block_delta",
                json!({"type":"content_block_delta","index":index,"delta":delta}),
            );
        }
        emit(
            "content_block_stop",
            json!({"type":"content_block_stop","index":index}),
        );
    }
    emit(
        "message_delta",
        json!({"type":"message_delta","delta":{"stop_reason":stop,"stop_sequence":null},"usage":{"output_tokens":3}}),
    );
    emit("message_stop", json!({"type":"message_stop"}));
    script
}

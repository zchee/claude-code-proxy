//! Opt-in check with the installed Claude Code: `claude -p` talks to the
//! proxy binary, which forwards to a scripted Ollama Cloud stand-in on
//! loopback. Nothing runs unless `CCP_OLLAMA_CLIENT_CHECK=1` and
//! `CCP_OLLAMA_CLIENT_CHECK_CLAUDE` names the executable by absolute path.
//! PATH is never searched, because a launcher found there may set
//! variables of its own. Claude Code and the proxy both start from an empty
//! environment, so no real key or login reaches either.
//!
//! The streams that are cut record what Claude Code did, in `outcome.json`
//! of the directory each run prints; they assert only that the proxy
//! recorded the failure.

#![expect(
    clippy::duplicate_mod,
    reason = "both support modules load the server-listener helper, each as a private module of its own"
)]

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Stdio,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use axum::http::StatusCode;
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::{process::Command, time::timeout};

#[path = "support/ollama_binary.rs"]
#[expect(
    dead_code,
    reason = "this check uses the stand-in and the server, not the CLI helpers"
)]
mod binary;

#[path = "support/gemini_client_check.rs"]
#[expect(
    dead_code,
    reason = "only the executable check and the record directory are shared with the Gemini check"
)]
mod gemini_check;

use binary::{Action, Arrival, Proxy, Reply, Upstream, command, files_under, state_dir};

const KEY: &str = "Synthetic-Ollama-Key-5f3a9c0d7e1b4268";
const MODEL: &str = "ollama/glm-5.3-flash";
const DONE: &str = "synthetic complete";
const WRITTEN: &str = "hello";
const STREAM_FAILURE: &str = "Ollama Cloud Messages stream is invalid";
/// The README's Claude Code setting that turns off the retry without
/// `stream` after a stream fails.
const NO_FALLBACK: [(&str, &str); 1] = [("CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK", "1")];
/// Claude Code is stopped after this long, so a client that keeps retrying
/// still leaves a record before the test runner's own limit.
const CLIENT_DEADLINE: Duration = Duration::from_secs(100);

/// The Claude Code executable when the check is turned on.
fn claude() -> Option<PathBuf> {
    gemini_check::resolve_claude(
        env::var_os("CCP_OLLAMA_CLIENT_CHECK").as_deref(),
        env::var_os("CCP_OLLAMA_CLIENT_CHECK_CLAUDE")
            .as_deref()
            .map(Path::new),
        None,
    )
}

fn event(name: &str, data: &Value) -> String {
    format!("event: {name}\ndata: {data}\n\n")
}

/// The frames of one turn in the shape Ollama Cloud streams it: each block
/// whole in one delta, usage in `message_start` and `message_delta`.
fn turn(blocks: &[Value], stop: &str) -> Vec<String> {
    let mut frames = vec![event(
        "message_start",
        &json!({"type":"message_start","message":{"id":"msg_synthetic","type":"message","role":"assistant","model":"glm-5.3-flash","content":[],"usage":{"input_tokens":12,"output_tokens":0}}}),
    )];
    for (index, block) in blocks.iter().enumerate() {
        let (start, delta) = match block["type"].as_str() {
            Some("text") => (
                json!({"type":"text","text":""}),
                json!({"type":"text_delta","text":block["text"]}),
            ),
            Some("tool_use") => (
                json!({"type":"tool_use","id":block["id"],"name":block["name"],"input":{}}),
                json!({"type":"input_json_delta","partial_json":block["input"].to_string()}),
            ),
            other => panic!("no synthetic block of type {other:?}"),
        };
        frames.push(event(
            "content_block_start",
            &json!({"type":"content_block_start","index":index,"content_block":start}),
        ));
        frames.push(event(
            "content_block_delta",
            &json!({"type":"content_block_delta","index":index,"delta":delta}),
        ));
        frames.push(event(
            "content_block_stop",
            &json!({"type":"content_block_stop","index":index}),
        ));
    }
    frames.push(event(
        "message_delta",
        &json!({"type":"message_delta","delta":{"stop_reason":stop},"usage":{"input_tokens":12,"cache_read_input_tokens":0,"output_tokens":5}}),
    ));
    frames.push(event("message_stop", &json!({"type":"message_stop"})));
    frames
}

/// The same turn as one message, for a request without `stream`.
fn message(blocks: &[Value], stop: &str) -> Reply {
    Reply::json(
        StatusCode::OK,
        json!({"id":"msg_synthetic","type":"message","role":"assistant","model":"glm-5.3-flash","content":blocks,"stop_reason":stop,"usage":{"input_tokens":12,"cache_read_input_tokens":0,"output_tokens":5}}).to_string(),
    )
}

fn sent(frames: impl IntoIterator<Item = String>) -> Vec<Action> {
    frames
        .into_iter()
        .map(|frame| Action::Send(frame.into()))
        .collect()
}

/// Whether the request answers a tool call.
fn has_tool_result(body: &Value) -> bool {
    body["messages"]
        .as_array()
        .and_then(|messages| messages.last())
        .and_then(|last| last["content"].as_array())
        .is_some_and(|content| content.iter().any(|block| block["type"] == "tool_result"))
}

fn offers_write(body: &Value) -> bool {
    body["tools"]
        .as_array()
        .is_some_and(|tools| tools.iter().any(|tool| tool["name"] == "Write"))
}

/// What one Claude Code run did.
struct Run {
    code: Option<i32>,
    finished: bool,
    elapsed: Duration,
    stdout: String,
    stderr: String,
}

impl Run {
    fn result(&self) -> Value {
        serde_json::from_str(self.stdout.trim()).unwrap_or(Value::Null)
    }
}

/// Claude Code with nothing inherited but PATH: a fresh home and config
/// directory, the proxy as its API, the Ollama model for every tier, and
/// the variables in `client_env`.
fn claude_command(
    program: &Path,
    home: &Path,
    workspace: &Path,
    proxy: &str,
    client_env: &[(&str, &str)],
) -> Command {
    let mut command = Command::new(program);
    command
        .env_clear()
        .env("PATH", env::var_os("PATH").unwrap_or_default())
        .env("HOME", home)
        .env("TERM", "dumb")
        .env("CLAUDE_CONFIG_DIR", home.join("config"))
        .env("ANTHROPIC_BASE_URL", proxy)
        .env("ANTHROPIC_AUTH_TOKEN", "unused")
        .env("ANTHROPIC_MODEL", MODEL)
        .env("ANTHROPIC_SMALL_FAST_MODEL", MODEL)
        .env("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1")
        .envs(client_env.iter().copied())
        .current_dir(workspace)
        .stdin(Stdio::null())
        .kill_on_drop(true);
    command
}

/// Runs `claude -p` once against `proxy`, keeping its output and debug log
/// in `evidence`, and stops it at [`CLIENT_DEADLINE`].
async fn run_claude(
    program: &Path,
    evidence: &Path,
    workspace: &Path,
    proxy: &str,
    client_env: &[(&str, &str)],
) -> Result<Run> {
    let home = TempDir::new()?;
    fs::create_dir(home.path().join("config"))?;
    let version = timeout(
        Duration::from_secs(30),
        claude_command(program, home.path(), workspace, proxy, client_env)
            .arg("--version")
            .output(),
    )
    .await
    .context("waiting for the Claude Code version")??;
    fs::write(evidence.join("claude-version.txt"), &version.stdout)?;
    let stdout = evidence.join("claude-stdout.json");
    let stderr = evidence.join("claude-stderr.log");
    let started = Instant::now();
    let mut child = claude_command(program, home.path(), workspace, proxy, client_env)
        .args([
            "-p",
            "--output-format",
            "json",
            "--model",
            MODEL,
            "--strict-mcp-config",
            "--setting-sources",
            "",
            "--tools",
            "Write",
            "--permission-mode",
            "acceptEdits",
            "--debug-file",
        ])
        .arg(evidence.join("claude-debug.log"))
        .args([
            "--",
            "Create a file named hello.txt that contains the word hello, then say you are done.",
        ])
        .stdout(fs::File::create(&stdout)?)
        .stderr(fs::File::create(&stderr)?)
        .spawn()?;
    let (code, finished) = match timeout(CLIENT_DEADLINE, child.wait()).await {
        Ok(status) => (status?.code(), true),
        Err(_) => {
            child.kill().await?;
            (None, false)
        }
    };
    Ok(Run {
        code,
        finished,
        elapsed: started.elapsed(),
        stdout: fs::read_to_string(&stdout)?,
        stderr: fs::read_to_string(&stderr)?,
    })
}

/// Starts the stand-in with `responder`, the proxy with a synthetic key and
/// capture on, and Claude Code with `client_env` against the proxy; records
/// what happened in `outcome.json` and returns it with the proxy's monitor
/// snapshot.
async fn check(
    label: &str,
    program: &Path,
    workspace: &TempDir,
    client_env: &[(&str, &str)],
    responder: impl FnMut(&Arrival) -> Option<Reply> + Send + 'static,
) -> Result<(Run, Value, String)> {
    let evidence = gemini_check::evidence(label)?;
    let upstream = Upstream::respond(responder).await;
    let proxy_home = TempDir::new()?;
    let mut server = command(&proxy_home, &upstream.origin());
    server
        .env("CCP_OLLAMA_API_KEY", KEY)
        .env("CCP_TRAFFIC_LOG", "1");
    let proxy = Proxy::start(&proxy_home, server).await;
    let run = run_claude(
        program,
        &evidence,
        workspace.path(),
        &proxy.origin(),
        client_env,
    )
    .await?;
    let monitor = proxy.get("/monitor").await.text();
    let requests: Vec<Value> = upstream
        .arrivals_at("/v1/messages")
        .iter()
        .map(|arrival| {
            let body = arrival.json();
            json!({
                "model": body["model"],
                "stream": body["stream"],
                "answers_a_tool_call": has_tool_result(&body),
            })
        })
        .collect();
    let traffic = state_dir(&proxy_home).join("traffic");
    let captures: Vec<String> = files_under(&traffic)
        .into_iter()
        .map(|(path, _)| {
            path.strip_prefix(&traffic)
                .unwrap_or(&path)
                .display()
                .to_string()
        })
        .collect();
    let outcome = json!({
        "label": label,
        "client_env": client_env.iter().map(|(name, value)| format!("{name}={value}")).collect::<Vec<_>>(),
        "claude_version": fs::read_to_string(evidence.join("claude-version.txt"))?.trim(),
        "exit_code": run.code,
        "finished_within_deadline": run.finished,
        "elapsed_ms": run.elapsed.as_millis(),
        "result": run.result(),
        "stderr": run.stderr,
        "upstream_messages_requests": requests,
        "proxy_recorded_stream_failure": monitor.contains(STREAM_FAILURE),
        "capture_files": captures,
    });
    fs::write(
        evidence.join("outcome.json"),
        serde_json::to_vec_pretty(&outcome)?,
    )?;
    fs::write(evidence.join("monitor.json"), &monitor)?;
    fs::copy(
        state_dir(&proxy_home).join("proxy.log"),
        evidence.join("proxy.log"),
    )?;
    Ok((run, outcome, monitor))
}

#[tokio::test]
async fn claude_code_completes_a_tool_round_trip_through_the_proxy() -> Result<()> {
    let Some(program) = claude() else {
        return Ok(());
    };
    let workspace = TempDir::new()?;
    let file = workspace.path().join("hello.txt");
    let target = file.clone();
    let (run, outcome, monitor) = check(
        "ollama-tool-round-trip",
        &program,
        &workspace,
        &[],
        move |arrival| {
            let body = arrival.json();
            let (blocks, stop) = if offers_write(&body) && !has_tool_result(&body) {
                (
                    vec![
                        json!({"type":"tool_use","id":"call_synth001","name":"Write","input":{"file_path":target,"content":WRITTEN}}),
                    ],
                    "tool_use",
                )
            } else {
                (vec![json!({"type":"text","text":DONE})], "end_turn")
            };
            Some(if body["stream"] == true {
                Reply::sse(sent(turn(&blocks, stop)))
            } else {
                message(&blocks, stop)
            })
        },
    )
    .await?;
    ensure!(run.finished && run.code == Some(0), "{outcome:#}");
    ensure!(
        run.result()["is_error"] == false && run.result()["result"] == DONE,
        "{outcome:#}"
    );
    ensure!(fs::read_to_string(&file)? == WRITTEN, "{outcome:#}");
    ensure!(!monitor.contains(STREAM_FAILURE), "{monitor}");
    Ok(())
}

/// A text turn whose stream `cut` ends before `message_stop` is whole, sent
/// to Claude Code run with `client_env`; a request without `stream` gets
/// the same turn whole.
async fn cut_stream(
    label: &str,
    client_env: &[(&str, &str)],
    cut: fn(Vec<String>) -> String,
) -> Result<()> {
    let Some(program) = claude() else {
        return Ok(());
    };
    let workspace = TempDir::new()?;
    let text = vec![json!({"type":"text","text":DONE})];
    let (_, outcome, _) = check(label, &program, &workspace, client_env, move |arrival| {
        Some(if arrival.json()["stream"] == true {
            // The pause lets the bytes leave before the connection breaks.
            Reply::sse([
                Action::Send(cut(turn(&text, "end_turn")).into()),
                Action::Pause(Duration::from_millis(200)),
                Action::Cut,
            ])
        } else {
            message(&text, "end_turn")
        })
    })
    .await?;
    ensure!(
        outcome["proxy_recorded_stream_failure"] == true,
        "{outcome:#}"
    );
    Ok(())
}

/// The stream up to the middle of the `data:` line of its text delta.
fn cut_mid_line(frames: Vec<String>) -> String {
    let delta = frames
        .iter()
        .position(|frame| frame.starts_with("event: content_block_delta"))
        .expect("a delta frame");
    let mut sent: String = frames[..delta].concat();
    let frame = &frames[delta];
    let middle = frame.find(DONE).expect("the text in the delta") + 4;
    sent.push_str(&frame[..middle]);
    sent
}

/// The whole stream but the line break and empty line that end
/// `message_stop`.
fn cut_after_message_stop_data(frames: Vec<String>) -> String {
    frames
        .concat()
        .strip_suffix("\n\n")
        .expect("the last frame ends in a line break and an empty line")
        .to_string()
}

#[tokio::test]
async fn a_stream_cut_in_the_middle_of_a_line_is_recorded() -> Result<()> {
    cut_stream("ollama-cut-mid-line", &[], cut_mid_line).await
}

#[tokio::test]
async fn a_stream_cut_after_the_data_line_of_message_stop_is_recorded() -> Result<()> {
    cut_stream(
        "ollama-cut-after-message-stop-data",
        &[],
        cut_after_message_stop_data,
    )
    .await
}

#[tokio::test]
async fn a_stream_cut_in_the_middle_of_a_line_is_recorded_without_the_fallback() -> Result<()> {
    cut_stream(
        "ollama-cut-mid-line-no-fallback",
        &NO_FALLBACK,
        cut_mid_line,
    )
    .await
}

#[tokio::test]
async fn a_stream_cut_after_the_data_line_of_message_stop_is_recorded_without_the_fallback()
-> Result<()> {
    cut_stream(
        "ollama-cut-after-message-stop-data-no-fallback",
        &NO_FALLBACK,
        cut_after_message_stop_data,
    )
    .await
}

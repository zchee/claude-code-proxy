use std::{
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use claude_code_proxy::providers::grok::translate::stream::SseDecoder;
use serde_json::{Value, json};
use uuid::Uuid;

#[path = "support/google_ai_client_check.rs"]
mod support;

use support::{
    CALL_ID, Claude, DONE, Fixture, MODEL, Proxy, Script, anthropic_turn, envelope, evidence,
    gated, local_client, loopback_origin, reply, resolve_claude, thought, write_call,
};

const WRITE_BYTES: usize = 512 * 1024;
const DELTA_BYTES: usize = 32 * 1024;
const TOOL_TEXT: &str = "synthetic write";

fn tool_turn(thought: &Value, call: &Value) -> Script {
    let mut script = Script::default();
    script.step(0, thought);
    script.step(1, call);
    script.complete("requires_action");
    script
}

fn assert_round_trip(fixture: &Fixture, sent: &Value, followups: usize) -> Result<()> {
    let messages = fixture.message_requests();
    let upstream = fixture.upstream_requests();
    assert_eq!(
        messages.len(),
        1 + followups,
        "unexpected Anthropic request count"
    );
    assert_eq!(
        upstream.len(),
        messages.len(),
        "a request was retried or did not reach Interactions"
    );
    let events = fixture.downstream_events();
    let start = events.first().context("no Anthropic events")?;
    assert_eq!(start["type"], "message_start");
    assert_eq!(
        start["message"]["model"], messages[0]["model"],
        "the proxy must echo the client's wire model exactly"
    );
    let signature = events
        .iter()
        .find(|v| v["delta"]["type"] == "signature_delta")
        .context("missing signature_delta")?;
    assert_eq!(signature["index"], 0);
    assert_eq!(signature["delta"]["signature"], envelope(sent));
    for (request, translated) in messages[1..].iter().zip(&upstream[1..]) {
        let blocks = assistant_tool_blocks(request, CALL_ID)?;
        assert_eq!(blocks[0]["type"], "thinking");
        assert_eq!(
            blocks[0]["signature"], signature["delta"]["signature"],
            "Claude Code changed the envelope"
        );
        assert_eq!(
            blocks[1]["id"], CALL_ID,
            "thinking moved relative to the tool call"
        );
        let steps = translated["input"]
            .as_array()
            .context("missing Interactions input")?;
        let call_index = steps
            .iter()
            .position(|step| step["type"] == "function_call" && step["id"] == CALL_ID)
            .context("missing replayed function_call")?;
        let previous = call_index.checked_sub(1).and_then(|i| steps.get(i));
        assert_eq!(
            previous,
            Some(sent),
            "the proxy must restore the original thought before the tool call"
        );
    }
    Ok(())
}

fn assistant_tool_blocks<'a>(request: &'a Value, id: &str) -> Result<&'a [Value]> {
    request["messages"]
        .as_array()
        .context("missing request messages")?
        .iter()
        .filter(|message| message["role"] == "assistant")
        .filter_map(|message| message["content"].as_array())
        .find(|content| {
            content
                .iter()
                .any(|block| block["type"] == "tool_use" && block["id"] == id)
        })
        .map(Vec::as_slice)
        .context("missing assistant message with the scripted tool call")
}

async fn round_trip(
    program: PathBuf,
    model: &str,
    size: Option<usize>,
    resume: bool,
    watchdog_off: bool,
) -> Result<()> {
    let label = format!(
        "round-trip_{}_{}_{}",
        size.unwrap_or_default(),
        if resume {
            "resume"
        } else if model.ends_with("[1m]") {
            "1m"
        } else {
            "print"
        },
        if watchdog_off { "off" } else { "default" }
    );
    let sent = thought(size);
    let evidence = evidence(&label)?;
    let workspace = tempfile::tempdir()?;
    let file = workspace.path().join("synthetic_write.txt");
    let mut turns = vec![
        tool_turn(&sent, &write_call(CALL_ID, &file, TOOL_TEXT)),
        reply(),
    ];
    if resume {
        turns.push(reply());
    }
    let fixture = Fixture::start(evidence, turns).await?;
    let _proxy = Proxy::start(&fixture).await?;
    let cli = Claude::new(program, &fixture, workspace, watchdog_off).await?;
    let session = Uuid::new_v4().to_string();
    cli.print(&fixture.evidence, model, &session, false).await?;
    assert_eq!(fs::read(file)?, TOOL_TEXT.as_bytes());
    if resume {
        cli.print(&fixture.evidence, model, &session, true).await?;
    }
    let wire_model = &fixture.message_requests()[0]["model"];
    assert!(
        wire_model == model || (model.ends_with("[1m]") && wire_model == MODEL),
        "unexpected CLI wire model: {wire_model}"
    );
    assert_round_trip(&fixture, &sent, if resume { 2 } else { 1 })
}

#[tokio::test]
async fn signature_round_trips_through_claude_code() -> Result<()> {
    gated(async |program| {
        round_trip(program.clone(), MODEL, None, false, false).await?;
        round_trip(program, &format!("{MODEL}[1m]"), None, false, false).await
    })
    .await
}

#[tokio::test]
async fn signature_survives_resume() -> Result<()> {
    gated(async |program| round_trip(program, MODEL, None, true, false).await).await
}

#[tokio::test]
async fn large_envelope_round_trips() -> Result<()> {
    gated(async |program: PathBuf| {
        for size in [4 * 1024, 64 * 1024, 256 * 1024, 1024 * 1024] {
            for watchdog_off in [false, true] {
                round_trip(program.clone(), MODEL, Some(size), true, watchdog_off).await?;
            }
        }
        Ok(())
    })
    .await
}

async fn direct_control(program: PathBuf, trailing: bool) -> Result<()> {
    let label = if trailing {
        "trailing-thinking"
    } else {
        "mismatched-model"
    };
    let signature = envelope(&thought(None));
    let workspace = tempfile::tempdir()?;
    let tool = write_call(
        CALL_ID,
        &workspace.path().join("synthetic_write.txt"),
        TOOL_TEXT,
    );
    let mut blocks = vec![
        json!({"type":"thinking","thinking":"synthetic first thought","signature":signature}),
        json!({"type":"tool_use","id":CALL_ID,"name":"Write","input":tool["arguments"]}),
    ];
    if trailing {
        blocks.push(json!({"type":"thinking","thinking":"synthetic trailing thought","signature":envelope(&json!({"type":"thought","signature":"synthetic_tail"}))}));
    }
    let response_model = if trailing { MODEL } else { "claude-sonnet-4-6" };
    let fixture = Fixture::start(
        evidence(label)?,
        vec![
            anthropic_turn(response_model, &blocks, "tool_use"),
            anthropic_turn(MODEL, &[json!({"type":"text","text":DONE})], "end_turn"),
        ],
    )
    .await?;
    let cli = Claude::new(program, &fixture, workspace, false).await?;
    cli.print(&fixture.evidence, MODEL, &Uuid::new_v4().to_string(), false)
        .await?;
    let requests = fixture.message_requests();
    assert_eq!(
        requests.len(),
        2,
        "the local Anthropic control must reach a second request"
    );
    assert_eq!(requests[0]["model"], MODEL);
    let returned = assistant_tool_blocks(&requests[1], CALL_ID)?;
    if trailing {
        fs::write(
            fixture.evidence.join("trailing-thinking.json"),
            serde_json::to_vec_pretty(&json!({
                "trailing_thinking_kept": returned.iter().any(|b| b["signature"] == blocks[2]["signature"]),
                "assistant_blocks": returned,
            }))?,
        )?;
    } else {
        assert!(
            !returned
                .iter()
                .any(|b| b["type"] == "thinking" || b["type"] == "redacted_thinking"),
            "foreign thinking remained in the replayed assistant message"
        );
    }
    Ok(())
}

#[tokio::test]
async fn mismatched_model_drops_thinking() -> Result<()> {
    gated(async |program| direct_control(program, false).await).await
}

#[tokio::test]
async fn trailing_thinking_is_recorded() -> Result<()> {
    gated(async |program| direct_control(program, true).await).await
}

#[derive(Clone, Copy)]
enum Timing {
    Fast,
    Slow,
    LateStart,
}

impl Timing {
    fn label(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Slow => "slow_330s",
            Self::LateStart => "late_start",
        }
    }
}

fn paced_arguments(
    script: &mut Script,
    index: usize,
    file: &Path,
    content: &str,
    interval: Duration,
) {
    let file = json!(file);
    let num_chunks = content.len().div_ceil(DELTA_BYTES);
    assert!(
        content.is_ascii() && num_chunks > 0,
        "synthetic argument payload must be nonempty ASCII"
    );
    for (i, chunk) in content.as_bytes().chunks(DELTA_BYTES).enumerate() {
        script.delay(interval);
        let mut fragment =
            serde_json::to_string(std::str::from_utf8(chunk).expect("ASCII payload"))
                .expect("serialize synthetic fragment");
        fragment.pop();
        fragment.remove(0);
        if i == 0 {
            fragment.insert_str(0, &format!(r#"{{"file_path":{file},"content":""#));
        }
        if i == num_chunks - 1 {
            fragment.push_str("\"}");
        }
        script.event(None, &json!({"event_type":"step.delta","index":index,"delta":{"type":"arguments_delta","arguments":fragment}}));
    }
}

async fn buffered(program: PathBuf, timing: Timing, watchdog_off: bool) -> Result<()> {
    // Five independent sessions. Poll them together so the 330-second fixture needs one wall-clock window.
    let runs = (1..=5).map(|run| buffered_once(program.clone(), timing, watchdog_off, run));
    let results = futures_util::future::join_all(runs).await;
    let mut maxima = (Duration::ZERO, Duration::ZERO);
    for run in results {
        let (gap, stop) = run?;
        maxima.0 = maxima.0.max(gap);
        maxima.1 = maxima.1.max(stop);
    }
    assert!(
        maxima.0 <= Duration::from_secs(15),
        "maximum Anthropic event gap: {:?}",
        maxima.0
    );
    assert!(
        maxima.1 <= Duration::from_millis(200),
        "maximum terminal-to-message_stop: {:?}",
        maxima.1
    );
    Ok(())
}

async fn buffered_once(
    program: PathBuf,
    timing: Timing,
    watchdog_off: bool,
    run: usize,
) -> Result<(Duration, Duration)> {
    let output = evidence(&format!(
        "buffered_{}_{}_{run}",
        timing.label(),
        if watchdog_off { "off" } else { "default" }
    ))?;
    let workspace = tempfile::tempdir()?;
    let payload = "0123456789abcdef".repeat(WRITE_BYTES / 16);
    let mut script = Script::default();
    if matches!(timing, Timing::LateStart) {
        // Default provider start deadline: 300 seconds, with the first step at 290.
        script.delay(Duration::from_secs(290));
    }
    let sent = thought(None);
    script.step(0, &sent);
    let large = workspace.path().join("synthetic_large.txt");
    script.step_start(
        1,
        &json!({"type":"function_call","id":CALL_ID,"name":"Write"}),
    );
    let interval = Duration::from_secs(1);
    if matches!(timing, Timing::Slow) {
        // Keep the upstream active without completing the buffered tool call.
        let argument_duration = interval * u32::try_from(WRITE_BYTES / DELTA_BYTES)?;
        let mut wait = Duration::from_secs(330) - argument_duration;
        while !wait.is_zero() {
            let next = wait.min(Duration::from_secs(30));
            script.delay(next);
            script.event(None, &json!({"event_type":"interaction.status_update","interaction_id":"synthetic_interaction","status":"in_progress"}));
            wait -= next;
        }
    }
    paced_arguments(&mut script, 1, &large, &payload, interval);
    script.step_stop(1);
    let small = [
        (
            "synthetic_small_1",
            workspace.path().join("synthetic_small_1.txt"),
            "one",
        ),
        (
            "synthetic_small_2",
            workspace.path().join("synthetic_small_2.txt"),
            "two",
        ),
    ];
    for (i, (id, file, content)) in small.iter().enumerate() {
        script.step_start(i + 2, &write_call(id, file, content));
    }
    script.step_stop(2);
    script.step_stop(3);
    script.complete("requires_action");
    let fixture = Fixture::start(output, vec![script, reply()]).await?;
    let _proxy = Proxy::start(&fixture).await?;
    let cli = Claude::new(program, &fixture, workspace, watchdog_off).await?;
    cli.print(&fixture.evidence, MODEL, &Uuid::new_v4().to_string(), false)
        .await?;
    let metrics = fixture.buffered_metrics()?;
    let debug = fs::read_to_string(fixture.evidence.join("print-debug.log"))?;
    assert!(
        !debug.is_empty(),
        "Claude Code did not produce a debug trace"
    );
    let warnings = debug
        .lines()
        .filter(|line| {
            line.contains("cli_streaming_idle_warning") || line.contains("Streaming idle warning:")
        })
        .count();
    let timeouts = debug
        .lines()
        .filter(|line| {
            line.contains("cli_streaming_idle_timeout") || line.contains("Streaming idle timeout:")
        })
        .count();
    let upstream = fixture.upstream_requests();
    let arrivals = upstream
        .iter()
        .filter(|body| {
            !body["input"]
                .as_array()
                .is_some_and(|steps| steps.iter().any(|s| s["type"] == "function_result"))
        })
        .count();
    fs::write(
        fixture.evidence.join("timing.json"),
        serde_json::to_vec_pretty(&json!({
            "max_event_gap_ms": metrics.0.as_secs_f64() * 1000.0,
            "terminal_to_message_stop_ms": metrics.1.as_secs_f64() * 1000.0,
            "watchdog_warnings": warnings, "watchdog_timeouts": timeouts,
            "initial_upstream_arrivals": arrivals,
        }))?,
    )?;
    assert!(
        fs::read(large)? == payload.as_bytes(),
        "large Write output differs byte-for-byte"
    );
    for (_, file, data) in &small {
        assert_eq!(fs::read(file)?, data.as_bytes());
    }
    assert_round_trip(&fixture, &sent, 1)?;
    let steps = upstream[1]["input"]
        .as_array()
        .context("missing second request input")?;
    let results: Vec<_> = steps
        .iter()
        .filter(|s| s["type"] == "function_result" && s["is_error"] == false)
        .map(|s| &s["call_id"])
        .collect();
    assert_eq!(results.len(), 3, "not all three tools succeeded");
    for id in [CALL_ID, small[0].0, small[1].0] {
        assert!(
            results.iter().any(|v| **v == id),
            "tool was not executed: {id}"
        );
    }
    if !watchdog_off {
        assert_eq!((warnings, timeouts), (0, 0));
    }
    if matches!(timing, Timing::LateStart) {
        assert_eq!(
            arrivals, 1,
            "the initial request reached upstream more than once"
        );
    }
    Ok(metrics)
}

#[tokio::test]
async fn buffered_tool_turn_fast_watchdog_default() -> Result<()> {
    gated(async |program| buffered(program, Timing::Fast, false).await).await
}

#[tokio::test]
async fn buffered_tool_turn_fast_watchdog_off() -> Result<()> {
    gated(async |program| buffered(program, Timing::Fast, true).await).await
}

#[tokio::test]
async fn buffered_tool_turn_slow_330s_watchdog_default() -> Result<()> {
    gated(async |program| buffered(program, Timing::Slow, false).await).await
}

#[tokio::test]
async fn buffered_tool_turn_slow_330s_watchdog_off() -> Result<()> {
    gated(async |program| buffered(program, Timing::Slow, true).await).await
}

#[tokio::test]
async fn buffered_tool_turn_late_start_watchdog_default() -> Result<()> {
    gated(async |program| buffered(program, Timing::LateStart, false).await).await
}

#[tokio::test]
async fn buffered_tool_turn_late_start_watchdog_off() -> Result<()> {
    gated(async |program| buffered(program, Timing::LateStart, true).await).await
}

#[test]
fn loopback_gate_rejects_remote_urls_and_requires_explicit_opt_in() {
    use std::ffi::OsStr;

    assert!(loopback_origin("http://127.0.0.1:1234").is_ok());
    assert!(loopback_origin("http://[::1]:1234").is_ok());
    for origin in [
        "http://192.0.2.1:1234",
        "https://example.invalid",
        "http://localhost",
        "http://127.0.0.1@example.invalid",
        "http://user:pass@127.0.0.1",
    ] {
        assert!(loopback_origin(origin).is_err(), "accepted {origin}");
    }
    assert_eq!(resolve_claude(None, None, Some(OsStr::new("/bin"))), None);
    assert_eq!(
        resolve_claude(Some(OsStr::new("0")), None, Some(OsStr::new("/bin"))),
        None
    );
    assert_eq!(resolve_claude(Some(OsStr::new("1")), None, None), None);
}

#[cfg(unix)]
#[test]
fn launcher_resolution_skips_shell_shebangs_and_follows_symlinks() -> Result<()> {
    use std::{
        env,
        ffi::OsStr,
        os::unix::fs::{PermissionsExt, symlink},
    };

    let paths = tempfile::tempdir()?;
    let paths = paths.path().canonicalize()?;
    for (label, contents, accepted) in [
        ("sh", b"#!/bin/sh\n".as_slice(), false),
        ("bash", b"#!/bin/bash\n", false),
        ("zsh", b"#!/usr/bin/env zsh\n", false),
        ("dash", b"#!/usr/bin/env -S dash -e\n", false),
        ("fish", b"#!/usr/bin/env --split-string=fish\n", false),
        ("ksh", b"#!/usr/bin/env -S -u VAR ksh\n", false),
        ("node", b"#!/usr/bin/env node\n", true),
        ("binary", b"\x7fELF", true),
    ] {
        let direct = paths.join(label);
        let link = paths.join(format!("{label}-link"));
        fs::create_dir(&direct)?;
        fs::create_dir(&link)?;
        let candidate = direct.join("claude");
        fs::write(&candidate, contents)?;
        fs::set_permissions(&candidate, fs::Permissions::from_mode(0o755))?;
        let alias = link.join("claude");
        symlink(&candidate, &alias)?;
        let path = env::join_paths([&link, &direct])?;
        let enabled = Some(OsStr::new("1"));
        for explicit in [&candidate, &alias] {
            assert_eq!(
                resolve_claude(enabled, Some(explicit), Some(&path)),
                accepted.then(|| candidate.clone()),
                "explicit {label}: {explicit:?}"
            );
        }
        assert_eq!(
            resolve_claude(enabled, None, Some(&path)),
            accepted.then_some(candidate),
            "{label} through a symlink"
        );
        let path = env::join_paths([&direct])?;
        assert_eq!(
            resolve_claude(Some(OsStr::new("1")), None, Some(&path)),
            accepted.then(|| direct.join("claude")),
            "{label} without a symlink"
        );
    }
    let path = env::join_paths([
        paths.join("sh-link"),
        paths.join("node-link"),
        paths.join("binary"),
    ])?;
    assert_eq!(
        resolve_claude(Some(OsStr::new("1")), None, Some(&path)),
        Some(paths.join("node/claude"))
    );
    Ok(())
}

#[test]
fn absolute_override_wins_and_invalid_overrides_do_not_fall_back() -> Result<()> {
    use std::{env, ffi::OsStr};

    let paths = tempfile::tempdir()?;
    let node = paths.path().join("node-launcher");
    let native = paths.path().join("native-launcher");
    let shell = paths.path().join("shell-launcher");
    let binary = paths
        .path()
        .join(format!("claude{}", env::consts::EXE_SUFFIX));
    fs::write(&node, b"#!/usr/bin/env node\n")?;
    fs::write(&native, b"\x7fELF")?;
    fs::write(&shell, b"#!/bin/sh\n")?;
    fs::write(&binary, b"\x7fELF")?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for launcher in [&node, &native, &shell, &binary] {
            fs::set_permissions(launcher, fs::Permissions::from_mode(0o755))?;
        }
    }
    let path = env::join_paths([paths.path()])?;
    let enabled = Some(OsStr::new("1"));
    assert_eq!(resolve_claude(None, Some(&node), Some(&path)), None);
    assert_eq!(
        resolve_claude(enabled, None, Some(&path)),
        Some(binary.canonicalize()?)
    );
    for explicit in [&node, &native] {
        assert_eq!(
            resolve_claude(enabled, Some(explicit), Some(&path)),
            Some(explicit.canonicalize()?)
        );
    }
    for invalid in [
        shell.as_path(),
        Path::new("relative"),
        paths.path(),
        paths.path().join("missing").as_path(),
    ] {
        assert_eq!(resolve_claude(enabled, Some(invalid), Some(&path)), None);
    }
    Ok(())
}

#[cfg(unix)]
#[test]
fn unix_launcher_resolution_requires_an_executable_regular_file() -> Result<()> {
    use std::{env, ffi::OsStr, os::unix::fs::PermissionsExt};

    let temp = tempfile::tempdir()?;
    let data = temp.path().join("data");
    let directory = temp.path().join("directory");
    let executable = temp.path().join("executable");
    for parent in [&data, &directory, &executable] {
        fs::create_dir(parent)?;
    }
    let inert = data.join("claude");
    let node = executable.join("claude");
    for (path, mode) in [(&inert, 0o644), (&node, 0o744)] {
        fs::write(path, b"#!/usr/bin/env node\n")?;
        fs::set_permissions(path, fs::Permissions::from_mode(mode))?;
    }
    fs::create_dir(directory.join("claude"))?;

    let enabled = Some(OsStr::new("1"));
    let path = env::join_paths([&data, &directory, &executable])?;
    assert_eq!(resolve_claude(enabled, Some(&inert), Some(&path)), None);
    let invalid_path = env::join_paths([&data, &directory])?;
    assert_eq!(resolve_claude(enabled, None, Some(&invalid_path)), None);
    assert_eq!(
        resolve_claude(enabled, None, Some(&path)),
        Some(node.canonicalize()?)
    );
    assert_eq!(
        resolve_claude(enabled, Some(&node), None),
        Some(node.canonicalize()?)
    );
    Ok(())
}

#[tokio::test]
async fn client_fixture_routes_through_the_proxy_announced_listener() -> Result<()> {
    let output = tempfile::tempdir()?;
    let fixture = Fixture::start(output.path().to_owned(), vec![reply()]).await?;
    let _proxy = Proxy::start(&fixture).await?;
    let response = local_client()?
        .post(format!("{}/v1/messages", fixture.origin))
        .json(&json!({
            "model": MODEL,
            "max_tokens": 64,
            "stream": true,
            "messages": [{"role":"user","content":"Synthetic prompt"}],
        }))
        .send()
        .await?
        .error_for_status()?;
    let body = response.text().await?;
    assert!(body.contains(DONE), "{body}");
    assert!(body.contains("event: message_stop"), "{body}");
    assert_eq!(fixture.message_requests().len(), 1);
    assert_eq!(fixture.upstream_requests().len(), 1);
    Ok(())
}

#[tokio::test]
async fn scripted_upstream_records_turns_and_paces_deltas() -> Result<()> {
    let output = evidence("fixture-pacing")?;
    let mut script = Script::default();
    script.step_start(
        0,
        &json!({"type":"function_call","id":CALL_ID,"name":"Write"}),
    );
    let payload = "x".repeat(DELTA_BYTES + 1);
    let pace = Duration::from_millis(125);
    paced_arguments(
        &mut script,
        0,
        Path::new("synthetic_timing.txt"),
        &payload,
        pace,
    );
    script.step_stop(0);
    script.complete("requires_action");
    let fixture = Fixture::start(output, vec![script, reply()]).await?;
    let client = local_client()?;
    let endpoint = format!("{}/v1beta/interactions", fixture.origin);
    let started = Instant::now();
    let mut first = client
        .post(&endpoint)
        .json(&json!({"synthetic_turn":1}))
        .send()
        .await?
        .error_for_status()?;
    let mut decoder = SseDecoder::default();
    let mut arg_deltas = Vec::new();
    let mut status = Value::Null;
    while let Some(chunk) = first.chunk().await? {
        for event in decoder.push(&chunk)? {
            let data: Value = serde_json::from_str(&event.data)?;
            if let Some(arg) = data["delta"]["arguments"].as_str() {
                arg_deltas.push((started.elapsed(), arg.to_owned()));
            }
            if data["event_type"] == "interaction.completed" {
                status = data["interaction"]["status"].clone();
            }
        }
    }
    decoder.finish()?;
    assert_eq!(arg_deltas.len(), 2);
    assert!(arg_deltas[0].0 >= pace, "first delta arrived too early");
    assert!(
        arg_deltas[1].0 >= pace * 2,
        "second delta arrived too early"
    );
    let args: Value = serde_json::from_str(&[&*arg_deltas[0].1, &*arg_deltas[1].1].concat())?;
    assert_eq!(
        args,
        json!({"file_path":"synthetic_timing.txt","content":payload})
    );
    assert_eq!(status, "requires_action");
    let second = client
        .post(&endpoint)
        .json(&json!({"synthetic_turn":2}))
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    assert!(second.contains(DONE));
    for i in 1..=2 {
        let body: Value = serde_json::from_slice(&fs::read(
            fixture.evidence.join(format!("interactions-{i:03}.json")),
        )?)?;
        assert_eq!(body, json!({"synthetic_turn": i}));
    }
    Ok(())
}

#[tokio::test]
async fn plain_http_client_replays_thought_through_the_real_proxy() -> Result<()> {
    let sent = thought(None);
    let call = write_call(CALL_ID, Path::new("synthetic_plain.txt"), TOOL_TEXT);
    let output = evidence("plain-http")?;
    let fixture = Fixture::start(output, vec![tool_turn(&sent, &call), reply()]).await?;
    let _proxy = Proxy::start(&fixture).await?;
    let client = local_client()?;
    let endpoint = format!("{}/v1/messages", fixture.origin);
    let mut body = json!({
        "model": MODEL, "max_tokens": 2048, "stream": true,
        "tools":[{"name":"Write","description":"Synthetic file writer","input_schema":{"type":"object","properties":{"file_path":{"type":"string"},"content":{"type":"string"}},"required":["file_path","content"]}}],
        "messages":[{"role":"user","content":"synthetic initial input"}],
    });
    let first = client.post(&endpoint).json(&body).send().await?;
    let status = first.status();
    let text = first.text().await?;
    ensure!(status.is_success(), "first proxy turn: {status} {text}");
    assert!(text.contains("event: message_stop"));
    let events = fixture.downstream_events();
    let thinking = events
        .iter()
        .find(|v| v["delta"]["type"] == "thinking_delta")
        .context("missing thinking delta")?;
    let signature = events
        .iter()
        .find(|v| v["delta"]["type"] == "signature_delta")
        .context("missing signature delta")?;
    let tool = events
        .iter()
        .find(|v| v["content_block"]["type"] == "tool_use")
        .context("missing tool-use block")?;
    let args: String = events
        .iter()
        .filter(|event| event["index"] == tool["index"])
        .filter_map(|v| v["delta"]["partial_json"].as_str())
        .collect();
    let args: Value = serde_json::from_str(&args)?;
    assert_eq!(args, call["arguments"]);
    body["messages"].as_array_mut().context("test messages array")?.extend([
        json!({"role":"assistant","content":[
            {"type":"thinking","thinking":thinking["delta"]["thinking"],"signature":signature["delta"]["signature"]},
            {"type":"tool_use","name":tool["content_block"]["name"],"id":tool["content_block"]["id"],"input":args},
        ]}),
        json!({"role":"user","content":[{"type":"tool_result","tool_use_id": tool["content_block"]["id"],"content":"synthetic tool success"}]}),
    ]);
    let second = client
        .post(endpoint)
        .json(&body)
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    assert!(second.contains(DONE));
    assert_round_trip(&fixture, &sent, 1)
}

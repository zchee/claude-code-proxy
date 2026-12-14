use std::{
    fs,
    path::{Path, PathBuf},
    process::Stdio,
    time::SystemTime,
};

use tempfile::TempDir;
use tokio::process::{Child, Command};

use super::*;

#[path = "gemini_proxy_listener.rs"]
mod proxy_listener;

fn proxy_command(home: &TempDir) -> Command {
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
        .env("CCP_OLLAMA_ENABLED", "0")
        .env("CCP_ORCAROUTER_ENABLED", "0")
        .stdin(Stdio::null())
        .kill_on_drop(true);
    command
}

struct Proxy {
    _child: Child,
    address: String,
    client: reqwest::Client,
}

impl Proxy {
    async fn start(home: &TempDir, upstream: &Upstream, capture: bool) -> Self {
        let stderr = home.path().join("server-stderr.log");
        let mut child = proxy_command(home)
            .args(["serve", "--no-monitor", "--port", "0"])
            .env(KEY_SETTING, KEY)
            .env("CCP_GEMINI_BASE_URL", upstream.url())
            .env("CCP_TRAFFIC_LOG", if capture { "1" } else { "0" })
            .stdout(Stdio::null())
            .stderr(fs::File::create(&stderr).unwrap())
            .spawn()
            .unwrap();
        let address = proxy_listener::wait_for_listener(
            &mut child,
            &state_dir(home).join("proxy.log"),
            &stderr,
            TEST_TIMEOUT,
        )
        .await
        .unwrap()
        .to_string();
        let client = reqwest::ClientBuilder::new()
            .no_proxy()
            .timeout(TEST_TIMEOUT)
            .build()
            .unwrap();
        Self {
            _child: child,
            address,
            client,
        }
    }

    async fn send(&self, body: &Value) -> (StatusCode, String) {
        let response = self
            .client
            .post(format!("http://{}/v1/messages", self.address))
            .json(body)
            .send()
            .await
            .unwrap();
        (response.status(), response.text().await.unwrap())
    }
}

fn capture_files(root: &Path) -> Vec<(PathBuf, String)> {
    let mut dirs = vec![root.to_owned()];
    let mut files = Vec::new();
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(dir).unwrap() {
            let entry = entry.unwrap();
            if entry.file_type().unwrap().is_dir() {
                dirs.push(entry.path());
            } else {
                let path = entry.path();
                files.push((
                    path.clone(),
                    String::from_utf8_lossy(&fs::read(path).unwrap()).into_owned(),
                ));
            }
        }
    }
    files
}

fn state_dir(home: &TempDir) -> PathBuf {
    home.path().join("state/claude-code-proxy")
}

fn assert_no_key(body: &str, location: &str) {
    for token in [KEY, &KEY[..12]] {
        assert!(!body.contains(token), "key leaked into {location}");
        assert!(
            !body.contains(&token.to_ascii_lowercase()),
            "lowercase key leaked into {location}"
        );
    }
}

fn gemini_log_records(log: &str) -> impl Iterator<Item = Value> + '_ {
    log.lines()
        .map(|line| serde_json::from_str::<Value>(line).expect("proxy log JSON lines"))
        .filter(|record| record["service"] == "gemini")
}

#[tokio::test]
async fn proxy_log_deduplicates_wire_diagnostics_and_summarizes_each_attempt() {
    let mut usage: serde_json::Map<_, _> = (0..33)
        .map(|number| (format!("synthetic_diagnostic_{number:02}"), json!(number)))
        .collect();
    usage.insert(KEY.to_owned(), json!(1));
    let created =
        || frame(json!({"event_type":"interaction.created","interaction":{"usage":usage}}));
    let upstream = Upstream::start(
        IPV4,
        [
            Reply::sse([
                created(),
                stream_error("service_unavailable", "Synthetic retry"),
            ]),
            Reply::sse([created(), text_step()].into_iter().chain(finish_text())),
        ],
    )
    .await;
    let home = TempDir::new().unwrap();
    let proxy = Proxy::start(&home, &upstream, false).await;
    let (status, body) = proxy.send(&request(true)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_text_events(&read_sse(Body::from(body)).await, MODEL);
    assert_eq!(upstream.arrivals().len(), 2);
    let log = fs::read_to_string(state_dir(&home).join("proxy.log")).unwrap();
    let metadata: Vec<_> = gemini_log_records(&log)
        .filter(|record| record["msg"] == "gemini_unknown_metadata_key")
        .collect();
    assert_eq!(
        metadata.len(),
        32,
        "deduplicate metadata keys across the retry: {log}"
    );
    let req_id = metadata[0]["fields"]["reqId"]
        .as_str()
        .expect("diagnostic request id");
    assert!(!req_id.is_empty());
    let names: std::collections::HashSet<_> = metadata
        .iter()
        .map(|record| {
            assert_eq!(record["level"], "debug", "{record}");
            assert_eq!(record["fields"]["reqId"], req_id, "{record}");
            record["fields"]["name"].as_str().expect("diagnostic name")
        })
        .collect();
    assert_eq!(names.len(), 32, "each reported metadata name appears once");
    assert!(
        names.contains("[redacted]"),
        "expected a logged metadata name to be redacted: {log}"
    );
    assert!(
        names.contains("synthetic_diagnostic_00"),
        "missing ordinary metadata name: {log}"
    );
    let suppressed: Vec<_> = gemini_log_records(&log)
        .filter(|record| record["msg"] == "gemini_diagnostics_suppressed")
        .collect();
    assert_eq!(
        suppressed.len(),
        2,
        "one suppression summary per attempt: {log}"
    );
    for (record, attempt) in suppressed.into_iter().zip([1, 2]) {
        assert_eq!(record["level"], "debug", "{record}");
        assert_eq!(record["fields"]["reqId"], req_id, "{record}");
        assert_eq!(record["fields"]["attempt"], attempt, "{record}");
        assert_eq!(record["fields"]["count"], 2, "{record}");
    }
    assert_no_key(&log, "proxy.log");
}

#[tokio::test]
async fn upstream_echoes_are_removed_from_responses_logs_and_every_capture_file() {
    let prefix = &KEY[..12];
    let echoed = format!(
        "Synthetic echo message {KEY} {prefix} {}",
        prefix.to_ascii_lowercase()
    );
    let http = Reply::json(StatusCode::BAD_REQUEST, json!({"error":{"code":"invalid_request","message":echoed,(KEY): "synthetic HTTP object key"}}).to_string());
    let stream = Reply::sse([text_step(), stream_error(KEY, &echoed)]);
    let event = Reply::sse([
        text_step(),
        Action::Send(format!("event: {KEY}\ndata: {}\n\n", json!({"event_type":KEY})).into()),
    ]);
    let step = Reply::sse([
        text_step(),
        frame(json!({"event_type":"step.stop","index":0})),
        frame(
            json!({"event_type":"step.start","index":1,"step":{"type":prefix.to_ascii_lowercase()}}),
        ),
    ]);
    let object_key = Reply::sse([
        frame(json!({"event_type":"interaction.created","interaction":{"usage":{(KEY):1,(prefix):2}}})),
        text_step(),
    ].into_iter().chain(finish_text()));
    let upstream = Upstream::start(IPV4, [http, stream, event, step, object_key]).await;
    let home = TempDir::new().unwrap();
    let proxy = Proxy::start(&home, &upstream, true).await;
    for (name, status, marker) in [
        (
            "http error",
            StatusCode::BAD_REQUEST,
            "Synthetic echo message",
        ),
        ("stream error", StatusCode::OK, "event: error"),
        ("unknown event name", StatusCode::OK, "event: error"),
        ("unknown step name", StatusCode::OK, "event: error"),
        ("object key", StatusCode::OK, "event: message_stop"),
    ] {
        let (actual, body) = proxy.send(&request(true)).await;
        assert_eq!(actual, status, "{name}: {body}");
        assert!(body.contains(marker), "{name}: {body}");
        assert_no_key(&body, name);
    }
    let arrivals = upstream.arrivals();
    assert_eq!(arrivals.len(), 5);
    let state = state_dir(&home);
    let log = fs::read_to_string(state.join("proxy.log")).unwrap();
    assert!(
        log.contains("request_failed"),
        "log did not record HTTP failure"
    );
    assert_no_key(&log, "proxy.log");
    assert_no_key(
        &fs::read_to_string(home.path().join("server-stderr.log")).unwrap(),
        "server stderr",
    );
    let files = capture_files(&state.join("traffic"));
    for required in [
        "020-upstream-request",
        "021-upstream-request-metadata",
        "031-upstream-error-body",
        "040-upstream-event",
        "050-downstream-event",
    ] {
        assert!(
            files
                .iter()
                .any(|(path, _)| path.to_string_lossy().contains(required)),
            "missing {required}"
        );
    }
    for (path, contents) in &files {
        assert_no_key(contents, &path.display().to_string());
        if path
            .to_string_lossy()
            .contains("021-upstream-request-metadata")
        {
            let metadata: Value = serde_json::from_str(contents).unwrap();
            assert!(
                contents.contains("x-goog-api-key") && contents.contains("[redacted"),
                "{metadata}"
            );
            // These values were visible upstream but must not appear as captured headers.
            let headers = &metadata["headers"];
            if let Some(headers) = headers.as_object() {
                for (key, value) in headers {
                    assert!(
                        value.is_null()
                            || value
                                .as_str()
                                .is_some_and(|value| value.starts_with("[redacted")),
                        "captured outbound {key} value: {value}"
                    );
                }
            }
            for (name, value) in &arrivals[0].headers {
                if name != header::HOST && name != header::CONTENT_LENGTH {
                    assert!(
                        !contents.contains(value.to_str().unwrap()),
                        "captured outbound {name} value"
                    );
                }
            }
        }
    }
    assert!(
        gemini_log_records(&log).any(|record| {
            record["level"] == "warn"
                && record["msg"] == "gemini_stream_failed"
                && record["fields"]["kind"] == "upstream_error"
                && record["fields"]["attempt"] == 1
                && record["fields"]["model"] == UPSTREAM_MODEL
                && record["fields"]["reqId"]
                    .as_str()
                    .is_some_and(|id| !id.is_empty())
        }),
        "expected a provider warning identifying the failed request: {log}"
    );
}

#[tokio::test]
async fn thinking_envelope_survives_replay_but_is_absent_from_logs_and_captures() {
    let upstream = Upstream::start(IPV4, [fixture_sse(THOUGHT_SSE), fixture_sse(TEXT_SSE)]).await;
    let home = TempDir::new().unwrap();
    let proxy = Proxy::start(&home, &upstream, true).await;
    let (status, body) = proxy.send(&request_with_lookup(true)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let events = read_sse(Body::from(body)).await;
    assert_eq!(events.last().unwrap()["type"], "message_stop");
    let content = streamed_content(&events);
    let envelope = content[0]["signature"].as_str().unwrap();
    assert!(envelope.starts_with(ENVELOPE_PREFIX));
    let mut follow_up = request_with_lookup(true);
    follow_up["messages"] = json!([
        {"role":"user","content":"Synthetic prompt"},
        {"role":"assistant","content":content},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"synthetic-call","content":"Synthetic result"}]}
    ]);
    let (status, body) = proxy.send(&follow_up).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body.contains("event: message_stop"));
    let arrivals = upstream.arrivals();
    assert_eq!(arrivals.len(), 2);
    assert!(
        String::from_utf8_lossy(&arrivals[1].body).contains("synthetic-thought-signature"),
        "thought was not replayed"
    );
    let state = state_dir(&home);
    let log = fs::read_to_string(state.join("proxy.log")).unwrap();
    let stderr = fs::read_to_string(home.path().join("server-stderr.log")).unwrap();
    assert_no_key(&log, "proxy.log");
    assert_no_key(&stderr, "server stderr");
    for marker in [
        "Synthetic answer",
        "Synthetic summary",
        ENVELOPE_PREFIX,
        "synthetic-thought-signature",
    ] {
        assert!(
            !log.contains(marker) && !stderr.contains(marker),
            "model content was logged: {marker}"
        );
    }
    let files = capture_files(&state.join("traffic"));
    for (required, marker) in [
        ("010-anthropic-request", "Synthetic result"),
        ("020-upstream-request", "Synthetic summary"),
        ("040-upstream-event", "Synthetic summary"),
        ("050-downstream-event", "signature_delta"),
    ] {
        assert!(
            files
                .iter()
                .any(|(path, contents)| path.to_string_lossy().contains(required)
                    && contents.contains(marker)),
            "capture does not establish {required} with {marker}"
        );
    }
    for (path, contents) in &files {
        assert!(
            !contents.contains(envelope) && !contents.contains(ENVELOPE_PREFIX),
            "envelope captured in {}",
            path.display()
        );
        assert!(
            !contents.contains("synthetic-thought-signature"),
            "opaque upstream signature captured in {}",
            path.display()
        );
    }
}

#[tokio::test]
async fn a_successful_request_and_all_auth_actions_leave_legacy_auth_file_untouched() {
    let home = TempDir::new().unwrap();
    let legacy = home.path().join("config/google-ai");
    fs::create_dir_all(&legacy).unwrap();
    let auth = legacy.join("auth.json");
    let old = br#"{"access_token":"synthetic-legacy-access-token","refresh_token":"synthetic-legacy-refresh-token"}"#;
    fs::write(&auth, old).unwrap();
    fs::File::options()
        .write(true)
        .open(&auth)
        .unwrap()
        .set_modified(SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000))
        .unwrap();
    let modified = fs::metadata(&auth).unwrap().modified().unwrap();
    let assert_unchanged = |action| {
        assert_eq!(fs::read(&auth).unwrap(), old, "{action}");
        assert_eq!(
            fs::metadata(&auth).unwrap().modified().unwrap(),
            modified,
            "{action}"
        );
        assert_eq!(fs::read_dir(&legacy).unwrap().count(), 1, "{action}");
    };
    let upstream = Upstream::start(IPV4, [fixture_sse(TEXT_SSE)]).await;
    let proxy = Proxy::start(&home, &upstream, false).await;
    let (status, body) = proxy.send(&request(false)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(upstream.arrivals().len(), 1);
    assert_unchanged("model request");
    for action in ["status", "login", "device", "logout"] {
        let output = timeout(
            TEST_TIMEOUT,
            proxy_command(&home)
                .args(["gemini", "auth", action])
                .env(KEY_SETTING, KEY)
                .env("CCP_GEMINI_BASE_URL", upstream.url())
                .output(),
        )
        .await
        .unwrap()
        .unwrap();
        let text = String::from_utf8_lossy(&output.stdout).into_owned()
            + &String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            output.status.code(),
            Some(match action {
                "status" => 0,
                "logout" => 1,
                _ => 2,
            }),
            "{action}: {text}"
        );
        assert!(text.contains(KEY_SETTING), "{action}: {text}");
        assert!(!text.contains("synthetic-legacy"), "{action}: {text}");
        assert_no_key(&text, action);
        assert_unchanged(action);
    }
    assert_eq!(
        upstream.arrivals().len(),
        1,
        "auth subcommands must not send a model request"
    );
}

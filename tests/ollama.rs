//! The real binary with Ollama Cloud pointed at a scripted stand-in on
//! loopback. Every process starts from an empty environment and gets only
//! the variables a test sets, so a key exported in the developer's shell
//! never reaches these tests, and the stand-in counts every request that
//! does reach it.

use std::time::Duration;

use axum::http::{StatusCode, header};
use claude_code_proxy::providers::grok::translate::stream::SseDecoder;
use serde_json::{Value, json};
use tempfile::TempDir;

#[path = "support/ollama_binary.rs"]
mod binary;

use binary::{
    Action, Arrival, CliOutput, Proxy, Reply, Upstream, command, files_under, frames, log_records,
    run, state_dir,
};

const KEY: &str = "Synthetic-Ollama-Key-5f3a9c0d7e1b4268";
const KEY_SETTING: &str = "CCP_OLLAMA_API_KEY";
/// A stream Ollama Cloud sent for a request with thinking and one tool.
const RECORDED_STREAM: &str = include_str!("fixtures/ollama/thinking_and_tool_call.sse");
/// A whole message Ollama Cloud sent for a request without `stream`.
const RECORDED_MESSAGE: &str = include_str!("fixtures/ollama/thinking_and_text.json");
const MODEL: &str = "ollama/glm-5.3-flash";
const NO_KEY: &str = "Ollama Cloud API key is not configured. Set CCP_OLLAMA_API_KEY or OLLAMA_API_KEY, or ollama.apiKey in config.json to a key created at https://ollama.com/settings/keys";
const TURNED_OFF: &str = "Ollama Cloud is turned off by CCP_OLLAMA_ENABLED or ollama.enabled in config.json; set CCP_OLLAMA_ENABLED=1 to turn it on";
const LOGIN: &str = "Ollama Cloud uses an API key, not a login. Set CCP_OLLAMA_API_KEY or OLLAMA_API_KEY, or ollama.apiKey in config.json to a key created at https://ollama.com/settings/keys";
const LOGOUT: &str = "Ollama Cloud keeps no login to remove. To stop using the key, unset CCP_OLLAMA_API_KEY and OLLAMA_API_KEY and remove ollama.apiKey from config.json, or set CCP_OLLAMA_ENABLED=0";
const STREAM_FAILURE: &str = "Ollama Cloud Messages stream is invalid";

/// What a client like Claude Code sends: the fields Ollama Cloud must get
/// unchanged, including `tool_choice`, `metadata` and `cache_control`.
fn request(model: &str, stream: bool) -> Value {
    json!({
        "model": model,
        "max_tokens": 2048,
        "stream": stream,
        "system": [{"type": "text", "text": "Synthetic system prompt", "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Synthetic question about the weather in Tokyo", "cache_control": {"type": "ephemeral"}}
        ]}],
        "tools": [{
            "name": "get_weather",
            "description": "Synthetic weather lookup",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
        }],
        "tool_choice": {"type": "auto"},
        "metadata": {"user_id": "synthetic-user"},
        "thinking": {"type": "enabled", "budget_tokens": 1024}
    })
}

/// Headers Claude Code sends that are meant for Anthropic, not for Ollama
/// Cloud.
const CLIENT_HEADERS: [(&str, &str); 4] = [
    ("x-api-key", "synthetic-client-token"),
    ("authorization", "Bearer synthetic-client-token"),
    ("anthropic-beta", "synthetic-beta-2026-01-01"),
    ("anthropic-version", "2023-06-01"),
];

fn with_key(home: &TempDir, base_url: &str) -> tokio::process::Command {
    let mut command = command(home, base_url);
    command.env(KEY_SETTING, KEY);
    command
}

fn with_capture(mut command: tokio::process::Command) -> tokio::process::Command {
    command.env("CCP_TRAFFIC_LOG", "1");
    command
}

#[track_caller]
fn assert_no_key(text: &str, location: &str) {
    // The tail alone catches a key that was cut rather than removed.
    for token in [KEY, &KEY[KEY.len() - 16..]] {
        assert!(!text.contains(token), "the key is in {location}: {text}");
    }
}

#[track_caller]
fn assert_error(answer: &binary::Answer, status: StatusCode, kind: &str) -> String {
    assert_eq!(answer.status, status, "{}", answer.text());
    let body = answer.json();
    assert_eq!(body["type"], "error", "{body}");
    assert_eq!(body["error"]["type"], kind, "{body}");
    body["error"]["message"]
        .as_str()
        .expect("error message")
        .to_string()
}

/// The events a client's SSE parser reads from `body`.
fn events(body: &[u8]) -> Vec<(Option<String>, Value)> {
    SseDecoder::default()
        .push(body)
        .expect("the downstream body is an event stream")
        .into_iter()
        .map(|event| {
            let data = serde_json::from_str(&event.data).unwrap_or(Value::String(event.data));
            (event.event, data)
        })
        .collect()
}

#[track_caller]
fn assert_bearer(arrivals: &[Arrival]) {
    assert!(!arrivals.is_empty(), "nothing reached the upstream");
    for arrival in arrivals {
        assert_eq!(
            arrival.header("authorization"),
            Some(format!("Bearer {KEY}").as_str()),
            "{} {}",
            arrival.method,
            arrival.path
        );
    }
}

/// The server's warnings about a provider's model list.
fn catalog_warnings(home: &TempDir, provider: &str) -> Vec<Value> {
    log_records(home)
        .into_iter()
        .filter(|record| {
            record["service"] == "server"
                && record["level"] == "warn"
                && record["fields"]["provider"] == provider
        })
        .collect()
}

/// Every capture directory of one request, with the names of its files
/// without their sequence numbers, sorted and listed once.
fn capture_names(home: &TempDir) -> Vec<(String, Vec<String>)> {
    let mut requests: std::collections::BTreeMap<String, Vec<String>> = Default::default();
    let traffic = state_dir(home).join("traffic");
    for (path, _) in files_under(&traffic) {
        let relative = path.strip_prefix(&traffic).expect("capture under traffic");
        let mut parts: Vec<String> = relative
            .iter()
            .map(|part| part.to_string_lossy().into_owned())
            .collect();
        let file = parts.pop().expect("file name");
        if parts.last().is_some_and(|part| part == "events") {
            parts.pop();
        }
        let name = file
            .split_once('-')
            .map_or(file.clone(), |(_, name)| name.to_string());
        requests.entry(parts.join("/")).or_default().push(name);
    }
    requests
        .into_iter()
        .map(|(dir, mut names)| {
            names.sort();
            names.dedup();
            (dir, names)
        })
        .collect()
}

#[tokio::test]
async fn an_invalid_base_url_is_named_by_every_command_and_nothing_is_sent() {
    let upstream = Upstream::start([]).await;
    // The last two would reach the stand-in if they were accepted.
    for (base_url, reason) in [
        (
            "http://example.com".to_string(),
            "must use https (plain http only for a loopback host)",
        ),
        (
            format!("{}/v1", upstream.origin()),
            "must be a scheme, a host and a port only, without a path such as /v1",
        ),
        (
            format!(
                "http://synthetic-user:synthetic-pass@{}",
                upstream.address()
            ),
            "must not contain a user name or password",
        ),
    ] {
        let expected = format!("Invalid Ollama Cloud setting CCP_OLLAMA_BASE_URL: {reason}");
        let home = TempDir::new().unwrap();

        let models = run(with_key(&home, &base_url), &["models"]).await;
        assert_eq!(models.code, Some(0), "{base_url}: {}", models.text());
        assert_eq!(
            models.line("ollama"),
            Some(format!("ollama: (no models: {expected})").as_str()),
            "{base_url}: {}",
            models.stdout
        );
        let status = run(with_key(&home, &base_url), &["ollama", "auth", "status"]).await;
        assert_eq!(status.code, Some(2), "{base_url}: {}", status.text());
        assert_eq!(status.stdout.trim_end(), expected, "{base_url}");
        for output in [&models, &status] {
            assert_no_key(&output.text(), "CLI output");
            assert!(
                !output.text().contains("synthetic-pass"),
                "{}",
                output.text()
            );
        }

        let proxy = Proxy::start(&home, with_key(&home, &base_url)).await;
        let messages = proxy.post("/v1/messages", &[], &request(MODEL, true)).await;
        assert_eq!(
            assert_error(&messages, StatusCode::INTERNAL_SERVER_ERROR, "api_error"),
            expected
        );
        let count = proxy
            .post("/v1/messages/count_tokens", &[], &request(MODEL, false))
            .await;
        assert_eq!(
            assert_error(&count, StatusCode::INTERNAL_SERVER_ERROR, "api_error"),
            expected
        );
        assert_eq!(proxy.get("/v1/models").await.status, StatusCode::OK);
        let warnings = catalog_warnings(&home, "ollama");
        assert!(
            warnings
                .iter()
                .any(|warning| warning["fields"]["detail"] == expected),
            "a listing must report the setting: {warnings:?}"
        );
    }
    assert!(upstream.arrivals().is_empty(), "{:?}", upstream.arrivals());
}

#[tokio::test]
async fn turned_off_it_has_no_models_line_and_its_names_are_unknown() {
    let upstream = Upstream::start([]).await;
    let home = TempDir::new().unwrap();
    // A key and a reachable base URL, so only the switch keeps requests away.
    let off = || {
        let mut command = with_key(&home, &upstream.origin());
        command.env("CCP_OLLAMA_ENABLED", "0");
        command
    };

    let models = run(off(), &["models"]).await;
    assert_eq!(models.code, Some(0), "{}", models.text());
    assert!(models.line("antigravity").is_some(), "{}", models.stdout);
    assert!(models.line("cursor").is_some(), "{}", models.stdout);
    assert_eq!(models.line("ollama"), None, "{}", models.stdout);
    for action in ["status", "login"] {
        let output = run(off(), &["ollama", "auth", action]).await;
        assert_eq!(output.code, Some(2), "{action}: {}", output.text());
        assert_eq!(output.stdout.trim_end(), TURNED_OFF, "{action}");
        assert_no_key(&output.text(), action);
    }

    let proxy = Proxy::start(&home, off()).await;
    for path in ["/v1/messages", "/v1/messages/count_tokens"] {
        let answer = proxy.post(path, &[], &request("ollama/x", false)).await;
        let message = assert_error(&answer, StatusCode::BAD_REQUEST, "invalid_request_error");
        assert!(
            message.starts_with("Unknown model \"ollama/x\""),
            "{path}: {message}"
        );
    }
    let listed = proxy.get("/v1/models").await;
    assert_eq!(listed.status, StatusCode::OK);
    assert!(!listed.text().contains("ollama/"), "{}", listed.text());
    assert!(upstream.arrivals().is_empty(), "{:?}", upstream.arrivals());
}

#[tokio::test]
async fn without_a_key_requests_are_refused_and_nothing_is_sent() {
    let upstream = Upstream::start([]).await;
    let home = TempDir::new().unwrap();
    let keyless = || command(&home, &upstream.origin());

    // First what tells a missing key apart from a provider that is absent.
    let models = run(keyless(), &["models"]).await;
    assert_eq!(models.code, Some(0), "{}", models.text());
    assert_eq!(
        models.line("ollama"),
        Some("ollama: (no models)"),
        "{}",
        models.stdout
    );
    let proxy = Proxy::start(&home, keyless()).await;
    let messages = proxy
        .post("/v1/messages", &[], &request("ollama/x", true))
        .await;
    assert_eq!(
        assert_error(&messages, StatusCode::UNAUTHORIZED, "authentication_error"),
        NO_KEY
    );

    // Then that none of it, nor a listing or a count, sent anything.
    let listed = proxy.get("/v1/models").await;
    assert_eq!(listed.status, StatusCode::OK);
    assert!(!listed.text().contains("ollama/"), "{}", listed.text());
    let count = proxy
        .post(
            "/v1/messages/count_tokens",
            &[],
            &request("ollama/x", false),
        )
        .await;
    assert_eq!(count.status, StatusCode::OK, "{}", count.text());
    assert!(
        count.json()["input_tokens"]
            .as_u64()
            .is_some_and(|tokens| tokens > 0),
        "{}",
        count.text()
    );
    let status = run(keyless(), &["ollama", "auth", "status"]).await;
    assert_eq!(status.code, Some(2), "{}", status.text());
    assert_eq!(
        status.stdout,
        format!(
            "API key configured: false\nBase URL: {}\n{NO_KEY}\n",
            upstream.origin()
        )
    );
    assert!(upstream.arrivals().is_empty(), "{:?}", upstream.arrivals());
    assert_eq!(catalog_warnings(&home, "ollama"), Vec::<Value>::new());
    let logged: Vec<Value> = log_records(&home)
        .into_iter()
        .filter(|record| record["service"] == "ollama" && record["msg"] == "ollama_request")
        .collect();
    assert_eq!(logged.len(), 1, "{logged:?}");
    assert_eq!(logged[0]["fields"]["status"], 401, "{logged:?}");
    // Nothing was sent, so there is no upstream status to log.
    assert_eq!(
        logged[0]["fields"].get("upstreamStatus"),
        None,
        "{logged:?}"
    );
}

#[tokio::test]
async fn with_a_key_the_models_come_from_the_upstream_and_auth_status_names_the_source() {
    let upstream = Upstream::start([]).await;
    let listed = "ollama: ollama/gemma4:31b, ollama/glm-5.3-flash";
    for setting in [KEY_SETTING, "OLLAMA_API_KEY"] {
        let home = TempDir::new().unwrap();
        let keyed = || {
            let mut command = command(&home, &upstream.origin());
            command.env(setting, KEY);
            command
        };
        let models = run(keyed(), &["models"]).await;
        assert_eq!(models.code, Some(0), "{}", models.text());
        assert_eq!(models.line("ollama"), Some(listed), "{}", models.stdout);
        let status = run(keyed(), &["ollama", "auth", "status"]).await;
        assert_eq!(status.code, Some(0), "{}", status.text());
        assert_eq!(
            status.stdout,
            format!(
                "API key configured: true\nSource: {setting}\nBase URL: {}\n",
                upstream.origin()
            )
        );
        for output in [&models, &status] {
            assert_no_key(&output.text(), "CLI output");
        }
    }

    // Each `models` run reads the list once.
    assert_eq!(upstream.arrivals_at("/api/tags").len(), 2);

    let home = TempDir::new().unwrap();
    let proxy = Proxy::start(&home, with_key(&home, &upstream.origin())).await;
    let answer = proxy.get("/v1/models").await;
    assert_eq!(answer.status, StatusCode::OK);
    let ids: Vec<String> = answer.json()["data"]
        .as_array()
        .expect("model list")
        .iter()
        .filter_map(|model| model["id"].as_str())
        .filter(|id| id.starts_with("ollama/"))
        .map(str::to_string)
        .collect();
    assert_eq!(ids, ["ollama/gemma4:31b", "ollama/glm-5.3-flash"]);
    let read = upstream.arrivals_at("/api/tags").len();
    let again = proxy.get("/v1/models").await;
    assert_eq!(again.body, answer.body);
    let tags = upstream.arrivals_at("/api/tags");
    assert_eq!(
        tags.len(),
        read,
        "a listing right after another must not read the list"
    );
    assert_bearer(&tags);
    assert!(upstream.arrivals_at("/v1/messages").is_empty());
}

#[tokio::test]
async fn a_stream_passes_through_unchanged_and_ends_at_message_stop() {
    let ping = "event: ping\ndata: {\"type\":\"ping\"}\n\n";
    let mut script = frames(RECORDED_STREAM);
    // The connection stays open after `message_stop`; nothing after it may
    // hold the client up.
    script.extend([
        Action::Mark,
        Action::Pause(Duration::from_secs(5)),
        Action::Send(ping.into()),
    ]);
    let upstream = Upstream::start([Reply::sse(script)]).await;
    let home = TempDir::new().unwrap();
    let proxy = Proxy::start(&home, with_capture(with_key(&home, &upstream.origin()))).await;
    let sent = request("ollama/glm-5.3-flash[1m]", true);

    let answer = proxy
        .post("/v1/messages?beta=true", &CLIENT_HEADERS, &sent)
        .await;

    assert_eq!(answer.status, StatusCode::OK, "{}", answer.text());
    assert_eq!(
        answer.headers[header::CONTENT_TYPE],
        "text/event-stream",
        "{:?}",
        answer.headers
    );
    let script_bytes = format!("{RECORDED_STREAM}{ping}");
    assert!(
        script_bytes.as_bytes().starts_with(&answer.body),
        "the client got bytes the upstream did not send: {}",
        answer.text()
    );
    assert!(
        answer.body.len() >= RECORDED_STREAM.len(),
        "the client got less than the stream up to message_stop: {}",
        answer.text()
    );
    let last = events(&answer.body).pop().expect("events");
    assert_eq!(last.0.as_deref(), Some("message_stop"), "{last:?}");
    let marks = upstream.marks();
    assert_eq!(marks.len(), 1, "the upstream did not reach the hold");
    let after_stop = answer.ended.saturating_duration_since(marks[0]);
    assert!(
        after_stop < Duration::from_secs(1),
        "the body ended {after_stop:?} after message_stop"
    );

    let arrivals = upstream.arrivals_at("/v1/messages");
    assert_eq!(arrivals.len(), 1, "{arrivals:?}");
    let arrival = &arrivals[0];
    assert_eq!(arrival.query, None);
    assert_eq!(arrival.header("anthropic-version"), Some("2023-06-01"));
    assert_eq!(arrival.header("x-api-key"), None);
    assert_eq!(arrival.header("anthropic-beta"), None);
    assert_bearer(&arrivals);
    let mut expected = sent.clone();
    expected["model"] = json!("glm-5.3-flash");
    assert_eq!(arrival.json(), expected);

    let captures = capture_names(&home);
    assert_eq!(captures.len(), 1, "{captures:?}");
    assert_eq!(
        captures[0].1,
        [
            "000-metadata.json",
            "010-anthropic-request.json",
            "020-upstream-request.json",
            "032-upstream-response-body.sse",
            "033-upstream-response-capture.json",
            "040-upstream-event.json",
            "050-downstream-event.json",
            "061-ollama-messages-stream-summary.json",
        ],
        "{captures:?}"
    );
    for (path, text) in files_under(&state_dir(&home).join("traffic")) {
        assert_no_key(&text, &path.display().to_string());
        if path.to_string_lossy().contains("020-upstream-request") {
            assert!(!text.contains("authorization"), "{text}");
        }
    }
}

#[tokio::test]
async fn a_message_without_stream_passes_through_unchanged() {
    let upstream = Upstream::start([Reply::json(StatusCode::OK, RECORDED_MESSAGE)]).await;
    let home = TempDir::new().unwrap();
    let proxy = Proxy::start(&home, with_capture(with_key(&home, &upstream.origin()))).await;
    let sent = request(MODEL, false);

    let answer = proxy.post("/v1/messages", &CLIENT_HEADERS, &sent).await;

    assert_eq!(answer.status, StatusCode::OK, "{}", answer.text());
    assert_eq!(answer.body, RECORDED_MESSAGE.as_bytes());
    let arrivals = upstream.arrivals_at("/v1/messages");
    assert_eq!(arrivals.len(), 1, "{arrivals:?}");
    assert_eq!(arrivals[0].query, None);
    assert_eq!(arrivals[0].header("x-api-key"), None);
    assert_eq!(arrivals[0].header("anthropic-beta"), None);
    assert_bearer(&arrivals);
    let mut expected = sent;
    expected["model"] = json!("glm-5.3-flash");
    assert_eq!(arrivals[0].json(), expected);
    let captures = capture_names(&home);
    assert_eq!(captures.len(), 1, "{captures:?}");
    assert_eq!(
        captures[0].1,
        [
            "000-metadata.json",
            "010-anthropic-request.json",
            "020-upstream-request.json",
            "032-upstream-response-body.json",
            "051-downstream-response.json",
        ],
        "{captures:?}"
    );
}

#[tokio::test]
async fn an_upstream_error_that_echoes_the_key_reaches_the_client_without_it() {
    let echoed = format!("Synthetic upstream text about {KEY}");
    let upstream = Upstream::start([
        Reply::json(
            StatusCode::UNAUTHORIZED,
            json!({"type": "error", "error": {"type": "authentication_error", "message": echoed}, "request_id": "synthetic"})
                .to_string(),
        ),
        Reply::json(
            StatusCode::BAD_REQUEST,
            json!({"error": echoed}).to_string(),
        ),
        Reply::json(
            StatusCode::OK,
            json!({"type": "error", "error": {"type": "rate_limit_error", "message": echoed}}).to_string(),
        ),
    ])
    .await;
    let home = TempDir::new().unwrap();
    let proxy = Proxy::start(&home, with_capture(with_key(&home, &upstream.origin()))).await;

    for (stream, status, kind) in [
        (true, StatusCode::UNAUTHORIZED, "authentication_error"),
        (false, StatusCode::BAD_REQUEST, "invalid_request_error"),
        (true, StatusCode::TOO_MANY_REQUESTS, "rate_limit_error"),
    ] {
        let answer = proxy
            .post("/v1/messages", &[], &request(MODEL, stream))
            .await;
        let message = assert_error(&answer, status, kind);
        assert!(
            message.starts_with("Synthetic upstream text about "),
            "{message}"
        );
        assert_no_key(&answer.text(), &format!("the {status} answer"));
        if status == StatusCode::UNAUTHORIZED {
            assert!(
                message.ends_with(
                    "Check the API key in CCP_OLLAMA_API_KEY, or create one at https://ollama.com/settings/keys"
                ),
                "{message}"
            );
        }
    }
    let count = proxy
        .post("/v1/messages/count_tokens", &[], &request(MODEL, false))
        .await;
    assert_eq!(count.status, StatusCode::OK, "{}", count.text());
    assert_no_key(&count.text(), "the count_tokens answer");

    assert_bearer(&upstream.arrivals_at("/v1/messages"));
    assert_eq!(upstream.arrivals_at("/v1/messages").len(), 3);
    // The log keeps what the proxy answered and what Ollama answered apart:
    // the error inside a successful answer was sent to the client as 429.
    let logged: Vec<(Value, Value)> = log_records(&home)
        .into_iter()
        .filter(|record| record["service"] == "ollama" && record["msg"] == "ollama_request")
        .map(|record| {
            (
                record["fields"]["status"].clone(),
                record["fields"]["upstreamStatus"].clone(),
            )
        })
        .collect();
    assert_eq!(
        logged,
        [
            (json!(401), json!(401)),
            (json!(400), json!(400)),
            (json!(429), json!(200)),
        ]
    );
    assert_nothing_written_holds_the_key(&home);
}

#[tokio::test]
async fn a_success_that_echoes_the_key_reaches_the_client_unchanged_but_no_file_holds_it() {
    let stream = RECORDED_STREAM
        .replace(
            r#""thinking":"The"}"#,
            &format!(r#""thinking":"The {KEY}"}}"#),
        )
        .replace(r#"\"Tokyo\""#, &format!(r#"\"{KEY}\""#));
    let message = RECORDED_MESSAGE.replace(r#""text":"ok""#, &format!(r#""text":"ok {KEY}""#));
    // The same stream cut at a frame boundary before `message_delta`.
    let cut = &stream[..stream.find("event: message_delta").expect("message_delta")];
    assert!(stream.matches(KEY).count() == 2 && message.contains(KEY) && cut.contains(KEY));
    let upstream = Upstream::start([
        Reply::sse(frames(&stream)),
        Reply::json(StatusCode::OK, message.clone()),
        Reply::sse(frames(cut)),
        // The pause lets the frames leave before the connection breaks.
        Reply::sse(
            frames(cut)
                .into_iter()
                .chain([Action::Pause(Duration::from_millis(200)), Action::Cut]),
        ),
    ])
    .await;
    let home = TempDir::new().unwrap();
    let proxy = Proxy::start(&home, with_capture(with_key(&home, &upstream.origin()))).await;

    let streamed = proxy.post("/v1/messages", &[], &request(MODEL, true)).await;
    assert_eq!(streamed.status, StatusCode::OK, "{}", streamed.text());
    assert_eq!(streamed.body, stream.as_bytes());
    let whole = proxy
        .post("/v1/messages", &[], &request(MODEL, false))
        .await;
    assert_eq!(whole.status, StatusCode::OK, "{}", whole.text());
    assert_eq!(whole.body, message.as_bytes());
    // Ended without `message_stop`: once with the body finished, once with
    // the connection broken.
    for ending in ["finished", "broken"] {
        let failed = proxy.post("/v1/messages", &[], &request(MODEL, true)).await;
        assert_eq!(failed.status, StatusCode::OK, "{ending}: {}", failed.text());
        assert!(
            failed.text().ends_with("\n\n"),
            "{ending}: the error event must be whole: {}",
            failed.text()
        );
        let (name, data) = events(&failed.body).pop().expect("events");
        assert_eq!(name.as_deref(), Some("error"), "{ending}");
        assert_eq!(
            data,
            json!({"type": "error", "error": {"type": "api_error", "message": STREAM_FAILURE}}),
            "{ending}"
        );
        if ending == "finished" {
            assert!(failed.text().contains(KEY), "{}", failed.text());
        }
    }

    assert_eq!(upstream.arrivals_at("/v1/messages").len(), 4);
    assert_bearer(&upstream.arrivals_at("/v1/messages"));
    let names: Vec<String> = capture_names(&home)
        .into_iter()
        .flat_map(|(_, names)| names)
        .collect();
    assert!(
        names
            .iter()
            .any(|name| name == "060-ollama-messages-stream-error.json"),
        "{names:?}"
    );
    assert_nothing_written_holds_the_key(&home);
    let captured: String = files_under(&state_dir(&home).join("traffic"))
        .into_iter()
        .map(|(_, text)| text)
        .collect();
    assert!(
        captured.contains("[redacted"),
        "the captures never saw the echoed key"
    );
}

/// No capture file, its name, the proxy's log or its stderr holds the key,
/// and the log has one line per Messages request.
#[track_caller]
fn assert_nothing_written_holds_the_key(home: &TempDir) {
    let files = files_under(&state_dir(home).join("traffic"));
    assert!(!files.is_empty(), "nothing was captured");
    for (path, text) in &files {
        assert_no_key(&path.display().to_string(), "a capture file name");
        assert_no_key(text, &path.display().to_string());
    }
    let log = std::fs::read_to_string(state_dir(home).join("proxy.log")).expect("proxy log");
    assert!(log.contains("ollama_request"), "{log}");
    assert_no_key(&log, "the proxy log");
    let stderr = std::fs::read_to_string(home.path().join("server-stderr.log")).expect("stderr");
    assert_no_key(&stderr, "the server's stderr");
}

#[tokio::test]
async fn auth_login_device_and_logout_explain_the_configuration() {
    let upstream = Upstream::start([]).await;
    let home = TempDir::new().unwrap();
    for (action, code, expected) in [
        ("login", 2, LOGIN.to_string()),
        ("device", 2, LOGIN.to_string()),
        ("logout", 1, format!("Error: {LOGOUT}")),
    ] {
        let output: CliOutput = run(
            with_key(&home, &upstream.origin()),
            &["ollama", "auth", action],
        )
        .await;
        assert_eq!(output.code, Some(code), "{action}: {}", output.text());
        assert_eq!(output.stderr.trim_end(), expected, "{action}");
        assert_eq!(output.stdout, "", "{action}");
        assert_no_key(&output.text(), action);
    }
    assert!(upstream.arrivals().is_empty(), "{:?}", upstream.arrivals());
}

//! Process-level regression with isolated catalog, credentials and loopback upstream.
use axum::{Json, Router, http::HeaderMap, routing::post};
use serde_json::{Value, json};
use std::{
    process::{Child, Command, Stdio},
    time::Duration,
};
use tempfile::TempDir;

struct Proxy(Child);
impl Drop for Proxy {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn command(dir: &TempDir) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_claude-code-proxy"));
    // Avoid inherited credentials, routing overrides, proxy settings and logs.
    cmd.env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("USERPROFILE", dir.path())
        .env("HOME", dir.path())
        .env("CODEX_HOME", dir.path())
        .env("CCP_CONFIG_DIR", dir.path())
        .env("XDG_STATE_HOME", dir.path())
        .env("CCP_CODEX_TRANSPORT", "http")
        .env("CCP_CODEX_RESPONSES_API", "1")
        .env("NO_PROXY", "*")
        .env("no_proxy", "*");
    cmd
}

fn write_catalog(dir: &TempDir, extra: &str) {
    let entry = |slug, supported, visibility, lite| {
        json!({
            "slug":slug, "supported_in_api":supported,"visibility":visibility,"use_responses_lite":lite,
            "supported_reasoning_levels":[{"effort":"medium","description":"Balanced"}]
        })
    };
    std::fs::write(
        dir.path().join("models_cache.json"),
        serde_json::to_vec(&json!({
            "fetched_at":"2020-01-01T00:00:00Z", "client_version":"0.1.0", "etag":"fixture",
            "models":[entry(extra,true,"list",true), entry("gpt-test-hidden",true,"hide",false),
                entry("gpt-test-denied",false,"list",true),
                entry("gpt-5.5",true,"list",true), entry("gpt-6.1-terra",false,"hide",false),
                entry("opus",true,"list",false), entry("gpt-test-forged-fast",true,"list",true),
                {"slug":"gpt-test-incomplete"}]
        }))
        .unwrap(),
    )
    .unwrap();
}

#[tokio::test]
async fn catalog_drives_discovery_routing_tiers_and_lanes_in_actual_process() {
    let dir = TempDir::new().unwrap();
    write_catalog(&dir, "gpt-test-future");
    let output = command(&dir).args(["models", "--full"]).output().unwrap();
    assert!(output.status.success());
    let listing = String::from_utf8(output.stdout).unwrap();
    assert!(listing.contains("gpt-test-future-fast"));
    for absent in [
        "gpt-test-hidden",
        "gpt-test-denied",
        "gpt-test-incomplete",
        "gpt-test-forged-fast",
    ] {
        assert!(!listing.contains(absent), "{absent}");
    }
    assert!(listing.contains("gpt-6.1-terra"));
    assert!(listing.contains("gpt-6-astra-ultrafast"));
    for id in ["gpt-6.2-astra-ultrafast", "gpt-6.2-sol-ultrafast"] {
        assert!(listing.contains(id), "{id}");
    }

    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let upstream = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream_addr = upstream.local_addr().unwrap();
    let app = Router::new().route("/responses", post(move |headers: HeaderMap, Json(body): Json<Value>| {
        let tx = tx.clone();
        async move {
            tx.send((headers, body.clone())).unwrap();
            let event = json!({"type":"response.completed","response":{
                "id":"resp-fixture","object":"response","status":"completed", "model":body["model"],
                "output":[{"type":"message","id":"msg_fixture","role":"assistant","status":"completed",
                    "content":[{"type":"output_text","text":"synthetic ok","annotations":[]}]}],
                "usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}});
            let item = &event["response"]["output"][0];
            let added = json!({"type":"response.output_item.added","output_index":0,"item":item});
            let delta = json!({"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"synthetic ok"});
            let done = json!({"type":"response.output_item.done","output_index":0,"item":item});
            ([("content-type", "text/event-stream")], format!("data: {added}\n\ndata: {delta}\n\ndata: {done}\n\ndata: {event}\n\n"))
        }
    }));
    let upstream_task = tokio::spawn(async move {
        axum::serve(upstream, app).await.unwrap();
    });
    std::fs::create_dir(dir.path().join("codex")).unwrap();
    std::fs::write(
        dir.path().join("codex/auth.json"),
        r#"{"access":"synthetic-access","refresh":"synthetic-refresh","expires":4102444800000}"#,
    )
    .unwrap();
    // Reserve a loopback port, then release it immediately before spawning.
    let reservation = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = reservation.local_addr().unwrap().port();
    drop(reservation);
    let mut proxy = Proxy(
        command(&dir)
            .args(["serve", "--no-monitor", "--port", &port.to_string()])
            .env(
                "CCP_CODEX_BASE_URL",
                format!("http://{upstream_addr}/responses"),
            )
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(5))
        .build()
        .unwrap();
    let url = format!("http://127.0.0.1:{port}");
    let mut ready = false;
    for _ in 0..150 {
        assert!(proxy.0.try_wait().unwrap().is_none(), "proxy exited");
        if client.get(format!("{url}/healthz")).send().await.is_ok() {
            ready = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(ready, "proxy did not start");
    let listing: Value = client
        .get(format!("{url}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(listing.to_string().contains("gpt-test-future-fast"));
    assert!(!listing.to_string().contains("gpt-test-hidden"));

    for (requested, expected, lite, tier) in [
        (
            "gpt-test-future-fast",
            "gpt-test-future",
            true,
            Some("priority"),
        ),
        (
            "gpt-test-hidden-fast",
            "gpt-test-hidden",
            false,
            Some("priority"),
        ),
        ("gpt-5.5", "gpt-5.5", false, None),
        ("gpt-6.1-terra", "gpt-6.1-terra", true, None),
        ("opus", "gpt-6-sol", true, None),
        (
            "gpt-6-astra-ultrafast",
            "gpt-6-astra",
            true,
            Some("ultrafast"),
        ),
        ("gpt-6.2-astra", "gpt-6.2-astra", true, None),
        (
            "gpt-6.2-astra-ultrafast",
            "gpt-6.2-astra",
            true,
            Some("ultrafast"),
        ),
        (
            "gpt-6.2-sol-ultrafast",
            "gpt-6.2-sol",
            true,
            Some("ultrafast"),
        ),
        ("gpt-6.2-sol-fast", "gpt-6.2-sol", true, Some("priority")),
        ("gpt-6.3-astra", "gpt-6.3-astra", true, None),
        (
            "gpt-6.3-astra-fast",
            "gpt-6.3-astra",
            true,
            Some("priority"),
        ),
    ] {
        let response = client
            .post(format!("{url}/v1/responses"))
            .json(&json!({"model":requested,"input":"synthetic","stream":false}))
            .send()
            .await
            .unwrap();
        let status = response.status();
        let text = response.text().await.unwrap();
        assert!(status.is_success(), "{requested}: {status} {text}");
        let (headers, body) = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(body["model"], expected);
        assert_eq!(body.get("service_tier").and_then(Value::as_str), tier);
        assert_eq!(
            headers.contains_key("x-openai-internal-codex-responses-lite"),
            lite,
            "{requested}"
        );
        assert_eq!(headers["authorization"], "Bearer synthetic-access");
    }
    for route in ["/v1/messages", "/v1/chat/completions"] {
        let mut request = json!({"model":"gpt-test-future-fast","stream":false,
                "messages":[{"role":"user","content":"synthetic"}]});
        if route == "/v1/messages" {
            request["max_tokens"] = json!(64);
        }
        let response = client
            .post(format!("{url}{route}"))
            .json(&request)
            .send()
            .await
            .unwrap();
        let status = response.status();
        let text = response.text().await.unwrap();
        assert!(status.is_success(), "{route}: {status} {text}");
        assert!(text.contains("synthetic ok"), "{route}: {text}");
        let (headers, body) = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(body["model"], "gpt-test-future");
        assert_eq!(body["service_tier"], "priority");
        assert!(headers.contains_key("x-openai-internal-codex-responses-lite"));
        assert!(body.get("client_metadata").is_some());
    }
    for full_lane in [false, true] {
        std::fs::write(
            dir.path().join("config.json"),
            json!({"codex":{"fullLane":full_lane}}).to_string(),
        )
        .unwrap();
        for (model, lite) in [("gpt-test-future", true), ("gpt-test-hidden", false)] {
            for route in ["/v1/responses", "/v1/messages"] {
                let body = if route == "/v1/responses" {
                    json!({"model":model,"input":"synthetic"})
                } else {
                    json!({"model":model,"max_tokens":64,"messages":[{"role":"user","content":"synthetic"}]})
                };
                let response = client
                    .post(format!("{url}{route}"))
                    .json(&body)
                    .send()
                    .await
                    .unwrap();
                assert!(
                    response.status().is_success(),
                    "{model} {route} fullLane={full_lane}"
                );
                let (headers, _) = tokio::time::timeout(Duration::from_secs(5), rx.recv())
                    .await
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    headers.contains_key("x-openai-internal-codex-responses-lite"),
                    lite,
                    "catalog lane must remain authoritative for {model} fullLane={full_lane}"
                );
            }
        }
    }
    std::fs::remove_file(dir.path().join("config.json")).unwrap();
    for rejected in [
        "gpt-test-denied",
        "gpt-test-incomplete",
        "gpt-test-forged-fast",
        "gpt-test-future-ultrafast",
        "gpt-test-future-fast-fast",
    ] {
        let response = client
            .post(format!("{url}/v1/responses"))
            .json(&json!({"model":rejected,"input":"synthetic"}))
            .send()
            .await
            .unwrap();
        assert!(response.status().is_client_error(), "{rejected}");
    }
    assert!(rx.try_recv().is_err());
    write_catalog(&dir, "gpt-test-added");
    tokio::time::sleep(Duration::from_millis(1100)).await;
    let listing = client
        .get(format!("{url}/v1/models"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(listing.contains("gpt-test-added"));
    assert!(!listing.contains("gpt-test-future"));
    let response = client
        .post(format!("{url}/v1/responses"))
        .json(&json!({"model":"gpt-test-added-fast","input":"synthetic"}))
        .send()
        .await
        .unwrap();
    assert!(response.status().is_success());
    let (_, body) = tokio::time::timeout(Duration::from_secs(5), rx.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(body["model"], "gpt-test-added");
    assert_eq!(body["service_tier"], "priority");
    std::fs::remove_file(dir.path().join("models_cache.json")).unwrap();
    tokio::time::sleep(Duration::from_millis(1100)).await;
    let response = client
        .post(format!("{url}/v1/responses"))
        .json(&json!({"model":"gpt-test-added","input":"synthetic"}))
        .send()
        .await
        .unwrap();
    assert!(response.status().is_client_error());
    let listing = client
        .get(format!("{url}/v1/models"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(!listing.contains("gpt-test-added"));
    assert!(listing.contains("gpt-6.1-terra"));
    upstream_task.abort();
}

type Captured = tokio::sync::mpsc::UnboundedReceiver<Value>;

/// Starts the proxy against a loopback upstream that records each request body.
async fn start_proxy_with_capture(dir: &TempDir) -> (Proxy, String, Captured) {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let upstream = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream_addr = upstream.local_addr().unwrap();
    let app = Router::new().route(
        "/responses",
        post(move |Json(body): Json<Value>| {
            let tx = tx.clone();
            async move {
                tx.send(body.clone()).unwrap();
                let item = json!({"type":"message","id":"msg_fixture","role":"assistant","status":"completed",
                    "content":[{"type":"output_text","text":"synthetic ok","annotations":[]}]});
                let completed = json!({"type":"response.completed","response":{
                    "id":"resp-fixture","object":"response","status":"completed","model":body["model"],
                    "output":[item],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}});
                let added = json!({"type":"response.output_item.added","output_index":0,"item":item});
                let delta = json!({"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"synthetic ok"});
                let done = json!({"type":"response.output_item.done","output_index":0,"item":item});
                (
                    [("content-type", "text/event-stream")],
                    format!("data: {added}\n\ndata: {delta}\n\ndata: {done}\n\ndata: {completed}\n\n"),
                )
            }
        }),
    );
    tokio::spawn(async move {
        axum::serve(upstream, app).await.unwrap();
    });
    std::fs::create_dir_all(dir.path().join("codex")).unwrap();
    std::fs::write(
        dir.path().join("codex/auth.json"),
        r#"{"access":"synthetic-access","refresh":"synthetic-refresh","expires":4102444800000}"#,
    )
    .unwrap();
    let reservation = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = reservation.local_addr().unwrap().port();
    drop(reservation);
    let mut proxy = Proxy(
        command(dir)
            .args(["serve", "--no-monitor", "--port", &port.to_string()])
            .env(
                "CCP_CODEX_BASE_URL",
                format!("http://{upstream_addr}/responses"),
            )
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let url = format!("http://127.0.0.1:{port}");
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    for _ in 0..150 {
        assert!(proxy.0.try_wait().unwrap().is_none(), "proxy exited");
        if client.get(format!("{url}/healthz")).send().await.is_ok() {
            return (proxy, url, rx);
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("proxy did not start");
}

fn developer_texts(body: &Value) -> Vec<String> {
    body["input"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|item| item["role"] == "developer")
        .flat_map(|item| item["content"].as_array().cloned().unwrap_or_default())
        .filter_map(|part| part["text"].as_str().map(str::to_string))
        .collect()
}

#[tokio::test]
async fn persistent_model_carries_the_codex_turn_budget_and_time_in_actual_process() {
    let dir = TempDir::new().unwrap();
    std::fs::write(
        dir.path().join("models_cache.json"),
        serde_json::to_vec(&json!({"models":[{
            "slug":"gpt-6.3-astra","supported_in_api":true,"visibility":"list","use_responses_lite":true,
            "model_messages":{"persistent_turn_budget":{
                "instructions":"Synthetic budget instructions.",
                "deadline_template":"The task deadline is {{ deadline }}.",
                "budget_seconds":86400,
                "refresh_interval_seconds":43200
            }}
        }]}))
        .unwrap(),
    )
    .unwrap();
    let (_proxy, url, mut rx) = start_proxy_with_capture(&dir).await;
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap();
    let send = |messages: Value| {
        client
            .post(format!("{url}/v1/messages"))
            .header("x-claude-code-session-id", "persistent-session")
            .json(
                &json!({"model":"gpt-6.3-astra-persistent","max_tokens":64,"stream":false,
                "messages":messages}),
            )
            .send()
    };

    let first_turn = json!([{"role":"user","content":"keep going"}]);
    let response = send(first_turn).await.unwrap();
    assert!(
        response.status().is_success(),
        "{}",
        response.text().await.unwrap()
    );
    let first = tokio::time::timeout(Duration::from_secs(5), rx.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(first["model"], "gpt-6.3-astra");
    assert_eq!(first["reasoning"]["effort"], "disabled");
    let texts = developer_texts(&first);
    let [.., budget, reminder] = texts.as_slice() else {
        panic!("missing persistent context: {texts:?}");
    };
    assert!(
        budget.starts_with(
            "<developer_instructions>Synthetic budget instructions.</developer_instructions>\n\nThe task deadline is "
        ),
        "{budget}"
    );
    assert!(
        reminder.starts_with("<current_time_reminder>It is "),
        "{reminder}"
    );
    let input = first["input"].as_array().unwrap();
    assert_eq!(
        input[input.len() - 1]["content"][0]["text"],
        reminder.as_str()
    );

    // A tool result continues the same turn, so the deadline does not move
    // even though the clock does.
    tokio::time::sleep(Duration::from_millis(1100)).await;
    let same_turn = json!([
        {"role":"user","content":"keep going"},
        {"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"Bash","input":{"command":"true"}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"ok"}]}
    ]);
    let response = send(same_turn).await.unwrap();
    assert!(
        response.status().is_success(),
        "{}",
        response.text().await.unwrap()
    );
    let second = tokio::time::timeout(Duration::from_secs(5), rx.recv())
        .await
        .unwrap()
        .unwrap();
    let second_texts = developer_texts(&second);
    let [.., second_budget, second_reminder] = second_texts.as_slice() else {
        panic!("missing persistent context: {second_texts:?}");
    };
    assert_eq!(second_budget, budget);
    assert_ne!(second_reminder, reminder);

    // A model without `-persistent` gets neither.
    let response = client
        .post(format!("{url}/v1/messages"))
        .json(
            &json!({"model":"gpt-6.3-astra","max_tokens":64,"stream":false,
            "messages":[{"role":"user","content":"hello"}]}),
        )
        .send()
        .await
        .unwrap();
    assert!(response.status().is_success());
    let plain = tokio::time::timeout(Duration::from_secs(5), rx.recv())
        .await
        .unwrap()
        .unwrap();
    assert!(plain["reasoning"].get("effort").is_none(), "{plain}");
    assert!(
        developer_texts(&plain)
            .iter()
            .all(|text| !text.contains("current_time_reminder") && !text.contains("task deadline")),
        "{plain}"
    );
}

#[tokio::test]
async fn daybreak_names_follow_the_cache_and_ask_for_daybreak_blue_on_every_route() {
    let dir = TempDir::new().unwrap();
    let entry = |slug: &str, cyber: Value| {
        json!({"slug":slug,"supported_in_api":true,"visibility":"list","use_responses_lite":true,
            "available_access_programs":{"cyber":cyber}})
    };
    std::fs::write(
        dir.path().join("models_cache.json"),
        serde_json::to_vec(&json!({"models":[
            entry("gpt-6-sol", json!(["standard","daybreak_blue"])),
            entry("gpt-6.1-terra", json!(["standard"])),
        ]}))
        .unwrap(),
    )
    .unwrap();

    let output = command(&dir).args(["models", "--full"]).output().unwrap();
    assert!(output.status.success());
    let listing = String::from_utf8(output.stdout).unwrap();
    for listed in ["gpt-6-sol-daybreak", "gpt-6-sol-fast-daybreak"] {
        assert!(listing.contains(listed), "{listed}: {listing}");
    }
    // The cache offers gpt-6.1-terra only the standard program, and a model the
    // cache does not describe gets no Daybreak name either.
    for absent in ["gpt-6.1-terra-daybreak", "gpt-6-luna-daybreak"] {
        assert!(!listing.contains(absent), "{absent}");
    }

    let (_proxy, url, mut rx) = start_proxy_with_capture(&dir).await;
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap();
    let daybreak_blue = json!({"cyber":"daybreak_blue"});
    let tests = [
        (
            "success: messages",
            "/v1/messages",
            json!({"model":"gpt-6-sol-daybreak","max_tokens":64,"stream":false,
                "messages":[{"role":"user","content":"synthetic"}]}),
            Some(&daybreak_blue),
            None,
        ),
        (
            "success: messages with a tier",
            "/v1/messages",
            json!({"model":"gpt-6-sol-fast-daybreak","max_tokens":64,"stream":false,
                "messages":[{"role":"user","content":"synthetic"}]}),
            Some(&daybreak_blue),
            Some("priority"),
        ),
        (
            "success: chat completions",
            "/v1/chat/completions",
            json!({"model":"gpt-6-sol-daybreak","stream":false,
                "messages":[{"role":"user","content":"synthetic"}]}),
            Some(&daybreak_blue),
            None,
        ),
        (
            "success: native responses replace the body's own program",
            "/v1/responses",
            json!({"model":"gpt-6-sol-daybreak","input":"synthetic","stream":false,
                "access_programs":{"cyber":"standard"}}),
            Some(&daybreak_blue),
            None,
        ),
        (
            "success: no suffix leaves the field out",
            "/v1/messages",
            json!({"model":"gpt-6-sol","max_tokens":64,"stream":false,
                "messages":[{"role":"user","content":"synthetic"}]}),
            None,
            None,
        ),
    ];
    for (name, route, request, program, tier) in tests {
        let response = client
            .post(format!("{url}{route}"))
            .json(&request)
            .send()
            .await
            .unwrap();
        let status = response.status();
        let text = response.text().await.unwrap();
        assert!(status.is_success(), "{name}: {status} {text}");
        let body = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(body["model"], "gpt-6-sol", "{name}");
        assert_eq!(body.get("access_programs"), program, "{name}");
        assert_eq!(
            body.get("service_tier").and_then(Value::as_str),
            tier,
            "{name}"
        );
    }

    // A model without Daybreak never reaches the upstream under a -daybreak
    // name: the request is refused instead of running without the program.
    for route in ["/v1/messages", "/v1/chat/completions", "/v1/responses"] {
        let request = if route == "/v1/responses" {
            json!({"model":"gpt-6.1-terra-daybreak","input":"synthetic"})
        } else {
            json!({"model":"gpt-6.1-terra-daybreak","max_tokens":64,
                "messages":[{"role":"user","content":"synthetic"}]})
        };
        let response = client
            .post(format!("{url}{route}"))
            .json(&request)
            .send()
            .await
            .unwrap();
        assert!(
            response.status().is_client_error(),
            "error: {route} answered {}",
            response.status()
        );
    }
    assert!(
        rx.try_recv().is_err(),
        "a refused Daybreak request reached the upstream"
    );

    // The handlers check the model the request finally goes to. A configured
    // model override without Daybreak refuses a routed -daybreak name.
    std::fs::write(
        dir.path().join("config.json"),
        json!({"codex":{"model":"gpt-6.1-terra"}}).to_string(),
    )
    .unwrap();
    for route in ["/v1/messages", "/v1/chat/completions"] {
        let mut request = json!({"model":"gpt-6-sol-daybreak",
            "messages":[{"role":"user","content":"synthetic"}]});
        if route == "/v1/messages" {
            request["max_tokens"] = json!(64);
        }
        let response = client
            .post(format!("{url}{route}"))
            .json(&request)
            .send()
            .await
            .unwrap();
        let status = response.status();
        let text = response.text().await.unwrap();
        assert_eq!(status, 400, "error: override on {route}: {text}");
        assert!(
            text.contains("Daybreak is unavailable for model gpt-6.1-terra"),
            "error: override on {route}: {text}"
        );
    }
    std::fs::remove_file(dir.path().join("config.json")).unwrap();

    // The web-search lane moves Luna to Sol; when the cache offers Daybreak on
    // Luna only, the native route refuses instead of sending Sol without it.
    std::fs::write(
        dir.path().join("models_cache.json"),
        serde_json::to_vec(&json!({"models":[
            entry("gpt-6-luna", json!(["standard","daybreak_blue"])),
            entry("gpt-6-sol", json!(["standard"])),
        ]}))
        .unwrap(),
    )
    .unwrap();
    // The proxy looks at the cache file at most once a second.
    tokio::time::sleep(Duration::from_millis(1_100)).await;
    let response = client
        .post(format!("{url}/v1/responses"))
        .json(&json!({"model":"gpt-6-luna-daybreak","input":"synthetic",
            "tools":[{"type":"web_search"}]}))
        .send()
        .await
        .unwrap();
    let status = response.status();
    let text = response.text().await.unwrap();
    assert_eq!(status, 400, "error: native web-search lane: {text}");
    assert!(
        text.contains("Daybreak is unavailable for model gpt-6-sol"),
        "error: native web-search lane: {text}"
    );
    assert!(
        rx.try_recv().is_err(),
        "a refused Daybreak request reached the upstream"
    );
}

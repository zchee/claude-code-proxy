use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::Mutex;
use std::thread;

use super::*;

fn discovery_json(issuer: &str) -> String {
    serde_json::json!({
        "issuer": issuer,
        "authorization_endpoint": format!("{issuer}/auth"),
        "token_endpoint": format!("{issuer}/api/v1/auth/keys"),
        "response_types_supported": ["code"],
        "grant_types_supported": ["authorization_code"],
        "code_challenge_methods_supported": ["S256"],
        "token_endpoint_auth_methods_supported": ["none"]
    })
    .to_string()
}

#[test]
fn validate_discovery_accepts_orcarouter_oidc_without_refresh_token() {
    let raw = discovery_json("https://www.orcarouter.ai");
    let parsed: Discovery = serde_json::from_str(&raw).unwrap();
    validate_discovery(&parsed, "https://www.orcarouter.ai").unwrap();
}

#[test]
fn validate_discovery_rejects_cross_origin_endpoints() {
    let mut parsed: Discovery =
        serde_json::from_str(&discovery_json("https://www.orcarouter.ai")).unwrap();
    parsed.token_endpoint = "https://evil.example/api/v1/auth/keys".to_string();
    assert!(validate_discovery(&parsed, "https://www.orcarouter.ai").is_err());
}

#[test]
fn authorize_url_uses_callback_url_app_name_and_scope() {
    let pkce = generate_pkce();
    let url = build_authorize_url(
        "https://www.orcarouter.ai/auth",
        "http://127.0.0.1:43210/auth/callback",
        &pkce,
        "state-123",
    )
    .unwrap();
    let parsed = Url::parse(&url).unwrap();
    let params: HashMap<_, _> = parsed.query_pairs().into_owned().collect();
    assert_eq!(
        params.get("callback_url").map(String::as_str),
        Some("http://127.0.0.1:43210/auth/callback")
    );
    assert_eq!(params.get("code_challenge").unwrap(), &pkce.challenge);
    assert_eq!(
        params.get("code_challenge_method").map(String::as_str),
        Some("S256")
    );
    assert_eq!(params.get("state").map(String::as_str), Some("state-123"));
    assert_eq!(
        params.get("app_name").map(String::as_str),
        Some("claude-code-proxy")
    );
    assert_eq!(params.get("scope").map(String::as_str), Some("api"));
    assert!(!params.contains_key("redirect_uri"));
}

#[test]
fn into_stored_auth_rejects_connector_scope_and_invalid_keys() {
    let connector = KeyExchangeResponse {
        key: "sk-orca-123".into(),
        user_id: Some("123".into()),
        scope: Some("connector".into()),
    };
    assert!(into_stored_auth(connector, "https://www.orcarouter.ai", 1).is_err());

    let bad_key = KeyExchangeResponse {
        key: "sk-orca-bad\n".into(),
        user_id: Some("123".into()),
        scope: Some("api".into()),
    };
    assert!(into_stored_auth(bad_key, "https://www.orcarouter.ai", 1).is_err());
}

struct TestRuntime {
    start: Instant,
    elapsed: Mutex<Duration>,
    sleeps: Mutex<Vec<Duration>>,
}

impl Default for TestRuntime {
    fn default() -> Self {
        Self {
            start: Instant::now(),
            elapsed: Mutex::new(Duration::ZERO),
            sleeps: Mutex::new(Vec::new()),
        }
    }
}

impl DeviceRuntime for TestRuntime {
    fn monotonic_now(&self) -> Instant {
        self.start + *self.elapsed.lock().unwrap()
    }

    fn unix_time_ms(&self) -> u64 {
        1_794_274_189_000
    }

    fn sleep(&self, duration: Duration) {
        self.sleeps.lock().unwrap().push(duration);
        *self.elapsed.lock().unwrap() += duration;
    }
}

fn spawn_device_server(device_body: String, token_responses: Vec<(u16, String)>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    thread::spawn(move || {
        let mut token_idx = 0usize;
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let mut buf = [0_u8; 4096];
            let read = stream.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..read]);
            let path = req
                .lines()
                .next()
                .and_then(|line| line.split_whitespace().nth(1))
                .unwrap_or("");
            let (status, body) = if path == "/api/v1/auth/device/code" {
                (200_u16, device_body.clone())
            } else {
                let res = token_responses
                    .get(token_idx)
                    .cloned()
                    .unwrap_or((400, r#"{"error":"expired_token"}"#.into()));
                token_idx += 1;
                res
            };
            let http = format!(
                "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(http.as_bytes());
            if path == "/api/v1/auth/device/token" && token_idx >= token_responses.len() {
                break;
            }
        }
    });
    base
}

#[test]
fn device_login_handles_pending_slow_down_and_persists_key() {
    let host_placeholder = ArcServer::new();
    let device_body = serde_json::json!({
        "device_code": "dev-123",
        "user_code": "BCDF-GHJK",
        "verification_uri": format!("{}/device", host_placeholder.base),
        "verification_uri_complete": format!("{}/device?code=BCDF-GHJK", host_placeholder.base),
        "expires_in": 600,
        "interval": 2
    })
    .to_string();
    let base = host_placeholder.base.clone();
    host_placeholder.serve(
        device_body,
        vec![
            (400, r#"{"error":"authorization_pending"}"#.into()),
            (400, r#"{"error":"slow_down"}"#.into()),
            (
                200,
                r#"{"key":"sk-orca-device-minted-key","user_id":"42","scope":"api"}"#.into(),
            ),
        ],
    );

    let store = AuthStore::in_memory();
    let client = blocking_client(&base).unwrap();
    let runtime = TestRuntime::default();
    let auth = device_login_with(&base, &store, &client, &runtime).unwrap();
    assert_eq!(auth.key, "sk-orca-device-minted-key");
    assert_eq!(auth.user_id.as_deref(), Some("42"));
    assert_eq!(auth.scope, "api");
    assert_eq!(
        *runtime.sleeps.lock().unwrap(),
        vec![
            Duration::from_secs(2),
            Duration::from_secs(2),
            Duration::from_secs(7),
        ]
    );
    assert_eq!(
        store.load().unwrap().unwrap().key,
        "sk-orca-device-minted-key"
    );
}

struct ArcServer {
    listener: Option<TcpListener>,
    base: String,
}

impl ArcServer {
    fn new() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        Self {
            listener: Some(listener),
            base,
        }
    }

    fn serve(mut self, device_body: String, token_responses: Vec<(u16, String)>) {
        let listener = self.listener.take().unwrap();
        thread::spawn(move || {
            let mut token_idx = 0usize;
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                let mut buf = [0_u8; 4096];
                let read = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..read]);
                let path = req
                    .lines()
                    .next()
                    .and_then(|line| line.split_whitespace().nth(1))
                    .unwrap_or("");
                let (status, body) = if path == "/api/v1/auth/device/code" {
                    (200_u16, device_body.clone())
                } else {
                    let res = token_responses
                        .get(token_idx)
                        .cloned()
                        .unwrap_or((400, r#"{"error":"expired_token"}"#.into()));
                    token_idx += 1;
                    res
                };
                let http = format!(
                    "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(http.as_bytes());
                if path == "/api/v1/auth/device/token" && token_idx >= token_responses.len() {
                    break;
                }
            }
        });
    }
}

#[test]
fn device_login_rejects_cross_origin_verification_uri() {
    let base = spawn_device_server(
        serde_json::json!({
            "device_code": "dev-123",
            "user_code": "BCDF-GHJK",
            "verification_uri": "https://phishing.example/device"
        })
        .to_string(),
        vec![],
    );
    let store = AuthStore::in_memory();
    let client = blocking_client(&base).unwrap();
    let err = device_login_with(&base, &store, &client, &TestRuntime::default()).unwrap_err();
    assert!(err.to_string().contains("outside the configured"), "{err}");
    assert!(store.load().unwrap().is_none());
}

#[test]
fn corrupt_auth_file_returns_an_error_instead_of_none() {
    let temp = tempfile::TempDir::new().unwrap();
    let primary = temp.path().join("auth.json");
    fs::write(&primary, "{not json").unwrap();
    let store = AuthStore::at_paths(&primary, &primary);
    assert!(store.load().is_err());
}

#[test]
fn debug_redacts_stored_key() {
    let auth = StoredAuth {
        key: "sk-orca-secret-9999".into(),
        user_id: Some("42".into()),
        scope: "api".into(),
        obtained_at_ms: 1000,
        oauth_host: "https://www.orcarouter.ai".into(),
    };
    let rendered = format!("{auth:?}");
    assert!(!rendered.contains("sk-orca-secret-9999"), "{rendered}");
    assert!(rendered.contains("<redacted>"), "{rendered}");
}

fn read_http_request(stream: &mut TcpStream) -> String {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let mut buf = Vec::new();
    let mut chunk = [0_u8; 1024];
    let mut expected_len = None;
    let mut header_end = None;
    loop {
        let n = stream.read(&mut chunk).unwrap_or(0);
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
        if header_end.is_none()
            && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
        {
            let end = pos + 4;
            header_end = Some(end);
            let headers = String::from_utf8_lossy(&buf[..end]);
            expected_len = headers.lines().find_map(|line| {
                let (name, val) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| val.trim().parse::<usize>().ok())
                    .flatten()
            });
        }
        if let Some(end) = header_end {
            let content_len = expected_len.unwrap_or(0);
            if buf.len() >= end + content_len {
                break;
            }
        }
    }
    String::from_utf8_lossy(&buf).into_owned()
}

#[test]
fn pkce_callback_ignores_noise_checks_state_and_exchanges_code() {
    let pkce = generate_pkce();
    let expected_verifier = pkce.verifier.clone();

    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", server.local_addr().unwrap());
    let base_for_server = base.clone();
    let server_handle = thread::spawn(move || {
        for _ in 0..2 {
            let (mut stream, _) = server.accept().unwrap();
            let req = read_http_request(&mut stream);
            let first_line = req.lines().next().unwrap_or("");
            let (status, body) = if first_line.starts_with("GET /.well-known/openid-configuration")
            {
                ("200 OK", discovery_json(&base_for_server))
            } else if first_line.starts_with("POST /api/v1/auth/keys") {
                let (_, req_body) = req.split_once("\r\n\r\n").unwrap_or(("", ""));
                let parsed: serde_json::Value = serde_json::from_str(req_body).unwrap();
                assert_eq!(parsed["code"], "code-xyz");
                assert_eq!(parsed["code_verifier"], expected_verifier);
                (
                    "200 OK",
                    r#"{"key":"sk-orca-pkce-minted-key","user_id":"84","scope":"api"}"#.to_string(),
                )
            } else {
                panic!("unexpected request: {first_line}");
            };
            let http = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(http.as_bytes()).unwrap();
        }
    });

    let cb_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    cb_listener.set_nonblocking(true).unwrap();
    let cb_addr = cb_listener.local_addr().unwrap();

    let client_thread = thread::spawn(move || {
        let mut s1 = TcpStream::connect(cb_addr).unwrap();
        s1.write_all(b"GET /favicon.ico HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            .unwrap();
        s1.flush().unwrap();
        let mut resp1 = String::new();
        s1.read_to_string(&mut resp1).unwrap();
        assert!(resp1.starts_with("HTTP/1.1 404 Not Found"), "{resp1}");

        let mut s2 = TcpStream::connect(cb_addr).unwrap();
        s2.write_all(
            b"GET /auth/callback?code=code-xyz&state=state-ok HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        )
        .unwrap();
        s2.flush().unwrap();
        let mut resp2 = String::new();
        s2.read_to_string(&mut resp2).unwrap();
        assert!(resp2.starts_with("HTTP/1.1 200 OK"), "{resp2}");
    });

    let client = blocking_client(&base).unwrap();
    let discovery = discover(&client, &base).unwrap();
    let code = wait_for_callback(&cb_listener, "state-ok", Duration::from_secs(5)).unwrap();
    assert_eq!(code, "code-xyz");
    let minted = exchange_code(&client, &discovery.token_endpoint, &code, &pkce).unwrap();
    let auth = into_stored_auth(minted, &base, 1234).unwrap();
    assert_eq!(auth.key, "sk-orca-pkce-minted-key");
    assert_eq!(auth.user_id.as_deref(), Some("84"));

    client_thread.join().unwrap();
    server_handle.join().unwrap();

    let bad_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    bad_listener.set_nonblocking(true).unwrap();
    let bad_addr = bad_listener.local_addr().unwrap();
    let bad_thread = thread::spawn(move || {
        let mut s = TcpStream::connect(bad_addr).unwrap();
        s.write_all(
            b"GET /auth/callback?code=code-xyz&state=wrong HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        )
        .unwrap();
        s.flush().unwrap();
        let mut resp = String::new();
        let _ = s.read_to_string(&mut resp);
    });
    let err = wait_for_callback(&bad_listener, "state-ok", Duration::from_secs(5)).unwrap_err();
    assert!(err.to_string().contains("invalid"), "{err}");
    bad_thread.join().unwrap();
}

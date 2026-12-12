use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use axum::{Router, extract::Request, http::HeaderMap, response::IntoResponse, routing::get};
use serde_json::json;
use tokio::{net::TcpListener, task::JoinHandle};

use super::*;
use crate::providers::ollama::config::resolve_ollama_config;

const SYNTHETIC_KEY: &str = "Synthetic-Ollama-key-0123456789-abcdefghij";

/// Entries in the shape of Ollama Cloud's `/api/tags`: completion models
/// with and without vision, a model that only decides (no completion), an
/// entry without `capabilities` (the documented schema), a tagged name,
/// an entry known only by `name`, and a duplicate.
fn tags() -> Value {
    json!({"models": [
        {"name": "glm-5.3-flash", "model": "glm-5.3-flash", "capabilities": ["completion", "thinking", "tools"]},
        {"name": "gemma4:31b", "model": "gemma4:31b", "capabilities": ["completion", "thinking", "tools", "vision"]},
        {"name": "clef:27b", "model": "clef:27b", "capabilities": ["decision", "vision"]},
        {"name": "deepseek-v4.1-flash", "model": "deepseek-v4.1-flash"},
        {"name": "beam", "capabilities": ["completion"]},
        {"name": "shown-by-model", "model": "kimi-k3", "capabilities": ["completion"]},
        {"name": "glm-5.3-flash", "model": "glm-5.3-flash", "capabilities": ["completion"]},
        {"name": "", "model": "", "capabilities": ["completion"]},
        {"name": "no-capability-list", "capabilities": "completion"}
    ]})
}

#[test]
fn parse_keeps_completion_models_and_those_without_capabilities_sorted_once() {
    assert_eq!(
        parse(tags().to_string().as_bytes()).unwrap(),
        vec![
            "ollama/beam",
            "ollama/deepseek-v4.1-flash",
            "ollama/gemma4:31b",
            "ollama/glm-5.3-flash",
            "ollama/kimi-k3",
            "ollama/no-capability-list",
        ]
    );
    assert_eq!(parse(br#"{"models":[]}"#).unwrap(), Vec::<String>::new());
    for unreadable in [
        b"not json".as_slice(),
        br#"{"models":null}"#,
        br#"{"data":[]}"#,
        br#"[]"#,
    ] {
        assert_eq!(
            parse(unreadable),
            None,
            "{}",
            String::from_utf8_lossy(unreadable)
        );
    }
}

#[test]
fn parse_drops_an_entry_whose_name_holds_a_control_character() {
    let body = json!({"models": [
        {"name": "escape", "model": "glm\u{1b}[2J", "capabilities": ["completion"]},
        {"name": "csi", "model": "glm\u{9b}2J", "capabilities": ["completion"]},
        {"name": "line\nbreak", "capabilities": ["completion"]},
        {"name": "tab\tname"},
        {"name": "nul\u{0}name"},
        {"model": "delete\u{7f}", "capabilities": ["completion"]},
        {"name": "kept-by-model", "model": "kept", "capabilities": ["completion"]},
        {"model": "caf\u{e9}:latest"}
    ]});
    // The entry whose `model` holds an escape is dropped, not listed under
    // its `name`; a non-ASCII letter is not a control character.
    assert_eq!(
        parse(body.to_string().as_bytes()).unwrap(),
        vec!["ollama/caf\u{e9}:latest", "ollama/kept"]
    );
}

fn key() -> OllamaApiKey {
    let env = HashMap::from([
        ("OLLAMA_API_KEY".to_string(), SYNTHETIC_KEY.to_string()),
        (
            "CCP_OLLAMA_BASE_URL".to_string(),
            "http://127.0.0.1:9".to_string(),
        ),
    ]);
    resolve_ollama_config(&env, None)
        .expect("on")
        .expect("valid")
        .api_key
        .expect("key")
}

struct Upstream {
    url: String,
    seen: Arc<Mutex<Vec<HeaderMap>>>,
    task: JoinHandle<()>,
}

impl Drop for Upstream {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// A loopback server whose `/api/tags` answers with `answer`, recording the
/// headers of each request.
async fn upstream(
    answer: impl Fn() -> axum::response::Response + Clone + Send + Sync + 'static,
) -> Upstream {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let seen = Arc::new(Mutex::new(Vec::new()));
    let recorded = seen.clone();
    let router = Router::new().route(
        "/api/tags",
        get(move |request: Request| {
            let answer = answer.clone();
            let recorded = recorded.clone();
            async move {
                recorded.lock().unwrap().push(request.headers().clone());
                answer()
            }
        }),
    );
    let task = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    Upstream { url, seen, task }
}

fn client() -> reqwest::Client {
    crate::providers::ollama::client::build_client("http://127.0.0.1:9").unwrap()
}

#[tokio::test]
async fn fetch_sends_the_key_as_a_bearer_token_and_lists_the_prefixed_names() {
    let upstream = upstream(|| axum::Json(tags()).into_response()).await;
    let models = fetch(&client(), &upstream.url, &key()).await.unwrap();
    assert_eq!(models.len(), 6, "{models:?}");
    assert!(models.iter().any(|name| name == "ollama/glm-5.3-flash"));
    assert!(!models.iter().any(|name| name == "ollama/clef:27b"));
    let seen = upstream.seen.lock().unwrap();
    assert_eq!(seen.len(), 1);
    assert_eq!(
        seen[0]["authorization"],
        format!("Bearer {SYNTHETIC_KEY}").as_str()
    );
}

#[tokio::test]
async fn fetch_failures_name_the_key_setting_or_the_status_and_never_the_key() {
    for (status, expected) in [
        (
            401,
            "rejected the API key from OLLAMA_API_KEY (HTTP 401); check it, or create one at https://ollama.com/settings/keys",
        ),
        (
            403,
            "rejected the API key from OLLAMA_API_KEY (HTTP 403); check it, or create one at https://ollama.com/settings/keys",
        ),
        (500, "answered HTTP 500"),
        (404, "answered HTTP 404"),
    ] {
        let upstream = upstream(move || {
            (
                StatusCode::from_u16(status).unwrap(),
                format!("echo {SYNTHETIC_KEY}"),
            )
                .into_response()
        })
        .await;
        let error = fetch(&client(), &upstream.url, &key()).await.unwrap_err();
        assert_eq!(
            error,
            format!("Ollama Cloud at {} {expected}", upstream.url),
            "{status}"
        );
        assert!(!error.contains(SYNTHETIC_KEY));
    }

    let upstream = upstream(|| "not a model list".into_response()).await;
    let error = fetch(&client(), &upstream.url, &key()).await.unwrap_err();
    assert_eq!(
        error,
        format!(
            "Ollama Cloud at {} returned a model list the proxy cannot read",
            upstream.url
        )
    );

    // Nothing listens on a port that was just released.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let closed = format!("http://{}", listener.local_addr().unwrap());
    drop(listener);
    let error = fetch(&client(), &closed, &key()).await.unwrap_err();
    assert_eq!(error, format!("Could not reach Ollama Cloud at {closed}"));
}

#[tokio::test]
async fn fetch_gives_up_after_three_seconds() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let router = Router::new().route(
        "/api/tags",
        get(|| async {
            tokio::time::sleep(Duration::from_secs(60)).await;
            axum::Json(tags())
        }),
    );
    let task = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let started = std::time::Instant::now();
    let error = fetch(&client(), &url, &key()).await.unwrap_err();
    task.abort();
    assert_eq!(
        error,
        format!("Ollama Cloud at {url} did not answer within 3s")
    );
    // Under load it may take longer, never shorter.
    assert!(started.elapsed() >= Duration::from_secs(3));
}

fn models(names: &[&str]) -> Vec<String> {
    names.iter().map(|name| (*name).to_string()).collect()
}

#[test]
fn a_list_read_is_reused_for_less_than_three_hundred_seconds() {
    let start = Instant::now();
    let mut cache = CatalogCache::default();
    assert_eq!(cache.cached(start), None, "nothing read yet");
    assert_eq!(cache.models(), Vec::<String>::new());
    assert_eq!(
        cache.record(Ok(models(&["ollama/a", "ollama/b"])), start),
        Ok(None)
    );
    assert_eq!(cache.models(), models(&["ollama/a", "ollama/b"]));
    assert_eq!(cache.cached(start), Some(Ok(None)));
    assert_eq!(
        cache.cached(start + Duration::from_millis(299_999)),
        Some(Ok(None))
    );
    assert_eq!(cache.cached(start + Duration::from_secs(300)), None);
    assert_eq!(cache.cached(start + Duration::from_secs(301)), None);
}

#[test]
fn a_failure_is_answered_again_for_less_than_thirty_seconds() {
    let start = Instant::now();
    let mut cache = CatalogCache::default();
    let error = "Ollama Cloud at http://127.0.0.1:9 answered HTTP 500".to_string();
    assert_eq!(cache.record(Err(error.clone()), start), Err(error.clone()));
    assert_eq!(cache.models(), Vec::<String>::new());
    assert_eq!(cache.cached(start), Some(Err(error.clone())));
    assert_eq!(
        cache.cached(start + Duration::from_millis(29_999)),
        Some(Err(error.clone()))
    );
    assert_eq!(cache.cached(start + Duration::from_secs(30)), None);
}

#[test]
fn a_failure_after_a_list_keeps_that_list_with_a_caveat() {
    let start = Instant::now();
    let mut cache = CatalogCache::default();
    cache
        .record(Ok(models(&["ollama/glm-5.3-flash"])), start)
        .unwrap();
    let later = start + Duration::from_secs(400);
    assert_eq!(cache.cached(later), None, "the list expired");
    let caveat = Ok(Some(
        "listed earlier; the latest read of the list failed: Ollama Cloud at http://127.0.0.1:9 answered HTTP 502"
            .to_string(),
    ));
    assert_eq!(
        cache.record(
            Err("Ollama Cloud at http://127.0.0.1:9 answered HTTP 502".to_string()),
            later
        ),
        caveat
    );
    assert_eq!(cache.models(), models(&["ollama/glm-5.3-flash"]));
    assert_eq!(
        cache.cached(later + Duration::from_secs(29)),
        Some(caveat.clone())
    );
    assert_eq!(cache.cached(later + Duration::from_secs(30)), None);
    // A later success replaces the list and drops the caveat.
    let recovered = later + Duration::from_secs(31);
    assert_eq!(
        cache.record(Ok(models(&["ollama/beam"])), recovered),
        Ok(None)
    );
    assert_eq!(cache.models(), models(&["ollama/beam"]));
    assert_eq!(cache.cached(recovered), Some(Ok(None)));
}

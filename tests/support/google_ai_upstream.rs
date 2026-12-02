use std::{
    collections::VecDeque,
    io,
    net::{IpAddr, SocketAddr},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use axum::{
    Router,
    body::{Body, Bytes, to_bytes},
    extract::{Request, State},
    http::{HeaderMap, Method, StatusCode, Uri},
    response::Response,
};
use futures_util::stream;
use serde_json::Value;
use tokio::{net::TcpListener, sync::oneshot, task::JoinHandle, time::sleep};

/// One request as seen on the upstream wire.
#[derive(Clone)]
pub(super) struct Arrival {
    pub(super) method: Method,
    pub(super) uri: Uri,
    pub(super) headers: HeaderMap,
    pub(super) body: Bytes,
    pub(super) at: Instant,
}

/// Actions performed incrementally on an upstream HTTP body.
pub(super) enum Action {
    Send(Bytes),
    Pause(Duration),
    Gate(oneshot::Sender<()>, oneshot::Receiver<()>),
    Hold,
    Cut,
}

/// A reply for one request, including its status, headers, and body script.
pub(super) struct Reply {
    status: StatusCode,
    headers: HeaderMap,
    actions: VecDeque<Action>,
}

impl Reply {
    /// Sends an SSE response with the given body actions.
    pub(super) fn sse(actions: impl IntoIterator<Item = Action>) -> Self {
        Self::new(StatusCode::OK, "text/event-stream", actions)
    }

    /// Sends a single application/json body.
    pub(super) fn json(status: StatusCode, data: impl Into<Bytes>) -> Self {
        Self::new(status, "application/json", [Action::Send(data.into())])
    }

    /// Sends a response with an explicitly scripted body.
    pub(super) fn new(
        status: StatusCode,
        content_type: &'static str,
        actions: impl IntoIterator<Item = Action>,
    ) -> Self {
        Self {
            status,
            headers: HeaderMap::from_iter([(
                axum::http::header::CONTENT_TYPE,
                content_type.parse().unwrap(),
            )]),
            actions: actions.into_iter().collect(),
        }
    }

    /// Sets the upstream Retry-After header.
    pub(super) fn retry_after(mut self, value: &str) -> Self {
        self.headers
            .insert(axum::http::header::RETRY_AFTER, value.parse().unwrap());
        self
    }
}

/// Encodes the JSON body of an upstream SSE frame without adding an event name.
pub(super) fn frame(value: Value) -> Action {
    Action::Send(format!("data: {value}\n\n").into())
}

#[derive(Default)]
struct Script {
    replies: VecDeque<Reply>,
    arrivals: Vec<Arrival>,
}

/// Scripted local HTTP endpoint. Records even unexpected arrivals.
pub(super) struct Upstream {
    address: SocketAddr,
    script: Arc<Mutex<Script>>,
    task: JoinHandle<()>,
}

impl Upstream {
    /// Binds a new ephemeral port on the given loopback IP.
    pub(super) async fn start(ip: IpAddr, replies: impl IntoIterator<Item = Reply>) -> Self {
        assert!(ip.is_loopback(), "test upstream must stay on loopback");
        let listener = TcpListener::bind((ip, 0))
            .await
            .expect("bind loopback upstream");
        let address = listener.local_addr().unwrap();
        let script = Arc::new(Mutex::new(Script {
            replies: replies.into_iter().collect(),
            ..Script::default()
        }));
        let app = Router::new()
            .fallback(serve_reply)
            .with_state(script.clone());
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Self {
            address,
            script,
            task,
        }
    }

    /// Returns a URL with a prefix to check that the provider appends its path.
    pub(super) fn url(&self) -> String {
        format!("http://{}/synthetic-prefix", self.address)
    }

    /// Returns a snapshot in arrival order.
    pub(super) fn arrivals(&self) -> Vec<Arrival> {
        self.script.lock().unwrap().arrivals.clone()
    }
}

impl Drop for Upstream {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn serve_reply(State(state): State<Arc<Mutex<Script>>>, request: Request) -> Response {
    let at = Instant::now();
    let (parts, body) = request.into_parts();
    let body = to_bytes(body, 2 * 1024 * 1024)
        .await
        .expect("read synthetic upstream request");
    let reply = {
        let mut script = state.lock().unwrap();
        script.arrivals.push(Arrival {
            method: parts.method,
            uri: parts.uri,
            headers: parts.headers,
            body,
            at,
        });
        script.replies.pop_front()
    };
    let Some(reply) = reply else {
        return Response::builder()
            .status(StatusCode::BAD_REQUEST)
            .body(Body::from("Unexpected upstream request"))
            .unwrap();
    };
    let body = stream::unfold(reply.actions, |mut actions| async move {
        while let Some(action) = actions.pop_front() {
            match action {
                Action::Send(bytes) => return Some((Ok(bytes), actions)),
                Action::Pause(duration) => sleep(duration).await,
                Action::Gate(entered, release) => {
                    let _ = entered.send(());
                    let _ = release.await;
                }
                Action::Hold => std::future::pending::<()>().await,
                Action::Cut => {
                    actions.clear();
                    return Some((
                        Err(io::Error::new(
                            io::ErrorKind::ConnectionReset,
                            "synthetic connection cut",
                        )),
                        actions,
                    ));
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

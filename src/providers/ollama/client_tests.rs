use std::convert::Infallible;

use http::{HeaderMap, HeaderValue};
use tokio::time::{Instant, sleep};

use super::*;

/// A stream that yields `chunks`, each after its own delay, measured from
/// the moment the chunk is asked for. `None` as a delay never yields.
fn delayed(
    chunks: Vec<(Option<Duration>, &'static str)>,
) -> impl Stream<Item = Result<Bytes, Infallible>> + Send + 'static {
    futures_util::stream::unfold(chunks.into_iter(), |mut chunks| async move {
        let (delay, chunk) = chunks.next()?;
        match delay {
            Some(delay) => sleep(delay).await,
            None => std::future::pending::<()>().await,
        }
        Some((Ok(Bytes::from_static(chunk.as_bytes())), chunks))
    })
}

#[tokio::test(start_paused = true)]
async fn the_default_idle_deadline_is_three_hundred_seconds_of_waiting() {
    assert_eq!(Timings::default().idle, Duration::from_secs(300));
    let idle = Timings::default().idle;

    // A chunk 299 seconds after the previous one passes.
    let started = Instant::now();
    let chunks: Vec<_> = idle_bounded(
        delayed(vec![
            (Some(Duration::from_secs(299)), "first"),
            (Some(Duration::from_secs(299)), "second"),
        ]),
        idle,
    )
    .collect()
    .await;
    assert_eq!(
        chunks,
        vec![
            Ok(Bytes::from_static(b"first")),
            Ok(Bytes::from_static(b"second"))
        ]
    );
    assert_eq!(started.elapsed(), Duration::from_secs(598));

    // Nothing for 300 seconds ends the stream with an error, at exactly 300
    // seconds of virtual time, and nothing follows it.
    let started = Instant::now();
    let mut stream = std::pin::pin!(idle_bounded(
        delayed(vec![
            (Some(Duration::from_secs(1)), "first"),
            (None, "never")
        ]),
        idle,
    ));
    assert_eq!(stream.next().await, Some(Ok(Bytes::from_static(b"first"))));
    let waiting = Instant::now();
    assert_eq!(stream.next().await, Some(Err(BodyError::Idle(idle))));
    assert_eq!(waiting.elapsed(), Duration::from_secs(300));
    assert_eq!(started.elapsed(), Duration::from_secs(301));
    assert_eq!(stream.next().await, None);
}

#[tokio::test(start_paused = true)]
async fn a_slow_reader_does_not_count_against_the_upstream() {
    let idle = Duration::from_secs(300);
    let mut stream = std::pin::pin!(idle_bounded(
        delayed(vec![
            (Some(Duration::ZERO), "first"),
            (Some(Duration::from_secs(200)), "second"),
            (Some(Duration::ZERO), "third"),
        ]),
        idle,
    ));
    assert_eq!(stream.next().await, Some(Ok(Bytes::from_static(b"first"))));
    // The client takes far longer than the deadline to ask for more. The
    // upstream's own 200 seconds start when it is asked.
    sleep(Duration::from_secs(1_000)).await;
    assert_eq!(stream.next().await, Some(Ok(Bytes::from_static(b"second"))));
    sleep(Duration::from_secs(1_000)).await;
    assert_eq!(stream.next().await, Some(Ok(Bytes::from_static(b"third"))));
    assert_eq!(stream.next().await, None);
}

#[tokio::test]
async fn a_broken_connection_ends_the_stream_after_one_error() {
    let upstream = futures_util::stream::iter(vec![
        Ok(Bytes::from_static(b"before")),
        Err("synthetic transport error"),
        Ok(Bytes::from_static(b"after")),
    ]);
    let items: Vec<_> = idle_bounded(upstream, Duration::from_secs(1))
        .collect()
        .await;
    assert_eq!(
        items,
        vec![Ok(Bytes::from_static(b"before")), Err(BodyError::Broken)]
    );
}

#[tokio::test]
async fn read_body_joins_chunks_and_maps_each_way_it_can_fail() {
    let whole = read_body(futures_util::stream::iter(vec![
        Ok(Bytes::from_static(b"{\"a\":")),
        Ok(Bytes::from_static(b"1}")),
    ]))
    .await
    .unwrap();
    assert_eq!(whole, b"{\"a\":1}");

    let broken = read_body(futures_util::stream::iter(vec![
        Ok(Bytes::from_static(b"{")),
        Err(BodyError::Broken),
    ]))
    .await
    .unwrap_err();
    assert_eq!(broken.status, http::StatusCode::BAD_GATEWAY);
    assert_eq!(broken.message, "The Ollama Cloud response broke off");

    let idle = read_body(futures_util::stream::iter(vec![Err(BodyError::Idle(
        Duration::from_millis(200),
    ))]))
    .await
    .unwrap_err();
    assert_eq!(idle.status, http::StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(
        idle.message,
        "Ollama Cloud sent nothing for 0.2s while the response was read"
    );

    // Exactly the limit is read; one byte more is refused.
    let limit = MAX_BUFFERED_RESPONSE_BYTES;
    let at_limit = read_body(futures_util::stream::iter(vec![
        Ok(Bytes::from(vec![b'a'; limit - 1])),
        Ok(Bytes::from_static(b"b")),
    ]))
    .await
    .unwrap();
    assert_eq!(at_limit.len(), limit);
    let over = read_body(futures_util::stream::iter(vec![
        Ok(Bytes::from(vec![b'a'; limit])),
        Ok(Bytes::from_static(b"b")),
    ]))
    .await
    .unwrap_err();
    assert_eq!(over.status, http::StatusCode::BAD_GATEWAY);
    assert_eq!(over.message, "The Ollama Cloud response exceeds 16 MiB");
}

#[test]
fn the_media_type_alone_decides_whether_a_body_is_a_stream() {
    let cases = [
        (Some("text/event-stream"), true),
        (Some("text/event-stream; charset=utf-8"), true),
        (Some("Text/Event-Stream ;charset=UTF-8"), true),
        (Some("application/json"), false),
        (Some("text/html; charset=utf-8"), false),
        (Some("text/event-streamx"), false),
        (None, false),
    ];
    for (content_type, expected) in cases {
        let mut headers = HeaderMap::new();
        if let Some(content_type) = content_type {
            headers.insert(
                http::header::CONTENT_TYPE,
                HeaderValue::from_static(content_type),
            );
        }
        assert_eq!(is_event_stream(&headers), expected, "{content_type:?}");
    }
}

#[test]
fn clients_build_for_a_loopback_and_for_an_https_server() {
    for base_url in [
        "http://127.0.0.1:11434",
        "http://[::1]:8080",
        "https://ollama.com",
    ] {
        assert!(build_client(base_url).is_ok(), "{base_url}");
    }
    assert_eq!(
        Timings::default(),
        Timings {
            response_header: Duration::from_secs(300),
            error_body: Duration::from_secs(10),
            idle: Duration::from_secs(300),
        }
    );
}

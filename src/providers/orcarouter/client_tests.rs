use super::*;

#[test]
fn is_event_stream_ignores_parameters_and_case() {
    let mut headers = http::HeaderMap::new();
    headers.insert(
        http::header::CONTENT_TYPE,
        "TEXT/EVENT-STREAM; charset=utf-8".parse().unwrap(),
    );
    assert!(is_event_stream(&headers));

    headers.insert(
        http::header::CONTENT_TYPE,
        "application/json".parse().unwrap(),
    );
    assert!(!is_event_stream(&headers));
}

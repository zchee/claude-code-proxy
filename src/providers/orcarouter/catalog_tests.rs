use serde_json::json;

use super::*;

#[test]
fn parse_filters_non_chat_models_and_normalizes_router_ids() {
    let body = json!({
        "object": "list",
        "data": [
            {"id": "orcarouter/auto", "supported_endpoint_types": ["openai", "openai-response", "anthropic", "gemini"]},
            {"id": "orcarouter/fusion", "supported_endpoint_types": ["anthropic", "openai"]},
            {"id": "orcarouter/my-custom", "supported_endpoint_types": ["anthropic", "openai"]},
            {"id": "anthropic/claude-opus-5", "supported_endpoint_types": ["openai", "anthropic"]},
            {"id": "gpt-5.6-luna", "supported_endpoint_types": ["openai", "openai-response"]},
            {"id": "oc-glm-5-4-economy"},
            {"id": "openai/gpt-image-1", "supported_endpoint_types": ["image-generation"]},
            {"id": "kling/kling-v3", "supported_endpoint_types": ["openai-video"]},
            {"id": "openai/text-embedding-3-small", "supported_endpoint_types": ["embeddings"]},
            {"id": "typesafe/jev-1.14", "supported_endpoint_types": ["systemone"]},
            {"id": "google/gemini-3-pro-image-preview", "supported_endpoint_types": ["gemini"]},
            {"id": "bad\nmodel", "supported_endpoint_types": ["anthropic"]},
            {"id": "  ", "supported_endpoint_types": ["anthropic"]}
        ]
    });
    let parsed = parse(body.to_string().as_bytes()).unwrap();
    assert_eq!(
        parsed,
        vec![
            "orcarouter/anthropic/claude-opus-5",
            "orcarouter/auto",
            "orcarouter/fusion",
            "orcarouter/gpt-5.6-luna",
            "orcarouter/oc-glm-5-4-economy",
            "orcarouter/orcarouter/my-custom",
        ]
    );
}

#[test]
fn cache_invalidates_when_key_changes_and_keeps_stale_list_on_failure() {
    let mut cache = CatalogCache::default();
    let k1 = Some([1u8; 32]);
    let k2 = Some([2u8; 32]);
    let t0 = Instant::now();

    cache.sync_key(k1);
    assert!(cache.cached(t0).is_none());
    cache
        .record(Ok(vec!["orcarouter/auto".to_string()]), t0)
        .unwrap();
    assert_eq!(cache.models(), vec!["orcarouter/auto"]);
    assert!(matches!(
        cache.cached(t0 + Duration::from_secs(10)),
        Some(Ok(None))
    ));

    // After TTL expires, an outage keeps the old list with a caveat.
    let t1 = t0 + Duration::from_secs(301);
    assert!(cache.cached(t1).is_none());
    let caveat = cache.record(Err("timeout".into()), t1).unwrap();
    assert!(caveat.unwrap().contains("listed earlier"));
    assert_eq!(cache.models(), vec!["orcarouter/auto"]);

    // Switching keys drops the cached models immediately.
    cache.sync_key(k2);
    assert!(cache.models().is_empty());
    assert!(cache.cached(t1).is_none());
}

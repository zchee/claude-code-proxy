use super::*;

#[test]
fn model_id_roundtrip_handles_routers_vendors_and_bare_ids() {
    for (upstream, proxy) in [
        ("orcarouter/auto", "orcarouter/auto"),
        ("orcarouter/free", "orcarouter/free"),
        ("orcarouter/fusion", "orcarouter/fusion"),
        ("orcarouter/fusion-flash", "orcarouter/fusion-flash"),
        ("orcarouter/fusion-mini", "orcarouter/fusion-mini"),
        ("orcarouter/pod", "orcarouter/pod"),
        (
            "anthropic/claude-opus-5",
            "orcarouter/anthropic/claude-opus-5",
        ),
        ("openai/gpt-5", "orcarouter/openai/gpt-5"),
        ("gpt-5.6-luna", "orcarouter/gpt-5.6-luna"),
        ("orcarouter/my-router", "orcarouter/orcarouter/my-router"),
    ] {
        assert_eq!(proxy_model_id(upstream), proxy, "{upstream}");
        assert_eq!(upstream_model(proxy).unwrap(), upstream, "{proxy}");
        assert_eq!(
            upstream_model(&format!("{proxy}[1m]")).unwrap(),
            upstream,
            "{proxy}[1m]"
        );
    }
    // Explicit double-prefixed built-in router also maps cleanly to upstream `orcarouter/<slug>`.
    assert_eq!(
        upstream_model("orcarouter/orcarouter/auto").unwrap(),
        "orcarouter/auto"
    );
}

#[test]
fn invalid_model_names_are_rejected() {
    for bad in ["", "orcarouter", "orcarouter/", "anthropic/claude-opus-5"] {
        assert!(upstream_model(bad).is_err(), "{bad}");
    }
}

#[test]
fn resolved_model_header_prefers_fallback_then_resolved_and_rejects_secrets() {
    let secret = "sk-orca-secret-token";
    let redact = |text: &str| text.replace(secret, "[redacted]");

    let mut hdrs = HeaderMap::new();
    hdrs.insert(
        "x-orca-resolved-model",
        "openai/gpt-4o-mini".parse().unwrap(),
    );
    assert_eq!(
        resolved_model_header(&hdrs, &redact).as_deref(),
        Some("openai/gpt-4o-mini")
    );

    hdrs.insert(
        "x-orca-fallback-model",
        "google/gemini-2.5-pro".parse().unwrap(),
    );
    assert_eq!(
        resolved_model_header(&hdrs, &redact).as_deref(),
        Some("google/gemini-2.5-pro")
    );

    let mut tainted = HeaderMap::new();
    tainted.insert("x-orca-resolved-model", secret.parse().unwrap());
    assert!(resolved_model_header(&tainted, &redact).is_none());
}

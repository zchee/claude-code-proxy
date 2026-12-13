use serde_json::json;

use super::*;

/// Environment variables of one table row.
type Pairs = &'static [(&'static str, &'static str)];

/// A plain http base URL on another machine.
const REMOTE: (&str, &str) = ("CCP_VLLM_BASE_URL", "http://hollow-core:4000");

fn env(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs
        .iter()
        .map(|(name, value)| ((*name).into(), (*value).into()))
        .collect()
}

fn settings(pairs: &[(&str, &str)], file: Option<&Value>) -> VllmSettings {
    match resolve_vllm_config(&env(pairs), file) {
        Some(Ok(settings)) => settings,
        other => panic!("{pairs:?}, {file:?}: {other:?}"),
    }
}

fn error(pairs: &[(&str, &str)], file: Option<&Value>) -> ConfigError {
    match resolve_vllm_config(&env(pairs), file) {
        Some(Err(error)) => error,
        other => panic!("{pairs:?}, {file:?}: {other:?}"),
    }
}

#[test]
fn is_off_until_a_flag_or_a_base_url_asks_for_it() {
    let tests: [(&str, Pairs, Option<Value>, Option<&str>); 9] = [
        ("off: nothing set", &[], None, None),
        ("off: empty block", &[], Some(json!({})), None),
        (
            "off: blank base URL",
            &[("CCP_VLLM_BASE_URL", " ")],
            None,
            None,
        ),
        (
            "on: flag alone uses the default server",
            &[("CCP_VLLM_ENABLED", "yes")],
            None,
            Some(DEFAULT_BASE_URL),
        ),
        (
            "on: env base URL",
            &[("CCP_VLLM_BASE_URL", "http://localhost:4000/")],
            None,
            Some("http://localhost:4000"),
        ),
        (
            "on: file base URL",
            &[],
            Some(json!({"baseUrl": "https://vllm.example:8443"})),
            Some("https://vllm.example:8443"),
        ),
        (
            "on: file flag",
            &[],
            Some(json!({"enabled": true})),
            Some(DEFAULT_BASE_URL),
        ),
        (
            "off: env flag beats a base URL",
            &[
                ("CCP_VLLM_ENABLED", "off"),
                ("CCP_VLLM_BASE_URL", "http://127.0.0.1:4000"),
            ],
            None,
            None,
        ),
        (
            "off: file flag beats a file base URL",
            &[],
            Some(json!({"enabled": false, "baseUrl": "http://127.0.0.1:4000"})),
            None,
        ),
    ];
    for (name, pairs, file, expected) in tests {
        let resolved = resolve_vllm_config(&env(pairs), file.as_ref());
        match expected {
            None => assert!(resolved.is_none(), "{name}: {resolved:?}"),
            Some(base_url) => {
                assert_eq!(settings(pairs, file.as_ref()).base_url, base_url, "{name}")
            }
        }
    }

    // An env flag that is neither on nor off leaves the decision to the file.
    let file = json!({"enabled": false});
    assert!(resolve_vllm_config(&env(&[("CCP_VLLM_ENABLED", "maybe")]), Some(&file)).is_none());
}

#[test]
fn takes_env_over_config_json_for_the_server_and_the_key() {
    let file = json!({"baseUrl": "http://127.0.0.1:9000", "apiKey": "synthetic-file-key"});

    let from_env = settings(
        &[
            ("CCP_VLLM_BASE_URL", "http://127.0.0.1:4000"),
            ("CCP_VLLM_API_KEY", "synthetic-proxy-key"),
            ("VLLM_API_KEY", "synthetic-vllm-key"),
        ],
        Some(&file),
    );
    assert_eq!(from_env.base_url, "http://127.0.0.1:4000");
    assert_eq!(from_env.api_key.unwrap().secret(), "synthetic-proxy-key");

    let vllm_env = settings(&[("VLLM_API_KEY", "synthetic-vllm-key")], Some(&file));
    assert_eq!(vllm_env.base_url, "http://127.0.0.1:9000");
    assert_eq!(vllm_env.api_key.unwrap().secret(), "synthetic-vllm-key");

    let from_file = settings(&[("CCP_VLLM_API_KEY", "  ")], Some(&file));
    assert_eq!(from_file.api_key.unwrap().secret(), "synthetic-file-key");

    let keyless = settings(&[("CCP_VLLM_ENABLED", "1")], None);
    assert!(keyless.api_key.is_none());
}

#[test]
fn rejects_invalid_settings_by_name_without_their_value() {
    let tests: [(&str, Pairs, Option<Value>, &str); 6] = [
        (
            "error: plain http to a remote host",
            &[("CCP_VLLM_BASE_URL", "http://gpu.example:8000")],
            None,
            "CCP_VLLM_BASE_URL",
        ),
        (
            "error: a path such as /v1",
            &[("CCP_VLLM_BASE_URL", "http://127.0.0.1:8000/v1")],
            None,
            "CCP_VLLM_BASE_URL",
        ),
        (
            "error: a key with a line break",
            &[
                ("CCP_VLLM_ENABLED", "1"),
                ("CCP_VLLM_API_KEY", "synthetic-key\n"),
            ],
            None,
            "CCP_VLLM_API_KEY",
        ),
        (
            "error: a block that is not an object",
            &[],
            Some(json!("http://127.0.0.1:8000")),
            "vllm",
        ),
        (
            "error: a flag that is not a boolean",
            &[],
            Some(json!({"enabled": "yes"})),
            "vllm.enabled",
        ),
        (
            "error: a base URL that is not a string",
            &[],
            Some(json!({"baseUrl": 8000})),
            "vllm.baseUrl",
        ),
    ];
    for (name, pairs, file, setting) in tests {
        let error = error(pairs, file.as_ref());
        assert_eq!(error.setting, setting, "{name}");
        assert!(!error.to_string().contains("synthetic-key"), "{name}");
    }
}

#[test]
fn debug_output_hides_the_key() {
    let resolved = settings(
        &[
            ("CCP_VLLM_API_KEY", "synthetic-secret-key"),
            ("CCP_VLLM_ENABLED", "1"),
        ],
        None,
    );
    let printed = format!("{resolved:?}");
    assert!(!printed.contains("synthetic-secret-key"), "{printed}");
    assert!(printed.contains("<redacted>"), "{printed}");
    let header = resolved.api_key.unwrap().bearer_header();
    assert!(header.is_sensitive());
    assert_eq!(header.to_str().unwrap(), "Bearer synthetic-secret-key");
}

#[test]
fn an_env_off_wins_over_a_broken_block_and_null_counts_as_unset() {
    let off = env(&[("CCP_VLLM_ENABLED", "0")]);
    assert!(resolve_vllm_config(&off, Some(&json!("not an object"))).is_none());
    assert!(resolve_vllm_config(&off, Some(&json!({"enabled": "yes"}))).is_none());

    let none = env(&[]);
    assert!(resolve_vllm_config(&none, Some(&json!(null))).is_none());
    assert!(resolve_vllm_config(&none, Some(&json!({"baseUrl": null, "enabled": null}))).is_none());
    let on = settings(
        &[("CCP_VLLM_ENABLED", "1")],
        Some(&json!({"baseUrl": null, "apiKey": null})),
    );
    assert_eq!(on.base_url, DEFAULT_BASE_URL);
    assert!(on.api_key.is_none());
}

#[test]
fn plain_http_to_another_host_needs_the_allow_flag() {
    let refused = error(&[REMOTE], None);
    assert_eq!(refused.setting, "CCP_VLLM_BASE_URL");
    assert!(refused.reason.contains("CCP_VLLM_ALLOW_HTTP"), "{refused}");

    let tests: [(&str, Pairs, Option<Value>, &str); 4] = [
        (
            "success: env flag",
            &[REMOTE, ("CCP_VLLM_ALLOW_HTTP", "1")],
            None,
            "http://hollow-core:4000",
        ),
        (
            "success: file flag",
            &[REMOTE],
            Some(json!({"allowHttp": true})),
            "http://hollow-core:4000",
        ),
        (
            "success: file flag with a file base URL and a Tailscale address",
            &[],
            Some(json!({"allowHttp": true, "baseUrl": "http://100.97.82.106:4000/"})),
            "http://100.97.82.106:4000",
        ),
        (
            "success: https needs no flag",
            &[("CCP_VLLM_BASE_URL", "https://hollow-core.example:8443")],
            None,
            "https://hollow-core.example:8443",
        ),
    ];
    for (name, pairs, file, expected) in tests {
        assert_eq!(settings(pairs, file.as_ref()).base_url, expected, "{name}");
    }

    // The env flag's "off" wins over the file's "on".
    let off = error(
        &[REMOTE, ("CCP_VLLM_ALLOW_HTTP", "no")],
        Some(&json!({"allowHttp": true})),
    );
    assert_eq!(off.setting, "CCP_VLLM_BASE_URL");

    // The flag lifts only the https rule, not the shape rules.
    let allowed = ("CCP_VLLM_ALLOW_HTTP", "1");
    for (name, base_url, reason) in [
        (
            "error: a path",
            "http://hollow-core:4000/v1",
            "without a path",
        ),
        (
            "error: user info",
            "http://user:pw@hollow-core:4000",
            "user name or password",
        ),
    ] {
        let error = error(&[("CCP_VLLM_BASE_URL", base_url), allowed], None);
        assert!(error.reason.contains(reason), "{name}: {error}");
    }
    let wrong_type = error(&[REMOTE], Some(&json!({"allowHttp": "yes"})));
    assert_eq!(wrong_type.setting, "vllm.allowHttp");
}

#[test]
fn the_allow_flag_is_strict_and_lifts_only_the_https_rule() {
    // A value that is not a flag fails rather than falling back to the file.
    for typo in ["disable", "n", "2"] {
        let error = error(
            &[REMOTE, ("CCP_VLLM_ALLOW_HTTP", typo)],
            Some(&json!({"allowHttp": true})),
        );
        assert_eq!(error.setting, "CCP_VLLM_ALLOW_HTTP", "{typo}");
    }
    // A blank value counts as unset, so the file decides.
    let blank = settings(
        &[REMOTE, ("CCP_VLLM_ALLOW_HTTP", " ")],
        Some(&json!({"allowHttp": true})),
    );
    assert_eq!(blank.base_url, "http://hollow-core:4000");
    // The env "on" wins over the file's "off".
    let on = settings(
        &[REMOTE, ("CCP_VLLM_ALLOW_HTTP", "on")],
        Some(&json!({"allowHttp": false})),
    );
    assert_eq!(on.base_url, "http://hollow-core:4000");

    for allow in ["0", "1"] {
        // Other schemes stay refused, with the old reason.
        for base_url in ["ftp://hollow-core:21", "file:///tmp/socket"] {
            let error = error(
                &[
                    ("CCP_VLLM_BASE_URL", base_url),
                    ("CCP_VLLM_ALLOW_HTTP", allow),
                ],
                None,
            );
            assert!(
                !error.reason.contains("CCP_VLLM_ALLOW_HTTP"),
                "{base_url}: {error}"
            );
        }
        // https and loopback http need no flag either way; the scheme is
        // normalised as for any URL.
        for (base_url, expected) in [
            (
                "HTTPS://hollow-core.example:8443/",
                "https://hollow-core.example:8443",
            ),
            ("HTTP://localhost:4000", "http://localhost:4000"),
        ] {
            let resolved = settings(
                &[
                    ("CCP_VLLM_BASE_URL", base_url),
                    ("CCP_VLLM_ALLOW_HTTP", allow),
                ],
                None,
            );
            assert_eq!(resolved.base_url, expected, "{allow}: {base_url}");
        }
    }
}

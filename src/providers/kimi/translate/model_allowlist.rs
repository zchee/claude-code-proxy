use std::collections::HashMap;

pub const KIMI_DEFAULT_MODEL: &str = "kimi-for-coding";
pub const KIMI_FOR_CODING_HIGHSPEED: &str = "kimi-for-coding-highspeed";
const K3_2_FLASH: &str = "k3.2-flash";
const K3_1_PRO: &str = "k3.1-pro";
const K3_1_PRO_HIGHSPEED: &str = "k3.1-pro-highspeed";

static ALIAS_TARGETS: once_cell::sync::Lazy<HashMap<&'static str, &'static str>> =
    once_cell::sync::Lazy::new(|| {
        let mut m = HashMap::new();
        m.insert("haiku", KIMI_DEFAULT_MODEL);
        m.insert("claude-haiku-4-5", KIMI_DEFAULT_MODEL);
        m.insert("claude-haiku-4-5-20251001", KIMI_DEFAULT_MODEL);
        m.insert("sonnet", KIMI_DEFAULT_MODEL);
        m.insert("claude-sonnet-4-6", KIMI_DEFAULT_MODEL);
        m.insert("claude-sonnet-5", KIMI_DEFAULT_MODEL);
        m.insert("opus", KIMI_DEFAULT_MODEL);
        m.insert("claude-opus-4-7", KIMI_DEFAULT_MODEL);
        m.insert("claude-opus-4-8", KIMI_DEFAULT_MODEL);
        m.insert("claude-opus-5", KIMI_DEFAULT_MODEL);
        m.insert("fable", KIMI_DEFAULT_MODEL);
        m.insert("claude-fable-5", KIMI_DEFAULT_MODEL);
        m.insert("kimi-for-coding", KIMI_DEFAULT_MODEL);
        m.insert("kimi-k2.6", KIMI_DEFAULT_MODEL);
        m.insert("k2.6", KIMI_DEFAULT_MODEL);
        m.insert(KIMI_FOR_CODING_HIGHSPEED, KIMI_FOR_CODING_HIGHSPEED);
        m.insert("kimi-k3.2-flash", K3_2_FLASH);
        m.insert(K3_2_FLASH, K3_2_FLASH);
        m.insert("kimi-k3.1-pro", K3_1_PRO);
        m.insert(K3_1_PRO, K3_1_PRO);
        m.insert("kimi-k3.1-pro-highspeed", K3_1_PRO_HIGHSPEED);
        m.insert(K3_1_PRO_HIGHSPEED, K3_1_PRO_HIGHSPEED);
        m
    });

/// Kimi Code's upstream model ids. `kimi-for-coding` serves K2.8 Preview and
/// `kimi-for-coding-highspeed` serves K2.7 Code Highspeed.
const ALLOWED_MODELS: &[&str] = &[
    KIMI_DEFAULT_MODEL,
    KIMI_FOR_CODING_HIGHSPEED,
    K3_2_FLASH,
    K3_1_PRO,
    K3_1_PRO_HIGHSPEED,
];

pub fn resolve_model(model: &str) -> String {
    ALIAS_TARGETS
        .get(model)
        .copied()
        .unwrap_or(KIMI_DEFAULT_MODEL)
        .to_string()
}

/// Whether `model` is a K3-series upstream id. These models take a 1M-token
/// context, accept `low`/`high`/`max` reasoning effort, and are sent the system
/// prompt inside the first user message.
pub fn is_k3_series(model: &str) -> bool {
    matches!(model, K3_2_FLASH | K3_1_PRO | K3_1_PRO_HIGHSPEED)
}

/// Whether Kimi Code rejects an adjustable reasoning effort for `model`.
pub fn has_fixed_effort(model: &str) -> bool {
    model == KIMI_FOR_CODING_HIGHSPEED
}

pub fn assert_allowed_model(model: &str) -> Result<(), ModelNotAllowedError> {
    if ALLOWED_MODELS.contains(&model) {
        Ok(())
    } else {
        Err(ModelNotAllowedError {
            model: model.to_string(),
        })
    }
}

#[derive(Debug)]
pub struct ModelNotAllowedError {
    pub model: String,
}

impl std::fmt::Display for ModelNotAllowedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Model not allowed: {}", self.model)
    }
}

impl std::error::Error for ModelNotAllowedError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_haiku_to_default() {
        assert_eq!(resolve_model("haiku"), KIMI_DEFAULT_MODEL);
    }

    #[test]
    fn resolve_opus_4_8_to_default() {
        assert_eq!(resolve_model("claude-opus-4-8"), KIMI_DEFAULT_MODEL);
    }

    #[test]
    fn resolve_claude_5_aliases_to_default() {
        for model in [
            "claude-sonnet-5",
            "claude-opus-5",
            "fable",
            "claude-fable-5",
        ] {
            assert_eq!(resolve_model(model), KIMI_DEFAULT_MODEL);
        }
    }

    #[test]
    fn resolve_unknown_to_default() {
        assert_eq!(resolve_model("unknown-model"), KIMI_DEFAULT_MODEL);
    }

    #[test]
    fn every_registered_name_resolves_to_its_upstream_id() {
        let expected = [
            ("kimi-for-coding", "kimi-for-coding"),
            ("kimi-k2.6", "kimi-for-coding"),
            ("k2.6", "kimi-for-coding"),
            ("kimi-for-coding-highspeed", "kimi-for-coding-highspeed"),
            ("kimi-k3.2-flash", "k3.2-flash"),
            ("k3.2-flash", "k3.2-flash"),
            ("kimi-k3.1-pro", "k3.1-pro"),
            ("k3.1-pro", "k3.1-pro"),
            ("kimi-k3.1-pro-highspeed", "k3.1-pro-highspeed"),
            ("k3.1-pro-highspeed", "k3.1-pro-highspeed"),
        ];
        assert_eq!(
            crate::registry::KIMI_MODELS.len(),
            expected.len(),
            "every advertised Kimi name needs an expected upstream id here"
        );
        for (name, upstream) in expected {
            assert!(
                crate::registry::KIMI_MODELS.contains(&name),
                "{name} is not advertised"
            );
            assert_eq!(resolve_model(name), upstream, "{name}");
            assert!(assert_allowed_model(upstream).is_ok(), "{upstream}");
        }
    }

    #[test]
    fn retired_k3_names_are_no_longer_upstream_ids() {
        // Kimi Code retires k3 and k3-256k on 2026-12-18 at 20:00 UTC+8.
        for model in ["kimi-k3", "k3", "k3-256k"] {
            assert_eq!(resolve_model(model), KIMI_DEFAULT_MODEL, "{model}");
            assert!(assert_allowed_model(model).is_err(), "{model}");
        }
    }

    #[test]
    fn k3_series_detected() {
        assert!(is_k3_series("k3.2-flash"));
        assert!(is_k3_series("k3.1-pro"));
        assert!(is_k3_series("k3.1-pro-highspeed"));
        assert!(!is_k3_series("k3"));
        assert!(!is_k3_series("kimi-for-coding"));
        assert!(!is_k3_series("kimi-for-coding-highspeed"));
    }

    #[test]
    fn only_the_highspeed_coding_model_has_a_fixed_effort() {
        assert!(has_fixed_effort("kimi-for-coding-highspeed"));
        assert!(!has_fixed_effort("kimi-for-coding"));
        assert!(!has_fixed_effort("k3.1-pro-highspeed"));
        assert!(!has_fixed_effort("k3.2-flash"));
    }

    #[test]
    fn assert_allowed_rejects_other() {
        assert!(assert_allowed_model("kimi-k2.6").is_err());
    }
}

pub const MODEL_PREFIX: &str = "opencode-go/";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndpointKind {
    ChatCompletions,
    Messages,
    Responses,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelSpec {
    pub id: &'static str,
    pub endpoint: EndpointKind,
}

/// The text models of OpenCode Go's `/v1/models` catalog. Each endpoint is the
/// model's `recommended_api` there; decision and embedding models are left out
/// because they are not chat models.
pub const MODELS: &[ModelSpec] = &[
    ModelSpec {
        id: "gpt-6-luna",
        endpoint: EndpointKind::Responses,
    },
    ModelSpec {
        id: "gpt-5.6-luna",
        endpoint: EndpointKind::Responses,
    },
    ModelSpec {
        id: "grok-4.7",
        endpoint: EndpointKind::Responses,
    },
    ModelSpec {
        id: "muse-ember-1.1",
        endpoint: EndpointKind::Responses,
    },
    ModelSpec {
        id: "subq-savant-1.4-free",
        endpoint: EndpointKind::Responses,
    },
    ModelSpec {
        id: "claude-haiku-5-5",
        endpoint: EndpointKind::Messages,
    },
    ModelSpec {
        id: "minimax-m3",
        endpoint: EndpointKind::Messages,
    },
    ModelSpec {
        id: "qwen4-max",
        endpoint: EndpointKind::Messages,
    },
    ModelSpec {
        id: "qwen3.8-max",
        endpoint: EndpointKind::Messages,
    },
    ModelSpec {
        id: "qwen3.8-flash",
        endpoint: EndpointKind::Messages,
    },
    ModelSpec {
        id: "qwen3.7-plus",
        endpoint: EndpointKind::Messages,
    },
    ModelSpec {
        id: "deepseek-v4.1-flash",
        endpoint: EndpointKind::ChatCompletions,
    },
    ModelSpec {
        id: "deepseek-v4.1-flash-fast",
        endpoint: EndpointKind::ChatCompletions,
    },
    ModelSpec {
        id: "deepseek-v4-pro",
        endpoint: EndpointKind::ChatCompletions,
    },
    ModelSpec {
        id: "glm-5.4",
        endpoint: EndpointKind::ChatCompletions,
    },
    ModelSpec {
        id: "glm-5.3",
        endpoint: EndpointKind::ChatCompletions,
    },
    ModelSpec {
        id: "glm-5.3-fast",
        endpoint: EndpointKind::ChatCompletions,
    },
    ModelSpec {
        id: "glm-5.3-flash",
        endpoint: EndpointKind::ChatCompletions,
    },
    ModelSpec {
        id: "kimi-k3.1-pro",
        endpoint: EndpointKind::ChatCompletions,
    },
    ModelSpec {
        id: "kimi-k3.1-pro-fast",
        endpoint: EndpointKind::ChatCompletions,
    },
    ModelSpec {
        id: "kimi-k3",
        endpoint: EndpointKind::ChatCompletions,
    },
    ModelSpec {
        id: "mimo-v2.6-pro",
        endpoint: EndpointKind::ChatCompletions,
    },
    ModelSpec {
        id: "mimo-v2.6-flash",
        endpoint: EndpointKind::ChatCompletions,
    },
    ModelSpec {
        id: "minimax-m4",
        endpoint: EndpointKind::ChatCompletions,
    },
    ModelSpec {
        id: "minimax-m3.1-flash",
        endpoint: EndpointKind::ChatCompletions,
    },
    ModelSpec {
        id: "hy4",
        endpoint: EndpointKind::ChatCompletions,
    },
    ModelSpec {
        id: "hy4-flash",
        endpoint: EndpointKind::ChatCompletions,
    },
    ModelSpec {
        id: "longcat-2.5",
        endpoint: EndpointKind::ChatCompletions,
    },
    ModelSpec {
        id: "step-5",
        endpoint: EndpointKind::ChatCompletions,
    },
    ModelSpec {
        id: "beam-contributor",
        endpoint: EndpointKind::ChatCompletions,
    },
    ModelSpec {
        id: "iceman-contributor-free",
        endpoint: EndpointKind::ChatCompletions,
    },
];

pub fn resolve(raw: &str) -> Option<ModelSpec> {
    let id = raw.strip_prefix(MODEL_PREFIX).unwrap_or(raw);
    MODELS.iter().copied().find(|model| model.id == id)
}

/// Models advertised only as `opencode-go/<id>`. A bare id here belongs to
/// another provider (Codex, Grok, Kimi, Muse), names a first-party Claude
/// model, or is a Kimi Code id being retired, so it never routes to OpenCode
/// Go implicitly.
const PREFIX_ONLY_MODELS: &[&str] = &[
    "gpt-6-luna",
    "gpt-5.6-luna",
    "grok-4.7",
    "claude-haiku-5-5",
    "muse-ember-1.1",
    "kimi-k3.1-pro",
    "kimi-k3.1-pro-fast",
    "kimi-k3",
];

pub fn advertised_models() -> Vec<String> {
    let mut result = Vec::with_capacity(MODELS.len() * 2);
    for model in MODELS {
        if !PREFIX_ONLY_MODELS.contains(&model.id) {
            result.push(model.id.to_string());
        }
        result.push(format!("{MODEL_PREFIX}{}", model.id));
    }
    result.sort_unstable();
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supported_catalog_is_partitioned_by_wire_protocol() {
        let count = |endpoint| {
            MODELS
                .iter()
                .filter(|model| model.endpoint == endpoint)
                .count()
        };
        assert_eq!(count(EndpointKind::ChatCompletions), 20);
        assert_eq!(count(EndpointKind::Messages), 6);
        assert_eq!(count(EndpointKind::Responses), 5);
    }

    #[test]
    fn catalog_ids_are_unique() {
        let mut ids: Vec<&str> = MODELS.iter().map(|model| model.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), MODELS.len());
    }

    #[test]
    fn refreshed_models_resolve_and_are_advertised() {
        let advertised = advertised_models();
        for (id, endpoint) in [
            ("beam-contributor", EndpointKind::ChatCompletions),
            ("deepseek-v4.1-flash-fast", EndpointKind::ChatCompletions),
            ("hy4", EndpointKind::ChatCompletions),
            ("hy4-flash", EndpointKind::ChatCompletions),
            ("iceman-contributor-free", EndpointKind::ChatCompletions),
            ("longcat-2.5", EndpointKind::ChatCompletions),
            ("minimax-m3.1-flash", EndpointKind::ChatCompletions),
            ("step-5", EndpointKind::ChatCompletions),
            ("qwen4-max", EndpointKind::Messages),
            ("subq-savant-1.4-free", EndpointKind::Responses),
            ("glm-5.4", EndpointKind::ChatCompletions),
            ("minimax-m4", EndpointKind::ChatCompletions),
            ("qwen3.8-max", EndpointKind::Messages),
            ("glm-5.3-fast", EndpointKind::ChatCompletions),
        ] {
            let qualified = format!("{MODEL_PREFIX}{id}");
            assert_eq!(
                resolve(id).expect("registered bare model").endpoint,
                endpoint
            );
            assert_eq!(
                resolve(&qualified)
                    .expect("registered provider-qualified model")
                    .endpoint,
                endpoint
            );
            assert!(advertised.iter().any(|model| model == id), "{id}");
            assert!(advertised.contains(&qualified), "{qualified}");
        }
    }

    #[test]
    fn models_dropped_from_the_go_catalog_do_not_resolve() {
        for id in [
            "glm-5.2",
            "glm-5",
            "kimi-k2.6",
            "kimi-k2.7-code",
            "grok-4.6",
            "grok-4.5",
            "beam-free",
            "step-5-preview",
            "hy4-preview",
            "longcat-2.5-preview-free",
            "minimax-m3.1-flash-free",
            "qwen3.7-max",
            "omen-alpha",
            "muse-spark-1.3-contributor",
            "muse-spark-1.2-contributor",
        ] {
            assert!(resolve(id).is_none(), "{id}");
            assert!(resolve(&format!("{MODEL_PREFIX}{id}")).is_none(), "{id}");
        }
    }

    #[test]
    fn canonical_prefix_resolves_and_unknown_models_do_not() {
        let spec = resolve("opencode-go/minimax-m3").expect("known model");
        assert_eq!(spec.id, "minimax-m3");
        assert_eq!(spec.endpoint, EndpointKind::Messages);
        assert_eq!(
            resolve("qwen3.7-plus").unwrap().endpoint,
            EndpointKind::Messages
        );
        assert!(resolve("opencode-go/not-a-model").is_none());
    }

    #[test]
    fn prefix_only_ids_are_only_advertised_with_prefix() {
        let models = advertised_models();
        for id in PREFIX_ONLY_MODELS {
            assert!(resolve(id).is_some(), "{id}");
            assert!(!models.iter().any(|model| model == id), "{id}");
            assert!(
                models
                    .iter()
                    .any(|model| model == &format!("opencode-go/{id}")),
                "{id}"
            );
        }
    }
}

//! The models of the Google AI Ultra plan and the thinking levels each one
//! accepts.
//!
//! The proxy keeps a fixed list and does not query Cloud Code PA's model
//! list. The bare Gemini IDs already route to the Vertex AI provider, so
//! every name of this provider carries [`MODEL_PREFIX`].
//!
//! Google's model list has no key for a Gemini 4 model alone: it has one key
//! per thinking level, such as `gemini-4-neon-high`, and Cloud Code PA
//! answers `gemini-4-neon` with 404 "Requested entity was not found".
//! Google's Antigravity CLI documents effort the same way: `/effort`
//! switches to the model variant of the chosen level
//! (<https://antigravity.google/docs/cli/commands/effort/>). The proxy lists
//! one name per model and sends the key of the level a request asks for (see
//! [`ResolvedModel::wire_model`]).

use serde::Serialize;

/// Prefix that routes a model name to this provider.
pub const MODEL_PREFIX: &str = "google-ai-plan/";

/// Context window of every listed model, in tokens, as Google's model list
/// gives it. Google's Antigravity documentation gives Gemini 4 Neon up to
/// 512K tokens.
pub const CONTEXT_WINDOW_TOKENS: u64 = 1_048_576;

/// The cap the proxy puts on a request's output tokens: a larger
/// `max_tokens` is sent as this value.
pub const MAX_OUTPUT_TOKENS: u32 = 65_536;

/// Longest model ID accepted after the prefix. The ID is sent in the body
/// and recorded in every thought-signature envelope, so it is bounded.
const MAX_MODEL_ID_BYTES: usize = 256;

/// A thinking level, lowest first, sent as
/// `generationConfig.thinkingConfig.thinkingLevel`.
///
/// Claude Code's effort names `low`, `medium`, `high`, `xhigh` and `max` are
/// accepted; `xhigh` and `max` both ask for [`ThinkingLevel::Xhigh`]. The
/// level is clamped to the model's range and then sent in uppercase, with
/// `Xhigh` sent as `HIGH`, the highest value the wire takes. For a model
/// with per-level keys the clamped level also chooses the key, and there
/// `Xhigh` chooses the `-xhigh` key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingLevel {
    /// Minimal: what a request with no effort and thinking off asks for. No
    /// listed model accepts it, so it is raised to the model's lowest level.
    Minimal,
    /// Low.
    Low,
    /// Medium.
    Medium,
    /// High.
    High,
    /// Extra high: what effort `xhigh` and `max` ask for. It is sent as
    /// `HIGH`.
    Xhigh,
}

/// The inclusive range of thinking levels a model accepts. The proxy sends a
/// level from this range with every request, so thinking is never turned off.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThinkingRange {
    /// The lowest accepted level.
    pub min: ThinkingLevel,
    /// The highest accepted level.
    pub max: ThinkingLevel,
}

impl ThinkingRange {
    /// `level` moved to the nearest accepted level. The accepted levels are
    /// contiguous, so only a level outside the range changes.
    pub fn clamp(self, level: ThinkingLevel) -> ThinkingLevel {
        level.clamp(self.min, self.max)
    }

    /// Whether the model accepts `level` unchanged.
    pub fn contains(self, level: ThinkingLevel) -> bool {
        (self.min..=self.max).contains(&level)
    }
}

/// Gemini 4 Hydrogen and Neon.
const LOW_TO_XHIGH: ThinkingRange = ThinkingRange {
    min: ThinkingLevel::Low,
    max: ThinkingLevel::Xhigh,
};

/// Gemini 4 Carbon and any model outside the list.
const LOW_TO_HIGH: ThinkingRange = ThinkingRange {
    min: ThinkingLevel::Low,
    max: ThinkingLevel::High,
};

/// The Carbon orchestrator: every effort is sent as `HIGH`. Google's model
/// list gives each orchestrator one thinking level and no level variants,
/// and for this one that level is high.
const HIGH_ONLY: ThinkingRange = ThinkingRange {
    min: ThinkingLevel::High,
    max: ThinkingLevel::High,
};

/// The Neon orchestrator: every effort asks for [`ThinkingLevel::Xhigh`],
/// which is sent as `HIGH`. Google's model list gives each orchestrator one
/// thinking level and no level variants, and for this one that level is
/// extra high.
const XHIGH_ONLY: ThinkingRange = ThinkingRange {
    min: ThinkingLevel::Xhigh,
    max: ThinkingLevel::Xhigh,
};

/// A model the plan includes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelSpec {
    /// The ID the proxy lists, after [`MODEL_PREFIX`].
    pub id: &'static str,
    /// Google's ID for the model, recorded in signature envelopes. It equals
    /// `id` unless the proxy lists the model under another name; a request
    /// may name either. It is the `model` of the Cloud Code PA request unless
    /// `level_keys` is set.
    pub upstream_id: &'static str,
    /// Whether Google's model list has one key per thinking level for this
    /// model (`<upstream_id>-<level>`) and none for `upstream_id` alone, so
    /// the request names the key of its level.
    pub level_keys: bool,
    /// The display name.
    pub display_name: &'static str,
    /// The thinking levels the model accepts.
    pub thinking: ThinkingRange,
}

/// The listed models: the Gemini 4 models and the Orchestrator, with its
/// Carbon and Neon variants, that the reasoning-model table of Google's
/// Antigravity documentation gives for the Google AI Ultra plan, without
/// Gemini 4 Argon, which that table marks for removal, and without the
/// Orchestrator built on it.
pub const MODELS: &[ModelSpec] = &[
    ModelSpec {
        id: "gemini-4-hydrogen",
        upstream_id: "gemini-4-hydrogen",
        level_keys: true,
        display_name: "Gemini 4 Hydrogen",
        thinking: LOW_TO_XHIGH,
    },
    ModelSpec {
        id: "gemini-4-neon",
        upstream_id: "gemini-4-neon",
        level_keys: true,
        display_name: "Gemini 4 Neon",
        thinking: LOW_TO_XHIGH,
    },
    ModelSpec {
        id: "gemini-4-carbon",
        upstream_id: "gemini-4-carbon",
        level_keys: true,
        display_name: "Gemini 4 Carbon",
        thinking: LOW_TO_HIGH,
    },
    // Google's model list describes an Orchestrator as the named model that
    // may hand routine steps to Gemini 4 Hydrogen. The proxy sends the ID as
    // the model of one request and runs no second model itself. Google's ID
    // for the Carbon orchestrator carries no model name, so the proxy lists
    // it with one. An Orchestrator has one key and one thinking level.
    ModelSpec {
        id: "gemini-pro-orchestrator-carbon",
        upstream_id: "gemini-pro-orchestrator",
        level_keys: false,
        display_name: "Orchestrator (Carbon)",
        thinking: HIGH_ONLY,
    },
    ModelSpec {
        id: "gemini-pro-orchestrator-neon",
        upstream_id: "gemini-pro-orchestrator-neon",
        level_keys: false,
        display_name: "Orchestrator (Neon)",
        thinking: XHIGH_ONLY,
    },
];

/// A requested model name resolved to what the request needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedModel {
    /// Google's ID for the model, recorded in signature envelopes: one model
    /// keeps one envelope ID whatever level a request asks for, because
    /// Google accepts a thought signature made under one level key of a
    /// model under its other level keys.
    pub upstream_model: String,
    /// The thinking levels the model accepts.
    pub thinking: ThinkingRange,
    /// Whether the request names the key of its thinking level instead of
    /// `upstream_model` (see [`ModelSpec::level_keys`]).
    pub level_keys: bool,
    /// Whether the ID names a model in [`MODELS`], by its listed ID or its
    /// upstream ID.
    pub registered: bool,
}

impl ResolvedModel {
    /// The ID sent as `model` in a Cloud Code PA request that asks for
    /// `level`: `upstream_model`, or for a model with per-level keys the key
    /// of `level` moved into the model's range, such as `gemini-4-neon-high`.
    pub fn wire_model(&self, level: ThinkingLevel) -> String {
        if !self.level_keys {
            return self.upstream_model.clone();
        }
        // Google lists no key below `-low`.
        let suffix = match self.thinking.clamp(level) {
            ThinkingLevel::Minimal | ThinkingLevel::Low => "low",
            ThinkingLevel::Medium => "medium",
            ThinkingLevel::High => "high",
            ThinkingLevel::Xhigh => "xhigh",
        };
        format!("{}-{suffix}", self.upstream_model)
    }
}

/// Why a model name cannot be resolved.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ModelError {
    /// The name does not start with [`MODEL_PREFIX`].
    #[error(
        "model {requested:?} is not a Google AI Ultra plan model: names start with {MODEL_PREFIX}"
    )]
    NotThisProvider {
        /// The name as requested.
        requested: String,
    },
    /// Nothing follows the prefix.
    #[error("model {requested:?} names no model after {MODEL_PREFIX}")]
    EmptyId {
        /// The name as requested.
        requested: String,
    },
    /// The ID after the prefix is too long or has characters a Gemini model
    /// ID does not use.
    #[error(
        "model {requested:?} is not a valid Gemini model ID: use letters, digits, '.', '_' and '-', at most {MAX_MODEL_ID_BYTES} characters"
    )]
    InvalidId {
        /// The name as requested.
        requested: String,
    },
}

/// The prefixed names of every model in [`MODELS`].
pub fn advertised_models() -> Vec<String> {
    MODELS
        .iter()
        .map(|model| format!("{MODEL_PREFIX}{}", model.id))
        .collect()
}

/// Resolves a requested name such as `google-ai-plan/gemini-4-neon`.
///
/// The ID after the prefix matches a model in [`MODELS`] by its listed ID or
/// by its upstream ID, so Google's own ID selects the same model as the name
/// the proxy lists. A prefixed ID outside [`MODELS`] is still resolved, with
/// the levels `low..high` that every Gemini 4 model accepts, and is sent as
/// written, so it has to be a key of Google's model list (for a Gemini 4
/// model, one with its level, such as `gemini-4-neon-high`): Google answers
/// for it, and the error classifier explains a model the plan does not
/// include.
///
/// # Errors
///
/// [`ModelError`] when the prefix is missing, nothing follows it, or the ID
/// is not shaped like a Gemini model ID (`:` would break the signature
/// envelope).
pub fn resolve(requested: &str) -> Result<ResolvedModel, ModelError> {
    let Some(id) = requested.strip_prefix(MODEL_PREFIX) else {
        return Err(ModelError::NotThisProvider {
            requested: requested.to_string(),
        });
    };
    if id.is_empty() {
        return Err(ModelError::EmptyId {
            requested: requested.to_string(),
        });
    }
    let well_formed = id.len() <= MAX_MODEL_ID_BYTES
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte));
    if !well_formed {
        return Err(ModelError::InvalidId {
            requested: requested.to_string(),
        });
    }
    let spec = MODELS
        .iter()
        .find(|model| model.id == id || model.upstream_id == id);
    Ok(match spec {
        Some(model) => ResolvedModel {
            upstream_model: model.upstream_id.to_string(),
            thinking: model.thinking,
            level_keys: model.level_keys,
            registered: true,
        },
        None => ResolvedModel {
            upstream_model: id.to_string(),
            thinking: LOW_TO_HIGH,
            level_keys: false,
            registered: false,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advertised_models_are_the_prefixed_listed_ids() {
        assert_eq!(
            advertised_models(),
            vec![
                "google-ai-plan/gemini-4-hydrogen",
                "google-ai-plan/gemini-4-neon",
                "google-ai-plan/gemini-4-carbon",
                "google-ai-plan/gemini-pro-orchestrator-carbon",
                "google-ai-plan/gemini-pro-orchestrator-neon",
            ]
        );
        for name in advertised_models() {
            let model = resolve(&name).unwrap_or_else(|error| panic!("{name}: {error}"));
            assert!(model.registered, "{name} should be registered");
        }
    }

    #[test]
    fn each_model_resolves_to_its_documented_thinking_levels() {
        use ThinkingLevel::*;
        // (requested name, upstream model, min, max, level keys, registered)
        let tests = [
            (
                "google-ai-plan/gemini-4-hydrogen",
                "gemini-4-hydrogen",
                Low,
                Xhigh,
                true,
                true,
            ),
            (
                "google-ai-plan/gemini-4-neon",
                "gemini-4-neon",
                Low,
                Xhigh,
                true,
                true,
            ),
            (
                "google-ai-plan/gemini-4-carbon",
                "gemini-4-carbon",
                Low,
                High,
                true,
                true,
            ),
            (
                "google-ai-plan/gemini-pro-orchestrator-carbon",
                "gemini-pro-orchestrator",
                High,
                High,
                false,
                true,
            ),
            // Google's own ID for the Carbon orchestrator selects the same
            // model as the listed name.
            (
                "google-ai-plan/gemini-pro-orchestrator",
                "gemini-pro-orchestrator",
                High,
                High,
                false,
                true,
            ),
            (
                "google-ai-plan/gemini-pro-orchestrator-neon",
                "gemini-pro-orchestrator-neon",
                Xhigh,
                Xhigh,
                false,
                true,
            ),
            // IDs outside the list are sent as written with the Low..High
            // range, whether Google's model list has the key (a level key of
            // a listed model, the Argon orchestrator, `gemini-3.5-flash-lite`)
            // or not.
            (
                "google-ai-plan/gemini-4-neon-high",
                "gemini-4-neon-high",
                Low,
                High,
                false,
                false,
            ),
            (
                "google-ai-plan/gemini-pro-orchestrator-argon",
                "gemini-pro-orchestrator-argon",
                Low,
                High,
                false,
                false,
            ),
            (
                "google-ai-plan/gemini-4-argon",
                "gemini-4-argon",
                Low,
                High,
                false,
                false,
            ),
            (
                "google-ai-plan/gemini-3.5-flash-lite",
                "gemini-3.5-flash-lite",
                Low,
                High,
                false,
                false,
            ),
            (
                "google-ai-plan/gemini-9-unreleased",
                "gemini-9-unreleased",
                Low,
                High,
                false,
                false,
            ),
        ];
        for (name, upstream_model, min, max, level_keys, registered) in tests {
            let model = resolve(name).unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(
                model,
                ResolvedModel {
                    upstream_model: upstream_model.to_string(),
                    thinking: ThinkingRange { min, max },
                    level_keys,
                    registered,
                },
                "{name}"
            );
        }
    }

    #[test]
    fn the_wire_model_of_each_level_is_a_key_of_googles_model_list() {
        use ThinkingLevel::*;
        // The keys Cloud Code PA's fetchAvailableModels listed for the
        // Google AI Ultra plan on 2026-11-28 (UTC). The IDs `gemini-4-hydrogen`,
        // `gemini-4-neon` and `gemini-4-carbon` are not among them, and a
        // request naming one was answered with 404.
        let tests = [
            (
                "gemini-4-hydrogen",
                [
                    "gemini-4-hydrogen-low",
                    "gemini-4-hydrogen-low",
                    "gemini-4-hydrogen-medium",
                    "gemini-4-hydrogen-high",
                    "gemini-4-hydrogen-xhigh",
                ],
            ),
            (
                "gemini-4-neon",
                [
                    "gemini-4-neon-low",
                    "gemini-4-neon-low",
                    "gemini-4-neon-medium",
                    "gemini-4-neon-high",
                    "gemini-4-neon-xhigh",
                ],
            ),
            // Google lists no `gemini-4-carbon-xhigh`.
            (
                "gemini-4-carbon",
                [
                    "gemini-4-carbon-low",
                    "gemini-4-carbon-low",
                    "gemini-4-carbon-medium",
                    "gemini-4-carbon-high",
                    "gemini-4-carbon-high",
                ],
            ),
            (
                "gemini-pro-orchestrator-carbon",
                ["gemini-pro-orchestrator"; 5],
            ),
            ("gemini-pro-orchestrator", ["gemini-pro-orchestrator"; 5]),
            (
                "gemini-pro-orchestrator-neon",
                ["gemini-pro-orchestrator-neon"; 5],
            ),
            // An ID outside the list is sent as written: a level key gets
            // no second suffix.
            ("gemini-4-neon-high", ["gemini-4-neon-high"; 5]),
            ("gemini-9-unreleased", ["gemini-9-unreleased"; 5]),
        ];
        for (id, expected) in tests {
            let model = resolve(&format!("{MODEL_PREFIX}{id}")).expect("model resolves");
            let levels = [Minimal, Low, Medium, High, Xhigh];
            for (level, want) in levels.into_iter().zip(expected) {
                assert_eq!(model.wire_model(level), want, "{id} at {level:?}");
            }
        }
    }

    #[test]
    fn each_listed_and_upstream_id_names_one_model() {
        for model in MODELS {
            for name in [model.id, model.upstream_id] {
                let matches = MODELS
                    .iter()
                    .filter(|other| other.id == name || other.upstream_id == name)
                    .count();
                assert_eq!(matches, 1, "{name} names {matches} models");
            }
        }
    }

    #[test]
    fn clamping_moves_only_levels_outside_the_range() {
        use ThinkingLevel::*;
        let all = [Minimal, Low, Medium, High, Xhigh];
        let tests = [
            (LOW_TO_XHIGH, [Low, Low, Medium, High, Xhigh]),
            (LOW_TO_HIGH, [Low, Low, Medium, High, High]),
            (HIGH_ONLY, [High, High, High, High, High]),
            (XHIGH_ONLY, [Xhigh, Xhigh, Xhigh, Xhigh, Xhigh]),
        ];
        for (range, expected) in tests {
            for (level, want) in all.into_iter().zip(expected) {
                assert_eq!(range.clamp(level), want, "{range:?} clamps {level:?}");
                assert!(range.contains(want), "{range:?} accepts {want:?}");
            }
        }
    }

    #[test]
    fn malformed_names_are_rejected() {
        let tests = [
            ("gemini-4-neon", "not a Google AI Ultra plan model"),
            ("vertex/gemini-4-neon", "not a Google AI Ultra plan model"),
            ("google-ai-plan/", "names no model"),
            ("google-ai-plan/gemini:4", "not a valid Gemini model ID"),
            ("google-ai-plan/gemini 4", "not a valid Gemini model ID"),
            ("google-ai-plan/a/b", "not a valid Gemini model ID"),
        ];
        for (name, expected) in tests {
            let error = resolve(name).expect_err(name).to_string();
            assert!(error.contains(expected), "{name}: {error}");
        }
        let long = format!("{MODEL_PREFIX}{}", "a".repeat(MAX_MODEL_ID_BYTES + 1));
        assert!(matches!(resolve(&long), Err(ModelError::InvalidId { .. })));
        let limit = format!("{MODEL_PREFIX}{}", "a".repeat(MAX_MODEL_ID_BYTES));
        assert!(resolve(&limit).is_ok(), "the length limit is inclusive");
    }

    #[test]
    fn levels_serialize_as_the_wire_names() {
        let wire = serde_json::to_value([
            ThinkingLevel::Minimal,
            ThinkingLevel::Low,
            ThinkingLevel::Medium,
            ThinkingLevel::High,
            ThinkingLevel::Xhigh,
        ])
        .expect("levels serialize");
        assert_eq!(
            wire,
            serde_json::json!(["minimal", "low", "medium", "high", "xhigh"])
        );
    }
}

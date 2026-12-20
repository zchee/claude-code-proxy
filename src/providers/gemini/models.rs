//! The Gemini Developer API model catalog.

use crate::providers::vertex::translate::request::MAX_OUTPUT_TOKENS;

/// Routes Gemini Developer API models without changing bare Gemini IDs.
pub const MODEL_PREFIX: &str = "gemini/";

// Every model in this table supports low, medium and high. The table records the lowest and the
// highest level, and the output ceiling of a buffered request.
const MODEL_LIMITS: [(&str, ThinkingLevel, ThinkingLevel, u32); 5] = [
    (
        "gemini-4-argon",
        ThinkingLevel::Low,
        ThinkingLevel::High,
        32_768,
    ),
    (
        "gemini-4-carbon",
        ThinkingLevel::Low,
        ThinkingLevel::High,
        32_768,
    ),
    (
        "gemini-4-hydrogen",
        ThinkingLevel::Low,
        ThinkingLevel::Xhigh,
        MAX_OUTPUT_TOKENS,
    ),
    (
        "gemini-4-neon",
        ThinkingLevel::Low,
        ThinkingLevel::Xhigh,
        MAX_OUTPUT_TOKENS,
    ),
    (
        "gemini-helium",
        ThinkingLevel::Minimal,
        ThinkingLevel::Xhigh,
        MAX_OUTPUT_TOKENS,
    ),
];

/// The thinking levels the translator can request, ordered by effort.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum ThinkingLevel {
    /// Near-off reasoning, what a request with thinking disabled asks for. Only a model whose
    /// table entry starts here receives it; any other model receives [`ThinkingLevel::Low`].
    Minimal,
    /// Low reasoning effort.
    Low,
    /// Medium reasoning effort.
    Medium,
    /// High reasoning effort.
    High,
    /// Highest reasoning effort.
    Xhigh,
}

impl ThinkingLevel {
    /// Returns the Interactions wire spelling of the level.
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
        }
    }
}

/// Clamps thinking to the model's recorded range. A model without a limits entry keeps every
/// level but [`ThinkingLevel::Minimal`], which it receives as [`ThinkingLevel::Low`] because
/// the proxy cannot tell whether that model accepts it.
pub(super) fn clamp_thinking(model: &str, level: ThinkingLevel) -> ThinkingLevel {
    MODEL_LIMITS
        .iter()
        .find(|(id, _, _, _)| *id == model)
        .map_or(level.max(ThinkingLevel::Low), |(_, min, max, _)| {
            level.clamp(*min, *max)
        })
}

/// Returns the output ceiling depending on the model and upstream stream mode.
pub(super) fn max_output_tokens(model: &str, streamed: bool) -> u32 {
    if streamed {
        return MAX_OUTPUT_TOKENS;
    }
    MODEL_LIMITS
        .iter()
        .find(|(id, _, _, _)| *id == model)
        .map_or(MAX_OUTPUT_TOKENS, |(_, _, _, buffered_limit)| {
            *buffered_limit
        })
}

// Google deprecated Argon and routes its API requests to Carbon from 2026-12-15.
// It is no longer listed, but its limits remain to clamp explicit requests.
const ADVERTISED_MODELS: [&str; 4] = [
    "gemini-4-carbon",
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-helium",
];

/// Returns the statically advertised Gemini Developer API model names.
pub fn advertised_models() -> Vec<String> {
    ADVERTISED_MODELS
        .iter()
        .map(|id| format!("{MODEL_PREFIX}{id}"))
        .collect()
}

const MAX_MODEL_ID_BYTES: usize = 256;

pub(super) fn model_id(normalized: &str) -> Result<&str, &'static str> {
    let id = normalized
        .strip_prefix(MODEL_PREFIX)
        .ok_or("Gemini API model names must start with gemini/")?;
    if id.is_empty() {
        return Err("Missing Gemini model ID after gemini/");
    }
    if id.len() > MAX_MODEL_ID_BYTES
        || !id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte))
    {
        return Err(
            "Invalid Gemini model ID after gemini/: use letters, digits, '.', '_', and '-', at most 256 characters",
        );
    }
    Ok(id)
}

#[cfg(test)]
#[path = "models_tests.rs"]
mod tests;

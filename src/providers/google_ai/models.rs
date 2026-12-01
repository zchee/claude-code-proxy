//! The Gemini Developer API model catalog.

/// Routes Gemini Developer API models without changing bare Gemini IDs.
pub const MODEL_PREFIX: &str = "google-ai/";

const MODEL_IDS: [&str; 4] = [
    "gemini-4-argon",
    "gemini-4-carbon",
    "gemini-4-hydrogen",
    "gemini-4-neon",
];

/// Returns the statically advertised Gemini Developer API model names.
pub fn advertised_models() -> Vec<String> {
    MODEL_IDS
        .iter()
        .map(|id| format!("{MODEL_PREFIX}{id}"))
        .collect()
}

const MAX_MODEL_ID_BYTES: usize = 256;

pub(super) fn model_id(normalized: &str) -> Result<&str, &'static str> {
    let id = normalized
        .strip_prefix(MODEL_PREFIX)
        .ok_or("Gemini API model names must start with google-ai/")?;
    if id.is_empty() {
        return Err("Missing Gemini model ID after google-ai/");
    }
    if id.len() > MAX_MODEL_ID_BYTES
        || !id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte))
    {
        return Err(
            "Invalid Gemini model ID after google-ai/: use letters, digits, '.', '_', and '-', at most 256 characters",
        );
    }
    Ok(id)
}

#[cfg(test)]
#[path = "models_tests.rs"]
mod tests;

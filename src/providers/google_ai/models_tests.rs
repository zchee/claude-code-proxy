use super::{MAX_MODEL_ID_BYTES, advertised_models, model_id};

#[test]
fn validates_model_id_syntax_but_not_membership_in_the_catalog() {
    assert_eq!(
        model_id("google-ai/gemini-9.unlisted_preview"),
        Ok("gemini-9.unlisted_preview")
    );
    assert!(model_id(&format!("google-ai/{}", "a".repeat(MAX_MODEL_ID_BYTES))).is_ok());
    assert!(model_id(&format!("google-ai/{}", "a".repeat(MAX_MODEL_ID_BYTES + 1))).is_err());
    for model in [
        "gemini-4-neon",
        "google-ai/",
        "google-ai/nested/model",
        "google-ai/wrong model",
        "google-ai/疑問",
    ] {
        assert!(model_id(model).is_err(), "{model}");
    }
}

#[test]
fn advertises_only_the_four_prefixed_gemini_models() {
    assert_eq!(
        advertised_models(),
        [
            "google-ai/gemini-4-argon",
            "google-ai/gemini-4-carbon",
            "google-ai/gemini-4-hydrogen",
            "google-ai/gemini-4-neon",
        ],
    );
}

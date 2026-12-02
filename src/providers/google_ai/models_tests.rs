use super::{
    MAX_MODEL_ID_BYTES, MODEL_LIMITS, ThinkingLevel, advertised_models, clamp_thinking,
    max_output_tokens, model_id,
};

#[test]
fn known_model_thinking_limits_preserve_all_levels_up_to_the_ceiling() {
    use ThinkingLevel::{High, Low, Medium, Xhigh};

    for (model, highest) in [
        ("gemini-4-argon", High),
        ("gemini-4-carbon", High),
        ("gemini-4-hydrogen", Xhigh),
        ("gemini-4-neon", Xhigh),
        ("synthetic_unlisted", Xhigh),
    ] {
        for (requested, expected) in [(Low, Low), (Medium, Medium), (High, High), (Xhigh, highest)]
        {
            assert_eq!(
                clamp_thinking(model, requested),
                expected,
                "{model}: {requested:?}"
            );
        }
    }
}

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
fn advertises_only_the_three_prefixed_gemini_models() {
    assert_eq!(
        advertised_models(),
        [
            "google-ai/gemini-4-carbon",
            "google-ai/gemini-4-hydrogen",
            "google-ai/gemini-4-neon",
        ],
    );
}

#[test]
fn unadvertised_argon_retains_its_limits() {
    assert!(
        !advertised_models()
            .iter()
            .any(|id| id == "google-ai/gemini-4-argon")
    );
    assert_eq!(
        clamp_thinking("gemini-4-argon", ThinkingLevel::Xhigh),
        ThinkingLevel::High
    );
    assert_eq!(max_output_tokens("gemini-4-argon", false), 32_768);
}

#[test]
fn advertised_models_have_limits() {
    for name in advertised_models() {
        let id = model_id(&name).expect("advertised model has valid prefix");
        assert!(
            MODEL_LIMITS.iter().any(|(known, _, _)| *known == id),
            "{name}"
        );
    }
}

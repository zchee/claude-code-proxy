use super::{
    MAX_MODEL_ID_BYTES, MODEL_LIMITS, ThinkingLevel, advertised_models, clamp_thinking,
    max_output_tokens, model_id,
};

#[test]
fn known_model_thinking_limits_preserve_all_levels_up_to_the_ceiling() {
    use ThinkingLevel::{High, Low, Medium, Minimal, Xhigh};

    for (model, lowest, highest) in [
        ("gemini-4-argon", Low, High),
        ("gemini-4-carbon", Low, High),
        ("gemini-4-hydrogen", Low, Xhigh),
        ("gemini-4-neon", Low, Xhigh),
        ("gemini-helium", Minimal, Xhigh),
        ("synthetic_unlisted", Low, Xhigh),
    ] {
        for (requested, expected) in [
            (Minimal, lowest),
            (Low, Low),
            (Medium, Medium),
            (High, High),
            (Xhigh, highest),
        ] {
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
        model_id("gemini/gemini-9.unlisted_preview"),
        Ok("gemini-9.unlisted_preview")
    );
    assert!(model_id(&format!("gemini/{}", "a".repeat(MAX_MODEL_ID_BYTES))).is_ok());
    assert!(model_id(&format!("gemini/{}", "a".repeat(MAX_MODEL_ID_BYTES + 1))).is_err());
    for model in [
        "gemini-4-neon",
        "gemini/",
        "gemini/nested/model",
        "gemini/wrong model",
        "gemini/疑問",
    ] {
        assert!(model_id(model).is_err(), "{model}");
    }
}

#[test]
fn advertises_only_the_four_prefixed_gemini_models() {
    assert_eq!(
        advertised_models(),
        [
            "gemini/gemini-4-carbon",
            "gemini/gemini-4-hydrogen",
            "gemini/gemini-4-neon",
            "gemini/gemini-helium",
        ],
    );
}

#[test]
fn unadvertised_argon_retains_its_limits() {
    assert!(
        !advertised_models()
            .iter()
            .any(|id| id == "gemini/gemini-4-argon")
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
            MODEL_LIMITS.iter().any(|(known, _, _, _)| *known == id),
            "{name}"
        );
    }
}

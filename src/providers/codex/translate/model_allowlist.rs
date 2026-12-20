use std::collections::BTreeSet;

use crate::config;

use super::model_catalog::{catalog_model, catalog_models};
use super::request::{Effort, ServiceTier};

/// Baseline allowlist compiled into the binary. At runtime the Codex CLI's
/// model cache (`model_catalog`) extends it, so models OpenAI ships to Codex
/// work before a proxy release lists them.
pub const ALLOWED_MODELS: &[&str] = &[
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "gpt-6-luna",
    "gpt-6-sol",
    "gpt-6.1-sol",
    "gpt-6.1-terra",
    "gpt-6.2-astra",
    "gpt-6.2-sol",
    "gpt-6.3-astra",
];

pub const MODEL_ALIASES: &[(&str, &str)] = &[
    ("haiku", "gpt-6-luna"),
    ("claude-haiku-4-5", "gpt-6-luna"),
    ("claude-haiku-4-5-20251001", "gpt-6-luna"),
    ("sonnet", "gpt-6.1-terra"),
    ("claude-sonnet-4-6", "gpt-6.1-terra"),
    ("claude-sonnet-5", "gpt-6.1-terra"),
    ("opus", "gpt-6-sol"),
    ("claude-opus-4-7", "gpt-6-sol"),
    ("claude-opus-4-8", "gpt-6-sol"),
    ("claude-opus-5", "gpt-6-sol"),
    ("claude-opus-5-5", "gpt-6-sol"),
    ("fable", "gpt-6-sol"),
    ("claude-fable-5", "gpt-6-sol"),
];

#[derive(Debug, Clone)]
pub struct ResolvedModel {
    pub model: String,
    pub service_tier: Option<ServiceTier>,
    /// The request named a `-persistent` model and the resolved model offers
    /// persistent reasoning.
    pub persistent: bool,
    /// The request named a `-daybreak` model, so the upstream request must ask
    /// for the Daybreak Blue access program (see [`check_daybreak`]).
    pub daybreak: bool,
}

/// True for baseline models and for API-supported models from the Codex
/// model cache.
pub fn is_allowed_model(model: &str) -> bool {
    ALLOWED_MODELS.contains(&model)
        || catalog_model(model).is_some_and(|entry| entry.supported_in_api)
}

/// Baseline ∪ listed API-supported catalog models, sorted and de-duplicated —
/// for listings and error messages.
pub fn allowed_models() -> Vec<String> {
    let mut set: BTreeSet<String> = ALLOWED_MODELS.iter().map(|m| (*m).to_string()).collect();
    for entry in catalog_models() {
        if entry.supported_in_api && entry.listed {
            set.insert(entry.slug);
        }
    }
    set.into_iter().collect()
}

/// Catalog models advertised by the Codex picker (`visibility == "list"`)
/// and usable through the API — what `models` and the unknown-model hint
/// should show in addition to the baseline.
pub fn listed_catalog_models() -> Vec<String> {
    catalog_models()
        .into_iter()
        .filter(|entry| entry.listed && entry.supported_in_api)
        .map(|entry| entry.slug)
        .collect()
}

pub fn allowed_models_display() -> String {
    allowed_models().join(", ")
}

/// Models that offer the `ultrafast` service tier in Codex.
/// Every other model offers `priority` at most, so it gets no `-ultrafast` form.
pub const ULTRAFAST_MODELS: &[&str] =
    &["gpt-6-astra", "gpt-6.1-sol", "gpt-6.2-astra", "gpt-6.2-sol"];

const FAST_SUFFIX: &str = "-fast";
const ULTRAFAST_SUFFIX: &str = "-ultrafast";

/// Models whose Codex catalog entry offers the `persistent` reasoning effort,
/// where the model manages its own time on a long task instead of working to
/// a fixed reasoning budget.
pub const PERSISTENT_MODELS: &[&str] = &["gpt-6.3-astra"];

const PERSISTENT_SUFFIX: &str = "-persistent";

const DAYBREAK_SUFFIX: &str = "-daybreak";

/// Whether the Codex CLI's model cache says the signed-in account may use
/// Daybreak Blue on `model`. Availability is decided per account by OpenAI, so
/// the proxy compiles in no list: without the cache's access-program metadata
/// it offers no `-daybreak` name.
pub fn supports_daybreak(model: &str) -> bool {
    catalog_model(model).is_some_and(|entry| entry.daybreak == Some(true))
}

/// Splits a local `-daybreak` suffix off a model name. It is the outermost
/// suffix, after any tier and `-persistent` suffix, so `gpt-6-sol-daybreak`
/// and `gpt-6-sol-fast-daybreak` are accepted; the returned name keeps the
/// inner suffixes. Whether the model offers Daybreak is checked on the model
/// the request finally goes to (see [`check_daybreak`]).
pub fn split_daybreak_suffix(model: &str) -> Option<&str> {
    model.strip_suffix(DAYBREAK_SUFFIX)
}

/// A `-daybreak` name resolved to a model the account cannot use with
/// Daybreak Blue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DaybreakUnavailableError {
    pub model: String,
}

impl std::fmt::Display for DaybreakUnavailableError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Daybreak is unavailable for model {} according to the Codex CLI model cache; \
             use a model whose -daybreak name `claude-code-proxy models` lists, or run the Codex \
             CLI once to refresh the cache",
            self.model
        )
    }
}

/// Refuses a `-daybreak` request whose final model, after aliases, the
/// configured override and the web-search lane, does not offer Daybreak Blue.
/// Sending it without the access program would quietly run the request
/// without Daybreak.
pub fn check_daybreak(model: &str, daybreak: bool) -> Result<(), DaybreakUnavailableError> {
    if daybreak && !supports_daybreak(model) {
        return Err(DaybreakUnavailableError {
            model: model.to_string(),
        });
    }
    Ok(())
}

pub fn supports_persistent_reasoning(model: &str) -> bool {
    PERSISTENT_MODELS.contains(&model)
}

/// Splits a local `-persistent` suffix off a model that offers persistent
/// reasoning. The suffix follows any tier suffix, so `gpt-6.3-astra-persistent`
/// and `gpt-6.3-astra-fast-persistent` are accepted and the returned name keeps
/// the tier suffix.
pub fn split_persistent_suffix(model: &str) -> Option<&str> {
    let named = model.strip_suffix(PERSISTENT_SUFFIX)?;
    let base = split_tier_suffix(named).map_or(named, |(base, _)| base);
    supports_persistent_reasoning(base).then_some(named)
}

/// Narrows a selected effort to one `model` offers. Persistent reasoning on a
/// model without it gives way to `requested`, the effort the request itself
/// carried, so a global persistent setting does not take reasoning away from
/// other models. With no usable requested effort the field is left out and the
/// upstream applies the model's default, as the Codex CLI does.
pub fn effort_for_model(
    model: &str,
    effort: Option<Effort>,
    requested: Option<Effort>,
) -> Option<Effort> {
    match effort {
        Some(Effort::Persistent) if !supports_persistent_reasoning(model) => {
            requested.filter(|effort| *effort != Effort::Persistent)
        }
        effort => effort,
    }
}

/// Splits a local service-tier suffix off a registered model: `-fast` on any
/// registered model, `-ultrafast` only on [`ULTRAFAST_MODELS`].
pub fn split_tier_suffix(model: &str) -> Option<(&str, ServiceTier)> {
    if let Some(base) = model.strip_suffix(ULTRAFAST_SUFFIX) {
        return ULTRAFAST_MODELS
            .contains(&base)
            .then_some((base, ServiceTier::Ultrafast));
    }
    let base = model.strip_suffix(FAST_SUFFIX)?;
    is_allowed_model(base).then_some((base, ServiceTier::Priority))
}

/// Local tier- and persistent-suffixed names advertised next to a registered
/// model.
pub fn tier_model_variants(model: &str) -> Vec<String> {
    let mut variants = vec![format!("{model}{FAST_SUFFIX}")];
    if ULTRAFAST_MODELS.contains(&model) {
        variants.push(format!("{model}{ULTRAFAST_SUFFIX}"));
    }
    if supports_persistent_reasoning(model) {
        let tiered = variants.clone();
        variants.push(format!("{model}{PERSISTENT_SUFFIX}"));
        variants.extend(
            tiered
                .into_iter()
                .map(|variant| format!("{variant}{PERSISTENT_SUFFIX}")),
        );
    }
    if supports_daybreak(model) {
        let named = variants.clone();
        variants.push(format!("{model}{DAYBREAK_SUFFIX}"));
        variants.extend(
            named
                .into_iter()
                .map(|variant| format!("{variant}{DAYBREAK_SUFFIX}")),
        );
    }
    variants
}

/// Narrows a requested tier to one `model` offers. The backend serves an
/// unlisted tier at standard speed without an error, so ultrafast on a model
/// outside [`ULTRAFAST_MODELS`] falls back to priority, the fastest tier there.
pub fn service_tier_for_model(model: &str, tier: ServiceTier) -> ServiceTier {
    match tier {
        ServiceTier::Ultrafast if !ULTRAFAST_MODELS.contains(&model) => ServiceTier::Priority,
        tier => tier,
    }
}

fn resolve_tier_model_alias(model: &str) -> ResolvedModel {
    let (model, daybreak) = match split_daybreak_suffix(model) {
        Some(named) => (named, true),
        None => (model, false),
    };
    let (model, persistent) = match split_persistent_suffix(model) {
        Some(named) => (named, true),
        None => (model, false),
    };
    match split_tier_suffix(model) {
        Some((base, tier)) => ResolvedModel {
            model: base.to_string(),
            service_tier: Some(tier),
            persistent,
            daybreak,
        },
        None => ResolvedModel {
            model: model.to_string(),
            service_tier: None,
            persistent,
            daybreak,
        },
    }
}

pub fn resolve_model_request(model: &str) -> ResolvedModel {
    resolve_model_request_with_config_override(model, true)
}

pub fn resolve_model_request_with_config_override(
    model: &str,
    apply_config_override: bool,
) -> ResolvedModel {
    let override_model = apply_config_override.then(config::codex_model).flatten();
    resolve_with_model_override(model, override_model.as_deref())
}

fn resolve_with_model_override(model: &str, override_model: Option<&str>) -> ResolvedModel {
    let alias = MODEL_ALIASES
        .iter()
        .find(|(alias, _)| *alias == model)
        .map(|(_, target)| *target)
        .unwrap_or(model);

    let requested = resolve_tier_model_alias(alias);

    let resolved = match override_model {
        Some(val) if !val.is_empty() => resolve_tier_model_alias(val),
        _ => requested.clone(),
    };

    // A tier suffix on the override wins; otherwise the requested suffix
    // carries over to the override model, which may not offer that tier.
    let service_tier = resolved
        .service_tier
        .or(requested.service_tier)
        .map(|tier| service_tier_for_model(&resolved.model, tier));
    // Like a tier, a requested `-persistent` carries over to the override model
    // only when that model offers persistent reasoning.
    let persistent = (resolved.persistent || requested.persistent)
        && supports_persistent_reasoning(&resolved.model);
    // Unlike a tier, Daybreak is never dropped: a `-daybreak` request whose
    // final model cannot take it is refused by `check_daybreak`.
    let daybreak = resolved.daybreak || requested.daybreak;

    ResolvedModel {
        model: resolved.model,
        service_tier,
        persistent,
        daybreak,
    }
}

pub fn resolve_model(model: &str) -> String {
    resolve_model_request(model).model
}

#[derive(Debug, Clone)]
pub struct ModelNotAllowedError {
    pub model: String,
}

impl std::fmt::Display for ModelNotAllowedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Model not allowed: {}", self.model)
    }
}

pub fn assert_allowed_model(model: &str) -> Result<(), ModelNotAllowedError> {
    if is_allowed_model(model) {
        Ok(())
    } else {
        Err(ModelNotAllowedError {
            model: model.to_string(),
        })
    }
}

pub fn uses_responses_lite(model: &str) -> bool {
    matches!(
        model,
        "gpt-5.6-luna"
            | "gpt-5.6-sol"
            | "gpt-5.6-terra"
            | "gpt-6-astra"
            | "gpt-6-luna"
            | "gpt-6-sol"
            | "gpt-6.1-sol"
            | "gpt-6.1-terra"
            | "gpt-6.2-astra"
            | "gpt-6.2-sol"
            | "gpt-6.3-astra"
    ) || (!ALLOWED_MODELS.contains(&model)
        && catalog_model(model)
            .is_some_and(|entry| entry.supported_in_api && entry.use_responses_lite))
}

/// Opt known full-lane models out of Lite without overriding advisory catalog
/// metadata for models whose full-lane availability is unknown.
pub fn uses_responses_lite_with_full_lane(model: &str, full_lane: bool) -> bool {
    if full_lane
        && matches!(
            model,
            "gpt-5.6-sol"
                | "gpt-5.6-terra"
                | "gpt-6-astra"
                | "gpt-6-sol"
                | "gpt-6.1-sol"
                | "gpt-6.1-terra"
                | "gpt-6.2-astra"
                | "gpt-6.2-sol"
                | "gpt-6.3-astra"
        )
    {
        return false;
    }
    uses_responses_lite(model)
}

/// Luna models exist only behind the Responses Lite lane; the full
/// Responses API resolves them to a `-free` variant and returns 404 (Model not
/// found gpt-5.6-luna-free-...). Hosted web_search requests must run on the
/// full lane, so luna is upgraded to its nearest full-lane sibling.
pub fn full_lane_web_search_model(model: &str) -> &str {
    match model {
        "gpt-5.6-luna" => "gpt-5.6-sol",
        "gpt-6-luna" => "gpt-6-sol",
        _ => model,
    }
}

pub fn is_valid_model_for_codex(model: &str) -> bool {
    if is_allowed_model(model) {
        return true;
    }
    if split_tier_suffix(model).is_some() || split_persistent_suffix(model).is_some() {
        return true;
    }
    if let Some(named) = split_daybreak_suffix(model) {
        let named = split_persistent_suffix(named).unwrap_or(named);
        let base = split_tier_suffix(named).map_or(named, |(base, _)| base);
        return supports_daybreak(base);
    }
    MODEL_ALIASES.iter().any(|(alias, _)| *alias == model)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn daybreak_suffix_is_the_outermost_and_keeps_the_inner_suffixes() {
        let tests = [
            (
                "success: bare",
                "gpt-6-sol-daybreak",
                "gpt-6-sol",
                None,
                true,
            ),
            (
                "success: after a tier",
                "gpt-6-sol-fast-daybreak",
                "gpt-6-sol",
                Some(ServiceTier::Priority),
                true,
            ),
            (
                "error: before a tier it is part of the name",
                "gpt-6-sol-daybreak-fast",
                "gpt-6-sol-daybreak-fast",
                None,
                false,
            ),
            ("success: no suffix", "gpt-6-sol", "gpt-6-sol", None, false),
        ];
        for (name, requested, model, tier, daybreak) in tests {
            let resolved = resolve_with_model_override(requested, None);
            assert_eq!(resolved.model, model, "{name}");
            assert_eq!(resolved.service_tier, tier, "{name}");
            assert_eq!(resolved.daybreak, daybreak, "{name}");
        }
    }

    #[test]
    fn daybreak_carries_over_to_the_configured_override_model() {
        let resolved = resolve_with_model_override("gpt-6-sol-daybreak", Some("gpt-6-luna"));
        assert_eq!(resolved.model, "gpt-6-luna");
        assert!(resolved.daybreak);
    }

    #[test]
    fn daybreak_on_a_model_the_cache_does_not_offer_it_for_is_refused() {
        // No Codex model cache describes this model, so Daybreak is unknown and
        // refused rather than sent without the access program.
        let model = "gpt-synthetic-uncached";
        assert_eq!(
            check_daybreak(model, true),
            Err(DaybreakUnavailableError {
                model: model.to_string()
            })
        );
        assert_eq!(check_daybreak(model, false), Ok(()));
        assert!(!is_valid_model_for_codex("gpt-synthetic-uncached-daybreak"));
    }

    #[test]
    fn haiku_resolves_to_luna() {
        let r = resolve_model_request("haiku");
        assert_eq!(r.model, "gpt-6-luna");
    }

    #[test]
    fn full_lane_covers_all_lite_models_except_luna() {
        for model in [
            "gpt-5.6-sol",
            "gpt-5.6-terra",
            "gpt-6-astra",
            "gpt-6-sol",
            "gpt-6.1-sol",
            "gpt-6.1-terra",
            "gpt-6.2-astra",
            "gpt-6.2-sol",
            "gpt-6.3-astra",
        ] {
            assert!(uses_responses_lite_with_full_lane(model, false), "{model}");
            assert!(!uses_responses_lite_with_full_lane(model, true), "{model}");
        }
        for model in ["gpt-5.6-luna", "gpt-6-luna"] {
            assert!(uses_responses_lite_with_full_lane(model, false), "{model}");
            assert!(uses_responses_lite_with_full_lane(model, true), "{model}");
        }
        assert!(!uses_responses_lite_with_full_lane("gpt-5.5", false));
        assert!(!uses_responses_lite_with_full_lane("gpt-5.5", true));
    }

    #[test]
    fn web_search_upgrades_luna_to_full_lane_sibling() {
        assert_eq!(full_lane_web_search_model("gpt-5.6-luna"), "gpt-5.6-sol");
        assert_eq!(full_lane_web_search_model("gpt-5.6-sol"), "gpt-5.6-sol");
        assert_eq!(full_lane_web_search_model("gpt-5.6-terra"), "gpt-5.6-terra");
        assert_eq!(full_lane_web_search_model("gpt-5.5"), "gpt-5.5");
        assert_eq!(full_lane_web_search_model("gpt-6-luna"), "gpt-6-sol");
        assert_eq!(full_lane_web_search_model("gpt-6-sol"), "gpt-6-sol");
    }

    #[test]
    fn sonnet_resolves_to_terra() {
        let r = resolve_model_request("sonnet");
        assert_eq!(r.model, "gpt-6.1-terra");
    }

    #[test]
    fn sonnet_5_resolves_to_terra() {
        let r = resolve_model_request("claude-sonnet-5");
        assert_eq!(r.model, "gpt-6.1-terra");
    }

    #[test]
    fn opus_resolves_to_sol() {
        let r = resolve_model_request("opus");
        assert_eq!(r.model, "gpt-6-sol");
    }

    #[test]
    fn opus_aliases_resolve_to_sol() {
        for model in ["claude-opus-4-8", "claude-opus-5", "claude-opus-5-5"] {
            let r = resolve_model_request(model);
            assert_eq!(r.model, "gpt-6-sol");
        }
    }

    #[test]
    fn fable_5_resolves_to_sol() {
        for model in ["fable", "claude-fable-5"] {
            let r = resolve_model_request(model);
            assert_eq!(r.model, "gpt-6-sol");
        }
    }

    #[test]
    fn gpt_6_sol_fast_adds_priority() {
        for model in [
            "gpt-6-sol",
            "gpt-6.1-sol",
            "gpt-6.1-terra",
            "gpt-6.2-astra",
            "gpt-6.2-sol",
            "gpt-6.3-astra",
        ] {
            let r = resolve_model_request(&format!("{model}-fast"));
            assert_eq!(r.model, model);
            assert_eq!(r.service_tier, Some(ServiceTier::Priority));
        }
    }

    #[test]
    fn gpt_6_models_use_responses_lite() {
        assert!(uses_responses_lite("gpt-6-sol"));
        assert!(uses_responses_lite("gpt-6-luna"));
        assert!(uses_responses_lite("gpt-6.1-sol"));
        assert!(uses_responses_lite("gpt-6.1-terra"));
        assert!(uses_responses_lite("gpt-6.2-astra"));
        assert!(uses_responses_lite("gpt-6.2-sol"));
        assert!(uses_responses_lite("gpt-6.3-astra"));
    }

    #[test]
    fn fast_suffix_adds_priority() {
        let r = resolve_model_request("gpt-5.6-sol-fast");
        assert_eq!(r.model, "gpt-5.6-sol");
        assert_eq!(r.service_tier, Some(ServiceTier::Priority));
    }

    #[test]
    fn ultrafast_suffix_adds_ultrafast_tier() {
        for model in ULTRAFAST_MODELS {
            let name = format!("{model}-ultrafast");
            assert!(is_valid_model_for_codex(&name), "{name}");
            let r = resolve_with_model_override(&name, None);
            assert_eq!(r.model, *model);
            assert_eq!(r.service_tier, Some(ServiceTier::Ultrafast));
            assert!(assert_allowed_model(&r.model).is_ok());
        }
    }

    #[test]
    fn ultrafast_suffix_is_rejected_for_models_without_the_tier() {
        for model in ALLOWED_MODELS {
            if ULTRAFAST_MODELS.contains(model) {
                continue;
            }
            let name = format!("{model}-ultrafast");
            assert!(!is_valid_model_for_codex(&name), "{name}");
            assert_eq!(split_tier_suffix(&name), None, "{name}");
            let r = resolve_with_model_override(&name, None);
            assert_eq!(r.service_tier, None, "{name}");
            assert!(assert_allowed_model(&r.model).is_err(), "{name}");
        }
    }

    #[test]
    fn ultrafast_models_are_registered() {
        for model in ULTRAFAST_MODELS {
            assert!(ALLOWED_MODELS.contains(model), "{model}");
        }
    }

    #[test]
    fn service_tier_narrows_to_what_the_model_offers() {
        for (model, tier, expected) in [
            (
                "gpt-6-astra",
                ServiceTier::Ultrafast,
                ServiceTier::Ultrafast,
            ),
            ("gpt-6-astra", ServiceTier::Priority, ServiceTier::Priority),
            ("gpt-6-astra", ServiceTier::Flex, ServiceTier::Flex),
            (
                "gpt-6.1-sol",
                ServiceTier::Ultrafast,
                ServiceTier::Ultrafast,
            ),
            (
                "gpt-6.2-astra",
                ServiceTier::Ultrafast,
                ServiceTier::Ultrafast,
            ),
            (
                "gpt-6.2-sol",
                ServiceTier::Ultrafast,
                ServiceTier::Ultrafast,
            ),
            (
                "gpt-6.3-astra",
                ServiceTier::Ultrafast,
                ServiceTier::Priority,
            ),
            ("gpt-6-sol", ServiceTier::Ultrafast, ServiceTier::Priority),
            ("gpt-6-luna", ServiceTier::Ultrafast, ServiceTier::Priority),
            ("gpt-6-sol", ServiceTier::Priority, ServiceTier::Priority),
            ("gpt-6-sol", ServiceTier::Flex, ServiceTier::Flex),
        ] {
            assert_eq!(
                service_tier_for_model(model, tier.clone()),
                expected,
                "{model} {tier:?}"
            );
        }
    }

    #[test]
    fn tier_suffix_is_stripped_once() {
        assert_eq!(
            split_tier_suffix("gpt-6-astra-fast"),
            Some(("gpt-6-astra", ServiceTier::Priority))
        );
        assert_eq!(split_tier_suffix("gpt-6-astra-fast-fast"), None);
        assert_eq!(split_tier_suffix("gpt-6-astra-ultrafast-fast"), None);
        assert_eq!(split_tier_suffix("gpt-6-astra"), None);
        assert_eq!(split_tier_suffix("-fast"), None);
    }

    #[test]
    fn tier_model_variants_lists_supported_suffixes() {
        // `-daybreak` names depend on the developer's Codex model cache, so the
        // expectation adds them exactly when that cache offers Daybreak Blue.
        let expected = |model: &str, variants: &[&str]| {
            let mut expected: Vec<String> = variants.iter().map(|v| (*v).to_string()).collect();
            if supports_daybreak(model) {
                let named = expected.clone();
                expected.push(format!("{model}-daybreak"));
                expected.extend(named.into_iter().map(|v| format!("{v}-daybreak")));
            }
            expected
        };
        for (model, variants) in [
            (
                "gpt-6-astra",
                &["gpt-6-astra-fast", "gpt-6-astra-ultrafast"][..],
            ),
            (
                "gpt-6.2-sol",
                &["gpt-6.2-sol-fast", "gpt-6.2-sol-ultrafast"],
            ),
            ("gpt-6-sol", &["gpt-6-sol-fast"]),
            (
                "gpt-6.3-astra",
                &[
                    "gpt-6.3-astra-fast",
                    "gpt-6.3-astra-persistent",
                    "gpt-6.3-astra-fast-persistent",
                ],
            ),
        ] {
            assert_eq!(
                tier_model_variants(model),
                expected(model, variants),
                "{model}"
            );
        }
    }

    #[test]
    fn model_override_merges_tier_suffixes() {
        let cases: &[(&str, Option<&str>, &str, Option<ServiceTier>)] = &[
            ("gpt-6-sol", None, "gpt-6-sol", None),
            ("gpt-6-sol", Some(""), "gpt-6-sol", None),
            (
                "gpt-6-sol-fast",
                None,
                "gpt-6-sol",
                Some(ServiceTier::Priority),
            ),
            (
                "gpt-6-sol",
                Some("gpt-6-astra-fast"),
                "gpt-6-astra",
                Some(ServiceTier::Priority),
            ),
            (
                "gpt-6-sol-fast",
                Some("gpt-6-astra"),
                "gpt-6-astra",
                Some(ServiceTier::Priority),
            ),
            (
                "gpt-6-sol",
                Some("gpt-6-astra-ultrafast"),
                "gpt-6-astra",
                Some(ServiceTier::Ultrafast),
            ),
            (
                "gpt-6-sol-fast",
                Some("gpt-6-astra-ultrafast"),
                "gpt-6-astra",
                Some(ServiceTier::Ultrafast),
            ),
            (
                "gpt-6-astra-ultrafast",
                Some("gpt-6-astra-fast"),
                "gpt-6-astra",
                Some(ServiceTier::Priority),
            ),
            (
                "gpt-6-astra-ultrafast",
                Some("gpt-6-astra"),
                "gpt-6-astra",
                Some(ServiceTier::Ultrafast),
            ),
            (
                "gpt-6-astra-ultrafast",
                Some("gpt-6-sol"),
                "gpt-6-sol",
                Some(ServiceTier::Priority),
            ),
            (
                "gpt-6-astra-ultrafast",
                Some("gpt-6.2-sol"),
                "gpt-6.2-sol",
                Some(ServiceTier::Ultrafast),
            ),
            (
                "gpt-6-sol-fast",
                Some("gpt-6.2-astra-ultrafast"),
                "gpt-6.2-astra",
                Some(ServiceTier::Ultrafast),
            ),
            ("opus", Some("gpt-6-astra"), "gpt-6-astra", None),
        ];
        for (requested, override_model, model, tier) in cases {
            let r = resolve_with_model_override(requested, *override_model);
            assert_eq!(r.model, *model, "{requested} + {override_model:?}");
            assert_eq!(&r.service_tier, tier, "{requested} + {override_model:?}");
        }
    }

    #[test]
    fn persistent_suffix_selects_persistent_reasoning() {
        for (name, model, tier) in [
            ("gpt-6.3-astra-persistent", "gpt-6.3-astra", None),
            (
                "gpt-6.3-astra-fast-persistent",
                "gpt-6.3-astra",
                Some(ServiceTier::Priority),
            ),
        ] {
            assert!(is_valid_model_for_codex(name), "{name}");
            let r = resolve_with_model_override(name, None);
            assert_eq!(r.model, model, "{name}");
            assert_eq!(r.service_tier, tier, "{name}");
            assert!(r.persistent, "{name}");
            assert!(assert_allowed_model(&r.model).is_ok(), "{name}");
        }
        for name in ["gpt-6.3-astra", "gpt-6.3-astra-fast"] {
            assert!(
                !resolve_with_model_override(name, None).persistent,
                "{name}"
            );
        }
    }

    #[test]
    fn persistent_suffix_is_rejected_where_it_does_not_apply() {
        for name in [
            "gpt-6.2-astra-persistent",
            "gpt-6-sol-fast-persistent",
            "gpt-6.3-astra-persistent-fast",
            "gpt-6.3-astra-persistent-persistent",
            "gpt-6.3-astra-ultrafast-persistent",
            "-persistent",
        ] {
            assert!(!is_valid_model_for_codex(name), "{name}");
            assert_eq!(split_persistent_suffix(name), None, "{name}");
            assert!(
                !resolve_with_model_override(name, None).persistent,
                "{name}"
            );
        }
    }

    #[test]
    fn persistent_carries_to_an_override_model_only_where_offered() {
        for (requested, override_model, model, tier, persistent) in [
            (
                "gpt-6.3-astra-persistent",
                Some("gpt-6.2-sol"),
                "gpt-6.2-sol",
                None,
                false,
            ),
            (
                "gpt-6-sol",
                Some("gpt-6.3-astra-persistent"),
                "gpt-6.3-astra",
                None,
                true,
            ),
            (
                "gpt-6.3-astra-persistent",
                Some("gpt-6.3-astra-fast"),
                "gpt-6.3-astra",
                Some(ServiceTier::Priority),
                true,
            ),
        ] {
            let r = resolve_with_model_override(requested, override_model);
            assert_eq!(r.model, model, "{requested}");
            assert_eq!(r.service_tier, tier, "{requested}");
            assert_eq!(r.persistent, persistent, "{requested}");
        }
    }

    #[test]
    fn effort_for_model_drops_persistent_where_unsupported() {
        let tests = [
            (
                "gpt-6.3-astra",
                Some(Effort::Persistent),
                Some(Effort::High),
                Some(Effort::Persistent),
            ),
            (
                "gpt-6.2-astra",
                Some(Effort::Persistent),
                Some(Effort::High),
                Some(Effort::High),
            ),
            ("gpt-6.2-astra", Some(Effort::Persistent), None, None),
            (
                "gpt-6.2-astra",
                Some(Effort::Persistent),
                Some(Effort::Persistent),
                None,
            ),
            (
                "gpt-6.2-astra",
                Some(Effort::Max),
                Some(Effort::Low),
                Some(Effort::Max),
            ),
            ("gpt-6.2-astra", None, Some(Effort::Low), None),
        ];
        for (model, effort, requested, expected) in tests {
            assert_eq!(
                effort_for_model(model, effort.clone(), requested.clone()),
                expected,
                "{model} {effort:?} {requested:?}"
            );
        }
    }

    #[test]
    fn persistent_models_are_registered() {
        for model in PERSISTENT_MODELS {
            assert!(ALLOWED_MODELS.contains(model), "{model}");
        }
    }

    #[test]
    fn allowed_models_accept_base() {
        assert!(assert_allowed_model("gpt-5.5").is_ok());
        assert!(assert_allowed_model("gpt-5.6-sol").is_ok());
        assert!(assert_allowed_model("gpt-5.6-terra").is_ok());
        assert!(assert_allowed_model("gpt-6-astra").is_ok());
        assert!(assert_allowed_model("gpt-5.6-luna").is_ok());
        assert!(assert_allowed_model("gpt-6.1-sol").is_ok());
        assert!(assert_allowed_model("gpt-6.1-terra").is_ok());
        assert!(assert_allowed_model("gpt-6.2-astra").is_ok());
        assert!(assert_allowed_model("gpt-6.2-sol").is_ok());
        assert!(assert_allowed_model("gpt-6.3-astra").is_ok());
    }

    #[test]
    fn not_allowed_rejected() {
        assert!(assert_allowed_model("gpt-7").is_err());
        assert!(assert_allowed_model("gpt-7-fast").is_err());
    }

    #[test]
    fn allowed_models_listing_contains_baseline() {
        let listing = allowed_models();
        for baseline in ALLOWED_MODELS {
            assert!(listing.iter().any(|m| m == baseline), "{baseline} missing");
        }
        assert!(allowed_models_display().contains("gpt-6-astra"));
    }
}

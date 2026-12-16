use crate::{
    anthropic::{json_error, schema::MessagesRequest},
    config::AliasProvider,
    provider::{CatalogNote, CliHandlers, Provider, RequestContext},
    providers::codex::translate::model_allowlist::{
        ALLOWED_MODELS, listed_catalog_models, tier_model_variants,
    },
};
use anyhow::{Result, anyhow};
use async_trait::async_trait;
use axum::{http::StatusCode, response::Response};
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

pub const ANTHROPIC_STYLE_ALIASES: &[&str] = &[
    "haiku",
    "claude-haiku-4-5",
    "claude-haiku-4-5-20251001",
    "sonnet",
    "claude-sonnet-4-6",
    "claude-sonnet-5",
    "opus",
    "claude-opus-4-7",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-opus-5-5",
    "fable",
    "claude-fable-5",
];

pub const CURSOR_PREFIXES: &[&str] = &["cursor:", "cursor-plan:", "cursor-ask:"];

const CURSOR_LEGACY_MODELS: &[&str] = &[
    "cursor",
    "cursor-agent",
    "cursor-composer",
    "cursor-composer-fast",
    "cursor-plan",
    "cursor-ask",
    "composer-2.5",
    "composer-2.5-fast",
];

pub(crate) const KIMI_MODELS: &[&str] = &[
    "kimi-for-coding",
    "kimi-for-coding-highspeed",
    "kimi-k2.6",
    "kimi-k3.1-pro",
    "kimi-k3.1-pro-highspeed",
    "k2.6",
    "k3.1-pro",
    "k3.1-pro-highspeed",
];
pub(crate) const GROK_MODELS: &[&str] = &[
    "grok-composer-2.5-fast",
    "grok-4.5",
    "grok-4.6",
    "grok-4.7",
    "grok-4.7-build-fast",
    "grok-4.7-fast",
];
pub(crate) const MUSE_MODELS: &[&str] =
    crate::providers::muse::translate::model_allowlist::MUSE_MODELS;

pub struct Registry {
    alias_provider: AliasProvider,
    dynamic_codex: bool,
    models: BTreeMap<String, Vec<String>>,
    handlers: BTreeMap<String, Arc<dyn Provider>>,
}

impl Registry {
    pub fn new(alias_provider: AliasProvider) -> Self {
        let mut models: BTreeMap<String, Vec<String>> = BTreeMap::new();
        models.insert("codex".into(), expand_codex_models());
        models.insert(
            "kimi".into(),
            KIMI_MODELS.iter().map(|m| (*m).to_string()).collect(),
        );
        models.insert("cursor".into(), build_cursor_models());
        models.insert(
            "grok".into(),
            GROK_MODELS
                .iter()
                .map(|model| (*model).to_string())
                .collect(),
        );
        models.insert(
            "muse".into(),
            MUSE_MODELS
                .iter()
                .map(|model| (*model).to_string())
                .collect(),
        );
        models.insert(
            "opencode".into(),
            crate::providers::opencode::advertised_models(),
        );
        models.insert(
            "gemini".into(),
            crate::providers::gemini::models::advertised_models(),
        );
        models.insert(
            "antigravity".into(),
            crate::providers::antigravity::models::advertised_models(),
        );
        // The deployed endpoints of config.json are read once, here: a
        // listing needs their names before any request is sent.
        models.insert(
            "vertex".into(),
            crate::providers::vertex::models::advertised_models_with(
                &crate::config::vertex_endpoints(),
            ),
        );

        let mut handlers = BTreeMap::new();
        for (name, entries) in &models {
            let handler: Arc<dyn Provider> = match name.as_str() {
                "codex" => Arc::new(crate::providers::codex::CodexProvider::new()),
                "kimi" => Arc::new(crate::providers::kimi::KimiProvider::new()),
                "cursor" => Arc::new(crate::providers::cursor::CursorProvider::new()),
                "grok" => Arc::new(crate::providers::grok::GrokProvider::new()),
                "muse" => Arc::new(crate::providers::muse::MuseProvider::new()),
                "opencode" => Arc::new(crate::providers::opencode::OpenCodeProvider::new()),
                "vertex" => Arc::new(crate::providers::vertex::VertexProvider::new()),
                "gemini" => Arc::new(crate::providers::gemini::GeminiProvider::new()),
                "antigravity" => {
                    Arc::new(crate::providers::antigravity::AntigravityProvider::new())
                }
                _ => Arc::new(PlaceholderProvider::new(name, entries.clone())),
            };
            handlers.insert(name.clone(), handler);
        }

        if let Some(local) = crate::providers::local::LocalProvider::configured() {
            models.insert(local.name().into(), local.supported_models());
            handlers.insert(local.name().into(), Arc::new(local));
        }
        // Listed live from the running server, so it has no entry in `models`.
        if let Some(lmstudio) = crate::providers::lmstudio::LmStudioProvider::configured() {
            handlers.insert(lmstudio.name().into(), Arc::new(lmstudio));
        }
        // Listed live from Ollama Cloud, so it has no entry in `models`.
        if let Some(ollama) = crate::providers::ollama::OllamaProvider::configured() {
            handlers.insert(ollama.name().into(), Arc::new(ollama));
        }
        // Listed live from OrcaRouter, so it has no entry in `models`.
        if let Some(orcarouter) = crate::providers::orcarouter::OrcaRouterProvider::configured() {
            handlers.insert(orcarouter.name().into(), Arc::new(orcarouter));
        }
        // Listed live from the vLLM server, so it has no entry in `models`.
        if let Some(vllm) = crate::providers::vllm::VllmProvider::configured() {
            handlers.insert(vllm.name().into(), Arc::new(vllm));
        }

        Self {
            alias_provider,
            dynamic_codex: true,
            models,
            handlers,
        }
    }

    pub fn with_default_alias() -> Self {
        Self::new(crate::config::alias_provider())
    }

    pub fn from_providers(
        alias_provider: AliasProvider,
        providers: impl IntoIterator<Item = Arc<dyn Provider>>,
    ) -> Self {
        let mut models = BTreeMap::new();
        let mut handlers = BTreeMap::new();
        for provider in providers {
            let name = provider.name().to_string();
            if !provider.has_live_catalog() {
                models.insert(name.clone(), provider.supported_models());
            }
            handlers.insert(name, provider);
        }
        Self {
            alias_provider,
            dynamic_codex: false,
            models,
            handlers,
        }
    }

    pub fn list_provider_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.handlers.keys().cloned().collect();
        names.sort_unstable();
        names
    }

    pub fn provider(&self, name: &str) -> Option<Arc<dyn Provider>> {
        self.handlers.get(name).cloned()
    }

    pub fn supported_models_for(&self, provider: &str) -> Vec<String> {
        let mut models = if self.dynamic_codex && provider == "codex" {
            expand_codex_models()
        } else if let Some(models) = self.models.get(provider) {
            models.clone()
        } else {
            // A live catalog: whatever the provider read last.
            self.handlers
                .get(provider)
                .map(|handler| handler.supported_models())
                .unwrap_or_default()
        };
        if provider == self.alias_provider.as_str() {
            for alias in ANTHROPIC_STYLE_ALIASES {
                if !models.iter().any(|value| value == alias) {
                    models.push((*alias).to_string());
                }
            }
        }
        models.sort_unstable();
        models
    }

    /// Re-reads every live catalog and returns, per provider, why one could
    /// not be read or what to know about the models it listed. A provider
    /// that failed lists no models until it is read again, unless it keeps
    /// the list it read earlier and reports the failure as a caveat.
    pub async fn refresh_live_catalogs(&self) -> BTreeMap<String, CatalogNote> {
        let mut notes = BTreeMap::new();
        for (name, handler) in &self.handlers {
            if !handler.has_live_catalog() {
                continue;
            }
            match handler.refresh_models().await {
                Ok(None) => {}
                Ok(Some(caveat)) => {
                    notes.insert(name.clone(), CatalogNote::Caveat(caveat));
                }
                Err(error) => {
                    notes.insert(name.clone(), CatalogNote::Unavailable(error));
                }
            }
        }
        notes
    }

    pub fn all_supported_models(&self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        for provider in self.handlers.keys() {
            for model in self.supported_models_for(provider) {
                out.push((model, provider.clone()));
            }
        }
        out
    }

    pub fn grouped_models(&self) -> BTreeMap<String, Vec<String>> {
        let mut out = BTreeMap::new();
        for provider in self.handlers.keys() {
            out.insert(provider.clone(), self.supported_models_for(provider));
        }
        out
    }

    pub fn provider_for_model(
        &self,
        raw_model: &str,
        session_affinity: Option<&AliasProvider>,
    ) -> Option<Arc<dyn Provider>> {
        let normalized = normalize_incoming_model(raw_model);
        if is_anthropic_alias(&normalized) {
            let target = session_affinity.unwrap_or(&self.alias_provider);
            return self.handlers.get(target.as_str()).cloned();
        }
        if is_cursor_model(&normalized) {
            return self.handlers.get("cursor").cloned();
        }
        // Any `vertex/` name, registered or not: the provider decides whether
        // it can serve it and answers 400 when it cannot.
        if normalized.starts_with(crate::providers::vertex::models::MODEL_PREFIX) {
            return self.handlers.get("vertex").cloned();
        }
        if normalized.starts_with(crate::providers::gemini::models::MODEL_PREFIX) {
            return self.handlers.get("gemini").cloned();
        }
        // Any `antigravity/` name, listed or not: Google answers for a
        // model outside the list, and the provider explains that answer.
        if normalized.starts_with(crate::providers::antigravity::models::MODEL_PREFIX) {
            return self.handlers.get("antigravity").cloned();
        }
        // Any `lmstudio/` name: LM Studio loads a downloaded model on its
        // first request and answers for one it does not have.
        if normalized.starts_with(crate::providers::lmstudio::MODEL_PREFIX) {
            return self.handlers.get("lmstudio").cloned();
        }
        // Any `ollama/` name, listed or not: Ollama Cloud answers 404 for a
        // model it does not serve, and the provider explains that answer.
        if normalized.starts_with(crate::providers::ollama::MODEL_PREFIX) {
            return self.handlers.get("ollama").cloned();
        }
        // Any `orcarouter/` name, listed or not: OrcaRouter answers for a
        // model or named router it does not serve.
        if normalized.starts_with(crate::providers::orcarouter::MODEL_PREFIX) {
            return self.handlers.get("orcarouter").cloned();
        }
        // Any `vllm/` name, listed or not: vLLM answers 404 for a model it
        // does not serve.
        if normalized.starts_with(crate::providers::vllm::MODEL_PREFIX) {
            return self.handlers.get("vllm").cloned();
        }

        for (name, models) in &self.models {
            if !(self.dynamic_codex && name == "codex")
                && models.iter().any(|candidate| candidate == &normalized)
            {
                return self.handlers.get(name).cloned();
            }
        }

        // Hidden catalog models are accepted explicitly without being advertised.
        if self.dynamic_codex
            && crate::providers::codex::translate::model_allowlist::is_valid_model_for_codex(
                &normalized,
            )
        {
            return self.handlers.get("codex").cloned();
        }

        None
    }

    pub fn unknown_model_message(&self) -> String {
        let mut parts = Vec::new();
        for (provider, models) in self.grouped_models() {
            let mut models = models;
            models.sort_unstable();
            parts.push(format!("{}: {}", provider, models.join(", ")));
        }
        format!("Supported: {}.", parts.join("; "))
    }
}

pub fn normalize_incoming_model(model: &str) -> String {
    let suffix = "[1m]";
    if model.len() >= suffix.len() && model.to_ascii_lowercase().ends_with(suffix) {
        return model[..model.len() - suffix.len()].to_string();
    }
    model.to_string()
}

pub fn is_anthropic_alias(model: &str) -> bool {
    ANTHROPIC_STYLE_ALIASES.contains(&model)
}

pub fn is_cursor_model(model: &str) -> bool {
    if CURSOR_LEGACY_MODELS.contains(&model) {
        return true;
    }

    CURSOR_PREFIXES
        .iter()
        .any(|prefix| model.starts_with(prefix))
}

struct PlaceholderProvider {
    name: &'static str,
    models: Vec<String>,
}

impl PlaceholderProvider {
    fn new(name: &str, models: Vec<String>) -> Self {
        let name = match name {
            "codex" => "codex",
            "kimi" => "kimi",
            "cursor" => "cursor",
            "grok" => "grok",
            "muse" => "muse",
            _ => "codex",
        };
        Self { name, models }
    }
}

#[async_trait]
impl Provider for PlaceholderProvider {
    fn name(&self) -> &'static str {
        self.name
    }

    fn supported_models(&self) -> Vec<String> {
        self.models.clone()
    }

    fn cli(&self) -> &'static dyn CliHandlers {
        match self.name {
            "codex" => &CODEX_CLI,
            "kimi" => &KIMI_CLI,
            "cursor" => &CURSOR_CLI,
            "grok" => &GROK_CLI,
            "muse" => &MUSE_CLI,
            _ => &CODEX_CLI,
        }
    }

    async fn handle_messages(&self, _body: MessagesRequest, ctx: RequestContext) -> Response {
        placeholder_provider_response("messages", &ctx.provider)
    }

    async fn handle_count_tokens(&self, _body: MessagesRequest, ctx: RequestContext) -> Response {
        placeholder_provider_response("count_tokens", &ctx.provider)
    }
}

fn placeholder_provider_response(route: &str, provider: &str) -> Response {
    let _ = route;
    json_error(
        StatusCode::NOT_IMPLEMENTED,
        "unsupported_provider_error",
        format!("provider '{}' is not yet implemented", provider),
    )
}

#[derive(Clone, Copy)]
struct PlaceholderCli {
    provider: &'static str,
}

impl CliHandlers for PlaceholderCli {
    fn login(&self) -> Result<()> {
        Err(anyhow!("{}: browser login not supported", self.provider))
    }

    fn device(&self) -> Result<()> {
        Err(anyhow!("{}: device login not supported", self.provider))
    }

    fn status(&self) -> Result<()> {
        use serde_json::Value;
        let path = crate::paths::provider_auth_file(self.provider);
        let legacy = crate::paths::provider_legacy_auth_file(self.provider);
        if crate::auth::load_auth_file_with_legacy::<Value>(&path, &legacy).is_some() {
            Ok(())
        } else {
            Err(anyhow!("Not authenticated"))
        }
    }

    fn logout(&self) -> Result<()> {
        let path = crate::paths::provider_auth_file(self.provider);
        let legacy = crate::paths::provider_legacy_auth_file(self.provider);
        let _ = crate::auth::delete_auth_file(&path, &legacy);
        Ok(())
    }
}

const CODEX_CLI: PlaceholderCli = PlaceholderCli { provider: "codex" };
const KIMI_CLI: PlaceholderCli = PlaceholderCli { provider: "kimi" };
const CURSOR_CLI: PlaceholderCli = PlaceholderCli { provider: "cursor" };
const GROK_CLI: PlaceholderCli = PlaceholderCli { provider: "grok" };
const MUSE_CLI: PlaceholderCli = PlaceholderCli { provider: "muse" };
pub(crate) fn expand_codex_models() -> Vec<String> {
    let mut set = HashSet::new();
    let mut out = Vec::new();
    // Baseline ∪ models the Codex CLI advertises in its own model cache, so a
    // model OpenAI ships to Codex routes here before a proxy release lists it.
    let catalog = listed_catalog_models();
    for model in ALLOWED_MODELS
        .iter()
        .map(|model| (*model).to_string())
        .chain(catalog)
    {
        if set.insert(model.clone()) {
            out.push(model.clone());
        }
        for variant in tier_model_variants(&model) {
            if set.insert(variant.clone()) {
                out.push(variant);
            }
        }
    }
    out.sort_unstable();
    out
}

fn build_cursor_models() -> Vec<String> {
    let mut out: Vec<String> = CURSOR_LEGACY_MODELS
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    out.sort_unstable();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_model_trims_hint() {
        assert_eq!(normalize_incoming_model("gpt-5.4-fast[1m]"), "gpt-5.4-fast");
        assert_eq!(normalize_incoming_model("gpt-5.4-fast"), "gpt-5.4-fast");
        assert_eq!(
            normalize_incoming_model("gpt-6-astra-ultrafast[1m]"),
            "gpt-6-astra-ultrafast"
        );
    }

    #[test]
    fn ultrafast_variant_routes_to_codex_only_where_offered() {
        let registry = Registry::new(AliasProvider::Codex);
        for model in [
            "gpt-6-astra-ultrafast",
            "gpt-6-astra-ultrafast[1m]",
            "gpt-6.1-sol-ultrafast",
            "gpt-6.2-astra-ultrafast",
            "gpt-6.2-astra-ultrafast[1m]",
            "gpt-6.2-sol-ultrafast",
            "gpt-6.2-sol-ultrafast[1m]",
        ] {
            assert_eq!(
                registry.provider_for_model(model, None).unwrap().name(),
                "codex"
            );
        }
        for model in [
            "gpt-6-sol-ultrafast",
            "gpt-6-luna-ultrafast",
            "gpt-6.3-astra-ultrafast",
            "gpt-6.2-astra-persistent",
        ] {
            assert!(
                registry.provider_for_model(model, None).is_none(),
                "{model}"
            );
        }
    }

    #[test]
    fn alias_routes_to_configured_provider() {
        let registry = Registry::new(AliasProvider::Kimi);
        let p = registry.provider_for_model("haiku", None);
        assert!(p.is_some());
        assert_eq!(p.expect("provider").name(), "kimi");
    }

    #[test]
    fn opus_4_8_routes_to_configured_provider() {
        let registry = Registry::new(AliasProvider::Codex);
        let p = registry.provider_for_model("claude-opus-4-8", None);
        assert!(p.is_some());
        assert_eq!(p.expect("provider").name(), "codex");
    }

    #[test]
    fn claude_5_aliases_route_to_configured_provider() {
        let registry = Registry::new(AliasProvider::Codex);
        for model in [
            "claude-sonnet-5",
            "claude-opus-5",
            "claude-opus-5-5",
            "fable",
            "claude-fable-5",
        ] {
            let p = registry.provider_for_model(model, None);
            assert!(p.is_some(), "{model} should route to a provider");
            assert_eq!(p.expect("provider").name(), "codex");
        }
    }

    #[test]
    fn cursor_prefix_routes() {
        let registry = Registry::new(AliasProvider::Codex);
        assert_eq!(
            registry
                .provider_for_model("cursor:gpt-5.5", None)
                .unwrap()
                .name(),
            "cursor"
        );
        assert_eq!(
            registry
                .provider_for_model("cursor-plan:gpt-5.5", None)
                .unwrap()
                .name(),
            "cursor"
        );
        assert_eq!(
            registry
                .provider_for_model("cursor-ask:gpt-5.5", None)
                .unwrap()
                .name(),
            "cursor"
        );
    }

    #[test]
    fn the_muse_models_route_to_muse() {
        let registry = Registry::new(AliasProvider::Codex);
        for model in [
            "muse-spark-1.3",
            "muse-spark-1.2",
            "muse-wonder-1.0",
            "muse-wonder-full-1.0",
            "muse-ember-1.1",
            "muse-ember-1.0",
            "muse-spark-1.3[1m]",
        ] {
            assert_eq!(
                registry.provider_for_model(model, None).unwrap().name(),
                "muse",
                "{model}"
            );
        }
        assert_eq!(registry.supported_models_for("muse").len(), 6);
        // OpenCode Go serves two contributor ids itself; they stay its own.
        for model in ["muse-spark-1.3-contributor", "muse-spark-1.2-contributor"] {
            assert_eq!(
                registry.provider_for_model(model, None).unwrap().name(),
                "opencode",
                "{model}"
            );
        }
        for model in ["muse-wonder-full-1.0-contributor", "muse-image-1.0"] {
            assert!(
                registry.provider_for_model(model, None).is_none(),
                "{model}"
            );
        }
        assert!(
            registry
                .list_provider_names()
                .iter()
                .any(|name| name == "muse")
        );
    }

    #[test]
    fn grok_4_7_routes_to_grok() {
        let registry = Registry::new(AliasProvider::Codex);
        assert_eq!(
            registry
                .provider_for_model("grok-4.7", None)
                .unwrap()
                .name(),
            "grok"
        );
    }

    #[test]
    fn grok_4_7_fast_ids_route_to_grok() {
        let registry = Registry::new(AliasProvider::Codex);
        for model in ["grok-4.7-build-fast", "grok-4.7-fast", "grok-4.7-fast[1m]"] {
            assert_eq!(
                registry.provider_for_model(model, None).unwrap().name(),
                "grok",
                "{model}"
            );
        }
        assert!(
            registry
                .provider_for_model("opencode-go/grok-4.7-fast", None)
                .is_none()
        );
    }

    #[test]
    fn gpt_6_models_route_to_codex() {
        let registry = Registry::new(AliasProvider::Codex);
        for model in [
            "gpt-6-sol",
            "gpt-6-sol-fast",
            "gpt-6-luna",
            "gpt-6.1-sol",
            "gpt-6.1-sol-fast",
            "gpt-6.1-terra",
            "gpt-6.1-terra-fast",
            "gpt-6.2-astra",
            "gpt-6.2-astra-fast",
            "gpt-6.2-sol",
            "gpt-6.2-sol-fast",
            "gpt-6.3-astra",
            "gpt-6.3-astra-fast",
            "gpt-6.3-astra-persistent",
            "gpt-6.3-astra-fast-persistent",
            "gpt-6.3-astra-persistent[1m]",
        ] {
            assert_eq!(
                registry.provider_for_model(model, None).unwrap().name(),
                "codex"
            );
        }
    }

    #[test]
    fn antigravity_names_route_to_antigravity_listed_or_not() {
        let registry = Registry::new(AliasProvider::Codex);
        let advertised = registry.supported_models_for("antigravity");
        assert_eq!(
            advertised,
            [
                "antigravity/gemini-4-carbon",
                "antigravity/gemini-4-hydrogen",
                "antigravity/gemini-4-neon",
                "antigravity/gemini-pro-orchestrator-carbon",
                "antigravity/gemini-pro-orchestrator-neon",
            ],
            "listed sorted"
        );
        for model in advertised.iter().map(String::as_str).chain([
            "antigravity/gemini-4-neon[1m]",
            // Not listed: the prefix still routes, and Google's answer for a
            // model outside the plan is explained by the provider.
            "antigravity/gemini-9-unreleased",
            "antigravity/",
        ]) {
            assert_eq!(
                registry.provider_for_model(model, None).unwrap().name(),
                "antigravity",
                "{model}"
            );
        }
        // The bare Gemini IDs stay with Vertex AI.
        for model in ["gemini-4-hydrogen", "gemini-3.5-flash-lite"] {
            assert_eq!(
                registry.provider_for_model(model, None).unwrap().name(),
                "vertex",
                "{model}"
            );
        }
    }

    #[test]
    fn gemini_routes_listed_and_unlisted_models_without_stealing_bare_gemini_ids() {
        let registry = Registry::new(AliasProvider::Codex);

        for (model, expected) in [
            ("gemini/gemini-4-neon", "gemini"),
            ("gemini/gemini-4-neon[1m]", "gemini"),
            ("gemini/gemini-9-unlisted", "gemini"),
            ("gemini-4-neon", "vertex"),
            ("vertex/gemini-4-neon", "vertex"),
            ("antigravity/gemini-4-neon", "antigravity"),
        ] {
            assert_eq!(
                registry.provider_for_model(model, None).unwrap().name(),
                expected,
                "{model}"
            );
        }
        assert!(
            registry
                .provider_for_model("geminix/gemini-4-neon", None)
                .is_none()
        );
        assert!(
            registry
                .provider_for_model("google-ai/gemini-4-neon", None)
                .is_none(),
            "the provider's earlier prefix is not a model name"
        );
    }

    #[test]
    fn vertex_models_route_to_vertex_without_stealing_existing_provider_ids() {
        let registry = Registry::new(AliasProvider::Codex);
        let advertised = registry.supported_models_for("vertex");
        // The registry also lists the endpoints of this machine's
        // config.json, which the test does not control.
        let registered = advertised
            .iter()
            .filter(|model| !model.starts_with("vertex/endpoint/"))
            .count();
        assert_eq!(registered, 69, "{advertised:?}");
        for model in &advertised {
            assert_eq!(
                registry.provider_for_model(model, None).unwrap().name(),
                "vertex",
                "{model}"
            );
        }
        for model in [
            "gemini-3.5-flash",
            "gemini-3.5-flash[1m]",
            "vertex/gemini-4-argon",
            "vertex/google/gemini-3.5-flash",
            "gemini-4-argon-fast",
            "gemini-4-neon-fast[1m]",
            "vertex/gemini-4-carbon-fast",
            "vertex/google/gemini-4-hydrogen-fast",
            // Not registered: the prefix still routes, and the provider
            // decides whether it can serve the name.
            "vertex/gemini-9-unreleased",
            "vertex/anthropic/claude-sonnet-5",
        ] {
            assert_eq!(
                registry.provider_for_model(model, None).unwrap().name(),
                "vertex",
                "{model}"
            );
        }
        // A bare unregistered Gemini ID is not claimed by anyone, and neither
        // is `-fast` on a model that has no such name.
        for model in ["gemini-9-unreleased", "gemini-3.5-flash-fast"] {
            assert!(
                registry.provider_for_model(model, None).is_none(),
                "{model}"
            );
        }
        // Vertex lists Claude only as `vertex/anthropic/<model-id>`: no bare
        // Claude ID routes to Vertex.
        for model in advertised
            .iter()
            .filter_map(|name| name.strip_prefix("vertex/anthropic/"))
        {
            assert!(
                registry
                    .provider_for_model(model, None)
                    .is_none_or(|provider| provider.name() != "vertex"),
                "{model}"
            );
        }
        // Cursor's Gemini entries keep their prefix.
        assert_eq!(
            registry
                .provider_for_model("cursor:gemini-3.8-flash", None)
                .unwrap()
                .name(),
            "cursor"
        );
        for (model, owner) in [
            ("gpt-6-sol", "codex"),
            ("kimi-k2.6", "kimi"),
            ("grok-4.7", "grok"),
            ("muse-spark-1.3", "muse"),
            ("kimi-k3.1-pro", "kimi"),
            ("glm-5.4", "opencode"),
            ("opencode-go/kimi-k3.1-pro", "opencode"),
            ("cursor:gpt-5.5", "cursor"),
            ("haiku", "codex"),
            ("claude-opus-5-5", "codex"),
            ("claude-sonnet-5", "codex"),
        ] {
            assert_eq!(
                registry.provider_for_model(model, None).unwrap().name(),
                owner,
                "{model}"
            );
        }
        assert!(
            registry
                .list_provider_names()
                .iter()
                .any(|name| name == "vertex")
        );
    }

    /// A provider that only names itself and lists fixed models, standing
    /// in for one whose routing a test compares.
    struct NamedModels {
        name: &'static str,
        models: Vec<String>,
    }

    #[async_trait]
    impl Provider for NamedModels {
        fn name(&self) -> &'static str {
            self.name
        }

        fn supported_models(&self) -> Vec<String> {
            self.models.clone()
        }

        fn cli(&self) -> &'static dyn CliHandlers {
            &CODEX_CLI
        }

        async fn handle_messages(&self, _body: MessagesRequest, ctx: RequestContext) -> Response {
            placeholder_provider_response("messages", &ctx.provider)
        }

        async fn handle_count_tokens(
            &self,
            _body: MessagesRequest,
            ctx: RequestContext,
        ) -> Response {
            placeholder_provider_response("count_tokens", &ctx.provider)
        }
    }

    #[test]
    fn ollama_names_route_to_ollama_listed_or_not_and_other_names_keep_their_owner() {
        let others = || -> Vec<Arc<dyn Provider>> {
            vec![
                Arc::new(NamedModels {
                    name: "kimi",
                    models: KIMI_MODELS
                        .iter()
                        .map(|model| (*model).to_string())
                        .collect(),
                }),
                Arc::new(NamedModels {
                    name: "opencode",
                    models: crate::providers::opencode::advertised_models(),
                }),
            ]
        };
        // Without a key the provider sends nothing anywhere.
        let ollama = crate::providers::ollama::OllamaProvider::from_settings(
            &std::collections::HashMap::new(),
            None,
        )
        .expect("on by default");
        let without = Registry::from_providers(AliasProvider::Codex, others());
        let with = Registry::from_providers(
            AliasProvider::Codex,
            others()
                .into_iter()
                .chain([Arc::new(ollama) as Arc<dyn Provider>]),
        );
        let owner = |registry: &Registry, model: &str| {
            registry
                .provider_for_model(model, None)
                .map(|provider| provider.name())
        };
        for model in [
            "ollama/glm-5.3-flash",
            "ollama/glm-5.3-flash[1m]",
            "ollama/gemma4:31b",
            "ollama/gemma4:31b[1m]",
            "ollama/a-model-no-list-names",
        ] {
            assert_eq!(owner(&with, model), Some("ollama"), "{model}");
            assert_eq!(owner(&without, model), None, "{model}");
        }
        for (model, expected) in [
            // OpenCode Go serves this name; Ollama Cloud must not take it.
            ("glm-5.3-flash", Some("opencode")),
            ("gemma4:31b", None),
            ("kimi-k3.1-pro", Some("kimi")),
            ("kimi-k2.6", Some("kimi")),
            // Kimi Code retires it on 2026-12-18, and OpenCode Go serves it
            // only by prefix.
            ("kimi-k3", None),
            // OpenCode Go no longer serves it.
            ("kimi-k2.7-code", None),
        ] {
            assert_eq!(owner(&without, model), expected, "{model}");
            assert_eq!(owner(&with, model), expected, "{model}");
        }
        // A live catalog that was never read lists nothing, under its name.
        assert_eq!(with.grouped_models().get("ollama"), Some(&Vec::new()));
        assert!(with.unknown_model_message().contains("ollama: "));
        assert!(!without.unknown_model_message().contains("ollama"));
    }

    #[test]
    fn orcarouter_names_route_by_prefix_without_stealing_other_providers() {
        let others = || -> Vec<Arc<dyn Provider>> {
            vec![
                Arc::new(NamedModels {
                    name: "kimi",
                    models: KIMI_MODELS
                        .iter()
                        .map(|model| (*model).to_string())
                        .collect(),
                }),
                Arc::new(NamedModels {
                    name: "opencode",
                    models: crate::providers::opencode::advertised_models(),
                }),
                Arc::new(NamedModels {
                    name: "codex",
                    models: vec!["gpt-5.6-luna".to_string()],
                }),
            ]
        };
        let orcarouter = crate::providers::orcarouter::OrcaRouterProvider::from_settings(
            &std::collections::HashMap::new(),
            None,
        )
        .expect("on by default");
        let without = Registry::from_providers(AliasProvider::Codex, others());
        let with = Registry::from_providers(
            AliasProvider::Codex,
            others()
                .into_iter()
                .chain([Arc::new(orcarouter) as Arc<dyn Provider>]),
        );
        let owner = |registry: &Registry, model: &str| {
            registry
                .provider_for_model(model, None)
                .map(|provider| provider.name())
        };
        for model in [
            "orcarouter/auto",
            "orcarouter/free",
            "orcarouter/fusion",
            "orcarouter/anthropic/claude-opus-5",
            "orcarouter/anthropic/claude-opus-5[1m]",
            "orcarouter/orcarouter/my-custom-router",
            "orcarouter/unlisted-model",
        ] {
            assert_eq!(owner(&with, model), Some("orcarouter"), "{model}");
            assert_eq!(owner(&without, model), None, "{model}");
        }
        for (model, expected) in [
            ("gpt-5.6-luna", Some("codex")),
            ("kimi-k2.6", Some("kimi")),
            ("glm-5.3-flash", Some("opencode")),
            ("claude-opus-5", Some("codex")),
        ] {
            assert_eq!(owner(&with, model), expected, "{model}");
        }
    }

    #[test]
    fn opencode_models_route_without_stealing_existing_provider_ids() {
        let registry = Registry::new(AliasProvider::Codex);
        let owner = |model: &str| {
            registry
                .provider_for_model(model, None)
                .map(|provider| provider.name())
        };
        assert_eq!(owner("glm-5.4"), Some("opencode"));
        assert_eq!(owner("kimi-k3.1-pro"), Some("kimi"));
        assert_eq!(owner("opencode-go/kimi-k3.1-pro"), Some("opencode"));
        for (model, expected) in [
            ("gpt-6-luna", Some("codex")),
            ("gpt-5.6-luna", Some("codex")),
            ("grok-4.7", Some("grok")),
            ("kimi-k3.1-pro", Some("kimi")),
            // Prefix-only so that a bare name never switches provider.
            ("kimi-k3", None),
            ("muse-ember-1.1", Some("muse")),
        ] {
            assert_eq!(owner(model), expected, "{model}");
            assert_eq!(
                owner(&format!("opencode-go/{model}")),
                Some("opencode"),
                "opencode-go/{model}"
            );
        }
        // Dropped from the OpenCode Go catalog.
        for model in ["opencode-go/glm-5.2", "opencode-go/kimi-k2.7-code"] {
            assert_eq!(owner(model), None, "{model}");
        }
    }
}

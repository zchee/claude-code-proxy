//! Advisory model metadata from `$CODEX_HOME/models_cache.json` (default
//! `~/.codex/models_cache.json`). No credentials are read and no network requests
//! are made. Cache age, client version and provider identity do not establish
//! authorization: the upstream still decides access. Compiled models remain the
//! baseline even when this optional cache is absent or invalid.
//!
//! Snapshots are checked at most once per second and parsed only on metadata
//! changes. Invalid or missing files clear the extension, not the baseline.

use std::{
    collections::HashSet,
    fs,
    io::Read,
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
    time::{Duration, Instant, SystemTime},
};

use serde::Deserialize;

const MAX_CACHE_BYTES: u64 = 8 * 1024 * 1024;
const MAX_MODELS: usize = 4096;
const CHECK_INTERVAL: Duration = Duration::from_secs(1);
const MAX_TURN_BUDGET_TEXT_BYTES: usize = 64 * 1024;
const DEADLINE_PLACEHOLDER: &str = "{{ deadline }}";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogModel {
    pub slug: String,
    pub use_responses_lite: bool,
    pub supported_in_api: bool,
    pub listed: bool,
    pub persistent_turn_budget: Option<PersistentTurnBudget>,
    /// Whether the entry's `available_access_programs.cyber` offers
    /// `daybreak_blue` to the signed-in account. `None` when the entry carries
    /// no readable access-program metadata.
    pub daybreak: Option<bool>,
}

/// The time budget the Codex CLI gives a persistent-reasoning turn, from the
/// model's `model_messages.persistent_turn_budget`: developer instructions, a
/// deadline sentence with a `{{ deadline }}` placeholder, the budget length,
/// and how often the deadline moves forward.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct PersistentTurnBudget {
    pub instructions: String,
    pub deadline_template: String,
    pub budget_seconds: u32,
    #[serde(default)]
    pub refresh_interval_seconds: Option<u32>,
}

impl PersistentTurnBudget {
    fn is_usable(&self) -> bool {
        !self.instructions.trim().is_empty()
            && self.instructions.len() <= MAX_TURN_BUDGET_TEXT_BYTES
            && self.deadline_template.len() <= MAX_TURN_BUDGET_TEXT_BYTES
            && self.deadline_template.contains(DEADLINE_PLACEHOLDER)
            && self.budget_seconds > 0
            && self.refresh_interval_seconds != Some(0)
    }

    /// The deadline sentence for `deadline`, already formatted as the Codex CLI
    /// formats times.
    pub fn deadline_message(&self, deadline: &str) -> String {
        self.deadline_template
            .replace(DEADLINE_PLACEHOLDER, deadline)
    }
}

#[derive(Deserialize)]
struct CacheFile {
    models: Vec<serde_json::Value>,
}

#[derive(Deserialize)]
struct CacheModel {
    slug: String,
    #[serde(default)]
    use_responses_lite: bool,
    supported_in_api: bool,
    visibility: Visibility,
    #[serde(default)]
    model_messages: Option<serde_json::Value>,
    #[serde(default)]
    available_access_programs: Option<serde_json::Value>,
}

/// The access program the Codex CLI selects for Daybreak Blue.
const DAYBREAK_BLUE_PROGRAM: &str = "daybreak_blue";

/// `daybreak_availability` values with which the backend refuses the program
/// for this account even though `cyber` lists it.
const DAYBREAK_REFUSED: [&str; 2] = ["enrollment_required", "unavailable_for_model"];

/// Reads whether `available_access_programs.cyber` lists Daybreak Blue and
/// `daybreak_availability` does not refuse it. Missing or malformed metadata is
/// unknown, never an offer.
fn parse_daybreak(programs: Option<&serde_json::Value>) -> Option<bool> {
    let programs = programs?;
    let cyber = programs.get("cyber")?.as_array()?;
    let listed = cyber
        .iter()
        .any(|program| program.as_str() == Some(DAYBREAK_BLUE_PROGRAM));
    let refused = programs
        .get("daybreak_availability")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|availability| DAYBREAK_REFUSED.contains(&availability));
    Some(listed && !refused)
}

/// A malformed or unusable budget is ignored rather than hiding the model.
fn parse_turn_budget(model_messages: Option<&serde_json::Value>) -> Option<PersistentTurnBudget> {
    let budget = model_messages?.get("persistent_turn_budget")?;
    serde_json::from_value::<PersistentTurnBudget>(budget.clone())
        .ok()
        .filter(PersistentTurnBudget::is_usable)
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Visibility {
    List,
    Hide,
    None,
}

#[derive(Default)]
struct CacheState {
    path: Option<PathBuf>,
    checked_at: Option<Instant>,
    key: Option<(SystemTime, u64)>,
    models: Vec<CatalogModel>,
}

static CACHE: OnceLock<Mutex<CacheState>> = OnceLock::new();

fn catalog_path() -> Option<PathBuf> {
    let home = std::env::var_os("CODEX_HOME").filter(|dir| !dir.is_empty());
    let dir = home.or_else(|| {
        std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .filter(|dir| !dir.is_empty())
            .map(|home| PathBuf::from(home).join(".codex").into_os_string())
    })?;
    Some(PathBuf::from(dir).join("models_cache.json"))
}

/// Slugs must not impersonate local aliases, tier suffixes or provider syntax.
fn valid_slug(slug: &str) -> bool {
    !slug.is_empty()
        && slug.len() <= 128
        && slug.as_bytes()[0].is_ascii_alphanumeric()
        && slug
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.'))
        && !slug.ends_with("-fast")
        && !slug.ends_with("-ultrafast")
        && !slug.ends_with("-persistent")
        && !slug.ends_with("-daybreak")
        && !crate::registry::is_anthropic_alias(slug)
        && !crate::registry::is_cursor_model(slug)
}

/// Malformed entries are skipped; required metadata must not grant access by
/// default. The optional Lite field defaults to false, as it does in Codex.
fn parse_catalog(bytes: &[u8]) -> Option<Vec<CatalogModel>> {
    if bytes.len() as u64 > MAX_CACHE_BYTES {
        return None;
    }
    let file: CacheFile = serde_json::from_slice(bytes).ok()?;
    if file.models.len() > MAX_MODELS {
        return None;
    }
    let mut seen = HashSet::new();
    Some(
        file.models
            .into_iter()
            .filter_map(|value| serde_json::from_value::<CacheModel>(value).ok())
            .filter(|model| valid_slug(&model.slug) && seen.insert(model.slug.clone()))
            .map(|model| CatalogModel {
                persistent_turn_budget: parse_turn_budget(model.model_messages.as_ref()),
                daybreak: parse_daybreak(model.available_access_programs.as_ref()),
                listed: matches!(model.visibility, Visibility::List),
                slug: model.slug,
                use_responses_lite: model.use_responses_lite,
                supported_in_api: model.supported_in_api,
            })
            .collect(),
    )
}

impl CacheState {
    fn load(&mut self, path: Option<&Path>, now: Instant) -> Vec<CatalogModel> {
        if self.path.as_deref() != path {
            *self = Self {
                path: path.map(Path::to_path_buf),
                ..Self::default()
            };
        }
        if self
            .checked_at
            .is_some_and(|last| now.duration_since(last) < CHECK_INTERVAL)
        {
            return self.models.clone();
        }
        self.checked_at = Some(now);
        let metadata = path
            .and_then(|p| fs::metadata(p).ok())
            .filter(|meta| meta.is_file() && meta.len() <= MAX_CACHE_BYTES);
        let key = metadata.and_then(|meta| Some((meta.modified().ok()?, meta.len())));
        if key.is_some() && key == self.key {
            return self.models.clone();
        }
        self.key = None;
        self.models = path
            .filter(|_| key.is_some())
            .and_then(|p| {
                let file = fs::File::open(p).ok()?;
                let mut bytes = Vec::new();
                file.take(MAX_CACHE_BYTES + 1)
                    .read_to_end(&mut bytes)
                    .ok()?;
                self.key = key;
                parse_catalog(&bytes)
            })
            .unwrap_or_default();
        self.models.clone()
    }
}

pub fn catalog_models() -> Vec<CatalogModel> {
    CACHE
        .get_or_init(|| Mutex::new(CacheState::default()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .load(catalog_path().as_deref(), Instant::now())
}

pub fn catalog_model(slug: &str) -> Option<CatalogModel> {
    catalog_models()
        .into_iter()
        .find(|model| model.slug == slug)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn fixture(slug: &str) -> Vec<u8> {
        serde_json::to_vec(
            &json!({"fetched_at":"2020-01-01T00:00:00Z", "client_version":"old", "models":[
                {"slug":slug,"supported_in_api":true,"visibility":"list","use_responses_lite":true}
            ]}),
        )
        .unwrap()
    }

    #[test]
    fn parses_metadata_without_trusting_incomplete_entries() {
        let models = parse_catalog(br#"{"models":[
            {"slug":"gpt-future","supported_in_api":true,"visibility":"list","use_responses_lite":true},
            {"slug":"gpt-hidden","supported_in_api":true,"visibility":"hide"},
            {"slug":"gpt-denied","supported_in_api":false,"visibility":"list"},
            {"slug":"gpt-incomplete"},
            {"slug":"gpt-bad","supported_in_api":"true","visibility":"list"},
            {"slug":"gpt-future","supported_in_api":false,"visibility":"hide"},
            {"slug":"gpt-unknown-visibility","supported_in_api":true,"visibility":"unknown"}
        ]}"#).unwrap();
        assert_eq!(models.len(), 3);
        assert!(models[0].use_responses_lite);
        assert!(!models[1].listed);
        assert!(!models[1].use_responses_lite);
        assert!(!models[2].supported_in_api);
    }

    #[test]
    fn reads_a_usable_persistent_turn_budget_and_ignores_a_broken_one() {
        let budget = |value: serde_json::Value| {
            json!({"slug":"gpt-p","supported_in_api":true,"visibility":"list",
                "model_messages":{"persistent_turn_budget":value}})
        };
        let good = json!({
            "instructions":"Be persistent.",
            "deadline_template":"The task deadline is {{ deadline }}.",
            "budget_seconds":86400,
            "refresh_interval_seconds":43200
        });
        let mut no_placeholder = good.clone();
        no_placeholder["deadline_template"] = json!("No deadline here.");
        let mut zero_budget = good.clone();
        zero_budget["budget_seconds"] = json!(0);
        let mut zero_refresh = good.clone();
        zero_refresh["refresh_interval_seconds"] = json!(0);
        let mut blank = good.clone();
        blank["instructions"] = json!("  ");
        let mut no_refresh = good.clone();
        no_refresh
            .as_object_mut()
            .unwrap()
            .remove("refresh_interval_seconds");

        let tests = [
            ("success: complete budget", good, Some(Some(43_200))),
            ("success: refresh is optional", no_refresh, Some(None)),
            ("error: template without placeholder", no_placeholder, None),
            ("error: zero budget", zero_budget, None),
            ("error: zero refresh interval", zero_refresh, None),
            ("error: blank instructions", blank, None),
            ("error: wrong type", json!("24h"), None),
        ];
        for (name, value, expected) in tests {
            let bytes = serde_json::to_vec(&json!({"models":[budget(value)]})).unwrap();
            let models = parse_catalog(&bytes).unwrap();
            assert_eq!(models.len(), 1, "{name}: the model stays listed");
            let parsed = models[0].persistent_turn_budget.as_ref();
            assert_eq!(
                parsed.map(|budget| budget.refresh_interval_seconds),
                expected,
                "{name}"
            );
        }

        let models = parse_catalog(
            br#"{"models":[
            {"slug":"gpt-plain","supported_in_api":true,"visibility":"list"}
        ]}"#,
        )
        .unwrap();
        assert_eq!(models[0].persistent_turn_budget, None);
    }

    #[test]
    fn reads_daybreak_blue_from_the_access_programs_and_treats_bad_metadata_as_unknown() {
        let entry = |programs: Option<serde_json::Value>| {
            let mut model = json!({"slug":"gpt-d","supported_in_api":true,"visibility":"list"});
            if let Some(programs) = programs {
                model["available_access_programs"] = programs;
            }
            model
        };
        let tests = [
            (
                "success: daybreak_blue offered",
                Some(
                    json!({"cyber":["standard","daybreak_blue"],"daybreak_availability":"available"}),
                ),
                Some(true),
            ),
            (
                "success: standard only",
                Some(json!({"cyber":["standard"],"daybreak_availability":"unavailable_for_model"})),
                Some(false),
            ),
            (
                "success: availability field is optional",
                Some(json!({"cyber":["standard","daybreak_blue"]})),
                Some(true),
            ),
            (
                "success: enrollment still required",
                Some(
                    json!({"cyber":["daybreak_blue"],"daybreak_availability":"enrollment_required"}),
                ),
                Some(false),
            ),
            (
                "success: unavailable for the model",
                Some(
                    json!({"cyber":["daybreak_blue"],"daybreak_availability":"unavailable_for_model"}),
                ),
                Some(false),
            ),
            (
                "success: daybreak_red alone is not Daybreak Blue",
                Some(json!({"cyber":["daybreak_red"]})),
                Some(false),
            ),
            ("error: no metadata", None, None),
            (
                "error: cyber is not a list",
                Some(json!({"cyber":"daybreak_blue"})),
                None,
            ),
            (
                "error: metadata is not an object",
                Some(json!(["daybreak_blue"])),
                None,
            ),
        ];
        for (name, programs, expected) in tests {
            let bytes = serde_json::to_vec(&json!({"models":[entry(programs)]})).unwrap();
            let models = parse_catalog(&bytes).unwrap();
            assert_eq!(models.len(), 1, "{name}: the model stays listed");
            assert_eq!(models[0].daybreak, expected, "{name}");
        }
    }

    #[test]
    fn a_slug_ending_in_the_daybreak_suffix_is_not_trusted() {
        let models = parse_catalog(
            br#"{"models":[
            {"slug":"gpt-6-sol-daybreak","supported_in_api":true,"visibility":"list"}
        ]}"#,
        )
        .unwrap();
        assert!(models.is_empty());
    }

    #[test]
    fn deadline_message_fills_the_placeholder() {
        let budget = PersistentTurnBudget {
            instructions: "x".to_string(),
            deadline_template: "The task deadline is {{ deadline }}.".to_string(),
            budget_seconds: 1,
            refresh_interval_seconds: None,
        };
        assert_eq!(
            budget.deadline_message("2026-12-13 00:00:00 UTC"),
            "The task deadline is 2026-12-13 00:00:00 UTC."
        );
    }

    #[test]
    fn rejects_reserved_or_unsafe_slugs() {
        for slug in [
            "",
            "../gpt-test",
            "gpt-test\n",
            "gpt-test[1m]",
            "gpt-test-fast",
            "gpt-test-ultrafast",
            "gpt-test-persistent",
            "opus",
            "claude-sonnet-5",
            "cursor",
            "cursor:test",
            "-test",
        ] {
            assert!(!valid_slug(slug), "{slug:?}");
        }
        assert!(!valid_slug(&"a".repeat(129)));
        assert!(valid_slug("gpt-7.2-codex"));
    }

    #[test]
    fn invalid_or_oversized_catalog_is_not_an_extension() {
        for bytes in [b"not json".as_slice(), b"[]", b"{}", b"{\"models\":null}"] {
            assert!(parse_catalog(bytes).is_none());
        }
        assert!(parse_catalog(&vec![b' '; MAX_CACHE_BYTES as usize + 1]).is_none());
        let many = serde_json::to_vec(&json!({"models":vec![json!({}); MAX_MODELS + 1]})).unwrap();
        assert!(parse_catalog(&many).is_none());
        assert_eq!(parse_catalog(b"{\"models\":[]}").unwrap(), vec![]);
    }

    #[test]
    fn snapshots_refresh_and_never_cross_paths() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.json");
        let b = dir.path().join("b.json");
        fs::write(&a, fixture("gpt-a")).unwrap();
        fs::write(&b, fixture("gpt-b")).unwrap();
        let now = Instant::now();
        let later = now + CHECK_INTERVAL;
        let mut state = CacheState::default();
        assert_eq!(state.load(Some(&a), now)[0].slug, "gpt-a");
        // Switching paths bypasses the polling interval, even at equal size.
        assert_eq!(state.load(Some(&b), now)[0].slug, "gpt-b");
        fs::write(&b, b"broken").unwrap();
        assert_eq!(state.load(Some(&b), now)[0].slug, "gpt-b");
        assert!(state.load(Some(&b), later).is_empty());
        fs::write(&b, fixture("gpt-restored")).unwrap();
        assert_eq!(
            state.load(Some(&b), later + CHECK_INTERVAL)[0].slug,
            "gpt-restored"
        );
        fs::remove_file(&b).unwrap();
        assert!(state.load(Some(&b), later + CHECK_INTERVAL * 2).is_empty());
        assert!(state.load(None, later + CHECK_INTERVAL * 3).is_empty());
        assert!(
            state
                .load(Some(dir.path()), later + CHECK_INTERVAL * 4)
                .is_empty()
        );
    }
}

//! Context the Codex CLI adds to each persistent-reasoning request, rebuilt for
//! Claude Code requests, which arrive without it on every call.
//!
//! The Codex CLI tells the model its turn's deadline (from the catalog's
//! `persistent_turn_budget`) and the current time. The deadline counts from the
//! start of the user turn, so the proxy remembers when it first saw each turn of
//! each conversation. That memory lives only in this process: after a restart a
//! turn's budget counts from the first request the new process sees.

use std::collections::HashMap;
use std::sync::Mutex;

use jiff::{SignedDuration, Timestamp};
use serde_json::Value;

use super::model_catalog::PersistentTurnBudget;
use super::request::{ResponsesContentPart, ResponsesInputItem};
use crate::anthropic::schema::MessagesRequest;
use crate::request_identity::ConversationIdentity;

const MAX_TRACKED_CONVERSATIONS: usize = 10_000;
/// Longer than any budget the catalog has offered (24 hours), so a live turn is
/// never forgotten while an abandoned one is.
const FORGET_AFTER: SignedDuration = SignedDuration::from_hours(72);

struct TurnStart {
    turn: usize,
    started: Timestamp,
    last_seen: Timestamp,
}

static TURN_STARTS: Mutex<Option<HashMap<ConversationIdentity, TurnStart>>> = Mutex::new(None);

/// Formats a time the way the Codex CLI does in its reminders and deadlines.
fn format_utc(time: Timestamp) -> String {
    time.strftime("%Y-%m-%d %H:%M:%S UTC").to_string()
}

const SYSTEM_REMINDER_PREFIX: &str = "<system-reminder>";
const SYSTEM_REMINDER_SUFFIX: &str = "</system-reminder>";
const TIME_REMINDER_PREFIX: &str = "<current_time_reminder>";
const TURN_BUDGET_PREFIX: &str = "<developer_instructions>";

/// Whether `text` holds nothing but `<system-reminder>` blocks, which Claude Code
/// adds itself; any other text in it is the user's.
fn is_system_reminder(text: &str) -> bool {
    let mut rest = text.trim_start();
    if !rest.starts_with(SYSTEM_REMINDER_PREFIX) {
        return false;
    }
    while let Some(after_open) = rest.strip_prefix(SYSTEM_REMINDER_PREFIX) {
        let Some((_, after_close)) = after_open.split_once(SYSTEM_REMINDER_SUFFIX) else {
            return false;
        };
        rest = after_close.trim_start();
    }
    rest.is_empty()
}

/// Whether a user message starts a new turn. A message carrying a tool result
/// continues the turn, even when Claude Code adds text beside the result (hook
/// output, queued input), and so does a message of system reminders only.
fn starts_user_turn(content: &Value) -> bool {
    match content {
        Value::String(text) => !is_system_reminder(text),
        Value::Array(blocks) => {
            !blocks
                .iter()
                .any(|block| block.get("type").and_then(Value::as_str) == Some("tool_result"))
                && blocks.iter().any(|block| {
                    block.get("type").and_then(Value::as_str) != Some("text")
                        || !block
                            .get("text")
                            .and_then(Value::as_str)
                            .is_some_and(is_system_reminder)
                })
        }
        _ => true,
    }
}

/// Counts the user turns in a Claude Code transcript; see [`starts_user_turn`].
pub(crate) fn user_turn_count(req: &MessagesRequest) -> usize {
    req.messages
        .iter()
        .filter(|message| message.role == "user" && starts_user_turn(&message.content))
        .count()
}

fn is_persistent_context(item: &ResponsesInputItem) -> bool {
    let ResponsesInputItem::Message { role, content } = item else {
        return false;
    };
    role == "developer"
        && matches!(
            content.as_slice(),
            [ResponsesContentPart::InputText { text }]
                if text.starts_with(TIME_REMINDER_PREFIX) || text.starts_with(TURN_BUDGET_PREFIX)
        )
}

/// How many items at the end of `input` are the persistent context this module
/// appends. A recorded transcript leaves them out, so the next request's input,
/// which no longer carries them, still extends the recorded one; the upstream
/// keeps them in its own history, as the Codex CLI keeps them in its history.
pub(crate) fn persistent_context_tail_len(input: &[ResponsesInputItem]) -> usize {
    input
        .iter()
        .rev()
        .take(2)
        .take_while(|item| is_persistent_context(item))
        .count()
}

/// When the current turn of `conversation` started. A conversation the proxy
/// cannot identify gets `now`, so its deadline is a full budget away.
pub(crate) fn turn_start(
    conversation: Option<&ConversationIdentity>,
    turn: usize,
    now: Timestamp,
) -> Timestamp {
    let Some(conversation) = conversation else {
        return now;
    };
    let mut guard = TURN_STARTS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let starts = guard.get_or_insert_with(HashMap::new);
    if let Some(entry) = starts.get_mut(conversation)
        && entry.turn == turn
    {
        entry.last_seen = now;
        return entry.started;
    }
    starts.retain(|_, entry| now.duration_since(entry.last_seen) < FORGET_AFTER);
    if starts.len() >= MAX_TRACKED_CONVERSATIONS
        && !starts.contains_key(conversation)
        && let Some(oldest) = starts
            .iter()
            .min_by_key(|(_, entry)| entry.last_seen)
            .map(|(key, _)| key.clone())
    {
        starts.remove(&oldest);
    }
    starts.insert(
        conversation.clone(),
        TurnStart {
            turn,
            started: now,
            last_seen: now,
        },
    );
    now
}

/// The deadline in force at `now`: a full budget from the turn's start, moved
/// forward by whole refresh intervals as they pass, as the Codex CLI renews it.
pub(crate) fn deadline(
    budget: &PersistentTurnBudget,
    start: Timestamp,
    now: Timestamp,
) -> Timestamp {
    let elapsed = now.duration_since(start).as_secs().max(0);
    let renewed = match budget.refresh_interval_seconds.map(i64::from) {
        Some(interval) if interval > 0 => elapsed / interval * interval,
        _ => 0,
    };
    start
        .saturating_add(SignedDuration::from_secs(
            renewed + i64::from(budget.budget_seconds),
        ))
        .unwrap_or(Timestamp::MAX)
}

fn developer_message(text: String) -> ResponsesInputItem {
    ResponsesInputItem::Message {
        role: "developer".to_string(),
        content: vec![ResponsesContentPart::InputText { text }],
    }
}

/// The turn-budget developer message, in the Codex CLI's wording.
pub(crate) fn turn_budget_message(
    budget: &PersistentTurnBudget,
    deadline: Timestamp,
) -> ResponsesInputItem {
    developer_message(format!(
        "{TURN_BUDGET_PREFIX}{}</developer_instructions>\n\n{}",
        budget.instructions,
        budget.deadline_message(&format_utc(deadline))
    ))
}

/// The current-time developer message, in the Codex CLI's wording.
pub(crate) fn current_time_reminder(now: Timestamp) -> ResponsesInputItem {
    developer_message(format!(
        "{TIME_REMINDER_PREFIX}It is {}.</current_time_reminder>",
        format_utc(now)
    ))
}

#[cfg(test)]
#[path = "persistent_tests.rs"]
mod tests;

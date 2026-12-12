use super::*;
use serde_json::json;

fn at(time: &str) -> Timestamp {
    time.parse().unwrap()
}

fn budget(refresh: Option<u32>) -> PersistentTurnBudget {
    PersistentTurnBudget {
        instructions: "# Instructions\n\nBe extremely persistent.".to_string(),
        deadline_template: "The task deadline is {{ deadline }}.".to_string(),
        budget_seconds: 86_400,
        refresh_interval_seconds: refresh,
    }
}

fn request(messages: Value) -> MessagesRequest {
    serde_json::from_value(json!({"model":"gpt-6.3-astra","messages":messages})).unwrap()
}

fn conversation(name: &str) -> ConversationIdentity {
    ConversationIdentity::Agent(format!("persistent-test-{name}"), "agent".to_string())
}

#[test]
fn current_time_reminder_matches_the_codex_cli_wording() {
    assert_eq!(
        serde_json::to_value(current_time_reminder(at("2026-12-12T13:07:31.9Z"))).unwrap(),
        json!({
            "type": "message",
            "role": "developer",
            "content": [{
                "type": "input_text",
                "text": "<current_time_reminder>It is 2026-12-12 13:07:31 UTC.</current_time_reminder>"
            }]
        })
    );
}

#[test]
fn turn_budget_message_matches_the_codex_cli_wording() {
    let message = turn_budget_message(&budget(None), at("2026-12-13T13:07:31Z"));
    assert_eq!(
        serde_json::to_value(message).unwrap()["content"][0]["text"],
        "<developer_instructions># Instructions\n\nBe extremely persistent.</developer_instructions>\n\nThe task deadline is 2026-12-13 13:07:31 UTC."
    );
}

#[test]
fn deadline_is_a_full_budget_after_the_start_and_moves_by_whole_refresh_intervals() {
    let start = at("2026-12-12T00:00:00Z");
    let tests = [
        (None, "2026-12-12T00:00:00Z", "2026-12-13T00:00:00Z"),
        (None, "2026-12-12T23:59:59Z", "2026-12-13T00:00:00Z"),
        (Some(43_200), "2026-12-12T11:59:59Z", "2026-12-13T00:00:00Z"),
        (Some(43_200), "2026-12-12T12:00:00Z", "2026-12-13T12:00:00Z"),
        (Some(43_200), "2026-12-13T01:00:00Z", "2026-12-14T00:00:00Z"),
        // A clock that went backwards never moves the deadline before the start's.
        (Some(43_200), "2026-12-11T00:00:00Z", "2026-12-13T00:00:00Z"),
    ];
    for (refresh, now, expected) in tests {
        assert_eq!(
            deadline(&budget(refresh), start, at(now)),
            at(expected),
            "{refresh:?} {now}"
        );
    }
}

#[test]
fn user_turns_ignore_tool_results() {
    let tests = [
        (json!([]), 0),
        (json!([{"role":"user","content":"first"}]), 1),
        (
            json!([
                {"role":"user","content":"first"},
                {"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"Bash","input":{}}]},
                {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"ok"}]}
            ]),
            1,
        ),
        (
            json!([
                {"role":"user","content":"first"},
                {"role":"assistant","content":"done"},
                {"role":"user","content":[{"type":"text","text":"second"}]}
            ]),
            2,
        ),
        (
            json!([
                {"role":"user","content":"first"},
                {"role":"user","content":[
                    {"type":"tool_result","tool_use_id":"t1","content":"ok"},
                    {"type":"text","text":"queued input beside a tool result"}
                ]}
            ]),
            1,
        ),
        (
            json!([
                {"role":"user","content":"first"},
                {"role":"user","content":"<system-reminder>\nhook output\n</system-reminder>"},
                {"role":"user","content":[{"type":"text","text":"  <system-reminder>x</system-reminder>"}]}
            ]),
            1,
        ),
        (
            json!([
                {"role":"user","content":[
                    {"type":"text","text":"<system-reminder>context</system-reminder>"},
                    {"type":"text","text":"real question"}
                ]}
            ]),
            1,
        ),
        (
            json!([{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AA=="}}]}]),
            1,
        ),
        (
            json!([
                {"role":"user","content":"first"},
                {"role":"user","content":"<system-reminder>a</system-reminder>\n<system-reminder>b</system-reminder>\n"},
                {"role":"user","content":"<system-reminder>ctx</system-reminder>\nfix X"},
                {"role":"user","content":"<system-reminder>unterminated"}
            ]),
            3,
        ),
    ];
    for (messages, expected) in tests {
        assert_eq!(
            user_turn_count(&request(messages.clone())),
            expected,
            "{messages}"
        );
    }
}

#[test]
fn turn_start_is_remembered_per_conversation_and_turn() {
    let main = conversation("main");
    let other = conversation("other");
    let t0 = at("2026-12-12T00:00:00Z");
    let t1 = at("2026-12-12T05:00:00Z");
    let t2 = at("2026-12-12T09:00:00Z");

    assert_eq!(turn_start(Some(&main), 1, t0), t0);
    assert_eq!(
        turn_start(Some(&main), 1, t1),
        t0,
        "same turn keeps its start"
    );
    assert_eq!(
        turn_start(Some(&other), 1, t1),
        t1,
        "conversations are separate"
    );
    assert_eq!(
        turn_start(Some(&main), 2, t2),
        t2,
        "a new turn starts again"
    );
    assert_eq!(turn_start(Some(&main), 2, at("2026-12-12T10:00:00Z")), t2);
    assert_eq!(
        turn_start(None, 7, t2),
        t2,
        "unidentified requests start now"
    );
}

#[test]
fn turn_start_forgets_conversations_idle_past_the_retention_window() {
    let idle = conversation("idle");
    let t0 = at("2026-11-01T00:00:00Z");
    assert_eq!(turn_start(Some(&idle), 1, t0), t0);
    // Any insertion prunes idle entries; then the same turn starts again.
    let later = at("2026-11-05T00:00:00Z");
    turn_start(Some(&conversation("pruner")), 1, later);
    assert_eq!(turn_start(Some(&idle), 1, later), later);
}

#[test]
fn persistent_context_tail_counts_only_the_appended_messages() {
    let now = at("2026-12-12T00:00:00Z");
    let user = ResponsesInputItem::Message {
        role: "user".to_string(),
        content: vec![ResponsesContentPart::InputText {
            text: "<current_time_reminder>typed by the user".to_string(),
        }],
    };
    let instructions = developer_message("Claude Code instructions".to_string());
    let budget_item = turn_budget_message(&budget(None), now);
    let reminder = current_time_reminder(now);
    let tests = [
        (vec![], 0),
        (vec![user.clone()], 0),
        (vec![instructions.clone(), user.clone()], 0),
        (vec![user.clone(), reminder.clone()], 1),
        (vec![user.clone(), budget_item.clone(), reminder.clone()], 2),
        (vec![reminder.clone(), user.clone()], 0),
    ];
    for (input, expected) in tests {
        assert_eq!(persistent_context_tail_len(&input), expected, "{input:?}");
    }
}

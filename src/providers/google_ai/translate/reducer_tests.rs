use serde_json::json;

use super::*;
use crate::providers::google_ai::translate::envelope::decode_envelope;

fn options(streamed: bool) -> ResponseOptions {
    ResponseOptions {
        message_id: "msg_synthetic".into(),
        requested_model: "google-ai/gemini-synthetic[1m]".into(),
        upstream_model: "gemini-synthetic".into(),
        envelope_cap: 1024,
        unknown_policy: UnknownPolicy::Skip,
        function_names: HashSet::from(["tool".into()]),
        streamed,
        buffer_limit: MAX_BUFFERED_RESPONSE_BYTES,
        capabilities: Capabilities::default(),
    }
}

fn feed(response: &mut Response, json: Value) -> Actions {
    response.frame(Frame::Sse(&SseEvent {
        event: None,
        data: json.to_string(),
    }))
}

fn start(index: usize, step: Value) -> Value {
    json!({"event_type":"step.start","index":index,"step":step})
}

fn delta(index: usize, value: Value) -> Value {
    json!({"event_type":"step.delta","index":index,"delta":value})
}

fn stop(index: usize) -> Value {
    json!({"event_type":"step.stop","index":index})
}
fn terminal(status: &str, steps: Value) -> Value {
    json!({"event_type":"interaction.completed","interaction":{"status":status,"steps":steps}})
}
fn thought() -> Value {
    json!({"type":"thought","signature":"opaque","summary":[{"type":"text","text":"summary"}],"extra":{"version":1}})
}
fn text(content: &str) -> Value {
    json!({"type":"model_output","content":[{"type":"text","text":content}]})
}
fn call(id: &str) -> Value {
    json!({"type":"function_call","id":id,"name":"tool","arguments":{"n":1,"s":"x"}})
}

fn names(out: &Actions) -> Vec<&str> {
    out.events
        .iter()
        .filter_map(|event| event.event.as_deref())
        .collect()
}

#[derive(Debug, Clone, Copy)]
enum Effect {
    None,
    Start,
    Ping,
    ThinkingBlock,
    Cancel,
    Success,
    Failed,
    RawUpstream,
}

#[test]
fn all_request_states_apply_their_transition_table() {
    use Effect::*;
    use Phase::{Buffering, Done, Live, Pre};

    // Each array orders outcomes as before start, live, buffering, and done.
    let cases = [
        (
            "cancel",
            [(Done, Cancel), (Done, Cancel), (Done, Cancel), (Done, None)],
        ),
        (
            "comment",
            [(Pre, None), (Live, None), (Buffering, None), (Done, None)],
        ),
        (
            "skipped",
            [(Pre, None), (Live, None), (Buffering, None), (Done, None)],
        ),
        (
            "status progress",
            [(Pre, None), (Live, None), (Buffering, None), (Done, None)],
        ),
        (
            "status final",
            [(Pre, None), (Live, None), (Buffering, None), (Done, None)],
        ),
        (
            "created",
            [(Pre, None), (Done, Failed), (Done, Failed), (Done, None)],
        ),
        (
            "start call",
            [
                (Buffering, Start),
                (Buffering, None),
                (Buffering, None),
                (Done, None),
            ],
        ),
        (
            "start thought",
            [(Live, Start), (Live, None), (Buffering, None), (Done, None)],
        ),
        (
            "tomb",
            [(Live, Start), (Live, None), (Buffering, None), (Done, None)],
        ),
        (
            "delta open",
            [
                (Done, Failed),
                (Live, None),
                (Buffering, None),
                (Done, None),
            ],
        ),
        (
            "stop open",
            [
                (Done, Failed),
                (Live, ThinkingBlock),
                (Buffering, None),
                (Done, None),
            ],
        ),
        (
            "delta ignored",
            [
                (Done, Failed),
                (Live, None),
                (Buffering, None),
                (Done, None),
            ],
        ),
        (
            "stop ignored",
            [
                (Done, Failed),
                (Live, None),
                (Buffering, None),
                (Done, None),
            ],
        ),
        (
            "terminal",
            [
                (Done, Success),
                (Done, Success),
                (Done, Success),
                (Done, None),
            ],
        ),
        (
            "terminal mismatch",
            [(Done, Failed), (Done, Failed), (Done, Failed), (Done, None)],
        ),
        (
            "upstream error",
            [
                (Done, RawUpstream),
                (Done, RawUpstream),
                (Done, RawUpstream),
                (Done, None),
            ],
        ),
        (
            "broken",
            [(Done, Failed), (Done, Failed), (Done, Failed), (Done, None)],
        ),
        (
            "end",
            [(Done, Failed), (Done, Failed), (Done, Failed), (Done, None)],
        ),
        (
            "malformed",
            [(Done, Failed), (Done, Failed), (Done, Failed), (Done, None)],
        ),
        (
            "unsupported",
            [(Done, Failed), (Done, Failed), (Done, Failed), (Done, None)],
        ),
        (
            "overflow",
            [(Done, Failed), (Done, Failed), (Done, Failed), (Done, None)],
        ),
        (
            "deadline",
            [(Done, Failed), (Done, Failed), (Done, Failed), (Done, None)],
        ),
        (
            "tick",
            [
                (Done, Failed),
                (Live, Ping),
                (Buffering, Ping),
                (Done, None),
            ],
        ),
    ];
    for (case, expected) in cases {
        for (index, before) in [Pre, Live, Buffering, Done].into_iter().enumerate() {
            let mut response = Response::new(options(true));
            if before == Live {
                assert!(feed(&mut response, start(0, thought())).failure.is_none());
                assert!(feed(&mut response, stop(0)).failure.is_none());
            } else if before == Buffering {
                assert!(
                    feed(&mut response, start(0, call("call0")))
                        .failure
                        .is_none()
                );
                assert!(feed(&mut response, stop(0)).failure.is_none());
            } else if before == Done {
                response.signal(Signal::Cancel);
            }
            assert_eq!(response.phase, before, "setup for {case}");
            let i = usize::from(matches!(before, Live | Buffering));
            let actual = match case {
                "cancel" => response.signal(Signal::Cancel),
                "comment" => response.frame(Frame::Comment),
                "skipped" => feed(&mut response, json!({"event_type":"synthetic.future"})),
                "status progress" | "status final" => feed(
                    &mut response,
                    json!({"event_type":"interaction.status_update","interaction_id":"id","status":if case == "status progress" {"in_progress"} else {"completed"}}),
                ),
                "created" => feed(
                    &mut response,
                    json!({"event_type":"interaction.created","interaction":{"id":"id"}}),
                ),
                "start call" => feed(&mut response, start(i, call("call1"))),
                "start thought" => feed(&mut response, start(i, thought())),
                "tomb" => feed(&mut response, start(i, json!({"type":"future"}))),
                "delta open" | "stop open" | "delta ignored" | "stop ignored" => {
                    if matches!(before, Live | Buffering) {
                        let step = if case.ends_with("ignored") {
                            json!({"type":"future"})
                        } else {
                            thought()
                        };
                        assert!(feed(&mut response, start(i, step)).failure.is_none());
                    }
                    if case == "delta open" {
                        feed(
                            &mut response,
                            delta(
                                i,
                                json!({"type":"thought_signature","signature":"synthetic"}),
                            ),
                        )
                    } else if case == "delta ignored" {
                        feed(&mut response, delta(i, json!({"type":"unknown"})))
                    } else {
                        feed(&mut response, stop(i))
                    }
                }
                "terminal" => {
                    let steps = match before {
                        Pre | Done => json!([text("a")]),
                        Live => json!([thought(), text("a")]),
                        Buffering => json!([]),
                    };
                    feed(&mut response, terminal("completed", steps))
                }
                "terminal mismatch" => {
                    feed(
                        &mut response,
                        json!({"event_type":"interaction.status_update","interaction_id":"id","status":"requires_action"}),
                    );
                    let steps = match before {
                        Pre => json!([text("a")]),
                        Live => json!([thought(), text("a")]),
                        Buffering | Done => json!([]),
                    };
                    feed(&mut response, terminal("completed", steps))
                }
                "upstream error" => feed(
                    &mut response,
                    json!({"event_type":"error","error":{"code":"gateway_timeout"}}),
                ),
                "broken" => response.frame(Frame::Broken),
                "end" => response.frame(Frame::End),
                "malformed" => response.frame(Frame::Sse(&SseEvent {
                    event: Option::None,
                    data: "wrong".into(),
                })),
                "unsupported" => feed(
                    &mut response,
                    json!({"event_type":"step.stop","index":9,"extra":true}),
                ),
                "overflow" => response.signal(Signal::Overflow),
                "deadline" => response.signal(Signal::Deadline),
                "tick" => response.signal(Signal::Tick),
                _ => unreachable!("unknown case {case}"),
            };
            let (after, effect) = expected[index];
            assert_eq!(response.phase, after, "{case} from {before:?}: {actual:?}");
            let effects = names(&actual);
            let detail = format!("{case} from {before:?}: {actual:?}");
            match effect {
                None => {
                    assert!(actual.failure.is_none() && !actual.cancelled, "{detail}");
                    assert!(effects.is_empty(), "{detail}");
                }
                ThinkingBlock => {
                    assert!(actual.failure.is_none(), "{detail}");
                    assert_eq!(
                        effects,
                        [
                            "content_block_start",
                            "content_block_delta",
                            "content_block_delta",
                            "content_block_stop"
                        ],
                        "{detail}"
                    );
                }
                Start => assert_eq!(effects, ["message_start"], "{detail}"),
                Ping => assert_eq!(effects, ["ping"], "{detail}"),
                Cancel => assert!(actual.cancelled && effects.is_empty(), "{detail}"),
                Success => assert!(
                    effects.ends_with(&["message_delta", "message_stop"])
                        && actual.failure.is_none(),
                    "{detail}"
                ),
                Failed => {
                    let expected = match case {
                        "created" => Failure::Wire(WireError::Order(
                            "interaction.created must precede all steps and occur at most once",
                        )),
                        "delta open" | "stop open" | "delta ignored" | "stop ignored" => {
                            Failure::Wire(WireError::Order(
                                "step.delta or step.stop requires the open index",
                            ))
                        }
                        "terminal mismatch" => {
                            Failure::Protocol("terminal status disagrees with status update")
                        }
                        "broken" | "end" => Failure::Broken,
                        "malformed" => Failure::Wire(WireError::Malformed("event JSON")),
                        "unsupported" => {
                            Failure::Wire(WireError::Unsupported("event key", "extra".into()))
                        }
                        "overflow" => Failure::Overflow,
                        "deadline" if before == Pre => Failure::Deadline,
                        "deadline" | "tick" => {
                            Failure::Protocol("unexpected event for response state")
                        }
                        _ => unreachable!("unexpected failure case {case}"),
                    };
                    assert_eq!(actual.failure, Some(expected), "{detail}");
                    assert_eq!(
                        actual.retryable,
                        before == Pre && matches!(case, "broken" | "end"),
                        "{detail}"
                    );
                    assert_eq!(
                        effects,
                        if matches!(before, Live | Buffering) {
                            vec!["error"]
                        } else {
                            vec![]
                        },
                        "{detail}"
                    );
                }
                RawUpstream => {
                    let Some(Failure::Upstream(error)) = &actual.failure else {
                        panic!("expected an upstream error: {detail}");
                    };
                    assert_eq!(
                        error.untrusted_code_and_message(),
                        (Some("gateway_timeout"), Option::None)
                    );
                    assert_eq!(actual.retryable, before == Pre, "{detail}");
                    assert_eq!(
                        actual.needs_upstream_error_event,
                        matches!(before, Live | Buffering),
                        "{detail}"
                    );
                    assert!(effects.is_empty(), "{detail}");
                }
            }
            if case == "created" && before == Pre {
                assert_eq!(response.interaction_id(), Some("id"));
            }
            if case == "status final" && before != Done {
                assert_eq!(response.seen_status, Some(Status::Completed));
            }
            if case == "status progress" {
                assert_eq!(response.seen_status, Option::None);
            }
        }
    }
}

fn states(spec: &str) -> Vec<Stored> {
    spec.chars()
        .map(|kind| match kind {
            'x' => Stored::Invalid(None),
            'i' => Stored::Ignored,
            'o' => Stored::Open {
                step: Step::Thought(thought()),
                arguments: None,
            },
            'c' => Stored::Open {
                step: Step::Call {
                    id: None,
                    name: None,
                    arguments: None,
                },
                arguments: None,
            },
            't' => Stored::Open {
                step: Step::Text("abc".into()),
                arguments: None,
            },
            'T' => Stored::Complete {
                raw_thought: None,
                block: Block::Text("abc".into()),
            },
            'H' => Stored::Complete {
                raw_thought: Some(thought()),
                block: Block::Thinking(Thinking {
                    text: "summary".into(),
                    signature: "synthetic".into(),
                }),
            },
            'C' => Stored::Complete {
                raw_thought: None,
                block: Block::ToolUse {
                    id: "call".into(),
                    name: "tool".into(),
                    input: Default::default(),
                },
            },
            _ => unreachable!("bad state shorthand {kind}"),
        })
        .collect()
}

fn project(
    spec: &str,
    status: Status,
    flags: Capabilities,
) -> Result<(StopReason, String, Option<PrefixCounts>), Failure> {
    let projection = project_terminal(states(spec), status, flags)?;
    let blocks = projection
        .blocks
        .iter()
        .map(|(_, block)| match block {
            Block::Text(_) => 'T',
            Block::Thinking(_) => 'H',
            Block::ToolUse { .. } => 'C',
        })
        .collect();
    Ok((projection.stop_reason, blocks, projection.counts))
}

#[test]
fn terminal_projection_rows_are_evaluated_in_precedence_order() {
    use Status::{Completed, Incomplete, RequiresAction};
    let flags = Capabilities::default();
    for status in [
        Status::InProgress,
        Status::Failed,
        Status::Cancelled,
        Status::BudgetExceeded,
        Status::RequiresContinuation,
    ] {
        assert_eq!(project("xotH", status, flags), Err(Failure::Status(status)));
    }
    let cases = [
        (
            "open takes precedence over invalid",
            "xoH",
            Completed,
            Failure::Protocol("terminal response has an open step"),
        ),
        (
            "invalid takes precedence over missing call",
            "xH",
            RequiresAction,
            Failure::Protocol("terminal response has an invalid function call"),
        ),
        (
            "missing call takes precedence over trailing thought",
            "H",
            RequiresAction,
            Failure::Protocol("requires_action without a function call"),
        ),
        (
            "trailing thought takes precedence over completed call",
            "CH",
            Completed,
            Failure::Protocol("Claude Code cannot preserve this trailing thinking"),
        ),
        (
            "empty completed includes only ignored",
            "i",
            Completed,
            Failure::Empty,
        ),
        (
            "dropped thinking takes precedence over tail safety",
            "HxH",
            Incomplete,
            Failure::Protocol("truncation would discard completed thinking"),
        ),
        (
            "tail safety takes precedence over emitting calls",
            "CHc",
            Incomplete,
            Failure::Protocol("Claude Code cannot preserve this trailing thinking"),
        ),
        (
            "empty incomplete after truncation",
            "oxT",
            Incomplete,
            Failure::EmptyIncomplete,
        ),
    ];
    for (name, state, status, expected) in cases {
        assert_eq!(project(state, status, flags), Err(expected), "{name}");
    }
    for (state, status, stop, blocks) in [
        ("HTC", Completed, StopReason::ToolUse, "HTC"),
        ("C", RequiresAction, StopReason::ToolUse, "C"),
        ("HT", Completed, StopReason::EndTurn, "HT"),
        ("Ht", Incomplete, StopReason::MaxTokens, "HT"),
        ("HToCT", Incomplete, StopReason::MaxTokens, "HT"),
    ] {
        assert_eq!(
            project(state, status, flags),
            Ok((stop, blocks.to_owned(), None)),
            "{state}: {status:?}"
        );
    }
    assert_eq!(
        project("CTxCTot", Incomplete, flags),
        Ok((
            StopReason::ToolUse,
            "CT".into(),
            Some(PrefixCounts {
                emitted_calls: 1,
                dropped_open_steps: 2,
                dropped_invalid_calls: 1,
                dropped_completed_calls: 1,
                dropped_completed_text: 1,
            })
        ))
    );
}

#[test]
fn all_capability_combinations_gate_thought_only_tail_and_tool_prefix_independently() {
    for tail_ok in [false, true] {
        for thought_only_ok in [false, true] {
            for tail_prefix_ok in [false, true] {
                let flags = Capabilities {
                    tail_ok,
                    thought_only_ok,
                    tail_prefix_ok,
                };
                for (steps, status, ok) in [
                    ("H", Status::Completed, tail_ok && thought_only_ok),
                    ("HHc", Status::Incomplete, tail_ok && thought_only_ok),
                    ("TH", Status::Completed, tail_ok),
                    ("THx", Status::Incomplete, tail_ok),
                    ("CH", Status::RequiresAction, tail_ok),
                    ("CHx", Status::Incomplete, tail_ok && tail_prefix_ok),
                ] {
                    assert_eq!(
                        project(steps, status, flags).is_ok(),
                        ok,
                        "{steps} {status:?} {flags:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn function_completion_requires_id_declared_name_and_object_arguments() {
    for (description, incoming, pieces, expected) in [
        (
            "missing id",
            json!({"type":"function_call","name":"tool","arguments":{}}),
            vec![],
            None,
        ),
        ("empty id", call(""), vec![], None),
        (
            "missing name",
            json!({"type":"function_call","id":"call","arguments":{}}),
            vec![],
            None,
        ),
        (
            "undeclared name",
            json!({"type":"function_call","id":"call","name":"another","arguments":{}}),
            vec![],
            None,
        ),
        (
            "non-object arguments",
            json!({"type":"function_call","id":"call","name":"tool","arguments":[]}),
            vec![],
            None,
        ),
        ("malformed fragments", call("call"), vec!["{"], None),
        (
            "duplicate argument keys across fragments",
            call("call"),
            vec![r#"{"n":1,"#, r#""n":2}"#],
            None,
        ),
        (
            "literal reserved argument key",
            call("call"),
            vec![r#"{"$serde_json::private::RawValue":"#, r#""{}"}"#],
            Some(json!({"$serde_json::private::RawValue":"{}"})),
        ),
        (
            "arguments overwritten by fragments",
            call("call"),
            vec!["{\"b\":", "true}"],
            Some(json!({"b":true})),
        ),
        (
            "preserved start arguments",
            call("call"),
            vec![],
            Some(json!({"n":1,"s":"x"})),
        ),
    ] {
        let mut response = Response::new(options(false));
        assert!(feed(&mut response, start(0, incoming)).committed);
        for piece in pieces {
            assert!(
                feed(
                    &mut response,
                    delta(0, json!({"type":"arguments_delta","arguments":piece}))
                )
                .failure
                .is_none()
            );
        }
        assert!(feed(&mut response, stop(0)).failure.is_none());
        let out = feed(&mut response, terminal("requires_action", json!([])));
        if let Some(input) = expected {
            assert_eq!(
                out.message.unwrap()["content"][0],
                json!({"type":"tool_use","id":"call","name":"tool","input":input}),
                "{description}"
            );
        } else {
            assert_eq!(
                out.failure,
                Some(Failure::Protocol(
                    "terminal response has an invalid function call"
                )),
                "{description}"
            );
        }
    }
    let mut response = Response::new(options(true));
    for i in 0..2 {
        feed(&mut response, start(i, call("duplicate")));
        let close = feed(&mut response, stop(i));
        assert_eq!(
            close.failure,
            (i == 1).then_some(Failure::Protocol("duplicate function call id"))
        );
    }
}

#[test]
fn incomplete_response_drops_a_call_with_no_id_without_rewriting_the_valid_call() {
    let mut response = Response::new(options(false));
    for (index, step) in [
        call("kept"),
        json!({"type":"function_call","name":"tool","arguments":{}}),
    ]
    .into_iter()
    .enumerate()
    {
        assert!(feed(&mut response, start(index, step)).failure.is_none());
        assert!(feed(&mut response, stop(index)).failure.is_none());
    }
    let out = feed(&mut response, terminal("incomplete", json!([])));
    let message = out.message.unwrap();
    assert_eq!(message["stop_reason"], "tool_use");
    assert_eq!(
        message["content"],
        json!([{"type":"tool_use","id":"kept","name":"tool","input":{"n":1,"s":"x"}}])
    );
    assert_eq!(
        out.diagnostics,
        [Diagnostic::IncompleteToolPrefix(PrefixCounts {
            emitted_calls: 1,
            dropped_invalid_calls: 1,
            ..PrefixCounts::default()
        })]
    );
}

#[test]
fn closed_invalid_calls_can_confirm_but_not_extend_a_snapshot() {
    let invalid = json!({"type":"function_call","id":"bad","name":"tool","arguments":[]});
    let conflicting = json!({"type":"function_call","id":"bad","name":"tool","arguments":{}});
    for streamed in [false, true] {
        for (snapshot, accumulate_invalid, mismatch) in [
            (json!([]), true, false),
            (json!([call("kept"), invalid]), true, false),
            (json!([call("kept"), conflicting]), true, true),
            (json!([call("kept"), invalid]), false, true),
        ] {
            let mut response = Response::new(options(streamed));
            let mut events = feed(&mut response, start(0, call("kept"))).events;
            assert_eq!(feed(&mut response, stop(0)).failure, None);
            if accumulate_invalid {
                assert_eq!(feed(&mut response, start(1, call("bad"))).failure, None);
                assert_eq!(
                    feed(
                        &mut response,
                        delta(1, json!({"type":"arguments_delta","arguments":"[]"}))
                    )
                    .failure,
                    None
                );
                assert_eq!(feed(&mut response, stop(1)).failure, None);
            }
            let out = feed(&mut response, terminal("incomplete", snapshot));
            if mismatch {
                assert_eq!(
                    out.failure,
                    Some(Failure::Protocol(
                        "terminal snapshot disagrees with accumulated steps or contains an invalid step"
                    ))
                );
                assert_eq!(out.diagnostics, [Diagnostic::TerminalSnapshotMismatch(1)]);
                continue;
            }
            assert_eq!(out.failure, None);
            assert_eq!(
                out.diagnostics,
                [Diagnostic::IncompleteToolPrefix(PrefixCounts {
                    emitted_calls: 1,
                    dropped_invalid_calls: 1,
                    ..PrefixCounts::default()
                })]
            );
            let expected =
                json!([{"type":"tool_use","id":"kept","name":"tool","input":{"n":1,"s":"x"}}]);
            if streamed {
                events.extend(out.events);
                assert_eq!(json!(sse_content(&events)), expected);
            } else {
                assert_eq!(out.message.unwrap()["content"], expected);
            }
        }
    }
}

#[test]
fn an_identical_snapshot_does_not_promote_a_call_to_an_undeclared_tool() {
    let prefix = text("keep this prefix");
    let invalid = json!({"type":"function_call","id":"bad","name":"undeclared","arguments":{}});
    let expected = json!([{"type":"text","text":"keep this prefix"}]);
    for streamed in [false, true] {
        let mut response = Response::new(options(streamed));
        let mut events = Vec::new();
        for frame in [start(0, prefix.clone()), stop(0)] {
            let out = feed(&mut response, frame);
            assert_eq!(out.failure, None);
            events.extend(out.events);
        }
        for frame in [start(1, invalid.clone()), stop(1)] {
            let out = feed(&mut response, frame);
            assert_eq!(out.failure, None);
            assert!(out.events.is_empty() && out.message.is_none());
        }
        let out = feed(
            &mut response,
            terminal("incomplete", json!([prefix, invalid])),
        );
        assert_eq!(out.failure, None);
        if streamed {
            assert_eq!(names(&out), ["message_delta", "message_stop"]);
            let stop = sse_payload(&out.events[0], "message_delta");
            assert_eq!(stop["delta"]["stop_reason"], "max_tokens");
            events.extend(out.events);
            assert_eq!(json!(sse_content(&events)), expected);
        } else {
            let message = out.message.unwrap();
            assert_eq!(message["stop_reason"], "max_tokens");
            assert_eq!(message["content"], expected);
        }
    }
}

#[test]
fn duplicate_call_ids_fail_on_close_regardless_of_call_validity_order() {
    let valid = call("same");
    let mut non_object = valid.clone();
    non_object["arguments"] = json!([]);
    let invalid = [
        (
            "undeclared name",
            json!({"type":"function_call","id":"same","name":"unknown","arguments":{}}),
            None,
        ),
        ("malformed fragments", valid.clone(), Some("{")),
        ("non-object arguments", non_object, None),
    ];
    let valid = (&valid, None);
    for streamed in [false, true] {
        for (case, step, fragments) in &invalid {
            let invalid = (step, *fragments);
            for pair in [[valid, invalid], [invalid, valid]] {
                let mut response = Response::new(options(streamed));
                for (index, (step, fragments)) in pair.into_iter().enumerate() {
                    assert_eq!(
                        feed(&mut response, start(index, step.clone())).failure,
                        None
                    );
                    if let Some(fragments) = fragments {
                        let out = feed(
                            &mut response,
                            delta(
                                index,
                                json!({"type":"arguments_delta","arguments":fragments}),
                            ),
                        );
                        assert_eq!(out.failure, None);
                    }
                    let out = feed(&mut response, stop(index));
                    assert_eq!(
                        out.failure,
                        (index == 1).then_some(Failure::Protocol("duplicate function call id")),
                        "{case}, streamed={streamed}, close index={index}"
                    );
                    assert_eq!(
                        names(&out),
                        if streamed && index == 1 {
                            vec!["error"]
                        } else {
                            Vec::new()
                        }
                    );
                }
            }
        }
    }
}

#[test]
fn duplicate_terminal_only_call_ids_fail_before_commit_in_both_modes() {
    for streamed in [false, true] {
        let mut response = Response::new(options(streamed));
        let out = feed(
            &mut response,
            terminal("requires_action", json!([call("same"), call("same")])),
        );
        assert_eq!(
            out.failure,
            Some(Failure::Protocol("duplicate function call id"))
        );
        assert!(!out.committed);
        assert!(out.events.is_empty());
        assert_eq!(out.diagnostics, [Diagnostic::TerminalSnapshotMismatch(1)]);
    }
}

#[test]
fn streamed_prefix_check_rejects_missing_reordered_and_displaced_blocks() {
    let projected = [
        (2, Block::Text("a".into())),
        (4, Block::Text("b".into())),
        (6, Block::Text("c".into())),
    ];
    let wrong_closed = Failure::Protocol("projected content does not preserve the streamed prefix");
    let wrong_open = Failure::Protocol("projected content does not preserve the open text prefix");
    assert_eq!(
        streamed_prefix_len(&projected[..1], &[2, 4], None),
        Err(wrong_closed)
    );
    assert_eq!(
        streamed_prefix_len(&projected, &[4, 2], None),
        Err(Failure::Protocol(
            "projected content does not preserve the streamed prefix"
        ))
    );
    assert_eq!(
        streamed_prefix_len(&projected, &[2], Some(6)),
        Err(wrong_open)
    );
    assert_eq!(streamed_prefix_len(&projected, &[2, 4], Some(6)), Ok(3));

    let mut response = Response::new(options(true));
    assert_eq!(feed(&mut response, start(0, text("written"))).failure, None);
    assert_eq!(feed(&mut response, stop(0)).failure, None);
    response.emitted[0] = 1;
    let out = feed(&mut response, terminal("completed", json!([])));
    assert_eq!(
        out.failure,
        Some(Failure::Protocol(
            "projected content does not preserve the streamed prefix"
        ))
    );
    assert_eq!(names(&out), ["error"]);
}

#[test]
fn an_open_complete_looking_call_is_not_in_the_incomplete_prefix() {
    for streamed in [false, true] {
        let mut response = Response::new(options(streamed));
        let mut events = feed(&mut response, start(0, text("prefix"))).events;
        let closed = feed(&mut response, stop(0));
        assert_eq!(closed.failure, None);
        if streamed {
            assert_eq!(names(&closed), ["content_block_stop"]);
            assert_eq!(
                sse_payload(&closed.events[0], "content_block_stop")["index"],
                0
            );
        } else {
            assert!(closed.events.is_empty());
        }
        events.extend(closed.events);
        let call_start = feed(&mut response, start(1, call("open")));
        assert_eq!(call_start.failure, None);
        assert!(call_start.events.is_empty());
        let out = feed(&mut response, terminal("incomplete", json!([])));
        assert_eq!(out.failure, None);
        let expected = json!([{"type":"text","text":"prefix"}]);
        if streamed {
            assert_eq!(names(&out), ["message_delta", "message_stop"]);
            assert_eq!(
                sse_payload(&out.events[0], "message_delta")["delta"]["stop_reason"],
                "max_tokens"
            );
            events.extend(out.events);
            assert_eq!(json!(sse_content(&events)), expected);
        } else {
            let message = out.message.unwrap();
            assert_eq!(message["stop_reason"], "max_tokens");
            assert_eq!(message["content"], expected);
        }
    }
}

#[test]
fn buffered_non_call_steps_preserve_wire_indices_and_project_at_terminal() {
    let skipped = json!({"type":"future"});
    let steps = [call("kept"), text("buffered"), skipped, text("after")];
    for streamed in [false, true] {
        let mut response = Response::new(options(streamed));
        let mut events = Vec::new();
        for (index, step) in steps.iter().enumerate() {
            let out = feed(&mut response, start(index, step.clone()));
            assert_eq!(out.failure, None);
            assert!(out.message.is_none());
            assert_eq!(
                names(&out),
                if streamed && index == 0 {
                    vec!["message_start"]
                } else {
                    Vec::new()
                }
            );
            events.extend(out.events);
            let out = feed(&mut response, stop(index));
            assert_eq!(out.failure, None);
            assert!(out.events.is_empty() && out.message.is_none());
        }
        let out = feed(&mut response, terminal("requires_action", json!(steps)));
        assert_eq!(out.failure, None);
        let expected = json!([
            {"type":"tool_use","id":"kept","name":"tool","input":{"n":1,"s":"x"}},
            {"type":"text","text":"buffered"}, {"type":"text","text":"after"}
        ]);
        if streamed {
            events.extend(out.events);
            assert_eq!(json!(sse_content(&events)), expected);
        } else {
            assert_eq!(out.message.unwrap()["content"], expected);
        }
    }
}

#[test]
fn reconciles_terminal_only_equal_conflicting_and_appended_thought_in_both_modes() {
    for streamed in [false, true] {
        for (case, accumulated, snapshot, ok) in [
            ("terminal only", vec![], vec![thought(), text("abc")], true),
            (
                "identical",
                vec![text("abc")],
                vec![
                    json!({"type":"model_output","content":[{"type":"text","text":"a"},{"type":"text","text":"bc"}]}),
                ],
                true,
            ),
            ("conflicting", vec![text("abc")], vec![text("other")], false),
            (
                "shorter",
                vec![text("abc"), text("def")],
                vec![text("abc")],
                false,
            ),
            (
                "added thought",
                vec![text("abc")],
                vec![text("abc"), thought()],
                true,
            ),
            (
                "added invalid thought",
                vec![text("abc")],
                vec![text("abc"), json!({"type":"thought"})],
                false,
            ),
        ] {
            let mut config = options(streamed);
            config.capabilities.tail_ok = true;
            let mut response = Response::new(config);
            let mut early = Vec::new();
            for (i, step) in accumulated.into_iter().enumerate() {
                early.extend(feed(&mut response, start(i, step)).events);
                early.extend(feed(&mut response, stop(i)).events);
            }
            let result = feed(&mut response, terminal("completed", json!(snapshot)));
            assert_eq!(
                result.failure.is_none(),
                ok,
                "{case}, streamed={streamed}: {result:?}"
            );
            if ok {
                if streamed {
                    assert!(names(&result).ends_with(&["message_delta", "message_stop"]));
                    early.extend(result.events);
                    let content = sse_content(&early);
                    assert_eq!(content.len(), snapshot.len(), "{case}");
                    if case == "added thought" {
                        assert_eq!(content[1]["type"], "thinking");
                    }
                } else {
                    let content = result.message.unwrap()["content"]
                        .as_array()
                        .unwrap()
                        .to_owned();
                    assert_eq!(content.len(), snapshot.len(), "{case}");
                    if case == "added thought" {
                        assert_eq!(content[1]["type"], "thinking");
                    }
                }
            } else {
                let index = usize::from(case != "conflicting");
                assert!(
                    result
                        .diagnostics
                        .contains(&Diagnostic::TerminalSnapshotMismatch(index)),
                    "{case}: {result:?}"
                );
            }
        }
    }
}

#[test]
fn truncated_open_text_and_preceding_thought_round_trip_in_both_modes() {
    for include_thought in [false, true] {
        let mut content = Vec::new();
        for streamed in [true, false] {
            let mut response = Response::new(options(streamed));
            let mut events = Vec::new();
            let mut early_thinking = None;
            if include_thought {
                let start = feed(&mut response, start(0, thought()));
                assert_eq!(start.failure, None);
                assert_eq!(
                    names(&start),
                    if streamed {
                        vec!["message_start"]
                    } else {
                        Vec::new()
                    }
                );
                events.extend(start.events);
                let stop = feed(&mut response, stop(0));
                assert_eq!(stop.failure, None);
                if streamed {
                    assert_eq!(
                        names(&stop),
                        [
                            "content_block_start",
                            "content_block_delta",
                            "content_block_delta",
                            "content_block_stop"
                        ]
                    );
                    assert_eq!(
                        sse_payload(&stop.events[0], "content_block_start")["content_block"]["type"],
                        "thinking"
                    );
                    let summary = sse_payload(&stop.events[1], "content_block_delta");
                    assert_eq!(
                        summary["delta"],
                        json!({"type":"thinking_delta","thinking":"summary"})
                    );
                    let signature = sse_payload(&stop.events[2], "content_block_delta");
                    assert_eq!(signature["delta"]["type"], "signature_delta");
                    let signature = signature["delta"]["signature"].as_str().unwrap();
                    assert_eq!(
                        decode_envelope(signature, options(true).envelope_cap)
                            .unwrap()
                            .unwrap()
                            .step,
                        thought()
                    );
                    assert_eq!(
                        sse_payload(&stop.events[3], "content_block_stop")["index"],
                        0
                    );
                    early_thinking =
                        Some(json!({"type":"thinking","thinking":"summary","signature":signature}));
                } else {
                    assert!(stop.events.is_empty());
                }
                events.extend(stop.events);
            }
            let index = usize::from(include_thought);
            events.extend(feed(&mut response, start(index, text(""))).events);
            events.extend(
                feed(
                    &mut response,
                    delta(index, json!({"type":"text","text":"abc"})),
                )
                .events,
            );
            let last_delta = events.last();
            if streamed {
                let delta = last_delta.unwrap();
                assert_eq!(delta.event.as_deref(), Some("content_block_delta"));
                let payload: Value = serde_json::from_str(&delta.data).unwrap();
                assert_eq!(payload["index"], index);
                assert_eq!(payload["delta"], json!({"type":"text_delta","text":"abc"}));
            }
            let out = feed(&mut response, terminal("incomplete", json!([])));
            assert!(out.failure.is_none(), "{out:?}");
            if streamed {
                assert_eq!(
                    names(&out),
                    ["content_block_stop", "message_delta", "message_stop"]
                );
                events.extend(out.events);
                content = sse_content(&events);
                assert_eq!(content.len(), index + 1);
                if let Some(early) = early_thinking {
                    assert_eq!(content[0], early);
                }
                assert_eq!(
                    content.last().unwrap(),
                    &json!({"type":"text","text":"abc"})
                );
            } else {
                let message = out.message.unwrap();
                assert_eq!(message["stop_reason"], "max_tokens");
                assert_eq!(message["content"], json!(content));
            }
        }
    }
}

#[test]
fn recovery_interaction_and_live_accumulation_project_identically() {
    for streamed in [false, true] {
        let mut live = Response::new(options(streamed));
        let mut accumulated = Vec::new();
        accumulated.extend(
            feed(
                &mut live,
                start(
                    0,
                    json!({"type":"thought","signature":"","extra":{"version":1}}),
                ),
            )
            .events,
        );
        accumulated.extend(
            feed(
                &mut live,
                delta(
                    0,
                    json!({"type":"thought_summary","content":{"type":"text","text":"summary"}}),
                ),
            )
            .events,
        );
        accumulated.extend(
            feed(
                &mut live,
                delta(0, json!({"type":"thought_signature","signature":"opaque"})),
            )
            .events,
        );
        accumulated.extend(feed(&mut live, stop(0)).events);
        accumulated.extend(feed(&mut live, start(1, call("call"))).events);
        accumulated.extend(feed(&mut live, stop(1)).events);
        let live_result = feed(&mut live, terminal("requires_action", json!([])));
        let mut fallback = Response::new(options(streamed));
        let interaction =
            json!({"status":"requires_action","steps":[thought(),call("call")]}).to_string();
        let recovery = fallback.frame(Frame::Interaction(interaction.as_bytes()));
        assert!(
            live_result.failure.is_none() && recovery.failure.is_none(),
            "{live_result:?} {recovery:?}"
        );
        if streamed {
            accumulated.extend(live_result.events);
            assert_eq!(accumulated, recovery.events);
        } else {
            assert_eq!(live_result.message, recovery.message);
        }
    }
}

#[test]
fn thought_envelopes_keep_literal_keys_from_sse_and_recovery() {
    let key = "$serde_json::private::RawValue";
    let first = json!({
        "type": "thought", "signature": "opaque",
        "$serde_json::private::RawValue": "{}",
        "nested": {"$serde_json::private::RawValue": "[]"}
    });
    let mut later = first.clone();
    later["!first"] = json!(true);
    assert_eq!(first.as_object().unwrap().keys().next().unwrap(), key);
    assert_eq!(later.as_object().unwrap().keys().next().unwrap(), "!first");
    let steps = [first, later, text("done")];

    let config = options(true);
    let cap = config.envelope_cap;
    let mut live = Response::new(config);
    let mut events = Vec::new();
    for (index, step) in steps.iter().enumerate() {
        for frame in [start(index, step.clone()), stop(index)] {
            let out = feed(&mut live, frame);
            assert!(out.failure.is_none(), "step {index}: {out:?}");
            events.extend(out.events);
        }
    }
    let out = feed(&mut live, terminal("completed", json!([])));
    assert!(out.failure.is_none(), "{out:?}");
    assert!(names(&out).ends_with(&["message_delta", "message_stop"]));
    events.extend(out.events);
    let streamed = sse_content(&events);

    let body = json!({"status":"completed","steps":steps}).to_string();
    let recovery = Response::new(options(false)).frame(Frame::Interaction(body.as_bytes()));
    assert!(recovery.failure.is_none(), "{recovery:?}");
    let message = recovery.message.unwrap();
    let buffered = message["content"].as_array().unwrap();

    for (path, blocks) in [("SSE", &streamed), ("recovery", buffered)] {
        assert_eq!(blocks.len(), steps.len(), "{path}");
        for (block, step) in blocks[..2].iter().zip(&steps[..2]) {
            assert_eq!(block["type"], "thinking", "{path}");
            let signature = block["signature"].as_str().unwrap();
            let decoded = decode_envelope(signature, cap).unwrap().unwrap();
            assert_eq!(&decoded.step, step, "{path}");
        }
    }
}

#[test]
fn terminal_compares_accumulated_thought_and_parsed_call_arguments() {
    let call_snapshot =
        json!({"type":"function_call","id":"call","name":"tool","arguments":{"b":true}});
    for streamed in [false, true] {
        for mismatch in [None, Some(0), Some(1)] {
            let mut response = Response::new(options(streamed));
            let mut events = Vec::new();
            for frame in [
                start(0, thought()),
                stop(0),
                start(1, call("call")),
                delta(1, json!({"type":"arguments_delta","arguments":"{\"b\":"})),
                delta(1, json!({"type":"arguments_delta","arguments":"true}"})),
                stop(1),
            ] {
                let out = feed(&mut response, frame);
                assert_eq!(out.failure, None);
                events.extend(out.events);
            }
            let mut steps = [thought(), call_snapshot.clone()];
            match mismatch {
                Some(0) => steps[0]["extra"]["version"] = json!(2),
                Some(1) => steps[1]["arguments"]["b"] = json!(false),
                None => {}
                Some(index) => unreachable!("unsupported fixture step {index}"),
            }
            let out = feed(&mut response, terminal("requires_action", json!(steps)));
            if let Some(index) = mismatch {
                assert_eq!(
                    out.failure,
                    Some(Failure::Protocol(
                        "terminal snapshot disagrees with accumulated steps or contains an invalid step"
                    ))
                );
                assert_eq!(
                    out.diagnostics,
                    [Diagnostic::TerminalSnapshotMismatch(index)]
                );
                continue;
            }
            assert_eq!(out.failure, None);
            let content = if streamed {
                events.extend(out.events);
                json!(sse_content(&events))
            } else {
                out.message.unwrap()["content"].clone()
            };
            assert_eq!(content.as_array().unwrap().len(), 2);
            let signature = content[0]["signature"].as_str().unwrap();
            assert_eq!(
                decode_envelope(signature, options(streamed).envelope_cap)
                    .unwrap()
                    .unwrap()
                    .step,
                thought()
            );
            assert_eq!(
                content[1],
                json!({"type":"tool_use","id":"call","name":"tool","input":{"b":true}})
            );
        }
    }
}

#[test]
fn a_matching_snapshot_cannot_close_an_open_text_step() {
    for streamed in [false, true] {
        let mut response = Response::new(options(streamed));
        feed(&mut response, start(0, text("abc")));
        let out = feed(&mut response, terminal("completed", json!([text("abc")])));
        assert_eq!(
            out.failure,
            Some(Failure::Protocol("terminal response has an open step"))
        );
        assert!(out.diagnostics.is_empty());
    }
}

#[test]
fn terminal_tombstones_keep_wire_positions_without_hiding_known_conflicts() {
    for streamed in [false, true] {
        let unknown = json!({"type":"future"});
        let mut response = Response::new(options(streamed));
        let mut events = feed(&mut response, start(0, unknown.clone())).events;
        events.extend(feed(&mut response, stop(0)).events);
        events.extend(feed(&mut response, start(1, text("abc"))).events);
        events.extend(feed(&mut response, stop(1)).events);
        let out = feed(
            &mut response,
            terminal("completed", json!([unknown, text("abc")])),
        );
        assert!(out.failure.is_none(), "{out:?}");
        if streamed {
            events.extend(out.events);
            assert_eq!(sse_content(&events), [json!({"type":"text","text":"abc"})]);
        } else {
            assert_eq!(
                out.message.unwrap()["content"],
                json!([{"type":"text","text":"abc"}])
            );
        }

        let mut response = Response::new(options(streamed));
        feed(&mut response, start(0, text("abc")));
        feed(&mut response, stop(0));
        let out = feed(&mut response, terminal("completed", json!([unknown])));
        assert_eq!(
            out.failure,
            Some(Failure::Protocol(
                "terminal snapshot disagrees with accumulated steps or contains an invalid step"
            ))
        );
        assert!(
            out.diagnostics
                .contains(&Diagnostic::TerminalSnapshotMismatch(0))
        );
    }
}

#[test]
fn trailing_unknown_snapshot_step_obeys_policy_without_committing_a_failure() {
    for (policy, step, success) in [
        (UnknownPolicy::Fail, json!({"type":"future"}), false),
        (UnknownPolicy::Skip, json!({"type":"future"}), true),
        (
            UnknownPolicy::Skip,
            json!({"type":"future","data":[{"signature":null}]}),
            false,
        ),
    ] {
        for streamed in [false, true] {
            let mut config = options(streamed);
            config.unknown_policy = policy;
            let mut response = Response::new(config);
            let out = feed(
                &mut response,
                terminal("completed", json!([text("abc"), step])),
            );
            if success {
                assert!(out.failure.is_none(), "{out:?}");
                assert_eq!(out.committed, streamed);
                assert_eq!(out.diagnostics.len(), 1);
                let expected = json!([{"type":"text","text":"abc"}]);
                if streamed {
                    assert_eq!(json!(sse_content(&out.events)), expected);
                } else {
                    assert_eq!(out.message.unwrap()["content"], expected);
                }
            } else {
                assert_eq!(
                    out.failure,
                    Some(Failure::Protocol(
                        "terminal snapshot disagrees with accumulated steps or contains an invalid step"
                    ))
                );
                assert!(!out.committed);
                assert!(out.events.is_empty());
                assert_eq!(out.diagnostics, [Diagnostic::TerminalSnapshotMismatch(1)]);
            }
        }
    }
}

#[test]
fn buffer_limit_is_inclusive_and_blocks_excess_output_before_delta() {
    let mut config = options(true);
    config.buffer_limit = STEP_SLOT_BYTES + 3;
    let mut response = Response::new(config);
    let start = feed(&mut response, start(0, text("")));
    assert!(start.committed);
    assert_eq!(names(&start), ["message_start"]);
    assert_eq!(
        names(&feed(
            &mut response,
            delta(0, json!({"type":"text","text":"abc"}))
        )),
        ["content_block_start", "content_block_delta"]
    );
    let out = feed(&mut response, delta(0, json!({"type":"text","text":"d"})));
    assert_eq!(out.failure, Some(Failure::Overflow));
    assert_eq!(names(&out), ["error"]);
}

#[test]
fn recovery_body_limit_is_inclusive_and_checked_before_parsing() {
    let body = format!(
        "{}{}",
        r#"{"status":"completed","steps":[{"type":"model_output","content":[{"type":"text","text":"ok"}]}]}"#,
        " ".repeat(STEP_SLOT_BYTES)
    );
    let body = body.as_bytes();
    for streamed in [false, true] {
        let mut config = options(streamed);
        config.buffer_limit = body.len();
        let mut response = Response::new(config);
        let out = response.frame(Frame::Interaction(body));
        assert!(out.failure.is_none(), "{out:?}");
        assert_eq!(out.committed, streamed);

        let mut config = options(streamed);
        config.buffer_limit = body.len() - 1;
        let mut response = Response::new(config);
        let out = response.frame(Frame::Interaction(body));
        assert_eq!(out.failure, Some(Failure::Overflow));
        assert!(!out.committed);
        assert!(out.events.is_empty());
        assert!(out.message.is_none());

        let mut config = options(streamed);
        config.buffer_limit = 1;
        let mut response = Response::new(config);
        let out = response.frame(Frame::Interaction(b"invalid JSON"));
        assert_eq!(out.failure, Some(Failure::Overflow));
    }
}

#[test]
fn default_recovery_buffer_limit_is_inclusive() {
    let mut body = br#"{"status":"completed","steps":[{"type":"model_output","content":[{"type":"text","text":"ok"}]}]}"#.to_vec();
    body.resize(MAX_BUFFERED_RESPONSE_BYTES, b' ');
    let exact = Response::new(options(false)).frame(Frame::Interaction(&body));
    assert_eq!(exact.failure, None);
    assert_eq!(
        exact.message.unwrap()["content"],
        json!([{"type":"text","text":"ok"}])
    );

    body.push(b' ');
    let out = Response::new(options(false)).frame(Frame::Interaction(&body));
    assert_eq!(out.failure, Some(Failure::Overflow));
    assert!(!out.committed && out.message.is_none() && out.events.is_empty());
}

#[test]
fn empty_text_never_creates_a_block_or_makes_thinking_non_trailing() {
    for streamed in [false, true] {
        for (has_thought, closes) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut response = Response::new(options(streamed));
            let index = usize::from(has_thought);
            if has_thought {
                assert_eq!(feed(&mut response, start(0, thought())).failure, None);
                assert_eq!(feed(&mut response, stop(0)).failure, None);
            }
            let begin = feed(&mut response, start(index, text("")));
            assert!(begin.committed);
            assert_eq!(
                names(&begin),
                if streamed && !has_thought {
                    vec!["message_start"]
                } else {
                    Vec::new()
                }
            );
            let empty_delta = feed(
                &mut response,
                delta(index, json!({"type":"text","text":""})),
            );
            assert_eq!(empty_delta.failure, None);
            assert!(empty_delta.events.is_empty());
            if closes {
                let end = feed(&mut response, stop(index));
                assert_eq!(end.failure, None);
                assert!(end.events.is_empty());
            }
            let status = if closes { "completed" } else { "incomplete" };
            let out = feed(&mut response, terminal(status, json!([])));
            let expected = if has_thought {
                Failure::Protocol("Claude Code cannot preserve this trailing thinking")
            } else if closes {
                Failure::Empty
            } else {
                Failure::EmptyIncomplete
            };
            assert_eq!(out.failure, Some(expected));
            assert_eq!(
                names(&out),
                if streamed { vec!["error"] } else { Vec::new() }
            );
            assert!(out.message.is_none());
        }
    }
}

#[test]
fn live_and_snapshot_steps_with_no_payload_still_consume_the_slot_budget() {
    const SLOTS: usize = 8;
    let limit = SLOTS * STEP_SLOT_BYTES;
    for streamed in [false, true] {
        for step in [text(""), json!({"type":"future"})] {
            let mut config = options(streamed);
            config.buffer_limit = limit;
            let mut live = Response::new(config);
            for index in 0..SLOTS {
                assert_eq!(feed(&mut live, start(index, step.clone())).failure, None);
                assert_eq!(feed(&mut live, stop(index)).failure, None);
            }
            assert_eq!(
                feed(&mut live, start(SLOTS, step.clone())).failure,
                Some(Failure::Overflow)
            );

            let mut config = options(streamed);
            config.buffer_limit = limit;
            let mut fallback = Response::new(config);
            let steps = vec![step; SLOTS + 1];
            let body = json!({"status":"completed","steps":steps}).to_string();
            assert!(body.len() <= limit);
            let out = fallback.frame(Frame::Interaction(body.as_bytes()));
            assert_eq!(out.failure, Some(Failure::Overflow));
            assert!(!out.committed);
            assert!(out.events.is_empty());
            assert!(out.diagnostics.is_empty());
        }
    }
}

#[test]
fn diagnostic_cap_emits_one_suppression_count_at_attempt_end() {
    let mut response = Response::new(options(false));
    for (occurrence, index) in (0..36).chain([0, 33]).enumerate() {
        let key = format!("unknown_{index}");
        let out = feed(
            &mut response,
            json!({"event_type":"interaction.status_update","interaction_id":"synthetic","status":"in_progress","usage":{(key.clone()):1}}),
        );
        assert_eq!(out.failure, None);
        assert_eq!(
            out.diagnostics,
            if occurrence < 32 {
                vec![Diagnostic::Wire(WireDiagnostic::UnknownMetadataKey(key))]
            } else {
                Vec::new()
            }
        );
    }
    let out = response.signal(Signal::Cancel);
    assert_eq!(
        out.diagnostics,
        [Diagnostic::Wire(WireDiagnostic::Suppressed(5))]
    );
    assert!(response.signal(Signal::Cancel).diagnostics.is_empty());
}

#[test]
fn retryable_upstream_codes_never_retry_after_commit() {
    for streamed in [false, true] {
        for (code, can_retry) in [
            ("service_unavailable", true),
            ("api_error", true),
            ("deadline_exceeded", true),
            ("gateway_timeout", true),
            ("rate_limit_error", false),
            ("resource_exhausted", false),
            ("other", false),
        ] {
            for committed in [false, true] {
                let mut response = Response::new(options(streamed));
                if committed {
                    assert!(feed(&mut response, start(0, text(""))).committed);
                }
                let out = feed(
                    &mut response,
                    json!({"event_type":"error","error":{"code":code}}),
                );
                let Some(Failure::Upstream(error)) = out.failure else {
                    panic!("expected an upstream error");
                };
                assert_eq!(error.untrusted_code_and_message(), (Some(code), None));
                assert_eq!(
                    out.retryable,
                    can_retry && !committed,
                    "{code}, {streamed}, {committed}"
                );
                assert_eq!(out.needs_upstream_error_event, streamed && committed);
            }
        }
    }
}

#[test]
fn no_reducer_failure_can_retry_after_commit_in_either_output_mode() {
    for streamed in [false, true] {
        for (case, expected) in [
            ("broken", Failure::Broken),
            ("eof", Failure::Broken),
            ("overflow", Failure::Overflow),
            (
                "deadline",
                Failure::Protocol("unexpected event for response state"),
            ),
            (
                "malformed",
                Failure::Wire(WireError::Malformed("event JSON")),
            ),
            ("failed", Failure::Status(Status::Failed)),
            ("empty", Failure::Empty),
            ("empty incomplete", Failure::EmptyIncomplete),
        ] {
            let mut response = Response::new(options(streamed));
            assert!(feed(&mut response, start(0, text(""))).committed);
            let out = match case {
                "broken" => response.frame(Frame::Broken),
                "eof" => response.frame(Frame::End),
                "overflow" => response.signal(Signal::Overflow),
                "deadline" => response.signal(Signal::Deadline),
                "malformed" => response.frame(Frame::Sse(&SseEvent {
                    event: None,
                    data: "not JSON".into(),
                })),
                "failed" => feed(&mut response, terminal("failed", json!([]))),
                "empty" => {
                    assert_eq!(feed(&mut response, stop(0)).failure, None);
                    feed(&mut response, terminal("completed", json!([])))
                }
                "empty incomplete" => feed(&mut response, terminal("incomplete", json!([]))),
                _ => unreachable!("unknown test case {case}"),
            };
            assert_eq!(out.failure, Some(expected), "{case}: streamed={streamed}");
            assert!(
                out.committed && !out.retryable,
                "{case}: streamed={streamed}"
            );
        }
    }
}

#[test]
fn response_formatting_omits_payloads_but_client_errors_can_name_discriminators() {
    const PRIVATE: &str = "synthetic-private-response";
    let mut config = options(true);
    config.unknown_policy = UnknownPolicy::Fail;
    let mut response = Response::new(config);
    let out = feed(&mut response, start(0, text(PRIVATE)));
    assert!(out.events.iter().any(|event| event.data.contains(PRIVATE)));
    assert!(!format!("{out:?}").contains(PRIVATE));
    let out = feed(&mut response, json!({"event_type":PRIVATE}));
    assert_eq!(
        out.failure,
        Some(Failure::Wire(WireError::Unsupported(
            "event type",
            PRIVATE.into()
        )))
    );
    assert_eq!(
        sse_payload(&out.events[0], "error")["error"]["message"],
        format!("unsupported Gemini event type: {PRIVATE}")
    );
    let failure = out.failure.unwrap();
    assert!(!format!("{failure:?} {failure}").contains(PRIVATE));

    let out = feed(
        &mut Response::new(options(false)),
        json!({"event_type":"error","error":{"code":PRIVATE,"message":PRIVATE}}),
    );
    let failure = out.failure.unwrap();
    let Failure::Upstream(upstream) = &failure else {
        panic!("expected an upstream error");
    };
    assert_eq!(
        upstream.untrusted_code_and_message(),
        (Some(PRIVATE), Some(PRIVATE))
    );
    assert!(!format!("{failure:?} {failure}").contains(PRIVATE));
}

#[test]
fn buffered_ticks_are_inert_after_commit_and_invalid_before_commit() {
    let start_tick = Response::new(options(false)).signal(Signal::Tick);
    assert_eq!(
        start_tick.failure,
        Some(Failure::Protocol("unexpected event for response state"))
    );
    assert!(start_tick.events.is_empty());
    for step in [text("live"), call("buffered")] {
        let mut response = Response::new(options(false));
        assert!(feed(&mut response, start(0, step)).committed);
        let tick = response.signal(Signal::Tick);
        assert!(tick.committed);
        assert_eq!(tick.failure, None);
        assert!(tick.events.is_empty());
        assert!(tick.message.is_none());
        assert!(!response.is_done());
    }
}

fn sse_content(events: &[SseEvent]) -> Vec<Value> {
    let mut events = events.iter().peekable();
    sse_payload(events.next().unwrap(), "message_start");
    let mut blocks = Vec::new();
    while events.peek().unwrap().event.as_deref() == Some("content_block_start") {
        let index = blocks.len();
        let mut start = sse_payload(events.next().unwrap(), "content_block_start");
        assert_eq!(start["index"], index);
        let mut block = start["content_block"].take();
        let mut next_delta = |kind: &str, key: &str| {
            let mut payload = sse_payload(events.next().unwrap(), "content_block_delta");
            assert_eq!(payload["index"], index);
            assert_eq!(payload["delta"]["type"], kind);
            payload["delta"][key].take()
        };
        match block["type"].as_str().unwrap() {
            "text" => {
                let mut text = String::new();
                while events.peek().unwrap().event.as_deref() == Some("content_block_delta") {
                    let mut payload = sse_payload(events.next().unwrap(), "content_block_delta");
                    assert_eq!(payload["index"], index);
                    assert_eq!(payload["delta"]["type"], "text_delta");
                    let part = payload["delta"]["text"].take();
                    let part = part.as_str().unwrap();
                    assert!(!part.is_empty());
                    text.push_str(part);
                }
                assert!(!text.is_empty());
                block["text"] = json!(text);
            }
            "thinking" => {
                block["thinking"] = next_delta("thinking_delta", "thinking");
                block["signature"] = next_delta("signature_delta", "signature");
            }
            "tool_use" => {
                let input = next_delta("input_json_delta", "partial_json");
                block["input"] = parse_literal_json(input.as_str().unwrap().as_bytes()).unwrap();
            }
            unknown => panic!("unexpected block {unknown}"),
        }
        let stop = sse_payload(events.next().unwrap(), "content_block_stop");
        assert_eq!(stop["index"], index);
        blocks.push(block);
    }
    sse_payload(events.next().unwrap(), "message_delta");
    sse_payload(events.next().unwrap(), "message_stop");
    assert!(events.next().is_none());
    blocks
}

fn sse_payload(event: &SseEvent, kind: &str) -> Value {
    assert_eq!(event.event.as_deref(), Some(kind));
    let payload: Value = serde_json::from_str(&event.data).unwrap();
    assert_eq!(payload["type"], kind);
    payload
}

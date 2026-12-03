use serde_json::json;

use super::*;

fn classifier(policy: UnknownPolicy) -> Classifier {
    Classifier::new(policy, usize::MAX)
}

fn classify(input: &mut Classifier, value: Value) -> Classified {
    classify_frame(
        input,
        Frame::Sse(&SseEvent {
            event: None,
            data: value.to_string(),
        }),
    )
}

fn start(step: Value) -> Value {
    json!({"event_type":"step.start","index":0,"step":step})
}
fn delta(value: Value) -> Value {
    json!({"event_type":"step.delta","index":0,"delta":value})
}

/// The first two events the Gemini API sent for a `store: false` request to `gemini-4-neon` on
/// 2026-12-04. An interaction that is not stored has no ID, and Google leaves the field out of
/// both events rather than sending an empty value.
#[test]
fn accepts_the_opening_events_of_an_unstored_interaction_without_an_id() {
    let mut input = classifier(UnknownPolicy::Fail);

    let created = classify(
        &mut input,
        json!({"event_type":"interaction.created","interaction":{"model":"gemini-4-neon","object":"interaction"}}),
    );
    let status = classify(
        &mut input,
        json!({"event_type":"interaction.status_update","status":"in_progress"}),
    );

    assert_eq!(created.event, Event::Created(None));
    assert_eq!(status.event, Event::Status(Status::InProgress));
}

#[test]
fn a_status_update_is_classified_by_its_status_whatever_the_unread_interaction_id_holds() {
    for id in [json!("v1_synthetic"), json!(null), json!(7)] {
        let mut input = classifier(UnknownPolicy::Fail);

        let status = classify(
            &mut input,
            json!({"event_type":"interaction.status_update","interaction_id":id,"status":"requires_action"}),
        );

        assert_eq!(
            status.event,
            Event::Status(Status::RequiresAction),
            "interaction_id {id}"
        );
    }
}

#[test]
fn classifies_all_event_and_delta_types() {
    let mut input = classifier(UnknownPolicy::Fail);
    let cases = [
        (
            json!({"event_type":"interaction.created","interaction":{"id":"synthetic","status":"in_progress"}}),
            Event::Created(Some("synthetic".into())),
        ),
        (
            json!({"event_type":"interaction.status_update","interaction_id":"synthetic","status":"in_progress"}),
            Event::Status(Status::InProgress),
        ),
        (
            start(json!({"type":"thought"})),
            Event::Start(0, Step::Thought(json!({"type":"thought"}))),
        ),
        (
            delta(json!({"type":"thought_summary","content":{"type":"future"}})),
            Event::Delta(0, Delta::Summary(json!({"type":"future"}))),
        ),
        (
            delta(json!({"type":"thought_signature","signature":"synthetic"})),
            Event::Delta(0, Delta::Signature("synthetic".into())),
        ),
        (json!({"event_type":"step.stop","index":0}), Event::Stop(0)),
        (
            json!({"event_type":"step.start","index":1,"step":{"type":"model_output","content":[{"type":"text","text":"a","annotations":[]}]}}),
            Event::Start(1, Step::Text("a".into())),
        ),
        (
            json!({"event_type":"step.delta","index":1,"delta":{"type":"text","text":"b"}}),
            Event::Delta(1, Delta::Text("b".into())),
        ),
        (
            json!({"event_type":"step.delta","index":1,"delta":{"type":"text_annotation_delta","annotations":[]}}),
            Event::Delta(1, Delta::Annotation),
        ),
        (json!({"event_type":"step.stop","index":1}), Event::Stop(1)),
        (
            json!({"event_type":"step.start","index":2,"step":{"type":"function_call","id":"call","name":"tool","arguments":{}}}),
            Event::Start(
                2,
                Step::Call {
                    id: Some("call".into()),
                    name: Some("tool".into()),
                    arguments: Some(json!({})),
                },
            ),
        ),
        (
            json!({"event_type":"step.delta","index":2,"delta":{"type":"arguments_delta","arguments":"{}"}}),
            Event::Delta(2, Delta::Arguments("{}".into())),
        ),
        (json!({"event_type":"step.stop","index":2}), Event::Stop(2)),
        (
            json!({"event_type":"interaction.completed","interaction":{"status":"completed"}}),
            Event::Terminal(Terminal {
                status: Status::Completed,
                steps: vec![],
            }),
        ),
        (
            json!({"event_type":"error","error":{"code":"gateway_timeout","message":"synthetic"}}),
            Event::UpErr(UpstreamError {
                code: Some("gateway_timeout".into()),
                message: Some("synthetic".into()),
            }),
        ),
    ];
    for (frame, expected) in cases {
        assert_eq!(
            classify(&mut input, frame.clone()).event,
            expected,
            "{frame}"
        );
    }
    let done = SseEvent {
        event: Some("done".into()),
        data: "[DONE]".into(),
    };
    assert_eq!(
        classify_frame(&mut input, Frame::Sse(&done)).event,
        Event::End
    );
    assert_eq!(classify_frame(&mut input, Frame::End).event, Event::End);
    assert_eq!(
        classify_frame(&mut input, Frame::Broken).event,
        Event::Broken
    );
    assert_eq!(
        classify_frame(&mut input, Frame::Comment).event,
        Event::Comment
    );
}

#[test]
fn status_allowlist_includes_all_documented_values_and_no_unknowns() {
    let mut input = classifier(UnknownPolicy::Skip);
    for (spelling, expected) in [
        ("in_progress", Status::InProgress),
        ("requires_action", Status::RequiresAction),
        ("completed", Status::Completed),
        ("failed", Status::Failed),
        ("cancelled", Status::Cancelled),
        ("incomplete", Status::Incomplete),
        ("budget_exceeded", Status::BudgetExceeded),
        ("requires_continuation", Status::RequiresContinuation),
    ] {
        assert_eq!(classify(&mut input, json!({"event_type":"interaction.status_update","interaction_id":"test","status":spelling})).event, Event::Status(expected));
        assert_eq!(expected.as_str(), spelling);
    }
    assert!(matches!(classify(&mut input, json!({"event_type":"interaction.status_update","interaction_id":"test","status":"queued"})).event, Event::Invalid(WireError::Unsupported("status", _))));
}

#[test]
fn rejects_unknown_elements_strictly_and_only_skips_unsigned_discriminators() {
    let future_event = json!({"event_type":"other"});
    let future_step = start(json!({"type":"other"}));
    let future_delta = delta(json!({"type":"other"}));
    for (kind, frame, needs_open) in [
        ("event type", future_event, false),
        ("step type", future_step, false),
        ("delta type", future_delta, true),
    ] {
        for policy in [UnknownPolicy::Fail, UnknownPolicy::Skip] {
            let mut input = classifier(policy);
            if needs_open {
                classify(&mut input, start(json!({"type":"model_output"})));
            }
            let observed = classify(&mut input, frame.clone());
            if policy == UnknownPolicy::Fail {
                assert_eq!(
                    observed.event,
                    Event::Invalid(WireError::Unsupported(kind, "other".into()))
                );
                assert!(observed.diagnostics.is_empty());
            } else {
                assert_eq!(
                    observed.event,
                    if kind == "step type" {
                        Event::Tomb(0)
                    } else {
                        Event::Skipped
                    }
                );
                assert_eq!(
                    observed.diagnostics,
                    [WireDiagnostic::UnknownSkipped {
                        element: kind,
                        kind: "other".into()
                    }]
                );
                if kind != "step type" {
                    assert!(classify(&mut input, frame.clone()).diagnostics.is_empty());
                }
            }
        }
    }
    for (frame, initial) in [
        (
            json!({"event_type":"other","nested":[{"signature":null}]}),
            None,
        ),
        (
            start(json!({"type":"other","nested":[{"signature":null}]})),
            None,
        ),
        (
            delta(json!({"type":"other","nested":[{"signature":null}]})),
            Some("model_output"),
        ),
        (
            delta(json!({"type":"thought_signature","signature":"synthetic"})),
            Some("other"),
        ),
        (
            json!({"event_type":"step.stop","index":0,"usage":{"nested":{"signature":null}}}),
            Some("other"),
        ),
    ] {
        let mut input = classifier(UnknownPolicy::Skip);
        if let Some(kind) = initial {
            classify(&mut input, start(json!({"type":kind})));
        }
        assert!(
            matches!(
                classify(&mut input, frame.clone()).event,
                Event::Invalid(WireError::SignedSkip(_))
            ),
            "{frame}"
        );
    }
}

#[test]
fn unknown_metadata_is_deduplicated_without_making_unknown_structural_keys_legal() {
    let mut input = classifier(UnknownPolicy::Skip);
    let first = classify(
        &mut input,
        json!({"event_type":"interaction.created","interaction":{"extra":true,"usage":{"extra":5,"initial_input_tokens":1}}}),
    );
    assert_eq!(
        first.diagnostics,
        [WireDiagnostic::UnknownMetadataKey("extra".into())]
    );
    let start = classify(
        &mut input,
        start(
            json!({"type":"model_output", "content":[{"type":"text","text":"","annotations":[{"type":"url_citation","url":"synthetic","new_annotation_key":1}]}]}),
        ),
    );
    assert_eq!(
        start.diagnostics,
        [WireDiagnostic::UnknownMetadataKey(
            "new_annotation_key".into()
        )]
    );
    let annotation = classify(
        &mut input,
        delta(
            json!({"type":"text_annotation_delta","annotations":[{"type":"url_citation","new_annotation_key":2}]}),
        ),
    );
    assert_eq!(annotation.event, Event::Delta(0, Delta::Annotation));
    assert!(annotation.diagnostics.is_empty());
    let delta = classify(
        &mut input,
        json!({"event_type":"step.delta","index":0,"delta":{"type":"text","text":"a"},"metadata":{"total_usage":{"another":1,"total_input_tokens":42}}}),
    );
    assert_eq!(
        delta.diagnostics,
        [WireDiagnostic::UnknownMetadataKey("another".into())]
    );
    assert_eq!(delta.usage.input, Some(42));
    let stop = classify(
        &mut input,
        json!({"event_type":"step.stop","index":0,"usage":{"extra":1},"step_usage":{"step_extra":1,"total_input_tokens":1}}),
    );
    assert_eq!(stop.usage, Usage::default());
    assert_eq!(
        stop.diagnostics,
        [WireDiagnostic::UnknownMetadataKey("step_extra".into())]
    );
    for frame in [
        json!({"event_type":"step.start","index":1,"step":{"type":"model_output","extra":true}}),
        json!({"event_type":"error","extra":true}),
        json!({"event_type":"step.start","index":1,"step":{"type":"model_output","content":[{"type":"image"}]}}),
        json!({"event_type":"step.start","index":1,"step":{"type":"model_output","content":[{"type":"text","text":"a","extra":true}]}}),
    ] {
        assert!(matches!(
            classify(&mut input, frame).event,
            Event::Invalid(WireError::Unsupported(..))
        ));
    }
}

#[test]
fn classifies_ordering_and_wrong_owner_as_unsupported() {
    let mut input = classifier(UnknownPolicy::Skip);
    let created = json!({"event_type":"interaction.created"});
    classify(&mut input, created.clone());
    for frame in [
        created,
        json!({"event_type":"step.start","index":1,"step":{"type":"thought"}}),
        delta(json!({"type":"text","text":"a"})),
        json!({"event_type":"step.stop","index":0}),
    ] {
        assert!(matches!(
            classify(&mut input, frame).event,
            Event::Invalid(WireError::Order(_))
        ));
    }
    classify(&mut input, start(json!({"type":"thought"})));
    for frame in [
        start(json!({"type":"model_output"})),
        json!({"event_type":"step.delta","index":1,"delta":{"type":"thought_signature","signature":"a"}}),
        json!({"event_type":"step.stop","index":1}),
    ] {
        assert!(matches!(
            classify(&mut input, frame).event,
            Event::Invalid(WireError::Order(_))
        ));
    }
    assert!(matches!(
        classify(&mut input, delta(json!({"type":"text","text":"a"}))).event,
        Event::Invalid(WireError::Unsupported(..))
    ));
    assert!(matches!(
        classify(
            &mut input,
            delta(json!({"type":"thought_signature","signature":"a","extra":true}))
        )
        .event,
        Event::Invalid(WireError::Unsupported(..))
    ));
}

#[test]
fn a_sequential_second_start_requires_the_first_step_to_stop() {
    for (first, expected) in [
        (
            json!({"type":"thought"}),
            Event::Start(0, Step::Thought(json!({"type":"thought"}))),
        ),
        (json!({"type":"future"}), Event::Tomb(0)),
    ] {
        let mut input = classifier(UnknownPolicy::Skip);
        assert_eq!(classify(&mut input, start(first)).event, expected);
        let next = json!({"event_type":"step.start","index":1,"step":{"type":"thought"}});
        assert_eq!(
            classify(&mut input, next.clone()).event,
            Event::Invalid(WireError::Order(
                "step.start must open the next sequential index"
            ))
        );
        assert_eq!(
            classify(&mut input, json!({"event_type":"step.stop","index":0})).event,
            Event::Stop(0)
        );
        assert_eq!(
            classify(&mut input, next).event,
            Event::Start(1, Step::Thought(json!({"type":"thought"})))
        );
    }
}

#[test]
fn rejects_duplicate_keys_in_sse_and_recovery_json() {
    let sse = SseEvent {
        event: None,
        data: r#"{"event_type":"step.start","index":1,"index":0,"step":{"type":"thought","signature":"synthetic"}}"#.into(),
    };
    let recovery = br#"{"status":"completed","steps":[{"type":"thought","signature":"synthetic","extra":{"key":1,"key":2}}]}"#;
    for (frame, context) in [
        (Frame::Sse(&sse), "event JSON"),
        (Frame::Interaction(recovery), "interaction JSON"),
    ] {
        let result = classify_frame(&mut classifier(UnknownPolicy::Skip), frame);
        assert_eq!(result.event, Event::Invalid(WireError::Malformed(context)));
        assert!(result.diagnostics.is_empty());
    }
}

#[test]
fn diagnostic_and_client_labels_escape_and_bound_discriminators() {
    let label = format!("future\n{}", "é".repeat(64));
    let unknown = json!({"event_type": label});
    let failed = classify(&mut classifier(UnknownPolicy::Fail), unknown.clone());
    let Event::Invalid(WireError::Unsupported("event type", name)) = failed.event else {
        panic!("expected unsupported event: {failed:?}");
    };
    assert!(name.len() <= 64);
    assert!(name.starts_with("future\\n"));
    assert!(name.ends_with("..."));
    assert!(name.is_ascii());
    assert_eq!(
        classify(&mut classifier(UnknownPolicy::Skip), unknown).diagnostics,
        [WireDiagnostic::UnknownSkipped {
            element: "event type",
            kind: name.clone()
        }]
    );
    let metadata = json!({"event_type":"interaction.created","interaction":{"usage":{(label):1}}});
    assert_eq!(
        classify(&mut classifier(UnknownPolicy::Skip), metadata).diagnostics,
        [WireDiagnostic::UnknownMetadataKey(name)]
    );
}

#[test]
fn invalid_json_event_header_and_snapshot_report_distinct_errors() {
    let mut input = classifier(UnknownPolicy::Skip);
    for (frame, expected) in [
        (
            SseEvent {
                event: None,
                data: "not JSON".into(),
            },
            WireError::Malformed("event JSON"),
        ),
        (
            SseEvent {
                event: Some("step.stop".into()),
                data: r#"{"event_type":"error"}"#.into(),
            },
            WireError::Order("SSE event name disagrees with event_type"),
        ),
    ] {
        assert_eq!(
            classify_frame(&mut input, Frame::Sse(&frame)).event,
            Event::Invalid(expected)
        );
    }
    assert_eq!(
        classify_frame(&mut input, Frame::Interaction(b"not JSON")).event,
        Event::Invalid(WireError::Malformed("interaction JSON"))
    );
    let clean = br#"{"status":"completed","steps":[{"type":"unknown"}]}"#;
    assert_eq!(
        classify_frame(
            &mut classifier(UnknownPolicy::Fail),
            Frame::Interaction(clean)
        )
        .event,
        Event::Invalid(WireError::Snapshot(0))
    );
    let skipped = classify_frame(&mut input, Frame::Interaction(clean));
    assert_eq!(
        skipped.event,
        Event::Terminal(Terminal {
            status: Status::Completed,
            steps: vec![None]
        })
    );
    assert_eq!(
        skipped.diagnostics,
        [WireDiagnostic::UnknownSkipped {
            element: "step type",
            kind: "unknown".into()
        }]
    );
    assert_eq!(
        classify_frame(&mut input, Frame::Interaction(br#"{"status":"completed","steps":[{"type":"unknown","nested":[{"signature":null}]}]}"#)).event,
        Event::Invalid(WireError::Snapshot(0))
    );
}

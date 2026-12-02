use serde_json::json;

use super::*;
use crate::providers::google_ai::translate::envelope::decode_envelope;
use crate::providers::google_ai::translate::reducer::{
    Capabilities, Failure, Response, ResponseOptions,
};
use crate::providers::google_ai::translate::wire::Frame;

fn response(cap: usize, streamed: bool) -> Response {
    Response::new(ResponseOptions {
        message_id: "msg_synthetic".into(),
        requested_model: "google-ai/gemini-synthetic[1m]".into(),
        upstream_model: "gemini-synthetic".into(),
        envelope_cap: cap,
        unknown_policy: Default::default(),
        function_names: Default::default(),
        streamed,
        buffer_limit: 1024 * 1024,
        capabilities: Capabilities::default(),
    })
}

fn delta_value(event: &SseEvent) -> Value {
    serde_json::from_str(&event.data).unwrap()
}

#[test]
fn both_modes_echo_the_exact_model_and_finalize_usage() {
    let interaction = json!({"status":"completed","steps":[{"type":"model_output","content":[{"type":"text","text":"abc"}]}],"usage":{"total_input_tokens":11,"total_cached_tokens":3,"total_output_tokens":90,"total_thought_tokens":245}});
    let usage = json!({"input_tokens":8,"cache_read_input_tokens":3,"output_tokens":335});
    let expected_model = "google-ai/gemini-synthetic[1m]";
    let interaction = interaction.to_string();
    let streamed = response(1024, true).frame(Frame::Interaction(interaction.as_bytes()));
    let names = streamed
        .events
        .iter()
        .map(|event| event.event.as_deref().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop"
        ]
    );
    assert_eq!(
        delta_value(&streamed.events[0])["message"]["model"],
        expected_model
    );
    assert_eq!(
        delta_value(&streamed.events[2])["delta"],
        json!({"type":"text_delta","text":"abc"})
    );
    assert_eq!(delta_value(&streamed.events[4])["usage"], usage);
    assert_eq!(
        delta_value(&streamed.events[4])["delta"]["stop_reason"],
        "end_turn"
    );
    assert!(encode(&streamed.events[5]).starts_with(b"event: message_stop\ndata: "));
    let buffered = response(1024, false)
        .frame(Frame::Interaction(interaction.as_bytes()))
        .message
        .unwrap();
    assert_eq!(buffered["model"], expected_model);
    assert_eq!(buffered["usage"], usage);
    assert_eq!(buffered["content"], json!([{"type":"text","text":"abc"}]));
}

#[test]
fn usage_saturates_counts_and_defaults_missing_thought_tokens() {
    for (upstream, expected) in [
        (
            json!({"total_input_tokens":2,"total_cached_tokens":9,"total_output_tokens":7,"initial_input_tokens":100,"total_tool_use_tokens":100}),
            json!({"input_tokens":0,"cache_read_input_tokens":9,"output_tokens":7}),
        ),
        (
            json!({"total_output_tokens":u64::MAX,"total_thought_tokens":1}),
            json!({"input_tokens":0,"cache_read_input_tokens":0,"output_tokens":u64::MAX}),
        ),
    ] {
        let body = json!({"status":"completed","steps":[{"type":"model_output","content":[{"type":"text","text":"abc"}]}],"usage":upstream}).to_string();
        let streamed = response(1024, true).frame(Frame::Interaction(body.as_bytes()));
        let final_usage = streamed
            .events
            .iter()
            .find(|event| event.event.as_deref() == Some("message_delta"))
            .unwrap();
        assert_eq!(delta_value(final_usage)["usage"], expected);
        let buffered = response(1024, false).frame(Frame::Interaction(body.as_bytes()));
        assert_eq!(buffered.message.unwrap()["usage"], expected);
    }
}

#[test]
fn completed_thought_emits_one_closed_block_with_a_decodable_envelope() {
    let step = json!({"type":"thought","signature":"synthetic","summary":[{"type":"text","text":"abc"},{"type":"image","data":"ignored"}],"unknown":{"present":true}});
    let interaction = json!({"status":"completed","steps":[step,{"type":"model_output","content":[{"type":"text","text":"abc"}]}]});
    let out = response(1024, true).frame(Frame::Interaction(interaction.to_string().as_bytes()));
    assert!(out.failure.is_none(), "{out:?}");
    for (offset, kind) in [
        "content_block_start",
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(out.events[offset + 1].event.as_deref(), Some(kind));
        assert_eq!(delta_value(&out.events[offset + 1])["index"], 0);
    }
    assert_eq!(
        delta_value(&out.events[2])["delta"],
        json!({"type":"thinking_delta","thinking":"abc[image summary]"})
    );
    let event = delta_value(&out.events[3]);
    assert_eq!(event["delta"]["type"], "signature_delta");
    let signature = event["delta"]["signature"].as_str().unwrap();
    let envelope = decode_envelope(signature, 1024).unwrap().unwrap();
    assert_eq!(envelope.model, "gemini-synthetic");
    assert_eq!(envelope.step, step);
}

#[test]
fn an_invalid_thought_fails_at_stop_without_writing_thinking_or_message_stop() {
    for (cap, signature) in [(1024, ""), (16, "synthetic")] {
        for streamed in [false, true] {
            let mut response = response(cap, streamed);
            let start = SseEvent { event: Some("step.start".into()), data: json!({"event_type":"step.start","index":0,"step":{"type":"thought","signature":signature}}).to_string() };
            let stop = SseEvent {
                event: Some("step.stop".into()),
                data: json!({"event_type":"step.stop","index":0}).to_string(),
            };
            let first = response.frame(Frame::Sse(&start));
            assert!(first.committed);
            assert_eq!(first.events.len(), usize::from(streamed));
            let outcome = response.frame(Frame::Sse(&stop));
            let reason = if signature.is_empty() {
                "thought signature is missing or empty"
            } else {
                "too_large"
            };
            assert_eq!(outcome.failure, Some(Failure::Protocol(reason)));
            assert!(response.is_done());
            assert!(outcome.message.is_none());
            if streamed {
                assert_eq!(outcome.events.len(), 1);
                assert_eq!(outcome.events[0].event.as_deref(), Some("error"));
                assert_eq!(
                    delta_value(&outcome.events[0])["error"]["type"],
                    "api_error"
                );
            } else {
                assert!(outcome.events.is_empty());
            }
        }
    }
}

#[test]
fn empty_terminal_does_not_commit_and_safe_error_renderer_preserves_type() {
    let outcome =
        response(1024, true).frame(Frame::Interaction(br#"{"status":"completed","steps":[]}"#));
    assert_eq!(outcome.failure, Some(Failure::Empty));
    assert!(!outcome.committed);
    assert!(outcome.events.is_empty());
    assert_eq!(
        delta_value(&error("rate_limit_error", "safe message")),
        json!({"type":"error","error":{"type":"rate_limit_error","message":"safe message"}})
    );
}

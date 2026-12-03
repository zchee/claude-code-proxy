use super::*;
use crate::providers::gemini::{
    config::{ApiVersion, resolve_gemini_config},
    models::model_id,
    translate::envelope::{ENVELOPE_PREFIX, encode_envelope},
};
use crate::registry::normalize_incoming_model;

// CreateModelInteractionParams.properties in interactions-v1.openapi.json (SHA-256 4f6a13e867ee4474).
const V1_KEYS: &[&str] = &[
    "background",
    "continuation_token",
    "created",
    "generation_config",
    "id",
    "input",
    "model",
    "previous_interaction_id",
    "response_format",
    "safety_settings",
    "service_tier",
    "status",
    "store",
    "stream",
    "system_instruction",
    "tools",
    "updated",
];

// CreateModelInteractionParams.properties in interactions.openapi.json (SHA-256 e01fd4d0f7ab7f1c).
const V1BETA_KEYS: &[&str] = &[
    "background",
    "continuation_token",
    "created",
    "environment",
    "environment_id",
    "generation_config",
    "id",
    "input",
    "labels",
    "model",
    "previous_interaction_id",
    "response_format",
    "response_mime_type",
    "response_modalities",
    "safety_settings",
    "service_tier",
    "status",
    "store",
    "stream",
    "system_instruction",
    "tools",
    "updated",
    "webhook_config",
];

const SENT_KEYS: &[&str] = &[
    "generation_config",
    "input",
    "model",
    "response_format",
    "store",
    "stream",
    "system_instruction",
    "tools",
];
const MODEL: &str = "gemini-4-neon";
const MEDIA: &str = "c3ludGhldGlj";

fn request(body: Value) -> MessagesRequest {
    serde_json::from_value(body).expect("synthetic Anthropic request")
}

fn settings() -> ResolvedGeminiConfig {
    resolve_gemini_config(&HashMap::new(), None).expect("default settings")
}

fn prepare(body: Value) -> PreparedRequest {
    prepare_request(&request(body), &settings(), MODEL)
        .unwrap_or_else(|error| panic!("synthetic request rejected: {error}"))
}

fn thought(step: &Value, model: &str, text: &str) -> Value {
    let signature = encode_envelope(model, step, settings().max_thought_bytes)
        .expect("synthetic valid envelope");
    json!({"type":"thinking", "thinking":text, "signature":signature})
}

#[test]
fn body_uses_only_both_documented_key_sets_and_disables_storage() {
    let mut req = request(json!({
        "system":"synthetic system",
        "messages":[{"role":"user", "content":"synthetic prompt"}],
        "tools":[{"name":"synthetic_tool", "input_schema":{"type":"object"}}],
        "tool_choice":{"type":"any"},
        "output_config":{"format":{"type":"json_schema", "schema":{"type":"object"}}}
    }));
    req.extra.insert("store".into(), json!(true));
    req.extra.insert(
        "previous_interaction_id".into(),
        json!("synthetic_previous"),
    );
    req.extra
        .insert("continuation_token".into(), json!("synthetic_continuation"));
    for version in [ApiVersion::V1, ApiVersion::V1Beta] {
        for upstream_streaming in [false, true] {
            let config = ResolvedGeminiConfig {
                api_version: version,
                upstream_streaming,
                ..settings()
            };
            let prepared = prepare_request(&req, &config, MODEL).expect("valid synthetic request");
            let keys = prepared
                .body
                .as_object()
                .expect("object body")
                .keys()
                .map(String::as_str)
                .collect::<HashSet<_>>();
            assert_eq!(keys, SENT_KEYS.iter().copied().collect());
            assert!(
                keys.iter()
                    .all(|key| V1_KEYS.contains(key) && V1BETA_KEYS.contains(key))
            );
            assert_eq!(prepared.body["store"], false);
            assert_eq!(prepared.body["stream"], upstream_streaming);
            assert!(prepared.body.get("previous_interaction_id").is_none());
            assert!(prepared.body.get("continuation_token").is_none());
            assert_eq!(prepared.body["generation_config"]["tool_choice"], "any");
            assert_eq!(
                prepared.body["response_format"],
                json!({"type":"text", "mime_type":"application/json", "schema":{"type":"object"}})
            );
        }
    }
}

#[test]
fn system_text_flattens_and_omits_billing_block() {
    let prepared = prepare(json!({"system":[
        {"type":"text", "text":"synthetic first"},
        {"type":"text", "text":"x-anthropic-billing-header: synthetic billing"},
        {"type":"text", "text":"synthetic second", "cache_control":{"type":"ephemeral"}}
    ]}));
    assert_eq!(
        prepared.body["system_instruction"],
        "synthetic first\n\nsynthetic second"
    );
}

#[test]
fn user_string_becomes_user_input() {
    let prepared = prepare(json!({"messages":[{"role":"user", "content":"synthetic text"}]}));
    assert_eq!(
        prepared.body["input"],
        json!([{"type":"user_input", "content":[{"type":"text", "text":"synthetic text"}]}])
    );
}

#[test]
fn user_images_and_documents_keep_their_positions_and_wire_names() {
    let prepared = prepare(json!({"messages":[{"role":"user", "content":[
        {"type":"text", "text":"synthetic first"},
        {"type":"image", "source":{"type":"base64", "media_type":"image/png", "data":MEDIA}},
        {"type":"document", "source":{"type":"base64", "media_type":"application/pdf", "data":MEDIA}},
        {"type":"document", "source":{"type":"text", "media_type":"text/plain", "data":"synthetic document"}},
        {"type":"text", "text":"synthetic last"}
    ]}]}));
    assert_eq!(
        prepared.body["input"],
        json!([{"type":"user_input", "content":[
            {"type":"text", "text":"synthetic first"},
            {"type":"image", "mime_type":"image/png", "data":MEDIA},
            {"type":"document", "mime_type":"application/pdf", "data":MEDIA},
            {"type":"text", "text":"synthetic document"},
            {"type":"text", "text":"synthetic last"}
        ]}])
    );
}

#[test]
fn image_rejections_name_the_source_or_mime_without_including_payload() {
    for (source, expected) in [
        (
            json!({"type":"url","url":"https://synthetic.invalid/image.png"}),
            "image block source type \"url\"",
        ),
        (
            json!({"type":"synthetic_source","data":"synthetic_private_image"}),
            "image block source type \"synthetic_source\"",
        ),
        (
            json!({"type":"base64","media_type":"image/synthetic","data":"synthetic_private_image"}),
            "image block MIME type \"image/synthetic\" for source type base64",
        ),
        (
            json!({"type":"base64","media_type":"image/png","data":""}),
            "Image block with source type base64 requires non-empty data",
        ),
    ] {
        let image = json!({"type":"image","source":source});
        for content in [
            json!([image]),
            json!([{"type":"tool_result","tool_use_id":"synthetic_call","content":[image]}]),
        ] {
            let req = request(json!({"messages":[{"role":"user","content":content}]}));
            let error = prepare_request(&req, &settings(), MODEL)
                .err()
                .expect("unsupported image");
            assert!(error.to_string().contains(expected), "{error}");
            assert!(!error.to_string().contains("synthetic_private_image"));
            assert!(!error.to_string().contains("synthetic.invalid"));
        }
    }
}

#[test]
fn document_urls_are_rejected_without_echoing_the_url() {
    let req = request(json!({"messages":[{"role":"user","content":[
        {"type":"document","source":{"type":"url","url":"https://synthetic.invalid/document.pdf"}}
    ]}]}));
    let error = prepare_request(&req, &settings(), MODEL)
        .err()
        .expect("URL document rejected");
    assert!(matches!(error, RequestError::InvalidRequestDetail(_)));
    assert!(error.to_string().contains("document source type \"url\""));
    assert!(!error.to_string().contains("synthetic.invalid"));
}

#[test]
fn unsupported_document_source_types_and_mime_types_are_named_without_data() {
    for (source, expected) in [
        (
            json!({"type":"synthetic_file_source","data":"synthetic_private_data"}),
            "document source type \"synthetic_file_source\"",
        ),
        (
            json!({"type":"base64","media_type":"image/png","data":"synthetic_private_data"}),
            "document MIME type \"image/png\" for source type base64",
        ),
        (
            json!({"type":"text","media_type":"text/csv","data":"synthetic_private_data"}),
            "document MIME type \"text/csv\" for source type text",
        ),
    ] {
        let req = request(json!({"messages":[{"role":"user","content":[
            {"type":"document","source":source}
        ]}]}));
        let error = prepare_request(&req, &settings(), MODEL)
            .err()
            .expect("unsupported document rejected");
        assert!(matches!(error, RequestError::InvalidRequestDetail(_)));
        assert!(error.to_string().contains(expected), "{error}");
        assert!(!error.to_string().contains("synthetic_private_data"));
    }
}

#[test]
fn system_and_developer_messages_become_user_input_where_they_were_sent() {
    let prepared = prepare(json!({
        "system":"synthetic top-level system",
        "messages":[
            {"role":"user", "content":"synthetic question"},
            {"role":"system", "content":"synthetic reminder", "clear_at":"next_user_message", "output_config":{"effort":"low"}},
            {"role":"assistant", "content":"synthetic answer"},
            {"role":"developer", "content":[
                {"type":"text", "text":"synthetic note", "cache_control":{"type":"ephemeral"}},
                {"type":"text", "text":"synthetic second note"}
            ]},
            {"role":"user", "content":"synthetic follow-up"},
            {"role":"system", "content":"synthetic closing reminder"}
        ]
    }));
    assert_eq!(
        prepared.body["input"],
        json!([
            {"type":"user_input", "content":[{"type":"text", "text":"synthetic question"}]},
            {"type":"user_input", "content":[{"type":"text", "text":"synthetic reminder"}]},
            {"type":"model_output", "content":[{"type":"text", "text":"synthetic answer"}]},
            {"type":"user_input", "content":[
                {"type":"text", "text":"synthetic note"},
                {"type":"text", "text":"synthetic second note"}
            ]},
            {"type":"user_input", "content":[{"type":"text", "text":"synthetic follow-up"}]},
            {"type":"user_input", "content":[{"type":"text", "text":"synthetic closing reminder"}]}
        ])
    );
    assert_eq!(
        prepared.body["system_instruction"],
        "synthetic top-level system"
    );
    assert!(
        prepared.body["generation_config"]
            .get("thinking_level")
            .is_none(),
        "a per-message output_config is not applied"
    );
}

#[test]
fn system_message_without_text_adds_no_step() {
    let tool_change = json!([
        {"type":"tool_addition", "tool":{"type":"tool_reference", "name":"synthetic_added"}},
        {"type":"tool_removal", "tool":{"type":"tool_reference", "name":"synthetic_removed"}}
    ]);
    let mut with_text = tool_change.clone();
    with_text
        .as_array_mut()
        .expect("blocks")
        .insert(1, json!({"type":"text", "text":"synthetic tool note"}));
    let prepared = prepare(json!({"messages":[
        {"role":"user", "content":"synthetic prompt"},
        {"role":"system", "content":[]},
        {"role":"system", "content":""},
        {"role":"system", "content":[{"type":"text", "text":""}]},
        {"role":"system", "content":tool_change},
        {"role":"system", "content":with_text}
    ]}));
    assert_eq!(
        prepared.body["input"],
        json!([
            {"type":"user_input", "content":[{"type":"text", "text":"synthetic prompt"}]},
            {"type":"user_input", "content":[{"type":"text", "text":"synthetic tool note"}]}
        ])
    );
}

#[test]
fn system_text_sent_before_a_function_result_follows_the_last_awaited_result() {
    let prepared = prepare(json!({"messages":[
        {"role":"assistant", "content":[
            {"type":"tool_use", "id":"synthetic_first", "name":"synthetic_first_tool", "input":{}},
            {"type":"tool_use", "id":"synthetic_second", "name":"synthetic_second_tool", "input":{}}
        ]},
        {"role":"system", "content":"synthetic held first"},
        {"role":"user", "content":[
            {"type":"tool_result", "tool_use_id":"synthetic_first", "content":"synthetic first result"}
        ]},
        {"role":"system", "content":"synthetic held second"},
        {"role":"user", "content":[
            {"type":"tool_result", "tool_use_id":"synthetic_second", "content":"synthetic second result"},
            {"type":"text", "text":"synthetic after results"}
        ]},
        {"role":"system", "content":"synthetic after turn"}
    ]}));
    assert_eq!(
        prepared.body["input"],
        json!([
            {"type":"function_call", "id":"synthetic_first", "name":"synthetic_first_tool", "arguments":{}},
            {"type":"function_call", "id":"synthetic_second", "name":"synthetic_second_tool", "arguments":{}},
            {"type":"function_result", "call_id":"synthetic_first", "name":"synthetic_first_tool", "is_error":false, "result":[{"type":"text", "text":"synthetic first result"}]},
            {"type":"function_result", "call_id":"synthetic_second", "name":"synthetic_second_tool", "is_error":false, "result":[{"type":"text", "text":"synthetic second result"}]},
            {"type":"user_input", "content":[
                {"type":"text", "text":"synthetic held first"},
                {"type":"text", "text":"synthetic held second"}
            ]},
            {"type":"user_input", "content":[{"type":"text", "text":"synthetic after results"}]},
            {"type":"user_input", "content":[{"type":"text", "text":"synthetic after turn"}]}
        ])
    );
    assert_eq!(prepared.diagnostics.missing_tool_results, 0);
}

#[test]
fn system_text_after_a_signed_thought_and_call_follows_the_result() {
    let step = json!({"type":"thought", "signature":"synthetic_signature"});
    let prepared = prepare(json!({"messages":[
        {"role":"assistant", "content":[
            thought(&step, MODEL, ""),
            {"type":"tool_use", "id":"synthetic_call", "name":"synthetic_tool", "input":{}}
        ]},
        {"role":"system", "content":"synthetic reminder"},
        {"role":"user", "content":[
            {"type":"tool_result", "tool_use_id":"synthetic_call", "content":"synthetic result"}
        ]}
    ]}));
    assert_eq!(
        prepared.body["input"],
        json!([
            step,
            {"type":"function_call", "id":"synthetic_call", "name":"synthetic_tool", "arguments":{}},
            {"type":"function_result", "call_id":"synthetic_call", "name":"synthetic_tool", "is_error":false, "result":[{"type":"text", "text":"synthetic result"}]},
            {"type":"user_input", "content":[{"type":"text", "text":"synthetic reminder"}]}
        ])
    );
    assert_eq!(prepared.diagnostics.missing_thought, None);
}

#[test]
fn held_system_text_is_sent_before_user_text_that_precedes_the_result() {
    let prepared = prepare(json!({"messages":[
        {"role":"assistant", "content":[
            {"type":"tool_use", "id":"synthetic_late", "name":"synthetic_tool", "input":{}}
        ]},
        {"role":"system", "content":"synthetic reminder"},
        {"role":"user", "content":"synthetic prompt"},
        {"role":"assistant", "content":"synthetic reply"},
        {"role":"user", "content":[
            {"type":"tool_result", "tool_use_id":"synthetic_late", "content":"synthetic late result"}
        ]},
        {"role":"system", "content":"synthetic closing reminder"}
    ]}));
    assert_eq!(
        prepared.body["input"],
        json!([
            {"type":"function_call", "id":"synthetic_late", "name":"synthetic_tool", "arguments":{}},
            {"type":"user_input", "content":[{"type":"text", "text":"synthetic reminder"}]},
            {"type":"user_input", "content":[{"type":"text", "text":"synthetic prompt"}]},
            {"type":"model_output", "content":[{"type":"text", "text":"synthetic reply"}]},
            {"type":"function_result", "call_id":"synthetic_late", "name":"synthetic_tool", "is_error":false, "result":[{"type":"text", "text":"synthetic late result"}]},
            {"type":"user_input", "content":[{"type":"text", "text":"synthetic closing reminder"}]}
        ])
    );
}

#[test]
fn system_text_between_assistant_messages_stays_out_of_their_calls_and_results() {
    let prepared = prepare(json!({"messages":[
        {"role":"assistant", "content":[
            {"type":"tool_use", "id":"synthetic_first", "name":"synthetic_first_tool", "input":{}}
        ]},
        {"role":"system", "content":"synthetic reminder"},
        {"role":"assistant", "content":[
            {"type":"text", "text":"synthetic narration"},
            {"type":"tool_use", "id":"synthetic_second", "name":"synthetic_second_tool", "input":{}}
        ]},
        {"role":"user", "content":[
            {"type":"tool_result", "tool_use_id":"synthetic_first", "content":"synthetic first result"},
            {"type":"tool_result", "tool_use_id":"synthetic_second", "content":"synthetic second result"},
            {"type":"text", "text":"synthetic after results"}
        ]}
    ]}));
    assert_eq!(
        prepared.body["input"],
        json!([
            {"type":"function_call", "id":"synthetic_first", "name":"synthetic_first_tool", "arguments":{}},
            {"type":"model_output", "content":[{"type":"text", "text":"synthetic narration"}]},
            {"type":"function_call", "id":"synthetic_second", "name":"synthetic_second_tool", "arguments":{}},
            {"type":"function_result", "call_id":"synthetic_first", "name":"synthetic_first_tool", "is_error":false, "result":[{"type":"text", "text":"synthetic first result"}]},
            {"type":"function_result", "call_id":"synthetic_second", "name":"synthetic_second_tool", "is_error":false, "result":[{"type":"text", "text":"synthetic second result"}]},
            {"type":"user_input", "content":[{"type":"text", "text":"synthetic reminder"}]},
            {"type":"user_input", "content":[{"type":"text", "text":"synthetic after results"}]}
        ])
    );
}

#[test]
fn user_text_ahead_of_a_pending_result_releases_system_text_sent_after_it() {
    let prepared = prepare(json!({"messages":[
        {"role":"assistant", "content":[
            {"type":"tool_use", "id":"synthetic_first", "name":"synthetic_first_tool", "input":{}},
            {"type":"tool_use", "id":"synthetic_second", "name":"synthetic_second_tool", "input":{}}
        ]},
        {"role":"system", "content":"synthetic held"},
        {"role":"user", "content":[
            {"type":"tool_result", "tool_use_id":"synthetic_first", "content":"synthetic first result"},
            {"type":"text", "text":"synthetic interjection"}
        ]},
        {"role":"system", "content":"synthetic not held"},
        {"role":"user", "content":[
            {"type":"tool_result", "tool_use_id":"synthetic_second", "content":"synthetic second result"}
        ]}
    ]}));
    assert_eq!(
        prepared.body["input"],
        json!([
            {"type":"function_call", "id":"synthetic_first", "name":"synthetic_first_tool", "arguments":{}},
            {"type":"function_call", "id":"synthetic_second", "name":"synthetic_second_tool", "arguments":{}},
            {"type":"function_result", "call_id":"synthetic_first", "name":"synthetic_first_tool", "is_error":false, "result":[{"type":"text", "text":"synthetic first result"}]},
            {"type":"user_input", "content":[{"type":"text", "text":"synthetic held"}]},
            {"type":"user_input", "content":[{"type":"text", "text":"synthetic interjection"}]},
            {"type":"user_input", "content":[{"type":"text", "text":"synthetic not held"}]},
            {"type":"function_result", "call_id":"synthetic_second", "name":"synthetic_second_tool", "is_error":false, "result":[{"type":"text", "text":"synthetic second result"}]}
        ])
    );
}

#[test]
fn held_system_text_is_sent_before_user_text_between_two_results() {
    let prepared = prepare(json!({"messages":[
        {"role":"assistant", "content":[
            {"type":"tool_use", "id":"synthetic_first", "name":"synthetic_first_tool", "input":{}},
            {"type":"tool_use", "id":"synthetic_second", "name":"synthetic_second_tool", "input":{}}
        ]},
        {"role":"system", "content":"synthetic held"},
        {"role":"user", "content":[
            {"type":"tool_result", "tool_use_id":"synthetic_first", "content":"synthetic first result"},
            {"type":"image", "source":{"type":"base64", "media_type":"image/png", "data":MEDIA}},
            {"type":"tool_result", "tool_use_id":"synthetic_second", "content":"synthetic second result"}
        ]}
    ]}));
    assert_eq!(
        prepared.body["input"],
        json!([
            {"type":"function_call", "id":"synthetic_first", "name":"synthetic_first_tool", "arguments":{}},
            {"type":"function_call", "id":"synthetic_second", "name":"synthetic_second_tool", "arguments":{}},
            {"type":"function_result", "call_id":"synthetic_first", "name":"synthetic_first_tool", "is_error":false, "result":[{"type":"text", "text":"synthetic first result"}]},
            {"type":"user_input", "content":[{"type":"text", "text":"synthetic held"}]},
            {"type":"user_input", "content":[{"type":"image", "mime_type":"image/png", "data":MEDIA}]},
            {"type":"function_result", "call_id":"synthetic_second", "name":"synthetic_second_tool", "is_error":false, "result":[{"type":"text", "text":"synthetic second result"}]}
        ])
    );
}

#[test]
fn empty_user_text_does_not_end_the_wait_for_a_result() {
    let prepared = prepare(json!({"messages":[
        {"role":"assistant", "content":[
            {"type":"tool_use", "id":"synthetic_first", "name":"synthetic_first_tool", "input":{}},
            {"type":"tool_use", "id":"synthetic_second", "name":"synthetic_second_tool", "input":{}}
        ]},
        {"role":"system", "content":"synthetic held"},
        {"role":"user", "content":[
            {"type":"tool_result", "tool_use_id":"synthetic_first", "content":"synthetic first result"},
            {"type":"text", "text":""}
        ]},
        {"role":"user", "content":""},
        {"role":"user", "content":[
            {"type":"tool_result", "tool_use_id":"synthetic_second", "content":"synthetic second result"}
        ]}
    ]}));
    assert_eq!(
        prepared.body["input"],
        json!([
            {"type":"function_call", "id":"synthetic_first", "name":"synthetic_first_tool", "arguments":{}},
            {"type":"function_call", "id":"synthetic_second", "name":"synthetic_second_tool", "arguments":{}},
            {"type":"function_result", "call_id":"synthetic_first", "name":"synthetic_first_tool", "is_error":false, "result":[{"type":"text", "text":"synthetic first result"}]},
            {"type":"function_result", "call_id":"synthetic_second", "name":"synthetic_second_tool", "is_error":false, "result":[{"type":"text", "text":"synthetic second result"}]},
            {"type":"user_input", "content":[{"type":"text", "text":"synthetic held"}]}
        ])
    );
}

#[test]
fn system_text_after_a_call_with_a_synthesized_result_is_not_held() {
    let prepared = prepare(json!({"messages":[
        {"role":"assistant", "content":[
            {"type":"tool_use", "id":"synthetic_unanswered", "name":"synthetic_tool", "input":{}}
        ]},
        {"role":"system", "content":"synthetic reminder"},
        {"role":"user", "content":"synthetic prompt"}
    ]}));
    assert_eq!(
        prepared.body["input"],
        json!([
            {"type":"function_call", "id":"synthetic_unanswered", "name":"synthetic_tool", "arguments":{}},
            {"type":"function_result", "call_id":"synthetic_unanswered", "name":"synthetic_tool", "is_error":true, "result":"tool result unavailable"},
            {"type":"user_input", "content":[{"type":"text", "text":"synthetic reminder"}]},
            {"type":"user_input", "content":[{"type":"text", "text":"synthetic prompt"}]}
        ])
    );
    assert_eq!(prepared.diagnostics.missing_tool_results, 1);
}

#[test]
fn system_text_after_a_call_downgraded_to_text_is_not_held() {
    let req = request(json!({"messages":[
        {"role":"assistant", "content":[
            {"type":"tool_use", "id":"synthetic_unsigned", "name":"synthetic_tool", "input":{}}
        ]},
        {"role":"system", "content":"synthetic reminder"},
        {"role":"user", "content":[
            {"type":"tool_result", "tool_use_id":"synthetic_unsigned", "content":"synthetic result"}
        ]}
    ]}));
    let prepared = prepare_with_policy(
        &req,
        &settings(),
        MODEL,
        MissingThoughtPolicy::DowngradeToText,
    )
    .expect("downgrade succeeds");
    assert_eq!(
        prepared.body["input"],
        json!([
            {"type":"model_output", "content":[{"type":"text", "text":"[Tool call synthetic_tool: {}]"}]},
            {"type":"user_input", "content":[{"type":"text", "text":"synthetic reminder"}]},
            {"type":"user_input", "content":[{"type":"text", "text":"[Tool result from synthetic_tool] synthetic result"}]}
        ])
    );
}

#[test]
fn unknown_message_role_is_rejected_without_echoing_it() {
    let req = request(json!({"messages":[
        {"role":"user", "content":"synthetic prompt"},
        {"role":"synthetic_role", "content":"synthetic text"}
    ]}));
    let error = prepare_request(&req, &settings(), MODEL)
        .err()
        .expect("unknown role rejected");
    assert_eq!(
        error,
        RequestError::InvalidRequest("Unsupported message role")
    );
    assert!(!error.to_string().contains("synthetic_role"));
}

#[test]
fn assistant_text_becomes_model_output() {
    let prepared =
        prepare(json!({"messages":[{"role":"assistant", "content":"synthetic assistant"}]}));
    assert_eq!(
        prepared.body["input"],
        json!([{"type":"model_output", "content":[{"type":"text", "text":"synthetic assistant"}]}])
    );
}

#[test]
fn empty_text_and_cache_control_are_not_forwarded() {
    let prepared = prepare(json!({"messages":[
        {"role":"user", "content":""},
        {"role":"assistant", "content":[{"type":"text", "text":""}]},
        {"role":"user", "content":[{"type":"text", "text":"synthetic cached", "cache_control":{"type":"ephemeral"}}]}
    ]}));
    assert_eq!(
        prepared.body["input"],
        json!([{"type":"user_input", "content":[{"type":"text", "text":"synthetic cached"}]}])
    );
}

#[test]
fn tool_call_and_result_keep_id_arguments_name_error_and_media() {
    let prepared = prepare(json!({"messages":[
        {"role":"assistant", "content":[{"type":"tool_use", "id":"synthetic_call", "name":"synthetic_tool", "input":{"synthetic_argument":3}}]},
        {"role":"user", "content":[{"type":"tool_result", "tool_use_id":"synthetic_call", "is_error":true, "content":[
            {"type":"text", "text":"synthetic first"},
            {"type":"image", "source":{"type":"base64", "media_type":"image/png", "data":MEDIA}},
            {"type":"text", "text":"synthetic second"}
        ]}]}
    ]}));
    assert_eq!(
        prepared.body["input"],
        json!([
            {"type":"function_call", "id":"synthetic_call", "name":"synthetic_tool", "arguments":{"synthetic_argument":3}},
            {"type":"function_result", "call_id":"synthetic_call", "name":"synthetic_tool", "is_error":true, "result":[
                {"type":"text", "text":"synthetic first\nsynthetic second"},
                {"type":"image", "mime_type":"image/png", "data":MEDIA}
            ]}
        ])
    );
    assert_eq!(prepared.diagnostics.missing_tool_results, 0);
    assert_eq!(prepared.diagnostics.orphan_tool_results, 0);
    assert!(
        prepared.function_names.is_empty(),
        "history is not a declaration"
    );
}

#[test]
fn missing_result_is_synthesized_after_the_parallel_call_batch() {
    let prepared = prepare(json!({"messages":[
        {"role":"assistant", "content":[
            {"type":"tool_use", "id":"synthetic_missing", "name":"synthetic_first", "input":{}},
            {"type":"tool_use", "id":"synthetic_present", "name":"synthetic_second", "input":{}}
        ]},
        {"role":"user", "content":[{"type":"tool_result", "tool_use_id":"synthetic_present", "content":"synthetic result"}]}
    ]}));
    assert_eq!(
        prepared.body["input"],
        json!([
            {"type":"function_call", "id":"synthetic_missing", "name":"synthetic_first", "arguments":{}},
            {"type":"function_call", "id":"synthetic_present", "name":"synthetic_second", "arguments":{}},
            {"type":"function_result", "call_id":"synthetic_missing", "name":"synthetic_first", "is_error":true, "result":"tool result unavailable"},
            {"type":"function_result", "call_id":"synthetic_present", "name":"synthetic_second", "is_error":false, "result":[{"type":"text", "text":"synthetic result"}]}
        ])
    );
    assert_eq!(prepared.diagnostics.missing_tool_results, 1);
}

#[test]
fn orphan_result_is_demoted_without_a_function_result() {
    let prepared = prepare(json!({"messages":[{"role":"user", "content":[
        {"type":"tool_result", "tool_use_id":"synthetic_orphan", "content":"synthetic orphan text"}
    ]}]}));
    assert_eq!(
        prepared.body["input"],
        json!([{"type":"user_input", "content":[{"type":"text", "text":"[Tool result from unknown tool] synthetic orphan text"}]}])
    );
    assert_eq!(prepared.diagnostics.orphan_tool_results, 1);
}

#[test]
fn parallel_results_stay_in_input_order_not_call_order() {
    let prepared = prepare(json!({"messages":[
        {"role":"assistant", "content":[
            {"type":"tool_use", "id":"synthetic_first", "name":"synthetic_first_tool", "input":{}},
            {"type":"tool_use", "id":"synthetic_second", "name":"synthetic_second_tool", "input":{}}
        ]},
        {"role":"user", "content":[
            {"type":"tool_result", "tool_use_id":"synthetic_second", "content":"synthetic second result"},
            {"type":"tool_result", "tool_use_id":"synthetic_first", "content":"synthetic first result"}
        ]}
    ]}));
    let steps = prepared.body["input"].as_array().expect("steps");
    assert_eq!(steps.len(), 4);
    assert_eq!(steps[0]["id"], "synthetic_first");
    assert_eq!(steps[1]["id"], "synthetic_second");
    assert_eq!(steps[2]["call_id"], "synthetic_second");
    assert_eq!(steps[3]["call_id"], "synthetic_first");
}

#[test]
fn thought_replays_in_place_with_unknown_fields_and_summary_elements_intact() {
    let step = json!({"type":"thought", "signature":"synthetic_signature", "synthetic_extension":{"synthetic_value":1}, "summary":[
        {"type":"synthetic_modality", "synthetic_data":[true,null]},
        {"type":"text", "text":"synthetic thought"}
    ]});
    let prepared = prepare(json!({"messages":[
        {"role":"assistant", "content":[
            {"type":"text", "text":"synthetic before"},
            thought(&step, MODEL, "[synthetic_modality summary]synthetic thought"),
            {"type":"tool_use", "id":"synthetic_call", "name":"synthetic_tool", "input":{}}
        ]},
        {"role":"user", "content":[{"type":"tool_result", "tool_use_id":"synthetic_call", "content":"synthetic result"}]}
    ]}));
    let steps = prepared.body["input"].as_array().expect("steps");
    assert_eq!(steps[0]["type"], "model_output");
    assert_eq!(steps[1], step);
    assert_eq!(steps[2]["type"], "function_call");
    assert_eq!(steps[3]["type"], "function_result");
    assert_eq!(prepared.diagnostics, RequestDiagnostics::default());
}

#[test]
fn edited_thinking_text_cannot_modify_the_enveloped_step() {
    let step = json!({"type":"thought", "signature":"synthetic_signature", "summary":[]});
    let prepared = prepare(
        json!({"messages":[{"role":"assistant","content":[thought(&step, MODEL, "synthetic edit")]}]}),
    );
    assert_eq!(prepared.body["input"], json!([step]));
    assert_eq!(prepared.diagnostics.thinking_text_mismatches, 1);
}

#[test]
fn remembered_thought_from_another_model_is_preserved_and_counted() {
    let step = json!({"type":"thought", "signature":"synthetic_signature"});
    let prepared = prepare(
        json!({"messages":[{"role":"assistant","content":[thought(&step, "synthetic_previous_model", "")]}]}),
    );
    assert_eq!(prepared.body["input"], json!([step]));
    assert_eq!(prepared.diagnostics.cross_model_thoughts, 1);
    assert_eq!(prepared.diagnostics.thinking_text_mismatches, 0);
}

#[test]
fn foreign_signatures_and_redacted_blocks_are_dropped_without_decoding() {
    let step = json!({"type":"thought", "signature":"synthetic_signature"});
    let signature =
        encode_envelope(MODEL, &step, settings().max_thought_bytes).expect("synthetic sig");
    let foreign = [
        "ccp:gemini:v1:",
        "ccp:google-ai:v1:",
        "ccp:google-ai:v2:",
        "ccp:antigravity:v1:",
        "ccp:vertex:v1:",
        "ccp:gemini:v3:",
        "ccp:geminiish:v2:",
        "ccp:synthetic:v2:",
        "synthetic_anthropic_",
    ];
    let mut blocks: Vec<_> = foreign.into_iter().map(|prefix| json!({
        "type":"thinking", "thinking":"synthetic foreign", "signature":signature.replacen(ENVELOPE_PREFIX, prefix, 1)
    })).collect();
    blocks.push(json!({"type":"thinking", "thinking":"synthetic unsigned"}));
    blocks.push(json!({"type":"redacted_thinking", "data":signature}));
    blocks.push(json!({"type":"text", "text":"synthetic retained"}));
    let prepared = prepare(json!({"messages":[{"role":"assistant","content":blocks}]}));
    assert_eq!(
        prepared.body["input"],
        json!([{"type":"model_output", "content":[{"type":"text", "text":"synthetic retained"}]}])
    );
    assert_eq!(
        prepared.diagnostics.foreign_thinking_dropped,
        foreign.len() + 2
    );
}

#[test]
fn invalid_owned_envelope_aborts_without_including_thought_or_signature_in_error() {
    let config = settings();
    let sign = |signature| {
        encode_envelope(
            MODEL,
            &json!({"type":"thought", "signature":signature}),
            config.max_thought_bytes,
        )
        .expect("synthetic envelope")
    };
    let first = sign("synthetic_signature");
    let second = sign("synthetic_different_signature");
    let (payload, _) = first.split_once('.').expect("separator");
    let (_, checksum) = second.split_once('.').expect("separator");
    let bad_checksum = format!("{payload}.{checksum}");
    for (signature, reason) in [
        (bad_checksum.as_str(), EnvelopeError::ChecksumMismatch),
        (payload, EnvelopeError::MissingSeparator),
    ] {
        let req = request(json!({"messages":[{"role":"assistant","content":[
            {"type":"thinking", "thinking":"synthetic_private_thought", "signature":signature}
        ]}]}));
        let err = prepare_request(&req, &config, MODEL)
            .err()
            .expect("invalid own envelope");
        assert_eq!(err, RequestError::EnvelopeRejected(reason));
        assert!(err.to_string().contains(reason.reason()));
        assert!(!err.to_string().contains("synthetic_private_thought"));
        assert!(!format!("{err:?}").contains(signature));
    }
}

#[test]
fn non_thought_owned_envelopes_are_rejected_without_payload_in_errors() {
    for step in [
        json!({"type":"function_call", "private":"synthetic_secret"}),
        json!({"type":"model_output", "private":"synthetic_secret"}),
        json!({"private":"synthetic_secret"}),
    ] {
        let block = thought(&step, MODEL, "synthetic_private_thought");
        let signature = block["signature"].as_str().expect("signature").to_owned();
        let req = request(json!({"messages":[{"role":"assistant","content":[
            block, {"type":"tool_use", "id":"call", "name":"tool", "input":{}}
        ]}]}));
        let error = prepare_request(&req, &settings(), MODEL)
            .err()
            .expect("invalid step");
        assert_eq!(
            error,
            RequestError::EnvelopeRejected(EnvelopeError::InvalidStep)
        );
        for rendered in [error.to_string(), format!("{error:?}")] {
            assert!(rendered.contains("invalid_step"));
            for private in [
                "synthetic_secret",
                "synthetic_private_thought",
                signature.as_str(),
                "function_call",
                "model_output",
            ] {
                assert!(!rendered.contains(private));
            }
        }
    }
}

#[test]
fn request_error_debug_omits_details_while_display_preserves_escaped_text() {
    let req = request(json!({"output_config":{"format":{"type":"synthetic\nprivate"}}}));
    let error = prepare_request(&req, &settings(), MODEL)
        .err()
        .expect("invalid format");
    assert!(error.to_string().contains(r#""synthetic\nprivate""#));
    assert_eq!(format!("{error:?}"), "InvalidRequestDetail");
    assert_eq!(
        format!("{:?}", RequestError::InvalidRequest("static")),
        "InvalidRequest"
    );
    assert_eq!(
        format!(
            "{:?}",
            RequestError::EnvelopeRejected(EnvelopeError::InvalidStep)
        ),
        "EnvelopeRejected(invalid_step)"
    );
}

#[test]
fn owned_envelope_over_configured_cap_is_rejected() {
    let step = json!({"type":"thought", "signature":"synthetic_signature"});
    let block = thought(&step, MODEL, "");
    let req = request(json!({"messages":[{"role":"assistant","content":[block]}]}));
    let config = ResolvedGeminiConfig {
        max_thought_bytes: block["signature"].as_str().expect("signature").len() - 1,
        ..settings()
    };
    assert_eq!(
        prepare_request(&req, &config, MODEL).err(),
        Some(RequestError::EnvelopeRejected(EnvelopeError::TooLarge))
    );
}

fn conversation_without_preceding_thought() -> MessagesRequest {
    let step = json!({"type":"thought", "signature":"synthetic_late_signature"});
    request(json!({"messages":[
        {"role":"assistant","content":[
            {"type":"tool_use","id":"synthetic_early","name":"synthetic_tool","input":{"synthetic_arg":1}},
            thought(&step, MODEL, ""),
            {"type":"tool_use","id":"synthetic_late","name":"synthetic_other_tool","input":{}}
        ]},
        {"role":"user","content":[
            {"type":"tool_result","tool_use_id":"synthetic_early","content":"synthetic early result"},
            {"type":"tool_result","tool_use_id":"synthetic_late","content":"synthetic late result"}
        ]}
    ]}))
}

#[test]
fn default_missing_thought_policy_sends_calls_and_results_without_sentinel() {
    let req = conversation_without_preceding_thought();
    let prepared = prepare_request(&req, &settings(), MODEL).expect("missing thought allowed");
    assert_eq!(
        prepared.diagnostics.missing_thought,
        Some(MissingThoughtPolicy::SendAsIs)
    );
    let steps = prepared.body["input"].as_array().expect("steps");
    assert_eq!(
        steps
            .iter()
            .map(|step| step["type"].as_str().expect("type"))
            .collect::<Vec<_>>(),
        [
            "function_call",
            "thought",
            "function_call",
            "function_result",
            "function_result"
        ]
    );
    assert!(steps[0].get("signature").is_none());
    assert!(steps[2].get("signature").is_none());
}

#[test]
fn alternate_missing_thought_policy_downgrades_every_call_in_its_turn_and_only_matching_results() {
    let mut req = conversation_without_preceding_thought();
    let step = json!({"type":"thought", "signature":"synthetic_preceding_signature"});
    req.messages.extend(request(json!({"messages":[
        {"role":"assistant","content":[
            thought(&step, MODEL, ""),
            {"type":"tool_use","id":"synthetic_signed","name":"synthetic_tool","input":{}}
        ]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"synthetic_signed","content":"synthetic signed result"}]}
    ]})).messages);
    let prepared = prepare_with_policy(
        &req,
        &settings(),
        MODEL,
        MissingThoughtPolicy::DowngradeToText,
    )
    .expect("downgrade succeeds");
    assert_eq!(
        prepared.diagnostics.missing_thought,
        Some(MissingThoughtPolicy::DowngradeToText)
    );
    assert_eq!(prepared.diagnostics.orphan_tool_results, 0);
    let steps = prepared.body["input"].as_array().expect("steps");
    assert_eq!(
        steps
            .iter()
            .map(|step| step["type"].as_str().expect("type"))
            .collect::<Vec<_>>(),
        [
            "model_output",
            "thought",
            "model_output",
            "user_input",
            "user_input",
            "thought",
            "function_call",
            "function_result"
        ]
    );
    assert_eq!(
        steps[0]["content"][0]["text"],
        "[Tool call synthetic_tool: {\"synthetic_arg\":1}]"
    );
    assert_eq!(
        steps[3]["content"][0]["text"],
        "[Tool result from synthetic_tool] synthetic early result"
    );
    assert_eq!(
        steps[4]["content"][0]["text"],
        "[Tool result from synthetic_other_tool] synthetic late result"
    );
    assert_eq!(steps[7]["name"], "synthetic_tool");
}

#[test]
fn effort_names_map_and_override_budget() {
    for (effort, level) in [
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        ("max", "xhigh"),
        ("xhigh", "xhigh"),
    ] {
        let prepared = prepare(
            json!({"output_config":{"effort":effort}, "thinking":{"type":"enabled", "budget_tokens":4096}}),
        );
        assert_eq!(
            prepared.body["generation_config"]["thinking_level"], level,
            "{effort}"
        );
        assert_eq!(
            prepared.body["generation_config"]["thinking_summaries"],
            "auto"
        );
    }
}

#[test]
fn thinking_budget_boundaries_map_without_effort() {
    for (budget, level) in [
        (4_095, "low"),
        (4_096, "medium"),
        (16_383, "medium"),
        (16_384, "high"),
        (32_767, "high"),
        (32_768, "xhigh"),
        (96_000, "xhigh"),
    ] {
        let prepared = prepare(json!({"thinking":{"type":"enabled", "budget_tokens":budget}}));
        assert_eq!(
            prepared.body["generation_config"]["thinking_level"], level,
            "{budget}"
        );
        assert_eq!(
            prepared.body["generation_config"]["thinking_summaries"],
            "auto"
        );
    }
}

#[test]
fn disabled_thinking_requests_low_with_no_summaries() {
    let prepared =
        prepare(json!({"thinking":{"type":"disabled"}, "output_config":{"effort":"max"}}));
    let config = &prepared.body["generation_config"];
    assert_eq!(config["thinking_level"], "low");
    assert_eq!(config["thinking_summaries"], "none");
}

#[test]
fn explicit_adaptive_thinking_uses_default_level_with_summaries() {
    let prepared = prepare(json!({"thinking":{"type":"adaptive"}}));
    let config = &prepared.body["generation_config"];
    assert!(config.get("thinking_level").is_none());
    assert_eq!(config["thinking_summaries"], "auto");
}

#[test]
fn absent_thinking_configuration_uses_model_defaults() {
    let prepared = prepare(json!({}));
    let config = &prepared.body["generation_config"];
    assert!(config.get("thinking_level").is_none());
    assert!(config.get("thinking_summaries").is_none());
}

#[test]
fn translator_clamps_effort_and_budget_using_resolved_model() {
    for body in [
        json!({"output_config":{"effort":"max"}}),
        json!({"thinking":{"type":"enabled", "budget_tokens":32768}}),
    ] {
        let req = request(body);
        for (model, level) in [
            ("gemini-4-carbon", "high"),
            ("gemini-4-argon", "high"),
            ("gemini-4-hydrogen", "xhigh"),
            (MODEL, "xhigh"),
            ("synthetic_unlisted", "xhigh"),
        ] {
            let prepared = prepare_request(&req, &settings(), model).expect("valid request");
            assert_eq!(
                prepared.body["generation_config"]["thinking_level"], level,
                "{model}"
            );
        }
    }
}

#[test]
fn output_limit_uses_upstream_mode_not_client_stream_setting() {
    for (model, buffered_limit) in [
        ("gemini-4-argon", 32_768),
        ("gemini-4-carbon", 32_768),
        ("gemini-4-hydrogen", 65_536),
        (MODEL, 65_536),
        ("synthetic_unlisted", 65_536),
    ] {
        for (stream, limit) in [(false, buffered_limit), (true, 65_536)] {
            let config = ResolvedGeminiConfig {
                upstream_streaming: stream,
                ..settings()
            };
            let req = request(json!({"max_tokens":120_000, "stream":!stream}));
            let prepared = prepare_request(&req, &config, model).expect("valid request");
            assert_eq!(
                prepared.body["generation_config"]["max_output_tokens"], limit,
                "{model}: {stream}"
            );
            assert_eq!(prepared.body["stream"], stream);
            assert_eq!(prepared.upstream_streaming, stream);
        }
    }
    assert_eq!(
        prepare(json!({"max_tokens":123})).body["generation_config"]["max_output_tokens"],
        123
    );
}

#[test]
fn schema_passes_unchanged_and_only_actual_declarations_are_exposed() {
    let schema = json!({"type":"object", "additionalProperties":false, "properties":{"synthetic": {"$ref":"#/$defs/synthetic"}}, "$defs":{"synthetic":{"type":"string","minLength":2}}});
    let prepared = prepare(json!({"tools":[
        {"type":"advisor_20260301", "name":"synthetic_advisor"},
        {"type":"custom", "name":"synthetic_tool", "description":"synthetic description", "input_schema":schema}
    ]}));
    assert_eq!(
        prepared.body["tools"],
        json!([{"type":"function", "name":"synthetic_tool", "description":"synthetic description", "parameters":schema}])
    );
    assert_eq!(
        prepared.function_names,
        HashSet::from(["synthetic_tool".to_owned()])
    );
}

#[test]
fn schema_recovery_moves_nested_constraints_but_not_property_names_or_literal_values() {
    let req = request(
        json!({"tools":[{"name":"synthetic_tool", "description":"synthetic description", "input_schema":{
            "type":"object", "additionalProperties":false, "properties":{
                "synthetic/~property":{"allOf":[{"type":"string", "minLength":2}]},
                "minLength":{"type":"object", "default":{"minLength":"synthetic literal"}}
            }, "$defs":{"synthetic":{"type":"string", "minLength":3}}
        }}]}),
    );
    let config = ResolvedGeminiConfig {
        drop_schema_keywords: vec!["additionalProperties".to_owned(), "minLength".to_owned()],
        ..settings()
    };
    let prepared = prepare_request(&req, &config, MODEL).expect("valid request");
    let tool = &prepared.body["tools"][0];
    assert_eq!(
        tool["parameters"],
        json!({"type":"object", "properties":{
        "synthetic/~property":{"allOf":[{"type":"string"}]},
        "minLength":{"type":"object", "default":{"minLength":"synthetic literal"}}
    }, "$defs":{"synthetic":{"type":"string"}}})
    );
    let description = tool["description"].as_str().expect("description");
    assert!(description.starts_with("synthetic description\n\n"));
    for note in [
        "/additionalProperties: false",
        "/properties/synthetic~1~0property/allOf/0/minLength: 2",
        "/$defs/synthetic/minLength: 3",
    ] {
        assert!(description.contains(note), "{description}");
    }
}

fn schema_note_tool(schema: Value) -> Value {
    let req = request(
        json!({"tools":[{"name":"synthetic_tool", "description":"synthetic description", "input_schema":schema}]}),
    );
    let config = ResolvedGeminiConfig {
        drop_schema_keywords: vec!["pattern".to_owned()],
        ..settings()
    };
    prepare_request(&req, &config, MODEL)
        .expect("valid request")
        .body["tools"][0]
        .clone()
}

#[test]
fn short_schema_note_is_unchanged_and_keyword_is_removed() {
    let tool = schema_note_tool(json!({"type":"string", "pattern":"abc"}));
    assert_eq!(tool["parameters"], json!({"type":"string"}));
    assert_eq!(
        tool["description"],
        "synthetic description\n\nJSON Schema constraints removed for compatibility:\n/pattern: \"abc\""
    );
}

#[test]
fn long_schema_value_is_cut_at_character_boundary_and_reports_full_bytes() {
    let value = "日".repeat(1000);
    let tool = schema_note_tool(json!({"type":"string", "pattern":value}));
    assert_eq!(tool["parameters"], json!({"type":"string"}));
    let description = tool["description"].as_str().expect("description");
    let line = description.lines().last().expect("constraint");
    let full = format!("/pattern: {}", json!(value));
    let suffix = format!(" ... ({} bytes)", full.len());
    let prefix = line.strip_suffix(&suffix).expect("full byte count");
    assert!(full.starts_with(prefix));
    assert!(line.len() <= 256);
    assert!(line.len() > 252);
}

#[test]
fn schema_note_cap_counts_omitted_constraints_and_removes_every_keyword() {
    let properties: Map<String, Value> = (0..100)
        .map(|index| {
            (
                format!("item{index:03}"),
                json!({"type":"string", "pattern":"x"}),
            )
        })
        .collect();
    let tool = schema_note_tool(json!({"type":"object", "properties":properties}));
    let result = tool["parameters"]["properties"]
        .as_object()
        .expect("properties");
    assert_eq!(result.len(), 100);
    assert!(
        result
            .values()
            .all(|property| property.get("pattern").is_none())
    );
    let description = tool["description"].as_str().expect("description");
    let note = description
        .split_once("JSON Schema constraints removed for compatibility:")
        .expect("heading")
        .1;
    assert!(note.len() <= 2048);
    let lines: Vec<_> = note.lines().filter(|line| !line.is_empty()).collect();
    let omitted = lines
        .last()
        .expect("summary")
        .strip_suffix(" constraints omitted")
        .expect("summary suffix")
        .parse::<usize>()
        .expect("count");
    assert_eq!(omitted + lines.len() - 1, 100);
    assert!(omitted > 0);
}

#[test]
fn long_schema_pointer_is_cut_and_keyword_is_removed() {
    let name = "日".repeat(120);
    let tool = schema_note_tool(json!({"properties":{name.clone():{"pattern":"short"}}}));
    assert_eq!(tool["parameters"]["properties"][&name], json!({}));
    let line = tool["description"]
        .as_str()
        .expect("description")
        .lines()
        .last()
        .expect("constraint");
    let full = format!("/properties/{name}/pattern: \"short\"");
    let suffix = format!(" ... ({} bytes)", full.len());
    let prefix = line.strip_suffix(&suffix).expect("full byte count");
    assert!(full.starts_with(prefix));
    assert!(line.len() <= 256);
}

#[test]
fn bounded_identifier_handles_empty_controls_unicode_and_truncation() {
    assert_eq!(bounded_identifier(""), r#""""#);
    assert_eq!(
        bounded_identifier("synthetic\n\t\u{1b}"),
        r#""synthetic\n\t\u{1b}""#
    );
    assert_eq!(
        bounded_identifier("synthetic日本"),
        r#""synthetic\u{65e5}\u{672c}""#
    );
    let name = "a".repeat(300);
    assert_eq!(
        bounded_identifier(&name),
        format!("\"{}...\"", "a".repeat(59))
    );
    let name = format!("{}日suffix", "a".repeat(58));
    assert_eq!(
        bounded_identifier(&name),
        format!("\"{}...\"", "a".repeat(58))
    );
    assert_eq!(
        bounded_identifier(&"a".repeat(62)),
        format!("\"{}\"", "a".repeat(62))
    );
}

#[test]
fn invalid_function_names_are_quoted_escaped_bounded_and_explain_the_rule() {
    let too_long = format!("{}private_tail", "synthetic".repeat(32));
    assert_eq!(too_long.len(), 300);
    let rendered_long = format!("\"{}synth...\"", "synthetic".repeat(6));
    for (name, expected) in [
        ("9synthetic", r#""9synthetic""#),
        ("synthetic\ntool\t\u{1b}", r#""synthetic\ntool\t\u{1b}""#),
        (too_long.as_str(), rendered_long.as_str()),
    ] {
        let req = request(
            json!({"tools":[{"name":name,"description":"synthetic_private_description","input_schema":{"const":"synthetic_private_schema"}}]}),
        );
        let error = prepare_request(&req, &settings(), MODEL)
            .err()
            .expect("invalid tool name");
        let RequestError::InvalidRequestDetail(message) = error else {
            panic!("expected invalid identifier detail, got {error}");
        };
        let rendered = message
            .strip_prefix("Invalid tool name ")
            .and_then(|s| s.split_once(": start"))
            .expect("identifier and rule")
            .0;
        assert_eq!(rendered, expected);
        assert!(rendered.chars().count() <= 64);
        assert!(message.contains("128 characters"));
        assert!(!message.contains("synthetic_private"));
        assert!(!message.contains("private_tail"));
    }
    let valid = format!("synthetic_.:-{}", "a".repeat(115));
    assert_eq!(valid.len(), 128);
    assert!(
        prepare(json!({"tools":[{"name":valid}]}))
            .function_names
            .contains(&valid)
    );
}

#[test]
fn server_tools_are_rejected_without_echoing_the_tool_payload() {
    let req = request(
        json!({"tools":[{"type":"web_search_20250305", "name":"synthetic_search", "description":"synthetic_private_description"}]}),
    );
    let error = prepare_request(&req, &settings(), MODEL)
        .err()
        .expect("unsupported server tool");
    assert!(matches!(error, RequestError::InvalidRequest(_)));
    assert!(!error.to_string().contains("synthetic"));
}

#[test]
fn schema_keyword_recovery_does_not_change_the_response_schema() {
    let schema = json!({"type":"object","additionalProperties":false});
    let req = request(
        json!({"output_config":{"effort":"low","format":{"type":"json_schema","schema":schema}},"tools":[{"name":"synthetic_tool","input_schema":schema}]}),
    );
    for api_version in [ApiVersion::V1, ApiVersion::V1Beta] {
        let config = ResolvedGeminiConfig {
            api_version,
            drop_schema_keywords: vec!["additionalProperties".to_owned()],
            ..settings()
        };
        let prepared = prepare_request(&req, &config, MODEL).expect("structured output request");
        assert_eq!(
            prepared.body["response_format"],
            json!({"type":"text", "mime_type":"application/json", "schema":schema})
        );
        assert_eq!(
            prepared.body["tools"][0]["parameters"],
            json!({"type":"object"})
        );
    }
    assert!(
        prepare(json!({"output_config":{"effort":"low"}}))
            .body
            .get("response_format")
            .is_none()
    );
}

#[test]
fn unsupported_output_format_is_named_even_without_a_schema() {
    let req = request(
        json!({"output_config":{"format":{"type":"synthetic\nformat","data":"synthetic_private_format_data"}}}),
    );
    let error = prepare_request(&req, &settings(), MODEL)
        .err()
        .expect("unsupported output format");
    assert!(matches!(error, RequestError::InvalidRequestDetail(_)));
    assert!(error.to_string().contains(r#""synthetic\nformat""#));
    assert!(!error.to_string().contains("synthetic_private_format_data"));
}

#[test]
fn unsupported_output_format_with_schema_is_rejected() {
    let req = request(json!({"output_config":{"format":{
        "type":"synthetic\nformat", "schema":{"type":"object"}
    }}}));
    let error = prepare_request(&req, &settings(), MODEL)
        .err()
        .expect("unsupported output format must not produce a request body");
    assert!(matches!(error, RequestError::InvalidRequestDetail(_)));
    assert_eq!(
        error.to_string(),
        r#"Unsupported output_config.format.type "synthetic\nformat"; expected json_schema"#
    );
}

#[test]
fn tool_choice_uses_generation_config_and_the_documented_forms() {
    for (choice, expected) in [
        (json!({"type":"auto"}), json!("auto")),
        (json!({"type":"any"}), json!("any")),
        (json!({"type":"none"}), json!("none")),
        (
            json!({"type":"tool", "name":"synthetic_tool"}),
            json!({"allowed_tools":{"mode":"any", "tools":["synthetic_tool"]}}),
        ),
    ] {
        let prepared = prepare(json!({"tools":[{"name":"synthetic_tool"}], "tool_choice":choice}));
        assert_eq!(prepared.body["generation_config"]["tool_choice"], expected);
        assert!(prepared.body.get("tool_choice").is_none());
    }
    let advisor_only =
        prepare(json!({"tools":[{"type":"advisor_20260301"}], "tool_choice":{"type":"auto"}}));
    assert!(advisor_only.body.get("tools").is_none());
    assert!(
        advisor_only.body["generation_config"]
            .get("tool_choice")
            .is_none()
    );
}

#[test]
fn tool_choice_rejects_undeclared_tools_and_names_the_offender_safely() {
    let req = request(
        json!({"tools":[{"name":"synthetic_declared"}],"tool_choice":{"type":"tool","name":"synthetic\nmissing"}}),
    );
    let error = prepare_request(&req, &settings(), MODEL)
        .err()
        .expect("undeclared tool rejected");
    assert!(matches!(error, RequestError::InvalidRequestDetail(_)));
    assert_eq!(
        error.to_string(),
        r#"tool_choice names undeclared tool "synthetic\nmissing"; use a name declared in tools"#
    );
}

#[test]
fn unsupported_anthropic_fields_are_dropped_but_stop_sequences_are_sent() {
    let prepared = prepare(json!({
        "temperature":0.7, "top_p":0.8, "top_k":3, "metadata":{"user_id":"synthetic_user"},
        "service_tier":"synthetic_tier", "container":"synthetic_container", "mcp_servers":["synthetic_server"],
        "tools":[{"name":"synthetic_tool"}], "tool_choice":{"type":"auto", "disable_parallel_tool_use":true},
        "stop_sequences":["synthetic stop", "synthetic end"]
    }));
    assert_eq!(
        prepared.body["generation_config"],
        json!({"max_output_tokens":32_000, "tool_choice":"auto", "stop_sequences":["synthetic stop", "synthetic end"]})
    );
    assert_eq!(
        prepared.diagnostics.dropped_fields,
        [
            "metadata",
            "service_tier",
            "container",
            "mcp_servers",
            "disable_parallel_tool_use"
        ]
    );
    for key in [
        "temperature",
        "top_p",
        "top_k",
        "metadata",
        "service_tier",
        "container",
        "mcp_servers",
        "disable_parallel_tool_use",
    ] {
        assert!(prepared.body.get(key).is_none(), "{key}");
    }
}

#[test]
fn bare_upstream_model_after_prefix_and_context_suffix_resolution() {
    let registry = crate::registry::Registry::new(crate::config::AliasProvider::Codex);
    for (name, expected) in [
        ("gemini/gemini-4-neon", MODEL),
        ("gemini/gemini-4-neon[1m]", MODEL),
        ("gemini/gemini-4-argon", "gemini-4-argon"),
    ] {
        assert_eq!(
            registry
                .provider_for_model(name, None)
                .expect("provider")
                .name(),
            "gemini"
        );
        let req = request(json!({"model":name}));
        let normalized = normalize_incoming_model(req.model.as_deref().expect("requested model"));
        let resolved = model_id(&normalized).expect("valid Gemini API model route");
        let prepared = prepare_request(&req, &settings(), resolved).expect("valid request");
        assert_eq!(prepared.body["model"], expected);
        assert_eq!(prepared.upstream_model, expected);
    }
}

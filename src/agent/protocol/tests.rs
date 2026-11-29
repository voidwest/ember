//! Protocol golden-string and parse-behavior pins.

use super::*;

fn weather_schema() -> ToolSchema {
    use crate::agent::schema::{JsonType, ParamSchema, ToolEffect};
    ToolSchema::new("get_weather", "fixture temperature for a city")
        .param(ParamSchema::new("city", JsonType::String).required())
        .effect(ToolEffect::ReadOnly)
}

#[test]
fn qwen_render_and_parse() {
    let p = Qwen25ToolProtocol::default();
    let expected_sys = "<|im_start|>system\nYou are a helpful assistant with access to the following tools. When you need information from a tool, call it instead of guessing.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"description\":\"fixture temperature for a city\",\"name\":\"get_weather\",\"parameters\":{\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"],\"type\":\"object\"}}\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name-in-string>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n";
    assert_eq!(
        p.render_system_message(None, &[weather_schema()]),
        expected_sys
    );
    assert_eq!(
        p.render_user_message("Hello"),
        "<|im_start|>user\nHello<|im_end|>\n"
    );
    assert_eq!(p.render_assistant_prefix(), "<|im_start|>assistant\n");
    assert_eq!(p.render_assistant_suffix(), "<|im_end|>");
    let msg = ToolResultMessage::from_text("get_weather", true, "41 C");
    assert_eq!(
        p.render_tool_result_message(&msg),
        "<|im_start|>user\n<tool_response>\n{\"content\":\"41 C\",\"name\":\"get_weather\"}\n</tool_response><|im_end|>\n"
    );

    let multi = "<tool_call>\n{\"name\": \"a\", \"arguments\": {\"x\": 1}}\n</tool_call>\n<tool_call>\n{\"name\": \"b\", \"arguments\": {}}\n</tool_call>";
    let AssistantAction::ToolCalls(calls) = p.parse_assistant_output(multi) else {
        panic!("expected calls")
    };
    assert_eq!(
        (calls.len(), calls[0].name.as_str(), calls[1].name.as_str()),
        (2, "a", "b")
    );
    assert!(matches!(
        p.parse_assistant_output("<tool_call>\n{\"name\": </tool_call>"),
        AssistantAction::MalformedToolCall { .. }
    ));
    assert!(matches!(
        p.parse_assistant_output("<tool_call>\n{\"name\": \"x\", \"arguments\": {}}"),
        AssistantAction::ToolCalls(_)
    ));
    assert_eq!(
        p.parse_assistant_output("  The temperature is 41 C. "),
        AssistantAction::FinalText("The temperature is 41 C.".into())
    );
}

#[test]
fn llama_render_and_parse() {
    let p = LlamaToolProtocol::default();
    let sys = p.render_system_message(None, &[weather_schema()]);
    assert!(sys.starts_with(
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nEnvironment: ipython"
    ));
    assert!(sys.contains("\"name\":\"get_weather\"") || sys.contains("\"name\": \"get_weather\""));
    assert!(sys.ends_with("<|eot_id|>"));
    assert_eq!(
        p.render_user_message("Hi"),
        "<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>"
    );
    assert_eq!(
        p.render_assistant_prefix(),
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    );
    assert_eq!(p.render_assistant_suffix(), "<|eot_id|>");
    let msg = ToolResultMessage::from_text("get_weather", false, "{\"error\":\"unknown city\"}");
    assert_eq!(
        p.render_tool_result_message(&msg),
        "<|start_header_id|>ipython<|end_header_id|>\n\n\"{\\\"error\\\":\\\"unknown city\\\"}\"<|eot_id|>"
    );

    assert_eq!(
        p.parse_assistant_output(
            "<|python_tag|>{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Riyadh\"}}"
        ),
        AssistantAction::ToolCalls(vec![RawToolCall::new(
            "get_weather",
            r#"{"city":"Riyadh"}"#
        )])
    );
    let AssistantAction::ToolCalls(calls) = p.parse_assistant_output(
        "Sure.\n{\"name\":\"lookup\",\"arguments\":{\"key\":\"alpha\"}}\nDone.",
    ) else {
        panic!("expected call")
    };
    assert_eq!(
        (calls[0].name.as_str(), calls[0].arguments_json.as_str()),
        ("lookup", r#"{"key":"alpha"}"#)
    );
    assert!(matches!(
        p.parse_assistant_output("<|python_tag|>oops no json"),
        AssistantAction::MalformedToolCall { .. }
    ));
    assert_eq!(
        p.parse_assistant_output("The value is 42."),
        AssistantAction::FinalText("The value is 42.".into())
    );
}

#[test]
fn generic_parse_and_scanner_helpers() {
    let g = EmberJsonToolProtocol::default();
    let AssistantAction::ToolCalls(c1) = g.parse_assistant_output(
        r#"{"type": "tool_call", "name": "lookup", "arguments": {"query": "alpha"}}"#,
    ) else {
        panic!()
    };
    assert_eq!(
        (c1[0].name.as_str(), c1[0].arguments_json.as_str()),
        ("lookup", r#"{"query":"alpha"}"#)
    );
    let AssistantAction::ToolCalls(c2) = g.parse_assistant_output(concat!(
        r#"Let me check. {"note": {"type": "tool_call"}} "#,
        r#"{"type":"tool_call","name":"calc","arguments":{"op":"add"}} done"#
    )) else {
        panic!()
    };
    assert_eq!(c2[0].name, "calc");
    let AssistantAction::ToolCalls(c3) = g.parse_assistant_output(
        r#"text {"a":"has } brace \" inside","type":"tool_call","name":"t","arguments":{}} tail"#,
    ) else {
        panic!()
    };
    assert_eq!(c3[0].name, "t");

    for bad in [
        r#"{"name": 5, "arguments": {}}"#,
        r#"{"arguments": {"a": 1}}"#,
        r#"{"name": "t", "arguments": [1]}"#,
    ] {
        assert!(extract_call_fields(&serde_json::from_str(bad).unwrap()).is_err());
    }
    assert_eq!(find_balanced_json_object("{not closed", 0), None);
    assert_eq!(find_balanced_json_object("no braces", 0), None);
    assert_eq!(
        find_balanced_json_object("pre {\"a\": 1} post", 0),
        Some((4, 12))
    );
}

#[test]
fn render_paths_use_canonical_serialization_only() {
    let source = include_str!("../protocol.rs");
    let offenders: Vec<usize> = source
        .lines()
        .enumerate()
        .filter(|(_, l)| {
            l.contains("serde_json::to_string")
                || l.contains("serde_json::to_string_pretty")
                || l.contains("serde_json::to_vec")
        })
        .map(|(i, _)| i + 1)
        .collect();
    assert!(
        offenders.is_empty(),
        "non-canonical serialization at lines {offenders:?}"
    );
}

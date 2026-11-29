//! Consolidated contract tests: architecture dispatch, infertrace schema,
//! inspect/diff/plan reports, parallel op bit-exactness, and CLI exit codes.

use crate::gguf::{build_gguf, kv_string, tiny_llama_gguf, TensorSpec};
use ember::diff_outcome::evaluate_diff;
use ember::inspect::{inspect_path, inspect_plan, FileKind};
use ember::loader::{resolve_generation_architecture, GgufLoader, GgufValue};
use ember::support::{engine_family_for, resolve_engine_family, ArchitectureError, EngineFamily};
use ember::tensor::CpuTensor;
use ember::trace::{
    parse_infertrace_document, InferTraceDocument, InferTraceError, TraceReport, TRACE_SCHEMA,
    TRACE_SCHEMA_MAJOR,
};
use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

fn loader_with_value(value: Option<GgufValue>) -> GgufLoader {
    GgufLoader {
        metadata: value
            .map(|v| ("general.architecture".to_string(), v))
            .into_iter()
            .collect(),
        tensors: HashMap::new(),
        k_strategy: ember::quant_k::KStrategy::Auto,
        k_decisions: HashMap::new(),
        tensor_meta: HashMap::new(),
    }
}

#[test]
fn architecture_dispatch_mapping_and_conflicts() {
    let declared = [
        ("gpt2", EngineFamily::Gpt2, "gpt2"),
        ("llama", EngineFamily::Llama, "llama"),
        ("qwen2", EngineFamily::Qwen3, "qwen3"),
        ("qwen3", EngineFamily::Qwen3, "qwen3"),
        ("gemma3", EngineFamily::Gemma4, "gemma4"),
        ("gemma4", EngineFamily::Gemma4, "gemma4"),
    ];
    for (name, family, engine) in declared {
        assert_eq!(engine_family_for(name).unwrap(), family);
        assert_eq!(EngineFamily::from_alias(name), Some(family));
        assert_eq!(EngineFamily::from_alias(family.label()), Some(family));
        let loader = loader_with_value(Some(GgufValue::Str(name.into())));
        assert_eq!(resolve_engine_family(&loader).unwrap(), (family, name));
        assert_eq!(
            resolve_generation_architecture("auto", &loader).unwrap(),
            engine
        );
        assert!(resolve_generation_architecture(family.label(), &loader).is_ok());
        for (_, other, _) in declared {
            if other != family {
                assert!(resolve_generation_architecture(other.label(), &loader).is_err());
            }
        }
    }
}

#[test]
fn invalid_architectures_fail_closed() {
    let missing = loader_with_value(None);
    assert_eq!(
        resolve_engine_family(&missing).unwrap_err(),
        ArchitectureError::Missing
    );
    assert!(resolve_generation_architecture("auto", &missing).is_err());

    let non_str = loader_with_value(Some(GgufValue::U32(7)));
    assert_eq!(
        resolve_engine_family(&non_str).unwrap_err(),
        ArchitectureError::NotAString
    );
    assert!(resolve_generation_architecture("auto", &non_str).is_err());

    for bogus in ["phi3", "llamma", "llama2", "mixtral", "", "LLAMA", "qwen4"] {
        assert_eq!(
            engine_family_for(bogus).unwrap_err(),
            ArchitectureError::Unsupported(bogus.into())
        );
        assert_eq!(EngineFamily::from_alias(bogus), None);
        let loader = loader_with_value(Some(GgufValue::Str(bogus.into())));
        assert!(resolve_generation_architecture("auto", &loader).is_err());
    }

    assert!(ArchitectureError::Missing
        .to_string()
        .contains("general.architecture"));
    assert!(ArchitectureError::NotAString
        .to_string()
        .contains("must be a string"));
    let msg = ArchitectureError::Unsupported("phi3".into()).to_string();
    assert!(msg.contains("phi3") && msg.contains("qwen2"));
}

#[test]
fn infertrace_schema_roundtrip_and_rejection() {
    let rep = |phase: &str| TraceReport {
        phase: phase.into(),
        token_index: 0,
        events: Vec::new(),
        total_duration_ns: 1234,
        run_metadata: None,
    };
    let doc = InferTraceDocument::new(Some(rep("prefill")), Some(rep("decode")));
    assert_eq!(
        (doc.schema.as_str(), doc.schema_version),
        (TRACE_SCHEMA, TRACE_SCHEMA_MAJOR)
    );
    let back = parse_infertrace_document(&serde_json::to_string(&doc).unwrap()).unwrap();
    assert_eq!(back.decode.unwrap().total_duration_ns, 1234);

    // Forward-compatible additive fields accepted
    let additive = format!(
        r#"{{"schema":"{TRACE_SCHEMA}","schema_version":1,"prefill":null,"decode":null,"future":[1,2]}}"#
    );
    assert_eq!(
        parse_infertrace_document(&additive).unwrap().schema,
        TRACE_SCHEMA
    );

    // Legacy unnamed, non-string, unknown major, and malformed JSON rejected
    assert!(matches!(
        parse_infertrace_document(r#"{"schema_version":1,"prefill":null,"decode":null}"#),
        Err(InferTraceError::MissingSchema { .. })
    ));
    assert!(matches!(
        parse_infertrace_document(r#"{"schema":1,"schema_version":1}"#),
        Err(InferTraceError::MissingSchema { .. })
    ));
    for bad in ["ember.infertrace.v2", "ember.agent.trace.v1"] {
        let raw = format!(r#"{{"schema":"{bad}","schema_version":1}}"#);
        assert!(matches!(
            parse_infertrace_document(&raw),
            Err(InferTraceError::UnsupportedSchema { .. })
        ));
    }
    for bad in ["", "not json", "{", "[]", "null"] {
        assert!(parse_infertrace_document(bad).is_err());
    }
}

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "ember-suite-contracts-{}-{}-{name}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
    ))
}

#[test]
fn inspect_gguf_diff_and_plan_reports() {
    // Full tensor inventory + sha256 + unknown file + truncated GGUF
    let many_path = temp_path("many.gguf");
    let tensors: Vec<TensorSpec> = (0..20)
        .map(|i| TensorSpec {
            name: format!("t{i:03}.weight"),
            dims: vec![1],
            data: vec![1.0],
        })
        .collect();
    std::fs::write(
        &many_path,
        build_gguf(&tensors, &[kv_string("general.name", "test")]),
    )
    .unwrap();
    let rep = inspect_path(&many_path, true).unwrap();
    assert_eq!(rep.kind, FileKind::Gguf);
    assert_eq!(rep.sha256.as_ref().unwrap().len(), 64);
    let gguf = rep.gguf.as_ref().unwrap();
    assert_eq!((gguf.tensor_count, gguf.tensors.len()), (20, 20));
    assert_eq!(gguf.tensors[19].name, "t019.weight");
    let _ = std::fs::remove_file(&many_path);

    let junk = temp_path("junk.bin");
    std::fs::write(&junk, b"not a model").unwrap();
    let jrep = inspect_path(&junk, true).unwrap();
    assert_eq!((jrep.kind, jrep.sha256), (FileKind::Unknown, None));
    let diff = evaluate_diff(&junk, &[], Duration::from_secs(1));
    assert_eq!(diff.schema, "ember.diff.v1");
    assert!(diff.agreement.all_agree);
    let _ = std::fs::remove_file(&junk);

    let trunc = temp_path("trunc.gguf");
    std::fs::write(&trunc, b"GGUF").unwrap();
    assert!(inspect_path(&trunc, false).is_err());
    let _ = std::fs::remove_file(&trunc);

    // Execution plan report + arch/execution validation
    let llama_path = temp_path("tiny-llama.gguf");
    std::fs::write(&llama_path, tiny_llama_gguf()).unwrap();
    let plan = inspect_plan(&llama_path, "auto", "planned").unwrap();
    assert_eq!(
        (plan.architecture.as_str(), plan.execution.as_str()),
        ("llama", "planned")
    );
    assert_eq!(plan.plan.kernel_revision, ember::plan::PLAN_KERNEL_REVISION);
    assert!(inspect_plan(&llama_path, "gpt2", "planned").is_err());
    assert!(inspect_plan(&llama_path, "auto", "turbo").is_err());
    let _ = std::fs::remove_file(&llama_path);
}

#[test]
fn parallel_ops_match_serial_bits() {
    let det = |rows: usize, cols: usize| {
        CpuTensor::from_data(
            vec![rows, cols],
            (0..rows * cols)
                .map(|i| ((i * 7919) % 2000) as f32 / 1000.0 - 1.0)
                .collect(),
        )
    };
    let (a, b) = (det(257, 967), det(967, 257));
    assert_eq!(a.matmul(&b).data(), a.par_matmul(&b).data());

    let x = det(512, 1024);
    assert_eq!(x.softmax().data(), x.par_softmax().data());
    let mut special = det(4, 8).data().to_vec();
    special[0] = f32::INFINITY;
    special[8..16].fill(f32::NEG_INFINITY);
    let xs = CpuTensor::from_data(vec![4, 8], special);
    assert_eq!(xs.softmax().data(), xs.par_softmax().data());

    let n = 1 << 20;
    let g = CpuTensor::from_data(
        vec![n],
        (0..n)
            .map(|i| ((i * 104_729) % 4000) as f32 / 100.0 - 20.0)
            .collect(),
    );
    assert_eq!(g.gelu_tanh().data(), g.par_gelu_tanh().data());
}

#[test]
fn diff_disagreement_prints_report_and_exits_three() {
    let dir = std::env::temp_dir().join(format!("ember-verification-exit-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("invalid.gguf");
    std::fs::write(&input, b"not a GGUF model").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_ember"))
        .args(["diff", input.to_str().unwrap(), "--against", "llama.cpp"])
        .env("EMBER_LLAMACPP_BIN", dir.join("missing-runtime"))
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(output.status.code(), Some(3), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stdout).contains("DISAGREE"));
}

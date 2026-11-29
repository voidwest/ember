use super::*;
use crate::experiments::{LayerContext, ModelFamily, TracingState};
use crate::v05::capture::LayerSelector;
use crate::v05::spec::RawExperimentSpec;

fn test_spec() -> ExperimentSpecV1 {
    let text = r#"
schema = "ember.experiment.v1"

[experiment]
name = "runner-test"
description = "unit test of the v0.5 runner"
seed = 42

[model]
path = "/models/tiny.gguf"
expected_sha256 = "aa"

[execution]
mode = "planned"
threads = 1
deterministic = true

[generation]
max_new_tokens = 2
temperature = 0.0

[[inputs]]
id = "i1"
text = "hello world"

[[inputs]]
id = "i2"
text = "second prompt"

[[captures]]
id = "cap-attn"
site = "attention-output"
layers = [0]
[captures.tokens]
kind = "prompt-final"

[[captures]]
id = "cap-mlp"
site = "mlp-output"
layers = [0, 1]
storage = "summary-only"
[captures.tokens]
kind = "prompt-final"

[[interventions]]
id = "iv-zero"
site = "mlp-output"
layers = [1]
operation = { kind = "zero" }
[interventions.tokens]
kind = "prompt-final"

[[interventions]]
id = "iv-scale"
site = "mlp-output"
layers = [1]
operation = { kind = "scale", factor = 0.5 }
[interventions.tokens]
kind = "prompt-final"

[[interventions]]
id = "iv-replace"
site = "attention-output"
layers = [0]
operation = { kind = "replace" }
source = { kind = "inline-vector", values = [7.0, 8.0, 9.0, 10.0] }
[interventions.tokens]
kind = "prompt-final"

[output]
directory = "runs/runner-test"
"#;
    RawExperimentSpec::from_toml_str(text)
        .unwrap()
        .resolve()
        .unwrap()
}

fn model_ctx() -> ModelContext<'static> {
    ModelContext::new(ModelFamily::Llama, Some("tiny.gguf"), "llama", 2, 4)
}

fn new_experiment(spec: &ExperimentSpecV1, input_index: usize) -> V05Experiment {
    let mut experiment = V05Experiment::new(
        spec.clone(),
        input_index,
        ModelFacts {
            n_layers: 2,
            embed_dim: 4,
            vocab_size: 100,
            n_heads: 2,
            head_dim: 2,
        },
        Some("model-sha".into()),
        Some("tokenizer-sha".into()),
    );
    experiment.inject_tokenization(TokenizationInfo {
        text: "hello world".into(),
        normalized_text: "hello world".into(),
        token_ids: vec![1, 2, 3],
        pieces: vec!["<s>".into(), "hello".into(), "world".into()],
        byte_offsets: vec![(0, 0), (0, 5), (6, 11)],
    });
    experiment
}

fn exec_ctx(
    model: ModelContext<'static>,
    phase: ExecutionPhase,
    position: usize,
    token_count: usize,
) -> ExecutionContext<'static> {
    ExecutionContext::new(model, phase, position, token_count, TracingState::Disabled)
}

fn heads_spec(body: &str) -> Result<ExperimentSpecV1, crate::v05::spec::SpecError> {
    let text = format!(
        r#"
schema = "ember.experiment.v1"
[experiment]
name = "heads-test"
[model]
path = "/models/tiny.gguf"
[[inputs]]
id = "i1"
text = "hello world"
{body}
[output]
directory = "runs/heads-test"
"#
    );
    RawExperimentSpec::from_toml_str(&text)?.resolve()
}

fn fire_heads(
    spec: &ExperimentSpecV1,
    values: &mut [f32],
) -> Result<V05Experiment, ExperimentError> {
    let mut e = new_experiment(spec, 0);
    let ctx = exec_ctx(model_ctx(), ExecutionPhase::Prefill, 0, 3);
    e.before_prefill(&ctx)?;
    e.before_o_proj(
        &LayerContext::new(ctx, 0),
        &mut TensorAccess::new(3, 4, values),
    )?;
    Ok(e)
}

const HEADS_TOKENS: &str = "[captures.tokens]\nkind = \"prompt-final\"\n";

#[test]
fn checksum_routing_and_before_prefill() {
    let values: Vec<f32> = (0u32..1027)
        .map(|i| f32::from_bits(i.wrapping_mul(2_654_435_761)))
        .collect();
    assert_eq!(
        checksum_f32(&values),
        "e95474f423de87316fd007b2eb42bfa1dbbc13016eed90e41a7b85fae0d4c4ad"
    );
    assert_eq!(
        checksum_f32(&[]),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );

    // Site routing is phase/layer/stage exact
    let spec = test_spec();
    let e = new_experiment(&spec, 0);
    assert!(e.uses_activation_site(
        ActivationStage::AfterAttention,
        Some(0),
        ExecutionPhase::Prefill
    ));
    assert!(!e.uses_activation_site(
        ActivationStage::AfterAttention,
        Some(1),
        ExecutionPhase::Prefill
    ));
    assert!(!e.uses_activation_site(
        ActivationStage::AfterAttention,
        Some(0),
        ExecutionPhase::Decode
    ));
    assert!(e.uses_activation_site(ActivationStage::AfterMlp, Some(1), ExecutionPhase::Prefill));
    assert!(!e.uses_activation_site(ActivationStage::BeforeLogits, None, ExecutionPhase::Prefill));
    assert!((0..2).all(|l| !e.uses_activation_site(
        ActivationStage::BeforeOProj,
        Some(l),
        ExecutionPhase::Prefill
    )));

    let hspec = heads_spec(&format!(
        "[[captures]]\nid = \"all\"\nsite = \"attention-heads\"\nlayers = [1]\n{HEADS_TOKENS}"
    ))
    .unwrap();
    let he = new_experiment(&hspec, 0);
    assert!(he.uses_activation_site(
        ActivationStage::BeforeOProj,
        Some(1),
        ExecutionPhase::Prefill
    ));
    assert!(!he.uses_activation_site(
        ActivationStage::BeforeOProj,
        Some(0),
        ExecutionPhase::Prefill
    ));
    assert!(!he.uses_activation_site(
        ActivationStage::AfterAttention,
        Some(1),
        ExecutionPhase::Prefill
    ));

    // Fire before before_prefill is a harmless noop; before_prefill resolves per input
    let mut e1 = new_experiment(&spec, 0);
    let ctx = exec_ctx(model_ctx(), ExecutionPhase::Prefill, 0, 3);
    let mut v = vec![1.0f32; 4];
    e1.after_attention(
        &LayerContext::new(ctx, 0),
        &mut TensorAccess::new(1, 4, &mut v),
    )
    .unwrap();
    assert!(e1.result.is_none());

    e1.before_prefill(&ctx).unwrap();
    assert_eq!(
        (e1.captures.len(), e1.interventions.len(), e1.prompt_len),
        (2, 3, 3)
    );
    assert!(e1.site_has_captures(SemanticHookSite::AttentionOutput, 0));
    assert!(!e1.site_has_captures(SemanticHookSite::AttentionOutput, 1));
    assert!(e1.site_has_interventions(SemanticHookSite::MlpOutput, 1));
    assert_eq!(e1.result.as_ref().unwrap().input.id, "i1");
    let mut e2 = new_experiment(&spec, 1);
    e2.before_prefill(&ctx).unwrap();
    assert_eq!(e2.result.as_ref().unwrap().input.id, "i2");
}

#[test]
fn head_site_captures_interventions_and_validation() {
    // FinalNormOutput & Logits capture before intervention across all storage modes
    for site in [SemanticHookSite::FinalNormOutput, SemanticHookSite::Logits] {
        for storage in [
            CaptureStorage::SelectedRows,
            CaptureStorage::FullTensor,
            CaptureStorage::SummaryOnly,
        ] {
            let mut spec = test_spec();
            spec.captures.truncate(1);
            spec.captures[0].site = site;
            spec.captures[0].layers = LayerSelector::All("all".into());
            spec.captures[0].storage = storage;
            spec.interventions.truncate(1);
            spec.interventions[0].site = site;
            spec.interventions[0].layers = LayerSelector::All("all".into());
            let mut e = new_experiment(&spec, 0);
            let ctx = exec_ctx(model_ctx(), ExecutionPhase::Prefill, 0, 3);
            e.before_prefill(&ctx).unwrap();
            let mut vals = vec![2.0f32; 4];
            e.fire_site(&ctx, 0, site, &mut TensorAccess::new(1, 4, &mut vals))
                .unwrap();
            assert_eq!(vals, vec![0.0; 4]);
            let r = e.result.as_ref().unwrap();
            if storage == CaptureStorage::SummaryOnly {
                assert_eq!(r.summaries[0].positions, vec![2]);
            } else {
                assert_eq!(r.captures[0].rows, vec![2.0; 4]);
            }
        }
    }

    // Per-head capture/zero/replace
    let spec = heads_spec(&format!(
        r#"
[[captures]]
id = "all"
site = "attention-heads"
layers = [0]
{HEADS_TOKENS}
[[captures]]
id = "second"
site = "attention-heads"
layers = [0]
heads = [1]
{HEADS_TOKENS}
[[interventions]]
id = "zero-first"
site = "attention-heads"
layers = [0]
heads = [0]
operation = {{ kind = "zero" }}
[interventions.tokens]
kind = "prompt-final"
[[interventions]]
id = "set-second"
site = "attention-heads"
layers = [0]
heads = [1]
operation = {{ kind = "replace" }}
source = {{ kind = "inline-vector", values = [7.0, 8.0] }}
[interventions.tokens]
kind = "prompt-final"
"#
    ))
    .unwrap();
    let mut vals: Vec<f32> = (1..=12).map(|v| v as f32).collect();
    let e = fire_heads(&spec, &mut vals).unwrap();
    assert_eq!(&vals[8..], &[0.0, 0.0, 7.0, 8.0]);
    let res = e.result.as_ref().unwrap();
    assert_eq!((res.captures[0].columns, res.captures[1].columns), (4, 2));
    assert_eq!(res.captures[1].rows, vec![11.0, 12.0]);

    // restore-original with heads + full-width source slicing per head
    let restore = heads_spec(
        r#"
[[interventions]]
id = "double"
site = "attention-heads"
layers = [0]
operation = { kind = "scale", factor = 2.0 }
[interventions.tokens]
kind = "prompt-final"
[[interventions]]
id = "restore-first"
site = "attention-heads"
layers = [0]
heads = [0]
operation = { kind = "restore-original" }
[interventions.tokens]
kind = "prompt-final"
"#,
    )
    .unwrap();
    let mut vals: Vec<f32> = (1..=12).map(|v| v as f32).collect();
    fire_heads(&restore, &mut vals).unwrap();
    assert_eq!(&vals[8..], &[9.0, 10.0, 22.0, 24.0]);

    let full_src = heads_spec(&format!(
        r#"
[[captures]]
id = "src"
site = "attention-heads"
layers = [0]
{HEADS_TOKENS}
[[interventions]]
id = "scale"
site = "attention-heads"
layers = [0]
operation = {{ kind = "scale", factor = 10.0 }}
[interventions.tokens]
kind = "prompt-final"
[[interventions]]
id = "p1"
site = "attention-heads"
layers = [0]
heads = [1]
operation = {{ kind = "replace" }}
source = {{ kind = "capture-from-current-run", capture_id = "src" }}
[interventions.tokens]
kind = "prompt-final"
[[interventions]]
id = "p0"
site = "attention-heads"
layers = [0]
heads = [0]
operation = {{ kind = "replace" }}
source = {{ kind = "capture-from-current-run", capture_id = "src" }}
[interventions.tokens]
kind = "prompt-final"
"#
    ))
    .unwrap();
    let mut vals: Vec<f32> = (1..=12).map(|v| v as f32).collect();
    fire_heads(&full_src, &mut vals).unwrap();
    assert_eq!(&vals[8..], &[9.0, 10.0, 11.0, 12.0]);

    // Validation: wrong source width, head out of range, bad site/order
    let wide = heads_spec(
        r#"
[[interventions]]
id = "wide"
site = "attention-heads"
layers = [0]
heads = [1]
operation = { kind = "replace" }
source = { kind = "inline-vector", values = [1.0, 2.0, 3.0, 4.0] }
[interventions.tokens]
kind = "prompt-final"
"#,
    )
    .unwrap();
    let mut vals = vec![1.0f32; 12];
    assert!(fire_heads(&wide, &mut vals)
        .err()
        .unwrap()
        .message()
        .contains("target has 2 columns"));
    assert_eq!(vals, vec![1.0; 12]);

    let oob = heads_spec(&format!(
        "[[captures]]\nid = \"c\"\nsite = \"attention-heads\"\nlayers = [0]\nheads = [2]\n{HEADS_TOKENS}"
    ))
    .unwrap();
    let mut e = new_experiment(&oob, 0);
    assert!(e
        .before_prefill(&exec_ctx(model_ctx(), ExecutionPhase::Prefill, 0, 3))
        .is_err());

    let cap = |site: &str, h: &str| {
        heads_spec(&format!(
            "[[captures]]\nid = \"c\"\nsite = \"{site}\"\nlayers = [0]\n{h}\n{HEADS_TOKENS}"
        ))
    };
    assert!(cap("attention-heads", "heads = [0, 1]").is_ok());
    assert!(cap("attention-output", "heads = [0]").is_err());
    assert!(cap("attention-heads", "heads = []").is_err());
    assert!(cap("attention-heads", "heads = [1, 0]").is_err());
    assert!(cap("attention-heads", "heads = [1, 1]").is_err());
}

#[test]
fn prefill_captures_and_basic_interventions() {
    let spec = test_spec();
    let ctx = exec_ctx(model_ctx(), ExecutionPhase::Prefill, 0, 3);

    // Selected-row capture + inline replace + column mismatch error
    let mut e = new_experiment(&spec, 0);
    e.before_prefill(&ctx).unwrap();
    let mut v = vec![1.0f32; 12];
    v[8..12].copy_from_slice(&[10.0, 20.0, 30.0, 40.0]);
    e.after_attention(
        &LayerContext::new(ctx, 0),
        &mut TensorAccess::new(3, 4, &mut v),
    )
    .unwrap();
    assert_eq!(&v[8..12], &[7.0, 8.0, 9.0, 10.0]);
    let cap = &e.result.as_ref().unwrap().captures[0];
    assert_eq!(
        (cap.positions.as_slice(), cap.rows.as_slice()),
        (&[2][..], &[10.0, 20.0, 30.0, 40.0][..])
    );

    let mut bad = new_experiment(&spec, 0);
    bad.before_prefill(&ctx).unwrap();
    let mut bv = vec![1.0f32; 6];
    assert!(bad
        .after_attention(
            &LayerContext::new(ctx, 0),
            &mut TensorAccess::new(3, 2, &mut bv)
        )
        .is_err());

    // Summary-only capture + zero intervention
    let mut ez = new_experiment(&spec, 0);
    ez.before_prefill(&ctx).unwrap();
    let mut vz = vec![5.0f32; 12];
    vz[8..12].copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
    ez.after_mlp(
        &LayerContext::new(ctx, 1),
        &mut TensorAccess::new(3, 4, &mut vz),
    )
    .unwrap();
    assert_eq!(&vz[8..12], &[0.0; 4]);
    assert_eq!(&vz[..8], &[5.0; 8]);
    let s = &ez.result.as_ref().unwrap().summaries[0];
    assert_eq!((s.minimum, s.maximum, s.finite_count), (1.0, 4.0, 4));
    assert!((s.mean - 2.5).abs() < 1e-6);

    // Scale intervention isolated
    let mut scale_spec = test_spec();
    scale_spec.interventions.retain(|i| i.id == "iv-scale");
    let mut es = new_experiment(&scale_spec, 0);
    es.before_prefill(&ctx).unwrap();
    let mut vs = vec![4.0f32; 12];
    es.after_mlp(
        &LayerContext::new(ctx, 1),
        &mut TensorAccess::new(3, 4, &mut vs),
    )
    .unwrap();
    assert_eq!(&vs[8..12], &[2.0; 4]);

    // Replace followed by restore-original restores pre-intervention snapshot
    let mut rspec = test_spec();
    let mut restore = rspec.interventions[2].clone();
    restore.id = "iv-restore".into();
    restore.operation = InterventionOperation::RestoreOriginal;
    restore.source = None;
    rspec.interventions.push(restore);
    let mut er = new_experiment(&rspec, 0);
    er.before_prefill(&ctx).unwrap();
    let mut vr = vec![3.0f32; 12];
    vr[8..12].copy_from_slice(&[1.0; 4]);
    er.after_attention(
        &LayerContext::new(ctx, 0),
        &mut TensorAccess::new(3, 4, &mut vr),
    )
    .unwrap();
    assert_eq!(&vr[8..12], &[1.0; 4]);
}

#[test]
fn current_run_sources_layer_match_and_broadcast() {
    let ctx = exec_ctx(model_ctx(), ExecutionPhase::Prefill, 0, 3);
    // Current-run source must match target layer
    for has_target in [false, true] {
        let mut spec = test_spec();
        spec.captures.truncate(1);
        spec.captures[0].layers =
            LayerSelector::List(if has_target { vec![0, 1] } else { vec![0] });
        spec.interventions.retain(|i| i.id == "iv-replace");
        spec.interventions[0].layers = LayerSelector::List(vec![1]);
        spec.interventions[0].source = Some(InterventionSource::CaptureFromCurrentRun {
            capture_id: "cap-attn".into(),
        });
        let mut e = new_experiment(&spec, 0);
        e.before_prefill(&ctx).unwrap();
        let mut l0 = vec![1.0; 12];
        e.after_attention(
            &LayerContext::new(ctx, 0),
            &mut TensorAccess::new(3, 4, &mut l0),
        )
        .unwrap();
        let mut l1 = vec![2.0; 12];
        let out = e.after_attention(
            &LayerContext::new(ctx, 1),
            &mut TensorAccess::new(3, 4, &mut l1),
        );
        assert_eq!(out.is_ok(), has_target);
        assert_eq!(l1, vec![2.0; 12]);
    }

    // Row-count mismatch fails before mutation; pairwise & broadcast work for all consuming ops
    for op in [
        InterventionOperation::Replace,
        InterventionOperation::Interpolate { alpha: 0.5 },
        InterventionOperation::AddDelta,
    ] {
        let mut bad = test_spec();
        bad.captures.truncate(1);
        bad.captures[0].storage = CaptureStorage::FullTensor;
        bad.interventions.retain(|i| i.id == "iv-replace");
        bad.interventions[0].operation = op;
        bad.interventions[0].source = Some(InterventionSource::CaptureFromCurrentRun {
            capture_id: "cap-attn".into(),
        });
        let mut eb = new_experiment(&bad, 0);
        eb.before_prefill(&ctx).unwrap();
        let mut vb = vec![1.0f32; 12];
        assert!(eb
            .after_attention(
                &LayerContext::new(ctx, 0),
                &mut TensorAccess::new(3, 4, &mut vb)
            )
            .is_err());
        assert_eq!(vb, vec![1.0; 12]);

        for broadcast in [false, true] {
            let mut spec = bad.clone();
            spec.captures[0].storage = if broadcast {
                CaptureStorage::SelectedRows
            } else {
                CaptureStorage::FullTensor
            };
            let mut e = new_experiment(&spec, 0);
            e.before_prefill(&ctx).unwrap();
            e.interventions[0]
                .static_record
                .as_mut()
                .unwrap()
                .selected_indices = vec![0, 1, 2];
            let orig: Vec<f32> = (1..=12).map(|x| x as f32).collect();
            let mut v = orig.clone();
            e.after_attention(
                &LayerContext::new(ctx, 0),
                &mut TensorAccess::new(3, 4, &mut v),
            )
            .unwrap();
            for i in 0..12 {
                let src = if broadcast { orig[8 + i % 4] } else { orig[i] };
                let exp = match op {
                    InterventionOperation::Replace => src,
                    InterventionOperation::Interpolate { .. } => 0.5 * orig[i] + 0.5 * src,
                    InterventionOperation::AddDelta => orig[i] + src,
                    _ => unreachable!(),
                };
                assert_eq!(v[i], exp);
            }
        }
    }
}

#[test]
fn cross_bundle_sources_enforce_layer_identity_and_integrity() {
    use crate::v05::testutil::{
        temp_root, write_test_bundle, FIXTURE_MODEL_SHA, FIXTURE_TOKENIZER_SHA,
    };

    let mut iv = test_spec().interventions.remove(2);
    iv.site = SemanticHookSite::ResidualPostMlp;
    iv.layers = LayerSelector::List(vec![1]);
    let bad_layer = InterventionSource::CaptureFromBundle {
        bundle_path: "does-not-exist".into(),
        capture_id: "cap-1".into(),
        input_id: "i1".into(),
        layer: 0,
        semantic_hash: None,
    };
    assert!(load_bundle_source(&iv, &bad_layer, "m", "t", 2)
        .unwrap_err()
        .contains("target layers"));

    let root = temp_root("source-compat");
    let rows = vec![1.0, 2.0, 3.0, 4.0];
    write_test_bundle(&root, &rows, &[0]);
    iv.layers = LayerSelector::List(vec![0]);
    let source = InterventionSource::CaptureFromBundle {
        bundle_path: root.clone(),
        capture_id: "cap-1".into(),
        input_id: "i1".into(),
        layer: 0,
        semantic_hash: None,
    };
    let valid =
        load_bundle_source(&iv, &source, FIXTURE_MODEL_SHA, FIXTURE_TOKENIZER_SHA, 2).unwrap();
    assert_eq!(
        (valid.rows, valid.columns, valid.warnings.len()),
        (rows, 4, 1)
    );
    assert!(load_bundle_source(&iv, &source, "other-m", FIXTURE_TOKENIZER_SHA, 2).is_err());
    assert!(load_bundle_source(&iv, &source, FIXTURE_MODEL_SHA, "other-t", 2).is_err());

    let actual_hash = crate::v05::verify::load_bundle_for_source(&root)
        .unwrap()
        .semantic_hash;
    let mut pinned = source.clone();
    if let InterventionSource::CaptureFromBundle { semantic_hash, .. } = &mut pinned {
        *semantic_hash = Some(actual_hash);
    }
    assert!(
        load_bundle_source(&iv, &pinned, FIXTURE_MODEL_SHA, FIXTURE_TOKENIZER_SHA, 2)
            .unwrap()
            .warnings
            .is_empty()
    );
    if let InterventionSource::CaptureFromBundle { semantic_hash, .. } = &mut pinned {
        *semantic_hash = Some("0".repeat(64));
    }
    assert!(load_bundle_source(&iv, &pinned, FIXTURE_MODEL_SHA, FIXTURE_TOKENIZER_SHA, 2).is_err());

    iv.compatibility.allow_model_mismatch = true;
    assert!(load_bundle_source(&iv, &source, "other-m", FIXTURE_TOKENIZER_SHA, 2).is_ok());
    assert!(load_bundle_source(&iv, &source, "other-m", "other-t", 2).is_err());
    iv.compatibility.allow_tokenizer_mismatch = true;
    assert!(load_bundle_source(&iv, &source, "other-m", "other-t", 2).is_ok());

    iv.site = SemanticHookSite::AttentionOutput;
    assert!(load_bundle_source(&iv, &source, "other-m", "other-t", 2).is_err());
    iv.site = SemanticHookSite::ResidualPostMlp;

    let payload = root.join("captures/tensors.safetensors");
    let mut bytes = std::fs::read(&payload).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    std::fs::write(&payload, bytes).unwrap();
    assert!(load_bundle_source(&iv, &source, "other-m", "other-t", 2).is_err());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn generated_step_decode_capture_and_intervention() {
    let prefill = exec_ctx(model_ctx(), ExecutionPhase::Prefill, 0, 3);
    // Intervention fires only on decode step 1 (position 3)
    let mut spec = test_spec();
    spec.inputs.truncate(1);
    spec.captures.clear();
    spec.interventions.truncate(1);
    spec.interventions[0].id = "iv-gen".into();
    spec.interventions[0].tokens = TokenSelector::GeneratedStep { step: 1 };
    let mut e = new_experiment(&spec, 0);
    e.before_prefill(&prefill).unwrap();
    let mut pv = vec![2.0f32; 12];
    e.after_mlp(
        &LayerContext::new(prefill, 1),
        &mut TensorAccess::new(3, 4, &mut pv),
    )
    .unwrap();
    assert_eq!(pv, vec![2.0; 12]);
    let mut dv = vec![2.0f32; 4];
    e.after_mlp(
        &LayerContext::new(exec_ctx(model_ctx(), ExecutionPhase::Decode, 3, 1), 1),
        &mut TensorAccess::new(1, 4, &mut dv),
    )
    .unwrap();
    assert_eq!(dv, vec![0.0; 4]);
    assert_eq!(e.result.as_ref().unwrap().events[0].positions, vec![3]);

    // Capture fires only on decode step 1, not prefill or step 2
    let mut cspec = test_spec();
    cspec.inputs.truncate(1);
    cspec.interventions.clear();
    cspec.captures.remove(0);
    cspec.captures[0].id = "cap-gen".into();
    cspec.captures[0].layers = LayerSelector::List(vec![0]);
    cspec.captures[0].storage = CaptureStorage::SelectedRows;
    cspec.captures[0].tokens = TokenSelector::GeneratedStep { step: 1 };
    let mut ce = new_experiment(&cspec, 0);
    ce.before_prefill(&prefill).unwrap();
    let mut cv = vec![9.0f32; 12];
    ce.after_mlp(
        &LayerContext::new(prefill, 0),
        &mut TensorAccess::new(3, 4, &mut cv),
    )
    .unwrap();
    assert!(ce.result.as_ref().unwrap().captures.is_empty());
    let mut dv = vec![9.0f32; 4];
    ce.after_mlp(
        &LayerContext::new(exec_ctx(model_ctx(), ExecutionPhase::Decode, 3, 1), 0),
        &mut TensorAccess::new(1, 4, &mut dv),
    )
    .unwrap();
    ce.after_mlp(
        &LayerContext::new(exec_ctx(model_ctx(), ExecutionPhase::Decode, 4, 1), 0),
        &mut TensorAccess::new(1, 4, &mut dv),
    )
    .unwrap();
    assert_eq!(ce.result.as_ref().unwrap().captures.len(), 1);
    ce.finalize_generated(&[7, 8]).unwrap();
    let rec = ce
        .result
        .as_ref()
        .unwrap()
        .selection_records
        .iter()
        .find(|r| r.selector.rule_id() == "generated-step")
        .unwrap();
    assert_eq!(rec.selected_indices, vec![3]);
}

#[test]
fn into_result_merges_and_assembles() {
    let spec = test_spec();
    let ctx = exec_ctx(model_ctx(), ExecutionPhase::Prefill, 0, 3);
    // Merging preserves bit-exact ordering (including -0.0)
    let mut e = new_experiment(&spec, 0);
    e.before_prefill(&ctx).unwrap();
    let cap = CapturedTensor {
        capture_id: "cap-attn".into(),
        input_id: "i1".into(),
        site: SemanticHookSite::AttentionOutput,
        layer: 0,
        positions: vec![7, 3],
        rows: vec![70.0, -0.0, 30.0, 31.0],
        columns: 2,
        full_tensor: false,
        bytes: 16,
        dtype: crate::v05::capture::CaptureDType::F32,
    };
    let cap2 = CapturedTensor {
        positions: vec![5],
        rows: vec![50.0, 51.0],
        bytes: 8,
        ..cap.clone()
    };
    e.result.as_mut().unwrap().captures = vec![cap, cap2];
    let merged = &e.into_result().unwrap().captures[0];
    assert_eq!(merged.positions, [3, 5, 7]);
    let exp = [30.0_f32, 31.0, 50.0, 51.0, 70.0, -0.0];
    assert_eq!(
        merged.rows.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        exp.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // Full assembly
    let mut e2 = new_experiment(&spec, 0);
    e2.before_prefill(&ctx).unwrap();
    let mut v = vec![1.0f32; 12];
    e2.after_attention(
        &LayerContext::new(ctx, 0),
        &mut TensorAccess::new(3, 4, &mut v),
    )
    .unwrap();
    e2.finalize_generated(&[5]).unwrap();
    e2.set_generated_text("hello".into());
    let r = e2.into_result().unwrap();
    assert_eq!(
        (
            r.input.id.as_str(),
            r.generated_text.as_str(),
            r.captures.len(),
            r.events.len()
        ),
        ("i1", "hello", 1, 1)
    );
}

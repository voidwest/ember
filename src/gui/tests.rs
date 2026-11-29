use super::server::{
    discover_models_in, host_is_loopback, origin_is_loopback_or_absent,
    origin_matches_host_or_absent, security_gate, GateInput, SlotLimiter,
};
use super::*;

#[test]
fn server_discovery_limiter_and_security_gates() {
    // Model discovery skips hidden/Library/build dirs
    let root = std::env::temp_dir().join(format!("ember-discover-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    for dir in [
        "models/llama",
        "Library/Caches",
        ".hidden",
        "target/debug",
        "node_modules/x",
        ".git/objects",
    ] {
        std::fs::create_dir_all(root.join(dir)).unwrap();
        std::fs::write(root.join(dir).join("m.gguf"), b"").unwrap();
    }
    let found = discover_models_in(&root);
    assert_eq!(found.len(), 1);
    assert!(found[0].ends_with("models/llama/m.gguf"));
    let _ = std::fs::remove_dir_all(&root);

    // SlotLimiter blocks at 8 and releases on panic
    use std::sync::mpsc;
    use std::time::Duration;
    let limiter = Arc::new(SlotLimiter::new());
    assert!(limiter.spawn(|| panic!("boom")).join().is_err());
    assert_eq!(*limiter.active.lock().unwrap(), 0);
    let mut occupied: Vec<_> = (0..8).map(|_| limiter.acquire()).collect();
    let (tx, rx) = mpsc::channel();
    let l2 = Arc::clone(&limiter);
    let producer = std::thread::spawn(move || tx.send(l2.spawn(|| {})).unwrap());
    assert!(matches!(
        rx.recv_timeout(Duration::from_millis(50)),
        Err(mpsc::RecvTimeoutError::Timeout)
    ));
    drop(occupied.pop());
    rx.recv_timeout(Duration::from_secs(5))
        .unwrap()
        .join()
        .unwrap();
    producer.join().unwrap();
    drop(occupied);
    assert_eq!(*limiter.active.lock().unwrap(), 0);

    // Loopback/origin allowlists and security_gate (loopback & network bind)
    for ok in [
        "localhost",
        "localhost:8337",
        "127.0.0.1:8337",
        "[::1]:8337",
        "::1",
    ] {
        assert!(host_is_loopback(ok));
    }
    for bad in [
        "evil.example",
        "192.168.1.10:8337",
        "127.0.0.1.evil.example",
    ] {
        assert!(!host_is_loopback(bad));
    }
    assert!(
        origin_is_loopback_or_absent(None)
            && origin_is_loopback_or_absent(Some("http://127.0.0.1:8337"))
    );
    assert!(!origin_is_loopback_or_absent(Some("https://evil.example")));
    assert!(origin_matches_host_or_absent(
        Some("http://Lab-Box.local:8337"),
        Some("lab-box.local:8337")
    ));
    assert!(!origin_matches_host_or_absent(
        Some("http://192.168.1.10:9000"),
        Some("192.168.1.10:8337")
    ));
    assert!(!origin_matches_host_or_absent(
        Some("http://192.168.1.10:8337"),
        None
    ));

    let gate = |is_root, is_post, host, origin, token| GateInput {
        is_root,
        is_post,
        host: Some(host),
        origin,
        token,
    };
    let (local, lan) = ("127.0.0.1:8337", "192.168.1.10:8337");
    assert_eq!(
        security_gate(true, "tok", &gate(true, false, local, None, None)),
        Ok(())
    );
    assert!(security_gate(true, "tok", &gate(true, false, "evil.example", None, None)).is_err());
    assert!(security_gate(true, "tok", &gate(false, false, local, None, None)).is_err());
    assert_eq!(
        security_gate(true, "tok", &gate(false, true, local, None, Some("tok"))),
        Ok(())
    );
    assert!(security_gate(
        true,
        "tok",
        &gate(
            false,
            true,
            local,
            Some("https://evil.example"),
            Some("tok")
        )
    )
    .is_err());
    assert_eq!(
        security_gate(false, "tok", &gate(true, false, lan, None, None)),
        Ok(())
    );
    assert!(security_gate(false, "tok", &gate(false, true, lan, None, Some("wrong"))).is_err());
    assert_eq!(
        security_gate(
            false,
            "tok",
            &gate(
                false,
                true,
                lan,
                Some("http://192.168.1.10:8337"),
                Some("tok")
            )
        ),
        Ok(())
    );
    assert!(security_gate(
        false,
        "tok",
        &gate(false, true, lan, Some("https://evil.example"), Some("tok"))
    )
    .is_err());
}

fn base_request() -> RunRequest {
    RunRequest {
        model_path: "model.gguf".into(),
        prompt: "اكتب جملة".into(),
        max_new_tokens: 16,
        execution: "reference".into(),
        site: "after-mlp".into(),
        layer: Some(7),
        operation: "scale".into(),
        factor: Some(0.5),
        alpha: None,
        source: "capture".into(),
        source_layer: None,
        token_kind: "prompt-final".into(),
        span_text: None,
    }
}

fn cfg_of(req: &RunRequest) -> RunConfig {
    parse_run_request(req).expect("request parses")
}

#[test]
fn sweep_points_equal_separate_pairs() {
    let assert_same = |a: &str, b: &str| {
        let r = ember::v05::compare::compare_bundles(Path::new(a), Path::new(b)).unwrap();
        assert!(r
            .outputs
            .iter()
            .all(|o| o.generated_tokens_equal && o.final_top1_equal));
        assert!(
            !r.captures.is_empty()
                && r.captures
                    .iter()
                    .all(|c| c.metrics.as_ref().is_some_and(|m| m.exact))
        );
    };
    let model =
        crate::experiment_testutil::tiny_model_with_vocab("gui-sweep", 4, 64, true, 128_256);
    let mut req = base_request();
    req.model_path = model.model.display().to_string();
    req.prompt = "The capital of France is".into();
    req.max_new_tokens = 3;
    req.factor = Some(-2.0);
    let mut session = GuiSession::new(KStrategy::Auto, false);
    session.output_root = model.dir.join("runs").display().to_string();
    let layers = [0usize, 1, 2, 3];
    for (idx, &layer) in layers.iter().enumerate() {
        req.layer = Some(layer);
        let cfg = cfg_of(&req);
        let point = session.run_sweep_point(&cfg, &layers[idx..]).unwrap();
        assert!(point.verification.ok);
        assert_eq!(session.sweep_cache.is_some(), idx + 1 < layers.len());
        let pair = session.run_baseline_intervention(&cfg).unwrap();
        assert_same(&point.baseline.bundle_dir, &pair.baseline.bundle_dir);
        assert_same(
            &point.intervention.bundle_dir,
            &pair.intervention.bundle_dir,
        );
        assert_eq!(
            (&point.comparison, &point.baseline_key),
            (&pair.comparison, &pair.baseline_key)
        );
        let (baseline, _) = run_one(&mut session, &cfg, RunKind::Baseline).unwrap();
        let (intervention, _) = run_one(&mut session, &cfg, RunKind::Intervention).unwrap();
        assert_same(&point.baseline.bundle_dir, &baseline.bundle_dir);
        assert_same(&point.intervention.bundle_dir, &intervention.bundle_dir);
        let rt: serde_json::Value = serde_json::from_slice(
            &std::fs::read(Path::new(&point.intervention.bundle_dir).join("runtime.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(rt["decode_batch"]["path"], "batched");
        assert_eq!(
            rt["prefix_reuse"]["inputs"][0]["path"],
            if layer == 0 {
                "full-recompute"
            } else {
                "resumed"
            }
        );
    }
    req.layer = Some(2);
    req.factor = Some(0.5);
    assert!(
        session
            .run_sweep_point(&cfg_of(&req), &[2, 3])
            .unwrap()
            .verification
            .ok
    );
}

#[test]
fn spec_generation_roundtrip_and_request_validation() {
    // Round-trip spec view + reject edits form cannot represent
    for (op, src) in [
        ("replace", "capture"),
        ("replace", "zero"),
        ("zero", "capture"),
        ("scale", "capture"),
        ("interpolate", "zero"),
        ("add-delta", "capture"),
    ] {
        let mut req = base_request();
        req.operation = op.into();
        req.source = src.into();
        req.factor = (op == "scale").then_some(0.25);
        req.alpha = (op == "interpolate").then_some(0.4);
        let cfg = cfg_of(&req);
        let text = intervention_spec_text(&cfg).unwrap();
        let fields = spec_fields(&text).unwrap();
        assert_eq!(
            (
                fields.operation.as_str(),
                fields.site.as_str(),
                fields.layer
            ),
            (op, req.site.as_str(), req.layer)
        );
        assert_eq!(check_same_experiment(&text, &text), Ok(()));
        for kind in [RunKind::Baseline, RunKind::Intervention, RunKind::Restore] {
            let (spec_text, resolved) =
                build_and_resolve_spec(&cfg, kind, "runs/gui/_test").unwrap();
            assert_eq!(
                RawExperimentSpec::from_toml_str(&spec_text)
                    .unwrap()
                    .resolve()
                    .unwrap(),
                resolved
            );
            if kind == RunKind::Restore {
                assert!(matches!(
                    resolved.interventions[0].operation,
                    InterventionOperation::RestoreOriginal
                ));
            }
        }
    }

    let text = intervention_spec_text(&cfg_of(&base_request())).unwrap();
    let check_err = |edited: &str| {
        spec_fields(edited)
            .and_then(|_| check_same_experiment(edited, &text))
            .unwrap_err()
    };
    assert_eq!(
        check_same_experiment(&text.replace("gui-intervention", "mine"), &text),
        Ok(())
    );
    assert!(check_err(&text.replace("seed = 0", "seed = 7")).contains("experiment.seed"));
    assert!(check_err(&text.replacen(
        "[[inputs]]",
        "[[inputs]]\nid = \"p2\"\ntext = \"more\"\n\n[[inputs]]",
        1
    ))
    .contains("one prompt"));
    assert!(check_err(&text.replace(
        "kind = \"prompt-final\"",
        "kind = \"absolute-token\"\nindex = 1"
    ))
    .contains("absolute-token"));
    assert!(check_err(
        &text
            .replace("kind = \"scale\"", "kind = \"restore-original\"")
            .replace("factor = 0.5\n", "")
    )
    .contains("restore-original"));
    assert!(spec_fields("schema = 1").is_err());

    // Stages, layer requirements, source ordering, zero source, matched-span, comparison keys
    assert_eq!(
        per_layer_hook_stages(),
        [
            "before-layer",
            "before-o-proj",
            "after-attention",
            "after-mlp",
            "after-layer"
        ]
    );
    assert!(hook_stages()
        .iter()
        .all(|s| per_layer_hook_stages().contains(s)
            || ["before-logits", "after-logits"].contains(s)));
    for site in ["before-logits", "after-logits"] {
        let mut r = base_request();
        r.site = site.into();
        r.layer = None;
        let (_, res) =
            build_and_resolve_spec(&cfg_of(&r), RunKind::Intervention, "runs/gui/_test").unwrap();
        assert!(matches!(res.interventions[0].layers, LayerSelector::All(_)));
    }
    let mut r = base_request();
    r.site = "before-o-proj".into();
    assert_eq!(
        build_and_resolve_spec(&cfg_of(&r), RunKind::Intervention, "runs/gui/_test")
            .unwrap()
            .1
            .interventions[0]
            .site,
        SemanticHookSite::AttentionHeads
    );

    let mut no_layer = base_request();
    no_layer.layer = None;
    assert!(parse_run_request(&no_layer).is_err());

    let mut src_ord = base_request();
    src_ord.operation = "replace".into();
    src_ord.source_layer = Some(9);
    assert!(parse_run_request(&src_ord).is_err());
    src_ord.source_layer = Some(6);
    assert!(parse_run_request(&src_ord).is_ok());

    for op in ["zero", "scale", "add-delta"] {
        let mut r = base_request();
        r.operation = op.into();
        r.source = "zero".into();
        assert!(parse_run_request(&r).is_err());
    }
    let mut span = base_request();
    span.token_kind = "matched-span".into();
    span.span_text = Some("   ".into());
    assert!(parse_run_request(&span).is_err());
    span.span_text = Some("كتاب".into());
    assert!(parse_run_request(&span).is_ok());

    let a = cfg_of(&base_request()).comparison_key();
    let mut same = base_request();
    same.operation = "zero".into();
    assert_eq!(a, cfg_of(&same).comparison_key());
    let mut diff_layer = base_request();
    diff_layer.layer = Some(11);
    assert_ne!(a, cfg_of(&diff_layer).comparison_key());
}

#[test]
fn comparison_metrics_and_landmarks() {
    use ember::v05::compare::{
        CaptureComparison, CompareResult, IdentityComparison, OutputComparison, RuntimeComparison,
        TensorMetrics,
    };
    let fixture = |captures, output: Option<OutputComparison>| CompareResult {
        bundle_a: "a".into(),
        bundle_b: "b".into(),
        identity: IdentityComparison {
            schema_compatible: true,
            semantic_hash_equal: false,
            model_hash_equal: true,
            tokenizer_hash_equal: true,
            execution_mode_equal: true,
            plan_hash_equal: true,
            input_ids_equal: true,
            prompts_equal: true,
            tokenization_equal: true,
        },
        outputs: output.into_iter().collect(),
        captures,
        interventions: Vec::new(),
        runtime: RuntimeComparison {
            decode_throughput_tps_a: None,
            decode_throughput_tps_b: None,
            prefill_throughput_tps_a: None,
            prefill_throughput_tps_b: None,
            first_token_latency_ms_a: None,
            first_token_latency_ms_b: None,
            peak_rss_kb_a: None,
            peak_rss_kb_b: None,
            scratch_bytes_a: None,
            scratch_bytes_b: None,
        },
    };
    let out = |eq, div| OutputComparison {
        input_id: "i1".into(),
        generated_tokens_equal: eq,
        generated_text_equal: eq,
        final_top1_equal: eq,
        first_divergence_step: div,
        generated_count_a: 3,
        generated_count_b: 3,
    };
    let cap = |layer, metrics: Option<TensorMetrics>| CaptureComparison {
        capture_id: GUI_LAYER_TRACE_CAPTURE_ID.into(),
        input_id: "i1".into(),
        site: SemanticHookSite::ResidualPostMlp,
        layer,
        present_in_a: true,
        present_in_b: metrics.is_some(),
        metrics,
    };

    // Empty comparison
    let empty = derive_experiment_comparison(&fixture(vec![], None), &[], &[], &[], &[]);
    assert!(empty.layers.is_empty() && empty.landmarks.peak_layer.is_none());

    // Sparse layers + non-finite filtering
    let sparse = derive_experiment_comparison(
        &fixture(
            vec![
                cap(
                    9,
                    Some(TensorMetrics {
                        shape_equal: true,
                        dtype_equal: true,
                        exact: true,
                        ..Default::default()
                    }),
                ),
                cap(4, None),
                cap(
                    1,
                    Some(TensorMetrics {
                        shape_equal: true,
                        dtype_equal: true,
                        exact: false,
                        relative_l2_difference: Some(f64::NAN),
                        cosine_similarity: Some(f64::INFINITY),
                        maximum_absolute_difference: Some(f64::NEG_INFINITY),
                        ..Default::default()
                    }),
                ),
            ],
            Some(out(true, None)),
        ),
        &[],
        &[],
        &[],
        &[],
    );
    assert_eq!(
        sparse.layers.iter().map(|l| l.layer).collect::<Vec<_>>(),
        vec![1, 4, 9]
    );
    assert_eq!(
        (
            sparse.layers[0].relative_l2_difference,
            sparse.layers[2].relative_l2_difference
        ),
        (None, Some(0.0))
    );

    // Landmarks + stable token tail + unequal lengths
    let m = |l2| TensorMetrics {
        shape_equal: true,
        dtype_equal: true,
        exact: false,
        relative_l2_difference: Some(l2),
        cosine_similarity: Some(0.9),
        maximum_absolute_difference: Some(l2),
        ..Default::default()
    };
    let lm = derive_experiment_comparison(
        &fixture(
            vec![
                cap(2, Some(m(0.0))),
                cap(5, Some(m(0.125))),
                cap(9, Some(m(0.75))),
            ],
            Some(out(false, Some(2))),
        ),
        &[10, 20, 30, 40],
        &[],
        &[10, 99, 30, 40],
        &[],
    );
    assert_eq!(
        (
            lm.landmarks.first_layer_divergence,
            lm.landmarks.peak_layer,
            lm.landmarks.peak_relative_l2,
            lm.landmarks.stable_token_tail_step
        ),
        (Some(5), Some(9), Some(0.75), Some(3))
    );
    assert_eq!(
        derive_experiment_comparison(
            &fixture(vec![], Some(out(false, Some(2)))),
            &[1, 2],
            &[],
            &[1, 9, 2],
            &[]
        )
        .landmarks
        .stable_token_tail_step,
        None
    );
    assert_eq!(
        derive_experiment_comparison(
            &fixture(vec![], Some(out(false, Some(2)))),
            &[1, 2, 3],
            &[],
            &[1, 2, 9],
            &[]
        )
        .landmarks
        .stable_token_tail_step,
        None
    );
}

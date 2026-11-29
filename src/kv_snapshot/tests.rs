use super::*;

fn target(max_seq: usize) -> KvCompatibilityTarget {
    target_with_head_dim(max_seq, 4)
}

/// A two-layer, two-KV-head llama compatibility target; shared with `kv_compare` tests.
pub(crate) fn target_with_head_dim(max_seq: usize, head_dim: usize) -> KvCompatibilityTarget {
    KvCompatibilityTarget {
        model_sha256: "aa".repeat(32),
        tokenizer_sha256: Some("bb".repeat(32)),
        architecture: "llama".into(),
        max_seq,
        layer_count: 2,
        n_kv_heads: 2,
        head_dim,
        precision: KvPrecision::F16,
        layout: KvLayout::LayerHeadPositionDimensionCompact,
        rope: KvRopeMetadata {
            layout: KvRopeLayout::AdjacentPair,
            dimension_count: head_dim,
            theta: 10_000.0,
            frequency_layout: "uniform-theta".into(),
            frequency_factors: None,
            position_origin: "absolute-zero-based".into(),
            keys_state: "post-rope".into(),
            qk_norm_order: KvQkNormOrder::AfterRope,
            has_q_norm: false,
            has_k_norm: false,
            qk_norm_epsilon: None,
        },
        value_state: "projection-output".into(),
        execution_mode: "planned".into(),
        execution_fingerprint: "dd".repeat(32),
        plan_hash: Some("cc".repeat(32)),
    }
}

fn snapshot(sequence: usize, max_seq: usize) -> KvSnapshot {
    let mut cache = KVCache::new(2, 2, 4, max_seq);
    for position in 0..sequence {
        let keys: Vec<f32> = (0..8).map(|i| position as f32 + i as f32 / 16.0).collect();
        let values: Vec<f32> = (0..8)
            .map(|i| -(position as f32) - i as f32 / 32.0)
            .collect();
        for layer in 0..2 {
            cache.append(layer, position, &keys, &values);
        }
        cache.advance_cursor();
    }
    let tokens: Vec<u32> = (0..sequence as u32).collect();
    KvSnapshot::export_native(&cache, target(max_seq), Some(&tokens), Some(7)).unwrap()
}

fn temp_dir(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "ember-kv-snapshot-{label}-{}-{}",
        std::process::id(),
        STAGING_SEQUENCE.fetch_add(1, Ordering::Relaxed)
    ))
}

#[test]
fn fingerprint_round_trip_boundaries_and_hashes() {
    use crate::plan::testkit::sample_plan;
    use crate::plan::{ExecutionMode, HookMode};

    // Fingerprint ignores capacity changes but tracks execution mode
    let small = sample_plan(ExecutionMode::Planned, HookMode::Disabled).finalize();
    let mut large = small.clone();
    large.kv.max_seq *= 2;
    large.kv.layer_stride *= 2;
    large.kv.head_stride *= 2;
    large.scratch.total_bytes *= 2;
    large.gguf.context_length *= 2;
    let large = large.finalize();
    let st = KvCompatibilityTarget::from_execution_plan(&small).unwrap();
    let lt = KvCompatibilityTarget::from_execution_plan(&large).unwrap();
    assert_eq!(st.execution_fingerprint, lt.execution_fingerprint);
    assert_ne!(st.plan_hash, lt.plan_hash);
    let rt = KvCompatibilityTarget::from_execution_plan(
        &sample_plan(ExecutionMode::Reference, HookMode::Disabled).finalize(),
    )
    .unwrap();
    assert_ne!(st.execution_fingerprint, rt.execution_fingerprint);

    // Bit-exact round trip, deterministic hashes, empty & full boundaries
    let a = snapshot(3, 5);
    let b = snapshot(3, 5);
    assert_eq!(a.manifest(), b.manifest());
    let imported = a.import_cache(&target(7)).unwrap();
    assert_eq!((imported.cursor(), imported.max_seq_len()), (3, 7));
    let exported =
        KvSnapshot::export_native(&imported, target(7), Some(&[0, 1, 2]), Some(7)).unwrap();
    assert_eq!((a.keys(), a.values()), (exported.keys(), exported.values()));

    let empty = snapshot(0, 3);
    assert!(empty.keys().is_empty() && empty.import_cache(&target(3)).unwrap().cursor() == 0);
    let full = snapshot(3, 3).import_cache(&target(3)).unwrap();
    assert_eq!(full.cursor(), full.max_seq_len());

    // Golden token-id hash & provenance match
    assert_eq!(
        hash_token_ids(&[1, 2, u32::MAX]),
        "7ba3fbe5e313572a9a6ee56956380b6a07a48019956aaf835c5d441babe7924e"
    );
    assert_ne!(hash_token_ids(&[]), hash_token_ids(&[0]));
    assert_eq!(
        snapshot(5, 8).manifest().provenance.prefix_token_ids_sha256,
        Some(hash_token_ids(&[0, 1, 2, 3, 4]))
    );
}

#[test]
fn directory_round_trip_overwrite_and_streamed_payload() {
    let root = temp_dir("roundtrip");
    let orig = snapshot(3, 5);
    orig.save_dir(&root, false).unwrap();
    let loaded = KvSnapshot::load_dir(&root).unwrap();
    assert_eq!(
        (orig.manifest(), orig.keys(), orig.values()),
        (loaded.manifest(), loaded.keys(), loaded.values())
    );
    assert_eq!(
        KvSnapshot::verify_dir(&root).unwrap(),
        orig.manifest().snapshot_hash
    );

    // Overwrite replaces verified snapshot but refuses non-snapshot dirs
    let repl = snapshot(2, 3);
    repl.save_dir(&root, true).unwrap();
    assert_eq!(
        KvSnapshot::load_dir(&root).unwrap().manifest(),
        repl.manifest()
    );
    let _ = std::fs::remove_dir_all(&root);

    let non_snap = temp_dir("non-snap");
    std::fs::create_dir(&non_snap).unwrap();
    std::fs::write(non_snap.join("keep.txt"), b"keep").unwrap();
    assert!(snapshot(1, 2).save_dir(&non_snap, true).is_err());
    assert_eq!(std::fs::read(non_snap.join("keep.txt")).unwrap(), b"keep");
    let _ = std::fs::remove_dir_all(&non_snap);

    // Streamed f16 read & hash across chunk boundary
    let sdir = temp_dir("streamed");
    std::fs::create_dir(&sdir).unwrap();
    let values: Vec<f16> = (0..(PAYLOAD_READ_CHUNK_BYTES / 2 + 1))
        .map(|i| f16::from_f32(i as f32 / 16.0 - 100.0))
        .collect();
    let bytes = f16_to_le_bytes(&values);
    let p = sdir.join(KV_KEY_FILE);
    std::fs::write(&p, &bytes).unwrap();
    let read_back = read_f16_file(&p, bytes.len() as u64).unwrap();
    assert_eq!(read_back, values);
    assert_eq!(hash_f16_le(&read_back), sha256_hex(&bytes));
    let _ = std::fs::remove_dir_all(&sdir);
}

#[test]
fn tampering_corruption_limits_and_malformed_fail() {
    // Duplicate JSON keys & in-memory manifest tampering
    let mut snap = snapshot(1, 2);
    let mut dup = serde_json::to_vec(snap.manifest()).unwrap();
    dup.pop();
    dup.extend_from_slice(br#","schema":"ember.kv-snapshot.v1"}"#);
    assert!(KvSnapshotManifest::from_json_bytes(&dup).is_err());
    snap.manifest.provenance.resume_token_id = Some(123);
    assert!(snap.verify().is_err());

    // Truncated / corrupted / extra payload bytes
    for mode in ["truncated", "corrupted", "extra"] {
        let root = temp_dir(mode);
        snapshot(3, 5).save_dir(&root, false).unwrap();
        let p = root.join(KV_KEY_FILE);
        let mut b = std::fs::read(&p).unwrap();
        match mode {
            "truncated" => {
                b.pop();
            }
            "corrupted" => b[0] ^= 0x80,
            "extra" => b.push(0),
            _ => unreachable!(),
        }
        std::fs::write(&p, b).unwrap();
        assert!(KvSnapshot::load_dir(&root).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    // Unexpected file, overflowing metadata, and allocation/live-cache limits
    let root = temp_dir("limits");
    snapshot(3, 5).save_dir(&root, false).unwrap();
    assert!(KvSnapshot::load_dir_with_limit(&root, 1).is_err());
    std::fs::write(root.join("extra.bin"), b"x").unwrap();
    assert!(KvSnapshot::load_dir(&root).is_err());
    std::fs::remove_file(root.join("extra.bin")).unwrap();
    let mp = root.join(KV_MANIFEST_FILE);
    let mut v: serde_json::Value = serde_json::from_slice(&std::fs::read(&mp).unwrap()).unwrap();
    v["layer_count"] = serde_json::json!(usize::MAX);
    std::fs::write(&mp, serde_json::to_vec(&v).unwrap()).unwrap();
    assert!(KvSnapshot::load_dir(&root).is_err());
    let _ = std::fs::remove_dir_all(&root);

    let cand = target(100);
    let live = cand.live_cache_bytes().unwrap();
    assert!(snapshot(1, 2)
        .import_cache_with_limit(&cand, live - 1)
        .is_err());
    assert_eq!(
        snapshot(1, 2)
            .import_cache_with_limit(&cand, live)
            .unwrap()
            .max_seq_len(),
        100
    );
}

#[test]
fn normalize_path_and_output_guards() {
    let cwd = std::env::current_dir().unwrap();
    assert_eq!(
        normalize_path(Path::new("foo/./bar")).unwrap(),
        cwd.join("foo/bar")
    );
    assert_eq!(
        normalize_path(Path::new("foo/../baz")).unwrap(),
        cwd.join("baz")
    );
    let escaped = normalize_path(Path::new(&format!(
        "{}/a/b/c/../../../../../etc/passwd",
        cwd.display()
    )))
    .unwrap();
    assert!(
        !escaped.to_string_lossy().contains("..") && !escaped.to_string_lossy().contains("/./")
    );
    assert_eq!(
        normalize_path(Path::new(&format!("{}/a/b/c", cwd.display()))).unwrap(),
        normalize_path(Path::new(&format!("{}/a/./b/./c/./", cwd.display()))).unwrap()
    );

    for bad in [".", "./", "././.", "foo/.."] {
        assert!(reject_dangerous_snapshot_output(Path::new(bad)).is_err());
    }
    let parent_via = format!("{}/sub/..", cwd.parent().unwrap().display());
    assert!(reject_dangerous_snapshot_output(Path::new(&parent_via)).is_err());
    assert!(reject_dangerous_snapshot_output(Path::new("snapshots/out")).is_ok());
}

#[test]
fn strict_compatibility_rejects_every_semantic_mismatch() {
    let check = |mutator: &dyn Fn(&mut KvCompatibilityTarget), reason: &str| {
        let s = snapshot(3, 5);
        let mut c = target(5);
        mutator(&mut c);
        let rep = s.compatibility_report(&c);
        assert!(
            !rep.compatible && rep.reasons.iter().any(|r| r.contains(reason)),
            "{reason}: {:?}",
            rep.reasons
        );
        assert!(s.import_cache(&c).is_err());
    };
    check(&|t| t.model_sha256 = "dd".repeat(32), "model SHA");
    check(&|t| t.architecture = "qwen2".into(), "architecture");
    check(&|t| t.head_dim = 6, "head dimension");
    check(&|t| t.n_kv_heads = 1, "KV head count");
    check(&|t| t.layer_count = 3, "layer count");
    check(&|t| t.max_seq = 2, "exceeds target");
    check(&|t| t.rope.layout = KvRopeLayout::SplitHalf, "RoPE layout");
    check(
        &|t| t.rope.qk_norm_order = KvQkNormOrder::BeforeRope,
        "QK norm order",
    );
    check(&|t| t.tokenizer_sha256 = Some("dd".repeat(32)), "tokenizer");
    check(&|t| t.execution_mode = "reference".into(), "execution mode");
}

#[cfg(test)]
mod llama_model_tests {
    use crate::backend::CpuBackend;
    use crate::kv_snapshot::{KvCompatibilityTarget, KvSnapshot};
    use crate::model::ForwardModel;
    use crate::plan::{ExecutionMode, HookMode};

    #[test]
    fn kv_snapshot_same_model_replay_is_bit_exact() {
        let model = crate::llama::testkit::q8_llama_without_fast_decode(2);
        model.set_execution_mode(ExecutionMode::Planned);
        let backend = CpuBackend;
        let capacity = 8;
        let prompt = [3u32, 1, 7];
        let (mh, th) = ("aa".repeat(32), "bb".repeat(32));
        let plan = model
            .execution_plan(
                ExecutionMode::Planned,
                HookMode::Disabled,
                &[],
                capacity,
                Some(&mh),
                Some(&th),
            )
            .unwrap();
        let target = KvCompatibilityTarget::from_execution_plan(&plan).unwrap();

        let mut native_cache = model.create_cache(&backend, capacity);
        let mut native_logits = ForwardModel::forward_last_logits_with_cache(
            &model,
            &backend,
            &prompt,
            &mut native_cache,
            0,
        )
        .unwrap();

        let mut src_cache = model.create_cache(&backend, capacity);
        let mut replay_logits = ForwardModel::forward_last_logits_with_cache(
            &model,
            &backend,
            &prompt,
            &mut src_cache,
            0,
        )
        .unwrap();
        assert_eq!(native_logits.data(), replay_logits.data());
        let resume = crate::sampler::argmax_token(replay_logits.data()) as u32;
        let exported =
            KvSnapshot::export_native(&src_cache, target.clone(), Some(&prompt), Some(resume))
                .unwrap();
        let root = super::temp_dir("replay");
        exported.save_dir(&root, false).unwrap();
        drop(src_cache);

        let loaded = KvSnapshot::load_dir(&root).unwrap();
        assert_eq!(
            loaded.manifest().snapshot_hash,
            exported.manifest().snapshot_hash
        );
        let mut replay_cache = loaded.import_cache(&target).unwrap();

        let mut last_tok = 0u32;
        for step in 0..4 {
            assert_eq!(native_logits.data(), replay_logits.data(), "step {step}");
            last_tok = crate::sampler::argmax_token(replay_logits.data()) as u32;
            if step + 1 < 4 {
                let (ns, rs) = (native_cache.cursor(), replay_cache.cursor());
                native_logits = ForwardModel::forward_last_logits_with_cache(
                    &model,
                    &backend,
                    &[last_tok],
                    &mut native_cache,
                    ns,
                )
                .unwrap();
                replay_logits = ForwardModel::forward_last_logits_with_cache(
                    &model,
                    &backend,
                    &[last_tok],
                    &mut replay_cache,
                    rs,
                )
                .unwrap();
            }
        }

        // Subsequent planned decode remains allocation-bounded
        let pos = replay_cache.cursor();
        let (res, allocs) = crate::alloc_counter::count_allocations(|| {
            ForwardModel::forward_last_logits_with_cache(
                &model,
                &backend,
                &[last_tok],
                &mut replay_cache,
                pos,
            )
        });
        res.unwrap();
        assert!(
            allocs <= 3 && model.has_planned_session(),
            "allocs={allocs}"
        );
        let _ = std::fs::remove_dir_all(root);
    }
}

use super::*;
use crate::v05::testutil::{self, temp_root};
use crate::v05::token_select::TokenSelector;

thread_local! {
    static OPENS: std::cell::RefCell<BTreeMap<PathBuf, usize>> =
        const { std::cell::RefCell::new(BTreeMap::new()) };
}

pub(super) fn note_open(path: &Path) {
    OPENS.with(|opens| *opens.borrow_mut().entry(path.to_path_buf()).or_insert(0) += 1);
}

fn take_opens() -> BTreeMap<PathBuf, usize> {
    OPENS.with(|opens| std::mem::take(&mut *opens.borrow_mut()))
}

fn failed_names(report: &VerificationReport) -> Vec<&str> {
    report
        .checks
        .iter()
        .filter(|check| !check.ok)
        .map(|check| check.name.as_str())
        .collect()
}

fn read_semantic_manifest(root: &Path) -> Result<SemanticManifest, String> {
    parse_semantic_manifest(&std::fs::read(root.join("semantic-manifest.json")).unwrap())
}

fn rewrite_checksums(root: &Path, manifest: &BundleManifest) {
    let checksums = manifest
        .files
        .iter()
        .filter(|name| !matches!(name.as_str(), "checksums.sha256" | "verification.json"))
        .map(|name| {
            format!(
                "{}  {name}\n",
                sha256_hex(&std::fs::read(root.join(name)).unwrap())
            )
        })
        .collect::<String>();
    std::fs::write(root.join("checksums.sha256"), checksums).unwrap();
}

fn reseal(root: &Path, semantic: &mut SemanticManifest) {
    for (name, checksum) in &mut semantic.payloads {
        *checksum = sha256_hex(&std::fs::read(root.join(name)).unwrap());
    }
    let bytes = crate::v05::manifest::canonical_json(semantic).unwrap();
    std::fs::write(root.join("semantic-manifest.json"), &bytes).unwrap();
    let path = root.join("manifest.json");
    let mut manifest: BundleManifest =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    manifest.semantic_hash = BundleIdentity::semantic_hash(semantic).unwrap();
    let mut inventory = semantic.payloads.clone();
    inventory.insert("semantic-manifest.json".into(), sha256_hex(&bytes));
    manifest.payload_hash = BundleIdentity::payload_hash(&inventory).unwrap();
    std::fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    rewrite_checksums(root, &manifest);
}

fn assert_verification_failure(tag: &str, mutate: impl FnOnce(&Path), expect_failed: &[&str]) {
    let root = testutil::sample_bundle(tag);
    mutate(&root);
    let report = verify_bundle(&root, &VerifyOptions::default()).unwrap();
    assert!(!report.ok);
    let names = failed_names(&report);
    for expected in expect_failed {
        assert!(
            names.contains(expected),
            "missing {expected:?} among {names:?}"
        );
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn helpers_short_hash_and_selection_consistency() {
    assert_eq!(super::short_hash("0123456789abcdef"), "0123456789ab");
    assert_eq!(super::short_hash(""), "");
    assert_eq!(super::short_hash("abc"), "abc");
    assert_eq!(super::short_hash("0123456789aé-tail"), "0123456789aé");

    let mut record = testutil::sample_selection_record(TokenSelector::GeneratedStep { step: 1 });
    record.selected_indices = vec![1];
    assert!(super::selection_consistency(&record).is_none());
    for invalid in [vec![], vec![0], vec![2], vec![1, 1]] {
        record.selected_indices = invalid;
        assert!(super::selection_consistency(&record).is_some());
    }
    record.selector = TokenSelector::GeneratedStep { step: 3 };
    record.selected_indices = vec![3];
    assert!(super::selection_consistency(&record).is_none());
    for bad in [
        TokenSelector::GeneratedStep { step: 0 },
        TokenSelector::GeneratedStep { step: usize::MAX },
        TokenSelector::PromptFinal,
    ] {
        record.selector = bad;
        assert!(super::selection_consistency(&record).is_some());
    }
}

#[test]
fn valid_read_only_read_once_and_forged_report() {
    // Valid bundle verifies read-only and never creates verification.json
    let root = testutil::sample_bundle("valid-ro");
    let before: Vec<_> = std::fs::read_dir(&root)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o555)).unwrap();
    }
    let report = verify_bundle(&root, &VerifyOptions::default()).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    assert!(
        report.ok && report.checks.len() == 22,
        "{:?}",
        report.checks
    );
    assert!(!root.join("verification.json").exists());
    let after: Vec<_> = std::fs::read_dir(&root)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(before, after);

    // Read-once source load returns checked bytes insulated from post-verify tampering
    take_opens();
    let loaded = load_bundle_for_source(&root).unwrap();
    let opens = take_opens();
    assert!(opens.values().all(|&c| c <= 1), "{opens:?}");
    let outputs = loaded.file("outputs.jsonl").unwrap().to_vec();
    std::fs::write(root.join("outputs.jsonl"), b"tampered\n").unwrap();
    std::fs::write(root.join("captures/tensors.safetensors"), b"x").unwrap();
    assert_eq!(loaded.file("outputs.jsonl").unwrap(), outputs.as_slice());
    assert_eq!(
        loaded
            .tensor_f32_by_name("cap-1/i1/residual-post-mlp/0")
            .unwrap(),
        testutil::sample_rows()
    );
    let _ = std::fs::remove_dir_all(&root);

    // Forged verification.json warns on valid bundle, cannot mask corruption, cannot be listed
    let forged = serde_json::json!({
        "bundle_schema": BUNDLE_SCHEMA_V1, "ok": true, "semantic_hash": "0",
        "payload_hash": "0", "checks": [], "warnings": [], "timestamp": "x",
    });
    let root = testutil::sample_bundle("forged-report");
    std::fs::write(root.join("verification.json"), forged.to_string()).unwrap();
    let report = verify_bundle(&root, &VerifyOptions::default()).unwrap();
    assert!(
        report.ok
            && report
                .warnings
                .iter()
                .any(|w| w.contains("verification.json"))
    );
    let mut bytes = std::fs::read(root.join("outputs.jsonl")).unwrap();
    bytes.push(b'\n');
    std::fs::write(root.join("outputs.jsonl"), bytes).unwrap();
    assert!(!verify_bundle(&root, &VerifyOptions::default()).unwrap().ok);
    let _ = std::fs::remove_dir_all(&root);

    assert_verification_failure(
        "listed-report",
        |root| {
            std::fs::write(root.join("verification.json"), forged.to_string()).unwrap();
            let path = root.join("manifest.json");
            let mut m: BundleManifest =
                serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            m.files.push("verification.json".into());
            std::fs::write(&path, serde_json::to_vec(&m).unwrap()).unwrap();
        },
        &["bundle file inventory"],
    );
}

#[test]
fn resolved_experiment_and_semantic_anchor() {
    let fixture = |name: &str| {
        std::fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/bundle-v050")
                .join(name),
        )
        .unwrap()
    };
    let spec = String::from_utf8(fixture("experiment.toml")).unwrap();
    let resolved = fixture("resolved-experiment.json");
    let semantic = parse_semantic_manifest(&fixture("semantic-manifest.json")).unwrap();
    assert_eq!(
        bind_resolved_experiment(&spec, &resolved, &semantic)
            .unwrap()
            .generation
            .max_new_tokens,
        8
    );
    let edit = |change: &dyn Fn(&mut serde_json::Value)| {
        let mut v: serde_json::Value = serde_json::from_slice(&resolved).unwrap();
        change(&mut v);
        bind_resolved_experiment(&spec, &serde_json::to_vec(&v).unwrap(), &semantic)
    };
    for change in [
        &(|v: &mut serde_json::Value| v["generation"]["max_new_tokens"] = 4096.into())
            as &dyn Fn(&mut serde_json::Value),
        &|v| v["generation"]["temperature"] = 1.5.into(),
        &|v| v["model"]["tokenizer"] = "/elsewhere/tokenizer.json".into(),
        &|v| v["model"]["tokenizer_expected_sha256"] = "".into(),
        &|v| v["output"]["overwrite"] = true.into(),
    ] {
        assert!(edit(change).unwrap_err().contains("hashed experiment.toml"));
    }
    assert!(edit(&|v| v["execution"]["mode"] = "planned".into())
        .unwrap_err()
        .contains("semantic manifest"));
    assert!(edit(&|v| v["execution"]["threads"] = 2.into()).is_ok());
    assert!(edit(&|v| v["output"]["directory"] = "runs/x".into()).is_ok());
    assert!(bind_resolved_experiment(
        &spec.replace("max_new_tokens = 8", "max_new_tokens = 9"),
        &resolved,
        &semantic
    )
    .is_err());

    // External semantic-hash anchor rejects a resealed bundle
    let root = testutil::sample_bundle("anchor");
    let original = verify_bundle(&root, &VerifyOptions::default()).unwrap();
    let anchored = |h: &str| VerifyOptions {
        expected_semantic_hash: Some(h.to_string()),
        ..VerifyOptions::default()
    };
    assert!(
        verify_bundle(&root, &anchored(&original.semantic_hash.to_uppercase()))
            .unwrap()
            .ok
    );
    let mut sem = read_semantic_manifest(&root).unwrap();
    sem.experiment.name = "edited".into();
    reseal(&root, &mut sem);
    assert!(verify_bundle(&root, &VerifyOptions::default()).unwrap().ok);
    let rep = verify_bundle(&root, &anchored(&original.semantic_hash)).unwrap();
    assert_eq!(failed_names(&rep), ["semantic hash anchor"]);
    assert!(load_verified_bundle(&root, &anchored(&original.semantic_hash)).is_err());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn resealed_schema_plan_and_uncovered_content_fail() {
    // Extra listed file outside semantic payloads
    let root = testutil::sample_bundle("uncovered-file");
    let orig = verify_bundle(&root, &VerifyOptions::default()).unwrap();
    std::fs::write(root.join("notes.md"), "trust me\n").unwrap();
    let mut manifest: BundleManifest =
        serde_json::from_slice(&std::fs::read(root.join("manifest.json")).unwrap()).unwrap();
    manifest.files.push("notes.md".into());
    manifest.files.sort();
    std::fs::write(
        root.join("manifest.json"),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
    let mut sem = read_semantic_manifest(&root).unwrap();
    reseal(&root, &mut sem);
    let anchored = VerifyOptions {
        expected_semantic_hash: Some(orig.semantic_hash),
        ..VerifyOptions::default()
    };
    assert_eq!(
        failed_names(&verify_bundle(&root, &anchored).unwrap()),
        ["semantic payload checksums"]
    );
    let _ = std::fs::remove_dir_all(&root);

    // Unknown field in semantic-manifest.json
    let root = testutil::sample_bundle("unknown-field");
    let orig = verify_bundle(&root, &VerifyOptions::default()).unwrap();
    let mut sem = read_semantic_manifest(&root).unwrap();
    reseal(&root, &mut sem);
    let mut val: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("semantic-manifest.json")).unwrap())
            .unwrap();
    val["model"]["note"] = "unchecked".into();
    let bytes = crate::v05::manifest::canonical_json(&val).unwrap();
    std::fs::write(root.join("semantic-manifest.json"), &bytes).unwrap();
    let mut m: BundleManifest =
        serde_json::from_slice(&std::fs::read(root.join("manifest.json")).unwrap()).unwrap();
    let mut inv = sem.payloads.clone();
    inv.insert("semantic-manifest.json".into(), sha256_hex(&bytes));
    m.payload_hash = BundleIdentity::payload_hash(&inv).unwrap();
    std::fs::write(root.join("manifest.json"), serde_json::to_vec(&m).unwrap()).unwrap();
    rewrite_checksums(&root, &m);
    let anchored = VerifyOptions {
        expected_semantic_hash: Some(orig.semantic_hash),
        ..VerifyOptions::default()
    };
    assert_eq!(
        failed_names(&verify_bundle(&root, &anchored).unwrap()),
        ["semantic manifest fields"]
    );
    let _ = std::fs::remove_dir_all(&root);

    // Unknown nested contracts & stored plan schema/identity mismatches
    for field in ["experiment schema", "hook schema", "plan schema"] {
        let root = testutil::sample_bundle("unknown-contract");
        let mut sem = read_semantic_manifest(&root).unwrap();
        match field {
            "experiment schema" => sem.experiment_schema = "ember.experiment.v2".into(),
            "hook schema" => sem.hook_schema = 2,
            "plan schema" => sem.plan_schema = 2,
            _ => unreachable!(),
        }
        reseal(&root, &mut sem);
        let rep = verify_bundle(&root, &VerifyOptions::default()).unwrap();
        assert_eq!(failed_names(&rep), [field]);
        assert!(load_bundle_for_source(&root).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }
    for change_schema in [false, true] {
        let root = testutil::sample_bundle("plan-contract");
        let mut sem = read_semantic_manifest(&root).unwrap();
        let expected = if change_schema {
            let p = root.join("execution-plan.json");
            let mut plan: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
            plan["schema_version"] = serde_json::json!(2);
            sem.execution.plan_hash = testutil::fixture_plan_hash(&mut plan);
            std::fs::write(p, serde_json::to_vec(&plan).unwrap()).unwrap();
            "execution plan schema"
        } else {
            sem.execution.plan_hash = "0".repeat(64);
            "execution plan identity"
        };
        reseal(&root, &mut sem);
        assert_eq!(
            failed_names(&verify_bundle(&root, &VerifyOptions::default()).unwrap()),
            [expected]
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}

#[test]
fn bundle_tampering_and_corruption_fail() {
    assert_verification_failure(
        "extra-file",
        |r| {
            std::fs::write(r.join("unindexed.bin"), b"extra").unwrap();
        },
        &["bundle file inventory"],
    );

    assert_verification_failure(
        "missing-checksum",
        |r| {
            let p = r.join("checksums.sha256");
            let kept: Vec<_> = std::fs::read_to_string(&p)
                .unwrap()
                .lines()
                .filter(|l| !l.ends_with("  outputs.jsonl"))
                .map(str::to_owned)
                .collect();
            std::fs::write(p, kept.join("\n")).unwrap();
        },
        &["checksums"],
    );

    assert_verification_failure(
        "corrupt",
        |r| {
            let p = r.join("captures/tensors.safetensors");
            let mut b = std::fs::read(&p).unwrap();
            *b.last_mut().unwrap() ^= 0xFF;
            std::fs::write(p, b).unwrap();
        },
        &["checksums", "tensor payload"],
    );

    assert_verification_failure(
        "removed",
        |r| {
            std::fs::remove_file(r.join("captures/index.jsonl")).unwrap();
        },
        &["required files"],
    );

    assert_verification_failure(
        "altered",
        |r| {
            let p = r.join("semantic-manifest.json");
            let mut v: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
            v["experiment"]["name"] = serde_json::json!("tampered");
            std::fs::write(p, serde_json::to_vec_pretty(&v).unwrap()).unwrap();
        },
        &["semantic hash"],
    );

    assert_verification_failure(
        "extra-tensor",
        |r| {
            let extra = crate::v05::safetensors::serialize(&[
                crate::v05::safetensors::TensorData {
                    name: "cap-1/i1/residual-post-mlp/0",
                    dtype: crate::v05::safetensors::TensorDType::F32,
                    shape: &[1, 4],
                    bytes: &[0u8; 16],
                },
                crate::v05::safetensors::TensorData {
                    name: "rogue/i1/residual-post-mlp/0",
                    dtype: crate::v05::safetensors::TensorDType::F32,
                    shape: &[1, 4],
                    bytes: &[0u8; 16],
                },
            ])
            .unwrap();
            std::fs::write(r.join("captures/tensors.safetensors"), extra).unwrap();
            let mut sem = read_semantic_manifest(r).unwrap();
            reseal(r, &mut sem);
        },
        &["tensor payload"],
    );

    assert_verification_failure(
        "dup-tensor-name",
        |r| {
            let p = r.join("captures/index.jsonl");
            let text = std::fs::read_to_string(&p).unwrap();
            let mut entry: serde_json::Value =
                serde_json::from_str(text.lines().next().unwrap()).unwrap();
            entry["capture_id"] = "shadow".into();
            entry["shape"] = serde_json::json!([9, 9]);
            std::fs::write(&p, format!("{entry}\n{text}")).unwrap();
            let mut sem = read_semantic_manifest(r).unwrap();
            reseal(r, &mut sem);
        },
        &["tensor payload"],
    );

    assert_verification_failure(
        "traversal-oracle",
        |r| {
            let victim = r.parent().unwrap().join("ember-victim.txt");
            std::fs::write(&victim, b"secret").unwrap();
            let h = sha256_hex(b"secret");
            let p = r.join("checksums.sha256");
            let mut text = std::fs::read_to_string(&p).unwrap();
            text.push_str(&format!("{h}  ../ember-victim.txt\n"));
            std::fs::write(p, text).unwrap();
        },
        &["checksums"],
    );

    // Duplicate checksum path & incomplete bundle
    let root = testutil::sample_bundle("dup-checksum");
    let p = root.join("checksums.sha256");
    let mut text = std::fs::read_to_string(&p).unwrap();
    let first = text.lines().next().unwrap().to_owned();
    text.push_str(&first);
    text.push('\n');
    std::fs::write(p, text).unwrap();
    assert!(verify_bundle(&root, &VerifyOptions::default())
        .unwrap_err()
        .contains("repeats path"));
    let _ = std::fs::remove_dir_all(&root);

    let incomplete = temp_root("incomplete");
    std::fs::create_dir_all(&incomplete).unwrap();
    std::fs::write(incomplete.join("manifest.json"), b"{}").unwrap();
    if let Ok(r) = verify_bundle(&incomplete, &VerifyOptions::default()) {
        assert!(!r.ok);
    }
    let _ = std::fs::remove_dir_all(&incomplete);
}

#[cfg(unix)]
#[test]
fn symlinks_are_rejected_for_files_and_dirs() {
    let root = testutil::sample_bundle("folder-symlink");
    assert!(open_regular_file(&root, "captures/tensors.safetensors").is_ok());
    let outside = root.with_extension("outside");
    let _ = std::fs::remove_dir_all(&outside);
    std::fs::rename(root.join("captures"), &outside).unwrap();
    std::os::unix::fs::symlink(&outside, root.join("captures")).unwrap();
    assert!(open_regular_file(&root, "captures/tensors.safetensors")
        .unwrap_err()
        .contains("symlink"));
    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::remove_dir_all(&outside);

    for name in [
        "manifest.json",
        "captures/tensors.safetensors",
        "verification.json",
    ] {
        let root = testutil::sample_bundle("symlink");
        let path = root.join(name);
        if path.exists() {
            std::fs::remove_file(&path).unwrap();
        }
        std::os::unix::fs::symlink(root.join("absent-external-target"), &path).unwrap();
        assert!(verify_bundle(&root, &VerifyOptions::default())
            .unwrap_err()
            .contains("symlink"));
        let _ = std::fs::remove_dir_all(&root);
    }
}

#[test]
fn deep_metadata_and_model_hash_checks() {
    fn put_str(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value.as_bytes());
    }
    let root = temp_root("metadata.gguf");
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.extend_from_slice(&5u64.to_le_bytes());
    put_str(&mut bytes, "tokenizer.ggml.tokens");
    bytes.extend_from_slice(&9u32.to_le_bytes());
    bytes.extend_from_slice(&8u32.to_le_bytes());
    bytes.extend_from_slice(&2u64.to_le_bytes());
    put_str(&mut bytes, "hello");
    put_str(&mut bytes, "كتاب");
    put_str(&mut bytes, "tokenizer.ggml.add_bos_token");
    bytes.extend_from_slice(&7u32.to_le_bytes());
    bytes.push(1);
    put_str(&mut bytes, "general.architecture");
    bytes.extend_from_slice(&8u32.to_le_bytes());
    put_str(&mut bytes, "llama");
    put_str(&mut bytes, "llama.block_count");
    bytes.extend_from_slice(&4u32.to_le_bytes());
    bytes.extend_from_slice(&16u32.to_le_bytes());
    put_str(&mut bytes, "other.block_count");
    bytes.extend_from_slice(&4u32.to_le_bytes());
    bytes.extend_from_slice(&99u32.to_le_bytes());
    std::fs::write(&root, &bytes).unwrap();
    assert_eq!(read_gguf_summary(&root).unwrap(), ("llama".into(), 16));
    bytes.pop();
    std::fs::write(&root, &bytes).unwrap();
    assert!(read_gguf_summary(&root).is_err());
    let _ = std::fs::remove_file(&root);

    let mut reader = std::io::Cursor::new(vec![0u8; 8]);
    assert!(skip_gguf_bytes(&mut reader, 9, 8).is_err());
    reader.set_position(4);
    assert!(skip_gguf_bytes(&mut reader, u64::MAX, 8).is_err());

    let b = testutil::sample_bundle("deep");
    let fake_model = temp_root("fake-model.gguf");
    std::fs::write(&fake_model, b"not a model").unwrap();
    let rep = verify_bundle(
        &b,
        &VerifyOptions {
            model_path: Some(fake_model.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!rep.ok && failed_names(&rep).contains(&"deep model sha256"));
    let _ = std::fs::remove_file(&fake_model);
    let _ = std::fs::remove_dir_all(&b);
}

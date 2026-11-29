#[path = "common/mod.rs"]
mod common;

use ember::backend::{AttentionSpec, Backend, CachedAttentionSpec, CpuBackend};
use ember::loader::{load_gguf, load_gguf_from_reader, GgufValue, LoadedTensor};
use ember::quant::{QuantizedWeight, Q8_0_TYPE_SIZE};
use ember::tensor::CpuTensor;
use half::f16;
use std::io::Cursor;

#[test]
fn tensor_ops_and_edge_cases() {
    let a = CpuTensor::from_data(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let b = CpuTensor::from_data(vec![3, 2], vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
    let c = a.matmul(&b);
    assert_eq!(c.shape(), &[2, 2]);
    for (got, exp) in c.data().iter().zip([58.0, 64.0, 139.0, 154.0]) {
        assert!((got - exp).abs() < 1e-5);
    }

    // Softmax: extreme values + all-masked uniform fallback
    let extreme = CpuTensor::from_data(vec![1, 3], vec![1e10, -1e10, 0.0]).softmax();
    assert!((extreme.data().iter().sum::<f32>() - 1.0).abs() < 1e-5);
    let masked = CpuTensor::from_data(vec![1, 4], vec![f32::NEG_INFINITY; 4]).softmax();
    assert!(masked.data().iter().all(|&v| (v - 0.25).abs() < 1e-5));

    // LayerNorm constant input -> 0
    let ln = CpuTensor::from_data(vec![1, 4], vec![10.0; 4]).layer_norm(
        &CpuTensor::from_data(vec![4], vec![1.0; 4]),
        &CpuTensor::from_data(vec![4], vec![0.0; 4]),
        1e-5,
    );
    assert!(ln.data().iter().all(|&v| v.abs() < 1e-5));

    // GELU, slice_cols, index_select, assign_row, empty tensor
    let g = CpuTensor::from_data(vec![1, 4], vec![0.0, 1.0, -1.0, 2.0]).gelu();
    for (got, exp) in g.data().iter().zip([0.0, 0.841192, -0.158808, 1.95403]) {
        assert!((got - exp).abs() < 1e-3);
    }
    let m = CpuTensor::from_data(vec![2, 4], (1..=8).map(|v| v as f32).collect());
    assert_eq!(m.slice_cols(1, 3).data(), &[2.0, 3.0, 6.0, 7.0]);
    assert_eq!(m.index_select(1).unwrap().data(), &[5.0, 6.0, 7.0, 8.0]);
    let mut dst = CpuTensor::zeroes(&[2, 4]);
    dst.assign_row(1, &CpuTensor::from_data(vec![4], vec![1.0, 2.0, 3.0, 4.0]));
    assert_eq!(&dst.data()[4..8], &[1.0, 2.0, 3.0, 4.0]);
    assert!(CpuTensor::zeroes(&[0]).is_empty());
}

#[test]
fn backend_row_and_attention_ops() {
    let backend = CpuBackend;
    let table = CpuTensor::from_data(
        vec![4, 3],
        vec![
            1.0, 2.0, 3.0, 10.0, 20.0, 30.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0,
        ],
    );
    let pos = CpuTensor::from_data(
        vec![4, 3],
        vec![0.1, 0.2, 0.3, 1.0, 1.0, 1.0, 0.4, 0.5, 0.6, 2.0, 2.0, 2.0],
    );
    let mut dst = CpuTensor::zeroes(&[2, 3]);
    backend
        .assign_row_from_table(&mut dst, 0, &table, 2)
        .unwrap();
    backend
        .assign_row_sum_from_tables(&mut dst, 1, &table, 1, &pos, 3)
        .unwrap();
    assert_eq!(dst.data(), &[4.0, 5.0, 6.0, 12.0, 22.0, 32.0]);
    assert_eq!(
        backend.row_as_2d(&table, 1).unwrap().data(),
        &[10.0, 20.0, 30.0]
    );

    // Causal & cached causal attention
    let q = CpuTensor::from_data(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]);
    let v = CpuTensor::from_data(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let out = backend
        .causal_attention(
            &q,
            &q,
            &v,
            AttentionSpec {
                n_heads: 1,
                n_kv_heads: 1,
                head_dim: 2,
                block_boundaries: None,
            },
        )
        .unwrap();
    assert_eq!(out.shape(), &[2, 2]);
    assert!((out.data()[0] - 1.0).abs() < 1e-5 && (out.data()[1] - 2.0).abs() < 1e-5);
    assert!(out.data()[2] > 1.0 && out.data()[2] < 3.0);

    let q1 = CpuTensor::from_data(vec![1, 2], vec![0.0, 1.0]);
    let cached_k = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0].map(f16::from_f32);
    let cached_v = [1.0, 2.0, 3.0, 4.0, 0.0, 0.0].map(f16::from_f32);
    let spec = CachedAttentionSpec {
        n_heads: 1,
        n_kv_heads: 1,
        head_dim: 2,
        max_seq_len: 3,
        total_seq_len: 2,
    };
    let cached = backend
        .cached_causal_attention(&q1, &cached_k, &cached_v, spec)
        .unwrap();
    let mut scratch = Vec::with_capacity(3);
    let scratch_out = backend
        .cached_causal_attention_with_scratch(&q1, &cached_k, &cached_v, spec, &mut scratch)
        .unwrap();
    assert_eq!(scratch_out, cached);
}

/// Single-token forward pass through a real GGUF (referenced by model-gated.yml).
#[test]
fn test_model_forward_pass() {
    use ember::model::Gpt2;

    let path = match common::gate("EMBER_FORWARD_REQUIRED", None, &["EMBER_FORWARD_MODEL"]) {
        Err(why) => panic!("ember forward pass: {why}"),
        Ok(Some(paths)) => paths[0].clone(),
        Ok(None) if std::path::Path::new("gpt2.Q8_0.gguf").exists() => "gpt2.Q8_0.gguf".into(),
        Ok(None) => {
            eprintln!("skipping model test: set EMBER_FORWARD_MODEL (or add gpt2.Q8_0.gguf)");
            return;
        }
    };

    let loader = load_gguf(&path).expect("failed to load model");
    let architecture = ember::loader::resolve_generation_architecture("auto", &loader)
        .expect("unsupported architecture");
    let backend = CpuBackend;
    let logits = match architecture.as_str() {
        "gpt2" => Gpt2::from_loader(loader)
            .expect("failed to build model")
            .forward(&backend, &[15496]),
        "llama" | "qwen3" => ember::llama::Llama::from_loader_with_max_seq_len(loader, Some(64))
            .expect("failed to build model")
            .forward(&backend, &[15496]),
        other => panic!("test_model_forward_pass does not cover architecture '{other}'"),
    }
    .expect("forward pass failed");

    let shape = backend.shape(&logits);
    assert_eq!(shape.len(), 2);
    assert_eq!(shape[0], 1);
    assert!(shape[1] > 50000);
    let data = backend.data(&logits);
    assert!(data.iter().all(|v| v.is_finite()) && data.iter().any(|&v| v != 0.0));
}

#[test]
fn tokenizer_roundtrip_and_offsets() {
    for path in [
        "tokenizer.json",
        "tokenizer-gpt2.json",
        "tokenizer-qwen3.json",
        "tokenizer-gemma4.json",
    ] {
        if !std::path::Path::new(path).exists() {
            continue;
        }
        let tok = ember::tokenizer::EmberTokenizer::from_file(path)
            .unwrap_or_else(|err| panic!("failed to load {path}: {err}"));
        assert!(tok.vocab_size() > 0);
        let ids = tok.encode("hello world").unwrap();
        let decoded = tok.decode(&ids).unwrap().to_lowercase();
        assert!(decoded.contains("hello") && decoded.contains("world"));

        let (offset_ids, offsets) = tok.encode_with_offsets("hello world").unwrap();
        assert_eq!(offset_ids, ids);
        assert_eq!(offsets.len(), offset_ids.len());
        if tok.bos_token_id().is_some() {
            assert_eq!(offsets.first(), Some(&(0, 0)));
        }
    }
}

fn build_single_tensor_gguf(
    model_name: &str,
    dtype: u32,
    dims: &[u64],
    tensor_bytes: &[u8],
) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&0x46554747u32.to_le_bytes());
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());

    let key = b"general.name";
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(key);
    buf.extend_from_slice(&8u32.to_le_bytes());
    let val = model_name.as_bytes();
    buf.extend_from_slice(&(val.len() as u64).to_le_bytes());
    buf.extend_from_slice(val);

    let tname = b"test.weight";
    buf.extend_from_slice(&(tname.len() as u64).to_le_bytes());
    buf.extend_from_slice(tname);
    buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for dim in dims {
        buf.extend_from_slice(&dim.to_le_bytes());
    }
    buf.extend_from_slice(&dtype.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());

    let pos = buf.len() as u64;
    let aligned = (pos + 31) & !31;
    buf.resize(aligned as usize, 0);
    buf.extend_from_slice(tensor_bytes);
    buf
}

#[test]
fn gguf_loader_formats_and_mmap_contract() {
    // Bad magic fails
    assert!(load_gguf_from_reader(&mut Cursor::new(&[0u8; 16])).is_err());

    // F32 reader load
    let f32_bytes: Vec<u8> = (0..8).flat_map(|_| 1.0f32.to_le_bytes()).collect();
    let gguf = build_single_tensor_gguf("test", 0, &[2, 4], &f32_bytes);
    let loader = load_gguf_from_reader(&mut Cursor::new(&gguf)).unwrap();
    assert!(matches!(
        loader.metadata.get("general.name"),
        Some(GgufValue::Str(s)) if s == "test"
    ));
    let LoadedTensor::F32(t) = loader.tensors.get("test.weight").unwrap() else {
        panic!("expected F32");
    };
    assert_eq!(t.shape(), &[2, 4]);
    assert!(t.data().iter().all(|&x| (x - 1.0).abs() < 1e-6));

    // F16 preserves logical shape and widens cleanly
    let f16_bytes: Vec<u8> = (0..8)
        .flat_map(|v| f16::from_f32(v as f32).to_bits().to_le_bytes())
        .collect();
    let gguf_f16 = build_single_tensor_gguf("layout", 1, &[2, 4], &f16_bytes);
    let loader_f16 = load_gguf_from_reader(&mut Cursor::new(&gguf_f16)).unwrap();
    let LoadedTensor::Half(w) = loader_f16.tensors.get("test.weight").unwrap() else {
        panic!("expected Half");
    };
    assert_eq!(w.to_f32_tensor().shape(), &[2, 4]);
    assert_eq!(w.to_f32_tensor().data()[7], 7.0);

    // Q8_0 reader vs mmap + truncated mmap rejection
    let q8_bytes = vec![0u8; 2 * Q8_0_TYPE_SIZE];
    let gguf_q8 = build_single_tensor_gguf("q8", 8, &[32, 2], &q8_bytes);
    let reader_q8 = load_gguf_from_reader(&mut Cursor::new(&gguf_q8)).unwrap();
    let LoadedTensor::Q8_0(qw) = reader_q8.tensors.get("test.weight").unwrap() else {
        panic!("expected Q8_0");
    };
    assert_eq!(
        (qw.out_features(), qw.in_features(), qw.is_mapped()),
        (2, 32, false)
    );

    let path = std::env::temp_dir().join(format!("ember-mmap-test-{}.gguf", std::process::id()));
    std::fs::write(&path, &gguf_q8).unwrap();
    let mapped = load_gguf(&path).unwrap();
    let LoadedTensor::Q8_0(mqw) = mapped.tensors.get("test.weight").unwrap() else {
        panic!("expected mapped Q8_0");
    };
    assert!(mqw.is_mapped() && mqw.byte_len() == q8_bytes.len());

    let trunc = build_single_tensor_gguf("q8", 8, &[32, 2], &[0u8; 2 * Q8_0_TYPE_SIZE - 1]);
    std::fs::write(&path, trunc).unwrap();
    assert!(load_gguf(&path).is_err());
    let _ = std::fs::remove_file(&path);
}

#[test]
fn q8_0_backend_ops_and_validation() {
    assert!(QuantizedWeight::try_new(vec![0u8; 34], vec![1, 31]).is_err());

    let backend = CpuBackend;
    let w1 = QuantizedWeight::try_new(vec![0u8; 34], vec![1, 32]).unwrap();
    assert!(backend
        .matmul_q8_0(&CpuTensor::zeroes(&[1, 16]), &w1)
        .is_err());

    // Grouped pair & triple match separate projections
    let make_w = |out_f: usize, q: i8| {
        let mut raw = Vec::with_capacity(out_f * Q8_0_TYPE_SIZE);
        for o in 0..out_f {
            raw.extend_from_slice(&f16::from_f32(0.01 * (o + 1) as f32).to_bits().to_le_bytes());
            raw.extend(std::iter::repeat_n(q as u8, 32));
        }
        QuantizedWeight::try_new(raw, vec![out_f, 32]).unwrap()
    };
    let input = CpuTensor::from_data(
        vec![5, 32],
        (0..160).map(|i| i as f32 * 0.01 - 0.8).collect(),
    );
    let (a, b, c) = (make_w(3, 2), make_w(5, -3), make_w(7, 4));
    let (ea, eb, ec) = (
        backend.matmul_q8_0(&input, &a).unwrap(),
        backend.matmul_q8_0(&input, &b).unwrap(),
        backend.matmul_q8_0(&input, &c).unwrap(),
    );
    let (pa, pb) = backend.matmul_q8_0_pair(&input, &a, &b).unwrap();
    let (ta, tb, tc) = backend.matmul_q8_0_triple(&input, &a, &b, &c).unwrap();
    assert_eq!((pa.data(), pb.data()), (ea.data(), eb.data()));
    assert_eq!(
        (ta.data(), tb.data(), tc.data()),
        (ea.data(), eb.data(), ec.data())
    );

    // Selected-row dequantization
    let mut raw = Vec::new();
    for scale in [1.0f32, 2.0] {
        raw.extend_from_slice(&f16::from_f32(scale).to_bits().to_le_bytes());
        raw.extend((0..32).map(|v| v as i8 as u8));
    }
    let table = QuantizedWeight::try_new(raw, vec![2, 32]).unwrap();
    let mut dst = CpuTensor::zeroes(&[1, 32]);
    backend
        .assign_row_from_q8_0(&mut dst, 0, &table, 1)
        .unwrap();
    for (i, &val) in dst.data().iter().enumerate() {
        assert_eq!(val, i as f32 * 2.0);
    }
}

//! Unit tests for the multimodal modules (no real models needed).

use ember::backend::CpuBackend;
use ember::model::Linear;
use ember::multimodal::assembler::{ImageFeatures, SmolVlmAssembler};
use ember::multimodal::image::{decode_rgb, preprocess, resize, ImagePreprocessConfig, Resample};
use ember::multimodal::vision::{bidirectional_attention, PixelShuffleConnector};
use ember::tensor::CpuTensor;

fn rgb_image(width: usize, height: usize) -> CpuTensor {
    let mut data = vec![0.0f32; 3 * height * width];
    for y in 0..height {
        for x in 0..width {
            data[y * width + x] = ((x * 255) / width.max(1)) as u8 as f32;
            data[height * width + y * width + x] = ((y * 255) / height.max(1)) as u8 as f32;
            data[2 * height * width + y * width + x] =
                ((x + y) * 255 / (width + height).max(1)) as u8 as f32;
        }
    }
    CpuTensor::from_data(vec![3, height, width], data)
}

fn encode_png(rgb: &[u8], width: u32, height: u32) -> Vec<u8> {
    use image::ImageEncoder;
    let mut buf = Vec::new();
    image::codecs::png::PngEncoder::new(&mut buf)
        .write_image(rgb, width, height, image::ExtendedColorType::Rgb8)
        .expect("encode png");
    buf
}

fn png_bytes(img: &CpuTensor) -> Vec<u8> {
    let (h, w) = (img.shape()[1], img.shape()[2]);
    let mut hwc = vec![0u8; 3 * h * w];
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                hwc[(y * w + x) * 3 + c] = img.data()[c * h * w + y * w + x] as u8;
            }
        }
    }
    encode_png(&hwc, w as u32, h as u32)
}

#[test]
fn image_resize_and_preprocess() {
    // Determinism, bounds, identity resize, bicubic resize
    let img = rgb_image(64, 48);
    let a = resize(&img, 128, 96, Resample::Lanczos).unwrap();
    let b = resize(&img, 128, 96, Resample::Lanczos).unwrap();
    assert_eq!(a.shape(), &[3, 96, 128]);
    assert_eq!(a.data(), b.data());
    assert!(a.data().iter().all(|&v| (0.0..=255.0).contains(&v)));
    let small = rgb_image(16, 16);
    assert_eq!(
        resize(&small, 16, 16, Resample::Lanczos).unwrap().data(),
        small.data()
    );
    for (ow, oh) in [(128usize, 128usize), (53, 29)] {
        let out = resize(&img, ow, oh, Resample::Bicubic).unwrap();
        assert_eq!(out.shape(), [3, oh, ow]);
    }

    // Refuse out-of-range uint8 pixels (fuzz regression)
    let crash = f32::from_le_bytes([0xc4, 0xc4, 0xc4, 0xf3]);
    for bad in [crash, -1.0, 255.5, f32::NAN, f32::INFINITY] {
        let bad_img = CpuTensor::from_data(vec![3, 1, 1], vec![bad, 0.0, 0.0]);
        for mode in [Resample::Lanczos, Resample::Bicubic] {
            let err = resize(&bad_img, 2, 2, mode).unwrap_err().to_string();
            assert!(err.contains("[0, 255]"), "{bad}: {err}");
        }
    }
    assert!(resize(
        &CpuTensor::from_data(vec![3, 1, 1], vec![0.0, 255.0, 17.5]),
        2,
        2,
        Resample::Lanczos
    )
    .is_ok());

    // Tiling: split + global tile vs single-frame no-split
    let tiled = preprocess(
        &rgb_image(320, 192),
        &ImagePreprocessConfig {
            resize_longest_edge: Some(512),
            tile_size: Some(128),
            resample: Resample::Lanczos,
            rescale_factor: 1.0 / 255.0,
            mean: [0.5; 3],
            std: [0.5; 3],
        },
    )
    .unwrap();
    assert_eq!(tiled.tiles.shape(), &[13, 3, 128, 128]);
    assert_eq!(tiled.tile_grid, (3, 4));
    assert!(tiled.has_global_tile);
    assert!(tiled
        .tiles
        .data()
        .iter()
        .all(|&x| (-1.001..=1.001).contains(&x)));
    assert!(tiled.mask.data().iter().all(|&m| m == 1.0));

    let single = preprocess(
        &rgb_image(64, 64),
        &ImagePreprocessConfig {
            resize_longest_edge: Some(128),
            tile_size: Some(256),
            resample: Resample::Lanczos,
            rescale_factor: 1.0 / 255.0,
            mean: [0.5; 3],
            std: [0.5; 3],
        },
    )
    .unwrap();
    assert_eq!((single.tile_grid, single.has_global_tile), ((0, 0), false));
    assert_eq!(single.tiles.shape(), &[1, 3, 256, 256]);

    // Lossless PNG file roundtrip
    let path = std::env::temp_dir().join(format!("ember_mm_decode_{}.png", std::process::id()));
    let tiny = rgb_image(8, 6);
    std::fs::write(&path, png_bytes(&tiny)).unwrap();
    let decoded = decode_rgb(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(decoded.shape(), &[3, 6, 8]);
    for (x, y) in decoded.data().iter().zip(tiny.data().iter()) {
        assert!((x - y).abs() < 0.6);
    }
}

#[test]
#[allow(
    clippy::needless_range_loop,
    reason = "brute-force reference mirrors the math verbatim"
)]
fn vision_attention_and_pixel_shuffle() {
    let (seq, embed, n_heads) = (5, 4, 2);
    let q = CpuTensor::from_data(
        vec![seq, embed],
        (0..seq * embed).map(|i| i as f32 * 0.1).collect(),
    );
    let k = CpuTensor::from_data(
        vec![seq, embed],
        (0..seq * embed)
            .map(|i| ((i * 7) % 11) as f32 * 0.05)
            .collect(),
    );
    let v = CpuTensor::from_data(
        vec![seq, embed],
        (0..seq * embed)
            .map(|i| ((i * 3) % 13) as f32 * 0.1)
            .collect(),
    );
    let got = bidirectional_attention(&q, &k, &v, n_heads).unwrap();
    let head_dim = embed / n_heads;
    let scale = (head_dim as f32).sqrt().recip();
    let mut expected = vec![0.0f32; seq * embed];
    for h in 0..n_heads {
        for i in 0..seq {
            let scores: Vec<f32> = (0..seq)
                .map(|j| {
                    (0..head_dim)
                        .map(|d| {
                            q.data()[i * embed + h * head_dim + d]
                                * k.data()[j * embed + h * head_dim + d]
                        })
                        .sum::<f32>()
                        * scale
                })
                .collect();
            let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - max_s).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for j in 0..seq {
                let w = exps[j] / sum;
                for d in 0..head_dim {
                    expected[i * embed + h * head_dim + d] +=
                        w * v.data()[j * embed + h * head_dim + d];
                }
            }
        }
    }
    for (g, e) in got.data().iter().zip(expected.iter()) {
        assert!((g - e).abs() < 1e-4);
    }

    // PixelShuffleConnector matches HF permutation + projection
    let (s, num_patches, pe) = (2usize, 16usize, 2usize);
    let x = CpuTensor::from_data(
        vec![num_patches, pe],
        (0..num_patches * pe).map(|i| i as f32).collect(),
    );
    let w = CpuTensor::from_data(
        vec![pe * s * s, 8],
        (0..pe * s * s * 8).map(|i| (i % 7) as f32 * 0.1).collect(),
    );
    let connector = PixelShuffleConnector {
        scale_factor: s,
        proj: Linear::new(w.clone(), None),
    };
    let out = connector.forward(&CpuBackend, &x, num_patches).unwrap();
    assert_eq!(out.shape(), &[4, 8]);
    let mut shuffled = vec![0.0f32; 4 * pe * s * s];
    for py in 0..4 {
        for px in 0..4 {
            let dst_row = (py / s) * (4 / s) + (px / s);
            for e in 0..pe {
                let dst_f = (py % s) * (s * pe) + (px % s) * pe + e;
                shuffled[dst_row * (pe * s * s) + dst_f] = x.data()[(py * 4 + px) * pe + e];
            }
        }
    }
    for r in 0..4 {
        for c in 0..8 {
            let exp: f32 = (0..pe * s * s)
                .map(|k| shuffled[r * pe * s * s + k] * w.data()[k * 8 + c])
                .sum();
            assert!((out.data()[r * 8 + c] - exp).abs() < 1e-4);
        }
    }
}

fn lcg_values(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
        })
        .collect()
}

#[test]
fn fast_softmax_matches_reference_and_masked_rows() {
    for (rows, cols, seed) in [(37usize, 257usize, 1u64), (64, 256, 2)] {
        let data: Vec<f32> = lcg_values(rows * cols, seed)
            .iter()
            .map(|v| v * 12.0)
            .collect();
        let reference = CpuTensor::from_data(vec![rows, cols], data.clone()).softmax();
        let mut got = CpuTensor::from_data(vec![rows, cols], data);
        ember::multimodal::vision::softmax_in_place_fast(&mut got);
        let max_abs = reference
            .data()
            .iter()
            .zip(got.data())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_abs <= 1e-6, "{rows}x{cols}: {max_abs:.3e}");
        for r in 0..rows {
            let sum: f32 = got.data()[r * cols..(r + 1) * cols].iter().sum();
            assert!((sum - 1.0).abs() <= 1e-5);
        }
    }

    // Masked rows: half-masked lanes vanish; fully-masked row is uniform
    let cols = 64usize;
    let mut scores: Vec<f32> = lcg_values(4 * cols, 11)
        .into_iter()
        .map(|v| v * 8.0)
        .collect();
    for j in (0..cols / 2).step_by(2) {
        scores[cols + j] += f32::MIN;
    }
    for j in 0..cols {
        scores[2 * cols + j] = -3.0 + scores[2 * cols + j] * 0.001 + f32::MIN;
    }
    let reference = CpuTensor::from_data(vec![4, cols], scores.clone()).softmax();
    let mut got = CpuTensor::from_data(vec![4, cols], scores);
    ember::multimodal::vision::softmax_in_place_fast(&mut got);
    for j in (0..cols / 2).step_by(2) {
        assert!(got.data()[cols + j] < 1e-30);
    }
    let uniform = 1.0 / cols as f32;
    for j in 0..cols {
        assert!((got.data()[2 * cols + j] - uniform).abs() < 1e-6);
    }
    let max_abs = (0..cols)
        .filter(|j| j % 2 == 1)
        .map(|j| (reference.data()[cols + j] - got.data()[cols + j]).abs())
        .chain((0..cols).map(|j| (reference.data()[j] - got.data()[j]).abs()))
        .fold(0.0f32, f32::max);
    assert!(max_abs <= 1e-6);
}

fn smolvlm_fixture(
    file_name: &str,
    plain: &[&str],
    vocab_size: usize,
    embed_dim: usize,
) -> (
    ember::tokenizer::EmberTokenizer,
    ember::llama::LlamaEmbedding<CpuBackend>,
) {
    let mut vocab = serde_json::Map::new();
    for (i, piece) in plain.iter().enumerate() {
        vocab.insert((*piece).to_string(), serde_json::json!(i));
    }
    let specials = [
        "<|im_start|>",
        "<|im_end|>",
        "<end_of_utterance>",
        "<fake_token_around_image>",
        "<global-img>",
        "<image>",
    ]
    .map(String::from)
    .into_iter()
    .chain((0..36).map(|i| format!("<row_{}_col_{}>", i / 6 + 1, i % 6 + 1)));
    let mut added = Vec::new();
    for (i, content) in specials.enumerate() {
        let id = i + 1;
        added.push(serde_json::json!({"id": id, "content": content, "special": true, "lstrip": false, "rstrip": false, "single_word": false, "normalized": false}));
        vocab.insert(content, serde_json::json!(id));
    }
    let tok_json = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": added,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Whitespace"},
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "post_processor": null
    });
    let path = std::env::temp_dir().join(file_name);
    std::fs::write(&path, serde_json::to_string(&tok_json).unwrap()).unwrap();
    let tokenizer = ember::tokenizer::EmberTokenizer::from_file(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    let table: Vec<f32> = (0..vocab_size * embed_dim)
        .map(|i| ((i / embed_dim) * 10 + i % embed_dim) as f32)
        .collect();
    (
        tokenizer,
        ember::llama::LlamaEmbedding::F32(CpuTensor::from_data(vec![vocab_size, embed_dim], table)),
    )
}

#[test]
fn smolvlm_template_and_assembler() {
    use ember::multimodal::audio::AudioInput;
    use ember::multimodal::ContentPart;
    use ember::smolvlm::SmolVlm;

    let asm = SmolVlmAssembler::default();
    assert_eq!(
        asm.render_chat_template("What is this?", true),
        "<|im_start|>User:What is this?<end_of_utterance>\nAssistant:"
    );
    assert_eq!(
        asm.render_chat_template("Hello", false),
        "<|im_start|>User: Hello<end_of_utterance>\nAssistant:"
    );
    assert_eq!(
        asm.expand_image_placeholder((2, 3))
            .matches("<image>")
            .count(),
        2 * 3 * 64 + 64
    );

    // Non-image media rejected
    assert!(SmolVlm::split_parts(&[
        ContentPart::Audio(AudioInput::Samples {
            data: vec![0.0; 8],
            sample_rate: 16_000,
        }),
        ContentPart::Text("hi".into()),
    ])
    .is_err());

    // Feature scatter + multi-image ordering + mismatch fail-closed
    let embed_dim = 4;
    let (tokenizer, table) = smolvlm_fixture(
        &format!("ember_mm_tok_{}.json", std::process::id()),
        &["a", "b", "c", "User", "What", "Compare", "versus", "ok"],
        50,
        embed_dim,
    );
    let asm1 = SmolVlmAssembler {
        image_seq_len: 1,
        ..Default::default()
    };
    let backend = CpuBackend;
    // Count mismatch fails closed
    assert!(asm1
        .assemble(
            &backend,
            &tokenizer,
            "<image>What",
            &[ImageFeatures {
                features: CpuTensor::from_data(vec![2, embed_dim], vec![0.0; 8]),
                tile_grid: (1, 2),
            }],
            &table,
        )
        .is_err());

    // Exact match scatters 3 rows
    let features3 = CpuTensor::from_data(
        vec![3, embed_dim],
        vec![
            100.0, 101.0, 102.0, 103.0, 200.0, 201.0, 202.0, 203.0, 300.0, 301.0, 302.0, 303.0,
        ],
    );
    let assembled = asm1
        .assemble(
            &backend,
            &tokenizer,
            "<image>What",
            &[ImageFeatures {
                features: features3,
                tile_grid: (1, 2),
            }],
            &table,
        )
        .unwrap();
    let img_pos: Vec<usize> = assembled
        .input_ids
        .iter()
        .enumerate()
        .filter_map(|(i, &t)| (t == 6).then_some(i))
        .collect();
    assert_eq!(img_pos.len(), 3);
    for (k, &pos) in img_pos.iter().enumerate() {
        assert!(
            (assembled.embeddings.data()[pos * embed_dim] - [100.0, 200.0, 300.0][k]).abs() < 1e-5
        );
    }

    // Multiple images bind in order; placeholder/image count mismatches fail
    let multi = asm1
        .assemble(
            &backend,
            &tokenizer,
            "Compare <image> versus <image> ok",
            &[
                ImageFeatures {
                    features: CpuTensor::from_data(vec![1, embed_dim], vec![111.0; 4]),
                    tile_grid: (0, 0),
                },
                ImageFeatures {
                    features: CpuTensor::from_data(vec![1, embed_dim], vec![222.0; 4]),
                    tile_grid: (0, 0),
                },
            ],
            &table,
        )
        .unwrap();
    let multi_pos: Vec<usize> = multi
        .input_ids
        .iter()
        .enumerate()
        .filter_map(|(i, &t)| (t == 6).then_some(i))
        .collect();
    assert_eq!(multi_pos.len(), 2);
    assert!((multi.embeddings.data()[multi_pos[0] * embed_dim] - 111.0).abs() < 1e-5);
    assert!((multi.embeddings.data()[multi_pos[1] * embed_dim] - 222.0).abs() < 1e-5);
    assert!(asm1
        .assemble(
            &backend,
            &tokenizer,
            "<image> versus <image>",
            &[ImageFeatures {
                features: CpuTensor::from_data(vec![1, embed_dim], vec![0.0; 4]),
                tile_grid: (0, 0),
            }],
            &table,
        )
        .is_err());
}

#[test]
fn request_substrate_and_feature_cache() {
    use ember::multimodal::audio::AudioInput;
    use ember::multimodal::cache::{FeatureCacheKey, MediaFeatureCache, PreprocessFingerprint};
    use ember::multimodal::{ContentPart, ImageInput, MediaId, MediaKind, VideoFrames, VideoInput};

    let parts = [
        ContentPart::Text("look:".into()),
        ContentPart::Image(ImageInput::Bytes(vec![1, 2, 3])),
        ContentPart::Audio(AudioInput::Samples {
            data: vec![0.0; 16],
            sample_rate: 16_000,
        }),
        ContentPart::Video(VideoInput::Frames(VideoFrames {
            frames: vec![],
            timestamps_ms: vec![],
            source_fps: Some(30.0),
            source_duration_s: None,
        })),
    ];
    assert_eq!(parts[0].media_kind(), None);
    assert_eq!(parts[1].media_kind(), Some(MediaKind::Image));
    assert_eq!(parts[2].media_kind(), Some(MediaKind::Audio));
    assert_eq!(parts[3].media_kind(), Some(MediaKind::Video));

    // ImageInput bytes & pixels decode
    let img = rgb_image(8, 6);
    let bytes = png_bytes(&img);
    assert_eq!(
        ImageInput::Bytes(bytes).decode().unwrap().shape(),
        &[3, 6, 8]
    );
    assert_eq!(
        ImageInput::Pixels { rgb: img.clone() }
            .decode()
            .unwrap()
            .data(),
        img.data()
    );
    assert!(ImageInput::Bytes(vec![0; 10]).decode().is_err());

    // MediaId & PreprocessFingerprint sensitivity
    assert_eq!(MediaId::from_bytes(b"hello"), MediaId::from_bytes(b"hello"));
    assert_ne!(MediaId::from_bytes(b"hell"), MediaId::from_bytes(b"o"));
    assert_ne!(
        MediaId::from_tensor(&CpuTensor::from_data(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0])),
        MediaId::from_tensor(&CpuTensor::from_data(vec![4], vec![1.0, 2.0, 3.0, 4.0]))
    );
    let mut fp_a = PreprocessFingerprint::new("x");
    fp_a.mix_u64(512);
    fp_a.mix_f64(0.5);
    let mut fp_b = PreprocessFingerprint::new("x");
    fp_b.mix_u64(512);
    fp_b.mix_f64(0.5000001);
    assert_ne!(fp_a.value(), fp_b.value());

    // Feature cache hit, invalidation, and byte-bounded eviction
    let key = |v: u32, fp: u64, tower: u64| FeatureCacheKey {
        media_id: MediaId(v as u64),
        kind: MediaKind::Image,
        preprocess: fp,
        tower_identity: tower,
    };
    let mut cache = MediaFeatureCache::new(1024);
    let t = CpuTensor::from_data(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    cache.insert(key(1, fp_a.value(), 7), t.clone());
    assert_eq!(
        cache.lookup(&key(1, fp_a.value(), 7)).unwrap().data(),
        t.data()
    );
    assert!(cache.lookup(&key(1, fp_b.value(), 7)).is_none());
    assert!(cache.lookup(&key(1, fp_a.value(), 8)).is_none());
    for i in 0..64u32 {
        cache.insert(
            key(i, fp_a.value(), 7),
            CpuTensor::from_data(vec![4, 4], vec![i as f32; 16]),
        );
    }
    assert!(cache.used_bytes() <= 1024);
}

#[test]
fn frame_sampling_and_hostile_inputs() {
    use ember::multimodal::{FrameSampling, VideoFrames};

    let fake_video = |n: usize| VideoFrames {
        frames: (0..n)
            .map(|t| CpuTensor::from_data(vec![3, 2, 2], vec![t as f32; 12]))
            .collect(),
        timestamps_ms: (0..n).map(|i| i as f64 * 125.0).collect(),
        source_fps: Some(8.0),
        source_duration_s: Some(n as f64 / 8.0),
    };
    let vid = fake_video(100);
    let s = FrameSampling::Uniform { max_frames: 8 }
        .sample(&vid)
        .unwrap();
    assert_eq!(s.source_indices, vec![0, 12, 25, 37, 50, 62, 75, 87]);
    assert_eq!(
        FrameSampling::Uniform { max_frames: 200 }
            .sample(&vid)
            .unwrap()
            .n_frames(),
        100
    );

    // Hostile/empty/non-finite fail closed and huge finite rate terminates fast
    let empty = VideoFrames {
        frames: vec![],
        timestamps_ms: vec![],
        source_fps: None,
        source_duration_s: None,
    };
    assert!(FrameSampling::Uniform { max_frames: 4 }
        .sample(&empty)
        .is_err());
    for fps in [0.0, f64::INFINITY, f64::NAN] {
        assert!(FrameSampling::FixedFps { fps, max_frames: 4 }
            .sample(&fake_video(10))
            .is_err());
    }
    let mut bad_ts = fake_video(3);
    bad_ts.timestamps_ms[2] = f64::INFINITY;
    assert!(FrameSampling::FixedFps {
        fps: 1.0,
        max_frames: 4
    }
    .sample(&bad_ts)
    .is_err());

    let mut distant = fake_video(3);
    distant.timestamps_ms = vec![0.0, 5.0e9, 9.0e9];
    let fast = FrameSampling::FixedFps {
        fps: 1.0e6,
        max_frames: 4,
    }
    .sample(&distant)
    .unwrap();
    assert_eq!(fast.source_indices, vec![0, 1, 2]);
}

#[test]
fn batch_encode_and_geometry_guards() {
    use ember::multimodal::batch::{batch_encode_images, BatchedImageInput};
    use ember::multimodal::request::SegmentId;

    let backend = CpuBackend;
    let mk =
        |v: f32, h: usize, w: usize| CpuTensor::from_data(vec![1, 3, h, w], vec![v; 3 * h * w]);
    let inputs = vec![
        BatchedImageInput {
            owner: SegmentId::new(7, 0),
            tiles: mk(1.0, 32, 32),
        },
        BatchedImageInput {
            owner: SegmentId::new(7, 1),
            tiles: mk(2.0, 16, 16),
        },
        BatchedImageInput {
            owner: SegmentId::new(9, 0),
            tiles: mk(3.0, 32, 32),
        },
    ];
    let (outputs, traces, all) = batch_encode_images(&backend, &inputs, 8, 2, |_be, batch| {
        let (n, c, h, w) = (
            batch.shape()[0],
            batch.shape()[1],
            batch.shape()[2],
            batch.shape()[3],
        );
        let tpt = ((h / 8) * (w / 8)) / 4;
        let mut data = Vec::with_capacity(n * tpt * 3);
        for t in 0..n {
            for k in 0..tpt {
                data.extend_from_slice(&[batch.data()[t * c * h * w] + k as f32, 0.0, 0.0]);
            }
        }
        Ok((CpuTensor::from_data(vec![n * tpt, 3], data), ()))
    })
    .unwrap();
    assert_eq!(traces.len(), 2);
    assert_eq!(
        (outputs[0].features.shape(), outputs[1].features.shape()),
        (&[4, 3][..], &[1, 3][..])
    );
    assert_eq!(
        (outputs[0].features.data()[0], outputs[2].features.data()[0]),
        (1.0, 3.0)
    );
    assert_eq!(all.shape()[0], 9);

    // Geometry drift & zero patch/scale fail closed
    assert!(
        batch_encode_images(&backend, &inputs[..1], 8, 2, |_, batch| {
            Ok((
                CpuTensor::from_data(vec![batch.shape()[0], 3], vec![0.0; batch.shape()[0] * 3]),
                (),
            ))
        })
        .is_err()
    );
    let one = [BatchedImageInput {
        owner: SegmentId::new(0, 0),
        tiles: mk(0.0, 64, 64),
    }];
    assert!(batch_encode_images(&backend, &one, 16, 0, |_, _| Ok((
        CpuTensor::zeroes(&[16, 1]),
        ()
    )))
    .is_err());
    assert!(batch_encode_images(&backend, &one, 0, 1, |_, _| Ok((
        CpuTensor::zeroes(&[1, 1]),
        ()
    )))
    .is_err());
}

fn wav_with_fmt(fmt: &[u8], data: &[u8]) -> Vec<u8> {
    let mut body = b"WAVEfmt ".to_vec();
    body.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
    body.extend_from_slice(fmt);
    if fmt.len() % 2 == 1 {
        body.push(0);
    }
    body.extend_from_slice(b"data");
    body.extend_from_slice(&(data.len() as u32).to_le_bytes());
    body.extend_from_slice(data);
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

fn fmt_base(tag: u16, bits: u16, ch: u16, rate: u32) -> Vec<u8> {
    let ba = ch * bits / 8;
    let mut fmt = Vec::new();
    fmt.extend_from_slice(&tag.to_le_bytes());
    fmt.extend_from_slice(&ch.to_le_bytes());
    fmt.extend_from_slice(&rate.to_le_bytes());
    fmt.extend_from_slice(&(rate * u32::from(ba)).to_le_bytes());
    fmt.extend_from_slice(&ba.to_le_bytes());
    fmt.extend_from_slice(&bits.to_le_bytes());
    fmt
}

fn extensible_fmt(sub: u16, bits: u16, rate: u32) -> Vec<u8> {
    let mut fmt = fmt_base(0xFFFE, bits, 1, rate);
    fmt.extend_from_slice(&22u16.to_le_bytes());
    fmt.extend_from_slice(&bits.to_le_bytes());
    fmt.extend_from_slice(&4u32.to_le_bytes());
    fmt.extend_from_slice(&sub.to_le_bytes());
    fmt.extend_from_slice(&[0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71]);
    fmt
}

#[test]
fn wav_decode_and_audio_admission_limits() {
    use ember::multimodal::audio::{
        decode_wav_bytes, resample, to_mono_16k, AudioInput, ValidatedAudioInput,
    };

    // Unsupported format tags & zero sample rate
    for tag in [2u16, 6, 7, 0x11] {
        assert!(decode_wav_bytes(&wav_with_fmt(&fmt_base(tag, 8, 1, 8000), &[0; 8])).is_err());
    }
    assert!(decode_wav_bytes(&wav_with_fmt(&fmt_base(3, 16, 1, 8000), &[0; 4])).is_err());
    assert!(decode_wav_bytes(&wav_with_fmt(&fmt_base(1, 16, 1, 0), &[0; 8])).is_err());

    // WAVE_FORMAT_EXTENSIBLE PCM/float + unknown GUID rejection
    assert_eq!(
        decode_wav_bytes(&wav_with_fmt(
            &extensible_fmt(1, 16, 16_000),
            &16_384i16.to_le_bytes()
        ))
        .unwrap()
        .samples,
        vec![0.5]
    );
    assert_eq!(
        decode_wav_bytes(&wav_with_fmt(
            &extensible_fmt(1, 32, 16_000),
            &(1i32 << 30).to_le_bytes()
        ))
        .unwrap()
        .samples,
        vec![0.5]
    );
    assert_eq!(
        decode_wav_bytes(&wav_with_fmt(
            &extensible_fmt(3, 32, 16_000),
            &0.25f32.to_le_bytes()
        ))
        .unwrap()
        .samples,
        vec![0.25]
    );
    let mut bad_guid = extensible_fmt(1, 16, 16_000);
    *bad_guid.last_mut().unwrap() ^= 1;
    assert!(decode_wav_bytes(&wav_with_fmt(&bad_guid, &[0, 0])).is_err());

    // 18-byte fmt chunk vs short fmt chunk
    let mut fmt18 = fmt_base(1, 16, 1, 16_000);
    fmt18.extend_from_slice(&0u16.to_le_bytes());
    assert_eq!(
        decode_wav_bytes(&wav_with_fmt(&fmt18, &16_384i16.to_le_bytes()))
            .unwrap()
            .samples,
        vec![0.5]
    );
    assert!(decode_wav_bytes(&wav_with_fmt(&fmt_base(1, 16, 1, 16_000)[..14], &[0, 0])).is_err());

    // Resampling zero-rate, amplification cap, and low-rate duration bomb
    assert!(resample(&[0.0; 16], 0, 16_000).is_err());
    assert!(resample(&vec![0.0; 1_000_000], 1, 16_000).is_err());
    assert!(to_mono_16k(&AudioInput::Samples {
        data: vec![0.0; 16],
        sample_rate: 0
    })
    .is_err());

    let low_rate_bomb = wav_with_fmt(&fmt_base(1, 16, 1, 1), &[0u8; 22_000]);
    assert!(to_mono_16k(&AudioInput::Bytes(low_rate_bomb.clone())).is_err());
    assert!(ValidatedAudioInput::from_audio_input(&AudioInput::Bytes(low_rate_bomb)).is_err());
    let ok = ValidatedAudioInput::from_audio_input(&AudioInput::Samples {
        data: vec![0.0; 16_000],
        sample_rate: 16_000,
    })
    .unwrap();
    assert_eq!((ok.sample_rate, ok.samples.len()), (16_000, 16_000));
}

#[test]
fn image_decode_and_validation_guards() {
    use ember::multimodal::image::decode_rgb_bytes;
    use ember::multimodal::request::{ImageInput, ValidatedImageFormat, ValidatedImageInput};

    // Malformed tensor & zero tile size
    let cfg = ImagePreprocessConfig::default();
    let flat = CpuTensor::from_data(vec![12], vec![0.0; 12]);
    assert!(preprocess(&flat, &cfg).is_err());
    assert!(resize(&flat, 2, 2, Resample::Lanczos).is_err());
    assert!(resize(
        &CpuTensor::from_data(vec![3, 0, 4], vec![]),
        2,
        2,
        Resample::Lanczos
    )
    .is_err());
    assert!(preprocess(
        &CpuTensor::from_data(vec![3, 2, 2], vec![0.0; 12]),
        &ImagePreprocessConfig {
            tile_size: Some(0),
            ..cfg
        }
    )
    .is_err());

    // ValidatedImageInput format + malformed pixels
    let bad = CpuTensor::from_data(vec![4, 10], vec![0.0; 40]);
    assert!(ValidatedImageInput::decode(&ImageInput::Pixels { rgb: bad }).is_err());
    let png = encode_png(&[0, 0, 0], 1, 1);
    let v = ValidatedImageInput::decode(&ImageInput::Bytes(png)).unwrap();
    assert_eq!(
        (v.width, v.height, v.format),
        (1, 1, ValidatedImageFormat::Png)
    );

    // Decompression bomb PNG rejected before materializing 65535x65535
    let crc32 = |bytes: &[u8]| -> u32 {
        let mut c = 0xFFFF_FFFFu32;
        for &b in bytes {
            c ^= b as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 {
                    (c >> 1) ^ 0xEDB8_8320
                } else {
                    c >> 1
                };
            }
        }
        !c
    };
    let chunk = |kind: &[u8; 4], data: &[u8]| -> Vec<u8> {
        let mut out = (data.len() as u32).to_be_bytes().to_vec();
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        let mut ci = kind.to_vec();
        ci.extend_from_slice(data);
        out.extend_from_slice(&crc32(&ci).to_be_bytes());
        out
    };
    let mut ihdr = 65_535u32.to_be_bytes().to_vec();
    ihdr.extend_from_slice(&65_535u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    let mut bomb = b"\x89PNG\r\n\x1a\n".to_vec();
    bomb.extend_from_slice(&chunk(b"IHDR", &ihdr));
    bomb.extend_from_slice(&chunk(b"IDAT", &[]));
    bomb.extend_from_slice(&chunk(b"IEND", &[]));
    assert!(decode_rgb_bytes(&bomb).is_err());

    // Unix FIFO refused instead of blocking
    #[cfg(unix)]
    {
        let dir = std::env::temp_dir().join(format!("ember-fifo-frame-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fifo = dir.join("frame.png");
        assert!(std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .unwrap()
            .success());
        assert!(decode_rgb(&fifo).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

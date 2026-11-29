//! Unit tests for the native console.

use super::{theme, truncate_chars, AppearanceMode, FormValues};
use crate::gui::parse_run_request;

pub(super) fn form() -> FormValues {
    FormValues {
        model_path: "model.gguf".to_string(),
        prompt: "اختبار".to_string(),
        max_tokens: "48".to_string(),
        execution: "reference".to_string(),
        site: "after-mlp".to_string(),
        layer: "8".to_string(),
        op: "scale".to_string(),
        value: "0.5".to_string(),
        source: "capture".to_string(),
        source_layer: "0".to_string(),
        token: "prompt-final".to_string(),
        span: String::new(),
    }
}

#[test]
fn store_open_read_only_and_legacy_safety() {
    let dir = std::env::temp_dir().join(format!("ember-open-store-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("app-state.v2.json");
    let legacy = dir.join("app-state.json");

    // Corrupt store is never overwritten
    std::fs::write(&path, b"{ not a store").unwrap();
    let (store, err, wp) = super::open_store(path.clone(), &legacy);
    assert!(store.runs.is_empty() && err.unwrap().contains("left untouched") && wp.is_none());

    // Valid store opens writable; damaged legacy file warns without blocking
    super::AppStore::default().write(&path).unwrap();
    let (_, err, wp) = super::open_store(path.clone(), &legacy);
    assert!(err.is_none() && wp.as_deref() == Some(path.as_path()));
    std::fs::write(&legacy, b"{ old and damaged").unwrap();
    let (_, err, wp) = super::open_store(path.clone(), &legacy);
    assert!(err.unwrap().contains("older Ember") && wp.as_deref() == Some(path.as_path()));
    assert_eq!(std::fs::read(&legacy).unwrap(), b"{ old and damaged");

    // Store from a newer build opens read-only
    let mut newer = super::AppStore::default();
    newer.schema_minor = super::app_store::STORE_SCHEMA_MINOR + 1;
    std::fs::write(&path, serde_json::to_vec(&newer).unwrap()).unwrap();
    let (store, err, wp) = super::open_store(path, &legacy);
    assert!(store.written_by_newer_build() && err.unwrap().contains("newer Ember") && wp.is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn theme_form_validation_and_excerpt() {
    assert_eq!(
        (
            AppearanceMode::System.next(),
            AppearanceMode::Dark.next(),
            AppearanceMode::Light.next()
        ),
        (
            AppearanceMode::Dark,
            AppearanceMode::Light,
            AppearanceMode::System
        )
    );
    assert!(AppearanceMode::System.is_dark(true) && !AppearanceMode::System.is_dark(false));
    let (dark, light) = (theme::dark(), theme::light());
    assert!(dark.canvas != light.canvas && dark.text != light.text && dark.accent != light.accent);

    // Default form, non-per-layer site, scale validation, source layer clamping, zero spec roundtrip
    let cfg = parse_run_request(&form().build_run_request().unwrap()).unwrap();
    assert_eq!((cfg.site.stage_id(), cfg.layer), ("after-mlp", Some(8)));

    let mut f = form();
    f.site = "before-logits".into();
    assert!(f.build_run_request().unwrap().layer.is_none());

    let mut f = form();
    f.value = "abc".into();
    assert!(f.build_run_request().is_err());
    f.value = "0.25".into();
    assert_eq!(
        parse_run_request(&f.build_run_request().unwrap())
            .unwrap()
            .factor,
        0.25
    );

    let mut f = form();
    f.layer = "7".into();
    f.source_layer = "9".into();
    f.op = "replace".into();
    assert_eq!(
        parse_run_request(&f.build_run_request().unwrap())
            .unwrap()
            .source_layer,
        Some(6)
    );

    let mut zeroed = form();
    zeroed.op = "replace".into();
    zeroed.source = "zero".into();
    let mut target = form();
    target.op = "zero".into();
    let edited = zeroed.with_spec(&target.spec_text().unwrap()).unwrap();
    assert_eq!(
        (edited.op.as_str(), edited.source.as_str()),
        ("zero", "capture")
    );

    assert_eq!(truncate_chars("المدينة المنورة", 7), "المدينة…");
    assert_eq!(truncate_chars("اختبار", 20), "اختبار");
}

#[test]
fn inline_diff_and_bidi_line_marks() {
    use super::components::line_marks;
    use super::views::{divergence_offset, marked_display};

    assert_eq!(divergence_offset("same", "same"), 4);
    assert_eq!(divergence_offset("The city.", "The city. More"), 9);
    assert_eq!(divergence_offset("city.", "city!"), 4);
    assert_eq!(divergence_offset("Paris is", "Parma is"), 0);
    assert_eq!(divergence_offset("the city", "the cityscape"), 4);
    assert_eq!(divergence_offset("كتب الولد", "كتاب الولد"), 0);
    assert_eq!(divergence_offset("ذهب الولد", "ذهب البنت"), "ذهب ".len());
    assert_eq!(divergence_offset("cafe\u{301} au", "cafe au"), 0);
    assert_eq!(divergence_offset("a 👍🏽", "a 👍🏿"), 2);
    assert_eq!(divergence_offset("a 👩\u{200d}💻", "a 👩\u{200d}🔬"), 2);
    assert_eq!(
        divergence_offset("今天很好。我喜欢猫", "今天很好。我喜欢狗"),
        "今天很好。".len()
    );
    assert_eq!(divergence_offset("قال، ذهب", "قال، نام"), "قال، ".len());

    // Latin inline vs Arabic RTL break & line-end start
    let (disp, mark) = marked_display("The city. More", 9);
    assert_eq!(&disp[mark.unwrap()], " More\u{2069}");
    let (disp, mark) = marked_display("ذهب الولد", "ذهب ".len());
    let lines = line_marks(&disp, mark.clone());
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0], ("\u{2068}ذهب \u{2069}", None));
    assert_eq!(&disp[mark.unwrap()], "\u{2068}الولد\u{2069}");

    let (disp, mark) = marked_display("ذهب\nالولد", "ذهب".len());
    let lines = line_marks(&disp, mark);
    assert_eq!(lines[0], ("\u{2068}ذهب", None));
    assert_eq!(lines[1], ("الولد\u{2069}", Some(0..lines[1].0.len())));
    assert_eq!(marked_display("abc\r", 3).1, None);

    assert_eq!(
        line_marks("ab\ncd\nef", Some(1..7)),
        vec![("ab", Some(1..2)), ("cd", Some(0..2)), ("ef", Some(0..1))]
    );
    assert_eq!(
        line_marks("ab\ncd", Some(2..3)),
        vec![("ab", None), ("cd", None)]
    );
}

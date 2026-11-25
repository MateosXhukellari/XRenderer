//! Conformance: the fixture pack exported by Python
//! (`training/xrender_train/export.py`, `fixture_model`) loads and verifies in Rust.
//! `training/tests/test_export.py` checks that the committed fixture still
//! matches what the exporter writes, so the two sides can't drift apart.
#![forbid(unsafe_code)]

use std::path::PathBuf;

use serde_json::{Value, json};
use xrender_pack::{Activation, Pack, PackError};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny")
}

fn fixture_parts() -> (Value, Vec<u8>) {
    let dir = fixture_dir();
    let manifest = std::fs::read_to_string(dir.join("manifest.json")).unwrap();
    let weights = std::fs::read(dir.join("weights.bin")).unwrap();
    (serde_json::from_str(&manifest).unwrap(), weights)
}

/// Parse the fixture after applying `edit` to its manifest and/or weights.
fn parse_with(edit: impl FnOnce(&mut Value, &mut Vec<u8>)) -> Result<Pack, PackError> {
    let (mut m, mut w) = fixture_parts();
    edit(&mut m, &mut w);
    Pack::parse(&m.to_string(), w)
}

fn assert_invalid(r: Result<Pack, PackError>, needle: &str) {
    match r {
        Err(PackError::Invalid(msg)) => assert!(msg.contains(needle), "{msg:?} lacks {needle:?}"),
        other => panic!("expected Invalid containing {needle:?}, got {other:?}"),
    }
}

#[test]
fn python_fixture_loads_and_values_match() {
    let pack = Pack::load_dir(fixture_dir()).expect("fixture should load");
    let m = &pack.manifest;
    assert_eq!(m.format_version, 1);
    assert_eq!(m.model.scale, 2);
    let chans: Vec<_> = m
        .layers
        .iter()
        .map(|l| (l.in_channels, l.out_channels))
        .collect();
    assert_eq!(chans, [(3, 4), (4, 4), (4, 12)]);
    assert_eq!(m.layers[0].activation, Activation::Relu);
    assert_eq!(m.layers[2].activation, Activation::None);

    // Same formula as `fixture_model()` in export.py.
    for (li, layer) in m.layers.iter().enumerate() {
        for (t, extra) in [(layer.weight, 0.0f32), (layer.bias, 1.0 / 64.0)] {
            let got = pack.tensor_f32(t);
            let want: Vec<f32> = (0..t.count)
                .map(|k| ((k + 7 * li as u64) % 17) as f32 / 16.0 - 0.5 + extra)
                .collect();
            assert_eq!(got, want, "layer {li}");
        }
    }
}

#[test]
fn rejects_tampered_weights() {
    assert_invalid(parse_with(|_, w| w[10] ^= 1), "sha256 mismatch");
}

#[test]
fn rejects_truncated_weights() {
    assert_invalid(parse_with(|_, w| w.truncate(w.len() - 2)), "weights.bytes");
}

#[test]
fn rejects_unknown_version() {
    assert_invalid(
        parse_with(|m, _| m["format_version"] = json!(2)),
        "format_version",
    );
}

#[test]
fn rejects_misaligned_offset() {
    assert_invalid(
        parse_with(|m, _| m["layers"][0]["bias"]["offset"] = json!(226)),
        "aligned",
    );
}

#[test]
fn rejects_out_of_bounds_tensor() {
    assert_invalid(
        parse_with(|m, _| m["layers"][2]["bias"]["offset"] = json!(1424)),
        "past the end",
    );
}

#[test]
fn rejects_wrong_count() {
    assert_invalid(
        parse_with(|m, _| m["layers"][1]["weight"]["count"] = json!(143)),
        "values",
    );
}

#[test]
fn rejects_overlapping_tensors() {
    assert_invalid(
        parse_with(|m, _| m["layers"][0]["bias"]["offset"] = json!(0)),
        "overlap",
    );
}

#[test]
fn rejects_broken_layer_chain() {
    assert_invalid(
        parse_with(|m, _| m["layers"][1]["in_channels"] = json!(5)),
        "in_channels",
    );
}

#[test]
fn rejects_unknown_fields() {
    let r = parse_with(|m, _| m["surprise"] = json!(true));
    assert!(matches!(r, Err(PackError::Json(_))), "{r:?}");
}

#[test]
fn load_dir_rejects_weights_path_outside_pack() {
    let tmp = std::env::temp_dir().join(format!("xrender-pack-test-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let (mut m, _) = fixture_parts();
    m["weights"]["file"] = json!("../weights.bin");
    std::fs::write(tmp.join("manifest.json"), m.to_string()).unwrap();
    let r = Pack::load_dir(&tmp);
    std::fs::remove_dir_all(&tmp).unwrap();
    assert_invalid(r, "plain file name");
}

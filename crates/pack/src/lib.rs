//! Model pack format v2: `manifest.json` + `weights.bin`.
//!
//! The format is specified in `docs/PACK_FORMAT.md`; keep the two in sync,
//! along with the Python exporter (`training/xrender_train/export.py`).
//!
//! [`Pack::parse`] validates everything before returning: sha256, bounds,
//! alignment, tensor sizes and the layer chain. So a `Pack` you hold is safe
//! to upload to the GPU as is.
#![forbid(unsafe_code)]

use std::fmt;
use std::path::Path;

use serde::Deserialize;
use sha2::{Digest, Sha256};

pub const FORMAT: &str = "xrender-pack";
pub const FORMAT_VERSION: u32 = 2;
/// The (unshuffle, shuffle) pairs the format allows: 2x, 3x, 4x and 1.5x.
pub const BLOCKS: [(u32, u32); 4] = [(1, 2), (1, 3), (1, 4), (2, 3)];
/// Every tensor starts at a multiple of this many bytes in `weights.bin`.
pub const ALIGN: u64 = 16;
/// Refuse larger weight files before reading them (tiny models are KBs).
pub const MAX_WEIGHTS_BYTES: u64 = 64 * 1024 * 1024;
const MAX_MANIFEST_BYTES: u64 = 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub format: String,
    pub format_version: u32,
    pub name: String,
    pub game: String,
    pub tier: u32,
    pub model: ModelInfo,
    pub weights: WeightsInfo,
    pub layers: Vec<Layer>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelInfo {
    pub arch: String,
    /// Each `unshuffle` x `unshuffle` block of input pixels becomes one
    /// `shuffle` x `shuffle` block of output pixels: 1 and 2 for 2x, 2 and 3
    /// for 1.5x (720p -> 1080p).
    pub unshuffle: u32,
    pub shuffle: u32,
    pub in_channels: u32,
    pub padding: String,
    pub upsample: Upsample,
}

impl ModelInfo {
    /// Output size / input size, e.g. 2.0 or 1.5.
    pub fn scale(&self) -> f32 {
        self.shuffle as f32 / self.unshuffle.max(1) as f32
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Upsample {
    pub kind: String,
    pub a: f32,
    pub align_corners: bool,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WeightsInfo {
    pub file: String,
    pub dtype: String,
    pub byte_order: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    pub name: String,
    pub op: String,
    pub in_channels: u32,
    pub out_channels: u32,
    pub kernel: u32,
    pub activation: Activation,
    /// Layout `[out][in][ky][kx]`, row-major.
    pub weight: TensorRef,
    pub bias: TensorRef,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Activation {
    None,
    Relu,
}

/// A run of fp16 values in `weights.bin`: byte `offset`, element `count`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TensorRef {
    pub offset: u64,
    pub count: u64,
}

#[derive(Debug)]
pub enum PackError {
    Io(std::io::Error),
    Json(serde_json::Error),
    /// The pack is structurally invalid; the message says why.
    Invalid(String),
}

impl fmt::Display for PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PackError::Io(e) => write!(f, "pack I/O error: {e}"),
            PackError::Json(e) => write!(f, "pack manifest is not valid JSON: {e}"),
            PackError::Invalid(m) => write!(f, "invalid pack: {m}"),
        }
    }
}

impl std::error::Error for PackError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            PackError::Io(e) => Some(e),
            PackError::Json(e) => Some(e),
            PackError::Invalid(_) => None,
        }
    }
}

fn invalid(msg: impl Into<String>) -> PackError {
    PackError::Invalid(msg.into())
}

/// A parsed and fully validated pack.
#[derive(Debug, Clone)]
pub struct Pack {
    pub manifest: Manifest,
    weights: Vec<u8>,
}

impl Pack {
    /// Load `manifest.json` and its weights file from a pack directory.
    pub fn load_dir(dir: impl AsRef<Path>) -> Result<Pack, PackError> {
        let dir = dir.as_ref();
        let manifest_json = read_capped(&dir.join("manifest.json"), MAX_MANIFEST_BYTES)?;
        let manifest_json =
            String::from_utf8(manifest_json).map_err(|_| invalid("manifest.json is not UTF-8"))?;
        let manifest: Manifest = serde_json::from_str(&manifest_json).map_err(PackError::Json)?;
        let file = &manifest.weights.file;
        // Only a plain file name next to the manifest: no paths, no `..`.
        if file.is_empty() || file.contains(['/', '\\']) || file == "." || file == ".." {
            return Err(invalid(format!(
                "weights.file must be a plain file name, got {file:?}"
            )));
        }
        let weights = read_capped(&dir.join(file), MAX_WEIGHTS_BYTES)?;
        Pack::from_parts(manifest, weights)
    }

    /// Parse from in-memory manifest JSON and weight bytes.
    pub fn parse(manifest_json: &str, weights: Vec<u8>) -> Result<Pack, PackError> {
        let manifest = serde_json::from_str(manifest_json).map_err(PackError::Json)?;
        Pack::from_parts(manifest, weights)
    }

    fn from_parts(manifest: Manifest, weights: Vec<u8>) -> Result<Pack, PackError> {
        validate(&manifest, &weights)?;
        Ok(Pack { manifest, weights })
    }

    /// The whole weights blob (fp16 little-endian), ready for a GPU buffer upload.
    pub fn weights_bytes(&self) -> &[u8] {
        &self.weights
    }

    /// The raw bytes of one tensor. Its bounds were checked in `parse`.
    pub fn tensor_bytes(&self, t: TensorRef) -> &[u8] {
        let start = t.offset as usize;
        &self.weights[start..start + t.count as usize * 2]
    }

    /// Decode one tensor to f32 (for tests and tools; the runtime uploads the raw bytes).
    pub fn tensor_f32(&self, t: TensorRef) -> Vec<f32> {
        self.tensor_bytes(t)
            .chunks_exact(2)
            .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect()
    }
}

fn read_capped(path: &Path, max: u64) -> Result<Vec<u8>, PackError> {
    let len = std::fs::metadata(path).map_err(PackError::Io)?.len();
    if len > max {
        return Err(invalid(format!(
            "{} is {len} bytes, limit is {max}",
            path.display()
        )));
    }
    std::fs::read(path).map_err(PackError::Io)
}

fn validate(m: &Manifest, weights: &[u8]) -> Result<(), PackError> {
    if m.format != FORMAT {
        return Err(invalid(format!(
            "format is {:?}, expected {FORMAT:?}",
            m.format
        )));
    }
    if m.format_version != FORMAT_VERSION {
        return Err(invalid(format!(
            "format_version {} is not supported (this build reads {FORMAT_VERSION})",
            m.format_version
        )));
    }

    let md = &m.model;
    if md.arch != "residual_pixel_shuffle" {
        return Err(invalid(format!("unknown model.arch {:?}", md.arch)));
    }
    if !BLOCKS.contains(&(md.unshuffle, md.shuffle)) {
        return Err(invalid(format!(
            "model.unshuffle/shuffle {}/{} is not one of {BLOCKS:?}",
            md.unshuffle, md.shuffle
        )));
    }
    if md.in_channels != 3 {
        return Err(invalid("model.in_channels must be 3 (RGB)"));
    }
    if md.padding != "replicate" {
        return Err(invalid(format!(
            "unsupported model.padding {:?}",
            md.padding
        )));
    }
    let up = &md.upsample;
    if up.kind != "bicubic" || up.a != -0.75 || up.align_corners {
        return Err(invalid(
            "model.upsample must be bicubic, a = -0.75, align_corners = false",
        ));
    }

    let w = &m.weights;
    if w.dtype != "f16" || w.byte_order != "little" {
        return Err(invalid("weights must be dtype f16, byte_order little"));
    }
    if w.bytes != weights.len() as u64 {
        return Err(invalid(format!(
            "weights.bytes says {} but the file has {}",
            w.bytes,
            weights.len()
        )));
    }
    let actual = sha256_hex(weights);
    if !w.sha256.eq_ignore_ascii_case(&actual) {
        return Err(invalid(format!(
            "sha256 mismatch: manifest {} actual {actual}",
            w.sha256
        )));
    }

    if m.layers.is_empty() {
        return Err(invalid("no layers"));
    }
    let mut ranges: Vec<(u64, u64, &str)> = Vec::with_capacity(m.layers.len() * 2);
    // The first conv sees each unshuffle x unshuffle block stacked as channels.
    let mut prev_out = md.in_channels * md.unshuffle * md.unshuffle;
    for (i, l) in m.layers.iter().enumerate() {
        let ctx = |msg: &str| invalid(format!("layer {i} ({}): {msg}", l.name));
        if l.op != "conv2d" {
            return Err(ctx(&format!("unknown op {:?}", l.op)));
        }
        if l.kernel == 0 || l.kernel % 2 == 0 || l.kernel > 7 {
            return Err(ctx("kernel must be odd and in 1..=7"));
        }
        if l.in_channels != prev_out {
            return Err(ctx(&format!(
                "in_channels {} does not match previous output {prev_out}",
                l.in_channels
            )));
        }
        let is_last = i + 1 == m.layers.len();
        if is_last && l.activation != Activation::None {
            return Err(ctx("last layer must have activation none"));
        }
        let want_weight = u64::from(l.out_channels)
            * u64::from(l.in_channels)
            * u64::from(l.kernel)
            * u64::from(l.kernel);
        for (t, want, what) in [
            (l.weight, want_weight, "weight"),
            (l.bias, u64::from(l.out_channels), "bias"),
        ] {
            if t.count != want {
                return Err(ctx(&format!(
                    "{what} has {} values, expected {want}",
                    t.count
                )));
            }
            if t.offset % ALIGN != 0 {
                return Err(ctx(&format!(
                    "{what} offset {} is not {ALIGN}-byte aligned",
                    t.offset
                )));
            }
            let end = t
                .count
                .checked_mul(2)
                .and_then(|n| n.checked_add(t.offset))
                .filter(|&end| end <= weights.len() as u64)
                .ok_or_else(|| ctx(&format!("{what} runs past the end of the weights")))?;
            ranges.push((t.offset, end, what));
        }
        prev_out = l.out_channels;
    }
    let want_last = md.in_channels * md.shuffle * md.shuffle;
    if prev_out != want_last {
        return Err(invalid(format!(
            "last layer outputs {prev_out} channels, expected 3*shuffle^2 = {want_last}"
        )));
    }

    ranges.sort_unstable_by_key(|r| r.0);
    if ranges.windows(2).any(|p| p[0].1 > p[1].0) {
        return Err(invalid("tensors overlap in weights.bin"));
    }
    Ok(())
}

fn sha256_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    Sha256::digest(bytes)
        .iter()
        .fold(String::with_capacity(64), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        })
}

/// Convert IEEE 754 half precision bits to f32 (handles subnormals, inf, NaN).
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 0x1f);
    let frac = f32::from(bits & 0x3ff);
    match exp {
        0 => sign * frac * 2f32.powi(-24),
        0x1f if frac == 0.0 => sign * f32::INFINITY,
        0x1f => f32::NAN,
        _ => sign * (1.0 + frac / 1024.0) * 2f32.powi(exp - 15),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_known_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert!(f16_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn sha256_empty() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }
}

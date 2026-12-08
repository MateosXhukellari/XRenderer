//! The trained network on the GPU (#14): a model pack's convolutions as
//! compute shaders. See `docs/PACK_FORMAT.md`, "Forward pass", and
//! `shaders/conv.hlsl` / `shaders/compose.hlsl`.
//!
//! Per frame: one `conv` dispatch per layer, each reading the previous
//! layer's output and writing the next (two buffers, used in turn), then
//! `compose` adds the pixel-shuffled residual to a bicubic upscale and writes
//! the output image. For 1.5x (unshuffle 2, shuffle 3) the convs run on a
//! quarter of the frame's pixels.
//!
//! Weights are converted from the pack's fp16 to fp32 once, at load. The
//! activation buffers are created on the first frame and recreated only
//! when the frame size changes, so a frame allocates nothing.
//!
//! Each conv thread computes 8 output channels for one position, from a
//! 10x10 tile of inputs its 8x8 group shares (see conv.hlsl). Checked
//! against PyTorch by a golden test on WARP.

use std::ffi::c_void;

use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_UNORDERED_ACCESS,
    D3D11_BUFFER_DESC, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, D3D11_SUBRESOURCE_DATA,
    D3D11_USAGE_DEFAULT, D3D11_USAGE_IMMUTABLE, ID3D11Buffer, ID3D11ComputeShader,
    ID3D11DeviceContext, ID3D11ShaderResourceView, ID3D11UnorderedAccessView,
};
use xrender_pack::{Activation, Pack};

use crate::{Gpu, Result};

const CONV_CSO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/conv.cso"));
const COMPOSE_CSO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/compose.cso"));
include!(concat!(env!("OUT_DIR"), "/conv_fixed.rs"));
const GROUP: u32 = 8;
/// Output channels per thread in conv.hlsl (`OC_BLOCK`).
const OC_BLOCK: u32 = 8;

/// `cbuffer Layer` in conv.hlsl.
#[repr(C)]
#[derive(Clone, Copy)]
struct LayerParams {
    size: [u32; 2],
    in_ch: u32,
    out_ch: u32,
    w_off: u32,
    b_off: u32,
    relu: u32,
    first: u32,
    unshuffle: u32,
    _pad: [u32; 3],
}

/// `cbuffer Params` in compose.hlsl.
#[repr(C)]
#[derive(Clone, Copy)]
struct ComposeParams {
    in_size: [u32; 2],
    out_size: [u32; 2],
    ratio: [f32; 2],
    size: [u32; 2],
    shuffle: u32,
    _pad: [u32; 3],
}

struct LayerInfo {
    in_ch: u32,
    out_ch: u32,
    /// Offsets in float4s into the shared weights buffer (generic conv).
    w_off: u32,
    b_off: u32,
    relu: bool,
    /// conv_fixed.hlsl compiled for this layer's shape, and the layer's
    /// weights then biases in a constant buffer; None if build.rs has no
    /// variant for the shape (then conv.hlsl runs it).
    fixed: Option<(ID3D11ComputeShader, ID3D11Buffer)>,
}

/// A float buffer the shaders read (SRV) and write (UAV).
struct Activations {
    _buffer: ID3D11Buffer,
    read: ID3D11ShaderResourceView,
    write: ID3D11UnorderedAccessView,
}

pub struct Network {
    name: String,
    unshuffle: u32,
    shuffle: u32,
    layers: Vec<LayerInfo>,
    /// The most channels any layer outputs: sizes the activation buffers.
    max_ch: u32,
    conv: ID3D11ComputeShader,
    compose: ID3D11ComputeShader,
    weights: ID3D11ShaderResourceView,
    layer_params: ID3D11Buffer,
    compose_params: ID3D11Buffer,
    /// Two activation buffers and the positions they were sized for.
    buffers: Option<((u32, u32), [Activations; 2])>,
}

fn shader(gpu: &Gpu, cso: &[u8]) -> Result<ID3D11ComputeShader> {
    let mut s = None;
    // SAFETY: `cso` is a complete cs_5_0 object from FXC (build.rs); the
    // out-pointer is a live local of the right type.
    unsafe { gpu.device.CreateComputeShader(cso, None, Some(&mut s))? };
    Ok(s.expect("CreateComputeShader succeeded without a shader"))
}

fn constant_buffer<T>(gpu: &Gpu) -> Result<ID3D11Buffer> {
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: size_of::<T>() as u32,
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
        ..Default::default()
    };
    let mut b = None;
    // SAFETY: `desc` is fully set (sizes are multiples of 16); no initial data.
    unsafe { gpu.device.CreateBuffer(&desc, None, Some(&mut b))? };
    Ok(b.expect("CreateBuffer succeeded without a buffer"))
}

/// `n` output channels rounded up to whole blocks of `OC_BLOCK`.
fn padded(n: usize) -> usize {
    n.div_ceil(OC_BLOCK as usize) * OC_BLOCK as usize
}

/// Reorders a conv's weights from the pack's `[out][in][ky][kx]` to the
/// layout conv.hlsl and conv_fixed.hlsl read: `[in][ky*3+kx][out, padded
/// to pad]`, so output channels are contiguous for each (input channel,
/// tap). Padding channels get zero weights.
fn conv_layout(w: &[f32], in_ch: usize, out_ch: usize, pad: usize) -> Vec<f32> {
    let mut out = vec![0.0; in_ch * 9 * pad];
    for oc in 0..out_ch {
        for ic in 0..in_ch {
            for k in 0..9 {
                out[(ic * 9 + k) * pad + oc] = w[(oc * in_ch + ic) * 9 + k];
            }
        }
    }
    out
}

/// A structured buffer of `len` floats, optionally filled with `data`.
/// `stride` is 4 (float elements) or 16 (float4 elements).
fn float_buffer(
    gpu: &Gpu,
    len: usize,
    data: Option<&[f32]>,
    uav: bool,
    stride: u32,
) -> Result<ID3D11Buffer> {
    let bind = if uav {
        D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_UNORDERED_ACCESS.0
    } else {
        D3D11_BIND_SHADER_RESOURCE.0
    };
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: (len.max(1) * 4) as u32,
        Usage: if data.is_some() && !uav {
            D3D11_USAGE_IMMUTABLE
        } else {
            D3D11_USAGE_DEFAULT
        },
        BindFlags: bind as u32,
        CPUAccessFlags: 0,
        MiscFlags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
        StructureByteStride: stride,
    };
    let init = data.map(|d| D3D11_SUBRESOURCE_DATA {
        pSysMem: d.as_ptr().cast(),
        SysMemPitch: 0,
        SysMemSlicePitch: 0,
    });
    let mut b = None;
    // SAFETY: `desc` is fully set; `init`, if any, points at `len` live
    // floats for the duration of the call.
    unsafe {
        gpu.device
            .CreateBuffer(&desc, init.as_ref().map(|i| i as *const _), Some(&mut b))?
    };
    Ok(b.expect("CreateBuffer succeeded without a buffer"))
}

/// An immutable constant buffer holding `data` (a multiple of 4 floats,
/// at most 64 KB; build.rs checks every conv_fixed variant fits).
fn weights_cb(gpu: &Gpu, data: &[f32]) -> Result<ID3D11Buffer> {
    debug_assert!(data.len().is_multiple_of(4) && data.len() <= 4096 * 4);
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: (data.len() * 4) as u32,
        Usage: D3D11_USAGE_IMMUTABLE,
        BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
        ..Default::default()
    };
    let init = D3D11_SUBRESOURCE_DATA {
        pSysMem: data.as_ptr().cast(),
        SysMemPitch: 0,
        SysMemSlicePitch: 0,
    };
    let mut b = None;
    // SAFETY: `desc` is fully set (a multiple of 16 bytes, at most 64 KB);
    // `init` points at that many live bytes for the duration of the call.
    unsafe { gpu.device.CreateBuffer(&desc, Some(&init), Some(&mut b))? };
    Ok(b.expect("CreateBuffer succeeded without a buffer"))
}

fn srv(gpu: &Gpu, b: &ID3D11Buffer) -> Result<ID3D11ShaderResourceView> {
    let mut v = None;
    // SAFETY: `b` is a live structured buffer with the SRV bind flag; a
    // null description views the whole buffer.
    unsafe { gpu.device.CreateShaderResourceView(b, None, Some(&mut v))? };
    Ok(v.expect("CreateShaderResourceView succeeded without a view"))
}

fn activations(gpu: &Gpu, len: usize) -> Result<Activations> {
    let buffer = float_buffer(gpu, len, None, true, 4)?;
    let read = srv(gpu, &buffer)?;
    let mut write = None;
    // SAFETY: as for `srv`, with the UAV bind flag.
    unsafe {
        gpu.device
            .CreateUnorderedAccessView(&buffer, None, Some(&mut write))?
    };
    Ok(Activations {
        _buffer: buffer,
        read,
        write: write.expect("CreateUnorderedAccessView succeeded without a view"),
    })
}

impl Network {
    /// Uploads a (validated) pack's weights and builds the shaders.
    pub fn new(gpu: &Gpu, pack: &Pack) -> Result<Self> {
        let m = &pack.manifest;
        let mut floats = Vec::new();
        let mut layers = Vec::with_capacity(m.layers.len());
        for l in &m.layers {
            // Offsets are in float4s (the shader reads float4s).
            let w_off = (floats.len() / 4) as u32;
            let (ic, oc) = (l.in_channels as usize, l.out_channels as usize);
            let weight = pack.tensor_f32(l.weight);
            let bias = pack.tensor_f32(l.bias);
            floats.extend(conv_layout(&weight, ic, oc, padded(oc)));
            let b_off = (floats.len() / 4) as u32;
            floats.extend(&bias);
            floats.resize(floats.len() + padded(oc) - oc, 0.0);

            let oc4 = l.out_channels.div_ceil(4);
            let fixed = match CONV_FIXED
                .iter()
                .find(|(i, o, _)| *i == l.in_channels && *o == oc4)
            {
                Some((_, _, cso)) => {
                    let mut data = conv_layout(&weight, ic, oc, oc4 as usize * 4);
                    data.extend(&bias);
                    data.resize(data.len() + oc4 as usize * 4 - oc, 0.0);
                    Some((shader(gpu, cso)?, weights_cb(gpu, &data)?))
                }
                None => None,
            };
            layers.push(LayerInfo {
                in_ch: l.in_channels,
                out_ch: l.out_channels,
                w_off,
                b_off,
                relu: l.activation == Activation::Relu,
                fixed,
            });
        }
        // Every layer's block is a multiple of 8 floats, so this is whole float4s.
        let weights = float_buffer(gpu, floats.len(), Some(&floats), false, 16)?;
        Ok(Self {
            name: m.name.clone(),
            unshuffle: m.model.unshuffle,
            shuffle: m.model.shuffle,
            max_ch: layers.iter().map(|l| l.out_ch).max().unwrap_or(1),
            layers,
            conv: shader(gpu, CONV_CSO)?,
            compose: shader(gpu, COMPOSE_CSO)?,
            weights: srv(gpu, &weights)?,
            layer_params: constant_buffer::<LayerParams>(gpu)?,
            compose_params: constant_buffer::<ComposeParams>(gpu)?,
            buffers: None,
        })
    }

    /// Tests: run every layer with the generic conv.hlsl.
    #[cfg(test)]
    fn without_fixed(mut self) -> Self {
        for l in &mut self.layers {
            l.fixed = None;
        }
        self
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// The output size this model produces from a `w` x `h` frame, or None
    /// if it can't take that frame (1.5x needs even sizes).
    pub fn output_size(&self, w: u32, h: u32) -> Option<(u32, u32)> {
        let u = self.unshuffle;
        (w > 0 && h > 0 && w.is_multiple_of(u) && h.is_multiple_of(u))
            .then(|| (w / u * self.shuffle, h / u * self.shuffle))
    }

    /// Runs the network on `frame` (`input` sized) into `dst` (`output`
    /// sized). Returns false, doing nothing, if `output` isn't exactly what
    /// the model makes from `input`; the caller then uses plain bicubic.
    pub(crate) fn run(
        &mut self,
        gpu: &Gpu,
        frame: &ID3D11ShaderResourceView,
        input: (u32, u32),
        dst: &ID3D11UnorderedAccessView,
        output: (u32, u32),
    ) -> Result<bool> {
        self.run_marked(gpu, frame, input, dst, output, &mut |_| {})
    }

    /// [`Network::run`], calling `mark` after each dispatch (each conv
    /// layer, then compose). The per-pass benchmark puts GPU timestamps there.
    fn run_marked(
        &mut self,
        gpu: &Gpu,
        frame: &ID3D11ShaderResourceView,
        input: (u32, u32),
        dst: &ID3D11UnorderedAccessView,
        output: (u32, u32),
        mark: &mut dyn FnMut(&ID3D11DeviceContext),
    ) -> Result<bool> {
        if self.output_size(input.0, input.1) != Some(output) {
            return Ok(false);
        }
        let pos = (input.0 / self.unshuffle, input.1 / self.unshuffle);
        if self.buffers.as_ref().map(|b| b.0) != Some(pos) {
            // Only on the first frame and after a resize.
            let len = (pos.0 * pos.1 * self.max_ch) as usize;
            self.buffers = Some((pos, [activations(gpu, len)?, activations(gpu, len)?]));
        }
        let (_, bufs) = self.buffers.as_ref().expect("just created");
        let ctx = &gpu.context;
        let last = self.layers.len() - 1;

        for (k, l) in self.layers.iter().enumerate() {
            let p = LayerParams {
                size: [pos.0, pos.1],
                in_ch: l.in_ch,
                out_ch: l.out_ch,
                w_off: l.w_off,
                b_off: l.b_off,
                relu: u32::from(l.relu),
                first: u32::from(k == 0),
                unshuffle: self.unshuffle,
                _pad: [0; 3],
            };
            let out = &bufs[k % 2];
            // The first layer reads the frame; the others the previous output.
            let src = (k > 0).then(|| bufs[(k + 1) % 2].read.clone());
            // SAFETY: `p` is a live #[repr(C)] value the size of the constant
            // buffer; every bound object is alive on this device. The output
            // buffer is unbound again before the next layer reads it.
            unsafe {
                ctx.UpdateSubresource(
                    &self.layer_params,
                    0,
                    None,
                    (&raw const p).cast::<c_void>(),
                    0,
                    0,
                );
                let blocks = match &l.fixed {
                    // All output channels per thread: one block.
                    Some((cs, cb)) => {
                        ctx.CSSetShader(cs, None);
                        ctx.CSSetConstantBuffers(
                            0,
                            Some(&[Some(self.layer_params.clone()), Some(cb.clone())]),
                        );
                        1
                    }
                    None => {
                        ctx.CSSetShader(&self.conv, None);
                        ctx.CSSetConstantBuffers(0, Some(&[Some(self.layer_params.clone())]));
                        l.out_ch.div_ceil(OC_BLOCK)
                    }
                };
                ctx.CSSetShaderResources(
                    0,
                    Some(&[Some(frame.clone()), Some(self.weights.clone()), src]),
                );
                ctx.CSSetUnorderedAccessViews(0, 1, Some([Some(out.write.clone())].as_ptr()), None);
                ctx.Dispatch(pos.0.div_ceil(GROUP), pos.1.div_ceil(GROUP), blocks);
                ctx.CSSetShaderResources(0, Some(&[None, None, None]));
                ctx.CSSetUnorderedAccessViews(0, 1, Some([None].as_ptr()), None);
            }
            mark(ctx);
        }

        let p = ComposeParams {
            in_size: [input.0, input.1],
            out_size: [output.0, output.1],
            ratio: [
                input.0 as f32 / output.0 as f32,
                input.1 as f32 / output.1 as f32,
            ],
            size: [pos.0, pos.1],
            shuffle: self.shuffle,
            _pad: [0; 3],
        };
        // SAFETY: as above; the last layer's buffer is read, `dst` written,
        // and both are unbound afterwards.
        unsafe {
            ctx.UpdateSubresource(
                &self.compose_params,
                0,
                None,
                (&raw const p).cast::<c_void>(),
                0,
                0,
            );
            ctx.CSSetShader(&self.compose, None);
            ctx.CSSetConstantBuffers(0, Some(&[Some(self.compose_params.clone())]));
            ctx.CSSetShaderResources(
                0,
                Some(&[Some(frame.clone()), Some(bufs[last % 2].read.clone())]),
            );
            ctx.CSSetUnorderedAccessViews(0, 1, Some([Some(dst.clone())].as_ptr()), None);
            ctx.Dispatch(output.0.div_ceil(GROUP), output.1.div_ceil(GROUP), 1);
            ctx.CSSetShaderResources(0, Some(&[None, None]));
            ctx.CSSetUnorderedAccessViews(0, 1, Some([None].as_ptr()), None);
        }
        mark(ctx);
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::{Network, conv_layout};
    use crate::Gpu;
    use crate::testutil::{read_rgba, rgba_texture, src_texture};
    use std::path::PathBuf;
    use xrender_pack::Pack;

    fn golden(name: &str) -> (Pack, serde_like::Golden) {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/golden")
            .join(name);
        let pack = Pack::load_dir(&dir).unwrap();
        let text = std::fs::read_to_string(dir.join("golden.json")).unwrap();
        (pack, serde_like::parse(&text))
    }

    /// Runs a golden pack on WARP and compares with PyTorch (within 1/255),
    /// with the fixed-shape convs and, separately, the generic one.
    fn check(name: &str) {
        check_with(name, true);
        check_with(name, false);
    }

    fn check_with(name: &str, fixed: bool) {
        let (pack, g) = golden(name);
        let gpu = Gpu::warp().unwrap();
        let mut net = Network::new(&gpu, &pack).unwrap();
        assert!(
            net.layers.iter().all(|l| l.fixed.is_some()),
            "{name}: a layer has no conv_fixed variant"
        );
        if !fixed {
            net = net.without_fixed();
        }
        assert_eq!(
            net.output_size(g.width, g.height),
            Some((g.out_width, g.out_height))
        );
        // RGB rows -> BGRA, like a captured frame.
        let bgra: Vec<u8> = g
            .input
            .chunks(3)
            .flat_map(|p| [p[2], p[1], p[0], 255])
            .collect();
        let (_src, src_view) = src_texture(&gpu, g.width, g.height, &bgra);
        let (dst, dst_view) = rgba_texture(&gpu, g.out_width, g.out_height);
        let ran = net
            .run(
                &gpu,
                &src_view,
                (g.width, g.height),
                &dst_view,
                (g.out_width, g.out_height),
            )
            .unwrap();
        assert!(ran);
        let got = read_rgba(&gpu, &dst, g.out_width, g.out_height);
        let mut worst = 0i32;
        for (i, px) in got.iter().enumerate() {
            for (c, &v) in px[..3].iter().enumerate() {
                let want = i32::from(g.output[i * 3 + c]);
                worst = worst.max((i32::from(v) - want).abs());
            }
        }
        assert!(
            worst <= 1,
            "{name} (fixed: {fixed}): GPU differs from PyTorch by up to {worst}/255"
        );
    }

    #[test]
    fn matches_pytorch_2x() {
        check("2x");
    }

    #[test]
    fn matches_pytorch_one_and_a_half() {
        check("1.5x");
    }

    #[test]
    fn reorders_weights_by_input_channel_and_tap() {
        // 1 input channel, 2 outputs: w[oc][0][k] = oc * 10 + k.
        let w: Vec<f32> = (0..2)
            .flat_map(|oc| (0..9).map(move |k| (oc * 10 + k) as f32))
            .collect();
        let r = conv_layout(&w, 1, 2, 8);
        assert_eq!(r.len(), 9 * 8); // padded to 8 outputs
        assert_eq!(&r[..3], &[0.0, 10.0, 0.0]); // tap 0: oc 0, oc 1, padding
        assert_eq!(&r[8..10], &[1.0, 11.0]); // tap 1
    }

    #[test]
    fn refuses_sizes_it_cannot_take() {
        let (pack, _) = golden("1.5x");
        let gpu = Gpu::warp().unwrap();
        let net = Network::new(&gpu, &pack).unwrap();
        assert_eq!(net.output_size(1280, 720), Some((1920, 1080)));
        assert_eq!(net.output_size(1281, 720), None);
    }

    /// golden.json is flat (numbers and arrays of numbers), so a few lines
    /// of parsing avoid a JSON dependency in this crate.
    mod serde_like {
        pub struct Golden {
            pub width: u32,
            pub height: u32,
            pub out_width: u32,
            pub out_height: u32,
            pub input: Vec<u8>,
            pub output: Vec<u8>,
        }

        fn field<'a>(text: &'a str, key: &str) -> &'a str {
            let start = text.find(&format!("\"{key}\":")).expect(key) + key.len() + 3;
            let rest = text[start..].trim_start();
            let end = if rest.starts_with('[') {
                rest.find(']').unwrap() + 1
            } else {
                rest.find([',', '}']).unwrap()
            };
            &rest[..end]
        }

        fn bytes(s: &str) -> Vec<u8> {
            s.trim_matches(['[', ']'])
                .split(',')
                .map(|v| v.trim().parse().unwrap())
                .collect()
        }

        pub fn parse(text: &str) -> Golden {
            let n = |k| field(text, k).trim().parse().unwrap();
            Golden {
                width: n("width"),
                height: n("height"),
                out_width: n("out_width"),
                out_height: n("out_height"),
                input: bytes(field(text, "input")),
                output: bytes(field(text, "output")),
            }
        }
    }
}

/// Per-pass GPU time on the real GPU (#67). Not run by default (needs a
/// GPU and a local pack):
///
/// ```text
/// cargo test --release -p xrender-gpu bench_passes -- --ignored --nocapture
/// ```
///
/// Uses `XRENDER_BENCH_PACK` or `packs/polyhaven-1.5x-32x3`, on a 1280x720
/// frame (720p -> 1080p for 1.5x).
#[cfg(test)]
mod bench {
    use super::Network;
    use crate::Gpu;
    use crate::testutil::{rgba_texture, src_texture};
    use std::path::PathBuf;
    use windows::Win32::Graphics::Direct3D11::{
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT, D3D11_QUERY_DESC, D3D11_QUERY_TIMESTAMP,
        D3D11_QUERY_TIMESTAMP_DISJOINT, ID3D11Asynchronous, ID3D11Query,
    };
    use xrender_pack::Pack;

    fn query(gpu: &Gpu, kind: windows::Win32::Graphics::Direct3D11::D3D11_QUERY) -> ID3D11Query {
        let mut q = None;
        let desc = D3D11_QUERY_DESC {
            Query: kind,
            MiscFlags: 0,
        };
        // SAFETY: valid description, live out-pointer.
        unsafe { gpu.device.CreateQuery(&desc, Some(&mut q)).unwrap() };
        q.unwrap()
    }

    /// Blocks until `q`'s result is ready (fine in a benchmark).
    fn wait<T: Default + PartialEq>(gpu: &Gpu, q: &ID3D11Asynchronous) -> T {
        let mut v = T::default();
        loop {
            // SAFETY: `v` is a live T, the size of this query's result.
            unsafe {
                let _ = gpu
                    .context
                    .GetData(q, Some((&raw mut v).cast()), size_of::<T>() as u32, 0);
            }
            if v != T::default() {
                return v;
            }
            std::thread::yield_now();
        }
    }

    #[test]
    #[ignore = "needs a GPU and a local pack"]
    fn bench_passes() {
        let dir = std::env::var_os("XRENDER_BENCH_PACK").map_or_else(
            || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../packs/polyhaven-1.5x-32x3"),
            PathBuf::from,
        );
        let pack = Pack::load_dir(&dir).unwrap();
        let gpu = Gpu::new(false).unwrap();
        let mut net = Network::new(&gpu, &pack).unwrap();
        let (w, h) = (1280, 720);
        let (ow, oh) = net.output_size(w, h).unwrap();
        let px: Vec<u8> = (0..w * h * 4).map(|i| (i * 7 % 251) as u8).collect();
        let (_src, src) = src_texture(&gpu, w, h, &px);
        let (_dst, dst) = rgba_texture(&gpu, ow, oh);

        let passes = net.layers.len() + 1;
        let names: Vec<String> = net
            .layers
            .iter()
            .enumerate()
            .map(|(k, l)| format!("conv {k} ({}->{} ch)", l.in_ch, l.out_ch))
            .chain(["compose".to_string()])
            .collect();
        let mut sums = vec![0.0f64; passes];
        let iters = 50;
        for it in 0..iters + 5 {
            let disjoint = query(&gpu, D3D11_QUERY_TIMESTAMP_DISJOINT);
            let stamps: Vec<ID3D11Query> = (0..=passes)
                .map(|_| query(&gpu, D3D11_QUERY_TIMESTAMP))
                .collect();
            let ctx = gpu.context.clone();
            // SAFETY: live queries on this device.
            unsafe {
                ctx.Begin(&disjoint);
                ctx.End(&stamps[0]);
            }
            let mut i = 1;
            net.run_marked(&gpu, &src, (w, h), &dst, (ow, oh), &mut |c| {
                // SAFETY: as above.
                unsafe { c.End(&stamps[i]) };
                i += 1;
            })
            .unwrap();
            // SAFETY: closes the disjoint query begun above.
            unsafe { ctx.End(&disjoint) };
            let dj: D3D11_QUERY_DATA_TIMESTAMP_DISJOINT = loop {
                let d: D3D11_QUERY_DATA_TIMESTAMP_DISJOINT = wait(&gpu, &disjoint.clone().into());
                if d.Frequency != 0 {
                    break d;
                }
            };
            let t: Vec<u64> = stamps
                .iter()
                .map(|q| wait(&gpu, &q.clone().into()))
                .collect();
            if it < 5 || dj.Disjoint.as_bool() {
                continue; // warm-up, or the clock jumped
            }
            for p in 0..passes {
                sums[p] += (t[p + 1] - t[p]) as f64 * 1000.0 / dj.Frequency as f64;
            }
        }
        println!("{} on {w}x{h} -> {ow}x{oh}, avg of {iters}:", net.name());
        let mut total = 0.0;
        for (n, s) in names.iter().zip(&sums) {
            println!("  {n:<22} {:6.2} ms", s / iters as f64);
            total += s / iters as f64;
        }
        println!("  {:<22} {total:6.2} ms", "total");
    }
}

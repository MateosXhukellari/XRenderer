//! Frame generation with motion (#61 step 3): the in-between frame from the
//! motion between two upscaled frames, instead of step 1's 50/50 mix.
//!
//! The method is the `global_full` prototype measured in
//! `training/xrender_train/framegen.py` (PR #93), on the GPU:
//!
//! 1. Grey (luma) copies of both frames, at full size and halved four times
//!    (`fg_luma`, `fg_down`). Outputs 1600 px wide or more are searched at
//!    half size (the grey copy averages 2x2 pixels; vectors are doubled for
//!    the warp): 1920x1080 cost 3.13 ms at full size (#112). Each frame's copies are made once, when it is
//!    first used, and kept while it stays in the history.
//! 2. One camera motion for the whole frame (`fg_global` + `fg_pick`): on
//!    the 1/16 copy every candidate within 6 pixels (96 px at full size) is
//!    scored by the whole image, then refined by +-1 on 1/8 and 1/4.
//! 3. Symmetric block matching per 8x8 block (`fg_search`), coarse to fine:
//!    1/4 size +-8 (plus +-2 around the camera guess), then +-1 on 1/2 and
//!    full size, then +-0.5 px in quarter steps with a parabola for the
//!    last fraction. After each level a 3x3 median (`fg_median`) removes
//!    lone wrong vectors.
//! 4. The in-between frame (`fg_warp`): each pixel mixes frame 0 at p - v and
//!    frame 1 at p + v, v spread smoothly from the block vectors. Other times
//!    than the middle scale the two halves (#109), from the same vectors.
//!
//! "Symmetric" means vectors are searched from the middle frame's point of
//! view (half forwards, half backwards), so every output pixel gets a value
//! and no holes appear. Everything is made in [`Motion::new`]; a frame
//! creates nothing.

use std::ffi::c_void;

use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_UNORDERED_ACCESS,
    D3D11_BUFFER_DESC, D3D11_COMPARISON_NEVER, D3D11_FILTER_MIN_MAG_MIP_LINEAR,
    D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, D3D11_SAMPLER_DESC, D3D11_TEXTURE_ADDRESS_CLAMP,
    D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, ID3D11Buffer, ID3D11ComputeShader,
    ID3D11SamplerState, ID3D11ShaderResourceView, ID3D11Texture2D, ID3D11UnorderedAccessView,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32G32_FLOAT, DXGI_SAMPLE_DESC,
};

use crate::{Gpu, Result};

const LUMA_CSO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fg_luma.cso"));
const DOWN_CSO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fg_down.cso"));
const GLOBAL_CSO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fg_global.cso"));
const PICK_CSO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fg_pick.cso"));
const SEARCH_WIDE_CSO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fg_search_wide.cso"));
const SEARCH_NARROW_CSO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fg_search_narrow.cso"));
const MEDIAN_CSO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fg_median.cso"));
const WARP_CSO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fg_warp.cso"));

/// Grey copies per frame: full size and halved four times (1/2 .. 1/16).
const LEVELS: usize = 5;
/// Block side in pixels; must match `BLOCK` in fg_common.hlsli.
const BLOCK: u32 = 8;
/// Threads per side of the 8x8 groups in luma/down/median/warp.
const GROUP: u32 = 8;

// The prototype's settings (framegen.py), kept equal so its measurements
// hold for this port.
/// Camera search radius on the 1/16 copy.
const GLOBAL_RADIUS: i32 = 6;
/// Tie-break toward small camera motions on the 1/16 copy.
const GLOBAL_REL_PENALTY: f32 = 0.005;
/// Window around the camera guess, in 1/4-size pixels.
const GLOBAL_WINDOW: i32 = 2;
/// Block search penalties: absolute, and relative per pixel moved.
const PENALTY: f32 = 1e-4;
const REL_PENALTY: f32 = 0.05;
/// The camera search needs pixels inside its margin on the 1/16 copy
/// (framegen.py gives no guess below this).
const GLOBAL_MIN_SIDE: u32 = 4 * (GLOBAL_RADIUS as u32 + 2);

const FLAG_INIT: u32 = 1;
const FLAG_ROUND: u32 = 2;
const FLAG_GLOBAL: u32 = 4;
const FLAG_SUBPIXEL: u32 = 8;

/// The smallest output this works at: every level at least one block.
pub(crate) const MIN_SIDE: u32 = BLOCK << (LEVELS - 1);
/// Outputs at least this wide are searched at half size (#112).
const HALF_SEARCH_FROM: u32 = 1600;

/// `cbuffer Params` in fg_common.hlsli: four 16-byte rows.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Params {
    size: [u32; 2],
    blocks: [u32; 2],
    prev_blocks: [u32; 2],
    radius: i32,
    flags: u32,
    step: f32,
    scale: f32,
    penalty: f32,
    rel_penalty: f32,
    margin: i32,
    mul: i32,
    window: i32,
    phase: f32,
}

/// A 2D texture both written (UAV) and read (SRV) by the passes.
struct Image {
    srv: ID3D11ShaderResourceView,
    uav: ID3D11UnorderedAccessView,
    _texture: ID3D11Texture2D,
}

impl Image {
    fn new(gpu: &Gpu, (w, h): (u32, u32), format: DXGI_FORMAT) -> Result<Self> {
        let desc = D3D11_TEXTURE2D_DESC {
            Width: w,
            Height: h,
            MipLevels: 1,
            ArraySize: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: (D3D11_BIND_UNORDERED_ACCESS.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let (mut t, mut srv, mut uav) = (None, None, None);
        // SAFETY: `desc` is fully set, no initial data; the views are of the
        // texture just created with both bind flags; live out-pointers.
        unsafe {
            gpu.device.CreateTexture2D(&desc, None, Some(&mut t))?;
            let tex = t
                .as_ref()
                .expect("CreateTexture2D succeeded without a texture");
            gpu.device
                .CreateShaderResourceView(tex, None, Some(&mut srv))?;
            gpu.device
                .CreateUnorderedAccessView(tex, None, Some(&mut uav))?;
        }
        Ok(Self {
            srv: srv.expect("CreateShaderResourceView succeeded without a view"),
            uav: uav.expect("CreateUnorderedAccessView succeeded without a view"),
            _texture: t.expect("checked above"),
        })
    }
}

/// A small structured buffer both written and read by the passes.
struct Small {
    srv: ID3D11ShaderResourceView,
    uav: ID3D11UnorderedAccessView,
    _buffer: ID3D11Buffer,
}

impl Small {
    fn new(gpu: &Gpu, len: u32, stride: u32) -> Result<Self> {
        let desc = D3D11_BUFFER_DESC {
            ByteWidth: len * stride,
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: (D3D11_BIND_UNORDERED_ACCESS.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
            CPUAccessFlags: 0,
            MiscFlags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
            StructureByteStride: stride,
        };
        let (mut b, mut srv, mut uav) = (None, None, None);
        // SAFETY: `desc` is fully set, no initial data; null descriptions
        // view the whole structured buffer; live out-pointers.
        unsafe {
            gpu.device.CreateBuffer(&desc, None, Some(&mut b))?;
            let buf = b.as_ref().expect("CreateBuffer succeeded without a buffer");
            gpu.device
                .CreateShaderResourceView(buf, None, Some(&mut srv))?;
            gpu.device
                .CreateUnorderedAccessView(buf, None, Some(&mut uav))?;
        }
        Ok(Self {
            srv: srv.expect("CreateShaderResourceView succeeded without a view"),
            uav: uav.expect("CreateUnorderedAccessView succeeded without a view"),
            _buffer: b.expect("checked above"),
        })
    }
}

struct Shaders {
    luma: ID3D11ComputeShader,
    down: ID3D11ComputeShader,
    global: ID3D11ComputeShader,
    pick: ID3D11ComputeShader,
    /// Up to 17x17 + 5x5 candidates (1/4 size), and up to 5x5 (the rest).
    search_wide: ID3D11ComputeShader,
    search_narrow: ID3D11ComputeShader,
    median: ID3D11ComputeShader,
    warp: ID3D11ComputeShader,
}

fn shader(gpu: &Gpu, cso: &[u8]) -> Result<ID3D11ComputeShader> {
    let mut s = None;
    // SAFETY: complete cs_5_0 bytecode from FXC; live out-pointer.
    unsafe { gpu.device.CreateComputeShader(cso, None, Some(&mut s))? };
    Ok(s.expect("CreateComputeShader succeeded without a shader"))
}

/// Block grid of an image: 8x8 blocks, a partial one at the right and
/// bottom edges.
fn blocks((w, h): (u32, u32)) -> (u32, u32) {
    (w.div_ceil(BLOCK), h.div_ceil(BLOCK))
}

/// Image sizes of the levels for a `size` frame: full, then halved
/// (rounding down, like avg_pool2d).
fn level_sizes(size: (u32, u32)) -> [(u32, u32); LEVELS] {
    let mut s = [size; LEVELS];
    for i in 1..LEVELS {
        s[i] = (s[i - 1].0 / 2, s[i - 1].1 / 2);
    }
    s
}

/// Motion-compensated in-between frames for one output size (see the
/// module docs). Grey copies are kept per frame, matching the
/// history's slots.
pub(crate) struct Motion {
    /// The output (frames and in-between frame) size.
    out_size: (u32, u32),
    /// Output pixels per search pixel: 1, or 2 for big outputs.
    factor: u32,
    /// Search levels: the output / `factor`, halved four times.
    sizes: [(u32, u32); LEVELS],
    /// Grey copies per history slot, per level.
    luma: Vec<[Image; LEVELS]>,
    /// Whether a slot's grey copies match the frame in it.
    luma_valid: Vec<bool>,
    /// The (prev, next) slots `vec` holds the motion between, so a second
    /// in-between frame of the same pair (#109) skips the search.
    searched: Option<(usize, usize)>,
    /// Whether the frame is big enough for the camera guess.
    global: bool,
    costs: Small,
    centre: Small,
    /// Block vectors: raw search output and after the median, at 1/4, 1/2
    /// and full size.
    vec_raw: [Image; 3],
    vec: [Image; 3],
    shaders: Shaders,
    params: ID3D11Buffer,
    sampler: ID3D11SamplerState,
}

impl Motion {
    /// None if `size` is too small for the five levels. Outputs from
    /// [`HALF_SEARCH_FROM`] px wide are searched at half size.
    /// `slots`: how many frames the history keeps.
    pub(crate) fn new(gpu: &Gpu, size: (u32, u32), slots: usize) -> Result<Option<Self>> {
        let factor = if size.0 >= HALF_SEARCH_FROM { 2 } else { 1 };
        Self::with_factor(gpu, size, slots, factor)
    }

    /// As [`Motion::new`], searching at `size / factor` (1 or 2).
    pub(crate) fn with_factor(
        gpu: &Gpu,
        size: (u32, u32),
        slots: usize,
        factor: u32,
    ) -> Result<Option<Self>> {
        let search = (size.0 / factor, size.1 / factor);
        if search.0 < MIN_SIDE || search.1 < MIN_SIDE {
            return Ok(None);
        }
        let sizes = level_sizes(search);
        let luma_set = || -> Result<[Image; LEVELS]> {
            Ok([
                Image::new(gpu, sizes[0], DXGI_FORMAT_R32_FLOAT)?,
                Image::new(gpu, sizes[1], DXGI_FORMAT_R32_FLOAT)?,
                Image::new(gpu, sizes[2], DXGI_FORMAT_R32_FLOAT)?,
                Image::new(gpu, sizes[3], DXGI_FORMAT_R32_FLOAT)?,
                Image::new(gpu, sizes[4], DXGI_FORMAT_R32_FLOAT)?,
            ])
        };
        let vec_set = || -> Result<[Image; 3]> {
            Ok([
                Image::new(gpu, blocks(sizes[2]), DXGI_FORMAT_R32G32_FLOAT)?,
                Image::new(gpu, blocks(sizes[1]), DXGI_FORMAT_R32G32_FLOAT)?,
                Image::new(gpu, blocks(sizes[0]), DXGI_FORMAT_R32G32_FLOAT)?,
            ])
        };
        let k = (2 * GLOBAL_RADIUS + 1) as u32;
        let mut params = None;
        let mut sampler = None;
        let pdesc = D3D11_BUFFER_DESC {
            ByteWidth: size_of::<Params>() as u32,
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
            ..Default::default()
        };
        let sdesc = D3D11_SAMPLER_DESC {
            Filter: D3D11_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D11_TEXTURE_ADDRESS_CLAMP,
            AddressV: D3D11_TEXTURE_ADDRESS_CLAMP,
            AddressW: D3D11_TEXTURE_ADDRESS_CLAMP,
            MipLODBias: 0.0,
            MaxAnisotropy: 1,
            ComparisonFunc: D3D11_COMPARISON_NEVER,
            BorderColor: [0.0; 4],
            MinLOD: 0.0,
            MaxLOD: 0.0,
        };
        // SAFETY: both descriptions are fully set (the buffer is 64 bytes, a
        // multiple of 16); live out-pointers.
        unsafe {
            gpu.device.CreateBuffer(&pdesc, None, Some(&mut params))?;
            gpu.device.CreateSamplerState(&sdesc, Some(&mut sampler))?;
        }
        Ok(Some(Self {
            out_size: size,
            factor,
            sizes,
            luma: (0..slots).map(|_| luma_set()).collect::<Result<_>>()?,
            luma_valid: vec![false; slots],
            searched: None,
            global: sizes[4].0.min(sizes[4].1) > GLOBAL_MIN_SIDE,
            costs: Small::new(gpu, k * k, 4)?,
            centre: Small::new(gpu, 1, 8)?,
            vec_raw: vec_set()?,
            vec: vec_set()?,
            shaders: Shaders {
                luma: shader(gpu, LUMA_CSO)?,
                down: shader(gpu, DOWN_CSO)?,
                global: shader(gpu, GLOBAL_CSO)?,
                pick: shader(gpu, PICK_CSO)?,
                search_wide: shader(gpu, SEARCH_WIDE_CSO)?,
                search_narrow: shader(gpu, SEARCH_NARROW_CSO)?,
                median: shader(gpu, MEDIAN_CSO)?,
                warp: shader(gpu, WARP_CSO)?,
            },
            params: params.expect("CreateBuffer succeeded without a buffer"),
            sampler: sampler.expect("CreateSamplerState succeeded without a sampler"),
        }))
    }

    /// History slot `slot` now holds a new frame: its grey copies are stale.
    pub(crate) fn frame_replaced(&mut self, slot: usize) {
        self.luma_valid[slot] = false;
        if self.searched.is_some_and(|(p, n)| p == slot || n == slot) {
            self.searched = None;
        }
    }

    /// Writes the frame at `phase` (0 = `prev`, 1 = `next`) between the
    /// frames in history slots `prev` and `next` (their RGBA views
    /// `prev_rgba`, `next_rgba`, output size) into `dst`.
    pub(crate) fn interpolate(
        &mut self,
        gpu: &Gpu,
        (prev, prev_rgba): (usize, &ID3D11ShaderResourceView),
        (next, next_rgba): (usize, &ID3D11ShaderResourceView),
        phase: f32,
        dst: &ID3D11UnorderedAccessView,
    ) {
        for (slot, rgba) in [(prev, prev_rgba), (next, next_rgba)] {
            if !self.luma_valid[slot] {
                self.grey_copies(gpu, slot, rgba);
                self.luma_valid[slot] = true;
            }
        }
        if self.searched != Some((prev, next)) {
            self.find_motion(gpu, prev, next);
            self.searched = Some((prev, next));
        }
        let out = self.out_size;
        let warp = Params {
            size: out.into(),
            blocks: blocks(self.sizes[0]).into(),
            mul: self.factor as i32,
            phase,
            ..Default::default()
        };
        self.dispatch(
            gpu,
            &self.shaders.warp,
            warp,
            &[
                Some(prev_rgba.clone()),
                Some(next_rgba.clone()),
                Some(self.vec[2].srv.clone()),
            ],
            &self.uav(dst),
            (out.0.div_ceil(GROUP), out.1.div_ceil(GROUP)),
        );
    }

    /// The block vectors between the frames in slots `prev` and `next`,
    /// from their grey copies, into `vec`.
    fn find_motion(&self, gpu: &Gpu, prev: usize, next: usize) {
        let s = self.sizes;
        if self.global {
            self.camera(gpu, prev, next);
        }
        // 1/4 size, +-8, plus the camera window.
        let level = |l: usize| (&self.luma[prev][l].srv, &self.luma[next][l].srv);
        let base = Params {
            penalty: PENALTY,
            rel_penalty: REL_PENALTY,
            step: 1.0,
            scale: 1.0,
            window: GLOBAL_WINDOW,
            ..Default::default()
        };
        let quarter = Params {
            size: s[2].into(),
            blocks: blocks(s[2]).into(),
            radius: 8,
            flags: if self.global { FLAG_GLOBAL } else { 0 },
            ..base
        };
        self.search(gpu, level(2), None, 0, quarter);
        // 1/2 size, +-1, from the 1/4 vectors x 2.
        let half = Params {
            size: s[1].into(),
            blocks: blocks(s[1]).into(),
            prev_blocks: blocks(s[2]).into(),
            radius: 1,
            flags: FLAG_INIT | FLAG_ROUND,
            scale: 2.0,
            ..base
        };
        self.search(gpu, level(1), Some(0), 1, half);
        // Full size, +-1, from the 1/2 vectors x 2.
        let full = Params {
            size: s[0].into(),
            blocks: blocks(s[0]).into(),
            prev_blocks: blocks(s[1]).into(),
            ..half
        };
        self.search(gpu, level(0), Some(1), 2, full);
        // Full size, +-0.5 px in quarter steps, plus the parabola.
        let fine = Params {
            prev_blocks: blocks(s[0]).into(),
            radius: 2,
            flags: FLAG_INIT | FLAG_SUBPIXEL,
            step: 0.25,
            scale: 1.0,
            ..full
        };
        self.search(gpu, level(0), Some(2), 2, fine);
    }

    /// Grey copies of the RGBA frame `rgba` into slot `slot`'s levels.
    fn grey_copies(&self, gpu: &Gpu, slot: usize, rgba: &ID3D11ShaderResourceView) {
        let s = self.sizes;
        let groups = |(w, h): (u32, u32)| (w.div_ceil(GROUP), h.div_ceil(GROUP));
        let p = |size: (u32, u32)| Params {
            size: size.into(),
            ..Default::default()
        };
        let l = &self.luma[slot];
        self.dispatch(
            gpu,
            &self.shaders.luma,
            Params {
                mul: self.factor as i32,
                ..p(s[0])
            },
            &[Some(rgba.clone())],
            &self.uav(&l[0].uav),
            groups(s[0]),
        );
        for i in 1..LEVELS {
            self.dispatch(
                gpu,
                &self.shaders.down,
                p(s[i]),
                &[Some(l[i - 1].srv.clone())],
                &self.uav(&l[i].uav),
                groups(s[i]),
            );
        }
    }

    /// The camera guess into `centre`, in 1/4-size pixels: radius 6 on the
    /// 1/16 copy (starting from 0), then +-1 on 1/8 and 1/4 (doubling).
    fn camera(&self, gpu: &Gpu, prev: usize, next: usize) {
        let steps = [
            (4, GLOBAL_RADIUS, 0, GLOBAL_REL_PENALTY),
            (3, 1, 2, 0.0),
            (2, 1, 2, 0.0),
        ];
        for (l, radius, mul, rel_penalty) in steps {
            let size = self.sizes[l];
            // framegen.py's margin: the largest motion at this level, + 2.
            let margin = GLOBAL_RADIUS * 16 / (1 << l) + 2;
            let p = Params {
                size: size.into(),
                radius,
                margin,
                mul,
                rel_penalty,
                ..Default::default()
            };
            let k = (2 * radius + 1) as u32;
            self.dispatch(
                gpu,
                &self.shaders.global,
                p,
                &[
                    Some(self.luma[prev][l].srv.clone()),
                    Some(self.luma[next][l].srv.clone()),
                    Some(self.centre.srv.clone()),
                ],
                &self.uav(&self.costs.uav),
                (k * k, 1),
            );
            self.dispatch(
                gpu,
                &self.shaders.pick,
                p,
                &[Some(self.costs.srv.clone())],
                &self.uav(&self.centre.uav),
                (1, 1),
            );
        }
    }

    /// One search level into `vec_raw[out]`, then the median into `vec[out]`.
    /// `coarse`: index of the level whose (median) vectors are the start.
    fn search(
        &self,
        gpu: &Gpu,
        (a, b): (&ID3D11ShaderResourceView, &ID3D11ShaderResourceView),
        coarse: Option<usize>,
        out: usize,
        p: Params,
    ) {
        let srvs = [
            Some(a.clone()),
            Some(b.clone()),
            coarse.map(|c| self.vec[c].srv.clone()),
            Some(self.centre.srv.clone()),
        ];
        let (bw, bh) = (p.blocks[0], p.blocks[1]);
        // Wide only where needed: its shared memory limits how many groups
        // run at once.
        let shader = if p.radius > 2 {
            &self.shaders.search_wide
        } else {
            &self.shaders.search_narrow
        };
        self.dispatch(
            gpu,
            shader,
            p,
            &srvs,
            &self.uav(&self.vec_raw[out].uav),
            (bw, bh),
        );
        self.dispatch(
            gpu,
            &self.shaders.median,
            p,
            &[Some(self.vec_raw[out].srv.clone())],
            &self.uav(&self.vec[out].uav),
            (bw.div_ceil(GROUP), bh.div_ceil(GROUP)),
        );
    }

    fn uav(&self, u: &ID3D11UnorderedAccessView) -> [Option<ID3D11UnorderedAccessView>; 1] {
        [Some(u.clone())]
    }

    /// Runs one pass: `p` into the constant buffer, the views bound to
    /// t0.. and u0, the linear-clamp sampler to s0; everything unbound
    /// afterwards so the next pass can bind the same resources the other
    /// way round.
    fn dispatch(
        &self,
        gpu: &Gpu,
        shader: &ID3D11ComputeShader,
        p: Params,
        srvs: &[Option<ID3D11ShaderResourceView>],
        uavs: &[Option<ID3D11UnorderedAccessView>; 1],
        (gx, gy): (u32, u32),
    ) {
        if gx == 0 || gy == 0 {
            return;
        }
        let ctx = &gpu.context;
        const NONE_SRV: [Option<ID3D11ShaderResourceView>; 4] = [None, None, None, None];
        // SAFETY: `p` is a plain 64-byte struct matching the constant
        // buffer's size; every bound object is live on this device; no
        // resource is bound as SRV and UAV at once (the callers pass
        // different resources), and all are unbound before returning.
        unsafe {
            ctx.UpdateSubresource(&self.params, 0, None, (&raw const p).cast::<c_void>(), 0, 0);
            ctx.CSSetShader(shader, None);
            ctx.CSSetConstantBuffers(0, Some(&[Some(self.params.clone())]));
            ctx.CSSetSamplers(0, Some(&[Some(self.sampler.clone())]));
            ctx.CSSetShaderResources(0, Some(srvs));
            ctx.CSSetUnorderedAccessViews(0, 1, Some(uavs.as_ptr()), None);
            ctx.Dispatch(gx, gy, 1);
            ctx.CSSetShaderResources(0, Some(&NONE_SRV[..srvs.len()]));
            ctx.CSSetUnorderedAccessViews(0, 1, Some([None].as_ptr()), None);
        }
    }

    /// The full-size block vectors (half-motions in pixels), for tests.
    #[cfg(test)]
    pub(crate) fn read_vectors(&self, gpu: &Gpu) -> (u32, u32, Vec<[f32; 2]>) {
        let (bw, bh) = blocks(self.sizes[0]);
        let data = crate::testutil::read_floats(gpu, &self.vec[2]._texture, bw, bh, 2);
        (bw, bh, data.chunks(2).map(|c| [c[0], c[1]]).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::{MIN_SIDE, Motion, blocks, level_sizes};
    use crate::Gpu;
    use crate::testutil::{read_rgba, rgba_src, rgba_texture};
    use windows::Win32::Graphics::Direct3D11::ID3D11ShaderResourceView;

    #[test]
    fn sizes_and_blocks() {
        let s = level_sizes((1920, 1080));
        assert_eq!(
            s,
            [(1920, 1080), (960, 540), (480, 270), (240, 135), (120, 67)]
        );
        assert_eq!(blocks((480, 270)), (60, 34));
        assert_eq!(MIN_SIDE, 128);
    }

    /// A smooth pseudo-random RGB image (features a few pixels wide, no
    /// repeating pattern), sampled at integer pixel `(x, y)`.
    fn texture_at(x: i32, y: i32) -> [u8; 4] {
        let hash = |gx: i32, gy: i32, c: i32| -> f32 {
            let mut h = (gx.wrapping_mul(73_856_093)
                ^ gy.wrapping_mul(19_349_663)
                ^ c.wrapping_mul(83_492_791)) as u32;
            h ^= h >> 13;
            h = h.wrapping_mul(0x5bd1_e995);
            h ^= h >> 15;
            (h & 0xffff) as f32 / 65535.0
        };
        let cell = 6;
        let (gx, gy) = (x.div_euclid(cell), y.div_euclid(cell));
        let (fx, fy) = (
            x.rem_euclid(cell) as f32 / cell as f32,
            y.rem_euclid(cell) as f32 / cell as f32,
        );
        let mut out = [0u8; 4];
        for (c, o) in out.iter_mut().take(3).enumerate() {
            let c = c as i32;
            let v00 = hash(gx, gy, c);
            let v10 = hash(gx + 1, gy, c);
            let v01 = hash(gx, gy + 1, c);
            let v11 = hash(gx + 1, gy + 1, c);
            let v = (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy) + (v01 * (1.0 - fx) + v11 * fx) * fy;
            *o = (v * 255.0).round() as u8;
        }
        out[3] = 255;
        out
    }

    /// The image moved by `shift` (content moves +shift): pixel p shows
    /// texture_at(p - shift).
    fn frame(w: u32, h: u32, shift: (i32, i32)) -> Vec<u8> {
        let mut v = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                v.extend_from_slice(&texture_at(x - shift.0, y - shift.1));
            }
        }
        v
    }

    fn psnr_inner(a: &[[u8; 4]], b: &[u8], w: u32, h: u32, border: u32) -> f64 {
        let mut se = 0.0;
        let mut n = 0.0;
        for y in border..h - border {
            for x in border..w - border {
                let i = (y * w + x) as usize;
                for c in 0..3 {
                    let d = a[i][c] as f64 - b[i * 4 + c] as f64;
                    se += d * d;
                    n += 1.0;
                }
            }
        }
        10.0 * (255.0f64 * 255.0 / (se / n).max(1e-10)).log10()
    }

    /// A fast pan (120 x 32 px between the frames: past the 1/4-size
    /// window, so only the camera guess finds it) gives the right vectors
    /// and a middle frame far closer to the truth than the 50/50 mix (WARP).
    #[test]
    fn follows_a_fast_pan_that_the_mix_ghosts() {
        let gpu = Gpu::warp().unwrap();
        let (w, h) = (640u32, 640u32);
        let half = (60, 16);
        let f0 = frame(w, h, (0, 0));
        let mid = frame(w, h, half);
        let f1 = frame(w, h, (2 * half.0, 2 * half.1));
        let (_t0, s0) = rgba_src(&gpu, w, h, &f0);
        let (_t1, s1) = rgba_src(&gpu, w, h, &f1);
        let mut m = Motion::new(&gpu, (w, h), 2)
            .unwrap()
            .expect("640 px is big enough");
        assert!(
            m.global,
            "640 px leaves pixels inside the camera search's margin"
        );
        let (out, out_uav) = rgba_texture(&gpu, w, h);
        let views: [&ID3D11ShaderResourceView; 2] = [&s0, &s1];
        m.interpolate(&gpu, (0, views[0]), (1, views[1]), 0.5, &out_uav);

        let (bw, bh, v) = m.read_vectors(&gpu);
        // Inner blocks (content there exists in both frames) carry the pan.
        let mut right = 0;
        let mut inner = 0;
        for by in 10..bh - 10 {
            for bx in 20..bw - 20 {
                let [vx, vy] = v[(by * bw + bx) as usize];
                inner += 1;
                if (vx - half.0 as f32).abs() < 0.3 && (vy - half.1 as f32).abs() < 0.3 {
                    right += 1;
                }
            }
        }
        assert!(
            right * 100 >= inner * 95,
            "{right} of {inner} inner vectors are (60, 16)"
        );

        let got = read_rgba(&gpu, &out, w, h);
        let motion = psnr_inner(&got, &mid, w, h, 140);
        let blend: Vec<[u8; 4]> = f0
            .chunks(4)
            .zip(f1.chunks(4))
            .map(|(a, b)| {
                let m = |i: usize| (a[i] as u16 + b[i] as u16).div_ceil(2) as u8;
                [m(0), m(1), m(2), 255]
            })
            .collect();
        let mix = psnr_inner(&blend, &mid, w, h, 140);
        assert!(motion > 40.0, "motion {motion:.1} dB");
        assert!(
            motion > mix + 15.0,
            "motion {motion:.1} dB vs mix {mix:.1} dB"
        );
    }

    /// Whether pixel (x, y) is part of the still "HUD" of
    /// [`still_hud_survives_a_pan`]: a 200x40 box at (220, 300) of 2 px
    /// strokes with background showing between them, like text.
    fn hud_at(x: u32, y: u32) -> bool {
        (220..420).contains(&x)
            && (300..340).contains(&y)
            && ((x / 2).is_multiple_of(4) || (y / 2).is_multiple_of(5))
    }

    /// `frame` with the white HUD drawn on top at a fixed place.
    fn with_hud(mut f: Vec<u8>, w: u32, h: u32) -> Vec<u8> {
        for y in 0..h {
            for x in 0..w {
                if hud_at(x, y) {
                    let i = ((y * w + x) * 4) as usize;
                    f[i..i + 3].copy_from_slice(&[255, 255, 255]);
                }
            }
        }
        f
    }

    /// A still HUD over a fast pan (#110): its blocks are mostly background,
    /// so the block vectors carry the pan; the HUD pixels must still stay
    /// where they are instead of being dragged with the world (WARP).
    #[test]
    fn still_hud_survives_a_pan() {
        let gpu = Gpu::warp().unwrap();
        let (w, h) = (640u32, 640u32);
        let half = (60, 16);
        let f0 = with_hud(frame(w, h, (0, 0)), w, h);
        let f1 = with_hud(frame(w, h, (2 * half.0, 2 * half.1)), w, h);
        let mid = with_hud(frame(w, h, half), w, h);
        let (_t0, s0) = rgba_src(&gpu, w, h, &f0);
        let (_t1, s1) = rgba_src(&gpu, w, h, &f1);
        let mut m = Motion::new(&gpu, (w, h), 2).unwrap().unwrap();
        let (out, out_uav) = rgba_texture(&gpu, w, h);
        m.interpolate(&gpu, (0, &s0), (1, &s1), 0.5, &out_uav);
        let got = read_rgba(&gpu, &out, w, h);

        // Every HUD pixel comes out white (within 2 levels).
        let mut wrong = 0;
        let mut total = 0;
        for y in 0..h {
            for x in 0..w {
                if hud_at(x, y) {
                    total += 1;
                    if got[(y * w + x) as usize][..3].iter().any(|&c| c < 253) {
                        wrong += 1;
                    }
                }
            }
        }
        assert_eq!(wrong, 0, "{wrong} of {total} HUD pixels were not kept");
        // The panning world away from the HUD (3 blocks around its box,
        // whose vectors the HUD pulls toward 0) still follows the motion.
        let mut se = 0.0;
        let mut n = 0.0;
        for y in 140..h - 140 {
            for x in 140..w - 140 {
                if (196..444).contains(&x) && (276..364).contains(&y) {
                    continue;
                }
                let i = (y * w + x) as usize;
                for c in 0..3 {
                    let d = got[i][c] as f64 - mid[i * 4 + c] as f64;
                    se += d * d;
                    n += 1.0;
                }
            }
        }
        let world = 10.0 * (255.0f64 * 255.0 / (se / n).max(1e-10)).log10();
        assert!(world > 40.0, "world {world:.1} dB");
    }

    /// How much fine detail an image has: the mean squared difference
    /// between a pixel and its 4 neighbours' average (green channel).
    fn detail(px: impl Fn(u32, u32) -> f64, w: u32, h: u32, border: u32) -> f64 {
        let (mut sum, mut n) = (0.0, 0.0);
        for y in border..h - border {
            for x in border..w - border {
                let around = px(x - 1, y) + px(x + 1, y) + px(x, y - 1) + px(x, y + 1);
                sum += (px(x, y) - around / 4.0).powi(2);
                n += 1.0;
            }
        }
        sum / n
    }

    /// Fine texture keeps its sharpness when the motion lands between
    /// pixels (#110): an in-between frame softer than the real ones around
    /// it flickers. The frames are 2x2 averages of a pattern twice the
    /// size, so an odd shift there is an exact half pixel here (WARP).
    #[test]
    fn fine_texture_stays_sharp_between_pixels() {
        let gpu = Gpu::warp().unwrap();
        let (w, h) = (640u32, 640u32);
        // 6 px features at twice the size: 3 px here.
        let shrunk = |shift: (i32, i32)| -> Vec<u8> {
            let big = frame(2 * w, 2 * h, shift);
            let at = |x: u32, y: u32, c: u32| big[((y * 2 * w + x) * 4 + c) as usize] as u32;
            let mut v = Vec::with_capacity((w * h * 4) as usize);
            for y in 0..h {
                for x in 0..w {
                    for c in 0..4 {
                        let (x, y) = (2 * x, 2 * y);
                        let sum =
                            at(x, y, c) + at(x + 1, y, c) + at(x, y + 1, c) + at(x + 1, y + 1, c);
                        v.push(((sum + 2) / 4) as u8);
                    }
                }
            }
            v
        };
        // Half-motion (10.5, 4.5) px.
        let mid = shrunk((21, 9));
        let (_t0, s0) = rgba_src(&gpu, w, h, &shrunk((0, 0)));
        let (_t1, s1) = rgba_src(&gpu, w, h, &shrunk((42, 18)));
        let mut m = Motion::new(&gpu, (w, h), 2).unwrap().unwrap();
        let (out, out_uav) = rgba_texture(&gpu, w, h);
        m.interpolate(&gpu, (0, &s0), (1, &s1), 0.5, &out_uav);
        let got = read_rgba(&gpu, &out, w, h);

        let i = |x: u32, y: u32| (y * w + x) as usize;
        let kept = detail(|x, y| got[i(x, y)][1] as f64, w, h, 60)
            / detail(|x, y| mid[i(x, y) * 4 + 1] as f64, w, h, 60);
        let q = psnr_inner(&got, &mid, w, h, 60);
        println!("detail kept {:.0}%, {q:.1} dB", 100.0 * kept);
        assert!(kept > 0.75, "only {:.0}% of the detail kept", 100.0 * kept);
        assert!(q > 30.0, "{q:.1} dB");
    }

    /// At other times than the middle (#109) the pan is where it should be:
    /// a quarter and three quarters of the way, from one search (WARP).
    #[test]
    fn any_time_between_the_frames() {
        let gpu = Gpu::warp().unwrap();
        let (w, h) = (640u32, 640u32);
        let (_t0, s0) = rgba_src(&gpu, w, h, &frame(w, h, (0, 0)));
        let (_t1, s1) = rgba_src(&gpu, w, h, &frame(w, h, (80, 32)));
        let mut m = Motion::new(&gpu, (w, h), 2).unwrap().unwrap();
        let (out, out_uav) = rgba_texture(&gpu, w, h);
        for (phase, shift) in [(0.25, (20, 8)), (0.75, (60, 24))] {
            m.interpolate(&gpu, (0, &s0), (1, &s1), phase, &out_uav);
            assert_eq!(m.searched, Some((0, 1)));
            let got = read_rgba(&gpu, &out, w, h);
            let q = psnr_inner(&got, &frame(w, h, shift), w, h, 140);
            assert!(q > 40.0, "phase {phase}: {q:.1} dB");
        }
        m.frame_replaced(1);
        assert_eq!(m.searched, None);
    }

    /// Still frames give zero vectors and the frame itself (WARP).
    #[test]
    fn still_frames_stay_still() {
        let gpu = Gpu::warp().unwrap();
        let (w, h) = (256u32, 192u32);
        let f = frame(w, h, (0, 0));
        let (_t, s) = rgba_src(&gpu, w, h, &f);
        let mut m = Motion::new(&gpu, (w, h), 2).unwrap().unwrap();
        assert!(!m.global, "too small for the camera search");
        let (out, out_uav) = rgba_texture(&gpu, w, h);
        m.interpolate(&gpu, (0, &s), (1, &s), 0.5, &out_uav);
        let (_, _, v) = m.read_vectors(&gpu);
        assert!(v.iter().all(|[x, y]| *x == 0.0 && *y == 0.0));
        let got = read_rgba(&gpu, &out, w, h);
        assert!(psnr_inner(&got, &f, w, h, 0) > 50.0);
    }

    /// GPU time of one in-between frame at 1280x720 and 1920x1080 (a pan
    /// of 40 x 10 px), after a warm-up. `cargo test -p xrender-gpu --release
    /// bench_motion -- --ignored --nocapture`
    #[test]
    #[ignore = "needs a GPU"]
    fn bench_motion() {
        use crate::timing::GpuTimer;
        let gpu = Gpu::new(false).unwrap();
        for (w, h) in [(1280u32, 720u32), (1920, 1080)] {
            let (_t0, s0) = rgba_src(&gpu, w, h, &frame(w, h, (0, 0)));
            let (_t1, s1) = rgba_src(&gpu, w, h, &frame(w, h, (40, 10)));
            let mut m = Motion::new(&gpu, (w, h), 2).unwrap().unwrap();
            let (_out, out_uav) = rgba_texture(&gpu, w, h);
            let mut timer = GpuTimer::new(&gpu.device).unwrap();
            let mut times = Vec::new();
            let start = std::time::Instant::now();
            while times.len() < 200 {
                // Every frame is new, as in a game: grey copies each time.
                m.frame_replaced(1);
                timer.begin(&gpu.context);
                m.interpolate(&gpu, (0, &s0), (1, &s1), 0.5, &out_uav);
                timer.end(&gpu.context);
                // SAFETY: plain call on our live context.
                unsafe { gpu.context.Flush() };
                // One pass in flight: wait for its result before the next.
                let t = loop {
                    if let Some(t) = timer.poll(&gpu.context) {
                        break t;
                    }
                    std::thread::yield_now();
                };
                if start.elapsed().as_secs() >= 3 {
                    times.push(t.as_secs_f64() * 1000.0);
                }
            }
            times.sort_by(f64::total_cmp);
            println!(
                "motion {w}x{h}: median {:.2} ms, p95 {:.2} ms",
                times[times.len() / 2],
                times[times.len() * 95 / 100]
            );
        }
    }

    /// The half-size search (#112): the same pan at twice the size,
    /// searched at half size, still lands the in-between frame (WARP).
    #[test]
    fn half_size_search_follows_a_pan() {
        let gpu = Gpu::warp().unwrap();
        let (w, h) = (1280u32, 1280u32);
        let half = (120, 32);
        let f0 = frame(w, h, (0, 0));
        let mid = frame(w, h, half);
        let f1 = frame(w, h, (2 * half.0, 2 * half.1));
        let (_t0, s0) = rgba_src(&gpu, w, h, &f0);
        let (_t1, s1) = rgba_src(&gpu, w, h, &f1);
        let mut m = Motion::with_factor(&gpu, (w, h), 2, 2).unwrap().unwrap();
        assert_eq!(m.sizes[0], (640, 640));
        let (out, out_uav) = rgba_texture(&gpu, w, h);
        m.interpolate(&gpu, (0, &s0), (1, &s1), 0.5, &out_uav);
        let got = read_rgba(&gpu, &out, w, h);
        let q = psnr_inner(&got, &mid, w, h, 280);
        assert!(q > 30.0, "half-size search: {q:.1} dB");
    }

    /// 1920 px wide outputs search at half size; 1280 at full.
    #[test]
    fn picks_the_search_size() {
        let gpu = Gpu::warp().unwrap();
        let big = Motion::new(&gpu, (1920, 1080), 2).unwrap().unwrap();
        assert_eq!((big.factor, big.sizes[0]), (2, (960, 540)));
        let small = Motion::new(&gpu, (1280, 720), 2).unwrap().unwrap();
        assert_eq!((small.factor, small.sizes[0]), (1, (1280, 720)));
    }

    #[test]
    fn too_small_gives_none() {
        let gpu = Gpu::warp().unwrap();
        assert!(Motion::new(&gpu, (127, 400), 2).unwrap().is_none());
    }
}

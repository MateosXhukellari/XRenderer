//! Frame generation, step 1 (#61): keep the last two upscaled frames and
//! show a frame between them.
//!
//! The game draws N, then N+1. When N+1 arrives, we first show an
//! in-between frame made from N and N+1, then N+1 itself one refresh later
//! ("interpolation"). A 30 fps game on a 60 Hz monitor then fills every
//! refresh, at the cost of one refresh (16.7 ms) of extra latency.
//!
//! Frames are generated at output size from the **upscaled** frames, so the
//! upscaler (bicubic or the model) runs only on real frames. The in-between
//! frame is either a plain 50/50 mix (`shaders/blend.hlsl`, step 1: ghosts on
//! motion, kept to compare) or follows the motion between the two frames
//! ([`FrameGenMode::Motion`], `motion.rs`, step 3).
//!
//! [`refresh_period`] tells the runtime how long one monitor refresh is, so
//! it can tell a game that keeps up with the monitor (nothing to generate)
//! from one that runs at half its rate.

use std::ffi::c_void;
use std::time::Duration;

use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_UNORDERED_ACCESS,
    D3D11_BUFFER_DESC, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, ID3D11Buffer,
    ID3D11ComputeShader, ID3D11ShaderResourceView, ID3D11Texture2D, ID3D11UnorderedAccessView,
};
use windows::Win32::Graphics::Dwm::{DWM_TIMING_INFO, DwmGetCompositionTimingInfo};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

use crate::clock::ticks_to_100ns;
use crate::motion::Motion;
use crate::{Gpu, Result};

/// FXC output from build.rs.
const BLEND_CSO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/blend.cso"));

/// Threads per group along x and y; must match `numthreads` in the shader.
const GROUP: u32 = 8;

/// How long one refresh of the desktop's monitor takes (16.7 ms at 60 Hz),
/// as the desktop compositor (DWM) reports it. None if it can't say.
pub fn refresh_period() -> Option<Duration> {
    let mut info = DWM_TIMING_INFO {
        cbSize: size_of::<DWM_TIMING_INFO>() as u32,
        ..Default::default()
    };
    // SAFETY: `info` is writable and its cbSize is set, as the call
    // requires; a null window asks about the whole desktop.
    unsafe { DwmGetCompositionTimingInfo(HWND::default(), &mut info) }.ok()?;
    let units = ticks_to_100ns(i64::try_from(info.qpcRefreshPeriod).ok()?);
    // Anything outside 20-500 Hz means the answer is not usable.
    (20_000..=500_000)
        .contains(&units)
        .then(|| Duration::from_nanos(units as u64 * 100))
}

/// The shader's constant buffer (`cbuffer Params`): one 16-byte row.
#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    size: [u32; 2],
    t: f32,
    _pad: f32,
}

/// How the in-between frame is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameGenMode {
    /// A plain 50/50 mix of the two frames (step 1): ghosts on motion.
    Mix,
    /// Follows the motion between the two frames (`motion.rs`). Falls back
    /// to the mix below 128x128 px output.
    Motion,
}

/// One upscaled frame: an output-sized RGBA texture the upscaler writes and
/// the blend reads.
struct Slot {
    texture: ID3D11Texture2D,
    srv: ID3D11ShaderResourceView,
    uav: ID3D11UnorderedAccessView,
}

impl Slot {
    fn new(gpu: &Gpu, size: (u32, u32)) -> Result<Self> {
        let desc = D3D11_TEXTURE2D_DESC {
            Width: size.0,
            Height: size.1,
            MipLevels: 1,
            ArraySize: 1,
            // The back buffer's format, so showing a real frame is a copy.
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: (D3D11_BIND_UNORDERED_ACCESS.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let (mut texture, mut srv, mut uav) = (None, None, None);
        // SAFETY: `desc` is fully set, no initial data; the views are of the
        // texture just created with both bind flags; live out-pointers.
        unsafe {
            gpu.device
                .CreateTexture2D(&desc, None, Some(&mut texture))?;
            let t = texture
                .as_ref()
                .expect("CreateTexture2D succeeded without a texture");
            gpu.device
                .CreateShaderResourceView(t, None, Some(&mut srv))?;
            gpu.device
                .CreateUnorderedAccessView(t, None, Some(&mut uav))?;
        }
        Ok(Self {
            texture: texture.expect("checked above"),
            srv: srv.expect("CreateShaderResourceView succeeded without a view"),
            uav: uav.expect("CreateUnorderedAccessView succeeded without a view"),
        })
    }
}

/// The last two upscaled frames, and the pass that mixes them. Made once
/// per output size; the per-frame path creates nothing.
pub(crate) struct FrameHistory {
    slots: [Slot; 2],
    /// The slot holding the newest frame.
    latest: usize,
    /// Frames pushed so far, up to 2.
    filled: u8,
    size: (u32, u32),
    shader: ID3D11ComputeShader,
    params: ID3D11Buffer,
    /// Present with [`FrameGenMode::Motion`] (and a big enough output).
    motion: Option<Motion>,
}

impl FrameHistory {
    pub(crate) fn new(gpu: &Gpu, size: (u32, u32), mode: FrameGenMode) -> Result<Self> {
        let motion = match mode {
            FrameGenMode::Motion => Motion::new(gpu, size)?,
            FrameGenMode::Mix => None,
        };
        let mut shader = None;
        let mut params = None;
        let desc = D3D11_BUFFER_DESC {
            ByteWidth: size_of::<Params>() as u32,
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
            ..Default::default()
        };
        // SAFETY: complete cs_5_0 bytecode from FXC; `desc` is fully set
        // (16 bytes); live out-pointers.
        unsafe {
            gpu.device
                .CreateComputeShader(BLEND_CSO, None, Some(&mut shader))?;
            gpu.device.CreateBuffer(&desc, None, Some(&mut params))?;
        }
        Ok(Self {
            slots: [Slot::new(gpu, size)?, Slot::new(gpu, size)?],
            latest: 1,
            filled: 0,
            size,
            shader: shader.expect("CreateComputeShader succeeded without a shader"),
            params: params.expect("CreateBuffer succeeded without a buffer"),
            motion,
        })
    }

    /// Whether in-between frames follow the motion (else: the 50/50 mix).
    pub(crate) fn follows_motion(&self) -> bool {
        self.motion.is_some()
    }

    pub(crate) fn size(&self) -> (u32, u32) {
        self.size
    }

    /// Where the next frame is written: the older slot. Call
    /// [`FrameHistory::push`] once it is written.
    pub(crate) fn incoming(&self) -> (&ID3D11UnorderedAccessView, &ID3D11Texture2D) {
        let s = &self.slots[1 - self.latest];
        (&s.uav, &s.texture)
    }

    /// The frame written to [`FrameHistory::incoming`] is now the newest.
    pub(crate) fn push(&mut self) {
        self.latest = 1 - self.latest;
        if let Some(m) = &mut self.motion {
            m.frame_replaced(self.latest);
        }
        self.filled = (self.filled + 1).min(2);
    }

    /// Whether there are two frames to mix.
    pub(crate) fn has_pair(&self) -> bool {
        self.filled == 2
    }

    /// Forgets the older frame (e.g. after a resize or a long pause, when
    /// mixing it with the next one would show something stale).
    pub(crate) fn reset(&mut self) {
        self.filled = self.filled.min(1);
    }

    /// Finds the motion between the previous and the newest frame, once
    /// per new frame (#109); [`FrameHistory::between`] then uses it. Does
    /// nothing for the plain mix or without two frames.
    pub(crate) fn find_motion(&mut self, gpu: &Gpu) {
        if !self.has_pair() {
            return;
        }
        let (prev, next) = (1 - self.latest, self.latest);
        if let Some(m) = &mut self.motion {
            m.find(
                gpu,
                (prev, &self.slots[prev].srv),
                (next, &self.slots[next].srv),
            );
        }
    }

    /// Writes the frame at time `t` between the previous (0) and the
    /// newest frame (1) into `dst` (our size; `dst_texture` is the texture
    /// `dst` views): a copy at the ends, else following the motion (found
    /// by [`FrameHistory::find_motion`]) or a plain mix. With one frame, it
    /// is copied whatever `t` is.
    pub(crate) fn between(
        &self,
        gpu: &Gpu,
        dst: &ID3D11UnorderedAccessView,
        dst_texture: &ID3D11Texture2D,
        t: f32,
    ) {
        let (prev, next) = (1 - self.latest, self.latest);
        if !self.has_pair() || t >= 1.0 {
            self.copy_slot(gpu, next, dst_texture);
        } else if t <= 0.0 {
            self.copy_slot(gpu, prev, dst_texture);
        } else if let Some(m) = &self.motion {
            m.warp(gpu, &self.slots[prev].srv, &self.slots[next].srv, dst, t);
        } else {
            self.blend(gpu, dst, t);
        }
    }

    /// Writes `lerp(previous, newest, t)` into `dst` (our size).
    pub(crate) fn blend(&self, gpu: &Gpu, dst: &ID3D11UnorderedAccessView, t: f32) {
        let (w, h) = self.size;
        if w == 0 || h == 0 {
            return;
        }
        let p = Params {
            size: [w, h],
            t,
            _pad: 0.0,
        };
        let prev = &self.slots[1 - self.latest].srv;
        let next = &self.slots[self.latest].srv;
        let ctx = &gpu.context;
        let srvs = [Some(prev.clone()), Some(next.clone())];
        let uavs = [Some(dst.clone())];
        // SAFETY: as in Upscaler::run: `p` matches the buffer's size, all
        // bound objects are live on this device, and the views are unbound
        // afterwards so the slots can be written again.
        unsafe {
            ctx.UpdateSubresource(&self.params, 0, None, (&raw const p).cast::<c_void>(), 0, 0);
            ctx.CSSetShader(&self.shader, None);
            ctx.CSSetConstantBuffers(0, Some(&[Some(self.params.clone())]));
            ctx.CSSetShaderResources(0, Some(&srvs));
            ctx.CSSetUnorderedAccessViews(0, 1, Some(uavs.as_ptr()), None);
            ctx.Dispatch(w.div_ceil(GROUP), h.div_ceil(GROUP), 1);
            ctx.CSSetShaderResources(0, Some(&[None, None]));
            ctx.CSSetUnorderedAccessViews(0, 1, Some([None].as_ptr()), None);
        }
    }

    /// Copies the newest frame into `dst`, an RGBA texture of our size
    /// (the back buffer).
    pub(crate) fn copy_latest(&self, gpu: &Gpu, dst: &ID3D11Texture2D) {
        self.copy_slot(gpu, self.latest, dst);
    }

    fn copy_slot(&self, gpu: &Gpu, slot: usize, dst: &ID3D11Texture2D) {
        // SAFETY: both textures are live on this device, single-mip, same
        // format and size.
        unsafe { gpu.context.CopyResource(dst, &self.slots[slot].texture) };
    }
}

#[cfg(test)]
mod tests {
    use super::{FrameGenMode, FrameHistory, refresh_period};
    use crate::Gpu;
    use crate::testutil::{read_rgba, rgba_texture, src_texture};
    use crate::upscale::Upscaler;

    /// Red, then blue: the mix is half of each, the copy is blue (WARP).
    #[test]
    fn blends_and_copies() {
        let gpu = Gpu::warp().unwrap();
        let up = Upscaler::new(&gpu).unwrap();
        let (w, h) = (5, 3);
        let (_r, red) = src_texture(&gpu, 1, 1, &[0, 0, 255, 255]);
        let (_b, blue) = src_texture(&gpu, 1, 1, &[255, 0, 0, 255]);
        let mut hist = FrameHistory::new(&gpu, (w, h), FrameGenMode::Mix).unwrap();
        assert!(!hist.follows_motion());
        assert!(!hist.has_pair());
        up.run(&gpu, &red, (1, 1), hist.incoming().0, (w, h));
        hist.push();
        assert!(!hist.has_pair());
        up.run(&gpu, &blue, (1, 1), hist.incoming().0, (w, h));
        hist.push();
        assert!(hist.has_pair());

        let (out, out_uav) = rgba_texture(&gpu, w, h);
        hist.blend(&gpu, &out_uav, 0.5);
        for p in read_rgba(&gpu, &out, w, h) {
            assert!(p[0].abs_diff(128) <= 1 && p[1] == 0 && p[2].abs_diff(128) <= 1);
            assert_eq!(p[3], 255);
        }
        hist.blend(&gpu, &out_uav, 1.0);
        assert!(
            read_rgba(&gpu, &out, w, h)
                .iter()
                .all(|p| *p == [0, 0, 255, 255])
        );

        hist.copy_latest(&gpu, &out);
        assert!(
            read_rgba(&gpu, &out, w, h)
                .iter()
                .all(|p| *p == [0, 0, 255, 255])
        );

        // A third frame replaces the oldest (red): now blue -> red.
        up.run(&gpu, &red, (1, 1), hist.incoming().0, (w, h));
        hist.push();
        hist.blend(&gpu, &out_uav, 0.0);
        assert!(
            read_rgba(&gpu, &out, w, h)
                .iter()
                .all(|p| *p == [0, 0, 255, 255])
        );
        hist.reset();
        assert!(!hist.has_pair());
    }

    /// Any machine with a desktop reports a refresh between 20 and 500 Hz;
    /// CI runners may have none, so only the range is checked.
    #[test]
    fn refresh_period_is_sane_when_known() {
        if let Some(p) = refresh_period() {
            assert!(p.as_secs_f64() > 0.002 && p.as_secs_f64() < 0.05, "{p:?}");
        }
    }
}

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
//! With steady timing (#109) the history keeps [`STEADY_SLOTS`] frames with
//! their times, and [`pick`] chooses what each refresh shows: the game as it
//! was a fixed delay ago, wherever that falls between its frames.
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

/// Frames kept for steady timing: the pair around the time shown, plus the
/// newer ones that arrive early.
pub(crate) const STEADY_SLOTS: usize = 4;

/// What to show for one moment of the game (#109). Frames are counted from
/// the newest: 0 is the newest, 1 the one before.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Pick {
    /// This game frame as it is.
    Frame(usize),
    /// `phase` (0..1) of the way from frame `prev` to the next newer one.
    Between { prev: usize, phase: f32 },
}

/// The picture for game time `at`, from frames with the times `times`
/// (newest first, 100 ns units; at least one). Within `snap` of a frame it is
/// that frame: real frames are sharper than made ones. After the newest it is
/// the newest (never guesses ahead), before the oldest the oldest.
pub(crate) fn pick(at: i64, times: &[i64], snap: i64) -> Pick {
    for (k, &t) in times.iter().enumerate() {
        if at < t - snap {
            continue;
        }
        if k == 0 || at <= t + snap {
            return Pick::Frame(k);
        }
        let phase = (at - t) as f32 / (times[k - 1] - t) as f32;
        return Pick::Between { prev: k, phase };
    }
    Pick::Frame(times.len().saturating_sub(1))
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

/// The last upscaled frames (two, or [`STEADY_SLOTS`]), and the passes that
/// make a frame between two of them. Made once
/// per output size; the per-frame path creates nothing.
pub(crate) struct FrameHistory {
    slots: Vec<Slot>,
    /// WGC time of the frame in each slot (100 ns units).
    times: Vec<i64>,
    /// The slot holding the newest frame.
    latest: usize,
    /// Frames pushed so far, up to the number of slots.
    filled: usize,
    size: (u32, u32),
    shader: ID3D11ComputeShader,
    params: ID3D11Buffer,
    /// Present with [`FrameGenMode::Motion`] (and a big enough output).
    motion: Option<Motion>,
}

impl FrameHistory {
    pub(crate) fn new(
        gpu: &Gpu,
        size: (u32, u32),
        mode: FrameGenMode,
        slots: usize,
    ) -> Result<Self> {
        let motion = match mode {
            FrameGenMode::Motion => Motion::new(gpu, size, slots)?,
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
            slots: (0..slots)
                .map(|_| Slot::new(gpu, size))
                .collect::<Result<_>>()?,
            times: vec![0; slots],
            latest: slots - 1,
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

    /// The slot of the frame `back` frames before the newest.
    fn slot(&self, back: usize) -> usize {
        (self.latest + self.slots.len() - back) % self.slots.len()
    }

    /// Where the next frame is written: the oldest slot. Call
    /// [`FrameHistory::push`] once it is written.
    pub(crate) fn incoming(&self) -> (&ID3D11UnorderedAccessView, &ID3D11Texture2D) {
        let s = &self.slots[(self.latest + 1) % self.slots.len()];
        (&s.uav, &s.texture)
    }

    /// The frame written to [`FrameHistory::incoming`] is now the newest;
    /// the game drew it at `time`.
    pub(crate) fn push(&mut self, time: i64) {
        self.latest = (self.latest + 1) % self.slots.len();
        self.times[self.latest] = time;
        if let Some(m) = &mut self.motion {
            m.frame_replaced(self.latest);
        }
        self.filled = (self.filled + 1).min(self.slots.len());
    }

    /// Whether there are two frames to mix.
    pub(crate) fn has_pair(&self) -> bool {
        self.filled >= 2
    }

    /// Forgets the frames so far (e.g. after a resize or a long pause, when
    /// mixing one with the next would show something stale).
    pub(crate) fn reset(&mut self) {
        self.filled = 0;
    }

    /// Writes the frame halfway between the previous and the newest frame
    /// into `dst` (our size): following the motion, or the 50/50 mix.
    pub(crate) fn middle(&mut self, gpu: &Gpu, dst: &ID3D11UnorderedAccessView) {
        self.between(gpu, dst, 1, 0.5);
    }

    /// What to show for game time `at` ([`pick`]) and the game time that
    /// picture shows. None without frames.
    pub(crate) fn pick_at(&self, at: i64, snap: i64) -> Option<(Pick, i64)> {
        let n = self.filled.min(STEADY_SLOTS);
        if n == 0 {
            return None;
        }
        let mut times = [0; STEADY_SLOTS];
        for (back, t) in times[..n].iter_mut().enumerate() {
            *t = self.times[self.slot(back)];
        }
        let p = pick(at, &times[..n], snap);
        Some(match p {
            Pick::Frame(back) => (p, times[back]),
            Pick::Between { .. } => (p, at),
        })
    }

    /// Writes the frame `phase` of the way from the frame `back` frames
    /// before the newest to the one after it into `dst` (our size).
    pub(crate) fn between(
        &mut self,
        gpu: &Gpu,
        dst: &ID3D11UnorderedAccessView,
        back: usize,
        phase: f32,
    ) {
        let (prev, next) = (self.slot(back), self.slot(back - 1));
        match &mut self.motion {
            Some(m) => m.interpolate(
                gpu,
                (prev, &self.slots[prev].srv),
                (next, &self.slots[next].srv),
                phase,
                dst,
            ),
            None => self.blend(gpu, dst, (prev, next), phase),
        }
    }

    /// Writes `lerp(prev, next, t)` of two slots into `dst` (our size).
    fn blend(
        &self,
        gpu: &Gpu,
        dst: &ID3D11UnorderedAccessView,
        (prev, next): (usize, usize),
        t: f32,
    ) {
        let (w, h) = self.size;
        if w == 0 || h == 0 {
            return;
        }
        let p = Params {
            size: [w, h],
            t,
            _pad: 0.0,
        };
        let prev = &self.slots[prev].srv;
        let next = &self.slots[next].srv;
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
        self.copy(gpu, 0, dst);
    }

    /// Copies the frame `back` frames before the newest into `dst`.
    pub(crate) fn copy(&self, gpu: &Gpu, back: usize, dst: &ID3D11Texture2D) {
        // SAFETY: both textures are live on this device, single-mip, same
        // format and size.
        unsafe {
            gpu.context
                .CopyResource(dst, &self.slots[self.slot(back)].texture)
        };
    }
}

#[cfg(test)]
mod tests {
    use super::{FrameGenMode, FrameHistory, Pick, STEADY_SLOTS, pick, refresh_period};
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
        let mut hist = FrameHistory::new(&gpu, (w, h), FrameGenMode::Mix, 2).unwrap();
        assert!(!hist.follows_motion());
        assert!(!hist.has_pair());
        up.run(&gpu, &red, (1, 1), hist.incoming().0, (w, h));
        hist.push(0);
        assert!(!hist.has_pair());
        up.run(&gpu, &blue, (1, 1), hist.incoming().0, (w, h));
        hist.push(0);
        assert!(hist.has_pair());

        let (out, out_uav) = rgba_texture(&gpu, w, h);
        hist.between(&gpu, &out_uav, 1, 0.5);
        for p in read_rgba(&gpu, &out, w, h) {
            assert!(p[0].abs_diff(128) <= 1 && p[1] == 0 && p[2].abs_diff(128) <= 1);
            assert_eq!(p[3], 255);
        }
        hist.between(&gpu, &out_uav, 1, 1.0);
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
        hist.push(0);
        hist.between(&gpu, &out_uav, 1, 0.0);
        assert!(
            read_rgba(&gpu, &out, w, h)
                .iter()
                .all(|p| *p == [0, 0, 255, 255])
        );
        hist.reset();
        assert!(!hist.has_pair());
        // The first frame after a pause has nothing to be mixed with.
        up.run(&gpu, &blue, (1, 1), hist.incoming().0, (w, h));
        hist.push(0);
        assert!(!hist.has_pair());
    }

    /// One refresh of a 60 Hz monitor, in 100 ns units.
    const R: i64 = 166_667;

    #[test]
    fn picks_a_real_frame_or_a_time_between() {
        let times = [6 * R, 3 * R, R];
        let snap = R / 4;
        assert_eq!(pick(3 * R, &times, snap), Pick::Frame(1));
        assert_eq!(pick(3 * R + 900, &times, snap), Pick::Frame(1));
        assert_eq!(pick(6 * R - 900, &times, snap), Pick::Frame(0));
        assert_eq!(pick(9 * R, &times, snap), Pick::Frame(0)); // no guessing
        assert_eq!(pick(0, &times, snap), Pick::Frame(2));
        let Pick::Between { prev, phase } = pick(4 * R, &times, snap) else {
            panic!("4 is between 3 and 6");
        };
        assert_eq!(prev, 1);
        assert!((phase - 1.0 / 3.0).abs() < 1e-3);
    }

    /// The point of #109: a game at 30 fps whose frames come a refresh early
    /// or late. Two refreshes of delay show its motion in equal steps.
    #[test]
    fn uneven_game_frames_move_evenly() {
        let gaps = [2, 2, 3, 1, 2, 1, 3, 3, 1, 2, 2, 1, 1, 2, 3, 2];
        let mut arrivals = vec![0];
        for g in gaps.iter().cycle().take(200) {
            arrivals.push(arrivals.last().unwrap() + g * R);
        }
        let mut last = None;
        for refresh in 4..300 {
            let now = refresh * R;
            // What the history holds: the newest frames that came by now.
            let mut times: Vec<i64> = arrivals.iter().copied().filter(|t| *t <= now).collect();
            times.reverse();
            times.truncate(STEADY_SLOTS);
            let shown = match pick(now - 2 * R, &times, R / 4) {
                Pick::Frame(k) => times[k],
                Pick::Between { prev, phase } => {
                    times[prev] + (phase as f64 * (times[prev - 1] - times[prev]) as f64) as i64
                }
            };
            if let Some(last) = last {
                let step: i64 = shown - last;
                assert!((step - R).abs() < 100, "refresh {refresh}: step {step}");
            }
            last = Some(shown);
        }
    }

    /// Four slots: each frame is found again by its time (WARP).
    #[test]
    fn keeps_four_frames_by_time() {
        let gpu = Gpu::warp().unwrap();
        let up = Upscaler::new(&gpu).unwrap();
        let (w, h) = (4, 4);
        let mut hist = FrameHistory::new(&gpu, (w, h), FrameGenMode::Mix, STEADY_SLOTS).unwrap();
        assert!(hist.pick_at(0, 0).is_none());
        let (out, out_uav) = rgba_texture(&gpu, w, h);
        for i in 0..6u8 {
            let (_t, s) = src_texture(&gpu, 1, 1, &[0, 0, 40 * i, 255]);
            up.run(&gpu, &s, (1, 1), hist.incoming().0, (w, h));
            hist.push(100 * i64::from(i));
        }
        let red = |out| read_rgba(&gpu, out, w, h)[0][0];
        assert_eq!(hist.pick_at(300, 5), Some((Pick::Frame(2), 300)));
        hist.copy(&gpu, 2, &out);
        assert!(red(&out).abs_diff(120) <= 1);
        let Some((Pick::Between { prev, phase }, 225)) = hist.pick_at(225, 5) else {
            panic!("225 is between 200 and 300");
        };
        hist.between(&gpu, &out_uav, prev, phase);
        assert!(red(&out).abs_diff(90) <= 1);
        // Frames 0 and 1 are gone: the oldest is frame 2.
        assert_eq!(hist.pick_at(0, 5), Some((Pick::Frame(3), 200)));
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

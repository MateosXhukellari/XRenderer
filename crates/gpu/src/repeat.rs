//! Repeated frames (#61): tells whether a captured frame shows the same
//! picture as the one before it.
//!
//! Some games hand Windows every frame twice. Monster Hunter World capped
//! at 30 fps reached the capture as 60 updates a second, so frame
//! generation took the game for a 60 fps one and never ran. Repeats are
//! exact copies, so `shaders/fg_repeat.hlsl` compares a grid of every 4th
//! pixel (1/16 of them) with the previous frame's and counts changes.
//!
//! The check is asynchronous: [`RepeatCheck::submit`] queues it on the GPU
//! as soon as a frame arrives, and [`RepeatCheck::next`] collects the
//! answers in order, waiting only if one is asked for before the GPU got to
//! it. The runtime submits on arrival and asks when a swap chain slot opens,
//! usually several ms later, so the CPU rarely waits. A sync readback here
//! waited 2.5 ms on average (max 55 ms), mostly for the previous frame's
//! upscale to finish.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_UNORDERED_ACCESS, D3D11_BUFFER_DESC,
    D3D11_CPU_ACCESS_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE,
    D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, D3D11_USAGE_DEFAULT, D3D11_USAGE_STAGING, ID3D11Buffer,
    ID3D11ComputeShader, ID3D11UnorderedAccessView,
};

use crate::capture::CapturedFrame;
use crate::{Gpu, Result};

const REPEAT_CSO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fg_repeat.cso"));

/// Every STRIDE-th pixel in x and y is compared; must match the shader.
const STRIDE: u32 = 4;
/// Threads per side of the shader's 8x8 groups.
const GROUP: u32 = 8;
/// Checks that can be on the GPU at once, each with its own readback
/// buffer. A fifth submit first waits for the oldest answer.
const IN_FLIGHT: usize = 4;

/// `cbuffer Params` in fg_repeat.hlsl: one 16-byte row.
#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    samples: [u32; 2],
    _pad: [u32; 2],
}

/// The previous frame's samples, for one frame size.
struct Samples {
    grid: (u32, u32),
    uav: ID3D11UnorderedAccessView,
    _buffer: ID3D11Buffer,
}

/// One frame's answer, from [`RepeatCheck::next`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Checked {
    /// Same picture as the frame submitted before it.
    pub repeat: bool,
    /// The frame's WGC timestamp, as it was when submitted.
    pub captured: Option<i64>,
}

/// A submitted check whose answer has not been read yet.
struct Pending {
    readback: usize,
    /// First frame after a size change: no previous frame to compare with.
    fresh: bool,
    captured: Option<i64>,
}

/// Compares each captured frame with the previous one (see the module
/// docs). Buffers are made on the first frame and again only when the size
/// changes.
pub struct RepeatCheck {
    shader: ID3D11ComputeShader,
    params: ID3D11Buffer,
    changed: ID3D11Buffer,
    changed_uav: ID3D11UnorderedAccessView,
    readbacks: Vec<ID3D11Buffer>,
    next_readback: usize,
    pending: VecDeque<Pending>,
    /// Answers read early (when all readbacks were in use).
    done: VecDeque<Checked>,
    samples: Option<Samples>,
    wait: Duration,
}

fn structured(gpu: &Gpu, len: u32) -> Result<(ID3D11Buffer, ID3D11UnorderedAccessView)> {
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: len * 4,
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: D3D11_BIND_UNORDERED_ACCESS.0 as u32,
        CPUAccessFlags: 0,
        MiscFlags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
        StructureByteStride: 4,
    };
    let (mut b, mut uav) = (None, None);
    // SAFETY: `desc` is fully set, no initial data; a null description
    // views the whole structured buffer; live out-pointers.
    unsafe {
        gpu.device.CreateBuffer(&desc, None, Some(&mut b))?;
        let buf = b.as_ref().expect("CreateBuffer succeeded without a buffer");
        gpu.device
            .CreateUnorderedAccessView(buf, None, Some(&mut uav))?;
    }
    Ok((
        b.expect("checked above"),
        uav.expect("CreateUnorderedAccessView succeeded without a view"),
    ))
}

impl RepeatCheck {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        let (mut shader, mut params) = (None, None);
        let pdesc = D3D11_BUFFER_DESC {
            ByteWidth: size_of::<Params>() as u32,
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
            ..Default::default()
        };
        let rdesc = D3D11_BUFFER_DESC {
            ByteWidth: 4,
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            MiscFlags: 0,
            StructureByteStride: 0,
        };
        let mut readbacks = Vec::with_capacity(IN_FLIGHT);
        // SAFETY: complete cs_5_0 bytecode from FXC; both descriptions are
        // fully set; live out-pointers.
        unsafe {
            gpu.device
                .CreateComputeShader(REPEAT_CSO, None, Some(&mut shader))?;
            gpu.device.CreateBuffer(&pdesc, None, Some(&mut params))?;
            for _ in 0..IN_FLIGHT {
                let mut b = None;
                gpu.device.CreateBuffer(&rdesc, None, Some(&mut b))?;
                readbacks.push(b.expect("CreateBuffer succeeded without a buffer"));
            }
        }
        let (changed, changed_uav) = structured(gpu, 1)?;
        Ok(Self {
            shader: shader.expect("CreateComputeShader succeeded without a shader"),
            params: params.expect("CreateBuffer succeeded without a buffer"),
            changed,
            changed_uav,
            readbacks,
            next_readback: 0,
            pending: VecDeque::with_capacity(IN_FLIGHT),
            done: VecDeque::new(),
            samples: None,
            wait: Duration::ZERO,
        })
    }

    /// Reads the oldest pending answer. With `block` false, returns None
    /// instead of waiting when the GPU has not finished it yet.
    fn read_oldest(&mut self, gpu: &Gpu, block: bool) -> Result<Option<Checked>> {
        let Some(p) = self.pending.front() else {
            return Ok(None);
        };
        let buffer = &self.readbacks[p.readback];
        let flags = if block {
            0
        } else {
            D3D11_MAP_FLAG_DO_NOT_WAIT.0 as u32
        };
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        // SAFETY: the staging buffer is CPU-readable, 4 bytes, and mapped
        // only while its one u32 is read. With DO_NOT_WAIT, Map fails
        // (DXGI_ERROR_WAS_STILL_DRAWING) instead of blocking.
        let changed = unsafe {
            if let Err(e) = gpu
                .context
                .Map(buffer, 0, D3D11_MAP_READ, flags, Some(&mut mapped))
            {
                if block {
                    return Err(e);
                }
                return Ok(None);
            }
            let n = *mapped.pData.cast::<u32>();
            gpu.context.Unmap(buffer, 0);
            n
        };
        let p = self.pending.pop_front().expect("front checked above");
        // A new buffer held no previous frame, so its count means nothing.
        Ok(Some(Checked {
            repeat: !p.fresh && changed == 0,
            captured: p.captured,
        }))
    }

    /// Queues the comparison of `frame` with the frame submitted before it.
    /// Its answer comes from [`RepeatCheck::next`], after the answers of
    /// earlier submits. The first frame, and the first after a size change,
    /// is never a repeat.
    pub fn submit(&mut self, gpu: &Gpu, frame: &CapturedFrame) -> Result<()> {
        if self.pending.len() == IN_FLIGHT {
            let start = Instant::now();
            let c = self.read_oldest(gpu, true)?.expect("pending is full");
            self.wait += start.elapsed();
            self.done.push_back(c);
        }
        let grid = (
            frame.width.div_ceil(STRIDE).max(1),
            frame.height.div_ceil(STRIDE).max(1),
        );
        let fresh = self.samples.as_ref().is_none_or(|s| s.grid != grid);
        if fresh {
            let (buffer, uav) = structured(gpu, grid.0 * grid.1)?;
            self.samples = Some(Samples {
                grid,
                uav,
                _buffer: buffer,
            });
        }
        let samples = self.samples.as_ref().expect("set above");
        let p = Params {
            samples: [grid.0, grid.1],
            _pad: [0; 2],
        };
        let readback = self.next_readback;
        self.next_readback = (readback + 1) % IN_FLIGHT;
        let ctx = &gpu.context;
        let uavs = [Some(samples.uav.clone()), Some(self.changed_uav.clone())];
        // SAFETY: `p` matches the 16-byte constant buffer; every bound
        // object is live on this device and unbound before returning; the
        // readback is not pending (at most IN_FLIGHT are, and the oldest
        // was read above when all were).
        unsafe {
            ctx.UpdateSubresource(&self.params, 0, None, (&raw const p).cast::<c_void>(), 0, 0);
            ctx.ClearUnorderedAccessViewUint(&self.changed_uav, &[0; 4]);
            ctx.CSSetShader(&self.shader, None);
            ctx.CSSetConstantBuffers(0, Some(&[Some(self.params.clone())]));
            ctx.CSSetShaderResources(0, Some(&[Some(frame.view.clone())]));
            ctx.CSSetUnorderedAccessViews(0, 2, Some(uavs.as_ptr()), None);
            ctx.Dispatch(grid.0.div_ceil(GROUP), grid.1.div_ceil(GROUP), 1);
            ctx.CSSetShaderResources(0, Some(&[None]));
            ctx.CSSetUnorderedAccessViews(0, 2, Some([None, None].as_ptr()), None);
            ctx.CopyResource(&self.readbacks[readback], &self.changed);
            // Start the GPU on it now; otherwise the commands can sit in
            // the driver's buffer until the next present.
            ctx.Flush();
        }
        self.pending.push_back(Pending {
            readback,
            fresh,
            captured: frame.captured,
        });
        Ok(())
    }

    /// The oldest answer not yet returned, or None if every submitted frame
    /// was answered. With `block` false it also returns None while the GPU
    /// is still on that check; with `block` true it waits (see
    /// [`RepeatCheck::take_wait`]).
    pub fn next(&mut self, gpu: &Gpu, block: bool) -> Result<Option<Checked>> {
        if let Some(c) = self.done.pop_front() {
            return Ok(Some(c));
        }
        let start = Instant::now();
        let c = self.read_oldest(gpu, block)?;
        if block {
            self.wait += start.elapsed();
        }
        Ok(c)
    }

    /// Submitted frames whose answer [`RepeatCheck::next`] has not returned.
    pub fn unanswered(&self) -> usize {
        self.pending.len() + self.done.len()
    }

    /// How long the CPU waited for answers since the last call, and resets
    /// it to zero.
    pub fn take_wait(&mut self) -> Duration {
        std::mem::take(&mut self.wait)
    }
}

#[cfg(test)]
mod tests {
    use super::RepeatCheck;
    use crate::Gpu;
    use crate::capture::CapturedFrame;
    use crate::testutil::src_texture;

    fn frame(gpu: &Gpu, w: u32, h: u32, px: &[u8]) -> CapturedFrame {
        let (texture, view) = src_texture(gpu, w, h, px);
        CapturedFrame {
            texture,
            view,
            width: w,
            height: h,
            captured: None,
        }
    }

    /// Submits `frame` and waits for its answer.
    fn check(gpu: &Gpu, c: &mut RepeatCheck, f: &CapturedFrame) -> bool {
        c.submit(gpu, f).unwrap();
        c.next(gpu, true).unwrap().unwrap().repeat
    }

    /// The same picture twice is a repeat; one changed pixel on the grid is
    /// not; a new size starts over (WARP).
    #[test]
    fn spots_repeats() {
        let gpu = Gpu::warp().unwrap();
        let (w, h) = (37, 21);
        let a: Vec<u8> = (0..w * h * 4).map(|i| (i * 7 % 251) as u8).collect();
        let mut b = a.clone();
        let i = ((8 * w + 12) * 4) as usize; // pixel (12, 8): on the grid
        b[i] = b[i].wrapping_add(40);
        let mut c = RepeatCheck::new(&gpu).unwrap();
        assert!(!check(&gpu, &mut c, &frame(&gpu, w, h, &a)));
        assert!(check(&gpu, &mut c, &frame(&gpu, w, h, &a)));
        assert!(!check(&gpu, &mut c, &frame(&gpu, w, h, &b)));
        assert!(check(&gpu, &mut c, &frame(&gpu, w, h, &b)));
        let small: Vec<u8> = vec![9; 16 * 16 * 4];
        assert!(!check(&gpu, &mut c, &frame(&gpu, 16, 16, &small)));
        assert!(check(&gpu, &mut c, &frame(&gpu, 16, 16, &small)));
        assert_eq!(c.next(&gpu, true).unwrap(), None);
    }

    /// Many submits before any answer is read: the answers come back in
    /// order, with their timestamps, past the readback ring's size.
    #[test]
    fn answers_in_order() {
        let gpu = Gpu::warp().unwrap();
        let (w, h) = (20, 12);
        let a: Vec<u8> = vec![50; (w * h * 4) as usize];
        let b: Vec<u8> = vec![90; (w * h * 4) as usize];
        let pictures = [&a, &a, &b, &b, &b, &a, &b];
        let mut c = RepeatCheck::new(&gpu).unwrap();
        for (t, px) in pictures.iter().enumerate() {
            let mut f = frame(&gpu, w, h, px);
            f.captured = Some(t as i64);
            c.submit(&gpu, &f).unwrap();
        }
        assert_eq!(c.unanswered(), pictures.len());
        let mut got = Vec::new();
        while let Some(x) = c.next(&gpu, true).unwrap() {
            got.push((x.repeat, x.captured.unwrap()));
        }
        let want = [false, true, false, true, true, false, false];
        let want: Vec<(bool, i64)> = want.iter().copied().zip(0..).collect();
        assert_eq!(got, want);
        assert_eq!(c.unanswered(), 0);
    }
}

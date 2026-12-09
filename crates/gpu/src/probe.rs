//! Edge-steepness probe (#75): measures how hard the game's edges are, so
//! training can use the same kind of low-resolution image (see
//! `shaders/edge_probe.hlsl` for the measure). Only a histogram of numbers
//! comes back to the CPU; no pixels are copied or stored.
//!
//! [`EdgeProbe::add`] runs on each frame and adds into one GPU histogram.
//! [`EdgeProbe::flush`] (about once a second) copies it to a staging buffer
//! the CPU can read and clears it. [`EdgeProbe::poll`] reads a copy once the
//! GPU has finished it, without waiting, so the frame loop never stalls.

use std::ffi::c_void;

use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_UNORDERED_ACCESS, D3D11_BUFFER_DESC, D3D11_BUFFER_UAV,
    D3D11_BUFFER_UAV_FLAG_RAW, D3D11_CPU_ACCESS_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, D3D11_MAP_READ,
    D3D11_MAPPED_SUBRESOURCE, D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS,
    D3D11_UAV_DIMENSION_BUFFER, D3D11_UNORDERED_ACCESS_VIEW_DESC,
    D3D11_UNORDERED_ACCESS_VIEW_DESC_0, D3D11_USAGE_DEFAULT, D3D11_USAGE_STAGING, ID3D11Buffer,
    ID3D11ComputeShader, ID3D11UnorderedAccessView,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS;

use crate::{CapturedFrame, Gpu, Result};

const EDGE_PROBE_CSO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/edge_probe.cso"));

/// Histogram bins; must match `BINS` in the shader and `edges.py`.
pub const BINS: usize = 20;
/// Threads per group along x and y; must match `numthreads` in the shader.
const GROUP: u32 = 16;
/// Copies that may wait for the GPU at once.
const STAGING: usize = 2;

#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    size: [u32; 2],
    _pad: [u32; 2],
}

/// Edge-steepness histogram: `counts[i]` edges had steepness in
/// `[i / BINS, (i + 1) / BINS)` (the last bin includes 1.0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EdgeStats {
    pub counts: [u32; BINS],
}

impl EdgeStats {
    /// Number of edges measured.
    pub fn edges(&self) -> u64 {
        self.counts.iter().map(|&c| u64::from(c)).sum()
    }

    /// Median steepness, interpolated inside its bin. None without edges.
    /// Same rule as `edges.py`'s `median`.
    pub fn median(&self) -> Option<f64> {
        let total = self.edges();
        if total == 0 {
            return None;
        }
        let half = total as f64 / 2.0;
        let mut below = 0.0;
        for (i, &c) in self.counts.iter().enumerate() {
            let c = f64::from(c);
            if c > 0.0 && below + c >= half {
                return Some((i as f64 + (half - below) / c) / BINS as f64);
            }
            below += c;
        }
        Some(1.0)
    }

    /// Share of edges that are hard 1-pixel steps (steepness >= 0.95, the
    /// last bin): rendering without anti-aliasing.
    pub fn hard_share(&self) -> f64 {
        let total = self.edges();
        if total == 0 {
            return 0.0;
        }
        f64::from(self.counts[BINS - 1]) / total as f64
    }
}

pub struct EdgeProbe {
    shader: ID3D11ComputeShader,
    params: ID3D11Buffer,
    hist: ID3D11Buffer,
    uav: ID3D11UnorderedAccessView,
    staging: [ID3D11Buffer; STAGING],
    /// Copied into and not read yet.
    pending: [bool; STAGING],
    /// The staging buffer the next `flush` uses; also the oldest pending.
    next: usize,
}

fn buffer(gpu: &Gpu, desc: &D3D11_BUFFER_DESC) -> Result<ID3D11Buffer> {
    let mut b = None;
    // SAFETY: `desc` is fully set, no initial data, live out-pointer.
    unsafe { gpu.device.CreateBuffer(desc, None, Some(&mut b))? };
    Ok(b.expect("CreateBuffer succeeded without a buffer"))
}

impl EdgeProbe {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        let mut shader = None;
        // SAFETY: complete cs_5_0 bytecode from FXC; live out-pointer.
        unsafe {
            gpu.device
                .CreateComputeShader(EDGE_PROBE_CSO, None, Some(&mut shader))?
        };
        let params = buffer(
            gpu,
            &D3D11_BUFFER_DESC {
                ByteWidth: size_of::<Params>() as u32,
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
                ..Default::default()
            },
        )?;
        let bytes = (BINS * 4) as u32;
        // A raw (byte-address) buffer: the shader adds into it atomically.
        let hist = buffer(
            gpu,
            &D3D11_BUFFER_DESC {
                ByteWidth: bytes,
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_UNORDERED_ACCESS.0 as u32,
                MiscFlags: D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS.0 as u32,
                ..Default::default()
            },
        )?;
        let view = D3D11_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D11_UAV_DIMENSION_BUFFER,
            Anonymous: D3D11_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D11_BUFFER_UAV {
                    FirstElement: 0,
                    NumElements: BINS as u32,
                    Flags: D3D11_BUFFER_UAV_FLAG_RAW.0 as u32,
                },
            },
        };
        let mut uav = None;
        // SAFETY: `hist` allows raw views and holds BINS 4-byte elements, as
        // `view` says; live out-pointer.
        unsafe {
            gpu.device
                .CreateUnorderedAccessView(&hist, Some(&view), Some(&mut uav))?
        };
        let staging_desc = D3D11_BUFFER_DESC {
            ByteWidth: bytes,
            Usage: D3D11_USAGE_STAGING,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            ..Default::default()
        };
        let probe = Self {
            shader: shader.expect("CreateComputeShader succeeded without a shader"),
            params,
            hist,
            uav: uav.expect("CreateUnorderedAccessView succeeded without a view"),
            staging: [buffer(gpu, &staging_desc)?, buffer(gpu, &staging_desc)?],
            pending: [false; STAGING],
            next: 0,
        };
        probe.clear(gpu);
        Ok(probe)
    }

    fn clear(&self, gpu: &Gpu) {
        // SAFETY: `uav` is a live view of our buffer on this device.
        unsafe { gpu.context.ClearUnorderedAccessViewUint(&self.uav, &[0; 4]) };
    }

    /// Adds `frame`'s edges to the histogram. Creates nothing.
    pub fn add(&self, gpu: &Gpu, frame: &CapturedFrame) {
        let (w, h) = (frame.width, frame.height);
        if w < 4 || h < 4 {
            return;
        }
        let p = Params {
            size: [w, h],
            _pad: [0; 2],
        };
        let ctx = &gpu.context;
        let srvs = [Some(frame.view.clone())];
        let uavs = [Some(self.uav.clone())];
        // SAFETY: `p` is a live `#[repr(C)]` value the size of the buffer;
        // all bound objects are alive on this device during the calls, and
        // the views are unbound afterwards.
        unsafe {
            ctx.UpdateSubresource(&self.params, 0, None, (&raw const p).cast::<c_void>(), 0, 0);
            ctx.CSSetShader(&self.shader, None);
            ctx.CSSetConstantBuffers(0, Some(&[Some(self.params.clone())]));
            ctx.CSSetShaderResources(0, Some(&srvs));
            ctx.CSSetUnorderedAccessViews(0, 1, Some(uavs.as_ptr()), None);
            ctx.Dispatch(w.div_ceil(GROUP), h.div_ceil(GROUP), 1);
            ctx.CSSetShaderResources(0, Some(&[None]));
            ctx.CSSetUnorderedAccessViews(0, 1, Some([None].as_ptr()), None);
        }
    }

    /// Hands the histogram so far to the CPU (read it with
    /// [`EdgeProbe::poll`]) and starts a new one. A copy that was never read
    /// is overwritten.
    pub fn flush(&mut self, gpu: &Gpu) {
        // SAFETY: both buffers are live, on this device, and the same size.
        unsafe {
            gpu.context
                .CopyResource(&self.staging[self.next], &self.hist)
        };
        self.pending[self.next] = true;
        self.next = (self.next + 1) % STAGING;
        self.clear(gpu);
    }

    /// The oldest flushed histogram the GPU has finished, if any. Never
    /// waits for the GPU.
    pub fn poll(&mut self, gpu: &Gpu) -> Option<EdgeStats> {
        let i = (0..STAGING)
            .map(|k| (self.next + k) % STAGING)
            .find(|&i| self.pending[i])?;
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        // SAFETY: a staging buffer with CPU read access; DO_NOT_WAIT makes
        // Map fail (DXGI_ERROR_WAS_STILL_DRAWING) instead of blocking.
        unsafe {
            gpu.context.Map(
                &self.staging[i],
                0,
                D3D11_MAP_READ,
                D3D11_MAP_FLAG_DO_NOT_WAIT.0 as u32,
                Some(&mut mapped),
            )
        }
        .ok()?;
        let mut counts = [0u32; BINS];
        // SAFETY: the mapped buffer holds BINS u32 values (its ByteWidth),
        // and is unmapped right after the copy.
        unsafe {
            std::ptr::copy_nonoverlapping(mapped.pData.cast::<u32>(), counts.as_mut_ptr(), BINS);
            gpu.context.Unmap(&self.staging[i], 0);
        }
        self.pending[i] = false;
        Some(EdgeStats { counts })
    }
}

#[cfg(test)]
mod tests {
    use super::{BINS, EdgeProbe, EdgeStats};
    use crate::testutil::src_texture;
    use crate::{CapturedFrame, Gpu};
    use std::time::Duration;

    #[test]
    fn stats_from_counts() {
        let mut counts = [0; BINS];
        assert_eq!(EdgeStats { counts }.median(), None);
        counts[BINS - 1] = 10;
        let hard = EdgeStats { counts };
        assert_eq!(hard.edges(), 10);
        assert_eq!(hard.hard_share(), 1.0);
        assert!((hard.median().unwrap() - 0.975).abs() < 1e-9);
        let mut counts = [0; BINS];
        counts[9] = 4; // 0.45..0.5
        counts[13] = 4; // 0.65..0.7
        let mixed = EdgeStats { counts };
        assert!((mixed.median().unwrap() - 0.5).abs() < 1e-9);
        assert_eq!(mixed.hard_share(), 0.0);
    }

    /// On WARP: a hard vertical edge (black | white) is one sample per row
    /// in the last bin; a 2-pixel ramp lands at 0.5 (step 0.5 / rise 1).
    #[test]
    fn hard_and_soft_edges() {
        let hard = run(&[0, 0, 0, 255, 255, 255]);
        assert_eq!(hard.counts[BINS - 1], 4, "{hard:?}");
        assert_eq!(hard.edges(), 4);
        // 0, 0, 128, 255, 255: two equal steps of ~0.5. The first counts
        // (>= before, > after); rise over 3 px is 1.0 -> 0.5 -> bin 10.
        let soft = run(&[0, 0, 0, 128, 255, 255]);
        assert_eq!(soft.edges(), 4, "{soft:?}");
        assert_eq!(soft.counts[10], 4, "{soft:?}");
    }

    /// Runs the probe on a 6x4 grey image whose rows are all `row`.
    fn run(row: &[u8; 6]) -> EdgeStats {
        let gpu = Gpu::warp().unwrap();
        let bytes: Vec<u8> = (0..4)
            .flat_map(|_| row.iter().flat_map(|&v| [v, v, v, 255]))
            .collect();
        let (texture, view) = src_texture(&gpu, 6, 4, &bytes);
        let frame = CapturedFrame {
            texture,
            view,
            width: 6,
            height: 4,
            captured: None,
        };
        let mut probe = EdgeProbe::new(&gpu).unwrap();
        probe.add(&gpu, &frame);
        probe.flush(&gpu);
        for _ in 0..2000 {
            // SAFETY: plain call on our live context; submits queued work.
            unsafe { gpu.context.Flush() };
            if let Some(s) = probe.poll(&gpu) {
                return s;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!("histogram never arrived");
    }
}

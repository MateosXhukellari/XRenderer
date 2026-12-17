//! Repeated frames (#61): tells whether a captured frame shows the same
//! picture as the one before it.
//!
//! Some games hand Windows every frame twice. Monster Hunter World capped
//! at 30 fps reached the capture as 60 updates a second, so frame
//! generation took the game for a 60 fps one and never ran. Repeats are
//! exact copies, so `shaders/fg_repeat.hlsl` compares a grid of every 4th
//! pixel (1/16 of them) with the previous frame's and counts changes.
//!
//! The answer is needed before the frame is shown, so the count is read
//! back at once: the CPU waits for the GPU to finish the check (and the
//! work queued before it). [`RepeatCheck::wait`] reports how long that
//! took, so its cost is visible in the stats.

use std::ffi::c_void;
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_UNORDERED_ACCESS, D3D11_BUFFER_DESC,
    D3D11_CPU_ACCESS_READ, D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE,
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

/// Compares each captured frame with the previous one (see the module
/// docs). Buffers are made on the first frame and again only when the size
/// changes.
pub struct RepeatCheck {
    shader: ID3D11ComputeShader,
    params: ID3D11Buffer,
    changed: ID3D11Buffer,
    changed_uav: ID3D11UnorderedAccessView,
    readback: ID3D11Buffer,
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
        let (mut shader, mut params, mut readback) = (None, None, None);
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
        // SAFETY: complete cs_5_0 bytecode from FXC; both descriptions are
        // fully set; live out-pointers.
        unsafe {
            gpu.device
                .CreateComputeShader(REPEAT_CSO, None, Some(&mut shader))?;
            gpu.device.CreateBuffer(&pdesc, None, Some(&mut params))?;
            gpu.device.CreateBuffer(&rdesc, None, Some(&mut readback))?;
        }
        let (changed, changed_uav) = structured(gpu, 1)?;
        Ok(Self {
            shader: shader.expect("CreateComputeShader succeeded without a shader"),
            params: params.expect("CreateBuffer succeeded without a buffer"),
            changed,
            changed_uav,
            readback: readback.expect("CreateBuffer succeeded without a buffer"),
            samples: None,
            wait: Duration::ZERO,
        })
    }

    /// Whether `frame` shows the same picture as the frame passed last
    /// time. False for the first frame and after a size change.
    pub fn is_repeat(&mut self, gpu: &Gpu, frame: &CapturedFrame) -> Result<bool> {
        let grid = (frame.width.div_ceil(STRIDE), frame.height.div_ceil(STRIDE));
        if grid.0 == 0 || grid.1 == 0 {
            return Ok(false);
        }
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
        let ctx = &gpu.context;
        let uavs = [Some(samples.uav.clone()), Some(self.changed_uav.clone())];
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        let start = Instant::now();
        // SAFETY: `p` matches the 16-byte constant buffer; every bound
        // object is live on this device and unbound before returning; the
        // staging buffer is CPU-readable, 4 bytes, and mapped only while
        // its one u32 is read.
        let changed = unsafe {
            ctx.UpdateSubresource(&self.params, 0, None, (&raw const p).cast::<c_void>(), 0, 0);
            ctx.ClearUnorderedAccessViewUint(&self.changed_uav, &[0; 4]);
            ctx.CSSetShader(&self.shader, None);
            ctx.CSSetConstantBuffers(0, Some(&[Some(self.params.clone())]));
            ctx.CSSetShaderResources(0, Some(&[Some(frame.view.clone())]));
            ctx.CSSetUnorderedAccessViews(0, 2, Some(uavs.as_ptr()), None);
            ctx.Dispatch(grid.0.div_ceil(GROUP), grid.1.div_ceil(GROUP), 1);
            ctx.CSSetShaderResources(0, Some(&[None]));
            ctx.CSSetUnorderedAccessViews(0, 2, Some([None, None].as_ptr()), None);
            ctx.CopyResource(&self.readback, &self.changed);
            ctx.Map(&self.readback, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
            let n = *mapped.pData.cast::<u32>();
            ctx.Unmap(&self.readback, 0);
            n
        };
        self.wait = start.elapsed();
        // A new buffer held no previous frame, so its count means nothing.
        Ok(!fresh && changed == 0)
    }

    /// How long the last [`RepeatCheck::is_repeat`] waited for the GPU.
    pub fn wait(&self) -> Duration {
        self.wait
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
        let mut check = RepeatCheck::new(&gpu).unwrap();
        assert!(!check.is_repeat(&gpu, &frame(&gpu, w, h, &a)).unwrap());
        assert!(check.is_repeat(&gpu, &frame(&gpu, w, h, &a)).unwrap());
        assert!(!check.is_repeat(&gpu, &frame(&gpu, w, h, &b)).unwrap());
        assert!(check.is_repeat(&gpu, &frame(&gpu, w, h, &b)).unwrap());
        let small: Vec<u8> = vec![9; 16 * 16 * 4];
        assert!(!check.is_repeat(&gpu, &frame(&gpu, 16, 16, &small)).unwrap());
        assert!(check.is_repeat(&gpu, &frame(&gpu, 16, 16, &small)).unwrap());
    }
}

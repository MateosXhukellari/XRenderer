//! FSR 1 (#122): AMD's open spatial upscaler, ported to two compute passes.
//! Sharper than bicubic at about the same cost, and far cheaper than the
//! network: the middle option when the model costs too many frames.
//!
//! 1. EASU (`shaders/fsr_easu.hlsl`) upscales the captured frame along its
//!    edges into an output-sized float texture (made once per output size).
//! 2. RCAS (`shaders/fsr_rcas.hlsl`) sharpens that into the output. With
//!    sharpening off it only copies, so there is one code path.
//!
//! The Python port in `training/xrender_train/fsr.py` is the reference the
//! golden tests compare against.

use std::ffi::c_void;

use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_UNORDERED_ACCESS, D3D11_TEXTURE2D_DESC,
    D3D11_USAGE_DEFAULT, ID3D11Buffer, ID3D11ComputeShader, ID3D11ShaderResourceView,
    ID3D11Texture2D, ID3D11UnorderedAccessView,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC};

use crate::network::{constant_buffer, shader};
use crate::{Gpu, Result};

const EASU_CSO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fsr_easu.cso"));
const RCAS_CSO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fsr_rcas.cso"));

/// Threads per group along x and y; must match `numthreads` in the shaders.
const GROUP: u32 = 8;

/// RCAS strength when none is given, in stops (0 = strongest, each +1
/// halves it). The same default as the Python port, common in games.
pub const DEFAULT_SHARPNESS: f32 = 0.2;

/// `cbuffer Params`, shared by both shaders (16-byte rows).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Params {
    in_size: [u32; 2],
    out_size: [u32; 2],
    ratio: [f32; 2],
    /// RCAS strength as a factor: 2^-stops, 0 = off.
    con: f32,
    _pad: f32,
}

impl Params {
    fn new(input: (u32, u32), output: (u32, u32), con: f32) -> Self {
        Self {
            in_size: [input.0, input.1],
            out_size: [output.0, output.1],
            ratio: [
                input.0 as f32 / output.0.max(1) as f32,
                input.1 as f32 / output.1.max(1) as f32,
            ],
            con,
            _pad: 0.0,
        }
    }
}

/// RCAS's factor for a strength in stops; None = no sharpening.
fn con(sharpness: Option<f32>) -> f32 {
    sharpness.map_or(0.0, |s| (-s.max(0.0)).exp2())
}

/// EASU's output, the input of RCAS: half-float, so the step between the
/// passes loses nothing visible.
struct Middle {
    _texture: ID3D11Texture2D,
    read: ID3D11ShaderResourceView,
    write: ID3D11UnorderedAccessView,
    size: (u32, u32),
}

impl Middle {
    fn new(gpu: &Gpu, size: (u32, u32)) -> Result<Self> {
        let desc = D3D11_TEXTURE2D_DESC {
            Width: size.0,
            Height: size.1,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: (D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_UNORDERED_ACCESS.0) as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let (mut texture, mut read, mut write) = (None, None, None);
        // SAFETY: `desc` is fully set, no initial data; the out-pointers are
        // live locals of the right types, and both views are of the texture
        // just created with the matching bind flags.
        unsafe {
            gpu.device
                .CreateTexture2D(&desc, None, Some(&mut texture))?;
            let t = texture
                .as_ref()
                .expect("CreateTexture2D succeeded without a texture");
            gpu.device
                .CreateShaderResourceView(t, None, Some(&mut read))?;
            gpu.device
                .CreateUnorderedAccessView(t, None, Some(&mut write))?;
        }
        Ok(Self {
            _texture: texture.expect("checked above"),
            read: read.expect("CreateShaderResourceView succeeded without a view"),
            write: write.expect("CreateUnorderedAccessView succeeded without a view"),
            size,
        })
    }
}

pub(crate) struct Fsr {
    easu: ID3D11ComputeShader,
    rcas: ID3D11ComputeShader,
    params: ID3D11Buffer,
    con: f32,
    middle: Option<Middle>,
}

impl Fsr {
    /// `sharpness` in stops (0 = strongest); None = EASU only.
    pub(crate) fn new(gpu: &Gpu, sharpness: Option<f32>) -> Result<Self> {
        Ok(Self {
            easu: shader(gpu, EASU_CSO)?,
            rcas: shader(gpu, RCAS_CSO)?,
            params: constant_buffer::<Params>(gpu)?,
            con: con(sharpness),
            middle: None,
        })
    }

    /// Upscales `src` (`input` sized) into `dst` (`output` sized, RGBA).
    /// Makes the middle texture on the first call and when the output size
    /// changes; otherwise creates nothing.
    pub(crate) fn run(
        &mut self,
        gpu: &Gpu,
        src: &ID3D11ShaderResourceView,
        input: (u32, u32),
        dst: &ID3D11UnorderedAccessView,
        output: (u32, u32),
    ) -> Result<()> {
        if input.0 == 0 || input.1 == 0 || output.0 == 0 || output.1 == 0 {
            return Ok(());
        }
        if self.middle.as_ref().map(|m| m.size) != Some(output) {
            self.middle = None; // free the old one first
            self.middle = Some(Middle::new(gpu, output)?);
        }
        let mid = self.middle.as_ref().expect("made above");
        let p = Params::new(input, output, self.con);
        let groups = (output.0.div_ceil(GROUP), output.1.div_ceil(GROUP));
        let ctx = &gpu.context;
        // SAFETY: `p` is a live `#[repr(C)]` value the size of the buffer;
        // every bound object is alive on this device for the duration of the
        // calls. Each view is unbound before the other pass binds the same
        // texture the other way (UAV vs SRV), and all are unbound at the
        // end, so the output can be presented and the input recaptured.
        unsafe {
            ctx.UpdateSubresource(&self.params, 0, None, (&raw const p).cast::<c_void>(), 0, 0);
            ctx.CSSetConstantBuffers(0, Some(&[Some(self.params.clone())]));

            ctx.CSSetShader(&self.easu, None);
            ctx.CSSetShaderResources(0, Some(&[Some(src.clone())]));
            ctx.CSSetUnorderedAccessViews(0, 1, Some([Some(mid.write.clone())].as_ptr()), None);
            ctx.Dispatch(groups.0, groups.1, 1);
            ctx.CSSetUnorderedAccessViews(0, 1, Some([None].as_ptr()), None);

            ctx.CSSetShader(&self.rcas, None);
            ctx.CSSetShaderResources(0, Some(&[Some(mid.read.clone())]));
            ctx.CSSetUnorderedAccessViews(0, 1, Some([Some(dst.clone())].as_ptr()), None);
            ctx.Dispatch(groups.0, groups.1, 1);

            ctx.CSSetShaderResources(0, Some(&[None]));
            ctx.CSSetUnorderedAccessViews(0, 1, Some([None].as_ptr()), None);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Fsr, Params, con};
    use crate::Gpu;
    use crate::testutil::{read_rgba, rgba_texture, src_texture};

    /// The 6x4 test image, per channel, row by row (golden values below
    /// come from `training/xrender_train/fsr.py` on it).
    #[rustfmt::skip]
    const R: [[u8; 6]; 4] = [[0,0,40,220,230,240],[10,20,60,200,240,250],[30,90,120,140,30,20],[255,255,0,10,60,90]];
    #[rustfmt::skip]
    const G: [[u8; 6]; 4] = [[0,5,50,210,220,235],[15,25,70,190,235,245],[40,80,110,150,40,30],[250,245,5,20,70,100]];
    #[rustfmt::skip]
    const B: [[u8; 6]; 4] = [[0,10,60,200,210,230],[20,30,80,180,230,240],[50,70,100,160,50,40],[245,235,10,30,80,110]];

    /// `easu(lr, (6, 9))` x 255: RGB per output pixel, 9x6.
    #[rustfmt::skip]
    const EASU: [[[f32; 3]; 9]; 6] = [
        [[0.00, 0.00, 0.00], [0.00, 0.00, 0.70], [0.40, 6.57, 12.73], [22.99, 34.80, 46.61], [133.55, 134.14, 134.73], [230.00, 220.00, 210.00], [230.00, 220.00, 210.00], [235.81, 228.73, 221.65], [240.00, 235.00, 230.00]],
        [[2.62, 5.10, 7.58], [0.00, 3.64, 7.48], [4.24, 12.76, 21.28], [35.71, 46.23, 56.76], [132.30, 132.68, 133.07], [222.87, 212.38, 201.89], [240.00, 235.00, 230.00], [250.00, 245.00, 240.00], [250.00, 245.00, 240.00]],
        [[10.00, 15.00, 20.10], [10.00, 15.00, 21.01], [20.81, 29.54, 38.27], [65.35, 67.98, 70.60], [142.21, 143.26, 144.30], [182.45, 174.36, 166.27], [208.74, 204.14, 199.54], [225.64, 221.01, 216.39], [244.07, 239.40, 234.73]],
        [[11.45, 19.67, 27.90], [35.40, 38.04, 40.67], [71.48, 65.24, 59.00], [76.41, 72.04, 67.67], [150.79, 151.27, 151.74], [133.41, 139.41, 145.40], [93.13, 103.11, 113.09], [28.29, 37.94, 47.60], [22.14, 31.64, 41.14]],
        [[151.28, 151.61, 151.94], [136.50, 134.62, 132.75], [92.45, 87.59, 82.72], [93.43, 86.73, 80.02], [64.72, 70.07, 75.43], [52.68, 62.76, 72.85], [28.50, 41.74, 54.97], [23.41, 34.85, 46.28], [48.58, 58.99, 69.41]],
        [[255.00, 250.00, 245.00], [255.00, 250.00, 245.00], [195.91, 187.62, 179.32], [45.76, 46.87, 47.97], [0.00, 5.00, 10.00], [10.00, 20.00, 30.00], [43.21, 53.21, 63.22], [76.47, 86.47, 96.47], [90.00, 100.00, 110.00]],
    ];

    /// `rcas(easu(lr, (6, 9)), 0.2)` x 255, clamped to 0-255.
    #[rustfmt::skip]
    const RCAS: [[[f32; 3]; 9]; 6] = [
        [[0.00, 0.00, 0.00], [0.00, 0.00, 0.69], [0.40, 6.55, 12.69], [22.85, 34.63, 46.42], [133.79, 134.37, 134.95], [235.53, 224.99, 214.44], [225.90, 214.06, 202.23], [235.05, 227.90, 220.76], [239.24, 234.40, 229.56]],
        [[2.61, 5.08, 7.55], [0.00, 3.63, 7.46], [4.22, 12.72, 21.21], [35.01, 45.64, 56.27], [132.11, 132.49, 132.87], [225.98, 214.92, 203.86], [241.10, 236.37, 231.63], [252.09, 247.17, 242.24], [251.18, 246.16, 241.13]],
        [[10.36, 15.31, 20.32], [9.97, 14.95, 20.94], [19.83, 28.87, 37.89], [64.85, 67.28, 69.71], [146.28, 148.31, 150.34], [183.87, 173.98, 164.09], [210.53, 205.70, 200.87], [225.78, 221.10, 216.43], [244.43, 239.71, 234.99]],
        [[8.95, 17.40, 25.85], [33.82, 36.54, 39.25], [75.12, 67.24, 59.36], [66.69, 61.34, 56.00], [181.32, 180.80, 180.28], [137.76, 144.71, 151.67], [92.24, 102.74, 113.24], [22.40, 32.34, 42.27], [19.37, 28.98, 38.59]],
        [[150.80, 151.13, 151.46], [136.07, 134.20, 132.33], [79.89, 75.39, 70.89], [111.30, 100.04, 88.78], [64.51, 69.85, 75.19], [52.11, 62.27, 72.43], [21.59, 35.60, 49.61], [15.37, 27.01, 38.65], [49.21, 59.64, 70.06]],
        [[254.20, 249.21, 244.23], [254.20, 249.21, 244.23], [195.29, 187.03, 178.76], [45.61, 46.72, 47.82], [0.00, 4.98, 9.97], [9.97, 19.94, 29.91], [43.67, 53.58, 63.48], [81.68, 91.56, 101.44], [102.08, 111.98, 121.87]],
    ];

    /// Runs FSR on WARP (Windows' software GPU, so CI needs no card): the
    /// test image (as a BGRA frame) -> 9x6 RGBA.
    fn fsr(sharpness: Option<f32>) -> Vec<[u8; 4]> {
        let bgra: Vec<u8> = (0..4)
            .flat_map(|y| (0..6).flat_map(move |x| [B[y][x], G[y][x], R[y][x], 255]))
            .collect();
        let gpu = Gpu::warp().unwrap();
        let (_src, srv) = src_texture(&gpu, 6, 4, &bgra);
        let (dst, uav) = rgba_texture(&gpu, 9, 6);
        Fsr::new(&gpu, sharpness)
            .unwrap()
            .run(&gpu, &srv, (6, 4), &uav, (9, 6))
            .unwrap();
        read_rgba(&gpu, &dst, 9, 6)
    }

    fn assert_close(got: &[[u8; 4]], want: &[[[f32; 3]; 9]; 6], what: &str) {
        for (i, px) in got.iter().enumerate() {
            let w = want[i / 9][i % 9];
            for c in 0..3 {
                assert!(
                    (f32::from(px[c]) - w[c]).abs() <= 1.0,
                    "{what} pixel ({}, {}) channel {c}: got {px:?}, Python {w:?}",
                    i % 9,
                    i / 9
                );
            }
            assert_eq!(px[3], 255);
        }
    }

    #[test]
    fn easu_matches_python() {
        assert_close(&fsr(None), &EASU, "EASU");
    }

    #[test]
    fn rcas_matches_python() {
        assert_close(&fsr(Some(0.2)), &RCAS, "RCAS");
    }

    #[test]
    fn flat_stays_flat() {
        // A flat frame (black, grey, white) must come out unchanged: RCAS
        // has 0/0 there, which must not turn into NaN. Within 1 step:
        // AMD's fast reciprocal makes RCAS scale flat areas by 0.997.
        for v in [0u8, 128, 255] {
            let gpu = Gpu::warp().unwrap();
            let (_src, srv) = src_texture(&gpu, 4, 4, &[v, v, v, 255].repeat(16));
            let (dst, uav) = rgba_texture(&gpu, 6, 6);
            Fsr::new(&gpu, Some(0.0))
                .unwrap()
                .run(&gpu, &srv, (4, 4), &uav, (6, 6))
                .unwrap();
            for px in read_rgba(&gpu, &dst, 6, 6) {
                for &c in &px[..3] {
                    assert!(c.abs_diff(v) <= 1, "flat {v}: got {px:?}");
                }
                assert_eq!(px[3], 255);
            }
        }
    }

    #[test]
    fn sharpness_in_stops() {
        assert_eq!(con(None), 0.0);
        assert_eq!(con(Some(0.0)), 1.0);
        assert_eq!(con(Some(1.0)), 0.5);
        assert_eq!(con(Some(-3.0)), 1.0, "below 0 is the strongest");
    }

    #[test]
    fn params_layout() {
        assert_eq!(size_of::<Params>(), 32);
    }

    /// GPU time of both passes, 720p -> 1080p (MHW windowed) and 1080p ->
    /// 1080p. `cargo test -p xrender-gpu --release bench_fsr -- --ignored
    /// --nocapture`
    #[test]
    #[ignore = "needs a GPU"]
    fn bench_fsr() {
        use crate::timing::GpuTimer;
        let gpu = Gpu::new(false).unwrap();
        for (input, output) in [((1280, 720), (1920, 1080)), ((1920, 1080), (1920, 1080))] {
            let px: Vec<u8> = (0..input.0 * input.1 * 4)
                .map(|i| (i * 37 % 251) as u8)
                .collect();
            let (_src, view) = src_texture(&gpu, input.0, input.1, &px);
            let (_out, uav) = rgba_texture(&gpu, output.0, output.1);
            let mut fsr = Fsr::new(&gpu, Some(0.2)).unwrap();
            let mut timer = GpuTimer::new(&gpu.device).unwrap();
            let mut times = Vec::new();
            let start = std::time::Instant::now();
            while times.len() < 200 {
                timer.begin(&gpu.context);
                fsr.run(&gpu, &view, input, &uav, output).unwrap();
                timer.end(&gpu.context);
                // SAFETY: plain call on our live context.
                unsafe { gpu.context.Flush() };
                let t = loop {
                    if let Some(t) = timer.poll(&gpu.context) {
                        break t;
                    }
                    std::thread::yield_now();
                };
                if start.elapsed().as_secs() >= 2 {
                    times.push(t.as_secs_f64() * 1000.0);
                }
            }
            times.sort_by(f64::total_cmp);
            println!(
                "fsr {input:?} -> {output:?}: median {:.2} ms",
                times[times.len() / 2]
            );
        }
    }
}

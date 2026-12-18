//! The upscale pass (#13): a compute shader that reads the captured frame
//! and writes a bicubic-upscaled image of any size into an output texture
//! (the swap chain's back buffer). See `shaders/bicubic.hlsl`.
//!
//! A compute shader is a GPU program that runs one thread per output pixel
//! here, without the triangle/rasterizer machinery of drawing. The trained
//! network (#14) will run the same way, as more passes after this one.

use std::ffi::c_void;

use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_CONSTANT_BUFFER, D3D11_BUFFER_DESC, D3D11_USAGE_DEFAULT, ID3D11Buffer,
    ID3D11ComputeShader, ID3D11ShaderResourceView, ID3D11UnorderedAccessView,
};

use crate::{Gpu, Result};

/// FXC output from build.rs.
const BICUBIC_CSO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/bicubic.cso"));

/// Threads per group along x and y; must match `numthreads` in the shader.
const GROUP: u32 = 8;

/// The shader's constant buffer (`cbuffer Params`), laid out as HLSL packs
/// it: 16-byte rows.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Params {
    in_size: [u32; 2],
    out_size: [u32; 2],
    ratio: [f32; 2],
    _pad: [f32; 2],
}

impl Params {
    fn new(input: (u32, u32), output: (u32, u32)) -> Self {
        Self {
            in_size: [input.0, input.1],
            out_size: [output.0, output.1],
            ratio: [
                input.0 as f32 / output.0.max(1) as f32,
                input.1 as f32 / output.1.max(1) as f32,
            ],
            _pad: [0.0; 2],
        }
    }
}

pub(crate) struct Upscaler {
    shader: ID3D11ComputeShader,
    params: ID3D11Buffer,
}

impl Upscaler {
    pub(crate) fn new(gpu: &Gpu) -> Result<Self> {
        let mut shader = None;
        // SAFETY: the bytecode is a complete cs_5_0 object from FXC; the
        // out-pointer is a live local of the right type.
        unsafe {
            gpu.device
                .CreateComputeShader(BICUBIC_CSO, None, Some(&mut shader))?
        };
        let desc = D3D11_BUFFER_DESC {
            ByteWidth: size_of::<Params>() as u32,
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
            ..Default::default()
        };
        let mut params = None;
        // SAFETY: `desc` is fully set (size is a multiple of 16), no
        // initial data, and the out-pointer is a live local.
        unsafe { gpu.device.CreateBuffer(&desc, None, Some(&mut params))? };
        Ok(Self {
            shader: shader.expect("CreateComputeShader succeeded without a shader"),
            params: params.expect("CreateBuffer succeeded without a buffer"),
        })
    }

    /// Upscales `src` (`input` sized) into `dst` (`output` sized). Creates
    /// nothing: the per-frame path only updates 32 bytes of parameters.
    pub(crate) fn run(
        &self,
        gpu: &Gpu,
        src: &ID3D11ShaderResourceView,
        input: (u32, u32),
        dst: &ID3D11UnorderedAccessView,
        output: (u32, u32),
    ) {
        if input.0 == 0 || input.1 == 0 || output.0 == 0 || output.1 == 0 {
            return;
        }
        let p = Params::new(input, output);
        let ctx = &gpu.context;
        // Cloning a COM pointer only bumps its reference count (no heap
        // allocation); the binding calls take arrays of Option<interface>.
        let srvs = [Some(src.clone())];
        let uavs = [Some(dst.clone())];
        // SAFETY: `p` is a live `#[repr(C)]` value the size of the buffer;
        // every bound object is alive on this device for the duration of the
        // calls. The views are unbound again afterwards, so the output can
        // be presented and the input rewritten by the next capture.
        unsafe {
            ctx.UpdateSubresource(&self.params, 0, None, (&raw const p).cast::<c_void>(), 0, 0);
            ctx.CSSetShader(&self.shader, None);
            ctx.CSSetConstantBuffers(0, Some(&[Some(self.params.clone())]));
            ctx.CSSetShaderResources(0, Some(&srvs));
            ctx.CSSetUnorderedAccessViews(0, 1, Some(uavs.as_ptr()), None);
            ctx.Dispatch(output.0.div_ceil(GROUP), output.1.div_ceil(GROUP), 1);
            ctx.CSSetShaderResources(0, Some(&[None]));
            ctx.CSSetUnorderedAccessViews(0, 1, Some([None].as_ptr()), None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Params, Upscaler};
    use crate::Gpu;
    use crate::testutil::{read_rgba, rgba_texture, src_texture};

    /// GPU time of the bicubic pass for the sizes frame generation runs
    /// at, after a warm-up. `cargo test -p xrender-gpu --release
    /// bench_bicubic -- --ignored --nocapture`
    #[test]
    #[ignore = "needs a GPU"]
    fn bench_bicubic() {
        use crate::timing::GpuTimer;
        let gpu = Gpu::new(false).unwrap();
        for (input, output) in [((1920, 1080), (1920, 1080)), ((960, 540), (1920, 1080))] {
            let px = vec![128u8; (input.0 * input.1 * 4) as usize];
            let (_src, view) = src_texture(&gpu, input.0, input.1, &px);
            let (_out, uav) = rgba_texture(&gpu, output.0, output.1);
            let up = Upscaler::new(&gpu).unwrap();
            let mut timer = GpuTimer::new(&gpu.device).unwrap();
            let mut times = Vec::new();
            let start = std::time::Instant::now();
            while times.len() < 200 {
                timer.begin(&gpu.context);
                up.run(&gpu, &view, input, &uav, output);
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
                "bicubic {input:?} -> {output:?}: median {:.2} ms",
                times[times.len() / 2]
            );
        }
    }

    #[test]
    fn params_layout() {
        assert_eq!(size_of::<Params>(), 32);
        let p = Params::new((1280, 720), (1920, 1080));
        assert_eq!(p.ratio, [1280.0 / 1920.0, 720.0 / 1080.0]);
    }

    /// The GPU pass against PyTorch: values from
    /// `F.interpolate(x, size=(5, 6), mode="bicubic", align_corners=False)`
    /// on a 4x3 image (x 255), so 1.5x across and 1.67x down. Runs on WARP,
    /// Windows' software GPU, so it needs no graphics card (CI).
    #[test]
    fn matches_pytorch_bicubic() {
        const INPUT: [[u8; 4]; 3] = [[0, 10, 200, 30], [255, 40, 90, 120], [60, 180, 0, 220]];
        #[rustfmt::skip]
        const TORCH: [[f32; 6]; 5] = [
            [-27.223, -27.752, 42.345, 198.335, 135.033, 4.936],
            [121.784, 47.998, 26.447, 149.398, 125.032, 48.512],
            [273.663, 142.813, 27.992, 76.487, 109.687, 122.604],
            [156.293, 150.384, 108.306, 27.07, 97.886, 201.628],
            [28.072, 136.305, 173.51, 2.323, 91.535, 250.281],
        ];
        // Grey BGRA input: the same value in B, G and R.
        let bytes: Vec<u8> = INPUT
            .iter()
            .flatten()
            .flat_map(|&v| [v, v, v, 255])
            .collect();
        let got = upscale(&bytes, (4, 3), (6, 5));
        for (i, px) in got.iter().enumerate() {
            let want = TORCH[i / 6][i % 6].clamp(0.0, 255.0);
            for &c in &px[..3] {
                assert!(
                    (f32::from(c) - want).abs() <= 1.0,
                    "pixel ({}, {}): got {px:?}, PyTorch {want}",
                    i % 6,
                    i / 6
                );
            }
            assert_eq!(px[3], 255);
        }
    }

    /// The captured frame is BGRA and the output RGBA: red must stay red.
    #[test]
    fn keeps_colours_in_order() {
        // One flat colour: B=10, G=20, R=200 in BGRA memory order.
        let bytes: Vec<u8> = [10u8, 20, 200, 255].repeat(4);
        for px in upscale(&bytes, (2, 2), (3, 3)) {
            assert_eq!(px, [200, 20, 10, 255], "RGBA memory order");
        }
    }

    /// Runs the shader on WARP: BGRA `bytes` of size `input` -> RGBA pixels
    /// of size `output`, row by row.
    fn upscale(bytes: &[u8], input: (u32, u32), output: (u32, u32)) -> Vec<[u8; 4]> {
        let gpu = Gpu::warp().unwrap();
        let (_src, srv) = src_texture(&gpu, input.0, input.1, bytes);
        let (dst, uav) = rgba_texture(&gpu, output.0, output.1);
        Upscaler::new(&gpu)
            .unwrap()
            .run(&gpu, &srv, input, &uav, output);
        read_rgba(&gpu, &dst, output.0, output.1)
    }
}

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
    use windows::Win32::Graphics::Direct3D11::{
        D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_UNORDERED_ACCESS, D3D11_CPU_ACCESS_READ,
        D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE, D3D11_SUBRESOURCE_DATA, D3D11_TEXTURE2D_DESC,
        D3D11_USAGE_DEFAULT, D3D11_USAGE_STAGING, ID3D11Texture2D,
    };
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
    };

    #[test]
    fn params_layout() {
        assert_eq!(size_of::<Params>(), 32);
        let p = Params::new((1280, 720), (1920, 1080));
        assert_eq!(p.ratio, [1280.0 / 1920.0, 720.0 / 1080.0]);
    }

    fn texture(
        gpu: &Gpu,
        w: u32,
        h: u32,
        format: DXGI_FORMAT,
        bind: u32,
        staging: bool,
        data: Option<&[u8]>,
    ) -> ID3D11Texture2D {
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
            Usage: if staging {
                D3D11_USAGE_STAGING
            } else {
                D3D11_USAGE_DEFAULT
            },
            BindFlags: bind,
            CPUAccessFlags: if staging {
                D3D11_CPU_ACCESS_READ.0 as u32
            } else {
                0
            },
            MiscFlags: 0,
        };
        let init = data.map(|d| D3D11_SUBRESOURCE_DATA {
            pSysMem: d.as_ptr().cast(),
            SysMemPitch: w * 4,
            SysMemSlicePitch: 0,
        });
        let mut t = None;
        // SAFETY: `desc` is fully set; `init` (if any) points at `w*h*4`
        // live bytes for the duration of the call.
        unsafe {
            gpu.device
                .CreateTexture2D(&desc, init.as_ref().map(|i| i as *const _), Some(&mut t))
                .unwrap()
        };
        t.unwrap()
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
        let (ow, oh) = (output.0 as usize, output.1 as usize);
        let src = texture(
            &gpu,
            input.0,
            input.1,
            DXGI_FORMAT_B8G8R8A8_UNORM,
            D3D11_BIND_SHADER_RESOURCE.0 as u32,
            false,
            Some(bytes),
        );
        let dst = texture(
            &gpu,
            output.0,
            output.1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D11_BIND_UNORDERED_ACCESS.0 as u32,
            false,
            None,
        );
        let read = texture(
            &gpu,
            output.0,
            output.1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
            true,
            None,
        );
        let (mut srv, mut uav) = (None, None);
        // SAFETY: views of live textures with matching bind flags.
        unsafe {
            gpu.device
                .CreateShaderResourceView(&src, None, Some(&mut srv))
                .unwrap();
            gpu.device
                .CreateUnorderedAccessView(&dst, None, Some(&mut uav))
                .unwrap();
        }
        let up = Upscaler::new(&gpu).unwrap();
        up.run(&gpu, &srv.unwrap(), input, &uav.unwrap(), output);

        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        // SAFETY: same-size, same-format textures; the staging texture is
        // CPU-readable and mapped only while we read `ow*4` bytes from each
        // of its `oh` rows (RowPitch apart), then unmapped.
        unsafe {
            gpu.context.CopyResource(&read, &dst);
            gpu.context
                .Map(&read, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
                .unwrap();
            let rows = (0..oh).flat_map(|y| {
                let row = mapped.pData.cast::<u8>().add(y * mapped.RowPitch as usize);
                (0..ow).map(move |x| {
                    let p = row.add(x * 4);
                    [*p, *p.add(1), *p.add(2), *p.add(3)]
                })
            });
            let v = rows.collect();
            gpu.context.Unmap(&read, 0);
            v
        }
    }
}

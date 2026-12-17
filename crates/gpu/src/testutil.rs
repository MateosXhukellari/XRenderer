//! Helpers for GPU unit tests (run on WARP): small textures in and out.

use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_UNORDERED_ACCESS, D3D11_CPU_ACCESS_READ, D3D11_MAP_READ,
    D3D11_MAPPED_SUBRESOURCE, D3D11_SUBRESOURCE_DATA, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
    D3D11_USAGE_STAGING, ID3D11ShaderResourceView, ID3D11Texture2D, ID3D11UnorderedAccessView,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_FLOAT,
    DXGI_FORMAT_R32G32_FLOAT, DXGI_SAMPLE_DESC,
};

use crate::Gpu;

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
    // SAFETY: `desc` is fully set; `init` (if any) points at `w*h*4` live
    // bytes for the duration of the call.
    unsafe {
        gpu.device
            .CreateTexture2D(&desc, init.as_ref().map(|i| i as *const _), Some(&mut t))
            .unwrap()
    };
    t.unwrap()
}

/// A BGRA input texture (like a captured frame) holding `bgra`, and its view.
pub(crate) fn src_texture(
    gpu: &Gpu,
    w: u32,
    h: u32,
    bgra: &[u8],
) -> (ID3D11Texture2D, ID3D11ShaderResourceView) {
    assert_eq!(bgra.len(), (w * h * 4) as usize);
    let t = texture(
        gpu,
        w,
        h,
        DXGI_FORMAT_B8G8R8A8_UNORM,
        D3D11_BIND_SHADER_RESOURCE.0 as u32,
        false,
        Some(bgra),
    );
    let mut v = None;
    // SAFETY: a view of a live texture with the SRV bind flag.
    unsafe {
        gpu.device
            .CreateShaderResourceView(&t, None, Some(&mut v))
            .unwrap()
    };
    (t, v.unwrap())
}

/// An RGBA output texture (like the back buffer) and its writable view.
pub(crate) fn rgba_texture(
    gpu: &Gpu,
    w: u32,
    h: u32,
) -> (ID3D11Texture2D, ID3D11UnorderedAccessView) {
    let t = texture(
        gpu,
        w,
        h,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D11_BIND_UNORDERED_ACCESS.0 as u32,
        false,
        None,
    );
    let mut v = None;
    // SAFETY: a view of a live texture with the UAV bind flag.
    unsafe {
        gpu.device
            .CreateUnorderedAccessView(&t, None, Some(&mut v))
            .unwrap()
    };
    (t, v.unwrap())
}

/// Reads back an RGBA texture's pixels, row by row.
pub(crate) fn read_rgba(gpu: &Gpu, tex: &ID3D11Texture2D, w: u32, h: u32) -> Vec<[u8; 4]> {
    let read = texture(gpu, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, 0, true, None);
    let (ow, oh) = (w as usize, h as usize);
    let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
    // SAFETY: same-size, same-format textures; the staging texture is
    // CPU-readable and mapped only while we read `ow*4` bytes from each of
    // its `oh` rows (RowPitch apart), then unmapped.
    unsafe {
        gpu.context.CopyResource(&read, tex);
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

/// An RGBA input texture (like an upscaled frame) holding `rgba`, and its
/// view.
pub(crate) fn rgba_src(
    gpu: &Gpu,
    w: u32,
    h: u32,
    rgba: &[u8],
) -> (ID3D11Texture2D, ID3D11ShaderResourceView) {
    assert_eq!(rgba.len(), (w * h * 4) as usize);
    let t = texture(
        gpu,
        w,
        h,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D11_BIND_SHADER_RESOURCE.0 as u32,
        false,
        Some(rgba),
    );
    let mut v = None;
    // SAFETY: a view of a live texture with the SRV bind flag.
    unsafe {
        gpu.device
            .CreateShaderResourceView(&t, None, Some(&mut v))
            .unwrap()
    };
    (t, v.unwrap())
}

/// Reads back a float texture with `channels` (1 or 2) 32-bit channels,
/// row by row.
pub(crate) fn read_floats(
    gpu: &Gpu,
    tex: &ID3D11Texture2D,
    w: u32,
    h: u32,
    channels: usize,
) -> Vec<f32> {
    let format = match channels {
        1 => DXGI_FORMAT_R32_FLOAT,
        2 => DXGI_FORMAT_R32G32_FLOAT,
        _ => panic!("1 or 2 channels"),
    };
    let read = texture(gpu, w, h, format, 0, true, None);
    let row_len = w as usize * channels;
    let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
    // SAFETY: same-size, same-format textures; the staging texture is
    // CPU-readable and mapped only while we read `row_len` floats from each
    // of its `h` rows (RowPitch apart), then unmapped.
    unsafe {
        gpu.context.CopyResource(&read, tex);
        gpu.context
            .Map(&read, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
            .unwrap();
        let mut v = Vec::with_capacity(row_len * h as usize);
        for y in 0..h as usize {
            let row = mapped.pData.cast::<u8>().add(y * mapped.RowPitch as usize);
            v.extend_from_slice(std::slice::from_raw_parts(row.cast::<f32>(), row_len));
        }
        gpu.context.Unmap(&read, 0);
        v
    }
}

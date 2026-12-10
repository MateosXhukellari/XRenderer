//! Side-by-side view (#83): the left half of the output is bicubic, the
//! right half the model, from the same captured frame, with a thin line
//! between them. The player judges sharpness in one look instead of across
//! two runs.
//!
//! The model writes the whole back buffer as usual. Bicubic writes a second
//! texture of the same size (made once), and its left half is copied over
//! the model's. No shader changes; the extra cost is one bicubic pass and a
//! copy (about 2 ms at 1080p on a GTX 1660 Ti).

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_UNORDERED_ACCESS, D3D11_BOX, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
    ID3D11Texture2D, ID3D11UnorderedAccessView,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

use crate::{Gpu, Result};

/// The divider's colour (RGBA, 0-1): white, visible on most scenes.
pub(crate) const DIVIDER_COLOR: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
/// Divider width in pixels.
pub(crate) const DIVIDER_PX: u32 = 2;

/// Where the halves meet: columns `0..split_x(w)` are bicubic.
pub(crate) fn split_x(width: u32) -> u32 {
    width / 2
}

/// The divider: `DIVIDER_PX` columns centred on the split, full height.
pub(crate) fn divider_rect(width: u32, height: u32) -> RECT {
    let x = split_x(width) as i32;
    let half = (DIVIDER_PX / 2) as i32;
    RECT {
        left: (x - half).max(0),
        top: 0,
        right: (x - half + DIVIDER_PX as i32).min(width as i32),
        bottom: height as i32,
    }
}

/// The bicubic image for the left half: an RGBA texture the output's size.
pub(crate) struct SplitView {
    texture: ID3D11Texture2D,
    uav: ID3D11UnorderedAccessView,
    size: (u32, u32),
}

impl SplitView {
    pub(crate) fn new(gpu: &Gpu, size: (u32, u32)) -> Result<Self> {
        let desc = D3D11_TEXTURE2D_DESC {
            Width: size.0,
            Height: size.1,
            MipLevels: 1,
            ArraySize: 1,
            // Same format as the back buffer, so the copy is a plain copy.
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_UNORDERED_ACCESS.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let (mut texture, mut uav) = (None, None);
        // SAFETY: `desc` is fully set, no initial data; the out-pointers are
        // live locals of the right types, and the view is of the texture
        // just created with the UAV bind flag.
        unsafe {
            gpu.device
                .CreateTexture2D(&desc, None, Some(&mut texture))?;
            let t = texture
                .as_ref()
                .expect("CreateTexture2D succeeded without a texture");
            gpu.device
                .CreateUnorderedAccessView(t, None, Some(&mut uav))?;
        }
        Ok(Self {
            texture: texture.expect("checked above"),
            uav: uav.expect("CreateUnorderedAccessView succeeded without a view"),
            size,
        })
    }

    pub(crate) fn size(&self) -> (u32, u32) {
        self.size
    }

    /// Where the bicubic pass writes.
    pub(crate) fn uav(&self) -> &ID3D11UnorderedAccessView {
        &self.uav
    }

    /// Copies our left half (columns `0..split_x`) into `dst`, which must
    /// be an RGBA texture of our size (the back buffer).
    pub(crate) fn paste_left(&self, gpu: &Gpu, dst: &ID3D11Texture2D) {
        let region = D3D11_BOX {
            left: 0,
            top: 0,
            front: 0,
            right: split_x(self.size.0),
            bottom: self.size.1,
            back: 1,
        };
        if region.right == 0 || region.bottom == 0 {
            return;
        }
        // SAFETY: both textures are live, single-mip, same format and size
        // on this device, and the box lies inside the source.
        unsafe {
            gpu.context
                .CopySubresourceRegion(dst, 0, 0, 0, 0, &self.texture, 0, Some(&region));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{SplitView, divider_rect, split_x};
    use crate::Gpu;
    use crate::testutil::{read_rgba, rgba_texture, src_texture};
    use crate::upscale::Upscaler;

    #[test]
    fn split_and_divider() {
        assert_eq!(split_x(1920), 960);
        assert_eq!(split_x(7), 3);
        let r = divider_rect(1920, 1080);
        assert_eq!((r.left, r.top, r.right, r.bottom), (959, 0, 961, 1080));
        let r = divider_rect(1, 4);
        assert_eq!((r.left, r.right), (0, 1));
    }

    /// Left half from the split view's texture, right half untouched (WARP).
    #[test]
    fn pastes_only_the_left_half() {
        let gpu = Gpu::warp().unwrap();
        let up = Upscaler::new(&gpu).unwrap();
        let (w, h) = (7, 3);
        // Red into the split view, blue into the "back buffer" (BGRA input).
        let (_r, red) = src_texture(&gpu, 1, 1, &[0, 0, 255, 255]);
        let (_b, blue) = src_texture(&gpu, 1, 1, &[255, 0, 0, 255]);
        let view = SplitView::new(&gpu, (w, h)).unwrap();
        up.run(&gpu, &red, (1, 1), view.uav(), (w, h));
        let (back, back_uav) = rgba_texture(&gpu, w, h);
        up.run(&gpu, &blue, (1, 1), &back_uav, (w, h));

        view.paste_left(&gpu, &back);
        let px = read_rgba(&gpu, &back, w, h);
        for (i, p) in px.iter().enumerate() {
            let want = if (i as u32 % w) < split_x(w) {
                [255, 0, 0, 255]
            } else {
                [0, 0, 255, 255]
            };
            assert_eq!(*p, want, "pixel ({}, {})", i as u32 % w, i as u32 / w);
        }
    }
}

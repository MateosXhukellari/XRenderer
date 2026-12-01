//! The swap chain: the set of images our window shows in turn. We copy the
//! captured frame into the back buffer (the image being prepared) and
//! present it; with vsync, Present waits for the next monitor refresh.

use windows::Win32::Graphics::Direct3D11::{D3D11_BOX, ID3D11Texture2D};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_ALPHA_MODE_UNSPECIFIED, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{
    DXGI_PRESENT, DXGI_SCALING_STRETCH, DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_CHAIN_FLAG,
    DXGI_SWAP_EFFECT_FLIP_DISCARD, DXGI_USAGE_RENDER_TARGET_OUTPUT, IDXGIDevice, IDXGIFactory2,
    IDXGISwapChain1,
};
use windows::core::Interface;

use crate::{CapturedFrame, Gpu, OutputWindow, Result};

pub struct Presenter {
    swap_chain: IDXGISwapChain1,
    width: u32,
    height: u32,
}

impl Presenter {
    pub fn new(gpu: &Gpu, window: &OutputWindow, width: u32, height: u32) -> Result<Self> {
        let dxgi: IDXGIDevice = gpu.device.cast()?;
        // SAFETY: plain COM getters on live interfaces.
        let factory: IDXGIFactory2 = unsafe { dxgi.GetAdapter()?.GetParent()? };
        let desc = DXGI_SWAP_CHAIN_DESC1 {
            Width: width,
            Height: height,
            // Same format as the captured frames, so a plain copy works.
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            BufferCount: 2,
            // If the window size differs from the buffers, DXGI stretches.
            Scaling: DXGI_SCALING_STRETCH,
            // Flip model: the modern, lowest-latency way to present.
            SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            AlphaMode: DXGI_ALPHA_MODE_UNSPECIFIED,
            Flags: 0,
            Stereo: false.into(),
        };
        // SAFETY: `window.hwnd` is our live window, `desc` is fully set.
        let swap_chain =
            unsafe { factory.CreateSwapChainForHwnd(&gpu.device, window.hwnd, &desc, None, None)? };
        Ok(Self {
            swap_chain,
            width,
            height,
        })
    }

    /// Copies `frame` into the back buffer and presents it with vsync. If the
    /// frame's size changed, the buffers are resized first (not per frame).
    pub fn present(&mut self, gpu: &Gpu, frame: &CapturedFrame) -> Result<()> {
        if (frame.width, frame.height) != (self.width, self.height)
            && frame.width > 0
            && frame.height > 0
        {
            // SAFETY: no back-buffer references are alive here (we only hold
            // one inside this function, below), as ResizeBuffers requires.
            unsafe {
                self.swap_chain.ResizeBuffers(
                    0,
                    frame.width,
                    frame.height,
                    DXGI_FORMAT_UNKNOWN,
                    DXGI_SWAP_CHAIN_FLAG(0),
                )?;
            }
            self.width = frame.width;
            self.height = frame.height;
        }
        // The frame is exactly width x height now (capture crops it), and the
        // buffers were resized above, so this copies the whole frame. The
        // min() only guards a zero-size frame that skipped the resize.
        let src_box = D3D11_BOX {
            left: 0,
            top: 0,
            front: 0,
            right: frame.width.min(self.width),
            bottom: frame.height.min(self.height),
            back: 1,
        };
        // SAFETY: both textures are B8G8R8A8 on the same device and the box
        // lies inside both; the back buffer is released at the end of scope.
        unsafe {
            let back: ID3D11Texture2D = self.swap_chain.GetBuffer(0)?;
            gpu.context
                .CopySubresourceRegion(&back, 0, 0, 0, 0, &frame.texture, 0, Some(&src_box));
            self.swap_chain.Present(1, DXGI_PRESENT(0)).ok()?;
        }
        Ok(())
    }
}

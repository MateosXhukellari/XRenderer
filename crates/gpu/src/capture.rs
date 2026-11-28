//! Windows Graphics Capture (WGC): the OS hands us each new frame of another
//! program's window as a D3D11 texture, without a CPU copy and without
//! touching the game process.

use windows::Graphics::Capture::{
    Direct3D11CaptureFramePool, GraphicsCaptureItem, GraphicsCaptureSession,
};
use windows::Graphics::DirectX::Direct3D11::IDirect3DDevice;
use windows::Graphics::DirectX::DirectXPixelFormat;
use windows::Graphics::SizeInt32;
use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D11::ID3D11Texture2D;
use windows::Win32::Graphics::Dxgi::IDXGIDevice;
use windows::Win32::System::WinRT::Direct3D11::{
    CreateDirect3D11DeviceFromDXGIDevice, IDirect3DDxgiInterfaceAccess,
};
use windows::Win32::System::WinRT::Graphics::Capture::IGraphicsCaptureItemInterop;
use windows::Win32::System::WinRT::{RO_INIT_MULTITHREADED, RoInitialize};
use windows::Win32::UI::WindowsAndMessaging::{FindWindowW, IsIconic, IsWindow};
use windows::core::{HSTRING, Interface, PCWSTR};

use crate::{Gpu, Result};

/// Two buffers: one the OS writes into while we read the other.
const POOL_BUFFERS: i32 = 2;
const FORMAT: DirectXPixelFormat = DirectXPixelFormat::B8G8R8A8UIntNormalized;

/// A top-level window of another program, found by its exact title.
#[derive(Clone, Copy)]
pub struct TargetWindow(HWND);

impl TargetWindow {
    pub fn find(title: &str) -> Option<Self> {
        let title = HSTRING::from(title);
        // SAFETY: `title` is a valid NUL-terminated wide string for the call.
        let hwnd = unsafe { FindWindowW(PCWSTR::null(), &title) }.ok()?;
        Some(Self(hwnd))
    }

    /// False once the window has been closed.
    pub fn is_alive(&self) -> bool {
        // SAFETY: IsWindow accepts any handle value, including stale ones.
        unsafe { IsWindow(Some(self.0)) }.as_bool()
    }

    pub fn is_minimized(&self) -> bool {
        // SAFETY: IsIconic accepts any handle value.
        unsafe { IsIconic(self.0) }.as_bool()
    }
}

/// One captured frame: a GPU texture owned by the capture pool. Use it before
/// the next call to [`WindowCapture::latest_frame`]; the pool reuses it.
pub struct CapturedFrame {
    pub(crate) texture: ID3D11Texture2D,
    pub width: u32,
    pub height: u32,
}

pub struct WindowCapture {
    pool: Direct3D11CaptureFramePool,
    session: GraphicsCaptureSession,
    device: IDirect3DDevice,
    size: SizeInt32,
}

impl WindowCapture {
    pub fn new(gpu: &Gpu, target: TargetWindow) -> Result<Self> {
        // WinRT (the API family WGC belongs to) needs a COM apartment on
        // this thread. "Already initialized" is fine, so ignore the result.
        // SAFETY: plain initialization call with a valid flag.
        let _ = unsafe { RoInitialize(RO_INIT_MULTITHREADED) };

        // WGC speaks WinRT's IDirect3DDevice, so wrap our D3D11 device.
        let dxgi: IDXGIDevice = gpu.device.cast()?;
        // SAFETY: `dxgi` is a valid DXGI device for our live D3D11 device.
        let device: IDirect3DDevice =
            unsafe { CreateDirect3D11DeviceFromDXGIDevice(&dxgi)? }.cast()?;

        let interop = windows::core::factory::<GraphicsCaptureItem, IGraphicsCaptureItemInterop>()?;
        // SAFETY: `target.0` came from FindWindowW. A stale handle makes the
        // call fail with an error; it doesn't cause undefined behaviour.
        let item: GraphicsCaptureItem = unsafe { interop.CreateForWindow(target.0)? };
        let size = item.Size()?;

        // Free-threaded: frames can be pulled from any thread without a
        // dispatcher queue (we poll from the render loop).
        let pool =
            Direct3D11CaptureFramePool::CreateFreeThreaded(&device, FORMAT, POOL_BUFFERS, size)?;
        let session = pool.CreateCaptureSession(&item)?;
        // Not supported on every Windows 10 build; failing is harmless.
        let _ = session.SetIsCursorCaptureEnabled(false);
        let _ = session.SetIsBorderRequired(false);
        session.StartCapture()?;
        Ok(Self {
            pool,
            session,
            device,
            size,
        })
    }

    /// The newest frame since the last call, or None if nothing changed.
    /// Older queued frames are skipped, so we always show the latest one.
    pub fn latest_frame(&mut self) -> Result<Option<CapturedFrame>> {
        let mut latest = None;
        // TryGetNextFrame fails (rather than returning null) when the queue
        // is empty, so treat any error as "no more frames".
        while let Ok(frame) = self.pool.TryGetNextFrame() {
            latest = Some(frame);
        }
        let Some(frame) = latest else { return Ok(None) };

        let content = frame.ContentSize()?;
        if content.Width != self.size.Width || content.Height != self.size.Height {
            // The window changed size (e.g. the game switched resolution).
            // Recreate the pool's buffers at the new size; the frame we hold
            // is still valid for this call.
            self.size = content;
            self.pool
                .Recreate(&self.device, FORMAT, POOL_BUFFERS, content)?;
        }

        let access: IDirect3DDxgiInterfaceAccess = frame.Surface()?.cast()?;
        // SAFETY: WGC surfaces are backed by D3D11 textures on our device.
        let texture: ID3D11Texture2D = unsafe { access.GetInterface()? };
        Ok(Some(CapturedFrame {
            texture,
            width: content.Width.max(0) as u32,
            height: content.Height.max(0) as u32,
        }))
    }
}

impl Drop for WindowCapture {
    fn drop(&mut self) {
        let _ = self.session.Close();
        let _ = self.pool.Close();
    }
}

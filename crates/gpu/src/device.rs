//! The D3D11 device: the handle through which we create GPU resources
//! (device) and record GPU work (immediate context).

use windows::Win32::Foundation::HMODULE;
use windows::Win32::Graphics::Direct3D::{
    D3D_DRIVER_TYPE, D3D_DRIVER_TYPE_HARDWARE, D3D_FEATURE_LEVEL, D3D_FEATURE_LEVEL_11_0,
    D3D_FEATURE_LEVEL_11_1,
};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_CREATE_DEVICE_DEBUG, D3D11_CREATE_DEVICE_FLAG,
    D3D11_RLDO_DETAIL, D3D11_RLDO_IGNORE_INTERNAL, D3D11_SDK_VERSION, D3D11CreateDevice,
    ID3D11Debug, ID3D11Device, ID3D11DeviceContext,
};
use windows::core::Interface;

use crate::Result;

pub struct Gpu {
    pub(crate) device: ID3D11Device,
    pub(crate) context: ID3D11DeviceContext,
    debug_layer: bool,
}

impl Gpu {
    /// Creates a hardware D3D11 device on the default adapter.
    ///
    /// With `debug`, it asks for the D3D debug layer, which checks every call
    /// and reports leaked objects at shutdown. The layer is an optional
    /// Windows feature ("Graphics Tools"); if it is missing, we fall back to a
    /// normal device and [`Gpu::debug_layer`] returns false.
    pub fn new(debug: bool) -> Result<Self> {
        if debug {
            match Self::create(D3D11_CREATE_DEVICE_DEBUG) {
                Ok(gpu) => return Ok(gpu),
                Err(e) => eprintln!("D3D debug layer unavailable ({e}); continuing without it"),
            }
        }
        Self::create(D3D11_CREATE_DEVICE_FLAG(0))
    }

    /// A device on WARP, Windows' software rasterizer: slow, but works on
    /// machines without a GPU (CI), so GPU code can be unit-tested.
    #[cfg(test)]
    pub(crate) fn warp() -> Result<Self> {
        Self::create_on(
            windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_WARP,
            D3D11_CREATE_DEVICE_FLAG(0),
        )
    }

    fn create(extra: D3D11_CREATE_DEVICE_FLAG) -> Result<Self> {
        Self::create_on(D3D_DRIVER_TYPE_HARDWARE, extra)
    }

    fn create_on(driver: D3D_DRIVER_TYPE, extra: D3D11_CREATE_DEVICE_FLAG) -> Result<Self> {
        // BGRA support is required for interop with Windows Graphics Capture,
        // whose frames are B8G8R8A8.
        let flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT | extra;
        let levels: [D3D_FEATURE_LEVEL; 2] = [D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0];
        let mut device = None;
        let mut context = None;
        // SAFETY: every out-pointer points to a live local `Option` of the
        // matching interface type, and `levels` outlives the call.
        unsafe {
            D3D11CreateDevice(
                None,
                driver,
                HMODULE::default(),
                flags,
                Some(&levels),
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut context),
            )?;
        }
        Ok(Self {
            device: device.expect("D3D11CreateDevice succeeded without a device"),
            context: context.expect("D3D11CreateDevice succeeded without a context"),
            debug_layer: extra.contains(D3D11_CREATE_DEVICE_DEBUG),
        })
    }

    pub fn debug_layer(&self) -> bool {
        self.debug_layer
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        if !self.debug_layer {
            return;
        }
        // Lists every D3D object still alive. It goes to the debugger output
        // (Visual Studio, or Sysinternals DebugView), not the console. At this
        // point only the device itself should be listed.
        if let Ok(debug) = self.device.cast::<ID3D11Debug>() {
            // SAFETY: `debug` is a valid interface on our live device.
            let _ = unsafe {
                debug.ReportLiveDeviceObjects(D3D11_RLDO_DETAIL | D3D11_RLDO_IGNORE_INTERNAL)
            };
        }
    }
}

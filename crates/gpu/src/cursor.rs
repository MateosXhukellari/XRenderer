//! The mouse cursor in overlay mode (#85).
//!
//! The overlay shows the game larger than its window really is (1280x720
//! drawn as 1920x1080) and lets clicks through to the game. Windows draws
//! its cursor at the real position, so the cursor does not sit on the item
//! it clicks. The fix:
//!
//! - [`CursorLock`] keeps the real cursor inside the game's client area
//!   while the game has the keyboard (so it can't wander onto the desktop
//!   under the overlay), and hides the Windows cursor meanwhile.
//! - [`SystemCursor::read`] gives the real position and shape each frame;
//!   the presenter draws that shape at the scaled position
//!   (`shaders/cursor.hlsl`), which is exactly where the click lands.
//! - [`stop_requested`]: Ctrl+C in the console asks the loop to stop instead
//!   of killing the process, so the cursor is always shown again on exit.
//!
//! The cursor image is converted from the Windows cursor (a GDI bitmap) only
//! when the cursor's shape changes, into buffers allocated once.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

use windows::Win32::Foundation::{HWND, POINT, RECT};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_SHADER_RESOURCE, D3D11_BOX, D3D11_BUFFER_DESC,
    D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, ID3D11Buffer, ID3D11ComputeShader,
    ID3D11ShaderResourceView, ID3D11Texture2D, ID3D11UnorderedAccessView,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Gdi::{
    BI_RGB, BITMAP, BITMAPINFO, BITMAPINFOHEADER, CreateCompatibleDC, DIB_RGB_COLORS, DeleteDC,
    DeleteObject, GetDIBits, GetObjectW, HBITMAP, HDC, HGDIOBJ,
};
use windows::Win32::System::Console::{
    CTRL_BREAK_EVENT, CTRL_C_EVENT, CTRL_CLOSE_EVENT, SetConsoleCtrlHandler,
};
use windows::Win32::UI::Magnification::{MagInitialize, MagShowSystemCursor, MagUninitialize};
use windows::Win32::UI::WindowsAndMessaging::{
    CURSOR_SHOWING, CURSORINFO, ClipCursor, GetCursorInfo, GetIconInfo, HICON, ICONINFO,
};
use windows::core::BOOL;

use crate::{Gpu, Result};

/// FXC output from build.rs.
const CURSOR_CSO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/cursor.cso"));
/// Threads per group along x and y; must match `numthreads` in the shader.
const GROUP: u32 = 8;
/// Largest cursor image drawn, in pixels (Windows' biggest is 256x256).
const MAX: u32 = 256;
/// Alpha written for "invert the screen" pixels (see cursor.hlsl).
const INVERT_ALPHA: u8 = 1;

/// The real cursor right now, in screen pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SystemCursor {
    pub x: i32,
    pub y: i32,
    /// Which cursor shape (its handle's value); changes when the shape does.
    pub shape: usize,
    /// False while the program under it hides the cursor (mouse-look).
    pub showing: bool,
}

impl SystemCursor {
    /// None if Windows can't say (e.g. on the secure desktop).
    pub fn read() -> Option<Self> {
        let mut ci = CURSORINFO {
            cbSize: size_of::<CURSORINFO>() as u32,
            ..Default::default()
        };
        // SAFETY: `ci` is writable and its cbSize is set as required.
        unsafe { GetCursorInfo(&mut ci) }.ok()?;
        Some(Self {
            x: ci.ptScreenPos.x,
            y: ci.ptScreenPos.y,
            shape: ci.hCursor.0 as usize,
            showing: ci.flags.0 & CURSOR_SHOWING.0 != 0 && !ci.hCursor.is_invalid(),
        })
    }
}

/// A rectangle on screen in pixels: left, top, width, height.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScreenRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

/// Keeps the real cursor inside an area and the Windows cursor hidden, for
/// as long as [`CursorLock::hold`] is called with an area. Dropping it (also
/// on errors and panics) frees the cursor and shows it again.
pub struct CursorLock {
    magnification: bool,
    held: Option<ScreenRect>,
}

impl CursorLock {
    pub fn new() -> Self {
        // SAFETY: plain call; on failure the cursor just can't be hidden.
        let magnification = unsafe { MagInitialize() }.as_bool();
        Self {
            magnification,
            held: None,
        }
    }

    /// Whether the Windows cursor can be hidden (the Magnification API
    /// started). Without it, the drawn cursor and Windows' both show.
    pub fn can_hide(&self) -> bool {
        self.magnification
    }

    /// Some(area): clip the cursor to `area` and hide it. None: let it go
    /// and show it. Cheap to call every frame: Windows forgets the clip when
    /// another window takes focus, so it is set again each time.
    pub fn hold(&mut self, area: Option<ScreenRect>) {
        match area {
            Some(a) => {
                let r = RECT {
                    left: a.x,
                    top: a.y,
                    right: a.x + a.width as i32,
                    bottom: a.y + a.height as i32,
                };
                // SAFETY: `r` is a live RECT for the call.
                let _ = unsafe { ClipCursor(Some(&r)) };
                if self.held.is_none() && self.magnification {
                    // SAFETY: plain call; Magnification is initialized.
                    let _ = unsafe { MagShowSystemCursor(false) };
                }
            }
            None if self.held.is_some() => self.release(),
            None => {}
        }
        self.held = area;
    }

    fn release(&mut self) {
        // SAFETY: None removes the clip; plain calls otherwise.
        unsafe {
            let _ = ClipCursor(None);
            if self.magnification {
                let _ = MagShowSystemCursor(true);
            }
        }
    }
}

impl Default for CursorLock {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for CursorLock {
    fn drop(&mut self) {
        self.release();
        if self.magnification {
            // SAFETY: matches the successful MagInitialize in `new`.
            let _ = unsafe { MagUninitialize() };
        }
    }
}

static STOP: AtomicBool = AtomicBool::new(false);

unsafe extern "system" fn on_console_event(event: u32) -> BOOL {
    STOP.store(true, Ordering::SeqCst);
    if event == CTRL_CLOSE_EVENT {
        // The process ends when this returns: give the loop a moment to
        // show the cursor again.
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
    BOOL::from(event == CTRL_C_EVENT || event == CTRL_BREAK_EVENT || event == CTRL_CLOSE_EVENT)
}

/// From now on, Ctrl+C (or closing the console) sets [`stop_requested`]
/// instead of killing the process, so the loop can end cleanly.
pub fn catch_ctrl_c() -> Result<()> {
    // SAFETY: registers a function that lives for the whole program and
    // only touches an atomic flag.
    unsafe { SetConsoleCtrlHandler(Some(on_console_event), true) }
}

/// Same as Ctrl+C, from inside the program.
pub(crate) fn request_stop() {
    STOP.store(true, Ordering::SeqCst);
}

/// True once Ctrl+C was pressed (after [`catch_ctrl_c`]) or another
/// process asked for it ([`crate::listen_for_stop`]).
pub fn stop_requested() -> bool {
    STOP.load(Ordering::SeqCst)
}

/// Where to draw the cursor image in the output, in output pixels, for the
/// real cursor at `cursor` (screen) over the game's client area `game`
/// (screen) shown at `output` size. The image's hotspot (the pixel that
/// clicks) goes on the scaled position. None if the cursor is outside the
/// game's client area.
pub fn scaled_position(
    cursor: (i32, i32),
    game: ScreenRect,
    output: (u32, u32),
) -> Option<(i32, i32)> {
    let (dx, dy) = (cursor.0 - game.x, cursor.1 - game.y);
    if dx < 0 || dy < 0 || dx >= game.width as i32 || dy >= game.height as i32 {
        return None;
    }
    // The pixel centre, scaled, then back to the pixel it falls in.
    let s = |d: i32, from: u32, to: u32| ((d as f32 + 0.5) * to as f32 / from as f32) as i32;
    Some((s(dx, game.width, output.0), s(dy, game.height, output.1)))
}

/// The shader's constant buffer (`cbuffer Params`), 16-byte rows.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Params {
    in_size: [u32; 2],
    out_size: [u32; 2],
    ratio: [f32; 2],
    origin: [i32; 2],
    cursor_size: [u32; 2],
    _pad: [u32; 2],
}

/// The GPU pass that draws the cursor image, and the image itself.
pub(crate) struct CursorDraw {
    shader: ID3D11ComputeShader,
    params: ID3D11Buffer,
    texture: ID3D11Texture2D,
    view: ID3D11ShaderResourceView,
    /// CPU buffers for converting a cursor shape, allocated once.
    rgba: Box<[u8]>,
    scratch: Box<[u8]>,
    /// The shape in `texture`: (handle value, size, hotspot); size 0 = none.
    loaded: (usize, (u32, u32), (i32, i32)),
    /// Hotspot position in output pixels; None draws nothing.
    at: Option<(i32, i32)>,
}

impl CursorDraw {
    pub(crate) fn new(gpu: &Gpu) -> Result<Self> {
        let (mut shader, mut params, mut texture, mut view) = (None, None, None, None);
        let cb = D3D11_BUFFER_DESC {
            ByteWidth: size_of::<Params>() as u32,
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
            ..Default::default()
        };
        let tex = D3D11_TEXTURE2D_DESC {
            Width: MAX,
            Height: MAX,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        // SAFETY: complete cs_5_0 bytecode from FXC; fully set descriptions
        // (the buffer size is a multiple of 16); live out-pointers.
        unsafe {
            gpu.device
                .CreateComputeShader(CURSOR_CSO, None, Some(&mut shader))?;
            gpu.device.CreateBuffer(&cb, None, Some(&mut params))?;
            gpu.device.CreateTexture2D(&tex, None, Some(&mut texture))?;
        }
        let texture = texture.expect("CreateTexture2D succeeded without a texture");
        // SAFETY: a view of a live texture made with the SRV bind flag.
        unsafe {
            gpu.device
                .CreateShaderResourceView(&texture, None, Some(&mut view))?
        };
        let n = (MAX * MAX * 4) as usize;
        Ok(Self {
            shader: shader.expect("CreateComputeShader succeeded without a shader"),
            params: params.expect("CreateBuffer succeeded without a buffer"),
            texture,
            view: view.expect("CreateShaderResourceView succeeded without a view"),
            rgba: vec![0; n].into_boxed_slice(),
            // A monochrome cursor's mask is twice as tall as the cursor.
            scratch: vec![0; 2 * n].into_boxed_slice(),
            loaded: (0, (0, 0), (0, 0)),
            at: None,
        })
    }

    /// Draw `cursor`'s shape with its hotspot at output pixel `at` from now
    /// on (None: draw nothing). Converts the shape only when it changed.
    pub(crate) fn set(&mut self, gpu: &Gpu, cursor: Option<(SystemCursor, (i32, i32))>) {
        self.at = None;
        let Some((c, at)) = cursor else { return };
        if !c.showing {
            return;
        }
        if self.loaded.0 != c.shape {
            self.loaded = (c.shape, (0, 0), (0, 0));
            if let Some((size, hotspot)) = load_shape(c.shape, &mut self.rgba, &mut self.scratch) {
                let b = D3D11_BOX {
                    left: 0,
                    top: 0,
                    front: 0,
                    right: size.0,
                    bottom: size.1,
                    back: 1,
                };
                // SAFETY: `rgba` holds MAX*MAX*4 bytes with rows MAX*4
                // apart, covering the box; the texture is ours and live.
                unsafe {
                    gpu.context.UpdateSubresource(
                        &self.texture,
                        0,
                        Some(&b),
                        self.rgba.as_ptr().cast::<c_void>(),
                        MAX * 4,
                        0,
                    )
                };
                self.loaded = (c.shape, size, hotspot);
            }
        }
        self.at = Some(at);
    }

    /// Draws the cursor into `dst` (the upscaled `frame`, `output` sized).
    pub(crate) fn draw(
        &self,
        gpu: &Gpu,
        frame: &ID3D11ShaderResourceView,
        input: (u32, u32),
        dst: &ID3D11UnorderedAccessView,
        output: (u32, u32),
    ) {
        let (_, size, hotspot) = self.loaded;
        let Some(at) = self.at else { return };
        if size.0 == 0 || input.0 == 0 || input.1 == 0 || output.0 == 0 || output.1 == 0 {
            return;
        }
        let p = Params {
            in_size: [input.0, input.1],
            out_size: [output.0, output.1],
            ratio: [
                input.0 as f32 / output.0 as f32,
                input.1 as f32 / output.1 as f32,
            ],
            origin: [at.0 - hotspot.0, at.1 - hotspot.1],
            cursor_size: [size.0, size.1],
            _pad: [0; 2],
        };
        let ctx = &gpu.context;
        let srvs = [Some(frame.clone()), Some(self.view.clone())];
        let uavs = [Some(dst.clone())];
        // SAFETY: as in Upscaler::run: `p` matches the buffer's size, all
        // bound objects are live, and everything is unbound afterwards.
        unsafe {
            ctx.UpdateSubresource(&self.params, 0, None, (&raw const p).cast::<c_void>(), 0, 0);
            ctx.CSSetShader(&self.shader, None);
            ctx.CSSetConstantBuffers(0, Some(&[Some(self.params.clone())]));
            ctx.CSSetShaderResources(0, Some(&srvs));
            ctx.CSSetUnorderedAccessViews(0, 1, Some(uavs.as_ptr()), None);
            ctx.Dispatch(size.0.div_ceil(GROUP), size.1.div_ceil(GROUP), 1);
            ctx.CSSetShaderResources(0, Some(&[None, None]));
            ctx.CSSetUnorderedAccessViews(0, 1, Some([None].as_ptr()), None);
        }
    }
}

/// Deletes GDI objects and a memory DC on drop.
struct Gdi {
    dc: HDC,
    bitmaps: [HBITMAP; 2],
}

impl Drop for Gdi {
    fn drop(&mut self) {
        // SAFETY: we own these objects (from CreateCompatibleDC and
        // GetIconInfo); null handles are skipped.
        unsafe {
            for b in self.bitmaps {
                if !b.is_invalid() {
                    let _ = DeleteObject(HGDIOBJ(b.0));
                }
            }
            if !self.dc.is_invalid() {
                let _ = DeleteDC(self.dc);
            }
        }
    }
}

/// Reads bitmap `bm` (w x h) as top-down 32-bit BGRA into `out`.
fn read_bits(dc: HDC, bm: HBITMAP, w: u32, h: u32, out: &mut [u8]) -> bool {
    if (w * h * 4) as usize > out.len() {
        return false;
    }
    let mut bmi = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: w as i32,
            biHeight: -(h as i32), // negative: top row first
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB.0,
            ..Default::default()
        },
        ..Default::default()
    };
    // SAFETY: `out` has room for w*h*4 bytes (checked above), `bmi` is a
    // live 32-bit top-down header, `bm` and `dc` are live GDI objects.
    let lines = unsafe {
        GetDIBits(
            dc,
            bm,
            0,
            h,
            Some(out.as_mut_ptr().cast()),
            &mut bmi,
            DIB_RGB_COLORS,
        )
    };
    lines == h as i32
}

/// Width and height of a GDI bitmap.
fn bitmap_size(bm: HBITMAP) -> Option<(u32, u32)> {
    let mut info = BITMAP::default();
    // SAFETY: `info` is a writable BITMAP of the size passed.
    let n = unsafe {
        GetObjectW(
            HGDIOBJ(bm.0),
            size_of::<BITMAP>() as i32,
            Some((&raw mut info).cast()),
        )
    };
    (n != 0).then_some((info.bmWidth.max(0) as u32, info.bmHeight.max(0) as u32))
}

/// Converts the cursor `shape` into straight-alpha RGBA rows MAX*4 bytes
/// apart in `rgba`. Returns (size, hotspot), or None if it can't be read
/// or is larger than MAX.
fn load_shape(
    shape: usize,
    rgba: &mut [u8],
    scratch: &mut [u8],
) -> Option<((u32, u32), (i32, i32))> {
    let mut info = ICONINFO::default();
    // SAFETY: `info` is writable; a stale handle just fails. On success we
    // own the bitmaps in `info` (deleted by `Gdi`).
    unsafe { GetIconInfo(HICON(shape as *mut c_void), &mut info) }.ok()?;
    // SAFETY: plain call; a memory DC compatible with the screen.
    let dc = unsafe { CreateCompatibleDC(None) };
    let gdi = Gdi {
        dc,
        bitmaps: [info.hbmColor, info.hbmMask],
    };
    let hotspot = (info.xHotspot as i32, info.yHotspot as i32);
    let (w, mask_h) = bitmap_size(info.hbmMask)?;
    let color = !info.hbmColor.is_invalid();
    let h = if color { mask_h } else { mask_h / 2 };
    if w == 0 || h == 0 || w > MAX || h > MAX {
        return None;
    }
    let px = (w * h) as usize;
    let row = |y: u32| (y * MAX * 4) as usize;
    if color {
        // Colour cursor: BGRA, alpha in the image (or the AND mask if the
        // image has no alpha at all, as in old 24-bit cursors).
        let (img, mask) = scratch.split_at_mut(px * 4);
        if !read_bits(gdi.dc, info.hbmColor, w, h, img) {
            return None;
        }
        let has_alpha = img.chunks_exact(4).any(|p| p[3] != 0);
        if !has_alpha && !read_bits(gdi.dc, info.hbmMask, w, h, mask) {
            return None;
        }
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                let o = row(y) + (x * 4) as usize;
                let a = if has_alpha {
                    img[i + 3]
                } else if mask[i] == 0 {
                    255
                } else {
                    0
                };
                rgba[o..o + 4].copy_from_slice(&[img[i + 2], img[i + 1], img[i], a]);
            }
        }
    } else {
        // Monochrome cursor: the AND mask on top of the XOR mask.
        // AND 1, XOR 0: transparent; AND 0: XOR is the colour (black or
        // white); AND 1, XOR 1: invert the screen.
        if !read_bits(gdi.dc, info.hbmMask, w, mask_h, scratch) {
            return None;
        }
        for y in 0..h {
            for x in 0..w {
                let and = scratch[((y * w + x) * 4) as usize] != 0;
                let xor = scratch[(((y + h) * w + x) * 4) as usize] != 0;
                let o = row(y) + (x * 4) as usize;
                let p = match (and, xor) {
                    (true, false) => [0, 0, 0, 0],
                    (true, true) => [255, 255, 255, INVERT_ALPHA],
                    (false, false) => [0, 0, 0, 255],
                    (false, true) => [255, 255, 255, 255],
                };
                rgba[o..o + 4].copy_from_slice(&p);
            }
        }
    }
    Some(((w, h), hotspot))
}

/// The client area of a window in screen pixels; None if it is gone.
pub(crate) fn client_on_screen(hwnd: HWND) -> Option<ScreenRect> {
    use windows::Win32::Graphics::Gdi::ClientToScreen;
    use windows::Win32::UI::WindowsAndMessaging::GetClientRect;
    let mut r = RECT::default();
    let mut origin = POINT::default();
    // SAFETY: writable locals; stale handles just fail.
    unsafe {
        GetClientRect(hwnd, &mut r).ok()?;
        if !ClientToScreen(hwnd, &mut origin).as_bool() {
            return None;
        }
    }
    Some(ScreenRect {
        x: origin.x,
        y: origin.y,
        width: (r.right - r.left).max(0) as u32,
        height: (r.bottom - r.top).max(0) as u32,
    })
}

#[cfg(test)]
mod tests {
    use super::{CursorDraw, MAX, Params, ScreenRect, SystemCursor, scaled_position};
    use crate::Gpu;
    use crate::testutil::{read_rgba, rgba_texture, src_texture};

    #[test]
    fn params_layout() {
        assert_eq!(size_of::<Params>(), 48);
    }

    const GAME: ScreenRect = ScreenRect {
        x: 100,
        y: 50,
        width: 1280,
        height: 720,
    };

    #[test]
    fn scales_into_the_output() {
        // Top-left pixel of the game -> top-left of the output.
        assert_eq!(scaled_position((100, 50), GAME, (1920, 1080)), Some((0, 0)));
        // Game pixel (600, 400) -> (900, 600) at 1.5x (centre 600.5 * 1.5).
        assert_eq!(
            scaled_position((700, 450), GAME, (1920, 1080)),
            Some((900, 600))
        );
        // Last game pixel -> last output pixel.
        assert_eq!(
            scaled_position((1379, 769), GAME, (1920, 1080)),
            Some((1919, 1079))
        );
    }

    #[test]
    fn outside_the_game_is_none() {
        for p in [(99, 60), (200, 49), (1380, 60), (200, 770)] {
            assert_eq!(scaled_position(p, GAME, (1920, 1080)), None, "{p:?}");
        }
    }

    /// Draws the system arrow cursor on WARP over a grey frame: some
    /// pixels change near the hotspot, none far from it.
    #[test]
    fn draws_the_arrow_at_its_position() {
        use windows::Win32::UI::WindowsAndMessaging::{IDC_ARROW, LoadCursorW};
        let gpu = Gpu::warp().unwrap();
        // SAFETY: loading a predefined system cursor.
        let arrow = unsafe { LoadCursorW(None, IDC_ARROW) }.unwrap();
        let (w, h) = (64u32, 64u32);
        let grey = [128u8, 128, 128, 255].repeat((w * h) as usize);
        let (_src, srv) = src_texture(&gpu, w, h, &grey);
        let (dst, uav) = rgba_texture(&gpu, w, h);
        crate::upscale::Upscaler::new(&gpu)
            .unwrap()
            .run(&gpu, &srv, (w, h), &uav, (w, h));
        let mut draw = CursorDraw::new(&gpu).unwrap();
        let c = SystemCursor {
            x: 0,
            y: 0,
            shape: arrow.0 as usize,
            showing: true,
        };
        draw.set(&gpu, Some((c, (8, 8))));
        let (_, size, hotspot) = draw.loaded;
        assert!(size.0 > 0 && size.0 <= MAX && size.1 > 0 && size.1 <= MAX);
        draw.draw(&gpu, &srv, (w, h), &uav, (w, h));
        let px = read_rgba(&gpu, &dst, w, h);
        let changed =
            |x: i32, y: i32| px[(y as u32 * w + x as u32) as usize] != [128, 128, 128, 255];
        // Inside the cursor's box (clipped to the 64x64 image) something
        // changed; outside it nothing did.
        let (x0, y0) = (8 - hotspot.0, 8 - hotspot.1);
        let inside =
            |x: i32, y: i32| x >= x0 && y >= y0 && x < x0 + size.0 as i32 && y < y0 + size.1 as i32;
        let all = (0..h as i32).flat_map(|y| (0..w as i32).map(move |x| (x, y)));
        assert!(
            all.clone().any(|(x, y)| inside(x, y) && changed(x, y)),
            "nothing drawn"
        );
        assert!(
            !all.into_iter().any(|(x, y)| !inside(x, y) && changed(x, y)),
            "drawn outside the cursor"
        );
        // Hidden cursor: nothing drawn.
        draw.set(
            &gpu,
            Some((
                SystemCursor {
                    showing: false,
                    ..c
                },
                (8, 8),
            )),
        );
        assert!(draw.at.is_none());
    }
}

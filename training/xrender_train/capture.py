"""Capture paired scenes (LR + HR screenshots) from a running game. Windows only.

Usage (from training\\, with the game running, see docs/DATASET.md):
    python -m xrender_train.capture --list
    python -m xrender_train.capture --out ..\\data\\sekiro --slug ashina-gate --settings "High, HUD off"

Start the tool once, then stay in the game. For each scene:

1. Set the game to the LR resolution, frame a still view, press F9.
   A high beep means the LR shot was taken.
2. Set the game to the HR resolution WITHOUT moving the camera, press F9.
   The tool checks that the shots line up and saves the scene (high beep).

A low beep means the shot was not taken; the console says why, and you can
press F9 again. F10 throws away the LR shot and starts the scene over.
Press Ctrl+C in the console when you are done.

No alt-tab is needed. That matters because a game in exclusive fullscreen
minimizes itself when it loses focus.

Screenshots go through DXGI Desktop Duplication (the `dxcam` package): the
GPU copies the finished desktop image, which works for windowed, borderless
and exclusive fullscreen games. Only the game window's client area is kept
(the part inside the title bar and borders).

The capture logic below takes plain `wait_key`, `grab` and `beep` functions,
so it is tested on Linux with fakes. Only `WindowsGrabber` and `Hotkeys`
talk to Windows.
"""

import argparse
import re
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .pairs import SceneMeta, check_alignment, scene_dirs, write_scene

Size = tuple[int, int]  # (width, height)
# grab(size) returns an (H, W, 3) uint8 RGB screenshot of the game at `size`,
# or raises CaptureError.
Grab = Callable[[Size], np.ndarray]


class CaptureError(Exception):
    """A shot that can't be taken right now. The user can fix it and press the hotkey again."""


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    if not slug:
        raise ValueError(f"slug {text!r} has no letters or digits")
    return slug[:40].rstrip("-")


def next_scene_dir(root: Path, slug: str) -> Path:
    """`root/NNNN-slug`, numbered one past the highest existing scene."""
    numbers = [int(m.group(1)) for d in scene_dirs(root) if (m := re.match(r"(\d{4})-", d.name))]
    return root / f"{max(numbers, default=0) + 1:04d}-{slugify(slug)}"


def to_tensor(shot: np.ndarray) -> torch.Tensor:
    if shot.dtype != np.uint8 or shot.ndim != 3 or shot.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) uint8 screenshot, got {shot.shape} {shot.dtype}")
    return torch.from_numpy(np.ascontiguousarray(shot)).permute(2, 0, 1).contiguous()


def check_size(img: torch.Tensor, want: Size, label: str) -> None:
    h, w = img.shape[-2:]
    if (w, h) != want:
        raise ValueError(
            f"{label} shot is {w}x{h}, expected {want[0]}x{want[1]}. "
            f"Set the game's resolution to {want[0]}x{want[1]} and try again."
        )


def save_pair(
    root: Path,
    slug: str,
    meta: SceneMeta,
    lr_shot: np.ndarray,
    hr_shot: np.ndarray,
    log=print,
) -> Path | None:
    """Validate a pair of screenshots and write the scene. Returns its folder,
    or None (and writes nothing) if the camera moved between the shots."""
    lr, hr = to_tensor(lr_shot), to_tensor(hr_shot)
    check_size(lr, meta.lr_size, "LR")
    check_size(hr, meta.hr_size, "HR")
    dy, dx, err = check_alignment(lr, hr, meta.scale)
    if (dy, dx) != (0, 0):
        log(f"NOT SAVED: the HR shot is shifted by ({dy}, {dx}) LR pixels. "
            "The camera moved between the shots; take both again.")
        return None
    folder = next_scene_dir(root, slug)
    write_scene(folder, meta, lr, hr)
    log(f"saved {folder} (aligned, mean abs diff {err:.4f})")
    return folder


def run_session(
    root: Path,
    slug: str,
    meta: SceneMeta,
    wait_key: Callable[[], str | None],
    grab: Grab,
    beep: Callable[[bool], None],
    log=print,
    scenes: int | None = None,
) -> int:
    """The hotkey loop. `wait_key()` blocks until a hotkey and returns "shot",
    "reset", or None to stop. Returns the number of scenes saved."""
    (lw, lh), (hw, hh) = meta.lr_size, meta.hr_size
    saved = 0
    lr_shot = None
    log(f"Scene 1: set the game to {lw}x{lh}, frame a still view, press F9.")
    while scenes is None or saved < scenes:
        try:
            key = wait_key()
        except KeyboardInterrupt:
            break
        if key is None:
            break
        if key == "reset":
            lr_shot = None
            beep(True)
            log(f"Started over. Set the game to {lw}x{lh} and press F9.")
            continue
        want, label = (meta.lr_size, "LR") if lr_shot is None else (meta.hr_size, "HR")
        try:
            shot = grab(want)
        except CaptureError as e:
            beep(False)
            log(f"  {label} NOT TAKEN: {e} Fix it and press F9 again.")
            continue
        if lr_shot is None:
            lr_shot = shot
            beep(True)
            log(f"  got LR. Now set the game to {hw}x{hh} WITHOUT moving the camera, press F9 "
                "(F10 starts over).")
            continue
        stamped = replace(meta, captured=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        folder = save_pair(root, slug, stamped, lr_shot, shot, log=log)
        lr_shot = None
        beep(folder is not None)
        if folder is not None:
            saved += 1
        if scenes is None or saved < scenes:
            log(f"Scene {saved + 1}: set the game to {lw}x{lh}, frame a still view, press F9.")
    return saved


def _set_dpi_aware() -> None:
    """Without this, Windows reports scaled coordinates (e.g. at 125% display
    scaling) to us and to dxcam, and the cut-out region would be the wrong size.
    Must run before dxcam is imported."""
    import ctypes

    if not ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):  # per-monitor v2
        ctypes.windll.shcore.SetProcessDpiAwareness(2)


class WindowsGrabber:
    """Grabs the client area of the game window: an exact (case-insensitive)
    title match is preferred, otherwise the first visible window whose title
    contains `title`."""

    def __init__(self, title: str, device: int = 0, output: int | None = None,
                 settle_timeout: float = 5.0) -> None:
        import ctypes
        from ctypes import wintypes

        self._ct, self._wt = ctypes, wintypes
        self._user32 = ctypes.windll.user32
        self.title, self.device, self.output = title, device, output
        self.settle_timeout = settle_timeout

    def _find_window(self) -> int:
        ct, wt, u = self._ct, self._wt, self._user32
        own_console = ct.windll.kernel32.GetConsoleWindow()
        want = self.title.lower()
        exact: list[int] = []
        partial: list[int] = []

        @ct.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
        def visit(hwnd, _):
            if hwnd != own_console and u.IsWindowVisible(hwnd):
                buf = ct.create_unicode_buffer(256)
                u.GetWindowTextW(hwnd, buf, 256)
                name = buf.value.lower()
                # A terminal's title often holds our own command line, which
                # contains the game name (e.g. "..\data\sekiro"), so an exact
                # match wins over a substring one.
                if name == want:
                    exact.append(hwnd)
                elif want in name:
                    partial.append(hwnd)
            return True

        u.EnumWindows(visit, 0)
        found = exact or partial
        if not found:
            raise CaptureError(f"no visible window with {self.title!r} in its title. Is the game running?")
        return found[0]

    def _client_region(self, hwnd: int) -> tuple[int, int, int, int]:
        ct, wt, u = self._ct, self._wt, self._user32
        rect, origin = wt.RECT(), wt.POINT(0, 0)
        u.GetClientRect(hwnd, ct.byref(rect))
        u.ClientToScreen(hwnd, ct.byref(origin))
        # Region is relative to the captured monitor; this assumes the game is
        # on that monitor and it is the primary one (origin 0, 0).
        return origin.x, origin.y, origin.x + rect.right, origin.y + rect.bottom

    def _wait_for_window(self, want: Size) -> tuple[int, int, int, int]:
        """Wait until the game window is restored and has the wanted size.
        Changing the resolution takes a moment, so a short wait is normal."""
        deadline = time.monotonic() + self.settle_timeout
        while True:
            hwnd = self._find_window()
            if self._user32.IsIconic(hwnd):
                problem = "the game window is minimized. Click into the game first."
            else:
                region = self._client_region(hwnd)
                size = (region[2] - region[0], region[3] - region[1])
                if size == want:
                    return region
                problem = (f"the game window is {size[0]}x{size[1]}, expected {want[0]}x{want[1]}. "
                           f"Set the game's resolution to {want[0]}x{want[1]}.")
            if time.monotonic() >= deadline:
                raise CaptureError(problem)
            time.sleep(0.1)

    def __call__(self, want: Size) -> np.ndarray:
        import gc

        import dxcam

        region = self._wait_for_window(want)
        # A new camera for every shot. dxcam reads the display mode only when a
        # camera is created, and it checks the region against that size before
        # grabbing. After the game switches to a larger fullscreen mode, an old
        # camera rejects every region and never notices the change (#33).
        camera = dxcam.create(device_idx=self.device, output_idx=self.output, output_color="RGB")
        try:
            if region[2] > camera.width or region[3] > camera.height:
                raise CaptureError(f"the screen is {camera.width}x{camera.height}, smaller than the game "
                                   "window. Use Fullscreen, or a window that fits on the screen.")
            return self._grab_settled(camera, region)
        finally:
            camera.release()
            del camera
            gc.collect()  # drop dxcam's cached instance so the next create() is fresh

    @staticmethod
    def _grab_settled(camera, region) -> np.ndarray:
        """Wait about half a second for the picture to settle, then return the latest frame."""
        latest, deadline = None, time.monotonic() + 3.0
        settle_until = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            # grab() returns None when nothing changed since the last call, and
            # also once after a display mode change (it then reconnects).
            frame = camera.grab(region=region)
            if frame is not None:
                latest = frame
            if latest is not None and time.monotonic() >= settle_until:
                return np.array(latest)
            time.sleep(0.01)
        raise CaptureError("no frame from Desktop Duplication in 3 s. Try --list and pick another --device.")


class Hotkeys:
    """F9 (shot) and F10 (start over), read while the game has focus.

    This polls the physical key state (GetAsyncKeyState) instead of using
    RegisterHotKey: games can switch global hotkeys off while they are in
    front (raw input's RIDEV_NOHOTKEYS), and then F9 never arrives (#33)."""

    _KEYS = {0x78: "shot", 0x79: "reset"}  # virtual key: name

    def __init__(self) -> None:
        import ctypes

        self._user32 = ctypes.windll.user32
        self._down = {vk: self._is_down(vk) for vk in self._KEYS}

    def _is_down(self, vk: int) -> bool:
        return bool(self._user32.GetAsyncKeyState(vk) & 0x8000)

    def wait(self) -> str:
        """Block until F9 or F10 goes down. Polls, so Ctrl+C still works."""
        while True:
            for vk, name in self._KEYS.items():
                down = self._is_down(vk)
                pressed = down and not self._down[vk]
                self._down[vk] = down
                if pressed:
                    return name
            time.sleep(0.01)

    def close(self) -> None:
        pass


def _beep(ok: bool) -> None:
    import winsound

    if ok:
        winsound.Beep(1200, 120)
    else:
        winsound.Beep(400, 200)
        winsound.Beep(400, 200)


def _parse_size(text: str) -> Size:
    m = re.fullmatch(r"(\d+)x(\d+)", text)
    if not m:
        raise argparse.ArgumentTypeError(f"size must look like 960x540, got {text!r}")
    return int(m.group(1)), int(m.group(2))


def _parse_scale(text: str) -> int | float:
    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"scale must be a number like 2 or 1.5, got {text!r}") from None
    return int(v) if v.is_integer() else v


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="list GPUs and monitors dxcam can capture, then exit")
    p.add_argument("--out", type=Path, help="game folder, e.g. ..\\data\\sekiro")
    p.add_argument("--slug", help="short scene name, e.g. ashina-gate; scenes are numbered automatically")
    p.add_argument("--game", default="sekiro")
    p.add_argument("--window", default="Sekiro", help="the game window's title (or part of it)")
    p.add_argument("--lr-size", type=_parse_size, default=(960, 540))
    p.add_argument("--scale", type=_parse_scale, default=2, help="HR = LR x this: 2, or 1.5 for 720p -> 1080p")
    p.add_argument("--settings", default="", help="graphics settings used for both shots")
    p.add_argument("--note", default="", help="what the scenes show")
    p.add_argument("--scenes", type=int, default=None, help="stop after this many saved scenes")
    p.add_argument("--device", type=int, default=0, help="dxcam device index (see --list)")
    p.add_argument("--output", type=int, default=None, help="dxcam output index (default: primary monitor)")
    args = p.parse_args(argv)

    if sys.platform != "win32":
        print("capture runs on Windows only (it uses DXGI Desktop Duplication).", file=sys.stderr)
        return 2
    _set_dpi_aware()
    if args.list:
        import dxcam

        print(dxcam.device_info())
        print(dxcam.output_info())
        return 0
    if not args.out or not args.slug:
        p.error("--out and --slug are required")

    lw, lh = args.lr_size
    meta = SceneMeta(
        game=args.game,
        scale=args.scale,
        lr_size=(lw, lh),
        hr_size=(int(lw * args.scale), int(lh * args.scale)),
        settings=args.settings,
        note=args.note,
    )
    meta.validate()
    slugify(args.slug)  # fail now, not after the first pair
    grab = WindowsGrabber(args.window, args.device, args.output)
    keys = Hotkeys()
    print("F9 = take shot, F10 = start the scene over, Ctrl+C here = quit. Switch to the game now.")
    try:
        saved = run_session(args.out, args.slug, meta, keys.wait, grab, _beep, scenes=args.scenes)
    finally:
        keys.close()
    print(f"done, {saved} scene(s) saved.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

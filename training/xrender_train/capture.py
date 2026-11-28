"""Capture one paired scene (LR + HR screenshots) from a running game. Windows only.

Usage (from training\\, with the game running, see docs/DATASET.md):
    python -m xrender_train.capture --list
    python -m xrender_train.capture --out ..\\data\\sekiro --slug ashina-gate --settings "High, HUD off"

The tool asks you to put the game at the LR resolution, grabs the game
window, asks you to switch to the HR resolution without moving the camera,
grabs again, checks that the shots line up, and saves a scene folder.

Screenshots go through DXGI Desktop Duplication (the `dxcam` package): the
GPU copies the finished desktop image, which works for windowed, borderless
and exclusive fullscreen games. Only the game window's client area is kept
(the part inside the title bar and borders).

The capture logic below takes a plain `grab` function, so it is tested on
Linux with fake screenshots. Only `WindowsGrabber` talks to Windows.
"""

import argparse
import re
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .pairs import SceneMeta, check_alignment, scene_dirs, write_scene

Grab = Callable[[], np.ndarray]  # returns an (H, W, 3) uint8 RGB screenshot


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


def check_size(img: torch.Tensor, want: tuple[int, int], label: str) -> None:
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


class WindowsGrabber:
    """Grabs the client area of the first visible window whose title contains `title`."""

    def __init__(self, title: str, device: int = 0, output: int | None = None) -> None:
        import ctypes
        from ctypes import wintypes

        self._ct, self._wt = ctypes, wintypes
        self._user32 = ctypes.windll.user32
        # Without this, Windows reports scaled coordinates (e.g. at 125% display
        # scaling) and the cut-out region would be the wrong size.
        if not self._user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):  # per-monitor v2
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        import dxcam

        self.title = title
        self.camera = dxcam.create(device_idx=device, output_idx=output, output_color="RGB")

    def _find_window(self) -> int:
        ct, wt, u = self._ct, self._wt, self._user32
        own_console = ct.windll.kernel32.GetConsoleWindow()
        found: list[int] = []

        @ct.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
        def visit(hwnd, _):
            if hwnd != own_console and u.IsWindowVisible(hwnd):
                buf = ct.create_unicode_buffer(256)
                u.GetWindowTextW(hwnd, buf, 256)
                if self.title.lower() in buf.value.lower():
                    found.append(hwnd)
                    return False  # stop
            return True

        u.EnumWindows(visit, 0)
        if not found:
            raise RuntimeError(f"no visible window with {self.title!r} in its title. Is the game running?")
        return found[0]

    def _client_region(self) -> tuple[int, int, int, int]:
        ct, wt, u = self._ct, self._wt, self._user32
        hwnd = self._find_window()
        rect, origin = wt.RECT(), wt.POINT(0, 0)
        u.GetClientRect(hwnd, ct.byref(rect))
        u.ClientToScreen(hwnd, ct.byref(origin))
        # Region is relative to the captured monitor; this assumes the game is
        # on that monitor and it is the primary one (origin 0, 0).
        return origin.x, origin.y, origin.x + rect.right, origin.y + rect.bottom

    def __call__(self) -> np.ndarray:
        """Wait about half a second for the picture to settle, then return the latest frame."""
        region = self._client_region()
        latest, deadline = None, time.monotonic() + 3.0
        settle_until = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            # grab() returns None when nothing changed since the last call.
            frame = self.camera.grab(region=region)
            if frame is not None:
                latest = frame
            if latest is not None and time.monotonic() >= settle_until:
                return np.array(latest)
            time.sleep(0.01)
        raise RuntimeError("no frame from Desktop Duplication in 3 s; try --list and pick another --device")


def _countdown(seconds: int) -> None:
    for s in range(seconds, 0, -1):
        print(f"  capturing in {s}...", flush=True)
        time.sleep(1)


def _parse_size(text: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)x(\d+)", text)
    if not m:
        raise argparse.ArgumentTypeError(f"size must look like 960x540, got {text!r}")
    return int(m.group(1)), int(m.group(2))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="list GPUs and monitors dxcam can capture, then exit")
    p.add_argument("--out", type=Path, help="game folder, e.g. ..\\data\\sekiro")
    p.add_argument("--slug", help="short scene name, e.g. ashina-gate")
    p.add_argument("--game", default="sekiro")
    p.add_argument("--window", default="Sekiro", help="part of the game window's title")
    p.add_argument("--lr-size", type=_parse_size, default=(960, 540))
    p.add_argument("--scale", type=int, default=2)
    p.add_argument("--settings", default="", help="graphics settings used for both shots")
    p.add_argument("--note", default="", help="what the scene shows")
    p.add_argument("--delay", type=int, default=5, help="seconds to switch to the game before each shot")
    p.add_argument("--device", type=int, default=0, help="dxcam device index (see --list)")
    p.add_argument("--output", type=int, default=None, help="dxcam output index (default: primary monitor)")
    args = p.parse_args(argv)

    if sys.platform != "win32":
        print("capture runs on Windows only (it uses DXGI Desktop Duplication).", file=sys.stderr)
        return 2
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
        hr_size=(lw * args.scale, lh * args.scale),
        settings=args.settings,
        note=args.note,
        captured=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    meta.validate()
    hw, hh = meta.hr_size
    grab = WindowsGrabber(args.window, args.device, args.output)

    input(f"1/2  Set the game to {lw}x{lh}, frame a still view, then press Enter here and switch to the game.")
    _countdown(args.delay)
    lr_shot = grab()
    check_size(to_tensor(lr_shot), meta.lr_size, "LR")
    print(f"  got LR {lw}x{lh}")

    input(f"2/2  Set the game to {hw}x{hh} WITHOUT moving the camera, then press Enter and switch back.")
    _countdown(args.delay)
    hr_shot = grab()

    folder = save_pair(args.out, args.slug, meta, lr_shot, hr_shot)
    return 0 if folder else 1


if __name__ == "__main__":
    sys.exit(main())

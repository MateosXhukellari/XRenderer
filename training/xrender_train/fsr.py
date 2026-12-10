"""AMD FidelityFX Super Resolution 1 (FSR 1) in PyTorch: the second baseline for #9.

FSR 1 is two passes:

- EASU (edge-adaptive spatial upsampling): per output pixel, 12 LR taps
  around it. It estimates the local edge direction and strength from luma,
  then filters with a Lanczos-like kernel stretched along the edge, and
  clamps the result to the 4 nearest LR pixels so it can't ring.
- RCAS (robust contrast-adaptive sharpening), on the upscaled image: a
  5-tap cross that sharpens as much as possible without clipping.
  `sharpness` is in stops: 0 is the strongest, each +1 halves it.

This is a port of the 32-bit (non-packed) path of ffx_fsr1.h, including
its fast bit-trick reciprocals (APrxLoRcpF1 and friends), so edge cases
like a flat area (rcp(0)) behave as on the GPU. Two choices the header
leaves to the caller: taps outside the image use the edge pixel (a clamp
sampler), and RCAS's optional denoise path is off (the header's default).
GPU min/max ignore NaN, so the port uses torch.fmin/fmax where the
header's 0 * inf can make one.

Source: https://github.com/GPUOpen-Effects/FidelityFX-FSR, ffx-fsr/ffx_fsr1.h
and ffx_a.h, used under the MIT license:

    Copyright (c) 2021 Advanced Micro Devices, Inc. All rights reserved.

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in
    all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
    THE SOFTWARE.
"""

import torch
import torch.nn.functional as F

from .model import out_size

RCAS_LIMIT = 0.25 - 1.0 / 16.0
DEFAULT_SHARPNESS = 0.2  # stops; a common in-game default


def _bits(a: torch.Tensor) -> torch.Tensor:
    return a.to(torch.float32).contiguous().view(torch.int32)


def _float(b: torch.Tensor) -> torch.Tensor:
    return b.to(torch.int32).contiguous().view(torch.float32)


def rcp_lo(a: torch.Tensor) -> torch.Tensor:
    """APrxLoRcpF1: rough 1/a. Finite (about 1.6e38) for a = 0."""
    return _float(0x7EF07EBB - _bits(a))


def rcp_med(a: torch.Tensor) -> torch.Tensor:
    """APrxMedRcpF1: 1/a, one Newton step better than rcp_lo."""
    b = _float(0x7EF19FFF - _bits(a))
    return b * (-b * a + 2.0)


def rsq_lo(a: torch.Tensor) -> torch.Tensor:
    """APrxLoRsqF1: rough 1/sqrt(a)."""
    return _float(0x5F347D74 - (_bits(a) >> 1))


def _luma2(c: torch.Tensor) -> torch.Tensor:
    """Luma times 2, the header's 'simplest approximate luma': 0.5 R + G + 0.5 B."""
    return c[:, 2] * 0.5 + (c[:, 0] * 0.5 + c[:, 1])


# EASU's 12 taps as (dx, dy) from 'f', the LR pixel up-left of the output position:
#     b c
#   e f g h
#   i j k l
#     n o
TAPS = {
    "b": (0, -1), "c": (1, -1),
    "e": (-1, 0), "f": (0, 0), "g": (1, 0), "h": (2, 0),
    "i": (-1, 1), "j": (0, 1), "k": (1, 1), "l": (2, 1),
    "n": (0, 2), "o": (1, 2),
}


def easu(lr: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
    """Upscale float (B, 3, h, w) in [0, 1] to (B, 3, H, W) with FSR 1's EASU."""
    lr = lr.to(torch.float32)
    _, _, h, w = lr.shape
    H, W = out_hw
    dev = lr.device
    # FsrEasuCon + the first lines of FsrEasuF: output pixel -> LR position of 'f'.
    py = torch.arange(H, device=dev, dtype=torch.float32) * (h / H) + (0.5 * h / H - 0.5)
    px = torch.arange(W, device=dev, dtype=torch.float32) * (w / W) + (0.5 * w / W - 0.5)
    fy, fx = py.floor(), px.floor()
    ppy, ppx = (py - fy)[:, None], (px - fx)[None, :]  # (H, 1), (1, W)
    fy, fx = fy.long(), fx.long()

    c: dict[str, torch.Tensor] = {}
    for name, (dx, dy) in TAPS.items():
        iy = (fy + dy).clamp(0, h - 1)
        ix = (fx + dx).clamp(0, w - 1)
        c[name] = lr[:, :, iy[:, None], ix[None, :]]  # (B, 3, H, W)
    L = {k: _luma2(v) for k, v in c.items()}  # (B, H, W)

    dir_x = torch.zeros_like(L["f"])
    dir_y = torch.zeros_like(L["f"])
    length = torch.zeros_like(L["f"])

    def accumulate(wgt, la, lb, lc, ld, le):  # FsrEasuSetF
        nonlocal dir_x, dir_y, length
        dc, cb = ld - lc, lc - lb
        len_x = rcp_lo(torch.maximum(dc.abs(), cb.abs()))
        dx = ld - lb
        dir_x = dir_x + dx * wgt
        len_x = (dx.abs() * len_x).clamp(0.0, 1.0) ** 2
        length = length + len_x * wgt
        ec, ca = le - lc, lc - la
        len_y = rcp_lo(torch.maximum(ec.abs(), ca.abs()))
        dy = le - la
        dir_y = dir_y + dy * wgt
        len_y = (dy.abs() * len_y).clamp(0.0, 1.0) ** 2
        length = length + len_y * wgt

    accumulate((1 - ppx) * (1 - ppy), L["b"], L["e"], L["f"], L["g"], L["j"])
    accumulate(ppx * (1 - ppy), L["c"], L["f"], L["g"], L["h"], L["k"])
    accumulate((1 - ppx) * ppy, L["f"], L["i"], L["j"], L["k"], L["n"])
    accumulate(ppx * ppy, L["g"], L["j"], L["k"], L["l"], L["o"])

    # Normalize the direction; near zero it becomes (1, 0).
    dir_r = dir_x * dir_x + dir_y * dir_y
    zero = dir_r < 1.0 / 32768.0
    dir_r = torch.where(zero, torch.ones_like(dir_r), rsq_lo(dir_r))
    dir_x = torch.where(zero, torch.ones_like(dir_x), dir_x) * dir_r
    dir_y = dir_y * dir_r
    length = (length * 0.5) ** 2
    stretch = (dir_x * dir_x + dir_y * dir_y) * rcp_lo(torch.maximum(dir_x.abs(), dir_y.abs()))
    len2_x = 1.0 + (stretch - 1.0) * length
    len2_y = 1.0 - 0.5 * length
    lob = 0.5 + ((1.0 / 4.0 - 0.04) - 0.5) * length
    clp = rcp_lo(lob)

    acc_c = torch.zeros_like(c["f"])
    acc_w = torch.zeros_like(L["f"])
    for name, (dx, dy) in TAPS.items():  # FsrEasuTapF
        ox, oy = dx - ppx, dy - ppy
        vx = (ox * dir_x + oy * dir_y) * len2_x
        vy = (ox * -dir_y + oy * dir_x) * len2_y
        d2 = torch.minimum(vx * vx + vy * vy, clp)
        wb = (2.0 / 5.0 * d2 - 1.0) ** 2
        wa = (lob * d2 - 1.0) ** 2
        wgt = (25.0 / 16.0 * wb - (25.0 / 16.0 - 1.0)) * wa
        acc_c = acc_c + c[name] * wgt.unsqueeze(1)
        acc_w = acc_w + wgt

    near = torch.stack([c["f"], c["g"], c["j"], c["k"]])
    lo, hi = near.amin(0), near.amax(0)
    return torch.minimum(hi, torch.maximum(lo, acc_c / acc_w.unsqueeze(1)))


def rcas(img: torch.Tensor, sharpness: float = DEFAULT_SHARPNESS) -> torch.Tensor:
    """Sharpen float (B, 3, H, W) with FSR 1's RCAS. `sharpness` in stops (0 = strongest)."""
    img = img.to(torch.float32)
    con = 2.0 ** -sharpness
    p = F.pad(img, (1, 1, 1, 1), mode="replicate")
    b, d = p[:, :, :-2, 1:-1], p[:, :, 1:-1, :-2]
    e = img
    f, h = p[:, :, 1:-1, 2:], p[:, :, 2:, 1:-1]
    mn4 = torch.minimum(torch.minimum(b, d), torch.minimum(f, h))
    mx4 = torch.maximum(torch.maximum(b, d), torch.maximum(f, h))
    hit_min = torch.minimum(mn4, e) * (1.0 / (4.0 * mx4))
    hit_max = (1.0 - torch.maximum(mx4, e)) * (1.0 / (4.0 * mn4 - 4.0))
    lobe_c = torch.fmax(-hit_min, hit_max)  # per channel
    lobe = torch.fmin(lobe_c.amax(1, keepdim=True), torch.zeros(()))
    lobe = torch.fmax(lobe, torch.full((), -RCAS_LIMIT)) * con
    lobe = torch.nan_to_num(lobe, nan=0.0)  # all three channels NaN: flat black/white, no sharpening
    rcp_l = rcp_med(4.0 * lobe + 1.0)
    return (lobe * (b + d + h + f) + e) * rcp_l


def fsr1(lr: torch.Tensor, scale: int | float, sharpness: float | None = DEFAULT_SHARPNESS) -> torch.Tensor:
    """FSR 1 as games ship it: EASU to scale x, then RCAS (skipped if sharpness is None).

    Output is clamped to [0, 1], as an 8-bit render target would.
    """
    batched = lr.dim() == 4
    x = lr if batched else lr.unsqueeze(0)
    y = easu(x, out_size(x.shape[-2], x.shape[-1], scale))
    if sharpness is not None:
        y = rcas(y, sharpness)
    y = y.clamp(0.0, 1.0)
    return y if batched else y.squeeze(0)

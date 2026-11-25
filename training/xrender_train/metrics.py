"""Image quality metrics.

PSNR (peak signal-to-noise ratio) is 10*log10(1/MSE) for images in [0, 1].
Higher is better, and +0.5 dB is a visible improvement on edges. It is a
crude proxy, so always look at the images too.
"""

import torch


def psnr(pred: torch.Tensor, target: torch.Tensor, border: int = 0) -> float:
    """Mean PSNR in dB over a batch of (B, C, H, W) images.

    `pred` is clamped to [0, 1] first, as the display would do. `border`
    pixels are cropped from each side, which is common in super-resolution
    evaluation to ignore edge effects.
    """
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch {tuple(pred.shape)} vs {tuple(target.shape)}")
    p = pred.clamp(0, 1)
    if border:
        p = p[..., border:-border, border:-border]
        target = target[..., border:-border, border:-border]
    mse = ((p - target) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-12)
    return float((10 * torch.log10(1 / mse)).mean())

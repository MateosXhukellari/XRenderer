"""Compute budget report (#6): MACs per frame and PyTorch forward time.

Usage (from training/):
    python -m xrender_train.budget                       # default model sizes, 720p input
    python -m xrender_train.budget --configs 16x3,32x5 --iters 50

For each model size (CHANNELSxDEPTH) this prints:
- MACs per LR pixel and GMAC per frame at the input resolution (default 1280x720).
  A MAC is one multiply-accumulate; convolutions are almost all MACs.
- The median time of one full forward pass (bicubic + convs + pixel shuffle),
  in fp32 and, on CUDA, fp16. Weights are random: speed doesn't depend on them.

The PyTorch times are a rough upper bound for our HLSL shaders (#14), not
the final number: PyTorch launches one kernel per layer and writes every
intermediate to VRAM. Budget target: 2-4 ms per frame on a GTX 1660 Ti.
fp16 is only used for timing here; training stays fp32.
"""

import argparse
import statistics
import sys
import time

import torch

from .model import ResidualUpscaler, bicubic

DEFAULT_CONFIGS = "16x3,16x4,16x5,24x4,32x3,32x5"


def parse_configs(text: str) -> list[tuple[int, int]]:
    """'16x3,32x5' -> [(16, 3), (32, 5)]."""
    out = []
    for item in text.split(","):
        c, d = item.lower().strip().split("x")
        out.append((int(c), int(d)))
    return out


def gmac_per_frame(model: ResidualUpscaler, width: int, height: int) -> float:
    return model.macs_per_lr_pixel() * width * height / 1e9


def time_forward(fn, x: torch.Tensor, warmup: int, iters: int) -> float:
    """Median wall time of fn(x) in milliseconds, with the GPU synchronized."""
    sync = torch.cuda.synchronize if x.is_cuda else (lambda: None)
    with torch.inference_mode():
        for _ in range(warmup):
            fn(x)
        sync()
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn(x)
            sync()
            times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", default=DEFAULT_CONFIGS, help="comma list of CHANNELSxDEPTH")
    p.add_argument("--width", type=int, default=1280, help="input (LR) width")
    p.add_argument("--height", type=int, default=720, help="input (LR) height")
    p.add_argument("--scale", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--no-time", action="store_true", help="only print MAC counts")
    args = p.parse_args(argv)

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    # fp16 convolutions on CPU are slow or unsupported, so only time fp16 on CUDA.
    dtypes = [torch.float32] + ([torch.float16] if device.type == "cuda" else [])
    torch.backends.cudnn.benchmark = True  # let cuDNN pick its fastest conv algorithm

    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"torch {torch.__version__}  device {device} ({name})")
    print(f"input {args.width}x{args.height}, scale {args.scale}x -> "
          f"{args.width * args.scale}x{args.height * args.scale}, median of {args.iters} runs\n")

    timed = not args.no_time
    head = f"{'model':>6} {'params':>7} {'MAC/px':>7} {'GMAC/frame':>10}"
    if timed:
        head += "".join(f" {f'{str(dt)[6:]} ms':>10} {'TMAC/s':>6}" for dt in dtypes)
    print(head)

    x32 = torch.rand(1, 3, args.height, args.width, device=device) if timed else None
    if timed:
        row = f"{'bicub.':>6} {0:>7} {0:>7} {0:>10.1f}"
        for dt in dtypes:
            ms = time_forward(lambda x: bicubic(x, args.scale), x32.to(dt), args.warmup, args.iters)
            row += f" {ms:>10.2f} {'-':>6}"
        print(row)

    for channels, depth in parse_configs(args.configs):
        model = ResidualUpscaler(args.scale, channels, depth).eval()
        gmac = gmac_per_frame(model, args.width, args.height)
        params = sum(t.numel() for t in model.parameters())
        row = f"{f'{channels}x{depth}':>6} {params:>7} {model.macs_per_lr_pixel():>7} {gmac:>10.1f}"
        if timed:
            for dt in dtypes:
                m = model.to(device, dt)
                ms = time_forward(m, x32.to(dt), args.warmup, args.iters)
                row += f" {ms:>10.2f} {gmac / ms:>6.2f}"
        print(row, flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("\nMACs count the convolutions only (bicubic and pixel shuffle are cheap memory work).")
    print("TMAC/s = achieved throughput; the 1660 Ti's fp32 peak is about 2.7 TMAC/s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

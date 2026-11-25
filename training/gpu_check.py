"""Print the PyTorch/CUDA environment and run a tiny fp32 kernel on the GPU.

Usage: python training/gpu_check.py
Exit code 0 means CUDA works; 1 means it does not.
"""

import sys

import torch


def main() -> int:
    print(f"python          : {sys.version.split()[0]}")
    print(f"torch           : {torch.__version__}")
    print(f"torch CUDA build: {torch.version.cuda or 'none (CPU-only wheel!)'}")
    print(f"CUDA available  : {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print(
            "\nNo usable CUDA device. If 'torch CUDA build' says none, reinstall with\n"
            "  pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132\n"
            "Otherwise update the NVIDIA driver (nvidia-smi shows the max CUDA version)."
        )
        return 1

    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"\nGPU {i}           : {p.name}")
        print(f"compute cap.    : {p.major}.{p.minor}  (GTX 1660 Ti = 7.5, Turing)")
        print(f"VRAM            : {p.total_memory / 1024**3:.2f} GiB")
        print(f"SM count        : {p.multi_processor_count}")

    # Run a real kernel. This catches "no kernel image is available" when the
    # wheel was not built for this GPU's architecture. We train in fp32.
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.float32)
    b = (a @ a).sum().item()
    torch.cuda.synchronize()
    print(f"\nfp32 matmul on GPU: ok (checksum {b:.3e})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

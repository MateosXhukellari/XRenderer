#!/usr/bin/env bash
# One-command setup and verification for XRender on Linux (Pop!_OS / Ubuntu).
#
# Smaller than scripts/setup.ps1: Linux is for training tools and the
# platform-neutral crates. The runtime is Windows-only (D3D11 + window capture)
# and only compile-checks here.
#
#   scripts/setup.sh                 install what is missing, then verify
#   scripts/setup.sh --check-only    verify only, install nothing
#   scripts/setup.sh --skip-torch    leave torch alone
#
# Never uses sudo. Missing system packages are reported with the apt command.
# Writes only to the repo (.venv, target/) and to ~/.rustup, ~/.cargo if
# rustup has to be installed.
set -uo pipefail

CHECK_ONLY=0
SKIP_TORCH=0
for arg in "$@"; do
    case "$arg" in
        --check-only) CHECK_ONLY=1 ;;
        --skip-torch) SKIP_TORCH=1 ;;
        -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
        *) echo "unknown option: $arg" >&2; exit 2 ;;
    esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
VENV_PY="$ROOT/.venv/bin/python"
TORCH_FILE="$ROOT/training/requirements-torch.txt"
MIN_DRIVER=580   # CUDA 13.x needs an NVIDIA driver >= 580

RESULTS=()
result() {  # result STATUS STEP [FIX]
    RESULTS+=("$1|$2|${3:-}")
    case "$1" in PASS) c=32 ;; FAIL) c=31 ;; *) c=33 ;; esac
    printf '\033[%sm[%s]\033[0m %s\n' "$c" "$1" "$2"
    [[ "$1" != PASS && -n "${3:-}" ]] && echo "       fix: $3"
    return 0
}
section() { printf '\n\033[36m== %s\033[0m\n' "$1"; }
have() { command -v "$1" >/dev/null 2>&1; }
venv_torch() { [[ -x "$VENV_PY" ]] && "$VENV_PY" -c 'import torch; print(torch.__version__)' 2>/dev/null; }

echo "XRender setup (repo: $ROOT)"
(( CHECK_ONLY )) && echo "Mode: --check-only (installs nothing)"
(( SKIP_TORCH )) && echo "Mode: --skip-torch"

# ------------------------------------------------------------------ tools
section "Prerequisites"

if have python3.12; then
    result PASS "Python 3.12 ($(command -v python3.12))"
else
    result FAIL "Python 3.12" "sudo apt install python3.12 python3.12-venv"
fi

if have cc; then
    result PASS "C linker (cc)"
else
    result FAIL "C linker (cc), needed by cargo" "sudo apt install build-essential"
fi

TOOLCHAIN="$(sed -n 's/^channel *= *"\(.*\)"/\1/p' rust-toolchain.toml)"
[[ -d "$HOME/.cargo/bin" ]] && PATH="$HOME/.cargo/bin:$PATH"
if ! have rustup && (( ! CHECK_ONLY )); then
    # The official installer. No default toolchain: the pinned one comes next.
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs |
        sh -s -- -y --default-toolchain none --profile minimal
    PATH="$HOME/.cargo/bin:$PATH"
fi
if have rustup; then
    if ! rustup toolchain list | grep -q "^$TOOLCHAIN-" && (( ! CHECK_ONLY )); then
        rustup toolchain install   # reads rust-toolchain.toml (+ components)
    fi
    if rustup toolchain list | grep -q "^$TOOLCHAIN-"; then
        result PASS "Rust toolchain $TOOLCHAIN"
    else
        result FAIL "Rust toolchain $TOOLCHAIN" "In the repo root: rustup toolchain install"
    fi
else
    result FAIL "Rust (rustup)" "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh   (or re-run without --check-only)"
fi

# ------------------------------------------------------------------ venv
section "Python environment (.venv)"

if [[ ! -e "$ROOT/.venv" ]] && (( ! CHECK_ONLY )) && have python3.12; then
    python3.12 -m venv "$ROOT/.venv"
fi
VENV_OK=0
if [[ -x "$VENV_PY" ]]; then
    ver="$("$VENV_PY" -c 'import platform; print(platform.python_version())')"
    if [[ "$ver" == 3.12.* ]]; then
        VENV_OK=1
        result PASS ".venv uses Python 3.12"
    else
        # Never delete the user's venv automatically.
        result FAIL ".venv uses Python 3.12 (found $ver)" "rm -rf .venv and re-run"
    fi
elif [[ -e "$ROOT/.venv" ]]; then
    result FAIL ".venv is broken (no working .venv/bin/python)" "rm -rf .venv and re-run"
else
    result FAIL ".venv exists" "python3.12 -m venv .venv   (or re-run without --check-only)"
fi

(( VENV_OK && ! CHECK_ONLY )) && "$VENV_PY" -m pip install --upgrade pip --disable-pip-version-check -q

# torch: same version as Windows (from requirements-torch.txt). CUDA build if
# an NVIDIA driver >= MIN_DRIVER is present, otherwise the CPU build.
INDEX_URL="$(sed -n 's/^--index-url *//p' "$TORCH_FILE")"
TORCH_VER="$(sed -n 's/^torch==//p' "$TORCH_FILE")"
DRIVER=""
have nvidia-smi && DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
if [[ -n "$DRIVER" && "${DRIVER%%.*}" -ge "$MIN_DRIVER" ]]; then
    CUDA=1; TAG="${INDEX_URL##*/}"
    echo "NVIDIA driver $DRIVER: using the CUDA build ($TAG)"
else
    CUDA=0; TAG=cpu
    if [[ -n "$DRIVER" ]]; then
        echo "NVIDIA driver $DRIVER is older than $MIN_DRIVER: using the CPU build. Update the driver for CUDA."
    else
        echo "No NVIDIA driver (nvidia-smi) found: using the CPU build."
    fi
fi
EXPECTED="$TORCH_VER+$TAG"

TORCH="$(venv_torch)"
if (( SKIP_TORCH )); then
    result SKIP "torch (${TORCH:-not installed}, not checked: --skip-torch)"
elif (( VENV_OK )); then
    if [[ "$TORCH" != "$EXPECTED" ]] && (( ! CHECK_ONLY )); then
        [[ -n "$TORCH" ]] && { echo "Replacing torch $TORCH with $EXPECTED"; "$VENV_PY" -m pip uninstall -y torch; }
        if (( CUDA )); then
            "$VENV_PY" -m pip install -r "$TORCH_FILE" --disable-pip-version-check
        else
            "$VENV_PY" -m pip install "torch==$TORCH_VER" --index-url "${INDEX_URL%/*}/cpu" --disable-pip-version-check
        fi
        TORCH="$(venv_torch)"
    fi
    if [[ "$TORCH" == "$EXPECTED" ]]; then
        result PASS "torch $TORCH"
    else
        result FAIL "torch $EXPECTED (found ${TORCH:-none})" "re-run scripts/setup.sh without --check-only"
    fi
fi

if (( VENV_OK )); then
    (( ! CHECK_ONLY )) && "$VENV_PY" -m pip install -r training/requirements.txt --disable-pip-version-check -q
    if "$VENV_PY" -c 'import numpy, pytest' 2>/dev/null; then
        result PASS "training/requirements.txt"
    else
        result FAIL "training/requirements.txt" ".venv/bin/python -m pip install -r training/requirements.txt"
    fi
fi

# ------------------------------------------------------------------ verify
section "Verify"

if (( VENV_OK )) && [[ -n "$(venv_torch)" ]]; then
    if (( CUDA )); then
        if "$VENV_PY" training/gpu_check.py; then
            result PASS "gpu_check.py (CUDA works)"
        else
            result FAIL "gpu_check.py (CUDA works)" "update the NVIDIA driver (>= $MIN_DRIVER), or reinstall torch"
        fi
    else
        result SKIP "gpu_check.py (CPU torch)"
    fi
    if (cd training && "$VENV_PY" -m pytest -q); then
        result PASS "training tests (pytest)"
    else
        result FAIL "training tests (pytest)" "cd training && ../.venv/bin/python -m pytest   (read the first failure)"
    fi
else
    result SKIP "gpu_check.py + pytest" "needs .venv with torch (see above)"
fi

if have cargo && have cc; then
    # The runtime is Windows-only: on Linux it must compile (cfg-gated), and
    # only the platform-neutral crates are linted and tested.
    run() { echo "+ $*"; "$@"; }
    if run cargo fmt --all -- --check &&
       run cargo check --workspace --all-targets &&
       run cargo clippy -p xrender-pack -p xrender-registry --all-targets -- -D warnings &&
       run cargo test -p xrender-pack -p xrender-registry; then
        result PASS "cargo fmt + check (workspace), clippy + test (pack, registry)"
    else
        result FAIL "cargo checks" "fix the first error above (cargo fmt --all fixes formatting)"
    fi
else
    result SKIP "cargo checks" "needs Rust and cc (see above)"
fi

# ------------------------------------------------------------------ summary
section "Summary"
failed=0
for r in "${RESULTS[@]}"; do
    IFS='|' read -r status step fix <<<"$r"
    case "$status" in PASS) c=32 ;; FAIL) c=31; failed=$((failed + 1)) ;; *) c=33 ;; esac
    printf '  \033[%sm%s\033[0m  %s\n' "$c" "$status" "$step"
    [[ "$status" != PASS && -n "$fix" ]] && echo "        fix: $fix"
done
echo
if (( failed == 0 )); then
    printf '\033[32mSetup OK.\033[0m\n'
    exit 0
fi
printf '\033[31m%d step(s) failed. Fix them and re-run (safe to repeat).\033[0m\n' "$failed"
exit 1

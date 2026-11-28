<#
.SYNOPSIS
    One-command setup and verification for XRender on Windows.

.DESCRIPTION
    Installs what is missing, then verifies everything and prints a PASS/FAIL
    summary with a fix for each failure. Safe to re-run: every step checks
    first and skips what is already in place.

      1. Prerequisites via winget: Git, VS 2022 Build Tools (C++ workload),
         rustup (+ the toolchain pinned in rust-toolchain.toml), Python 3.12.
      2. .venv (Python 3.12), pip, torch from training\requirements-torch.txt,
         then training\requirements.txt.
      3. Verify: training\gpu_check.py, pytest, scripts\check.ps1.

    It never elevates by itself. Build Tools need an Administrator shell; if
    this one is not elevated, that step fails with the command to run.
    Nothing is written outside the repo except what winget/rustup install.

    Works in Windows PowerShell 5.1 and PowerShell 7. On a clean machine,
    script execution is blocked by default, so start it like this:
        powershell -ExecutionPolicy Bypass -File scripts\setup.ps1

.PARAMETER SkipTorch
    Do not install or reinstall torch (it is a ~3 GB download).

.PARAMETER CheckOnly
    Verify only. Installs nothing (no winget, no venv, no pip).
#>
[CmdletBinding()]
param(
    [switch]$SkipTorch,
    [switch]$CheckOnly
)

# Native tools write progress to stderr. In PS 5.1 "Stop" turns that into
# exceptions, so use Continue and check $LASTEXITCODE explicitly instead.
$ErrorActionPreference = 'Continue'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$VenvPython = Join-Path $Root '.venv\Scripts\python.exe'
$TorchFile = Join-Path $Root 'training\requirements-torch.txt'
$VsWhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$Elevated = 'Open PowerShell as Administrator, cd to the repo, and run: powershell -ExecutionPolicy Bypass -File scripts\setup.ps1'

$Results = New-Object System.Collections.Generic.List[object]

function Add-Result([string]$Step, [string]$Status, [string]$Fix = '') {
    $Results.Add([pscustomobject]@{ Step = $Step; Status = $Status; Fix = $Fix })
    $color = @{ PASS = 'Green'; FAIL = 'Red'; SKIP = 'Yellow' }[$Status]
    Write-Host ("[{0}] {1}" -f $Status, $Step) -ForegroundColor $color
    if ($Fix -and $Status -ne 'PASS') { Write-Host "       fix: $Fix" }
}

function Write-Section([string]$Text) {
    Write-Host ''
    Write-Host "== $Text" -ForegroundColor Cyan
}

function Test-Command([string]$Name) {
    return [bool](Get-Command $Name -ErrorAction SilentlyContinue)
}

function Test-IsAdmin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    return (New-Object Security.Principal.WindowsPrincipal $id).IsInRole(
        [Security.Principal.WindowsBuiltInRole]::Administrator)
}

# winget/rustup change PATH in the registry; pick that up in this session.
function Update-SessionPath {
    $machine = [Environment]::GetEnvironmentVariable('Path', 'Machine')
    $user = [Environment]::GetEnvironmentVariable('Path', 'User')
    $env:Path = "$machine;$user"
}

function Test-BuildTools {
    if (-not (Test-Path $VsWhere)) { return $false }
    $path = & $VsWhere -latest -products * `
        -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    return [bool]$path
}

function Get-Py312 {
    # Returns the path of a Python 3.12 interpreter, or $null.
    if (-not (Test-Command 'py')) { return $null }
    $exe = & py -3.12 -c 'import sys; print(sys.executable)' 2>$null
    if ($LASTEXITCODE -eq 0 -and $exe) { return "$exe".Trim() }
    return $null
}

function Install-WithWinget([string]$Id, [string[]]$Extra = @()) {
    # IDs checked against microsoft/winget-pkgs. --exact avoids fuzzy matches.
    $wingetArgs = @('install', '--id', $Id, '--exact', '--source', 'winget',
        '--accept-package-agreements', '--accept-source-agreements') + $Extra
    Write-Host "winget $($wingetArgs -join ' ')"
    & winget @wingetArgs
    Update-SessionPath
}

# Reads "--index-url ..." and "torch==X" from training\requirements-torch.txt.
function Get-TorchPin {
    $text = Get-Content $TorchFile
    $url = ($text | Select-String '^--index-url\s+(\S+)').Matches[0].Groups[1].Value
    $ver = ($text | Select-String '^torch==(\S+)').Matches[0].Groups[1].Value
    $tag = ($url.TrimEnd('/') -split '/')[-1]          # e.g. cu132
    return [pscustomobject]@{ Version = $ver; Tag = $tag; Expected = "$ver+$tag" }
}

function Get-VenvTorch {
    if (-not (Test-Path $VenvPython)) { return $null }
    $v = & $VenvPython -c 'import torch; print(torch.__version__)' 2>$null
    if ($LASTEXITCODE -eq 0) { return "$v".Trim() }
    return $null
}

Write-Host "XRender setup  (repo: $Root)"
if ($CheckOnly) { Write-Host 'Mode: -CheckOnly (installs nothing)' }
if ($SkipTorch) { Write-Host 'Mode: -SkipTorch' }

# ---------------------------------------------------------------- 1. tools
Write-Section 'Prerequisites'

$needWinget = -not $CheckOnly -and (
    -not (Test-Command 'git') -or -not (Test-BuildTools) -or
    -not (Test-Command 'rustup') -or -not (Get-Py312))
$haveWinget = Test-Command 'winget'
if ($needWinget -and -not $haveWinget) {
    Add-Result 'winget' 'FAIL' 'Install "App Installer" from the Microsoft Store, then re-run.'
}
$canInstall = $needWinget -and $haveWinget

# Git
if (-not (Test-Command 'git') -and $canInstall) { Install-WithWinget 'Git.Git' }
if (Test-Command 'git') {
    Add-Result "Git ($((git --version) -replace 'git version ',''))" 'PASS'
} else {
    Add-Result 'Git' 'FAIL' 'winget install --id Git.Git --exact'
}

# Visual Studio 2022 Build Tools, C++ workload (Rust's MSVC linker + Windows SDK).
# Any VS 2022 edition with the C++ tools counts.
$vsCmd = 'winget install --id Microsoft.VisualStudio.2022.BuildTools --exact --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"'
if (-not (Test-BuildTools) -and $canInstall) {
    if (Test-IsAdmin) {
        Write-Host 'Installing VS 2022 Build Tools (C++). This takes a while...'
        Install-WithWinget 'Microsoft.VisualStudio.2022.BuildTools' @('--override',
            '--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended')
    } else {
        Write-Host 'VS Build Tools need admin rights, and this shell is not elevated. Not installing.'
    }
}
if (Test-BuildTools) {
    Add-Result 'VS 2022 Build Tools (C++ workload)' 'PASS'
} elseif ($CheckOnly -or (Test-IsAdmin)) {
    Add-Result 'VS 2022 Build Tools (C++ workload)' 'FAIL' "In an Administrator PowerShell: $vsCmd"
} else {
    Add-Result 'VS 2022 Build Tools (C++ workload)' 'FAIL' $Elevated
}

# Rust. Installed only once Build Tools exist: without them rustup-init wants
# to set up Visual Studio itself, and cargo could not link anyway.
$toolchain = ((Get-Content (Join-Path $Root 'rust-toolchain.toml')) |
    Select-String '^channel\s*=\s*"([^"]+)"').Matches[0].Groups[1].Value
if (-not (Test-Command 'rustup') -and $canInstall -and (Test-BuildTools)) {
    Install-WithWinget 'Rustlang.Rustup'
    $cargoBin = Join-Path $env:USERPROFILE '.cargo\bin'
    if ((Test-Path $cargoBin) -and ($env:Path -notlike "*$cargoBin*")) { $env:Path += ";$cargoBin" }
}
if (Test-Command 'rustup') {
    $installed = (& rustup toolchain list 2>$null) -match "^$([regex]::Escape($toolchain))-"
    if (-not $installed -and -not $CheckOnly) {
        # No argument: installs the toolchain + components from rust-toolchain.toml.
        & rustup toolchain install
        $installed = (& rustup toolchain list 2>$null) -match "^$([regex]::Escape($toolchain))-"
    }
    if ($installed) {
        Add-Result "Rust toolchain $toolchain" 'PASS'
    } else {
        Add-Result "Rust toolchain $toolchain" 'FAIL' 'In the repo root: rustup toolchain install'
    }
} elseif (-not (Test-BuildTools)) {
    Add-Result 'Rust (rustup)' 'SKIP' 'Install VS Build Tools first (see above), then re-run.'
} else {
    Add-Result 'Rust (rustup)' 'FAIL' 'winget install --id Rustlang.Rustup --exact, then open a new shell'
}

# Python 3.12 (per-user install: no admin needed).
if (-not (Get-Py312) -and $canInstall) { Install-WithWinget 'Python.Python.3.12' @('--scope', 'user') }
$py312 = Get-Py312
if ($py312) {
    Add-Result "Python 3.12 ($py312)" 'PASS'
} else {
    Add-Result 'Python 3.12' 'FAIL' 'winget install --id Python.Python.3.12 --exact --scope user, then open a new shell'
}

# ---------------------------------------------------------------- 2. venv
Write-Section 'Python environment (.venv)'

$VenvDir = Join-Path $Root '.venv'
if (-not (Test-Path $VenvDir) -and -not $CheckOnly -and $py312) {
    & py -3.12 -m venv $VenvDir
}
$venvOk = $false
if (Test-Path $VenvPython) {
    # No double quotes inside the -c code: PS 5.1 mangles them for native exes.
    $venvVer = "$(& $VenvPython -c 'import platform; print(platform.python_version())')".Trim()
    if ($venvVer -like '3.12.*') {
        $venvOk = $true
        Add-Result '.venv uses Python 3.12' 'PASS'
    } else {
        # Never delete the user's venv automatically.
        Add-Result ".venv uses Python 3.12 (found $venvVer)" 'FAIL' 'Delete the .venv folder and re-run.'
    }
} elseif (Test-Path $VenvDir) {
    Add-Result '.venv is broken (no .venv\Scripts\python.exe)' 'FAIL' 'Delete the .venv folder and re-run.'
} else {
    Add-Result '.venv exists' 'FAIL' 'py -3.12 -m venv .venv   (or re-run without -CheckOnly)'
}

if ($venvOk -and -not $CheckOnly) {
    & $VenvPython -m pip install --upgrade pip --disable-pip-version-check -q
}

# torch: the exact version AND build (e.g. 2.15.0+cu132). A CPU build of the
# same version also satisfies "torch==2.15.0", so compare the full string.
$pin = Get-TorchPin
$torch = Get-VenvTorch
if ($SkipTorch) {
    if ($torch) { Add-Result "torch ($torch, not checked: -SkipTorch)" 'SKIP' }
    else { Add-Result 'torch (not installed, -SkipTorch)' 'SKIP' 'Re-run without -SkipTorch.' }
} elseif ($venvOk) {
    if ($torch -ne $pin.Expected -and -not $CheckOnly) {
        if ($torch) {
            Write-Host "Replacing torch $torch with $($pin.Expected)"
            & $VenvPython -m pip uninstall -y torch
        }
        & $VenvPython -m pip install -r $TorchFile --disable-pip-version-check
        $torch = Get-VenvTorch
    }
    if ($torch -eq $pin.Expected) {
        Add-Result "torch $torch" 'PASS'
    } else {
        $found = if ($torch) { $torch } else { 'none' }
        Add-Result "torch $($pin.Expected) (found $found)" 'FAIL' `
            '.venv\Scripts\python -m pip install --force-reinstall -r training\requirements-torch.txt'
    }
}

if ($venvOk) {
    if (-not $CheckOnly) {
        & $VenvPython -m pip install -r (Join-Path $Root 'training\requirements.txt') --disable-pip-version-check -q
    }
    & $VenvPython -c 'import numpy, pytest' 2>$null
    if ($LASTEXITCODE -eq 0) {
        Add-Result 'training\requirements.txt' 'PASS'
    } else {
        Add-Result 'training\requirements.txt' 'FAIL' '.venv\Scripts\python -m pip install -r training\requirements.txt'
    }
}

# ---------------------------------------------------------------- 3. verify
Write-Section 'Verify'

if ($venvOk -and (Get-VenvTorch)) {
    & $VenvPython (Join-Path $Root 'training\gpu_check.py')
    if ($LASTEXITCODE -eq 0) {
        Add-Result 'gpu_check.py (CUDA works)' 'PASS'
    } else {
        Add-Result 'gpu_check.py (CUDA works)' 'FAIL' `
            'Update the NVIDIA driver (>= 580 for CUDA 13.x; nvidia-smi shows it), or reinstall torch (see torch fix).'
    }

    Push-Location (Join-Path $Root 'training')
    & $VenvPython -m pytest -q
    $code = $LASTEXITCODE
    Pop-Location
    if ($code -eq 0) { Add-Result 'training tests (pytest)' 'PASS' }
    else { Add-Result 'training tests (pytest)' 'FAIL' 'cd training; ..\.venv\Scripts\python -m pytest   (read the first failure)' }
} else {
    Add-Result 'gpu_check.py + pytest' 'SKIP' 'Needs .venv with torch (see above).'
}

if ((Test-Command 'cargo') -and (Test-BuildTools)) {
    & (Join-Path $PSScriptRoot 'check.ps1')
    if ($LASTEXITCODE -eq 0) {
        Add-Result 'scripts\check.ps1 (fmt, clippy, tests)' 'PASS'
    } else {
        Add-Result 'scripts\check.ps1 (fmt, clippy, tests)' 'FAIL' `
            'Run .\scripts\check.ps1 and fix the first error (cargo fmt --all fixes formatting).'
    }
    Set-Location $Root
} else {
    Add-Result 'scripts\check.ps1' 'SKIP' 'Needs Rust + Build Tools (see above). Open a new shell if they were just installed.'
}

# ---------------------------------------------------------------- summary
Write-Section 'Summary'
foreach ($r in $Results) {
    $color = @{ PASS = 'Green'; FAIL = 'Red'; SKIP = 'Yellow' }[$r.Status]
    Write-Host ("  {0}  {1}" -f $r.Status, $r.Step) -ForegroundColor $color
    if ($r.Fix -and $r.Status -ne 'PASS') { Write-Host "        fix: $($r.Fix)" }
}
$failed = @($Results | Where-Object { $_.Status -eq 'FAIL' }).Count
Write-Host ''
if ($failed -eq 0) {
    Write-Host 'Setup OK.' -ForegroundColor Green
    exit 0
}
Write-Host "$failed step(s) failed. Fix them and re-run (safe to repeat)." -ForegroundColor Red
exit 1

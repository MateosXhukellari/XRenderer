# Builds XRender and puts everything it needs in one folder, dist\XRender:
#   XRender.exe           the app: double-click this one
#   xrender-runtime.exe   the upscaler the app starts
#   packs\                the model packs found in this repo's packs\
# The folder can be moved anywhere; keep its files together. It is
# gitignored: model packs never go into git.
#
#   .\scripts\package.ps1              build, then package
#   .\scripts\package.ps1 -SkipBuild   package the last release build
param([switch]$SkipBuild)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$release = Join-Path $root "target\release"
$dist = Join-Path $root "dist\XRender"

# Windows locks a running exe, so neither the build nor the copy could
# replace it. Only programs from these two folders matter.
$open = Get-Process XRender, xrender-gui, xrender-runtime -ErrorAction SilentlyContinue |
    Where-Object { $_.Path -and (($_.Path -like "$dist\*") -or (-not $SkipBuild -and $_.Path -like "$release\*")) }
if ($open) {
    Write-Host "XRender is running. Press Stop, close the app, then run this again." -ForegroundColor Yellow
    exit 1
}

if (-not $SkipBuild) {
    cargo build --manifest-path (Join-Path $root "Cargo.toml") --locked --release -p xrender-runtime -p xrender-gui
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}

New-Item -ItemType Directory -Force (Join-Path $dist "packs") | Out-Null
Copy-Item (Join-Path $release "xrender-gui.exe") (Join-Path $dist "XRender.exe") -Force
Copy-Item (Join-Path $release "xrender-runtime.exe") $dist -Force
Get-ChildItem (Join-Path $root "packs") -Directory |
    Where-Object { Test-Path (Join-Path $_.FullName "manifest.json") } |
    Copy-Item -Destination (Join-Path $dist "packs") -Recurse -Force

Write-Host "Ready: $dist\XRender.exe" -ForegroundColor Green

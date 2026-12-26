# Builds XRender and puts everything it needs in one folder, dist\XRender:
#   XRender.exe           the app: double-click this one
#   xrender-runtime.exe   the upscaler the app starts
#   packs\                the model packs found in this repo's packs\
# The folder can be moved anywhere; keep its files together. It is
# gitignored: model packs never go into git.
#
#   .\scripts\package.ps1              build, then package
#   .\scripts\package.ps1 -SkipBuild   package the last release build
#   .\scripts\package.ps1 -Zip         also make a zip for testers (#25):
#                                      start page, user guide and
#                                      licenses, no model packs
param([switch]$SkipBuild, [switch]$Zip)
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
    $manifest = Join-Path $root "Cargo.toml"
    # crt-static: the C runtime goes into the exe. A clean Windows doesn't
    # have vcruntime140.dll. (Tauri does the same for the settings app.)
    cargo rustc --manifest-path $manifest --locked --release -p xrender-runtime --bin xrender-runtime -- -C target-feature=+crt-static
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    cargo build --manifest-path $manifest --locked --release -p xrender-gui
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
foreach ($exe in "xrender-gui.exe", "xrender-runtime.exe") {
    $bytes = [IO.File]::ReadAllBytes((Join-Path $release $exe))
    if ([Text.Encoding]::ASCII.GetString($bytes) -match "(?i)vcruntime140\w*\.dll") {
        Write-Host "$exe needs $($Matches[0]), which a clean Windows doesn't have. Run this without -SkipBuild." -ForegroundColor Red
        exit 1
    }
}

New-Item -ItemType Directory -Force (Join-Path $dist "packs") | Out-Null
Copy-Item (Join-Path $release "xrender-gui.exe") (Join-Path $dist "XRender.exe") -Force
Copy-Item (Join-Path $release "xrender-runtime.exe") $dist -Force
Get-ChildItem (Join-Path $root "packs") -Directory |
    Where-Object { Test-Path (Join-Path $_.FullName "manifest.json") } |
    Copy-Item -Destination (Join-Path $dist "packs") -Recurse -Force

Write-Host "Ready: $dist\XRender.exe" -ForegroundColor Green

if (-not $Zip) { exit 0 }

# The zip is made from its own folder, so nothing else from dist gets in.
# No model packs: docs/DECISIONS.md keeps them private. FSR 1 needs none.
$version = [regex]::Match((Get-Content (Join-Path $root "Cargo.toml") -Raw), '(?m)^version = "([^"]+)"').Groups[1].Value
$staging = Join-Path $root "dist\zip\XRender"
$zipFile = Join-Path $root "dist\XRender-$version-win64.zip"
if (Test-Path $staging) { Remove-Item $staging -Recurse -Force }
New-Item -ItemType Directory -Force $staging | Out-Null
Copy-Item (Join-Path $dist "XRender.exe"), (Join-Path $dist "xrender-runtime.exe") $staging
Copy-Item (Join-Path $root "LICENSE-MIT"), (Join-Path $root "LICENSE-APACHE") $staging
Copy-Item (Join-Path $root "docs\USER_GUIDE.md") (Join-Path $staging "README.md")
Copy-Item (Join-Path $root "docs\START_HERE.txt") (Join-Path $staging "START-HERE.txt")

# Licenses: AMD's notice from the shader, then every crate in the two programs.
$utf8 = New-Object Text.UTF8Encoding $false
$text = New-Object Text.StringBuilder
$line = "=" * 78
[void]$text.AppendLine("XRender contains the components below, each under its own license.")
[void]$text.AppendLine("Rust's standard library is in RUST-LIBRARY-LICENSES.html.`n`n$line`nAMD FidelityFX Super Resolution 1 (MIT)`n$line")
foreach ($l in [IO.File]::ReadAllLines((Join-Path $root "shaders\fsr_common.hlsli"))) {
    if (-not $l.StartsWith("//")) { break }
    [void]$text.AppendLine($l.Substring(2).Trim())
}
$tree = cargo tree --manifest-path (Join-Path $root "Cargo.toml") --locked -p xrender-gui -p xrender-runtime -e normal --target x86_64-pc-windows-msvc --prefix none --no-dedupe --format "{p}|{l}|{r}"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$cargoHome = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $env:USERPROFILE ".cargo" }
$crates = $tree | Where-Object { $_ -and $_ -notmatch "^xrender-" } | Sort-Object -Unique
foreach ($crate in $crates) {
    $package, $license, $repo = $crate -split "\|"
    $name, $number = ($package -split " ")[0, 1]
    $number = $number.TrimStart("v")
    $source = Get-Item (Join-Path $cargoHome "registry\src\*\$name-$number") | Select-Object -First 1
    if (-not $source) { Write-Host "No source found for $name $number" -ForegroundColor Red; exit 1 }
    [void]$text.AppendLine("`n$line`n$name $number ($license)`nSource: https://crates.io/crates/$name/$number $repo`n$line")
    $files = Get-ChildItem $source.FullName -File | Where-Object { $_.Name -match "^(LICEN[CS]E|COPYING|NOTICE|UNLICENSE)" }
    foreach ($f in $files) { [void]$text.AppendLine([IO.File]::ReadAllText($f.FullName)) }
    if (-not $files) { [void]$text.AppendLine("(The package has no license file; see its source.)") }
}
[IO.File]::WriteAllText((Join-Path $staging "THIRD-PARTY-LICENSES.txt"), ($text.ToString() -replace "`r?`n", "`r`n"), $utf8)
Copy-Item (Join-Path (rustc --print sysroot) "share\doc\rust\COPYRIGHT-library.html") (Join-Path $staging "RUST-LIBRARY-LICENSES.html")

Compress-Archive -Path $staging -DestinationPath $zipFile -Force
Write-Host "Zip for testers: $zipFile ($(@($crates).Count) crates listed)" -ForegroundColor Green

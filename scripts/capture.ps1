# Starts a capture session with the usual settings, so you don't have to
# type the long command. Run it from the repo root through the short
# wrapper:
#
#   .\capture                      # Phantom Blade Zero, scenes named "scene"
#   .\capture forest               # scenes named forest (0001-forest, ...)
#   .\capture forest -Note "rainy forest path"
#   .\capture -Game sekiro ashina
#
# In the game: F9 at the low resolution, switch to 1920x1080, F9 again.
# Phantom Blade Zero: 1280x720 -> 1920x1080 (1.5x; the game has nothing
# below 720p). Sekiro: 960x540 -> 1920x1080 (2x). The scene is
# saved and numbered automatically. The full guide is in docs/DATASET.md.
# Output goes to data\<game>\ and the log to data\capture-session.log (both
# gitignored: game frames are never committed).
param(
    # Short scene name. Scenes are numbered automatically.
    [Parameter(Position = 0)]
    [string]$Slug = "scene",
    # Which game: its data folder name, window title and default settings.
    [ValidateSet("phantom-blade-zero", "sekiro")]
    [string]$Game = "phantom-blade-zero",
    # Graphics settings used for both shots (saved in scene.json).
    [string]$Settings = "",
    # What the scenes show (saved in scene.json).
    [string]$Note = "",
    # Override the window title (or part of it) if the default doesn't match.
    [string]$Window = ""
)
$ErrorActionPreference = "Stop"
$repo = Resolve-Path (Join-Path $PSScriptRoot "..")

# Defaults per game. The window title only needs to contain this text.
$games = @{
    "phantom-blade-zero" = @{ Window = "Phantom Blade"; LrSize = "1280x720"; Scale = "1.5"; Settings = "Low preset, motion blur off, HUD off" }
    "sekiro"             = @{ Window = "Sekiro"; LrSize = "960x540"; Scale = "2"; Settings = "High, motion blur off" }
}
$g = $games[$Game]
if (-not $Window) { $Window = $g.Window }
if (-not $Settings) { $Settings = $g.Settings }

$python = Join-Path $repo ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "No .venv found. Run scripts\setup.ps1 first." -ForegroundColor Red
    exit 1
}

# A game that runs as administrator (Sekiro does) ignores hotkeys from
# normal programs, so F9 would do nothing. Warn instead of failing silently.
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) {
    Write-Host "Note: this PowerShell is not running as administrator. If the game runs" -ForegroundColor Yellow
    Write-Host "as administrator, F9 won't reach the capture tool. Use an admin PowerShell then." -ForegroundColor Yellow
}

$data = Join-Path $repo "data"
New-Item -ItemType Directory -Force (Join-Path $data $Game) | Out-Null
$log = Join-Path $data "capture-session.log"

Write-Host "Capturing $Game (window '$Window'), scenes named '$Slug', $($g.LrSize) -> 1920x1080. Settings: $Settings" -ForegroundColor Green
# -u: print each line immediately, so the log and the screen stay live.
$argv = @("-u", "-m", "xrender_train.capture",
    "--out", (Join-Path $data $Game), "--game", $Game, "--window", $Window,
    "--slug", $Slug, "--lr-size", $g.LrSize, "--scale", $g.Scale, "--settings", $Settings)
# Windows PowerShell drops empty arguments, which would leave --note with
# no value. Only pass it when there is one.
if ($Note) { $argv += @("--note", $Note) }

Push-Location (Join-Path $repo "training")
try {
    # Python's progress goes to stderr. With "Stop", PowerShell 5.1 would
    # treat each of those lines as an error and abort.
    $ErrorActionPreference = "Continue"
    & $python @argv 2>&1 | ForEach-Object { "$_" } | Tee-Object -Append -FilePath $log
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $code

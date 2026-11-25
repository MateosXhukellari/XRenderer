# Runs the same checks as CI: format, lint (warnings = errors), tests.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
cargo fmt --all -- --check;                              if ($LASTEXITCODE) { exit $LASTEXITCODE }
cargo clippy --workspace --all-targets -- -D warnings;   if ($LASTEXITCODE) { exit $LASTEXITCODE }
cargo test --workspace;                                  if ($LASTEXITCODE) { exit $LASTEXITCODE }
Write-Host "All checks passed." -ForegroundColor Green

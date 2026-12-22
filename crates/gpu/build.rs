//! Compiles the HLSL compute shaders in `shaders/` with FXC (Shader Model
//! 5.0, the newest D3D11 runs; docs/DECISIONS.md, 2026-12-08) into `OUT_DIR/<name>.cso`,
//! which the crate embeds with `include_bytes!`. A shader that fails to
//! compile fails the build, with FXC's error message.
//!
//! FXC ships with the Windows SDK. It is found under
//! `C:\Program Files (x86)\Windows Kits\10\bin\<newest version>\x64\`, or at
//! the path in the `XRENDER_FXC` environment variable.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// (file in shaders/, entry point, profile)
const SHADERS: &[(&str, &str, &str)] = &[
    ("bicubic", "main", "cs_5_0"),
    ("conv", "main", "cs_5_0"),
    ("compose", "main", "cs_5_0"),
    ("edge_probe", "main", "cs_5_0"),
    ("cursor", "main", "cs_5_0"),
    ("blend", "main", "cs_5_0"),
    ("fg_luma", "main", "cs_5_0"),
    ("fg_down", "main", "cs_5_0"),
    ("fg_global", "main", "cs_5_0"),
    ("fg_pick", "main", "cs_5_0"),
    ("fg_search_wide", "main", "cs_5_0"),
    ("fg_search_narrow", "main", "cs_5_0"),
    ("fg_median", "main", "cs_5_0"),
    ("fg_warp", "main", "cs_5_0"),
    ("fg_repeat", "main", "cs_5_0"),
    ("fsr_easu", "main", "cs_5_0"),
    ("fsr_rcas", "main", "cs_5_0"),
];
/// Files the shaders `#include`; a change rebuilds them all.
const INCLUDES: &[&str] = &[
    "bicubic_common.hlsli",
    "conv_common.hlsli",
    "fg_common.hlsli",
    "fsr_common.hlsli",
];
fn main() {
    println!("cargo:rerun-if-env-changed=XRENDER_FXC");
    // Off Windows the crate compiles to nothing, so there is nothing to build.
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let shaders = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders");
    let out = PathBuf::from(env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
    let fxc = find_fxc().unwrap_or_else(|| {
        panic!(
            "fxc.exe not found. Install the Windows SDK, or set XRENDER_FXC to the path of fxc.exe"
        )
    });
    for inc in INCLUDES {
        println!("cargo:rerun-if-changed={}", shaders.join(inc).display());
    }
    for (name, entry, profile) in SHADERS {
        let src = shaders.join(format!("{name}.hlsl"));
        println!("cargo:rerun-if-changed={}", src.display());
        compile(
            &fxc,
            &src,
            entry,
            profile,
            &[],
            &out.join(format!("{name}.cso")),
        );
    }
}

/// Runs FXC once; a failure fails the build with FXC's message.
fn compile(fxc: &Path, src: &Path, entry: &str, profile: &str, defines: &[String], dst: &Path) {
    let mut cmd = Command::new(fxc);
    for d in defines {
        cmd.args(["/D", d]);
    }
    let result = cmd
        .args(["/nologo", "/O3", "/WX", "/T", profile, "/E", entry, "/Fo"])
        .arg(dst)
        .arg(src)
        .output()
        .unwrap_or_else(|e| panic!("could not run {}: {e}", fxc.display()));
    if !result.status.success() {
        panic!(
            "fxc failed on {} {defines:?}:\n{}{}",
            src.display(),
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
    }
}

fn find_fxc() -> Option<PathBuf> {
    if let Some(p) = env::var_os("XRENDER_FXC") {
        return Some(PathBuf::from(p));
    }
    let bin = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
    let mut versions: Vec<PathBuf> = std::fs::read_dir(bin)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.join(r"x64\fxc.exe").is_file())
        .collect();
    // Folder names are versions like 10.0.26100.0; compare them as numbers.
    versions.sort_by_key(|p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .map(|n| {
                n.split('.')
                    .map(|x| x.parse::<u32>().unwrap_or(0))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default()
    });
    versions.pop().map(|p| p.join(r"x64\fxc.exe"))
}

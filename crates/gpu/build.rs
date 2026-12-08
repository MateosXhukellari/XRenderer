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
];
/// Files the shaders `#include`; a change rebuilds them all.
const INCLUDES: &[&str] = &["bicubic_common.hlsli", "conv_common.hlsli"];
/// conv_fixed.hlsl variants (#67): (input channels, output channels / 4,
/// rounded up). A layer of another shape uses the generic conv.hlsl.
/// Each variant takes FXC up to about a minute (every loop is unrolled),
/// so they compile in parallel; keep the list to shapes packs use.
const CONV_FIXED: &[(u32, u32)] = &[
    // golden test packs (crates/gpu/tests/golden): 8 channels
    (3, 2),
    (12, 2),
    (8, 2),
    (8, 3),
    (8, 7),
    // 1.5x block 32x3 (DECISIONS #1)
    (12, 8),
    (32, 8),
    (32, 7),
];
/// A constant buffer holds at most 4096 float4s.
const MAX_CB_FLOAT4S: u32 = 4096;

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

    // conv_fixed variants, in parallel, plus a table for network.rs.
    let src = shaders.join("conv_fixed.hlsl");
    println!("cargo:rerun-if-changed={}", src.display());
    let mut table = String::from(
        "/// (input channels, output channels / 4, compiled conv_fixed.hlsl)\n\
         pub(crate) const CONV_FIXED: &[(u32, u32, &[u8])] = &[\n",
    );
    std::thread::scope(|s| {
        for &(ic, oc4) in CONV_FIXED {
            assert!(
                (ic * 9 + 1) * oc4 <= MAX_CB_FLOAT4S,
                "conv_fixed {ic}x{oc4}: weights don't fit a constant buffer"
            );
            let dst = out.join(format!("conv_fixed_{ic}_{oc4}.cso"));
            table.push_str(&format!(
                "    ({ic}, {oc4}, include_bytes!({:?})),\n",
                dst.display().to_string()
            ));
            let (fxc, src) = (&fxc, &src);
            s.spawn(move || {
                let defines = [format!("IN_CH={ic}"), format!("OC4={oc4}")];
                compile(fxc, src, "main", "cs_5_0", &defines, &dst);
            });
        }
    });
    table.push_str("];\n");
    std::fs::write(out.join("conv_fixed.rs"), table).expect("write conv_fixed.rs");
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

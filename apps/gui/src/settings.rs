//! What the player picked, and the runtime arguments it stands for.

use std::path::Path;

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Exact title of the game's window.
    pub window: String,
    /// Folder name under `packs/`; None upscales with bicubic or FSR.
    pub pack: Option<String>,
    /// FSR 1 instead of bicubic (#122); with a pack, its fallback.
    pub fsr: bool,
    /// FSR's sharpening in stops (0 = strongest); None = off.
    pub sharpness: Option<f32>,
    pub compare: bool,
    pub framegen: bool,
    /// Even motion for one refresh more latency (#109).
    pub steady: bool,
    /// Output in a normal window instead of over the game.
    pub windowed: bool,
    pub scale: f32,
    pub border: bool,
    pub cursor: bool,
}

impl Default for Settings {
    /// The runtime's own defaults, but no game yet.
    fn default() -> Self {
        Self {
            window: String::new(),
            pack: None,
            fsr: false,
            sharpness: Some(0.2),
            compare: false,
            framegen: false,
            steady: false,
            windowed: false,
            scale: 1.5,
            border: true,
            cursor: true,
        }
    }
}

impl Settings {
    /// The command line for `xrender-runtime`.
    pub fn args(&self, packs: &Path) -> Vec<String> {
        let mut args = vec!["--window".to_string(), self.window.clone()];
        if let Some(pack) = &self.pack {
            args.push("--pack".into());
            args.push(packs.join(pack).to_string_lossy().into_owned());
        }
        if self.fsr {
            args.push("--fsr".into());
            args.push("--sharpness".into());
            args.push(self.sharpness.map_or("off".into(), |s| s.to_string()));
        }
        if self.compare && (self.pack.is_some() || self.fsr) {
            args.push("--compare".into());
        }
        if self.framegen {
            args.push("--framegen".into());
            if self.steady {
                args.push("--steady".into());
            }
        }
        if self.windowed {
            args.extend([
                "--windowed".into(),
                "--scale".into(),
                self.scale.to_string(),
            ]);
        }
        if !self.border {
            args.push("--no-border".into());
        }
        if !self.cursor {
            args.push("--no-cursor".into());
        }
        args
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_add_only_the_window() {
        let s = Settings {
            window: "MONSTER HUNTER: WORLD(421810)".into(),
            ..Default::default()
        };
        assert_eq!(
            s.args(Path::new("packs")),
            ["--window", "MONSTER HUNTER: WORLD(421810)"]
        );
    }

    #[test]
    fn every_option() {
        let s = Settings {
            window: "Game".into(),
            pack: Some("m".into()),
            fsr: true,
            sharpness: None,
            compare: true,
            framegen: true,
            steady: true,
            windowed: true,
            scale: 2.0,
            border: false,
            cursor: false,
        };
        let pack = Path::new("packs").join("m");
        assert_eq!(
            s.args(Path::new("packs")),
            [
                "--window",
                "Game",
                "--pack",
                pack.to_str().unwrap(),
                "--fsr",
                "--sharpness",
                "off",
                "--compare",
                "--framegen",
                "--steady",
                "--windowed",
                "--scale",
                "2",
                "--no-border",
                "--no-cursor"
            ]
        );
    }

    #[test]
    fn steady_needs_framegen() {
        // The runtime refuses --steady without frame generation.
        let s = Settings {
            window: "Game".into(),
            steady: true,
            ..Default::default()
        };
        assert!(!s.args(Path::new("packs")).contains(&"--steady".into()));
    }

    #[test]
    fn fsr_with_its_sharpness() {
        let s = Settings {
            window: "Game".into(),
            fsr: true,
            compare: true,
            ..Default::default()
        };
        assert_eq!(
            s.args(Path::new("packs")),
            [
                "--window",
                "Game",
                "--fsr",
                "--sharpness",
                "0.2",
                "--compare"
            ]
        );
    }

    #[test]
    fn compare_needs_a_pack() {
        // The runtime refuses --compare without --pack or --fsr.
        let s = Settings {
            window: "Game".into(),
            compare: true,
            ..Default::default()
        };
        assert!(!s.args(Path::new("packs")).contains(&"--compare".into()));
    }

    #[test]
    fn old_or_partial_files_still_load() {
        let s: Settings = serde_json::from_str(r#"{"window":"G","gone":1}"#).unwrap();
        assert_eq!(s.window, "G");
        assert!(s.border);
        assert!(!s.fsr);
        assert_eq!(s.sharpness, Some(0.2), "missing = the default, not off");
    }
}

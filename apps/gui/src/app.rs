//! The window's commands: list games and packs, start, stop, status.

use std::fs::File;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use serde::Serialize;
use tauri::{Manager, State};

use crate::log::{LogTail, Stats};
use crate::settings::Settings;

/// Run a console program without opening a console window.
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
/// How often to ask whether a runtime this app didn't start is running.
const CHECK_EVERY: Duration = Duration::from_secs(2);
/// The runtime prints stats every second: older than this and the log
/// isn't from the runtime that is running now.
const LOG_FRESH: Duration = Duration::from_secs(4);

struct App {
    /// `xrender-runtime.exe`, next to this exe.
    runtime: PathBuf,
    packs: PathBuf,
    settings: PathBuf,
    log: PathBuf,
    state: Mutex<Running>,
}

#[derive(Default)]
struct Running {
    /// The runtime this app started. It keeps running if the app closes.
    child: Option<Child>,
    /// A runtime started elsewhere: a terminal, or this app before it was
    /// closed and opened again.
    other: bool,
    checked: Option<Instant>,
    tail: LogTail,
    /// When the log last grew. The first read of an old log doesn't count.
    grew: Option<Instant>,
    read_once: bool,
    error: Option<String>,
}

#[derive(Serialize)]
struct Status {
    running: bool,
    away: bool,
    stats: Option<Stats>,
    lines: Vec<String>,
    error: Option<String>,
}

#[derive(Serialize)]
struct Choices {
    windows: Vec<String>,
    packs: Vec<String>,
}

impl App {
    fn state(&self) -> MutexGuard<'_, Running> {
        // A panic in another command leaves plain data behind: still usable.
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Runs the runtime for a quick question (`--stop`, `--status`, ...).
    fn ask(&self, arg: &str) -> Result<Output, String> {
        Command::new(&self.runtime)
            .arg(arg)
            .stdin(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .output()
            .map_err(|e| format!("can't run {}: {e}", self.runtime.display()))
    }

    fn is_running_elsewhere(&self) -> bool {
        self.ask("--status").is_ok_and(|o| o.status.success())
    }
}

// `async` on the commands: run off the window's thread, so the page never
// freezes while they wait for a process or a file.

#[tauri::command(async)]
fn choices(app: State<App>) -> Result<Choices, String> {
    let out = app.ask("--list-windows")?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
    }
    let windows = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::to_string)
        .filter(|t| t != "XRender")
        .collect();
    let mut packs: Vec<String> = std::fs::read_dir(&app.packs)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|d| d.path().join("manifest.json").is_file())
        .map(|d| d.file_name().to_string_lossy().into_owned())
        .collect();
    packs.sort();
    Ok(Choices { windows, packs })
}

#[tauri::command(async)]
fn load_settings(app: State<App>) -> Settings {
    // Missing or damaged file: defaults.
    std::fs::read_to_string(&app.settings)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

#[tauri::command(async)]
fn start(app: State<App>, settings: Settings) -> Result<(), String> {
    let mut state = app.state();
    let ours = state
        .child
        .as_mut()
        .is_some_and(|c| matches!(c.try_wait(), Ok(None)));
    if ours || app.is_running_elsewhere() {
        return Err("XRender is already running. Stop it first.".into());
    }
    let json = serde_json::to_string_pretty(&settings).map_err(|e| e.to_string())?;
    std::fs::write(&app.settings, json).map_err(|e| format!("can't save the settings: {e}"))?;

    let log = File::create(&app.log).map_err(|e| format!("can't write the log: {e}"))?;
    let errors = log.try_clone().map_err(|e| e.to_string())?;
    let child = Command::new(&app.runtime)
        .args(settings.args(&app.packs))
        .stdin(Stdio::null())
        .stdout(log)
        .stderr(errors)
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .map_err(|e| format!("can't start {}: {e}", app.runtime.display()))?;
    *state = Running {
        child: Some(child),
        read_once: true,
        ..Default::default()
    };
    Ok(())
}

#[tauri::command(async)]
fn stop(app: State<App>) -> Result<(), String> {
    let out = app.ask("--stop")?;
    if out.status.success() {
        return Ok(());
    }
    let why = String::from_utf8_lossy(&out.stderr);
    Err(why.trim().trim_start_matches("xrender-runtime: ").into())
}

#[tauri::command(async)]
fn status(app: State<App>) -> Status {
    let mut state = app.state();
    let state = &mut *state;

    // Before reading the log, so the last lines of a finished run are in it.
    let exit = match &mut state.child {
        Some(child) => child.try_wait().ok().flatten(),
        None => None,
    };
    if state.tail.update(&app.log) && state.read_once {
        state.grew = Some(Instant::now());
    }
    state.read_once = true;

    if let Some(exit) = exit {
        state.child = None;
        state.other = false;
        state.checked = Some(Instant::now());
        if !exit.success() {
            let why = state.tail.error().map(str::to_string);
            state.error = Some(why.unwrap_or_else(|| format!("The upscaler stopped: {exit}")));
        }
    } else if state.child.is_none() && state.checked.is_none_or(|t| t.elapsed() > CHECK_EVERY) {
        state.other = app.is_running_elsewhere();
        state.checked = Some(Instant::now());
    }

    let running = state.child.is_some() || state.other;
    let fresh = state.child.is_some() || state.grew.is_some_and(|t| t.elapsed() < LOG_FRESH);
    Status {
        running,
        away: running && fresh && state.tail.away(),
        stats: state.tail.stats.clone().filter(|_| running && fresh),
        lines: state.tail.lines.iter().cloned().collect(),
        error: state.error.clone(),
    }
}

/// `packs/` next to the exe, or in a folder above it: running from
/// `target/release` finds the repo's.
fn find_packs(exe_dir: &Path) -> PathBuf {
    exe_dir
        .ancestors()
        .map(|d| d.join("packs"))
        .find(|p| p.is_dir())
        .unwrap_or_else(|| exe_dir.join("packs"))
}

pub fn run() {
    tauri::Builder::default()
        .setup(|app| {
            let exe_dir = std::env::current_exe()?
                .parent()
                .ok_or("the exe has no folder")?
                .to_path_buf();
            let data = app.path().app_local_data_dir()?;
            std::fs::create_dir_all(&data)?;
            app.manage(App {
                runtime: exe_dir.join("xrender-runtime.exe"),
                packs: find_packs(&exe_dir),
                settings: data.join("settings.json"),
                log: data.join("run.log"),
                state: Mutex::default(),
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            choices,
            load_settings,
            start,
            stop,
            status
        ])
        .run(tauri::generate_context!())
        .expect("the window could not be opened (is the WebView2 runtime installed?)");
}

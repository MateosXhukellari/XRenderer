//! Settings app (#24): a small window that starts and stops
//! `xrender-runtime` instead of typing its command line.
//!
//! The runtime stays its own process, never in this one: the app starts it
//! with the same arguments a terminal would, sends its output to a log file
//! and reads the stats back from there. A file and not a pipe, because a
//! pipe breaks when this app closes and would take the runtime down with it.
#![forbid(unsafe_code)]
// No console window next to the app in release builds.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

// Plain logic, built and tested everywhere.
#[cfg_attr(not(windows), allow(dead_code))]
mod log;
#[cfg_attr(not(windows), allow(dead_code))]
mod settings;

#[cfg(windows)]
mod app;

#[cfg(windows)]
fn main() {
    app::run();
}

#[cfg(not(windows))]
fn main() {
    eprintln!("xrender-gui only runs on Windows, like xrender-runtime.");
    std::process::exit(1);
}

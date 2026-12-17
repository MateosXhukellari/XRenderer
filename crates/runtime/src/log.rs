//! Where the runtime's lines go (#98): the console and, with `--log FILE`,
//! that file too (UTF-8).
//!
//! The crate's `println!`/`eprintln!` (main.rs) come here, so every line
//! the runtime prints lands in the file without touching each call site.
//! Two things differ from the standard macros:
//!
//! - A console that is gone or blocked does not stop the file: the
//!   standard `println!` panics when stdout fails, which is what happened
//!   when Ctrl+C stopped `| Tee-Object` and the end summary was lost.
//! - Each line is flushed to the file at once, so a crash or Ctrl+C keeps
//!   everything printed so far.
//!
//! No heap allocation per line: `format_args!` writes straight into the
//! file's buffer, allocated when the file is opened.

use std::fmt;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::Mutex;

/// A log file: UTF-8 lines, each flushed as soon as it is written.
struct LogFile(BufWriter<File>);

impl LogFile {
    fn create(path: &Path) -> io::Result<Self> {
        Ok(Self(BufWriter::with_capacity(
            64 * 1024,
            File::create(path)?,
        )))
    }

    fn write(&mut self, args: fmt::Arguments) {
        let f = &mut self.0;
        let _ = f
            .write_fmt(args)
            .and_then(|_| f.write_all(b"\n"))
            .and_then(|_| f.flush());
    }
}

static FILE: Mutex<Option<LogFile>> = Mutex::new(None);

/// From now on, also write every line to `path` (created or truncated).
pub fn open(path: &Path) -> io::Result<()> {
    let file = LogFile::create(path)?;
    *FILE.lock().unwrap_or_else(|e| e.into_inner()) = Some(file);
    Ok(())
}

/// One line to stdout (or stderr) and to the log file, if open. Errors are
/// ignored: printing must never stop the frame loop.
pub fn line(err: bool, args: fmt::Arguments) {
    if err {
        let mut e = io::stderr().lock();
        let _ = e.write_fmt(args).and_then(|_| e.write_all(b"\n"));
    } else {
        let mut o = io::stdout().lock();
        let _ = o.write_fmt(args).and_then(|_| o.write_all(b"\n"));
    }
    if let Some(f) = FILE.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        f.write(args);
    }
}

#[cfg(test)]
mod tests {
    use super::LogFile;

    // A LogFile of its own: the global one would also catch lines that
    // other tests print at the same time.
    #[test]
    fn lines_go_to_the_file_as_utf8_and_are_flushed_at_once() {
        let path =
            std::env::temp_dir().join(format!("xrender-log-test-{}.log", std::process::id()));
        let mut log = LogFile::create(&path).unwrap();
        log.write(format_args!("{} fps | RAM: {:.1} MB", 61, 78.9));
        log.write(format_args!("xrender-runtime: déjà vu"));
        // Readable while still open: every line is flushed at once.
        let text = std::fs::read_to_string(&path).unwrap();
        drop(log);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(text, "61 fps | RAM: 78.9 MB\nxrender-runtime: déjà vu\n");
    }
}

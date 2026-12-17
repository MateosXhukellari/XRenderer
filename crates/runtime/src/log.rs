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

static FILE: Mutex<Option<BufWriter<File>>> = Mutex::new(None);

/// From now on, also write every line to `path` (created or truncated).
pub fn open(path: &Path) -> io::Result<()> {
    let file = BufWriter::with_capacity(64 * 1024, File::create(path)?);
    *FILE.lock().unwrap_or_else(|e| e.into_inner()) = Some(file);
    Ok(())
}

/// Stop writing to the log file (flushing it).
#[cfg_attr(not(test), allow(dead_code))]
pub fn close() {
    if let Some(mut f) = FILE.lock().unwrap_or_else(|e| e.into_inner()).take() {
        let _ = f.flush();
    }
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
        let _ = f
            .write_fmt(args)
            .and_then(|_| f.write_all(b"\n"))
            .and_then(|_| f.flush());
    }
}

#[cfg(test)]
mod tests {
    use super::{close, line, open};

    #[test]
    fn lines_go_to_the_file_as_utf8() {
        let path =
            std::env::temp_dir().join(format!("xrender-log-test-{}.log", std::process::id()));
        open(&path).unwrap();
        line(false, format_args!("{} fps | RAM: {:.1} MB", 61, 78.9));
        line(true, format_args!("xrender-runtime: déjà vu"));
        // Readable before close: every line is flushed at once.
        let text = std::fs::read_to_string(&path).unwrap();
        close();
        line(false, format_args!("not in the file"));
        let after = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(text, "61 fps | RAM: 78.9 MB\nxrender-runtime: déjà vu\n");
        assert_eq!(after, text);
    }
}

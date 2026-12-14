use chrono::Local;
use parking_lot::Mutex;
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const MAX_LOG_BYTES: u64 = 50 * 1024 * 1024; // 50 MB limit

pub struct GlobalLogger {
    log_path: PathBuf,
    backup_path: PathBuf,
    lock: Mutex<()>,
}

impl GlobalLogger {
    pub fn new(log_dir: &Path) -> Self {
        let _ = fs::create_dir_all(log_dir);
        let log_path = log_dir.join("procgen.log");
        let backup_path = log_dir.join("procgen.log.1");
        Self {
            log_path,
            backup_path,
            lock: Mutex::new(()),
        }
    }

    pub fn log(&self, category: &str, message: &str) {
        let _guard = self.lock.lock();
        let ts = Local::now().format("%Y-%m-%d %H:%M:%S%.3f");
        let entry = format!("[{}] [{}] {}\n", ts, category, message);

        // Check size limit (50 MB) and rotate if exceeded
        if let Ok(meta) = fs::metadata(&self.log_path) {
            if meta.len() + (entry.len() as u64) > MAX_LOG_BYTES {
                let _ = fs::remove_file(&self.backup_path);
                let _ = fs::rename(&self.log_path, &self.backup_path);
            }
        }

        if let Ok(mut file) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.log_path)
        {
            let _ = file.write_all(entry.as_bytes());
        }
    }

    /// Reads the tail of the global log file (up to max_bytes) plus current file size stats
    pub fn read_tail(&self, max_bytes: usize) -> (String, u64) {
        let _guard = self.lock.lock();
        let Ok(mut file) = fs::File::open(&self.log_path) else {
            return ("Log is currently empty.".to_string(), 0);
        };
        let total_size = file.metadata().map(|m| m.len()).unwrap_or(0);
        let start_pos = total_size.saturating_sub(max_bytes as u64);
        let _ = file.seek(SeekFrom::Start(start_pos));
        let mut buf = Vec::with_capacity((total_size - start_pos) as usize);
        let _ = file.read_to_end(&mut buf);
        let mut text = String::from_utf8_lossy(&buf).into_owned();
        if start_pos > 0 {
            if let Some(nl) = text.find('\n') {
                text = format!("... [showing last {} KB of log] ...\n{}", max_bytes / 1024, &text[nl + 1..]);
            }
        }
        (text, total_size)
    }

    pub fn clear(&self) {
        let _guard = self.lock.lock();
        let _ = fs::remove_file(&self.backup_path);
        let _ = fs::write(&self.log_path, "");
    }
}

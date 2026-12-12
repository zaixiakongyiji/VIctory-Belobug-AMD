//! One tracing setup for every binary.
//!
//! Filter with `VICTORY_LOG` (falls back to `RUST_LOG`), e.g.
//! `VICTORY_LOG=victory_loader=trace,info`. Debug and trace output exist
//! only in builds with the `diagnostics` feature; a plain release build
//! logs info and above whatever the filter asks for.
//!
//! Set `VICTORY_LOG_FILE=/path/to/run.log` to mirror all log lines to a file
//! in addition to stderr (ANSI escapes disabled so the saved log is plain text).

use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender, TryRecvError, TrySendError};
use std::sync::{Once, OnceLock};
use std::time::Duration;

use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::fmt::writer::MakeWriterExt;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The most verbose level this build can log.
const CAP: LevelFilter = if cfg!(feature = "diagnostics") {
    LevelFilter::TRACE
} else {
    LevelFilter::INFO
};

/// 常规日志有界队列容量：满载时热线程仅丢弃低优日志，绝不阻塞提交/录制关键路径。
const LOG_QUEUE_CAP: usize = 4096;
/// 高优先级（`ERROR`/`WARN`）旁路队列容量：常规队列满载时优先保底关键告警。
const URGENT_QUEUE_CAP: usize = 256;
/// 单次批量冲刷上限，避免突发日志长期占满后台写线程。
const FLUSH_BATCH_MAX: usize = 256;

enum LogMsg {
    Line(Vec<u8>),
    /// 旁路高优日志入队后的轻唤醒哨兵，杜绝后台线程刚排空 `rx` 休眠时高优消息滞留。
    Wake,
    Flush(SyncSender<()>),
}

struct AsyncSink {
    tx: SyncSender<LogMsg>,
    urgent: SyncSender<Vec<u8>>,
    dropped: AtomicU64,
}

static GLOBAL_SINK: OnceLock<AsyncSink> = OnceLock::new();

#[cfg(windows)]
fn lower_current_thread_priority() {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn SetThreadPriority(h_thread: *mut std::ffi::c_void, n_priority: i32) -> i32;
    }
    const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
    // SAFETY: 仅调整当前后台日志线程自身优先级。
    unsafe {
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
}

#[cfg(not(windows))]
fn lower_current_thread_priority() {}

fn write_both(
    stderr_buf: &mut Option<BufWriter<io::Stderr>>,
    file_buf: &mut Option<BufWriter<File>>,
    bytes: &[u8],
) {
    if let Some(err) = stderr_buf.as_mut() {
        let _ = err.write_all(bytes);
    }
    if let Some(f) = file_buf.as_mut() {
        let _ = f.write_all(bytes);
    }
}

fn flush_both(
    stderr_buf: &mut Option<BufWriter<io::Stderr>>,
    file_buf: &mut Option<BufWriter<File>>,
) {
    if let Some(err) = stderr_buf.as_mut() {
        let _ = err.flush();
    }
    if let Some(f) = file_buf.as_mut() {
        let _ = f.flush();
    }
}

fn spawn_async_sink(file: Option<File>, mirror_stderr: bool) -> AsyncSink {
    let (tx, rx) = mpsc::sync_channel::<LogMsg>(LOG_QUEUE_CAP);
    let (urgent_tx, urgent_rx) = mpsc::sync_channel::<Vec<u8>>(URGENT_QUEUE_CAP);
    let _ = std::thread::Builder::new()
        .name("victory-log".into())
        .spawn(move || {
            lower_current_thread_priority();
            let mut stderr_buf = mirror_stderr.then(|| BufWriter::with_capacity(64 * 1024, io::stderr()));
            let mut file_buf = file.map(|f| BufWriter::with_capacity(256 * 1024, f));

            while let Ok(first) = rx.recv() {
                let mut flush_waiters: Vec<SyncSender<()>> = Vec::new();
                // 优先排空高优先级旁路队列。
                while let Ok(line) = urgent_rx.try_recv() {
                    write_both(&mut stderr_buf, &mut file_buf, &line);
                }
                match first {
                    LogMsg::Line(line) => write_both(&mut stderr_buf, &mut file_buf, &line),
                    LogMsg::Wake => {}
                    LogMsg::Flush(done) => flush_waiters.push(done),
                }
                for _ in 1..FLUSH_BATCH_MAX {
                    while let Ok(line) = urgent_rx.try_recv() {
                        write_both(&mut stderr_buf, &mut file_buf, &line);
                    }
                    match rx.try_recv() {
                        Ok(LogMsg::Line(line)) => write_both(&mut stderr_buf, &mut file_buf, &line),
                        Ok(LogMsg::Wake) => {}
                        Ok(LogMsg::Flush(done)) => flush_waiters.push(done),
                        Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
                    }
                }
                while let Ok(line) = urgent_rx.try_recv() {
                    write_both(&mut stderr_buf, &mut file_buf, &line);
                }
                if let Some(sink) = GLOBAL_SINK.get() {
                    let dropped = sink.dropped.swap(0, Ordering::Relaxed);
                    if dropped > 0 {
                        let note = format!("[victory-log] dropped {dropped} log lines under burst\n");
                        write_both(&mut stderr_buf, &mut file_buf, note.as_bytes());
                    }
                }
                flush_both(&mut stderr_buf, &mut file_buf);
                for done in flush_waiters {
                    let _ = done.send(());
                }
            }
            while let Ok(line) = urgent_rx.try_recv() {
                write_both(&mut stderr_buf, &mut file_buf, &line);
            }
            flush_both(&mut stderr_buf, &mut file_buf);
        });
    AsyncSink {
        tx,
        urgent: urgent_tx,
        dropped: AtomicU64::new(0),
    }
}

impl AsyncSink {
    fn send_line(&self, line: Vec<u8>, urgent: bool) {
        if line.is_empty() {
            return;
        }
        match self.tx.try_send(LogMsg::Line(line)) {
            Ok(()) => {}
            Err(TrySendError::Full(LogMsg::Line(line))) => {
                if urgent && self.urgent.try_send(line).is_ok() {
                    // 若后台线程恰在此间隙排空 `rx` 并休眠于 `rx.recv()`，发 `Wake` 立即唤醒消费旁路。
                    let _ = self.tx.try_send(LogMsg::Wake);
                    return;
                }
                self.dropped.fetch_add(1, Ordering::Relaxed);
            }
            Err(TrySendError::Disconnected(_))
            | Err(TrySendError::Full(LogMsg::Flush(_) | LogMsg::Wake)) => {}
        }
    }

    fn flush_sync(&self, timeout: Duration) {
        let (done_tx, done_rx) = mpsc::sync_channel::<()>(1);
        if self.tx.try_send(LogMsg::Flush(done_tx)).is_ok() {
            let _ = done_rx.recv_timeout(timeout);
        }
    }
}

#[derive(Clone, Copy)]
struct AsyncMakeWriter {
    sink: &'static AsyncSink,
    urgent: bool,
}

struct AsyncWriter {
    sink: &'static AsyncSink,
    urgent: bool,
    buf: Vec<u8>,
}

impl<'a> MakeWriter<'a> for AsyncMakeWriter {
    type Writer = AsyncWriter;

    fn make_writer(&'a self) -> Self::Writer {
        AsyncWriter {
            sink: self.sink,
            urgent: self.urgent,
            buf: Vec::with_capacity(256),
        }
    }
}

impl Write for AsyncWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.buf.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        if !self.buf.is_empty() {
            let line = std::mem::take(&mut self.buf);
            self.sink.send_line(line, self.urgent);
        }
        Ok(())
    }
}

impl Drop for AsyncWriter {
    fn drop(&mut self) {
        if !self.buf.is_empty() {
            let line = std::mem::take(&mut self.buf);
            self.sink.send_line(line, self.urgent);
        }
    }
}

/// 同步排空异步日志通道（用于崩溃/退出前收尾，最多等待 250 ms 防死锁）。
pub fn flush() {
    if let Some(sink) = GLOBAL_SINK.get() {
        sink.flush_sync(Duration::from_millis(250));
    }
}

fn install_panic_flush_hook() {
    static HOOK: Once = Once::new();
    HOOK.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            flush();
            prev(info);
            flush();
        }));
    });
}

fn open_log_file(path: &Path) -> io::Result<File> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(path)
}

pub fn init(default_level: &str) {
    let filter = std::env::var("VICTORY_LOG")
        .or_else(|_| std::env::var("RUST_LOG"))
        .ok()
        .and_then(|v| EnvFilter::try_new(v).ok())
        .unwrap_or_else(|| EnvFilter::new(default_level));

    let log_file = std::env::var_os("VICTORY_LOG_FILE")
        .filter(|v| !v.is_empty())
        .and_then(|p| open_log_file(Path::new(&p)).ok());
    let has_file = log_file.is_some();

    let sink = GLOBAL_SINK.get_or_init(|| spawn_async_sink(log_file, true));
    install_panic_flush_hook();
    // 经 `Metadata::level()` 路由高优标记（兼容 ANSI 彩色转义与纯文本，免字节扫描）。
    let writer = AsyncMakeWriter { sink, urgent: true }
        .with_filter(|meta| LevelFilter::from_level(*meta.level()) <= LevelFilter::WARN)
        .or_else(AsyncMakeWriter { sink, urgent: false });

    let _ = tracing_subscriber::registry()
        .with(CAP)
        .with(filter)
        .with(
            tracing_subscriber::fmt::layer()
                .with_target(true)
                .with_ansi(!has_file)
                .with_writer(writer),
        )
        .try_init();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_log_file_creates_parent_dirs_and_truncates() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("logs").join("run.log");

        {
            let mut f = open_log_file(&path).unwrap();
            f.write_all(b"first run\n").unwrap();
        }
        {
            let mut f = open_log_file(&path).unwrap();
            f.write_all(b"second run\n").unwrap();
        }

        let content = std::fs::read_to_string(&path).unwrap();
        assert_eq!(content, "second run\n");
    }

    #[test]
    fn async_writer_mirrors_output_to_file_and_flushes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tee.log");
        let file = open_log_file(&path).unwrap();
        let sink: &'static AsyncSink = Box::leak(Box::new(spawn_async_sink(Some(file), false)));
        let make = AsyncMakeWriter { sink, urgent: false };

        {
            let mut writer = make.make_writer();
            writer.write_all(b"2026-12-12 INFO hello log\n").unwrap();
        }
        sink.flush_sync(Duration::from_secs(2));

        let content = std::fs::read_to_string(&path).unwrap();
        assert_eq!(content, "2026-12-12 INFO hello log\n");
    }

    #[test]
    fn full_queue_never_blocks_and_preserves_urgent_lines() {
        let (tx, rx) = mpsc::sync_channel::<LogMsg>(1);
        let (urgent_tx, urgent_rx) = mpsc::sync_channel::<Vec<u8>>(2);
        let sink = AsyncSink {
            tx,
            urgent: urgent_tx,
            dropped: AtomicU64::new(0),
        };
        sink.send_line(b"first info\n".to_vec(), false);
        // 常规队列已满：低优日志非阻塞丢弃并计入 dropped。
        sink.send_line(b"2026-12-12 INFO dropped info\n".to_vec(), false);
        assert_eq!(sink.dropped.load(Ordering::Relaxed), 1);
        // 带 ANSI 彩色转义的高优先级 ERROR/WARN 走元信息标记旁路保底不丢、不阻塞。
        let ansi_err = b"\x1b[31mERROR\x1b[0m critical fault\n".to_vec();
        sink.send_line(ansi_err.clone(), true);
        assert_eq!(sink.dropped.load(Ordering::Relaxed), 1);
        assert_eq!(urgent_rx.try_recv().unwrap(), ansi_err);
        // 排空常规队列并模拟高优旁路直入 + Wake 唤醒：确保休眠线程可立即被 Wake 唤醒消费旁路。
        assert!(matches!(rx.try_recv(), Ok(LogMsg::Line(_))));
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("urgent_wake.log");
        let file = open_log_file(&path).unwrap();
        let live: &'static AsyncSink = Box::leak(Box::new(spawn_async_sink(Some(file), false)));
        live.urgent.try_send(b"\x1b[33m WARN\x1b[0m wake test\n".to_vec()).unwrap();
        live.tx.try_send(LogMsg::Wake).unwrap();
        live.flush_sync(Duration::from_secs(2));
        let content = std::fs::read_to_string(&path).unwrap();
        assert_eq!(content, "\x1b[33m WARN\x1b[0m wake test\n");
    }
}

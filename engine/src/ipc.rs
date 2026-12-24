use crate::hw::gpu::GpuStatus;
use crate::json::{self, Json};
use std::io::{self, Read, Write};
use std::sync::Mutex;

pub const MAX_FRAME: usize = 16 * 1024 * 1024;

static OUT: Mutex<()> = Mutex::new(());

pub fn send(msg: &Json) {
    let body = msg.to_string();
    let len = (body.len() as u32).to_le_bytes();
    let _guard = OUT.lock().unwrap_or_else(|e| e.into_inner());
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let _ = out.write_all(&len);
    let _ = out.write_all(body.as_bytes());
    let _ = out.flush();
}

pub fn read_frame(r: &mut impl Read) -> io::Result<Option<Json>> {
    let mut len = [0u8; 4];
    match r.read_exact(&mut len) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let n = u32::from_le_bytes(len) as usize;
    if n > MAX_FRAME {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "frame too large"));
    }
    let mut buf = vec![0u8; n];
    r.read_exact(&mut buf)?;
    let text = String::from_utf8(buf).map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "frame is not utf-8"))?;
    json::parse(&text)
        .map(Some)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("bad json: {e}")))
}

pub fn log(level: &str, msg: impl AsRef<str>) {
    crate::diaglog::log(level, "engine", msg, Json::Null);
}

/// `diag_logs` reply. `n` is the most recent entries (oldest first) that pass the optional
/// `scope` / `level` filters; each filter is a case-insensitive substring match (empty or
/// absent means no filter). `fatal` is the newest `error`/`fatal` entry in the whole ring,
/// unaffected by the filters, so the UI can surface it even when the list is filtered away.
pub fn diag_logs(n: usize, scope: Option<&str>, level: Option<&str>) -> Json {
    let matches = |e: &Json, key: &str, want: Option<&str>| -> bool {
        match want.map(str::to_lowercase).filter(|w| !w.is_empty()) {
            None => true,
            Some(w) => e.str_of(key).map_or(false, |v| v.to_lowercase().contains(&w)),
        }
    };
    let all = crate::diaglog::tail(crate::diaglog::CAPACITY);
    let fatal = all
        .iter()
        .rev()
        .find(|e| matches!(e.str_of("level"), Some("error") | Some("fatal")))
        .cloned();
    let filtered: Vec<Json> = all.iter().filter(|e| matches(e, "scope", scope) && matches(e, "level", level)).cloned().collect();
    let skip = filtered.len().saturating_sub(n);
    let logs: Vec<Json> = filtered.into_iter().skip(skip).collect();
    Json::obj().set("type", "diag_logs").set("logs", logs).set("fatal", fatal).set("capacity", crate::diaglog::CAPACITY)
}

/// `gpu_status` reply: compute-queue activity, VRAM use, and model swap counters.
/// The caller adds `id` the same way it does for the other replies.
pub fn gpu_status(s: &GpuStatus) -> Json {
    let mb = |b: u64| b as f64 / 1048576.0;
    Json::obj()
        .set("type", "gpu_status")
        .set("active", s.active)
        .set("inflight", s.inflight)
        .set("submits", s.submits)
        .set("idle_ms", s.idle_ms)
        .set("gpu_name", s.gpu_name.clone())
        .set("vram_used_mb", s.vram_used_bytes.map(mb))
        .set("vram_total_mb", s.vram_total_bytes.map(mb))
        .set("swap_hits", s.swap_hits)
        .set("swap_misses", s.swap_misses)
        .set("swaps", s.swaps)
}

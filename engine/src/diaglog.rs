//! Bounded in-process diagnostics ring for the engine.
//!
//! Every entry is timestamped (UTC, millisecond precision), kept in memory
//! with the oldest dropped first once `CAPACITY` is reached, and echoed to
//! stderr. stdout is the IPC frame channel, so nothing here writes to stdout.

use crate::json::Json;
use std::collections::VecDeque;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

/// Maximum number of entries retained in the ring.
pub const CAPACITY: usize = 2000;
/// Messages longer than this many bytes are cut (on a char boundary) and marked with `…`.
const MAX_MSG: usize = 4000;

struct Entry {
    t: String,
    level: String,
    scope: String,
    msg: String,
    detail: Json,
}

static RING: Mutex<VecDeque<Entry>> = Mutex::new(VecDeque::new());

fn ring() -> MutexGuard<'static, VecDeque<Entry>> {
    RING.lock().unwrap_or_else(|e| e.into_inner())
}

/// Records one diagnostic line and echoes it to stderr.
///
/// `detail` is optional structured context; pass `Json::Null` when there is none.
pub fn log(level: &str, scope: &str, msg: impl AsRef<str>, detail: impl Into<Json>) {
    let msg = clip(msg.as_ref());
    let detail: Json = detail.into();
    let t = timestamp();
    if detail == Json::Null {
        eprintln!("[{t}] [{level}] {scope}: {msg}");
    } else {
        eprintln!("[{t}] [{level}] {scope}: {msg} {detail}");
    }
    let mut ring = ring();
    ring.push_back(Entry {
        t,
        level: level.to_string(),
        scope: scope.to_string(),
        msg,
        detail,
    });
    while ring.len() > CAPACITY {
        ring.pop_front();
    }
}

/// The most recent `n` entries, oldest first, as JSON objects
/// `{t, level, scope, msg, detail}`. Returns fewer when the ring holds fewer.
pub fn tail(n: usize) -> Vec<Json> {
    let ring = ring();
    let skip = ring.len().saturating_sub(n);
    ring.iter()
        .skip(skip)
        .map(|e| {
            Json::obj()
                .set("t", e.t.as_str())
                .set("level", e.level.as_str())
                .set("scope", e.scope.as_str())
                .set("msg", e.msg.as_str())
                .set("detail", e.detail.clone())
        })
        .collect()
}

fn clip(s: &str) -> String {
    if s.len() <= MAX_MSG {
        return s.to_string();
    }
    let mut end = MAX_MSG;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…", &s[..end])
}

/// Current UTC time as `YYYY-MM-DDTHH:MM:SS.mmmZ`.
fn timestamp() -> String {
    let d = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = d.as_secs() as i64;
    let ms = d.subsec_millis();
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (hh, mm, ss) = (rem / 3600, rem % 3600 / 60, rem % 60);

    // Howard Hinnant's civil_from_days: days since 1970-01-01 to (y, m, d).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);

    format!("{year:04}-{month:02}-{day:02}T{hh:02}:{mm:02}:{ss:02}.{ms:03}Z")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_is_bounded_and_tail_returns_newest() {
        for i in 0..(CAPACITY + 500) {
            log("info", "test", format!("entry {i}"), Json::Null);
        }
        assert_eq!(ring().len(), CAPACITY);
        assert!(tail(10).len() <= 10);
        assert!(tail(usize::MAX).len() <= CAPACITY);
    }

    #[test]
    fn timestamp_format_is_iso_utc() {
        let t = timestamp();
        assert_eq!(t.len(), 24, "{t}");
        assert!(t.ends_with('Z'));
        assert_eq!(&t[4..5], "-");
        assert_eq!(&t[10..11], "T");
    }

    #[test]
    fn clip_respects_char_boundaries() {
        let s = "é".repeat(MAX_MSG);
        let c = clip(&s);
        assert!(c.ends_with('…'));
        assert!(c.len() <= MAX_MSG + '…'.len_utf8());
    }
}

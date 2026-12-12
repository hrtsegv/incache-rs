//! Expiration timestamps match the Go implementation: Unix time in
//! nanoseconds, where `0` means the entry does not expire. An entry is
//! expired only when `expire_at > 0 && expire_at < now` — the exact
//! nanosecond of the deadline is still live.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub(crate) fn unix_nano() -> i64 {
    unix_nano_at(SystemTime::now())
}

pub(crate) fn unix_nano_at(t: SystemTime) -> i64 {
    match t.duration_since(UNIX_EPOCH) {
        Ok(d) => {
            let n = d.as_nanos();
            if n > i64::MAX as u128 {
                i64::MAX
            } else {
                n as i64
            }
        }
        Err(_) => 0,
    }
}

/// `timeout == 0` stores no deadline. Go also treats a negative duration as
/// "no expiration"; [`Duration`] cannot represent a negative value, so zero
/// is that case.
pub(crate) fn deadline_from_timeout(timeout: Duration) -> i64 {
    if timeout.is_zero() {
        return 0;
    }
    match SystemTime::now().checked_add(timeout) {
        Some(t) => unix_nano_at(t),
        None => i64::MAX,
    }
}

#[inline]
pub(crate) fn is_expired(expire_at: i64, now: i64) -> bool {
    expire_at > 0 && expire_at < now
}

#[inline]
pub(crate) fn is_live(expire_at: i64, now: i64) -> bool {
    expire_at == 0 || expire_at >= now
}

//! Shared accounting for pooled backing buffers and cached encoder payloads.
//! Unpooled working allocations and collection/key/allocator overhead are excluded.
use std::sync::{
    OnceLock,
    atomic::{AtomicUsize, Ordering},
};

static USED: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

pub(crate) const DEFAULT_BUDGET: usize = 20 * 1024 * 1024 * 1024;

pub(crate) fn limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("CONTINUGO_RETAINED_MEMORY_BYTES")
            .map(|s| s.parse().expect("invalid CONTINUGO_RETAINED_MEMORY_BYTES"))
            .unwrap_or(DEFAULT_BUDGET)
    })
}

#[derive(Debug)]
pub(crate) struct Reservation(usize);
impl Reservation {
    pub(crate) fn bytes(&self) -> usize {
        self.0
    }
}
impl Drop for Reservation {
    fn drop(&mut self) {
        USED.fetch_sub(self.0, Ordering::Relaxed);
    }
}

pub(crate) fn reserve(bytes: usize) -> Option<Reservation> {
    USED.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
        n.checked_add(bytes).filter(|&n| n <= limit())
    })
    .ok()
    .map(|previous| {
        PEAK.fetch_max(previous + bytes, Ordering::Relaxed);
        Reservation(bytes)
    })
}

pub fn stats() -> serde_json::Value {
    serde_json::json!({"budget_bytes": limit(), "retained_bytes": USED.load(Ordering::Relaxed),
        "peak_retained_bytes": PEAK.load(Ordering::Relaxed)})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn impossible_reservation_fails_without_overflow() {
        assert!(reserve(usize::MAX).is_none());
        assert!(reserve(limit().saturating_add(1)).is_none());
    }
}

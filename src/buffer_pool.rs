//! Bounded, size-classed reusable host buffers for feature and inference work.
//! Leases return storage on every exit path; checkout initializes all elements.
//! CONTINUGO_BUFFER_POOL_BYTES bounds idle retention across element types (0 disables
//! reuse). See docs/current/constants.md for defaults. This is not a process RSS limit
//! or a preallocation.
use std::{
    collections::BTreeMap,
    ops::{Deref, DerefMut},
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
};

static RETAINED: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static REQUESTS: AtomicUsize = AtomicUsize::new(0);
static REUSES: AtomicUsize = AtomicUsize::new(0);
static FRESH_BYTES: AtomicUsize = AtomicUsize::new(0);

fn budget() -> usize {
    static BUDGET: OnceLock<usize> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        std::env::var("CONTINUGO_BUFFER_POOL_BYTES")
            .map(|s| s.parse().expect("invalid CONTINUGO_BUFFER_POOL_BYTES"))
            .unwrap_or(crate::retained_memory::DEFAULT_BUDGET)
    })
}

pub struct Idle<T> {
    data: Vec<T>,
    _reservation: crate::retained_memory::Reservation,
}
type Bins<T> = BTreeMap<usize, Vec<Idle<T>>>;
pub trait Element: Copy + Send + 'static {
    fn bins() -> &'static Mutex<Bins<Self>>;
}
macro_rules! element {
    ($t:ty) => {
        impl Element for $t {
            fn bins() -> &'static Mutex<Bins<Self>> {
                static BINS: OnceLock<Mutex<Bins<$t>>> = OnceLock::new();
                BINS.get_or_init(|| Mutex::new(BTreeMap::new()))
            }
        }
    };
}
element!(f32);
element!(f64);
element!(i64);
element!(u8);
element!(u32);
element!((f64, f64));

#[derive(Debug)]
pub struct Buffer<T: Element>(Vec<T>, Option<crate::retained_memory::Reservation>);
impl<T: Element> Buffer<T> {
    pub fn new() -> Self {
        Self(Vec::new(), None)
    }
    pub fn filled(len: usize, value: T) -> Self {
        REQUESTS.fetch_add(1, Ordering::Relaxed);
        if len == 0 {
            return Self::new();
        }
        // Avoid allocating tiny backing blocks in hot paths. Size classes also
        // absorb modest shape changes without repeated growth/reallocation.
        let class = if budget() == 0 {
            len
        } else {
            len.next_power_of_two().max(65536 / size_of::<T>())
        };
        let cached = if budget() == 0 {
            None
        } else {
            T::bins()
                .lock()
                .unwrap()
                .range_mut(class..=class.saturating_mul(2))
                .find_map(|(_, buffers)| buffers.pop())
        };
        let (mut data, reservation) = if let Some(idle) = cached {
            RETAINED.fetch_sub(idle.data.capacity() * size_of::<T>(), Ordering::Relaxed);
            REUSES.fetch_add(1, Ordering::Relaxed);
            // Keep the reservation while borrowed: a filling encoder cache
            // must not steal working buffers' slots and force allocation churn.
            (idle.data, Some(idle._reservation))
        } else {
            let data = Vec::with_capacity(class);
            let bytes = data.capacity() * size_of::<T>();
            FRESH_BYTES.fetch_add(bytes, Ordering::Relaxed);
            let reservation = if budget() == 0 {
                None
            } else {
                crate::retained_memory::reserve(bytes)
            };
            (data, reservation)
        };
        data.resize(len, value);
        Self(data, reservation)
    }
}
impl<T: Element> AsRef<[T]> for Buffer<T> {
    fn as_ref(&self) -> &[T] {
        &self.0
    }
}
impl<T: Element + PartialEq, R: AsRef<[T]>> PartialEq<R> for Buffer<T> {
    fn eq(&self, other: &R) -> bool {
        self.as_ref() == other.as_ref()
    }
}
impl<T: Element> From<Vec<T>> for Buffer<T> {
    fn from(data: Vec<T>) -> Self {
        let reservation = if budget() == 0 {
            None
        } else {
            crate::retained_memory::reserve(data.capacity() * size_of::<T>())
        };
        Self(data, reservation)
    }
}
impl<T: Element> Default for Buffer<T> {
    fn default() -> Self {
        Self::new()
    }
}
impl<T: Element> Deref for Buffer<T> {
    type Target = Vec<T>;
    fn deref(&self) -> &Vec<T> {
        &self.0
    }
}
impl<T: Element> DerefMut for Buffer<T> {
    fn deref_mut(&mut self) -> &mut Vec<T> {
        &mut self.0
    }
}
impl<'a, T: Element> IntoIterator for &'a Buffer<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}
impl<T: Element> Drop for Buffer<T> {
    fn drop(&mut self) {
        let bytes = self.0.capacity() * size_of::<T>();
        if bytes == 0 || budget() == 0 {
            return;
        }
        if let Ok(previous) = RETAINED.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
            n.checked_add(bytes).filter(|&v| v <= budget())
        }) {
            let reservation = match self.1.take() {
                Some(reservation) if reservation.bytes() == bytes => Some(reservation),
                // A caller may have grown the Vec while holding the lease.
                old => {
                    drop(old);
                    crate::retained_memory::reserve(bytes)
                }
            };
            let Some(reservation) = reservation else {
                RETAINED.fetch_sub(bytes, Ordering::Relaxed);
                return;
            };
            PEAK.fetch_max(previous + bytes, Ordering::Relaxed);
            let mut data = std::mem::take(&mut self.0);
            data.clear();
            T::bins()
                .lock()
                .unwrap()
                .entry(data.capacity())
                .or_default()
                .push(Idle {
                    data,
                    _reservation: reservation,
                });
        }
    }
}

impl<T: Element + ort::tensor::PrimitiveTensorElementType + std::fmt::Debug> Buffer<T> {
    /// A zero-copy synchronous input view. The mutable borrow prevents reuse or
    /// resizing until the view is dropped. Unlike Tensor::from_array(&[T]), this
    /// does not silently copy the entire input into another allocation.
    pub fn tensor<const N: usize>(
        &mut self,
        shape: [usize; N],
    ) -> ort::Result<ort::value::TensorRefMut<'_, T>> {
        let count = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
        assert_eq!(
            count,
            Some(self.len()),
            "tensor shape does not match buffer"
        );
        assert!(shape.iter().all(|&d| d > 0 && i64::try_from(d).is_ok()));
        let shape = shape.into_iter().map(|d| d as i64).collect();
        let info = ort::memory::MemoryInfo::new(
            ort::memory::AllocationDevice::CPU,
            0,
            ort::memory::AllocatorType::Arena,
            ort::memory::MemoryType::CPUInput,
        )?;
        // SAFETY: this initialized host allocation has exactly the checked shape.
        // Its exclusive borrow is tied to the returned view's lifetime, so the
        // buffer cannot be resized, dropped, or returned to the pool meanwhile.
        unsafe { ort::value::TensorRefMut::from_raw(info, self.as_mut_ptr().cast(), shape) }
    }
}

/// Yield idle backing storage if a cache cannot otherwise obtain a reservation.
pub(crate) fn trim_idle() {
    fn trim<T: Element>() {
        let mut bins = T::bins().lock().unwrap();
        for buffers in bins.values_mut() {
            for idle in buffers.drain(..) {
                RETAINED.fetch_sub(idle.data.capacity() * size_of::<T>(), Ordering::Relaxed);
                drop(idle);
            }
        }
    }
    trim::<f32>();
    trim::<f64>();
    trim::<i64>();
    trim::<u8>();
    trim::<u32>();
    trim::<(f64, f64)>();
}

pub fn stats() -> serde_json::Value {
    serde_json::json!({"budget_bytes": budget(), "requests": REQUESTS.load(Ordering::Relaxed),
        "reuses": REUSES.load(Ordering::Relaxed), "fresh_capacity_bytes": FRESH_BYTES.load(Ordering::Relaxed),
        "retained_bytes": RETAINED.load(Ordering::Relaxed), "peak_retained_bytes": PEAK.load(Ordering::Relaxed)})
}

#[cfg(test)]
mod tests {
    use super::*;

    // Private element types keep reuse tests independent of parallel feature
    // tests borrowing the production pools at the same time.
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct TestFloat(f32);
    #[derive(Clone, Copy)]
    struct TestInt(i64);
    element!(TestFloat);
    element!(TestInt);
    #[test]
    fn lease_reuses_storage_and_reinitializes_every_element() {
        let mut first = Buffer::filled(12345, TestFloat(99.0));
        let ptr = first.as_ptr();
        let bytes = first.capacity() * size_of::<TestFloat>();
        first[3] = TestFloat(f32::NAN);
        drop(first);
        let next = Buffer::filled(12345, TestFloat(0.0));
        if budget() >= bytes {
            assert_eq!(next.as_ptr(), ptr);
        }
        assert!(next.iter().all(|&x| x == TestFloat(0.0)));
        let other = Buffer::filled(12345, TestFloat(7.0));
        assert_ne!(other.as_ptr(), next.as_ptr()); // In-flight leases cannot alias.
    }
    #[test]
    fn unwinding_returns_the_lease() {
        let before = REUSES.load(Ordering::Relaxed);
        let _ = std::panic::catch_unwind(|| {
            let _lease = Buffer::filled(23456, TestInt(1));
            panic!("expected test unwind");
        });
        let lease = Buffer::filled(23456, TestInt(0));
        assert!(lease.iter().all(|x| x.0 == 0));
        if budget() >= lease.capacity() * size_of::<TestInt>() {
            assert!(REUSES.load(Ordering::Relaxed) > before);
        }
    }

    #[test]
    fn concurrent_leases_stay_initialized_and_retention_is_bounded() {
        std::thread::scope(|scope| {
            for id in 0..8u32 {
                scope.spawn(move || {
                    for len in [1, 200, 4096, 17000, 300, 90000] {
                        let lease = Buffer::filled(len, id);
                        assert!(lease.iter().all(|&v| v == id));
                    }
                });
            }
        });
        assert!(RETAINED.load(Ordering::Relaxed) <= budget());
    }

    #[test]
    #[should_panic(expected = "tensor shape does not match buffer")]
    fn tensor_rejects_mismatched_shape_before_calling_runtime() {
        let mut lease = Buffer::filled(12, 0f32);
        let _ = lease.tensor([2, 7]);
    }
}

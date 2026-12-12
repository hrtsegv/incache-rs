//! Manual-eviction cache with optional background expiration cleanup.
//!
//! When a shard is full, insertion inspects a bounded sample, preferring an
//! expired entry and otherwise removing an arbitrary sampled entry. A single
//! background thread sweeps all shards when a positive interval is supplied.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::cache::Cache;
use crate::flight::{coalesced_get_or_set, FlightGroup};
use crate::shard::{num_shards_for, shard_index_for, shard_sizes};
use crate::timeutil::{deadline_from_timeout, is_live, unix_nano};

const EVICT_SAMPLE_SIZE: usize = 4;

struct TimedValue<V> {
    value: V,
    expire_at: i64,
}

#[repr(align(64))]
struct ManualShard<K, V> {
    size: u64,
    map: Mutex<Option<HashMap<K, TimedValue<V>>>>,
}

struct ManualInner<K, V> {
    shards: Vec<ManualShard<K, V>>,
    closed: AtomicBool,
    stop: Mutex<bool>,
    wake: Condvar,
    sweeper: Mutex<Option<JoinHandle<()>>>,
}

impl<K, V> ManualShard<K, V> {
    fn close(&self) {
        *self.map.lock().unwrap() = None;
    }
}

/// A bounded cache with no recency/frequency policy.
///
/// Full shards make room by preferring an expired entry from a small sample,
/// then falling back to an arbitrary entry from that sample. Set
/// `time_interval` to zero to disable the background expiration sweeper.
pub struct MCache<K, V> {
    size: u64,
    inner: Arc<ManualInner<K, V>>,
    flight: FlightGroup<K, V>,
}

impl<K, V> MCache<K, V>
where
    K: Clone + Eq + Hash + Send + 'static,
    V: Clone + Send + 'static,
{
    /// Creates a cache with at most `size` entries and an optional expiration
    /// sweep interval. A size of zero stores nothing.
    pub fn new(size: u64, time_interval: Duration) -> Self {
        let n = num_shards_for(size);
        let shards = shard_sizes(size, n)
            .into_iter()
            .map(ManualShard::new)
            .collect();
        let inner = Arc::new(ManualInner {
            shards,
            closed: AtomicBool::new(false),
            stop: Mutex::new(false),
            wake: Condvar::new(),
            sweeper: Mutex::new(None),
        });

        if size > 0 && !time_interval.is_zero() {
            let worker_inner = Arc::clone(&inner);
            let handle = thread::spawn(move || expire_loop(worker_inner, time_interval));
            *inner.sweeper.lock().unwrap() = Some(handle);
        }

        Self {
            size,
            inner,
            flight: FlightGroup::new(),
        }
    }

    fn shard_for(&self, key: &K) -> &ManualShard<K, V> {
        &self.inner.shards[shard_index_for(key, self.inner.shards.len())]
    }

    pub fn get(&self, key: &K) -> Option<V> {
        self.shard_for(key).get(key)
    }

    pub fn set(&self, key: K, value: V) {
        if self.size != 0 && !self.inner.closed.load(Ordering::Acquire) {
            self.shard_for(&key).set(key, value, Duration::ZERO);
        }
    }

    pub fn set_with_timeout(&self, key: K, value: V, timeout: Duration) {
        if self.size != 0 && !self.inner.closed.load(Ordering::Acquire) {
            self.shard_for(&key).set(key, value, timeout);
        }
    }

    pub fn delete(&self, key: &K) {
        self.shard_for(key).delete(key);
    }

    pub fn not_found_set(&self, key: K, value: V) -> bool {
        self.not_found_set_with_timeout(key, value, Duration::ZERO)
    }

    pub fn not_found_set_with_timeout(&self, key: K, value: V, timeout: Duration) -> bool {
        if self.size == 0 || self.inner.closed.load(Ordering::Acquire) {
            return false;
        }
        self.shard_for(&key).not_found_set(key, value, timeout)
    }

    pub fn get_or_set<E, F>(&self, key: &K, compute: F) -> Result<V, E>
    where
        E: Clone + Send + Sync + 'static,
        F: FnOnce() -> Result<V, E>,
    {
        let key_owned = key.clone();
        coalesced_get_or_set(
            &self.flight,
            key,
            |k| self.get(k),
            |v| self.set(key_owned.clone(), v),
            compute,
        )
    }

    pub fn get_or_set_with_timeout<E, F>(
        &self,
        key: &K,
        timeout: Duration,
        compute: F,
    ) -> Result<V, E>
    where
        E: Clone + Send + Sync + 'static,
        F: FnOnce() -> Result<V, E>,
    {
        let key_owned = key.clone();
        coalesced_get_or_set(
            &self.flight,
            key,
            |k| self.get(k),
            |v| self.set_with_timeout(key_owned.clone(), v, timeout),
            compute,
        )
    }

    pub fn get_all(&self) -> HashMap<K, V> {
        let mut out = HashMap::with_capacity(self.len());
        for shard in &self.inner.shards {
            shard.get_all_into(&mut out);
        }
        out
    }

    /// Moves non-expired entries into `dst` without retaining their timeouts.
    /// Source and destination locks are never held at the same time.
    pub fn transfer_to(&self, dst: &MCache<K, V>) {
        for shard in &self.inner.shards {
            for (key, value) in shard.collect_and_clear() {
                dst.set(key, value);
            }
        }
    }

    /// Copies non-expired entries into `dst` without retaining their timeouts.
    /// Source and destination locks are never held at the same time.
    pub fn copy_to(&self, dst: &MCache<K, V>) {
        for shard in &self.inner.shards {
            for (key, value) in shard.snapshot() {
                dst.set(key, value);
            }
        }
    }

    pub fn keys(&self) -> Vec<K> {
        let mut keys = Vec::with_capacity(self.len());
        for shard in &self.inner.shards {
            shard.append_keys(&mut keys);
        }
        keys
    }

    pub fn purge(&self) {
        if !self.inner.closed.load(Ordering::Acquire) {
            for shard in &self.inner.shards {
                shard.purge();
            }
        }
    }

    pub fn count(&self) -> usize {
        self.inner.shards.iter().map(ManualShard::count).sum()
    }

    pub fn len(&self) -> usize {
        self.inner.shards.iter().map(ManualShard::len).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Stops the expiration thread and clears the cache. It is safe to call
    /// multiple times; subsequent operations are no-ops or return misses.
    pub fn close(&self) {
        self.inner.close();
    }
}

impl<K, V> Drop for MCache<K, V> {
    fn drop(&mut self) {
        self.inner.close();
    }
}

impl<K, V> Cache<K, V> for MCache<K, V>
where
    K: Clone + Eq + Hash + Send + 'static,
    V: Clone + Send + 'static,
{
    fn get(&self, key: &K) -> Option<V> {
        MCache::get(self, key)
    }
    fn set(&self, key: K, value: V) {
        MCache::set(self, key, value)
    }
    fn set_with_timeout(&self, key: K, value: V, timeout: Duration) {
        MCache::set_with_timeout(self, key, value, timeout)
    }
    fn delete(&self, key: &K) {
        MCache::delete(self, key)
    }
    fn not_found_set(&self, key: K, value: V) -> bool {
        MCache::not_found_set(self, key, value)
    }
    fn not_found_set_with_timeout(&self, key: K, value: V, timeout: Duration) -> bool {
        MCache::not_found_set_with_timeout(self, key, value, timeout)
    }
    fn get_or_set<E, F>(&self, key: &K, compute: F) -> Result<V, E>
    where
        E: Clone + Send + Sync + 'static,
        F: FnOnce() -> Result<V, E>,
    {
        MCache::get_or_set(self, key, compute)
    }
    fn get_or_set_with_timeout<E, F>(&self, key: &K, timeout: Duration, compute: F) -> Result<V, E>
    where
        E: Clone + Send + Sync + 'static,
        F: FnOnce() -> Result<V, E>,
    {
        MCache::get_or_set_with_timeout(self, key, timeout, compute)
    }
    fn get_all(&self) -> HashMap<K, V> {
        MCache::get_all(self)
    }
    fn keys(&self) -> Vec<K> {
        MCache::keys(self)
    }
    fn purge(&self) {
        MCache::purge(self)
    }
    fn count(&self) -> usize {
        MCache::count(self)
    }
    fn len(&self) -> usize {
        MCache::len(self)
    }
}

impl<K, V> ManualShard<K, V>
where
    K: Clone + Eq + Hash,
    V: Clone,
{
    fn new(size: u64) -> Self {
        Self {
            size,
            map: Mutex::new(Some(HashMap::new())),
        }
    }

    fn get(&self, key: &K) -> Option<V> {
        let mut map = self.map.lock().unwrap();
        let entries = map.as_mut()?;
        let expire_at = entries.get(key)?.expire_at;
        if !is_live(expire_at, unix_nano()) {
            entries.remove(key);
            return None;
        }
        entries.get(key).map(|entry| entry.value.clone())
    }

    fn set(&self, key: K, value: V, timeout: Duration) {
        let mut map = self.map.lock().unwrap();
        let Some(entries) = map.as_mut() else {
            return;
        };
        if self.size == 0 {
            return;
        }

        let expire_at = deadline_from_timeout(timeout);
        if let Some(entry) = entries.get_mut(&key) {
            entry.value = value;
            entry.expire_at = expire_at;
            return;
        }
        if entries.len() as u64 >= self.size {
            evict_one(entries);
        }
        entries.insert(key, TimedValue { value, expire_at });
    }

    fn not_found_set(&self, key: K, value: V, timeout: Duration) -> bool {
        let mut map = self.map.lock().unwrap();
        let Some(entries) = map.as_mut() else {
            return false;
        };
        if let Some(existing) = entries.get(&key) {
            if is_live(existing.expire_at, unix_nano()) {
                return false;
            }
            entries.remove(&key);
        }

        if self.size == 0 {
            return false;
        }
        if entries.len() as u64 >= self.size {
            evict_one(entries);
        }
        entries.insert(
            key,
            TimedValue {
                value,
                expire_at: deadline_from_timeout(timeout),
            },
        );
        true
    }

    fn delete(&self, key: &K) {
        if let Some(entries) = self.map.lock().unwrap().as_mut() {
            entries.remove(key);
        }
    }

    fn get_all_into(&self, out: &mut HashMap<K, V>) {
        let map = self.map.lock().unwrap();
        let Some(entries) = map.as_ref() else {
            return;
        };
        let now = unix_nano();
        for (key, entry) in entries {
            if is_live(entry.expire_at, now) {
                out.insert(key.clone(), entry.value.clone());
            }
        }
    }

    fn collect_and_clear(&self) -> HashMap<K, V> {
        let mut map = self.map.lock().unwrap();
        let Some(entries) = map.as_mut() else {
            return HashMap::new();
        };
        let now = unix_nano();
        let mut out = HashMap::with_capacity(entries.len());
        entries.retain(|key, entry| {
            if is_live(entry.expire_at, now) {
                out.insert(key.clone(), entry.value.clone());
                false
            } else {
                true
            }
        });
        out
    }

    fn snapshot(&self) -> HashMap<K, V> {
        let map = self.map.lock().unwrap();
        let Some(entries) = map.as_ref() else {
            return HashMap::new();
        };
        let now = unix_nano();
        entries
            .iter()
            .filter(|(_, entry)| is_live(entry.expire_at, now))
            .map(|(key, entry)| (key.clone(), entry.value.clone()))
            .collect()
    }

    fn append_keys(&self, out: &mut Vec<K>) {
        let map = self.map.lock().unwrap();
        let Some(entries) = map.as_ref() else {
            return;
        };
        let now = unix_nano();
        out.extend(
            entries
                .iter()
                .filter(|(_, entry)| is_live(entry.expire_at, now))
                .map(|(key, _)| key.clone()),
        );
    }

    fn purge(&self) {
        if let Some(entries) = self.map.lock().unwrap().as_mut() {
            entries.clear();
        }
    }

    fn expire_keys(&self, now: i64) {
        if let Some(entries) = self.map.lock().unwrap().as_mut() {
            entries.retain(|_, entry| is_live(entry.expire_at, now));
        }
    }

    fn count(&self) -> usize {
        let map = self.map.lock().unwrap();
        let Some(entries) = map.as_ref() else {
            return 0;
        };
        let now = unix_nano();
        entries
            .values()
            .filter(|entry| is_live(entry.expire_at, now))
            .count()
    }

    fn len(&self) -> usize {
        self.map.lock().unwrap().as_ref().map_or(0, HashMap::len)
    }
}

impl<K, V> ManualInner<K, V> {
    fn close(&self) {
        if self.closed.swap(true, Ordering::AcqRel) {
            return;
        }
        *self.stop.lock().unwrap() = true;
        self.wake.notify_all();
        for shard in &self.shards {
            shard.close();
        }
        if let Some(handle) = self.sweeper.lock().unwrap().take() {
            handle
                .join()
                .expect("incache: expiration sweeper thread panicked");
        }
    }
}

fn expire_loop<K, V>(inner: Arc<ManualInner<K, V>>, interval: Duration)
where
    K: Clone + Eq + Hash + Send + 'static,
    V: Clone + Send + 'static,
{
    loop {
        let stopped = inner.stop.lock().unwrap();
        let (stopped, result) = inner
            .wake
            .wait_timeout_while(stopped, interval, |stopped| !*stopped)
            .unwrap();
        if *stopped {
            return;
        }
        if result.timed_out() {
            drop(stopped);
            let now = unix_nano();
            for shard in &inner.shards {
                shard.expire_keys(now);
            }
        }
    }
}

fn evict_one<K, V>(entries: &mut HashMap<K, TimedValue<V>>)
where
    K: Clone + Eq + Hash,
{
    let now = unix_nano();
    let mut fallback = None;
    let mut expired = None;
    for (key, entry) in entries.iter().take(EVICT_SAMPLE_SIZE) {
        fallback.get_or_insert_with(|| key.clone());
        if !is_live(entry.expire_at, now) {
            expired = Some(key.clone());
            break;
        }
    }
    if let Some(key) = expired.or(fallback) {
        entries.remove(&key);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    #[test]
    fn manual_cache_ttl_capacity_and_purge() {
        let cache = MCache::new(2, Duration::ZERO);
        cache.set("expiring", 1);
        cache.set_with_timeout("short", 2, Duration::from_millis(10));
        assert_eq!(cache.get(&"expiring"), Some(1));
        assert!(!cache.not_found_set("expiring", 3));
        thread::sleep(Duration::from_millis(20));
        assert_eq!(cache.get(&"short"), None);
        assert!(cache.not_found_set("short", 4));
        cache.set("third", 5);
        assert_eq!(cache.len(), 2);
        cache.purge();
        assert!(cache.is_empty());
        cache.set("after-purge", 6);
        assert_eq!(cache.get(&"after-purge"), Some(6));
    }

    #[test]
    fn manual_cache_background_sweeper_and_close() {
        let cache = MCache::new(4, Duration::from_millis(5));
        cache.set_with_timeout(1, 10, Duration::from_millis(10));
        thread::sleep(Duration::from_millis(30));
        assert_eq!(cache.len(), 0);

        cache.set(2, 20);
        cache.close();
        cache.close();
        cache.set(3, 30);
        assert_eq!(cache.get(&2), None);
        assert_eq!(cache.len(), 0);
        assert!(!cache.not_found_set(4, 40));
    }

    #[test]
    fn manual_cache_copy_transfer_and_get_or_set() {
        let source = MCache::new(8, Duration::ZERO);
        let copied = MCache::new(8, Duration::ZERO);
        let moved = MCache::new(8, Duration::ZERO);
        source.set(1, "one");
        source.copy_to(&copied);
        assert_eq!(source.get(&1), Some("one"));
        assert_eq!(copied.get(&1), Some("one"));
        source.transfer_to(&moved);
        assert_eq!(source.get(&1), None);
        assert_eq!(moved.get(&1), Some("one"));

        let calls = AtomicUsize::new(0);
        let got = moved
            .get_or_set(&2, || {
                calls.fetch_add(1, Ordering::Relaxed);
                Ok::<_, ()>("two")
            })
            .unwrap();
        assert_eq!(got, "two");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }
}

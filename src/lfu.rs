//! Least-frequently-used cache with O(1) get, set, and delete.
//!
//! Frequency buckets are circular doubly-linked lists threaded through the
//! entries themselves. A frequency is present only while it holds at least
//! one entry, so empty buckets are dropped instead of accumulating for the
//! lifetime of the cache.
//!
//! `min_freq` is a lower bound on the smallest live frequency, not
//! necessarily an exact value: removing entries can raise the true minimum
//! without updating it. Eviction repairs it lazily, which keeps delete O(1).
//!
//! Once a cache grows large enough (see [`crate::shard::num_shards_for`]),
//! it is split into shards. Eviction is strictly by global frequency only
//! below the sharding threshold.

use std::collections::HashMap;
use std::hash::Hash;
use std::ptr;
use std::sync::Mutex;
use std::time::Duration;

use crate::flight::{coalesced_get_or_set, FlightGroup};
use crate::shard::{num_shards_for, shard_index_for, shard_sizes};
use crate::timeutil::{deadline_from_timeout, is_expired, is_live, unix_nano};
use crate::Cache;

struct LfuEntry<K, V> {
    prev: *mut LfuEntry<K, V>,
    next: *mut LfuEntry<K, V>,
    key: K,
    value: V,
    /// Unix nanos, `0` means no expiration.
    expire_at: i64,
    freq: u64,
}

struct LfuInner<K, V> {
    size: u64,
    items: HashMap<K, *mut LfuEntry<K, V>>,
    /// Frequency → head of that frequency's circular list. `head.prev` is
    /// the least recently used entry at that frequency, which is what
    /// eviction takes.
    freq_heads: HashMap<u64, *mut LfuEntry<K, V>>,
    min_freq: u64,
}

// Safety: pointers are owned by this shard and dereferenced only while the
// shard mutex is held.
unsafe impl<K: Send, V: Send> Send for LfuInner<K, V> {}

impl<K, V> Drop for LfuInner<K, V> {
    fn drop(&mut self) {
        for (_, ptr) in self.items.drain() {
            unsafe { drop(Box::from_raw(ptr)) }
        }
    }
}

#[repr(align(64))]
struct LfuShard<K, V> {
    inner: Mutex<LfuInner<K, V>>,
}

/// Least-frequently-used cache.
pub struct LfuCache<K, V> {
    #[allow(dead_code)]
    size: u64,
    shards: Vec<LfuShard<K, V>>,
    flight: FlightGroup<K, V>,
}

impl<K, V> LfuCache<K, V>
where
    K: Clone + Eq + Hash + Send,
    V: Clone + Send,
{
    /// Creates an LFU cache that holds at most `size` entries.
    ///
    /// A size of `0` stores nothing.
    pub fn new(size: u64) -> Self {
        let n = num_shards_for(size);
        let sizes = shard_sizes(size, n);
        let shards = sizes.into_iter().map(LfuShard::new).collect();
        Self {
            size,
            shards,
            flight: FlightGroup::new(),
        }
    }

    fn shard_for(&self, key: &K) -> &LfuShard<K, V> {
        &self.shards[shard_index_for(key, self.shards.len())]
    }

    pub fn get(&self, key: &K) -> Option<V> {
        self.shard_for(key).get(key)
    }

    pub fn set(&self, key: K, value: V) {
        self.shard_for(&key).set(key, value, Duration::ZERO);
    }

    pub fn set_with_timeout(&self, key: K, value: V, timeout: Duration) {
        self.shard_for(&key).set(key, value, timeout);
    }

    pub fn delete(&self, key: &K) {
        self.shard_for(key).delete(key);
    }

    pub fn not_found_set(&self, key: K, value: V) -> bool {
        self.shard_for(&key)
            .not_found_set(key, value, Duration::ZERO)
    }

    pub fn not_found_set_with_timeout(&self, key: K, value: V, timeout: Duration) -> bool {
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
        for shard in &self.shards {
            shard.get_all_into(&mut out);
        }
        out
    }

    /// Moves every non-expired entry into `dst` via [`Self::set`].
    ///
    /// Expired entries stay in the source. Locks are never held on both
    /// caches at once. Copied entries are stored without a timeout.
    pub fn transfer_to(&self, dst: &LfuCache<K, V>) {
        for shard in &self.shards {
            for (k, v) in shard.collect_and_clear() {
                dst.set(k, v);
            }
        }
    }

    /// Copies every non-expired entry into `dst` via [`Self::set`].
    ///
    /// The source is left unchanged. Locks are never held on both caches at
    /// once. Copied entries are stored without a timeout.
    pub fn copy_to(&self, dst: &LfuCache<K, V>) {
        for shard in &self.shards {
            for (k, v) in shard.snapshot() {
                dst.set(k, v);
            }
        }
    }

    pub fn keys(&self) -> Vec<K> {
        let mut keys = Vec::with_capacity(self.len());
        for shard in &self.shards {
            shard.append_keys(&mut keys);
        }
        keys
    }

    pub fn purge(&self) {
        for shard in &self.shards {
            shard.purge();
        }
    }

    pub fn count(&self) -> usize {
        self.shards.iter().map(LfuShard::count).sum()
    }

    pub fn len(&self) -> usize {
        self.shards.iter().map(LfuShard::len).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<K, V> Cache<K, V> for LfuCache<K, V>
where
    K: Clone + Eq + Hash + Send,
    V: Clone + Send,
{
    fn get(&self, key: &K) -> Option<V> {
        LfuCache::get(self, key)
    }
    fn set(&self, key: K, value: V) {
        LfuCache::set(self, key, value)
    }
    fn set_with_timeout(&self, key: K, value: V, timeout: Duration) {
        LfuCache::set_with_timeout(self, key, value, timeout)
    }
    fn delete(&self, key: &K) {
        LfuCache::delete(self, key)
    }
    fn not_found_set(&self, key: K, value: V) -> bool {
        LfuCache::not_found_set(self, key, value)
    }
    fn not_found_set_with_timeout(&self, key: K, value: V, timeout: Duration) -> bool {
        LfuCache::not_found_set_with_timeout(self, key, value, timeout)
    }
    fn get_or_set<E, F>(&self, key: &K, compute: F) -> Result<V, E>
    where
        E: Clone + Send + Sync + 'static,
        F: FnOnce() -> Result<V, E>,
    {
        LfuCache::get_or_set(self, key, compute)
    }
    fn get_or_set_with_timeout<E, F>(&self, key: &K, timeout: Duration, compute: F) -> Result<V, E>
    where
        E: Clone + Send + Sync + 'static,
        F: FnOnce() -> Result<V, E>,
    {
        LfuCache::get_or_set_with_timeout(self, key, timeout, compute)
    }
    fn get_all(&self) -> HashMap<K, V> {
        LfuCache::get_all(self)
    }
    fn keys(&self) -> Vec<K> {
        LfuCache::keys(self)
    }
    fn purge(&self) {
        LfuCache::purge(self)
    }
    fn count(&self) -> usize {
        LfuCache::count(self)
    }
    fn len(&self) -> usize {
        LfuCache::len(self)
    }
}

impl<K, V> LfuShard<K, V>
where
    K: Clone + Eq + Hash,
    V: Clone,
{
    fn new(size: u64) -> Self {
        Self {
            inner: Mutex::new(LfuInner {
                size,
                items: HashMap::new(),
                freq_heads: HashMap::new(),
                min_freq: 0,
            }),
        }
    }

    fn get(&self, key: &K) -> Option<V> {
        let mut inner = self.inner.lock().unwrap();
        inner.get(key)
    }

    fn set(&self, key: K, value: V, timeout: Duration) {
        let mut inner = self.inner.lock().unwrap();
        inner.set(key, value, timeout);
    }

    fn delete(&self, key: &K) {
        let mut inner = self.inner.lock().unwrap();
        inner.delete(key);
    }

    fn not_found_set(&self, key: K, value: V, timeout: Duration) -> bool {
        let mut inner = self.inner.lock().unwrap();
        inner.not_found_set(key, value, timeout)
    }

    fn get_all_into(&self, out: &mut HashMap<K, V>) {
        let inner = self.inner.lock().unwrap();
        inner.get_all_into(out);
    }

    fn collect_and_clear(&self) -> HashMap<K, V> {
        let mut inner = self.inner.lock().unwrap();
        inner.collect_and_clear()
    }

    fn snapshot(&self) -> HashMap<K, V> {
        let inner = self.inner.lock().unwrap();
        inner.snapshot()
    }

    fn append_keys(&self, dst: &mut Vec<K>) {
        let inner = self.inner.lock().unwrap();
        inner.append_keys(dst);
    }

    fn purge(&self) {
        let mut inner = self.inner.lock().unwrap();
        inner.purge();
    }

    fn count(&self) -> usize {
        let inner = self.inner.lock().unwrap();
        inner.count()
    }

    fn len(&self) -> usize {
        let inner = self.inner.lock().unwrap();
        inner.items.len()
    }
}

impl<K, V> LfuInner<K, V>
where
    K: Clone + Eq + Hash,
    V: Clone,
{
    fn get(&mut self, key: &K) -> Option<V> {
        let ptr = self.items.get(key).copied()?;
        unsafe {
            if is_expired((*ptr).expire_at, unix_nano()) {
                self.remove_entry(ptr);
                return None;
            }
            self.increment_freq(ptr);
            Some((*ptr).value.clone())
        }
    }

    fn set(&mut self, key: K, value: V, timeout: Duration) {
        if self.size == 0 {
            return;
        }
        let expire_at = deadline_from_timeout(timeout);
        if let Some(ptr) = self.items.get(&key).copied() {
            unsafe {
                (*ptr).value = value;
                (*ptr).expire_at = expire_at;
            }
            self.increment_freq(ptr);
            return;
        }
        if self.items.len() as u64 >= self.size {
            self.evict(1);
        }
        let entry = Box::into_raw(Box::new(LfuEntry {
            prev: ptr::null_mut(),
            next: ptr::null_mut(),
            key: key.clone(),
            value,
            expire_at,
            freq: 1,
        }));
        self.freq_push_front(1, entry);
        self.items.insert(key, entry);
        self.min_freq = 1;
    }

    fn not_found_set(&mut self, key: K, value: V, timeout: Duration) -> bool {
        if let Some(ptr) = self.items.get(&key).copied() {
            let expire_at = unsafe { (*ptr).expire_at };
            if is_live(expire_at, unix_nano()) {
                return false;
            }
            self.remove_entry(ptr);
        }
        self.set(key, value, timeout);
        true
    }

    fn delete(&mut self, key: &K) {
        if let Some(ptr) = self.items.get(key).copied() {
            self.remove_entry(ptr);
        }
    }

    fn get_all_into(&self, out: &mut HashMap<K, V>) {
        let now = unix_nano();
        for (k, ptr) in &self.items {
            let entry = unsafe { &**ptr };
            if is_live(entry.expire_at, now) {
                out.insert(k.clone(), entry.value.clone());
            }
        }
    }

    fn collect_and_clear(&mut self) -> HashMap<K, V> {
        let now = unix_nano();
        let keys: Vec<K> = self.items.keys().cloned().collect();
        let mut out = HashMap::with_capacity(keys.len());
        for key in keys {
            let ptr = self.items.get(&key).copied().unwrap();
            let (expire_at, value) = unsafe { ((*ptr).expire_at, (*ptr).value.clone()) };
            if expire_at != 0 && expire_at < now {
                continue;
            }
            out.insert(key, value);
            self.remove_entry(ptr);
        }
        out
    }

    fn snapshot(&self) -> HashMap<K, V> {
        let now = unix_nano();
        let mut out = HashMap::with_capacity(self.items.len());
        for (k, ptr) in &self.items {
            let entry = unsafe { &**ptr };
            if is_live(entry.expire_at, now) {
                out.insert(k.clone(), entry.value.clone());
            }
        }
        out
    }

    fn append_keys(&self, dst: &mut Vec<K>) {
        let now = unix_nano();
        for (k, ptr) in &self.items {
            let expire_at = unsafe { (**ptr).expire_at };
            if is_live(expire_at, now) {
                dst.push(k.clone());
            }
        }
    }

    fn purge(&mut self) {
        self.free_entries();
        self.freq_heads.clear();
        self.min_freq = 0;
    }

    fn free_entries(&mut self) {
        for (_, ptr) in self.items.drain() {
            unsafe { drop(Box::from_raw(ptr)) }
        }
    }

    fn count(&self) -> usize {
        let now = unix_nano();
        self.items
            .values()
            .filter(|ptr| is_live(unsafe { (*(**ptr)).expire_at }, now))
            .count()
    }

    fn freq_push_front(&mut self, freq: u64, entry: *mut LfuEntry<K, V>) {
        unsafe {
            match self.freq_heads.get(&freq).copied() {
                None => {
                    (*entry).prev = entry;
                    (*entry).next = entry;
                }
                Some(head) => {
                    let tail = (*head).prev;
                    (*entry).prev = tail;
                    (*entry).next = head;
                    (*tail).next = entry;
                    (*head).prev = entry;
                }
            }
        }
        self.freq_heads.insert(freq, entry);
    }

    fn freq_remove(&mut self, freq: u64, entry: *mut LfuEntry<K, V>) {
        unsafe {
            let next = (*entry).next;
            if next == entry {
                self.freq_heads.remove(&freq);
            } else {
                let prev = (*entry).prev;
                (*prev).next = next;
                (*next).prev = prev;
                if self.freq_heads.get(&freq).copied() == Some(entry) {
                    self.freq_heads.insert(freq, next);
                }
            }
            (*entry).prev = ptr::null_mut();
            (*entry).next = ptr::null_mut();
        }
    }

    fn increment_freq(&mut self, entry: *mut LfuEntry<K, V>) {
        let old = unsafe { (*entry).freq };
        self.freq_remove(old, entry);
        // If the bucket just emptied and it was the minimum, nothing is left
        // below old+1, which is where this entry is about to land.
        if old == self.min_freq && !self.freq_heads.contains_key(&old) {
            self.min_freq = old.wrapping_add(1);
        }
        unsafe { (*entry).freq = old.wrapping_add(1) };
        let freq = unsafe { (*entry).freq };
        self.freq_push_front(freq, entry);
    }

    fn remove_entry(&mut self, entry: *mut LfuEntry<K, V>) {
        let (freq, key) = unsafe { ((*entry).freq, (*entry).key.clone()) };
        self.freq_remove(freq, entry);
        self.items.remove(&key);
        unsafe { drop(Box::from_raw(entry)) }
    }

    fn update_min_freq(&mut self) {
        self.min_freq = 0;
        for freq in self.freq_heads.keys() {
            if self.min_freq == 0 || *freq < self.min_freq {
                self.min_freq = *freq;
            }
        }
    }

    fn evict(&mut self, n: usize) {
        for _ in 0..n {
            if self.items.is_empty() {
                return;
            }
            let head = if let Some(head) = self.freq_heads.get(&self.min_freq).copied() {
                head
            } else {
                self.update_min_freq();
                match self.freq_heads.get(&self.min_freq).copied() {
                    Some(head) => head,
                    None => return,
                }
            };
            let victim = unsafe { (*head).prev };
            self.remove_entry(victim);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frequency_buckets_do_not_leak() {
        let c = LfuCache::new(4);
        // "cold" stays at frequency 1 and pins min_freq there, which stops
        // "hot" from ever emptying a bucket at the minimum.
        c.set("cold", 0);
        c.set("hot", 1);
        const ACCESSES: usize = 10_000;
        for _ in 0..ACCESSES {
            c.get(&"hot");
        }
        let inner = c.shards[0].inner.lock().unwrap();
        let buckets = inner.freq_heads.len();
        assert!(
            buckets <= 2,
            "freq_heads holds {buckets} buckets after {ACCESSES} accesses to a 2-item cache, want <= 2"
        );
    }

    #[test]
    fn buckets_well_formed() {
        let c = LfuCache::new(64);
        for i in 0..5000 {
            c.set(i % 80, i);
            c.get(&(i % 30));
            if i % 11 == 0 {
                c.delete(&(i % 80));
            }
        }

        let inner = c.shards[0].inner.lock().unwrap();
        let mut seen = HashMap::<i32, bool>::new();
        for (freq, head) in &inner.freq_heads {
            assert!(
                !head.is_null(),
                "bucket {freq} is present but has a null head"
            );
            unsafe {
                let mut entry = *head;
                let mut n = 0usize;
                loop {
                    assert!(
                        n <= inner.items.len(),
                        "bucket {freq} does not terminate: walked {n} entries with only {} items",
                        inner.items.len()
                    );
                    n += 1;
                    assert_eq!((*entry).freq, *freq, "entry has the wrong bucket");
                    assert_eq!((*(*entry).next).prev, entry);
                    assert_eq!((*(*entry).prev).next, entry);
                    assert!(
                        !seen.contains_key(&(*entry).key),
                        "entry is linked into the bucket lists more than once"
                    );
                    seen.insert((*entry).key, true);
                    entry = (*entry).next;
                    if entry == *head {
                        break;
                    }
                }
            }
        }
        assert_eq!(seen.len(), inner.items.len());
    }
}

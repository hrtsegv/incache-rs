//! Least-recently-used cache with O(1) get, set, and delete.
//!
//! Each entry is also a node in its shard's circular doubly-linked recency
//! list. The list is circular, so `head.prev` is the least recently used
//! entry — the eviction candidate — and no sentinel node is needed. A null
//! head means the shard is empty.
//!
//! Once a cache grows large enough (see [`crate::shard::num_shards_for`]),
//! it is split into shards, each with its own lock and eviction list.
//! Eviction order is strictly global only below the sharding threshold;
//! larger caches evict the least-recently-used item per shard.

use std::collections::HashMap;
use std::hash::Hash;
use std::ptr;
use std::sync::Mutex;
use std::time::Duration;

use crate::flight::{coalesced_get_or_set, FlightGroup};
use crate::shard::{num_shards_for, shard_index_for, shard_sizes};
use crate::timeutil::{deadline_from_timeout, is_expired, is_live, unix_nano};
use crate::Cache;

struct LruEntry<K, V> {
    prev: *mut LruEntry<K, V>,
    next: *mut LruEntry<K, V>,
    key: K,
    value: V,
    /// Unix nanos, `0` means no expiration.
    expire_at: i64,
}

struct LruInner<K, V> {
    size: u64,
    map: HashMap<K, *mut LruEntry<K, V>>,
    /// Most recently used entry. Null when the shard is empty.
    head: *mut LruEntry<K, V>,
}

// Safety: pointers are owned by this shard and dereferenced only while the
// shard mutex is held. They are never sent independently of the shard.
unsafe impl<K: Send, V: Send> Send for LruInner<K, V> {}

impl<K, V> Drop for LruInner<K, V> {
    fn drop(&mut self) {
        for (_, ptr) in self.map.drain() {
            // Safety: each pointer was produced by Box::into_raw and is
            // still owned by the map.
            unsafe { drop(Box::from_raw(ptr)) }
        }
        self.head = ptr::null_mut();
    }
}

#[repr(align(64))]
struct LruShard<K, V> {
    inner: Mutex<LruInner<K, V>>,
}

/// Least-recently-used cache.
///
/// `K` is stored by value (cloned where the map and the entry both need it,
/// matching Go's copied comparable keys). `V` is cloned on read.
pub struct LruCache<K, V> {
    #[allow(dead_code)] // retained to mirror the Go struct; shard sizes are authoritative
    size: u64,
    shards: Vec<LruShard<K, V>>,
    flight: FlightGroup<K, V>,
}

impl<K, V> LruCache<K, V>
where
    K: Clone + Eq + Hash + Send,
    V: Clone + Send,
{
    /// Creates an LRU cache that holds at most `size` entries.
    ///
    /// A size of `0` stores nothing.
    pub fn new(size: u64) -> Self {
        let n = num_shards_for(size);
        let sizes = shard_sizes(size, n);
        let shards = sizes.into_iter().map(LruShard::new).collect();
        Self {
            size,
            shards,
            flight: FlightGroup::new(),
        }
    }

    fn shard_for(&self, key: &K) -> &LruShard<K, V> {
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
    /// caches at once. Copied entries are stored without a timeout, because
    /// the destination is filled with [`Self::set`].
    pub fn transfer_to(&self, dst: &LruCache<K, V>) {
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
    pub fn copy_to(&self, dst: &LruCache<K, V>) {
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
        self.shards.iter().map(LruShard::count).sum()
    }

    pub fn len(&self) -> usize {
        self.shards.iter().map(LruShard::len).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<K, V> Cache<K, V> for LruCache<K, V>
where
    K: Clone + Eq + Hash + Send,
    V: Clone + Send,
{
    fn get(&self, key: &K) -> Option<V> {
        LruCache::get(self, key)
    }
    fn set(&self, key: K, value: V) {
        LruCache::set(self, key, value)
    }
    fn set_with_timeout(&self, key: K, value: V, timeout: Duration) {
        LruCache::set_with_timeout(self, key, value, timeout)
    }
    fn delete(&self, key: &K) {
        LruCache::delete(self, key)
    }
    fn not_found_set(&self, key: K, value: V) -> bool {
        LruCache::not_found_set(self, key, value)
    }
    fn not_found_set_with_timeout(&self, key: K, value: V, timeout: Duration) -> bool {
        LruCache::not_found_set_with_timeout(self, key, value, timeout)
    }
    fn get_or_set<E, F>(&self, key: &K, compute: F) -> Result<V, E>
    where
        E: Clone + Send + Sync + 'static,
        F: FnOnce() -> Result<V, E>,
    {
        LruCache::get_or_set(self, key, compute)
    }
    fn get_or_set_with_timeout<E, F>(&self, key: &K, timeout: Duration, compute: F) -> Result<V, E>
    where
        E: Clone + Send + Sync + 'static,
        F: FnOnce() -> Result<V, E>,
    {
        LruCache::get_or_set_with_timeout(self, key, timeout, compute)
    }
    fn get_all(&self) -> HashMap<K, V> {
        LruCache::get_all(self)
    }
    fn keys(&self) -> Vec<K> {
        LruCache::keys(self)
    }
    fn purge(&self) {
        LruCache::purge(self)
    }
    fn count(&self) -> usize {
        LruCache::count(self)
    }
    fn len(&self) -> usize {
        LruCache::len(self)
    }
}

impl<K, V> LruShard<K, V>
where
    K: Clone + Eq + Hash,
    V: Clone,
{
    fn new(size: u64) -> Self {
        Self {
            inner: Mutex::new(LruInner {
                size,
                map: HashMap::new(),
                head: ptr::null_mut(),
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
        inner.map.len()
    }
}

impl<K, V> LruInner<K, V>
where
    K: Clone + Eq + Hash,
    V: Clone,
{
    fn get(&mut self, key: &K) -> Option<V> {
        let ptr = self.map.get(key).copied()?;
        // Safety: ptr is in the map and the shard lock is held.
        unsafe {
            if is_expired((*ptr).expire_at, unix_nano()) {
                self.remove_entry(ptr);
                return None;
            }
            self.move_to_front(ptr);
            Some((*ptr).value.clone())
        }
    }

    fn get_all_into(&self, out: &mut HashMap<K, V>) {
        let now = unix_nano();
        for (k, ptr) in &self.map {
            // Safety: pointer is owned by the map.
            let entry = unsafe { &**ptr };
            if is_live(entry.expire_at, now) {
                out.insert(k.clone(), entry.value.clone());
            }
        }
    }

    fn not_found_set(&mut self, key: K, value: V, timeout: Duration) -> bool {
        if let Some(ptr) = self.map.get(&key).copied() {
            // Safety: pointer is owned by the map.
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
        if let Some(ptr) = self.map.get(key).copied() {
            self.remove_entry(ptr);
        }
    }

    fn collect_and_clear(&mut self) -> HashMap<K, V> {
        let now = unix_nano();
        let keys: Vec<K> = self.map.keys().cloned().collect();
        let mut out = HashMap::with_capacity(keys.len());
        for key in keys {
            let ptr = self.map.get(&key).copied().unwrap();
            // Safety: pointer is still in the map.
            let (expire_at, value) = unsafe { ((*ptr).expire_at, (*ptr).value.clone()) };
            // Expired entries are left in place, matching the Go range loop.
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
        let mut out = HashMap::with_capacity(self.map.len());
        for (k, ptr) in &self.map {
            let entry = unsafe { &**ptr };
            if is_live(entry.expire_at, now) {
                out.insert(k.clone(), entry.value.clone());
            }
        }
        out
    }

    fn append_keys(&self, dst: &mut Vec<K>) {
        let now = unix_nano();
        for (k, ptr) in &self.map {
            let expire_at = unsafe { (*(*ptr)).expire_at };
            if is_live(expire_at, now) {
                dst.push(k.clone());
            }
        }
    }

    fn purge(&mut self) {
        for (_, ptr) in self.map.drain() {
            unsafe { drop(Box::from_raw(ptr)) }
        }
        self.head = ptr::null_mut();
    }

    fn count(&self) -> usize {
        let now = unix_nano();
        self.map
            .values()
            .filter(|ptr| {
                let expire_at = unsafe { (*(**ptr)).expire_at };
                is_live(expire_at, now)
            })
            .count()
    }

    fn set(&mut self, key: K, value: V, timeout: Duration) {
        if self.size == 0 {
            return;
        }
        let expire_at = deadline_from_timeout(timeout);
        if let Some(ptr) = self.map.get(&key).copied() {
            unsafe {
                (*ptr).value = value;
                (*ptr).expire_at = expire_at;
            }
            self.move_to_front(ptr);
            return;
        }
        if self.map.len() as u64 >= self.size {
            self.evict(1);
        }
        let entry = Box::into_raw(Box::new(LruEntry {
            prev: ptr::null_mut(),
            next: ptr::null_mut(),
            key: key.clone(),
            value,
            expire_at,
        }));
        self.push_front(entry);
        self.map.insert(key, entry);
    }

    fn evict(&mut self, n: usize) {
        for _ in 0..n {
            if self.head.is_null() {
                return;
            }
            // The list is circular, so head.prev is the least recently used entry.
            let victim = unsafe { (*self.head).prev };
            self.remove_entry(victim);
        }
    }

    fn remove_entry(&mut self, entry: *mut LruEntry<K, V>) {
        let key = unsafe { (*entry).key.clone() };
        self.unlink(entry);
        self.map.remove(&key);
        unsafe { drop(Box::from_raw(entry)) }
    }

    fn push_front(&mut self, entry: *mut LruEntry<K, V>) {
        unsafe {
            if self.head.is_null() {
                (*entry).prev = entry;
                (*entry).next = entry;
            } else {
                let head = self.head;
                let tail = (*head).prev;
                (*entry).prev = tail;
                (*entry).next = head;
                (*tail).next = entry;
                (*head).prev = entry;
            }
            self.head = entry;
        }
    }

    fn unlink(&mut self, entry: *mut LruEntry<K, V>) {
        unsafe {
            let next = (*entry).next;
            if next == entry {
                self.head = ptr::null_mut();
            } else {
                let prev = (*entry).prev;
                (*prev).next = next;
                (*next).prev = prev;
                if self.head == entry {
                    self.head = next;
                }
            }
            (*entry).prev = ptr::null_mut();
            (*entry).next = ptr::null_mut();
        }
    }

    /// Relinks `entry` as the most recently used node. `entry` must already
    /// be in the list. This runs on every hit, so it does not go through
    /// unlink + push_front.
    fn move_to_front(&mut self, entry: *mut LruEntry<K, V>) {
        if self.head == entry {
            return;
        }
        unsafe {
            // entry is in the list and is not the head, so the list holds at
            // least two entries and every pointer below is non-null.
            let prev = (*entry).prev;
            let next = (*entry).next;
            (*prev).next = next;
            (*next).prev = prev;

            let head = self.head;
            let tail = (*head).prev;
            (*entry).prev = tail;
            (*entry).next = head;
            (*tail).next = entry;
            (*head).prev = entry;
            self.head = entry;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recency_list_well_formed() {
        let c = LruCache::new(64);
        for i in 0..5000 {
            c.set(i % 80, i);
            c.get(&(i % 30));
            if i % 11 == 0 {
                c.delete(&(i % 80));
            }
        }

        let inner = c.shards[0].inner.lock().unwrap();
        assert!(
            !inner.map.is_empty(),
            "test setup: expected the shard to hold entries"
        );
        assert!(
            !inner.head.is_null(),
            "head is null but the shard holds entries"
        );

        let mut n = 0usize;
        unsafe {
            let mut entry = inner.head;
            loop {
                n += 1;
                assert!(
                    n <= inner.map.len(),
                    "recency list does not terminate: walked {n} entries with only {} in the map",
                    inner.map.len()
                );
                assert_eq!((*(*entry).next).prev, entry);
                assert_eq!((*(*entry).prev).next, entry);
                let mapped = inner.map.get(&(*entry).key).copied();
                assert_eq!(mapped, Some(entry));
                entry = (*entry).next;
                if entry == inner.head {
                    break;
                }
            }
        }
        assert_eq!(n, inner.map.len());
    }
}

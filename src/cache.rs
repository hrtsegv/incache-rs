use std::collections::HashMap;
use std::hash::Hash;
use std::time::Duration;

/// Common operations provided by all cache implementations.
pub trait Cache<K, V>
where
    K: Clone + Eq + Hash + Send,
    V: Clone + Send,
{
    /// Returns a non-expired value for `key`, if one is stored.
    fn get(&self, key: &K) -> Option<V>;

    /// Stores `value` without an expiration time.
    fn set(&self, key: K, value: V);

    /// Stores `value` with an expiration timeout. A zero timeout means no
    /// expiration.
    fn set_with_timeout(&self, key: K, value: V, timeout: Duration);

    /// Removes `key` if present.
    fn delete(&self, key: &K);

    /// Stores the value only if the key is absent or expired.
    fn not_found_set(&self, key: K, value: V) -> bool;

    /// Timeout variant of [`Cache::not_found_set`].
    fn not_found_set_with_timeout(&self, key: K, value: V, timeout: Duration) -> bool;

    /// Returns the stored value or computes and stores one on a miss.
    ///
    /// Concurrent misses for the same key share one computation. Errors are
    /// returned to all callers and are not cached.
    fn get_or_set<E, F>(&self, key: &K, compute: F) -> Result<V, E>
    where
        E: Clone + Send + Sync + 'static,
        F: FnOnce() -> Result<V, E>;

    /// Timeout variant of [`Cache::get_or_set`].
    fn get_or_set_with_timeout<E, F>(&self, key: &K, timeout: Duration, compute: F) -> Result<V, E>
    where
        E: Clone + Send + Sync + 'static,
        F: FnOnce() -> Result<V, E>;

    /// Returns all non-expired entries.
    fn get_all(&self) -> HashMap<K, V>;

    /// Returns all non-expired keys. The order is unspecified.
    fn keys(&self) -> Vec<K>;

    /// Removes all entries while keeping the cache usable.
    fn purge(&self);

    /// Returns the number of non-expired entries.
    fn count(&self) -> usize;

    /// Returns the total number of stored entries, including expired ones
    /// that have not yet been removed.
    fn len(&self) -> usize;

    /// Returns whether there are no live entries.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

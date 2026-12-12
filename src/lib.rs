//! A high-performance, thread-safe in-memory cache with LRU, LFU, and
//! manual eviction policies.
//!
//! All cache types support optional timeouts and coalesce concurrent
//! `get_or_set` misses for the same key. LRU and LFU caches evict
//! automatically; [`MCache`] uses bounded random-sample eviction and can
//! periodically sweep expired entries in the background.

mod cache;
mod flight;
mod lfu;
mod lru;
mod mcache;
mod shard;
mod timeutil;

pub use cache::Cache;
pub use lfu::LfuCache;
pub use lru::LruCache;
pub use mcache::MCache;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};
    use std::thread;
    use std::time::Duration;

    fn exercise_cache<C: Cache<String, String>>(cache: &C) {
        let key = String::from("key");
        cache.set(key.clone(), String::from("value"));
        assert_eq!(cache.get(&key).as_deref(), Some("value"));
        assert!(!cache.not_found_set(key.clone(), String::from("replacement")));

        assert_eq!(
            cache
                .get_or_set(&key, || Ok::<_, ()>(String::from("unused")))
                .unwrap(),
            "value"
        );
        assert!(cache.not_found_set_with_timeout(
            String::from("short"),
            String::from("lives briefly"),
            Duration::from_millis(10)
        ));
        thread::sleep(Duration::from_millis(20));

        assert_eq!(cache.count(), 1);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.get_all().get(&key).map(String::as_str), Some("value"));
        assert!(cache.keys().contains(&key));
        assert_eq!(cache.get(&String::from("short")), None);
        assert_eq!(cache.len(), 1);

        cache.delete(&key);
        assert_eq!(cache.get(&key), None);
        cache.purge();
        assert!(cache.is_empty());
        cache.set(key.clone(), String::from("usable after purge"));
        assert_eq!(cache.get(&key).as_deref(), Some("usable after purge"));

        let short_key = String::from("computed");
        assert_eq!(
            cache
                .get_or_set_with_timeout(&short_key, Duration::from_millis(10), || {
                    Ok::<_, ()>(String::from("first"))
                })
                .unwrap(),
            "first"
        );
        thread::sleep(Duration::from_millis(20));
        assert_eq!(
            cache
                .get_or_set_with_timeout(&short_key, Duration::from_millis(10), || {
                    Ok::<_, ()>(String::from("recomputed"))
                })
                .unwrap(),
            "recomputed"
        );
        let failed_key = String::from("failed");
        assert_eq!(
            cache.get_or_set(&failed_key, || Err::<String, _>("compute error")),
            Err("compute error")
        );
        assert_eq!(
            cache
                .get_or_set(&failed_key, || Ok::<_, &str>(String::from("retry")))
                .unwrap(),
            "retry"
        );
    }

    fn assert_singleflight<C>(cache: Arc<C>)
    where
        C: Cache<String, usize> + Send + Sync + 'static,
    {
        const CALLERS: usize = 16;
        let barrier = Arc::new(Barrier::new(CALLERS));
        let calls = Arc::new(AtomicUsize::new(0));
        let workers: Vec<_> = (0..CALLERS)
            .map(|_| {
                let cache = Arc::clone(&cache);
                let barrier = Arc::clone(&barrier);
                let calls = Arc::clone(&calls);
                thread::spawn(move || {
                    barrier.wait();
                    cache
                        .get_or_set(&String::from("shared"), || {
                            calls.fetch_add(1, Ordering::Relaxed);
                            thread::sleep(Duration::from_millis(30));
                            Ok::<_, ()>(42)
                        })
                        .unwrap()
                })
            })
            .collect();

        for worker in workers {
            assert_eq!(worker.join().unwrap(), 42);
        }
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn all_cache_policies_share_the_public_api() {
        exercise_cache(&LruCache::new(8));
        exercise_cache(&LfuCache::new(8));
        exercise_cache(&MCache::new(8, Duration::ZERO));
    }

    #[test]
    fn all_cache_policies_coalesce_concurrent_misses() {
        assert_singleflight(Arc::new(LruCache::new(32)));
        assert_singleflight(Arc::new(LfuCache::new(32)));
        assert_singleflight(Arc::new(MCache::new(32, Duration::ZERO)));
    }
}

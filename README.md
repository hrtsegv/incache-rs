# incache

A thread-safe in-memory cache library with LRU, LFU, and manual eviction
policies. It supports bounded capacity, optional per-entry expiration,
sharding for larger caches, and coalescing concurrent computations on a
missing key. It has no runtime dependencies.

## Cache types

- `LruCache<K, V>` evicts the least recently used entry.
- `LfuCache<K, V>` evicts the least frequently used entry, breaking ties by
  least recent use.
- `MCache<K, V>` uses bounded random-sample eviction and optionally removes
  expired entries in a background sweep.

All three implement the `Cache<K, V>` trait and provide `get`, `set`,
`set_with_timeout`, `not_found_set`, `get_or_set`,
`get_or_set_with_timeout`, `get_all`, `keys`, `delete`, `purge`, `count`,
`len`, and `is_empty`. `get` and `count` ignore expired entries; `len`
includes expired entries until they are removed. A zero timeout means no
expiration. Each cache also provides `transfer_to` and `copy_to`; copied
entries are stored without their original timeouts.

## Example

```rust
use incache::{Cache, LruCache};
use std::time::Duration;

fn main() -> Result<(), &'static str> {
    let cache = LruCache::<String, String>::new(100);
    let key = String::from("user:42");

    cache.set_with_timeout(key.clone(), String::from("Ada"), Duration::from_secs(60));
    assert_eq!(cache.get(&key).as_deref(), Some("Ada"));

    let value = cache.get_or_set(&key, || Ok::<_, &'static str>(String::from("unknown")))?;
    assert_eq!(value, "Ada");
    Ok(())
}
```

For manual eviction, the second argument is the background expiration
interval. Use `Duration::ZERO` to disable the sweeper; expired entries are
then removed lazily when accessed or when insertion evicts them. Call
`close()` to stop the sweeper and clear the cache; dropping the cache also
stops it.

```rust
use incache::MCache;
use std::time::Duration;

let cache = MCache::<String, String>::new(100, Duration::from_millis(100));
cache.set(String::from("session"), String::from("active"));
cache.close();
```

Cache sizes of 1024 entries or more are split across shards. Small caches
use one shard and retain strictly global LRU/LFU eviction ordering; larger
caches evict within the selected shard.

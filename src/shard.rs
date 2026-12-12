//! Shard count and key routing.
//!
//! Caches at or above [`SHARDING_THRESHOLD`] entries are split into shards,
//! each with its own lock and eviction state, selected by hashing the key.
//! Smaller caches keep exactly one shard: one lock, one eviction structure,
//! strictly global LRU/LFU order.

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hash};
use std::sync::OnceLock;

/// Caps how many shards a cache is split into, regardless of size or
/// available parallelism, so per-shard capacity stays meaningful and
/// per-cache memory overhead stays bounded.
pub(crate) const MAX_SHARDS: usize = 256;

/// Minimum cache size before sharding kicks in. Below it, a cache uses a
/// single shard.
pub(crate) const SHARDING_THRESHOLD: u64 = 1024;

/// Comfortably above [`SHARDING_THRESHOLD`] so tests exercise the multi-shard path.
#[cfg(test)]
pub(crate) const LARGE_CACHE_SIZE: u64 = SHARDING_THRESHOLD * 8;

/// How many shards a cache of `size` should use.
///
/// The count scales with available parallelism (the stand-in for Go's
/// `GOMAXPROCS`) so throughput headroom tracks the machine, while never
/// handing out a shard count that would leave shards under-filled relative
/// to `size`. The result is always a power of two, which lets
/// [`shard_index_for`] reduce a hash with a mask instead of a division.
pub(crate) fn num_shards_for(size: u64) -> usize {
    if size < SHARDING_THRESHOLD {
        return 1;
    }

    let procs = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let target = procs.saturating_mul(4);
    let mut shards = 1usize;
    while shards < target && shards < MAX_SHARDS && (shards as u64).saturating_mul(2) <= size {
        shards <<= 1;
    }
    shards
}

/// Splits `size` as evenly as possible across `n` shards. The remainder is
/// distributed across the first shards so the returned sizes always sum to
/// exactly `size`.
pub(crate) fn shard_sizes(size: u64, n: usize) -> Vec<u64> {
    let mut sizes = vec![0u64; n];
    if n == 0 {
        return sizes;
    }
    let base = size / n as u64;
    let rem = size % n as u64;
    for (i, slot) in sizes.iter_mut().enumerate() {
        *slot = base;
        if (i as u64) < rem {
            *slot += 1;
        }
    }
    sizes
}

/// Process-lifetime hasher shared across all cache instances. It only needs
/// to distribute keys evenly across a given cache's shards, not to be
/// unpredictable, so there is no per-cache seed.
fn shard_hasher() -> &'static RandomState {
    static HASHER: OnceLock<RandomState> = OnceLock::new();
    HASHER.get_or_init(RandomState::new)
}

/// Returns which of `n` shards `key` belongs to.
///
/// `n` must be a power of two, as [`num_shards_for`] guarantees; the
/// reduction is a mask rather than a modulo.
pub(crate) fn shard_index_for<K: Hash + ?Sized>(key: &K, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    (shard_hasher().hash_one(key) as usize) & (n - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn num_shards_for_small_sizes_use_one_shard() {
        for size in [0, 1, 2, 5, 10, 100, SHARDING_THRESHOLD - 1] {
            assert_eq!(
                num_shards_for(size),
                1,
                "num_shards_for({size}) should be 1 below the sharding threshold"
            );
        }
    }

    #[test]
    fn num_shards_for_large_sizes_shard() {
        for size in [
            SHARDING_THRESHOLD,
            SHARDING_THRESHOLD + 1,
            LARGE_CACHE_SIZE,
            100_000,
            10_000_000,
        ] {
            assert!(
                num_shards_for(size) > 1,
                "num_shards_for({size}) should be > 1 at/above the sharding threshold"
            );
        }
    }

    #[test]
    fn num_shards_for_never_exceeds_max_shards() {
        assert!(num_shards_for(1 << 40) <= MAX_SHARDS);
    }

    #[test]
    fn num_shards_for_always_power_of_two() {
        for size in [
            0,
            1,
            2,
            7,
            100,
            SHARDING_THRESHOLD - 1,
            SHARDING_THRESHOLD,
            SHARDING_THRESHOLD + 1,
            5000,
            100_000,
            10_000_000,
            1 << 40,
        ] {
            let n = num_shards_for(size);
            assert!(n >= 1, "num_shards_for({size}) = {n}");
            assert_eq!(
                n & (n - 1),
                0,
                "num_shards_for({size}) = {n} is not a power of two"
            );
        }
    }

    #[test]
    fn shard_sizes_sum_to_total() {
        let cases = [
            (0u64, 1usize),
            (1, 1),
            (10, 1),
            (1024, 32),
            (1025, 32),
            (1030, 7),
            (7, 16),
        ];
        for (size, n) in cases {
            let sizes = shard_sizes(size, n);
            assert_eq!(sizes.len(), n);
            assert_eq!(sizes.iter().sum::<u64>(), size);
            let min = *sizes.iter().min().unwrap();
            let max = *sizes.iter().max().unwrap();
            assert!(
                max - min <= 1,
                "shard_sizes({size}, {n}) uneven: min={min} max={max}"
            );
        }
    }

    #[test]
    fn shard_index_for_single_shard_always_zero() {
        for key in ["a", "b", "some-longer-key", ""] {
            assert_eq!(shard_index_for(key, 1), 0);
        }
    }

    #[test]
    fn shard_index_for_in_range_and_distributed() {
        const N: usize = 8;
        const SAMPLES: usize = 100_000;
        let mut counts = [0usize; N];
        for i in 0..SAMPLES {
            let idx = shard_index_for(&i, N);
            assert!(idx < N, "shard_index_for({i}, {N}) = {idx}");
            counts[idx] += 1;
        }
        let expected = SAMPLES / N;
        for (i, count) in counts.iter().enumerate() {
            assert!(
                *count >= expected / 2 && *count <= expected * 2,
                "shard {i} got {count} of {SAMPLES} samples, expected roughly {expected}"
            );
        }
    }

    #[test]
    fn shard_index_for_covers_every_shard() {
        const N: usize = 16;
        let mut hit = [false; N];
        for i in 0..10_000 {
            let idx = shard_index_for(&i, N);
            assert!(idx < N, "shard_index_for({i}, {N}) = {idx}");
            hit[idx] = true;
        }
        for (i, seen) in hit.iter().enumerate() {
            assert!(*seen, "shard {i} never selected across 10000 keys");
        }
    }
}

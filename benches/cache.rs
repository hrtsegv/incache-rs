use std::hint::black_box;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use incache::{Cache, LfuCache, LruCache, MCache};

const CAPACITY: i32 = 10_000;
const OPERATIONS: usize = 250_000;

fn measure<C>(name: &str, cache: C)
where
    C: Cache<i32, i32> + Send + Sync + 'static,
{
    let start = Instant::now();
    for i in 0..OPERATIONS as i32 {
        cache.set(black_box(i % CAPACITY), black_box(i));
    }
    let set_elapsed = start.elapsed();

    let start = Instant::now();
    for i in 0..OPERATIONS as i32 {
        black_box(cache.get(&black_box(i % CAPACITY)));
    }
    let get_elapsed = start.elapsed();
    println!("{name}: sequential set={set_elapsed:?}, get={get_elapsed:?}");

    let cache = Arc::new(cache);
    let start = Instant::now();
    thread::scope(|scope| {
        for worker in 0..thread::available_parallelism().map_or(1, |n| n.get()) {
            let cache = Arc::clone(&cache);
            scope.spawn(move || {
                for i in 0..OPERATIONS {
                    let key = ((i + worker * OPERATIONS) as i32) % CAPACITY;
                    cache.set(black_box(key), black_box(i as i32));
                    black_box(cache.get(&key));
                }
            });
        }
    });
    println!("{name}: parallel set/get={:?}", start.elapsed());
}

fn main() {
    measure("LRU", LruCache::new(CAPACITY as u64));
    measure("LFU", LfuCache::new(CAPACITY as u64));
    measure(
        "Manual",
        MCache::new(CAPACITY as u64, std::time::Duration::ZERO),
    );
}

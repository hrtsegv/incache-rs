//! Coalesces concurrent calls for the same key into a single invocation of
//! the caller-supplied function, so a cache miss on a hot key does not
//! trigger a stampede of duplicate recomputation.
//!
//! This is the same pattern as `golang.org/x/sync/singleflight`. The map
//! lock is released before the function runs and re-acquired only to remove
//! the completed entry, so a slow function for one key never blocks callers
//! working on other keys.

use std::any::Any;
use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Arc, Condvar, Mutex};

pub(crate) struct FlightGroup<K, V> {
    mu: Mutex<HashMap<K, Arc<Call<V>>>>,
}

struct Call<V> {
    state: Mutex<CallState<V>>,
    cv: Condvar,
}

struct CallState<V> {
    done: bool,
    result: Option<Result<V, Arc<dyn Any + Send + Sync>>>,
}

impl<K, V> FlightGroup<K, V> {
    pub(crate) fn new() -> Self {
        Self {
            mu: Mutex::new(HashMap::new()),
        }
    }
}

impl<K, V> FlightGroup<K, V>
where
    K: Clone + Eq + Hash,
    V: Clone + Send,
{
    /// Runs `f` for `key`, or waits for and returns the result of an
    /// already in-flight call for the same key.
    ///
    /// `E` must be [`Clone`] so every waiter can receive the error. Go
    /// shares one `error` interface value; cloning is the equivalent that
    /// still gives each caller its own `Err`. Concurrent callers for the
    /// same key must use the same `E`.
    pub(crate) fn run<E, F>(&self, key: &K, f: F) -> Result<V, E>
    where
        E: Clone + Send + Sync + 'static,
        F: FnOnce() -> Result<V, E>,
    {
        let call = {
            let mut map = self.mu.lock().unwrap();
            if let Some(existing) = map.get(key).cloned() {
                drop(map);
                return wait::<V, E>(&existing);
            }
            let call = Arc::new(Call::new());
            map.insert(key.clone(), Arc::clone(&call));
            call
        };

        let mut guard = RunGuard {
            group: self,
            key: key.clone(),
            call: Arc::clone(&call),
            armed: true,
        };

        let result = f();
        finish(&call, &result);

        {
            let mut map = self.mu.lock().unwrap();
            map.remove(key);
        }
        guard.armed = false;
        result
    }
}

impl<V> Call<V> {
    fn new() -> Self {
        Self {
            state: Mutex::new(CallState {
                done: false,
                result: None,
            }),
            cv: Condvar::new(),
        }
    }
}

fn finish<V, E>(call: &Call<V>, result: &Result<V, E>)
where
    V: Clone,
    E: Clone + Send + Sync + 'static,
{
    let stored = match result {
        Ok(v) => Ok(v.clone()),
        Err(e) => Err(Arc::new(e.clone()) as Arc<dyn Any + Send + Sync>),
    };
    let mut state = call.state.lock().unwrap();
    state.result = Some(stored);
    state.done = true;
    call.cv.notify_all();
}

fn wait<V, E>(call: &Call<V>) -> Result<V, E>
where
    V: Clone,
    E: Clone + Send + Sync + 'static,
{
    let mut state = call.state.lock().unwrap();
    while !state.done {
        state = call.cv.wait(state).unwrap();
    }
    match &state.result {
        Some(Ok(v)) => Ok(v.clone()),
        Some(Err(err)) => {
            let e = err
                .downcast_ref::<E>()
                .expect("concurrent get_or_set calls for the same key used different error types")
                .clone();
            Err(e)
        }
        None => panic!("incache: compute function panicked while other callers were waiting"),
    }
}

struct RunGuard<'a, K, V>
where
    K: Eq + Hash,
{
    group: &'a FlightGroup<K, V>,
    key: K,
    call: Arc<Call<V>>,
    armed: bool,
}

impl<K, V> Drop for RunGuard<'_, K, V>
where
    K: Eq + Hash,
{
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.armed = false;
        {
            let mut state = self.call.state.lock().unwrap();
            if !state.done {
                state.done = true;
                self.call.cv.notify_all();
            }
        }
        if let Ok(mut map) = self.group.mu.lock() {
            map.remove(&self.key);
        }
    }
}

/// Shared `GetOrSet` body used by every cache type.
pub(crate) fn coalesced_get_or_set<K, V, E, G, S, F>(
    flight: &FlightGroup<K, V>,
    key: &K,
    get: G,
    store: S,
    compute: F,
) -> Result<V, E>
where
    K: Clone + Eq + Hash,
    V: Clone + Send,
    E: Clone + Send + Sync + 'static,
    G: Fn(&K) -> Option<V>,
    S: Fn(V),
    F: FnOnce() -> Result<V, E>,
{
    if let Some(v) = get(key) {
        return Ok(v);
    }

    flight.run(key, || {
        if let Some(v) = get(key) {
            return Ok(v);
        }
        let v = compute()?;
        store(v.clone());
        Ok(v)
    })
}

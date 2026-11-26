//! Thread-count handling shared by the library and the command line.

/// Run `f` on a rayon pool with `threads` workers; `0` means the global pool (all cores).
pub fn with_threads<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    if threads == 0 {
        f()
    } else {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("cannot start worker threads")
            .install(f)
    }
}

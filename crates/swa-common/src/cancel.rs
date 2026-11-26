//! Cooperative cancellation of long computations.
//!
//! A process-wide flag, checked at the start of every E-step chunk, Viterbi chunk, corpus chunk
//! and progress event. When it is set, [`check`] unwinds with a [`Cancelled`] payload (via
//! `resume_unwind`, so no panic message is printed); callers that started the work catch it with
//! `std::panic::catch_unwind` and look for the payload with [`is_cancelled`]. Rayon carries the
//! payload from worker threads to the thread that started the parallel operation.
//!
//! The flag is global: [`request`] stops every computation running in the process. Callers that
//! start a top-level computation hold an [`Operation`] (from [`begin`]) for its duration. The
//! flag is cleared when the first operation starts and when the last one ends, never in between,
//! so one call finishing or starting cannot erase a pending request for another that is still
//! running.

use std::any::Any;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

static FLAG: AtomicBool = AtomicBool::new(false);

/// Number of running [`Operation`]s. Changes to it and the clearing of the flag that goes with
/// them happen under this lock.
static RUNNING: Mutex<usize> = Mutex::new(0);

/// A running top-level computation; see [`begin`]. Dropping it ends the operation.
#[derive(Debug)]
#[must_use = "the operation ends when this is dropped"]
pub struct Operation(());

/// Register a running computation. If no other is running, a stale request is cleared first.
pub fn begin() -> Operation {
    let mut n = RUNNING.lock().unwrap_or_else(|e| e.into_inner());
    if *n == 0 {
        FLAG.store(false, Ordering::Relaxed);
    }
    *n += 1;
    Operation(())
}

impl Drop for Operation {
    fn drop(&mut self) {
        let mut n = RUNNING.lock().unwrap_or_else(|e| e.into_inner());
        *n -= 1;
        if *n == 0 {
            FLAG.store(false, Ordering::Relaxed);
        }
    }
}

/// Panic payload used to unwind a cancelled computation.
#[derive(Debug)]
pub struct Cancelled;

/// Ask running computations to stop at their next check.
pub fn request() {
    FLAG.store(true, Ordering::Relaxed);
}

/// Whether cancellation has been requested.
pub fn is_requested() -> bool {
    FLAG.load(Ordering::Relaxed)
}

/// Unwind with [`Cancelled`] if cancellation was requested.
#[inline]
pub fn check() {
    if FLAG.load(Ordering::Relaxed) {
        std::panic::resume_unwind(Box::new(Cancelled));
    }
}

/// Whether a caught panic payload is a [`Cancelled`] unwind.
pub fn is_cancelled(payload: &(dyn Any + Send)) -> bool {
    payload.is::<Cancelled>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::catch_unwind;

    // The flag is process-wide, so one test covers everything and runs the sequence in order.
    #[test]
    fn requests_survive_other_operations() {
        // Not requested: no unwind.
        let first = begin();
        assert!(catch_unwind(check).is_ok());
        // A request unwinds.
        request();
        assert!(is_cancelled(&*catch_unwind(check).unwrap_err()));
        // A second operation starts and finishes while the request is pending: the request
        // is still there afterwards, so the first operation still stops.
        {
            let _second = begin();
            assert!(is_requested());
        }
        assert!(is_requested());
        assert!(is_cancelled(&*catch_unwind(check).unwrap_err()));
        // The last operation ending clears it; a request left over with nothing running is
        // dropped when the next operation starts.
        drop(first);
        assert!(!is_requested());
        request();
        let _next = begin();
        assert!(!is_requested());
    }
}

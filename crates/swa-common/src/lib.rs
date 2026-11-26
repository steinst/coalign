//! swa-common: infrastructure shared by the statwordalign aligners.
//!
//! The modules are copied unchanged from `gizapp-core` (gizapp-revisited, commit `f187a97`), so
//! that every aligner reads corpora, assigns word ids, symmetrises and writes Pharaoh output in
//! exactly the same way. gizapp-revisited itself is not modified; keep the copies in sync by
//! hand if either side fixes a bug (see `README.md`).

pub mod cancel;
pub mod corpus;
pub mod symmetrize;

/// Crate version, taken from Cargo metadata.
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

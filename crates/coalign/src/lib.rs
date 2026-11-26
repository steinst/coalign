//! coalign: an association-based statistical word aligner.
//!
//! Corpus reading, vocabularies, symmetrisation and Pharaoh I/O come from [`swa_common`], so
//! this aligner sees exactly the same corpus as gizapp.

pub mod aggregate;
pub mod candidates;
pub mod classes;
pub mod cooc;
pub mod driver;
pub mod feedback;
pub mod fitness;
#[cfg(feature = "glossary")]
pub mod glossary;
pub mod input;
pub mod lexicon;
pub mod matrix;
pub mod metric;
pub mod model_io;
#[cfg(feature = "morph")]
pub mod morph;
pub mod pipeline;
pub mod project;
pub mod resources;
pub mod segment;
pub mod solve;
pub mod spans;
pub mod stems;
pub mod subword;
pub mod threads;
pub mod units;

pub use swa_common;

/// Crate version, taken from Cargo metadata.
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

//! Pure-Rust integral engines — the path that makes the critical scientific
//! chain fully in-house.
//!
//! Two engines, deliberately:
//!
//! - [`MdEngine`] (McMurchie-Davidson) handles general angular momentum and is
//!   the default.
//! - [`SOnlyEngine`] handles `l = 0` in closed form by an entirely different
//!   route. It is retained, not superseded: two independent implementations
//!   agreeing on s-type integrals is real evidence, where one implementation
//!   agreeing with itself is none. The cross-check is a test.

pub mod mcmurchie_davidson;
pub mod rys;
pub mod s_only;

pub use mcmurchie_davidson::{ClassProfile, MdEngine, MdKernelEngine};
pub(crate) use mcmurchie_davidson::{
    Interaction, QuartetScratch, ShellPairs, check_angular_momentum, eri_block, eri_block_with,
    eri_dense_with, potential_blocks, schwarz_bounds, schwarz_bounds_with, two_centre_block,
};
pub use s_only::SOnlyEngine;

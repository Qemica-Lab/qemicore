//! Dense and sparse tensors, deterministic reductions, contractions.
//!
//! The only crate permitted to touch BLAS or CUDA, so the
//! license audit for proprietary GPU code reduces to one crate and every other
//! crate gets acceleration by depending on this one.
//!
//! # Backend default: `faer`
//!
//! With bitwise determinism kept, defaulting to a *system*
//! BLAS would make the guarantee depend on whichever OpenBLAS the user's
//! distribution shipped — same input, same version, different machine,
//! different last bits. A pure-Rust backend is pinned in `Cargo.lock`, so the
//! reproducibility envelope travels with the code. OpenBLAS/MKL are opt-in
//! performance features that widen the envelope and are recorded in provenance
//! as part of the backend identity.
//!
//! # Conventions
//!
//! - **Column-major** for 2-D matrices that touch BLAS/LAPACK; explicit strides
//!   for rank >= 3. One convention, asserted in every constructor — mixed
//!   conventions are a permanent tax of transposes and the most common source of
//!   silently wrong numbers in a new quantum chemistry code.
//! - **Generic over [`scalar::Scalar`]** (`f64`, `f32`, [`complex::Complex`]) from the
//!   start: the simulator needs complex and the mixed-precision tier needs
//!   `f32`, and retrofitting either into an `f64`-only core means growing a
//!   parallel numeric stack.
//! - **All float reduction goes through [`reduce`]**. There is no other
//!   sanctioned path. Matrix products that need throughput go through
//!   [`gemm`], whose per-element chain is fixed by index exactly like a
//!   [`reduce`] tile, so it inherits the same bitwise guarantee.

pub mod backend;
pub mod basis;
pub mod complex;
pub mod contract;
pub mod dense;
pub mod dual;
pub mod fft;
pub mod gemm;
pub mod hermitian;
pub mod layout;
pub mod linalg;
pub mod mean_field;
pub mod operator;
pub mod quadrature;
pub mod reduce;
pub mod scalar;
pub mod sparse;
pub mod special;
pub mod spectral;
pub mod workspace;

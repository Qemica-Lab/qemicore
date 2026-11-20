//! The materials terms of the error budget: pseudopotential,
//! plane-wave cutoff, k-point sampling, supercell size, and the parameter
//! part of downfolding.
//!
//! A ground-state energy handed to a quantum algorithm from a periodic
//! calculation carries the approximations of the calculation that built its
//! Hamiltonian. Four of them have a kind in the budget
//! schema ([`TermKind`](qemicore_common::schema::error_term::TermKind)):
//!
//! - [`pseudopotential`] — frozen core and pseudisation against an
//!   all-electron calculation. Calibrated, once, by running this repository's
//!   plane-wave engine on a small set of elemental crystals and comparing their
//!   equations of state with the all-electron reference of the ACWF
//!   verification study ([`eos`]); the measured table is data under
//!   `data/acwf/`, and the term is an empirical quantile of it;
//! - [`convergence`] — cutoff, k-mesh and supercell, each estimated by
//!   extrapolating a short sequence of the user's own runs to its limit.
//!
//! [`eos`] is the measuring instrument both rest on for crystals: the
//! Birch–Murnaghan fit, and the three ways of comparing two equations of state
//! — Lejaeghere's Δ and the ACWF study's ε and ν.
//!
//! [`downfolding`] is a fifth term, of kind `Downfolding`: the downfold job
//! reports errors on the model's *parameters* (the convergence of `U` over
//! the screening sequences, the dropped hoppings), each in its own unit, and
//! that module turns them into an error on the model's ground-state energy by
//! differentiating a model solver — exact diagonalisation of a Hubbard
//! cluster or single-site DMFT — with respect to each parameter.
//!
//! # What is not here
//!
//! **The rest of the downfolding error.** The downfold job also reports the
//! error of the model as a model of its parent solid (`downfolding.total`)
//! with no number, because no larger subspace was run. [`downfolding`]
//! propagates the parameter errors it is given and nothing else; the subspace
//! truncation is not in its term. And its solvers are one-band: `U′` and `J`
//! of a multi-orbital model are refused, so for a multi-orbital downfold (the
//! four bond-centred functions of silicon) no term is built.

pub mod convergence;
pub mod downfolding;
pub mod eos;
pub mod pseudopotential;

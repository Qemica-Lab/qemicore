//! Cluster–continuum solvation: a few explicit solvent molecules inside a
//! continuum, for the ions a continuum alone gets wrong.
//!
//! # Why ions need it
//!
//! A continuum model's error is dominated by the first solvation shell of
//! ions: hydrogen bonds to an anion's lone pairs, or a cation's coordinated
//! waters, are short-range, directional and partly covalent, and a dielectric
//! with a fitted cavity reproduces them only on average. On aqueous ions this
//! leaves errors of several kcal/mol after the non-electrostatic terms that
//! bring neutrals to about one, and because a pKa or a redox potential always
//! pairs an ion with a neutral, every one of those kcal/mol becomes most of a
//! pKa unit. Treating the first shell quantum mechanically and the rest as a
//! continuum is the established remedy (Pliego and Riveros 2001; Kelly, Cramer
//! and Truhlar 2006; Bryantsev, Diallo and Goddard 2008).
//!
//! # The two halves
//!
//! - [`placement`] builds the explicit shells: given the solute and its
//!   electrostatic potential, it puts `n = 1 … N` waters at the most
//!   favourable hydrogen-bonding sites and returns several distinct
//!   arrangements per `n` for the caller to optimise and rank.
//! - [`cycle`] turns the per-species results of those calculations into the
//!   solute's solvation free energy, by both thermodynamic cycles, with every
//!   standard-state and solvent-concentration term computed and reported, the
//!   disagreement of the cycles as a model-form error term, and the change
//!   with `n` as a convergence error term.
//!
//! Neither half runs an electronic-structure calculation. The job layer runs
//! them in between; the steps are listed in [`cycle`]'s documentation.
//!
//! # Where the answer goes
//!
//! [`cycle::ClusterContinuum::solvation`] is an ordinary
//! [`crate::answers::solution::Solvation`] in the fixed-concentration
//! convention, so the solute enters [`crate::answers::acidity`] and
//! [`crate::answers::redox`] exactly as a continuum-only species would, and
//! the proton and electrode references stay the named, cited values of
//! [`crate::answers::references`].

pub mod cycle;
pub mod placement;

//! How wrong a seminumerical exchange is, said two ways.
//!
//! The quadrature error is not variational and has no computable bound, so it
//! is measured. [`analytic_error`] compares against an exact provider at one
//! density — the honest number, available only where an exact contraction is
//! affordable. [`grid_convergence`] compares two grid levels at one density —
//! available everywhere, and a statement about convergence rather than about
//! the error: when the error shrinks from level to level without changing
//! sign, the change between two levels is *smaller* than the coarser level's
//! error, by the finer level's. The tests record how the two compare.

use qemicore_basis::BasisSet;
use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_mol::Molecule;
use qemicore_scf::fock::Density;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::mean_field::TwoElectron;

use super::{Cosx, GridLevel, Settings, Symmetry, invalid, trace_product};

/// The seminumerical exchange of a density beside the exact one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnalyticComparison {
    /// Seminumerical exchange energy at full exchange, in Hartree.
    pub seminumerical: f64,
    /// The exact provider's exchange energy, in Hartree.
    pub analytic: f64,
    /// `seminumerical − analytic`, signed.
    pub energy_error: f64,
    /// Largest absolute difference of any exchange-matrix element, over
    /// every spin.
    pub matrix_error: f64,
}

/// The exchange energy of one density at two grid levels.
#[derive(Debug, Clone, PartialEq)]
pub struct GridConvergence {
    /// The working level, or `None` for a caller's grid.
    pub level: Option<GridLevel>,
    /// The level compared against.
    pub reference: Option<GridLevel>,
    /// Exchange energy at the working level, at full exchange, in Hartree.
    pub energy: f64,
    /// Exchange energy at the reference level, at full exchange.
    pub reference_energy: f64,
    /// `fraction × (reference_energy − energy)`, signed: what moving to the
    /// reference grid does to the total energy at this density.
    pub change: f64,
    /// Largest absolute change of any exchange-matrix element, unscaled.
    pub matrix_change: f64,
    /// `|change|` as a budget term: numeric, heuristic, and sourced as a
    /// measurement.
    pub term: ErrorTerm,
}

fn spins<'a>(density: &'a Density<'_>) -> (Vec<&'a Matrix<f64>>, f64) {
    match density {
        Density::Restricted(p) => (vec![*p], -0.25),
        Density::Unrestricted { alpha, beta } => (vec![*alpha, *beta], -0.5),
    }
}

/// Compare the seminumerical exchange of `density` with an exact provider's.
///
/// `exact` is asked for its general exchange contraction, once per spin
/// density; a dense or integral-direct [`qemicore_ints::Repulsion`] on the
/// same ordered basis is the intended one. A fitted provider would measure
/// the difference to RI-K, which is a different question.
///
/// # Errors
/// As [`Cosx::build`] and the provider's contraction; refuses an exact
/// exchange of the wrong shape.
pub fn analytic_error(
    ctx: &Ctx,
    cosx: &Cosx,
    exact: &dyn TwoElectron<Value = f64>,
    density: &Density<'_>,
) -> Result<AnalyticComparison> {
    let (matrices, prefactor) = spins(density);
    let built = cosx.build(ctx, &matrices, Symmetry::Symmetric)?;
    let (mut seminumerical, mut analytic, mut matrix_error) = (0.0, 0.0, 0.0_f64);
    for (p, k) in matrices.iter().zip(&built.exchange) {
        let reference = exact.build_exchange_general(ctx, p)?;
        if reference.rows() != cosx.nbf() || reference.cols() != cosx.nbf() {
            return Err(invalid(
                "exact",
                "the exact provider's basis is not the seminumerical exchange's",
            ));
        }
        seminumerical += prefactor * trace_product(p, k);
        analytic += prefactor * trace_product(p, &reference);
        matrix_error = matrix_error.max(k.axpy(-1.0, &reference)?.max_abs());
    }
    Ok(AnalyticComparison {
        seminumerical,
        analytic,
        energy_error: seminumerical - analytic,
        matrix_error,
    })
}

/// The exchange of `density` on two prepared grids, and their difference as
/// a term scaled by the exact-exchange `fraction` of the calculation.
///
/// # Errors
/// As [`Cosx::build`]; refuses two handles on different bases and a fraction
/// outside `(0, 1]`.
pub fn between(
    ctx: &Ctx,
    working: &Cosx,
    reference: &Cosx,
    density: &Density<'_>,
    fraction: f64,
) -> Result<GridConvergence> {
    if working.nbf() != reference.nbf() {
        return Err(invalid("reference", "the two grids carry different bases"));
    }
    if !(fraction.is_finite() && fraction > 0.0 && fraction <= 1.0) {
        return Err(invalid(
            "fraction",
            format!("an exact-exchange fraction must lie in (0, 1], got {fraction}"),
        ));
    }
    let (matrices, prefactor) = spins(density);
    let coarse = working.build(ctx, &matrices, Symmetry::Symmetric)?;
    let fine = reference.build(ctx, &matrices, Symmetry::Symmetric)?;
    let (mut energy, mut reference_energy, mut matrix_change) = (0.0, 0.0, 0.0_f64);
    for ((p, a), b) in matrices.iter().zip(&coarse.exchange).zip(&fine.exchange) {
        energy += prefactor * trace_product(p, a);
        reference_energy += prefactor * trace_product(p, b);
        matrix_change = matrix_change.max(a.axpy(-1.0, b)?.max_abs());
    }
    let change = fraction * (reference_energy - energy);
    let name = |level: Option<GridLevel>| {
        level.map_or_else(
            || "a caller's grid".to_owned(),
            |l| format!("level {}", l.number()),
        )
    };
    let mut term = ErrorTerm::symmetric(TermKind::Numeric, change, ConfidenceBasis::Heuristic);
    term.source = Some(format!(
        "seminumerical exchange: measured change of the exchange energy between {} ({} points) \
         and {} ({} points) at the converged density, scaled by the exact-exchange fraction \
         {fraction}; a measurement, not a bound",
        name(working.level()),
        working.points(),
        name(reference.level()),
        reference.points(),
    ));
    Ok(GridConvergence {
        level: working.level(),
        reference: reference.level(),
        energy,
        reference_energy,
        change,
        matrix_change,
        term,
    })
}

/// Build the exchange grids of two native levels for `mol` and compare the
/// exchange of `density` on them.
///
/// `settings` names the working level, the fitting and the screening; the
/// reference grid differs in level only.
///
/// # Errors
/// As [`Cosx::new`] and [`between`]; refuses a reference level equal to the
/// working one.
pub fn grid_convergence(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Density<'_>,
    settings: Settings,
    reference: GridLevel,
    fraction: f64,
) -> Result<GridConvergence> {
    if reference == settings.level {
        return Err(invalid(
            "reference",
            "the reference level is the working level; the change would be zero by construction",
        ));
    }
    let working = Cosx::new(ctx, mol, basis, settings)?;
    let finer = Cosx::new(
        ctx,
        mol,
        basis,
        Settings {
            level: reference,
            ..settings
        },
    )?;
    between(ctx, &working, &finer, density, fraction)
}

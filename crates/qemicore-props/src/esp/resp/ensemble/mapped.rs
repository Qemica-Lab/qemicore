//! Explicit per-conformer RESP charges, with optional caller-declared sharing.
//!
//! Unlike the shared-charge parent API, every atom/conformer starts independent.
//! Each stage minimizes `0.5 Σ_c w_c ||V_c-A_c q_c||²` plus
//! `a Σ_c w_c Σ_heavy (hypot(q_ci,b)-b)`, subject to each conformer's total charge
//! and explicit equality classes. Weights sum to one; point counts do not
//! normalize the objective. Fully shared variables recover the parent's
//! mathematical objective, while untied conformers recover independent fits.
//! This is an explicit native convention, not AMBER/OpenFF protocol equivalence.

use super::{Conformer, Density, MAX_POINTS, Residual, Samples};
use crate::esp::resp::{self, invalid, numeric};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_mol::Molecule;
use qemicore_tensor::workspace::Reservation;

mod constraints;
mod planning;
mod solve;

pub use planning::{Plan, plan};

#[cfg(test)]
mod tests;

/// Versioned variable, restraint-weighting and constraint convention.
pub const METHOD: &str = "mapped-conformer-two-stage-resp/1";
/// Maximum independent charge variables in either dense fitting stage.
pub const MAX_VARIABLES: usize = 512;

const MAPPING_BYTES: u64 = 4 << 20;

fn solve_workspace(atoms: usize, conformers: usize, variables: usize) -> u64 {
    (1 << 20)
        + 192 * ((variables + conformers) as u64).pow(2)
        + 128 * (atoms * conformers) as u64
        + 16 * (atoms as u64).pow(2)
}

/// An explicit zero-based atom in an explicitly ordered conformer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Site {
    /// Conformer index in the supplied slice.
    pub conformer: usize,
    /// Atom index within that conformer.
    pub atom: usize,
}

/// Independent first-stage variables unless explicitly tied by a class.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Settings {
    /// Disjoint same-element classes, possibly spanning multiple conformers.
    pub stage_one_equivalences: Vec<Vec<Site>>,
    /// Sites refitted in stage two; all others retain their own stage-one bits.
    pub stage_two_free: Vec<Site>,
    /// Disjoint classes of free sites; stage-one ties are not inherited.
    pub stage_two_equivalences: Vec<Vec<Site>>,
}

/// One joint constrained solution with actual per-conformer charge vectors.
#[derive(Debug, Clone, PartialEq)]
pub struct Stage {
    /// Charges in conformer/atom input order, in elementary charges.
    pub charges: Vec<Vec<f64>>,
    /// Number of nonlinear bordered solves; zero for a skipped second stage.
    pub iterations: usize,
    /// Absolute spectral condition ratio of the last nonredundant bordered solve.
    pub conditioning: Option<f64>,
    /// Number of independent free-charge variables in this stage.
    pub variables: usize,
    /// Numerically independent molecular-charge equations in the solved system.
    pub constraint_rank: usize,
    /// Maximum scaled nonlinear stationarity residual, not an accuracy bound.
    pub stationarity: f64,
    /// Signed fitted-minus-molecular charge for every original conformer equation.
    pub charge_residuals: Vec<f64>,
    /// Weighted global potential RMS, divided by the weighted point count.
    pub rms: f64,
    /// Global RMS divided by the weighted potential RMS.
    pub relative_rms: f64,
}

/// Both stages and geometry-specific diagnostics for an explicit variable map.
#[derive(Debug, Clone, PartialEq)]
pub struct Fit {
    /// Versioned numerical convention.
    pub method: &'static str,
    /// Sorted validated explicit settings, without inferred chemical choices.
    pub settings: Settings,
    /// Independent or tied first-stage charges.
    pub stage_one: Stage,
    /// Final charges, preserving every frozen site's first-stage bits.
    pub stage_two: Stage,
    /// True only when no site was selected for the second solve.
    pub stage_two_skipped: bool,
    /// Normalized weights, sample counts, unweighted residuals and final dipoles.
    pub conformers: Vec<Conformer>,
}

/// Fit explicit conformer-specific charge variables to borrowed potentials.
///
/// Ordered elements, charge and multiplicity must match. Atom correspondence,
/// equivalences and stage-two selection are assertions, not inferred chemistry.
/// Scratch and bounded returned-data construction are admitted during the call;
/// the caller owns the returned vectors after the reservation is released.
///
/// # Errors
/// Refuses malformed/oversized inputs, more than 512 variables in either stage,
/// invalid classes, inconsistent or numerically ambiguous constraints, singular
/// or unconverged systems and nonfinite arithmetic. Propagates cancellation and
/// memory refusal, without a partial fit or post-fit charge renormalization.
pub fn fit_samples(ctx: &Ctx, samples: &[Samples<'_>], settings: &Settings) -> Result<Fit> {
    ctx.check_cancelled()?;
    let _mapping = Reservation::new(ctx, MAPPING_BYTES)?;
    let (_, weights) = super::validate(
        samples.iter().map(|s| (s.molecule, s.weight)),
        samples.len(),
        &empty_settings(),
    )?;
    let mut total = 0_usize;
    for s in samples {
        if s.points.is_empty() || s.points.len() != s.potential.len() {
            return Err(invalid(
                "samples",
                "each conformer needs matching nonempty samples",
            ));
        }
        total = total
            .checked_add(s.points.len())
            .filter(|&v| v <= MAX_POINTS)
            .ok_or_else(|| invalid("samples", "ensemble exceeds 4194304 samples"))?;
    }
    let mols: Vec<_> = samples.iter().map(|s| s.molecule).collect();
    let settings = canonical(&mols, settings)?;
    let first = solve::Layout::new(&mols, &weights, None, &settings.stage_one_equivalences)?;
    let second = solve::Layout::new(
        &mols,
        &weights,
        Some(&settings.stage_two_free),
        &settings.stage_two_equivalences,
    )?;
    let n = mols[0].atoms.len();
    let _solve = Reservation::new(
        ctx,
        solve_workspace(n, samples.len(), first.variables().max(second.variables())),
    )?;
    let previous = vec![vec![0.0; n]; samples.len()];
    let stage_one = solve::run(
        ctx,
        samples,
        &weights,
        &first,
        &previous,
        resp::STAGE_ONE_STRENGTH,
    )?;
    let skipped = settings.stage_two_free.is_empty();
    let stage_two = if skipped {
        let mut result = stage_one.clone();
        result.iterations = 0;
        result.conditioning = None;
        result.variables = 0;
        result.constraint_rank = 0;
        result.stationarity = 0.0;
        result
    } else {
        solve::run(
            ctx,
            samples,
            &weights,
            &second,
            &stage_one.charges,
            resp::STAGE_TWO_STRENGTH,
        )?
    };
    let mut fit = Fit {
        method: METHOD,
        settings,
        stage_one,
        stage_two,
        stage_two_skipped: skipped,
        conformers: Vec::with_capacity(samples.len()),
    };
    report(ctx, samples, &weights, &mut fit)?;
    Ok(fit)
}

/// Generate native surfaces and potentials from borrowed conformer densities.
///
/// No SCF, external engine, download or geometry/atom mapping is performed.
/// Uses the same variable, weight and resource limits as [`fit_samples`].
///
/// # Errors
/// Propagates the sample-fit contract, malformed density/basis, surface bounds,
/// native integral errors, cancellation and memory refusal.
pub fn fit_densities(ctx: &Ctx, densities: &[Density<'_>], settings: &Settings) -> Result<Fit> {
    ctx.check_cancelled()?;
    let _mapping = Reservation::new(ctx, MAPPING_BYTES)?;
    let (_, weights) = super::validate(
        densities.iter().map(|d| (d.molecule, d.weight)),
        densities.len(),
        &empty_settings(),
    )?;
    let mols: Vec<_> = densities.iter().map(|d| d.molecule).collect();
    let checked = canonical(&mols, settings)?;
    solve::Layout::new(&mols, &weights, None, &checked.stage_one_equivalences)?;
    solve::Layout::new(
        &mols,
        &weights,
        Some(&checked.stage_two_free),
        &checked.stage_two_equivalences,
    )?;
    for d in densities {
        resp::validate_density(d.molecule, d.basis, d.density)?;
    }
    let _surfaces = Reservation::new(
        ctx,
        resp::workspace::surface_bytes(mols[0].len(), mols.len())?,
    )?;
    let mut owned = Vec::with_capacity(densities.len());
    let mut points_count = 0_usize;
    for d in densities {
        ctx.check_cancelled()?;
        let radii = crate::esp::exclusion_radii(d.molecule)?;
        let points = crate::esp::connolly_points_checked(Some(ctx), d.molecule, &radii)?;
        points_count = points_count
            .checked_add(points.len())
            .filter(|&v| v <= MAX_POINTS)
            .ok_or_else(|| invalid("samples", "ensemble exceeds 4194304 generated samples"))?;
        let potential =
            crate::esp::molecular_potential(ctx, d.molecule, d.basis, d.density, &points)?;
        owned.push((points, potential));
    }
    let samples: Vec<_> = densities
        .iter()
        .zip(&owned)
        .map(|(d, (points, potential))| Samples {
            molecule: d.molecule,
            points,
            potential,
            weight: d.weight,
        })
        .collect();
    fit_samples(ctx, &samples, &checked)
}

fn empty_settings() -> resp::Settings {
    resp::Settings {
        stage_one_equivalences: vec![],
        stage_two_free: vec![],
        stage_two_equivalences: vec![],
    }
}

fn canonical(mols: &[&Molecule], settings: &Settings) -> Result<Settings> {
    let count = mols.len() * mols[0].atoms.len();
    let indices = |input: &[Site]| -> Result<Vec<Site>> {
        if input.len() > count
            || input
                .iter()
                .any(|s| s.conformer >= mols.len() || s.atom >= mols[0].atoms.len())
        {
            return Err(invalid(
                "mapped",
                "site index or list length is out of range",
            ));
        }
        let mut sorted = input.to_vec();
        sorted.sort_unstable();
        if sorted.windows(2).any(|w| w[0] == w[1]) {
            return Err(invalid("mapped", "duplicate site indices"));
        }
        Ok(sorted)
    };
    let free = indices(&settings.stage_two_free)?;
    let classes = |input: &[Vec<Site>], second: bool| -> Result<Vec<Vec<Site>>> {
        if input.len() > count / 2 {
            return Err(invalid("mapped", "too many disjoint classes"));
        }
        let mut seen = vec![false; count];
        let mut result = Vec::with_capacity(input.len());
        for group in input {
            let group = indices(group)?;
            if group.len() < 2 {
                return Err(invalid("mapped", "classes need at least two sites"));
            }
            let z = mols[group[0].conformer].atoms[group[0].atom].z;
            for s in &group {
                let i = s.conformer * mols[0].atoms.len() + s.atom;
                if seen[i]
                    || mols[s.conformer].atoms[s.atom].z != z
                    || (second && free.binary_search(s).is_err())
                {
                    return Err(invalid(
                        "mapped",
                        "classes must be disjoint, same-element and free in stage two",
                    ));
                }
                seen[i] = true;
            }
            result.push(group);
        }
        result.sort();
        Ok(result)
    };
    Ok(Settings {
        stage_one_equivalences: classes(&settings.stage_one_equivalences, false)?,
        stage_two_equivalences: classes(&settings.stage_two_equivalences, true)?,
        stage_two_free: free,
    })
}

fn report(ctx: &Ctx, samples: &[Samples<'_>], weights: &[f64], fit: &mut Fit) -> Result<()> {
    let (mut errors, mut reference, mut points) = ([0.0; 2], 0.0, 0.0);
    for (c, (s, &weight)) in samples.iter().zip(weights).enumerate() {
        let mut residuals = Vec::with_capacity(2);
        for (i, stage) in [&fit.stage_one, &fit.stage_two].into_iter().enumerate() {
            let mut local = resp::Stage {
                charges: stage.charges[c].clone(),
                iterations: stage.iterations,
                conditioning: stage.conditioning,
                stationarity: stage.stationarity,
                charge_residual: stage.charge_residuals[c],
                rms: 0.0,
                relative_rms: 0.0,
            };
            let (error, norm) =
                resp::diagnostics(ctx, s.molecule, s.points, s.potential, &mut local)?;
            errors[i] += weight * error;
            if i == 0 {
                reference += weight * norm;
            }
            residuals.push(Residual {
                rms: local.rms,
                relative_rms: local.relative_rms,
            });
        }
        points += weight * s.points.len() as f64;
        let dipole_au = crate::esp::charge_dipole(s.molecule, &fit.stage_two.charges[c]);
        if dipole_au.iter().any(|v| !v.is_finite()) {
            return Err(numeric("nonfinite mapped conformer dipole"));
        }
        fit.conformers.push(Conformer {
            weight,
            points: s.points.len(),
            stage_one: residuals[0],
            stage_two: residuals[1],
            dipole_au,
        });
    }
    if errors
        .iter()
        .chain([&reference, &points])
        .any(|v| !v.is_finite())
        || points <= 0.0
    {
        return Err(numeric("nonfinite mapped ensemble residual norms"));
    }
    for (stage, error) in [&mut fit.stage_one, &mut fit.stage_two]
        .into_iter()
        .zip(errors)
    {
        stage.rms = (error / points).sqrt();
        stage.relative_rms = stage.rms / (reference / points).sqrt().max(f64::MIN_POSITIVE);
        if !stage.rms.is_finite() || !stage.relative_rms.is_finite() {
            return Err(numeric("nonfinite mapped residual diagnostics"));
        }
    }
    Ok(())
}

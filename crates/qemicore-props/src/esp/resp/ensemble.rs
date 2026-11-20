//! Joint two-stage fits with one charge vector shared by all conformers.
//!
//! Positive caller weights are normalized to sum to one. In each stage the
//! objective is `0.5 Σ_c w_c Σ_k (V_ck - A_ck q)² + a Σ_heavy (hypot(q,b)-b)`.
//! Sample counts are NOT normalized per conformer: more points contribute more
//! information. Replicating an identical conformer with split weight does not
//! change the mathematical objective or weaken the restraint. This convention
//! is explicit, not a claim of AMBER/OpenFF multiconformer equivalence.
//!
//! Atom index is the asserted correspondence across conformers. Ordered elements,
//! charge and multiplicity must match; no chemical identity, stereochemistry,
//! conformer generation or atom mapping is inferred. Constraints may be supplied
//! manually or taken from [`super::assign_topology`]. Both stages share charges
//! across ALL conformers, including hydrogens in stage one.

use super::{Settings, Stage, diagnostics, fit_normal, invalid, normal_equations, numeric};
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, reduce, workspace::Reservation};

/// Explicit independent and tied charge variables across conformers.
pub mod mapped;

/// Versioned shared-charge and normalized-weight convention.
pub const METHOD: &str = "shared-conformer-two-stage-resp/1";
/// Maximum number of conformers in a joint reference fit.
pub const MAX_CONFORMERS: usize = 64;
/// Maximum total supplied/generated samples, bounding reference work.
pub const MAX_POINTS: usize = 4_194_304;

/// One conformer's borrowed potential and explicit correspondence by atom index.
#[derive(Debug, Clone, Copy)]
pub struct Samples<'a> {
    /// H–Kr geometry in bohr, in the shared atom order.
    pub molecule: &'a Molecule,
    /// Finite bohr points, none coincident with a nucleus.
    pub points: &'a [[f64; 3]],
    /// Potential in Hartree per unit probe charge at each point.
    pub potential: &'a [f64],
    /// Positive finite relative weight, normalized by the fitting API.
    pub weight: f64,
}

/// One conformer's supplied spin-summed density; no SCF is launched.
#[derive(Debug, Clone, Copy)]
pub struct Density<'a> {
    /// Geometry in the shared atom order.
    pub molecule: &'a Molecule,
    /// Native AO basis for this geometry.
    pub basis: &'a BasisSet,
    /// Finite symmetric spin-summed density in native AO order.
    pub density: &'a Matrix<f64>,
    /// Positive finite relative weight.
    pub weight: f64,
}

/// Unweighted potential diagnostics on one conformer's samples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Residual {
    /// RMS potential residual in Hartree per unit probe charge.
    pub rms: f64,
    /// RMS residual divided by this conformer's potential RMS.
    pub relative_rms: f64,
}

/// Per-conformer diagnostics; charge-vector semantics belong to the owning fit.
#[derive(Debug, Clone, PartialEq)]
pub struct Conformer {
    /// Normalized positive weight used in the objective.
    pub weight: f64,
    /// Number of samples from this conformer.
    pub points: usize,
    /// Stage-one residual against this conformer's potential.
    pub stage_one: Residual,
    /// Stage-two residual against this conformer's potential.
    pub stage_two: Residual,
    /// Final fitted dipole about this conformer's centre of nuclear charge.
    pub dipole_au: [f64; 3],
}

/// Joint charges, shared constraints and geometry-specific diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct Fit {
    /// Explicit algorithm/weighting identity.
    pub method: &'static str,
    /// Canonical chemical constraints, shared across conformers.
    pub settings: Settings,
    /// Diagnostics in the caller's conformer order, which fixes summation order.
    pub conformers: Vec<Conformer>,
    /// Shared stage-one charges and weighted global residual diagnostics.
    pub stage_one: Stage,
    /// Shared final charges; frozen atoms preserve the stage-one bits.
    pub stage_two: Stage,
    /// Empty free list means no second solve was performed.
    pub stage_two_skipped: bool,
}

/// Fit one shared atomic-charge vector to all supplied conformer potentials.
///
/// Accumulates one normal matrix per conformer in fixed order, without storing
/// the points-by-atoms design matrix. Positive weights are scale-normalized;
/// underflow to zero is refused. Global RMS is
/// `sqrt(Σ w_c Σ residual_ck² / Σ w_c N_c)`; individual diagnostics are unweighted.
///
/// # Errors
/// Refuses empty/oversized ensembles, invalid weights, mismatched ordered
/// elements/charge/spin, malformed samples or constraints, singular or
/// unconverged solves and nonfinite arithmetic. Propagates cancellation and
/// memory refusal; no partial fit escapes.
pub fn fit_samples(ctx: &Ctx, samples: &[Samples<'_>], settings: &Settings) -> Result<Fit> {
    ctx.check_cancelled()?;
    let (settings, weights) = validate(
        samples.iter().map(|s| (s.molecule, s.weight)),
        samples.len(),
        settings,
    )?;
    let mut total = 0_usize;
    for s in samples {
        if s.points.is_empty() || s.points.len() != s.potential.len() {
            return Err(invalid(
                "samples",
                "each conformer needs nonempty matching samples",
            ));
        }
        total = total
            .checked_add(s.points.len())
            .filter(|&n| n <= MAX_POINTS)
            .ok_or_else(|| invalid("samples", "ensemble exceeds 4194304 samples"))?;
    }
    let mol = samples[0].molecule;
    let n = mol.atoms.len();
    let _memory = Reservation::new(
        ctx,
        super::workspace::shared_sample_bytes(n, samples.len())?,
    )?;
    let mut a = vec![0.0; n * n];
    let mut b = vec![0.0; n];
    for (s, &weight) in samples.iter().zip(&weights) {
        ctx.check_cancelled()?;
        let (local_a, local_b) = normal_equations(ctx, s.molecule, s.points, s.potential)?;
        for (sum, value) in a.iter_mut().zip(local_a) {
            *sum += weight * value;
        }
        for (sum, value) in b.iter_mut().zip(local_b) {
            *sum += weight * value;
        }
    }
    if a.iter().chain(&b).any(|v| !v.is_finite()) {
        return Err(numeric("nonfinite ensemble normal equations"));
    }
    let (stage_one, stage_two, stage_two_skipped) = fit_normal(ctx, mol, &a, &b, &settings)?;
    let mut result = Fit {
        method: METHOD,
        settings,
        conformers: Vec::with_capacity(samples.len()),
        stage_one,
        stage_two,
        stage_two_skipped,
    };
    report(ctx, samples, &weights, &mut result)?;
    Ok(result)
}

/// Generate native surfaces/potentials from each supplied density and fit jointly.
///
/// Each density uses its own geometry and basis. Surfaces are retained under a
/// conservative combined memory reservation; no chemistry runtime, data file,
/// network access or SCF calculation is needed. The same bounds and weight
/// convention as [`fit_samples`] apply.
///
/// # Errors
/// Propagates the joint fitting contract, invalid density/basis, native integral
/// failures, sample/work bounds, cancellation and memory refusal.
pub fn fit_densities(ctx: &Ctx, densities: &[Density<'_>], settings: &Settings) -> Result<Fit> {
    ctx.check_cancelled()?;
    validate(
        densities.iter().map(|d| (d.molecule, d.weight)),
        densities.len(),
        settings,
    )?;
    for d in densities {
        super::validate_density(d.molecule, d.basis, d.density)?;
    }
    let _surfaces = Reservation::new(
        ctx,
        super::workspace::surface_bytes(densities[0].molecule.len(), densities.len())?,
    )?;
    let mut owned = Vec::with_capacity(densities.len());
    let mut count = 0_usize;
    for d in densities {
        ctx.check_cancelled()?;
        let radii = super::super::exclusion_radii(d.molecule)?;
        let points = super::super::connolly_points_checked(Some(ctx), d.molecule, &radii)?;
        count = count
            .checked_add(points.len())
            .filter(|&n| n <= MAX_POINTS)
            .ok_or_else(|| invalid("samples", "ensemble exceeds 4194304 generated samples"))?;
        let potential =
            super::super::molecular_potential(ctx, d.molecule, d.basis, d.density, &points)?;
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
    fit_samples(ctx, &samples, settings)
}

fn validate<'a>(
    input: impl Iterator<Item = (&'a Molecule, f64)>,
    count: usize,
    settings: &Settings,
) -> Result<(Settings, Vec<f64>)> {
    if !(1..=MAX_CONFORMERS).contains(&count) {
        return Err(invalid("conformers", "expected 1 through 64 conformers"));
    }
    let mut first: Option<&Molecule> = None;
    let mut canonical = None;
    let mut weights = Vec::with_capacity(count);
    for (mol, weight) in input {
        let current = settings.canonical(mol)?;
        if let Some(reference) = first {
            if mol.charge != reference.charge
                || mol.multiplicity != reference.multiplicity
                || !mol
                    .atoms
                    .iter()
                    .map(|a| a.z)
                    .eq(reference.atoms.iter().map(|a| a.z))
            {
                return Err(invalid(
                    "conformers",
                    "ordered elements, charge and multiplicity must match",
                ));
            }
        } else {
            first = Some(mol);
            canonical = Some(current);
        }
        if !weight.is_finite() || weight <= 0.0 {
            return Err(invalid(
                "weights",
                "conformer weights must be positive and finite",
            ));
        }
        weights.push(weight);
    }
    let maximum = weights.iter().copied().fold(0.0_f64, f64::max);
    for w in &mut weights {
        *w /= maximum;
    }
    let sum = reduce::sum(&weights);
    for w in &mut weights {
        *w /= sum;
        if *w == 0.0 {
            return Err(invalid("weights", "normalized weight underflow"));
        }
    }
    Ok((
        canonical.ok_or_else(|| invalid("conformers", "empty ensemble"))?,
        weights,
    ))
}

fn report(ctx: &Ctx, samples: &[Samples<'_>], weights: &[f64], result: &mut Fit) -> Result<()> {
    let (mut errors, mut reference, mut points) = ([0.0; 2], 0.0, 0.0);
    for (s, &weight) in samples.iter().zip(weights) {
        let mut one = result.stage_one.clone();
        let mut two = result.stage_two.clone();
        let (e1, v2) = diagnostics(ctx, s.molecule, s.points, s.potential, &mut one)?;
        let (e2, _) = diagnostics(ctx, s.molecule, s.points, s.potential, &mut two)?;
        errors[0] += weight * e1;
        errors[1] += weight * e2;
        reference += weight * v2;
        points += weight * s.points.len() as f64;
        let dipole_au = super::super::charge_dipole(s.molecule, &two.charges);
        if dipole_au.iter().any(|v| !v.is_finite()) {
            return Err(numeric("nonfinite conformer dipole"));
        }
        result.conformers.push(Conformer {
            weight,
            points: s.points.len(),
            stage_one: Residual {
                rms: one.rms,
                relative_rms: one.relative_rms,
            },
            stage_two: Residual {
                rms: two.rms,
                relative_rms: two.relative_rms,
            },
            dipole_au,
        });
    }
    if errors
        .iter()
        .chain([&reference, &points])
        .any(|v| !v.is_finite())
        || points <= 0.0
    {
        return Err(numeric("nonfinite ensemble residual norms"));
    }
    for (stage, error) in [&mut result.stage_one, &mut result.stage_two]
        .into_iter()
        .zip(errors)
    {
        stage.rms = (error / points).sqrt();
        stage.relative_rms = stage.rms / (reference / points).sqrt().max(f64::MIN_POSITIVE);
        if !stage.rms.is_finite() || !stage.relative_rms.is_finite() {
            return Err(numeric("nonfinite ensemble residual diagnostics"));
        }
    }
    Ok(())
}

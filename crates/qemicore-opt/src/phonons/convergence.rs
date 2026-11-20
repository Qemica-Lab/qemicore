//! Supercell-size convergence, as a measured term.
//!
//! The error of a finite supercell is the interaction it folds back, and
//! nothing computed inside one supercell bounds it. What can be had is a
//! *measurement*: the same quantities from two supercells, and their
//! difference. [`compare`] takes force constants from a smaller and a larger
//! supercell of one crystal, evaluates both at a stated set of wave vectors
//! and on a stated mesh, and reports the change — as plain numbers, and as
//! error terms of kind [`TermKind::Supercell`] in the form the workflow's
//! cutoff and k-point ladders use: the basis is
//! [`ConfidenceBasis::Calibrated`], the source says it is a difference of two
//! runs, and no coverage is claimed.
//!
//! The change between two rungs is not a bound on the distance of the larger
//! one from the converged answer. Nothing here extrapolates, and no term is
//! produced unless two supercells were actually run.
//!
//! The displacement amplitude is a second rung of the same matrix:
//! [`compare_amplitudes`] measures two sets of
//! force constants of one supercell differenced or fitted at two
//! displacements, as a term of kind [`TermKind::Numeric`] — force noise at
//! small amplitude and anharmonicity at large one are both invisible from a
//! single run.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::units::WAVENUMBERS_PER_HARTREE;
use qemicore_common::{QError, Result};

use super::force_constants::ForceConstants;
use super::{dynamical, mesh, thermo};

/// Largest number of probe wave vectors.
pub const MAX_PROBE_POINTS: usize = 10_000;

/// Where the two supercells are compared.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Probe<'a> {
    /// Wave vectors, reduced coordinates, at which every frequency is
    /// compared. At least one.
    pub points: &'a [[f64; 3]],
    /// Mesh the free energies of both are evaluated on.
    pub mesh: [usize; 3],
    /// Temperatures, Kelvin, at which the free energy is compared.
    pub temperatures: &'a [f64],
    /// Zero-mode threshold of the thermodynamics, cm⁻¹; see
    /// [`thermo::ZERO_WAVENUMBER`].
    pub zero_wavenumber: f64,
}

/// The change of the free energy at one temperature.
#[derive(Debug, Clone, PartialEq)]
pub struct FreeEnergyChange {
    /// Temperature, Kelvin.
    pub temperature: f64,
    /// `F` of the larger supercell minus `F` of the smaller, Hartree per
    /// primitive cell.
    pub change: f64,
    /// The same as a measured supercell term, Hartree per primitive cell.
    pub term: ErrorTerm,
}

/// What changed between two supercells.
#[derive(Debug, Clone, PartialEq)]
pub struct Convergence {
    /// Matrix of the smaller supercell.
    pub smaller: [[i32; 3]; 3],
    /// Matrix of the larger supercell.
    pub larger: [[i32; 3]; 3],
    /// Largest `|ħω_larger − ħω_smaller|` over every mode at every probe
    /// point, Hartree. Modes are paired in ascending order at each point.
    pub frequency_change: f64,
    /// The probe point and mode index where that change occurs.
    pub frequency_change_at: ([f64; 3], usize),
    /// Root mean square of the change over the same set, Hartree.
    pub frequency_change_rms: f64,
    /// The largest change as a measured supercell term on a phonon quantum,
    /// Hartree.
    pub frequency_term: ErrorTerm,
    /// The change of the vibrational free energy at each temperature; empty
    /// when [`Convergence::free_energy_refused`] says why.
    pub free_energy: Vec<FreeEnergyChange>,
    /// Why no free-energy change is reported: either supercell has imaginary
    /// modes on the mesh, and a difference of two sums over different sets of
    /// modes measures nothing.
    pub free_energy_refused: Option<String>,
    /// What neither supercell's results contain.
    pub omitted: Vec<String>,
}

/// Measure the change of frequencies and free energy between two supercells
/// of one crystal.
///
/// # Errors
/// [`QError::InvalidInput`] when the two sets are not of the same primitive
/// crystal and masses, when `larger` does not hold more cells than `smaller`,
/// or for an empty or oversized probe; and whatever the mesh, the
/// thermodynamics and the diagonalisation return.
pub fn compare(
    ctx: &Ctx,
    smaller: &ForceConstants,
    larger: &ForceConstants,
    probe: &Probe<'_>,
) -> Result<Convergence> {
    ctx.check_cancelled()?;
    let invalid = |message: String| QError::InvalidInput {
        field: "phonons.convergence".into(),
        message,
    };
    if smaller.supercell.primitive_lattice != larger.supercell.primitive_lattice
        || smaller.primitive_fractional != larger.primitive_fractional
        || smaller.masses != larger.masses
    {
        return Err(invalid(
            "the two sets of force constants are not of the same primitive cell and masses".into(),
        ));
    }
    if larger.supercell.cells() <= smaller.supercell.cells() {
        return Err(invalid(format!(
            "the larger supercell holds {} cells and the smaller {}",
            larger.supercell.cells(),
            smaller.supercell.cells()
        )));
    }
    if probe.points.is_empty() || probe.points.len() > MAX_PROBE_POINTS {
        return Err(invalid(format!(
            "expected 1 to {MAX_PROBE_POINTS} probe wave vectors, got {}",
            probe.points.len()
        )));
    }
    let stage = ctx.stage("phonon_convergence");
    let ctx = &*stage;

    let (frequency_change, frequency_change_at, frequency_change_rms) =
        frequency_changes(ctx, smaller, larger, probe.points)?;
    let label = |m: &[[i32; 3]; 3]| {
        format!(
            "[{} {} {}; {} {} {}; {} {} {}]",
            m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2]
        )
    };
    let (small, large) = (
        label(&smaller.supercell.matrix),
        label(&larger.supercell.matrix),
    );
    let frequency_term = measured(
        TermKind::Supercell,
        frequency_change,
        format!(
            "measured: the largest change of a phonon frequency between the supercells {small} \
             and {large} over {} probe wave vectors is {:.6} cm^-1, at q = ({}, {}, {}), mode {}; \
             a difference of two runs, not a bound on the larger supercell's distance from \
             convergence",
            probe.points.len(),
            frequency_change * WAVENUMBERS_PER_HARTREE,
            frequency_change_at.0[0],
            frequency_change_at.0[1],
            frequency_change_at.0[2],
            frequency_change_at.1
        ),
    );

    let (free_energy, free_energy_refused) = free_energy_changes(
        ctx,
        smaller,
        larger,
        probe,
        &Rungs {
            kind: TermKind::Supercell,
            between: format!("the supercells {small} and {large}"),
            smaller: "smaller supercell",
            larger: "larger",
            what: "supercell",
        },
    )?;
    Ok(Convergence {
        smaller: smaller.supercell.matrix,
        larger: larger.supercell.matrix,
        frequency_change,
        frequency_change_at,
        frequency_change_rms,
        frequency_term,
        free_energy,
        free_energy_refused,
        omitted: super::omitted(),
    })
}

/// What changed between two displacement amplitudes in one supercell.
#[derive(Debug, Clone, PartialEq)]
pub struct AmplitudeConvergence {
    /// The supercell matrix both share.
    pub supercell: [[i32; 3]; 3],
    /// The smaller displacement, Bohr ([`ForceConstants::step`]).
    pub smaller_step: f64,
    /// The larger displacement, Bohr.
    pub larger_step: f64,
    /// Largest `|ħω_larger − ħω_smaller|` over every mode at every probe
    /// point, Hartree.
    pub frequency_change: f64,
    /// The probe point and mode index where that change occurs.
    pub frequency_change_at: ([f64; 3], usize),
    /// Root mean square of the change, Hartree.
    pub frequency_change_rms: f64,
    /// The largest change as a measured term of kind [`TermKind::Numeric`],
    /// Hartree.
    pub frequency_term: ErrorTerm,
    /// The change of the vibrational free energy at each temperature.
    pub free_energy: Vec<FreeEnergyChange>,
    /// Why no free-energy change is reported.
    pub free_energy_refused: Option<String>,
    /// What neither set's results contain.
    pub omitted: Vec<String>,
}

/// Measure the change of frequencies and free energy between two
/// displacement amplitudes in the same supercell: the amplitude rung of the
/// convergence matrix.
///
/// A small displacement leaves the force constants at the mercy of force
/// noise (the cutoff, the SCF tolerance, the grid), a large one mixes in the
/// anharmonicity; neither is visible from one run. The change between two
/// amplitudes is a measured [`TermKind::Numeric`] term — a difference of two
/// runs, not a bound — exactly as [`compare`] measures two supercells. The
/// force constants may come from [`super::force_constants::compute`],
/// [`super::symmetric::run`] or [`super::regression`]; their
/// [`ForceConstants::step`] is the amplitude compared.
///
/// # Errors
/// [`QError::InvalidInput`] when the two sets are not of the same primitive
/// cell, masses and supercell, when `larger` does not have the larger step,
/// or for an empty or oversized probe; and whatever the mesh, the
/// thermodynamics and the diagonalisation return.
pub fn compare_amplitudes(
    ctx: &Ctx,
    smaller: &ForceConstants,
    larger: &ForceConstants,
    probe: &Probe<'_>,
) -> Result<AmplitudeConvergence> {
    ctx.check_cancelled()?;
    let invalid = |message: String| QError::InvalidInput {
        field: "phonons.convergence".into(),
        message,
    };
    if smaller.supercell.primitive_lattice != larger.supercell.primitive_lattice
        || smaller.primitive_fractional != larger.primitive_fractional
        || smaller.masses != larger.masses
        || smaller.supercell.matrix != larger.supercell.matrix
    {
        return Err(invalid(
            "the two sets of force constants are not of the same primitive cell, masses and \
             supercell"
                .into(),
        ));
    }
    if larger.step <= smaller.step {
        return Err(invalid(format!(
            "the larger displacement is {} Bohr and the smaller {}",
            larger.step, smaller.step
        )));
    }
    if probe.points.is_empty() || probe.points.len() > MAX_PROBE_POINTS {
        return Err(invalid(format!(
            "expected 1 to {MAX_PROBE_POINTS} probe wave vectors, got {}",
            probe.points.len()
        )));
    }
    let stage = ctx.stage("phonon_convergence");
    let ctx = &*stage;
    let (frequency_change, frequency_change_at, frequency_change_rms) =
        frequency_changes(ctx, smaller, larger, probe.points)?;
    let between = format!(
        "the displacements {:.4} and {:.4} Bohr",
        smaller.step, larger.step
    );
    let frequency_term = measured(
        TermKind::Numeric,
        frequency_change,
        format!(
            "measured: the largest change of a phonon frequency between {between} over {} \
             probe wave vectors is {:.6} cm^-1, at q = ({}, {}, {}), mode {}; a difference of \
             two runs, not a bound on the larger displacement's distance from convergence",
            probe.points.len(),
            frequency_change * WAVENUMBERS_PER_HARTREE,
            frequency_change_at.0[0],
            frequency_change_at.0[1],
            frequency_change_at.0[2],
            frequency_change_at.1
        ),
    );
    let (free_energy, free_energy_refused) = free_energy_changes(
        ctx,
        smaller,
        larger,
        probe,
        &Rungs {
            kind: TermKind::Numeric,
            between,
            smaller: "smaller displacement",
            larger: "larger",
            what: "displacement",
        },
    )?;
    Ok(AmplitudeConvergence {
        supercell: smaller.supercell.matrix,
        smaller_step: smaller.step,
        larger_step: larger.step,
        frequency_change,
        frequency_change_at,
        frequency_change_rms,
        frequency_term,
        free_energy,
        free_energy_refused,
        omitted: super::omitted(),
    })
}

/// The largest change of a frequency over the probe points, where it occurs,
/// and the root mean square of the changes.
fn frequency_changes(
    ctx: &Ctx,
    smaller: &ForceConstants,
    larger: &ForceConstants,
    points: &[[f64; 3]],
) -> Result<(f64, ([f64; 3], usize), f64)> {
    let mut largest = 0.0_f64;
    let mut at = (points[0], 0);
    let mut squares = 0.0;
    let mut count = 0_usize;
    for q in points {
        ctx.check_cancelled()?;
        let coarse = dynamical::solve(ctx, smaller, *q)?;
        let fine = dynamical::solve(ctx, larger, *q)?;
        for (mode, (a, b)) in coarse.frequencies.iter().zip(&fine.frequencies).enumerate() {
            let change = (b - a).abs();
            squares += change * change;
            count += 1;
            if change > largest {
                largest = change;
                at = (*q, mode);
            }
        }
    }
    Ok((largest, at, (squares / count.max(1) as f64).sqrt()))
}

/// How two rungs are named in the terms' sources.
struct Rungs {
    kind: TermKind,
    /// "the supercells A and B", or the two displacements.
    between: String,
    smaller: &'static str,
    larger: &'static str,
    /// The noun of "a bound on the larger ...'s distance from convergence".
    what: &'static str,
}

/// The change of the free energy at each temperature, or why there is none.
fn free_energy_changes(
    ctx: &Ctx,
    smaller: &ForceConstants,
    larger: &ForceConstants,
    probe: &Probe<'_>,
    rungs: &Rungs,
) -> Result<(Vec<FreeEnergyChange>, Option<String>)> {
    let coarse = thermo::harmonic(
        ctx,
        &mesh::sample(ctx, smaller, probe.mesh)?,
        probe.temperatures,
        probe.zero_wavenumber,
    )?;
    let fine = thermo::harmonic(
        ctx,
        &mesh::sample(ctx, larger, probe.mesh)?,
        probe.temperatures,
        probe.zero_wavenumber,
    )?;
    if coarse.imaginary_modes > 0 || fine.imaginary_modes > 0 {
        return Ok((
            Vec::new(),
            Some(format!(
                "the {} has {} imaginary modes on the {}x{}x{} mesh and the {} {}: the two \
                 free energies are sums over different sets of modes",
                rungs.smaller,
                coarse.imaginary_modes,
                probe.mesh[0],
                probe.mesh[1],
                probe.mesh[2],
                rungs.larger,
                fine.imaginary_modes
            )),
        ));
    }
    let mut changes = Vec::with_capacity(coarse.states.len());
    for (a, b) in coarse.states.iter().zip(&fine.states) {
        let change = b.free_energy - a.free_energy;
        changes.push(FreeEnergyChange {
            temperature: a.temperature,
            change,
            term: measured(
                rungs.kind,
                change,
                format!(
                    "measured: the harmonic free energy per primitive cell at {} K changed by \
                     {change:.3e} Hartree between {} on a {}x{}x{} mesh; a difference of two \
                     runs, not a bound on the larger {}'s distance from convergence",
                    a.temperature,
                    rungs.between,
                    probe.mesh[0],
                    probe.mesh[1],
                    probe.mesh[2],
                    rungs.what
                ),
            ),
        });
    }
    Ok((changes, None))
}

/// A measured term, in the form of the workflow's ladder terms.
fn measured(kind: TermKind, hartree: f64, source: String) -> ErrorTerm {
    let mut term = ErrorTerm::symmetric(kind, hartree, ConfidenceBasis::Calibrated);
    term.source = Some(source);
    term
}

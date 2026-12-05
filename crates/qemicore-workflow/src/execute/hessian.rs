//! The finite-difference Hessian under `engine.hessian`, and the lowest-modes
//! verification ([`crate::hessian_controls`] decides what a job may ask for).
//!
//! # What changes a number and what does not
//!
//! The diagnosed central build is [`qemicore_opt::hessian::build`] to the bit
//! and only keeps what that function throws away (the raw matrix and its
//! asymmetry), so `engine.hessian = {}` changes no frequency. Carried
//! symmetry (fewer gradients, rows reconstructed), Richardson columns, the
//! O1NumHess reconstruction and reference-seeded displaced SCFs each change
//! the Hessian at the level of their own truncation or SCF convergence and
//! are opt-in member by member. Error bars and the grid recheck add blocks
//! and never move a wavenumber.

use super::{Evaluator, select_functional};
use crate::hessian_controls::{Controls, Method};
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::error::{Severity, Warning};
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::schema::hessian::{
    AsymmetryBlock, CarriedSymmetryBlock, FrequencyUncertaintyBlock, GridRecheckBlock,
    HessianReport, LowestModesBlock, ModeUncertaintyBlock, O1NumHessBlock, RichardsonBlock,
    ThermoUncertaintyBlock,
};
use qemicore_common::{QError, Result};
use qemicore_dft::contribution::XcContribution;
use qemicore_mol::{Molecule, symmetry};
use qemicore_opt::hessian::carried_symmetry::{self, CarriedSymmetry};
use qemicore_opt::hessian::diagnostics::{self, AsymmetryReport};
use qemicore_opt::hessian::{Hessian, davidson, o1numhess, richardson};
use qemicore_opt::vibrations::uncertainty::{
    self, FiniteDifferenceNoise, HessianError, ModeUncertainty, Propagated,
};
use qemicore_opt::vibrations::{self, Vibrations, soft_modes};
use qemicore_scf::guess::guided::ReferenceOrbitals;
use qemicore_tensor::dense::Matrix;

/// A finite-difference Hessian built under the controls, with what was done.
pub(super) struct Controlled {
    pub hessian: Hessian,
    pub modes: Vibrations,
    pub report: HessianReport,
    /// The reference orbitals the displaced SCFs were seeded from
    /// (`engine.hessian.seeded`), for the displaced SCFs that follow the
    /// Hessian: the dipoles of finite-difference IR intensities.
    pub seed: Option<ReferenceOrbitals>,
}

fn masses<'a>(evaluator: &Evaluator<'a>) -> Option<&'a [f64]> {
    evaluator
        .spec
        .engine
        .thermo
        .as_ref()
        .and_then(|t| t.masses_u.as_deref())
}

fn analyse(
    ctx: &Ctx,
    mol: &Molecule,
    matrix: &Matrix<f64>,
    masses: Option<&[f64]>,
) -> Result<Vibrations> {
    match masses {
        Some(m) => vibrations::run_with_masses(ctx, mol, matrix, m),
        None => vibrations::run(ctx, mol, matrix),
    }
}

/// The occupied orbitals of the SCF at `mol`, for seeding displaced SCFs.
fn reference_orbitals(
    ctx: &Ctx,
    evaluator: &Evaluator<'_>,
    mol: &Molecule,
) -> Result<ReferenceOrbitals> {
    let spec = evaluator.spec;
    // In an environment the reference is the field converged in it.
    if let Some(orbitals) = super::environment_orbitals(
        ctx,
        spec,
        mol,
        evaluator.settings,
        evaluator.grid,
        evaluator.flavour,
        evaluator.engine,
    )? {
        return Ok(orbitals);
    }
    let basis = BasisSet::build(&spec.method.basis, mol)?;
    let xc = select_functional(spec, &mut Vec::new())?
        .map(|(_, functional)| {
            XcContribution::new(
                ctx,
                mol,
                &basis,
                functional,
                evaluator.grid.unwrap_or_default(),
            )
        })
        .transpose()?;
    let term = xc
        .as_ref()
        .map(|x| x as &dyn qemicore_scf::fock::FockContribution);
    match evaluator.flavour {
        super::Flavour::Rhf => {
            let converged = qemicore_scf::rhf::run_with(
                ctx,
                mol,
                &basis,
                &evaluator.engine,
                evaluator.settings,
                term,
            )?;
            ReferenceOrbitals::restricted(&converged.coefficients, converged.n_occupied)
        }
        super::Flavour::Uhf => {
            let converged = qemicore_scf::uhf::run_with(
                ctx,
                mol,
                &basis,
                &evaluator.engine,
                evaluator.settings,
                term,
            )?;
            ReferenceOrbitals::unrestricted(
                (&converged.alpha.coefficients, converged.alpha.n_occupied),
                (&converged.beta.coefficients, converged.beta.n_occupied),
            )
        }
        super::Flavour::Rohf => Err(QError::Internal {
            location: "execute::hessian::reference_orbitals".into(),
            message: "a seeded Hessian dispatched on ROHF; the resolver refuses it".into(),
        }),
    }
}

/// The analytic energy and gradient at `mol` with the SCF started from the
/// carried reference orbitals: [`super::analytic_gradient`] — the one copy
/// of `gradient_at`'s analytic RHF/UHF dispatch and its dispersion term —
/// with the guided driver in place of the plain one.
fn seeded_gradient(
    ctx: &Ctx,
    evaluator: &Evaluator<'_>,
    mol: &Molecule,
    provider: &ReferenceOrbitals,
) -> Result<(f64, Vec<[f64; 3]>)> {
    // In an environment the gradient is the environment's own assembly, as
    // `gradient_at` dispatches it, with the field started from the carried
    // orbitals.
    if let Some((energy, found, _)) = super::environment_gradient_from(
        ctx,
        evaluator.spec,
        mol,
        evaluator.settings,
        evaluator.grid,
        evaluator.flavour,
        evaluator.engine,
        Some(provider),
    )? {
        return Ok((energy, found.total));
    }
    let found = super::analytic_gradient(
        ctx,
        evaluator.spec,
        mol,
        evaluator.settings,
        evaluator.grid,
        evaluator.flavour,
        evaluator.engine,
        super::ScfStart::Seeded(provider),
    )?;
    Ok((found.energy, found.components))
}

/// The energy-and-gradient oracle the controls ask for: seeded from the
/// reference at `mol` or the evaluator's own.
struct Oracle<'a> {
    evaluator: Evaluator<'a>,
    seed: Option<ReferenceOrbitals>,
}

impl<'a> Oracle<'a> {
    fn new(ctx: &Ctx, evaluator: Evaluator<'a>, mol: &Molecule, seeded: bool) -> Result<Self> {
        let seed = seeded
            .then(|| reference_orbitals(ctx, &evaluator, mol))
            .transpose()?;
        Ok(Self { evaluator, seed })
    }

    fn at(&self, ctx: &Ctx, mol: &Molecule) -> Result<(f64, Vec<[f64; 3]>)> {
        match &self.seed {
            Some(provider) => seeded_gradient(ctx, &self.evaluator, mol, provider),
            None => self.evaluator.energy_and_gradient(ctx, mol),
        }
    }
}

fn asymmetry_block(report: &AsymmetryReport) -> AsymmetryBlock {
    AsymmetryBlock {
        max: report.max,
        worst: [report.worst.0, report.worst.1],
        relative: report.relative,
        columns: report.columns.clone(),
    }
}

/// Carry the reference's symmetry, or C1 with a warning when it is not
/// symmetric to the carried tolerance.
fn carried(ctx: &Ctx, mol: &Molecule, warnings: &mut Vec<Warning>) -> CarriedSymmetry {
    let detected = symmetry::detect_with_ctx(ctx, mol).and_then(|found| {
        CarriedSymmetry::from_reference(mol, &found, carried_symmetry::DEFAULT_MAX_DEVIATION)
    });
    match detected {
        Ok(carried) => carried,
        Err(error) => {
            warnings.push(Warning {
                code: "HESSIAN_SYMMETRY_C1".into(),
                severity: Severity::Warning,
                stage: "hessian".into(),
                message: format!(
                    "engine.hessian.symmetry: the reference's operations could not be carried \
                     ({error}); every atom is displaced (C1). Symmetrize the geometry to 1e-6 \
                     bohr to use them"
                ),
            });
            CarriedSymmetry::pinned_c1(mol)
        }
    }
}

/// The finite-difference Hessian at `mol` under the controls, its modes and
/// the report of what was done.
#[allow(
    clippy::too_many_lines,
    reason = "one pipeline in order: build, refine, analyse, assess, recheck"
)]
pub(super) fn controlled(
    ctx: &Ctx,
    evaluator: Evaluator<'_>,
    mol: &Molecule,
    step: f64,
    controls: &Controls,
    warnings: &mut Vec<Warning>,
) -> Result<Controlled> {
    let masses = masses(&evaluator);
    let oracle = Oracle::new(ctx, evaluator, mol, controls.seeded)?;
    let at = |c: &Ctx, m: &Molecule| oracle.at(c, m);
    let mut report = HessianReport {
        route: match controls.method {
            Method::Central => "central",
            Method::O1NumHess => "o1numhess",
        }
        .into(),
        gradients: None,
        asymmetry: None,
        symmetry: None,
        richardson: None,
        seeded: Some(controls.seeded),
        o1numhess: None,
        grid_recheck: None,
        solver: None,
        polar_tensor: None,
        uncertainty: None,
    };
    let mut pair: Option<(Vec<usize>, Matrix<f64>)> = None;
    let (hessian, raw) = match controls.method {
        Method::O1NumHess => {
            let settings = o1numhess::Settings {
                step,
                ..o1numhess::Settings::default()
            };
            let semi = o1numhess::run(ctx, mol, settings, None, at)?;
            report.gradients = Some(semi.gradients);
            report.o1numhess = Some(O1NumHessBlock {
                directions: semi.directions,
                local_directions: semi.local_directions,
                negative_probes: semi.negative_probes,
                fit_residual: semi.fit_residual,
                correction_residual: semi.correction_residual,
                correction_iterations: semi.correction_iterations,
                near_pairs: semi.near_pairs,
                far_pairs: semi.far_pairs,
            });
            let hessian = Hessian {
                step,
                // The reconstruction is symmetric by construction: it has no
                // two routes to a mixed partial to disagree.
                asymmetry: 0.0,
                translational_residual: semi.translational_residual,
                matrix: semi.matrix,
            };
            (hessian, None)
        }
        Method::Central => {
            let (mut hessian, mut raw, mut asymmetry, mut gradients) = if controls.symmetry {
                let symmetry = carried(ctx, mol, warnings);
                let built = carried_symmetry::build(ctx, mol, step, &symmetry, |c, m, _| at(c, m))?;
                report.symmetry = Some(CarriedSymmetryBlock {
                    group: built.group.clone(),
                    operations: symmetry.operations.len(),
                    max_deviation_bohr: symmetry.max_deviation,
                    representatives: built.representatives.clone(),
                    stabilizer_violation: built.stabilizer_violation,
                });
                (built.hessian, built.raw, built.asymmetry, built.gradients)
            } else {
                let built = diagnostics::build_diagnosed(ctx, mol, step, at)?;
                (built.hessian, built.raw, built.asymmetry, built.gradients)
            };
            if let Some(selection) = controls.richardson {
                let columns: Vec<usize> =
                    richardson::select_columns(ctx, mol, &hessian.matrix, masses, selection)?
                        .iter()
                        .map(|c| c.column)
                        .collect();
                let mut block = RichardsonBlock {
                    columns: Vec::new(),
                    extra_gradients: 0,
                    max_pair_difference: 0.0,
                };
                if !columns.is_empty() {
                    let refined = richardson::refine(ctx, mol, step, &raw, &columns, at)?;
                    block.columns.clone_from(&refined.columns);
                    block.extra_gradients = refined.extra_gradients;
                    block.max_pair_difference = refined.pair_difference.max_abs();
                    gradients += refined.extra_gradients;
                    hessian = refined.hessian;
                    raw = refined.raw;
                    asymmetry = refined.asymmetry;
                    pair = Some((refined.columns, refined.pair_difference));
                }
                report.richardson = Some(block);
            }
            report.gradients = Some(gradients);
            report.asymmetry = Some(asymmetry_block(&asymmetry));
            (hessian, Some(raw))
        }
    };
    let modes = analyse(ctx, mol, &hessian.matrix, masses)?;

    let mut bars = match (&raw, controls.uncertainty) {
        (Some(raw), true) => {
            let error = HessianError::finite_difference(
                raw,
                FiniteDifferenceNoise {
                    step,
                    gradient_noise: None,
                    pair: pair.as_ref().map(|(c, p)| (c.as_slice(), p)),
                    refined: pair.is_some(),
                },
            )?;
            Some(uncertainty::run(ctx, mol, &hessian.matrix, masses, &error)?.modes)
        }
        _ => None,
    };
    let mut grid_shifts: Vec<Option<f64>> = vec![None; modes.wavenumbers.len()];
    if let Some(threshold) = controls.grid_recheck {
        let decision = soft_modes::grid_recheck(&modes, true, threshold);
        let mut block = GridRecheckBlock {
            threshold,
            modes: decision.modes.clone(),
            rotated_wavenumbers: Vec::new(),
            overlaps: Vec::new(),
            max_shift: 0.0,
            rotation: decision.rotation,
            gradients: 0,
        };
        if decision.recommended {
            // The rotated Hessian is the plain central one: carried orbitals
            // belong to the unrotated frame, and the recheck measures the
            // grid, not the refinements.
            let rotated = soft_modes::rotate(mol, &decision.rotation)?;
            let again = qemicore_opt::hessian::build(ctx, &rotated, step, |c, m| {
                evaluator.energy_and_gradient(c, m)
            })?;
            let rotated_modes = analyse(ctx, &rotated, &again.matrix, masses)?;
            let comparison =
                soft_modes::compare(&modes, &rotated_modes, &decision.rotation, &decision.modes)?;
            block.rotated_wavenumbers = comparison.shifts.iter().map(|s| s.rotated).collect();
            block.overlaps = comparison.shifts.iter().map(|s| s.overlap).collect();
            block.max_shift = comparison.max_shift;
            block.gradients = 6 * mol.atoms.len();
            for shift in &comparison.shifts {
                grid_shifts[shift.mode] = Some(comparison.max_shift);
            }
            if let Some(bars) = bars.as_mut() {
                merge_grid_shifts(bars, &grid_shifts);
            }
        }
        report.grid_recheck = Some(block);
    }
    report.uncertainty = bars
        .as_ref()
        .map(|bars| uncertainty_block("finite-difference", bars, &grid_shifts));
    Ok(Controlled {
        hessian,
        modes,
        report,
        seed: oracle.seed,
    })
}

/// Merge a rotated-grid shift into a mode's error bar: the shift is an
/// orientation error of the same kind as the bound model's (it also holds
/// the stencil's orientation dependence), so it adds to the bound and widens
/// the interval by itself on each side.
pub(crate) fn merge_grid_shifts(bars: &mut [ModeUncertainty], shifts: &[Option<f64>]) {
    for (bar, shift) in bars.iter_mut().zip(shifts) {
        let Some(shift) = *shift else { continue };
        bar.bound = Some(bar.bound.unwrap_or(0.0) + shift);
        bar.interval = [bar.interval[0] - shift, bar.interval[1] + shift];
        bar.sign_resolved = bar.interval[0] > 0.0 || bar.interval[1] < 0.0;
    }
}

/// The schema form of per-mode error bars.
pub(crate) fn uncertainty_block(
    model: &str,
    bars: &[ModeUncertainty],
    grid_shifts: &[Option<f64>],
) -> FrequencyUncertaintyBlock {
    FrequencyUncertaintyBlock {
        model: model.into(),
        modes: bars
            .iter()
            .enumerate()
            .map(|(k, bar)| ModeUncertaintyBlock {
                wavenumber: bar.wavenumber,
                shift: bar.shift,
                bound: bar.bound,
                sigma: bar.sigma,
                interval: bar.interval,
                sign_resolved: bar.sign_resolved,
                cluster: bar.cluster,
                grid_shift: grid_shifts.get(k).copied().flatten(),
            })
            .collect(),
    }
}

/// The error bars back from their schema form, for propagation.
fn from_block(block: &FrequencyUncertaintyBlock) -> Vec<ModeUncertainty> {
    block
        .modes
        .iter()
        .map(|m| ModeUncertainty {
            wavenumber: m.wavenumber,
            eigenvalue: m.wavenumber.signum()
                * (m.wavenumber / qemicore_common::units::WAVENUMBERS_PER_HARTREE).powi(2),
            shift: m.shift,
            bound: m.bound,
            sigma: m.sigma,
            interval: m.interval,
            sign_resolved: m.sign_resolved,
            cluster: m.cluster,
        })
        .collect()
}

/// The frequency error bars propagated to the thermochemistry, as error
/// terms on each quantity: a standard deviation as a heuristic symmetric
/// term, a bound as a heuristic symmetric term (none of the models is
/// rigorous — see the sources).
///
/// # Errors
/// Refuses invalid conditions.
pub(crate) fn thermo_uncertainty(
    block: &FrequencyUncertaintyBlock,
    conditions: &qemicore_opt::thermo::Conditions,
) -> Result<ThermoUncertaintyBlock> {
    let propagated = uncertainty::propagate(&from_block(block), conditions)?;
    let bound_source = if block.model == "finite-difference" {
        crate::hessian_controls::FINITE_DIFFERENCE_BOUND_SOURCE
    } else {
        crate::hessian_controls::RESPONSE_BOUND_SOURCE
    };
    let terms = |p: &Propagated| {
        let mut out = Vec::new();
        if let Some(sigma) = p.sigma {
            let mut term =
                ErrorTerm::symmetric(TermKind::Numeric, sigma, ConfidenceBasis::Heuristic);
            term.source = Some(crate::hessian_controls::FINITE_DIFFERENCE_SIGMA_SOURCE.into());
            out.push(term);
        }
        if let Some(bound) = p.bound {
            let mut term =
                ErrorTerm::symmetric(TermKind::Numeric, bound, ConfidenceBasis::Heuristic);
            term.source = Some(bound_source.into());
            out.push(term);
        }
        out
    };
    Ok(ThermoUncertaintyBlock {
        zero_point_energy: terms(&propagated.zero_point_energy),
        thermal_energy: terms(&propagated.thermal),
        enthalpy: terms(&propagated.enthalpy),
        entropy: terms(&propagated.entropy),
        gibbs: terms(&propagated.gibbs),
        unresolved_modes: propagated.unresolved_modes,
    })
}

/// The lowest modes of the Hessian at `mol` from finite-difference
/// Hessian-vector products, preconditioned by the model Hessian.
pub(super) fn lowest_modes(
    ctx: &Ctx,
    evaluator: Evaluator<'_>,
    mol: &Molecule,
    step: f64,
    controls: &Controls,
) -> Result<(davidson::LowestModes, LowestModesBlock)> {
    let settings = controls.lowest_modes.ok_or_else(|| QError::Internal {
        location: "execute::hessian::lowest_modes".into(),
        message: "a lowest-modes verification dispatched without its settings".into(),
    })?;
    let masses = masses(&evaluator);
    let oracle = Oracle::new(ctx, evaluator, mol, controls.seeded)?;
    let mut product =
        davidson::FiniteDifferenceProduct::central(mol, step, |c: &Ctx, m: &Molecule| {
            oracle.at(c, m)
        })?;
    let found = davidson::run(
        ctx,
        mol,
        masses,
        &qemicore_opt::model::hessian(mol),
        settings,
        &mut product,
    )?;
    let block = LowestModesBlock {
        roots: settings.roots,
        wavenumbers: found.wavenumbers.clone(),
        residuals: found.residuals.clone(),
        bounds: found.wavenumber_bounds.clone(),
        products: found.products,
        gradients: product.gradients,
        iterations: found.iterations,
        converged: found.converged,
        imaginary_resolved: found.imaginary,
    };
    Ok((found, block))
}

/// A frequency job's Hessian, its modes, the report of the controls it ran
/// under and the reference orbitals its displaced SCFs were seeded from.
pub(super) type Frequency = (
    Hessian,
    Vibrations,
    Option<Box<HessianReport>>,
    Option<ReferenceOrbitals>,
);

/// The Hessian of a frequency job: under `engine.hessian` when it is set,
/// otherwise exactly [`super::hessian_at`].
pub(super) fn frequency(
    ctx: &Ctx,
    evaluator: Evaluator<'_>,
    mol: &Molecule,
    step: f64,
    warnings: &mut Vec<Warning>,
) -> Result<Frequency> {
    if let Some(controls) = crate::hessian_controls::resolve(evaluator.spec)? {
        let built = controlled(ctx, evaluator, mol, step, &controls, warnings)?;
        return Ok((
            built.hessian,
            built.modes,
            Some(Box::new(built.report)),
            built.seed,
        ));
    }
    let Evaluator {
        spec,
        settings,
        grid,
        flavour,
        step: gradient_step,
        engine,
    } = evaluator;
    let (hessian, modes) = super::hessian_at(
        ctx,
        spec,
        mol,
        settings,
        grid,
        flavour,
        gradient_step,
        engine,
        step,
    )?;
    Ok((hessian, modes, None, None))
}

/// What an optimizer's verification found.
pub(super) struct Verified {
    /// Imaginary modes among those computed (all of them, or the lowest roots).
    pub imaginary: usize,
    /// Wavenumbers, ascending, cm⁻¹.
    pub wavenumbers: Vec<f64>,
    /// Hessian (or product) displacement, bohr.
    pub step: f64,
    /// The lowest-modes record, when it replaced the full Hessian.
    pub lowest: Option<LowestModesBlock>,
}

/// The verification Hessian of a converged structure: the lowest modes
/// only, the controlled Hessian, or exactly [`super::hessian_at`].
pub(super) fn verify(
    ctx: &Ctx,
    evaluator: Evaluator<'_>,
    mol: &Molecule,
    step: f64,
    warnings: &mut Vec<Warning>,
) -> Result<Verified> {
    match crate::hessian_controls::resolve(evaluator.spec)? {
        Some(controls) if controls.lowest_modes.is_some() => {
            let (found, record) = lowest_modes(ctx, evaluator, mol, step, &controls)?;
            Ok(Verified {
                imaginary: found.wavenumbers.iter().filter(|w| **w < 0.0).count(),
                wavenumbers: found.wavenumbers,
                step,
                lowest: Some(record),
            })
        }
        Some(controls) => {
            let built = controlled(ctx, evaluator, mol, step, &controls, warnings)?;
            Ok(Verified {
                imaginary: built.modes.imaginary,
                wavenumbers: built.modes.wavenumbers,
                step: built.hessian.step,
                lowest: None,
            })
        }
        None => {
            let (hessian, modes, _, _) = frequency(ctx, evaluator, mol, step, warnings)?;
            Ok(Verified {
                imaginary: modes.imaginary,
                wavenumbers: modes.wavenumbers,
                step: hessian.step,
                lowest: None,
            })
        }
    }
}

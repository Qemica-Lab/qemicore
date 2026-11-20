//! def2 harmonic frequencies: central differences of the analytic def2
//! gradients, then the paired route's harmonic analysis.
//!
//! The def2 pairs have analytic gradients on the general evaluator
//! ([`crate::ecp::general`]) but no analytic Hessian: the mixed second
//! derivatives of the general semilocal operator and the second-order
//! response were never built for it. So the Hessian is
//! [`qemicore_opt::hessian::build`] over those gradients: one fully converged
//! def2 gradient job per signed Cartesian step `±h` (`engine.hessian_step`,
//! default [`qemicore_opt::hessian::DEFAULT_STEP`], 6N jobs), each row a
//! central difference, the asymmetry measured before the matrix is
//! symmetrized. Every displaced job is the optimization's trial surface
//! ([`crate::ecp::general::Surface`]): the pair's shells moved, the same
//! family, functional, grid and SCF controls, a KS trial held to the
//! admitted native quote.
//!
//! Everything after the matrix is the paired route's, unchanged: physical
//! masses (tabulated or `engine.thermo.masses_u`), the rigid-body projected
//! harmonic analysis, the `ecp.frequencies.harmonic` block, the opt-in
//! thermochemistry, the omission, the stationarity warning and the harmonic
//! verification of an optimization. Fields that describe an analytic
//! response say none was formed (zero response and mixed evaluations, empty
//! radial pair evidence); [`EcpFiniteDifference`] says what was done
//! instead, with one free consistency check: the displaced energies,
//! differenced, against the reference's analytic gradient.
//!
//! IR intensities (`engine.ir_response = "finite-difference"`, no
//! `ir_step`) cost no further SCF: each displaced reference's effective-ion
//! valence dipole (the published `ecp.dipole` model, about a fixed origin)
//! is differenced into the Cartesian dipole derivatives, which are projected
//! on each positive mode exactly as the paired route projects its analytic
//! response.
//!
//! # What is not here
//!
//! An analytic def2 Hessian or analytic IR response (`analytic` is refused
//! by name: those are the LANL2DZ pairs'), Raman, isotope-resolved spectra,
//! and any error bound: the asymmetry, translational residual and
//! energy-gradient change measure the `O(h²)` truncation and the SCF (and,
//! for Kohn–Sham, grid) noise divided by `h`; they do not bound them.

use super::super::{OUTPUT_BYTES, general, invalid, ks};
use qemicore_basis::ecp_library::{self, PairedBasis};
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        ecp::{
            EcpPlan,
            frequency::{EcpFiniteDifference, EcpFrequencies, EcpFrequencyPlan},
        },
        frequency::AnalyticFrequencyBlock,
        job::JobSpec,
        result::{CalcResult, InfraredBlock, KohnShamInfraredBlock},
    },
};
use qemicore_mol::Molecule;
use qemicore_opt::{hessian, vibrations};
use qemicore_tensor::dense::Matrix;
use std::cell::RefCell;

/// The differencing convention of every def2 Hessian.
pub(in crate::ecp) const CONVENTION: &str = "native-general-ecp-central-difference-hessian/1";
/// Smallest and largest admitted central-difference step, Bohr.
pub(in crate::ecp) const MIN_STEP: f64 = 1e-4;
pub(in crate::ecp) const MAX_STEP: f64 = 0.05;
/// What a def2 harmonic block does not account for; the family replaces
/// "UHF" and the closing sentence is edited for IR and thermochemistry as on
/// the paired route ([`super::omission`]).
pub(in crate::ecp) const OMISSION: &str = "def2 ECP harmonic modes use physical atomic masses and a frozen-core valence UHF Hessian formed by central differences of analytic def2 gradients. Its asymmetry, translational residual and energy-gradient change measure, but do not bound, the O(h^2) truncation and the SCF and grid noise of the differences; radial comparisons and reconstruction defects do not bound frequency errors either. Core relaxation, spin-orbit, anharmonicity and physical accuracy are not certified. No IR/Raman, isotope mixtures or thermochemical corrections are implied.";
/// Replaces "No IR/Raman" in [`OMISSION`] when IR intensities were published.
pub(in crate::ecp) const INFRARED_OMISSION: &str = "Effective-ion IR intensities difference the valence-model dipole of the same displaced references and omit core response and effective-operator corrections. No Raman";
/// Appended to the plan rationale of a def2 frequency job.
pub(in crate::ecp) const RATIONALE: &str = "; harmonic frequencies by central differences (engine.hessian_step) of the analytic def2 gradients on 6N displaced references, physical masses and the paired route's harmonic analysis; no analytic Hessian, error bound or physical accuracy claim";
/// What the KS block's residual field says: no electronic response was solved.
const NO_RESPONSE: &str = "none: central differences of analytic gradients";
/// Published rows and report copies beyond the dense matrices.
const REPORT_BYTES: u64 = 1 << 20;

/// IR intensities were asked for in this route's words.
pub(super) fn infrared_requested(spec: &JobSpec) -> bool {
    super::requested(spec)
        && spec
            .engine
            .ir_response
            .as_deref()
            .is_some_and(|s| s.eq_ignore_ascii_case("finite-difference"))
}

/// The def2 Hessian and IR controls, refused by name where they are the
/// paired route's.
pub(super) fn validate(spec: &JobSpec) -> Result<()> {
    if spec
        .engine
        .hessian_response
        .as_ref()
        .is_some_and(|s| !s.eq_ignore_ascii_case("finite-difference"))
    {
        return Err(invalid(
            "engine.hessian_response",
            "def2 ECP Hessians are central differences of the analytic def2 gradients (\"finite-difference\", the default); an analytic Hessian is the LANL2DZ pairs' and is not implemented on the def2 route",
        ));
    }
    if spec
        .engine
        .hessian_step
        .is_some_and(|h| !(h.is_finite() && (MIN_STEP..=MAX_STEP).contains(&h)))
    {
        return Err(invalid(
            "engine.hessian_step",
            "def2 ECP Hessians take a finite central-difference step in 1e-4..=0.05 Bohr (default 5e-3)",
        ));
    }
    if spec.engine.ir_step.is_some() {
        return Err(invalid(
            "engine.ir_step",
            "def2 ECP IR intensities difference the dipoles of the Hessian's own displaced references (engine.ir_response = \"finite-difference\"); there is no separate dipole displacement",
        ));
    }
    if spec.engine.raman_step.is_some()
        || spec.engine.raman_field.is_some()
        || spec.engine.raman_intensity.is_some()
    {
        return Err(invalid(
            "engine.raman_step",
            "Raman activities are not implemented on the ECP routes",
        ));
    }
    if super::requested(spec)
        && spec
            .engine
            .ir_response
            .as_ref()
            .is_some_and(|s| !s.eq_ignore_ascii_case("finite-difference"))
    {
        return Err(invalid(
            "engine.ir_response",
            "def2 ECP IR intensities difference the effective-ion dipole of the Hessian's own displaced references (\"finite-difference\", no engine.ir_step); the analytic nuclear response is the LANL2DZ pairs' and is not implemented on the def2 route",
        ));
    }
    Ok(())
}

/// The canonical step of a def2 harmonic job (or verified optimization).
pub(in crate::ecp) fn step(spec: &JobSpec) -> f64 {
    spec.engine.hessian_step.unwrap_or(hessian::DEFAULT_STEP)
}

/// What the route publishes about its frequencies in `capabilities`.
pub(in crate::ecp) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "task.prop = frequencies", "methods": general::METHODS,
        "hessian_response": "finite-difference", "analytic_hessian": false,
        "step": {"control": "engine.hessian_step", "default_bohr": hessian::DEFAULT_STEP,
            "range_bohr": [MIN_STEP, MAX_STEP]},
        "gradient_evaluations": "6N displaced analytic def2 gradient jobs plus the undisplaced reference, each converged from the core guess with the job's SCF controls (and functional and grid)",
        "convention": CONVENTION,
        "algorithms": "native-general-ecp-{rhf,uhf,rohf,rks,uks}-frequencies/1, -frequencies-ir/1 with IR",
        "results": ["ecp.plan.frequencies", "ecp.frequencies", "ecp.frequencies.finite_difference", "ecp.gradient"],
        "harmonic_analysis": "the paired route's: rigid-body projection, ascending wavenumbers, unscaled zero-point energy, ecp.frequencies.harmonic",
        "diagnostics": "asymmetry before symmetrization, translational residual and the differenced energies against the analytic gradient; not error bounds",
        "masses": "tabulated H-Rn most-abundant-isotope masses or explicit engine.thermo.masses_u (one per atom); effective ion charges are never masses",
        "spectroscopy": {"ir_response": "finite-difference", "ir_step": false, "additional_scfs": 0,
            "dipole": "the effective-ion valence dipole (ecp.dipole's model) of every displaced reference, about the fixed coordinate origin",
            "result": "ecp.frequencies.harmonic.infrared_finite_difference",
            "atomic_polar_tensor": "ecp.frequencies.finite_difference.dipole_derivatives_au",
            "analytic": false, "raman": false},
        "thermochemistry": "opt-in engine.thermo conditions, the paired route's rigid-rotor/harmonic-oscillator correction (ecp.frequencies.thermochemistry)",
        "verification": "engine.opt.verify on def2 optimizations runs this job at the final geometry",
        "kohn_sham": "the job's functional and grid at every displaced reference; the grid moves with the nuclei and each gradient carries the grid response",
        "uncertainty_omission": OMISSION,
        "validation": "tests/fixtures/def2-ecp-freq: PySCF 2.13 Hessians (analytic for RHF/UHF, and central differences of its analytic gradients at the same step for every family), harmonic wavenumbers, zero-point energies and IR intensities on qemicore's basis/ECP numbers"
    })
}

/// The versioned algorithm of one def2 harmonic block.
fn algorithm(spec: &JobSpec) -> String {
    format!(
        "native-general-ecp-{}-frequencies{}/1",
        spec.method
            .method
            .to_ascii_lowercase()
            .trim_start_matches("ecp-"),
        if infrared_requested(spec) { "-ir" } else { "" }
    )
}

/// Pre-SCF admission on top of one gradient job at a time
/// ([`general::required`]): the raw and symmetrized Hessians and their
/// published rows, the mode analysis, the undisplaced reference's recorded
/// result held across the displaced ones, and, with IR, one dipole
/// evaluation and its 6N retained values.
pub(super) fn plan(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    masses_u: Vec<f64>,
) -> Result<EcpFrequencyPlan> {
    let atoms = pair.molecule().len();
    let overflow = || invalid("frequencies", "def2 Hessian admission overflow");
    let coordinates = atoms.checked_mul(3).ok_or_else(overflow)?;
    let square = (coordinates as u64)
        .checked_mul(coordinates as u64)
        .and_then(|n| n.checked_mul(8))
        .ok_or_else(overflow)?;
    let hessian_output_bytes = square
        .checked_mul(3)
        .and_then(|n| n.checked_add(REPORT_BYTES))
        .ok_or_else(overflow)?;
    let infrared = if infrared_requested(spec) {
        dipole_bytes(ctx, pair)?
            .checked_add(48 * coordinates as u64)
            .ok_or_else(overflow)?
    } else {
        0
    };
    let native_required_bytes = hessian_output_bytes
        .checked_add(vibrations::workspace_bytes(atoms)?)
        .and_then(|n| n.checked_add(infrared))
        .and_then(|n| n.checked_add(OUTPUT_BYTES))
        .ok_or_else(overflow)?;
    Ok(EcpFrequencyPlan {
        masses_u,
        mixed_tolerance: 0.,
        coordinates,
        mixed_pairs: 0,
        native_required_bytes,
        hessian_output_bytes,
        thermochemistry: None,
    })
}

/// One effective-ion dipole evaluation and its density copy.
fn dipole_bytes(ctx: &Ctx, pair: &PairedBasis) -> Result<u64> {
    let n = pair.basis().n_functions() as u64;
    Ok(qemicore_props::ecp::workspace_bytes(ctx, pair)? + 8 * n * n + 512)
}

/// One displaced reference: which signed step it was, its energy and, with
/// IR, its fixed-origin dipole.
struct Displaced {
    coordinate: usize,
    forward: bool,
    energy: f64,
    dipole: Option<[f64; 3]>,
}

/// The single Cartesian coordinate `moved` displaces from `reference`, and
/// whether forward; anything else is not a stencil point.
fn displacement(reference: &Molecule, moved: &Molecule) -> Result<(usize, bool)> {
    let mut found = None;
    for (atom, (a, b)) in reference.atoms.iter().zip(&moved.atoms).enumerate() {
        let (a, b) = (
            [a.position.x, a.position.y, a.position.z],
            [b.position.x, b.position.y, b.position.z],
        );
        for axis in 0..3 {
            if a[axis].to_bits() != b[axis].to_bits() {
                if found.is_some() {
                    return Err(inconsistent());
                }
                found = Some((3 * atom + axis, b[axis] > a[axis]));
            }
        }
    }
    found.ok_or_else(inconsistent)
}

fn inconsistent() -> QError {
    QError::Numeric {
        operation: "ecp/def2-frequencies".into(),
        message: "a displaced reference is not one signed step of one Cartesian coordinate, or a stencil point is missing".into(),
    }
}

/// The effective-ion valence dipole of `density` at `mol`, about the fixed
/// coordinate origin: `μ(0) = μ(O) + Q O` for the published charge-centre
/// origin `O`, so an ion's moving centre is not differenced as a dipole.
fn dipole(ctx: &Ctx, spec: &JobSpec, mol: &Molecule, density: &Matrix<f64>) -> Result<[f64; 3]> {
    let pair = ecp_library::build(ctx, &spec.method.basis, mol)?;
    if pair.basis().n_functions() != density.rows() {
        return Err(inconsistent());
    }
    let work = ctx.reserve_memory(qemicore_props::ecp::workspace_bytes(ctx, &pair)?)?;
    let moments = qemicore_props::ecp::moments(&work, &pair, density)?;
    let q = f64::from(mol.charge);
    let d = moments.dipole;
    Ok(std::array::from_fn(|a| d.au[a] + q * d.origin[a]))
}

/// One def2 harmonic job on `pair` under `identity`, whose frequency plan was
/// priced for this geometry; publishes the reference, its gradient evidence
/// and the harmonic block whole, or nothing.
pub(super) fn evaluate(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    identity: &EcpPlan,
    result: &mut CalcResult,
) -> Result<()> {
    let stage = ctx.stage(if ks::requested(spec) {
        "ecp-general-ks-frequencies"
    } else {
        "ecp-general-frequencies"
    });
    let inner = &*stage;
    inner.check_cancelled()?;
    let plan = identity
        .frequencies
        .as_ref()
        .expect("planned def2 frequencies");
    let mol = pair.molecule();
    let h = step(spec);
    let ir = infrared_requested(spec);
    let n = 3 * mol.len();
    if plan.coordinates != n {
        return Err(invalid(
            "frequencies",
            "def2 Hessian changed its admitted plan",
        ));
    }
    let _output = inner.reserve_memory(plan.hessian_output_bytes)?;
    let surface = general::Surface::new(inner, spec, pair)?;
    // The undisplaced reference, recorded into a copy that is published whole.
    let mut published = result.clone();
    let reference = surface.evaluate(inner, spec, pair, identity, mol, &mut published)?;
    let gradient = published
        .gradient
        .take()
        .ok_or_else(inconsistent)?
        .components;
    let points = RefCell::new(Vec::with_capacity(2 * n));
    let matrix = hessian::build(inner, mol, h, |c, moved| {
        let (coordinate, forward) = displacement(mol, moved)?;
        let mut scratch = CalcResult::failed(published.run.clone(), String::new(), inconsistent());
        let got = surface.evaluate(c, spec, pair, identity, moved, &mut scratch)?;
        let dipole = if ir {
            Some(dipole(c, spec, moved, &got.density)?)
        } else {
            None
        };
        let energy = scratch.energy.total;
        points.borrow_mut().push(Displaced {
            coordinate,
            forward,
            energy,
            dipole,
        });
        Ok((
            energy,
            scratch.gradient.ok_or_else(inconsistent)?.components,
        ))
    })?;
    let points = points.into_inner();
    let flat: Vec<f64> = gradient.iter().flatten().copied().collect();
    let (energy_gradient_change, polar) = differences(&points, n, h, &flat, ir)?;
    let modes = vibrations::run_with_masses(inner, mol, &matrix.matrix, &plan.masses_u)?;
    let infrared = polar
        .as_deref()
        .map(|tensor| infrared(inner, mol, &modes, tensor, h))
        .transpose()?;
    let mut block = report(
        spec,
        pair,
        &published,
        &reference,
        &modes,
        Differenced {
            matrix,
            gradient,
            infrared,
            record: EcpFiniteDifference {
                convention: CONVENTION.into(),
                step_bohr: h,
                gradient_evaluations: 2 * n,
                energy_gradient_change,
                dipole_derivatives_au: polar,
            },
        },
    )?;
    let thermal_warnings = super::thermal(inner, spec, pair, plan, &modes.wavenumbers, &mut block)?;
    let max_force = flat.iter().map(|x| x.abs()).fold(0., f64::max);
    // Every fallible step and the stage's leave callback first: cancellation
    // never publishes a partial Hessian.
    drop(stage);
    ctx.check_cancelled()?;
    super::publish(spec, block, max_force, thermal_warnings, &mut published);
    *result = published;
    Ok(())
}

/// The differenced quantities of one def2 Hessian, before they are reported.
struct Differenced {
    matrix: hessian::Hessian,
    gradient: Vec<[f64; 3]>,
    infrared: Option<InfraredBlock>,
    record: EcpFiniteDifference,
}

/// Pair every coordinate's two references, whatever order they came in, and
/// difference their energies (against the analytic gradient `flat`) and,
/// with IR, their dipoles.
fn differences(
    points: &[Displaced],
    n: usize,
    h: f64,
    flat: &[f64],
    ir: bool,
) -> Result<(f64, Option<Vec<[f64; 3]>>)> {
    let mut stencil = vec![[None::<&Displaced>; 2]; n];
    for p in points {
        let slot = &mut stencil[p.coordinate][usize::from(!p.forward)];
        if slot.replace(p).is_some() {
            return Err(inconsistent());
        }
    }
    let stencil = stencil
        .into_iter()
        .map(|[plus, minus]| plus.zip(minus).ok_or_else(inconsistent))
        .collect::<Result<Vec<_>>>()?;
    let energy_gradient_change = stencil
        .iter()
        .zip(flat)
        .map(|((plus, minus), g)| ((plus.energy - minus.energy) / (2. * h) - g).abs())
        .fold(0., f64::max);
    let polar = if ir {
        Some(
            stencil
                .iter()
                .map(|(plus, minus)| {
                    let (a, b) = plus.dipole.zip(minus.dipole).ok_or_else(inconsistent)?;
                    Ok(std::array::from_fn(|axis| (a[axis] - b[axis]) / (2. * h)))
                })
                .collect::<Result<Vec<[f64; 3]>>>()?,
        )
    } else {
        None
    };
    Ok((energy_gradient_change, polar))
}

/// The bands: the Cartesian dipole derivatives projected on every positive
/// mode exactly as the paired route projects its analytic response.
fn infrared(
    ctx: &Ctx,
    mol: &Molecule,
    modes: &vibrations::Vibrations,
    tensor: &[[f64; 3]],
    h: f64,
) -> Result<InfraredBlock> {
    let bands = vibrations::infrared_response(ctx, mol, modes, |_, direction| {
        if direction.len() != mol.len() {
            return Err(inconsistent());
        }
        Ok(std::array::from_fn(|axis| {
            direction
                .iter()
                .flatten()
                .zip(tensor)
                .map(|(d, row)| d * row[axis])
                .sum()
        }))
    })?;
    Ok(InfraredBlock {
        step_bohr: h,
        dipole_evaluations: 2 * tensor.len(),
        origin_bohr: [0.; 3],
        dipole_derivatives_au: bands.bands.dipole_derivatives.clone(),
        intensities_km_mol: bands.bands.intensities.clone(),
    })
}

/// The paired route's harmonic block on a differenced Hessian: the
/// analytic-response fields say none was formed.
fn report(
    spec: &JobSpec,
    pair: &PairedBasis,
    published: &CalcResult,
    reference: &general::Reference,
    modes: &vibrations::Vibrations,
    got: Differenced,
) -> Result<EcpFrequencies> {
    let n = got.record.gradient_evaluations / 2;
    let ecp = published.ecp.as_ref().ok_or_else(inconsistent)?;
    let consistency = ecp
        .gradient
        .as_ref()
        .ok_or_else(inconsistent)?
        .energy_consistency_change
        .iter()
        .flatten()
        .map(|c| c.abs())
        .fold(0., f64::max);
    let kohn_sham = if ks::requested(spec) {
        Some(KohnShamInfraredBlock {
            functional: ks::functional(spec)?.0,
            exact_exchange: reference.exact_exchange.ok_or_else(inconsistent)?,
            grid: ks::canonical_grid(spec)?,
            grid_points: ecp.ks.as_ref().map(|k| k.grid_points),
            residual_convention: NO_RESPONSE.into(),
        })
    } else {
        None
    };
    let engine = &spec.engine;
    let matrix = &got.matrix;
    let harmonic = AnalyticFrequencyBlock {
        hessian: None,
        isotope_thermo: None,
        isotope_spectrum: None,
        isotope_raman: None,
        algorithm: algorithm(spec),
        reference: spec.method.method.clone(),
        kohn_sham,
        mixed_xc_evaluations: None,
        reference_convention: engine.rohf_convention.clone(),
        basis: pair.basis().name.clone(),
        screening_threshold: 0.,
        reference_convergence: engine.convergence.ok_or_else(inconsistent)?,
        reference_max_iterations: engine.max_iterations.ok_or_else(inconsistent)?,
        reference_linear_dependency_threshold: engine
            .linear_dependency_threshold
            .ok_or_else(inconsistent)?,
        reference_iterations: published.diag.iterations,
        reference_energy_hartree: published.energy.total,
        scf_evaluations: 2 * n + 1,
        response_evaluations: 0,
        mixed_evaluations: 0,
        response_tolerance: 0.,
        response_iterations: Vec::new(),
        response_residuals: Vec::new(),
        gradient_hartree_per_bohr: got.gradient,
        hessian_hartree_per_bohr2: (0..n)
            .map(|i| (0..n).map(|j| matrix.matrix.get(i, j)).collect())
            .collect(),
        wavenumbers: modes.wavenumbers.clone(),
        normal_modes: crate::frequency_response::normal_modes(spec, pair.molecule(), modes)?,
        imaginary: modes.imaginary,
        zero_point_energy: modes.zero_point_energy,
        asymmetry: matrix.asymmetry,
        translational_residual: matrix.translational_residual,
        rigid: modes.rigid.clone(),
        infrared: None,
        spectroscopy_screening_threshold: got.infrared.as_ref().map(|_| 0.),
        infrared_finite_difference: got.infrared,
        raman: None,
    };
    Ok(EcpFrequencies {
        harmonic,
        infrared: None,
        mixed_tolerance: 0.,
        energy_consistency_change: consistency,
        gradient_consistency_change: got.record.energy_gradient_change,
        directional_refinement: Vec::new(),
        mixed_refinement: Vec::new(),
        thermochemistry: None,
        finite_difference: Some(got.record),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_mol::{Atom, Point};

    fn pair(x: f64) -> Molecule {
        Molecule::new(
            vec![
                Atom::new("H", Point::bohr(0., 0., 0.)).unwrap(),
                Atom::new("I", Point::bohr(0., 0., x)).unwrap(),
            ],
            0,
            1,
        )
        .unwrap()
    }

    #[test]
    fn a_stencil_point_names_one_signed_coordinate() {
        let reference = pair(3.0);
        assert_eq!(displacement(&reference, &pair(3.005)).unwrap(), (5, true));
        assert_eq!(displacement(&reference, &pair(2.995)).unwrap(), (5, false));
        // The reference itself, or two coordinates moved, is not a stencil point.
        assert!(displacement(&reference, &reference).is_err());
        let mut both = pair(3.005);
        both.atoms[0].position.x = 1e-3;
        assert!(displacement(&reference, &both).is_err());
    }
}

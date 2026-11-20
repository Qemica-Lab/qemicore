//! Explicit native RHF/UHF/ROHF nuclear-response IR dispatch and pre-SCF admission.
use crate::frequency_response::Reference as NuclearReference;
use crate::frequency_response::{reference_convention, restricted_open};
use qemicore_basis::BasisSet;
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        job::JobSpec,
        plan::PlanDocument,
        result::{AnalyticInfraredBlock, InfraredModeResponseBlock},
    },
};
use qemicore_mol::Molecule;
use qemicore_opt::vibrations::{self, Vibrations};
use qemicore_scf::{
    ScfSettings,
    cphf::{self, directional::molecular},
    driver::FockBuild,
};
use qemicore_tensor::workspace::Reservation;

mod cache;
mod ks;
pub(crate) use cache::is_current;
pub(crate) use ks::metadata as ks_metadata;
pub(crate) use ks::workspace_bytes as ks_workspace_bytes;
pub(crate) use ks::{RKS_ALGORITHM, UKS_ALGORITHM};

pub(crate) fn kohn_sham(spec: &JobSpec) -> bool {
    !spec.method.functional.is_empty() || spec.method.xc.is_some()
}

pub(crate) fn response_tolerance(spec: &JobSpec) -> f64 {
    if kohn_sham(spec) {
        qemicore_scf::cpks::TOLERANCE
    } else {
        cphf::TOLERANCE
    }
}

pub(crate) const ALGORITHM: &str = "native-rhf-nuclear-cphf-ir-v1";
pub(crate) const UHF_ALGORITHM: &str = "native-uhf-nuclear-cphf-ir-v1";
pub(crate) const ROHF_ALGORITHM: &str = "native-rohf-nuclear-cphf-ir-v1";
// Consistency gates, not error estimates or electronic-root certificates.
pub(crate) const PRIMARY_DENSITY_TOLERANCE: f64 = 2e-7;
pub(crate) const PRIMARY_ENERGY_TOLERANCE: f64 = 2e-7;
// Retained parent matrices/Hessian/modes and the bounded response metadata.
const RETAINED_BYTES: u64 = 2 << 20;

pub(crate) fn unrestricted(spec: &JobSpec) -> bool {
    spec.method.method.eq_ignore_ascii_case("UHF")
        || (spec.method.method.eq_ignore_ascii_case("HF") && spec.mol.mult != 1)
}

pub(crate) fn algorithm(spec: &JobSpec) -> &'static str {
    if kohn_sham(spec) {
        if unrestricted(spec) {
            UKS_ALGORITHM
        } else {
            RKS_ALGORITHM
        }
    } else if unrestricted(spec) {
        UHF_ALGORITHM
    } else if restricted_open(spec) {
        ROHF_ALGORITHM
    } else {
        ALGORITHM
    }
}

pub(crate) fn reference_label(spec: &JobSpec) -> &'static str {
    if kohn_sham(spec) {
        return if unrestricted(spec) { "UKS" } else { "RKS" };
    }
    crate::frequency_response::reference_label(spec)
}

pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.task.prop == "frequencies"
        && spec.engine.ir_response.as_deref() == Some("analytic")
        && !crate::frequency_response::requested(spec)
}

pub(crate) fn resolve(spec: &JobSpec) -> Result<bool> {
    let Some(route) = spec.engine.ir_response.as_deref() else {
        return Ok(false);
    };
    if spec.task.prop != "frequencies" {
        return Err(invalid(
            "an IR response route applies only to frequency jobs",
        ));
    }
    match route {
        "finite-difference" if spec.engine.ir_step.is_some() => return Ok(false),
        "finite-difference" => return Err(invalid("finite-difference IR requires engine.ir_step")),
        "analytic" => (),
        _ => return Err(invalid("choose analytic or finite-difference")),
    }
    if spec.engine.ir_step.is_some() {
        return Err(invalid(
            "analytic IR has no dipole displacement; omit engine.ir_step",
        ));
    }
    if !matches!(
        spec.method.method.to_ascii_uppercase().as_str(),
        "HF" | "RHF" | "UHF" | "ROHF"
    ) || (spec.method.method.eq_ignore_ascii_case("RHF") && spec.mol.mult != 1)
        || (kohn_sham(spec) && restricted_open(spec))
        || !spec.method.solvent.is_empty()
        || spec.method.nuclei.is_some()
        || spec.task.target.is_some()
        || spec.engine.fock.as_deref().is_some_and(|f| f != "dense")
        || ((unrestricted(spec) || restricted_open(spec) || kohn_sham(spec))
            && qemicore_basis::auto::ladder::parse(&spec.method.basis)?.is_some())
    {
        return Err(QError::Unsupported { what: "analytic IR for this reference".into(),
            hint: Some("use all-electron RHF/UHF/ROHF/HF (optionally a functional on RHF/UHF/HF) with dense Fock, a fixed basis and no accuracy target; fitted, model and relativistic analytic IR jobs are not implemented".into()) });
    }
    Ok(true)
}

pub(crate) fn validate_domain(spec: &JobSpec, mol: &Molecule, basis: &BasisSet) -> Result<()> {
    if requested(spec) {
        resolve(spec)?;
        mol.validate()?;
        qemicore_ints::autodiff::validate(mol, basis)?;
        if mol.occupation()?.alpha > basis.n_functions() {
            return Err(invalid(
                "insufficient orbitals for the requested occupation",
            ));
        }
    }
    Ok(())
}

// Combined extra IR-stage peak, not a full nuclear-Hessian workspace claim.
pub(crate) fn workspace_bytes(spec: &JobSpec, functions: usize) -> Result<u64> {
    use qemicore_ints::autodiff::{position, response};
    if kohn_sham(spec) {
        return ks::workspace_bytes(spec, functions, crate::settings::molecule_of(spec)?.len());
    }
    let out = if unrestricted(spec) {
        cphf::directional::unrestricted::output_bytes(functions)?
    } else if restricted_open(spec) {
        cphf::directional::restricted_open::output_bytes(functions)?
    } else {
        cphf::directional::output_bytes(functions)?
    };
    let solve = response::OUTPUT_BYTES
        + out
        + cphf::open_shell::workspace_bytes(functions, 1)?
        + 16 * (functions as u64).pow(2) * 8;
    let property = response::OUTPUT_BYTES
        + out
        + if unrestricted(spec) || restricted_open(spec) {
            1 << 20
        } else {
            0
        }
        + position::OUTPUT_BYTES
        + position::WORKSPACE_BYTES.max(qemicore_props::dipole::directional::WORKSPACE_BYTES);
    let scratch = molecular::REFERENCE_SCRATCH_BYTES
        .max(response::OUTPUT_BYTES + response::WORKSPACE_BYTES)
        .max(solve)
        .max(property);
    // One MiB additionally bounds the generic mode projector's retained bands.
    Ok(RETAINED_BYTES + (1 << 20) + molecular::REFERENCE_BYTES + scratch)
}

pub(crate) fn admit<'a>(
    ctx: &'a Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    basis: &BasisSet,
    settings: ScfSettings,
) -> Result<Option<Reservation<'a>>> {
    if !requested(spec) {
        return Ok(None);
    }
    ctx.check_cancelled()?;
    validate_domain(spec, mol, basis)?;
    if settings.fock != FockBuild::Dense {
        return Err(invalid("analytic IR requires dense HF/KS"));
    }
    let n = basis.n_functions() as u64;
    ctx.memory()
        .check(workspace_bytes(spec, basis.n_functions())? + 8 * n.pow(4))?;
    // A projected primary reference is a different finite-dimensional model,
    // not merely the same full-rank calculation with looser SCF convergence.
    validate_primary_rank(ctx, mol, basis, settings.linear_dependency_threshold)?;
    Ok(Some(Reservation::new(ctx, RETAINED_BYTES)?))
}

pub(crate) fn validate_primary_rank(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    cutoff: f64,
) -> Result<()> {
    use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
    let _scratch = Reservation::new(ctx, 1 << 20)?;
    let overlap = MdEngine.one_electron(
        ctx,
        mol,
        basis,
        OneElectronOperator::Overlap,
        Derivative::Value,
    )?;
    if qemicore_tensor::linalg::sqrt_inv_sym(ctx, &overlap, cutoff)?.cols() != basis.n_functions() {
        return Err(QError::Unsupported { what: "analytic IR with a projected primary overlap space".into(),
            hint: Some("use a linearly independent basis and a cutoff retaining full overlap rank; rank/root continuity across Hessian displacements is not certified".into()) });
    }
    Ok(())
}

pub(crate) fn cached_plan(
    ctx: &Ctx,
    spec: &JobSpec,
    has_store: bool,
) -> Result<Option<PlanDocument>> {
    if !requested(spec) || !has_store {
        return Ok(None);
    }
    let plan = crate::plan_with_ctx(ctx, spec)?;
    ctx.memory().check(plan.memory.required_bytes)?;
    let mol = crate::settings::molecule_of(&plan.spec)?;
    let basis = BasisSet::build(&plan.basis.name, &mol)?;
    let cutoff = plan
        .spec
        .engine
        .linear_dependency_threshold
        .ok_or_else(|| invalid("canonical overlap cutoff is missing"))?;
    validate_primary_rank(ctx, &mol, &basis, cutoff)?;
    Ok(Some(plan))
}

pub(crate) fn run(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    modes: &Vibrations,
    primary_rhf: Option<&qemicore_scf::rhf::RhfResult>,
    primary_uhf: Option<&qemicore_scf::uhf::UhfResult>,
    primary_rohf: Option<&qemicore_scf::rohf::RohfResult>,
) -> Result<AnalyticInfraredBlock> {
    if kohn_sham(spec) {
        return ks::run(ctx, spec, mol, modes, primary_rhf, primary_uhf);
    }
    ctx.check_cancelled()?;
    let basis = BasisSet::build(&crate::settings::largest_rung(&spec.method.basis), mol)?;
    validate_domain(spec, mol, &basis)?;
    let stage = ctx.stage("analytic_ir");
    let ctx = &*stage;
    // The mode projector validates first; lazily converge one reusable reference
    // on its first positive-mode callback. Atoms/nonpositive sets need no SCF.
    let mut reference = None;
    let mut primary_match = None;
    let mut responses = Vec::with_capacity(modes.normal_modes.len());
    let result = vibrations::infrared_response(ctx, mol, modes, |c, direction| {
        c.check_cancelled()?;
        if reference.is_none() {
            let next = NuclearReference::new(ctx, spec, mol, &basis)?;
            if let NuclearReference::Uhf(r) = &next {
                primary_match = Some(match_primary(
                    primary_uhf.ok_or_else(|| invalid("missing primary UHF reference"))?,
                    r.state(),
                )?);
            }
            if let NuclearReference::Rohf(r) = &next {
                primary_match = Some(match_primary_rohf(
                    primary_rohf.ok_or_else(|| invalid("missing primary ROHF reference"))?,
                    r.state(),
                )?);
            }
            reference = Some(next);
        }
        let r = reference
            .as_ref()
            .ok_or_else(|| invalid("missing positive-mode reference"))?
            .dipole(direction)?;
        responses.push(InfraredModeResponseBlock {
            dipole_derivative_au: r.dipole.fixed_origin_derivative,
            energy_derivative: r.energy_derivative,
            iterations: r.iterations,
            relative_residual: r.residual,
        });
        Ok(r.dipole.fixed_origin_derivative)
    })?;
    let mut responses = responses.into_iter();
    let diagnostics = modes
        .wavenumbers
        .iter()
        .map(|&w| if w > 0. { responses.next() } else { None })
        .collect();
    Ok(AnalyticInfraredBlock {
        algorithm: algorithm(spec).into(),
        reference: reference_label(spec).into(),
        kohn_sham: None,
        reference_convention: reference_convention(spec).map(str::to_owned),
        basis: basis.name.clone(),
        screening_threshold: 0.,
        reference_convergence: molecular::CONVERGENCE,
        reference_max_iterations: molecular::MAX_SCF_ITERATIONS,
        reference_linear_dependency_threshold: molecular::LINEAR_DEPENDENCY_THRESHOLD,
        reference_iterations: reference.as_ref().map(NuclearReference::iterations),
        reference_energy_hartree: reference.as_ref().map(NuclearReference::energy),
        primary_density_max_difference: primary_match.map(|m| m.0),
        primary_energy_difference_hartree: primary_match.map(|m| m.1),
        scf_evaluations: usize::from(reference.is_some()),
        response_evaluations: result.bands.evaluations,
        response_tolerance: cphf::TOLERANCE,
        origin_bohr: [0.; 3],
        dipole_derivatives_au: result.bands.dipole_derivatives,
        intensities_km_mol: result.bands.intensities,
        modes: diagnostics,
    })
}

fn match_primary(
    primary: &qemicore_scf::uhf::UhfResult,
    response: &qemicore_scf::uhf::UhfResult,
) -> Result<(f64, f64)> {
    match_spin_data(
        [&primary.alpha.density, &primary.beta.density],
        [&response.alpha.density, &response.beta.density],
        [primary.alpha.n_occupied, primary.beta.n_occupied],
        [response.alpha.n_occupied, response.beta.n_occupied],
        [primary.energy_total, response.energy_total],
        "UHF",
    )
}

fn match_primary_rohf(
    primary: &qemicore_scf::rohf::RohfResult,
    response: &qemicore_scf::rohf::RohfResult,
) -> Result<(f64, f64)> {
    match_spin_data(
        [&primary.density_alpha, &primary.density_beta],
        [&response.density_alpha, &response.density_beta],
        [primary.occupation.alpha, primary.occupation.beta],
        [response.occupation.alpha, response.occupation.beta],
        [primary.energy_total, response.energy_total],
        "ROHF",
    )
}

fn match_spin_data(
    primary: [&qemicore_tensor::dense::Matrix<f64>; 2],
    response: [&qemicore_tensor::dense::Matrix<f64>; 2],
    primary_occupation: [usize; 2],
    response_occupation: [usize; 2],
    energies: [f64; 2],
    label: &str,
) -> Result<(f64, f64)> {
    let energy = (energies[0] - energies[1]).abs();
    let mut density = 0.0_f64;
    for spin in 0..2 {
        let (a, b) = (primary[spin], response[spin]);
        if primary_occupation[spin] != response_occupation[spin]
            || (a.rows(), a.cols()) != (b.rows(), b.cols())
            || !a.all_finite()
            || !b.all_finite()
        {
            return Err(invalid("incompatible primary and IR spin densities"));
        }
        for (a, b) in a.as_slice().iter().zip(b.as_slice()) {
            density = density.max((a - b).abs());
        }
    }
    if !energy.is_finite()
        || energy > PRIMARY_ENERGY_TOLERANCE
        || density > PRIMARY_DENSITY_TOLERANCE
    {
        return Err(invalid(&format!(
            "primary {label} and unscreened IR references disagree; tighten primary SCF convergence or use finite-difference IR on its root",
        )));
    }
    Ok((density, energy))
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "engine.ir_response".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rohf_primary_matching_checks_both_spins_even_when_total_density_is_unchanged() {
        use qemicore_mol::{Atom, Point};
        let ctx = Ctx::new();
        let mol =
            Molecule::new(vec![Atom::new("H", Point::bohr(0., 0., 0.)).unwrap()], 0, 2).unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let r = crate::molecular_response::RestrictedOpenReference::new(
            &ctx,
            &mol,
            &basis,
            qemicore_scf::rohf::Convention::Roothaan,
        )
        .unwrap();
        assert_eq!(match_primary_rohf(r.state(), r.state()).unwrap(), (0., 0.));
        for case in 0..8 {
            let mut bad = r.state().clone();
            match case {
                0 => bad
                    .density_alpha
                    .set(0, 0, bad.density_alpha.get(0, 0) + 0.001),
                1 => bad.density_beta.set(0, 0, 0.001),
                2 => bad.energy_total += 0.001,
                3 => bad.occupation.beta = 1,
                4 => bad.density_alpha.set(0, 0, f64::NAN),
                5 => bad.energy_total = f64::NAN,
                6 => bad.density_beta = qemicore_tensor::dense::Matrix::square(2),
                _ => {
                    bad.density_alpha
                        .set(0, 0, bad.density_alpha.get(0, 0) + 0.001);
                    bad.density_beta.set(0, 0, -0.001);
                }
            }
            assert!(match_primary_rohf(&bad, r.state()).is_err(), "case {case}");
        }
        drop(r);
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn primary_matching_rejects_each_spin_energy_occupation_and_nonfinite_data() {
        use qemicore_mol::{Atom, Point};
        let ctx = Ctx::new();
        let mol =
            Molecule::new(vec![Atom::new("H", Point::bohr(0., 0., 0.)).unwrap()], 0, 2).unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let r = crate::molecular_response::UnrestrictedReference::new(&ctx, &mol, &basis).unwrap();
        assert_eq!(match_primary(r.state(), r.state()).unwrap(), (0., 0.));
        for case in 0..6 {
            let mut bad = r.state().clone();
            match case {
                0 => bad
                    .alpha
                    .density
                    .set(0, 0, bad.alpha.density.get(0, 0) + 0.001),
                1 => bad.beta.density.set(0, 0, 0.001),
                2 => bad.energy_total += 0.001,
                3 => bad.beta.n_occupied = 1,
                4 => bad.alpha.density.set(0, 0, f64::NAN),
                _ => bad.energy_total = f64::NAN,
            }
            assert!(match_primary(&bad, r.state()).is_err(), "case {case}");
        }
        drop(r);
        assert_eq!(ctx.memory().used(), 0);
    }
}

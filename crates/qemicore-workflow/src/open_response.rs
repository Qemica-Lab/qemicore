//! Native UHF/ROHF static polarizability from spin-resolved orbital response.
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator, Repulsion};
use qemicore_mol::Molecule;
use qemicore_scf::{ScfSettings, cphf, rohf::RohfResult, uhf::UhfResult};
use qemicore_tensor::workspace::Reservation;

pub(crate) const ALGORITHM: &str = "native-open-cphf-cg-v1";

// Retained Hessian/modes, displaced response diagnostics and mode temporaries.
// This bounds the Raman stage, not a complete nuclear-gradient workspace.
pub(crate) fn spectroscopy_storage(atoms: usize) -> Result<u64> {
    let coordinates = (atoms as u64).checked_mul(3).ok_or_else(overflow)?;
    coordinates
        .checked_mul(coordinates)
        .and_then(|n| n.checked_mul(64))
        .and_then(|n| n.checked_add(coordinates.checked_mul(4096)?))
        .and_then(|n| n.checked_add(65536 + (1 << 20) - 1))
        .filter(|&n| isize::try_from(n).is_ok())
        .map(|n| (n >> 20) << 20)
        .ok_or_else(overflow)
}

pub(crate) struct Solved {
    pub polarizability: qemicore_props::polarizability::Polarizability,
    pub details: qemicore_common::schema::result::HartreeFockResponseBlock,
}

#[derive(Clone, Copy)]
pub(crate) enum Reference<'a> {
    Uhf(&'a UhfResult),
    Rohf(&'a RohfResult),
}

pub(crate) fn workspace_bytes(functions: usize) -> Result<u64> {
    // The CPHF reservation remains live while orbital-Hessian constructors
    // admit 8 matrices per spin channel and native providers admit their own
    // outputs/scratch. In particular a direct paired-spin build can hold
    // GROUP sets of (J_alpha,K_alpha,J_beta,K_beta). These checks consume free
    // headroom, not the already-reserved CPHF region. Include both allowances
    // conservatively for every representation; do not weaken nested admission.
    let provider = (functions as u64)
        .checked_mul(functions as u64)
        .and_then(|n| n.checked_mul(8))
        .and_then(|n| n.checked_mul(16 + 4 * qemicore_ints::direct::GROUP as u64))
        .ok_or_else(overflow)?;
    reference_bytes(functions)?
        .checked_add(cphf::open_shell::workspace_bytes(functions, 3)?)
        .and_then(|n| n.checked_add(provider))
        .ok_or_else(overflow)
}

// Live reference, preparation, spin Focks and three perturbations. Integral
// storage and the CPHF solver's own matrix/rotation allowance are additional.
pub(crate) fn reference_bytes(functions: usize) -> Result<u64> {
    functions
        .checked_mul(functions)
        .and_then(|n| n.checked_mul(256))
        .and_then(|n| n.checked_add(65536 + (1 << 20) - 1))
        .filter(|&n| isize::try_from(n).is_ok())
        .and_then(|n| u64::try_from((n >> 20) << 20).ok())
        .ok_or_else(|| QError::InvalidInput {
            field: "response.workspace".into(),
            message: "reference workspace overflow".into(),
        })
}

pub(crate) fn solve(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: MdEngine,
    reference: Reference<'_>,
    settings: ScfSettings,
) -> Result<(qemicore_props::polarizability::Polarizability, Vec<usize>)> {
    let solved = solve_detailed(ctx, mol, basis, engine, reference, settings)?;
    Ok((solved.polarizability, solved.details.iterations))
}

fn solve_detailed(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: MdEngine,
    reference: Reference<'_>,
    settings: ScfSettings,
) -> Result<Solved> {
    let _memory = Reservation::new(ctx, reference_bytes(basis.n_functions())?)?;
    let (density, coefficients, occupation) = match reference {
        Reference::Uhf(r) => (
            [&r.alpha.density, &r.beta.density],
            [&r.alpha.coefficients, &r.beta.coefficients],
            [r.alpha.n_occupied, r.beta.n_occupied],
        ),
        Reference::Rohf(r) => (
            [&r.density_alpha, &r.density_beta],
            [&r.coefficients; 2],
            [r.occupation.alpha, r.occupation.beta],
        ),
    };
    let prep = qemicore_scf::driver::prepare(
        ctx,
        mol,
        basis,
        &engine,
        settings,
        occupation[0].max(occupation[1]),
    )?;
    let integral_bytes = match &prep.eri {
        Repulsion::Dense(v) => v.len() * 8,
        Repulsion::Packed(p) => p.values().len() * 8,
        Repulsion::Fitted(f) => f.b.len() * 8,
        Repulsion::FittedPacked(f) => f.b.len() * 8,
        Repulsion::Direct(_) => 0,
    };
    let _integrals = Reservation::new(
        ctx,
        u64::try_from(integral_bytes).map_err(|_| QError::Internal {
            location: "open_response".into(),
            message: "integral size overflow".into(),
        })?,
    )?;
    let (ja, ka, jb, kb) = prep.eri.build_jk_pair(ctx, density[0], density[1])?;
    let total = prep.h_core.axpy(1., &ja.axpy(1., &jb)?)?;
    let fock = [total.axpy(-1., &ka)?, total.axpy(-1., &kb)?];
    let mut dipoles = Vec::with_capacity(3);
    for axis in [Axis::X, Axis::Y, Axis::Z] {
        ctx.check_cancelled()?;
        dipoles.push(engine.one_electron(
            ctx,
            mol,
            basis,
            OneElectronOperator::Dipole(axis),
            Derivative::Value,
        )?);
    }
    let solved = match reference {
        Reference::Uhf(_) => cphf::open_shell::solve_uhf(
            ctx,
            [&fock[0], &fock[1]],
            coefficients,
            occupation,
            &prep.eri,
            &dipoles,
        )?,
        Reference::Rohf(_) => cphf::open_shell::solve_rohf(
            ctx,
            [&fock[0], &fock[1]],
            coefficients[0],
            occupation,
            &prep.eri,
            &dipoles,
        )?,
    };
    Ok(assemble(solved, matches!(reference, Reference::Rohf(_))))
}

fn assemble(solved: cphf::Response, shared: bool) -> Solved {
    let mut tensor_au = [[0.; 3]; 3];
    let mut asymmetry = 0.0_f64;
    for (i, row) in tensor_au.iter_mut().enumerate() {
        for (j, entry) in row.iter_mut().enumerate() {
            *entry = 0.5 * (solved.tensor[i][j] + solved.tensor[j][i]);
            asymmetry = asymmetry.max((solved.tensor[i][j] - solved.tensor[j][i]).abs());
        }
    }
    Solved {
        polarizability: qemicore_props::polarizability::Polarizability {
            tensor_au,
            field: 0.,
            asymmetry,
        },
        details: qemicore_common::schema::result::HartreeFockResponseBlock {
            algorithm: ALGORITHM.into(),
            reference: if shared { "ROHF" } else { "UHF" }.into(),
            raw_au: std::array::from_fn(|i| std::array::from_fn(|j| solved.tensor[i][j])),
            iterations: solved.iterations,
            relative_residual: solved.residual,
            tolerance: cphf::TOLERANCE,
        },
    }
}

pub(crate) fn raman_requested(spec: &qemicore_common::schema::job::JobSpec) -> bool {
    spec.task.prop == "frequencies"
        // Analytic-Hessian jobs own their unscreened displaced spectroscopy
        // and cache schema under freq_analytic, not the ordinary freq block.
        && !crate::frequency_response::requested(spec)
        && spec.engine.raman_step.is_some()
        && spec.engine.raman_field.is_none()
        && spec.method.functional.is_empty()
        && spec.method.xc.is_none()
        && (matches!(
            spec.method.method.to_ascii_uppercase().as_str(),
            "UHF" | "ROHF"
        ) || (spec.method.method.eq_ignore_ascii_case("HF") && spec.mol.mult != 1))
}

pub(crate) fn raman_workspace(functions: usize, atoms: usize) -> Result<u64> {
    let storage = spectroscopy_storage(atoms)?;
    workspace_bytes(functions)?
        .checked_add(
            reference_bytes(functions)?
                .checked_mul(2)
                .ok_or_else(overflow)?,
        )
        .and_then(|n| n.checked_add(storage))
        .and_then(|n| n.checked_add((atoms as u64).checked_mul(512)?))
        .ok_or_else(overflow)
}

pub(crate) fn admit_raman<'a>(
    ctx: &'a Ctx,
    spec: &qemicore_common::schema::job::JobSpec,
    mol: &Molecule,
    basis: &BasisSet,
    settings: ScfSettings,
) -> Result<Option<Reservation<'a>>> {
    if !raman_requested(spec) {
        return Ok(None);
    }
    ctx.check_cancelled()?;
    let bytes = raman_workspace(basis.n_functions(), mol.atoms.len())?
        .checked_add(crate::ks_response::integral_bytes(
            mol,
            basis.n_functions(),
            settings.fock,
        )?)
        .ok_or_else(overflow)?;
    ctx.memory().check(bytes)?;
    Ok(Some(Reservation::new(
        ctx,
        reference_bytes(basis.n_functions())?,
    )?))
}

pub(crate) fn at_geometry(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: ScfSettings,
    shared: bool,
) -> Result<Solved> {
    ctx.check_cancelled()?;
    let integrals = crate::ks_response::integral_bytes(mol, basis.n_functions(), settings.fock)?;
    let bytes = workspace_bytes(basis.n_functions())?
        .checked_add(reference_bytes(basis.n_functions())?)
        .and_then(|n| n.checked_add(integrals))
        .ok_or_else(overflow)?;
    ctx.memory().check(bytes)?;
    let _reference = Reservation::new(ctx, reference_bytes(basis.n_functions())?)?;
    let full_rank = |columns| -> Result<()> {
        if columns == basis.n_functions() {
            return Ok(());
        }
        Err(QError::Unsupported { what: "Raman response on an overlap-projected reference".into(),
            hint: Some("use a linearly independent basis; changing overlap rank across displacements is unsupported".into()) })
    };
    if shared {
        let reference = qemicore_scf::rohf::run(ctx, mol, basis, &MdEngine, settings)?;
        full_rank(reference.coefficients.cols())?;
        solve_detailed(
            ctx,
            mol,
            basis,
            MdEngine,
            Reference::Rohf(&reference),
            settings,
        )
    } else {
        let reference = qemicore_scf::uhf::run_with(ctx, mol, basis, &MdEngine, settings, None)?;
        full_rank(reference.alpha.coefficients.cols())?;
        full_rank(reference.beta.coefficients.cols())?;
        solve_detailed(
            ctx,
            mol,
            basis,
            MdEngine,
            Reference::Uhf(&reference),
            settings,
        )
    }
}

fn overflow() -> QError {
    QError::InvalidInput {
        field: "response.workspace".into(),
        message: "response workspace overflow".into(),
    }
}

pub(crate) fn raman_cache_is_current(
    result: &qemicore_common::schema::result::CalcResult,
    plan: Option<&qemicore_common::schema::plan::PlanDocument>,
) -> bool {
    let Some(plan) = plan else {
        return false;
    };
    let Some(freq) = &result.freq else {
        return false;
    };
    let Some(block) = &freq.raman else {
        return false;
    };
    let Some(responses) = &block.hartree_fock else {
        return false;
    };
    let shared = plan.spec.method.method.eq_ignore_ascii_case("ROHF");
    let count = 2 * freq.wavenumbers.iter().filter(|&&w| w > 0.0).count();
    let mut asymmetry = 0.0_f64;
    for hf in responses {
        if hf.algorithm != ALGORITHM
            || hf.reference != if shared { "ROHF" } else { "UHF" }
            || hf.tolerance.to_bits() != cphf::TOLERANCE.to_bits()
            || !hf.relative_residual.is_finite()
            || !(0.0..=cphf::TOLERANCE).contains(&hf.relative_residual)
            || hf.iterations.len() != 3
            || hf.iterations.iter().any(|&n| n > cphf::MAX_ITERATIONS)
        {
            return false;
        }
        for i in 0..3 {
            for j in 0..3 {
                if !hf.raw_au[i][j].is_finite() {
                    return false;
                }
                asymmetry = asymmetry.max((hf.raw_au[i][j] - hf.raw_au[j][i]).abs());
            }
        }
    }
    result.run.id == plan.run_id
        && result.diag.converged
        && result.status != qemicore_common::schema::result::Status::Fail
        && block.response
            == if shared {
                "static-rohf-cphf"
            } else {
                "static-uhf-cphf"
            }
        && block.field_au.is_none()
        && block.kohn_sham.is_none()
        && plan
            .spec
            .engine
            .raman_step
            .is_some_and(|s| s.to_bits() == block.step_bohr.to_bits())
        && block.scf_evaluations == Some(count)
        && block.polarizability_evaluations == count
        && responses.len() == count
        && block.max_response_asymmetry_au.to_bits() == asymmetry.to_bits()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytic_hessian_owns_raman_dispatch_and_cache_validation() {
        use qemicore_common::schema::job::JobSpec;
        for method in ["HF", "UHF", "ROHF"] {
            let mut spec = JobSpec::from_json(
                &serde_json::json!({
                    "mol": {"geom": "Li 0 0 0\nH 0 0 1.6", "charge": 1, "mult": 2},
                    "method": {"method": method, "basis": "STO-3G"},
                    "task": {"prop": "frequencies"},
                    "engine": {"raman_step": 0.001}
                })
                .to_string(),
            )
            .unwrap();
            assert!(raman_requested(&spec));
            spec.engine.hessian_response = Some("finite-difference".into());
            assert!(raman_requested(&spec));
            spec.engine.hessian_response = Some("analytic".into());
            assert!(!raman_requested(&spec));
            spec.engine.hessian_response = None;
            spec.engine.raman_field = Some(0.0001);
            assert!(!raman_requested(&spec));
        }
    }

    #[test]
    fn displaced_hf_refuses_rank_loss_and_releases_budget() {
        let mol =
            qemicore_mol::io::parse("H 0 0 0\nH 0 0 0.74", qemicore_mol::io::Format::Xyz, 1, 2)
                .unwrap();
        let mut basis = BasisSet::build("STO-3G", &mol).unwrap();
        basis.shells.extend(basis.shells.clone());
        let mut settings = ScfSettings {
            guess: qemicore_scf::guess::InitialGuess::Core,
            ..ScfSettings::default()
        };
        settings.stability.mode = qemicore_scf::stability::StabilityMode::Off;
        for shared in [false, true] {
            let ctx = Ctx::new();
            let error = at_geometry(&ctx, &mol, &basis, settings, shared)
                .err()
                .unwrap();
            assert!(
                matches!(error, QError::Unsupported { ref what, .. } if what.contains("overlap-projected")),
                "{error}"
            );
            assert_eq!(ctx.memory().used(), 0);
            let low = Ctx::new().with_memory_limit(0);
            assert!(matches!(
                at_geometry(&low, &mol, &basis, settings, shared),
                Err(QError::MemoryExceeded { .. })
            ));
            low.cancel_token().cancel();
            assert!(matches!(
                at_geometry(&low, &mol, &basis, settings, shared),
                Err(QError::Cancelled { .. })
            ));
            assert_eq!(low.memory().used(), 0);
        }
        assert!(raman_workspace(usize::MAX, 2).is_err());
        assert!(raman_workspace(2, usize::MAX).is_err());
    }

    #[test]
    fn hf_raw_response_and_recurrence_diagnostics_are_retained() {
        let result = assemble(
            cphf::Response {
                tensor: vec![vec![1., 2., 3.], vec![4., 5., 6.], vec![7., 8., 9.]],
                iterations: vec![1, 2, 3],
                residual: 1e-12,
            },
            true,
        );
        assert_eq!(
            result.polarizability.tensor_au,
            [[1., 3., 5.], [3., 5., 7.], [5., 7., 9.]]
        );
        assert_eq!(
            result.details.raw_au,
            [[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]]
        );
        assert_eq!(result.details.iterations, vec![1, 2, 3]);
        assert_eq!(
            result.details.relative_residual.to_bits(),
            1e-12_f64.to_bits()
        );
        assert_eq!(result.polarizability.asymmetry.to_bits(), 4.0_f64.to_bits());
        assert_eq!(result.details.reference, "ROHF");
    }
}

//! Native static DFT response and allocation-free workflow admission.
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx, schema::result::KohnShamResponseBlock};
use qemicore_dft::{contribution::XcContribution, grid::GridSettings, xc::XcIntegrator};
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator, Repulsion};
use qemicore_mol::Molecule;
use qemicore_scf::{
    ScfSettings, cpks,
    driver::FockBuild,
    fock::{Density, FockContribution},
    rhf::RhfResult,
    uhf::UhfResult,
};
use qemicore_tensor::{dense::Matrix, mean_field::TwoElectron, workspace::Reservation};

pub(crate) const ALGORITHM: &str = "native-cpks-gmres-fixed-screen-v2";

pub(crate) struct Memory {
    pub persistent: u64,
    pub reference: u64,
    response: u64,
}

impl Memory {
    pub(crate) fn total(&self) -> Result<u64> {
        self.persistent
            .checked_add(self.reference)
            .and_then(|n| n.checked_add(self.response))
            .ok_or_else(overflow)
    }

    // Parent grid/reference remain alive while the displaced response runs.
    pub(crate) fn raman_total(&self, atoms: usize) -> Result<u64> {
        let storage = raman_storage(atoms)?;
        self.total()?
            .checked_add(self.persistent)
            .and_then(|n| n.checked_add(self.reference))
            .and_then(|n| n.checked_add(storage))
            .and_then(|n| n.checked_add((atoms as u64).checked_mul(512)?))
            .ok_or_else(overflow)
    }

    /// [`Self::raman_total`] for a job whose finite-difference Hessian also
    /// holds `displaced` bytes at each displaced geometry.
    ///
    /// The Hessian is finished before the first displaced response starts,
    /// and both run beside the parent's retained grid and reference. So the
    /// displaced gradient takes the place of the displaced response's own
    /// tables, reference and solve, and adds only what it holds beyond them.
    pub(crate) fn raman_total_beside(&self, atoms: usize, displaced: u64) -> Result<u64> {
        displaced
            .saturating_sub(self.total()?)
            .checked_add(self.raman_total(atoms)?)
            .ok_or_else(overflow)
    }
}

use crate::open_response::spectroscopy_storage as raman_storage;

/// Rebuild the native grid and stationary reference at a Raman displacement.
pub(crate) fn at_geometry(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: ScfSettings,
    grid: GridSettings,
    functional: Box<dyn qemicore_dft::functional::Functional>,
    restricted: bool,
) -> Result<Solved> {
    ctx.check_cancelled()?;
    let memory = memory(
        basis.n_functions(),
        mol.atoms.len(),
        grid,
        functional.needs_gradient(),
    )?;
    let bytes = memory
        .total()?
        .checked_add(integral_bytes(mol, basis.n_functions(), settings.fock)?)
        .ok_or_else(overflow)?;
    ctx.memory().check(bytes)?;
    let xc = XcContribution::new(ctx, mol, basis, functional, grid)?;
    let _retained = Reservation::new(ctx, memory.persistent + memory.reference)?;
    let full_rank = |columns: usize| -> Result<()> {
        if columns == basis.n_functions() {
            return Ok(());
        }
        Err(QError::Unsupported {
            what: "Raman response on an overlap-projected reference".into(),
            hint: Some("use a linearly independent basis; changing overlap rank across displacements is not supported".into()),
        })
    };
    if restricted {
        let reference =
            qemicore_scf::rhf::run_with(ctx, mol, basis, &MdEngine, settings, Some(&xc))?;
        full_rank(reference.coefficients.cols())?;
        solve(
            ctx,
            mol,
            basis,
            MdEngine,
            Reference::Rks(&reference),
            settings,
            &xc,
        )
    } else {
        let reference =
            qemicore_scf::uhf::run_with(ctx, mol, basis, &MdEngine, settings, Some(&xc))?;
        full_rank(reference.alpha.coefficients.cols())?;
        full_rank(reference.beta.coefficients.cols())?;
        solve(
            ctx,
            mol,
            basis,
            MdEngine,
            Reference::Uks(&reference),
            settings,
            &xc,
        )
    }
}

pub(crate) fn raman_requested(spec: &qemicore_common::schema::job::JobSpec) -> bool {
    spec.task.prop == "frequencies"
        && !crate::frequency_response::requested(spec)
        && spec.engine.raman_step.is_some()
        && spec.engine.raman_field.is_none()
        && (!spec.method.functional.is_empty() || spec.method.xc.is_some())
}

// Includes an unpruned-grid upper bound, backing-vector capacity, the basis
// table, partition/rule construction and fixed overhead. Reserving that bound
// after construction accounts for the table's lifetime without double-charging
// the basis evaluator's own construction reservation. Provider scratch is extra.
pub(crate) fn memory(
    functions: usize,
    atoms: usize,
    grid: GridSettings,
    gradients: bool,
) -> Result<Memory> {
    let points = grid.max_points(atoms)?;
    let n = functions as u64;
    let a = atoms as u64;
    let per_point = n
        .checked_mul(if gradients { 32 } else { 8 })
        .and_then(|x| x.checked_add(224))
        .ok_or_else(overflow)?;
    let persistent = (points as u64)
        .checked_mul(per_point)
        .and_then(|x| x.checked_add(a.checked_mul(a)?.checked_mul(32)?))
        .and_then(|x| x.checked_add(a.checked_mul(256)?))
        .and_then(|x| x.checked_add(65536 + (1 << 20) - 1))
        .filter(|&x| isize::try_from(x).is_ok())
        .map(|x| (x >> 20) << 20)
        .ok_or_else(overflow)?;
    let response = cpks::workspace_bytes(functions, 3)?
        .checked_add(XcIntegrator::estimate_response_workspace(
            functions, points, false,
        )?)
        .ok_or_else(overflow)?;
    Ok(Memory {
        persistent,
        reference: crate::open_response::reference_bytes(functions)?,
        response,
    })
}

/// What a Kohn-Sham reference with no response stage of its own holds: the
/// basis-value table and one SCF quadrature's per-point terms, from the
/// functions the sampler and the quadrature admit with.
///
/// The response quotes of [`memory`] already carry both inside theirs, on the
/// unpruned-grid bound. This one counts the points the grid builder visits
/// for these elements, pruning included, which no geometry of them exceeds;
/// the grid a run builds is shorter by the points its weight cutoff drops.
pub(crate) fn reference_bytes(
    ctx: &Ctx,
    basis: &BasisSet,
    mol: &Molecule,
    grid: GridSettings,
    gradients: bool,
) -> Result<u64> {
    qemicore_dft::xc::reference_workspace_bytes(ctx, basis, grid.pruned_points(mol)?, gradients)
}

/// What one geometry of a job with an analytic Kohn-Sham gradient holds: the
/// reference while the SCF runs, then the gradient's derivative tables beside
/// the retained table, one stage after the other.
///
/// Both from the functions the sampler, the quadrature and the gradient admit
/// with ([`qemicore_dft::xc::reference_workspace_bytes`],
/// [`qemicore_dft::xc::gradient_workspace_bytes`]), on the point count of
/// [`reference_bytes`]. The gradient is the larger stage unless the basis is
/// so small that one quadrature's per-point terms outweigh a first-derivative
/// table of it; the larger of the two is taken, not assumed.
pub(crate) fn gradient_bytes(
    ctx: &Ctx,
    basis: &BasisSet,
    mol: &Molecule,
    grid: GridSettings,
    gradients: bool,
) -> Result<u64> {
    let points = grid.pruned_points(mol)?;
    Ok(
        qemicore_dft::xc::reference_workspace_bytes(ctx, basis, points, gradients)?.max(
            qemicore_dft::xc::gradient_workspace_bytes(ctx, basis, points, gradients)?,
        ),
    )
}

/// What a Kohn-Sham job with no response stage of its own holds for its
/// references, by how its executor runs them.
///
/// A job that takes an analytic gradient
/// ([`crate::settings::uses_analytic_gradient`]) holds [`gradient_bytes`] at
/// each geometry it visits. An optimization or a saddle search visits its
/// geometries before the reported single point exists, so that is all it
/// holds. A gradient, finite-difference frequencies, a reaction path and a
/// band are evaluated after it, while its basis table is still alive on the
/// result being assembled, and that table is added.
///
/// Every other job is priced at one reference ([`reference_bytes`]): a single
/// point, a finite-field property and a finite-difference derivative. The
/// last two also rebuild their reference beside the reported single point's
/// table, which this does not add: they build no derivative table, and their
/// quote is left as it was.
///
/// A threshold above what the budget is asked for: the tables are
/// admission-checked one at a time when they are built and not reserved, so
/// a run's largest request is its largest table.
pub(crate) fn plain_bytes(
    ctx: &Ctx,
    spec: &qemicore_common::schema::job::JobSpec,
    basis: &BasisSet,
    mol: &Molecule,
    grid: GridSettings,
    gradients: bool,
) -> Result<u64> {
    if !crate::settings::uses_analytic_gradient(spec) {
        return reference_bytes(ctx, basis, mol, grid, gradients);
    }
    let geometry = gradient_bytes(ctx, basis, mol, grid, gradients)?;
    if matches!(spec.task.prop.as_str(), "optimize" | "saddle") {
        return Ok(geometry);
    }
    qemicore_dft::basis_eval::table_bytes(basis.n_functions(), grid.pruned_points(mol)?, gradients)?
        .checked_add(geometry)
        .ok_or_else(overflow)
}

/// What the finite-difference Hessian of a Kohn-Sham frequency job with a
/// response stage holds at a displaced geometry, or nothing when the job's
/// gradient is itself a finite difference.
///
/// A displaced-Raman job and an analytic-infrared one take their Hessian by
/// differencing analytic gradients, each on a reference of its own beside
/// what the response quote retains.
pub(crate) fn displaced_gradient_bytes(
    ctx: &Ctx,
    spec: &qemicore_common::schema::job::JobSpec,
    basis: &BasisSet,
    mol: &Molecule,
    grid: GridSettings,
    gradients: bool,
) -> Result<u64> {
    if !crate::settings::uses_analytic_gradient(spec) {
        return Ok(0);
    }
    gradient_bytes(ctx, basis, mol, grid, gradients)
}

pub(crate) fn integral_bytes(mol: &Molecule, functions: usize, fock: FockBuild) -> Result<u64> {
    let n = functions as u64;
    let count = match fock {
        FockBuild::Dense => n.checked_pow(4),
        FockBuild::Direct => Some(0),
        // The fitted tensor in the triangular pair storage the driver holds.
        FockBuild::DensityFitted { auxiliary } => {
            let aux = BasisSet::build(auxiliary, mol)?.n_functions() as u64;
            n.checked_add(1)
                .and_then(|x| x.checked_mul(n))
                .map(|twice| twice / 2)
                .and_then(|pairs| pairs.checked_mul(aux))
        }
    };
    count.and_then(|x| x.checked_mul(8)).ok_or_else(overflow)
}

#[derive(Clone, Copy)]
pub(crate) enum Reference<'a> {
    Rks(&'a RhfResult),
    Uks(&'a UhfResult),
}

pub(crate) struct Solved {
    pub polarizability: qemicore_props::polarizability::Polarizability,
    pub iterations: Vec<usize>,
    pub details: KohnShamResponseBlock,
}

// The executor retains the reference/grid reservations across this call.
pub(crate) fn solve(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: MdEngine,
    reference: Reference<'_>,
    settings: ScfSettings,
    xc: &XcContribution,
) -> Result<Solved> {
    let (coefficients, occupation, restricted) = match reference {
        Reference::Rks(r) => ([&r.coefficients; 2], [r.n_occupied; 2], true),
        Reference::Uks(r) => (
            [&r.alpha.coefficients, &r.beta.coefficients],
            [r.alpha.n_occupied, r.beta.n_occupied],
            false,
        ),
    };
    // Use exactly the determinant differentiated by CPKS, not the preceding
    // SCF density iterate. No second reference SCF or finite field is used.
    let density = [0, 1].map(|spin| {
        let c = coefficients[spin];
        let mut occupied = Matrix::zeros(c.rows(), occupation[spin]);
        for j in 0..occupied.cols() {
            for i in 0..occupied.rows() {
                occupied.set(i, j, c.get(i, j));
            }
        }
        occupied.matmul(&occupied.transpose())
    });
    let [alpha, beta] = density;
    let (alpha, beta) = (alpha?, beta?);
    let prep = qemicore_scf::driver::prepare(
        ctx,
        mol,
        basis,
        &engine,
        settings,
        occupation[0].max(occupation[1]),
    )?;
    let bytes = match &prep.eri {
        Repulsion::Dense(v) => v.len(),
        Repulsion::Packed(p) => p.values().len(),
        Repulsion::Fitted(f) => f.b.len(),
        Repulsion::FittedPacked(f) => f.b.len(),
        Repulsion::Direct(_) => 0,
    };
    let _integrals = Reservation::new(ctx, (bytes as u64).checked_mul(8).ok_or_else(overflow)?)?;
    let total = alpha.axpy(1.0, &beta)?;
    let interaction = if restricted {
        prep.eri.linearized(ctx, &[&total])?
    } else {
        prep.eri.linearized(ctx, &[&alpha, &beta])?
    };
    let (ja, ka, jb, kb) = interaction.build_jk_pair(ctx, &alpha, &beta)?;
    let core = prep.h_core.axpy(1.0, &ja.axpy(1.0, &jb)?)?;
    let potential = xc
        .evaluate(
            ctx,
            &Density::Unrestricted {
                alpha: &alpha,
                beta: &beta,
            },
        )?
        .fock
        .ok_or_else(|| QError::Internal {
            location: "ks_response".into(),
            message: "XC returned no potential".into(),
        })?;
    let fock = [
        core.axpy(-xc.exact_exchange(), &ka)?
            .axpy(1.0, potential.alpha())?,
        core.axpy(-xc.exact_exchange(), &kb)?
            .axpy(1.0, potential.beta())?,
    ];
    let dipoles = Axis::ALL
        .into_iter()
        .map(|axis| {
            engine.one_electron(
                ctx,
                mol,
                basis,
                OneElectronOperator::Dipole(axis),
                Derivative::Value,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let response = if restricted {
        cpks::solve_rks(
            ctx,
            &fock[0],
            coefficients[0],
            occupation[0],
            &prep.eri,
            &dipoles,
            xc,
        )?
    } else {
        cpks::solve_uks(
            ctx,
            [&fock[0], &fock[1]],
            coefficients,
            occupation,
            &prep.eri,
            &dipoles,
            xc,
        )?
    };
    Ok(assemble(response, restricted))
}

pub(crate) fn assemble(response: cpks::Response, restricted: bool) -> Solved {
    let mut raw = [[0.0; 3]; 3];
    let mut tensor_au = raw;
    let mut asymmetry = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            raw[i][j] = response.tensor[i][j];
            tensor_au[i][j] = 0.5 * (response.tensor[i][j] + response.tensor[j][i]);
            asymmetry = asymmetry.max((response.tensor[i][j] - response.tensor[j][i]).abs());
        }
    }
    Solved {
        polarizability: qemicore_props::polarizability::Polarizability {
            tensor_au,
            field: 0.0,
            asymmetry,
        },
        iterations: response.iterations,
        details: KohnShamResponseBlock {
            algorithm: ALGORITHM.into(),
            reference: if restricted { "RKS" } else { "UKS" }.into(),
            raw_au: raw,
            relative_residual: response.residual,
            tolerance: cpks::TOLERANCE,
        },
    }
}

fn overflow() -> QError {
    QError::InvalidInput {
        field: "response.workspace".into(),
        message: "KS response workspace overflow".into(),
    }
}

pub(crate) fn requested(spec: &qemicore_common::schema::job::JobSpec) -> bool {
    spec.task.prop == "polarizability"
        && spec.engine.response.as_deref() == Some("analytic")
        && (!spec.method.functional.is_empty() || spec.method.xc.is_some())
}

/// The response jobs whose stored results the cache admits under the complete
/// plan. A direct run admits that same total at entry, so one ceiling refuses
/// both or neither; the response stage's own working set is only part of it.
pub(crate) fn admits_complete_plan(spec: &qemicore_common::schema::job::JobSpec) -> bool {
    requested(spec) || raman_requested(spec) || crate::open_response::raman_requested(spec)
}

/// A single point on a Kohn-Sham reference.
///
/// Its plan prices the basis table and the SCF quadrature, and a direct run
/// admits that plan at entry as the response jobs above do. The cache path
/// already admits every ordinary job's plan, so this predicate is not part of
/// [`admits_complete_plan`], whose plan the cache also validates a stored
/// response block against.
pub(crate) fn reference_requested(spec: &qemicore_common::schema::job::JobSpec) -> bool {
    spec.task.prop == "energy" && (!spec.method.functional.is_empty() || spec.method.xc.is_some())
}

/// Entry admission of those jobs in a direct run: the planner's own verdict.
///
/// The plan is compared with the ceiling, not with what is left of it. A cache
/// audit recomputes under a live reservation for the stored document, which no
/// plan prices; charging it here refused the recomputation under a ceiling the
/// plan fits and the stored result is served under. Bytes already in use are
/// still charged where the run needs them, by each stage's own check.
pub(crate) fn admit_complete_plan(
    ctx: &Ctx,
    spec: &qemicore_common::schema::job::JobSpec,
) -> Result<()> {
    if !admits_complete_plan(spec) && !reference_requested(spec) {
        return Ok(());
    }
    ctx.check_cancelled()?;
    let plan = crate::plan::plan_with_ctx(ctx, spec)?;
    let ceiling = ctx.memory().limit();
    if plan.memory.required_bytes > ceiling {
        return Err(QError::MemoryExceeded {
            requested_bytes: plan.memory.required_bytes,
            available_bytes: ceiling,
        });
    }
    Ok(())
}

pub(crate) fn cache_is_current(
    result: &qemicore_common::schema::result::CalcResult,
    plan: Option<&qemicore_common::schema::plan::PlanDocument>,
) -> bool {
    let Some(plan) = plan else {
        return true;
    };
    if raman_requested(&plan.spec) {
        return raman_cache_is_current(result, plan);
    }
    let Some(block) = &result.polarizability else {
        return false;
    };
    let Some(ks) = &block.kohn_sham else {
        return false;
    };
    let reference =
        if plan.spec.method.method.eq_ignore_ascii_case("UHF") || plan.spec.mol.mult != 1 {
            "UKS"
        } else {
            "RKS"
        };
    if result.run.id != plan.run_id
        || !result.diag.converged
        || result.status == qemicore_common::schema::result::Status::Fail
        || block.method != "analytic"
        || block.field_au != 0.0
        || !block
            .iterations
            .as_ref()
            .is_some_and(|v| v.len() == 3 && v.iter().all(|&n| n <= cpks::MAX_ITERATIONS))
        || ks.algorithm != ALGORITHM
        || ks.reference != reference
        || ks.tolerance.to_bits() != cpks::TOLERANCE.to_bits()
        || !ks.relative_residual.is_finite()
        || !(0.0..=cpks::TOLERANCE).contains(&ks.relative_residual)
    {
        return false;
    }
    let mut asymmetry = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            let raw = ks.raw_au[i][j];
            if !raw.is_finite()
                || block.au[i][j].to_bits() != (0.5 * (raw + ks.raw_au[j][i])).to_bits()
            {
                return false;
            }
            asymmetry = asymmetry.max((raw - ks.raw_au[j][i]).abs());
        }
    }
    let tensor = qemicore_props::polarizability::Polarizability {
        tensor_au: block.au,
        field: 0.0,
        asymmetry,
    };
    block.asymmetry.to_bits() == asymmetry.to_bits()
        && block.isotropic_au.to_bits() == tensor.isotropic().to_bits()
        && block.anisotropy_au.to_bits() == tensor.anisotropy().to_bits()
}

fn raman_cache_is_current(
    result: &qemicore_common::schema::result::CalcResult,
    plan: &qemicore_common::schema::plan::PlanDocument,
) -> bool {
    let Some(freq) = &result.freq else {
        return false;
    };
    let Some(block) = &freq.raman else {
        return false;
    };
    let Some(responses) = &block.kohn_sham else {
        return false;
    };
    let open = plan.spec.method.method.eq_ignore_ascii_case("UHF") || plan.spec.mol.mult != 1;
    let count = 2 * freq.wavenumbers.iter().filter(|&&w| w > 0.0).count();
    let mut asymmetry = 0.0_f64;
    for ks in responses {
        if ks.algorithm != ALGORITHM
            || ks.reference != if open { "UKS" } else { "RKS" }
            || ks.tolerance.to_bits() != cpks::TOLERANCE.to_bits()
            || !ks.relative_residual.is_finite()
            || !(0.0..=cpks::TOLERANCE).contains(&ks.relative_residual)
        {
            return false;
        }
        for i in 0..3 {
            for j in 0..3 {
                if !ks.raw_au[i][j].is_finite() {
                    return false;
                }
                asymmetry = asymmetry.max((ks.raw_au[i][j] - ks.raw_au[j][i]).abs());
            }
        }
    }
    result.run.id == plan.run_id
        && result.diag.converged
        && result.status != qemicore_common::schema::result::Status::Fail
        && block.response
            == if open {
                "static-uks-cpks"
            } else {
                "static-rks-cpks"
            }
        && block.field_au.is_none()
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
    fn displaced_ks_refuses_projected_references_and_releases_storage() {
        let mol =
            qemicore_mol::io::parse("H 0 0 0\nH 0 0 0.74", qemicore_mol::io::Format::Xyz, 0, 1)
                .unwrap();
        let mut basis = BasisSet::build("STO-3G", &mol).unwrap();
        basis.shells.extend(basis.shells.clone());
        // SAD assumes the named atom's original shell block. This deliberately
        // redundant custom basis instead needs a basis-independent core guess.
        let mut settings = ScfSettings {
            guess: qemicore_scf::guess::InitialGuess::Core,
            ..ScfSettings::default()
        };
        settings.stability.mode = qemicore_scf::stability::StabilityMode::Off;
        for restricted in [true, false] {
            let ctx = Ctx::new();
            let error = at_geometry(
                &ctx,
                &mol,
                &basis,
                settings,
                GridSettings::coarse(),
                Box::new(qemicore_dft::functional::pbe::Pbe0),
                restricted,
            )
            .err()
            .unwrap();
            assert!(
                matches!(error, QError::Unsupported { ref what, .. } if what.contains("overlap-projected")),
                "{error}"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
        let ctx = Ctx::new().with_memory_limit(0);
        let error = at_geometry(
            &ctx,
            &mol,
            &basis,
            settings,
            GridSettings::coarse(),
            Box::new(qemicore_dft::functional::pbe::Pbe0),
            true,
        )
        .err()
        .unwrap();
        assert!(matches!(error, QError::MemoryExceeded { .. }));
        ctx.cancel_token().cancel();
        let error = at_geometry(
            &ctx,
            &mol,
            &basis,
            settings,
            GridSettings::coarse(),
            Box::new(qemicore_dft::functional::pbe::Pbe0),
            true,
        )
        .err()
        .unwrap();
        assert!(matches!(error, QError::Cancelled { .. }));
        assert_eq!(ctx.memory().used(), 0);
        assert!(raman_storage(usize::MAX).is_err());
    }

    #[test]
    fn raw_nonreciprocal_response_survives_compatibility_symmetrization() {
        let solved = assemble(
            cpks::Response {
                tensor: vec![
                    vec![1.0, 2.0, 3.0],
                    vec![4.0, 5.0, 6.0],
                    vec![7.0, 8.0, 9.0],
                ],
                iterations: vec![3, 4, 5],
                residual: 1e-12,
            },
            false,
        );
        assert_eq!(
            solved.details.raw_au,
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
        );
        assert_eq!(
            solved.polarizability.tensor_au,
            [[1.0, 3.0, 5.0], [3.0, 5.0, 7.0], [5.0, 7.0, 9.0]]
        );
        assert_eq!(solved.polarizability.asymmetry.to_bits(), 4.0_f64.to_bits());
        assert_eq!(
            solved.details.relative_residual.to_bits(),
            1e-12_f64.to_bits()
        );
        assert_eq!(solved.details.reference, "UKS");
    }

    #[test]
    fn response_planning_bounds_real_pruned_grids_and_callback_storage() {
        let mol = qemicore_mol::io::parse(
            "H 0 0 -0.37\nH 0 0 0.37",
            qemicore_mol::io::Format::Xyz,
            0,
            1,
        )
        .unwrap();
        let basis = BasisSet::build("6-31G", &mol).unwrap();
        for mut grid in [GridSettings::coarse(), GridSettings::medium()] {
            for prune in [false, true] {
                grid.prune = prune;
                let ctx = Ctx::new();
                let xc = XcContribution::new(
                    &ctx,
                    &mol,
                    &basis,
                    Box::new(qemicore_dft::functional::pbe::Pbe0),
                    grid,
                )
                .unwrap();
                assert!(xc.points() <= grid.max_points(mol.atoms.len()).unwrap());
                let estimate = memory(basis.n_functions(), mol.atoms.len(), grid, true).unwrap();
                assert!(
                    estimate.response
                        >= cpks::workspace_bytes(basis.n_functions(), 3).unwrap()
                            + xc.response_workspace_bytes().unwrap()
                );
                assert!(estimate.persistent >= (xc.points() * basis.n_functions() * 32) as u64);
                assert_eq!(ctx.memory().used(), 0);
            }
        }
        assert!(memory(usize::MAX, 2, GridSettings::coarse(), true).is_err());
        assert!(GridSettings::coarse().max_points(usize::MAX).is_err());
        assert!(GridSettings::coarse().max_points(0).is_err());
        assert!(
            GridSettings {
                radial: 0,
                ..GridSettings::coarse()
            }
            .max_points(2)
            .is_err()
        );
    }
}

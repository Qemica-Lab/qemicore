//! Bare AO finite-model restriction and actual constructed-target comparison.
pub(super) mod allocation;
pub(super) mod df;
pub(super) mod df_allocation;
pub(super) mod encoding;
pub(super) mod thc;
pub(super) mod uniform;
use qemicore_basis::ecp_library::PairedBasis;
use qemicore_common::{
    Result,
    ctx::Ctx,
    hash::content_hash,
    schema::{active_bound::ActiveBoundInfo, job::JobSpec},
};
use qemicore_corr::{
    active::{ActiveHamiltonian, ActiveSpace},
    ao2mo::ecp::source,
};
use qemicore_ints::relativistic::ecp::LocalTerms;
use qemicore_resource::budget::active_subspace::determinants::{
    self as det, Sector, Space,
    transformed::{comparison, projection},
};
use qemicore_tensor::dense::Matrix;

pub(super) const CONVENTION: &str = "native-paired-restricted-enclosed-resource/2";
pub(super) const MODEL: &str = "Paired bare AO finite-input model: enclosed transform and valence core/active restriction compared with the actual enclosed-Hermitian constructed active operator, including electronic valence-core scalar once; common effective-ion repulsion cancels. The active bound applies about that operator's lowest eigenvalue, not the trial or classical SCF/KS energy. Outside-MP2 is descriptive and not added to the budget. Removed ECP-core electrons are absent. The separate active-factor residual extends the comparison to actual Hermitian factor products; the SF row additionally encloses its actual finite-table operator. Only explicit combined corrections are outward-rounded, not ordinary aggregate budget summation. ECP transferability, earlier AO generation/radial quadrature, physical orthonormality, omitted sectors, basis, spin-orbit and physical accuracy remain unestimated. DF finite-angle, register/synthesis/QPE and complete circuit errors are not certified; no precision-dominance claim.";

pub(super) fn workspace_bytes(ctx: &Ctx, spec: &JobSpec, pair: &PairedBasis) -> Result<u64> {
    let Some(settings) = crate::settings::resolve_active_space(spec)?.filter(|s| s.enclosed) else {
        return Ok(0);
    };
    let n = pair.basis().n_functions();
    if n > det::MAX_ORBITALS {
        return Err(super::super::invalid(
            "task.active_space.diagnostic",
            "paired enclosed requires at most eight full orbitals; no frame truncation",
        ));
    }
    let occupied = pair.occupation().alpha;
    let sector = Sector {
        alpha: occupied,
        beta: occupied,
    };
    let mut maximum = None;
    for core in 0..occupied {
        for m in (occupied - core).max(2)..=n - core {
            if settings.orbitals != 0
                && (settings.orbitals != m || settings.electrons != 2 * (occupied - core))
            {
                continue;
            }
            let space = Space {
                core: (1 << core) - 1,
                active: ((1 << m) - 1) << core,
            };
            if let Ok(plan) = comparison::work_plan(n, n, sector, space) {
                let bytes = plan.bytes + projection::workspace_bytes(n, n, space)?;
                maximum = Some(maximum.unwrap_or(0).max(bytes));
            }
        }
    }
    let native = maximum.ok_or_else(|| {
        super::super::invalid(
            "task.active_space.diagnostic",
            "no admissible enclosed valence sector within 4096 full determinants",
        )
    })?;
    Ok(source::workspace_bytes(ctx, pair)?
        + native
        + encoding::workspace_bytes(n)?
        + uniform::workspace_bytes(spec, n)?
        + allocation::workspace_bytes(spec, n)?
        + df_allocation::workspace_bytes(spec, n)?
        + thc::workspace_bytes(spec, n)?
        + if df::requested(spec) {
            df::workspace_bytes(n)?
        } else {
            0
        }
        + 64 * (n as u64).pow(4)
        + (1 << 20))
}

pub(super) struct Projection {
    pub operator: ActiveHamiltonian,
    pub info: ActiveBoundInfo,
    pub source_hash: String,
}

pub(super) fn prepare(
    ctx: &Ctx,
    pair: &PairedBasis,
    model: &LocalTerms,
    coefficients: &Matrix<f64>,
    space: &ActiveSpace,
) -> Result<Projection> {
    let stage = ctx.stage("ecp/resource/enclosed");
    ctx.check_cancelled()?;
    let source = source::assemble(ctx, pair, model)?;
    let source_hash = content_hash(
        &(
            source.one_body().as_slice(),
            source.two_body(),
            source.ion_repulsion(),
            source.occupation().alpha,
            source.occupation().beta,
        ),
        source::CONVENTION,
    )?
    .to_string();
    let operator = crate::resource_active_bound::project(
        ctx,
        source.one_body(),
        source.two_body(),
        coefficients,
        space,
        true,
    )?;
    let info = crate::resource_active_bound::dense(
        ctx,
        source.one_body(),
        source.two_body(),
        coefficients,
        space,
        &operator,
        true,
    )?;
    drop(stage);
    ctx.check_cancelled()?;
    Ok(Projection {
        operator,
        info,
        source_hash,
    })
}

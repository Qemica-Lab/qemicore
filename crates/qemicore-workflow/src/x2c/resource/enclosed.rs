//! Bare AO finite-model restriction and actual constructed-target comparison.
//!
//! An allocation, THC or joint option extends that comparison to the factor
//! and encoding rows; without one the job and its document are unchanged.
pub(super) mod allocation;
pub(super) mod df_allocation;
pub(super) mod thc;
use super::{Input, invalid};
use qemicore_common::{
    Result,
    ctx::Ctx,
    hash::content_hash,
    schema::{
        active_bound::ActiveBoundInfo,
        error_term::{ConfidenceBasis, ErrorTerm, TermKind},
        job::JobSpec,
        result::EncodingInfo,
        x2c::resource::{FactorResidual, ResourcePlan, factor},
    },
};
use qemicore_corr::{
    active::{ActiveHamiltonian, ActiveSpace},
    ao2mo::x2c::source,
};
use qemicore_resource::{
    budget::{
        Projected,
        active_subspace::determinants::{
            self as det, Sector, Space,
            transformed::{
                comparison,
                factorized::{residual, sf},
                projection,
            },
        },
    },
    encoding::PrecisionSettings,
};
use qemicore_tensor::dense::Matrix;

pub(super) const CONVENTION: &str = "native-sf-x2c-1e-restricted-enclosed-resource/1";
pub(super) const MODEL: &str = "Bare SF-X2C-1e AO finite-input model: enclosed transform and all-electron core/active restriction compared with the actual enclosed-Hermitian constructed active operator, including the doubly occupied electronic-core scalar once; the common nuclear pair energy cancels. The active bound applies about that operator's lowest eigenvalue, not the trial or classical SCF/KS energy. Outside-MP2 is descriptive and not added to the budget. The factorization term remains the ordinary measured f64 residual, not an enclosure, and ordinary aggregate budget summation is not outward-rounded. Earlier AO generation, X2C decoupling and recontraction, physical orthonormality, omitted sectors, basis, spin-orbit, two-electron picture-change and physical accuracy remain unestimated. Finite-table SF, finite-angle DF, register/synthesis/QPE and complete circuit errors are not certified; no precision-dominance claim.";

pub(super) const JOINT_CONVENTION: &str = "native-sf-x2c-1e-restricted-enclosed-joint-allocation/1";

/// A job that extends the comparison to its factor and encoding rows. A THC
/// allocation needs a THC fit and a joint decision needs a family, so these
/// three name every extended request.
pub(super) fn extended(spec: &JobSpec) -> bool {
    spec.task
        .encoding
        .as_ref()
        .is_some_and(|e| e.sf_allocation.is_some() || e.df_allocation.is_some() || e.thc.is_some())
}

pub(super) fn convention(spec: &JobSpec) -> &'static str {
    if crate::resource_joint::requested(spec) {
        JOINT_CONVENTION
    } else if thc::allocation_requested(spec) {
        thc::ALLOCATION_CONVENTION
    } else if thc::requested(spec) {
        thc::CONVENTION
    } else if df_allocation::controls(spec).is_some() {
        df_allocation::CONVENTION
    } else if allocation::controls(spec).is_some() {
        allocation::CONVENTION
    } else {
        CONVENTION
    }
}

/// The limitation statement of an extended convention, `None` for any other:
/// the plain enclosed job keeps its own statement and its measured residual.
pub(super) fn extended_model(convention: &str) -> Option<&'static str> {
    [
        (JOINT_CONVENTION, factor::JOINT_CONVENTION),
        (thc::ALLOCATION_CONVENTION, thc::ALLOCATION_MODEL),
        (thc::CONVENTION, thc::MODEL),
        (df_allocation::CONVENTION, df_allocation::MODEL),
        (allocation::CONVENTION, allocation::MODEL),
    ]
    .into_iter()
    .find(|(name, _)| *name == convention)
    .map(|(_, model)| model)
}

pub(super) fn model(spec: &JobSpec) -> &'static str {
    extended_model(convention(spec)).unwrap_or(MODEL)
}

/// Additional peak of the factor residual, the SF row's comparison and every
/// requested family. Zero unless the job is extended; the frame is the full
/// one, at most eight orbitals, which bounds every active rank.
pub(super) fn extension_bytes(spec: &JobSpec, n: usize) -> Result<u64> {
    if !extended(spec) {
        return Ok(0);
    }
    let parts = [
        residual::workspace_bytes(n, n, n * n)?,
        8 * (n as u64).pow(2),
        sf::workspace_bytes(n, n * n)?,
        allocation::workspace_bytes(spec, n)?,
        df_allocation::workspace_bytes(spec, n)?,
        thc::workspace_bytes(spec, n)?,
    ];
    parts
        .iter()
        .try_fold(0_u64, |sum, bytes| sum.checked_add(*bytes))
        .ok_or_else(|| invalid("task.encoding", "enclosed family workspace overflow"))
}

/// Source assembly plus the largest admitted projection/comparison partition.
pub(super) fn workspace_bytes(ctx: &Ctx, input: &Input<'_>) -> Result<u64> {
    let Some(settings) = input.resource_active.as_ref().filter(|s| s.enclosed) else {
        return Ok(0);
    };
    let n = input.basis.n_functions();
    if n > det::MAX_ORBITALS {
        return Err(invalid(
            "task.active_space.diagnostic",
            "X2C enclosed requires at most eight full orbitals; no frame truncation",
        ));
    }
    let occupied = input.mol.occupation()?.alpha;
    let sector = Sector {
        alpha: occupied,
        beta: occupied,
    };
    let mut maximum = None;
    // AVAS/entropy counts are data-dependent: maximize over every admitted
    // all-electron partition; native checks still refuse the actual selection.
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
        invalid(
            "task.active_space.diagnostic",
            "no admissible enclosed all-electron sector within 4096 full determinants",
        )
    })?;
    Ok(
        source::workspace_bytes(ctx, &input.mol, &input.basis, &input.nuclei)?
            + native
            + 64 * (n as u64).pow(4)
            + (1 << 20),
    )
}

pub(super) struct Projection {
    pub operator: ActiveHamiltonian,
    pub info: ActiveBoundInfo,
    pub source_hash: String,
}

/// `coefficients` is the actual complete selected AO frame, not a rotation.
pub(super) fn prepare(
    ctx: &Ctx,
    input: &Input<'_>,
    coefficients: &Matrix<f64>,
    space: &ActiveSpace,
) -> Result<Projection> {
    let stage = ctx.stage("x2c/resource/enclosed");
    ctx.check_cancelled()?;
    let source = source::assemble(ctx, &input.mol, &input.basis, &input.nuclei)?;
    let source_hash = content_hash(
        &(
            &input.identity.basis_hash,
            &input.identity.nuclei,
            source.one_body().as_slice(),
            source.two_body(),
            source.overlap().as_slice(),
            source.nuclear_repulsion(),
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

/// The actual comparison and factor evidence every family is bound to.
pub(super) type Source<'a> = (&'a ActiveBoundInfo, &'a FactorResidual);
/// Complete DF threshold/width history of an extended job.
pub(super) type DfHistory = qemicore_common::schema::df_allocation::enclosed::Info;

/// Actual constructed active tensor against the actual Hermitian factors, and
/// its outward composition with the AO-to-active comparison. `None` unless
/// the job is extended: a plain enclosed job keeps its measured residual.
pub(super) fn factor_residual(
    ctx: &Ctx,
    extended: bool,
    two: &[f64],
    vectors: &[Matrix<f64>],
    active: Option<&ActiveBoundInfo>,
) -> Result<Option<FactorResidual>> {
    if !extended {
        return Ok(None);
    }
    let active = active.ok_or_else(|| {
        invalid(
            "task.encoding",
            "missing enclosed active source for the requested family",
        )
    })?;
    let stage = ctx.stage("x2c/resource/active-factor-residual");
    ctx.check_cancelled()?;
    let n = active.active.len();
    let evidence = residual::run(ctx, two, vectors, &Matrix::identity(n))?;
    let combined = residual::compose_correction(
        evidence.operator_norm_upper_ha(),
        active.minus_ha,
        active.plus_ha,
    )?;
    let info = FactorResidual {
        method: factor::METHOD.into(),
        native_method: residual::METHOD.into(),
        model: factor::MODEL.into(),
        orbitals: n,
        factors: vectors.len(),
        maximum_residual_upper_ha: evidence.maximum_residual_upper_ha(),
        weighted_residual_upper_ha: evidence.weighted_residual_upper_ha(),
        operator_norm_upper_ha: evidence.operator_norm_upper_ha(),
        combined_minus_ha: combined[0],
        combined_plus_ha: combined[1],
    };
    drop(stage);
    ctx.check_cancelled()?;
    Ok(Some(info))
}

/// An exhausted or unavailable family is a warning beside its reference row.
pub(super) fn warn_unfinished(result: &mut qemicore_common::schema::result::CalcResult) {
    crate::resource_allocation::warn_unfinished(result.resource.as_ref(), &mut result.warnings);
    crate::resource_df_allocation::warn_unfinished(result.resource.as_ref(), &mut result.warnings);
    crate::resource_thc::warn_unfinished(result.resource.as_ref(), &mut result.warnings);
}

/// The enclosed residual as the factorization term of an extended job.
pub(super) fn term(info: &FactorResidual) -> ErrorTerm {
    let mut term = ErrorTerm::symmetric(
        TermKind::Factorization,
        info.operator_norm_upper_ha,
        ConfidenceBasis::Bound,
    );
    term.source = Some(format!("{}: {}", info.method, info.model));
    term
}

/// Requested families over the finished reference rows, in the one order the
/// bindings allow: the DF search, the SF search, the SF row's own comparison,
/// the surviving DF row's, then the THC row. Returns the DF history.
pub(super) fn extend(
    ctx: &Ctx,
    plan: &ResourcePlan,
    rows: &mut Vec<EncodingInfo>,
    vectors: &[Matrix<f64>],
    operators: (&Matrix<f64>, &Matrix<f64>, f64, f64),
    projected: &Projected,
    source: Source<'_>,
) -> Result<Option<DfHistory>> {
    let bits = PrecisionSettings {
        coefficient_bits: plan.coefficient_bits,
        rotation_bits: plan.rotation_bits,
    };
    let mut history = None;
    if let Some(search) = &plan.df_allocation {
        history = Some(df_allocation::apply(
            ctx,
            rows,
            &crate::resource_df_allocation::Request {
                vectors,
                operators,
                bits,
                projected,
                search,
            },
            source.1,
        )?);
    }
    if let Some(search) = plan.sf_allocation {
        allocation::apply(
            ctx,
            &mut rows[0],
            &crate::resource_allocation::Request {
                vectors,
                operators,
                threshold: plan.threshold,
                bits,
                projected,
                search,
            },
            source.1,
        )?;
    }
    let inputs = (operators.0, operators.1, vectors);
    allocation::attach(ctx, &mut rows[0], inputs, source.0, source.1)?;
    if let Some(info) = &history {
        df_allocation::attach(ctx, rows, inputs, source, (info, plan.threshold))?;
    }
    thc::append(ctx, rows, (vectors, operators), plan, projected, source)?;
    Ok(history)
}

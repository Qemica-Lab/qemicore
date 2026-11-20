//! Original AO source to an actual retained-factor active operator, counted once.
use super::{Active, Ctx, Hamiltonian, Result, Sector, Source, Space, invalid, residual};
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};

/// Version of the common-source residual/active comparison composition.
pub const METHOD: &str = "retained-source-active-enclosure/1";

/// Immutable scalar evidence; source/provider identity needs separate job replay.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Evidence {
    source: residual::Evidence,
    active: super::Evidence,
    combined: [f64; 2],
}
impl Evidence {
    /// Actual original AO tensor minus supplied retained factor products.
    pub fn source(&self) -> &residual::Evidence {
        &self.source
    }
    /// Restriction and actual active-operator mismatch, including its scalar.
    pub fn active(&self) -> &super::Evidence {
        &self.active
    }
    /// Outward lower/upper magnitudes about the actual active lowest eigenvalue.
    pub fn correction_ha(&self) -> [f64; 2] {
        self.combined
    }
    /// One combined term: replaces, never supplements, the two component terms.
    /// Earlier AO generation, physical frame validity and encodings are omitted.
    pub fn term(&self) -> ErrorTerm {
        let mut term = ErrorTerm::symmetric(
            TermKind::ActiveSpace,
            self.combined[0],
            ConfidenceBasis::Bound,
        );
        term.plus = self.combined[1];
        term.source = Some(format!(
            "{METHOD}: original supplied {}-AO tensor to {} retained factors in one {}-orbital frame, then actual {}-factor active operator. Correction about the actual active lowest eigenvalue is [-minus,+plus], not about trial/SCF energy. Actual source residual, restriction and active mismatch each enter once. This combined term REPLACES both component terms. No threshold/PSD premise, provider refit or dense AO reconstruction. Earlier AO generation, physical orthonormality, omitted sectors, provider/job/cache authentication and later encodings/circuit/physical accuracy are separate.",
            self.source.ao_functions(),
            self.source.factors(),
            self.source.orbitals(),
            self.active.active_factors()
        ));
        term
    }
}

/// Explicit construction bound to its evidence; storage stays admitted until drop.
/// No mutable output or uncharged move-out can invalidate the paired evidence.
#[derive(Debug)]
pub struct Constructed {
    operator: Hamiltonian,
    evidence: Evidence,
    _storage: Ctx,
}
impl Constructed {
    /// Borrow the actual symmetric active operator and electronic core scalar.
    pub fn operator(&self) -> Active<'_> {
        Active {
            one_body: &self.operator.one_body,
            factors: &self.operator.factors,
            scalar_ha: self.operator.core_energy,
        }
    }
    /// Complete source-to-actual evidence for this immutable operator.
    pub fn evidence(&self) -> &Evidence {
        &self.evidence
    }
}

/// Sequential comparison scratch; caller inputs and source callback work extra.
/// # Errors
/// Native AO/target/factor/sector/mask limits apply before source evaluation.
pub fn workspace_bytes(
    ao: usize,
    orbitals: usize,
    source_factors: usize,
    actual_factors: usize,
    sector: Sector,
    space: Space,
) -> Result<u64> {
    let comparison = super::work_plan(ao, orbitals, source_factors, actual_factors, sector, space)?;
    Ok(comparison
        .bytes
        .max(residual::workspace_bytes(ao, orbitals, source_factors)?))
}

/// Compare an actual active operator against one original supplied AO tensor.
///
/// `retained` supplies unchanged AO h, actual exactly symmetric retained factors,
/// and the full selected frame. The callback supplies original chemists' AO ERIs
/// as exact binary64 reals, not products rounded from those factors. Its contract
/// is [`residual::run_with`]: every ordered quartet is visited exactly once on
/// success, even in zero-weight directions; provider work/storage is additional.
/// The same h/frame binds both native comparisons. No provider fit is performed.
///
/// The original full-sector lowest eigenvalue minus the supplied actual active
/// lowest eigenvalue lies in the returned two-sided correction. Restriction loss
/// and active scalar/mismatch enter once; common nuclear scalars cancel. This is
/// a finite-input Fock-model bound, not a source-generation, SCF or job certificate.
/// # Errors
/// Refuses malformed/nonfinite/asymmetric data, invalid sector/masks/trial,
/// nonfinite bounds, memory or cancellation. Callback errors propagate unchanged.
/// No partial evidence or mutation of either supplied operator is returned.
pub fn run_with(
    ctx: &Ctx,
    retained: Source<'_>,
    sector: Sector,
    space: Space,
    trial: &[f64],
    actual: Active<'_>,
    eri: impl FnMut(usize) -> Result<f64>,
) -> Result<Evidence> {
    stage(ctx, "retained_bound_validate")?;
    let work = ctx.reserve_memory(workspace_bytes(
        retained.one_body.rows(),
        retained.coefficients.cols(),
        retained.factors.len(),
        actual.factors.len(),
        sector,
        space,
    )?)?;
    // Check the complete supplied comparison, even if the later residual weights
    // vanish. This also refuses invalid actual data before calling the provider.
    let active = super::run(&work, retained, sector, space, trial, actual)?;
    stage(&work, "retained_bound_source")?;
    let source = residual::run_with(&work, retained.factors, retained.coefficients, eri)?;
    stage(&work, "retained_bound_compose")?;
    let combined = residual::compose_correction(
        source.operator_norm_upper_ha(),
        active.minus_ha(),
        active.plus_ha(),
    )?;
    stage(&work, "retained_bound_publish")?;
    Ok(Evidence {
        source,
        active,
        combined,
    })
}

fn storage_bytes(space: Space, factors: usize) -> u64 {
    let m = u64::from(space.active.count_ones());
    (factors as u64 + 1) * (8 * m * m + std::mem::size_of::<super::Matrix<f64>>() as u64) + 4096
}

fn scratch_bytes(
    ao: usize,
    orbitals: usize,
    factors: usize,
    sector: Sector,
    space: Space,
) -> Result<u64> {
    let plan = super::work_plan(ao, orbitals, factors, factors, sector, space)?;
    let comparison = workspace_bytes(ao, orbitals, factors, factors, sector, space)?;
    let projection = super::projection_workspace_bytes(ao, orbitals, factors, space)?;
    Ok(projection.max(comparison + 8 * plan.selected_dimension as u64))
}

/// Total admitted construction peak, including retained operator ownership.
/// # Errors
/// Same native domain refusals as [`workspace_bytes`], before any provider call.
pub fn construction_workspace_bytes(
    ao: usize,
    orbitals: usize,
    factors: usize,
    sector: Sector,
    space: Space,
) -> Result<u64> {
    let scratch = scratch_bytes(ao, orbitals, factors, sector, space)?;
    scratch
        .checked_add(storage_bytes(space, factors))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("retained construction workspace overflow"))
}

/// Construct and enclose an active operator without recompressing/refitting.
///
/// Uses [`super::project`] on the supplied retained factors/frame and a fixed
/// first selected determinant trial, then [`run_with`] on that actual output.
/// No rounded AO tensor is reconstructed. All output arrays remain immutably
/// bound to evidence and charged to `ctx` until their owner is dropped.
/// # Errors
/// As [`run_with`], plus projection arithmetic failure; no partial owner escapes.
pub fn project_with(
    ctx: &Ctx,
    retained: Source<'_>,
    sector: Sector,
    space: Space,
    eri: impl FnMut(usize) -> Result<f64>,
) -> Result<Constructed> {
    stage(ctx, "retained_bound_construct")?;
    let (ao, n, rank) = (
        retained.one_body.rows(),
        retained.coefficients.cols(),
        retained.factors.len(),
    );
    ctx.memory()
        .check(construction_workspace_bytes(ao, n, rank, sector, space)?)?;
    let storage = ctx.reserve_memory(storage_bytes(space, rank))?;
    let work = ctx.reserve_memory(scratch_bytes(ao, n, rank, sector, space)?)?;
    let operator = super::project(&work, retained, space)?;
    let plan = super::work_plan(ao, n, rank, rank, sector, space)?;
    let _trial_storage = work.reserve_memory(8 * plan.selected_dimension as u64)?;
    let mut trial = vec![0.; plan.selected_dimension];
    trial[0] = 1.;
    let actual = Active {
        one_body: &operator.one_body,
        factors: &operator.factors,
        scalar_ha: operator.core_energy,
    };
    let evidence = run_with(&work, retained, sector, space, &trial, actual, eri)?;
    stage(&work, "retained_bound_construct_publish")?;
    Ok(Constructed {
        operator,
        evidence,
        _storage: storage,
    })
}

fn stage(ctx: &Ctx, name: &str) -> Result<()> {
    ctx.child(name).progress(None, None, None);
    ctx.check_cancelled()
}

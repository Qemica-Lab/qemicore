//! Optional electronic correction on the bare full selected valence operator.
use qemicore_basis::ecp_library::PairedBasis;
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{active_correction::ActiveCorrectionInfo, job::JobSpec},
};
use qemicore_corr::{active::ActiveSpace, ao2mo::ecp::Hamiltonian, casci::Sector};
use qemicore_tensor::dense::Matrix;

pub(super) const CONVENTION: &str = "native-paired-restricted-nevpt2-resource/2";
const MODEL: &str = "Restricted valence active Hamiltonian with additional doubly occupied valence-core folding, distinct from the removed ECP core. The active-space term is the absolute native fixed-orbital SC-NEVPT2 correction in the actual full selected bare-operator frame, including reference-inactive valence excitations. Diagnostic reference/total energies are electronic, with no effective-ion scalar; classical SCF/KS energies and encoded offsets are unchanged. Outside-MP2 is reported separately and not added to this budget. This is an uncalibrated heuristic, not a KS energy correction, CASSCF or physical error bound. ECP transferability, basis, omitted-core/spin-orbit, selection, state preparation and complete circuit/physical energy errors remain unestimated; no precision-dominance claim. Ordinary f64 arithmetic, not outward-rounded enclosures.";

pub(super) fn model(spec: &JobSpec) -> &'static str {
    if crate::resource_active_bound::requested(spec) {
        if crate::resource_joint::requested(spec) {
            crate::resource_joint::PAIRED_CONVENTION
        } else if super::enclosed::thc::allocation::requested(spec) {
            super::enclosed::thc::allocation::MODEL
        } else if super::enclosed::thc::requested(spec) {
            super::enclosed::thc::MODEL
        } else if super::enclosed::df_allocation::controls(spec).is_some() {
            super::enclosed::df_allocation::MODEL
        } else if super::enclosed::allocation::controls(spec).is_some() {
            super::enclosed::allocation::MODEL
        } else if super::enclosed::uniform::controls(spec).is_some() {
            super::enclosed::uniform::MODEL
        } else if super::enclosed::df::requested(spec) {
            super::enclosed::df::MODEL
        } else {
            super::enclosed::MODEL
        }
    } else if crate::resource_active_correction::requested(spec) {
        MODEL
    } else {
        super::active::MODEL
    }
}

pub(super) fn workspace_bytes(spec: &JobSpec, pair: &PairedBasis) -> Result<u64> {
    let Some(settings) = crate::settings::resolve_active_space(spec)?.filter(|s| s.correlated)
    else {
        return Ok(0);
    };
    let n = pair.basis().n_functions();
    let occupied = pair.occupation().alpha;
    // The paired assembler requires a complete frame. Quote its actual full
    // dimension, not the active dimension or a guessed pruned metric rank.
    // AVAS/entropy counts are data-dependent: maximize over every admitted
    // valence partition; native checks still reject inadmissible actual output.
    let mut maximum = None;
    for core in 0..occupied {
        for m in (occupied - core).max(2)..=n - core {
            let electrons = 2 * (occupied - core);
            if settings.orbitals != 0 && (settings.orbitals != m || settings.electrons != electrons)
            {
                continue;
            }
            let space = ActiveSpace {
                core: (0..core).collect(),
                active: (core..core + m).collect(),
                electrons,
            };
            let sector = Sector {
                alpha: electrons / 2,
                beta: electrons / 2,
            };
            if let Ok(bytes) =
                crate::resource_active_correction::factor_workspace_bytes(n, &space, sector)
            {
                maximum = Some(maximum.unwrap_or(0).max(bytes));
            }
        }
    }
    let native = maximum.ok_or_else(|| {
        super::super::invalid(
            "task.active_space.diagnostic",
            "no admissible native correction partition within orbital/determinant limits",
        )
    })?;
    // Full dense transform/copy/report storage is additional to the native
    // correction peak and the parent resource/selector/source/reference leases.
    let n = n as u64; // paired basis is independently capped at 32 AOs
    Ok(native + 64 * n.pow(4) + 256 * n * n + (1 << 20))
}

pub(super) fn run(
    ctx: &Ctx,
    spec: &JobSpec,
    h: &Hamiltonian,
    rotation: &Matrix<f64>,
    space: &ActiveSpace,
) -> Result<Option<ActiveCorrectionInfo>> {
    if !crate::resource_active_correction::requested(spec) {
        return Ok(None);
    }
    let stage = ctx.stage("ecp/resource/nevpt2");
    ctx.check_cancelled()?;
    let result =
        crate::resource_active_correction::dense(ctx, h.one_body(), h.two_body(), rotation, space)?;
    drop(stage);
    ctx.check_cancelled()?;
    Ok(Some(result))
}

//! Opt-in full-selected-frame native correction, not a classical KS correction.
use super::{Input, invalid};
use qemicore_common::{Result, ctx::Ctx, schema::active_correction::ActiveCorrectionInfo};
use qemicore_corr::{active::ActiveSpace, ao2mo::x2c::Hamiltonian, casci::Sector};
use qemicore_tensor::dense::Matrix;

pub(super) const CONVENTION: &str = "native-sf-x2c-1e-restricted-nevpt2-resource/2";
pub(super) const MODEL: &str = "Restricted SF-X2C-1e active Hamiltonian with doubly occupied electronic-core folding. The active-space budget is the absolute native fixed-orbital SC-NEVPT2 correction in the actual full selected bare-operator frame, including reference-inactive excitations. Diagnostic reference/total energies are electronic without nuclear pair energy; classical SCF/KS energies and encoded offsets are unchanged. Outside-MP2 is reported separately and not added to this budget. This is an uncalibrated heuristic, not a KS energy correction, CASSCF or physical error bound. Basis, correlation, selection, spin-orbit, two-electron picture-change, state preparation and complete circuit/physical errors remain unestimated; no precision-dominance claim. Ordinary f64 arithmetic, not outward-rounded enclosures.";

pub(super) fn workspace_bytes(input: &Input<'_>) -> Result<u64> {
    let Some(s) = input.resource_active.as_ref().filter(|s| s.correlated) else {
        return Ok(0);
    };
    let n = input.basis.n_functions();
    let occupied = input.mol.occupation()?.alpha;
    let mut maximum = None;
    // The source has a complete frame, not an assumed active-size or pruned
    // metric rank. For AVAS/entropy maximize every admitted actual partition.
    for core in 0..occupied {
        for m in (occupied - core).max(2)..=n - core {
            let electrons = 2 * (occupied - core);
            if s.orbitals != 0 && (s.orbitals != m || s.electrons != electrons) {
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
        invalid(
            "task.active_space.diagnostic",
            "no admissible native correction partition within orbital/determinant limits",
        )
    })?;
    // Additional to live source/reference/selector storage and the nested
    // native solver: full transform/copy/report allowance. Source n <= 32.
    let n = n as u64;
    Ok(native + 64 * n.pow(4) + 256 * n * n + (1 << 20))
}

pub(super) fn run(
    ctx: &Ctx,
    input: &Input<'_>,
    h: &Hamiltonian,
    rotation: &Matrix<f64>,
    space: &ActiveSpace,
) -> Result<Option<ActiveCorrectionInfo>> {
    if !input.resource_active.as_ref().is_some_and(|s| s.correlated) {
        return Ok(None);
    }
    let stage = ctx.stage("x2c/resource/nevpt2");
    ctx.check_cancelled()?;
    let report =
        crate::resource_active_correction::dense(ctx, h.one_body(), h.two_body(), rotation, space)?;
    drop(stage);
    ctx.check_cancelled()?;
    Ok(Some(report))
}

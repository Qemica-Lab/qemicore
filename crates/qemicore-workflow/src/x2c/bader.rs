//! Optional scalar-density populations; the Hamiltonian/KS model is unchanged.
use super::Input;
use qemicore_common::{
    Result,
    ctx::Ctx,
    hash::content_hash,
    schema::{
        bader::{BaderResult, BaderSpec},
        bader_convergence::BaderConvergenceSpec,
        job::{JobSpec, TaskSpec},
        result::CalcResult,
        x2c::X2cBader,
    },
};
use qemicore_ints::relativistic::x2c::MolecularHamiltonian;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

pub(crate) const INTERPRETATION: &str = "fixed-decoupling-density-partition";
// Bounds the complete job document, including all basin and refinement records.
// Decode storage includes worst-case JSON strings/vectors, not just native output.
pub(crate) const CACHE_PAYLOAD_BYTES: u64 = 8 << 20;
// Match the existing bounded job-cache envelope: raw JSON plus 64x decoded
// typed storage and one MiB fixed overhead. A hostile document may include
// unrelated result fields before the X2C freshness guard rejects them.
pub(crate) const CACHE_STORAGE_BYTES: u64 = 65 * CACHE_PAYLOAD_BYTES + (1 << 20);
const SCRATCH_BYTES: u64 = 1 << 20;

pub(super) fn canonical_task(task: &mut TaskSpec) -> Result<()> {
    match task.charges.as_deref() {
        Some(name) if name.trim().eq_ignore_ascii_case("bader") => {
            task.charges = Some("bader".into());
            task.bader = Some(crate::bader::canonical(task.bader.unwrap_or_default())?);
            Ok(())
        }
        None if task.bader.is_none() && task.bader_convergence.is_none() => Ok(()),
        _ => Err(super::invalid(
            "task.charges",
            "X2C accepts only optional bader populations; grid/refinement controls require that request",
        )),
    }
}

pub(super) struct Request {
    initial: BaderSpec,
    controls: Option<BaderConvergenceSpec>,
    pub bytes: u64,
}

pub(super) fn load(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    functions: usize,
) -> Result<Option<Request>> {
    if !crate::bader::requested(spec) {
        return Ok(None);
    }
    let initial = crate::bader::canonical(spec.task.bader.unwrap_or_default())?;
    let controls = spec.task.bader_convergence;
    let native = crate::bader::x2c::workspace_bytes(ctx, mol, functions, initial, controls)?;
    Ok(Some(Request {
        initial,
        controls,
        // Include bounded hot-cache decoding and structural validation even on
        // fresh jobs, so one advertised envelope applies to both routes.
        bytes: native.max(CACHE_STORAGE_BYTES) + SCRATCH_BYTES,
    }))
}

pub(super) fn record(
    ctx: &Ctx,
    input: &Input<'_>,
    h: &MolecularHamiltonian<'_>,
    alpha: &Matrix<f64>,
    beta: Option<&Matrix<f64>>,
    result: &mut CalcResult,
) -> Result<Option<Ctx>> {
    let Some(request) = &input.bader else {
        return Ok(None);
    };
    let (metadata, owner) = {
        let stage = ctx.stage("x2c_bader");
        stage.check_cancelled()?;
        let _scratch = Reservation::new(&stage, SCRATCH_BYTES)?;
        let total = beta.map(|b| alpha.axpy(1., b)).transpose()?;
        let total = total.as_ref().unwrap_or(alpha);
        let h_hash = &result
            .x2c
            .as_ref()
            .expect("Hamiltonian recorded")
            .hamiltonian_hash;
        let density_hash = content_hash(
            &(h_hash, total.rows(), total.cols(), total.as_slice()),
            "x2c-bader-total-density/1",
        )?
        .to_string();
        let got = crate::bader::x2c::charges(
            &stage,
            &input.mol,
            h,
            total,
            request.initial,
            request.controls,
        )?;
        let (data, owner) = got.into_parts();
        (
            X2cBader {
                convention: qemicore_props::x2c::density::METHOD.into(),
                interpretation: INTERPRETATION.into(),
                density_hash,
                populations: BaderResult::Computed {
                    data: Box::new(data),
                },
            },
            owner,
        )
    };
    // A progress sink can cancel on stage leave. Never publish a partial record.
    ctx.check_cancelled()?;
    result.x2c.as_mut().expect("Hamiltonian recorded").bader = Some(metadata);
    Ok(Some(owner))
}

pub(super) fn valid_result(ctx: &Ctx, result: &CalcResult, spec: &JobSpec) -> bool {
    let got = result.x2c.as_ref().and_then(|x| x.bader.as_ref());
    if !crate::bader::requested(spec) {
        return got.is_none();
    }
    let Some(got) = got else {
        return false;
    };
    let BaderResult::Computed { data } = &got.populations else {
        return false;
    };
    got.convention == qemicore_props::x2c::density::METHOD
        && got.interpretation == INTERPRETATION
        && got.density_hash.len() == 64
        && got.density_hash.bytes().all(|b| b.is_ascii_hexdigit())
        && data.spin.is_none()
        && data.integrated_spin.is_none()
        && data.expected_spin.is_none()
        && crate::bader::current_record(ctx, data, spec, crate::bader::x2c::DENSITY)
            .unwrap_or(false)
}

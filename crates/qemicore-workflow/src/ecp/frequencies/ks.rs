//! Actual second-order valence functional/grid owner and pre-SCF admission.
use super::super::ks as controls;
use qemicore_basis::ecp_library::PairedBasis;
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        ecp::{EcpKs, frequency::EcpFrequencyPlan},
        job::JobSpec,
        result::KohnShamInfraredBlock,
    },
};
use qemicore_dft::ecp::response;
use qemicore_ints::relativistic::semilocal::Site;

pub(super) struct Reference<'a> {
    pub native: response::Reference<'a>,
    pub metadata: KohnShamInfraredBlock,
    pub diagnostics: EcpKs,
}

pub(super) fn plan(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    masses_u: Vec<f64>,
) -> Result<EcpFrequencyPlan> {
    let mixed = response::hessian::HessianSettings::default();
    let plan = response::hessian::work_plan(
        ctx,
        pair.molecule(),
        pair.basis(),
        &super::sites(pair),
        controls::gradient_settings(spec),
        controls::spin(spec),
        controls::grid(spec)?,
        mixed,
    )?;
    let retained = plan.reference.xc_storage_bytes
        + qemicore_scf::model::ks::response::REFERENCE_BYTES
        + plan.reference.native.native.ks.result_bytes;
    let modes = retained
        + plan.hessian.output_bytes
        + qemicore_opt::vibrations::workspace_bytes(pair.molecule().len())?;
    let mut result = EcpFrequencyPlan {
        masses_u,
        mixed_tolerance: mixed.mixed_tolerance,
        coordinates: plan.hessian.coordinates,
        mixed_pairs: plan.hessian.pairs,
        native_required_bytes: plan.memory_bytes.max(modes),
        hessian_output_bytes: plan.hessian.output_bytes,
        thermochemistry: None,
    };
    if super::infrared::requested(spec) {
        result.native_required_bytes += super::infrared::additional_bytes(
            ctx,
            pair,
            plan.reference.native.directional_bytes,
            plan.reference.native.response_output_bytes,
        )?;
    }
    Ok(result)
}

impl<'a> Reference<'a> {
    pub(super) fn new(
        ctx: &'a Ctx,
        spec: &JobSpec,
        pair: &'a PairedBasis,
        sites: &'a [Site<'a>],
    ) -> Result<Self> {
        let (label, functional) = controls::functional(spec)?;
        let native = response::Reference::new_second_order(
            ctx,
            pair.molecule(),
            pair.basis(),
            sites,
            controls::gradient_settings(spec),
            controls::spin(spec),
            functional,
            controls::grid(spec)?,
        )?;
        let xc = native.integrator().integrator();
        // Reuse the construction callback allowance, before any Hessian is live.
        let quota =
            ctx.reserve_memory(native.work_plan().settings.ks.contribution_workspace_bytes)?;
        let got = xc.evaluate(
            &quota,
            &native.state().alpha().density,
            &native.state().beta().density,
        )?;
        let metadata = KohnShamInfraredBlock {
            functional: label,
            exact_exchange: native.state().contribution().exact_exchange,
            grid: controls::canonical_grid(spec)?,
            grid_points: Some(xc.points()),
            residual_convention: "true-relative-gmres-orbital-equation".into(),
        };
        let diagnostics = EcpKs {
            grid_points: xc.points(),
            integrated_electrons: got.electrons,
            xc_energy: got.energy,
        };
        ctx.check_cancelled()?;
        Ok(Self {
            native,
            metadata,
            diagnostics,
        })
    }
}

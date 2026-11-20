//! Preserve each native spin family and its independently owned Hessian output.
use super::super::{Input, ks};
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{job::JobSpec, result::CalcResult},
};
use qemicore_dft::x2c::response as dft;
use qemicore_scf::x2c::response::{self as hf, restricted_open as rohf, unrestricted as uhf};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

pub(super) enum Reference<'a> {
    Rhf(Box<hf::Reference<'a>>),
    Uhf(Box<uhf::Reference<'a>>),
    Rohf(Box<rohf::Reference<'a>>),
    Ks {
        native: Box<dft::Reference<'a>>,
        electrons: f64,
        xc_energy: f64,
    },
}

impl<'a> Reference<'a> {
    pub(super) fn new(ctx: &'a Ctx, spec: &JobSpec, input: &'a Input<'_>) -> Result<Self> {
        let (mol, basis, settings, nuclei) =
            (&input.mol, &input.basis, input.settings, &input.nuclei);
        if ks::requested(spec) {
            let _grid =
                Reservation::new(ctx, input.ks.as_ref().expect("KS input").work.grid_bytes)?;
            let grid = super::admission::grid(ctx, input)?;
            let native = dft::Reference::new_second_order(
                ctx,
                mol,
                basis,
                settings,
                ks::spin(spec),
                ks::functional(spec)?,
                grid,
                nuclei,
            )?;
            let xc = native.integrator().integrator();
            let callback = qemicore_dft::xc::XcIntegrator::estimate_response_workspace(
                basis.n_functions(),
                xc.points(),
                false,
            )?;
            let quota = ctx.reserve_memory(callback)?;
            let got = xc.evaluate(
                &quota,
                &native.state().alpha().density,
                &native.state().beta().density,
            )?;
            ctx.check_cancelled()?;
            Ok(Self::Ks {
                native: Box::new(native),
                electrons: got.electrons,
                xc_energy: got.energy,
            })
        } else if super::super::restricted_open(spec) {
            let convention = if spec.engine.rohf_convention.as_deref() == Some("davidson") {
                qemicore_scf::rohf::Convention::Davidson
            } else {
                qemicore_scf::rohf::Convention::Roothaan
            };
            Ok(Self::Rohf(Box::new(rohf::Reference::new(
                ctx, mol, basis, settings, convention, nuclei,
            )?)))
        } else if super::super::unrestricted(spec) {
            Ok(Self::Uhf(Box::new(uhf::Reference::new(
                ctx, mol, basis, settings, nuclei,
            )?)))
        } else {
            Ok(Self::Rhf(Box::new(hf::Reference::new(
                ctx, mol, basis, settings, nuclei,
            )?)))
        }
    }

    pub(super) fn record(&self, input: &Input<'_>, result: &mut CalcResult) -> Result<()> {
        match self {
            Self::Rhf(r) => super::super::record_rhf(input, r.state(), result),
            Self::Uhf(r) => super::super::record_uhf(input, r.state(), result),
            Self::Rohf(r) => super::super::record_rohf(input, r.state(), result),
            Self::Ks {
                native,
                electrons,
                xc_energy,
            } => ks::record(
                input,
                native.state(),
                native.integrator().integrator().points(),
                *electrons,
                *xc_energy,
                result,
            ),
        }
    }

    pub(super) fn hessian<'out>(&self, ctx: &'out Ctx) -> Result<Hessian<'out>> {
        match self {
            Self::Rhf(r) => r.hessian(ctx).map(Hessian::Rhf),
            Self::Uhf(r) => r.hessian(ctx).map(Hessian::Uhf),
            Self::Rohf(r) => r.hessian(ctx).map(Hessian::Rohf),
            Self::Ks { native, .. } => native.hessian(ctx).map(Hessian::Ks),
        }
    }
}

pub(super) enum Hessian<'a> {
    Rhf(hf::hessian::Hessian<'a>),
    Uhf(uhf::hessian::Hessian<'a>),
    Rohf(rohf::hessian::Hessian<'a>),
    Ks(dft::hessian::Hessian<'a>),
}
pub(super) struct View<'a> {
    pub matrix: &'a Matrix<f64>,
    pub gradient: &'a [[f64; 3]],
    pub iterations: &'a [usize],
    pub residuals: &'a [f64],
    pub asymmetry: f64,
    pub translational_residual: f64,
    pub energy_consistency: f64,
    pub metric_residual: f64,
}
impl Hessian<'_> {
    pub(super) fn view(&self) -> View<'_> {
        macro_rules! view {
            ($h:expr) => {
                View {
                    matrix: &$h.matrix,
                    gradient: &$h.gradient,
                    iterations: &$h.iterations,
                    residuals: &$h.residuals,
                    asymmetry: $h.asymmetry,
                    translational_residual: $h.translational_residual,
                    energy_consistency: $h.energy_consistency,
                    metric_residual: $h.metric_residual,
                }
            };
        }
        match self {
            Self::Rhf(h) => view!(h),
            Self::Uhf(h) => view!(h),
            Self::Rohf(h) => view!(h),
            Self::Ks(h) => view!(h),
        }
    }
}

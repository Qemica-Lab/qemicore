//! Borrow both native result families without losing their output reservations.
use qemicore_ints::relativistic::semilocal::analytic;
use qemicore_scf::model::{ks::response::hessian as ks, response::hessian as hf};
use qemicore_tensor::dense::Matrix;

pub(super) enum Hessian<'a> {
    Hf(hf::Hessian<'a>),
    Ks(ks::Hessian<'a>),
}

pub(super) struct Plan {
    pub coordinates: usize,
    pub pairs: usize,
    pub output_bytes: u64,
}

pub(super) struct View<'a> {
    pub matrix: &'a Matrix<f64>,
    pub gradient: &'a [[f64; 3]],
    pub asymmetry: f64,
    pub translational_residual: f64,
    pub iterations: &'a [usize],
    pub residuals: &'a [f64],
    pub directional_refinement: &'a [Vec<analytic::Refinement>],
    pub refinement: &'a [hf::PairRefinement],
    pub energy_consistency_change: f64,
    pub gradient_consistency_change: f64,
    pub settings: hf::Settings,
    pub work_plan: Plan,
}

impl Hessian<'_> {
    pub(super) fn view(&self) -> View<'_> {
        macro_rules! view {
            ($h:expr) => {
                View {
                    matrix: &$h.matrix,
                    gradient: &$h.gradient,
                    asymmetry: $h.asymmetry,
                    translational_residual: $h.translational_residual,
                    iterations: &$h.iterations,
                    residuals: &$h.residuals,
                    directional_refinement: &$h.directional_refinement,
                    refinement: &$h.refinement,
                    energy_consistency_change: $h.energy_consistency_change,
                    gradient_consistency_change: $h.gradient_consistency_change,
                    settings: $h.settings,
                    work_plan: Plan {
                        coordinates: $h.work_plan.coordinates,
                        pairs: $h.work_plan.pairs,
                        output_bytes: $h.work_plan.output_bytes,
                    },
                }
            };
        }
        match self {
            Self::Hf(h) => view!(h),
            Self::Ks(h) => view!(h),
        }
    }
}

use crate::xc::geometry;
use qemicore_common::{Result, ctx::Ctx, units::Length};
use qemicore_scf::{
    fock::{Contribution as Potential, Density, Evaluated, FockContribution, FockResponse},
    model::ks::response::{NuclearContribution, NuclearTerms},
};
use qemicore_tensor::dense::Matrix;

#[derive(Debug)]
pub(super) struct Contribution<'a> {
    pub xc: Prepared<'a>,
}
impl FockContribution for Contribution<'_> {
    fn name(&self) -> &'static str {
        self.xc.first_order().integrator().name()
    }
    fn exact_exchange(&self) -> f64 {
        self.xc.first_order().integrator().exact_exchange()
    }
    fn evaluate(&self, ctx: &Ctx, p: &Density<'_>) -> Result<Evaluated> {
        FockContribution::evaluate(self.xc.first_order().integrator(), ctx, p)
    }
    fn density_kernel(&self) -> Option<&dyn FockResponse> {
        Some(self)
    }
}
impl FockResponse for Contribution<'_> {
    fn response_workspace_bytes(&self) -> Result<u64> {
        self.xc
            .first_order()
            .integrator()
            .response_workspace_bytes(false)
    }
    fn response(&self, ctx: &Ctx, p: [&Matrix<f64>; 2], d: [&Matrix<f64>; 2]) -> Result<Potential> {
        FockResponse::response(self.xc.first_order().integrator(), ctx, p, d)
    }
}
impl NuclearContribution for Contribution<'_> {
    fn nuclear_terms(
        &self,
        ctx: &Ctx,
        p: [&Matrix<f64>; 2],
        direction: &[[f64; 3]],
    ) -> Result<NuclearTerms> {
        let displacement: Vec<_> = direction.iter().map(|d| d.map(Length::bohr)).collect();
        // Keep both physical spin responses, including for RKS. The model layer
        // checks equality instead of concealing a spin-asymmetric custom term.
        let r = self.xc.first_order().response(ctx, p, &displacement)?;
        Ok(NuclearTerms {
            energy_derivative: r.energy_derivative,
            fock: [r.potential.alpha().clone(), r.potential.beta().clone()],
        })
    }
}

#[derive(Debug)]
pub(super) enum Prepared<'a> {
    First(geometry::Integrator<'a>),
    Second(geometry::second::Integrator<'a>),
}
impl<'a> Prepared<'a> {
    pub(super) fn first_order(&self) -> &geometry::Integrator<'a> {
        match self {
            Self::First(xc) => xc,
            Self::Second(xc) => xc.first_order(),
        }
    }
    fn second_order(&self) -> Result<&geometry::second::Integrator<'a>> {
        match self {
            Self::Second(xc) => Ok(xc),
            Self::First(_) => Err(qemicore_common::QError::Unsupported {
                what: "valence KS Hessian on first-order-only XC tables".into(),
                hint: Some("construct Reference::new_second_order explicitly".into()),
            }),
        }
    }
}
impl qemicore_scf::model::ks::response::hessian::MixedContribution for Contribution<'_> {
    fn mixed_workspace_bytes(&self) -> Result<u64> {
        self.xc.second_order()?.workspace_bytes()
    }
    fn mixed_energy(
        &self,
        ctx: &Ctx,
        p: [&Matrix<f64>; 2],
        directions: [&[[f64; 3]]; 2],
    ) -> Result<qemicore_tensor::dual::HyperDual> {
        let u: Vec<_> = directions[0].iter().map(|d| d.map(Length::bohr)).collect();
        let v: Vec<_> = directions[1].iter().map(|d| d.map(Length::bohr)).collect();
        self.xc.second_order()?.energy(ctx, p, &u, &v)
    }
}

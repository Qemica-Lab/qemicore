use super::{
    RESPONSE_BYTES, Reference, Reservation, Response, Result, analytic, autodiff, consistent,
    coupled, invalid,
};

impl<'a> Reference<'a> {
    /// Differentiate restricted stationarity for one affine nuclear direction.
    /// Reuses this reference, never another SCF or a numerical derivative.
    /// The full product-rule derivative of PFP/2 includes both metric transport
    /// and orbital relaxation. Fixed rank/occupations/topology/mesh are required.
    /// This is neither a Hessian nor a stability/physical-accuracy certificate.
    ///
    /// # Errors
    /// Refuses malformed seeds, changed model/value reports, inconsistent AO
    /// values/energy, failed restricted response, nonfinite output, memory or
    /// cancellation. No partial result escapes and all failed owners refund.
    pub fn directional(&self, direction: &[[f64; 3]]) -> Result<Response<'a>> {
        self.ctx.check_cancelled()?;
        if direction.len() != self.mol.len()
            || direction
                .iter()
                .flatten()
                .any(|x| !x.is_finite() || x.abs() > 1.)
        {
            return Err(invalid(
                "one finite [-1,1] Cartesian seed triple is required per atom",
            ));
        }
        self.ctx.memory().check(self.plan.directional_bytes)?;
        let memory = Reservation::new(self.ctx, RESPONSE_BYTES)?;
        let stage = self.ctx.stage("model-rhf-response/explicit");
        let differential = analytic::extended::directional_terms_on_finest_mesh(
            self.ctx,
            self.mol,
            self.basis,
            self.sites,
            direction,
            self.settings.envelope,
            self.settings.radial,
        )?;
        if !crate::model::gradient::contraction::same_model(&self.state.model, &differential) {
            return Err(invalid(
                "restricted directional model and radial reports differ from reference",
            ));
        }
        let p = &self.state.scf.density;
        let explicit = autodiff::response::model::assemble_rhf(
            self.ctx,
            self.mol,
            self.basis,
            p,
            direction,
            &differential.hamiltonian,
        )?;
        consistent(&self.overlap, &explicit.overlap)?;
        consistent(&self.core, &explicit.core)?;
        consistent(&self.fock, &explicit.fock[0])?;
        drop(stage);
        self.ctx.check_cancelled()?;
        let stage = self.ctx.stage("model-rhf-response/relaxed");
        let relaxed = coupled::solve(
            self.ctx,
            coupled::Reference {
                overlap: &self.overlap,
                fock: &self.fock,
                coefficients: &self.state.scf.coefficients,
                occupied: self.state.scf.n_occupied,
                repulsion: &self.eri,
            },
            coupled::Perturbation {
                overlap: &explicit.overlap_derivative,
                fock_explicit: &explicit.fock_derivative[0],
            },
        )?;
        let weighted_density = crate::soscf::scaled(
            &coupled::unrestricted::molecular::hessian::weighted_derivative(
                p,
                &self.fock,
                &relaxed.density,
                &relaxed.fock,
            )?,
            0.5,
        );
        let trace = crate::driver::trace_product;
        let reconstructed =
            explicit.nuclear.value + 0.5 * (trace(p, &explicit.core) + trace(p, &explicit.fock[0]));
        let energy_consistency_change = (reconstructed - self.state.scf.energy_total).abs();
        let energy_derivative = explicit.nuclear.derivative
            + 0.5 * (trace(p, &explicit.core_derivative) + trace(p, &explicit.fock_derivative[0]))
            - trace(&self.weighted, &explicit.overlap_derivative);
        if !weighted_density.all_finite()
            || !energy_derivative.is_finite()
            || !energy_consistency_change.is_finite()
            || energy_consistency_change > 1e-8
        {
            return Err(invalid(
                "nonfinite or energy-inconsistent restricted model response",
            ));
        }
        drop(stage);
        self.ctx.check_cancelled()?;
        Ok(Response {
            explicit,
            relaxed,
            weighted_density,
            energy_derivative,
            energy_consistency_change,
            refinement: differential.refinement,
            _memory: memory,
        })
    }
}

use super::{
    RESPONSE_BYTES, Reference, Reservation, Response, Result, analytic, autodiff, consistent,
    coupled, invalid,
};

impl<'a> Reference<'a> {
    /// Relax both spin densities for an affine nuclear direction, with no new SCF.
    ///
    /// Assembles the same finest-mesh model, streams explicit unscreened AO
    /// tangents and solves the existing coupled moving-metric equations. W'
    /// differentiates the full physical P F P multiplier, not eigenvalue labels.
    /// The energy tangent assumes a smooth stationary root, fixed rank, basis
    /// topology/core counts/occupations and radial mesh. No Hessian, KS XC/kernel,
    /// root tracking or physical-accuracy certificate is implied.
    ///
    /// # Errors
    /// Refuses malformed/nonfinite/out-of-range seeds, model/value-report mismatch,
    /// inconsistent explicit values, nonpositive response search curvature,
    /// nonconvergence, nonfinite output, insufficient live memory or cancellation.
    /// All explicit/relaxed/report owners remain charged until their result drops.
    #[allow(clippy::too_many_lines)]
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
        let stage = self.ctx.stage("model-uhf-response/explicit");
        let differential = analytic::extended::directional_terms_on_finest_mesh(
            self.ctx,
            self.mol,
            self.basis,
            self.sites,
            direction,
            self.settings.envelope,
            self.settings.radial,
        )?;
        if !super::super::gradient::contraction::same_model(self.state.model(), &differential) {
            return Err(invalid(
                "directional model values and radial reports must match the reference exactly",
            ));
        }
        let p = [&self.state.alpha().density, &self.state.beta().density];
        let explicit = autodiff::response::model::assemble_uhf(
            self.ctx,
            self.mol,
            self.basis,
            p,
            direction,
            &differential.hamiltonian,
        )?;
        consistent(&self.overlap, &explicit.overlap)?;
        consistent(&self.core, &explicit.core)?;
        for spin in 0..2 {
            consistent(&self.fock[spin], &explicit.fock[spin])?;
        }
        drop(stage);
        self.ctx.check_cancelled()?;
        let relaxed = coupled::solve(
            self.ctx,
            coupled::Reference {
                overlap: &self.overlap,
                fock: self.fock.each_ref(),
                coefficients: [
                    &self.state.alpha().coefficients,
                    &self.state.beta().coefficients,
                ],
                occupied: [self.state.alpha().n_occupied, self.state.beta().n_occupied],
                repulsion: &self.eri,
            },
            coupled::Perturbation {
                overlap: &explicit.overlap_derivative,
                fock_explicit: explicit.fock_derivative.each_ref(),
            },
        )?;
        let dw = |spin: usize| {
            coupled::molecular::hessian::weighted_derivative(
                p[spin],
                &self.fock[spin],
                &relaxed.spin[spin].density,
                &relaxed.spin[spin].fock,
            )
        };
        let weighted_density = dw(0)?.axpy(1., &dw(1)?)?;
        let trace = crate::driver::trace_product;
        let reconstructed = explicit.nuclear.value
            + 0.5
                * (trace(p[0], &explicit.core)
                    + trace(p[0], &explicit.fock[0])
                    + trace(p[1], &explicit.core)
                    + trace(p[1], &explicit.fock[1]));
        let energy_consistency_change = (reconstructed - self.state.energy_total()).abs();
        let energy_derivative = explicit.nuclear.derivative
            + 0.5
                * (trace(p[0], &explicit.core_derivative)
                    + trace(p[0], &explicit.fock_derivative[0])
                    + trace(p[1], &explicit.core_derivative)
                    + trace(p[1], &explicit.fock_derivative[1]))
            - trace(&self.weighted, &explicit.overlap_derivative);
        if !weighted_density.all_finite()
            || !energy_derivative.is_finite()
            || !energy_consistency_change.is_finite()
            || energy_consistency_change > 1e-8
        {
            return Err(invalid(
                "nonfinite or energy-inconsistent relaxed model response",
            ));
        }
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

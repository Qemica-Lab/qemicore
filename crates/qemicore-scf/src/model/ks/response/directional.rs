use super::{
    NuclearContribution, RESPONSE_BYTES, Reference, Reservation, Response, Result, Spin, analytic,
    autodiff, consistent, cpks, invalid,
};
use crate::{
    driver::trace_product,
    finite_basis::contributed::adapter,
    fock::{Density, FockContribution},
};

impl<'a, C: NuclearContribution> Reference<'a, C> {
    /// Relax one nuclear direction with the actual retained contribution and no
    /// further SCF. Fixed radial mesh, basis topology, rank and occupations only.
    /// # Errors
    /// Refuses invalid seeds, changed model/value/kernel identity, inconsistent
    /// explicit contributions, failed CPKS, nonfinite outputs, memory/cancellation.
    #[allow(clippy::too_many_lines)]
    pub fn directional(&self, direction: &[[f64; 3]]) -> Result<Response<'a>> {
        let ctx = self.ctx;
        ctx.check_cancelled()?;
        if direction.len() != self.mol.len()
            || direction
                .iter()
                .flatten()
                .any(|v| !v.is_finite() || v.abs() > 1.)
        {
            return Err(invalid(
                "one finite [-1,1] Cartesian triple per atom required",
            ));
        }
        let metadata = adapter::metadata(&self.contribution)?;
        if metadata != self.state.contribution()
            || self.contribution.response_workspace_bytes()? != self.plan.kernel_bytes
        {
            return Err(invalid(
                "retained contribution metadata or kernel quote changed",
            ));
        }
        ctx.memory().check(self.plan.directional_bytes)?;
        let memory = Reservation::new(ctx, RESPONSE_BYTES)?;
        let stage = ctx.stage("model-ks-response/explicit");
        let differential = analytic::extended::directional_terms_on_finest_mesh(
            ctx,
            self.mol,
            self.basis,
            self.sites,
            direction,
            self.settings.ks.model.envelope,
            analytic::DirectionalSettings {
                value: self.settings.ks.model.radial(),
                derivative_tolerance: self.settings.derivative_tolerance,
            },
        )?;
        if !crate::model::gradient::contraction::same_model(self.state.model(), &differential) {
            return Err(invalid(
                "directional model and raw value reports differ from reference",
            ));
        }
        let p = [&self.state.alpha().density, &self.state.beta().density];
        let explicit = autodiff::response::model::assemble_hybrid(
            ctx,
            self.mol,
            self.basis,
            p,
            direction,
            &differential.hamiltonian,
            metadata.exact_exchange,
        )?;
        consistent(&self.overlap, &explicit.overlap)?;
        consistent(&self.core, &explicit.core)?;
        let term = adapter::Checked::new(
            &self.contribution,
            ctx.child("model-ks-response/value")
                .reserve_memory(self.plan.native.ks.contribution_bytes)?,
            metadata,
            self.basis.n_functions(),
            self.state.spin() == Spin::Restricted,
        );
        let value = term.evaluate(
            ctx,
            &Density::Unrestricted {
                alpha: p[0],
                beta: p[1],
            },
        )?;
        for s in 0..2 {
            let fock = match &value.fock {
                Some(v) => explicit.fock[s].axpy(1., [v.alpha(), v.beta()][s])?,
                None => explicit.fock[s].clone(),
            };
            consistent(&self.fock[s], &fock)?;
        }
        let nuclear_ctx = ctx
            .child("model-ks-response/nuclear")
            .reserve_memory(self.plan.native.nuclear_bytes)?;
        let mut contribution = self
            .contribution
            .nuclear_terms(&nuclear_ctx, p, direction)?;
        // The derivative is symmetric by construction, but a quadrature does
        // not sum it in a symmetric order, and elements that vanish by the
        // molecule's symmetry come out as rounding noise of either sign: all
        // of them, when the displacement breaks a symmetry that no pair of
        // basis functions couples through. That noise is resolved against the
        // Fock matrix being differentiated (per Bohr of a direction bounded by
        // one), not against the derivative itself. A derivative that is
        // already symmetric to its own scale is left bit for bit as it is.
        for (s, f) in contribution.fock.iter_mut().enumerate() {
            crate::cphf::directional::symmetrize_unresolved(
                ctx,
                f,
                self.basis.n_functions(),
                self.fock[s].max_abs(),
            )?;
        }
        if !contribution.energy_derivative.is_finite() {
            return Err(invalid("nonfinite explicit contribution derivative"));
        }
        if self.state.spin() == Spin::Restricted
            && contribution.fock[0]
                .axpy(-1., &contribution.fock[1])?
                .max_abs()
                > 2e-12
        {
            return Err(invalid("restricted explicit spin derivatives differ"));
        }
        let mut fock_explicit = [
            explicit.fock_derivative[0].axpy(1., &contribution.fock[0])?,
            explicit.fock_derivative[1].axpy(1., &contribution.fock[1])?,
        ];
        // The solver measures this sum against the sum's own largest element,
        // and the two terms partly cancel. A contribution left above as it
        // came, symmetric to its own scale, can be asymmetric to the sum's:
        // the sum is resolved against the same Fock matrix. A sum the solver
        // would have accepted is not touched.
        for (s, f) in fock_explicit.iter_mut().enumerate() {
            crate::cphf::directional::symmetrize_unresolved(
                ctx,
                f,
                self.basis.n_functions(),
                self.fock[s].max_abs(),
            )?;
        }
        drop(stage);
        ctx.check_cancelled()?;
        let reference = cpks::directional::Reference {
            overlap: &self.overlap,
            fock: self.fock.each_ref(),
            coefficients: [
                &self.state.alpha().coefficients,
                &self.state.beta().coefficients,
            ],
            occupied: [self.state.alpha().n_occupied, self.state.beta().n_occupied],
            repulsion: &self.eri,
        };
        let relaxed = if self.state.spin() == Spin::Restricted {
            cpks::directional::solve_rks(
                ctx,
                crate::cphf::directional::Reference {
                    overlap: reference.overlap,
                    fock: reference.fock[0],
                    coefficients: reference.coefficients[0],
                    occupied: reference.occupied[0],
                    repulsion: reference.repulsion,
                },
                crate::cphf::directional::Perturbation {
                    overlap: &explicit.overlap_derivative,
                    fock_explicit: &fock_explicit[0],
                },
                &self.contribution,
            )?
        } else {
            cpks::directional::solve_uks(
                ctx,
                reference,
                cpks::directional::Perturbation {
                    overlap: &explicit.overlap_derivative,
                    fock_explicit: fock_explicit.each_ref(),
                },
                &self.contribution,
            )?
        };
        let dw = |s: usize| {
            crate::cphf::directional::unrestricted::molecular::hessian::weighted_derivative(
                p[s],
                &self.fock[s],
                &relaxed.spin[s].density,
                &relaxed.spin[s].fock,
            )
        };
        let weighted_density = dw(0)?.axpy(1., &dw(1)?)?;
        let mut reconstructed = explicit.nuclear.value + value.energy;
        let mut energy_derivative = explicit.nuclear.derivative + contribution.energy_derivative
            - trace_product(&self.weighted, &explicit.overlap_derivative);
        for (s, p) in p.into_iter().enumerate() {
            reconstructed +=
                0.5 * (trace_product(p, &explicit.core) + trace_product(p, &explicit.fock[s]));
            energy_derivative += 0.5
                * (trace_product(p, &explicit.core_derivative)
                    + trace_product(p, &explicit.fock_derivative[s]));
        }
        let energy_consistency_change = (reconstructed - self.state.energy_total()).abs();
        if !weighted_density.all_finite()
            || !energy_derivative.is_finite()
            || !energy_consistency_change.is_finite()
            || energy_consistency_change > 1e-8
        {
            return Err(invalid(
                "nonfinite or energy-inconsistent relaxed KS response",
            ));
        }
        ctx.check_cancelled()?;
        Ok(Response {
            explicit,
            contribution,
            fock_explicit,
            relaxed,
            weighted_density,
            energy_derivative,
            energy_consistency_change,
            refinement: differential.refinement,
            _memory: memory,
        })
    }
}

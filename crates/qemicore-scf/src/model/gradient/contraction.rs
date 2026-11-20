use super::{BasisSet, Ctx, Molecule, Reservation, Result, Rohf, Uhf, analytic};
use qemicore_common::QError;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_tensor::dense::Matrix;

pub(in crate::model) trait Reference {
    fn terms(&self) -> &analytic::Terms;
    fn energy(&self) -> f64;
    fn spins(&self) -> [&Matrix<f64>; 2];
    fn orbitals(&self) -> [(&Matrix<f64>, usize); 2];
    fn weighted(&self, ctx: &Ctx, mol: &Molecule, basis: &BasisSet) -> Result<Matrix<f64>>;

    fn contribution(&self) -> Option<Contribution<'_>> {
        None
    }

    fn validate_reference(&self, ctx: &Ctx, mol: &Molecule, basis: &BasisSet) -> Result<()> {
        ctx.check_cancelled()?;
        let n = basis.n_functions();
        let frames = self.orbitals();
        if frames.iter().any(|(c, _)| c.cols() != n) {
            return Err(QError::Unsupported {
                what: "model spin-HF derivative on an overlap-projected reference".into(),
                hint: Some("use a linearly independent basis; projected-subspace response is not implemented".into()),
            });
        }
        let _scratch = Reservation::new(ctx, super::super::WORKSPACE_BYTES)?;
        let overlap = MdEngine.one_electron(
            ctx,
            mol,
            basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )?;
        let occupation = self.terms().hamiltonian.occupation;
        for (((c, occupied), density), expected) in frames
            .into_iter()
            .zip(self.spins())
            .zip([occupation.alpha, occupation.beta])
        {
            if occupied != expected
                || occupied > n
                || c.rows() != n
                || density.rows() != n
                || density.cols() != n
                || !c.all_finite()
                || !density.all_finite()
            {
                return Err(invalid_reference(
                    "invalid spin frame, density or valence occupation",
                ));
            }
            let metric = c.transpose().matmul(&overlap)?.matmul(c)?;
            for i in 0..n {
                ctx.check_cancelled()?;
                for j in 0..n {
                    let defect = (metric.get(i, j) - f64::from(i == j)).abs();
                    if !defect.is_finite() || defect > 1e-8 {
                        return Err(invalid_reference("orbital frame is not metric-orthonormal"));
                    }
                }
            }
            // Independently require the reported occupied frame to represent
            // the density. Energy reconstruction cancels W:S and cannot certify W.
            let reconstructed = crate::driver::density_from_coefficients(c, occupied, n, 1.);
            if !reconstructed.all_finite()
                || reconstructed.axpy(-1., density)?.max_abs() > 1e-7 * density.max_abs().max(1.)
            {
                return Err(invalid_reference(
                    "occupied orbital labels do not represent the converged density",
                ));
            }
        }
        ctx.check_cancelled()?;
        Ok(())
    }
}

pub(in crate::model) struct Contribution<'a> {
    pub energy: f64,
    pub gradient: &'a [[f64; 3]],
    pub exact_exchange: f64,
}

impl Reference for Uhf<'_> {
    fn terms(&self) -> &analytic::Terms {
        self.model()
    }
    fn energy(&self) -> f64 {
        self.energy_total()
    }
    fn spins(&self) -> [&Matrix<f64>; 2] {
        [&self.alpha().density, &self.beta().density]
    }
    fn orbitals(&self) -> [(&Matrix<f64>, usize); 2] {
        [
            (&self.alpha().coefficients, self.alpha().n_occupied),
            (&self.beta().coefficients, self.beta().n_occupied),
        ]
    }
    fn weighted(&self, _ctx: &Ctx, _mol: &Molecule, _basis: &BasisSet) -> Result<Matrix<f64>> {
        Ok(crate::grad::analytic::energy_weighted_density_unrestricted(
            &self.state,
        ))
    }
}

impl Reference for Rohf<'_> {
    fn terms(&self) -> &analytic::Terms {
        self.model()
    }
    fn energy(&self) -> f64 {
        self.energy_total()
    }
    fn spins(&self) -> [&Matrix<f64>; 2] {
        [self.density_alpha(), self.density_beta()]
    }
    fn orbitals(&self) -> [(&Matrix<f64>, usize); 2] {
        [
            (self.coefficients(), self.state.occupation.alpha),
            (self.coefficients(), self.state.occupation.beta),
        ]
    }
    fn weighted(&self, ctx: &Ctx, mol: &Molecule, basis: &BasisSet) -> Result<Matrix<f64>> {
        let _scratch = Reservation::new(ctx, super::super::WORKSPACE_BYTES)?;
        let prep = crate::driver::prepare_model(
            ctx,
            mol,
            basis,
            super::super::scf_settings(self.settings()),
            &self.model().hamiltonian,
        )?;
        let (ja, ka, jb, kb) =
            prep.eri
                .build_jk_pair(ctx, self.density_alpha(), self.density_beta())?;
        let common = prep.h_core.axpy(1., &ja)?.axpy(1., &jb)?;
        let fock = [common.axpy(-1., &ka)?, common.axpy(-1., &kb)?];
        crate::cphf::directional::restricted_open::molecular::shared_multiplier(
            ctx,
            &fock,
            self.coefficients(),
            self.occupation(),
        )
    }
}

fn invalid_reference(message: &str) -> QError {
    QError::InvalidInput {
        field: "scf.model.gradient.reference".into(),
        message: message.into(),
    }
}

pub(super) fn mismatch() -> QError {
    QError::InvalidInput {
        field: "scf.model.gradient.component".into(),
        message:
            "every derivative component must match the reference Hamiltonian and value reports"
                .into(),
    }
}

pub(in crate::model) fn same_model(
    expected: &analytic::Terms,
    differential: &analytic::DirectionalTerms,
) -> bool {
    let a = &expected.hamiltonian;
    let b = &differential.hamiltonian.hamiltonian;
    a.attraction.rows() == b.attraction.rows()
        && a.attraction.cols() == b.attraction.cols()
        && a.attraction
            .as_slice()
            .iter()
            .zip(b.attraction.as_slice())
            .all(|(x, y)| x.to_bits() == y.to_bits())
        && a.nuclear_repulsion.to_bits() == b.nuclear_repulsion.to_bits()
        && a.effective_charges == b.effective_charges
        && a.removed_core_electrons == b.removed_core_electrons
        && a.occupation.alpha == b.occupation.alpha
        && a.occupation.beta == b.occupation.beta
        && expected.refinement.len() == differential.refinement.len()
        && expected
            .refinement
            .iter()
            .zip(&differential.refinement)
            .all(|(a, b)| {
                a.atom == b.atom
                    && a.radial_order == b.radial_order
                    && a.comparison_order == b.comparison_order
                    && a.value == b.value
                    && a.derivative.is_none()
                    && b.derivative.is_some()
            })
}

pub(super) fn contract<R: Reference>(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    reference: &R,
    direction: &[[f64; 3]],
    differential: &analytic::DirectionalTerms,
    w: &Matrix<f64>,
) -> Result<(f64, f64)> {
    if !same_model(reference.terms(), differential) {
        return Err(mismatch());
    }
    let value = if let Some(contribution) = reference.contribution() {
        let [alpha, beta] = reference.spins();
        let mut value = qemicore_ints::autodiff::hybrid_model_lagrangian(
            ctx,
            mol,
            basis,
            &qemicore_ints::autodiff::stationary::Weights {
                alpha,
                beta,
                weighted: w,
            },
            direction,
            &differential.hamiltonian,
            contribution.exact_exchange,
        )?;
        value.value += contribution.energy;
        value.derivative += contribution
            .gradient
            .iter()
            .zip(direction)
            .flat_map(|(g, d)| g.iter().zip(d).map(|(g, d)| g * d))
            .sum::<f64>();
        value
    } else {
        qemicore_ints::autodiff::uhf_model_lagrangian(
            ctx,
            mol,
            basis,
            reference.spins(),
            w,
            direction,
            &differential.hamiltonian,
        )?
    };
    // Adding finite supplied channels can still overflow.
    if !value.derivative.is_finite() {
        return Err(QError::Numeric {
            operation: "model contributed derivative".into(),
            message: "nonfinite total nuclear derivative".into(),
        });
    }
    let overlap = MdEngine.one_electron(
        ctx,
        mol,
        basis,
        OneElectronOperator::Overlap,
        Derivative::Value,
    )?;
    let reconstructed = value.value + crate::driver::trace_product(w, &overlap);
    let change = (reconstructed - reference.energy()).abs();
    if !change.is_finite() || change > 1e-8 {
        return Err(QError::Numeric {
            operation: "model spin-HF derivative energy consistency".into(),
            message: format!("unscreened contraction differs from SCF by {change:e} Ha"),
        });
    }
    ctx.check_cancelled()?;
    Ok((value.derivative, change))
}

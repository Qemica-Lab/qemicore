//! Unscreened molecular KS references for native explicit nuclear derivatives.
//!
//! The SCF layer owns the integrals and determinant, never a grid or functional.
//! The caller must retain the same variational contribution for subsequent
//! response. A display name is not a functional identity. Ordinary SCF settings,
//! screening and job dispatch are unchanged by this bounded reference API.

use crate::{
    cphf::directional::molecular::{REFERENCE_BYTES, REFERENCE_SCRATCH_BYTES, settings},
    driver::{self, Prepared, density_from_coefficients, diagonalize, trace_product},
    fock::{Density, FockContribution},
    uhf::{SpinChannel, UhfResult},
};
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx, schema::error_term::Budget};
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator, Repulsion, Screening, autodiff,
};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, linalg, workspace::Reservation};

/// Collinear reference convention; restricted open-shell KS is not provided.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spin {
    /// Shared spatial orbitals with equal spin occupations.
    Restricted,
    /// Independently relaxed alpha and beta orbitals.
    Unrestricted,
}

/// One zero-field, all-electron, full-overlap-rank KS reference.
/// It is not convertible to an ordinary HF property reference.
#[derive(Debug)]
pub struct Reference<'ctx> {
    state: UhfResult,
    overlap: Matrix<f64>,
    core: Matrix<f64>,
    fock: [Matrix<f64>; 2],
    eri: Repulsion,
    spin: Spin,
    exact_exchange: f64,
    _memory: Reservation<'ctx>,
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "cpks.molecular".into(),
        message: message.into(),
    }
}

/// Total additional construction admission, excluding supplied callback tables.
///
/// Twelve MiB remains charged to the reference. Sixteen MiB covers live SCF
/// arrays; a separate transient region admits native kernels or the caller's
/// maximum value-callback workspace, whichever is larger. The callback must
/// reserve its own scratch. A response-only estimate is not a general bound on
/// value evaluation. Returned callback matrices fit the bounded SCF region.
/// # Errors
/// Refuses size overflow.
pub fn workspace_bytes(value_callback_bytes: u64) -> Result<u64> {
    (REFERENCE_BYTES + REFERENCE_SCRATCH_BYTES)
        .checked_add(value_callback_bytes.max(REFERENCE_SCRATCH_BYTES))
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| invalid("reference workspace overflow"))
}

impl<'ctx> Reference<'ctx> {
    /// Converge once with unscreened native integrals and the supplied term.
    ///
    /// Core guess, 1e-11 convergence, at most 200 iterations and 1e-10 overlap
    /// cutoff, refusing projected spaces. No stability or root certificate.
    /// The term must have a variational energy/potential pair in this AO basis.
    /// It is borrowed only during construction; subsequent users must retain
    /// that exact contribution, not reconstruct it from its name.
    /// # Errors
    /// Inherits the native AD proof limits (32 atoms/AOs, s/p/d, twelve primitives
    /// per shell), occupation/SCF failures, callback failures, memory and cancellation.
    /// Refuses nonfinite, nonstationary or inconsistent final references.
    pub fn new(
        ctx: &'ctx Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        spin: Spin,
        term: &dyn FockContribution,
        value_callback_bytes: u64,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        autodiff::validate(mol, basis)?;
        let occ = mol.occupation()?;
        if spin == Spin::Restricted {
            mol.n_occupied_closed_shell()?;
        }
        if occ.alpha > basis.n_functions() || occ.beta > basis.n_functions() {
            return Err(invalid("not enough orbitals for the occupation"));
        }
        let exact_exchange = term.exact_exchange();
        if !exact_exchange.is_finite() || !(0.0..=1.0).contains(&exact_exchange) {
            return Err(invalid("exact exchange must be finite and in [0,1]"));
        }
        ctx.memory().check(workspace_bytes(value_callback_bytes)?)?;
        let memory = Reservation::new(ctx, REFERENCE_BYTES)?;
        let _scratch = Reservation::new(ctx, REFERENCE_SCRATCH_BYTES)?;
        let prep = prepare(ctx, mol, basis)?;
        let (_, c) = diagonalize(ctx, &prep.h_core, &prep.x)?;
        let mut state = match spin {
            Spin::Restricted => restricted(crate::rhf::iterate_operators(
                ctx,
                prep.operators(),
                density_from_coefficients(&c, occ.alpha, prep.nbf, 2.0),
                occ.alpha,
                settings(),
                Some(term),
            )?)?,
            Spin::Unrestricted => crate::uhf::iterate(
                ctx,
                &prep,
                [occ.alpha, occ.beta].map(|o| density_from_coefficients(&c, o, prep.nbf, 1.0)),
                occ,
                settings(),
                Some(term),
                crate::uhf::DiisMode::Coupled,
            )?,
        };
        let fock = physical_fock(ctx, &prep, &state, spin, term, exact_exchange)?;
        validate_state(ctx, &prep, &state, &fock)?;
        state.budget.omitted.push("Native unscreened KS response reference: functional, grid, basis, root continuity and physical accuracy are not certified".into());
        ctx.check_cancelled()?;
        Ok(Self {
            state,
            overlap: prep.overlap,
            core: prep.h_core,
            fock,
            eri: prep.eri,
            spin,
            exact_exchange,
            _memory: memory,
        })
    }

    /// Converged one-spin channels, alpha then beta. RKS channels are equal.
    #[must_use]
    pub fn channels(&self) -> [&SpinChannel; 2] {
        [&self.state.alpha, &self.state.beta]
    }
    /// Total reference energy in Hartree.
    #[must_use]
    pub fn energy_total(&self) -> f64 {
        self.state.energy_total
    }
    /// Nuclear repulsion of the same all-electron reference, Hartree.
    #[must_use]
    pub fn energy_nuclear(&self) -> f64 {
        self.state.energy_nuclear
    }
    /// Final SCF DIIS error norm, distinct from subsequent GMRES residuals.
    #[must_use]
    pub fn residual(&self) -> f64 {
        self.state.residual
    }
    /// Determinant spin diagnostic and requested S(S+1), respectively.
    /// Restricted singlets return two zeros by construction; this is not a
    /// correlated physical-spin observable.
    #[must_use]
    pub fn spin_squared(&self) -> [f64; 2] {
        [self.state.s_squared, self.state.s_squared_exact]
    }
    /// Completed SCF iterations; subsequent response does not reconverge.
    #[must_use]
    pub fn iterations(&self) -> u32 {
        self.state.iterations
    }
    /// Incomplete reference budget, not a derivative or physical-error bound.
    #[must_use]
    pub fn budget(&self) -> &Budget {
        &self.state.budget
    }
    /// Requested spin convention.
    #[must_use]
    pub fn spin(&self) -> Spin {
        self.spin
    }
    /// Fixed exact-exchange fraction.
    #[must_use]
    pub fn exact_exchange(&self) -> f64 {
        self.exact_exchange
    }
    /// Native all-electron core in this same AO basis.
    #[must_use]
    pub fn core(&self) -> &Matrix<f64> {
        &self.core
    }
    /// Borrowed physical matrices/orbitals for the moving-metric KS solver.
    /// The caller must supply the response of the same contribution used above.
    #[must_use]
    pub fn response_reference(&self) -> super::directional::Reference<'_> {
        super::directional::Reference {
            overlap: &self.overlap,
            fock: self.fock.each_ref(),
            coefficients: [
                &self.state.alpha.coefficients,
                &self.state.beta.coefficients,
            ],
            occupied: [self.state.alpha.n_occupied, self.state.beta.n_occupied],
            repulsion: &self.eri,
        }
    }
}

fn prepare(ctx: &Ctx, mol: &Molecule, basis: &BasisSet) -> Result<Prepared> {
    let one = |op| MdEngine.one_electron(ctx, mol, basis, op, Derivative::Value);
    let overlap = one(OneElectronOperator::Overlap)?;
    let h_core = one(OneElectronOperator::Kinetic)?
        .axpy(1., &one(OneElectronOperator::NuclearAttraction)?)?;
    let x = linalg::sqrt_inv_sym(ctx, &overlap, settings().linear_dependency_threshold)?;
    if x.cols() != basis.n_functions() {
        return Err(invalid("full overlap rank required"));
    }
    let eri = Repulsion::Dense(MdEngine.eri_dense(
        ctx,
        basis,
        Screening { threshold: 0. },
        Derivative::Value,
    )?);
    Ok(Prepared {
        overlap,
        h_core,
        x,
        eri,
        fitting: None,
        fit_root: None,
        e_nuclear: mol.nuclear_repulsion()?,
        nbf: basis.n_functions(),
    })
}

fn restricted(r: crate::rhf::RhfResult) -> Result<UhfResult> {
    let alpha = SpinChannel {
        density: r.density.axpy(-0.5, &r.density)?,
        coefficients: r.coefficients,
        orbital_energies: r.orbital_energies,
        n_occupied: r.n_occupied,
    };
    Ok(UhfResult {
        energy_total: r.energy_total,
        energy_electronic: r.energy_electronic,
        energy_nuclear: r.energy_nuclear,
        beta: alpha.clone(),
        alpha,
        iterations: r.iterations,
        residual: r.residual,
        s_squared: 0.,
        s_squared_exact: 0.,
        budget: r.budget,
        stability: None,
        fitting: None,
    })
}

fn physical_fock(
    ctx: &Ctx,
    prep: &Prepared,
    state: &UhfResult,
    spin: Spin,
    term: &dyn FockContribution,
    exchange: f64,
) -> Result<[Matrix<f64>; 2]> {
    if term.exact_exchange().to_bits() != exchange.to_bits() {
        return Err(invalid("contribution changed its exact-exchange fraction"));
    }
    let densities = [&state.alpha.density, &state.beta.density];
    let (ja, ka) = prep.eri.build_jk(ctx, densities[0])?;
    let (jb, kb) = prep.eri.build_jk(ctx, densities[1])?;
    let common = prep.h_core.axpy(1., &ja.axpy(1., &jb)?)?;
    let mut fock = [common.axpy(-exchange, &ka)?, common.axpy(-exchange, &kb)?];
    let mut energy = prep.e_nuclear;
    for s in 0..2 {
        energy += 0.5
            * (trace_product(densities[s], &prep.h_core) + trace_product(densities[s], &fock[s]));
    }
    // Reconstruct BOTH physical spin potentials, including for RKS. Asking
    // the closed-shell shortcut again could conceal a spin-asymmetric custom
    // contribution behind its single returned alpha matrix.
    let input = Density::Unrestricted {
        alpha: densities[0],
        beta: densities[1],
    };
    let xc = term.evaluate(ctx, &input)?;
    energy += xc.energy;
    if let Some(extra) = xc.fock {
        for (s, v) in [extra.alpha(), extra.beta()].into_iter().enumerate() {
            crate::cphf::directional::symmetric(ctx, v, prep.nbf)?;
            fock[s] = fock[s].axpy(1., v)?;
        }
    }
    if !energy.is_finite()
        || (energy - state.energy_total).abs() > 2e-9 * state.energy_total.abs().max(1.)
    {
        return Err(invalid(
            "reconstructed energy differs from the converged reference",
        ));
    }
    if spin == Spin::Restricted && fock[0].axpy(-1., &fock[1])?.max_abs() > 2e-12 {
        return Err(invalid(
            "restricted reference requires equal physical spin Focks",
        ));
    }
    Ok(fock)
}

fn validate_state(
    ctx: &Ctx,
    prep: &Prepared,
    state: &UhfResult,
    fock: &[Matrix<f64>; 2],
) -> Result<()> {
    for (s, ch) in [&state.alpha, &state.beta].into_iter().enumerate() {
        if ch
            .density
            .as_slice()
            .iter()
            .chain(ch.coefficients.as_slice())
            .any(|v| !v.is_finite())
        {
            return Err(invalid("nonfinite reference density or orbital frame"));
        }
        let rebuilt = density_from_coefficients(&ch.coefficients, ch.n_occupied, prep.nbf, 1.);
        let metric = ch
            .coefficients
            .transpose()
            .matmul(&prep.overlap)?
            .matmul(&ch.coefficients)?;
        if rebuilt.axpy(-1., &ch.density)?.max_abs() > 2e-8
            || metric.axpy(-1., &Matrix::identity(prep.nbf))?.max_abs() > 1e-8
            || driver::commutator_error(&fock[s], &ch.density, &prep.overlap)?.max_abs() > 2e-8
        {
            return Err(invalid(
                "reference density, orbital frame or stationarity is inconsistent",
            ));
        }
        crate::cphf::directional::symmetric(ctx, &fock[s], prep.nbf)?;
    }
    Ok(())
}

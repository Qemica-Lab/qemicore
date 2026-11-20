//! The `FockContribution` trait.
//!
//! Three shapes must fit, and the obvious "density in, Fock contribution out"
//! trait fits only the first:
//!
//! | Contributor | Shape |
//! |---|---|
//! | HF exchange, DFT XC | density in, Fock contribution out |
//! | Solvation (C-PCM/SMD) | **self-consistent** — contributes to Fock *and* runs its own inner iteration |
//! | Dispersion (D3/D4) | **energy and gradient only — never a Fock contribution** |
//!
//! Hence two separate methods. Forcing dispersion to return a zero matrix would
//! be a lie that the geometry optimizer eventually trips over, and giving
//! solvation no place to converge its own state would push that loop into the
//! SCF driver, which then has to know about solvation.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_tensor::basis::SampleScalar;
use qemicore_tensor::dense::Matrix;

/// The density handed to a contribution.
///
/// **Spin-general from the start.** The UHF spin-blocked case is the general
/// one and RHF is a special case of it — retrofitting spin polarization into an
/// RHF-shaped API is a driver rewrite, and UHF/ROHF are deliverables alongside RHF.
#[derive(Debug, Clone)]
pub enum Density<'a, S: SampleScalar = f64> {
    /// Closed shell: one spin-summed density `P = 2 Σ_occ C C†`
    /// (the adjoint reduces to transpose for real coefficients).
    Restricted(&'a Matrix<S>),
    /// Open shell: separate alpha and beta densities.
    Unrestricted {
        /// Alpha-spin density.
        alpha: &'a Matrix<S>,
        /// Beta-spin density.
        beta: &'a Matrix<S>,
    },
}

impl Density<'_> {
    /// The spin-summed total density.
    ///
    /// # Errors
    /// Returns an error if the alpha and beta blocks disagree in shape.
    pub fn total(&self) -> Result<Matrix<f64>> {
        match self {
            Self::Restricted(p) => Ok((*p).clone()),
            Self::Unrestricted { alpha, beta } => alpha.axpy(1.0, beta),
        }
    }
}

/// A term's contribution to the Fock matrix.
///
/// Spin-resolved, because the input [`Density`] is. An exchange-correlation
/// potential differs between spins whenever the density does, and a trait that
/// returned one matrix would force every open-shell functional to either lie or
/// be handled outside the interface.
#[derive(Debug, Clone)]
pub enum Contribution<S: SampleScalar = f64> {
    /// The same matrix for both spins.
    Restricted(Matrix<S>),
    /// Different matrices per spin.
    Unrestricted {
        /// Alpha-spin contribution.
        alpha: Matrix<S>,
        /// Beta-spin contribution.
        beta: Matrix<S>,
    },
}

impl<S: SampleScalar> Contribution<S> {
    /// The alpha-spin matrix.
    #[must_use]
    pub fn alpha(&self) -> &Matrix<S> {
        match self {
            Self::Restricted(m) | Self::Unrestricted { alpha: m, .. } => m,
        }
    }

    /// The beta-spin matrix.
    #[must_use]
    pub fn beta(&self) -> &Matrix<S> {
        match self {
            Self::Restricted(m) | Self::Unrestricted { beta: m, .. } => m,
        }
    }
}

/// What a contribution produces for one density.
#[derive(Debug, Clone)]
pub struct Evaluated<S: SampleScalar = f64> {
    /// Energy contribution.
    pub energy: f64,
    /// Fock contribution, or `None` for an energy-only term.
    pub fock: Option<Contribution<S>>,
}

/// A cheaper route through the first iterations of an SCF, offered by a term
/// whose evaluation dominates the cost of an iteration
/// ([`FockContribution::warmup`]).
///
/// The driver runs up to three stages: without the term at all, so with full
/// exact exchange — Hartree–Fock — while the residual is above `prelude`;
/// then with `approximate`, a cheaper evaluation of the same term, while it
/// is above that stage's threshold; then with the term itself, to the
/// ordinary convergence criterion. Each change of stage discards the DIIS
/// history, which describes a different Fock operator, so the answer is the
/// term's own self-consistent solution: only the starting density of the
/// last stage, and so the path to it, differs from a run without warm-up.
pub struct Warmup<'a, S: SampleScalar = f64> {
    /// Residual below which the Hartree–Fock prelude ends; `None` skips it.
    pub prelude: Option<f64>,
    /// A cheaper evaluation of the same term, and the residual below which
    /// it hands over to the term itself.
    pub approximate: Option<(Box<dyn FockContribution<S> + 'a>, f64)>,
    /// Iterations the cheaper evaluation may take part in, in all, before
    /// the driver gives the warm-up up and iterates the term itself from the
    /// density it has reached; `None` never gives up.
    ///
    /// For a term whose cheaper evaluation may model it poorly: each refresh
    /// of the defect correction then gains little, and without a bound the
    /// warm-up could spend the iterations the plain iteration would have
    /// converged in.
    pub budget: Option<u32>,
}

/// A term that contributes to the Fock matrix, the energy, or both.
pub trait FockContribution<S: SampleScalar = f64>: Send + Sync {
    /// Name recorded in provenance, e.g. `hf-exchange`, `d4`, `cpcm`.
    fn name(&self) -> &'static str;

    /// Fraction of exact (Hartree–Fock) exchange this term expects the driver to
    /// keep. `1.0` leaves the exchange alone.
    ///
    /// It lives here rather than in the settings because it is a property of the
    /// functional, not of the calculation: a hybrid that reports the wrong
    /// fraction is a different functional, and no caller should have to know the
    /// number.
    fn exact_exchange(&self) -> f64 {
        1.0
    }

    /// Energy and Fock contribution for this density.
    ///
    /// One method rather than separate `fock` and `energy` calls: an
    /// exchange-correlation term produces both from a single sweep over its
    /// grid, and asking for them separately would double the cost of every SCF
    /// iteration.
    ///
    /// # Errors
    /// Returns an error if the contribution cannot be evaluated.
    fn evaluate(&self, ctx: &Ctx, density: &Density<'_, S>) -> Result<Evaluated<S>>;

    /// Advance any self-consistent internal state before the next Fock build.
    ///
    /// Solvation models converge their own surface charges here. The default is
    /// a no-op, so a term with no inner state ignores this entirely.
    ///
    /// # Errors
    /// Returns an error if the inner iteration fails.
    fn update(&mut self, _ctx: &Ctx, _density: &Density<'_, S>) -> Result<()> {
        Ok(())
    }

    /// A cheaper route through the first SCF iterations, if this term has one.
    ///
    /// `None` by default: a term the driver cannot iterate around unchanged —
    /// a solvation model's surface charges, a composite of several terms —
    /// keeps the plain iteration. See [`Warmup`].
    fn warmup(&self) -> Option<Warmup<'_, S>> {
        None
    }

    /// This term's density kernel, if it implements one.
    ///
    /// `None` by default, and a term without a kernel must not report one: a
    /// driver that analyses a Kohn–Sham solution's stability needs the real
    /// second derivative and refuses rather than use a zero in its place.
    fn density_kernel(&self) -> Option<&dyn FockResponse<S>> {
        None
    }
}

/// An explicitly implemented, fixed-geometry density derivative of a Fock term.
///
/// This extension is separate from ordinary SCF evaluation: a contribution
/// without a response kernel must not silently become a zero kernel. Internal
/// self-consistent variables, if any, must be fully differentiated by the
/// implementor. Exact exchange remains the SCF driver's separate contribution.
pub trait FockResponse<S: SampleScalar = f64>: FockContribution<S> {
    /// Additional peak storage of one response call, including returned matrices.
    /// Persistent tables and caller-owned inputs are excluded. The implementation
    /// must perform its own scoped reservation; this estimate supports combined
    /// admission by a response solver. Output lifetime storage is caller-owned.
    ///
    /// # Errors
    /// Refuses unavailable estimates or size overflow.
    fn response_workspace_bytes(&self) -> Result<u64>;

    /// Analytic change in both spin potentials for one density direction.
    ///
    /// Arrays are alpha, beta; every input matrix is one spin's density,
    /// including for a restricted reference. No factor of two is implicit.
    /// Output matrices must be finite, Hermitian and match the input basis shape
    /// (Hermitian reduces to symmetric for real scalars).
    ///
    /// # Errors
    /// Propagates invalid inputs, unsupported kernels/directions, numerical
    /// failures, memory exhaustion and cancellation.
    fn response(
        &self,
        ctx: &Ctx,
        reference: [&Matrix<S>; 2],
        direction: [&Matrix<S>; 2],
    ) -> Result<Contribution<S>>;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A dispersion-shaped term: energy only, no Fock contribution. It exists to
    /// prove the trait can express that shape without a fake zero matrix.
    struct FakeDispersion;

    impl FockContribution for FakeDispersion {
        fn name(&self) -> &'static str {
            "fake-dispersion"
        }
        fn evaluate(&self, _ctx: &Ctx, _density: &Density<'_>) -> Result<Evaluated> {
            Ok(Evaluated {
                energy: -0.001,
                fock: None,
            })
        }
    }

    #[test]
    fn an_energy_only_term_is_expressible() {
        let p = Matrix::<f64>::zeros(2, 2);
        let d = Density::Restricted(&p);
        let evaluated = FakeDispersion.evaluate(&Ctx::new(), &d).expect("evaluate");
        assert!(evaluated.fock.is_none());
        assert!((evaluated.energy + 0.001).abs() < 1e-15);
    }

    /// A restricted contribution must answer for both spins with the same
    /// matrix, so a driver can read it spin-resolved without special-casing.
    #[test]
    fn a_restricted_contribution_answers_for_both_spins() {
        let mut m = Matrix::zeros(2, 2);
        m.set(0, 1, 0.25);
        let contribution = Contribution::Restricted(m);
        assert!((contribution.alpha().get(0, 1) - 0.25).abs() < 1e-15);
        assert!((contribution.beta().get(0, 1) - 0.25).abs() < 1e-15);
    }

    #[test]
    fn unrestricted_density_sums_to_the_total() {
        let mut a = Matrix::zeros(2, 2);
        a.set(0, 0, 0.6);
        let mut b = Matrix::zeros(2, 2);
        b.set(0, 0, 0.4);
        let total = Density::Unrestricted {
            alpha: &a,
            beta: &b,
        }
        .total()
        .expect("total");
        assert!((total.get(0, 0) - 1.0).abs() < 1e-15);
    }
}

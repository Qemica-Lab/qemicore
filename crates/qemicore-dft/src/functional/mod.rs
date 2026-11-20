//! Exchange-correlation functionals.
//!
//! # The interface, and why it is shaped like this
//!
//! A functional takes the density at a point and returns an energy density plus
//! its derivatives. Two decisions are baked into that:
//!
//! **Spin-polarized always.** The inputs carry `ρ_α` and `ρ_β` separately even
//! for a closed shell, where they are equal. The alternative — a restricted form
//! plus an unrestricted one — means every functional is written twice and the
//! two drift. Since UHF and ROHF are already here, the general case is the one
//! that has to be right.
//!
//! **Derivatives returned, not inferred.** The potential is `∂e/∂ρ_σ`, and it is
//! what enters the Fock matrix. Deriving it numerically inside the SCF would be
//! both slow and inaccurate, so each functional supplies it — and each is
//! checked against finite differences of its own energy, because an analytic
//! derivative that is subtly wrong still converges the SCF, to the wrong answer.
//!
//! The gradient variables `σ` are present in the interface from the start even
//! though the local functionals ignore them: retrofitting them later would touch
//! every implementation and every caller.
//!
//! # The kinetic-energy density
//!
//! A meta-GGA reads one more ingredient, `τ_σ = ½ Σ_i |∇ψ_iσ|²`, which is not
//! a function of the density at a point. It was retrofitted, and done so that
//! the sentence above stays true: [`Density`] and [`Value`] are unchanged, `τ`
//! and `∂e/∂τ` travel in a second channel ([`kinetic`]), and a functional
//! declares that it needs the channel ([`Functional::needs_kinetic`]) and
//! answers through [`Functional::evaluate_kinetic`]. A caller that cannot
//! supply `τ` must ask first and refuse; one that does not ask gets NaN from
//! [`Functional::evaluate`], not a number.

pub mod b3lyp;
pub mod b97m_v;
pub mod composite;
pub mod double_hybrid;
pub mod dual;
pub mod kernel;
pub mod kinetic;
pub mod lda;
pub mod mixture;
pub mod p86;
pub mod pbe;
pub mod r2scan;
pub mod scan;
pub mod wb97m_v;
pub mod wb97x_v;

pub use composite::{NonlocalCorrelation, RangeSeparation};
pub use kinetic::{GridFloor, Kinetic, LebedevGrid, MetaValue};

#[cfg(test)]
mod dual_tests;

#[cfg(test)]
mod kernel_tests;

/// Density and its gradient invariants at one point.
#[derive(Debug, Clone, Copy, Default)]
pub struct Density<T = f64> {
    /// Alpha spin density.
    pub rho_alpha: T,
    /// Beta spin density.
    pub rho_beta: T,
    /// `∇ρ_α · ∇ρ_α`.
    pub sigma_aa: T,
    /// `∇ρ_α · ∇ρ_β`.
    pub sigma_ab: T,
    /// `∇ρ_β · ∇ρ_β`.
    pub sigma_bb: T,
}

impl Density {
    /// A closed-shell point: the spin densities are each half the total.
    #[must_use]
    pub fn restricted(rho: f64, sigma: f64) -> Self {
        let half = 0.5 * rho;
        let quarter = 0.25 * sigma;
        Self {
            rho_alpha: half,
            rho_beta: half,
            sigma_aa: quarter,
            sigma_ab: quarter,
            sigma_bb: quarter,
        }
    }
}

impl<T: dual::DensityScalar> Density<T> {
    /// Total density.
    #[must_use]
    pub fn total(&self) -> T {
        self.rho_alpha + self.rho_beta
    }

    /// Spin polarization `ζ = (ρ_α − ρ_β) / ρ`, zero when there is no density.
    #[must_use]
    pub fn zeta(&self) -> T {
        let total = self.total();
        if total.value() > 0.0 {
            let zeta = (self.rho_alpha - self.rho_beta) / total;
            if zeta.value() < -1.0 {
                -T::ONE
            } else if zeta.value() > 1.0 {
                T::ONE
            } else {
                zeta
            }
        } else {
            T::ZERO
        }
    }
}

/// Energy density and its derivatives at one point.
#[derive(Debug, Clone, Copy, Default)]
pub struct Value<T = f64> {
    /// Energy per unit volume, so the energy is `∫ e`.
    ///
    /// Not energy *per electron*: that convention makes the potential an extra
    /// product rule away and is a reliable source of factor errors.
    pub e: T,
    /// `∂e/∂ρ_α`.
    pub v_rho_alpha: T,
    /// `∂e/∂ρ_β`.
    pub v_rho_beta: T,
    /// `∂e/∂σ_αα`.
    pub v_sigma_aa: T,
    /// `∂e/∂σ_αβ`.
    pub v_sigma_ab: T,
    /// `∂e/∂σ_ββ`.
    pub v_sigma_bb: T,
}

impl<T: dual::DensityScalar> Value<T> {
    /// Add another term's contribution.
    #[must_use]
    pub fn plus(self, other: Self) -> Self {
        Self {
            e: self.e + other.e,
            v_rho_alpha: self.v_rho_alpha + other.v_rho_alpha,
            v_rho_beta: self.v_rho_beta + other.v_rho_beta,
            v_sigma_aa: self.v_sigma_aa + other.v_sigma_aa,
            v_sigma_ab: self.v_sigma_ab + other.v_sigma_ab,
            v_sigma_bb: self.v_sigma_bb + other.v_sigma_bb,
        }
    }
}

/// Densities below this are treated as empty space.
///
/// The functionals have fractional powers of `ρ` in them, and their potentials
/// diverge as `ρ → 0`. Every grid has a great many points out in the tail where
/// the density is far below anything that affects the energy, so they are cut
/// rather than evaluated — otherwise a `ρ^{-2/3}` in the potential turns grid
/// noise into a large number multiplied by a tiny weight.
pub const DENSITY_CUTOFF: f64 = 1e-12;

/// An exchange-correlation functional.
pub trait Functional: Send + Sync {
    /// Name recorded in provenance, e.g. `SVWN`.
    fn name(&self) -> &'static str;

    /// Whether the density gradient is needed. Local functionals answer `false`
    /// and the caller then skips evaluating `∇φ`, which is most of the cost.
    fn needs_gradient(&self) -> bool {
        false
    }

    /// Fraction of exact (Hartree–Fock) exchange, for hybrids. Zero otherwise.
    fn exact_exchange(&self) -> f64 {
        0.0
    }

    /// The exact-exchange split of a range-separated hybrid, when the
    /// functional is one.
    ///
    /// `None` — the default, and the answer of every pure functional and
    /// global hybrid — means [`Functional::exact_exchange`] is the whole
    /// statement about exact exchange. A functional answering `Some` weights
    /// the exchange over the short- and the long-range part of the Coulomb
    /// operator differently; no single fraction describes it, its
    /// [`Functional::exact_exchange`] is NaN, and a caller must either
    /// supply the two exchange terms or refuse the functional by name
    /// ([`composite::refuse`]).
    fn range_separation(&self) -> Option<RangeSeparation> {
        None
    }

    /// The nonlocal (VV10) correlation the functional adds to its semilocal
    /// part, when it has one.
    ///
    /// `None` is the default. A functional answering `Some` is not complete
    /// on a grid of point values: a caller must add the nonlocal energy and
    /// potential ([`crate::nonlocal`]) or refuse the functional by name
    /// ([`composite::refuse`]).
    fn nonlocal_correlation(&self) -> Option<NonlocalCorrelation> {
        None
    }

    /// Whether the kinetic-energy density `τ_σ` is needed: a meta-GGA.
    ///
    /// A functional answering `true` has no value at a point described by the
    /// density and its gradient alone. Callers must ask before the point loop
    /// and either supply `τ` through [`Functional::evaluate_kinetic`] or refuse
    /// the functional by name ([`kinetic::refuse`]). It implies that the basis
    /// gradients are needed, whatever [`Functional::needs_gradient`] says.
    fn needs_kinetic(&self) -> bool {
        false
    }

    /// Energy density and derivatives at one point.
    ///
    /// A functional whose [`Functional::needs_kinetic`] is `true` returns NaN
    /// in every field here: the question has no answer without `τ`, this
    /// signature cannot carry a refusal, and any finite number would be a
    /// plausible wrong one. Reaching that NaN means a caller skipped the
    /// declaration above.
    fn evaluate(&self, density: &Density) -> Value;

    /// The coarsest molecular quadrature this functional may be integrated
    /// on, when it has one.
    ///
    /// `None` — the default, and the answer of every LDA, GGA and hybrid here
    /// — means the grid is the caller's choice. A functional whose integrand
    /// is too stiff for the ordinary grids states its floor, and the
    /// integrator refuses anything coarser rather than return an energy whose
    /// leading error is the quadrature.
    fn minimum_grid(&self) -> Option<kinetic::GridFloor> {
        None
    }

    /// What this functional may be integrated on under
    /// [`crate::grid::GridScheme::Lebedev`].
    ///
    /// [`Functional::minimum_grid`] is the floor on the product grid and
    /// says nothing about another scheme: a floor is a measured property of
    /// the functional and the rules together. The default is any grid for a
    /// functional without a product floor and
    /// [`kinetic::LebedevGrid::NotValidated`] for one with a floor, until
    /// that functional states what was measured.
    fn lebedev_grid(&self) -> kinetic::LebedevGrid {
        match self.minimum_grid() {
            None => kinetic::LebedevGrid::Validated(None),
            Some(_) => kinetic::LebedevGrid::NotValidated,
        }
    }

    /// Energy density and derivatives at one point, with the kinetic-energy
    /// densities supplied, including `∂e/∂τ_σ`.
    ///
    /// The default serves every functional that does not read `τ`: its
    /// [`Functional::evaluate`] with zero `τ` derivatives. A meta-GGA overrides
    /// it.
    fn evaluate_kinetic(&self, density: &Density, kinetic: &Kinetic) -> MetaValue {
        let _ = kinetic;
        MetaValue {
            value: self.evaluate(density),
            v_tau_alpha: 0.0,
            v_tau_beta: 0.0,
        }
    }

    /// Semilocal potential and its analytic change along a density direction.
    ///
    /// Includes the physical zero-gradient coefficients needed by an AO kernel;
    /// see [`kernel::LinearizedValue`] for the domain and screening conventions.
    /// Exact exchange is not included. The default refuses custom functionals
    /// that have not explicitly implemented this capability.
    ///
    /// # Errors
    /// Returns a typed error for unsupported functionals/directions, invalid
    /// point data, or non-finite numerical output.
    fn linearize(
        &self,
        _density: &Density,
        _direction: &Density,
    ) -> qemicore_common::Result<kernel::LinearizedValue> {
        Err(qemicore_common::QError::Unsupported {
            what: format!("analytic XC kernel for {}", self.name()),
            hint: Some("implement Functional::linearize for this functional".into()),
        })
    }
}

#[cfg(test)]
pub(crate) mod check {
    use super::{DENSITY_CUTOFF, Density, Functional};

    /// Compare every returned derivative against a finite difference of `e`.
    ///
    /// The check every functional has to pass. An analytic potential that is
    /// wrong by a factor, a sign, or a missing chain-rule term still produces a
    /// converging SCF and a plausible energy, so it cannot be caught downstream.
    ///
    /// The step is *relative* to the density being varied. An absolute step is
    /// what this used first, and at `ρ = 5e-9` it perturbed the density by 20%,
    /// which measures the curvature rather than the slope.
    pub(crate) fn derivatives_match_finite_differences(
        functional: &dyn Functional,
        density: Density,
        tolerance: f64,
    ) {
        let analytic = functional.evaluate(&density);

        for spin in 0..2 {
            let current = if spin == 0 {
                density.rho_alpha
            } else {
                density.rho_beta
            };
            if current < 100.0 * DENSITY_CUTOFF {
                continue;
            }
            let step = 1e-4 * current;
            let displaced = |sign: f64| {
                let mut d = density;
                if spin == 0 {
                    d.rho_alpha += sign * step;
                } else {
                    d.rho_beta += sign * step;
                }
                functional.evaluate(&d).e
            };
            let numeric = (displaced(1.0) - displaced(-1.0)) / (2.0 * step);
            let want = if spin == 0 {
                analytic.v_rho_alpha
            } else {
                analytic.v_rho_beta
            };
            compare(
                functional,
                &density,
                &format!("v_rho[{spin}]"),
                want,
                numeric,
                tolerance,
            );
        }

        // The gradient derivatives, which only a GGA has. Skipped when the
        // functional declares it does not read them, so a local functional is
        // not asked to justify zeros.
        if !functional.needs_gradient() {
            return;
        }
        for which in 0..3 {
            let current = match which {
                0 => density.sigma_aa,
                1 => density.sigma_ab,
                _ => density.sigma_bb,
            };
            if current.abs() < 1e-14 {
                continue;
            }
            // A larger relative step than for `ρ`. The `σ` values are tiny in
            // the tail — `1e-11` where `ρ` is `1e-6` — so the energy difference
            // a `1e-4` step produces sits close to the `f64` noise floor, and
            // the "mismatch" is the difference rather than the derivative.
            let step = 1e-3 * current.abs();
            let displaced = |sign: f64| {
                let mut d = density;
                match which {
                    0 => d.sigma_aa += sign * step,
                    1 => d.sigma_ab += sign * step,
                    _ => d.sigma_bb += sign * step,
                }
                functional.evaluate(&d).e
            };
            let numeric = (displaced(1.0) - displaced(-1.0)) / (2.0 * step);
            let want = match which {
                0 => analytic.v_sigma_aa,
                1 => analytic.v_sigma_ab,
                _ => analytic.v_sigma_bb,
            };
            compare(
                functional,
                &density,
                &format!("v_sigma[{which}]"),
                want,
                numeric,
                tolerance,
            );
        }
    }

    fn compare(
        functional: &dyn Functional,
        density: &Density,
        label: &str,
        want: f64,
        numeric: f64,
        tolerance: f64,
    ) {
        // The absolute floor matters where the true derivative is zero — LYP
        // is identically zero for a fully polarized density, so both sides are
        // cancellation noise there and a purely relative bound compares one
        // rounding error against another.
        let scale = numeric.abs().max(want.abs());
        assert!(
            (want - numeric).abs() < tolerance.mul_add(scale, 1e-12),
            "{}: {label} is {want:.12e} but the finite difference gives {numeric:.12e} \
             at ρ_α={:.4e}, ρ_β={:.4e}, σ=({:.3e}, {:.3e}, {:.3e})",
            functional.name(),
            density.rho_alpha,
            density.rho_beta,
            density.sigma_aa,
            density.sigma_ab,
            density.sigma_bb
        );
    }
}

#[cfg(test)]
mod contract {
    use super::lda::{Pw92Correlation, Slater, Svwn, VwnCorrelation};
    use super::{Density, Functional};

    /// Every functional must survive a slightly negative spin density.
    ///
    /// A density built by quadrature from a density matrix is not guaranteed
    /// non-negative — a small negative channel beside a larger positive one is
    /// ordinary numerical noise in the tail, and the total stays positive, so a
    /// guard on the total alone does not catch it. One NaN point poisons the
    /// energy and every element of the Fock matrix, with nothing to say which
    /// point did it.
    ///
    /// LYP failed this: `ρ^(8/3)` on a negative base is NaN, and its guards were
    /// on the total only. The others already passed, which is why this is a
    /// contract test over all of them rather than a note on one.
    #[test]
    fn a_negative_spin_channel_never_produces_a_non_finite_value() {
        use super::b3lyp::{B3lyp, B88, Lyp};
        use super::pbe::{Pbe, Pbe0, PbeCorrelation, PbeExchange};

        let probes = [
            Density {
                rho_alpha: -1e-9,
                rho_beta: 1e-3,
                sigma_aa: 1e-8,
                sigma_ab: -1e-8,
                sigma_bb: 1e-6,
            },
            Density {
                rho_alpha: 1e-3,
                rho_beta: -1e-9,
                sigma_aa: 1e-6,
                sigma_ab: -1e-8,
                sigma_bb: 1e-8,
            },
            Density {
                rho_alpha: -1e-14,
                rho_beta: -1e-14,
                ..Density::default()
            },
        ];

        let functionals: [&dyn Functional; 10] = [
            &Slater,
            &VwnCorrelation,
            &Pw92Correlation,
            &Svwn,
            &PbeExchange,
            &PbeCorrelation,
            &Pbe,
            &Pbe0,
            &B88,
            &B3lyp,
        ];
        // Named separately so a failure says which one.
        let mut all: Vec<(&str, &dyn Functional)> =
            functionals.iter().map(|f| (f.name(), *f)).collect();
        all.push(("LYP", &Lyp));

        for (name, functional) in all {
            for (index, density) in probes.iter().enumerate() {
                let value = functional.evaluate(density);
                assert!(
                    value.e.is_finite(),
                    "{name} probe {index}: energy is {}",
                    value.e
                );
                for (label, derivative) in [
                    ("v_rho_alpha", value.v_rho_alpha),
                    ("v_rho_beta", value.v_rho_beta),
                    ("v_sigma_aa", value.v_sigma_aa),
                    ("v_sigma_ab", value.v_sigma_ab),
                    ("v_sigma_bb", value.v_sigma_bb),
                ] {
                    assert!(
                        derivative.is_finite(),
                        "{name} probe {index}: {label} is {derivative}"
                    );
                }
            }
        }
    }
}

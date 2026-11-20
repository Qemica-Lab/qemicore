//! User-composable hybrid functionals.
//!
//! Every functional in this crate is a weighted sum of a few components, and the
//! weights are the only thing that distinguishes B3LYP from PBE0 from something
//! nobody has named. This exposes that directly: name the components, give them
//! coefficients, and the result is a functional the SCF treats like any other.
//!
//! ```text
//! xc = { exact = 0.20,
//!        terms = [[0.80, "slater"], [0.72, "b88-gradient"],
//!                 [0.19, "vwn5"],   [0.81, "lyp"]] }
//! ```
//!
//! That is B3LYP, and the test suite checks it reproduces the built-in one to
//! machine precision rather than approximately.
//!
//! # Why the corrections are separate components
//!
//! `b88-gradient` is B88's gradient correction *without* the Slater part it is
//! normally quoted with, and `pbe-x-gradient` likewise. Hybrids mix the local
//! exchange and the gradient correction at *different* coefficients — B3LYP uses
//! 0.80 and 0.72 — so a registry offering only the combined functionals could
//! not express B3LYP at all. Both forms are available and named for which they
//! are, because reaching for `b88` where `b88-gradient` was meant is the easiest
//! mistake to make here and produces a plausible number.
//!
//! Correlation has the same split for Perdew's 1986 functional: `p86` is the
//! gradient correction on its published local part (`pz81`), and
//! `p86-gradient` is the correction alone, for pairing with another local
//! correlation — programs disagree on which one sits under "P86", and a
//! mixture should say.

use qemicore_common::{QError, Result};

use super::b3lyp::{B88, Lyp, b88_gradient_only};
use super::lda::{Pw92Correlation, Pz81Correlation, Slater, VwnCorrelation, VwnRpaCorrelation};
use super::p86::{P86, P86Gradient};
use super::pbe::{PbeCorrelation, PbeExchange, pbe_exchange_gradient_only};
use super::{Density, Functional, Value};

/// A weighted sum of named components, plus a fraction of exact exchange.
pub struct Mixture {
    name: String,
    exact_exchange: f64,
    needs_gradient: bool,
    terms: Vec<(f64, Box<dyn Functional>)>,
}

impl std::fmt::Debug for Mixture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mixture")
            .field("name", &self.name)
            .field("exact_exchange", &self.exact_exchange)
            .field("needs_gradient", &self.needs_gradient)
            .field(
                "terms",
                &self
                    .terms
                    .iter()
                    .map(|(c, t)| (*c, t.name()))
                    .collect::<Vec<_>>(),
            )
            .finish()
    }
}

/// The components a mixture can name.
///
/// Listed here rather than matched inline so the error message for an unknown
/// name can show what *is* available — a caller composing a functional by hand
/// needs the vocabulary, not a rejection.
pub const COMPONENTS: &[&str] = &[
    "slater",
    "b88",
    "b88-gradient",
    "pbe-x",
    "pbe-x-gradient",
    "vwn5",
    "vwn-rpa",
    "pw92",
    "lyp",
    "pbe-c",
    "pz81",
    "p86",
    "p86-gradient",
];

/// Build a component by name.
fn component(name: &str) -> Option<Box<dyn Functional>> {
    Some(match name {
        "slater" => Box::new(Slater) as Box<dyn Functional>,
        "b88" => Box::new(B88),
        "b88-gradient" => Box::new(b88_gradient_only()),
        "pbe-x" => Box::new(PbeExchange),
        "pbe-x-gradient" => Box::new(pbe_exchange_gradient_only()),
        "vwn5" => Box::new(VwnCorrelation),
        "vwn-rpa" => Box::new(VwnRpaCorrelation),
        "pw92" => Box::new(Pw92Correlation),
        "lyp" => Box::new(Lyp),
        "pbe-c" => Box::new(PbeCorrelation),
        "pz81" => Box::new(Pz81Correlation),
        "p86" => Box::new(P86),
        "p86-gradient" => Box::new(P86Gradient),
        _ => return None,
    })
}

impl Mixture {
    /// Build a mixture from `(coefficient, component name)` pairs.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for an unknown component name, a
    /// non-finite coefficient, or an exact-exchange fraction outside `[0, 1]`.
    pub fn new(
        name: impl Into<String>,
        exact_exchange: f64,
        terms: &[(f64, &str)],
    ) -> Result<Self> {
        if !exact_exchange.is_finite() || !(0.0..=1.0).contains(&exact_exchange) {
            return Err(QError::InvalidInput {
                field: "method.xc.exact".into(),
                message: format!(
                    "the exact-exchange fraction must lie in [0, 1]; got {exact_exchange}"
                ),
            });
        }

        let mut built = Vec::with_capacity(terms.len());
        let mut needs_gradient = false;
        for (coefficient, component_name) in terms {
            if !coefficient.is_finite() {
                return Err(QError::InvalidInput {
                    field: "method.xc.terms".into(),
                    message: format!("the coefficient for {component_name:?} is not finite"),
                });
            }
            let Some(term) = component(component_name) else {
                return Err(QError::InvalidInput {
                    field: "method.xc.terms".into(),
                    message: format!(
                        "unknown exchange-correlation component {component_name:?}; \
                         available components are {}",
                        COMPONENTS.join(", ")
                    ),
                });
            };
            needs_gradient |= term.needs_gradient();
            built.push((*coefficient, term));
        }

        Ok(Self {
            name: name.into(),
            exact_exchange,
            needs_gradient,
            terms: built,
        })
    }

    /// The component names and coefficients, for provenance.
    #[must_use]
    pub fn description(&self) -> Vec<(f64, &'static str)> {
        self.terms.iter().map(|(c, t)| (*c, t.name())).collect()
    }
}

impl Functional for Mixture {
    fn linearize(
        &self,
        density: &Density,
        direction: &Density,
    ) -> Result<super::kernel::LinearizedValue> {
        super::kernel::validate(density, direction)?;
        let mut total = super::kernel::LinearizedValue::default();
        for (coefficient, term) in &self.terms {
            total = total.plus(term.linearize(density, direction)?.scaled(*coefficient));
        }
        super::kernel::checked(total)
    }

    fn name(&self) -> &'static str {
        // The trait returns a `'static` name for provenance, and a mixture's is
        // built at run time. Callers that need the composed name read
        // `description`; this reports the kind.
        "custom"
    }

    fn needs_gradient(&self) -> bool {
        self.needs_gradient
    }

    fn exact_exchange(&self) -> f64 {
        self.exact_exchange
    }

    fn evaluate(&self, density: &Density) -> Value {
        let mut total = Value::default();
        for (coefficient, term) in &self.terms {
            let value = term.evaluate(density);
            total = total.plus(Value {
                e: value.e * coefficient,
                v_rho_alpha: value.v_rho_alpha * coefficient,
                v_rho_beta: value.v_rho_beta * coefficient,
                v_sigma_aa: value.v_sigma_aa * coefficient,
                v_sigma_ab: value.v_sigma_ab * coefficient,
                v_sigma_bb: value.v_sigma_bb * coefficient,
            });
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::super::b3lyp::B3lyp;
    use super::super::check::derivatives_match_finite_differences;
    use super::super::pbe::{Pbe, Pbe0};
    use super::*;

    fn probes() -> Vec<Density> {
        let mut out = Vec::new();
        for total in [1e-6_f64, 0.01, 0.3, 2.0, 40.0] {
            for zeta in [0.0_f64, 0.4, 1.0] {
                for gradient in [0.0_f64, 0.01, 1.0, 50.0] {
                    let rho_alpha = 0.5 * total * (1.0 + zeta);
                    let rho_beta = 0.5 * total * (1.0 - zeta);
                    out.push(Density {
                        rho_alpha,
                        rho_beta,
                        sigma_aa: gradient * rho_alpha * rho_alpha,
                        sigma_ab: gradient * rho_alpha * rho_beta,
                        sigma_bb: gradient * rho_beta * rho_beta,
                    });
                }
            }
        }
        out
    }

    /// A user-written mixture must reproduce the built-in functional exactly.
    ///
    /// The test that makes the feature worth having: if the composed form is
    /// only approximately the same, then the built-ins and the custom path are
    /// two implementations of the same functional and they will drift.
    #[test]
    fn the_built_in_hybrids_are_reproducible_as_mixtures() {
        let cases: [(&str, Box<dyn Functional>, f64, Vec<(f64, &str)>); 3] = [
            (
                "B3LYP",
                Box::new(B3lyp),
                0.20,
                vec![
                    (0.80, "slater"),
                    (0.72, "b88-gradient"),
                    (0.19, "vwn5"),
                    (0.81, "lyp"),
                ],
            ),
            (
                "PBE",
                Box::new(Pbe),
                0.0,
                vec![(1.0, "pbe-x"), (1.0, "pbe-c")],
            ),
            (
                "PBE0",
                Box::new(Pbe0),
                0.25,
                vec![(0.75, "pbe-x"), (1.0, "pbe-c")],
            ),
        ];

        for (label, built_in, exact, terms) in cases {
            let mixture = Mixture::new(label, exact, &terms).expect("mixture");
            assert!(
                (mixture.exact_exchange() - built_in.exact_exchange()).abs() < 1e-15,
                "{label}: exact-exchange fractions disagree"
            );
            for density in probes() {
                let a = built_in.evaluate(&density);
                let b = mixture.evaluate(&density);
                let scale = a.e.abs().max(1e-12);
                assert!(
                    (a.e - b.e).abs() < 1e-13 * scale,
                    "{label}: built-in gives {:.14}, the mixture gives {:.14} at \
                     ρ_α={:.3e}, σ_αα={:.3e}",
                    a.e,
                    b.e,
                    density.rho_alpha,
                    density.sigma_aa
                );
                assert!(
                    (a.v_rho_alpha - b.v_rho_alpha).abs() < 1e-12 * a.v_rho_alpha.abs().max(1e-10),
                    "{label}: the potentials disagree"
                );
            }
        }
    }

    /// A mixture's derivatives must be right too — it is a functional like any
    /// other and gets the same check.
    #[test]
    fn mixture_derivatives_match_finite_differences() {
        let mixture = Mixture::new(
            "half-and-half",
            0.5,
            &[(0.5, "slater"), (0.35, "b88-gradient"), (0.9, "lyp")],
        )
        .expect("mixture");
        for density in probes() {
            derivatives_match_finite_differences(&mixture, density, 1e-4);
        }
    }

    /// A mixture of only local components must not demand gradients, so the
    /// caller can skip evaluating them.
    #[test]
    fn gradient_need_follows_the_components() {
        let local = Mixture::new("local", 0.0, &[(1.0, "slater"), (1.0, "vwn5")]).expect("m");
        assert!(!local.needs_gradient());

        let corrected =
            Mixture::new("corrected", 0.0, &[(1.0, "slater"), (1.0, "lyp")]).expect("m");
        assert!(corrected.needs_gradient());
    }

    /// An unknown component is refused, and the message says what is available.
    #[test]
    fn an_unknown_component_is_refused_with_the_vocabulary() {
        let error = Mixture::new("bad", 0.0, &[(1.0, "b3lyp")]).expect_err("must refuse");
        assert_eq!(error.code(), "INVALID_INPUT");
        let message = error.to_string();
        assert!(message.contains("b3lyp"), "message: {message}");
        assert!(message.contains("b88-gradient"), "message: {message}");
    }

    /// `p86` is `pz81` plus `p86-gradient`, as a mixture of the two parts.
    #[test]
    fn p86_is_its_local_part_plus_its_gradient_correction() {
        let whole = Mixture::new("p86", 0.0, &[(1.0, "p86")]).expect("m");
        let parts = Mixture::new("parts", 0.0, &[(1.0, "pz81"), (1.0, "p86-gradient")]).expect("m");
        assert!(whole.needs_gradient() && parts.needs_gradient());
        assert!(
            !Mixture::new("local", 0.0, &[(1.0, "pz81")])
                .expect("m")
                .needs_gradient()
        );
        for density in probes() {
            let (a, b) = (whole.evaluate(&density), parts.evaluate(&density));
            assert!((a.e - b.e).abs() <= 1e-15 * a.e.abs());
            assert!((a.v_rho_alpha - b.v_rho_alpha).abs() <= 1e-14 * a.v_rho_alpha.abs());
            assert!((a.v_sigma_ab - b.v_sigma_ab).abs() <= 1e-14 * a.v_sigma_ab.abs());
        }
    }

    #[test]
    fn an_out_of_range_exchange_fraction_is_refused() {
        for fraction in [-0.1, 1.5, f64::NAN] {
            let error = Mixture::new("bad", fraction, &[(1.0, "slater")]).expect_err("must refuse");
            assert_eq!(error.code(), "INVALID_INPUT");
        }
    }

    #[test]
    fn a_non_finite_coefficient_is_refused() {
        let error =
            Mixture::new("bad", 0.0, &[(f64::INFINITY, "slater")]).expect_err("must refuse");
        assert_eq!(error.code(), "INVALID_INPUT");
    }

    /// An empty mixture is a valid request: pure Hartree–Fock expressed as a
    /// functional with no semilocal part.
    #[test]
    fn an_empty_mixture_is_pure_exchange() {
        let mixture = Mixture::new("hf", 1.0, &[]).expect("mixture");
        assert!((mixture.exact_exchange() - 1.0).abs() < 1e-15);
        let value = mixture.evaluate(&Density::restricted(0.5, 0.1));
        assert!(value.e.abs() < f64::EPSILON);
    }
}

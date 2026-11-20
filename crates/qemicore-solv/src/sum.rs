//! Several Fock contributions presented to the SCF driver as one.
//!
//! The drivers take a single optional contribution, because at first
//! there was only ever one: the exchange-correlation term. An environment
//! model is a second — Kohn–Sham in solvent is two terms, embedding in
//! solvent three — so something has to add them. That something is this
//! module rather than the driver, for the reason `qemicore_scf::fock` gives
//! for the trait's own shape: a driver that knows how its terms combine has
//! to know what they are.
//!
//! # What the sum does
//!
//! Energies add. Fock terms add spin by spin, and the sum is spin-resolved as
//! soon as one member is; a member with no Fock term (dispersion) contributes
//! energy only, and a sum whose members all have none has none.
//!
//! # Exact exchange
//!
//! The driver asks its contribution what fraction of exact exchange to keep.
//! That is a property of the functional and of nothing else here, so at most
//! one member may answer anything but 1, and the sum repeats that member's
//! answer. Two members that both rescale exchange have no defined meaning
//! and are refused at construction rather than multiplied together.
//!
//! # Placement
//!
//! A combinator of `FockContribution`s belongs beside the trait, in
//! `qemicore-scf`. It is here because this crate is where a second
//! contribution first exists; moving it down is a rename.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_scf::fock::{Contribution, Density, Evaluated, FockContribution};
use qemicore_tensor::dense::Matrix;

/// The sum of several contributions.
pub struct Sum<'a> {
    terms: Vec<&'a dyn FockContribution>,
    exact_exchange: f64,
}

impl std::fmt::Debug for Sum<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sum")
            .field("terms", &self.names())
            .field("exact_exchange", &self.exact_exchange)
            .finish()
    }
}

impl<'a> Sum<'a> {
    /// Combine `terms`, evaluated in the order given.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for an empty list, and
    /// [`QError::Unsupported`] if more than one term asks for a fraction of
    /// exact exchange other than 1.
    pub fn new(terms: Vec<&'a dyn FockContribution>) -> Result<Self> {
        if terms.is_empty() {
            return Err(QError::InvalidInput {
                field: "contributions".into(),
                message: "a sum of Fock contributions needs at least one term".into(),
            });
        }
        let rescaling: Vec<&dyn FockContribution> = terms
            .iter()
            .copied()
            .filter(|term| (term.exact_exchange() - 1.0).abs() > 0.0)
            .collect();
        if rescaling.len() > 1 {
            return Err(QError::Unsupported {
                what: format!(
                    "a sum in which {} contributions each rescale exact exchange ({})",
                    rescaling.len(),
                    rescaling
                        .iter()
                        .map(|term| term.name())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                hint: Some("only one exchange-correlation term can own the exchange".into()),
            });
        }
        let exact_exchange = rescaling.first().map_or(1.0, |term| term.exact_exchange());
        Ok(Self {
            terms,
            exact_exchange,
        })
    }

    /// The members' names, in evaluation order: what provenance should record
    /// in place of this type's own fixed name.
    #[must_use]
    pub fn names(&self) -> Vec<&'static str> {
        self.terms.iter().map(|term| term.name()).collect()
    }
}

fn add(total: Option<Contribution>, extra: Contribution) -> Result<Contribution> {
    let Some(total) = total else {
        return Ok(extra);
    };
    Ok(match (total, extra) {
        (Contribution::Restricted(a), Contribution::Restricted(b)) => {
            Contribution::Restricted(a.axpy(1.0, &b)?)
        }
        (total, extra) => {
            let alpha: Matrix<f64> = total.alpha().axpy(1.0, extra.alpha())?;
            let beta: Matrix<f64> = total.beta().axpy(1.0, extra.beta())?;
            Contribution::Unrestricted { alpha, beta }
        }
    })
}

impl FockContribution for Sum<'_> {
    fn name(&self) -> &'static str {
        "sum"
    }

    fn exact_exchange(&self) -> f64 {
        self.exact_exchange
    }

    fn evaluate(&self, ctx: &Ctx, density: &Density<'_>) -> Result<Evaluated> {
        let mut energy = 0.0;
        let mut fock = None;
        for term in &self.terms {
            ctx.check_cancelled()?;
            let evaluated = term.evaluate(ctx, density)?;
            energy += evaluated.energy;
            if let Some(extra) = evaluated.fock {
                fock = Some(add(fock, extra)?);
            }
        }
        Ok(Evaluated { energy, fock })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A term with a stated energy, an optional Fock matrix and an exchange
    /// fraction: enough to exercise every branch of the sum.
    struct Fixed {
        name: &'static str,
        energy: f64,
        fock: Option<Contribution>,
        exchange: f64,
    }

    impl FockContribution for Fixed {
        fn name(&self) -> &'static str {
            self.name
        }
        fn exact_exchange(&self) -> f64 {
            self.exchange
        }
        fn evaluate(&self, _ctx: &Ctx, _density: &Density<'_>) -> Result<Evaluated> {
            Ok(Evaluated {
                energy: self.energy,
                fock: self.fock.clone(),
            })
        }
    }

    fn filled(value: f64) -> Matrix<f64> {
        let mut m = Matrix::zeros(2, 2);
        for i in 0..2 {
            for j in 0..2 {
                m.set(i, j, value);
            }
        }
        m
    }

    #[test]
    fn energies_and_fock_terms_add_spin_by_spin() {
        let hybrid = Fixed {
            name: "hybrid",
            energy: -1.5,
            fock: Some(Contribution::Unrestricted {
                alpha: filled(1.0),
                beta: filled(2.0),
            }),
            exchange: 0.25,
        };
        let field = Fixed {
            name: "field",
            energy: 0.25,
            fock: Some(Contribution::Restricted(filled(10.0))),
            exchange: 1.0,
        };
        let dispersion = Fixed {
            name: "dispersion",
            energy: -0.125,
            fock: None,
            exchange: 1.0,
        };
        let sum = Sum::new(vec![&hybrid, &field, &dispersion]).unwrap();
        assert_eq!(sum.names(), ["hybrid", "field", "dispersion"]);
        assert_eq!(sum.name(), "sum");
        assert!((sum.exact_exchange() - 0.25).abs() < f64::EPSILON);
        let p = filled(0.0);
        let evaluated = sum.evaluate(&Ctx::new(), &Density::Restricted(&p)).unwrap();
        assert!((evaluated.energy + 1.375).abs() < 1e-15);
        let fock = evaluated.fock.unwrap();
        assert!((fock.alpha().get(0, 1) - 11.0).abs() < 1e-15);
        assert!((fock.beta().get(1, 0) - 12.0).abs() < 1e-15);

        // Restricted members stay restricted; energy-only members stay so.
        let twice = Sum::new(vec![&field, &field]).unwrap();
        assert!((twice.exact_exchange() - 1.0).abs() < f64::EPSILON);
        let fock = twice
            .evaluate(&Ctx::new(), &Density::Restricted(&p))
            .unwrap()
            .fock
            .unwrap();
        assert!(matches!(fock, Contribution::Restricted(_)));
        assert!((fock.alpha().get(0, 0) - 20.0).abs() < 1e-15);
        let bare = Sum::new(vec![&dispersion]).unwrap();
        assert!(
            bare.evaluate(&Ctx::new(), &Density::Restricted(&p))
                .unwrap()
                .fock
                .is_none()
        );
    }

    #[test]
    fn empty_sums_two_exchange_owners_and_cancellation_are_refused() {
        assert_eq!(Sum::new(Vec::new()).unwrap_err().code(), "INVALID_INPUT");
        let a = Fixed {
            name: "pbe0",
            energy: 0.0,
            fock: None,
            exchange: 0.25,
        };
        let b = Fixed {
            name: "pure",
            energy: 0.0,
            fock: None,
            exchange: 0.0,
        };
        let error = Sum::new(vec![&a, &b]).unwrap_err();
        assert_eq!(error.code(), "UNSUPPORTED");
        assert!(error.to_string().contains("pbe0, pure"));

        let sum = Sum::new(vec![&a]).unwrap();
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        let p = filled(0.0);
        assert_eq!(
            sum.evaluate(&ctx, &Density::Restricted(&p))
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
    }
}

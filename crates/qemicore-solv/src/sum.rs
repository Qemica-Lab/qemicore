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

use std::sync::Mutex;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_scf::fock::{Contribution, Density, Evaluated, FockContribution, Warmup};
use qemicore_tensor::dense::Matrix;

/// The sum of several contributions.
pub struct Sum<'a> {
    terms: Vec<&'a dyn FockContribution>,
    exact_exchange: f64,
    /// Whether one member's warm-up is offered as the sum's
    /// ([`Sum::forwarding_warmup`]).
    forward: bool,
    /// The members without a warm-up, at the density they were last
    /// evaluated at: a refresh of the warm-up evaluates the sum and its
    /// cheaper twin at one density, and these members are in both.
    rest: Mutex<Option<Remembered>>,
}

/// The summed evaluation of the members a warm-up leaves as they are, and
/// the density it belongs to.
struct Remembered {
    density: Vec<Matrix<f64>>,
    energy: f64,
    fock: Option<Contribution>,
}

fn spins<'a>(density: &'a Density<'a>) -> Vec<&'a Matrix<f64>> {
    match density {
        Density::Restricted(total) => vec![total],
        Density::Unrestricted { alpha, beta } => vec![alpha, beta],
    }
}

fn same_bits(a: &Matrix<f64>, b: &Matrix<f64>) -> bool {
    a.rows() == b.rows()
        && a.cols() == b.cols()
        && a.as_slice()
            .iter()
            .zip(b.as_slice())
            .all(|(x, y)| x.to_bits() == y.to_bits())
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
            forward: false,
            rest: Mutex::new(None),
        })
    }

    /// Offer the warm-up of the one member that has one as the sum's own.
    ///
    /// The cheaper evaluation is that member's with every other member
    /// beside it unchanged, so the defect correction is the member's own and
    /// the others are in every iteration's operator, as they are without a
    /// warm-up. A prelude is not forwarded: it leaves the term out, and here
    /// that would leave the others out with it. A sum in which no member, or
    /// more than one, offers a warm-up offers none.
    ///
    /// For members that cost little beside the one with the warm-up — a
    /// reaction field of surface charges beside a functional. A warm-up
    /// takes more iterations than the plain iteration and fewer of the
    /// expensive evaluation; a member dearer than that evaluation pays for
    /// every one of them.
    #[must_use]
    pub fn forwarding_warmup(mut self) -> Self {
        self.forward = true;
        self
    }

    /// The summed evaluation of the members at `skip` left out, remembered
    /// for the density it was last asked at.
    fn others(
        &self,
        ctx: &Ctx,
        density: &Density<'_>,
        skip: usize,
    ) -> Result<(f64, Option<Contribution>)> {
        let given = spins(density);
        if let Ok(guard) = self.rest.lock()
            && let Some(kept) = guard.as_ref()
            && kept.density.len() == given.len()
            && kept
                .density
                .iter()
                .zip(&given)
                .all(|(a, b)| same_bits(a, b))
        {
            return Ok((kept.energy, kept.fock.clone()));
        }
        let mut energy = 0.0;
        let mut fock = None;
        for (index, term) in self.terms.iter().enumerate() {
            if index == skip {
                continue;
            }
            ctx.check_cancelled()?;
            let evaluated = term.evaluate(ctx, density)?;
            energy += evaluated.energy;
            if let Some(extra) = evaluated.fock {
                fock = Some(add(fock, extra)?);
            }
        }
        if let Ok(mut guard) = self.rest.lock() {
            *guard = Some(Remembered {
                density: given.into_iter().cloned().collect(),
                energy,
                fock: fock.clone(),
            });
        }
        Ok((energy, fock))
    }

    /// The member whose warm-up the sum forwards, if it forwards one.
    fn warming(&self) -> Option<usize> {
        if !self.forward {
            return None;
        }
        let mut offering = self
            .terms
            .iter()
            .enumerate()
            .filter(|(_, term)| term.warmup().is_some_and(|w| w.approximate.is_some()));
        let (index, _) = offering.next()?;
        offering.next().is_none().then_some(index)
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
        if let Some(index) = self.warming() {
            return with_others(self, ctx, density, index, self.terms[index]);
        }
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

    fn warmup(&self) -> Option<Warmup<'_>> {
        let index = self.warming()?;
        let offered = self.terms[index].warmup()?;
        let (approximate, threshold) = offered.approximate?;
        Some(Warmup {
            prelude: None,
            approximate: Some((
                Box::new(Approximated {
                    sum: self,
                    index,
                    approximate,
                }),
                threshold,
            )),
            budget: offered.budget,
        })
    }
}

/// `member` at `density` with the sum's other members beside it: the member
/// first, then the others' remembered sum.
fn with_others(
    sum: &Sum<'_>,
    ctx: &Ctx,
    density: &Density<'_>,
    index: usize,
    member: &dyn FockContribution,
) -> Result<Evaluated> {
    ctx.check_cancelled()?;
    let own = member.evaluate(ctx, density)?;
    let (energy, others) = sum.others(ctx, density, index)?;
    let fock = match (own.fock, others) {
        (Some(own), Some(others)) => Some(add(Some(own), others)?),
        (own, others) => own.or(others),
    };
    Ok(Evaluated {
        energy: own.energy + energy,
        fock,
    })
}

/// A sum with one member replaced by its cheaper evaluation
/// ([`Sum::forwarding_warmup`]).
struct Approximated<'a> {
    sum: &'a Sum<'a>,
    index: usize,
    approximate: Box<dyn FockContribution + 'a>,
}

impl FockContribution for Approximated<'_> {
    fn name(&self) -> &'static str {
        "sum"
    }

    fn exact_exchange(&self) -> f64 {
        self.sum.exact_exchange
    }

    fn evaluate(&self, ctx: &Ctx, density: &Density<'_>) -> Result<Evaluated> {
        with_others(
            self.sum,
            ctx,
            density,
            self.index,
            self.approximate.as_ref(),
        )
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

    /// A term that counts its evaluations and offers a cheaper twin of
    /// itself as its warm-up, as a functional with a coarse grid does.
    struct Warming {
        own: Fixed,
        cheap_energy: f64,
        calls: std::sync::atomic::AtomicUsize,
        prelude: Option<f64>,
    }

    impl FockContribution for Warming {
        fn name(&self) -> &'static str {
            self.own.name
        }
        fn exact_exchange(&self) -> f64 {
            self.own.exchange
        }
        fn evaluate(&self, ctx: &Ctx, density: &Density<'_>) -> Result<Evaluated> {
            self.calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.own.evaluate(ctx, density)
        }
        fn warmup(&self) -> Option<Warmup<'_>> {
            Some(Warmup {
                prelude: self.prelude,
                approximate: Some((
                    Box::new(Fixed {
                        name: "cheap",
                        energy: self.cheap_energy,
                        fock: Some(Contribution::Restricted(filled(0.5))),
                        exchange: self.own.exchange,
                    }),
                    1e-3,
                )),
                budget: Some(7),
            })
        }
    }

    fn warming(prelude: Option<f64>, exchange: f64) -> Warming {
        Warming {
            own: Fixed {
                name: "functional",
                energy: -2.0,
                fock: Some(Contribution::Restricted(filled(1.0))),
                exchange,
            },
            cheap_energy: -1.75,
            calls: std::sync::atomic::AtomicUsize::new(0),
            prelude,
        }
    }

    #[test]
    fn a_forwarding_sum_offers_its_members_warm_up_with_the_others_beside_it() {
        /// A member that counts through a `Warming` and offers no warm-up.
        struct Other<'a>(&'a Warming);
        impl FockContribution for Other<'_> {
            fn name(&self) -> &'static str {
                "other"
            }
            fn evaluate(&self, ctx: &Ctx, density: &Density<'_>) -> Result<Evaluated> {
                self.0.evaluate(ctx, density)
            }
        }

        let functional = warming(Some(1e-1), 0.2);
        let field = warming(None, 1.0);
        let p = filled(0.25);
        let density = Density::Restricted(&p);
        let ctx = Ctx::new();

        // Asked for, with one member offering: no prelude, the member's
        // threshold and budget, and the cheaper member beside the others.
        let quiet = Fixed {
            name: "field",
            energy: 0.25,
            fock: Some(Contribution::Restricted(filled(10.0))),
            exchange: 1.0,
        };
        let plain = Sum::new(vec![&functional, &quiet]).unwrap();
        assert!(plain.warmup().is_none());
        let exact_plain = plain.evaluate(&ctx, &density).unwrap();
        let sum = Sum::new(vec![&functional, &quiet])
            .unwrap()
            .forwarding_warmup();
        let offered = sum.warmup().expect("a warm-up");
        assert!(offered.prelude.is_none());
        assert_eq!(offered.budget, Some(7));
        let (approximate, threshold) = offered.approximate.expect("a cheaper evaluation");
        assert!((threshold - 1e-3).abs() < f64::EPSILON);
        assert!((approximate.exact_exchange() - 0.2).abs() < f64::EPSILON);
        let cheap = approximate.evaluate(&ctx, &density).unwrap();
        assert!((cheap.energy - (-1.75 + 0.25)).abs() < 1e-15);
        assert!((cheap.fock.unwrap().alpha().get(0, 1) - 10.5).abs() < 1e-15);
        let exact = sum.evaluate(&ctx, &density).unwrap();
        assert!((exact.energy - exact_plain.energy).abs() < 1e-15);
        assert!((exact.fock.unwrap().alpha().get(1, 0) - 11.0).abs() < 1e-15);

        let both = Sum::new(vec![&functional, &field])
            .unwrap()
            .forwarding_warmup();
        // Two members offering: none is forwarded, and nothing is skipped.
        assert!(both.warmup().is_none());
        let before = field.calls.load(std::sync::atomic::Ordering::Relaxed);
        both.evaluate(&ctx, &density).unwrap();
        both.evaluate(&ctx, &density).unwrap();
        assert_eq!(
            field.calls.load(std::sync::atomic::Ordering::Relaxed),
            before + 2
        );

        // A member without a warm-up is evaluated once for the two
        // evaluations of a refresh, and again at another density.
        let counting = warming(None, 1.0);
        let other = Other(&counting);
        let sum = Sum::new(vec![&functional, &other])
            .unwrap()
            .forwarding_warmup();
        let (approximate, _) = sum.warmup().unwrap().approximate.unwrap();
        sum.evaluate(&ctx, &density).unwrap();
        approximate.evaluate(&ctx, &density).unwrap();
        assert_eq!(counting.calls.load(std::sync::atomic::Ordering::Relaxed), 1);
        let q = filled(0.5);
        approximate
            .evaluate(&ctx, &Density::Restricted(&q))
            .unwrap();
        assert_eq!(counting.calls.load(std::sync::atomic::Ordering::Relaxed), 2);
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

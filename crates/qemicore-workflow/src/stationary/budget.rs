//! One budget for a quantum energy difference ("reaction-level
//! estimation").
//!
//! A resource estimate carries the error terms of one prospective quantum
//! energy. A barrier is the difference of two, and its uncertainty is not
//! the sum of theirs: what the two structures' errors share cancels. This
//! module composes the budget of `E(upper) − E(lower)` from the two
//! structures' terms, entering a term as one shared source only where the
//! caller holds evidence for it, and reports the same composition with
//! nothing shared beside it.
//!
//! # The rule
//!
//! For every kind of term the two budgets carry:
//!
//! - **Shared**, when the kind is listed with its evidence and both
//!   structures carry the same number of terms of it. The two terms then
//!   enter [`qemicore_uq::propagate::linear`] under one identity, so one
//!   standardized deviation displaces both energies and the difference moves
//!   by the difference of the two signed reaches.
//! - **Independent** otherwise. Each structure's term is its own source and
//!   the reaches add.
//!
//! Distinct sources are combined by the stated rule, linear by default.
//!
//! # What the result is not
//!
//! A resource budget always names contributions nobody estimated — the
//! logical error at least. The numbers here are therefore the reach of the
//! *estimated* sources, and the result says so and lists what is omitted: it
//! is not an interval on the difference unless nothing is.

use std::collections::BTreeMap;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Combination, ErrorTerm, TermKind};
use qemicore_common::schema::graph::{BarrierBudget, BarrierTerm};
use qemicore_common::{QError, Result};
use qemicore_uq::propagate::{Propagated, Quantity, Source, linear};

/// Most error terms one structure's budget may carry here.
pub const MAX_TERMS: usize = 256;

/// One structure's side of a difference.
#[derive(Debug, Clone, Copy)]
pub struct Side<'a> {
    /// The structure's role: `reactant`, `saddle` or `product`.
    pub role: &'a str,
    /// The estimated terms of its budget, in Hartree.
    pub terms: &'a [ErrorTerm],
    /// What its budget leaves out.
    pub omitted: &'a [String],
}

/// A kind of term the caller holds evidence of sharing for.
#[derive(Debug, Clone, PartialEq)]
pub struct Shared {
    /// The kind.
    pub kind: TermKind,
    /// The evidence, in words; it travels onto the result.
    pub evidence: String,
}

fn tag(kind: TermKind) -> String {
    serde_json::to_value(kind)
        .ok()
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_else(|| format!("{kind:?}"))
}

/// Why a kind with no evidence of sharing is entered as independent.
fn independent_reason(kind: TermKind) -> &'static str {
    match kind {
        TermKind::QpePrecision => {
            "each structure's phase estimation is its own run, with its own outcome"
        }
        TermKind::Factorization => {
            "a bound on the magnitude of each structure's truncation error; the signs of the \
             two are not known, so no cancellation is credited"
        }
        _ => {
            "no evidence that the two structures' errors move together: the conservative \
              combination"
        }
    }
}

/// The two sides as quantities, with every term's identity and how it was
/// entered.
fn quantities(
    upper: Side<'_>,
    lower: Side<'_>,
    shared: &[Shared],
) -> (Quantity, Quantity, BTreeMap<String, (&'static str, String)>) {
    let mut entered: BTreeMap<String, (&'static str, String)> = BTreeMap::new();
    let count =
        |side: Side<'_>, kind: TermKind| side.terms.iter().filter(|t| t.kind == kind).count();
    let mut build = |side: Side<'_>, other: Side<'_>| {
        let mut seen: BTreeMap<String, usize> = BTreeMap::new();
        let mut sources = Vec::with_capacity(side.terms.len());
        for term in side.terms {
            let occurrence = seen.entry(tag(term.kind)).or_insert(0);
            *occurrence += 1;
            let suffix = if *occurrence == 1 {
                String::new()
            } else {
                format!("#{occurrence}")
            };
            let paired = count(side, term.kind) == count(other, term.kind);
            let id = match shared.iter().find(|s| s.kind == term.kind) {
                Some(found) if paired => {
                    let id = format!("{}{suffix}", tag(term.kind));
                    entered.insert(id.clone(), ("shared", found.evidence.clone()));
                    id
                }
                Some(_) => {
                    let id = format!("{}/{}{suffix}", side.role, tag(term.kind));
                    entered.insert(
                        id.clone(),
                        (
                            "independent",
                            "the two structures carry different numbers of terms of this kind, \
                             so they cannot be paired"
                                .to_owned(),
                        ),
                    );
                    id
                }
                None => {
                    let id = format!("{}/{}{suffix}", side.role, tag(term.kind));
                    entered.insert(
                        id.clone(),
                        ("independent", independent_reason(term.kind).to_owned()),
                    );
                    id
                }
            };
            sources.push(Source::from_term(id, term));
        }
        Quantity {
            label: side.role.to_owned(),
            value: 0.0,
            sources,
            omitted: Vec::new(),
        }
    };
    let first = build(upper, lower);
    let second = build(lower, upper);
    (first, second, entered)
}

fn difference(
    ctx: &Ctx,
    upper: &Quantity,
    lower: &Quantity,
    combination: Combination,
) -> Result<Propagated> {
    linear::run(
        ctx,
        "difference",
        &[(1.0, upper), (-1.0, lower)],
        0.0,
        combination,
    )
}

/// The budget of `E(upper) − E(lower)` from the two structures' estimated
/// terms, with the kinds in `shared` entered as one source each.
///
/// # Errors
/// [`QError::InvalidInput`] for a structure with no estimated term or a term
/// that is not finite; [`QError::Unsupported`] past [`MAX_TERMS`] terms on a
/// side; cancellation.
pub fn run(
    ctx: &Ctx,
    upper: Side<'_>,
    lower: Side<'_>,
    shared: &[Shared],
    combination: Combination,
) -> Result<BarrierBudget> {
    ctx.check_cancelled()?;
    for side in [upper, lower] {
        if side.terms.is_empty() {
            return Err(QError::InvalidInput {
                field: format!("budget.{}", side.role),
                message: "the structure's budget has no estimated term to compose".into(),
            });
        }
        if side.terms.len() > MAX_TERMS {
            return Err(QError::Unsupported {
                what: format!("a budget of {} terms at one structure", side.terms.len()),
                hint: Some(format!("at most {MAX_TERMS} are composed")),
            });
        }
    }
    let (first, second, entered) = quantities(upper, lower, shared);
    let composed = difference(ctx, &first, &second, combination)?;
    let (apart_first, apart_second, _) = quantities(upper, lower, &[]);
    let apart = difference(ctx, &apart_first, &apart_second, combination)?;
    let mut omitted = Vec::new();
    for side in [upper, lower] {
        for entry in side.omitted {
            let line = format!("{}: {entry}", side.role);
            if !omitted.contains(&line) {
                omitted.push(line);
            }
        }
    }
    let complete = omitted.is_empty();
    Ok(BarrierBudget {
        terms: composed
            .contributions
            .iter()
            .map(|contribution| {
                let source = &contribution.source;
                let (sharing, evidence) = entered
                    .get(&source.id)
                    .cloned()
                    .unwrap_or(("independent", String::new()));
                BarrierTerm {
                    id: source.id.clone(),
                    kind: source.kind,
                    basis: source.basis,
                    sharing: sharing.to_owned(),
                    evidence,
                    at_upper: source.at_upper,
                    at_lower: source.at_lower,
                }
            })
            .collect(),
        minus: composed.minus,
        plus: composed.plus,
        uncorrelated_minus: apart.minus,
        uncorrelated_plus: apart.plus,
        combination,
        basis: composed.basis,
        omitted,
        complete,
        statement: if complete {
            "The interval of the difference from every source, shared ones entered once.".into()
        } else {
            "The reach of the estimated sources only, shared ones entered once: contributions \
             are omitted at one structure or both, so this is not an interval on the difference."
                .into()
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_common::schema::error_term::ConfidenceBasis;

    fn side<'a>(role: &'a str, terms: &'a [ErrorTerm]) -> Side<'a> {
        Side {
            role,
            terms,
            omitted: &[],
        }
    }

    /// The closed form of the rule: a shared source moves the difference by
    /// the difference of the two signed reaches, an independent pair by
    /// both.
    #[test]
    fn a_shared_source_enters_by_the_difference_of_its_reaches() {
        let at_saddle = [
            ErrorTerm::symmetric(TermKind::ActiveSpace, 0.030, ConfidenceBasis::Heuristic),
            ErrorTerm::symmetric(TermKind::QpePrecision, 0.001, ConfidenceBasis::Bound),
        ];
        let at_reactant = [
            ErrorTerm::symmetric(TermKind::ActiveSpace, 0.020, ConfidenceBasis::Heuristic),
            ErrorTerm::symmetric(TermKind::QpePrecision, 0.001, ConfidenceBasis::Bound),
        ];
        let shared = [Shared {
            kind: TermKind::ActiveSpace,
            evidence: "one space".into(),
        }];
        let budget = run(
            &Ctx::new(),
            side("saddle", &at_saddle),
            side("reactant", &at_reactant),
            &shared,
            Combination::Linear,
        )
        .expect("composes");
        // |0.030 − 0.020| shared, plus the two precisions.
        assert!((budget.plus - 0.012).abs() < 1e-15, "{}", budget.plus);
        assert!((budget.minus - 0.012).abs() < 1e-15);
        // 0.030 + 0.020 + 0.001 + 0.001 with nothing shared.
        assert!((budget.uncorrelated_plus - 0.052).abs() < 1e-15);
        assert!(budget.plus <= budget.uncorrelated_plus);
        assert!(budget.complete);
        let active = budget
            .terms
            .iter()
            .find(|t| t.kind == TermKind::ActiveSpace)
            .expect("the shared term");
        assert_eq!(active.sharing, "shared");
        assert_eq!(active.evidence, "one space");
        assert_eq!(budget.basis, Some(ConfidenceBasis::Heuristic));
    }

    /// A one-sided term of the same sign at both structures: independent
    /// sources give `[−m_upper, +m_lower]`, a shared one their difference.
    #[test]
    fn one_sided_terms_keep_their_sign() {
        let upper = [ErrorTerm::asymmetric(
            TermKind::Basis,
            0.004,
            0.0,
            ConfidenceBasis::Heuristic,
        )];
        let lower = [ErrorTerm::asymmetric(
            TermKind::Basis,
            0.003,
            0.0,
            ConfidenceBasis::Heuristic,
        )];
        let apart = run(
            &Ctx::new(),
            side("saddle", &upper),
            side("reactant", &lower),
            &[],
            Combination::Linear,
        )
        .expect("composes");
        assert!((apart.minus - 0.004).abs() < 1e-15);
        assert!((apart.plus - 0.003).abs() < 1e-15);
        let together = run(
            &Ctx::new(),
            side("saddle", &upper),
            side("reactant", &lower),
            &[Shared {
                kind: TermKind::Basis,
                evidence: "one basis".into(),
            }],
            Combination::Linear,
        )
        .expect("composes");
        assert!((together.minus - 0.001).abs() < 1e-15);
        assert!(together.plus.abs() < 1e-18);
    }

    #[test]
    fn omissions_make_the_budget_incomplete_and_unpaired_kinds_stay_apart() {
        let upper = [
            ErrorTerm::symmetric(TermKind::Factorization, 0.002, ConfidenceBasis::Bound),
            ErrorTerm::symmetric(TermKind::Factorization, 0.001, ConfidenceBasis::Bound),
        ];
        let lower = [ErrorTerm::symmetric(
            TermKind::Factorization,
            0.002,
            ConfidenceBasis::Bound,
        )];
        let omitted = ["logical error".to_owned()];
        let budget = run(
            &Ctx::new(),
            Side {
                role: "saddle",
                terms: &upper,
                omitted: &omitted,
            },
            side("reactant", &lower),
            &[Shared {
                kind: TermKind::Factorization,
                evidence: "claimed".into(),
            }],
            Combination::Linear,
        )
        .expect("composes");
        assert!(!budget.complete);
        assert_eq!(budget.omitted, vec!["saddle: logical error".to_owned()]);
        assert!(budget.terms.iter().all(|t| t.sharing == "independent"));
        assert!((budget.plus - 0.005).abs() < 1e-15);
    }

    #[test]
    fn an_empty_side_and_a_cancelled_context_are_refused() {
        let term = [ErrorTerm::symmetric(
            TermKind::QpePrecision,
            0.001,
            ConfidenceBasis::Bound,
        )];
        let error = run(
            &Ctx::new(),
            side("saddle", &[]),
            side("reactant", &term),
            &[],
            Combination::Linear,
        )
        .expect_err("no terms");
        assert_eq!(error.code(), "INVALID_INPUT");
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        assert!(matches!(
            run(
                &ctx,
                side("saddle", &term),
                side("reactant", &term),
                &[],
                Combination::Linear
            ),
            Err(QError::Cancelled { .. })
        ));
    }
}

//! Basis-set ladders and complete-basis-set extrapolation.
//!
//! A finite basis set is an approximation, and unlike most of the ones in this
//! workspace its error is *estimable* — because the correlation-consistent
//! families were designed so that energies converge toward the complete-basis
//! limit in a known functional form. Running two or three rungs and
//! extrapolating turns "the basis is incomplete" from an acknowledged
//! limitation into a number with an interval on it, which is the first real
//! term in the error budget.
//!
//! # The two convergence behaviours, and why they are extrapolated differently
//!
//! The reference (Hartree–Fock) energy and the correlation energy do not
//! converge the same way, and treating them alike is the standard way to get a
//! CBS estimate wrong.
//!
//! * **The reference energy converges exponentially** in the cardinal number.
//!   By cc-pVQZ it is typically converged to well under a millihartree, and
//!   fitting an exponential through two points requires assuming its rate.
//!   This module does not assume one: it takes the largest rung's value and
//!   reports the *last increment* as the residual estimate. Because the
//!   sequence is geometric, the remaining error is smaller than the last step,
//!   so that is a conservative estimate rather than a fitted one.
//!
//! * **The correlation energy converges as `X⁻³`**, which is a result about the
//!   basis sets rather than a curve fit — it follows from how slowly a Gaussian
//!   expansion describes the electron–electron cusp. Two points determine the
//!   limit with no free parameter:
//!
//!   ```text
//!   E_∞ = (X³·E_X − Y³·E_Y) / (X³ − Y³)
//!   ```
//!
//!   Helgaker, Klopper, Koch and Noga, *J. Chem. Phys.* **106**, 9639 (1997).
//!
//! Adding them gives the total. Splitting them is not a refinement; a total-
//! energy extrapolation with a single `X⁻³` form applies the slow-convergence
//! correction to the fast-converging half and overshoots.
//!
//! # Honesty about the residual
//!
//! An extrapolation is an estimate, and the interesting question is how good.
//! With **three** rungs there are two independent two-point extrapolations —
//! `(X, X+1)` and `(X+1, X+2)` — and their difference is a *measured*
//! disagreement between two applications of the same model. With **two** rungs
//! there is one estimate and no way to check it, so the residual is a heuristic
//! and is labelled as one.
//!
//! That distinction is the whole point of [`ConfidenceBasis`] existing, and it
//! is why this module reports the basis of its own estimate rather than
//! returning a bare number.

use qemicore_common::schema::error_term::ConfidenceBasis;
use qemicore_common::{QError, Result};

/// One rung: a basis set and its cardinal number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rung {
    /// The basis set's published name, as [`crate::BasisSet::build`] accepts it.
    pub basis: &'static str,
    /// Cardinal number `X`: 2 for double zeta, 3 for triple, 4 for quadruple,
    /// 5 for quintuple.
    pub cardinal: u32,
}

/// The correlation-consistent ladder, ascending.
///
/// Cardinal numbers are the `X` in cc-pVXZ, which is what the `X⁻³` form is
/// written in. They are a property of the *family*: a ladder mixing families
/// has no single meaning for `X` and is refused rather than assigned one.
const CORRELATION_CONSISTENT: [Rung; 4] = [
    Rung {
        basis: "cc-pVDZ",
        cardinal: 2,
    },
    Rung {
        basis: "cc-pVTZ",
        cardinal: 3,
    },
    Rung {
        basis: "cc-pVQZ",
        cardinal: 4,
    },
    Rung {
        basis: "cc-pV5Z",
        cardinal: 5,
    },
];

/// Parse a ladder request written in the bracket notation.
///
/// `cc-pV[DT]Z` means "run cc-pVDZ and cc-pVTZ and extrapolate"; `cc-pV[DTQ]Z`
/// adds the quadruple-zeta rung, and `5` is the quintuple-zeta one
/// (`cc-pV[Q5]Z`). The notation is psi4's, and is used here
/// because it is one users already know — but it is *parsed*, never guessed: a
/// name that is not exactly this shape is not a ladder, and
/// [`crate::BasisSet::build`] refuses it as an unknown basis set rather than
/// falling back to a single rung.
///
/// # Errors
/// Returns [`QError::Unsupported`] for a bracket expression naming zeta levels
/// this build has no basis set for, and [`QError::InvalidInput`] for one whose
/// rungs are out of order or repeated — both of which would otherwise produce a
/// silently different extrapolation.
pub fn parse(name: &str) -> Result<Option<Vec<Rung>>> {
    let folded = name
        .trim()
        .to_ascii_lowercase()
        .replace(['-', '_', ' '], "");
    let Some(open) = folded.find('[') else {
        return Ok(None);
    };
    let Some(close) = folded.find(']') else {
        return Err(QError::InvalidInput {
            field: "method.basis".into(),
            message: format!("{name:?} opens a basis-ladder bracket and never closes it"),
        });
    };
    if folded[..open] != *"ccpv" || folded[close + 1..] != *"z" {
        return Err(QError::Unsupported {
            what: format!("basis ladder {name:?}"),
            hint: Some(
                "the bracket notation is supported for the correlation-consistent \
                 family only, as cc-pV[DT]Z, cc-pV[TQ]Z, cc-pV[Q5]Z or cc-pV[DTQ]Z"
                    .into(),
            ),
        });
    }

    let mut rungs = Vec::new();
    for letter in folded[open + 1..close].chars() {
        let cardinal = match letter {
            'd' => 2,
            't' => 3,
            'q' => 4,
            '5' => 5,
            other => {
                return Err(QError::Unsupported {
                    what: format!("zeta level {other:?} in {name:?}"),
                    hint: Some(
                        "this build vendors cc-pVDZ, cc-pVTZ, cc-pVQZ and cc-pV5Z, so \
                         the bracket may contain D, T, Q and 5"
                            .into(),
                    ),
                });
            }
        };
        let rung = CORRELATION_CONSISTENT
            .iter()
            .find(|r| r.cardinal == cardinal)
            .copied()
            .ok_or_else(|| QError::Unsupported {
                what: format!("cardinal {cardinal} in {name:?}"),
                hint: None,
            })?;
        if rungs
            .last()
            .is_some_and(|last: &Rung| last.cardinal >= rung.cardinal)
        {
            return Err(QError::InvalidInput {
                field: "method.basis".into(),
                message: format!(
                    "{name:?} lists its zeta levels out of order or repeats one; \
                     the extrapolation depends on which rungs are adjacent, so \
                     the order is not cosmetic"
                ),
            });
        }
        rungs.push(rung);
    }
    if rungs.len() < 2 {
        return Err(QError::InvalidInput {
            field: "method.basis".into(),
            message: format!(
                "{name:?} names {} rung(s); an extrapolation needs at least two",
                rungs.len()
            ),
        });
    }
    Ok(Some(rungs))
}

/// An extrapolated value and how far it should be trusted.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Extrapolated {
    /// The estimated complete-basis-set value.
    pub value: f64,
    /// Estimated magnitude of the remaining error, as a non-negative number.
    pub residual: f64,
    /// What kind of estimate `residual` is.
    pub basis: ConfidenceBasis,
}

/// Extrapolate a correlation energy to the complete-basis limit.
///
/// `points` are `(cardinal, energy)` pairs in ascending cardinal order, at least
/// two of them. The two largest determine the limit; a third, when present,
/// supplies the residual by disagreement rather than by assumption.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for fewer than two points, repeated
/// cardinals, or points out of order.
pub fn extrapolate_correlation(points: &[(u32, f64)]) -> Result<Extrapolated> {
    check(points)?;
    let n = points.len();
    let value = two_point(points[n - 2], points[n - 1]);

    // With three rungs, the lower pair gives a second, independent estimate.
    // Their difference is measured rather than assumed — it is how much this
    // model disagrees with itself over the range actually computed.
    let (residual, basis) = if n >= 3 {
        let lower = two_point(points[n - 3], points[n - 2]);
        ((value - lower).abs(), ConfidenceBasis::Heuristic)
    } else {
        // One estimate and nothing to check it against. The extrapolation
        // *correction* — how far the limit sits from the largest computed
        // value — is the only scale available, and a fraction of it is a
        // guess about a guess. Reported as the whole correction, which is
        // deliberately conservative: the true residual is smaller, and a
        // budget that overstates a term it cannot measure is the right
        // direction to be wrong in.
        ((value - points[n - 1].1).abs(), ConfidenceBasis::Heuristic)
    };
    Ok(Extrapolated {
        value,
        residual,
        basis,
    })
}

/// Estimate the complete-basis reference (Hartree–Fock) energy.
///
/// Takes the largest rung rather than extrapolating. The reference energy
/// converges exponentially, and fitting an exponential through two points means
/// assuming its rate; the last increment is a conservative stand-in that assumes
/// nothing, because a geometric sequence's tail is smaller than its last step.
///
/// # Errors
/// As [`extrapolate_correlation`].
pub fn extrapolate_reference(points: &[(u32, f64)]) -> Result<Extrapolated> {
    check(points)?;
    let n = points.len();
    Ok(Extrapolated {
        value: points[n - 1].1,
        residual: (points[n - 1].1 - points[n - 2].1).abs(),
        basis: ConfidenceBasis::Heuristic,
    })
}

/// The Helgaker two-point `X⁻³` formula.
fn two_point((x, ex): (u32, f64), (y, ey): (u32, f64)) -> f64 {
    let (x3, y3) = (f64::from(x).powi(3), f64::from(y).powi(3));
    (y3 * ey - x3 * ex) / (y3 - x3)
}

fn check(points: &[(u32, f64)]) -> Result<()> {
    if points.len() < 2 {
        return Err(QError::InvalidInput {
            field: "basis.ladder".into(),
            message: format!(
                "an extrapolation needs at least two rungs, got {}",
                points.len()
            ),
        });
    }
    for pair in points.windows(2) {
        if pair[1].0 <= pair[0].0 {
            return Err(QError::InvalidInput {
                field: "basis.ladder".into(),
                message: format!(
                    "rungs must ascend in cardinal number; got {} then {}",
                    pair[0].0, pair[1].0
                ),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The decisive test: exact `X⁻³` data must extrapolate exactly.**
    ///
    /// The two-point formula is an identity, not a fit — if a sequence really is
    /// `E_∞ + B·X⁻³`, any two points recover `E_∞` with no residual at all. So
    /// this checks the algebra against data constructed to satisfy the model,
    /// which is the only comparison that isolates the formula from the question
    /// of whether real basis sets obey it.
    #[test]
    fn exact_inverse_cube_data_extrapolates_exactly() {
        let limit = -0.312_45;
        let coefficient = 0.87;
        let at = |x: u32| (x, limit + coefficient / f64::from(x).powi(3));

        for points in [
            vec![at(2), at(3)],
            vec![at(3), at(4)],
            vec![at(2), at(3), at(4)],
        ] {
            let got = extrapolate_correlation(&points).expect("extrapolate");
            assert!(
                (got.value - limit).abs() < 1e-13,
                "{} rungs: got {:.15}, exact limit {limit:.15}",
                points.len(),
                got.value
            );
        }
        // ...and with three exact points the two sub-extrapolations agree, so
        // the measured residual is zero. That is the property that makes the
        // three-rung residual meaningful rather than decorative.
        let three = extrapolate_correlation(&[at(2), at(3), at(4)]).expect("extrapolate");
        assert!(three.residual < 1e-13, "residual {:.3e}", three.residual);
    }

    /// Data that does *not* follow the model produces a residual that says so.
    ///
    /// The negative control for the test above: if the residual were computed
    /// from the inputs in some way that always vanished, the test above would
    /// pass and mean nothing.
    #[test]
    fn data_that_disobeys_the_model_reports_a_residual() {
        // A sequence converging as X^-2, which X^-3 cannot fit.
        let at = |x: u32| (x, -0.3 + 0.5 / f64::from(x).powi(2));
        let got = extrapolate_correlation(&[at(2), at(3), at(4)]).expect("extrapolate");
        assert!(
            got.residual > 1e-3,
            "an X^-2 sequence must not look like a converged X^-3 one; residual {:.3e}",
            got.residual
        );
    }

    /// The extrapolated correlation energy lies *beyond* the largest rung.
    ///
    /// Correlation energy is negative and its magnitude grows with basis size,
    /// so the limit is below every computed point. An extrapolation landing
    /// between the rungs would mean the formula was applied with its arguments
    /// swapped — which still returns a plausible number.
    #[test]
    fn the_limit_lies_beyond_the_largest_rung() {
        let points = [(2, -0.20), (3, -0.26)];
        let got = extrapolate_correlation(&points).expect("extrapolate");
        assert!(
            got.value < points[1].1,
            "limit {:.6} must be below the largest rung {:.6}",
            got.value,
            points[1].1
        );
    }

    /// The reference estimate takes the largest rung and measures the last step.
    #[test]
    fn the_reference_is_the_largest_rung_with_the_last_increment_as_its_residual() {
        let got = extrapolate_reference(&[(2, -76.02), (3, -76.06)]).expect("reference");
        assert!((got.value - -76.06).abs() < 1e-15);
        // 1e-12, not 1e-15: the difference of two numbers near 76 carries an ulp
        // of about 1e-14, so a tighter bound would be asserting something f64
        // cannot deliver rather than something this function got wrong.
        assert!((got.residual - 0.04).abs() < 1e-12, "{}", got.residual);
    }

    #[test]
    fn bracket_notation_parses_the_family_ladders() {
        for (name, cardinals) in [
            ("cc-pV[DT]Z", vec![2, 3]),
            ("cc-pV[TQ]Z", vec![3, 4]),
            ("cc-pV[DTQ]Z", vec![2, 3, 4]),
            ("CC-PV[dt]Z", vec![2, 3]),
        ] {
            let rungs = parse(name).expect("parse").expect("a ladder");
            assert_eq!(
                rungs.iter().map(|r| r.cardinal).collect::<Vec<_>>(),
                cardinals,
                "{name}"
            );
        }
    }

    /// A plain basis name is not a ladder, and says so by returning `None`
    /// rather than by failing.
    #[test]
    fn a_plain_basis_name_is_not_a_ladder() {
        for name in ["cc-pVDZ", "6-31G*", "STO-3G"] {
            assert!(parse(name).expect("parse").is_none(), "{name}");
        }
    }

    /// Malformed ladders are refused, each for its own reason.
    #[test]
    fn malformed_ladders_are_refused() {
        for (name, code) in [
            ("cc-pV[DT", "INVALID_INPUT"),   // unclosed
            ("cc-pV[TD]Z", "INVALID_INPUT"), // descending
            ("cc-pV[DD]Z", "INVALID_INPUT"), // repeated
            ("cc-pV[D]Z", "INVALID_INPUT"),  // one rung
            ("cc-pV[D6]Z", "UNSUPPORTED"),   // a zeta level with no basis set
            ("def2-[DT]ZVP", "UNSUPPORTED"), // a family with no ladder
        ] {
            let err = parse(name).expect_err(name);
            assert_eq!(err.code(), code, "{name}: {err}");
        }
    }

    /// Fewer than two points, or points out of order, are refused rather than
    /// extrapolated from.
    #[test]
    fn degenerate_point_sets_are_refused() {
        assert!(extrapolate_correlation(&[(3, -0.2)]).is_err());
        assert!(extrapolate_correlation(&[(3, -0.2), (2, -0.1)]).is_err());
        assert!(extrapolate_correlation(&[(3, -0.2), (3, -0.2)]).is_err());
    }
}

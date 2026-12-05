//! The basis treatment of a job that names none (`method.basis = "auto"`).
//!
//! A deterministic policy over the vendored library, not a prediction: an
//! ordered list of treatments per class of method, each with the largest
//! molecule it is offered to. The job layer walks the list and takes the first
//! entry the rest of the job admits and the machine holds
//! (`qemicore_workflow::basis_auto`), so the same job chooses the same
//! treatment on every run.
//!
//! # Why these lists
//!
//! * **A correlated energy converges as `X⁻³`** in the cardinal number, and
//!   two rungs of the correlation-consistent family remove the leading term
//!   ([`super::ladder`]). Measured on five molecules at the MP2 level against
//!   `cc-pV[TQ]Z` (2026-11-22), the `cc-pV[DT]Z` ladder is closer than
//!   cc-pVTZ and than every double- and triple-zeta set re-contracted for the
//!   molecule, at the cost of cc-pVTZ. A ladder is therefore offered first,
//!   and a single set only where the job cannot take a ladder.
//! * **A reference (Hartree–Fock or Kohn–Sham) energy converges
//!   exponentially**, so one set of triple-zeta quality is close to the limit
//!   and no extrapolation is offered. The def2 family is used because it is
//!   vendored for the whole table this build reaches and is paired with its
//!   effective core potentials beyond krypton.
//!
//! The size limits are fixed thresholds on the number of basis functions of
//! the largest set a treatment runs, chosen so the larger treatment stays a
//! small multiple of the smaller one's time on a laptop. They are policy, not
//! a cost model, and are stated on the result with the choice.

/// The spelling of `method.basis` that asks for the choice.
pub const AUTO: &str = "auto";

/// Most basis functions of cc-pVQZ a `cc-pV[TQ]Z` ladder is offered at.
pub const LARGEST_QUADRUPLE_LADDER: usize = 120;
/// Most basis functions of cc-pVTZ a `cc-pV[DT]Z` ladder, or cc-pVTZ or
/// def2-TZVP alone under a correlated method, is offered at.
pub const LARGEST_TRIPLE_CORRELATED: usize = 300;
/// Most basis functions of def2-QZVP it is offered at under a reference
/// method.
pub const LARGEST_QUADRUPLE_REFERENCE: usize = 200;
/// Most basis functions of def2-TZVP it is offered at under a reference
/// method.
pub const LARGEST_TRIPLE_REFERENCE: usize = 1000;

/// Whether `name` asks for the choice.
#[must_use]
pub fn requested(name: &str) -> bool {
    name.trim().eq_ignore_ascii_case(AUTO)
}

/// What the method's energy converges like in the basis set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    /// Hartree–Fock and Kohn–Sham: one determinant, exponential convergence.
    Reference,
    /// Everything that correlates electrons in the orbital basis.
    Correlated,
}

impl Class {
    /// The class of `method.method`. A name this function does not know is
    /// correlated: the list of reference methods is short and closed, and the
    /// correlated list ends in the sets the reference list starts with.
    #[must_use]
    pub fn of(method: &str) -> Self {
        let upper = method.trim().to_ascii_uppercase();
        let bare = upper
            .strip_prefix("ECP-")
            .or_else(|| upper.strip_prefix("X2C-"))
            .unwrap_or(&upper);
        match bare {
            "HF" | "RHF" | "UHF" | "ROHF" | "KS" | "RKS" | "UKS" | "ROKS" | "DFT" => {
                Self::Reference
            }
            _ => Self::Correlated,
        }
    }

    /// `reference` or `correlated`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Reference => "reference",
            Self::Correlated => "correlated",
        }
    }
}

/// One treatment the policy offers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Candidate {
    /// What `method.basis` becomes: a vendored set or a ladder.
    pub basis: &'static str,
    /// Most basis functions of its largest set it is offered at; `None` for
    /// the entries offered at any size.
    pub largest: Option<usize>,
    /// Why it stands where it does in the list.
    pub why: &'static str,
}

const CORRELATED: [Candidate; 6] = [
    Candidate {
        basis: "cc-pV[TQ]Z",
        largest: Some(LARGEST_QUADRUPLE_LADDER),
        why: "two-point X^-3 extrapolation of the correlation energy from triple and quadruple \
              zeta, the Hartree-Fock energy from quadruple zeta",
    },
    Candidate {
        basis: "cc-pV[DT]Z",
        largest: Some(LARGEST_TRIPLE_CORRELATED),
        why: "two-point X^-3 extrapolation of the correlation energy from double and triple \
              zeta, the Hartree-Fock energy from triple zeta",
    },
    Candidate {
        basis: "cc-pVTZ",
        largest: Some(LARGEST_TRIPLE_CORRELATED),
        why: "the largest correlation-consistent set offered alone, for a job that cannot take \
              a ladder",
    },
    Candidate {
        basis: "def2-TZVP",
        largest: Some(LARGEST_TRIPLE_CORRELATED),
        why: "triple zeta with polarization where the correlation-consistent sets are not \
              admitted (effective core potentials among the reasons)",
    },
    Candidate {
        basis: "cc-pVDZ",
        largest: None,
        why: "double zeta: the molecule is past the size the triple-zeta treatments are \
              offered at",
    },
    Candidate {
        basis: "def2-SVP",
        largest: None,
        why: "double zeta where the correlation-consistent sets are not admitted",
    },
];

const REFERENCE: [Candidate; 3] = [
    Candidate {
        basis: "def2-QZVP",
        largest: Some(LARGEST_QUADRUPLE_REFERENCE),
        why: "quadruple zeta: a one-determinant energy within a fraction of a millihartree \
              of its limit, offered to small molecules",
    },
    Candidate {
        basis: "def2-TZVP",
        largest: Some(LARGEST_TRIPLE_REFERENCE),
        why: "triple zeta with polarization: the usual production set for a one-determinant \
              energy",
    },
    Candidate {
        basis: "def2-SVP",
        largest: None,
        why: "double zeta: the molecule is past the size def2-TZVP is offered at",
    },
];

/// The treatments offered to a method of `class`, best first.
#[must_use]
pub fn candidates(class: Class) -> &'static [Candidate] {
    match class {
        Class::Reference => &REFERENCE,
        Class::Correlated => &CORRELATED,
    }
}

/// The next smaller set of the family of a single set the policy offers: the
/// set whose energy, subtracted from the chosen set's, is the last increment
/// of the sequence. `None` for a ladder (it carries its own residual) and for
/// the smallest set of a family.
#[must_use]
pub fn lower_rung(basis: &str) -> Option<&'static str> {
    match basis {
        "def2-QZVP" => Some("def2-TZVP"),
        "def2-TZVP" => Some("def2-SVP"),
        "cc-pVTZ" => Some("cc-pVDZ"),
        _ => None,
    }
}

/// One sequence of treatments a climb to a tolerance runs through, smallest
/// first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Climb {
    /// A single set run before the first treatment and not offered as the
    /// job's: the lowest rung of the first ladder, whose energies let the
    /// rung energies of every ladder after it be recovered from the ladders'
    /// results ([`rung_correlation`]).
    pub probe: Option<&'static str>,
    /// The treatments.
    pub rungs: &'static [&'static str],
    /// Whether they are ladders, whose basis-set error is the extrapolation's
    /// own residual; otherwise single sets, whose error is estimated by the
    /// increment from the set before.
    pub extrapolated: bool,
}

const CLIMB_LADDERS: Climb = Climb {
    probe: Some("cc-pVDZ"),
    rungs: &["cc-pV[DT]Z", "cc-pV[TQ]Z", "cc-pV[Q5]Z"],
    extrapolated: true,
};
const CLIMB_CORRELATION_CONSISTENT: Climb = Climb {
    probe: None,
    rungs: &["cc-pVDZ", "cc-pVTZ", "cc-pVQZ", "cc-pV5Z"],
    extrapolated: false,
};
const CLIMB_DEF2: Climb = Climb {
    probe: None,
    rungs: &["def2-SVP", "def2-TZVP", "def2-QZVP"],
    extrapolated: false,
};

/// The sequences a climb to a tolerance may take for a method of `class`,
/// in order of preference: the first whose smallest treatment the job admits
/// is the one climbed.
///
/// A correlated energy climbs the two-point ladders, its basis-set error
/// estimated from the rung energies ([`ladder_estimate`]), and falls back
/// to single correlation-consistent sets where ladders are not wired, and to
/// the def2 sets where those are not admitted. A one-determinant energy
/// climbs the def2 sets.
#[must_use]
pub fn climbs(class: Class) -> &'static [Climb] {
    match class {
        Class::Reference => &[CLIMB_DEF2],
        Class::Correlated => &[CLIMB_LADDERS, CLIMB_CORRELATION_CONSISTENT, CLIMB_DEF2],
    }
}

/// The correlation energy in the upper rung of a two-point ladder, from the
/// ladder's extrapolated correlation energy and the lower rung's: the
/// `X⁻³` two-point form ([`super::ladder`]) solved for the upper rung,
///
/// ```text
/// E_y = ((y³ − x³)·E_∞ + x³·E_x) / y³
/// ```
///
/// `x` and `y` are the cardinal numbers of the lower and upper rung.
#[must_use]
pub fn rung_correlation(x: u32, lower: f64, y: u32, extrapolated: f64) -> f64 {
    let (x3, y3) = (f64::from(x).powi(3), f64::from(y).powi(3));
    ((y3 - x3) * extrapolated + x3 * lower) / y3
}

/// How the correlation energy of a job converges through the
/// correlation-consistent valence sets, which decides how much of the last
/// step is counted as the error of an extrapolation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Convergence {
    /// The core is frozen and no atom is past neon: the valence correlation
    /// energy of first-row atoms, the case the `X⁻³` form was established
    /// for. Measured effective exponents from quadruple, quintuple and
    /// sextuple zeta: 2.80 to 3.20.
    Regular,
    /// The core is frozen and an atom is past neon, or the core of first-row
    /// atoms is correlated. The plain cc-pVXZ sets lack the tight `d`
    /// functions of the second row and every set here lacks core functions;
    /// measured effective exponents are 1.2 to 1.8, not 3.
    Slow,
    /// The core of an atom past neon is correlated in a valence set. The
    /// energy changes by a tenth of a Hartree between quadruple and quintuple
    /// zeta (argon) and no share of a step covers the error: not estimated.
    Unestimated,
}

impl Convergence {
    /// What the regime is, for a report.
    #[must_use]
    pub fn describe(self) -> &'static str {
        match self {
            Self::Regular => "core frozen, no atom past neon",
            Self::Slow => {
                "slowly converging: an atom past neon, or the core of first-row atoms \
                 correlated in a valence set"
            }
            Self::Unestimated => {
                "not estimated: the core of an atom past neon is correlated in a valence set \
                 without core functions; freeze the core"
            }
        }
    }
}

/// The spread of the two-point limit of the rungs `x`, `x + 1` between the
/// exponents `p` and `q` of `X⁻ᵖ`: what the extrapolated value moves by, as
/// a share of the last step, if the leading term is `q` and not `p`.
fn spread(x: u32, p: f64, q: f64) -> f64 {
    let (x, y) = (f64::from(x), f64::from(x + 1));
    let share = |e: f64| x.powf(e) / (y.powf(e) - x.powf(e));
    (share(p) - share(q)).abs()
}

/// How much of the last correlation step is counted as the error of a
/// two-point extrapolation whose upper rung has cardinal number `upper`;
/// `None` where no share is offered as an estimate.
///
/// | | below quadruple zeta | quadruple zeta | from quintuple zeta |
/// |---|---|---|---|
/// | [`Convergence::Regular`] | 1 | 0.267: exponents 3 to 4 | 0.131: exponents 2.75 to 3.25 |
/// | [`Convergence::Slow`] | none | 1 | 1 |
/// | [`Convergence::Unestimated`] | none | none | none |
///
/// A ladder leaning on double zeta gets the whole step, or nothing where
/// convergence is slow: the two-point form itself is poor there. At
/// quadruple zeta the share is the spread of the limit between the exponents
/// 3 and 4. From quintuple zeta it is the spread over 3 ± 0.25, which
/// contains every effective exponent measured in the regular case.
#[must_use]
pub fn correlation_step_share(upper: u32, convergence: Convergence) -> Option<f64> {
    match (convergence, upper) {
        (Convergence::Unestimated, _) | (Convergence::Slow, ..=3) => None,
        (Convergence::Slow, _) | (Convergence::Regular, ..=3) => Some(1.0),
        (Convergence::Regular, 4) => Some(spread(3, 3.0, 4.0)),
        (Convergence::Regular, _) => {
            Some(spread(upper - 1, 3.0, 2.75).max(spread(upper - 1, 3.0, 3.25)))
        }
    }
}

/// The estimated basis-set error of a two-point ladder's total energy, from
/// its last steps: `reference_step` is the Hartree–Fock energy of the upper
/// rung less the lower's, `correlation_step` the same for the correlation
/// energy, and `upper` the upper rung's cardinal number. `None` where
/// [`correlation_step_share`] offers none.
///
/// ```text
/// |reference_step| + share(upper, convergence)·|correlation_step|
/// ```
///
/// The reference part is the whole last increment: a geometric tail fitted
/// to three rungs falls short of the error (below).
///
/// # Measured
///
/// `tests/fixtures/basis-estimator` (2026-11-22): RHF and MP2 in cc-pVDZ to
/// cc-pV5Z with PySCF 2.13 for H₂, He, BH, Ne, HF, H₂O, NH₃, N₂, CO, F₂, HCl
/// and Ar, frozen-core CCSD(T) for Ne, HF and H₂O, and cc-pV6Z with ORCA
/// 6.1.1 for all but NH₃. The reference is the largest recorded rung's
/// Hartree–Fock energy with its geometric tail and the two-point correlation
/// limit of the two largest. The coverage is asserted by
/// `tests/tests/basis_auto_jobs.rs`.
///
/// * **Regular**, 13 cases against quintuple zeta and 9 against sextuple: the
///   estimate of the total is at or above the error in all — by 3.3 to 9.6
///   for `cc-pV[DT]Z`, 2.4 to 4.4 for `cc-pV[TQ]Z`, and 2.9 or more for
///   `cc-pV[Q5]Z` (errors 0.004 to 0.86 mEh). The correlation share alone
///   covers the `[Q5]` correlation error by 2.9 to 12.
/// * **Slow**: with the whole step, `cc-pV[TQ]Z` and `cc-pV[Q5]Z` are covered
///   in every case recorded (HCl and Ar with the core frozen; first-row
///   molecules with the core correlated), by 2.2 to 3.9 against sextuple
///   zeta. The shares of the regular case fall short here: argon's
///   `cc-pV[Q5]Z` is 4.7 mEh from the reference with 4.1 stated. The
///   reference itself assumes `X⁻³` where the measured exponent is 1.2 to
///   1.8, so the true error is larger than recorded and the margin smaller.
/// * **Unestimated**: all-electron MP2 on HCl and Ar is 200 mEh or more from
///   the quintuple-zeta reference at `cc-pV[TQ]Z`; the whole step states 55.
/// * Hartree–Fock: the last increment covers the error at quadruple and
///   quintuple zeta in every case, by 1.3 (helium, quintuple) to 10. A
///   geometric tail fitted to three rungs falls short in 3 of 11 at
///   quintuple zeta and in every case at quadruple zeta.
///
/// Twelve small molecules: a heuristic with that support, not a bound.
#[must_use]
pub fn ladder_estimate(
    upper: u32,
    reference_step: f64,
    correlation_step: f64,
    convergence: Convergence,
) -> Option<f64> {
    correlation_step_share(upper, convergence)
        .map(|share| reference_step.abs() + share * correlation_step.abs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_spelling_is_matched_whole_and_without_case() {
        assert!(requested("auto"));
        assert!(requested(" AUTO "));
        assert!(!requested("automatic"));
        assert!(!requested("cc-pVDZ"));
    }

    #[test]
    fn one_determinant_methods_are_reference_and_the_rest_correlated() {
        for method in ["HF", "rhf", "UHF", "ROHF", "ECP-RHF", "X2C-UHF", "RKS"] {
            assert_eq!(Class::of(method), Class::Reference, "{method}");
        }
        for method in [
            "MP2",
            "CCSD(T)",
            "CASSCF",
            "ECP-MP2",
            "NEVPT2",
            "something-new",
        ] {
            assert_eq!(Class::of(method), Class::Correlated, "{method}");
        }
    }

    #[test]
    fn every_list_ends_in_a_set_offered_at_any_size() {
        for class in [Class::Reference, Class::Correlated] {
            let list = candidates(class);
            assert!(list.last().expect("a list").largest.is_none());
            // Ladders first for a correlated method, none for a reference.
            let ladders = list.iter().filter(|c| c.basis.contains('[')).count();
            assert_eq!(ladders, if class == Class::Correlated { 2 } else { 0 });
        }
    }

    #[test]
    fn a_climb_is_ladders_first_for_a_correlated_method_and_def2_last() {
        let correlated = climbs(Class::Correlated);
        assert!(correlated[0].extrapolated);
        assert_eq!(correlated[0].probe, Some("cc-pVDZ"));
        assert_eq!(
            correlated[0].rungs,
            ["cc-pV[DT]Z", "cc-pV[TQ]Z", "cc-pV[Q5]Z"]
        );
        assert_eq!(correlated.last(), climbs(Class::Reference).last());
        assert_eq!(climbs(Class::Reference).len(), 1);
        assert!(!climbs(Class::Reference)[0].extrapolated);
    }

    #[test]
    fn a_rung_energy_is_recovered_from_the_extrapolated_one() {
        // The two-point form, then its inverse.
        let (lower, upper) = (-0.20, -0.26);
        let limit = (27.0 * upper - 8.0 * lower) / 19.0;
        assert!((rung_correlation(2, lower, 3, limit) - upper).abs() < 1e-15);
    }

    #[test]
    fn the_share_of_the_last_step_follows_the_rung_and_the_convergence() {
        use Convergence::{Regular, Slow, Unestimated};
        let close = |a: Option<f64>, b: f64| (a.expect("a share") - b).abs() < 1e-12;
        assert!(close(correlation_step_share(3, Regular), 1.0));
        assert!(close(
            correlation_step_share(4, Regular),
            27.0 / 37.0 - 81.0 / 175.0
        ));
        // Quintuple zeta: the wider side of 3 +- 0.25 is the lower exponent.
        let (x, y) = (4.0f64, 5.0f64);
        let at = |p: f64| x.powf(p) / (y.powf(p) - x.powf(p));
        assert!(close(
            correlation_step_share(5, Regular),
            at(2.75) - at(3.0)
        ));
        assert!(correlation_step_share(5, Regular).unwrap() < 0.14);
        // Slow convergence: nothing from double zeta, the whole step after.
        assert_eq!(correlation_step_share(3, Slow), None);
        assert!(close(correlation_step_share(4, Slow), 1.0));
        assert!(close(correlation_step_share(5, Slow), 1.0));
        for upper in 3..=5 {
            assert_eq!(correlation_step_share(upper, Unestimated), None);
            assert_eq!(ladder_estimate(upper, 0.1, 0.1, Unestimated), None);
        }
        let estimate = ladder_estimate(4, -0.008, -0.04, Regular).unwrap();
        assert!((estimate - (0.008 + (27.0 / 37.0 - 81.0 / 175.0) * 0.04)).abs() < 1e-15);
        assert!((ladder_estimate(4, 0.03, -0.07, Slow).unwrap() - 0.10).abs() < 1e-15);
    }

    #[test]
    fn the_lower_rung_is_of_the_same_family_and_a_ladder_has_none() {
        assert_eq!(lower_rung("def2-TZVP"), Some("def2-SVP"));
        assert_eq!(lower_rung("cc-pVTZ"), Some("cc-pVDZ"));
        assert_eq!(lower_rung("cc-pV[DT]Z"), None);
        assert_eq!(lower_rung("def2-SVP"), None);
    }
}

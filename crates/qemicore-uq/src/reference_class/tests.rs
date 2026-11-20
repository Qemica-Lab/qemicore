use std::collections::BTreeSet;

use qemicore_common::ctx::Ctx;
use qemicore_common::error::{Severity, Warning};
use qemicore_common::schema::result::{CorrelationInfo, RunInfo, StabilityDiagnostics};

use super::*;
use crate::calibration::classed::{
    ClassBundle, ClassRecord, Evidence, PARTITION, Provenance, SubstrateMultiplicity,
};
use crate::calibration::split::{Plan, Unit};
use crate::estimator::ResidualUnits;
use crate::{Calibration, ErrorModel};

/// The engine's thresholds, written here as the literals its warnings use.
const ENGINE: Thresholds = Thresholds {
    stability: 1e-6,
    spin_excess: 0.1,
    small_gap: 0.1,
};

const STABLE: Stability = Stability::Analysed {
    converged: true,
    lowest_eigenvalue: Some(0.25),
};
const PURE: Spin = Spin::NotReported;
const WIDE: Gap = Gap::Smallest { denominator: 0.9 };

fn class_of(stability: Stability, spin: Spin, mp2: Gap) -> Verdict {
    classify(
        &Diagnostics {
            stability,
            spin,
            mp2,
        },
        &ENGINE,
    )
    .unwrap()
}

#[test]
#[allow(clippy::too_many_lines)] // One table: every option beside the flag it must raise.
fn the_rule_is_the_three_warning_predicates_over_every_combination() {
    // Each option carries, as a literal decided here by hand, whether the
    // engine's warning predicate holds for it: `lowest < -1e-6`,
    // `<S^2> - exact > 0.1`, `denominator < 0.1`.
    let stabilities = [
        (Stability::NotRun, false, false),
        (STABLE, false, true),
        (
            Stability::Analysed {
                converged: true,
                lowest_eigenvalue: None,
            },
            false,
            true,
        ),
        (
            Stability::Analysed {
                converged: true,
                lowest_eigenvalue: Some(-0.6),
            },
            true,
            true,
        ),
        (
            Stability::Analysed {
                converged: false,
                lowest_eigenvalue: Some(0.02),
            },
            false,
            false,
        ),
        (
            Stability::Analysed {
                converged: false,
                lowest_eigenvalue: None,
            },
            false,
            false,
        ),
        (
            Stability::Analysed {
                converged: false,
                lowest_eigenvalue: Some(-3e-4),
            },
            true,
            false,
        ),
    ];
    let spins = [
        (Spin::NotReported, false),
        (
            Spin::Measured {
                s_squared: 0.7531,
                exact: 0.75,
            },
            false,
        ),
        (
            Spin::Measured {
                s_squared: 2.0,
                exact: 2.0,
            },
            false,
        ),
        (
            Spin::Measured {
                s_squared: 1.02,
                exact: 0.75,
            },
            true,
        ),
        // Below the pure-state value: an excess that is negative is no excess.
        (
            Spin::Measured {
                s_squared: 0.5,
                exact: 0.75,
            },
            false,
        ),
    ];
    let gaps = [
        (Gap::NotRun, false),
        (Gap::NoPairs, false),
        (Gap::Smallest { denominator: 0.9 }, false),
        (Gap::Smallest { denominator: 0.03 }, true),
        (Gap::Smallest { denominator: -0.2 }, true),
    ];
    let mut seen = BTreeSet::new();
    for (stability, unstable, established) in stabilities {
        for (spin, contaminated) in spins {
            for (mp2, small) in gaps {
                let verdict = class_of(stability, spin, mp2);
                let mut flags = Vec::new();
                if unstable {
                    flags.push(Reason::ScfUnstable);
                }
                if contaminated {
                    flags.push(Reason::SpinContamination);
                }
                if small {
                    flags.push(Reason::Mp2SmallGap);
                }
                let expected = if !flags.is_empty() {
                    Class::Flagged
                } else if established {
                    Class::Clean
                } else {
                    Class::Undiagnosed
                };
                assert_eq!(verdict.class, expected, "{stability:?} {spin:?} {mp2:?}");
                match expected {
                    Class::Flagged => assert_eq!(verdict.reasons, flags),
                    Class::Clean => assert!(verdict.reasons.is_empty()),
                    Class::Undiagnosed => {
                        let why = if stability == Stability::NotRun {
                            Reason::StabilityNotRun
                        } else {
                            Reason::StabilityUnconverged
                        };
                        assert_eq!(verdict.reasons, [why]);
                    }
                }
                // An undiagnosed reference is never counted with the clean.
                assert_eq!(
                    Population::of(verdict.class) == Population::Clean,
                    expected == Class::Clean
                );
                seen.insert(verdict.class);
            }
        }
    }
    assert_eq!(seen.len(), 3);
    // The flags name the warnings whose predicates they repeat.
    assert_eq!(Reason::ScfUnstable.warning(), Some("SCF_UNSTABLE"));
    assert_eq!(
        Reason::SpinContamination.warning(),
        Some("SPIN_CONTAMINATION")
    );
    assert_eq!(Reason::Mp2SmallGap.warning(), Some("MP2_SMALL_GAP"));
    assert_eq!(Reason::StabilityNotRun.warning(), None);
    assert_eq!(Reason::StabilityUnconverged.warning(), None);
}

#[test]
fn a_value_exactly_at_its_threshold_is_not_flagged_and_the_next_float_is() {
    let lowest = |value: f64| Stability::Analysed {
        converged: true,
        lowest_eigenvalue: Some(value),
    };
    // Stability: unstable strictly below minus the threshold.
    assert_eq!(class_of(lowest(-1e-6), PURE, WIDE).class, Class::Clean);
    assert_eq!(
        class_of(lowest((-1e-6_f64).next_down()), PURE, WIDE).reasons,
        [Reason::ScfUnstable]
    );
    assert_eq!(class_of(lowest(0.0), PURE, WIDE).class, Class::Clean);
    // Spin: contaminated strictly above the threshold. With a pure-state
    // value of zero the excess is the determinant's <S^2> itself, exactly.
    let excess = |s_squared: f64| Spin::Measured {
        s_squared,
        exact: 0.0,
    };
    assert_eq!(class_of(STABLE, excess(0.1), WIDE).class, Class::Clean);
    assert_eq!(
        class_of(STABLE, excess(0.1_f64.next_up()), WIDE).reasons,
        [Reason::SpinContamination]
    );
    // The comparison is of the difference as the warning forms it, not of the
    // two values separately: 2.1 - 2.0 is 0.10000000000000009 in binary, above
    // 0.1, while 2.0 + 0.1 rounds to 2.1 itself and 2.1 is not above that.
    let triplet = Spin::Measured {
        s_squared: 2.1,
        exact: 2.0,
    };
    assert_eq!(
        class_of(STABLE, triplet, WIDE).reasons,
        [Reason::SpinContamination]
    );
    // Gap: small strictly below the threshold.
    let gap = |denominator: f64| Gap::Smallest { denominator };
    assert_eq!(class_of(STABLE, PURE, gap(0.1)).class, Class::Clean);
    assert_eq!(
        class_of(STABLE, PURE, gap(0.1_f64.next_down())).reasons,
        [Reason::Mp2SmallGap]
    );
    // Other thresholds, other verdicts: nothing is compiled in.
    let loose = Thresholds {
        stability: 1.0,
        spin_excess: 5.0,
        small_gap: 0.01,
    };
    let flagged_by_engine = Diagnostics {
        stability: lowest(-0.6),
        spin: Spin::Measured {
            s_squared: 1.02,
            exact: 0.75,
        },
        mp2: gap(0.03),
    };
    assert_eq!(
        classify(&flagged_by_engine, &ENGINE).unwrap().reasons.len(),
        3
    );
    assert_eq!(
        classify(&flagged_by_engine, &loose).unwrap().class,
        Class::Clean
    );
}

#[test]
fn thresholds_and_diagnostics_that_are_not_numbers_are_refused() {
    let fine = Diagnostics {
        stability: STABLE,
        spin: PURE,
        mp2: WIDE,
    };
    for bad in [0.0, -1e-6, f64::NAN, f64::INFINITY] {
        for index in 0..3 {
            let mut thresholds = ENGINE;
            match index {
                0 => thresholds.stability = bad,
                1 => thresholds.spin_excess = bad,
                _ => thresholds.small_gap = bad,
            }
            let error = classify(&fine, &thresholds).unwrap_err();
            assert_eq!(error.code(), "INVALID_INPUT");
            assert!(error.to_string().contains("finite and positive"), "{error}");
        }
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let cases = [
            Diagnostics {
                stability: Stability::Analysed {
                    converged: true,
                    lowest_eigenvalue: Some(bad),
                },
                ..fine
            },
            Diagnostics {
                spin: Spin::Measured {
                    s_squared: bad,
                    exact: 0.75,
                },
                ..fine
            },
            Diagnostics {
                spin: Spin::Measured {
                    s_squared: 0.75,
                    exact: bad,
                },
                ..fine
            },
            Diagnostics {
                mp2: Gap::Smallest { denominator: bad },
                ..fine
            },
        ];
        for case in cases {
            let error = classify(&case, &ENGINE).unwrap_err();
            assert!(error.to_string().contains("is not finite"), "{error}");
        }
    }
    assert!(SpeciesRecord::new(f64::NAN, fine, &ENGINE).is_err());
}

/// A converged closed-shell result with no stability block and no
/// correlation, as the result schema carries one.
fn result() -> CalcResult {
    let mut result = CalcResult::failed(
        RunInfo {
            id: "abc123".into(),
            cached: false,
            version: "0.0.0".into(),
            numerical_convention: None,
            engine: "native-md".into(),
            wall_seconds: 0.0,
            determinism: "strong".into(),
            memory_limit_bytes: 0,
            intent: None,
            experiment: None,
            distributed: None,
            files: Vec::new(),
        },
        "H2".into(),
        QError::InvalidInput {
            field: "placeholder".into(),
            message: "removed below".into(),
        },
    );
    result.error = None;
    result.diag.converged = true;
    result
}

fn analysed(converged: bool, lowest_eigenvalue: Option<f64>) -> StabilityDiagnostics {
    StabilityDiagnostics {
        converged,
        lowest_eigenvalue,
        lowest_class: "spin".into(),
        threshold: 1e-6,
        follows: 0,
        search: None,
    }
}

fn correlated(smallest_denominator: f64) -> CorrelationInfo {
    CorrelationInfo {
        frozen_core: 0,
        same_spin: -0.01,
        opposite_spin: -0.03,
        smallest_denominator,
        no_pairs: false,
        fno: None,
        f12: None,
        variant: None,
        double_hybrid: None,
    }
}

#[test]
fn diagnostics_are_read_off_a_result_and_the_no_pairs_sentinel_is_not_a_gap() {
    // Nothing analysed, nothing correlated: undiagnosed, never clean.
    let bare = Diagnostics::from_result(&result()).unwrap();
    assert_eq!(
        bare,
        Diagnostics {
            stability: Stability::NotRun,
            spin: Spin::NotReported,
            mp2: Gap::NotRun,
        }
    );
    assert_eq!(classify(&bare, &ENGINE).unwrap().class, Class::Undiagnosed);

    let mut full = result();
    full.diag.stability = Some(analysed(true, Some(0.31)));
    full.diag.s_squared = Some(0.7531);
    full.diag.s_squared_exact = Some(0.75);
    full.correlation = Some(correlated(0.62));
    let read = Diagnostics::from_result(&full).unwrap();
    assert_eq!(
        read,
        Diagnostics {
            stability: Stability::Analysed {
                converged: true,
                lowest_eigenvalue: Some(0.31),
            },
            spin: Spin::Measured {
                s_squared: 0.7531,
                exact: 0.75,
            },
            mp2: Gap::Smallest { denominator: 0.62 },
        }
    );
    assert_eq!(classify(&read, &ENGINE).unwrap().class, Class::Clean);

    // MP2 over no pair writes a denominator of exactly zero. Read as a gap it
    // would be below any threshold; it is no gap at all.
    let mut no_pairs = full.clone();
    no_pairs.correlation = Some(correlated(0.0));
    let read = Diagnostics::from_result(&no_pairs).unwrap();
    assert_eq!(read.mp2, Gap::NoPairs);
    assert_eq!(classify(&read, &ENGINE).unwrap().class, Class::Clean);
    // One electron: the block carries the denominator of a term that is
    // identically zero, below the threshold here, and the marker that says
    // no pair was there. The marker is read, not the number; without it the
    // same number is a small gap.
    let mut lone = full.clone();
    lone.correlation = Some(CorrelationInfo {
        no_pairs: true,
        ..correlated(0.088)
    });
    let read = Diagnostics::from_result(&lone).unwrap();
    assert_eq!(read.mp2, Gap::NoPairs);
    assert_eq!(classify(&read, &ENGINE).unwrap().class, Class::Clean);
    lone.correlation = Some(correlated(0.088));
    let read = Diagnostics::from_result(&lone).unwrap();
    assert_eq!(read.mp2, Gap::Smallest { denominator: 0.088 });
    assert_eq!(classify(&read, &ENGINE).unwrap().class, Class::Flagged);
    // A real denominator below the threshold is one, however small.
    let mut near = full.clone();
    near.correlation = Some(correlated(f64::MIN_POSITIVE));
    let read = Diagnostics::from_result(&near).unwrap();
    assert_eq!(
        classify(&read, &ENGINE).unwrap().reasons,
        [Reason::Mp2SmallGap]
    );

    // A full orbital space has no eigenvalue: analysed, and not unstable.
    let mut full_space = full.clone();
    full_space.diag.stability = Some(analysed(true, None));
    let read = Diagnostics::from_result(&full_space).unwrap();
    assert_eq!(classify(&read, &ENGINE).unwrap().class, Class::Clean);
    // An unconverged analysis that found nothing shows nothing.
    let mut unconverged = full.clone();
    unconverged.diag.stability = Some(analysed(false, Some(0.31)));
    let read = Diagnostics::from_result(&unconverged).unwrap();
    assert_eq!(
        classify(&read, &ENGINE).unwrap().reasons,
        [Reason::StabilityUnconverged]
    );
}

#[test]
fn a_result_with_nothing_to_classify_is_refused() {
    let mut failed = result();
    failed.error = Some(QError::InvalidInput {
        field: "mol".into(),
        message: "no".into(),
    });
    let error = Diagnostics::from_result(&failed).unwrap_err();
    assert!(error.to_string().contains("failed job"), "{error}");
    let mut unconverged = result();
    unconverged.diag.converged = false;
    let error = Diagnostics::from_result(&unconverged).unwrap_err();
    assert!(error.to_string().contains("did not converge"), "{error}");
    for (actual, exact) in [(Some(0.76), None), (None, Some(0.75))] {
        let mut half = result();
        half.diag.s_squared = actual;
        half.diag.s_squared_exact = exact;
        let error = Diagnostics::from_result(&half).unwrap_err();
        assert!(error.to_string().contains("without the other"), "{error}");
    }
    let mut infinite = result();
    infinite.correlation = Some(correlated(f64::INFINITY));
    assert!(Diagnostics::from_result(&infinite).is_err());
    let mut wild = result();
    wild.diag.stability = Some(analysed(true, Some(f64::NAN)));
    assert!(Diagnostics::from_result(&wild).is_err());
}

/// **The instability warning and the stability block are one analysis or the
/// result is not read.** The engine writes both from one report under one
/// threshold; a result with the warning and no block (one stored before the
/// block existed, or written by a path that does not fill it) would otherwise
/// read as "stability not run" beside a warning that says it ran and found a
/// saddle point. The expected side of each case is the engine's predicate,
/// written out here: warned exactly when the eigenvalue is below minus the
/// block's own threshold.
#[test]
fn a_result_whose_instability_warning_and_stability_block_disagree_is_refused() {
    let warned = |mut result: CalcResult, code: &str| {
        result.warnings.push(Warning {
            code: code.into(),
            severity: Severity::Warning,
            stage: "scf".into(),
            message: "a saddle point".into(),
        });
        result
    };
    let with = |lowest: Option<f64>, threshold: f64| {
        let mut result = result();
        result.diag.stability = Some(StabilityDiagnostics {
            threshold,
            ..analysed(true, lowest)
        });
        result
    };
    // Lowest eigenvalue, the block's threshold, and whether the engine warns.
    let below = -f64::from_bits(1e-6_f64.to_bits() + 1);
    for (lowest, threshold, unstable) in [
        (Some(-0.02), 1e-6, true),
        (Some(below), 1e-6, true),
        (Some(-1e-6), 1e-6, false),
        (Some(0.31), 1e-6, false),
        (Some(-1e-4), 1e-3, false),
        (Some(-1e-4), 1e-5, true),
        (None, 1e-6, false),
    ] {
        let (agreeing, disagreeing) = if unstable {
            (
                warned(with(lowest, threshold), "SCF_UNSTABLE"),
                with(lowest, threshold),
            )
        } else {
            (
                with(lowest, threshold),
                warned(with(lowest, threshold), "SCF_UNSTABLE"),
            )
        };
        let read = Diagnostics::from_result(&agreeing).unwrap();
        assert_eq!(
            read.stability,
            Stability::Analysed {
                converged: true,
                lowest_eigenvalue: lowest,
            }
        );
        let error = Diagnostics::from_result(&disagreeing)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("were not written from one analysis"),
            "{lowest:?} under {threshold:e}: {error}"
        );
        assert!(
            error.contains(if unstable { "does not warn" } else { "warns" }),
            "{error}"
        );
    }
    // The warning with no block at all: an analysis ran and this result does
    // not record it, so it is not "not run".
    let error = Diagnostics::from_result(&warned(result(), "SCF_UNSTABLE"))
        .unwrap_err()
        .to_string();
    assert!(error.contains("its stability block is absent"), "{error}");
    // No block and no such warning is a result whose analysis did not run, or
    // one that cannot say: undiagnosed either way. Other warnings decide
    // nothing here.
    for other in [None, Some("SCF_FOLLOWED_INSTABILITY")] {
        let quiet = other.map_or_else(result, |code| warned(result(), code));
        let read = Diagnostics::from_result(&quiet).unwrap();
        assert_eq!(read.stability, Stability::NotRun);
        assert_eq!(
            classify(&read, &ENGINE).unwrap().reasons,
            [Reason::StabilityNotRun]
        );
    }
}

/// How a synthetic substrate's reference comes out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Clean,
    Unstable,
    Contaminated,
    SmallGap,
    NotAnalysed,
    Unconverged,
}

impl Kind {
    fn diagnostics(self) -> Diagnostics {
        let mut diagnostics = Diagnostics {
            stability: STABLE,
            spin: Spin::Measured {
                s_squared: 0.76,
                exact: 0.75,
            },
            mp2: WIDE,
        };
        match self {
            Self::Clean => diagnostics.spin = PURE,
            Self::Unstable => {
                diagnostics.stability = Stability::Analysed {
                    converged: true,
                    lowest_eigenvalue: Some(-0.05),
                }
            }
            Self::Contaminated => {
                diagnostics.spin = Spin::Measured {
                    s_squared: 1.1,
                    exact: 0.75,
                }
            }
            Self::SmallGap => diagnostics.mp2 = Gap::Smallest { denominator: 0.04 },
            Self::NotAnalysed => diagnostics.stability = Stability::NotRun,
            Self::Unconverged => {
                diagnostics.stability = Stability::Analysed {
                    converged: false,
                    lowest_eigenvalue: Some(0.2),
                }
            }
        }
        diagnostics
    }

    /// The class, written here and not derived.
    fn class(self) -> Class {
        match self {
            Self::Clean => Class::Clean,
            Self::Unstable | Self::Contaminated | Self::SmallGap => Class::Flagged,
            Self::NotAnalysed | Self::Unconverged => Class::Undiagnosed,
        }
    }
}

/// One synthetic substrate: name, how its reference comes out, formula,
/// residual.
type Row = (&'static str, Kind, &'static str, f64);

fn provenance() -> Provenance {
    Provenance {
        population: "synthetic".into(),
        population_file: "synthetic.json".into(),
        population_blake3: "0".repeat(64),
        command: "none".into(),
        note: "Synthetic, not chemical validation".into(),
    }
}

const FILE: &str = "synthetic-calibration.json";

struct Fixture {
    source: Calibration,
    rule: NativeReferenceFlags,
    members: Vec<Member>,
}

/// A one-model calibration over `rows`, the rule over their diagnostics and a
/// reference species that is nobody's substrate, and the member of each.
fn synthetic(rows: &[Row], summary: f64) -> Fixture {
    let names: Vec<String> = rows.iter().map(|row| format!("obs {}", row.0)).collect();
    let model = ErrorModel::fit(
        "MP2",
        "test",
        "exact fixture",
        "energy",
        rows.iter().map(|row| row.3).collect(),
        summary,
    )
    .unwrap();
    let source = Calibration {
        schema: crate::calibration::SCHEMA.into(),
        engine: "native-test".into(),
        reference: "exact fixture".into(),
        reference_note: "Synthetic, not chemical validation".into(),
        reactions: names.clone(),
        models: BTreeMap::from([(Calibration::key("MP2", "test"), model)]),
    };
    let mut measured: Vec<(String, f64, Diagnostics)> = rows
        .iter()
        .enumerate()
        .map(|(index, row)| (row.0.to_owned(), -1.0 - index as f64, row.1.diagnostics()))
        .collect();
    // An atom: unstable, recorded, and the substrate of nothing.
    measured.push(("atom".into(), -0.5, Kind::Unstable.diagnostics()));
    let rule = NativeReferenceFlags::new(ENGINE, measured).unwrap();
    let members = rows
        .iter()
        .zip(&names)
        .map(|(row, name)| rule.member(name, row.0, row.2).unwrap())
        .collect();
    Fixture {
        source,
        rule,
        members,
    }
}

fn build(ctx: &Ctx, fixture: &Fixture, coverage: f64) -> Result<ReferenceBundle> {
    ReferenceBundle::build_under(
        ctx,
        fixture.rule.clone(),
        &Request {
            coverage,
            provenance: &provenance(),
            inputs: &[Input {
                source: &fixture.source,
                source_file: FILE,
                units: ResidualUnits::Hartree,
                members: &fixture.members,
            }],
        },
    )
}

fn replay(ctx: &Ctx, json: &str, source: &Calibration) -> Result<ReferenceBundle> {
    ReferenceBundle::from_json(ctx, json, &[(FILE, source)])
}

fn plan_of(bundle: &ReferenceBundle, class: Population) -> Plan {
    match &bundle.quantities()["energy"].classes[&class] {
        ClassRecord::Supported { plan, .. } => plan.clone(),
        ClassRecord::Unsupported { reason, .. } => {
            panic!("{} unsupported: {reason}", class.label())
        }
    }
}

/// Seven clean substrates over six formulas and six that are not, over five,
/// every way of not being clean among them, with an isomer pair on each side
/// and formulas whose bytewise order is not reading order.
const MIXED: &[Row] = &[
    ("c-a", Kind::Clean, "C2H6", 1.0),
    ("c-b", Kind::Clean, "C10H8", -2.0),
    ("n-a", Kind::Contaminated, "N1O1", 30.0),
    ("c-c", Kind::Clean, "c1", 3.0),
    ("c-d", Kind::Clean, "C2H6O1", 4.0),
    ("c-e", Kind::Clean, "C2H6O1", -9.0),
    ("n-b", Kind::Unstable, "O2", -40.0),
    ("c-f", Kind::Clean, "B1H3", 6.0),
    ("n-c", Kind::SmallGap, "C1H3", 50.0),
    ("c-g", Kind::Clean, "H2O1", 0.5),
    ("n-d", Kind::NotAnalysed, "H1O1", 10.0),
    ("n-e", Kind::Unconverged, "N1", 20.0),
    ("n-f", Kind::Contaminated, "H1O1", -60.0),
];

/// What a population's model must be, by arithmetic done here on the rows:
/// sort the distinct formulas bytewise, deal them training, calibration,
/// calibration, calibration, validation by position modulo five, take the
/// median of the training residuals, one largest absolute deviation per
/// calibration formula, and the `rank`-th smallest of those.
struct Independent {
    training: Vec<String>,
    calibration: Vec<String>,
    validation: Vec<String>,
    median: f64,
    half_width: f64,
    groups: usize,
    covered: usize,
    validation_groups: usize,
    covered_groups: usize,
}

fn independent(
    rows: &[(String, String, f64)],
    rank: impl Fn(usize) -> usize,
) -> Option<Independent> {
    let mut formulas: Vec<&[u8]> = rows.iter().map(|row| row.1.as_bytes()).collect();
    formulas.sort_unstable();
    formulas.dedup();
    let part = |formula: &str| {
        formulas
            .iter()
            .position(|known| *known == formula.as_bytes())
            .unwrap()
            % 5
    };
    let named = |wanted: &dyn Fn(usize) -> bool| -> Vec<String> {
        rows.iter()
            .filter(|row| wanted(part(&row.1)))
            .map(|row| row.0.clone())
            .collect()
    };
    let mut sorted: Vec<f64> = rows
        .iter()
        .filter(|row| part(&row.1) == 0)
        .map(|row| row.2)
        .collect();
    if sorted.is_empty() {
        return None;
    }
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    let median = if sorted.len() % 2 == 1 {
        sorted[middle]
    } else {
        sorted[middle - 1].midpoint(sorted[middle])
    };
    let mut largest: BTreeMap<&str, f64> = BTreeMap::new();
    for row in rows.iter().filter(|row| (1..=3).contains(&part(&row.1))) {
        let entry = largest.entry(row.1.as_str()).or_insert(0.0);
        *entry = entry.max((row.2 - median).abs());
    }
    let mut scores: Vec<f64> = largest.values().copied().collect();
    scores.sort_by(f64::total_cmp);
    let rank = rank(scores.len());
    if rank == 0 || rank > scores.len() {
        return None;
    }
    let half_width = scores[rank - 1];
    let covered = rows
        .iter()
        .filter(|row| part(&row.1) == 4 && (row.2 - median).abs() <= half_width)
        .count();
    // A validation group is inside only when every member is.
    let mut inside: BTreeMap<&str, bool> = BTreeMap::new();
    for row in rows.iter().filter(|row| part(&row.1) == 4) {
        *inside.entry(row.1.as_str()).or_insert(true) &= (row.2 - median).abs() <= half_width;
    }
    Some(Independent {
        validation_groups: inside.len(),
        covered_groups: inside.values().filter(|covered| **covered).count(),
        training: named(&|slot| slot == 0),
        calibration: named(&|slot| (1..=3).contains(&slot)),
        validation: named(&|slot| slot == 4),
        median,
        half_width,
        groups: scores.len(),
        covered,
    })
}

/// The rows of one population, selected here from each row's own kind.
fn population_rows(rows: &[Row], class: Population) -> Vec<(String, String, f64)> {
    rows.iter()
        .filter(|row| match class {
            Population::Clean => row.1 == Kind::Clean,
            Population::NotClean => row.1 != Kind::Clean,
            Population::Pooled => true,
        })
        .map(|row| (format!("obs {}", row.0), row.2.to_owned(), row.3))
        .collect()
}

#[test]
fn labels_are_the_rule_applied_to_each_substrate_and_undiagnosed_joins_not_clean() {
    let fixture = synthetic(MIXED, 0.5);
    for (row, member) in MIXED.iter().zip(&fixture.members) {
        assert_eq!(member.class, row.1.class(), "{}", row.0);
        assert_eq!(fixture.rule.species[row.0].class, row.1.class());
    }
    // Every way of not being clean is present, and both undiagnosed kinds
    // are in the not-clean population with the flagged ones.
    let kinds: BTreeSet<Class> = fixture.members.iter().map(|member| member.class).collect();
    assert_eq!(kinds.len(), 3);
    for class in [Class::Clean, Class::Flagged, Class::Undiagnosed] {
        let admitted: Vec<Population> = Population::ALL
            .into_iter()
            .filter(|population| population.admits(class))
            .collect();
        let expected: &[Population] = match class {
            Class::Clean => &[Population::Clean, Population::Pooled],
            Class::Flagged | Class::Undiagnosed => &[Population::NotClean, Population::Pooled],
        };
        assert_eq!(admitted, expected);
        assert!(Population::of(class).admits(class));
        assert_ne!(Population::of(class), Population::Pooled);
    }
    // The atom is recorded and is no member's substrate.
    assert_eq!(fixture.rule.species["atom"].class, Class::Flagged);
    assert_eq!(fixture.rule.species["atom"].reasons, [Reason::ScfUnstable]);
    assert!(fixture.members.iter().all(|m| m.substrate != "atom"));
    assert!(fixture.rule.member("obs x", "x", "X1").is_err());
}

#[test]
fn each_population_is_partitioned_and_fitted_as_independent_arithmetic_says() {
    let ctx = Ctx::new();
    let fixture = synthetic(MIXED, 0.5);
    let bundle = build(&ctx, &fixture, 0.5).unwrap();
    // Exact one half: the rank over G group scores is ceil((G + 1) / 2),
    // which is floor(G / 2) + 1.
    let rank = |groups: usize| groups / 2 + 1;
    let mut seen = BTreeSet::new();
    for (class, members) in [
        (Population::Clean, 7_usize),
        (Population::NotClean, 6),
        (Population::Pooled, 13),
    ] {
        let rows = population_rows(MIXED, class);
        assert_eq!(rows.len(), members);
        let expected = independent(&rows, rank).unwrap();
        let plan = plan_of(&bundle, class);
        assert_eq!(plan.training, expected.training, "{}", class.label());
        assert_eq!(plan.calibration, expected.calibration);
        assert_eq!(plan.validation, expected.validation);
        assert_eq!(plan.unit, Unit::Group);
        assert_eq!(plan.dataset, FILE);
        // A formula group is in one part only.
        let part_of = |names: &[String]| -> BTreeSet<String> {
            names.iter().map(|name| plan.groups[name].clone()).collect()
        };
        let (training, calibration, validation) = (
            part_of(&plan.training),
            part_of(&plan.calibration),
            part_of(&plan.validation),
        );
        assert!(training.is_disjoint(&calibration));
        assert!(training.is_disjoint(&validation));
        assert!(calibration.is_disjoint(&validation));

        let adopted = bundle.adopt("energy", class).unwrap();
        assert_eq!((adopted.requested, adopted.used), (class, class));
        assert!(adopted.fallback.is_none());
        let fitted = adopted.estimate.prediction();
        assert_eq!(fitted.median.to_bits(), expected.median.to_bits());
        assert_eq!(fitted.half_width.to_bits(), expected.half_width.to_bits());
        assert_eq!(fitted.sample_count, expected.groups);
        assert_eq!(
            adopted.evidence,
            Evidence {
                source_plan_hash: adopted.evidence.source_plan_hash.clone(),
                members,
                training: expected.training.len(),
                calibration: expected.calibration.len(),
                calibration_groups: expected.groups,
                validation: expected.validation.len(),
                covered: expected.covered,
                validation_groups: expected.validation_groups,
                covered_groups: expected.covered_groups,
            }
        );
        // The model's identity names the rule and the thresholds.
        let system_class = &fitted.request.system_class;
        assert!(system_class.contains(RULE), "{system_class}");
        assert!(system_class.contains("stability 1e-6 Ha"), "{system_class}");
        assert!(system_class.contains("<S^2> excess 0.1"), "{system_class}");
        assert!(seen.insert(system_class.clone()));
    }
    // And the numbers themselves, by hand. Clean: training {3, 6} gives 4.5;
    // calibration groups C10H8 {-2}, C2H6 {1}, C2H6O1 {4, -9} score 6.5, 3.5,
    // 13.5; rank 2 of three. Not clean: training {50}; groups H1O1 {10, -60},
    // N1 {20}, N1O1 {30} score 110, 30, 20; rank 2. Pooled: training
    // {3, 6, 10, -60} gives 4.5; six groups, rank 4 of the sorted scores
    // 3.5, 4, 6.5, 15.5, 25.5, 45.5.
    for (class, median, half_width) in [
        (Population::Clean, 4.5_f64, 6.5_f64),
        (Population::NotClean, 50.0, 30.0),
        (Population::Pooled, 4.5, 15.5),
    ] {
        let adopted = bundle.adopt("energy", class).unwrap();
        let fitted = adopted.estimate.prediction();
        assert_eq!(fitted.median.to_bits(), median.to_bits());
        assert_eq!(fitted.half_width.to_bits(), half_width.to_bits());
    }
    // No residual of a not-clean substrate reaches the clean model.
    let mut shifted: Vec<Row> = MIXED.to_vec();
    for row in shifted.iter_mut().filter(|row| row.1 != Kind::Clean) {
        row.3 = 1000.0 - row.3;
    }
    let other = synthetic(&shifted, 0.5);
    let rebuilt = build(&ctx, &other, 0.5).unwrap();
    assert_eq!(
        rebuilt.adopt("energy", Population::Clean).unwrap().estimate,
        bundle.adopt("energy", Population::Clean).unwrap().estimate
    );
    assert_ne!(
        rebuilt
            .adopt("energy", Population::NotClean)
            .unwrap()
            .estimate,
        bundle
            .adopt("energy", Population::NotClean)
            .unwrap()
            .estimate
    );
    drop((bundle, rebuilt));
    assert_eq!(ctx.memory().used(), 0);
}

/// Five formula groups per population, in the order the partition deals
/// them: training, three calibration, validation. The not-clean side mixes
/// flagged and undiagnosed references.
fn dealt(clean: [f64; 5], not_clean: [f64; 5]) -> Vec<Row> {
    const CLEAN: [(&str, &str); 5] = [
        ("c0", "A0"),
        ("c1", "B1"),
        ("c2", "B2"),
        ("c3", "B3"),
        ("c4", "C4"),
    ];
    const NOT_CLEAN: [(&str, Kind, &str); 5] = [
        ("n0", Kind::Contaminated, "A0"),
        ("n1", Kind::NotAnalysed, "B1"),
        ("n2", Kind::Unstable, "B2"),
        ("n3", Kind::Unconverged, "B3"),
        ("n4", Kind::SmallGap, "C4"),
    ];
    let mut rows = Vec::new();
    for (index, (substrate, formula)) in CLEAN.into_iter().enumerate() {
        rows.push((substrate, Kind::Clean, formula, clean[index]));
    }
    for (index, (substrate, kind, formula)) in NOT_CLEAN.into_iter().enumerate() {
        rows.push((substrate, kind, formula, not_clean[index]));
    }
    rows
}

#[test]
fn exhaustive_leave_one_out_inside_each_population_covers_at_least_the_finite_rank() {
    // Each population has a pool of four values over three levels, every tie
    // pattern included: 81 pools per population, taken together with the
    // other population's pool reversed so the two never agree. One member of
    // the pool is held out and the other three calibrate; conditional on the
    // fixed training value, the held-out member is exchangeable with them.
    // Three calibration groups at one half give rank 2, so at least 2 of the
    // 4 choices must be covered, in each population separately and by that
    // population's own model. The labels are not fitted to a residual: they
    // come from diagnostics fixed before any value is chosen. No RNG.
    let ctx = Ctx::new();
    let levels = [[-5.0, 1.0, 8.0], [-400.0, 30.0, 900.0]];
    let pool = |class: usize, mut code: usize| -> [f64; 4] {
        std::array::from_fn(|_| {
            let value = levels[class][code % 3];
            code /= 3;
            value
        })
    };
    let bias = [2.0, -100.0];
    for code in 0..81 {
        let pools = [pool(0, code), pool(1, 80 - code)];
        let mut covered = [0_usize; 2];
        for held in 0..4 {
            let part = |class: usize| -> [f64; 5] {
                let rest: Vec<f64> = (0..4)
                    .filter(|&index| index != held)
                    .map(|index| pools[class][index])
                    .collect();
                // The validation value is never fitted on; any finite number.
                [bias[class], rest[0], rest[1], rest[2], 0.0]
            };
            let fixture = synthetic(&dealt(part(0), part(1)), 0.5);
            let bundle = build(&ctx, &fixture, 0.5).unwrap();
            for (class, population) in [Population::Clean, Population::NotClean]
                .into_iter()
                .enumerate()
            {
                let adopted = bundle.adopt("energy", population).unwrap();
                assert_eq!(adopted.used, population);
                let fitted = adopted.estimate.prediction();
                assert_eq!(fitted.median.to_bits(), bias[class].to_bits());
                assert_eq!(fitted.sample_count, 3);
                if (pools[class][held] - fitted.median).abs() <= fitted.half_width {
                    covered[class] += 1;
                }
            }
        }
        assert!(covered[0] >= 2, "clean pool {code}: {covered:?}");
        assert!(covered[1] >= 2, "not-clean pool {code}: {covered:?}");
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// Twenty clean formula groups and `flagged` contaminated ones.
fn crowd(flagged: usize) -> Vec<Row> {
    const FORMULAS: [&str; 20] = [
        "F00", "F01", "F02", "F03", "F04", "F05", "F06", "F07", "F08", "F09", "F10", "F11", "F12",
        "F13", "F14", "F15", "F16", "F17", "F18", "F19",
    ];
    const CLEAN: [&str; 20] = [
        "c00", "c01", "c02", "c03", "c04", "c05", "c06", "c07", "c08", "c09", "c10", "c11", "c12",
        "c13", "c14", "c15", "c16", "c17", "c18", "c19",
    ];
    const FLAGGED: [&str; 20] = [
        "n00", "n01", "n02", "n03", "n04", "n05", "n06", "n07", "n08", "n09", "n10", "n11", "n12",
        "n13", "n14", "n15", "n16", "n17", "n18", "n19",
    ];
    let mut rows: Vec<Row> = (0..20)
        .map(|index| (CLEAN[index], Kind::Clean, FORMULAS[index], index as f64))
        .collect();
    rows.extend((0..flagged).map(|index| {
        (
            FLAGGED[index],
            Kind::Contaminated,
            FORMULAS[index],
            -3.0 * index as f64,
        )
    }));
    rows
}

#[test]
fn a_population_too_small_for_the_coverage_has_no_model_and_says_whose_it_borrows() {
    let ctx = Ctx::new();
    // Binary 0.9 lies just above 9/10, so the rank over G groups is
    // floor(9 (G + 1) / 10) + 1: nine groups ask for the tenth score, and a
    // population needs ten calibration groups, which is seventeen formulas.
    let rank = |groups: usize| 9 * (groups + 1) / 10 + 1;
    assert!(rank(9) > 9 && rank(10) <= 10);
    for (flagged, calibration_groups, supported) in [(15, 9, false), (16, 9, false), (17, 10, true)]
    {
        let rows = crowd(flagged);
        let fixture = synthetic(&rows, 0.9);
        let bundle = build(&ctx, &fixture, 0.9).unwrap();
        let record = &bundle.quantities()["energy"].classes[&Population::NotClean];
        let adopted = bundle.adopt("energy", Population::NotClean).unwrap();
        let pooled = bundle.adopt("energy", Population::Pooled).unwrap();
        match record {
            ClassRecord::Supported { members, .. } => {
                assert!(supported);
                assert_eq!(*members, flagged);
                assert_eq!(adopted.used, Population::NotClean);
                let expected =
                    independent(&population_rows(&rows, Population::NotClean), rank).unwrap();
                let fitted = adopted.estimate.prediction();
                assert_eq!(fitted.sample_count, 10);
                assert_eq!(fitted.half_width.to_bits(), expected.half_width.to_bits());
            }
            ClassRecord::Unsupported {
                members,
                formula_groups,
                calibration_groups: recorded,
                reason,
            } => {
                assert!(!supported);
                assert_eq!((*members, *formula_groups), (flagged, flagged));
                assert_eq!(*recorded, calibration_groups);
                assert!(reason.contains("9 calibration formula groups"), "{reason}");
                assert!(independent(&population_rows(&rows, Population::NotClean), rank).is_none());
                assert!(bundle.artifact("energy", Population::NotClean).is_none());
                // The pooled model answers, and the answer says whose it is.
                assert_eq!(adopted.used, Population::Pooled);
                assert_eq!(adopted.estimate, pooled.estimate);
                let why = adopted.fallback.as_deref().unwrap();
                assert!(
                    why.contains("not-clean class has no held-out model"),
                    "{why}"
                );
                assert!(
                    why.contains("pooled model over every reference class"),
                    "{why}"
                );
            }
        }
        // The clean model is its own in every case.
        let clean = bundle.adopt("energy", Population::Clean).unwrap();
        assert_eq!(clean.used, Population::Clean);
        assert_eq!(clean.estimate.prediction().sample_count, 12);
    }
    // Eight residuals cannot carry the sub-calibration's own same-sample
    // summary at 0.9, whatever the partition: nine is the fewest, and nine
    // then fail at the rank instead, with six calibration groups.
    for (flagged, why) in [
        (8, "8 observations cannot carry"),
        (9, "6 calibration formula groups"),
    ] {
        let fixture = synthetic(&crowd(flagged), 0.9);
        let bundle = build(&ctx, &fixture, 0.9).unwrap();
        match &bundle.quantities()["energy"].classes[&Population::NotClean] {
            ClassRecord::Unsupported { reason, .. } => {
                assert!(reason.contains(why), "{flagged}: {reason}");
            }
            ClassRecord::Supported { .. } => panic!("{flagged} residuals cannot be supported"),
        }
    }
    // When the pooled population cannot support the coverage either, nothing
    // is reported for any population.
    let fixture = synthetic(&crowd(0)[..12], 0.9);
    let bundle = build(&ctx, &fixture, 0.9).unwrap();
    for class in Population::ALL {
        let refusal = bundle.adopt("energy", class).unwrap_err();
        assert_eq!(refusal.code(), "INVALID_INPUT");
        assert!(
            refusal.to_string().contains("no width is reported"),
            "{refusal}"
        );
    }
    drop(bundle);
    assert_eq!(ctx.memory().used(), 0);
}

/// Apply `change` to the bundle's JSON document and return the new text.
fn edited(json: &str, change: impl FnOnce(&mut serde_json::Value)) -> String {
    let mut document: serde_json::Value = serde_json::from_str(json).unwrap();
    change(&mut document);
    serde_json::to_string(&document).unwrap()
}

fn refusal(ctx: &Ctx, json: &str, source: &Calibration) -> String {
    let error = replay(ctx, json, source).unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    error.to_string()
}

#[test]
fn replay_reproduces_the_bundle_and_records_what_the_labels_were_decided_from() {
    let ctx = Ctx::new();
    let fixture = synthetic(MIXED, 0.5);
    let bundle = build(&ctx, &fixture, 0.5).unwrap();
    let json = bundle.to_json().unwrap();
    let replayed = replay(&ctx, &json, &fixture.source).unwrap();
    assert_eq!(replayed.to_json().unwrap(), json);
    assert_eq!(replayed.rule(), &fixture.rule);
    for class in Population::ALL {
        assert_eq!(
            replayed.adopt("energy", class).unwrap(),
            bundle.adopt("energy", class).unwrap()
        );
    }
    let document: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(document["schema"], SCHEMA);
    assert_eq!(document["rule"], RULE);
    assert_eq!(document["partition"], PARTITION);
    assert_eq!(document["coverage_verified"], false);
    assert!(!json.contains("\"residuals\""));
    let classes = &document["quantities"]["energy"]["classes"];
    assert_eq!(
        classes.as_object().unwrap().keys().collect::<Vec<_>>(),
        ["clean", "not_clean", "pooled"]
    );
    let evidence = &document["evidence"];
    assert_eq!(evidence["thresholds"]["stability"], 1e-6);
    assert_eq!(evidence["thresholds"]["spin_excess"], 0.1);
    assert_eq!(evidence["thresholds"]["small_gap"], 0.1);
    // Fourteen species: thirteen substrates and the atom.
    assert_eq!(evidence["species"].as_object().unwrap().len(), 14);
    assert_eq!(evidence["species"]["n-d"]["class"], "undiagnosed");
    assert_eq!(
        evidence["species"]["n-d"]["reasons"],
        serde_json::json!(["stability_not_run"])
    );
    assert_eq!(evidence["species"]["n-a"]["class"], "flagged");
    assert_eq!(
        evidence["species"]["n-a"]["diagnostics"]["spin"],
        serde_json::json!({"status": "measured", "s_squared": 1.1, "exact": 0.75})
    );
    assert!(evidence["species"]["c-a"].get("reasons").is_none());
    // The bundle is held to the thresholds and the population it is handed.
    bundle.hold_to_thresholds(&ENGINE).unwrap();
    for other in [
        Thresholds {
            stability: 1e-5,
            ..ENGINE
        },
        Thresholds {
            spin_excess: 0.1_f64.next_up(),
            ..ENGINE
        },
        Thresholds {
            small_gap: 0.2,
            ..ENGINE
        },
    ] {
        let error = bundle.hold_to_thresholds(&other).unwrap_err();
        assert!(error.to_string().contains("were decided under"), "{error}");
    }
    let mut formulas: BTreeMap<String, String> = MIXED
        .iter()
        .map(|row| (row.0.to_owned(), row.2.to_owned()))
        .collect();
    formulas.insert("atom".into(), "X1".into());
    bundle.hold_to_population(&formulas).unwrap();
    let mut other = formulas.clone();
    other.insert("c-a".into(), "C3H8".into());
    assert!(bundle.hold_to_population(&other).is_err());
    other = formulas.clone();
    other.remove("atom");
    let error = bundle.hold_to_population(&other).unwrap_err();
    assert!(error.to_string().contains("\"atom\""), "{error}");
    other = formulas.clone();
    other.insert("another".into(), "Y1".into());
    let error = bundle.hold_to_population(&other).unwrap_err();
    assert!(
        error.to_string().contains("no diagnostics are recorded"),
        "{error}"
    );
    drop((bundle, replayed));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
#[allow(clippy::too_many_lines)] // One bundle, every way of altering it, each refusal by name.
fn replay_refuses_a_flipped_diagnostic_label_threshold_partition_or_cover() {
    let ctx = Ctx::new();
    let fixture = synthetic(MIXED, 0.5);
    let source = &fixture.source;
    let json = build(&ctx, &fixture, 0.5).unwrap().to_json().unwrap();
    let not_the_rules = "makes it";
    // A diagnostic flipped so that a clean species would be flagged.
    let flipped = edited(&json, |d| {
        d["evidence"]["species"]["c-a"]["diagnostics"]["spin"] =
            serde_json::json!({"status": "measured", "s_squared": 1.3, "exact": 0.75});
    });
    let message = refusal(&ctx, &flipped, source);
    assert!(
        message.contains("\"c-a\" is recorded as clean"),
        "{message}"
    );
    assert!(message.contains(not_the_rules), "{message}");
    // A diagnostic changed without changing any class: the labels still
    // follow, and the models were fitted beside other evidence.
    let nudged = edited(&json, |d| {
        d["evidence"]["species"]["c-a"]["diagnostics"]["stability"]["lowest_eigenvalue"] =
            0.26.into();
    });
    assert!(refusal(&ctx, &nudged, source).contains("disagrees with native replay"));
    // The same for a species that is nobody's substrate.
    let atom = edited(&json, |d| {
        d["evidence"]["species"]["atom"]["energy_hartree"] = (-0.51).into();
    });
    assert!(refusal(&ctx, &atom, source).contains("disagrees with native replay"));
    // A species' recorded class or reasons that are not the rule's.
    let reclassed = edited(&json, |d| {
        d["evidence"]["species"]["n-d"]["class"] = "clean".into();
        d["evidence"]["species"]["n-d"]
            .as_object_mut()
            .unwrap()
            .remove("reasons");
    });
    let message = refusal(&ctx, &reclassed, source);
    assert!(
        message.contains("\"n-d\" is recorded as clean"),
        "{message}"
    );
    let reasoned = edited(&json, |d| {
        d["evidence"]["species"]["n-a"]["reasons"] = serde_json::json!(["mp2_small_gap"]);
    });
    let message = refusal(&ctx, &reasoned, source);
    assert!(
        message.contains("\"n-a\" is recorded as flagged for"),
        "{message}"
    );
    // A member's label flipped.
    let member = edited(&json, |d| {
        d["quantities"]["energy"]["members"][0]["class"] = "flagged".into();
    });
    let message = refusal(&ctx, &member, source);
    assert!(
        message.contains("the label is not native-reference-flags/1's"),
        "{message}"
    );
    // A threshold changed so that a label flips, and one changed so that
    // none does: the first is not the rule's, the second is another model.
    let loosened = edited(&json, |d| {
        d["evidence"]["thresholds"]["spin_excess"] = 5.0.into();
    });
    let message = refusal(&ctx, &loosened, source);
    assert!(message.contains("is recorded as flagged"), "{message}");
    let shifted = edited(&json, |d| {
        d["evidence"]["thresholds"]["spin_excess"] = 0.11.into();
    });
    assert!(refusal(&ctx, &shifted, source).contains("disagrees with native replay"));
    let negative = edited(&json, |d| {
        d["evidence"]["thresholds"]["small_gap"] = (-0.1).into();
    });
    assert!(refusal(&ctx, &negative, source).contains("finite and positive"));
    // An observation moved between parts, in a class and in the pool.
    for class in ["clean", "pooled"] {
        let moved = edited(&json, |d| {
            let plan = &mut d["quantities"]["energy"]["classes"][class]["plan"];
            let name = plan["calibration"].as_array_mut().unwrap().remove(0);
            plan["training"].as_array_mut().unwrap().push(name);
        });
        assert!(refusal(&ctx, &moved, source).contains("partition is not the predeclared"));
    }
    // A pooled population that is not the whole source.
    let short = edited(&json, |d| {
        let plan = &mut d["quantities"]["energy"]["classes"]["pooled"]["plan"];
        let name = plan["validation"].as_array_mut().unwrap().remove(0);
        plan["groups"]
            .as_object_mut()
            .unwrap()
            .remove(name.as_str().unwrap());
    });
    assert!(refusal(&ctx, &short, source).contains("pooled partition is not the predeclared"));
    // A missing class, a dropped member, two exchanged members.
    let missing = edited(&json, |d| {
        let classes = d["quantities"]["energy"]["classes"]
            .as_object_mut()
            .unwrap();
        classes.remove("not_clean");
    });
    let message = refusal(&ctx, &missing, source);
    assert!(message.contains("not-clean class is missing"), "{message}");
    assert!(message.contains("clean, not-clean, pooled"), "{message}");
    let dropped = edited(&json, |d| {
        let members = d["quantities"]["energy"]["members"].as_array_mut().unwrap();
        members.pop();
    });
    assert!(refusal(&ctx, &dropped, source).contains("cover must be exhaustive"));
    let exchanged = edited(&json, |d| {
        let members = d["quantities"]["energy"]["members"].as_array_mut().unwrap();
        members.swap(0, 1);
    });
    assert!(refusal(&ctx, &exchanged, source).contains("in the source's order"));
    // A substrate with no recorded diagnostics, and no evidence at all.
    let unrecorded = edited(&json, |d| {
        d["evidence"]["species"]
            .as_object_mut()
            .unwrap()
            .remove("c-a");
    });
    assert!(refusal(&ctx, &unrecorded, source).contains("has no recorded diagnostics"));
    let bare = edited(&json, |d| {
        d.as_object_mut().unwrap().remove("evidence");
    });
    assert!(refusal(&ctx, &bare, source).contains("this one has none"));
    let null = edited(&json, |d| d["evidence"] = serde_json::Value::Null);
    assert!(refusal(&ctx, &null, source).contains("not a reference-class bundle"));
    // Altered summaries, a claim of verified coverage, another schema or rule.
    let tightened = edited(&json, |d| {
        let models = &mut d["quantities"]["energy"]["classes"]["clean"]["models"];
        models["MP2/test"]["half_width"] = 1.0.into();
    });
    assert!(refusal(&ctx, &tightened, source).contains("disagrees with native replay"));
    let certified = edited(&json, |d| d["coverage_verified"] = true.into());
    assert!(refusal(&ctx, &certified, source).contains("never certifies coverage"));
    for field in ["schema", "rule", "partition"] {
        let other = edited(&json, |d| d[field] = "another/9".into());
        assert!(refusal(&ctx, &other, source).contains("expected reference-class-calibration/1"));
    }
    // A changed residual in the source.
    let mut changed = source.clone();
    let model = changed.models.get_mut("MP2/test").unwrap();
    model.residuals[0] = f64::from_bits(model.residuals[0].to_bits() + 1);
    *model = ErrorModel::fit(
        "MP2",
        "test",
        "exact fixture",
        "energy",
        model.residuals.clone(),
        0.5,
    )
    .unwrap();
    assert!(refusal(&ctx, &json, &changed).contains("are not the ones this bundle was built"));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn malformed_rules_and_members_are_refused() {
    let ctx = Ctx::new();
    let fixture = synthetic(MIXED, 0.5);
    // A label that is not the rule's, a member short, a padded formula.
    let mut mislabelled = fixture.members.clone();
    mislabelled[0].class = Class::Undiagnosed;
    let request = |members: &[Member]| {
        ReferenceBundle::build_under(
            &ctx,
            fixture.rule.clone(),
            &Request {
                coverage: 0.5,
                provenance: &provenance(),
                inputs: &[Input {
                    source: &fixture.source,
                    source_file: FILE,
                    units: ResidualUnits::Hartree,
                    members,
                }],
            },
        )
        .map(|_| ())
    };
    request(&fixture.members).unwrap();
    let error = request(&mislabelled).unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("the label is not"), "{error}");
    assert!(
        format!("{error:?}").contains("reference_class_calibration"),
        "{error:?}"
    );
    assert!(request(&fixture.members[1..]).is_err());
    let mut padded = fixture.members.clone();
    padded[0].formula = " C2H6".into();
    assert!(request(&padded).is_err());
    // One substrate recorded with two formulas.
    let twice: Vec<Row> = vec![("s", Kind::Clean, "A1", 0.0), ("t", Kind::Clean, "B1", 2.0)];
    let mut two = synthetic(&twice, 0.5);
    two.source.reactions.push("obs s again".into());
    let model = two.source.models.get_mut("MP2/test").unwrap();
    *model = ErrorModel::fit(
        "MP2",
        "test",
        "exact fixture",
        "energy",
        vec![0.0, 2.0, 1.0],
        0.5,
    )
    .unwrap();
    two.members
        .push(two.rule.member("obs s again", "s", "A2").unwrap());
    let error = build(&ctx, &two, 0.5).unwrap_err();
    assert!(
        error.to_string().contains("two classes or formulas"),
        "{error}"
    );
    // A rule over nothing, a species measured twice, a blank name.
    assert!(NativeReferenceFlags::new(ENGINE, Vec::new()).is_err());
    let clean = Kind::Clean.diagnostics();
    let error = NativeReferenceFlags::new(
        ENGINE,
        vec![("a".into(), -1.0, clean), ("a".into(), -1.0, clean)],
    )
    .unwrap_err();
    assert!(error.to_string().contains("measured twice"), "{error}");
    assert!(NativeReferenceFlags::new(ENGINE, vec![(" ".into(), -1.0, clean)]).is_err());
    assert!(
        NativeReferenceFlags::new(
            Thresholds {
                stability: 0.0,
                ..ENGINE
            },
            vec![("a".into(), -1.0, clean)],
        )
        .is_err()
    );
    for coverage in [0.0, 1.0, f64::NAN] {
        assert!(build(&ctx, &fixture, coverage).is_err());
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn the_bundle_is_funded_by_its_context_stops_when_cancelled_and_has_one_form() {
    let fixture = synthetic(MIXED, 0.5);
    let ctx = Ctx::new();
    let bundle = build(&ctx, &fixture, 0.5).unwrap();
    // Three artifacts and the bundle's own record stay charged while it lives.
    let held = ctx.memory().used();
    let artifacts: u64 = Population::ALL
        .into_iter()
        .map(|class| bundle.artifact("energy", class).unwrap().retained_bytes())
        .sum();
    assert!(held > artifacts, "{held} {artifacts}");
    let json = bundle.to_json().unwrap();
    drop(bundle);
    assert_eq!(ctx.memory().used(), 0);
    // A quota below what three artifacts need is refused, with nothing left
    // charged.
    let small = Ctx::new().with_memory_limit(artifacts);
    assert_eq!(
        build(&small, &fixture, 0.5).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(small.memory().used(), 0);
    assert_eq!(
        replay(&small, &json, &fixture.source).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(small.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(build(&cancelled, &fixture, 0.5).is_err());
    assert!(replay(&cancelled, &json, &fixture.source).is_err());
    assert_eq!(cancelled.memory().used(), 0);
    // One, two and eight concurrent builders and replayers write the same
    // bytes.
    for workers in [1, 2, 8] {
        let texts: Vec<(String, String)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    scope.spawn(|| {
                        let ctx = Ctx::new();
                        let built = build(&ctx, &fixture, 0.5).unwrap().to_json().unwrap();
                        let replayed = replay(&ctx, &json, &fixture.source)
                            .unwrap()
                            .to_json()
                            .unwrap();
                        (built, replayed)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect()
        });
        assert_eq!(texts.len(), workers);
        for (built, replayed) in texts {
            assert_eq!(built, json);
            assert_eq!(replayed, json);
        }
    }
}

const W4_11_ATOMIZATION: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../data/benchmarks/w4-11-calibration.json"
));
const W4_11_HYDROGENATION: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../data/benchmarks/w4-11-hydrogenation-calibration.json"
));
const W4_11_SPIN_CLASSES: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../data/benchmarks/w4-11-spin-classes.json"
));

const ATOMIZATION_FILE: &str = "data/benchmarks/w4-11-calibration.json";
const HYDROGENATION_FILE: &str = "data/benchmarks/w4-11-hydrogenation-calibration.json";

fn w4_sources() -> (Calibration, Calibration) {
    (
        Calibration::from_json(W4_11_ATOMIZATION).unwrap(),
        Calibration::from_json(W4_11_HYDROGENATION).unwrap(),
    )
}

/// **The spin-class bundle did not move when its machinery became generic.**
/// The vendored file was written before [`Rule`] existed. Replayed through
/// the generic bundle it serializes to the same bytes, and the six model
/// identities are the literals that file has carried since it was written.
#[test]
fn the_vendored_spin_class_bundle_is_byte_identical_under_the_generic_machinery() {
    let ctx = Ctx::new();
    let (atomization, hydrogenation) = w4_sources();
    let sources = [
        (ATOMIZATION_FILE, &atomization),
        (HYDROGENATION_FILE, &hydrogenation),
    ];
    let bundle = ClassBundle::from_json(&ctx, W4_11_SPIN_CLASSES, &sources).unwrap();
    assert_eq!(bundle.to_json().unwrap() + "\n", W4_11_SPIN_CLASSES);
    assert_eq!(bundle.rule(), &SubstrateMultiplicity);
    let identities: Vec<(&str, &str)> = bundle
        .quantities()
        .iter()
        .flat_map(|(quantity, record)| {
            record.classes.values().map(move |class| match class {
                ClassRecord::Supported {
                    source_plan_hash, ..
                } => (quantity.as_str(), source_plan_hash.as_str()),
                ClassRecord::Unsupported { .. } => panic!("{quantity} has an unsupported class"),
            })
        })
        .collect();
    assert_eq!(
        identities,
        [
            (
                "hydrogenation energy",
                "e54641093ca27cf84768f4dd05d31cbcf28e288da14691a857528c98f385c592"
            ),
            (
                "hydrogenation energy",
                "99daff01e4ae53ea6381a201f36cee81b3a9a6993fe24cfe9fb2ac4e46b2f74b"
            ),
            (
                "hydrogenation energy",
                "f8ffa397472b58c9a263c887ae408410397d34696ce18d5a78bbb252583bcac5"
            ),
            (
                "total atomization energy",
                "b6dad31d2a0114772278541bf56537a7651d92935e551307f9e8876fae70d0cf"
            ),
            (
                "total atomization energy",
                "b2cf763e68469eb72b16cf2d71e587877c6b9818b34a0a621a07fa1d2815455f"
            ),
            (
                "total atomization energy",
                "7df3e879ef30e2f75653b1bf0132ce1bf97fa3d689d5f174b63c23d52941eb41"
            ),
        ]
    );
    // That rule records no evidence, and its file has no such key: one that
    // carries it, even as null, is refused.
    let document: serde_json::Value = serde_json::from_str(W4_11_SPIN_CLASSES).unwrap();
    assert!(document.get("evidence").is_none());
    for value in [serde_json::Value::Null, serde_json::json!({})] {
        let carried = edited(W4_11_SPIN_CLASSES, |d| d["evidence"] = value);
        let error = ClassBundle::from_json(&ctx, &carried, &sources).unwrap_err();
        assert!(error.to_string().contains("not a class bundle"), "{error}");
    }
    // Neither rule reads the other's bundle.
    let error = ReferenceBundle::from_json(&ctx, W4_11_SPIN_CLASSES, &sources).unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT");
    let fixture = synthetic(MIXED, 0.5);
    let json = build(&ctx, &fixture, 0.5).unwrap().to_json().unwrap();
    let error = ClassBundle::from_json(&ctx, &json, &[(FILE, &fixture.source)]).unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT");
    drop(bundle);
    assert_eq!(ctx.memory().used(), 0);
}

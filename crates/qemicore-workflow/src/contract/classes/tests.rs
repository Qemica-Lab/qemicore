use super::*;
use crate::contract::{
    LADDER, Rung, Selection, W4, W4_HYDROGENATION, calibration_for, effective_error,
    effective_error_for, escalate, estimator_is_current, parse_target, reference_error_for,
    reference_rung, select, select_for,
};
use crate::store::{CacheKey, ResultStore, SqliteStore, execute_cached};
use qemicore_common::schema::error_term::{CalibrationStatus, ConfidenceBasis};
use qemicore_uq::ErrorModel;
use qemicore_uq::calibration::classed::{Input, Member, Provenance, Request};
use qemicore_uq::estimator::ResidualUnits;

const CLOSED: Option<SpinClass> = Some(SpinClass::ClosedShell);
const OPEN: Option<SpinClass> = Some(SpinClass::OpenShell);

/// The vendored bundle's text.
const VENDORED: &str = include_str!("../../../../../data/benchmarks/w4-11-spin-classes.json");

/// The set the synthetic bundles below declare themselves derived from.
const SYNTHETIC_SET: SetIdentity<'static> = SetIdentity {
    file: "synthetic.json",
    blake3: "0000000000000000000000000000000000000000000000000000000000000000",
};

/// Median and half-width of every vendored class model, Hartree, computed
/// outside this engine (a Python script over the three vendored W4-11 files:
/// labels from the set's multiplicities, formulas from its geometries, the
/// sorted-formula 1:3:1 partition, the training median, the largest
/// calibration score per formula and the rank `ceil(c (G + 1))` taken in exact
/// rational arithmetic on the binary 0.9).
const INDEPENDENT: [(&str, Class, f64, f64); 6] = [
    (
        HYDROGENATION,
        Class::ClosedShell,
        -0.002_636_416_370_859_207,
        0.015_318_343_647_618_027,
    ),
    (
        HYDROGENATION,
        Class::OpenShell,
        -0.017_164_187_264_243_402,
        0.043_811_984_189_176_09,
    ),
    (
        HYDROGENATION,
        Class::Pooled,
        -0.006_444_788_769_367_382,
        0.019_253_849_720_953_897,
    ),
    (
        ATOMIZATION,
        Class::ClosedShell,
        0.011_631_228_294_700_216,
        0.031_942_568_526_425_84,
    ),
    (
        ATOMIZATION,
        Class::OpenShell,
        -0.000_491_503_265_177_217_8,
        0.030_254_657_217_925_085,
    ),
    (
        ATOMIZATION,
        Class::Pooled,
        0.005_403_045_490_584_568,
        0.031_606_569_412_606_866,
    ),
];

fn spec(json: &str) -> JobSpec {
    JobSpec::from_json(json).expect("spec")
}

#[test]
fn the_class_is_the_multiplicity_of_the_specification_and_nothing_else() {
    assert_eq!(SpinClass::of_multiplicity(0), None);
    assert_eq!(SpinClass::of_multiplicity(1), CLOSED);
    for multiplicity in [2, 3, 4, 9] {
        assert_eq!(SpinClass::of_multiplicity(multiplicity), OPEN);
    }
    // The method, the reference flavour, a target and the charge play no
    // part: an unrestricted singlet is closed-shell, a restricted open-shell
    // doublet is open-shell.
    for (json, class) in [
        (r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"}}"#, CLOSED),
        (
            r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"UHF"}}"#,
            CLOSED,
        ),
        (
            r#"{"mol":{"geom":"O 0 0 0\nH 0 0 0.97","mult":2},"method":{"method":"ROHF"}}"#,
            OPEN,
        ),
        (
            r#"{"mol":{"geom":"O 0 0 0\nO 0 0 1.21","multiplicity":3},"task":{"target":"60 kcal/mol"}}"#,
            OPEN,
        ),
        (
            r#"{"mol":{"geom":"H 0 0 0\nH 0 0 1.06","charge":1,"mult":2}}"#,
            OPEN,
        ),
    ] {
        assert_eq!(SpinClass::of(&spec(json)), class, "{json}");
    }
    assert_eq!(SpinClass::ClosedShell.label(), "closed-shell");
    assert_eq!(SpinClass::OpenShell.label(), "open-shell");
}

#[test]
fn the_vendored_models_replay_to_independently_computed_intervals() {
    let models = models().expect("the vendored bundle replays");
    for (quantity, class, median, half_width) in INDEPENDENT {
        let adopted = models.get(quantity, class).expect("a model");
        assert_eq!((adopted.requested, adopted.used), (class, class));
        assert!(adopted.fallback.is_none());
        // minus = median + h and plus = h - median, each floored at zero.
        let (minus, plus) = (
            (median + half_width).max(0.0),
            (half_width - median).max(0.0),
        );
        for (got, expected) in [(adopted.term.minus, minus), (adopted.term.plus, plus)] {
            assert!(
                (got - expected).abs() <= 1e-15,
                "{quantity} {}: {got:e} against {expected:e}",
                class.label()
            );
        }
        // The raw statistic keeps the benchmark's coverage and says what it is.
        assert_eq!(adopted.term.basis, ConfidenceBasis::Calibrated);
        assert_eq!(
            adopted.term.coverage.map(f64::to_bits),
            Some(0.9_f64.to_bits())
        );
        let info = adopted.term.calibration.as_ref().expect("provenance");
        assert_eq!(info.status, CalibrationStatus::BenchmarkOnly);
        assert_eq!(info.reference, "W4-11");
        assert_eq!(info.quantity, quantity);
        assert_eq!(info.model, "MP2/cc-pV[DT]Z");
        assert_eq!(info.sample_count, adopted.evidence.calibration_groups);
        let record = info.estimator.as_ref().expect("estimator record");
        assert_eq!(record.implementation, "native-group-split-conformal/1");
        assert_eq!(record.system_class, class.system_class());
        let artifact = info.split_artifact.as_ref().expect("artifact record");
        assert_eq!(artifact.training_count, adopted.evidence.training);
        assert_eq!(artifact.calibration_count, adopted.evidence.calibration);
        assert_eq!(artifact.validation_count, adopted.evidence.validation);
        assert_eq!(artifact.covered_count, adopted.evidence.covered);
        assert_eq!(
            artifact.training_count + artifact.calibration_count + artifact.validation_count,
            adopted.evidence.members
        );
        let source = adopted.term.source.as_deref().expect("source");
        for part in [
            "held-out",
            class.label(),
            quantity,
            "W4-11",
            FILE,
            "not experiment",
            "no job coverage certified",
        ] {
            assert!(source.contains(part), "{part}: {source}");
        }
    }
    // The members of the two classes are the vendored observations, each once.
    for (quantity, source) in [(HYDROGENATION, &*W4_HYDROGENATION), (ATOMIZATION, &*W4)] {
        let count = |class| models.get(quantity, class).expect("model").evidence.members;
        assert_eq!(
            count(Class::ClosedShell) + count(Class::OpenShell),
            source.reactions.len()
        );
        assert_eq!(count(Class::Pooled), source.reactions.len());
    }
    // The held-out figures are not the files' own same-sample summaries.
    let legacy = W4_HYDROGENATION.models.values().next().expect("model");
    let (minus, plus) = legacy.interval().deviations();
    for class in Class::ALL {
        let width = models.get(HYDROGENATION, class).expect("model").width();
        assert_ne!(width.to_bits(), minus.max(plus).to_bits());
    }
}

#[test]
fn no_rung_claims_to_beat_the_reference_in_any_class() {
    let top = reference_rung();
    let widths: Vec<f64> = [CLOSED, None, OPEN]
        .into_iter()
        .map(reference_error_for)
        .collect();
    // As measured on W4-11: closed-shell is the narrowest, open-shell the
    // widest, pooled between them. A class key moves the figure both ways.
    assert!(widths[0] < widths[1] && widths[1] < widths[2], "{widths:?}");
    for class in [CLOSED, OPEN, None] {
        let floor = reference_error_for(class);
        assert!(floor.is_finite() && floor > 0.0);
        assert_eq!(effective_error_for(top, class).to_bits(), floor.to_bits());
        // The rungs measured against the reference: every one but the
        // reference itself and the composite, which has its own model.
        for rung in LADDER
            .iter()
            .filter(|rung| *rung != top && !crate::contract::is_composite(rung))
        {
            // The rung's band against the reference, straight from its
            // calibration file, plus the class's reference figure.
            let model = calibration_for(rung)
                .model(rung.model_method(), rung.basis)
                .expect("a ladder model");
            let (minus, plus) = model.interval().deviations();
            let composed = minus.max(plus) + floor;
            let claimed = effective_error_for(rung, class);
            assert!(
                (claimed - composed).abs() <= 1e-15,
                "{claimed:e} {composed:e}"
            );
            assert!(
                claimed >= floor,
                "{}/{} claims {claimed:e}, below the reference's own {floor:e}",
                rung.model_method(),
                rung.basis
            );
        }
    }
    // With no job in hand the figure is the pooled one.
    for rung in &LADDER {
        assert_eq!(
            effective_error(rung).to_bits(),
            effective_error_for(rung, None).to_bits()
        );
    }
}

/// The lower rung's own term is the ladder's same-sample band: no artifact
/// record and the same width for every class. Its reactions are all
/// closed-shell, so for an open-shell job it is out of domain and says why;
/// otherwise it carries no class record.
fn the_lower_rung_keeps_its_same_sample_band(selection: &Selection, class: Option<SpinClass>) {
    let level = selection.contract_term(selection.level.clone());
    assert_eq!(level.minus.to_bits(), selection.level.minus.to_bits());
    assert_eq!(level.plus.to_bits(), selection.level.plus.to_bits());
    assert_eq!(level.basis, ConfidenceBasis::Heuristic);
    let info = level.calibration.as_ref().expect("record");
    assert!(info.split_artifact.is_none());
    let records: Vec<&String> = info
        .reasons
        .iter()
        .filter(|reason| reason.starts_with(MARKER))
        .collect();
    if class == OPEN {
        assert_eq!(info.status, CalibrationStatus::OutOfDomain);
        assert_eq!(records.len(), 1, "{:?}", info.reasons);
        assert!(
            records[0].contains("measured on closed-shell reactions only"),
            "{}",
            records[0]
        );
        assert!(
            selection
                .applicability()
                .starts_with("out of domain (the job is open-shell")
        );
    } else {
        assert_eq!(info.status, CalibrationStatus::Unverified);
        assert!(records.is_empty(), "{records:?}");
        assert_eq!(selection.applicability(), "unverified");
    }
    assert!(estimator_is_current(&Ctx::new(), &level, None));
    assert_eq!(
        info.dataset.as_deref(),
        Some("data/benchmarks/ladder-reactions.json")
    );
}

#[test]
fn a_selection_carries_its_class_and_the_term_says_how_it_was_decided() {
    let top = reference_rung();
    let cheapest = LADDER.iter().min_by_key(|rung| rung.cost).expect("ladder");
    for (class, label, decided) in [
        (CLOSED, "closed-shell", "mol.mult is 1"),
        (OPEN, "open-shell", "mol.mult is above 1"),
        (None, "pooled", "no job specification was in hand"),
    ] {
        let target = effective_error_for(cheapest, class) + 1e-9;
        let selection = select_for(class, target, None, &|_| 0.0).expect("select");
        assert_eq!(selection.class, class);
        assert_eq!(selection.rung, *cheapest);
        assert_eq!(
            selection.calibrated_error().to_bits(),
            effective_error_for(cheapest, class).to_bits()
        );
        let expected = reference(class).expect("model");
        let raw = selection.reference.clone().expect("reference term");
        assert_eq!(raw, expected.term);
        assert!(
            selection
                .rationale
                .contains(&format!("held-out {label} model"))
        );
        assert!(
            selection.rationale.contains("(same-sample, not held out)"),
            "the lower rung's own band is not held out and says so: {}",
            selection.rationale
        );

        // What a plan or result reports: a heuristic, unverified, with the
        // class record and no coverage.
        let term = selection.contract_term(raw);
        assert_eq!(term.basis, ConfidenceBasis::Heuristic);
        assert_eq!(term.coverage, None);
        assert_eq!(term.minus.to_bits(), expected.term.minus.to_bits());
        assert_eq!(term.plus.to_bits(), expected.term.plus.to_bits());
        let info = term.calibration.as_ref().expect("record");
        assert_eq!(info.status, CalibrationStatus::Unverified);
        assert!(info.split_artifact.is_some());
        let records: Vec<&String> = info
            .reasons
            .iter()
            .filter(|reason| reason.starts_with(MARKER))
            .collect();
        assert_eq!(records.len(), 1, "{:?}", info.reasons);
        for part in [
            decided,
            &format!("the held-out {label} model is applied"),
            "does not establish single-reference character",
            RULE,
            FILE,
        ] {
            assert!(records[0].contains(part), "{part}: {}", records[0]);
        }
        assert!(estimator_is_current(&Ctx::new(), &term, None));
        the_lower_rung_keeps_its_same_sample_band(&selection, class);

        // The class is the request's: it carries over an escalation, and the
        // top rung's level term is then the class's own model.
        let next = escalate(&selection, 0.0, "test", &|_| 1.0).expect("a tighter level");
        assert_eq!(next.class, class);
        let highest = select_for(class, effective_error_for(top, class) + 1e-9, None, &|_| {
            0.0
        })
        .expect("top");
        assert_eq!(highest.rung, *top);
        assert!(highest.reference.is_none());
        assert_eq!(highest.level, expected.term);
        // At the top the level term is the class's own model, in domain as
        // far as the class goes.
        assert_eq!(highest.applicability(), "unverified");
    }
    // A closed-shell figure does not select for an open-shell job: the same
    // target that admits the cheapest rung for one refuses the other.
    let target = effective_error_for(cheapest, CLOSED) + 1e-9;
    assert!(select_for(CLOSED, target, None, &|_| 0.0).is_ok());
    let open = select_for(OPEN, target, None, &|_| 0.0).expect("a costlier level");
    assert!(open.rung.cost > cheapest.cost);
    let tight = effective_error_for(top, CLOSED) + 1e-9;
    assert!(select_for(CLOSED, tight, None, &|_| 0.0).is_ok());
    let refusal = select_for(OPEN, tight, None, &|_| 0.0).expect_err("open-shell is wider");
    assert_eq!(refusal.code(), "TARGET_UNREACHABLE");
    assert!(
        refusal.to_string().contains("held-out open-shell model"),
        "{refusal}"
    );
    // And the context-free selection is the pooled one.
    let plain: Selection = select(effective_error(cheapest) + 1e-9).expect("select");
    assert_eq!(plain.class, None);
}

/// A synthetic source in the reference rung's name: `closed` closed-shell and
/// `open` open-shell substrates, one formula each.
fn synthetic(quantity: &str, closed: usize, open: usize) -> (Calibration, Vec<Member>) {
    let top = reference_rung();
    let rows: Vec<(String, u32, f64)> = (0..closed)
        .map(|index| (format!("c{index:02}"), 1, 0.001 * index as f64))
        .chain((0..open).map(|index| (format!("o{index:02}"), 2, -0.004 * index as f64)))
        .collect();
    let names: Vec<String> = rows.iter().map(|row| format!("obs {}", row.0)).collect();
    let model = ErrorModel::fit(
        top.method,
        top.basis,
        "W4-11",
        quantity,
        rows.iter().map(|row| row.2).collect(),
        0.9,
    )
    .expect("fit");
    let source = Calibration {
        schema: qemicore_uq::calibration::SCHEMA.into(),
        engine: env!("CARGO_PKG_VERSION").into(),
        reference: "W4-11".into(),
        reference_note: "Synthetic, not chemical validation".into(),
        reactions: names.clone(),
        models: BTreeMap::from([(Calibration::key(top.method, top.basis), model)]),
    };
    let members = rows
        .iter()
        .zip(&names)
        .map(|(row, name)| {
            Member::new(name, &row.0, row.1, &format!("F{}", row.0)).expect("member")
        })
        .collect();
    (source, members)
}

/// A bundle over synthetic residuals, as text and with the sources it replays
/// from: atomization, hydrogenation.
fn synthetic_bundle(closed: usize, open: usize) -> (String, Calibration, Calibration) {
    synthetic_bundle_at(0.9, closed, open)
}

/// [`synthetic_bundle`] with its class models at another nominal coverage.
fn synthetic_bundle_at(
    coverage: f64,
    closed: usize,
    open: usize,
) -> (String, Calibration, Calibration) {
    let (hydrogenation, hydrogenation_members) = synthetic(HYDROGENATION, closed, open);
    let (atomization, atomization_members) = synthetic(ATOMIZATION, closed, open);
    let provenance = Provenance {
        population: "synthetic".into(),
        population_file: SYNTHETIC_SET.file.into(),
        population_blake3: SYNTHETIC_SET.blake3.into(),
        command: "none".into(),
        note: "Synthetic, not chemical validation".into(),
    };
    let bundle = ClassBundle::build(
        &Ctx::new(),
        &Request {
            coverage,
            provenance: &provenance,
            inputs: &[
                Input {
                    source: &hydrogenation,
                    source_file: HYDROGENATION_FILE,
                    units: ResidualUnits::Hartree,
                    members: &hydrogenation_members,
                },
                Input {
                    source: &atomization,
                    source_file: ATOMIZATION_FILE,
                    units: ResidualUnits::Hartree,
                    members: &atomization_members,
                },
            ],
        },
    )
    .expect("bundle");
    (bundle.to_json().expect("json"), atomization, hydrogenation)
}

#[test]
fn a_class_without_a_model_takes_the_pooled_one_by_name_or_is_refused() {
    // Twenty closed-shell formula groups support 0.9 (twelve calibration
    // groups); fifteen open-shell ones do not (nine); together they do.
    let (json, atomization, hydrogenation) = synthetic_bundle(20, 15);
    let models = load(&json, SYNTHETIC_SET, &atomization, &hydrogenation).expect("replay");
    let closed = models
        .get(HYDROGENATION, Class::ClosedShell)
        .expect("closed");
    let pooled = models.get(HYDROGENATION, Class::Pooled).expect("pooled");
    let open = models
        .get(HYDROGENATION, Class::OpenShell)
        .expect("fallback");
    assert_eq!(
        (closed.used, closed.fallback.as_ref()),
        (Class::ClosedShell, None)
    );
    assert_eq!(
        (open.requested, open.used),
        (Class::OpenShell, Class::Pooled)
    );
    // The open-shell job gets the pooled term, bit for bit, and is told so.
    assert_eq!(open.term, pooled.term);
    assert_eq!(open.evidence, pooled.evidence);
    let why = open.fallback.as_deref().expect("the reason");
    assert!(
        why.contains("open-shell class has no held-out model"),
        "{why}"
    );
    assert!(why.contains("9 calibration formula groups"), "{why}");
    let recorded = reason(open, OPEN, FILE);
    for part in [
        "the job is open-shell",
        "the held-out pooled model is applied because",
        "open-shell class has no held-out model",
        "not a statement about that class",
    ] {
        assert!(recorded.contains(part), "{part}: {recorded}");
    }
    // The closed-shell record names no fallback.
    assert!(!reason(closed, CLOSED, FILE).contains("because"));
    // A stored fallback term is found under the class that asked for it.
    assert_eq!(models.find(&open.term, Class::OpenShell), Some(open));
    assert_eq!(models.find(&open.term, Class::Pooled), Some(pooled));
    let mut widened = open.term.clone();
    widened.plus *= 0.5;
    assert_eq!(models.find(&widened, Class::OpenShell), None);

    // Twelve closed-shell groups alone support 0.9 nowhere: seven calibration
    // groups in the class and in the pool. No figure exists, for any class.
    let (json, atomization, hydrogenation) = synthetic_bundle(12, 0);
    let models = load(&json, SYNTHETIC_SET, &atomization, &hydrogenation).expect("replay");
    for class in Class::ALL {
        let refusal = models.get(HYDROGENATION, class).expect_err("no model");
        assert_eq!(refusal.code(), "INVALID_INPUT");
        assert!(
            refusal.to_string().contains("no width is reported"),
            "{refusal}"
        );
    }

    // A bundle for another level, from another engine, or whose residuals are
    // not the ones supplied, is not loaded at all.
    let (json, atomization, hydrogenation) = synthetic_bundle(20, 15);
    let mut foreign = hydrogenation.clone();
    foreign.engine = "0.0.0-other".into();
    assert!(load(&json, SYNTHETIC_SET, &atomization, &foreign).is_err());
    let mut moved = hydrogenation.clone();
    let model = moved.models.values_mut().next().expect("model");
    model.residuals[3] += 1e-9;
    assert!(load(&json, SYNTHETIC_SET, &atomization, &moved).is_err());
    assert!(load(&json, SYNTHETIC_SET, &hydrogenation, &atomization).is_err());
    let other_level = json.replace("MP2/cc-pV[DT]Z", "MP2/cc-pVTZ");
    assert!(load(&other_level, SYNTHETIC_SET, &atomization, &hydrogenation).is_err());
    assert!(load("{}", SYNTHETIC_SET, &atomization, &hydrogenation).is_err());
}

/// The vendored bundle refitted at another nominal coverage from the same
/// vendored residuals, labels and provenance: what `calibrate --set
/// w4-11-classes --coverage` would write.
fn vendored_at(coverage: f64) -> String {
    let ctx = Ctx::new();
    let vendored = ClassBundle::from_json(
        &ctx,
        VENDORED,
        &[
            (ATOMIZATION_FILE, &*W4),
            (HYDROGENATION_FILE, &*W4_HYDROGENATION),
        ],
    )
    .expect("the vendored bundle replays");
    let records = vendored.quantities();
    let inputs = [
        (HYDROGENATION, &*W4_HYDROGENATION, HYDROGENATION_FILE),
        (ATOMIZATION, &*W4, ATOMIZATION_FILE),
    ]
    .map(|(quantity, source, source_file)| Input {
        source,
        source_file,
        units: ResidualUnits::Hartree,
        members: &records[quantity].members,
    });
    ClassBundle::build(
        &ctx,
        &Request {
            coverage,
            provenance: vendored.provenance(),
            inputs: &inputs,
        },
    )
    .expect("a refit")
    .to_json()
    .expect("json")
}

/// **A bundle from another set, or at another coverage, is not loaded.** The
/// replay alone accepts both: each is internally consistent. The set is
/// identified by the hash of its bytes, which this test computes from the
/// file itself; the coverage must be that of the bands the figure is added
/// to.
#[test]
fn a_bundle_from_another_set_or_at_another_coverage_is_not_loaded() {
    // This build's set is the vendored file, by its own bytes.
    let set = vendored_set().expect("the envelope names the set");
    assert_eq!(set.file, "data/benchmarks/w4-11.json");
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let bytes = std::fs::read(root.join(set.file)).expect("the vendored set");
    assert_eq!(blake3::hash(&bytes).to_hex().as_str(), set.blake3);
    assert!(load(VENDORED, set, &W4, &W4_HYDROGENATION).is_ok());

    // The same bundle against a set of other bytes, or of another name.
    for other in [
        SetIdentity {
            file: set.file,
            blake3: SYNTHETIC_SET.blake3,
        },
        SetIdentity {
            file: "data/benchmarks/another.json",
            blake3: set.blake3,
        },
    ] {
        let refusal = load(VENDORED, other, &W4, &W4_HYDROGENATION).expect_err("another set");
        assert_eq!(refusal.code(), "INVALID_INPUT");
        let message = refusal.to_string();
        assert!(
            message.contains("its labels are another set's"),
            "{message}"
        );
        assert!(message.contains(other.blake3), "{message}");
    }
    // A bundle that records another hash, replayed against this build's set.
    let rehashed = VENDORED.replace(set.blake3, SYNTHETIC_SET.blake3);
    assert_ne!(rehashed, VENDORED);
    assert!(load(&rehashed, set, &W4, &W4_HYDROGENATION).is_err());

    // The vendored residuals refitted at 0.9 are the vendored file, and at
    // 0.8 a bundle the replay accepts and the contract does not: its figures
    // would be added to 90% bands.
    assert_eq!(vendored_at(0.9) + "\n", VENDORED);
    let looser = vendored_at(0.8);
    let replayed = ClassBundle::from_json(
        &Ctx::new(),
        &looser,
        &[
            (ATOMIZATION_FILE, &*W4),
            (HYDROGENATION_FILE, &*W4_HYDROGENATION),
        ],
    )
    .expect("the replay accepts a consistent bundle at any coverage");
    assert_eq!(replayed.coverage().to_bits(), 0.8_f64.to_bits());
    let narrower = replayed
        .adopt(HYDROGENATION, Class::OpenShell)
        .expect("an 80% model")
        .estimate
        .prediction()
        .half_width;
    let open = INDEPENDENT
        .iter()
        .find(|row| row.0 == HYDROGENATION && row.1 == Class::OpenShell)
        .expect("row");
    assert!(narrower < open.3, "{narrower:e} {:e}", open.3);
    let refusal = load(&looser, set, &W4, &W4_HYDROGENATION).expect_err("80% on 90% bands");
    assert_eq!(refusal.code(), "INVALID_INPUT");
    let message = refusal.to_string();
    assert!(message.contains("nominal coverage 0.8"), "{message}");
    assert!(message.contains("must be at one level"), "{message}");
    // Every band a class figure is added to is at the binary 0.9.
    for rung in LADDER
        .iter()
        .filter(|rung| *rung != reference_rung() && !crate::contract::is_composite(rung))
    {
        let band = calibration_for(rung)
            .model(rung.model_method(), rung.basis)
            .expect("a ladder model");
        assert_eq!(band.coverage.to_bits(), 0.9_f64.to_bits());
    }
    // The same for a synthetic bundle, whose set matches.
    let (json, atomization, hydrogenation) = synthetic_bundle_at(0.8, 20, 15);
    let refusal =
        load(&json, SYNTHETIC_SET, &atomization, &hydrogenation).expect_err("another coverage");
    assert!(
        refusal.to_string().contains("nominal coverage 0.8"),
        "{refusal}"
    );
}

/// **The atomization figure is beside the composed one, not a worst case.**
/// By the independently computed intervals it is the wider of the two for
/// closed-shell and pooled substrates and the narrower for open-shell ones;
/// selection composes the hydrogenation figure in every class, which for an
/// open-shell job is the wider.
#[test]
fn the_atomization_figure_is_reported_beside_and_is_not_the_wider_in_every_class() {
    let independent = |quantity: &str, class: Class| {
        let (.., median, half_width) = INDEPENDENT
            .iter()
            .find(|row| row.0 == quantity && row.1 == class)
            .expect("row");
        (median + half_width).max(half_width - median)
    };
    let models = models().expect("the vendored bundle replays");
    for (class, job, atomization_is_wider) in [
        (Class::ClosedShell, CLOSED, true),
        (Class::Pooled, None, true),
        (Class::OpenShell, OPEN, false),
    ] {
        let (composed, beside) = (
            independent(HYDROGENATION, class),
            independent(ATOMIZATION, class),
        );
        assert_eq!(beside > composed, atomization_is_wider, "{}", class.label());
        let width = |quantity| models.get(quantity, class).expect("model").width();
        assert_eq!(
            width(ATOMIZATION) > width(HYDROGENATION),
            atomization_is_wider
        );
        // The figure selected on is the hydrogenation one, wider or not.
        assert!((reference_error_for(job) - composed).abs() <= 1e-15);
        assert_eq!(
            atomization(job).expect("model").width().to_bits(),
            width(ATOMIZATION).to_bits()
        );
    }
    let document = capabilities();
    assert!(document.get("worst_case_quantity").is_none());
    let said = document["also_reported_quantity_is"]
        .as_str()
        .expect("text");
    for part in [
        "never composed",
        "narrower for open-shell",
        "not a worst case",
    ] {
        assert!(said.contains(part), "{part}: {said}");
    }
    let held = document["labels_held_to_the_set_by"]
        .as_str()
        .expect("text");
    assert!(held.contains("not by this reader"), "{held}");
}

/// **A refusal names the model it was refused on.** An open-shell job asking
/// for 30 kcal/mol is not asking for chemical accuracy, and a level measured
/// against the reference rung is not uncalibrated: the refusal says neither.
#[test]
fn a_refusal_names_the_model_it_was_refused_on() {
    let target = parse_target("30 kcal/mol").expect("target");
    assert!(reference_error_for(CLOSED) < target && target < reference_error_for(OPEN));
    assert!(select_for(CLOSED, target, None, &|_| 0.0).is_ok());
    let refusal = select_for(OPEN, target, None, &|_| 0.0).expect_err("below the class's model");
    assert_eq!(refusal.code(), "TARGET_UNREACHABLE");
    let message = refusal.to_string();
    for part in [
        "MP2/cc-pV[DT]Z is the most accurate eligible level",
        "held-out open-shell model",
        "The coupled-cluster composite (CCSD(T)/cc-pVDZ with the MP2 focal-point correction",
        "is not eligible for this job: it runs on closed-shell molecules",
        "Pin a method explicitly",
    ] {
        assert!(message.contains(part), "{part}: {message}");
    }
    assert!(!message.contains("Chemical accuracy needs"), "{message}");

    // With the reference rung and the composite above it out of reach, the
    // most accurate eligible level is one measured against the reference:
    // its claim is its band plus the class's reference model, and is
    // described as that.
    let top = reference_rung();
    let measured_alone = |rung: &Rung| rung == top || crate::contract::is_composite(rung);
    let without_top = |rung: &Rung| {
        if measured_alone(rung) {
            f64::INFINITY
        } else {
            0.0
        }
    };
    let tightest = LADDER
        .iter()
        .filter(|rung| !measured_alone(rung))
        .min_by(|a, b| effective_error_for(a, CLOSED).total_cmp(&effective_error_for(b, CLOSED)))
        .expect("a lower rung");
    let tight = parse_target("1 kcal/mol").expect("target");
    let refusal = select_for(CLOSED, tight, None, &without_top).expect_err("chemical accuracy");
    let message = refusal.to_string();
    for part in [
        format!(
            "{}/{} is the most accurate eligible level",
            tightest.model_method(),
            tightest.basis
        ),
        "its same-sample band against MP2/cc-pV[DT]Z plus that reference's own error: held-out \
         closed-shell model"
            .to_owned(),
    ] {
        assert!(message.contains(&part), "{part}: {message}");
    }
    assert!(!message.contains("(uncalibrated)"), "{message}");
}

fn contracted(mult: u32, target: f64) -> JobSpec {
    // The cheapest rung is all these jobs run: the cache guard is what is
    // under test, not the chemistry.
    spec(
        &serde_json::json!({
            "mol": {"geom": "H 0 0 0\nH 0 0 0.74", "mult": mult},
            "task": {"target": format!("{target:.15} Ha")},
            "engine": {"stability": {"mode": "off"}}
        })
        .to_string(),
    )
}

#[test]
fn a_stored_contract_from_before_the_class_models_is_recomputed() {
    let cheapest = LADDER.iter().min_by_key(|rung| rung.cost).expect("ladder");
    // Loose enough that the run's own terms do not push it up the ladder.
    let job = contracted(1, effective_error_for(cheapest, CLOSED) + 0.01);
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().expect("store");
    let first = execute_cached(&ctx, &job, Some(&mut store)).expect("run");
    assert!(first.error.is_none(), "{:?}", first.error);
    let contract = first.plan.contract.clone().expect("contract");
    assert!(!contract.coverage_verified);
    let stored = contract.reference.as_ref().expect("reference term");
    let info = stored.calibration.as_ref().expect("record");
    // H2 is a closed shell of the first row: the reference term is that row
    // class's model.
    assert_eq!(
        info.estimator.as_ref().expect("estimator").system_class,
        qemicore_uq::calibration::closed_row::system_class(crate::contract::Row::FirstRow)
    );
    assert!(info.split_artifact.is_some());
    assert!(
        execute_cached(&ctx, &job, Some(&mut store))
            .expect("hit")
            .run
            .cached
    );
    let key = CacheKey::of(&job).expect("key");
    let mut same_sample = super::super::unverified_contract_term(
        super::super::estimator::term(
            &ctx,
            super::super::estimator::Dataset::Hydrogenation,
            "MP2",
            "cc-pV[DT]Z",
            None,
        )
        .expect("estimate")
        .expect("the same-sample model"),
    );
    // With this build's geometry-screen record on it, so that it is the
    // missing class model, not the screen, that finds it stale.
    same_sample
        .calibration
        .as_mut()
        .expect("record")
        .reasons
        .extend(
            info.reasons
                .iter()
                .filter(|reason| reason.starts_with("bonded-distance screen"))
                .cloned(),
        );
    // The estimator guard alone finds it stale: it reproduces the vendored
    // file bit for bit and is still not a term this build writes.
    assert!(crate::contract::envelope::is_recorded(&same_sample));
    assert!(!estimator_is_current(&ctx, &same_sample, None));
    let open = reference(OPEN).expect("open model").term.clone();
    for mutation in 0..5 {
        let mut stale = first.clone();
        let stored = stale.plan.contract.as_mut().expect("contract");
        let term = stored.reference.as_mut().expect("reference term");
        match mutation {
            // What a build before this one stored: the pooled same-sample band.
            0 => *term = same_sample.clone(),
            // Another class's model on this job.
            1 => {
                term.minus = open.minus;
                term.plus = open.plus;
                term.calibration.as_mut().expect("record").estimator =
                    open.calibration.as_ref().expect("record").estimator.clone();
            }
            // The class record removed, or the artifact record, or the width
            // tightened by one bit.
            2 => term
                .calibration
                .as_mut()
                .expect("record")
                .reasons
                .retain(|reason| {
                    // The job's reference term is its row class's model, whose
                    // record is the row reader's.
                    !reason.starts_with(MARKER) && !reason.starts_with("row-class model")
                }),
            3 => term.calibration.as_mut().expect("record").split_artifact = None,
            _ => term.plus = f64::from_bits(term.plus.to_bits() - 1),
        }
        store.record(&key, &stale, None).expect("store");
        let refreshed = execute_cached(&ctx, &job, Some(&mut store)).expect("rerun");
        assert!(!refreshed.run.cached, "mutation {mutation}");
        assert_eq!(refreshed.run.id, first.run.id);
        assert_eq!(refreshed.energy, first.energy);
        assert_eq!(refreshed.plan.contract, first.plan.contract);
        assert_eq!(refreshed.plan.rationale, first.plan.rationale);
    }
}

#[test]
fn capabilities_report_the_replayed_figures() {
    let document = capabilities();
    assert_eq!(document["artifact"], FILE);
    assert_eq!(document["rule"], RULE);
    assert_eq!(document["partition"], PARTITION);
    for claim in [
        "chemical_classifier",
        "single_reference_diagnostic",
        "raises_status",
        "job_coverage_certified",
    ] {
        assert_eq!(document[claim], false, "{claim}");
    }
    let kcal = |hartree: f64| Energy::hartree(hartree).as_kcal_per_mol();
    for (quantity, class, median, half_width) in INDEPENDENT {
        let block = if quantity == HYDROGENATION {
            &document["composed_quantity"][quantity]
        } else {
            &document["also_reported_quantity"][quantity]
        };
        let key = match class {
            Class::ClosedShell => "closed_shell",
            Class::OpenShell => "open_shell",
            Class::Pooled => "pooled",
        };
        let entry = &block[key];
        assert_eq!(entry["model"], class.label());
        assert!(entry["fallback"].is_null());
        let plus = entry["plus_kcal_mol"].as_f64().expect("number");
        let minus = entry["minus_kcal_mol"].as_f64().expect("number");
        assert!((plus - kcal((half_width - median).max(0.0))).abs() < 1e-9);
        assert!((minus - kcal((median + half_width).max(0.0))).abs() < 1e-9);
    }
}

/// **A remediation's numbers are the job's class's.** The target suggested
/// for an unreadable one, and the loosened target for an unreachable one, are
/// each a target the job's own class meets: applying the patch resolves.
#[test]
fn remediations_suggest_targets_the_job_s_own_class_meets() {
    let target_of = |remedies: &[qemicore_common::schema::remediation::Remediation]| {
        remedies
            .iter()
            .filter_map(|remedy| remedy.patch_ops())
            .flatten()
            .find(|op| op.path == "/task/target" && op.value.is_some())
            .and_then(|op| op.value.as_ref()?.as_str().map(str::to_owned))
            .expect("a patched target")
    };
    for (geom, mult, class) in [
        ("O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587", 1, CLOSED),
        ("O 0 0 0\nH 0 0 0.97", 2, OPEN),
    ] {
        let job = |target: &str| {
            spec(
                &serde_json::json!({
                    "mol": {"geom": geom, "mult": mult},
                    "task": {"target": target}
                })
                .to_string(),
            )
        };
        // An unreadable target: the example is one the class reaches.
        let unreadable = job("very accurate");
        let refusal = crate::settings::resolve(&unreadable)
            .err()
            .expect("unreadable");
        let example = target_of(&crate::remediation::for_error(&refusal, &unreadable));
        let parsed = crate::contract::parse_target(&example).expect("a readable target");
        assert!(
            parsed >= reference_error_for(class),
            "{example} is tighter than the {class:?} reference figure"
        );
        if class == CLOSED {
            assert_eq!(example, "25 kcal/mol");
        } else {
            // 25 kcal/mol is below the open-shell figure and would be refused.
            assert!(parsed > crate::contract::parse_target("25 kcal/mol").expect("target"));
        }
        let resolved = crate::settings::resolve(&job(&example)).expect("the patch resolves");
        assert_eq!(resolved.contract.expect("contract").class, class);
        // An unreachable target: the loosened one is the class's own floor,
        // which for a closed shell is the coupled-cluster composite's model
        // and for an open shell, which has no composite, the reference
        // rung's.
        let (floor, top) = if class == CLOSED {
            // The composite's model for the job's row class as well.
            (
                crate::contract::effective_error_in(
                    &crate::contract::COMPOSITE,
                    crate::contract::JobClass::of(&job("1 kcal/mol")),
                ),
                crate::contract::COMPOSITE,
            )
        } else {
            (reference_error_for(class), *reference_rung())
        };
        let tight = job("1 kcal/mol");
        let refusal = crate::settings::resolve(&tight).err().expect("unreachable");
        assert_eq!(refusal.code(), "TARGET_UNREACHABLE");
        let loosened = target_of(&crate::remediation::for_error(&refusal, &tight));
        let parsed = crate::contract::parse_target(&loosened).expect("a readable target");
        assert!(parsed >= floor, "{loosened}");
        assert!(
            parsed - floor < crate::contract::parse_target("0.3 kcal/mol").expect("target"),
            "{loosened} is the class's floor, rounded up"
        );
        let resolved = crate::settings::resolve(&job(&loosened)).expect("the patch resolves");
        assert_eq!(resolved.contract.expect("contract").rung, top);
    }
}

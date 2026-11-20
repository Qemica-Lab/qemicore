//! The property readout against the classical stack, exactly.
//!
//! - The cross-crate fixture: on the committed configuration-interaction
//!   state, the exact expectation value of every operator of the committed
//!   operator file is the property the classical routines computed from the
//!   same state's AO density. Nothing in that reference passed through this
//!   crate.
//! - The mapping on states the classical stack never produces — complex,
//!   without definite particle number or spin — against the one-particle
//!   matrix by direct fermionic action on occupation bit strings.
//! - The file contract as this crate reads it, and the refusal of a file
//!   that does not belong to the Hamiltonian it is used with.

mod property_support;
mod support;

use property_support::{fixture, placeholder_hash, small_document, small_file};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_estim::property::{
    self, CONTRACTION, Estimator, Expected, Options, PRUNE_THRESHOLD, PropertyOperator, SCHEMA,
    Sector,
};
use qemicore_sim::rng::SplitMix64;
use qemicore_tensor::dense::Matrix;
use serde_json::{Value, json};
use support::{direct_one, random_state};

fn invalid<T: std::fmt::Debug>(result: Result<T, QError>, needle: &str) {
    match result {
        Err(QError::InvalidInput { message, .. }) => {
            assert!(message.contains(needle), "{message:?} lacks {needle:?}");
        }
        other => panic!("expected InvalidInput containing {needle:?}, got {other:?}"),
    }
}

#[test]
fn exact_expectations_are_the_classical_property_values() {
    let ctx = Ctx::new();
    let fixture = fixture();
    let report = property::run(
        &ctx,
        &fixture.state,
        &fixture.file,
        &Options::new(Estimator::Exact),
    )
    .expect("exact readout");
    assert_eq!(report.properties.len(), 29);
    assert_eq!(fixture.reference.len(), 29);
    assert_eq!(
        (report.estimator, report.qubits, report.shots),
        ("exact", 8, 0)
    );
    assert!(report.covariance.is_none() && report.joint_account.is_none());
    for (property, operator) in report.properties.iter().zip(&fixture.file.operators) {
        let expected = fixture.reference[&property.name];
        assert!(
            (property.value - expected).abs() < 1e-10,
            "{}: readout {}, classical {expected}",
            property.name,
            property.value
        );
        assert_eq!(property.standard_error.to_bits(), 0.0f64.to_bits());
        // The constant is the file's, labelled, and added back exactly once.
        assert_eq!(property.constant.to_bits(), operator.constant.to_bits());
        assert_eq!(
            property.frozen_core.to_bits(),
            operator.frozen_core.to_bits()
        );
        assert!((property.measured + property.constant - property.value).abs() < 1e-13);
        assert_eq!(property.units, operator.units);
        assert!(property.pruned_weight < 16.0 * PRUNE_THRESHOLD);
        assert!(property.account.is_none());
    }

    // The values a chemist would read off, as conservation laws: nine
    // electrons, a doublet, charges summing to the molecular charge.
    let value = |name: &str| {
        report
            .properties
            .iter()
            .find(|p| p.name == name)
            .unwrap_or_else(|| panic!("no property {name}"))
            .value
    };
    assert!((value("electrons") - 9.0).abs() < 1e-10);
    assert!((value("spin_z") - 0.5).abs() < 1e-10);
    for scheme in ["mulliken", "lowdin"] {
        let charge: f64 = (0..3).map(|a| value(&format!("{scheme}_charge_{a}"))).sum();
        let spin: f64 = (0..3).map(|a| value(&format!("{scheme}_spin_{a}"))).sum();
        assert!(
            (charge - 1.0).abs() < 1e-10,
            "{scheme} charges sum to {charge}"
        );
        assert!((spin - 1.0).abs() < 1e-10, "{scheme} spins sum to {spin}");
    }
    // The frozen core is most of the oxygen population's constant, and the
    // spin operators have none.
    let oxygen = fixture.file.get("mulliken_population_0").unwrap();
    assert!(oxygen.frozen_core > 3.0);
    assert_eq!(oxygen.constant.to_bits(), oxygen.frozen_core.to_bits());
    let spin = fixture.file.get("mulliken_spin_0").unwrap();
    assert!(spin.constant.abs() < f64::MIN_POSITIVE);
}

/// A random symmetric matrix with entries in `(-1, 1)`.
fn random_symmetric(rng: &mut SplitMix64, m: usize) -> Matrix<f64> {
    let mut out = Matrix::zeros(m, m);
    for p in 0..m {
        for q in p..m {
            let value = 2.0 * rng.next_f64() - 1.0;
            out.set(p, q, value);
            out.set(q, p, value);
        }
    }
    out
}

#[test]
fn the_mapping_is_the_fermionic_operator_on_any_state() {
    let mut rng = SplitMix64::new(0x9909_0001);
    let m = 3;
    let ladders = property::ladders(m).unwrap();
    for _ in 0..4 {
        // Complex amplitudes over the whole Fock space: no particle number,
        // no spin projection, no reality.
        let state = random_state(&mut rng, 2 * m);
        let one = direct_one(state.amplitudes(), 2 * m);
        let operator = PropertyOperator {
            name: "random".into(),
            units: "arbitrary".into(),
            alpha: random_symmetric(&mut rng, m),
            beta: random_symmetric(&mut rng, m),
            constant: rng.next_f64() - 0.5,
            frozen_core: 0.0,
            origin: None,
        };
        // constant + Σ_pq (α_pq ⟨a†_pα a_qα⟩ + β_pq ⟨a†_pβ a_qβ⟩), with
        // ⟨a†_i a_j⟩ = D[j,i] from ladder operators applied to bit strings.
        let mut expected = operator.constant;
        for p in 0..m {
            for q in 0..m {
                let d = |spin: usize| one[(2 * q + spin) * 2 * m + 2 * p + spin];
                expected += operator.alpha.get(p, q) * d(0).re + operator.beta.get(p, q) * d(1).re;
                // The imaginary parts cancel between (p,q) and (q,p); each
                // alone does not vanish on a complex state.
                assert!(p == q || d(0).im.abs() > 1e-6);
            }
        }
        let mapped = operator.observable(&ladders).unwrap();
        let value = mapped.observable.exact(&state).unwrap();
        assert!(
            (value - expected).abs() < 1e-12,
            "{value} against {expected}"
        );
        assert!(mapped.pruned_weight < f64::MIN_POSITIVE);
        // 2m single-Z strings and 2 strings for each of the 2·C(m,2)
        // same-spin pairs.
        assert_eq!(mapped.observable.terms().len(), 2 * m + 2 * m * (m - 1));
    }

    // An element at the pruning threshold is left out and its weight
    // reported; one just above it is measured.
    let mut alpha = Matrix::zeros(m, m);
    alpha.set(0, 0, 1.0);
    alpha.set(0, 2, PRUNE_THRESHOLD);
    alpha.set(2, 0, PRUNE_THRESHOLD);
    let mut operator = PropertyOperator {
        name: "pruned".into(),
        units: "arbitrary".into(),
        alpha,
        beta: Matrix::zeros(m, m),
        constant: 0.0,
        frozen_core: 0.0,
        origin: None,
    };
    let mapped = operator.observable(&ladders).unwrap();
    assert_eq!(mapped.observable.terms().len(), 1);
    assert!((mapped.pruned_weight - 2.0 * PRUNE_THRESHOLD).abs() < 1e-25);
    operator.alpha.set(0, 2, 2.0 * PRUNE_THRESHOLD);
    operator.alpha.set(2, 0, 2.0 * PRUNE_THRESHOLD);
    let mapped = operator.observable(&ladders).unwrap();
    assert_eq!(mapped.observable.terms().len(), 3);
    assert!(mapped.pruned_weight < f64::MIN_POSITIVE);

    // A block of the wrong size, a nonfinite one and an asymmetric one.
    operator.alpha = Matrix::zeros(2, 2);
    invalid(operator.observable(&ladders), "not a finite 3x3");
    operator.alpha = Matrix::zeros(m, m);
    operator.alpha.set(1, 1, f64::NAN);
    invalid(operator.observable(&ladders), "not a finite 3x3");
    operator.alpha = Matrix::zeros(m, m);
    operator.alpha.set(0, 1, 0.5);
    invalid(operator.observable(&ladders), "not symmetric");
}

#[test]
fn both_crates_read_the_same_document() {
    let fixture = fixture();
    let file = &fixture.file;
    assert_eq!((file.orbitals, file.core_orbitals), (4, 2));
    assert_eq!(file.sector, Sector { alpha: 3, beta: 2 });
    let names: Vec<&str> = file.operators.iter().map(|o| o.name.as_str()).collect();
    assert_eq!(
        &names[..5],
        &["electrons", "spin_z", "dipole_x", "dipole_y", "dipole_z"]
    );
    assert_eq!(names[11], "mulliken_population_0");
    assert_eq!(names[28], "lowdin_spin_2");
    // The document states its schema and its contraction in the words this
    // crate holds; the two constants are the contract.
    let document: Value = serde_json::from_str(&fixture.text).unwrap();
    assert_eq!(document["schema"], SCHEMA);
    assert_eq!(document["contraction"], CONTRACTION);
    // Every number is the double the writer held: each matrix element
    // re-serialises to the text it was read from.
    let operator = &document["operators"][4];
    assert_eq!(operator["name"], "dipole_z");
    for p in 0..4 {
        for q in 0..4 {
            let written = operator["alpha"][p][q].as_f64().unwrap();
            assert_eq!(
                written.to_bits(),
                file.operators[4].alpha.get(p, q).to_bits()
            );
        }
    }
    assert_eq!(file.operators[4].units, "e*bohr");
    let origin = file.operators[4].origin.expect("a dipole has an origin");
    assert_eq!(
        origin[0].to_bits(),
        operator["origin"][0].as_f64().unwrap().to_bits()
    );
    // A spin operator is its population with the β block negated.
    let (population, spin) = (
        file.get("lowdin_population_1").unwrap(),
        file.get("lowdin_spin_1").unwrap(),
    );
    for p in 0..4 {
        for q in 0..4 {
            let (a, b) = (spin.alpha.get(p, q), population.alpha.get(p, q));
            assert_eq!(a.to_bits(), b.to_bits());
            let (a, b) = (spin.beta.get(p, q), -population.beta.get(p, q));
            assert!((a - b).abs() < f64::MIN_POSITIVE);
        }
    }
}

#[test]
fn a_file_is_refused_unless_it_belongs_to_the_hamiltonian() {
    let fixture = fixture();
    let file = &fixture.file;
    // What a caller holding the FCIDUMP knows: NORB, NELEC and MS2 from its
    // header, and its text.
    assert!(
        fixture
            .fcidump
            .starts_with(" &FCI NORB=  4,NELEC=  5,MS2=  1,")
    );
    let expected = Expected {
        orbitals: Some(4),
        sector: Some(Sector { alpha: 3, beta: 2 }),
        orbital_hash: Some(&file.orbital_hash),
        fcidump: Some(&fixture.fcidump),
    };
    file.check(&expected)
        .expect("the fixture's own Hamiltonian");
    file.check(&Expected::default()).expect("nothing to check");
    assert_eq!(
        file.fcidump_hash.as_deref(),
        Some(property::fcidump_hash(&fixture.fcidump).unwrap().as_str())
    );

    // Another orbital count.
    invalid(
        file.check(&Expected {
            orbitals: Some(5),
            ..expected
        }),
        "4 active orbitals and the Hamiltonian over 5",
    );
    // Another sector: the neutral molecule's.
    invalid(
        file.check(&Expected {
            sector: Some(Sector { alpha: 3, beta: 3 }),
            ..expected
        }),
        "3 alpha and 2 beta",
    );
    // Other orbitals.
    let other = placeholder_hash('0');
    invalid(
        file.check(&Expected {
            orbital_hash: Some(&other),
            ..expected
        }),
        "plausible wrong number",
    );
    // Another Hamiltonian: one integral changed in its last digit, and a
    // single added newline.
    let altered = fixture.fcidump.replacen("E-1 ", "E-2 ", 1);
    assert_ne!(altered, fixture.fcidump);
    for text in [altered, format!("{}\n", fixture.fcidump)] {
        invalid(
            file.check(&Expected {
                fcidump: Some(&text),
                ..expected
            }),
            "written beside an FCIDUMP with hash",
        );
    }
    // A file that records no FCIDUMP hash cannot be shown to belong.
    let mut unsigned = file.clone();
    unsigned.fcidump_hash = None;
    invalid(unsigned.check(&expected), "records no FCIDUMP hash");
    unsigned
        .check(&Expected {
            fcidump: None,
            ..expected
        })
        .expect("without a text there is nothing to compare");

    // A state on another register is refused by the readout itself.
    let ctx = Ctx::new();
    let small = support::h2(&ctx);
    invalid(
        property::run(&ctx, &small.state, file, &Options::new(Estimator::Exact)),
        "8 qubits, and the state is on 4",
    );
    // An unknown operator name, with the names that exist.
    invalid(file.get("dipole_w"), "dipole_z");
    invalid(file.select(&["dipole_z", "charge"]), "there is no operator");
    invalid(file.select(&["dipole_z", "dipole_z"]), "named twice");
    invalid(file.select(&[]), "no operator is named");
    let chosen = file.select(&["dipole_z", "electrons"]).unwrap();
    assert_eq!(chosen.operators.len(), 2);
    assert_eq!(chosen.orbital_hash, file.orbital_hash);
    chosen
        .check(&expected)
        .expect("a selection keeps the hashes");
}

fn refused(document: &Value) -> String {
    match property::read(&document.to_string()) {
        Ok(_) => panic!("accepted: {document}"),
        Err(error) => {
            assert!(
                matches!(error.code(), "INVALID_INPUT" | "UNSUPPORTED"),
                "{error:?}"
            );
            format!("{error:?}")
        }
    }
}

#[test]
fn malformed_files_are_refused() {
    let good = small_document();
    assert_eq!(small_file().operators.len(), 3);
    let edit = |change: &dyn Fn(&mut Value)| {
        let mut copy = good.clone();
        change(&mut copy);
        refused(&copy)
    };
    assert!(matches!(
        property::read("{ not json"),
        Err(QError::InvalidInput { .. })
    ));
    assert!(edit(&|d| d["schema"] = json!("qemicore.active-operators/2")).contains("schema"));
    assert!(
        edit(&|d| d["contraction"] = json!("value = sum_pq O[p][q] D[p][q]"))
            .contains("refused rather than reinterpreted")
    );
    // Unknown and missing fields, at both levels.
    edit(&|d| d["comment"] = json!("extra"));
    edit(&|d| d["operators"][0]["weight"] = json!(1.0));
    edit(&|d| {
        d.as_object_mut().unwrap().remove("sector");
    });
    edit(&|d| {
        d["operators"][1]
            .as_object_mut()
            .unwrap()
            .remove("frozen_core");
    });
    // Shapes.
    assert!(edit(&|d| d["orbitals"] = json!(3)).contains("3 rows of 3"));
    assert!(edit(&|d| d["sector"]["beta"] = json!(3)).contains("do not fit"));
    edit(&|d| d["orbitals"] = json!(0));
    assert!(
        edit(&|d| d["orbitals"] = json!(property::MAX_FILE_ORBITALS + 1)).contains("Unsupported")
    );
    edit(&|d| d["operators"][0]["alpha"][1] = json!([0.4]));
    // An operator that is not Hermitian.
    assert!(edit(&|d| d["operators"][0]["beta"][0][1] = json!(0.41)).contains("not symmetric"));
    edit(&|d| d["operators"][0]["alpha"][0][0] = json!("a third"));
    edit(&|d| d["operators"][0]["constant"] = json!(null));
    // Hashes, names, emptiness.
    assert!(edit(&|d| d["orbital_hash"] = json!("abc")).contains("hexadecimal"));
    edit(&|d| d["fcidump_hash"] = json!("G".repeat(64)));
    edit(&|d| d["operators"] = json!([]));
    edit(&|d| d["operators"][2]["name"] = json!(""));
    assert!(edit(&|d| d["operators"][2]["name"] = json!("mixing")).contains("used twice"));
}

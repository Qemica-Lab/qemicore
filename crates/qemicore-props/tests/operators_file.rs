//! The operator file: the committed cross-crate fixture, the bit-for-bit
//! round trip, and the refusals of a malformed document.
//!
//! # The fixture
//!
//! `tests/fixtures/h2o_cation_cas54.*` is the reference both sides of the
//! contract are tested against — this crate here, and the measurement layer
//! in `qemicore-estim/tests/property_*.rs`, which reads the same files by a
//! relative path:
//!
//! - `.operators.json` — the document under test: every exported property of
//!   the water cation over a CAS(5,4) with two frozen orbitals and the
//!   highest virtual discarded, in the neutral molecule's restricted
//!   Hartree–Fock orbitals (STO-3G);
//! - `.state.json` — the configuration-interaction ground state of the
//!   doublet sector in that active space, as determinants and amplitudes,
//!   and the value of every property computed by this crate's density-based
//!   routines from the state's total AO density;
//! - `.fcidump` — the active-space Hamiltonian the state is the ground state
//!   of, whose hash the document records.
//!
//! The files are regenerated with
//! `QEMICORE_WRITE_FIXTURES=1 cargo test -p qemicore-props --test operators_file`.
//! Without the variable the test regenerates them in memory and checks the
//! committed ones against that, up to the signs of orbitals and of the state
//! vector, which no property depends on.

mod operators_support;

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;

use operators_support::{Water, ao_densities, reference_values};
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::ActiveHamiltonian;
use qemicore_corr::casci;
use qemicore_props::operators::{
    self, ActiveOperator, CONTRACTION, MAX_ACTIVE_ORBITALS, MAX_OPERATORS, OperatorSet, Request,
    SCHEMA, Sector, fcidump_hash,
};
use qemicore_tensor::dense::Matrix;
use serde_json::{Value, json};

const CORE: [usize; 2] = [0, 1];
const ACTIVE: [usize; 4] = [2, 3, 4, 5];
const SECTOR: Sector = Sector { alpha: 3, beta: 2 };

fn fixture_path(extension: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(format!("h2o_cation_cas54.{extension}"))
}

/// The FCIDUMP text of an active-space Hamiltonian, in the layout
/// `qemicore_interop::fcidump::write` produces: one record per class of
/// symmetry-equivalent integrals, seventeen significant digits, exact zeros
/// omitted, the core energy last.
fn fcidump(h: &ActiveHamiltonian, sector: Sector, constant: f64) -> String {
    let n = h.one_body.rows();
    let electrons = sector.alpha + sector.beta;
    let ms2 = i64::try_from(sector.alpha).expect("a count")
        - i64::try_from(sector.beta).expect("a count");
    let mut out = format!(" &FCI NORB={n:>3},NELEC={electrons:>3},MS2={ms2:>3},\n  ORBSYM=");
    for _ in 0..n {
        out.push_str("1,");
    }
    out.push_str("\n  ISYM=1,\n &END\n");
    let mut record = |value: f64, index: [usize; 4]| {
        if value.to_bits() == 0 && index != [0; 4] {
            return;
        }
        let _ = writeln!(
            out,
            "{value:>23.16E} {:>4} {:>4} {:>4} {:>4}",
            index[0], index[1], index[2], index[3]
        );
    };
    for i in 0..n {
        for j in 0..=i {
            for k in 0..=i {
                let last = if k == i { j } else { k };
                for l in 0..=last {
                    let value = h.two_body[((i * n + j) * n + k) * n + l];
                    record(value, [i + 1, j + 1, k + 1, l + 1]);
                }
            }
        }
    }
    for i in 0..n {
        for j in 0..=i {
            record(h.one_body.get(i, j), [i + 1, j + 1, 0, 0]);
        }
    }
    record(constant, [0; 4]);
    out
}

struct Generated {
    set: OperatorSet,
    operators: String,
    state: Value,
    fcidump: String,
}

fn generate(ctx: &Ctx) -> Generated {
    let water = Water::new(ctx);
    let cation = operators_support::water(1, 2);
    let (hamiltonian, reference, density) = water.casci(ctx, &CORE, &ACTIVE, SECTOR);
    let nuclear = cation.nuclear_repulsion().expect("nuclear repulsion");
    let fcidump = fcidump(&hamiltonian, SECTOR, hamiltonian.core_energy + nuclear);
    let orbitals = water.orbitals(&CORE, &ACTIVE, SECTOR);
    let request = Request {
        quadrupole: true,
        ..Request::default()
    };
    let set = operators::run(
        ctx,
        &water.engine,
        &cation,
        &water.basis,
        &orbitals,
        &request,
    )
    .expect("operators")
    .with_fcidump(&fcidump)
    .expect("fcidump hash");
    let (pa, pb) = ao_densities(&water, &CORE, &ACTIVE, &density.alpha, &density.beta);
    let values = reference_values(ctx, &water, &cation, &pa, &pb);
    let state = json!({
        "schema": "qemicore.test.active-state/1",
        "description": "Ground state of the doublet sector (3 alpha, 2 beta) of the water \
                        cation in CAS(5,4): STO-3G, restricted Hartree-Fock orbitals of the \
                        neutral molecule, orbitals 0-1 frozen, 2-5 active, 6 discarded. By \
                        qemicore_corr::casci.",
        "geometry_bohr": operators_support::WATER
            .iter()
            .map(|(symbol, position)| json!({ "symbol": symbol, "position": position }))
            .collect::<Vec<_>>(),
        "orbitals": ACTIVE.len(),
        "core_orbitals": CORE.len(),
        "sector": { "alpha": SECTOR.alpha, "beta": SECTOR.beta },
        "determinant_layout": "bit 2p of a determinant is the alpha spin of active orbital p, \
                               bit 2p+1 its beta spin; a determinant is the creation operators \
                               of its set bits in ascending order applied to the vacuum, \
                               highest first",
        "determinants": reference.determinants,
        "coefficients": reference.coefficients,
        "total_energy_hartree": reference.energy + nuclear,
        "reference_source": "qemicore_props::{dipole, quadrupole, mulliken, lowdin, \
                             spin_populations} and Tr(PS) on the total AO spin densities \
                             (frozen core plus active part); atomic units",
        "reference": values,
    });
    Generated {
        operators: set.to_json().expect("document"),
        set,
        state,
        fcidump,
    }
}

fn committed() -> (String, Value, String) {
    let read = |extension: &str| {
        std::fs::read_to_string(fixture_path(extension)).unwrap_or_else(|e| {
            panic!(
                "{}: {e}; regenerate with QEMICORE_WRITE_FIXTURES=1",
                fixture_path(extension).display()
            )
        })
    };
    let state = serde_json::from_str(&read("state.json")).expect("state fixture is JSON");
    (read("operators.json"), state, read("fcidump"))
}

fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("an array")
        .iter()
        .map(|v| v.as_f64().expect("a number"))
        .collect()
}

#[test]
fn the_committed_fixture_is_what_the_classical_stack_produces() {
    let ctx = Ctx::new();
    let generated = generate(&ctx);
    if std::env::var_os("QEMICORE_WRITE_FIXTURES").is_some() {
        let mut state = serde_json::to_string_pretty(&generated.state).unwrap();
        state.push('\n');
        std::fs::write(fixture_path("operators.json"), &generated.operators).unwrap();
        std::fs::write(fixture_path("state.json"), state).unwrap();
        std::fs::write(fixture_path("fcidump"), &generated.fcidump).unwrap();
    }
    let (operators_text, state, fcidump_text) = committed();
    let set = OperatorSet::from_json(&operators_text).expect("the committed document reads");

    // Shape, names, units and order are exact.
    let fresh = &generated.set;
    assert_eq!(
        (set.orbitals, set.core_orbitals, set.sector),
        (4, 2, SECTOR)
    );
    assert_eq!(set.operators.len(), fresh.operators.len());
    assert_eq!(set.operators.len(), 29);
    // The numbers agree up to the sign of each orbital, which the committed
    // file fixes and a regeneration on another machine need not reproduce.
    for (old, new) in set.operators.iter().zip(&fresh.operators) {
        assert_eq!((&old.name, &old.units), (&new.name, &new.units));
        assert!((old.constant - new.constant).abs() < 1e-8, "{}", old.name);
        assert!((old.frozen_core - new.frozen_core).abs() < 1e-8);
        match (old.origin, new.origin) {
            (Some(a), Some(b)) => (0..3).for_each(|k| assert!((a[k] - b[k]).abs() < 1e-12)),
            (None, None) => {}
            _ => panic!("{}: origins differ in kind", old.name),
        }
        for p in 0..4 {
            for q in 0..4 {
                for (a, b) in [(&old.alpha, &new.alpha), (&old.beta, &new.beta)] {
                    assert!(
                        (a.get(p, q).abs() - b.get(p, q).abs()).abs() < 1e-8,
                        "{} [{p},{q}]",
                        old.name
                    );
                }
            }
        }
    }
    // The reference values are properties: they agree outright.
    let old = state["reference"].as_object().expect("reference values");
    let new = generated.state["reference"].as_object().unwrap();
    assert_eq!(old.len(), 29);
    for (name, value) in old {
        let (a, b) = (value.as_f64().unwrap(), new[name].as_f64().unwrap());
        assert!(
            (a - b).abs() < 1e-8,
            "{name}: committed {a}, regenerated {b}"
        );
    }
    let (a, b) = (
        state["total_energy_hartree"].as_f64().unwrap(),
        generated.state["total_energy_hartree"].as_f64().unwrap(),
    );
    assert!(
        (a - b).abs() < 1e-8,
        "energy: committed {a}, regenerated {b}"
    );
    // The document records the hash of the committed FCIDUMP text.
    assert_eq!(
        set.fcidump_hash.as_deref(),
        Some(fcidump_hash(&fcidump_text).unwrap().as_str())
    );
    assert_ne!(
        set.fcidump_hash.as_deref(),
        Some(
            fcidump_hash(&fcidump_text.replace("NELEC=  5", "NELEC=  4"))
                .unwrap()
                .as_str()
        )
    );
    assert!(fcidump_text.starts_with(" &FCI NORB=  4,NELEC=  5,MS2=  1,"));
}

/// The three committed files agree with one another, with nothing
/// regenerated: the committed state's one-particle matrices, contracted with
/// the committed operators, give the committed reference values.
#[test]
fn the_committed_files_agree_with_one_another() {
    let ctx = Ctx::new();
    let (operators_text, state, _) = committed();
    let set = OperatorSet::from_json(&operators_text).unwrap();
    let determinants: Vec<u64> = state["determinants"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    let reference = casci::Reference {
        active_energy: 0.0,
        energy: 0.0,
        determinants,
        coefficients: numbers(&state["coefficients"]),
        residual_norm: 0.0,
        norm_error: 0.0,
    };
    let sector = casci::Sector {
        alpha: SECTOR.alpha,
        beta: SECTOR.beta,
    };
    let density = casci::one_particle_density(&ctx, 4, sector, &reference).expect("density");
    let values = state["reference"].as_object().unwrap();
    for operator in &set.operators {
        let value = operator
            .expectation(&ctx, &density.alpha, &density.beta)
            .unwrap();
        let expected = values[&operator.name].as_f64().unwrap();
        assert!(
            (value - expected).abs() < 1e-10,
            "{}: {value} against {expected}",
            operator.name
        );
    }
    // Conservation laws on the committed numbers: nine electrons, one
    // unpaired, charges summing to +1 in both schemes.
    let sum = |prefix: &str| -> f64 {
        values
            .iter()
            .filter(|(name, _)| name.starts_with(prefix))
            .map(|(_, v)| v.as_f64().unwrap())
            .sum()
    };
    assert!((values["electrons"].as_f64().unwrap() - 9.0).abs() < 1e-10);
    assert!((values["spin_z"].as_f64().unwrap() - 0.5).abs() < 1e-10);
    for scheme in ["mulliken", "lowdin"] {
        assert!((sum(&format!("{scheme}_charge_")) - 1.0).abs() < 1e-10);
        assert!((sum(&format!("{scheme}_spin_")) - 1.0).abs() < 1e-10);
        assert!((sum(&format!("{scheme}_population_")) - 9.0).abs() < 1e-10);
    }
}

fn bits(operator: &ActiveOperator) -> Vec<u64> {
    operator
        .alpha
        .as_slice()
        .iter()
        .chain(operator.beta.as_slice())
        .chain([&operator.constant, &operator.frozen_core])
        .chain(operator.origin.iter().flatten())
        .map(|v| v.to_bits())
        .collect()
}

/// A small set of hand-made operators over two orbitals.
fn hand_made(values: [f64; 3]) -> OperatorSet {
    let mut alpha = Matrix::zeros(2, 2);
    alpha.set(0, 0, values[0]);
    alpha.set(0, 1, values[1]);
    alpha.set(1, 0, values[1]);
    alpha.set(1, 1, values[2]);
    let mut beta = alpha.clone();
    beta.set(1, 1, -values[2]);
    OperatorSet {
        orbitals: 2,
        core_orbitals: 1,
        sector: Sector { alpha: 1, beta: 0 },
        orbital_hash: "0123456789abcdef".repeat(4),
        fcidump_hash: None,
        operators: vec![ActiveOperator {
            name: "awkward".into(),
            units: "arbitrary".into(),
            alpha,
            beta,
            constant: values[1],
            frozen_core: values[2],
            origin: Some(values),
        }],
    }
}

#[test]
fn a_document_round_trips_bit_for_bit() {
    // The committed document: read and written again, the same bytes.
    let (text, _, _) = committed();
    let set = OperatorSet::from_json(&text).unwrap();
    assert_eq!(set.to_json().unwrap(), text);
    assert_eq!(
        OperatorSet::from_json(&set.to_json().unwrap()).unwrap(),
        set
    );

    // Doubles that a careless decimal form loses: a sum that is not its
    // literal, a third, subnormals, the extremes, negative zero.
    for values in [
        [0.1 + 0.2, 1.0 / 3.0, -2.5e-17],
        [5e-324, 1e-310, f64::MIN_POSITIVE],
        [f64::MAX, -f64::MAX, f64::MAX],
        [-0.0, 0.0, -0.0],
        [1.0, 1e21, 123_456_789.123_456_78],
        [std::f64::consts::PI, f64::EPSILON, 1.0 + f64::EPSILON],
    ] {
        let set = hand_made(values);
        let text = set.to_json().unwrap();
        let back = OperatorSet::from_json(&text).unwrap();
        assert_eq!(
            bits(&back.operators[0]),
            bits(&set.operators[0]),
            "{values:?}"
        );
        assert_eq!(back.to_json().unwrap(), text);
    }
    // `select` keeps the orbitals and the hashes and takes the names in the
    // order asked.
    let chosen = set.select(&["dipole_z", "electrons"]).unwrap();
    assert_eq!(chosen.operators[0], *set.get("dipole_z").unwrap());
    assert_eq!(chosen.operators[1].name, "electrons");
    assert_eq!(
        (&chosen.orbital_hash, &chosen.fcidump_hash),
        (&set.orbital_hash, &set.fcidump_hash)
    );
    let back = OperatorSet::from_json(&chosen.to_json().unwrap()).unwrap();
    assert_eq!(back, chosen);
}

fn refused(text: &str) -> String {
    match OperatorSet::from_json(text) {
        Ok(_) => panic!("accepted: {}", &text[..text.len().min(200)]),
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
fn malformed_documents_are_refused() {
    let good = hand_made([1.0, 0.25, -0.5]);
    let text = good.to_json().unwrap();
    let document: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(document["schema"], SCHEMA);
    assert_eq!(document["contraction"], CONTRACTION);
    let edit = |change: &dyn Fn(&mut Value)| {
        let mut copy = document.clone();
        change(&mut copy);
        serde_json::to_string(&copy).unwrap()
    };

    assert!(refused("not json").contains("not an operator document"));
    assert!(
        refused(&edit(
            &|d| d["schema"] = json!("qemicore.active-operators/2")
        ))
        .contains("schema")
    );
    assert!(
        refused(&edit(
            &|d| d["contraction"] = json!("value = sum_pq O[p][q] D[p][q]")
        ))
        .contains("contraction")
    );
    // An unknown field anywhere, and a missing one.
    refused(&edit(&|d| d["comment"] = json!("extra")));
    refused(&edit(&|d| d["operators"][0]["weight"] = json!(1.0)));
    refused(&edit(&|d| {
        d.as_object_mut().unwrap().remove("orbital_hash");
    }));
    // The orbital count against the matrices, and against the sector.
    assert!(refused(&edit(&|d| d["orbitals"] = json!(3))).contains("3 rows of 3"));
    assert!(refused(&edit(&|d| d["sector"]["alpha"] = json!(3))).contains("do not fit"));
    refused(&edit(&|d| d["orbitals"] = json!(0)));
    refused(&edit(&|d| d["orbitals"] = json!(MAX_ACTIVE_ORBITALS + 1)));
    // A block that is ragged, not symmetric, or not a number.
    refused(&edit(&|d| d["operators"][0]["alpha"][1] = json!([0.25])));
    assert!(
        refused(&edit(&|d| d["operators"][0]["beta"][0][1] = json!(0.26)))
            .contains("not symmetric")
    );
    refused(&edit(&|d| d["operators"][0]["alpha"][0][0] = json!("one")));
    refused(&edit(&|d| d["operators"][0]["constant"] = json!(null)));
    // Hashes that are not hashes.
    assert!(refused(&edit(&|d| d["orbital_hash"] = json!("abc"))).contains("hexadecimal"));
    refused(&edit(&|d| d["fcidump_hash"] = json!("Z".repeat(64))));
    // No operators, a nameless one, the same name twice.
    refused(&edit(&|d| d["operators"] = json!([])));
    refused(&edit(&|d| d["operators"][0]["name"] = json!("")));
    assert!(
        refused(&edit(&|d| {
            let copy = d["operators"][0].clone();
            d["operators"].as_array_mut().unwrap().push(copy);
        }))
        .contains("used twice")
    );

    // Writing refuses what the document cannot carry.
    let mut bad = good.clone();
    bad.operators[0].constant = f64::NAN;
    assert_eq!(bad.to_json().unwrap_err().code(), "INVALID_INPUT");
    let mut bad = good.clone();
    bad.operators[0].alpha.set(0, 1, f64::INFINITY);
    assert!(bad.to_json().is_err());
    let mut bad = good.clone();
    bad.operators[0].origin = Some([0.0, f64::NEG_INFINITY, 0.0]);
    assert!(bad.to_json().is_err());
    // The ceiling on the number of operators.
    let mut many = good.clone();
    many.operators = (0..=MAX_OPERATORS)
        .map(|k| ActiveOperator {
            name: format!("o{k}"),
            ..good.operators[0].clone()
        })
        .collect();
    assert_eq!(many.to_json().unwrap_err().code(), "UNSUPPORTED");
    many.operators.pop();
    assert!(many.to_json().is_ok());

    // An unknown operator name is refused with the names that exist.
    let message = format!("{:?}", good.get("dipole_x").unwrap_err());
    assert!(message.contains("awkward"), "{message}");
    assert!(good.select(&["awkward", "nothing"]).is_err());
    assert!(good.select(&["awkward", "awkward"]).is_err());
    assert!(good.select(&[]).is_err());
}

#[test]
fn the_hashes_identify_the_orbitals_and_the_text() {
    let ctx = Ctx::new();
    let water = Water::new(&ctx);
    let cation = operators_support::water(1, 2);
    let request = Request::default();
    let build = |core: &[usize], active: &[usize], coefficients: &Matrix<f64>| {
        let orbitals = operators::Orbitals {
            coefficients,
            core,
            active,
            sector: Sector {
                alpha: 5 - core.len(),
                beta: 4 - core.len(),
            },
        };
        operators::run(
            &ctx,
            &water.engine,
            &cation,
            &water.basis,
            &orbitals,
            &request,
        )
        .unwrap()
    };
    let reference = build(&CORE, &ACTIVE, &water.coefficients);
    assert!(reference.fcidump_hash.is_none());
    // The same orbitals hash the same; discarded virtuals are not hashed.
    let mut other_virtual = water.coefficients.clone();
    for mu in 0..7 {
        other_virtual.set(mu, 6, -water.coefficients.get(mu, 6));
    }
    assert_eq!(
        build(&CORE, &ACTIVE, &other_virtual).orbital_hash,
        reference.orbital_hash
    );
    // Another partition, another order of the active orbitals, or a flipped
    // orbital sign is another hash.
    let hashes: BTreeMap<&str, String> = BTreeMap::from([
        (
            "partition",
            build(&[0], &[1, 2, 3, 4, 5], &water.coefficients).orbital_hash,
        ),
        (
            "order",
            build(&CORE, &[3, 2, 4, 5], &water.coefficients).orbital_hash,
        ),
        ("sign", {
            let mut flipped = water.coefficients.clone();
            for mu in 0..7 {
                flipped.set(mu, 3, -water.coefficients.get(mu, 3));
            }
            build(&CORE, &ACTIVE, &flipped).orbital_hash
        }),
    ]);
    for (what, hash) in &hashes {
        assert_ne!(hash, &reference.orbital_hash, "{what}");
        assert_eq!(hash.len(), 64);
    }
    // The FCIDUMP hash is of the text, byte for byte.
    let with = reference.clone().with_fcidump("text").unwrap();
    assert_eq!(with.fcidump_hash, Some(fcidump_hash("text").unwrap()));
    assert_ne!(
        fcidump_hash("text").unwrap(),
        fcidump_hash("text\n").unwrap()
    );
    assert_ne!(fcidump_hash("text").unwrap(), reference.orbital_hash);
}

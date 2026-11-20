//! Property readout end to end: a job writes its active-space Hamiltonian
//! and the property operators over the same orbitals (`task.fcidump`,
//! `task.operators`), and the `estimate` verb reads both and returns each
//! property as one observable.
//!
//! What is held here, and against what:
//!
//! - **The values.** For a CASSCF job the exact readout on the CASCI state
//!   of the exported dump is compared with the classical properties of the
//!   CASSCF density, built *in this file* from a direct `casscf::run`: the
//!   frozen core doubly occupied plus the natural orbitals weighted by
//!   their occupations, handed to `qemicore_props::dipole` and
//!   `qemicore_props::population`. That route never touches an operator
//!   file, the FCIDUMP or a qubit. For a resource estimate the same is done
//!   with the Hartree–Fock density of a direct `rhf::run`.
//! - **The error bars.** A sampled readout is held to the exact one within
//!   a multiple of its own standard error.
//! - **The pairing.** The operator file records the hash of the dump the
//!   same job wrote, and a readout against another dump is refused.
//! - **The verb is the library.** A readout through the document equals
//!   `qemicore_estim::property::run` called directly, to the bit.
//! - **Refusals by name**, in the words of the door that makes them.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare engine output to the bit and keep one scenario per function"
)]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::CalcResult;
use qemicore::workflow;
use qemicore::workflow::quantum;
use qemicore_basis::BasisSet;
use qemicore_corr::active;
use qemicore_corr::casci::Sector;
use qemicore_corr::casscf;
use qemicore_estim::property;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::Molecule;
use qemicore_ops::Complex;
use qemicore_scf::{ScfSettings, rhf};
use qemicore_sim::statevector::Statevector;
use qemicore_tensor::dense::Matrix;
use serde_json::{Value, json};

const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
const FAMILIES: &str = r#"["electrons","spin_z","dipole","mulliken","lowdin"]"#;

fn job(body: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom}}},{body}}}"#,
        geom = serde_json::to_string(WATER).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

/// Water in STO-3G with a four-in-four window, the dump and the operators.
fn water(method: &str, task: &str) -> JobSpec {
    job(&format!(
        r#""method":{{"method":"{method}","basis":"STO-3G"}},"task":{{"fcidump":true,"operators":{{"families":{FAMILIES}}},"active_space":{{"electrons":4,"orbitals":4}}{task}}}"#
    ))
}

/// Run a job that asks for both files and return them: dump, then operators.
fn export(spec: &JobSpec) -> (CalcResult, String, String) {
    let ctx = Ctx::new();
    let (result, exports) = workflow::execute_with_exports(&ctx, spec).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    (
        result,
        exports.fcidump.expect("the FCIDUMP"),
        exports.operators.expect("the operator file"),
    )
}

fn refusal(spec: &JobSpec) -> QError {
    match workflow::execute_with_exports(&Ctx::new(), spec) {
        Err(error) => error,
        Ok((result, _)) => result.error.expect("the job was refused"),
    }
}

/// Run a quantum request and return the whole result document.
fn run(task: &Value) -> Value {
    let request = json!({"schema": quantum::REQUEST_SCHEMA, "task": task}).to_string();
    let execution = quantum::execute_json(&Ctx::new(), &request).expect("a result");
    serde_json::from_str(&execution.document).expect("JSON")
}

fn estimate(dump: &str, state: &Value, estimator: &Value, properties: &Value) -> Value {
    run(&json!({
        "verb": "estimate",
        "hamiltonian": {"format": "fcidump", "text": dump},
        "state": state,
        "estimator": estimator,
        "seed": 11,
        "properties": properties,
    }))
}

/// The properties of a successful readout, by name.
fn properties(document: &Value) -> Vec<(String, f64, f64)> {
    assert_eq!(document["status"], "ok", "{}", document["error"]);
    document["data"]["properties"]["properties"]
        .as_array()
        .expect("the properties")
        .iter()
        .map(|p| {
            (
                p["name"].as_str().expect("name").to_owned(),
                p["value"].as_f64().expect("value"),
                p["standard_error"].as_f64().expect("standard error"),
            )
        })
        .collect()
}

fn value(found: &[(String, f64, f64)], name: &str) -> f64 {
    found
        .iter()
        .find(|(n, _, _)| n == name)
        .unwrap_or_else(|| panic!("no property {name}"))
        .1
}

/// A converged closed-shell reference and its integrals, built here from
/// geometry with the job's own resolved SCF settings.
struct Native {
    mol: Molecule,
    basis: BasisSet,
    engine: MdEngine,
    core: Matrix<f64>,
    overlap: Matrix<f64>,
    eri: Vec<f64>,
    coefficients: Matrix<f64>,
    density: Matrix<f64>,
    occupied: usize,
    nuclear: f64,
}

fn native(ctx: &Ctx, spec: &JobSpec) -> Native {
    let resolved = workflow::resolve(spec).expect("resolve");
    let format = qemicore::mol::io::Format::classify(&spec.mol.geom).expect("format");
    let mol = qemicore::mol::io::parse(&spec.mol.geom, format, spec.mol.charge, 1).expect("mol");
    let basis = BasisSet::build(&resolved.spec.method.basis, &mol).expect("basis");
    let engine = MdEngine::new();
    let one = |operator| {
        engine
            .one_electron(ctx, &mol, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let kinetic = one(OneElectronOperator::Kinetic);
    let potential = one(OneElectronOperator::NuclearAttraction);
    let overlap = one(OneElectronOperator::Overlap);
    let settings = ScfSettings {
        keep_integrals: true,
        ..resolved.scf
    };
    let mut scf = rhf::run(ctx, &mol, &basis, &engine, settings).expect("scf");
    let eri = scf.eri.take().map_or_else(
        || {
            engine
                .eri_dense(ctx, &basis, Screening::default(), Derivative::Value)
                .expect("two-electron integrals")
        },
        qemicore_ints::EriArray::into_vec,
    );
    Native {
        core: kinetic.axpy(1.0, &potential).expect("core Hamiltonian"),
        overlap,
        eri,
        coefficients: scf.coefficients,
        density: scf.density,
        occupied: scf.n_occupied,
        nuclear: scf.energy_nuclear,
        mol,
        basis,
        engine,
    }
}

/// `Σ_k n_k c_k c_kᵀ` over the columns `which` of `orbitals`.
fn accumulate(
    density: &mut Matrix<f64>,
    orbitals: &Matrix<f64>,
    which: &[usize],
    occupations: &[f64],
) {
    let nbf = orbitals.rows();
    for (&column, &n) in which.iter().zip(occupations) {
        for mu in 0..nbf {
            for nu in 0..nbf {
                let add = n * orbitals.get(mu, column) * orbitals.get(nu, column);
                density.set(mu, nu, density.get(mu, nu) + add);
            }
        }
    }
}

/// The classical dipole (atomic units, about the centre of nuclear charge)
/// and the Mulliken and Löwdin charges of an AO density.
fn classical(ctx: &Ctx, system: &Native, density: &Matrix<f64>) -> ([f64; 3], Vec<f64>, Vec<f64>) {
    let dipole = qemicore_props::dipole(ctx, &system.engine, &system.mol, &system.basis, density)
        .expect("dipole");
    let mulliken =
        qemicore_props::population::mulliken(density, &system.overlap, &system.basis, &system.mol)
            .expect("mulliken");
    let lowdin = qemicore_props::population::lowdin(
        ctx,
        density,
        &system.overlap,
        &system.basis,
        &system.mol,
    )
    .expect("lowdin");
    (dipole.au, mulliken.charges, lowdin.charges)
}

fn assert_close(found: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (found - expected).abs() <= tolerance,
        "{what}: {found} against {expected}"
    );
}

/// Hold a readout to classical properties: the three dipole components and
/// both charge schemes on every atom.
fn assert_classical(
    found: &[(String, f64, f64)],
    reference: &([f64; 3], Vec<f64>, Vec<f64>),
    tolerance: f64,
) {
    for (axis, name) in ["dipole_x", "dipole_y", "dipole_z"].iter().enumerate() {
        assert_close(value(found, name), reference.0[axis], tolerance, name);
    }
    for (atom, (mulliken, lowdin)) in reference.1.iter().zip(&reference.2).enumerate() {
        let name = format!("mulliken_charge_{atom}");
        assert_close(value(found, &name), *mulliken, tolerance, &name);
        let name = format!("lowdin_charge_{atom}");
        assert_close(value(found, &name), *lowdin, tolerance, &name);
    }
}

/// **The chain through a CASSCF job.** The job writes the dump and the
/// operators; `prepare` finds the CASCI state of the dump, which is the
/// CASSCF state; `estimate` reads the properties off that state exactly, and
/// they are the dipole and the charges of the CASSCF density assembled here
/// from the natural orbitals of the method called directly.
#[test]
fn a_casscf_job_hands_its_properties_to_the_estimate_verb() {
    let ctx = Ctx::new();
    let spec = water("CASSCF", "");
    let (result, dump, operators) = export(&spec);

    // The independent route: CASSCF called directly, its total AO density
    // from the frozen core and the natural orbitals, and the classical
    // property modules on that density.
    let system = native(&ctx, &spec);
    let space = active::window(system.occupied, system.coefficients.cols(), 4, 4).expect("window");
    let optimised = casscf::run(
        &ctx,
        &casscf::Reference {
            core_hamiltonian: &system.core,
            overlap: &system.overlap,
            eri: &system.eri,
            coefficients: &system.coefficients,
            electrons: 2 * system.occupied,
            nuclear_repulsion: system.nuclear,
        },
        &space,
        Sector { alpha: 2, beta: 2 },
        casscf::Settings::default(),
    )
    .expect("casscf");
    assert_eq!(
        optimised.energy_total.to_bits(),
        result.energy.total.to_bits(),
        "the job is the method called directly"
    );
    let nbf = system.coefficients.rows();
    let mut density = Matrix::zeros(nbf, nbf);
    let doubly = vec![2.0; space.core.len()];
    accumulate(&mut density, &optimised.coefficients, &space.core, &doubly);
    let naturals: Vec<usize> = (0..optimised.natural_orbitals.cols()).collect();
    accumulate(
        &mut density,
        &optimised.natural_orbitals,
        &naturals,
        &optimised.natural_occupations,
    );
    let reference = classical(&ctx, &system, &density);
    // The correlated dipole is not the Hartree-Fock one: the comparison
    // below could not pass on the reference's density.
    let mean_field = classical(&ctx, &system, &system.density);
    assert!((reference.0[2] - mean_field.0[2]).abs() > 1e-3);

    // The state, through the prepare verb: the CASCI energy of the dump is
    // the job's energy.
    let state = json!({"kind": "ci", "source": {"kind": "casci"}});
    let prepared = run(&json!({
        "verb": "prepare",
        "hamiltonian": {"format": "fcidump", "text": dump},
        "state": state,
    }));
    assert_eq!(prepared["status"], "ok", "{}", prepared["error"]);
    let energy = prepared["data"]["state"]["energy"]
        .as_f64()
        .expect("energy");
    assert_close(energy, result.energy.total, 1e-8, "the CASCI energy");

    // The readout, exactly.
    let exact = estimate(
        &dump,
        &state,
        &json!({"kind": "exact"}),
        &json!({"text": operators}),
    );
    let found = properties(&exact);
    assert_classical(&found, &reference, 2e-7);
    assert_close(value(&found, "electrons"), 10.0, 1e-9, "electrons");
    assert_close(value(&found, "spin_z"), 0.0, 1e-9, "spin_z");
    for atom in 0..3 {
        let name = format!("mulliken_spin_{atom}");
        assert_close(value(&found, &name), 0.0, 1e-9, &name);
    }
    assert!(found.iter().all(|(_, _, error)| *error == 0.0));
    let block = &exact["data"]["properties"];
    assert_eq!(block["schema"], "qemicore.active-operators/1");
    assert_eq!(block["orbitals"], 4);
    assert_eq!(block["core_orbitals"], 3);
    assert_eq!(block["sector"], json!({"alpha": 2, "beta": 2}));
    assert_eq!(block["estimator"], "exact");
    assert!(block["covariance"].is_null() && block["joint_account"].is_null());
    // The constant of a charge is its nucleus less the frozen core's
    // population on the atom, which `frozen_core` holds with its sign.
    let charge = &block["properties"]
        .as_array()
        .expect("list")
        .iter()
        .find(|p| p["name"] == "mulliken_charge_0")
        .expect("the oxygen charge")
        .clone();
    assert_eq!(charge["units"], "e");
    assert_close(
        charge["constant"].as_f64().expect("constant"),
        8.0 + charge["frozen_core"].as_f64().expect("frozen core"),
        1e-12,
        "the constant of the oxygen charge",
    );

    // The operator text is hashed into the identity, never carried in it.
    let digest = &exact["identity"]["task"]["properties"]["text"];
    assert_eq!(digest["bytes"], operators.len());
    assert_eq!(digest["blake3"].as_str().expect("digest").len(), 64);
    assert!(!exact["identity"].to_string().contains("dipole_z"));

    // Sampled, each within five of its own standard errors of the exact
    // value, and with an error bar wherever the property is not a constant.
    for estimator in [
        json!({"kind": "grouped_pauli", "shots": 40_000}),
        json!({"kind": "fermionic_shadows", "snapshots": 40_000, "batches": 4}),
    ] {
        let sampled = estimate(
            &dump,
            &state,
            &estimator,
            &json!({
                "text": operators,
                "select": ["dipole_z", "mulliken_charge_0", "lowdin_charge_1"],
                "covariance": true,
                "targets": [{"name": "dipole_z", "epsilon": 0.01},
                            {"name": "mulliken_charge_0", "epsilon": 0.01}],
            }),
        );
        let estimates = properties(&sampled);
        assert_eq!(estimates.len(), 3);
        for (name, estimate, error) in &estimates {
            let truth = value(&found, name);
            assert!(*error > 0.0, "{name} has no error bar under {estimator}");
            assert!(
                (estimate - truth).abs() <= 5.0 * error,
                "{name} under {estimator}: {estimate} ± {error} against {truth}"
            );
            assert!(*error < 0.05, "{name}: {error}");
        }
        let block = &sampled["data"]["properties"];
        assert_eq!(block["shots"], 40_000);
        // The covariance is symmetric with the squared errors on its
        // diagonal, and every targeted property has its account.
        let covariance = block["covariance"].as_array().expect("covariance");
        assert_eq!(covariance.len(), 3);
        for (a, (_, _, error)) in estimates.iter().enumerate() {
            let diagonal = covariance[a][a].as_f64().expect("variance");
            assert_close(diagonal, error * error, 1e-12, "the diagonal");
            for (b, row) in covariance.iter().enumerate() {
                assert_eq!(covariance[a][b], row[a]);
            }
        }
        let listed = block["properties"].as_array().expect("list");
        assert!(
            !listed[0]["account"]["counts"]
                .as_array()
                .expect("counts")
                .is_empty()
        );
        assert!(listed[2]["account"].is_null());
        assert_eq!(
            block["joint_account"]["properties"],
            json!(["dipole_z", "mulliken_charge_0"])
        );
        assert_eq!(block["joint_account"]["failure_probability"], 0.05);
        assert_eq!(sampled["identity"]["task"]["properties"]["delta"], 0.05);
    }
}

/// **A resource estimate writes the same pair**, in the reference's
/// orbitals: on the Hartree–Fock determinant the readout is the
/// Hartree–Fock dipole and charges of a direct SCF.
#[test]
fn a_resource_estimate_exports_operators_for_its_reference() {
    let ctx = Ctx::new();
    let spec = water("RHF", r#","prop":"resource""#);
    let (_, dump, operators) = export(&spec);
    let system = native(&ctx, &spec);
    let reference = classical(&ctx, &system, &system.density);
    let found = properties(&estimate(
        &dump,
        &json!({"kind": "hf"}),
        &json!({"kind": "exact"}),
        &json!({"text": operators}),
    ));
    assert_classical(&found, &reference, 1e-8);
}

/// **The verb is the library.** A sampled readout through the document is
/// `property::run` on the same state with the same options, to the bit; and
/// the file a job writes records the hash of the dump it wrote.
#[test]
fn a_readout_through_the_document_is_the_library_call_to_the_bit() {
    let ctx = Ctx::new();
    let (_, dump, operators) = export(&water("SCI", ""));
    let file = property::read(&operators).expect("the operator file");
    assert_eq!(
        file.fcidump_hash.as_deref(),
        Some(property::fcidump_hash(&dump).expect("hash").as_str())
    );
    file.check(&property::Expected {
        orbitals: Some(4),
        sector: Some(property::Sector { alpha: 2, beta: 2 }),
        orbital_hash: None,
        fcidump: Some(&dump),
    })
    .expect("the pair belongs together");

    // The Hartree-Fock determinant of two alpha and two beta electrons in
    // four orbitals: spin orbitals 0 to 3, the low four qubits.
    let mut amplitudes = vec![Complex::ZERO; 1 << 8];
    amplitudes[0b1111] = Complex::real(1.0);
    let state = Statevector::from_amplitudes(8, amplitudes).expect("state");
    let names = ["dipole_z", "lowdin_charge_0", "mulliken_population_2"];
    let selected = file.select(&names).expect("select");
    let options = property::Options {
        estimator: property::Estimator::GroupedPauli(qemicore_estim::pauli_estimation::Options {
            shots: 3000,
            allocation: qemicore_estim::pauli_estimation::Allocation::Uniform,
            seed: Some(11),
            grouping: qemicore_estim::grouping::Options {
                commutation: qemicore_estim::grouping::Commutation::General,
            },
        }),
        covariance: true,
        targets: vec![property::Target {
            name: "dipole_z".into(),
            epsilon: 0.02,
        }],
        failure_probability: 0.1,
    };
    let direct = property::run(&ctx, &state, &selected, &options).expect("direct");

    let document = estimate(
        &dump,
        &json!({"kind": "determinants", "terms": [{"bits": "11110000", "coefficient": 1.0}]}),
        &json!({"kind": "grouped_pauli", "shots": 3000, "allocation": "uniform",
                "commutation": "commuting"}),
        &json!({"text": operators, "select": names, "covariance": true, "delta": 0.1,
                "targets": [{"name": "dipole_z", "epsilon": 0.02}],
                "orbital_hash": file.orbital_hash}),
    );
    assert_eq!(document["status"], "ok", "{}", document["error"]);
    let block = &document["data"]["properties"];
    assert_eq!(block["orbital_hash"], file.orbital_hash.as_str());
    assert_eq!(block["settings"], direct.settings);
    let listed = block["properties"].as_array().expect("list");
    assert_eq!(listed.len(), direct.properties.len());
    for (doc, held) in listed.iter().zip(&direct.properties) {
        assert_eq!(doc["name"], held.name.as_str());
        assert_eq!(doc["units"], held.units.as_str());
        for (key, number) in [
            ("value", held.value),
            ("standard_error", held.standard_error),
            ("constant", held.constant),
            ("frozen_core", held.frozen_core),
            ("measured", held.measured),
            ("one_norm", held.one_norm),
            ("shadow_variance_bound", held.shadow_variance_bound),
        ] {
            assert_eq!(
                doc[key].as_f64().expect(key).to_bits(),
                number.to_bits(),
                "{} {key}",
                held.name
            );
        }
        assert_eq!(doc["shots"], held.shots);
        assert_eq!(doc["estimator"], held.estimator);
    }
    let covariance = direct.covariance.expect("covariance");
    for (a, row) in covariance.iter().enumerate() {
        for (b, entry) in row.iter().enumerate() {
            assert_eq!(
                block["covariance"][a][b].as_f64().expect("entry").to_bits(),
                entry.to_bits()
            );
        }
    }
    let account = direct.properties[0].account.as_ref().expect("account");
    let counts = listed[0]["account"]["counts"].as_array().expect("counts");
    assert_eq!(counts.len(), account.counts.len());
    for (doc, held) in counts.iter().zip(&account.counts) {
        assert_eq!(doc["state_preparations"], held.state_preparations);
        assert_eq!(doc["rule"], held.rule);
    }
    // One request, one result: the same bytes on a second run.
    let again = estimate(
        &dump,
        &json!({"kind": "determinants", "terms": [{"bits": "11110000", "coefficient": 1.0}]}),
        &json!({"kind": "grouped_pauli", "shots": 3000, "allocation": "uniform",
                "commutation": "commuting"}),
        &json!({"text": operators, "select": names, "covariance": true, "delta": 0.1,
                "targets": [{"name": "dipole_z", "epsilon": 0.02}],
                "orbital_hash": file.orbital_hash}),
    );
    assert_eq!(again, document);
}

/// **A file is read only against its own Hamiltonian.** The operators of
/// one job against the dump of another, a wrong orbital hash, a property
/// that is not in the file, and the estimator the readout does not have.
#[test]
fn a_readout_that_does_not_belong_to_its_hamiltonian_is_refused() {
    let (_, dump, operators) = export(&water("CASSCF", ""));
    // The same molecule and window in the reference's orbitals: another
    // Hamiltonian, the same shape.
    let (_, other, _) = export(&water("SCI", ""));
    let state = json!({"kind": "hf"});
    let exact = json!({"kind": "exact"});

    let mismatched = estimate(&other, &state, &exact, &json!({"text": operators}));
    assert_eq!(mismatched["status"], "fail");
    assert_eq!(mismatched["error_code"], "INVALID_INPUT");
    let message = mismatched["error"].to_string();
    assert!(message.contains("fcidump_hash"), "{message}");
    assert!(
        message.contains("was written beside an FCIDUMP with hash"),
        "{message}"
    );
    assert!(mismatched["data"].is_null());

    let wrong_hash = estimate(
        &dump,
        &state,
        &exact,
        &json!({"text": operators, "orbital_hash": "0".repeat(64)}),
    );
    assert_eq!(wrong_hash["status"], "fail");
    assert!(
        wrong_hash["error"]
            .to_string()
            .contains("operators from other orbitals give a plausible wrong number"),
        "{}",
        wrong_hash["error"]
    );

    let unknown = estimate(
        &dump,
        &state,
        &exact,
        &json!({"text": operators, "select": ["dipole_w"]}),
    );
    assert_eq!(unknown["status"], "fail");
    assert!(
        unknown["error"]
            .to_string()
            .contains("there is no operator \\\"dipole_w\\\""),
        "{}",
        unknown["error"]
    );

    // A file with no recorded dump hash cannot be shown to belong.
    let mut stripped: Value = serde_json::from_str(&operators).expect("JSON");
    stripped["fcidump_hash"] = Value::Null;
    let unpaired = estimate(
        &dump,
        &state,
        &exact,
        &json!({"text": stripped.to_string()}),
    );
    assert_eq!(unpaired["status"], "fail");
    assert!(
        unpaired["error"]
            .to_string()
            .contains("records no FCIDUMP hash"),
        "{}",
        unpaired["error"]
    );

    // The Pauli-basis shadows are refused by name before an identity exists.
    let request = json!({"schema": quantum::REQUEST_SCHEMA, "task": {
        "verb": "estimate",
        "hamiltonian": {"format": "fcidump", "text": dump},
        "state": state,
        "estimator": {"kind": "pauli_shadows", "snapshots": 100},
        "properties": {"text": operators},
    }});
    let error = quantum::execute_json(&Ctx::new(), &request.to_string()).expect_err("refused");
    assert_eq!(error.code(), "UNSUPPORTED");
    let message = error.to_string();
    assert!(
        message.contains("a property readout with the pauli_shadows estimator"),
        "{message}"
    );

    // A request with no readout has the identity and the result it had
    // before the readout existed: no `properties` key in either.
    let plain = run(&json!({
        "verb": "estimate",
        "hamiltonian": {"format": "fcidump", "text": dump},
        "state": {"kind": "hf"},
        "estimator": {"kind": "exact"},
    }));
    assert_eq!(plain["status"], "ok");
    assert!(plain["identity"]["task"].get("properties").is_none());
    assert!(plain["data"].get("properties").is_none());
}

/// **The export is refused by name where its orbitals cannot be written.**
#[test]
fn the_operator_export_is_refused_by_name_on_the_jobs_that_cannot_write_it() {
    let block = format!(r#""fcidump":true,"operators":{{"families":{FAMILIES}}}"#);
    let space = r#""active_space":{"electrons":4,"orbitals":4}"#;
    let cases = [
        (
            format!(
                r#""mol":{{"geom":"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587","mult":3}},"method":{{"method":"UHF","basis":"STO-3G"}},"task":{{{block},{space},"prop":"resource"}}"#
            ),
            "task.operators on an unrestricted reference",
        ),
        (
            format!(
                r#""mol":{{"geom":"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"}},"method":{{"method":"RHF","basis":"STO-3G","solvent":"water"}},"task":{{{block},{space},"prop":"resource"}}"#
            ),
            "task.operators on an environment job",
        ),
        (
            format!(
                r#""mol":{{"geom":"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"}},"method":{{"method":"X2C-RHF","basis":"STO-3G"}},"task":{{{block},{space},"prop":"resource"}}"#
            ),
            "task.operators on an X2C job",
        ),
        (
            format!(
                r#""mol":{{"geom":"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"}},"method":{{"method":"RHF","basis":"STO-3G"}},"task":{{{block}}}"#
            ),
            "task.operators on a RHF job with task.prop = \"energy\"",
        ),
        (
            format!(
                r#""mol":{{"geom":"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"}},"method":{{"method":"CASSCF","basis":"STO-3G"}},"task":{{"operators":{{"families":{FAMILIES}}},{space}}}"#
            ),
            "task.operators without task.fcidump",
        ),
    ];
    for (body, expected) in cases {
        let spec = JobSpec::from_json(&format!("{{{body}}}")).expect("job document");
        let error = refusal(&spec);
        assert_eq!(error.code(), "UNSUPPORTED", "{expected}: {error}");
        let message = error.to_string();
        assert!(message.contains(expected), "{expected}: {message}");
        // The plan refuses in the same words.
        let planned = workflow::plan::plan(&spec, u64::MAX).expect_err("the plan refuses too");
        assert!(planned.to_string().contains(expected), "{planned}");
    }

    // A periodic job, and a job with an effective core potential.
    for (body, expected) in [
        (
            r#""mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"cell":{"periodic":[true,true,true],"charges_e":[0.0,0.0]},"task":{"fcidump":true,"operators":{"families":["dipole"]}}"#,
            "task.operators on a periodic job",
        ),
        (
            r#""mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","ecp":{"data_hash":"x","convention":"y"}},"task":{"fcidump":true,"operators":{"families":["dipole"]},"prop":"resource","active_space":{"electrons":2,"orbitals":2}}"#,
            "task.operators on an ECP job",
        ),
    ] {
        let Ok(spec) = JobSpec::from_json(&format!("{{{body}}}")) else {
            panic!("the document for {expected:?} does not parse");
        };
        let error = refusal(&spec);
        assert!(error.to_string().contains(expected), "{expected}: {error}");
    }

    // The members of the block, by name.
    for (members, expected) in [
        (r#"{"families":[]}"#, "no property family is named"),
        (r#"{"families":["dipoles"]}"#, "is not a property family"),
        (r#"{"families":["dipole","dipole"]}"#, "is named twice"),
        (
            r#"{"families":["dipole"],"units":"SI"}"#,
            "is not a unit of the moments",
        ),
    ] {
        let spec = job(&format!(
            r#""method":{{"method":"CASSCF","basis":"STO-3G"}},"task":{{"fcidump":true,"operators":{members},"active_space":{{"electrons":4,"orbitals":4}}}}"#
        ));
        let error = refusal(&spec);
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(error.to_string().contains(expected), "{error}");
    }
}

/// **What the block asks for is what the file holds**, and it is part of
/// the run id: other families, another origin and other units are other
/// jobs, and the file says which it is.
#[test]
fn the_families_the_origin_and_the_units_are_the_documents_to_say() {
    let spec = |members: &str| {
        job(&format!(
            r#""method":{{"method":"SCI","basis":"STO-3G"}},"task":{{"fcidump":true,"operators":{members},"active_space":{{"electrons":4,"orbitals":4}}}}"#
        ))
    };
    let atomic = spec(r#"{"families":["dipole","quadrupole"]}"#);
    let debye = spec(r#"{"families":["quadrupole","dipole"],"units":"debye","origin":[0,0,0]}"#);
    assert_ne!(
        atomic.content_hash().expect("hash"),
        debye.content_hash().expect("hash")
    );
    let (first, _, operators) = export(&atomic);
    let file = property::read(&operators).expect("file");
    let names: Vec<&str> = file.operators.iter().map(|o| o.name.as_str()).collect();
    assert_eq!(names.len(), 9);
    assert_eq!(&names[..3], ["dipole_x", "dipole_y", "dipole_z"]);
    assert_eq!(file.operators[0].units, "e*bohr");

    let (second, _, operators) = export(&debye);
    assert_ne!(first.run.id, second.run.id);
    let moved = property::read(&operators).expect("file");
    // The same fixed order whatever order the families were named in.
    let moved_names: Vec<&str> = moved.operators.iter().map(|o| o.name.as_str()).collect();
    assert_eq!(moved_names, names);
    assert_eq!(moved.operators[0].units, "debye");
    assert_eq!(moved.operators[2].origin, Some([0.0, 0.0, 0.0]));
    // The same orbitals, so the same orbital hash; the neutral molecule's
    // dipole does not depend on the origin, so the constants differ only by
    // the unit.
    assert_eq!(moved.orbital_hash, file.orbital_hash);
    assert_eq!(moved.fcidump_hash, file.fcidump_hash);

    assert_eq!(
        workflow::multireference::default_operator_families(),
        ["electrons", "spin_z", "dipole", "mulliken", "lowdin"]
    );
    let capabilities = workflow::capabilities::capabilities_document().expect("capabilities");
    let block = &capabilities["multireference"]["operators"];
    assert_eq!(block["schema"], "qemicore.active-operators/1");
    assert_eq!(
        block["families"],
        json!([
            "electrons",
            "spin_z",
            "dipole",
            "quadrupole",
            "mulliken",
            "lowdin"
        ])
    );
    assert_eq!(
        capabilities["quantum"]["estimate"]["properties"]["refused_with"],
        "pauli_shadows"
    );
}

//! The options of the sample-based diagonalisation of the solve verb added
//! in the 2026-11 round: the determinant selection, the time-evolution
//! sampler, imported counts and the diagnostics.
//!
//! The methods are validated where they live
//! (`qemicore_estim::{sample_diagonalisation, sector}`). What is held here
//! is the wiring of a solve request:
//!
//! - **The library, to the bit.** Each option is the library entry point it
//!   names, called here on the Hamiltonian the request's FCIDUMP holds with
//!   the request's own resolved numbers.
//! - **One source of samples.** Two inputs, an input without its sampler
//!   and a value out of range are refused by the request's field, under the
//!   `quantum.` prefix every solve refusal carries.
//! - **Identity.** Content hashes recorded before the members existed are
//!   unchanged, and the defaults spelled out are absence.
//!
//! The systems are minimal-basis H2 (4 qubits), the CAS(4,4) Hamiltonian of
//! water in STO-3G (8 qubits, 36 determinants) and, for the one statement
//! that needs a register above the statevector ceiling, a two-electron
//! Hubbard chain whose sector holds 121 determinants.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare method output to the bit and keep one scenario per function"
)]

mod quantum_support;

use qemicore::common::ctx::Ctx;
use qemicore::workflow::quantum;
use qemicore_corr::active::ActiveHamiltonian;
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::sci::SpaceSettings;
use qemicore_estim::sample_diagonalisation::{
    self as sqd, Classical, DiagnosticOptions, KrylovOptions, Options, Origin, Reference,
    Selection, Start,
};
use quantum_support::{H2, data, failure, fermion, number, request};
use serde_json::{Value, json};

/// The CAS(4,4) Hamiltonian of water in STO-3G.
const CAS44: &str =
    include_str!("../../crates/qemicore-interop/tests/fixtures/pyscf/h2o_sto3g_cas44.fcidump");
/// Its Hartree–Fock determinant: character `j` is qubit `j`, qubit `2p` the
/// α spin orbital of orbital `p`.
const HF: &str = "11110000";
/// The same determinant as the library's word: bit `j` is qubit `j`.
const HF_WORD: u64 = 0b0000_1111;

/// The Hamiltonian a solve request reads from a dump, as the verb holds it.
fn hamiltonian(text: &str) -> (ActiveHamiltonian, Sector) {
    let dump = qemicore_interop::fcidump::run(&Ctx::new(), text).expect("dump");
    let sector = Sector {
        alpha: dump.alpha(),
        beta: dump.beta(),
    };
    (
        ActiveHamiltonian {
            one_body: dump.one_body,
            two_body: dump.two_body,
            core_energy: dump.core_energy,
        },
        sector,
    )
}

/// The options a request with the method's defaults resolves to.
fn options(sector: Sector, seed: u64) -> Options {
    Options {
        seed,
        space: SpaceSettings::default(),
        ..Options::new(sector)
    }
}

fn water(method: &Value, rest: &Value) -> Value {
    let mut task = json!({"verb": "solve", "hamiltonian": fermion(CAS44),
        "initial_state": {"basis": HF}, "method": method});
    for (key, value) in rest.as_object().expect("an object") {
        task[key] = value.clone();
    }
    task
}

/// The field a refused task names: from resolution, before the request has
/// an identity, or from execution, as a failed result.
fn refused(task: &Value) -> String {
    match quantum::execute_json(&Ctx::new(), &request(task)) {
        Err(error) => serde_json::to_value(&error).expect("json")["field"]
            .as_str()
            .unwrap_or_default()
            .to_owned(),
        Ok(_) => failure(task)["error"]["field"]
            .as_str()
            .unwrap_or_default()
            .to_owned(),
    }
}

fn content_hash(task: &Value) -> String {
    let execution = quantum::execute_json(&Ctx::new(), &request(task)).expect("an identity");
    let parsed: Value = serde_json::from_str(&execution.document).expect("JSON");
    parsed["content_hash"].as_str().expect("hash").to_owned()
}

/// **A request with the time-evolution sampler is `sample_time_evolution`
/// then `run_with` on its counts, to the bit**, with every Krylov state on
/// the result and the statement of what the sampler is.
#[test]
fn a_time_evolution_request_is_the_library_called_directly() {
    let (h, sector) = hamiltonian(CAS44);
    let exact = casci::run(&Ctx::new(), &h, sector).expect("full CI").energy;
    let mut errors = Vec::new();
    for dimension in [1_usize, 4, 8] {
        let task = water(
            &json!({"kind": "sqd", "time_evolution": {"krylov_dimension": dimension,
                                                        "shots_per_state": 400}}),
            &json!({"seed": 7}),
        );
        let out = data(&task);
        let ctx = Ctx::new();
        let samples = sqd::sample_time_evolution(
            &ctx,
            &h,
            sector,
            Start::Determinant(HF_WORD),
            &KrylovOptions {
                dimension,
                time_step: None,
                shots_per_state: 400,
                seed: 7,
                tolerance: 1e-10,
            },
        )
        .expect("the sampler");
        let direct = sqd::run_with(
            &ctx,
            &h,
            sector,
            &samples.counts,
            &options(sector, 7),
            Selection::Product,
        )
        .expect("the method");
        assert_eq!(
            number(&out["solution"]["energy"]).to_bits(),
            direct.solution.energy.to_bits(),
            "{dimension} states"
        );
        let detail = &out["detail"];
        assert_eq!(detail["source"], "time_evolution");
        assert_eq!(detail["shots"], samples.shots);
        assert_eq!(detail["dimension"], direct.state.determinants.len());
        assert!(detail.get("selection").is_none() && detail.get("imported").is_none());
        let block = &detail["time_evolution"];
        assert_eq!(
            number(&block["time_step"]).to_bits(),
            samples.time_step.to_bits()
        );
        assert_eq!(block["time_step_given"], false);
        assert_eq!(block["sector_dimension"], 36);
        let width =
            number(&block["spectral_enclosure"][1]) - number(&block["spectral_enclosure"][0]);
        assert!((samples.time_step - std::f64::consts::PI / width).abs() < 1e-12);
        let states = block["states"].as_array().expect("states");
        assert_eq!(states.len(), dimension);
        for (reported, state) in states.iter().zip(&samples.states) {
            assert_eq!(reported["power"], state.power);
            assert_eq!(reported["distinct"], state.distinct);
            assert_eq!(reported["new_distinct"], state.new_distinct);
            assert_eq!(
                number(&reported["survival"]).to_bits(),
                state.survival.to_bits()
            );
        }
        // The reference state is the determinant itself.
        assert_eq!(states[0]["distinct"], 1);
        assert!((number(&states[0]["survival"]) - 1.0).abs() < 1e-12);
        let statement = block["statement"].as_str().expect("statement");
        for needle in [
            "classical simulation",
            "neither the product-formula (Trotter) error nor the noise",
            "No statevector is held",
        ] {
            assert!(statement.contains(needle), "{needle}: {statement}");
        }
        // The resolved request: the sampler named, the block's defaults
        // written in, the time step left to the enclosure.
        let execution = quantum::execute_json(&Ctx::new(), &request(&task)).expect("an identity");
        let parsed: Value = serde_json::from_str(&execution.document).expect("JSON");
        let method = &parsed["identity"]["task"]["method"];
        assert_eq!(method["sampler"], "time_evolution");
        assert_eq!(method["time_evolution"]["krylov_dimension"], dimension);
        assert_eq!(method["time_evolution"]["tolerance"], 1e-10);
        assert!(method["time_evolution"].get("time_step").is_none());
        let error = number(&out["solution"]["energy"]) - exact;
        println!(
            "water CAS(4,4), {dimension} Krylov state(s) of 400 shots: {} determinants, E - E_FCI \
             = {error:+.3e} Eh",
            detail["dimension"]
        );
        assert!(error > -1e-10, "a variational upper bound");
        errors.push(error);
    }
    // One state is the Hartree–Fock determinant; more states reach further.
    assert!(errors[0] > 1e-3, "{errors:?}");
    assert!(
        errors[1] < errors[0] && errors[2] <= errors[1] + 1e-12,
        "{errors:?}"
    );
    assert!(errors[2] < 1e-4, "{errors:?}");
    // The sampler named and the defaults spelled out is the same request.
    let bare = water(&json!({"kind": "sqd", "time_evolution": {}}), &json!({}));
    let spelled = water(
        &json!({"kind": "sqd", "sampler": "time_evolution", "selection": "product",
                "time_evolution": {"krylov_dimension": 8, "shots_per_state": 1000,
                                   "tolerance": 1e-10}}),
        &json!({}),
    );
    assert_eq!(content_hash(&bare), content_hash(&spelled));
    let named = water(
        &json!({"kind": "sqd", "sampler": "time_evolution"}),
        &json!({}),
    );
    assert_eq!(content_hash(&bare), content_hash(&named));
    // A time step the request names is used, and is another request.
    let stepped = water(
        &json!({"kind": "sqd", "time_evolution": {"krylov_dimension": 2, "time_step": 0.5,
                                                    "shots_per_state": 50}}),
        &json!({}),
    );
    let out = data(&stepped);
    assert_eq!(out["detail"]["time_evolution"]["time_step"], 0.5);
    assert_eq!(out["detail"]["time_evolution"]["time_step_given"], true);
    assert_eq!(out["detail"]["time_evolution"]["states"][1]["time"], 0.5);
}

/// **`selection: determinants` is `run_with` at that selection, to the
/// bit**: a space no larger than the product of its strings, an energy no
/// lower, and the product spelled out is the request without the member.
#[test]
fn the_determinant_selection_is_the_library_called_directly() {
    let (h, sector) = hamiltonian(CAS44);
    let counts = json!([
        {"bits": "11110000", "count": 60}, {"bits": "11001100", "count": 12},
        {"bits": "11000011", "count": 9}, {"bits": "10110100", "count": 7},
        {"bits": "01111000", "count": 7}, {"bits": "00111100", "count": 3},
        {"bits": "11100000", "count": 2}
    ]);
    let word = |bits: &str| -> u64 {
        bits.bytes()
            .enumerate()
            .filter(|&(_, b)| b == b'1')
            .fold(0, |acc, (j, _)| acc | (1 << j))
    };
    let outcomes: Vec<(u64, u64)> = counts
        .as_array()
        .expect("list")
        .iter()
        .map(|entry| {
            (
                word(entry["bits"].as_str().expect("bits")),
                entry["count"].as_u64().expect("count"),
            )
        })
        .collect();
    let mut energies = Vec::new();
    for (name, selection) in [
        ("product", Selection::Product),
        ("determinants", Selection::Determinants),
    ] {
        let out = data(&water(
            &json!({"kind": "sqd", "counts": counts, "selection": name}),
            &json!({"seed": 11}),
        ));
        let direct = sqd::run_with(
            &Ctx::new(),
            &h,
            sector,
            &outcomes,
            &options(sector, 11),
            selection,
        )
        .expect("the method");
        assert_eq!(
            number(&out["solution"]["energy"]).to_bits(),
            direct.solution.energy.to_bits(),
            "{name}"
        );
        assert_eq!(out["detail"]["dimension"], direct.state.determinants.len());
        assert_eq!(
            out["detail"]["rounds"][0]["batches"][0]["dimension"],
            direct.rounds[0].batches[0].dimension
        );
        // The result names the selection only when it is not the default.
        if selection == Selection::Determinants {
            assert_eq!(out["detail"]["selection"], "determinants");
        } else {
            assert!(out["detail"].get("selection").is_none());
        }
        println!(
            "water CAS(4,4), {name}: dimension {}, E = {:.10}",
            out["detail"]["dimension"],
            number(&out["solution"]["energy"])
        );
        energies.push((
            out["detail"]["dimension"].as_u64().expect("dimension"),
            number(&out["solution"]["energy"]),
        ));
    }
    let (product, determinants) = (energies[0], energies[1]);
    assert!(determinants.0 < product.0, "{energies:?}");
    assert!(determinants.1 >= product.1 - 1e-12, "{energies:?}");
    // The default spelled out is absence.
    let absent = water(&json!({"kind": "sqd", "counts": counts}), &json!({}));
    let spelled = water(
        &json!({"kind": "sqd", "counts": counts, "selection": "product", "sampler": "counts"}),
        &json!({}),
    );
    let other = water(
        &json!({"kind": "sqd", "counts": counts, "selection": "determinants"}),
        &json!({}),
    );
    assert_eq!(content_hash(&absent), content_hash(&spelled));
    assert_ne!(content_hash(&absent), content_hash(&other));
}

/// **A counts document is `import_counts`**: the request with the document
/// is the request with the same outcomes as `counts`, energy to the bit, in
/// either declared layout; the document enters the identity by its digest.
#[test]
fn imported_counts_are_the_library_reader_and_run_as_native_ones() {
    let native = data(&json!({"verb": "solve", "hamiltonian": fermion(H2),
        "initial_state": {"basis": "1100"},
        "method": {"kind": "sqd", "counts": [
            {"bits": "1100", "count": 90}, {"bits": "0011", "count": 10},
            {"bits": "1000", "count": 5}]}}));
    // The same three outcomes. Interleaved, qubit 0 first: the request's
    // own spelling. α-then-β, qubit 0 last: Qiskit's — the key's right half
    // is the α string, read right to left.
    let documents = [
        (
            "interleaved",
            "qubit_0_first",
            json!({"1100": 90, "0011": 10, "1000": 5}),
        ),
        (
            "alpha_then_beta",
            "qubit_0_last",
            json!({"0101": 90, "1010": 10, "0x1": 5}),
        ),
    ];
    for (layout, order, counts) in documents {
        let document = json!({"schema": "qemicore.sqd-counts/1", "qubits": 4,
            "bit_order": order, "spin_orbitals": layout,
            "source": "a test of the reader", "counts": counts})
        .to_string();
        let read = sqd::import_counts(&document, 2).expect("the reader");
        assert_eq!(read.counts, vec![(0b0001, 5), (0b0011, 90), (0b1100, 10)]);
        let task = json!({"verb": "solve", "hamiltonian": fermion(H2),
            "initial_state": {"basis": "1100"},
            "method": {"kind": "sqd", "counts_file": {"text": document}}});
        let out = data(&task);
        assert_eq!(
            number(&out["solution"]["energy"]).to_bits(),
            number(&native["solution"]["energy"]).to_bits(),
            "{layout}"
        );
        let detail = &out["detail"];
        assert_eq!(detail["source"], "imported");
        assert_eq!(detail["shots"], 105);
        assert_eq!(detail["rounds"][1]["recovered_shots"], 5);
        assert_eq!(detail["imported"]["qubits"], 4);
        assert_eq!(detail["imported"]["bit_order"], order);
        assert_eq!(detail["imported"]["spin_orbitals"], layout);
        assert_eq!(detail["imported"]["source"], "a test of the reader");
        // The identity holds the document's digest, not its text, and names
        // the sampler.
        let execution = quantum::execute_json(&Ctx::new(), &request(&task)).expect("an identity");
        let parsed: Value = serde_json::from_str(&execution.document).expect("JSON");
        let method = &parsed["identity"]["task"]["method"];
        assert_eq!(method["sampler"], "imported");
        assert_eq!(
            method["counts_file"]["text"]["blake3"]
                .as_str()
                .map(str::len),
            Some(64)
        );
    }
}

/// **The diagnostics are `diagnose`, member for member**, with the origin
/// the sampler implies and the statement ready to print.
#[test]
fn the_diagnostics_are_the_library_called_directly() {
    let (h, sector) = hamiltonian(CAS44);
    let ctx = Ctx::new();
    let exact = casci::run(&ctx, &h, sector).expect("full CI");
    let method = json!({"kind": "sqd",
        "time_evolution": {"krylov_dimension": 3, "shots_per_state": 150},
        "diagnostics": {"reference": "casci"}});
    let out = data(&water(&method, &json!({"seed": 5})));
    let samples = sqd::sample_time_evolution(
        &ctx,
        &h,
        sector,
        Start::Determinant(HF_WORD),
        &KrylovOptions {
            dimension: 3,
            time_step: None,
            shots_per_state: 150,
            seed: 5,
            tolerance: 1e-10,
        },
    )
    .expect("the sampler");
    let settings = options(sector, 5);
    let run = sqd::run_with(
        &ctx,
        &h,
        sector,
        &samples.counts,
        &settings,
        Selection::Product,
    )
    .expect("the method");
    let direct = sqd::diagnose(
        &ctx,
        &h,
        sector,
        &samples.counts,
        &run,
        &settings,
        &DiagnosticOptions {
            origin: Origin::SimulatedEvolution,
            selection: Selection::Product,
            classical: true,
            reference: Some(Reference {
                determinants: &exact.determinants,
                coefficients: &exact.coefficients,
            }),
        },
    )
    .expect("the diagnostics");
    let block = &out["detail"]["diagnostics"];
    assert_eq!(block["shots"], direct.shots);
    assert_eq!(block["valid_shots"], direct.valid_shots);
    assert_eq!(block["distinct_valid"], direct.distinct_valid);
    assert_eq!(block["sector_dimension"], 36);
    assert_eq!(block["singletons"], direct.singletons);
    assert_eq!(
        number(&block["unseen_probability"]).to_bits(),
        direct.unseen_probability.to_bits()
    );
    let ladder = block["ladder"].as_array().expect("ladder");
    assert_eq!(ladder.len(), direct.ladder.len());
    for (reported, rung) in ladder.iter().zip(&direct.ladder) {
        assert_eq!(reported["dimension"], rung.dimension);
        assert_eq!(number(&reported["energy"]).to_bits(), rung.energy.to_bits());
    }
    assert_eq!(
        block["discovery"].as_array().expect("curve").len(),
        direct.discovery.len()
    );
    let Classical::Compared(compared) = &direct.classical else {
        panic!("the classical selection ran: {:?}", direct.classical);
    };
    assert_eq!(block["classical"]["status"], "compared");
    assert_eq!(
        number(&block["classical"]["energy"]).to_bits(),
        compared.energy.to_bits()
    );
    assert_eq!(
        number(&block["classical"]["difference"]).to_bits(),
        compared.difference.to_bits()
    );
    assert_eq!(block["classical"]["dimension"], compared.dimension);
    let coverage = direct.reference.expect("coverage");
    assert_eq!(block["reference"]["state"], "casci");
    assert_eq!(
        number(&block["reference"]["space_weight"]).to_bits(),
        coverage.space_weight.to_bits()
    );
    assert_eq!(
        number(&block["reference"]["total_variation"]).to_bits(),
        coverage.total_variation.to_bits()
    );
    // The origin follows the sampler, and the statement says what follows.
    assert_eq!(block["origin"], "simulated_evolution");
    assert_eq!(block["classically_produced"], true);
    assert_eq!(block["statement"], direct.statement);
    println!("{}", direct.statement);
    println!(
        "water CAS(4,4), 3 Krylov states: sampled {:.8} in {} determinants, heat-bath CI \
         {:.8} at equal dimension (difference {:+.3e})",
        compared.sampled_energy, compared.sampled_dimension, compared.energy, compared.difference
    );

    // Supplied counts are of unknown origin; no comparison when not asked;
    // a state held here is a classical state.
    let supplied = data(&water(
        &json!({"kind": "sqd", "counts": [{"bits": HF, "count": 40},
                                          {"bits": "11001100", "count": 2}],
                "diagnostics": {"classical_comparison": false}}),
        &json!({}),
    ));
    let block = &supplied["detail"]["diagnostics"];
    assert_eq!(block["origin"], "imported");
    assert!(block["classically_produced"].is_null());
    assert_eq!(block["classical"]["status"], "not_requested");
    assert!(block["reference"].is_null());
    let held = data(&json!({"verb": "solve", "hamiltonian": fermion(CAS44),
        "initial_state": {"prepared": {"kind": "ci", "source": {"kind": "casci"}}},
        "sampling": {"fixed": 300}, "seed": 2,
        "method": {"kind": "sqd", "diagnostics": {"enabled": true}}}));
    let block = &held["detail"]["diagnostics"];
    assert_eq!(block["origin"], "classical_state");
    assert_eq!(block["classically_produced"], true);
    assert_eq!(block["classical"]["status"], "compared");
    // A block that asks for nothing is the request without it, and the
    // result has no block.
    let disabled = water(
        &json!({"kind": "sqd", "counts": [{"bits": HF, "count": 40}],
                "diagnostics": {"enabled": false, "reference": "casci"}}),
        &json!({}),
    );
    let plain = water(
        &json!({"kind": "sqd", "counts": [{"bits": HF, "count": 40}]}),
        &json!({}),
    );
    assert_eq!(content_hash(&disabled), content_hash(&plain));
    assert!(data(&disabled)["detail"].get("diagnostics").is_none());
}

/// **One source of samples, each member in range: everything else is
/// refused by the request's field.**
#[test]
fn what_the_options_do_not_combine_with_is_refused_by_field() {
    let counts = json!([{"bits": HF, "count": 3}]);
    let document = json!({"schema": "qemicore.sqd-counts/1", "qubits": 8,
        "bit_order": "qubit_0_first", "spin_orbitals": "interleaved",
        "counts": {"11110000": 3}})
    .to_string();
    for (method, rest, field) in [
        // Two inputs.
        (
            json!({"kind": "sqd", "counts": counts, "time_evolution": {}}),
            json!({}),
            "quantum.solve.method.time_evolution",
        ),
        (
            json!({"kind": "sqd", "counts": counts, "counts_file": {"text": document}}),
            json!({}),
            "quantum.solve.method.counts_file",
        ),
        (
            json!({"kind": "sqd", "sampler": "time_evolution", "counts": counts}),
            json!({}),
            "quantum.solve.method.counts",
        ),
        (
            json!({"kind": "sqd", "sampler": "state", "time_evolution": {}}),
            json!({"sampling": {"fixed": 10}}),
            "quantum.solve.method.time_evolution",
        ),
        // A sampler without its input, or with shots of another kind.
        (
            json!({"kind": "sqd", "sampler": "imported"}),
            json!({}),
            "quantum.solve.method.counts_file",
        ),
        (
            json!({"kind": "sqd", "sampler": "counts"}),
            json!({}),
            "quantum.solve.method.counts",
        ),
        (
            json!({"kind": "sqd", "sampler": "state"}),
            json!({}),
            "quantum.solve.sampling",
        ),
        (
            json!({"kind": "sqd", "time_evolution": {}}),
            json!({"sampling": {"fixed": 10}}),
            "quantum.solve.sampling",
        ),
        (
            json!({"kind": "sqd", "counts_file": {"text": document}}),
            json!({"sampling": {"fixed": 10}}),
            "quantum.solve.sampling",
        ),
        // The time-evolution sampler starts from one determinant.
        (
            json!({"kind": "sqd", "time_evolution": {}}),
            json!({"initial_state": {"prepared": {"kind": "hf"}}}),
            "quantum.solve.initial_state",
        ),
        // Values out of range.
        (
            json!({"kind": "sqd", "time_evolution": {"krylov_dimension": 0}}),
            json!({}),
            "quantum.solve.method.time_evolution.krylov_dimension",
        ),
        (
            json!({"kind": "sqd", "time_evolution": {"krylov_dimension": 257}}),
            json!({}),
            "quantum.solve.method.time_evolution.krylov_dimension",
        ),
        (
            json!({"kind": "sqd", "time_evolution": {"shots_per_state": 0}}),
            json!({}),
            "quantum.solve.method.time_evolution.shots_per_state",
        ),
        (
            json!({"kind": "sqd", "time_evolution": {"time_step": -0.5}}),
            json!({}),
            "quantum.solve.method.time_evolution.time_step",
        ),
        (
            json!({"kind": "sqd", "time_evolution": {"tolerance": 2.0}}),
            json!({}),
            "quantum.solve.method.time_evolution.tolerance",
        ),
        // A determinant that is not of the register.
        (
            json!({"kind": "sqd", "time_evolution": {}}),
            json!({"initial_state": {"basis": "1111"}}),
            "quantum.solve.initial_state.basis",
        ),
        // The counts document, by the member of the format that is wrong.
        (
            json!({"kind": "sqd", "counts_file": {"text": document.replace("sqd-counts/1", "sqd-counts/2")}}),
            json!({}),
            "quantum.solve.method.counts_file.schema",
        ),
        (
            json!({"kind": "sqd", "counts_file": {"text": document.replace("\"qubits\":8", "\"qubits\":6")}}),
            json!({}),
            "quantum.solve.method.counts_file.qubits",
        ),
        (
            json!({"kind": "sqd", "counts_file": {"text": document.replace("interleaved", "blocked")}}),
            json!({}),
            "quantum.solve.method.counts_file.spin_orbitals",
        ),
        (
            json!({"kind": "sqd", "counts_file": {"text": "not json"}}),
            json!({}),
            "quantum.solve.method.counts_file.json",
        ),
    ] {
        assert_eq!(refused(&water(&method, &rest)), field, "{method}");
    }
    // A spelling that is not one: refused when the request is read, before
    // it has an identity.
    for method in [
        json!({"kind": "sqd", "counts": counts, "selection": "strings"}),
        json!({"kind": "sqd", "counts": counts, "sampler": "hardware"}),
        json!({"kind": "sqd", "counts": counts, "diagnostics": {"reference": "fci"}}),
        json!({"kind": "sqd", "time_evolution": {"states": 4}}),
    ] {
        let outcome = quantum::execute_json(&Ctx::new(), &request(&water(&method, &json!({}))));
        assert!(outcome.is_err(), "{method}");
    }
    // The options belong to this method: another method does not read them.
    let outcome = quantum::execute_json(
        &Ctx::new(),
        &request(&water(
            &json!({"kind": "krylov", "dimension": 3, "step": 0.7, "selection": "determinants"}),
            &json!({}),
        )),
    );
    assert!(outcome.is_err());
}

/// **Above the statevector ceiling the time-evolution sampler runs on the
/// dump alone.** An eleven-site Hubbard chain with one electron of each
/// spin is 22 qubits, past the 20 a state is held for, and its sector holds
/// 121 determinants. At `U = 0` the ground energy is `−4 t cos(π/12)`.
#[test]
fn the_time_evolution_sampler_runs_above_the_statevector_ceiling() {
    let n = 11;
    let chain = quantum_support::systems::hubbard_sites(n, 1.0, 0.0, 1, 1);
    // Both electrons on the middle site.
    let mut bits = vec!['0'; 2 * n];
    bits[10] = '1';
    bits[11] = '1';
    let basis: String = bits.iter().collect();
    let out = data(&json!({"verb": "solve",
        "hamiltonian": fermion(&quantum_support::dump(&chain)),
        "initial_state": {"basis": basis}, "seed": 1,
        "method": {"kind": "sqd", "iterations": 1, "batches": 1, "samples_per_batch": 500,
                   "time_evolution": {"krylov_dimension": 12, "shots_per_state": 2000}}}));
    let exact = -4.0 * (std::f64::consts::PI / 12.0).cos();
    let energy = number(&out["solution"]["energy"]);
    println!(
        "Hubbard chain, 22 qubits: {} of 121 determinants, E - E_exact = {:+.3e}",
        out["detail"]["dimension"],
        energy - exact
    );
    assert_eq!(out["qubits"], 22);
    assert_eq!(out["detail"]["source"], "time_evolution");
    assert_eq!(out["detail"]["time_evolution"]["sector_dimension"], 121);
    assert!(energy >= exact - 1e-9, "a variational upper bound");
    assert!(energy - exact < 1e-2, "{energy} against {exact}");
    assert!(out["classical"].is_null() && out["state"].is_null());
}

/// **No content hash recorded before the members existed moves**, and the
/// capabilities state the options and what was measured.
#[test]
fn existing_content_hashes_are_unchanged_and_the_options_are_stated() {
    // Recorded with the build that preceded the options.
    let state = json!({"verb": "solve", "hamiltonian": fermion(H2),
        "initial_state": {"prepared": {"kind": "ci", "source": {"kind": "casci"}}},
        "sampling": {"fixed": 200}, "seed": 3,
        "method": {"kind": "sample_based_diagonalisation"}});
    let counts = json!({"verb": "solve", "hamiltonian": fermion(H2),
        "initial_state": {"basis": "1100"},
        "method": {"kind": "sqd", "counts": [
            {"bits": "1100", "count": 90}, {"bits": "0011", "count": 10},
            {"bits": "1000", "count": 5}]}});
    let hartree_fock = json!({"verb": "solve", "hamiltonian": fermion(H2),
        "initial_state": {"basis": "1100"},
        "method": {"kind": "sample_based_diagonalisation", "iterations": 1,
                   "counts": [{"bits": "1100", "count": 7}]}});
    for (task, recorded) in [
        (
            &state,
            "10ffc4c532257984356c2f487190daf44aa0d349d526d25c0ef98f596d3743b1",
        ),
        (
            &counts,
            "c5b8df4c06a11c3d822cae840b8e1c3c9e6815b954b49285dbc4155b5e592707",
        ),
        (
            &hartree_fock,
            "4c608da63b7b995cf51f8f965bf0b670ac3c8efa5cf926fb0a1d33d984d7079b",
        ),
    ] {
        assert_eq!(content_hash(task), recorded);
        // And the result of such a request gains no member.
        let detail = &data(task)["detail"];
        for absent in ["selection", "time_evolution", "imported", "diagnostics"] {
            assert!(detail.get(absent).is_none(), "{absent}");
        }
    }
    // The defaults spelled out are the same requests.
    let mut spelled = state.clone();
    spelled["method"] = json!({"kind": "sqd", "sampler": "state", "selection": "product",
                               "diagnostics": {"enabled": false}});
    assert_eq!(content_hash(&spelled), content_hash(&state));

    let document = qemicore::workflow::capabilities_document()
        .expect("capabilities")
        .to_string();
    for needle in [
        "qemicore.sqd-counts/1",
        "neither the product-formula (Trotter) error nor the noise",
        "heat-bath selected CI at equal dimension was lower than the sampled subspace at 50, 500 \
         and 5000 shots",
        "simulated_evolution",
    ] {
        assert!(document.contains(needle), "{needle}");
    }
}

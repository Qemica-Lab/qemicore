//! The cost verb: the published cost models of materials Hamiltonians,
//! reached through a document.
//!
//! What is held here, and against what:
//!
//! - **The verb is the library.** For every model the numbers in the result
//!   are the numbers of the method module called directly, to the bit.
//! - **The published rows come back through the verb.** Campbell's Table I
//!   (error constant, T gates and rotations of one step, for all three
//!   Trotter schemes) and the logical qubits of his Table II; Babbush *et
//!   al.*'s Table VI walk queries and the two rows of Table IV whose T count
//!   the source prints consistently; Rubin *et al.*'s first
//!   single-factorization row of Table VI. The printed figures are typed
//!   here from the tests of `qemicore-resource`, which cite them.
//! - **`table_check` is never dropped**: every result carries its module's
//!   statement verbatim, and the `UNVERIFIED AGAINST TABLE` marker is
//!   reported wherever the module set it.
//! - **The physical estimate is a resource job's**: the same two calls with
//!   the same defaults, which are written into the identity.
//! - **Refusals are the module's own**, verbatim.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare engine output to the bit and keep one scenario per function"
)]

use qemicore::common::ctx::Ctx;
use qemicore::workflow::quantum;
use qemicore_resource::first_quantized::{self, pseudopotential};
use qemicore_resource::hubbard::block_encoding;
use qemicore_resource::hubbard::qubitization::{self, HubbardQubitization};
use qemicore_resource::hubbard::{self, trotter};
use qemicore_resource::{BlockEncoding, Device, Inputs, QecScheme, SurfaceCode, bloch, factory};
use serde_json::{Value, json};

fn run(task: &Value) -> Value {
    let request = json!({"schema": quantum::REQUEST_SCHEMA, "task": task}).to_string();
    let execution = quantum::execute_json(&Ctx::new(), &request).expect("a result");
    serde_json::from_str(&execution.document).expect("JSON")
}

fn ok(model: &Value) -> Value {
    let document = run(&json!({"verb": "cost", "model": model}));
    assert_eq!(document["status"], "ok", "{}", document["error"]);
    document
}

fn refused(task: &Value) -> String {
    let request = json!({"schema": quantum::REQUEST_SCHEMA, "task": task}).to_string();
    quantum::execute_json(&Ctx::new(), &request)
        .expect_err("refused before an identity exists")
        .to_string()
}

fn bits(value: &Value) -> u64 {
    value
        .as_f64()
        .unwrap_or_else(|| panic!("not a number: {value}"))
        .to_bits()
}

/// `x` to two significant figures, as the sources print it.
fn two_figures(x: f64) -> String {
    format!("{x:.1e}")
}

fn count(value: &Value) -> u64 {
    value
        .as_u64()
        .unwrap_or_else(|| panic!("not a count: {value}"))
}

#[allow(clippy::cast_precision_loss, reason = "counts far below 2^53")]
fn real(value: &Value) -> f64 {
    count(value) as f64
}

fn hubbard(side: usize, u: f64, scheme: &str, precision: f64) -> Value {
    json!({"kind": "hubbard", "side": side, "hopping": 1.0, "interaction": u,
           "scheme": scheme, "precision": precision})
}

/// The physical block of a result against the two calls a resource job
/// makes, with a resource job's defaults.
fn assert_physical(data: &Value) {
    let house = &data["house_cost"];
    let (qubits, toffolis) = (count(&house["logical_qubits"]), count(&house["toffolis"]));
    let (code, device) = (SurfaceCode::default(), Device::default());
    #[allow(clippy::cast_precision_loss, reason = "as the resource job passes it")]
    let direct = code.physical(device, qubits, toffolis as f64, 0.01);
    let physical = &data["physical"];
    assert_eq!(physical["achievable"], true);
    assert_eq!(physical["target_failure"], 0.01);
    assert_eq!(physical["code_distance"], direct.distance);
    assert_eq!(physical["physical_qubits"], direct.data_qubits);
    assert_eq!(bits(&physical["seconds"]), direct.seconds.to_bits());
    assert_eq!(physical["model"], direct.model.as_str());
    let factory = factory::estimate(
        &Ctx::new(),
        code,
        device,
        qubits,
        toffolis,
        factory::Settings::default(),
    )
    .expect("factory");
    assert_eq!(
        physical["factory"],
        serde_json::to_value(&factory).expect("JSON")
    );
    assert!(data["physical_omitted"].is_null());
}

/// **A Trotter cost through the verb is `trotter::run`, to the bit**, with
/// its defaults written into the identity and its statement about Table II
/// carried whole.
#[test]
fn a_hubbard_trotter_cost_is_the_module_called_directly() {
    let ctx = Ctx::new();
    for (name, scheme, ancillas) in [
        ("plaquette", trotter::Scheme::Plaquette, 32_u64),
        ("so_ffft", trotter::Scheme::SplitOperatorFfft, 0),
        ("so_ffft_plus", trotter::Scheme::SplitOperatorFfftPlus, 0),
    ] {
        let precision = 0.0051 * 64.0;
        let mut model = hubbard(8, 4.0, name, precision);
        if ancillas > 0 {
            model["hwp_ancillas"] = ancillas.into();
        }
        let document = ok(&model);
        let direct = trotter::run(
            &ctx,
            &trotter::Settings {
                lattice: hubbard::Lattice {
                    side: 8,
                    hopping: 1.0,
                    interaction: 4.0,
                },
                scheme,
                precision,
                synthesis_fraction: trotter::DEFAULT_SYNTHESIS_FRACTION,
                hwp_ancillas: ancillas,
            },
        )
        .expect("direct");
        let data = &document["data"];
        assert_eq!(data["model"], "hubbard");
        assert_eq!(data["encoding"], direct.scheme);
        assert_eq!(data["module"], "qemicore_resource::hubbard::trotter");
        let logical = &data["logical"];
        assert_eq!(logical["system_qubits"], 128);
        assert_eq!(logical["logical_qubits"], direct.logical_qubits);
        assert_eq!(logical["steps"], direct.steps);
        assert_eq!(logical["toffolis"], direct.toffolis);
        assert_eq!(logical["t_gates"], direct.t_gates);
        assert_eq!(logical["toffolis_per_step"], direct.step.toffolis);
        assert!(logical["lambda"].is_null());
        let details = &data["details"];
        let constant = &details["error_constant"];
        assert_eq!(
            bits(&constant["value"]),
            direct.error_constant.value.to_bits()
        );
        assert_eq!(
            bits(&constant["hopping_norm"]),
            direct.error_constant.hopping_norm.to_bits()
        );
        assert_eq!(
            constant["plaquette_extra"].as_f64().map(f64::to_bits),
            direct.error_constant.plaquette_extra.map(f64::to_bits)
        );
        assert_eq!(bits(&details["step_time"]), direct.step_time.to_bits());
        assert_eq!(bits(&details["step_error"]), direct.step_error.to_bits());
        assert_eq!(
            bits(&details["t_per_rotation"]),
            direct.t_per_rotation.to_bits()
        );
        assert_eq!(details["step"]["rotations"], direct.step.rotations);
        assert_eq!(details["step"]["batch"], direct.step.batch);
        assert_eq!(details["catalysed_toffolis"], direct.catalysed_toffolis);
        assert_eq!(data["description"], direct.model.as_str());

        // The module's statement, verbatim, and its marker reported.
        assert_eq!(data["table_check"]["statement"], direct.table_check);
        assert_eq!(data["table_check"]["unverified"], true);
        assert_eq!(data["table_check"]["status"], "unverified");
        assert!(direct.table_check.starts_with(quantum::UNVERIFIED_MARKER));

        // The house cost is the module's own fold, and the physical
        // estimate is made from it.
        let house = direct.cost().expect("cost");
        assert_eq!(data["house_cost"]["toffolis"], house.toffolis);
        assert_eq!(
            data["house_cost"]["toffolis_per_step"],
            house.toffolis_per_step
        );
        assert_eq!(data["house_cost"]["logical_qubits"], house.logical_qubits);
        assert_eq!(data["house_cost"]["model"], house.model.as_str());
        assert_physical(data);

        // Every default is in the identity.
        let resolved = &document["identity"]["task"];
        assert_eq!(
            resolved["model"]["synthesis_fraction"],
            trotter::DEFAULT_SYNTHESIS_FRACTION
        );
        assert_eq!(resolved["model"]["hwp_ancillas"], ancillas);
        assert_eq!(
            resolved["physical"],
            json!({"target_failure": 0.01,
                   "error_rate": Device::default().error_rate,
                   "cycle_seconds": Device::default().cycle_seconds,
                   "threshold": SurfaceCode::default().threshold,
                   "prefactor": SurfaceCode::default().prefactor})
        );
    }
    // A default spelled out is the same request, and one request is one
    // result.
    let short = ok(&hubbard(8, 4.0, "so_ffft_plus", 0.3264));
    let mut long = hubbard(8, 4.0, "so_ffft_plus", 0.3264);
    long["synthesis_fraction"] = trotter::DEFAULT_SYNTHESIS_FRACTION.into();
    long["hwp_ancillas"] = 0.into();
    assert_eq!(ok(&long), short);
}

/// **Campbell's Table I and the qubits of his Table II come back through
/// the verb**: `W`, the T gates and the rotations of one step to the two
/// figures printed, at `u/τ = 4`, and `N_Q = 2L² + α + 2` exactly.
#[test]
fn campbells_table_rows_come_back_through_the_verb() {
    // (L, W, N_T, N_R) as printed.
    let so_ffft = [
        (4, "1.4e3", "2.6e2", "6.8e1"),
        (8, "5.5e3", "1.7e3", "2.9e2"),
        (16, "2.2e4", "1.0e4", "1.2e3"),
    ];
    let so_ffft_plus = [
        (4, "8.7e1", "2.6e2", "3.6e1"),
        (8, "3.5e2", "1.7e3", "1.6e2"),
        (16, "1.4e3", "1.0e4", "7.1e2"),
    ];
    let plaquette = [
        (4, "1.3e2", "1.9e2", "6.4e1"),
        (6, "3.0e2", "4.3e2", "1.4e2"),
        (8, "5.3e2", "7.7e2", "2.6e2"),
        (12, "1.2e3", "1.7e3", "5.8e2"),
        (16, "2.1e3", "3.1e3", "1.0e3"),
    ];
    for (scheme, rows) in [
        ("so_ffft", &so_ffft[..]),
        ("so_ffft_plus", &so_ffft_plus[..]),
        ("plaquette", &plaquette[..]),
    ] {
        for &(side, w, n_t, n_r) in rows {
            #[allow(clippy::cast_precision_loss, reason = "L^2 is at most 256")]
            let precision = 0.0051 * (side * side) as f64;
            let document = ok(&hubbard(side, 4.0, scheme, precision));
            let details = &document["data"]["details"];
            let constant = details["error_constant"]["value"].as_f64().expect("W");
            assert_eq!(two_figures(constant), w, "{scheme} W at L = {side}");
            // Table I counts T gates only, Toffolis converted at four each.
            let t = real(&details["step"]["t_gates"]) + 4.0 * real(&details["step"]["toffolis"]);
            assert_eq!(two_figures(t), n_t, "{scheme} N_T at L = {side}");
            let rotations = real(&details["step"]["rotations"]);
            assert_eq!(two_figures(rotations), n_r, "{scheme} N_R at L = {side}");
            // The note about the 4 x 4 torus is carried where it applies.
            let notes = document["data"]["notes"].as_array().expect("notes");
            assert_eq!(
                notes.contains(&json!(trotter::SIDE_FOUR_NOTE)),
                side == 4 && scheme != "so_ffft",
                "{scheme} at L = {side}"
            );
        }
    }
    // Table II, N_Q at u/tau = 4 with alpha = L^2/2 ancillas.
    for (side, n_q) in [(8_usize, 162_u64), (16, 642), (32, 2562)] {
        let sites = side * side;
        #[allow(clippy::cast_precision_loss, reason = "L^2 is at most 1024")]
        let mut model = hubbard(side, 4.0, "plaquette", 0.0051 * sites as f64);
        model["hwp_ancillas"] = (sites / 2).into();
        let document = ok(&model);
        assert_eq!(
            document["data"]["logical"]["logical_qubits"], n_q,
            "L = {side}"
        );
        // The totals of that table are what the module says it does not
        // reproduce, and the result says so.
        let statement = document["data"]["table_check"]["statement"]
            .as_str()
            .expect("text");
        assert!(statement.contains("Campbell Table II"), "{statement}");
    }
}

/// **Babbush *et al.*'s Tables VI and IV come back through the verb**, and
/// the result is the module called directly.
#[test]
fn the_qubitized_hubbard_cost_reproduces_babbushs_rows_through_the_verb() {
    // u/t = 4 and dE = t/100 (Table IV caption).
    // (L, N, walk queries [Table VI], T count [Table IV] where consistent)
    let rows = [
        (6_usize, 72_u64, "1.3e5", None),
        (8, 128, "2.3e5", Some("2.9e8")),
        (10, 200, "3.6e5", Some("7.1e8")),
        (20, 800, "1.4e6", None),
    ];
    for (side, n, queries, t_count) in rows {
        let document = ok(&hubbard(side, 4.0, "qubitization", 0.01));
        let data = &document["data"];
        let logical = &data["logical"];
        assert_eq!(logical["system_qubits"], n);
        assert_eq!(
            two_figures(real(&logical["steps"])),
            queries,
            "queries at N = {n}"
        );
        if let Some(printed) = t_count {
            assert_eq!(
                two_figures(real(&logical["t_gates"])),
                printed,
                "T at N = {n}"
            );
        }
        #[allow(clippy::cast_precision_loss, reason = "N is at most 800")]
        let four_n = 4.0 * n as f64;
        assert!((logical["lambda"].as_f64().expect("lambda") - four_n).abs() < 1e-9);

        // The module, directly.
        let model = HubbardQubitization {
            lattice: hubbard::Lattice {
                side,
                hopping: 1.0,
                interaction: 4.0,
            },
        };
        let details = model.details(0.01).expect("details");
        let house = model
            .cost(&model.inputs(0.01).expect("inputs"))
            .expect("cost");
        assert_eq!(logical["steps"], details.queries);
        assert_eq!(logical["t_gates"], details.t_gates);
        assert_eq!(bits(&logical["lambda"]), details.lambda.to_bits());
        assert_eq!(logical["toffolis"], house.toffolis);
        assert_eq!(logical["logical_qubits"], house.logical_qubits);
        assert_eq!(data["details"]["phase_bits"], details.phase_bits);
        assert_eq!(
            data["details"]["logical_ancillas"],
            details.logical_ancillas
        );
        assert_eq!(data["encoding"], "hubbard-qubitization");
        assert_eq!(data["description"], house.model.as_str());
        // Queries reproduce; the ancilla count does not, and both are said.
        assert_eq!(data["table_check"]["statement"], qubitization::TABLE_CHECK);
        assert_eq!(data["table_check"]["status"], "partly_unverified");
        assert_eq!(data["table_check"]["unverified"], true);
        assert_eq!(data["notes"], json!([qubitization::LEADING_ORDER]));
        assert_physical(data);
    }
    // The Trotter controls are not this scheme's.
    let mut model = hubbard(8, 4.0, "qubitization", 0.01);
    model["hwp_ancillas"] = 32.into();
    let message = refused(&json!({"verb": "cost", "model": model}));
    assert!(
        message.contains("`hwp_ancillas` is read by the Trotter schemes"),
        "{message}"
    );
}

/// **The two first-quantized models**, each the module called directly.
#[test]
fn the_first_quantized_costs_are_the_modules_called_directly() {
    let ctx = Ctx::new();
    let system = first_quantized::System {
        electrons: 10,
        nuclear_charge: 10,
        volume: 1e3,
        momentum_bits: 4,
    };
    let model = json!({"kind": "first_quantized", "electrons": 10, "nuclear_charge": 10,
                       "volume": 1e3, "momentum_bits": 4, "precision": 1.6e-3});
    let document = ok(&model);
    let direct = first_quantized::run(
        &ctx,
        &first_quantized::Settings {
            system,
            precision: 1.6e-3,
            rotation_bits: first_quantized::DEFAULT_ROTATION_BITS,
            registers: None,
        },
    )
    .expect("direct");
    let data = &document["data"];
    let logical = &data["logical"];
    assert_eq!(logical["system_qubits"], direct.system_qubits);
    assert_eq!(logical["logical_qubits"], direct.logical_qubits);
    assert_eq!(logical["steps"], direct.steps);
    assert_eq!(logical["toffolis"], direct.toffolis);
    assert_eq!(logical["toffolis_per_step"], direct.toffolis_per_step);
    assert!(logical["t_gates"].is_null());
    assert_eq!(bits(&logical["lambda"]), direct.lambda.to_bits());
    for (part, value) in [
        ("kinetic", direct.lambda_kinetic),
        ("external", direct.lambda_external),
        ("electron", direct.lambda_electron),
    ] {
        assert_eq!(
            bits(&logical["lambda_parts"][part]),
            value.to_bits(),
            "{part}"
        );
    }
    let details = &data["details"];
    assert_eq!(details["plane_waves"], 15 * 15 * 15);
    assert_eq!(
        details["registers"]["inequality_bits"],
        direct.registers.inequality_bits
    );
    assert_eq!(
        details["registers"]["amplified"],
        direct.registers.amplified
    );
    assert_eq!(
        bits(&details["errors"]["phase_estimation"]),
        direct.errors.phase_estimation.to_bits()
    );
    assert_eq!(
        bits(&details["lattice_sums"]["lambda_nu"]),
        direct.sums.lambda_nu.to_bits()
    );
    assert_eq!(
        data["table_check"]["statement"],
        first_quantized::TABLE_UNVERIFIED
    );
    assert_eq!(data["table_check"]["status"], "unverified");
    assert_eq!(
        document["identity"]["task"]["model"]["rotation_bits"],
        first_quantized::DEFAULT_ROTATION_BITS
    );
    assert_physical(data);

    // The registers the search chose, given back, are the same cost.
    let mut fixed = model.clone();
    fixed["registers"] = details["registers"].clone();
    fixed["registers"]
        .as_object_mut()
        .expect("object")
        .remove("chosen_by");
    let again = ok(&fixed);
    assert_eq!(again["data"]["logical"], *logical);
    assert_eq!(
        again["data"]["details"]["registers"]["chosen_by"],
        "the request"
    );

    // The pseudopotential model: a cubic cell of side 10 bohr.
    let g = 2.0 * std::f64::consts::PI / 10.0;
    let reciprocal = [[g, 0.0, 0.0], [0.0, g, 0.0], [0.0, 0.0, g]];
    let species = json!([{"nuclei": 2, "local_terms": 3, "nonlocal_terms": 1,
                          "max_angular_momentum": 1, "max_projectors": 1}]);
    let model = json!({"kind": "first_quantized_pseudopotential", "electrons": 8,
                       "reciprocal": reciprocal, "bits": [3, 3, 3], "species": species,
                       "arithmetic": {"interpolation": "linear"},
                       "difference_set": "tabulated",
                       "lambda_local": 10.0, "lambda_nonlocal": 20.0, "precision": 1.6e-3});
    let document = ok(&model);
    let bits3 = [3_u32; 3];
    let width = pseudopotential::DEFAULT_ARITHMETIC_BITS;
    let arithmetic = pseudopotential::Arithmetic {
        bits: width,
        interpolation: pseudopotential::Interpolation::Linear,
        interpolation_points: pseudopotential::DEFAULT_INTERPOLATION_POINTS,
        rotation_bits: pseudopotential::DEFAULT_ROTATION_BITS,
        norm_toffolis: pseudopotential::worst_case_norm_toffolis(bits3, width).expect("norm"),
        dot_toffolis: pseudopotential::worst_case_dot_toffolis(bits3, width).expect("dot"),
        box_shifts: [0; 3],
    };
    let direct = pseudopotential::run(
        &ctx,
        &pseudopotential::Settings {
            electrons: 8,
            lattice: pseudopotential::Lattice {
                reciprocal,
                bits: bits3,
            },
            species: vec![pseudopotential::Species {
                nuclei: 2,
                local_terms: 3,
                nonlocal_terms: 1,
                max_angular_momentum: 1,
                max_projectors: 1,
            }],
            arithmetic,
            difference_set: pseudopotential::DifferenceSet::Tabulated,
            lambda_local: 10.0,
            lambda_nonlocal: 20.0,
            precision: 1.6e-3,
        },
    )
    .expect("direct");
    let data = &document["data"];
    let logical = &data["logical"];
    assert_eq!(logical["steps"], direct.steps);
    assert_eq!(logical["toffolis"], direct.toffolis);
    assert_eq!(logical["toffolis_per_step"], direct.block_encoding.total);
    assert_eq!(bits(&logical["lambda"]), direct.lambda.to_bits());
    assert_eq!(
        bits(&logical["lambda_parts"]["kinetic"]),
        direct.lambda_kinetic.to_bits()
    );
    assert_eq!(
        bits(&logical["lambda_parts"]["electron"]),
        direct.lambda_electron.to_bits()
    );
    assert_eq!(
        data["details"]["block_encoding"]["pseudopotential_arithmetic"],
        direct.block_encoding.pseudopotential_arithmetic
    );
    assert_eq!(
        data["table_check"]["statement"],
        pseudopotential::TABLE_CHECK
    );
    assert_eq!(data["table_check"]["status"], "partly_unverified");
    // No logical qubits in the source, so none here, and no machine either.
    assert!(logical["logical_qubits"].is_null());
    assert!(data["house_cost"].is_null() && data["physical"].is_null());
    assert!(
        data["physical_omitted"]
            .as_str()
            .expect("the reason")
            .contains("no expression for the logical qubits")
    );
    // The worst-case arithmetic costs are written into the identity.
    let resolved = &document["identity"]["task"]["model"]["arithmetic"];
    assert_eq!(resolved["norm_toffolis"], arithmetic.norm_toffolis);
    assert_eq!(resolved["dot_toffolis"], arithmetic.dot_toffolis);
    assert_eq!(resolved["bits"], width);
    assert_eq!(resolved["box_shifts"], json!([0, 0, 0]));
}

/// **The three Bloch-orbital representations**, each the module called
/// directly; the first single-factorization row of Rubin *et al.*'s Table
/// VI through the verb; and tensor hypercontraction refused in the module's
/// words.
#[test]
fn the_bloch_orbital_costs_are_the_modules_called_directly() {
    // Table VI, R-3m on a 2 x 2 x 2 mesh: lambda = 183778.821 Ha, 7.86e13
    // Toffolis and 89,162 logical qubits, with M = 4N and eps = 1.6 mHa.
    let cell = bloch::Cell::new(116, [2, 2, 2]);
    let inputs = Inputs {
        spin_orbitals: 116 * 8,
        lambda: 183_778.821,
        precision: 0.0016,
        coefficient_bits: qemicore_resource::encoding::DEFAULT_COEFFICIENT_BITS,
    };
    let base = json!({"kind": "bloch", "spin_orbitals": 116, "mesh": [2, 2, 2],
                      "lambda": 183_778.821, "precision": 0.0016});
    let with = |members: Value| {
        let mut model = base.clone();
        for (key, value) in members.as_object().expect("object") {
            model[key] = value.clone();
        }
        model
    };

    let sf = bloch::single_factorization::SingleFactorization {
        cell,
        auxiliary_rank: 464,
        rotation_bits: bloch::DEFAULT_ROTATION_BITS,
    };
    let document = ok(&with(
        json!({"representation": "sf", "auxiliary_rank": 464}),
    ));
    let direct = sf.cost(&inputs).expect("cost");
    let data = &document["data"];
    assert_eq!(data["logical"]["toffolis"], direct.toffolis);
    assert_eq!(data["logical"]["steps"], direct.steps);
    assert_eq!(data["logical"]["logical_qubits"], direct.logical_qubits);
    assert_eq!(data["logical"]["system_qubits"], 928);
    // The printed row.
    assert_eq!(data["logical"]["logical_qubits"], 89_162);
    assert_eq!(
        format!("{:.2e}", real(&data["logical"]["toffolis"])),
        "7.86e13"
    );
    let details = sf.details(&inputs).expect("details");
    assert_eq!(data["details"]["inner_items"], details.inner_items);
    assert_eq!(
        data["details"]["inner_qrom"]["first"],
        details.inner_qrom.first
    );
    assert_eq!(data["details"]["momentum_bits"], details.momentum_bits);
    assert_eq!(data["details"]["k_points"], 8);
    assert_eq!(
        data["table_check"]["statement"],
        bloch::single_factorization::TABLE_CHECK
    );
    assert_eq!(data["table_check"]["status"], "partly_unverified");
    assert_eq!(data["description"], direct.model.as_str());
    assert_eq!(
        data["module"],
        "qemicore_resource::bloch::single_factorization"
    );
    assert_physical(data);
    let resolved = &document["identity"]["task"]["model"];
    assert_eq!(resolved["coefficient_bits"], inputs.coefficient_bits);
    assert_eq!(resolved["rotation_bits"], bloch::DEFAULT_ROTATION_BITS);

    let sparse = bloch::sparse::Sparse {
        cell,
        nonzero: 1_000_000,
        rotation_bits: bloch::DEFAULT_ROTATION_BITS,
    };
    let document = ok(&with(
        json!({"representation": "sparse", "nonzero": 1_000_000}),
    ));
    let direct = sparse.cost(&inputs).expect("cost");
    let data = &document["data"];
    assert_eq!(data["logical"]["toffolis"], direct.toffolis);
    assert_eq!(
        data["logical"]["toffolis_per_step"],
        direct.toffolis_per_step
    );
    assert_eq!(data["logical"]["logical_qubits"], direct.logical_qubits);
    let details = sparse.details(&inputs).expect("details");
    assert_eq!(data["details"]["output_bits"], details.output_bits);
    assert_eq!(
        data["details"]["preparation"]["split"],
        details.preparation.split
    );
    assert_eq!(data["table_check"]["statement"], bloch::sparse::TABLE_CHECK);
    assert_eq!(data["table_check"]["status"], "unverified");
    assert_physical(data);

    let df = bloch::double_factorization::DoubleFactorization {
        cell,
        auxiliary_rank: 464,
        eigenvectors: 20_000,
        angle_bits: bloch::double_factorization::DEFAULT_ANGLE_BITS,
        rotation_bits: bloch::DEFAULT_ROTATION_BITS,
    };
    let document = ok(&with(json!({"representation": "df", "auxiliary_rank": 464,
                                    "eigenvectors": 20_000})));
    let direct = df.cost(&inputs).expect("cost");
    let data = &document["data"];
    assert_eq!(data["logical"]["toffolis"], direct.toffolis);
    assert_eq!(data["logical"]["logical_qubits"], direct.logical_qubits);
    let details = df.details(&inputs).expect("details");
    assert_eq!(data["details"]["first_rank"], details.first_rank);
    assert_eq!(
        data["details"]["rotation_qrom"]["split"],
        details.rotation_qrom.split
    );
    assert_eq!(
        data["table_check"]["statement"],
        bloch::double_factorization::TABLE_CHECK
    );
    assert_eq!(data["table_check"]["status"], "unverified");
    assert_eq!(
        document["identity"]["task"]["model"]["angle_bits"],
        bloch::double_factorization::DEFAULT_ANGLE_BITS
    );
    assert_physical(data);

    // Tensor hypercontraction: the module's refusal, verbatim, as a result.
    let document = run(&json!({"verb": "cost",
                               "model": with(json!({"representation": "thc"}))}));
    assert_eq!(document["status"], "fail");
    assert_eq!(document["error_code"], "UNSUPPORTED");
    assert_eq!(
        document["error"],
        serde_json::to_value(bloch::tensor_hypercontraction_refusal()).expect("JSON")
    );
    assert!(document["data"].is_null());
    assert!(!document["content_hash"].as_str().expect("an id").is_empty());

    // What a representation needs and what it does not read, by name.
    for (members, needle) in [
        (
            json!({"representation": "sparse"}),
            "the sparse representation needs `nonzero`",
        ),
        (
            json!({"representation": "df", "auxiliary_rank": 464}),
            "the double factorization needs `eigenvectors`",
        ),
        (
            json!({"representation": "sf", "auxiliary_rank": 464, "nonzero": 5}),
            "`nonzero` is read by `sparse` only",
        ),
        (
            json!({"representation": "sparse", "nonzero": 5, "angle_bits": 9}),
            "`angle_bits` is read by `df` only",
        ),
    ] {
        let message = refused(&json!({"verb": "cost", "model": with(members)}));
        assert!(message.contains(needle), "{needle:?} not in {message}");
    }
}

/// **A value outside a model's domain is the model's own refusal**, and a
/// device the code cannot help is reported as one.
#[test]
fn refusals_are_the_modules_own_and_the_device_is_the_requests() {
    let ctx = Ctx::new();
    // An odd side under the plaquette scheme.
    let document = run(&json!({"verb": "cost", "model": hubbard(5, 4.0, "plaquette", 0.1)}));
    assert_eq!(document["status"], "fail");
    let direct = trotter::run(
        &ctx,
        &trotter::Settings {
            lattice: hubbard::Lattice {
                side: 5,
                hopping: 1.0,
                interaction: 4.0,
            },
            scheme: trotter::Scheme::Plaquette,
            precision: 0.1,
            synthesis_fraction: trotter::DEFAULT_SYNTHESIS_FRACTION,
            hwp_ancillas: 0,
        },
    )
    .expect_err("refused");
    assert_eq!(
        document["error"],
        serde_json::to_value(&direct).expect("JSON")
    );

    // The split-operator schemes stop where their sources' tables stop.
    let document = run(&json!({"verb": "cost", "model": hubbard(20, 4.0, "so_ffft", 2.0)}));
    assert_eq!(document["status"], "fail");
    assert_eq!(document["error_code"], "UNSUPPORTED");
    let direct = trotter::run(
        &ctx,
        &trotter::Settings {
            lattice: hubbard::Lattice {
                side: 20,
                hopping: 1.0,
                interaction: 4.0,
            },
            scheme: trotter::Scheme::SplitOperatorFfft,
            precision: 2.0,
            synthesis_fraction: trotter::DEFAULT_SYNTHESIS_FRACTION,
            hwp_ancillas: 0,
        },
    )
    .expect_err("refused");
    assert_eq!(
        document["error"],
        serde_json::to_value(&direct).expect("JSON")
    );

    // A precision that is not one.
    let document = run(&json!({"verb": "cost",
                               "model": hubbard(8, 4.0, "qubitization", 0.0)}));
    assert_eq!(document["status"], "fail");
    assert_eq!(document["error_code"], "INVALID_INPUT");

    // A device over threshold: no distance helps, and the result says so
    // instead of printing a machine.
    let over = run(
        &json!({"verb": "cost", "model": hubbard(8, 4.0, "qubitization", 0.01),
                           "physical": {"error_rate": 0.02}}),
    );
    assert_eq!(over["status"], "ok", "{}", over["error"]);
    let physical = &over["data"]["physical"];
    assert_eq!(physical["achievable"], false);
    assert!(physical["code_distance"].is_null() && physical["physical_qubits"].is_null());
    assert_eq!(physical["factory"]["status"], "unavailable");
    assert_eq!(over["identity"]["task"]["physical"]["error_rate"], 0.02);

    // A better device is a different request and a smaller machine.
    let default = ok(&hubbard(8, 4.0, "qubitization", 0.01));
    let better = run(
        &json!({"verb": "cost", "model": hubbard(8, 4.0, "qubitization", 0.01),
                             "physical": {"error_rate": 1e-4}}),
    );
    assert_ne!(better["content_hash"], default["content_hash"]);
    assert!(
        count(&better["data"]["physical"]["code_distance"])
            < count(&default["data"]["physical"]["code_distance"])
    );
    assert_eq!(better["data"]["logical"], default["data"]["logical"]);

    // Not a model, and not a member of one.
    let message = refused(&json!({"verb": "cost", "model": {"kind": "heisenberg"}}));
    assert!(message.contains("heisenberg"), "{message}");
    let mut model = hubbard(8, 4.0, "plaquette", 0.3);
    model["boundary"] = "open".into();
    let message = refused(&json!({"verb": "cost", "model": model}));
    assert!(message.contains("boundary"), "{message}");
}

/// The citations of a card, as its JSON gives them.
fn card_references(card: &str) -> Vec<String> {
    let card: Value = serde_json::from_str(card).expect("a card");
    card["citations"]
        .as_array()
        .expect("citations")
        .iter()
        .map(|citation| {
            citation["reference"]
                .as_str()
                .expect("reference")
                .to_owned()
        })
        .collect()
}

/// **The citations are the cards'**, word for word, and the capability
/// document carries every module's statement about its tables.
#[test]
fn citations_are_the_cards_and_capabilities_carry_every_table_statement() {
    let cited = |model: &Value| -> Vec<String> {
        ok(model)["data"]["citations"]
            .as_array()
            .expect("citations")
            .iter()
            .map(|c| c.as_str().expect("text").to_owned())
            .collect()
    };
    let trotter_card = card_references(include_str!(
        "../../crates/qemicore-resource/src/hubbard/trotter.card.json"
    ));
    for citation in cited(&hubbard(8, 4.0, "plaquette", 0.3)) {
        assert!(trotter_card.contains(&citation), "{citation}");
    }
    let qubitization_card = card_references(include_str!(
        "../../crates/qemicore-resource/src/hubbard/qubitization.card.json"
    ));
    assert_eq!(
        cited(&hubbard(8, 4.0, "qubitization", 0.01)),
        qubitization_card
    );
    let first_card = card_references(include_str!(
        "../../crates/qemicore-resource/src/first_quantized.card.json"
    ));
    assert_eq!(
        cited(
            &json!({"kind": "first_quantized", "electrons": 10, "nuclear_charge": 10,
                      "volume": 1e3, "momentum_bits": 3, "precision": 1.6e-3})
        ),
        first_card
    );
    let sf_card = card_references(include_str!(
        "../../crates/qemicore-resource/src/bloch/single_factorization.card.json"
    ));
    assert_eq!(
        cited(
            &json!({"kind": "bloch", "representation": "sf", "spin_orbitals": 4,
                      "mesh": [2, 1, 1], "lambda": 10.0, "precision": 0.0016,
                      "auxiliary_rank": 3})
        ),
        sf_card
    );
    let pseudo_card = card_references(include_str!(
        "../../crates/qemicore-resource/src/first_quantized/pseudopotential.card.json"
    ));
    assert!(
        pseudo_card
            .iter()
            .any(|c| c.contains("npj Quantum Information 10, 130"))
    );

    let capabilities = quantum::capabilities();
    assert!(
        capabilities["verbs"]
            .as_array()
            .expect("verbs")
            .contains(&json!("cost"))
    );
    assert_eq!(capabilities["entry_points"]["cli"]["cost"], "qemicore cost");
    let block = &capabilities["cost"];
    assert_eq!(block["table_check"]["marker"], "UNVERIFIED AGAINST TABLE");
    assert_eq!(
        block["models"]["hubbard"]["schemes"]["plaquette"]["table_check"],
        trotter::TOTALS_UNVERIFIED
    );
    assert_eq!(
        block["models"]["first_quantized"]["table_check"],
        first_quantized::TABLE_UNVERIFIED
    );
    assert_eq!(
        block["models"]["bloch"]["representations"]["thc"]["refused"],
        serde_json::to_value(bloch::tensor_hypercontraction_refusal()).expect("JSON")
    );
    assert_eq!(block["physical"]["default_target_failure"], 0.01);
    assert_eq!(
        block["models"]["first_quantized_pseudopotential"]["logical_qubits"],
        false
    );
}

/// **A constructed block encoding through the verb is
/// `block_encoding::run`, to the bit**: the lowered circuit's text, its
/// registers and counts, `λ` beside the Eq. (60) one-norm, and the cost
/// model's Toffolis per walk query beside its own. Its citations are the
/// card's; it has no table and says so, and no physical estimate. A chain
/// above the lowering ceiling and a coupling outside the model's domain are
/// the module's refusals, a member of another model the resolver's.
#[test]
fn a_constructed_hubbard_block_encoding_is_the_module_called_directly() {
    for (chain, u) in [(1, 4.0), (3, 2.5)] {
        let document = ok(&json!({"kind": "hubbard_block_encoding", "chain": chain,
                                  "hopping": 1.0, "interaction": u}));
        let data = &document["data"];
        let instance = block_encoding::Instance::chain(chain, 1.0, u).expect("an instance");
        let direct = block_encoding::run(&Ctx::new(), &instance).expect("the construction");
        let circuit = &direct.lowered.circuit;
        assert_eq!(data["model"], "hubbard_block_encoding");
        assert_eq!(data["module"], "qemicore_resource::hubbard::block_encoding");
        assert_eq!(
            data["circuit"]["qasm3"].as_str().expect("the circuit"),
            qemicore_interop::qasm3::export(circuit)
        );
        assert_eq!(count(&data["circuit"]["qubits"]), circuit.qubits() as u64);
        let registers: Vec<(u64, u64)> = data["circuit"]["registers"]
            .as_array()
            .expect("registers")
            .iter()
            .map(|r| (count(&r["start"]), count(&r["len"])))
            .collect();
        let expected: Vec<(u64, u64)> = direct
            .lowered
            .layout
            .registers()
            .iter()
            .map(|r| (r.start as u64, r.len as u64))
            .collect();
        assert_eq!(registers, expected);
        assert_eq!(count(&data["logical"]["toffolis"]), direct.toffolis as u64);
        assert_eq!(
            count(&data["circuit"]["gates"]["toffoli"]),
            direct.toffolis as u64
        );
        assert_eq!(
            count(&data["circuit"]["gates"]["gates"]),
            direct.gates as u64
        );
        assert_eq!(
            count(&data["circuit"]["gates"]["rotations"]),
            direct.rotations as u64
        );
        assert_eq!(count(&data["details"]["strings"]), direct.strings as u64);
        assert_eq!(
            count(&data["details"]["strings"]),
            (4 * (chain - 1) + 3 * chain + 1) as u64
        );
        assert_eq!(bits(&data["logical"]["lambda"]), direct.lambda.to_bits());
        assert_eq!(
            bits(&data["details"]["lambda_formula"]),
            direct.lambda_formula.to_bits()
        );
        // λ = 2Bt + Su, the Eq. (60) one-norm on the chain's bonds.
        let formula = 2.0 * (chain - 1) as f64 + chain as f64 * u;
        assert!((direct.lambda - formula).abs() <= 1e-12 * formula);
        assert_eq!(
            bits(&data["details"]["model_toffolis_per_query"]),
            direct.model_toffolis.to_bits()
        );
        assert_eq!(
            count(&data["details"]["model_t_gates_per_query"]),
            qubitization::T_PER_SPIN_ORBITAL * 2 * chain as u64
        );
        assert_eq!(data["table_check"]["status"], "unverified");
        assert!(data["physical"].is_null() && data["house_cost"].is_null());
        assert!(data["physical_omitted"].as_str().is_some());
        let card = card_references(include_str!(
            "../../crates/qemicore-resource/src/hubbard/block_encoding.card.json"
        ));
        let cited: Vec<String> = data["citations"]
            .as_array()
            .expect("citations")
            .iter()
            .map(|c| c.as_str().expect("text").to_owned())
            .collect();
        assert_eq!(cited, card);
    }
    // The other models carry no circuit.
    assert!(ok(&hubbard(8, 4.0, "qubitization", 0.01))["data"]["circuit"].is_null());

    let failed = run(
        &json!({"verb": "cost", "model": {"kind": "hubbard_block_encoding",
                                                        "chain": 9, "hopping": 1.0,
                                                        "interaction": 4.0}}),
    );
    assert_eq!(failed["status"], "fail");
    assert_eq!(failed["error"]["code"], "UNSUPPORTED");
    assert!(
        failed["error"].to_string().contains("9 sites"),
        "{}",
        failed["error"]
    );
    let failed = run(
        &json!({"verb": "cost", "model": {"kind": "hubbard_block_encoding",
                                                        "chain": 2, "hopping": -1.0,
                                                        "interaction": 4.0}}),
    );
    assert_eq!(failed["status"], "fail");
    assert!(
        failed["error"].to_string().contains("hopping"),
        "{}",
        failed["error"]
    );
    let error = refused(
        &json!({"verb": "cost", "model": {"kind": "hubbard_block_encoding",
                                                          "chain": 2, "hopping": 1.0,
                                                          "interaction": 4.0, "side": 4}}),
    );
    assert!(error.contains("side"), "{error}");

    let block = &quantum::capabilities()["cost"]["models"]["hubbard_block_encoding"];
    assert_eq!(block["max_sites"], block_encoding::MAX_SITES);
    assert_eq!(block["table_check"], quantum::CONSTRUCTION_TABLE_CHECK);
}

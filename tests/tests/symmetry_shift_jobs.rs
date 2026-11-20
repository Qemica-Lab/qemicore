//! `task.symmetry_shift = "particle_number"`: the particle-number shift of a
//! resource estimate, through a job.
//!
//! The shifts are validated where they live
//! (`qemicore_resource::symmetry_shift`: the spectra of the sector, the
//! published one-norms). What is held here is the wiring:
//!
//! - **The library, to the bit.** The headline `lambda` of a shifted job is
//!   `shift_integrals` with the monomial norm on the Hamiltonian the job
//!   builds, rebuilt here from the job's own resolved SCF settings; the
//!   electron number is the molecule's, or the active space's.
//! - **The factorized rows.** Each row is costed under its own factor shift:
//!   its one-norm does not rise, the constant the shift leaves is the core
//!   energy the row's offset restores, and the record states the descent.
//! - **Identity.** `"off"` is the member left out, and the run id recorded
//!   before the member existed is unchanged.
//! - **Refusals by name**: tensor hypercontraction, cells, retained
//!   interactions and everything else the shift was not measured with, from
//!   the run, the plan and the canonical document alike.
//!
//! The systems are H2 and water in STO-3G.

#![allow(clippy::float_cmp, reason = "tests compare method output to the bit")]

use qemicore::basis::BasisSet;
use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, ResourceInfo, Status};
use qemicore::corr::ao2mo;
use qemicore::ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore::mol::io;
use qemicore::scf::driver::ScfSettings;
use qemicore::scf::rhf;
use qemicore::workflow;
use qemicore_resource::hamiltonian;
use qemicore_resource::symmetry_shift::{CoefficientNorm, SymmetryShift, shift_integrals};
use serde_json::{Value, json};

const H2: &str = "H 0 0 0\nH 0 0 0.74";
const WATER: &str = "3\nwater\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n";

fn document(geom: &str, task: &Value, engine: &Value) -> Value {
    let mut task = task.clone();
    task["prop"] = json!("resource");
    json!({
        "mol": {"geom": geom},
        "method": {"method": "RHF", "basis": "STO-3G"},
        "task": task,
        "engine": engine
    })
}

fn shifted(geom: &str, task: &Value, engine: &Value) -> Value {
    let mut task = task.clone();
    task["symmetry_shift"] = json!("particle_number");
    document(geom, &task, engine)
}

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

fn run(document: &Value) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), &spec(document)).expect("execute");
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    result
}

fn resource(document: &Value) -> ResourceInfo {
    run(document).resource.expect("resource")
}

fn run_id(document: &Value) -> String {
    workflow::plan(&spec(document), u64::MAX)
        .expect("plan")
        .run_id
}

fn canonical(document: &Value) -> Value {
    serde_json::to_value(workflow::settings::canonical_spec(&spec(document)).expect("canonical"))
        .expect("json")
}

/// The run, the plan and the canonical document refuse `document` in the
/// same words.
fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ran = match workflow::execute(&Ctx::new(), &spec) {
        Err(error) => error,
        Ok(result) => result.error.expect("the job was refused"),
    };
    let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    let canonical = workflow::settings::canonical_spec(&spec).expect_err("no canonical document");
    assert_eq!(ran.to_string(), planned.to_string());
    assert_eq!(ran.to_string(), canonical.to_string());
    ran
}

/// **The headline estimate is the library shift.** Water in STO-3G, ten
/// electrons: the job's Hamiltonian is rebuilt from the SCF the job's own
/// resolved settings converge, its unshifted one-norm is the unshifted job's
/// to the bit, and `shift_integrals` on it gives the job's `a₁`, `a₂`,
/// offset and `lambda` to the bit. The query count falls with the norm.
#[test]
fn the_headline_lambda_is_the_library_shift_of_the_integrals() {
    let ctx = Ctx::new();
    let plain_document = document(WATER, &json!({}), &json!({}));
    let settled = workflow::settings::resolve(&spec(&plain_document)).expect("settings");
    let mol = io::parse(WATER, io::Format::Xyz, 0, 1).expect("molecule");
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let engine = MdEngine::new();
    let one_electron = |operator| {
        engine
            .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let h_core = one_electron(OneElectronOperator::Kinetic)
        .axpy(1.0, &one_electron(OneElectronOperator::NuclearAttraction))
        .expect("core Hamiltonian");
    let scf = rhf::run(
        &ctx,
        &mol,
        &basis,
        &engine,
        ScfSettings {
            keep_integrals: true,
            ..settled.scf
        },
    )
    .expect("RHF");
    let eri = scf.eri.as_ref().expect("the dense integrals");
    let h = ao2mo::one_electron(&h_core, &scf.coefficients).expect("h");
    let g = ao2mo::full(&ctx, eri, &scf.coefficients).expect("(pq|rs)");

    let plain = resource(&plain_document);
    assert_eq!(
        plain.lambda.to_bits(),
        hamiltonian::lambda(&h, &g)
            .expect("lambda")
            .total()
            .to_bits(),
        "the Hamiltonian rebuilt here is the job's"
    );
    assert!(plain.symmetry_shift.is_none());
    let written = serde_json::to_string(&plain).expect("json");
    assert!(!written.contains("symmetry_shift"), "{written}");

    let direct = shift_integrals(
        SymmetryShift::ParticleNumber { electrons: 10 },
        CoefficientNorm::Monomial,
        &h,
        &g,
    )
    .expect("shift");
    let result = run(&shifted(WATER, &json!({}), &json!({})));
    let moved = result.resource.as_ref().expect("resource");
    let block = moved.symmetry_shift.as_ref().expect("the shift block");
    println!(
        "water STO-3G: lambda {:.6} -> {:.6} Ha, a1 = {:.6}, a2 = {:.6}, offset {:.6} Ha",
        block.lambda_before,
        block.lambda_after,
        block.linear_ha,
        block.quadratic_ha,
        block.energy_offset_ha
    );
    assert_eq!(block.kind, "particle_number");
    assert_eq!(block.norm, "monomial");
    assert_eq!(block.electrons, 10);
    assert_eq!(block.linear_ha.to_bits(), direct.shift.linear.to_bits());
    assert_eq!(
        block.quadratic_ha.to_bits(),
        direct.shift.quadratic.to_bits()
    );
    assert_eq!(
        block.energy_offset_ha.to_bits(),
        direct.shift.energy_offset.to_bits()
    );
    assert_eq!(block.lambda_before.to_bits(), plain.lambda.to_bits());
    assert_eq!(block.lambda_after.to_bits(), direct.lambda_after.to_bits());
    assert_eq!(moved.lambda.to_bits(), direct.lambda_after.to_bits());
    assert_eq!(
        moved.lambda.to_bits(),
        (moved.lambda_one_body + moved.lambda_two_body).to_bits()
    );
    assert!(moved.lambda < plain.lambda);
    assert!(moved.queries < plain.queries);
    assert_eq!(moved.orbitals, plain.orbitals);
    assert!(block.encodings.is_empty() && moved.encodings.is_empty());
    // The classical energy of the job is untouched.
    assert_eq!(
        result.energy.total.to_bits(),
        run(&plain_document).energy.total.to_bits()
    );
    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(
        report.contains("### Particle-number symmetry shift"),
        "{report}"
    );
    assert!(report.contains("for `10` electrons"), "{report}");
}

/// **In an active space the sector is the active space's.** A (4e, 4o)
/// window of water: the shift is made for four electrons, starts from the
/// unshifted job's one-norm to the bit and does not raise it.
#[test]
fn an_active_space_is_shifted_for_its_own_electrons() {
    let window = json!({"active_space": {"electrons": 4, "orbitals": 4}});
    let plain = resource(&document(WATER, &window, &json!({})));
    let moved = resource(&shifted(WATER, &window, &json!({})));
    let block = moved.symmetry_shift.as_ref().expect("the shift block");
    assert_eq!(block.electrons, 4);
    assert_eq!(block.lambda_before.to_bits(), plain.lambda.to_bits());
    assert_eq!(block.lambda_after.to_bits(), moved.lambda.to_bits());
    assert!(
        moved.lambda < plain.lambda,
        "{} {}",
        moved.lambda,
        plain.lambda
    );
    assert_eq!(
        block.energy_offset_ha.to_bits(),
        (block.linear_ha * 4.0 + block.quadratic_ha * 16.0).to_bits()
    );
    // The Hamiltonian the job is for, and its active space, are what they were.
    assert_eq!(moved.active_space, plain.active_space);
}

/// **Each factorized row is costed under its own factor shift.** Water with
/// a Cholesky factorization: both rows are present, neither one-norm rises,
/// the record of each states its descent, and the constant the shift leaves
/// is the core energy the row's offset restores.
#[test]
fn factorized_rows_are_costed_under_their_own_shift() {
    let engine = json!({"cholesky_threshold": 1e-8});
    let plain = resource(&document(WATER, &json!({}), &engine));
    let moved = resource(&shifted(WATER, &json!({}), &engine));
    let block = moved.symmetry_shift.as_ref().expect("the shift block");
    let names: Vec<&str> = moved
        .encodings
        .iter()
        .map(|e| e.encoding.as_str())
        .collect();
    assert_eq!(names, ["single-factorization", "double-factorization"]);
    assert_eq!(block.encodings.len(), 2);
    for ((row, before), record) in moved
        .encodings
        .iter()
        .zip(&plain.encodings)
        .zip(&block.encodings)
    {
        println!(
            "water STO-3G {}: untruncated lambda {:.6} -> {:.6} Ha; costed row {:.6} -> {:.6} Ha, \
             Toffolis {} -> {}; {} factors shifted, {} passes, stopped {}",
            row.encoding,
            record.lambda_before,
            record.lambda_after,
            before.lambda,
            row.lambda,
            before.toffolis,
            row.toffolis,
            record.factors_shifted,
            record.sweeps,
            record.converged
        );
        assert_eq!(record.encoding, row.encoding);
        assert!(record.lambda_after <= record.lambda_before);
        // The unshifted row is costed over the same factors: its norm is the
        // record's starting point up to the factorization's residual and the
        // truncation of the second factorization.
        assert!(
            (record.lambda_before - before.lambda).abs() < 1e-5 * before.lambda,
            "{} against {}",
            record.lambda_before,
            before.lambda
        );
        assert!(
            (record.lambda_after - row.lambda).abs() < 1e-5 * before.lambda,
            "{} against {}",
            record.lambda_after,
            row.lambda
        );
        assert!(row.lambda < before.lambda, "{}", row.encoding);
        assert!(row.toffolis <= before.toffolis, "{}", row.encoding);
        assert!(record.factors_shifted > 0);
        let offset = row.energy_offset.as_ref().expect("offset");
        let unshifted = before.energy_offset.as_ref().expect("offset");
        assert_eq!(unshifted.core_energy, 0.0);
        assert_eq!(
            offset.core_energy.to_bits(),
            record.energy_offset_ha.to_bits(),
            "the constant is folded into the core energy the offset restores"
        );
        assert_eq!(
            offset.nuclear_repulsion.to_bits(),
            unshifted.nuclear_repulsion.to_bits()
        );
    }
    // The headline is shifted on the integrals, independently of the rows.
    assert_eq!(block.lambda_before.to_bits(), plain.lambda.to_bits());
    assert!(moved.lambda < plain.lambda);
    let report =
        qemicore::common::report::markdown::render(&run(&shifted(WATER, &json!({}), &engine)))
            .expect("report");
    assert!(report.contains("| `double-factorization` |"), "{report}");
}

/// **Identity.** The id recorded by the CLI built before the member existed
/// is unchanged; `"off"` is the member left out; the canonical document
/// carries the key only for the shift, in one spelling.
#[test]
fn the_member_is_in_the_identity_only_when_it_names_the_shift() {
    let base = document(H2, &json!({}), &json!({}));
    assert_eq!(run_id(&base), "f4b15bd2");
    for same in ["off", "Off", " OFF "] {
        let spelled = document(H2, &json!({"symmetry_shift": same}), &json!({}));
        assert_eq!(run_id(&spelled), "f4b15bd2", "{same}");
        assert!(canonical(&spelled)["task"].get("symmetry_shift").is_none());
    }
    assert!(canonical(&base)["task"].get("symmetry_shift").is_none());
    let named = document(
        H2,
        &json!({"symmetry_shift": "Particle_Number"}),
        &json!({}),
    );
    assert_ne!(run_id(&named), "f4b15bd2");
    assert_eq!(run_id(&named), run_id(&shifted(H2, &json!({}), &json!({}))));
    assert_eq!(
        canonical(&named)["task"]["symmetry_shift"],
        "particle_number"
    );
    // The canonical document of a shifted job is itself a shifted job.
    let again = canonical(&shifted(
        WATER,
        &json!({}),
        &json!({"cholesky_threshold": 1e-8}),
    ));
    assert_eq!(
        run_id(&again),
        run_id(&shifted(
            WATER,
            &json!({}),
            &json!({"cholesky_threshold": 1e-8})
        ))
    );
    let capabilities = workflow::capabilities_document().expect("capabilities");
    assert_eq!(
        capabilities["resource_symmetry_shift"]["member"],
        "task.symmetry_shift"
    );
}

/// **What the shift was not measured with is refused by name.**
#[test]
fn refusals_are_by_name() {
    let factorized = json!({"cholesky_threshold": 1e-8});
    let unknown = refused(&document(
        H2,
        &json!({"symmetry_shift": "spin"}),
        &json!({}),
    ));
    assert_eq!(unknown.code(), "INVALID_INPUT", "{unknown}");
    assert!(unknown.to_string().contains("task.symmetry_shift"));

    let cases: Vec<(Value, &str)> = vec![
        (
            shifted(H2, &json!({"encoding": {"thc": {"rank": 3}}}), &factorized),
            "tensor hypercontraction",
        ),
        (
            shifted(
                H2,
                &json!({"encoding": {"sf_allocation": {"algorithm_target_ha": 1e-3}}}),
                &factorized,
            ),
            "task.encoding.sf_allocation",
        ),
        (
            shifted(H2, &json!({"sparsity": {}}), &json!({})),
            "task.sparsity",
        ),
        (
            shifted(H2, &json!({"spectral": {}}), &factorized),
            "task.spectral",
        ),
        (
            shifted(H2, &json!({}), &json!({"fock": "df"})),
            "engine.fock",
        ),
        (
            shifted(
                H2,
                &json!({}),
                &json!({"interaction": {"kind": "spectral", "cholesky_threshold": 1e-8, "spectral_threshold": 1e-6}}),
            ),
            "engine.interaction",
        ),
        (
            shifted(
                H2,
                &json!({"active_space": {"electrons": 2, "orbitals": 2, "diagnostic": "nevpt2"}}),
                &json!({}),
            ),
            "task.active_space.diagnostic",
        ),
    ];
    for (document, needle) in cases {
        let error = refused(&document);
        assert_eq!(error.code(), "UNSUPPORTED", "{needle}: {error}");
        let text = error.to_string();
        assert!(text.contains("task.symmetry_shift"), "{needle}: {text}");
        assert!(text.contains(needle), "{needle}: {text}");
    }

    // Not a resource estimate.
    let mut energy = shifted(H2, &json!({}), &json!({}));
    energy["task"]["prop"] = json!("energy");
    let error = refused(&energy);
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(error.to_string().contains("task.prop"), "{error}");

    // A cell: a Bloch Hamiltonian is not shifted.
    let cell = json!({
        "mol": {"geom": "H2\n0.529177210903\n6 0 0\n0 6 0\n0 0 6\nH\n2\nDirect\n0.25 0.25 0.25\n0.25 0.25 0.483333333333333\n", "format": "poscar"},
        "method": {"method": "GTO-HF", "basis": "STO-3G"},
        "task": {"prop": "resource", "symmetry_shift": "particle_number"},
        "cell": {"periodic": [true, true, true], "gaussian": {"kmesh": [1, 1, 1]}}
    });
    let error = refused(&cell);
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(error.to_string().contains("[cell]"), "{error}");
}

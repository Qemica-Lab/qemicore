//! `engine.eri_kernel = "matrix"`: the matrix-form four-centre kernel,
//! through a job.
//!
//! The kernel is validated where it lives (`qemicore_ints`, the matrix-form
//! module of the native engine). What is held here is the wiring:
//!
//! - **The same calculation to rounding.** Water and ammonia in cc-pVDZ:
//!   Hartree–Fock, B3LYP and MP2 on the stored integrals and a PBE energy
//!   on the integral-direct build agree with the default kernel's within
//!   `1e-10` Hartree, in the same number of iterations; CCSD(T) and CASSCF
//!   read the same stored array.
//! - **Thread independence.** The same bits on one thread and on four.
//! - **Provenance.** `run.engine` names the engine that ran.
//! - **Identity.** A job that does not name the kernel, or names
//!   `"scalar"`, has the run id it had before the member existed; a job on
//!   the matrix kernel has another, and writes the member.
//! - **The plan** prices the job as the default kernel's: the matrix form of
//!   the shell pairs is not counted, and the capabilities entry says so.
//! - **Refusals**, by member, from the run, the plan and the canonical
//!   document.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare method output to the bit and keep one scenario per function"
)]

use std::fmt::Write as _;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::CalcResult;
use qemicore::workflow;
use serde_json::{Value, json};

const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
const AMMONIA: &str =
    "N 0 0 0.1173\nH 0 0.9377 -0.2737\nH 0.8121 -0.4689 -0.2737\nH -0.8121 -0.4689 -0.2737";

/// The matrix kernel's tolerance against the default one, in Hartree.
const AGREEMENT: f64 = 1e-10;

fn document(geom: &str, method: &str, functional: &str, engine: &Value) -> Value {
    let mut block = json!({"method": method, "basis": "cc-pVDZ"});
    if !functional.is_empty() {
        block["functional"] = json!(functional);
    }
    json!({"mol": {"geom": geom}, "method": block, "engine": engine})
}

fn matrix() -> Value {
    json!({"eri_kernel": "matrix"})
}

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

fn run(document: &Value) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, &spec(document)).expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    result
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

/// Both kernels on one job: the energies within [`AGREEMENT`], the same
/// iteration count, and each result naming its engine.
fn compared(label: &str, default: &Value, on_matrix: &Value) -> (CalcResult, CalcResult) {
    let (scalar, matrix) = (run(default), run(on_matrix));
    let difference = matrix.energy.total - scalar.energy.total;
    println!(
        "{label}: matrix - scalar = {difference:+.2e} Eh, iterations {} against {}",
        matrix.diag.iterations, scalar.diag.iterations
    );
    assert!(difference.abs() < AGREEMENT, "{label}: {difference:e}");
    assert_eq!(matrix.diag.iterations, scalar.diag.iterations, "{label}");
    assert_eq!(scalar.run.engine, "native-md", "{label}");
    assert_eq!(matrix.run.engine, "native-md-matrix", "{label}");
    assert_ne!(matrix.run.id, scalar.run.id, "{label}");
    (scalar, matrix)
}

/// **Water and ammonia in cc-pVDZ on the stored integrals.** Hartree–Fock,
/// B3LYP and MP2 on the matrix kernel are the default kernel's energies
/// within `1e-10` Hartree, in the same number of iterations.
#[test]
fn the_stored_build_on_the_matrix_kernel_is_the_default_kernels_energy() {
    for (name, geom) in [("H2O", WATER), ("NH3", AMMONIA)] {
        for (method, functional) in [("RHF", ""), ("RHF", "B3LYP"), ("MP2", "")] {
            let label = format!("{name} {method} {functional}/cc-pVDZ");
            let (scalar, matrix) = compared(
                &label,
                &document(geom, method, functional, &json!({})),
                &document(geom, method, functional, &matrix()),
            );
            if method == "MP2" {
                let correlation = |result: &CalcResult| result.energy.correlation.expect("E(corr)");
                assert!(
                    (correlation(&matrix) - correlation(&scalar)).abs() < AGREEMENT,
                    "{label}"
                );
            }
        }
    }
}

/// **Water, PBE/cc-pVDZ on the integral-direct build.** The matrix kernel
/// reaches the direct Fock build: the same energy within `1e-10` Hartree
/// and the same iteration count as the default kernel's direct job.
#[test]
fn the_direct_build_on_the_matrix_kernel_is_the_default_kernels_energy() {
    compared(
        "H2O PBE/cc-pVDZ, direct",
        &document(WATER, "RHF", "PBE", &json!({"fock": "direct"})),
        &document(
            WATER,
            "RHF",
            "PBE",
            &json!({"fock": "direct", "eri_kernel": "matrix"}),
        ),
    );
}

/// **The correlated methods read the stored array.** CCSD(T) on water in
/// STO-3G, CASSCF(2,2) on stretched H2 in 6-31G and an open-shell UHF agree
/// with the default kernel's.
#[test]
fn coupled_cluster_casscf_and_an_open_shell_run_on_the_matrix_kernel() {
    let small = |method: &str, engine: Value| {
        json!({
            "mol": {"geom": WATER},
            "method": {"method": method, "basis": "STO-3G"},
            "engine": engine
        })
    };
    compared(
        "H2O CCSD(T)/STO-3G",
        &small("CCSD(T)", json!({})),
        &small("CCSD(T)", matrix()),
    );
    let casscf = |engine: Value| {
        json!({
            "mol": {"geom": "H 0 0 0\nH 0 0 1.2"},
            "method": {"method": "CASSCF", "basis": "6-31G"},
            "task": {"active_space": {"electrons": 2, "orbitals": 2}},
            "engine": engine
        })
    };
    compared(
        "H2 CASSCF(2,2)/6-31G",
        &casscf(json!({})),
        &casscf(matrix()),
    );
    let radical = |engine: Value| {
        json!({
            "mol": {"geom": "O 0 0 0\nH 0 0 0.97", "mult": 2},
            "method": {"method": "UHF", "basis": "6-31G"},
            "engine": engine
        })
    };
    compared("OH UHF/6-31G", &radical(json!({})), &radical(matrix()));
}

/// **The same bits on one thread and on four**, on the stored and on the
/// direct build.
#[test]
fn the_matrix_kernel_does_not_depend_on_the_thread_count() {
    for engine in [matrix(), json!({"fock": "direct", "eri_kernel": "matrix"})] {
        let job = document(WATER, "RHF", "", &engine);
        let energy = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool")
                .install(|| run(&job))
        };
        let (one, four) = (energy(1), energy(4));
        assert_eq!(one.energy.total.to_bits(), four.energy.total.to_bits());
        assert_eq!(one.diag.iterations, four.diag.iterations);
        assert_eq!(one.diag.residual.to_bits(), four.diag.residual.to_bits());
    }
}

/// **Identity.** The job that does not name the kernel keeps the id
/// recorded before the member existed, `"scalar"` is that job, and the
/// matrix job writes the member.
#[test]
fn the_member_is_in_the_identity_only_when_it_names_the_matrix_kernel() {
    // Recorded by the CLI built before the member existed: water,
    // RHF/cc-pVDZ and nothing else; the same with PBE on the direct build.
    let before = document(WATER, "RHF", "", &json!({}));
    assert_eq!(run_id(&before), "78c5a594");
    assert!(canonical(&before)["engine"].get("eri_kernel").is_none());
    let direct = document(WATER, "RHF", "PBE", &json!({"fock": "direct"}));
    assert_eq!(run_id(&direct), "199dc467");

    for spelling in ["scalar", "Scalar"] {
        let spelled = document(WATER, "RHF", "", &json!({"eri_kernel": spelling}));
        assert_eq!(run_id(&spelled), "78c5a594");
        assert!(canonical(&spelled)["engine"].get("eri_kernel").is_none());
    }

    let asked = document(WATER, "RHF", "", &matrix());
    assert_ne!(run_id(&asked), "78c5a594");
    let written = canonical(&asked);
    assert_eq!(written["engine"]["eri_kernel"], "matrix");
    assert_eq!(written["engine"]["fock"], "dense");
    // The canonical document is a job, and the same one.
    assert_eq!(run_id(&written), run_id(&asked));
    assert_eq!(
        run_id(&document(
            WATER,
            "RHF",
            "",
            &json!({"eri_kernel": "MATRIX"})
        )),
        run_id(&asked)
    );
}

/// **The plan.** The matrix job is priced as the default kernel's — the
/// matrix form of the shell pairs is not in the figure — and the
/// capabilities entry states that, the measured speed and what is not
/// done.
#[test]
fn the_plan_is_the_default_kernels_and_the_capabilities_say_what_is_missing() {
    let memory = |engine: &Value| {
        workflow::plan(&spec(&document(WATER, "MP2", "", engine)), u64::MAX)
            .expect("plan")
            .memory
            .required_bytes
    };
    assert_eq!(memory(&matrix()), memory(&json!({})));

    let entry = &workflow::capabilities_document().expect("capabilities")["eri_kernel"];
    assert_eq!(entry["member"], "engine.eri_kernel");
    assert_eq!(entry["default"], "scalar");
    assert_eq!(entry["not_default"], true);
    let text = entry.to_string();
    for stated in [
        "14.75 s",
        "8.49 s",
        "1.74 times",
        "3.44 s",
        "1.51 s",
        "loaded machine",
        "libcint's 5.2 s",
        "2.3e-15",
        "s and p shells",
        "is not in it",
    ] {
        assert!(text.contains(stated), "{stated}: {text}");
    }
}

/// **Refusals, by member.** An unknown spelling, and everything the kernel
/// is not wired with: a fitted build, named or resolved; a range-separated
/// functional; other properties; a correlated method on the direct build;
/// other methods, Hamiltonians and members.
#[test]
fn everything_the_kernel_is_not_wired_with_is_refused_by_member() {
    let error = refused(&document(WATER, "RHF", "", &json!({"eri_kernel": "simd"})));
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    assert_eq!(
        serde_json::to_value(&error).expect("json")["field"],
        "engine.eri_kernel"
    );

    let unsupported = |document: &Value, named: &str| {
        let error = refused(document);
        assert_eq!(error.code(), "UNSUPPORTED", "{error}");
        let stated = error.to_string();
        assert!(stated.contains("engine.eri_kernel"), "{stated}");
        assert!(stated.contains(named), "{named}: {stated}");
    };
    let with = |extra: Value| {
        let mut engine = matrix();
        for (key, value) in extra.as_object().expect("an object") {
            engine[key] = value.clone();
        }
        engine
    };

    // No four-centre integral is evaluated: the choice would change nothing.
    unsupported(
        &document(WATER, "RHF", "", &with(json!({"fock": "df"}))),
        "no four-centre one",
    );
    // The same when the build is not named and resolves to the fit: six
    // waters in cc-pVDZ are 144 functions, above the dense default.
    let mut cluster = String::new();
    for copy in 0..6 {
        let shift = 4.0 * f64::from(copy);
        let _ = write!(
            cluster,
            "O {shift} 0 0\nH {shift} 0.757 0.587\nH {shift} -0.757 0.587\n"
        );
    }
    unsupported(
        &document(cluster.trim_end(), "RHF", "", &matrix()),
        "resolves to the density-fitted one",
    );
    // Attenuated integrals are not the kernel's.
    for functional in ["wB97X-V", "wB97M-V", "B97M-V"] {
        unsupported(&document(WATER, "RHF", functional, &matrix()), "functional");
    }
    // Derivative integrals come from the default kernel: not tested, refused.
    for prop in ["gradient", "optimize", "frequencies", "polarizability"] {
        let mut job = document(WATER, "RHF", "", &matrix());
        job["task"] = json!({"prop": prop});
        unsupported(&job, "task.prop");
    }
    // A correlated method reads stored integrals, and the direct build has
    // none.
    unsupported(
        &document(WATER, "MP2", "", &with(json!({"fock": "direct"}))),
        "stores none",
    );
    // Methods outside the list.
    for method in ["SCI", "NEVPT2", "ECP-HF", "X2C-RHF"] {
        let mut job = document(WATER, method, "", &matrix());
        job["task"] = json!({"active_space": {"electrons": 4, "orbitals": 4}});
        unsupported(&job, "engine.eri_kernel");
    }
    // Members outside the list.
    unsupported(
        &document(
            WATER,
            "RHF",
            "",
            &with(json!({"fock": "direct", "screening": "density"})),
        ),
        "engine.screening",
    );
    unsupported(
        &document(WATER, "MP2", "", &with(json!({"cholesky_threshold": 1e-6}))),
        "engine.cholesky_threshold",
    );
    let mut solvated = document(WATER, "RHF", "", &matrix());
    solvated["method"]["solvent"] = json!("cpcm");
    solvated["method"]["dielectric"] = json!(78.39);
    unsupported(&solvated, "method.");
    let mut active = document(WATER, "RHF", "", &matrix());
    active["task"] = json!({"active_space": {"electrons": 2, "orbitals": 2}});
    unsupported(&active, "task.active_space");
}

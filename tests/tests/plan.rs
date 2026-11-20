//! `qemicore plan`: a promise the run keeps.
//!
//! The plan is made from the same code the executor dispatches on, and these
//! tests hold the two together: the run id a plan names is the id the run
//! carries, the level and rationale are the ones the result reports, the
//! refusals are the run's refusals, and the memory verdict is the one the
//! memory budget would give.

use std::path::PathBuf;
use std::process::Command;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::workflow;

const WATER: &str = "3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n";
const NAPHTHALENE: &str = "18\nnaphthalene\nC 0.000 0.712 0.000\nC 0.000 -0.712 0.000\nC 1.225 1.400 0.000\nC 1.225 -1.400 0.000\nC -1.225 1.400 0.000\nC -1.225 -1.400 0.000\nC 2.430 0.700 0.000\nC 2.430 -0.700 0.000\nC -2.430 0.700 0.000\nC -2.430 -0.700 0.000\nH 1.230 2.485 0.000\nH 1.230 -2.485 0.000\nH -1.230 2.485 0.000\nH -1.230 -2.485 0.000\nH 3.370 1.240 0.000\nH 3.370 -1.240 0.000\nH -3.370 1.240 0.000\nH -3.370 -1.240 0.000\n";
const GIB: u64 = 1 << 30;

#[test]
fn moving_geometry_esp_plans_bound_the_final_native_fit() {
    let mut request = spec(
        "He 0 0 0\nH 0 0 1.1",
        r#""method":{"method":"RHF","basis":"STO-3G"},"task":{"prop":"optimize"},"engine":{"stability":{"mode":"off"}}"#,
    );
    request.mol.charge = 1;
    let baseline = workflow::plan(&request, GIB).unwrap();
    let mol = qemicore::mol::io::xyz::parse("2\nHeH+\nHe 0 0 0\nH 0 0 1.1\n", 1, 1).unwrap();
    let basis = qemicore::basis::BasisSet::build("STO-3G", &mol).unwrap();
    let ordinary = qemicore_props::population::owned::workspace_bytes(
        qemicore_props::population::owned::Scheme::Lowdin,
        &basis,
        &mol,
    )
    .unwrap()
    .max(qemicore_props::native_moments::workspace_bytes(&Ctx::new(), &mol, &basis).unwrap());
    for scheme in [
        qemicore_props::esp::Scheme::Chelpg,
        qemicore_props::esp::Scheme::MerzKollman,
        qemicore_props::esp::Scheme::Resp,
    ] {
        request.task.charges = Some(scheme.name().into());
        let bound = qemicore_props::esp::geometry_bound_workspace_bytes(&mol, scheme).unwrap();
        let expected = baseline.memory.required_bytes - ordinary + ordinary.max(bound);
        let plan = workflow::plan(&request, expected).unwrap();
        assert_eq!(plan.memory.required_bytes, expected);
        let ctx = Ctx::new().with_memory_limit(expected);
        let result = workflow::execute(&ctx, &request).unwrap();
        assert_ne!(
            result.status,
            qemicore::common::schema::result::Status::Fail,
            "{:?}",
            result.error
        );
        assert!(result.opt.as_ref().unwrap().converged);
        assert!(result.props.as_ref().unwrap().esp.is_some());
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn esp_planning_reuses_atomic_outputs_and_admits_joint_diagnostics_exactly() {
    let mut request = spec(
        WATER,
        r#""method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":"direct"},"task":{"bond_orders":true,"multipoles":{"ranks":[5,12]}}"#,
    );
    let base = workflow::plan(&request, GIB).unwrap();
    let mol = qemicore::mol::io::xyz::parse(WATER, 0, 1).unwrap();
    let basis = qemicore::basis::BasisSet::build("STO-3G", &mol).unwrap();
    let ctx = Ctx::new();
    let before = (qemicore_props::bond_order::workspace_bytes(7, 3).unwrap() + (1 << 20))
        .max(qemicore_props::multipole::owned::workspace_bytes(&ctx, &mol, &basis, 12).unwrap());
    for scheme in [
        qemicore_props::esp::Scheme::Chelpg,
        qemicore_props::esp::Scheme::MerzKollman,
        qemicore_props::esp::Scheme::Resp,
    ] {
        request.task.charges = Some(scheme.name().into());
        let expected = base.memory.required_bytes - before
            + before.max(qemicore_props::esp::workspace_bytes(&mol, scheme).unwrap());
        let plan = workflow::plan(&request, expected).unwrap();
        assert_eq!(plan.memory.required_bytes, expected);
        assert!(plan.memory.fits);
        assert!(!workflow::plan(&request, expected - 1).unwrap().memory.fits);
        let root = Ctx::new().with_memory_limit(expected);
        let result = workflow::execute(&root, &request).unwrap();
        assert_ne!(
            result.status,
            qemicore::common::schema::result::Status::Fail,
            "{:?}",
            result.error
        );
        let props = result.props.unwrap();
        assert!(props.esp.is_some() && props.bond_orders.is_some() && props.multipoles.is_some());
        assert_eq!(root.memory().used(), 0);
    }
}

#[test]
fn bond_index_plan_prices_sequential_scratch_and_simultaneous_output_sets() {
    let mut request = spec(
        WATER,
        r#""method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":"direct"}"#,
    );
    let base = workflow::plan(&request, GIB).unwrap();
    let mol = qemicore::mol::io::xyz::parse(WATER, 0, 1).unwrap();
    let basis = qemicore::basis::BasisSet::build("STO-3G", &mol).unwrap();
    let ctx = Ctx::new();
    let ordinary = qemicore_props::population::owned::workspace_bytes(
        qemicore_props::population::owned::Scheme::Lowdin,
        &basis,
        &mol,
    )
    .unwrap()
    .max(qemicore_props::native_moments::workspace_bytes(&ctx, &mol, &basis).unwrap());
    // Seven AO owners and an optional 7x7 difference matrix occupy the
    // existing one-MiB input class. The three returned pair records are separate.
    let bond = qemicore_props::bond_order::workspace_bytes(7, 3).unwrap() + (1 << 20);
    request.task.bond_orders = true;
    for compact in [false, true] {
        let mut scratch = ordinary.max(bond);
        let mut output = 3 * 128 + 16_384;
        if compact {
            request.task.multipoles = Some(qemicore::common::schema::job::MultipoleSpec {
                ranks: vec![5, 12],
                origin_bohr: None,
            });
            scratch = scratch.max(
                qemicore_props::multipole::owned::workspace_bytes(&ctx, &mol, &basis, 12).unwrap(),
            );
            output += 32_768;
        }
        let expected = base.memory.required_bytes - ordinary + scratch + 2 * output;
        let planned = workflow::plan(&request, expected).unwrap();
        assert_eq!(planned.memory.required_bytes, expected);
        assert!(planned.memory.fits);
        assert!(!workflow::plan(&request, expected - 1).unwrap().memory.fits);
        let root = Ctx::new().with_memory_limit(expected);
        let result = workflow::execute(&root, &request).unwrap();
        assert_ne!(
            result.status,
            qemicore::common::schema::result::Status::Fail,
            "{:?}",
            result.error
        );
        assert!(matches!(
            result.props.unwrap().bond_orders,
            Some(qemicore::common::schema::bond_order::BondOrderResult::Computed { .. })
        ));
        assert_eq!(root.memory().used(), 0);
    }
}

#[test]
fn compact_multipole_plan_includes_native_scratch_and_two_retained_documents() {
    let mut request = spec(
        WATER,
        r#""method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":"direct"}"#,
    );
    let base = workflow::plan(&request, GIB).unwrap();
    let mol = qemicore::mol::io::xyz::parse(WATER, 0, 1).unwrap();
    let basis = qemicore::basis::BasisSet::build("STO-3G", &mol).unwrap();
    let ctx = Ctx::new();
    let scratch = qemicore_props::population::owned::workspace_bytes(
        qemicore_props::population::owned::Scheme::Lowdin,
        &basis,
        &mol,
    )
    .unwrap()
    .max(qemicore_props::native_moments::workspace_bytes(&ctx, &mol, &basis).unwrap());
    let compact =
        qemicore_props::multipole::owned::workspace_bytes(&ctx, &mol, &basis, 12).unwrap();
    request.task.multipoles = Some(qemicore::common::schema::job::MultipoleSpec {
        ranks: vec![1, 5, 12],
        origin_bohr: None,
    });
    let expected = base.memory.required_bytes - scratch + scratch.max(compact) + 2 * 32_768;
    let exact = workflow::plan(&request, expected).unwrap();
    assert_eq!(exact.memory.required_bytes, expected);
    assert!(exact.memory.fits);
    assert!(!workflow::plan(&request, expected - 1).unwrap().memory.fits);
}

fn spec(geom: &str, body: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"charge":0,"mult":1,"geom":{geom}}},{body}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

fn binary() -> Option<PathBuf> {
    let mut dir = std::env::current_exe().ok()?;
    dir.pop();
    dir.pop();
    let path = dir.join(format!("qemicore{}", std::env::consts::EXE_SUFFIX));
    path.is_file().then_some(path)
}

/// **The plan's identity, level and rationale are the run's**, with and
/// without a contract, and the canonical spec it shows is the one that hashes
/// to that id.
#[test]
fn the_plan_names_what_the_run_carries() {
    for body in [
        r#""task":{"prop":"energy"},"method":{"method":"MP2","basis":"cc-pVDZ"}"#,
        r#""task":{"prop":"energy","target":"25 kcal/mol"},"method":{"method":"HF","basis":"STO-3G"}"#,
        r#""task":{"prop":"energy"},"method":{"method":"HF","basis":"6-31G","functional":"PBE"}"#,
    ] {
        let spec = spec(WATER, body);
        let plan = workflow::plan(&spec, 4 * GIB).expect("plan");
        let result = workflow::execute(&Ctx::new(), &spec).expect("execute");
        assert_eq!(plan.run_id, result.run.id, "{body}");
        assert_eq!(plan.plan.level, result.plan.level, "{body}");
        assert_eq!(plan.plan.rationale, result.plan.rationale, "{body}");
        assert_eq!(plan.plan.contract, result.plan.contract, "{body}");
        assert_eq!(plan.formula, result.formula, "{body}");
        assert_eq!(plan.spec.content_hash().expect("hash").short(), plan.run_id);
        assert!(plan.basis.functions > 0);
        assert!(plan.memory.fits && plan.memory.dense_fits, "{body}");
    }
}

/// The peak of a density-fitted Fock build over 180 basis functions and
/// `naux` auxiliary ones, written out: the fit's own (the triangular tensor,
/// two slabs of 2²⁰ integrals, the metric's four copies), or the tensor
/// beside the largest build scratch, 32 auxiliary functions per slab — the
/// exchange of a full-rank indefinite density (the half-transformed slab
/// twice, its terms, the unpacked slab, the running sum) or the general
/// exchange (the unpacked slab, its intermediate, its terms, the sum).
fn fitted_peak_180(naux: usize, tensor: u64) -> u64 {
    let (square, slab) = (180 * 180 * 8, 32 * 180 * 180 * 8);
    let fit = tensor + 2 * (1 << 20) * 8 + 4 * (naux * naux) as u64 * 8;
    assert_eq!(fit, qemicore::ints::df::fit_packed_peak_bytes(180, naux));
    fit.max(tensor + (4 * slab + square).max(3 * slab + square))
}

/// **The memory verdict is the budget's.** Naphthalene in cc-pVDZ has an
/// 8.4 GB four-index array the default ceiling refuses (`dense_fits`). A
/// Hartree-Fock single point on the dense build never holds it: the SCF keeps
/// the 8-fold packed array, 1.06 GB, and the plan prices that, so the job
/// fits. The fitted and direct builds fit too, and the plan says all of it
/// before anything is computed.
#[test]
fn the_memory_verdict_matches_the_ceiling() {
    // Past the default threshold the job resolves to a fit unless told
    // otherwise, so the dense case is asked for by name.
    let dense = workflow::plan(
        &spec(NAPHTHALENE, r#""task":{"prop":"energy"},"method":{"method":"RHF","basis":"cc-pVDZ"},"engine":{"fock":"dense"}"#),
        4 * GIB,
    )
    .expect("plan");
    assert_eq!(dense.basis.functions, 180);
    assert_eq!(dense.memory.fock, "dense");
    assert_eq!(dense.memory.dense_bytes, 180_u64.pow(4) * 8);
    assert!(dense.memory.fits && !dense.memory.dense_fits);
    let pairs = 180 * 181 / 2;
    assert!(dense.memory.required_bytes >= pairs * (pairs + 1) / 2 * 8);
    assert!(dense.memory.required_bytes < dense.memory.dense_bytes);
    assert!(dense.memory.fitted_bytes.is_none());

    let fitted = workflow::plan(
        &spec(NAPHTHALENE, r#""task":{"prop":"energy"},"method":{"method":"RHF","basis":"cc-pVDZ"},"engine":{"fock":"df"}"#),
        4 * GIB,
    )
    .expect("plan");
    assert_eq!(fitted.memory.fock, "df");
    let naux = fitted.basis.auxiliary_functions.expect("auxiliary count");
    // The tensor the SCF holds: the `μ ≥ ν` half of every auxiliary slab,
    // never the square one (`naux · 180² · 8` bytes, what the plan charged
    // while the driver held that).
    let square_bytes = naux as u64 * 180 * 180 * 8;
    assert_eq!(fitted.memory.fitted_bytes, Some(naux as u64 * pairs * 8));
    let fitted_peak = fitted_peak_180(naux, fitted.memory.fitted_bytes.unwrap());
    // Half the tensor, and less at the peak than the square tensor alone.
    assert!(fitted.memory.fitted_bytes.unwrap() * 2 < square_bytes + square_bytes / 100);
    assert!(fitted_peak < square_bytes * 3 / 4);
    assert!(fitted.memory.fits && !fitted.memory.dense_fits);
    let mol = qemicore::mol::io::xyz::parse(NAPHTHALENE, 0, 1).unwrap();
    let basis = qemicore::basis::BasisSet::build("cc-pVDZ", &mol).unwrap();
    // The population stage at its own peak. The overlap's integral workspace
    // funds the Lowdin contraction and is returned before the moments reserve
    // theirs, which then run beside the retained 180 x 180 overlap matrix
    // alone; the stage holds the larger of the two. The plan once added the
    // integral workspace to the larger scratch, as if it were held throughout.
    let contracted =
        qemicore::ints::MdEngine::core_one_electron_workspace_bytes(&Ctx::new(), &basis, 0)
            .unwrap()
            + qemicore_props::population::owned::workspace_bytes(
                qemicore_props::population::owned::Scheme::Lowdin,
                &basis,
                &mol,
            )
            .unwrap();
    let moments = 180 * 180 * 8
        + qemicore_props::native_moments::workspace_bytes(&Ctx::new(), &mol, &basis).unwrap();
    let population_bytes = contracted.max(moments) + 2 * (64 * 18 + 4096); // simultaneous old/new atomic output
    let symmetry_bytes = qemicore::mol::symmetry::electronic_workspace_bytes(mol.len()).unwrap();
    // The stability analysis a Hartree-Fock job runs unless told not to, as
    // the SCF driver admits it before its first class: the operator of a
    // class, eight 180 x 180 matrices, beside the 136 rotation vectors its
    // solve holds at a restart. Naphthalene has 34 doubly occupied orbitals
    // and so 34 x 146 rotations in every closed-shell class: 2,073,600 +
    // 5,400,832 = 7,474,432 bytes, which the plan once left out.
    let analysis_bytes = 8 * 180 * 180 * 8 + 136 * 34 * 146 * 8;
    assert_eq!(analysis_bytes, 7_474_432);
    assert_eq!(
        fitted.memory.required_bytes,
        fitted_peak + 16 * 180 * 180 * 8 + analysis_bytes + population_bytes + symmetry_bytes
    );

    let direct = workflow::plan(
        &spec(NAPHTHALENE, r#""task":{"prop":"energy"},"method":{"method":"RHF","basis":"cc-pVDZ"},"engine":{"fock":"direct"}"#),
        4 * GIB,
    )
    .expect("plan");
    assert_eq!(direct.memory.fock, "direct");
    assert_eq!(
        direct.memory.required_bytes,
        16 * 180 * 180 * 8 + analysis_bytes + population_bytes + symmetry_bytes
    );
    assert!(direct.memory.fits && !direct.memory.dense_fits);
    // With the analysis off the plan is what it was, and the request is
    // another one: the mode is hashed, the quote is not.
    let unanalysed = workflow::plan(
        &spec(NAPHTHALENE, r#""task":{"prop":"energy"},"method":{"method":"RHF","basis":"cc-pVDZ"},"engine":{"fock":"direct","stability":{"mode":"off"}}"#),
        4 * GIB,
    )
    .expect("plan");
    assert_eq!(
        direct.memory.required_bytes - unanalysed.memory.required_bytes,
        analysis_bytes
    );
    assert_ne!(unanalysed.run_id, direct.run_id);
    // The identity the direct request had before its plan carried the
    // analysis, recorded then.
    // Re-recorded 2026-11-01: 1f2b8a1 raised the stability solver's default `max_iterations` from
    // 40 to 60, and every canonical request carries it (even with the analysis off), so every
    // identity moved once.
    assert_eq!(direct.run_id, "3faec631");

    // A larger ceiling changes the verdict and nothing else about the plan.
    let roomy = workflow::plan(
        &spec(
            NAPHTHALENE,
            r#""task":{"prop":"energy"},"method":{"method":"RHF","basis":"cc-pVDZ"},"engine":{"fock":"dense"}"#,
        ),
        16 * GIB,
    )
    .expect("plan");
    assert!(roomy.memory.fits);
    assert_eq!(
        roomy.run_id, dense.run_id,
        "the ceiling is not part of the identity"
    );
    match roomy.cost {
        qemicore::common::schema::plan::CostEstimate::Predicted {
            seconds,
            confidence,
            ..
        } => {
            assert!(seconds > 0.0 && seconds.is_finite());
            assert_eq!(confidence, "heuristic");
        }
        qemicore::common::schema::plan::CostEstimate::NotYet { not_yet } => {
            panic!("a plan carries the cost model's prediction: {not_yet}")
        }
    }
}

/// **A plan's refusal is the run's refusal**: the same error for an unknown
/// setting, an unsupported flavour, and a basis that is not vendored.
#[test]
fn a_plan_refuses_what_the_run_would_refuse() {
    for (body, code) in [
        (
            r#""task":{"prop":"energy"},"method":{"method":"MP2","basis":"cc-pVDZ"},"engine":{"fock":"magic"}"#,
            "INVALID_INPUT",
        ),
        (
            // CCSD stood here until the closed-shell coupled-cluster energies
            // landed; full triples is the next method out.
            r#""task":{"prop":"energy"},"method":{"method":"CCSDT","basis":"STO-3G"}"#,
            "UNSUPPORTED",
        ),
        (
            r#""task":{"prop":"energy"},"method":{"method":"RHF","basis":"no-such-basis"}"#,
            "UNSUPPORTED",
        ),
    ] {
        let spec = spec(WATER, body);
        let planned = workflow::plan(&spec, 4 * GIB).expect_err("a refusal");
        assert_eq!(planned.code(), code, "{body}");
        let ran = workflow::execute(&Ctx::new(), &spec);
        let ran_code = match ran {
            Err(e) => e.code(),
            Ok(result) => result
                .error
                .as_ref()
                .map(QError::code)
                .expect("a failed result"),
        };
        assert_eq!(planned.code(), ran_code, "{body}: plan and run disagree");
    }
}

/// The CLI serves the library's plan, and refuses a missing request or an
/// unknown flag by field.
#[test]
fn the_cli_serves_the_plan() {
    let Some(bin) = binary() else { return };
    let dir = std::env::temp_dir().join(format!("qemicore-plan-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let request = dir.join("water.json");
    let json = format!(
        r#"{{"mol":{{"charge":0,"mult":1,"geom":{geom}}},"task":{{"prop":"energy","target":"25 kcal/mol"}},"method":{{"method":"HF","basis":"STO-3G"}}}}"#,
        geom = serde_json::to_string(WATER).expect("geometry"),
    );
    std::fs::write(&request, &json).expect("write request");

    let out = Command::new(&bin)
        .args(["plan", "--request"])
        .arg(&request)
        .args(["--memory-gib", "2"])
        .output()
        .expect("spawn");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed: workflow::PlanDocument =
        serde_json::from_slice(&out.stdout).expect("the output is a plan document");
    let library = workflow::plan(&JobSpec::from_json(&json).expect("spec"), 2 * GIB).expect("plan");
    assert_eq!(parsed, library);
    assert_eq!(parsed.memory.ceiling_bytes, 2 * GIB);

    for args in [
        vec!["plan"],
        vec!["plan", "--request", "nope.json", "--loud"],
    ] {
        let out = Command::new(&bin).args(&args).output().expect("spawn");
        assert!(!out.status.success(), "{args:?}");
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("argv"),
            "{args:?}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

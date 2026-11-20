//! The direct configuration solver through the job layer
//! (`method.multireference.ci_solver`).
//!
//! The solver is validated where it lives, against the dense one, in
//! `qemicore-corr` (`casci::direct`, `casscf_direct.rs`). What is held here
//! is the wiring: that the member reaches CASSCF, that a job naming
//! `"direct"` returns the dense job's energy, that the member is in the
//! identity only when it names a solver, and that a space above the dense
//! ceiling plans on the direct solver for CASSCF and is refused, by name,
//! for the methods that cannot use it. Every calculation run is at most
//! four electrons in four orbitals; the large space is planned, not run.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_corr::casci::{self, Sector, Solver};
use qemicore_corr::casscf;

/// Water at the geometry the multireference job tests use.
const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
const CAS44: &str = r#","task":{"active_space":{"electrons":4,"orbitals":4}}"#;
const BENZENE: &str = "C 0 1.397 0\nC 1.2098 0.6985 0\nC 1.2098 -0.6985 0\nC 0 -1.397 0\nC -1.2098 -0.6985 0\nC -1.2098 0.6985 0\nH 0 2.481 0\nH 2.1486 1.2405 0\nH 2.1486 -1.2405 0\nH 0 -2.481 0\nH -2.1486 -1.2405 0\nH -2.1486 1.2405 0";

fn job(geom: &str, method: &str, block: &str, task: &str) -> JobSpec {
    let extra = if block.is_empty() {
        String::new()
    } else {
        format!(r#","multireference":{{{block}}}"#)
    };
    let json = format!(
        r#"{{"mol":{{"geom":{geom}}},"method":{{"method":"{method}","basis":"STO-3G"{extra}}}{task}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

fn run(spec: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, spec).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    result
}

fn id(spec: &JobSpec) -> String {
    workflow::plan(spec, u64::MAX).expect("plan").run_id
}

fn canonical(spec: &JobSpec) -> serde_json::Value {
    let json = workflow::settings::canonical_spec(spec)
        .expect("canonical")
        .to_json()
        .expect("json");
    serde_json::from_str(&json).expect("json")
}

fn total(result: &CalcResult) -> f64 {
    result.energy.total
}

/// **The energy.** A CASSCF, a state-averaged CASSCF and a NEVPT2 job that
/// name the direct solver return the energies of the jobs that name none.
#[test]
fn a_job_on_the_direct_solver_returns_the_dense_jobs_energy() {
    for (method, block) in [("CASSCF", ""), ("CASSCF", r#""states":2"#), ("NEVPT2", "")] {
        let direct_block = if block.is_empty() {
            r#""ci_solver":"direct""#.to_owned()
        } else {
            format!(r#"{block},"ci_solver":"direct""#)
        };
        let started = std::time::Instant::now();
        let dense = run(&job(WATER, method, block, CAS44));
        let dense_seconds = started.elapsed().as_secs_f64();
        let started = std::time::Instant::now();
        let direct = run(&job(WATER, method, &direct_block, CAS44));
        let direct_seconds = started.elapsed().as_secs_f64();
        let gap = (total(&direct) - total(&dense)).abs();
        println!(
            "{method} {block}: dense {:.12} ({dense_seconds:.2} s), direct {:.12} \
             ({direct_seconds:.2} s), |difference| {gap:.2e}",
            total(&dense),
            total(&direct)
        );
        assert!(gap < 1e-9, "{method} {block}: {gap:e}");
        assert_ne!(direct.run.id, dense.run.id, "the solver named is in the id");
        let (a, b) = (
            direct.multireference.as_ref().expect("block"),
            dense.multireference.as_ref().expect("block"),
        );
        assert_eq!(a.space, b.space);
        let (a, b) = (
            a.casscf.as_ref().expect("casscf"),
            b.casscf.as_ref().expect("casscf"),
        );
        assert!((a.spin_squared - b.spin_squared).abs() < 1e-7);
        assert_eq!(a.states.len(), b.states.len());
        // The average is stationary in the orbitals; one state's energy is
        // not, so at the default tolerances the two routes' states agree
        // only as closely as their orbitals do.
        for (x, y) in a.states.iter().zip(&b.states) {
            let gap = (x.energy_total - y.energy_total).abs();
            println!("  state: |difference| {gap:.2e}");
            assert!(gap < 1e-6, "{gap:e}");
        }
        // The dense solver named is the default's bits.
        let dense_block = if block.is_empty() {
            r#""ci_solver":"dense""#.to_owned()
        } else {
            format!(r#"{block},"ci_solver":"dense""#)
        };
        let named = run(&job(WATER, method, &dense_block, CAS44));
        assert_eq!(total(&named).to_bits(), total(&dense).to_bits(), "{method}");
    }
}

/// **Factorised integrals.** The factorised CASSCF solves its active space
/// with the dense module's solver, so the member reaches it the same way: a
/// Cholesky job that names the direct solver returns the energy of the one
/// that names none, for one state and for an average.
#[test]
fn a_factorised_job_on_the_direct_solver_returns_the_dense_solvers_energy() {
    let factorised = |block: &str| {
        let json = format!(
            r#"{{"mol":{{"geom":{geom}}},"method":{{"method":"CASSCF","basis":"STO-3G","multireference":{{{block}}}}},"engine":{{"cholesky_threshold":1e-8}}{CAS44}}}"#,
            geom = serde_json::to_string(WATER).expect("geometry"),
        );
        JobSpec::from_json(&json).expect("job document")
    };
    for states in ["", r#""states":2,"#] {
        let dense = run(&factorised(&format!(r#"{states}"max_iterations":200"#)));
        let direct = run(&factorised(&format!(
            r#"{states}"max_iterations":200,"ci_solver":"direct""#
        )));
        let gap = (total(&direct) - total(&dense)).abs();
        println!(
            "factorised CASSCF {states}: dense {:.12}, direct {:.12}, |difference| {gap:.2e}",
            total(&dense),
            total(&direct)
        );
        assert!(gap < 1e-9, "{states}: {gap:e}");
        assert!(
            direct
                .multireference
                .as_ref()
                .expect("block")
                .factorization
                .is_some(),
            "the factorised route ran"
        );
    }
}

/// **The identity.** The member is written into the canonical document only
/// when it names a solver: a job that names none has the document and the id
/// it had before the member existed, and `"auto"` is that job.
#[test]
fn the_member_is_in_the_identity_only_when_it_names_a_solver() {
    for method in ["CASSCF", "NEVPT2", "CASPT2"] {
        let plain = job(WATER, method, "", CAS44);
        let document = canonical(&plain);
        assert!(
            document["method"]["multireference"]
                .get("ci_solver")
                .is_none(),
            "{method}: {document}"
        );
        let auto = job(WATER, method, r#""ci_solver":"Auto""#, CAS44);
        assert_eq!(id(&auto), id(&plain), "{method}");
        assert_eq!(canonical(&auto), document, "{method}");
        let mut seen = vec![id(&plain)];
        for name in ["dense", "direct"] {
            let named = job(
                WATER,
                method,
                &format!(r#""ci_solver":"{}""#, name.to_uppercase()),
                CAS44,
            );
            assert_eq!(
                canonical(&named)["method"]["multireference"]["ci_solver"],
                name
            );
            let another = id(&named);
            assert!(!seen.contains(&another), "{method} {name}");
            seen.push(another);
        }
    }
    // Refused by field: an unknown solver, and the member on a method that
    // does not read it.
    let unknown = job(WATER, "CASSCF", r#""ci_solver":"davidson""#, CAS44);
    let error = workflow::plan(&unknown, u64::MAX).expect_err("unknown solver");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(
        error
            .to_string()
            .contains("method.multireference.ci_solver"),
        "{error}"
    );
    let selected = job(WATER, "SCI", r#""ci_solver":"direct""#, "");
    let error = workflow::plan(&selected, u64::MAX).expect_err("not selected CI's");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("ci_solver"), "{error}");
}

/// **Above the dense ceiling.** Benzene's twelve-orbital space, 853776
/// determinants: a CASSCF plans on the direct solver, at the storage its
/// formula gives, and says so; the dense solver named and the perturbation
/// theories are refused before the SCF, each by name. Planned, not run.
#[test]
fn a_space_above_the_dense_ceiling_plans_on_the_direct_solver() {
    let twelve = r#","task":{"active_space":{"electrons":12,"orbitals":12}}"#;
    let six = r#","task":{"active_space":{"electrons":6,"orbitals":6}}"#;
    let wide = workflow::plan(&job(BENZENE, "CASSCF", "", twelve), u64::MAX).expect("direct");
    let small = workflow::plan(&job(BENZENE, "CASSCF", "", six), u64::MAX).expect("dense");
    match &wide.cost {
        CostEstimate::NotYet { not_yet } => {
            assert!(not_yet.contains("Davidson iteration"), "{not_yet}");
            assert!(not_yet.contains("D = 853776 determinants"), "{not_yet}");
            assert!(!not_yet.contains("densely"), "{not_yet}");
        }
        CostEstimate::Predicted { .. } => panic!("a multireference plan quoted a time"),
    }
    match &small.cost {
        CostEstimate::NotYet { not_yet } => {
            assert!(not_yet.contains("densely (D³)"), "{not_yet}");
        }
        CostEstimate::Predicted { .. } => panic!("a multireference plan quoted a time"),
    }
    // The two plans differ by the methods' own reservations, and the wide
    // one's is the direct solver's formula: ten vectors of the sector, not
    // its matrix.
    let sector = |n: usize| Sector { alpha: n, beta: n };
    let bytes = |core: usize, active: usize, n: usize| {
        casscf::workspace_bytes_with(36, 36, core, active, 0, sector(n), 1, Solver::Auto)
            .expect("bytes")
    };
    assert_eq!(
        wide.memory.required_bytes - small.memory.required_bytes,
        bytes(15, 12, 6) - bytes(18, 6, 3)
    );
    let solver = casci::direct::workspace_bytes(12, sector(6), 1).expect("bytes");
    assert_eq!(
        casci::sector_dimension(12, sector(6)).expect("dimension"),
        853_776
    );
    let vectors = 8 * 853_776 * (2 * casci::direct::SUBSPACE_PER_ROOT as u64 + 2);
    assert!(
        solver > vectors && solver < vectors + (16 << 20),
        "{solver}"
    );
    // A dense matrix of that sector would be 64·D² bytes: 46 TB.
    assert!(u128::from(solver) * 100_000 < 64 * 853_776_u128.pow(2));

    for (method, block, named) in [
        ("CASSCF", r#""ci_solver":"dense""#, "ci_solver = \"dense\""),
        ("NEVPT2", "", "explicit vectors"),
        ("CASPT2", "", "explicit vectors"),
        ("NEVPT2", r#""ci_solver":"direct""#, "explicit vectors"),
    ] {
        let spec = job(BENZENE, method, block, twelve);
        let error = workflow::plan(&spec, u64::MAX).expect_err("above the dense ceiling");
        assert_eq!(error.code(), "UNSUPPORTED", "{method}");
        let text = error.to_string();
        assert!(text.contains("853776 determinants"), "{text}");
        assert!(text.contains(method), "{text}");
        assert!(text.contains(named), "{text}");
        // The run gives the refusal the plan gave, before any integral.
        let started = std::time::Instant::now();
        let ran = workflow::execute(&Ctx::new(), &spec).expect("a failed result with its id");
        assert_eq!(ran.status, Status::Fail);
        assert_eq!(ran.error.as_ref().map(ToString::to_string), Some(text));
        assert!(started.elapsed().as_secs() < 60, "{:?}", started.elapsed());
    }
}

/// **The capabilities document** names the member, its values and the
/// direct solver's storage rule.
#[test]
fn the_capabilities_document_states_the_solver_choice() {
    let document = workflow::capabilities_document().expect("capabilities");
    let block = &document["multireference"]["controls"]["ci_solver"];
    assert_eq!(block["member"], "method.multireference.ci_solver");
    assert_eq!(
        block["values"],
        serde_json::json!(["auto", "dense", "direct"])
    );
    assert_eq!(block["default"], "auto");
    assert_eq!(
        block["direct_residual_tolerance"],
        casci::direct::RESIDUAL_TOLERANCE
    );
    let ceilings = &document["multireference"]["ceilings"];
    assert_eq!(ceilings["active_determinants"], casci::MAX_DETERMINANTS);
    assert_eq!(
        ceilings["active_determinants_direct"],
        casci::direct::MAX_DETERMINANTS
    );
}

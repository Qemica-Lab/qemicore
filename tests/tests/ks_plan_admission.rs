//! A Kohn-Sham single point prices its reference and admits its complete plan.
//!
//! The plan of a plain Kohn-Sham job once equalled the Hartree-Fock plan of the
//! same molecule: the basis-value table and the SCF quadrature's per-point
//! terms were charged by the run and priced by nothing. These tests hold the
//! plan to those two requests, on a grid large enough that the budget accounts
//! for both, and hold the planner, the direct executor and the cache path to
//! one ceiling for restricted and unrestricted references, a local, a
//! gradient-corrected and a hybrid functional, and stored, fitted and direct
//! integrals.
//!
//! The plan is an admission threshold above the run's need, and the second
//! test says by exactly how much, on an unpruned grid and on the default
//! pruned one. The planner counts the points the grid builder visits, which
//! the weight cutoff then thins, and it adds the table to the per-point terms
//! because the table is alive under them, where the budget charges the two
//! one at a time. Stored integrals are admission-checked when they are built
//! and not held in the budget either, so no test here can watch them beside
//! the reference: that the planner adds the two is asserted as algebra, on
//! hydrogen and on a water whose stored integrals are above the accounting
//! threshold. One test keeps a stored result reachable: the planned
//! bytes moved, the identity a result is stored under did not.
//!
//! A job that takes analytic gradients holds more than its reference: the
//! gradient samples the basis again with first derivatives, and with second
//! derivatives for a functional that reads the density gradient, beside the
//! table the reference retains. Those tables were once priced by nothing, and
//! a gradient under a ceiling equal to its plan was refused after its SCF.
//! The family tests hold each kind of job to what its executor holds, and the
//! water test, which pinned that refusal, now runs the gradient at its plan.
//! `ks_gradient_plan_admission.rs` carries the same through every reference,
//! functional and integral treatment.
use qemicore_basis::BasisSet;
use qemicore_common::{
    QError,
    ctx::{Ctx, MemoryBudget},
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_dft::{
    basis_eval,
    grid::{GridSettings, MolecularGrid},
    xc::{quadrature_workspace_bytes, scf_workspace_bytes},
};
use qemicore_ints::MdEngine;
use qemicore_workflow::store::{CacheKey, ResultStore, SqliteStore, execute_cached};
use serde_json::json;

const H2: &str = "H 0 0 0\nH 0.2 0.3 0.65";
/// Unpruned: every shell carries the full angular rule.
const GRID: &str = r#"{"radial":50,"angular_degree":23,"prune":false}"#;
/// Two atoms, fifty shells, and a degree-23 product rule of 12 x 24 directions.
const POINT_BOUND: usize = 2 * 50 * 12 * 24;
/// What the partition cutoff drops of them for this molecule, as measured.
const POINT_DROP: usize = 76;
/// The default grid, which prunes the angular rule near each nucleus and far
/// from it. Sixty full shells of 15 x 30 directions an atom would be 54,000
/// points; the builder visits the count below, and the planner counts the same.
const PRUNED: &str = r#"{"radial":60,"angular_degree":29,"prune":true}"#;
/// Hydrogen's sixty Mura-Knowles shells by pruning region, counted apart from
/// the grid code from the radii `-5 ln(1 - x^3)` at the Gauss-Legendre nodes
/// of (0, 1) and a pruning radius at its 1.5 Bohr floor: 27 below 0.375 Bohr
/// at degree 9 (5 x 10 directions), 4 below 0.75 Bohr and 13 beyond 6 Bohr at
/// degree 14 (8 x 15), and 16 between at the full degree 29 (15 x 30).
const PRUNED_BOUND: usize = 2 * (27 * 50 + (4 + 13) * 120 + 16 * 450);
const PRUNED_DROP: usize = 54;

const SPINS: [bool; 2] = [false, true];
/// A local functional, a gradient-corrected one and a hybrid of it.
const FUNCTIONALS: [(&str, bool); 3] = [("SVWN", false), ("PBE", true), ("PBE0", true)];
const FOCK: [&str; 3] = ["dense", "df", "direct"];

fn single_point(open: bool, functional: Option<&str>, fock: &str) -> JobSpec {
    single_point_on(GRID, open, functional, fock)
}

fn single_point_on(grid: &str, open: bool, functional: Option<&str>, fock: &str) -> JobSpec {
    let mut engine = json!({"fock":fock,"convergence":1e-11,"max_iterations":200,
        "stability":{"mode":"off"}});
    let mut method = json!({"method":if open {"UHF"} else {"RHF"},"basis":"6-31G"});
    if let Some(functional) = functional {
        engine["grid"] = serde_json::from_str(grid).unwrap();
        method["functional"] = json!(functional);
    }
    JobSpec::from_json(
        &json!({"mol":{"geom":H2,"charge":i32::from(open),"mult":if open {2} else {1}},
            "method":method,"task":{"prop":"energy"},"engine":engine})
        .to_string(),
    )
    .unwrap()
}

fn jobs() -> Vec<(String, bool, bool, &'static str, JobSpec)> {
    jobs_on(GRID)
}

fn jobs_on(grid: &str) -> Vec<(String, bool, bool, &'static str, JobSpec)> {
    let mut jobs = Vec::new();
    for open in SPINS {
        for (functional, gradients) in FUNCTIONALS {
            for fock in FOCK {
                jobs.push((
                    format!("{functional}/{fock}/open={open}"),
                    open,
                    gradients,
                    fock,
                    single_point_on(grid, open, Some(functional), fock),
                ));
            }
        }
    }
    jobs
}

fn molecule(open: bool) -> qemicore_mol::Molecule {
    qemicore_mol::io::parse(
        H2,
        qemicore_mol::io::Format::Xyz,
        i32::from(open),
        if open { 2 } else { 1 },
    )
    .unwrap()
}

fn grid() -> GridSettings {
    grid_of(GRID, POINT_BOUND)
}

/// The settings a request for `grid` resolves to, whose own point bound for
/// two atoms is `bound`.
fn grid_of(grid: &str, bound: usize) -> GridSettings {
    let spec = single_point_on(grid, false, Some("PBE"), "dense");
    let settings = qemicore_workflow::settings::resolve(&spec)
        .unwrap()
        .grid
        .unwrap();
    assert_eq!(settings.pruned_points(&molecule(false)).unwrap(), bound);
    assert_eq!(settings.pruned_points(&molecule(true)).unwrap(), bound);
    assert_eq!(settings.max_points(2).unwrap() == bound, !settings.prune);
    settings
}

/// The table the sampler returns: a value per function and point, and three
/// gradient components more when the functional reads the density gradient.
fn table(functions: usize, points: usize, gradients: bool) -> u64 {
    (points * functions * if gradients { 32 } else { 8 }) as u64
}

/// Scratch of one 256-point task of the second-derivative sampler, for a
/// basis whose largest shell is an s shell and for one that reaches p: 16
/// bytes a squared Cartesian component, 128 a component, and 2,048 + 256
/// fixed, with one and with three components.
const S_TASK: u64 = 16 + 128 + 2_048 + 256;
const P_TASK: u64 = 16 * 9 + 128 * 3 + 2_048 + 256;

/// What a Kohn-Sham reference holds on `points` points: the sampler's own
/// peak, or the table with one quadrature's per-point terms beside it.
fn reference(basis: &BasisSet, points: usize, gradients: bool) -> u64 {
    basis_eval::workspace_bytes(&Ctx::new(), basis, points, gradients)
        .unwrap()
        .max(
            table(basis.n_functions(), points, gradients)
                + quadrature_workspace_bytes(points).unwrap(),
        )
}

/// The run's largest stage, and the request a ceiling one byte short of it
/// refuses: `(need, last)`.
///
/// Since the blocked quadrature (P5) the reference reserves only its block
/// scratch (`xc::scf_workspace_bytes`), once per evaluation. After the SCF
/// the population analysis holds its output (64 bytes an atom and 4,096),
/// then the overlap rebuild's one-electron workspace, and inside both the
/// Mulliken and then the Löwdin populations' storage, each returned before
/// the next. Whichever stage is larger is the need. A single reservation is
/// refused for its whole size; the population stage is refused at its last
/// and largest scheme, with everything before it still held.
fn largest_stage(
    basis: &BasisSet,
    mol: &qemicore_mol::Molecule,
    open: bool,
    gradients: bool,
) -> (u64, u64) {
    use qemicore_props::population::owned::{Scheme, workspace_bytes};
    let xc = scf_workspace_bytes(basis, open, gradients).unwrap();
    let output = 64 * mol.len() as u64 + 4_096;
    let overlap = MdEngine::core_one_electron_workspace_bytes(&Ctx::new(), basis, 0).unwrap();
    let scheme = workspace_bytes(Scheme::Lowdin, basis, mol)
        .unwrap()
        .max(workspace_bytes(Scheme::Mulliken, basis, mol).unwrap());
    let population = output + overlap + scheme;
    if xc >= population {
        (xc, xc)
    } else {
        (population, scheme)
    }
}

/// What the gradient asks the budget for, once: the derivative tables of a
/// wave of blocks, 256 points a block and sixty-four blocks at most. A block's
/// table carries first derivatives (32 bytes a function and point), and its
/// sampler's scratch is the peak for a functional of the density alone. One
/// that reads the density gradient then samples second derivatives (48)
/// beside it, one 256-point task of `task` bytes of scratch and 4,096 fixed.
fn wave(basis: &BasisSet, points: usize, gradients: bool, task: u64) -> u64 {
    let functions = basis.n_functions();
    let block = points.min(256);
    let live = points.div_ceil(256).min(64) as u64;
    live * if gradients {
        table(functions, block, true) + (48 * functions * block) as u64 + task + 4_096
    } else {
        basis_eval::workspace_bytes(&Ctx::new(), basis, block, true).unwrap()
    }
}

/// What one geometry of a job with an analytic gradient is planned at,
/// written out from the grid's dimensions: the reference while its SCF runs,
/// or the gradient's wave of block tables beside the table the reference
/// retains (8 bytes a function and point, or 32 with density gradients),
/// whichever is larger. Until 2026-12-01 the gradient's tables covered the
/// whole grid and were always the larger.
fn geometry(basis: &BasisSet, points: usize, gradients: bool, task: u64) -> u64 {
    let retained = table(basis.n_functions(), points, gradients);
    reference(basis, points, gradients).max(retained + wave(basis, points, gradients, task))
}

fn planned(spec: &JobSpec) -> u64 {
    qemicore_workflow::plan(spec, u64::MAX)
        .unwrap()
        .memory
        .required_bytes
}

fn refusal(result: &CalcResult) -> (u64, u64) {
    assert_eq!(result.status, Status::Fail);
    match result.error.as_ref().unwrap() {
        QError::MemoryExceeded {
            requested_bytes,
            available_bytes,
        } => (*requested_bytes, *available_bytes),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_kohn_sham_single_point_admits_its_complete_plan() {
    for (name, _, _, _, spec) in jobs() {
        let plan = qemicore_workflow::plan(&spec, u64::MAX).unwrap();
        let bytes = plan.memory.required_bytes;
        assert!(
            !qemicore_workflow::plan(&spec, bytes - 1)
                .unwrap()
                .memory
                .fits,
            "{name}"
        );
        assert!(
            qemicore_workflow::plan(&spec, bytes).unwrap().memory.fits,
            "{name}"
        );

        // The planned total is enough for everything the run reserves.
        let exact = Ctx::new().with_memory_limit(bytes);
        let result = qemicore_workflow::execute(&exact, &spec).unwrap();
        assert_ne!(result.status, Status::Fail, "{name}: {:?}", result.error);
        assert_eq!(result.run.id, plan.run_id, "{name}");
        assert!(result.diag.converged, "{name}");
        assert!(result.props.is_some(), "{name}");
        assert_eq!(exact.memory().used(), 0, "{name}");

        // One byte under it, the direct run refuses before any numerical work,
        // with the identity the plan promised.
        let short = Ctx::new().with_memory_limit(bytes - 1);
        let refused = qemicore_workflow::execute(&short, &spec).unwrap();
        assert_eq!(refusal(&refused), (bytes, bytes - 1), "{name}");
        assert_eq!(refused.run.id, plan.run_id, "{name}");
        assert!(refused.props.is_none(), "{name}");
        assert_eq!(short.memory().used(), 0, "{name}");

        // The cache path refuses at the same ceiling and admits at the same one.
        let mut store = SqliteStore::in_memory().unwrap();
        match execute_cached(&short, &spec, Some(&mut store)) {
            Err(QError::MemoryExceeded {
                requested_bytes,
                available_bytes,
            }) => assert_eq!((requested_bytes, available_bytes), (bytes, bytes - 1)),
            other => panic!("{name}: {other:?}"),
        }
        let first = execute_cached(&exact, &spec, Some(&mut store)).unwrap();
        assert_ne!(first.status, Status::Fail, "{name}: {:?}", first.error);
        assert!(!first.run.cached, "{name}");
        let hit = execute_cached(&exact, &spec, Some(&mut store)).unwrap();
        assert!(hit.run.cached, "{name}");
        assert_eq!(hit.energy, result.energy, "{name}");
        assert_eq!(exact.memory().used(), 0, "{name}");
    }
}

#[test]
fn the_plan_is_the_hartree_fock_plan_and_the_reference_and_exceeds_the_need_by_a_known_amount() {
    assert_eq!(PRUNED_BOUND, 21_180);
    for (grid, bound, drop) in [
        (GRID, POINT_BOUND, POINT_DROP),
        (PRUNED, PRUNED_BOUND, PRUNED_DROP),
    ] {
        let settings = grid_of(grid, bound);
        for (name, open, gradients, fock, spec) in jobs_on(grid) {
            let pruned = settings.prune;
            let name = format!("{name}/pruned={pruned}");
            exceeds_the_need_by_a_known_amount(
                &name,
                settings,
                (bound, drop),
                open,
                gradients,
                fock,
                &spec,
            );
        }
    }
}

/// One job on one grid: the plan is the Hartree-Fock plan and the reference
/// quote on the planner's point bound, and the run's own largest request, on
/// the grid it builds, is all a ceiling equal to the plan has to leave free.
fn exceeds_the_need_by_a_known_amount(
    name: &str,
    settings: GridSettings,
    (bound, drop): (usize, usize),
    open: bool,
    gradients: bool,
    fock: &str,
    spec: &JobSpec,
) {
    let mol = molecule(open);
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    let functions = basis.n_functions();
    assert_eq!(functions, 4, "{name}");

    // What the planner adds for the reference of a single point: one
    // evaluation's block scratch on the unrestricted route, whatever the
    // grid. Until 2026-12-03 it was the reference quote of the other
    // families — the sampler's peak, or a table of basis values with one
    // quadrature's per-point terms — which a single point never built.
    let reference = scf_workspace_bytes(&basis, true, gradients).unwrap();
    let table_quote = basis_eval::workspace_bytes(&Ctx::new(), &basis, bound, gradients)
        .unwrap()
        .max(table(functions, bound, gradients) + quadrature_workspace_bytes(bound).unwrap());
    assert!(reference < table_quote, "{name}");
    let bytes = planned(spec);
    assert_eq!(
        bytes,
        planned(&single_point(open, None, fock)) + reference,
        "{name}"
    );

    let points = MolecularGrid::build(&Ctx::new(), &mol, settings)
        .unwrap()
        .len();
    // The planner's count exceeds the grid by the points the partition cutoff
    // drops and by nothing else, pruned or not: 28,724 of 28,800 are built
    // unpruned and 21,126 of 21,180 on the default grid.
    assert_eq!(bound - points, drop, "{name}");
    // What the run asks of the budget at once: its largest stage, which on
    // two hydrogen atoms is the population analysis for every functional.
    let (need, last) = largest_stage(&basis, &mol, open, gradients);

    // Under a ceiling equal to the plan, a caller holding everything but
    // that need leaves the run exactly enough.
    let ctx = Ctx::new().with_memory_limit(bytes);
    ctx.memory().reserve(bytes - need).unwrap();
    let result = qemicore_workflow::execute(&ctx, spec).unwrap();
    assert_ne!(result.status, Status::Fail, "{name}: {:?}", result.error);
    assert_eq!(ctx.memory().used(), bytes - need, "{name}");
    // One byte more, and the stage refuses its own request: the entry
    // admission compares the plan with the ceiling, not with what is left.
    ctx.memory().reserve(1).unwrap();
    let refused = qemicore_workflow::execute(&ctx, spec).unwrap();
    assert_eq!(refusal(&refused), (last, last - 1), "{name}");
    assert!(refused.props.is_none(), "{name}");
    assert_eq!(ctx.memory().used(), bytes - need + 1, "{name}");
    ctx.memory().release(bytes - need + 1);
}

#[test]
fn every_plain_kohn_sham_family_prices_what_its_executor_holds() {
    // A single point holds its quadrature's block scratch. A finite-field
    // polarizability or hyperpolarizability is priced at one reference at
    // each field, table included, as it was. A job that takes
    // analytic gradients holds, at each geometry it visits, the reference and
    // then the gradient's wave of block tables beside the retained table. An
    // optimization and a saddle search visit their geometries before the
    // reported single point exists; a gradient, finite-difference
    // frequencies, a reaction path and a band come after it, while its table
    // is still alive, so that table is added to theirs.
    let settings = grid();
    assert_eq!(settings.max_points(2).unwrap(), POINT_BOUND);
    for open in SPINS {
        let basis = BasisSet::build("6-31G", &molecule(open)).unwrap();
        for (functional, gradients) in FUNCTIONALS {
            let reference = reference(&basis, POINT_BOUND, gradients);
            let visited = geometry(&basis, POINT_BOUND, gradients, S_TASK);
            // Four functions on 113 blocks, of which 64 are in flight. Under
            // a local functional the reference is the peak: one quadrature's
            // terms (88 bytes a point) outweigh the wave. Under a
            // gradient-corrected one the wave's second derivatives tip it.
            assert_eq!(visited > reference, gradients, "{functional}/open={open}");
            assert!(visited >= reference, "{functional}/open={open}");
            let retained = table(basis.n_functions(), POINT_BOUND, gradients);
            // A single point converges its field and builds no table: one
            // evaluation's block scratch.
            let scf = scf_workspace_bytes(&basis, true, gradients).unwrap();
            for (prop, expected) in [
                ("energy", scf),
                ("polarizability", reference),
                ("hyperpolarizability", reference),
                ("optimize", visited),
                ("saddle", visited),
                ("gradient", retained + visited),
                ("frequencies", retained + visited),
                ("irc", retained + visited),
                ("neb", retained + visited),
            ] {
                let name = format!("{functional}/{prop}/open={open}");
                let mut ks = single_point(open, Some(functional), "direct");
                let mut hf = single_point(open, None, "direct");
                for spec in [&mut ks, &mut hf] {
                    spec.task.prop = prop.into();
                    if prop == "neb" {
                        let mut product = spec.mol.clone();
                        product.geom = "H 0 0 0\nH 0.2 0.3 0.75".into();
                        spec.product = Some(product);
                    }
                }
                assert_eq!(planned(&ks), planned(&hf) + expected, "{name}");

                // A finite-difference derivative builds no derivative table,
                // and its quote is the reference alone, as it was. Each
                // displaced reference there is also built beside the reported
                // single point's table, which that quote does not add: a
                // limit this pins and does not claim away.
                if matches!(
                    prop,
                    "optimize" | "saddle" | "gradient" | "frequencies" | "irc" | "neb"
                ) {
                    for spec in [&mut ks, &mut hf] {
                        spec.task.step = Some(0.005);
                    }
                    assert_eq!(planned(&ks), planned(&hf) + reference, "{name}/step");
                }
            }
        }
    }
}

/// An optimization in internal coordinates, of the same molecule on the same
/// grid.
fn internal(open: bool, functional: Option<&str>) -> JobSpec {
    let mut spec = single_point(open, functional, "direct");
    spec.task.prop = "optimize".into();
    spec.engine.opt =
        serde_json::from_value(json!({"coordinates":"internal","bonds":[[1,2]]})).unwrap();
    spec
}

#[test]
fn an_internal_coordinate_optimization_prices_its_kohn_sham_table_once() {
    // That optimizer's allowance already holds a Kohn-Sham table: on the
    // unpruned bound of 28,800 points, 8 bytes a function and point (32 with
    // density gradients) and 224 a point, with 32 a^2 + 256 a + 65,536 for a
    // atoms, rounded up to a whole mebibyte. For four functions and two atoms:
    //   28,800 x (4 x 8 + 224)  + 128 + 512 + 65,536 =  7,438,976 ->  8 MiB,
    //   28,800 x (4 x 32 + 224) + 128 + 512 + 65,536 = 10,203,776 -> 10 MiB.
    // The reference quote of the other families was once added on top of it,
    // a second table for the one the run holds. What a geometry's analytic
    // gradient holds is the larger of the two and not their sum. Since the
    // gradient takes its derivative tables a wave of 64 blocks at a time,
    // both functionals stay under the allowance: a gradient-corrected one
    // holds the retained table and the wave,
    //   28,800 x 4 x 32 + 64 x (256 x 4 x (32 + 48) + 2,448 + 4,096) = 9,348,096,
    // where three whole-grid tables were 13,183,120 and the plan carried
    // those instead.
    for open in SPINS {
        let basis = BasisSet::build("6-31G", &molecule(open)).unwrap();
        for (functional, gradients) in FUNCTIONALS {
            let name = format!("{functional}/open={open}");
            let allowance: u64 = if gradients { 10 << 20 } else { 8 << 20 };
            let visited = geometry(&basis, POINT_BOUND, gradients, S_TASK);
            assert!(visited <= allowance, "{name}");
            if gradients {
                assert_eq!(visited, 9_348_096, "{name}");
            }
            let ks = planned(&internal(open, Some(functional)));
            let hf = planned(&internal(open, None));
            assert_eq!(ks - hf, allowance.max(visited), "{name}");

            // The allowance is no smaller than what the reference holds,
            // which is why that is not added again; the Cartesian twin, with
            // no such allowance, adds exactly what a geometry holds.
            assert!(
                reference(&basis, POINT_BOUND, gradients) <= allowance,
                "{name}"
            );
            let mut cartesian = vec![internal(open, Some(functional)), internal(open, None)];
            for spec in &mut cartesian {
                spec.engine.opt = None;
            }
            assert_eq!(
                planned(&cartesian[0]) - planned(&cartesian[1]),
                visited,
                "{name}"
            );
        }
    }
}

/// Frequencies of the same molecule on the same grid, with a response stage:
/// analytic infrared intensities, or Raman activities from displaced
/// analytic polarizabilities.
fn frequencies(open: bool, functional: &str, fock: &str, response: &serde_json::Value) -> JobSpec {
    let mut spec = single_point(open, Some(functional), fock);
    spec.task.prop = "frequencies".into();
    let mut engine = serde_json::to_value(&spec.engine).unwrap();
    for (key, value) in response.as_object().unwrap() {
        engine[key] = value.clone();
    }
    spec.engine = serde_json::from_value(engine).unwrap();
    spec
}

#[test]
fn a_frequency_job_with_a_response_stage_carries_its_displaced_gradients() {
    // Both families take their Hessian by differencing analytic gradients,
    // each on a displaced reference of its own, beside a response quote that
    // was written for the response alone. The twin of each job that states a
    // gradient step differences energies instead, builds no derivative table,
    // and keeps the quote the family had.
    for open in SPINS {
        let basis = BasisSet::build("6-31G", &molecule(open)).unwrap();
        for (functional, gradients) in [("SVWN", false), ("PBE", true)] {
            let name = format!("{functional}/open={open}");
            let visited = geometry(&basis, POINT_BOUND, gradients, S_TASK);

            // Analytic infrared intensities. The displaced geometry is added
            // whole: a sum where a maximum over the job's stages would be
            // tighter, because the response quote does not say which of its
            // parts are alive while the Hessian is taken. This job admits its
            // plan at entry, so the sum is also its smallest ceiling.
            let analytic = frequencies(
                open,
                functional,
                "dense",
                &json!({"ir_response":"analytic"}),
            );
            let mut stepped = analytic.clone();
            stepped.task.step = Some(0.005);
            assert_eq!(planned(&analytic) - planned(&stepped), visited, "{name}");

            // Displaced Raman. The Hessian is finished before the first
            // displaced response starts, so a displaced gradient takes the
            // place of that response's own tables, reference and solve, and
            // adds only what it holds beyond them: here, nothing.
            let raman = frequencies(open, functional, "direct", &json!({"raman_step":0.01}));
            let mut stepped = raman.clone();
            stepped.task.step = Some(0.005);
            assert_eq!(planned(&raman), planned(&stepped), "{name}");
        }
    }
}

const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
/// Unpruned again: three atoms, 30 shells, a degree-17 rule of 9 x 18. Small
/// enough that the local functional's table (8 bytes a function a point)
/// stays under the stored integrals: 35 shells did only while the grid
/// dropped each nucleus's innermost points by their product weight.
const WATER_GRID: &str = r#"{"radial":30,"angular_degree":17,"prune":false}"#;
const WATER_BOUND: usize = 3 * 30 * 9 * 18;

fn water(open: bool, functional: Option<&str>) -> JobSpec {
    let mut engine = json!({"fock":"dense","convergence":1e-9,"max_iterations":200,
        "stability":{"mode":"off"}});
    let mut method = json!({"method":if open {"UHF"} else {"RHF"},"basis":"6-31G**"});
    if let Some(functional) = functional {
        engine["grid"] = serde_json::from_str(WATER_GRID).unwrap();
        method["functional"] = json!(functional);
    }
    JobSpec::from_json(
        &json!({"mol":{"geom":WATER,"charge":i32::from(open),"mult":if open {2} else {1}},
            "method":method,"task":{"prop":"energy"},"engine":engine})
        .to_string(),
    )
    .unwrap()
}

fn outcome(result: qemicore_common::Result<CalcResult>) -> &'static str {
    match result {
        Ok(result) => result.error.as_ref().map_or("OK", QError::code),
        Err(error) => error.code(),
    }
}

#[test]
fn a_larger_basis_adds_the_reference_to_the_hartree_fock_plan() {
    // Twenty-five functions have a 3,125,000-byte four-index array, which the
    // plan reports as `dense_bytes`. The SCF holds it packed (423,800 bytes),
    // which the plan prices instead, as it does on hydrogen; the planner adds
    // the reference to that Hartree-Fock plan.
    for open in SPINS {
        for (functional, gradients) in [("SVWN", false), ("PBE", true)] {
            let name = format!("{functional}/open={open}");
            let spec = water(open, Some(functional));
            let mol = qemicore_mol::io::parse(
                WATER,
                qemicore_mol::io::Format::Xyz,
                i32::from(open),
                if open { 2 } else { 1 },
            )
            .unwrap();
            let basis = BasisSet::build("6-31G**", &mol).unwrap();
            let functions = basis.n_functions();
            assert_eq!(functions, 25, "{name}");
            let integrals = 8 * (functions as u64).pow(4);
            assert!(integrals >= MemoryBudget::THRESHOLD, "{name}");
            let plan = qemicore_workflow::plan(&spec, u64::MAX).unwrap();
            assert_eq!(plan.memory.dense_bytes, integrals, "{name}");
            let bytes = plan.memory.required_bytes;

            let settings = qemicore_workflow::settings::resolve(&spec)
                .unwrap()
                .grid
                .unwrap();
            assert_eq!(settings.pruned_points(&mol).unwrap(), WATER_BOUND, "{name}");
            let reference = scf_workspace_bytes(&basis, true, gradients).unwrap();
            assert_eq!(bytes, planned(&water(open, None)) + reference, "{name}");

            // It runs at the plan and refuses at entry one byte under it.
            let exact = Ctx::new().with_memory_limit(bytes);
            let result = qemicore_workflow::execute(&exact, &spec).unwrap();
            assert_ne!(result.status, Status::Fail, "{name}: {:?}", result.error);
            assert!(result.diag.converged, "{name}");
            assert_eq!(exact.memory().used(), 0, "{name}");
            let short = Ctx::new().with_memory_limit(bytes - 1);
            let refused = qemicore_workflow::execute(&short, &spec).unwrap();
            assert_eq!(refusal(&refused), (bytes, bytes - 1), "{name}");

            // The run's largest stage: the population analysis under the
            // local functional, and the gradient-corrected quadrature's block
            // scratch, which is larger on this basis.
            let (need, last) = largest_stage(&basis, &mol, open, gradients);
            assert_eq!(need == last, gradients, "{name}");
            let ctx = Ctx::new().with_memory_limit(bytes);
            ctx.memory().reserve(bytes - need).unwrap();
            let result = qemicore_workflow::execute(&ctx, &spec).unwrap();
            assert_ne!(result.status, Status::Fail, "{name}: {:?}", result.error);
            ctx.memory().reserve(1).unwrap();
            let refused = qemicore_workflow::execute(&ctx, &spec).unwrap();
            assert_eq!(refusal(&refused), (last, last - 1), "{name}");
            ctx.memory().release(bytes - need + 1);
        }
    }
}

#[test]
fn a_typed_refusal_is_not_replaced_by_the_entry_admission() {
    // The entry admission plans the request first. A request the planner
    // refuses is refused with the planner's own error, which is the one the
    // run gives a Hartree-Fock twin that is never planned at entry, and a
    // ceiling far below any plan does not turn either into a memory refusal.
    let broken: [(&str, fn(&mut JobSpec)); 4] = [
        ("basis", |spec| spec.method.basis = "no-such-basis".into()),
        ("solvent", |spec| spec.method.solvent = "water".into()),
        ("multiplicity", |spec| spec.mol.mult = 2),
        ("method", |spec| spec.method.method = "CCSD".into()),
    ];
    for (name, damage) in broken {
        let mut kohn_sham = single_point(false, Some("PBE"), "direct");
        let mut hartree_fock = single_point(false, None, "direct");
        damage(&mut kohn_sham);
        damage(&mut hartree_fock);
        let expected = outcome(qemicore_workflow::execute(&Ctx::new(), &hartree_fock));
        assert!(
            !matches!(expected, "OK" | "MEM_EXCEEDED"),
            "{name}: {expected}"
        );
        for ceiling in [u64::MAX, 1] {
            let ctx = Ctx::new().with_memory_limit(ceiling);
            assert_eq!(
                outcome(qemicore_workflow::execute(&ctx, &hartree_fock)),
                expected,
                "{name}/{ceiling}"
            );
            assert_eq!(
                outcome(qemicore_workflow::execute(&ctx, &kohn_sham)),
                expected,
                "{name}/{ceiling}"
            );
            assert_eq!(ctx.memory().used(), 0, "{name}/{ceiling}");
        }
    }
    // An unknown functional has no Hartree-Fock twin; it is refused as itself
    // under either ceiling, and a valid request under the short one is the
    // memory refusal the first test pins.
    let mut unknown = single_point(false, Some("PBE"), "direct");
    unknown.method.functional = "no-such-functional".into();
    let expected = outcome(qemicore_workflow::execute(&Ctx::new(), &unknown));
    assert!(!matches!(expected, "OK" | "MEM_EXCEEDED"), "{expected}");
    let short = Ctx::new().with_memory_limit(1);
    assert_eq!(
        outcome(qemicore_workflow::execute(&short, &unknown)),
        expected
    );
    let valid = single_point(false, Some("PBE"), "direct");
    assert_eq!(
        outcome(qemicore_workflow::execute(&short, &valid)),
        "MEM_EXCEEDED"
    );
}

#[test]
fn a_gradient_runs_at_a_plan_that_prices_its_derivative_tables() {
    // This test once pinned a refusal. The gradient of the
    // exchange-correlation energy samples the basis again with its first
    // derivatives, 32 bytes a function and point, and for a
    // gradient-corrected functional with its second derivatives too, 48. Each
    // table is checked against the budget when it is built, and neither was
    // in the plan, which priced the reference alone: 7,353,712 bytes for
    // water in 6-31G on the default grid under SVWN and 17,265,952 under PBE,
    // against tables of 12.8 and 19.2 million. A gradient under a ceiling
    // equal to its plan was refused at that request, after an SCF the same
    // ceiling admitted. The plan now carries what the gradient holds, and a
    // ceiling the cache path admits is one the run completes under. Since
    // 2026-12-01 the gradient takes those tables a wave of 64 blocks of 256
    // points at a time and asks the budget for the wave once, so the largest
    // request is the wave and no longer a table over the grid.
    let mol = qemicore_mol::io::parse(WATER, qemicore_mol::io::Format::Xyz, 0, 1).unwrap();
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    let functions = basis.n_functions();
    assert_eq!(functions, 13);
    let settings = GridSettings::default();
    let bound = settings.pruned_points(&mol).unwrap();
    assert_eq!(bound, 3 * PRUNED_BOUND / 2);
    let points = MolecularGrid::build(&Ctx::new(), &mol, settings)
        .unwrap()
        .len();
    // The last column is the identity each request had under that plan.
    for (functional, gradients, replaced, id) in [
        // Re-recorded 2026-11-01: 1f2b8a1 raised the stability solver's default `max_iterations`
        // from 40 to 60, and every canonical request carries it (even with the analysis off), so
        // every identity moved once.
        ("SVWN", false, 7_353_712_u64, "14365414"),
        ("PBE", true, 17_265_952, "ec064a83"),
    ] {
        let job = |functional: Option<&str>, prop: &str| {
            let mut method = json!({"method":"RHF","basis":"6-31G"});
            if let Some(functional) = functional {
                method["functional"] = json!(functional);
            }
            JobSpec::from_json(
                &json!({"mol":{"geom":WATER},"method":method,"task":{"prop":prop},
                    "engine":{"fock":"direct","stability":{"mode":"off"}}})
                .to_string(),
            )
            .unwrap()
        };
        let spec = job(Some(functional), "gradient");
        let plan = qemicore_workflow::plan(&spec, u64::MAX).unwrap();
        let bytes = plan.memory.required_bytes;
        // The planned bytes moved; the identity is the canonical request's
        // hash, in which no planned figure takes part.
        assert_eq!(plan.run_id, id, "{functional}");
        let hartree_fock = planned(&job(None, "gradient"));
        // The quote this replaced, as recorded: the reference alone, which
        // was a single point's too until 2026-12-03. A single point is
        // planned at its quadrature's block scratch now, under it.
        assert_eq!(
            hartree_fock + reference(&basis, bound, gradients),
            replaced,
            "{functional}"
        );
        assert_eq!(
            planned(&job(Some(functional), "energy")),
            planned(&job(None, "energy")) + scf_workspace_bytes(&basis, true, gradients).unwrap(),
            "{functional}"
        );
        assert!(
            planned(&job(Some(functional), "energy")) < replaced,
            "{functional}"
        );
        // What it is now: the reported single point's table, and beside it
        // what the differentiated geometry holds.
        assert_eq!(
            bytes,
            hartree_fock
                + table(functions, bound, gradients)
                + geometry(&basis, bound, gradients, P_TASK),
            "{functional}"
        );

        // The run's largest request is the gradient's wave, the same on the
        // grid it builds and on the planner's point count (both have more
        // than a wave of blocks), and under the plan.
        let tables = wave(&basis, points, gradients, P_TASK);
        assert_eq!(
            tables,
            wave(&basis, bound, gradients, P_TASK),
            "{functional}"
        );
        assert!(replaced < bytes && tables < bytes, "{functional}");

        // The cache path admits no ceiling under the plan, the old plan and
        // the wave among them, and completes at the plan.
        let mut store = SqliteStore::in_memory().unwrap();
        for ceiling in [replaced, tables, bytes - 1] {
            let short = Ctx::new().with_memory_limit(ceiling);
            match execute_cached(&short, &spec, Some(&mut store)) {
                Err(QError::MemoryExceeded {
                    requested_bytes,
                    available_bytes,
                }) => assert_eq!((requested_bytes, available_bytes), (bytes, ceiling)),
                other => panic!("{functional}/{ceiling}: {other:?}"),
            }
            assert_eq!(short.memory().used(), 0, "{functional}");
        }
        let exact = Ctx::new().with_memory_limit(bytes);
        let first = execute_cached(&exact, &spec, Some(&mut store)).unwrap();
        assert_ne!(
            first.status,
            Status::Fail,
            "{functional}: {:?}",
            first.error
        );
        assert!(!first.run.cached, "{functional}");
        assert_eq!(first.run.id, plan.run_id, "{functional}");
        assert_eq!(first.gradient.as_ref().unwrap().method, "analytic");
        assert_eq!(exact.memory().used(), 0, "{functional}");

        // The plan is a threshold above the need and not the need itself: a
        // direct run plans nothing at entry, and its largest request is that
        // wave, made while the single point's atomic populations stay
        // charged to the result being assembled (64 bytes an atom and 4,096).
        // Under a ceiling equal to the plan, a caller holding everything but
        // the two leaves the run exactly enough.
        let need = tables + (64 * mol.len() + 4_096) as u64;
        let ctx = Ctx::new().with_memory_limit(bytes);
        ctx.memory().reserve(bytes - need).unwrap();
        let held = qemicore_workflow::execute(&ctx, &spec).unwrap();
        assert_ne!(held.status, Status::Fail, "{functional}: {:?}", held.error);
        assert_eq!(held.gradient, first.gradient, "{functional}");
        assert_eq!(ctx.memory().used(), bytes - need, "{functional}");
        // One byte more, and the gradient refuses that wave by name.
        ctx.memory().reserve(1).unwrap();
        let refused = qemicore_workflow::execute(&ctx, &spec).unwrap();
        assert_eq!(refusal(&refused), (tables, tables - 1), "{functional}");
        assert!(refused.gradient.is_none(), "{functional}");
        assert_eq!(ctx.memory().used(), bytes - need + 1, "{functional}");
        ctx.memory().release(bytes - need + 1);
    }
}

/// Two jobs as an earlier build knew them: the identity each ran under, what
/// the previous quotes planned for it, and the ceiling its caller had. All
/// three figures were recorded before either quote changed.
fn stored() -> Vec<(&'static str, JobSpec, u64, u64)> {
    vec![
        // Restricted SVWN, integral-direct. Planned as its Hartree-Fock twin,
        // which was less than the run needed, so the ceiling is a caller's own.
        (
            // Re-recorded 2026-11-01: 1f2b8a1 raised the stability solver's default
            // `max_iterations` from 40 to 60, and every canonical request carries it (even with
            // the analysis off), so every identity moved once.
            "ed7baca1",
            single_point(false, Some("SVWN"), "direct"),
            2_166_069,
            64 << 20,
        ),
        // Restricted Hartree-Fock, integral-direct, run under exactly its
        // plan: the population stage priced with the overlap's integral
        // workspace held across the moments.
        (
            "a1a831fb",
            JobSpec::from_json(
                &json!({"mol":{"geom":H2},"method":{"method":"RHF","basis":"6-31G"},
                    "task":{"prop":"energy"},
                    "engine":{"fock":"direct","stability":{"mode":"off"}}})
                .to_string(),
            )
            .unwrap(),
            2_166_069,
            2_166_069,
        ),
    ]
}

#[test]
fn a_result_stored_under_the_previous_quote_is_still_served() {
    for (id, spec, previous, ceiling) in stored() {
        let kohn_sham = !spec.method.functional.is_empty();
        let plan = qemicore_workflow::plan(&spec, ceiling).unwrap();
        // The planned bytes moved: down for the population stage, and for
        // the Kohn-Sham job up for its reference and then (2026-12-03) down
        // again to its quadrature's block scratch, which on four functions
        // is less than the population stage gave back. The identity is the
        // canonical request's hash, in which no planned figure takes part.
        assert_eq!(plan.run_id, id);
        let hartree_fock = planned(&single_point(false, None, "direct"));
        assert_eq!(plan.memory.required_bytes > hartree_fock, kohn_sham, "{id}");
        assert_ne!(plan.memory.required_bytes, previous, "{id}");
        assert!(plan.memory.fits, "{id}");
        let key = CacheKey::of(&spec).unwrap();
        assert!(key.spec_hash.starts_with(id));

        // The document that run left, under the key it was stored with.
        let ctx = Ctx::new().with_memory_limit(ceiling);
        let stored = qemicore_workflow::execute(&ctx, &spec).unwrap();
        assert_ne!(stored.status, Status::Fail, "{id}: {:?}", stored.error);
        assert_eq!(stored.run.id, id);
        assert_eq!(stored.run.memory_limit_bytes, ceiling);
        // It records the ceiling it ran under and no planned figure, so the
        // document an earlier build stored differs from this one in nothing a
        // lookup reads.
        assert!(
            !stored.to_json().unwrap().contains("required_bytes"),
            "{id}"
        );
        let mut store = SqliteStore::in_memory().unwrap();
        store.record(&key, &stored, None).unwrap();

        // The same request under the same ceiling is answered from the store.
        let hit = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(hit.run.cached, "{id}");
        assert_eq!(hit.run.id, id);
        assert_eq!(hit.energy, stored.energy);
        assert_eq!(hit.props, stored.props);
        assert_eq!(ctx.memory().used(), 0);
        // A lookup answers to the request's current plan, as it always has.
        let bytes = plan.memory.required_bytes;
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert!(matches!(
            execute_cached(&short, &spec, Some(&mut store)),
            Err(QError::MemoryExceeded { requested_bytes, .. }) if requested_bytes == bytes
        ));
    }
}

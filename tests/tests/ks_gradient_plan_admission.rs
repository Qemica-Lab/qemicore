//! A Kohn-Sham gradient or optimization is never admitted and then refused.
//!
//! The plan of a job that takes analytic Kohn-Sham gradients once priced its
//! SCF reference alone. The gradient samples the basis again with first
//! derivatives, and for a functional that reads the density gradient with
//! second derivatives too, each table checked against the budget when it is
//! built, so a ceiling the cache path admitted could refuse the job after its
//! SCF. These tests hold the plan to what the executor holds, written out
//! from the grid's dimensions, for restricted and unrestricted references, a
//! local, a gradient-corrected and a hybrid functional, and stored, fitted
//! and direct integrals:
//!
//! - an optimization visits its geometries before the reported single point
//!   exists, and holds at each the reference and then a wave of the
//!   gradient's block tables beside the retained table;
//! - a gradient is taken after the single point, whose table is still alive,
//!   and holds that table as well.
//!
//! The gradient samples its derivative tables a block of 256 points at a
//! time, sixty-four blocks in flight at most, and asks the budget for that
//! wave once (`qemicore_dft::xc::gradient_wave_bytes`). Until 2026-12-01 the
//! tables covered the grid and each was asked for whole.
//!
//! The plan is an admission threshold and not the need. The cache path admits
//! the whole plan before anything runs, so no ceiling under it is admitted,
//! the plan this replaced among them, and what is admitted completes. A
//! direct run plans nothing at entry and asks the budget for one table at a
//! time, so its need is its largest request; the second test pins the
//! difference by leaving a gradient exactly that. The gradient's wave does
//! not depend on how many points a geometry's grid keeps, once it has a
//! wave's worth of blocks, so an optimization's largest request is the same
//! at every geometry it visits.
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
    xc::quadrature_workspace_bytes,
};
use qemicore_workflow::store::{SqliteStore, execute_cached};
use serde_json::json;

const H2: &str = "H 0 0 0\nH 0.2 0.3 0.65";
/// Unpruned: every shell carries the full angular rule.
const GRID: &str = r#"{"radial":50,"angular_degree":23,"prune":false}"#;
/// Two atoms, fifty shells, and a degree-23 product rule of 12 x 24 directions.
const POINT_BOUND: usize = 2 * 50 * 12 * 24;
/// What the partition cutoff drops of them for this molecule, as measured.
const POINT_DROP: usize = 76;
/// Scratch of one 256-point task of the second-derivative sampler in a basis
/// of s shells: 16 bytes a squared Cartesian component, 128 a component, and
/// 2,048 + 256 fixed.
const S_TASK: u64 = 16 + 128 + 2_048 + 256;

const SPINS: [bool; 2] = [false, true];
/// A local functional, a gradient-corrected one and a hybrid of it.
const FUNCTIONALS: [(&str, bool); 3] = [("SVWN", false), ("PBE", true), ("PBE0", true)];
const FOCK: [&str; 3] = ["dense", "df", "direct"];
const PROPS: [&str; 2] = ["gradient", "optimize"];

fn job(open: bool, functional: Option<&str>, fock: &str, prop: &str) -> JobSpec {
    let mut engine = json!({"fock":fock,"convergence":1e-11,"max_iterations":200,
        "stability":{"mode":"off"}});
    let mut method = json!({"method":if open {"UHF"} else {"RHF"},"basis":"6-31G"});
    if let Some(functional) = functional {
        engine["grid"] = serde_json::from_str(GRID).unwrap();
        method["functional"] = json!(functional);
    }
    JobSpec::from_json(
        &json!({"mol":{"geom":H2,"charge":i32::from(open),"mult":if open {2} else {1}},
            "method":method,"task":{"prop":prop},"engine":engine})
        .to_string(),
    )
    .unwrap()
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

/// The largest grid the frequency path builds: the reported geometry's and
/// those of the Hessian's displacements, every Cartesian coordinate moved by
/// `qemicore_opt::hessian::DEFAULT_STEP` (5e-3 Bohr) either way.
fn displaced_grid_points(open: bool, settings: GridSettings) -> usize {
    let mol = molecule(open);
    let mut largest = MolecularGrid::build(&Ctx::new(), &mol, settings)
        .unwrap()
        .len();
    for coordinate in 0..3 * mol.atoms.len() {
        for delta in [5e-3, -5e-3] {
            let mut displaced = mol.clone();
            let position = &mut displaced.atoms[coordinate / 3].position;
            match coordinate % 3 {
                0 => position.x += delta,
                1 => position.y += delta,
                _ => position.z += delta,
            }
            let points = MolecularGrid::build(&Ctx::new(), &displaced, settings)
                .unwrap()
                .len();
            largest = largest.max(points);
        }
    }
    largest
}

/// The table the sampler returns: a value per function and point, and three
/// gradient components more when they are sampled.
fn table(functions: usize, points: usize, gradients: bool) -> u64 {
    (points * functions * if gradients { 32 } else { 8 }) as u64
}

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

/// What the gradient asks the budget for, once: the derivative tables of a
/// wave of blocks, 256 points a block and sixty-four blocks at most. A block's
/// first-derivative table is 32 bytes a function and point and its sampler's
/// scratch is the peak for a functional of the density alone; a functional
/// reading the density gradient then samples second derivatives (48) beside
/// it, one 256-point task of [`S_TASK`] bytes of scratch and 4,096 fixed.
fn wave(basis: &BasisSet, points: usize, gradients: bool) -> u64 {
    let functions = basis.n_functions();
    let block = points.min(256);
    let live = points.div_ceil(256).min(64) as u64;
    live * if gradients {
        table(functions, block, true) + (48 * functions * block) as u64 + S_TASK + 4_096
    } else {
        basis_eval::workspace_bytes(&Ctx::new(), basis, block, true).unwrap()
    }
}

/// What one differentiated geometry holds: the reference while its SCF runs,
/// then the gradient's wave of block tables beside the retained one.
fn geometry(basis: &BasisSet, points: usize, gradients: bool) -> u64 {
    let retained = table(basis.n_functions(), points, gradients);
    reference(basis, points, gradients).max(retained + wave(basis, points, gradients))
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

/// The job did what it was asked: an analytic gradient, or a converged
/// optimization reporting one.
fn completed(name: &str, prop: &str, result: &CalcResult) {
    assert_ne!(result.status, Status::Fail, "{name}: {:?}", result.error);
    assert!(result.diag.converged, "{name}");
    assert_eq!(
        result.gradient.as_ref().expect("gradient").method,
        "analytic",
        "{name}"
    );
    assert_eq!(
        result.opt.as_ref().map(|block| block.converged),
        (prop == "optimize").then_some(true),
        "{name}"
    );
}

/// Every job, with the functional's need of density gradients and what the
/// plan adds to its Hartree-Fock twin's: before, the reference alone; now,
/// what the executor holds.
fn jobs() -> Vec<(String, bool, &'static str, JobSpec, u64, u64)> {
    let settings =
        qemicore_workflow::settings::resolve(&job(false, Some("PBE"), "dense", "energy"))
            .unwrap()
            .grid
            .unwrap();
    assert_eq!(settings.max_points(2).unwrap(), POINT_BOUND);
    let mut jobs = Vec::new();
    for open in SPINS {
        assert_eq!(
            settings.pruned_points(&molecule(open)).unwrap(),
            POINT_BOUND
        );
        let basis = BasisSet::build("6-31G", &molecule(open)).unwrap();
        assert_eq!(basis.n_functions(), 4);
        for (functional, gradients) in FUNCTIONALS {
            let before = reference(&basis, POINT_BOUND, gradients);
            let visited = geometry(&basis, POINT_BOUND, gradients);
            let retained = table(4, POINT_BOUND, gradients);
            for fock in FOCK {
                for prop in PROPS {
                    let twin = planned(&job(open, None, fock, prop));
                    let held = if prop == "gradient" {
                        retained + visited
                    } else {
                        visited
                    };
                    jobs.push((
                        format!("{functional}/{fock}/{prop}/open={open}"),
                        gradients,
                        prop,
                        job(open, Some(functional), fock, prop),
                        twin + before,
                        twin + held,
                    ));
                }
            }
        }
    }
    jobs
}

/// Requests as a build from before the plan carried the derivative tables
/// identified them. The planned bytes moved; the identity is the canonical
/// request's hash, in which no planned figure takes part.
// Re-recorded 2026-11-01: 1f2b8a1 raised the stability solver's default `max_iterations` from 40
// to 60, and every canonical request carries it (even with the analysis off), so every identity
// moved once.
const RECORDED: [(&str, &str); 4] = [
    ("SVWN/direct/gradient/open=false", "81c80868"),
    ("PBE/dense/optimize/open=false", "3e5efb59"),
    ("PBE0/df/gradient/open=true", "2948f1b7"),
    ("SVWN/dense/optimize/open=true", "9bdc570b"),
];

#[test]
fn a_ceiling_the_cache_path_admits_is_one_the_run_completes_under() {
    let mut recorded = 0;
    for (name, gradients, prop, spec, previous, expected) in jobs() {
        let plan = qemicore_workflow::plan(&spec, u64::MAX).unwrap();
        let bytes = plan.memory.required_bytes;
        assert_eq!(bytes, expected, "{name}");
        // The gradient adds to the reference's plan, except where a wave of
        // first-derivative block tables beside the retained table is less
        // than the reference's own peak: an optimization under a functional
        // of the density alone, whose plan is then the reference's.
        if gradients || prop == "gradient" {
            assert!(previous < bytes, "{name}");
        } else {
            assert_eq!(previous, bytes, "{name}");
        }
        if let Some((_, id)) = RECORDED.iter().find(|(job, _)| *job == name) {
            assert_eq!(plan.run_id, *id, "{name}");
            recorded += 1;
        }

        // No ceiling under the plan is admitted: not the plan this replaced,
        // not one half-way, not one byte short. Nothing runs and nothing is
        // stored, and the refusal names the plan.
        let mut store = SqliteStore::in_memory().unwrap();
        for ceiling in [previous, previous + (bytes - previous) / 2, bytes - 1] {
            if ceiling >= bytes {
                continue;
            }
            let short = Ctx::new().with_memory_limit(ceiling);
            match execute_cached(&short, &spec, Some(&mut store)) {
                Err(QError::MemoryExceeded {
                    requested_bytes,
                    available_bytes,
                }) => assert_eq!(
                    (requested_bytes, available_bytes),
                    (bytes, ceiling),
                    "{name}"
                ),
                other => panic!("{name}/{ceiling}: {other:?}"),
            }
            assert_eq!(short.memory().used(), 0, "{name}");
        }

        // At the plan it is admitted, and it completes.
        let exact = Ctx::new().with_memory_limit(bytes);
        let first = execute_cached(&exact, &spec, Some(&mut store)).unwrap();
        completed(&name, prop, &first);
        assert!(!first.run.cached, "{name}");
        assert_eq!(first.run.id, plan.run_id, "{name}");
        assert_eq!(exact.memory().used(), 0, "{name}");
        // The first lookup above found nothing, so the refusals stored none.
        let hit = execute_cached(&exact, &spec, Some(&mut store)).unwrap();
        assert!(hit.run.cached, "{name}");
        assert_eq!(hit.energy, first.energy, "{name}");
        assert_eq!(hit.gradient, first.gradient, "{name}");
    }
    assert_eq!(recorded, RECORDED.len());
}

#[test]
fn the_plan_exceeds_the_gradient_wave_by_what_a_caller_may_hold() {
    let settings =
        qemicore_workflow::settings::resolve(&job(false, Some("PBE"), "dense", "energy"))
            .unwrap()
            .grid
            .unwrap();
    for (name, gradients, prop, spec, _, bytes) in jobs() {
        // Integral-direct, so that the budget sees the reference and the
        // gradient alone.
        if !name.contains("/direct/") {
            continue;
        }
        let open = name.ends_with("open=true");
        let points = MolecularGrid::build(&Ctx::new(), &molecule(open), settings)
            .unwrap()
            .len();
        assert_eq!(POINT_BOUND - points, POINT_DROP, "{name}");
        // What the run asks of the budget, one request at a time: the largest
        // is the gradient's wave of block tables, first derivatives under a
        // local functional and second derivatives beside them under a
        // gradient-corrected one. It is the same on the grid the run builds
        // and on the planner's point count: both have more than a wave of
        // blocks.
        let basis = BasisSet::build("6-31G", &molecule(open)).unwrap();
        let largest = wave(&basis, points, gradients);
        assert_eq!(largest, wave(&basis, POINT_BOUND, gradients), "{name}");
        assert!(largest >= MemoryBudget::THRESHOLD, "{name}");
        let ctx = Ctx::new().with_memory_limit(bytes);

        if prop == "optimize" {
            // An optimization moves the atoms, and the weight cutoff drops a
            // different handful of points at each geometry; the wave does not
            // follow them. Under a ceiling equal to the plan, a caller holding
            // everything but the wave leaves the run exactly enough: an
            // optimization differentiates before any population exists.
            assert!(largest < bytes, "{name}");
            ctx.memory().reserve(bytes - largest).unwrap();
            let result = qemicore_workflow::execute(&ctx, &spec).unwrap();
            completed(&name, prop, &result);
            assert_eq!(ctx.memory().used(), bytes - largest, "{name}");
            // One byte more, and the first gradient refuses its wave by name.
            ctx.memory().reserve(1).unwrap();
            let refused = qemicore_workflow::execute(&ctx, &spec).unwrap();
            assert_eq!(refusal(&refused), (largest, largest - 1), "{name}");
            assert!(refused.gradient.is_none(), "{name}");
            ctx.memory().release(bytes - largest + 1);
            assert_eq!(ctx.memory().used(), 0, "{name}");
            continue;
        }

        // A gradient is taken at one geometry, after the single point, whose
        // atomic populations stay charged to the result being assembled: 64
        // bytes an atom and 4,096. A caller holding everything but the wave
        // and those leaves the run exactly enough.
        let need = largest + 64 * 2 + 4_096;
        assert!(need < bytes, "{name}");
        ctx.memory().reserve(bytes - need).unwrap();
        let result = qemicore_workflow::execute(&ctx, &spec).unwrap();
        completed(&name, prop, &result);
        assert_eq!(ctx.memory().used(), bytes - need, "{name}");
        // One byte more, and the gradient refuses its wave by name, after an
        // SCF the ceiling carried: a direct run plans nothing at entry.
        ctx.memory().reserve(1).unwrap();
        let refused = qemicore_workflow::execute(&ctx, &spec).unwrap();
        assert_eq!(refusal(&refused), (largest, largest - 1), "{name}");
        assert!(refused.gradient.is_none(), "{name}");
        assert_eq!(ctx.memory().used(), bytes - need + 1, "{name}");
        ctx.memory().release(bytes - need + 1);
    }
}

#[test]
fn frequencies_after_the_single_point_need_a_gradient_wave_and_no_more() {
    // Finite-difference frequencies, a reaction path and a band share one
    // path: the reported single point first, then analytic gradients at
    // other geometries while its table is still alive. The plan adds that
    // table to one differentiated geometry.
    let settings =
        qemicore_workflow::settings::resolve(&job(false, Some("PBE"), "dense", "energy"))
            .unwrap()
            .grid
            .unwrap();
    for (open, functional, gradients) in [
        (false, "SVWN", false),
        (false, "PBE", true),
        (true, "SVWN", false),
    ] {
        let name = format!("{functional}/direct/frequencies/open={open}");
        let spec = job(open, Some(functional), "direct", "frequencies");
        let basis = BasisSet::build("6-31G", &molecule(open)).unwrap();
        let bytes = planned(&spec);
        assert_eq!(
            bytes,
            planned(&job(open, None, "direct", "frequencies"))
                + table(4, POINT_BOUND, gradients)
                + geometry(&basis, POINT_BOUND, gradients),
            "{name}"
        );

        // What the run asks of the budget is one request at a time, and the
        // largest is a gradient's wave of block tables. The Hessian's
        // displaced geometries (each Cartesian coordinate moved by the
        // default 5e-3 Bohr either way) keep a few more or fewer of the
        // points deep in the other atom's cell than the reported one does,
        // and the wave is the same on the largest of their grids. The
        // populations of the single point stay charged, 64 bytes an atom and
        // 4,096, and a caller holding everything but the wave and those
        // leaves the run exactly enough.
        let points = displaced_grid_points(open, settings);
        let largest = wave(&basis, points, gradients);
        let need = largest + 64 * 2 + 4_096;
        assert!(need < bytes, "{name}");
        let ctx = Ctx::new().with_memory_limit(bytes);
        ctx.memory().reserve(bytes - need).unwrap();
        let result = qemicore_workflow::execute(&ctx, &spec).unwrap();
        assert_ne!(result.status, Status::Fail, "{name}: {:?}", result.error);
        // One stretch, and it is a minimum.
        let modes = &result.freq.as_ref().expect("frequencies").wavenumbers;
        assert!(modes.len() == 1 && modes[0] > 0.0, "{name}: {modes:?}");
        assert_eq!(ctx.memory().used(), bytes - need, "{name}");
        // One byte more, and the first gradient the Hessian takes refuses
        // its wave by name, after a single point the ceiling carried.
        ctx.memory().reserve(1).unwrap();
        let refused = qemicore_workflow::execute(&ctx, &spec).unwrap();
        assert_eq!(refusal(&refused), (largest, largest - 1), "{name}");
        assert!(refused.freq.is_none(), "{name}");
        assert_eq!(ctx.memory().used(), bytes - need + 1, "{name}");
        ctx.memory().release(bytes - need + 1);
    }
}

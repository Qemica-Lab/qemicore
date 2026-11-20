//! Quantum at the stationary points, end to end: the barrier
//! workflow on `HCN → HNC` at RHF/STO-3G.
//!
//! # What is held here, and against what
//!
//! - **The path.** The saddle is converged from a bridged guess, the path
//!   followed from it and each end relaxed; the workflow says the two ends
//!   are the two minima, and this file checks that against the bond lengths
//!   themselves: one relaxed end has the short C–H bond of hydrogen cyanide
//!   and the other the short N–H bond of the isocyanide.
//! - **The classical barrier.** Against the same jobs chained by hand: two
//!   optimisations, a saddle search and three single points, each written
//!   out as its own document.
//! - **One active space, one set of settings.** Read from the three resource
//!   jobs as the steps resolved them.
//! - **One budget.** Composed again here, by hand, from the three stored
//!   estimates' own terms under the sharing rule the workflow states, and
//!   never wider than the same composition with nothing shared.
//! - **What is not a barrier.** A request for active spaces of different
//!   sizes is refused before anything runs, and a saddle paired with a
//!   product it does not lead to is reported as not connecting, with no
//!   barrier stated and nothing estimated.

use std::fmt::Write as _;

use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{ErrorTerm, TermKind};
use qemicore::common::schema::graph::{
    BarrierBudget, BarrierResult, GraphResult, GraphSpec, QuantumBarrier, StepStatus,
};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore::workflow::graph;
use qemicore::workflow::store::SqliteStore;

const BOHR_PER_ANGSTROM: f64 = 1.0 / 0.529_177_210_903;

const HCN: &str = "H 0 0 -1.07\nC 0 0 0\nN 0 0 1.16\n";
const HNC: &str = "H 0 0 2.16\nC 0 0 0\nN 0 0 1.17\n";
const BRIDGED: &str = "H 0.0 1.10 0.25\nC 0.0 0.0 0.0\nN 0.0 0.0 1.19\n";
/// A second hydrogen cyanide: a "product" the saddle does not lead to.
const HCN_AGAIN: &str = "H 0 0 -1.12\nC 0 0 0\nN 0 0 1.14\n";

fn workflow_graph(product: &str, quantum: &str) -> GraphSpec {
    GraphSpec::from_json(&format!(
        r#"{{"defaults":{{"method":{{"method":"RHF","basis":"STO-3G"}}}},
            "stationary":{{"workflow":"barrier",
              "reactant":{{"geom":{HCN:?}}},
              "product":{{"geom":{product:?}}},
              "saddle":{{"geom":{BRIDGED:?}}},
              "tunnelling":"wigner"{quantum}}}}}"#
    ))
    .expect("graph")
}

/// Two electrons in the frontier pair, with the force cost.
const FRONTIER: &str =
    r#","quantum":{"active_space":{"electrons":2,"orbitals":2},"force_cost":{}}"#;
/// Eight electrons in eight orbitals — all but the lowest valence orbital of
/// the minimal basis — factorized.
const VALENCE: &str = r#","quantum":{"active_space":{"electrons":8,"orbitals":8},
    "level":{"method":{"method":"RHF","basis":"STO-3G"},"engine":{"cholesky_threshold":1e-6}}}"#;

fn store() -> MutexGuard<'static, SqliteStore> {
    static STORE: OnceLock<Mutex<SqliteStore>> = OnceLock::new();
    STORE
        .get_or_init(|| Mutex::new(SqliteStore::in_memory().expect("store")))
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

fn run(spec: &GraphSpec) -> GraphResult {
    let mut store = store();
    graph::execute(&Ctx::new(), spec, Some(&mut *store)).expect("runs")
}

fn frontier() -> &'static GraphResult {
    static RESULT: OnceLock<GraphResult> = OnceLock::new();
    RESULT.get_or_init(|| run(&workflow_graph(HNC, FRONTIER)))
}

fn valence() -> &'static GraphResult {
    static RESULT: OnceLock<GraphResult> = OnceLock::new();
    RESULT.get_or_init(|| run(&workflow_graph(HNC, VALENCE)))
}

fn barrier(result: &GraphResult) -> &BarrierResult {
    for step in &result.steps {
        assert!(
            matches!(step.status, StepStatus::Ok | StepStatus::Warn),
            "{}: {:?} {:?}",
            step.name,
            step.error,
            step.blocked_by
        );
    }
    let barrier = result.barrier.as_ref().expect("a barrier report");
    assert!(barrier.withheld.is_none(), "{:?}", barrier.withheld);
    barrier
}

fn quantum(result: &GraphResult) -> &QuantumBarrier {
    let barrier = barrier(result);
    assert!(
        barrier.quantum_withheld.is_none(),
        "{:?}",
        barrier.quantum_withheld
    );
    barrier.quantum.as_ref().expect("a quantum estimate")
}

/// The stored result of a step, read back through its own job.
fn stored(result: &GraphResult, step: &str) -> CalcResult {
    let record = result
        .step(step)
        .unwrap_or_else(|| panic!("no step {step}"));
    let job = record.job.as_ref().expect("a job");
    let mut store = store();
    let found =
        workflow::store::execute_cached(&Ctx::new(), job, Some(&mut *store)).expect("a lookup");
    assert!(found.run.cached, "{step}");
    found
}

fn distance(geometry: &[[f64; 3]], i: usize, j: usize) -> f64 {
    (0..3)
        .map(|axis| (geometry[i][axis] - geometry[j][axis]).powi(2))
        .sum::<f64>()
        .sqrt()
        / BOHR_PER_ANGSTROM
}

#[test]
fn the_saddle_connects_hydrogen_cyanide_to_the_isocyanide() {
    let result = frontier();
    let report = barrier(result);
    // The classical path is taken before the answers and the estimates.
    let first_gated = result
        .order
        .iter()
        .position(|name| name.starts_with("barrier.") || name.ends_with(".quantum"))
        .expect("gated steps");
    assert_eq!(first_gated, 9);
    assert!(
        result.order[first_gated..]
            .iter()
            .all(|name| name.starts_with("barrier.") || name.ends_with(".quantum"))
    );

    let connection = report.connection.as_ref().expect("a connection");
    assert!(connection.connects, "{}", connection.statement);
    assert!(connection.ends_differ);
    assert_eq!(connection.tolerance.to_bits(), 0.05_f64.to_bits());
    // By the bonds themselves: H is atom 0, C atom 1, N atom 2.
    let mut reached = Vec::new();
    for end in &connection.ends {
        let relaxed = stored(result, &end.step);
        let geometry = &relaxed.opt.as_ref().expect("relaxed").geometry;
        let (ch, nh) = (distance(geometry, 0, 1), distance(geometry, 0, 2));
        let is_cyanide = ch < 1.2 && nh > 2.0;
        let is_isocyanide = nh < 1.2 && ch > 2.0;
        assert!(is_cyanide ^ is_isocyanide, "C–H {ch:.3}, N–H {nh:.3}");
        let expected = if is_cyanide { "reactant" } else { "product" };
        assert_eq!(end.matches.as_deref(), Some(expected), "{}", end.direction);
        let (near, far) = if is_cyanide {
            (end.deviation_from_reactant, end.deviation_from_product)
        } else {
            (end.deviation_from_product, end.deviation_from_reactant)
        };
        assert!(near < 0.01 && far > 1.0, "{near} and {far}");
        reached.push(expected);
    }
    reached.sort_unstable();
    assert_eq!(reached, ["product", "reactant"]);

    // Three stationary points of the right character.
    let modes: Vec<(&str, usize)> = report
        .points
        .iter()
        .map(|point| (point.role.as_str(), point.imaginary_modes))
        .collect();
    assert_eq!(modes, [("reactant", 0), ("saddle", 1), ("product", 0)]);
    let saddle = &report.points[1];
    assert!(distance(&saddle.geometry, 0, 1) > 1.1 && distance(&saddle.geometry, 0, 2) < 1.6);
}

#[test]
fn the_classical_barrier_is_the_same_jobs_chained_by_hand() {
    let result = frontier();
    let report = barrier(result);
    let ctx = Ctx::new();
    let job = |geom: &str, format: &str, prop: &str| {
        JobSpec::from_json(&format!(
            r#"{{"mol":{{"geom":{geom:?}{format}}},"task":{{"prop":"{prop}"}},
                "method":{{"method":"RHF","basis":"STO-3G"}}}}"#
        ))
        .expect("job")
    };
    let text = |optimized: &CalcResult| {
        let block = optimized.opt.as_ref().expect("a structure");
        let mut out = format!("{}\n\n", block.symbols.len());
        for (symbol, position) in block.symbols.iter().zip(&block.geometry) {
            let [x, y, z] = position.map(|bohr| bohr / BOHR_PER_ANGSTROM);
            let _ = writeln!(out, "{symbol} {x} {y} {z}");
        }
        out
    };
    let mut energies = Vec::new();
    for (start, search, role) in [
        (HCN, "optimize", "reactant"),
        (BRIDGED, "saddle", "saddle"),
        (HNC, "optimize", "product"),
    ] {
        let converged = workflow::execute(&ctx, &job(start, "", search)).expect("converges");
        assert_eq!(
            result
                .step(&format!("{role}.opt"))
                .expect("the step")
                .run_id
                .as_deref(),
            Some(converged.run.id.as_str()),
            "{role}"
        );
        let single = workflow::execute(
            &ctx,
            &job(&text(&converged), r#","format":"xyz""#, "energy"),
        )
        .expect("a single point");
        energies.push(single.energy.total);
    }
    let classical = &report.classical[0];
    assert_eq!(
        (classical.name.as_str(), classical.level.as_str()),
        ("geometry", "RHF/STO-3G")
    );
    for (value, by_hand) in [
        (&classical.forward_barrier, energies[1] - energies[0]),
        (&classical.reverse_barrier, energies[1] - energies[2]),
        (&classical.reaction_energy, energies[2] - energies[0]),
    ] {
        assert!(
            (value.value - by_hand).abs() < 1e-9,
            "{}: {} against {by_hand}",
            value.label,
            value.value
        );
        assert!(value.minus.is_finite() && value.plus < 1e-6);
    }
    // A real barrier: tens of kcal/mol above the cyanide, which lies below
    // the isocyanide.
    assert!(classical.forward_barrier.value > 0.08 && classical.reaction_energy.value > 0.02);
    // The free energies and the rate are the network's, under the name the
    // report gives.
    assert_eq!(report.reaction.as_deref(), Some("barrier"));
    let reaction = result
        .network
        .as_ref()
        .expect("a network")
        .reaction("barrier")
        .expect("the reaction");
    let thermo = reaction.thermodynamics.as_ref().expect("thermodynamics");
    assert!((thermo.energy.value - classical.reaction_energy.value).abs() < 1e-12);
    let rate = reaction.rate.as_ref().expect("a rate");
    assert_eq!(rate.tunnelling, "wigner");
    assert!(rate.free_energy_of_activation.value > 0.05 && rate.constant.value > 0.0);
}

#[test]
fn the_three_estimates_share_one_active_space_and_one_set_of_settings() {
    for (result, electrons, orbitals) in [(frontier(), 2, 2), (valence(), 8, 8)] {
        let estimate = quantum(result);
        // From the steps as they were resolved.
        let jobs: Vec<&JobSpec> = ["reactant", "saddle", "product"]
            .iter()
            .map(|role| {
                result
                    .step(&format!("{role}.quantum"))
                    .expect("the step")
                    .job
                    .as_ref()
                    .expect("a job")
            })
            .collect();
        for other in &jobs[1..] {
            assert_eq!(other.task, jobs[0].task);
            assert_eq!(other.method, jobs[0].method);
            assert_eq!(other.engine, jobs[0].engine);
            assert_ne!(other.mol.geom, jobs[0].mol.geom);
        }
        let space = jobs[0].task.active_space.as_ref().expect("an active space");
        assert_eq!((space.electrons, space.orbitals), (electrons, orbitals));
        // From the estimates as they ran.
        for (point, role) in estimate
            .points
            .iter()
            .zip(["reactant", "saddle", "product"])
        {
            let info = stored(result, &format!("{role}.quantum"));
            let resource = info.resource.as_ref().expect("an estimate");
            let active = resource.active_space.as_ref().expect("an active space");
            assert_eq!(point.role, role);
            assert_eq!(
                (active.electrons, active.orbitals, active.selection.as_str()),
                (electrons as usize, orbitals as usize, "window")
            );
            assert_eq!(
                (point.electrons, point.orbitals),
                (active.electrons, active.orbitals)
            );
            assert_eq!(point.system_qubits, 2 * u64::from(orbitals));
            assert_eq!(
                point.precision.to_bits(),
                estimate.points[0].precision.to_bits()
            );
            assert_eq!(point.lambda.to_bits(), resource.lambda.to_bits());
            assert_eq!(point.queries.to_bits(), resource.queries.to_bits());
            assert_eq!(point.run_id, info.run.id);
        }
        assert_eq!(
            (
                estimate.active_space.electrons,
                estimate.active_space.orbitals
            ),
            (electrons as usize, orbitals as usize)
        );
        assert_eq!(estimate.basis, "STO-3G");
    }
    assert_eq!(quantum(frontier()).cholesky_threshold, None);
    assert_eq!(quantum(valence()).cholesky_threshold, Some(1e-6));
}

/// The reach of one kind of term on `E(upper) − E(lower)`, composed here:
/// a shared source moves the difference by the difference of the two signed
/// reaches, an independent pair by both.
fn reach(upper: &[ErrorTerm], lower: &[ErrorTerm], kind: TermKind, shared: bool) -> (f64, f64) {
    let side = |terms: &[ErrorTerm]| {
        terms
            .iter()
            .filter(|term| term.kind == kind)
            .fold((0.0, 0.0), |sum, term| {
                (sum.0 + term.minus, sum.1 + term.plus)
            })
    };
    let ((upper_minus, upper_plus), (lower_minus, lower_plus)) = (side(upper), side(lower));
    if shared {
        // One deviation u in [−1, 1]: +plus at one end, −minus at the other.
        let at_upper = upper_plus - lower_plus;
        let at_lower = -upper_minus + lower_minus;
        (
            (-at_upper).max(-at_lower).max(0.0),
            at_upper.max(at_lower).max(0.0),
        )
    } else {
        (upper_minus + lower_plus, upper_plus + lower_minus)
    }
}

fn composed(
    upper: &[ErrorTerm],
    lower: &[ErrorTerm],
    shared: &dyn Fn(TermKind) -> bool,
) -> (f64, f64) {
    let mut kinds: Vec<TermKind> = Vec::new();
    for term in upper.iter().chain(lower) {
        if !kinds.contains(&term.kind) {
            kinds.push(term.kind);
        }
    }
    kinds.iter().fold((0.0, 0.0), |sum, kind| {
        let (minus, plus) = reach(upper, lower, *kind, shared(*kind));
        (sum.0 + minus, sum.1 + plus)
    })
}

fn check_budget(
    result: &GraphResult,
    label: &str,
    budget: &BarrierBudget,
    roles: (&str, &str),
    one_space: bool,
) {
    let terms = |role: &str| {
        stored(result, &format!("{role}.quantum"))
            .resource
            .expect("an estimate")
            .budget
            .expect("a budget")
            .terms
    };
    let (upper, lower) = (terms(roles.0), terms(roles.1));
    // The stated rule: the basis term always, the active-space term when the
    // two spaces are one, and nothing else.
    let rule = |kind: TermKind| match kind {
        TermKind::Basis => true,
        TermKind::ActiveSpace => one_space,
        _ => false,
    };
    let (minus, plus) = composed(&upper, &lower, &rule);
    assert!(
        (budget.minus - minus).abs() < 1e-15,
        "{label}: {} against {minus}",
        budget.minus
    );
    assert!(
        (budget.plus - plus).abs() < 1e-15,
        "{label}: {} against {plus}",
        budget.plus
    );
    let (apart_minus, apart_plus) = composed(&upper, &lower, &|_| false);
    assert!(
        (budget.uncorrelated_minus - apart_minus).abs() < 1e-15,
        "{label}"
    );
    assert!(
        (budget.uncorrelated_plus - apart_plus).abs() < 1e-15,
        "{label}"
    );
    assert!(budget.minus <= budget.uncorrelated_minus && budget.plus <= budget.uncorrelated_plus);
    // How each source says it was entered is that rule.
    for term in &budget.terms {
        let expected = if rule(term.kind) {
            "shared"
        } else {
            "independent"
        };
        assert_eq!(term.sharing, expected, "{label}: {}", term.id);
        assert!(!term.evidence.is_empty());
    }
    // An estimate always leaves the logical error out, and the budget says
    // that its numbers are therefore not an interval.
    assert!(!budget.complete && !budget.omitted.is_empty());
    assert!(
        budget
            .omitted
            .iter()
            .any(|line| line.contains("logical error"))
    );
    assert!(budget.statement.contains("not an interval"));
}

#[test]
fn the_barrier_has_one_budget_composed_under_the_stated_sharing_rule() {
    // Nearly every valence orbital: the three spaces are one space, measured.
    let whole = valence();
    let estimate = quantum(whole);
    let space = &estimate.active_space;
    assert_eq!(space.overlaps.len(), 2);
    assert_eq!(
        (
            space.overlaps[0].from.as_str(),
            space.overlaps[0].to.as_str()
        ),
        ("reactant", "saddle")
    );
    for overlap in &space.overlaps {
        assert_eq!(overlap.singular_values.len(), 8);
        assert!(
            overlap
                .singular_values
                .iter()
                .all(|s| (0.0..=1.0).contains(s))
        );
        assert!(overlap.smallest > 0.8, "{}", overlap.smallest);
        assert!(overlap.corresponds);
    }
    assert!(space.corresponds);
    assert_eq!(
        space.threshold.to_bits(),
        std::f64::consts::FRAC_1_SQRT_2.to_bits()
    );
    for difference in &estimate.differences {
        check_budget(
            whole,
            &difference.label,
            &difference.budget,
            (&difference.upper, &difference.lower),
            true,
        );
        // Sharing the active-space term tightens it.
        assert!(
            difference.budget.plus < difference.budget.uncorrelated_plus,
            "{}",
            difference.label
        );
        let kinds: Vec<TermKind> = difference.budget.terms.iter().map(|t| t.kind).collect();
        for kind in [
            TermKind::ActiveSpace,
            TermKind::Factorization,
            TermKind::QpePrecision,
        ] {
            assert!(kinds.contains(&kind), "{}: {kinds:?}", difference.label);
        }
    }
    let labels: Vec<(&str, &str, &str)> = estimate
        .differences
        .iter()
        .map(|d| (d.label.as_str(), d.upper.as_str(), d.lower.as_str()))
        .collect();
    assert_eq!(
        labels,
        [
            ("forward_barrier", "saddle", "reactant"),
            ("reverse_barrier", "saddle", "product"),
            ("reaction_energy", "product", "reactant"),
        ]
    );

    // The frontier pair is not the same pair along the path: the measured
    // overlap says so, and the active-space terms are then independent — the
    // budget is the uncorrelated one.
    let pair = frontier();
    let estimate = quantum(pair);
    assert!(!estimate.active_space.corresponds);
    assert!(
        estimate
            .active_space
            .overlaps
            .iter()
            .any(|o| o.smallest < std::f64::consts::FRAC_1_SQRT_2)
    );
    for difference in &estimate.differences {
        let one_space = match difference.label.as_str() {
            "forward_barrier" => estimate.active_space.overlaps[0].corresponds,
            "reverse_barrier" => estimate.active_space.overlaps[1].corresponds,
            _ => estimate.active_space.corresponds,
        };
        check_budget(
            pair,
            &difference.label,
            &difference.budget,
            (&difference.upper, &difference.lower),
            one_space,
        );
    }
    let forward = &estimate.differences[0].budget;
    if !estimate.active_space.overlaps[0].corresponds {
        assert_eq!(forward.plus.to_bits(), forward.uncorrelated_plus.to_bits());
    }
}

#[test]
fn the_resources_are_reported_for_each_point_and_for_each_difference() {
    let estimate = quantum(valence());
    let by_role = |role: &str| {
        estimate
            .points
            .iter()
            .find(|point| point.role == role)
            .expect("a point")
    };
    for difference in &estimate.differences {
        let (upper, lower) = (by_role(&difference.upper), by_role(&difference.lower));
        let resources = &difference.resources;
        assert_eq!(resources.estimations, 2);
        assert_eq!(
            resources.system_qubits,
            upper.system_qubits.max(lower.system_qubits)
        );
        assert_eq!(
            resources.physical_qubits,
            upper.physical_qubits.max(lower.physical_qubits)
        );
        assert_eq!(
            resources.queries.to_bits(),
            (upper.queries + lower.queries).to_bits()
        );
        assert_eq!(
            resources.seconds.to_bits(),
            (upper.seconds + lower.seconds).to_bits()
        );
        // A factorized job has circuits, and their Toffolis add.
        assert!(!upper.encodings.is_empty() && !resources.toffolis.is_empty());
        for (encoding, total) in &resources.toffolis {
            let of = |point: &qemicore::common::schema::graph::QuantumPoint| {
                point
                    .encodings
                    .iter()
                    .find(|e| &e.encoding == encoding)
                    .expect("the encoding")
                    .toffolis
            };
            assert_eq!(*total, of(upper) + of(lower), "{encoding}");
        }
        assert!(resources.rule.contains("Plain arithmetic"));
    }
    let all = &estimate.profile_resources;
    assert_eq!(all.estimations, 3);
    assert_eq!(
        all.queries.to_bits(),
        estimate
            .points
            .iter()
            .map(|p| p.queries)
            .sum::<f64>()
            .to_bits()
    );

    // The force cost at each stationary point is the resource job's own.
    let pair = frontier();
    for point in &quantum(pair).points {
        let block = point.force_cost.as_ref().expect("a force cost");
        let job = stored(pair, &point.step);
        assert_eq!(
            Some(block),
            job.resource
                .as_ref()
                .expect("an estimate")
                .force_cost
                .as_ref()
        );
        assert_eq!(block.components.len(), 9);
        assert!(block.state_preparations > 0);
        assert_eq!(
            block.preparations_per_optimization,
            30 * block.state_preparations
        );
        assert_eq!(block.confidence, "bound");
    }
    assert!(
        quantum(valence())
            .points
            .iter()
            .all(|p| p.force_cost.is_none())
    );
}

#[test]
fn active_spaces_of_different_sizes_are_refused_before_anything_runs() {
    let inconsistent = workflow_graph(
        HNC,
        r#","quantum":{"active_space":{"electrons":4,"orbitals":4},
            "active_space_at":{"saddle":{"electrons":2,"orbitals":2}}}"#,
    );
    let mut fresh = SqliteStore::in_memory().expect("store");
    let error = graph::execute(&Ctx::new(), &inconsistent, Some(&mut fresh)).expect_err("refused");
    assert_eq!(error.code(), "INVALID_INPUT");
    let text = error.to_string();
    assert!(
        text.contains("saddle")
            && text.contains("(2, 2)")
            && text.contains("(4, 4)")
            && text.contains("one active space"),
        "{text}"
    );
    assert!(fresh.is_empty().expect("len"), "nothing ran");
    // A different rule at the same size is a different space as well.
    let rule = workflow_graph(
        HNC,
        r#","quantum":{"active_space":{"electrons":4,"orbitals":4},
            "active_space_at":{"product":{"electrons":4,"orbitals":4,"selection":"natural"}}}"#,
    );
    assert!(
        graph::check(&rule)
            .expect_err("refused")
            .to_string()
            .contains("\"natural\"")
    );
    // The same size and rule stated twice is one request, and is accepted.
    let restated = workflow_graph(
        HNC,
        r#","quantum":{"active_space":{"electrons":4,"orbitals":4},
            "active_space_at":{"saddle":{"electrons":4,"orbitals":4}}}"#,
    );
    graph::check(&restated).expect("one space");
    // The three structures must be the same atoms in the same order.
    let shuffled = workflow_graph("C 0 0 0\nH 0 0 2.16\nN 0 0 1.17\n", "");
    assert!(
        graph::check(&shuffled)
            .expect_err("refused")
            .to_string()
            .contains("the reactant's atoms in the reactant's order")
    );
    for (member, message) in [
        (r#","connection_tolerance":0.0"#, "positive distance"),
        (
            r#","quantum":{"active_space":{"electrons":2,"orbitals":2},"overlap_threshold":1.5}"#,
            "(0, 1]",
        ),
    ] {
        let error = graph::check(&workflow_graph(HNC, member)).expect_err("refused");
        assert!(error.to_string().contains(message), "{error}");
    }
}

#[test]
fn a_saddle_that_does_not_lead_to_the_product_is_reported_and_no_barrier_is_stated() {
    // The saddle of the isomerisation, paired with a second cyanide.
    let result = run(&workflow_graph(HCN_AGAIN, FRONTIER));
    assert_eq!(result.status, Status::Fail);
    let report = result.barrier.as_ref().expect("a report");
    let connection = report.connection.as_ref().expect("a connection");
    assert!(!connection.connects);
    assert!(
        connection.ends_differ,
        "the path itself reaches two structures"
    );
    assert!(
        connection.statement.contains("does NOT connect"),
        "{}",
        connection.statement
    );
    // One end is the isocyanide, which is neither minimum given; the other
    // is the cyanide, which is both.
    let matches: Vec<Option<&str>> = connection
        .ends
        .iter()
        .map(|e| e.matches.as_deref())
        .collect();
    assert!(matches.contains(&None), "{matches:?}");
    assert!(matches.contains(&Some("reactant, product")), "{matches:?}");
    assert!(
        report
            .withheld
            .as_ref()
            .expect("withheld")
            .contains("not stated")
    );
    assert!(report.classical.is_empty() && report.quantum.is_none() && report.reaction.is_none());
    // The answers and the estimates were not run.
    for name in [
        "barrier.equilibrium",
        "barrier.rate",
        "reactant.quantum",
        "saddle.quantum",
        "product.quantum",
    ] {
        let step = result.step(name).expect("the step");
        assert_eq!(step.status, StepStatus::Blocked, "{name}");
        assert_eq!(
            step.blocked_by,
            ["[the saddle does not connect the two minima]"]
        );
        assert!(step.run_id.is_none());
    }
    // The geometry steps all ran, and are stored like any other job.
    for name in ["reactant.opt", "saddle.opt", "path", "product.freq"] {
        assert!(matches!(
            result.step(name).expect("the step").status,
            StepStatus::Ok | StepStatus::Warn
        ));
    }
    assert!(
        result.network.as_ref().expect("a network").reactions[0]
            .thermodynamics
            .is_none()
    );
}

#[test]
fn the_workflow_is_priced_before_it_is_run() {
    let spec = workflow_graph(HNC, FRONTIER);
    let plan = graph::plan(&Ctx::new(), &spec).expect("plans");
    assert_eq!(plan.order, frontier().order);
    assert_eq!(plan.graph_id, frontier().graph_id);
    assert_eq!(plan.steps.len(), 14);
    let mut sum = 0.0;
    for step in &plan.steps {
        let answer = step.name.starts_with("barrier.");
        assert_eq!(step.unpriced.is_some(), answer, "{}", step.name);
        assert_eq!(
            plan.unpriced.contains(&step.name),
            !matches!(step.cost, Some(CostEstimate::Predicted { .. }))
        );
        if let Some(CostEstimate::Predicted { seconds, .. }) = &step.cost {
            sum += seconds;
        }
        // Only the three starting structures are the steps' own.
        let own = ["reactant.opt", "saddle.opt", "product.opt"].contains(&step.name.as_str());
        assert_eq!(step.stand_in, !answer && !own, "{}", step.name);
        assert_eq!(step.origin, "stationary");
    }
    assert!((plan.predicted_seconds - sum).abs() <= 1e-9 * sum.max(1.0));
}

fn resource_job(geom: &str, electrons: u32, orbitals: u32) -> JobSpec {
    JobSpec::from_json(&format!(
        r#"{{"mol":{{"geom":{geom:?}}},"method":{{"method":"RHF","basis":"STO-3G"}},
            "task":{{"prop":"resource",
                     "active_space":{{"electrons":{electrons},"orbitals":{orbitals}}}}}}}"#
    ))
    .expect("job")
}

/// A structure rotated about two axes and moved, as XYZ text.
fn rotated(atoms: &[(&str, [f64; 3])]) -> String {
    let (a, b) = (0.7_f64, -1.9_f64);
    let mut text = String::new();
    for (symbol, [x, y, z]) in atoms {
        // About z by a, then about x by b, then a translation.
        let (x1, y1) = (x * a.cos() - y * a.sin(), x * a.sin() + y * a.cos());
        let (y2, z2) = (y1 * b.cos() - z * b.sin(), y1 * b.sin() + z * b.cos());
        let _ = writeln!(text, "{symbol} {} {} {}", x1 + 0.3, y2 - 1.1, z2 + 2.5);
    }
    text
}

#[test]
fn the_overlap_of_two_active_spaces_obeys_its_identities() {
    use qemicore::workflow::stationary::overlap;
    let ctx = Ctx::new();
    let bridged = [
        ("H", [0.0, 1.10, 0.25]),
        ("C", [0.0, 0.0, 0.0]),
        ("N", [0.0, 0.0, 1.19]),
    ];
    // A structure and a rigidly moved copy of it hold the same orbitals:
    // every singular value is one, whatever the active space.
    for (electrons, orbitals) in [(2, 2), (4, 4), (8, 8)] {
        let singular = overlap::run(
            &ctx,
            &resource_job(BRIDGED, electrons, orbitals),
            &resource_job(&rotated(&bridged), electrons, orbitals),
        )
        .expect("overlaps");
        assert_eq!(singular.len(), orbitals as usize);
        for value in &singular {
            assert!(
                (value - 1.0).abs() < 1e-7,
                "({electrons}, {orbitals}): {singular:?}"
            );
        }
    }
    // A space that holds every orbital is the whole space at any structure:
    // two orthonormal bases of one space, whose overlap is orthogonal.
    let water = "O 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n";
    let stretched = "O 0 0 0.10\nH 0 0.95 -0.62\nH 0 -0.70 -0.40\n";
    let whole = overlap::run(
        &ctx,
        &resource_job(water, 10, 7),
        &resource_job(stretched, 10, 7),
    )
    .expect("overlaps");
    assert_eq!(whole.len(), 7);
    assert!(
        whole.iter().all(|value| (value - 1.0).abs() < 1e-9),
        "{whole:?}"
    );
    // And a proper subspace of it is not, between structures this far apart.
    let part = overlap::run(
        &ctx,
        &resource_job(water, 2, 2),
        &resource_job(stretched, 2, 2),
    )
    .expect("overlaps");
    assert!(
        part[0] <= 1.0 && part[1] < 1.0 - 1e-6 && part[1] >= 0.0,
        "{part:?}"
    );
    assert!(part[0] >= part[1], "largest first");

    // The same at any thread count, bit for bit.
    let at = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                overlap::run(
                    &Ctx::new(),
                    &resource_job(HCN, 4, 4),
                    &resource_job(BRIDGED, 4, 4),
                )
                .expect("overlaps")
            })
    };
    let reference: Vec<u64> = at(1).iter().map(|v| v.to_bits()).collect();
    assert_eq!(
        at(4).iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        reference
    );

    // What it refuses.
    let other_atoms = overlap::run(&ctx, &resource_job(HCN, 2, 2), &resource_job(water, 2, 2))
        .expect_err("different atoms");
    assert_eq!(other_atoms.code(), "INVALID_INPUT");
    assert!(
        other_atoms
            .to_string()
            .contains("same atoms in the same order")
    );
    let sizes = overlap::run(&ctx, &resource_job(HCN, 2, 2), &resource_job(BRIDGED, 4, 4))
        .expect_err("different sizes");
    assert!(sizes.to_string().contains("spaces of one size"), "{sizes}");
    let mut functional = resource_job(HCN, 2, 2);
    functional.method.functional = "PBE".into();
    assert!(overlap::run(&ctx, &functional, &resource_job(BRIDGED, 2, 2)).is_err());
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let stopped = overlap::run(
        &cancelled,
        &resource_job(HCN, 2, 2),
        &resource_job(BRIDGED, 2, 2),
    )
    .expect_err("cancelled");
    assert_eq!(stopped.code(), "CANCELLED");
}

#[test]
fn a_geometry_step_that_fails_leaves_no_barrier_and_blocks_the_rest() {
    // One SCF iteration: every geometry step fails as a job.
    let spec = GraphSpec::from_json(&format!(
        r#"{{"stationary":{{"workflow":"barrier",
              "reactant":{{"geom":{HCN:?}}},"product":{{"geom":{HNC:?}}},
              "saddle":{{"geom":{BRIDGED:?}}},
              "level":{{"method":{{"method":"RHF","basis":"STO-3G"}},
                        "engine":{{"max_iterations":1,"guess":"core"}}}},
              "quantum":{{"active_space":{{"electrons":2,"orbitals":2}},
                          "level":{{"method":{{"method":"RHF","basis":"STO-3G"}}}}}}}}}}"#
    ))
    .expect("graph");
    let mut fresh = SqliteStore::in_memory().expect("store");
    let result = graph::execute(&Ctx::new(), &spec, Some(&mut fresh)).expect("runs");
    assert_eq!(result.status, Status::Fail);
    assert!(fresh.is_empty().expect("len"));
    let report = result.barrier.as_ref().expect("a report");
    assert!(report.connection.is_none() && report.points.is_empty());
    assert!(
        report
            .withheld
            .as_ref()
            .expect("withheld")
            .contains("is not known")
    );
    assert_eq!(
        result.step("saddle.opt").expect("the step").status,
        StepStatus::Fail
    );
    assert_eq!(
        result.step("path").expect("the step").blocked_by,
        ["saddle.opt"]
    );
    for name in ["barrier.rate", "reactant.quantum"] {
        let step = result.step(name).expect("the step");
        assert_eq!(step.status, StepStatus::Blocked);
        assert_eq!(
            step.blocked_by,
            ["[the reaction path was not followed to both ends]"]
        );
    }
}

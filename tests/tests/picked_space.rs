//! An active space of canonical orbitals named one by one.
//!
//! `task.active_space.selection = "picked"` takes the orbitals a job lists and
//! holds every other occupied orbital as core. Nothing is rotated: the
//! reference's columns are moved into the pattern the window uses, and the
//! window's code runs from there.
//!
//! There is no reference program behind these tests; they are the properties
//! a pick must have whatever its numbers are.
//!
//! - **A pick that is the window is the window job**, to the bit.
//! - **Picking every orbital is full CI**, to the bit.
//! - **No pick goes below full CI**, and picks that differ give energies that
//!   differ.
//! - **Equivalent picks give equal energies.** N₂'s two π orbitals are a
//!   degenerate pair, as are its two π*: taking one π with its own π* is the
//!   same calculation as taking the other with its own.
//! - **Orbital optimisation can only lower a pick's energy.**
//!
//! Selected CI at `epsilon1 = 0` is the configuration interaction in the
//! picked orbitals as they are, which is why it carries most of these: CASSCF
//! and the perturbation theories on it optimise the orbitals and can leave
//! the pick, so on a molecule this small every two-orbital pick converges to
//! one answer.

use qemicore::common::ctx::Ctx;
use qemicore::common::error::QError;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;

const WATER: &str = "O 0 0 0\\nH 0.757 0.586 0\\nH -0.757 0.586 0";
const NITROGEN: &str = "N 0 0 0\\nN 0 0 1.10";

/// Selected CI with nothing left unselected: the CI of the space.
const COMPLETE: &str = r#","multireference":{"epsilon1":0.0}"#;

fn job(geom: &str, method: &str, method_extra: &str, task: &str) -> String {
    format!(
        r#"{{"mol":{{"geom":"{geom}"}},"method":{{"method":"{method}","basis":"STO-3G"{method_extra}}},"task":{{{task}}}}}"#
    )
}

fn outcome(document: &str) -> qemicore::common::Result<CalcResult> {
    let spec = JobSpec::from_json(document)?;
    workflow::execute(&Ctx::new(), &spec)
}

fn run(document: &str) -> CalcResult {
    let result = outcome(document).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    result
}

/// A refusal, wherever it surfaced: before the run id exists it is an `Err`,
/// after it a failed result carrying the error.
fn refusal(document: &str) -> QError {
    match outcome(document) {
        Err(error) => error,
        Ok(result) => result.error.expect("the job was refused"),
    }
}

fn window(electrons: u32, orbitals: u32) -> String {
    format!(r#""active_space":{{"electrons":{electrons},"orbitals":{orbitals}}}"#)
}

fn picked(orbitals: &[u32]) -> String {
    format!(r#""active_space":{{"selection":"picked","picked_orbitals":{orbitals:?}}}"#)
}

/// The CI energy of water in the picked orbitals, unoptimised.
fn water_ci(orbitals: &[u32]) -> f64 {
    run(&job(WATER, "SCI", COMPLETE, &picked(orbitals)))
        .energy
        .total
}

/// **A pick that is the window is the window job**, for each method that
/// reads one, in any order of the list. Water has five occupied orbitals, so
/// orbitals 4 to 7 are the window of four electrons in four orbitals.
#[test]
fn a_pick_that_is_the_window_is_the_window_job() {
    for (method, extra) in [
        ("SCI", COMPLETE),
        ("CASSCF", ""),
        ("NEVPT2", ""),
        ("CASPT2", ""),
    ] {
        let by_window = run(&job(WATER, method, extra, &window(4, 4)));
        let by_pick = run(&job(WATER, method, extra, &picked(&[6, 4, 7, 5])));
        assert_eq!(
            by_pick.energy.total.to_bits(),
            by_window.energy.total.to_bits(),
            "{method}: {} against the window's {}",
            by_pick.energy.total,
            by_window.energy.total
        );
        let space = &by_pick
            .multireference
            .as_ref()
            .expect("multireference")
            .space;
        assert_eq!(
            space.selection, "picked",
            "the result says how it was chosen"
        );
        assert_eq!((space.electrons, space.orbitals), (4, 4));
        assert_eq!(space.core_orbitals, 3);
        // The rule is part of the identity, so a stored window result is not
        // served for a pick or the reverse.
        assert_ne!(by_pick.run.id, by_window.run.id, "{method}");
    }
}

/// **The list is a set.** Two orders of one pick are one job, and the counts
/// a job states beside the list are accepted when they are the list's.
#[test]
fn the_order_of_a_pick_does_not_matter() {
    let ascending = run(&job(WATER, "SCI", COMPLETE, &picked(&[4, 6])));
    let descending = run(&job(WATER, "SCI", COMPLETE, &picked(&[6, 4])));
    assert_eq!(ascending.run.id, descending.run.id);
    assert_eq!(
        ascending.energy.total.to_bits(),
        descending.energy.total.to_bits()
    );
    let counted = run(&job(
        WATER,
        "SCI",
        COMPLETE,
        r#""active_space":{"selection":"picked","picked_orbitals":[4,6],"electrons":2,"orbitals":2}"#,
    ));
    assert_eq!(counted.run.id, ascending.run.id);
}

/// **Picking every orbital is full CI**, and **no pick goes below it**; picks
/// that differ are different calculations.
#[test]
fn picks_are_bounded_by_full_ci_and_differ_from_each_other() {
    let full = run(&job(WATER, "SCI", COMPLETE, &window(10, 7)))
        .energy
        .total;
    let everything = water_ci(&[1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(everything.to_bits(), full.to_bits());

    let frontier = water_ci(&[5, 6]);
    let picks: [&[u32]; 6] = [
        &[4, 6],
        &[3, 6],
        &[5, 7],
        &[3, 5, 6],
        &[2, 4, 6, 7],
        &[1, 7],
    ];
    let mut energies = vec![frontier];
    for pick in picks {
        let energy = water_ci(pick);
        assert!(
            energy > full - 1e-10,
            "{pick:?}: {energy} is below full CI's {full}"
        );
        energies.push(energy);
    }
    // HOMO−1 with the LUMO is not the frontier pair: a pick that skips an
    // orbital is a calculation the window cannot express.
    for (i, a) in energies.iter().enumerate() {
        for b in &energies[..i] {
            assert!((a - b).abs() > 1e-6, "two picks gave {a} and {b}");
        }
    }
    eprintln!(
        "water/STO-3G CI by pick: frontier {frontier:.8}, others {energies:.8?}, full {full:.8}"
    );
}

/// **Equivalent picks give equal energies.** In N₂/STO-3G orbitals 5 and 6
/// are the degenerate π pair and 8 and 9 the π* pair, in matching order: π
/// with its own π* is one calculation twice, π with the other's π* is another
/// twice, and either π with the σ* above (10) is a third twice.
#[test]
fn symmetry_equivalent_picks_agree() {
    let ci = |orbitals: &[u32]| {
        run(&job(NITROGEN, "SCI", COMPLETE, &picked(orbitals)))
            .energy
            .total
    };
    let (own_a, own_b) = (ci(&[5, 8]), ci(&[6, 9]));
    let (cross_a, cross_b) = (ci(&[6, 8]), ci(&[5, 9]));
    let (sigma_a, sigma_b) = (ci(&[5, 10]), ci(&[6, 10]));
    for (what, a, b) in [
        ("pi with its own pi*", own_a, own_b),
        ("pi with the other pi*", cross_a, cross_b),
        ("pi with sigma*", sigma_a, sigma_b),
    ] {
        assert!((a - b).abs() < 1e-9, "{what}: {a} against {b}");
    }
    // And the three are three calculations.
    assert!((own_a - cross_a).abs() > 1e-3);
    assert!((own_a - sigma_a).abs() > 1e-3);
}

/// **Orbital optimisation can only lower a pick's energy**, and the
/// perturbation theories run from a pick that skips an orbital.
#[test]
fn casscf_from_a_pick_is_at_or_below_its_ci() {
    for pick in [[4_u32, 6], [3, 6]] {
        let fixed = water_ci(&pick);
        let optimised = run(&job(WATER, "CASSCF", "", &picked(&pick)));
        assert!(
            optimised.energy.total <= fixed + 1e-9,
            "{pick:?}: CASSCF {} above the CI {fixed}",
            optimised.energy.total
        );
        let reference = run(&job(WATER, "SCI", COMPLETE, &window(10, 7)))
            .energy
            .total;
        assert!(optimised.energy.total > reference - 1e-10);
    }
    for method in ["NEVPT2", "CASPT2"] {
        let result = run(&job(WATER, method, "", &picked(&[4, 6])));
        let casscf = run(&job(WATER, "CASSCF", "", &picked(&[4, 6])));
        assert!(
            result.energy.total < casscf.energy.total,
            "{method} adds dynamic correlation to its CASSCF state"
        );
    }
}

/// What is not a pick is refused before anything runs, naming the member.
#[test]
fn a_pick_is_refused_by_what_is_wrong_with_it() {
    for (space, needle) in [
        (r#"{"selection":"picked"}"#, "picked needs the orbitals"),
        (
            r#"{"selection":"picked","picked_orbitals":[]}"#,
            "picked needs the orbitals",
        ),
        (
            r#"{"selection":"picked","picked_orbitals":[4,4]}"#,
            "orbital 4 is listed twice",
        ),
        (
            r#"{"selection":"picked","picked_orbitals":[0,5]}"#,
            "orbital numbers start at 1",
        ),
        (
            r#"{"selection":"picked","picked_orbitals":[4,9]}"#,
            "orbital 9 is past the 7 orbitals",
        ),
        (
            r#"{"selection":"picked","picked_orbitals":[6,7]}"#,
            "every picked orbital is empty",
        ),
        (
            r#"{"selection":"picked","picked_orbitals":[4,6],"electrons":4}"#,
            "the picked orbitals mean 2",
        ),
        (
            r#"{"selection":"picked","picked_orbitals":[4,6],"orbitals":3}"#,
            "the picked orbitals mean 2",
        ),
        (
            r#"{"selection":"picked","picked_orbitals":[4,6],"threshold":0.2}"#,
            "a \"picked\" space is its list",
        ),
        (
            r#"{"electrons":2,"orbitals":2,"picked_orbitals":[4,6]}"#,
            "belongs to the \"picked\" selection",
        ),
    ] {
        let document = job(WATER, "CASSCF", "", &format!(r#""active_space":{space}"#));
        let error = refusal(&document);
        assert_eq!(error.code(), "INVALID_INPUT", "{space}: {error}");
        assert!(error.to_string().contains(needle), "{space}: {error}");
    }
}

/// The rule is offered where it was run, and refused elsewhere by name.
#[test]
fn a_pick_is_refused_where_it_was_not_run() {
    let space = picked(&[4, 6]);
    let cases: [(&str, String, &str); 8] = [
        (
            "a derivative",
            job(
                WATER,
                "CASSCF",
                "",
                &format!(r#"{space},"prop":"gradient""#),
            ),
            "task.prop",
        ),
        (
            "an optimization",
            job(
                WATER,
                "CASSCF",
                "",
                &format!(r#"{space},"prop":"optimize""#),
            ),
            "task.prop",
        ),
        (
            "a frozen core",
            job(WATER, "NEVPT2", r#","frozen_core":"conventional""#, &space),
            "method.frozen_core",
        ),
        (
            "a state average",
            job(WATER, "CASSCF", r#","multireference":{"states":2}"#, &space),
            "method.multireference.states",
        ),
        (
            "a factorised route",
            format!(
                r#"{{"mol":{{"geom":"{WATER}"}},"method":{{"method":"CASSCF","basis":"STO-3G"}},"engine":{{"cholesky_threshold":1e-8}},"task":{{{space}}}}}"#
            ),
            "factorised route",
        ),
        (
            "an export",
            job(WATER, "CASSCF", "", &format!(r#"{space},"fcidump":true"#)),
            "task.fcidump",
        ),
        (
            "a resource estimate",
            job(WATER, "RHF", "", &format!(r#"{space},"prop":"resource""#)),
            "method.method",
        ),
        (
            "an open shell",
            format!(
                r#"{{"mol":{{"geom":"O 0 0 0\nH 0 0 0.97","mult":2}},"method":{{"method":"CASSCF","basis":"STO-3G"}},"task":{{{space}}}}}"#
            ),
            "open shell",
        ),
    ];
    for (what, document, needle) in cases {
        let error = refusal(&document);
        assert_eq!(error.code(), "UNSUPPORTED", "{what}: {error}");
        let text = error.to_string();
        assert!(text.contains("picked"), "{what}: {text}");
        assert!(text.contains(needle), "{what}: {text}");
    }
}

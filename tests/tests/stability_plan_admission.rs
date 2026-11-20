//! The plan prices the stability analysis a Hartree-Fock job runs.
//!
//! An ordinary RHF, UHF or ROHF job analyses the stability of the determinant
//! it converged unless told not to, and the SCF driver admits that analysis
//! against the memory budget before its first iteration: the operator of its
//! largest rotation class and the 136 rotation vectors its Davidson solve
//! holds at a restart. The plan once carried none of it. These tests hold the
//! planner to the same figure the driver asks for, written out from electron
//! and function counts counted by hand, for restricted, unrestricted and
//! restricted-open determinants,
//! for a class small enough to be diagonalized outright (at most 48
//! rotations) and one that is searched, with the analysis reporting and with
//! it following, on stored and on direct integrals.
//!
//! The plan is an admission threshold above the run's need, and the tests say
//! by how much. The driver admits the analysis with nothing else held, so the
//! request is the quote alone, and a ceiling one byte under the quote is
//! refused there, by that figure. The plan adds the quote to everything else
//! it prices because the cache path admits the whole plan before anything
//! runs. On these molecules a later stage holds more than the analysis asks
//! for, so the smallest ceiling a direct run completes under is the same
//! with the analysis on and off: it is recorded for each case as measured,
//! and a run left exactly that much of its plan completes and is refused one
//! byte under. The excess is the plan less that figure, more than the whole
//! quote. It is smaller wherever the analysis runs beside storage a job
//! retains, or is itself the largest thing the job asks for, and neither is
//! cheap enough to run here.
//! `qemicore-scf/tests/stability_admission.rs` holds the driver to the quote
//! to the byte, where the analysis is the largest request of the whole SCF,
//! and `tests/plan.rs` holds the algebra for naphthalene.
use qemicore_common::{
    QError,
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::store::{SqliteStore, execute_cached};
use serde_json::json;

const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
const AMMONIA: &str =
    "N 0 0 0.1173\nH 0 0.9377 -0.2737\nH 0.8121 -0.4689 -0.2737\nH -0.8121 -0.4689 -0.2737";
const OH: &str = "O 0.000000 0.000000 0.107851\nH 0.000000 0.000000 -0.862809";
const CH3: &str = "C 0.0 0.0 0.0\nH 1.079 0.0 0.0\nH -0.5395 0.934441 0.0\nH -0.5395 -0.934441 0.0";

/// Rotations a class may have and still be diagonalized outright.
const OUTRIGHT: u64 = 48;

/// One job and the size of its analysis, counted by hand.
struct Case {
    label: &'static str,
    method: &'static str,
    geom: &'static str,
    mult: u32,
    basis: &'static str,
    /// Basis functions, and the spin channels of the reference.
    functions: u64,
    channels: u64,
    /// Rotation parameters of the largest class a default analysis solves.
    rotations: u64,
    /// The identity of the request with the analysis reporting and stored
    /// integrals, as a build from before the plan carried the analysis gave
    /// it.
    id: &'static str,
    /// The smallest ceiling a direct run of the job completes under, as
    /// measured: the same with the analysis on and off, and with stored and
    /// direct integrals. It is set after the SCF, by the stages that report
    /// on the converged determinant, and the analysis is no part of it.
    need: u64,
}

const CASES: [Case; 6] = [
    // Five occupied, eight virtual: 5 x 8 in each of the four classes.
    Case {
        label: "RHF water",
        method: "RHF",
        geom: WATER,
        mult: 1,
        basis: "6-31G",
        functions: 13,
        channels: 1,
        rotations: 40,
        // Re-recorded 2026-11-01: 1f2b8a1 raised the stability solver's default `max_iterations`
        // from 40 to 60, and every canonical request carries it (even with the analysis off), so
        // every identity moved once.
        id: "c389f970",
        need: 1_180_080,
    },
    // Five occupied, ten virtual: 5 x 10.
    Case {
        label: "RHF ammonia",
        method: "RHF",
        geom: AMMONIA,
        mult: 1,
        basis: "6-31G",
        functions: 15,
        channels: 1,
        rotations: 50,
        id: "0e89adfa",
        need: 1_226_640,
    },
    // Five alpha and four beta electrons in six functions. The spin-flip
    // class is the largest: 5 x (6 - 4) + 4 x (6 - 5).
    Case {
        label: "UHF hydroxyl",
        method: "UHF",
        geom: OH,
        mult: 2,
        basis: "STO-3G",
        functions: 6,
        channels: 2,
        rotations: 14,
        id: "5ef95656",
        need: 1_083_296,
    },
    // The same in eleven functions: 5 x 7 + 4 x 6.
    Case {
        label: "UHF hydroxyl",
        method: "UHF",
        geom: OH,
        mult: 2,
        basis: "6-31G",
        functions: 11,
        channels: 2,
        rotations: 59,
        id: "f209a808",
        need: 1_140_816,
    },
    // Shared orbitals: the spin-flip class is the unrestricted one,
    // 5 x 2 + 4 x 1, above the 1 x 4 + 1 x 4 + 1 x 1 of the real class.
    Case {
        label: "ROHF hydroxyl",
        method: "ROHF",
        geom: OH,
        mult: 2,
        basis: "STO-3G",
        functions: 6,
        channels: 2,
        rotations: 14,
        id: "5a62a43d",
        need: 1_083_296,
    },
    // Four closed, one open and ten virtual orbitals: 5 x 11 + 4 x 10, above
    // the 1 x 4 + 10 x 4 + 10 x 1 of the real class.
    Case {
        label: "ROHF methyl",
        method: "ROHF",
        geom: CH3,
        mult: 2,
        basis: "6-31G",
        functions: 15,
        channels: 2,
        rotations: 95,
        id: "b0b8b8e7",
        need: 1_226_640,
    },
];

impl Case {
    /// The analysis quote: eight square matrices of doubles a spin channel
    /// for the operator, and 136 vectors of doubles a rotation.
    fn analysis(&self) -> u64 {
        self.channels * 8 * self.functions * self.functions * 8 + 136 * 8 * self.rotations
    }

    fn job(&self, fock: &str, mode: &str) -> JobSpec {
        JobSpec::from_json(
            &json!({"mol":{"geom":self.geom,"charge":0,"mult":self.mult},
                "method":{"method":self.method,"basis":self.basis},
                "task":{"prop":"energy"},
                "engine":{"fock":fock,"stability":{"mode":mode}}})
            .to_string(),
        )
        .unwrap()
    }
}

fn plan(spec: &JobSpec) -> qemicore_workflow::PlanDocument {
    qemicore_workflow::plan(spec, u64::MAX).unwrap()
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
fn the_plan_adds_the_analysis_the_driver_admits() {
    let mut searched = 0;
    for case in &CASES {
        let bytes = case.analysis();
        searched += u64::from(case.rotations > OUTRIGHT);
        for fock in ["dense", "direct"] {
            let name = format!("{} {} {fock}", case.label, case.basis);
            let off = plan(&case.job(fock, "off"));
            let check = plan(&case.job(fock, "check"));
            let follow = plan(&case.job(fock, "follow"));
            assert_eq!(check.basis.functions as u64, case.functions, "{name}");
            assert_eq!(
                check.memory.required_bytes - off.memory.required_bytes,
                bytes,
                "{name}"
            );
            // Following repeats the real class and holds nothing more.
            assert_eq!(
                follow.memory.required_bytes, check.memory.required_bytes,
                "{name}"
            );
            // The mode is part of what was asked, so of the identity; the
            // quote is not.
            assert_ne!(off.run_id, check.run_id, "{name}");
            assert_ne!(follow.run_id, check.run_id, "{name}");
            // The default is to analyse and report.
            let mut unspoken = case.job(fock, "check");
            unspoken.engine.stability = None;
            assert_eq!(
                plan(&unspoken).memory.required_bytes,
                check.memory.required_bytes,
                "{name}"
            );
        }
        // The request has the identity it had before its plan carried the
        // analysis: the canonical request's hash, in which no planned figure
        // takes part.
        assert_eq!(
            plan(&case.job("dense", "check")).run_id,
            case.id,
            "{}",
            case.label
        );
    }
    // Half of the cases are diagonalized outright and half are searched.
    assert_eq!(searched, 3);

    // Without the spin-flip class an open-shell analysis ends at the classes
    // that rotate each spin among its own orbitals: 5 x 6 + 4 x 7 for the
    // hydroxyl radical in eleven functions.
    let case = &CASES[3];
    let mut collinear = case.job("direct", "check");
    collinear.engine.stability =
        serde_json::from_value(json!({"mode":"check","classes":{"spin_flip":false}})).unwrap();
    assert_eq!(
        plan(&collinear).memory.required_bytes
            - plan(&case.job("direct", "off")).memory.required_bytes,
        2 * 8 * 11 * 11 * 8 + 136 * 8 * 58
    );
}

#[test]
fn a_kohn_sham_reference_is_not_analysed_and_is_priced_at_nothing() {
    // Every probe is the Hartree-Fock kernel, so the drivers decline the
    // analysis when a functional is present, whatever the mode says.
    for (method, mult, charge) in [("RHF", 1, 0), ("UHF", 2, 1)] {
        let job = |mode: &str| {
            JobSpec::from_json(
                &json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74","charge":charge,"mult":mult},
                    "method":{"method":method,"basis":"6-31G","functional":"SVWN"},
                    "task":{"prop":"energy"},
                    "engine":{"fock":"direct","stability":{"mode":mode},
                        "grid":{"radial":20,"angular_degree":11,"prune":false}}})
                .to_string(),
            )
            .unwrap()
        };
        let bytes = plan(&job("off")).memory.required_bytes;
        for mode in ["check", "follow"] {
            assert_eq!(
                plan(&job(mode)).memory.required_bytes,
                bytes,
                "{method}/{mode}"
            );
        }
        let result =
            qemicore_workflow::execute(&Ctx::new().with_memory_limit(bytes), &job("check"))
                .unwrap();
        assert_ne!(result.status, Status::Fail, "{method}: {:?}", result.error);
        assert!(result.diag.stability.is_none(), "{method}");
    }
}

#[test]
fn a_job_with_the_analysis_on_runs_at_its_plan() {
    for case in &CASES {
        for (fock, mode) in [("dense", "check"), ("dense", "follow"), ("direct", "check")] {
            let name = format!("{} {} {fock} {mode}", case.label, case.basis);
            let spec = case.job(fock, mode);
            let planned = plan(&spec);
            let bytes = planned.memory.required_bytes;

            // The cache path admits the whole plan before anything runs: one
            // byte under it nothing is run, and the refusal names the plan.
            let mut store = SqliteStore::in_memory().unwrap();
            let short = Ctx::new().with_memory_limit(bytes - 1);
            match execute_cached(&short, &spec, Some(&mut store)) {
                Err(QError::MemoryExceeded {
                    requested_bytes,
                    available_bytes,
                }) => assert_eq!(
                    (requested_bytes, available_bytes),
                    (bytes, bytes - 1),
                    "{name}"
                ),
                other => panic!("{name}: {other:?}"),
            }
            // At the plan it is admitted, and what is admitted completes.
            let exact = Ctx::new().with_memory_limit(bytes);
            let first = execute_cached(&exact, &spec, Some(&mut store)).unwrap();
            assert_ne!(first.status, Status::Fail, "{name}: {:?}", first.error);
            assert!(!first.run.cached, "{name}");
            assert_eq!(first.run.id, planned.run_id, "{name}");
            let analysed = first.diag.stability.as_ref().expect("analysed");
            assert!(analysed.converged, "{name}");
            // Nothing here is unstable, so following follows nothing.
            assert_eq!(analysed.follows, 0, "{name}");
            // The record says which regime the hand count put the job in.
            assert_eq!(
                analysed.search.as_ref().expect("recorded").exhaustive,
                case.rotations <= OUTRIGHT,
                "{name}"
            );
            assert_eq!(exact.memory().used(), 0, "{name}");
            let hit = execute_cached(&exact, &spec, Some(&mut store)).unwrap();
            assert!(hit.run.cached, "{name}");
            assert_eq!(hit.energy, first.energy, "{name}");
        }
    }
}

#[test]
fn the_analysis_asks_for_its_quote_with_nothing_held_and_the_plan_is_a_threshold() {
    for case in &CASES {
        for fock in ["dense", "direct"] {
            let name = format!("{} {} {fock}", case.label, case.basis);
            let bytes = case.analysis();
            let (on, off) = (case.job(fock, "check"), case.job(fock, "off"));

            // One byte under the quote, the driver refuses the analysis
            // before its first iteration, by the quote: nothing else is held
            // when it asks.
            let short = Ctx::new().with_memory_limit(bytes - 1);
            let refused = qemicore_workflow::execute(&short, &on).unwrap();
            assert_eq!(refusal(&refused), (bytes, bytes - 1), "{name}");
            assert_eq!(short.memory().used(), 0, "{name}");
            // At the quote the analysis is admitted, and the job is refused
            // where the same job without the analysis is refused under that
            // ceiling: a later stage, for a request that is not the quote.
            let exact = Ctx::new().with_memory_limit(bytes);
            let later = refusal(&qemicore_workflow::execute(&exact, &on).unwrap());
            assert_ne!(later.0, bytes, "{name}");
            assert_eq!(
                later,
                refusal(&qemicore_workflow::execute(&exact, &off).unwrap()),
                "{name}"
            );
            assert_eq!(exact.memory().used(), 0, "{name}");

            // The plan adds the quote to that later stage's need, so it
            // exceeds what a direct run needs by more than the whole quote.
            let planned = plan(&on).memory.required_bytes;
            assert_eq!(planned - plan(&off).memory.required_bytes, bytes, "{name}");
            let need = case.need;
            assert!(bytes < need && need < planned - bytes, "{name}");

            // Under a ceiling equal to the plan, a caller holding everything
            // but that need leaves the run exactly enough, with the analysis
            // run and recorded, and the job without the analysis no less.
            let ctx = Ctx::new().with_memory_limit(planned);
            ctx.memory().reserve(planned - need).unwrap();
            let result = qemicore_workflow::execute(&ctx, &on).unwrap();
            assert_ne!(result.status, Status::Fail, "{name}: {:?}", result.error);
            assert!(result.diag.stability.is_some(), "{name}");
            let result = qemicore_workflow::execute(&ctx, &off).unwrap();
            assert_ne!(result.status, Status::Fail, "{name}: {:?}", result.error);
            assert!(result.diag.stability.is_none(), "{name}");
            assert_eq!(ctx.memory().used(), planned - need, "{name}");
            // One byte more, and the stage that set the need refuses a
            // request one byte larger than what is left. It is not the
            // analysis, and the job without the analysis is refused alike.
            ctx.memory().reserve(1).unwrap();
            let refused = refusal(&qemicore_workflow::execute(&ctx, &on).unwrap());
            assert_eq!(refused.1 + 1, refused.0, "{name}");
            assert_ne!(refused.0, bytes, "{name}");
            assert_eq!(
                refused,
                refusal(&qemicore_workflow::execute(&ctx, &off).unwrap()),
                "{name}"
            );
            assert_eq!(ctx.memory().used(), planned - need + 1, "{name}");
            ctx.memory().release(planned - need + 1);
        }
    }
}

/// Water with both bonds stretched 2.7 times: its closed-shell determinant
/// is a saddle point among unrestricted ones.
const STRETCHED: &str = "O 0 0 0\nH 0 2.0439 1.5849\nH 0 -2.0439 1.5849";

fn stretched(fock: &str, mode: &str) -> JobSpec {
    JobSpec::from_json(
        &json!({"mol":{"geom":STRETCHED,"charge":0,"mult":1},
            "method":{"method":"UHF","basis":"STO-3G"},
            "task":{"prop":"energy"},
            "engine":{"fock":fock,"max_iterations":300,"stability":{"mode":mode}}})
        .to_string(),
    )
    .unwrap()
}

#[test]
fn a_followed_instability_runs_at_its_plan() {
    // Five alpha and five beta electrons in seven functions: 5 x 2 + 5 x 2
    // rotations in every class, so each is diagonalized outright. Following
    // repeats the real class from the rotated orbitals and is priced at
    // nothing more.
    let bytes = 2 * 8 * 7 * 7 * 8 + 136 * 8 * 20;
    for fock in ["dense", "direct"] {
        let planned = plan(&stretched(fock, "follow")).memory.required_bytes;
        assert_eq!(
            planned,
            plan(&stretched(fock, "check")).memory.required_bytes,
            "{fock}"
        );
        assert_eq!(
            planned - plan(&stretched(fock, "off")).memory.required_bytes,
            bytes,
            "{fock}"
        );

        // Reporting, the job stops on the saddle and says so.
        let exact = Ctx::new().with_memory_limit(planned);
        let checked = qemicore_workflow::execute(&exact, &stretched(fock, "check")).unwrap();
        assert_ne!(checked.status, Status::Fail, "{fock}: {:?}", checked.error);
        let saddle = checked.diag.stability.as_ref().expect("analysed");
        assert!(
            saddle.lowest_eigenvalue.expect("eigenvalue") < -saddle.threshold,
            "the fixture is not unstable, so following it proves nothing"
        );
        assert_eq!((saddle.lowest_class.as_str(), saddle.follows), ("real", 0));

        // Following, one byte under the plan the cache path runs nothing; at
        // the plan the job is admitted, follows the instability down and
        // completes.
        let spec = stretched(fock, "follow");
        let mut store = SqliteStore::in_memory().unwrap();
        let short = Ctx::new().with_memory_limit(planned - 1);
        match execute_cached(&short, &spec, Some(&mut store)) {
            Err(QError::MemoryExceeded {
                requested_bytes,
                available_bytes,
            }) => assert_eq!(
                (requested_bytes, available_bytes),
                (planned, planned - 1),
                "{fock}"
            ),
            other => panic!("{fock}: {other:?}"),
        }
        let followed = execute_cached(&exact, &spec, Some(&mut store)).unwrap();
        assert_ne!(
            followed.status,
            Status::Fail,
            "{fock}: {:?}",
            followed.error
        );
        assert!(!followed.run.cached, "{fock}");
        let after = followed.diag.stability.as_ref().expect("analysed");
        assert!(after.converged && after.follows > 0, "{fock}: {after:?}");
        assert_ne!(after.lowest_class, "real", "{fock}");
        assert!(
            followed.energy.total < checked.energy.total - 1e-6,
            "{fock}: following gave {:.8}, not below the saddle at {:.8}",
            followed.energy.total,
            checked.energy.total
        );
        assert_eq!(exact.memory().used(), 0, "{fock}");

        // The driver asks for the whole analysis once, before its first
        // iteration, and a followed run asks for no more than that.
        let under = Ctx::new().with_memory_limit(bytes - 1);
        let refused = qemicore_workflow::execute(&under, &spec).unwrap();
        assert_eq!(refusal(&refused), (bytes, bytes - 1), "{fock}");
    }
}

#[test]
fn electrons_that_outnumber_the_functions_are_planned_as_without_the_analysis() {
    // Two electrons of one spin in helium's one function, and six in neon's
    // five. Such a request has no determinant to analyse and no SCF to run:
    // the orthogonalizer refuses it, whatever the analysis is set to. The
    // plan once refused it instead, with the analysis on only, as an
    // overflow of the analysis workspace, which it is not. It is planned as
    // it is with the analysis off, and the refusal is the run's.
    for (label, geom, charge, mult, method, functions) in [
        ("He 2-", "He 0 0 0", -2, 1, "RHF", 1),
        ("Ne -", "Ne 0 0 0", -1, 2, "UHF", 5),
        ("Ne -", "Ne 0 0 0", -1, 2, "ROHF", 5),
    ] {
        for fock in ["dense", "direct"] {
            let job = |mode: &str| {
                JobSpec::from_json(
                    &json!({"mol":{"geom":geom,"charge":charge,"mult":mult},
                        "method":{"method":method,"basis":"STO-3G"},
                        "task":{"prop":"energy"},
                        "engine":{"fock":fock,"stability":{"mode":mode}}})
                    .to_string(),
                )
                .unwrap()
            };
            let off = plan(&job("off"));
            assert_eq!(off.basis.functions, functions, "{label}");
            for mode in ["off", "check", "follow"] {
                let name = format!("{label} {method} {fock} {mode}");
                let planned = qemicore_workflow::plan(&job(mode), u64::MAX)
                    .unwrap_or_else(|error| panic!("{name}: {error:?}"));
                assert_eq!(
                    planned.memory.required_bytes, off.memory.required_bytes,
                    "{name}"
                );
                let result = qemicore_workflow::execute(&Ctx::new(), &job(mode)).unwrap();
                assert_eq!(result.status, Status::Fail, "{name}");
                match result.error.as_ref().expect("refused") {
                    QError::Numeric { operation, .. } => {
                        assert_eq!(operation, "scf/orthogonalize", "{name}");
                    }
                    other => panic!("{name}: {other:?}"),
                }
            }
        }
    }

    // A shell that is exactly full is a determinant with no rotation to
    // make. Its analysis is its operator alone, and that is priced: neon's
    // five occupied orbitals in five functions, eight 5 x 5 matrices.
    let neon = |mode: &str| {
        JobSpec::from_json(
            &json!({"mol":{"geom":"Ne 0 0 0","charge":0,"mult":1},
                "method":{"method":"RHF","basis":"STO-3G"},
                "task":{"prop":"energy"},
                "engine":{"fock":"direct","stability":{"mode":mode}}})
            .to_string(),
        )
        .unwrap()
    };
    let planned = plan(&neon("check")).memory.required_bytes;
    assert_eq!(
        planned - plan(&neon("off")).memory.required_bytes,
        8 * 5 * 5 * 8
    );
    let exact = Ctx::new().with_memory_limit(planned);
    let result = qemicore_workflow::execute(&exact, &neon("check")).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    let analysed = result.diag.stability.as_ref().expect("analysed");
    assert!(analysed.converged && analysed.lowest_eigenvalue.is_none());
    assert!(analysed.search.as_ref().expect("recorded").exhaustive);
    let short = Ctx::new().with_memory_limit(8 * 5 * 5 * 8 - 1);
    let refused = qemicore_workflow::execute(&short, &neon("check")).unwrap();
    assert_eq!(refusal(&refused), (8 * 5 * 5 * 8, 8 * 5 * 5 * 8 - 1));
}

//! The materials terms of a plane-wave budget through the job layer:
//! `cell.budget`.
//!
//! The terms are validated where they live, in
//! `qemicore_resource::materials`. What is held here is the wiring: that a
//! job asking for them gets the term the library computes for its cell and
//! its ladder, to the bit; that an element outside the calibration and an
//! axis too short to extrapolate are named omissions and never zero terms;
//! and that a job without the block keeps its energy and its budget.
//!
//! # The references
//!
//! - **Direct.** `pseudopotential::run` on the cell's elements and atom
//!   count, and `convergence::run` on the cutoff rungs the job's own ladder
//!   recorded.
//! - **The job without the block**: the same energy and ladder to the bit,
//!   and the budget every plane-wave result already carries.
//!
//! Small and unconverged on purpose: two-atom cells at 3 Ha on Γ, and a
//! ladder of H₂ in a 4 Å box whose cutoff axis runs three rungs (3, 4.5 and
//! 6.75 Ha) and whose mesh axis two.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare engine output to the bit and keep one scenario per function"
)]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::cell::PlaneWaveLadderAxis;
use qemicore::common::schema::error_term::TermKind;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::CalcResult;
use qemicore::workflow;
use qemicore::workflow::periodic::plane_wave as door;
use qemicore_resource::materials::{
    convergence::{self, Axis, Form, Run},
    pseudopotential::{self, Request},
};
use serde_json::{Value, json};

const SILICON: &str =
    "Si\n1.0\n0 2.715 2.715\n2.715 0 2.715\n2.715 2.715 0\nSi\n2\nDirect\n0 0 0\n0.25 0.25 0.25\n";
/// H₂ along the body diagonal's axis of a 4 Å cube, bond 0.74 Å.
const HYDROGEN_MOLECULE: &str =
    "H2\n1.0\n4.0 0 0\n0 4.0 0\n0 0 4.0\nH\n2\nDirect\n0.5 0.5 0.4074\n0.5 0.5 0.5926\n";
const SALT: &str = "salt\n1\n2 0 0\n0 2 0\n0 0 2\nNa Cl\n1 1\nDirect\n0 0 0\n.5 .5 .5\n";

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

fn run(document: &Value) -> CalcResult {
    workflow::execute(&Ctx::new(), &spec(document)).expect("a result")
}

fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ran = workflow::execute(&Ctx::new(), &spec).expect_err("refused before the run id exists");
    let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    let canonical = workflow::settings::canonical_spec(&spec).expect_err("no canonical document");
    assert_eq!(ran.to_string(), planned.to_string());
    assert_eq!(ran.to_string(), canonical.to_string());
    ran
}

fn job(geom: &str, cutoff: f64) -> Value {
    json!({
        "mol": {"geom": geom, "format": "poscar"},
        "method": {"method": "PW-DFT", "functional": "PBE"},
        "cell": {"periodic": [true, true, true],
                 "plane_wave": {"cutoff_ha": cutoff, "kmesh": {"divisions": [1, 1, 1]},
                                "allow_low_cutoff": true, "extra_bands": 1}}
    })
}

/// H₂ with a ladder towards 1000 meV/atom: the cutoff axis passes on its
/// second step, the mesh axis on its first.
fn ladder_job() -> Value {
    let mut document = job(HYDROGEN_MOLECULE, 3.0);
    document["task"] = json!({"prop": "energy", "target": "1000 meV/atom"});
    document["cell"]["ladder"] =
        json!({"cutoff_factor": 1.5, "mesh_step": 1, "max_cutoff_rungs": 3, "max_mesh_rungs": 2});
    document
}

/// **The pseudopotential term of a calibrated cell is the library's**, and
/// the job without the block keeps its energy and its budget.
#[test]
fn a_silicon_job_with_the_block_carries_the_calibrated_pseudopotential_term() {
    let plain = job(SILICON, 3.0);
    let mut asked = plain.clone();
    asked["cell"]["budget"] = json!({"pseudopotential_quantile": 0.5});
    let without = run(&plain);
    let with = run(&asked);
    assert!(without.error.is_none() && with.error.is_none());
    assert_ne!(without.run.id, with.run.id);
    assert_eq!(without.energy.total.to_bits(), with.energy.total.to_bits());
    // The budget every plane-wave result carries, unchanged.
    assert!(without.unc.terms.is_empty());
    assert_eq!(
        without.unc.omitted,
        [door::PSEUDOPOTENTIAL_OMISSION, door::CONVERGENCE_OMISSION]
    );
    assert!(without.plane_wave.as_ref().expect("block").budget.is_none());

    let direct = pseudopotential::run(
        &Ctx::new(),
        &Request {
            elements: &["Si"],
            atoms: 2,
            quantile: 0.5,
        },
    )
    .expect("the term");
    // The self-consistency term every budgeted result carries, then the
    // pseudopotential term.
    let [scf, term] = with.unc.terms.as_slice() else {
        panic!("two terms: {:?}", with.unc.terms)
    };
    assert_eq!(scf.kind, TermKind::Numeric);
    assert_eq!(scf.source.as_deref(), Some(door::SCF_TERM_SOURCE));
    assert!(scf.plus < 1e-8);
    assert_eq!(term.kind, TermKind::Pseudopotential);
    assert_eq!(term.plus.to_bits(), direct.term.plus.to_bits());
    assert_eq!(term.minus.to_bits(), direct.term.minus.to_bits());
    assert_eq!(term.source, direct.term.source);
    assert_eq!(with.unc.omitted, [door::CONVERGENCE_OMISSION]);
    let record = with
        .plane_wave
        .as_ref()
        .and_then(|b| b.budget.as_ref())
        .and_then(|b| b.pseudopotential.as_ref())
        .expect("the record");
    assert_eq!(record.per_atom_mev.to_bits(), direct.per_atom.to_bits());
    assert_eq!(
        (record.rank, record.sample, record.atoms),
        (direct.rank, direct.sample, 2)
    );
    assert_eq!(record.elements, ["Si"]);
    assert_eq!(record.quantile, 0.5);
}

/// **On a ladder, the axis with three rungs is extrapolated by the
/// library, the axis with two is named**, an element outside the
/// calibration is named, and the measured differences stay.
#[test]
fn a_ladder_job_extrapolates_its_long_axis_and_names_what_it_cannot_estimate() {
    let plain = ladder_job();
    let mut asked = plain.clone();
    asked["cell"]["budget"] = json!({"extrapolate": "power_law"});
    let without = run(&plain);
    let with = run(&asked);
    assert!(without.error.is_none(), "{:?}", without.error);
    assert!(with.error.is_none(), "{:?}", with.error);
    assert_eq!(without.energy.total.to_bits(), with.energy.total.to_bits());
    let record = with
        .plane_wave
        .as_ref()
        .and_then(|b| b.ladder.as_ref())
        .expect("the ladder");
    assert!(record.reached);
    let axes: Vec<PlaneWaveLadderAxis> = record.rungs.iter().map(|r| r.axis).collect();
    assert_eq!(
        axes,
        [
            PlaneWaveLadderAxis::Base,
            PlaneWaveLadderAxis::Cutoff,
            PlaneWaveLadderAxis::Cutoff,
            PlaneWaveLadderAxis::Kmesh
        ]
    );
    assert_eq!(
        with.plane_wave.as_ref().expect("block").ladder,
        without.plane_wave.as_ref().expect("block").ladder
    );

    // The measured differences, as without the block, then the
    // self-consistency term and the tail.
    assert_eq!(without.unc.terms.len(), 2);
    assert_eq!(with.unc.terms.len(), 4);
    assert_eq!(with.unc.terms[..2], without.unc.terms[..]);
    assert_eq!(with.unc.terms[2].kind, TermKind::Numeric);
    let runs: Vec<Run> = record.rungs[..3]
        .iter()
        .map(|r| Run {
            parameter: r.cutoff_ha,
            energy: r.free_ha,
        })
        .collect();
    let direct =
        convergence::run(&Ctx::new(), Axis::Cutoff, Form::PowerLaw, &runs).expect("the tail");
    let tail = &with.unc.terms[3];
    assert_eq!(tail.kind, TermKind::PlaneWaveCutoff);
    assert_eq!(tail.plus.to_bits(), direct.term.plus.to_bits());
    assert_eq!(tail.minus.to_bits(), direct.term.minus.to_bits());
    assert_eq!(tail.source, direct.term.source);
    let budget = with
        .plane_wave
        .as_ref()
        .and_then(|b| b.budget.as_ref())
        .expect("the record");
    let [fit] = budget.extrapolations.as_slice() else {
        panic!("one extrapolation: {:?}", budget.extrapolations)
    };
    assert_eq!(
        (fit.axis.as_str(), fit.form.as_str()),
        ("cutoff", "power_law")
    );
    assert_eq!(fit.parameters, [3.0, 4.5, 6.75]);
    assert_eq!(fit.limit_ha.to_bits(), direct.limit.to_bits());
    assert_eq!(fit.exponent, direct.exponent);
    assert!(fit.previous_limit_ha.is_none());

    // Hydrogen is outside the calibration: named, with no term.
    assert!(budget.pseudopotential.is_none());
    assert!(
        !with
            .unc
            .terms
            .iter()
            .any(|t| t.kind == TermKind::Pseudopotential)
    );
    assert_eq!(without.unc.omitted, [door::PSEUDOPOTENTIAL_OMISSION]);
    let [named, short] = with.unc.omitted.as_slice() else {
        panic!("two omissions: {:?}", with.unc.omitted)
    };
    assert!(
        named.starts_with("pseudopotential error: no calibrated term") && named.contains("for H")
    );
    assert!(
        named.contains("Si"),
        "the covered elements are named: {named}"
    );
    assert!(
        short.starts_with("kmesh extrapolation: the ladder ran 2 rung(s)"),
        "{short}"
    );
}

/// Refused by name before anything runs: an extrapolation without a ladder,
/// a level outside `(0, 1)` or above what the calibration ranks, an unknown
/// form, a bad exponent, and the block on the other periodic engines.
#[test]
fn a_budget_block_is_refused_where_it_would_be_discarded_or_meaningless() {
    let base = job(SILICON, 3.0);
    let with_budget = |budget: Value| {
        let mut document = base.clone();
        document["cell"]["budget"] = budget;
        document
    };
    for (budget, needle) in [
        (
            json!({"extrapolate": "power_law"}),
            "cell.budget.extrapolate",
        ),
        (
            json!({"pseudopotential_quantile": 1.5}),
            "cell.budget.pseudopotential_quantile",
        ),
        (
            json!({"pseudopotential_quantile": 0.95}),
            "cell.budget.pseudopotential_quantile",
        ),
    ] {
        let error = refused(&with_budget(budget));
        assert!(error.to_string().contains(needle), "{needle}: {error}");
    }
    let mut ladder = ladder_job();
    for (form, needle) in [
        (json!("cubic"), "cell.budget.extrapolate"),
        (
            json!({"fixed_power": -1.0}),
            "cell.budget.extrapolate.fixed_power",
        ),
    ] {
        ladder["cell"]["budget"] = json!({"extrapolate": form});
        let error = refused(&ladder);
        assert!(error.to_string().contains(needle), "{needle}: {error}");
    }
    let ewald = json!({
        "mol": {"geom": SALT, "format": "poscar"},
        "method": {"method": "EWALD", "basis": "none"},
        "cell": {"periodic": [true, true, true], "charges_e": [1.0, -1.0],
                 "ewald": {"screening_length_bohr": 1.0, "real_cutoff_bohr": 6.0,
                           "reciprocal_cutoff_hartree": 12.0, "charge_policy": "require_neutral",
                           "max_real_trials": 1_000_000, "max_reciprocal_trials": 1_000_000},
                 "budget": {}}
    });
    assert!(refused(&ewald).to_string().contains("cell.budget"));
    let gaussian = json!({
        "mol": {"geom": SILICON, "format": "poscar"},
        "method": {"method": "GTO-HF", "basis": "STO-3G"},
        "cell": {"periodic": [true, true, true], "gaussian": {"kmesh": [1, 1, 1]}, "budget": {}}
    });
    assert!(refused(&gaussian).to_string().contains("cell.budget"));
}

/// A silicon downfold job of one bond-centred function: nothing of it runs
/// in the refusals below.
fn downfold_job(interactions: &str, budget: Value) -> Value {
    let mut document = job(SILICON, 3.0);
    document["task"] = json!({"prop": "downfold"});
    document["cell"]["wannier"] = json!({
        "mesh": [1, 1, 1], "bands": 4, "group": [0, 4],
        "trials": [
            {"kind": "gaussian", "centre": [0.125, 0.125, 0.125], "l": 0, "m": 0, "width_bohr": 1.5},
            {"kind": "gaussian", "centre": [-0.375, 0.125, 0.125], "l": 0, "m": 0, "width_bohr": 1.5},
            {"kind": "gaussian", "centre": [0.125, -0.375, 0.125], "l": 0, "m": 0, "width_bohr": 1.5},
            {"kind": "gaussian", "centre": [0.125, 0.125, -0.375], "l": 0, "m": 0, "width_bohr": 1.5}
        ]
    });
    document["cell"]["downfold"] = json!({"interactions": interactions});
    document["cell"]["budget"] = json!({});
    document["cell"]["budget"]["downfolding"] = budget;
    document
}

/// **The downfolding block is refused by name where it cannot run**: on a
/// job that is not a downfold, with no interaction to give `U`, with a
/// solver it does not know, a cluster it cannot build, members the solver
/// does not read, and a sector above the solver's ceiling. It is advertised
/// with its rules and priced in the plan.
#[test]
fn the_downfolding_block_is_refused_by_name_and_advertised() {
    let ed = json!({"solver": "ed", "lattice": "chain", "lx": 4, "boundary": "periodic",
                    "filling": [2, 2]});
    let mut energy = job(SILICON, 3.0);
    energy["cell"]["budget"] = json!({"downfolding": ed.clone()});
    for (document, needle, code) in [
        (energy, "cell.budget.downfolding", "INVALID_INPUT"),
        (
            downfold_job("none", ed.clone()),
            "cell.budget.downfolding",
            "INVALID_INPUT",
        ),
        (
            downfold_job("bare", json!({"solver": "qmc"})),
            "cell.budget.downfolding.solver",
            "INVALID_INPUT",
        ),
        (
            downfold_job("bare", json!({"solver": "ed", "lattice": "chain", "lx": 4})),
            "cell.budget.downfolding.filling",
            "INVALID_INPUT",
        ),
        (
            downfold_job(
                "bare",
                json!({"solver": "ed", "lattice": "chain", "lx": 4, "filling": [2, 2], "bath_sites": 3}),
            ),
            "cell.budget.downfolding.bath_sites",
            "INVALID_INPUT",
        ),
        (
            downfold_job(
                "bare",
                json!({"solver": "ed", "lattice": "rectangle", "lx": 2, "filling": [2, 2]}),
            ),
            "cell.budget.downfolding.ly",
            "INVALID_INPUT",
        ),
        (
            downfold_job(
                "bare",
                json!({"solver": "ed", "lattice": "chain", "lx": 4, "filling": [5, 2]}),
            ),
            "cell.budget.downfolding.filling",
            "INVALID_INPUT",
        ),
        (
            downfold_job(
                "bare",
                json!({"solver": "ed", "lattice": "chain", "lx": 2, "boundary": "periodic",
                       "filling": [1, 1]}),
            ),
            "cell.budget.downfolding",
            "INVALID_INPUT",
        ),
        (
            downfold_job("bare", json!({"solver": "dmft_bethe", "lattice": "chain"})),
            "cell.budget.downfolding.lattice",
            "INVALID_INPUT",
        ),
        (
            downfold_job("bare", json!({"solver": "dmft_bethe", "bath_sites": 6})),
            "cell.budget.downfolding.bath_sites",
            "INVALID_INPUT",
        ),
        (
            downfold_job(
                "bare",
                json!({"solver": "dmft_bethe", "combination": "worst_case"}),
            ),
            "cell.budget.downfolding.combination",
            "INVALID_INPUT",
        ),
        (
            downfold_job(
                "bare",
                json!({"solver": "ed", "lattice": "chain", "lx": 16, "filling": [8, 8]}),
            ),
            "exact diagonalisation in a sector of",
            "UNSUPPORTED",
        ),
        // The Kanamori cluster: its sector is required, the one-band
        // members are refused on it and its own on the others, and the
        // solver's ceilings are met at the door with the four functions.
        (
            downfold_job("bare", json!({"solver": "kanamori"})),
            "cell.budget.downfolding.filling",
            "INVALID_INPUT",
        ),
        (
            downfold_job(
                "bare",
                json!({"solver": "kanamori", "lattice": "chain", "filling": [4, 4]}),
            ),
            "cell.budget.downfolding.lattice",
            "INVALID_INPUT",
        ),
        (
            downfold_job(
                "bare",
                json!({"solver": "kanamori", "cells": 0, "filling": [4, 4]}),
            ),
            "cell.budget.downfolding.cells",
            "INVALID_INPUT",
        ),
        (
            downfold_job(
                "bare",
                json!({"solver": "kanamori", "form": "spin_flip", "filling": [4, 4]}),
            ),
            "cell.budget.downfolding.form",
            "INVALID_INPUT",
        ),
        (
            downfold_job(
                "bare",
                json!({"solver": "ed", "lattice": "chain", "lx": 4, "filling": [2, 2], "cells": 2}),
            ),
            "cell.budget.downfolding.cells",
            "INVALID_INPUT",
        ),
        (
            downfold_job("bare", json!({"solver": "dmft_bethe", "form": "full"})),
            "cell.budget.downfolding.form",
            "INVALID_INPUT",
        ),
        (
            downfold_job("bare", json!({"solver": "kanamori", "filling": [5, 4]})),
            "cell.budget.downfolding.filling",
            "INVALID_INPUT",
        ),
        (
            downfold_job(
                "bare",
                json!({"solver": "kanamori", "cells": 5, "filling": [4, 4]}),
            ),
            "20 orbitals",
            "UNSUPPORTED",
        ),
        (
            downfold_job(
                "bare",
                json!({"solver": "kanamori", "cells": 3, "filling": [6, 6]}),
            ),
            "Kanamori cluster in a sector of 853776 states",
            "UNSUPPORTED",
        ),
        (
            {
                let mut document =
                    downfold_job("bare", json!({"solver": "kanamori", "filling": [4, 4]}));
                document["cell"]["downfold"]["exchange"] = json!(false);
                document
            },
            "cell.downfold.exchange = false",
            "INVALID_INPUT",
        ),
    ] {
        let error = refused(&document);
        assert_eq!(error.code(), code, "{needle}: {error}");
        assert!(error.to_string().contains(needle), "{needle}: {error}");
    }

    // Priced: the solver's workspace is added to the plan.
    let plan = |budget: Value| {
        let mut document = downfold_job("bare", budget);
        document["cell"]
            .as_object_mut()
            .expect("the cell")
            .remove("budget");
        let without = workflow::plan(&spec(&document), u64::MAX).expect("a plan");
        document["cell"]["budget"] = json!({});
        let empty = workflow::plan(&spec(&document), u64::MAX).expect("a plan");
        (without, empty)
    };
    let (without, empty) = plan(ed.clone());
    let with = workflow::plan(&spec(&downfold_job("bare", ed)), u64::MAX).expect("a plan");
    assert_eq!(without.memory.required_bytes, empty.memory.required_bytes);
    assert!(with.memory.required_bytes > without.memory.required_bytes);
    assert_ne!(with.run_id, without.run_id);
    // A Kanamori cluster of two cells of the four functions at half filling
    // is 4900 states: its Lanczos workspace is priced, and more cells cost
    // more. Its defaults are not written into the canonical document.
    let kanamori = |cells: u32| {
        let block = json!({"solver": "kanamori", "cells": cells, "filling": [4, 4]});
        workflow::plan(&spec(&downfold_job("bare", block)), u64::MAX).expect("a plan")
    };
    let one = kanamori(1);
    assert!(one.memory.required_bytes > without.memory.required_bytes);
    assert!(kanamori(2).memory.required_bytes > one.memory.required_bytes);
    let canonical = workflow::settings::canonical_spec(&spec(&downfold_job(
        "bare",
        json!({"solver": "kanamori", "filling": [4, 4]}),
    )))
    .expect("canonical");
    let written = serde_json::to_value(
        canonical
            .cell
            .as_ref()
            .and_then(|c| c.budget.as_ref())
            .and_then(|b| b.downfolding.as_ref())
            .expect("the block"),
    )
    .expect("JSON");
    assert_eq!(written, json!({"solver": "kanamori", "filling": [4, 4]}));

    let document = workflow::capabilities_document().expect("capabilities");
    let section = &document["periodic"]["plane_wave"]["budget"]["downfolding"];
    assert_eq!(section["solvers"], json!(["ed", "dmft_bethe", "kanamori"]));
    assert_eq!(
        section["kanamori"]["forms"],
        json!(["full", "density_density"])
    );
    assert!(
        section["kanamori"]["engine_call"]
            .as_str()
            .is_some_and(|s| s.contains("run_kanamori")),
        "{section}"
    );
    assert_eq!(
        section["delta_u"]["terms"],
        json!([
            "screening.bands",
            "screening.cutoff",
            "screening.head",
            "interaction.mesh_convergence"
        ])
    );
    assert_eq!(
        section["delta_t"]["terms"],
        json!(["hubbard.dropped_hopping.max", "hamiltonian.boundary"])
    );
}

//! The options of quantum defect embedding through the job layer
//! (`task.prop = "qdet"` on a plane-wave cell; **research track**):
//! `cell.qdet.double_counting = "exact_g0w0"`, `cell.qdet.head =
//! "screened"` and `cell.qdet.spin_flips`.
//!
//! - **The library, to the bit.** A job with the three options is
//!   [`qemicore_embed::qdet_pw::run_with`] with the same
//!   [`qemicore_embed::qdet_pw::Options`], on the library's own model: one
//!   H₂ molecule per cubic cell, a 2×2×1 supercell with one hydrogen
//!   replaced by helium at charge +1, a (2e, 2o) active space.
//! - **What the result says.** The quasiparticles of the exact double
//!   counting with their weights and the nearest pole, the dielectric
//!   tensor of the screened head with `ξ` and `ξ_ε`, and the triplet sector
//!   with its `⟨S²⟩`, in the document and the report.
//! - **Identity.** A job that names none of the members is the document it
//!   was; a default spelled out is the member left out; each option is
//!   another job.
//! - **Refusals**, by field: the exact double counting without the
//!   constrained-RPA interaction, a screened head with the bare
//!   interaction, unknown spellings — from the run, the plan and the
//!   canonical document — and more spin flips than the active space the run
//!   finds can hold, from the run.
//!
//! Nothing here validates the method: no real defect and no published QDET
//! number is reproduced. This is the only job path that runs QDET (the
//! plane-wave route); the dense-integral `qemicore_embed::qdet` has no job
//! path.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare method output to the bit and keep one scenario per function"
)]

use std::sync::OnceLock;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::quantum_solvers::{PlaneWaveQdet, QdetSolved};
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_embed::qdet::{DoubleCounting, Solved};
use qemicore_embed::qdet_pw::{
    self, Defect, DefectKind, DefectQdet, Head, Options, Settings as QdetSettings, Step,
};
use qemicore_pbc::poscar;
use serde_json::{Value, json};

/// Bohr in Ångström: a POSCAR scale line that lets the vectors be in Bohr.
const SCALE: &str = "0.529177210903";

/// Lattice constant of the H₂ crystal, Bohr.
const A: f64 = 5.5;

/// One H₂ molecule, 1.4 Bohr along x, in a cubic cell: the library test's.
fn hydrogen_crystal() -> String {
    let h = 0.7 / A;
    format!(
        "H2\n{SCALE}\n{A} 0 0\n0 {A} 0\n0 0 {A}\nH\n2\nDirect\n{} 0.5 0.5\n{} 0.5 0.5\n",
        0.5 - h,
        0.5 + h
    )
}

/// The defect job of `quantum_solver_jobs`, with `extra` members written
/// into `cell.qdet`.
fn job(extra: &Value) -> JobSpec {
    let mut document = json!({
        "mol": {"geom": hydrogen_crystal(), "format": "poscar"},
        "method": {"method": "PW-DFT", "functional": "PBE"},
        "cell": {
            "periodic": [true, true, true],
            "plane_wave": {"cutoff_ha": 3.0, "kmesh": {"divisions": [1, 1, 1]},
                           "allow_low_cutoff": true, "extra_bands": 6,
                           "energy_tolerance_ha": 1e-7, "density_tolerance": 1e-5},
            "qdet": {"defect": {"kind": "substitution", "substituent": 2, "site": 0,
                                "supercell": [2, 2, 1], "charge": 1},
                     "radius_bohr": 2.5, "threshold": 0.4}
        },
        "task": {"prop": "qdet"}
    });
    for (key, value) in extra.as_object().expect("members") {
        document["cell"]["qdet"][key] = value.clone();
    }
    JobSpec::from_json(&document.to_string()).expect("a job")
}

fn run(spec: &JobSpec) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), spec).unwrap_or_else(|e| panic!("refused: {e}"));
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    result
}

fn defect_block(result: &CalcResult) -> &PlaneWaveQdet {
    result
        .plane_wave
        .as_ref()
        .and_then(|block| block.qdet.as_deref())
        .expect("the defect block")
}

fn id(spec: &JobSpec) -> String {
    workflow::plan(spec, u64::MAX).expect("plan").run_id
}

fn canonical(spec: &JobSpec) -> Value {
    serde_json::to_value(workflow::settings::canonical_spec(spec).expect("canonical"))
        .expect("json")
}

/// The library pipeline on the same model with `options`.
fn library(options: &Options) -> DefectQdet {
    let ctx = Ctx::new();
    let primitive = poscar::parse(&ctx, &hydrogen_crystal(), [true; 3]).expect("a crystal");
    let mut settings = QdetSettings::new(3.0);
    settings.scf.allow_low_cutoff = true;
    settings.scf.extra_bands = 6;
    settings.scf.energy_tolerance = 1e-7;
    settings.scf.density_tolerance = 1e-5;
    settings.radius = 2.5;
    settings.threshold = 0.4;
    let defect = Defect {
        kind: DefectKind::Substitution { z: 2 },
        site: 0,
        supercell: [2, 2, 1],
        charge: 1,
    };
    qdet_pw::run_with(
        &ctx,
        &primitive,
        &defect,
        &Pbe,
        &settings,
        options,
        Step::Exact,
    )
    .expect("library")
}

/// The job with none of the options, run once.
fn plain() -> &'static CalcResult {
    static RESULT: OnceLock<CalcResult> = OnceLock::new();
    RESULT.get_or_init(|| run(&job(&json!({}))))
}

/// A solved Hamiltonian of the job against the library's, to the bit:
/// the `S_z = 0` states and every flipped sector.
fn same_states(job: &QdetSolved, library: &Solved) {
    assert_eq!(job.states.len(), library.states.len());
    for (a, b) in job.states.iter().zip(&library.states) {
        assert_eq!(a.energy_ha.to_bits(), b.energy.to_bits());
        assert_eq!(a.excitation_ha.to_bits(), b.excitation.to_bits());
        assert_eq!(a.spin_squared.to_bits(), b.spin_squared.to_bits());
        assert_eq!(a.multiplicity, b.multiplicity);
    }
    assert_eq!(job.spin_sectors.len(), library.spin_sectors.len());
    for (a, b) in job.spin_sectors.iter().zip(&library.spin_sectors) {
        assert_eq!((a.alpha, a.beta), (b.alpha, b.beta));
        assert_eq!(a.states.len(), b.states.len());
        for (x, y) in a.states.iter().zip(&b.states) {
            assert_eq!(x.energy_ha.to_bits(), y.energy.to_bits());
            assert_eq!(x.excitation_ha.to_bits(), y.excitation.to_bits());
            assert_eq!(x.spin_squared.to_bits(), y.spin_squared.to_bits());
            assert_eq!(x.multiplicity, y.multiplicity);
        }
    }
}

/// **A job with the three options is `qdet_pw::run_with` with the same
/// options, to the bit**, and the result carries what each was made of.
#[test]
fn a_defect_job_with_the_options_is_the_library_pipeline_to_the_bit() {
    let options = Options {
        double_counting: DoubleCounting::ExactG0W0,
        head: Head::Screened,
        spin_flips: 1,
    };
    let direct = library(&options);
    let result = run(&job(&json!({
        "double_counting": "exact_g0w0", "head": "screened", "spin_flips": 1
    })));
    let qdet = defect_block(&result);
    assert_eq!(
        qdet.library,
        "qemicore_embed::qdet_pw::{supercell, from_ground_with}"
    );
    assert_eq!(qdet.active, direct.active);
    assert_eq!(
        qdet.total_energy_ha.to_bits(),
        direct.total_energy.to_bits()
    );
    let screened = qdet.screened.as_ref().expect("the screened states");
    let library_screened = direct.screened.as_ref().expect("screened");
    same_states(&qdet.bare, &direct.bare);
    same_states(screened, library_screened);

    // The exact double counting: on the screened Hamiltonian only.
    assert!(qdet.bare.double_counting.is_none() && qdet.bare.exact.is_none());
    assert_eq!(screened.double_counting.as_deref(), Some("exact_g0w0"));
    let exact = screened.exact.as_ref().expect("the exact double counting");
    let parts = library_screened.exact.as_ref().expect("library parts");
    assert_eq!(exact.quasiparticles.len(), qdet.active.len());
    for (a, b) in exact.quasiparticles.iter().zip(&parts.quasiparticles) {
        assert_eq!(a.orbital, b.orbital);
        assert_eq!(a.reference_ha.to_bits(), b.reference.to_bits());
        assert_eq!(a.exchange_ha.to_bits(), b.exchange.to_bits());
        assert_eq!(a.potential_ha.to_bits(), b.potential.to_bits());
        assert_eq!(a.correlation_ha.to_bits(), b.correlation.to_bits());
        assert_eq!(a.energy_ha.to_bits(), b.energy.to_bits());
        assert_eq!(a.weight.to_bits(), b.renormalisation.to_bits());
        assert!(a.weight > 0.0 && a.weight <= 1.0);
    }
    assert_eq!(
        exact.smallest_weight.to_bits(),
        parts.smallest_weight().to_bits()
    );
    assert_eq!(
        exact.pole_distance_ha.map(f64::to_bits),
        parts.pole_distance.map(f64::to_bits)
    );
    assert!(exact.pole_distance_ha.is_some_and(|d| d > 0.0));
    assert_eq!(exact.transitions, parts.transitions);
    assert_eq!(
        exact.lowest_excitation_ha.to_bits(),
        parts.lowest_excitation.to_bits()
    );
    assert_eq!(
        exact.hartree_fock_difference_ha.to_bits(),
        parts.hartree_fock_difference.to_bits()
    );
    for (rows, matrix) in [
        (&exact.potential_ha, &parts.potential),
        (&exact.hartree_ha, &parts.hartree),
        (&exact.exchange_ha, &parts.exchange),
        (&exact.correlation_ha, &parts.correlation),
    ] {
        for (p, row) in rows.iter().enumerate() {
            for (q, value) in row.iter().enumerate() {
                assert_eq!(value.to_bits(), matrix.get(p, q).to_bits());
            }
        }
    }

    // The screened head.
    let head = qdet.head.as_ref().expect("the screened head");
    let limit = direct.head.as_ref().expect("library head");
    assert_eq!(head.tensor, limit.tensor);
    assert_eq!(head.without_local_fields, limit.without_local_fields);
    assert_eq!(head.principal, limit.principal);
    assert_eq!(head.xi_ha.to_bits(), limit.bare.to_bits());
    assert_eq!(head.xi_screened_ha.to_bits(), limit.screened.to_bits());
    assert_eq!(head.cutoff_ha.to_bits(), limit.cutoff.to_bits());
    assert_eq!(head.transitions, limit.transitions);
    // A dielectric that screens lowers the Madelung term.
    assert!(head.xi_screened_ha < head.xi_ha);

    // The spin sector: the triplet alone, at the energy it has in S_z = 0.
    for solved in [&qdet.bare, screened] {
        let sector = solved.spin_sectors.first().expect("the S_z = 1 sector");
        assert_eq!((sector.alpha, sector.beta), (2, 0));
        let triplet = &sector.states[0];
        assert_eq!(triplet.multiplicity, Some(3));
        assert!((triplet.spin_squared - 2.0).abs() < 1e-8);
        assert!((triplet.energy_ha - solved.states[1].energy_ha).abs() < 1e-9);
        assert!((triplet.excitation_ha - solved.states[1].excitation_ha).abs() < 1e-9);
    }

    let report = qemicore::common::report::markdown::render(&result).expect("report");
    for words in [
        "exact double counting at the G₀W₀ level",
        "Screened head",
        "sector (Nα, Nβ) = (`2`, `0`)",
    ] {
        assert!(report.contains(words), "{words}: {report}");
    }
    // The document a job without the options writes carries none of it.
    let plain = plain();
    let block = defect_block(plain);
    assert_eq!(
        block.library,
        "qemicore_embed::qdet_pw::{supercell, from_ground}"
    );
    let document = serde_json::to_value(block).expect("json");
    assert!(document.get("head").is_none());
    for solved in ["bare", "screened"] {
        for key in ["double_counting", "exact", "spin_sectors"] {
            assert!(document[solved].get(key).is_none(), "{solved}.{key}");
        }
    }
    // Each option changes what it says it changes: the exact double
    // counting moves the screened excitation energies, and neither it nor
    // the head moves the bare ones.
    let before = block.screened.as_ref().expect("screened");
    assert_ne!(
        before.states[1].excitation_ha,
        screened.states[1].excitation_ha
    );
    for (a, b) in block.bare.states.iter().zip(&qdet.bare.states) {
        assert_eq!(a.energy_ha.to_bits(), b.energy_ha.to_bits());
    }
}

/// **Each option alone is the library with that option**, and neither
/// moves the bare `S_z = 0` states of the plain job.
#[test]
fn each_option_alone_is_the_library_with_that_option() {
    let plain = defect_block(plain());
    for (members, options) in [
        (
            json!({"head": "Screened"}),
            Options {
                head: Head::Screened,
                ..Options::default()
            },
        ),
        (
            json!({"spin_flips": 1}),
            Options {
                spin_flips: 1,
                ..Options::default()
            },
        ),
    ] {
        let direct = library(&options);
        let result = run(&job(&members));
        let qdet = defect_block(&result);
        let screened = qdet.screened.as_ref().expect("screened");
        same_states(&qdet.bare, &direct.bare);
        same_states(screened, direct.screened.as_ref().expect("screened"));
        for (a, b) in qdet.bare.states.iter().zip(&plain.bare.states) {
            assert_eq!(a.energy_ha.to_bits(), b.energy_ha.to_bits(), "{members}");
        }
        assert_eq!(qdet.head.is_some(), options.head == Head::Screened);
        assert_eq!(qdet.bare.spin_sectors.len(), options.spin_flips);
        assert_eq!(screened.spin_sectors.len(), options.spin_flips);
        assert!(screened.exact.is_none() && screened.double_counting.is_none());
        let before = plain.screened.as_ref().expect("screened");
        if options.head == Head::Screened {
            // With the Hartree–Fock double counting the head reaches the
            // excitation energies.
            assert_ne!(
                before.states[1].excitation_ha,
                screened.states[1].excitation_ha
            );
        } else {
            // The flipped sectors are solved beside the S_z = 0 one.
            for (a, b) in screened.states.iter().zip(&before.states) {
                assert_eq!(a.energy_ha.to_bits(), b.energy_ha.to_bits());
            }
        }
    }
}

/// **Identity.** A job that names none of the members has the canonical
/// document it had; a default spelled out is the member left out; each
/// option is another job, written back.
#[test]
fn an_absent_member_keeps_the_identity_and_each_option_is_another_job() {
    let plain = job(&json!({}));
    let written = &canonical(&plain)["cell"]["qdet"];
    for member in ["double_counting", "head", "spin_flips"] {
        assert!(written.get(member).is_none(), "{member}");
    }
    assert_eq!(
        id(&plain),
        id(&job(&json!({
            "double_counting": "hartree_fock", "head": "bare", "spin_flips": 0
        })))
    );
    let options = [
        json!({"double_counting": "exact_g0w0"}),
        json!({"head": "screened"}),
        json!({"spin_flips": 1}),
    ];
    let mut ids = vec![id(&plain)];
    for members in &options {
        let spec = job(members);
        let written = &canonical(&spec)["cell"]["qdet"];
        for (key, value) in members.as_object().expect("members") {
            assert_eq!(&written[key], value);
        }
        ids.push(id(&spec));
    }
    for (i, a) in ids.iter().enumerate() {
        for b in &ids[i + 1..] {
            assert_ne!(a, b);
        }
    }
    // Spellings are folded to one document.
    assert_eq!(id(&job(&json!({"double_counting": "Exact_G0W0"}))), ids[1]);
}

/// **Refusals**, by field: before anything runs for what needs no ground
/// state, and from the run for the one that needs the active space.
#[test]
fn what_the_options_cannot_be_combined_with_is_refused_by_field() {
    for (members, field, words) in [
        (
            json!({"double_counting": "exact_g0w0", "screening": "rpa"}),
            "cell.qdet.double_counting",
            "constrained-RPA",
        ),
        (
            json!({"double_counting": "exact_g0w0", "screening": "bare"}),
            "cell.qdet.double_counting",
            "constrained-RPA",
        ),
        (
            json!({"head": "screened", "screening": "bare"}),
            "cell.qdet.head",
            "screened interaction",
        ),
        (
            json!({"double_counting": "gw"}),
            "cell.qdet.double_counting",
            "hartree_fock",
        ),
        (json!({"head": "wings"}), "cell.qdet.head", "screened"),
    ] {
        let spec = job(&members);
        let ran = workflow::execute(&Ctx::new(), &spec).expect_err("refused");
        let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
        let document =
            workflow::settings::canonical_spec(&spec).expect_err("no canonical document");
        for error in [&ran, &planned, &document] {
            let message = error.to_string();
            assert!(
                matches!(error, QError::InvalidInput { .. })
                    && message.contains(field)
                    && message.contains(words),
                "{members}: {message}"
            );
        }
    }
    // More flips than the (2e, 2o) space can hold: only the run finds the
    // active space, and its refusal names the member.
    let spec = job(&json!({"spin_flips": 2}));
    workflow::plan(&spec, u64::MAX).expect("the plan cannot know the active space");
    let error = match workflow::execute(&Ctx::new(), &spec) {
        Err(error) => error,
        Ok(result) => result.error.expect("refused"),
    };
    let message = error.to_string();
    assert!(
        message.contains("cell.qdet.spin_flips") && message.contains("at most 1"),
        "{message}"
    );
    // The members belong to the defect job: on another property the whole
    // block is refused, as before.
    let mut elsewhere = job(&json!({"spin_flips": 1}));
    elsewhere.task.prop = "energy".into();
    let error = workflow::execute(&Ctx::new(), &elsewhere).expect_err("refused");
    assert!(error.to_string().contains("cell.qdet"), "{error}");
}

//! Phonons of a plane-wave ground state through the job layer:
//! `task.prop = "phonons"` on a `PW-DFT` cell job, driving
//! `qemicore_opt::phonons` with the plane-wave engine.
//!
//! The method is validated where it lives, on analytic lattice-dynamics
//! models. What is held here is the wiring and the physics the wiring must
//! not break:
//!
//! - **Translation invariance.** A crystal displaced rigidly does not change
//!   its energy, so three modes at the zone centre vanish. With the sum rule
//!   left unimposed, the three acoustic eigenvalues of `D(Γ)` are bounded by
//!   the defect the result reports: the rows of the force-constant matrix sum
//!   to at most that defect, so the rigid translations are eigenvectors of
//!   `D(Γ)` to within `3·N·defect/m_min`, and their eigenvalues are no larger.
//! - **Direct.** The same closure the job builds — the displaced supercell
//!   from the request, a ground state started from the previous one, the free
//!   energy and the forces — handed to `phonons::run` here: the job's numbers
//!   to the bit.
//!
//! The cell is the plane-wave tests' diamond silicon at a 3 Ha cutoff on the
//! Γ point, in a 1×1×1 supercell: twelve displaced ground states of two
//! atoms, the cheapest honest case. Everything outside the zone centre is a
//! Fourier interpolation of force constants that do not decay inside such a
//! cell, and the results say so; nothing here compares those frequencies
//! with experiment.

use std::cell::RefCell;
use std::sync::OnceLock;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::cell::PhononResult;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::common::units::{Energy, Length};
use qemicore::workflow;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_opt::phonons::{self, Request, Sample};
use qemicore_pbc::{Crystal, Lattice, Site, poscar};
use qemicore_pw::forces;
use qemicore_pw::scf::{self, Ground, Settings, Symmetry};
use serde_json::{Value, json};

/// Diamond-structure silicon, a = 5.43 Å, in the fcc primitive setting.
const SILICON: &str =
    "Si\n1.0\n0 2.715 2.715\n2.715 0 2.715\n2.715 2.715 0\nSi\n2\nDirect\n0 0 0\n0.25 0.25 0.25\n";

/// Electron masses per unified atomic mass unit (CODATA 2018), for the
/// eigenvalue bound only.
const ELECTRON_MASSES_PER_DALTON: f64 = 1_822.888_486_209;

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

fn job(kmesh: [u32; 3], phonons: &Value) -> Value {
    json!({
        "mol": {"geom": SILICON, "format": "poscar"},
        "method": {"method": "PW-DFT", "functional": "PBE"},
        "task": {"prop": "phonons"},
        "cell": {
            "periodic": [true, true, true],
            "plane_wave": {
                "cutoff_ha": 3.0,
                "kmesh": {"divisions": kmesh},
                "allow_low_cutoff": true,
                "extra_bands": 1
            },
            "phonons": phonons
        }
    })
}

fn gamma_job(acoustic_sum_rule: bool) -> Value {
    job(
        [1, 1, 1],
        &json!({
            "supercell": [1, 1, 1],
            "mesh": [2, 2, 2],
            "broadening_ha": 2e-4,
            "acoustic_sum_rule": acoustic_sum_rule,
            "path": {"vertices": [{"label": "G", "q": [0, 0, 0]}, {"label": "X", "q": [0.5, 0, 0.5]}], "intervals": 4}
        }),
    )
}

fn run(document: &Value) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), &spec(document)).expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
    result
}

/// The silicon phonon job with the sum rule imposed, run once.
fn corrected() -> &'static CalcResult {
    static RESULT: OnceLock<CalcResult> = OnceLock::new();
    RESULT.get_or_init(|| {
        let start = std::time::Instant::now();
        let result = run(&gamma_job(true));
        println!("silicon phonon job: {:?}", start.elapsed());
        result
    })
}

fn phonon_block(result: &CalcResult) -> &PhononResult {
    result
        .plane_wave
        .as_ref()
        .and_then(|b| b.phonons.as_ref())
        .expect("the phonon block")
}

/// **Three acoustic modes vanish at Γ to the reported sum-rule defect.**
/// Without the projection, the three smallest `|ω²|` are bounded by
/// `3·N·defect/m_min`; with it, by the residual the result reports.
#[test]
fn three_acoustic_modes_vanish_at_the_zone_centre_to_the_reported_defect() {
    let bound = |block: &PhononResult, defect: f64| {
        let m_min = block.masses_u.iter().copied().fold(f64::INFINITY, f64::min)
            * ELECTRON_MASSES_PER_DALTON;
        3.0 * block.masses_u.len() as f64 * defect / m_min
    };
    let raw = run(&gamma_job(false));
    let block = phonon_block(&raw);
    let fc = &block.force_constants;
    assert!(!fc.acoustic_sum_corrected);
    assert_eq!(fc.acoustic_sum_correction.to_bits(), 0.0_f64.to_bits());
    let mut squares: Vec<f64> = block.gamma.frequencies_ha.iter().map(|w| w * w).collect();
    squares.sort_by(f64::total_cmp);
    let largest = squares.last().copied().unwrap_or(0.0);
    let limit = bound(block, fc.acoustic_sum_defect) + 1e-12 * largest;
    println!(
        "uncorrected: defect {:.3e} Eh/bohr², acoustic ω² {:?}, bound {limit:.3e}, optical ω {:?} cm⁻¹",
        fc.acoustic_sum_defect,
        &squares[..3],
        &block.gamma.wavenumbers_cm1[3..]
    );
    assert_eq!(block.gamma.frequencies_ha.len(), 6);
    assert!(block.gamma.exact, "Γ is commensurate with every supercell");
    for square in &squares[..3] {
        assert!(*square <= limit, "{square:e} > {limit:e}");
    }
    // The optical modes do not vanish: the bound is not vacuous.
    assert!(squares[3] > 100.0 * limit, "{squares:?}");

    let block = phonon_block(corrected());
    let fc = &block.force_constants;
    assert!(fc.acoustic_sum_corrected);
    // The projection changed the force constants by about the defect it
    // removed, and the defect measured before it is the uncorrected job's.
    assert_eq!(
        fc.acoustic_sum_defect.to_bits(),
        phonon_block(&raw)
            .force_constants
            .acoustic_sum_defect
            .to_bits()
    );
    let mut squares: Vec<f64> = block.gamma.frequencies_ha.iter().map(|w| w * w).collect();
    squares.sort_by(f64::total_cmp);
    let limit = bound(block, fc.acoustic_sum_residual.max(f64::EPSILON)) + 1e-12 * squares[5];
    for square in &squares[..3] {
        assert!(*square <= limit, "{square:e} > {limit:e}");
    }
}

/// **The job is the library call.** The closure the job builds, built here:
/// the same supercell controls (the primitive mesh divided by the supercell,
/// time reversal, extensive controls scaled), the same masses, the same
/// method settings — every number of the block, to the bit.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one comparison per member of the block, read top to bottom"
)]
fn a_phonon_job_is_phonons_run_with_the_plane_wave_closure() {
    let ctx = Ctx::new();
    let crystal = poscar::parse(&ctx, SILICON, [true; 3]).expect("silicon");
    let mut engine = Settings::new(Energy::hartree(3.0), [1, 1, 1]);
    engine.allow_low_cutoff = true;
    engine.extra_bands = 1;
    engine.symmetry = Symmetry::TimeReversal;
    let species: Vec<u32> = crystal.sites().iter().map(|s| s.z).collect();
    let masses: Vec<f64> = species
        .iter()
        .map(|&z| qemicore::mol::element::mass(z).expect("mass"))
        .collect();
    let primitive = qemicore_opt::cell::Crystal {
        lattice: crystal.lattice().vectors_bohr(),
        fractional: crystal.sites().iter().map(|s| s.fractional).collect(),
        species: species.clone(),
    };
    let mut settings = phonons::Settings::new(
        phonons::supercell::diagonal_matrix([1, 1, 1]),
        [2, 2, 2],
        2e-4,
    );
    settings.path = Some(phonons::Path {
        vertices: vec![
            phonons::Vertex {
                label: "G".into(),
                q: [0.0; 3],
            },
            phonons::Vertex {
                label: "X".into(),
                q: [0.5, 0.0, 0.5],
            },
        ],
        intervals: 4,
    });
    let previous: RefCell<Option<Ground>> = RefCell::new(None);
    let direct = phonons::run(
        &ctx,
        &primitive,
        &masses,
        &settings,
        |ctx, request: &Request<'_>| {
            let lattice = Lattice::new(request.lattice.map(|v| v.map(Length::bohr)))?;
            let sites = request
                .fractional
                .iter()
                .enumerate()
                .map(|(i, &fractional)| Site {
                    z: species[i % species.len()],
                    fractional,
                })
                .collect();
            let displaced = Crystal::new(ctx, lattice, [true; 3], sites)?;
            let earlier = previous.borrow_mut().take();
            let ground = match &earlier {
                Some(state) => scf::run_from(ctx, &displaced, &Pbe, &engine, state)?,
                None => scf::run(ctx, &displaced, &Pbe, &engine)?,
            };
            let forces = forces::run(ctx, &ground)?;
            let sample = Sample {
                energy: ground.energies.free,
                forces: forces.total,
            };
            *previous.borrow_mut() = Some(ground);
            Ok(sample)
        },
    )
    .expect("phonons");

    let result = corrected();
    let block = phonon_block(result);
    let bits = |values: &[f64]| values.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(&block.gamma.frequencies_ha),
        bits(&direct.gamma.frequencies)
    );
    assert_eq!(
        block.thermodynamics.zero_point_energy_ha.to_bits(),
        direct.thermodynamics.zero_point_energy.to_bits()
    );
    for (state, library) in block
        .thermodynamics
        .states
        .iter()
        .zip(&direct.thermodynamics.states)
    {
        assert_eq!(
            state.free_energy_ha.to_bits(),
            library.free_energy.to_bits()
        );
        assert_eq!(state.entropy_ha_per_k.to_bits(), library.entropy.to_bits());
    }
    let fc = &direct.force_constants;
    assert_eq!(
        block.force_constants.index_symmetry_defect.to_bits(),
        fc.index_symmetry_defect.to_bits()
    );
    assert_eq!(
        block.force_constants.acoustic_sum_defect.to_bits(),
        fc.acoustic_sum_defect.to_bits()
    );
    assert_eq!(block.evaluations, 12);
    assert_eq!(block.evaluations, fc.evaluations);
    let dos = block.dos.as_ref().expect("the density of states");
    assert_eq!(bits(&dos.density), bits(&direct.density_of_states.density));
    let dispersion = block.dispersion.as_ref().expect("the dispersion");
    let library = direct
        .dispersion
        .as_ref()
        .expect("the library's dispersion");
    assert_eq!(dispersion.exact, library.exact);
    assert_eq!(
        dispersion
            .frequencies_ha
            .iter()
            .map(|f| bits(f))
            .collect::<Vec<_>>(),
        library
            .frequencies
            .iter()
            .map(|f| bits(f))
            .collect::<Vec<_>>()
    );
    assert_eq!(block.omitted, direct.omitted);
    assert_eq!(block.warnings, direct.warnings);
    // The units, from the method's own constants.
    for (cm, ha) in block
        .gamma
        .wavenumbers_cm1
        .iter()
        .zip(&block.gamma.frequencies_ha)
    {
        assert_eq!(
            cm.to_bits(),
            (ha * phonons::WAVENUMBERS_PER_HARTREE).to_bits()
        );
    }
    // The undisplaced primitive ground state is the rest of the block, and
    // its energy is the result's.
    assert_eq!(block.supercell, [1, 1, 1]);
    assert_eq!(block.supercell_kmesh, [1, 1, 1]);
    assert_eq!(block.masses_u, masses);
    assert!(block.omitted[0].contains("LO-TO"));
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|o| o.contains("no error is estimated"))
    );
    assert!(matches!(result.status, Status::Ok | Status::Warn));
}

/// **A mesh the supercell does not divide is refused**, by the run, the plan
/// and the canonical document alike, with the rule; and so are a slab, a
/// Hubbard term, a misplaced block and a missing one.
#[test]
fn a_mesh_the_supercell_does_not_divide_and_the_engines_restrictions_are_refused() {
    let refused = |document: &Value| -> QError {
        let spec = spec(document);
        let ctx = Ctx::new();
        let ran = workflow::execute(&ctx, &spec).expect_err("refused before the run id exists");
        let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
        let canonical = workflow::settings::canonical_spec(&spec).expect_err("no canonical");
        assert_eq!(ran.to_string(), planned.to_string());
        assert_eq!(ran.to_string(), canonical.to_string());
        assert_eq!(ctx.memory().used(), 0);
        ran
    };
    let error = refused(&job(
        [3, 2, 2],
        &json!({"supercell": [2, 1, 1], "mesh": [2, 2, 2], "broadening_ha": 2e-4}),
    ));
    assert_eq!(error.code(), "INVALID_INPUT");
    let text = error.to_string();
    assert!(text.contains("cell.phonons.supercell"), "{text}");
    assert!(text.contains("2×1×1 does not divide 3×2×2"), "{text}");
    assert!(text.contains("divided by the supercell"), "{text}");

    let mut hubbard = job(
        [1, 1, 1],
        &json!({"supercell": [1, 1, 1], "mesh": [2, 2, 2], "broadening_ha": 2e-4}),
    );
    hubbard["cell"]["plane_wave"]["hubbard"] =
        json!([{"element": "Si", "shell": "3p", "u_ha": 0.1}]);
    let error = refused(&hubbard);
    assert!(
        error
            .to_string()
            .contains("a ground state with a Hubbard term"),
        "{error}"
    );

    let mut slab = job(
        [1, 1, 1],
        &json!({"supercell": [1, 1, 1], "mesh": [2, 2, 1], "broadening_ha": 2e-4}),
    );
    slab["cell"]["periodic"] = json!([true, true, false]);
    let error = refused(&slab);
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");

    let mut missing = job([1, 1, 1], &json!(null));
    missing["cell"]
        .as_object_mut()
        .expect("cell")
        .remove("phonons");
    let error = refused(&missing);
    assert!(error.to_string().contains("cell.phonons"), "{error}");

    let mut misplaced = job(
        [1, 1, 1],
        &json!({"supercell": [1, 1, 1], "mesh": [2, 2, 2], "broadening_ha": 2e-4}),
    );
    misplaced["task"]["prop"] = json!("energy");
    let error = refused(&misplaced);
    assert!(error.to_string().contains("cell.phonons"), "{error}");

    let error = refused(&job(
        [1, 1, 1],
        &json!({"supercell": [1, 1, 1], "mesh": [2, 2, 2], "broadening_ha": 2e-4, "masses_u": [28.0]}),
    ));
    assert!(
        error
            .to_string()
            .contains("1 masses for a primitive cell of 2 atoms"),
        "{error}"
    );
}

/// **Every control is in the run id**, the defaults written out are the same
/// job as the defaults left out, and a plan states the engine calls and the
/// supercell's mesh.
#[test]
fn every_control_is_part_of_the_identity_and_the_plan_counts_the_calls() {
    let base = job(
        [2, 2, 2],
        &json!({"supercell": [2, 1, 1], "mesh": [2, 2, 2], "broadening_ha": 2e-4}),
    );
    let plan = workflow::plan(&spec(&base), u64::MAX).expect("plan");
    let explicit = job(
        [2, 2, 2],
        &json!({"supercell": [2, 1, 1], "mesh": [2, 2, 2], "broadening_ha": 2e-4,
                "step_bohr": phonons::force_constants::DEFAULT_STEP,
                "acoustic_sum_rule": true, "temperatures_k": [0.0, 298.15]}),
    );
    assert_eq!(
        workflow::plan(&spec(&explicit), u64::MAX)
            .expect("plan")
            .run_id,
        plan.run_id
    );
    for (key, value) in [
        ("supercell", json!([1, 2, 1])),
        ("mesh", json!([3, 3, 3])),
        ("broadening_ha", json!(3e-4)),
        ("step_bohr", json!(0.02)),
        ("acoustic_sum_rule", json!(false)),
        ("temperatures_k", json!([300.0])),
        ("masses_u", json!([28.0, 29.0])),
        ("sound_directions", json!([[1.0, 0.0, 0.0]])),
    ] {
        let mut changed = base.clone();
        changed["cell"]["phonons"][key] = value;
        let id = workflow::plan(&spec(&changed), u64::MAX)
            .expect("plan")
            .run_id;
        assert_ne!(id, plan.run_id, "{key}");
    }
    match &plan.cost {
        CostEstimate::NotYet { not_yet } => {
            assert!(
                not_yet.contains("6·N_prim = 12 ground states of the 4-atom supercell"),
                "{not_yet}"
            );
        }
        CostEstimate::Predicted { seconds, .. } => panic!("quoted {seconds} s"),
    }
    let canonical = workflow::settings::canonical_spec(&spec(&base)).expect("canonical");
    let block = canonical
        .cell
        .as_ref()
        .and_then(|c| c.phonons.as_ref())
        .expect("block");
    assert_eq!(
        block.step_bohr,
        Some(phonons::force_constants::DEFAULT_STEP)
    );
    assert_eq!(block.acoustic_sum_rule, Some(true));
    assert_eq!(
        block.masses_u, None,
        "the element table's masses are the default"
    );
    // A plane-wave energy job's identity is untouched by the new member.
    let energy = json!({
        "mol": {"geom": SILICON, "format": "poscar"},
        "method": {"method": "PW-DFT", "functional": "PBE"},
        "cell": {"periodic": [true, true, true],
                 "plane_wave": {"cutoff_ha": 3.0, "kmesh": {"divisions": [1, 1, 1]}, "allow_low_cutoff": true}}
    });
    let text = workflow::settings::canonical_spec(&spec(&energy))
        .expect("canonical")
        .to_json()
        .expect("json");
    assert!(!text.contains("phonons"), "{text}");
}

/// **The block is data and prose, and it is cached and audited.** A JSON
/// round trip keeps every number, the report states the omissions, and a
/// stored result is served and recomputed to the same fields.
#[test]
fn the_phonon_block_round_trips_is_rendered_and_is_audited() {
    use qemicore::workflow::store::{
        ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
    };
    let result = corrected();
    let back = CalcResult::from_json(&result.to_json().expect("json")).expect("round trip");
    assert_eq!(back.plane_wave, result.plane_wave);
    let report = qemicore::common::report::markdown::render(result).expect("report");
    for needle in [
        "### Phonons",
        "Zone-centre modes",
        "**Not in these phonons:**",
        "LO-TO",
    ] {
        assert!(report.contains(needle), "{needle}\n{report}");
    }

    let dir = std::env::temp_dir().join(format!("qemicore-phonon-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("dir");
    let mut store = SqliteStore::open(&dir.join("store.qdb")).expect("store");
    let job = spec(&gamma_job(true));
    let ctx = Ctx::new();
    let first = execute_cached(&ctx, &job, Some(&mut store as &mut dyn ResultStore)).expect("run");
    assert!(!first.run.cached);
    let second = execute_cached(&ctx, &job, Some(&mut store as &mut dyn ResultStore)).expect("hit");
    assert!(second.run.cached);
    assert_eq!(second.plane_wave, first.plane_wave);
    assert_eq!(first.plane_wave, result.plane_wave);
    let audited = execute_cached_verified(
        &ctx,
        &job,
        &mut store,
        Verification::every(1).expect("policy"),
    )
    .expect("audit");
    let audit = audited.cache_audit.as_ref().expect("audit block");
    assert_eq!(
        audit.outcome,
        qemicore::common::schema::cache::AuditOutcome::Matched,
        "{:?}",
        audit.differing_fields
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// The silicon job with the space group used and the non-analytic term of a
/// supplied, neutral set of charges along two directions.
fn reduced_job() -> Value {
    job(
        [1, 1, 1],
        &json!({
            "supercell": [1, 1, 1],
            "mesh": [2, 2, 2],
            "broadening_ha": 2e-4,
            "symmetry": "detect",
            "born_charges": [
                [[0.3, 0.0, 0.0], [0.0, 0.3, 0.0], [0.0, 0.0, 0.3]],
                [[-0.3, 0.0, 0.0], [0.0, -0.3, 0.0], [0.0, 0.0, -0.3]]
            ],
            "epsilon_infinity": [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
            "nac_directions": [[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]]
        }),
    )
}

/// **The space group and the non-analytic term are the library calls.** The
/// operations detected as the job detects them (the plane-wave engine's site
/// tolerance) handed to `phonons::run` as `Settings::symmetry` with the same
/// closure, then `non_analytic::run` per direction on its force constants:
/// every number to the bit. Diamond needs one engine call where the full
/// scheme makes twelve, the plan says so before anything runs, and the
/// reduced frequencies agree with the full job's.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one comparison per member of the block, read top to bottom"
)]
fn the_space_group_and_the_non_analytic_term_are_the_library_calls() {
    use qemicore_opt::phonons::non_analytic;
    let ctx = Ctx::new();
    let document = reduced_job();
    let plan = workflow::plan(&spec(&document), u64::MAX).expect("plan");
    let CostEstimate::NotYet { not_yet } = &plan.cost else {
        panic!("a phonon plan states no time: {:?}", plan.cost);
    };
    assert!(not_yet.contains("symmetry-inequivalent"), "{not_yet}");
    assert!(not_yet.contains("= 1 ground states"), "{not_yet}");
    let canonical = workflow::settings::canonical_spec(&spec(&document)).expect("canonical");
    let written = canonical
        .cell
        .as_ref()
        .and_then(|c| c.phonons.as_ref())
        .expect("block");
    assert_eq!(written.symmetry.as_deref(), Some("detect"));

    let crystal = poscar::parse(&ctx, SILICON, [true; 3]).expect("silicon");
    let detection = qemicore_pbc::spacegroup::detect(
        &ctx,
        &crystal,
        Length::bohr(qemicore_pw::symmetry::TOLERANCE_BOHR),
        qemicore_pbc::spacegroup::SearchLimits::default(),
    )
    .expect("space group");
    let operations: Vec<qemicore_opt::cell::Operation> = detection
        .operations()
        .iter()
        .map(|op| qemicore_opt::cell::Operation {
            rotation: op.rotation.map(|row| row.map(f64::from)),
            translation: op.translation,
        })
        .collect();
    let mut engine = Settings::new(Energy::hartree(3.0), [1, 1, 1]);
    engine.allow_low_cutoff = true;
    engine.extra_bands = 1;
    engine.symmetry = Symmetry::TimeReversal;
    let species: Vec<u32> = crystal.sites().iter().map(|s| s.z).collect();
    let masses: Vec<f64> = species
        .iter()
        .map(|&z| qemicore::mol::element::mass(z).expect("mass"))
        .collect();
    let primitive = qemicore_opt::cell::Crystal {
        lattice: crystal.lattice().vectors_bohr(),
        fractional: crystal.sites().iter().map(|s| s.fractional).collect(),
        species: species.clone(),
    };
    let mut settings = phonons::Settings::new(
        phonons::supercell::diagonal_matrix([1, 1, 1]),
        [2, 2, 2],
        2e-4,
    );
    settings.symmetry.clone_from(&operations);
    let previous: RefCell<Option<Ground>> = RefCell::new(None);
    let direct = phonons::run(
        &ctx,
        &primitive,
        &masses,
        &settings,
        |ctx, request: &Request<'_>| {
            let lattice = Lattice::new(request.lattice.map(|v| v.map(Length::bohr)))?;
            let sites = request
                .fractional
                .iter()
                .enumerate()
                .map(|(i, &fractional)| Site {
                    z: species[i % species.len()],
                    fractional,
                })
                .collect();
            let displaced = Crystal::new(ctx, lattice, [true; 3], sites)?;
            let earlier = previous.borrow_mut().take();
            let ground = match &earlier {
                Some(state) => scf::run_from(ctx, &displaced, &Pbe, &engine, state)?,
                None => scf::run(ctx, &displaced, &Pbe, &engine)?,
            };
            let forces = forces::run(ctx, &ground)?;
            let sample = Sample {
                energy: ground.energies.free,
                forces: forces.total,
            };
            *previous.borrow_mut() = Some(ground);
            Ok(sample)
        },
    )
    .expect("phonons");
    let plan = direct.symmetry.as_ref().expect("the reduced plan");
    let dielectric = non_analytic::Dielectric {
        born_charges: vec![
            [[0.3, 0.0, 0.0], [0.0, 0.3, 0.0], [0.0, 0.0, 0.3]],
            [[-0.3, 0.0, 0.0], [0.0, -0.3, 0.0], [0.0, 0.0, -0.3]],
        ],
        epsilon_infinity: [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
    };
    let centres: Vec<_> = [[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]]
        .into_iter()
        .map(|direction| {
            non_analytic::run(
                &ctx,
                &direct.force_constants,
                &dielectric,
                direction,
                &non_analytic::Settings::default(),
            )
            .expect("zone centre")
        })
        .collect();

    let result = run(&document);
    let block = phonon_block(&result);
    let bits = |values: &[f64]| values.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(&block.gamma.frequencies_ha),
        bits(&direct.gamma.frequencies)
    );
    let symmetry = block.symmetry.as_ref().expect("the symmetry record");
    println!(
        "silicon, reduced: {} of {} engine calls, {} operations ({}), residual {:.2e} bohr",
        symmetry.evaluations,
        symmetry.full_evaluations,
        symmetry.operations,
        symmetry.point_group,
        symmetry.symmetry_residual_bohr
    );
    assert_eq!(symmetry.operations, plan.operations);
    assert_eq!(symmetry.operations, operations.len());
    assert_eq!(symmetry.full_evaluations, 12);
    assert_eq!(symmetry.evaluations, plan.evaluations);
    assert_eq!(symmetry.evaluations, 1);
    assert_eq!(block.evaluations, 1);
    assert_eq!(
        symmetry.symmetry_residual_bohr.to_bits(),
        plan.symmetry_residual.to_bits()
    );
    assert_eq!(symmetry.representatives, plan.representatives);
    assert_eq!(block.zone_centre.len(), 2);
    for (record, library) in block.zone_centre.iter().zip(&centres) {
        assert_eq!(bits(&record.direction), bits(&library.direction));
        assert_eq!(
            bits(&record.modes.frequencies_ha),
            bits(&library.modes.frequencies)
        );
        assert_eq!(
            bits(&record.analytic.frequencies_ha),
            bits(&library.analytic.frequencies)
        );
        assert_eq!(record.screening.to_bits(), library.screening.to_bits());
        assert_eq!(
            record.neutrality_defect.to_bits(),
            library.neutrality_defect.to_bits()
        );
        assert_eq!(record.omitted, library.omitted);
    }
    // With charges, the longitudinal optical mode is pushed up along each
    // direction: the largest split frequency exceeds the largest analytic one.
    let top = |f: &[f64]| f.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for record in &block.zone_centre {
        assert!(top(&record.modes.frequencies_ha) > top(&record.analytic.frequencies_ha));
    }

    // The reduced force constants are the full scheme's for a cubic crystal
    // up to the noise of the differenced forces: the full job's own
    // acoustic-sum defect, about 3e-4 Eh/bohr² at this 3 Ha cutoff, is how far
    // its rows miss a sum the exact constants meet, and the two schemes'
    // projections remove it differently. One part in a thousand of the
    // optical frequency covers it; measured, 2e-4.
    let full = phonon_block(corrected());
    let scale = top(&full.gamma.frequencies_ha);
    let mut worst = 0.0_f64;
    for (reduced, all) in block
        .gamma
        .frequencies_ha
        .iter()
        .zip(&full.gamma.frequencies_ha)
    {
        worst = worst.max((reduced - all).abs() / scale);
    }
    println!(
        "reduced vs full Γ frequencies: largest difference {worst:.2e} of the optical one; \
         full-scheme acoustic-sum defect {:.2e}",
        full.force_constants.acoustic_sum_defect
    );
    assert!(worst <= 1e-3, "{worst:e}");
}

/// **Malformed reduction and non-analytic inputs are refused by field**, by
/// the run, the plan and the canonical document alike.
#[test]
fn malformed_symmetry_and_non_analytic_inputs_are_refused() {
    let base = reduced_job();
    let cases: [(&str, Value, &str); 4] = [
        ("symmetry", json!("full"), "cell.phonons.symmetry"),
        ("epsilon_infinity", Value::Null, "cell.phonons.born_charges"),
        (
            "born_charges",
            json!([[[0.3, 0.0, 0.0], [0.0, 0.3, 0.0], [0.0, 0.0, 0.3]]]),
            "cell.phonons.born_charges",
        ),
        (
            "nac_directions",
            json!([[0.0, 0.0, 0.0]]),
            "cell.phonons.nac_directions",
        ),
    ];
    for (member, value, field) in cases {
        let mut document = base.clone();
        let block = document["cell"]["phonons"]
            .as_object_mut()
            .expect("the phonon block");
        if value.is_null() {
            block.remove(member);
        } else {
            block.insert(member.to_owned(), value);
        }
        let job = spec(&document);
        let error = refusal(workflow::execute(&Ctx::new(), &job));
        assert_eq!(error.code(), "INVALID_INPUT", "{member}: {error}");
        assert!(error.to_string().contains(field), "{member}: {error}");
        assert_eq!(
            workflow::plan(&job, u64::MAX)
                .expect_err(member)
                .to_string(),
            error.to_string()
        );
    }
}

/// The error a job ends in, whether refused at the door or as a failed result.
fn refusal(outcome: qemicore::common::Result<CalcResult>) -> QError {
    match outcome {
        Err(error) => error,
        Ok(result) => result.error.expect("a refusal"),
    }
}

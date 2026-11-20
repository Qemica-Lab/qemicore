//! The opt-in force-constant members of a plane-wave phonon job:
//! `cell.phonons.regression` (force constants fitted to a displacement
//! design), `cell.phonons.convergence` (the displacement amplitude as a
//! measured rung) and `cell.phonons.invariance` (the conditions of a
//! two-dimensional crystal, which admit a slab).
//!
//! The methods are validated where they live, in `qemicore_opt::phonons`.
//! What is held here is the wiring:
//!
//! - **Direct.** Each job is the library call with the plane-wave closure the
//!   job builds (the supercell's controls, time reversal only, a cold chain
//!   of warm-started ground states), every number to the bit.
//! - **Identity.** Absent, a job keeps the run id it had; present, an empty
//!   block and its defaults spelled out are one job, and every non-default
//!   member is a different one.
//! - **Refusals.** By name, and identically from the plan, the run and the
//!   canonical document.
//!
//! The cells are the phonon tests' diamond silicon (3 Ha, Γ point, 1×1×1
//! supercell, the space group detected: one displaced ground state for the
//! finite-displacement scheme) and a hexagonal boron-nitride sheet at the
//! same cutoff for the invariance conditions.

use std::cell::RefCell;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::cell::PhononResult;
use qemicore::common::schema::error_term::TermKind;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::CalcResult;
use qemicore::common::units::{Energy, Length};
use qemicore::workflow;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_opt::cell::Operation;
use qemicore_opt::phonons::{self, Sample, convergence, regression};
use qemicore_pbc::{Crystal, Lattice, Site, poscar};
use qemicore_pw::forces;
use qemicore_pw::scf::{self, Ground, Settings, Symmetry};
use serde_json::{Value, json};

/// Diamond-structure silicon, a = 5.43 Å, in the fcc primitive setting.
const SILICON: &str =
    "Si\n1.0\n0 2.715 2.715\n2.715 0 2.715\n2.715 2.715 0\nSi\n2\nDirect\n0 0 0\n0.25 0.25 0.25\n";

/// A hexagonal boron-nitride sheet, a = 2.504 Å, 10 Å between images (the
/// dipole correction of a slab needs empty space at its plane).
const SHEET: &str = "BN\n1.0\n2.504 0 0\n-1.252 2.168759 0\n0 0 10.0\nB N\n1 1\nDirect\n0 0 0.5\n0.333333333333 0.666666666667 0.5\n";

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

fn job(phonons: &Value) -> Value {
    json!({
        "mol": {"geom": SILICON, "format": "poscar"},
        "method": {"method": "PW-DFT", "functional": "PBE"},
        "task": {"prop": "phonons"},
        "cell": {
            "periodic": [true, true, true],
            "plane_wave": {
                "cutoff_ha": 3.0,
                "kmesh": {"divisions": [1, 1, 1]},
                "allow_low_cutoff": true,
                "extra_bands": 1
            },
            "phonons": phonons
        }
    })
}

fn sheet_job(phonons: &Value) -> Value {
    json!({
        "mol": {"geom": SHEET, "format": "poscar"},
        "method": {"method": "PW-DFT", "functional": "PBE"},
        "task": {"prop": "phonons"},
        "cell": {
            "periodic": [true, true, false],
            "plane_wave": {
                "cutoff_ha": 3.0,
                "kmesh": {"divisions": [1, 1, 1]},
                "allow_low_cutoff": true,
                "extra_bands": 1
            },
            "phonons": phonons
        }
    })
}

fn run(document: &Value) -> CalcResult {
    let start = std::time::Instant::now();
    let result = workflow::execute(&Ctx::new(), &spec(document)).expect("a result");
    println!("job: {:?}", start.elapsed());
    assert!(result.error.is_none(), "{:?}", result.error);
    result
}

fn phonon_block(result: &CalcResult) -> &PhononResult {
    result
        .plane_wave
        .as_ref()
        .and_then(|b| b.phonons.as_ref())
        .expect("the phonon block")
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|x| x.to_bits()).collect()
}

/// The closure the job builds: the supercell from the request, a ground
/// state started from the previous one of the same chain, the free energy
/// and the forces.
struct Chain {
    species: Vec<u32>,
    periodic: [bool; 3],
    engine: Settings,
    previous: RefCell<Option<Ground>>,
}

impl Chain {
    fn new(crystal: &Crystal) -> Self {
        let mut engine = Settings::new(Energy::hartree(3.0), [1, 1, 1]);
        engine.allow_low_cutoff = true;
        engine.extra_bands = 1;
        engine.symmetry = Symmetry::TimeReversal;
        Self {
            species: crystal.sites().iter().map(|s| s.z).collect(),
            periodic: crystal.periodic(),
            engine,
            previous: RefCell::new(None),
        }
    }

    fn sample(
        &self,
        ctx: &Ctx,
        lattice: [[f64; 3]; 3],
        fractional: &[[f64; 3]],
    ) -> qemicore::common::Result<Sample> {
        let lattice = Lattice::new(lattice.map(|v| v.map(Length::bohr)))?;
        let sites = fractional
            .iter()
            .enumerate()
            .map(|(i, &fractional)| Site {
                z: self.species[i % self.species.len()],
                fractional,
            })
            .collect();
        let displaced = Crystal::new(ctx, lattice, self.periodic, sites)?;
        let earlier = self.previous.borrow_mut().take();
        let ground = match &earlier {
            Some(state) => scf::run_from(ctx, &displaced, &Pbe, &self.engine, state)?,
            None => scf::run(ctx, &displaced, &Pbe, &self.engine)?,
        };
        let forces = forces::run(ctx, &ground)?;
        let sample = Sample {
            energy: ground.energies.free,
            forces: forces.total,
        };
        *self.previous.borrow_mut() = Some(ground);
        Ok(sample)
    }
}

fn operations(ctx: &Ctx, crystal: &Crystal) -> Vec<Operation> {
    let detection = qemicore_pbc::spacegroup::detect(
        ctx,
        crystal,
        Length::bohr(qemicore_pw::symmetry::TOLERANCE_BOHR),
        qemicore_pbc::spacegroup::SearchLimits::default(),
    )
    .expect("space group");
    detection
        .operations()
        .iter()
        .map(|op| Operation {
            rotation: op.rotation.map(|row| row.map(f64::from)),
            translation: op.translation,
        })
        .collect()
}

fn primitive(crystal: &Crystal) -> qemicore_opt::cell::Crystal {
    qemicore_opt::cell::Crystal {
        lattice: crystal.lattice().vectors_bohr(),
        fractional: crystal.sites().iter().map(|s| s.fractional).collect(),
        species: crystal.sites().iter().map(|s| s.z).collect(),
    }
}

fn masses(crystal: &Crystal) -> Vec<f64> {
    crystal
        .sites()
        .iter()
        .map(|s| qemicore::mol::element::mass(s.z).expect("mass"))
        .collect()
}

fn settings(mesh: [usize; 3]) -> phonons::Settings {
    phonons::Settings::new(phonons::supercell::diagonal_matrix([1, 1, 1]), mesh, 2e-4)
}

/// **A random-design job is `regression::run` with the plane-wave closure,
/// then `phonons::evaluate`.** Two configurations and their negatives,
/// every supercell atom displaced, the space group shrinking the fit's
/// parameters: the modes, the thermodynamics and the fit report to the bit.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "the plan, the job, the library call, then one comparison per member of the report"
)]
fn a_random_design_job_is_the_regression_with_the_plane_wave_closure() {
    let ctx = Ctx::new();
    let document = job(&json!({
        "supercell": [1, 1, 1], "mesh": [2, 2, 2], "broadening_ha": 2e-4, "symmetry": "detect",
        "regression": {"design": "random", "count": 2, "seed": 7, "amplitude_bohr": 0.01,
                       "orders": [{"order": 2}, {"order": 1}]}
    }));
    let CostEstimate::NotYet { not_yet } = workflow::plan(&spec(&document), u64::MAX)
        .expect("plan")
        .cost
    else {
        panic!("a phonon plan states no time");
    };
    assert!(
        not_yet.contains("random design, fitted by least squares, = 4 ground states"),
        "{not_yet}"
    );
    let result = run(&document);
    let block = phonon_block(&result);

    let crystal = poscar::parse(&ctx, SILICON, [true; 3]).expect("silicon");
    let chain = Chain::new(&crystal);
    let fitted = regression::run(
        &ctx,
        &primitive(&crystal),
        &masses(&crystal),
        &regression::Settings {
            supercell: phonons::supercell::diagonal_matrix([1, 1, 1]),
            orders: vec![
                regression::Order {
                    order: 1,
                    cutoff: None,
                },
                regression::Order {
                    order: 2,
                    cutoff: None,
                },
            ],
            correct_acoustic_sum: true,
            ridge: 0.0,
        },
        &operations(&ctx, &crystal),
        &regression::Design::Random {
            amplitude: 0.01,
            count: 2,
            pairs: true,
            seed: 7,
        },
        |ctx, request: &regression::Request<'_>| {
            chain.sample(ctx, request.lattice, request.fractional)
        },
    )
    .expect("regression");
    let direct = phonons::evaluate(
        &ctx,
        fitted.second.clone().expect("second order"),
        None,
        &settings([2, 2, 2]),
    )
    .expect("phonons");
    assert_eq!(
        bits(&block.gamma.frequencies_ha),
        bits(&direct.gamma.frequencies)
    );
    assert_eq!(
        block.thermodynamics.zero_point_energy_ha.to_bits(),
        direct.thermodynamics.zero_point_energy.to_bits()
    );
    let report = block.regression.as_ref().expect("the fit report");
    assert_eq!(report.design, "random");
    assert_eq!(report.configurations, 4);
    assert_eq!(block.evaluations, 4);
    assert_eq!(report.equations, fitted.report.equations);
    assert_eq!(report.rank, fitted.report.rank);
    assert_eq!(report.free_parameters, fitted.report.free_parameters);
    // The condition number is a ratio of the normal matrix's extreme
    // eigenvalues, whose last bits the threaded eigensolver does not fix.
    assert!((report.condition / fitted.report.condition - 1.0).abs() < 1e-10);
    assert_eq!(
        report.relative_residual.to_bits(),
        fitted.report.relative_residual.to_bits()
    );
    assert_eq!(
        report.second_order_sigma_ha_per_bohr2.map(f64::to_bits),
        fitted.report.second_order_sigma.map(f64::to_bits)
    );
    assert!(report.reference_force_ha_per_bohr.is_some());
    assert_eq!(report.orders.len(), 2);
    assert_eq!(report.orders[0].order, 1);
    assert!(report.operations > 1, "the space group shrank the fit");
    // Every atom was displaced by the amplitude, and the displaced
    // supercells were reduced by time reversal alone.
    assert_eq!(
        report.largest_displacement_bohr.to_bits(),
        fitted.report.largest_displacement.to_bits()
    );
    assert!((report.largest_displacement_bohr - 0.01).abs() < 1e-15);
    assert!(block.displaced_symmetry.contains("time reversal only"));
    assert!(block.symmetry.is_none(), "no displacement was reduced");
    println!(
        "random fit: rank {} of {}, condition {:.3e}, relative residual {:.3e}, σ {:?}, Γ {:?} cm⁻¹",
        report.rank,
        report.free_parameters,
        report.condition,
        report.relative_residual,
        report.second_order_sigma_ha_per_bohr2,
        block.gamma.wavenumbers_cm1
    );
}

/// **The amplitude rung is two sets of force constants and
/// `compare_amplitudes`**, its numeric terms in the budget and in the
/// record, the free-energy terms one per temperature.
#[test]
fn the_amplitude_rung_is_compare_amplitudes_and_its_terms_join_the_budget() {
    let ctx = Ctx::new();
    let document = job(&json!({
        "supercell": [1, 1, 1], "mesh": [2, 2, 2], "broadening_ha": 2e-4, "symmetry": "detect",
        "convergence": {"amplitude_bohr": 0.02}
    }));
    let result = run(&document);
    let block = phonon_block(&result);
    let rung = block.amplitude_convergence.as_ref().expect("the rung");

    let crystal = poscar::parse(&ctx, SILICON, [true; 3]).expect("silicon");
    let operations = operations(&ctx, &crystal);
    let force_constants = |step: f64| {
        let chain = Chain::new(&crystal);
        let mut displacement = phonons::force_constants::Settings::diagonal([1, 1, 1]);
        displacement.step = step;
        phonons::symmetric::run(
            &ctx,
            &primitive(&crystal),
            &masses(&crystal),
            &displacement,
            &operations,
            |ctx, request: &phonons::Request<'_>| {
                chain.sample(ctx, request.lattice, request.fractional)
            },
        )
        .expect("force constants")
        .force_constants
    };
    let small = force_constants(phonons::force_constants::DEFAULT_STEP);
    let large = force_constants(0.02);
    let points = small.supercell.commensurate_points();
    let probe = phonons::Probe {
        points: &points,
        mesh: [2, 2, 2],
        temperatures: &[0.0, 298.15],
        zero_wavenumber: phonons::thermo::ZERO_WAVENUMBER,
    };
    let direct = convergence::compare_amplitudes(&ctx, &small, &large, &probe).expect("rung");
    assert_eq!(
        rung.smaller_bohr.to_bits(),
        phonons::force_constants::DEFAULT_STEP.to_bits()
    );
    assert_eq!(rung.larger_bohr.to_bits(), 0.02_f64.to_bits());
    assert_eq!(
        rung.frequency_change_ha.to_bits(),
        direct.frequency_change.to_bits()
    );
    assert_eq!(rung.evaluations, 1);
    assert_eq!(rung.probe_points, points.len());
    assert_eq!(rung.terms[0], direct.frequency_term);
    assert_eq!(rung.terms.len(), 1 + direct.free_energy.len());
    for term in &rung.terms {
        assert_eq!(term.kind, TermKind::Numeric);
        assert!(
            result.unc.terms.contains(term),
            "every measured term joins the budget"
        );
    }
    println!(
        "amplitude rung: Δω {:.4} cm⁻¹, free energy {:?}",
        rung.frequency_change_ha * phonons::WAVENUMBERS_PER_HARTREE,
        rung.free_energy
    );
}

/// The sheet's phonon job with the invariance conditions, in a `repeats`
/// supercell, and the same through `phonons::run` with
/// `Settings::invariance` and the closure the job builds (the extra bands
/// scaled by the cells, as the job scales them).
fn sheet_case(repeats: [u32; 3]) -> (CalcResult, phonons::Phonons) {
    let ctx = Ctx::new();
    let mut document = sheet_job(&json!({
        "supercell": repeats, "mesh": [2, 2, 1], "broadening_ha": 2e-4, "symmetry": "detect",
        "invariance": {}
    }));
    document["cell"]["plane_wave"]["kmesh"]["divisions"] = json!(repeats);
    let result = run(&document);

    let crystal = poscar::parse(&ctx, SHEET, [true, true, false]).expect("sheet");
    let mut chain = Chain::new(&crystal);
    chain.engine.extra_bands = repeats.iter().product::<u32>() as usize;
    let mut settings = phonons::Settings::new(
        phonons::supercell::diagonal_matrix(repeats),
        [2, 2, 1],
        2e-4,
    );
    settings.symmetry = operations(&ctx, &crystal);
    settings.invariance = Some(phonons::invariance::Settings::default());
    let direct = phonons::run(
        &ctx,
        &primitive(&crystal),
        &masses(&crystal),
        &settings,
        |ctx, request: &phonons::Request<'_>| {
            chain.sample(ctx, request.lattice, request.fractional)
        },
    )
    .expect("phonons");
    (result, direct)
}

fn assert_sheet_is_the_library_call(result: &CalcResult, direct: &phonons::Phonons) {
    let block = phonon_block(result);
    let record = block.invariance.as_ref().expect("the invariance record");
    let report = direct.invariance.as_ref().expect("the library's report");
    assert_eq!(
        bits(&block.gamma.frequencies_ha),
        bits(&direct.gamma.frequencies)
    );
    assert_eq!(record.rank, report.rank);
    assert_eq!(record.conditions, report.conditions);
    assert_eq!(
        record.before.rotational.to_bits(),
        report.before.rotational.to_bits()
    );
    assert_eq!(
        record.after.equilibrium.to_bits(),
        report.after.equilibrium.to_bits()
    );
    assert_eq!(
        record.relative_change.to_bits(),
        report.relative_change.to_bits()
    );
    assert!(record.after.rotational <= record.before.rotational);
    assert!(record.acoustic_sum && record.rotational && record.equilibrium);
    println!(
        "sheet: before {:?}, after {:?}, relative change {:.3e}, Γ {:?} cm⁻¹",
        record.before, record.after, record.relative_change, block.gamma.wavenumbers_cm1
    );
}

/// **A sheet's invariance conditions are `phonons::run` with
/// `Settings::invariance`**: the slab admitted, the defects before and after
/// and every frequency to the bit. In a 1×1 supercell the conditions leave
/// no force constant standing (the optical modes of the uncorrected
/// constants, near 870 and 2980 cm⁻¹ at this cutoff, go to zero), and the
/// job says so in a warning.
#[test]
fn a_sheet_with_the_invariance_conditions_is_the_library_call() {
    let (result, direct) = sheet_case([1, 1, 1]);
    assert_sheet_is_the_library_call(&result, &direct);
    let record = phonon_block(&result).invariance.as_ref().expect("record");
    assert!(record.relative_change > 0.9, "{}", record.relative_change);
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "PHONON_INVARIANCE_LARGE_CHANGE"),
        "{:?}",
        result.warnings
    );
}

/// **The same in a 2×2 supercell**, where the conditions correct rather
/// than annihilate. Ignored: about 110 s for the job and 85 s for the
/// direct call in debug (eight-atom sheets in 10 Å of vacuum).
#[test]
#[ignore = "about 200 s in debug; the 1×1 case holds the wiring"]
fn a_two_by_two_sheet_with_the_invariance_conditions_is_the_library_call() {
    let (result, direct) = sheet_case([2, 2, 1]);
    assert_sheet_is_the_library_call(&result, &direct);
}

/// **Absent keeps the identity; an empty block and its defaults spelled out
/// are one job; every non-default member is another.**
#[test]
fn the_new_members_are_opt_in_and_part_of_the_identity() {
    let base = json!({"supercell": [1, 1, 1], "mesh": [2, 2, 2], "broadening_ha": 2e-4});
    let id = |phonons: &Value| {
        workflow::plan(&spec(&job(phonons)), u64::MAX)
            .expect("plan")
            .run_id
    };
    let with = |member: &str, value: Value| {
        let mut block = base.clone();
        block[member] = value;
        block
    };
    let absent = id(&base);
    // The canonical document of a job without the members does not name them.
    let text = workflow::settings::canonical_spec(&spec(&job(&base)))
        .expect("canonical")
        .to_json()
        .expect("json");
    for member in [
        "regression",
        "invariance",
        "convergence",
        "qha",
        "tdep",
        "conductivity",
    ] {
        assert!(!text.contains(&format!("\"{member}\"")), "{member}: {text}");
    }

    let empty = id(&with("regression", json!({})));
    assert_ne!(empty, absent, "the fit is a different method");
    assert_eq!(
        empty,
        id(&with(
            "regression",
            json!({"design": "systematic", "orders": [{"order": 2}], "ridge": 0.0})
        ))
    );
    let random = id(&with("regression", json!({"design": "random", "count": 3})));
    assert_eq!(
        random,
        id(&with(
            "regression",
            json!({"design": "random", "count": 3, "pairs": true, "seed": 1,
                   "amplitude_bohr": phonons::force_constants::DEFAULT_STEP,
                   "orders": [{"order": 2}], "ridge": 0.0})
        ))
    );
    for (key, value) in [
        ("count", json!(4)),
        ("pairs", json!(false)),
        ("seed", json!(2)),
        ("amplitude_bohr", json!(0.02)),
        ("ridge", json!(1e-6)),
        (
            "orders",
            json!([{"order": 2}, {"order": 3, "cutoff_bohr": 5.0}]),
        ),
    ] {
        let mut changed = json!({"design": "random", "count": 3});
        changed[key] = value;
        assert_ne!(id(&with("regression", changed)), random, "{key}");
    }
    // The orders are written in ascending order, whatever order they came in.
    assert_eq!(
        id(&with(
            "regression",
            json!({"orders": [{"order": 3}, {"order": 2}]})
        )),
        id(&with(
            "regression",
            json!({"orders": [{"order": 2}, {"order": 3}]})
        ))
    );

    let rung = id(&with("convergence", json!({"amplitude_bohr": 0.02})));
    assert_ne!(rung, absent);
    assert_ne!(
        rung,
        id(&with("convergence", json!({"amplitude_bohr": 0.03})))
    );

    let sheet = |phonons: &Value| {
        workflow::plan(&spec(&sheet_job(phonons)), u64::MAX)
            .expect("plan")
            .run_id
    };
    let sheet_base = json!({"supercell": [1, 1, 1], "mesh": [2, 2, 1], "broadening_ha": 2e-4});
    let mut empty = sheet_base.clone();
    empty["invariance"] = json!({});
    let mut spelled = sheet_base.clone();
    spelled["invariance"] = json!({"acoustic_sum": true, "rotational": true, "equilibrium": true});
    let mut partial = sheet_base;
    partial["invariance"] = json!({"equilibrium": false});
    assert_eq!(sheet(&empty), sheet(&spelled));
    assert_ne!(sheet(&empty), sheet(&partial));
}

/// The error a job ends in, from the run, which the plan and the canonical
/// document must state identically.
fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ctx = Ctx::new();
    let ran = workflow::execute(&ctx, &spec).expect_err("refused before the run id exists");
    let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    let canonical = workflow::settings::canonical_spec(&spec).expect_err("no canonical");
    assert_eq!(ran.to_string(), planned.to_string());
    assert_eq!(ran.to_string(), canonical.to_string());
    ran
}

/// **Every misuse is refused by name**, at the plan and the run alike.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one refusal per member, read top to bottom"
)]
fn malformed_and_misplaced_members_are_refused_by_name() {
    let base = json!({"supercell": [1, 1, 1], "mesh": [2, 2, 2], "broadening_ha": 2e-4});
    let with = |member: &str, value: Value| {
        let mut block = base.clone();
        block[member] = value;
        job(&block)
    };
    for (document, field, words) in [
        (
            with("regression", json!({"design": "random"})),
            "cell.phonons.regression.count",
            "none is assumed",
        ),
        (
            with("regression", json!({"count": 3})),
            "cell.phonons.regression.count",
            "random",
        ),
        (
            with("regression", json!({"design": "latin"})),
            "cell.phonons.regression.design",
            "latin",
        ),
        (
            with("regression", json!({"orders": [{"order": 3}]})),
            "cell.phonons.regression.orders",
            "second order",
        ),
        (
            with(
                "regression",
                json!({"orders": [{"order": 2}, {"order": 2}]}),
            ),
            "cell.phonons.regression.orders",
            "at most once",
        ),
        (
            with("regression", json!({"orders": [{"order": 5}]})),
            "cell.phonons.regression.orders",
            "from 1 to 4",
        ),
        (
            with("regression", json!({"ridge": -1.0})),
            "cell.phonons.regression.ridge",
            "non-negative",
        ),
        (
            with(
                "regression",
                json!({"design": "random", "count": 2, "amplitude_bohr": 0.5}),
            ),
            "cell.phonons.regression.amplitude_bohr",
            "at most",
        ),
        (
            with("convergence", json!({"amplitude_bohr": 0.005})),
            "cell.phonons.convergence.amplitude_bohr",
            "the job's own amplitude",
        ),
        (
            with("convergence", json!({"amplitude_bohr": -0.01})),
            "cell.phonons.convergence.amplitude_bohr",
            "positive",
        ),
        (
            with("invariance", json!({})),
            "cell.phonons.invariance",
            "two-dimensional",
        ),
        (
            with(
                "conductivity",
                json!({"mesh": [2, 2, 2], "smearing_ha": 1e-4}),
            ),
            "cell.phonons.conductivity",
            "third-order",
        ),
    ] {
        let error = refused(&document);
        assert_eq!(error.code(), "INVALID_INPUT", "{field}: {error}");
        let text = error.to_string();
        assert!(text.contains(field), "{field}: {text}");
        assert!(text.contains(words), "{field}: {text}");
    }
    // A sheet: every condition off, a mesh along the open direction, and
    // the slab without the conditions, which is still refused.
    let sheet = |extra: Value| {
        let mut block = json!({"supercell": [1, 1, 1], "mesh": [2, 2, 1], "broadening_ha": 2e-4});
        for (key, value) in extra.as_object().expect("members") {
            block[key] = value.clone();
        }
        sheet_job(&block)
    };
    let error = refused(&sheet(
        json!({"invariance": {"acoustic_sum": false, "rotational": false, "equilibrium": false}}),
    ));
    assert!(error.to_string().contains("impose nothing"), "{error}");
    let error = refused(&sheet(json!({"invariance": {}, "mesh": [2, 2, 2]})));
    assert!(error.to_string().contains("cell.phonons.mesh"), "{error}");
    let error = refused(&sheet(json!({})));
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(
        error.to_string().contains("cell.phonons.invariance"),
        "{error}"
    );
    // The members on a DFPT job, and on a job that is not a phonon job.
    let mut dfpt = json!({"method": "dfpt", "q_grid": [1, 1, 1], "mesh": [2, 2, 2],
                          "broadening_ha": 2e-4, "regression": {}});
    dfpt.as_object_mut().expect("block").remove("supercell");
    let error = refused(&job(&dfpt));
    assert!(
        error.to_string().contains("cell.phonons.regression"),
        "{error}"
    );
    assert!(
        error.to_string().contains("finite displacement only"),
        "{error}"
    );
    let mut energy = with("regression", json!({}));
    energy["task"]["prop"] = json!("energy");
    let error = refused(&energy);
    assert!(error.to_string().contains("cell.phonons"), "{error}");
    // The conductivity's smearing has no default: a block without it is
    // not a document.
    let text = with("conductivity", json!({"mesh": [2, 2, 2]})).to_string();
    let error = JobSpec::from_json(&text).expect_err("no smearing");
    assert!(error.to_string().contains("smearing_ha"), "{error}");
}

//! Finite-temperature lattice dynamics through the job layer:
//! `cell.phonons.tdep` (effective force constants at a temperature by the
//! self-consistent sampling loop of `qemicore_opt::phonons::tdep`) and
//! `cell.phonons.conductivity` (the three-phonon relaxation-time thermal
//! conductivity of `qemicore_opt::phonons::conductivity`, from the second-
//! and third-order constants of `cell.phonons.regression`).
//!
//! Both are expensive with a real engine at useful sizes; what is held here
//! is the wiring, at the smallest settings that exercise it: the phonon
//! tests' silicon (3 Ha, Γ point, 1×1×1 supercell, the space group
//! detected), one configuration and its negative per TDEP iteration for two
//! iterations, and four random configurations with their negatives for a
//! fit of the second and third orders. Each job is the library call with the
//! closure the job builds, every number to the bit (the conductivity's
//! linewidths sum over triplets in a fixed order, so its tensors too).
//! None of the numbers is physical at this cutoff and supercell.

use std::cell::RefCell;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::cell::PhononResult;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::CalcResult;
use qemicore::common::units::{Energy, Length};
use qemicore::workflow;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_opt::cell::Operation;
use qemicore_opt::phonons::{self, Sample, conductivity, regression, tdep};
use qemicore_pbc::{Crystal, Lattice, Site, poscar};
use qemicore_pw::forces;
use qemicore_pw::scf::{self, Ground, Settings, Symmetry};
use serde_json::{Value, json};

/// Diamond-structure silicon, a = 5.43 Å, in the fcc primitive setting.
const SILICON: &str =
    "Si\n1.0\n0 2.715 2.715\n2.715 0 2.715\n2.715 2.715 0\nSi\n2\nDirect\n0 0 0\n0.25 0.25 0.25\n";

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

/// The closure the job builds, one cold chain of warm-started ground states.
struct Chain {
    species: Vec<u32>,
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
        let displaced = Crystal::new(ctx, lattice, [true; 3], sites)?;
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

/// The silicon crystal, its operations as the job detects them, the
/// method's crystal and the element table's masses.
fn silicon(
    ctx: &Ctx,
) -> (
    Crystal,
    Vec<Operation>,
    qemicore_opt::cell::Crystal,
    Vec<f64>,
) {
    let crystal = poscar::parse(ctx, SILICON, [true; 3]).expect("silicon");
    let detection = qemicore_pbc::spacegroup::detect(
        ctx,
        &crystal,
        Length::bohr(qemicore_pw::symmetry::TOLERANCE_BOHR),
        qemicore_pbc::spacegroup::SearchLimits::default(),
    )
    .expect("space group");
    let operations = detection
        .operations()
        .iter()
        .map(|op| Operation {
            rotation: op.rotation.map(|row| row.map(f64::from)),
            translation: op.translation,
        })
        .collect();
    let primitive = qemicore_opt::cell::Crystal {
        lattice: crystal.lattice().vectors_bohr(),
        fractional: crystal.sites().iter().map(|s| s.fractional).collect(),
        species: crystal.sites().iter().map(|s| s.z).collect(),
    };
    let masses = crystal
        .sites()
        .iter()
        .map(|s| qemicore::mol::element::mass(s.z).expect("mass"))
        .collect();
    (crystal, operations, primitive, masses)
}

/// **A TDEP job is `tdep::run` from the job's harmonic force constants**,
/// with the closure the job builds: every iteration and the effective modes
/// at the zone centre to the bit.
#[test]
fn a_tdep_job_is_the_sampling_loop_from_the_harmonic_force_constants() {
    let ctx = Ctx::new();
    let document = job(&json!({
        "supercell": [1, 1, 1], "mesh": [2, 2, 2], "broadening_ha": 2e-4, "symmetry": "detect",
        "tdep": {"temperature_k": 300.0, "count": 1, "max_iterations": 2, "tolerance_cm1": 1e-6}
    }));
    let result = run(&document);
    let block = phonon_block(&result);
    let record = block.tdep.as_ref().expect("the TDEP record");

    let (crystal, operations, primitive, masses) = silicon(&ctx);
    let harmonic = {
        let chain = Chain::new(&crystal);
        phonons::symmetric::run(
            &ctx,
            &primitive,
            &masses,
            &phonons::force_constants::Settings::diagonal([1, 1, 1]),
            &operations,
            |ctx, request: &phonons::Request<'_>| {
                chain.sample(ctx, request.lattice, request.fractional)
            },
        )
        .expect("harmonic")
        .force_constants
    };
    let mut settings =
        tdep::Settings::new(phonons::supercell::diagonal_matrix([1, 1, 1]), 300.0, 1);
    settings.max_iterations = 2;
    settings.tolerance = 1e-6 / phonons::WAVENUMBERS_PER_HARTREE;
    let chain = Chain::new(&crystal);
    let effective = tdep::run(
        &ctx,
        &primitive,
        &masses,
        &settings,
        &operations,
        &harmonic,
        |ctx, request: &regression::Request<'_>| {
            chain.sample(ctx, request.lattice, request.fractional)
        },
    )
    .expect("tdep");
    let gamma = phonons::dynamical::solve(
        &ctx,
        effective.fitted.second.as_ref().expect("second order"),
        [0.0; 3],
    )
    .expect("modes");
    assert_eq!(record.iterations.len(), 2);
    assert_eq!(record.iterations.len(), effective.iterations.len());
    for (iteration, library) in record.iterations.iter().zip(&effective.iterations) {
        assert_eq!(iteration.change_ha.to_bits(), library.change.to_bits());
        assert_eq!(iteration.lowest_ha.to_bits(), library.lowest.to_bits());
        assert_eq!(iteration.configurations, 2);
    }
    assert_eq!(bits(&record.gamma.frequencies_ha), bits(&gamma.frequencies));
    assert_eq!(record.evaluations, 4);
    assert_eq!(record.report.design, "sampled");
    assert!(
        !record.converged,
        "a tolerance of 1e-6 cm⁻¹ is not met in two iterations"
    );
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "PHONON_TDEP_NOT_CONVERGED"),
        "{:?}",
        result.warnings
    );
    println!(
        "TDEP at 300 K: changes {:?} cm⁻¹, effective Γ {:?} cm⁻¹ (harmonic {:?})",
        record
            .iterations
            .iter()
            .map(|i| i.change_ha * phonons::WAVENUMBERS_PER_HARTREE)
            .collect::<Vec<_>>(),
        record.gamma.wavenumbers_cm1,
        block.gamma.wavenumbers_cm1
    );
}

/// **A conductivity job is `conductivity::run` on the regression's second
/// and third orders**, the tensors to the bit.
#[test]
fn a_conductivity_job_is_the_relaxation_time_conductivity_of_the_fit() {
    let ctx = Ctx::new();
    let document = job(&json!({
        "supercell": [1, 1, 1], "mesh": [2, 2, 2], "broadening_ha": 2e-4, "symmetry": "detect",
        "regression": {"design": "random", "count": 4, "amplitude_bohr": 0.02,
                       "orders": [{"order": 2}, {"order": 3}]},
        "conductivity": {"mesh": [2, 2, 2], "smearing_ha": 2e-4, "temperatures_k": [300.0],
                         "wigner": true}
    }));
    let result = run(&document);
    let block = phonon_block(&result);
    let record = block.conductivity.as_ref().expect("the conductivity");
    let report = block.regression.as_ref().expect("the fit report");
    assert_eq!(report.orders.len(), 2);
    assert!(report.orders[1].entries.is_some_and(|n| n > 0));

    let (crystal, operations, primitive, masses) = silicon(&ctx);
    let chain = Chain::new(&crystal);
    let fitted = regression::run(
        &ctx,
        &primitive,
        &masses,
        &regression::Settings {
            supercell: phonons::supercell::diagonal_matrix([1, 1, 1]),
            orders: vec![
                regression::Order {
                    order: 2,
                    cutoff: None,
                },
                regression::Order {
                    order: 3,
                    cutoff: None,
                },
            ],
            correct_acoustic_sum: true,
            ridge: 0.0,
        },
        &operations,
        &regression::Design::Random {
            amplitude: 0.02,
            count: 4,
            pairs: true,
            seed: 1,
        },
        |ctx, request: &regression::Request<'_>| {
            chain.sample(ctx, request.lattice, request.fractional)
        },
    )
    .expect("regression");
    let mut settings = conductivity::Settings::new([2, 2, 2], vec![300.0], 2e-4);
    settings.wigner = true;
    let direct = conductivity::run(
        &ctx,
        fitted.second.as_ref().expect("second"),
        &fitted.higher[0],
        &settings,
    )
    .expect("conductivity");
    let flat = |t: &[[[f64; 3]; 3]]| {
        t.iter()
            .flat_map(|m| m.iter().flatten().map(|x| x.to_bits()))
            .collect::<Vec<_>>()
    };
    assert_eq!(flat(&record.kappa_w_per_m_k), flat(&direct.kappa));
    assert_eq!(
        record.coherence_w_per_m_k.as_deref().map(flat),
        direct.coherence.as_deref().map(flat)
    );
    assert_eq!(record.excluded_modes, direct.excluded_modes);
    assert_eq!(record.unscattered_modes, direct.unscattered_modes);
    assert_eq!(record.omitted, direct.omitted);
    assert_eq!(block.evaluations, 8);
    println!(
        "κ(300 K) {:?} W/(m K), coherence {:?}, excluded {}, unscattered {}",
        record.kappa_w_per_m_k[0],
        record.coherence_w_per_m_k,
        record.excluded_modes,
        record.unscattered_modes
    );
}

/// **Absent keeps the identity; defaults spelled out are the same job; every
/// control is part of it.**
#[test]
fn tdep_and_conductivity_are_opt_in_and_part_of_the_identity() {
    let base = json!({"supercell": [1, 1, 1], "mesh": [2, 2, 2], "broadening_ha": 2e-4,
                      "temperatures_k": [0.0, 300.0]});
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
    let tdep = id(&with("tdep", json!({"temperature_k": 300.0, "count": 2})));
    assert_ne!(tdep, id(&base));
    assert_eq!(
        tdep,
        id(&with(
            "tdep",
            json!({"temperature_k": 300.0, "count": 2, "max_iterations": 20, "mixing": 0.5,
                   "tolerance_cm1": 1.0, "pairs": true, "quantum": true, "floor_cm1": 20.0,
                   "seed": 1})
        ))
    );
    for (key, value) in [
        ("temperature_k", json!(400.0)),
        ("count", json!(3)),
        ("max_iterations", json!(5)),
        ("mixing", json!(0.3)),
        ("tolerance_cm1", json!(0.5)),
        ("pairs", json!(false)),
        ("quantum", json!(false)),
        ("floor_cm1", json!(10.0)),
        ("seed", json!(9)),
    ] {
        let mut changed = json!({"temperature_k": 300.0, "count": 2});
        changed[key] = value;
        assert_ne!(id(&with("tdep", changed)), tdep, "{key}");
    }

    let fit = json!({"design": "random", "count": 4, "orders": [{"order": 2}, {"order": 3}]});
    let mut block = with("regression", fit);
    block["conductivity"] = json!({"mesh": [2, 2, 2], "smearing_ha": 2e-4});
    let kappa = id(&block);
    let mut spelled = block.clone();
    spelled["conductivity"] =
        json!({"mesh": [2, 2, 2], "smearing_ha": 2e-4, "temperatures_k": [300.0], "wigner": false});
    assert_eq!(
        kappa,
        id(&spelled),
        "the default temperatures are the positive ones"
    );
    for (key, value) in [
        ("mesh", json!([3, 3, 3])),
        ("smearing_ha", json!(3e-4)),
        ("temperatures_k", json!([200.0])),
        ("wigner", json!(true)),
    ] {
        let mut changed = block.clone();
        changed["conductivity"][key] = value;
        assert_ne!(id(&changed), kappa, "{key}");
    }
}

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
fn malformed_tdep_and_conductivity_requests_are_refused_by_name() {
    let base = json!({"supercell": [1, 1, 1], "mesh": [2, 2, 2], "broadening_ha": 2e-4});
    let fit = json!({"design": "random", "count": 4, "orders": [{"order": 2}, {"order": 3}]});
    let with = |members: Value| {
        let mut block = base.clone();
        for (key, value) in members.as_object().expect("members") {
            block[key] = value.clone();
        }
        job(&block)
    };
    for (document, field, words) in [
        (
            with(json!({"tdep": {"temperature_k": 300.0, "count": 0}})),
            "cell.phonons.tdep.count",
            "between 1",
        ),
        (
            with(json!({"tdep": {"temperature_k": -1.0, "count": 1}})),
            "cell.phonons.tdep.temperature_k",
            "non-negative",
        ),
        (
            with(json!({"tdep": {"temperature_k": 0.0, "count": 1, "quantum": false}})),
            "cell.phonons.tdep.temperature_k",
            "classical",
        ),
        (
            with(json!({"tdep": {"temperature_k": 300.0, "count": 1, "mixing": 1.5}})),
            "cell.phonons.tdep.mixing",
            "(0, 1]",
        ),
        (
            with(json!({"tdep": {"temperature_k": 300.0, "count": 1, "max_iterations": 0}})),
            "cell.phonons.tdep.max_iterations",
            "between 1",
        ),
        (
            with(json!({"tdep": {"temperature_k": 300.0, "count": 1, "tolerance_cm1": 0.0}})),
            "cell.phonons.tdep.tolerance_cm1",
            "positive",
        ),
        (
            with(
                json!({"regression": fit, "conductivity": {"mesh": [2, 2, 2], "smearing_ha": 0.0}}),
            ),
            "cell.phonons.conductivity.smearing_ha",
            "none is assumed",
        ),
        (
            with(
                json!({"regression": fit, "conductivity": {"mesh": [0, 2, 2], "smearing_ha": 1e-4}}),
            ),
            "cell.phonons.conductivity.mesh",
            "at least 1",
        ),
        (
            with(
                json!({"regression": fit, "conductivity": {"mesh": [17, 17, 17], "smearing_ha": 1e-4}}),
            ),
            "cell.phonons.conductivity.mesh",
            "4096",
        ),
        (
            with(
                json!({"regression": fit, "conductivity": {"mesh": [2, 2, 2], "smearing_ha": 1e-4, "temperatures_k": [0.0]}}),
            ),
            "cell.phonons.conductivity.temperatures_k",
            "positive",
        ),
        (
            with(
                json!({"temperatures_k": [0.0], "regression": fit, "conductivity": {"mesh": [2, 2, 2], "smearing_ha": 1e-4}}),
            ),
            "cell.phonons.conductivity.temperatures_k",
            "of which there are none",
        ),
        (
            with(
                json!({"regression": {"design": "random", "count": 4}, "conductivity": {"mesh": [2, 2, 2], "smearing_ha": 1e-4}}),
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
}

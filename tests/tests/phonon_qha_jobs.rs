//! The quasi-harmonic approximation through the job layer:
//! `cell.phonons.qha` on a plane-wave phonon job, driving
//! `qemicore_opt::phonons::qha` over a scan of volumes, each relaxed in its
//! held cell and given its phonons by the job's own method.
//!
//! What is held here is the wiring: the states are `qha::run` on the
//! volumes, energies and thermodynamics the job records, to the bit; one
//! volume's phonons are the library's at the scaled structure; the block is
//! opt-in and part of the identity; and its misuse is refused by name. The
//! cell is the phonon tests' silicon (3 Ha, Γ point, 1×1×1 supercell, the
//! space group detected), whose internal coordinates the space group fixes,
//! so each relaxation stops at its start. At this cutoff the equilibrium
//! volume is not silicon's; the scan brackets the cutoff's own minimum.

use std::cell::RefCell;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::cell::{PhononResult, PhononThermodynamics};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::CalcResult;
use qemicore::common::units::{Energy, Length};
use qemicore::workflow;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_opt::cell::{GPA_PER_ATOMIC_PRESSURE, Operation};
use qemicore_opt::phonons::{self, Sample, qha, thermo};
use qemicore_pbc::{Crystal, Lattice, Site, poscar};
use qemicore_pw::forces;
use qemicore_pw::scf::{self, Ground, Settings, Symmetry};
use serde_json::{Value, json};

/// Diamond-structure silicon, a = 5.43 Å, in the fcc primitive setting.
const SILICON: &str =
    "Si\n1.0\n0 2.715 2.715\n2.715 0 2.715\n2.715 2.715 0\nSi\n2\nDirect\n0 0 0\n0.25 0.25 0.25\n";

/// The scan: fractions of the input volume. At 3 Ha the static energy still
/// falls with the volume across the whole admitted range (the fixed cutoff
/// gives a larger cell more plane waves), so the scan is held at
/// [`PRESSURE_GPA`], which puts the minimum of `E + F + pV` inside it.
const RANGE: [f64; 2] = [0.9, 1.1];
/// The external pressure of the scan, GPa.
const PRESSURE_GPA: f64 = 25.0;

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

fn scan_job() -> Value {
    job(&json!({
        "supercell": [1, 1, 1], "mesh": [2, 2, 2], "broadening_ha": 2e-4, "symmetry": "detect",
        "temperatures_k": [0.0, 100.0, 300.0],
        "qha": {"volume_range": RANGE, "volume_count": 5, "pressure_gpa": PRESSURE_GPA}
    }))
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

/// The library's thermodynamics from a record of them: every member `qha`
/// reads.
fn thermodynamics(record: &PhononThermodynamics) -> thermo::Thermodynamics {
    thermo::Thermodynamics {
        zero_point_energy: record.zero_point_energy_ha,
        states: record
            .states
            .iter()
            .map(|s| thermo::State {
                temperature: s.temperature_k,
                free_energy: s.free_energy_ha,
                internal_energy: s.internal_energy_ha,
                entropy: s.entropy_ha_per_k,
                heat_capacity: s.heat_capacity_ha_per_k,
            })
            .collect(),
        modes: 6,
        points: record.points,
        zero_modes: record.zero_modes,
        imaginary_modes: record.imaginary_modes,
        lowest_imaginary: record.lowest_imaginary_ha,
        zero_wavenumber: record.zero_wavenumber_cm1,
        omitted: Vec::new(),
    }
}

/// **The states are `qha::run` on the recorded volumes, and a volume's
/// phonons are the library's at the scaled structure.**
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "the scan, the states against qha::run, then one volume against phonons::run"
)]
fn a_scan_is_qha_run_on_the_phonons_of_each_volume() {
    let ctx = Ctx::new();
    let document = scan_job();
    let CostEstimate::NotYet { not_yet } = workflow::plan(&spec(&document), u64::MAX)
        .expect("plan")
        .cost
    else {
        panic!("a phonon plan states no time");
    };
    assert!(not_yet.contains("phonons at 5 volumes"), "{not_yet}");
    let start = std::time::Instant::now();
    let result = workflow::execute(&ctx, &spec(&document)).expect("a result");
    println!("scan job: {:?}", start.elapsed());
    assert!(result.error.is_none(), "{:?}", result.error);
    let scan = phonon_block(&result).qha.as_ref().expect("the scan");
    for volume in &scan.volumes {
        println!(
            "V {:.3} Bohr³: E {:.8} Ha, F(300 K) {:.6e} Ha, Γ {:?} cm⁻¹, imaginary {}",
            volume.volume_bohr3,
            volume.energy_ha,
            volume.thermodynamics.states[2].free_energy_ha,
            volume.gamma.wavenumbers_cm1,
            volume.thermodynamics.imaginary_modes
        );
    }
    assert!(scan.refused.is_none(), "{:?}", scan.refused);
    assert_eq!(scan.volumes.len(), 5);
    let crystal = poscar::parse(&ctx, SILICON, [true; 3]).expect("silicon");
    let v0 = crystal.lattice().volume_bohr3();
    assert!((scan.volumes[0].volume_bohr3 / v0 - RANGE[0]).abs() < 1e-12);
    assert!((scan.volumes[4].volume_bohr3 / v0 - RANGE[1]).abs() < 1e-12);
    for volume in &scan.volumes {
        assert!(volume.relaxed);
        assert_eq!(volume.evaluations, 1, "the space group reduced the scheme");
    }

    // The states, from the job's own records.
    let thermos: Vec<thermo::Thermodynamics> = scan
        .volumes
        .iter()
        .map(|v| thermodynamics(&v.thermodynamics))
        .collect();
    let points: Vec<qha::Volume<'_>> = scan
        .volumes
        .iter()
        .zip(&thermos)
        .map(|(v, t)| qha::Volume {
            volume: v.volume_bohr3,
            energy: v.energy_ha,
            thermodynamics: t,
        })
        .collect();
    let direct = qha::run(
        &ctx,
        &points,
        &qha::Settings {
            pressure: PRESSURE_GPA / GPA_PER_ATOMIC_PRESSURE,
        },
    )
    .expect("qha");
    assert_eq!(scan.pressure_gpa.to_bits(), PRESSURE_GPA.to_bits());
    assert_eq!(scan.states.len(), 3);
    for (state, library) in scan.states.iter().zip(&direct.states) {
        assert_eq!(state.volume_bohr3.to_bits(), library.volume.to_bits());
        assert_eq!(
            state.gibbs_energy_ha.to_bits(),
            library.gibbs_energy.to_bits()
        );
        assert_eq!(
            state.bulk_modulus_gpa.to_bits(),
            (library.bulk_modulus * GPA_PER_ATOMIC_PRESSURE).to_bits()
        );
        assert_eq!(
            state.thermal_expansion_per_k.to_bits(),
            library.thermal_expansion.to_bits()
        );
        assert_eq!(
            state.heat_capacity_pressure_ha_per_k.to_bits(),
            library.heat_capacity_pressure.to_bits()
        );
        assert_eq!(state.gruneisen.to_bits(), library.gruneisen.to_bits());
        println!(
            "T {} K: V {:.4} Bohr³, B {:.2} GPa, B' {:.3}, α {:.3e}/K, Cp {:.4e} Ha/K, γ {:.3}",
            state.temperature_k,
            state.volume_bohr3,
            state.bulk_modulus_gpa,
            state.bulk_derivative,
            state.thermal_expansion_per_k,
            state.heat_capacity_pressure_ha_per_k,
            state.gruneisen
        );
    }
    assert_eq!(scan.omitted.len(), qha::OMITTED.len());

    // The first volume's phonons: the library's at the scaled structure,
    // whose atoms the space group holds where they are.
    let scale = scan.volumes[0].scale;
    let lattice = Lattice::new(
        crystal
            .lattice()
            .vectors_bohr()
            .map(|v| v.map(|x| Length::bohr(x * scale))),
    )
    .expect("lattice");
    let scaled = Crystal::new(
        &ctx,
        lattice,
        [true; 3],
        crystal
            .sites()
            .iter()
            .map(|s| Site {
                z: s.z,
                fractional: s.fractional,
            })
            .collect(),
    )
    .expect("scaled");
    let detection = qemicore_pbc::spacegroup::detect(
        &ctx,
        &scaled,
        Length::bohr(qemicore_pw::symmetry::TOLERANCE_BOHR),
        qemicore_pbc::spacegroup::SearchLimits::default(),
    )
    .expect("space group");
    let mut settings = phonons::Settings::new(
        phonons::supercell::diagonal_matrix([1, 1, 1]),
        [2, 2, 2],
        2e-4,
    );
    settings.temperatures = vec![0.0, 100.0, 300.0];
    settings.symmetry = detection
        .operations()
        .iter()
        .map(|op| Operation {
            rotation: op.rotation.map(|row| row.map(f64::from)),
            translation: op.translation,
        })
        .collect();
    let mut engine = Settings::new(Energy::hartree(3.0), [1, 1, 1]);
    engine.allow_low_cutoff = true;
    engine.extra_bands = 1;
    engine.symmetry = Symmetry::TimeReversal;
    let species: Vec<u32> = scaled.sites().iter().map(|s| s.z).collect();
    let masses: Vec<f64> = species
        .iter()
        .map(|&z| qemicore::mol::element::mass(z).expect("mass"))
        .collect();
    let primitive = qemicore_opt::cell::Crystal {
        lattice: scaled.lattice().vectors_bohr(),
        fractional: scaled.sites().iter().map(|s| s.fractional).collect(),
        species: species.clone(),
    };
    let previous: RefCell<Option<Ground>> = RefCell::new(None);
    let library = phonons::run(
        &ctx,
        &primitive,
        &masses,
        &settings,
        |ctx, request: &phonons::Request<'_>| -> qemicore::common::Result<Sample> {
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
    assert_eq!(
        bits(&scan.volumes[0].gamma.frequencies_ha),
        bits(&library.gamma.frequencies)
    );
}

/// **A minimum outside the scan is reported, not extrapolated**: at zero
/// pressure the free energy of this cutoff falls across the scan, so the
/// job keeps its volumes, reports no state, says why and warns; the job
/// itself succeeds. Without relaxation, one primitive ground state per
/// volume.
#[test]
fn a_minimum_outside_the_scan_is_reported_and_not_extrapolated() {
    let document = job(&json!({
        "supercell": [1, 1, 1], "mesh": [2, 2, 2], "broadening_ha": 2e-4, "symmetry": "detect",
        "qha": {"volume_range": RANGE, "volume_count": 4, "relax": false}
    }));
    let start = std::time::Instant::now();
    let result = workflow::execute(&Ctx::new(), &spec(&document)).expect("a result");
    println!("unbracketed scan job: {:?}", start.elapsed());
    assert!(result.error.is_none(), "{:?}", result.error);
    let scan = phonon_block(&result).qha.as_ref().expect("the scan");
    assert_eq!(scan.volumes.len(), 4);
    assert!(scan.states.is_empty());
    let reason = scan.refused.as_deref().expect("a refusal");
    assert!(reason.contains("outside the sampled volumes"), "{reason}");
    assert!(
        scan.volumes
            .iter()
            .all(|v| !v.relaxed && v.relaxation_evaluations == 1)
    );
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "PHONON_QHA_REFUSED" && w.message.contains(reason)),
        "{:?}",
        result.warnings
    );
}

/// **Absent keeps the identity; an empty-defaults block and its defaults
/// spelled out are one job; the volumes and every control are part of it.**
#[test]
fn the_scan_is_opt_in_and_part_of_the_identity() {
    let base = json!({"supercell": [1, 1, 1], "mesh": [2, 2, 2], "broadening_ha": 2e-4});
    let id = |phonons: &Value| {
        workflow::plan(&spec(&job(phonons)), u64::MAX)
            .expect("plan")
            .run_id
    };
    let with = |qha: Value| {
        let mut block = base.clone();
        block["qha"] = qha;
        block
    };
    let minimal = id(&with(json!({"volume_range": RANGE, "volume_count": 5})));
    assert_ne!(minimal, id(&base));
    assert_eq!(
        minimal,
        id(&with(json!({
            "volume_range": RANGE, "volume_count": 5, "pressure_gpa": 0.0, "relax": true,
            "max_force_ha_per_bohr": qemicore_opt::cell::MAX_FORCE
        })))
    );
    for (key, value) in [
        ("volume_count", json!(6)),
        ("volume_range", json!([0.92, 1.1])),
        ("pressure_gpa", json!(1.0)),
        ("relax", json!(false)),
        ("max_force_ha_per_bohr", json!(1e-4)),
    ] {
        let mut changed = json!({"volume_range": RANGE, "volume_count": 5});
        changed[key] = value;
        assert_ne!(id(&with(changed)), minimal, "{key}");
    }
    // Explicit volumes are written in ascending order.
    assert_eq!(
        id(&with(
            json!({"volumes_bohr3": [270.0, 260.0, 280.0, 290.0]})
        )),
        id(&with(
            json!({"volumes_bohr3": [260.0, 270.0, 280.0, 290.0]})
        ))
    );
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
fn malformed_scans_are_refused_by_name() {
    let base = json!({"supercell": [1, 1, 1], "mesh": [2, 2, 2], "broadening_ha": 2e-4});
    let with = |qha: Value, extra: Option<(&str, Value)>| {
        let mut block = base.clone();
        block["qha"] = qha;
        if let Some((key, value)) = extra {
            block[key] = value;
        }
        job(&block)
    };
    for (document, field, words) in [
        (
            with(json!({"volume_range": RANGE, "volume_count": 3}), None),
            "cell.phonons.qha.volume_count",
            "between 4",
        ),
        (
            with(json!({"volume_range": [1.1, 0.9], "volume_count": 5}), None),
            "cell.phonons.qha.volume_range",
            "increasing",
        ),
        (
            with(json!({"volume_range": [0.2, 1.1], "volume_count": 5}), None),
            "cell.phonons.qha.volume_range",
            "within",
        ),
        (
            with(json!({"volume_range": RANGE}), None),
            "cell.phonons.qha.volumes_bohr3",
            "one of the two",
        ),
        (
            with(
                json!({"volumes_bohr3": [260.0, 270.0, 280.0, 290.0], "volume_range": RANGE, "volume_count": 4}),
                None,
            ),
            "cell.phonons.qha.volumes_bohr3",
            "one of the two",
        ),
        (
            with(json!({"volumes_bohr3": [260.0, 260.0, 280.0, 290.0]}), None),
            "cell.phonons.qha.volumes_bohr3",
            "distinct",
        ),
        (
            with(
                json!({"volume_range": RANGE, "volume_count": 5, "relax": false, "max_force_ha_per_bohr": 1e-4}),
                None,
            ),
            "cell.phonons.qha.max_force_ha_per_bohr",
            "relax = false",
        ),
        (
            with(
                json!({"volume_range": RANGE, "volume_count": 5}),
                Some(("convergence", json!({"amplitude_bohr": 0.02}))),
            ),
            "cell.phonons.convergence",
            "beside cell.phonons.qha",
        ),
        (
            with(
                json!({"volume_range": RANGE, "volume_count": 5}),
                Some(("tdep", json!({"temperature_k": 300.0, "count": 1}))),
            ),
            "cell.phonons.tdep",
            "beside cell.phonons.qha",
        ),
    ] {
        let error = refused(&document);
        assert_eq!(error.code(), "INVALID_INPUT", "{field}: {error}");
        let text = error.to_string();
        assert!(text.contains(field), "{field}: {text}");
        assert!(text.contains(words), "{field}: {text}");
    }
}

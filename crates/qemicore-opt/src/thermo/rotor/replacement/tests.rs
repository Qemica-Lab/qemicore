use super::*;
use crate::thermo::{EntropyModel, rotor};
use qemicore_common::units::{BOLTZMANN_HARTREE_PER_KELVIN, Energy, WAVENUMBERS_PER_HARTREE};
use qemicore_mol::{Atom, geometry::Point};

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(0., 1.4, 1.1)).unwrap(),
            Atom::new("H", Point::bohr(0., -1.4, 1.1)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap()
}

fn spectrum(offset: f64) -> Spectrum {
    rotor::run(
        &Ctx::new(),
        1000.,
        rotor::Fourier {
            offset: Energy::hartree(offset),
            coefficients: &[],
        },
        16,
        1,
    )
    .unwrap()
}

fn evaluate(
    ctx: &Ctx,
    frequencies: &[f64],
    conditions: Conditions,
    selected: &[Replacement<'_>],
) -> Result<Corrected> {
    run(
        ctx,
        &water(),
        MolecularGroup::Cnv(2),
        frequencies,
        1,
        conditions,
        selected,
    )
}

fn ordinary(frequencies: &[f64], conditions: Conditions) -> Thermochemistry {
    thermo::run(
        &Ctx::new(),
        &water(),
        MolecularGroup::Cnv(2),
        frequencies,
        1,
        conditions,
    )
    .unwrap()
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-14, "{a} vs {b}");
}

fn totals(result: &Corrected) -> [u64; 5] {
    [
        result.ground_energy_correction,
        result.thermal_energy,
        result.enthalpy,
        result.entropy,
        result.gibbs,
    ]
    .map(f64::to_bits)
}

#[test]
fn selected_mode_is_removed_before_both_entropy_models_and_independent_scales() {
    let ctx = Ctx::new();
    let s = spectrum(0.003);
    let raw = [40., 1200., 3100.];
    let original_bits = raw.map(f64::to_bits);
    for entropy_model in [EntropyModel::Harmonic, EntropyModel::QuasiRrho] {
        for scaled in [false, true] {
            let mut conditions = Conditions {
                entropy_model,
                ..Conditions::default()
            };
            if scaled {
                conditions.frequency_scale = 0.91;
                conditions.zpe_scale = Some(0.83);
                conditions.thermal_scale = Some(1.1);
                conditions.entropy_scale = Some(0.7);
            }
            let result = evaluate(
                &ctx,
                &raw,
                conditions,
                &[Replacement {
                    mode: 0,
                    spectrum: &s,
                }],
            )
            .unwrap();
            let remaining = ordinary(&[0., raw[1], raw[2]], conditions);
            let full = ordinary(&raw, conditions);
            assert_eq!(format!("{:?}", result.harmonic), format!("{remaining:?}"));
            let t = s.thermal(&ctx, conditions.temperature).unwrap();
            close(
                result.ground_energy_correction,
                remaining.zero_point_energy + t.ground_energy,
            );
            close(result.thermal_energy, remaining.thermal_energy + t.energy);
            close(result.enthalpy, remaining.enthalpy + t.energy);
            close(result.entropy, remaining.entropy.total() + t.entropy);
            close(
                result.gibbs,
                result.enthalpy - conditions.temperature * result.entropy,
            );
            close(
                result.enthalpy - result.thermal_energy,
                BOLTZMANN_HARTREE_PER_KELVIN * conditions.temperature,
            );
            let zpe = 0.5 * raw[0] * conditions.zpe_scale.unwrap_or(conditions.frequency_scale)
                / WAVENUMBERS_PER_HARTREE;
            let quantum = raw[0]
                * conditions
                    .thermal_scale
                    .unwrap_or(conditions.frequency_scale)
                / WAVENUMBERS_PER_HARTREE;
            let occupation = quantum
                / (quantum / (BOLTZMANN_HARTREE_PER_KELVIN * conditions.temperature)).exp_m1();
            close(
                result.ground_energy_correction,
                full.zero_point_energy - zpe + t.ground_energy,
            );
            close(
                result.thermal_energy,
                full.thermal_energy - zpe - occupation + t.energy,
            );
            assert_eq!(full.low_frequencies.len(), 1);
            assert!(result.harmonic.low_frequencies.is_empty());
            assert_eq!(result.rotors.len(), 1);
            let record = &result.rotors[0];
            assert_eq!(record.mode, 0);
            assert_eq!(record.raw_wavenumber_cm1.to_bits(), raw[0].to_bits());
            assert_eq!(record.cutoff, s.cutoff());
            assert_eq!(record.symmetry, 1);
            assert_eq!(
                record.potential_offset_hartree.to_bits(),
                0.003_f64.to_bits()
            );
            assert_eq!(
                record.eigenpair_residual_hartree.to_bits(),
                s.residual().to_bits()
            );
        }
    }
    assert_eq!(raw.map(f64::to_bits), original_bits);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn multiple_replacements_have_canonical_order_and_distinct_energy_reference() {
    let ctx = Ctx::new();
    let first = spectrum(-0.1);
    let second = spectrum(0.003);
    let selected = [
        Replacement {
            mode: 1,
            spectrum: &second,
        },
        Replacement {
            mode: 0,
            spectrum: &first,
        },
    ];
    let a = evaluate(&ctx, &[50., 80., 3000.], Conditions::default(), &selected).unwrap();
    let b = evaluate(
        &ctx,
        &[50., 80., 3000.],
        Conditions::default(),
        &[selected[1], selected[0]],
    )
    .unwrap();
    assert_eq!(totals(&a), totals(&b));
    assert_eq!(format!("{:?}", a.rotors), format!("{:?}", b.rotors));
    assert_eq!(a.rotors.iter().map(|r| r.mode).collect::<Vec<_>>(), [0, 1]);
    assert!(a.harmonic.zero_point_energy > 0.);
    assert!(a.ground_energy_correction < 0.);
    close(
        a.ground_energy_correction,
        a.harmonic.zero_point_energy - 0.1 + 0.003,
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn empty_selections_preserve_ordinary_numerical_bits() {
    for entropy_model in [EntropyModel::Harmonic, EntropyModel::QuasiRrho] {
        let conditions = Conditions {
            entropy_model,
            ..Conditions::default()
        };
        let original = ordinary(&[-100., 0., 3000.], conditions);
        let result = evaluate(&Ctx::new(), &[-100., 0., 3000.], conditions, &[]).unwrap();
        assert_eq!(format!("{:?}", result.harmonic), format!("{original:?}"));
        assert_eq!(
            totals(&result),
            [
                original.zero_point_energy,
                original.thermal_energy,
                original.enthalpy,
                original.entropy.total(),
                original.gibbs
            ]
            .map(f64::to_bits)
        );
        assert!(result.rotors.is_empty());
    }
}

#[test]
fn explicit_masses_preserve_native_symmetry_and_do_not_rescale_supplied_rotors() {
    let mol = water();
    let masses = [16., 1., 2.];
    let s = spectrum(0.);
    let selected = [Replacement {
        mode: 0,
        spectrum: &s,
    }];
    let planner = Ctx::new();
    let bytes = workspace_bytes_with_masses(&planner, &mol, &masses, 3, 1).unwrap();
    assert_eq!(planner.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(bytes);
    let result = run_with_masses(
        &ctx,
        &mol,
        &[50., 1200., 3100.],
        1,
        Conditions::default(),
        &masses,
        &selected,
    )
    .unwrap();
    let remaining = thermo::run_with_masses(
        &Ctx::new(),
        &mol,
        &[0., 1200., 3100.],
        1,
        Conditions::default(),
        &masses,
    )
    .unwrap();
    assert_eq!(format!("{:?}", result.harmonic), format!("{remaining:?}"));
    assert_eq!(result.harmonic.symmetry_number, Some(1));
    let thermal = s.thermal(&ctx, Conditions::default().temperature).unwrap();
    assert_eq!(
        result.rotors[0].thermal.energy.to_bits(),
        thermal.energy.to_bits()
    );
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        run_with_masses(
            &short,
            &mol,
            &[50., 1200., 3100.],
            1,
            Conditions::default(),
            &masses,
            &selected
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
}

#[test]
fn workspace_admission_is_exact_and_respects_existing_owners_and_domain_bounds() {
    let bytes = workspace_bytes(3, 3, 1).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let s = spectrum(0.);
    let selected = [Replacement {
        mode: 0,
        spectrum: &s,
    }];
    evaluate(&ctx, &[50., 1200., 3100.], Conditions::default(), &selected).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        evaluate(&ctx, &[50., 1200., 3100.], Conditions::default(), &selected)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 1);
    drop(held);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        evaluate(
            &short,
            &[50., 1200., 3100.],
            Conditions::default(),
            &selected
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    for (atoms, modes, count) in [
        (0, 0, 0),
        (129, 3, 1),
        (3, 385, 1),
        (128, 384, 65),
        (3, 3, 4),
    ] {
        assert!(workspace_bytes(atoms, modes, count).is_err());
    }
}

#[test]
fn invalid_selections_conditions_composed_overflow_and_cancellation_release_memory() {
    let ctx = Ctx::new();
    let s = spectrum(0.);
    let selected = Replacement {
        mode: 0,
        spectrum: &s,
    };
    assert!(
        evaluate(
            &ctx,
            &[50., 1200., 3100.],
            Conditions::default(),
            &[selected, selected]
        )
        .is_err()
    );
    assert!(
        evaluate(
            &ctx,
            &[50., 1200., 3100.],
            Conditions::default(),
            &[Replacement {
                mode: 3,
                spectrum: &s
            }]
        )
        .is_err()
    );
    for raw in [
        [0., 1200., 3100.],
        [-1., 1200., 3100.],
        [50., f64::NAN, 3100.],
    ] {
        assert!(evaluate(&ctx, &raw, Conditions::default(), &[selected]).is_err());
    }
    assert!(evaluate(&ctx, &[50., 1200.], Conditions::default(), &[selected]).is_err());
    let invalid = Conditions {
        temperature: 0.,
        ..Conditions::default()
    };
    assert!(evaluate(&ctx, &[50., 1200., 3100.], invalid, &[selected]).is_err());
    let huge = spectrum(1e308);
    let hot = Conditions {
        temperature: 1e6,
        ..Conditions::default()
    };
    huge.thermal(&ctx, hot.temperature).unwrap();
    assert!(ordinary(&[0., 0., 3100.], hot).thermal_energy.is_finite());
    assert_eq!(
        evaluate(
            &ctx,
            &[50., 80., 3100.],
            hot,
            &[
                Replacement {
                    mode: 0,
                    spectrum: &huge
                },
                Replacement {
                    mode: 1,
                    spectrum: &huge
                }
            ]
        )
        .unwrap_err()
        .code(),
        "NUMERIC"
    );
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        evaluate(
            &ctx,
            &[50., 1200., 3100.],
            Conditions::default(),
            &[selected]
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn independent_worker_calls_preserve_composed_bits() {
    let mol = water();
    let s = spectrum(0.003);
    let selected = [Replacement {
        mode: 0,
        spectrum: &s,
    }];
    let once = || {
        let ctx = Ctx::new();
        let result = run(
            &ctx,
            &mol,
            MolecularGroup::Cnv(2),
            &[50., 1200., 3100.],
            1,
            Conditions::default(),
            &selected,
        )
        .unwrap();
        assert_eq!(ctx.memory().used(), 0);
        (totals(&result), format!("{:?}", result.rotors))
    };
    let expected = once();
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers).map(|_| scope.spawn(once)).collect();
            for handle in handles {
                assert_eq!(handle.join().unwrap(), expected);
            }
        });
    }
}

#[test]
fn maximum_atom_and_replacement_counts_preserve_single_counting_and_exact_admission() {
    // Synthetic linear geometry tests structural limits, not molecular accuracy.
    let mol = Molecule::new(
        (0..128)
            .map(|i| Atom::new("H", Point::bohr(0., 0., 2. * f64::from(i) - 127.)).unwrap())
            .collect(),
        0,
        1,
    )
    .unwrap();
    let mut raw = vec![3000.; 3 * mol.len() - 5];
    raw[..MAX_REPLACEMENTS].fill(40.);
    let s = spectrum(0.);
    let selected: Vec<_> = (0..MAX_REPLACEMENTS)
        .rev()
        .map(|mode| Replacement { mode, spectrum: &s })
        .collect();
    let bytes = workspace_bytes(mol.len(), raw.len(), selected.len()).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let conditions = Conditions::default();
    let result = run(
        &ctx,
        &mol,
        MolecularGroup::DInfH,
        &raw,
        1,
        conditions,
        &selected,
    )
    .unwrap();
    let mut remaining = raw.clone();
    remaining[..MAX_REPLACEMENTS].fill(0.);
    let baseline = thermo::run(
        &Ctx::new(),
        &mol,
        MolecularGroup::DInfH,
        &remaining,
        1,
        conditions,
    )
    .unwrap();
    let t = s.thermal(&ctx, conditions.temperature).unwrap();
    assert_eq!(result.rotors.len(), MAX_REPLACEMENTS);
    for (i, record) in result.rotors.iter().enumerate() {
        assert_eq!(record.mode, i);
    }
    assert_eq!(
        result.ground_energy_correction.to_bits(),
        baseline.zero_point_energy.to_bits()
    );
    assert!((result.thermal_energy - baseline.thermal_energy - 64. * t.energy).abs() < 1e-12);
    close(result.entropy, baseline.entropy.total() + 64. * t.entropy);
    assert!(result.harmonic.low_frequencies.is_empty());
    assert!(
        raw[..MAX_REPLACEMENTS]
            .iter()
            .all(|w| w.to_bits() == 40_f64.to_bits())
    );
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        run(
            &short,
            &mol,
            MolecularGroup::DInfH,
            &raw,
            1,
            conditions,
            &selected
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
}

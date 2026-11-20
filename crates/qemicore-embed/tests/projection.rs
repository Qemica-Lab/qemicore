//! Projection-based wavefunction-in-DFT embedding against its exactness
//! properties, and its error on a real bond.
//!
//! The molecule throughout is methanol in STO-3G with the hydroxyl group —
//! oxygen and its hydrogen — as the subsystem. Localisation gives the
//! subsystem five orbitals (the oxygen core, two lone pairs, the O–H bond
//! and the C–O bond, 56 % of which sits on oxygen) and leaves the methyl
//! group four.

mod support;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_corr::cc::{CcsdSettings, ccsd, triples};
use qemicore_corr::{Mp2Settings, mp2};
use qemicore_embed::projection::{self, HighLevel, ProjectionSettings};
use qemicore_embed::{ScfSettings, Solver};
use support::{
    METHANOL_OH, Molecular, hartree_fock, in_pool, methanol, molecular, molecule, moved, pbe,
};

/// The hydroxyl group: oxygen and its hydrogen.
const HYDROXYL: [usize; 2] = [1, 2];

fn settings(high_level: HighLevel) -> ProjectionSettings {
    ProjectionSettings {
        high_level,
        scf: ScfSettings {
            convergence: 1e-9,
            ..ScfSettings::default()
        },
        ccsd: CcsdSettings {
            energy_tolerance: 1e-11,
            residual_tolerance: 1e-9,
            ..CcsdSettings::default()
        },
        ..ProjectionSettings::default()
    }
}

/// The whole molecule's CCSD(T) total energy from its Hartree–Fock
/// reference, by the coupled-cluster modules directly.
fn full_ccsd_t(ctx: &Ctx, hf: &Molecular) -> f64 {
    let tight = settings(HighLevel::SameAsLowLevel).ccsd;
    let singles_doubles = ccsd::run(ctx, &hf.cc_reference(), tight).expect("ccsd");
    let perturbative = triples::run(ctx, &hf.cc_reference(), &singles_doubles).expect("(T)");
    hf.scf_total + perturbative.correlation
}

/// The defining property. With the subsystem treated at the low level
/// itself, the embedding returns the whole molecule's low-level energy:
/// Hartree–Fock in Hartree–Fock, and PBE in PBE on the SCF's own grid.
///
/// At a finite level shift the subsystem's orbitals mix with the
/// environment's at order `1/μ` and the energy falls short of the SCF's by
/// that much: measured `-1.0e-7` Eh (HF) and `-6.2e-8` Eh (PBE) at the
/// default `1e6`. The first-order correction removes it to `3e-13` and
/// `6e-14`. Both are asserted, the first as the method's stated accuracy and
/// the second as the check that the correction is the right one.
#[test]
fn the_low_level_in_itself_reproduces_the_low_level_energy() {
    let ctx = Ctx::new();
    let mol = molecule(&methanol(METHANOL_OH));
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let hf = molecular(&ctx, &mol, &basis, None);
    let xc = pbe(&ctx, &mol, &basis);
    let ks = molecular(&ctx, &mol, &basis, Some(&xc));
    let same = settings(HighLevel::SameAsLowLevel);

    let in_hf = projection::run(&ctx, &hf.reference(), None, &HYDROXYL, same).expect("HF-in-HF");
    let in_pbe =
        projection::run(&ctx, &ks.reference(), Some(&xc), &HYDROXYL, same).expect("PBE-in-PBE");
    for (name, result, scf) in [("HF", &in_hf, &hf), ("PBE", &in_pbe, &ks)] {
        println!(
            "{name}-in-{name}: E - E_SCF {:+.3e}  corrected {:+.3e}  low level {:+.3e}  leak {:.3e}",
            result.energy_total - scf.scf_total,
            result.energy_shift_corrected - scf.scf_total,
            result.low_level_energy - scf.scf_total,
            result.level_shift_correction
        );
        // The low-level energy recomputed from the orbitals is the SCF's.
        assert!((result.low_level_energy - scf.scf_total).abs() < 1e-9);
        assert!((result.energy_total - scf.scf_total).abs() < 5e-7);
        assert!((result.energy_shift_corrected - scf.scf_total).abs() < 1e-10);
        assert!(result.level_shift_correction >= 0.0);
        assert_eq!(result.correlation_energy.to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            (result.subsystem_orbitals, result.environment_orbitals),
            (5, 4)
        );
        // The partition is decisive: no orbital near one half.
        assert!(result.subsystem_populations[..5].iter().all(|p| *p > 0.55));
        assert!(result.subsystem_populations[5..].iter().all(|p| *p < 0.01));
        assert!(result.scf_residual < 1e-9);
    }
    assert_eq!(in_hf.low_level, "hartree-fock");
    assert_eq!(in_hf.exact_exchange.to_bits(), 1.0_f64.to_bits());
    assert_eq!(in_pbe.exact_exchange.to_bits(), 0.0_f64.to_bits());
    assert_eq!(ctx.memory().used(), 0);
}

/// With every atom in the subsystem there is no environment, no potential
/// and no projector, and the calculation is the plain wavefunction method on
/// the molecule — whatever the low level was. From PBE orbitals:
/// Hartree–Fock, MP2 and CCSD(T) come out as the same methods run from the
/// molecule's own Hartree–Fock reference by the correlation modules.
#[test]
fn a_subsystem_that_is_the_whole_molecule_is_the_plain_wavefunction_method() {
    let ctx = Ctx::new();
    let mol = molecule(&methanol(METHANOL_OH));
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let hf = molecular(&ctx, &mol, &basis, None);
    let xc = pbe(&ctx, &mol, &basis);
    let ks = molecular(&ctx, &mol, &basis, Some(&xc));
    let everything: Vec<usize> = (0..6).collect();
    let run = |solver| {
        projection::run(
            &ctx,
            &ks.reference(),
            Some(&xc),
            &everything,
            settings(HighLevel::Wavefunction(solver)),
        )
        .expect("embedding")
    };

    let mean_field = run(Solver::MeanField);
    assert!((mean_field.energy_total - hf.scf_total).abs() < 1e-8);
    assert_eq!(mean_field.environment_orbitals, 0);
    assert_eq!(
        mean_field.level_shift_correction.to_bits(),
        0.0_f64.to_bits()
    );

    let second_order = run(Solver::Mp2);
    let reference_mp2 = mp2::run(
        &ctx,
        &hf.eri,
        &hf.coefficients,
        &hf.orbital_energies,
        hf.occupied,
        Mp2Settings::default(),
    )
    .expect("mp2");
    assert!((second_order.energy_total - hf.scf_total - reference_mp2.correlation).abs() < 1e-8);

    let coupled = run(Solver::CcsdT);
    let reference_cc = full_ccsd_t(&ctx, &hf);
    println!(
        "CCSD(T) {reference_cc:.10}  embedded with A = molecule {:.10}",
        coupled.energy_total
    );
    assert!((coupled.energy_total - reference_cc).abs() < 1e-8);
    assert!(coupled.triples_energy.expect("(T)") < 0.0);
    assert!(coupled.t1_diagnostic.expect("T1") > 0.0);
}

/// The level shift is a numerical device and the answer must not depend on
/// it. Hartree–Fock-in-PBE from `μ = 1e4` to `1e7` Eh.
///
/// Measured: the uncorrected energy moves by `8.5e-6` Eh across that range,
/// following the leak `μ tr[γ P_B]` (`8.5e-6` at `1e4`, `8.5e-9` at `1e7`);
/// the first-order-corrected energy moves by `2.4e-9`, all of it between
/// `1e4` and `1e5` where the second order in `1/μ` is still visible, and by
/// less than `1e-10` from `1e5` up. The stated level of insensitivity is
/// therefore `1e-5` Eh uncorrected and `1e-8` corrected, and the correction
/// is checked to be the right one: it is the distance to the large-shift
/// limit, to a percent.
#[test]
fn the_energy_is_insensitive_to_the_level_shift() {
    let ctx = Ctx::new();
    let mol = molecule(&methanol(METHANOL_OH));
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let xc = pbe(&ctx, &mol, &basis);
    let ks = molecular(&ctx, &mol, &basis, Some(&xc));
    let at = |level_shift: f64| {
        projection::run(
            &ctx,
            &ks.reference(),
            Some(&xc),
            &HYDROXYL,
            ProjectionSettings {
                level_shift,
                ..settings(HighLevel::Wavefunction(Solver::MeanField))
            },
        )
        .expect("embedding")
    };
    let results: Vec<_> = [1e4, 1e5, 1e6, 1e7].into_iter().map(at).collect();
    for r in &results {
        println!(
            "mu {:e}: E {:.10}  corrected {:.10}  leak {:.3e}",
            r.level_shift, r.energy_total, r.energy_shift_corrected, r.level_shift_correction
        );
    }
    let limit = results[3].energy_shift_corrected;
    for r in &results {
        assert!((r.energy_total - limit).abs() < 1e-5);
        assert!((r.energy_shift_corrected - limit).abs() < 1e-8);
        assert!(r.level_shift_correction > 0.0);
    }
    assert!((results[1].energy_shift_corrected - limit).abs() < 1e-9);
    assert!((results[2].energy_shift_corrected - limit).abs() < 1e-9);
    // The leak falls as 1/μ and is the energy's distance to the limit.
    assert!(results[0].level_shift_correction > 900.0 * results[3].level_shift_correction);
    let deficit = limit - results[0].energy_total;
    assert!((deficit / results[0].level_shift_correction - 1.0).abs() < 0.01);
    // The embedding potential polarises the subsystem: Hartree–Fock in a PBE
    // environment is not the PBE density.
    assert!(results[2].polarization_energy.abs() > 1e-3);
}

/// A real bond. The O–H bond of methanol stretched by 0.2 Å, with the
/// hydroxyl group at CCSD(T) and the methyl group as the environment,
/// against CCSD(T) on the whole molecule.
///
/// Total energies of an embedded calculation are not comparable with the
/// high level's — the environment's energy is the functional's — so the
/// embedding error is that of an energy *difference*. Measured, STO-3G, PBE
/// on the small test grid, in Eh:
///
/// ```text
///                     stretch energy    error against CCSD(T)
/// Hartree–Fock        +0.022687         +1.59e-2
/// PBE                 +0.005502         -1.23e-3
/// CCSD(T)             +0.006737
/// CCSD(T)-in-PBE      +0.007117         +3.8e-4
/// CCSD(T)-in-HF       +0.007360         +6.2e-4
/// ```
///
/// Embedding five of nine electron pairs recovers the stretch energy to
/// 0.4 mEh where PBE alone is off by 1.2 mEh and Hartree–Fock by 16. The
/// brackets asserted are loose: the embedding error below 1 mEh, and below
/// the low level's own.
#[test]
fn stretching_the_hydroxyl_bond_of_methanol_is_recovered_by_embedding() {
    let ctx = Ctx::new();
    let coupled = settings(HighLevel::Wavefunction(Solver::CcsdT));
    let mut rows = Vec::new();
    for oh in [METHANOL_OH, METHANOL_OH + 0.2] {
        let mol = molecule(&methanol(oh));
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let hf = molecular(&ctx, &mol, &basis, None);
        let xc = pbe(&ctx, &mol, &basis);
        let ks = molecular(&ctx, &mol, &basis, Some(&xc));
        let in_pbe = projection::run(&ctx, &ks.reference(), Some(&xc), &HYDROXYL, coupled)
            .expect("CCSD(T)-in-PBE");
        let in_hf = projection::run(&ctx, &hf.reference(), None, &HYDROXYL, coupled)
            .expect("CCSD(T)-in-HF");
        assert_eq!(
            (in_pbe.subsystem_orbitals, in_hf.subsystem_orbitals),
            (5, 5)
        );
        rows.push([
            hf.scf_total,
            ks.scf_total,
            full_ccsd_t(&ctx, &hf),
            in_pbe.energy_total,
            in_hf.energy_total,
        ]);
    }
    let stretch: Vec<f64> = (0..5).map(|k| rows[1][k] - rows[0][k]).collect();
    let error: Vec<f64> = stretch.iter().map(|e| e - stretch[2]).collect();
    for (name, k) in [
        ("Hartree-Fock", 0),
        ("PBE", 1),
        ("CCSD(T)", 2),
        ("CCSD(T)-in-PBE", 3),
        ("CCSD(T)-in-HF", 4),
    ] {
        println!(
            "{name:16} {:.8} -> {:.8}  stretch {:+.6}  error {:+.2e}",
            rows[0][k], rows[1][k], stretch[k], error[k]
        );
    }
    assert!(error[3].abs() < 1e-3, "CCSD(T)-in-PBE: {:+.3e}", error[3]);
    assert!(error[4].abs() < 1e-3, "CCSD(T)-in-HF: {:+.3e}", error[4]);
    assert!(error[3].abs() < error[1].abs());
    assert!(error[4].abs() < error[0].abs());
    // In a Hartree–Fock environment the total energy is comparable too: the
    // embedded energy lies between Hartree–Fock and CCSD(T), with the
    // environment's correlation energy missing.
    assert!(rows[0][4] < rows[0][0] && rows[0][4] > rows[0][2]);
}

/// The energy does not depend on where the molecule is or how it is turned:
/// the localisation functional, the populations that assign orbitals and
/// the projector are all invariant. Tested with a Hartree–Fock low level,
/// whose integrals are exact; a density functional's quadrature grid is not
/// rotationally invariant and would only show its own error here.
#[test]
fn the_energy_is_invariant_to_rotation_and_translation() {
    let ctx = Ctx::new();
    let atoms = methanol(METHANOL_OH);
    let here = hartree_fock(&ctx, &atoms, "STO-3G");
    let there = hartree_fock(&ctx, &moved(&atoms), "STO-3G");
    let coupled = settings(HighLevel::Wavefunction(Solver::CcsdT));
    let a = projection::run(&ctx, &here.reference(), None, &HYDROXYL, coupled).expect("here");
    let b = projection::run(&ctx, &there.reference(), None, &HYDROXYL, coupled).expect("there");
    println!(
        "{:.10} vs {:.10}  ({} and {} sweeps)",
        a.energy_total, b.energy_total, a.localization_sweeps, b.localization_sweeps
    );
    assert!((a.energy_total - b.energy_total).abs() < 1e-8);
    assert!((a.correlation_energy - b.correlation_energy).abs() < 1e-8);
    assert_eq!(a.subsystem_orbitals, b.subsystem_orbitals);
}

/// One, two and eight workers produce the same bits, through the
/// exchange-correlation quadrature, the Coulomb and exchange builds and the
/// coupled-cluster contractions.
#[test]
fn the_worker_count_does_not_change_a_bit() {
    let ctx = Ctx::new();
    let mol = molecule(&methanol(METHANOL_OH));
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let xc = pbe(&ctx, &mol, &basis);
    let ks = molecular(&ctx, &mol, &basis, Some(&xc));
    let bits = |threads| {
        in_pool(threads, || {
            let result = projection::run(
                &Ctx::new(),
                &ks.reference(),
                Some(&xc),
                &HYDROXYL,
                settings(HighLevel::Wavefunction(Solver::CcsdT)),
            )
            .expect("embedding");
            [
                result.energy_total.to_bits(),
                result.embedded_mean_field_energy.to_bits(),
                result.correlation_energy.to_bits(),
                result.level_shift_correction.to_bits(),
                result.density_correction.to_bits(),
                result.low_level_energy.to_bits(),
            ]
        })
    };
    let one = bits(1);
    assert_eq!(one, bits(2));
    assert_eq!(one, bits(8));
}

/// Assert that `projection::run` with a Hartree–Fock low level refuses with
/// `code` and a message naming `needle`.
fn refused(
    reference: &qemicore_embed::Reference<'_>,
    subsystem: &[usize],
    settings: ProjectionSettings,
    code: &str,
    needle: &str,
) {
    let ctx = Ctx::new();
    let error = projection::run(&ctx, reference, None, subsystem, settings).unwrap_err();
    assert_eq!(error.code(), code, "{error}");
    assert!(error.to_string().contains(needle), "{error}");
    assert_eq!(ctx.memory().used(), 0);
}

/// Subsystems and settings that cannot be honoured are refused with the
/// reason.
#[test]
fn malformed_subsystems_and_settings_are_refused_by_name() {
    let ctx = Ctx::new();
    let methanol = hartree_fock(&ctx, &methanol(METHANOL_OH), "STO-3G");
    let reference = methanol.reference();
    let base = settings(HighLevel::Wavefunction(Solver::MeanField));

    let mut open = reference;
    open.beta = open.alpha - 1;
    refused(&open, &HYDROXYL, base, "UNSUPPORTED", "open-shell");

    refused(&reference, &[], base, "INVALID_INPUT", "no atoms");
    refused(&reference, &[1, 6], base, "INVALID_INPUT", "names atom 6");
    refused(&reference, &[1, 1], base, "INVALID_INPUT", "twice");
    // A methyl hydrogen alone: its C–H bond orbital sits mostly on carbon,
    // so nothing localises on the subsystem.
    refused(
        &reference,
        &[3],
        base,
        "INVALID_INPUT",
        "no occupied orbital",
    );

    for level_shift in [0.0, 10.0, 1e9, f64::NAN] {
        refused(
            &reference,
            &HYDROXYL,
            ProjectionSettings {
                level_shift,
                ..base
            },
            "INVALID_INPUT",
            "level shift",
        );
    }
    refused(
        &reference,
        &HYDROXYL,
        ProjectionSettings {
            scf: ScfSettings {
                max_iterations: 0,
                ..ScfSettings::default()
            },
            ..base
        },
        "INVALID_INPUT",
        "iteration",
    );
    // An embedded SCF given too few iterations is an error, not a number.
    refused(
        &reference,
        &HYDROXYL,
        ProjectionSettings {
            scf: ScfSettings {
                max_iterations: 1,
                diis_space: 0,
                convergence: 1e-13,
            },
            ..base
        },
        "SCF_NO_CONV",
        "",
    );
}

/// What the method itself cannot do: a bond cut exactly in the middle, a
/// low level that is not a density functional, and a high level past its
/// own ceiling.
#[test]
fn ambiguous_boundaries_and_unusable_levels_are_refused_by_name() {
    use qemicore_scf::fock::{Density, Evaluated, FockContribution};

    struct EnergyOnly;
    impl FockContribution for EnergyOnly {
        fn name(&self) -> &'static str {
            "energy-only"
        }
        fn evaluate(
            &self,
            _ctx: &Ctx,
            _density: &Density<'_>,
        ) -> qemicore_common::Result<Evaluated> {
            Ok(Evaluated {
                energy: -0.001,
                fock: None,
            })
        }
    }

    let ctx = Ctx::new();
    let base = settings(HighLevel::Wavefunction(Solver::MeanField));

    // One hydrogen atom of H2: the bond orbital is half on each side.
    let hydrogen = hartree_fock(
        &ctx,
        &[("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.4])],
        "STO-3G",
    );
    refused(
        &hydrogen.reference(),
        &[0],
        base,
        "UNSUPPORTED",
        "middle of a localised orbital",
    );

    let methanol = hartree_fock(&ctx, &methanol(METHANOL_OH), "STO-3G");
    let reference = methanol.reference();
    let error = projection::run(&ctx, &reference, Some(&EnergyOnly), &HYDROXYL, base).unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(error.to_string().contains("energy-only"), "{error}");

    // The high level's own ceiling is the high level's: ten electrons in
    // fourteen orbitals is far past the exact solver's 4096 determinants.
    refused(
        &reference,
        &HYDROXYL,
        settings(HighLevel::Wavefunction(Solver::Casci)),
        "UNSUPPORTED",
        "4096",
    );
    assert_eq!(ctx.memory().used(), 0);
}

/// The workspace is admitted before anything is built and released on every
/// exit, and a cancelled context stops the calculation.
#[test]
fn memory_is_admitted_and_released_and_cancellation_is_honoured() {
    let free = Ctx::new();
    let methanol = hartree_fock(&free, &methanol(METHANOL_OH), "STO-3G");
    let base = settings(HighLevel::Wavefunction(Solver::Mp2));
    let bytes = projection::workspace_bytes(14).expect("bytes");
    assert_eq!(bytes, 1 << 20);
    assert!(projection::workspace_bytes(usize::MAX).is_err());

    let short = Ctx::new().with_memory_limit(bytes - 1);
    let error = projection::run(&short, &methanol.reference(), None, &HYDROXYL, base).unwrap_err();
    assert_eq!(error.code(), "MEM_EXCEEDED", "{error}");
    assert_eq!(short.memory().used(), 0);

    let roomy = Ctx::new().with_memory_limit(bytes + (64 << 20));
    projection::run(&roomy, &methanol.reference(), None, &HYDROXYL, base).expect("fits");
    assert_eq!(roomy.memory().used(), 0);

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error =
        projection::run(&cancelled, &methanol.reference(), None, &HYDROXYL, base).unwrap_err();
    assert_eq!(error.code(), "CANCELLED", "{error}");
    assert_eq!(cancelled.memory().used(), 0);
}

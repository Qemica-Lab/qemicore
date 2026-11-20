//! The options of periodic MP2 against two independent references.
//!
//! The molecular limit: water in a growing cubic cell at Γ against a
//! density-fitted MP2 assembled here from the molecular code's own fit and
//! RHF orbitals — the opposite- and same-spin components, a frozen core, the
//! κ regulariser, and a correlation-fitting set for the correlation integrals
//! beside the JK set of the mean field. The periodic numbers differ by the
//! `L⁻³` image term of `mp2.rs`, removed through two cell sizes.
//!
//! The folding identity: each of those per cell on a k-mesh equals the
//! supercell's at Γ, with the frozen bands counted per cell.

mod common;

use common::*;
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_gbloch::mp2::{Mp2Options, Mp2Result, Regulariser};
use qemicore_gbloch::{Cell, KPoints, Settings, fitting, mp2, overlap, rhf};
use qemicore_ints::{MdEngine, df};
use qemicore_scf::driver::{FockBuild, ScfSettings};

/// The vendored correlation-fitting set of the tests.
const RIFIT: &str = "cc-pVDZ-RIFIT";
/// The strengths the tests regularise with; any positive number serves.
const KAPPA: f64 = 1.1;
const SIGMA: f64 = 0.4;

/// `[E₂, E_OS, E₂(κ), E_OS(κ)]` of the isolated molecule: RHF fitted over
/// the JK set, the correlation integrals over `auxiliary`, the lowest
/// `frozen` orbitals left out.
fn molecular(atoms: &[(u32, [f64; 3])], basis: &str, auxiliary: &str, frozen: usize) -> [f64; 4] {
    let ctx = Ctx::new();
    let mol = molecule(atoms);
    let orbital = BasisSet::build(basis, &mol).expect("basis");
    let fitting_set = BasisSet::build(auxiliary, &mol).expect("auxiliary");
    let settings = ScfSettings {
        convergence: 1e-10,
        fock: FockBuild::DensityFitted { auxiliary: JKFIT },
        ..ScfSettings::default()
    };
    let scf =
        qemicore_scf::rhf::run(&ctx, &mol, &orbital, &MdEngine::new(), settings).expect("RHF");
    let fit = df::fit(&ctx, &orbital, &fitting_set).expect("fit");
    let (n, nocc) = (fit.nbf, scf.n_occupied);
    let nvirt = n - nocc;
    let mut ov = vec![0.0; fit.naux * nocc * nvirt];
    for p in 0..fit.naux {
        for i in 0..nocc {
            for a in 0..nvirt {
                let mut acc = 0.0;
                for mu in 0..n {
                    for nu in 0..n {
                        acc += scf.coefficients.get(mu, i)
                            * fit.b[p * n * n + mu * n + nu]
                            * scf.coefficients.get(nu, nocc + a);
                    }
                }
                ov[(p * nocc + i) * nvirt + a] = acc;
            }
        }
    }
    let integral = |i: usize, a: usize, j: usize, b: usize| -> f64 {
        (0..fit.naux)
            .map(|p| ov[(p * nocc + i) * nvirt + a] * ov[(p * nocc + j) * nvirt + b])
            .sum()
    };
    let e = &scf.orbital_energies;
    let mut out = [0.0; 4];
    for i in frozen..nocc {
        for j in frozen..nocc {
            for a in 0..nvirt {
                for b in 0..nvirt {
                    let v = integral(i, a, j, b);
                    let delta = e[nocc + a] + e[nocc + b] - e[i] - e[j];
                    let damping = (1.0 - (-KAPPA * delta).exp()).powi(2);
                    let total = -v * (2.0 * v - integral(i, b, j, a)) / delta;
                    let opposite = -v * v / delta;
                    out[0] += total;
                    out[1] += opposite;
                    out[2] += damping * total;
                    out[3] += damping * opposite;
                }
            }
        }
    }
    out
}

/// A converged periodic state with the fit of its mean field and, when
/// asked, a second fit over [`RIFIT`].
struct Periodic {
    kpoints: KPoints,
    fitted: fitting::Fitted,
    correlation: Option<fitting::Fitted>,
    reference: rhf::RhfResult,
}

fn periodic(
    vectors: [[f64; 3]; 3],
    atoms: &[(u32, [f64; 3])],
    divisions: [u32; 3],
    basis: &str,
    settings: &Settings,
    second_fit: bool,
) -> Periodic {
    let ctx = Ctx::new();
    let crystal = crystal(vectors, atoms);
    let cell = Cell::new(&ctx, &crystal, 0, basis, JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh(divisions)).expect("mesh");
    let one = overlap::run(&ctx, &cell, &kpoints, settings).expect("overlap");
    let fitted = fitting::run(&ctx, &cell, &kpoints, &one, settings).expect("fit");
    let reference = rhf::solve(&ctx, &cell, &kpoints, &one, &fitted, settings).expect("RHF");
    let correlation = second_fit.then(|| {
        let cell = Cell::new(&ctx, &crystal, 0, basis, RIFIT).expect("cell over the RI set");
        fitting::run(&ctx, &cell, &kpoints, &one, settings).expect("correlation fit")
    });
    Periodic {
        kpoints,
        fitted,
        correlation,
        reference,
    }
}

impl Periodic {
    fn mp2(&self, options: Mp2Options) -> Mp2Result {
        let fitted = if options.correlation_fit {
            self.correlation.as_ref().expect("second fit")
        } else {
            &self.fitted
        };
        mp2::run_with(
            &Ctx::new(),
            &self.kpoints,
            fitted,
            &self.reference,
            &options,
        )
        .expect("MP2")
    }
}

/// `[E₂, E_OS, E₂(κ), E_OS(κ)]` of a result run with the κ regulariser.
fn parts(result: &Mp2Result) -> [f64; 4] {
    let plain = result.unregularised.expect("conventional components");
    [
        plain.same_spin + plain.opposite_spin,
        plain.opposite_spin,
        result.energy_correlation,
        result.opposite_spin,
    ]
}

#[test]
fn components_frozen_core_regulariser_and_correlation_fit_reach_the_molecule() {
    let atoms = [
        (8, [5.0, 5.2, 5.4]),
        (1, [5.0, 6.63, 6.51]),
        (1, [5.0, 3.77, 6.51]),
    ];
    let settings = Settings {
        eta: 0.1,
        convergence: 1e-9,
        ..Settings::default()
    };
    let edges = [16.0_f64, 20.0];
    let cells: Vec<Periodic> = edges
        .iter()
        .map(|&l| periodic(cube(l), &atoms, [1, 1, 1], "STO-3G", &settings, true))
        .collect();
    let kappa = Regulariser::Kappa(KAPPA);
    // Per row: the molecule's numbers and the largest cell's.
    let mut rows: Vec<([f64; 4], [f64; 4])> = Vec::new();
    for (label, auxiliary, frozen, correlation_fit) in [
        ("JK set, all electrons", JKFIT, 0, false),
        ("JK set, O 1s frozen", JKFIT, 1, false),
        ("RI set, O 1s frozen", RIFIT, 1, true),
    ] {
        let reference = molecular(&atoms, "STO-3G", auxiliary, frozen);
        let found: Vec<[f64; 4]> = cells
            .iter()
            .map(|cell| {
                let result = cell.mp2(Mp2Options {
                    frozen,
                    regulariser: kappa,
                    correlation_fit,
                });
                assert_eq!(result.frozen, frozen);
                assert_eq!(result.regulariser, kappa);
                // The conventional components of a regularised run are the
                // run without the regulariser, to the bit.
                let plain = cell.mp2(Mp2Options {
                    frozen,
                    regulariser: Regulariser::None,
                    correlation_fit,
                });
                assert!(plain.unregularised.is_none());
                let kept = result.unregularised.expect("conventional components");
                assert_eq!(kept.opposite_spin.to_bits(), plain.opposite_spin.to_bits());
                assert_eq!(kept.same_spin.to_bits(), plain.same_spin.to_bits());
                parts(&result)
            })
            .collect();
        // Remove the L⁻³ term through the two cells.
        let (x1, x2) = (edges[0].powi(-3), edges[1].powi(-3));
        for (index, name) in ["E2", "E_OS", "E2(kappa)", "E_OS(kappa)"]
            .iter()
            .enumerate()
        {
            let excess = [
                found[0][index] - reference[index],
                found[1][index] - reference[index],
            ];
            let limit = (excess[1] * x1 - excess[0] * x2) / (x1 - x2);
            println!(
                "water, {label}: {name} molecular {:.9}, excess {:+.3e} (L 16) {:+.3e} (L 20), limit {limit:+.2e}",
                reference[index], excess[0], excess[1]
            );
            assert!(reference[index] < -1e-3, "{name}: nothing to compare");
            assert!(excess[1].abs() < excess[0].abs(), "{name}: not converging");
            assert!(limit.abs() < 3e-5, "{label}, {name}: {limit:e}");
        }
        rows.push((reference, found[1]));
    }
    // What each option changes, in the largest cell against the molecule.
    // The image term is nearly the same with and without an option, so the
    // change is compared far below the tolerance above: the frozen core and
    // the fitting set are each resolved, small as the second is.
    let [all, frozen, refit] = rows.as_slice() else {
        panic!("three rows");
    };
    for (name, (reference, found), (base_reference, base_found), least) in [
        ("frozen core", frozen, all, 5e-5),
        ("RI set", refit, frozen, 2e-6),
    ] {
        let expected = reference[0] - base_reference[0];
        let measured = found[0] - base_found[0];
        println!(
            "water: the {name} changes E2 by {expected:+.4e} in the molecule and {measured:+.4e} in the cell"
        );
        assert!(expected.abs() > least, "{name}: nothing to resolve");
        assert!(
            (measured - expected).abs() < 0.1 * expected.abs(),
            "{name}: {measured:e} against {expected:e}"
        );
    }
    let kappa_change = all.0[2] - all.0[0];
    assert!(kappa_change > 1e-3, "the regulariser changed nothing");
}

#[test]
fn the_options_fold_from_a_mesh_to_its_supercell() {
    let settings = Settings {
        pair_threshold: 1e-6,
        short_range_threshold: 1e-6,
        reciprocal_threshold: 1e-8,
        convergence: 1e-9,
        ..Settings::default()
    };
    let n = [1, 3, 1];
    let regulariser = Regulariser::SigmaSquared(SIGMA);
    let mesh = periodic(SKEW, &h2_he(), n, "6-31G", &settings, false);
    let (vectors, atoms) = replicate(SKEW, &h2_he(), n);
    let supercell = periodic(vectors, &atoms, [1, 1, 1], "6-31G", &settings, false);
    // One band per cell frozen: the helium 1s band, three bands of the
    // supercell.
    let folded = mesh.mp2(Mp2Options {
        frozen: 1,
        regulariser,
        correlation_fit: false,
    });
    let unfolded = supercell.mp2(Mp2Options {
        frozen: 3,
        regulariser,
        correlation_fit: false,
    });
    let all = mesh.mp2(Mp2Options::default());
    for (name, a, b) in [
        (
            "regularised total",
            folded.energy_correlation,
            unfolded.energy_correlation,
        ),
        (
            "regularised opposite spin",
            folded.opposite_spin,
            unfolded.opposite_spin,
        ),
        (
            "conventional opposite spin",
            folded.unregularised.expect("kept").opposite_spin,
            unfolded.unregularised.expect("kept").opposite_spin,
        ),
        (
            "conventional same spin",
            folded.unregularised.expect("kept").same_spin,
            unfolded.unregularised.expect("kept").same_spin,
        ),
    ] {
        let b = b / 3.0;
        println!(
            "{name}: mesh {a:.10}, supercell {b:.10}, difference {:+.2e}",
            a - b
        );
        assert!(a < -1e-5, "{name}: nothing to compare");
        assert!((a - b).abs() < 1e-11, "{name}");
    }
    let kept = folded.unregularised.expect("kept");
    assert!(
        (kept.same_spin + kept.opposite_spin - all.energy_correlation).abs() > 1e-5,
        "freezing a band changed nothing"
    );
    assert!(folded.energy_correlation > kept.same_spin + kept.opposite_spin);
}

#[test]
fn the_default_options_are_run_and_what_cannot_be_answered_is_refused() {
    let ctx = Ctx::new();
    let state = periodic(
        SKEW,
        &h2_he(),
        [2, 1, 1],
        "6-31G",
        &Settings::default(),
        true,
    );
    let plain = mp2::run(&ctx, &state.kpoints, &state.fitted, &state.reference).expect("MP2");
    let with = state.mp2(Mp2Options::default());
    assert_eq!(plain, with);
    assert_eq!(
        (plain.same_spin + plain.opposite_spin).to_bits(),
        plain.energy_correlation.to_bits()
    );
    assert!(plain.opposite_spin < 0.0 && plain.same_spin < 0.0);
    assert!(plain.opposite_spin < plain.same_spin);
    assert_eq!(plain.frozen, 0);
    assert_eq!(plain.regulariser, Regulariser::None);

    let refused = |fitted: &fitting::Fitted, reference: &rhf::RhfResult, options: Mp2Options| {
        let error =
            mp2::run_with(&ctx, &state.kpoints, fitted, reference, &options).expect_err("refused");
        assert_eq!(error.code(), "INVALID_INPUT");
        error.to_string()
    };
    let options = Mp2Options::default();
    let message = refused(
        &state.fitted,
        &state.reference,
        Mp2Options {
            frozen: 2,
            ..options
        },
    );
    assert!(message.contains("leave none"), "{message}");
    // Bands that cross: frozen by index, they are not a core.
    let mut crossing = state.reference.clone();
    crossing.orbital_energies[1][0] = crossing.orbital_energies[0][1] + 0.1;
    let message = refused(
        &state.fitted,
        &crossing,
        Mp2Options {
            frozen: 1,
            ..options
        },
    );
    assert!(message.contains("not separated"), "{message}");
    for regulariser in [
        Regulariser::Kappa(0.0),
        Regulariser::Kappa(f64::INFINITY),
        Regulariser::SigmaSquared(-1.0),
        Regulariser::SigmaSquared(f64::NAN),
    ] {
        let message = refused(
            &state.fitted,
            &state.reference,
            Mp2Options {
                regulariser,
                ..options
            },
        );
        assert!(message.contains("finite positive"), "{message}");
    }
    // A second fit is taken only when it is said to be one.
    let second = state.correlation.as_ref().expect("second fit");
    let message = refused(second, &state.reference, options);
    assert!(message.contains("does not belong"), "{message}");
    // The regulariser's limits: a large strength is conventional MP2.
    let large = state.mp2(Mp2Options {
        regulariser: Regulariser::Kappa(1e6),
        ..options
    });
    assert_eq!(
        large.energy_correlation.to_bits(),
        plain.energy_correlation.to_bits()
    );
}

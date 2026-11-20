//! The overlap analysis against the exact wave function and spectrum.
//!
//! The reference ground vector, ground energy and first excited level come
//! from the dense Jordan–Wigner matrix of `qemicore_ops`; trial energies and
//! variances are checked by applying that operator as a Pauli sum. The
//! strongly correlated family is the half-filled Hubbard chain in its
//! Hartree–Fock orbitals, where the weight of the Hartree–Fock determinant
//! in the ground state is known to fall as `U/t` grows.

mod support;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_ops::complex::inner;
use qemicore_stateprep::dmrg::{self, Options as DmrgOptions};
use qemicore_stateprep::expansion::{closed_shell_doubles, mp2_inspired};
use qemicore_stateprep::overlap::{self, Kind, Options, Trial};
use qemicore_stateprep::{Expansion, Mps, System};

use support::{
    hubbard_molecular, hubbard_sites, hydrogen_chain, pauli_hamiltonian, random_system,
    reference_ground_state, sector_spectrum, statevector,
};

/// The exact ground vector as an expansion over its non-zero determinants.
fn exact_expansion(system: &System) -> Expansion {
    let (_, vector) = reference_ground_state(system);
    let terms = vector
        .iter()
        .enumerate()
        .filter(|(_, v)| **v != 0.0)
        .map(|(bits, &v)| (bits as u64, v))
        .collect();
    Expansion::new(system.orbitals(), terms).unwrap()
}

/// The first-order state of a closed shell in canonical orbitals: the
/// amplitudes `(ia|jb)/(ε_i + ε_j − ε_a − ε_b)` with the diagonal of the Fock
/// matrix as orbital energies.
fn mp2_state(system: &System) -> Expansion {
    let n = system.orbitals();
    let o = system.alpha;
    let v = n - o;
    let g = |p: usize, q: usize, r: usize, s: usize| system.two_body[support::index(n, p, q, r, s)];
    let orbital_energy = |p: usize| {
        (0..o).fold(system.one_body.get(p, p), |acc, j| {
            acc + 2.0 * g(p, p, j, j) - g(p, j, j, p)
        })
    };
    let mut amplitudes = vec![0.0; o * o * v * v];
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let gap = orbital_energy(i) + orbital_energy(j)
                        - orbital_energy(o + a)
                        - orbital_energy(o + b);
                    amplitudes[((i * o + j) * v + a) * v + b] = g(i, o + a, j, o + b) / gap;
                }
            }
        }
    }
    let doubles = closed_shell_doubles(o, v, &amplitudes).unwrap();
    let reference = Expansion::hartree_fock(n, o, o).unwrap().determinants()[0];
    mp2_inspired(n, reference, &doubles, usize::MAX)
        .unwrap()
        .expansion
}

/// With every double's amplitude set to its bare integral, the coefficient
/// the builder gives a doubly excited determinant is the Hamiltonian matrix
/// element `⟨D|H|Φ⟩ = ⟨ab‖ij⟩`: a check of the spin algebra and of every
/// sign against the Jordan–Wigner matrix, with no orbital energy involved.
#[test]
fn the_mp2_builder_reproduces_the_hamiltonian_matrix_elements() {
    let system = random_system(4, 2, 2, 41);
    let (n, o, v) = (4, 2, 2);
    let mut amplitudes = vec![0.0; o * o * v * v];
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    amplitudes[((i * o + j) * v + a) * v + b] =
                        system.two_body[support::index(n, i, o + a, j, o + b)];
                }
            }
        }
    }
    let doubles = closed_shell_doubles(o, v, &amplitudes).unwrap();
    let reference = 0b0000_1111_u64;
    // Unnormalised coefficients: build the full state and undo the norm.
    let state = mp2_inspired(n, reference, &doubles, usize::MAX).unwrap();
    let scale = state.source_norm_squared.sqrt();
    let dense = pauli_hamiltonian(&system).to_matrix().unwrap();
    let mut checked = 0;
    for bits in 0..256_u64 {
        let excitation = (bits ^ reference).count_ones();
        let in_sector = (bits & 0x55).count_ones() == 2 && (bits & 0xAA).count_ones() == 2;
        if !in_sector || excitation != 4 {
            continue;
        }
        let expected = dense.get(
            usize::try_from(bits).unwrap(),
            usize::try_from(reference).unwrap(),
        );
        let found = state.expansion.coefficient(bits) * scale;
        assert!(
            (found - expected).abs() < 1e-12,
            "{bits:#b}: {found} vs {expected}"
        );
        checked += 1;
    }
    // Two alpha and two beta electrons in four orbitals: 1 + 1 + 16 doubles.
    assert_eq!(checked, 18);
    assert!((state.expansion.coefficient(reference) * scale - 1.0).abs() < 1e-12);
}

#[test]
fn trial_energy_variance_and_exact_overlap_match_the_dense_reference() {
    let ctx = Ctx::new();
    for system in [
        hydrogen_chain(4, 2.0),
        hubbard_molecular(4, 1.0, 5.0),
        random_system(4, 2, 1, 42),
    ] {
        let n = system.orbitals();
        let h = pauli_hamiltonian(&system);
        let (reference, vector) = reference_ground_state(&system);
        let spectrum = sector_spectrum(&system);
        let trials = [
            Expansion::hartree_fock(n, system.alpha, system.beta).unwrap(),
            exact_expansion(&system).truncated(5).unwrap().expansion,
        ];
        for trial in &trials {
            let report = overlap::run(
                &ctx,
                &system,
                &Trial::Determinants(trial),
                &Options::default(),
            )
            .unwrap();
            let state = statevector(trial);
            let applied = h.apply(&state).unwrap();
            let active = inner(&state, &applied).re;
            let variance = inner(&applied, &applied).re - active * active;
            assert!((report.energy - active - system.core_energy).abs() < 1e-11);
            assert!((report.variance - variance).abs() < 1e-10);
            assert!((report.norm_squared - 1.0).abs() < 1e-12);
            assert_eq!(report.determinants, trial.len());

            let exact = report.exact.as_ref().unwrap();
            let p0 = trial
                .determinants()
                .iter()
                .zip(trial.coefficients())
                .fold(0.0, |acc, (&bits, c)| {
                    acc + c * vector[usize::try_from(bits).unwrap()]
                })
                .powi(2);
            assert!(
                (exact.overlap - p0).abs() < 1e-9,
                "{} vs {p0}",
                exact.overlap
            );
            assert!((exact.ground_energy - reference).abs() < 1e-9);
            assert!((exact.excited_energy.unwrap() - spectrum[1]).abs() < 1e-9);
            assert!(!exact.degenerate);
            // A trial energy is never below the ground energy.
            assert!(report.energy >= reference - 1e-10);
            let qpe = report.qpe.unwrap();
            assert_eq!(qpe.kind, Kind::Exact);
            assert!((qpe.expected_repetitions - 1.0 / p0).abs() < 1e-6 / p0);
        }
    }
}

/// The bounds are below the exact overlap whenever the spectral inputs are
/// lower bounds, tight when the inputs are exact and the trial is good, and
/// absent when the trial energy is not below the excited bound.
#[test]
fn the_bounds_bound() {
    let ctx = Ctx::new();
    for u in [1.0, 4.0, 8.0] {
        let system = hubbard_molecular(4, 1.0, u);
        let spectrum = sector_spectrum(&system);
        let (e0, e1) = (spectrum[0], spectrum[1]);
        assert!(e1 - e0 > 1e-3);
        let trials = [
            Expansion::hartree_fock(4, 2, 2).unwrap(),
            exact_expansion(&system).truncated(8).unwrap().expansion,
        ];
        for trial in &trials {
            for (slack0, slack1) in [(0.0, 0.0), (0.3, 0.0), (0.0, 0.1), (0.5, 0.2)] {
                let options = Options {
                    ground_lower_bound: Some(e0 - slack0),
                    excited_lower_bound: Some(e1 - slack1),
                    ..Options::default()
                };
                let report =
                    overlap::run(&ctx, &system, &Trial::Determinants(trial), &options).unwrap();
                let p0 = report.exact.as_ref().unwrap().overlap;
                if report.energy < e1 - slack1 {
                    let eckart = report.eckart_bound.unwrap();
                    let variance = report.variance_bound.unwrap();
                    assert!(eckart <= p0 + 1e-9, "U={u}: Eckart {eckart} above {p0}");
                    assert!(
                        variance <= p0 + 1e-9,
                        "U={u}: variance {variance} above {p0}"
                    );
                } else {
                    assert!(report.eckart_bound.is_none() && report.variance_bound.is_none());
                }
            }
        }
        // Without the diagonalisation the repetition count rests on the
        // larger bound and says so. At weak coupling the eight-determinant
        // state is certified well above one half from its energy alone; at
        // strong coupling its energy is not below the excited level and
        // nothing is certified, which is reported as no figure at all.
        let options = Options {
            ground_lower_bound: Some(e0),
            excited_lower_bound: Some(e1),
            exact: false,
            ..Options::default()
        };
        let report =
            overlap::run(&ctx, &system, &Trial::Determinants(&trials[1]), &options).unwrap();
        assert!(report.exact.is_none());
        match report.qpe {
            Some(qpe) => {
                assert_eq!(qpe.kind, Kind::LowerBound);
                let bound = report
                    .eckart_bound
                    .unwrap()
                    .max(report.variance_bound.unwrap());
                assert!((qpe.success_probability - bound).abs() < 1e-15);
                assert!(bound > 0.0);
            }
            None => assert!(
                report.eckart_bound.is_none_or(|b| b <= 0.0)
                    && report.variance_bound.is_none_or(|b| b <= 0.0)
            ),
        }
        if u < 2.0 {
            let certified = report.qpe.unwrap().success_probability;
            assert!(certified > 0.9, "U={u}: {certified}");
        }
    }
}

/// The Hartree–Fock overlap falls as the interaction grows; a truncated CI
/// expansion, an MP2-inspired state and a matrix-product state recover it;
/// and the repetition count follows.
#[test]
fn overlap_decays_with_correlation_and_better_states_recover_it() {
    let ctx = Ctx::new();
    let mut hartree_fock = Vec::new();
    let mut repetitions = Vec::new();
    for u in [0.0, 1.0, 2.0, 4.0, 8.0, 12.0] {
        let system = hubbard_molecular(4, 1.0, u);
        let analyse = |trial: Trial<'_>| {
            overlap::run(&ctx, &system, &trial, &Options::default())
                .unwrap()
                .exact
                .unwrap()
                .overlap
        };
        let hf = Expansion::hartree_fock(4, 2, 2).unwrap();
        let p_hf = analyse(Trial::Determinants(&hf));
        let report = overlap::run(
            &ctx,
            &system,
            &Trial::Determinants(&hf),
            &Options::default(),
        )
        .unwrap();
        repetitions.push(report.qpe.unwrap().repetitions_for_confidence);
        hartree_fock.push(p_hf);
        if u == 0.0 {
            assert!((p_hf - 1.0).abs() < 1e-9, "without interaction HF is exact");
            continue;
        }
        // Selected CI: the eight leading determinants of the exact vector.
        // Their overlap with it is the weight they carry.
        let cut = exact_expansion(&system).truncated(8).unwrap();
        let p_sci = analyse(Trial::Determinants(&cut.expansion));
        assert!((p_sci - cut.kept_weight).abs() < 1e-9);
        assert!(p_sci > p_hf + 1e-3, "U={u}: {p_sci} vs {p_hf}");

        // A matrix-product state at half the full bond dimension of sixteen.
        let options = DmrgOptions {
            max_bond: 8,
            ..DmrgOptions::default()
        };
        let mps = dmrg::run(&ctx, &system, &options).unwrap().mps;
        let p_mps = analyse(Trial::Mps(&mps));
        assert!(p_mps > 0.95, "U={u}: {p_mps}");
        assert!(p_mps > p_hf + 0.02, "U={u}: {p_mps} vs {p_hf}");
        if u >= 12.0 {
            assert!(p_mps > 2.0 * p_hf, "U={u}: {p_mps} vs {p_hf}");
        }

        // The first-order state improves on Hartree–Fock while perturbation
        // theory is still reasonable.
        if u <= 4.0 {
            let p_mp2 = analyse(Trial::Determinants(&mp2_state(&system)));
            assert!(p_mp2 > p_hf + 1e-4, "U={u}: {p_mp2} vs {p_hf}");
        }
    }
    assert!(
        hartree_fock.windows(2).all(|w| w[1] < w[0] - 1e-4),
        "{hartree_fock:?}"
    );
    assert!(hartree_fock[5] < 0.5, "{hartree_fock:?}");
    assert!(
        repetitions.windows(2).all(|w| w[1] >= w[0]),
        "{repetitions:?}"
    );
    assert!(repetitions[5] > repetitions[0]);
}

/// The three exact overlaps — expansion with expansion, expansion with
/// matrix-product state, two matrix-product states — against inner products
/// of statevectors.
#[test]
fn overlaps_between_the_forms_agree_with_statevectors() {
    let ctx = Ctx::new();
    let system = hydrogen_chain(4, 2.0);
    let exact = exact_expansion(&system);
    let cut = exact.truncated(6).unwrap().expansion;
    let hf = Expansion::hartree_fock(4, 2, 2).unwrap();
    let capped = Mps::from_expansion(&ctx, &exact, 3).unwrap().mps;
    let full = Mps::from_expansion(&ctx, &exact, 64).unwrap().mps;
    let reference =
        |a: &Expansion, b: &Expansion| inner(&statevector(a), &statevector(b)).re.powi(2);
    let capped_expansion = capped.expansion(&ctx).unwrap();

    let dd = overlap::between(&Trial::Determinants(&hf), &Trial::Determinants(&cut)).unwrap();
    assert!((dd - reference(&hf, &cut)).abs() < 1e-13);
    for trial in [&hf, &cut] {
        let dm = overlap::between(&Trial::Determinants(trial), &Trial::Mps(&capped)).unwrap();
        let md = overlap::between(&Trial::Mps(&capped), &Trial::Determinants(trial)).unwrap();
        assert!((dm - reference(trial, &capped_expansion)).abs() < 1e-12);
        assert!((dm - md).abs() < 1e-15);
    }
    let mm = overlap::between(&Trial::Mps(&capped), &Trial::Mps(&full)).unwrap();
    assert!((mm - reference(&capped_expansion, &exact)).abs() < 1e-12);
    assert!(mm < 1.0 - 1e-6 && mm > 0.5, "{mm}");
    let same = overlap::between(&Trial::Mps(&full), &Trial::Mps(&full)).unwrap();
    assert!((same - 1.0).abs() < 1e-12);
}

/// The overlap of the Hartree–Fock state with matrix-product states of
/// growing bond dimension, extrapolated against discarded weight, lands
/// much closer to the exact overlap than the smallest bond dimension did.
#[test]
fn extrapolation_in_discarded_weight_approaches_the_exact_overlap() {
    let ctx = Ctx::new();
    let system = hubbard_molecular(4, 1.0, 8.0);
    let hf = Expansion::hartree_fock(4, 2, 2).unwrap();
    let exact = overlap::run(
        &ctx,
        &system,
        &Trial::Determinants(&hf),
        &Options::default(),
    )
    .unwrap()
    .exact
    .unwrap()
    .overlap;
    let mut points = Vec::new();
    for bond in [4, 6, 8, 12] {
        let options = DmrgOptions {
            max_bond: bond,
            ..DmrgOptions::default()
        };
        let found = dmrg::run(&ctx, &system, &options).unwrap();
        let weight = found.sweeps.last().unwrap().discarded_weight;
        let p = overlap::between(&Trial::Determinants(&hf), &Trial::Mps(&found.mps)).unwrap();
        points.push((weight, p));
    }
    assert!(points.windows(2).all(|w| w[1].0 < w[0].0), "{points:?}");
    let fit = overlap::extrapolate(&points).unwrap();
    assert_eq!(fit.points, 4);
    // An estimate and no more: the fit removes most of the error of the
    // smallest bond dimension, and is not as good as the largest one.
    let first_error = (points[0].1 - exact).abs();
    assert!(first_error > 0.05, "{points:?} vs exact {exact}");
    assert!(
        (fit.intercept - exact).abs() < 0.5 * first_error,
        "{fit:?} vs exact {exact}, points {points:?}"
    );
    assert!((fit.best_computed - points[3].1).abs() < 1e-15);
}

/// Two sites with no hopping: the two singly occupied determinants are
/// degenerate, so there is no single ground vector and the report says so.
#[test]
fn a_degenerate_ground_level_is_flagged() {
    let ctx = Ctx::new();
    let system = hubbard_sites(2, 0.0, 3.0, 1, 1);
    let trial = Expansion::single(2, 0b1001).unwrap();
    let report = overlap::run(
        &ctx,
        &system,
        &Trial::Determinants(&trial),
        &Options::default(),
    )
    .unwrap();
    let exact = report.exact.unwrap();
    assert!(exact.degenerate);
    assert!(exact.ground_energy.abs() < 1e-12);
    assert!((exact.overlap - 1.0).abs() < 1e-12);
    assert!(report.variance.abs() < 1e-12);
}

#[test]
fn estimates_are_labelled_as_estimates() {
    let ctx = Ctx::new();
    let system = hubbard_molecular(4, 1.0, 4.0);
    let spectrum = sector_spectrum(&system);
    let hf = Expansion::hartree_fock(4, 2, 2).unwrap();
    let options = Options {
        exact: false,
        ground_estimate: Some(spectrum[0] + 1e-3),
        gap_estimate: Some(spectrum[1] - spectrum[0]),
        ..Options::default()
    };
    let report = overlap::run(&ctx, &system, &Trial::Determinants(&hf), &options).unwrap();
    assert!(report.exact.is_none() && report.eckart_bound.is_none());
    match report.qpe {
        Some(qpe) => assert_eq!(qpe.kind, Kind::Estimate),
        None => assert!(report.estimate.unwrap() <= 0.0),
    }
    // Nothing supplied and nothing diagonalised: no figure, no repetitions.
    let bare = Options {
        exact: false,
        ..Options::default()
    };
    let report = overlap::run(&ctx, &system, &Trial::Determinants(&hf), &bare).unwrap();
    assert!(report.qpe.is_none() && report.estimate.is_none());
    assert!(report.energy.is_finite() && report.variance > 0.0);
}

#[test]
fn refusals_cancellation_and_memory() {
    let ctx = Ctx::new();
    let system = hubbard_molecular(4, 1.0, 2.0);
    let options = Options::default();
    let run = |trial: &Expansion, options: &Options| {
        overlap::run(&ctx, &system, &Trial::Determinants(trial), options)
    };
    // Outside the sector, not normalised, the wrong number of orbitals.
    let wrong_sector = Expansion::hartree_fock(4, 3, 1).unwrap();
    assert!(matches!(
        run(&wrong_sector, &options),
        Err(QError::InvalidInput { .. })
    ));
    let loose = Expansion::new(4, vec![(0b0000_1111, 0.7), (0b1111_0000, 0.5)]).unwrap();
    assert!(matches!(
        run(&loose, &options),
        Err(QError::InvalidInput { .. })
    ));
    let other = Expansion::hartree_fock(3, 2, 2).unwrap();
    assert!(matches!(
        run(&other, &options),
        Err(QError::InvalidInput { .. })
    ));
    let hf = Expansion::hartree_fock(4, 2, 2).unwrap();
    for bad in [
        Options {
            confidence: 1.0,
            ..options
        },
        Options {
            confidence: 0.0,
            ..options
        },
        Options {
            ground_lower_bound: Some(f64::NAN),
            ..options
        },
    ] {
        assert!(matches!(run(&hf, &bad), Err(QError::InvalidInput { .. })));
    }
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        overlap::run(&cancelled, &system, &Trial::Determinants(&hf), &options),
        Err(QError::Cancelled { .. })
    ));
    // The exact diagonalisation of eight orbitals does not fit one mebibyte.
    let eight = hubbard_sites(8, 1.0, 2.0, 4, 4);
    let starved = Ctx::new().with_memory_limit(1 << 20);
    let trial = Expansion::hartree_fock(8, 4, 4).unwrap();
    assert!(matches!(
        overlap::run(&starved, &eight, &Trial::Determinants(&trial), &options),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(starved.memory().used(), 0);
    // Different orbital counts have no overlap.
    let small = Mps::from_expansion(&ctx, &other, 2).unwrap().mps;
    assert!(overlap::between(&Trial::Determinants(&hf), &Trial::Mps(&small)).is_err());
}

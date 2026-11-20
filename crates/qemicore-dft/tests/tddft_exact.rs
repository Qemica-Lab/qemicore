//! CIS and TDHF against closed forms and against the SCF crate's own Hessians.
//!
//! Hydrogen in a minimal basis has one occupied and one virtual orbital, so
//! every response matrix is a number and every reported quantity has a
//! formula in two orbital energies, two MO integrals and one dipole element.
//! Beyond that, `A + B` and `A − B` are the orbital Hessians the stability
//! analysis diagonalizes: the two must agree operator by operator and
//! eigenvalue by eigenvalue.

mod tddft_support;

use qemicore_basis::BasisSet;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_dft::functional::pbe::{Pbe, Pbe0};
use qemicore_dft::grid::GridSettings;
use qemicore_dft::tddft::operator::Operator;
use qemicore_dft::tddft::{Method, Molecular, Settings, Spin, casida, dense, tda};
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator, eri_index};
use qemicore_scf::ScfSettings;
use qemicore_scf::soscf::{self, SecondOrder};
use qemicore_tensor::dense::Matrix;
use tddft_support::{Case, eigenvalues, molecule, scf_settings};

fn one(spin: Spin) -> Settings {
    Settings {
        roots: 1,
        spin,
        tolerance: 1e-10,
        guard_roots: 0,
        ..Settings::default()
    }
}

/// H2/STO-3G: `Δ = ε_2 − ε_1`, `J = (11|22)`, `K = (12|12)`, `d = ⟨2|z|1⟩`.
///
/// ```text
/// CIS   singlet  ω = Δ + 2K − J            triplet  ω = Δ − J
/// TDHF  singlet  ω² = (Δ − J + K)(Δ − J + 3K)
///       triplet  ω² = (Δ − J + K)(Δ − J − K)
/// ```
///
/// With one pair the sum rule is one state: `f = (4/3) d² M` with `M = A`
/// (CIS) or `A − B` (TDHF), and `X ± Y = (M/ω)^{±1/2}`.
#[test]
fn hydrogen_in_a_minimal_basis_has_closed_forms() {
    let case = Case::new(tddft_support::h2(), "STO-3G", None, GridSettings::coarse());
    let scf = &case.scf;
    let c = &scf.coefficients;
    let n = 2;
    let eri = scf.eri.as_ref().expect("kept integrals");
    let mo = |p: usize, q: usize, r: usize, s: usize| {
        let mut total = 0.0;
        for mu in 0..n {
            for nu in 0..n {
                for lambda in 0..n {
                    for sigma in 0..n {
                        total += c.get(mu, p)
                            * c.get(nu, q)
                            * c.get(lambda, r)
                            * c.get(sigma, s)
                            * eri[eri_index(n, mu, nu, lambda, sigma)];
                    }
                }
            }
        }
        total
    };
    let gap = scf.orbital_energies[1] - scf.orbital_energies[0];
    let (j, k) = (mo(0, 0, 1, 1), mo(0, 1, 0, 1));
    let z = MdEngine::new()
        .one_electron(
            &case.ctx,
            &case.mol,
            &case.basis,
            OneElectronOperator::Dipole(Axis::Z),
            Derivative::Value,
        )
        .expect("dipole");
    let mut d = 0.0;
    for mu in 0..n {
        for nu in 0..n {
            d += c.get(mu, 1) * z.get(mu, nu) * c.get(nu, 0);
        }
    }
    println!("H2/STO-3G: gap {gap:.10} J {j:.10} K {k:.10} d {d:.10}");

    case.with_reference(|ctx, reference| {
        let cis_singlet = tda::cis(ctx, reference, one(Spin::Singlet)).expect("cis");
        let cis_triplet = tda::cis(ctx, reference, one(Spin::Triplet)).expect("cis");
        let tdhf_singlet = casida::tdhf(ctx, reference, one(Spin::Singlet)).expect("tdhf");
        let tdhf_triplet = casida::tdhf(ctx, reference, one(Spin::Triplet)).expect("tdhf");
        assert_eq!(cis_singlet.method, Method::Cis);
        assert_eq!(tdhf_singlet.method, Method::Tdhf);

        let a_singlet = gap + 2.0 * k - j;
        let a_triplet = gap - j;
        let minus = gap - j + k;
        let w_singlet = (minus * (gap - j + 3.0 * k)).sqrt();
        let w_triplet = (minus * (gap - j - k)).sqrt();
        let close = |value: f64, expected: f64, what: &str| {
            assert!(
                (value - expected).abs() < 1e-10,
                "{what}: {value:.12} vs closed form {expected:.12}"
            );
        };
        close(cis_singlet.states[0].energy, a_singlet, "CIS singlet");
        close(cis_triplet.states[0].energy, a_triplet, "CIS triplet");
        close(tdhf_singlet.states[0].energy, w_singlet, "TDHF singlet");
        close(tdhf_triplet.states[0].energy, w_triplet, "TDHF triplet");
        println!(
            "H2/STO-3G: CIS S {a_singlet:.8} T {a_triplet:.8}; TDHF S {w_singlet:.8} T {w_triplet:.8} Eh"
        );

        // Intensities. The dipole is along the bond; its sign follows the
        // state's phase convention, so the magnitude is what has a formula.
        let state = &cis_singlet.states[0];
        close(state.transition_dipole[2].abs(), 2.0_f64.sqrt() * d.abs(), "CIS dipole");
        close(state.oscillator_strength, 4.0 / 3.0 * d * d * a_singlet, "CIS f");
        assert!(state.transition_dipole[0].abs() < 1e-12 && state.transition_dipole[1].abs() < 1e-12);
        let state = &tdhf_singlet.states[0];
        close(state.oscillator_strength, 4.0 / 3.0 * d * d * minus, "TDHF f");
        let (right, left) = ((minus / w_singlet).sqrt(), (w_singlet / minus).sqrt());
        close(state.x[0], 0.5 * (right + left), "X");
        close(state.y.as_ref().expect("Y")[0], 0.5 * (right - left), "Y");
        close(state.x_norm - state.y_norm, 1.0, "normalisation");
        for result in [&cis_singlet, &tdhf_singlet] {
            let rule = result.sum_rule.expect("sum rule");
            close(rule.total, result.states[0].oscillator_strength, "one-state sum rule");
            assert_eq!(rule.electrons, 2);
        }
        // Triplets carry exact zeros and say why.
        for result in [&cis_triplet, &tdhf_triplet] {
            let state = &result.states[0];
            assert!(state.spin_forbidden && result.sum_rule.is_none());
            assert_eq!(state.oscillator_strength.to_bits(), 0.0_f64.to_bits());
        }
        // One pair, so the single contribution is the whole state.
        let lead = cis_singlet.states[0].contributions[0];
        assert_eq!((lead.occupied, lead.virtual_orbital), (0, 1));
        close(lead.weight, 1.0, "weight");
        // Units.
        close(
            cis_singlet.states[0].energy_ev(),
            a_singlet * 27.211_386_245_988,
            "eV",
        );
        close(
            cis_singlet.states[0].wavelength_nm() * cis_singlet.states[0].energy_ev(),
            1_239.841_984_332,
            "nm",
        );
    });
}

/// A deterministic trial vector with no symmetry.
fn trial(dimension: usize) -> Vec<f64> {
    (0..dimension)
        .map(|index| ((index as f64 + 1.0) * 0.618_033_988_749_895).fract() - 0.5)
        .collect()
}

/// `(A+B)` and `(A−B)` of a Hartree–Fock reference are the SCF crate's
/// orbital Hessians up to their documented factors: a quarter of `Rhf`'s and
/// of `RhfComplex`'s, half of `RhfTriplet`'s.
#[test]
fn the_operators_are_the_scf_orbital_hessians() {
    let case = Case::new(
        tddft_support::water(),
        "STO-3G",
        None,
        GridSettings::coarse(),
    );
    let ctx = &case.ctx;
    let molecular = Molecular::new(
        ctx,
        &case.mol,
        &case.basis,
        &MdEngine::new(),
        case.settings,
        &case.scf,
        None,
    )
    .expect("molecular");
    let interaction = molecular.interaction(ctx).expect("interaction");
    let reference = molecular
        .reference(ctx, &case.scf, &interaction)
        .expect("reference");
    let (o, v) = (reference.occupied(), reference.virtuals());
    let x = trial(o * v);
    let rotation = vec![Matrix::from_col_major(v, o, x.clone()).expect("rotation")];
    let coefficients = reference.coefficients();
    let compare = |ours: Vec<f64>, theirs: &soscf::Rotation, factor: f64, what: &str| {
        let worst = ours
            .iter()
            .zip(theirs[0].as_slice())
            .fold(0.0_f64, |w, (a, b)| w.max((a * factor - b).abs()));
        assert!(worst < 1e-11, "{what}: largest difference {worst:e}");
    };
    let singlet = Operator::new(&reference, Spin::Singlet);
    let triplet = Operator::new(&reference, Spin::Triplet);
    let real = soscf::Rhf::new(ctx, molecular.fock(), coefficients, o, &interaction).expect("rhf");
    compare(
        singlet.plus(ctx, &x).expect("plus"),
        &real.hessian_vector(&rotation).expect("hessian"),
        4.0,
        "singlet A+B against Rhf",
    );
    let spin = soscf::RhfTriplet::new(ctx, molecular.fock(), coefficients, o, &interaction)
        .expect("triplet");
    compare(
        triplet.plus(ctx, &x).expect("plus"),
        &spin.hessian_vector(&rotation).expect("hessian"),
        2.0,
        "triplet A+B against RhfTriplet",
    );
    let complex = soscf::RhfComplex::new(ctx, molecular.fock(), coefficients, o, &interaction)
        .expect("complex");
    for operator in [&singlet, &triplet] {
        compare(
            operator.minus(ctx, &x).expect("minus"),
            &complex.hessian_vector(&rotation).expect("hessian"),
            4.0,
            "A-B against RhfComplex",
        );
    }
}

/// The stability analysis the SCF runs reports the lowest eigenvalue of each
/// Hessian class; the response matrices must have the same ones. The water
/// rotation space has ten parameters, so the analysis is exhaustive and the
/// agreement is to rounding.
#[test]
fn the_lowest_eigenvalues_are_the_stability_analysis_ones() {
    let settings = ScfSettings {
        convergence: 1e-11,
        max_iterations: 200,
        keep_integrals: true,
        ..ScfSettings::default()
    };
    for (label, mol, basis) in [
        ("H2O", tddft_support::water(), "STO-3G"),
        ("H2", tddft_support::h2(), "STO-3G"),
    ] {
        let case = Case::with_settings(
            Ctx::new(),
            mol,
            basis,
            None,
            GridSettings::coarse(),
            settings,
        );
        let report = case.scf.stability.expect("the analysis ran");
        assert!(report.converged && report.search.exhaustive);
        let (real, spin, complex) = (
            report.internal,
            report.spin.expect("spin class"),
            report.complex.expect("complex class"),
        );
        case.with_reference(|ctx, reference| {
            let singlet = dense::matrices(ctx, reference, Spin::Singlet).expect("dense");
            let triplet = dense::matrices(ctx, reference, Spin::Triplet).expect("dense");
            let lowest = |m: &Matrix<f64>| eigenvalues(m)[0];
            let (plus_singlet, plus_triplet, minus) = (
                lowest(&singlet.plus),
                lowest(&triplet.plus),
                lowest(&singlet.minus),
            );
            println!(
                "{label}: lowest A+B singlet {plus_singlet:.8} triplet {plus_triplet:.8} A-B \
                 {minus:.8}; stability real {real:.8} spin {spin:.8} complex {complex:.8}"
            );
            assert!((4.0 * plus_singlet - real).abs() < 1e-8);
            assert!((2.0 * plus_triplet - spin).abs() < 1e-8);
            assert!((4.0 * minus - complex).abs() < 1e-8);
            assert!((lowest(&triplet.minus) - minus).abs() < 1e-12);

            // The lowest TDHF triplet root: ω² is bounded below by the
            // product of the two lowest eigenvalues, and equals it when the
            // space has one pair.
            let tdhf = casida::tdhf(ctx, reference, one(Spin::Triplet)).expect("tdhf");
            let square = tdhf.states[0].energy * tdhf.states[0].energy;
            let product = (spin / 2.0) * (complex / 4.0);
            assert!(square >= product - 1e-10, "{label}: {square} < {product}");
            if reference.dimension() == 1 {
                assert!(
                    (square - product).abs() < 1e-10,
                    "{label}: {square} vs {product}"
                );
            }
        });
    }
}

/// Every Tamm–Dancoff root lies at or above the corresponding root of the
/// full problem on a stable reference; the lowest is Thouless's bound.
#[test]
fn tamm_dancoff_energies_bound_the_full_ones_from_above() {
    for (name, functional) in [
        ("HF", None),
        (
            "PBE",
            Some(Box::new(Pbe) as Box<dyn qemicore_dft::functional::Functional>),
        ),
        ("PBE0", Some(Box::new(Pbe0))),
    ] {
        let case = Case::new(
            tddft_support::water(),
            "STO-3G",
            functional,
            GridSettings::coarse(),
        );
        case.with_reference(|ctx, reference| {
            let dimension = reference.dimension();
            for spin in [Spin::Singlet, Spin::Triplet] {
                let all = Settings {
                    roots: dimension,
                    ..one(spin)
                };
                let tamm_dancoff = tda::run(ctx, reference, all).expect("tda");
                let full = casida::run(ctx, reference, all).expect("full");
                for (upper, lower) in tamm_dancoff.states.iter().zip(&full.states) {
                    assert!(
                        upper.energy >= lower.energy - 1e-10,
                        "{name} {}: TDA {} below full {}",
                        spin.name(),
                        upper.energy,
                        lower.energy
                    );
                    assert!(
                        lower.y_norm >= 0.0 && (lower.x_norm - lower.y_norm - 1.0).abs() < 1e-9
                    );
                }
                // The coupling is not zero: the bound is strict somewhere.
                assert!(tamm_dancoff.states[0].energy - full.states[0].energy > 1e-6);
            }
        });
    }
}

/// Stretched hydrogen: restricted Hartree–Fock is triplet-unstable past the
/// Coulson–Fischer point. TDHF refuses the triplet by name while the singlet
/// and both Tamm–Dancoff problems still run; at long range the CIS triplet
/// itself falls below the reference and says so.
#[test]
fn a_triplet_unstable_reference_is_refused_by_name() {
    let settings = ScfSettings {
        convergence: 1e-11,
        max_iterations: 200,
        ..ScfSettings::default()
    };
    for (separation, cis_triplet_positive) in [(1.4, true), (3.0, false)] {
        let mol = molecule(&[("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, separation])], 0);
        let case = Case::with_settings(
            Ctx::new(),
            mol,
            "STO-3G",
            None,
            GridSettings::coarse(),
            settings,
        );
        // The SCF crate's own verdict, by its own solver.
        let report = case.scf.stability.expect("the analysis ran");
        let spin = report.spin.expect("spin class");
        assert!(
            spin < 0.0,
            "RHF at {separation} A should be triplet-unstable: {spin}"
        );
        case.with_reference(|ctx, reference| {
            let error =
                casida::tdhf(ctx, reference, one(Spin::Triplet)).expect_err("unstable reference");
            let QError::ScfUnstable {
                kind,
                lowest_eigenvalue,
            } = &error
            else {
                panic!("wrong refusal: {error:?}");
            };
            assert!(
                kind.starts_with("triplet real (A+B, restricted-to-unrestricted"),
                "{kind}"
            );
            // ω² = λ(A−B) λ(A+B) for one pair, with λ(A+B) = spin/2.
            let complex = report.complex.expect("complex class");
            assert!((lowest_eigenvalue - (spin / 2.0) * (complex / 4.0)).abs() < 1e-9);
            assert!(error.to_string().contains("unstable"), "{error}");

            casida::tdhf(ctx, reference, one(Spin::Singlet)).expect("the singlet is stable");
            let cis = tda::cis(ctx, reference, one(Spin::Triplet)).expect("CIS proceeds");
            println!(
                "H2 at {separation} A: stability spin {spin:.6}, TDHF triplet omega^2 \
                 {lowest_eigenvalue:.6}, CIS triplet {:.6} Eh, warnings {:?}",
                cis.states[0].energy, cis.warnings
            );
            assert_eq!(cis.states[0].energy > 0.0, cis_triplet_positive);
            assert_eq!(cis.warnings.is_empty(), cis_triplet_positive);
            if !cis_triplet_positive {
                assert!(cis.warnings[0].contains("unstable"), "{:?}", cis.warnings);
            }
        });
    }
}

/// The named entry points refuse the other kind of reference, and an
/// open-shell molecule is refused before any integral is computed.
#[test]
fn named_methods_refuse_the_wrong_reference() {
    let case = Case::new(
        tddft_support::h2(),
        "STO-3G",
        Some(Box::new(Pbe)),
        GridSettings::coarse(),
    );
    case.with_reference(|ctx, reference| {
        assert!(!reference.is_hartree_fock());
        for error in [
            tda::cis(ctx, reference, one(Spin::Singlet)).expect_err("CIS on Kohn-Sham"),
            casida::tdhf(ctx, reference, one(Spin::Singlet)).expect_err("TDHF on Kohn-Sham"),
        ] {
            assert!(matches!(error, QError::InvalidInput { .. }), "{error:?}");
        }
        assert_eq!(
            tda::run(ctx, reference, one(Spin::Singlet))
                .expect("tda")
                .method,
            Method::Tda
        );
        assert_eq!(
            casida::run(ctx, reference, one(Spin::Singlet))
                .expect("tddft")
                .method,
            Method::Tddft
        );
    });

    // A triplet molecule with a closed-shell result attached to it.
    let hf = Case::new(tddft_support::h2(), "STO-3G", None, GridSettings::coarse());
    let mut open = hf.mol.clone();
    open.multiplicity = 3;
    let basis = BasisSet::build("STO-3G", &open).expect("basis");
    let refused = Molecular::new(
        &hf.ctx,
        &open,
        &basis,
        &MdEngine::new(),
        scf_settings(),
        &hf.scf,
        None,
    )
    .expect_err("open shell");
    assert!(
        matches!(&refused, QError::Unsupported { what, .. } if what.contains("open-shell")),
        "{refused:?}"
    );
}

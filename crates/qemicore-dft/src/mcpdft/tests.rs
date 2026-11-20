//! The translation at a point, the single-determinant limit on a real
//! molecule, the quadrature's contracts, and the refusals.
//!
//! A multiconfigurational wavefunction is not available below the
//! correlation layer; `qemicore-corr/tests/mcpdft.rs` runs this module on
//! CASSCF and state-averaged CASSCF densities.

use super::*;
use crate::functional::lda::Svwn;
use crate::functional::pbe::{Pbe, Pbe0};
use crate::functional::scan::Scan;
use crate::grid::GridSettings;
use crate::xc::XcIntegrator;
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator, Repulsion, Screening,
};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::rhf::{self, ScfSettings};
use qemicore_scf::stability::StabilityMode;

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("O", Point::angstrom(0.0, 0.0, 0.0)).expect("O"),
            Atom::new("H", Point::angstrom(0.0, 0.757, 0.587)).expect("H"),
            Atom::new("H", Point::angstrom(0.0, -0.757, 0.587)).expect("H"),
        ],
        0,
        1,
    )
    .expect("molecule")
}

/// A converged closed-shell determinant and its Hamiltonian.
struct Determinant {
    mol: Molecule,
    basis: BasisSet,
    core: Matrix<f64>,
    eri: Repulsion,
    coefficients: Matrix<f64>,
    density: Matrix<f64>,
    occupied: usize,
    nuclear: f64,
}

fn determinant() -> Determinant {
    let ctx = Ctx::new();
    let mol = water();
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let engine = MdEngine::new();
    let one = |operator| {
        engine
            .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let core = one(OneElectronOperator::Kinetic)
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
        .expect("core Hamiltonian");
    let eri = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .expect("two-electron integrals");
    let mut settings = ScfSettings::default();
    settings.stability.mode = StabilityMode::Off;
    let scf = rhf::run(&ctx, &mol, &basis, &engine, settings).expect("scf");
    // The density of the returned orbitals, 2 C Cᵀ, written out here: the
    // driver's own density is that of the iteration before, equal only to
    // the convergence threshold.
    let n = scf.coefficients.rows();
    let mut density = Matrix::zeros(n, n);
    for mu in 0..n {
        for nu in 0..n {
            let sum: f64 = (0..scf.n_occupied)
                .map(|i| scf.coefficients.get(mu, i) * scf.coefficients.get(nu, i))
                .sum();
            density.set(mu, nu, 2.0 * sum);
        }
    }
    Determinant {
        mol,
        basis,
        core,
        eri: Repulsion::Dense(eri),
        coefficients: scf.coefficients,
        density,
        occupied: scf.n_occupied,
        nuclear: scf.energy_nuclear,
    }
}

/// The densities of `m` doubly occupied orbitals written as an active space:
/// `D = 2δ`, `Γ_tuvw = 4δ_tu δ_vw − 2δ_tw δ_uv`.
fn closed_shell_densities(m: usize) -> (Vec<f64>, Vec<f64>) {
    let mut one = vec![0.0; m * m];
    let mut two = vec![0.0; m * m * m * m];
    for t in 0..m {
        one[t * m + t] = 2.0;
        for v in 0..m {
            two[((t * m + t) * m + v) * m + v] += 4.0;
            two[((t * m + v) * m + v) * m + t] -= 2.0;
        }
    }
    (one, two)
}

fn grid(mol: &Molecule, settings: GridSettings) -> MolecularGrid {
    MolecularGrid::build(&Ctx::new(), mol, settings).expect("grid")
}

fn relative(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

#[test]
fn the_fully_translated_polynomial_is_the_one_that_meets_the_square_root_at_r0() {
    // A x⁵ + B x⁴ + C x³ at x = R0 − R1 must equal √(1 − R0) in value, slope
    // and curvature. Three linear conditions on (A, B, C), solved here by
    // Cramer's rule, independent of the constants under test.
    let x = FT_R0 - FT_R1;
    let s = (1.0 - FT_R0).sqrt();
    let rhs = [s, -0.5 / s, -0.25 / (s * s * s)];
    let rows = [
        [x.powi(5), x.powi(4), x.powi(3)],
        [5.0 * x.powi(4), 4.0 * x.powi(3), 3.0 * x.powi(2)],
        [20.0 * x.powi(3), 12.0 * x.powi(2), 6.0 * x],
    ];
    let det = |m: [[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let base = det(rows);
    let solved: Vec<f64> = (0..3)
        .map(|column| {
            let mut replaced = rows;
            for (row, value) in replaced.iter_mut().zip(rhs) {
                row[column] = value;
            }
            det(replaced) / base
        })
        .collect();
    for (label, printed, derived) in [
        ("A", FT_A, solved[0]),
        ("B", FT_B, solved[1]),
        ("C", FT_C, solved[2]),
    ] {
        assert!(
            (printed - derived).abs() < 5e-8,
            "{label}: printed {printed:.8}, continuity conditions give {derived:.10}"
        );
    }

    // And the function itself: continuous with its slope at both ends.
    let step = 1e-9;
    for edge in [FT_R0, FT_R1] {
        let (below, slope_below) = fully_translated_zeta(edge - step);
        let (above, slope_above) = fully_translated_zeta(edge + step);
        assert!((below - above).abs() < 1e-7, "zeta jumps at {edge}");
        assert!(
            (slope_below - slope_above).abs() < 1e-6,
            "the slope jumps at {edge}: {slope_below} against {slope_above}"
        );
    }
    assert_eq!(fully_translated_zeta(FT_R1 + 0.1), (0.0, 0.0));
    // The published value at a single determinant's ratio is not zero.
    assert!((fully_translated_zeta(1.0).0 - 0.132_170_9).abs() < 1e-6);
}

#[test]
fn a_single_determinant_point_translates_back_to_its_own_spin_densities() {
    let functional = OnTopFunctional::named("tPBE").expect("tPBE");
    for (alpha, beta) in [(0.3, 0.3), (0.4, 0.1), (0.25, 0.0), (1e-3, 7e-4)] {
        let rho: f64 = alpha + beta;
        let gradient = [0.2 * rho, -0.1 * rho, 0.05 * rho];
        let point = OnTopPoint {
            rho,
            grad_rho: gradient,
            pi: alpha * beta,
            grad_pi: [0.0; 3],
        };
        let translated = functional.translate(&point);
        assert!((translated.rho_alpha - alpha).abs() < 1e-9 * rho, "alpha");
        assert!((translated.rho_beta - beta).abs() < 1e-9 * rho, "beta");
        // The gradients are split in the ratio of the densities.
        let sigma: f64 = gradient.iter().map(|g| g * g).sum();
        let share = alpha / rho;
        assert!((translated.sigma_aa - share * share * sigma).abs() < 1e-9 * sigma);
        assert!((translated.sigma_ab - share * (1.0 - share) * sigma).abs() < 1e-9 * sigma);
        assert!(
            (translated.sigma_aa + 2.0 * translated.sigma_ab + translated.sigma_bb - sigma).abs()
                < 1e-12 * sigma,
            "the effective gradients must sum to the density's"
        );
    }
}

#[test]
fn excess_and_negative_on_top_density_are_handled_as_documented() {
    for name in ["tPBE", "ftPBE"] {
        let functional = OnTopFunctional::named(name).expect("functional");
        // R = 1.6: more pairs on top than an unpolarised determinant has.
        let excess = functional.translate(&OnTopPoint {
            rho: 0.5,
            grad_rho: [0.1, 0.0, 0.0],
            pi: 0.1,
            grad_pi: [0.3, 0.2, 0.1],
        });
        assert_eq!(excess.rho_alpha.to_bits(), 0.25_f64.to_bits(), "{name}");
        assert_eq!(excess.rho_beta.to_bits(), 0.25_f64.to_bits(), "{name}");
        assert_eq!(
            excess.sigma_aa.to_bits(),
            excess.sigma_bb.to_bits(),
            "{name}"
        );
        assert!((excess.sigma_aa - 0.25 * 0.01).abs() < 1e-17, "{name}");

        // Π = −1e-20 is rounding, and must not push ζ past one.
        let negative = functional.translate(&OnTopPoint {
            rho: 0.5,
            grad_rho: [0.1, 0.0, 0.0],
            pi: -1e-20,
            grad_pi: [0.0; 3],
        });
        assert_eq!(negative.rho_alpha.to_bits(), 0.5_f64.to_bits(), "{name}");
        assert_eq!(negative.rho_beta.to_bits(), 0.0_f64.to_bits(), "{name}");
        assert!(
            functional
                .energy_density(&OnTopPoint {
                    rho: 0.5,
                    grad_rho: [0.1, 0.0, 0.0],
                    pi: -1e-20,
                    grad_pi: [0.0; 3],
                })
                .is_finite()
        );
    }
}

#[test]
fn fully_translated_gradients_are_the_derivatives_of_the_translated_densities() {
    // ρ and Π along a line, chosen so R sweeps all three regimes; the
    // effective spin densities are differentiated numerically and compared
    // with the gradient invariants the translation returns.
    let functional = OnTopFunctional::named("ftPBE").expect("ftPBE");
    let rho = |x: f64| 0.4 + 0.1 * (1.3 * x).sin();
    let ratio = |x: f64| 0.2 + 1.1 * x;
    let pi = |x: f64| 0.25 * ratio(x) * rho(x) * rho(x);
    let at = |x: f64| {
        let h = 1e-5;
        OnTopPoint {
            rho: rho(x),
            grad_rho: [(rho(x + h) - rho(x - h)) / (2.0 * h), 0.0, 0.0],
            pi: pi(x),
            grad_pi: [(pi(x + h) - pi(x - h)) / (2.0 * h), 0.0, 0.0],
        }
    };
    let mut regimes = [false; 3];
    for step in 0..40 {
        let x = 0.02 + 0.024 * f64::from(step);
        let r = ratio(x);
        // Stay off the two joins, where a centred difference straddles them.
        if (r - FT_R0).abs() < 1e-3 || (r - FT_R1).abs() < 1e-3 {
            continue;
        }
        regimes[if r < FT_R0 {
            0
        } else if r <= FT_R1 {
            1
        } else {
            2
        }] = true;
        let h = 1e-5;
        let (plus, minus) = (
            functional.translate(&at(x + h)),
            functional.translate(&at(x - h)),
        );
        let d_alpha = (plus.rho_alpha - minus.rho_alpha) / (2.0 * h);
        let d_beta = (plus.rho_beta - minus.rho_beta) / (2.0 * h);
        let here = functional.translate(&at(x));
        for (label, got, want) in [
            ("aa", here.sigma_aa, d_alpha * d_alpha),
            ("ab", here.sigma_ab, d_alpha * d_beta),
            ("bb", here.sigma_bb, d_beta * d_beta),
        ] {
            assert!(
                (got - want).abs() < 1e-6 * (1.0 + want.abs()),
                "sigma_{label} at R = {r:.3}: {got:.10} against {want:.10}"
            );
        }
    }
    assert_eq!(regimes, [true; 3], "the sweep must visit every regime");
}

#[test]
fn names_resolve_and_everything_else_is_refused_by_name() {
    for (given, name, translation, gradient) in [
        ("tPBE", "tPBE", Translation::Translated, true),
        ("tpbe", "tPBE", Translation::Translated, true),
        ("tBLYP", "tBLYP", Translation::Translated, true),
        ("tSVWN", "tSVWN", Translation::Translated, false),
        ("TSVWN", "tSVWN", Translation::Translated, false),
        ("ftPBE", "ftPBE", Translation::FullyTranslated, true),
        ("ftBLYP", "ftBLYP", Translation::FullyTranslated, true),
        ("ftsvwn", "ftSVWN", Translation::FullyTranslated, false),
    ] {
        let functional = OnTopFunctional::named(given).expect(given);
        assert_eq!(functional.name(), name);
        assert_eq!(functional.translation(), translation);
        assert_eq!(functional.needs_gradient(), gradient);
    }
    for given in [
        "PBE", "tPBE0", "tB3LYP", "tSCAN", "", "t", "ft", "CMS-tPBE", "L-tPBE", "tLDA", "ftLDA",
    ] {
        let err = OnTopFunctional::named(given).expect_err(given);
        assert!(
            matches!(err, QError::Unsupported { .. }),
            "{given:?}: {err:?}"
        );
    }

    let tpbe0 = Method::named("tPBE0").expect("tPBE0");
    assert_eq!(tpbe0.functional.name(), "tPBE");
    assert_eq!(tpbe0.lambda.to_bits(), TPBE0_LAMBDA.to_bits());
    assert_eq!(tpbe0.lambda.to_bits(), 0.25_f64.to_bits());
    let tpbe = Method::named("tPBE").expect("tPBE");
    assert_eq!(tpbe.lambda.to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        Method::named("ftBLYP")
            .and_then(|m| m.with_lambda(0.4))
            .expect("lambda")
            .lambda
            .to_bits(),
        0.4_f64.to_bits()
    );
    assert!(matches!(
        Method::named("PBE0"),
        Err(QError::Unsupported { .. })
    ));
    assert!(matches!(
        Method::named("tPBE").and_then(|m| m.with_lambda(1.5)),
        Err(QError::InvalidInput { .. })
    ));

    // A parent that is more than a functional of the spin densities.
    for parent in [Box::new(Pbe0) as Box<dyn Functional>, Box::new(Scan)] {
        let name = parent.name();
        let err = OnTopFunctional::new(parent, Translation::Translated).expect_err(name);
        assert!(matches!(err, QError::Unsupported { .. }), "{name}: {err:?}");
    }
    // Any pure functional translates under its own name.
    let custom = OnTopFunctional::new(Box::new(Svwn), Translation::FullyTranslated).expect("svwn");
    assert_eq!(custom.name(), "ftSVWN");
    assert_eq!(custom.parent_name(), "SVWN");
}

#[test]
fn the_hybrid_is_exact_at_both_ends() {
    let (wavefunction, pair_density) = (-1.123_456_789_012_345_6, -1.176_543_210_987_654_3);
    assert_eq!(
        hybrid(1.0, wavefunction, pair_density)
            .expect("one")
            .to_bits(),
        wavefunction.to_bits()
    );
    assert_eq!(
        hybrid(0.0, wavefunction, pair_density)
            .expect("zero")
            .to_bits(),
        pair_density.to_bits()
    );
    let quarter = hybrid(TPBE0_LAMBDA, wavefunction, pair_density).expect("quarter");
    assert!((quarter - (0.25 * wavefunction + 0.75 * pair_density)).abs() < 1e-15);
    for lambda in [-0.1, 1.1, f64::NAN] {
        assert!(matches!(
            hybrid(lambda, wavefunction, pair_density),
            Err(QError::InvalidInput { .. })
        ));
    }
    assert!(hybrid(0.5, f64::NAN, pair_density).is_err());
}

#[test]
fn a_translated_functional_of_a_closed_shell_determinant_is_its_parent() {
    let ctx = Ctx::new();
    let d = determinant();
    let grid = grid(&d.mol, GridSettings::medium());
    let half = d.density.axpy(-0.5, &d.density).expect("half");
    let all: Vec<usize> = (0..d.occupied).collect();

    for (name, parent) in [
        ("tSVWN", Box::new(Svwn) as Box<dyn Functional>),
        ("tPBE", Box::new(Pbe)),
    ] {
        let kohn_sham = XcIntegrator::new(&ctx, parent, grid.clone(), &d.basis)
            .expect("integrator")
            .evaluate_closed(&ctx, &half)
            .expect("xc");
        let functional = OnTopFunctional::named(name).expect(name);

        // The same determinant three ways: all core; the highest orbital as
        // an active space of one; every occupied orbital active.
        let mut energies = Vec::new();
        for active in [0, 1, d.occupied] {
            let (one, two) = closed_shell_densities(active);
            let wavefunction = Wavefunction {
                coefficients: &d.coefficients,
                core: &all[..d.occupied - active],
                active: &all[d.occupied - active..],
                one: &one,
                two: &two,
            };
            let got = on_top(&ctx, &functional, &wavefunction, &d.basis, &grid).expect("on-top");
            assert!(
                relative(got.energy, kohn_sham.energy) < 1e-11,
                "{name}, {active} active: {:.14} against Kohn-Sham {:.14}",
                got.energy,
                kohn_sham.energy
            );
            assert!(relative(got.electrons, kohn_sham.electrons) < 1e-12);
            energies.push(got);
        }
        // ∫Π = ∫ρ²/4, the same number whichever way the orbitals are split.
        assert!(relative(energies[1].on_top_integral, energies[0].on_top_integral) < 1e-12);
        assert!(relative(energies[2].on_top_integral, energies[0].on_top_integral) < 1e-12);
    }
}

#[test]
fn the_energy_of_a_determinant_is_the_parent_functional_at_its_density() {
    // E_PDFT[tPBE] of a Hartree-Fock determinant is the PBE energy functional
    // at the Hartree-Fock density, assembled here from separate pieces.
    let ctx = Ctx::new();
    let d = determinant();
    let grid = grid(&d.mol, GridSettings::medium());
    let half = d.density.axpy(-0.5, &d.density).expect("half");
    let xc = XcIntegrator::new(&ctx, Box::new(Pbe), grid.clone(), &d.basis)
        .expect("integrator")
        .evaluate_closed(&ctx, &half)
        .expect("xc")
        .energy;
    let j = d.eri.build_j(&ctx, &d.density).expect("J");
    let n = d.density.rows();
    let mut one_electron = 0.0;
    let mut coulomb = 0.0;
    for mu in 0..n {
        for nu in 0..n {
            one_electron += d.core.get(mu, nu) * d.density.get(mu, nu);
            coulomb += 0.5 * j.get(mu, nu) * d.density.get(mu, nu);
        }
    }
    let want = d.nuclear + one_electron + coulomb + xc;

    let all: Vec<usize> = (0..d.occupied).collect();
    let (one, two) = closed_shell_densities(2);
    let wavefunction = Wavefunction {
        coefficients: &d.coefficients,
        core: &all[..d.occupied - 2],
        active: &all[d.occupied - 2..],
        one: &one,
        two: &two,
    };
    let functional = OnTopFunctional::named("tPBE").expect("tPBE");
    let hamiltonian = Hamiltonian {
        core_hamiltonian: &d.core,
        nuclear_repulsion: d.nuclear,
    };
    let got = run(
        &ctx,
        &hamiltonian,
        &d.eri,
        &wavefunction,
        &functional,
        &d.basis,
        &grid,
    )
    .expect("run");
    assert!(
        (got.total - want).abs() < 1e-10,
        "{:.12} against {want:.12}",
        got.total
    );
    assert_eq!(got.functional, "tPBE");
    assert!((got.classical.one_electron - one_electron).abs() < 1e-10);
    assert!((got.classical.coulomb - coulomb).abs() < 1e-10);
    assert_eq!(got.classical.nuclear.to_bits(), d.nuclear.to_bits());
    assert_eq!(
        got.total.to_bits(),
        (got.classical.total() + got.on_top.energy).to_bits()
    );

    // The density handed to the Coulomb build is the determinant's.
    let rebuilt = density(&ctx, &wavefunction).expect("density");
    let worst = rebuilt
        .axpy(-1.0, &d.density)
        .expect("difference")
        .max_abs();
    assert!(worst < 1e-12, "density differs by {worst:e}");
    assert!(rebuilt.is_symmetric(0.0));
    assert!((got.on_top.electrons - 10.0).abs() < 1e-5);
}

#[test]
fn the_quadrature_converges_with_the_grid_and_counts_electrons() {
    let ctx = Ctx::new();
    let d = determinant();
    let all: Vec<usize> = (0..d.occupied).collect();
    let (one, two) = closed_shell_densities(2);
    let wavefunction = Wavefunction {
        coefficients: &d.coefficients,
        core: &all[..d.occupied - 2],
        active: &all[d.occupied - 2..],
        one: &one,
        two: &two,
    };
    let functional = OnTopFunctional::named("ftPBE").expect("ftPBE");
    let energies: Vec<OnTop> = [
        GridSettings::coarse(),
        GridSettings::medium(),
        GridSettings::fine(),
    ]
    .into_iter()
    .map(|settings| {
        on_top(
            &ctx,
            &functional,
            &wavefunction,
            &d.basis,
            &grid(&d.mol, settings),
        )
        .expect("on-top")
    })
    .collect();
    for e in &energies {
        println!(
            "ftPBE water/STO-3G: {} points, E_ot {:.10}, electrons {:.10}, on-top {:.10}",
            e.points, e.energy, e.electrons, e.on_top_integral
        );
    }
    let fine = energies[2];
    assert!((energies[0].energy - fine.energy).abs() < 5e-4);
    assert!((energies[1].energy - fine.energy).abs() < 2e-5);
    assert!(
        (energies[1].energy - fine.energy).abs() <= (energies[0].energy - fine.energy).abs(),
        "the medium grid must be no further from the fine one than the coarse grid is"
    );
    assert!((fine.electrons - 10.0).abs() < 1e-5);
}

#[test]
fn the_result_does_not_depend_on_the_thread_count() {
    let ctx = Ctx::new();
    let d = determinant();
    let grid = grid(&d.mol, GridSettings::coarse());
    assert!(grid.len() > SLAB, "the grid must span more than one slab");
    let all: Vec<usize> = (0..d.occupied).collect();
    let (one, two) = closed_shell_densities(3);
    let wavefunction = Wavefunction {
        coefficients: &d.coefficients,
        core: &all[..d.occupied - 3],
        active: &all[d.occupied - 3..],
        one: &one,
        two: &two,
    };
    for name in ["tPBE", "ftBLYP"] {
        let functional = OnTopFunctional::named(name).expect(name);
        let in_pool = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool")
                .install(|| {
                    on_top(&ctx, &functional, &wavefunction, &d.basis, &grid).expect("on-top")
                })
        };
        let serial = in_pool(1);
        for threads in [2, 3, 8] {
            let parallel = in_pool(threads);
            for (label, a, b) in [
                ("energy", serial.energy, parallel.energy),
                ("electrons", serial.electrons, parallel.electrons),
                ("on-top", serial.on_top_integral, parallel.on_top_integral),
            ] {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{name} {label} on {threads} threads"
                );
            }
        }
    }
}

#[test]
fn malformed_wavefunctions_memory_and_cancellation_are_refused() {
    let ctx = Ctx::new();
    let d = determinant();
    let grid = grid(&d.mol, GridSettings::coarse());
    let functional = OnTopFunctional::named("tPBE").expect("tPBE");
    let all: Vec<usize> = (0..d.occupied).collect();
    let (one, two) = closed_shell_densities(2);
    let good = Wavefunction {
        coefficients: &d.coefficients,
        core: &all[..d.occupied - 2],
        active: &all[d.occupied - 2..],
        one: &one,
        two: &two,
    };
    let refused = |wavefunction: Wavefunction<'_>, label: &str| {
        let err = on_top(&ctx, &functional, &wavefunction, &d.basis, &grid).expect_err(label);
        assert!(
            matches!(err, QError::InvalidInput { .. }),
            "{label}: {err:?}"
        );
    };

    // The two-particle density in physicists' order ⟨tv|uw⟩ fails the trace.
    let m = 2;
    let mut physicist = vec![0.0; 16];
    for t in 0..m {
        for u in 0..m {
            for v in 0..m {
                for w in 0..m {
                    physicist[((t * m + v) * m + u) * m + w] = two[((t * m + u) * m + v) * m + w];
                }
            }
        }
    }
    refused(
        Wavefunction {
            two: &physicist,
            ..good
        },
        "another index convention",
    );
    let mut asymmetric = one.clone();
    asymmetric[1] = 0.1;
    refused(
        Wavefunction {
            one: &asymmetric,
            ..good
        },
        "asymmetric one-particle density",
    );
    refused(
        Wavefunction {
            one: &one[..3],
            ..good
        },
        "short density",
    );
    refused(
        Wavefunction {
            core: &[0, 0],
            ..good
        },
        "repeated orbital",
    );
    refused(
        Wavefunction {
            active: &[3, 99],
            ..good
        },
        "orbital out of range",
    );
    let mut not_finite = two.clone();
    not_finite[0] = f64::NAN;
    refused(
        Wavefunction {
            two: &not_finite,
            ..good
        },
        "non-finite density",
    );
}

#[test]
fn memory_is_admitted_at_the_quote_and_cancellation_is_honoured() {
    let ctx = Ctx::new();
    let d = determinant();
    let grid = grid(&d.mol, GridSettings::coarse());
    let functional = OnTopFunctional::named("tPBE").expect("tPBE");
    let all: Vec<usize> = (0..d.occupied).collect();
    let (one, two) = closed_shell_densities(2);
    let good = Wavefunction {
        coefficients: &d.coefficients,
        core: &all[..d.occupied - 2],
        active: &all[d.occupied - 2..],
        one: &one,
        two: &two,
    };

    // Memory: the quote covers the run, and one byte less than the module's
    // own reservation does not.
    let fine = self::grid(&d.mol, GridSettings::fine());
    let quote = workspace_bytes(&ctx, &d.basis, fine.len(), 3, 2, true).expect("quote");
    let own = own_bytes(d.basis.n_functions(), fine.len(), 3, 2).expect("own");
    assert!(
        own >= qemicore_common::ctx::MemoryBudget::THRESHOLD,
        "the fine grid's reservation ({own} bytes) must be large enough to be accounted"
    );
    let enough = Ctx::new().with_memory_limit(quote);
    on_top(&enough, &functional, &good, &d.basis, &fine).expect("within the quote");
    assert_eq!(
        enough.memory().used(),
        0,
        "the reservation must be released"
    );
    let short = Ctx::new().with_memory_limit(own - 1);
    assert!(matches!(
        on_top(&short, &functional, &good, &d.basis, &fine),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        on_top(&cancelled, &functional, &good, &d.basis, &grid),
        Err(QError::Cancelled { .. })
    ));

    // The classical half checks its matrices.
    let j = d.eri.build_j(&ctx, &d.density).expect("J");
    assert!(classical(&d.core, f64::NAN, &d.density, &j).is_err());
    assert!(classical(&Matrix::zeros(2, 2), 0.0, &d.density, &j).is_err());
}

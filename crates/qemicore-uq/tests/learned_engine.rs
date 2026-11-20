//! A rung trained on the engine's own energies and gradients in three
//! dimensions: water, RHF/STO-3G corrected to MP2/STO-3G, described by the
//! pair-power-mean descriptor. Its corrections are checked against fresh
//! engine calculations, its forces and their calibrated interval against
//! finite differences of the engine's own correction, and a distorted water
//! is dropped.
//!
//! The gradients are central differences of the engine's energies in the
//! two bond lengths and the angle (step `2e-3` Bohr or radian, error of
//! order `1e-7`, far below the learning error), carried to Cartesian
//! coordinates by the closed-form derivatives of the internal coordinates:
//! the energy depends on nothing else.
//!
//! The engine runs inside the test through the workspace's SCF and MP2
//! libraries (dev-dependencies of lower rank, `tests/tests/layering.rs`);
//! nothing external is called.
#![allow(clippy::cast_precision_loss, clippy::float_cmp)] // Exact equalities are the point: bits kept, values copied.

mod learned_support;

use std::sync::OnceLock;

use learned_support::{SplitMix64, Triatomic};
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_corr::{Mp2Settings, mp2};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Screening};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::{ScfSettings, rhf};
use qemicore_uq::learned::calibrate::Domain;
use qemicore_uq::learned::gp::{Hyper, Search};
use qemicore_uq::learned::invariants;
use qemicore_uq::learned::rung::Query;
use qemicore_uq::learned::train::{self, Gradients, Record, TrainingSet};
use qemicore_uq::learned::{LearnedRung, Ruling};

/// `(E_RHF, E_MP2)` of water at `positions` (Bohr; O, H, H), STO-3G.
fn engine(positions: &[[f64; 3]; 3]) -> (f64, f64) {
    let ctx = Ctx::new();
    let atoms = ["O", "H", "H"]
        .iter()
        .zip(positions)
        .map(|(symbol, [x, y, z])| Atom::new(symbol, Point::bohr(*x, *y, *z)).expect("atom"))
        .collect();
    let molecule = Molecule::new(atoms, 0, 1).expect("molecule");
    let basis = BasisSet::build("STO-3G", &molecule).expect("basis");
    let integrals = MdEngine::new();
    let scf = rhf::run(
        &ctx,
        &molecule,
        &basis,
        &integrals,
        ScfSettings {
            convergence: 1e-10,
            max_iterations: 200,
            ..ScfSettings::default()
        },
    )
    .expect("scf");
    let eri = integrals
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .expect("eri");
    let correlation = mp2::run(
        &ctx,
        &eri,
        &scf.coefficients,
        &scf.orbital_energies,
        scf.n_occupied,
        Mp2Settings::default(),
    )
    .expect("mp2")
    .correlation;
    (scf.energy_total, scf.energy_total + correlation)
}

fn water() -> invariants::Settings {
    invariants::Settings {
        composition: vec![(1, 2), (8, 1)],
        jacobian: true,
    }
}

const STEP: f64 = 2e-3;

/// `(∇E_RHF, ∇E_MP2)`, Cartesian in atom order: central differences in
/// `(r₁, r₂, θ)` through the chain rule `∂E/∂R = Σ_q ∂E/∂q · ∂q/∂R`.
fn engine_gradients(positions: &[[f64; 3]; 3]) -> (Vec<f64>, Vec<f64>) {
    let bond = |atom: usize| {
        let v = [
            positions[atom][0] - positions[0][0],
            positions[atom][1] - positions[0][1],
            positions[atom][2] - positions[0][2],
        ];
        let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        (r, [v[0] / r, v[1] / r, v[2] / r])
    };
    let ((r1, u1), (r2, u2)) = (bond(1), bond(2));
    let cosine = u1[0] * u2[0] + u1[1] * u2[1] + u1[2] * u2[2];
    let theta = cosine.acos();
    let sine = theta.sin();
    let mut low_internal = [0.0; 3];
    let mut high_internal = [0.0; 3];
    for q in 0..3 {
        let shifted = |sign: f64| {
            let mut internal = [r1, r2, theta];
            internal[q] += sign * STEP;
            engine(&Triatomic::place(internal[0], internal[1], internal[2]))
        };
        let (plus, minus) = (shifted(1.0), shifted(-1.0));
        low_internal[q] = (plus.0 - minus.0) / (2.0 * STEP);
        high_internal[q] = (plus.1 - minus.1) / (2.0 * STEP);
    }
    let cartesian = |d: [f64; 3]| {
        let mut gradient = vec![0.0; 9];
        for k in 0..3 {
            // ∂r₁/∂H₁ = u₁, ∂r₂/∂H₂ = u₂; ∂θ/∂H₁ = (cosθ·u₁ − u₂)/(r₁ sinθ),
            // and its mirror for H₂; the oxygen takes minus their sum.
            let h1 = d[0] * u1[k] + d[2] * (cosine * u1[k] - u2[k]) / (r1 * sine);
            let h2 = d[1] * u2[k] + d[2] * (cosine * u2[k] - u1[k]) / (r2 * sine);
            gradient[3 + k] = h1;
            gradient[6 + k] = h2;
            gradient[k] = -(h1 + h2);
        }
        gradient
    };
    (cartesian(low_internal), cartesian(high_internal))
}

fn describe(positions: &[[f64; 3]]) -> (Vec<f64>, Vec<f64>) {
    let descriptor =
        invariants::run(&Ctx::new(), &Triatomic::ELEMENTS, positions, &water()).expect("describe");
    (descriptor.features, descriptor.jacobian.expect("jacobian"))
}

/// Thirty-two engine geometries with their gradients, nineteen of them held
/// out (the fewest the default keep probability 0.95 admits), and the rung
/// trained on the other thirteen.
fn trained() -> &'static LearnedRung {
    static RUNG: OnceLock<LearnedRung> = OnceLock::new();
    RUNG.get_or_init(|| {
        let mut rng = SplitMix64(77);
        let records = (0..32)
            .map(|index| {
                let positions = Triatomic::draw(&mut rng);
                let (low, high) = engine(&positions);
                let (features, jacobian) = describe(&positions);
                let (low_gradient, high_gradient) = engine_gradients(&positions);
                Record {
                    id: format!("water-{index}"),
                    features,
                    low,
                    high,
                    gradients: Some(Gradients {
                        low: low_gradient,
                        high: high_gradient,
                        jacobian,
                    }),
                    elements: vec![1, 8],
                    atoms: 3,
                }
            })
            .collect();
        let set = TrainingSet {
            domain: Domain {
                dataset: "water bonds 1.6-2.1 bohr, angle 95-115 degrees (learned_engine)".into(),
                engine: env!("CARGO_PKG_VERSION").into(),
                low_level: "RHF/STO-3G".into(),
                high_level: "MP2/STO-3G".into(),
                system_class: "water near equilibrium".into(),
            },
            descriptor: invariants::contract(&water().composition).expect("contract"),
            records,
        };
        train::run(
            &Ctx::new(),
            &set,
            &train::Settings {
                gp: qemicore_uq::learned::gp::Settings {
                    hyper: Hyper::MaximumLikelihood(Search {
                        grid: (7, 3),
                        rounds: 4,
                        ..Search::default()
                    }),
                    ..qemicore_uq::learned::gp::Settings::default()
                },
                held_out_fraction: 0.6,
                seed: 1,
                ..train::Settings::default()
            },
        )
        .expect("rung")
    })
}

fn query(features: &[f64]) -> Query<'_> {
    Query {
        features,
        elements: Some(&[1, 8]),
        target: None,
    }
}

/// On fresh engine geometries the corrected energy is used and lands within
/// its interval of the engine's MP2 energy at about the nominal rate; the
/// error is small against the spread of the correction itself.
#[test]
fn fresh_engine_geometries_are_corrected_within_their_interval() {
    let rung = trained();
    let summary = &rung.model().training;
    let spread = summary.target.1 - summary.target.0;
    let mut rng = SplitMix64(4242);
    let (mut used, mut covered, mut largest) = (0, 0, 0.0_f64);
    let count = 10;
    for _ in 0..count {
        let positions = Triatomic::draw(&mut rng);
        let (low, high) = engine(&positions);
        let (features, _) = describe(&positions);
        let decision = rung.decide(&query(&features)).expect("decision");
        let report = decision.exchangeability;
        assert!(report.descriptor_p_value.is_some());
        if let Ruling::Use(correction) = decision.ruling() {
            used += 1;
            let error = (correction.correction - (high - low)).abs();
            largest = largest.max(error);
            covered += usize::from(error <= correction.half_width);
        } else {
            println!("not used: {:?}", decision.ruling());
        }
    }
    println!(
        "{used} of {count} used, {covered} covered; largest error {largest:.2e} Ha against a \
         correction spread of {spread:.2e} Ha and a half-width of {:.2e}",
        rung.model().calibration.quantile
    );
    assert!(used >= 8, "{used} of {count} used");
    assert!(covered + 2 >= used, "{covered} of {used} covered");
    assert!(largest < 0.1 * spread, "largest error {largest:e}");
}

/// The rung's force agrees with central differences of the engine's own
/// correction `E_MP2 − E_RHF` along the symmetric stretch, the
/// antisymmetric stretch and the bend, to within a tenth of the size of that
/// gradient; and its calibrated force radius, measured on the held-out
/// records' gradients, contains the full Cartesian error at fresh
/// geometries.
#[test]
fn the_rung_force_matches_the_engines_correction_gradient() {
    let rung = trained();
    let calibration = rung
        .model()
        .forces
        .as_ref()
        .expect("held-out gradients were given");
    for (r1, r2, degrees) in [(1.83, 1.78, 103.0), (1.72, 1.95, 109.0)] {
        let theta = f64::to_radians(degrees);
        let positions = Triatomic::place(r1, r2, theta);
        let (features, jacobian) = describe(&positions);
        let answer = rung.force(&query(&features), &jacobian).expect("force");
        let gradient = answer.gradient.expect("used");
        assert_eq!(answer.interval, Some(calibration.interval()));
        let h = STEP;
        let displaced = |dr1: f64, dr2: f64, dtheta: f64| {
            let (low, high) = engine(&Triatomic::place(r1 + dr1, r2 + dr2, theta + dtheta));
            high - low
        };
        // Hydrogen 1 moves along its bond; hydrogen 2 along its bond for a
        // stretch and by r₂·dθ perpendicular to it for the bend.
        let along1 = [1.0, 0.0, 0.0];
        let along2 = [theta.cos(), theta.sin(), 0.0];
        let across2 = [-r2 * theta.sin(), r2 * theta.cos(), 0.0];
        let project = |a: f64, b: [f64; 3], c: f64| -> f64 {
            (0..3)
                .map(|k| a * gradient[3 + k] * along1[k] + c * gradient[6 + k] * b[k])
                .sum()
        };
        let pairs = [
            (
                "symmetric stretch",
                project(1.0, along2, 1.0),
                (displaced(h, h, 0.0) - displaced(-h, -h, 0.0)) / (2.0 * h),
            ),
            (
                "antisymmetric stretch",
                project(1.0, along2, -1.0),
                (displaced(h, -h, 0.0) - displaced(-h, h, 0.0)) / (2.0 * h),
            ),
            (
                "bend",
                project(0.0, across2, 1.0),
                (displaced(0.0, 0.0, h) - displaced(0.0, 0.0, -h)) / (2.0 * h),
            ),
        ];
        let (mut error, mut size) = (0.0, 0.0);
        for (name, learned, numeric) in pairs {
            println!(
                "({r1}, {r2}, {degrees}°) {name}: learned {learned:.4e}, engine {numeric:.4e}"
            );
            error += (learned - numeric).powi(2);
            size += numeric * numeric;
        }
        assert!(
            error.sqrt() < 0.1 * size.sqrt(),
            "{:e} against {:e}",
            error.sqrt(),
            size.sqrt()
        );
    }

    let mut rng = SplitMix64(31337);
    let mut covered = 0;
    for _ in 0..4 {
        let positions = Triatomic::draw(&mut rng);
        let (features, jacobian) = describe(&positions);
        let answer = rung.force(&query(&features), &jacobian).expect("force");
        let gradient = answer.gradient.expect("used");
        let (low, high) = engine_gradients(&positions);
        let error = gradient
            .iter()
            .zip(low.iter().zip(&high))
            .map(|(g, (l, h))| (g - (h - l)).powi(2))
            .sum::<f64>()
            .sqrt();
        println!(
            "Cartesian force error {error:.2e} Ha/bohr against the calibrated radius {:.2e}",
            calibration.radius
        );
        covered += usize::from(error <= calibration.radius);
    }
    assert!(covered >= 3, "{covered} of 4 inside the force radius");
}

/// A water bent to 150° with a 2.6 Bohr bond is outside the family and is
/// not corrected; no force is offered.
#[test]
fn a_distorted_water_is_dropped() {
    let rung = trained();
    let positions = Triatomic::place(2.6, 1.8, 150.0_f64.to_radians());
    let (features, jacobian) = describe(&positions);
    let answer = rung.force(&query(&features), &jacobian).expect("answer");
    assert!(
        matches!(
            answer.ruling,
            Ruling::Dropped(_) | Ruling::NotExchangeable { .. }
        ),
        "{:?}",
        answer.ruling
    );
    assert!(answer.gradient.is_none());
}

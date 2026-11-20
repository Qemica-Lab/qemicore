//! Forces from a learned rung: the analytic nuclear gradient of the
//! correction against finite differences of the correction itself, its
//! rigid-motion invariances, the committed H2 model, and the force interval
//! measured on held-out gradients against fresh configurations of a model
//! chemistry whose gradient is a closed form.
#![allow(clippy::cast_precision_loss, clippy::float_cmp)] // Exact equalities are the point: bits kept, values copied.

mod learned_support;

use std::sync::OnceLock;

use learned_support::{SplitMix64, Triatomic, apply, rotation};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_uq::learned::calibrate::{self, Domain, Score};
use qemicore_uq::learned::descriptor::{self, Contract};
use qemicore_uq::learned::forces::{self, ForceInterval, HeldGradient};
use qemicore_uq::learned::gp::{self, Hyper, Search};
use qemicore_uq::learned::invariants;
use qemicore_uq::learned::kernel::Kernel;
use qemicore_uq::learned::rung::{Query, Ruling};
use qemicore_uq::learned::train::{self, Gradients, Record, TrainingSet};
use qemicore_uq::learned::{LearnedRung, model_card};

/// Bohr per Ångström, from the CODATA 2018 Bohr radius 0.529177210903 Å.
const BOHR_PER_ANGSTROM: f64 = 1.0 / 0.529_177_210_903;

fn water() -> invariants::Settings {
    invariants::Settings {
        composition: vec![(1, 2), (8, 1)],
        jacobian: true,
    }
}

fn describe(positions: &[[f64; 3]]) -> (Vec<f64>, Vec<f64>) {
    let descriptor =
        invariants::run(&Ctx::new(), &Triatomic::ELEMENTS, positions, &water()).expect("describe");
    (descriptor.features, descriptor.jacobian.expect("jacobian"))
}

fn record(index: usize, positions: &[[f64; 3]; 3]) -> Record {
    let (low, high, low_gradient, high_gradient) = Triatomic::energies(positions);
    let (features, jacobian) = describe(positions);
    Record {
        id: format!("w{index}"),
        features,
        low,
        high,
        gradients: Some(Gradients {
            low: low_gradient.to_vec(),
            high: high_gradient.to_vec(),
            jacobian,
        }),
        elements: vec![1, 8],
        atoms: 3,
    }
}

fn domain() -> Domain {
    Domain {
        dataset: "triatomic-morse-vs-harmonic".into(),
        engine: "test".into(),
        low_level: "harmonic pairs".into(),
        high_level: "Morse pairs with three-body coupling".into(),
        system_class: "A2B, bonds 1.6 to 2.1 bohr, angle 95 to 115 degrees".into(),
    }
}

fn set(seed: u64, count: usize) -> TrainingSet {
    let mut rng = SplitMix64(seed);
    TrainingSet {
        domain: domain(),
        descriptor: invariants::contract(&water().composition).expect("contract"),
        records: (0..count)
            .map(|index| record(index, &Triatomic::draw(&mut rng)))
            .collect(),
    }
}

fn settings(hyper: Hyper, score: Score) -> train::Settings {
    train::Settings {
        gp: gp::Settings {
            kernel: Kernel::Matern52,
            hyper,
        },
        calibrate: calibrate::Settings {
            coverage: 0.90,
            keep: 0.95,
            score,
        },
        held_out_fraction: 0.5,
        seed: 3,
        gradients: true,
        exchange: true,
    }
}

/// One rung with its hyperparameters chosen by likelihood, shared by the
/// tests that only read it.
fn searched() -> &'static LearnedRung {
    static RUNG: OnceLock<LearnedRung> = OnceLock::new();
    RUNG.get_or_init(|| {
        let search = Search {
            grid: (5, 3),
            rounds: 3,
            ..Search::default()
        };
        train::run(
            &Ctx::new(),
            &set(11, 40),
            &settings(Hyper::MaximumLikelihood(search), Score::Absolute),
        )
        .expect("rung")
    })
}

/// The hyperparameters [`searched`] chose, fixed for the replications.
fn fixed() -> Hyper {
    let fit = &searched().model().fit;
    Hyper::Fixed {
        length_scale: fit.length_scale,
        nugget: fit.nugget,
    }
}

/// The correction the rung reports at a descriptor, verdict aside.
fn correction(rung: &LearnedRung, features: &[f64]) -> f64 {
    let model = rung.model();
    let prediction = model.fit.predict(features).expect("predict");
    model
        .calibration
        .centre(prediction.mean, prediction.deviation)
}

/// Central differences of the reported correction, Richardson-extrapolated:
/// `(4·D(h/2) − D(h))/3`, error of order `h⁴`.
fn finite_difference(
    rung: &LearnedRung,
    positions: &[[f64; 3]],
    features: impl Fn(&[[f64; 3]]) -> Vec<f64>,
) -> Vec<f64> {
    let central = |coordinate: usize, h: f64| {
        let shifted = |sign: f64| {
            let mut moved = positions.to_vec();
            moved[coordinate / 3][coordinate % 3] += sign * h;
            correction(rung, &features(&moved))
        };
        (shifted(1.0) - shifted(-1.0)) / (2.0 * h)
    };
    let h = 2e-4;
    (0..3 * positions.len())
        .map(|c| (4.0 * central(c, 0.5 * h) - central(c, h)) / 3.0)
        .collect()
}

fn query(features: &[f64]) -> Query<'_> {
    Query {
        features,
        elements: Some(&[1, 8]),
        target: None,
    }
}

/// The analytic gradient of the correction equals finite differences of the
/// correction to 1e-8 Hartree per Bohr, for both conformity scores (the
/// normalised one adds the bias times the gradient of the deviation).
#[test]
fn the_gradient_is_the_derivative_of_the_reported_correction() {
    let normalised = train::run(
        &Ctx::new(),
        &set(11, 40),
        &settings(fixed(), Score::Normalised),
    )
    .expect("rung");
    let mut rng = SplitMix64(5);
    for rung in [searched(), &normalised] {
        for _ in 0..4 {
            let positions = Triatomic::draw(&mut rng);
            let (features, jacobian) = describe(&positions);
            let answer = rung.force(&query(&features), &jacobian).expect("force");
            let gradient = forces::gradient(
                &rung.model().fit,
                &rung.model().calibration,
                &features,
                &jacobian,
            )
            .expect("gradient");
            let numeric = finite_difference(rung, &positions, |p| describe(p).0);
            for (analytic, numeric) in gradient.iter().zip(&numeric) {
                assert!(
                    (analytic - numeric).abs() < 1e-8,
                    "{:?}: analytic {analytic:e}, finite difference {numeric:e}",
                    rung.model().calibration.score
                );
            }
            if let Some(used) = &answer.gradient {
                assert_eq!(used, &gradient);
            }
        }
    }
}

/// The descriptor is invariant under rigid motion, so the gradient carries
/// no net force and no net torque; it rotates with the molecule, and
/// exchanging the two like atoms exchanges their rows.
#[test]
fn the_gradient_is_invariant_under_rigid_motion_and_relabelling() {
    let rung = searched();
    let mut rng = SplitMix64(8);
    for _ in 0..5 {
        let positions = Triatomic::draw(&mut rng);
        let (features, jacobian) = describe(&positions);
        let g = forces::gradient(
            &rung.model().fit,
            &rung.model().calibration,
            &features,
            &jacobian,
        )
        .expect("gradient");
        let scale = g.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let mut net = [0.0; 3];
        let mut torque = [0.0; 3];
        for (atom, position) in positions.iter().enumerate() {
            let f = [g[3 * atom], g[3 * atom + 1], g[3 * atom + 2]];
            for axis in 0..3 {
                net[axis] += f[axis];
            }
            torque[0] += position[1] * f[2] - position[2] * f[1];
            torque[1] += position[2] * f[0] - position[0] * f[2];
            torque[2] += position[0] * f[1] - position[1] * f[0];
        }
        for value in net.iter().chain(&torque) {
            assert!(
                value.abs() < 1e-12 * scale.max(1e-3),
                "net {net:?} torque {torque:?}"
            );
        }

        let turn = rotation(&mut rng);
        let turned: Vec<[f64; 3]> = positions.iter().map(|p| apply(&turn, p)).collect();
        let (turned_features, turned_jacobian) = describe(&turned);
        let turned_g = forces::gradient(
            &rung.model().fit,
            &rung.model().calibration,
            &turned_features,
            &turned_jacobian,
        )
        .expect("gradient");
        for atom in 0..3 {
            let expected = apply(&turn, &[g[3 * atom], g[3 * atom + 1], g[3 * atom + 2]]);
            for axis in 0..3 {
                assert!(
                    (turned_g[3 * atom + axis] - expected[axis]).abs() < 1e-11 * scale.max(1e-3)
                );
            }
        }

        let swapped = [positions[0], positions[2], positions[1]];
        let (swapped_features, swapped_jacobian) = describe(&swapped);
        let swapped_g = forces::gradient(
            &rung.model().fit,
            &rung.model().calibration,
            &swapped_features,
            &swapped_jacobian,
        )
        .expect("gradient");
        for (to, from) in [(0, 0), (1, 2), (2, 1)] {
            for axis in 0..3 {
                assert!(
                    (swapped_g[3 * to + axis] - g[3 * from + axis]).abs() < 1e-11 * scale.max(1e-3)
                );
            }
        }
    }
}

/// The committed H2 model (RHF/cc-pVDZ to MP2/cc-pVDZ, engine energies, no
/// gradients) yields forces: the analytic gradient equals finite
/// differences of its correction to 1e-8, equals the closed-form chain rule
/// through the 2×2 Coulomb spectrum `0.5 ± 1/r`, and has no net force. It
/// carries no interval, and says why: its held-out records had no gradients.
/// It does store the exchangeability reference (the fixture was regenerated
/// for that when the descriptor-space test landed), so every bond length here
/// passes both exchangeability tests rather than the envelope alone.
#[test]
fn the_committed_h2_model_gives_forces() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/learned-rung-h2-rhf-mp2-ccpvdz.json"
    );
    let text = std::fs::read_to_string(path).expect("the committed fixture");
    let contract = Contract {
        name: descriptor::NAME.into(),
        version: descriptor::VERSION,
        length: 2,
    };
    let rung = LearnedRung::from_json(&Ctx::new(), &text, &contract).expect("the fixture loads");
    assert!(rung.model().forces.is_none());
    assert!(rung.model().exchange.is_some());
    let coulomb = |positions: &[[f64; 3]]| {
        descriptor::run(
            &Ctx::new(),
            &[1.0, 1.0],
            positions,
            &descriptor::Settings {
                max_atoms: 2,
                jacobian: true,
            },
        )
        .expect("descriptor")
    };
    let axis = [0.48, -0.36, 0.8];
    for angstrom in [0.65, 0.72, 0.80, 0.90] {
        let r = angstrom * BOHR_PER_ANGSTROM;
        let positions = [
            [0.1, 0.2, -0.3],
            [0.1 + r * axis[0], 0.2 + r * axis[1], -0.3 + r * axis[2]],
        ];
        let described = coulomb(&positions);
        let jacobian = described.jacobian.expect("jacobian");
        let answer = rung
            .force(
                &Query {
                    features: &described.features,
                    elements: Some(&[1]),
                    target: None,
                },
                &jacobian,
            )
            .expect("force");
        let Ruling::Use(used) = answer.ruling else {
            panic!("{angstrom} Å was not used: {:?}", answer.ruling);
        };
        assert!(used.exchangeability.descriptor_p_value.is_some());
        assert!(used.exchangeability.envelope_passes());
        assert!(used.exchangeability.descriptor_passes());
        assert!(used.exchangeability.exchangeable);
        let gradient = answer.gradient.expect("a gradient");
        let Some(ForceInterval::Uncalibrated { reason }) = answer.interval else {
            panic!("the fixture has no held-out gradients");
        };
        assert!(reason.contains("not transferred"), "{reason}");

        let numeric = finite_difference(&rung, &positions, |p| coulomb(p).features);
        for (a, n) in gradient.iter().zip(&numeric) {
            assert!((a - n).abs() < 1e-8, "{angstrom} Å: {a:e} against {n:e}");
        }
        for k in 0..3 {
            assert!((gradient[k] + gradient[3 + k]).abs() < 1e-15);
        }
        // d Δ / d r through x = (0.5 + 1/r, 0.5 − 1/r): the force on the
        // second atom along the bond.
        let slope = rung
            .model()
            .fit
            .gradient(&described.features)
            .expect("slope");
        let along = (slope.mean[1] - slope.mean[0]) / (r * r);
        let projected: f64 = (0..3).map(|k| gradient[3 + k] * axis[k]).sum();
        assert!(
            (projected - along).abs() < 1e-12,
            "{projected:e} against {along:e}"
        );
        println!(
            "H2 at {angstrom} Å: correction {:.6e} Ha, dΔ/dr {along:.4e} Ha/bohr",
            used.correction
        );
    }
}

/// The force interval, measured on held-out gradients, covers the gradient
/// error of fresh configurations at its nominal level: a ball of radius `q`
/// about the predicted gradient of the correction contains the exact one
/// with probability at least 0.90, and at most `0.90 + 1/(n + 1)` for
/// continuous scores, over the draw of the held-out set and the new point.
/// Measured over 60 independent rungs, five fresh configurations each.
#[test]
fn the_force_interval_covers_at_its_nominal_level() {
    let hyper = fixed();
    let (mut covered, mut total, mut kept) = (0_usize, 0_usize, 0_usize);
    let mut radii = Vec::new();
    for replication in 0..60 {
        let rung = train::run(
            &Ctx::new(),
            &set(1000 + replication, 40),
            &settings(hyper, Score::Absolute),
        )
        .expect("rung");
        let calibration = rung
            .model()
            .forces
            .as_ref()
            .expect("held-out gradients were given");
        assert_eq!(calibration.samples.len(), 20);
        radii.push(calibration.radius);
        let mut rng = SplitMix64(5000 + replication);
        for _ in 0..5 {
            let positions = Triatomic::draw(&mut rng);
            let (features, jacobian) = describe(&positions);
            let (_, _, low, high) = Triatomic::energies(&positions);
            let predicted = forces::gradient(
                &rung.model().fit,
                &rung.model().calibration,
                &features,
                &jacobian,
            )
            .expect("gradient");
            let error: f64 = predicted
                .iter()
                .zip(low.iter().zip(&high))
                .map(|(p, (l, h))| (p - (h - l)).powi(2))
                .sum::<f64>()
                .sqrt();
            covered += usize::from(error <= calibration.radius);
            total += 1;
            let answer = rung.force(&query(&features), &jacobian).expect("force");
            if let Some(ForceInterval::Calibrated { radius, .. }) = answer.interval {
                assert_eq!(radius, calibration.radius);
                kept += 1;
            }
        }
    }
    let coverage = covered as f64 / total as f64;
    radii.sort_by(f64::total_cmp);
    println!(
        "force-ball coverage {coverage:.3} over {total} fresh configurations (nominal 0.90, at most \
         {:.3}); {kept} used by the rung; median radius {:.2e} Ha/bohr",
        0.90 + 1.0 / 21.0,
        radii[radii.len() / 2]
    );
    // One rung's radius is shared by its five points, so the spread is that
    // of 60 replications: three standard errors of 0.3/√60.
    assert!(coverage >= 0.90 - 0.12, "coverage {coverage}");
    assert!(coverage <= 0.95 + 0.12, "coverage {coverage}");
    assert!(kept as f64 >= 0.8 * total as f64, "{kept} of {total} used");
}

/// The model card reports the force interval it was given, the
/// exchangeability tests, and forces among the things in scope.
#[test]
fn the_card_reports_the_force_interval() {
    let rung = searched();
    let card = model_card::build(&Ctx::new(), rung, None, None).expect("card");
    let forces = card.forces.expect("a force card");
    println!(
        "length scale {:.3e}, nugget {:.1e}; energy half-width {:.2e} Ha; force radius {:.2e} \
         Ha/bohr, mean held-out force error {:.2e}",
        card.kernel.length_scale,
        card.kernel.nugget,
        card.calibration.quantile,
        forces.radius,
        forces.mean_error
    );
    let stored = rung.model().forces.as_ref().expect("forces");
    assert_eq!(forces.radius, stored.radius);
    assert_eq!(forces.count, stored.samples.len());
    let largest = stored.samples.iter().fold(0.0_f64, |m, s| m.max(s.error));
    assert_eq!(forces.max_error, largest);
    assert_eq!(card.exchangeability.descriptor_level, Some(1.0 - 0.95));
    assert!((card.exchangeability.joint_level - (0.90 - 2.0 * 0.05)).abs() < 1e-15);
    assert!(
        card.fallback
            .conditions
            .iter()
            .any(|c| c.starts_with("not_exchangeable"))
    );
}

/// A force calibration that does not match the held-out records, a Jacobian
/// of the wrong shape, a non-finite entry, a held-out set too small for the
/// coverage, and an altered force radius in a file are each refused; a
/// dropped query gets no gradient.
#[test]
fn malformed_force_queries_and_files_are_refused() {
    let ctx = Ctx::new();
    let rung = searched();
    let model = rung.model();
    let positions = Triatomic::draw(&mut SplitMix64(1));
    let (features, jacobian) = describe(&positions);

    let field = |error: QError| match error {
        QError::InvalidInput { field, .. } => field,
        other => format!("{other:?}"),
    };
    let short = rung
        .force(&query(&features), &jacobian[..8])
        .expect_err("ragged");
    assert_eq!(field(short), "learned.jacobian");
    let mut bad = jacobian.clone();
    bad[4] = f64::NAN;
    assert_eq!(
        field(rung.force(&query(&features), &bad).expect_err("nan")),
        "learned.jacobian"
    );
    let ceiling = vec![0.0; 3 * (forces::MAX_COORDINATES + 3)];
    assert!(matches!(
        rung.force(&query(&features), &ceiling)
            .expect_err("ceiling"),
        QError::Unsupported { .. }
    ));

    // Far outside the training population: no gradient, no interval.
    let far = Triatomic::place(3.5, 1.7, 2.6);
    let (far_features, far_jacobian) = describe(&far);
    let answer = rung
        .force(&query(&far_features), &far_jacobian)
        .expect("answer");
    assert!(answer.ruling.correction().is_none(), "{:?}", answer.ruling);
    assert!(answer.gradient.is_none() && answer.interval.is_none());
    assert_eq!(
        field(
            rung.force(&query(&far_features), &far_jacobian[..5])
                .expect_err("a malformed Jacobian is an error even when dropped")
        ),
        "learned.jacobian"
    );

    // Held-out gradients that are not the calibration's records.
    let reference = vec![0.0; 9];
    let held: Vec<HeldGradient<'_>> = model
        .calibration
        .held_out
        .iter()
        .map(|sample| HeldGradient {
            id: &sample.id,
            features: &features,
            jacobian: &jacobian,
            reference: &reference,
        })
        .collect();
    let error = forces::run(
        &ctx,
        &model.fit,
        &model.calibration,
        &model.domain,
        &held[1..],
        0.9,
    )
    .expect_err("one short");
    assert_eq!(field(error), "learned.forces");
    let error = forces::run(
        &ctx,
        &model.fit,
        &model.calibration,
        &model.domain,
        &held,
        0.99,
    )
    .expect_err("too few for 0.99");
    assert_eq!(field(error), "learned.forces");
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        forces::run(
            &cancelled,
            &model.fit,
            &model.calibration,
            &model.domain,
            &held,
            0.9
        ),
        Err(QError::Cancelled { .. })
    ));

    // An altered radius does not replay.
    let mut altered = model.clone();
    altered.forces.as_mut().expect("forces").radius *= 0.5;
    assert_eq!(
        field(LearnedRung::new(&ctx, altered).expect_err("altered")),
        "learned.forces"
    );
    let mut renamed = model.clone();
    renamed.forces.as_mut().expect("forces").samples[0].id = "elsewhere".into();
    assert_eq!(
        field(LearnedRung::new(&ctx, renamed).expect_err("renamed")),
        "learned.rung.forces"
    );
    // A file round-trips with its force interval.
    let json = rung.to_json().expect("json");
    let reloaded = LearnedRung::from_json(&ctx, &json, &model.descriptor).expect("reload");
    assert_eq!(&reloaded, rung);
}

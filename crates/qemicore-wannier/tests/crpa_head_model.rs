//! The limit `q → 0` on model states: a two-plane-wave model whose velocity,
//! head and wings are written in closed form, thread-count independence,
//! and the refusals of the velocity, the limit and the screening with it.
#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values and index small fixed tables"
)]

mod common;

use qemicore_common::{QError, ctx::Ctx};
use qemicore_tensor::complex::Complex;
use qemicore_wannier::{
    bloch::Bloch,
    crpa, head,
    head::Velocities,
    interactions,
    mlwf::{self, Wannier},
    overlaps::{self, Trial},
    polarisation::{self, Elements},
    velocity,
};

const SIDE: f64 = 6.0;
const COUPLING: f64 = 0.15;
const POINTS: usize = 6;

/// Per mesh point `k = (i/6, 0, 0)` of a cubic cell, the plane waves `k` and
/// `k − b₁` coupled by `V`: `H = [[|k|²/2, V], [V, |k − b₁|²/2]]`, the lower
/// state full and the upper empty. The states are its eigenvectors, the
/// lower `(α, β)` and the upper `(−β, α)`; returned with `(α, β, Δ)` per point.
fn two_waves(ctx: &Ctx) -> (Bloch, Vec<(f64, f64, f64)>) {
    let b = std::f64::consts::TAU / SIDE;
    let mut eigenvalues = Vec::new();
    let mut coefficients = Vec::new();
    let mut parameters = Vec::new();
    for i in 0..POINTS {
        let k = b * i as f64 / POINTS as f64;
        let (e1, e2) = (0.5 * k * k, 0.5 * (k - b) * (k - b));
        let gap = ((e1 - e2) * (e1 - e2) + 4.0 * COUPLING * COUPLING).sqrt();
        let lower = 0.5 * (e1 + e2) - 0.5 * gap;
        let norm = (COUPLING * COUPLING + (lower - e1) * (lower - e1)).sqrt();
        let (alpha, beta) = (COUPLING / norm, (lower - e1) / norm);
        eigenvalues.push(vec![lower, lower + gap]);
        coefficients.push(vec![
            vec![Complex::real(alpha), Complex::real(beta)],
            vec![Complex::real(-beta), Complex::real(alpha)],
        ]);
        parameters.push((alpha, beta, gap));
    }
    let bloch = Bloch::new(
        ctx,
        common::cubic(SIDE),
        [POINTS, 1, 1],
        [8, 8, 8],
        eigenvalues,
        vec![vec![1.0, 0.0]; POINTS],
        vec![vec![[0, 0, 0], [-1, 0, 0]]; POINTS],
        coefficients,
    )
    .unwrap();
    (bloch, parameters)
}

fn controls(bands: usize, cutoff: f64, target: &[usize]) -> polarisation::Controls {
    polarisation::Controls {
        bands,
        cutoff,
        target: target.to_vec(),
        elements: Elements::Automatic,
    }
}

#[test]
fn a_two_wave_model_has_the_closed_form_velocity_head_and_wings() {
    let ctx = Ctx::new();
    let (bloch, parameters) = two_waves(&ctx);
    let b = std::f64::consts::TAU / SIDE;
    let volume = SIDE * SIDE * SIDE;
    let prefactor = 2.0 / (POINTS as f64 * volume);
    // v_vc = ⟨u_v|(k+G)|u_c⟩ = −αβ b x̂; the model carries no atoms.
    for (k, &(alpha, beta, _)) in parameters.iter().enumerate() {
        let speeds = velocity::run(&ctx, &bloch, k, 2).unwrap();
        assert!(speeds.nonlocal.is_none());
        let v = speeds.element(0, 1);
        assert!((v[0].re + alpha * beta * b).abs() < 1e-14 && v[0].im.abs() < 1e-14);
        assert!(v[1].abs() < 1e-15 && v[2].abs() < 1e-15);
    }
    // Π_xx = 2p Σ_k (−1/Δ³) α²β² b², and b_{∓b₁} = ±p Σ_k αβ b/Δ² along x.
    let mut head_xx = 0.0;
    let mut wing = 0.0;
    for &(alpha, beta, gap) in &parameters {
        head_xx += -2.0 * prefactor * alpha * alpha * beta * beta * b * b / (gap * gap * gap);
        wing += prefactor * alpha * beta * b / (gap * gap);
    }
    let limit = head::run(&ctx, &bloch, &controls(2, 1.0, &[]), Velocities::Local).unwrap();
    assert_eq!((limit.kept, limit.removed), (POINTS, 0));
    for a in 0..3 {
        for c in 0..3 {
            let expected = if a == 0 && c == 0 { head_xx } else { 0.0 };
            assert!((limit.head[a][c] - expected).abs() < 1e-14 * head_xx.abs());
        }
    }
    for (g, value) in limit.vectors.iter().zip(&limit.wings) {
        let expected = match g {
            [-1, 0, 0] => wing,
            [1, 0, 0] => -wing,
            _ => 0.0,
        };
        assert!((value[0].re - expected).abs() < 1e-14 * wing.abs(), "{g:?}");
        assert!(value[0].im.abs() < 1e-15 && value[1].abs() < 1e-15 && value[2].abs() < 1e-15);
    }
    // Without local fields 1 − 4πΠ; with them lower along x, and exactly one
    // across, where nothing responds.
    let without = limit.without_local_fields();
    assert!((without[0][0] - (1.0 - 4.0 * std::f64::consts::PI * head_xx)).abs() < 1e-14);
    let p = polarisation::run(&ctx, &bloch, &controls(2, 1.0, &[])).unwrap();
    let tensor = crpa::macroscopic_dielectric(&ctx, &p.points[0], &limit).unwrap();
    assert!(tensor.tensor[0][0] > 1.0 && tensor.tensor[0][0] < without[0][0]);
    assert!((tensor.tensor[1][1] - 1.0).abs() < 1e-14 && (tensor.tensor[2][2] - 1.0).abs() < 1e-14);
    assert!((tensor.principal[2] - tensor.tensor[0][0]).abs() < 1e-12);
    // ⟨1/(q̂·ε·q̂)⟩ for diag(e, 1, 1) is ∫₀¹ dx/(1 + (e − 1)x²)
    // = arctan(√(e − 1))/√(e − 1).
    let e = tensor.tensor[0][0];
    let exact = (e - 1.0).sqrt().atan() / (e - 1.0).sqrt();
    assert!(
        (tensor.average_inverse - exact).abs() < 1e-12,
        "{} {exact}",
        tensor.average_inverse
    );
    println!(
        "two-wave model: Π_xx {head_xx:.6e}, ε_xx {:.6} without and {e:.6} with local fields; direction average of the inverse {:.8} (closed form {exact:.8})",
        without[0][0], tensor.average_inverse
    );

    // The target of both bands removes the only transition: the limit is zero.
    let constrained =
        head::run(&ctx, &bloch, &controls(2, 1.0, &[0, 1]), Velocities::Local).unwrap();
    assert_eq!((constrained.kept, constrained.removed), (0, POINTS));
    assert_eq!(constrained.head, [[0.0; 3]; 3]);
    // A lower cutoff is the leading block.
    let truncated = limit.truncated(0.5).unwrap();
    assert_eq!(
        truncated,
        head::run(&ctx, &bloch, &controls(2, 0.5, &[]), Velocities::Local).unwrap()
    );
}

fn five(ctx: &Ctx) -> Bloch {
    let built = common::five([2, 2, 2], 1).build(ctx);
    common::occupied(ctx, &built.bloch, |_, band| f64::from(u8::from(band < 2)))
}

fn localised(ctx: &Ctx, bloch: &Bloch) -> Wannier {
    let trials = [
        Trial::gaussian([0.5, 0.0, 0.0], 0, 0, 0.7),
        Trial::gaussian([0.0, 0.5, 0.0], 0, 0, 0.9),
    ];
    let overlaps = overlaps::run(ctx, bloch, 1..3, &trials).unwrap();
    let controls = mlwf::Controls {
        reality_check: false,
        ..mlwf::Controls::default()
    };
    mlwf::run(ctx, bloch, &overlaps, &controls).unwrap()
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
}

#[test]
fn the_limit_is_bitwise_independent_of_the_thread_count_and_screens_with_its_record() {
    let ctx = Ctx::new();
    let bloch = five(&ctx);
    let sum = controls(5, 1.5, &[]);
    let one = pool(1).install(|| head::run(&ctx, &bloch, &sum, Velocities::Local).unwrap());
    for threads in [2, 8] {
        let many =
            pool(threads).install(|| head::run(&ctx, &bloch, &sum, Velocities::Local).unwrap());
        assert_eq!(one, many);
    }
    // The limit of the full sum is the last of a ladder, to rounding (the
    // ladder sums by stage), and the first is that of three bands.
    let ladder = head::ladder(&ctx, &bloch, &sum, &[3, 5], Velocities::Local).unwrap();
    let three = head::run(&ctx, &bloch, &controls(3, 1.5, &[]), Velocities::Local).unwrap();
    for (staged, alone) in [(&ladder[1], &one), (&ladder[0], &three)] {
        assert_eq!((staged.kept, staged.bands), (alone.kept, alone.bands));
        for a in 0..3 {
            for b in 0..3 {
                assert!((staged.head[a][b] - alone.head[a][b]).abs() < 1e-15);
            }
        }
        for (x, y) in staged.wings.iter().zip(&alone.wings) {
            for a in 0..3 {
                assert!((x[a] - y[a]).abs() < 1e-15);
            }
        }
    }
    assert!(ladder[0].kept < ladder[1].kept);

    // Screening with the limit: the record says so, the excess estimate is
    // zero, and the shift is ξ_ε − ξ.
    let wannier = localised(&ctx, &bloch);
    let p = polarisation::run(&ctx, &bloch, &sum).unwrap();
    let settings = interactions::Controls {
        shells: 0,
        exchange: true,
    };
    let bare_q0 = crpa::screen(&ctx, &bloch, &wannier, &p, &settings).unwrap();
    let screened = crpa::screen_with_limit(&ctx, &bloch, &wannier, &p, &one, &settings).unwrap();
    assert_eq!(screened.bare, bare_q0.bare);
    let record = screened.interactions.screening.as_ref().unwrap();
    let limit = record.long_wavelength.unwrap();
    assert_eq!(limit.velocities, Velocities::Local);
    assert!(
        bare_q0
            .interactions
            .screening
            .as_ref()
            .unwrap()
            .long_wavelength
            .is_none()
    );
    assert_eq!(record.head.unwrap().excess, 0.0);
    assert!((limit.madelung - limit.shift - screened.bare.madelung).abs() < 1e-15);
    assert!(limit.macroscopic.principal.iter().all(|&e| e >= 1.0));
    let tensor = crpa::macroscopic_dielectric(&ctx, &p.points[0], &one).unwrap();
    assert_eq!(tensor, limit.macroscopic);
    // Exchange elements carry no charge and only feel the body correction;
    // every element stays a quadratic form below the bare one on site.
    for i in 0..2 {
        let u = screened.interactions.density[3 * i];
        assert!(u < screened.bare.density[3 * i]);
    }
    assert!(screened.interactions.exchange[1] <= screened.bare.exchange[1]);
    let pooled = pool(8)
        .install(|| crpa::screen_with_limit(&ctx, &bloch, &wannier, &p, &one, &settings).unwrap());
    assert_eq!(pooled, screened);
}

#[test]
fn the_velocity_the_limit_and_its_use_refuse_what_they_cannot_do() {
    let ctx = Ctx::new();
    let bloch = five(&ctx);
    let sum = controls(5, 1.5, &[]);
    let invalid = |error: &QError| matches!(error, QError::InvalidInput { .. });
    let unsupported = |error: &QError, name: &str| matches!(error, QError::Unsupported { what, .. } if what.contains(name));
    assert!(invalid(&velocity::run(&ctx, &bloch, 8, 5).unwrap_err()));
    assert!(invalid(&velocity::run(&ctx, &bloch, 0, 6).unwrap_err()));
    assert!(invalid(&velocity::run(&ctx, &bloch, 0, 0).unwrap_err()));
    // States without atoms carry no pseudopotential to differentiate.
    let refused = head::run(&ctx, &bloch, &sum, Velocities::Pseudopotential).unwrap_err();
    assert!(unsupported(&refused, "carry no atoms"), "{refused:?}");
    // The refusals of the polarisation hold here too: band counts, target,
    // a metal outside the target.
    assert!(invalid(
        &head::ladder(&ctx, &bloch, &sum, &[5, 3], Velocities::Local).unwrap_err()
    ));
    assert!(invalid(
        &head::run(&ctx, &bloch, &controls(5, 1.5, &[2, 1]), Velocities::Local).unwrap_err()
    ));
    let metal = common::occupied(&ctx, &bloch, |_, band| {
        if band == 1 {
            0.5
        } else {
            f64::from(u8::from(band < 1))
        }
    });
    let refused = head::run(&ctx, &metal, &sum, Velocities::Local).unwrap_err();
    assert!(
        unsupported(&refused, "the polarisation of a metal"),
        "{refused:?}"
    );
    assert!(invalid(
        &head::run(&ctx, &bloch, &sum, Velocities::Local)
            .unwrap()
            .truncated(2.0)
            .unwrap_err()
    ));

    // A limit of another cutoff, or a point that is not q = 0.
    let wannier = localised(&ctx, &bloch);
    let p = polarisation::run(&ctx, &bloch, &sum).unwrap();
    let other = head::run(&ctx, &bloch, &controls(5, 1.0, &[]), Velocities::Local).unwrap();
    let settings = interactions::Controls::default();
    assert!(invalid(
        &crpa::screen_with_limit(&ctx, &bloch, &wannier, &p, &other, &settings).unwrap_err()
    ));
    let limit = head::run(&ctx, &bloch, &sum, Velocities::Local).unwrap();
    assert!(invalid(
        &crpa::macroscopic_dielectric(&ctx, &p.points[1], &limit).unwrap_err()
    ));

    // Memory and cancellation.
    let starved = Ctx::new().with_memory_limit(512);
    let exceeded = |error: QError| matches!(error, QError::MemoryExceeded { .. });
    assert!(exceeded(
        head::run(&starved, &bloch, &sum, Velocities::Local).unwrap_err()
    ));
    assert!(exceeded(velocity::run(&starved, &bloch, 0, 5).unwrap_err()));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let stopped = |error: QError| matches!(error, QError::Cancelled { .. });
    assert!(stopped(
        head::run(&cancelled, &bloch, &sum, Velocities::Local).unwrap_err()
    ));
    assert!(stopped(
        velocity::run(&cancelled, &bloch, 0, 5).unwrap_err()
    ));
    assert!(stopped(
        crpa::screen_with_limit(&cancelled, &bloch, &wannier, &p, &limit, &settings).unwrap_err()
    ));
}

#[test]
fn a_projected_limit_weights_every_transition_by_its_share_outside_the_subspace() {
    let ctx = Ctx::new();
    let (bloch, parameters) = two_waves(&ctx);
    let b = std::f64::consts::TAU / SIDE;
    let prefactor = 2.0 / (POINTS as f64 * SIDE * SIDE * SIDE);
    // Arbitrary weights in the subspace, varying with k.
    let weights: Vec<Vec<f64>> = (0..POINTS)
        .map(|k| vec![0.3 + 0.1 * k as f64, 0.9 - 0.1 * k as f64])
        .collect();
    let mut head_xx = 0.0;
    for (k, &(alpha, beta, gap)) in parameters.iter().enumerate() {
        let share = 1.0 - weights[k][0] * weights[k][1];
        head_xx += -2.0 * prefactor * share * alpha * alpha * beta * beta * b * b / gap.powi(3);
    }
    let limit = head::ladder_projected(
        &ctx,
        &bloch,
        &controls(2, 1.0, &[]),
        &[2],
        Velocities::Local,
        &weights,
    )
    .unwrap();
    assert!((limit[0].head[0][0] - head_xx).abs() < 1e-14 * head_xx.abs());
    assert_eq!(limit[0].target, vec![0, 1]);
    // The polarisation at q = 0 carries the same weights: its body is the
    // unweighted one scaled pair by pair, which the two-wave model makes a
    // single pair per k.
    let (projected, reduced) =
        polarisation::ladder_projected(&ctx, &bloch, &controls(2, 1.0, &[]), &[2], &weights)
            .unwrap();
    assert_eq!(reduced, vec![POINTS * POINTS]);
    assert!(crpa::macroscopic_dielectric(&ctx, &projected[0].points[0], &limit[0]).is_ok());

    // Refusals: a target beside weights, weights of the wrong shape or
    // outside [0, 1], and a partially filled state outside the subspace.
    let invalid = |error: &QError| matches!(error, QError::InvalidInput { .. });
    let sum = controls(2, 1.0, &[]);
    assert!(invalid(
        &polarisation::ladder_projected(&ctx, &bloch, &controls(2, 1.0, &[0]), &[2], &weights)
            .unwrap_err()
    ));
    assert!(invalid(
        &polarisation::ladder_projected(&ctx, &bloch, &sum, &[2], &weights[..3]).unwrap_err()
    ));
    let mut over = weights.clone();
    over[2][1] = 1.2;
    assert!(invalid(
        &head::ladder_projected(&ctx, &bloch, &sum, &[2], Velocities::Local, &over).unwrap_err()
    ));
    let half = qemicore_wannier::bloch::Bloch::new(
        &ctx,
        *bloch.lattice(),
        bloch.mesh(),
        bloch.grid(),
        (0..POINTS).map(|k| bloch.eigenvalues(k).to_vec()).collect(),
        vec![vec![0.5, 0.0]; POINTS],
        (0..POINTS).map(|k| bloch.modes(k).to_vec()).collect(),
        (0..POINTS)
            .map(|k| (0..2).map(|n| bloch.coefficients(k, n).to_vec()).collect())
            .collect(),
    )
    .unwrap();
    let refused = polarisation::ladder_projected(&ctx, &half, &sum, &[2], &weights).unwrap_err();
    assert!(
        matches!(&refused, QError::Unsupported { what, .. } if what.contains("lies only")),
        "{refused:?}"
    );
    let whole = vec![vec![1.0, 0.0]; POINTS];
    assert!(polarisation::ladder_projected(&ctx, &half, &sum, &[2], &whole).is_ok());
}

#[test]
fn the_limit_at_imaginary_frequencies_has_the_closed_form_of_each_transition() {
    let ctx = Ctx::new();
    let (bloch, parameters) = two_waves(&ctx);
    let b = std::f64::consts::TAU / SIDE;
    let prefactor = 2.0 / (POINTS as f64 * SIDE * SIDE * SIDE);
    let sum = controls(2, 1.0, &[]);
    let frequencies = [0.0, 0.3, 2.0];
    let entries =
        head::imaginary(&ctx, &bloch, &sum, Velocities::Local, &frequencies, None).unwrap();
    // The static entry is the static limit, bit for bit.
    let still = head::run(&ctx, &bloch, &sum, Velocities::Local).unwrap();
    assert_eq!(entries[0].limit, still);
    assert_eq!(entries[0].odd, 0.0);
    // Each transition carries Δ²/(Δ² + ω²): Π_xx and b_{∓b₁} with it.
    for entry in &entries {
        let omega = entry.frequency;
        let (mut head_xx, mut wing) = (0.0, 0.0);
        for &(alpha, beta, gap) in &parameters {
            let lorentzian = gap * gap / (gap * gap + omega * omega);
            head_xx += -2.0 * prefactor * alpha * alpha * beta * beta * b * b / (gap * gap * gap)
                * lorentzian;
            wing += prefactor * alpha * beta * b / (gap * gap) * lorentzian;
        }
        let limit = &entry.limit;
        assert!(
            (limit.head[0][0] - head_xx).abs() < 1e-14 * head_xx.abs(),
            "{omega}"
        );
        for (g, value) in limit.vectors.iter().zip(&limit.wings) {
            let expected = match g {
                [-1, 0, 0] => wing,
                [1, 0, 0] => -wing,
                _ => 0.0,
            };
            assert!(
                (value[0].re - expected).abs() < 1e-14 * wing.abs(),
                "{omega} {g:?}"
            );
        }
        // At Γ the two plane waves 0 and −b₁ are not the negatives of each
        // other: the set lacks time-reversal symmetry there, and the odd part
        // of the wings, which the even part above does not contain, says so.
        assert_eq!(entry.odd > 1e-3, omega > 0.0, "{}", entry.odd);
    }
    // The tensor without local fields falls toward one.
    let without: Vec<f64> = entries
        .iter()
        .map(|entry| entry.limit.without_local_fields()[0][0])
        .collect();
    assert!(without[0] > without[1] && without[1] > without[2] && without[2] > 1.0);
    // Malformed frequencies are refused.
    assert!(matches!(
        head::imaginary(&ctx, &bloch, &sum, Velocities::Local, &[0.5, 0.1], None).unwrap_err(),
        QError::InvalidInput { .. }
    ));
}

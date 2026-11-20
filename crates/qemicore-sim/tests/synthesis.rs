//! Clifford+T synthesis of z rotations: the returned word multiplied out by
//! the statevector backend, its error against a direct operator-norm
//! computation, and the minimality of its T count against a brute-force
//! search over every word on `H, S, T` up to length ten.

use std::f64::consts::{FRAC_PI_4, PI};

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_ops::Complex;
use qemicore_qir::circuit::{Circuit, Gate};
use qemicore_sim::statevector::{self, Statevector};
use qemicore_sim::synthesis::{self, MAX_T_COUNT, MIN_EPSILON, Options};

type Mat = [Complex; 4];

/// The 2×2 matrix of a gate list, column by column from the statevector
/// backend acting on `|0⟩` and `|1⟩` — a multiplication path that shares no
/// code with the search.
fn simulated(gates: &[Gate]) -> Mat {
    let ctx = Ctx::new();
    let mut c = Circuit::new(1, 0).unwrap();
    for &g in gates {
        c.gate(g, &[0]).unwrap();
    }
    let column = |basis: usize| {
        let state = Statevector::basis(&ctx, 1, basis).unwrap();
        statevector::evolve(&ctx, state, &c, &statevector::Options::default())
            .unwrap()
            .state
            .amplitudes()
            .to_vec()
    };
    let (c0, c1) = (column(0), column(1));
    [c0[0], c1[0], c0[1], c1[1]]
}

fn rz(theta: f64) -> Mat {
    let (s, c) = (theta / 2.0).sin_cos();
    [
        Complex::new(c, -s),
        Complex::ZERO,
        Complex::ZERO,
        Complex::new(c, s),
    ]
}

/// The operator norm of a 2×2 matrix: the square root of the larger
/// eigenvalue of `D†D`, from its trace and determinant.
fn operator_norm(d: &Mat) -> f64 {
    let a = d[0].norm_sqr() + d[2].norm_sqr();
    let b = d[1].norm_sqr() + d[3].norm_sqr();
    let off = d[0].conj() * d[1] + d[2].conj() * d[3];
    let mean = f64::midpoint(a, b);
    let spread = (((a - b) / 2.0).powi(2) + off.norm_sqr()).sqrt();
    (mean + spread).sqrt()
}

fn mul(a: &Mat, b: &Mat) -> Mat {
    [
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
    ]
}

/// `min_φ ‖u − e^{iφ}w‖` by scanning `φ` finely and refining: a check of the
/// closed form that does not use it.
fn scanned_distance(u: &Mat, w: &Mat) -> f64 {
    let at = |phi: f64| {
        let (s, c) = phi.sin_cos();
        let e = Complex::new(c, s);
        operator_norm(&[
            u[0] - e * w[0],
            u[1] - e * w[1],
            u[2] - e * w[2],
            u[3] - e * w[3],
        ])
    };
    let mut best = (0.0, at(0.0));
    for k in 1..4096 {
        let phi = 2.0 * PI * f64::from(k) / 4096.0;
        let d = at(phi);
        if d < best.1 {
            best = (phi, d);
        }
    }
    // Golden-section refinement around the best grid point.
    let (mut lo, mut hi) = (best.0 - 2.0 * PI / 4096.0, best.0 + 2.0 * PI / 4096.0);
    for _ in 0..100 {
        let m1 = lo + (hi - lo) * 0.381_966;
        let m2 = lo + (hi - lo) * 0.618_034;
        if at(m1) < at(m2) {
            hi = m2;
        } else {
            lo = m1;
        }
    }
    at(f64::midpoint(lo, hi))
}

#[test]
fn the_word_multiplies_out_to_its_reported_error_and_phase() {
    let ctx = Ctx::new();
    for (theta, epsilon) in [
        (0.3, 0.1),
        (1.0, 0.05),
        (2.5, 0.08),
        (-0.7, 0.04),
        (0.1, 0.06),
    ] {
        let found = synthesis::run(&ctx, theta, &Options::new(epsilon)).unwrap();
        assert!(
            found.error <= epsilon,
            "{theta}: {} > {epsilon}",
            found.error
        );
        assert_eq!(
            found.t_count,
            found.gates.iter().filter(|&&g| g == Gate::T).count()
        );
        assert!(found.gates.iter().all(|g| g.is_clifford() || *g == Gate::T));
        let w = simulated(&found.gates);
        let u = rz(theta);
        // The reported phase attains the reported error exactly.
        let (s, c) = found.global_phase.sin_cos();
        let e = Complex::new(c, s);
        let direct = operator_norm(&[
            u[0] - e * w[0],
            u[1] - e * w[1],
            u[2] - e * w[2],
            u[3] - e * w[3],
        ]);
        assert!(
            (direct - found.error).abs() < 1e-12,
            "{direct} vs {}",
            found.error
        );
        // And no other phase does better.
        assert!((scanned_distance(&u, &w) - found.error).abs() < 1e-9);
    }
}

#[test]
fn angles_on_the_clifford_t_grid_are_reached_exactly() {
    let ctx = Ctx::new();
    // Rz(kπ/4) is a Clifford for even k and one T from a Clifford for odd k.
    for k in -4_i32..=8 {
        let theta = f64::from(k) * FRAC_PI_4;
        let found = synthesis::run(&ctx, theta, &Options::new(1e-9)).unwrap();
        assert_eq!(found.t_count, usize::from(k % 2 != 0), "k = {k}");
        assert!(found.error < 1e-12, "k = {k}: {}", found.error);
    }
}

/// Every word over `H, S, T` of length at most ten, with the T count of each;
/// enumerated directly, without the normal form.
fn all_words(length: usize) -> Vec<(Mat, usize)> {
    let h = simulated(&[Gate::H]);
    let s = simulated(&[Gate::S]);
    let t = simulated(&[Gate::T]);
    let identity = [Complex::ONE, Complex::ZERO, Complex::ZERO, Complex::ONE];
    let mut out = vec![(identity, 0)];
    let mut layer = vec![(identity, 0)];
    for _ in 0..length {
        let mut next = Vec::with_capacity(layer.len() * 3);
        for (m, count) in &layer {
            next.push((mul(&h, m), *count));
            next.push((mul(&s, m), *count));
            next.push((mul(&t, m), count + 1));
        }
        out.extend_from_slice(&next);
        layer = next;
    }
    out
}

/// The T count returned is minimal: no word of length at most ten with
/// fewer T gates is within the requested error. Errors are loose enough that
/// the answers have T counts a ten-letter word can still beat if the search
/// had missed something.
#[test]
fn the_t_count_is_minimal_against_a_brute_force_search() {
    let ctx = Ctx::new();
    let words = all_words(10);
    for (theta, epsilon) in [
        (0.3, 0.1),
        (1.0, 0.1),
        (2.5, 0.1),
        (0.6, 0.08),
        (-1.3, 0.09),
    ] {
        let found = synthesis::run(&ctx, theta, &Options::new(epsilon)).unwrap();
        assert!(
            found.t_count > 0,
            "θ = {theta}: a Clifford would not test minimality"
        );
        let u = rz(theta);
        let fewer = words
            .iter()
            .filter(|(_, count)| *count < found.t_count)
            .map(|(w, _)| scanned_distance_fast(&u, w))
            .fold(f64::INFINITY, f64::min);
        assert!(
            fewer > epsilon,
            "θ = {theta}: a word with fewer than {} T gates is {fewer} away",
            found.t_count
        );
    }
}

/// `min_φ ‖u − e^{iφ}w‖ = √(2 − |tr(u†w)|)` for 2×2 unitaries — the textbook
/// form, used here only to keep the brute force fast; it is checked against
/// the scanned minimum on the first words.
fn scanned_distance_fast(u: &Mat, w: &Mat) -> f64 {
    let trace = u[0].conj() * w[0] + u[2].conj() * w[2] + u[1].conj() * w[1] + u[3].conj() * w[3];
    (2.0 - trace.abs()).max(0.0).sqrt()
}

#[test]
fn the_trace_form_of_the_distance_agrees_with_the_scan() {
    let u = rz(0.77);
    for (w, _) in all_words(4).iter().step_by(7) {
        let a = scanned_distance_fast(&u, w);
        let b = scanned_distance(&u, w);
        assert!((a - b).abs() < 1e-7, "{a} vs {b}");
    }
}

#[test]
fn an_error_the_search_cannot_reach_is_refused_not_loosened() {
    let ctx = Ctx::new();
    let shallow = Options {
        epsilon: 1e-3,
        max_t_count: 6,
    };
    let err = synthesis::run(&ctx, 0.3, &shallow).unwrap_err();
    let QError::Unsupported { hint, .. } = &err else {
        panic!("{err}");
    };
    assert!(hint.as_deref().unwrap_or("").contains("closest"), "{err}");
    // The closest word at that depth really is further than asked.
    let loose = Options {
        epsilon: 1.5,
        max_t_count: 6,
    };
    assert!(synthesis::run(&ctx, 0.3, &loose).unwrap().error > 1e-3);
}

#[test]
fn malformed_options_and_cancellation_are_refused() {
    let ctx = Ctx::new();
    for epsilon in [f64::NAN, -1.0, 0.0, MIN_EPSILON / 2.0, f64::INFINITY] {
        let err = synthesis::run(&ctx, 0.3, &Options::new(epsilon)).unwrap_err();
        assert!(
            matches!(err, QError::InvalidInput { .. }),
            "{epsilon}: {err}"
        );
    }
    let deep = Options {
        epsilon: 0.1,
        max_t_count: MAX_T_COUNT + 1,
    };
    assert!(matches!(
        synthesis::run(&ctx, 0.3, &deep),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        synthesis::run(&ctx, f64::NAN, &Options::new(0.1)),
        Err(QError::InvalidInput { .. })
    ));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        synthesis::run(&cancelled, 0.3, &Options::new(0.1)),
        Err(QError::Cancelled { .. })
    ));
}

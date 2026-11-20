//! Exactly solvable cases built without any electronic-structure
//! calculation: tight-binding bands whose Bloch states are written in plane
//! waves from Gaussian orbitals, so that the overlaps, the maximally localised
//! gauge, the spread and the hoppings are all known in closed form.
#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values and index small fixed tables"
)]

mod common;

use common::{Model, Orbital, Stream};
use qemicore_common::ctx::Ctx;
use qemicore_tensor::{complex::Complex, dense::Matrix};
use qemicore_wannier::{
    CMatrix, interpolate,
    mlwf::{self, Controls, Method},
    overlaps::{self, Trial},
};

fn c(re: f64, im: f64) -> Complex {
    Complex::new(re, im)
}

/// One s band on a simple cubic lattice: on-site energy and nearest-neighbour
/// hopping along each axis.
fn one_band(mesh: [usize; 3], seed: u64) -> Model {
    let mut hoppings = vec![([0, 0, 0], vec![c(0.3, 0.0)])];
    for axis in 0..3 {
        for sign in [-1, 1] {
            let mut r = [0; 3];
            r[axis] = sign;
            hoppings.push((r, vec![c(-0.05 * (axis as f64 + 1.0), 0.0)]));
        }
    }
    Model {
        a: 4.0,
        mesh,
        nmax: 7,
        orbitals: vec![Orbital {
            centre: [0.0; 3],
            width: 0.6,
        }],
        hoppings,
        seed,
        grid: None,
    }
}

/// The spread of the real, inversion-symmetric gauge of the one-band model,
/// summed here directly from the Gaussians: every overlap `M^{(k,b)}` is real
/// and positive in that gauge, so `Ω_D = 0`, which is its lower bound, and
/// `Ω = Σ_b w_b ⟨1 − M²⟩` with six neighbours of weight `1/2b²`.
fn analytic_spread(model: &Model) -> f64 {
    let n = model.mesh[0];
    let unit = std::f64::consts::TAU / model.a;
    let sigma = model.orbitals[0].width;
    let f = |s: [f64; 3]| -> f64 {
        (-0.5 * sigma * sigma * unit * unit * (s[0] * s[0] + s[1] * s[1] + s[2] * s[2])).exp()
    };
    // One-dimensional sums factorise: Σ_n f(κ+n) f(κ'+n) per axis.
    let line = |ka: f64, kb: f64| -> f64 {
        (-12..=12)
            .map(|m| f([ka + f64::from(m), 0.0, 0.0]) * f([kb + f64::from(m), 0.0, 0.0]))
            .sum()
    };
    let step = 1.0 / n as f64;
    let b = unit * step;
    let mut total = 0.0;
    for i in 0..n {
        let k = i as f64 * step;
        // Along the displaced axis the overlap is line(k, k+b)/√(S(k) S(k+b));
        // the other two axes contribute exactly one.
        let overlap = line(k, k + step) / (line(k, k) * line(k + step, k + step)).sqrt();
        total += 1.0 - overlap * overlap;
    }
    // Three axes, two directions each, weight 1/(2b²), mean over the mesh.
    3.0 * 2.0 * (0.5 / (b * b)) * total / n as f64
}

#[test]
fn one_band_reaches_the_analytic_spread_and_returns_the_input_hoppings() {
    let ctx = Ctx::new();
    let mut previous = 0.0;
    for n in [2, 4] {
        let model = one_band([n, n, n], 7);
        let built = model.build(&ctx);
        let trials = [Trial::gaussian([0.0; 3], 0, 0, 0.6)];
        let overlaps = overlaps::run(&ctx, &built.bloch, 0..1, &trials).unwrap();
        let wannier = mlwf::run(&ctx, &built.bloch, &overlaps, &Controls::default()).unwrap();
        assert!(wannier.converged);
        let exact = analytic_spread(&model);
        assert!(
            (wannier.spread.total - exact).abs() < 1e-9,
            "{} vs {exact}",
            wannier.spread.total
        );
        assert!((wannier.spread.invariant - exact).abs() < 1e-10);
        assert!(wannier.spread.off_diagonal.abs() < 1e-14);
        assert!(wannier.spread.diagonal < 1e-9);
        assert!((wannier.spreads[0] - exact).abs() < 1e-9);
        for x in wannier.centres[0] {
            assert!(x.abs() < 1e-6);
        }
        // An isolated Gaussian exp(−r²/2σ²) has ⟨r²⟩ = 3σ²/2, and on a mesh of
        // step b the finite difference gives (3/b²)(1 − exp(−σ²b²/2)): the
        // neighbouring orbitals overlap by exp(−a²/4σ²) ≈ 1.5e-5 here.
        let b = std::f64::consts::TAU / (n as f64 * 4.0);
        let isolated = 3.0 / (b * b) * (1.0 - (-0.5 * 0.36 * b * b).exp());
        assert!((wannier.spread.total - isolated).abs() < 1e-4 * isolated);
        assert!(wannier.spread.total > previous && wannier.spread.total < 1.5 * 0.36);
        previous = wannier.spread.total;
        // The Wannier function is real.
        assert!(wannier.reality.as_ref().unwrap()[0] < 1e-6);

        let tb = interpolate::run(&ctx, &built.bloch, &wannier).unwrap();
        assert!(tb.hermiticity < 1e-13);
        if n == 4 {
            for (index, r) in tb.vectors.iter().enumerate() {
                let expected = model
                    .hoppings
                    .iter()
                    .find(|(v, _)| v == r)
                    .map_or(Complex::ZERO, |(_, block)| block[0]);
                assert!((tb.hopping(index, 0, 0) - expected).abs() < 1e-12, "{r:?}");
            }
            let mut stream = Stream(3);
            let kpoints: Vec<[f64; 3]> = (0..6)
                .map(|_| [stream.next(), stream.next(), stream.next()])
                .collect();
            let bands = interpolate::bands(&ctx, &tb, &kpoints).unwrap();
            for (k, band) in kpoints.iter().zip(&bands) {
                assert!((band[0] - model.bands(&ctx, *k)[0]).abs() < 1e-12);
            }
        }
    }
}

/// Two s orbitals per cell at different positions, with complex and
/// asymmetric hoppings.
fn two_band(mesh: [usize; 3]) -> Model {
    let mut hoppings: Vec<([i32; 3], Vec<Complex>)> = Vec::new();
    let mut add = |r: [i32; 3], block: [Complex; 4]| {
        hoppings.push((r, block.to_vec()));
        if r != [0, 0, 0] {
            // The Hermitian partner: t_ji(−R) = t_ij(R)*.
            hoppings.push((
                r.map(|x| -x),
                vec![
                    block[0].conj(),
                    block[2].conj(),
                    block[1].conj(),
                    block[3].conj(),
                ],
            ));
        }
    };
    let zero = Complex::ZERO;
    add(
        [0, 0, 0],
        [c(-0.2, 0.0), c(-0.30, 0.0), c(-0.30, 0.0), c(0.4, 0.0)],
    );
    add(
        [1, 0, 0],
        [c(0.03, 0.0), zero, c(-0.25, 0.04), c(-0.02, 0.0)],
    );
    add(
        [0, 1, 0],
        [c(0.05, 0.0), c(0.02, 0.01), c(-0.01, 0.03), c(0.06, 0.0)],
    );
    add([0, 0, 1], [c(-0.04, 0.0), zero, zero, c(0.07, 0.0)]);
    Model {
        a: 4.0,
        mesh,
        nmax: 6,
        orbitals: vec![
            Orbital {
                centre: [0.0; 3],
                width: 0.6,
            },
            Orbital {
                centre: [0.5, 0.0, 0.0],
                width: 0.6,
            },
        ],
        hoppings,
        seed: 11,
        grid: None,
    }
}

fn two_band_trials() -> [Trial; 2] {
    [
        Trial::gaussian([0.0; 3], 0, 0, 0.6),
        Trial::gaussian([0.5, 0.0, 0.0], 0, 0, 0.6),
    ]
}

#[test]
fn projection_onto_the_generating_orbitals_recovers_the_orbital_gauge_and_the_hoppings() {
    let ctx = Ctx::new();
    let model = two_band([4, 3, 3]);
    let built = model.build(&ctx);
    let overlaps = overlaps::run(&ctx, &built.bloch, 0..2, &two_band_trials()).unwrap();
    // With ψ = φ̃ C and φ̃ the Löwdin-orthonormalised Bloch sums of the very
    // Gaussians used as trial functions, A = C† S^{1/2} and the Löwdin
    // projection is exactly C†: no minimisation step is taken.
    let projected = mlwf::run(
        &ctx,
        &built.bloch,
        &overlaps,
        &Controls {
            max_iterations: 0,
            reality_check: false,
            ..Controls::default()
        },
    )
    .unwrap();
    assert!(!projected.converged);
    for (u, eigenvectors) in projected.rotations.iter().zip(&built.eigenvectors) {
        for i in 0..2 {
            for j in 0..2 {
                assert!((u.get(i, j) - eigenvectors.get(j, i).conj()).abs() < 1e-10);
            }
        }
    }
    let tb = interpolate::run(&ctx, &built.bloch, &projected).unwrap();
    assert!(tb.hermiticity < 1e-12);
    for (index, r) in tb.vectors.iter().enumerate() {
        let expected = model
            .hoppings
            .iter()
            .find(|(v, _)| v == r)
            .map_or(vec![Complex::ZERO; 4], |(_, block)| block.clone());
        for i in 0..2 {
            for j in 0..2 {
                let d = tb.hopping(index, i, j) - expected[2 * i + j];
                assert!(d.abs() < 1e-10, "{r:?} {i}{j}: {d:?}");
            }
        }
    }
    // Interpolation at arbitrary k reproduces the model bands.
    let mut stream = Stream(5);
    let kpoints: Vec<[f64; 3]> = (0..8)
        .map(|_| [stream.next(), stream.next() - 0.5, 2.0 * stream.next()])
        .collect();
    let bands = interpolate::bands(&ctx, &tb, &kpoints).unwrap();
    for (k, levels) in kpoints.iter().zip(&bands) {
        let exact = model.bands(&ctx, *k);
        for n in 0..2 {
            assert!((levels[n] - exact[n]).abs() < 1e-9, "{k:?}");
        }
    }
    // The decay table: nothing beyond the nearest neighbours.
    assert!((tb.decay[0].distance).abs() < 1e-12);
    for shell in &tb.decay {
        if shell.distance > 4.0 + 1e-9 {
            assert!(shell.largest < 1e-10);
        }
    }
    // Both export forms carry the same numbers.
    let back = interpolate::TightBinding::from_json(&tb.to_json().unwrap()).unwrap();
    assert_eq!(back, tb);
    let text = tb.to_hr_dat();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines[1].trim(), "2");
    assert_eq!(lines[2].trim(), tb.vectors.len().to_string());
    let header = 3 + tb.vectors.len().div_ceil(15);
    assert_eq!(lines.len(), header + 4 * tb.vectors.len());
    // First element line: lattice vector, row 1, column 1; second: row 2, column 1.
    let first: Vec<&str> = lines[header].split_whitespace().collect();
    let second: Vec<&str> = lines[header + 1].split_whitespace().collect();
    assert_eq!(&first[3..5], ["1", "1"]);
    assert_eq!(&second[3..5], ["2", "1"]);
    let origin = tb.position([0, 0, 0]).unwrap();
    let onsite: Vec<&str> = lines[header + 4 * origin + 1].split_whitespace().collect();
    let ev: f64 = onsite[5].parse().unwrap();
    assert!((ev - (-0.30) * 27.211_386_245_988).abs() < 1e-6);

    // Minimising from there can only lower the spread, leaves Ω_I alone, and
    // still reproduces the bands at the mesh points.
    let minimised = mlwf::run(&ctx, &built.bloch, &overlaps, &Controls::default()).unwrap();
    println!(
        "two-band: {} steps, {:?} -> {:?}, step {}, gradient {:e}",
        minimised.history.len(),
        projected.spread,
        minimised.spread,
        minimised.step,
        minimised.gradient_norm
    );
    assert!(minimised.converged);
    assert!(minimised.spread.total <= projected.spread.total + 1e-12);
    assert!((minimised.spread.invariant - projected.spread.invariant).abs() < 1e-11);
    for pair in minimised.history.windows(2) {
        assert!(pair[1].total <= pair[0].total + 1e-12);
    }
    for ratio in minimised.reality.as_ref().unwrap() {
        assert!(*ratio < 1e-3, "{ratio}");
    }
    let tb = interpolate::run(&ctx, &built.bloch, &minimised).unwrap();
    for index in 0..built.bloch.kpoints() {
        let levels = interpolate::bands(&ctx, &tb, &[built.bloch.kpoint(index)]).unwrap();
        for n in 0..2 {
            assert!((levels[0][n] - built.bloch.eigenvalues(index)[n]).abs() < 1e-10);
        }
    }
}

fn identity_gauge(points: usize, n: usize) -> Vec<CMatrix> {
    vec![Matrix::<Complex>::identity(n); points]
}

#[test]
fn overlaps_obey_their_adjoint_relation_and_the_spread_is_gauge_covariant() {
    let ctx = Ctx::new();
    let model = two_band([3, 3, 2]);
    let built = model.build(&ctx);
    let trials = two_band_trials();
    let overlaps = overlaps::run(&ctx, &built.bloch, 0..2, &trials).unwrap();
    let points = built.bloch.kpoints();
    // M^{(k+b,−b)} = M^{(k,b)†}, and no row of M is longer than one (Bessel:
    // the neighbour's states are orthonormal).
    for k in 0..points {
        for (b, m) in overlaps.m[k].iter().enumerate() {
            let other = &overlaps.m[overlaps.neighbours[k][b]][overlaps.shells.opposite(b)];
            for i in 0..2 {
                let mut row = 0.0;
                for j in 0..2 {
                    assert!((m.get(i, j) - other.get(j, i).conj()).abs() < 1e-14);
                    row += m.get(i, j).norm_sqr();
                }
                assert!(row <= 1.0 + 1e-12);
            }
        }
    }
    // A random unitary on the bands of every mesh point.
    let mut stream = Stream(23);
    let rotations: Vec<CMatrix> = (0..points)
        .map(|_| common::random_unitary(&ctx, 2, &mut stream))
        .collect();
    let scrambled = common::rotated(&ctx, &built.bloch, &rotations);
    let scrambled_overlaps = overlaps::run(&ctx, &scrambled, 0..2, &trials).unwrap();
    let (raw, _) = mlwf::evaluate(&overlaps, &identity_gauge(points, 2)).unwrap();
    let (raw_scrambled, _) =
        mlwf::evaluate(&scrambled_overlaps, &identity_gauge(points, 2)).unwrap();
    assert!((raw.invariant - raw_scrambled.invariant).abs() < 1e-10);
    assert!((raw.total - raw_scrambled.total).abs() > 1e-3);
    let controls = Controls {
        reality_check: false,
        ..Controls::default()
    };
    let a = mlwf::run(&ctx, &built.bloch, &overlaps, &controls).unwrap();
    // The scrambled states start from different trial functions — displaced,
    // of other widths — so the minimiser has real work to do, and must end at
    // the same spread.
    let other_trials = [
        Trial::gaussian([0.06, 0.03, -0.02], 0, 0, 0.9),
        Trial::gaussian([0.44, -0.04, 0.03], 0, 0, 0.45),
    ];
    let other_overlaps = overlaps::run(&ctx, &scrambled, 0..2, &other_trials).unwrap();
    let b = mlwf::run(&ctx, &scrambled, &other_overlaps, &controls).unwrap();
    println!(
        "two-band minimisation from displaced trial functions: {} steps, {:.12} -> {:.12} (reference {:.12}), gradient {:e}",
        b.history.len() - 1,
        b.history[0].total,
        b.spread.total,
        a.spread.total,
        b.gradient_norm
    );
    assert!(a.converged && b.converged);
    assert!(b.history[0].total - b.spread.total > 1e-6);
    assert!((a.spread.total - b.spread.total).abs() < 1e-8);
    // Steepest descent with a fixed step reaches the same minimum, in more steps.
    let steepest = mlwf::run(
        &ctx,
        &scrambled,
        &other_overlaps,
        &Controls {
            method: Method::SteepestDescent,
            ..controls
        },
    )
    .unwrap();
    println!(
        "the same by steepest descent: {} steps, {:.12}, gradient {:e}",
        steepest.history.len() - 1,
        steepest.spread.total,
        steepest.gradient_norm
    );
    assert!(steepest.converged);
    assert!((steepest.spread.total - b.spread.total).abs() < 1e-8);
    assert!(steepest.history.len() > b.history.len());
    for pair in steepest.history.windows(2).chain(b.history.windows(2)) {
        assert!(pair[1].total <= pair[0].total + 1e-12);
    }
    // A run cut short is returned as it stands, not as an error.
    let cut = mlwf::run(
        &ctx,
        &scrambled,
        &other_overlaps,
        &Controls {
            max_iterations: 2,
            ..controls
        },
    )
    .unwrap();
    assert!(!cut.converged && cut.history.len() == 3);
    assert!(cut.spread.total > b.spread.total);
    assert!((a.spread.invariant - raw.invariant).abs() < 1e-10);
    for n in 0..2 {
        for axis in 0..3 {
            assert!((a.centres[n][axis] - b.centres[n][axis]).abs() < 1e-6);
        }
    }
    // The first function sits on its orbital; the second at half a lattice vector.
    assert!(a.centres[0].iter().all(|x| x.abs() < 0.05));
    assert!((a.centres[1][0] - 2.0).abs() < 0.05);
}

#[test]
fn the_gradient_is_the_derivative_of_the_spread() {
    let ctx = Ctx::new();
    let model = two_band([3, 2, 2]);
    let built = model.build(&ctx);
    let overlaps = overlaps::run(&ctx, &built.bloch, 0..2, &two_band_trials()).unwrap();
    let points = built.bloch.kpoints();
    // Start from the projected gauge moved off the minimum by a random rotation.
    let projected = mlwf::run(
        &ctx,
        &built.bloch,
        &overlaps,
        &Controls {
            max_iterations: 0,
            reality_check: false,
            ..Controls::default()
        },
    )
    .unwrap();
    let mut stream = Stream(41);
    let generators: Vec<CMatrix> = (0..points)
        .map(|_| {
            // A random anti-Hermitian direction.
            let mut w = Matrix::<Complex>::zeros(2, 2);
            w.set(0, 0, c(0.0, stream.next() - 0.5));
            w.set(1, 1, c(0.0, stream.next() - 0.5));
            let z = c(stream.next() - 0.5, stream.next() - 0.5);
            w.set(0, 1, z);
            w.set(1, 0, c(-z.re, z.im));
            w
        })
        .collect();
    // exp(tW) to fourth order is exact to 1e-13 for the displacements used.
    let moved = |t: f64| -> Vec<CMatrix> {
        projected
            .rotations
            .iter()
            .zip(&generators)
            .map(|(u, w)| {
                let mut e = Matrix::<Complex>::identity(2);
                let mut term = Matrix::<Complex>::identity(2);
                for order in 1..=8 {
                    let mut next = Matrix::<Complex>::zeros(2, 2);
                    for i in 0..2 {
                        for j in 0..2 {
                            let mut total = Complex::ZERO;
                            for l in 0..2 {
                                total += term.get(i, l) * w.get(l, j);
                            }
                            next.set(i, j, total.scale(t / f64::from(order)));
                        }
                    }
                    term = next;
                    for i in 0..2 {
                        for j in 0..2 {
                            e.set(i, j, e.get(i, j) + term.get(i, j));
                        }
                    }
                }
                let mut out = Matrix::<Complex>::zeros(2, 2);
                for i in 0..2 {
                    for j in 0..2 {
                        let mut total = Complex::ZERO;
                        for l in 0..2 {
                            total += u.get(i, l) * e.get(l, j);
                        }
                        out.set(i, j, total);
                    }
                }
                out
            })
            .collect()
    };
    let base = moved(0.3);
    let displaced = |t: f64| -> f64 {
        // U exp(0.3 W) exp(t W) = U exp((0.3 + t) W).
        mlwf::evaluate(&overlaps, &moved(0.3 + t)).unwrap().0.total
    };
    let (_, gradient) = mlwf::evaluate(&overlaps, &base).unwrap();
    // dΩ = ⟨Re tr[G(k) dW(k)]⟩ over the mesh.
    let mut predicted = 0.0;
    for (g, w) in gradient.iter().zip(&generators) {
        for i in 0..2 {
            for j in 0..2 {
                predicted += (g.get(i, j) * w.get(j, i)).re;
            }
        }
    }
    predicted /= points as f64;
    let h = 1e-4;
    let numeric = (displaced(h) - displaced(-h)) / (2.0 * h);
    println!("gradient: predicted {predicted:.10e}, finite difference {numeric:.10e}");
    assert!(predicted.abs() > 1e-4);
    assert!((predicted - numeric).abs() < 1e-6 * predicted.abs().max(1.0));
}

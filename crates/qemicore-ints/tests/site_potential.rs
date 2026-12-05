//! Batched potential integrals of point and Gaussian charges, and their
//! derivatives, against references that share none of the batched loop.
//!
//! * **Central differences** of the value integrals, moving one site or one
//!   atom's basis functions at a time, for both kernels.
//! * **Translational invariance**: the centre and site derivatives sum to zero.
//! * **The engine's own nuclear attraction** with a probe nucleus, and the
//!   serial density-contracted potential of `esp`, for the point kernel.
//! * **A closed form** for an `s`–`s` pair against a Gaussian charge, divided
//!   by the pair's overlap so that no normalisation convention is shared:
//!   `A_ab/S_ab = erf(√μ R)/R`, `μ = pζ/(p + ζ)`, `R = |P − C|`.
//! * **The point-charge limit** `ζ → ∞`, at the first-order rate
//!   `V_point − V_ζ → π ρ(C)/ζ` that Gauss's law predicts.

use qemicore_basis::{BasisSet, Shell};
use qemicore_common::ctx::Ctx;
use qemicore_ints::site_potential::{self, Kernel, MAX_SITES};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::special::erfc;

/// A pure `d` and an `s` shell on atom 0, a Cartesian `p` and an `s` on atom
/// 1, nothing on atom 2: the pure transform, both ordering conventions, two
/// shells on one atom, and an atom that must receive exactly nothing.
fn basis(atoms: &[[f64; 3]; 3]) -> BasisSet {
    let at = |a: usize| Point::bohr(atoms[a][0], atoms[a][1], atoms[a][2]);
    BasisSet {
        shells: vec![
            Shell::new_pure(2, vec![1.7, 0.5], &[0.6, 0.5], at(0), 0).unwrap(),
            Shell::new(0, vec![3.1, 0.6], &[0.4, 0.7], at(0), 0).unwrap(),
            Shell::new(1, vec![0.9, 0.3], &[0.7, 0.4], at(1), 1).unwrap(),
            Shell::new(0, vec![0.45], &[1.0], at(1), 1).unwrap(),
        ],
        name: "d s / p s".into(),
    }
}

const ATOMS: [[f64; 3]; 3] = [[0.0, 0.0, 0.0], [1.1, 0.4, -0.7], [-1.3, 0.9, 0.6]];

/// A deliberately non-symmetric density: the batched loop walks the lower
/// triangle and must still give `Σ_μν P_μν A_μν` for any `P`.
fn density(n: usize) -> Matrix<f64> {
    let mut p = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            p.set(
                i,
                j,
                0.3 + 0.1 * ((i * 5 + j * 3) % 7) as f64 - 0.02 * j as f64,
            );
        }
    }
    p
}

/// Sites inside, beside and outside the density.
fn sites() -> Vec<[f64; 3]> {
    vec![
        [0.4, -0.2, 0.3],
        [2.0, -1.0, 0.5],
        [-0.4, 0.3, 1.9],
        [1.0, 0.5, -0.6],
        [3.5, 2.0, -2.5],
    ]
}

const WEIGHTS: [f64; 5] = [0.7, -1.3, 0.25, 0.9, -0.45];
const EXPONENTS: [f64; 5] = [2.5, 0.8, 4.0, 1.6, 0.35];

fn weighted_sum(basis: &BasisSet, p: &Matrix<f64>, points: &[[f64; 3]], kernel: Kernel<'_>) -> f64 {
    site_potential::potentials(&Ctx::new(), basis, p, points, kernel)
        .unwrap()
        .iter()
        .zip(WEIGHTS)
        .map(|(v, w)| v * w)
        .sum()
}

fn kernels() -> [Kernel<'static>; 2] {
    [Kernel::Point, Kernel::Gaussian(&EXPONENTS)]
}

#[test]
fn the_point_kernel_is_the_serial_electron_potential() {
    let b = basis(&ATOMS);
    // Symmetric here: the serial routine reads one triangle and doubles it.
    let asymmetric = density(b.n_functions());
    let n = b.n_functions();
    let mut p = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            p.set(i, j, 0.5 * (asymmetric.get(i, j) + asymmetric.get(j, i)));
        }
    }
    let ctx = Ctx::new();
    let points = sites();
    let ours = site_potential::potentials(&ctx, &b, &p, &points, Kernel::Point).unwrap();
    // The batched loop reads both triangles, so the asymmetric density gives
    // the same number: Σ P_μν A_μν depends only on P's symmetric part.
    let both = site_potential::potentials(&ctx, &b, &asymmetric, &points, Kernel::Point).unwrap();
    for (a, s) in both.iter().zip(&ours) {
        assert!((a - s).abs() < 1e-12 * s.abs().max(1.0), "{a} vs {s}");
    }
    let serial = qemicore_ints::esp::electron_potential(&ctx, &b, &p, &points).unwrap();
    for (a, s) in ours.iter().zip(&serial) {
        assert!((a - s).abs() < 1e-12 * s.abs().max(1.0), "{a} vs {s}");
    }
}

#[test]
fn the_weighted_matrix_is_the_sum_of_probe_attractions_and_the_adjoint_of_the_potentials() {
    let b = basis(&ATOMS);
    let n = b.n_functions();
    let ctx = Ctx::new();
    let points = sites();
    let ours = site_potential::weighted_matrix(&ctx, &b, &points, Kernel::Point, &WEIGHTS).unwrap();
    let mut reference = Matrix::zeros(n, n);
    for (point, w) in points.iter().zip(WEIGHTS) {
        let probe = Molecule::new(
            vec![Atom::new("H", Point::bohr(point[0], point[1], point[2])).unwrap()],
            0,
            2,
        )
        .unwrap();
        let attraction = MdEngine::new()
            .one_electron(
                &ctx,
                &probe,
                &b,
                OneElectronOperator::NuclearAttraction,
                Derivative::Value,
            )
            .unwrap();
        // The probe carries +1, so the engine returns −A.
        reference = reference.axpy(-w, &attraction).unwrap();
    }
    assert!(ours.axpy(-1.0, &reference).unwrap().max_abs() < 1e-12);

    // Tr(P Σ w A) = Σ w Tr(P A), for both kernels.
    let p = density(n);
    for kernel in kernels() {
        let matrix = site_potential::weighted_matrix(&ctx, &b, &points, kernel, &WEIGHTS).unwrap();
        let mut trace = 0.0;
        for i in 0..n {
            for j in 0..n {
                trace += p.get(i, j) * matrix.get(i, j);
            }
        }
        let direct = weighted_sum(&b, &p, &points, kernel);
        assert!((trace - direct).abs() < 1e-12 * direct.abs().max(1.0));
    }
}

/// The five-point central difference, `[8(f(h) − f(−h)) − (f(2h) − f(−2h))]/12h`,
/// whose error is `O(h⁴)`: at `h = 1e-3` it is far below the `1e-8` gate,
/// where the three-point formula at the same step is not.
fn stencil(f: impl Fn(f64) -> f64, h: f64) -> f64 {
    (8.0 * (f(1.0) - f(-1.0)) - (f(2.0) - f(-2.0))) / (12.0 * h)
}

#[test]
fn site_derivatives_match_central_differences() {
    let b = basis(&ATOMS);
    let p = density(b.n_functions());
    let points = sites();
    let h = 1e-3;
    for kernel in kernels() {
        let analytic =
            site_potential::gradient(&Ctx::new(), &b, 3, &p, &points, kernel, &WEIGHTS).unwrap();
        for k in 0..points.len() {
            for axis in 0..3 {
                let moved = |sign: f64| {
                    let mut shifted = points.clone();
                    shifted[k][axis] += sign * h;
                    weighted_sum(&b, &p, &shifted, kernel)
                };
                let numerical = stencil(moved, h);
                let got = analytic.sites[k][axis];
                assert!(
                    (numerical - got).abs() < 1e-8,
                    "{kernel:?} site {k} axis {axis}: analytic {got:.12} against {numerical:.12}"
                );
            }
        }
    }
}

/// The contracted pass gives the potentials of [`site_potential::potentials`]
/// and the site derivatives of [`site_potential::gradient`], which forms the
/// derivative blocks, for both kernels and a non-symmetric density.
#[test]
fn the_fields_are_the_gradients_site_part_and_the_potentials_are_unchanged() {
    let b = basis(&ATOMS);
    let p = density(b.n_functions());
    let points = sites();
    let ctx = Ctx::new();
    let unit = [1.0; 5];
    for kernel in kernels() {
        let (values, fields) =
            site_potential::potentials_and_fields(&ctx, &b, &p, &points, kernel).unwrap();
        let alone = site_potential::potentials(&ctx, &b, &p, &points, kernel).unwrap();
        let blocks = site_potential::gradient(&ctx, &b, 3, &p, &points, kernel, &unit).unwrap();
        assert_eq!(values.len(), points.len());
        assert_eq!(fields.len(), points.len());
        for k in 0..points.len() {
            assert!(
                (values[k] - alone[k]).abs() < 1e-13 * alone[k].abs().max(1.0),
                "{kernel:?} site {k}: {} against {}",
                values[k],
                alone[k]
            );
            for (axis, (&got, &want)) in fields[k].iter().zip(&blocks.sites[k]).enumerate() {
                assert!(
                    (got - want).abs() < 1e-12 * want.abs().max(1.0),
                    "{kernel:?} site {k} axis {axis}: {got} against {want}"
                );
            }
        }
    }
}

/// `Tr(P M)` of the weighted field matrix is `Σ_k [w_k V_k + v_k·∇_C V_k]`,
/// it is the weighted matrix when every vector is zero, and its field part
/// is the central difference of weighted matrices at displaced sites.
#[test]
fn the_weighted_field_matrix_is_the_adjoint_of_the_potentials_and_fields() {
    let b = basis(&ATOMS);
    let n = b.n_functions();
    let p = density(n);
    let points = sites();
    let ctx = Ctx::new();
    let vectors: Vec<[f64; 3]> = (0..points.len())
        .map(|k| {
            let k = k as f64;
            [0.3 - 0.2 * k, -0.5 + 0.15 * k, 0.1 * k * k - 0.4]
        })
        .collect();
    for kernel in kernels() {
        let matrix =
            site_potential::weighted_field_matrix(&ctx, &b, &points, kernel, &WEIGHTS, &vectors)
                .unwrap();
        let mut trace = 0.0;
        for i in 0..n {
            for j in 0..n {
                trace += p.get(i, j) * matrix.get(i, j);
                assert_eq!(matrix.get(i, j).to_bits(), matrix.get(j, i).to_bits());
            }
        }
        let (values, fields) =
            site_potential::potentials_and_fields(&ctx, &b, &p, &points, kernel).unwrap();
        let direct: f64 = (0..points.len())
            .map(|k| {
                WEIGHTS[k] * values[k] + (0..3).map(|a| vectors[k][a] * fields[k][a]).sum::<f64>()
            })
            .sum();
        assert!(
            (trace - direct).abs() < 1e-12 * direct.abs().max(1.0),
            "{kernel:?}: {trace} against {direct}"
        );

        let still = vec![[0.0; 3]; points.len()];
        let plain = site_potential::weighted_matrix(&ctx, &b, &points, kernel, &WEIGHTS).unwrap();
        let zeroed =
            site_potential::weighted_field_matrix(&ctx, &b, &points, kernel, &WEIGHTS, &still)
                .unwrap();
        assert!(plain.axpy(-1.0, &zeroed).unwrap().max_abs() < 1e-13);

        // The field part alone, against sites displaced along their vectors.
        let none = [0.0; 5];
        let field =
            site_potential::weighted_field_matrix(&ctx, &b, &points, kernel, &none, &vectors)
                .unwrap();
        let h = 1e-3;
        let displaced = |step: f64| {
            let moved: Vec<[f64; 3]> = points
                .iter()
                .zip(&vectors)
                .map(|(c, v)| {
                    let size = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                    std::array::from_fn(|a| c[a] + step * h * v[a] / size)
                })
                .collect();
            let sizes: Vec<f64> = vectors
                .iter()
                .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
                .collect();
            site_potential::weighted_matrix(&ctx, &b, &moved, kernel, &sizes).unwrap()
        };
        let (up, down, up2, down2) = (
            displaced(1.0),
            displaced(-1.0),
            displaced(2.0),
            displaced(-2.0),
        );
        for i in 0..n {
            for j in 0..n {
                let numerical = (8.0 * (up.get(i, j) - down.get(i, j))
                    - (up2.get(i, j) - down2.get(i, j)))
                    / (12.0 * h);
                assert!(
                    (numerical - field.get(i, j)).abs() < 1e-8,
                    "{kernel:?} ({i}, {j}): {} against {numerical}",
                    field.get(i, j)
                );
            }
        }
    }
}

/// Primitive pairs that do not overlap are not evaluated, and what that drops
/// is below the rounding of what is kept: two atoms far apart give the sum of
/// each alone, the cross pairs being the ones dropped.
#[test]
fn distant_primitive_pairs_are_dropped_without_a_trace() {
    let far = [[0.0, 0.0, 0.0], [40.0, 0.0, 0.0], [-1.3, 0.9, 0.6]];
    let b = basis(&far);
    let n = b.n_functions();
    let ctx = Ctx::new();
    let points = sites();
    // Block-diagonal over the two atoms: the cross blocks multiply integrals
    // of order exp(−μ·1600), which no arithmetic can see.
    let offsets = b.shell_offsets();
    let split = offsets[2];
    let full = density(n);
    let mut diagonal = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            if (i < split) == (j < split) {
                diagonal.set(i, j, full.get(i, j));
            }
        }
    }
    for kernel in kernels() {
        let with_cross = site_potential::potentials(&ctx, &b, &full, &points, kernel).unwrap();
        let without = site_potential::potentials(&ctx, &b, &diagonal, &points, kernel).unwrap();
        for (a, c) in with_cross.iter().zip(&without) {
            assert_eq!(a.to_bits(), c.to_bits(), "{kernel:?}");
        }
        let matrix = site_potential::weighted_matrix(&ctx, &b, &points, kernel, &WEIGHTS).unwrap();
        for i in split..n {
            for j in 0..split {
                assert!(matrix.get(i, j) == 0.0, "{kernel:?} ({i}, {j})");
            }
        }
    }
}

#[test]
fn basis_centre_derivatives_match_central_differences() {
    let b = basis(&ATOMS);
    let p = density(b.n_functions());
    let points = sites();
    let h = 1e-3;
    for kernel in kernels() {
        let analytic =
            site_potential::gradient(&Ctx::new(), &b, 3, &p, &points, kernel, &WEIGHTS).unwrap();
        for atom in 0..3 {
            for axis in 0..3 {
                let moved = |sign: f64| {
                    let mut atoms = ATOMS;
                    atoms[atom][axis] += sign * h;
                    weighted_sum(&basis(&atoms), &p, &points, kernel)
                };
                let numerical = stencil(moved, h);
                let got = analytic.centres[atom][axis];
                assert!(
                    (numerical - got).abs() < 1e-8,
                    "{kernel:?} atom {atom} axis {axis}: analytic {got:.12} against \
                     {numerical:.12}"
                );
            }
        }
        // The atom with no functions is credited nothing, exactly.
        assert!(analytic.centres[2].iter().all(|v| v.to_bits() == 0));
    }
}

#[test]
fn centre_and_site_derivatives_sum_to_zero() {
    let b = basis(&ATOMS);
    let p = density(b.n_functions());
    let points = sites();
    for kernel in kernels() {
        let g =
            site_potential::gradient(&Ctx::new(), &b, 3, &p, &points, kernel, &WEIGHTS).unwrap();
        for axis in 0..3 {
            let total: f64 = g.centres.iter().map(|c| c[axis]).sum::<f64>()
                + g.sites.iter().map(|s| s[axis]).sum::<f64>();
            let scale: f64 = g.sites.iter().map(|s| s[axis].abs()).sum();
            assert!(scale > 1e-3, "not zero equal to zero");
            assert!(
                total.abs() < 1e-12 * scale.max(1.0),
                "{kernel:?} axis {axis}: {total:e}"
            );
        }
    }
}

/// `erf(x)`, from the special-function crate's `erfc`, which shares nothing
/// with the Boys function.
fn erf(x: f64) -> f64 {
    1.0 - erfc(x)
}

#[test]
fn an_s_pair_against_a_gaussian_charge_has_its_closed_form() {
    let (a, b) = (0.8, 1.9);
    let (centre_a, centre_b) = ([0.0, 0.0, 0.0], [0.9, -0.5, 0.3]);
    let basis = BasisSet {
        shells: vec![
            Shell::new(
                0,
                vec![a],
                &[1.0],
                Point::bohr(centre_a[0], centre_a[1], centre_a[2]),
                0,
            )
            .unwrap(),
            Shell::new(
                0,
                vec![b],
                &[1.0],
                Point::bohr(centre_b[0], centre_b[1], centre_b[2]),
                1,
            )
            .unwrap(),
        ],
        name: "two s".into(),
    };
    let mol = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(centre_a[0], centre_a[1], centre_a[2])).unwrap(),
            Atom::new("H", Point::bohr(centre_b[0], centre_b[1], centre_b[2])).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let overlap = MdEngine::new()
        .one_electron(
            &Ctx::new(),
            &mol,
            &basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .unwrap();
    let site = [0.7, 0.6, -0.4];
    for zeta in [0.3, 1.7, 9.0] {
        let matrix = site_potential::weighted_matrix(
            &Ctx::new(),
            &basis,
            &[site],
            Kernel::Gaussian(&[zeta]),
            &[1.0],
        )
        .unwrap();
        for (i, j, ea, eb, ca, cb) in [
            (0, 1, a, b, centre_a, centre_b),
            (0, 0, a, a, centre_a, centre_a),
            (1, 1, b, b, centre_b, centre_b),
        ] {
            let p = ea + eb;
            let product: Vec<f64> = (0..3).map(|k| (ea * ca[k] + eb * cb[k]) / p).collect();
            let r = (0..3)
                .map(|k| (product[k] - site[k]).powi(2))
                .sum::<f64>()
                .sqrt();
            let mu = p * zeta / (p + zeta);
            let closed = erf(mu.sqrt() * r) / r;
            let got = matrix.get(i, j) / overlap.get(i, j);
            assert!(
                (got - closed).abs() < 1e-13,
                "zeta {zeta} element ({i},{j}): {got:.15} against {closed:.15}"
            );
        }
    }
    // A Gaussian centred on the product centre: the limit 2√(μ/π).
    let p = 2.0 * a;
    for zeta in [0.5, 4.0] {
        let matrix = site_potential::weighted_matrix(
            &Ctx::new(),
            &basis,
            &[centre_a],
            Kernel::Gaussian(&[zeta]),
            &[1.0],
        )
        .unwrap();
        let mu = p * zeta / (p + zeta);
        let closed = 2.0 * (mu / std::f64::consts::PI).sqrt();
        assert!((matrix.get(0, 0) / overlap.get(0, 0) - closed).abs() < 1e-13);
    }
}

#[test]
fn a_narrowing_gaussian_converges_to_the_point_charge_at_first_order() {
    let b = basis(&ATOMS);
    let p = density(b.n_functions());
    let ctx = Ctx::new();
    // A site inside the density, where the gap is largest.
    let points = [[0.3, -0.1, 0.2]];
    let point = site_potential::potentials(&ctx, &b, &p, &points, Kernel::Point).unwrap()[0];
    let gap = |zeta: f64| {
        point
            - site_potential::potentials(&ctx, &b, &p, &points, Kernel::Gaussian(&[zeta])).unwrap()
                [0]
    };
    // V_point − V_ζ = π ρ(C)/ζ + O(ζ⁻²): a quarter of the gap at four times ζ.
    let (wide, narrow) = (gap(1e4), gap(4e4));
    assert!(
        wide.abs() > 1e-6,
        "the two kernels must differ inside the density"
    );
    let ratio = wide / narrow;
    assert!(
        (ratio - 4.0).abs() < 4e-3,
        "gap {wide:e} at ζ and {narrow:e} at 4ζ, ratio {ratio}"
    );
    // And far from the density the two are the same number.
    let far = [[30.0, -20.0, 25.0]];
    let point_far = site_potential::potentials(&ctx, &b, &p, &far, Kernel::Point).unwrap()[0];
    let gaussian_far =
        site_potential::potentials(&ctx, &b, &p, &far, Kernel::Gaussian(&[1.0])).unwrap()[0];
    assert!((point_far - gaussian_far).abs() < 1e-14);
}

#[test]
fn results_are_bitwise_identical_at_one_two_and_eight_threads() {
    let b = basis(&ATOMS);
    let p = density(b.n_functions());
    // More sites than one chunk of either pass, so the fold over chunks is
    // exercised.
    let points: Vec<[f64; 3]> = (0..600)
        .map(|k| {
            let t = f64::from(k) * 0.1;
            [2.0 * t.cos(), 1.5 * t.sin(), 0.005 * f64::from(k) - 1.0]
        })
        .collect();
    let weights: Vec<f64> = (0..600).map(|k| 0.3 - 0.0025 * f64::from(k)).collect();
    let exponents: Vec<f64> = (0..600).map(|k| 0.5 + 0.0075 * f64::from(k)).collect();
    let vectors: Vec<[f64; 3]> = (0..600)
        .map(|k| {
            let t = f64::from(k) * 0.07;
            [t.sin(), 0.5 * t.cos(), 0.2 - 0.001 * f64::from(k)]
        })
        .collect();
    let run = |threads: usize, kernel: Kernel<'_>| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let v = site_potential::potentials(&ctx, &b, &p, &points, kernel).unwrap();
                let m =
                    site_potential::weighted_matrix(&ctx, &b, &points, kernel, &weights).unwrap();
                let g =
                    site_potential::gradient(&ctx, &b, 3, &p, &points, kernel, &weights).unwrap();
                let (fv, ff) =
                    site_potential::potentials_and_fields(&ctx, &b, &p, &points, kernel).unwrap();
                let fm = site_potential::weighted_field_matrix(
                    &ctx, &b, &points, kernel, &weights, &vectors,
                )
                .unwrap();
                let mut bits: Vec<u64> = v.iter().chain(&fv).map(|x| x.to_bits()).collect();
                for i in 0..m.rows() {
                    for j in 0..m.cols() {
                        bits.push(m.get(i, j).to_bits());
                        bits.push(fm.get(i, j).to_bits());
                    }
                }
                for c in g.centres.iter().chain(&g.sites).chain(&ff) {
                    bits.extend(c.iter().map(|x| x.to_bits()));
                }
                bits
            })
    };
    for kernel in [Kernel::Point, Kernel::Gaussian(&exponents)] {
        let one = run(1, kernel);
        assert_eq!(one, run(2, kernel));
        assert_eq!(one, run(8, kernel));
    }
}

#[test]
fn malformed_inputs_are_refused_by_field() {
    let b = basis(&ATOMS);
    let n = b.n_functions();
    let p = density(n);
    let ctx = Ctx::new();
    let points = sites();
    let code = |r: qemicore_common::Result<site_potential::SiteGradient>| r.unwrap_err().code();

    let mut bad = points.clone();
    bad[2][1] = f64::NAN;
    assert_eq!(
        code(site_potential::gradient(
            &ctx,
            &b,
            3,
            &p,
            &bad,
            Kernel::Point,
            &WEIGHTS
        )),
        "INVALID_INPUT"
    );
    for exponents in [
        &[1.0; 4][..],
        &[1.0, 1.0, 0.0, 1.0, 1.0],
        &[1.0, -2.0, 1.0, 1.0, 1.0],
    ] {
        assert_eq!(
            code(site_potential::gradient(
                &ctx,
                &b,
                3,
                &p,
                &points,
                Kernel::Gaussian(exponents),
                &WEIGHTS
            )),
            "INVALID_INPUT"
        );
    }
    let nan_exponent = [1.0, f64::NAN, 1.0, 1.0, 1.0];
    assert_eq!(
        site_potential::potentials(&ctx, &b, &p, &points, Kernel::Gaussian(&nan_exponent))
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        code(site_potential::gradient(
            &ctx,
            &b,
            3,
            &p,
            &points,
            Kernel::Point,
            &WEIGHTS[..4]
        )),
        "INVALID_INPUT"
    );
    let mut nan_weights = WEIGHTS;
    nan_weights[0] = f64::INFINITY;
    assert_eq!(
        site_potential::weighted_matrix(&ctx, &b, &points, Kernel::Point, &nan_weights)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    // Fewer atoms than the basis has centres.
    assert_eq!(
        code(site_potential::gradient(
            &ctx,
            &b,
            1,
            &p,
            &points,
            Kernel::Point,
            &WEIGHTS
        )),
        "INVALID_INPUT"
    );
    assert_eq!(
        site_potential::potentials(&ctx, &b, &Matrix::zeros(n - 1, n), &points, Kernel::Point)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    // The ceiling, refused before any integral is evaluated.
    let many = vec![[5.0, 0.0, 0.0]; MAX_SITES + 1];
    assert_eq!(
        site_potential::potentials(&ctx, &b, &p, &many, Kernel::Point)
            .unwrap_err()
            .code(),
        "UNSUPPORTED"
    );
}

#[test]
fn memory_is_admitted_before_work_and_cancellation_is_honoured() {
    let b = basis(&ATOMS);
    let p = density(b.n_functions());
    let points: Vec<[f64; 3]> = (0..20_000)
        .map(|k| [4.0 + f64::from(k) * 1e-3, 0.0, 0.0])
        .collect();
    let weights = vec![1.0; points.len()];
    let quote = site_potential::workspace_bytes(&b, points.len(), 3).unwrap();
    let short = Ctx::new().with_memory_limit(quote - 1);
    assert_eq!(
        site_potential::gradient(&short, &b, 3, &p, &points, Kernel::Point, &weights)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let few = sites();
    assert_eq!(
        site_potential::gradient(&cancelled, &b, 3, &p, &few, Kernel::Point, &WEIGHTS)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        site_potential::potentials(&cancelled, &b, &p, &few, Kernel::Point)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        site_potential::weighted_matrix(&cancelled, &b, &few, Kernel::Point, &WEIGHTS)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}

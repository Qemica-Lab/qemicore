//! Two-electron London (GIAO) derivative integrals and the GIAO Fock
//! derivative against PySCF, and against identities that share none of
//! their arithmetic.
//!
//! * **PySCF 2.13 (libcint)**, generated once (`fixtures/LONDON.md`): the
//!   dense tensor `Q_k = −int2e_ig1` through two non-symmetric four-index
//!   weightings per component, and `J^B`, `K^B` of a fixed symmetric density
//!   element by element, for water in STO-3G and in a small `spd` basis,
//!   Cartesian and pure. The script checks its dense contraction against
//!   PySCF's own GIAO-NMR builder before writing.
//! * **Translation**: moving the molecule by `t` changes `Q` by exactly
//!   `½ [(A − B) × t] (μν|λσ)`, the engine's ordinary repulsion integrals.
//! * **Symmetry**: `Q` antisymmetric in its first pair and symmetric in its
//!   second, from independent quartet evaluations.
//! * The direct contraction equals the dense one; determinism at one and
//!   three threads, bit for bit; refusals.

// Generated numbers; formatting would only add lines.
#[rustfmt::skip]
#[allow(clippy::unreadable_literal)]
#[path = "fixtures/london_pyscf.rs"]
mod fixture;

use qemicore_basis::{BasisSet, Shell};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_ints::magnetic;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Screening, eri_index};
use qemicore_mol::Point;
use qemicore_tensor::dense::Matrix;

fn basis(spec: &fixture::System, shift: [f64; 3]) -> BasisSet {
    let shells = spec
        .shells
        .iter()
        .map(|s| {
            let p = spec.atoms[s.atom].1;
            let centre = Point::bohr(p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]);
            let build = if spec.pure {
                Shell::new_pure
            } else {
                Shell::new
            };
            build(s.l, s.exponents.to_vec(), s.coefficients, centre, s.atom).unwrap()
        })
        .collect();
    BasisSet {
        shells,
        name: "london fixture".into(),
    }
}

fn density(n: usize) -> Matrix<f64> {
    let mut d = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let (fi, fj) = (i as f64, j as f64);
            d.set(
                i,
                j,
                0.2 * (0.5 + 0.37 * (fi + fj)).cos() + 0.05 * (0.11 * fi * fj).sin(),
            );
        }
    }
    d
}

fn probes(n: usize, q: &[f64]) -> [f64; 2] {
    let mut acc = [0.0; 2];
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                for l in 0..n {
                    let [fi, fj, fk, fl] = [i, j, k, l].map(|v| v as f64);
                    let v = q[eri_index(n, i, j, k, l)];
                    acc[0] += (1.0 + 0.7 * fi + 1.9 * fj - 0.4 * fk + 0.3 * fl).sin() * v;
                    acc[1] += (0.3 + 1.1 * fi - 0.6 * fj + 0.8 * fk - 1.3 * fl).cos() * v;
                }
            }
        }
    }
    acc
}

fn agrees_with_pyscf(spec: &fixture::System) {
    let ctx = Ctx::new();
    let basis = basis(spec, [0.0; 3]);
    let n = basis.n_functions();
    let q = magnetic::london_repulsion(&ctx, &basis).unwrap();
    let mut worst = 0.0_f64;
    for (axis, reference) in spec.probes.iter().enumerate() {
        let got = probes(n, &q[axis]);
        for (g, r) in got.iter().zip(reference) {
            let d = (g - r).abs() / r.abs().max(1.0);
            worst = worst.max(d);
            assert!(d < 1e-11, "axis {axis} probe: {g} vs PySCF {r}");
        }
    }
    let d = density(n);
    let fock = magnetic::london_fock(&ctx, &basis, &[&d]).unwrap();
    for axis in 0..3 {
        for (name, ours, reference) in [
            ("J^B", &fock[0].coulomb[axis], spec.coulomb[axis]),
            ("K^B", &fock[0].exchange[axis], spec.exchange[axis]),
        ] {
            for i in 0..n {
                for j in 0..n {
                    let e = (ours.get(i, j) - reference[i * n + j]).abs();
                    worst = worst.max(e);
                    assert!(
                        e < 1e-11,
                        "{name}_{axis}[{i},{j}]: {} vs PySCF {}",
                        ours.get(i, j),
                        reference[i * n + j]
                    );
                }
            }
        }
    }
    eprintln!("largest deviation from PySCF: {worst:.1e}");
}

#[test]
fn water_sto3g_matches_pyscf() {
    agrees_with_pyscf(&fixture::WATER_STO3G);
}

#[test]
fn cartesian_spd_matches_pyscf() {
    agrees_with_pyscf(&fixture::WATER_SPD_CARTESIAN);
}

#[test]
fn pure_spd_matches_pyscf() {
    agrees_with_pyscf(&fixture::WATER_SPD_PURE);
}

#[test]
fn translation_adds_the_centre_separation_times_the_repulsion_integrals() {
    let ctx = Ctx::new();
    let spec = &fixture::WATER_SPD_PURE;
    let t = [0.37, -1.21, 0.64];
    let (a, b) = (basis(spec, [0.0; 3]), basis(spec, t));
    let n = a.n_functions();
    let (qa, qb) = (
        magnetic::london_repulsion(&ctx, &a).unwrap(),
        magnetic::london_repulsion(&ctx, &b).unwrap(),
    );
    let eri = MdEngine
        .eri_dense(&ctx, &a, Screening { threshold: 0.0 }, Derivative::Value)
        .unwrap();
    // The centre of every basis function.
    let centres: Vec<[f64; 3]> = a
        .shells
        .iter()
        .flat_map(|s| {
            let c = [s.center.x, s.center.y, s.center.z];
            std::iter::repeat_n(c, s.size())
        })
        .collect();
    let mut worst = 0.0_f64;
    for (k, (l, m)) in [(1, 2), (2, 0), (0, 1)].into_iter().enumerate() {
        for mu in 0..n {
            for nu in 0..n {
                let ab: [f64; 3] = std::array::from_fn(|d| centres[mu][d] - centres[nu][d]);
                let cross = 0.5 * (ab[l] * t[m] - ab[m] * t[l]);
                for lam in 0..n {
                    for sig in 0..n {
                        let idx = eri_index(n, mu, nu, lam, sig);
                        let e = (qb[k][idx] - qa[k][idx] - cross * eri[idx]).abs();
                        worst = worst.max(e);
                    }
                }
            }
        }
    }
    assert!(worst < 1e-12, "translation identity off by {worst:.1e}");
}

#[test]
fn first_pair_antisymmetric_second_pair_symmetric() {
    let ctx = Ctx::new();
    let basis = basis(&fixture::WATER_SPD_CARTESIAN, [0.0; 3]);
    let n = basis.n_functions();
    let q = magnetic::london_repulsion(&ctx, &basis).unwrap();
    for axis in &q {
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    for l in 0..n {
                        let v = axis[eri_index(n, i, j, k, l)];
                        assert!((v + axis[eri_index(n, j, i, k, l)]).abs() < 1e-13);
                        assert!((v - axis[eri_index(n, i, j, l, k)]).abs() < 1e-13);
                    }
                }
            }
        }
    }
}

#[test]
fn direct_contraction_equals_the_dense_one() {
    let ctx = Ctx::new();
    let basis = basis(&fixture::WATER_SPD_PURE, [0.0; 3]);
    let n = basis.n_functions();
    let q = magnetic::london_repulsion(&ctx, &basis).unwrap();
    let d = density(n);
    let fock = magnetic::london_fock(&ctx, &basis, &[&d, &d]).unwrap();
    assert_eq!(fock[0], fock[1]);
    for (axis, qk) in q.iter().enumerate() {
        for mu in 0..n {
            for nu in 0..n {
                let mut j = 0.0;
                let (mut x, mut xt) = (0.0, 0.0);
                for a in 0..n {
                    for b in 0..n {
                        j += qk[eri_index(n, mu, nu, a, b)] * d.get(a, b);
                        x += qk[eri_index(n, mu, a, b, nu)] * d.get(a, b);
                        xt += qk[eri_index(n, nu, a, b, mu)] * d.get(a, b);
                    }
                }
                assert!((fock[0].coulomb[axis].get(mu, nu) - j).abs() < 1e-12);
                assert!((fock[0].exchange[axis].get(mu, nu) - (x - xt)).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn results_are_the_same_bits_on_any_number_of_threads() {
    let basis = basis(&fixture::WATER_SPD_PURE, [0.0; 3]);
    let d = density(basis.n_functions());
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let fock = magnetic::london_fock(&ctx, &basis, &[&d]).unwrap();
                let dense = magnetic::london_repulsion(&ctx, &basis).unwrap();
                let mut bits: Vec<u64> = fock[0]
                    .coulomb
                    .iter()
                    .chain(&fock[0].exchange)
                    .flat_map(|m| m.as_slice().iter().map(|v| v.to_bits()).collect::<Vec<_>>())
                    .collect();
                bits.extend(dense.iter().flatten().map(|v| v.to_bits()));
                bits
            })
    };
    assert_eq!(run(1), run(3));
}

#[test]
fn refusals() {
    let ctx = Ctx::new();
    let basis = basis(&fixture::WATER_STO3G, [0.0; 3]);
    let n = basis.n_functions();
    let mut skew = density(n);
    skew.set(0, 1, skew.get(0, 1) + 1e-6);
    assert!(matches!(
        magnetic::london_fock(&ctx, &basis, &[&skew]),
        Err(QError::InvalidInput { .. })
    ));
    let small = Matrix::zeros(n - 1, n - 1);
    assert!(matches!(
        magnetic::london_fock(&ctx, &basis, &[&small]),
        Err(QError::InvalidInput { .. })
    ));
    let tight = Ctx::new().with_memory_limit(64);
    assert!(matches!(
        magnetic::london_fock(&tight, &basis, &[&density(n)]),
        Err(QError::MemoryExceeded { .. })
    ));
    let big = BasisSet {
        shells: (0..11)
            .map(|i| {
                Shell::new(1, vec![1.0], &[1.0], Point::bohr(f64::from(i), 0.0, 0.0), 0).unwrap()
            })
            .collect(),
        name: "33 functions".into(),
    };
    assert!(matches!(
        magnetic::london_repulsion(&ctx, &big),
        Err(QError::Unsupported { .. })
    ));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        magnetic::london_fock(&cancelled, &basis, &[&density(n)]),
        Err(QError::Cancelled { .. })
    ));
}

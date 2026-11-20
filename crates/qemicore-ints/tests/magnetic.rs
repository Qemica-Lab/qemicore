//! Magnetic, hyperfine and spin–orbit one-electron operators against PySCF,
//! and against identities that share none of their arithmetic.
//!
//! * **PySCF 2.13 (libcint)**, generated once (`fixtures/MAGNETIC.md`):
//!   element by element for water in STO-3G and for an `spd` basis on the
//!   same rotated water, and through two fixed non-symmetric weightings of
//!   every matrix of all three systems (STO-3G, Cartesian `spd`, pure `spd`).
//!   Each PySCF integral was mapped onto this crate's definition and the
//!   mapping checked against direct grid quadrature before it was written.
//! * **Symmetry**: the momentum-type operators are antisymmetric and the
//!   multiplicative ones symmetric, from evaluations of `(μ, ν)` and `(ν, μ)`
//!   that never see each other; the London `h^B` and diamagnetic operators
//!   only as a whole.
//! * **Poisson**: the spin-dipolar operator is traceless, which holds the
//!   site Hessian of `1/r_C` and the Fermi-contact matrix (AO values) to
//!   `tr G = −4π F`.
//! * **Origins**: `L_{O′} = L_O + (O − O′) × D`; `S^B` is the engine's own
//!   dipole matrix crossed with the centre separation.
//! * **Determinism** at one and three threads, bit for bit.

// Generated numbers, one matrix per line; formatting it would only add lines.
#[rustfmt::skip]
#[allow(clippy::unreadable_literal)]
#[path = "fixtures/magnetic_pyscf.rs"]
mod fixture;

use std::collections::BTreeMap;

use qemicore_basis::{BasisSet, Shell};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_ints::magnetic::{self, Gauge};
use qemicore_ints::relativistic::soc;
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;

fn system(spec: &fixture::System) -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        spec.atoms
            .iter()
            .map(|(sym, p)| Atom::new(sym, Point::bohr(p[0], p[1], p[2])).unwrap())
            .collect(),
        0,
        1,
    )
    .unwrap();
    let shells = spec
        .shells
        .iter()
        .map(|s| {
            let p = spec.atoms[s.atom].1;
            let centre = Point::bohr(p[0], p[1], p[2]);
            let build = if spec.pure {
                Shell::new_pure
            } else {
                Shell::new
            };
            build(s.l, s.exponents.to_vec(), s.coefficients, centre, s.atom).unwrap()
        })
        .collect();
    (
        mol,
        BasisSet {
            shells,
            name: "magnetic fixture".into(),
        },
    )
}

fn nuclei(mol: &Molecule) -> Vec<[f64; 3]> {
    mol.atoms
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect()
}

/// Every operator of the fixture, under the fixture's keys.
fn operators(mol: &Molecule, basis: &BasisSet) -> BTreeMap<String, Matrix<f64>> {
    let ctx = Ctx::new();
    let mut out = BTreeMap::new();
    let xyz = ["x", "y", "z"];
    let put3 = |out: &mut BTreeMap<_, _>, name: &str, ms: [Matrix<f64>; 3]| {
        for (a, m) in xyz.iter().zip(ms) {
            out.insert(format!("{name}.{a}"), m);
        }
    };
    let overlap = MdEngine::new()
        .one_electron(
            &ctx,
            mol,
            basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .unwrap();
    out.insert("overlap".into(), overlap);
    put3(&mut out, "nabla", magnetic::nabla(&ctx, basis).unwrap());
    put3(
        &mut out,
        "angular",
        magnetic::angular_momentum(&ctx, basis, fixture::ORIGIN).unwrap(),
    );
    put3(
        &mut out,
        "soc",
        soc::breit_pauli_one_electron(&ctx, mol, basis).unwrap(),
    );
    put3(
        &mut out,
        "london_overlap",
        magnetic::london_overlap(&ctx, basis).unwrap(),
    );
    put3(
        &mut out,
        "london_h",
        magnetic::london_core_hamiltonian(&ctx, mol, basis).unwrap(),
    );
    for (c, nucleus) in nuclei(mol).into_iter().enumerate() {
        out.insert(
            format!("fc.{c}"),
            magnetic::fermi_contact(&ctx, basis, nucleus).unwrap(),
        );
        for (p, m) in magnetic::spin_dipolar(&ctx, basis, nucleus)
            .unwrap()
            .into_iter()
            .enumerate()
        {
            out.insert(format!("sd.{c}.{p}"), m);
        }
        put3(
            &mut out,
            &format!("pso.{c}"),
            magnetic::paramagnetic_spin_orbit(&ctx, basis, nucleus).unwrap(),
        );
        for (gauge, name) in [
            (Gauge::Common(fixture::ORIGIN), "dia_common"),
            (Gauge::London, "dia_london"),
        ] {
            for (q, m) in magnetic::diamagnetic_shielding(&ctx, basis, nucleus, gauge)
                .unwrap()
                .into_iter()
                .enumerate()
            {
                out.insert(format!("{name}.{c}.{q}"), m);
            }
        }
    }
    out
}

fn probes(m: &Matrix<f64>) -> [f64; 2] {
    let mut acc = [0.0; 2];
    for i in 0..m.rows() {
        for j in 0..m.cols() {
            let (fi, fj) = (i as f64, j as f64);
            acc[0] += (1.0 + 0.7 * fi + 1.9 * fj).sin() * m.get(i, j);
            acc[1] += (0.3 + 1.1 * fi - 0.6 * fj).cos() * m.get(i, j);
        }
    }
    acc
}

fn agrees_with_pyscf(spec: &fixture::System) {
    let (mol, basis) = system(spec);
    let ours = operators(&mol, &basis);
    assert_eq!(ours.len(), spec.probes.len(), "one matrix per fixture key");
    let n = basis.n_functions();
    let mut worst = 0.0_f64;
    for (key, reference) in spec.full {
        let m = &ours[*key];
        assert_eq!(reference.len(), n * n, "{key}");
        for i in 0..n {
            for j in 0..n {
                let d = (m.get(i, j) - reference[i * n + j]).abs();
                worst = worst.max(d);
                assert!(
                    d < 1e-11,
                    "{key}[{i},{j}]: {} vs PySCF {}",
                    m.get(i, j),
                    reference[i * n + j]
                );
            }
        }
    }
    for (key, reference) in spec.probes {
        let got = probes(&ours[*key]);
        for (g, r) in got.iter().zip(reference) {
            let d = (g - r).abs();
            worst = worst.max(d / r.abs().max(1.0));
            assert!(
                d < 1e-11 * r.abs().max(1.0),
                "{key} probe: {g} vs PySCF {r}"
            );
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

fn max_sum(a: &Matrix<f64>, b: &Matrix<f64>, sign: f64) -> f64 {
    let mut worst = 0.0_f64;
    for i in 0..a.rows() {
        for j in 0..a.cols() {
            worst = worst.max((a.get(i, j) + sign * b.get(j, i)).abs());
        }
    }
    worst
}

#[test]
fn momentum_operators_are_antisymmetric_and_multiplicative_ones_symmetric() {
    for spec in [&fixture::WATER_SPD_CARTESIAN, &fixture::WATER_SPD_PURE] {
        let (mol, basis) = system(spec);
        for (key, m) in operators(&mol, &basis) {
            let family = key.split('.').next().unwrap();
            let antisymmetric = matches!(
                family,
                "nabla" | "angular" | "pso" | "soc" | "london_overlap" | "london_h"
            );
            let sign = if antisymmetric { 1.0 } else { -1.0 };
            let worst = max_sum(&m, &m, sign);
            assert!(
                worst < 1e-12 * m.max_abs().max(1.0),
                "{key}: (anti)symmetry off by {worst:e}"
            );
        }
    }
}

#[test]
fn spin_dipolar_is_traceless_by_poisson() {
    let ctx = Ctx::new();
    for spec in [&fixture::WATER_SPD_CARTESIAN, &fixture::WATER_SPD_PURE] {
        let (mol, basis) = system(spec);
        // At each nucleus, and at a point that is not one.
        let mut sites = nuclei(&mol);
        sites.push([0.4, 0.1, -0.3]);
        for site in sites {
            let t = magnetic::spin_dipolar(&ctx, &basis, site).unwrap();
            let f = magnetic::fermi_contact(&ctx, &basis, site).unwrap();
            let n = basis.n_functions();
            for i in 0..n {
                for j in 0..n {
                    let trace = t[0].get(i, j) + t[1].get(i, j) + t[2].get(i, j);
                    // The contact part restored is −4π F: the scale to beat.
                    let scale = 4.0 * std::f64::consts::PI * f.get(i, j).abs();
                    assert!(trace.abs() < 1e-11 * scale.max(1.0), "{trace:e}");
                }
            }
        }
    }
}

#[test]
fn fermi_contact_is_the_product_of_basis_values() {
    let ctx = Ctx::new();
    let (_, basis) = system(&fixture::WATER_SPD_PURE);
    let point = [0.2, -0.5, 0.9];
    let values = magnetic::values_at(&ctx, &basis, point).unwrap();
    let f = magnetic::fermi_contact(&ctx, &basis, point).unwrap();
    for (i, a) in values.iter().enumerate() {
        for (j, b) in values.iter().enumerate() {
            assert_eq!(f.get(i, j).to_bits(), (a * b).to_bits());
        }
    }
}

#[test]
fn angular_momentum_moves_with_its_origin() {
    let ctx = Ctx::new();
    for spec in [&fixture::WATER_SPD_CARTESIAN, &fixture::WATER_SPD_PURE] {
        let (_, basis) = system(spec);
        let (o, o2) = ([0.3, -0.4, 0.5], [-1.1, 0.7, 2.0]);
        let d = magnetic::nabla(&ctx, &basis).unwrap();
        let l = magnetic::angular_momentum(&ctx, &basis, o).unwrap();
        let l2 = magnetic::angular_momentum(&ctx, &basis, o2).unwrap();
        let s: [f64; 3] = std::array::from_fn(|k| o[k] - o2[k]);
        let n = basis.n_functions();
        for (k, (a, b)) in [(1, 2), (2, 0), (0, 1)].into_iter().enumerate() {
            for i in 0..n {
                for j in 0..n {
                    let moved = l[k].get(i, j) + s[a] * d[b].get(i, j) - s[b] * d[a].get(i, j);
                    assert!((moved - l2[k].get(i, j)).abs() < 1e-12, "L_{k}[{i},{j}]");
                }
            }
        }
    }
}

#[test]
fn london_overlap_is_the_dipole_crossed_with_the_centre_separation() {
    let ctx = Ctx::new();
    let (mol, basis) = system(&fixture::WATER_SPD_PURE);
    let r: Vec<_> = Axis::ALL
        .iter()
        .map(|&axis| {
            MdEngine::new()
                .one_electron(
                    &ctx,
                    &mol,
                    &basis,
                    OneElectronOperator::Dipole(axis),
                    Derivative::Value,
                )
                .unwrap()
        })
        .collect();
    let sb = magnetic::london_overlap(&ctx, &basis).unwrap();
    let centres: Vec<[f64; 3]> = basis
        .shells
        .iter()
        .flat_map(|s| std::iter::repeat_n([s.center.x, s.center.y, s.center.z], s.size()))
        .collect();
    for (k, (a, b)) in [(1, 2), (2, 0), (0, 1)].into_iter().enumerate() {
        for (i, ci) in centres.iter().enumerate() {
            for (j, cj) in centres.iter().enumerate() {
                let ab = |d: usize| ci[d] - cj[d];
                let want = 0.5 * (ab(a) * r[b].get(i, j) - ab(b) * r[a].get(i, j));
                assert!((sb[k].get(i, j) - want).abs() < 1e-13);
            }
        }
    }
}

#[test]
fn results_are_the_same_bits_on_any_number_of_threads() {
    let (mol, basis) = system(&fixture::WATER_SPD_PURE);
    let nucleus = nuclei(&mol)[1];
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let mut all = magnetic::london_core_hamiltonian(&ctx, &mol, &basis)
                    .unwrap()
                    .to_vec();
                all.extend(
                    magnetic::diamagnetic_shielding(&ctx, &basis, nucleus, Gauge::London).unwrap(),
                );
                all.extend(soc::breit_pauli_one_electron(&ctx, &mol, &basis).unwrap());
                all.iter()
                    .flat_map(|m| m.as_slice().iter().map(|v| v.to_bits()).collect::<Vec<_>>())
                    .collect::<Vec<u64>>()
            })
    };
    assert_eq!(run(1), run(3));
}

#[test]
fn refusals() {
    let ctx = Ctx::new();
    let (mol, basis) = system(&fixture::WATER_STO3G);
    let bad = [f64::NAN, 0.0, 0.0];
    assert!(matches!(
        magnetic::angular_momentum(&ctx, &basis, bad),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        magnetic::spin_dipolar(&ctx, &basis, [0.0, f64::INFINITY, 0.0]),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        magnetic::diamagnetic_shielding(&ctx, &basis, [0.0; 3], Gauge::Common(bad)),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        magnetic::paramagnetic_spin_orbit_sum(&ctx, &basis, &[(f64::NAN, [0.0; 3])]),
        Err(QError::InvalidInput { .. })
    ));
    let tight = Ctx::new().with_memory_limit(64);
    assert!(matches!(
        magnetic::london_core_hamiltonian(&tight, &mol, &basis),
        Err(QError::MemoryExceeded { .. })
    ));
    let high = BasisSet {
        shells: vec![Shell::new(7, vec![1.0], &[1.0], Point::bohr(0.0, 0.0, 0.0), 0).unwrap()],
        name: "l = 7".into(),
    };
    assert!(matches!(
        magnetic::nabla(&ctx, &high),
        Err(QError::Unsupported { .. })
    ));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        magnetic::london_overlap(&cancelled, &basis),
        Err(QError::Cancelled { .. })
    ));
}

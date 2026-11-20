//! Unit tests of the pair-density model's internals: the angular
//! decomposition against the engine's own integrals (which are exactly
//! cylindrical about a bond, whatever the d convention), and the s/p case
//! against the formulas of the version-2 model.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::ScfSettings;
use qemicore_scf::driver::prepare;
use qemicore_tensor::dense::Matrix;

use super::*;

/// A molecule in no special orientation: formaldehyde-like, with a second-row
/// atom so that every basis has d shells on it, turned about two axes.
fn skew(symbols: &[&str]) -> Molecule {
    let places = [
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 2.6),
        (1.768, 0.3, -1.096),
        (-1.768, -0.2, -1.096),
    ];
    let (c, s) = (0.6_f64.cos(), 0.6_f64.sin());
    let (c2, s2) = (1.1_f64.cos(), 1.1_f64.sin());
    let atoms = symbols
        .iter()
        .zip(places)
        .map(|(symbol, (x, y, z))| {
            let (x, y) = (c * x - s * y, s * x + c * y);
            let (y, z) = (c2 * y - s2 * z, s2 * y + c2 * z);
            Atom::new(symbol, Point::bohr(x, y, z)).unwrap()
        })
        .collect();
    Molecule::new(atoms, 0, 1).unwrap()
}

/// The inverse of a small symmetric positive-definite matrix.
fn inverse(m: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for col in 0..n {
        let mut a = m.to_vec();
        let mut b = vec![0.0; n];
        b[col] = 1.0;
        solve_spd(&mut a, &mut b, n).unwrap();
        for row in 0..n {
            out[row * n + col] = b[row];
        }
    }
    out
}

/// `S_A⁻¹ M S_B⁻¹` atom block by atom block: a matrix of integrals made to
/// transform as a density does.
fn raised(g: &Geometry, overlap: &Matrix<f64>, m: &Matrix<f64>) -> Matrix<f64> {
    let inverses: Vec<Vec<f64>> = g
        .sites
        .iter()
        .map(|s| {
            let n = s.functions;
            let mut block = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    block[i * n + j] = overlap.get(s.first + i, s.first + j);
                }
            }
            inverse(&block, n)
        })
        .collect();
    let mut out = Matrix::zeros(g.functions, g.functions);
    for (a, sa) in g.sites.iter().enumerate() {
        for (b, sb) in g.sites.iter().enumerate() {
            for i in 0..sa.functions {
                for j in 0..sb.functions {
                    let mut acc = 0.0;
                    for k in 0..sa.functions {
                        for l in 0..sb.functions {
                            acc += inverses[a][i * sa.functions + k]
                                * m.get(sa.first + k, sb.first + l)
                                * inverses[b][l * sb.functions + j];
                        }
                    }
                    out.set(sa.first + i, sb.first + j, acc);
                }
            }
        }
    }
    out
}

fn prepared_for(mol: &Molecule, basis: &str) -> (BasisSet, Geometry, Matrix<f64>, Matrix<f64>) {
    let ctx = Ctx::new();
    let basis = BasisSet::build(basis, mol).unwrap();
    let engine = MdEngine::new();
    let n_occ = mol.n_occupied_closed_shell().unwrap();
    let prep = prepare(&ctx, mol, &basis, &engine, ScfSettings::default(), n_occ).unwrap();
    let g = Geometry::new(&Radial::default(), &basis, mol);
    (basis, g, prep.overlap, prep.h_core)
}

/// The overlap between two atoms is exactly cylindrical about their axis:
/// its components rebuild it, in Cartesian-d and pure-d bases alike.
#[test]
fn a_two_centre_block_is_its_cylindrical_components() {
    let mol = skew(&["Si", "O", "H", "H"]);
    for basis in ["6-31G", "6-31G*", "cc-pVDZ", "def2-SVP"] {
        let (_, g, overlap, _) = prepared_for(&mol, basis);
        let x = raised(&g, &overlap, &overlap);
        let (_, pairs) = g.components(&x);
        let mut rebuilt = Matrix::zeros(g.functions, g.functions);
        let mut k = 0;
        for block in g.off_blocks() {
            let (p, q) = (
                &g.sites[block.a].parts[block.p],
                &g.sites[block.b].parts[block.q],
            );
            let mut values = vec![0.0; (2 * p.lam + 1) * (2 * q.lam + 1)];
            for axial in g.axials(block.a, block.b, p.lam, q.lam) {
                for (v, t) in values.iter_mut().zip(&axial) {
                    *v += pairs[k] * t;
                }
                k += 1;
            }
            g.deposit(&mut rebuilt, p, q, &values, true);
        }
        assert_eq!(k, pairs.len());
        let mut worst = 0.0_f64;
        let mut largest = 0.0_f64;
        for (a, sa) in g.sites.iter().enumerate() {
            for (b, sb) in g.sites.iter().enumerate() {
                if a == b {
                    continue;
                }
                for i in 0..sa.functions {
                    for j in 0..sb.functions {
                        let (r, c) = (sa.first + i, sb.first + j);
                        worst = worst.max((rebuilt.get(r, c) - x.get(r, c)).abs());
                        largest = largest.max(x.get(r, c).abs());
                    }
                }
            }
        }
        assert!(largest > 0.1, "{basis}");
        assert!(worst < 1e-10, "{basis}: {worst:e}");
    }
}

/// On one atom of a diatomic, the core Hamiltonian is a spherical part
/// (kinetic energy and the atom's own nucleus) and what the other nucleus
/// induces: the unit matrix and the `L > 0` tensors of the model span it.
#[test]
fn what_a_neighbour_induces_on_an_atom_is_spanned_by_the_coupled_tensors() {
    let (c, s) = (0.7_f64.cos(), 0.7_f64.sin());
    let mol = Molecule::new(
        vec![
            Atom::new("P", Point::bohr(0.1, -0.2, 0.3)).unwrap(),
            Atom::new(
                "N",
                Point::bohr(0.1 + 2.8 * s * 0.6, -0.2 + 2.8 * s * 0.8, 0.3 + 2.8 * c),
            )
            .unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    for basis in ["6-31G", "6-31G*", "cc-pVDZ"] {
        let (_, g, overlap, h_core) = prepared_for(&mol, basis);
        let x = raised(&g, &overlap, &h_core);
        let at = |i: usize, j: usize| x.get(i, j);
        let mut checked = 0;
        for (ai, a) in g.sites.iter().enumerate() {
            for (i, p) in a.parts.iter().enumerate() {
                for q in &a.parts[i..] {
                    let block = g.block(&at, p, p.offset, q, q.offset);
                    let n2 = 2 * q.lam + 1;
                    let mut rest = block.clone();
                    if p.lam == q.lam {
                        let mean = (0..n2).fold(0.0, |acc, d| acc + block[d * n2 + d]) / n2 as f64;
                        for d in 0..n2 {
                            rest[d * n2 + d] -= mean;
                        }
                    }
                    for (_, tensors) in g.induced(ai, p.lam, q.lam) {
                        let t = &tensors[0];
                        let dot = |x: &[f64], y: &[f64]| {
                            x.iter().zip(y).fold(0.0, |acc, (a, b)| acc + a * b)
                        };
                        let c = dot(t, &block) / dot(t, t);
                        for (r, v) in rest.iter_mut().zip(t) {
                            *r -= c * v;
                        }
                    }
                    let residual = rest.iter().fold(0.0_f64, |w, v| w.max(v.abs()));
                    let size = block.iter().fold(0.0_f64, |w, v| w.max(v.abs()));
                    assert!(
                        residual < 1e-9 * size.max(1.0),
                        "{basis}: {residual:e} of {size:e}"
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 10, "{basis}");
    }
}

/// For an s/p basis the decomposition is the version-2 model's: between
/// atoms `ss`, `sp`/`ps`, `σ = eᵀMe` and `π = (tr M − σ)/2`; on an atom the
/// s–s element, the s–p vector along each neighbour, the p–p trace over
/// three and `e eᵀ − 1/3`.
#[test]
#[allow(
    clippy::too_many_lines,
    clippy::needless_range_loop,
    reason = "the version-2 formulas, written out beside the general ones, atom index by atom index"
)]
fn an_sp_basis_gives_the_version_two_components() {
    let mol = skew(&["C", "O", "H", "H"]);
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    let g = Geometry::new(&Radial::default(), &basis, &mol);
    let n = g.functions;
    // A fixed symmetric matrix with nothing special about it.
    let mut m = Matrix::zeros(n, n);
    let mut state = 12345_u64;
    for i in 0..n {
        for j in i..n {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let v = (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5;
            m.set(i, j, v);
            m.set(j, i, v);
        }
    }
    let d = |i: usize, j: usize| m.get(i, j);
    // The version-2 view of the basis: shells (index on atom, l, offset).
    let offsets = basis.shell_offsets();
    let mut shells: Vec<Vec<(usize, u32, usize)>> = vec![Vec::new(); mol.atoms.len()];
    for (index, shell) in basis.shells.iter().enumerate() {
        assert!(shell.l <= 1);
        let k = shells[shell.atom].len();
        shells[shell.atom].push((k, shell.l, offsets[index]));
    }
    let position = |a: usize| {
        let p = mol.atoms[a].position;
        [p.x, p.y, p.z]
    };
    let unit = |a: usize, b: usize| {
        let (pa, pb) = (position(a), position(b));
        let v = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / r, v[1] / r, v[2] / r]
    };
    // Between atoms, in the version-2 order.
    let mut old = Vec::new();
    for a in 0..mol.atoms.len() {
        for b in a + 1..mol.atoms.len() {
            for &(ka, la, oa) in &shells[a] {
                for &(kb, lb, ob) in &shells[b] {
                    let swap = (mol.atoms[b].z, kb) < (mol.atoms[a].z, ka);
                    let (first, second) = if swap { (b, a) } else { (a, b) };
                    let (l1, o1, l2, o2) = if swap {
                        (lb, ob, la, oa)
                    } else {
                        (la, oa, lb, ob)
                    };
                    let e = unit(first, second);
                    match (l1, l2) {
                        (0, 0) => old.push(d(o1, o2)),
                        (0, 1) => old.push((0..3).fold(0.0, |acc, i| acc + d(o1, o2 + i) * e[i])),
                        (1, 0) => old.push((0..3).fold(0.0, |acc, i| acc + d(o1 + i, o2) * e[i])),
                        _ => {
                            let mut sigma = 0.0;
                            let mut trace = 0.0;
                            for i in 0..3 {
                                trace += d(o1 + i, o2 + i);
                                for j in 0..3 {
                                    sigma += e[i] * d(o1 + i, o2 + j) * e[j];
                                }
                            }
                            old.push(sigma);
                            old.push(0.5 * (trace - sigma));
                        }
                    }
                }
            }
        }
    }
    let (atoms, pairs) = g.components(&m);
    assert_eq!(pairs.len(), old.len());
    for (new, old) in pairs.iter().zip(&old) {
        assert!((new - old).abs() < 1e-13, "{new} {old}");
    }
    // On an atom: the version-2 observations, summed into what the normal
    // equations take from them.
    let built = design(&g, (&atoms, &pairs), None);
    let mut found = built.batches.iter();
    let delta_ij = |i: usize, j: usize| if i == j { 1.0 } else { 0.0 };
    for a in 0..mol.atoms.len() {
        let others: Vec<[f64; 3]> = (0..mol.atoms.len())
            .filter(|b| *b != a)
            .map(|b| unit(a, b))
            .collect();
        for (x, &(_, la, oa)) in shells[a].iter().enumerate() {
            for &(_, lb, ob) in &shells[a][x..] {
                match (la, lb) {
                    (0, 0) => {
                        let (key, batch) = found.next().unwrap();
                        assert!(key.ends_with(":L0"), "{key}");
                        assert!((batch.constant.unwrap()[0] - d(oa, ob)).abs() < 1e-13);
                    }
                    (0, 1) | (1, 0) => {
                        let (key, batch) = found.next().unwrap();
                        assert!(key.ends_with(":L1"), "{key}");
                        let target = |i: usize| {
                            if la == 0 {
                                d(oa, ob + i)
                            } else {
                                d(oa + i, ob)
                            }
                        };
                        for (t, e) in others.iter().enumerate() {
                            let rhs = (0..3).fold(0.0, |acc, i| acc + e[i] * target(i));
                            assert!((batch.rhs[0][t] - rhs).abs() < 1e-13);
                            for (u, f) in others.iter().enumerate() {
                                let gram = (0..3).fold(0.0, |acc, i| acc + e[i] * f[i]);
                                assert!((batch.gram[t * others.len() + u] - gram).abs() < 1e-13);
                            }
                        }
                    }
                    _ => {
                        let sym =
                            |i: usize, j: usize| 0.5 * (d(oa + i, ob + j) + d(oa + j, ob + i));
                        let trace = (sym(0, 0) + sym(1, 1) + sym(2, 2)) / 3.0;
                        let (key, batch) = found.next().unwrap();
                        assert!(key.ends_with(":L0"), "{key}");
                        assert!((batch.constant.unwrap()[0] - trace).abs() < 1e-13);
                        let (key, batch) = found.next().unwrap();
                        assert!(key.ends_with(":L2"), "{key}");
                        let q =
                            |e: &[f64; 3], i: usize, j: usize| e[i] * e[j] - delta_ij(i, j) / 3.0;
                        for (t, e) in others.iter().enumerate() {
                            let mut rhs = 0.0;
                            for i in 0..3 {
                                for j in 0..3 {
                                    rhs += q(e, i, j) * (sym(i, j) - trace * delta_ij(i, j));
                                }
                            }
                            assert!((batch.rhs[0][t] - rhs).abs() < 1e-13);
                            for (u, f) in others.iter().enumerate() {
                                let mut gram = 0.0;
                                for i in 0..3 {
                                    for j in 0..3 {
                                        gram += q(e, i, j) * q(f, i, j);
                                    }
                                }
                                assert!((batch.gram[t * others.len() + u] - gram).abs() < 1e-13);
                            }
                        }
                    }
                }
            }
        }
    }
    // What is left of the design is the blocks between atoms.
    assert!(found.all(|(key, _)| key.starts_with("off:")));
}

/// The fit is one fixed sequence of serial operations: the same records
/// give the same weights, and a solve agrees with its definition.
#[test]
fn the_solve_is_the_ridge_solution() {
    let n = 5;
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] =
                1.0 / (1.0 + (i as f64 - j as f64).abs()) + if i == j { 1.0 } else { 0.0 };
        }
    }
    let b: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
    let (mut l, mut x) = (a.clone(), b.clone());
    solve_spd(&mut l, &mut x, n).unwrap();
    for i in 0..n {
        let got = (0..n).fold(0.0, |acc, j| acc + a[i * n + j] * x[j]);
        assert!((got - b[i]).abs() < 1e-13);
    }
    let mut bad = vec![1.0, 2.0, 2.0, 1.0];
    assert!(solve_spd(&mut bad, &mut [1.0, 1.0], 2).is_err());
}

#[test]
fn a_class_is_a_charge_and_a_multiplicity() {
    assert_eq!(Class::of(0, 1), Some(Class::Neutral));
    assert_eq!(Class::of(-1, 1), Some(Class::Ion));
    assert_eq!(Class::of(2, 1), Some(Class::Ion));
    assert_eq!(Class::of(0, 3), Some(Class::Open));
    assert_eq!(Class::of(1, 2), None);
}

/// The acceptance rule: no failure, no case above SAD, a lower mean.
#[test]
fn a_class_is_admitted_only_when_never_worse_and_better_on_average() {
    let case = |class: Class, sad: u32, own: Option<u32>, shift: f64| Comparison {
        id: "x".into(),
        class,
        held_out: "geometry".into(),
        energy: -1.0,
        starts: vec![
            Start {
                guess: "sad".into(),
                iterations: Some(sad),
                error: 1.0,
                shift: 0.0,
                s_squared: None,
            },
            Start {
                guess: "learned:t".into(),
                iterations: own,
                error: 0.5,
                shift,
                s_squared: None,
            },
        ],
    };
    let verdicts = |cases: Vec<Comparison>| admissions(&cases, "learned:t");
    let good = verdicts(vec![
        case(Class::Neutral, 9, Some(8), 0.0),
        case(Class::Neutral, 9, Some(9), 0.0),
    ]);
    assert!(good[0].admitted && (good[0].fewer, good[0].equal, good[0].more) == (1, 1, 0));
    // One case above SAD refuses the class, whatever the mean.
    let worse = verdicts(vec![
        case(Class::Ion, 12, Some(6), 0.0),
        case(Class::Ion, 9, Some(10), 0.0),
    ]);
    assert!(!worse[0].admitted && worse[0].more == 1);
    // Equal everywhere is not fewer on average.
    assert!(!verdicts(vec![case(Class::Open, 9, Some(9), 0.0)])[0].admitted);
    // Another state, or no convergence, is a failure.
    let elsewhere = verdicts(vec![case(Class::Open, 9, Some(7), 1e-4)]);
    assert!(!elsewhere[0].admitted && elsewhere[0].failed == 1);
    assert_eq!(verdicts(vec![case(Class::Open, 9, None, 0.0)])[0].failed, 1);
    assert!(verdicts(Vec::new()).is_empty());
}

/// The committed provider, loaded once for the tests that predict with it.
fn committed() -> &'static PairDensityGuess {
    static LOADED: std::sync::OnceLock<PairDensityGuess> = std::sync::OnceLock::new();
    LOADED.get_or_init(|| PairDensityGuess::committed(&Ctx::new()).expect("weights"))
}

/// `tr((ΔS)^k)`, `k = 1, 2, 3`: unchanged by a rotation of the molecule,
/// which turns the functions and `S` together.
fn invariants(delta: &Matrix<f64>, s: &Matrix<f64>) -> [f64; 3] {
    let ds = delta.matmul(s).unwrap();
    let trace = |m: &Matrix<f64>| (0..m.rows()).fold(0.0, |acc, i| acc + m.get(i, i));
    let square = ds.matmul(&ds).unwrap();
    let cube = square.matmul(&ds).unwrap();
    [trace(&ds), trace(&square), trace(&cube)]
}

fn turned(mol: &Molecule) -> Molecule {
    let (c, s) = (0.6_f64.cos(), 0.6_f64.sin());
    let (c2, s2) = (1.1_f64.cos(), 1.1_f64.sin());
    Molecule::new(
        mol.atoms
            .iter()
            .map(|a| {
                let p = a.position;
                // About z, then about x.
                let (x, y) = (c * p.x - s * p.y, s * p.x + c * p.y);
                let (y, z) = (c2 * y - s2 * p.z, s2 * y + c2 * p.z);
                Atom {
                    z: a.z,
                    position: Point::bohr(x, y, z),
                }
            })
            .collect(),
        mol.charge,
        mol.multiplicity,
    )
    .unwrap()
}

fn find(name: &str, scale: f64) -> Molecule {
    molecules(scale)
        .unwrap()
        .into_iter()
        .find(|(n, _)| n.split('@').next() == Some(name))
        .unwrap()
        .1
}

/// The prediction turns with the molecule, d shells included, Cartesian
/// (6-31G*) and pure (cc-pVDZ): the invariants of `Δ̂S` and every
/// cylindrical component between atoms are those of the unturned molecule.
#[test]
fn the_prediction_turns_with_the_molecule_with_d_shells() {
    let model = committed().model();
    let mol = find("H2CS", 1.05);
    for basis in ["6-31G*", "cc-pVDZ"] {
        let mut seen = Vec::new();
        for m in [mol.clone(), turned(&mol)] {
            let (built, g, overlap, _) = prepared_for(&m, basis);
            assert!(built.shells.iter().any(|s| s.l == 2), "{basis}");
            let (delta, _) = model
                .predict_covered(&Ctx::new(), &m, &built)
                .expect("predict");
            seen.push((invariants(&delta, &overlap), g.components(&delta).1));
        }
        for k in 0..3 {
            assert!(
                (seen[0].0[k] - seen[1].0[k]).abs() < 1e-10,
                "{basis}: {:?} {:?}",
                seen[0].0,
                seen[1].0
            );
        }
        assert!(seen[0].0[1] > 1e-3, "{basis}: the prediction is not empty");
        assert_eq!(seen[0].1.len(), seen[1].1.len());
        for (a, b) in seen[0].1.iter().zip(&seen[1].1) {
            assert!((a - b).abs() < 1e-10, "{basis}: {a} {b}");
        }
    }
}

/// Relabelling the atoms relabels the prediction and changes nothing else.
#[test]
fn the_prediction_does_not_depend_on_the_order_of_the_atoms() {
    let model = committed().model();
    let mol = find("CH3SH", 1.05);
    // Reverse the atoms: the two heavy atoms swap, and the hydrogens.
    let order: Vec<usize> = (0..mol.atoms.len()).rev().collect();
    let shuffled =
        Molecule::new(order.iter().map(|&i| mol.atoms[i].clone()).collect(), 0, 1).unwrap();
    for basis in ["6-31G", "6-31G*", "def2-SVP"] {
        let build = |m: &Molecule| {
            let built = BasisSet::build(basis, m).unwrap();
            let g = Geometry::new(&Radial::default(), &built, m);
            let (delta, _) = model
                .predict_covered(&Ctx::new(), m, &built)
                .expect("predict");
            (g, delta)
        };
        let (g1, d1) = build(&mol);
        let (g2, d2) = build(&shuffled);
        let mut worst = 0.0_f64;
        for (a2, &a1) in order.iter().enumerate() {
            for (b2, &b1) in order.iter().enumerate() {
                let (sa1, sb1) = (&g1.sites[a1], &g1.sites[b1]);
                let (sa2, sb2) = (&g2.sites[a2], &g2.sites[b2]);
                for i in 0..sa1.functions {
                    for j in 0..sb1.functions {
                        let x = d1.get(sa1.first + i, sb1.first + j);
                        let y = d2.get(sa2.first + i, sb2.first + j);
                        worst = worst.max((x - y).abs());
                    }
                }
            }
        }
        assert!(worst < 1e-12, "{basis}: {worst:e}");
    }
}

/// An open-shell start, with a spin density fitted and without: each spin
/// density is a projector with its own electron count, so every natural
/// occupation is zero or one, and the never-worse check accepts it.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one scenario: train a small model, then check each start it proposes"
)]
fn an_open_shell_start_has_its_electron_counts_and_occupations_zero_or_one() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    // A model small enough to train here: two closed shells and three
    // radicals of H, C, O in STO-3G, at two scalings.
    let mut training = Vec::new();
    for scale in [1.0, 1.1] {
        for (name, mol) in molecules(scale).unwrap() {
            let family = name.split('@').next().unwrap();
            if ["H2O", "CH4", "OH[2]", "CH3[2]", "CH2[3]"].contains(&family) {
                training.push(record(&ctx, &name, "engine", &mol, "STO-3G").unwrap());
            }
        }
    }
    assert_eq!(training.len(), 10);
    for spin in [true, false] {
        let rule = Rule {
            density: vec![Class::Neutral, Class::Open],
            spin,
        };
        let admit = |class| Admission {
            class,
            admitted: true,
            cases: 1,
            fewer: 1,
            equal: 0,
            more: 0,
            failed: 0,
            sad: 2.0,
            learned: 1.0,
        };
        let model = assemble_with(
            &ctx,
            "t-local",
            rule,
            vec![Training {
                basis: "STO-3G".into(),
                records: training.clone(),
                ridge: (1.0, Vec::new()),
                spin_ridge: (0.01, Vec::new()),
                admissions: vec![admit(Class::Neutral), admit(Class::Open)],
                skipped: Vec::new(),
            }],
            None,
        )
        .unwrap();
        assert_eq!(model.spin_groups(&ctx, "STO-3G").unwrap().is_empty(), !spin);
        assert_eq!(model.bases[0].spin_weights.is_empty(), !spin);
        let provider = PairDensityGuess::from_model(&ctx, model).unwrap();
        for (name, n_alpha, n_beta) in [("OH[2]", 5, 4), ("CH2[3]", 5, 3)] {
            let mol = find(name, 1.05);
            let basis = BasisSet::build("STO-3G", &mol).unwrap();
            let occ = mol.occupation().unwrap();
            assert_eq!((occ.alpha, occ.beta), (n_alpha, n_beta));
            let prep = prepare(
                &ctx,
                &mol,
                &basis,
                &engine,
                ScfSettings::default(),
                occ.alpha,
            )
            .unwrap();
            let inputs = GuessInputs {
                mol: &mol,
                basis: &basis,
                engine: &engine,
                h_core: &prep.h_core,
                overlap: &prep.overlap,
                x: &prep.x,
                occ,
            };
            let out = provider.recorded(&ctx, &inputs).unwrap();
            assert_eq!(
                out.record().outcome,
                qemicore_common::provenance::record::Outcome::Accepted,
                "{name}, spin {spin}: {:?}",
                out.record()
            );
            let guess = out.value();
            for (density, count) in [(&guess.alpha, n_alpha), (&guess.beta, n_beta)] {
                let ps = density.matmul(&prep.overlap).unwrap();
                let electrons = (0..ps.rows()).fold(0.0, |acc, i| acc + ps.get(i, i));
                assert!(
                    (electrons - count as f64).abs() < 1e-10,
                    "{name}: {electrons}"
                );
                // P S P = P: occupations zero or one.
                let again = ps.matmul(density).unwrap();
                assert!(
                    again.axpy(-1.0, density).unwrap().max_abs() < 1e-10,
                    "{name}"
                );
            }
            // The two spins differ: the start is not a closed shell.
            assert!(guess.alpha.axpy(-1.0, &guess.beta).unwrap().max_abs() > 1e-3);
            if spin {
                let predicted = provider.model().predict_spin(&ctx, &mol, &basis).unwrap();
                assert!(predicted.is_some_and(|m| m.max_abs() > 1e-3), "{name}");
            }
        }
        // A closed shell of the same model starts from one projector.
        let water = find("H2O", 1.05);
        let basis = BasisSet::build("STO-3G", &water).unwrap();
        assert!(
            provider
                .model()
                .predict_spin(&ctx, &water, &basis)
                .unwrap()
                .is_none()
        );
    }
}

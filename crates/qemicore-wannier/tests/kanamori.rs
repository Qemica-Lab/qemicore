//! The multi-orbital Kanamori solver against a dense diagonalisation of the
//! whole Fock space written here independently (modes interleaved by spin,
//! `2p + σ`, every term built from its ladder operators, no sectors in the
//! construction, the dense eigensolver), against the closed-form atomic
//! multiplets, and against its spin and orbital symmetries.
#![allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    reason = "tiny fixed systems; exact zeros"
)]

use qemicore_common::{QError, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, linalg::eigh};
use qemicore_wannier::{
    ed,
    hubbard::{Bond, Boundary, Cluster, Filling},
    kanamori::{self, Form, Model},
};

// ---------------------------------------------------------------- dense ED

fn mode(p: usize, spin: usize) -> usize {
    2 * p + spin
}

/// Apply ladder operators (rightmost first) to basis state `b`.
fn act(b: usize, ops: &[(usize, bool)]) -> Option<(usize, f64)> {
    let mut state = b;
    let mut sign = 1.0;
    for &(m, create) in ops.iter().rev() {
        if (state >> m & 1 == 1) == create {
            return None;
        }
        if (state & ((1 << m) - 1)).count_ones() % 2 == 1 {
            sign = -sign;
        }
        state ^= 1 << m;
    }
    Some((state, sign))
}

/// Add `coefficient × Π ops` to the dense matrix.
fn add(h: &mut Matrix<f64>, coefficient: f64, ops: &[(usize, bool)]) {
    if coefficient == 0.0 {
        return;
    }
    for b in 0..h.rows() {
        if let Some((b2, s)) = act(b, ops) {
            h.set(b2, b, h.get(b2, b) + coefficient * s);
        }
    }
}

/// The parts of the Kanamori Hamiltonian as dense matrices on the whole
/// Fock space: one-body, and the operators multiplying U, U′ and J.
struct Parts {
    one_body: Matrix<f64>,
    intra: Matrix<f64>,
    inter: Matrix<f64>,
    exchange: Matrix<f64>,
}

fn parts(model: &Model) -> Parts {
    let n = model.sites * model.orbitals;
    let dim = 1 << (2 * n);
    let mut one_body = Matrix::zeros(dim, dim);
    let mut intra = Matrix::zeros(dim, dim);
    let mut inter = Matrix::zeros(dim, dim);
    let mut exchange = Matrix::zeros(dim, dim);
    let c = |p: usize, s: usize| (mode(p, s), false);
    let cd = |p: usize, s: usize| (mode(p, s), true);
    for s in 0..2 {
        for p in 0..n {
            add(&mut one_body, model.levels[p], &[cd(p, s), c(p, s)]);
        }
        for b in &model.bonds {
            add(&mut one_body, -b.t, &[cd(b.i, s), c(b.j, s)]);
            add(&mut one_body, -b.t, &[cd(b.j, s), c(b.i, s)]);
        }
    }
    for site in 0..model.sites {
        let first = site * model.orbitals;
        let orbitals = first..first + model.orbitals;
        for a in orbitals.clone() {
            add(&mut intra, 1.0, &[cd(a, 0), c(a, 0), cd(a, 1), c(a, 1)]);
            for b in orbitals.clone() {
                if a == b {
                    continue;
                }
                add(&mut inter, 1.0, &[cd(a, 0), c(a, 0), cd(b, 1), c(b, 1)]);
                if a < b {
                    for s in 0..2 {
                        let same = [cd(a, s), c(a, s), cd(b, s), c(b, s)];
                        add(&mut inter, 1.0, &same);
                        add(&mut exchange, -1.0, &same);
                    }
                }
                if model.form == Form::Full {
                    add(&mut exchange, -1.0, &[cd(a, 0), c(a, 1), cd(b, 1), c(b, 0)]);
                    add(&mut exchange, 1.0, &[cd(a, 0), cd(a, 1), c(b, 1), c(b, 0)]);
                }
            }
        }
    }
    Parts {
        one_body,
        intra,
        inter,
        exchange,
    }
}

fn spin_counts(b: usize, n: usize) -> (usize, usize) {
    let up = (0..n).filter(|&p| b >> mode(p, 0) & 1 == 1).count();
    let down = (0..n).filter(|&p| b >> mode(p, 1) & 1 == 1).count();
    (up, down)
}

/// Spectrum of one `(N↑, N↓)` block of the dense matrix, with the block's
/// basis states, and the dense ground-manifold averages of the parts.
struct Block {
    values: Vec<f64>,
    states: Vec<usize>,
    vectors: Matrix<f64>,
}

fn total(model: &Model, p: &Parts) -> Matrix<f64> {
    let dim = p.one_body.rows();
    let mut h = Matrix::zeros(dim, dim);
    for i in 0..dim {
        for j in 0..dim {
            h.set(
                i,
                j,
                p.one_body.get(i, j)
                    + model.u * p.intra.get(i, j)
                    + model.u_prime * p.inter.get(i, j)
                    + model.j * p.exchange.get(i, j),
            );
        }
    }
    h
}

fn block(h: &Matrix<f64>, n: usize, filling: Filling) -> Block {
    let states: Vec<usize> = (0..h.rows())
        .filter(|&b| spin_counts(b, n) == (filling.up, filling.down))
        .collect();
    let mut m = Matrix::zeros(states.len(), states.len());
    for (i, &a) in states.iter().enumerate() {
        for (j, &b) in states.iter().enumerate() {
            m.set(i, j, h.get(a, b));
        }
    }
    let (values, vectors) = eigh(&Ctx::new(), &m).unwrap();
    Block {
        values,
        states,
        vectors,
    }
}

impl Block {
    fn ground(&self) -> Vec<usize> {
        let e0 = self.values[0];
        (0..self.values.len())
            .filter(|&k| self.values[k] < e0 + 1e-8)
            .collect()
    }

    fn average(&self, o: &Matrix<f64>) -> f64 {
        let ground = self.ground();
        let mut sum = 0.0;
        for &k in &ground {
            for (i, &a) in self.states.iter().enumerate() {
                for (j, &b) in self.states.iter().enumerate() {
                    sum += self.vectors.get(i, k) * o.get(a, b) * self.vectors.get(j, k);
                }
            }
        }
        sum / ground.len() as f64
    }
}

// ---------------------------------------------------------------- models

fn two_sites(form: Form) -> Model {
    // Two sites of two orbitals, a crystal field, intra- and inter-orbital
    // hopping between the sites and a hybridisation on site 0.
    Model {
        sites: 2,
        orbitals: 2,
        levels: vec![0.0, 0.3, 0.05, 0.25],
        bonds: vec![
            Bond { i: 0, j: 2, t: 1.0 },
            Bond { i: 1, j: 3, t: 0.7 },
            Bond { i: 0, j: 3, t: 0.2 },
            Bond {
                i: 0,
                j: 1,
                t: 0.15,
            },
        ],
        u: 3.0,
        u_prime: 1.9,
        j: 0.45,
        form,
    }
}

fn atom(orbitals: usize, u: f64, u_prime: f64, j: f64) -> Model {
    Model {
        sites: 1,
        orbitals,
        levels: vec![0.0; orbitals],
        bonds: Vec::new(),
        u,
        u_prime,
        j,
        form: Form::Full,
    }
}

// ---------------------------------------------------------------- tests

#[test]
fn sector_ground_states_and_expectations_match_the_dense_fock_space() {
    let ctx = Ctx::new();
    let mut models = vec![two_sites(Form::Full), two_sites(Form::DensityDensity)];
    let mut three = atom(3, 2.5, 1.4, 0.5);
    three.levels = vec![0.1, -0.2, 0.0];
    three.bonds = vec![
        Bond { i: 0, j: 1, t: 0.3 },
        Bond {
            i: 1,
            j: 2,
            t: -0.2,
        },
    ];
    models.push(three);
    for model in &models {
        let n = model.sites * model.orbitals;
        let p = parts(model);
        let h = total(model, &p);
        // The dense matrix is symmetric and conserves N↑ and N↓.
        for a in 0..h.rows() {
            for b in 0..h.rows() {
                assert!((h.get(a, b) - h.get(b, a)).abs() < 1e-14);
                if spin_counts(a, n) != spin_counts(b, n) {
                    assert_eq!(h.get(a, b), 0.0);
                }
            }
        }
        for filling in [
            Filling { up: 2, down: 2 },
            Filling { up: 2, down: 1 },
            Filling { up: 1, down: 1 },
            Filling { up: 3, down: 0 },
        ] {
            if filling.up > n {
                continue;
            }
            let dense = block(&h, n, filling);
            let exact = kanamori::run(&ctx, model, filling).unwrap();
            let tag = format!("{n} orbitals, {:?}, {filling:?}", model.form);
            assert!(
                (exact.energy - dense.values[0]).abs() < 1e-10,
                "{tag}: {} vs {}",
                exact.energy,
                dense.values[0]
            );
            assert_eq!(exact.degeneracy, dense.ground().len(), "{tag}");
            assert!(exact.residual < 1e-9);
            assert!(
                (exact.one_body - dense.average(&p.one_body)).abs() < 1e-9,
                "{tag}"
            );
            assert!(
                (exact.intra - dense.average(&p.intra)).abs() < 1e-9,
                "{tag}"
            );
            assert!(
                (exact.inter - dense.average(&p.inter)).abs() < 1e-9,
                "{tag}"
            );
            assert!(
                (exact.exchange - dense.average(&p.exchange)).abs() < 1e-9,
                "{tag}"
            );
            // H is linear in its parameters: E = Σ Kρ + U ∂_U E + U′ ∂_U′ E + J ∂_J E.
            let euler = exact.one_body
                + model.u * exact.intra
                + model.u_prime * exact.inter
                + model.j * exact.exchange;
            assert!((euler - exact.energy).abs() < 1e-9, "{tag}");
        }
    }
}

#[test]
fn atomic_multiplets_equal_their_closed_forms() {
    let ctx = Ctx::new();
    let one_one = Filling { up: 1, down: 1 };
    // Two electrons in two orbitals, general U, U′, J: triplet U′ − J,
    // singlets U′ + J, U − J, U + J. Each is made the ground state in turn.
    for (u, up, j, closed, s2) in [
        (3.0, 1.7, 0.4, 1.7 - 0.4, 2.0),     // triplet
        (1.0, 2.0, 0.4, 1.0 - 0.4, 0.0),     // intra-orbital singlet U − J
        (3.0, 1.0, -0.3, 1.0 - 0.3, 0.0),    // inter-orbital singlet U′ + J
        (-3.0, -1.7, -0.4, -3.0 - 0.4, 0.0), // −(U + J) of the negated atom
    ] {
        let e = kanamori::run(&ctx, &atom(2, u, up, j), one_one).unwrap();
        assert!(
            (e.energy - closed).abs() < 1e-12,
            "{u} {up} {j}: {}",
            e.energy
        );
        assert!((e.spin_squared - s2).abs() < 1e-12);
    }
    // The dense spectrum of the (1, 1) block holds all four.
    let m = atom(2, 3.0, 1.7, 0.4);
    let dense = block(&total(&m, &parts(&m)), 2, one_one);
    for (v, e) in dense.values.iter().zip([1.3, 2.1, 2.6, 3.4]) {
        assert!((v - e).abs() < 1e-12);
    }
    // Three degenerate orbitals with U′ = U − 2J: N = 2 has U − 3J (nine
    // states), U − J (five) and U + 2J (one); N = 3 has the quartet 3U − 9J.
    let (u, j) = (2.0, 0.3);
    let t2g = atom(3, u, kanamori::rotationally_invariant_u_prime(u, j), j);
    let two = kanamori::run(&ctx, &t2g, one_one).unwrap();
    assert!((two.energy - (u - 3.0 * j)).abs() < 1e-12);
    assert_eq!(two.degeneracy, 3);
    assert!((two.spin_squared - 2.0).abs() < 1e-12);
    let dense = block(&total(&t2g, &parts(&t2g)), 3, one_one);
    // (1, 1) holds the S_z = 0 members: three of the triplets, all five
    // U − J singlets and the U + 2J singlet.
    let expected = [[u - 3.0 * j; 3].as_slice(), &[u - j; 5], &[u + 2.0 * j]].concat();
    for (v, e) in dense.values.iter().zip(&expected) {
        assert!((v - e).abs() < 1e-12, "{:?}", dense.values);
    }
    let three = kanamori::run(&ctx, &t2g, Filling { up: 2, down: 1 }).unwrap();
    assert!((three.energy - (3.0 * u - 9.0 * j)).abs() < 1e-12);
    assert!((three.spin_squared - 3.75).abs() < 1e-12);
    // Four orbitals at half filling: Hund's rule, S = 2 at 6(U′ − J).
    let d = atom(4, 2.0, 1.4, 0.3);
    let high = kanamori::run(&ctx, &d, Filling { up: 2, down: 2 }).unwrap();
    assert!((high.energy - 6.0 * (1.4 - 0.3)).abs() < 1e-12);
    assert!((high.spin_squared - 6.0).abs() < 1e-12);
    let all_up = kanamori::run(&ctx, &d, Filling { up: 4, down: 0 }).unwrap();
    assert!((all_up.energy - high.energy).abs() < 1e-12);
}

#[test]
fn spin_and_orbital_symmetries_hold() {
    let ctx = Ctx::new();
    let full = two_sites(Form::Full);
    // Spin rotation: the S_z = ±1 members of a multiplet are degenerate with
    // a state of S_z = 0 in the full form, and (N↑, N↓) mirrors (N↓, N↑).
    let a = kanamori::run(&ctx, &full, Filling { up: 3, down: 1 }).unwrap();
    let b = kanamori::run(&ctx, &full, Filling { up: 1, down: 3 }).unwrap();
    assert!((a.energy - b.energy).abs() < 1e-12);
    let atom2 = atom(2, 3.0, 1.7, 0.4);
    let sz1 = kanamori::run(&ctx, &atom2, Filling { up: 2, down: 0 }).unwrap();
    let sz0 = kanamori::run(&ctx, &atom2, Filling { up: 1, down: 1 }).unwrap();
    assert!((sz1.energy - sz0.energy).abs() < 1e-12);
    // Density–density breaks it: the S_z = 0 state a↑b↓ costs U′, not U′ − J.
    let mut dd = atom2.clone();
    dd.form = Form::DensityDensity;
    let sz0 = kanamori::run(&ctx, &dd, Filling { up: 1, down: 1 }).unwrap();
    assert!((sz0.energy - 1.7).abs() < 1e-12);
    // Orbital relabelling: swapping the two orbitals on every site, with the
    // levels and bonds carried along, leaves the spectrum unchanged and
    // permutes the density matrix.
    let swap = |p: usize| p ^ 1;
    let mut swapped = full.clone();
    swapped.levels = (0..4).map(|p| full.levels[swap(p)]).collect();
    swapped.bonds = full
        .bonds
        .iter()
        .map(|b| Bond {
            i: swap(b.i).min(swap(b.j)),
            j: swap(b.i).max(swap(b.j)),
            t: b.t,
        })
        .collect();
    let f = Filling { up: 2, down: 2 };
    let x = kanamori::run(&ctx, &full, f).unwrap();
    let y = kanamori::run(&ctx, &swapped, f).unwrap();
    assert!((x.energy - y.energy).abs() < 1e-12);
    for p in 0..4 {
        for q in 0..4 {
            let (r1, r2) = (
                x.density_matrix[p * 4 + q],
                y.density_matrix[swap(p) * 4 + swap(q)],
            );
            assert!((r1 - r2).abs() < 1e-9);
        }
    }
    // Rotational invariance at U′ = U − 2J: two degenerate orbitals rotated
    // by 45° (a hybridisation between them turned into a level splitting)
    // give the same spectrum.
    let (u, j) = (2.5, 0.4);
    let mut hybrid = atom(2, u, kanamori::rotationally_invariant_u_prime(u, j), j);
    hybrid.bonds = vec![Bond { i: 0, j: 1, t: 0.3 }];
    let mut split = hybrid.clone();
    split.bonds.clear();
    split.levels = vec![-0.3, 0.3];
    for filling in [Filling { up: 1, down: 1 }, Filling { up: 2, down: 1 }] {
        let a = kanamori::run(&ctx, &hybrid, filling).unwrap();
        let b = kanamori::run(&ctx, &split, filling).unwrap();
        assert!((a.energy - b.energy).abs() < 1e-12, "{filling:?}");
    }
}

#[test]
fn one_orbital_per_site_is_the_one_band_solver() {
    let ctx = Ctx::new();
    for cluster in [
        Cluster::chain(4, 1.0, 3.0, Boundary::Periodic).unwrap(),
        Cluster::rectangle(2, 2, 1.0, 5.0, [Boundary::Open; 2]).unwrap(),
        Cluster::chain(6, 1.0, 2.0, Boundary::Open).unwrap(),
    ] {
        for filling in [
            Filling::half(cluster.sites).unwrap(),
            Filling { up: 2, down: 1 },
        ] {
            let one = ed::run(&ctx, &cluster, filling).unwrap();
            let multi = kanamori::run(&ctx, &Model::from_cluster(&cluster), filling).unwrap();
            assert_eq!(one.energy.to_bits(), multi.energy.to_bits());
            assert_eq!(one.degeneracy, multi.degeneracy);
            let d = multi.intra / cluster.sites as f64;
            assert!((d - one.double_occupancy).abs() < 1e-12);
            assert!((multi.one_body - one.kinetic).abs() < 1e-10);
        }
    }
}

#[test]
fn hopping_derivatives_are_minus_twice_the_bond_density() {
    // ∂E/∂t on a group of bonds against a central difference of the solver.
    let ctx = Ctx::new();
    let model = two_sites(Form::Full);
    let f = Filling { up: 2, down: 2 };
    let centre = kanamori::run(&ctx, &model, f).unwrap();
    let group = [0, 1];
    let h = 1e-4;
    let energy = |shift: f64| {
        let mut m = model.clone();
        for &b in &group {
            m.bonds[b].t += shift;
        }
        kanamori::run(&ctx, &m, f).unwrap().energy
    };
    let difference = (energy(h) - energy(-h)) / (2.0 * h);
    assert!((difference - centre.hopping_derivative(&model, &group)).abs() < 1e-7);
}

#[test]
fn ceilings_memory_cancellation_and_malformed_models_are_refused() {
    let ctx = Ctx::new();
    // Seventeen orbitals: beyond the engine.
    let mut big = atom(1, 1.0, 0.0, 0.0);
    big.sites = 17;
    big.levels = vec![0.0; 17];
    assert!(matches!(
        kanamori::run(&ctx, &big, Filling { up: 1, down: 1 }),
        Err(QError::Unsupported { .. })
    ));
    // Sixteen orbitals at half filling: C(16, 8)² states, refused before work.
    let mut wide = atom(4, 1.0, 0.5, 0.2);
    wide.sites = 4;
    wide.levels = vec![0.0; 16];
    assert!(matches!(
        kanamori::run(&ctx, &wide, Filling { up: 8, down: 8 }),
        Err(QError::Unsupported { .. })
    ));
    // Two four-orbital sites at half filling: 4900 states, 23.6 MB of Krylov
    // storage against a 1 MiB budget.
    let mut pair = atom(4, 2.0, 1.4, 0.3);
    pair.sites = 2;
    pair.levels = vec![0.0; 8];
    pair.bonds = (0..4)
        .map(|a| Bond {
            i: a,
            j: a + 4,
            t: 0.5,
        })
        .collect();
    let tight = Ctx::new().with_memory_limit(1 << 20);
    assert!(matches!(
        kanamori::run(&tight, &pair, Filling { up: 4, down: 4 }),
        Err(QError::MemoryExceeded { .. })
    ));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        kanamori::run(
            &cancelled,
            &atom(2, 1.0, 0.5, 0.1),
            Filling { up: 1, down: 1 }
        ),
        Err(QError::Cancelled { .. })
    ));
    let good = atom(2, 1.0, 0.5, 0.1);
    let mut bad = good.clone();
    bad.levels = vec![0.0];
    assert!(matches!(
        kanamori::run(&ctx, &bad, Filling { up: 1, down: 1 }),
        Err(QError::InvalidInput { .. })
    ));
    let mut bad = good.clone();
    bad.j = f64::NAN;
    assert!(kanamori::run(&ctx, &bad, Filling { up: 1, down: 1 }).is_err());
    let mut bad = good.clone();
    bad.bonds = vec![Bond { i: 0, j: 1, t: 1.0 }, Bond { i: 0, j: 1, t: 1.0 }];
    assert!(kanamori::run(&ctx, &bad, Filling { up: 1, down: 1 }).is_err());
    let mut bad = good.clone();
    bad.bonds = vec![Bond { i: 1, j: 1, t: 1.0 }];
    assert!(kanamori::run(&ctx, &bad, Filling { up: 1, down: 1 }).is_err());
    let mut bad = good;
    bad.orbitals = 0;
    assert!(kanamori::run(&ctx, &bad, Filling { up: 0, down: 0 }).is_err());
    assert!(matches!(
        kanamori::run(&ctx, &atom(2, 1.0, 0.5, 0.1), Filling { up: 3, down: 0 }),
        Err(QError::InvalidInput { .. })
    ));
}

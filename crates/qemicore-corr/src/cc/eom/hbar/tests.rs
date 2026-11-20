//! The transformed Hamiltonian against its definition.
//!
//! Everything in the parent module is a factorised formula. Here the same
//! quantities are computed with no formula at all: the Hamiltonian, the
//! cluster operator and the excitation operator are built as matrices over
//! *every* determinant of a small system by applying strings of creation
//! and annihilation operators to bit strings, `e^{T}` is summed as its
//! (terminating) power series, and `e^{−T} H e^{T}` is multiplied out. The
//! Hamiltonian is random — symmetric, with the permutational symmetry of
//! real two-electron integrals, and nothing else — and so are the
//! amplitudes, so no term is silent: the Fock matrix has every block, and
//! the amplitudes do not solve any equation.

use super::*;

/// A reproducible number in `(−1, 1)` with no pattern across `k`.
fn noise(k: usize, seed: f64) -> f64 {
    ((k as f64 + 1.0) * 12.9898 + seed * 78.233).sin() * 43_758.545_3 % 1.0
}

/// A random closed-shell problem: `h`, `(pq|rs)`, amplitudes.
struct Model {
    o: usize,
    v: usize,
    h: Vec<f64>,
    g: Vec<f64>,
    t1: Vec<f64>,
    t2: Vec<f64>,
}

impl Model {
    fn new(o: usize, v: usize, seed: f64) -> Self {
        let n = o + v;
        let mut h = vec![0.0; n * n];
        for p in 0..n {
            for q in 0..=p {
                let value = noise(p * n + q, seed) + if p == q { p as f64 } else { 0.0 };
                h[p * n + q] = value;
                h[q * n + p] = value;
            }
        }
        // (pq|rs) = Σ_K B^K_pq B^K_rs with symmetric B: the eightfold
        // symmetry of real integrals and nothing more.
        let factors = 5;
        let mut b = vec![0.0; factors * n * n];
        for k in 0..factors {
            for p in 0..n {
                for q in 0..=p {
                    let value = 0.4 * noise((k * n + p) * n + q, seed + 1.0);
                    b[(k * n + p) * n + q] = value;
                    b[(k * n + q) * n + p] = value;
                }
            }
        }
        let mut g = vec![0.0; n.pow(4)];
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        let mut acc = 0.0;
                        for k in 0..factors {
                            acc += b[(k * n + p) * n + q] * b[(k * n + r) * n + s];
                        }
                        g[((p * n + q) * n + r) * n + s] = acc;
                    }
                }
            }
        }
        let t1: Vec<f64> = (0..o * v).map(|k| 0.2 * noise(k, seed + 2.0)).collect();
        let mut t2 = vec![0.0; o * o * v * v];
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        let (ia, jb) = (i * v + a, j * v + b);
                        let key = ia.max(jb) * o * v + ia.min(jb);
                        t2[((i * o + j) * v + a) * v + b] = 0.2 * noise(key, seed + 3.0);
                    }
                }
            }
        }
        Self { o, v, h, g, t1, t2 }
    }

    fn n(&self) -> usize {
        self.o + self.v
    }

    fn eri(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        let n = self.n();
        self.g[((p * n + q) * n + r) * n + s]
    }

    /// The closed-shell Fock matrix and reference energy of the model.
    fn fock(&self) -> (Vec<f64>, f64) {
        let n = self.n();
        let mut fock = self.h.clone();
        let mut energy = 0.0;
        for p in 0..n {
            for q in 0..n {
                for k in 0..self.o {
                    fock[p * n + q] += 2.0 * self.eri(p, q, k, k) - self.eri(p, k, k, q);
                }
            }
        }
        for k in 0..self.o {
            energy += self.h[k * n + k] + fock[k * n + k];
        }
        (fock, energy)
    }

    fn hbar(&self) -> Hbar {
        let (fock, reference_energy) = self.fock();
        Hbar::build(
            &Ctx::new(),
            Spatial {
                o: self.o,
                v: self.v,
                fock: &fock,
                eri: self.g.clone(),
                reference_energy,
                t1: &self.t1,
                t2: &self.t2,
            },
        )
        .expect("hbar")
    }
}

/// Every determinant of `electrons` electrons in `orbitals` spin orbitals,
/// and dense operators over them.
struct Fock {
    states: Vec<u32>,
}

type Dense = Vec<Vec<f64>>;

impl Fock {
    fn new(orbitals: usize, electrons: u32) -> Self {
        Self {
            states: (0..1_u32 << orbitals)
                .filter(|s| s.count_ones() == electrons)
                .collect(),
        }
    }

    fn dim(&self) -> usize {
        self.states.len()
    }

    fn zero(&self) -> Dense {
        vec![vec![0.0; self.dim()]; self.dim()]
    }

    /// `factor · c†… a…` added to `matrix`: `annihilate` is applied first,
    /// in the order given, then `create` in the order given.
    fn add(&self, matrix: &mut Dense, factor: f64, create: &[usize], annihilate: &[usize]) {
        if factor == 0.0 {
            return;
        }
        'kets: for (col, &ket) in self.states.iter().enumerate() {
            let mut state = ket;
            let mut sign = 1.0;
            for (orbital, creating) in annihilate
                .iter()
                .map(|&p| (p, false))
                .chain(create.iter().map(|&p| (p, true)))
            {
                let bit = 1_u32 << orbital;
                if (state & bit != 0) == creating {
                    continue 'kets;
                }
                if (state & (bit - 1)).count_ones() % 2 == 1 {
                    sign = -sign;
                }
                state ^= bit;
            }
            let row = self.states.binary_search(&state).expect("same sector");
            matrix[row][col] += factor * sign;
        }
    }

    fn product(&self, a: &Dense, b: &Dense) -> Dense {
        let d = self.dim();
        let mut out = self.zero();
        for i in 0..d {
            for k in 0..d {
                let x = a[i][k];
                if x != 0.0 {
                    for j in 0..d {
                        out[i][j] += x * b[k][j];
                    }
                }
            }
        }
        out
    }

    /// `e^{sign·t}` for a nilpotent `t`.
    fn exponential(&self, t: &Dense, sign: f64) -> Dense {
        let d = self.dim();
        let mut out = self.zero();
        let mut term = self.zero();
        for i in 0..d {
            out[i][i] = 1.0;
            term[i][i] = 1.0;
        }
        for order in 1..=12 {
            term = self.product(&term, t);
            let scale = sign / f64::from(order);
            for row in &mut term {
                for x in row {
                    *x *= scale;
                }
            }
            for (acc, row) in out.iter_mut().zip(&term) {
                for (a, x) in acc.iter_mut().zip(row) {
                    *a += x;
                }
            }
        }
        out
    }

    /// Column of `matrix` belonging to the determinant `state`.
    fn column(&self, matrix: &Dense, state: u32) -> Vec<f64> {
        let col = self.states.binary_search(&state).expect("state");
        matrix.iter().map(|row| row[col]).collect()
    }

    /// The component of `vector` along `c†… a… |reference⟩`, sign included.
    fn component(
        &self,
        vector: &[f64],
        reference: u32,
        create: &[usize],
        annihilate: &[usize],
    ) -> f64 {
        let mut state = reference;
        let mut sign = 1.0;
        for (orbital, creating) in annihilate
            .iter()
            .map(|&p| (p, false))
            .chain(create.iter().map(|&p| (p, true)))
        {
            let bit = 1_u32 << orbital;
            if (state & bit != 0) == creating {
                return 0.0;
            }
            if (state & (bit - 1)).count_ones() % 2 == 1 {
                sign = -sign;
            }
            state ^= bit;
        }
        sign * vector[self.states.binary_search(&state).expect("state")]
    }
}

/// The operators of a model over all its determinants.
struct Brute {
    fock: Fock,
    o: usize,
    v: usize,
    reference: u32,
    hamiltonian: Dense,
    cluster: Dense,
}

impl Brute {
    fn new(model: &Model) -> Self {
        let (o, v, n) = (2 * model.o, 2 * model.v, model.n());
        let fock = Fock::new(2 * n, u32::try_from(o).expect("small"));
        // Spin orbital 2p + σ.
        let anti = |p: usize, q: usize, r: usize, s: usize| -> f64 {
            let mut value = 0.0;
            if p % 2 == r % 2 && q % 2 == s % 2 {
                value += model.eri(p / 2, r / 2, q / 2, s / 2);
            }
            if p % 2 == s % 2 && q % 2 == r % 2 {
                value -= model.eri(p / 2, s / 2, q / 2, r / 2);
            }
            value
        };
        let mut hamiltonian = fock.zero();
        for p in 0..2 * n {
            for q in 0..2 * n {
                if p % 2 == q % 2 {
                    fock.add(&mut hamiltonian, model.h[(p / 2) * n + q / 2], &[p], &[q]);
                }
                for r in 0..2 * n {
                    for s in 0..2 * n {
                        // ¼ ⟨pq‖rs⟩ p† q† s r: r is annihilated first.
                        fock.add(&mut hamiltonian, 0.25 * anti(p, q, r, s), &[q, p], &[r, s]);
                    }
                }
            }
        }
        let t2 = spin_doubles(&model.t2, model.o, model.v).expect("t2");
        let mut cluster = fock.zero();
        for i in 0..o {
            for a in 0..v {
                if i % 2 == a % 2 {
                    let t = model.t1[(i / 2) * model.v + a / 2];
                    fock.add(&mut cluster, t, &[o + a], &[i]);
                }
                for j in 0..o {
                    for b in 0..v {
                        // ¼ t_ij^ab a† b† j i.
                        fock.add(
                            &mut cluster,
                            0.25 * t2.at4(i, j, a, b),
                            &[o + b, o + a],
                            &[i, j],
                        );
                    }
                }
            }
        }
        Self {
            reference: (1_u32 << o) - 1,
            fock,
            o,
            v,
            hamiltonian,
            cluster,
        }
    }

    /// `e^{−T} O e^{T}`.
    fn transformed(&self, operator: &Dense) -> Dense {
        let right = self.fock.exponential(&self.cluster, 1.0);
        let left = self.fock.exponential(&self.cluster, -1.0);
        self.fock
            .product(&left, &self.fock.product(operator, &right))
    }

    /// The excitation operator `Σ r_i^a a† i + ¼ Σ r_ij^ab a† b† j i`.
    fn excitation(&self, r1: &Tensor, r2: &Tensor) -> Dense {
        let (o, v) = (self.o, self.v);
        let mut out = self.fock.zero();
        for i in 0..o {
            for a in 0..v {
                self.fock
                    .add(&mut out, r1.data()[i * v + a], &[o + a], &[i]);
                for j in 0..o {
                    for b in 0..v {
                        self.fock.add(
                            &mut out,
                            0.25 * r2.at4(i, j, a, b),
                            &[o + b, o + a],
                            &[i, j],
                        );
                    }
                }
            }
        }
        out
    }

    /// The reference, singles and doubles components of a state vector.
    fn components(&self, vector: &[f64]) -> (f64, Tensor, Tensor) {
        let (o, v) = (self.o, self.v);
        let mut singles = Tensor::zeros(&[o, v]);
        let mut doubles = Tensor::zeros(&[o, o, v, v]);
        for i in 0..o {
            for a in 0..v {
                singles.data_mut()[i * v + a] =
                    self.fock.component(vector, self.reference, &[o + a], &[i]);
                for j in 0..o {
                    for b in 0..v {
                        doubles.data_mut()[((i * o + j) * v + a) * v + b] =
                            self.fock
                                .component(vector, self.reference, &[o + b, o + a], &[i, j]);
                    }
                }
            }
        }
        (
            self.fock.component(vector, self.reference, &[], &[]),
            singles,
            doubles,
        )
    }
}

/// A general singles vector and an antisymmetric doubles vector, over every
/// spin combination — spin-flipping ones included.
fn random_vector(o: usize, v: usize, seed: f64) -> (Tensor, Tensor) {
    let mut r1 = Tensor::zeros(&[o, v]);
    for (k, x) in r1.data_mut().iter_mut().enumerate() {
        *x = noise(k, seed);
    }
    let mut raw = Tensor::zeros(&[o, o, v, v]);
    for (k, x) in raw.data_mut().iter_mut().enumerate() {
        *x = noise(k, seed + 0.5);
    }
    let mut r2 = Tensor::zeros(&[o, o, v, v]);
    add_p_ij_ab(&mut r2, 1.0, &raw).expect("antisymmetrise");
    (r1, r2)
}

fn largest_difference(a: &Tensor, b: &Tensor) -> f64 {
    assert_eq!(a.data().len(), b.data().len());
    a.data()
        .iter()
        .zip(b.data())
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

#[test]
fn the_energy_and_the_amplitude_residual_are_those_of_the_transformed_hamiltonian() {
    let ctx = Ctx::new();
    for (o, v, seed) in [(2, 2, 0.3), (1, 3, 1.1), (2, 1, 2.7)] {
        let model = Model::new(o, v, seed);
        let hbar = model.hbar();
        let brute = Brute::new(&model);
        let exact = brute.transformed(&brute.hamiltonian);
        let column = brute.fock.column(&exact, brute.reference);
        let (energy, singles, doubles) = brute.components(&column);
        let (got_singles, got_doubles) = hbar.ground_residual(&ctx).expect("residual");
        println!(
            "o={o} v={v}: energy {:+.2e}, singles {:.2e}, doubles {:.2e} (largest residual {:.2})",
            hbar.energy - energy,
            largest_difference(&got_singles, &singles),
            largest_difference(&got_doubles, &doubles),
            doubles.max_abs()
        );
        // Random amplitudes solve nothing: the residual being compared is
        // large, not a pair of zeros.
        assert!(singles.max_abs() > 0.1 && (o == 1 || doubles.max_abs() > 0.1));
        assert!((hbar.energy - energy).abs() < 1e-11);
        assert!(largest_difference(&got_singles, &singles) < 1e-11);
        assert!(largest_difference(&got_doubles, &doubles) < 1e-11);
    }
}

#[test]
fn a_product_is_the_commutator_with_the_transformed_hamiltonian() {
    let ctx = Ctx::new();
    for (o, v, seed) in [(2, 2, 0.6), (1, 3, 1.9), (2, 1, 0.1)] {
        let model = Model::new(o, v, seed);
        let hbar = model.hbar();
        let brute = Brute::new(&model);
        let exact = brute.transformed(&brute.hamiltonian);
        for (label, keep_singles, keep_doubles) in
            [("R1", 1.0, 0.0), ("R2", 0.0, 1.0), ("R1+R2", 1.0, 1.0)]
        {
            let (mut r1, mut r2) = random_vector(2 * o, 2 * v, seed + 4.0);
            for x in r1.data_mut() {
                *x *= keep_singles;
            }
            for x in r2.data_mut() {
                *x *= keep_doubles;
            }
            let operator = brute.excitation(&r1, &r2);
            let forward = brute.fock.product(&exact, &operator);
            let backward = brute.fock.product(&operator, &exact);
            let column: Vec<f64> = brute
                .fock
                .column(&forward, brute.reference)
                .iter()
                .zip(brute.fock.column(&backward, brute.reference))
                .map(|(x, y)| x - y)
                .collect();
            let (reference, singles, doubles) = brute.components(&column);
            let (got_reference, got_singles, got_doubles) =
                hbar.sigma(&ctx, &r1, &r2).expect("sigma");
            println!(
                "o={o} v={v} {label}: reference {:+.2e}, singles {:.2e}, doubles {:.2e}",
                got_reference - reference,
                largest_difference(&got_singles, &singles),
                largest_difference(&got_doubles, &doubles)
            );
            assert!(singles.max_abs() > 0.1);
            assert!((got_reference - reference).abs() < 1e-11);
            assert!(largest_difference(&got_singles, &singles) < 1e-11);
            assert!(largest_difference(&got_doubles, &doubles) < 1e-11);
        }
    }
}

/// The left product is defined by an identity with the right one, and the
/// right one is established above; so this closes the chain for the left.
#[test]
fn the_left_product_is_the_transpose_of_the_right_product() {
    let ctx = Ctx::new();
    for (o, v, seed) in [(2, 2, 0.8), (1, 3, 3.1), (3, 2, 1.4)] {
        let model = Model::new(o, v, seed);
        let hbar = model.hbar();
        let (r1, r2) = random_vector(2 * o, 2 * v, seed + 5.0);
        let (l1, l2) = random_vector(2 * o, 2 * v, seed + 6.0);
        let l0 = 0.37;
        let (s0, s1, s2) = hbar.sigma(&ctx, &r1, &r2).expect("sigma");
        let (t1, t2) = hbar.left_sigma(&ctx, l0, &l1, &l2).expect("left");
        let right = l0 * s0 + dot(&l1, &s1) + 0.25 * dot(&l2, &s2);
        let left = dot(&t1, &r1) + 0.25 * dot(&t2, &r2);
        println!("o={o} v={v}: l·(Hr) = {right:.12}, (lH)·r = {left:.12}");
        assert!(right.abs() > 1.0, "the identity is not between two zeros");
        assert!((right - left).abs() < 1e-11 * right.abs().max(1.0));
        // The left doubles come out antisymmetric, as the inner product
        // assumes.
        let swapped = t2.permuted("jiab", "ijab").expect("permute");
        let mut sum = t2.clone();
        sum.add(1.0, &swapped).expect("add");
        assert!(sum.max_abs() < 1e-12);
    }
}

#[test]
fn a_property_operator_is_transformed_like_the_hamiltonian() {
    let ctx = Ctx::new();
    for (o, v, seed) in [(2, 2, 0.2), (1, 3, 2.3)] {
        let model = Model::new(o, v, seed);
        let n = model.n();
        let hbar = model.hbar();
        // A symmetric one-electron operator unrelated to the Hamiltonian.
        let mut matrix = vec![0.0; n * n];
        for p in 0..n {
            for q in 0..=p {
                let value = noise(p * n + q, seed + 9.0);
                matrix[p * n + q] = value;
                matrix[q * n + p] = value;
            }
        }
        let brute = Brute::new(&model);
        let mut operator = brute.fock.zero();
        for p in 0..2 * n {
            for q in 0..2 * n {
                if p % 2 == q % 2 {
                    brute
                        .fock
                        .add(&mut operator, matrix[(p / 2) * n + q / 2], &[p], &[q]);
                }
            }
        }
        let exact = brute.transformed(&operator);
        let property = hbar.property(&matrix, &model.t1);
        let (_, singles, doubles) = brute.components(&brute.fock.column(&exact, brute.reference));
        let (got_singles, got_doubles) = hbar
            .property_excitation(&ctx, &property)
            .expect("excitation");
        assert!(singles.max_abs() > 0.05);
        assert!(largest_difference(&got_singles, &singles) < 1e-12);
        assert!(largest_difference(&got_doubles, &doubles) < 1e-12);

        let (r1, r2) = random_vector(2 * o, 2 * v, seed + 7.0);
        let excitation = brute.excitation(&r1, &r2);
        let forward = brute.fock.product(&exact, &excitation);
        let backward = brute.fock.product(&excitation, &exact);
        let column: Vec<f64> = brute
            .fock
            .column(&forward, brute.reference)
            .iter()
            .zip(brute.fock.column(&backward, brute.reference))
            .map(|(x, y)| x - y)
            .collect();
        let (reference, singles, doubles) = brute.components(&column);
        let (got_reference, got_singles, got_doubles) = hbar
            .property_product(&ctx, &property, &r1, &r2)
            .expect("product");
        println!(
            "o={o} v={v}: property product reference {:+.2e}, singles {:.2e}, doubles {:.2e}",
            got_reference - reference,
            largest_difference(&got_singles, &singles),
            largest_difference(&got_doubles, &doubles)
        );
        assert!((got_reference - reference).abs() < 1e-12);
        assert!(largest_difference(&got_singles, &singles) < 1e-12);
        assert!(largest_difference(&got_doubles, &doubles) < 1e-12);
    }
}

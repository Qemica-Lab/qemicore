//! An independent dense implementation of the multireference perturbation
//! theories, for systems small enough to hold every operator as a matrix
//! over the full determinant space.
//!
//! Nothing here is shared with the library's evaluation. Determinants are
//! pairs of alpha and beta occupation strings (the library interleaves the
//! spins); operators are built from the spin-free generators `E_pq` as
//! sparse matrices (the library applies ladder operators to bit strings);
//! the Hamiltonian is `Σ h_pq E_pq + ½ Σ (pq|rs)(E_pq E_rs − δ_qr E_ps)`;
//! the first-order interacting space is the span of *every* `E_pq E_rs|0⟩`
//! over all four indices with the active space projected out, orthonormalised
//! by Gram–Schmidt (the library lists eight classes of functions and
//! diagonalises overlap matrices); the orbitals are used as given, with the
//! full core and external Fock blocks in the Dyall Hamiltonian (the library
//! rotates to semicanonical orbitals); and linear systems are solved by
//! elimination (the library diagonalises).

#![allow(
    dead_code,
    reason = "each test target uses the part of this module it needs"
)]

use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{ActiveHamiltonian, ActiveSpace};
use qemicore_corr::ao2mo;
use qemicore_corr::casci::Sector;
use qemicore_tensor::dense::Matrix;

/// One- and two-electron integrals over the orbitals `coefficients`, with a
/// zero constant: what the perturbation theories take.
pub(crate) fn orbital_hamiltonian(
    ctx: &Ctx,
    core: &Matrix<f64>,
    eri: &[f64],
    coefficients: &Matrix<f64>,
) -> ActiveHamiltonian {
    ActiveHamiltonian {
        one_body: ao2mo::one_electron(core, coefficients).expect("one-electron transform"),
        two_body: ao2mo::full(ctx, eri, coefficients).expect("two-electron transform"),
        core_energy: 0.0,
    }
}

/// A deterministic stream of numbers in `(−1, 1)`.
pub(crate) struct Stream(pub(crate) u64);

impl Stream {
    pub(crate) fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64 / (1_u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// Write `value` to `(pq|rs)` and its seven images under the symmetries of
/// real orbitals.
pub(crate) fn set_symmetric(g: &mut [f64], n: usize, [p, q, r, s]: [usize; 4], value: f64) {
    for [a, b, c, d] in [
        [p, q, r, s],
        [q, p, r, s],
        [p, q, s, r],
        [q, p, s, r],
        [r, s, p, q],
        [s, r, p, q],
        [r, s, q, p],
        [s, r, q, p],
    ] {
        g[((a * n + b) * n + c) * n + d] = value;
    }
}

/// Dense row-major square matrix over the determinant space.
#[derive(Clone)]
pub(crate) struct Dense {
    pub(crate) n: usize,
    pub(crate) data: Vec<f64>,
}

impl Dense {
    pub(crate) fn zeros(n: usize) -> Self {
        Self {
            n,
            data: vec![0.0; n * n],
        }
    }

    pub(crate) fn apply(&self, x: &[f64]) -> Vec<f64> {
        self.data
            .chunks(self.n.max(1))
            .take(self.n)
            .map(|row| dot(row, x))
            .collect()
    }

    fn add_scaled(&mut self, factor: f64, other: &Self) {
        for (target, value) in self.data.iter_mut().zip(&other.data) {
            *target += factor * value;
        }
    }
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// A generator `E_pq` as, per ket, the bras it reaches with their signs.
struct Sparse {
    columns: Vec<Vec<(usize, f64)>>,
}

impl Sparse {
    fn apply(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; x.len()];
        for (ket, targets) in self.columns.iter().enumerate() {
            for &(bra, sign) in targets {
                out[bra] += sign * x[ket];
            }
        }
        out
    }

    fn add_to(&self, factor: f64, dense: &mut Dense) {
        for (ket, targets) in self.columns.iter().enumerate() {
            for &(bra, sign) in targets {
                dense.data[bra * dense.n + ket] += factor * sign;
            }
        }
    }

    /// `out += factor · E · dense`.
    fn left_multiply(&self, factor: f64, dense: &Dense, out: &mut Dense) {
        let n = dense.n;
        for (ket, targets) in self.columns.iter().enumerate() {
            for &(bra, sign) in targets {
                // Row `bra` of the product gains `sign` times row `ket`.
                for column in 0..n {
                    out.data[bra * n + column] += factor * sign * dense.data[ket * n + column];
                }
            }
        }
    }
}

/// The full determinant space of one spin sector, with its generators.
pub(crate) struct Fock {
    pub(crate) orbitals: usize,
    pub(crate) determinants: Vec<(u32, u32)>,
    generators: Vec<Sparse>,
}

fn strings(orbitals: usize, electrons: usize) -> Vec<u32> {
    (0..1_u32 << orbitals)
        .filter(|mask| mask.count_ones() as usize == electrons)
        .collect()
}

/// Move an electron from `q` to `p` in one occupation string.
fn hop(string: u32, p: usize, q: usize) -> Option<(u32, f64)> {
    if string & (1 << q) == 0 {
        return None;
    }
    let without = string & !(1 << q);
    if without & (1 << p) != 0 {
        return None;
    }
    let (low, high) = (p.min(q), p.max(q));
    let between = without & ((1_u32 << high) - 1) & !((1_u32 << (low + 1)) - 1);
    let sign = if between.count_ones().is_multiple_of(2) {
        1.0
    } else {
        -1.0
    };
    Some((without | (1 << p), if p == q { 1.0 } else { sign }))
}

impl Fock {
    pub(crate) fn new(orbitals: usize, alpha: usize, beta: usize) -> Self {
        let mut determinants = Vec::new();
        for &a in &strings(orbitals, alpha) {
            for &b in &strings(orbitals, beta) {
                determinants.push((a, b));
            }
        }
        let index = |det: (u32, u32)| determinants.iter().position(|&d| d == det).expect("det");
        let mut generators = Vec::new();
        for p in 0..orbitals {
            for q in 0..orbitals {
                let columns = determinants
                    .iter()
                    .map(|&(a, b)| {
                        let mut targets = Vec::new();
                        if let Some((moved, sign)) = hop(a, p, q) {
                            targets.push((index((moved, b)), sign));
                        }
                        if let Some((moved, sign)) = hop(b, p, q) {
                            targets.push((index((a, moved)), sign));
                        }
                        targets
                    })
                    .collect();
                generators.push(Sparse { columns });
            }
        }
        Self {
            orbitals,
            determinants,
            generators,
        }
    }

    pub(crate) fn dimension(&self) -> usize {
        self.determinants.len()
    }

    fn generator(&self, p: usize, q: usize) -> &Sparse {
        &self.generators[p * self.orbitals + q]
    }

    /// `E_pq x`.
    pub(crate) fn excite(&self, p: usize, q: usize, x: &[f64]) -> Vec<f64> {
        self.generator(p, q).apply(x)
    }

    /// `Σ f_pq E_pq` over the listed orbital pairs.
    pub(crate) fn one_body(&self, element: impl Fn(usize, usize) -> f64) -> Dense {
        let mut out = Dense::zeros(self.dimension());
        for p in 0..self.orbitals {
            for q in 0..self.orbitals {
                let value = element(p, q);
                if value != 0.0 {
                    self.generator(p, q).add_to(value, &mut out);
                }
            }
        }
        out
    }

    /// `Σ h_pq E_pq + ½ Σ (pq|rs)(E_pq E_rs − δ_qr E_ps)` over the orbitals
    /// `list`, with `h` and `g` indexed by full orbital index.
    pub(crate) fn hamiltonian(
        &self,
        list: &[usize],
        h: impl Fn(usize, usize) -> f64,
        g: impl Fn(usize, usize, usize, usize) -> f64,
    ) -> Dense {
        let mut out = Dense::zeros(self.dimension());
        for &p in list {
            for &q in list {
                let mut one = h(p, q);
                for &r in list {
                    one -= 0.5 * g(p, r, r, q);
                }
                self.generator(p, q).add_to(one, &mut out);
                let mut inner = Dense::zeros(self.dimension());
                for &r in list {
                    for &s in list {
                        self.generator(r, s).add_to(g(p, q, r, s), &mut inner);
                    }
                }
                self.generator(p, q).left_multiply(0.5, &inner, &mut out);
            }
        }
        out
    }
}

/// Lowest eigenpair of a symmetric matrix by shifted power iteration on a
/// small dense matrix; adequate for the few-dozen-dimensional active spaces
/// used here, and independent of the library's eigensolver.
fn lowest(matrix: &Dense) -> (f64, Vec<f64>) {
    let n = matrix.n;
    // Gershgorin upper bound, so that `bound − H` is positive with the
    // ground state on top.
    let bound = (0..n)
        .map(|i| {
            matrix.data[i * n..(i + 1) * n]
                .iter()
                .map(|x| x.abs())
                .sum::<f64>()
        })
        .fold(0.0_f64, f64::max);
    let mut x: Vec<f64> = (0..n).map(|i| 1.0 / (1.0 + i as f64)).collect();
    let mut energy = 0.0;
    for _ in 0..200_000 {
        let hx = matrix.apply(&x);
        let mut y: Vec<f64> = x.iter().zip(&hx).map(|(a, b)| bound * a - b).collect();
        let norm = dot(&y, &y).sqrt();
        for v in &mut y {
            *v /= norm;
        }
        let next = dot(&y, &matrix.apply(&y));
        let done = (next - energy).abs() < 1e-15 * (1.0 + next.abs());
        energy = next;
        x = y;
        if done {
            break;
        }
    }
    // Polish with inverse iteration to remove the slow tail.
    for _ in 0..4 {
        let mut shifted = matrix.clone();
        for i in 0..n {
            shifted.data[i * n + i] -= energy - 1e-7;
        }
        let mut y = solve(&shifted, &x);
        let norm = dot(&y, &y).sqrt();
        for v in &mut y {
            *v /= norm;
        }
        energy = dot(&y, &matrix.apply(&y));
        x = y;
    }
    (energy, x)
}

/// The eigenpair of `matrix` nearest `target`, by inverse iteration from a
/// generic vector: the excited state a library calculation names by its
/// energy, solved here independently of the library's eigensolver.
fn nearest(matrix: &Dense, target: f64) -> (f64, Vec<f64>) {
    let n = matrix.n;
    let mut x: Vec<f64> = (0..n).map(|i| 1.0 / (1.0 + i as f64)).collect();
    let mut energy = target;
    for step in 0..30 {
        // Re-centre once the vector has settled, so the shift stays just
        // off the eigenvalue and the solve stays well posed.
        let shift = if step < 10 { target } else { energy } - 1e-7;
        let mut shifted = matrix.clone();
        for i in 0..n {
            shifted.data[i * n + i] -= shift;
        }
        let mut y = solve(&shifted, &x);
        let norm = dot(&y, &y).sqrt();
        for v in &mut y {
            *v /= norm;
        }
        energy = dot(&y, &matrix.apply(&y));
        x = y;
    }
    (energy, x)
}

/// Solve `A x = b` by Gaussian elimination with partial pivoting.
pub(crate) fn solve(matrix: &Dense, b: &[f64]) -> Vec<f64> {
    let n = matrix.n;
    let mut a = matrix.data.clone();
    let mut x = b.to_vec();
    for column in 0..n {
        let pivot = (column..n)
            .max_by(|&i, &j| a[i * n + column].abs().total_cmp(&a[j * n + column].abs()))
            .expect("pivot");
        if pivot != column {
            for k in 0..n {
                a.swap(column * n + k, pivot * n + k);
            }
            x.swap(column, pivot);
        }
        let diagonal = a[column * n + column];
        for row in column + 1..n {
            let factor = a[row * n + column] / diagonal;
            if factor != 0.0 {
                for k in column..n {
                    a[row * n + k] -= factor * a[column * n + k];
                }
                x[row] -= factor * x[column];
            }
        }
    }
    for column in (0..n).rev() {
        let mut value = x[column];
        for k in column + 1..n {
            value -= a[column * n + k] * x[k];
        }
        x[column] = value / a[column * n + column];
    }
    x
}

/// Everything the dense route computes for one reference.
pub(crate) struct DenseTheory {
    /// Energy of the reference, the Hamiltonian's constant included.
    pub(crate) reference: f64,
    /// Uncontracted NEVPT2: Rayleigh–Schrödinger second order for the Dyall
    /// Hamiltonian over the whole determinant space outside the active space.
    pub(crate) nevpt2_uncontracted: f64,
    /// Partially contracted NEVPT2: the same Hylleraas functional minimised
    /// over the internally contracted first-order space.
    pub(crate) nevpt2_contracted: f64,
    /// CASPT2: the Fock-operator Hylleraas functional minimised over the
    /// internally contracted first-order space.
    pub(crate) caspt2: f64,
    /// Dimension of the internally contracted first-order space found.
    pub(crate) rank: usize,
    /// The Dyall Hamiltonian and the full Hamiltonian, for finite differences.
    pub(crate) dyall: Dense,
    pub(crate) full: Dense,
    /// `Bᵀ(F − E_0)B` and `Bᵀ H|0⟩` over the contracted first-order space.
    pub(crate) fock_projected: Dense,
    pub(crate) coupling: Vec<f64>,
}

impl DenseTheory {
    /// CASPT2 with a real level shift: the shifted energy `Ẽ_2`, and
    /// `⟨Ψ̃₁|Ψ̃₁⟩` for the back-correction `Ẽ_2 − ε⟨Ψ̃₁|Ψ̃₁⟩`.
    pub(crate) fn real_shifted(&self, shift: f64) -> (f64, f64) {
        let mut shifted = self.fock_projected.clone();
        for k in 0..shifted.n {
            shifted.data[k * shifted.n + k] += shift;
        }
        let amplitudes = solve(&shifted, &self.coupling);
        (
            -dot(&self.coupling, &amplitudes),
            dot(&amplitudes, &amplitudes),
        )
    }

    /// CASPT2 with an imaginary level shift: the real part `x` of the
    /// solution of `(A + iε)(x + iy) = −b`, as one real system of twice the
    /// size, in the Hylleraas functional `2bᵀx + xᵀAx` of the unshifted `A`.
    pub(crate) fn imaginary_shifted(&self, shift: f64) -> f64 {
        let k = self.fock_projected.n;
        let mut doubled = Dense::zeros(2 * k);
        for i in 0..k {
            for j in 0..k {
                let value = self.fock_projected.data[i * k + j];
                doubled.data[i * 2 * k + j] = value;
                doubled.data[(k + i) * 2 * k + k + j] = value;
            }
            doubled.data[i * 2 * k + k + i] = -shift;
            doubled.data[(k + i) * 2 * k + i] = shift;
        }
        let mut rhs = vec![0.0; 2 * k];
        for (target, value) in rhs.iter_mut().zip(&self.coupling) {
            *target = -value;
        }
        let x = &solve(&doubled, &rhs)[..k];
        2.0 * dot(&self.coupling, x) + dot(x, &self.fock_projected.apply(x))
    }
}

/// Orthonormalise `vectors` by modified Gram–Schmidt applied twice,
/// discarding what is left with norm under `threshold` of its original.
fn orthonormalise(vectors: Vec<Vec<f64>>, threshold: f64) -> Vec<Vec<f64>> {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for mut vector in vectors {
        let original = dot(&vector, &vector).sqrt();
        if original < 1e-12 {
            continue;
        }
        for _ in 0..2 {
            for kept in &basis {
                let overlap = dot(kept, &vector);
                for (target, value) in vector.iter_mut().zip(kept) {
                    *target -= overlap * value;
                }
            }
        }
        let norm = dot(&vector, &vector).sqrt();
        if norm > threshold * original {
            for x in &mut vector {
                *x /= norm;
            }
            basis.push(vector);
        }
    }
    basis
}

/// `Bᵀ(M − e)B` and `Bᵀ v`.
fn project(basis: &[Vec<f64>], operator: &Dense, origin: f64, v: &[f64]) -> (Dense, Vec<f64>) {
    let k = basis.len();
    let mut projected = Dense::zeros(k);
    for (j, ket) in basis.iter().enumerate() {
        let applied = operator.apply(ket);
        for (i, bra) in basis.iter().enumerate() {
            projected.data[i * k + j] = dot(bra, &applied) - origin * dot(bra, ket);
        }
    }
    (projected, basis.iter().map(|bra| dot(bra, v)).collect())
}

/// `−bᵀ (Bᵀ(M − e)B)⁻¹ b` with `b = Bᵀ v`.
fn hylleraas(basis: &[Vec<f64>], operator: &Dense, origin: f64, v: &[f64]) -> f64 {
    let (projected, b) = project(basis, operator, origin, v);
    -dot(&b, &solve(&projected, &b))
}

/// Evaluate the theories densely. `frozen` core orbitals — the first of the
/// partition's core list — are excluded from every excitation.
pub(crate) fn dense_theory(
    h: &ActiveHamiltonian,
    space: &ActiveSpace,
    sector: Sector,
    frozen: usize,
    threshold: f64,
) -> DenseTheory {
    dense_theory_near(h, space, sector, frozen, threshold, None)
}

/// [`dense_theory`] on the reference whose CAS energy is nearest `target`
/// (electronic, the Hamiltonian's constant included), or on the lowest
/// state for `None`: state-specific theories on an excited state.
#[allow(
    clippy::too_many_lines,
    reason = "one linear derivation from the integrals to the three energies"
)]
pub(crate) fn dense_theory_near(
    h: &ActiveHamiltonian,
    space: &ActiveSpace,
    sector: Sector,
    frozen: usize,
    threshold: f64,
    target: Option<f64>,
) -> DenseTheory {
    let n = h.one_body.rows();
    let core = &space.core;
    let active = &space.active;
    let external: Vec<usize> = (0..n)
        .filter(|p| !core.contains(p) && !active.contains(p))
        .collect();
    let all: Vec<usize> = (0..n).collect();
    let fock_space = Fock::new(n, core.len() + sector.alpha, core.len() + sector.beta);
    let dimension = fock_space.dimension();
    let g = |p: usize, q: usize, r: usize, s: usize| h.two_body[((p * n + q) * n + r) * n + s];
    let one = |p: usize, q: usize| h.one_body.get(p, q);
    let full = fock_space.hamiltonian(&all, one, g);

    // The active space: core full, external empty.
    let core_mask = core.iter().fold(0_u32, |mask, &p| mask | (1 << p));
    let external_mask = external.iter().fold(0_u32, |mask, &p| mask | (1 << p));
    let inside: Vec<usize> = (0..dimension)
        .filter(|&k| {
            let (a, b) = fock_space.determinants[k];
            a & core_mask == core_mask && b & core_mask == core_mask && (a | b) & external_mask == 0
        })
        .collect();
    let mut projected = Dense::zeros(inside.len());
    for (i, &bra) in inside.iter().enumerate() {
        for (j, &ket) in inside.iter().enumerate() {
            projected.data[i * inside.len() + j] = full.data[bra * dimension + ket];
        }
    }
    let (energy, amplitudes) = match target {
        None => lowest(&projected),
        Some(target) => nearest(&projected, target - h.core_energy),
    };
    let mut reference = vec![0.0; dimension];
    for (&k, &c) in inside.iter().zip(&amplitudes) {
        reference[k] = c;
    }

    // Spin-summed density and the generalised Fock matrix.
    let mut density = vec![0.0; n * n];
    for p in 0..n {
        for q in 0..n {
            density[p * n + q] = dot(&reference, &fock_space.excite(p, q, &reference));
        }
    }
    let fock = |p: usize, q: usize| {
        let mut value = one(p, q);
        for r in 0..n {
            for s in 0..n {
                value += density[r * n + s] * (g(p, q, r, s) - 0.5 * g(p, r, s, q));
            }
        }
        value
    };
    let fock_matrix: Vec<f64> = (0..n * n).map(|k| fock(k / n, k % n)).collect();

    // Dyall: Fock inside the core and inside the external space, the
    // core-folded interacting Hamiltonian inside the active space.
    let folded = |p: usize, q: usize| {
        core.iter().fold(one(p, q), |value, &i| {
            value + 2.0 * g(p, q, i, i) - g(p, i, i, q)
        })
    };
    let mut dyall = fock_space.hamiltonian(active, folded, g);
    let block = |p: usize, q: usize| {
        let same = (core.contains(&p) && core.contains(&q))
            || (external.contains(&p) && external.contains(&q));
        if same { fock_matrix[p * n + q] } else { 0.0 }
    };
    dyall.add_scaled(1.0, &fock_space.one_body(block));
    let fock_operator = fock_space.one_body(|p, q| fock_matrix[p * n + q]);

    // H|0⟩ outside the active space.
    let mut interaction = full.apply(&reference);
    for &k in &inside {
        interaction[k] = 0.0;
    }
    // Determinants with a frozen orbital emptied are outside every space.
    let frozen_mask = core[..frozen]
        .iter()
        .fold(0_u32, |mask, &p| mask | (1 << p));
    let allowed: Vec<bool> = fock_space
        .determinants
        .iter()
        .map(|&(a, b)| a & frozen_mask == frozen_mask && b & frozen_mask == frozen_mask)
        .collect();
    let restrict = |vector: &mut Vec<f64>| {
        for (value, &keep) in vector.iter_mut().zip(&allowed) {
            if !keep {
                *value = 0.0;
            }
        }
    };
    restrict(&mut interaction);

    // Uncontracted: solve in the whole outside space.
    let dyall_energy = dot(&reference, &dyall.apply(&reference));
    let outside: Vec<usize> = (0..dimension)
        .filter(|k| !inside.contains(k) && allowed[*k])
        .collect();
    let unit = |k: usize| {
        let mut e = vec![0.0; dimension];
        e[k] = 1.0;
        e
    };
    let outside_basis: Vec<Vec<f64>> = outside.iter().map(|&k| unit(k)).collect();
    let nevpt2_uncontracted = hylleraas(&outside_basis, &dyall, dyall_energy, &interaction);

    // Internally contracted first-order space: every E_pq E_rs|0⟩ over the
    // orbitals that may be touched, active space projected out.
    let touchable: Vec<usize> = (0..n).filter(|p| !core[..frozen].contains(p)).collect();
    let mut functions = Vec::new();
    for &r in &touchable {
        for &s in &touchable {
            let first = fock_space.excite(r, s, &reference);
            if dot(&first, &first) == 0.0 {
                continue;
            }
            let mut single = first.clone();
            for &k in &inside {
                single[k] = 0.0;
            }
            functions.push(single);
            for &p in &touchable {
                for &q in &touchable {
                    let mut second = fock_space.excite(p, q, &first);
                    for &k in &inside {
                        second[k] = 0.0;
                    }
                    functions.push(second);
                }
            }
        }
    }
    let contracted = orthonormalise(functions, threshold);
    let fock_energy = dot(&reference, &fock_operator.apply(&reference));
    let nevpt2_contracted = hylleraas(&contracted, &dyall, dyall_energy, &interaction);
    let (fock_projected, coupling) =
        project(&contracted, &fock_operator, fock_energy, &interaction);
    let caspt2 = -dot(&coupling, &solve(&fock_projected, &coupling));

    DenseTheory {
        reference: energy + h.core_energy,
        nevpt2_uncontracted,
        nevpt2_contracted,
        caspt2,
        rank: contracted.len(),
        dyall,
        full,
        fock_projected,
        coupling,
    }
}

/// Lowest eigenvalue of `H_0 + λ (H − H_0)` over the full determinant space.
pub(crate) fn scaled_ground_energy(theory: &DenseTheory, lambda: f64) -> f64 {
    let mut matrix = theory.dyall.clone();
    for x in &mut matrix.data {
        *x *= 1.0 - lambda;
    }
    matrix.add_scaled(lambda, &theory.full);
    lowest(&matrix).0
}

/// Eigenvalues and eigenvectors (as columns) of a small symmetric matrix by
/// cyclic Jacobi rotations: independent of the library's eigensolver.
pub(crate) fn jacobi(matrix: &Dense) -> (Vec<f64>, Dense) {
    let n = matrix.n;
    let mut a = matrix.data.clone();
    let mut v = Dense::zeros(n);
    for k in 0..n {
        v.data[k * n + k] = 1.0;
    }
    for _ in 0..200 {
        let mut off = 0.0;
        for p in 0..n {
            for q in p + 1..n {
                off += a[p * n + q] * a[p * n + q];
            }
        }
        if off < 1e-30 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + theta.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                for k in 0..n {
                    let (x, y) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * x - s * y;
                    a[k * n + q] = s * x + c * y;
                }
                for k in 0..n {
                    let (x, y) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * x - s * y;
                    a[q * n + k] = s * x + c * y;
                }
                for k in 0..n {
                    let (x, y) = (v.data[k * n + p], v.data[k * n + q]);
                    v.data[k * n + p] = c * x - s * y;
                    v.data[k * n + q] = s * x + c * y;
                }
            }
        }
    }
    ((0..n).map(|k| a[k * n + k]).collect(), v)
}

/// A regulariser of the diagonal denominators, for
/// [`dense_caspt2_options`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum DenseRegulariser {
    None,
    /// `Δ → Δ + ε²/Δ`.
    Imaginary(f64),
    /// `Δ → Δ / (1 − exp(−(|Δ|/ε)^p))` with `(p, ε)`.
    Sigma(i32, f64),
}

/// What [`dense_caspt2_options`] finds.
pub(crate) struct DenseOptions {
    /// Energy of the reference, the Hamiltonian's constant included.
    pub(crate) reference: f64,
    /// `⟨0|H|Ψ₁⟩` of the equations solved.
    pub(crate) shifted: f64,
    /// The Hylleraas functional of the operator without the regulariser.
    pub(crate) corrected: f64,
    /// Dimension of the first-order space kept.
    pub(crate) rank: usize,
    /// Smallest diagonal denominator over every label set.
    pub(crate) smallest_diagonal: f64,
}

/// The reference state and its generalised Fock matrix in one set of
/// orbitals.
struct DenseState {
    energy: f64,
    reference: Vec<f64>,
    inside: Vec<usize>,
    density: Vec<f64>,
    fock: Vec<f64>,
    full: Dense,
}

fn dense_state(
    fock_space: &Fock,
    one: &[f64],
    two: &[f64],
    core: &[usize],
    external: &[usize],
    target: Option<f64>,
) -> DenseState {
    let n = fock_space.orbitals;
    let dimension = fock_space.dimension();
    let all: Vec<usize> = (0..n).collect();
    let g = |p: usize, q: usize, r: usize, s: usize| two[((p * n + q) * n + r) * n + s];
    let full = fock_space.hamiltonian(&all, |p, q| one[p * n + q], g);
    let core_mask = core.iter().fold(0_u32, |mask, &p| mask | (1 << p));
    let external_mask = external.iter().fold(0_u32, |mask, &p| mask | (1 << p));
    let inside: Vec<usize> = (0..dimension)
        .filter(|&k| {
            let (a, b) = fock_space.determinants[k];
            a & core_mask == core_mask && b & core_mask == core_mask && (a | b) & external_mask == 0
        })
        .collect();
    let mut projected = Dense::zeros(inside.len());
    for (i, &bra) in inside.iter().enumerate() {
        for (j, &ket) in inside.iter().enumerate() {
            projected.data[i * inside.len() + j] = full.data[bra * dimension + ket];
        }
    }
    let (energy, amplitudes) = match target {
        None => lowest(&projected),
        Some(target) => nearest(&projected, target),
    };
    let mut reference = vec![0.0; dimension];
    for (&k, &c) in inside.iter().zip(&amplitudes) {
        reference[k] = c;
    }
    let mut density = vec![0.0; n * n];
    for p in 0..n {
        for q in 0..n {
            density[p * n + q] = dot(&reference, &fock_space.excite(p, q, &reference));
        }
    }
    let mut fock = vec![0.0; n * n];
    for p in 0..n {
        for q in 0..n {
            let mut value = one[p * n + q];
            for r in 0..n {
                for s in 0..n {
                    value += density[r * n + s] * (g(p, q, r, s) - 0.5 * g(p, r, s, q));
                }
            }
            fock[p * n + q] = value;
        }
    }
    DenseState {
        energy,
        reference,
        inside,
        density,
        fock,
        full,
    }
}

/// CASPT2 with the IPEA shift and a regulariser of the diagonal
/// denominators, written out as the block-diagonalising formulation defines
/// them and sharing nothing with the library.
///
/// The integrals are rotated to the orbitals that diagonalise the
/// correlated-core, active and external blocks of the generalised Fock
/// matrix, and the reference is solved again in them (the library keeps the
/// active orbitals it is given and rotates the generating functions). For
/// each set of core and external labels the generating functions are built
/// as products of two `E_pq` on the reference — `E_ti E_uv`, `E_at E_uv`,
/// `E_ai E_tu` and `E_ti E_au`, and the sums and differences
/// `E_ti E_uj ± E_ui E_tj`, `E_at E_bu ± E_au E_bt`, `E_ti E_aj ± E_tj E_ai`,
/// `E_at E_bi ± E_bt E_ai`, `E_ai E_bj ± E_aj E_bi` — normalised, and their
/// overlap diagonalised (by Jacobi rotations) with eigenvalues under
/// `threshold` discarded. The IPEA shift is `ε/2` times the occupation
/// count of the module documentation of `mrpt/ipea.rs` on the diagonal of
/// the generating functions. The label set's diagonal block of `F − E_0`
/// plus that shift is diagonalised, its eigenvalues are the diagonal
/// denominators the regulariser replaces, and the whole system — the
/// blocks coupled by the rest of `F` — is solved by elimination.
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "one linear derivation from the integrals to the two energies"
)]
pub(crate) fn dense_caspt2_options(
    h: &ActiveHamiltonian,
    space: &ActiveSpace,
    sector: Sector,
    frozen: usize,
    threshold: f64,
    target: Option<f64>,
    ipea: f64,
    regulariser: DenseRegulariser,
) -> DenseOptions {
    let n = h.one_body.rows();
    let core = &space.core;
    let active = &space.active;
    let correlated = &core[frozen..];
    let external: Vec<usize> = (0..n)
        .filter(|p| !core.contains(p) && !active.contains(p))
        .collect();
    let fock_space = Fock::new(n, core.len() + sector.alpha, core.len() + sector.beta);
    let dimension = fock_space.dimension();
    let one: Vec<f64> = (0..n * n).map(|k| h.one_body.get(k / n, k % n)).collect();
    let target = target.map(|energy| energy - h.core_energy);
    let supplied = dense_state(&fock_space, &one, &h.two_body, core, &external, target);

    // The rotation: each block of the Fock matrix diagonal.
    let mut w = vec![0.0; n * n];
    for &p in &core[..frozen] {
        w[p * n + p] = 1.0;
    }
    for list in [correlated, active.as_slice(), external.as_slice()] {
        let size = list.len();
        let mut block = Dense::zeros(size);
        for (x, &p) in list.iter().enumerate() {
            for (y, &q) in list.iter().enumerate() {
                block.data[x * size + y] =
                    0.5 * (supplied.fock[p * n + q] + supplied.fock[q * n + p]);
            }
        }
        let (_, vectors) = jacobi(&block);
        for (x, &p) in list.iter().enumerate() {
            for (y, &q) in list.iter().enumerate() {
                w[p * n + q] = vectors.data[x * size + y];
            }
        }
    }
    let mut rotated_one = vec![0.0; n * n];
    for p in 0..n {
        for q in 0..n {
            let mut value = 0.0;
            for r in 0..n {
                for s in 0..n {
                    value += w[r * n + p] * one[r * n + s] * w[s * n + q];
                }
            }
            rotated_one[p * n + q] = value;
        }
    }
    // One index at a time.
    let mut two = h.two_body.clone();
    for position in 0..4_u32 {
        let stride = n.pow(3 - position);
        let mut next = vec![0.0; two.len()];
        for (index, &value) in two.iter().enumerate() {
            if value == 0.0 {
                continue;
            }
            let old = (index / stride) % n;
            let base = index - old * stride;
            for new in 0..n {
                next[base + new * stride] += w[old * n + new] * value;
            }
        }
        two = next;
    }
    let state = dense_state(&fock_space, &rotated_one, &two, core, &external, target);
    let reference = &state.reference;
    let occupation = |t: usize| state.density[t * n + t];
    let fock_operator = fock_space.one_body(|p, q| state.fock[p * n + q]);
    let fock_energy = dot(reference, &fock_operator.apply(reference));
    let mut interaction = state.full.apply(reference);
    for &k in &state.inside {
        interaction[k] = 0.0;
    }
    let frozen_mask = core[..frozen]
        .iter()
        .fold(0_u32, |mask, &p| mask | (1 << p));
    for (value, &(a, b)) in interaction.iter_mut().zip(&fock_space.determinants) {
        if a & frozen_mask != frozen_mask || b & frozen_mask != frozen_mask {
            *value = 0.0;
        }
    }

    // The generating functions of every label set, with their shifts.
    let pair = |p: usize, q: usize, r: usize, s: usize| {
        fock_space.excite(p, q, &fock_space.excite(r, s, reference))
    };
    let both = |first: Vec<f64>, second: Vec<f64>, shift: f64| {
        let combine = |sign: f64| -> Vec<f64> {
            first
                .iter()
                .zip(&second)
                .map(|(x, y)| x + sign * y)
                .collect()
        };
        vec![(combine(1.0), shift), (combine(-1.0), shift)]
    };
    let half = 0.5 * ipea;
    let pairs = |list: &[usize]| -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for (x, &p) in list.iter().enumerate() {
            for &q in &list[x..] {
                out.push((p, q));
            }
        }
        out
    };
    let mut groups: Vec<Vec<(Vec<f64>, f64)>> = Vec::new();
    for &(i, j) in &pairs(correlated) {
        for &(a, b) in &pairs(&external) {
            groups.push(both(pair(a, i, b, j), pair(a, j, b, i), 0.0));
        }
        for &a in &external {
            let mut group = Vec::new();
            for &t in active {
                group.extend(both(
                    pair(t, i, a, j),
                    pair(t, j, a, i),
                    half * occupation(t),
                ));
            }
            groups.push(group);
        }
        let mut group = Vec::new();
        for (x, &t) in active.iter().enumerate() {
            for &u in &active[..=x] {
                group.extend(both(
                    pair(t, i, u, j),
                    pair(u, i, t, j),
                    half * (occupation(t) + occupation(u)),
                ));
            }
        }
        groups.push(group);
    }
    for &(a, b) in &pairs(&external) {
        for &i in correlated {
            let mut group = Vec::new();
            for &t in active {
                group.extend(both(
                    pair(a, t, b, i),
                    pair(b, t, a, i),
                    half * (2.0 - occupation(t)),
                ));
            }
            groups.push(group);
        }
        let mut group = Vec::new();
        for (x, &t) in active.iter().enumerate() {
            for &u in &active[..=x] {
                group.extend(both(
                    pair(a, t, b, u),
                    pair(a, u, b, t),
                    half * (4.0 - occupation(t) - occupation(u)),
                ));
            }
        }
        groups.push(group);
    }
    for &i in correlated {
        for &a in &external {
            let mut group = Vec::new();
            for &t in active {
                for &u in active {
                    let shift = half * (2.0 - occupation(u) + occupation(t));
                    group.push((pair(a, i, t, u), shift));
                    group.push((pair(t, i, a, u), shift));
                }
            }
            groups.push(group);
        }
        let mut group = Vec::new();
        for &t in active {
            for &u in active {
                for &v in active {
                    let shift = half * (2.0 - occupation(v) + occupation(t) + occupation(u));
                    group.push((pair(t, i, u, v), shift));
                }
            }
        }
        groups.push(group);
    }
    for &a in &external {
        let mut group = Vec::new();
        for &t in active {
            for &u in active {
                for &v in active {
                    let shift = half * (4.0 - occupation(t) - occupation(v) + occupation(u));
                    group.push((pair(a, t, u, v), shift));
                }
            }
        }
        groups.push(group);
    }

    // Each label set: orthonormal functions and the shift among them.
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut shifts: Vec<(usize, Dense)> = Vec::new();
    for group in groups {
        let mut normalised = Vec::new();
        let mut own = Vec::new();
        for (mut vector, shift) in group {
            let norm_squared = dot(&vector, &vector);
            if norm_squared > 1e-10 {
                let scale = norm_squared.sqrt().recip();
                for x in &mut vector {
                    *x *= scale;
                }
                normalised.push(vector);
                own.push(shift);
            }
        }
        let count = normalised.len();
        if count == 0 {
            continue;
        }
        let mut overlap = Dense::zeros(count);
        for i in 0..count {
            for j in 0..count {
                overlap.data[i * count + j] = dot(&normalised[i], &normalised[j]);
            }
        }
        let (values, vectors) = jacobi(&overlap);
        let kept: Vec<usize> = (0..count).filter(|&k| values[k] > threshold).collect();
        let coefficient = |g: usize, k: usize| vectors.data[g * count + k] / values[k].sqrt();
        let start = basis.len();
        for &k in &kept {
            let mut function = vec![0.0; dimension];
            for (g, vector) in normalised.iter().enumerate() {
                let factor = coefficient(g, k);
                for (value, &x) in function.iter_mut().zip(vector) {
                    *value += factor * x;
                }
            }
            basis.push(function);
        }
        let mut shift = Dense::zeros(kept.len());
        for (x, &k) in kept.iter().enumerate() {
            for (y, &l) in kept.iter().enumerate() {
                shift.data[x * kept.len() + y] = (0..count)
                    .map(|g| coefficient(g, k) * own[g] * coefficient(g, l))
                    .sum();
            }
        }
        shifts.push((start, shift));
    }

    let rank = basis.len();
    let (mut operator, coupling) = project(&basis, &fock_operator, fock_energy, &interaction);
    for (start, shift) in &shifts {
        for x in 0..shift.n {
            for y in 0..shift.n {
                operator.data[(start + x) * rank + start + y] += shift.data[x * shift.n + y];
            }
        }
    }
    // The diagonal denominators, and the regulariser on them.
    let mut regular = operator.clone();
    let mut smallest_diagonal = f64::INFINITY;
    for (start, shift) in &shifts {
        let size = shift.n;
        let mut block = Dense::zeros(size);
        for x in 0..size {
            for y in 0..size {
                block.data[x * size + y] = 0.5
                    * (operator.data[(start + x) * rank + start + y]
                        + operator.data[(start + y) * rank + start + x]);
            }
        }
        let (denominators, vectors) = jacobi(&block);
        for (l, &value) in denominators.iter().enumerate() {
            smallest_diagonal = smallest_diagonal.min(value);
            let image = match regulariser {
                DenseRegulariser::None => value,
                DenseRegulariser::Imaginary(shift) => value + shift * shift / value,
                DenseRegulariser::Sigma(power, parameter) => {
                    value / (1.0 - (-(value.abs() / parameter).powi(power)).exp())
                }
            };
            for x in 0..size {
                for y in 0..size {
                    regular.data[(start + x) * rank + start + y] +=
                        vectors.data[x * size + l] * (image - value) * vectors.data[y * size + l];
                }
            }
        }
    }
    let amplitudes: Vec<f64> = solve(&regular, &coupling).into_iter().map(|x| -x).collect();
    let shifted = dot(&coupling, &amplitudes);
    let corrected = 2.0 * shifted + dot(&amplitudes, &operator.apply(&amplitudes));
    DenseOptions {
        reference: state.energy + h.core_energy,
        shifted,
        corrected,
        rank,
        smallest_diagonal,
    }
}

/// Which multi-state CASPT2 [`dense_multistate`] evaluates.
#[derive(Clone, Copy, Debug)]
pub(crate) enum DenseVariant {
    /// The CAS eigenstates — or the supplied basis of them — each with the
    /// Fock operator of its own density.
    Ms,
    /// The references that diagonalise the state-averaged Fock operator in
    /// the model space, all with that operator.
    Xms,
    /// Those references, each with the Fock operator of the mixture of
    /// their densities weighted by `exp(−ζ ΔE²)`, `ζ` the value held.
    Xdw(f64),
}

/// What [`dense_multistate`] finds.
pub(crate) struct DenseMultiState {
    /// `⟨α|H|β⟩ + ⟨α|H|Ψ₁^β⟩` among the references, row-major, as it comes:
    /// not symmetrised. Electronic, the Hamiltonian's constant included.
    pub(crate) raw: Vec<f64>,
    /// Eigenvalues of its symmetric part, ascending.
    pub(crate) energies: Vec<f64>,
    /// Dimension of each reference's first-order space.
    pub(crate) ranks: Vec<usize>,
}

/// Multi-state CASPT2 over the model space of the CAS eigenstates whose
/// energies (electronic, the constant included) are nearest `targets`,
/// written out over the full determinant space and sharing nothing with the
/// library: each eigenstate by inverse iteration, the densities and Fock
/// matrices from the generators, the model-space Fock matrix diagonalised
/// by Jacobi rotations, each reference's first-order function in the span
/// of every `E_pq E_rs` applied to it with the active space projected out,
/// solved by elimination, and the couplings as `⟨α|H|Ψ₁^β⟩` with the full
/// Hamiltonian matrix. `start`, when given, is a row-major orthogonal
/// matrix whose column `α` is a starting state over the eigenstates.
#[allow(
    clippy::too_many_lines,
    reason = "one linear derivation from the integrals to the effective Hamiltonian"
)]
pub(crate) fn dense_multistate(
    h: &ActiveHamiltonian,
    space: &ActiveSpace,
    sector: Sector,
    targets: &[f64],
    variant: DenseVariant,
    threshold: f64,
    start: Option<&[f64]>,
) -> DenseMultiState {
    let n = h.one_body.rows();
    let count = targets.len();
    let core = &space.core;
    let active = &space.active;
    let external: Vec<usize> = (0..n)
        .filter(|p| !core.contains(p) && !active.contains(p))
        .collect();
    let all: Vec<usize> = (0..n).collect();
    let fock_space = Fock::new(n, core.len() + sector.alpha, core.len() + sector.beta);
    let dimension = fock_space.dimension();
    let g = |p: usize, q: usize, r: usize, s: usize| h.two_body[((p * n + q) * n + r) * n + s];
    let one = |p: usize, q: usize| h.one_body.get(p, q);
    let full = fock_space.hamiltonian(&all, one, g);
    let core_mask = core.iter().fold(0_u32, |mask, &p| mask | (1 << p));
    let external_mask = external.iter().fold(0_u32, |mask, &p| mask | (1 << p));
    let inside: Vec<usize> = (0..dimension)
        .filter(|&k| {
            let (a, b) = fock_space.determinants[k];
            a & core_mask == core_mask && b & core_mask == core_mask && (a | b) & external_mask == 0
        })
        .collect();
    let mut projected = Dense::zeros(inside.len());
    for (i, &bra) in inside.iter().enumerate() {
        for (j, &ket) in inside.iter().enumerate() {
            projected.data[i * inside.len() + j] = full.data[bra * dimension + ket];
        }
    }
    let eigenstates: Vec<Vec<f64>> = targets
        .iter()
        .map(|&target| {
            let (_, amplitudes) = nearest(&projected, target - h.core_energy);
            let mut vector = vec![0.0; dimension];
            for (&k, &c) in inside.iter().zip(&amplitudes) {
                vector[k] = c;
            }
            vector
        })
        .collect();
    let mix = |vectors: &[Vec<f64>], weights: &dyn Fn(usize, usize) -> f64| -> Vec<Vec<f64>> {
        (0..count)
            .map(|j| {
                let mut out = vec![0.0; dimension];
                for (k, vector) in vectors.iter().enumerate() {
                    for (target, &value) in out.iter_mut().zip(vector) {
                        *target += weights(k, j) * value;
                    }
                }
                out
            })
            .collect()
    };
    let density = |vector: &[f64]| -> Vec<f64> {
        (0..n * n)
            .map(|k| dot(vector, &fock_space.excite(k / n, k % n, vector)))
            .collect()
    };
    let fock_of = |density: &[f64]| -> Dense {
        let matrix: Vec<f64> = (0..n * n)
            .map(|k| {
                let (p, q) = (k / n, k % n);
                let mut value = one(p, q);
                for r in 0..n {
                    for s in 0..n {
                        value += density[r * n + s] * (g(p, q, r, s) - 0.5 * g(p, r, s, q));
                    }
                }
                value
            })
            .collect();
        fock_space.one_body(|p, q| matrix[p * n + q])
    };

    let mut references = match start {
        Some(start) => mix(&eigenstates, &|k, j| start[k * count + j]),
        None => eigenstates,
    };
    let mut averaged = None;
    if !matches!(variant, DenseVariant::Ms) {
        let mut mean = vec![0.0; n * n];
        for vector in &references {
            for (target, value) in mean.iter_mut().zip(density(vector)) {
                *target += value / count as f64;
            }
        }
        let operator = fock_of(&mean);
        let mut model = Dense::zeros(count);
        for (j, ket) in references.iter().enumerate() {
            let image = operator.apply(ket);
            for (i, bra) in references.iter().enumerate() {
                model.data[i * count + j] = dot(bra, &image);
            }
        }
        let (values, vectors) = jacobi(&model);
        let mut order: Vec<usize> = (0..count).collect();
        order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
        references = mix(&references, &|k, j| vectors.data[k * count + order[j]]);
        averaged = Some(operator);
    }
    let densities: Vec<Vec<f64>> = references.iter().map(|vector| density(vector)).collect();
    let images: Vec<Vec<f64>> = references.iter().map(|vector| full.apply(vector)).collect();
    let energy = |j: usize| dot(&references[j], &images[j]);

    let touchable: Vec<usize> = (0..n).collect();
    let mut raw = vec![0.0; count * count];
    let mut ranks = Vec::new();
    for j in 0..count {
        let own;
        let operator = match (variant, &averaged) {
            (DenseVariant::Xms, Some(operator)) => operator,
            (DenseVariant::Xdw(exponent), _) => {
                let terms: Vec<f64> = (0..count)
                    .map(|b| (-exponent * (energy(j) - energy(b)).powi(2)).exp())
                    .collect();
                let sum: f64 = terms.iter().sum();
                let mut mixed = vec![0.0; n * n];
                for (term, density) in terms.iter().zip(&densities) {
                    for (target, value) in mixed.iter_mut().zip(density) {
                        *target += term / sum * value;
                    }
                }
                own = fock_of(&mixed);
                &own
            }
            _ => {
                own = fock_of(&densities[j]);
                &own
            }
        };
        let reference = &references[j];
        let mut interaction = images[j].clone();
        for &k in &inside {
            interaction[k] = 0.0;
        }
        let mut functions = Vec::new();
        for &r in &touchable {
            for &s in &touchable {
                let first = fock_space.excite(r, s, reference);
                if dot(&first, &first) == 0.0 {
                    continue;
                }
                let mut single = first.clone();
                for &k in &inside {
                    single[k] = 0.0;
                }
                functions.push(single);
                for &p in &touchable {
                    for &q in &touchable {
                        let mut second = fock_space.excite(p, q, &first);
                        for &k in &inside {
                            second[k] = 0.0;
                        }
                        functions.push(second);
                    }
                }
            }
        }
        let contracted = orthonormalise(functions, threshold);
        let zeroth = dot(reference, &operator.apply(reference));
        let (matrix, coupling) = project(&contracted, operator, zeroth, &interaction);
        let amplitudes = solve(&matrix, &coupling);
        let mut first_order = vec![0.0; dimension];
        for (amplitude, function) in amplitudes.iter().zip(&contracted) {
            for (target, &value) in first_order.iter_mut().zip(function) {
                *target -= amplitude * value;
            }
        }
        ranks.push(contracted.len());
        for i in 0..count {
            raw[i * count + j] = dot(&references[i], &images[j])
                + dot(&images[i], &first_order)
                + if i == j { h.core_energy } else { 0.0 };
        }
    }
    let mut symmetric = Dense::zeros(count);
    for i in 0..count {
        for j in 0..count {
            symmetric.data[i * count + j] = 0.5 * (raw[i * count + j] + raw[j * count + i]);
        }
    }
    let (mut energies, _) = jacobi(&symmetric);
    energies.sort_by(f64::total_cmp);
    DenseMultiState {
        raw,
        energies,
        ranks,
    }
}

/// What [`dense_quasidegenerate`] finds.
pub(crate) struct DenseQuasiDegenerate {
    /// `δ_IJ E_J + ⟨I|H|Ψ₁ᴶ⟩` over the states, row-major, as it comes: not
    /// symmetrised. Electronic, the Hamiltonian's constant included.
    pub(crate) raw: Vec<f64>,
    /// Eigenvalues of its symmetric part, ascending.
    pub(crate) energies: Vec<f64>,
}

/// Quasi-degenerate partially contracted NEVPT2 over the CAS eigenstates
/// whose energies (electronic, the constant included) are nearest
/// `targets`, written out over the full determinant space and sharing
/// nothing with the library: each state by inverse iteration, its Dyall
/// Hamiltonian from its own density with the full core and external Fock
/// blocks in the orbitals as given, its first-order function by
/// elimination in the span of every `E_pq E_rs` on the state with the
/// active space projected out, and the couplings `⟨I|H|Ψ₁ᴶ⟩` with the full
/// Hamiltonian matrix.
#[allow(
    clippy::too_many_lines,
    reason = "one linear derivation from the integrals to the effective Hamiltonian"
)]
pub(crate) fn dense_quasidegenerate(
    h: &ActiveHamiltonian,
    space: &ActiveSpace,
    sector: Sector,
    targets: &[f64],
    threshold: f64,
) -> DenseQuasiDegenerate {
    let n = h.one_body.rows();
    let count = targets.len();
    let core = &space.core;
    let active = &space.active;
    let external: Vec<usize> = (0..n)
        .filter(|p| !core.contains(p) && !active.contains(p))
        .collect();
    let all: Vec<usize> = (0..n).collect();
    let fock_space = Fock::new(n, core.len() + sector.alpha, core.len() + sector.beta);
    let dimension = fock_space.dimension();
    let g = |p: usize, q: usize, r: usize, s: usize| h.two_body[((p * n + q) * n + r) * n + s];
    let one = |p: usize, q: usize| h.one_body.get(p, q);
    let full = fock_space.hamiltonian(&all, one, g);
    let core_mask = core.iter().fold(0_u32, |mask, &p| mask | (1 << p));
    let external_mask = external.iter().fold(0_u32, |mask, &p| mask | (1 << p));
    let inside: Vec<usize> = (0..dimension)
        .filter(|&k| {
            let (a, b) = fock_space.determinants[k];
            a & core_mask == core_mask && b & core_mask == core_mask && (a | b) & external_mask == 0
        })
        .collect();
    let mut projected = Dense::zeros(inside.len());
    for (i, &bra) in inside.iter().enumerate() {
        for (j, &ket) in inside.iter().enumerate() {
            projected.data[i * inside.len() + j] = full.data[bra * dimension + ket];
        }
    }
    let states: Vec<Vec<f64>> = targets
        .iter()
        .map(|&target| {
            let (_, amplitudes) = nearest(&projected, target - h.core_energy);
            let mut vector = vec![0.0; dimension];
            for (&k, &c) in inside.iter().zip(&amplitudes) {
                vector[k] = c;
            }
            vector
        })
        .collect();
    let images: Vec<Vec<f64>> = states.iter().map(|vector| full.apply(vector)).collect();
    let folded = |p: usize, q: usize| {
        core.iter().fold(one(p, q), |value, &i| {
            value + 2.0 * g(p, q, i, i) - g(p, i, i, q)
        })
    };

    let mut raw = vec![0.0; count * count];
    for j in 0..count {
        let state = &states[j];
        let density: Vec<f64> = (0..n * n)
            .map(|k| dot(state, &fock_space.excite(k / n, k % n, state)))
            .collect();
        let fock: Vec<f64> = (0..n * n)
            .map(|k| {
                let (p, q) = (k / n, k % n);
                let mut value = one(p, q);
                for r in 0..n {
                    for s in 0..n {
                        value += density[r * n + s] * (g(p, q, r, s) - 0.5 * g(p, r, s, q));
                    }
                }
                value
            })
            .collect();
        let mut dyall = fock_space.hamiltonian(active, folded, g);
        let block = |p: usize, q: usize| {
            let same = (core.contains(&p) && core.contains(&q))
                || (external.contains(&p) && external.contains(&q));
            if same { fock[p * n + q] } else { 0.0 }
        };
        dyall.add_scaled(1.0, &fock_space.one_body(block));
        let zeroth = dot(state, &dyall.apply(state));
        let mut interaction = images[j].clone();
        for &k in &inside {
            interaction[k] = 0.0;
        }
        let mut functions = Vec::new();
        for r in 0..n {
            for s in 0..n {
                let first = fock_space.excite(r, s, state);
                if dot(&first, &first) == 0.0 {
                    continue;
                }
                let mut single = first.clone();
                for &k in &inside {
                    single[k] = 0.0;
                }
                functions.push(single);
                for p in 0..n {
                    for q in 0..n {
                        let mut second = fock_space.excite(p, q, &first);
                        for &k in &inside {
                            second[k] = 0.0;
                        }
                        functions.push(second);
                    }
                }
            }
        }
        let basis = orthonormalise(functions, threshold);
        let (matrix, coupling) = project(&basis, &dyall, zeroth, &interaction);
        let amplitudes = solve(&matrix, &coupling);
        let mut first_order = vec![0.0; dimension];
        for (amplitude, function) in amplitudes.iter().zip(&basis) {
            for (target, &value) in first_order.iter_mut().zip(function) {
                *target -= amplitude * value;
            }
        }
        for i in 0..count {
            raw[i * count + j] = dot(&images[i], &first_order)
                + if i == j {
                    dot(state, &images[j]) + h.core_energy
                } else {
                    0.0
                };
        }
    }
    let mut symmetric = Dense::zeros(count);
    for i in 0..count {
        for j in 0..count {
            symmetric.data[i * count + j] = 0.5 * (raw[i * count + j] + raw[j * count + i]);
        }
    }
    let (mut energies, _) = jacobi(&symmetric);
    energies.sort_by(f64::total_cmp);
    DenseQuasiDegenerate { raw, energies }
}

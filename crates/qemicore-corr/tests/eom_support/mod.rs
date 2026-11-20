//! Shared fixtures for the EOM-CCSD tests: exact excited states by full
//! configuration interaction, and the similarity-transformed Hamiltonian
//! applied by its definition.
//!
//! Nothing here shares code with the implementation under test. Full CI is
//! `sci::hamiltonian_matrix` — Slater–Condon rules over determinants —
//! diagonalised whole. The transformed Hamiltonian is that same matrix
//! between two power series of the cluster operator, which acts on a vector
//! of determinant amplitudes by moving bits.

#![allow(
    dead_code,
    reason = "each test target uses the part of this module it needs"
)]

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveHamiltonian, ActiveSpace};
use qemicore_corr::ao2mo;
use qemicore_corr::casci::Sector;
use qemicore_corr::cc::eom::{self, EomResult, EomSettings, ExcitedState, Spin};
use qemicore_corr::cc::{CcsdResult, CcsdSettings, ccsd};
use qemicore_corr::sci;
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

use crate::cc_support::{Molecular, tight};

/// The position integrals `⟨μ|x|ν⟩`, `⟨μ|y|ν⟩`, `⟨μ|z|ν⟩`.
pub(crate) fn position(ctx: &Ctx, mol: &Molecule, basis: &str) -> [Matrix<f64>; 3] {
    let basis = BasisSet::build(basis, mol).expect("basis");
    let engine = MdEngine::new();
    [Axis::X, Axis::Y, Axis::Z].map(|axis| {
        engine
            .one_electron(
                ctx,
                mol,
                &basis,
                OneElectronOperator::Dipole(axis),
                Derivative::Value,
            )
            .expect("position integrals")
    })
}

/// Convergence tight enough for comparisons at 1e-8 Eh.
pub(crate) fn sharp(singlets: usize, triplets: usize) -> EomSettings {
    EomSettings {
        singlets,
        triplets,
        residual_tolerance: 1e-10,
        energy_tolerance: 1e-12,
        ..EomSettings::default()
    }
}

/// Tightly converged CCSD and then EOM-CCSD on it.
pub(crate) fn excited(
    ctx: &Ctx,
    mol: &Molecular,
    frozen_core: Option<usize>,
    dipole: Option<&[Matrix<f64>; 3]>,
    settings: &EomSettings,
) -> (CcsdResult, EomResult) {
    let ground = ccsd::run(
        ctx,
        &mol.reference(),
        CcsdSettings {
            frozen_core,
            ..tight()
        },
    )
    .expect("ccsd");
    let result = eom::run(ctx, &mol.reference(), &ground, dipole, settings).expect("eom-ccsd");
    (ground, result)
}

/// The states of one spin, in the order the result lists them.
pub(crate) fn of_spin(result: &EomResult, spin: Spin) -> Vec<&ExcitedState> {
    result.states.iter().filter(|s| s.spin == spin).collect()
}

/// Every determinant of the sector over `n` orbitals, ascending.
pub(crate) fn determinants(n: usize, sector: Sector) -> Vec<u64> {
    let alpha_mask = 0x5555_5555_5555_5555_u64;
    (0..1_u64 << (2 * n))
        .filter(|state| {
            (state & alpha_mask).count_ones() as usize == sector.alpha
                && (state & !alpha_mask).count_ones() as usize == sector.beta
        })
        .collect()
}

/// The Hamiltonian over the orbitals outside `frozen` core orbitals.
pub(crate) fn active_hamiltonian(ctx: &Ctx, mol: &Molecular, frozen: usize) -> ActiveHamiltonian {
    let space = ActiveSpace {
        core: (0..frozen).collect(),
        active: (frozen..mol.nmo()).collect(),
        electrons: 2 * (mol.occupied - frozen),
    };
    active::hamiltonian(ctx, &mol.core, &mol.eri, &mol.coefficients, &space)
        .expect("active Hamiltonian")
}

/// Every eigenstate of one `(N_α, N_β)` sector.
pub(crate) struct FullCi {
    pub(crate) orbitals: usize,
    pub(crate) determinants: Vec<u64>,
    /// Eigenvalues, ascending, without the core energy.
    pub(crate) energies: Vec<f64>,
    /// Eigenvectors in columns.
    pub(crate) vectors: Matrix<f64>,
    /// `⟨S²⟩` of each eigenvector.
    pub(crate) spin_squared: Vec<f64>,
}

impl FullCi {
    pub(crate) fn solve(ctx: &Ctx, h: &ActiveHamiltonian, sector: Sector) -> Self {
        let orbitals = h.one_body.rows();
        let determinants = determinants(orbitals, sector);
        let matrix = sci::hamiltonian_matrix(ctx, h, sector, &determinants).expect("matrix");
        let (energies, vectors) = linalg::eigh(ctx, &matrix).expect("eigh");
        let spin_squared = (0..energies.len())
            .map(|k| {
                sci::spin_squared(ctx, orbitals, &determinants, vectors.column(k)).expect("spin")
            })
            .collect();
        Self {
            orbitals,
            determinants,
            energies,
            vectors,
            spin_squared,
        }
    }

    /// The energies of the eigenstates with `S(S+1) = target`, ascending.
    /// Panics on a state of mixed spin, which would mean an accidental
    /// degeneracy between spins that the test geometry should avoid.
    pub(crate) fn of_spin(&self, target: f64) -> Vec<(usize, f64)> {
        self.energies
            .iter()
            .zip(&self.spin_squared)
            .enumerate()
            .filter_map(|(k, (energy, s2))| {
                let nearest = [0.0, 2.0, 6.0, 12.0]
                    .into_iter()
                    .find(|x| (s2 - x).abs() < 1e-6)
                    .unwrap_or_else(|| panic!("state {k} has <S^2> = {s2}"));
                ((nearest - target).abs() < 0.5).then_some((k, *energy))
            })
            .collect()
    }
}

/// The matrix of a one-electron operator over a sector's determinants, from
/// its matrix over the active orbitals: the Slater–Condon rules again, with
/// no two-electron part.
pub(crate) fn one_electron_matrix(
    ctx: &Ctx,
    operator: &Matrix<f64>,
    sector: Sector,
    determinants: &[u64],
) -> Matrix<f64> {
    let n = operator.rows();
    let h = ActiveHamiltonian {
        one_body: operator.clone(),
        two_body: vec![0.0; n.pow(4)],
        core_energy: 0.0,
    };
    sci::hamiltonian_matrix(ctx, &h, sector, determinants).expect("operator matrix")
}

/// The position operators over the orbitals outside `frozen`, in the
/// molecular-orbital basis.
pub(crate) fn position_mo(
    mol: &Molecular,
    position: &[Matrix<f64>; 3],
    frozen: usize,
) -> [Matrix<f64>; 3] {
    let nbf = mol.coefficients.rows();
    let n = mol.nmo() - frozen;
    let mut columns = Vec::with_capacity(nbf * n);
    for p in frozen..mol.nmo() {
        columns.extend_from_slice(mol.coefficients.column(p));
    }
    let active = Matrix::from_col_major(nbf, n, columns).expect("orbitals");
    [0, 1, 2].map(|k| ao2mo::one_electron(&position[k], &active).expect("transform"))
}

/// Exact oscillator strengths from the ground state of a full CI sector to
/// each of the listed eigenstates: `f = (2/3) ω |⟨Ψ₀|r|Ψ_n⟩|²`.
pub(crate) fn exact_strengths(
    ctx: &Ctx,
    ci: &FullCi,
    sector: Sector,
    position: &[Matrix<f64>; 3],
    states: &[usize],
) -> Vec<f64> {
    let d = ci.determinants.len();
    let operators: Vec<Matrix<f64>> = position
        .iter()
        .map(|r| one_electron_matrix(ctx, r, sector, &ci.determinants))
        .collect();
    states
        .iter()
        .map(|&k| {
            let mut squared = 0.0;
            for operator in &operators {
                let mut moment = 0.0;
                for row in 0..d {
                    for col in 0..d {
                        moment += ci.vectors.get(row, 0)
                            * operator.get(row, col)
                            * ci.vectors.get(col, k);
                    }
                }
                squared += moment * moment;
            }
            2.0 / 3.0 * (ci.energies[k] - ci.energies[0]) * squared
        })
        .collect()
}

/// Sum the values of states whose energies agree within `window`: a
/// quantity defined per degenerate level rather than per arbitrary member.
pub(crate) fn by_level(energies: &[f64], values: &[f64], window: f64) -> Vec<(f64, f64)> {
    let mut levels: Vec<(f64, f64)> = Vec::new();
    for (energy, value) in energies.iter().zip(values) {
        match levels.last_mut() {
            Some((level, sum)) if (energy - *level).abs() < window => *sum += value,
            _ => levels.push((*energy, *value)),
        }
    }
    levels
}

/// A fermion operator on an occupation string: the new string and the sign
/// from the occupied spin orbitals below it, or `None` when it annihilates.
fn fermion(state: u64, orbital: usize, create: bool) -> Option<(u64, f64)> {
    let bit = 1_u64 << orbital;
    if (state & bit != 0) == create {
        return None;
    }
    let below = (state & (bit - 1)).count_ones();
    Some((
        state ^ bit,
        if below.is_multiple_of(2) { 1.0 } else { -1.0 },
    ))
}

/// `amplitude · c†_{create[0]} c†_{create[1]} … a_{annihilate[1]} a_{annihilate[0]}`
/// — one or two of each.
#[derive(Debug, Clone)]
struct Excitation {
    amplitude: f64,
    annihilate: Vec<usize>,
    create: Vec<usize>,
}

impl Excitation {
    fn act(&self, state: u64) -> Option<(u64, f64)> {
        let mut current = (state, self.amplitude);
        for &p in &self.annihilate {
            let (next, sign) = fermion(current.0, p, false)?;
            current = (next, current.1 * sign);
        }
        for &p in self.create.iter().rev() {
            let (next, sign) = fermion(current.0, p, true)?;
            current = (next, current.1 * sign);
        }
        Some(current)
    }
}

/// The singles and doubles of an operator, from amplitudes over spin
/// orbitals: `single(i, a)` multiplies `a† i`, `double(i, j, a, b)`
/// multiplies `a† b† j i`, and each distinct double (`i < j`, `a < b`) is
/// listed once. Occupied spin orbital `i` is bit `i`; virtual `a` is bit
/// `2o + a`.
fn excitations(
    o: usize,
    v: usize,
    single: impl Fn(usize, usize) -> f64,
    double: impl Fn(usize, usize, usize, usize) -> f64,
) -> Vec<Excitation> {
    let mut out = Vec::new();
    for i in 0..2 * o {
        for a in 0..2 * v {
            out.push(Excitation {
                amplitude: single(i, a),
                annihilate: vec![i],
                create: vec![2 * o + a],
            });
            for j in i + 1..2 * o {
                for b in a + 1..2 * v {
                    out.push(Excitation {
                        amplitude: double(i, j, a, b),
                        annihilate: vec![i, j],
                        create: vec![2 * o + a, 2 * o + b],
                    });
                }
            }
        }
    }
    out.retain(|e| e.amplitude != 0.0);
    out
}

/// `e^{−T} H e^{T}` over the `M_S = 0` determinants of the correlated
/// orbitals, applied by definition.
pub(crate) struct Transformed {
    o: usize,
    v: usize,
    determinants: Vec<u64>,
    hamiltonian: Matrix<f64>,
    cluster: Vec<Excitation>,
    reference: u64,
    /// The core's electronic energy, which the matrix does not contain.
    pub(crate) core_energy: f64,
}

impl Transformed {
    pub(crate) fn new(ctx: &Ctx, mol: &Molecular, ground: &CcsdResult) -> Self {
        let (o, v) = (ground.active_occupied, ground.virtuals);
        let h = active_hamiltonian(ctx, mol, ground.frozen_core);
        let sector = Sector { alpha: o, beta: o };
        let determinants = determinants(o + v, sector);
        let hamiltonian = sci::hamiltonian_matrix(ctx, &h, sector, &determinants).expect("matrix");
        // The closed-shell amplitudes over spin orbitals 2p + σ.
        let t1 = |i: usize, a: usize| -> f64 {
            if i % 2 == a % 2 {
                ground.t1[(i / 2) * v + a / 2]
            } else {
                0.0
            }
        };
        let spatial =
            |i: usize, j: usize, a: usize, b: usize| ground.t2[((i * o + j) * v + a) * v + b];
        let t2 = |i: usize, j: usize, a: usize, b: usize| -> f64 {
            let mut value = 0.0;
            if i % 2 == a % 2 && j % 2 == b % 2 {
                value += spatial(i / 2, j / 2, a / 2, b / 2);
            }
            if i % 2 == b % 2 && j % 2 == a % 2 {
                value -= spatial(i / 2, j / 2, b / 2, a / 2);
            }
            value
        };
        Self {
            o,
            v,
            determinants,
            hamiltonian,
            cluster: excitations(o, v, t1, t2),
            reference: (1_u64 << (2 * o)) - 1,
            core_energy: h.core_energy,
        }
    }

    fn index(&self, state: u64) -> usize {
        self.determinants.binary_search(&state).expect("in sector")
    }

    fn act(&self, operator: &[Excitation], vector: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; vector.len()];
        for (&state, &amplitude) in self.determinants.iter().zip(vector) {
            if amplitude == 0.0 {
                continue;
            }
            for excitation in operator {
                if let Some((next, value)) = excitation.act(state) {
                    out[self.index(next)] += value * amplitude;
                }
            }
        }
        out
    }

    /// `e^{sign·T} vector`: the series ends when a power of `T` has excited
    /// every electron it can.
    fn exponential(&self, sign: f64, vector: &[f64]) -> Vec<f64> {
        let mut out = vector.to_vec();
        let mut term = vector.to_vec();
        for order in 1..=4 * self.o + 2 {
            term = self.act(&self.cluster, &term);
            let scale = sign / order as f64;
            for x in &mut term {
                *x *= scale;
            }
            if term.iter().all(|x| *x == 0.0) {
                return out;
            }
            for (acc, x) in out.iter_mut().zip(&term) {
                *acc += x;
            }
        }
        panic!("the series for exp(T) did not terminate");
    }

    /// `e^{−T} O e^{T} vector` for an operator given as a matrix over the
    /// determinants.
    fn transformed(&self, operator: &Matrix<f64>, vector: &[f64]) -> Vec<f64> {
        let right = self.exponential(1.0, vector);
        let d = right.len();
        let mut middle = vec![0.0; d];
        for (row, slot) in middle.iter_mut().enumerate() {
            let mut acc = 0.0;
            for (col, x) in right.iter().enumerate() {
                acc += operator.get(row, col) * x;
            }
            *slot = acc;
        }
        self.exponential(-1.0, &middle)
    }

    /// `e^{−T} H e^{T} vector`.
    pub(crate) fn apply(&self, vector: &[f64]) -> Vec<f64> {
        self.transformed(&self.hamiltonian, vector)
    }

    /// The reference determinant as a state vector.
    pub(crate) fn reference(&self) -> Vec<f64> {
        let mut vector = vec![0.0; self.determinants.len()];
        vector[self.index(self.reference)] = 1.0;
        vector
    }

    /// Whether a determinant is the reference or a single or double
    /// excitation of it.
    pub(crate) fn in_model_space(&self, index: usize) -> bool {
        (self.determinants[index] & !self.reference).count_ones() <= 2
    }

    /// The state vector `(r₀ + R₁ + R₂)|Φ⟩` of an excited state, built from
    /// the amplitudes the result documents: `singles[i·v + a]` for
    /// `iα → aα`, `doubles[((i·o+j)·v+a)·v+b]` for `iα jβ → aα bβ`, the
    /// β-spin singles equal (singlet) or opposite (triplet), the remaining
    /// mixed-spin doubles by antisymmetry, and the same-spin doubles from
    /// `doubles` (singlet) or `same_spin_doubles` (triplet, with the ββ
    /// ones negated).
    pub(crate) fn state(&self, state: &ExcitedState) -> Vec<f64> {
        let (o, v) = (self.o, self.v);
        let triplet = state.spin == Spin::Triplet;
        let beta = if triplet { -1.0 } else { 1.0 };
        let opposite =
            |i: usize, j: usize, a: usize, b: usize| state.doubles[((i * o + j) * v + a) * v + b];
        let same = |i: usize, j: usize, a: usize, b: usize| {
            if triplet {
                state.same_spin_doubles[((i * o + j) * v + a) * v + b]
            } else {
                opposite(i, j, a, b) - opposite(i, j, b, a)
            }
        };
        let single = |i: usize, a: usize| -> f64 {
            match (i % 2, a % 2) {
                (0, 0) => state.singles[(i / 2) * v + a / 2],
                (1, 1) => beta * state.singles[(i / 2) * v + a / 2],
                _ => 0.0,
            }
        };
        let double = |i: usize, j: usize, a: usize, b: usize| -> f64 {
            let (si, sj, sa, sb) = (i / 2, j / 2, a / 2, b / 2);
            match (i % 2, j % 2, a % 2, b % 2) {
                // iα jβ → aα bβ as stored; the others by exchanging the
                // occupied pair, the virtual pair, or both.
                (0, 1, 0, 1) => opposite(si, sj, sa, sb),
                (0, 1, 1, 0) => -opposite(si, sj, sb, sa),
                (1, 0, 0, 1) => -opposite(sj, si, sa, sb),
                (1, 0, 1, 0) => opposite(sj, si, sb, sa),
                (0, 0, 0, 0) => same(si, sj, sa, sb),
                (1, 1, 1, 1) => beta * same(si, sj, sa, sb),
                _ => 0.0,
            }
        };
        let operator = excitations(o, v, single, double);
        let reference = self.reference();
        let mut vector = self.act(&operator, &reference);
        vector[self.index(self.reference)] = state.r0;
        vector
    }

    /// The largest element of `H̄ R − (E_CCSD + ω) R` over the reference,
    /// singles and doubles, for an excited state of a result whose
    /// ground-state electronic energy is `ground_state_energy`.
    pub(crate) fn defect(&self, state: &ExcitedState, ground_state_energy: f64) -> f64 {
        let vector = self.state(state);
        let image = self.apply(&vector);
        let energy = ground_state_energy - self.core_energy + state.excitation_energy;
        let mut worst = 0.0_f64;
        for (index, (y, x)) in image.iter().zip(&vector).enumerate() {
            if self.in_model_space(index) {
                worst = worst.max((y - energy * x).abs());
            }
        }
        worst
    }

    /// The oscillator strength of an excited state from the definition of
    /// EOM-CC transition moments, with nothing taken from the
    /// implementation but the state's energy and right eigenvector:
    ///
    /// - `H̄` is built as a dense matrix over the reference, singles and
    ///   doubles by applying its definition to each of those determinants;
    /// - `Λ` solves `Λ (H̄ − E) = −η` and the left eigenvector solves
    ///   `L (H̄ − E − ω) = 0`, both by dense elimination (the second by
    ///   inverse iteration), with `L·R = 1`;
    /// - `f = (2/3) ω Σ_k ⟨Φ|(1+Λ) r̄_k R|Φ⟩ ⟨Φ|L r̄_k|Φ⟩` with
    ///   `r̄ = e^{−T} r e^{T}` applied by definition.
    ///
    /// For a state that is not degenerate with another. `position` is the
    /// position operators over the correlated orbitals.
    pub(crate) fn strength(
        &self,
        ctx: &Ctx,
        state: &ExcitedState,
        position: &[Matrix<f64>; 3],
    ) -> f64 {
        let space: Vec<usize> = std::iter::once(self.index(self.reference))
            .chain(
                (0..self.determinants.len())
                    .filter(|&k| self.in_model_space(k) && self.determinants[k] != self.reference),
            )
            .collect();
        let d = space.len();
        let unit = |k: usize| {
            let mut e = vec![0.0; self.determinants.len()];
            e[k] = 1.0;
            e
        };
        // hbar[i][j] = ⟨p_i| H̄ |p_j⟩.
        let mut hbar = vec![vec![0.0; d]; d];
        for (j, &p) in space.iter().enumerate() {
            let image = self.apply(&unit(p));
            for (i, &q) in space.iter().enumerate() {
                hbar[i][j] = image[q];
            }
        }
        let energy = hbar[0][0];
        // (H̄ − E − shift)ᵀ over singles and doubles.
        let shifted = |shift: f64| -> Vec<f64> {
            let m = d - 1;
            let mut matrix = vec![0.0; m * m];
            for i in 0..m {
                for j in 0..m {
                    matrix[i * m + j] = hbar[j + 1][i + 1];
                }
                matrix[i * m + i] -= energy + shift;
            }
            matrix
        };
        let eta: Vec<f64> = (1..d).map(|j| -hbar[0][j]).collect();
        let lambda = solve(shifted(0.0), eta);

        let vector = self.state(state);
        let right: Vec<f64> = space[1..].iter().map(|&p| vector[p]).collect();
        let omega = state.excitation_energy;
        let mut left = right.clone();
        for _ in 0..3 {
            left = solve(shifted(omega + 1e-7), left);
            let overlap: f64 = left.iter().zip(&right).map(|(l, r)| l * r).sum();
            for l in &mut left {
                *l /= overlap;
            }
        }

        let sector = Sector {
            alpha: self.o,
            beta: self.o,
        };
        let mut strength = 0.0;
        for r in position {
            let operator = one_electron_matrix(ctx, r, sector, &self.determinants);
            let on_reference = self.transformed(&operator, &self.reference());
            let on_state = self.transformed(&operator, &vector);
            let mut ground_to_excited = on_state[space[0]];
            let mut excited_to_ground = 0.0;
            for (k, &p) in space[1..].iter().enumerate() {
                ground_to_excited += lambda[k] * on_state[p];
                excited_to_ground += left[k] * on_reference[p];
            }
            strength += ground_to_excited * excited_to_ground;
        }
        2.0 / 3.0 * omega * strength
    }
}

/// Solve the dense system `matrix · x = rhs` (row-major) by elimination
/// with partial pivoting.
fn solve(mut matrix: Vec<f64>, mut rhs: Vec<f64>) -> Vec<f64> {
    let n = rhs.len();
    for col in 0..n {
        let mut pivot = col;
        for row in col + 1..n {
            if matrix[row * n + col].abs() > matrix[pivot * n + col].abs() {
                pivot = row;
            }
        }
        assert!(matrix[pivot * n + col] != 0.0, "singular system");
        for k in 0..n {
            matrix.swap(col * n + k, pivot * n + k);
        }
        rhs.swap(col, pivot);
        for row in col + 1..n {
            let factor = matrix[row * n + col] / matrix[col * n + col];
            for k in col..n {
                matrix[row * n + k] -= factor * matrix[col * n + k];
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    for row in (0..n).rev() {
        let mut acc = rhs[row];
        for k in row + 1..n {
            acc -= matrix[row * n + k] * rhs[k];
        }
        rhs[row] = acc / matrix[row * n + row];
    }
    rhs
}

//! Shared references for the `anharmonic_*` integration tests.
//!
//! Everything here is written from the definitions and shares no code with
//! `qemicore_opt::anharmonic`: ladder matrices from their closed form,
//! product-basis Hamiltonians by Kronecker products, a sinc-DVR on a grid,
//! oscillator wavefunctions by recurrence, and model potentials whose
//! derivatives are known analytically.
#![allow(dead_code)]

use qemicore_common::ctx::Ctx;
use qemicore_common::units::{ELECTRON_MASSES_PER_U, WAVENUMBERS_PER_HARTREE};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_opt::anharmonic::force_field::QuarticForceField;
use qemicore_opt::vibrations::{self, Vibrations};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;

/// Hartree to cm⁻¹.
pub(crate) const CM: f64 = WAVENUMBERS_PER_HARTREE;

// ───────────────────────────── linear algebra ─────────────────────────────

/// Eigenvalues (ascending) and eigenvectors of a symmetric matrix of any
/// scale, by the workspace eigensolver at unit scale.
pub(crate) fn eigen(matrix: &Matrix<f64>) -> (Vec<f64>, Matrix<f64>) {
    let n = matrix.rows();
    let scale = matrix.max_abs().max(f64::MIN_POSITIVE);
    let mut unit = Matrix::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            let mean = 0.5 * (matrix.get(i, j) + matrix.get(j, i)) / scale;
            unit.set(i, j, mean);
            unit.set(j, i, mean);
        }
    }
    let (values, vectors) = eigh(&Ctx::new(), &unit).unwrap();
    (values.into_iter().map(|v| v * scale).collect(), vectors)
}

/// Ascending eigenvalues only.
pub(crate) fn eigenvalues(matrix: &Matrix<f64>) -> Vec<f64> {
    eigen(matrix).0
}

/// Matrix product.
pub(crate) fn mul(a: &Matrix<f64>, b: &Matrix<f64>) -> Matrix<f64> {
    a.matmul(b).unwrap()
}

/// Kronecker product, `a` on the more significant index.
pub(crate) fn kron(a: &Matrix<f64>, b: &Matrix<f64>) -> Matrix<f64> {
    let (ra, ca, rb, cb) = (a.rows(), a.cols(), b.rows(), b.cols());
    let mut out = Matrix::zeros(ra * rb, ca * cb);
    for i in 0..ra {
        for j in 0..ca {
            let scale = a.get(i, j);
            if scale == 0.0 {
                continue;
            }
            for k in 0..rb {
                for l in 0..cb {
                    out.set(i * rb + k, j * cb + l, scale * b.get(k, l));
                }
            }
        }
    }
    out
}

/// `a + factor·b`.
pub(crate) fn add_scaled(a: &Matrix<f64>, factor: f64, b: &Matrix<f64>) -> Matrix<f64> {
    a.axpy(factor, b).unwrap()
}

// ─────────────────────────── oscillator algebra ───────────────────────────

/// `q = (a + a†)/√2` in `n` number states: `⟨k|q|k+1⟩ = √((k+1)/2)`.
pub(crate) fn ladder_q(n: usize) -> Matrix<f64> {
    let mut q = Matrix::zeros(n, n);
    for k in 0..n - 1 {
        let element = (0.5 * (k + 1) as f64).sqrt();
        q.set(k, k + 1, element);
        q.set(k + 1, k, element);
    }
    q
}

/// The `levels × levels` block of the exact `q^power`: the power is taken in
/// a basis `power` levels larger, then cropped.
pub(crate) fn exact_power(levels: usize, power: usize) -> Matrix<f64> {
    let big = ladder_q(levels + power + 1);
    let mut product = Matrix::identity(levels + power + 1);
    for _ in 0..power {
        product = mul(&product, &big);
    }
    let mut out = Matrix::zeros(levels, levels);
    for i in 0..levels {
        for j in 0..levels {
            out.set(i, j, product.get(i, j));
        }
    }
    out
}

/// `coefficient · Π q_mode^power`.
#[derive(Debug, Clone)]
pub(crate) struct Term {
    pub(crate) powers: Vec<(usize, usize)>,
    pub(crate) coefficient: f64,
}

/// The monomials of a force field, `φ / Π n_m!` each, by counting index
/// multiplicities directly.
pub(crate) fn field_terms(field: &QuarticForceField) -> Vec<Term> {
    let modes = field.modes();
    let mut terms = Vec::new();
    let mut push = |indices: &[usize], value: f64| {
        let mut powers = Vec::new();
        let mut symmetry = 1.0;
        for mode in 0..modes {
            let count = indices.iter().filter(|i| **i == mode).count();
            if count > 0 {
                powers.push((mode, count));
                symmetry *= (1..=count).product::<usize>() as f64;
            }
        }
        terms.push(Term {
            powers,
            coefficient: value / symmetry,
        });
    };
    for (indices, value) in field.cubic_terms() {
        push(&indices, value);
    }
    for (indices, value) in field.quartic_terms() {
        push(&indices, value);
    }
    terms
}

/// `Σ ω(n+½) + Σ c Π qⁿ` in the full product basis of `levels[m]` number
/// states per mode, mode 0 most significant, with every factor the exact
/// block of its operator.
pub(crate) fn product_hamiltonian(
    harmonic: &[f64],
    terms: &[Term],
    levels: &[usize],
) -> Matrix<f64> {
    let modes = harmonic.len();
    let embed = |factors: &[(usize, Matrix<f64>)]| {
        let mut out = Matrix::identity(1);
        for (mode, d) in levels.iter().enumerate() {
            let factor = factors
                .iter()
                .find(|(m, _)| *m == mode)
                .map_or_else(|| Matrix::identity(*d), |(_, matrix)| matrix.clone());
            out = kron(&out, &factor);
        }
        out
    };
    let dimension: usize = levels.iter().product();
    let mut h = Matrix::zeros(dimension, dimension);
    for mode in 0..modes {
        let mut number = Matrix::zeros(levels[mode], levels[mode]);
        for n in 0..levels[mode] {
            number.set(n, n, harmonic[mode] * (n as f64 + 0.5));
        }
        h = add_scaled(&h, 1.0, &embed(&[(mode, number)]));
    }
    for term in terms {
        let factors: Vec<_> = term
            .powers
            .iter()
            .map(|(mode, power)| (*mode, exact_power(levels[*mode], *power)))
            .collect();
        h = add_scaled(&h, term.coefficient, &embed(&factors));
    }
    h
}

/// Lowest levels of `(ω/2)p² + V(q)` on a uniform grid, by the Colbert–Miller
/// sinc DVR: `T_ij = (ω/2Δ²)(−1)^{i−j}·{π²/3 if i = j, else 2/(i−j)²}`.
pub(crate) fn sinc_dvr(
    omega: f64,
    potential: impl Fn(f64) -> f64,
    half_width: f64,
    points: usize,
) -> Vec<f64> {
    let spacing = 2.0 * half_width / (points - 1) as f64;
    let mut h = Matrix::zeros(points, points);
    for i in 0..points {
        for j in 0..points {
            let kinetic = if i == j {
                std::f64::consts::PI.powi(2) / 3.0
            } else {
                let gap = i.abs_diff(j) as f64;
                let sign = if i.abs_diff(j) % 2 == 0 { 1.0 } else { -1.0 };
                sign * 2.0 / (gap * gap)
            };
            let mut value = 0.5 * omega * kinetic / (spacing * spacing);
            if i == j {
                value += potential(-half_width + i as f64 * spacing);
            }
            h.set(i, j, value);
        }
    }
    eigenvalues(&h)
}

/// Normalized oscillator functions `φ_0..φ_max` at dimensionless `x`, by the
/// three-term recurrence.
pub(crate) fn oscillator(x: f64, max: usize) -> Vec<f64> {
    let mut values = Vec::with_capacity(max + 1);
    values.push(std::f64::consts::PI.powf(-0.25) * (-0.5 * x * x).exp());
    for n in 0..max {
        let previous = if n == 0 { 0.0 } else { values[n - 1] };
        let next = (2.0 / (n + 1) as f64).sqrt() * x * values[n]
            - (n as f64 / (n + 1) as f64).sqrt() * previous;
        values.push(next);
    }
    values
}

// ──────────────────────────── model molecules ─────────────────────────────

/// A molecule from symbols and positions in bohr.
pub(crate) fn molecule(atoms: &[(&str, [f64; 3])]) -> Molecule {
    let atoms = atoms
        .iter()
        .map(|(symbol, p)| Atom::new(symbol, Point::bohr(p[0], p[1], p[2])).unwrap())
        .collect();
    Molecule::new(atoms, 0, 1).unwrap()
}

/// Positions as plain arrays.
pub(crate) fn positions(mol: &Molecule) -> Vec<[f64; 3]> {
    mol.atoms
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect()
}

/// Tabulated masses in electron masses.
pub(crate) fn masses(mol: &Molecule) -> Vec<f64> {
    qemicore_mol::molecule::masses_u(mol, None)
        .unwrap()
        .into_iter()
        .map(|m| m * ELECTRON_MASSES_PER_U)
        .collect()
}

/// A water-shaped triatomic: O at the origin, two H at 1.81 bohr, 104.5°.
pub(crate) fn water_like() -> Molecule {
    let half = (104.5_f64 / 2.0).to_radians();
    let (x, y) = (1.81 * half.sin(), 1.81 * half.cos());
    molecule(&[
        ("O", [0.0, 0.0, 0.0]),
        ("H", [x, y, 0.0]),
        ("H", [-x, y, 0.0]),
    ])
}

/// An ammonia-shaped pyramid with one H replaced by F and one by Li, so that
/// no two modes are degenerate.
pub(crate) fn pyramid() -> Molecule {
    molecule(&[
        ("N", [0.0, 0.0, 0.2]),
        ("H", [1.77, 0.0, -0.5]),
        ("F", [-1.2, 2.1, -0.6]),
        ("Li", [-1.1, -2.4, -0.9]),
    ])
}

/// A radial pair interaction, as its value and first two derivatives.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Pair {
    /// `½k(r − r₀)²`.
    Harmonic { k: f64, r0: f64 },
    /// `D(1 − e^{−a(r−r₀)})²`.
    Morse { d: f64, a: f64, r0: f64 },
}

impl Pair {
    fn value_slope(self, r: f64) -> (f64, f64) {
        match self {
            Self::Harmonic { k, r0 } => (0.5 * k * (r - r0).powi(2), k * (r - r0)),
            Self::Morse { d, a, r0 } => {
                let e = (-a * (r - r0)).exp();
                (d * (1.0 - e).powi(2), 2.0 * d * a * e * (1.0 - e))
            }
        }
    }

    /// Curvature at the pair's own minimum.
    fn stiffness(self) -> f64 {
        match self {
            Self::Harmonic { k, .. } => k,
            Self::Morse { d, a, .. } => 2.0 * d * a * a,
        }
    }
}

/// A sum of pair interactions: rotationally and translationally invariant,
/// with an analytic gradient, and — when every pair sits at its own minimum —
/// an analytic Hessian.
#[derive(Debug, Clone)]
pub(crate) struct PairSurface {
    pub(crate) pairs: Vec<(usize, usize, Pair)>,
}

impl PairSurface {
    /// Energy (Hartree) and gradient (Hartree/bohr).
    pub(crate) fn evaluate(&self, mol: &Molecule) -> (f64, Vec<[f64; 3]>) {
        let x = positions(mol);
        let mut energy = 0.0;
        let mut gradient = vec![[0.0; 3]; x.len()];
        for (a, b, pair) in &self.pairs {
            let d: [f64; 3] = std::array::from_fn(|axis| x[*b][axis] - x[*a][axis]);
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let (value, slope) = pair.value_slope(r);
            energy += value;
            for axis in 0..3 {
                gradient[*b][axis] += slope * d[axis] / r;
                gradient[*a][axis] -= slope * d[axis] / r;
            }
        }
        (energy, gradient)
    }

    /// The Hessian at a geometry where every pair is at its minimum:
    /// `k·uuᵀ` on the two diagonal blocks and `−k·uuᵀ` between them.
    pub(crate) fn hessian_at_minimum(&self, mol: &Molecule) -> Matrix<f64> {
        let x = positions(mol);
        let mut h = Matrix::zeros(3 * x.len(), 3 * x.len());
        for (a, b, pair) in &self.pairs {
            let d: [f64; 3] = std::array::from_fn(|axis| x[*b][axis] - x[*a][axis]);
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let k = pair.stiffness();
            for p in 0..3 {
                for q in 0..3 {
                    let block = k * d[p] * d[q] / (r * r);
                    for (i, j, sign) in [(a, a, 1.0), (b, b, 1.0), (a, b, -1.0), (b, a, -1.0)] {
                        let (row, col) = (3 * *i + p, 3 * *j + q);
                        h.set(row, col, h.get(row, col) + sign * block);
                    }
                }
            }
        }
        h
    }
}

/// Springs between every pair of atoms at their present separations, with
/// stiffnesses `base·(1 + 0.37·index)`.
pub(crate) fn springs(mol: &Molecule, base: f64) -> PairSurface {
    let x = positions(mol);
    let mut pairs = Vec::new();
    for a in 0..x.len() {
        for b in (a + 1)..x.len() {
            let r = (0..3)
                .map(|axis| (x[b][axis] - x[a][axis]).powi(2))
                .sum::<f64>()
                .sqrt();
            let k = base * (1.0 + 0.37 * pairs.len() as f64);
            pairs.push((a, b, Pair::Harmonic { k, r0: r }));
        }
    }
    PairSurface { pairs }
}

/// The harmonic analysis of a surface's analytic Hessian.
pub(crate) fn modes_of(surface: &PairSurface, mol: &Molecule) -> Vibrations {
    vibrations::run(&Ctx::new(), mol, &surface.hessian_at_minimum(mol)).unwrap()
}

/// A potential that is, by construction, a quartic polynomial (plus optional
/// extra terms) in the rectilinear dimensionless normal coordinates of a
/// given harmonic analysis: every force constant is whatever was typed.
#[derive(Debug, Clone)]
pub(crate) struct NormalCoordinateSurface {
    reference: Vec<[f64; 3]>,
    /// `∂q_i/∂x_a`: `√(ω_i/μ_i)·m_a·d_{i,a}`.
    jacobian: Vec<Vec<[f64; 3]>>,
    harmonic: Vec<f64>,
    /// Monomials in cm⁻¹, of any degree.
    pub(crate) terms: Vec<Term>,
}

impl NormalCoordinateSurface {
    pub(crate) fn new(mol: &Molecule, modes: &Vibrations, terms: Vec<Term>) -> Self {
        let mass = masses(mol);
        let jacobian = modes
            .normal_modes
            .iter()
            .zip(&modes.wavenumbers)
            .map(|(mode, wavenumber)| {
                let scale = (wavenumber / CM / mode.reduced_mass).sqrt();
                mode.displacements
                    .iter()
                    .zip(&mass)
                    .map(|(d, m)| [scale * m * d[0], scale * m * d[1], scale * m * d[2]])
                    .collect()
            })
            .collect();
        Self {
            reference: positions(mol),
            jacobian,
            harmonic: modes.wavenumbers.clone(),
            terms,
        }
    }

    /// Energy (Hartree) and gradient (Hartree/bohr).
    pub(crate) fn evaluate(&self, mol: &Molecule) -> (f64, Vec<[f64; 3]>) {
        let x = positions(mol);
        let q: Vec<f64> = self
            .jacobian
            .iter()
            .map(|row| {
                let mut sum = 0.0;
                for ((dq, now), rest) in row.iter().zip(&x).zip(&self.reference) {
                    for axis in 0..3 {
                        sum += dq[axis] * (now[axis] - rest[axis]);
                    }
                }
                sum
            })
            .collect();
        let mut energy = 0.0;
        let mut slope = vec![0.0; q.len()];
        for (i, w) in self.harmonic.iter().enumerate() {
            energy += 0.5 * w * q[i] * q[i];
            slope[i] += w * q[i];
        }
        for term in &self.terms {
            let mut value = term.coefficient;
            for (mode, power) in &term.powers {
                value *= q[*mode].powi(i32::try_from(*power).unwrap());
            }
            energy += value;
            for (mode, power) in &term.powers {
                let mut derivative = term.coefficient * *power as f64;
                for (other, other_power) in &term.powers {
                    let exponent = if other == mode {
                        *other_power - 1
                    } else {
                        *other_power
                    };
                    derivative *= q[*other].powi(i32::try_from(exponent).unwrap());
                }
                slope[*mode] += derivative;
            }
        }
        let mut gradient = vec![[0.0; 3]; x.len()];
        for (row, dv) in self.jacobian.iter().zip(&slope) {
            for (g, dq) in gradient.iter_mut().zip(row) {
                for axis in 0..3 {
                    g[axis] += dv * dq[axis] / CM;
                }
            }
        }
        (energy / CM, gradient)
    }
}

/// Rotate every position about `axis` (unit) by `angle` and translate.
pub(crate) fn moved(mol: &Molecule, axis: [f64; 3], angle: f64, shift: [f64; 3]) -> Molecule {
    let rotation = rotation_about(axis, angle);
    let atoms = mol
        .atoms
        .iter()
        .map(|atom| {
            let p = [atom.position.x, atom.position.y, atom.position.z];
            let r = apply(&rotation, &p);
            Atom {
                z: atom.z,
                position: Point::bohr(r[0] + shift[0], r[1] + shift[1], r[2] + shift[2]),
            }
        })
        .collect();
    Molecule::new(atoms, mol.charge, mol.multiplicity).unwrap()
}

/// Rodrigues' rotation matrix.
pub(crate) fn rotation_about(axis: [f64; 3], angle: f64) -> [[f64; 3]; 3] {
    let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let u = [axis[0] / norm, axis[1] / norm, axis[2] / norm];
    let (c, s) = (angle.cos(), angle.sin());
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let cross = match (i, j) {
                (0, 1) => -u[2],
                (0, 2) => u[1],
                (1, 0) => u[2],
                (1, 2) => -u[0],
                (2, 0) => -u[1],
                (2, 1) => u[0],
                _ => 0.0,
            };
            let delta = if i == j { 1.0 } else { 0.0 };
            c * delta + s * cross + (1.0 - c) * u[i] * u[j]
        })
    })
}

/// `R·p`.
pub(crate) fn apply(rotation: &[[f64; 3]; 3], p: &[f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| rotation[i][0] * p[0] + rotation[i][1] * p[1] + rotation[i][2] * p[2])
}

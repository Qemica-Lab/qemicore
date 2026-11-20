//! Shared fixtures of the learned-rung tests: a seeded generator, a model
//! chemistry with a known correction, and dense reference algebra written
//! without the code under test.
#![allow(dead_code, clippy::cast_precision_loss)]

use qemicore_common::ctx::Ctx;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use qemicore_uq::learned::calibrate::Domain;
use qemicore_uq::learned::descriptor::Contract;
use qemicore_uq::learned::train::{Gradients, Record, TrainingSet};

/// `SplitMix64` (Steele, Lea and Flood, OOPSLA 2014).
pub(crate) struct SplitMix64(pub(crate) u64);

impl SplitMix64 {
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform on `(0, 1)`.
    pub(crate) fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    /// Uniform on `(low, high)`.
    pub(crate) fn between(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.uniform()
    }

    /// Standard normal by Box–Muller.
    pub(crate) fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// A diatomic model chemistry with an exactly known correction.
///
/// The high level is a Morse curve, `D(1 − e^(−a(r − r₀)))²`; the low level
/// is its harmonic expansion about the minimum, `D a² (r − r₀)²`. Parameters
/// are of the size of a hydrogen halide's, in atomic units.
pub(crate) struct Diatomic;

impl Diatomic {
    pub(crate) const DEPTH: f64 = 0.22;
    pub(crate) const STIFFNESS: f64 = 1.2;
    pub(crate) const MINIMUM: f64 = 1.75;

    pub(crate) fn high(r: f64) -> f64 {
        let e = (-Self::STIFFNESS * (r - Self::MINIMUM)).exp();
        Self::DEPTH * (1.0 - e) * (1.0 - e)
    }

    pub(crate) fn low(r: f64) -> f64 {
        Self::DEPTH * Self::STIFFNESS * Self::STIFFNESS * (r - Self::MINIMUM) * (r - Self::MINIMUM)
    }

    /// `d high / dr`.
    pub(crate) fn high_slope(r: f64) -> f64 {
        let e = (-Self::STIFFNESS * (r - Self::MINIMUM)).exp();
        2.0 * Self::DEPTH * Self::STIFFNESS * e * (1.0 - e)
    }

    /// `d low / dr`.
    pub(crate) fn low_slope(r: f64) -> f64 {
        2.0 * Self::DEPTH * Self::STIFFNESS * Self::STIFFNESS * (r - Self::MINIMUM)
    }

    /// The correction the rung learns.
    pub(crate) fn delta(r: f64) -> f64 {
        Self::high(r) - Self::low(r)
    }
}

pub(crate) fn domain() -> Domain {
    Domain {
        dataset: "morse-vs-harmonic".into(),
        engine: "test".into(),
        low_level: "harmonic".into(),
        high_level: "morse".into(),
        system_class: "diatomic, bond length 1.4 to 3.0 bohr".into(),
    }
}

/// The bond length itself as a one-number descriptor.
pub(crate) fn bond_length_contract() -> Contract {
    Contract {
        name: "bond-length".into(),
        version: 1,
        length: 1,
    }
}

/// A record of the model chemistry at bond length `r`, described by `r`
/// itself, with the gradient along the bond when asked for.
pub(crate) fn bond_record(index: usize, r: f64, gradients: bool) -> Record {
    Record {
        id: format!("r{index}"),
        features: vec![r],
        low: Diatomic::low(r),
        high: Diatomic::high(r),
        gradients: gradients.then(|| Gradients {
            low: vec![Diatomic::low_slope(r)],
            high: vec![Diatomic::high_slope(r)],
            jacobian: vec![1.0],
        }),
        elements: vec![1, 9],
        atoms: 2,
    }
}

/// A training set of the model chemistry at the given bond lengths.
pub(crate) fn bond_set(lengths: &[f64], gradients: bool) -> TrainingSet {
    TrainingSet {
        domain: domain(),
        descriptor: bond_length_contract(),
        records: lengths
            .iter()
            .enumerate()
            .map(|(index, &r)| bond_record(index, r, gradients))
            .collect(),
    }
}

/// `count` bond lengths drawn uniformly from `(low, high)`.
pub(crate) fn draw(rng: &mut SplitMix64, count: usize, low: f64, high: f64) -> Vec<f64> {
    (0..count).map(|_| rng.between(low, high)).collect()
}

/// A dense symmetric matrix from a function of its indices.
pub(crate) fn symmetric(n: usize, entry: impl Fn(usize, usize) -> f64) -> Matrix<f64> {
    let mut matrix = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            matrix.set(i, j, entry(i, j));
        }
    }
    matrix
}

/// `A⁻¹ b` and `ln det A` for a symmetric positive-definite `A`, through its
/// eigendecomposition: a route that shares nothing with a Cholesky factor.
pub(crate) fn solve_by_eigen(matrix: &Matrix<f64>, b: &[f64]) -> (Vec<f64>, f64) {
    let n = b.len();
    let (values, vectors) = linalg::eigh(&Ctx::new(), matrix).expect("eigh");
    let mut solution = vec![0.0; n];
    let mut log_determinant = 0.0;
    for (k, value) in values.iter().enumerate() {
        assert!(
            *value > 0.0,
            "the reference matrix is not positive definite"
        );
        log_determinant += value.ln();
        let column = vectors.column(k);
        let projection: f64 = column.iter().zip(b).map(|(v, x)| v * x).sum();
        for (out, v) in solution.iter_mut().zip(column) {
            *out += v * projection / value;
        }
    }
    (solution, log_determinant)
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// A Morse pair term and its harmonic expansion about the minimum.
#[derive(Clone, Copy)]
pub(crate) struct Pair {
    pub(crate) depth: f64,
    pub(crate) stiffness: f64,
    pub(crate) minimum: f64,
}

impl Pair {
    /// `(high, low, d high/dr, d low/dr)` at `r`.
    pub(crate) fn at(self, r: f64) -> (f64, f64, f64, f64) {
        let e = (-self.stiffness * (r - self.minimum)).exp();
        let x = r - self.minimum;
        let k = self.depth * self.stiffness * self.stiffness;
        (
            self.depth * (1.0 - e) * (1.0 - e),
            k * x * x,
            2.0 * self.depth * self.stiffness * e * (1.0 - e),
            2.0 * k * x,
        )
    }
}

/// A water-like triatomic model chemistry with an exactly known correction:
/// atom 0 is oxygen, atoms 1 and 2 hydrogen. The high level is three Morse
/// pair terms plus a three-body coupling `c·(r₁ − r₀)(r₂ − r₀)(r₃ − r₃₀)`;
/// the low level is the three pairs' harmonic expansions. So `Δ` is not
/// additive in the distances, and it and its Cartesian gradient are closed
/// forms.
pub(crate) struct Triatomic;

impl Triatomic {
    pub(crate) const BOND: Pair = Pair {
        depth: 0.18,
        stiffness: 1.2,
        minimum: 1.8,
    };
    pub(crate) const SPAN: Pair = Pair {
        depth: 0.05,
        stiffness: 1.0,
        minimum: 2.9,
    };
    pub(crate) const COUPLING: f64 = 0.02;
    pub(crate) const ELEMENTS: [u8; 3] = [8, 1, 1];

    /// `(E_low, E_high, ∇E_low, ∇E_high)`, the gradients Cartesian in
    /// atom order.
    pub(crate) fn energies(positions: &[[f64; 3]; 3]) -> (f64, f64, [f64; 9], [f64; 9]) {
        let pairs = [(0, 1, Self::BOND), (0, 2, Self::BOND), (1, 2, Self::SPAN)];
        let distance = |a: usize, b: usize| {
            positions[a]
                .iter()
                .zip(&positions[b])
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        let r: Vec<f64> = pairs.iter().map(|&(a, b, _)| distance(a, b)).collect();
        let (mut low, mut high) = (0.0, 0.0);
        let mut slope_low = [0.0; 3];
        let mut slope_high = [0.0; 3];
        for (index, &(_, _, pair)) in pairs.iter().enumerate() {
            let (h, l, dh, dl) = pair.at(r[index]);
            high += h;
            low += l;
            slope_high[index] += dh;
            slope_low[index] += dl;
        }
        let x = [
            r[0] - Self::BOND.minimum,
            r[1] - Self::BOND.minimum,
            r[2] - Self::SPAN.minimum,
        ];
        high += Self::COUPLING * x[0] * x[1] * x[2];
        slope_high[0] += Self::COUPLING * x[1] * x[2];
        slope_high[1] += Self::COUPLING * x[0] * x[2];
        slope_high[2] += Self::COUPLING * x[0] * x[1];
        let cartesian = |slopes: [f64; 3]| {
            let mut gradient = [0.0; 9];
            for (index, &(a, b, _)) in pairs.iter().enumerate() {
                for axis in 0..3 {
                    let along =
                        slopes[index] * (positions[a][axis] - positions[b][axis]) / r[index];
                    gradient[3 * a + axis] += along;
                    gradient[3 * b + axis] -= along;
                }
            }
            gradient
        };
        (low, high, cartesian(slope_low), cartesian(slope_high))
    }

    /// A geometry with O–H bonds `r1`, `r2` and angle `theta` (radians), in
    /// the xy plane with oxygen at the origin.
    pub(crate) fn place(r1: f64, r2: f64, theta: f64) -> [[f64; 3]; 3] {
        [
            [0.0, 0.0, 0.0],
            [r1, 0.0, 0.0],
            [r2 * theta.cos(), r2 * theta.sin(), 0.0],
        ]
    }

    /// A geometry drawn from the training population and then rotated and
    /// translated at random, so that nothing about it is axis-aligned.
    pub(crate) fn draw(rng: &mut SplitMix64) -> [[f64; 3]; 3] {
        let r1 = rng.between(1.6, 2.1);
        let r2 = rng.between(1.6, 2.1);
        let theta = rng.between(95.0, 115.0).to_radians();
        let rotation = rotation(rng);
        let shift = [
            rng.between(-1.0, 1.0),
            rng.between(-1.0, 1.0),
            rng.between(-1.0, 1.0),
        ];
        let mut placed = Self::place(r1, r2, theta);
        for atom in &mut placed {
            *atom = add(&apply(&rotation, atom), &shift);
        }
        placed
    }
}

/// A uniformly random rotation, from a random unit quaternion.
pub(crate) fn rotation(rng: &mut SplitMix64) -> [[f64; 3]; 3] {
    let mut q = [rng.normal(), rng.normal(), rng.normal(), rng.normal()];
    let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    for x in &mut q {
        *x /= norm;
    }
    let [w, x, y, z] = q;
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

pub(crate) fn apply(rotation: &[[f64; 3]; 3], v: &[f64; 3]) -> [f64; 3] {
    let mut out = [0.0; 3];
    for (row, slot) in rotation.iter().zip(&mut out) {
        *slot = row[0] * v[0] + row[1] * v[1] + row[2] * v[2];
    }
    out
}

pub(crate) fn add(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

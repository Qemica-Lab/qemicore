//! Shared fixtures for the seminumerical-exchange tests and examples of this
//! crate and of `qemicore-scf`: small molecules, and an atom-centred
//! quadrature with the basis evaluated on it.
//!
//! The production grids are `qemicore_dft::grid`'s, a crate above this one.
//! What the kernel and the Fock route need from a grid is points, weights and
//! basis values, so the fixtures build a plain one of the same family here:
//! Becke's fuzzy cells (three iterations, no size adjustment) around every
//! atom, Gauss–Chebyshev radial shells in Becke's mapping, and a
//! Gauss–Legendre × uniform product rule on each sphere, unpruned. It is a
//! caller's grid, labelled as one wherever a result records it.
#![allow(dead_code)]

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::magnetic;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;

/// Bohr per Angstrom, for the geometries quoted in Angstrom below.
const BOHR: f64 = 1.889_726_124_625_8;

fn build(atoms: &[(&str, [f64; 3])], scale: f64) -> Molecule {
    build_charged(atoms, scale, 0, 1)
}

fn build_charged(
    atoms: &[(&str, [f64; 3])],
    scale: f64,
    charge: i32,
    multiplicity: u32,
) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(symbol, r)| {
                Atom::new(
                    symbol,
                    Point::bohr(r[0] * scale, r[1] * scale, r[2] * scale),
                )
                .expect("atom")
            })
            .collect(),
        charge,
        multiplicity,
    )
    .expect("molecule")
}

const WATER: [(&str, [f64; 3]); 3] = [
    ("O", [0.0, 0.0, 0.0]),
    ("H", [0.0, 1.43, 1.11]),
    ("H", [0.0, -1.43, 1.11]),
];

/// Water, in Bohr.
pub(crate) fn water() -> Molecule {
    build(&WATER, 1.0)
}

/// The doublet cation at the neutral geometry.
pub(crate) fn water_cation() -> Molecule {
    build_charged(&WATER, 1.0, 1, 2)
}

/// Ammonia, in Bohr.
pub(crate) fn ammonia() -> Molecule {
    build(
        &[
            ("N", [0.0, 0.0, 0.22]),
            ("H", [0.0, 1.77, -0.51]),
            ("H", [1.533, -0.885, -0.51]),
            ("H", [-1.533, -0.885, -0.51]),
        ],
        1.0,
    )
}

/// Lithium hydride, in Bohr.
pub(crate) fn lithium_hydride() -> Molecule {
    build(&[("Li", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 3.015])], 1.0)
}

/// Anti-ethanol, the `tools/perf-bench` geometry.
pub(crate) fn ethanol() -> Molecule {
    build(
        &[
            ("C", [1.1879, -0.3829, 0.0000]),
            ("C", [0.0000, 0.5526, 0.0000]),
            ("O", [-1.1867, -0.2472, 0.0000]),
            ("H", [-1.9237, 0.3850, 0.0000]),
            ("H", [2.0985, 0.2306, 0.0000]),
            ("H", [1.1184, -1.0093, 0.8869]),
            ("H", [1.1184, -1.0093, -0.8869]),
            ("H", [0.0603, 1.1918, 0.8783]),
            ("H", [0.0603, 1.1918, -0.8783]),
        ],
        BOHR,
    )
}

/// Nodes and weights of the `n`-point Gauss–Legendre rule on `[-1, 1]`, by
/// Newton iteration on the Legendre polynomial.
fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut nodes = vec![0.0; n];
    let mut weights = vec![0.0; n];
    for i in 0..n {
        let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut slope = 1.0;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, x);
            for k in 2..=n {
                let k = k as f64;
                let p2 = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k;
                p0 = p1;
                p1 = p2;
            }
            let value = if n == 1 { x } else { p1 };
            slope = n as f64 * (x * value - p0) / (x * x - 1.0);
            let step = value / slope;
            x -= step;
            if step.abs() < 1e-15 {
                break;
            }
        }
        nodes[i] = x;
        weights[i] = 2.0 / ((1.0 - x * x) * slope * slope);
    }
    (nodes, weights)
}

/// A product rule on the unit sphere exact to `degree`, weights summing to
/// `4π`.
fn sphere(degree: usize) -> Vec<([f64; 3], f64)> {
    let polar = degree / 2 + 1;
    let azimuthal = degree + 1;
    let (nodes, weights) = gauss_legendre(polar);
    let mut out = Vec::with_capacity(polar * azimuthal);
    for (&cos_theta, &w) in nodes.iter().zip(&weights) {
        let sin_theta = (1.0 - cos_theta * cos_theta).sqrt();
        for k in 0..azimuthal {
            let phi = 2.0 * std::f64::consts::PI * (k as f64 + 0.5) / azimuthal as f64;
            out.push((
                [sin_theta * phi.cos(), sin_theta * phi.sin(), cos_theta],
                w * 2.0 * std::f64::consts::PI / azimuthal as f64,
            ));
        }
    }
    out
}

/// Becke's cell function of `owner` at `point`, normalised over the atoms.
fn becke_weight(centres: &[[f64; 3]], owner: usize, point: [f64; 3]) -> f64 {
    let distance = |a: [f64; 3], b: [f64; 3]| {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    };
    let cell = |a: usize| {
        let mut product = 1.0;
        for (b, centre) in centres.iter().enumerate() {
            if b == a {
                continue;
            }
            let mut mu = (distance(point, centres[a]) - distance(point, *centre))
                / distance(centres[a], *centre);
            for _ in 0..3 {
                mu = 1.5 * mu - 0.5 * mu * mu * mu;
            }
            product *= 0.5 * (1.0 - mu);
        }
        product
    };
    let total: f64 = (0..centres.len()).map(cell).sum();
    if total > 0.0 {
        cell(owner) / total
    } else {
        0.0
    }
}

/// An atom-centred quadrature for `mol`: `radial` shells per atom, each a
/// sphere rule exact to `degree`. Points in Bohr, atom by atom, shell by
/// shell.
pub(crate) fn becke_grid(
    mol: &Molecule,
    radial: usize,
    degree: usize,
) -> (Vec<[f64; 3]>, Vec<f64>) {
    let centres: Vec<[f64; 3]> = mol
        .atoms
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect();
    let angular = sphere(degree);
    let mut points = Vec::new();
    let mut weights = Vec::new();
    for (owner, centre) in centres.iter().enumerate() {
        // Hydrogen's shells sit closer in than a heavier atom's.
        let scale = if mol.atoms[owner].z == 1 { 0.8 } else { 1.2 };
        for i in 1..=radial {
            let theta = std::f64::consts::PI * i as f64 / (radial as f64 + 1.0);
            let x = theta.cos();
            let r = scale * (1.0 + x) / (1.0 - x);
            let w_radial =
                std::f64::consts::PI / (radial as f64 + 1.0) * theta.sin() * r * r * 2.0 * scale
                    / (1.0 - x).powi(2);
            for (direction, w_angular) in &angular {
                let point = [
                    centre[0] + r * direction[0],
                    centre[1] + r * direction[1],
                    centre[2] + r * direction[2],
                ];
                let w = w_radial * w_angular * becke_weight(&centres, owner, point);
                points.push(point);
                weights.push(w);
            }
        }
    }
    (points, weights)
}

/// `φ_μ(r_g)`, point-major, in the basis's function order.
pub(crate) fn basis_values(ctx: &Ctx, basis: &BasisSet, points: &[[f64; 3]]) -> Vec<f64> {
    let mut out = Vec::with_capacity(points.len() * basis.n_functions());
    for &point in points {
        out.extend(magnetic::values_at(ctx, basis, point).expect("basis values"));
    }
    out
}

/// A quadrature with the basis on it, owned.
pub(crate) struct Grid {
    pub(crate) points: Vec<[f64; 3]>,
    pub(crate) weights: Vec<f64>,
    pub(crate) values: Vec<f64>,
}

impl Grid {
    pub(crate) fn new(
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        radial: usize,
        degree: usize,
    ) -> Self {
        let (points, weights) = becke_grid(mol, radial, degree);
        let values = basis_values(ctx, basis, &points);
        Self {
            points,
            weights,
            values,
        }
    }

    pub(crate) fn quadrature(&self) -> qemicore_ints::seminumerical_k::batched::Quadrature<'_> {
        qemicore_ints::seminumerical_k::batched::Quadrature {
            points: &self.points,
            weights: &self.weights,
            values: &self.values,
        }
    }
}

/// The analytic overlap of `basis`.
pub(crate) fn overlap(ctx: &Ctx, mol: &Molecule, basis: &BasisSet) -> Matrix<f64> {
    MdEngine::new()
        .one_electron(
            ctx,
            mol,
            basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .expect("overlap")
}

/// A closed-shell density of `occupied` orthonormal orbitals taken from the
/// overlap's orthogonaliser: the right electron count and magnitude without
/// an SCF.
pub(crate) fn model_density(ctx: &Ctx, overlap: &Matrix<f64>, occupied: usize) -> Matrix<f64> {
    let x = qemicore_tensor::linalg::sqrt_inv_sym(ctx, overlap, 1e-10).expect("orthogonaliser");
    let n = overlap.rows();
    let mut density = Matrix::zeros(n, n);
    for mu in 0..n {
        for nu in 0..n {
            let mut acc = 0.0;
            for k in 0..occupied {
                acc += x.get(mu, x.cols() - 1 - k) * x.get(nu, x.cols() - 1 - k);
            }
            density.set(mu, nu, 2.0 * acc);
        }
    }
    density
}

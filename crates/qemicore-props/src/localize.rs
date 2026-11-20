//! Localized occupied orbitals: Boys and Pipek–Mezey.
//!
//! A converged determinant is invariant to rotations among its occupied
//! orbitals, so the canonical orbitals — delocalised, symmetry-adapted — are
//! one choice among many with the same density and energy. A localised set
//! makes the chemistry legible: cores, bonds and lone pairs, each with a
//! centroid and a spread, each assignable to atoms. Two criteria, both
//! maximised by Jacobi sweeps over orbital pairs, each pair rotated by the
//! angle that maximises its share of the functional in closed form:
//!
//! * **Boys** maximises `Σ_i |⟨i|r|i⟩|²`, equivalently minimises the
//!   orbitals' total spread `Σ_i (⟨i|r²|i⟩ − |⟨i|r|i⟩|²)`. It needs the dipole
//!   integrals and nothing else about the atoms.
//! * **Pipek–Mezey** maximises `Σ_i Σ_A q_A(i)²` with `q_A(i)` the Mulliken
//!   population of orbital `i` on atom `A`, so an orbital wants to live on as
//!   few atoms as it can. It keeps σ and π apart where Boys mixes them into
//!   banana bonds.
//!
//! The rotation is within the occupied space only: the density `C Cᵀ` is
//! unchanged to round-off, which the tests hold, and so is every energy.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ints::{Axis, Derivative, IntegralEngine, OneElectronOperator};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

/// Native admission and retained-output lifetime, independent of temporary work.
pub mod owned;

/// Which functional to maximise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scheme {
    /// `Σ_i |⟨i|r|i⟩|²`.
    Boys,
    /// `Σ_i Σ_A q_A(i)²` with Mulliken populations.
    PipekMezey,
}

impl Scheme {
    /// The spelling the job document uses.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Boys => "boys",
            Self::PipekMezey => "pipek-mezey",
        }
    }

    /// Parse a job document's spelling.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for anything but `boys` or `pipek-mezey`.
    pub fn parse(text: &str) -> Result<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "boys" | "foster-boys" => Ok(Self::Boys),
            "pipek-mezey" | "pipek_mezey" | "pm" => Ok(Self::PipekMezey),
            other => Err(QError::InvalidInput {
                field: "task.localize".into(),
                message: format!("unknown localization {other:?}; \"boys\" or \"pipek-mezey\""),
            }),
        }
    }
}

/// Localised occupied orbitals with their descriptors.
#[derive(Debug, Clone)]
pub struct Localized {
    /// The criterion.
    pub scheme: Scheme,
    /// `nbf × nocc`: the localised orbitals, each with its largest coefficient
    /// positive so the phase is reproducible.
    pub coefficients: Matrix<f64>,
    /// `⟨i|r|i⟩` in bohr.
    pub centroids: Vec<[f64; 3]>,
    /// `⟨i|r²|i⟩ − |⟨i|r|i⟩|²` in bohr².
    pub spreads: Vec<f64>,
    /// Mulliken population of each orbital on each atom, summing to one.
    pub populations: Vec<Vec<f64>>,
    /// The functional at the canonical orbitals.
    pub functional_before: f64,
    /// The functional at the localised ones.
    pub functional_after: f64,
    /// Jacobi sweeps taken.
    pub sweeps: usize,
}

/// Convergence: the largest rotation angle in a sweep, radians.
const ANGLE_TOLERANCE: f64 = 1e-9;
/// Sweeps allowed before giving up.
const MAX_SWEEPS: usize = 500;

/// Localise the first `n_occupied` columns of `coefficients`.
///
/// # Errors
/// A shape mismatch as [`QError::InvalidInput`]; the engine's integral
/// failures; [`QError::Numeric`] when the sweeps do not settle.
pub fn localize(
    ctx: &Ctx,
    engine: &dyn IntegralEngine,
    mol: &Molecule,
    basis: &BasisSet,
    coefficients: &Matrix<f64>,
    n_occupied: usize,
    scheme: Scheme,
) -> Result<Localized> {
    let nbf = basis.n_functions();
    if coefficients.rows() != nbf || n_occupied == 0 || n_occupied > coefficients.cols() {
        return Err(QError::InvalidInput {
            field: "props::localize".into(),
            message: format!(
                "{n_occupied} occupied of a {}×{} coefficient matrix over {nbf} functions",
                coefficients.rows(),
                coefficients.cols()
            ),
        });
    }
    let ctx = ctx.child("props/localize");
    let one = |operator: OneElectronOperator| {
        engine.one_electron(&ctx, mol, basis, operator, Derivative::Value)
    };
    let overlap = one(OneElectronOperator::Overlap)?;
    let dipoles = [
        one(OneElectronOperator::Dipole(Axis::X))?,
        one(OneElectronOperator::Dipole(Axis::Y))?,
        one(OneElectronOperator::Dipole(Axis::Z))?,
    ];
    let mut c = Matrix::zeros(nbf, n_occupied);
    for mu in 0..nbf {
        for i in 0..n_occupied {
            c.set(mu, i, coefficients.get(mu, i));
        }
    }
    let atoms = function_atoms(basis);

    // The descriptors: one nocc×nocc matrix per component, rotated along
    // with the orbitals so nothing is rebuilt inside the sweep.
    let mut components: Vec<Matrix<f64>> = match scheme {
        Scheme::Boys => dipoles
            .iter()
            .map(|d| project(d, &c))
            .collect::<Result<_>>()?,
        Scheme::PipekMezey => population_blocks(&overlap, &c, &atoms, mol.atoms.len())?,
    };
    let functional = |components: &[Matrix<f64>]| -> f64 {
        components
            .iter()
            .map(|m| {
                (0..n_occupied)
                    .map(|i| m.get(i, i) * m.get(i, i))
                    .sum::<f64>()
            })
            .sum()
    };
    let functional_before = functional(&components);

    let sweeps = sweep(&ctx, scheme, &mut c, &mut components)?;
    let functional_after = functional(&components);
    fix_phases(&mut c);

    let second: Vec<Matrix<f64>> = [Axis::X, Axis::Y, Axis::Z]
        .iter()
        .map(|&k| one(OneElectronOperator::SecondMoment(k, k)))
        .collect::<Result<_>>()?;
    let (centroids, spreads) = descriptors(&c, &dipoles, &second);
    let population_matrices = population_blocks(&overlap, &c, &atoms, mol.atoms.len())?;
    let populations = (0..n_occupied)
        .map(|i| population_matrices.iter().map(|m| m.get(i, i)).collect())
        .collect();
    Ok(Localized {
        scheme,
        coefficients: c,
        centroids,
        spreads,
        populations,
        functional_before,
        functional_after,
        sweeps,
    })
}

/// Each orbital's centroid `⟨r⟩` and spread `⟨r²⟩ − |⟨r⟩|²`.
fn descriptors(
    c: &Matrix<f64>,
    dipoles: &[Matrix<f64>; 3],
    second: &[Matrix<f64>],
) -> (Vec<[f64; 3]>, Vec<f64>) {
    let nbf = c.rows();
    let mut centroids = Vec::with_capacity(c.cols());
    let mut spreads = Vec::with_capacity(c.cols());
    for i in 0..c.cols() {
        let column = c.column(i);
        let expectation = |m: &Matrix<f64>| -> f64 {
            let mut acc = 0.0;
            for mu in 0..nbf {
                for nu in 0..nbf {
                    acc += column[mu] * m.get(mu, nu) * column[nu];
                }
            }
            acc
        };
        let centroid = [
            expectation(&dipoles[0]),
            expectation(&dipoles[1]),
            expectation(&dipoles[2]),
        ];
        let mut r2 = 0.0;
        for m in second {
            r2 += expectation(m);
        }
        spreads.push(r2 - centroid.iter().map(|x| x * x).sum::<f64>());
        centroids.push(centroid);
    }
    (centroids, spreads)
}

/// Jacobi sweeps until no pair wants to rotate; returns the sweeps taken.
fn sweep(
    ctx: &Ctx,
    scheme: Scheme,
    c: &mut Matrix<f64>,
    components: &mut [Matrix<f64>],
) -> Result<usize> {
    let n_occupied = c.cols();
    let mut sweeps = 0;
    loop {
        ctx.check_cancelled()?;
        let mut largest = 0.0_f64;
        for i in 0..n_occupied {
            for j in (i + 1)..n_occupied {
                // Maximise a cos4θ + b sin4θ over the pair's share of the
                // functional: 4θ = atan2(b, a).
                let (mut a, mut b) = (0.0, 0.0);
                for m in components.iter() {
                    let q = 0.5 * (m.get(i, i) - m.get(j, j));
                    let r = m.get(i, j);
                    a += 0.5 * (q * q - r * r);
                    b += q * r;
                }
                if a.abs() < 1e-30 && b.abs() < 1e-30 {
                    continue;
                }
                let theta = 0.25 * b.atan2(a);
                if theta.abs() < ANGLE_TOLERANCE {
                    continue;
                }
                largest = largest.max(theta.abs());
                let (s, co) = theta.sin_cos();
                rotate_columns(c, i, j, co, s);
                for m in components.iter_mut() {
                    rotate_symmetric(m, i, j, co, s);
                }
            }
        }
        sweeps += 1;
        if largest < ANGLE_TOLERANCE {
            return Ok(sweeps);
        }
        if sweeps >= MAX_SWEEPS {
            return Err(QError::Numeric {
                operation: "props::localize".into(),
                message: format!(
                    "{} localization did not settle in {MAX_SWEEPS} sweeps; the last rotation \
                     was {largest:.2e} rad",
                    scheme.name()
                ),
            });
        }
    }
}

/// `Cᵀ M C` over the occupied columns.
fn project(m: &Matrix<f64>, c: &Matrix<f64>) -> Result<Matrix<f64>> {
    let mc = m.matmul(c)?;
    c.transpose().matmul(&mc)
}

/// One `nocc × nocc` block per atom: `½ Σ_{μ∈A} (C_μi (SC)_μj + C_μj (SC)_μi)`,
/// whose diagonal is the Mulliken population of orbital `i` on atom `A`.
fn population_blocks(
    overlap: &Matrix<f64>,
    c: &Matrix<f64>,
    atoms: &[usize],
    n_atoms: usize,
) -> Result<Vec<Matrix<f64>>> {
    let sc = overlap.matmul(c)?;
    let nocc = c.cols();
    let mut blocks = vec![Matrix::zeros(nocc, nocc); n_atoms];
    for (mu, &atom) in atoms.iter().enumerate() {
        let block = &mut blocks[atom];
        for i in 0..nocc {
            for j in 0..nocc {
                let value = 0.5 * (c.get(mu, i) * sc.get(mu, j) + c.get(mu, j) * sc.get(mu, i));
                block.set(i, j, block.get(i, j) + value);
            }
        }
    }
    Ok(blocks)
}

fn function_atoms(basis: &BasisSet) -> Vec<usize> {
    let mut out = Vec::with_capacity(basis.n_functions());
    for shell in &basis.shells {
        for _ in 0..shell.size() {
            out.push(shell.atom);
        }
    }
    out
}

/// Columns `i` and `j` rotated: `i' = c i + s j`, `j' = −s i + c j`.
fn rotate_columns(m: &mut Matrix<f64>, i: usize, j: usize, co: f64, s: f64) {
    for mu in 0..m.rows() {
        let (a, b) = (m.get(mu, i), m.get(mu, j));
        m.set(mu, i, co * a + s * b);
        m.set(mu, j, -s * a + co * b);
    }
}

/// A symmetric matrix under the same rotation on both sides.
fn rotate_symmetric(m: &mut Matrix<f64>, i: usize, j: usize, co: f64, s: f64) {
    let n = m.rows();
    for p in 0..n {
        if p == i || p == j {
            continue;
        }
        let (a, b) = (m.get(p, i), m.get(p, j));
        let (ai, bj) = (co * a + s * b, -s * a + co * b);
        m.set(p, i, ai);
        m.set(i, p, ai);
        m.set(p, j, bj);
        m.set(j, p, bj);
    }
    let (mii, mjj, mij) = (m.get(i, i), m.get(j, j), m.get(i, j));
    let ii = co * co * mii + s * s * mjj + 2.0 * co * s * mij;
    let jj = s * s * mii + co * co * mjj - 2.0 * co * s * mij;
    let ij = (co * co - s * s) * mij + co * s * (mjj - mii);
    m.set(i, i, ii);
    m.set(j, j, jj);
    m.set(i, j, ij);
    m.set(j, i, ij);
}

/// Each column's largest coefficient made positive.
fn fix_phases(c: &mut Matrix<f64>) {
    for i in 0..c.cols() {
        let mut largest = 0.0_f64;
        let mut sign = 1.0;
        for mu in 0..c.rows() {
            let v = c.get(mu, i);
            if v.abs() > largest {
                largest = v.abs();
                sign = if v < 0.0 { -1.0 } else { 1.0 };
            }
        }
        if sign < 0.0 {
            for mu in 0..c.rows() {
                c.set(mu, i, -c.get(mu, i));
            }
        }
    }
}

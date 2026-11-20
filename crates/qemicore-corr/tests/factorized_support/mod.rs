//! Shared fixtures for the factorised coupled-cluster tests: a molecule
//! taken natively from geometry to converged RHF, with the dense integrals
//! the reference methods read and the means to factorise them.

#![allow(
    dead_code,
    reason = "each test target uses the part of this module it needs"
)]

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_corr::Fitting;
use qemicore_corr::cc::{self, factorized};
use qemicore_ints::cholesky::{self, Cholesky};
use qemicore_ints::df::{self, Fitted};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::{ScfSettings, rhf};
use qemicore_tensor::dense::Matrix;

/// A converged closed-shell reference and the Hamiltonian it was converged in.
pub(crate) struct Molecular {
    pub(crate) molecule: Molecule,
    pub(crate) basis: BasisSet,
    pub(crate) core: Matrix<f64>,
    pub(crate) overlap: Matrix<f64>,
    pub(crate) eri: Vec<f64>,
    pub(crate) coefficients: Matrix<f64>,
    pub(crate) orbital_energies: Vec<f64>,
    pub(crate) occupied: usize,
    pub(crate) scf_electronic: f64,
}

impl Molecular {
    /// The reference as the dense coupled-cluster entry points take it.
    pub(crate) fn dense(&self) -> cc::Reference<'_> {
        self.dense_with(&self.coefficients)
    }

    /// The same Hamiltonian with other orbitals in place of the SCF's.
    pub(crate) fn dense_with<'a>(&'a self, coefficients: &'a Matrix<f64>) -> cc::Reference<'a> {
        cc::Reference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            eri: &self.eri,
            coefficients,
            alpha: self.occupied,
            beta: self.occupied,
        }
    }

    /// The reference over `factors`, the mean field rebuilt from them.
    pub(crate) fn factorised<'a>(
        &'a self,
        factors: factorized::Factors<'a>,
    ) -> factorized::Reference<'a> {
        factorized::Reference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            factors,
            mean_field: factorized::MeanField::Factors,
            coefficients: &self.coefficients,
            alpha: self.occupied,
            beta: self.occupied,
        }
    }

    /// The reference over `factors` with the SCF's canonical orbital
    /// energies asserted as the mean field.
    pub(crate) fn canonical<'a>(
        &'a self,
        factors: factorized::Factors<'a>,
    ) -> factorized::Reference<'a> {
        factorized::Reference {
            mean_field: factorized::MeanField::Canonical {
                orbital_energies: &self.orbital_energies,
            },
            ..self.factorised(factors)
        }
    }

    /// Cholesky vectors of the dense integrals at `threshold`.
    pub(crate) fn cholesky(&self, ctx: &Ctx, threshold: f64) -> Cholesky {
        cholesky::decompose(ctx, &self.eri, self.nbf(), threshold).expect("cholesky")
    }

    /// The four-index array the factors stand for, `Σ_Q B^Q_μν B^Q_λσ`,
    /// written out: what the dense methods read when they are to solve the
    /// factorised Hamiltonian rather than the exact one.
    pub(crate) fn reconstructed(&self, cholesky: &Cholesky) -> Vec<f64> {
        let pairs = self.nbf() * self.nbf();
        let mut eri = vec![0.0; pairs * pairs];
        for (pq, row) in eri.chunks_mut(pairs).enumerate() {
            for (rs, value) in row.iter_mut().enumerate() {
                for vector in cholesky.vectors.chunks(pairs).take(cholesky.rank) {
                    *value += vector[pq] * vector[rs];
                }
            }
        }
        eri
    }

    /// The integrals fitted over the named auxiliary basis.
    pub(crate) fn fitted(&self, ctx: &Ctx, auxiliary: &str) -> Fitted {
        let auxiliary = BasisSet::build(auxiliary, &self.molecule).expect("auxiliary basis");
        df::fit(ctx, &self.basis, &auxiliary).expect("fit")
    }

    /// What a fit over `auxiliary` reports itself by.
    pub(crate) fn fitting<'a>(&self, auxiliary: &'a str) -> Fitting<'a> {
        Fitting {
            auxiliary,
            n_atoms: self.molecule.atoms.len(),
        }
    }

    /// Basis functions.
    pub(crate) fn nbf(&self) -> usize {
        self.coefficients.rows()
    }

    /// Molecular orbitals.
    pub(crate) fn nmo(&self) -> usize {
        self.coefficients.cols()
    }
}

/// Atoms from `(symbol, [x, y, z])` in bohr.
pub(crate) fn molecule(atoms: &[(&str, [f64; 3])], charge: i32) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(symbol, [x, y, z])| Atom::new(symbol, Point::bohr(*x, *y, *z)).expect("atom"))
            .collect(),
        charge,
        1,
    )
    .expect("molecule")
}

/// Water at the geometry the dense coupled-cluster tests use, displaced by
/// `z` along the axis perpendicular to its plane.
pub(crate) fn water(z: f64) -> [(&'static str, [f64; 3]); 3] {
    [
        ("O", [0.0, -0.143_225_816_552, z]),
        ("H", [1.638_036_840_407, 1.136_548_822_547, z]),
        ("H", [-1.638_036_840_407, 1.136_548_822_547, z]),
    ]
}

/// Geometry to converged RHF, natively, with the SCF converged well below
/// the tolerances the coupled-cluster comparisons use.
pub(crate) fn molecular(ctx: &Ctx, mol: &Molecule, basis: &str) -> Molecular {
    let basis = BasisSet::build(basis, mol).expect("basis");
    let engine = MdEngine::new();
    let one = |operator| {
        engine
            .one_electron(ctx, mol, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let kinetic = one(OneElectronOperator::Kinetic);
    let potential = one(OneElectronOperator::NuclearAttraction);
    let overlap = one(OneElectronOperator::Overlap);
    let eri = engine
        .eri_dense(ctx, &basis, Screening::default(), Derivative::Value)
        .expect("two-electron integrals");
    let settings = ScfSettings {
        convergence: 1e-10,
        max_iterations: 200,
        ..ScfSettings::default()
    };
    let scf = rhf::run(ctx, mol, &basis, &engine, settings).expect("scf");
    Molecular {
        molecule: mol.clone(),
        basis,
        core: kinetic.axpy(1.0, &potential).expect("core Hamiltonian"),
        overlap,
        eri,
        coefficients: scf.coefficients,
        orbital_energies: scf.orbital_energies,
        occupied: scf.n_occupied,
        scf_electronic: scf.energy_electronic,
    }
}

/// The orbitals with columns `p` and `q` mixed by a plane rotation.
pub(crate) fn rotated(coefficients: &Matrix<f64>, p: usize, q: usize, angle: f64) -> Matrix<f64> {
    let (sine, cosine) = angle.sin_cos();
    let mut out = coefficients.clone();
    for row in 0..out.rows() {
        let (a, b) = (coefficients.get(row, p), coefficients.get(row, q));
        out.set(row, p, cosine * a + sine * b);
        out.set(row, q, -sine * a + cosine * b);
    }
    out
}

/// Tight convergence for comparisons at the 1e-9 Eh level.
pub(crate) fn tight() -> cc::CcsdSettings {
    cc::CcsdSettings {
        energy_tolerance: 1e-12,
        residual_tolerance: 1e-10,
        ..cc::CcsdSettings::default()
    }
}

/// Largest elementwise difference between two amplitude vectors.
pub(crate) fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

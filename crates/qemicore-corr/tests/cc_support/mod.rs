//! Shared fixtures for the coupled-cluster tests: a molecule taken natively
//! from geometry to converged RHF, with everything a `cc::Reference` borrows.

#![allow(
    dead_code,
    reason = "each test target uses the part of this module it needs"
)]

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::cc;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::{ScfSettings, rhf};
use qemicore_tensor::dense::Matrix;

/// A converged closed-shell reference and the Hamiltonian it was converged in.
pub(crate) struct Molecular {
    pub(crate) core: Matrix<f64>,
    pub(crate) overlap: Matrix<f64>,
    pub(crate) eri: Vec<f64>,
    pub(crate) coefficients: Matrix<f64>,
    pub(crate) orbital_energies: Vec<f64>,
    pub(crate) occupied: usize,
    pub(crate) nuclear: f64,
    pub(crate) scf_total: f64,
    pub(crate) scf_electronic: f64,
}

impl Molecular {
    /// The reference as the coupled-cluster entry points take it.
    pub(crate) fn reference(&self) -> cc::Reference<'_> {
        self.reference_with(&self.coefficients)
    }

    /// The same Hamiltonian with other orbitals in place of the SCF's.
    pub(crate) fn reference_with<'a>(&'a self, coefficients: &'a Matrix<f64>) -> cc::Reference<'a> {
        cc::Reference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            eri: &self.eri,
            coefficients,
            alpha: self.occupied,
            beta: self.occupied,
        }
    }

    /// Molecular orbitals in the reference.
    pub(crate) fn nmo(&self) -> usize {
        self.coefficients.cols()
    }

    /// The exact electronic energy of the electrons outside `frozen` core
    /// orbitals in every remaining orbital, core energy included: full
    /// configuration interaction by `casci`, an eigensolve over determinants
    /// that shares no code with the amplitude equations.
    pub(crate) fn full_ci_electronic(&self, ctx: &Ctx, frozen: usize) -> f64 {
        let pairs = self.occupied - frozen;
        let space = ActiveSpace {
            core: (0..frozen).collect(),
            active: (frozen..self.nmo()).collect(),
            electrons: 2 * pairs,
        };
        let h = active::hamiltonian(ctx, &self.core, &self.eri, &self.coefficients, &space)
            .expect("active Hamiltonian");
        casci::run(
            ctx,
            &h,
            Sector {
                alpha: pairs,
                beta: pairs,
            },
        )
        .expect("full CI")
        .energy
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
        core: kinetic.axpy(1.0, &potential).expect("core Hamiltonian"),
        overlap,
        eri,
        coefficients: scf.coefficients,
        orbital_energies: scf.orbital_energies,
        occupied: scf.n_occupied,
        nuclear: scf.energy_nuclear,
        scf_total: scf.energy_total,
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

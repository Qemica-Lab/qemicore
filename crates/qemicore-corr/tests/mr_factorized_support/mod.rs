//! Shared fixtures for the factorised multireference tests: a molecule with
//! its dense integrals — what the reference implementations read — and the
//! same Hamiltonian as the factorised entry points take it.

#![allow(
    dead_code,
    reason = "each test target uses the part of this module it needs"
)]

use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_corr::casci::Sector;
use qemicore_corr::casscf::{self, CasscfResult, Settings, factorized};
use qemicore_corr::cc::factorized::Factors;
use qemicore_corr::mrpt::{self, caspt2, nevpt2};
use qemicore_tensor::dense::Matrix;

use crate::factorized_support::{Molecular, molecular, molecule};

/// A converged closed-shell molecule and its nuclear repulsion.
pub(crate) struct System {
    pub(crate) mol: Molecular,
    pub(crate) nuclear: f64,
}

impl System {
    pub(crate) fn new(ctx: &Ctx, atoms: &[(&str, [f64; 3])], basis: &str) -> Self {
        let mol = molecular(ctx, &molecule(atoms, 0), basis);
        let nuclear = mol.molecule.nuclear_repulsion().expect("nuclear repulsion");
        Self { mol, nuclear }
    }

    /// The dense CASSCF reference at `coefficients`.
    pub(crate) fn dense<'a>(&'a self, coefficients: &'a Matrix<f64>) -> casscf::Reference<'a> {
        casscf::Reference {
            core_hamiltonian: &self.mol.core,
            overlap: &self.mol.overlap,
            eri: &self.mol.eri,
            coefficients,
            electrons: 2 * self.mol.occupied,
            nuclear_repulsion: self.nuclear,
        }
    }

    /// The factorised CASSCF reference over `factors` at `coefficients`.
    pub(crate) fn factorised<'a>(
        &'a self,
        factors: Factors<'a>,
        coefficients: &'a Matrix<f64>,
    ) -> factorized::Reference<'a> {
        factorized::Reference {
            core_hamiltonian: &self.mol.core,
            overlap: &self.mol.overlap,
            factors,
            coefficients,
            electrons: 2 * self.mol.occupied,
            nuclear_repulsion: self.nuclear,
        }
    }

    /// The window of `orbitals` around the Fermi level holding `electrons`.
    pub(crate) fn window(&self, electrons: usize, orbitals: usize) -> ActiveSpace {
        active::window(self.mol.occupied, self.mol.nmo(), electrons, orbitals).expect("window")
    }

    /// Dense CASSCF from the SCF orbitals.
    pub(crate) fn casscf(
        &self,
        ctx: &Ctx,
        space: &ActiveSpace,
        sector: Sector,
        settings: Settings,
    ) -> CasscfResult {
        casscf::run(
            ctx,
            &self.dense(&self.mol.coefficients),
            space,
            sector,
            settings,
        )
        .expect("dense casscf")
    }
}

/// Water at the geometry of the dense tests.
pub(crate) fn water() -> [(&'static str, [f64; 3]); 3] {
    crate::factorized_support::water(0.0)
}

/// Lithium hydride at the geometry of the dense CASSCF tests.
pub(crate) fn lithium_hydride() -> [(&'static str, [f64; 3]); 2] {
    [("Li", [0.0; 3]), ("H", [0.0, 0.0, 3.015])]
}

/// Nitrogen at `separation` bohr.
pub(crate) fn nitrogen(separation: f64) -> [(&'static str, [f64; 3]); 2] {
    [("N", [0.0; 3]), ("N", [0.0, 0.0, separation])]
}

/// The sector with `electrons` paired.
pub(crate) fn closed(electrons: usize) -> Sector {
    Sector {
        alpha: electrons / 2,
        beta: electrons / 2,
    }
}

/// CASSCF convergence well below the `1e-9` Eh the comparisons are made at.
pub(crate) fn tight() -> Settings {
    Settings {
        energy_tolerance: 1e-11,
        gradient_tolerance: 1e-8,
        ..Settings::default()
    }
}

/// Both NEVPT2 contractions and CASPT2 with a tight linear solve, with
/// `frozen` core orbitals left uncorrelated.
pub(crate) fn theories(frozen: usize) -> mrpt::Settings {
    mrpt::Settings {
        nevpt2: Some(nevpt2::Settings {
            frozen_core: frozen,
            partially_contracted: true,
            ..nevpt2::Settings::default()
        }),
        caspt2: Some(caspt2::Settings {
            frozen_core: frozen,
            tolerance: 1e-11,
            ..caspt2::Settings::default()
        }),
    }
}

/// Largest elementwise difference.
pub(crate) fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

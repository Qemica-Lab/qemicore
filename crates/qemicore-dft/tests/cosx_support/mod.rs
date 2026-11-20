//! Shared fixtures for the seminumerical-exchange tests: molecules, the
//! one-electron operators, and exact dense references from the same
//! finite-basis driver the seminumerical runs go through.
#![allow(dead_code)]

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::Energy;
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator, Repulsion, Screening,
};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::finite_basis::{self, Hamiltonian, RhfResult, UhfResult};
use qemicore_tensor::dense::Matrix;

pub(crate) fn molecule(atoms: &[(&str, [f64; 3])], charge: i32, multiplicity: u32) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(symbol, r)| Atom::new(symbol, Point::bohr(r[0], r[1], r[2])).expect("atom"))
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

pub(crate) fn water() -> Molecule {
    molecule(&WATER, 0, 1)
}

/// The doublet cation at the neutral geometry: an open shell whose alpha and
/// beta densities differ.
pub(crate) fn water_cation() -> Molecule {
    molecule(&WATER, 1, 2)
}

/// A hydrogen-bonded dimer, donor O–H pointing at the acceptor oxygen.
pub(crate) fn water_dimer() -> Molecule {
    molecule(
        &[
            ("O", [0.0, 0.0, 0.0]),
            ("H", [0.0, 1.43, 1.11]),
            ("H", [0.0, -1.43, 1.11]),
            ("O", [0.0, 0.2, -5.5]),
            ("H", [0.0, 0.1, -3.7]),
            ("H", [1.5, -0.6, -6.1]),
        ],
        0,
        1,
    )
}

pub(crate) struct System {
    pub(crate) mol: Molecule,
    pub(crate) basis: BasisSet,
    pub(crate) overlap: Matrix<f64>,
    pub(crate) core: Matrix<f64>,
    pub(crate) nuclear: f64,
}

impl System {
    pub(crate) fn new(mol: Molecule, basis: &str) -> Self {
        let ctx = Ctx::new();
        let basis = BasisSet::build(basis, &mol).expect("basis");
        let engine = MdEngine::new();
        let one = |operator| {
            engine
                .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
                .expect("one-electron")
        };
        let overlap = one(OneElectronOperator::Overlap);
        let core = one(OneElectronOperator::Kinetic)
            .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
            .expect("core");
        let nuclear = mol.nuclear_repulsion().expect("nuclear repulsion");
        Self {
            mol,
            basis,
            overlap,
            core,
            nuclear,
        }
    }

    /// The exact four-index integrals: the reference every seminumerical
    /// number is measured against.
    pub(crate) fn dense(&self) -> Repulsion {
        Repulsion::Dense(
            MdEngine::new()
                .eri_dense(
                    &Ctx::new(),
                    &self.basis,
                    Screening { threshold: 1e-14 },
                    Derivative::Value,
                )
                .expect("eri"),
        )
    }

    pub(crate) fn hamiltonian<'a>(&'a self, interaction: &'a Repulsion) -> Hamiltonian<'a> {
        Hamiltonian {
            overlap: &self.overlap,
            core: &self.core,
            interaction,
            constant: Energy::hartree(self.nuclear),
        }
    }

    pub(crate) fn rhf(&self, interaction: &Repulsion) -> RhfResult {
        let occupied = self.mol.occupation().expect("occupation").alpha;
        finite_basis::run_rhf(
            &Ctx::new(),
            self.hamiltonian(interaction),
            occupied,
            finite_basis::Settings::default(),
            None,
        )
        .expect("dense RHF")
    }

    pub(crate) fn uhf(&self, interaction: &Repulsion) -> UhfResult {
        finite_basis::run_uhf(
            &Ctx::new(),
            self.hamiltonian(interaction),
            self.mol.occupation().expect("occupation"),
            finite_basis::Settings::default(),
            None,
        )
        .expect("dense UHF")
    }
}

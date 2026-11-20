//! Shared fixtures for the pair-natural-orbital tests: the coupled-cluster
//! fixture plus what a localisation needs, and the canonical numbers every
//! comparison is made against.

#![allow(
    dead_code,
    reason = "each test target uses the part of this module it needs"
)]

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_corr::cc::pno::{Localization, PnoSettings, Triples};
use qemicore_corr::cc::{ccsd, triples};
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

use crate::cc_support::{Molecular, molecular, molecule, tight};

/// A converged reference with the data both localisation criteria need.
pub(crate) struct Local {
    pub(crate) mol: Molecular,
    /// The atom each basis function sits on.
    pub(crate) atoms: Vec<usize>,
    /// Dipole integrals, x, y, z.
    pub(crate) dipole: [Matrix<f64>; 3],
}

impl Local {
    pub(crate) fn pipek_mezey(&self) -> Localization<'_> {
        Localization::PipekMezey {
            atom_of_function: &self.atoms,
        }
    }

    pub(crate) fn foster_boys(&self) -> Localization<'_> {
        Localization::FosterBoys {
            dipole: [&self.dipole[0], &self.dipole[1], &self.dipole[2]],
        }
    }
}

/// Geometry to converged RHF with localisation data.
pub(crate) fn local(ctx: &Ctx, mol: &Molecule, basis_name: &str) -> Local {
    let basis = BasisSet::build(basis_name, mol).expect("basis");
    let engine = MdEngine::new();
    let component = |axis| {
        engine
            .one_electron(
                ctx,
                mol,
                &basis,
                OneElectronOperator::Dipole(axis),
                Derivative::Value,
            )
            .expect("dipole integrals")
    };
    let mut atoms = Vec::with_capacity(basis.n_functions());
    for shell in &basis.shells {
        atoms.extend(std::iter::repeat_n(shell.atom, shell.size()));
    }
    Local {
        mol: molecular(ctx, mol, basis_name),
        atoms,
        dipole: [component(Axis::X), component(Axis::Y), component(Axis::Z)],
    }
}

/// Water at the geometry of the coupled-cluster tests, in bohr.
pub(crate) fn water_atoms(shift: [f64; 3]) -> Vec<(&'static str, [f64; 3])> {
    let at = |p: [f64; 3]| [p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]];
    vec![
        ("O", at([0.0, -0.143_225_816_552, 0.0])),
        ("H", at([1.638_036_840_407, 1.136_548_822_547, 0.0])),
        ("H", at([-1.638_036_840_407, 1.136_548_822_547, 0.0])),
    ]
}

/// One water molecule.
pub(crate) fn water(ctx: &Ctx, basis: &str) -> Local {
    local(ctx, &molecule(&water_atoms([0.0; 3]), 0), basis)
}

/// `count` hydrogen molecules, bond along z, stacked along x at `spacing`.
pub(crate) fn hydrogen_chain(ctx: &Ctx, count: usize, spacing: f64, basis: &str) -> Local {
    let mut atoms = Vec::new();
    for n in 0..count {
        let x = spacing * n as f64;
        atoms.push(("H", [x, 0.0, -0.7]));
        atoms.push(("H", [x, 0.0, 0.7]));
    }
    local(ctx, &molecule(&atoms, 0), basis)
}

/// The canonical numbers a local result is compared with.
pub(crate) struct Canonical {
    pub(crate) mp2: f64,
    pub(crate) ccsd: f64,
    pub(crate) triples: f64,
}

/// Canonical MP2, CCSD and (T) from the canonical modules, tightly converged.
pub(crate) fn canonical(ctx: &Ctx, system: &Local, frozen_core: Option<usize>) -> Canonical {
    let settings = ccsd::CcsdSettings {
        frozen_core,
        ..tight()
    };
    let reference = system.mol.reference();
    let result = ccsd::run(ctx, &reference, settings).expect("canonical CCSD");
    let t = triples::run(ctx, &reference, &result).expect("canonical (T)");
    Canonical {
        mp2: result.mp2_correlation.expect("canonical reference"),
        ccsd: result.correlation,
        triples: t.correction,
    }
}

/// Convergence tight enough for comparisons at the 1e-9 Eh level.
pub(crate) fn converged(settings: PnoSettings) -> PnoSettings {
    PnoSettings {
        energy_tolerance: 1e-12,
        residual_tolerance: 1e-10,
        max_iterations: 200,
        ..settings
    }
}

/// Zero thresholds, tight convergence, the given triples.
pub(crate) fn untruncated(triples: Triples) -> PnoSettings {
    converged(PnoSettings {
        triples,
        ..PnoSettings::untruncated()
    })
}

/// Whether two numbers are the same number, bit for bit.
pub(crate) fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

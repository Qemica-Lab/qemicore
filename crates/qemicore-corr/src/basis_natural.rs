//! A basis set contracted for one molecule's correlation energy: the MP2
//! natural functions of the molecule, taken in the primitives of a published
//! set.
//!
//! `qemicore_scf::basis_adapt` re-contracts a set to the Hartree–Fock energy,
//! and that contraction is not the best one for a correlated method: the
//! Hartree–Fock density occupies a few functions of every block and says
//! nothing about the functions correlation needs. A correlated density does.
//! This module runs RHF and MP2 in the set's primitives, takes the unrelaxed
//! MP2 one-particle density, and contracts every adaptable block to its
//! natural functions (`Plan::natural`): the density of the block's own
//! functions, averaged over the atoms of the element and over `m`,
//! diagonalised in the block's metric, the functions of largest occupation
//! kept — as many as the published block has. It is the atomic-natural-orbital
//! contraction of Almlöf and Taylor with the molecule in place of the atom.
//! The primitives, the exponents and the number of functions are those of
//! the published set.
//!
//! # What is kept
//!
//! MP2 is not variational, and nothing here is minimised: the natural
//! contraction is a construction, not the end of a descent. So three sets
//! are compared by the number the construction is for, the MP2 total energy
//! of the molecule — the published contraction, the Hartree–Fock-adapted one
//! and the natural one — and the lowest is kept. All three span subspaces of
//! the primitives, whose MP2 total energy is reported beside them as the
//! value a contraction of these primitives approaches; it is not a bound.
//!
//! # Limits
//!
//! Closed shells. Conventional MP2 over exact integrals in the primitives,
//! all electrons correlated: the four-index array of the primitive basis is
//! held, so the primitive basis is limited to [`MAX_PRIMITIVE_FUNCTIONS`]
//! functions. The exponents are the published ones.

use qemicore_basis::BasisSet;
use qemicore_basis::auto::adapt::{BlockReport, Plan};
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ints::{Derivative, IntegralEngine, OneElectronOperator};
use qemicore_mol::Molecule;
use qemicore_scf::basis_adapt;
use qemicore_scf::driver::ScfSettings;
use qemicore_scf::rhf;
use qemicore_scf::stability::StabilityMode;
use qemicore_tensor::dense::Matrix;

use crate::active;
use crate::mp2::{self, Mp2Settings};

/// Most functions of the primitive basis: its four-index integrals are held
/// (`n⁴` doubles, 1.7 GB at this size).
pub const MAX_PRIMITIVE_FUNCTIONS: usize = 120;

/// Controls of the natural contraction.
#[derive(Debug, Clone)]
pub struct Options {
    /// Controls of the Hartree–Fock adaptation that gives the second
    /// candidate; its exponent stage is not used here.
    pub hartree_fock: basis_adapt::Options,
}

/// Which contraction gave the lowest MP2 total energy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Chosen {
    /// The published contraction.
    Published,
    /// The contraction adapted to the Hartree–Fock energy.
    HartreeFock,
    /// The MP2 natural functions.
    Natural,
}

impl Chosen {
    /// The name a result carries.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Published => "published",
            Self::HartreeFock => "hartree-fock-adapted",
            Self::Natural => "mp2-natural",
        }
    }
}

/// RHF and MP2 total energies of the molecule in one set, in Hartree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Energies {
    /// The RHF total energy.
    pub hartree_fock: f64,
    /// The RHF total energy plus the all-electron MP2 correlation energy.
    pub mp2: f64,
}

/// What the natural contraction produced.
#[derive(Debug, Clone)]
pub struct Outcome {
    /// The kept set as `.qbas` text.
    pub text: String,
    /// The name its content determines, registered with the basis library.
    pub name: String,
    /// The published set it came from.
    pub base: String,
    /// Which contraction was kept.
    pub chosen: Chosen,
    /// The blocks of the set.
    pub blocks: Vec<BlockReport>,
    /// Functions of the set, published and kept alike.
    pub functions: usize,
    /// Functions of the primitive basis.
    pub primitive_functions: usize,
    /// The published contraction.
    pub published: Energies,
    /// The contraction adapted to the Hartree–Fock energy.
    pub hartree_fock_adapted: Energies,
    /// The MP2 natural functions.
    pub natural: Energies,
    /// The primitive basis.
    pub primitive: Energies,
    /// The Hartree–Fock adaptation behind the second candidate.
    pub adaptation: basis_adapt::Outcome,
    /// SCF calculations run, those of the Hartree–Fock adaptation included.
    pub scf_runs: usize,
}

impl Outcome {
    /// The energies of the kept set.
    #[must_use]
    pub fn kept(&self) -> Energies {
        match self.chosen {
            Chosen::Published => self.published,
            Chosen::HartreeFock => self.hartree_fock_adapted,
            Chosen::Natural => self.natural,
        }
    }
}

/// RHF and all-electron MP2 in the set `name`, the SCF returned with its
/// integrals.
fn calculate(
    ctx: &Ctx,
    mol: &Molecule,
    engine: &dyn IntegralEngine,
    name: &str,
    scf: ScfSettings,
) -> Result<(Energies, rhf::RhfResult, BasisSet)> {
    let basis = BasisSet::build(name, mol)?;
    let reference = rhf::run(ctx, mol, &basis, engine, scf)?;
    let occupied = (mol.n_electrons()? / 2) as usize;
    let eri = reference.eri.as_ref().ok_or_else(|| QError::Internal {
        location: "qemicore_corr::basis_natural".into(),
        message: "the SCF did not keep its integrals".into(),
    })?;
    let correlation = mp2::run_exact(
        ctx,
        eri,
        &reference.coefficients,
        &reference.orbital_energies,
        occupied,
        Mp2Settings::default(),
    )?
    .correlation;
    let energies = Energies {
        hartree_fock: reference.energy_total,
        mp2: reference.energy_total + correlation,
    };
    Ok((energies, reference, basis))
}

/// The unrelaxed MP2 density matrix of a reference, in its basis:
/// `Σ_k n_k c_k c_kᵀ` over the MP2 natural orbitals.
fn correlated_density(
    ctx: &Ctx,
    mol: &Molecule,
    reference: &rhf::RhfResult,
) -> Result<Matrix<f64>> {
    let occupied = (mol.n_electrons()? / 2) as usize;
    let eri = reference.eri.as_ref().ok_or_else(|| QError::Internal {
        location: "qemicore_corr::basis_natural".into(),
        message: "the SCF did not keep its integrals".into(),
    })?;
    let naturals = active::natural_orbitals(
        ctx,
        eri,
        &reference.coefficients,
        &reference.orbital_energies,
        occupied,
    )?;
    let n = reference.coefficients.rows();
    let mut density = Matrix::zeros(n, n);
    for (k, &occupation) in naturals.occupations.iter().enumerate() {
        for i in 0..n {
            let scaled = occupation * naturals.coefficients.get(i, k);
            for j in 0..n {
                let value = density.get(i, j) + scaled * naturals.coefficients.get(j, k);
                density.set(i, j, value);
            }
        }
    }
    Ok(density)
}

/// Contract the vendored set `base` for `mol` to its MP2 natural functions,
/// and keep whichever of the published, the Hartree–Fock-adapted and the
/// natural contraction has the lowest MP2 total energy.
///
/// # Errors
/// [`QError::InvalidInput`] for an open shell; [`QError::Unsupported`] for a
/// set with nothing to re-contract on this molecule, and for a primitive
/// basis of more than [`MAX_PRIMITIVE_FUNCTIONS`] functions; what the SCF,
/// MP2, the integrals and `qemicore_basis::auto::adapt` raise;
/// [`QError::Cancelled`].
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    base: &str,
    engine: &dyn IntegralEngine,
    options: &Options,
) -> Result<Outcome> {
    let ctx = &ctx.child("corr/basis-natural");
    let hartree_fock = basis_adapt::Options {
        exponents: false,
        primitive_bound: false,
        ..options.hartree_fock.clone()
    };
    if mol.multiplicity != 1 {
        return Err(QError::InvalidInput {
            field: "basis.adapt".into(),
            message: "the natural contraction is taken from a closed-shell MP2 density; an \
                      open-shell molecule is not adapted"
                .into(),
        });
    }
    let plan = Plan::new(base, mol)?;
    let primitive_functions = plan.primitive().n_functions();
    if primitive_functions > MAX_PRIMITIVE_FUNCTIONS {
        return Err(QError::Unsupported {
            what: format!(
                "an MP2 natural contraction of {base} on this molecule \
                 ({primitive_functions} primitive functions)"
            ),
            hint: Some(format!(
                "the MP2 density is taken over exact integrals in the primitives, limited to \
                 {MAX_PRIMITIVE_FUNCTIONS} functions; adapt to the Hartree-Fock energy instead"
            )),
        });
    }
    // The second candidate; this refuses a set with no contracted block.
    let adaptation = basis_adapt::run(ctx, mol, base, engine, &hartree_fock)?;
    let mut scf = hartree_fock.scf;
    scf.stability.mode = StabilityMode::Off;
    scf.keep_integrals = true;

    let base_name = qemicore_basis::library::canonical_name(base)?.to_string();
    let (primitive, reference, primitive_basis) =
        calculate(ctx, mol, engine, plan.primitive_name(), scf)?;
    let density = correlated_density(ctx, mol, &reference)?;
    drop(reference);
    let overlap = engine.one_electron(
        ctx,
        mol,
        &primitive_basis,
        OneElectronOperator::Overlap,
        Derivative::Value,
    )?;
    let metrics = plan.metrics(&overlap)?;
    let natural_file = plan.file(
        &plan.natural(ctx, &density, &metrics)?,
        "MP2 natural functions of the molecule in the primitives",
    )?;
    let published_file = plan.file(&plan.published(&metrics)?, "published contraction")?;
    let natural_name = qemicore_basis::library::register_derived(&natural_file.text)?;

    let (published, _, _) = calculate(ctx, mol, engine, &base_name, scf)?;
    let (hartree_fock_adapted, _, _) = calculate(ctx, mol, engine, &adaptation.name, scf)?;
    let (natural, _, _) = calculate(ctx, mol, engine, &natural_name, scf)?;

    // The lowest MP2 total energy; a tie keeps the earlier of natural,
    // Hartree–Fock-adapted, published.
    let mut chosen = Chosen::Natural;
    let mut lowest = natural.mp2;
    if hartree_fock_adapted.mp2 < lowest {
        chosen = Chosen::HartreeFock;
        lowest = hartree_fock_adapted.mp2;
    }
    if published.mp2 < lowest {
        chosen = Chosen::Published;
    }
    let (name, text) = match chosen {
        Chosen::Natural => (natural_name, natural_file.text),
        Chosen::HartreeFock => (adaptation.name.clone(), adaptation.text.clone()),
        Chosen::Published => (
            qemicore_basis::library::register_derived(&published_file.text)?,
            published_file.text,
        ),
    };
    Ok(Outcome {
        text,
        name,
        base: base_name,
        chosen,
        blocks: plan.blocks(),
        functions: adaptation.functions,
        primitive_functions,
        published,
        hartree_fock_adapted,
        natural,
        primitive,
        scf_runs: adaptation.scf_runs + 4,
        adaptation,
    })
}

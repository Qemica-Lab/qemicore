//! EPR hyperfine coupling tensors from a spin density.
//!
//! The first-order hyperfine tensor of nucleus `N` in the spin Hamiltonian
//! `H = S·A·I` is an expectation value over the spin density
//! `P^s = P^α − P^β` (atomic orbitals), so any open-shell reference that has
//! one — UHF, ROHF, UKS — gives it without a response solve:
//!
//! ```text
//! A_kl = K_N [ (8π/3) ρ_s(N) δ_kl + Σ_μν T^N_kl[μν] P^s_νμ ]
//! K_N  = α² g_e g_N μ_N / (4 S) · E_h/h
//! ```
//!
//! `ρ_s(N) = Σ_μν χ_μ(N) χ_ν(N) P^s_νμ` is the spin density at the nucleus
//! (the Fermi-contact matrix of [`qemicore_ints::magnetic::fermi_contact`]),
//! `T^N` the traceless principal-value spin-dipolar operator of
//! [`qemicore_ints::magnetic::spin_dipolar`], `g_e` the free-electron
//! `g`-factor magnitude, `g_N` the nuclear one ([`crate::spectroscopy::isotopes`]),
//! `μ_N = μ_B m_e/m_p` with `μ_B = ½`, and `S = (multiplicity − 1)/2` the
//! molecule's spin. The isotropic part `A_iso = K_N (8π/3) ρ_s(N)` is the
//! Fermi-contact coupling and the remainder the traceless dipolar tensor.
//! The expression and its prefactor are PySCF's `pyscf.prop.hfc.uhf`
//! `make_fcdip` (properties extension, read for this module), term for term;
//! the operators are this engine's own.
//!
//! The H atom checks the constants without a basis: with `ρ_s(0) = 1/π`
//! and `S = ½` the formula gives 1422.81 MHz, the exact non-relativistic
//! point-nucleus value against the measured 1420.4 MHz.
//!
//! # What sets the accuracy
//!
//! The Fermi-contact term samples the spin density at one point, the nucleus,
//! where a Gaussian basis has no cusp: basis incompleteness at the nucleus is
//! the dominant error of `A_iso` and is one-signed for most bases (too small),
//! which is why EPR-specific bases add tight `s` functions. Spin polarisation
//! of the core is the next: ROHF has none (a π radical's `A_iso` at the
//! carbon is then zero), UHF overshoots it, and correlated methods sit
//! between. Neither is estimated; both are named in the budget, which
//! therefore has no total.
//!
//! # What is not here
//!
//! - **The second-order spin–orbit (PSO) contribution**, order `α⁴`, which
//!   PySCF's `HFC.kernel` adds through a coupled UHF solve with the
//!   spin–orbit operator. It waits on the mean-field spin–orbit operator.
//! - **Finite nuclei**: the contact operator is the point delta.
//! - **Hyperfine coupling in Gauss** or any field-unit conversion; MHz only.
//! - **Nuclear quadrupole coupling** (an electric-field-gradient property).

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::Budget;
use qemicore_common::{QError, Result};
use qemicore_ints::magnetic;
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use serde::{Deserialize, Serialize};

use crate::spectroscopy::isotopes::{self, Isotope};
use crate::spectroscopy::{
    FINE_STRUCTURE, G_ELECTRON, HARTREE_MHZ, NUCLEAR_MAGNETON_AU, Principal, PropertyBudget,
    contract, principal, square,
};

/// The contact weight `8π/3` of the Fermi-contact term.
pub const CONTACT_WEIGHT: f64 = 8.0 * std::f64::consts::PI / 3.0;

/// One requested nucleus: an atom index and, optionally, an isotope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Nucleus {
    /// Index into the molecule's atoms.
    pub atom: usize,
    /// Mass number; `None` takes the element's default magnetic isotope.
    pub mass_number: Option<u32>,
}

/// Every atom whose element has a default magnetic isotope, in atom order.
#[must_use]
pub fn every_nucleus(mol: &Molecule) -> Vec<Nucleus> {
    mol.atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| isotopes::lookup(a.z, None).is_ok())
        .map(|(atom, _)| Nucleus {
            atom,
            mass_number: None,
        })
        .collect()
}

/// The hyperfine tensor of one nucleus.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NuclearHyperfine {
    /// Index into the molecule's atoms.
    pub atom: usize,
    /// The isotope whose `g_N` scales the tensor.
    pub isotope: Isotope,
    /// `ρ_s(N)`, the spin density at the nucleus, in `a₀⁻³`.
    pub spin_density_au: f64,
    /// Isotropic (Fermi-contact) coupling `A_iso`, in MHz.
    pub isotropic_mhz: f64,
    /// Traceless spin-dipolar tensor, in MHz, rows the electron spin's axes.
    pub dipolar_mhz: [[f64; 3]; 3],
    /// `A_iso 1 + A_dip`, in MHz.
    pub tensor_mhz: [[f64; 3]; 3],
    /// Principal values of the total tensor, in MHz.
    pub principal_mhz: Principal,
}

/// First-order hyperfine tensors of the requested nuclei.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Hyperfine {
    /// The molecule's spin `S`.
    pub spin: f64,
    /// One entry per requested nucleus, in request order.
    pub nuclei: Vec<NuclearHyperfine>,
    /// Error budget, in MHz.
    pub errors: PropertyBudget,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

/// First-order hyperfine coupling tensors from the per-spin AO densities.
///
/// # Errors
/// [`QError::InvalidInput`] for a closed-shell molecule (multiplicity 1), a
/// density of the wrong shape or non-finite, an atom index out of range, a
/// repeated nucleus, or an isotope missing from the table; integral errors
/// ([`QError::Unsupported`], [`QError::MemoryExceeded`]) and cancellation.
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density_alpha: &Matrix<f64>,
    density_beta: &Matrix<f64>,
    nuclei: &[Nucleus],
) -> Result<Hyperfine> {
    ctx.check_cancelled()?;
    if mol.multiplicity <= 1 {
        return Err(invalid(
            "hyperfine.multiplicity",
            "a closed-shell molecule has no first-order hyperfine coupling".into(),
        ));
    }
    let spin = f64::from(mol.multiplicity - 1) / 2.0;
    let n = basis.n_functions();
    square("hyperfine.density_alpha", density_alpha, n)?;
    square("hyperfine.density_beta", density_beta, n)?;
    let spin_density = density_alpha.axpy(-1.0, density_beta)?;
    let mut seen = Vec::with_capacity(nuclei.len());
    let mut out = Vec::with_capacity(nuclei.len());
    for nucleus in nuclei {
        let atom = mol.atoms.get(nucleus.atom).ok_or_else(|| {
            invalid(
                "hyperfine.nuclei",
                format!(
                    "atom {} is out of range for {} atoms",
                    nucleus.atom,
                    mol.atoms.len()
                ),
            )
        })?;
        if seen.contains(&nucleus.atom) {
            return Err(invalid(
                "hyperfine.nuclei",
                format!("atom {} is requested twice", nucleus.atom),
            ));
        }
        seen.push(nucleus.atom);
        let isotope = isotopes::lookup(atom.z, nucleus.mass_number)?;
        let at = [atom.position.x, atom.position.y, atom.position.z];
        let rho = contract(&magnetic::fermi_contact(ctx, basis, at)?, &spin_density);
        let sd = magnetic::spin_dipolar(ctx, basis, at)?;
        let factor =
            FINE_STRUCTURE * FINE_STRUCTURE * G_ELECTRON * isotope.g_factor * NUCLEAR_MAGNETON_AU
                / (4.0 * spin)
                * HARTREE_MHZ;
        let mut dipolar = [[0.0; 3]; 3];
        for (matrix, (k, l)) in sd.iter().zip(qemicore_ints::Axis::PAIRS) {
            let value = factor * contract(matrix, &spin_density);
            dipolar[k.index()][l.index()] = value;
            dipolar[l.index()][k.index()] = value;
        }
        let isotropic = factor * CONTACT_WEIGHT * rho;
        let mut tensor = dipolar;
        for (k, row) in tensor.iter_mut().enumerate() {
            row[k] += isotropic;
        }
        out.push(NuclearHyperfine {
            atom: nucleus.atom,
            isotope,
            spin_density_au: rho,
            isotropic_mhz: isotropic,
            dipolar_mhz: dipolar,
            tensor_mhz: tensor,
            principal_mhz: principal(ctx, &tensor)?,
        });
    }
    let mut budget = Budget::new();
    budget.omitted = vec![
        "basis-set incompleteness at the nucleus (Fermi contact; dominant, usually one-signed)"
            .into(),
        "spin polarisation and correlation beyond the reference determinant".into(),
        "second-order spin-orbit (PSO) contribution, order alpha^4".into(),
        "finite nuclear size and rovibrational averaging".into(),
    ];
    Ok(Hyperfine {
        spin,
        nuclei: out,
        errors: PropertyBudget {
            unit: "MHz".into(),
            budget,
        },
    })
}

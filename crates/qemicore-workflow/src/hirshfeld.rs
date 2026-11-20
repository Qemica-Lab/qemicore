//! Hirshfeld charges: the density shared out in proportion to the free atoms.
//!
//! Hirshfeld's stockholder partition (1977) gives every point of the molecular
//! density to the atoms in the ratio their *isolated* densities would have at
//! that point:
//!
//! ```text
//! w_A(r) = ρ_A⁰(|r − R_A|) / Σ_B ρ_B⁰(|r − R_B|),      q_A = Z_A − ∫ w_A(r) ρ(r) dr.
//! ```
//!
//! The reference atoms are spherically averaged neutral atoms in the same
//! basis, which is exactly what the SAD initial guess already converges
//! ([`qemicore_scf::guess::sad::spherical_atom`]): fractional occupations
//! spread over each degenerate shell, so no axis is baked in. They are
//! converged tighter here than a guess needs, because here they are the
//! answer's definition rather than its starting point.
//!
//! # Why the workflow and not the property crate
//!
//! The partition needs the molecular integration grid and basis-function
//! evaluation on it, both of which live in `qemicore-dft`, and the reference
//! atoms need an SCF. The cube renderer made the same choice for the same
//! reason; the charges are a property, the machinery is the mean field's.
//!
//! # What the grid buys and what it costs
//!
//! `∫ w_A ρ` is a quadrature on the Becke grid, so the charges carry its
//! error: the electron count integrated on the default grid is reported
//! beside them, and a job that wants tighter charges asks for a finer grid.
//! The promolecule's own integral is reported too, because a reference atom
//! whose density does not integrate to `Z` would silently bias every charge.

use std::collections::BTreeMap;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_dft::basis_eval;
use qemicore_dft::grid::{GridSettings, MolecularGrid};
use qemicore_ints::IntegralEngine;
use qemicore_mol::{Molecule, Point};
use qemicore_scf::guess::sad::{SphericalAtom, spherical_atom};
use qemicore_tensor::dense::Matrix;

mod cache;
mod native;
pub mod owned;
pub(crate) use cache::{is_current, requested};
pub use native::{charges_native, native_workspace_bytes};

/// Points evaluated per basis-function table, bounding the table's size.
const CHUNK: usize = 8192;

/// Density-change threshold that ends a reference atom's SCF.
///
/// Two orders tighter than the guess uses: a charge is a difference of two
/// integrals of order `Z`, and a reference density off by `1e-7` moves the
/// charge in its sixth figure, which is where the grid error already sits.
const ATOM_CONVERGENCE: f64 = 1e-9;

/// Iterations allowed for one reference atom. A spherical atom converges in
/// a dozen; an atom that has not by here is refused, not used.
const ATOM_MAX_ITERATIONS: u32 = 200;

/// A promolecule density below this at a grid point is treated as zero:
/// the weights are undefined there, and the molecular density is too.
const PROMOLECULE_FLOOR: f64 = 1e-300;

/// Hirshfeld charges, with the integrals that say how well the grid did.
#[derive(Debug, Clone, PartialEq)]
pub struct Hirshfeld {
    /// One charge per atom in input order, in elementary charges.
    pub charges: Vec<f64>,
    /// The CM5-corrected charges, when asked for.
    pub cm5: Option<Vec<f64>>,
    /// `∫ρ` on the grid: the electron count the quadrature sees.
    pub electrons: f64,
    /// `∫Σ_A ρ_A⁰` on the grid: the electron count of the reference atoms.
    pub promolecule_electrons: f64,
    /// Grid points integrated over.
    pub points: usize,
}

/// Partition `density` over the atoms of `mol` on the grid `settings` build.
///
/// # Errors
/// Passes through a reference atom that does not converge, an element the
/// spherical-atom sequence does not cover, a grid or basis table over the
/// memory budget, and cancellation; [`QError::Unsupported`] from the CM5
/// table when `with_cm5` names an element it lacks.
pub fn charges(
    ctx: &Ctx,
    engine: &dyn IntegralEngine,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    settings: GridSettings,
    with_cm5: bool,
) -> Result<Hirshfeld> {
    charges_with_reference(ctx, mol, basis, density, settings, with_cm5, |ctx, z| {
        spherical_atom(ctx, z, basis, engine, ATOM_CONVERGENCE, ATOM_MAX_ITERATIONS)
    })
}

fn charges_with_reference(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    settings: GridSettings,
    with_cm5: bool,
    mut reference_atom: impl FnMut(&Ctx, u32) -> Result<SphericalAtom>,
) -> Result<Hirshfeld> {
    let ctx = ctx.child("hirshfeld");
    let grid = MolecularGrid::build(&ctx, mol, settings)?;
    let n_points = grid.points.len();

    // The molecular density on the grid.
    let molecular = density_on(&ctx, basis, density, &grid.points)?;

    // One converged reference atom per element, at the origin; each atom's
    // density is that reference read at the point's offset from the nucleus.
    let mut reference: BTreeMap<u32, SphericalAtom> = BTreeMap::new();
    for atom in &mol.atoms {
        if let std::collections::btree_map::Entry::Vacant(slot) = reference.entry(atom.z) {
            let converged = reference_atom(&ctx, atom.z)?;
            if converged.change > ATOM_CONVERGENCE {
                return Err(QError::ScfNoConvergence {
                    iterations: converged.iterations,
                    residual: converged.change,
                    threshold: ATOM_CONVERGENCE,
                    stage: format!("hirshfeld/atom-{}", atom.z),
                });
            }
            slot.insert(converged);
        }
    }

    // Every atom's reference density at every point: n_atoms × n_points, and
    // the promolecule as their sum.
    let bytes = (mol.atoms.len() + 1)
        .checked_mul(n_points)
        .and_then(|n| n.checked_mul(std::mem::size_of::<f64>()))
        .ok_or_else(|| QError::InvalidInput {
            field: "grid".into(),
            message: "the promolecule table overflows a size computation".into(),
        })?;
    ctx.memory().check(bytes as u64)?;
    let mut promolecule = vec![0.0; n_points];
    let mut atomic: Vec<Vec<f64>> = Vec::with_capacity(mol.atoms.len());
    for atom in &mol.atoms {
        ctx.check_cancelled()?;
        let atom_reference = &reference[&atom.z];
        let shifted: Vec<Point> = grid
            .points
            .iter()
            .map(|p| {
                Point::bohr(
                    p.x - atom.position.x,
                    p.y - atom.position.y,
                    p.z - atom.position.z,
                )
            })
            .collect();
        let values = density_on(
            &ctx,
            &atom_reference.basis,
            &atom_reference.density,
            &shifted,
        )?;
        for (sum, value) in promolecule.iter_mut().zip(&values) {
            *sum += value;
        }
        atomic.push(values);
    }

    let charges = mol
        .atoms
        .iter()
        .zip(&atomic)
        .map(|(atom, own)| {
            let mut population = 0.0;
            for i in 0..n_points {
                if promolecule[i] > PROMOLECULE_FLOOR {
                    population += grid.weights[i] * molecular[i] * own[i] / promolecule[i];
                }
            }
            f64::from(atom.z) - population
        })
        .collect::<Vec<f64>>();

    let cm5 = if with_cm5 {
        Some(qemicore_props::cm5::cm5(mol, &charges)?)
    } else {
        None
    };

    Ok(Hirshfeld {
        cm5,
        charges,
        electrons: grid.integrate(&molecular),
        promolecule_electrons: grid.integrate(&promolecule),
        points: n_points,
    })
}

/// `ρ(r) = Σ_μν P_μν φ_μ(r) φ_ν(r)` at every point, in chunks.
fn density_on(
    ctx: &Ctx,
    basis: &BasisSet,
    density: &Matrix<f64>,
    points: &[Point],
) -> Result<Vec<f64>> {
    let nbf = basis.n_functions();
    let mut out = Vec::with_capacity(points.len());
    for chunk in points.chunks(CHUNK) {
        ctx.check_cancelled()?;
        let values = basis_eval::evaluate(ctx, basis, chunk, false)?;
        for p in 0..chunk.len() {
            let phi = values.row(p);
            let mut rho = 0.0;
            for mu in 0..nbf {
                let contracted: f64 = phi
                    .iter()
                    .enumerate()
                    .map(|(nu, value)| density.get(mu, nu) * value)
                    .sum();
                rho += phi[mu] * contracted;
            }
            out.push(rho);
        }
    }
    Ok(out)
}

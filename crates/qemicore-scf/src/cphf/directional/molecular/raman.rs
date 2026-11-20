//! Cartesian polarizability derivatives for Raman activities: central
//! differences of the analytic CPHF polarizability (interim route).
//!
//! # Why this and not the analytic gradient
//!
//! Raman activities need `∂α/∂R`. qemicore's Raman path builds α itself by
//! finite fields and then differences it along modes, nesting one step inside
//! the other, so field-step and nuclear-step noise multiply. Here α at every
//! displaced geometry is the *analytic* static CPHF polarizability
//! ([`crate::cphf::solve`]: three coupled-perturbed solves, no field steps),
//! and only the nuclear derivative is a central difference. The fully
//! analytic polarizability gradient (Pikulova & Neese 2026: second-order field
//! responses and their nuclear derivatives, under 10% over the Hessian) needs
//! the field–nuclear mixed second response, which is not built here; this
//! route costs `6N` reference SCFs plus `18N` CPHF solves and is exact to
//! `O(h²)` in the step.
//!
//! The translational sum rule `Σ_A ∂α/∂R_{A,j} = 0` (α does not change when
//! the whole molecule moves) holds to the difference's truncation error and is
//! reported; so is the largest `|α_kl − α_lk|`, the CPHF solve's own symmetry.

use super::{Reference, invalid};
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::autodiff::position;
use qemicore_mol::{Molecule, Point};

/// Default central-difference step in Bohr.
///
/// The analytic α is converged to the CPHF tolerance (relative 1e-9), so a
/// step of 2e-3 Bohr keeps the rounding term near 1e-6 while the `h²`
/// truncation of a smooth α stays below that.
pub const STEP: f64 = 2e-3;

/// Polarizability and its Cartesian derivatives, atomic units.
#[derive(Debug, Clone, PartialEq)]
pub struct PolarizabilityDerivative {
    /// Static polarizability at the reference, `α_kl` in Bohr³.
    pub polarizability: [[f64; 3]; 3],
    /// `derivative[B][k][l] = ∂α_kl/∂x_B`, Bohr², `B` atom-major x/y/z.
    pub derivative: Vec<[[f64; 3]; 3]>,
    /// The step used, Bohr.
    pub step: f64,
    /// Largest `|Σ_A ∂α_kl/∂R_{A,j}|`: translational sum rule.
    pub sum_rule: f64,
    /// Largest `|α_kl − α_lk|` over every geometry evaluated.
    pub asymmetry: f64,
}

/// Central differences of the analytic RHF polarizability along every
/// Cartesian coordinate.
///
/// # Errors
/// Refuses a nonpositive or nonfinite step; inherits the native reference's
/// domain, SCF, CPHF and position-integral failures at every geometry.
pub fn polarizability_derivatives(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    step: f64,
) -> Result<PolarizabilityDerivative> {
    if !(step.is_finite() && step > 0.0) {
        return Err(invalid("difference step must be positive"));
    }
    let mut asymmetry = 0.0_f64;
    let mut evaluate = |mol: &Molecule, basis: &BasisSet| -> Result<[[f64; 3]; 3]> {
        let reference = Reference::new(ctx, mol, basis)?;
        let alpha = reference.polarizability()?;
        for (k, row) in alpha.iter().enumerate() {
            for (l, value) in row.iter().enumerate() {
                asymmetry = asymmetry.max((value - alpha[l][k]).abs());
            }
        }
        Ok(alpha)
    };
    let polarizability = evaluate(mol, basis)?;
    let count = 3 * mol.len();
    let mut derivative = Vec::with_capacity(count);
    for b in 0..count {
        ctx.check_cancelled()?;
        let (mp, bp) = displaced(mol, basis, b, step);
        let (mm, bm) = displaced(mol, basis, b, -step);
        let plus = evaluate(&mp, &bp)?;
        let minus = evaluate(&mm, &bm)?;
        derivative.push(std::array::from_fn(|k| {
            std::array::from_fn(|l| {
                0.5 * ((plus[k][l] + plus[l][k]) - (minus[k][l] + minus[l][k])) / (2.0 * step)
            })
        }));
    }
    let mut sum_rule = 0.0_f64;
    for j in 0..3 {
        let mut total = [[0.0; 3]; 3];
        for d in derivative.iter().skip(j).step_by(3) {
            for (t, v) in total.iter_mut().flatten().zip(d.iter().flatten()) {
                *t += v;
            }
        }
        for t in total.iter().flatten() {
            sum_rule = sum_rule.max(t.abs());
        }
    }
    Ok(PolarizabilityDerivative {
        polarizability,
        derivative,
        step,
        sum_rule,
        asymmetry,
    })
}

impl Reference<'_> {
    /// Static analytic polarizability of this reference (three CPHF solves).
    ///
    /// # Errors
    /// Inherits position-integral and CPHF failures.
    pub fn polarizability(&self) -> Result<[[f64; 3]; 3]> {
        let atoms = self.mol.len();
        let values = position::assemble(self.ctx, self.mol, self.basis, &vec![[0.0; 3]; atoms])?;
        let operators: Vec<_> = values
            .axes
            .iter()
            .map(|axis| {
                let mut m = qemicore_tensor::dense::Matrix::zeros(axis.rows(), axis.cols());
                for i in 0..axis.rows() {
                    for j in 0..axis.cols() {
                        m.set(i, j, axis.get(i, j).value);
                    }
                }
                m
            })
            .collect();
        let response = crate::cphf::solve(
            self.ctx,
            &self.fock,
            &self.state.coefficients,
            self.state.n_occupied,
            &self.eri,
            &operators,
            1.0,
        )?;
        Ok(std::array::from_fn(|k| {
            std::array::from_fn(|l| response.tensor[k][l])
        }))
    }
}

fn displaced(mol: &Molecule, basis: &BasisSet, coordinate: usize, h: f64) -> (Molecule, BasisSet) {
    let mut mol = mol.clone();
    let atom = &mut mol.atoms[coordinate / 3];
    let mut r = [atom.position.x, atom.position.y, atom.position.z];
    r[coordinate % 3] += h;
    atom.position = Point::bohr(r[0], r[1], r[2]);
    let mut basis = basis.clone();
    for shell in &mut basis.shells {
        shell.center = mol.atoms[shell.atom].position;
    }
    (mol, basis)
}

#[cfg(test)]
mod tests;

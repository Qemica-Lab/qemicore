//! Atomic polar tensors (dipole derivatives) of the native RHF reference.
//!
//! # Two routes to one mixed derivative
//!
//! `∂μ_k/∂x_B = Z_B δ_{k,axis(B)} − ∂²E/∂λ_k∂x_B`, with `λ_k` the strength of
//! the electronic perturbation `h' = r_k` (so `∂E/∂λ_k = Tr(P r_k)`). The
//! mixed second derivative is a Hessian element between a field and a nuclear
//! coordinate, and the Hessian's assembly
//! `H_AB = L_AB + P_B:F_A − W_B:S_A` can take its single first-order response
//! from either side:
//!
//! * **Field side** ([`Reference::atomic_polar_tensor`]): three CPHF solves,
//!   one per field component, then for every nuclear coordinate only explicit
//!   derivatives — `L = Tr(P ∂r_k/∂x_B)`, `P^{λ_k}:F_B − W^{λ_k}:S_B`. This
//!   is the standard cheap route (three responses instead of `3N`) and needs
//!   no Hessian.
//! * **Nuclear side** ([`from_nuclear_densities`]): when a Hessian has already
//!   solved all `3N` nuclear responses, `∂μ/∂x_B = Σ Z R' − Tr(P'_B r) −
//!   Tr(P r'_B)` costs no solve at all; the block Hessian retains the
//!   densities for this ([`crate::cphf::block::BlockSettings::retain_densities`]).
//!   This is the contraction the existing analytic IR path performs after a
//!   per-coordinate solve.
//!
//! At convergence both routes give the same tensor (the interchange theorem);
//! the tests hold them to each other, to finite differences of the analytic
//! dipole, and to the translational sum rule `Σ_A ∂μ_k/∂R_{A,j} = Q δ_kj`.
//! The origin is the fixed coordinate zero, as in the existing IR consumer.

use super::{Reference, invalid};
use crate::cphf::directional::{self as directional, molecular::hessian::weighted};
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::autodiff::{position, response};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

/// Dipole derivatives in e (e·Bohr per Bohr), fixed coordinate origin.
#[derive(Debug, Clone, PartialEq)]
pub struct AtomicPolarTensor {
    /// `tensor[k][B] = ∂μ_k/∂x_B`, `B` atom-major x/y/z.
    pub tensor: [Vec<f64>; 3],
    /// Largest `|Σ_A ∂μ_k/∂R_{A,j} − Q δ_kj|`: the translational (acoustic)
    /// sum rule, a consistency diagnostic of basis-function motion.
    pub sum_rule: f64,
    /// CPHF iterations of the field responses (empty for the nuclear route).
    pub iterations: Vec<usize>,
    /// Their relative residuals.
    pub residuals: Vec<f64>,
}

impl Reference<'_> {
    /// Atomic polar tensors from three field responses.
    ///
    /// # Errors
    /// Inherits native assembly, CPHF and position-integral failures.
    pub fn atomic_polar_tensor(&self) -> Result<AtomicPolarTensor> {
        self.ctx.check_cancelled()?;
        let atoms = self.mol.len();
        let count = 3 * atoms;
        let c = &self.state.coefficients;
        let occupied = self.state.n_occupied;
        let fmo = c.transpose().matmul(&self.fock)?.matmul(c)?;
        let reference = directional::Reference {
            overlap: &self.overlap,
            fock: &self.fock,
            coefficients: c,
            occupied,
            repulsion: &self.eri,
        };
        let values = position::assemble(self.ctx, self.mol, self.basis, &unit(atoms, 0))?;
        let zero = Matrix::square(c.rows());
        let mut field = Vec::with_capacity(3);
        let mut iterations = Vec::with_capacity(3);
        let mut residuals = Vec::with_capacity(3);
        for axis in &values.axes {
            let r = real(axis, false);
            let solved = directional::solve(
                self.ctx,
                reference,
                directional::Perturbation {
                    overlap: &zero,
                    fock_explicit: &r,
                },
            )?;
            let (_, dw) = weighted(c, &solved.coefficients, &fmo, &solved.mo_fock, occupied);
            iterations.push(solved.iterations);
            residuals.push(solved.residual);
            field.push((solved.density.clone(), dw));
        }
        let trace = crate::driver::trace_product;
        let mut tensor = [vec![0.0; count], vec![0.0; count], vec![0.0; count]];
        #[allow(
            clippy::needless_range_loop,
            reason = "b is the Cartesian coordinate: it seeds the direction and picks the charge"
        )]
        for b in 0..count {
            self.ctx.check_cancelled()?;
            let direction = unit(atoms, b);
            let explicit = response::assemble(
                self.ctx,
                self.mol,
                self.basis,
                &self.state.density,
                &direction,
            )?;
            super::consistent(&self.overlap, &explicit.overlap)?;
            let moved = position::assemble(self.ctx, self.mol, self.basis, &direction)?;
            for k in 0..3 {
                let (density, dw) = &field[k];
                let mixed = trace(&self.state.density, &real(&moved.axes[k], true))
                    + trace(density, &explicit.fock_derivative)
                    - trace(dw, &explicit.overlap_derivative);
                let nuclear = if b % 3 == k {
                    f64::from(self.mol.atoms[b / 3].z)
                } else {
                    0.0
                };
                tensor[k][b] = nuclear - mixed;
            }
        }
        finish(self.mol, tensor, iterations, residuals)
    }
}

/// Atomic polar tensors from already-solved nuclear density derivatives.
///
/// `densities[B]` is the spin-summed relaxed `P'_B` of Cartesian `B`
/// (atom-major), in the same moving AO basis as `density`. No response is
/// solved. Works for any reference whose relaxed densities are supplied
/// (RHF, UHF or KS block Hessians all retain them on request).
///
/// # Errors
/// Refuses a density count other than `3N` or mismatched shapes; inherits
/// position-integral failures.
pub fn from_nuclear_densities(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    densities: &[Matrix<f64>],
) -> Result<AtomicPolarTensor> {
    let atoms = mol.len();
    let count = 3 * atoms;
    let n = basis.n_functions();
    if densities.len() != count
        || densities
            .iter()
            .chain(std::iter::once(density))
            .any(|p| p.rows() != n || p.cols() != n)
    {
        return Err(invalid(
            "one n by n density derivative per Cartesian is required",
        ));
    }
    let trace = crate::driver::trace_product;
    let mut tensor = [vec![0.0; count], vec![0.0; count], vec![0.0; count]];
    for (b, derivative) in densities.iter().enumerate() {
        ctx.check_cancelled()?;
        let moved = position::assemble(ctx, mol, basis, &unit(atoms, b))?;
        for (k, axis) in moved.axes.iter().enumerate() {
            let electronic =
                trace(derivative, &real(axis, false)) + trace(density, &real(axis, true));
            let nuclear = if b % 3 == k {
                f64::from(mol.atoms[b / 3].z)
            } else {
                0.0
            };
            tensor[k][b] = nuclear - electronic;
        }
    }
    finish(mol, tensor, Vec::new(), Vec::new())
}

fn finish(
    mol: &Molecule,
    tensor: [Vec<f64>; 3],
    iterations: Vec<usize>,
    residuals: Vec<f64>,
) -> Result<AtomicPolarTensor> {
    let mut sum_rule = 0.0_f64;
    for (k, row) in tensor.iter().enumerate() {
        for j in 0..3 {
            let total: f64 = (0..mol.len()).map(|a| row[3 * a + j]).sum();
            let expected = if j == k { f64::from(mol.charge) } else { 0.0 };
            sum_rule = sum_rule.max((total - expected).abs());
        }
    }
    if tensor.iter().flatten().any(|v| !v.is_finite()) || !sum_rule.is_finite() {
        return Err(invalid("nonfinite atomic polar tensor"));
    }
    Ok(AtomicPolarTensor {
        tensor,
        sum_rule,
        iterations,
        residuals,
    })
}

fn unit(atoms: usize, coordinate: usize) -> Vec<[f64; 3]> {
    let mut direction = vec![[0.; 3]; atoms];
    direction[coordinate / 3][coordinate % 3] = 1.;
    direction
}

/// Value (`derivative == false`) or tangent of a dual AO matrix.
fn real(m: &Matrix<qemicore_tensor::dual::Dual>, derivative: bool) -> Matrix<f64> {
    let mut out = Matrix::zeros(m.rows(), m.cols());
    for i in 0..m.rows() {
        for j in 0..m.cols() {
            let v = m.get(i, j);
            out.set(i, j, if derivative { v.derivative } else { v.value });
        }
    }
    out
}

#[cfg(test)]
mod tests;

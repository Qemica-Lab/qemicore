//! Starting densities carried from a nearby geometry's converged orbitals.
//!
//! # Why carry orbitals at all
//!
//! A finite-difference Hessian runs `6N` SCFs at geometries a few thousandths
//! of a bohr from one converged reference. Each starts, by default, from the
//! configured guess (core, GWH or SAD) as if nothing were known, and spends
//! most of its iterations rediscovering a density that differs from the
//! reference's by `O(h)`. Starting from the reference's own occupied orbitals
//! saves those iterations, and — more to the point for a Hessian — makes it
//! likelier that every displaced SCF lands on the reference's electronic state
//! rather than on whichever one its default start reaches.
//!
//! # Why `C (Cᵀ S' C)^(-1/2)` and not `C` itself
//!
//! The basis moves with the nuclei, so the displaced overlap `S'` differs from
//! the reference's and the reference orbitals are no longer orthonormal under
//! it: `Cᵀ S' C = 1 + O(h)`. Their density `C Cᵀ` would then hold the wrong
//! number of electrons and occupations past one, and the never-worse check
//! of [`crate::guess::provider`] would rightly refuse it. Löwdin-orthonormalizing
//! the occupied block in the new metric, `C' = C M^(-1/2)` with `M = Cᵀ S' C`,
//! is the symmetric choice: it spans the same occupied space, moves each
//! orbital least, and gives an idempotent density with exactly the right
//! electron count. The virtual orbitals are not needed — the SCF starts from a
//! density.
//!
//! # What it is not
//!
//! A reference from a *different* basis, atom ordering or electron count is
//! refused (the drivers then fall back to the configured guess), and nothing
//! here checks that the reference geometry is near the displaced one: the
//! caller carries orbitals only across a finite-difference stencil.

use qemicore_common::ctx::Ctx;
use qemicore_common::provenance::record::ProviderIdentity;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

use crate::guess::provider::{Guess, GuessInputs, InitialGuessProvider};

/// Smallest eigenvalue of `Cᵀ S' C` accepted: below it the carried orbitals
/// are nearly linearly dependent in the new metric and `M^(-1/2)` would
/// amplify noise rather than orthonormalize.
const SMALLEST_METRIC_EIGENVALUE: f64 = 1e-6;

/// The occupied orbitals of a reference geometry, offered as the starting
/// density of an SCF at a nearby geometry in the same basis.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceOrbitals {
    identity: ProviderIdentity,
    /// Occupied coefficients of each spin, `nbf × n_σ`.
    occupied: [Matrix<f64>; 2],
}

impl ReferenceOrbitals {
    /// Provider id.
    pub const ID: &'static str = "qemicore.scf.guess.reference-orbitals";

    /// From the first `occupied` columns of a restricted closed-shell
    /// reference's coefficients (both spins share them).
    ///
    /// # Errors
    /// Refuses more occupied orbitals than columns.
    pub fn restricted(coefficients: &Matrix<f64>, occupied: usize) -> Result<Self> {
        let block = leading(coefficients, occupied)?;
        Ok(Self::from_blocks(block.clone(), block))
    }

    /// From the leading occupied columns of each spin's coefficients.
    ///
    /// # Errors
    /// Refuses more occupied orbitals than columns, or spins of different
    /// basis dimension.
    pub fn unrestricted(alpha: (&Matrix<f64>, usize), beta: (&Matrix<f64>, usize)) -> Result<Self> {
        if alpha.0.rows() != beta.0.rows() {
            return Err(invalid("the two spins have different basis dimensions"));
        }
        Ok(Self::from_blocks(
            leading(alpha.0, alpha.1)?,
            leading(beta.0, beta.1)?,
        ))
    }

    fn from_blocks(alpha: Matrix<f64>, beta: Matrix<f64>) -> Self {
        Self {
            identity: ProviderIdentity::deterministic(Self::ID),
            occupied: [alpha, beta],
        }
    }
}

impl InitialGuessProvider for ReferenceOrbitals {
    fn identity(&self) -> &ProviderIdentity {
        &self.identity
    }

    fn propose(&self, ctx: &Ctx, inputs: &GuessInputs<'_>) -> Result<Guess> {
        let nbf = inputs.overlap.rows();
        let wanted = [inputs.occ.alpha, inputs.occ.beta];
        for (block, count) in self.occupied.iter().zip(wanted) {
            if block.rows() != nbf || block.cols() != count {
                return Err(invalid(
                    "the reference orbitals do not match this basis or occupation",
                ));
            }
        }
        Ok(Guess {
            alpha: carried_density(ctx, &self.occupied[0], inputs.overlap)?,
            beta: carried_density(ctx, &self.occupied[1], inputs.overlap)?,
        })
    }
}

/// `C' C'ᵀ` with `C' = C (Cᵀ S C)^(-1/2)`, symmetrized.
fn carried_density(ctx: &Ctx, c: &Matrix<f64>, overlap: &Matrix<f64>) -> Result<Matrix<f64>> {
    let n = c.rows();
    if c.cols() == 0 {
        return Ok(Matrix::zeros(n, n));
    }
    let metric = c.transpose().matmul(overlap)?.matmul(c)?;
    let (values, vectors) = linalg::eigh(ctx, &metric)?;
    if values
        .iter()
        .any(|v| !(v.is_finite() && *v > SMALLEST_METRIC_EIGENVALUE))
    {
        return Err(invalid(
            "the reference orbitals are nearly dependent in the displaced metric",
        ));
    }
    let mut scaled = vectors.clone();
    for (j, value) in values.iter().enumerate() {
        let factor = value.sqrt().recip();
        for i in 0..scaled.rows() {
            scaled.set(i, j, scaled.get(i, j) * factor);
        }
    }
    let inverse_root = scaled.matmul(&vectors.transpose())?;
    let carried = c.matmul(&inverse_root)?;
    let density = carried.matmul(&carried.transpose())?;
    let mut symmetric = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            symmetric.set(i, j, 0.5 * (density.get(i, j) + density.get(j, i)));
        }
    }
    Ok(symmetric)
}

fn leading(coefficients: &Matrix<f64>, count: usize) -> Result<Matrix<f64>> {
    if count > coefficients.cols() {
        return Err(invalid("more occupied orbitals than coefficient columns"));
    }
    let mut block = Matrix::zeros(coefficients.rows(), count);
    for i in 0..coefficients.rows() {
        for j in 0..count {
            block.set(i, j, coefficients.get(i, j));
        }
    }
    Ok(block)
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "guess.reference_orbitals".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::ScfSettings;
    use qemicore_basis::BasisSet;
    use qemicore_common::provenance::record::Outcome;
    use qemicore_ints::MdEngine;
    use qemicore_mol::{Atom, Molecule, Point};

    fn water(shift: f64) -> Molecule {
        Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.2217)).expect("O"),
                Atom::new("H", Point::bohr(shift, 1.4309, -0.8867)).expect("H"),
                Atom::new("H", Point::bohr(0.0, -1.4309, -0.8867)).expect("H"),
            ],
            0,
            1,
        )
        .expect("water")
    }

    /// A displaced RHF started from the carried reference orbitals is
    /// accepted by the never-worse check, reaches the same energy as the
    /// default start, and takes fewer iterations.
    #[test]
    fn carried_orbitals_start_a_displaced_scf_closer() {
        let ctx = Ctx::new();
        let settings = ScfSettings::default();
        let reference_mol = water(0.0);
        let basis = BasisSet::build("STO-3G", &reference_mol).expect("basis");
        let reference =
            crate::rhf::run_with(&ctx, &reference_mol, &basis, &MdEngine, settings, None)
                .expect("reference");
        let provider = ReferenceOrbitals::restricted(&reference.coefficients, reference.n_occupied)
            .expect("provider");
        let displaced = water(5e-3);
        let basis = BasisSet::build("STO-3G", &displaced).expect("basis");
        let plain = crate::rhf::run_with(&ctx, &displaced, &basis, &MdEngine, settings, None)
            .expect("plain");
        let seeded = super::super::rhf(
            &ctx, &displaced, &basis, &MdEngine, settings, None, &provider,
        )
        .expect("seeded");
        assert!(matches!(seeded.records[0].outcome, Outcome::Accepted));
        assert!((seeded.result.energy_total - plain.energy_total).abs() < 1e-8);
        assert!(
            seeded.result.iterations < plain.iterations,
            "seeded {} vs default {}",
            seeded.result.iterations,
            plain.iterations
        );
    }

    /// A reference from another occupation is refused, not forced.
    #[test]
    fn a_mismatched_reference_is_refused() {
        let ctx = Ctx::new();
        let mol = water(0.0);
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let reference =
            crate::rhf::run_with(&ctx, &mol, &basis, &MdEngine, ScfSettings::default(), None)
                .expect("reference");
        let provider = ReferenceOrbitals::restricted(&reference.coefficients, 4).expect("provider");
        let guided = super::super::rhf(
            &ctx,
            &mol,
            &basis,
            &MdEngine,
            ScfSettings::default(),
            None,
            &provider,
        )
        .expect("falls back");
        assert!(matches!(
            guided.records[0].outcome,
            Outcome::ProviderError { .. }
        ));
    }
}

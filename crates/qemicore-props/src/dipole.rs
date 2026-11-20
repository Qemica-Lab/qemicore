//! The electric dipole moment from a converged density.
//!
//! `μ = Σ_A Z_A R_A − Σ_μν P_μν ⟨μ|r|ν⟩`, the nuclear sum against the
//! electronic expectation value, from the position integrals the engine
//! provides about the coordinate origin. The result is reported about the
//! **centre of nuclear charge**: for a neutral molecule the origin does not
//! matter, and for an ion it matters by exactly `Q · (O′ − O)`, so the shift
//! is applied in closed form rather than by re-evaluating the integrals, and
//! the origin travels with the number.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::DEBYE_PER_AU_DIPOLE;
use qemicore_common::{QError, Result};
use qemicore_ints::{Axis, IntegralEngine, OneElectronOperator, operator::MolecularOperator};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::operator::OneBody;

pub mod directional;

/// A dipole moment, in atomic units, with the origin it is taken about.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dipole {
    /// `x`, `y`, `z` in `e·a₀`.
    pub au: [f64; 3],
    /// The origin, in bohr: the centre of nuclear charge.
    pub origin: [f64; 3],
}

impl Dipole {
    /// Components in Debye.
    #[must_use]
    pub fn debye(&self) -> [f64; 3] {
        self.au.map(|c| c * DEBYE_PER_AU_DIPOLE)
    }

    /// Magnitude in Debye.
    #[must_use]
    pub fn magnitude_debye(&self) -> f64 {
        let squared = self.au.iter().map(|c| c * c).sum::<f64>();
        // Preserve ordinary arithmetic bits; scale only when squaring loses
        // range even though the magnitude itself may remain representable.
        let norm = if squared.is_normal() || self.au.iter().all(|&c| c == 0.0) {
            squared.sqrt()
        } else {
            self.au[0].hypot(self.au[1]).hypot(self.au[2])
        };
        norm * DEBYE_PER_AU_DIPOLE
    }
}

/// The dipole of `density` (the spin-summed, `nbf × nbf` density) in `basis`.
///
/// # Errors
/// Propagates the engine's integral failures, a shape mismatch between the
/// density and the basis as [`QError::Numeric`], and a molecule whose electron
/// count cannot be formed.
/// Also refuses malformed Gaussian data, nonfinite density/integrals or trace
/// arithmetic (including reported units), and propagates memory admission and
/// cancellation failures.
pub fn dipole(
    ctx: &Ctx,
    engine: &dyn IntegralEngine,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
) -> Result<Dipole> {
    let representation = crate::moment_validation::basis(ctx, mol, basis)?;
    let n = representation.dimension();
    if density.rows() != n || density.cols() != n {
        return Err(QError::Numeric {
            operation: "props::dipole".into(),
            message: format!(
                "the density is {}×{} but the basis has {n} functions",
                density.rows(),
                density.cols()
            ),
        });
    }
    crate::moment_validation::finite(ctx, "props::dipole", density.as_slice().iter().copied())?;
    // Nuclear part and the centre of nuclear charge, summed in atom order.
    let mut nuclear = [0.0; 3];
    let mut charge_sum = 0.0;
    for atom in &mol.atoms {
        ctx.check_cancelled()?;
        let z = f64::from(atom.z);
        let r = [atom.position.x, atom.position.y, atom.position.z];
        for k in 0..3 {
            nuclear[k] += z * r[k];
        }
        charge_sum += z;
    }
    let origin = nuclear.map(|c| c / charge_sum.max(f64::MIN_POSITIVE));
    // Electronic part: −Σ P_μν ⟨μ|r_k|ν⟩, in index order.
    let mut electronic = [0.0; 3];
    for axis in Axis::ALL {
        let m = MolecularOperator::new(
            representation,
            mol,
            engine,
            OneElectronOperator::Dipole(axis),
        )
        .matrix(ctx)?;
        let acc = crate::expectation::density_matrix(ctx, density, &m)?;
        electronic[axis.index()] = -acc;
    }
    // About the origin: μ(O) = μ(0) − Q·O with Q the total charge.
    let total_charge = charge_sum - f64::from(mol.n_electrons()?);
    let mut au = [0.0; 3];
    for k in 0..3 {
        au[k] = nuclear[k] + electronic[k] - total_charge * origin[k];
    }
    let result = Dipole { au, origin };
    crate::moment_validation::finite(
        ctx,
        "props::dipole",
        au.into_iter()
            .chain(origin)
            .chain(result.debye())
            .chain([result.magnitude_debye()]),
    )?;
    Ok(result)
}

//! The electric quadrupole moment from a converged density.
//!
//! Second moments of the charge distribution, `M_kl = Σ_A Z_A R_Ak R_Al −
//! Σ_μν P_μν ⟨μ|r_k r_l|ν⟩`, from the engine's second-moment integrals about
//! the coordinate origin, then the **traceless** (Buckingham) tensor
//! `Θ_kl = ½ (3 M_kl − δ_kl tr M)`, which is the quantity experiment quotes
//! and the leading term of a molecule's field beyond its dipole.
//!
//! Like the dipole, the result is reported about the **centre of nuclear
//! charge**, and for the same reason: a quadrupole is origin-independent only
//! when the charge and the dipole both vanish, so the number is meaningless
//! without its origin. The shift is closed-form — `Σ q (r−O)(r−O)ᵀ = M −
//! O μᵀ − μ Oᵀ + Q O Oᵀ` with `μ` the dipole about the origin and `Q` the
//! total charge — so the integrals are evaluated once, about zero.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::DEBYE_ANGSTROM_PER_AU_QUADRUPOLE;
use qemicore_common::{QError, Result};
use qemicore_ints::{Axis, IntegralEngine, OneElectronOperator, operator::MolecularOperator};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::operator::OneBody;

/// A traceless quadrupole moment, in atomic units, with its origin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quadrupole {
    /// `Θ_kl` in `e·a₀²`, row-major `x y z`; symmetric and traceless.
    pub traceless_au: [[f64; 3]; 3],
    /// The origin, in bohr: the centre of nuclear charge.
    pub origin: [f64; 3],
}

impl Quadrupole {
    /// `Θ` in Debye·ångström.
    #[must_use]
    pub fn debye_angstrom(&self) -> [[f64; 3]; 3] {
        self.traceless_au
            .map(|row| row.map(|c| c * DEBYE_ANGSTROM_PER_AU_QUADRUPOLE))
    }
}

/// The quadrupole of `density` (the spin-summed, `nbf × nbf` density) in
/// `basis`.
///
/// # Errors
/// Propagates the engine's integral failures, a shape mismatch between the
/// density and the basis as [`QError::Numeric`], and a molecule whose electron
/// count cannot be formed.
/// Also refuses malformed Gaussian data, nonfinite density/integrals or trace
/// arithmetic (including reported units), and propagates memory admission and
/// cancellation failures.
pub fn quadrupole(
    ctx: &Ctx,
    engine: &dyn IntegralEngine,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
) -> Result<Quadrupole> {
    let representation = crate::moment_validation::basis(ctx, mol, basis)?;
    let n = representation.dimension();
    if density.rows() != n || density.cols() != n {
        return Err(QError::Numeric {
            operation: "props::quadrupole".into(),
            message: format!(
                "the density is {}×{} but the basis has {n} functions",
                density.rows(),
                density.cols()
            ),
        });
    }
    crate::moment_validation::finite(ctx, "props::quadrupole", density.as_slice().iter().copied())?;
    // Nuclear first and second moments about the origin, and the centre of
    // nuclear charge, summed in atom order.
    let mut dipole = [0.0; 3];
    let mut second = [[0.0; 3]; 3];
    let mut charge_sum = 0.0;
    for atom in &mol.atoms {
        ctx.check_cancelled()?;
        let z = f64::from(atom.z);
        let r = [atom.position.x, atom.position.y, atom.position.z];
        for k in 0..3 {
            dipole[k] += z * r[k];
            for l in 0..3 {
                second[k][l] += z * r[k] * r[l];
            }
        }
        charge_sum += z;
    }
    let origin = dipole.map(|c| c / charge_sum.max(f64::MIN_POSITIVE));
    // Electronic parts, −Σ P_μν ⟨μ|·|ν⟩, in index order.
    let expectation = |operator: OneElectronOperator| -> Result<f64> {
        let m = MolecularOperator::new(representation, mol, engine, operator).matrix(ctx)?;
        crate::expectation::density_matrix(ctx, density, &m)
    };
    for axis in Axis::ALL {
        dipole[axis.index()] -= expectation(OneElectronOperator::Dipole(axis))?;
    }
    for (k, l) in Axis::PAIRS {
        let value = expectation(OneElectronOperator::SecondMoment(k, l))?;
        second[k.index()][l.index()] -= value;
        if k != l {
            second[l.index()][k.index()] -= value;
        }
    }
    // Shift to the origin, then remove the trace.
    let total_charge = charge_sum - f64::from(mol.n_electrons()?);
    let mut shifted = [[0.0; 3]; 3];
    for k in 0..3 {
        for l in 0..3 {
            shifted[k][l] = second[k][l] - origin[k] * dipole[l] - dipole[k] * origin[l]
                + total_charge * origin[k] * origin[l];
        }
    }
    let trace = shifted[0][0] + shifted[1][1] + shifted[2][2];
    let mut traceless_au = [[0.0; 3]; 3];
    for k in 0..3 {
        for l in 0..3 {
            let delta = if k == l { trace } else { 0.0 };
            traceless_au[k][l] = 0.5 * (3.0 * shifted[k][l] - delta);
        }
    }
    let result = Quadrupole {
        traceless_au,
        origin,
    };
    crate::moment_validation::finite(
        ctx,
        "props::quadrupole",
        traceless_au
            .iter()
            .flatten()
            .copied()
            .chain(origin)
            .chain(result.debye_angstrom().into_iter().flatten()),
    )?;
    Ok(result)
}

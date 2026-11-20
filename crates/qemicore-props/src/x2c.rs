//! Picture-changed density and electric moments from native SF-X2C states.
//! No SCF dependency: all spin families supply their spin-summed AO density.
use crate::dipole::Dipole;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::{
    Axis,
    relativistic::x2c::{MolecularHamiltonian, picture_change},
};
use qemicore_mol::{Molecule, Point};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

mod higher;
mod quadrupole;
pub use higher::{HexadecapoleExpectation, OctupoleExpectation, hexadecapole, octupole};
pub use quadrupole::{QuadrupoleExpectation, quadrupole};
pub mod density;
pub mod directional;

/// Peak property allowance, in addition to the caller's reference state.
pub const WORKSPACE_BYTES: u64 = picture_change::WORKSPACE_BYTES + 1024 * 1024;

/// Fixed-decoupling expectation, not a field derivative or response certificate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DipoleExpectation {
    /// Nuclear minus picture-changed electronic first moment, at charge centre.
    pub dipole: Dipole,
    /// Electron number from the supplied two-component density and overlap.
    pub electron_count: f64,
}

/// Compute the scalar electric dipole using both primitive component lifts.
///
/// Includes spin-free one-electron picture change. It does not add omitted
/// spin-orbit/two-electron corrections, differentiate decoupling or relax the
/// orbitals in a field. The input density must belong to this Hamiltonian and
/// molecule; finite symmetric input and its electron number are checked, not
/// density representability or physical basis suitability.
///
/// # Errors
/// Inherits native position-operator limits. Refuses malformed density,
/// electron-count disagreement, cancellation, memory failure and overflow.
pub fn dipole(
    ctx: &Ctx,
    mol: &Molecule,
    h: &MolecularHamiltonian<'_>,
    density: &Matrix<f64>,
) -> Result<DipoleExpectation> {
    ctx.check_cancelled()?;
    let n = h.overlap.rows();
    if density.rows() != n
        || density.cols() != n
        || !density.all_finite()
        || !density.is_symmetric(1e-12 * density.max_abs().max(1.))
    {
        return Err(invalid(
            "requires a matching finite symmetric spin-summed density",
        ));
    }
    ctx.memory().check(WORKSPACE_BYTES)?;
    let _work = Reservation::new(ctx, 1024 * 1024)?;
    let electrons = crate::expectation::density_matrix(ctx, density, &h.overlap)?;
    let expected = f64::from(mol.n_electrons()?);
    if (electrons - expected).abs() > 1e-7 * expected.max(1.) {
        return Err(invalid(
            "density/metric electron count disagrees with the molecule",
        ));
    }
    let origin = charge_centre(mol)?;
    let mut au = [0.; 3];
    for atom in &mol.atoms {
        for (d, x) in [atom.position.x, atom.position.y, atom.position.z]
            .iter()
            .enumerate()
        {
            au[d] += f64::from(atom.z) * (x - origin[d]);
        }
    }
    for axis in Axis::ALL {
        let op = picture_change::position(
            ctx,
            mol,
            h,
            Point::bohr(origin[0], origin[1], origin[2]),
            axis,
        )?;
        au[axis.index()] -= crate::expectation::density_matrix(ctx, density, &op.matrix)?;
    }
    if au.iter().any(|v| !v.is_finite()) {
        return Err(invalid("nonfinite picture-changed dipole"));
    }
    ctx.check_cancelled()?;
    Ok(DipoleExpectation {
        dipole: Dipole { au, origin },
        electron_count: electrons,
    })
}

/// Centre of physical nuclear charge in Bohr, including finite spherical nuclei.
///
/// # Errors
/// Refuses empty, invalid or nonfinite molecules and arithmetic overflow.
pub fn charge_centre(mol: &Molecule) -> Result<[f64; 3]> {
    mol.validate()?;
    let mut centre = [0.; 3];
    let mut charge = 0.;
    for a in &mol.atoms {
        charge += f64::from(a.z);
        for (i, x) in [a.position.x, a.position.y, a.position.z]
            .iter()
            .enumerate()
        {
            centre[i] += f64::from(a.z) * x;
        }
    }
    let centre = centre.map(|v| v / charge);
    if charge <= 0. || centre.iter().any(|v| !v.is_finite()) {
        return Err(invalid(
            "requires finite positive nuclear charge and positions",
        ));
    }
    Ok(centre)
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "x2c.dipole".into(),
        message: message.into(),
    }
}

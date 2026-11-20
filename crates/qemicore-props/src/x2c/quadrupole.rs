//! Traceless scalar electric quadrupoles at the nuclear charge centre.
use super::{WORKSPACE_BYTES, charge_centre};
use crate::Quadrupole;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::{
    Axis,
    relativistic::x2c::{MolecularHamiltonian, picture_change},
};
use qemicore_mol::{Molecule, Point};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

/// Same-decoupling expectation, without a physical error certificate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadrupoleExpectation {
    /// Buckingham tensor in atomic units and its origin in Bohr.
    pub quadrupole: Quadrupole,
    /// Trace of the supplied spin-summed density with the two-component metric.
    pub electron_count: f64,
}

/// Contract scalar picture-changed second moments with the supplied density.
///
/// Uses the nuclear charge centre and Theta=(3M-I tr M)/2. Spherical finite
/// nuclear charge widths contribute an isotropic second moment that cancels
/// from this traceless tensor; their effect on the electronic lifts remains.
/// The density must belong to this molecule and retained Hamiltonian. Shape,
/// finite arithmetic and electron number are checked, not representability,
/// provenance or physical basis accuracy. No SCF or external engine is invoked.
///
/// # Errors
/// Inherits native second-moment limits and refuses malformed density, incorrect
/// electron count, nonfinite arithmetic, cancellation or insufficient memory.
/// Peak additional allowance is [`WORKSPACE_BYTES`]; the scalar result retains
/// no lease. This is not a relaxed field-gradient response or spin-orbit property.
pub fn quadrupole(
    ctx: &Ctx,
    mol: &Molecule,
    h: &MolecularHamiltonian<'_>,
    density: &Matrix<f64>,
) -> Result<QuadrupoleExpectation> {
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
    let mut moments = [[0.; 3]; 3];
    for (a, b) in Axis::PAIRS {
        let (i, j) = (a.index(), b.index());
        let mut value = 0.;
        for atom in &mol.atoms {
            let r = [atom.position.x, atom.position.y, atom.position.z];
            value += f64::from(atom.z) * (r[i] - origin[i]) * (r[j] - origin[j]);
        }
        let operator = picture_change::second_moment(
            ctx,
            mol,
            h,
            Point::bohr(origin[0], origin[1], origin[2]),
            (a, b),
        )?;
        value -= crate::expectation::density_matrix(ctx, density, &operator.matrix)?;
        moments[i][j] = value;
        moments[j][i] = value;
    }
    let trace = moments[0][0] + moments[1][1] + moments[2][2];
    let traceless_au = std::array::from_fn(|i| {
        std::array::from_fn(|j| 0.5 * (3. * moments[i][j] - if i == j { trace } else { 0. }))
    });
    if traceless_au.iter().flatten().any(|v| !v.is_finite()) {
        return Err(invalid("nonfinite picture-changed quadrupole"));
    }
    ctx.check_cancelled()?;
    Ok(QuadrupoleExpectation {
        quadrupole: Quadrupole {
            traceless_au,
            origin,
        },
        electron_count: electrons,
    })
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "x2c.quadrupole".into(),
        message: message.into(),
    }
}

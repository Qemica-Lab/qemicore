//! Electric moments of a paired valence density and frozen spherical core.
//!
//! Effective point ions carry Z-core; physical atoms and the reporting origin
//! are unchanged. Spherical frozen core second moments have an isotropic part
//! that cancels from the Buckingham tensor. No core polarization, reconstructed
//! core density, effective property-operator correction or accuracy certificate
//! is supplied. The caller must supply the density in this pair's AO ordering.
//! [`octupole`] and [`hexadecapole`] are the third and fourth moments of that
//! same valence model about the same origin, one rank per call.
//!
//! [`field_operators`] supplies the perturbation of a uniform electric field in
//! the same model: the position matrices of the explicit valence electrons
//! about the same origin. The field couples to nothing else. The electrons a
//! potential replaces are not in the model, so they do not polarize; the
//! potentials do not depend on the field, so no property-operator correction
//! appears; and the effective ions contribute a term linear in the field, which
//! leaves the second derivative alone. A response solved with these operators
//! is therefore the polarizability of the valence model, not an all-electron
//! or experimental one. No response equation is solved in this crate.
use crate::{Dipole, Quadrupole, polarizability::Polarizability};
use qemicore_basis::{BasisSet, ecp_library::PairedBasis};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::{Axis, MdEngine, OneElectronOperator, operator::MolecularOperator};
use qemicore_mol::{Molecule, Point};
use qemicore_tensor::{dense::Matrix, operator::OneBody};

pub mod directional;
mod higher;
pub use higher::{ValenceHexadecapole, ValenceOctupole, hexadecapole, octupole};

/// Versioned frozen-core effective-ion expectation and physical-origin convention.
pub const CONVENTION: &str = "paired-ecp-frozen-spherical-core-moments/1";
/// Density/metric electron-count tolerance relative to max(1, valence count).
pub const ELECTRON_TOLERANCE: f64 = 1e-7;
/// Versioned valence-electron, replaced-core and origin convention of a static
/// dipole polarizability solved with [`field_operators`].
pub const POLARIZABILITY_CONVENTION: &str = "paired-ecp-valence-static-dipole-polarizability/1";

/// Fixed-size first and traceless second moments, not relaxed responses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Moments {
    /// Effective-ion minus valence-electron first moment.
    pub dipole: Dipole,
    /// Buckingham Theta = (3 M - identity trace(M))/2.
    pub quadrupole: Quadrupole,
    /// Actual Tr(PS), checked against the paired valence count, never rescaled.
    pub electron_count: f64,
}

/// Complete additional allowance, including one native matrix and shifted copies.
/// The borrowed paired basis and density remain caller-funded.
///
/// # Errors
/// Propagates native validation, checked-size and cancellation errors.
pub fn workspace_bytes(ctx: &Ctx, pair: &PairedBasis) -> Result<u64> {
    crate::native_moments::workspace_bytes(ctx, pair.molecule(), pair.basis())
}

/// Compute both electric moments from a finite symmetric spin-summed density.
///
/// Uses the physical nuclear-charge centre, not the effective-ion charge centre.
/// Both Gaussian and ionic coordinates are shifted before integral evaluation.
/// Native overlap/position/second-moment matrices are evaluated and dropped one
/// at a time under complete parent-funded admission. No SCF is invoked, and no
/// density provenance, representability or physical accuracy is inferred from
/// the electron-count check. The fixed-size returned values need no heap lease.
///
/// # Errors
/// Refuses mismatched/nonfinite/asymmetric density, incorrect valence count,
/// nonfinite integral/report arithmetic, insufficient memory or cancellation.
pub fn moments(ctx: &Ctx, pair: &PairedBasis, density: &Matrix<f64>) -> Result<Moments> {
    ctx.check_cancelled()?;
    let bytes = workspace_bytes(ctx, pair)?;
    let n = pair.basis().n_functions();
    if density.rows() != n
        || density.cols() != n
        || !density.all_finite()
        || !density.is_symmetric(1e-12 * density.max_abs().max(1.))
    {
        return Err(invalid(
            "requires a matching finite symmetric valence density",
        ));
    }
    let work = ctx.child("ecp-moments").reserve_memory(bytes)?;
    let value = {
        let _stage = work.stage("expectation");
        work.check_cancelled()?;
        evaluate(&work, pair, density)?
    };
    work.check_cancelled()?;
    Ok(value)
}

/// The physical nuclear-charge centre, and the pair's molecule and Gaussians
/// translated so that it is the coordinate origin.
fn centred(pair: &PairedBasis) -> Result<([f64; 3], Molecule, BasisSet)> {
    let origin = crate::x2c::charge_centre(pair.molecule())?;
    let shifted = |p: Point| Point::bohr(p.x - origin[0], p.y - origin[1], p.z - origin[2]);
    let mut mol = pair.molecule().clone();
    let mut basis = pair.basis().clone();
    for atom in &mut mol.atoms {
        atom.position = shifted(atom.position);
    }
    for shell in &mut basis.shells {
        shell.center = shifted(shell.center);
    }
    Ok((origin, mol, basis))
}

fn evaluate(ctx: &Ctx, pair: &PairedBasis, density: &Matrix<f64>) -> Result<Moments> {
    let (origin, mol, basis) = centred(pair)?;
    let representation = crate::moment_validation::basis(ctx, &mol, &basis)?;
    let expectation = |operator| -> Result<f64> {
        let matrix =
            MolecularOperator::new(representation, &mol, &MdEngine, operator).matrix(ctx)?;
        crate::expectation::density_matrix(ctx, density, &matrix)
    };
    let electron_count = expectation(OneElectronOperator::Overlap)?;
    let expected = (pair.occupation().alpha + pair.occupation().beta) as f64;
    if (electron_count - expected).abs() > ELECTRON_TOLERANCE * expected.max(1.) {
        return Err(invalid(
            "density/metric electron count disagrees with paired valence occupation",
        ));
    }
    let mut au = [0.; 3];
    let mut second = [[0.; 3]; 3];
    for (atom, potential) in mol.atoms.iter().zip(pair.potentials()) {
        let charge = f64::from(potential.local().effective_charge());
        let r = [atom.position.x, atom.position.y, atom.position.z];
        for i in 0..3 {
            au[i] += charge * r[i];
            for j in 0..3 {
                second[i][j] += charge * r[i] * r[j];
            }
        }
    }
    for a in Axis::ALL {
        au[a.index()] -= expectation(OneElectronOperator::Dipole(a))?;
    }
    for (a, b) in Axis::PAIRS {
        let (i, j) = (a.index(), b.index());
        second[i][j] -= expectation(OneElectronOperator::SecondMoment(a, b))?;
        second[j][i] = second[i][j];
    }
    let trace = second[0][0] + second[1][1] + second[2][2];
    let traceless_au = std::array::from_fn(|i| {
        std::array::from_fn(|j| 0.5 * (3. * second[i][j] - if i == j { trace } else { 0. }))
    });
    let dipole = Dipole { au, origin };
    let quadrupole = Quadrupole {
        traceless_au,
        origin,
    };
    crate::moment_validation::finite(
        ctx,
        "props.ecp.moments",
        origin
            .into_iter()
            .chain(au)
            .chain(dipole.debye())
            .chain([dipole.magnitude_debye(), electron_count])
            .chain(traceless_au.into_iter().flatten())
            .chain(quadrupole.debye_angstrom().into_iter().flatten()),
    )?;
    Ok(Moments {
        dipole,
        quadrupole,
        electron_count,
    })
}

/// The uniform-field perturbation of a paired valence model.
#[derive(Debug, Clone)]
pub struct FieldOperators {
    /// `⟨μ|r_k − O_k|ν⟩` for `k = x, y, z`, in Bohr and in the pair's AO order:
    /// the position of one explicit valence electron. A field `F` adds
    /// `Σ_k F_k position[k]` to the valence one-electron Hamiltonian.
    pub position: [Matrix<f64>; 3],
    /// `O`, the physical nuclear-charge centre in Bohr; not the effective-ion
    /// centre. A second derivative with respect to the field does not depend
    /// on it, because moving it adds a multiple of the overlap matrix.
    pub origin: [f64; 3],
}

/// Complete allowance for [`field_operators`]: the native moment workspace and
/// the three matrices it returns. The borrowed pair remains caller-funded.
///
/// # Errors
/// Propagates native validation, checked-size and cancellation errors.
pub fn field_operators_bytes(ctx: &Ctx, pair: &PairedBasis) -> Result<u64> {
    let native = workspace_bytes(ctx, pair)?;
    let functions = pair.basis().n_functions();
    functions
        .checked_mul(functions)
        .and_then(|n| n.checked_mul(3 * size_of::<f64>()))
        .and_then(|n| u64::try_from(n).ok())
        .and_then(|n| n.checked_add(native))
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| QError::InvalidInput {
            field: FIELD.into(),
            message: "field-operator workspace overflow".into(),
        })
}

/// Build the three valence position matrices a uniform field couples to.
///
/// Only the explicit valence electrons carry them. The electrons a potential
/// replaces are absent from the model and get no operator, the potentials are
/// not differentiated with respect to the field, and no core-polarization
/// potential is added: a response solved with these matrices is the response
/// of the valence model. The effective ions are point charges at fixed
/// positions, whose field energy is linear and is not represented here.
///
/// Reserves [`field_operators_bytes`] while the matrices are built and releases
/// it on return; the returned matrices are caller-owned, and a caller that
/// keeps them keeps its own admission for them. No SCF or response is run.
///
/// # Errors
/// Refuses invalid native basis/molecule data, nonfinite integrals,
/// insufficient memory and cancellation.
pub fn field_operators(ctx: &Ctx, pair: &PairedBasis) -> Result<FieldOperators> {
    ctx.check_cancelled()?;
    let work = ctx
        .child("ecp-field-operators")
        .reserve_memory(field_operators_bytes(ctx, pair)?)?;
    let stage = work.stage("position");
    let (origin, mol, basis) = centred(pair)?;
    let representation = crate::moment_validation::basis(&work, &mol, &basis)?;
    let matrix = |axis| -> Result<Matrix<f64>> {
        work.check_cancelled()?;
        let matrix = MolecularOperator::new(
            representation,
            &mol,
            &MdEngine,
            OneElectronOperator::Dipole(axis),
        )
        .matrix(&work)?;
        crate::moment_validation::finite(&work, FIELD, matrix.as_slice().iter().copied())?;
        Ok(matrix)
    };
    let position = [matrix(Axis::X)?, matrix(Axis::Y)?, matrix(Axis::Z)?];
    crate::moment_validation::finite(&work, FIELD, origin)?;
    drop(stage);
    work.check_cancelled()?;
    Ok(FieldOperators { position, origin })
}

/// Summarize a raw static response solved with [`field_operators`].
///
/// `raw[k][l]` is `−∂²E/∂F_k∂F_l`, field direction first. The symmetric part is
/// the tensor; the largest `|raw_kl − raw_lk|` is kept as the solver's own
/// noise. The field is zero: no finite step was taken. Nothing here turns a
/// valence-model response into an all-electron one.
///
/// # Errors
/// Refuses a nonfinite tensor, asymmetry, isotropic mean or anisotropy rather
/// than publishing a value that would serialize as null.
pub fn valence_polarizability(raw: &[[f64; 3]; 3]) -> Result<Polarizability> {
    let tensor_au = std::array::from_fn(|i| std::array::from_fn(|j| 0.5 * (raw[i][j] + raw[j][i])));
    let asymmetry = [(0, 1), (0, 2), (1, 2)]
        .into_iter()
        .map(|(i, j)| (raw[i][j] - raw[j][i]).abs())
        .fold(0.0_f64, f64::max);
    let summary = Polarizability {
        tensor_au,
        field: 0.,
        asymmetry,
    };
    if raw.iter().flatten().any(|v| !v.is_finite())
        || !asymmetry.is_finite()
        || !summary.isotropic().is_finite()
        || !summary.anisotropy().is_finite()
    {
        return Err(QError::Numeric {
            operation: FIELD.into(),
            message: "nonfinite response tensor, asymmetry or scalar summary".into(),
        });
    }
    Ok(summary)
}

const FIELD: &str = "props.ecp.polarizability";

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "props.ecp.moments".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;

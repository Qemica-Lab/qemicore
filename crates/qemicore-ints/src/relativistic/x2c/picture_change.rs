//! Spin-free electric position/second-moment operators in the SAME X2C subspace.
//!
//! For primitive lifts L=R C and K=X R C, the even RKB position operator is
//! `L^T <r-O> L + K^T <p.(r-O).p> K/(4c²)`. This is a fixed-decoupling
//! expectation operator, not a derivative of field-dependent decoupling, SCF
//! orbital response, or a two-electron picture-change correction.
//! [`second_moment`] applies the same projection to the full multiplicative
//! second moment, never to a product of separately projected positions, and
//! [`higher_moment`] does the same for the third and fourth moments.
//! See DIRAC's X2C tutorial, Omega_2c=[U^dagger Omega_4c U]_++:
//! <https://www.diracprogram.org/doc/release-13/tutorials/two_component_hamiltonians/x2c_mol_loc.html>.

use super::{MAX_AOS, MolecularHamiltonian, congruence, integrals, invalid, numeric};
use crate::{Axis, backend::native::mcmurchie_davidson as md};
use qemicore_common::{Result, ctx::Ctx, units::SPEED_OF_LIGHT_AU};
use qemicore_mol::{Molecule, Point};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

mod higher_moment;
mod second_moment;
pub use higher_moment::{HIGHER_MOMENT_CONVENTION, HigherMoment, higher_moment};
pub use second_moment::{SECOND_MOMENT_CONVENTION, SecondMoment, second_moment};

/// Versioned scalar property convention, not an energy derivative convention.
pub const CONVENTION: &str = "sf-x2c-rkb-position/1";
/// Peak native operator workspace, excluding the caller's retained Hamiltonian.
pub const WORKSPACE_BYTES: u64 = 4 * 1024 * 1024;
const OUTPUT_BYTES: u64 = 1024 * 1024;

/// One position component in the original contracted two-component AO basis.
#[derive(Debug)]
pub struct Position<'ctx> {
    /// Real symmetric position matrix, Bohr. No electronic charge sign included.
    pub matrix: Matrix<f64>,
    /// Cartesian component.
    pub axis: Axis,
    /// Explicit origin in Bohr.
    pub origin_bohr: [f64; 3],
    _storage: Reservation<'ctx>,
}

/// Transform an electric position component using the supplied native lifts.
///
/// Nuclear charge shape affects the lifts, not the electric position operator.
/// The caller must supply the Hamiltonian for this molecule; mutable public
/// Hamiltonian fields are shape/finite checked, not cryptographically attested.
/// No energy, SCF solve, finite difference or external engine is used.
///
/// # Errors
/// Inherits the atom-attached Cartesian/pure s/p/d and 128-AO native domain.
/// Refuses malformed lifts/overlap, nonfinite or out-of-domain origins, numeric
/// overflow, cancellation and insufficient memory. Retains 1 MiB until drop.
pub fn position<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    h: &MolecularHamiltonian<'_>,
    origin: Point,
    axis: Axis,
) -> Result<Position<'ctx>> {
    ctx.check_cancelled()?;
    let basis = h.expansion.basis();
    integrals::validate(mol, basis)?;
    let origin = [origin.x, origin.y, origin.z];
    let (nu, nc) = (basis.n_functions(), h.overlap.rows());
    if !(1..=MAX_AOS).contains(&nc)
        || h.overlap.cols() != nc
        || !h.overlap.all_finite()
        || h.primitive.overlap.rows() != nu
        || h.primitive.overlap.cols() != nu
        || !h.primitive.overlap.all_finite()
        || [&h.large_component, &h.small_component]
            .into_iter()
            .any(|m| m.rows() != nu || m.cols() != nc || !m.all_finite())
        || origin.iter().any(|x| !x.is_finite() || x.abs() > 1e6)
    {
        return Err(invalid(
            "position requires matching finite lifts/metrics and an origin within 1e6 Bohr",
        ));
    }
    ctx.memory().check(WORKSPACE_BYTES)?;
    let storage = Reservation::new(ctx, OUTPUT_BYTES)?;
    let _work = Reservation::new(ctx, WORKSPACE_BYTES - OUTPUT_BYTES)?;
    let (large, small) = primitive_position(ctx, basis, &h.primitive.overlap, origin, axis)?;
    let matrix = congruence(&h.large_component, &large)?.axpy(
        1. / (4. * SPEED_OF_LIGHT_AU.powi(2)),
        &congruence(&h.small_component, &small)?,
    )?;
    if !matrix.all_finite() {
        return Err(numeric("nonfinite picture-changed position"));
    }
    ctx.check_cancelled()?;
    Ok(Position {
        matrix,
        axis,
        origin_bohr: origin,
        _storage: storage,
    })
}

fn primitive_position(
    ctx: &Ctx,
    basis: &qemicore_basis::BasisSet,
    overlap: &Matrix<f64>,
    origin: [f64; 3],
    axis: Axis,
) -> Result<(Matrix<f64>, Matrix<f64>)> {
    let n = basis.n_functions();
    let (mut large, mut small) = (Matrix::square(n), Matrix::square(n));
    let offsets = basis.shell_offsets();
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells[..=i].iter().enumerate() {
            ctx.check_cancelled()?;
            let l = md::dipole_block(si, sj, axis);
            let s = md::momentum_position_at(
                ctx,
                si,
                sj,
                [si.center.x, si.center.y, si.center.z],
                [sj.center.x, sj.center.y, sj.center.z],
                origin,
                axis,
            )?;
            for mu in 0..si.size() {
                for nv in 0..sj.size() {
                    let (a, b) = (offsets[i] + mu, offsets[j] + nv);
                    let k = mu * sj.size() + nv;
                    let lv = l[k] - origin[axis.index()] * overlap.get(a, b);
                    large.set(a, b, lv);
                    large.set(b, a, lv);
                    small.set(a, b, s[k]);
                    small.set(b, a, s[k]);
                }
            }
        }
    }
    Ok((large, small))
}

#[cfg(test)]
mod tests;

//! Scalar electric second moments in the retained electronic subspace.
use super::{OUTPUT_BYTES, WORKSPACE_BYTES};
use crate::{
    Axis,
    backend::native::mcmurchie_davidson as md,
    relativistic::x2c::{MAX_AOS, MolecularHamiltonian, congruence, integrals, invalid, numeric},
};
use qemicore_common::{Result, ctx::Ctx, units::SPEED_OF_LIGHT_AU};
use qemicore_mol::{Molecule, Point};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

/// Versioned fixed-decoupling scalar RKB second-moment convention.
pub const SECOND_MOMENT_CONVENTION: &str = "sf-x2c-rkb-second-moment/1";

/// One component of (r-O)(r-O)^T in the contracted two-component AO basis.
#[derive(Debug)]
pub struct SecondMoment<'ctx> {
    /// Real symmetric matrix, Bohr squared, without an electronic charge sign.
    pub matrix: Matrix<f64>,
    /// Cartesian axes. Interchanging them represents the same operator.
    pub axes: (Axis, Axis),
    /// Explicit operator origin, in Bohr.
    pub origin_bohr: [f64; 3],
    _storage: Reservation<'ctx>,
}

/// Transform the full scalar second moment using both retained primitive lifts.
///
/// Evaluates L^T f L + K^T(p.f.p)K/(4c²) for f=(r_k-O_k)(r_l-O_l).
/// This is not the product of separately transformed positions. It supplies a
/// fixed-decoupling expectation, not a field-gradient or relaxed SCF response.
/// Nuclear shape affects the supplied lifts, not this electronic operator.
/// The caller must supply the matching molecular Hamiltonian; structural checks
/// do not establish provenance or physical accuracy.
///
/// # Errors
/// Inherits the native atom-attached Cartesian/pure s/p/d, 128-AO domain.
/// Refuses malformed/nonfinite lifts and metrics, origins outside ±1e6 Bohr,
/// overflow, cancellation and insufficient memory. The peak is
/// [`WORKSPACE_BYTES`]; 1 MiB remains reserved until the result is dropped.
pub fn second_moment<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    h: &MolecularHamiltonian<'_>,
    origin: Point,
    axes: (Axis, Axis),
) -> Result<SecondMoment<'ctx>> {
    ctx.check_cancelled()?;
    validate(mol, h, origin)?;
    ctx.memory().check(WORKSPACE_BYTES)?;
    let storage = Reservation::new(ctx, OUTPUT_BYTES)?;
    let _work = Reservation::new(ctx, WORKSPACE_BYTES - OUTPUT_BYTES)?;
    let origin = [origin.x, origin.y, origin.z];
    let (large, small) = primitive(ctx, h.expansion.basis(), origin, axes)?;
    let matrix = congruence(&h.large_component, &large)?.axpy(
        1. / (4. * SPEED_OF_LIGHT_AU.powi(2)),
        &congruence(&h.small_component, &small)?,
    )?;
    if !matrix.all_finite() {
        return Err(numeric("nonfinite picture-changed second moment"));
    }
    ctx.check_cancelled()?;
    Ok(SecondMoment {
        matrix,
        axes,
        origin_bohr: origin,
        _storage: storage,
    })
}

fn validate(mol: &Molecule, h: &MolecularHamiltonian<'_>, origin: Point) -> Result<()> {
    let basis = h.expansion.basis();
    integrals::validate(mol, basis)?;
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
        || [origin.x, origin.y, origin.z]
            .iter()
            .any(|x| !x.is_finite() || x.abs() > 1e6)
    {
        return Err(invalid(
            "second moment requires matching finite lifts/metrics and an origin within 1e6 Bohr",
        ));
    }
    Ok(())
}

fn primitive(
    ctx: &Ctx,
    basis: &qemicore_basis::BasisSet,
    origin: [f64; 3],
    axes: (Axis, Axis),
) -> Result<(Matrix<f64>, Matrix<f64>)> {
    let n = basis.n_functions();
    let (mut large, mut small) = (Matrix::square(n), Matrix::square(n));
    let offsets = basis.shell_offsets();
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells[..=i].iter().enumerate() {
            let (l, s) = md::second_moment_rkb_at(
                ctx,
                si,
                sj,
                [si.center.x, si.center.y, si.center.z],
                [sj.center.x, sj.center.y, sj.center.z],
                origin,
                axes,
            )?;
            for mu in 0..si.size() {
                for nv in 0..sj.size() {
                    let (a, b) = (offsets[i] + mu, offsets[j] + nv);
                    let k = mu * sj.size() + nv;
                    large.set(a, b, l[k]);
                    large.set(b, a, l[k]);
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

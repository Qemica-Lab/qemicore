//! Scalar electric third and fourth moments in the retained electronic subspace.
//!
//! The operator is the multiplicative product `f = Π_a (r_a - O_a)` over three
//! or four Cartesian axes, lifted exactly as the position and second moment
//! are: `L^T <f> L + K^T <p.f.p> K/(4c²)`. The small block is
//! `<p.f.p>_μν = Σ_d ∫ ∂_d φ_μ f ∂_d φ_ν`, obtained here by differentiating
//! the native Hermite moment once in each Gaussian centre with hyper-dual
//! arithmetic: a centre moves a Gaussian against its own electron coordinate,
//! and `O` is held fixed. No angular momentum is raised, so the existing
//! s/p/d tables are not extended.
use super::{OUTPUT_BYTES, WORKSPACE_BYTES};
use crate::{
    Axis,
    backend::native::mcmurchie_davidson as md,
    relativistic::x2c::{MAX_AOS, MolecularHamiltonian, congruence, integrals, invalid, numeric},
};
use qemicore_basis::Shell;
use qemicore_common::{Result, ctx::Ctx, units::SPEED_OF_LIGHT_AU};
use qemicore_mol::{Molecule, Point};
use qemicore_tensor::{
    dense::Matrix,
    dual::{Dual, HyperDual},
    workspace::Reservation,
};

/// Versioned fixed-decoupling scalar RKB third- and fourth-moment convention.
pub const HIGHER_MOMENT_CONVENTION: &str = "sf-x2c-rkb-higher-moment/1";

/// One component of the rank-three or rank-four product of `r-O` in the
/// contracted two-component AO basis.
#[derive(Debug)]
pub struct HigherMoment<'ctx> {
    /// Real symmetric matrix, Bohr cubed or Bohr to the fourth, without an
    /// electronic charge sign.
    pub matrix: Matrix<f64>,
    /// Power of the x, y and z displacement; they sum to the rank, three or
    /// four. The order the axes were supplied in does not enter.
    pub powers: [u8; 3],
    /// Explicit operator origin, in Bohr.
    pub origin_bohr: [f64; 3],
    _storage: Reservation<'ctx>,
}

/// Transform one scalar third or fourth moment using both retained lifts.
///
/// Evaluates `L^T f L + K^T(p.f.p)K/(4c²)` for `f = Π_a (r_a-O_a)` over the
/// supplied axes. This is the full multiplicative operator, never a product of
/// separately transformed positions, and it is a fixed-decoupling expectation
/// operator: not a derivative of field-gradient-dependent decoupling, not a
/// relaxed SCF response and not a two-electron picture-change correction.
/// Nuclear shape affects the supplied lifts, not this electronic operator.
/// The caller must supply the matching molecular Hamiltonian; structural checks
/// do not establish provenance or physical accuracy.
///
/// # Errors
/// Refuses any rank but three or four: ranks one and two are
/// [`super::position`] and [`super::second_moment`], under their own
/// conventions. Inherits the native atom-attached Cartesian/pure s/p/d, 128-AO
/// domain. Refuses malformed/nonfinite lifts and metrics, origins outside
/// ±1e6 Bohr, nonfinite integrals, cancellation and insufficient memory. The
/// peak is [`WORKSPACE_BYTES`]; 1 MiB remains reserved until the result is
/// dropped.
pub fn higher_moment<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    h: &MolecularHamiltonian<'_>,
    origin: Point,
    axes: &[Axis],
) -> Result<HigherMoment<'ctx>> {
    ctx.check_cancelled()?;
    let powers = powers(axes)?;
    validate(mol, h, origin)?;
    ctx.memory().check(WORKSPACE_BYTES)?;
    let storage = Reservation::new(ctx, OUTPUT_BYTES)?;
    let _work = Reservation::new(ctx, WORKSPACE_BYTES - OUTPUT_BYTES)?;
    let origin = [origin.x, origin.y, origin.z];
    let (large, small) = primitive(ctx, h.expansion.basis(), origin, powers)?;
    let matrix = transform(
        &h.large_component,
        &h.small_component,
        &large,
        &small,
        SPEED_OF_LIGHT_AU,
    )?;
    ctx.check_cancelled()?;
    Ok(HigherMoment {
        matrix,
        powers,
        origin_bohr: origin,
        _storage: storage,
    })
}

/// Count each axis; only three or four axes name an operator of this module.
fn powers(axes: &[Axis]) -> Result<[u8; 3]> {
    if !(3..=4).contains(&axes.len()) {
        return Err(invalid(
            "higher moment requires three or four Cartesian axes; ranks one and two are the position and second-moment operators",
        ));
    }
    let mut powers = [0_u8; 3];
    for axis in axes {
        powers[axis.index()] += 1;
    }
    Ok(powers)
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
            "higher moment requires matching finite lifts/metrics and an origin within 1e6 Bohr",
        ));
    }
    Ok(())
}

/// Both lifted blocks at an explicit speed of light, so that the
/// nonrelativistic limit can be taken with lifts decoupled at that speed.
fn transform(
    large_lift: &Matrix<f64>,
    small_lift: &Matrix<f64>,
    large: &Matrix<f64>,
    small: &Matrix<f64>,
    speed_of_light: f64,
) -> Result<Matrix<f64>> {
    let matrix = congruence(large_lift, large)?.axpy(
        1. / (4. * speed_of_light.powi(2)),
        &congruence(small_lift, small)?,
    )?;
    if !matrix.all_finite() {
        return Err(numeric("nonfinite picture-changed higher moment"));
    }
    Ok(matrix)
}

fn primitive(
    ctx: &Ctx,
    basis: &qemicore_basis::BasisSet,
    origin: [f64; 3],
    powers: [u8; 3],
) -> Result<(Matrix<f64>, Matrix<f64>)> {
    let n = basis.n_functions();
    let (mut large, mut small) = (Matrix::square(n), Matrix::square(n));
    let offsets = basis.shell_offsets();
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells[..=i].iter().enumerate() {
            ctx.check_cancelled()?;
            let (l, s) = blocks(si, sj, origin, powers)?;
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

/// Both diagonal RKB blocks of `f` for one shell pair, without 1/(4c²).
///
/// The large block is the native moment. The small block sums, over the three
/// directions, the mixed derivative of that same moment in the bra and the ket
/// centre: `∂φ/∂A_d = -∂φ/∂r_d` on each side, so the two signs cancel and the
/// result is `∫ ∂_d φ_μ f ∂_d φ_ν`. The origin carries no seed.
fn blocks(
    si: &Shell,
    sj: &Shell,
    origin: [f64; 3],
    powers: [u8; 3],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let a = [si.center.x, si.center.y, si.center.z];
    let b = [sj.center.x, sj.center.y, sj.center.z];
    let large = md::moment_at(si, sj, a, b, powers, origin);
    let fixed = origin.map(|x| HyperDual::constant(Dual::constant(x)));
    let mut small = vec![0.; large.len()];
    for d in 0..3 {
        let bra = std::array::from_fn(|k| HyperDual::directions(a[k], f64::from(k == d), 0.));
        let ket = std::array::from_fn(|k| HyperDual::directions(b[k], 0., f64::from(k == d)));
        for (sum, value) in small
            .iter_mut()
            .zip(md::moment_at(si, sj, bra, ket, powers, fixed))
        {
            *sum += value.derivative.derivative;
        }
    }
    if large.iter().chain(&small).any(|x| !x.is_finite()) {
        return Err(numeric("nonfinite RKB higher-moment integral"));
    }
    Ok((large, small))
}

#[cfg(test)]
mod tests;

//! Site-preserving Niggli basis reduction for bulk crystals.
//!
//! Fractional columns transform by U^-T when ordered lattice rows transform by
//! U. Sites are neither wrapped nor permuted, merged or fitted. This can precede
//! native symmetry/primitive searches whose cost otherwise grows with input
//! basis shear; it does not itself detect symmetry or translation multiplicity.

use super::{IDENTITY, Matrix, Reduction as LatticeReduction, Settings};
use crate::{Crystal, Site, crystal::admit, lattice::invalid};
use qemicore_common::{Result, ctx::Ctx, units::Length};
use qemicore_tensor::workspace::Reservation;

/// Identity of native Niggli lattice and unwrapped fractional-site rebasing.
pub const METHOD: &str = "native-niggli-crystal/1";

/// Reduced lattice and sites with an explicit, index-preserving input relation.
#[derive(Debug)]
pub struct Reduction<'ctx> {
    crystal: Crystal,
    lattice: LatticeReduction,
    inverse: Matrix,
    max_residual: Length,
    tolerance: Length,
    _storage: Reservation<'ctx>,
}

impl Reduction<'_> {
    /// Same sites and elements in the same order, in the reduced lattice basis.
    pub fn crystal(&self) -> &Crystal {
        &self.crystal
    }
    /// Reduction work, forward integer basis transform and metric diagnostics.
    pub fn lattice_reduction(&self) -> &LatticeReduction {
        &self.lattice
    }
    /// Exact integer U^-1. New fractional row coordinates equal old row times U^-1.
    pub fn inverse_transform(&self) -> [[i64; 3]; 3] {
        self.inverse
    }
    /// Largest measured same-index Cartesian displacement, without lattice wrapping.
    pub fn max_cartesian_residual(&self) -> Length {
        self.max_residual
    }
    /// Explicit caller-supplied Cartesian reconstruction tolerance.
    pub fn tolerance(&self) -> Length {
        self.tolerance
    }
}

/// Reduce the bulk lattice and transform every site with its exact integer inverse.
///
/// This is a change of representation, not a site-symmetry fit. No electronic
/// state, point charge, origin shift or Cartesian rotation is introduced. Site
/// storage at or above the shared 1 MiB reservation threshold remains admitted
/// while the result lives; smaller buffers follow the shared untracked policy.
/// The fractional coordinates
/// remain unwrapped so that the same Cartesian positions can be checked directly.
///
/// # Errors
/// Refuses partial periodicity, nonfinite/negative Cartesian tolerance,
/// fractional magnitudes at least 2^52, inexactly representable integer inverses,
/// Cartesian reconstruction outside tolerance, memory failure and cancellation.
/// Lattice work/domain refusals propagate without a partial crystal.
pub fn run<'ctx>(
    ctx: &'ctx Ctx,
    crystal: &Crystal,
    settings: Settings,
    tolerance: Length,
) -> Result<Reduction<'ctx>> {
    ctx.check_cancelled()?;
    if crystal.periodic() != [true; 3] {
        return Err(invalid(
            "niggli.periodic",
            "crystal rebasing requires bulk periodicity",
        ));
    }
    if !tolerance.as_bohr().is_finite() || tolerance.as_bohr() < 0. {
        return Err(invalid(
            "niggli.site_tolerance",
            "expected a nonnegative finite length",
        ));
    }
    let storage = admit(ctx, crystal.sites().len(), 128)?;
    let lattice = super::run(ctx, crystal.lattice(), settings)?;
    let inverse = inverse(lattice.transform)?;
    let mut sites = Vec::with_capacity(crystal.sites().len());
    let mut max_residual = 0.0_f64;
    for site in crystal.sites() {
        ctx.check_cancelled()?;
        let old = site.fractional;
        check_fractional(old)?;
        let fractional = if inverse == IDENTITY {
            old
        } else {
            std::array::from_fn(|i| {
                (old[0] * inverse[0][i] as f64 + old[1] * inverse[1][i] as f64)
                    + old[2] * inverse[2][i] as f64
            })
        };
        check_fractional(fractional)?;
        let a = crystal.lattice().cartesian(old)?;
        let b = lattice.lattice.cartesian(fractional)?;
        let residual = (a.x - b.x).hypot(a.y - b.y).hypot(a.z - b.z);
        if !residual.is_finite() || residual > tolerance.as_bohr() {
            return Err(invalid(
                "niggli.sites",
                "Cartesian reconstruction exceeds site tolerance",
            ));
        }
        max_residual = max_residual.max(residual);
        sites.push(Site {
            z: site.z,
            fractional,
        });
    }
    let reduced = Crystal::new(ctx, lattice.lattice, [true; 3], sites)?;
    ctx.check_cancelled()?;
    Ok(Reduction {
        crystal: reduced,
        lattice,
        inverse,
        max_residual: Length::bohr(max_residual),
        tolerance,
        _storage: storage,
    })
}

fn check_fractional(f: [f64; 3]) -> Result<()> {
    if f.iter()
        .any(|x| !x.is_finite() || x.abs() >= 4_503_599_627_370_496.)
    {
        return Err(invalid(
            "niggli.sites",
            "fractional magnitudes must be below 2^52",
        ));
    }
    Ok(())
}

fn inverse(u: Matrix) -> Result<Matrix> {
    let cofactor: [[i128; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            i128::from(u[(i + 1) % 3][(j + 1) % 3]) * i128::from(u[(i + 2) % 3][(j + 2) % 3])
                - i128::from(u[(i + 1) % 3][(j + 2) % 3]) * i128::from(u[(i + 2) % 3][(j + 1) % 3])
        })
    });
    let determinant = (0..3).fold(0_i128, |v, j| v + i128::from(u[0][j]) * cofactor[0][j]);
    if determinant != 1 {
        return Err(invalid(
            "niggli.transform",
            "expected a proper unimodular transform",
        ));
    }
    let mut out = [[0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            if cofactor[j][i].abs() > 9_007_199_254_740_992 {
                return Err(invalid(
                    "niggli.transform",
                    "integer inverse exceeds exact f64 range",
                ));
            }
            *value = i64::try_from(cofactor[j][i])
                .map_err(|_| invalid("niggli.transform", "integer inverse overflow"))?;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::inverse;
    use crate::niggli::IDENTITY;

    #[test]
    fn cofactor_inverse_has_the_correct_orientation_and_rejects_nonunimodular_input() {
        let u = [[1, 2, 7], [0, 1, 3], [0, 0, 1]];
        let inv = inverse(u).unwrap();
        assert_eq!(inv, [[1, -2, -1], [0, 1, -3], [0, 0, 1]]);
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(
                    (0..3).map(|k| u[i][k] * inv[k][j]).sum::<i64>(),
                    IDENTITY[i][j]
                );
                assert_eq!(
                    (0..3).map(|k| inv[i][k] * u[k][j]).sum::<i64>(),
                    IDENTITY[i][j]
                );
            }
        }
        assert!(inverse([[2, 0, 0], [0, 1, 0], [0, 0, 1]]).is_err());
        assert!(inverse([[1, 0, 0], [0, 1, 0], [0, 0, -1]]).is_err());
    }
}

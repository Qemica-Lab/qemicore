//! Adjacent-grid comparison of independently seeded native relaxed scans.
//!
//! Potential agreement and geometry agreement at shared angles are finite-grid
//! evidence only. Non-nested grids share only a subset of their points. No
//! continuous branch, minimum, inertia model or physical accuracy is certified.
//! The grid schedule itself is driven by [`super::super::model::refinement`].

use super::{Energy, Length, Molecule, Scan, align, finite, invalid};
use qemicore_common::{Result, ctx::Ctx};

/// Adjacent-grid changes in fitted potentials and exactly shared geometries.
#[derive(Debug, Clone, Copy)]
pub struct Changes {
    /// Triangle envelope of the relative-potential difference, Hartree.
    /// An exact-arithmetic bound, not an outward-rounded numerical certificate.
    pub potential_envelope: Energy,
    /// Largest properly aligned, atom-order-preserving shared-point RMSD, Bohr.
    pub maximum_common_rmsd: Length,
    /// Number of exactly shared training/midpoint samples plus closure.
    pub compared_geometries: usize,
}

pub(crate) fn aligned_rmsd(ctx: &Ctx, before: &Molecule, after: &Molecule) -> Result<Length> {
    ctx.check_cancelled()?;
    let aligned = align::superpose(ctx, before, after)?;
    Ok(Length::bohr(finite(align::rmsd(before, &aligned))?))
}

pub(crate) fn compare(ctx: &Ctx, previous: &Scan, current: &Scan) -> Result<Changes> {
    let a = previous.potential.fourier();
    let b = current.potential.fourier();
    if a.coefficients.len() != b.coefficients.len() {
        return Err(invalid(
            "refinement must retain the requested harmonic count",
        ));
    }
    let mut envelope = finite(a.offset.as_hartree() - b.offset.as_hartree())?.abs();
    for (p, c) in a.coefficients.iter().zip(b.coefficients) {
        let cosine = finite(p[0].as_hartree() - c[0].as_hartree())?;
        let sine = finite(p[1].as_hartree() - c[1].as_hartree())?;
        envelope = finite(envelope + cosine.hypot(sine))?;
    }
    let (pn, cn) = (previous.settings.scan.points, current.settings.scan.points);
    let mut largest =
        aligned_rmsd(ctx, &previous.closure.molecule, &current.closure.molecule)?.as_bohr();
    let mut count = 1;
    for j in 0..2 * pn {
        let cross = j * cn;
        if cross.is_multiple_of(pn) {
            largest = largest.max(
                aligned_rmsd(
                    ctx,
                    &point(previous, j).molecule,
                    &point(current, cross / pn).molecule,
                )?
                .as_bohr(),
            );
            count += 1;
        }
    }
    Ok(Changes {
        potential_envelope: Energy::hartree(envelope),
        maximum_common_rmsd: Length::bohr(largest),
        compared_geometries: count,
    })
}

fn point(scan: &Scan, index: usize) -> &super::Point {
    if index.is_multiple_of(2) {
        &scan.training[index / 2]
    } else {
        &scan.midpoints[index / 2]
    }
}

#[cfg(test)]
mod tests;

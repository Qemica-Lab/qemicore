//! Uniform geometry scaling and a bounded closest-image descent on actual faces.
use super::{Cell, Lattice, Result, error, geometry::norm, validate};
use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_mol::Point;

impl Cell {
    /// Uniformly scale the validated geometry without changing its index stencil.
    /// No new polygons or heap buffers are constructed. Geometry diagnostics are
    /// recomputed against the scaled lattice; this does not revalidate a density.
    /// # Errors
    /// Refuses nonpositive/nonfinite factors, unrepresentable scaled lattices or
    /// faces, and unresolved volume/metric identities.
    pub fn scaled(&self, factor: f64) -> Result<Self> {
        if !factor.is_finite() || factor <= 0. {
            return Err(error("scale must be finite and positive"));
        }
        if factor.to_bits() == 1_f64.to_bits() {
            return Ok(*self);
        }
        let lattice = |l: &Lattice| {
            Lattice::new(
                l.vectors_bohr()
                    .map(|v| v.map(|x| Length::bohr(x * factor))),
            )
        };
        let mut result = *self;
        result.lattice = lattice(&self.lattice)?;
        result.reduced = lattice(&self.reduced)?;
        for face in &mut result.faces[..result.len] {
            face.distance_bohr *= factor;
            face.area_bohr2 *= factor * factor;
            if !face.distance_bohr.is_finite()
                || face.distance_bohr <= 0.
                || !face.area_bohr2.is_finite()
                || face.area_bohr2 <= 0.
            {
                return Err(error("scaled face is not representable"));
            }
        }
        validate(&mut result)?;
        Ok(result)
    }

    /// Compute a Cartesian periodic image displacement using the actual cell.
    /// Reduced-basis fractional rounding supplies a short initial image, not an
    /// asserted nearest one. Strict distance-decreasing moves across Voronoi
    /// neighbor faces continue until no face offers a shorter image. Ties retain
    /// the first image in deterministic face order. Geometry and arithmetic are
    /// finite-precision; this is not a certified closest-vector enclosure.
    /// # Errors
    /// Refuses nonfinite or fractionally unresolvable input, 128 exhausted descent
    /// steps, nonfinite distance arithmetic and cancellation. No partial image is
    /// returned when the work limit is reached.
    pub fn minimum_image(&self, ctx: &Ctx, displacement: [Length; 3]) -> Result<[Length; 3]> {
        ctx.check_cancelled()?;
        let p = displacement.map(Length::as_bohr);
        let fractional = self.reduced.fractional(Point::bohr(p[0], p[1], p[2]))?;
        if fractional.iter().any(|x| x.abs() >= 4_503_599_627_370_496.) {
            return Err(error(
                "image input exceeds resolved fractional-coordinate domain",
            ));
        }
        let p = self.reduced.cartesian(fractional.map(|x| x - x.round()))?;
        let mut current = [p.x, p.y, p.z];
        for _ in 0..128 {
            ctx.check_cancelled()?;
            let mut best = norm(current);
            if !best.is_finite() {
                return Err(error("image distance overflow"));
            }
            let mut next = None;
            for face in self.faces() {
                let p = self.lattice.cartesian(face.offset.map(|n| n as f64))?;
                let candidate = [current[0] - p.x, current[1] - p.y, current[2] - p.z];
                let distance = norm(candidate);
                if !distance.is_finite() {
                    return Err(error("image distance overflow"));
                }
                if distance < best {
                    best = distance;
                    next = Some(candidate);
                }
            }
            if let Some(next) = next {
                current = next;
            } else {
                ctx.check_cancelled()?;
                return Ok(current.map(Length::bohr));
            }
        }
        Err(error("closest-image face descent work limit exceeded"))
    }
}

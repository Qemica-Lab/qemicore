//! Ordered lattice vectors and fixed-order coordinate transformations.

use qemicore_common::units::{Angle, Length};
use qemicore_common::{QError, Result};
use qemicore_mol::Point;

/// Validated cell basis, retaining input handedness and vector order.
///
/// Vector lengths are restricted to `1e-6..=1e6` Bohr, and the absolute
/// determinant of the three unit directions must exceed `1e-12`. These are
/// numerical-domain guards, not a crystallographic accuracy certificate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lattice {
    vectors: [[f64; 3]; 3],
    dual: [[f64; 3]; 3],
    signed_volume: f64,
}

impl Lattice {
    /// Construct the conventional right-handed Cartesian setting from lengths
    /// `[a,b,c]` and angles `[alpha(b,c),beta(a,c),gamma(a,b)]`. The a vector lies
    /// along +x, b lies in the xy plane with positive y, and c has positive z.
    /// No primitive-cell or space-group standardization is performed.
    ///
    /// # Errors
    /// Refuses nonfinite angles, angles outside (0,pi), impossible/degenerate
    /// metrics and lengths outside the domain of [`Self::new`].
    pub fn from_parameters(lengths: [Length; 3], angles: [Angle; 3]) -> Result<Self> {
        let angles = angles.map(Angle::as_radians);
        if angles
            .iter()
            .any(|x| !x.is_finite() || *x <= 0. || *x >= std::f64::consts::PI)
        {
            return Err(invalid(
                "cell.angles",
                "angles must be finite and strictly between 0 and pi radians",
            ));
        }
        if (angles[0] + angles[1]) + angles[2] >= std::f64::consts::TAU
            || (0..3).any(|i| angles[i] >= angles[(i + 1) % 3] + angles[(i + 2) % 3])
        {
            return Err(invalid(
                "cell.angles",
                "cell angles must satisfy strict spherical-triangle inequalities",
            ));
        }
        let sc = angles.map(|x| {
            // Preserve exact orthogonality for an explicitly supplied right angle.
            if x.to_bits() == std::f64::consts::FRAC_PI_2.to_bits() {
                (1., 0.)
            } else {
                x.sin_cos()
            }
        });
        let [a, b, c] = lengths.map(Length::as_bohr);
        if [a, b, c]
            .iter()
            .any(|x| !x.is_finite() || !(1e-6..=1e6).contains(x))
        {
            return Err(invalid(
                "cell.lengths",
                "positive lengths must be in 1e-6..=1e6 Bohr",
            ));
        }
        let cx = sc[1].1;
        let cy = (sc[0].1 - sc[1].1 * sc[2].1) / sc[2].0;
        let cz2 = 1.0 - cx * cx - cy * cy;
        if !cz2.is_finite() || cz2 <= 0. {
            return Err(invalid(
                "cell.angles",
                "cell-angle Gram matrix must be positive definite",
            ));
        }
        Self::new(
            [
                [a, 0., 0.],
                [b * sc[2].1, b * sc[2].0, 0.],
                [c * cx, c * cy, c * cz2.sqrt()],
            ]
            .map(|v| v.map(Length::bohr)),
        )
    }

    /// Construct from typed Cartesian components, ordered `[a, b, c]`.
    ///
    /// # Errors
    /// Refuses non-finite, out-of-range, zero or nearly coplanar vectors.
    pub fn new(vectors: [[Length; 3]; 3]) -> Result<Self> {
        let vectors = vectors.map(|v| v.map(Length::as_bohr));
        let mut lengths = [0.0; 3];
        let mut unit = vectors;
        for i in 0..3 {
            finite(vectors[i], "cell.vectors_bohr")?;
            lengths[i] = vectors[i].iter().fold(0.0_f64, |n, x| n.hypot(*x));
            if !(1e-6..=1e6).contains(&lengths[i]) {
                return Err(invalid(
                    "cell.vectors_bohr",
                    "vector lengths must be in 1e-6..=1e6 Bohr",
                ));
            }
            unit[i] = vectors[i].map(|x| x / lengths[i]);
        }
        let crosses = [
            cross(unit[1], unit[2]),
            cross(unit[2], unit[0]),
            cross(unit[0], unit[1]),
        ];
        let determinant = dot(unit[0], crosses[0]);
        if determinant.abs() <= 1e-12 {
            return Err(invalid(
                "cell.vectors_bohr",
                "unit-direction determinant must exceed 1e-12 in magnitude",
            ));
        }
        let dual = std::array::from_fn(|i| crosses[i].map(|x| x / determinant / lengths[i]));
        let signed_volume = determinant * lengths[0] * lengths[1] * lengths[2];
        Ok(Self {
            vectors,
            dual,
            signed_volume,
        })
    }

    /// Ordered Cartesian basis vectors in Bohr. No reduction or axis permutation.
    #[must_use]
    pub fn vectors_bohr(&self) -> [[f64; 3]; 3] {
        self.vectors
    }

    /// Positive cell volume in Bohr³, also for left-handed input bases.
    #[must_use]
    pub fn volume_bohr3(&self) -> f64 {
        self.signed_volume.abs()
    }

    /// Whether the ordered cell basis is right-handed.
    #[must_use]
    pub fn is_right_handed(&self) -> bool {
        self.signed_volume > 0.0
    }

    /// Reciprocal basis in inverse Bohr, including `2π`: `a_i · b_j = 2π δ_ij`.
    #[must_use]
    pub fn reciprocal_vectors(&self) -> [[f64; 3]; 3] {
        self.dual.map(|v| v.map(|x| std::f64::consts::TAU * x))
    }

    /// Convert fractional coordinates, without wrapping, to Cartesian Bohr.
    ///
    /// # Errors
    /// Refuses non-finite input or an unrepresentable Cartesian result.
    pub fn cartesian(&self, fractional: [f64; 3]) -> Result<Point> {
        finite(fractional, "cell.fractional")?;
        let xyz = std::array::from_fn(|axis| dot(fractional, self.vectors.map(|v| v[axis])));
        finite(xyz, "cell.cartesian")?;
        Ok(Point::bohr(xyz[0], xyz[1], xyz[2]))
    }

    /// Convert Cartesian Bohr to fractional coordinates, without wrapping.
    ///
    /// # Errors
    /// Refuses non-finite input or an unrepresentable fractional result.
    pub fn fractional(&self, point: Point) -> Result<[f64; 3]> {
        let xyz = [point.x, point.y, point.z];
        finite(xyz, "cell.cartesian")?;
        let fractional = self.dual.map(|v| dot(v, xyz));
        finite(fractional, "cell.fractional")?;
        Ok(fractional)
    }

    /// Wrap periodic lattice coordinates into `[0, 1)`; leave other axes untouched.
    /// This selects a representative cell, **not** the shortest Cartesian image.
    ///
    /// # Errors
    /// Refuses non-finite values and periodic coordinates with magnitude at least
    /// `2^52`, where floating-point storage no longer resolves subcell fractions.
    pub fn wrap(fractional: [f64; 3], periodic: [bool; 3]) -> Result<[f64; 3]> {
        finite(fractional, "cell.fractional")?;
        let mut out = fractional;
        for axis in 0..3 {
            if periodic[axis] {
                if fractional[axis].abs() >= 4_503_599_627_370_496.0 {
                    return Err(invalid(
                        "cell.fractional",
                        "wrapping requires periodic coordinates with magnitude below 2^52",
                    ));
                }
                let wrapped = fractional[axis].rem_euclid(1.0);
                // Negative tiny inputs may round their positive remainder to 1.
                out[axis] = if wrapped >= 1.0 || wrapped == 0.0 {
                    0.0
                } else {
                    wrapped
                };
            }
        }
        Ok(out)
    }
}

pub(crate) fn invalid(field: &str, message: &str) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message: message.into(),
    }
}

fn finite(values: [f64; 3], field: &str) -> Result<()> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(invalid(
            field,
            "coordinates must be finite and representable",
        ))
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

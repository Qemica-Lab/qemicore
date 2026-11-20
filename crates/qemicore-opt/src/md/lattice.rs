//! A fixed periodic cell: wrapping and minimum images.

use qemicore_common::Result;

use super::invalid;

/// A fixed cell whose **rows** are the lattice vectors `a`, `b`, `c` in bohr,
/// the convention of [`crate::cell`].
///
/// A Cartesian position is `r = s_a a + s_b b + s_c c` for fractional `s`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lattice {
    rows: [[f64; 3]; 3],
    /// `A⁻¹`, so that `s_j = Σ_i r_i A⁻¹[i][j]`.
    inverse: [[f64; 3]; 3],
}

/// Smallest accepted cell volume, bohr³.
const MIN_VOLUME: f64 = 1e-6;

impl Lattice {
    /// Build from lattice vectors as rows, in bohr.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for non-finite vectors or a
    /// cell that is left-handed or has (near) zero volume.
    pub fn new(rows: [[f64; 3]; 3]) -> Result<Self> {
        if rows.iter().flatten().any(|c| !c.is_finite()) {
            return Err(invalid("cell", "lattice vectors must be finite"));
        }
        let [a, b, c] = rows;
        let cross = |u: [f64; 3], w: [f64; 3]| {
            [
                u[1] * w[2] - u[2] * w[1],
                u[2] * w[0] - u[0] * w[2],
                u[0] * w[1] - u[1] * w[0],
            ]
        };
        let bc = cross(b, c);
        let ca = cross(c, a);
        let ab = cross(a, b);
        let volume = a[0] * bc[0] + a[1] * bc[1] + a[2] * bc[2];
        if volume.is_nan() || volume <= MIN_VOLUME {
            return Err(invalid(
                "cell",
                format!("the cell must be right-handed with volume above {MIN_VOLUME} bohr^3"),
            ));
        }
        // The reciprocal vectors b_i = (a_j × a_k)/V are the columns of A⁻¹.
        let mut inverse = [[0.0; 3]; 3];
        for (j, column) in [bc, ca, ab].iter().enumerate() {
            for i in 0..3 {
                inverse[i][j] = column[i] / volume;
            }
        }
        Ok(Self { rows, inverse })
    }

    /// The lattice vectors as rows, bohr.
    #[must_use]
    pub fn rows(&self) -> [[f64; 3]; 3] {
        self.rows
    }

    /// Cell volume, bohr³.
    #[must_use]
    pub fn volume(&self) -> f64 {
        let [a, b, c] = self.rows;
        a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
    }

    /// Fractional coordinates of a Cartesian vector.
    #[must_use]
    pub fn fractional(&self, r: [f64; 3]) -> [f64; 3] {
        let mut s = [0.0; 3];
        for (j, value) in s.iter_mut().enumerate() {
            *value =
                r[0] * self.inverse[0][j] + r[1] * self.inverse[1][j] + r[2] * self.inverse[2][j];
        }
        s
    }

    /// Cartesian vector of fractional coordinates.
    #[must_use]
    pub fn cartesian(&self, s: [f64; 3]) -> [f64; 3] {
        let mut r = [0.0; 3];
        for (i, value) in r.iter_mut().enumerate() {
            *value = s[0] * self.rows[0][i] + s[1] * self.rows[1][i] + s[2] * self.rows[2][i];
        }
        r
    }

    /// The image of `r` with fractional coordinates in `[0, 1)`.
    #[must_use]
    pub fn wrap(&self, r: [f64; 3]) -> [f64; 3] {
        let mut s = self.fractional(r);
        let mut moved = false;
        for c in &mut s {
            let floor = c.floor();
            if floor != 0.0 {
                *c -= floor;
                moved = true;
            }
            // `-1e-17 - floor` rounds to exactly 1.0.
            if *c >= 1.0 {
                *c = 0.0;
                moved = true;
            }
        }
        // A position already inside the cell is returned bit for bit, so a
        // wrap that changes nothing perturbs nothing.
        if moved { self.cartesian(s) } else { r }
    }

    /// The shortest lattice image of a displacement `d`.
    ///
    /// Rounding the fractional components is exact for orthogonal cells and
    /// can miss the shortest image in a strongly skewed one, so the 27
    /// neighbouring images of the rounded vector are compared; ties keep the
    /// first in a fixed order.
    #[must_use]
    pub fn minimum_image(&self, d: [f64; 3]) -> [f64; 3] {
        let mut s = self.fractional(d);
        for c in &mut s {
            *c -= c.round();
        }
        let mut best = self.cartesian(s);
        let mut best_length = dot(best, best);
        for i in -1..=1 {
            for j in -1..=1 {
                for k in -1..=1 {
                    if i == 0 && j == 0 && k == 0 {
                        continue;
                    }
                    let candidate = self.cartesian([
                        s[0] + f64::from(i),
                        s[1] + f64::from(j),
                        s[2] + f64::from(k),
                    ]);
                    let length = dot(candidate, candidate);
                    if length < best_length {
                        best = candidate;
                        best_length = length;
                    }
                }
            }
        }
        best
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

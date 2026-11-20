//! Cartesian geometry, in Bohr.
//!
//! Atomic units internally, always. Angstrom exists only in
//! [`crate::io`].

use qemicore_common::units::Length;

/// A point in space, stored in Bohr.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Point {
    /// x, in Bohr.
    pub x: f64,
    /// y, in Bohr.
    pub y: f64,
    /// z, in Bohr.
    pub z: f64,
}

impl qemicore_tensor::basis::Position for Point {
    fn coordinates(&self) -> [Length; 3] {
        [self.x, self.y, self.z].map(Length::bohr)
    }
}

impl Point {
    /// From Bohr components.
    #[must_use]
    pub const fn bohr(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    /// From Angstrom components.
    #[must_use]
    pub fn angstrom(x: f64, y: f64, z: f64) -> Self {
        Self {
            x: Length::angstrom(x).as_bohr(),
            y: Length::angstrom(y).as_bohr(),
            z: Length::angstrom(z).as_bohr(),
        }
    }

    /// Squared distance to `other`, in Bohr^2.
    #[must_use]
    pub fn distance_squared(&self, other: &Self) -> f64 {
        let (dx, dy, dz) = (self.x - other.x, self.y - other.y, self.z - other.z);
        dx * dx + dy * dy + dz * dz
    }

    /// Distance to `other`, in Bohr.
    #[must_use]
    pub fn distance(&self, other: &Self) -> f64 {
        self.distance_squared(other).sqrt()
    }

    /// Weighted midpoint `(wa * self + wb * other) / (wa + wb)` — the Gaussian
    /// product centre.
    #[must_use]
    pub fn weighted_mean(&self, wa: f64, other: &Self, wb: f64) -> Self {
        let t = wa + wb;
        Self {
            x: (wa * self.x + wb * other.x) / t,
            y: (wa * self.y + wb * other.y) / t,
            z: (wa * self.z + wb * other.z) / t,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn angstrom_converts_to_bohr() {
        let p = Point::angstrom(1.0, 0.0, 0.0);
        assert!((p.x - 1.889_726_124_6).abs() < 1e-9);
    }

    #[test]
    fn distance_is_symmetric() {
        let a = Point::bohr(0.0, 0.0, 0.0);
        let b = Point::bohr(3.0, 4.0, 0.0);
        assert!((a.distance(&b) - 5.0).abs() < 1e-12);
        assert!((b.distance(&a) - 5.0).abs() < 1e-12);
    }

    #[test]
    fn weighted_mean_lands_between() {
        let a = Point::bohr(0.0, 0.0, 0.0);
        let b = Point::bohr(2.0, 0.0, 0.0);
        assert!((a.weighted_mean(1.0, &b, 1.0).x - 1.0).abs() < 1e-12);
        assert!((a.weighted_mean(3.0, &b, 1.0).x - 0.5).abs() < 1e-12);
    }
}

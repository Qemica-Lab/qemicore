//! The electric dipole moment as a cubic polynomial in the normal coordinates.
//!
//! # The expansion
//!
//! In the dimensionless normal coordinates of the rest of this family,
//!
//! ```text
//! μ(q) = μ₀ + Σ μ_i q_i + ½ Σ μ_ij q_i q_j + (1/6) Σ μ_ijk q_i q_j q_k
//! ```
//!
//! with unrestricted sums and fully symmetric coefficients, each a Cartesian
//! vector in e·bohr per unit of `q`. The first derivatives give the harmonic
//! (double-harmonic) intensities; the second and third enter the anharmonic
//! transition moments of [`super::intensity`] at first and second order.
//!
//! # Where the coefficients come from
//!
//! The finite-difference stencil of [`super::force_field`] visits displaced
//! geometries along one and two modes; [`super::displacements::assemble`]
//! differences the dipole returned at each of those points with the same
//! formulas it applies to the projected gradient, so `μ_i`, `μ_ii`, `μ_iii`,
//! `μ_ij` and `μ_iij` cost nothing beyond returning the dipole. A coefficient
//! with three distinct indices needs the three-mode corners, and is absent
//! (zero, and counted) otherwise; it enters only three-quanta `1+1+1`
//! transitions.
//!
//! The dipole must be taken about one fixed origin in the input frame at every
//! point, as [`crate::vibrations::infrared`] requires: for an ion the
//! derivatives depend on the origin otherwise.

use std::collections::BTreeMap;

use qemicore_common::Result;

use super::{MAX_MODES, invalid};

/// Dipole derivatives along dimensionless normal coordinates, e·bohr.
#[derive(Debug, Clone, PartialEq)]
pub struct DipoleSurface {
    first: Vec<[f64; 3]>,
    second: BTreeMap<[usize; 2], [f64; 3]>,
    third: BTreeMap<[usize; 3], [f64; 3]>,
    omitted_three_distinct: usize,
}

impl DipoleSurface {
    /// A surface from typed coefficients, each listed once with its indices
    /// in any order.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for no modes or more than
    /// [`MAX_MODES`], an index out of range, a non-finite value, or a
    /// coefficient listed twice.
    pub fn new(
        first: &[[f64; 3]],
        second: &[([usize; 2], [f64; 3])],
        third: &[([usize; 3], [f64; 3])],
    ) -> Result<Self> {
        let modes = first.len();
        if modes == 0 || modes > MAX_MODES {
            return Err(invalid(
                "dipole.first",
                format!("expected 1..={MAX_MODES} modes, got {modes}"),
            ));
        }
        if first.iter().flatten().any(|v| !v.is_finite()) {
            return Err(invalid("dipole.first", "every derivative must be finite"));
        }
        let mut surface = Self {
            first: first.to_vec(),
            second: BTreeMap::new(),
            third: BTreeMap::new(),
            omitted_three_distinct: 0,
        };
        for (indices, value) in second {
            let mut key = *indices;
            key.sort_unstable();
            surface.check(&key, value)?;
            if surface.second.insert(key, *value).is_some() {
                return Err(invalid(
                    "dipole.second",
                    format!("coefficient {key:?} is listed more than once"),
                ));
            }
        }
        for (indices, value) in third {
            let mut key = *indices;
            key.sort_unstable();
            surface.check(&key, value)?;
            if surface.third.insert(key, *value).is_some() {
                return Err(invalid(
                    "dipole.third",
                    format!("coefficient {key:?} is listed more than once"),
                ));
            }
        }
        Ok(surface)
    }

    pub(crate) fn from_parts(
        first: Vec<[f64; 3]>,
        second: BTreeMap<[usize; 2], [f64; 3]>,
        third: BTreeMap<[usize; 3], [f64; 3]>,
        omitted_three_distinct: usize,
    ) -> Self {
        Self {
            first,
            second,
            third,
            omitted_three_distinct,
        }
    }

    fn check(&self, key: &[usize], value: &[f64; 3]) -> Result<()> {
        if key.iter().any(|i| *i >= self.first.len()) {
            return Err(invalid(
                "dipole",
                format!(
                    "coefficient {key:?} names a mode outside 0..{}",
                    self.first.len()
                ),
            ));
        }
        if value.iter().any(|v| !v.is_finite()) {
            return Err(invalid(
                "dipole",
                format!("coefficient {key:?} is not finite"),
            ));
        }
        Ok(())
    }

    /// Number of modes.
    #[must_use]
    pub fn modes(&self) -> usize {
        self.first.len()
    }

    /// `μ_i`, e·bohr per unit of `q_i`.
    #[must_use]
    pub fn first(&self) -> &[[f64; 3]] {
        &self.first
    }

    /// `μ_ij`, indices in any order; zero when not determined.
    #[must_use]
    pub fn second(&self, i: usize, j: usize) -> [f64; 3] {
        let key = [i.min(j), i.max(j)];
        self.second.get(&key).copied().unwrap_or([0.0; 3])
    }

    /// `μ_ijk`, indices in any order; zero when not determined.
    #[must_use]
    pub fn third(&self, i: usize, j: usize, k: usize) -> [f64; 3] {
        let mut key = [i, j, k];
        key.sort_unstable();
        self.third.get(&key).copied().unwrap_or([0.0; 3])
    }

    /// The unique second derivatives, indices ascending.
    pub fn second_terms(&self) -> impl Iterator<Item = ([usize; 2], [f64; 3])> + '_ {
        self.second.iter().map(|(k, v)| (*k, *v))
    }

    /// The unique third derivatives, indices ascending.
    pub fn third_terms(&self) -> impl Iterator<Item = ([usize; 3], [f64; 3])> + '_ {
        self.third.iter().map(|(k, v)| (*k, *v))
    }

    /// Third derivatives with three distinct indices that the stencil did not
    /// determine: `C(M, 3)` without the three-mode corners, zero for a typed
    /// surface.
    #[must_use]
    pub fn omitted_three_distinct(&self) -> usize {
        self.omitted_three_distinct
    }

    /// The surface restricted to `modes` (old indices, in the new order).
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for an index out of range or
    /// repeated.
    pub fn restricted(&self, modes: &[usize]) -> Result<Self> {
        let mut position = vec![usize::MAX; self.first.len()];
        for (new, old) in modes.iter().enumerate() {
            if *old >= self.first.len() || position[*old] != usize::MAX {
                return Err(invalid(
                    "dipole.restricted",
                    "modes must be distinct and in range",
                ));
            }
            position[*old] = new;
        }
        let map = |key: &[usize]| -> Option<Vec<usize>> {
            let mut out: Vec<usize> = key
                .iter()
                .map(|i| (position[*i] != usize::MAX).then_some(position[*i]))
                .collect::<Option<_>>()?;
            out.sort_unstable();
            Some(out)
        };
        let first = modes.iter().map(|old| self.first[*old]).collect();
        let second = self
            .second
            .iter()
            .filter_map(|(k, v)| map(k).map(|m| ([m[0], m[1]], *v)))
            .collect();
        let third = self
            .third
            .iter()
            .filter_map(|(k, v)| map(k).map(|m| ([m[0], m[1], m[2]], *v)))
            .collect();
        Ok(Self::from_parts(
            first,
            second,
            third,
            if self.omitted_three_distinct > 0 {
                choose3(modes.len())
            } else {
                0
            },
        ))
    }
}

/// `C(M, 3)`.
pub(crate) fn choose3(modes: usize) -> usize {
    if modes < 3 {
        0
    } else {
        modes * (modes - 1) / 2 * (modes - 2) / 3
    }
}

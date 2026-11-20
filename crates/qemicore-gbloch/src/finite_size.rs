//! Two-mesh extrapolation of an energy per cell to the infinite mesh.
//!
//! With exact exchange or a second-order energy, the error of a uniform
//! k-mesh of `N_k` points falls as the inverse volume of the supercell the
//! mesh folds to, `1/N_k`: the interaction of what is left of the exchange
//! hole after the Madelung term, and of transition dipoles, with their
//! periodic images. On that law two meshes of the same shape give
//!
//! ```text
//! E(N) = E_∞ + A/N
//! E_∞  = E_fine + (E_fine − E_coarse) · N_coarse / (N_fine − N_coarse)
//! ```
//!
//! The second term is the step taken beyond the finer mesh. Its size is the
//! uncertainty reported: a heuristic. Two points determine the two unknowns
//! of the law and leave nothing to test it with, so the step measures how
//! far the answer moved and not how wrong it still is. The law is the
//! leading term only; it is the same term on both meshes only when they
//! fold to supercells of one shape, which is why meshes that are not
//! multiples of one another along every axis are refused; and it does not
//! describe a quantity that converges faster than any power of `1/N_k`, as
//! the energy of an insulator with a semilocal functional does. The caller
//! decides what it is applied to.
//!
//! The function is arithmetic on two numbers the caller computed. It runs
//! nothing.

use qemicore_common::{QError, Result};

/// The energy per cell found on one mesh.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshEnergy {
    /// Divisions of the uniform mesh along the three reciprocal vectors.
    pub divisions: [u32; 3],
    /// Energy per cell on it, in Hartree.
    pub energy: f64,
}

impl MeshEnergy {
    /// Number of k-points, as a float; exact far beyond any mesh the engine
    /// admits.
    fn points(self) -> f64 {
        self.divisions.iter().map(|&n| f64::from(n)).product()
    }
}

/// An energy extrapolated in `1/N_k` through two meshes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Extrapolation {
    /// The coarser mesh and its energy.
    pub coarse: MeshEnergy,
    /// The finer mesh and its energy.
    pub fine: MeshEnergy,
    /// `E_∞`, in Hartree per cell.
    pub limit: f64,
    /// `A` of `E(N) = E_∞ + A/N`, in Hartree per cell.
    pub slope: f64,
    /// `E_∞ − E_fine`: the step beyond the finer mesh.
    pub step: f64,
    /// `|step|`: a heuristic statement of the extrapolation's uncertainty.
    pub uncertainty: f64,
}

/// Whether two meshes fold to supercells of one shape, the second strictly
/// larger: `fine = s · coarse` along every axis with one `s > 1`.
///
/// # Errors
/// Returns [`QError::InvalidInput`] naming both meshes.
pub fn admit(coarse: [u32; 3], fine: [u32; 3]) -> Result<()> {
    let invalid = |message: String| QError::InvalidInput {
        field: "gbloch.finite_size.meshes".into(),
        message,
    };
    if coarse.contains(&0) || fine.contains(&0) {
        return Err(invalid(format!(
            "every division is at least 1; got {coarse:?} and {fine:?}"
        )));
    }
    let wide = |n: u32| u64::from(n);
    let same_shape = (0..3).all(|i| {
        let j = (i + 1) % 3;
        wide(fine[i]) * wide(coarse[j]) == wide(fine[j]) * wide(coarse[i])
    });
    if !same_shape {
        return Err(invalid(format!(
            "the meshes {coarse:?} and {fine:?} fold to supercells of different shapes: the \
             1/N_k law has one coefficient only for meshes that are the same multiple of one \
             another along every axis (2x2x2 and 4x4x4, 2x2x1 and 4x4x2)"
        )));
    }
    if fine[0] <= coarse[0] {
        return Err(invalid(format!(
            "the second mesh {fine:?} is not finer than the first {coarse:?}"
        )));
    }
    Ok(())
}

/// Extrapolate two energies per cell linearly in `1/N_k`.
///
/// # Errors
/// As [`admit`], plus [`QError::InvalidInput`] for an energy that is not
/// finite.
pub fn run(coarse: MeshEnergy, fine: MeshEnergy) -> Result<Extrapolation> {
    admit(coarse.divisions, fine.divisions)?;
    if !(coarse.energy.is_finite() && fine.energy.is_finite()) {
        return Err(QError::InvalidInput {
            field: "gbloch.finite_size.energy".into(),
            message: "an energy to extrapolate is not finite".into(),
        });
    }
    let (n1, n2) = (coarse.points(), fine.points());
    let difference = fine.energy - coarse.energy;
    let step = difference * n1 / (n2 - n1);
    Ok(Extrapolation {
        coarse,
        fine,
        limit: fine.energy + step,
        slope: -difference * n1 * n2 / (n2 - n1),
        step,
        uncertainty: step.abs(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(divisions: [u32; 3], energy: f64) -> MeshEnergy {
        MeshEnergy { divisions, energy }
    }

    #[test]
    fn the_law_is_recovered_exactly() {
        // E(N) = −1 + 0.5/N on 1 and 8 points, both exact in binary.
        let found = run(at([1, 1, 1], -0.5), at([2, 2, 2], -0.9375)).expect("law");
        assert!((found.limit + 1.0).abs() < 1e-15, "{found:?}");
        assert!((found.slope - 0.5).abs() < 1e-15, "{found:?}");
        assert!((found.step + 0.0625).abs() < 1e-15, "{found:?}");
        assert_eq!(found.uncertainty.to_bits(), found.step.abs().to_bits());
        // The same law through 2x2x1 and 4x4x2: 4 and 32 points.
        let slab = run(at([2, 2, 1], -0.875), at([4, 4, 2], -0.984_375)).expect("law");
        assert!((slab.limit + 1.0).abs() < 1e-15, "{slab:?}");
    }

    #[test]
    fn equal_energies_take_no_step() {
        let found = run(at([1, 1, 1], -2.0), at([3, 3, 3], -2.0)).expect("flat");
        assert_eq!(found.step.to_bits(), 0.0_f64.to_bits());
        assert_eq!(found.uncertainty.to_bits(), 0.0_f64.to_bits());
        assert_eq!(found.limit.to_bits(), (-2.0_f64).to_bits());
    }

    #[test]
    fn meshes_of_another_shape_or_order_are_refused() {
        for (coarse, fine, word) in [
            ([1, 1, 1], [2, 1, 1], "different shapes"),
            ([2, 2, 1], [4, 4, 4], "different shapes"),
            ([2, 2, 2], [2, 2, 2], "not finer"),
            ([4, 4, 4], [2, 2, 2], "not finer"),
            ([0, 1, 1], [2, 2, 2], "at least 1"),
        ] {
            let error = run(at(coarse, -1.0), at(fine, -1.1)).expect_err("refused");
            assert_eq!(error.code(), "INVALID_INPUT");
            assert!(error.to_string().contains(word), "{error}");
        }
        let error = run(at([1, 1, 1], f64::NAN), at([2, 2, 2], -1.0)).expect_err("NaN");
        assert!(error.to_string().contains("not finite"), "{error}");
    }
}

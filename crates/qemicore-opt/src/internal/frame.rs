use super::{
    Coordinates, LINEARIZATION_BYTES, OUTPUT_BYTES, PHYSICAL_COVERAGE_CUTOFF, RANK_CUTOFF, invalid,
    numeric,
};
use crate::project::RigidModes;
use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;
use qemicore_tensor::workspace::Reservation;

/// Wilson matrix and its Moore–Penrose pseudoinverse at one fixed geometry.
/// The output reservation lives as long as these dense matrices do.
#[derive(Debug)]
pub struct Linearization<'a> {
    values: Vec<f64>,
    wilson: Matrix<f64>,
    inverse: Matrix<f64>,
    rank: usize,
    missing: usize,
    non_rigid: usize,
    _storage: Reservation<'a>,
}

impl Coordinates {
    /// Evaluate analytic Wilson rows and their rank-aware pseudoinverse.
    ///
    /// At most 32 atoms and 512 rows: returned matrices fit in 1 MiB, while
    /// 2 MiB covers the normalized Gram matrix, eigensolver and construction
    /// scratch. This deliberately conservative reservation is independent of
    /// rank, thread count and geometry. It does not select a different solver
    /// to accommodate a smaller memory ceiling.
    ///
    /// # Errors
    /// Refuses singular primitives, invalid geometry, cancellation, insufficient
    /// memory, eigensolver failure or inconsistent physical coverage. Ordinary
    /// scalar-coordinate ranks cannot exceed the non-rigid dimension; framed
    /// coordinates may also represent explicit rotational-gauge directions.
    pub fn linearize<'a>(&self, ctx: &'a Ctx, molecule: &Molecule) -> Result<Linearization<'a>> {
        ctx.check_cancelled()?;
        self.validate_molecule(molecule)?;
        let storage = Reservation::new(ctx, OUTPUT_BYTES)?;
        let _scratch = Reservation::new(ctx, LINEARIZATION_BYTES - OUTPUT_BYTES)?;
        let values = self.values(ctx, molecule)?;
        let n = 3 * molecule.atoms.len();
        let m = self.primitives.len();
        let mut wilson = Matrix::zeros(m, n);
        for (i, primitive) in self.primitives.iter().enumerate() {
            ctx.check_cancelled()?;
            for &atom in primitive.atoms() {
                for k in 0..3 {
                    let column = 3 * atom + k;
                    wilson.set(
                        i,
                        column,
                        primitive.evaluate(molecule, Some(column))?.derivative,
                    );
                }
            }
        }
        let (inverse, rank) = pseudoinverse(ctx, &wilson)?;
        let degrees = n - RigidModes::of(molecule).count();
        if !self.is_frame_aware() && rank > degrees {
            return Err(numeric(
                "Wilson rank exceeds the non-rigid Cartesian dimension",
            ));
        }
        let missing = if self.is_frame_aware() {
            missing_physical(ctx, &wilson, &inverse, molecule)?
        } else {
            degrees - rank
        };
        Ok(Linearization {
            values,
            wilson,
            inverse,
            rank,
            missing,
            non_rigid: degrees,
            _storage: storage,
        })
    }
}

/// With framed coordinates, raw rank is not a physical dimension count. Check
/// containment of the ENTIRE non-rigid space in the represented row space:
/// R = (I - B⁺B) P, where P removes rigid Cartesian motion. A tilted row with
/// both physical and rotational content must not pass merely by adding rank.
/// Eigenvalues of RᵀR above 1e-14 identify unresolved physical directions.
fn missing_physical(
    ctx: &Ctx,
    b: &Matrix<f64>,
    inverse: &Matrix<f64>,
    mol: &Molecule,
) -> Result<usize> {
    let represented = inverse.matmul(b)?;
    let physical = RigidModes::of(mol).projector();
    let mut residual = represented.matmul(&physical)?;
    for i in 0..b.cols() {
        ctx.check_cancelled()?;
        for j in 0..b.cols() {
            residual.set(i, j, physical.get(i, j) - residual.get(i, j));
        }
    }
    let gram = residual.transpose().matmul(&residual)?;
    let (values, _) = eigh(ctx, &gram)?;
    let missing = values
        .iter()
        .filter(|&&v| v > PHYSICAL_COVERAGE_CUTOFF)
        .count();
    if missing > b.cols() - RigidModes::of(mol).count() {
        return Err(numeric("inconsistent physical coverage spectrum"));
    }
    Ok(missing)
}

// Shared by primitive and delocalized Wilson matrices. The caller reserves
// dense scratch before entering these helpers.
pub(super) fn spectrum(ctx: &Ctx, wilson: &Matrix<f64>) -> Result<(f64, Vec<f64>, Matrix<f64>)> {
    let (m, n) = (wilson.rows(), wilson.cols());
    let mut gram = Matrix::zeros(n, n);
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..=i {
            let v: f64 = (0..m).map(|k| wilson.get(k, i) * wilson.get(k, j)).sum();
            gram.set(i, j, v);
            gram.set(j, i, v);
        }
    }
    // eigh uses an absolute stopping criterion. Normalize the Gram matrix
    // before applying a relative spectral cutoff, including for very long
    // bond/angle geometries whose unscaled angular rows can be tiny.
    let scale = (0..n).map(|i| gram.get(i, i)).fold(0., f64::max);
    if !scale.is_finite() || scale <= 0. {
        return Err(numeric("Wilson metric has no finite positive scale"));
    }
    for i in 0..n {
        for j in 0..n {
            gram.set(i, j, gram.get(i, j) / scale);
        }
    }
    let (eigenvalues, vectors) = eigh(ctx, &gram)?;
    let largest = eigenvalues.iter().copied().fold(0., f64::max);
    let threshold = RANK_CUTOFF * largest;
    if eigenvalues.iter().any(|&v| v < -threshold) {
        return Err(numeric("Wilson metric has significant negative curvature"));
    }
    Ok((scale, eigenvalues, vectors))
}

pub(super) fn pseudoinverse(ctx: &Ctx, wilson: &Matrix<f64>) -> Result<(Matrix<f64>, usize)> {
    let (scale, eigenvalues, vectors) = spectrum(ctx, wilson)?;
    let (m, n) = (wilson.rows(), wilson.cols());
    let threshold = RANK_CUTOFF * eigenvalues.iter().copied().fold(0., f64::max);
    let rank = eigenvalues.iter().filter(|&&v| v > threshold).count();
    let mut inverse = Matrix::zeros(n, m);
    for (k, &eigenvalue) in eigenvalues.iter().enumerate() {
        ctx.check_cancelled()?;
        if eigenvalue <= threshold {
            continue;
        }
        for row in 0..m {
            let coefficient: f64 = (0..n).map(|j| wilson.get(row, j) * vectors.get(j, k)).sum();
            let coefficient = coefficient / eigenvalue / scale;
            for i in 0..n {
                inverse.set(
                    i,
                    row,
                    inverse.get(i, row) + vectors.get(i, k) * coefficient,
                );
            }
        }
    }
    if !inverse.all_finite() {
        return Err(numeric("nonfinite Wilson pseudoinverse"));
    }
    Ok((inverse, rank))
}

impl Linearization<'_> {
    /// Coordinate values in primitive order: Bohr, radians, or dimensionless
    /// transverse bends/orientation components as identified by the primitive.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }
    /// `B = ∂q/∂x`, primitive rows and atom-major Cartesian columns.
    #[must_use]
    pub fn wilson(&self) -> &Matrix<f64> {
        &self.wilson
    }
    /// `B⁺`, Cartesian rows and primitive columns.
    #[must_use]
    pub fn pseudoinverse(&self) -> &Matrix<f64> {
        &self.inverse
    }
    /// Retained raw rank under [`RANK_CUTOFF`], including any rotational gauge.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.rank
    }
    /// Physical Cartesian dimension after removing the current rigid modes.
    /// May change at a linear/nonlinear geometry transition even at fixed rank.
    #[must_use]
    pub fn non_rigid_degrees(&self) -> usize {
        self.non_rigid
    }

    /// Additional represented orientation directions. Meaningful as a complete
    /// gauge count only when [`Self::missing_degrees`] is zero.
    #[must_use]
    pub fn rotational_gauge(&self) -> usize {
        self.rank.saturating_sub(self.non_rigid)
    }
    /// Non-rigid Cartesian directions not fully represented by this set. Framed
    /// coordinates test containment of the physical subspace, not just raw rank.
    /// Zero means complete only at this geometry and these numerical cutoffs.
    #[must_use]
    pub fn missing_degrees(&self) -> usize {
        self.missing
    }

    /// Minimum-norm Cartesian displacement `B⁺ Δq`. Incompatible redundant
    /// components are projected out here; only back-transformation tests a
    /// requested target for actual nonlinear attainability.
    ///
    /// # Errors
    /// Refuses a wrong-sized/nonfinite vector or nonfinite arithmetic.
    pub fn cartesian_step(&self, internal: &[f64]) -> Result<Vec<f64>> {
        multiply(&self.inverse, internal, false)
    }

    /// Linearized internal displacement `B Δx`.
    ///
    /// # Errors
    /// Refuses a wrong-sized/nonfinite vector or nonfinite arithmetic.
    pub fn internal_step(&self, cartesian: &[f64]) -> Result<Vec<f64>> {
        multiply(&self.wilson, cartesian, false)
    }

    /// Minimum-norm internal gradient `(B⁺)ᵀ g_x`. The reverse mapping recovers
    /// the projection onto the represented Cartesian subspace, not a missing
    /// coordinate. Framed coordinates can also carry rotational-gauge forces;
    /// the optimizer still requires a rigid-body-invariant energy surface.
    ///
    /// # Errors
    /// Refuses a wrong-sized/nonfinite vector or nonfinite arithmetic.
    pub fn internal_gradient(&self, cartesian: &[f64]) -> Result<Vec<f64>> {
        multiply(&self.inverse, cartesian, true)
    }

    /// Cartesian gradient `Bᵀ g_q`.
    ///
    /// # Errors
    /// Refuses a wrong-sized/nonfinite vector or nonfinite arithmetic.
    pub fn cartesian_gradient(&self, internal: &[f64]) -> Result<Vec<f64>> {
        multiply(&self.wilson, internal, true)
    }
}

pub(super) fn multiply(matrix: &Matrix<f64>, vector: &[f64], transpose: bool) -> Result<Vec<f64>> {
    let (rows, cols) = if transpose {
        (matrix.cols(), matrix.rows())
    } else {
        (matrix.rows(), matrix.cols())
    };
    if vector.len() != cols || !vector.iter().all(|v| v.is_finite()) {
        return Err(invalid(
            "transformation vector has the wrong length or a nonfinite entry",
        ));
    }
    let out: Vec<f64> = (0..rows)
        .map(|i| {
            vector
                .iter()
                .enumerate()
                .map(|(j, &v)| {
                    v * if transpose {
                        matrix.get(j, i)
                    } else {
                        matrix.get(i, j)
                    }
                })
                .sum()
        })
        .collect();
    if out.iter().all(|v| v.is_finite()) {
        Ok(out)
    } else {
        Err(numeric("nonfinite transformed vector"))
    }
}

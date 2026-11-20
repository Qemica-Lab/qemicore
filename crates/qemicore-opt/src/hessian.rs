//! The Hessian, by finite differences of the gradient.
//!
//! # Why this exists, and what it fixes
//!
//! A converged geometry optimization reports a structure where the gradient is
//! small. That is true of a minimum, a transition state, and a higher-order
//! saddle alike, and nothing about the optimization can tell them apart: the
//! energy is stationary, the forces are small, the report looks ordinary. The
//! curvature is the only thing that distinguishes them, and the BFGS estimate
//! the optimizer carries is not it — that matrix is an accumulation of secant
//! conditions from whatever path this particular run happened to take, floored
//! in the soft directions on purpose, and reading frequencies out of it would
//! report vibrations that are an artefact of the update history.
//!
//! So the Hessian is computed, not inherited. [`crate::rfo`] deliberately does
//! not hand its own matrix over.
//!
//! # Differences of the gradient, not of the energy
//!
//! `∂²E/∂x_i∂x_j` could come from second differences of the energy, needing
//! `O(N²)` evaluations. Differencing the *gradient* needs `6N` — one central
//! difference per Cartesian coordinate, each returning a whole row at once.
//! When the gradient underneath is analytic that is `6N` SCF runs; when it is
//! itself a finite difference the cost compounds to `6N(6N+1)` and this becomes
//! the most expensive thing the engine does. The prop that asks for it says so.
//!
//! # Two free correctness measures
//!
//! Both fall out of the construction and neither needs a reference value:
//!
//! - **Asymmetry.** `∂²E/∂x∂y` is computed twice — once in the row from
//!   displacing `x`, once in the row from displacing `y` — by paths that share
//!   no arithmetic. Mixed partials commute, so `|H_ij − H_ji|` is a direct
//!   measure of the finite difference's own noise on this system. It is
//!   reported rather than asserted, for the same reason the gradient reports
//!   its translational residue.
//! - **Translational invariance.** Displacing every nucleus together changes no
//!   gradient, so each row of `3×3` blocks sums to zero. This catches a whole
//!   class of indexing error that asymmetry does not.
//!
//! The matrix is symmetrized before it is returned, because a vibrational
//! analysis needs a symmetric matrix and an asymmetric one produces complex
//! eigenvalues rather than an error. Symmetrizing *after* measuring is what
//! keeps the measurement honest.
//!
//! Modified 2026-09-28: validate the complete stencil, finite callback/arithmetic
//! values and late cancellation; clarify that diagnostics are not error bounds.
//!
//! Modified 2026-11-09: opt-in submodules that change no number [`build`]
//! returns — [`diagnostics`] (element and column asymmetry, the raw matrix),
//! [`carried_symmetry`] (reference operations carried, never re-detected),
//! [`richardson`] (extrapolation of the soft-mode columns only),
//! [`davidson`] (lowest modes from Hessian-vector products) and
//! [`o1numhess`] (a seminumerical Hessian from O(1) gradients).

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;

#[cfg(test)]
mod guards;

pub mod carried_symmetry;
pub mod davidson;
pub mod diagnostics;
pub mod o1numhess;
pub(crate) mod probe;
pub mod richardson;

/// Default displacement, in Bohr.
///
/// Larger than the gradient's own `qemicore_scf::grad::numerical::DEFAULT_STEP`
/// would be, and deliberately. A central difference balances an `O(h²)`
/// truncation against a round-off term that goes as `σ/h`, where `σ` is the
/// noise on the quantity being differenced. For an energy that noise is far
/// below the SCF threshold; for a *gradient* it is the gradient's own accuracy,
/// which is `~1e-9` analytic and `~1e-7` when the gradient is itself a finite
/// difference. The larger `σ` pushes the optimum step up.
///
/// Measured on water/STO-3G — the table is in the module tests — the Hessian is
/// stable to better than `1e-5` Hartree/Bohr² across `1e-3` to `1e-2`, and the
/// asymmetry diagnostic rises sharply below that range as round-off takes over.
pub const DEFAULT_STEP: f64 = 5e-3;

/// A computed Hessian and the two measures of how well it was computed.
#[derive(Debug, Clone)]
pub struct Hessian {
    /// `3N × 3N`, symmetrized, in Hartree per Bohr².
    pub matrix: Matrix<f64>,
    /// Displacement used, in Bohr.
    pub step: f64,
    /// Largest `|H_ij − H_ji|` **before** symmetrization.
    ///
    /// Mixed partials commute, so a difference between the two routes to
    /// `∂²E/∂x∂y` is error. It is **both** kinds at once: round-off from the
    /// noise on the gradient, and the `O(h²)` truncation of the central
    /// difference, which does not cancel between the two routes on an
    /// anharmonic surface. An earlier version of this comment claimed it
    /// measured noise alone; the module's own test on a quartic surface
    /// disproved that, showing `7×10⁻⁷` of pure truncation with an exact
    /// gradient.
    ///
    /// This diagnoses disagreement, not a bound on the total error: symmetric
    /// truncation or callback bias can leave it zero. A value comparable with
    /// the smallest force constants warns that low-frequency modes may not be
    /// resolved, whichever of the two is responsible.
    ///
    /// The truncation half is easy to underestimate, because "harmonic" is a
    /// statement about an internal coordinate. A bond stretch `½k(r − r₀)²` is
    /// a curved function of `x, y, z` — the gradient carries a `1/r` — so it
    /// has fourth Cartesian derivatives and a non-vanishing asymmetry even with
    /// an exact gradient and no quartic term anywhere. A form quadratic in
    /// Cartesian coordinates supplies a sharp roundoff-only fixture. Conversely,
    /// the quartic counterexample in the guard tests has symmetric truncation
    /// with both diagnostics zero despite a nonzero Hessian error.
    pub asymmetry: f64,
    /// Largest `|Σ_b H[a][b]|` over rows.
    ///
    /// Zero for an exact Hessian by translational invariance. Reported for the
    /// same reason the gradient reports its net: it costs nothing, needs no
    /// reference, and catches errors asymmetry cannot.
    pub translational_residual: f64,
}

/// Compute the Hessian at this geometry.
///
/// Named `build` rather than `run` deliberately. `run` is this workspace's
/// convention for a *method* — something a user selects, that a paper would be
/// cited for, and that ships a method card. A finite-difference
/// Hessian is not one: nobody asks for it, they ask for frequencies, and this
/// is how those are computed. `qemicore_corr::ao2mo` sits in the same relation
/// to MP2 — a substantial numerical routine with its own tests and no card,
/// because the method is the thing above it.
///
/// The closure is the same one [`crate::rfo::run`] takes and carries the same
/// contract: it must rebuild everything that depends on the geometry.
///
/// # Errors
/// Propagates the closure's failures, plus [`qemicore_common::QError::InvalidInput`]
/// for an invalid or unrepresentable stencil or a gradient of the wrong length,
/// [`qemicore_common::QError::Numeric`] for nonfinite values/arithmetic, and
/// [`qemicore_common::QError::Cancelled`] including after the last callback.
pub fn build<F>(ctx: &Ctx, mol: &Molecule, step: f64, energy_gradient: F) -> Result<Hessian>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    ctx.check_cancelled()?;
    validate_stencil(mol, step)?;
    let atoms = mol.atoms.len();
    let stage = ctx.stage("hessian");
    let ctx = &*stage;

    let raw = differenced(ctx, mol, step, &energy_gradient)?;

    ctx.check_cancelled()?;
    let hessian = finish(&raw, atoms, step)?;
    ctx.check_cancelled()?;
    Ok(hessian)
}

/// The unsymmetrized central-difference matrix: row `k` is the derivative of
/// the flattened gradient with respect to Cartesian coordinate `k`.
///
/// Shared by [`build`] and the opt-in diagnosed builder so both produce the
/// same numbers bit for bit; the diagnosed one only keeps what `build` throws
/// away.
fn differenced<F>(ctx: &Ctx, mol: &Molecule, step: f64, energy_gradient: &F) -> Result<Matrix<f64>>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    let n = 3 * mol.atoms.len();
    let mut raw = Matrix::zeros(n, n);
    for coordinate in 0..n {
        ctx.check_cancelled()?;
        let forward = gradient_at(ctx, mol, coordinate, step, energy_gradient)?;
        let backward = gradient_at(ctx, mol, coordinate, -step, energy_gradient)?;
        for (row, (plus, minus)) in forward.iter().zip(&backward).enumerate() {
            raw.set(coordinate, row, finite((plus - minus) / (2.0 * step))?);
        }
        ctx.progress(
            Some(u64::try_from(coordinate + 1).unwrap_or(u64::MAX)),
            None,
            Some((coordinate + 1) as f64 / n as f64),
        );
    }
    Ok(raw)
}

fn finish(raw: &Matrix<f64>, atoms: usize, step: f64) -> Result<Hessian> {
    let n = 3 * atoms;
    // Measured before symmetrizing, which is the whole point of measuring it.
    let mut asymmetry = 0.0_f64;
    for i in 0..n {
        for j in (i + 1)..n {
            asymmetry = asymmetry.max(finite(raw.get(i, j) - raw.get(j, i))?.abs());
        }
    }

    let mut matrix = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            matrix.set(i, j, finite(0.5 * (raw.get(i, j) + raw.get(j, i)))?);
        }
    }

    // Rows of the *symmetrized* matrix, since that is what callers receive.
    let mut translational_residual = 0.0_f64;
    for i in 0..n {
        for axis in 0..3 {
            let sum: f64 = (0..atoms).map(|b| matrix.get(i, 3 * b + axis)).sum();
            translational_residual = translational_residual.max(finite(sum)?.abs());
        }
    }

    Ok(Hessian {
        matrix,
        step,
        asymmetry,
        translational_residual,
    })
}

/// Validate all exact outer displacements before evaluating any callback.
///
/// This checks representability, not truncation accuracy or branch continuity.
///
/// # Errors
/// Refuses invalid molecules, overflowing matrix dimensions, nonpositive or
/// nonfinite steps (including the doubled step), and unchanged/nonfinite
/// displaced Cartesian coordinates.
pub fn validate_stencil(mol: &Molecule, step: f64) -> Result<()> {
    let invalid = |message: &str| qemicore_common::QError::InvalidInput {
        field: "hessian.step".into(),
        message: message.into(),
    };
    mol.validate()?;
    if !step.is_finite() || step <= 0.0 || !(2.0 * step).is_finite() {
        return Err(invalid(
            "expected a positive finite step with a finite doubled step",
        ));
    }
    let dimension = mol.len().checked_mul(3);
    if dimension
        .and_then(|n| n.checked_mul(n))
        .and_then(|n| n.checked_mul(size_of::<f64>()))
        .is_none_or(|n| isize::try_from(n).is_err())
    {
        return Err(invalid("Hessian matrix size exceeds the address space"));
    }
    for atom in &mol.atoms {
        for value in [atom.position.x, atom.position.y, atom.position.z] {
            for delta in [step, -step] {
                let moved = value + delta;
                if !value.is_finite() || !moved.is_finite() || moved.to_bits() == value.to_bits() {
                    return Err(invalid(
                        "each displacement must change a coordinate to a finite value",
                    ));
                }
            }
        }
    }
    Ok(())
}

fn finite(value: f64) -> Result<f64> {
    if !value.is_finite() {
        return Err(qemicore_common::QError::Numeric {
            operation: "numerical nuclear Hessian".into(),
            message: "nonfinite callback value or Hessian arithmetic".into(),
        });
    }
    Ok(value)
}

/// The flattened gradient with one Cartesian coordinate displaced.
fn gradient_at<F>(
    ctx: &Ctx,
    mol: &Molecule,
    coordinate: usize,
    delta: f64,
    energy_gradient: &F,
) -> Result<Vec<f64>>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    let (atom, axis) = (coordinate / 3, coordinate % 3);
    let mut atoms = Vec::with_capacity(mol.atoms.len());
    for (index, source) in mol.atoms.iter().enumerate() {
        let mut position = [source.position.x, source.position.y, source.position.z];
        if index == atom {
            position[axis] += delta;
        }
        atoms.push(Atom {
            z: source.z,
            position: Point::bohr(position[0], position[1], position[2]),
        });
    }
    let displaced = Molecule::new(atoms, mol.charge, mol.multiplicity)?;
    let (energy, gradient) = energy_gradient(ctx, &displaced)?;
    ctx.check_cancelled()?;
    finite(energy)?;
    if gradient.len() != mol.atoms.len() {
        return Err(qemicore_common::QError::InvalidInput {
            field: "gradient".into(),
            message: format!(
                "the energy-and-gradient closure returned {} triples for {} atoms",
                gradient.len(),
                mol.atoms.len()
            ),
        });
    }
    gradient.iter().flatten().copied().map(finite).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A quartic surface in one bond length, whose second derivative is known
    /// in closed form.
    ///
    /// Quartic rather than quadratic on purpose: a harmonic surface has a
    /// constant Hessian, so a central difference reproduces it *exactly* at any
    /// step and the test would say nothing about the differencing. An anharmonic
    /// surface has a truncation error to measure.
    struct Quartic {
        k: f64,
        anharmonicity: f64,
        natural: f64,
    }

    impl Quartic {
        fn evaluate(&self, mol: &Molecule) -> (f64, Vec<[f64; 3]>) {
            let a = mol.atoms[0].position;
            let b = mol.atoms[1].position;
            let d = [b.x - a.x, b.y - a.y, b.z - a.z];
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let x = r - self.natural;
            let energy = 0.5 * self.k * x * x + self.anharmonicity * x * x * x * x;
            let slope = (self.k * x + 4.0 * self.anharmonicity * x * x * x) / r;
            let mut gradient = vec![[0.0; 3]; 2];
            for (axis, component) in d.iter().enumerate() {
                gradient[1][axis] = slope * component;
                gradient[0][axis] = -slope * component;
            }
            (energy, gradient)
        }

        /// `d²E/dx²` along the bond at separation `r`, in closed form.
        fn curvature(&self, r: f64) -> f64 {
            let x = r - self.natural;
            self.k + 12.0 * self.anharmonicity * x * x
        }
    }

    fn diatomic(separation: f64) -> Molecule {
        Molecule::new(
            vec![
                Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H"),
                Atom::new("H", Point::bohr(0.0, 0.0, separation)).expect("H"),
            ],
            0,
            1,
        )
        .expect("diatomic")
    }

    /// The computed curvature along the bond matches the closed form.
    #[test]
    fn a_known_curvature_is_reproduced() {
        let ctx = Ctx::new();
        let surface = Quartic {
            k: 0.5,
            anharmonicity: 0.02,
            natural: 1.4,
        };
        // Off the minimum, so the anharmonic term contributes and the test is
        // not secretly harmonic.
        let mol = diatomic(1.7);
        let hessian =
            build(&ctx, &mol, DEFAULT_STEP, |_, m| Ok(surface.evaluate(m))).expect("hessian");

        // Both atoms lie on z, so `H[2][2]` is the bond curvature.
        let expected = surface.curvature(1.7);
        let got = hessian.matrix.get(2, 2);

        // Asserted against the *predicted truncation*, not a round tolerance.
        // A central difference of the gradient carries an error of
        // `(h²/6)·E⁗`, and `E⁗ = 24a` for this quartic — `2.0e-6` at the
        // default step. Requiring the observed error to match that to a few
        // percent says the differencing has the right convergence order and no
        // other error, which a loose bound would not.
        //
        // The first version of this test asserted `< 1e-6` and failed at
        // `2.002e-6`. The bound was wrong, not the code: it was tighter than
        // the method's own truncation on the surface the test deliberately
        // made anharmonic.
        let truncation = DEFAULT_STEP * DEFAULT_STEP / 6.0 * 24.0 * surface.anharmonicity;
        let error = got - expected;
        assert!(
            (error - truncation).abs() < 0.05 * truncation,
            "error {error:.3e} against the predicted truncation {truncation:.3e}"
        );

        // The off-diagonal block is its negative: stretching the bond by moving
        // one atom or the other is the same coordinate. Exact regardless of
        // truncation, because both come from the same difference.
        assert!(
            (hessian.matrix.get(2, 5) + got).abs() < 1e-12,
            "the cross block must be the negative of the diagonal one"
        );
    }

    /// Sliding the whole molecule changes no gradient, so every row of blocks
    /// sums to zero. Free, needs no reference, and catches indexing errors that
    /// the symmetry check cannot.
    #[test]
    fn the_rows_sum_to_zero() {
        let ctx = Ctx::new();
        let surface = Quartic {
            k: 0.5,
            anharmonicity: 0.02,
            natural: 1.4,
        };
        let hessian = build(&ctx, &diatomic(1.7), DEFAULT_STEP, |_, m| {
            Ok(surface.evaluate(m))
        })
        .expect("hessian");
        assert!(
            hessian.translational_residual < 1e-9,
            "translational residual {:.3e}",
            hessian.translational_residual
        );
    }

    /// A surface that is exactly quadratic **in Cartesian coordinates** is
    /// reproduced exactly, and the two diagnostics vanish.
    ///
    /// # The fixture had to be changed to say this
    ///
    /// This test began on the spring surface above with the quartic term set to
    /// zero, on the assumption that `½k(r − r₀)²` is harmonic. It is harmonic in
    /// `r` and **not** in `x, y, z`: the gradient carries a `1/r`, so the energy
    /// has non-zero fourth Cartesian derivatives for any `r₀ ≠ 0`, and the
    /// asymmetry sat at `7.3e-7` with the quartic term switched off entirely.
    ///
    /// That is worth knowing before choosing a fixture for anything that
    /// differences Cartesian derivatives: "harmonic oscillator" is a statement
    /// about the internal coordinate, and a bond stretch is a curved function of
    /// the coordinates actually being differenced. A genuinely Cartesian-
    /// quadratic surface needs a quadratic form written directly in `x`.
    ///
    /// [`crate::model::hessian`] supplies one that is not a toy: it is positive
    /// semi-definite, exactly translation-invariant and exactly
    /// rotation-annihilating, so all three assertions below are sharp.
    #[test]
    fn a_cartesian_quadratic_is_reproduced_exactly() {
        let ctx = Ctx::new();
        let mol = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::bohr(0.1, 1.43, 1.11)).expect("H"),
                Atom::new("H", Point::bohr(-0.2, -1.40, 1.05)).expect("H"),
            ],
            0,
            1,
        )
        .expect("water-shaped");
        let form = crate::model::hessian(&mol);
        let reference: Vec<f64> = mol
            .atoms
            .iter()
            .flat_map(|a| [a.position.x, a.position.y, a.position.z])
            .collect();
        let n = reference.len();

        // E = ½ (x − x₀)ᵀ A (x − x₀), so the gradient is A(x − x₀) and the
        // Hessian is A, exactly, at every geometry.
        let evaluate = |_: &Ctx, m: &Molecule| {
            let x: Vec<f64> = m
                .atoms
                .iter()
                .flat_map(|a| [a.position.x, a.position.y, a.position.z])
                .collect();
            let delta: Vec<f64> = x.iter().zip(&reference).map(|(a, b)| a - b).collect();
            let mut flat = vec![0.0; n];
            for (i, slot) in flat.iter_mut().enumerate() {
                *slot = (0..n).map(|j| form.get(i, j) * delta[j]).sum();
            }
            let energy = 0.5 * flat.iter().zip(&delta).map(|(g, d)| g * d).sum::<f64>();
            let gradient = flat.chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
            Ok((energy, gradient))
        };

        // Displaced off the reference, so the gradient is non-zero and the
        // difference is measuring something.
        let moved = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.05, 0.03, -0.02)).expect("O"),
                Atom::new("H", Point::bohr(0.1, 1.50, 1.15)).expect("H"),
                Atom::new("H", Point::bohr(-0.2, -1.36, 1.00)).expect("H"),
            ],
            0,
            1,
        )
        .expect("displaced");
        let hessian = build(&ctx, &moved, DEFAULT_STEP, evaluate).expect("hessian");

        let mut worst = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                worst = worst.max((hessian.matrix.get(i, j) - form.get(i, j)).abs());
            }
        }
        assert!(worst < 1e-11, "recovered the quadratic form to {worst:.3e}");
        assert!(
            hessian.asymmetry < 1e-12,
            "asymmetry {:.3e} with no truncation to contribute",
            hessian.asymmetry
        );
        assert!(
            hessian.translational_residual < 1e-12,
            "translational residual {:.3e}",
            hessian.translational_residual
        );
    }

    /// Truncation, not noise, is what the asymmetry reports on a smooth but
    /// curved surface — and it falls as `h²`.
    ///
    /// The other half of the correction recorded on [`Hessian::asymmetry`]. The
    /// gradient here is exact to machine precision at every point, so anything
    /// the diagnostic shows is the central difference's own truncation, and
    /// halving the step must quarter it.
    #[test]
    fn the_asymmetry_of_a_curved_surface_falls_as_the_step_squared() {
        let ctx = Ctx::new();
        let surface = Quartic {
            k: 0.5,
            anharmonicity: 0.02,
            natural: 1.4,
        };
        let mol = Molecule::new(
            vec![
                Atom::new("H", Point::bohr(0.1, -0.2, 0.0)).expect("H"),
                Atom::new("H", Point::bohr(0.7, 0.9, 1.3)).expect("H"),
            ],
            0,
            1,
        )
        .expect("skewed diatomic");
        let at = |step| {
            build(&ctx, &mol, step, |_, m| Ok(surface.evaluate(m)))
                .expect("hessian")
                .asymmetry
        };
        let (coarse, fine) = (at(1e-2), at(5e-3));
        assert!(coarse > 1e-8, "a curved surface must show truncation");
        let ratio = coarse / fine;
        assert!(
            (ratio - 4.0).abs() < 0.2,
            "halving the step must quarter an O(h^2) truncation, got a ratio of {ratio:.3}"
        );
    }

    #[test]
    fn a_non_positive_step_is_refused() {
        let ctx = Ctx::new();
        for step in [0.0, -1e-3, f64::NAN] {
            let error = build(&ctx, &diatomic(1.4), step, |_, m| {
                Ok((0.0, vec![[0.0; 3]; m.atoms.len()]))
            })
            .expect_err("a non-positive step must be refused");
            assert_eq!(error.code(), "INVALID_INPUT");
        }
    }
}

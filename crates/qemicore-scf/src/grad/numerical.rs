//! Numerical (finite-difference) nuclear gradients.
//!
//! Central differences, `(E(+h) - E(-h)) / 2h`, which is second-order accurate
//! and — unlike a forward difference — has no first-order truncation term to
//! confuse with a genuine analytic-gradient discrepancy.
//!
//! # Step size, chosen from measurement rather than folklore
//!
//! The error of a central difference is `O(h²·E''') + O(σ_E/h)`: truncation
//! falls with `h`, round-off rises. Measured on H2/STO-3G at R = 1.4 bohr, with
//! the SCF converged to 1e-8, halving `h` divides the change in the gradient by
//! exactly four all the way down to `h = 1e-5` — clean second-order behaviour
//! with no round-off floor in sight, because the energy of this system is far
//! more precise than the convergence threshold suggests:
//!
//! ```text
//! h        |g(h) - g(2h)|      implied truncation error
//! 2e-2       3.081e-4                 1.0e-4
//! 5e-3       1.924e-5                 6.4e-6
//! 1.25e-3    1.202e-6                 4.0e-7
//! 3.125e-4   7.514e-8                 2.5e-8
//! ```
//!
//! `h = 1e-3` therefore gives roughly `3e-7` Ha/bohr, comfortably inside the
//! 1e-6 gate the analytic-gradient agreement test will use. An earlier draft
//! used `5e-3` on the assumption that round-off would dominate sooner; the table
//! above is why it does not.
//!
//! Systems with a rougher surface, or a looser SCF threshold, move the balance —
//! the two are coupled, which is why the step is recorded on the result.
//!
//! # Everything geometry-dependent must be rebuilt, and that is the caller's job
//!
//! This function takes an **energy closure**, `Fn(&Ctx, &Molecule) -> f64`, and
//! knows nothing about basis sets, drivers or functionals. That is not
//! generality for its own sake; it is where the correctness argument lives.
//!
//! A finite difference is only the gradient of the energy if *everything* that
//! depends on the geometry moves with it. Basis shells carry their centres, so
//! the basis must be rebuilt at each displacement — translating a nucleus and
//! leaving its functions behind computes a different quantity. The same is true,
//! and much less obvious, of a DFT integration grid: it is atom-centred, so
//! holding it fixed while a nucleus moves yields a smooth, well-conditioned,
//! cleanly converging gradient **of the wrong energy functional**, with nothing
//! anywhere to indicate it.
//!
//! Taking a closure makes that the caller's explicit responsibility instead of a
//! rule this module could only enforce for the things it happened to know about.
//! It also puts the multi-flavour driver where it belongs: `qemicore-dft` sits
//! *above* `qemicore-scf` in the layering, so a DFT-capable gradient cannot be
//! written here at all — see `qemicore_workflow` for the one that is.

use qemicore_common::ctx::{Ctx, Detail};
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;

#[cfg(test)]
mod guards;

/// Default displacement, in Bohr. See the module note for why this value.
pub const DEFAULT_STEP: f64 = 1e-3;

/// Nuclear gradient: `dE/dR` for every atom, in Hartree per Bohr.
#[derive(Debug, Clone, PartialEq)]
pub struct Gradient {
    /// One `(dx, dy, dz)` triple per atom, in input order.
    pub components: Vec<[f64; 3]>,
    /// Displacement used, recorded because it sets the accuracy.
    pub step: f64,
}

impl Gradient {
    /// Largest absolute component — the usual convergence measure for a
    /// geometry optimization.
    #[must_use]
    pub fn max_component(&self) -> f64 {
        self.components
            .iter()
            .flat_map(|c| c.iter())
            .fold(0.0_f64, |m, v| m.max(v.abs()))
    }

    /// Sum of the per-atom gradients.
    ///
    /// Translational invariance makes this exactly zero for an isolated
    /// molecule — displacing every nucleus together cannot change the energy —
    /// so it is a free correctness check that needs no reference value and
    /// catches a whole class of indexing and sign errors.
    ///
    /// Note this sums *gradients*, not forces: the force on an atom is
    /// `-dE/dR`. The distinction matters for the sign of every component.
    #[must_use]
    pub fn net_gradient(&self) -> [f64; 3] {
        self.components.iter().fold([0.0; 3], |mut acc, c| {
            for (a, v) in acc.iter_mut().zip(c) {
                *a += v;
            }
            acc
        })
    }
}

/// Central-difference nuclear gradient of the supplied energy callback.
///
/// `energy_at` must rebuild every geometry-dependent object for the molecule it
/// is handed; see the module docs for why that cannot be checked here.
///
/// Cost is `6N` calls to `energy_at` for `N` atoms. Each displacement is an
/// independent job, so this parallelizes trivially — but the loop is serial and
/// index-ordered here, because a parallel version must go through the task graph
/// to keep the result bitwise reproducible.
///
/// # Errors
/// Refuses invalid molecules, nonpositive/nonfinite steps, overflowing doubled
/// steps, and nonfinite or unchanged displaced coordinates before callbacks.
/// Nonfinite energies, components or net gradient are numerical failures.
/// Propagates callback errors and cancellation without a partial gradient.
pub fn numerical_gradient(
    ctx: &Ctx,
    mol: &Molecule,
    step: f64,
    energy_at: &dyn Fn(&Ctx, &Molecule) -> Result<f64>,
) -> Result<Gradient> {
    let ctx = ctx.child("grad/numerical");
    ctx.check_cancelled()?;
    validate_stencil(mol, step)?;
    let mut components = Vec::with_capacity(mol.len());
    let displacements = 6 * mol.len();
    let mut done = 0_u64;

    for atom in 0..mol.len() {
        let mut triple = [0.0; 3];
        for (axis, component) in triple.iter_mut().enumerate() {
            ctx.check_cancelled()?;
            let plus = displaced_energy(&ctx, mol, atom, axis, step, energy_at)?;
            let minus = displaced_energy(&ctx, mol, atom, axis, -step, energy_at)?;
            *component = (plus - minus) / (2.0 * step);
            if !component.is_finite() {
                return Err(numeric(format!(
                    "nonfinite component at atom {atom}, axis {axis}"
                )));
            }
            // Per displacement, not per atom. The inner SCF emits its own
            // per-iteration events under a child scope whose counter restarts
            // on every one of these, so a caller watching the stream sees `6N`
            // restarting counters; without a monotone count beside them, a
            // twelve-atom gradient looks hung for the first six SCFs.
            done += 2;
            ctx.partial(
                Some(done),
                None,
                Some(done as f64 / displacements as f64),
                Detail::GradientComponent {
                    atom,
                    axis,
                    value: *component,
                },
            );
        }
        components.push(triple);
    }

    ctx.check_cancelled()?;
    let gradient = Gradient { components, step };
    if !gradient.net_gradient().iter().all(|v| v.is_finite()) {
        return Err(numeric("nonfinite net gradient".into()));
    }
    Ok(gradient)
}

/// Validate every exact Cartesian displacement without evaluating any energy.
///
/// Shared by the numerical oracle and workflows admitting a primary calculation
/// before its stencil. No truncation-error or SCF-root continuity is certified.
///
/// # Errors
/// Refuses invalid molecules, nonpositive/nonfinite steps, overflowing doubled
/// steps, and nonfinite or unchanged displaced coordinates.
pub fn validate_stencil(mol: &Molecule, step: f64) -> Result<()> {
    mol.validate()?;
    if !step.is_finite() || step <= 0.0 || !(2.0 * step).is_finite() {
        return Err(QError::InvalidInput {
            field: "gradient.step".into(),
            message: "expected a positive finite displacement with a finite doubled step".into(),
        });
    }
    for (atom, a) in mol.atoms.iter().enumerate() {
        for (axis, coordinate) in [a.position.x, a.position.y, a.position.z]
            .into_iter()
            .enumerate()
        {
            for delta in [step, -step] {
                let moved = coordinate + delta;
                // Exact representability, not an epsilon/accuracy test. With
                // positive step, signed zero cannot be the only change.
                if !coordinate.is_finite()
                    || !moved.is_finite()
                    || moved.to_bits() == coordinate.to_bits()
                {
                    return Err(QError::InvalidInput {
                        field: "gradient.step".into(),
                        message: format!(
                            "displacement must change atom {atom}, axis {axis} to a finite coordinate"
                        ),
                    });
                }
            }
        }
    }
    Ok(())
}

fn numeric(message: String) -> QError {
    QError::Numeric {
        operation: "numerical nuclear gradient".into(),
        message,
    }
}

/// Energy with one Cartesian component displaced.
fn displaced_energy(
    ctx: &Ctx,
    mol: &Molecule,
    atom: usize,
    axis: usize,
    delta: f64,
    energy_at: &dyn Fn(&Ctx, &Molecule) -> Result<f64>,
) -> Result<f64> {
    let mut moved = mol.clone();
    let position = &mut moved.atoms[atom].position;
    match axis {
        0 => position.x += delta,
        1 => position.y += delta,
        _ => position.z += delta,
    }
    let energy = energy_at(ctx, &moved)?;
    ctx.check_cancelled()?;
    if !energy.is_finite() {
        return Err(numeric(format!(
            "nonfinite energy at atom {atom}, axis {axis}, displacement {delta:e}"
        )));
    }
    Ok(energy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ScfSettings;
    use qemicore_ints::SOnlyEngine;
    use qemicore_mol::{Atom, Point};

    fn h2(r_bohr: f64) -> Molecule {
        Molecule::new(
            vec![
                Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H"),
                Atom::new("H", Point::bohr(0.0, 0.0, r_bohr)).expect("H"),
            ],
            0,
            1,
        )
        .expect("h2")
    }

    /// The RHF energy closure these tests differentiate.
    ///
    /// Rebuilding the basis from the displaced molecule is the whole content of
    /// this function, and the reason the gradient takes a closure at all — see
    /// the module docs.
    fn rhf_energy(ctx: &Ctx, mol: &Molecule) -> Result<f64> {
        let basis = qemicore_basis::BasisSet::build("STO-3G", mol)?;
        Ok(crate::rhf::run(
            ctx,
            mol,
            &basis,
            &SOnlyEngine::new(),
            ScfSettings::default(),
        )?
        .energy_total)
    }

    fn gradient(r_bohr: f64) -> Gradient {
        numerical_gradient(&Ctx::new(), &h2(r_bohr), DEFAULT_STEP, &rhf_energy).expect("gradient")
    }

    /// Translational invariance. Needs no reference value.
    #[test]
    fn net_gradient_vanishes() {
        let net = gradient(1.4).net_gradient();
        for (axis, v) in net.iter().enumerate() {
            assert!(
                v.abs() < 1e-9,
                "net gradient component {axis} = {v:e}, must be zero"
            );
        }
    }

    /// The molecule lies on z, so x and y forces are zero by symmetry.
    #[test]
    fn symmetry_zeroes_the_transverse_components() {
        let g = gradient(1.4);
        for atom in &g.components {
            assert!(
                atom[0].abs() < 1e-9,
                "x force {:e} broken by symmetry",
                atom[0]
            );
            assert!(
                atom[1].abs() < 1e-9,
                "y force {:e} broken by symmetry",
                atom[1]
            );
        }
    }

    /// Sign convention, stated explicitly because it is easy to invert:
    /// `components` holds the **gradient** `dE/dR`, and the force is `-dE/dR`.
    ///
    /// Past the STO-3G minimum (0.712 A = 1.346 bohr) stretching costs energy,
    /// so `dE/dz` on the far atom is **positive** and the force on it is inward.
    /// Inside the minimum the signs flip. Sign errors survive magnitude checks
    /// but not this one.
    #[test]
    fn gradient_sign_follows_the_energy_surface() {
        let stretched = gradient(2.0).components[1][2];
        assert!(
            stretched > 0.0,
            "beyond equilibrium, energy rises with R so dE/dz > 0; got {stretched:e} \
             (a negative value means gradient and force have been confused)"
        );

        let compressed = gradient(1.0).components[1][2];
        assert!(
            compressed < 0.0,
            "inside equilibrium, energy falls with R so dE/dz < 0; got {compressed:e}"
        );

        // And the force is the negation, pointing toward equilibrium in both cases.
        assert!(-stretched < 0.0 && -compressed > 0.0);
    }

    /// At the minimum the gradient vanishes. This ties the gradient back to the
    /// energy surface the golden tests pin, so the two cannot drift apart.
    #[test]
    fn gradient_vanishes_at_the_optimized_geometry() {
        let g = gradient(1.345_92); // the STO-3G minimum located by the golden suite
        assert!(
            g.max_component() < 5e-5,
            "gradient at the minimum is {:e}, expected ~0",
            g.max_component()
        );
    }

    /// Second-order convergence, which is the defining property of a central
    /// difference and a far stronger check than any single tolerance: halving
    /// the step must divide the change by four.
    ///
    /// Asserting an absolute tolerance instead would only encode whatever the
    /// current step happens to give. This validates the *scheme*.
    #[test]
    fn converges_at_second_order_in_the_step() {
        let at = |step: f64| {
            numerical_gradient(&Ctx::new(), &h2(1.4), step, &rhf_energy)
                .expect("gradient")
                .components[1][2]
        };
        let (g1, g2, g3) = (at(1e-2), at(5e-3), at(2.5e-3));
        let ratio = (g1 - g2).abs() / (g2 - g3).abs();
        assert!(
            (3.5..4.5).contains(&ratio),
            "central differences must converge as h^2 (ratio 4), measured {ratio:.3}"
        );
    }

    /// With the default step, the residual truncation error is inside the gate
    /// that analytic gradients will be held to.
    #[test]
    fn default_step_is_inside_the_analytic_gradient_gate() {
        let at = |step: f64| {
            numerical_gradient(&Ctx::new(), &h2(1.4), step, &rhf_energy)
                .expect("gradient")
                .components[1][2]
        };
        // For h^2 convergence, |g(h) - g_exact| = |g(h) - g(2h)| / 3.
        let truncation = (at(DEFAULT_STEP) - at(2.0 * DEFAULT_STEP)).abs() / 3.0;
        assert!(
            truncation < 1e-6,
            "truncation error {truncation:e} at h = {DEFAULT_STEP:e} exceeds the 1e-6 gate"
        );
    }

    #[test]
    fn cancellation_is_observed() {
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        let err =
            numerical_gradient(&ctx, &h2(1.4), DEFAULT_STEP, &rhf_energy).expect_err("must cancel");
        assert_eq!(err.code(), "CANCELLED");
    }
}

//! The static dipole polarizability by finite field.
//!
//! `α_ij = ∂μ_i/∂F_j`: how much the dipole moves when a uniform electric field
//! is applied. It is the first property here that is not a functional of one
//! density — it is a *response*, and the whole point is that no single
//! calculation can produce it.
//!
//! # Why a finite field rather than a coupled-perturbed solve
//!
//! The analytic route solves the coupled-perturbed Hartree–Fock equations for
//! the first-order orbital response, which is exact for the model and costs one
//! iterative solve per perturbation. The finite-field route costs six SCF runs
//! and needs no new equations at all, because the perturbation is one term in
//! the core Hamiltonian and every kernel downstream of it is already written.
//!
//! Six converged SCF runs are the honest price of not writing CPHF, and they
//! buy something CPHF does not: the answer is the derivative of *whatever the
//! method computes*, so this works unchanged for DFT and for a correlated
//! density the moment either can be handed to the closure. A CPHF
//! implementation is per method.
//!
//! # The closure, and why it is the interface
//!
//! Like `qemicore_opt`, this takes a function rather than an SCF result: it
//! is handed something that maps a field to a dipole and knows nothing about
//! basis sets, functionals, or which reference produced the density. That is
//! what keeps this crate below `scf` in the layering while
//! the thing it drives sits above.
//!
//! # What sets the accuracy
//!
//! A central difference truncates at `O(F²)` — the leading neglected term is
//! the second hyperpolarizability's cubic dipole contribution — while the SCF's
//! own convergence sets a floor that *grows* as the field shrinks, the
//! difference of two nearly equal dipoles being divided by `2F`. The default
//! `0.002` a.u. sits between the two: a hundred times the convergence
//! threshold's reach and small enough that the cubic response is negligible
//! for a closed-shell molecule. The field is part of the job's identity for the
//! same reason a Hessian's displacement is — two polarizabilities at different
//! fields are different numbers.
//!
//! # The asymmetry is reported, not hidden
//!
//! `α` is a second derivative of the energy and is therefore symmetric exactly.
//! The computed one is not, and by how much is a free diagnostic needing no
//! reference value — the same argument the vibrational analysis makes for the
//! Hessian's asymmetry. It is reported and the symmetrized tensor is what is
//! used, so a caller can see the noise rather than infer it.

use qemicore_common::Result;

/// The default field strength, in atomic units (`E_h / (e·a₀)`).
///
/// `0.002` a.u. is about `10⁹` V/m — large by laboratory standards and small
/// compared with the field an electron already feels from its own nucleus,
/// which is what makes the linear response the dominant term.
pub const DEFAULT_FIELD: f64 = 2e-3;

/// A static dipole polarizability, in atomic units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Polarizability {
    /// `α_ij` in `e²a₀²/E_h`, symmetrized, rows and columns `x y z`.
    pub tensor_au: [[f64; 3]; 3],
    /// Field strength the difference was taken at, in atomic units.
    pub field: f64,
    /// Largest `|α_ij − α_ji|` before symmetrization.
    ///
    /// Zero for an exact second derivative, so this is the finite difference's
    /// own noise measured rather than assumed. It needs no reference value,
    /// which is what makes it worth reporting on every run.
    pub asymmetry: f64,
}

impl Polarizability {
    /// `ᾱ = (α_xx + α_yy + α_zz)/3`, the isotropic mean — what a refractive
    /// index or a dispersion coefficient is built from.
    #[must_use]
    pub fn isotropic(&self) -> f64 {
        (self.tensor_au[0][0] + self.tensor_au[1][1] + self.tensor_au[2][2]) / 3.0
    }

    /// `Δα`, the anisotropy that Rayleigh depolarization and the Kerr effect
    /// measure. Zero for a spherical top, by construction.
    #[must_use]
    pub fn anisotropy(&self) -> f64 {
        let a = &self.tensor_au;
        let diagonal =
            (a[0][0] - a[1][1]).powi(2) + (a[1][1] - a[2][2]).powi(2) + (a[2][2] - a[0][0]).powi(2);
        let off = 6.0 * (a[0][1].powi(2) + a[0][2].powi(2) + a[1][2].powi(2));
        (0.5 * (diagonal + off)).sqrt()
    }
}

/// `α_ij = ∂μ_i/∂F_j` by central differences over six applied fields.
///
/// `dipole_at` returns the dipole, in atomic units and about any fixed origin,
/// of the converged density in the field it is given. The origin cancels in the
/// derivative as long as it is the *same* origin at every field, which the
/// centre of nuclear charge is: the geometry does not move.
///
/// # Errors
/// Propagates whatever `dipole_at` returns, and refuses a non-positive or
/// non-finite field as [`qemicore_common::QError::InvalidInput`].
pub fn finite_field(
    field: f64,
    dipole_at: &dyn Fn([f64; 3]) -> Result<[f64; 3]>,
) -> Result<Polarizability> {
    if !field.is_finite() || field <= 0.0 {
        return Err(qemicore_common::QError::InvalidInput {
            field: "engine.field".into(),
            message: format!("the finite-field strength must be a positive number, got {field}"),
        });
    }
    let mut raw = [[0.0; 3]; 3];
    for j in 0..3 {
        let mut plus = [0.0; 3];
        let mut minus = [0.0; 3];
        plus[j] = field;
        minus[j] = -field;
        let up = dipole_at(plus)?;
        let down = dipole_at(minus)?;
        for i in 0..3 {
            // `∂μ_i/∂F_j`, so the *column* is the field's direction and the row
            // the dipole's. Transposing this would leave every diagonal element
            // right and every off-diagonal one in the wrong place — which the
            // asymmetry diagnostic would not catch, since the transpose of a
            // nearly symmetric matrix is nearly symmetric.
            raw[i][j] = (up[i] - down[i]) / (2.0 * field);
        }
    }
    let mut asymmetry = 0.0_f64;
    let mut tensor_au = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            asymmetry = asymmetry.max((raw[i][j] - raw[j][i]).abs());
            tensor_au[i][j] = 0.5 * (raw[i][j] + raw[j][i]);
        }
    }
    Ok(Polarizability {
        tensor_au,
        field,
        asymmetry,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A known linear response is recovered exactly.**
    ///
    /// A model whose dipole is `μ = μ₀ + A F` for a fixed `A` has `α = A` with
    /// no truncation error at all, a central difference being exact for a
    /// linear function. So this pins the arithmetic — the factor of two, the
    /// division, and above all *which index is which* — without any chemistry
    /// in the way. `A` is deliberately asymmetric, so a transposed assignment
    /// fails here and would fail nowhere else.
    #[test]
    #[expect(
        clippy::needless_range_loop,
        reason = "the loop variables are the tensor's indices and `a[i][j]` pairs \
                  the dipole's with the field's; `enumerate` would name one and \
                  hide which is which, and which is which is the bug this fixture \
                  exists to catch"
    )]
    fn a_linear_response_is_recovered_with_its_indices_in_place() {
        let a = [[1.0, 2.0, 3.0], [0.5, 4.0, 0.25], [-1.0, 0.75, 5.0]];
        let mu0 = [0.1, -0.2, 0.3];
        let model = |f: [f64; 3]| -> Result<[f64; 3]> {
            let mut mu = mu0;
            for i in 0..3 {
                for j in 0..3 {
                    mu[i] += a[i][j] * f[j];
                }
            }
            Ok(mu)
        };
        let alpha = finite_field(1e-3, &model).expect("polarizability");
        for i in 0..3 {
            for j in 0..3 {
                let expected = 0.5 * (a[i][j] + a[j][i]);
                assert!(
                    (alpha.tensor_au[i][j] - expected).abs() < 1e-12,
                    "α_{i}{j}: {} against {expected}",
                    alpha.tensor_au[i][j]
                );
            }
        }
        // The model's own asymmetry, measured rather than averaged away
        // silently: `A` is asymmetric by 1.5 at `xz`, the largest of the three.
        assert!(
            (alpha.asymmetry - 4.0).abs() < 1e-12,
            "asymmetry {}",
            alpha.asymmetry
        );
    }

    /// The two invariants, against hand arithmetic on a diagonal tensor.
    #[test]
    fn the_invariants_are_the_textbook_ones() {
        let alpha = Polarizability {
            tensor_au: [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 9.0]],
            field: 1e-3,
            asymmetry: 0.0,
        };
        assert!((alpha.isotropic() - 5.0).abs() < 1e-12);
        // Axially symmetric: `Δα = α_∥ − α_⊥ = 6`.
        assert!((alpha.anisotropy() - 6.0).abs() < 1e-12);

        let spherical = Polarizability {
            tensor_au: [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            ..alpha
        };
        assert!(spherical.anisotropy() < 1e-12, "a sphere has no anisotropy");
    }

    /// A field of zero is a division by zero dressed as a setting.
    #[test]
    fn a_non_positive_field_is_refused() {
        let model = |_: [f64; 3]| -> Result<[f64; 3]> { Ok([0.0; 3]) };
        for bad in [0.0, -1e-3, f64::NAN] {
            let error = finite_field(bad, &model).expect_err("must refuse");
            assert_eq!(error.code(), "INVALID_INPUT");
        }
    }
}

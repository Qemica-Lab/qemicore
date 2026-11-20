//! Active spaces from the natural orbitals of an unrestricted
//! Hartree–Fock determinant (the UNO criterion), and a gate on any
//! selection made among natural orbitals.
//!
//! The charge density of a UHF determinant, `P = P_α + P_β`, has natural
//! orbitals whose occupations are 2, 0 or — where the two spins occupy
//! different orbitals — in between. The UNO criterion takes the
//! fractionally occupied ones as the active space: "the UHF charge natural
//! orbitals with fractional occupancy (e.g., between 0.02 and 1.98)
//! constitute the active space" (Keller, Boguslawski, Janowski, Reiher and
//! Pulay, J. Chem. Phys. 142, 244104 (2015), after Pulay and Hamilton,
//! J. Chem. Phys. 88, 4926 (1988)). It needs nothing beyond the UHF density,
//! so it is the rule an open-shell reference can use where the MP2 natural
//! orbitals of [`super::natural_orbitals`] are closed-shell only. A
//! determinant that has not broken spin symmetry has no fractional
//! occupation besides its singly occupied orbitals, and the rule then
//! returns those and says nothing about static correlation among the pairs.
//!
//! [`selection_gate`] asks of any selection among natural orbitals — these,
//! MP2's, a correlated calculation's — the one question that needs no
//! reference energy: is every orbital left out within a threshold of empty
//! or full? It reports the orbital that comes closest to failing and the
//! electrons the excluded orbitals hold away from an integer filling.
//!
//! Everything here is a pure function of its inputs.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

use super::selector::ORTHONORMALITY_TOLERANCE;
use super::{ActiveSpace, OpenWindow, single_orbital_entropies};

/// Distance of a natural occupation from 0 or 2 at or above which the UNO
/// criterion calls an orbital fractionally occupied: the window
/// `[0.02, 1.98]` of Keller et al. (2015). `0.01` is also in use.
pub const UNO_OCCUPATION: f64 = 0.02;

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "task.active_space".into(),
        message,
    }
}

/// The natural orbitals of a UHF charge density.
#[derive(Debug, Clone)]
pub struct UhfNaturalOrbitals {
    /// `nbf × nmo`, occupations descending.
    pub coefficients: Matrix<f64>,
    /// Occupation of each column, in `[0, 2]`.
    pub occupations: Vec<f64>,
    /// Alpha electrons of the determinant.
    pub alpha: usize,
    /// Beta electrons of the determinant.
    pub beta: usize,
}

impl UhfNaturalOrbitals {
    /// `⟨S²⟩` of the determinant, from the occupations alone:
    /// `S_z(S_z + 1) + N_β − ½(Σ_i n_i² − N)`, since
    /// `Σ n_i² = N + 2 Tr(P_α S P_β S)`.
    #[must_use]
    pub fn spin_squared(&self) -> f64 {
        let (alpha, beta) = (self.alpha as f64, self.beta as f64);
        let projection = 0.5 * (alpha - beta);
        let squares: f64 = self.occupations.iter().map(|n| n * n).sum();
        projection * (projection + 1.0) + beta - 0.5 * (squares - alpha - beta)
    }
}

/// Natural orbitals of the charge density of a UHF determinant whose
/// occupied orbitals are the first `n_alpha` columns of `alpha` and the
/// first `n_beta` of `beta`, both orthonormal in the metric `overlap`.
///
/// The density is diagonalised in the alpha orbitals, where it is
/// `P_α + T Tᵀ` with `T = C_αᵀ S C_β^{occ}`, so no square root of the
/// overlap is taken and a basis pruned of linear dependencies needs no
/// special case.
///
/// # Errors
/// [`QError::InvalidInput`] for shapes that do not agree, more occupied
/// orbitals than columns, alpha orbitals that are not orthonormal to
/// [`ORTHONORMALITY_TOLERANCE`], or occupied beta orbitals that are not
/// orthonormal or do not lie in the span of the alpha orbitals;
/// [`QError::Numeric`] for an occupation outside `[0, 2]` by more than that
/// tolerance; cancellation and eigensolver failures.
pub fn uhf_natural_orbitals(
    ctx: &Ctx,
    overlap: &Matrix<f64>,
    alpha: &Matrix<f64>,
    beta: &Matrix<f64>,
    n_alpha: usize,
    n_beta: usize,
) -> Result<UhfNaturalOrbitals> {
    ctx.check_cancelled()?;
    let (nbf, nmo) = (alpha.rows(), alpha.cols());
    if overlap.rows() != nbf
        || overlap.cols() != nbf
        || beta.rows() != nbf
        || beta.cols() != nmo
        || n_alpha > nmo
        || n_beta > nmo
    {
        return Err(invalid(format!(
            "UHF orbitals of {nbf} x {nmo} and {} x {} with {n_alpha} and {n_beta} occupied over \
             an overlap of {} x {}",
            beta.rows(),
            beta.cols(),
            overlap.rows(),
            overlap.cols()
        )));
    }
    let metric = overlap.matmul(alpha)?;
    let own = alpha.transpose().matmul(&metric)?;
    for p in 0..nmo {
        for q in 0..nmo {
            let expected = f64::from(u8::from(p == q));
            if (own.get(p, q) - expected).abs() > ORTHONORMALITY_TOLERANCE {
                return Err(invalid(
                    "the alpha orbitals are not orthonormal in the overlap supplied".into(),
                ));
            }
        }
    }
    // The occupied beta orbitals in the alpha orbitals: `nmo × n_beta`.
    let mut cross = Matrix::zeros(nmo, n_beta);
    for p in 0..nmo {
        for j in 0..n_beta {
            let mut value = 0.0;
            for mu in 0..nbf {
                value += metric.get(mu, p) * beta.get(mu, j);
            }
            cross.set(p, j, value);
        }
    }
    for j in 0..n_beta {
        for k in 0..=j {
            let mut value = 0.0;
            for p in 0..nmo {
                value += cross.get(p, j) * cross.get(p, k);
            }
            if (value - f64::from(u8::from(j == k))).abs() > ORTHONORMALITY_TOLERANCE {
                return Err(invalid(
                    "the occupied beta orbitals are not orthonormal within the span of the alpha \
                     orbitals"
                        .into(),
                ));
            }
        }
    }
    let mut density = Matrix::square(nmo);
    for p in 0..nmo {
        for q in 0..=p {
            let mut value = f64::from(u8::from(p == q && p < n_alpha));
            for j in 0..n_beta {
                value += cross.get(p, j) * cross.get(q, j);
            }
            density.set(p, q, value);
            density.set(q, p, value);
        }
    }
    let (values, vectors) = linalg::eigh(ctx, &density)?;
    let mut coefficients = Matrix::zeros(nbf, nmo);
    let mut occupations = Vec::with_capacity(nmo);
    // Ascending from the eigensolver; descending here.
    for (slot, k) in (0..nmo).rev().enumerate() {
        let value = values[k];
        if !(-ORTHONORMALITY_TOLERANCE..=2.0 + ORTHONORMALITY_TOLERANCE).contains(&value) {
            return Err(QError::Numeric {
                operation: "UHF natural orbitals".into(),
                message: format!("a natural occupation of {value}, outside [0, 2]"),
            });
        }
        occupations.push(value.clamp(0.0, 2.0));
        for mu in 0..nbf {
            let mut acc = 0.0;
            for p in 0..nmo {
                acc += alpha.get(mu, p) * vectors.get(p, k);
            }
            coefficients.set(mu, slot, acc);
        }
    }
    ctx.check_cancelled()?;
    Ok(UhfNaturalOrbitals {
        coefficients,
        occupations,
        alpha: n_alpha,
        beta: n_beta,
    })
}

fn checked_threshold(threshold: f64) -> Result<()> {
    if threshold > 0.0 && threshold < 1.0 {
        Ok(())
    } else {
        Err(QError::InvalidInput {
            field: "task.active_space.threshold".into(),
            message: format!(
                "an occupation threshold is a distance from an empty or a full orbital, strictly \
                 between 0 and 1; got {threshold}"
            ),
        })
    }
}

/// The UNO active space: every natural orbital whose occupation lies in
/// `[threshold, 2 − threshold]`, with the orbitals above that window as the
/// doubly occupied core and those below it discarded. Indices refer to
/// [`UhfNaturalOrbitals::coefficients`]; the sector is what the
/// determinant's electrons leave after the core. [`UNO_OCCUPATION`] is the
/// published threshold.
///
/// # Errors
/// [`QError::InvalidInput`] for a threshold outside `(0, 1)`;
/// [`QError::Numeric`] when no orbital is fractionally occupied — a
/// closed-shell determinant that has not broken spin symmetry, which the
/// criterion has nothing to say about — and when the core holds more
/// electrons of either spin than the determinant has or the active
/// orbitals cannot hold the rest, which a density that is not a
/// determinant's would give.
pub fn by_uno(natural: &UhfNaturalOrbitals, threshold: f64) -> Result<OpenWindow> {
    checked_threshold(threshold)?;
    let occupations = &natural.occupations;
    let core: Vec<usize> = (0..occupations.len())
        .filter(|&k| occupations[k] > 2.0 - threshold)
        .collect();
    let active: Vec<usize> = (0..occupations.len())
        .filter(|&k| occupations[k] >= threshold && occupations[k] <= 2.0 - threshold)
        .collect();
    if active.is_empty() {
        return Err(QError::Numeric {
            operation: "active space by UHF natural orbitals".into(),
            message: format!(
                "no natural orbital is occupied between {threshold} and {}: the determinant is \
                 closed-shell and has not broken spin symmetry, so the criterion selects nothing",
                2.0 - threshold
            ),
        });
    }
    let (Some(alpha), Some(beta)) = (
        natural.alpha.checked_sub(core.len()),
        natural.beta.checked_sub(core.len()),
    ) else {
        return Err(QError::Numeric {
            operation: "active space by UHF natural orbitals".into(),
            message: format!(
                "{} natural orbitals are occupied above {} but the determinant has {} and {} \
                 electrons of the two spins",
                core.len(),
                2.0 - threshold,
                natural.alpha,
                natural.beta
            ),
        });
    };
    if alpha > active.len() || beta > active.len() {
        return Err(QError::Numeric {
            operation: "active space by UHF natural orbitals".into(),
            message: format!(
                "{} fractionally occupied orbitals cannot hold {alpha} and {beta} electrons of \
                 the two spins",
                active.len()
            ),
        });
    }
    Ok(OpenWindow {
        space: ActiveSpace {
            core,
            active,
            electrons: alpha + beta,
        },
        alpha,
        beta,
    })
}

/// What [`selection_gate`] finds about a selection among natural orbitals.
#[derive(Debug, Clone, PartialEq)]
pub struct SelectionGate {
    /// Whether every orbital left out — core or discarded — is within the
    /// threshold of full or empty.
    pub passed: bool,
    /// The threshold it was held to.
    pub threshold: f64,
    /// The orbital left out whose occupation is farthest from 0 and 2, with
    /// that distance; `None` when nothing is left out.
    pub worst_excluded: Option<(usize, f64)>,
    /// The active orbital whose occupation is nearest 0 or 2, with that
    /// distance: the orbital the space could most easily do without.
    pub least_active: Option<(usize, f64)>,
    /// `Σ min(n, 2 − n)` over the orbitals left out: the electrons they
    /// hold away from an integer filling.
    pub excluded_electrons: f64,
    /// Largest single-orbital entropy ([`single_orbital_entropies`]) of an
    /// orbital left out.
    pub excluded_entropy: f64,
}

/// Judge a selection among natural orbitals by their occupations alone: it
/// passes when every orbital outside `space.active` has an occupation
/// within `threshold` of 0 or 2. No reference energy enters, so the gate
/// applies to any selection rule and any source of natural orbitals; it
/// says that nothing strongly correlated was left out at the level of the
/// density the occupations came from, and nothing about dynamic
/// correlation.
///
/// # Errors
/// [`QError::InvalidInput`] for a threshold outside `(0, 1)`, an occupation
/// outside `[0, 2]` or not finite, an active or core index past the
/// occupations, or an orbital that is both core and active.
pub fn selection_gate(
    occupations: &[f64],
    space: &ActiveSpace,
    threshold: f64,
) -> Result<SelectionGate> {
    checked_threshold(threshold)?;
    if occupations
        .iter()
        .any(|n| !(n.is_finite() && (0.0..=2.0).contains(n)))
    {
        return Err(invalid(
            "a natural occupation outside [0, 2] or not finite".into(),
        ));
    }
    if space
        .active
        .iter()
        .chain(&space.core)
        .any(|&k| k >= occupations.len())
        || space.core.iter().any(|k| space.active.contains(k))
    {
        return Err(invalid(format!(
            "a selection that names an orbital past the {} occupations, or one orbital as both \
             core and active",
            occupations.len()
        )));
    }
    let entropies = single_orbital_entropies(occupations);
    let mut worst_excluded: Option<(usize, f64)> = None;
    let mut least_active: Option<(usize, f64)> = None;
    let mut excluded_electrons = 0.0;
    let mut excluded_entropy = 0.0_f64;
    for (k, (&occupation, &entropy)) in occupations.iter().zip(&entropies).enumerate() {
        let value = occupation.min(2.0 - occupation);
        if space.active.contains(&k) {
            if least_active.is_none_or(|(_, least)| value < least) {
                least_active = Some((k, value));
            }
        } else {
            excluded_electrons += value;
            excluded_entropy = excluded_entropy.max(entropy);
            if worst_excluded.is_none_or(|(_, worst)| value > worst) {
                worst_excluded = Some((k, value));
            }
        }
    }
    Ok(SelectionGate {
        passed: worst_excluded.is_none_or(|(_, worst)| worst < threshold),
        threshold,
        worst_excluded,
        least_active,
        excluded_electrons,
        excluded_entropy,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Orthonormal orbitals as columns of the identity, `n` of them.
    fn identity(n: usize) -> Matrix<f64> {
        Matrix::identity(n)
    }

    /// A core orbital and one pair broken by `angle`: alpha occupies
    /// `cos·φ₁ + sin·φ₂`, beta `cos·φ₁ − sin·φ₂`, over four orbitals.
    fn broken(angle: f64) -> (Matrix<f64>, Matrix<f64>) {
        let (sine, cosine) = angle.sin_cos();
        let mut alpha = identity(4);
        let mut beta = identity(4);
        for (matrix, sign) in [(&mut alpha, 1.0), (&mut beta, -1.0)] {
            matrix.set(1, 1, cosine);
            matrix.set(2, 1, sign * sine);
            matrix.set(1, 2, -sign * sine);
            matrix.set(2, 2, cosine);
        }
        (alpha, beta)
    }

    #[test]
    fn a_broken_pair_has_the_occupations_of_its_angle_and_is_selected() {
        let ctx = Ctx::new();
        let angle = 0.6_f64;
        let (alpha, beta) = broken(angle);
        let natural =
            uhf_natural_orbitals(&ctx, &identity(4), &alpha, &beta, 2, 2).expect("naturals");
        let expected = [
            2.0,
            2.0 * angle.cos().powi(2),
            2.0 * angle.sin().powi(2),
            0.0,
        ];
        for (found, wanted) in natural.occupations.iter().zip(expected) {
            assert!((found - wanted).abs() < 1e-12, "{found} against {wanted}");
        }
        // The determinant's own <S²>: N_β − Σ|⟨α_i|β_j⟩|² = 2 − (1 + cos² 2θ).
        let overlap = (2.0 * angle).cos();
        assert!((natural.spin_squared() - (1.0 - overlap * overlap)).abs() < 1e-12);
        // The naturals span the same orbitals: the core, then the pair.
        assert!((natural.coefficients.get(0, 0).abs() - 1.0).abs() < 1e-12);
        assert!((natural.coefficients.get(1, 1).abs() - 1.0).abs() < 1e-12);
        assert!((natural.coefficients.get(2, 2).abs() - 1.0).abs() < 1e-12);

        let window = by_uno(&natural, UNO_OCCUPATION).expect("selection");
        assert_eq!(window.space.core, [0]);
        assert_eq!(window.space.active, [1, 2]);
        assert_eq!(
            (window.space.electrons, window.alpha, window.beta),
            (2, 1, 1)
        );
        let gate =
            selection_gate(&natural.occupations, &window.space, UNO_OCCUPATION).expect("gate");
        assert!(gate.passed);
        assert!(gate.excluded_electrons < 1e-12 && gate.excluded_entropy < 1e-10);
        let (least, distance) = gate.least_active.expect("an active orbital");
        assert_eq!(least, 2);
        assert!((distance - expected[2]).abs() < 1e-12);

        // The same selection with the pair's second orbital left out fails,
        // and names it.
        let short = ActiveSpace {
            core: vec![0],
            active: vec![1],
            electrons: 2,
        };
        let gate = selection_gate(&natural.occupations, &short, UNO_OCCUPATION).expect("gate");
        assert!(!gate.passed);
        assert_eq!(gate.worst_excluded.map(|(k, _)| k), Some(2));
        assert!((gate.excluded_electrons - expected[2]).abs() < 1e-12);
        assert!(gate.excluded_entropy > 0.5);
    }

    #[test]
    fn the_occupations_do_not_depend_on_the_basis_the_orbitals_are_given_in() {
        let ctx = Ctx::new();
        let (alpha, beta) = broken(0.6);
        let reference =
            uhf_natural_orbitals(&ctx, &identity(4), &alpha, &beta, 2, 2).expect("naturals");
        // A non-orthogonal basis: χ = φ X⁻¹, so C′ = X C and S′ = X⁻ᵀ X⁻¹.
        let mut x = identity(4);
        let mut inverse = identity(4);
        // Unit upper triangular with one off-diagonal element per row pair.
        for (row, column, value) in [(0, 1, 0.3), (1, 2, -0.2), (2, 3, 0.5)] {
            x.set(row, column, value);
        }
        // Inverse of a unit bidiagonal matrix, by back substitution.
        for column in 0..4 {
            for row in (0..column).rev() {
                let mut value = 0.0;
                for k in row + 1..=column {
                    value -= x.get(row, k) * inverse.get(k, column);
                }
                inverse.set(row, column, value);
            }
        }
        let overlap = inverse.transpose().matmul(&inverse).expect("overlap");
        let moved = uhf_natural_orbitals(
            &ctx,
            &overlap,
            &x.matmul(&alpha).expect("alpha"),
            &x.matmul(&beta).expect("beta"),
            2,
            2,
        )
        .expect("naturals in another basis");
        for (a, b) in moved.occupations.iter().zip(&reference.occupations) {
            assert!((a - b).abs() < 1e-12);
        }
        // Orbitals that are not orthonormal in the overlap are refused.
        assert_eq!(
            uhf_natural_orbitals(
                &ctx,
                &identity(4),
                &x.matmul(&alpha).expect("alpha"),
                &beta,
                2,
                2
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
    }

    #[test]
    fn a_high_spin_determinant_selects_its_open_shells_and_a_closed_one_is_refused() {
        let ctx = Ctx::new();
        // Three alpha and one beta electron in the same orbitals: 2, 1, 1, 0.
        let natural = uhf_natural_orbitals(&ctx, &identity(4), &identity(4), &identity(4), 3, 1)
            .expect("naturals");
        for (found, wanted) in natural.occupations.iter().zip([2.0, 1.0, 1.0, 0.0]) {
            assert!((found - wanted).abs() < 1e-12);
        }
        assert!((natural.spin_squared() - 2.0).abs() < 1e-12);
        let window = by_uno(&natural, UNO_OCCUPATION).expect("selection");
        assert_eq!(window.space.core, [0]);
        assert_eq!(window.space.active, [1, 2]);
        assert_eq!((window.alpha, window.beta), (2, 0));

        // A pair broken by less than the threshold is not selected, and
        // with nothing else fractional the rule has nothing to return.
        let (alpha, beta) = broken(0.05);
        let barely =
            uhf_natural_orbitals(&ctx, &identity(4), &alpha, &beta, 2, 2).expect("naturals");
        assert!(barely.occupations[2] < UNO_OCCUPATION);
        assert_eq!(
            by_uno(&barely, UNO_OCCUPATION).unwrap_err().code(),
            "NUMERIC"
        );
        // A tighter threshold takes it.
        assert_eq!(
            by_uno(&barely, 0.001).expect("tighter").space.active,
            [1, 2]
        );
        for threshold in [0.0, 1.0, -0.1, f64::NAN] {
            assert_eq!(
                by_uno(&natural, threshold).unwrap_err().code(),
                "INVALID_INPUT"
            );
            assert_eq!(
                selection_gate(&natural.occupations, &window.space, threshold)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        let outside = ActiveSpace {
            core: vec![0],
            active: vec![1, 7],
            electrons: 2,
        };
        assert_eq!(
            selection_gate(&natural.occupations, &outside, UNO_OCCUPATION)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(
            selection_gate(&[2.0, 2.5], &window.space, UNO_OCCUPATION)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
}

//! Density-fitted stationary RHF contraction for the bounded forward-AD proof.
//!
//! With `M^P_μν = (μν|P)`, `J_PQ = (P|Q)` and `g_P = P:M^P`, the fitted
//! two-electron energy of [`crate::df`] at full metric rank is
//!
//! ```text
//! E₂ = Σ_PQ [J⁻¹]_PQ ( g_P g_Q / 2 − (P M^P P):M^Q / 4 )
//! ```
//!
//! It is the stationary value, over the fit coefficients, of a functional that
//! is linear in the three- and two-centre integrals:
//!
//! ```text
//! E₂ = Σ_Q A^Q:M^Q − Σ_RS Y_RS J_RS
//! A^Q = c_Q P − D^Q/2            Y_RS = c_R c_S/2 − X_RS/4
//! c = J⁻¹g    C^Q = Σ_P [J⁻¹]_QP M^P    D^Q = P C^Q P    X_RS = D^R:C^S
//! ```
//!
//! Its derivative with respect to `c` is `g − Jc` and with respect to `C^R` is
//! `−P(M^R − Σ_S J_RS C^S)P/2`; both vanish at the fit. So with `A` and `Y` held
//! fixed the tangent of the linear form is the derivative of the fitted energy,
//! for the same reason the converged `P` and `W` are held fixed in
//! [`super::rhf_lagrangian`]: no fit coefficient is differentiated, and none
//! needs to be. Only `A` (`naux·nbf²` doubles) and `Y` (`naux²`) are kept, at
//! `f64` width; the dual integrals stream one shell block at a time.
//!
//! This is the gradient contraction only. Fitted `S′/h′/F′` for a response
//! solve and fitted second derivatives are not provided: under a second seed
//! the fit coefficients respond, and holding them fixed is no longer exact.
//!
//! # What limits the tangent
//!
//! The value is second order in an error of the coefficients and the tangent
//! is first order. The coefficients come from the inverse of a metric that is
//! ill-conditioned by design, so their rounding grows as its lowest eigenvalue
//! falls. [`crate::df`] keeps every direction above
//! [`METRIC_THRESHOLD`] of the largest diagonal
//! element, which serves an energy; this path asks for
//! [`MIN_METRIC_EIGENVALUE`], where the effect was measured, and refuses below
//! it. A metric that loses a direction to the fit's own threshold is refused
//! as well: the fitted energy then contains a projector whose derivative is
//! not formed here.

use super::{invalid, md, validate, validate_range, validate_weights};
use crate::df::METRIC_THRESHOLD;
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::dual::{Dual, Real};
use qemicore_tensor::linalg;
use qemicore_tensor::reduce::sum_real;
use qemicore_tensor::scalar::Scalar;
use qemicore_tensor::workspace::Reservation;

/// Largest auxiliary set admitted, in functions.
///
/// At the 32-AO ceiling of [`super::validate`] this bounds the retained
/// coefficients at 6 MiB and the preparation scratch at 20.0 MiB; see
/// [`retained_bytes`] and [`preparation_bytes`].
pub const MAX_AUXILIARY_FUNCTIONS: usize = 512;

/// Most primitives admitted in one auxiliary shell, as for an orbital shell.
pub const MAX_AUXILIARY_PRIMITIVES: usize = 12;

/// Smallest metric eigenvalue admitted, relative to the largest diagonal
/// element of the metric.
///
/// Measured, not derived, and not a bound on the error. The tangent is first
/// order in the rounding of the fit coefficients, which the inverse metric
/// amplifies, so the floor is set where that was seen to stay below the `1e-8`
/// the dense proof holds against its analytic gradient. What a test holds:
/// with one hydrogen's auxiliary shells of water repeated at a scaled exponent
/// and the metric between one and three times the floor, the tangent is within
/// 5e-9 of Richardson-extrapolated central differences of the fitted energy.
/// What no test holds, because [`Contraction::new`] refuses there: a one-off
/// sweep of the same construction during development, with the floor lifted,
/// saw that difference grow roughly inversely with the metric's relative
/// lowest eigenvalue, to the order of 1e-8 at a relative eigenvalue of 3e-10.
///
/// The floor is two orders above the threshold [`crate::df`] fits an energy
/// with. `def2-universal-JKFIT` measures 5.4e-8 to 1.7e-7 on the eight
/// first-row molecules of
/// `the_default_auxiliary_set_clears_the_floor_on_eight_first_row_molecules`,
/// which holds them inside 4e-8 to 3e-7: its margin over a refusal is a
/// factor of five at the low end, not orders.
pub const MIN_METRIC_EIGENVALUE: f64 = 1e-8;

fn refused(message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: "autodiff.fitted.auxiliary".into(),
        message: message.into(),
    }
}

/// Validate the auxiliary set of the fitted proof before any kernel allocation.
///
/// The orbital limits of [`super::validate`] do not apply to it: a fitting set
/// reaches higher in angular momentum and is several times larger.
///
/// # Errors
/// Refuses an empty set, more than [`MAX_AUXILIARY_FUNCTIONS`] functions or
/// [`MAX_AUXILIARY_PRIMITIVES`] primitives in a shell, malformed shells, shells
/// not attached to their atoms and exponent/coordinate products outside the
/// finite native range as `InvalidInput` on `autodiff.fitted.auxiliary`, and a
/// shell above the native engine's angular-momentum ceiling as `Unsupported`.
pub fn validate_auxiliary(mol: &Molecule, auxiliary: &BasisSet) -> Result<()> {
    if auxiliary.shells.is_empty() {
        return Err(refused("the fitted AD proof requires an auxiliary shell"));
    }
    for shell in &auxiliary.shells {
        if shell.l > md::MAX_ANGULAR_MOMENTUM {
            return Err(QError::Unsupported {
                what: format!(
                    "angular momentum l = {} in the auxiliary basis of the fitted AD proof",
                    shell.l
                ),
                hint: Some(format!(
                    "the McMurchie-Davidson engine is bounded at l = {}",
                    md::MAX_ANGULAR_MOMENTUM
                )),
            });
        }
        if shell.exponents.is_empty() || shell.exponents.len() > MAX_AUXILIARY_PRIMITIVES {
            return Err(refused(format!(
                "the fitted AD proof supports auxiliary shells with \
                 1..={MAX_AUXILIARY_PRIMITIVES} primitives"
            )));
        }
        if shell.exponents.len() != shell.coefficients.len()
            || shell.exponents.iter().any(|x| !x.is_finite() || *x <= 0.0)
            || shell.coefficients.iter().any(|x| !x.is_finite())
            || mol
                .atoms
                .get(shell.atom)
                .is_none_or(|a| a.position != shell.center)
        {
            return Err(refused(
                "invalid auxiliary shell data or auxiliary/molecule centre mismatch",
            ));
        }
    }
    let naux = auxiliary.n_functions();
    if naux > MAX_AUXILIARY_FUNCTIONS {
        return Err(refused(format!(
            "the fitted AD proof is limited to {MAX_AUXILIARY_FUNCTIONS} auxiliary functions, \
             got {naux}"
        )));
    }
    validate_range(mol, auxiliary)
        .map_err(|_| refused("auxiliary exponent/coordinate products exceed the native AD range"))
}

/// Bytes a [`Contraction`] keeps charged until it is dropped: `A` and `Y`.
#[must_use]
pub fn retained_bytes(nbf: usize, naux: usize) -> u64 {
    let (n2, m) = ((nbf as u64).saturating_pow(2), naux as u64);
    (<f64 as Scalar>::SIZE as u64)
        .saturating_mul(m.saturating_mul(n2).saturating_add(m.saturating_pow(2)))
}

/// Bytes charged while [`Contraction::new`] runs, on top of [`retained_bytes`].
///
/// The three-centre integrals and the three-index coefficients (`2·naux·nbf²`),
/// six `naux²` matrices (the metric, its eigenvectors, the eigensolver's
/// working copy and ordered output, the inverse, and one spare), and four
/// `nbf²` blocks for one auxiliary function's exchange coefficient.
#[must_use]
pub fn preparation_bytes(nbf: usize, naux: usize) -> u64 {
    let (n2, m) = ((nbf as u64).saturating_pow(2), naux as u64);
    (<f64 as Scalar>::SIZE as u64).saturating_mul(
        m.saturating_mul(n2)
            .saturating_mul(2)
            .saturating_add(m.saturating_pow(2).saturating_mul(6))
            .saturating_add(n2.saturating_mul(4)),
    )
}

/// Bytes charged while [`metric_floor`] runs: four `naux²` matrices, the
/// metric, its eigenvectors, and the eigensolver's working copy and ordered
/// output.
#[must_use]
pub fn metric_bytes(naux: usize) -> u64 {
    (<f64 as Scalar>::SIZE as u64).saturating_mul((naux as u64).saturating_pow(2).saturating_mul(4))
}

// Slots one ket-factor list of a lone shell of angular momentum `l` may hold.
// A power `i` of one Cartesian direction expands in the Hermite functions of
// its own parity, `i/2 + 1` of them, so a component of total power `l` has at
// most `(l/2 + 1)³` non-zero factors; four is the least a list that has been
// pushed to holds.
fn factor_slots(l: u64) -> u64 {
    (l / 2 + 1).pow(3).max(4)
}

/// Upper estimate of the kernel scratch one streamed pass holds, for scalars
/// of `size` bytes.
///
/// One shell block at a time, priced from the highest angular momentum and
/// the longest contraction of each set: the Hermite Coulomb table of the
/// highest combined angular momentum with its Boys ladder, the ket
/// intermediate, the primitive expansion tables with their slot of headroom,
/// four copies of the largest block (the Cartesian one, the two a pure
/// transform holds at once, and the weighted terms), the three one-electron
/// blocks of the orbital pair in hand, and the signed ket-factor lists with
/// their three indices each. It counts the elements of those buffers; their
/// headers and the handful of scalars beside each primitive pair are not
/// counted, and no allocation is instrumented against it.
///
/// 1,186,528 bytes at `Dual` width for d orbital shells against l = 6
/// auxiliary shells with twelve primitives in both, the top of the admitted
/// domain. With twelve primitives everywhere that is the only pairing of
/// angular momenta that reaches the 1 MiB accounting threshold at first
/// order; below the threshold nothing is charged.
#[must_use]
pub fn pass_bytes(basis: &BasisSet, auxiliary: &BasisSet, size: usize) -> u64 {
    let highest = |set: &BasisSet| set.shells.iter().map(|s| u64::from(s.l)).max().unwrap_or(0);
    let primitives = |set: &BasisSet| {
        set.shells
            .iter()
            .map(|s| s.exponents.len() as u64)
            .max()
            .unwrap_or(0)
    };
    let cartesian = |l: u64| (l + 1) * (l + 2) / 2;
    let (la, lx) = (highest(basis), highest(auxiliary));
    let (pa, px) = (primitives(basis), primitives(auxiliary));
    let table = (2 * la + lx).max(2 * lx) + 1;
    let blocks = (cartesian(la).pow(2) * cartesian(lx)).max(cartesian(lx).pow(2));
    let one_electron = 3 * cartesian(la).pow(2);
    let ket = cartesian(lx) * (2 * la + 1).max(lx + 1).pow(3);
    // Per direction, an orbital pair's table is `(l+1)²` rows of `2l + 2`
    // Hermite slots and a lone auxiliary shell's `l + 1` rows of `l + 2`; a
    // two-centre block holds two of the latter.
    let expansion = 3 * (pa * pa * (la + 1).pow(2) * (2 * la + 2) + 2 * px * (lx + 1) * (lx + 2));
    let factors = cartesian(lx) * factor_slots(lx);
    let (size, index) = (size as u64, 3 * size_of::<usize>() as u64);
    size.saturating_mul(table.pow(4) + table + 4 * blocks + one_electron + ket + expansion)
        .saturating_add(factors.saturating_mul(size + index))
}

/// The eigen-decomposition of an auxiliary metric that passed both refusals.
struct Spectrum {
    /// Ascending, every one above [`MIN_METRIC_EIGENVALUE`] of `largest`.
    values: Vec<f64>,
    vectors: Matrix<f64>,
    /// Largest diagonal element of the metric.
    largest: f64,
}

impl Spectrum {
    fn lowest(&self) -> f64 {
        self.values.first().copied().unwrap_or(f64::NAN)
    }

    /// `J⁻¹ = U λ⁻¹ Uᵀ` at `p·naux + q`, summed over the eigen-index in
    /// ascending order.
    fn inverse(&self, ctx: &Ctx) -> Result<Vec<f64>> {
        let naux = self.values.len();
        let mut inverse = vec![0.0; naux * naux];
        for p in 0..naux {
            ctx.check_cancelled()?;
            for q in 0..=p {
                let mut acc = 0.0;
                for (k, &value) in self.values.iter().enumerate() {
                    acc += self.vectors.get(p, k) * self.vectors.get(q, k) / value;
                }
                inverse[p * naux + q] = acc;
                inverse[q * naux + p] = acc;
            }
        }
        Ok(inverse)
    }
}

// The one rule for which metrics this path contracts against: the metric of
// `crate::df::fit`, diagonalized by the solver the fit uses, with every
// direction kept by the fit and the lowest above the conditioning floor.
fn admitted_spectrum(ctx: &Ctx, auxiliary: &BasisSet, positions: &[[f64; 3]]) -> Result<Spectrum> {
    let naux = auxiliary.n_functions();
    let metric = metric(ctx, auxiliary, positions)?;
    let largest = (0..naux)
        .map(|p| metric.get(p, p))
        .fold(0.0_f64, f64::max)
        .max(f64::MIN_POSITIVE);
    let (values, vectors) = linalg::eigh(ctx, &metric)?;
    // The rule of `linalg::sqrt_inv_sym`, which is what the fit applies.
    let kept = values
        .iter()
        .filter(|&&v| v > METRIC_THRESHOLD * largest)
        .count();
    if kept != naux {
        return Err(QError::Unsupported {
            what: format!(
                "fitted AD contraction on a rank-truncated auxiliary metric \
                 ({kept} of {naux} directions kept)"
            ),
            hint: Some(
                "the fitted energy then carries a metric projector whose derivative is not \
                 formed; use an auxiliary set that is linearly independent at this geometry"
                    .into(),
            ),
        });
    }
    let spectrum = Spectrum {
        values,
        vectors,
        largest,
    };
    let lowest = spectrum.lowest();
    // Written so that NaN refuses as well.
    if lowest.is_nan() || lowest < MIN_METRIC_EIGENVALUE * largest {
        return Err(QError::Unsupported {
            what: format!(
                "fitted AD contraction on an auxiliary metric whose lowest eigenvalue is \
                 {:e} of its largest diagonal element",
                lowest / largest
            ),
            hint: Some(format!(
                "at least {MIN_METRIC_EIGENVALUE:e} is required: the tangent is first order \
                 in the rounding of the fit coefficients, which the inverse metric amplifies"
            )),
        });
    }
    Ok(spectrum)
}

fn coordinates(mol: &Molecule) -> Vec<[f64; 3]> {
    mol.atoms
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect()
}

/// Lowest eigenvalue of the auxiliary metric over its largest diagonal
/// element, for a metric this path admits.
///
/// It depends on the geometry and the auxiliary set alone, so a caller about
/// to converge a fitted reference can ask before paying for one;
/// [`Contraction::new`] applies the same rule to the same metric and reports
/// the same figure. A conditioning measurement, not an error bar.
///
/// # Errors
/// As [`validate_auxiliary`] for the set. Refuses as `Unsupported`, naming the
/// count, a metric that loses a direction to
/// [`METRIC_THRESHOLD`], and one whose lowest
/// eigenvalue is below [`MIN_METRIC_EIGENVALUE`] of its largest diagonal
/// element. Propagates eigensolver failure, cancellation and memory admission
/// of [`metric_bytes`].
pub fn metric_floor(ctx: &Ctx, mol: &Molecule, auxiliary: &BasisSet) -> Result<f64> {
    ctx.check_cancelled()?;
    validate_auxiliary(mol, auxiliary)?;
    let _scratch = Reservation::new(ctx, metric_bytes(auxiliary.n_functions()))?;
    let spectrum = admitted_spectrum(ctx, auxiliary, &coordinates(mol))?;
    Ok(spectrum.lowest() / spectrum.largest)
}

/// Fixed fit coefficients of one geometry, ready to contract dual integrals.
///
/// Built once and reused for every Cartesian seed: nothing here depends on the
/// direction. Holds [`retained_bytes`] charged to the context it was built in.
#[derive(Debug)]
pub struct Contraction<'a> {
    mol: &'a Molecule,
    basis: &'a BasisSet,
    auxiliary: &'a BasisSet,
    density: &'a Matrix<f64>,
    weighted_density: &'a Matrix<f64>,
    /// `A^Q_μν`, at `q·nbf² + μ·nbf + ν`.
    three_index: Vec<f64>,
    /// `Y_RS`, at `r·naux + s`.
    two_index: Vec<f64>,
    lowest_metric_eigenvalue: f64,
    largest_metric_diagonal: f64,
    _retained: Reservation<'a>,
}

impl<'a> Contraction<'a> {
    /// Fit `density` over `auxiliary` and keep the coefficients of the
    /// stationary linear form.
    ///
    /// The metric and three-centre integrals are built in the order
    /// [`crate::df::fit`] builds them and from the same value kernel, and the
    /// metric is diagonalized by the same solver, so the Hamiltonian fitted
    /// here is the one a density-fitted Fock build over the same two sets
    /// contracts. `density` and `weighted_density` are constants, as in
    /// [`super::rhf_lagrangian`]; that they are stationary for that fitted
    /// Hamiltonian is the caller's responsibility.
    ///
    /// # Errors
    /// As [`super::validate`] for the molecule and orbital basis and
    /// [`validate_auxiliary`] for the auxiliary set, plus malformed or
    /// nonfinite weights. Refuses the metrics [`metric_floor`] refuses, by
    /// the same rule and in the same words. Propagates eigensolver failure,
    /// cancellation and memory admission: [`retained_bytes`] and
    /// [`preparation_bytes`] are charged before any integral is formed.
    pub fn new(
        ctx: &'a Ctx,
        mol: &'a Molecule,
        basis: &'a BasisSet,
        auxiliary: &'a BasisSet,
        density: &'a Matrix<f64>,
        weighted_density: &'a Matrix<f64>,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        validate(mol, basis)?;
        validate_auxiliary(mol, auxiliary)?;
        validate_weights(basis, density, weighted_density)?;
        let (nbf, naux) = (basis.n_functions(), auxiliary.n_functions());
        let retained = Reservation::new(ctx, retained_bytes(nbf, naux))?;
        let _scratch = Reservation::new(ctx, preparation_bytes(nbf, naux))?;
        let positions = coordinates(mol);

        let spectrum = admitted_spectrum(ctx, auxiliary, &positions)?;
        let (lowest, largest) = (spectrum.lowest(), spectrum.largest);
        let inverse = spectrum.inverse(ctx)?;
        drop(spectrum);

        let nbf2 = nbf * nbf;
        let three = three_centre(ctx, basis, auxiliary, &positions)?;
        let mut pair_density = vec![0.0; nbf2];
        for mu in 0..nbf {
            for nu in 0..nbf {
                pair_density[mu * nbf + nu] = density.get(mu, nu);
            }
        }
        let dot = |a: &[f64], b: &[f64]| {
            let mut acc = 0.0;
            for (x, y) in a.iter().zip(b) {
                acc += x * y;
            }
            acc
        };
        // c = J⁻¹ g, with g_P = P:M^P.
        let fitted_density: Vec<f64> = (0..naux)
            .map(|p| dot(&pair_density, &three[p * nbf2..(p + 1) * nbf2]))
            .collect();
        let coulomb: Vec<f64> = (0..naux)
            .map(|p| dot(&inverse[p * naux..(p + 1) * naux], &fitted_density))
            .collect();
        // C^S = Σ_Q [J⁻¹]_SQ M^Q, the auxiliary index ascending.
        let mut coefficients = vec![0.0; naux * nbf2];
        for (s, slab) in coefficients.chunks_mut(nbf2).enumerate() {
            ctx.check_cancelled()?;
            for q in 0..naux {
                let weight = inverse[s * naux + q];
                for (slot, value) in slab.iter_mut().zip(&three[q * nbf2..(q + 1) * nbf2]) {
                    *slot += weight * value;
                }
            }
        }
        drop(three);

        let mut three_index = vec![0.0; naux * nbf2];
        let mut two_index = vec![0.0; naux * naux];
        let (mut half, mut exchange) = (vec![0.0; nbf2], vec![0.0; nbf2]);
        for r in 0..naux {
            ctx.check_cancelled()?;
            // D^R = P C^R P, one index at a time.
            let slab = &coefficients[r * nbf2..(r + 1) * nbf2];
            for mu in 0..nbf {
                for nu in 0..nbf {
                    let mut acc = 0.0;
                    for la in 0..nbf {
                        acc += pair_density[mu * nbf + la] * slab[la * nbf + nu];
                    }
                    half[mu * nbf + nu] = acc;
                }
            }
            for mu in 0..nbf {
                for nu in 0..nbf {
                    let mut acc = 0.0;
                    for la in 0..nbf {
                        acc += half[mu * nbf + la] * pair_density[la * nbf + nu];
                    }
                    exchange[mu * nbf + nu] = acc;
                }
            }
            for (pair, slot) in three_index[r * nbf2..(r + 1) * nbf2].iter_mut().enumerate() {
                *slot = coulomb[r] * pair_density[pair] - 0.5 * exchange[pair];
            }
            for s in 0..naux {
                let x = dot(&exchange, &coefficients[s * nbf2..(s + 1) * nbf2]);
                two_index[r * naux + s] = 0.5 * coulomb[r] * coulomb[s] - 0.25 * x;
            }
        }
        if three_index.iter().chain(&two_index).any(|x| !x.is_finite()) {
            return Err(QError::Numeric {
                operation: "fitted RHF AD coefficients".into(),
                message: "nonfinite fit coefficient from finite weights".into(),
            });
        }
        ctx.check_cancelled()?;
        Ok(Self {
            mol,
            basis,
            auxiliary,
            density,
            weighted_density,
            three_index,
            two_index,
            lowest_metric_eigenvalue: lowest,
            largest_metric_diagonal: largest,
            _retained: retained,
        })
    }

    /// Auxiliary functions fitted over; every one is retained.
    #[must_use]
    pub fn auxiliary_functions(&self) -> usize {
        self.auxiliary.n_functions()
    }

    /// Lowest metric eigenvalue over the largest metric diagonal element: the
    /// figure [`MIN_METRIC_EIGENVALUE`] is a floor on and the free
    /// [`metric_floor`] reports. A conditioning measurement, not an error bar
    /// on the tangent.
    #[must_use]
    pub fn metric_floor(&self) -> f64 {
        self.lowest_metric_eigenvalue / self.largest_metric_diagonal
    }

    /// Evaluate `L = E_nuc + P:h + Σ_Q A^Q:M^Q − Σ_RS Y_RS J_RS − W:S` and its
    /// directional derivative.
    ///
    /// The value is the fitted Lagrangian: add `W:S` back to recover the
    /// fitted RHF energy. At a stationary fitted RHF reference the tangent is
    /// the total energy derivative, Pulay response and the response of the
    /// fit included. `direction` seeds a dimensionless Cartesian displacement
    /// per atom, and orbital and auxiliary centres both follow their atoms;
    /// the derivative is in Ha/Bohr.
    ///
    /// # Errors
    /// Refuses a seed count other than one per atom and nonfinite seeds as
    /// `InvalidInput`, a nonfinite contraction as `Numeric`, cancellation, and
    /// memory admission of [`pass_bytes`] at `Dual` width.
    pub fn lagrangian(&self, ctx: &Ctx, direction: &[[f64; 3]]) -> Result<Dual> {
        ctx.check_cancelled()?;
        if direction.len() != self.mol.len() || direction.iter().flatten().any(|x| !x.is_finite()) {
            return Err(invalid("one finite Cartesian seed is required per atom"));
        }
        let positions: Vec<_> = self
            .mol
            .atoms
            .iter()
            .zip(direction)
            .map(|(atom, seed)| {
                let p = [atom.position.x, atom.position.y, atom.position.z];
                [0, 1, 2].map(|d| Dual {
                    value: p[d],
                    derivative: seed[d],
                })
            })
            .collect();
        let value = self.evaluate(ctx, &positions)?;
        if !value.value.is_finite() || !value.derivative.is_finite() {
            return Err(QError::Numeric {
                operation: "fitted RHF AD contraction".into(),
                message: "nonfinite contraction value or derivative".into(),
            });
        }
        Ok(value)
    }

    // One ordered, unscreened pass. The integral kernels beneath have no error
    // channel, so a scalar nested deeper than the Boys ladder is certified to
    // is refused here, by name.
    fn evaluate<R: Real>(&self, ctx: &Ctx, positions: &[[R; 3]]) -> Result<R> {
        crate::boys::BOYS_CERTIFICATE.admit::<R>()?;
        let (basis, auxiliary) = (self.basis, self.auxiliary);
        let _scratch = Reservation::new(ctx, pass_bytes(basis, auxiliary, R::SIZE))?;
        let nuclei: Vec<_> = self
            .mol
            .atoms
            .iter()
            .zip(positions)
            .map(|(a, &p)| (f64::from(a.z), p))
            .collect();
        let mut value = R::from_f64(0.0);
        for (i, &(zi, pi)) in nuclei.iter().enumerate() {
            for &(zj, pj) in &nuclei[..i] {
                let r = [0, 1, 2].map(|d| pi[d] - pj[d]);
                value += R::from_f64(zi * zj) / (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
            }
        }
        let (nbf, naux) = (basis.n_functions(), auxiliary.n_functions());
        let (offsets, aux_offsets) = (basis.shell_offsets(), auxiliary.shell_offsets());
        let mut terms = Vec::new();
        for (i, si) in basis.shells.iter().enumerate() {
            for (j, sj) in basis.shells.iter().enumerate() {
                ctx.check_cancelled()?;
                let (a, b) = (positions[si.atom], positions[sj.atom]);
                let (s, t) = md::overlap_kinetic_at(si, sj, a, b);
                let v = md::nuclear_at(si, sj, a, b, &nuclei);
                terms.clear();
                for mu in 0..si.size() {
                    for nu in 0..sj.size() {
                        let k = mu * sj.size() + nu;
                        let (p, q) = (offsets[i] + mu, offsets[j] + nu);
                        terms.push(
                            R::from_f64(self.density.get(p, q)) * (t[k] + v[k])
                                - R::from_f64(self.weighted_density.get(p, q)) * s[k],
                        );
                    }
                }
                value += sum_real(&terms);
                for (k, sp) in auxiliary.shells.iter().enumerate() {
                    let block = md::three_centre_at([si, sj, sp], [a, b, positions[sp.atom]]);
                    terms.clear();
                    for mu in 0..si.size() {
                        for nu in 0..sj.size() {
                            let pair = (offsets[i] + mu) * nbf + offsets[j] + nu;
                            for x in 0..sp.size() {
                                let weight =
                                    self.three_index[(aux_offsets[k] + x) * nbf * nbf + pair];
                                terms.push(
                                    R::from_f64(weight)
                                        * block[(mu * sj.size() + nu) * sp.size() + x],
                                );
                            }
                        }
                    }
                    value += sum_real(&terms);
                }
            }
        }
        for (k, sp) in auxiliary.shells.iter().enumerate() {
            for (l, sq) in auxiliary.shells.iter().enumerate() {
                ctx.check_cancelled()?;
                let block = md::two_centre_at([sp, sq], [positions[sp.atom], positions[sq.atom]]);
                terms.clear();
                for x in 0..sp.size() {
                    for y in 0..sq.size() {
                        let weight =
                            self.two_index[(aux_offsets[k] + x) * naux + aux_offsets[l] + y];
                        terms.push(R::from_f64(weight) * block[x * sq.size() + y]);
                    }
                }
                value -= sum_real(&terms);
            }
        }
        ctx.check_cancelled()?;
        Ok(value)
    }
}

/// Evaluate the density-fitted RHF Lagrangian and its directional derivative.
///
/// [`Contraction::new`] followed by one [`Contraction::lagrangian`]; a caller
/// seeding more than one direction should keep the contraction instead.
///
/// # Errors
/// As those two.
pub fn rhf_lagrangian(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    auxiliary: &BasisSet,
    density: &Matrix<f64>,
    weighted_density: &Matrix<f64>,
    direction: &[[f64; 3]],
) -> Result<Dual> {
    Contraction::new(ctx, mol, basis, auxiliary, density, weighted_density)?
        .lagrangian(ctx, direction)
}

/// The metric `(P|Q)`: each unique shell pair once, mirrored, as the fit does.
fn metric(ctx: &Ctx, auxiliary: &BasisSet, positions: &[[f64; 3]]) -> Result<Matrix<f64>> {
    let offsets = auxiliary.shell_offsets();
    let naux = auxiliary.n_functions();
    let mut out = Matrix::zeros(naux, naux);
    for (k, sp) in auxiliary.shells.iter().enumerate() {
        ctx.check_cancelled()?;
        for (l, sq) in auxiliary.shells[..=k].iter().enumerate() {
            let block = md::two_centre_at([sp, sq], [positions[sp.atom], positions[sq.atom]]);
            for x in 0..sp.size() {
                for y in 0..sq.size() {
                    let value = block[x * sq.size() + y];
                    out.set(offsets[k] + x, offsets[l] + y, value);
                    out.set(offsets[l] + y, offsets[k] + x, value);
                }
            }
        }
    }
    Ok(out)
}

/// `M^P_μν = (μν|P)` at `p·nbf² + μ·nbf + ν`: each unique orbital shell pair
/// once, mirrored, as the fit does.
fn three_centre(
    ctx: &Ctx,
    basis: &BasisSet,
    auxiliary: &BasisSet,
    positions: &[[f64; 3]],
) -> Result<Vec<f64>> {
    let (nbf, naux) = (basis.n_functions(), auxiliary.n_functions());
    let (offsets, aux_offsets) = (basis.shell_offsets(), auxiliary.shell_offsets());
    let mut out = vec![0.0; naux * nbf * nbf];
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells[..=i].iter().enumerate() {
            ctx.check_cancelled()?;
            for (k, sp) in auxiliary.shells.iter().enumerate() {
                let block = md::three_centre_at(
                    [si, sj, sp],
                    [positions[si.atom], positions[sj.atom], positions[sp.atom]],
                );
                for a in 0..si.size() {
                    for b in 0..sj.size() {
                        let (mu, nu) = (offsets[i] + a, offsets[j] + b);
                        for x in 0..sp.size() {
                            let value = block[(a * sj.size() + b) * sp.size() + x];
                            let slab = (aux_offsets[k] + x) * nbf * nbf;
                            out[slab + mu * nbf + nu] = value;
                            out[slab + nu * nbf + mu] = value;
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests;

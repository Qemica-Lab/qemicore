//! The pure-vibrational Watson Hamiltonian as a typed operator.
//!
//! # What is represented
//!
//! In dimensionless normal coordinates, with every coefficient in cm⁻¹,
//!
//! ```text
//! H = Σ_i (ω_i/2)(p_i² + q_i²) + Σ_t c_t Π_m q_m^{n_tm}
//! ```
//!
//! The first sum is the kinetic energy and the harmonic potential, one term
//! per mode. The second is the anharmonic potential as a list of
//! [`Monomial`]s, each a coefficient and a power per participating mode, of
//! total degree at most four. A force constant `φ` over an index multiset
//! with multiplicities `n_m` contributes the monomial with
//! `c = φ / Π_m n_m!`: the unrestricted `(1/3!) Σ φ_ijk q_i q_j q_k` counts
//! each multiset `3!/Π n_m!` times.
//!
//! # What is not, and where that is recorded
//!
//! This is the `J = 0` Hamiltonian with the vibrational angular momentum
//! coupling and the Watson pseudopotential dropped; [`Hamiltonian::omitted`]
//! says so, and adds whatever the force field it was built from left out.
//! Linear molecules have a different Hamiltonian altogether and never reach
//! here ([`super::force_field`] refuses them).
//!
//! # The truncation is part of the operator
//!
//! Each mode carries a number of retained harmonic-oscillator levels `d_m`.
//! The matrices this type hands out are blocks of the exact operators in that
//! basis ([`super::ho`]), so [`super::vscf`], [`super::vci`] and
//! [`super::bosonic_resource`] all see the same finite operator — which is
//! what makes "the encoded Hamiltonian has the VCI spectrum" a statement that
//! can be tested rather than hoped for.

use qemicore_common::Result;
use qemicore_tensor::dense::Matrix;

use super::force_field::QuarticForceField;
use super::{MAX_MODES, OmittedTerm, ho, invalid};

/// Smallest number of levels per mode: fewer than two is not an oscillator.
pub const MIN_LEVELS: usize = 2;

/// Largest number of levels per mode.
///
/// A binary encoding of 64 levels is six qubits and its Pauli decomposition
/// 4096 strings per factor, which is where an exhaustive per-mode
/// decomposition stops being instant.
pub const MAX_LEVELS: usize = 64;

/// Largest total degree of an anharmonic monomial.
pub const MAX_DEGREE: usize = 4;

/// `coefficient · Π q_mode^power`, in cm⁻¹.
#[derive(Debug, Clone, PartialEq)]
pub struct Monomial {
    /// `(mode, power)` pairs, modes strictly ascending, every power at least 1.
    pub powers: Vec<(usize, usize)>,
    /// Coefficient in cm⁻¹.
    pub coefficient: f64,
}

/// The truncated pure-vibrational Hamiltonian.
#[derive(Debug, Clone, PartialEq)]
pub struct Hamiltonian {
    harmonic: Vec<f64>,
    terms: Vec<Monomial>,
    levels: Vec<usize>,
    omitted: Vec<OmittedTerm>,
}

impl Hamiltonian {
    /// A Hamiltonian from explicit terms.
    ///
    /// `levels` gives the retained levels of each mode. `omitted` should name
    /// what the caller's potential leaves out; the two kinetic omissions this
    /// operator always has are added here.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for no modes or more than
    /// [`MAX_MODES`], non-positive or non-finite frequencies, a level count
    /// outside [`MIN_LEVELS`]`..=`[`MAX_LEVELS`], or a monomial that names a
    /// mode twice or out of order, has a zero power, a total degree outside
    /// `1..=`[`MAX_DEGREE`], or a non-finite coefficient.
    pub fn new(
        harmonic: &[f64],
        terms: Vec<Monomial>,
        levels: &[usize],
        omitted: &[OmittedTerm],
    ) -> Result<Self> {
        let modes = harmonic.len();
        if modes == 0 || modes > MAX_MODES {
            return Err(invalid(
                "watson.harmonic",
                format!("expected 1..={MAX_MODES} modes, got {modes}"),
            ));
        }
        if harmonic.iter().any(|w| !w.is_finite() || *w <= 0.0) {
            return Err(invalid(
                "watson.harmonic",
                "every harmonic wavenumber must be positive and finite",
            ));
        }
        if levels.len() != modes
            || levels
                .iter()
                .any(|d| !(MIN_LEVELS..=MAX_LEVELS).contains(d))
        {
            return Err(invalid(
                "watson.levels",
                format!(
                    "expected one level count in {MIN_LEVELS}..={MAX_LEVELS} for each of \
                     {modes} modes"
                ),
            ));
        }
        for term in &terms {
            let ascending = term.powers.windows(2).all(|pair| pair[0].0 < pair[1].0);
            let degree: usize = term.powers.iter().map(|(_, power)| *power).sum();
            if term.powers.is_empty()
                || !ascending
                || term
                    .powers
                    .iter()
                    .any(|(mode, power)| *mode >= modes || *power == 0)
                || degree > MAX_DEGREE
                || !term.coefficient.is_finite()
            {
                return Err(invalid(
                    "watson.terms",
                    format!(
                        "a monomial needs strictly ascending modes below {modes}, positive \
                         powers summing to at most {MAX_DEGREE} and a finite coefficient; \
                         got {term:?}"
                    ),
                ));
            }
        }
        let mut omitted: Vec<_> = omitted
            .iter()
            .copied()
            .chain([
                OmittedTerm::VibrationalAngularMomentum,
                OmittedTerm::WatsonPseudopotential,
            ])
            .collect();
        omitted.sort_unstable();
        omitted.dedup();
        Ok(Self {
            harmonic: harmonic.to_vec(),
            terms,
            levels: levels.to_vec(),
            omitted,
        })
    }

    /// Number of modes.
    #[must_use]
    pub fn modes(&self) -> usize {
        self.harmonic.len()
    }

    /// Harmonic wavenumbers `ω_i` in cm⁻¹: the coefficient of
    /// `½(p_i² + q_i²)`.
    #[must_use]
    pub fn harmonic(&self) -> &[f64] {
        &self.harmonic
    }

    /// The anharmonic monomials.
    #[must_use]
    pub fn terms(&self) -> &[Monomial] {
        &self.terms
    }

    /// Retained harmonic-oscillator levels per mode.
    #[must_use]
    pub fn levels(&self) -> &[usize] {
        &self.levels
    }

    /// What the exact `J = 0` Hamiltonian contains and this operator does not.
    #[must_use]
    pub fn omitted(&self) -> &[OmittedTerm] {
        &self.omitted
    }

    /// The same operator with different retained levels.
    ///
    /// # Errors
    /// As [`Self::new`] for the level counts.
    pub fn with_levels(&self, levels: &[usize]) -> Result<Self> {
        Self::new(&self.harmonic, self.terms.clone(), levels, &self.omitted)
    }

    /// `P q^power P` for `mode`, in its retained harmonic-oscillator basis.
    ///
    /// # Panics
    /// If `mode` is out of range.
    #[must_use]
    pub fn position_power(&self, mode: usize, power: usize) -> Matrix<f64> {
        ho::position_power(self.levels[mode], power)
    }

    /// `(ω/2)(P p² P + P q² P)` for `mode`: the kinetic and harmonic part,
    /// diagonal with entries `ω(n + ½)`.
    ///
    /// # Panics
    /// If `mode` is out of range.
    #[must_use]
    pub fn harmonic_matrix(&self, mode: usize) -> Matrix<f64> {
        let d = self.levels[mode];
        let (p2, q2) = (ho::momentum_squared(d), ho::position_power(d, 2));
        let mut out = Matrix::zeros(d, d);
        for j in 0..d {
            for i in 0..d {
                out.set(
                    i,
                    j,
                    0.5 * self.harmonic[mode] * (p2.get(i, j) + q2.get(i, j)),
                );
            }
        }
        out
    }

    /// Number of anharmonic monomials coupling exactly `k` modes, for
    /// `k = 0..=`[`MAX_DEGREE`] (index 0 is always zero).
    #[must_use]
    pub fn coupling_counts(&self) -> [usize; MAX_DEGREE + 1] {
        let mut counts = [0; MAX_DEGREE + 1];
        for term in &self.terms {
            counts[term.powers.len()] += 1;
        }
        counts
    }
}

/// The Watson Hamiltonian of a quartic force field, with `levels[m]` retained
/// levels in mode `m`.
///
/// Constants that are exactly zero produce no term.
///
/// # Errors
/// As [`Hamiltonian::new`].
pub fn from_force_field(field: &QuarticForceField, levels: &[usize]) -> Result<Hamiltonian> {
    let mut terms = Vec::new();
    for (indices, value) in field.cubic_terms() {
        push(&mut terms, &indices, value);
    }
    for (indices, value) in field.quartic_terms() {
        push(&mut terms, &indices, value);
    }
    let mut omitted = vec![OmittedTerm::BeyondQuartic];
    if field.omitted_four_mode_quartic() > 0 {
        omitted.push(OmittedTerm::FourModeQuartic);
    }
    Hamiltonian::new(field.harmonic(), terms, levels, &omitted)
}

/// `φ` over an ascending index multiset becomes `φ / Π n_m!` times the monomial.
fn push(terms: &mut Vec<Monomial>, indices: &[usize], value: f64) {
    if value == 0.0 {
        return;
    }
    let mut powers: Vec<(usize, usize)> = Vec::new();
    for index in indices {
        match powers.last_mut() {
            Some((mode, power)) if mode == index => *power += 1,
            _ => powers.push((*index, 1)),
        }
    }
    let symmetry: usize = powers
        .iter()
        .map(|(_, power)| (1..=*power).product::<usize>())
        .product();
    terms.push(Monomial {
        powers,
        coefficient: value / symmetry as f64,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn force_constants_become_monomials_with_the_multiset_factor() {
        let field = QuarticForceField::new(
            &[1000.0, 1500.0, 2000.0],
            &[
                ([0, 0, 0], 6.0),
                ([0, 0, 1], 4.0),
                ([0, 1, 2], 5.0),
                ([1, 1, 1], 0.0),
            ],
            &[
                ([2, 2, 2, 2], 24.0),
                ([0, 0, 1, 1], 8.0),
                ([0, 1, 1, 1], 12.0),
                ([0, 1, 2, 2], 2.0),
            ],
        )
        .unwrap();
        let h = from_force_field(&field, &[4, 4, 4]).unwrap();
        let find = |powers: &[(usize, usize)]| {
            h.terms()
                .iter()
                .find(|t| t.powers == powers)
                .map(|t| t.coefficient)
        };
        assert_eq!(find(&[(0, 3)]), Some(1.0));
        assert_eq!(find(&[(0, 2), (1, 1)]), Some(2.0));
        assert_eq!(find(&[(0, 1), (1, 1), (2, 1)]), Some(5.0));
        assert_eq!(find(&[(2, 4)]), Some(1.0));
        assert_eq!(find(&[(0, 2), (1, 2)]), Some(2.0));
        assert_eq!(find(&[(0, 1), (1, 3)]), Some(2.0));
        assert_eq!(find(&[(0, 1), (1, 1), (2, 2)]), Some(1.0));
        assert_eq!(
            find(&[(1, 3)]),
            None,
            "an exactly zero constant has no term"
        );
        assert_eq!(h.coupling_counts(), [0, 2, 3, 2, 0]);
        assert_eq!(
            h.omitted(),
            [
                OmittedTerm::VibrationalAngularMomentum,
                OmittedTerm::WatsonPseudopotential,
                OmittedTerm::BeyondQuartic
            ]
        );
        let w = h.harmonic_matrix(1);
        for n in 0..4 {
            assert!((w.get(n, n) - 1500.0 * (n as f64 + 0.5)).abs() < 1e-9);
            for m in 0..n {
                assert!(w.get(m, n).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn malformed_operators_are_refused() {
        let term = |powers: &[(usize, usize)], coefficient| Monomial {
            powers: powers.to_vec(),
            coefficient,
        };
        let build = |terms: Vec<Monomial>, levels: &[usize]| {
            Hamiltonian::new(&[1.0, 2.0], terms, levels, &[])
        };
        assert!(build(vec![term(&[(0, 2), (1, 2)], 1.0)], &[2, 2]).is_ok());
        assert!(build(vec![], &[1, 2]).is_err());
        assert!(build(vec![], &[2, MAX_LEVELS + 1]).is_err());
        assert!(build(vec![], &[2]).is_err());
        assert!(build(vec![term(&[(1, 1), (0, 1)], 1.0)], &[2, 2]).is_err());
        assert!(build(vec![term(&[(0, 1), (0, 1)], 1.0)], &[2, 2]).is_err());
        assert!(build(vec![term(&[(0, 5)], 1.0)], &[2, 2]).is_err());
        assert!(build(vec![term(&[(0, 0)], 1.0)], &[2, 2]).is_err());
        assert!(build(vec![term(&[(2, 1)], 1.0)], &[2, 2]).is_err());
        assert!(build(vec![term(&[], 1.0)], &[2, 2]).is_err());
        assert!(build(vec![term(&[(0, 1)], f64::INFINITY)], &[2, 2]).is_err());
        assert!(Hamiltonian::new(&[0.0], vec![], &[2], &[]).is_err());
    }
}

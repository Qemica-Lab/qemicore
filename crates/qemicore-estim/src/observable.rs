//! Hermitian observables as real combinations of Pauli strings.
//!
//! Everything this crate estimates — a reduced-density-matrix element, an
//! energy, a force component, a spin expectation — is `c₀ + Σ_k c_k P_k` with
//! real `c_k` and distinct non-identity strings `P_k`. A complex quantity is
//! two such observables: the Hermitian and anti-Hermitian parts of an operator
//! `A = Σ a_k P_k` are `Σ Re(a_k) P_k` and `Σ Im(a_k) P_k`, because every
//! Pauli string is Hermitian.
//!
//! Keeping a property as one observable, and not as a contraction of
//! separately estimated elements, is what makes its error bar honest: the
//! terms of one observable that are measured in the same shot are correlated,
//! and the estimators evaluate the whole combination shot by shot.

use std::collections::BTreeMap;

use qemicore_common::{QError, Result};
use qemicore_ops::{Complex, PauliString, PauliSum};
use qemicore_sim::statevector::Statevector;

/// Largest imaginary part of a coefficient that [`Observable::from_pauli_sum`]
/// accepts as rounding; above it the sum is not Hermitian and is refused.
pub const IMAGINARY_TOLERANCE: f64 = 1e-12;

/// A value with the standard error of its estimator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Estimate {
    /// The estimate.
    pub value: f64,
    /// One standard deviation of the estimator, itself estimated from the
    /// same samples; zero for an exact value.
    pub standard_error: f64,
}

/// `c₀ + Σ_k c_k P_k` with real coefficients on a fixed register.
#[derive(Debug, Clone, PartialEq)]
pub struct Observable {
    qubits: usize,
    constant: f64,
    terms: Vec<(PauliString, f64)>,
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "observable".into(),
        message,
    }
}

/// Whether `string` acts only on the first `qubits` qubits.
pub(crate) fn within(qubits: usize, string: &PauliString) -> bool {
    qubits >= 64 || (string.x | string.z) >> qubits == 0
}

impl Observable {
    /// Build an observable from a constant and weighted strings.
    ///
    /// Repeated strings are summed, an identity string is folded into the
    /// constant, and a string whose coefficients sum to exactly zero is
    /// dropped. Nothing else is pruned.
    ///
    /// # Errors
    /// [`QError::Unsupported`] above 64 qubits; [`QError::InvalidInput`] for a
    /// non-finite coefficient or a string acting outside the register.
    pub fn new(qubits: usize, constant: f64, terms: &[(PauliString, f64)]) -> Result<Self> {
        if qubits > qemicore_ops::pauli::MAX_QUBITS {
            return Err(QError::Unsupported {
                what: format!("an observable on {qubits} qubits"),
                hint: Some("Pauli strings are two 64-bit masks".into()),
            });
        }
        let mut constant = constant;
        let mut map: BTreeMap<PauliString, f64> = BTreeMap::new();
        for (string, coefficient) in terms {
            if !coefficient.is_finite() {
                return Err(invalid(format!(
                    "the coefficient of {} is not finite",
                    string.label(qubits.min(64))
                )));
            }
            if !within(qubits, string) {
                return Err(invalid(format!(
                    "a string acts outside the register of {qubits} qubits"
                )));
            }
            if *string == PauliString::IDENTITY {
                constant += coefficient;
            } else {
                *map.entry(*string).or_insert(0.0) += coefficient;
            }
        }
        if !constant.is_finite() {
            return Err(invalid("the constant term is not finite".into()));
        }
        Ok(Self {
            qubits,
            constant,
            terms: map.into_iter().filter(|(_, c)| *c != 0.0).collect(),
        })
    }

    /// One Pauli string with coefficient one.
    ///
    /// # Errors
    /// As [`Observable::new`].
    pub fn from_string(qubits: usize, string: PauliString) -> Result<Self> {
        Self::new(qubits, 0.0, &[(string, 1.0)])
    }

    /// The observable a Hermitian Pauli sum denotes.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when a coefficient has an imaginary part above
    /// [`IMAGINARY_TOLERANCE`]: the sum is then not Hermitian, and its
    /// expectation value is not a real number an estimator can return.
    pub fn from_pauli_sum(sum: &PauliSum) -> Result<Self> {
        let worst = sum.max_imaginary();
        if worst > IMAGINARY_TOLERANCE {
            return Err(invalid(format!(
                "a coefficient has imaginary part {worst:e}; the operator is not Hermitian — \
                 split it into its Hermitian and anti-Hermitian parts with `hermitian_parts`"
            )));
        }
        let terms: Vec<(PauliString, f64)> = sum.terms().map(|(s, c)| (*s, c.re)).collect();
        Self::new(sum.qubits(), 0.0, &terms)
    }

    /// The Hermitian and anti-Hermitian parts of `A = Σ a_k P_k`, so that
    /// `⟨A⟩ = ⟨real⟩ + i⟨imaginary⟩`.
    ///
    /// # Errors
    /// As [`Observable::new`].
    pub fn hermitian_parts(sum: &PauliSum) -> Result<(Self, Self)> {
        let real: Vec<(PauliString, f64)> = sum.terms().map(|(s, c)| (*s, c.re)).collect();
        let imaginary: Vec<(PauliString, f64)> = sum.terms().map(|(s, c)| (*s, c.im)).collect();
        Ok((
            Self::new(sum.qubits(), 0.0, &real)?,
            Self::new(sum.qubits(), 0.0, &imaginary)?,
        ))
    }

    /// Number of qubits of the register.
    #[must_use]
    pub const fn qubits(&self) -> usize {
        self.qubits
    }

    /// The coefficient of the identity.
    #[must_use]
    pub const fn constant(&self) -> f64 {
        self.constant
    }

    /// The non-identity terms, in the canonical order of the strings.
    #[must_use]
    pub fn terms(&self) -> &[(PauliString, f64)] {
        &self.terms
    }

    /// `Σ_k |c_k|` over the non-identity terms: half the range of the
    /// observable's eigenvalues is at most this.
    #[must_use]
    pub fn one_norm(&self) -> f64 {
        self.terms.iter().fold(0.0, |acc, (_, c)| acc + c.abs())
    }

    /// `self + factor × other`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when the registers differ or `factor` is not
    /// finite.
    pub fn add_scaled(&self, factor: f64, other: &Self) -> Result<Self> {
        if self.qubits != other.qubits {
            return Err(invalid(format!(
                "observables on {} and {} qubits cannot be added",
                self.qubits, other.qubits
            )));
        }
        if !factor.is_finite() {
            return Err(invalid("a scale factor is not finite".into()));
        }
        let mut terms = self.terms.clone();
        terms.extend(other.terms.iter().map(|(s, c)| (*s, factor * c)));
        Self::new(
            self.qubits,
            factor.mul_add(other.constant, self.constant),
            &terms,
        )
    }

    /// The same observable as a Pauli sum.
    ///
    /// # Errors
    /// [`QError::Unsupported`] above 64 qubits.
    pub fn to_pauli_sum(&self) -> Result<PauliSum> {
        let mut sum = PauliSum::new(self.qubits)?;
        if self.constant != 0.0 {
            sum.add(PauliString::IDENTITY, Complex::real(self.constant));
        }
        for (string, coefficient) in &self.terms {
            sum.add(*string, Complex::real(*coefficient));
        }
        Ok(sum)
    }

    /// The exact expectation value in `state`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when the state is on a different register.
    pub fn exact(&self, state: &Statevector) -> Result<f64> {
        if state.qubits() != self.qubits {
            return Err(invalid(format!(
                "the observable is on {} qubits and the state on {}",
                self.qubits,
                state.qubits()
            )));
        }
        let mut total = self.constant;
        for (string, coefficient) in &self.terms {
            total += coefficient * state.expectation(string)?;
        }
        Ok(total)
    }
}

/// The distinct strings of a set of observables, and who uses each.
#[derive(Debug, Clone)]
pub struct TermIndex {
    /// Register size shared by every observable.
    pub qubits: usize,
    /// The distinct non-identity strings, in canonical order.
    pub strings: Vec<PauliString>,
    /// For each string, the observables that contain it and its coefficient
    /// there, in observable order.
    pub users: Vec<Vec<(u32, f64)>>,
    /// For each string, `Σ |c|` over the observables that contain it.
    pub weights: Vec<f64>,
    /// The constant term of each observable.
    pub constants: Vec<f64>,
}

impl TermIndex {
    /// Collect the distinct strings of `observables`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for an empty list or observables on different
    /// registers; [`QError::Unsupported`] for more than `u32::MAX` observables
    /// or more than `max_terms` distinct strings.
    pub fn new(observables: &[Observable], max_terms: usize) -> Result<Self> {
        let Some(first) = observables.first() else {
            return Err(invalid("there are no observables to estimate".into()));
        };
        let qubits = first.qubits;
        if u32::try_from(observables.len()).is_err() {
            return Err(QError::Unsupported {
                what: format!("{} observables in one estimate", observables.len()),
                hint: Some("the observable index is 32 bits".into()),
            });
        }
        let mut map: BTreeMap<PauliString, Vec<(u32, f64)>> = BTreeMap::new();
        for (o, observable) in (0u32..).zip(observables) {
            if observable.qubits != qubits {
                return Err(invalid(format!(
                    "observable {o} is on {} qubits and the first on {qubits}",
                    observable.qubits
                )));
            }
            for (string, coefficient) in &observable.terms {
                map.entry(*string).or_default().push((o, *coefficient));
            }
        }
        if map.len() > max_terms {
            return Err(QError::Unsupported {
                what: format!("{} distinct Pauli strings in one estimate", map.len()),
                hint: Some(format!(
                    "this estimator stops at {max_terms} distinct strings"
                )),
            });
        }
        let mut strings = Vec::with_capacity(map.len());
        let mut users = Vec::with_capacity(map.len());
        let mut weights = Vec::with_capacity(map.len());
        for (string, list) in map {
            weights.push(list.iter().fold(0.0, |acc, (_, c)| acc + c.abs()));
            strings.push(string);
            users.push(list);
        }
        Ok(Self {
            qubits,
            strings,
            users,
            weights,
            constants: observables.iter().map(|o| o.constant).collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_ops::Pauli;

    fn x(q: usize) -> PauliString {
        PauliString::single(q, Pauli::X)
    }

    #[test]
    fn construction_merges_folds_and_drops() {
        let o = Observable::new(
            2,
            1.0,
            &[
                (x(0), 0.5),
                (PauliString::IDENTITY, 0.25),
                (x(0), 0.25),
                (x(1), 2.0),
                (x(1), -2.0),
            ],
        )
        .unwrap();
        assert_eq!(o.terms(), &[(x(0), 0.75)]);
        assert!((o.constant() - 1.25).abs() < 1e-15);
        assert!((o.one_norm() - 0.75).abs() < 1e-15);
    }

    #[test]
    fn malformed_observables_are_refused() {
        assert!(Observable::new(65, 0.0, &[]).is_err());
        assert!(Observable::new(2, f64::NAN, &[]).is_err());
        assert!(Observable::new(2, 0.0, &[(x(0), f64::INFINITY)]).is_err());
        assert!(Observable::new(2, 0.0, &[(x(2), 1.0)]).is_err());
        let mut sum = PauliSum::new(1).unwrap();
        sum.add(x(0), Complex::new(1.0, 0.5));
        assert!(Observable::from_pauli_sum(&sum).is_err());
        let (re, im) = Observable::hermitian_parts(&sum).unwrap();
        assert_eq!(re.terms(), &[(x(0), 1.0)]);
        assert_eq!(im.terms(), &[(x(0), 0.5)]);
    }

    #[test]
    fn the_index_lists_each_string_once_with_its_users() {
        let a = Observable::new(2, 0.5, &[(x(0), 1.0), (x(1), -2.0)]).unwrap();
        let b = Observable::new(2, 0.0, &[(x(1), 3.0)]).unwrap();
        let index = TermIndex::new(&[a.clone(), b], 16).unwrap();
        assert_eq!(index.strings.len(), 2);
        let at = index.strings.iter().position(|s| *s == x(1)).unwrap();
        assert_eq!(index.users[at], vec![(0, -2.0), (1, 3.0)]);
        assert!((index.weights[at] - 5.0).abs() < 1e-15);
        assert_eq!(index.constants, vec![0.5, 0.0]);
        assert!(TermIndex::new(&[], 16).is_err());
        assert!(TermIndex::new(std::slice::from_ref(&a), 1).is_err());
        let other = Observable::new(3, 0.0, &[]).unwrap();
        assert!(TermIndex::new(&[a, other], 16).is_err());
    }
}

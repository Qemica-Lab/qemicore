//! Harmonic-oscillator configurations, and the quartic potential applied to
//! them without truncation.
//!
//! # Why a second representation of the same operator
//!
//! [`super::watson`] hands out `d × d` blocks of each one-mode operator, which
//! is what a dense diagonalisation wants and what makes [`super::vci`]
//! variational. Three newer consumers need the operator as a *rule* instead:
//!
//! - perturbation theory, whose first- and second-order states reach any
//!   configuration the cubic and quartic terms touch, with no level cut-off to
//!   choose ([`perturbed`]);
//! - the second-order (Van Vleck) coupling between two near-degenerate states,
//!   which is a sum over every state outside the model space ([`van_vleck`]);
//! - selected configuration interaction, whose space is grown one
//!   configuration at a time and never enumerated ([`super::selected_vci`]).
//!
//! All three apply a monomial `c Π q_m^{p_m}` to one configuration
//! `|n_1 … n_M⟩` and collect the configurations it reaches. The elements are
//! the exact `⟨n + d|q^p|n⟩` of the untruncated oscillator, obtained by
//! applying `q = (a + a†)/√2` `p` times to a single number state; restricted
//! to retained levels they are exactly the entries of
//! [`super::ho::position_power`], so a caller that filters by the same
//! per-mode level counts sees the same matrix as the dense code.
//!
//! # Determinism
//!
//! Sparse vectors are `BTreeMap`s keyed by occupation: every sum over a
//! vector runs in lexicographic order of configurations, so results do not
//! depend on hashing or on how a vector was assembled.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use qemicore_common::Result;

use super::force_field::QuarticForceField;
use super::numeric;
use super::watson::Monomial;

/// Quanta per mode.
pub(crate) type Config = Vec<u8>;

/// A sparse state: coefficient per configuration.
pub(crate) type Vector = BTreeMap<Config, f64>;

/// Highest power of `q` any operator here carries.
const MAX_POWER: usize = 4;

/// Number states for which `q^p` is tabulated once; above it the elements are
/// computed on demand.
const TABLE_LEVELS: usize = 96;

/// Highest occupation a configuration may reach.
pub(crate) const MAX_QUANTA_PER_MODE: usize = 250;

/// `coefficient · Π q_mode^power`, modes ascending.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Term {
    pub(crate) powers: Vec<(usize, usize)>,
    pub(crate) coefficient: f64,
}

/// `⟨n + d|q^p|n⟩` for every non-zero `d`, as `(d, value)` ascending in `d`.
fn q_power_exact(n: usize, power: usize) -> Vec<(i32, f64)> {
    // Offsets −p..=p held at index d + p.
    let width = 2 * power + 1;
    let mut current = vec![0.0; width];
    current[power] = 1.0;
    for _ in 0..power {
        let mut next = vec![0.0; width];
        for (slot, value) in current.iter().enumerate() {
            if *value == 0.0 {
                continue;
            }
            let Some(level) = (n + slot).checked_sub(power) else {
                continue;
            };
            let level = level as f64;
            if slot > 0 && level > 0.0 {
                next[slot - 1] += value * (0.5 * level).sqrt();
            }
            if slot + 1 < width {
                next[slot + 1] += value * (0.5 * (level + 1.0)).sqrt();
            }
        }
        current = next;
    }
    let offset = |slot: usize| {
        i32::try_from(slot).unwrap_or(i32::MAX) - i32::try_from(power).unwrap_or(i32::MAX)
    };
    current
        .iter()
        .enumerate()
        .filter(|(slot, value)| **value != 0.0 && n + slot >= power)
        .map(|(slot, value)| (offset(slot), *value))
        .collect()
}

/// Tabulated `⟨n + d|q^p|n⟩` for `n < TABLE_LEVELS`, `p ≤ MAX_POWER`.
fn table() -> &'static Vec<Vec<Vec<(i32, f64)>>> {
    static TABLE: OnceLock<Vec<Vec<Vec<(i32, f64)>>>> = OnceLock::new();
    TABLE.get_or_init(|| {
        (0..=MAX_POWER)
            .map(|p| (0..TABLE_LEVELS).map(|n| q_power_exact(n, p)).collect())
            .collect()
    })
}

/// `⟨n + d|q^p|n⟩` for every non-zero `d`.
pub(crate) fn q_power(n: usize, power: usize) -> std::borrow::Cow<'static, [(i32, f64)]> {
    if power <= MAX_POWER && n < TABLE_LEVELS {
        std::borrow::Cow::Borrowed(&table()[power][n])
    } else {
        std::borrow::Cow::Owned(q_power_exact(n, power))
    }
}

/// `φ` over an ascending index multiset as a monomial `φ / Π n_m!`.
pub(crate) fn term_of(indices: &[usize], value: f64) -> Term {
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
    Term {
        powers,
        coefficient: value / symmetry as f64,
    }
}

/// The quartic Watson potential split by degree, with its harmonic part.
#[derive(Debug, Clone)]
pub(crate) struct Potential {
    pub(crate) harmonic: Vec<f64>,
    pub(crate) cubic: Vec<Term>,
    pub(crate) quartic: Vec<Term>,
}

impl Potential {
    /// The potential of a force field; exactly zero constants make no term.
    pub(crate) fn from_field(field: &QuarticForceField) -> Self {
        let mut cubic = Vec::new();
        let mut quartic = Vec::new();
        for (indices, value) in field.cubic_terms() {
            if value != 0.0 {
                cubic.push(term_of(&indices, value));
            }
        }
        for (indices, value) in field.quartic_terms() {
            if value != 0.0 {
                quartic.push(term_of(&indices, value));
            }
        }
        Self {
            harmonic: field.harmonic().to_vec(),
            cubic,
            quartic,
        }
    }

    /// The potential of Watson monomials, split by total degree; terms of
    /// degree one or two go with the quartic list (they are first-order
    /// perturbations of the same parity class as the quartic terms only by
    /// accident, and no caller here builds them).
    pub(crate) fn from_monomials(harmonic: &[f64], terms: &[Monomial]) -> Self {
        let mut cubic = Vec::new();
        let mut quartic = Vec::new();
        for term in terms {
            let degree: usize = term.powers.iter().map(|(_, p)| *p).sum();
            let converted = Term {
                powers: term.powers.clone(),
                coefficient: term.coefficient,
            };
            if degree == 3 {
                cubic.push(converted);
            } else {
                quartic.push(converted);
            }
        }
        Self {
            harmonic: harmonic.to_vec(),
            cubic,
            quartic,
        }
    }

    /// Number of modes.
    pub(crate) fn modes(&self) -> usize {
        self.harmonic.len()
    }

    /// `Σ ω_m (n_m + ½)`, cm⁻¹.
    pub(crate) fn harmonic_energy(&self, config: &[u8]) -> f64 {
        let mut energy = 0.0;
        for (w, n) in self.harmonic.iter().zip(config) {
            energy += w * (f64::from(*n) + 0.5);
        }
        energy
    }

    /// `⟨n|H|n⟩` for the full Hamiltonian: the harmonic energy plus every
    /// monomial with only even powers.
    pub(crate) fn diagonal(&self, config: &[u8]) -> f64 {
        let mut value = self.harmonic_energy(config);
        for term in self.cubic.iter().chain(&self.quartic) {
            if term.powers.iter().any(|(_, p)| p % 2 == 1) {
                continue;
            }
            let mut product = term.coefficient;
            for (mode, power) in &term.powers {
                let elements = q_power(usize::from(config[*mode]), *power);
                product *= elements
                    .iter()
                    .find(|(d, _)| *d == 0)
                    .map_or(0.0, |(_, v)| *v);
            }
            value += product;
        }
        value
    }
}

/// Every configuration `terms` connect `ket` to, with its element, emitted in
/// a fixed order; configurations past [`MAX_QUANTA_PER_MODE`] are dropped.
pub(crate) fn apply(terms: &[Term], ket: &[u8], emit: &mut impl FnMut(&[u8], f64)) {
    let mut bra = ket.to_vec();
    for term in terms {
        descend(term, 0, term.coefficient, ket, &mut bra, emit);
    }
}

fn descend(
    term: &Term,
    position: usize,
    value: f64,
    ket: &[u8],
    bra: &mut Vec<u8>,
    emit: &mut impl FnMut(&[u8], f64),
) {
    let Some((mode, power)) = term.powers.get(position) else {
        emit(bra, value);
        return;
    };
    let n = ket[*mode];
    for (offset, element) in q_power(usize::from(n), *power).iter() {
        let level = i64::from(n) + i64::from(*offset);
        let Ok(level) = u8::try_from(level) else {
            continue;
        };
        if usize::from(level) > MAX_QUANTA_PER_MODE {
            continue;
        }
        bra[*mode] = level;
        descend(term, position + 1, value * element, ket, bra, emit);
    }
    bra[*mode] = ket[*mode];
}

/// `terms · v` as a sparse vector.
pub(crate) fn apply_vector(terms: &[Term], v: &Vector) -> Vector {
    let mut out = Vector::new();
    for (ket, coefficient) in v {
        apply(terms, ket, &mut |bra, element| {
            *out.entry(bra.to_vec()).or_insert(0.0) += coefficient * element;
        });
    }
    out
}

/// `⟨a|b⟩`.
pub(crate) fn dot(a: &Vector, b: &Vector) -> f64 {
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let mut sum = 0.0;
    for (config, value) in small {
        if let Some(other) = large.get(config) {
            sum += value * other;
        }
    }
    sum
}

/// A state through second order in Rayleigh–Schrödinger perturbation theory
/// with the harmonic oscillators as zeroth order, the cubic terms first order
/// and the quartic terms second order.
#[derive(Debug, Clone)]
pub(crate) struct Perturbed {
    /// The zeroth-order configuration, coefficient one.
    pub(crate) zeroth: Vector,
    /// `|n⁽¹⁾⟩ = Σ_k |k⟩ V₃,kn / (E_n − E_k)`.
    pub(crate) first: Vector,
    /// `|n⁽²⁾⟩`, including `−½ Σ_k |c_k⁽¹⁾|²` on `|n⟩` itself.
    pub(crate) second: Vector,
}

/// [`Perturbed`] for configuration `n`, with every term whose denominator
/// joins `n` to a configuration `k` for which `resonant(n, k)` holds left out.
///
/// Leaving a term out of the wavefunction is the deperturbation of the
/// intensity formulas: the coupling it carries is restored variationally by
/// the polyad, and keeping it here as well would count it twice and divide by
/// a near-zero gap.
///
/// # Errors
/// [`qemicore_common::QError::Numeric`] if a kept denominator is exactly
/// zero.
pub(crate) fn perturbed(
    potential: &Potential,
    n: &[u8],
    resonant: &dyn Fn(&[u8], &[u8]) -> bool,
) -> Result<Perturbed> {
    let energy = potential.harmonic_energy(n);
    let gap = |k: &[u8]| -> Result<f64> {
        let d = energy - potential.harmonic_energy(k);
        if d == 0.0 {
            return Err(numeric(
                "anharmonic perturbation theory",
                format!(
                    "configurations {n:?} and {k:?} are exactly degenerate at zeroth order and the \
                     coupling between them is not treated as a resonance"
                ),
            ));
        }
        Ok(d)
    };
    let mut zeroth = Vector::new();
    zeroth.insert(n.to_vec(), 1.0);
    let mut first = Vector::new();
    for (k, element) in apply_vector(&potential.cubic, &zeroth) {
        if k.as_slice() == n || element == 0.0 || resonant(n, &k) {
            continue;
        }
        let d = gap(&k)?;
        first.insert(k, element / d);
    }
    let mut second = Vector::new();
    let quartic = apply_vector(&potential.quartic, &zeroth);
    let cubic = apply_vector(&potential.cubic, &first);
    let mut targets: BTreeSet<&Config> = quartic.keys().collect();
    targets.extend(cubic.keys());
    for k in targets {
        if k.as_slice() == n || resonant(n, k) {
            continue;
        }
        let element = quartic.get(k).copied().unwrap_or(0.0) + cubic.get(k).copied().unwrap_or(0.0);
        if element == 0.0 {
            continue;
        }
        let d = gap(k)?;
        second.insert(k.clone(), element / d);
    }
    let mut norm = 0.0;
    for value in first.values() {
        norm += value * value;
    }
    if norm != 0.0 {
        *second.entry(n.to_vec()).or_insert(0.0) -= 0.5 * norm;
    }
    Ok(Perturbed {
        zeroth,
        first,
        second,
    })
}

/// `⟨left|O|right⟩` through second order for an operator given by order:
/// `operator[0]` of zeroth order, `[1]` first, `[2]` second.
pub(crate) fn transition_element(
    operator: [&[Term]; 3],
    left: &Perturbed,
    right: &Perturbed,
) -> f64 {
    let pieces = [&right.zeroth, &right.first, &right.second];
    let lefts = [&left.zeroth, &left.first, &left.second];
    let mut total = 0.0;
    for (order, terms) in operator.iter().enumerate() {
        if terms.is_empty() {
            continue;
        }
        for (right_order, piece) in pieces.iter().enumerate() {
            if order + right_order > 2 || piece.is_empty() {
                continue;
            }
            let applied = apply_vector(terms, piece);
            for (left_order, bra) in lefts.iter().enumerate() {
                if order + right_order + left_order > 2 {
                    continue;
                }
                total += dot(bra, &applied);
            }
        }
    }
    total
}

/// The second-order (Van Vleck) effective-Hamiltonian element between two
/// distinct configurations `a` and `b` of a model space, in cm⁻¹:
///
/// ```text
/// ⟨a|V₄|b⟩ + ½ Σ_{k ∉ P} ⟨a|V₃|k⟩⟨k|V₃|b⟩ [1/(E_a − E_k) + 1/(E_b − E_k)]
/// ```
///
/// with harmonic energies `E`. This is the coupling of the second-order
/// contact-transformed Hamiltonian, written as a sum over states instead of a
/// closed form, so the same function serves the 1–1 and 2–2 Darling–Dennison
/// couplings of every pair of levels and any other pair a polyad holds.
///
/// # Errors
/// [`qemicore_common::QError::Numeric`] if an intermediate state outside the
/// model space is exactly degenerate with `a` or `b`.
pub(crate) fn van_vleck(
    potential: &Potential,
    a: &[u8],
    b: &[u8],
    in_model: &dyn Fn(&[u8]) -> bool,
) -> Result<f64> {
    let mut ket = Vector::new();
    ket.insert(b.to_vec(), 1.0);
    let mut value = apply_vector(&potential.quartic, &ket)
        .get(a)
        .copied()
        .unwrap_or(0.0);
    let from_b = apply_vector(&potential.cubic, &ket);
    let mut bra = Vector::new();
    bra.insert(a.to_vec(), 1.0);
    let from_a = apply_vector(&potential.cubic, &bra);
    let (ea, eb) = (potential.harmonic_energy(a), potential.harmonic_energy(b));
    for (k, vb) in &from_b {
        let Some(va) = from_a.get(k) else {
            continue;
        };
        if in_model(k) {
            continue;
        }
        let ek = potential.harmonic_energy(k);
        let (da, db) = (ea - ek, eb - ek);
        if da == 0.0 || db == 0.0 {
            return Err(numeric(
                "anharmonic Van Vleck coupling",
                format!(
                    "intermediate configuration {k:?} is degenerate with {a:?} or {b:?} at zeroth \
                     order and lies outside the model space"
                ),
            ));
        }
        value += 0.5 * va * vb * (1.0 / da + 1.0 / db);
    }
    Ok(value)
}

/// A configuration from quanta, refusing occupations past
/// [`MAX_QUANTA_PER_MODE`].
///
/// # Errors
/// [`qemicore_common::QError::InvalidInput`] for an occupation too large to
/// store.
pub(crate) fn config(quanta: &[usize]) -> Result<Config> {
    quanta
        .iter()
        .map(|n| match u8::try_from(*n) {
            Ok(value) if *n <= MAX_QUANTA_PER_MODE => Ok(value),
            _ => Err(super::invalid(
                "anharmonic.quanta",
                format!("at most {MAX_QUANTA_PER_MODE} quanta per mode, got {n}"),
            )),
        })
        .collect()
}

/// Quanta of a configuration.
pub(crate) fn quanta(config: &[u8]) -> Vec<usize> {
    config.iter().map(|n| usize::from(*n)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anharmonic::ho;

    #[test]
    fn exact_elements_agree_with_the_dense_blocks() {
        let d = 10;
        for power in 0..=4 {
            let dense = ho::position_power(d, power);
            for n in 0..d {
                let sparse = q_power(n, power);
                for m in 0..d {
                    let found = sparse
                        .iter()
                        .find(|(offset, _)| {
                            usize::try_from(i64::try_from(n).unwrap() + i64::from(*offset)).ok()
                                == Some(m)
                        })
                        .map_or(0.0, |(_, v)| *v);
                    assert!(
                        (found - dense.get(m, n)).abs() < 1e-12,
                        "p={power} n={n} m={m}: {found} vs {}",
                        dense.get(m, n)
                    );
                }
            }
        }
        // Past the table the on-demand route gives the closed form ⟨n|q²|n⟩.
        let far = q_power(200, 2);
        let diagonal = far.iter().find(|(d, _)| *d == 0).unwrap().1;
        assert!((diagonal - 200.5).abs() < 1e-9);
    }

    /// A single cubic coupling `c q_0² q_1` between a fundamental and an
    /// overtone: the first-order coefficient is the matrix element over the
    /// gap, and the normalisation term restores unit norm to second order.
    #[test]
    fn first_order_coefficients_and_normalisation() {
        let potential = Potential {
            harmonic: vec![1000.0, 2100.0],
            cubic: vec![Term {
                powers: vec![(0, 2), (1, 1)],
                coefficient: 6.0,
            }],
            quartic: vec![],
        };
        let state = perturbed(&potential, &[0, 1], &|_, _| false).unwrap();
        // ⟨2,0|c q0² q1|0,1⟩ = c·(1/√2)·(1/√2).
        let element = 6.0 * 0.5_f64.sqrt() * 0.5_f64.sqrt();
        let coefficient = state.first[&vec![2, 0]];
        assert!((coefficient - element / (2100.0 - 2000.0)).abs() < 1e-12);
        let norm2 = 1.0
            + 2.0 * state.second[&vec![0, 1]]
            + state.first.values().map(|v| v * v).sum::<f64>();
        assert!((norm2 - 1.0).abs() < 1e-14);
        // Leaving the resonant partner out removes it.
        let resonant =
            |a: &[u8], b: &[u8]| (a == [0, 1] && b == [2, 0]) || (a == [2, 0] && b == [0, 1]);
        let deperturbed = perturbed(&potential, &[0, 1], &resonant).unwrap();
        assert!(!deperturbed.first.contains_key(&vec![2, 0]));
    }

    /// For two modes coupled only by `φ q_0³ q_1 / 6`, the 1–1 coupling between
    /// the fundamentals is `φ/8` and has no second-order cubic part.
    #[test]
    fn the_one_one_coupling_of_a_pure_quartic_is_closed_form() {
        let phi = 48.0;
        let potential = Potential {
            harmonic: vec![3000.0, 3010.0],
            cubic: vec![],
            quartic: vec![term_of(&[0, 0, 0, 1], phi)],
        };
        let k = van_vleck(&potential, &[1, 0], &[0, 1], &|_| false).unwrap();
        assert!((k - phi / 8.0).abs() < 1e-12, "{k}");
    }
}

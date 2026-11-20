//! A small vibrational configuration interaction on the Watson Hamiltonian.
//!
//! # The method
//!
//! The Hamiltonian of [`super::watson`] is diagonalized in a space of product
//! functions `|n_1 … n_M⟩`. The one-mode functions are either the
//! harmonic-oscillator functions of each mode or the modals of one converged
//! [`super::vscf`] state; the choice changes how fast the truncated space
//! converges, not what it converges to.
//!
//! The space is every configuration with
//!
//! - `n_m < d_m`, the retained levels of each mode ([`Hamiltonian::levels`]),
//! - `Σ n_m ≤` [`Settings::max_total_quanta`], and
//! - at most [`Settings::max_excited_modes`] modes with `n_m > 0`,
//!
//! and its size is refused above [`MAX_CONFIGURATIONS`] **before** anything is
//! allocated. The matrix is built exactly — every matrix element of every
//! monomial between retained configurations, no screening — and diagonalized
//! densely. "Small" is the honest word: this is the classical baseline that
//! the exponential growth of this space defeats, which is the reason the
//! bosonic simulation exists at all.
//!
//! # Assignments are reported with their weights, mixed or not
//!
//! Each state lists its largest configurations and their weights `c²`. A
//! state is labelled by the leading one, and the label is only as good as the
//! weight beside it: in a Fermi resonance a fundamental and an overtone share
//! two states at close to half each, and reporting the leading label alone
//! would name both states the same thing or hide one. Nothing here thresholds
//! or renames; [`State::contributions`] is the data.
//!
//! # Convergence is measured, as a sequence
//!
//! [`run`] repeats the calculation at the [`Settings::convergence_levels`]
//! values of the total-quanta limit ending at the requested one and reports
//! the lowest energies at each ([`Vci::convergence`]). The spaces are nested,
//! so by the Hylleraas–Undheim–MacDonald theorem the `k`-th eigenvalue can
//! only fall from one level to the next: the sequence approaches the limit of
//! the per-mode truncation from above, and the last step is a measured — not
//! bounded — indication of what remains. It says nothing about the per-mode
//! truncation `d_m` itself, which is converged by rebuilding the Hamiltonian
//! with more levels.

use std::collections::BTreeMap;

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::workspace::Reservation;

use super::vscf::Vscf;
use super::watson::Hamiltonian;
use super::{OmittedTerm, eigh_scaled, ho, invalid};

/// Hard ceiling on the number of configurations.
///
/// The matrix is dense: at this size it is 134 MB and its diagonalization a
/// few `10¹¹` floating-point operations. Past it the right tool is an
/// iterative eigensolver on a screened matrix, which this module is not.
pub const MAX_CONFIGURATIONS: usize = 4096;

/// How many configurations each state's assignment lists.
pub const REPORTED_CONTRIBUTIONS: usize = 4;

/// Controls for [`run`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Settings {
    /// Largest `Σ n_m` of a configuration.
    pub max_total_quanta: usize,
    /// Largest number of simultaneously excited modes in a configuration.
    /// Values at or above the mode count impose no restriction.
    pub max_excited_modes: usize,
    /// How many of the lowest states to report.
    pub states: usize,
    /// How many total-quanta limits, ending at `max_total_quanta`, the
    /// convergence sequence covers. One reports the final level alone.
    pub convergence_levels: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            max_total_quanta: 4,
            max_excited_modes: usize::MAX,
            states: 8,
            convergence_levels: 3,
        }
    }
}

/// The one-mode basis the configurations are products of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Basis {
    /// Harmonic-oscillator functions of each mode.
    Harmonic,
    /// The modals of one converged VSCF state.
    VscfModals,
}

/// One configuration's share of a state.
#[derive(Debug, Clone, PartialEq)]
pub struct Contribution {
    /// Quanta per mode, in the basis of [`Vci::basis`].
    pub occupation: Vec<usize>,
    /// Squared coefficient.
    pub weight: f64,
}

/// What a leading configuration is, read off its quanta.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Assignment {
    /// No quanta anywhere.
    Ground,
    /// One quantum in one mode.
    Fundamental {
        /// The excited mode.
        mode: usize,
    },
    /// Several quanta in one mode.
    Overtone {
        /// The excited mode.
        mode: usize,
        /// Its quanta.
        quanta: usize,
    },
    /// Quanta in more than one mode.
    Combination,
}

/// One eigenstate.
#[derive(Debug, Clone, PartialEq)]
pub struct State {
    /// Energy in cm⁻¹, including the zero-point energy.
    pub energy: f64,
    /// Energy above the lowest state, in cm⁻¹.
    pub excitation: f64,
    /// The largest configurations, by descending weight (ties by ascending
    /// occupation), at most [`REPORTED_CONTRIBUTIONS`] of them.
    pub contributions: Vec<Contribution>,
}

impl State {
    /// The largest configuration.
    ///
    /// # Panics
    /// Never for a state produced by [`run`], which always lists at least one.
    #[must_use]
    pub fn leading(&self) -> &Contribution {
        &self.contributions[0]
    }

    /// The label of the leading configuration. Read [`Self::leading`]'s
    /// weight before trusting it.
    #[must_use]
    pub fn assignment(&self) -> Assignment {
        let occupation = &self.leading().occupation;
        let excited: Vec<_> = occupation
            .iter()
            .enumerate()
            .filter(|(_, quanta)| **quanta > 0)
            .collect();
        match excited.as_slice() {
            [] => Assignment::Ground,
            [(mode, 1)] => Assignment::Fundamental { mode: *mode },
            [(mode, quanta)] => Assignment::Overtone {
                mode: *mode,
                quanta: **quanta,
            },
            _ => Assignment::Combination,
        }
    }
}

/// One step of the convergence sequence.
#[derive(Debug, Clone, PartialEq)]
pub struct Level {
    /// Total-quanta limit of this step.
    pub max_total_quanta: usize,
    /// Size of its configuration space.
    pub configurations: usize,
    /// Its lowest energies in cm⁻¹, ascending; as many as were requested and
    /// the space holds.
    pub energies: Vec<f64>,
}

/// A VCI calculation.
#[derive(Debug, Clone, PartialEq)]
pub struct Vci {
    /// The lowest states at the requested truncation.
    pub states: Vec<State>,
    /// Size of the final configuration space.
    pub configurations: usize,
    /// The one-mode basis.
    pub basis: Basis,
    /// Energies at each total-quanta limit, the requested one last.
    pub convergence: Vec<Level>,
    /// Largest change of a reported energy between the last two levels, in
    /// cm⁻¹; `None` with a single level. Measured, not a bound.
    pub last_change: Option<f64>,
    /// What the Hamiltonian does not contain.
    pub omitted: Vec<OmittedTerm>,
}

impl Vci {
    /// Indices into [`Self::states`] of the states whose leading configuration
    /// is the fundamental of `mode`. Empty or longer than one under strong
    /// mixing; both are information.
    #[must_use]
    pub fn fundamental(&self, mode: usize) -> Vec<usize> {
        self.states
            .iter()
            .enumerate()
            .filter(|(_, state)| state.assignment() == Assignment::Fundamental { mode })
            .map(|(index, _)| index)
            .collect()
    }
}

/// Number of configurations [`run`] would use, or `None` once the count
/// passes [`MAX_CONFIGURATIONS`].
#[must_use]
pub fn configuration_count(
    levels: &[usize],
    max_total_quanta: usize,
    max_excited_modes: usize,
) -> Option<usize> {
    // count[t][e]: partial configurations with t quanta in e excited modes.
    let total = max_total_quanta.min(levels.iter().map(|d| d.saturating_sub(1)).sum());
    let excited = max_excited_modes.min(levels.len());
    let mut count = vec![vec![0_usize; excited + 1]; total + 1];
    count[0][0] = 1;
    let mut sum = 1_usize;
    for &d in levels {
        let mut next = count.clone();
        for t in 0..=total {
            for e in 0..excited {
                if count[t][e] == 0 {
                    continue;
                }
                for quanta in 1..d.min(total - t + 1) {
                    let slot = &mut next[t + quanta][e + 1];
                    *slot = slot.saturating_add(count[t][e]);
                }
            }
        }
        count = next;
        // Every further mode can stay unexcited, so the running total never
        // falls: past the ceiling the answer is already known.
        sum = 0;
        for value in count.iter().flatten() {
            sum = sum.saturating_add(*value);
        }
        if sum > MAX_CONFIGURATIONS {
            return None;
        }
    }
    Some(sum)
}

/// Bytes [`run`] admits for a space of `configurations`: the matrix, the
/// eigenvectors and the eigensolver's copies.
#[must_use]
pub fn workspace_bytes(configurations: usize) -> u64 {
    let n = u64::try_from(configurations).unwrap_or(u64::MAX);
    n.saturating_mul(n).saturating_mul(4 * 8)
}

/// Diagonalize `hamiltonian` in the truncated configuration space.
///
/// With `reference` the one-mode basis is that VSCF state's modals, which
/// must have been converged for this Hamiltonian; without it, the
/// harmonic-oscillator functions.
///
/// # Errors
/// - [`qemicore_common::QError::InvalidInput`] for zero requested states or
///   convergence levels, a convergence sequence longer than the total-quanta
///   limit allows, a reference whose modals do not match the Hamiltonian, or a
///   configuration space above [`MAX_CONFIGURATIONS`].
/// - [`qemicore_common::QError::MemoryExceeded`] and
///   [`qemicore_common::QError::Cancelled`] from the context, and the
///   eigensolver's failures.
pub fn run(
    ctx: &Ctx,
    hamiltonian: &Hamiltonian,
    reference: Option<&Vscf>,
    settings: &Settings,
) -> Result<Vci> {
    ctx.check_cancelled()?;
    if settings.states == 0 || settings.convergence_levels == 0 {
        return Err(invalid(
            "vci.settings",
            "expected at least one reported state and one convergence level",
        ));
    }
    if settings.convergence_levels > settings.max_total_quanta + 1 {
        return Err(invalid(
            "vci.convergence_levels",
            format!(
                "{} levels ending at a total-quanta limit of {} would start below zero",
                settings.convergence_levels, settings.max_total_quanta
            ),
        ));
    }
    let Some(largest) = configuration_count(
        hamiltonian.levels(),
        settings.max_total_quanta,
        settings.max_excited_modes,
    ) else {
        return Err(invalid(
            "vci.truncation",
            format!(
                "the requested truncation holds more than {MAX_CONFIGURATIONS} configurations; \
                 lower the total-quanta limit, the excited-mode limit or the levels per mode"
            ),
        ));
    };
    let _memory = Reservation::new(ctx, workspace_bytes(largest))?;
    let stage = ctx.stage("vci");
    let ctx = &*stage;

    let operator = Operator::new(hamiltonian, reference)?;
    let first = settings.max_total_quanta + 1 - settings.convergence_levels;
    let mut convergence = Vec::with_capacity(settings.convergence_levels);
    let mut solved = None;
    for total in first..=settings.max_total_quanta {
        ctx.check_cancelled()?;
        let space = Space::new(hamiltonian.levels(), total, settings.max_excited_modes);
        let matrix = operator.matrix(ctx, &space)?;
        let (values, vectors) = eigh_scaled(ctx, &matrix)?;
        convergence.push(Level {
            max_total_quanta: total,
            configurations: space.len(),
            energies: values.iter().take(settings.states).copied().collect(),
        });
        solved = Some((space, values, vectors));
    }
    let (space, values, vectors) =
        solved.ok_or_else(|| invalid("vci.settings", "no convergence level was run"))?;

    let states = values
        .iter()
        .take(settings.states)
        .enumerate()
        .map(|(index, energy)| State {
            energy: *energy,
            excitation: energy - values[0],
            contributions: space.contributions(vectors.column(index)),
        })
        .collect();
    let last_change = match convergence.as_slice() {
        [.., previous, last] => Some(
            previous
                .energies
                .iter()
                .zip(&last.energies)
                .fold(0.0_f64, |largest, (a, b)| largest.max((a - b).abs())),
        ),
        _ => None,
    };
    Ok(Vci {
        states,
        configurations: space.len(),
        basis: if reference.is_some() {
            Basis::VscfModals
        } else {
            Basis::Harmonic
        },
        convergence,
        last_change,
        omitted: hamiltonian.omitted().to_vec(),
    })
}

/// The configuration space, in lexicographic order.
struct Space {
    configurations: Vec<Vec<usize>>,
    index: BTreeMap<Vec<usize>, usize>,
}

impl Space {
    fn new(levels: &[usize], max_total: usize, max_excited: usize) -> Self {
        let mut configurations = Vec::new();
        let mut current = vec![0; levels.len()];
        Self::extend(
            levels,
            0,
            max_total,
            max_excited,
            &mut current,
            &mut configurations,
        );
        let index = configurations
            .iter()
            .enumerate()
            .map(|(position, configuration)| (configuration.clone(), position))
            .collect();
        Self {
            configurations,
            index,
        }
    }

    fn extend(
        levels: &[usize],
        mode: usize,
        quanta_left: usize,
        excited_left: usize,
        current: &mut Vec<usize>,
        out: &mut Vec<Vec<usize>>,
    ) {
        if mode == levels.len() {
            out.push(current.clone());
            return;
        }
        let highest = if excited_left == 0 {
            0
        } else {
            quanta_left.min(levels[mode] - 1)
        };
        for quanta in 0..=highest {
            current[mode] = quanta;
            Self::extend(
                levels,
                mode + 1,
                quanta_left - quanta,
                excited_left - usize::from(quanta > 0),
                current,
                out,
            );
        }
        current[mode] = 0;
    }

    fn len(&self) -> usize {
        self.configurations.len()
    }

    /// The largest configurations of one eigenvector.
    fn contributions(&self, coefficients: &[f64]) -> Vec<Contribution> {
        let mut order: Vec<usize> = (0..coefficients.len()).collect();
        // Descending weight; the configuration index breaks ties, so the
        // listing is a function of the eigenvector alone.
        order.sort_by(|a, b| {
            let (wa, wb) = (coefficients[*a].powi(2), coefficients[*b].powi(2));
            wb.total_cmp(&wa).then(a.cmp(b))
        });
        order
            .into_iter()
            .take(REPORTED_CONTRIBUTIONS)
            .map(|index| Contribution {
                occupation: self.configurations[index].clone(),
                weight: coefficients[index].powi(2),
            })
            .collect()
    }
}

/// The Hamiltonian as a sum of products of one-mode matrices, in the chosen
/// one-mode basis.
struct Operator {
    products: Vec<Product>,
}

/// `Π_factor matrix[factor.mode]`, already scaled by its coefficient.
struct Product {
    /// `(mode, matrix)`, modes ascending; the first matrix carries the
    /// coefficient.
    factors: Vec<(usize, Matrix<f64>)>,
}

impl Operator {
    fn new(hamiltonian: &Hamiltonian, reference: Option<&Vscf>) -> Result<Self> {
        let modes = hamiltonian.modes();
        if let Some(vscf) = reference {
            let matches = vscf.modals.len() == modes
                && vscf
                    .modals
                    .iter()
                    .zip(hamiltonian.levels())
                    .all(|(modal, levels)| modal.rows() == *levels && modal.cols() == *levels);
            if !matches {
                return Err(invalid(
                    "vci.reference",
                    "the VSCF modals do not have this Hamiltonian's modes and levels",
                ));
            }
        }
        // Into the modal basis, symmetrized bitwise so the configuration
        // matrix is symmetric by construction.
        let transform = |mode: usize, matrix: Matrix<f64>| match reference {
            Some(vscf) => ho::congruence(&matrix, &vscf.modals[mode]),
            None => matrix,
        };
        let scaled = |matrix: &Matrix<f64>, factor: f64| {
            let mut out = matrix.clone();
            for j in 0..out.cols() {
                for i in 0..out.rows() {
                    out.set(i, j, factor * out.get(i, j));
                }
            }
            out
        };
        let mut products = Vec::with_capacity(modes + hamiltonian.terms().len());
        for mode in 0..modes {
            products.push(Product {
                factors: vec![(mode, transform(mode, hamiltonian.harmonic_matrix(mode)))],
            });
        }
        for term in hamiltonian.terms() {
            let mut factors = Vec::with_capacity(term.powers.len());
            for (position, (mode, power)) in term.powers.iter().enumerate() {
                let matrix = transform(*mode, hamiltonian.position_power(*mode, *power));
                factors.push((
                    *mode,
                    if position == 0 {
                        scaled(&matrix, term.coefficient)
                    } else {
                        matrix
                    },
                ));
            }
            products.push(Product { factors });
        }
        Ok(Self { products })
    }

    /// The dense configuration matrix: every element, no screening.
    fn matrix(&self, ctx: &Ctx, space: &Space) -> Result<Matrix<f64>> {
        let n = space.len();
        let mut matrix = Matrix::zeros(n, n);
        for (column, ket) in space.configurations.iter().enumerate() {
            ctx.check_cancelled()?;
            let mut bra = ket.clone();
            for product in &self.products {
                Self::apply(product, 0, 1.0, ket, &mut bra, &mut |target, value| {
                    if let Some(row) = space.index.get(target) {
                        matrix.set(*row, column, matrix.get(*row, column) + value);
                    }
                });
            }
        }
        // Symmetric already up to the order of a few multiplications; made
        // exactly so for the eigensolver.
        ho::symmetrize(&mut matrix);
        Ok(matrix)
    }

    /// Enumerate the bras one product connects `ket` to.
    fn apply(
        product: &Product,
        position: usize,
        value: f64,
        ket: &[usize],
        bra: &mut [usize],
        emit: &mut impl FnMut(&[usize], f64),
    ) {
        let Some((mode, matrix)) = product.factors.get(position) else {
            emit(bra, value);
            return;
        };
        for level in 0..matrix.rows() {
            let element = matrix.get(level, ket[*mode]);
            if element == 0.0 {
                continue;
            }
            bra[*mode] = level;
            Self::apply(product, position + 1, value * element, ket, bra, emit);
        }
        bra[*mode] = ket[*mode];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_count(levels: &[usize], total: usize, excited: usize) -> usize {
        Space::new(levels, total, excited).len()
    }

    #[test]
    fn the_count_agrees_with_enumeration_and_with_binomials() {
        // Unrestricted per mode, total ≤ T: C(M + T, T).
        assert_eq!(configuration_count(&[9, 9, 9], 4, usize::MAX), Some(35));
        assert_eq!(configuration_count(&[5; 4], 4, usize::MAX), Some(70));
        // Full product space.
        assert_eq!(configuration_count(&[4, 4, 2], 100, usize::MAX), Some(32));
        for (levels, total, excited) in [
            (vec![3, 4, 2], 3, 2),
            (vec![3, 3, 3, 3], 5, 1),
            (vec![2, 5, 3], 6, 3),
            (vec![4, 4], 0, 2),
            (vec![4, 4], 3, 0),
        ] {
            assert_eq!(
                configuration_count(&levels, total, excited),
                Some(brute_count(&levels, total, excited)),
                "{levels:?} {total} {excited}"
            );
        }
        assert_eq!(configuration_count(&[64; 12], 40, usize::MAX), None);
        assert_eq!(configuration_count(&[64; 64], usize::MAX, usize::MAX), None);
    }

    #[test]
    fn configurations_are_lexicographic_and_indexed() {
        let space = Space::new(&[2, 3], 2, usize::MAX);
        assert_eq!(
            space.configurations,
            vec![vec![0, 0], vec![0, 1], vec![0, 2], vec![1, 0], vec![1, 1]]
        );
        assert_eq!(space.index[&vec![1, 0]], 3);
        let one_mode = Space::new(&[3, 3], 4, 1);
        assert!(
            one_mode
                .configurations
                .iter()
                .all(|c| c[0] == 0 || c[1] == 0)
        );
        assert_eq!(one_mode.len(), 5);
    }

    #[test]
    fn assignments_follow_the_leading_configuration() {
        let state = |occupation: &[usize]| State {
            energy: 0.0,
            excitation: 0.0,
            contributions: vec![Contribution {
                occupation: occupation.to_vec(),
                weight: 1.0,
            }],
        };
        assert_eq!(state(&[0, 0]).assignment(), Assignment::Ground);
        assert_eq!(
            state(&[0, 1]).assignment(),
            Assignment::Fundamental { mode: 1 }
        );
        assert_eq!(
            state(&[3, 0]).assignment(),
            Assignment::Overtone { mode: 0, quanta: 3 }
        );
        assert_eq!(state(&[1, 1]).assignment(), Assignment::Combination);
    }
}

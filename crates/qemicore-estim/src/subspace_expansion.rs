//! Quantum subspace expansion: ground and excited states from Pauli
//! expectation values on one reference state.
//!
//! # The method
//!
//! With a reference `|ψ⟩` on the quantum computer and a pool of fermionic
//! excitation operators `O_i` (McClean, Kimchi-Schwartz, Carter and de Jong
//! 2017), the vectors `O_i|ψ⟩` span a subspace in which
//!
//! ```text
//! H_ij = ⟨ψ| O_i† H O_j |ψ⟩        S_ij = ⟨ψ| O_i† O_j |ψ⟩
//! ```
//!
//! are expectation values of Pauli sums in the reference state: no deeper
//! circuit than the state preparation, no ancilla and no controlled
//! evolution. `H c = E S c` then gives the lowest states of the subspace.
//! Each element is split into its Hermitian and anti-Hermitian parts and
//! every part is measured through the grouped-Pauli estimator of this crate
//! ([`crate::pauli_estimation`]), all elements sharing the same shots.
//!
//! # The pool, and what it can reach
//!
//! The pool always holds the identity. [`Pool`] adds the single excitations
//! `a†_p a_q`, `p ≠ q` — all of them, or only those within one spin (spin
//! orbital `2k` is α, `2k + 1` is β) — optionally the number operators
//! `a†_p a_p`, and optionally the doubles `a†_p a†_q a_s a_r` with `p < q`,
//! `r < s`, `{p,q} ≠ {r,s}`. The subspace is exactly
//! `span{ψ, O_i ψ}`, and a state outside it is not found however many shots
//! are taken:
//!
//! - singles on a determinant give that determinant and its singly excited
//!   ones. By Brillouin's theorem the ground Ritz value on a Hartree–Fock
//!   reference is the Hartree–Fock energy; correlation needs doubles.
//! - singles on a correlated reference reach the states one excitation away
//!   from *each* of its determinants. For minimal-basis H₂ in its exact
//!   ground state that is the ground state, the triplet and the open-shell
//!   singlet, exactly — and **not** the doubly excited singlet, which needs
//!   the number operators (they separate the two closed-shell determinants)
//!   or the doubles.
//! - spin-conserving operators stay in the reference's `S_z` sector: the
//!   `M_s = ±1` components of a triplet need the spin-flip singles.
//!
//! A pool on a correlated reference is linearly dependent as a rule (two
//! operators can produce the same determinant), so the overlap matrix is
//! singular by construction and the thresholding of [`crate::subspace`] is
//! part of the method, not a safeguard. Its report is returned whole.
//!
//! # Noise
//!
//! In sampled mode every element has the standard error the estimator
//! reports, and [`Output::sampling_errors`] holds the first-order bound of
//! [`crate::subspace`] for every Ritz value. Elements share shots and are
//! correlated; the bound is the one that holds whatever the correlation.
//! Whether the subspace holds the state asked for is not something the
//! sampling error says anything about.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::pauli::PRUNE_THRESHOLD;
use qemicore_ops::{Complex, PauliString, PauliSum, jordan_wigner};
use qemicore_tensor::dense::Matrix;
use rayon::prelude::*;

use crate::observable::Observable;
use crate::pauli_estimation;
use crate::solver::{Assurance, Cost, Overlap, Solution, System};
use crate::subspace::{self, Solved};

/// Largest pool: the dimension of the generalised eigenproblem.
pub const MAX_OPERATORS: usize = subspace::MAX_DIMENSION;

/// Largest register the operator products are formed on.
pub const MAX_QUBITS: usize = 16;

/// Which excitation operators the pool holds besides the identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pool {
    /// Keep only excitations that conserve `S_z`.
    pub spin_conserving: bool,
    /// Add the number operators `a†_p a_p`.
    pub diagonal: bool,
    /// Add the double excitations.
    pub doubles: bool,
}

impl Default for Pool {
    fn default() -> Self {
        Self {
            spin_conserving: true,
            diagonal: false,
            doubles: false,
        }
    }
}

/// How the matrix elements are read.
#[derive(Debug, Clone, PartialEq)]
pub enum Readout {
    /// Exact expectation values.
    Exact,
    /// The grouped-Pauli estimator with these options; its `shots` are the
    /// total over all measurement settings.
    Sampled(pauli_estimation::Options),
}

/// How to expand and solve.
#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    /// The excitation pool.
    pub pool: Pool,
    /// Exact or sampled matrix elements.
    pub readout: Readout,
    /// Relative threshold on the eigenvalues of the overlap matrix.
    pub threshold: f64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            pool: Pool::default(),
            readout: Readout::Exact,
            threshold: subspace::DEFAULT_THRESHOLD,
        }
    }
}

/// One operator of the pool.
#[derive(Debug, Clone, PartialEq)]
pub struct Excitation {
    /// Spin orbitals created, ascending; empty for the identity.
    pub creators: Vec<usize>,
    /// Spin orbitals annihilated, ascending.
    pub annihilators: Vec<usize>,
    /// `a†_{p} (a†_{q}) (a_{s}) a_{r}` as a Pauli sum under Jordan–Wigner.
    pub operator: PauliSum,
}

/// What a subspace expansion returns.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    /// The lowest Ritz value in the common solver shape.
    pub solution: Solution,
    /// Every Ritz value at the chosen threshold, ascending.
    pub energies: Vec<f64>,
    /// `energies[k] − energies[0]`.
    pub excitation_energies: Vec<f64>,
    /// The pool, identity first.
    pub pool: Vec<Excitation>,
    /// The measured Hamiltonian matrix.
    pub hamiltonian: Matrix<Complex>,
    /// The measured overlap matrix.
    pub overlap: Matrix<Complex>,
    /// The thresholded solve and its regularisation report.
    pub solved: Solved,
    /// First-order bounds on the standard deviation of each Ritz value from
    /// shot noise; `None` with exact matrix elements.
    pub sampling_errors: Option<Vec<f64>>,
}

fn adjoint(operator: &PauliSum) -> Result<PauliSum> {
    let mut out = PauliSum::new(operator.qubits())?;
    for (string, c) in operator.terms() {
        out.add(*string, c.conj());
    }
    Ok(out)
}

/// The pool `pool` names on `qubits` spin orbitals, identity first, then
/// singles in ascending `(p, q)`, number operators, and doubles in ascending
/// `(p, q, r, s)`.
///
/// # Errors
/// [`QError::Unsupported`] above [`MAX_QUBITS`] or when the pool would hold
/// more than [`MAX_OPERATORS`] operators.
pub fn excitations(qubits: usize, pool: Pool) -> Result<Vec<Excitation>> {
    if qubits > MAX_QUBITS {
        return Err(QError::Unsupported {
            what: format!("a subspace expansion on {qubits} spin orbitals"),
            hint: Some(format!(
                "operator products are formed up to {MAX_QUBITS} qubits"
            )),
        });
    }
    let spin = |orbital: usize| orbital % 2;
    let mut labels: Vec<(Vec<usize>, Vec<usize>)> = vec![(Vec::new(), Vec::new())];
    for p in 0..qubits {
        for q in 0..qubits {
            if p != q && (!pool.spin_conserving || spin(p) == spin(q)) {
                labels.push((vec![p], vec![q]));
            }
        }
    }
    if pool.diagonal {
        labels.extend((0..qubits).map(|p| (vec![p], vec![p])));
    }
    if pool.doubles {
        for p in 0..qubits {
            for q in p + 1..qubits {
                for r in 0..qubits {
                    for s in r + 1..qubits {
                        let conserved = spin(p) + spin(q) == spin(r) + spin(s);
                        if (p, q) != (r, s) && (!pool.spin_conserving || conserved) {
                            labels.push((vec![p, q], vec![r, s]));
                        }
                    }
                }
            }
        }
    }
    if labels.len() > MAX_OPERATORS {
        return Err(QError::Unsupported {
            what: format!("a pool of {} operators", labels.len()),
            hint: Some(format!(
                "subspace expansions stop at {MAX_OPERATORS} operators; restrict the pool"
            )),
        });
    }
    labels
        .into_iter()
        .map(|(creators, annihilators)| {
            let mut operator = PauliSum::new(qubits)?;
            operator.add(PauliString::IDENTITY, Complex::ONE);
            // a†_p a†_q a_s a_r: creators in ascending order from the left,
            // annihilators in descending order.
            for &p in &creators {
                operator = operator.mul(&jordan_wigner::ladder(qubits, p, true)?);
            }
            for &r in annihilators.iter().rev() {
                operator = operator.mul(&jordan_wigner::ladder(qubits, r, false)?);
            }
            operator.prune(PRUNE_THRESHOLD);
            Ok(Excitation {
                creators,
                annihilators,
                operator,
            })
        })
        .collect()
}

/// Where the two Hermitian parts of one matrix element sit among the
/// observables handed to the estimator; `None` for a part with no strings,
/// whose value is its constant.
struct Slot {
    parts: [(Option<usize>, f64); 2],
}

struct Elements {
    observables: Vec<Observable>,
    bytes: u64,
}

impl Elements {
    fn push(&mut self, ctx: &Ctx, sum: &PauliSum) -> Result<Slot> {
        let (real, imaginary) = Observable::hermitian_parts(sum)?;
        let mut parts = [(None, 0.0); 2];
        for (slot, part) in [real, imaginary].into_iter().enumerate() {
            parts[slot].1 = part.constant();
            if !part.terms().is_empty() {
                self.bytes += 24 * part.terms().len() as u64 + 64;
                ctx.memory().check(self.bytes)?;
                parts[slot].0 = Some(self.observables.len());
                self.observables.push(part);
            }
        }
        Ok(Slot { parts })
    }
}

/// The observables of every element `i ≤ j` of both matrices.
type Slots = Vec<(usize, usize, Slot, Slot)>;

fn build_elements(ctx: &Ctx, system: &System, pool: &[Excitation]) -> Result<(Elements, Slots)> {
    let adjoints: Vec<PauliSum> = pool
        .iter()
        .map(|e| adjoint(&e.operator))
        .collect::<Result<_>>()?;
    let mut elements = Elements {
        observables: Vec::new(),
        bytes: 0,
    };
    let mut slots = Vec::with_capacity(pool.len() * (pool.len() + 1) / 2);
    for (j, right) in pool.iter().enumerate() {
        ctx.check_cancelled()?;
        let applied = system.hamiltonian().mul(&right.operator);
        for (i, left) in adjoints.iter().enumerate().take(j + 1) {
            let mut h = left.mul(&applied);
            h.prune(PRUNE_THRESHOLD);
            let mut s = left.mul(&right.operator);
            s.prune(PRUNE_THRESHOLD);
            slots.push((i, j, elements.push(ctx, &h)?, elements.push(ctx, &s)?));
        }
    }
    Ok((elements, slots))
}

/// The two matrices and the standard deviations of their elements.
struct Measured {
    h: Matrix<Complex>,
    s: Matrix<Complex>,
    sigma_h: Matrix<f64>,
    sigma_s: Matrix<f64>,
}

/// Fill the Hermitian matrices from the `(value, standard error)` of every
/// observable.
fn assemble(k: usize, slots: &Slots, measured: &[(f64, f64)]) -> Measured {
    let element = |slot: &Slot| {
        let part = |index: usize| match slot.parts[index] {
            (Some(at), _) => measured[at],
            (None, constant) => (constant, 0.0),
        };
        let ((re, re_error), (im, im_error)) = (part(0), part(1));
        (Complex::new(re, im), re_error.hypot(im_error))
    };
    let mut out = Measured {
        h: Matrix::zeros(k, k),
        s: Matrix::zeros(k, k),
        sigma_h: Matrix::zeros(k, k),
        sigma_s: Matrix::zeros(k, k),
    };
    for (i, j, h_slot, s_slot) in slots {
        let (i, j) = (*i, *j);
        let ((h_value, h_error), (s_value, s_error)) = (element(h_slot), element(s_slot));
        if i == j {
            out.h.set(i, i, Complex::real(h_value.re));
            out.s.set(i, i, Complex::real(s_value.re));
        } else {
            out.h.set(i, j, h_value);
            out.h.set(j, i, h_value.conj());
            out.s.set(i, j, s_value);
            out.s.set(j, i, s_value.conj());
        }
        for (sigma, error) in [(&mut out.sigma_h, h_error), (&mut out.sigma_s, s_error)] {
            sigma.set(i, j, error);
            sigma.set(j, i, error);
        }
    }
    out
}

/// Expand the initial state of `system` with the pool and solve the
/// thresholded generalised eigenproblem.
///
/// # Errors
/// As [`excitations`]; the refusals of [`pauli_estimation::run`] in sampled
/// mode and of [`subspace::solve`]; [`QError::MemoryExceeded`] when the
/// observables of the matrix elements do not fit the budget;
/// [`QError::Cancelled`].
pub fn run(ctx: &Ctx, system: &System, options: &Options) -> Result<Output> {
    let pool = excitations(system.qubits(), options.pool)?;
    let state = system.state();
    let (elements, slots) = build_elements(ctx, system, &pool)?;
    // (value, standard error) of every observable.
    let mut cost = Cost::default();
    let measured: Vec<(f64, f64)> = match &options.readout {
        // An observable a thread: each value is the one the serial loop
        // read, and the first refusal in the order of the observables is the
        // one returned. (One thread took 18 s for the 4692 observables of
        // twelve qubits, every string a sweep of the state.)
        Readout::Exact => elements
            .observables
            .par_iter()
            .map(|o| Ok((o.exact(state)?, 0.0)))
            .collect::<Vec<Result<_>>>()
            .into_iter()
            .collect::<Result<_>>()?,
        Readout::Sampled(estimator) => {
            let report = pauli_estimation::run(ctx, state, &elements.observables, estimator)?;
            cost.circuits = report.plan.groups() as u64;
            cost.repetitions = report.sample.total_shots as u64;
            report
                .sample
                .estimates
                .iter()
                .map(|e| (e.value, e.standard_error))
                .collect()
        }
    };
    let matrices = assemble(pool.len(), &slots, &measured);
    let solved = subspace::solve(ctx, &matrices.h, &matrices.s, options.threshold)?;
    let sampling_errors = match options.readout {
        Readout::Exact => None,
        Readout::Sampled(_) => Some(
            (0..solved.kept)
                .map(|state| solved.first_order_error(state, &matrices.sigma_h, &matrices.sigma_s))
                .collect::<Result<Vec<_>>>()?,
        ),
    };
    let energies = solved.energies.clone();
    let solution = Solution {
        method: "quantum subspace expansion",
        energy: energies[0],
        error: sampling_errors.as_ref().map(|e| e[0]),
        failure_probability: None,
        assurance: if sampling_errors.is_some() {
            Assurance::Estimate
        } else {
            Assurance::Heuristic
        },
        cost,
        overlap: Overlap::Nonzero,
        trotter: None,
        classical: system.classical()?,
    };
    Ok(Output {
        solution,
        excitation_energies: energies.iter().map(|e| e - energies[0]).collect(),
        energies,
        pool,
        hamiltonian: matrices.h,
        overlap: matrices.s,
        solved,
        sampling_errors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pool_is_counted_as_documented() {
        // Four spin orbitals. Spin-conserving singles: two per spin pair of
        // distinct orbitals, 2 · 2 = 4; all singles 4 · 3 = 12.
        let count = |pool| excitations(4, pool).unwrap().len();
        assert_eq!(count(Pool::default()), 1 + 4);
        let all = Pool {
            spin_conserving: false,
            ..Pool::default()
        };
        assert_eq!(count(all), 1 + 12);
        let diagonal = Pool {
            diagonal: true,
            ..Pool::default()
        };
        assert_eq!(count(diagonal), 1 + 4 + 4);
        // Doubles: 6 pairs squared minus the 6 diagonal ones.
        let doubles = Pool {
            spin_conserving: false,
            diagonal: false,
            doubles: true,
        };
        assert_eq!(count(doubles), 1 + 12 + 30);
        let pool = excitations(4, Pool::default()).unwrap();
        assert!(pool[0].creators.is_empty());
        assert_eq!((pool[1].creators[0], pool[1].annihilators[0]), (0, 2));
        // a†₀a₂ is the adjoint of a†₂a₀.
        let back = pool
            .iter()
            .find(|e| e.creators == [2] && e.annihilators == [0])
            .unwrap();
        assert_eq!(adjoint(&pool[1].operator).unwrap(), back.operator);
        assert!(excitations(MAX_QUBITS + 1, Pool::default()).is_err());
        assert!(excitations(8, doubles).is_err());
    }
}

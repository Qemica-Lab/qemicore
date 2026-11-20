//! Real-time evolution *run*, not only costed: the product-formula step
//! count of [`crate::dynamics`] checked by executing the circuit it licenses.
//!
//! # What is checked
//!
//! [`crate::dynamics::run`] bounds the operator-norm error of a product
//! formula from the commutators of the Hamiltonian's terms (Childs, Su, Tran,
//! Wiebe and Zhu 2021) and turns a target error into a step count. [`run`]
//! takes that count, has `qemicore_qir::trotter` emit the circuit with it —
//! the same terms in the same canonical order — executes the circuit on the
//! native statevector simulator from a given initial state, and compares the
//! result with the exact evolution by diagonalisation. Three numbers come
//! back:
//!
//! - the **bound's step count** and the error it guarantees;
//! - the **state error** `‖ψ_circuit − e^{−iHt}ψ‖` actually reached — the
//!   compiled circuit run, not the formula in exact arithmetic;
//! - on registers of at most [`MAX_OPERATOR_QUBITS`], the **operator error**
//!   `‖U_circuit − e^{−iHt}‖`, the quantity the bound is about, from the
//!   circuit's full matrix: every initial state at once.
//!
//! [`Check::within_target`] is whether the operator error (or, above the
//! operator ceiling, the state error) is at most the target. A bound that
//! failed this would be wrong, and the tests hold it on H₂ and on a bosonic
//! Hamiltonian. The bound being *loose* is expected and reported: the ratio
//! of target to achieved error is in [`Check::looseness`].
//!
//! # What a compiler emission is checked against
//!
//! Executing a circuit is a check for small registers. For an emission of any
//! size [`emission`] is the check: the step count a compiler chose against the
//! count the bound requires for the same time, error and order. It is
//! arithmetic over the terms and costs nothing to run on every emission.
//!
//! # Units
//!
//! Only `H·t` enters. An electronic Hamiltonian in Hartree evolves for atomic
//! units of time; a vibrational one in cm⁻¹ for `t` in cm, phases `E·t`.
//!
//! # What is not here
//!
//! - Shot noise: the simulator returns amplitudes, not samples.
//! - Rotation synthesis: every `Rz` is exact. Its T-count and its error are
//!   [`crate::bosonic`]'s and the synthesis model's business.
//! - Time-dependent Hamiltonians (a laser field): the bound and the circuit
//!   are for a fixed `H`.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::{Complex, PauliSum};
use qemicore_qir::trotter;
use qemicore_sim::statevector::{self, Statevector};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;

use crate::dynamics::{self, Dynamics, Order, Settings};

/// Largest register on which the circuit's full matrix is formed for the
/// operator-norm error: `2^8` columns, each a pass of the circuit.
pub const MAX_OPERATOR_QUBITS: usize = 8;

/// Largest register a check executes: the exact evolution needs the dense
/// Hamiltonian, which `qemicore_ops` forms up to twelve qubits.
pub const MAX_QUBITS: usize = qemicore_ops::pauli::MAX_MATRIX_QUBITS;

/// The product-formula order `qemicore_qir::trotter` takes for `order`.
#[must_use]
pub const fn formula_order(order: Order) -> u32 {
    match order {
        Order::First => 1,
        Order::Second => 2,
    }
}

/// A bound checked by running.
#[derive(Debug, Clone, PartialEq)]
pub struct Check {
    /// The bound: step count, commutator sums and the formulas.
    pub dynamics: Dynamics,
    /// Steps the emitted circuit takes: [`Dynamics::steps`].
    pub steps: u64,
    /// Pauli exponentials in the emitted circuit, counted from the circuit's
    /// structure.
    pub exponentials: u64,
    /// Instructions of the emitted circuit.
    pub gates: usize,
    /// The error the step count guarantees.
    pub target: f64,
    /// The state the circuit produced from the given one.
    pub state: Vec<Complex>,
    /// `‖ψ_circuit − e^{−iHt}ψ‖` from the given state.
    pub state_error: f64,
    /// `‖U_circuit − e^{−iHt}‖` in the operator norm, up to
    /// [`MAX_OPERATOR_QUBITS`]; `None` above.
    pub operator_error: Option<f64>,
    /// Whether the measured error is within the target.
    pub within_target: bool,
    /// `target / measured`: how many times smaller the error is than the
    /// bound promised.
    pub looseness: f64,
    /// How the numbers were obtained.
    pub model: String,
}

/// A compiler's step count against the bound.
#[derive(Debug, Clone, PartialEq)]
pub struct Emission {
    /// The bound for the emission's time, error and order.
    pub dynamics: Dynamics,
    /// Steps the compiler emitted.
    pub emitted_steps: u64,
    /// Steps the bound requires.
    pub bound_steps: u64,
    /// Whether the emission takes at least the bound's steps.
    pub satisfied: bool,
}

/// Check an emitted step count against the bound for `settings`.
///
/// # Errors
/// As [`crate::dynamics::run`].
pub fn emission(h: &PauliSum, settings: Settings, emitted_steps: u64) -> Result<Emission> {
    let dynamics = dynamics::run(h, settings)?;
    Ok(Emission {
        bound_steps: dynamics.steps,
        emitted_steps,
        satisfied: emitted_steps >= dynamics.steps,
        dynamics,
    })
}

fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message: message.into(),
    }
}

/// `e^{−iHt}ψ` by dense diagonalisation: the classical reference every
/// check compares with.
///
/// # Errors
/// [`QError::InvalidInput`] for a state of the wrong length; as
/// [`exact_propagator`].
pub fn exact_evolution(
    ctx: &Ctx,
    h: &PauliSum,
    state: &[Complex],
    time: f64,
) -> Result<Vec<Complex>> {
    if state.len() != 1 << h.qubits() {
        return Err(invalid(
            "trotter_check.state",
            format!("{} amplitudes for {} qubits", state.len(), h.qubits()),
        ));
    }
    let u = exact_propagator(ctx, h, time)?;
    let mut out = vec![Complex::ZERO; state.len()];
    for (c, amplitude) in state.iter().enumerate() {
        for (r, slot) in out.iter_mut().enumerate() {
            *slot += u.get(r, c) * *amplitude;
        }
    }
    Ok(out)
}

/// `e^{−iHt}` of a real Hamiltonian, eigensolved at unit scale: the matrix is
/// divided by its largest element so that the eigensolver's absolute
/// threshold suits a Hamiltonian in any unit (cm⁻¹ as well as Hartree).
///
/// # Errors
/// [`QError::Unsupported`] above twelve qubits; [`QError::Numeric`] for a
/// Hamiltonian that is not real in the computational basis; the
/// eigensolver's failures.
pub fn exact_propagator(ctx: &Ctx, h: &PauliSum, time: f64) -> Result<Matrix<Complex>> {
    let matrix = h.to_matrix()?;
    let scale = matrix.max_abs();
    let mut unit = matrix.clone();
    if scale > 0.0 {
        for j in 0..unit.cols() {
            for i in 0..unit.rows() {
                unit.set(i, j, unit.get(i, j) / scale);
            }
        }
    }
    let (values, vectors) = eigh(ctx, &unit)?;
    let n = matrix.rows();
    let mut out = Matrix::zeros(n, n);
    for (k, value) in values.iter().enumerate() {
        ctx.check_cancelled()?;
        let (sin, cos) = (-value * scale * time).sin_cos();
        let phase = Complex::new(cos, sin);
        for c in 0..n {
            let right = vectors.get(c, k);
            if right == 0.0 {
                continue;
            }
            for r in 0..n {
                let left = vectors.get(r, k);
                out.set(r, c, out.get(r, c) + phase.scale(left * right));
            }
        }
    }
    Ok(out)
}

/// Largest singular value of a complex matrix: `√λ_max(DᴴD)`, by power
/// iteration on `DᴴD` from a fixed start, to relative `1e-12`.
fn operator_norm(d: &Matrix<Complex>) -> f64 {
    let n = d.cols();
    let apply = |v: &[Complex]| -> Vec<Complex> {
        let mut dv = vec![Complex::ZERO; d.rows()];
        for (c, value) in v.iter().enumerate() {
            for (r, out) in dv.iter_mut().enumerate() {
                *out += d.get(r, c) * *value;
            }
        }
        let mut out = vec![Complex::ZERO; n];
        for (c, slot) in out.iter_mut().enumerate() {
            for (r, value) in dv.iter().enumerate() {
                *slot += d.get(r, c).conj() * *value;
            }
        }
        out
    };
    // A deterministic start with weight on every basis vector.
    let mut v: Vec<Complex> = (0..n)
        .map(|k| Complex::new(1.0 + 0.1 * k as f64, 0.3 * (k as f64).sin()))
        .collect();
    let mut estimate = 0.0;
    for _ in 0..2000 {
        let norm = v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        if norm == 0.0 {
            return 0.0;
        }
        for z in &mut v {
            *z = z.scale(1.0 / norm);
        }
        let w = apply(&v);
        let next = w.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        let converged = (next - estimate).abs() <= 1e-12 * next;
        estimate = next;
        v = w;
        if converged {
            break;
        }
    }
    estimate.sqrt()
}

/// Emit the bound's circuit for `h`, run it from `state`, and measure its
/// error against the exact evolution.
///
/// # Errors
/// [`QError::InvalidInput`] for a state of the wrong length or norm, and the
/// refusals of [`crate::dynamics::run`]; [`QError::Unsupported`] above
/// [`MAX_QUBITS`] or when the circuit passes the gate ceiling; the
/// simulator's and eigensolver's failures.
pub fn run(ctx: &Ctx, h: &PauliSum, state: &[Complex], settings: Settings) -> Result<Check> {
    ctx.check_cancelled()?;
    let qubits = h.qubits();
    if qubits > MAX_QUBITS {
        return Err(QError::Unsupported {
            what: format!("running a Trotter check on {qubits} qubits"),
            hint: Some(format!(
                "the exact evolution is dense and stops at {MAX_QUBITS} qubits; \
                 trotter_check::emission checks a step count of any size"
            )),
        });
    }
    if state.len() != 1 << qubits {
        return Err(invalid(
            "trotter_check.state",
            format!("{} amplitudes for {qubits} qubits", state.len()),
        ));
    }
    let dynamics = dynamics::run(h, settings)?;
    let steps = u32::try_from(dynamics.steps).map_err(|_| QError::Unsupported {
        what: format!("executing {} Trotter steps", dynamics.steps),
        hint: Some("the bound is reported; the circuit is too long to run".into()),
    })?;
    let lowered = trotter::run(
        ctx,
        h,
        settings.time,
        trotter::Options {
            order: formula_order(settings.order),
            steps,
        },
    )?;
    let initial = Statevector::from_amplitudes(qubits, state.to_vec())?;
    let output = statevector::evolve(
        ctx,
        initial,
        &lowered.circuit,
        &statevector::Options::default(),
    )?;
    let exact_u = exact_propagator(ctx, h, settings.time)?;
    let mut exact = vec![Complex::ZERO; state.len()];
    for (c, amplitude) in state.iter().enumerate() {
        for (r, out) in exact.iter_mut().enumerate() {
            *out += exact_u.get(r, c) * *amplitude;
        }
    }
    let state_error = output
        .state
        .amplitudes()
        .iter()
        .zip(&exact)
        .map(|(a, b)| (*a - *b).norm_sqr())
        .sum::<f64>()
        .sqrt();
    let operator_error = if qubits <= MAX_OPERATOR_QUBITS {
        let circuit_u = qemicore_qir::unitary::matrix(ctx, &lowered.circuit)?;
        let mut difference = Matrix::zeros(exact_u.rows(), exact_u.cols());
        for c in 0..exact_u.cols() {
            for r in 0..exact_u.rows() {
                difference.set(r, c, circuit_u.get(r, c) - exact_u.get(r, c));
            }
        }
        Some(operator_norm(&difference))
    } else {
        None
    };
    let measured = operator_error.unwrap_or(state_error);
    let target = settings.error;
    let model = format!(
        "{} steps of the {} product formula from qemicore_resource::dynamics (target {target:.3e}, \
         operator norm), emitted by qemicore_qir::trotter over {} terms in canonical order and \
         executed on the native statevector; reference e^(-iHt) by dense diagonalisation. \
         Measured: state error {state_error:.3e}{}. Rotations are exact; no synthesis or \
         shot noise.",
        dynamics.steps,
        match settings.order {
            Order::First => "first-order",
            Order::Second => "second-order",
        },
        dynamics.terms,
        operator_error.map_or_else(String::new, |e| format!(", operator error {e:.3e}")),
    );
    Ok(Check {
        steps: dynamics.steps,
        exponentials: lowered.counts.pauli_rotation,
        gates: lowered.circuit.len(),
        target,
        state_error,
        operator_error,
        state: output.state.amplitudes().to_vec(),
        within_target: measured <= target,
        looseness: if measured > 0.0 {
            target / measured
        } else {
            f64::INFINITY
        },
        dynamics,
        model,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_ops::fock::hartree_fock_state;
    use qemicore_ops::jordan_wigner;

    /// H₂/STO-3G at 1.4 bohr, the integrals `crate::dynamics`'s tests use
    /// (Szabo–Ostlund).
    fn h2() -> PauliSum {
        let mut h1 = Matrix::zeros(2, 2);
        h1.set(0, 0, -1.2528);
        h1.set(1, 1, -0.4756);
        let mut eri = vec![0.0; 16];
        let idx = |p: usize, q: usize, r: usize, s: usize| ((p * 2 + q) * 2 + r) * 2 + s;
        eri[idx(0, 0, 0, 0)] = 0.6746;
        eri[idx(1, 1, 1, 1)] = 0.6975;
        eri[idx(0, 0, 1, 1)] = 0.6636;
        eri[idx(1, 1, 0, 0)] = 0.6636;
        for (p, q, r, s) in [(0, 1, 0, 1), (1, 0, 0, 1), (0, 1, 1, 0), (1, 0, 1, 0)] {
            eri[idx(p, q, r, s)] = 0.1813;
        }
        jordan_wigner::hamiltonian(&h1, &eri).unwrap()
    }

    /// **The bound, checked by running the circuit it licenses.** For
    /// both orders and three targets, the emitted circuit's operator-norm
    /// error and its state error from Hartree–Fock are within the target.
    #[test]
    fn the_bound_holds_for_the_circuit_that_runs() {
        let ctx = Ctx::new();
        let h = h2();
        let psi = hartree_fock_state(4, 2).unwrap();
        for order in [Order::First, Order::Second] {
            for error in [1e-1, 1e-2, 1e-3] {
                let check = run(
                    &ctx,
                    &h,
                    &psi,
                    Settings {
                        time: 1.5,
                        error,
                        order,
                    },
                )
                .unwrap();
                let operator = check.operator_error.unwrap();
                assert!(check.within_target, "{order:?} {error}: {}", check.model);
                assert!(check.state_error <= operator + 1e-12);
                assert!(operator > error * 1e-4, "{order:?} {error}: {operator:.3e}");
                assert!(check.looseness >= 1.0);
            }
        }
    }

    /// One step fewer than the bound is not what the bound licenses, and the
    /// emission check says so; the bound's own count passes.
    #[test]
    fn an_emission_below_the_bound_is_flagged() {
        let h = h2();
        let settings = Settings {
            time: 2.0,
            error: 1e-3,
            order: Order::Second,
        };
        let bound = dynamics::run(&h, settings).unwrap().steps;
        assert!(emission(&h, settings, bound).unwrap().satisfied);
        assert!(!emission(&h, settings, bound - 1).unwrap().satisfied);
    }

    #[test]
    fn the_operator_norm_is_the_largest_singular_value() {
        let mut d = Matrix::zeros(2, 2);
        d.set(0, 0, Complex::new(3.0, 0.0));
        d.set(1, 1, Complex::new(0.0, -4.0));
        assert!((operator_norm(&d) - 4.0).abs() < 1e-9);
    }

    #[test]
    fn a_state_of_the_wrong_size_is_refused() {
        let ctx = Ctx::new();
        let settings = Settings {
            time: 1.0,
            error: 1e-2,
            order: Order::Second,
        };
        assert!(run(&ctx, &h2(), &[Complex::ONE; 3], settings).is_err());
    }
}

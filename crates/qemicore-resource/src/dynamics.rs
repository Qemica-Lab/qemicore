//! Real-time evolution: how many product-formula steps, as a bound.
//!
//! Simulating `exp(−iHt)` is the task a quantum computer is *for* — the one
//! place in this workspace where the advantage is a theorem rather than a
//! plausibility. The cost of doing it with a product formula is a
//! step count, and the step count that guarantees an error `ε` is a bound
//! from the commutators of the Hamiltonian's terms (Childs, Su, Tran, Wiebe
//! and Zhu, 2021). Those commutators are computable *exactly* for a sum of
//! Pauli strings: two strings either commute or anticommute, and the norm of
//! the commutator of two that anticommute is twice the product of their
//! coefficients. So the whole bound is arithmetic over the terms — a
//! definition, in the sense `hamiltonian::lambda` is one — and it carries
//! `Bound` as its confidence basis because it is one.
//!
//! # What is bounded
//!
//! The operator-norm distance between the product formula and the exact
//! propagator, which bounds the error of the evolved state for *every* initial
//! state. The test that matters runs both on H₂ and checks the bound bounds.
//!
//! # What is not included
//!
//! The gate cost of one exponential. `exp(−iθP)` for a Pauli string `P` is a
//! rotation conjugated by Cliffords, and its T-count depends on the synthesis
//! accuracy through constants this module will not recall — the same refusal
//! that keeps the Toffoli count out of the ground-state estimate. The step
//! count and the exponential count are exact; the gate count is not offered.

use qemicore_common::{QError, Result};
use qemicore_ops::PauliSum;
pub use qemicore_ops::fock::Order;
use rayon::prelude::*;

/// Default operator-norm error of the product formula.
pub const DEFAULT_ERROR: f64 = 1e-3;

/// Default product-formula order. Second: the step count scales as
/// `t^{3/2}/√ε` against first order's `t²/ε`, and the price is a factor of two
/// in exponentials per step.
pub const DEFAULT_ORDER: Order = Order::Second;

/// Above this the step count is not a plan but a statement that the plan is
/// impossible, and it is refused rather than reported as a large integer.
const MAX_STEPS: f64 = 1e18;

/// What a run asks for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Evolution time in atomic units (`ħ/E_h ≈ 24.19 as`).
    pub time: f64,
    /// Operator-norm error the step count must guarantee.
    pub error: f64,
    /// Product-formula order.
    pub order: Order,
}

/// The commutator sums the bounds are built from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CommutatorSums {
    /// `Σ_{γ<γ'} ‖[H_γ, H_γ']‖` — exactly, since each term is zero or
    /// `2|c_γ c_γ'|`.
    pub first: f64,
    /// `(1/12) Σ_γ ‖[A_γ, [A_γ, H_γ]]‖ + (1/24) Σ_γ ‖[H_γ, [H_γ, A_γ]]‖` with
    /// `A_γ = Σ_{γ'>γ} H_γ'`, each nested norm bounded by the triangle
    /// inequality over the terms of `A_γ` — so this is an upper bound on the
    /// quantity in the theorem, and the step count built from it is still a
    /// bound.
    pub second: f64,
}

/// The estimate.
#[derive(Debug, Clone, PartialEq)]
pub struct Dynamics {
    /// Qubits the Hamiltonian acts on.
    pub qubits: usize,
    /// Pauli terms, `Γ`.
    pub terms: usize,
    /// Evolution time, atomic units.
    pub time: f64,
    /// Guaranteed operator-norm error.
    pub error: f64,
    /// The order the step count is for.
    pub order: Order,
    /// Steps at `order`.
    pub steps: u64,
    /// Steps a first-order formula would need.
    pub steps_first: u64,
    /// Steps a second-order formula would need.
    pub steps_second: u64,
    /// Exponentials `exp(−iθP)` executed: `steps × Γ` at first order and
    /// `steps × (2Γ − 1)` at second, the middle pair of half-steps merged.
    pub exponentials: u64,
    /// The sums the bounds came from.
    pub sums: CommutatorSums,
    /// `Σ|c|` of the Hamiltonian, for scale.
    pub one_norm: f64,
    /// The formulas and what they omit.
    pub model: String,
}

/// The commutator sums of a Hamiltonian's terms, in their canonical order.
///
/// The nested sum of the second-order bound is cubic in the number of terms
/// (164 s on one thread for the 9525 strings of twelve active orbitals). It
/// is taken an outer term a thread, each outer term's part summed in the
/// order of the serial loop and the parts added in the order of the terms:
/// the same bits at every thread count. That is another order of addition
/// than one running sum over every triple, which is what this was until
/// 2026-12-03, so the second sum moved then, by what the running sum had
/// lost: nothing that shows for the 15 strings of minimal-basis H₂
/// (`1e-13` asserted), `6e-11` of itself for 1081 strings and `4e-9` for
/// 3863, whose `10¹⁰` terms one accumulator added one at a time. The first
/// sum and the doubly nested part are added as they were.
///
/// # Errors
/// Returns [`QError::Numeric`] if the operator is not Hermitian (a coefficient
/// has an imaginary part).
pub fn commutator_sums(h: &PauliSum) -> Result<CommutatorSums> {
    let terms = qemicore_ops::fock::real_terms(h)?;
    let n = terms.len();

    // First order: pairs that anticommute, each ‖[cP, c'P']‖ = 2|c c'|.
    let mut first = 0.0;
    for i in 0..n {
        let (a, ca) = terms[i];
        for &(b, cb) in &terms[i + 1..] {
            if !a.commutes(&b) {
                first += 2.0 * (ca * cb).abs();
            }
        }
    }

    // Second order. For γ fixed and every γ' > γ with [H_γ', H_γ] ≠ 0 the
    // inner commutator is 2 c_γ' c_γ · (P_γ' P_γ) up to phase, itself a Pauli
    // string Q; every γ'' > γ whose string anticommutes with Q then adds
    // ‖[H_γ'', 2 c c' Q]‖ = 4|c c' c''| to the outer sum. The (1/24) term
    // nests the same γ twice: [P,[P,Q]] = 4Q when they anticommute.
    let mut s_b = 0.0;
    for i in 0..n {
        let (p, c) = terms[i];
        for &(p_j, c_j) in &terms[i + 1..] {
            if !p.commutes(&p_j) {
                s_b += 4.0 * c * c * c_j.abs();
            }
        }
    }
    let parts: Vec<f64> = (0..n)
        .into_par_iter()
        .map(|i| {
            let (p, c) = terms[i];
            let later = &terms[i + 1..];
            let mut part = 0.0;
            for &(p_j, c_j) in later {
                if p.commutes(&p_j) {
                    continue;
                }
                let (_, q) = p_j.mul(&p);
                let inner = 2.0 * (c * c_j).abs();
                for &(p_k, c_k) in later {
                    if !p_k.commutes(&q) {
                        part += 2.0 * c_k.abs() * inner;
                    }
                }
            }
            part
        })
        .collect();
    let s_a = parts.iter().fold(0.0, |sum, part| sum + part);
    Ok(CommutatorSums {
        first,
        second: s_a / 12.0 + s_b / 24.0,
    })
}

/// The step count guaranteeing `error` over `time` at `order`.
///
/// First order: the per-step error `(t/r)² · S₁ / 2` over `r` steps is
/// `t² S₁ / (2r)`, so `r = ⌈t² S₁ / (2ε)⌉`. Second: `t³ S₂ / r²`, so
/// `r = ⌈√(t³ S₂ / ε)⌉`. Never below one.
///
/// # Errors
/// Returns [`QError::Unsupported`] if the count exceeds `1e18`.
pub fn steps_for(order: Order, time: f64, error: f64, sums: CommutatorSums) -> Result<u64> {
    let raw = match order {
        Order::First => time * time * sums.first / (2.0 * error),
        Order::Second => (time.powi(3) * sums.second / error).sqrt(),
    };
    if !raw.is_finite() || raw > MAX_STEPS {
        return Err(QError::Unsupported {
            what: format!("a product formula of {raw:.3e} steps"),
            hint: Some(
                "the bound exceeds 1e18 steps; a shorter time or a looser error is the only \
                 change that helps, and a step count this size is a refusal, not a plan"
                    .into(),
            ),
        });
    }
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "bounded above by MAX_STEPS and below by one"
    )]
    Ok(raw.ceil().max(1.0) as u64)
}

/// Bound the product-formula step count for evolving under `h`.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a non-positive or non-finite time, or an
/// error outside `(0, 2)` — two unitaries are never further apart than two —
/// and propagates [`commutator_sums`] and [`steps_for`].
pub fn run(h: &PauliSum, settings: Settings) -> Result<Dynamics> {
    if !settings.time.is_finite() || settings.time <= 0.0 {
        return Err(QError::InvalidInput {
            field: "dynamics.time".into(),
            message: format!(
                "evolution time {} must be positive and finite",
                settings.time
            ),
        });
    }
    if !settings.error.is_finite() || settings.error <= 0.0 || settings.error >= 2.0 {
        return Err(QError::InvalidInput {
            field: "dynamics.error".into(),
            message: format!(
                "target error {} must be in (0, 2): it is an operator-norm distance \
                 between unitaries",
                settings.error
            ),
        });
    }
    if h.is_empty() {
        return Err(QError::InvalidInput {
            field: "hamiltonian".into(),
            message: "the Hamiltonian has no terms".into(),
        });
    }
    let sums = commutator_sums(h)?;
    let steps_first = steps_for(Order::First, settings.time, settings.error, sums)?;
    let steps_second = steps_for(Order::Second, settings.time, settings.error, sums)?;
    let terms = h.len() as u64;
    let (steps, exponentials) = match settings.order {
        Order::First => (steps_first, steps_first.saturating_mul(terms)),
        Order::Second => (steps_second, steps_second.saturating_mul(2 * terms - 1)),
    };
    let order_name = match settings.order {
        Order::First => "first (Lie–Trotter)",
        Order::Second => "second (Strang)",
    };
    Ok(Dynamics {
        qubits: h.qubits(),
        terms: h.len(),
        time: settings.time,
        error: settings.error,
        order: settings.order,
        steps,
        steps_first,
        steps_second,
        exponentials,
        sums,
        one_norm: h.one_norm(),
        model: format!(
            "product formula, {order_name} order, over {} Pauli terms in canonical order; \
             steps = ⌈t²·S₁/(2ε)⌉ at first order and ⌈√(t³·S₂/ε)⌉ at second, with \
             S₁ = Σ_(γ<γ') ‖[H_γ,H_γ']‖ = {:.6e} exactly and S₂ = (1/12)Σ‖[A,[A,H]]‖ + \
             (1/24)Σ‖[H,[H,A]]‖ ≤ {:.6e} by the triangle inequality (Childs, Su, Tran, \
             Wiebe, Zhu 2021). The error is an operator-norm bound on the propagator, so \
             it bounds every initial state's error. NOT included: the gate or T-count of \
             one exponential, which needs rotation-synthesis constants this build does \
             not recall; term grouping or randomised orderings, which would tighten the \
             count.",
            h.len(),
            sums.first,
            sums.second
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_common::ctx::Ctx;
    use qemicore_ops::Complex;
    use qemicore_ops::complex::distance;
    use qemicore_ops::fock::{evolve_exact, evolve_trotter, hartree_fock_state};
    use qemicore_ops::jordan_wigner;
    use qemicore_tensor::dense::Matrix;

    /// H₂/STO-3G at 1.4 bohr, Szabo–Ostlund integrals.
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

    fn superposition() -> Vec<Complex> {
        let mut psi = hartree_fock_state(4, 2).unwrap();
        psi[0b0011] = Complex::real(0.8);
        psi[0b1100] = Complex::real(0.6);
        psi
    }

    /// **The bound bounds.** For three target errors and both orders, the
    /// product formula run for exactly the bounded step count lands within the
    /// target of the exact propagator.
    #[test]
    fn the_step_count_guarantees_the_error() {
        let h = h2();
        let ctx = Ctx::new();
        let psi = superposition();
        let t = 1.5;
        let exact = evolve_exact(&ctx, &h, &psi, t).unwrap();
        for error in [1e-1, 1e-2, 1e-3] {
            for order in [Order::First, Order::Second] {
                let d = run(
                    &h,
                    Settings {
                        time: t,
                        error,
                        order,
                    },
                )
                .unwrap();
                let evolved = evolve_trotter(&h, &psi, t, d.steps, order).unwrap();
                let actual = distance(&evolved, &exact);
                assert!(
                    actual <= error,
                    "{order:?} at ε = {error}: {} steps gave {actual:.3e}",
                    d.steps
                );
                // A bound loose by more than four orders would be decoration.
                assert!(
                    actual > error * 1e-4,
                    "{order:?} at ε = {error}: {actual:.3e}"
                );
            }
        }
    }

    /// The sums as one running total over every triple: the loop
    /// [`commutator_sums`] was, and its reference.
    fn one_running_sum(h: &PauliSum) -> CommutatorSums {
        let terms = qemicore_ops::fock::real_terms(h).unwrap();
        let n = terms.len();
        let (mut first, mut s_a, mut s_b) = (0.0, 0.0, 0.0);
        for i in 0..n {
            let (p, c) = terms[i];
            for j in i + 1..n {
                let (p_j, c_j) = terms[j];
                if p.commutes(&p_j) {
                    continue;
                }
                first += 2.0 * (c * c_j).abs();
                s_b += 4.0 * c * c * c_j.abs();
                let (_, q) = p_j.mul(&p);
                let inner = 2.0 * (c * c_j).abs();
                for &(p_k, c_k) in &terms[i + 1..] {
                    if !p_k.commutes(&q) {
                        s_a += 2.0 * c_k.abs() * inner;
                    }
                }
            }
        }
        CommutatorSums {
            first,
            second: s_a / 12.0 + s_b / 24.0,
        }
    }

    #[test]
    fn the_shared_sums_are_the_running_sum_and_the_same_bits_on_any_threads() {
        let h = h2();
        let reference = one_running_sum(&h);
        let found = commutator_sums(&h).unwrap();
        assert!(reference.second > 0.0);
        // The first sum is added as it was; the nested one in another order.
        assert_eq!(found.first.to_bits(), reference.first.to_bits());
        assert!(
            (found.second - reference.second).abs() <= 1e-13 * reference.second,
            "{} against {}",
            found.second,
            reference.second
        );
        for threads in [1, 2, 7] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let again = pool.install(|| commutator_sums(&h)).unwrap();
            assert_eq!(again.first.to_bits(), found.first.to_bits());
            assert_eq!(again.second.to_bits(), found.second.to_bits());
        }
    }

    #[test]
    fn step_counts_scale_as_the_bounds_say() {
        let h = h2();
        let at =
            |order, time, error| run(&h, Settings { time, error, order }).unwrap().steps as f64;
        // First order: linear in 1/ε and quadratic in t.
        let r = at(Order::First, 1.0, 1e-4) / at(Order::First, 1.0, 1e-3);
        assert!((r - 10.0).abs() < 0.2, "{r}");
        let r = at(Order::First, 2.0, 1e-4) / at(Order::First, 1.0, 1e-4);
        assert!((r - 4.0).abs() < 0.1, "{r}");
        // Second order: 1/√ε and t^{3/2}. Small targets, so the counts are in
        // the thousands and rounding up cannot move a ratio.
        let r = at(Order::Second, 1.0, 1e-9) / at(Order::Second, 1.0, 1e-7);
        assert!((r - 10.0).abs() < 0.05, "{r}");
        let r = at(Order::Second, 4.0, 1e-9) / at(Order::Second, 1.0, 1e-9);
        assert!((r - 8.0).abs() < 0.05, "{r}");
    }

    #[test]
    fn the_report_carries_both_orders_and_the_exponential_count() {
        let h = h2();
        let d = run(
            &h,
            Settings {
                time: 1.0,
                error: 1e-3,
                order: DEFAULT_ORDER,
            },
        )
        .unwrap();
        assert_eq!(d.qubits, 4);
        assert_eq!(d.steps, d.steps_second);
        assert_eq!(d.exponentials, d.steps * (2 * d.terms as u64 - 1));
        assert!(
            d.steps_second < d.steps_first,
            "second order needs fewer steps here"
        );
        assert!(d.model.contains("NOT included"));
        assert!(d.one_norm > 0.0);
    }

    #[test]
    fn nonsense_is_refused() {
        let h = h2();
        assert!(
            run(
                &h,
                Settings {
                    time: 0.0,
                    error: 1e-3,
                    order: Order::First
                }
            )
            .is_err()
        );
        assert!(
            run(
                &h,
                Settings {
                    time: 1.0,
                    error: 2.0,
                    order: Order::First
                }
            )
            .is_err()
        );
        assert!(
            run(
                &h,
                Settings {
                    time: 1.0,
                    error: -1.0,
                    order: Order::First
                }
            )
            .is_err()
        );
        let err = steps_for(
            Order::First,
            1e12,
            1e-12,
            CommutatorSums {
                first: 1.0,
                second: 1.0,
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("1e18"), "{err}");
    }
}

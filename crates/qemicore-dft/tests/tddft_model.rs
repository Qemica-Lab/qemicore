//! TDA/TDHF on model Hamiltonians whose response matrices have closed forms.
//!
//! The reference is built directly through `Reference::new` on an orthonormal
//! basis with a diagonal Fock matrix and a separable interaction
//! `(pq|rs) = λ q_pq q_rs`. With `λ = 0` the excitations are the bare orbital
//! pairs and every reported number has a closed form; with `λ ≠ 0` the
//! matrices follow from the definition of `A` and `B` in four lines, written
//! here independently of the code under test. The model is also the cheap way
//! to reach sizes at which ceilings, cancellation and memory admission act.

use std::sync::atomic::{AtomicUsize, Ordering};

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_dft::tddft::spectrum::{Broadening, LineShape, broaden};
use qemicore_dft::tddft::{
    Input, Method, Reference, SUBSPACE_CEILING, Settings, Spin, casida, dense, properties, tda,
    workspace_bytes,
};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use qemicore_tensor::mean_field::{SpinPair, TwoElectron};

/// `(pq|rs) = strength · q_pq q_rs`, counting its contractions and
/// optionally cancelling a context after a number of them.
struct Separable {
    q: Matrix<f64>,
    strength: f64,
    calls: AtomicUsize,
    cancel: Option<(usize, Ctx)>,
}

impl Separable {
    fn new(q: Matrix<f64>, strength: f64) -> Self {
        Self {
            q,
            strength,
            calls: AtomicUsize::new(0),
            cancel: None,
        }
    }

    fn count(&self) {
        let made = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        if let Some((after, ctx)) = &self.cancel
            && made >= *after
        {
            ctx.cancel_token().cancel();
        }
    }

    fn coulomb(&self, density: &Matrix<f64>) -> Matrix<f64> {
        let n = self.q.rows();
        let mut trace = 0.0;
        for r in 0..n {
            for s in 0..n {
                trace += self.q.get(r, s) * density.get(s, r);
            }
        }
        Matrix::zeros(n, n)
            .axpy(self.strength * trace, &self.q)
            .expect("shape")
    }

    fn exchange(&self, density: &Matrix<f64>) -> Matrix<f64> {
        // K_pq = Σ_rs (pr|sq) P_rs = λ (q P q)_pq.
        let product = self
            .q
            .matmul(density)
            .expect("shape")
            .matmul(&self.q)
            .expect("shape");
        Matrix::zeros(product.rows(), product.cols())
            .axpy(self.strength, &product)
            .expect("shape")
    }
}

impl TwoElectron for Separable {
    type Value = f64;

    fn build_g(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        let (j, k) = self.build_jk(ctx, density)?;
        j.axpy(-0.5, &k)
    }

    fn build_j(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        ctx.check_cancelled()?;
        self.count();
        Ok(self.coulomb(density))
    }

    fn build_jk(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
        ctx.check_cancelled()?;
        self.count();
        Ok((self.coulomb(density), self.exchange(density)))
    }

    fn build_jk_pair(
        &self,
        ctx: &Ctx,
        alpha: &Matrix<f64>,
        beta: &Matrix<f64>,
    ) -> Result<SpinPair<f64>> {
        let (ja, ka) = self.build_jk(ctx, alpha)?;
        let (jb, kb) = self.build_jk(ctx, beta)?;
        Ok((ja, ka, jb, kb))
    }

    fn build_exchange_general(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        ctx.check_cancelled()?;
        self.count();
        Ok(self.exchange(density))
    }
}

/// A model with `occupied` + `virtuals` orthonormal orbitals.
struct Model {
    occupied: usize,
    virtuals: usize,
    overlap: Matrix<f64>,
    fock: Matrix<f64>,
    energies: Vec<f64>,
    dipoles: [Matrix<f64>; 3],
    interaction: Separable,
}

/// A fixed, structureless sequence in `(-0.5, 0.5)`.
fn sequence(index: usize) -> f64 {
    const GOLDEN: f64 = 0.618_033_988_749_895;
    ((index as f64 + 1.0) * GOLDEN).fract() - 0.5
}

fn symmetric(n: usize, seed: usize) -> Matrix<f64> {
    let mut m = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let value = sequence(seed + i * n + j);
            m.set(i, j, value);
            m.set(j, i, value);
        }
    }
    m
}

impl Model {
    fn new(occupied: usize, virtuals: usize, strength: f64) -> Self {
        let n = occupied + virtuals;
        // Occupied levels in [-2, -1), virtual ones in [0.5, 1.5): a gap of
        // 1.5 Eh, far above the coupling, so both matrices are positive.
        let energies: Vec<f64> = (0..n)
            .map(|p| {
                if p < occupied {
                    -2.0 + p as f64 / occupied as f64
                } else {
                    0.5 + (p - occupied) as f64 / virtuals as f64
                }
            })
            .collect();
        let mut fock = Matrix::zeros(n, n);
        for (p, energy) in energies.iter().enumerate() {
            fock.set(p, p, *energy);
        }
        Self {
            occupied,
            virtuals,
            overlap: Matrix::identity(n),
            fock,
            energies,
            dipoles: [symmetric(n, 11), symmetric(n, 5003), symmetric(n, 90_001)],
            interaction: Separable::new(symmetric(n, 777), strength),
        }
    }

    fn with_reference<T>(&self, ctx: &Ctx, body: impl FnOnce(&Reference<'_>) -> T) -> T {
        let identity = Matrix::identity(self.occupied + self.virtuals);
        let reference = Reference::new(
            ctx,
            Input {
                overlap: &self.overlap,
                fock: &self.fock,
                coefficients: &identity,
                occupied: self.occupied,
                interaction: &self.interaction,
                kernel: None,
                dipoles: [&self.dipoles[0], &self.dipoles[1], &self.dipoles[2]],
            },
        )
        .expect("reference");
        body(&reference)
    }

    /// `A` and `B` from their definitions, indexed `i * n_virtual + a`.
    fn matrices(&self, spin: Spin) -> (Matrix<f64>, Matrix<f64>) {
        let (o, v) = (self.occupied, self.virtuals);
        let q = &self.interaction.q;
        let lambda = self.interaction.strength;
        let coulomb = match spin {
            Spin::Singlet => 2.0,
            Spin::Triplet => 0.0,
        };
        let mut a = Matrix::zeros(o * v, o * v);
        let mut b = Matrix::zeros(o * v, o * v);
        for i in 0..o {
            for av in 0..v {
                for j in 0..o {
                    for bv in 0..v {
                        let (row, column) = (i * v + av, j * v + bv);
                        let (pa, pb) = (o + av, o + bv);
                        let direct = coulomb * lambda * q.get(i, pa) * q.get(j, pb);
                        let mut a_value = direct - lambda * q.get(i, j) * q.get(pa, pb);
                        if row == column {
                            a_value += self.energies[pa] - self.energies[i];
                        }
                        a.set(row, column, a_value);
                        b.set(row, column, direct - lambda * q.get(i, pb) * q.get(j, pa));
                    }
                }
            }
        }
        (a, b)
    }
}

fn eigenvalues(m: &Matrix<f64>) -> Vec<f64> {
    linalg::eigh(&Ctx::new(), m).expect("eigh").0
}

/// `ω` of the full problem through `(A+B)^{1/2}(A−B)(A+B)^{1/2}`.
fn full_energies(a: &Matrix<f64>, b: &Matrix<f64>) -> Vec<f64> {
    let plus = a.axpy(1.0, b).expect("A+B");
    let minus = a.axpy(-1.0, b).expect("A-B");
    let (weights, frame) = linalg::eigh(&Ctx::new(), &plus).expect("eigh");
    assert!(weights[0] > 0.0);
    let n = weights.len();
    let mut scaled = Matrix::zeros(n, n);
    for (j, weight) in weights.iter().enumerate() {
        for i in 0..n {
            scaled.set(i, j, frame.get(i, j) * weight.sqrt());
        }
    }
    let half = scaled.matmul(&frame.transpose()).expect("root");
    let product = half
        .matmul(&minus)
        .expect("left")
        .matmul(&half)
        .expect("right");
    let mut symmetric = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            symmetric.set(i, j, 0.5 * (product.get(i, j) + product.get(j, i)));
        }
    }
    eigenvalues(&symmetric).into_iter().map(f64::sqrt).collect()
}

fn settings(roots: usize, spin: Spin) -> Settings {
    Settings {
        roots,
        spin,
        tolerance: 1e-9,
        ..Settings::default()
    }
}

/// Without interaction every excitation is one orbital pair: `ω = Δε`,
/// `X` a unit vector, `μ_k = −√2 d_k`, `f = (4/3) Δε |d|²`, and TDHF is TDA.
#[test]
fn the_independent_particle_limit_has_closed_forms() {
    let ctx = Ctx::new();
    let model = Model::new(3, 5, 0.0);
    let (o, v) = (3, 5);
    let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
    for i in 0..o {
        for a in 0..v {
            pairs.push((model.energies[o + a] - model.energies[i], i, a));
        }
    }
    pairs.sort_by(|x, y| x.0.total_cmp(&y.0));
    model.with_reference(&ctx, |reference| {
        for full in [false, true] {
            let run = if full { casida::run } else { tda::run };
            let result = run(&ctx, reference, settings(o * v, Spin::Singlet)).expect("run");
            assert_eq!(result.method, if full { Method::Tdhf } else { Method::Cis });
            assert!(result.exhaustive);
            let mut sum = 0.0;
            for (state, &(gap, i, a)) in result.states.iter().zip(&pairs) {
                assert!((state.energy - gap).abs() < 1e-13);
                let dipole: [f64; 3] = std::array::from_fn(|k| {
                    -std::f64::consts::SQRT_2 * model.dipoles[k].get(o + a, i)
                });
                for (computed, expected) in state.transition_dipole.iter().zip(&dipole) {
                    assert!((computed - expected).abs() < 1e-13);
                }
                let strength = 2.0 / 3.0 * gap * dipole.iter().map(|d| d * d).sum::<f64>();
                assert!((state.oscillator_strength - strength).abs() < 1e-13);
                assert!((state.x_norm - 1.0).abs() < 1e-13 && state.y_norm.abs() < 1e-13);
                let lead = state.contributions[0];
                assert_eq!((lead.occupied, lead.virtual_orbital), (i, o + a));
                assert!((lead.weight - 1.0).abs() < 1e-13 && lead.excitation > 0.0);
                assert_eq!(state.contributions.len(), 1);
                sum += strength;
            }
            let rule = result.sum_rule.expect("singlets carry a sum rule");
            assert!((rule.total - sum).abs() < 1e-12 && (rule.recovered - sum).abs() < 1e-12);
            assert_eq!(rule.electrons, 6);
        }
        // Triplets: the same energies, and exact zeros for the intensities.
        let triplets = tda::run(&ctx, reference, settings(4, Spin::Triplet)).expect("triplets");
        assert!(triplets.sum_rule.is_none());
        for (state, &(gap, ..)) in triplets.states.iter().zip(&pairs) {
            assert!((state.energy - gap).abs() < 1e-13);
            assert!(state.spin_forbidden);
            assert_eq!(state.oscillator_strength.to_bits(), 0.0_f64.to_bits());
            assert!(state.transition_dipole.iter().all(|d| d.to_bits() == 0));
        }
    });
}

/// The iterative solvers on a 120-dimensional interacting model, against the
/// matrices written out from their definition and diagonalized densely.
#[test]
fn iterative_roots_equal_the_dense_spectrum_of_the_definition() {
    let ctx = Ctx::new();
    let model = Model::new(6, 20, 0.1);
    for spin in [Spin::Singlet, Spin::Triplet] {
        let (a, b) = model.matrices(spin);
        let tamm_dancoff = eigenvalues(&a);
        let full = full_energies(&a, &b);
        model.with_reference(&ctx, |reference| {
            let cis = tda::run(&ctx, reference, settings(3, spin)).expect("cis");
            let tdhf = casida::run(&ctx, reference, settings(3, spin)).expect("tdhf");
            assert!(!cis.exhaustive && !tdhf.exhaustive);
            assert!(cis.history.len() > 1 && tdhf.history.len() > 1);
            println!(
                "model {:>7}: CIS {} iterations / {} products, TDHF {} iterations / {} products",
                spin.name(),
                cis.history.len(),
                cis.products,
                tdhf.history.len(),
                tdhf.products
            );
            for k in 0..3 {
                assert!(
                    (cis.states[k].energy - tamm_dancoff[k]).abs() < 1e-10,
                    "{} CIS root {k}: {} vs {}",
                    spin.name(),
                    cis.states[k].energy,
                    tamm_dancoff[k]
                );
                assert!(
                    (tdhf.states[k].energy - full[k]).abs() < 1e-10,
                    "{} TDHF root {k}: {} vs {}",
                    spin.name(),
                    tdhf.states[k].energy,
                    full[k]
                );
                // Each state at or below its Tamm–Dancoff partner.
                assert!(tdhf.states[k].energy <= cis.states[k].energy + 1e-12);
                let state = &tdhf.states[k];
                assert!((state.x_norm - state.y_norm - 1.0).abs() < 1e-9);
                assert!(state.y_norm > 0.0);
                let weight: f64 = state
                    .x
                    .iter()
                    .zip(state.y.as_ref().expect("Y"))
                    .map(|(x, y)| x * x - y * y)
                    .sum();
                assert!((weight - 1.0).abs() < 1e-9);
            }
            // The code's own dense builder reproduces the definition too.
            let built = dense::matrices(&ctx, reference, spin).expect("dense");
            let plus = a.axpy(1.0, &b).expect("A+B");
            let minus = a.axpy(-1.0, &b).expect("A-B");
            for p in 0..plus.rows() {
                for q in 0..plus.cols() {
                    assert!((built.plus.get(p, q) - plus.get(p, q)).abs() < 1e-12);
                    assert!((built.minus.get(p, q) - minus.get(p, q)).abs() < 1e-12);
                }
            }
            assert!(built.asymmetry < 1e-12);
        });
    }
}

/// The complete spectrum: `Σ f` against its closed form `(4/3) Σ_k d_kᵀ M d_k`
/// with `M = A − B` (full) or `A` (Tamm–Dancoff), and the sum-over-states
/// polarizability against `4 d_kᵀ (A+B)⁻¹ d_l` solved by elimination.
#[test]
fn sum_rules_hold_over_the_complete_spectrum() {
    let ctx = Ctx::new();
    let model = Model::new(4, 9, 0.3);
    let (o, v) = (4, 9);
    let dimension = o * v;
    let (a, b) = model.matrices(Spin::Singlet);
    let position = |k: usize| -> Vec<f64> {
        (0..dimension)
            .map(|index| model.dipoles[k].get(o + index % v, index / v))
            .collect()
    };
    let quadratic = |m: &Matrix<f64>, left: &[f64], right: &[f64]| -> f64 {
        let mut total = 0.0;
        for (p, l) in left.iter().enumerate() {
            for (q, r) in right.iter().enumerate() {
                total += l * m.get(p, q) * r;
            }
        }
        total
    };
    let minus = a.axpy(-1.0, &b).expect("A-B");
    let plus = a.axpy(1.0, &b).expect("A+B");
    // (A+B)⁻¹ through its eigendecomposition.
    let (weights, frame) = linalg::eigh(&ctx, &plus).expect("eigh");
    let mut inverse = Matrix::zeros(dimension, dimension);
    for p in 0..dimension {
        for q in 0..dimension {
            let mut total = 0.0;
            for (n, weight) in weights.iter().enumerate() {
                total += frame.get(p, n) * frame.get(q, n) / weight;
            }
            inverse.set(p, q, total);
        }
    }
    model.with_reference(&ctx, |reference| {
        let all = settings(dimension, Spin::Singlet);
        let tdhf = casida::run(&ctx, reference, all).expect("tdhf");
        let cis = tda::run(&ctx, reference, all).expect("cis");
        for (result, matrix) in [(&tdhf, &minus), (&cis, &a)] {
            let expected: f64 = (0..3)
                .map(|k| 4.0 / 3.0 * quadratic(matrix, &position(k), &position(k)))
                .sum();
            let rule = result.sum_rule.expect("sum rule");
            assert!(
                (rule.total - expected).abs() < 1e-11,
                "{} vs {expected}",
                rule.total
            );
            assert!((rule.recovered - expected).abs() < 1e-10);
        }
        let alpha = properties::sum_over_states_polarizability(&tdhf.states);
        for (k, row) in alpha.iter().enumerate() {
            for (l, computed) in row.iter().enumerate() {
                let expected = 4.0 * quadratic(&inverse, &position(k), &position(l));
                assert!(
                    (computed - expected).abs() < 1e-10,
                    "alpha[{k}][{l}] {computed} vs {expected}"
                );
            }
        }
        // A broadened spectrum integrates to the same sum.
        let spectrum = broaden(
            &tdhf.states,
            Broadening {
                shape: LineShape::Gaussian,
                fwhm_ev: 0.5,
                start_ev: 0.0,
                end_ev: 150.0,
                points: 60_001,
            },
        )
        .expect("spectrum");
        let step = spectrum.energies_ev[1] - spectrum.energies_ev[0];
        let area: f64 = spectrum.intensity_per_ev.iter().sum::<f64>() * step;
        let rule = tdhf.sum_rule.expect("sum rule");
        assert!(
            (area - rule.recovered).abs() < 1e-8,
            "{area} vs {}",
            rule.recovered
        );
    });
}

/// A coupling strong enough to drive `A + B` indefinite: the full problem is
/// refused by name, and the Tamm–Dancoff one proceeds — warning when its own
/// root is not positive.
#[test]
fn an_unstable_reference_is_refused_by_the_full_problem_and_named() {
    let ctx = Ctx::new();
    // Triplet A+B = Δε − λ[(ij|ab) + (ib|ja)]: a large positive λ with a
    // positive-semidefinite q pulls it below zero.
    let mut model = Model::new(2, 3, 0.0);
    let n = 5;
    let mut q = Matrix::zeros(n, n);
    for p in 0..n {
        for r in 0..n {
            q.set(p, r, 1.0);
        }
    }
    model.interaction = Separable::new(q, 1.2);
    let (a, b) = model.matrices(Spin::Triplet);
    let lowest_plus = eigenvalues(&a.axpy(1.0, &b).expect("A+B"))[0];
    let lowest_a = eigenvalues(&a)[0];
    assert!(
        lowest_plus < 0.0,
        "the model must be unstable: {lowest_plus}"
    );
    model.with_reference(&ctx, |reference| {
        let error = casida::run(&ctx, reference, settings(2, Spin::Triplet))
            .expect_err("an unstable reference");
        let QError::ScfUnstable {
            kind,
            lowest_eigenvalue,
        } = &error
        else {
            panic!("wrong refusal: {error:?}");
        };
        assert!(kind.contains("triplet") && kind.contains("A+B"), "{kind}");
        assert!(kind.contains("restricted-to-unrestricted"), "{kind}");
        assert!(*lowest_eigenvalue < 0.0);
        let tamm_dancoff = tda::run(&ctx, reference, settings(2, Spin::Triplet)).expect("tda");
        assert!((tamm_dancoff.states[0].energy - lowest_a).abs() < 1e-11);
        assert_eq!(
            tamm_dancoff.warnings.iter().any(|w| w.contains("unstable")),
            lowest_a <= 0.0,
            "a warning exactly when the Tamm-Dancoff root is not positive ({lowest_a})"
        );
        // The dense form returns the imaginary root as a negative square.
        let squares = dense::matrices(&ctx, reference, Spin::Triplet)
            .expect("dense")
            .squared_energies(&ctx)
            .expect("A-B is positive here");
        assert!(squares[0] < 0.0);
    });
}

/// A reference with a virtual orbital below an occupied one is not Aufbau:
/// `A − B` already has a negative diagonal element. The full problem refuses
/// it naming that matrix; the Tamm–Dancoff one returns its negative root with
/// both warnings.
#[test]
fn a_reference_that_is_not_aufbau_is_named() {
    let ctx = Ctx::new();
    let mut model = Model::new(3, 4, 0.0);
    // The lowest virtual drops below the highest occupied (-4/3).
    model.energies[3] = -1.5;
    model.fock.set(3, 3, -1.5);
    model.with_reference(&ctx, |reference| {
        assert!(!reference.is_aufbau());
        let error =
            casida::run(&ctx, reference, settings(2, Spin::Singlet)).expect_err("not Aufbau");
        let QError::ScfUnstable {
            kind,
            lowest_eigenvalue,
        } = &error
        else {
            panic!("wrong refusal: {error:?}");
        };
        assert!(
            kind.starts_with("singlet imaginary-rotation (A-B"),
            "{kind}"
        );
        // The most negative orbital-energy difference: -1.5 - (-4/3).
        assert!((lowest_eigenvalue + 1.5 - 4.0 / 3.0).abs() < 1e-12);
        let tamm_dancoff = tda::run(&ctx, reference, settings(2, Spin::Singlet)).expect("tda");
        assert!((tamm_dancoff.states[0].energy + 1.5 - 4.0 / 3.0).abs() < 1e-12);
        assert_eq!(
            tamm_dancoff.warnings.len(),
            2,
            "{:?}",
            tamm_dancoff.warnings
        );
        assert!(tamm_dancoff.warnings[0].contains("unstable"));
        assert!(tamm_dancoff.warnings[1].contains("not Aufbau"));
    });
}

#[test]
fn requests_the_space_cannot_hold_are_refused() {
    let ctx = Ctx::new();
    let model = Model::new(2, 3, 0.1);
    model.with_reference(&ctx, |reference| {
        assert_eq!(reference.dimension(), 6);
        for run in [tda::run, casida::run] {
            let too_many = run(&ctx, reference, settings(7, Spin::Singlet)).expect_err("7 of 6");
            let QError::InvalidInput { field, message } = too_many else {
                panic!("wrong refusal");
            };
            assert_eq!(field, "tddft.roots");
            assert!(
                message.contains("7 roots") && message.contains("holds 6"),
                "{message}"
            );
            assert!(matches!(
                run(&ctx, reference, settings(0, Spin::Singlet)),
                Err(QError::InvalidInput { .. })
            ));
        }
    });
    // Dimensions past the dense ceiling and past the largest subspace.
    let large = Model::new(24, 24, 0.0);
    large.with_reference(&ctx, |reference| {
        assert!(reference.dimension() > dense::DENSE_CEILING);
        let refused = dense::matrices(&ctx, reference, Spin::Singlet).expect_err("ceiling");
        assert!(matches!(refused, QError::Unsupported { what, .. } if what.contains("576")));
    });
    let larger = Model::new(33, 32, 0.0);
    larger.with_reference(&ctx, |reference| {
        let dimension = reference.dimension();
        assert!(dimension > SUBSPACE_CEILING);
        let every = tda::run(&ctx, reference, settings(dimension, Spin::Singlet))
            .expect_err("every root of a space above the subspace ceiling");
        assert!(
            matches!(every, QError::InvalidInput { field, .. } if field == "tddft.max_subspace")
        );
    });
}

#[test]
fn malformed_references_are_refused() {
    let ctx = Ctx::new();
    let model = Model::new(3, 4, 0.1);
    let n = 7;
    let identity = Matrix::identity(n);
    let field = |coefficients: &Matrix<f64>, fock: &Matrix<f64>, occupied: usize| -> String {
        let built = Reference::new(
            &ctx,
            Input {
                overlap: &model.overlap,
                fock,
                coefficients,
                occupied,
                interaction: &model.interaction,
                kernel: None,
                dipoles: [&model.dipoles[0], &model.dipoles[1], &model.dipoles[2]],
            },
        );
        match built {
            Err(QError::InvalidInput { field, .. }) => field,
            other => panic!("not refused as invalid input: {:?}", other.map(|_| ())),
        }
    };
    // No occupied orbital, and no virtual one.
    assert_eq!(field(&identity, &model.fock, 0), "tddft.reference.occupied");
    assert_eq!(field(&identity, &model.fock, n), "tddft.reference.occupied");
    // Orbitals that are not orthonormal.
    let mut stretched = identity.clone();
    stretched.set(0, 0, 1.001);
    assert_eq!(
        field(&stretched, &model.fock, 3),
        "tddft.reference.coefficients"
    );
    // A determinant that is not stationary: an occupied-virtual Fock element,
    // which is what an SCF that has not converged leaves behind.
    let mut mixed = model.fock.clone();
    mixed.set(0, 5, 1e-3);
    mixed.set(5, 0, 1e-3);
    assert_eq!(field(&identity, &mixed, 3), "tddft.reference.stationarity");
    // A Fock matrix that is not symmetric, and one that is not finite.
    let mut skew = model.fock.clone();
    skew.set(0, 1, 0.5);
    assert_eq!(field(&identity, &skew, 3), "tddft.reference.symmetry");
    let mut broken = model.fock.clone();
    broken.set(1, 1, f64::NAN);
    assert_eq!(field(&identity, &broken, 3), "tddft.reference.shape");
}

/// Any rotation within the occupied or within the virtual block, including a
/// non-canonical one, leaves every observable unchanged.
#[test]
fn results_are_invariant_to_rotations_within_each_block() {
    let ctx = Ctx::new();
    let model = Model::new(3, 5, 0.3);
    let n = 8;
    // Rotate occupied orbitals 0 and 2, and virtual orbitals 4 and 6.
    let mut rotation = Matrix::identity(n);
    for (p, q, angle) in [(0usize, 2usize, 0.7_f64), (4, 6, -1.1)] {
        let mut step = Matrix::identity(n);
        step.set(p, p, angle.cos());
        step.set(q, q, angle.cos());
        step.set(p, q, -angle.sin());
        step.set(q, p, angle.sin());
        rotation = rotation.matmul(&step).expect("rotation");
    }
    let run = |coefficients: &Matrix<f64>, full: bool| {
        let reference = Reference::new(
            &ctx,
            Input {
                overlap: &model.overlap,
                fock: &model.fock,
                coefficients,
                occupied: 3,
                interaction: &model.interaction,
                kernel: None,
                dipoles: [&model.dipoles[0], &model.dipoles[1], &model.dipoles[2]],
            },
        )
        .expect("reference");
        let solve = if full { casida::run } else { tda::run };
        solve(&ctx, &reference, settings(15, Spin::Singlet)).expect("run")
    };
    for full in [false, true] {
        let plain = run(&Matrix::identity(n), full);
        let rotated = run(&rotation, full);
        for (a, b) in plain.states.iter().zip(&rotated.states) {
            assert!((a.energy - b.energy).abs() < 1e-12);
            assert!((a.oscillator_strength - b.oscillator_strength).abs() < 1e-12);
            assert!((a.x_norm - b.x_norm).abs() < 1e-11);
        }
    }
}

#[test]
fn a_solve_the_budget_cannot_hold_is_refused_before_any_product() {
    let model = Model::new(8, 30, 0.1);
    let needed = workspace_bytes(240, 38, 80, 5).expect("size");
    let tight = Ctx::new().with_memory_limit(needed - 1);
    let roomy = Ctx::new().with_memory_limit(needed + (1 << 20));
    model.with_reference(&Ctx::new(), |reference| {
        for run in [tda::run, casida::run] {
            let before = model.interaction.calls.load(Ordering::SeqCst);
            let refused = run(&tight, reference, settings(3, Spin::Singlet)).expect_err("budget");
            assert!(
                matches!(refused, QError::MemoryExceeded { requested_bytes, .. } if requested_bytes == needed),
                "{refused:?}"
            );
            assert_eq!(model.interaction.calls.load(Ordering::SeqCst), before);
            run(&roomy, reference, settings(3, Spin::Singlet)).expect("fits");
            // The reservation is returned when the solve ends.
            assert_eq!(roomy.memory().used(), 0);
        }
    });
}

#[test]
fn cancellation_inside_the_davidson_loop_stops_the_solve() {
    for full in [false, true] {
        let ctx = Ctx::new();
        let mut model = Model::new(8, 30, 0.1);
        model.interaction.cancel = Some((7, ctx.clone()));
        model.with_reference(&ctx, |reference| {
            let run = if full { casida::run } else { tda::run };
            let error = run(&ctx, reference, settings(3, Spin::Singlet)).expect_err("cancelled");
            assert!(matches!(error, QError::Cancelled { .. }), "{error:?}");
            // Stopped at the contraction that cancelled, well inside the
            // first block of products.
            assert_eq!(model.interaction.calls.load(Ordering::SeqCst), 7);
        });
    }
}

#[test]
fn a_solve_that_does_not_converge_returns_its_residual_history() {
    let ctx = Ctx::new();
    let model = Model::new(8, 30, 0.1);
    model.with_reference(&ctx, |reference| {
        for run in [tda::run, casida::run] {
            let error = run(
                &ctx,
                reference,
                Settings {
                    max_iterations: 2,
                    tolerance: 1e-12,
                    ..settings(4, Spin::Singlet)
                },
            )
            .expect_err("two iterations");
            let QError::Numeric { operation, message } = error else {
                panic!("wrong error");
            };
            assert_eq!(operation, "tddft/davidson");
            assert!(message.contains("did not converge"), "{message}");
            assert!(
                message.contains("[1 ") && message.contains("[2 "),
                "{message}"
            );
            assert!(!message.contains("[3 "), "{message}");
        }
    });
}

//! Pure-Rust integral engine for s-type Gaussians.
//!
//! # Role: cross-check oracle, not the production path
//!
//! s functions only. [`super::mcmurchie_davidson::MdEngine`] superseded this as
//! the default the moment it landed, and could have replaced it — but it is kept
//! deliberately.
//!
//! The closed forms below are derived independently of the McMurchie–Davidson
//! recurrences: different algebra, different code, same physics. Agreement
//! between them on every s-type integral is real evidence of correctness, where
//! one implementation agreeing with itself is none. That cross-check is the test
//! `agrees_with_the_s_only_engine`, and it is the reason this file earns its
//! maintenance cost.
//!
//! # The formulas
//!
//! For unnormalized primitives `exp(-a|r-A|²)` and `exp(-b|r-B|²)`, writing
//! `p = a + b`, `μ = ab/p`, `P = (aA + bB)/p`, and `K = exp(-μ|A-B|²)`:
//!
//! ```text
//! S = (π/p)^{3/2} K
//! T = μ (3 - 2μ|A-B|²) S
//! V = -Z (2π/p) K F₀(p|P-C|²)
//! (ab|cd) = 2π^{5/2} / (p q √(p+q)) · K_ab K_cd · F₀(α|P-Q|²)
//!           with q = c + d, Q the second product centre, α = pq/(p+q)
//! ```
//!
//! Contraction coefficients already carry primitive and contracted
//! normalization ([`qemicore_basis::Shell::new`]), so nothing is normalized
//! again here — doing it twice yields integrals wrong by a smooth factor, which
//! reads as a bad basis rather than a bug.

use qemicore_basis::{BasisSet, Shell};
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_mol::{Molecule, Point};
use qemicore_tensor::dense::Matrix;

use crate::boys::boys_f0;
use crate::engine::{Derivative, IntegralEngine, OneElectronOperator, Screening, eri_index};

/// The s-only native engine.
#[derive(Debug, Clone, Copy, Default)]
pub struct SOnlyEngine;

impl SOnlyEngine {
    /// Construct the engine.
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

/// Reject anything this engine cannot do, loudly.
fn require_s_only(basis: &BasisSet) -> Result<()> {
    if let Some(shell) = basis.shells.iter().find(|s| s.l != 0) {
        return Err(QError::Unsupported {
            what: format!("angular momentum l = {} in the native engine", shell.l),
            hint: Some(
                "this closed-form engine implements s functions only; use `MdEngine`, \
                 the McMurchie-Davidson engine, for higher angular momentum"
                    .into(),
            ),
        });
    }
    Ok(())
}

fn require_value(derivative: Derivative) -> Result<()> {
    if derivative != Derivative::Value {
        return Err(QError::Unsupported {
            what: format!("{derivative:?} derivative integrals"),
            hint: Some(
                "analytic derivative integrals are not in this engine; \
                        numerical gradients are available"
                    .into(),
            ),
        });
    }
    Ok(())
}

/// Overlap of two unnormalized s primitives.
fn primitive_overlap(a: f64, pa: &Point, b: f64, pb: &Point) -> f64 {
    let p = a + b;
    let mu = a * b / p;
    let ab2 = pa.distance_squared(pb);
    (std::f64::consts::PI / p).powf(1.5) * (-mu * ab2).exp()
}

/// Kinetic energy of two unnormalized s primitives.
fn primitive_kinetic(a: f64, pa: &Point, b: f64, pb: &Point) -> f64 {
    let p = a + b;
    let mu = a * b / p;
    let ab2 = pa.distance_squared(pb);
    mu * (3.0 - 2.0 * mu * ab2) * primitive_overlap(a, pa, b, pb)
}

/// Nuclear attraction of two unnormalized s primitives to all nuclei.
fn primitive_nuclear(a: f64, pa: &Point, b: f64, pb: &Point, mol: &Molecule) -> f64 {
    let p = a + b;
    let mu = a * b / p;
    let ab2 = pa.distance_squared(pb);
    let k = (-mu * ab2).exp();
    let centre = pa.weighted_mean(a, pb, b);

    // Fixed nucleus order, so the summation order is a pure function of the
    // input.
    let mut acc = 0.0;
    for atom in &mol.atoms {
        let t = p * centre.distance_squared(&atom.position);
        acc += -f64::from(atom.z) * (2.0 * std::f64::consts::PI / p) * k * boys_f0(t);
    }
    acc
}

/// One contracted-shell-pair matrix element.
fn contracted_one_electron(
    si: &Shell,
    sj: &Shell,
    mol: &Molecule,
    operator: OneElectronOperator,
) -> f64 {
    let mut acc = 0.0;
    for (ip, &a) in si.exponents.iter().enumerate() {
        for (jp, &b) in sj.exponents.iter().enumerate() {
            let weight = si.coefficients[ip] * sj.coefficients[jp];
            let primitive = match operator {
                OneElectronOperator::Overlap => primitive_overlap(a, &si.center, b, &sj.center),
                OneElectronOperator::Kinetic => primitive_kinetic(a, &si.center, b, &sj.center),
                OneElectronOperator::NuclearAttraction => {
                    primitive_nuclear(a, &si.center, b, &sj.center, mol)
                }
                // For two `s` primitives the Hermite `E₁` term vanishes, and
                // the moment is the overlap times the product centre's
                // coordinate.
                OneElectronOperator::Dipole(axis) => {
                    let p = a + b;
                    let centre = match axis {
                        crate::engine::Axis::X => (a * si.center.x + b * sj.center.x) / p,
                        crate::engine::Axis::Y => (a * si.center.y + b * sj.center.y) / p,
                        crate::engine::Axis::Z => (a * si.center.z + b * sj.center.z) / p,
                    };
                    centre * primitive_overlap(a, &si.center, b, &sj.center)
                }
                // Two `s` primitives: `⟨r_k r_l⟩ = (P_k P_l + δ_kl / 2p) S`, the
                // second moment of a Gaussian about its own centre being `1/2p`.
                OneElectronOperator::SecondMoment(k, l) => {
                    let p = a + b;
                    let centre = |axis: crate::engine::Axis| match axis {
                        crate::engine::Axis::X => (a * si.center.x + b * sj.center.x) / p,
                        crate::engine::Axis::Y => (a * si.center.y + b * sj.center.y) / p,
                        crate::engine::Axis::Z => (a * si.center.z + b * sj.center.z) / p,
                    };
                    let spread = if k == l { 0.5 / p } else { 0.0 };
                    (centre(k) * centre(l) + spread)
                        * primitive_overlap(a, &si.center, b, &sj.center)
                }
                // Two `s` primitives: write `r = P + u` with `u` the zero-mean
                // Gaussian displacement about the product centre. The third
                // moment of a Gaussian vanishes, so the three-fold product
                // leaves the mean cubed plus the three ways one factor pairs
                // with another: `⟨u_a u_b⟩ = δ_ab / 2p`.
                OneElectronOperator::ThirdMoment(k, l, m) => {
                    let p = a + b;
                    let centre = |axis: crate::engine::Axis| match axis {
                        crate::engine::Axis::X => (a * si.center.x + b * sj.center.x) / p,
                        crate::engine::Axis::Y => (a * si.center.y + b * sj.center.y) / p,
                        crate::engine::Axis::Z => (a * si.center.z + b * sj.center.z) / p,
                    };
                    let variance = 0.5 / p;
                    let paired = f64::from(u8::from(l == m)) * centre(k)
                        + f64::from(u8::from(k == m)) * centre(l)
                        + f64::from(u8::from(k == l)) * centre(m);
                    (centre(k) * centre(l) * centre(m) + variance * paired)
                        * primitive_overlap(a, &si.center, b, &sj.center)
                }
                OneElectronOperator::FourthMoment(i, j, k, l) => {
                    let p = a + b;
                    let centre = [
                        (a * si.center.x + b * sj.center.x) / p,
                        (a * si.center.y + b * sj.center.y) / p,
                        (a * si.center.z + b * sj.center.z) / p,
                    ];
                    let axes = [i.index(), j.index(), k.index(), l.index()];
                    // Independent Gaussian raw moments, variance 1/(2p).
                    let variance = 0.5 / p;
                    let mut value = primitive_overlap(a, &si.center, b, &sj.center);
                    for (axis, mean) in centre.into_iter().enumerate() {
                        value *= match axes.iter().filter(|&&a| a == axis).count() {
                            0 => 1.0,
                            1 => mean,
                            2 => mean * mean + variance,
                            3 => mean.powi(3) + 3.0 * mean * variance,
                            _ => {
                                mean.powi(4)
                                    + 6.0 * mean * mean * variance
                                    + 3.0 * variance * variance
                            }
                        };
                    }
                    value
                }
                OneElectronOperator::CartesianMoment(powers) => {
                    let p = a + b;
                    let centre = [
                        (a * si.center.x + b * sj.center.x) / p,
                        (a * si.center.y + b * sj.center.y) / p,
                        (a * si.center.z + b * sj.center.z) / p,
                    ];
                    let mut value = primitive_overlap(a, &si.center, b, &sj.center);
                    for d in 0..3 {
                        // Gaussian expectation recurrence, independent of MD's
                        // Hermite table: m_n = mean*m_(n-1)+(n-1)*variance*m_(n-2).
                        let (mut previous, mut current) = (0.0, 1.0);
                        for order in 1..=powers[d] {
                            let next =
                                centre[d] * current + f64::from(order - 1) * (0.5 / p) * previous;
                            previous = current;
                            current = next;
                        }
                        value *= current;
                    }
                    value
                }
            };
            acc += weight * primitive;
        }
    }
    acc
}

/// Schwarz bound `√((μν|μν))` for a contracted shell pair.
fn schwarz_bound(si: &Shell, sj: &Shell) -> f64 {
    contracted_eri(si, sj, si, sj).abs().sqrt()
}

/// One contracted `(ij|kl)` integral over s shells.
fn contracted_eri(si: &Shell, sj: &Shell, sk: &Shell, sl: &Shell) -> f64 {
    const TWO_PI_POW_2_5: f64 = 34.986_836_655_249_725; // 2 π^{5/2}

    let mut acc = 0.0;
    for (ip, &a) in si.exponents.iter().enumerate() {
        for (jp, &b) in sj.exponents.iter().enumerate() {
            let p = a + b;
            let k_ab = (-(a * b / p) * si.center.distance_squared(&sj.center)).exp();
            let centre_p = si.center.weighted_mean(a, &sj.center, b);
            let w_ij = si.coefficients[ip] * sj.coefficients[jp];

            for (kp, &c) in sk.exponents.iter().enumerate() {
                for (lp, &d) in sl.exponents.iter().enumerate() {
                    let q = c + d;
                    let k_cd = (-(c * d / q) * sk.center.distance_squared(&sl.center)).exp();
                    let centre_q = sk.center.weighted_mean(c, &sl.center, d);
                    let w_kl = sk.coefficients[kp] * sl.coefficients[lp];

                    let alpha = p * q / (p + q);
                    let t = alpha * centre_p.distance_squared(&centre_q);
                    acc += w_ij * w_kl * TWO_PI_POW_2_5 / (p * q * (p + q).sqrt())
                        * k_ab
                        * k_cd
                        * boys_f0(t);
                }
            }
        }
    }
    acc
}

impl IntegralEngine for SOnlyEngine {
    fn name(&self) -> &'static str {
        "native-s"
    }

    fn one_electron(
        &self,
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        operator: OneElectronOperator,
        derivative: Derivative,
    ) -> Result<Matrix<f64>> {
        operator.validate()?;
        require_s_only(basis)?;
        require_value(derivative)?;
        ctx.check_cancelled()?;

        let n = basis.n_functions();
        let mut out = Matrix::zeros_budgeted(ctx, n, n)?;
        // s shells hold one function each, so shell index == function index here.
        for (i, si) in basis.shells.iter().enumerate() {
            ctx.check_cancelled()?;
            for (j, sj) in basis.shells.iter().enumerate().take(i + 1) {
                let value = contracted_one_electron(si, sj, mol, operator);
                out.set(i, j, value);
                out.set(j, i, value); // all three operators are symmetric
            }
        }
        if matches!(operator, OneElectronOperator::CartesianMoment(_)) && !out.all_finite() {
            return Err(QError::Numeric {
                operation: "native-s::cartesian_moment".into(),
                message: "nonfinite Cartesian moment integral".into(),
            });
        }
        Ok(out)
    }

    fn eri_dense(
        &self,
        ctx: &Ctx,
        basis: &BasisSet,
        screening: Screening,
        derivative: Derivative,
    ) -> Result<Vec<f64>> {
        require_s_only(basis)?;
        require_value(derivative)?;

        let n = basis.n_functions();
        let total = n.checked_pow(4).ok_or_else(|| QError::Numeric {
            operation: "eri_dense".into(),
            message: format!("n^4 overflows for n = {n}"),
        })?;
        let bytes = (total * size_of::<f64>()) as u64;
        // Checked, not reserved: the array is returned to the caller, so this
        // function cannot release it and a reservation here would leak.
        //
        // No caller currently holds a matching `Reservation` — this comment used
        // to claim `rhf::run` did, and it never has. The budget therefore bounds
        // each single allocation rather than the live total; see
        // `MemoryBudget::check`.
        if bytes >= qemicore_common::ctx::MemoryBudget::THRESHOLD {
            ctx.memory().check(bytes)?;
        }

        // Schwarz bounds, computed once per shell pair.
        let mut bounds = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                bounds[i * n + j] = schwarz_bound(&basis.shells[i], &basis.shells[j]);
            }
        }

        let mut eri = vec![0.0; total];
        // Eightfold permutational symmetry: compute the canonical wedge, then
        // scatter. Loop order is fixed by index, so the result does not depend
        // on how the work is distributed.
        for i in 0..n {
            ctx.check_cancelled()?;
            for j in 0..=i {
                for k in 0..=i {
                    let l_max = if k == i { j } else { k };
                    for l in 0..=l_max {
                        if bounds[i * n + j] * bounds[k * n + l] < screening.threshold {
                            continue;
                        }
                        let value = contracted_eri(
                            &basis.shells[i],
                            &basis.shells[j],
                            &basis.shells[k],
                            &basis.shells[l],
                        );
                        for (a, b, c, d) in [
                            (i, j, k, l),
                            (j, i, k, l),
                            (i, j, l, k),
                            (j, i, l, k),
                            (k, l, i, j),
                            (l, k, i, j),
                            (k, l, j, i),
                            (l, k, j, i),
                        ] {
                            eri[eri_index(n, a, b, c, d)] = value;
                        }
                    }
                }
            }
        }
        Ok(eri)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_mol::{Atom, Molecule};

    fn h2() -> (Molecule, BasisSet) {
        let mol = Molecule::new(
            vec![
                Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H"),
                Atom::new("H", Point::bohr(0.0, 0.0, 1.4)).expect("H"),
            ],
            0,
            1,
        )
        .expect("h2");
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        (mol, basis)
    }

    #[test]
    fn overlap_diagonal_is_unity() {
        let (mol, basis) = h2();
        let s = SOnlyEngine::new()
            .one_electron(
                &Ctx::new(),
                &mol,
                &basis,
                OneElectronOperator::Overlap,
                Derivative::Value,
            )
            .expect("overlap");
        // Basis functions are normalized, so <mu|mu> = 1 exactly.
        assert!((s.get(0, 0) - 1.0).abs() < 1e-12, "S00 = {}", s.get(0, 0));
        assert!((s.get(1, 1) - 1.0).abs() < 1e-12);
    }

    /// Published value for H2/STO-3G at R = 1.4 bohr: S12 ≈ 0.6593.
    #[test]
    fn overlap_off_diagonal_matches_the_literature() {
        let (mol, basis) = h2();
        let s = SOnlyEngine::new()
            .one_electron(
                &Ctx::new(),
                &mol,
                &basis,
                OneElectronOperator::Overlap,
                Derivative::Value,
            )
            .expect("overlap");
        assert!(
            (s.get(0, 1) - 0.659_3).abs() < 5e-4,
            "S12 = {} (expected ~0.6593)",
            s.get(0, 1)
        );
        assert!(
            (s.get(0, 1) - s.get(1, 0)).abs() < 1e-15,
            "overlap must be symmetric"
        );
    }

    #[test]
    fn overlap_decays_to_zero_at_large_separation() {
        let mol = Molecule::new(
            vec![
                Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H"),
                Atom::new("H", Point::bohr(0.0, 0.0, 60.0)).expect("H"),
            ],
            0,
            1,
        )
        .expect("far");
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let s = SOnlyEngine::new()
            .one_electron(
                &Ctx::new(),
                &mol,
                &basis,
                OneElectronOperator::Overlap,
                Derivative::Value,
            )
            .expect("overlap");
        assert!(s.get(0, 1).abs() < 1e-12, "S12 = {}", s.get(0, 1));
    }

    #[test]
    fn kinetic_and_nuclear_have_the_expected_signs() {
        let (mol, basis) = h2();
        let engine = SOnlyEngine::new();
        let ctx = Ctx::new();
        let t = engine
            .one_electron(
                &ctx,
                &mol,
                &basis,
                OneElectronOperator::Kinetic,
                Derivative::Value,
            )
            .expect("kinetic");
        let v = engine
            .one_electron(
                &ctx,
                &mol,
                &basis,
                OneElectronOperator::NuclearAttraction,
                Derivative::Value,
            )
            .expect("nuclear");
        assert!(t.get(0, 0) > 0.0, "kinetic energy must be positive");
        assert!(v.get(0, 0) < 0.0, "nuclear attraction must be negative");
    }

    #[test]
    fn eri_respects_the_eightfold_symmetry() {
        let (_, basis) = h2();
        let n = basis.n_functions();
        let eri = SOnlyEngine::new()
            .eri_dense(&Ctx::new(), &basis, Screening::default(), Derivative::Value)
            .expect("eri");
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    for l in 0..n {
                        let v = eri[eri_index(n, i, j, k, l)];
                        for (a, b, c, d) in [(j, i, k, l), (i, j, l, k), (k, l, i, j), (l, k, j, i)]
                        {
                            assert!(
                                (v - eri[eri_index(n, a, b, c, d)]).abs() < 1e-14,
                                "({i}{j}|{k}{l}) != ({a}{b}|{c}{d})"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Published value for H2/STO-3G at R = 1.4 bohr: (11|11) ≈ 0.7746.
    #[test]
    fn eri_matches_the_literature() {
        let (_, basis) = h2();
        let n = basis.n_functions();
        let eri = SOnlyEngine::new()
            .eri_dense(&Ctx::new(), &basis, Screening::default(), Derivative::Value)
            .expect("eri");
        let v = eri[eri_index(n, 0, 0, 0, 0)];
        assert!(
            (v - 0.774_6).abs() < 5e-4,
            "(11|11) = {v} (expected ~0.7746)"
        );
    }

    #[test]
    fn p_shells_are_refused_rather_than_approximated() {
        // A basis carrying a p shell could not be built through the public API
        // when this test was written, so construct the guard's input directly.
        let (_, mut basis) = h2();
        basis.shells[0].l = 1;
        let err = require_s_only(&basis).expect_err("must refuse");
        assert_eq!(err.code(), "UNSUPPORTED");
    }

    #[test]
    fn cancellation_is_observed() {
        let (mol, basis) = h2();
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        let err = SOnlyEngine::new()
            .one_electron(
                &ctx,
                &mol,
                &basis,
                OneElectronOperator::Overlap,
                Derivative::Value,
            )
            .expect_err("must cancel");
        assert_eq!(err.code(), "CANCELLED");
    }
}

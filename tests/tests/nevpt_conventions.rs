//! Test-only spin-free contracted-perturber convention witnesses.
//!
//! Original native algebra, not a production NEVPT2 method. Scientific definitions:
//! Guo et al., arXiv:1512.08137 §2.3; Blunt et al., arXiv:2008.00220 §II;
//! Park, arXiv:1907.10180v3 §2. Their article distribution licences do not grant
//! blanket reuse; no article text, code, data or optimized algorithms are copied.

use std::collections::{BTreeMap, BTreeSet};

use qemicore_common::ctx::Ctx;
use qemicore_corr::{
    active::{ActiveHamiltonian, ActiveSpace},
    casci::Sector,
    dyall::{self, Operator},
};
use qemicore_ops::{
    complex::{Complex, inner, norm},
    jordan_wigner,
    pauli::PauliSum,
};
use qemicore_tensor::dense::Matrix;

struct Trial {
    operator: Operator,
    psi: Vec<Complex>,
    coupling: Vec<Complex>,
    dyall: PauliSum,
    groups: BTreeMap<Vec<u8>, Vec<Complex>>,
}

fn model() -> ActiveHamiltonian {
    let mut h = ActiveHamiltonian {
        one_body: Matrix::square(4),
        two_body: vec![0.0; 256],
        core_energy: 0.731,
    };
    let factor =
        |p: usize, q: usize| 0.02 * f64::from(u32::try_from(p.min(q) * 4 + p.max(q) + 1).unwrap());
    for p in 0..4 {
        for q in 0..4 {
            h.one_body.set(
                p,
                q,
                if p == q {
                    [-5.0, -1.0, -0.2, 4.0][p]
                } else {
                    0.017 * f64::from(u32::try_from(p + q + 1).unwrap())
                },
            );
            for r in 0..4 {
                for s in 0..4 {
                    h.two_body[((p * 4 + q) * 4 + r) * 4 + s] = factor(p, q) * factor(r, s);
                }
            }
        }
    }
    h
}

fn key(state: usize, space: &ActiveSpace) -> Vec<u8> {
    (0..4)
        .filter(|p| !space.active.contains(p))
        .map(|p| u8::try_from(((state >> (2 * p)) & 3).count_ones()).unwrap())
        .collect()
}

fn embedded(state: u64, space: &ActiveSpace) -> usize {
    let mut bits = space
        .core
        .iter()
        .fold(0_u64, |bits, &p| bits | (3 << (2 * p)));
    for (slot, &p) in space.active.iter().enumerate() {
        bits |= ((state >> (2 * slot)) & 3) << (2 * p);
    }
    usize::try_from(bits).unwrap()
}

fn trial(h: &ActiveHamiltonian, space: &ActiveSpace, sector: Sector) -> Trial {
    let operator = dyall::run(&Ctx::new(), h, space, sector).unwrap();
    let mut psi = vec![Complex::ZERO; 256];
    for (&state, &c) in operator
        .reference()
        .determinants
        .iter()
        .zip(&operator.reference().coefficients)
    {
        psi[embedded(state, space)] = Complex::real(c);
    }
    let coupling = jordan_wigner::hamiltonian(&h.one_body, &h.two_body)
        .unwrap()
        .apply(&psi)
        .unwrap();
    let base = key(embedded(0, space), space);
    let mut groups: BTreeMap<_, Vec<_>> = BTreeMap::new();
    for (state, &coefficient) in coupling.iter().enumerate() {
        let label = key(state, space);
        if label != base {
            groups
                .entry(label)
                .or_insert_with(|| vec![Complex::ZERO; 256])[state] = coefficient;
        }
    }
    // Small-system oracle cutoff discards only cancellation noise; it is not a
    // production screening parameter or a bound on discarded correlation.
    groups.retain(|_, vector| inner(vector, vector).re > 1e-24);
    let mut g = vec![0.0; 256];
    let m = space.active.len();
    for (p, &a) in space.active.iter().enumerate() {
        for (q, &b) in space.active.iter().enumerate() {
            for (r, &c) in space.active.iter().enumerate() {
                for (s, &d) in space.active.iter().enumerate() {
                    g[((a * 4 + b) * 4 + c) * 4 + d] =
                        operator.active_hamiltonian().two_body[((p * m + q) * m + r) * m + s];
                }
            }
        }
    }
    let dyall = jordan_wigner::hamiltonian(operator.one_body(), &g).unwrap();
    Trial {
        operator,
        psi,
        coupling,
        dyall,
        groups,
    }
}

fn spin_square() -> PauliSum {
    let mut z = PauliSum::new(8).unwrap();
    let mut plus = PauliSum::new(8).unwrap();
    let mut minus = PauliSum::new(8).unwrap();
    for p in 0..4 {
        let ca = jordan_wigner::ladder(8, 2 * p, true).unwrap();
        let aa = jordan_wigner::ladder(8, 2 * p, false).unwrap();
        let cb = jordan_wigner::ladder(8, 2 * p + 1, true).unwrap();
        let ab = jordan_wigner::ladder(8, 2 * p + 1, false).unwrap();
        plus.add_sum(&ca.mul(&ab));
        minus.add_sum(&cb.mul(&aa));
        let mut na = ca.mul(&aa);
        na.scale(Complex::real(0.5));
        z.add_sum(&na);
        let mut nb = cb.mul(&ab);
        nb.scale(Complex::real(-0.5));
        z.add_sum(&nb);
    }
    let mut result = z.mul(&z);
    let mut transverse = plus.mul(&minus);
    transverse.add_sum(&minus.mul(&plus));
    transverse.scale(Complex::real(0.5));
    result.add_sum(&transverse);
    result
}

fn space() -> ActiveSpace {
    ActiveSpace {
        core: vec![0],
        active: vec![1, 2],
        electrons: 2,
    }
}

fn correction(trial: &Trial) -> f64 {
    let mut result = 0.0;
    for vector in trial.groups.values() {
        let n = inner(vector, vector).re;
        let gap = inner(vector, &trial.dyall.apply(vector).unwrap()).re / n
            + trial.operator.constant()
            - trial.operator.reference().energy;
        assert!(gap > 0.0 && gap.is_finite());
        result -= n / gap;
    }
    result
}

#[test]
fn spatial_projectors_cover_eight_classes_and_keep_spin_coupling() {
    let space = space();
    let result = trial(&model(), &space, Sector { alpha: 1, beta: 1 });
    assert_eq!(result.groups.len(), 8);
    let types: BTreeSet<_> = result
        .groups
        .keys()
        .map(|label| (2 - label[0], label[1]))
        .collect();
    assert_eq!(
        types,
        BTreeSet::from([
            (0, 1),
            (0, 2),
            (1, 0),
            (1, 1),
            (1, 2),
            (2, 0),
            (2, 1),
            (2, 2)
        ])
    );
    let spin = spin_square();
    assert!(norm(&spin.apply(&result.psi).unwrap()) < 1e-11);
    for (label, vector) in &result.groups {
        let n = norm(vector);
        assert!(n > 1e-8, "all eight witnesses must be numerically nonzero");
        assert!(norm(&spin.apply(vector).unwrap()) < 1e-10 * n);
        assert!(inner(&result.psi, vector).abs() < 1e-14);
        let action = result.dyall.apply(vector).unwrap();
        for (state, c) in action.iter().enumerate() {
            if key(state, &space) != *label {
                assert!(c.abs() < 1e-12 * n);
            }
        }
        for (other_label, other) in &result.groups {
            if label != other_label {
                assert!(inner(vector, other).abs() < 1e-14);
            }
        }
    }
    let spatial = &result.groups[&vec![1, 0]];
    let spin_split: Vec<_> = spatial
        .iter()
        .enumerate()
        .map(|(state, &c)| if state & 3 == 1 { c } else { Complex::ZERO })
        .collect();
    assert!(norm(&spin_split) > 1e-8);
    assert!(norm(&spin.apply(&spin_split).unwrap()) > 1e-3 * norm(&spin_split));
}

#[test]
fn contracted_norm_formula_matches_full_hylleraas_and_scalar_offsets() {
    let h = model();
    let result = trial(&h, &space(), Sector { alpha: 1, beta: 1 });
    let mut first = vec![Complex::ZERO; 256];
    let shift = result.operator.constant() - result.operator.reference().energy;
    for vector in result.groups.values() {
        let n = inner(vector, vector).re;
        let diagonal = inner(vector, &result.dyall.apply(vector).unwrap()).re + shift * n;
        let amplitude = -n / diagonal;
        assert!(amplitude.is_finite() && amplitude < 0.0);
        for (out, &c) in first.iter_mut().zip(vector) {
            *out += Complex::real(amplitude) * c;
        }
    }
    let applied = result.dyall.apply(&first).unwrap();
    let functional = 2.0 * inner(&first, &result.coupling).re
        + inner(&first, &applied).re
        + shift * inner(&first, &first).re;
    assert!((functional - correction(&result)).abs() < 1e-11);
    let stationarity: Vec<_> = applied
        .iter()
        .zip(&first)
        .zip(&result.coupling)
        .map(|((&a, &b), &c)| a + Complex::real(shift) * b + c)
        .collect();
    for vector in result.groups.values() {
        assert!(inner(vector, &stationarity).abs() < 1e-11);
    }
    let mut shifted = h;
    shifted.core_energy += 2.75;
    let other = trial(&shifted, &space(), Sector { alpha: 1, beta: 1 });
    assert!((correction(&other) - correction(&result)).abs() < 1e-12);
}

#[test]
fn zero_active_canonical_closed_shell_limit_is_spin_summed_mp2() {
    let mut h = model();
    let energies = [-5.0, -3.0, 2.0, 4.0];
    let g = |p, q, r, s| h.two_body[((p * 4 + q) * 4 + r) * 4 + s];
    for (p, &energy) in energies.iter().enumerate() {
        for q in 0..4 {
            let mut value = if p == q { energy } else { 0.0 };
            for i in 0..2 {
                value -= 2.0 * g(p, q, i, i) - g(p, i, i, q);
            }
            h.one_body.set(p, q, value);
        }
    }
    let mut mp2 = 0.0;
    for i in 0..2 {
        for j in 0..2 {
            for a in 2..4 {
                for b in 2..4 {
                    mp2 += g(i, a, j, b) * (2.0 * g(i, a, j, b) - g(i, b, j, a))
                        / (energies[i] + energies[j] - energies[a] - energies[b]);
                }
            }
        }
    }
    let space = ActiveSpace {
        core: vec![0, 1],
        active: vec![],
        electrons: 0,
    };
    let result = trial(&h, &space, Sector { alpha: 0, beta: 0 });
    assert!(mp2 < -1e-6);
    assert!((correction(&result) - mp2).abs() < 1e-12);
}

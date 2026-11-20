use super::super::{Sector, states};
use super::*;

#[test]
fn exact_dyadic_pauli_entries_are_contained_without_tolerance() {
    let ctx = Ctx::new();
    for seed in 0..7 {
        let h =
            Matrix::from_col_major(2, 2, vec![f64::from(seed) / 8., -0.25, -0.25, -0.5]).unwrap();
        // Dyadic products and sums here are all exactly representable; there is
        // no Pauli pruning at these magnitudes and no floating oracle tolerance.
        let w = [0.5, -0.25, -0.25, f64::from(seed) / 8.];
        let mut g = vec![0.; 16];
        for p in 0..2 {
            for q in 0..2 {
                for r in 0..2 {
                    for s in 0..2 {
                        g[((p * 2 + q) * 2 + r) * 2 + s] = w[p * 2 + q] * w[r * 2 + s];
                    }
                }
            }
        }
        let exact = qemicore_ops::jordan_wigner::hamiltonian(&h, &g)
            .unwrap()
            .to_matrix()
            .unwrap();
        for a in 0..=2 {
            for b in 0..=2 {
                let states = states(&ctx, 2, Sector { alpha: a, beta: b }, 4).unwrap();
                let (lo, hi) = build(&ctx, &h, &g, None, &states).unwrap();
                for (i, &p) in states.iter().enumerate() {
                    for (j, &q) in states.iter().enumerate() {
                        let v = exact.get(usize::try_from(p).unwrap(), usize::try_from(q).unwrap());
                        assert!(lo.get(i, j) <= v && v <= hi.get(i, j));
                        assert_eq!(lo.get(i, j).to_bits(), lo.get(j, i).to_bits());
                        assert_eq!(hi.get(i, j).to_bits(), hi.get(j, i).to_bits());
                    }
                }
            }
        }
    }
}

#[test]
fn half_subnormal_contributions_and_large_cancellation_remain_enclosed() {
    let ctx = Ctx::new();
    let (lo, hi) = build(&ctx, &Matrix::square(1), &[f64::from_bits(1)], None, &[3]).unwrap();
    assert!(lo.get(0, 0) <= f64::from_bits(1) && hi.get(0, 0) >= f64::from_bits(1));
    let h = Matrix::from_col_major(1, 1, vec![9_007_199_254_740_992.]).unwrap();
    let (lo, hi) = build(&ctx, &h, &[-18_014_398_509_481_982.], None, &[3]).unwrap();
    // Two h contributions plus g, in exact real arithmetic, equal 2.
    assert!(lo.get(0, 0) <= 2. && hi.get(0, 0) >= 2.);
}

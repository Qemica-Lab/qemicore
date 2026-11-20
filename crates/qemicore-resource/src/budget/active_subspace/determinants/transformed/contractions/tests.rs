use super::*;

#[test]
fn staged_endpoints_contain_exact_dyadic_direct_contractions() {
    let ctx = Ctx::new();
    for a in 1..=4 {
        for n in 1..=a.min(3) {
            for seed in 0..3 {
                let mut h = Matrix::square(a);
                for p in 0..a {
                    for q in 0..a {
                        h.set(p, q, ((p + q + seed) % 5) as f64 / 4. - 0.5);
                    }
                }
                let mut g = vec![0.; a.pow(4)];
                for p in 0..a {
                    for q in 0..a {
                        for r in 0..a {
                            for s in 0..a {
                                g[((p * a + q) * a + r) * a + s] =
                                    ((p + q + r + s + seed) % 7) as f64 / 4. - 0.75;
                            }
                        }
                    }
                }
                let mut c = Matrix::zeros(a, n);
                for mu in 0..a {
                    for p in 0..n {
                        c.set(mu, p, ((2 * mu + p + seed) % 5) as f64 / 4. - 0.5);
                    }
                }
                let (lo, hi, lg, ug) = build(&ctx, &h, &g, &c).unwrap();
                // Small dyadic products/sums are exactly representable in binary64.
                // The independent reference is an unstaged O(A^4 n^4) contraction.
                for p in 0..n {
                    for q in 0..n {
                        let mut exact = 0.;
                        for mu in 0..a {
                            for nu in 0..a {
                                exact += c.get(mu, p) * h.get(mu, nu) * c.get(nu, q);
                            }
                        }
                        assert!(lo.get(p, q) <= exact && exact <= hi.get(p, q));
                        assert_eq!(lo.get(p, q).to_bits(), lo.get(q, p).to_bits());
                        assert_eq!(hi.get(p, q).to_bits(), hi.get(q, p).to_bits());
                        for r in 0..n {
                            for s in 0..n {
                                let mut exact = 0.;
                                for mu in 0..a {
                                    for nu in 0..a {
                                        for rho in 0..a {
                                            for sigma in 0..a {
                                                exact += c.get(mu, p)
                                                    * c.get(nu, q)
                                                    * c.get(rho, r)
                                                    * c.get(sigma, s)
                                                    * g[((mu * a + nu) * a + rho) * a + sigma];
                                            }
                                        }
                                    }
                                }
                                let orbit = indices(n, p, q, r, s);
                                for i in orbit {
                                    assert!(lg[i] <= exact && exact <= ug[i]);
                                    assert_eq!(lg[i].to_bits(), lg[orbit[0]].to_bits());
                                    assert_eq!(ug[i].to_bits(), ug[orbit[0]].to_bits());
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn intersections_refuse_disjoint_values_and_preserve_singletons() {
    assert!(intersection(I { lo: 0., hi: 1. }, I { lo: 2., hi: 3. }).is_err());
    let v = intersection(I { lo: -2., hi: 4. }, I::point(1.)).unwrap();
    assert_eq!(v.lo.to_bits(), 1_f64.to_bits());
    assert_eq!(v.hi.to_bits(), 1_f64.to_bits());
}

#[test]
fn half_subnormal_transform_does_not_silently_become_zero() {
    let h = Matrix::from_col_major(1, 1, vec![f64::from_bits(1)]).unwrap();
    let c = Matrix::from_col_major(1, 1, vec![0.5]).unwrap();
    let (lo, hi, lg, ug) = build(&Ctx::new(), &h, &[f64::from_bits(1)], &c).unwrap();
    assert!(lo.get(0, 0) <= 0. && hi.get(0, 0) > 0.);
    assert!(lg[0] <= 0. && ug[0] > 0.);
}

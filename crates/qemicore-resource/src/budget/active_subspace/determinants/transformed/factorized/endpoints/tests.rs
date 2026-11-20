use super::*;

#[test]
fn factor_endpoints_contain_independent_exact_dyadic_ao_contractions() {
    for a in 1..=4 {
        for n in 1..=a.min(3) {
            let mut h = Matrix::square(a);
            let mut factors = vec![Matrix::square(a); 3];
            for p in 0..a {
                for q in 0..a {
                    h.set(p, q, (p + q) as f64 / 4. - 1.);
                    for (l, f) in factors.iter_mut().enumerate() {
                        f.set(p, q, ((p + q + l) % 5) as f64 / 8. - 0.25);
                    }
                }
            }
            let mut c = Matrix::zeros(a, n);
            for mu in 0..a {
                for p in 0..n {
                    c.set(mu, p, ((2 * mu + p) % 5) as f64 / 4. - 0.5);
                }
            }
            let out = transform(
                &Ctx::new(),
                Source {
                    one_body: &h,
                    factors: &factors,
                    coefficients: &c,
                },
            )
            .unwrap();
            for p in 0..n {
                for q in 0..n {
                    let mut one = 0.;
                    for mu in 0..a {
                        for nu in 0..a {
                            one += c.get(mu, p) * h.get(mu, nu) * c.get(nu, q);
                        }
                    }
                    assert!(out.lo.get(p, q) <= one && one <= out.hi.get(p, q));
                    for (f, (lo, hi)) in factors.iter().zip(&out.pairs) {
                        let mut value = 0.;
                        for mu in 0..a {
                            for nu in 0..a {
                                value += c.get(mu, p) * f.get(mu, nu) * c.get(nu, q);
                            }
                        }
                        assert!(lo.get(p, q) <= value && value <= hi.get(p, q));
                        assert_eq!(lo.get(p, q).to_bits(), lo.get(q, p).to_bits());
                        assert_eq!(hi.get(p, q).to_bits(), hi.get(q, p).to_bits());
                    }
                    for r in 0..n {
                        for s in 0..n {
                            // Every small dyadic operation is exact in binary64.
                            // This direct AO quartet sum does not transform factors first.
                            let mut exact = 0.;
                            for mu in 0..a {
                                for nu in 0..a {
                                    for rho in 0..a {
                                        for sigma in 0..a {
                                            let g: f64 = factors
                                                .iter()
                                                .map(|f| f.get(mu, nu) * f.get(rho, sigma))
                                                .sum();
                                            exact += c.get(mu, p)
                                                * c.get(nu, q)
                                                * c.get(rho, r)
                                                * c.get(sigma, s)
                                                * g;
                                        }
                                    }
                                }
                            }
                            let orbit = super::super::super::contractions::indices(n, p, q, r, s);
                            for i in orbit {
                                assert!(out.lg[i] <= exact && exact <= out.ug[i]);
                                assert_eq!(out.lg[i].to_bits(), out.lg[orbit[0]].to_bits());
                                assert_eq!(out.ug[i].to_bits(), out.ug[orbit[0]].to_bits());
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn actual_products_enclose_underflow_without_pruning_and_refuse_overflow() {
    let tiny = Matrix::from_col_major(1, 1, vec![f64::from_bits(1)]).unwrap();
    let (lo, hi) = actual(&Ctx::new(), &[tiny], 1).unwrap();
    assert!(lo[0] <= 0. && hi[0] > 0.);
    let huge = Matrix::from_col_major(1, 1, vec![f64::MAX]).unwrap();
    assert!(actual(&Ctx::new(), &[huge], 1).is_err());
}

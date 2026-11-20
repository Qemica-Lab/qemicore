use super::*;
use qemicore_common::ctx::{Progress, ProgressSink};
use qemicore_ops::jordan_wigner;
use qemicore_tensor::linalg;
use std::{cmp::Ordering, sync::Arc};

// Exact integer comparison of a normal binary64 value with n/d, not another
// floating-point evaluation. Test operands keep all cross-products in i128.
fn compare(x: f64, n: i128, d: i128) -> Ordering {
    assert!(d > 0 && x.is_finite());
    if n == 0 {
        return x.partial_cmp(&0.).unwrap();
    }
    if x == 0. {
        return 0.cmp(&n);
    }
    let bits = x.to_bits();
    let exponent = i32::try_from((bits >> 52) & 0x7ff).unwrap();
    assert_ne!(exponent, 0, "subnormal operand");
    let power = exponent - 1023 - 52;
    let mut mantissa = i128::from((bits & ((1_u64 << 52) - 1)) | (1_u64 << 52));
    if x.is_sign_negative() {
        mantissa = -mantissa;
    }
    let shift = power.unsigned_abs();
    if power >= 0 {
        let xn = mantissa.checked_shl(shift).unwrap();
        return xn.checked_mul(d).unwrap().cmp(&n);
    }
    // With d < 2^60 the left side is below 2^113. If n 2^shift leaves i128 it
    // is larger still in magnitude, so only its sign decides.
    assert!(d < 1 << 60);
    let scaled = (shift < 126)
        .then(|| n.checked_mul(1_i128 << shift))
        .flatten();
    scaled.map_or_else(|| 0.cmp(&n), |rhs| (mantissa * d).cmp(&rhs))
}
fn contains(x: I, n: i128, d: i128) {
    assert_ne!(
        compare(x.lo, n, d),
        Ordering::Greater,
        "{x:?} misses {n}/{d}"
    );
    assert_ne!(compare(x.hi, n, d), Ordering::Less, "{x:?} misses {n}/{d}");
}
fn at_least(x: f64, n: i128, d: i128) {
    assert_ne!(compare(x, n, d), Ordering::Less, "{x:e} is below {n}/{d}");
}

// Double-double reference arithmetic built from error-free transformations.
// About 104 significant bits, against the 53 of the endpoints under test.
#[derive(Clone, Copy, Debug)]
struct Dd(f64, f64);
fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let v = s - a;
    Dd(s, (a - (s - v)) + (b - v))
}
impl Dd {
    fn of(x: f64) -> Self {
        Self(x, 0.)
    }
    fn plus(self, o: Self) -> Self {
        let (s, t) = (two_sum(self.0, o.0), two_sum(self.1, o.1));
        let c = two_sum(s.0, s.1 + t.0);
        two_sum(c.0, c.1 + t.1)
    }
    fn minus(self, o: Self) -> Self {
        self.plus(Self(-o.0, -o.1))
    }
    fn times(self, o: Self) -> Self {
        let p = self.0 * o.0;
        two_sum(p, self.0.mul_add(o.0, -p) + (self.0 * o.1 + self.1 * o.0))
    }
    fn half(self) -> Self {
        Self(self.0 * 0.5, self.1 * 0.5)
    }
    fn abs(self) -> Self {
        if self.sign() < 0. {
            Self(-self.0, -self.1)
        } else {
            self
        }
    }
    fn sign(self) -> f64 {
        if self.0 == 0. { self.1 } else { self.0 }
    }
}

type DdMatrix = Vec<Vec<Dd>>;
fn dd_product(a: &DdMatrix, b: &DdMatrix) -> DdMatrix {
    let n = a.len();
    (0..n)
        .map(|p| {
            (0..n)
                .map(|q| (0..n).fold(Dd::of(0.), |s, r| s.plus(a[p][r].times(b[r][q]))))
                .collect()
        })
        .collect()
}
fn dd_identity(n: usize) -> DdMatrix {
    (0..n)
        .map(|p| {
            (0..n)
                .map(|q| Dd::of(f64::from(u8::from(p == q))))
                .collect()
        })
        .collect()
}
// Newton-Schulz X <- X (3 I - G X^2) / 2 from X = I, quadratically convergent
// for ||G - I|| < 1. Returns X and the largest entry of its residual X G X - I.
fn dd_inverse_root(g: &DdMatrix) -> (DdMatrix, f64) {
    let n = g.len();
    let mut x = dd_identity(n);
    for _ in 0..8 {
        let gxx = dd_product(g, &dd_product(&x, &x));
        let mut step = dd_identity(n);
        for p in 0..n {
            for q in 0..n {
                let three = Dd::of(3. * f64::from(u8::from(p == q)));
                step[p][q] = three.minus(gxx[p][q]).half();
            }
        }
        x = dd_product(&x, &step);
    }
    let residual = dd_product(&x, &dd_product(g, &x));
    let mut worst = 0_f64;
    for (p, row) in residual.iter().enumerate() {
        for (q, &v) in row.iter().enumerate() {
            let r = v.minus(Dd::of(f64::from(u8::from(p == q))));
            worst = worst.max(r.abs().0);
        }
    }
    (x, worst)
}

fn identity(n: usize) -> Matrix<f64> {
    let mut c = Matrix::square(n);
    for i in 0..n {
        c.set(i, i, 1.);
    }
    c
}
// Symmetric h in eighths and eightfold-symmetric ERIs in sixteenths, as integers.
fn integers(n: usize) -> (Vec<i128>, Vec<i128>) {
    let h = |p: usize, q: usize| ((p + q) % 5) as i128 - 4;
    let w = |p: usize, q: usize| ((p + q) % 3) as i128 - 1;
    let mut one = Vec::new();
    let mut two = Vec::new();
    for p in 0..n {
        for q in 0..n {
            one.push(h(p, q));
            for r in 0..n {
                for s in 0..n {
                    two.push(w(p, q) * w(r, s));
                }
            }
        }
    }
    (one, two)
}
fn fixture(n: usize) -> (Matrix<f64>, Vec<f64>) {
    let (one, two) = integers(n);
    let mut h = Matrix::square(n);
    for p in 0..n {
        for q in 0..n {
            h.set(p, q, one[p * n + q] as f64 / 8.);
        }
    }
    (h, two.iter().map(|&v| v as f64 / 16.).collect())
}

// Independent dense evaluation in another crate: Jordan-Wigner matrices of
// both operators, the largest |eigenvalue| of their difference on the whole
// Fock space, and the largest same-index eigenvalue shift over every sector.
fn shifts(a: (&Matrix<f64>, &[f64]), b: (&Matrix<f64>, &[f64])) -> (f64, f64) {
    let ctx = Ctx::new();
    let n = a.0.rows();
    let dense = |(h, g): (&Matrix<f64>, &[f64])| {
        jordan_wigner::hamiltonian(h, g)
            .unwrap()
            .to_matrix()
            .unwrap()
    };
    let (x, y) = (dense(a), dense(b));
    let norm = linalg::eigh(&ctx, &x.axpy(-1., &y).unwrap())
        .unwrap()
        .0
        .iter()
        .fold(0_f64, |m, v| m.max(v.abs()));
    let mut shift = 0_f64;
    for alpha in 0..=n {
        for beta in 0..=n {
            let states: Vec<_> = (0..1_usize << (2 * n))
                .filter(|&s| {
                    (0..n).filter(|&p| s & (1 << (2 * p)) != 0).count() == alpha
                        && (0..n).filter(|&p| s & (2 << (2 * p)) != 0).count() == beta
                })
                .collect();
            let spectrum = |m: &Matrix<f64>| {
                let mut block = Matrix::square(states.len());
                for (i, &p) in states.iter().enumerate() {
                    for (j, &q) in states.iter().enumerate() {
                        block.set(i, j, m.get(p, q));
                    }
                }
                linalg::eigh(&ctx, &block).unwrap().0
            };
            for (u, v) in spectrum(&x).iter().zip(&spectrum(&y)) {
                shift = shift.max((u - v).abs());
            }
        }
    }
    (norm, shift)
}

#[test]
fn binomial_table_is_the_exact_central_binomial_series() {
    let mut choose = 1_u64;
    for (i, &c) in BINOMIAL.iter().enumerate() {
        let k = i as u64 + 1;
        // binom(2k,k) = binom(2k-2,k-1) * 2 (2k-1) / k, exact in integers.
        choose = choose * 2 * (2 * k - 1) / k;
        let sign = if k % 2 == 1 { -1 } else { 1 };
        assert_eq!(
            compare(c, sign * i128::from(choose), 1 << (2 * k)),
            Ordering::Equal
        );
        assert!(c.abs() < 1. && (i == 0 || c.abs() < BINOMIAL[i - 1].abs()));
    }
    assert_eq!(BINOMIAL.len(), SERIES_TERMS);
}

#[test]
fn diagonal_dyadic_metric_series_encloses_closed_form_inverse_roots() {
    // G = diag(s^2) with s = k/4096 has X = diag(4096/k): X - 1 = (4096-k)/k.
    let scales = [4097_i128, 4095, 4096, 4094];
    let n = scales.len();
    let mut d = vec![I::ZERO; n * n];
    for (i, &k) in scales.iter().enumerate() {
        let s = k as f64 / 4096.;
        // s^2 - 1 needs at most 25 significant bits: exact in binary64.
        d[i * n + i] = I::point(s * s - 1.);
        assert_eq!(
            compare(s * s - 1., k * k - (1 << 24), 1 << 24),
            Ordering::Equal
        );
    }
    let delta = row_norm(&d, n).unwrap();
    let (shift, eps) = inverse_root(&Ctx::new(), &d, n, delta).unwrap();
    let mut exact = 0_f64;
    for (i, &k) in scales.iter().enumerate() {
        for j in 0..n {
            if i == j {
                contains(shift[i * n + j], 4096 - k, k);
                at_least(eps, (4096 - k).abs(), k);
                exact = exact.max((4096 - k).abs() as f64 / k as f64);
                // Not vacuous: rounding and the 2^-70-scale tail only, far
                // below the second-order term 3 d^2 / 8 of about 1e-7.
                let v = shift[i * n + j];
                assert!(v.hi - v.lo < 1e-17);
            } else {
                contains(shift[i * n + j], 0, 1);
                assert!(shift[i * n + j].hi < 1e-20);
            }
        }
    }
    assert!(eps < exact * (1. + 1e-9));
}

#[test]
fn series_tail_covers_the_omitted_terms_far_outside_the_public_domain() {
    // G = diag(9/16, 25/16): X - 1 = diag(1/3, -1/5). Six terms of the series
    // in D = diag(-7/16, 9/16) miss either by more than 1e-4, so only the
    // geometric tail can make the enclosures hold.
    let d = [I::point(-0.4375), I::ZERO, I::ZERO, I::point(0.5625)];
    let delta = row_norm(&d, 2).unwrap();
    assert_eq!(delta.to_bits(), 0.5625_f64.to_bits());
    let (shift, eps) = inverse_root(&Ctx::new(), &d, 2, delta).unwrap();
    contains(shift[0], 1, 3);
    contains(shift[3], -1, 5);
    contains(shift[1], 0, 1);
    contains(shift[2], 0, 1);
    at_least(eps, 1, 3);
    // The tail is (9/16)^7 / (7/16) on both sides of every entry.
    let tail = 9_i128.pow(7);
    let unit = 7 * 16_i128.pow(6);
    at_least(shift[1].hi, tail, unit);
    assert!(shift[1].hi < tail as f64 / unit as f64 * (1. + 1e-12));
    assert!(shift[0].hi - shift[0].lo < 2.1 * shift[1].hi);
    // The explicit partial sums alone, in exact integers over 2^34: both miss.
    let numerators = [-512_i128, 384, -320, 280, -252, 231];
    for (x, target, entry) in [(-7_i128, (1_i128, 3_i128), 0), (9, (-1, 5), 3)] {
        let partial: i128 = numerators
            .iter()
            .zip(0_u32..)
            .map(|(c, k)| c * x.pow(k + 1) * 16_i128.pow(5 - k))
            .sum();
        let scale = 1024 * 16_i128.pow(6);
        let miss = (partial * target.1 - target.0 * scale).abs();
        assert!(
            miss * 10_000 > target.1 * scale,
            "partial sum already there"
        );
        // The enclosure's midpoint is that partial sum up to rounding.
        let mid = 0.5 * (shift[entry].lo + shift[entry].hi);
        assert!((mid - partial as f64 / scale as f64).abs() < 1e-15);
    }
}

#[test]
fn weights_and_composition_round_the_exact_polynomials_upward() {
    // 2 (max(3,1) + max(1,2) + 0) = 10.
    let w = weight(&[-3., 1., 0.], &[-1., 2., 0.]).unwrap();
    assert!((10. ..10. + 1e-14).contains(&w));
    assert_eq!(weight(&[], &[]).unwrap().to_bits(), 0_f64.to_bits());
    // eps = 1/4: (25/16 - 1) 3 + (625/256 - 1) 5 = 2277/256.
    let b = correction(0.25, 3., 5.).unwrap();
    at_least(b, 2277, 256);
    assert!(b < 2277. / 256. * (1. + 1e-14));
    // eps = 2^-12 with unit weights: e1 = (2^13 + 1) / 2^24 and
    // e2 = 2 e1 + e1^2, in exact integers over 2^48.
    let e1 = (1_i128 << 13) + 1;
    let exact = 3 * e1 * (1 << 24) + e1 * e1;
    let b = correction(1. / 4096., 1., 1.).unwrap();
    at_least(b, exact, 1 << 48);
    assert!(b < exact as f64 / 2_f64.powi(48) * (1. + 1e-14));
    assert_eq!(correction(0., 7., 9.).unwrap().to_bits(), 0_f64.to_bits());
}

#[test]
fn dense_series_encloses_a_double_double_inverse_root() {
    let n = 3;
    let m = [[3., -2., 1.], [-2., -1., 2.], [1., 2., 2.]];
    let scale = 1. / 8192.;
    let mut d = Vec::new();
    let mut g = dd_identity(n);
    for p in 0..n {
        for q in 0..n {
            d.push(I::point(m[p][q] * scale));
            g[p][q] = g[p][q].plus(Dd::of(m[p][q] * scale));
        }
    }
    let delta = row_norm(&d, n).unwrap();
    assert!(delta >= 6. * scale && delta < MAX_DEFECT);
    let (shift, eps) = inverse_root(&Ctx::new(), &d, n, delta).unwrap();
    let (x, residual) = dd_inverse_root(&g);
    assert!(residual < 1e-28, "reference residual {residual:e}");
    let mut norm = Dd::of(0.);
    for p in 0..n {
        let mut row = Dd::of(0.);
        for q in 0..n {
            let exact = x[p][q].minus(Dd::of(f64::from(u8::from(p == q))));
            let v = shift[p * n + q];
            assert!(exact.minus(Dd::of(v.lo)).sign() >= 0., "{p},{q} below");
            assert!(Dd::of(v.hi).minus(exact).sign() >= 0., "{p},{q} above");
            // The reference is resolved far below the enclosure it is held to,
            // and the enclosure is far below the second-order term 3 D^2 / 8.
            assert!(v.hi - v.lo > 1e6 * residual && v.hi - v.lo < 1e-16);
            row = row.plus(exact.abs());
        }
        if row.minus(norm).sign() > 0. {
            norm = row;
        }
    }
    assert!(Dd::of(eps).minus(norm).sign() >= 0.);
    assert!(eps < norm.0 * (1. + 1e-12));
}

#[test]
fn dense_dyadic_metric_defect_encloses_the_exact_integer_contraction() {
    // Everything in sixty-fourths; an unsymmetric C so a transposed index shows.
    let (a, n) = (4, 3);
    let s = |mu: usize, nu: usize| {
        if mu == nu {
            64
        } else {
            ((mu + nu) % 3) as i128 - 1
        }
    };
    let c = |mu: usize, p: usize| ((2 * mu + 5 * p) % 7) as i128 - 3 + 60 * i128::from(mu == p);
    let mut overlap = Matrix::square(a);
    let mut coefficients = Matrix::zeros(a, n);
    for mu in 0..a {
        for nu in 0..a {
            overlap.set(mu, nu, s(mu, nu) as f64 / 64.);
        }
        for p in 0..n {
            coefficients.set(mu, p, c(mu, p) as f64 / 64.);
        }
    }
    let (d, delta) = defect(&Ctx::new(), &overlap, &coefficients).unwrap();
    let unit = 64_i128.pow(3);
    let mut worst = 0;
    for p in 0..n {
        let mut row = 0;
        for q in 0..n {
            let mut exact = -unit * i128::from(p == q);
            for mu in 0..a {
                for nu in 0..a {
                    exact += c(mu, p) * s(mu, nu) * c(nu, q);
                }
            }
            contains(d[p * n + q], exact, unit);
            assert!(d[p * n + q].hi - d[p * n + q].lo < 1e-13);
            row += exact.abs();
        }
        worst = worst.max(row);
    }
    at_least(delta, worst, unit);
    assert!(delta < worst as f64 / unit as f64 * (1. + 1e-12));
}

#[test]
fn scaled_identity_frame_matches_closed_forms_and_bounds_the_exact_operator_shift() {
    // S = I and C = diag(k/4096): G = diag(s^2), X = diag(1/s), so the Lowdin
    // frame is the AO basis itself and its operator is the unscaled H(h, g).
    let scales = [4097_i128, 4095, 4096];
    let n = scales.len();
    let (h, g) = fixture(n);
    let (one, two) = integers(n);
    let mut c = Matrix::square(n);
    for (i, &k) in scales.iter().enumerate() {
        c.set(i, i, k as f64 / 4096.);
    }
    let source = Source {
        one_body: &h,
        two_body: &g,
        coefficients: &c,
    };
    let r = run(&Ctx::new(), &identity(n), source).unwrap();
    assert_eq!((r.ao_functions(), r.orbitals()), (n, n));

    // delta = max |s^2 - 1| = (2^13 + 1) / 2^24 and eps = max |1/s - 1| = 1/4095.
    at_least(r.metric_defect_upper(), (1 << 13) + 1, 1 << 24);
    assert!(r.metric_defect_upper() < 8193. / 16_777_216. * (1. + 1e-10));
    at_least(r.orthonormalizer_shift_upper(), 1, 4095);
    assert!(r.orthonormalizer_shift_upper() < (1. + 1e-9) / 4095.);

    // Exact integer one-norms of s_p h_pq s_q and s_p s_q s_r s_s (pq|rs).
    let (mut w1, mut w2) = (0, 0);
    let mut scaled_h = Matrix::square(n);
    let mut scaled_g = vec![0.; n.pow(4)];
    for p in 0..n {
        for q in 0..n {
            w1 += 2 * (scales[p] * one[p * n + q] * scales[q]).abs();
            scaled_h.set(p, q, c.get(p, p) * h.get(p, q) * c.get(q, q));
            for r in 0..n {
                for s in 0..n {
                    let i = ((p * n + q) * n + r) * n + s;
                    w2 += 2 * (scales[p] * scales[q] * scales[r] * scales[s] * two[i]).abs();
                    scaled_g[i] = c.get(p, p) * c.get(q, q) * c.get(r, r) * c.get(s, s) * g[i];
                }
            }
        }
    }
    at_least(r.one_body_weight_upper_ha(), w1, 1 << 27);
    at_least(r.two_body_weight_upper_ha(), w2, 1 << 52);
    assert!(r.one_body_weight_upper_ha() < w1 as f64 / 2_f64.powi(27) * (1. + 1e-12));
    assert!(r.two_body_weight_upper_ha() < w2 as f64 / 2_f64.powi(52) * (1. + 1e-12));

    let (norm, shift) = shifts((&h, &g), (&scaled_h, &scaled_g));
    let b = r.correction_upper_ha();
    eprintln!(
        "scaled identity frame: b {b:.6e}, exact operator-difference norm {norm:.6e} \
         (ratio {:.2}), largest sector eigenvalue shift {shift:.6e}",
        b / norm
    );
    assert!(norm > 1e-4 && shift > 1e-4, "vacuous witness");
    assert!(shift <= norm * (1. + 1e-9) && norm <= b);

    let term = r.term();
    assert_eq!(term.kind, TermKind::Numeric);
    assert_eq!(term.basis, ConfidenceBasis::Bound);
    assert_eq!(term.minus.to_bits(), b.to_bits());
    assert_eq!(term.plus.to_bits(), b.to_bits());
    let text = term.source.unwrap();
    assert!(text.starts_with(METHOD) && text.contains("not verified to be the physical overlap"));
}

#[test]
fn spin_factors_are_attained_by_exact_fully_occupied_witnesses() {
    // S = I and C = s I with s = 4095/4096: the Lowdin frame is the AO basis, so
    // the model reads s^2 h and s^4 g where the frame has h and g. No test-side
    // weight enters: each target is the closed-form shift of one eigenstate.
    let k = 4095_i128;
    let s = k as f64 / 4096.;
    let check =
        |n: usize, h: f64, model_h: f64, g: &[f64], model_g: &[f64], exact: (i128, i128)| {
            let mut c = Matrix::square(n);
            let (mut one, mut model_one) = (Matrix::square(n), Matrix::square(n));
            for p in 0..n {
                c.set(p, p, s);
                one.set(p, p, h);
                model_one.set(p, p, model_h);
            }
            let source = Source {
                one_body: &one,
                two_body: g,
                coefficients: &c,
            };
            let r = run(&Ctx::new(), &identity(n), source).unwrap();
            let (norm, shift) = shifts((&one, g), (&model_one, model_g));
            let target = exact.0 as f64 / exact.1 as f64;
            // The dense reference reproduces the closed form, in the largest
            // difference eigenvalue and in the fully occupied sector's only state.
            assert!(
                (norm - target).abs() < 1e-12 * target,
                "{norm:e} {target:e}"
            );
            assert!(
                (shift - target).abs() < 1e-12 * target,
                "{shift:e} {target:e}"
            );
            // Half of either weight would fall below the exact shift; twice it
            // would leave the upper side by a factor of two.
            let b = r.correction_upper_ha();
            at_least(b, exact.0, exact.1);
            assert!(b < target * (1. + 1e-8), "{b:e} {target:e}");
            r
        };

    // One orbital, h = -3/4 and no repulsion: H = h (n_up + n_down). The doubly
    // occupied state moves by 2 |h| (1 - s^2) = 24573 / 2^25.
    assert_eq!(3 * ((1 << 24) - k * k), 24_573);
    let model_h = -((3 * k * k) as f64) / 2_f64.powi(26);
    assert_eq!(compare(model_h, -3 * k * k, 1 << 26), Ordering::Equal);
    let r = check(1, -0.75, model_h, &[0.], &[0.], (24_573, 1 << 25));
    at_least(r.one_body_weight_upper_ha(), 3 * k * k, 1 << 25);
    assert_eq!(r.two_body_weight_upper_ha().to_bits(), 0_f64.to_bits());

    // Two orbitals, h = 0 and only (00|11) = (11|00) = J = 1/2: H = J n_0 n_1.
    // The four-electron state moves by 4 J (1 - s^4) = 2 (2^48 - k^4) / 2^48.
    let mut g = vec![0.; 16];
    let mut model_g = vec![0.; 16];
    let scaled = k.pow(4) as f64 / 2_f64.powi(49);
    assert_eq!(compare(scaled, k.pow(4), 1 << 49), Ordering::Equal);
    for i in [3, 12] {
        g[i] = 0.5;
        model_g[i] = scaled;
    }
    let r = check(2, 0., 0., &g, &model_g, ((1 << 48) - k.pow(4), 1 << 47));
    at_least(r.two_body_weight_upper_ha(), k.pow(4), 1 << 47);
    assert_eq!(r.one_body_weight_upper_ha().to_bits(), 0_f64.to_bits());
}

// Two AOs with overlap 1 - 2^-k and their normalized difference, plus one
// orthogonal AO. Returns S, C, h, g and the plain binary64 value of G_11.
fn near_dependent(k: i32, x: f64) -> (Matrix<f64>, Matrix<f64>, Matrix<f64>, Vec<f64>, f64) {
    let s = 1. - 2_f64.powi(-k);
    let mut overlap = identity(3);
    overlap.set(0, 1, s);
    overlap.set(1, 0, s);
    let mut c = Matrix::zeros(3, 2);
    c.set(0, 0, x);
    c.set(1, 0, -x);
    c.set(2, 1, 1.);
    let mut h = Matrix::square(3);
    h.set(0, 0, -1.);
    h.set(1, 1, -1.);
    h.set(0, 1, -s);
    h.set(1, 0, -s);
    h.set(0, 2, 2_f64.powi(-19));
    h.set(2, 0, 2_f64.powi(-19));
    h.set(2, 2, -0.5);
    let mut g = vec![0.; 81];
    g[80] = 0.5;
    // The straightforward evaluation, left to right in index order.
    let mut naive = 0.;
    for mu in 0..3 {
        for nu in 0..3 {
            naive += c.get(mu, 0) * overlap.get(mu, nu) * c.get(nu, 0);
        }
    }
    (overlap, c, h, g, naive)
}

#[test]
fn nearly_dependent_frame_encloses_the_defect_plain_arithmetic_loses() {
    // x = 2^18 + 1: exactly G_11 = 2 x^2 2^-37 = 1 + (2^19 + 1) / 2^36, G_12 = 0
    // and G_22 = 1, while every plain binary64 partial sum rounds to G_11 = 1.
    let x = 262_145_f64;
    let (overlap, c, h, g, naive) = near_dependent(37, x);
    assert_eq!(naive.to_bits(), 1_f64.to_bits());
    let exact: (i128, i128) = ((1 << 19) + 1, 1 << 36);

    let (d, delta) = defect(&Ctx::new(), &overlap, &c).unwrap();
    contains(d[0], exact.0, exact.1);
    for &v in &d[1..] {
        contains(v, 0, 1);
    }
    at_least(delta, exact.0, exact.1);

    let source = Source {
        one_body: &h,
        two_body: &g,
        coefficients: &c,
    };
    let r = run(&Ctx::new(), &overlap, source).unwrap();
    assert_eq!(r.metric_defect_upper().to_bits(), delta.to_bits());
    assert!(delta < MAX_DEFECT);
    // sqrt(G_11) = x / 2^18 exactly, so X_11 - 1 = -1 / (2^18 + 1).
    at_least(r.orthonormalizer_shift_upper(), 1, (1 << 18) + 1);
    let (shift, eps) = inverse_root(&Ctx::new(), &d, 2, delta).unwrap();
    contains(shift[0], -1, (1 << 18) + 1);
    assert_eq!(eps.to_bits(), r.orthonormalizer_shift_upper().to_bits());
    // h~ = [[-x^2/2^36, x/2^19], [x/2^19, -1/2]] and (22|22) = 1/2, exactly.
    let xi = 262_145_i128;
    at_least(
        r.one_body_weight_upper_ha(),
        2 * xi * xi + (xi << 19) + (1 << 36),
        1 << 36,
    );
    at_least(r.two_body_weight_upper_ha(), 1, 1);

    // Both operators are exact binary64 arrays: X h~ X = [[-1, 1/2], [1/2, -1/2]].
    let mut model = Matrix::square(2);
    model.set(0, 0, -x * x / 2_f64.powi(36));
    model.set(0, 1, x / 2_f64.powi(19));
    model.set(1, 0, x / 2_f64.powi(19));
    model.set(1, 1, -0.5);
    let mut frame = Matrix::square(2);
    frame.set(0, 0, -1.);
    frame.set(0, 1, 0.5);
    frame.set(1, 0, 0.5);
    frame.set(1, 1, -0.5);
    let mut two = vec![0.; 16];
    two[15] = 0.5;
    let (norm, shift) = shifts((&frame, &two), (&model, &two));
    let b = r.correction_upper_ha();
    eprintln!(
        "nearly dependent frame: exact defect {:.6e}, plain binary64 defect {:.1e}, enclosed \
         {delta:.6e}; b {b:.6e}, exact operator-difference norm {norm:.6e} (ratio {:.1})",
        exact.0 as f64 / exact.1 as f64,
        naive - 1.,
        b / norm
    );
    // A correction formed from the plain defect would be zero; the shift is not.
    assert!(norm > 1e-6 && shift > 1e-7);
    assert!(shift <= norm * (1. + 1e-9) && norm <= b);
}

#[test]
fn nearly_dependent_frame_beyond_the_limit_is_refused_though_plain_arithmetic_sees_none() {
    // x = 2^21 + 2^10 with overlap 1 - 2^-43: exactly G_11 - 1 = 2^-10 + 2^-22.
    let (overlap, c, h, g, naive) = near_dependent(43, 2_098_176.);
    assert_eq!(naive.to_bits(), 1_f64.to_bits());
    let (d, delta) = defect(&Ctx::new(), &overlap, &c).unwrap();
    contains(d[0], (1 << 12) + 1, 1 << 22);
    at_least(delta, (1 << 12) + 1, 1 << 22);
    let ctx = Ctx::new();
    let source = Source {
        one_body: &h,
        two_body: &g,
        coefficients: &c,
    };
    let error = run(&ctx, &overlap, source).unwrap_err();
    assert_eq!(error.code(), "NUMERIC");
    assert!(error.to_string().contains("not below 2^-10"));
    assert_eq!(ctx.memory().used(), 0);

    // Where cancellation makes the enclosure itself reach the limit, the frame
    // is refused as well, although its exact defect is only 2^-21 + 2^-44.
    let (overlap, c, h, g, _) = near_dependent(45, 4_194_305.);
    let (d, delta) = defect(&Ctx::new(), &overlap, &c).unwrap();
    contains(d[0], (1 << 23) + 1, 1 << 44);
    assert!(delta >= MAX_DEFECT);
    let source = Source {
        one_body: &h,
        two_body: &g,
        coefficients: &c,
    };
    assert_eq!(run(&ctx, &overlap, source).unwrap_err().code(), "NUMERIC");
}

#[test]
fn defect_at_the_limit_is_refused_and_just_inside_is_enclosed() {
    let h = Matrix::from_col_major(1, 1, vec![-0.75]).unwrap();
    let c = identity(1);
    let source = Source {
        one_body: &h,
        two_body: &[0.625],
        coefficients: &c,
    };
    let metric = |g: f64| {
        run(
            &Ctx::new(),
            &Matrix::from_col_major(1, 1, vec![g]).unwrap(),
            source,
        )
    };
    let limit = 1. / 1024.;
    for g in [1. + limit, 1. - limit, 1.5, 0.5, 0., -1.] {
        assert_eq!(metric(g).unwrap_err().code(), "NUMERIC", "{g}");
    }
    for g in [
        1. + limit - 2_f64.powi(-40),
        1. - limit + 2_f64.powi(-40),
        1. + 2_f64.powi(-30),
        1. - 2_f64.powi(-30),
    ] {
        let r = metric(g).unwrap();
        // |g - 1| is exact; the row sum is a single entry.
        let d = (g - 1.).abs();
        assert!(r.metric_defect_upper() >= d && r.metric_defect_upper() < d + 1e-14);
        // X = g^(-1/2): eps >= |X - 1| iff g (1 -+ eps)^2 lies on the far side of 1.
        let eps = r.orthonormalizer_shift_upper();
        let edge = if g > 1. {
            two_sum(1., -eps)
        } else {
            two_sum(1., eps)
        };
        let image = edge.times(edge).times(Dd::of(g)).minus(Dd::of(1.));
        assert!(if g > 1. {
            image.sign() <= 0.
        } else {
            image.sign() >= 0.
        });
        assert!(eps < 0.5 * d * (1. + 1e-2));
        // One orbital: H~ = h n + (g/2) n(n-1) and H' divides h by g, ERI by g^2.
        // The doubly occupied state moves by 2 h (1/g - 1) + 0.625 (1/g^2 - 1).
        let moved = (2. * -0.75 * (1. / g - 1.) + 0.625 * (1. / (g * g) - 1.)).abs();
        assert!(moved > 0. && moved * (1. + 1e-9) <= r.correction_upper_ha());
    }
    // An exactly orthonormal frame still pays for the enclosure's own width.
    let r = metric(1.).unwrap();
    assert!(r.metric_defect_upper() > 0. && r.correction_upper_ha() < 1e-14);
}

#[test]
fn malformed_asymmetric_and_nonfinite_inputs_are_refused_without_repair() {
    let (h, g) = fixture(2);
    let c = identity(2);
    let ctx = Ctx::new();
    let invalid = |overlap: &Matrix<f64>, h: &Matrix<f64>, g: &[f64], c: &Matrix<f64>| {
        let source = Source {
            one_body: h,
            two_body: g,
            coefficients: c,
        };
        let error = run(&ctx, overlap, source).unwrap_err();
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert_eq!(ctx.memory().used(), 0);
        error.to_string()
    };
    // One unit in the last place of asymmetry is not averaged away.
    let mut skew = identity(2);
    skew.set(0, 1, 0.25);
    skew.set(1, 0, 0.25_f64.next_up());
    assert!(invalid(&skew, &h, &g, &c).contains("exactly symmetric"));
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut s = identity(2);
        s.set(1, 1, bad);
        assert!(invalid(&s, &h, &g, &c).contains("finite"));
        let mut k = c.clone();
        k.set(0, 1, bad);
        invalid(&identity(2), &h, &g, &k);
        let mut one = h.clone();
        one.set(0, 0, bad);
        invalid(&identity(2), &one, &g, &c);
        let mut two = g.clone();
        two[0] = bad;
        invalid(&identity(2), &h, &two, &c);
    }
    let mut one = h.clone();
    one.set(0, 1, h.get(0, 1).next_up());
    invalid(&identity(2), &one, &g, &c);
    invalid(&identity(3), &h, &g, &c);
    invalid(&Matrix::zeros(2, 3), &h, &g, &c);
    invalid(&identity(2), &Matrix::zeros(2, 3), &g, &c);
    invalid(&identity(2), &h, &g[1..], &c);
    invalid(&identity(2), &h, &g, &identity(3));
    invalid(&identity(2), &h, &g, &Matrix::zeros(2, 3));

    for (ao, orbitals) in [(33, 1), (9, 9), (2, 3)] {
        assert_eq!(
            workspace_bytes(ao, orbitals).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    assert!(workspace_bytes(32, 8).unwrap() < 68 << 20);

    // A frame with no orbitals has nothing to correct.
    let empty = run(
        &ctx,
        &identity(2),
        Source {
            one_body: &h,
            two_body: &g,
            coefficients: &Matrix::zeros(2, 0),
        },
    )
    .unwrap();
    assert_eq!(empty.orbitals(), 0);
    assert_eq!(empty.metric_defect_upper().to_bits(), 0_f64.to_bits());
    assert_eq!(empty.correction_upper_ha().to_bits(), 0_f64.to_bits());
}

fn witness() -> Evidence {
    let (h, g) = fixture(3);
    let mut c = identity(3);
    c.set(0, 0, 4097. / 4096.);
    c.set(1, 2, -1. / 8192.);
    c.set(2, 1, 3. / 16_384.);
    let mut s = identity(3);
    s.set(0, 2, 1. / 4096.);
    s.set(2, 0, 1. / 4096.);
    run(
        &Ctx::new(),
        &s,
        Source {
            one_body: &h,
            two_body: &g,
            coefficients: &c,
        },
    )
    .unwrap()
}

struct Cancel(Ctx, &'static str);
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.1) {
            self.0.cancel_token().cancel();
        }
    }
}
#[test]
fn complete_peak_and_every_cancellation_stage_release_the_workspace() {
    let (h, g) = fixture(3);
    let (s, c) = (identity(3), identity(3));
    let source = Source {
        one_body: &h,
        two_body: &g,
        coefficients: &c,
    };
    let bytes = workspace_bytes(3, 3).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    assert!(run(&ctx, &s, source).is_ok());
    assert_eq!(ctx.memory().used(), 0);
    for occupied in [true, false] {
        let ctx = Ctx::new().with_memory_limit(bytes - u64::from(!occupied));
        let owner = occupied.then(|| ctx.reserve_memory(1).unwrap());
        assert_eq!(run(&ctx, &s, source).unwrap_err().code(), "MEM_EXCEEDED");
        drop(owner);
        assert_eq!(ctx.memory().used(), 0);
    }
    for stage in [
        "entry",
        "orbital_metric_validate",
        "determinant_bound_validate",
        "orbital_metric_overlap",
        "orbital_bound_one_body",
        "orbital_metric_series",
        "orbital_bound_two_body",
        "orbital_bound_symmetry",
        "orbital_metric_weights",
        "orbital_metric_publish",
    ] {
        let ctx = Ctx::new().with_memory_limit(bytes);
        if stage == "entry" {
            ctx.cancel_token().cancel();
        }
        let live = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), stage)));
        assert_eq!(
            run(&live, &s, source).unwrap_err().code(),
            "CANCELLED",
            "{stage}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn all_evidence_bits_match_with_one_two_and_eight_workers() {
    let bits = |e: Evidence| {
        [
            e.metric_defect_upper(),
            e.orthonormalizer_shift_upper(),
            e.one_body_weight_upper_ha(),
            e.two_body_weight_upper_ha(),
            e.correction_upper_ha(),
        ]
        .map(f64::to_bits)
    };
    let expected = witness();
    assert!(expected.metric_defect_upper() > 1e-4 && expected.correction_upper_ha() > 0.);
    for workers in [1, 2, 8] {
        let threads: Vec<_> = (0..workers).map(|_| std::thread::spawn(witness)).collect();
        for thread in threads {
            let r = thread.join().unwrap();
            assert_eq!(r, expected);
            assert_eq!(bits(r), bits(expected));
            assert_eq!(r.term(), expected.term());
        }
    }
}

use super::{Ctx, Matrix, Sector, Source, Space, linalg};

pub(super) struct Fixture {
    pub h: Matrix<f64>,
    pub factors: Vec<Matrix<f64>>,
    pub c: Matrix<f64>,
    pub g: Vec<f64>,
}
impl Fixture {
    pub(super) fn new() -> Self {
        let mut h = Matrix::square(3);
        let mut factors = vec![Matrix::square(3); 2];
        for p in 0..3 {
            for q in 0..3 {
                h.set(p, q, (p + q) as f64 / 4. - 1.);
                for (l, f) in factors.iter_mut().enumerate() {
                    f.set(p, q, ((p + q + l) % 5) as f64 / 8. - 0.25);
                }
            }
        }
        let c =
            Matrix::from_col_major(3, 3, vec![1., 0.5, 0., -0.5, 1., 0.5, 0.5, 0., 1.]).unwrap();
        let mut g = tensor(&factors, 3);
        for p in 0..3 {
            for q in 0..3 {
                for r in 0..3 {
                    for s in 0..3 {
                        g[((p * 3 + q) * 3 + r) * 3 + s] += (p + q + r + s) as f64 / 64. - 0.0625;
                    }
                }
            }
        }
        Self { h, factors, c, g }
    }
    pub(super) fn source(&self) -> Source<'_> {
        Source {
            one_body: &self.h,
            factors: &self.factors,
            coefficients: &self.c,
        }
    }
}
pub(super) fn tensor(factors: &[Matrix<f64>], n: usize) -> Vec<f64> {
    (0..n.pow(4))
        .map(|i| {
            factors
                .iter()
                .map(|f| f.get(i / n.pow(3), i / n.pow(2) % n) * f.get(i / n % n, i % n))
                .sum()
        })
        .collect()
}
pub(super) fn transform(h: &Matrix<f64>, c: &Matrix<f64>) -> Matrix<f64> {
    let mut out = Matrix::square(c.cols());
    for p in 0..c.cols() {
        for q in 0..c.cols() {
            let mut sum = 0.;
            for mu in 0..c.rows() {
                for nu in 0..c.rows() {
                    sum += c.get(mu, p) * h.get(mu, nu) * c.get(nu, q);
                }
            }
            out.set(p, q, sum);
        }
    }
    out
}
pub(super) fn transform_tensor(g: &[f64], c: &Matrix<f64>) -> Vec<f64> {
    let (a, n) = (c.rows(), c.cols());
    let mut out = vec![0.; n.pow(4)];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    for mu in 0..a {
                        for nu in 0..a {
                            for rho in 0..a {
                                for sigma in 0..a {
                                    out[((p * n + q) * n + r) * n + s] += g
                                        [((mu * a + nu) * a + rho) * a + sigma]
                                        * c.get(mu, p)
                                        * c.get(nu, q)
                                        * c.get(rho, r)
                                        * c.get(sigma, s);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}
pub(super) fn ground(h: &Matrix<f64>, g: &[f64], sector: Sector) -> f64 {
    let n = h.rows();
    let full = qemicore_ops::jordan_wigner::hamiltonian(h, g)
        .unwrap()
        .to_matrix()
        .unwrap();
    let states: Vec<_> = (0..1_usize << (2 * n))
        .filter(|&s| {
            (0..n).filter(|&p| s & (1 << (2 * p)) != 0).count() == sector.alpha
                && (0..n).filter(|&p| s & (2 << (2 * p)) != 0).count() == sector.beta
        })
        .collect();
    let mut block = Matrix::square(states.len());
    for (i, &p) in states.iter().enumerate() {
        for (j, &q) in states.iter().enumerate() {
            block.set(i, j, full.get(p, q));
        }
    }
    linalg::eigh(&Ctx::new(), &block).unwrap().0[0]
}
pub(super) fn trial(sector: Sector, space: Space, n: usize) -> Vec<f64> {
    let plan =
        qemicore_resource::budget::active_subspace::determinants::work_plan(n, sector, space)
            .unwrap();
    let mut t = vec![0.; plan.selected_dimension];
    t[0] = 1.;
    t
}

use super::*;
use crate::fock::{Contribution, Density, Evaluated, FockContribution, FockResponse};

pub(super) fn diagonal(values: &[f64]) -> Matrix<f64> {
    let mut m = Matrix::square(values.len());
    for (i, &v) in values.iter().enumerate() {
        m.set(i, i, v);
    }
    m
}
pub(super) fn symmetric(n: usize, scale: f64) -> Matrix<f64> {
    let mut m = Matrix::square(n);
    for i in 0..n {
        for j in 0..=i {
            #[allow(clippy::cast_precision_loss, reason = "small test dimensions")]
            let value = scale * ((i + 2 * j + 1) as f64).sin();
            m.set(i, j, value);
            m.set(j, i, value);
        }
    }
    m
}
pub(super) fn near(a: &Matrix<f64>, b: &Matrix<f64>, tol: f64) {
    let defect = a.axpy(-1.0, b).unwrap().max_abs();
    assert!(defect < tol, "matrix defect {defect}, gate {tol}");
}

pub(super) struct Kernel {
    pub coupling: [[f64; 2]; 2],
    pub quadratic: f64,
    pub exchange: f64,
}
impl Default for Kernel {
    fn default() -> Self {
        Self {
            coupling: [[0.12, 0.07], [-0.02, 0.11]],
            quadratic: 0.03,
            exchange: 0.25,
        }
    }
}
impl Kernel {
    pub(super) fn hf() -> Self {
        Self {
            coupling: [[0.0; 2]; 2],
            quadratic: 0.0,
            exchange: 1.0,
        }
    }
}
// Keep test-only contribution implementations nested, like the static CPKS
// fixtures, so method-card discovery does not advertise them as real methods.
mod callback {
    use super::*;
    impl FockContribution for Kernel {
        fn name(&self) -> &'static str {
            "test-directional-kernel"
        }
        fn exact_exchange(&self) -> f64 {
            self.exchange
        }
        fn evaluate(&self, _: &Ctx, _: &Density<'_>) -> Result<Evaluated> {
            panic!("directional solve must not evaluate SCF")
        }
    }
    impl FockResponse for Kernel {
        fn response_workspace_bytes(&self) -> Result<u64> {
            Ok(1 << 20)
        }
        fn response(
            &self,
            ctx: &Ctx,
            reference: [&Matrix<f64>; 2],
            direction: [&Matrix<f64>; 2],
        ) -> Result<Contribution> {
            let _memory = Reservation::new(ctx, self.response_workspace_bytes()?)?;
            let matrices = std::array::from_fn(|s| {
                let n = reference[s].rows();
                let mut m = Matrix::square(n);
                for i in 0..n {
                    for j in 0..n {
                        m.set(
                            i,
                            j,
                            self.coupling[s][0] * direction[0].get(i, j)
                                + self.coupling[s][1] * direction[1].get(i, j)
                                + 2.0
                                    * self.quadratic
                                    * reference[s].get(i, j)
                                    * direction[s].get(i, j),
                        );
                    }
                }
                m
            });
            let [alpha, beta] = matrices;
            Ok(Contribution::Unrestricted { alpha, beta })
        }
    }
}

// Independent full-index hybrid contraction plus a nonlinear, nonreciprocal
// test XC potential. Geometry changes both ERIs and explicit XC parameters.
pub(super) fn oracle(
    h: &[Matrix<f64>; 2],
    eri: &[f64],
    p: &[Matrix<f64>; 2],
    kernel: &Kernel,
    t: f64,
) -> [Matrix<f64>; 2] {
    let n = h[0].rows();
    std::array::from_fn(|s| {
        let mut f = h[s].clone();
        for i in 0..n {
            for j in 0..n {
                let mut value = h[s].get(i, j);
                for k in 0..n {
                    for l in 0..n {
                        value += (1.0 + 0.3 * t)
                            * ((p[0].get(k, l) + p[1].get(k, l)) * eri[eri_index(n, i, j, k, l)]
                                - kernel.exchange * p[s].get(k, l) * eri[eri_index(n, i, k, j, l)]);
                    }
                }
                let xc = kernel.coupling[s][0] * p[0].get(i, j)
                    + kernel.coupling[s][1] * p[1].get(i, j)
                    + kernel.quadratic * p[s].get(i, j).powi(2);
                f.set(i, j, value + (1.0 + 0.2 * t) * xc);
            }
        }
        f
    })
}

pub(super) struct Fixture {
    pub c: Matrix<f64>,
    pub f: [Matrix<f64>; 2],
    pub h: [Matrix<f64>; 2],
    pub dh: [Matrix<f64>; 2],
    pub df: [Matrix<f64>; 2],
    pub ds: Matrix<f64>,
    pub eri: Repulsion,
    pub occupied: [usize; 2],
    pub kernel: Kernel,
}
impl Fixture {
    pub(super) fn new(kernel: Kernel) -> Self {
        let c = Matrix::identity(4);
        let b = symmetric(4, 0.13);
        let mut eri = vec![0.0; 256];
        for i in 0..4 {
            for j in 0..4 {
                for k in 0..4 {
                    for l in 0..4 {
                        eri[eri_index(4, i, j, k, l)] = b.get(i, j) * b.get(k, l);
                    }
                }
            }
        }
        let f = [
            diagonal(&[-1.0, -1.0, 0.7, 0.7]),
            diagonal(&[-1.2, 0.4, 0.4, 0.4]),
        ];
        let p = [
            density_from_coefficients(&c, 2, 4, 1.0),
            density_from_coefficients(&c, 1, 4, 1.0),
        ];
        let zero = [Matrix::square(4), Matrix::square(4)];
        let g = oracle(&zero, &eri, &p, &kernel, 0.0);
        let g1 = oracle(&zero, &eri, &p, &kernel, 1.0);
        let h = std::array::from_fn(|s| f[s].axpy(-1.0, &g[s]).unwrap());
        let dh = [symmetric(4, -0.27), symmetric(4, 0.31)];
        let df =
            std::array::from_fn(|s| dh[s].axpy(1.0, &g1[s].axpy(-1.0, &g[s]).unwrap()).unwrap());
        Self {
            c,
            f,
            h,
            dh,
            df,
            ds: symmetric(4, 0.18),
            eri: Repulsion::Dense(eri),
            occupied: [2, 1],
            kernel,
        }
    }
    pub(super) fn density(&self) -> [Matrix<f64>; 2] {
        self.occupied
            .map(|o| density_from_coefficients(&self.c, o, 4, 1.0))
    }
    pub(super) fn reference(&self) -> Reference<'_> {
        Reference {
            overlap: &self.c,
            fock: self.f.each_ref(),
            coefficients: [&self.c; 2],
            occupied: self.occupied,
            repulsion: &self.eri,
        }
    }
    pub(super) fn perturbation(&self) -> Perturbation<'_> {
        Perturbation {
            overlap: &self.ds,
            fock_explicit: self.df.each_ref(),
        }
    }
}

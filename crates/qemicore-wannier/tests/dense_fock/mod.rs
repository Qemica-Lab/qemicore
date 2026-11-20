//! An exact diagonalisation written independently of `qemicore_wannier`'s
//! Fock engine, for the tests to hold that engine against: the whole Fock
//! space at once (no sectors), modes interleaved by spin (`2p + σ` rather
//! than all up before all down), the dense eigensolver of the tensor layer
//! rather than Lanczos, and Lehmann sums rather than continued fractions.
#![allow(
    dead_code,
    unreachable_pub,
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    reason = "a test helper on tiny fixed systems"
)]

use qemicore_common::ctx::Ctx;
use qemicore_tensor::{dense::Matrix, linalg::eigh};

/// The full spectrum of `Σ h_pq c†_pσ c_qσ + Σ U_p n_p↑ n_p↓`.
pub struct Spectrum {
    pub orbitals: usize,
    pub values: Vec<f64>,
    /// Eigenvectors as columns, `dim × dim`.
    pub vectors: Matrix<f64>,
}

fn mode(p: usize, spin: usize) -> usize {
    2 * p + spin
}

/// `c†_m |b⟩` (create) or `c_m |b⟩`: the new state and its sign, if nonzero.
pub fn act(b: usize, m: usize, create: bool) -> Option<(usize, f64)> {
    let occupied = b >> m & 1 == 1;
    if occupied == create {
        return None;
    }
    let passed = (b & ((1 << m) - 1)).count_ones();
    let sign = if passed.is_multiple_of(2) { 1.0 } else { -1.0 };
    Some((b ^ (1 << m), sign))
}

pub fn diagonalise(one_body: &[f64], hubbard: &[f64]) -> Spectrum {
    let n = hubbard.len();
    let dim = 1 << (2 * n);
    let mut h = Matrix::zeros(dim, dim);
    for b in 0..dim {
        for spin in 0..2 {
            for q in 0..n {
                let Some((b1, s1)) = act(b, mode(q, spin), false) else {
                    continue;
                };
                for p in 0..n {
                    let Some((b2, s2)) = act(b1, mode(p, spin), true) else {
                        continue;
                    };
                    h.set(b2, b, h.get(b2, b) + one_body[p * n + q] * s1 * s2);
                }
            }
        }
        for p in 0..n {
            if b >> mode(p, 0) & 1 == 1 && b >> mode(p, 1) & 1 == 1 {
                h.set(b, b, h.get(b, b) + hubbard[p]);
            }
        }
    }
    let (values, vectors) = eigh(&Ctx::new(), &h).unwrap();
    Spectrum {
        orbitals: n,
        values,
        vectors,
    }
}

impl Spectrum {
    pub fn ground(&self, tolerance: f64) -> Vec<usize> {
        let e0 = self.values[0];
        (0..self.values.len())
            .filter(|&k| self.values[k] < e0 + tolerance)
            .collect()
    }

    fn column(&self, k: usize) -> Vec<f64> {
        (0..self.values.len())
            .map(|b| self.vectors.get(b, k))
            .collect()
    }

    /// `⟨k| X |g⟩` for `X = c†_m` or `c_m`.
    fn element(&self, k: usize, g: &[f64], m: usize, create: bool) -> f64 {
        let mut total = 0.0;
        for (b, amplitude) in g.iter().enumerate() {
            if let Some((b2, s)) = act(b, m, create) {
                total += self.vectors.get(b2, k) * s * amplitude;
            }
        }
        total
    }

    /// Spin- and manifold-averaged `G_pp(iω)` by the Lehmann sum.
    pub fn green(&self, p: usize, omega: &[f64], tolerance: f64) -> Vec<[f64; 2]> {
        let ground = self.ground(tolerance);
        let mut out = vec![[0.0, 0.0]; omega.len()];
        for &g in &ground {
            let psi = self.column(g);
            let eg = self.values[g];
            for spin in 0..2 {
                let m = mode(p, spin);
                for k in 0..self.values.len() {
                    let ek = self.values[k];
                    let add = self.element(k, &psi, m, true).powi(2);
                    let remove = self.element(k, &psi, m, false).powi(2);
                    for (o, w) in out.iter_mut().zip(omega) {
                        // add/(iω − (E_k − E_g)) + remove/(iω + (E_k − E_g))
                        for (weight, pole) in [(add, ek - eg), (remove, -(ek - eg))] {
                            if weight == 0.0 {
                                continue;
                            }
                            let d = pole * pole + w * w;
                            o[0] += weight * (-pole) / d;
                            o[1] += weight * (-w) / d;
                        }
                    }
                }
            }
        }
        let norm = 1.0 / (2.0 * ground.len() as f64);
        out.iter().map(|o| [o[0] * norm, o[1] * norm]).collect()
    }

    /// Manifold average of `⟨n_p↑ n_p↓⟩`.
    pub fn double_occupancy(&self, p: usize, tolerance: f64) -> f64 {
        let ground = self.ground(tolerance);
        let mut total = 0.0;
        for &g in &ground {
            for b in 0..self.values.len() {
                if b >> mode(p, 0) & 1 == 1 && b >> mode(p, 1) & 1 == 1 {
                    total += self.vectors.get(b, g).powi(2);
                }
            }
        }
        total / ground.len() as f64
    }

    /// Manifold average of `⟨ψ|O|ψ⟩` for a one-body `O = Σ o_pq c†_pσ c_qσ`.
    pub fn one_body(&self, o: &[f64], tolerance: f64) -> f64 {
        let n = self.orbitals;
        let ground = self.ground(tolerance);
        let mut total = 0.0;
        for &g in &ground {
            let psi = self.column(g);
            for (b, amplitude) in psi.iter().enumerate() {
                for spin in 0..2 {
                    for q in 0..n {
                        let Some((b1, s1)) = act(b, mode(q, spin), false) else {
                            continue;
                        };
                        for p in 0..n {
                            let Some((b2, s2)) = act(b1, mode(p, spin), true) else {
                                continue;
                            };
                            total += psi[b2] * o[p * n + q] * s1 * s2 * amplitude;
                        }
                    }
                }
            }
        }
        total / ground.len() as f64
    }
}

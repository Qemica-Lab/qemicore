//! Three-index factors as one *fitting context* of the equations sees them.
//!
//! Every two-electron quantity of the local equations is a product
//! `Σ_Q B^Q_X B^Q_Y` of two three-index factors in the same auxiliary index.
//! Which `Q` that sum runs over is the fitting context's business: each
//! doubles residual, singles residual, pair construction and triple is
//! evaluated in one context, and every product it forms is between factors of
//! that context. Two providers exist.
//!
//! - [`GlobalFit`]: the factorised path's factors, transformed once to the
//!   PAOs ([`super::integrals::GlobalFactors`]). Every context is the same
//!   context; `Q` runs over all `N` vectors, so every product costs `O(N)`.
//! - [`LocalFit`]: *domain-local density fitting*. A context is a set of
//!   atoms, its fitting domain. Its auxiliary functions are those on the
//!   fitting domain, `A`; its metric is the principal submatrix `J_AA`,
//!   inverted with [`qemicore_ints::df::inverse_root`] exactly as a global fit
//!   inverts the whole metric; and its three-centre integrals `(λσ|P)` are
//!   taken over the basis functions on the fitting domain, `T`, alone:
//!
//!   ```text
//!   B^Q_λσ = Σ_{P∈A} (λσ|P) [J_AA^{-1/2}]_PQ ,   λ, σ ∈ T
//!   ```
//!
//!   Occupied orbitals and PAOs are expanded over `T` only (their
//!   coefficients on other atoms are dropped), and every factor of the
//!   context is transformed from this one. The cost of a context is set by
//!   `|A|` and `|T|`, which the domains bound, and not by the molecule.
//!
//! With the fitting domain holding every atom, `A` is the whole auxiliary
//! basis, `T` the whole orbital basis, nothing is dropped, and the factors
//! are the global fit's: [`qemicore_ints::df::fit`] computes the same
//! `(λσ|P) J^{-1/2}` (a test there shows it bitwise). The fitting domain of a
//! context is chosen by the residual module, by a stated rule.

use std::collections::BTreeMap;

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_tensor::dense::Matrix;

use super::integrals::{GlobalFactors, Integrals};
use super::linear::{Flops, gather, gemm, product, product_nt, product_tn, sandwich};
use super::residual::Space;

/// The factor queries of one fitting context. Every result is `[Q]`-major.
pub(super) trait FitContext: Sync + Send {
    /// Vectors `Q` of the context.
    fn naux(&self) -> usize;
    /// `B^Q_kl`, `[Q]`.
    fn occ_occ(&self, k: usize, l: usize, flops: &mut Flops) -> Vec<f64>;
    /// `d_σᵀ B^Q_{·k}`, `[Q][ã]`.
    fn occ_space(&self, k: usize, space: &Space, flops: &mut Flops) -> Vec<f64>;
    /// `d_aᵀ B^Q d_b`, `[Q][ã][b̃]`.
    fn space_space(&self, a: &Space, b: &Space, flops: &mut Flops) -> Vec<f64>;
    /// `B^Q_k· (P̃ z)` for a vector on the PAOs `functions`, `[Q]`.
    fn occ_vector(&self, k: usize, functions: &[usize], z: &[f64], flops: &mut Flops) -> Vec<f64>;
    /// `d_σᵀ B^Q (P̃ z)`, `[Q][ã]`.
    fn space_vector(
        &self,
        space: &Space,
        functions: &[usize],
        z: &[f64],
        flops: &mut Flops,
    ) -> Vec<f64>;
}

/// A source of fitting contexts.
pub(super) trait Fit: Sync {
    /// The context type.
    type Context: FitContext;
    /// Whether contexts differ: `false` when every context is the same one.
    fn local(&self) -> bool;
    /// The context over the fitting domain `atoms`, reading the correlated
    /// occupied orbitals `orbitals`.
    ///
    /// # Errors
    /// Propagates the metric's eigensolver and cancellation.
    fn context(
        &self,
        ctx: &Ctx,
        atoms: &[usize],
        orbitals: &[usize],
        flops: &mut Flops,
    ) -> Result<Self::Context>;
}

/// The factorised path's global factors.
pub(super) struct GlobalFit<'a> {
    pub(super) factors: &'a GlobalFactors,
    pub(super) o: usize,
    pub(super) nbf: usize,
}

/// The one context of [`GlobalFit`].
#[derive(Clone, Copy)]
pub(super) struct GlobalContext<'a> {
    factors: &'a GlobalFactors,
    o: usize,
    nbf: usize,
}

impl<'a> Fit for GlobalFit<'a> {
    type Context = GlobalContext<'a>;

    fn local(&self) -> bool {
        false
    }

    fn context(&self, _: &Ctx, _: &[usize], _: &[usize], _: &mut Flops) -> Result<Self::Context> {
        Ok(GlobalContext {
            factors: self.factors,
            o: self.o,
            nbf: self.nbf,
        })
    }
}

impl FitContext for GlobalContext<'_> {
    fn naux(&self) -> usize {
        self.factors.naux
    }

    fn occ_occ(&self, k: usize, l: usize, _: &mut Flops) -> Vec<f64> {
        let naux = self.factors.naux;
        self.factors.oo[(k * self.o + l) * naux..(k * self.o + l + 1) * naux].to_vec()
    }

    fn occ_space(&self, k: usize, space: &Space, flops: &mut Flops) -> Vec<f64> {
        let (naux, nbf) = (self.factors.naux, self.nbf);
        let mut block = Vec::with_capacity(space.functions.len() * naux);
        for &mu in &space.functions {
            block.extend_from_slice(
                &self.factors.ov[(k * nbf + mu) * naux..(k * nbf + mu + 1) * naux],
            );
        }
        product_tn(
            &block,
            &space.z,
            (naux, space.functions.len(), space.n),
            flops,
        )
    }

    fn space_space(&self, a: &Space, b: &Space, flops: &mut Flops) -> Vec<f64> {
        let (naux, nbf) = (self.factors.naux, self.nbf);
        let mut out = Vec::with_capacity(naux * a.n * b.n);
        for q in 0..naux {
            let slice = &self.factors.vv[q * nbf * nbf..(q + 1) * nbf * nbf];
            let block = gather(slice, nbf, &a.functions, &b.functions);
            out.extend(sandwich(
                &a.z,
                &block,
                &b.z,
                (a.functions.len(), a.n),
                (b.functions.len(), b.n),
                flops,
            ));
        }
        out
    }

    fn occ_vector(&self, k: usize, functions: &[usize], z: &[f64], flops: &mut Flops) -> Vec<f64> {
        let (naux, nbf) = (self.factors.naux, self.nbf);
        let mut out = vec![0.0; naux];
        for (&mu, &c) in functions.iter().zip(z) {
            let row = &self.factors.ov[(k * nbf + mu) * naux..(k * nbf + mu + 1) * naux];
            for (acc, b) in out.iter_mut().zip(row) {
                *acc += c * b;
            }
        }
        flops.add(naux * functions.len());
        out
    }

    fn space_vector(
        &self,
        space: &Space,
        functions: &[usize],
        z: &[f64],
        flops: &mut Flops,
    ) -> Vec<f64> {
        let (naux, nbf) = (self.factors.naux, self.nbf);
        let m = space.functions.len();
        let mut h = vec![0.0; naux * m];
        for q in 0..naux {
            let slice = &self.factors.vv[q * nbf * nbf..(q + 1) * nbf * nbf];
            for (r, &mu) in space.functions.iter().enumerate() {
                let row = &slice[mu * nbf..(mu + 1) * nbf];
                let mut acc = 0.0;
                for (&nu, &c) in functions.iter().zip(z) {
                    acc += row[nu] * c;
                }
                h[q * m + r] = acc;
            }
        }
        flops.add(naux * m * functions.len());
        product(&h, &space.z, (naux, m, space.n), flops)
    }
}

/// The raw ingredients of a domain-local fit.
pub(super) struct LocalFit<'a> {
    /// `(λσ|P)`, `nbf² × naux` with `P` fastest.
    pub(super) three: &'a [f64],
    /// `(P|Q)`.
    pub(super) metric: &'a Matrix<f64>,
    /// The atom of each auxiliary function.
    pub(super) auxiliary_atoms: &'a [usize],
    /// The atom of each basis function.
    pub(super) atom_of_function: &'a [usize],
    /// PAO and occupied coefficients over the basis functions.
    pub(super) ints: &'a Integrals,
}

/// One context of [`LocalFit`].
pub(super) struct LocalContext<'a> {
    ints: &'a Integrals,
    /// The basis functions `T`, ascending.
    aos: Vec<usize>,
    /// Retained fitted vectors.
    naux: usize,
    /// `B^Q_λσ` over `T`, `[Q][λ][σ]`.
    b: Vec<f64>,
    /// `Σ_λ C_λk B^Q_λσ` for the orbitals the context reads, `[Q][σ]`.
    occupied: BTreeMap<usize, Vec<f64>>,
}

impl<'a> Fit for LocalFit<'a> {
    type Context = LocalContext<'a>;

    fn local(&self) -> bool {
        true
    }

    fn context(
        &self,
        ctx: &Ctx,
        atoms: &[usize],
        orbitals: &[usize],
        flops: &mut Flops,
    ) -> Result<Self::Context> {
        ctx.check_cancelled()?;
        let nbf = self.atom_of_function.len();
        let total = self.auxiliary_atoms.len();
        let aos: Vec<usize> = (0..nbf)
            .filter(|&mu| atoms.binary_search(&self.atom_of_function[mu]).is_ok())
            .collect();
        let aux: Vec<usize> = (0..total)
            .filter(|&p| atoms.binary_search(&self.auxiliary_atoms[p]).is_ok())
            .collect();
        let (t, a) = (aos.len(), aux.len());
        let mut sub = Matrix::zeros(a, a);
        for (r, &p) in aux.iter().enumerate() {
            for (c, &q) in aux.iter().enumerate() {
                sub.set(r, c, self.metric.get(p, q));
            }
        }
        let root = if a == 0 {
            Matrix::zeros(0, 0)
        } else {
            qemicore_ints::df::inverse_root(ctx, &sub)?
        };
        flops.add(a * a * a);
        let naux = root.cols();
        // raw[λσ][P] over T and A, then fitted: b[Q][λσ].
        let mut raw = Vec::with_capacity(t * t * a);
        for &lambda in &aos {
            for &sigma in &aos {
                let row =
                    &self.three[(lambda * nbf + sigma) * total..(lambda * nbf + sigma + 1) * total];
                raw.extend(aux.iter().map(|&p| row[p]));
            }
        }
        // b[Q][λσ] = Σ_P root[P][Q] raw[λσ][P], summed over P ascending.
        let mut root_t = vec![0.0; naux * a];
        for r in 0..a {
            for q in 0..naux {
                root_t[q * a + r] = root.get(r, q);
            }
        }
        let b = product_nt(&root_t, &raw, (naux, a, t * t), flops);
        let mut occupied = BTreeMap::new();
        for &k in orbitals {
            let c: Vec<f64> = aos
                .iter()
                .map(|&l| self.ints.occupied[k * nbf + l])
                .collect();
            // w[Q][σ] = Σ_λ c_λ b[Q][λ][σ]
            let mut w = vec![0.0; naux * t];
            for q in 0..naux {
                gemm(
                    1.0,
                    &c,
                    &b[q * t * t..(q + 1) * t * t],
                    (1, t, t),
                    &mut w[q * t..(q + 1) * t],
                    flops,
                );
            }
            occupied.insert(k, w);
        }
        Ok(LocalContext {
            ints: self.ints,
            aos,
            naux,
            b,
            occupied,
        })
    }
}

impl LocalContext<'_> {
    /// `P̃[T, functions] · z`: vectors of a domain over the basis functions of
    /// the context, `|T| × columns`.
    fn expand(
        &self,
        functions: &[usize],
        z: &[f64],
        columns: usize,
        flops: &mut Flops,
    ) -> Vec<f64> {
        let nbf = self.ints.paos;
        let block = gather(&self.ints.ptilde, nbf, &self.aos, functions);
        product(&block, z, (self.aos.len(), functions.len(), columns), flops)
    }

    /// `w_k`, `[Q][σ]`: from the cache, or built.
    fn occupied(&self, k: usize, flops: &mut Flops) -> Vec<f64> {
        if let Some(w) = self.occupied.get(&k) {
            return w.clone();
        }
        let (t, nbf) = (self.aos.len(), self.ints.paos);
        let c: Vec<f64> = self
            .aos
            .iter()
            .map(|&l| self.ints.occupied[k * nbf + l])
            .collect();
        let mut w = vec![0.0; self.naux * t];
        for q in 0..self.naux {
            gemm(
                1.0,
                &c,
                &self.b[q * t * t..(q + 1) * t * t],
                (1, t, t),
                &mut w[q * t..(q + 1) * t],
                flops,
            );
        }
        w
    }
}

impl FitContext for LocalContext<'_> {
    fn naux(&self) -> usize {
        self.naux
    }

    fn occ_occ(&self, k: usize, l: usize, flops: &mut Flops) -> Vec<f64> {
        let (t, nbf) = (self.aos.len(), self.ints.paos);
        let c: Vec<f64> = self
            .aos
            .iter()
            .map(|&m| self.ints.occupied[l * nbf + m])
            .collect();
        let w = self.occupied(k, flops);
        product(&w, &c, (self.naux, t, 1), flops)
    }

    fn occ_space(&self, k: usize, space: &Space, flops: &mut Flops) -> Vec<f64> {
        let d = self.expand(&space.functions, &space.z, space.n, flops);
        let w = self.occupied(k, flops);
        product(&w, &d, (self.naux, self.aos.len(), space.n), flops)
    }

    fn space_space(&self, a: &Space, b: &Space, flops: &mut Flops) -> Vec<f64> {
        let t = self.aos.len();
        let da = self.expand(&a.functions, &a.z, a.n, flops);
        let db = self.expand(&b.functions, &b.z, b.n, flops);
        let mut out = Vec::with_capacity(self.naux * a.n * b.n);
        for q in 0..self.naux {
            out.extend(sandwich(
                &da,
                &self.b[q * t * t..(q + 1) * t * t],
                &db,
                (t, a.n),
                (t, b.n),
                flops,
            ));
        }
        out
    }

    fn occ_vector(&self, k: usize, functions: &[usize], z: &[f64], flops: &mut Flops) -> Vec<f64> {
        let v = self.expand(functions, z, 1, flops);
        let w = self.occupied(k, flops);
        product(&w, &v, (self.naux, self.aos.len(), 1), flops)
    }

    fn space_vector(
        &self,
        space: &Space,
        functions: &[usize],
        z: &[f64],
        flops: &mut Flops,
    ) -> Vec<f64> {
        let t = self.aos.len();
        let v = self.expand(functions, z, 1, flops);
        let d = self.expand(&space.functions, &space.z, space.n, flops);
        let mut out = Vec::with_capacity(self.naux * space.n);
        for q in 0..self.naux {
            let bv = product(&self.b[q * t * t..(q + 1) * t * t], &v, (t, t, 1), flops);
            out.extend(product_tn(&d, &bv, (space.n, t, 1), flops));
        }
        out
    }
}

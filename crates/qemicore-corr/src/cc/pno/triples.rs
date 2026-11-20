//! What the triples evaluations of [`super::domain`] share: the rotation of
//! projected CCSD amplitudes back to the supplied occupied orbitals, the
//! energy kernel of one triple in its own virtual space, and the list of
//! triples whose three pairs are strong.
//!
//! **Canonical.** The amplitudes are rotated back ([`back_rotated`]) and
//! handed to [`super::super::factorized::triples::run`]: the exact `(T)`
//! expression on approximate amplitudes. Nothing is approximated beyond what
//! the amplitudes already carry, the cost is the canonical `o³v⁴`, and the
//! supplied orbitals must be canonical Hartree–Fock or that module refuses.
//!
//! **Semicanonical, in triple natural orbitals** — `(T0)`. Each occupied
//! triple `ijk` of *localised* orbitals gets a virtual space of its own, the
//! natural orbitals of
//!
//! ```text
//! D^{ijk} = ( D^{ij} + D^{ik} + D^{jk} ) / 3
//! ```
//!
//! (the pair densities the pair natural orbitals came from) with occupation
//! at least the threshold, made semicanonical. Integrals and amplitudes are
//! transformed into that space and the closed-shell `(T)` expression of
//! [`super::super::triples`] is evaluated there ([`Local`]) with the
//! denominator
//!
//! ```text
//! D_ijk^abc = f_ii + f_jj + f_kk − ε_a − ε_b − ε_c .
//! ```
//!
//! That denominator is the approximation the name records: it is exact only
//! when the occupied Fock block is diagonal. For localised orbitals the
//! off-diagonal elements `f_ij` couple triples to one another and are
//! *neglected* (Riplinger, Sandhoefer, Hansen and Neese); the largest
//! neglected element is reported with the result. [`iterative`] solves that
//! coupling instead: `(T1)`.
//!
//! A triple is evaluated only when its three pairs are all strong
//! ([`strong_triples`]); triples containing a weak pair are counted and left
//! out.

pub(super) mod iterative;

/// The amplitudes in the supplied occupied orbitals: `t^can_k = Σ_i U_ki
/// t^loc_i` on every occupied index.
pub(super) fn back_rotated(
    o: usize,
    v: usize,
    rotation: &[f64],
    (local_t1, local_t2): (&[f64], &[f64]),
) -> (Vec<f64>, Vec<f64>) {
    let v2 = v * v;
    let mut t1 = vec![0.0; o * v];
    for k in 0..o {
        for i in 0..o {
            let u = rotation[k * o + i];
            for a in 0..v {
                t1[k * v + a] += u * local_t1[i * v + a];
            }
        }
    }
    let mut half = vec![0.0; o * o * v2];
    for k in 0..o {
        for i in 0..o {
            let u = rotation[k * o + i];
            let (target, source) = (k * o * v2, i * o * v2);
            for x in 0..o * v2 {
                half[target + x] += u * local_t2[source + x];
            }
        }
    }
    let mut t2 = vec![0.0; o * o * v2];
    for k in 0..o {
        for l in 0..o {
            for j in 0..o {
                let u = rotation[l * o + j];
                let (target, source) = ((k * o + l) * v2, (k * o + j) * v2);
                for x in 0..v2 {
                    t2[target + x] += u * half[source + x];
                }
            }
        }
    }
    (t1, t2)
}

/// Everything one triple's energy reads, in its own virtual space. Slots
/// `0, 1, 2` stand for the occupied orbitals `i, j, k`.
///
/// `o` counts the occupied orbitals `l` the `hole` and `outer` arrays run
/// over: every correlated orbital here, and in the domain-based evaluation
/// (`super::domain`) only those that form a strong pair with an orbital of
/// the triple, the others having no amplitudes to contribute.
pub(super) struct Local {
    pub(super) n: usize,
    pub(super) o: usize,
    /// `(p a|b d)`, `[a, b, d]`, per slot `p`.
    pub(super) particle: Vec<Vec<f64>>,
    /// `(p a|q l)`, `[a, l]`, per slot pair `3p + q`.
    pub(super) hole: Vec<Vec<f64>>,
    /// `t_{rq}^{cd}`, `[c, d]`, per slot pair `3r + q`.
    pub(super) inner: Vec<Vec<f64>>,
    /// `t_{l r}^{bc}`, `[l, b, c]`, per slot `r`.
    pub(super) outer: Vec<Vec<f64>>,
    /// `(p a|q b)`, `[a, b]`, per slot pair `3p + q`.
    pub(super) exchange: Vec<Vec<f64>>,
    /// `t_p^a`, per slot.
    pub(super) singles: Vec<Vec<f64>>,
}

impl Local {
    /// One of the six terms of `W` for the slots `[p, q, r]`:
    /// `x[a, b, c] = Σ_d (pa|bd) t_rq^cd − Σ_l (pa|ql) t_lr^bc`.
    fn connected(&self, [p, q, r]: [usize; 3], x: &mut [f64]) {
        let (n, o) = (self.n, self.o);
        let (integrals, amplitudes) = (&self.particle[p], &self.inner[3 * r + q]);
        for (ab, out) in x.chunks_mut(n).enumerate() {
            let row = &integrals[ab * n..(ab + 1) * n];
            for (c, slot) in out.iter_mut().enumerate() {
                let mut acc = 0.0;
                for (g, t) in row.iter().zip(&amplitudes[c * n..(c + 1) * n]) {
                    acc += g * t;
                }
                *slot = acc;
            }
        }
        let (hole, outer) = (&self.hole[3 * p + q], &self.outer[r]);
        for (a, out) in x.chunks_mut(n * n).enumerate() {
            for l in 0..o {
                let g = hole[a * o + l];
                for (slot, t) in out.iter_mut().zip(&outer[l * n * n..(l + 1) * n * n]) {
                    *slot -= g * t;
                }
            }
        }
    }

    /// `W^abc = P[(ia)(jb)(kc)] x^abc`: the six terms of [`Self::connected`]
    /// summed, `[a, b, c]`.
    pub(super) fn connected_sum(&self) -> Vec<f64> {
        let n = self.n;
        let n2 = n * n;
        // The six simultaneous permutations of (ia), (jb), (kc): the slot
        // order handed to `connected` and the strides of a, b, c in its
        // result.
        let permutations = [
            ([0, 1, 2], [n2, n, 1]),
            ([0, 2, 1], [n2, 1, n]),
            ([1, 0, 2], [n, n2, 1]),
            ([1, 2, 0], [1, n2, n]),
            ([2, 0, 1], [n, 1, n2]),
            ([2, 1, 0], [1, n, n2]),
        ];
        let mut x = vec![0.0; n2 * n];
        let mut w = vec![0.0; n2 * n];
        for (slots, [sa, sb, sc]) in permutations {
            self.connected(slots, &mut x);
            for a in 0..n {
                for b in 0..n {
                    let base = a * sa + b * sb;
                    for (c, slot) in w[(a * n + b) * n..(a * n + b + 1) * n]
                        .iter_mut()
                        .enumerate()
                    {
                        *slot += x[base + c * sc];
                    }
                }
            }
        }
        w
    }

    /// The disconnected term `V^abc = (ia|jb) t_k^c + (ia|kc) t_j^b +
    /// (jb|kc) t_i^a`, `[a, b, c]`.
    pub(super) fn disconnected(&self) -> Vec<f64> {
        let n = self.n;
        let (k01, k02, k12) = (&self.exchange[1], &self.exchange[2], &self.exchange[5]);
        let mut v = vec![0.0; n * n * n];
        for a in 0..n {
            for b in 0..n {
                for c in 0..n {
                    v[(a * n + b) * n + c] = k01[a * n + b] * self.singles[2][c]
                        + k02[a * n + c] * self.singles[1][b]
                        + k12[b * n + c] * self.singles[0][a];
                }
            }
        }
        v
    }

    /// `Σ_abc Z^abc V^abc / (3 D^abc)` with the denominator built from
    /// `occupied_energy` and the space's Fock eigenvalues `eps`.
    pub(super) fn energy(&self, occupied_energy: f64, eps: &[f64]) -> f64 {
        let n = self.n;
        let w = self.connected_sum();
        let w = |a: usize, b: usize, c: usize| w[(a * n + b) * n + c];
        let (k01, k02, k12) = (&self.exchange[1], &self.exchange[2], &self.exchange[5]);
        let mut energy = 0.0;
        for a in 0..n {
            for b in 0..n {
                for c in 0..n {
                    let z = 4.0 * w(a, b, c) + w(b, c, a) + w(c, a, b)
                        - 2.0 * (w(c, b, a) + w(a, c, b) + w(b, a, c));
                    let disconnected = k01[a * n + b] * self.singles[2][c]
                        + k02[a * n + c] * self.singles[1][b]
                        + k12[b * n + c] * self.singles[0][a];
                    let denominator = occupied_energy - eps[a] - eps[b] - eps[c];
                    energy += z * (w(a, b, c) + disconnected) / denominator;
                }
            }
        }
        energy / 3.0
    }
}

/// The listed triples and the ones skipped: every `i ≤ j ≤ k`, not all
/// equal, whose three pairs `strong` admits.
pub(super) fn strong_triples(
    o: usize,
    strong: impl Fn(usize, usize) -> bool,
) -> (Vec<[usize; 3]>, usize) {
    let (mut list, mut skipped) = (Vec::new(), 0_usize);
    for i in 0..o {
        for j in i..o {
            for k in j..o {
                if i == k {
                    continue;
                }
                if strong(i, j) && strong(i, k) && strong(j, k) {
                    list.push([i, j, k]);
                } else {
                    skipped += 1;
                }
            }
        }
    }
    (list, skipped)
}

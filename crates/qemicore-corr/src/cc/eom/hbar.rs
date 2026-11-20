//! The similarity-transformed Hamiltonian in spin orbitals, and its action
//! on a singles-and-doubles vector from the right and from the left.
//!
//! # The formulation, and why this one
//!
//! Equation-of-motion coupled cluster diagonalises `H̄ = e^{−T} H e^{T}` in
//! the space of singly and doubly excited determinants. The usual
//! implementation contracts a vector with a dozen precomputed one- and
//! two-body elements of `H̄`, each a page of terms. This module does not
//! transcribe those pages. It rests on two exact statements instead, each
//! of which is small enough to check by hand and is checked numerically
//! against the operator definition in the unit tests:
//!
//! 1. **The singles are folded into the integrals.** `e^{−T₁} H e^{T₁}` is
//!    again a two-body Hamiltonian, `H̃`, whose integrals are the original
//!    ones transformed with `X = 1 − t₁` on every creator index and
//!    `Y = 1 + t₁ᵀ` on every annihilator index (the `T₁`-transformed
//!    Hamiltonian of Koch and co-workers' integral-direct coupled cluster). The
//!    transformed integrals keep their antisymmetry and lose the symmetry
//!    between bra and ket, and every formula below is written for integrals
//!    of that kind: the first two indices of `⟨pq‖rs⟩` are always the
//!    creators.
//! 2. **The matrix of `H̄` in the excited space is the Jacobian of the
//!    amplitude equations.** With `Ω_μ(T) = ⟨μ| e^{−T} H e^{T} |Φ⟩`,
//!    `⟨μ| [H̄, τ_ν] |Φ⟩ = ∂Ω_μ/∂t_ν`. A product `H̄ R` is therefore the
//!    directional derivative of `Ω` along `R`: along `R₂` it is the
//!    doubles-only (CCD-like) equations of `H̃` linearised in `T₂`, and
//!    along `R₁` it is the same equations evaluated with the Hamiltonian
//!    `H′ = [H̃, R₁]`, whose integrals are `H̃`'s with one index at a time
//!    transformed by `∓r₁` — again a two-body operator.
//!
//! What has to be right is then one set of equations: `Ω` for a general
//! two-body operator with doubles amplitudes only,
//!
//! ```text
//! Ω_i^a   = f_ai + f_me t_im^ae − ½⟨ma‖ef⟩ t_im^ef − ½⟨mn‖ie⟩ t_mn^ae
//! Ω_ij^ab = ⟨ab‖ij⟩ + P(ab) f_be t_ij^ae − P(ij) f_mj t_im^ab
//!         + ½⟨mn‖ij⟩ t_mn^ab + ½⟨ab‖ef⟩ t_ij^ef + P(ij)P(ab)⟨mb‖ej⟩ t_im^ae
//!         + ⟨mn‖ef⟩ [ ¼ t_mn^ab t_ij^ef + ½P(ij)P(ab) t_im^ae t_jn^bf
//!                    − ½P(ab) t_ij^ae t_mn^bf − ½P(ij) t_im^ab t_jn^ef ]
//! ```
//!
//! (repeated indices summed; `i j m n` occupied, `a b e f` virtual), which
//! is also the residual of the ground-state amplitude equations, so the
//! amplitudes a caller supplies are verified with the same code that then
//! builds the excited states on them.
//!
//! # Spin orbitals
//!
//! Everything here is over spin orbitals — `2o` occupied, `2v` virtual, the
//! α and β copies of each spatial orbital adjacent — with dense
//! antisymmetrised arrays. For a closed-shell reference three quarters of
//! every such array is zero by spin and a spin-adapted implementation would
//! not store or multiply it; this one does, and pays up to 16× the storage
//! and 64× the arithmetic of the spin-adapted form in exchange for
//! equations that are the same for singlets and triplets and can be checked
//! term by term. The ceiling that follows is stated on the parent module.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

use super::sparse::contract;
use crate::cc::tensor::Tensor;

/// A closed-shell problem over the correlated spatial orbitals, as the
/// transformation consumes it.
pub(super) struct Spatial<'a> {
    /// Correlated occupied spatial orbitals.
    pub(super) o: usize,
    /// Virtual spatial orbitals.
    pub(super) v: usize,
    /// Fock matrix over the correlated orbitals, row-major `(o+v)²`.
    pub(super) fock: &'a [f64],
    /// `(pq|rs)` over the correlated orbitals, row-major `(o+v)⁴`. Consumed:
    /// the singles are folded into it in place.
    pub(super) eri: Vec<f64>,
    /// Electronic energy of the reference determinant.
    pub(super) reference_energy: f64,
    /// Singles amplitudes, `[i·v + a]`.
    pub(super) t1: &'a [f64],
    /// Doubles amplitudes, `[((i·o + j)·v + a)·v + b]`.
    pub(super) t2: &'a [f64],
}

/// A one- or two-body operator in normal order, by blocks. `o`/`v` in a
/// block's name are the spaces of its indices, creators first:
/// `ovvo[m, b, e, j] = ⟨mb‖ej⟩` multiplies `m† b† j e`.
pub(super) struct Operator {
    /// `f_ai`, layout `[a, i]`.
    pub(super) f_vo: Tensor,
    /// `f_me`, layout `[m, e]`.
    pub(super) f_ov: Tensor,
    /// `f_be`, layout `[b, e]`.
    pub(super) f_vv: Tensor,
    /// `f_mj`, layout `[m, j]`.
    pub(super) f_oo: Tensor,
    oooo: Option<Tensor>,
    ooov: Option<Tensor>,
    oovv: Option<Tensor>,
    ovoo: Option<Tensor>,
    ovvo: Option<Tensor>,
    ovvv: Option<Tensor>,
    vvoo: Option<Tensor>,
    vvvo: Option<Tensor>,
    vvvv: Option<Tensor>,
}

/// The parts of `Ω`'s bilinear term that depend on one of its two doubles
/// arguments: `⟨mn‖ef⟩` contracted with that argument four ways.
struct Folded {
    /// `b_mn^bf ⟨mn‖ef⟩`, layout `[b, e]`.
    vv: Tensor,
    /// `⟨mn‖ef⟩ b_jn^ef`, layout `[m, j]`.
    oo: Tensor,
    /// `⟨mn‖ef⟩ b_ij^ef`, layout `[m, n, i, j]`.
    oooo: Tensor,
    /// `⟨mn‖ef⟩ b_jn^bf`, layout `[m, e, j, b]`.
    ovov: Tensor,
}

/// The transformed Hamiltonian of a coupled-cluster ground state.
pub(super) struct Hbar {
    /// Occupied spin orbitals, `2o`.
    pub(super) o: usize,
    /// Virtual spin orbitals, `2v`.
    pub(super) v: usize,
    /// `H̃ = e^{−T₁} H e^{T₁}`.
    pub(super) op: Operator,
    /// Doubles amplitudes over spin orbitals, layout `[i, j, a, b]`.
    pub(super) t2: Tensor,
    /// `½ ⟨mb‖ef⟩ t_ij^ef`, layout `[m, b, i, j]`: what remains of the
    /// particle ladder of `[H̃, R₁]` once it is contracted with `T₂`, so that
    /// no `v⁴` array is rebuilt per product.
    z: Tensor,
    /// The bilinear term's intermediates at `T₂`.
    folded: Folded,
    /// `⟨Φ| H̄ |Φ⟩`: the coupled-cluster electronic energy these amplitudes
    /// give, reference energy included.
    pub(super) energy: f64,
}

/// A one-electron property operator with the singles folded in:
/// `e^{−T₁} Ô e^{T₁}` in normal order. Its reference expectation value is
/// not kept — it multiplies the overlap of the ground and excited states,
/// which is zero, in every transition moment.
pub(super) struct Property {
    op: Operator,
}

fn bug(message: &str) -> QError {
    QError::Internal {
        location: "corr/cc/eom/hbar".into(),
        message: message.into(),
    }
}

/// `Σ x·y` in storage order.
pub(super) fn dot(x: &Tensor, y: &Tensor) -> f64 {
    let mut acc = 0.0;
    for (p, q) in x.data().iter().zip(y.data()) {
        acc += p * q;
    }
    acc
}

/// `acc += factor · P(ab) x` for the layout `[i, j, a, b]`.
fn add_p_ab(acc: &mut Tensor, factor: f64, x: &Tensor) -> Result<()> {
    acc.add(factor, x)?;
    acc.add(-factor, &x.permuted("ijba", "ijab")?)
}

/// `acc += factor · P(ij) x` for the layout `[i, j, a, b]`.
fn add_p_ij(acc: &mut Tensor, factor: f64, x: &Tensor) -> Result<()> {
    acc.add(factor, x)?;
    acc.add(-factor, &x.permuted("jiab", "ijab")?)
}

/// `acc += factor · P(ij) P(ab) x` for the layout `[i, j, a, b]`.
fn add_p_ij_ab(acc: &mut Tensor, factor: f64, x: &Tensor) -> Result<()> {
    acc.add(factor, x)?;
    acc.add(-factor, &x.permuted("jiab", "ijab")?)?;
    acc.add(-factor, &x.permuted("ijba", "ijab")?)?;
    acc.add(factor, &x.permuted("jiba", "ijab")?)
}

/// The part of `Ω_i^a` linear in the doubles `a`, layout `[i, a]`.
fn linear_singles(ctx: &Ctx, op: &Operator, a: &Tensor, o: usize, v: usize) -> Result<Tensor> {
    let mut s = Tensor::zeros(&[o, v]);
    s.add(1.0, &contract(ctx, o, v, &op.f_ov, "me", a, "imae", "ia")?)?;
    if let Some(ovvv) = &op.ovvv {
        s.add(-0.5, &contract(ctx, o, v, ovvv, "maef", a, "imef", "ia")?)?;
    }
    if let Some(ooov) = &op.ooov {
        s.add(-0.5, &contract(ctx, o, v, ooov, "mnie", a, "mnae", "ia")?)?;
    }
    Ok(s)
}

/// The part of `Ω_ij^ab` linear in the doubles `a`, layout `[i, j, a, b]`.
fn linear_doubles(ctx: &Ctx, op: &Operator, a: &Tensor, o: usize, v: usize) -> Result<Tensor> {
    let mut d = Tensor::zeros(&[o, o, v, v]);
    add_p_ab(
        &mut d,
        1.0,
        &contract(ctx, o, v, a, "ijae", &op.f_vv, "be", "ijab")?,
    )?;
    add_p_ij(
        &mut d,
        -1.0,
        &contract(ctx, o, v, a, "imab", &op.f_oo, "mj", "ijab")?,
    )?;
    if let Some(oooo) = &op.oooo {
        d.add(0.5, &contract(ctx, o, v, oooo, "mnij", a, "mnab", "ijab")?)?;
    }
    if let Some(vvvv) = &op.vvvv {
        d.add(0.5, &contract(ctx, o, v, vvvv, "abef", a, "ijef", "ijab")?)?;
    }
    if let Some(ovvo) = &op.ovvo {
        add_p_ij_ab(
            &mut d,
            1.0,
            &contract(ctx, o, v, a, "imae", ovvo, "mbej", "ijab")?,
        )?;
    }
    Ok(d)
}

/// `⟨mn‖ef⟩` contracted with the doubles `b` in the four ways the bilinear
/// term uses it.
fn fold(ctx: &Ctx, oovv: &Tensor, b: &Tensor, o: usize, v: usize) -> Result<Folded> {
    Ok(Folded {
        vv: contract(ctx, o, v, b, "mnbf", oovv, "mnef", "be")?,
        oo: contract(ctx, o, v, oovv, "mnef", b, "jnef", "mj")?,
        oooo: contract(ctx, o, v, oovv, "mnef", b, "ijef", "mnij")?,
        ovov: contract(ctx, o, v, oovv, "mnef", b, "jnbf", "mejb")?,
    })
}

/// The part of `Ω_ij^ab` bilinear in the doubles, with `a` and `b` in the
/// two roles each term gives them and `b` already folded with the
/// integrals:
///
/// ```text
/// ⟨mn‖ef⟩ [ ¼ a_mn^ab b_ij^ef + ½P(ij)P(ab) a_im^ae b_jn^bf
///          − ½P(ab) a_ij^ae b_mn^bf − ½P(ij) a_im^ab b_jn^ef ]
/// ```
///
/// `Ω`'s own quadratic part is `quadratic(t, fold(t))`; its derivative
/// along `r` is `quadratic(t, fold(r)) + quadratic(r, fold(t))`.
fn quadratic(ctx: &Ctx, a: &Tensor, b: &Folded, o: usize, v: usize) -> Result<Tensor> {
    let mut q = Tensor::zeros(&[o, o, v, v]);
    add_p_ab(
        &mut q,
        -0.5,
        &contract(ctx, o, v, a, "ijae", &b.vv, "be", "ijab")?,
    )?;
    add_p_ij(
        &mut q,
        -0.5,
        &contract(ctx, o, v, a, "imab", &b.oo, "mj", "ijab")?,
    )?;
    q.add(
        0.25,
        &contract(ctx, o, v, &b.oooo, "mnij", a, "mnab", "ijab")?,
    )?;
    add_p_ij_ab(
        &mut q,
        0.5,
        &contract(ctx, o, v, a, "imae", &b.ovov, "mejb", "ijab")?,
    )?;
    Ok(q)
}

impl Operator {
    /// A one-body operator from its matrix over the correlated spatial
    /// orbitals (row-major, `n = o + v`), spin-diagonal.
    fn one_body(matrix: &[f64], o: usize, v: usize) -> Self {
        let n = o + v;
        let block = |rows: (usize, usize), cols: (usize, usize)| -> Tensor {
            let mut out = Tensor::zeros(&[2 * rows.1, 2 * cols.1]);
            let width = 2 * cols.1;
            for p in 0..rows.1 {
                for q in 0..cols.1 {
                    let value = matrix[(rows.0 + p) * n + cols.0 + q];
                    for spin in 0..2 {
                        out.data_mut()[(2 * p + spin) * width + 2 * q + spin] = value;
                    }
                }
            }
            out
        };
        let (occ, vir) = ((0, o), (o, v));
        Self {
            f_vo: block(vir, occ),
            f_ov: block(occ, vir),
            f_vv: block(vir, vir),
            f_oo: block(occ, occ),
            oooo: None,
            ooov: None,
            oovv: None,
            ovoo: None,
            ovvo: None,
            ovvv: None,
            vvoo: None,
            vvvo: None,
            vvvv: None,
        }
    }

    /// `[self, R₁]` for the singles `r`, layout `[i, a]`: the operator whose
    /// integrals are this one's with one index at a time transformed —
    /// a virtual creator index by `−r`, an occupied annihilator index by
    /// `+r` — and whose Fock matrix is rebuilt from those integrals. Only
    /// the blocks `Ω` reads are formed; the particle ladder is left to
    /// [`product`], which has it pre-contracted.
    fn commutator(&self, ctx: &Ctx, r: &Tensor, o: usize, v: usize) -> Result<Self> {
        let c = |a: &Tensor, la: &str, b: &Tensor, lb: &str, out: &str| -> Result<Tensor> {
            contract(ctx, o, v, a, la, b, lb, out)
        };
        let mut f_vo = c(&self.f_vv, "ae", r, "ie", "ai")?;
        f_vo.add(-1.0, &c(r, "ma", &self.f_oo, "mi", "ai")?)?;
        if let Some(ovvo) = &self.ovvo {
            f_vo.add(1.0, &c(ovvo, "nafi", r, "nf", "ai")?)?;
        }
        let f_ov = if let Some(oovv) = &self.oovv {
            c(oovv, "mnef", r, "nf", "me")?
        } else {
            let mut zero = self.f_ov.clone();
            zero.data_mut().fill(0.0);
            zero
        };
        let mut f_vv = c(r, "mb", &self.f_ov, "me", "be")?;
        if let Some(ovvv) = &self.ovvv {
            f_vv.add(1.0, &c(ovvv, "nbef", r, "nf", "be")?)?;
        }
        for x in f_vv.data_mut() {
            *x = -*x;
        }
        let mut f_oo = c(&self.f_ov, "me", r, "je", "mj")?;
        if let Some(ooov) = &self.ooov {
            f_oo.add(1.0, &c(ooov, "mnjf", r, "nf", "mj")?)?;
        }

        let oooo = match &self.ooov {
            Some(ooov) => {
                let mut x = c(ooov, "mnie", r, "je", "mnij")?;
                let swapped = x.permuted("mnji", "mnij")?;
                x.add(-1.0, &swapped)?;
                Some(x)
            }
            None => None,
        };
        let (ooov, ovvv) = match &self.oovv {
            Some(oovv) => {
                let mut ovvv = c(oovv, "mnef", r, "na", "maef")?;
                for x in ovvv.data_mut() {
                    *x = -*x;
                }
                (Some(c(oovv, "mnfe", r, "if", "mnie")?), Some(ovvv))
            }
            None => (None, None),
        };
        let ovvo = match (&self.ooov, &self.ovvv) {
            (Some(ooov), Some(ovvv)) => {
                let mut x = c(ooov, "mnje", r, "nb", "mbej")?;
                x.add(1.0, &c(ovvv, "mbef", r, "jf", "mbej")?)?;
                Some(x)
            }
            _ => None,
        };
        let vvoo = match (&self.ovoo, &self.vvvo) {
            (Some(ovoo), Some(vvvo)) => {
                let x = c(r, "ma", ovoo, "mbij", "abij")?;
                let y = c(vvvo, "abei", r, "je", "abij")?;
                let mut out = x.permuted("baij", "abij")?;
                out.add(-1.0, &x)?;
                out.add(-1.0, &y)?;
                out.add(1.0, &y.permuted("abji", "abij")?)?;
                Some(out)
            }
            _ => None,
        };
        Ok(Self {
            f_vo,
            f_ov,
            f_vv,
            f_oo,
            oooo,
            ooov,
            oovv: None,
            ovoo: None,
            ovvo,
            ovvv,
            vvoo,
            vvvo: None,
            vvvv: None,
        })
    }
}

/// `⟨μ| e^{−T₂} Ô e^{T₂} |Φ⟩` over singles and doubles: `Ω` of the operator
/// at the doubles `t2`, whose folded form is passed for a two-body operator.
fn excitation(
    ctx: &Ctx,
    op: &Operator,
    t2: &Tensor,
    folded: Option<&Folded>,
    o: usize,
    v: usize,
) -> Result<(Tensor, Tensor)> {
    let mut singles = op.f_vo.permuted("ai", "ia")?;
    singles.add(1.0, &linear_singles(ctx, op, t2, o, v)?)?;
    let mut doubles = linear_doubles(ctx, op, t2, o, v)?;
    if let Some(vvoo) = &op.vvoo {
        doubles.add(1.0, &vvoo.permuted("abij", "ijab")?)?;
    }
    if let Some(folded) = folded {
        doubles.add(1.0, &quadratic(ctx, t2, folded, o, v)?)?;
    }
    Ok((singles, doubles))
}

/// `⟨Φ| [Ō, R] |Φ⟩` and `⟨μ| [Ō, R] |Φ⟩` for `R = R₁ + R₂`, with
/// `Ō = e^{−T₂} Ô e^{T₂}`: the reference, singles and doubles components of
/// the connected product. `ladder` is the pre-contracted particle ladder
/// and the folded amplitudes, for a two-body operator.
fn product(
    ctx: &Ctx,
    op: &Operator,
    t2: &Tensor,
    ladder: Option<(&Tensor, &Folded)>,
    r1: &Tensor,
    r2: &Tensor,
    o: usize,
    v: usize,
) -> Result<(f64, Tensor, Tensor)> {
    let derived = op.commutator(ctx, r1, o, v)?;

    let mut singles = derived.f_vo.permuted("ai", "ia")?;
    singles.add(1.0, &linear_singles(ctx, &derived, t2, o, v)?)?;
    singles.add(1.0, &linear_singles(ctx, op, r2, o, v)?)?;

    let mut doubles = linear_doubles(ctx, &derived, t2, o, v)?;
    if let Some(vvoo) = &derived.vvoo {
        doubles.add(1.0, &vvoo.permuted("abij", "ijab")?)?;
    }
    doubles.add(1.0, &linear_doubles(ctx, op, r2, o, v)?)?;
    let mut reference = dot(&op.f_ov, r1);
    if let (Some((z, folded)), Some(oovv)) = (ladder, &op.oovv) {
        add_p_ab(
            &mut doubles,
            -1.0,
            &contract(ctx, o, v, r1, "ma", z, "mbij", "ijab")?,
        )?;
        doubles.add(1.0, &quadratic(ctx, t2, &fold(ctx, oovv, r2, o, v)?, o, v)?)?;
        doubles.add(1.0, &quadratic(ctx, r2, folded, o, v)?)?;
        reference += 0.25 * dot(oovv, r2);
    }
    Ok((reference, singles, doubles))
}

/// `m[p, q]` with `X = 1 − t₁` applied to the row index and `Y = 1 + t₁ᵀ`
/// to the column index, in place.
fn dress_matrix(m: &mut [f64], t1: &[f64], o: usize, v: usize) {
    let n = o + v;
    for a in 0..v {
        for i in 0..o {
            let t = t1[i * v + a];
            for q in 0..n {
                m[(o + a) * n + q] -= t * m[i * n + q];
            }
        }
    }
    for p in 0..n {
        for i in 0..o {
            let mut acc = 0.0;
            for a in 0..v {
                acc += t1[i * v + a] * m[p * n + o + a];
            }
            m[p * n + i] += acc;
        }
    }
}

/// `(pq|rs)` with `X` applied to `p` and `r` and `Y` to `q` and `s`, in
/// place. Each pass reads only indices the pass does not write, so no copy
/// is needed.
fn dress_integrals(ctx: &Ctx, g: &mut [f64], t1: &[f64], o: usize, v: usize) -> Result<()> {
    let n = o + v;
    // Stride of each of the four indices.
    for (axis, creator) in [(0, true), (1, false), (2, true), (3, false)] {
        ctx.check_cancelled()?;
        let stride = n.pow(3 - axis);
        let outer = n.pow(axis);
        for block in 0..outer {
            let base = block * stride * n;
            for i in 0..o {
                for a in 0..v {
                    let t = t1[i * v + a];
                    // Creator: row a ← row a − t·row i. Annihilator:
                    // row i ← row i + t·row a.
                    let (target, source, factor) = if creator {
                        (base + (o + a) * stride, base + i * stride, -t)
                    } else {
                        (base + i * stride, base + (o + a) * stride, t)
                    };
                    for k in 0..stride {
                        g[target + k] += factor * g[source + k];
                    }
                }
            }
        }
    }
    Ok(())
}

/// `Σ_k 2 m_kk` and `Σ_kl [2(kk|ll) − (kl|lk)]` over the occupied orbitals.
fn closed_shell_energy(h: &[f64], g: &[f64], o: usize, n: usize) -> f64 {
    let at = |p: usize, q: usize, r: usize, s: usize| g[((p * n + q) * n + r) * n + s];
    let mut energy = 0.0;
    for k in 0..o {
        energy += 2.0 * h[k * n + k];
        for l in 0..o {
            energy += 2.0 * at(k, k, l, l) - at(k, l, l, k);
        }
    }
    energy
}

/// `Σ_k [2(pq|kk) − (pk|kq)]`, row-major `n²`.
fn mean_field(g: &[f64], o: usize, n: usize) -> Vec<f64> {
    let at = |p: usize, q: usize, r: usize, s: usize| g[((p * n + q) * n + r) * n + s];
    let mut out = vec![0.0; n * n];
    for p in 0..n {
        for q in 0..n {
            let mut acc = 0.0;
            for k in 0..o {
                acc += 2.0 * at(p, q, k, k) - at(p, k, k, q);
            }
            out[p * n + q] = acc;
        }
    }
    out
}

/// One antisymmetrised block `⟨pq‖rs⟩ = (pr|qs) − (ps|qr)` over spin
/// orbitals, from spatial integrals in chemists' order. `spaces` gives the
/// first spatial orbital and the count of each index's space.
fn spin_block(ctx: &Ctx, g: &[f64], n: usize, spaces: [(usize, usize); 4]) -> Result<Tensor> {
    let at = |p: usize, q: usize, r: usize, s: usize| g[((p * n + q) * n + r) * n + s];
    let dims = spaces.map(|(_, count)| 2 * count);
    let mut data = Vec::with_capacity(dims.iter().product());
    for p in 0..dims[0] {
        ctx.check_cancelled()?;
        let (sp, xp) = (spaces[0].0 + p / 2, p % 2);
        for q in 0..dims[1] {
            let (sq, xq) = (spaces[1].0 + q / 2, q % 2);
            for r in 0..dims[2] {
                let (sr, xr) = (spaces[2].0 + r / 2, r % 2);
                for s in 0..dims[3] {
                    let (ss, xs) = (spaces[3].0 + s / 2, s % 2);
                    let mut value = 0.0;
                    if xp == xr && xq == xs {
                        value += at(sp, sr, sq, ss);
                    }
                    if xp == xs && xq == xr {
                        value -= at(sp, ss, sq, sr);
                    }
                    data.push(value);
                }
            }
        }
    }
    Tensor::from_data(&dims, data)
}

/// Closed-shell doubles over spin orbitals, layout `[i, j, a, b]`:
/// `t_{iσ jτ}^{aσ bτ} = t_ij^ab`, antisymmetrised.
pub(super) fn spin_doubles(t2: &[f64], o: usize, v: usize) -> Result<Tensor> {
    let spatial = |i: usize, j: usize, a: usize, b: usize| t2[((i * o + j) * v + a) * v + b];
    let mut data = Vec::with_capacity(16 * o * o * v * v);
    for i in 0..2 * o {
        for j in 0..2 * o {
            for a in 0..2 * v {
                for b in 0..2 * v {
                    let mut value = 0.0;
                    if i % 2 == a % 2 && j % 2 == b % 2 {
                        value += spatial(i / 2, j / 2, a / 2, b / 2);
                    }
                    if i % 2 == b % 2 && j % 2 == a % 2 {
                        value -= spatial(i / 2, j / 2, b / 2, a / 2);
                    }
                    data.push(value);
                }
            }
        }
    }
    Tensor::from_data(&[2 * o, 2 * o, 2 * v, 2 * v], data)
}

impl Hbar {
    /// Fold the singles into the Hamiltonian and sort it into spin-orbital
    /// blocks.
    ///
    /// # Errors
    /// Returns [`QError::Internal`] for arrays that disagree with the stated
    /// sizes and propagates cancellation.
    pub(super) fn build(ctx: &Ctx, input: Spatial<'_>) -> Result<Self> {
        let Spatial {
            o,
            v,
            fock,
            eri: mut g,
            reference_energy,
            t1,
            t2,
        } = input;
        let n = o + v;
        if fock.len() != n * n
            || g.len() != n.pow(4)
            || t1.len() != o * v
            || t2.len() != o * o * v * v
        {
            return Err(bug("the spatial problem's arrays disagree with its sizes"));
        }
        // h = f − mean field, in the bare integrals; then both are dressed
        // and the Fock matrix is rebuilt.
        let bare_field = mean_field(&g, o, n);
        let mut h: Vec<f64> = fock.iter().zip(&bare_field).map(|(f, m)| f - m).collect();
        let bare_energy = closed_shell_energy(&h, &g, o, n);
        dress_matrix(&mut h, t1, o, v);
        dress_integrals(ctx, &mut g, t1, o, v)?;
        let dressed_energy = closed_shell_energy(&h, &g, o, n);
        let dressed_fock: Vec<f64> = h
            .iter()
            .zip(mean_field(&g, o, n))
            .map(|(h, m)| h + m)
            .collect();

        let (occ, vir) = ((0, o), (o, v));
        let mut op = Operator::one_body(&dressed_fock, o, v);
        op.oooo = Some(spin_block(ctx, &g, n, [occ, occ, occ, occ])?);
        op.ooov = Some(spin_block(ctx, &g, n, [occ, occ, occ, vir])?);
        op.oovv = Some(spin_block(ctx, &g, n, [occ, occ, vir, vir])?);
        op.ovoo = Some(spin_block(ctx, &g, n, [occ, vir, occ, occ])?);
        op.ovvo = Some(spin_block(ctx, &g, n, [occ, vir, vir, occ])?);
        op.ovvv = Some(spin_block(ctx, &g, n, [occ, vir, vir, vir])?);
        op.vvoo = Some(spin_block(ctx, &g, n, [vir, vir, occ, occ])?);
        op.vvvo = Some(spin_block(ctx, &g, n, [vir, vir, vir, occ])?);
        op.vvvv = Some(spin_block(ctx, &g, n, [vir, vir, vir, vir])?);
        drop(g);

        let t2 = spin_doubles(t2, o, v)?;
        let (Some(ovvv), Some(oovv)) = (&op.ovvv, &op.oovv) else {
            return Err(bug("a two-body block is missing from the Hamiltonian"));
        };
        let mut z = contract(ctx, 2 * o, 2 * v, ovvv, "mbef", &t2, "ijef", "mbij")?;
        for x in z.data_mut() {
            *x *= 0.5;
        }
        let folded = fold(ctx, oovv, &t2, 2 * o, 2 * v)?;
        let energy = reference_energy - bare_energy + dressed_energy + 0.25 * dot(oovv, &t2);
        Ok(Self {
            o: 2 * o,
            v: 2 * v,
            op,
            t2,
            z,
            folded,
            energy,
        })
    }

    /// The residual of the ground-state amplitude equations at the supplied
    /// amplitudes: `⟨Φ_i^a| H̄ |Φ⟩`, `⟨Φ_ij^ab| H̄ |Φ⟩`.
    pub(super) fn ground_residual(&self, ctx: &Ctx) -> Result<(Tensor, Tensor)> {
        excitation(ctx, &self.op, &self.t2, Some(&self.folded), self.o, self.v)
    }

    /// `⟨Φ| [H̄, R] |Φ⟩`, `⟨Φ_i^a| [H̄, R] |Φ⟩`, `⟨Φ_ij^ab| [H̄, R] |Φ⟩`.
    pub(super) fn sigma(
        &self,
        ctx: &Ctx,
        r1: &Tensor,
        r2: &Tensor,
    ) -> Result<(f64, Tensor, Tensor)> {
        product(
            ctx,
            &self.op,
            &self.t2,
            Some((&self.z, &self.folded)),
            r1,
            r2,
            self.o,
            self.v,
        )
    }

    /// `Σ_jb l_ij^ab x_j^b`, layout `[i, a]`: a doubles vector contracted
    /// with a singles one.
    pub(super) fn through(&self, ctx: &Ctx, doubles: &Tensor, singles: &Tensor) -> Result<Tensor> {
        contract(ctx, self.o, self.v, doubles, "ijab", singles, "jb", "ia")
    }

    /// `⟨Φ| [H̄, R] |Φ⟩` alone: the reference row of `H̄` on a vector.
    pub(super) fn reference_product(&self, r1: &Tensor, r2: &Tensor) -> f64 {
        let mut value = dot(&self.op.f_ov, r1);
        if let Some(oovv) = &self.op.oovv {
            value += 0.25 * dot(oovv, r2);
        }
        value
    }

    /// A one-electron property operator from its matrix over the correlated
    /// spatial orbitals (row-major), with the singles `t1` folded in.
    pub(super) fn property(&self, matrix: &[f64], t1: &[f64]) -> Property {
        let (o, v) = (self.o / 2, self.v / 2);
        let mut dressed = matrix.to_vec();
        dress_matrix(&mut dressed, t1, o, v);
        Property {
            op: Operator::one_body(&dressed, o, v),
        }
    }

    /// `⟨Φ_i^a| Ō |Φ⟩`, `⟨Φ_ij^ab| Ō |Φ⟩` for a property operator.
    pub(super) fn property_excitation(
        &self,
        ctx: &Ctx,
        property: &Property,
    ) -> Result<(Tensor, Tensor)> {
        excitation(ctx, &property.op, &self.t2, None, self.o, self.v)
    }

    /// `⟨Φ| [Ō, R] |Φ⟩`, `⟨Φ_i^a| [Ō, R] |Φ⟩`, `⟨Φ_ij^ab| [Ō, R] |Φ⟩` for a
    /// property operator.
    pub(super) fn property_product(
        &self,
        ctx: &Ctx,
        property: &Property,
        r1: &Tensor,
        r2: &Tensor,
    ) -> Result<(f64, Tensor, Tensor)> {
        product(ctx, &property.op, &self.t2, None, r1, r2, self.o, self.v)
    }

    /// The product from the left: `(τ₁, τ₂)` with
    /// `τ₁·r₁ + ¼ τ₂·r₂ = l₀ σ₀(r) + l₁·σ₁(r) + ¼ l₂·σ₂(r)` for every `r`,
    /// where `σ` is [`Self::sigma`] and a doubles inner product runs over
    /// all four indices (hence the quarter). `l2` must be antisymmetric.
    ///
    /// This is the transpose of [`Self::sigma`] term by term: each
    /// contraction there has one line here with the vector and the result
    /// exchanged, and the two are tied together by a unit test that
    /// evaluates the identity above for unrelated `l` and `r`.
    pub(super) fn left_sigma(
        &self,
        ctx: &Ctx,
        l0: f64,
        l1: &Tensor,
        l2: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let (o, v) = (self.o, self.v);
        let c = |a: &Tensor, la: &str, b: &Tensor, lb: &str, out: &str| -> Result<Tensor> {
            contract(ctx, o, v, a, la, b, lb, out)
        };
        let op = &self.op;
        let (
            Some(oooo),
            Some(ooov),
            Some(oovv),
            Some(ovoo),
            Some(ovvo),
            Some(ovvv),
            Some(vvvo),
            Some(vvvv),
        ) = (
            &op.oooo, &op.ooov, &op.oovv, &op.ovoo, &op.ovvo, &op.ovvv, &op.vvvo, &op.vvvv,
        )
        else {
            return Err(bug("a two-body block is missing from the Hamiltonian"));
        };
        let t = &self.t2;
        let w1 = l1;
        let mut w2 = l2.clone();
        for x in w2.data_mut() {
            *x *= 0.25;
        }
        let w2 = &w2;

        // What multiplies each block of [H̃, R₁] in l·σ(R₁): the weights
        // contracted with T₂.
        let d_ov = c(w1, "ia", t, "imae", "me")?;
        let d_ovvv = c(w1, "ia", t, "imef", "maef")?;
        let d_ooov = c(w1, "ia", t, "mnae", "mnie")?;
        let d_vv = c(w2, "ijab", t, "ijae", "be")?;
        let d_oo = c(w2, "ijab", t, "imab", "mj")?;
        let d_oooo = c(t, "mnab", w2, "ijab", "mnij")?;
        let d_ovvo = c(w2, "ijab", t, "imae", "mbej")?;

        let mut s = c(w1, "ia", &op.f_vv, "ae", "ie")?;
        s.add(-1.0, &c(&op.f_oo, "mi", w1, "ia", "ma")?)?;
        s.add(1.0, &c(ovvo, "nafi", w1, "ia", "nf")?)?;
        s.add(1.0, &c(oovv, "mnef", &d_ov, "me", "nf")?)?;
        s.add(-2.0, &c(&op.f_ov, "me", &d_vv, "be", "mb")?)?;
        s.add(-2.0, &c(ovvv, "nbef", &d_vv, "be", "nf")?)?;
        s.add(-2.0, &c(&d_oo, "mj", &op.f_ov, "me", "je")?)?;
        s.add(-2.0, &c(ooov, "mnjf", &d_oo, "mj", "nf")?)?;
        let mut d_oooo_anti = d_oooo.clone();
        d_oooo_anti.add(-1.0, &d_oooo.permuted("mnji", "mnij")?)?;
        s.add(0.5, &c(&d_oooo_anti, "mnij", ooov, "mnie", "je")?)?;
        s.add(-0.5, &c(&d_ooov, "mnie", oovv, "mnfe", "if")?)?;
        s.add(0.5, &c(oovv, "mnef", &d_ovvv, "maef", "na")?)?;
        s.add(4.0, &c(ooov, "mnje", &d_ovvo, "mbej", "nb")?)?;
        s.add(4.0, &c(&d_ovvo, "mbej", ovvv, "mbef", "jf")?)?;
        s.add(-2.0, &c(ovoo, "mbij", w2, "ijab", "ma")?)?;
        s.add(-2.0, &c(w2, "ijab", vvvo, "abei", "je")?)?;
        s.add(-2.0, &c(&self.z, "mbij", w2, "ijab", "ma")?)?;
        s.add(l0, &op.f_ov)?;

        // l·σ(R₂), as what multiplies each element of R₂ before
        // antisymmetrisation.
        let mut g = c(w1, "ia", &op.f_ov, "jb", "ijab")?;
        g.add(-0.5, &c(w1, "ie", ovvv, "jeab", "ijab")?)?;
        g.add(-0.5, &c(ooov, "ijmb", w1, "ma", "ijab")?)?;
        g.add(2.0, &c(w2, "ijae", &op.f_vv, "eb", "ijab")?)?;
        g.add(-2.0, &c(w2, "imab", &op.f_oo, "jm", "ijab")?)?;
        g.add(0.5, &c(oooo, "ijmn", w2, "mnab", "ijab")?)?;
        g.add(0.5, &c(w2, "ijef", vvvv, "efab", "ijab")?)?;
        g.add(4.0, &c(w2, "imae", ovvo, "jebm", "ijab")?)?;
        // The bilinear term with R₂ outside the folded amplitudes ...
        let f = &self.folded;
        g.add(-1.0, &c(w2, "ijae", &f.vv, "eb", "ijab")?)?;
        g.add(-1.0, &c(w2, "imab", &f.oo, "jm", "ijab")?)?;
        g.add(0.25, &c(&f.oooo, "ijmn", w2, "mnab", "ijab")?)?;
        g.add(2.0, &c(w2, "imae", &f.ovov, "jbme", "ijab")?)?;
        // ... and with R₂ inside them.
        g.add(-1.0, &c(oovv, "ijeb", &d_vv, "ae", "ijab")?)?;
        g.add(-1.0, &c(&d_oo, "mi", oovv, "mjab", "ijab")?)?;
        g.add(0.25, &c(&d_oooo, "mnij", oovv, "mnab", "ijab")?)?;
        g.add(2.0, &c(&d_ovvo, "maei", oovv, "mjeb", "ijab")?)?;

        let mut doubles = oovv.clone();
        for x in doubles.data_mut() {
            *x *= l0;
        }
        add_p_ij_ab(&mut doubles, 1.0, &g)?;
        Ok((s, doubles))
    }
}

#[cfg(test)]
mod tests;

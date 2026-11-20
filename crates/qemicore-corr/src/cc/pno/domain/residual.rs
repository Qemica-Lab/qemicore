//! The projected CCSD equations in pair spaces on projected atomic orbitals,
//! evaluated pair by pair through sparse maps.
//!
//! # The equations
//!
//! Closed-shell CCSD is written in the `T₁`-similarity-transformed
//! Hamiltonian `H̃ = e^{−T₁} H e^{T₁}` (the "t1-transformed Hamiltonian" of
//! DePrince and Sherrill): with every integral and the Fock matrix dressed by
//! the singles, the doubles equation has the form of the CCD equation and the
//! singles equation four terms. With factors `B^Q_pq` the dressing is a
//! transformation of the factors. For a creation index the virtual orbitals
//! are dressed, for an annihilation index the occupied ones:
//!
//! ```text
//! B̃_ki = B_ki + Σ_b B_kb t_ib        B̃_kc = B_kc
//! B̃_ac = B_ac − Σ_k t_ka B_kc         B̃_ai = B_ai + Σ_b B̃_ab t_ib − Σ_k t_ka B̃_ki
//! ```
//!
//! and the Fock matrix is `F̃ = L F′ R` with `F′_pq = f_pq + Σ_kb t_kb [2(pq|kb)
//! − (pb|kq)]` and `L`, `R` the same index dressings. The doubles residual,
//! `(ij)` ordered, `P` the symmetriser `X^{ij}_{ab} + X^{ji}_{ba}`:
//!
//! ```text
//! Ω^{ij}_{ab} = (ai|bj)~ + Σ_cd (ac|bd)~ t^{ij}_{cd} + Σ_kl W_klij t^{kl}_{ab} + P[ h^{ij}_{ab} ]
//! W_klij      = (ki|lj)~ + Σ_cd (kc|ld) t^{ij}_{cd}
//! h^{ij}_{ab} = Σ_c 𝔉_ac t^{ij}_{cb} − Σ_k 𝔥_ki t^{kj}_{ab}
//!             + Σ_kc [ D^{ik}_{ac} u^{kj}_{cb} − E^{ik}_{ac} t^{kj}_{cb} − E^{ik}_{bc} t^{kj}_{ac} ]
//! 𝔉_ac = F̃_ac − Σ_kld L_kcld t^{kl}_{ad}      𝔥_ki = F̃_ki + Σ_lcd L_kcld t^{il}_{cd}
//! D^{ik}_{ac} = (ai|kc)~ + ½ Σ_ld t^{il}_{ad} L_ldkc − ½ Σ_ld t^{il}_{da} (ld|kc)
//! E^{ik}_{ac} = (ki|ac)~ − ½ Σ_ld t^{il}_{da} (lc|kd)
//! ```
//!
//! with `L_pqrs = 2(pq|rs) − (ps|rq)` over undressed integrals and `u = 2t −
//! tᵀ`; and the singles residual
//!
//! ```text
//! Ω^i_a = F̃_ai + Σ_kc F̃_kc u^{ki}_{ca} + Σ_kcd u^{ki}_{cd} (ad|kc)~ − Σ_klc u^{kl}_{ac} (ki|lc)~ .
//! ```
//!
//! These are the canonical module's equations term for term at `t₁ = 0`,
//! with each bare integral replaced by its dressed form in the orientation
//! its creation and annihilation indices fix; the quadratic terms read
//! `(kc|ld)`, which the dressing leaves alone. That the two are the same
//! residual at every `t₁` is not assumed: a test evaluates both on random
//! amplitudes in truncated spaces.
//!
//! # In pair spaces
//!
//! Each strong pair `p = (i ≤ j)` has a space `d_p = X Z_p` and amplitudes
//! `t^{ij} = d_p t̃_p d_pᵀ`, `t^{ji}` its transpose; each orbital a singles
//! space and `t_i = d_i t̂_i`. The residual solved for is the projection
//! `d_pᵀ Ω^{ij} d_p`, `d_iᵀ Ω^i`. Substituting the expansions, every term is a
//! product of small matrices: overlaps `S_pq = d_pᵀ d_q`, factors with one
//! occupied index `b^Q_{pk} = d_pᵀ B^Q_{·k}`, the two-virtual factors
//! `G^Q_{pq} = d_pᵀ B^Q d_q` and the amplitudes. No term is neglected and no
//! canonical virtual index appears; that is what makes the cost a function
//! of the pair spaces.
//!
//! # Sparse maps
//!
//! Three rules decide which of those small matrices exist; a missing one is
//! zero.
//!
//! 1. Orbital `k` *touches* space `σ` when `k`'s domain shares an atom with
//!    `σ`'s. `b_{σk}`, `d_σᵀ t_k` and every quantity built from them exist
//!    only for touching orbitals.
//! 2. Orbitals `k` and `l` are *neighbours* when their domains share an atom.
//!    `B_kb t_lb` (the singles of `l` seen by `k`) exists only for neighbours.
//! 3. Spaces `σ` and `τ` *couple* when their atoms intersect. `S_στ` and
//!    `G_στ` exist only for coupled spaces.
//!
//! With every atom in every domain all three rules admit everything and the
//! equations are the projected equations exactly, which is how they are
//! tested. With local domains each pair couples to a bounded number of
//! orbitals and pairs, and the work of one evaluation grows with the number
//! of pairs times those bounds: [`Evaluation::flops`] counts it.
//!
//! # Fitting contexts
//!
//! Every product of two factors is formed in one fitting context
//! ([`super::fit`]). With global factors there is one context and it owns
//! every residual. With domain-local fitting each strong pair's doubles
//! residual and each orbital's singles residual is evaluated in a context of
//! its own, whose *fitting domain* is, by rule, the atoms of the residual's
//! own space and of the domains of every orbital touching it. Quantities of
//! the neighbouring spaces the residual reads are fitted there too, their
//! parts outside the fitting domain dropped with the basis functions there:
//! a truncation exact only when the domains are complete. A context computes for itself the dressed quantities its
//! residual needs — the singles seen by its orbitals, the dressed occupied
//! factors and Fock matrix, its spaces' dressed factors — so nothing crosses
//! from one context to another but the amplitudes and the overlaps, which no
//! fit enters. A fourth sparse-map rule follows: the singles of an orbital
//! that touches none of a context's spaces are invisible to it, in the
//! Coulomb part of the dressed Fock matrix as everywhere else; that too is
//! exact when the domains are complete.
//!
//! # Determinism
//!
//! Every phase is one task per context, orbital, space or pair, each serial
//! inside, collected in index order; every sum across tasks is serial.

use std::collections::BTreeMap;

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use rayon::prelude::*;

use super::super::super::ccsd::{Diis, Iteration};
use super::super::Convergence;
use super::fit::{Fit, FitContext};
use super::integrals::Integrals;
use super::linear::{
    Flops, axpy, dot, gather, gemm, gemm_nt, gemm_tn, product, product_nt, product_tn, sandwich,
    transpose,
};
use super::paos::{intersects, union};

/// Marks an absent index.
const NONE: usize = usize::MAX;

/// A subspace of the virtual space on projected atomic orbitals,
/// orthonormal and semicanonical.
#[derive(Debug, Clone)]
pub(super) struct Space {
    /// The PAOs it is expanded over, ascending.
    pub(super) functions: Vec<usize>,
    /// Coefficients, `m × n`.
    pub(super) z: Vec<f64>,
    /// Vectors.
    pub(super) n: usize,
    /// `Zᵀ F̄ Z`, which is diagonal: the vectors' Fock energies.
    pub(super) eps: Vec<f64>,
    /// The atoms of the domain the space was built in, ascending.
    pub(super) atoms: Vec<usize>,
}

impl Space {
    pub(super) fn m(&self) -> usize {
        self.functions.len()
    }
}

/// The strong pairs and every space the equations are solved in.
pub(super) struct Layout {
    /// Correlated occupied orbitals.
    pub(super) o: usize,
    /// Strong pairs `i ≤ j`.
    pub(super) pairs: Vec<(usize, usize)>,
    /// `[k·o + l]`: the strong pair holding `k` and `l`, or [`NONE`].
    pub(super) index: Vec<usize>,
    /// The pair spaces, in the order of `pairs`, then one singles space per
    /// orbital.
    pub(super) spaces: Vec<Space>,
    /// The atoms of each orbital's domain.
    pub(super) orbital_atoms: Vec<Vec<usize>>,
}

impl Layout {
    /// A layout over `pairs` (ascending, `i ≤ j`) with the pair spaces
    /// followed by the singles spaces.
    pub(super) fn new(
        o: usize,
        pairs: Vec<(usize, usize)>,
        spaces: Vec<Space>,
        orbital_atoms: Vec<Vec<usize>>,
    ) -> Self {
        let mut index = vec![NONE; o * o];
        for (p, &(i, j)) in pairs.iter().enumerate() {
            index[i * o + j] = p;
            index[j * o + i] = p;
        }
        Self {
            o,
            pairs,
            index,
            spaces,
            orbital_atoms,
        }
    }

    pub(super) fn singles(&self, i: usize) -> usize {
        self.pairs.len() + i
    }

    pub(super) fn pair(&self, k: usize, l: usize) -> Option<usize> {
        let p = self.index[k * self.o + l];
        (p != NONE).then_some(p)
    }
}

/// The rules of the module documentation, evaluated.
pub(super) struct Maps {
    /// Per space: touching orbitals, ascending.
    pub(super) touching: Vec<Vec<usize>>,
    /// Per space: `[k]` → position in `touching`, or [`NONE`].
    position: Vec<Vec<usize>>,
    /// Per orbital: neighbours, ascending, itself included.
    pub(super) neighbours: Vec<Vec<usize>>,
    /// `[σ·S + τ]`: whether two spaces couple.
    couples: Vec<bool>,
    /// Per orbital `y`: `(k, q)` for every strong pair `q = (k, y)`.
    pub(super) partners: Vec<Vec<(usize, usize)>>,
}

impl Maps {
    /// The sparse maps of a layout.
    pub(super) fn new(layout: &Layout) -> Self {
        let (o, spaces) = (layout.o, &layout.spaces);
        let count = spaces.len();
        let atoms = &layout.orbital_atoms;
        let touching: Vec<Vec<usize>> = spaces
            .iter()
            .map(|s| {
                (0..o)
                    .filter(|&k| intersects(&atoms[k], &s.atoms))
                    .collect()
            })
            .collect();
        let position = touching
            .iter()
            .map(|list| {
                let mut at = vec![NONE; o];
                for (n, &k) in list.iter().enumerate() {
                    at[k] = n;
                }
                at
            })
            .collect();
        let neighbours = (0..o)
            .map(|k| {
                (0..o)
                    .filter(|&l| intersects(&atoms[k], &atoms[l]))
                    .collect()
            })
            .collect();
        let mut couples = vec![false; count * count];
        for s in 0..count {
            for t in 0..count {
                couples[s * count + t] = intersects(&spaces[s].atoms, &spaces[t].atoms);
            }
        }
        let partners = (0..o)
            .map(|y| {
                (0..o)
                    .filter_map(|k| layout.pair(k, y).map(|q| (k, q)))
                    .collect()
            })
            .collect();
        Self {
            touching,
            position,
            neighbours,
            couples,
            partners,
        }
    }

    fn at(&self, space: usize, k: usize) -> Option<usize> {
        let p = self.position[space][k];
        (p != NONE).then_some(p)
    }

    fn couple(&self, s: usize, t: usize) -> bool {
        self.couples[s * self.touching.len() + t]
    }

    /// Mean and largest number of orbitals touching a space, and the number
    /// of coupled ordered space pairs.
    pub(super) fn sizes(&self) -> (f64, usize, usize) {
        let count = self.touching.len().max(1);
        let total: usize = self.touching.iter().map(Vec::len).sum();
        let largest = self.touching.iter().map(Vec::len).max().unwrap_or(0);
        let coupled = self.couples.iter().filter(|c| **c).count();
        (total as f64 / count as f64, largest, coupled)
    }
}

/// What one fitting context owns and reads.
pub(super) struct Plan {
    /// Strong pairs whose doubles residual it evaluates.
    pub(super) pairs: Vec<usize>,
    /// Orbitals whose singles residual (and singles energy) it evaluates.
    pub(super) singles: Vec<usize>,
    /// Spaces whose factors it reads, ascending.
    pub(super) spaces: Vec<usize>,
    /// Spaces whose dressed quantities it computes, ascending.
    derived: Vec<usize>,
    /// Orbitals it reads: those touching any of its spaces, ascending.
    pub(super) orbitals: Vec<usize>,
    /// The couples whose two-virtual factors it reads.
    couples: Vec<(usize, usize)>,
    /// Its fitting domain, ascending: the atoms of the space it owns and of
    /// the domains of the orbitals touching that space.
    pub(super) atoms: Vec<usize>,
}

impl Plan {
    /// A plan reading `spaces`, fitted over the domain of `own`: the atoms of
    /// that space and of the domains of the orbitals touching it. `own` is
    /// `None` for the one context of a global fit, whose domain is every
    /// atom the spaces reach.
    fn complete(
        layout: &Layout,
        maps: &Maps,
        owned: (Vec<usize>, Vec<usize>),
        own: Option<usize>,
        (spaces, derived): (Vec<usize>, Vec<usize>),
        couples: Vec<(usize, usize)>,
    ) -> Self {
        let mut orbitals: Vec<usize> = spaces
            .iter()
            .flat_map(|&s| maps.touching[s].iter().copied())
            .collect();
        orbitals.sort_unstable();
        orbitals.dedup();
        let fitted: Vec<usize> = own.map_or_else(|| spaces.clone(), |s| vec![s]);
        let mut atoms = Vec::new();
        for &s in &fitted {
            atoms = union(&atoms, &layout.spaces[s].atoms);
            for &k in &maps.touching[s] {
                atoms = union(&atoms, &layout.orbital_atoms[k]);
            }
        }
        Self {
            pairs: owned.0,
            singles: owned.1,
            spaces,
            derived,
            orbitals,
            couples,
            atoms,
        }
    }
}

/// The fitting contexts of a layout: one owning everything when the fit is
/// global; with a local fit one per strong pair and one per orbital.
pub(super) fn plans(layout: &Layout, maps: &Maps, local: bool) -> Vec<Plan> {
    let count = layout.spaces.len();
    let npairs = layout.pairs.len();
    if !local {
        let mut couples = Vec::new();
        for (p, &(i, j)) in layout.pairs.iter().enumerate() {
            couples.push((p, p));
            for y in [i, j] {
                couples.extend(maps.partners[y].iter().map(|&(_, q)| (p, q)));
            }
        }
        for i in 0..layout.o {
            couples.extend(
                maps.partners[i]
                    .iter()
                    .map(|&(_, q)| (layout.singles(i), q)),
            );
        }
        couples.sort_unstable();
        couples.dedup();
        return vec![Plan::complete(
            layout,
            maps,
            ((0..npairs).collect(), (0..layout.o).collect()),
            None,
            ((0..count).collect(), (0..count).collect()),
            couples,
        )];
    }
    let mut out = Vec::with_capacity(npairs + layout.o);
    for (p, &(i, j)) in layout.pairs.iter().enumerate() {
        let spaces: Vec<usize> = (0..npairs)
            .filter(|&q| q == p || maps.couple(p, q))
            .collect();
        let mut couples = vec![(p, p)];
        for y in [i, j] {
            couples.extend(maps.partners[y].iter().map(|&(_, q)| (p, q)));
        }
        couples.sort_unstable();
        couples.dedup();
        out.push(Plan::complete(
            layout,
            maps,
            (vec![p], Vec::new()),
            Some(p),
            (spaces, vec![p]),
            couples,
        ));
    }
    for i in 0..layout.o {
        let s = layout.singles(i);
        let mut spaces: Vec<usize> = (0..npairs).filter(|&q| maps.couple(s, q)).collect();
        spaces.push(s);
        let mut derived: Vec<usize> = maps.partners[i].iter().map(|&(_, q)| q).collect();
        derived.push(s);
        derived.sort_unstable();
        derived.dedup();
        let mut couples: Vec<(usize, usize)> =
            maps.partners[i].iter().map(|&(_, q)| (s, q)).collect();
        couples.sort_unstable();
        couples.dedup();
        out.push(Plan::complete(
            layout,
            maps,
            (Vec::new(), vec![i]),
            Some(s),
            (spaces, derived),
            couples,
        ));
    }
    out
}

/// What one context keeps between evaluations: its fit and the factors it
/// projected into its spaces.
pub(super) struct Context<C> {
    pub(super) plan: Plan,
    fit: C,
    /// Per space of the layout: `b^Q_{σk}` for touching `k`, `[position][Q][ã]`.
    b: Vec<Option<Vec<f64>>>,
    /// `G^Q_στ`, `[Q][ã][b̃]`.
    g: BTreeMap<(usize, usize), Vec<f64>>,
}

/// What does not change between evaluations.
pub(super) struct Invariants<C> {
    pub(super) maps: Maps,
    /// `[σ·S + τ]`: `S_στ`, for coupled spaces.
    overlap: Vec<Option<Vec<f64>>>,
    pub(super) contexts: Vec<Context<C>>,
    /// Work spent building the overlaps and projecting the factors.
    pub(super) flops: Flops,
    /// Work spent building the contexts' fits.
    pub(super) fitting: Flops,
}

/// Doubles the overlaps, the contexts' projected factors and one evaluation
/// hold, for admission; `naux` bounds each context's vectors.
pub(super) fn elements(
    layout: &Layout,
    maps: &Maps,
    plans: &[Plan],
    naux: usize,
    diis: usize,
) -> Option<u128> {
    let count = layout.spaces.len();
    let naux = naux as u128;
    let n = |s: usize| layout.spaces[s].n as u128;
    let mut total: u128 = 0;
    for s in 0..count {
        for t in 0..count {
            if maps.couple(s, t) {
                total = total.checked_add(n(s).checked_mul(n(t))?)?;
            }
        }
        // s and f′ per evaluation.
        total = total.checked_add(
            (maps.touching[s].len() as u128)
                .checked_mul(n(s))?
                .checked_mul(2)?,
        )?;
    }
    for plan in plans {
        for &s in &plan.spaces {
            let touching = maps.touching[s].len() as u128;
            // b, and the transient c of a derived space.
            total = total.checked_add(
                touching
                    .checked_mul(n(s))?
                    .checked_mul(naux.checked_mul(2)?)?,
            )?;
        }
        for &(s, t) in &plan.couples {
            total = total.checked_add(n(s).checked_mul(n(t))?.checked_mul(naux)?)?;
        }
        let r = plan.orbitals.len() as u128;
        // y, B̃ and F̃ of the context's orbitals.
        total = total.checked_add(r.checked_mul(r)?.checked_mul(2 * naux + 2)?)?;
    }
    let mut unknowns: u128 = 0;
    for p in 0..layout.pairs.len() {
        unknowns = unknowns.checked_add(n(p).checked_mul(n(p))?)?;
        total = total.checked_add(n(p).checked_mul(4 * naux + 2 * n(p))?)?;
    }
    for i in 0..layout.o {
        unknowns = unknowns.checked_add(n(layout.singles(i)))?;
    }
    total.checked_add(unknowns.checked_mul(4 + 2 * diis as u128)?)
}

impl<C: FitContext> Invariants<C> {
    /// Build every context's fit and project its factors, and the overlaps of
    /// coupled spaces.
    ///
    /// # Errors
    /// Propagates the fits' failures and cancellation.
    pub(super) fn new<F: Fit<Context = C>>(
        ctx: &Ctx,
        ints: &Integrals,
        layout: &Layout,
        maps: Maps,
        plans: Vec<Plan>,
        fit: &F,
    ) -> Result<Self> {
        let nbf = ints.paos;
        let count = layout.spaces.len();
        let rows: Vec<(Vec<Option<Vec<f64>>>, Flops)> = layout
            .spaces
            .par_iter()
            .enumerate()
            .map(|(s, space)| -> Result<_> {
                ctx.check_cancelled()?;
                let mut flops = Flops::default();
                let mut row = vec![None; count];
                for (t, other) in layout.spaces.iter().enumerate() {
                    if maps.couple(s, t) {
                        let block = gather(&ints.metric, nbf, &space.functions, &other.functions);
                        row[t] = Some(sandwich(
                            &space.z,
                            &block,
                            &other.z,
                            (space.m(), space.n),
                            (other.m(), other.n),
                            &mut flops,
                        ));
                    }
                }
                Ok((row, flops))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut flops = Flops::default();
        let mut overlap = Vec::with_capacity(count * count);
        for (row, work) in rows {
            overlap.extend(row);
            flops.merge(work);
        }
        let built: Vec<(Context<C>, Flops, Flops)> = plans
            .into_par_iter()
            .map(|plan| -> Result<_> {
                ctx.check_cancelled()?;
                let (mut fitting, mut work) = (Flops::default(), Flops::default());
                let fitted = fit.context(ctx, &plan.atoms, &plan.orbitals, &mut fitting)?;
                let mut b = vec![None; count];
                for &s in &plan.spaces {
                    let space = &layout.spaces[s];
                    let mut block = Vec::new();
                    for &k in &maps.touching[s] {
                        block.extend(fitted.occ_space(k, space, &mut work));
                    }
                    b[s] = Some(block);
                }
                let mut g = BTreeMap::new();
                for &(s, t) in &plan.couples {
                    g.insert(
                        (s, t),
                        fitted.space_space(&layout.spaces[s], &layout.spaces[t], &mut work),
                    );
                }
                Ok((
                    Context {
                        plan,
                        fit: fitted,
                        b,
                        g,
                    },
                    work,
                    fitting,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut contexts = Vec::with_capacity(built.len());
        let mut fitting = Flops::default();
        for (context, work, fit_work) in built {
            contexts.push(context);
            flops.merge(work);
            fitting.merge(fit_work);
        }
        Ok(Self {
            maps,
            overlap,
            contexts,
            flops,
            fitting,
        })
    }

    fn overlap(&self, s: usize, t: usize) -> Option<&[f64]> {
        self.overlap[s * self.maps.touching.len() + t].as_deref()
    }
}

/// Amplitudes in their spaces.
#[derive(Debug, Clone)]
pub(super) struct Amplitudes {
    /// One vector per orbital, in its singles space.
    pub(super) singles: Vec<Vec<f64>>,
    /// One `n × n` block per strong pair, in its space.
    pub(super) doubles: Vec<Vec<f64>>,
}

/// One evaluation of the projected equations.
pub(super) struct Evaluation {
    /// Singles residuals, one per orbital in its space.
    pub(super) singles: Vec<Vec<f64>>,
    /// Doubles residuals, one per strong pair in its space.
    pub(super) doubles: Vec<Vec<f64>>,
    /// The CCSD energy functional at these amplitudes.
    pub(super) energy: f64,
    /// Each strong pair's share of it, singles products included.
    pub(super) pair_energies: Vec<f64>,
    /// Multiply-adds of the evaluation.
    pub(super) flops: Flops,
}

/// What every context of an evaluation shares: nothing a fit enters.
struct Shared<'a, C> {
    ints: &'a Integrals,
    layout: &'a Layout,
    inv: &'a Invariants<C>,
    amps: &'a Amplitudes,
    /// Each pair's block transposed: the amplitudes of `(j, i)`.
    transposed: Vec<Vec<f64>>,
    /// `t_k` on the PAOs of its singles space.
    zt: Vec<Vec<f64>>,
    /// Per space: `d_σᵀ t_k` for touching `k`, `[position][ã]`.
    s: Vec<Vec<f64>>,
}

impl<C> Shared<'_, C> {
    /// `t^{kl}` for the ordered pair, in the space of `(k, l)`.
    fn ordered(&self, k: usize, l: usize) -> Option<(usize, &[f64])> {
        self.layout.pair(k, l).map(|q| {
            if k <= l {
                (q, self.amps.doubles[q].as_slice())
            } else {
                (q, self.transposed[q].as_slice())
            }
        })
    }

    fn space(&self, s: usize) -> &Space {
        &self.layout.spaces[s]
    }

    fn maps(&self) -> &Maps {
        &self.inv.maps
    }

    fn s(&self, space: usize, position: usize) -> &[f64] {
        let n = self.space(space).n;
        &self.s[space][position * n..(position + 1) * n]
    }
}

/// One context's view during an evaluation.
struct Problem<'a, C> {
    shared: &'a Shared<'a, C>,
    context: &'a Context<C>,
    naux: usize,
    /// `[k]` → position in the plan's orbitals, or [`NONE`].
    at: Vec<usize>,
}

impl<C: FitContext> Problem<'_, C> {
    fn b(&self, s: usize, k: usize) -> Option<&[f64]> {
        let size = self.naux * self.shared.space(s).n;
        let p = self.shared.maps().at(s, k)?;
        self.context.b[s]
            .as_ref()
            .map(|block| &block[p * size..(p + 1) * size])
    }

    fn g(&self, s: usize, t: usize) -> Option<&[f64]> {
        self.context.g.get(&(s, t)).map(Vec::as_slice)
    }

    fn fit(&self) -> &C {
        &self.context.fit
    }
}

/// A context's dressed occupied quantities, over its orbitals.
struct Orbital {
    /// `y^Q_{kl} = Σ_b B_kb t_lb` for neighbours, `[k][l][Q]` by position;
    /// zero elsewhere.
    y: Vec<f64>,
    /// `x_Q = 2 Σ_k y^Q_kk`.
    x: Vec<f64>,
    /// `B̃^Q_kl = B^Q_kl + y^Q_kl`, `[k][l][Q]` by position.
    bt: Vec<f64>,
    /// `B^Q_kl`, `[k][l][Q]` by position.
    bare: Vec<f64>,
    /// `F̃_kl`, by position.
    fock: Vec<f64>,
}

impl Orbital {
    fn range(at: &[usize], r: usize, naux: usize, k: usize, l: usize) -> std::ops::Range<usize> {
        let (p, q) = (at[k], at[l]);
        (p * r + q) * naux..(p * r + q + 1) * naux
    }
}

fn orbital_phase<C: FitContext>(problem: &Problem<'_, C>, flops: &mut Flops) -> Orbital {
    let shared = problem.shared;
    let (ints, layout) = (shared.ints, shared.layout);
    let nbf = ints.paos;
    let naux = problem.naux;
    let maps = shared.maps();
    let orbitals = &problem.context.plan.orbitals;
    let r = orbitals.len();
    let at = &problem.at;
    let range = |k: usize, l: usize| Orbital::range(at, r, naux, k, l);
    let mut y = vec![0.0; r * r * naux];
    let mut bare = vec![0.0; r * r * naux];
    for &k in orbitals {
        for &l in orbitals {
            bare[range(k, l)].copy_from_slice(&problem.fit().occ_occ(k, l, flops));
        }
        for &l in &maps.neighbours[k] {
            if at[l] == NONE {
                continue;
            }
            let functions = &shared.space(layout.singles(l)).functions;
            let value = problem.fit().occ_vector(k, functions, &shared.zt[l], flops);
            y[range(k, l)].copy_from_slice(&value);
        }
    }
    let mut x = vec![0.0; naux];
    for &k in orbitals {
        axpy(2.0, &y[range(k, k)], &mut x, flops);
    }
    let mut bt = bare.clone();
    axpy(1.0, &y, &mut bt, flops);
    let mut fock = vec![0.0; r * r];
    for &k in orbitals {
        for &l in orbitals {
            // F′_kl
            let mut value = ints.f_oo[k * layout.o + l] + dot(&bare[range(k, l)], &x, flops);
            // g_kl = F′_k· t_l
            let space = shared.space(layout.singles(l));
            for (&mu, &z) in space.functions.iter().zip(&shared.zt[l]) {
                value += ints.f_ov[k * nbf + mu] * z;
            }
            flops.add(space.m());
            value += dot(&y[range(k, l)], &x, flops);
            for &m in &maps.neighbours[k] {
                if at[m] == NONE {
                    continue;
                }
                let ykm = &y[range(k, m)];
                value -= dot(ykm, &bare[range(m, l)], flops);
                value -= dot(ykm, &y[range(m, l)], flops);
            }
            fock[at[k] * r + at[l]] = value;
        }
    }
    Orbital {
        y,
        x,
        bt,
        bare,
        fock,
    }
}

/// What one space's dressed quantities are, in a context.
struct SpaceData {
    /// `d_σᵀ F′_{k·}` for touching `k`, `[position][ã]`.
    f: Vec<f64>,
    /// Owned pair spaces: `d_pᵀ B̃^Q_{·x}` for the pair's two orbitals,
    /// `[x][Q][ã]`.
    beta: Vec<f64>,
    /// Owned pair spaces: `d_pᵀ F̃_vv d_p`, `n × n`.
    fock: Vec<f64>,
    /// Owned singles spaces: the terms of the singles residual that read no
    /// doubles.
    singles: Vec<f64>,
}

#[allow(
    clippy::too_many_lines,
    reason = "one space's dressed quantities, each a short formula of the module documentation"
)]
fn space_phase<C: FitContext>(
    problem: &Problem<'_, C>,
    orbital: &Orbital,
    s: usize,
    flops: &mut Flops,
) -> SpaceData {
    let shared = problem.shared;
    let (ints, layout) = (shared.ints, shared.layout);
    let nbf = ints.paos;
    let naux = problem.naux;
    let maps = shared.maps();
    let plan = &problem.context.plan;
    let r = plan.orbitals.len();
    let at = &problem.at;
    let range = |k: usize, l: usize| Orbital::range(at, r, naux, k, l);
    let space = shared.space(s);
    let (m, n) = (space.m(), space.n);
    let touching = &maps.touching[s];
    let owned_pair = s < layout.pairs.len() && plan.pairs.contains(&s);
    let owned_singles = s >= layout.pairs.len() && plan.singles.contains(&(s - layout.pairs.len()));
    let size = naux * n;
    let mut c = Vec::new();
    if owned_pair || owned_singles {
        c = vec![0.0; touching.len() * size];
        for (p, &k) in touching.iter().enumerate() {
            let functions = &shared.space(layout.singles(k)).functions;
            let value = problem
                .fit()
                .space_vector(space, functions, &shared.zt[k], flops);
            c[p * size..(p + 1) * size].copy_from_slice(&value);
        }
    }
    let bk = |k: usize| problem.b(s, k);
    // f′_σk = Zᵀ f_ov[k] + Σ_Q x_Q b_σk − Σ_{l∈N(k)∩K(σ)} Σ_Q y_kl b_σl
    let mut fv = vec![0.0; touching.len() * n];
    for (p, &k) in touching.iter().enumerate() {
        let out = &mut fv[p * n..(p + 1) * n];
        let row: Vec<f64> = space
            .functions
            .iter()
            .map(|&mu| ints.f_ov[k * nbf + mu])
            .collect();
        gemm_tn(1.0, &space.z, &row, (n, m, 1), out, flops);
        if let Some(b) = bk(k) {
            gemm_tn(1.0, b, &orbital.x, (n, naux, 1), out, flops);
        }
        for &l in &maps.neighbours[k] {
            if at[l] == NONE || at[k] == NONE {
                continue;
            }
            if let Some(b) = bk(l) {
                gemm_tn(-1.0, b, &orbital.y[range(k, l)], (n, naux, 1), out, flops);
            }
        }
    }
    let mut data = SpaceData {
        f: fv,
        beta: Vec::new(),
        fock: Vec::new(),
        singles: Vec::new(),
    };
    if owned_pair {
        let (i, j) = layout.pairs[s];
        let mut beta = vec![0.0; 2 * size];
        for (slot, x) in [i, j].into_iter().enumerate() {
            let out = &mut beta[slot * size..(slot + 1) * size];
            let Some(p) = maps.at(s, x) else { continue };
            if let Some(b) = bk(x) {
                axpy(1.0, b, out, flops);
            }
            axpy(1.0, &c[p * size..(p + 1) * size], out, flops);
            for (q, &k) in touching.iter().enumerate() {
                // out[Q][ã] −= B̃_kx[Q] s[ã]
                gemm(
                    -1.0,
                    &orbital.bt[range(k, x)],
                    shared.s(s, q),
                    (naux, 1, n),
                    out,
                    flops,
                );
            }
        }
        let mut fock = vec![0.0; n * n];
        for a in 0..n {
            fock[a * n + a] = space.eps[a];
        }
        if let Some(g) = problem.g(s, s) {
            gemm_tn(1.0, &orbital.x, g, (1, naux, n * n), &mut fock, flops);
        }
        for (p, &k) in touching.iter().enumerate() {
            if let Some(b) = bk(k) {
                gemm_tn(
                    -1.0,
                    &c[p * size..(p + 1) * size],
                    b,
                    (n, naux, n),
                    &mut fock,
                    flops,
                );
            }
            gemm(
                -1.0,
                shared.s(s, p),
                &data.f[p * n..(p + 1) * n],
                (n, 1, n),
                &mut fock,
                flops,
            );
        }
        data.beta = beta;
        data.fock = fock;
    } else if owned_singles {
        let i = s - layout.pairs.len();
        let mut out = vec![0.0; n];
        // d_sᵀ F′_{·i}
        let row: Vec<f64> = space
            .functions
            .iter()
            .map(|&mu| ints.f_ov[i * nbf + mu])
            .collect();
        gemm_tn(1.0, &space.z, &row, (n, m, 1), &mut out, flops);
        if let Some(b) = bk(i) {
            gemm_tn(1.0, b, &orbital.x, (n, naux, 1), &mut out, flops);
        }
        // d_sᵀ F′_vv t_i
        let block = gather(&ints.fock, nbf, &space.functions, &space.functions);
        let half = product(&block, &shared.zt[i], (m, m, 1), flops);
        gemm_tn(1.0, &space.z, &half, (n, m, 1), &mut out, flops);
        for (p, &k) in touching.iter().enumerate() {
            let cp = &c[p * size..(p + 1) * size];
            if k == i {
                gemm_tn(1.0, cp, &orbital.x, (n, naux, 1), &mut out, flops);
            }
            gemm_tn(
                -1.0,
                cp,
                &orbital.bare[range(k, i)],
                (n, naux, 1),
                &mut out,
                flops,
            );
            gemm_tn(
                -1.0,
                cp,
                &orbital.y[range(k, i)],
                (n, naux, 1),
                &mut out,
                flops,
            );
            // − s_sk F̃_ki
            axpy(
                -orbital.fock[at[k] * r + at[i]],
                shared.s(s, p),
                &mut out,
                flops,
            );
        }
        data.singles = out;
    }
    data
}

/// `𝔥_kx` for the orbitals `k` of the context and the orbitals `x` of its
/// pairs: `F̃_kx` and the doubles contracted with `L`, `[x] → [position(k)]`.
fn hole_phase<C: FitContext>(
    problem: &Problem<'_, C>,
    orbital: &Orbital,
    flops: &mut Flops,
) -> BTreeMap<usize, Vec<f64>> {
    let shared = problem.shared;
    let layout = shared.layout;
    let naux = problem.naux;
    let maps = shared.maps();
    let plan = &problem.context.plan;
    let r = plan.orbitals.len();
    let mut wanted: Vec<usize> = plan
        .pairs
        .iter()
        .flat_map(|&p| [layout.pairs[p].0, layout.pairs[p].1])
        .collect();
    wanted.sort_unstable();
    wanted.dedup();
    let mut out = BTreeMap::new();
    for x in wanted {
        let mut column: Vec<f64> = plan
            .orbitals
            .iter()
            .map(|&k| orbital.fock[problem.at[k] * r + problem.at[x]])
            .collect();
        for &(l, q) in &maps.partners[x] {
            let Some((_, t)) = shared.ordered(x, l) else {
                continue;
            };
            let n = shared.space(q).n;
            let Some(bl) = problem.b(q, l) else { continue };
            let tbl = product_nt(bl, t, (naux, n, n), flops);
            for &k in &maps.touching[q] {
                if problem.at[k] == NONE {
                    continue;
                }
                let Some(bk) = problem.b(q, k) else { continue };
                let tbk = product_nt(bk, t, (naux, n, n), flops);
                column[problem.at[k]] += 2.0 * dot(bk, &tbl, flops) - dot(bl, &tbk, flops);
            }
        }
        out.insert(x, column);
    }
    out
}

/// `S t Sᵀ` for `S` `m × n` and `t` `n × n`.
fn congruence(s: &[f64], t: &[f64], m: usize, n: usize, flops: &mut Flops) -> Vec<f64> {
    let half = product(s, t, (m, n, n), flops);
    product_nt(&half, s, (m, n, m), flops)
}

/// The doubles residual of strong pair `p`, in its space.
#[allow(
    clippy::too_many_lines,
    reason = "the terms of the doubles equation, in the order of the module documentation"
)]
fn pair_phase<C: FitContext>(
    problem: &Problem<'_, C>,
    orbital: &Orbital,
    data: &SpaceData,
    hole: &BTreeMap<usize, Vec<f64>>,
    p: usize,
    flops: &mut Flops,
) -> Vec<f64> {
    let shared = problem.shared;
    let (layout, inv) = (shared.layout, shared.inv);
    let (o, naux) = (layout.o, problem.naux);
    let maps = shared.maps();
    let r = problem.context.plan.orbitals.len();
    let at = &problem.at;
    let range = |k: usize, l: usize| Orbital::range(at, r, naux, k, l);
    let (i, j) = layout.pairs[p];
    let n = shared.space(p).n;
    let size = naux * n;
    let t = &shared.amps.doubles[p];
    let mut residual = vec![0.0; n * n];

    // (ai|bj)~
    gemm_tn(
        1.0,
        &data.beta[..size],
        &data.beta[size..],
        (n, naux, n),
        &mut residual,
        flops,
    );

    // Σ_cd (ac|bd)~ t_cd: Σ_Q M^Q t M^Qᵀ, M^Q = G^Q_pp − Σ_k s_pk ⊗ b^Q_pk.
    if let Some(g) = problem.g(p, p) {
        for q in 0..naux {
            let mut mq = g[q * n * n..(q + 1) * n * n].to_vec();
            for (position, &k) in maps.touching[p].iter().enumerate() {
                if let Some(b) = problem.b(p, k) {
                    gemm(
                        -1.0,
                        shared.s(p, position),
                        &b[q * n..(q + 1) * n],
                        (n, 1, n),
                        &mut mq,
                        flops,
                    );
                }
            }
            let half = product(&mq, t, (n, n, n), flops);
            gemm_nt(1.0, &half, &mq, (n, n, n), &mut residual, flops);
        }
    }

    // t b_pl per touching l: [Q][ã], for W and nothing else.
    let tb: Vec<Option<Vec<f64>>> = (0..o)
        .map(|l| {
            problem
                .b(p, l)
                .map(|b| product_nt(b, t, (naux, n, n), flops))
        })
        .collect();

    // Hole ladder and the doubles part of 𝔉 over every ordered strong (k, l).
    let mut fancy = data.fock.clone();
    for (q, &(a, b)) in layout.pairs.iter().enumerate() {
        let Some(s) = inv.overlap(p, q) else { continue };
        let nq = shared.space(q).n;
        let orders: &[(usize, usize)] = if a == b { &[(a, b)] } else { &[(a, b), (b, a)] };
        for &(k, l) in orders {
            let Some((_, tkl)) = shared.ordered(k, l) else {
                continue;
            };
            // W_klij
            let mut w = 0.0;
            if at[k] != NONE && at[l] != NONE {
                w += dot(&orbital.bt[range(k, i)], &orbital.bt[range(l, j)], flops);
            }
            if let (Some(bpk), Some(tbl)) = (problem.b(p, k), tb[l].as_ref()) {
                w += dot(bpk, tbl, flops);
            }
            let projected = congruence(s, tkl, n, nq, flops);
            axpy(w, &projected, &mut residual, flops);
            // 𝔉 −= S t^{kl} G̃_qp, G̃[d̃][c̃] = Σ_Q 2 b_ql ⊗ b_pk − b_qk ⊗ b_pl.
            let mut gt = vec![0.0; nq * n];
            if let (Some(bql), Some(bpk)) = (problem.b(q, l), problem.b(p, k)) {
                gemm_tn(2.0, bql, bpk, (nq, naux, n), &mut gt, flops);
            }
            if let (Some(bqk), Some(bpl)) = (problem.b(q, k), problem.b(p, l)) {
                gemm_tn(-1.0, bqk, bpl, (nq, naux, n), &mut gt, flops);
            }
            let half = product(s, tkl, (n, nq, nq), flops);
            gemm(-1.0, &half, &gt, (n, nq, n), &mut fancy, flops);
        }
    }

    // P[h]: h^{ij} as it is, h^{ji} transposed; equal for a diagonal pair.
    let h = half_term(problem, orbital, data, hole, p, (i, j, t), &fancy, flops);
    axpy(1.0, &h, &mut residual, flops);
    let reverse = if i == j {
        h
    } else {
        let transposed = transpose(t, n, n);
        half_term(
            problem,
            orbital,
            data,
            hole,
            p,
            (j, i, &transposed),
            &fancy,
            flops,
        )
    };
    axpy(1.0, &transpose(&reverse, n, n), &mut residual, flops);
    residual
}

/// `d_pᵀ h^{xy} d_p` for the ordered pair `(x, y)` of strong pair `p`.
#[allow(
    clippy::too_many_arguments,
    reason = "the context's dressed quantities and the one ordered pair they are read for"
)]
#[allow(
    clippy::similar_names,
    reason = "the names follow the indices of the equations"
)]
fn half_term<C: FitContext>(
    problem: &Problem<'_, C>,
    orbital: &Orbital,
    data: &SpaceData,
    hole: &BTreeMap<usize, Vec<f64>>,
    p: usize,
    (x, y, txy): (usize, usize, &[f64]),
    fancy: &[f64],
    flops: &mut Flops,
) -> Vec<f64> {
    let shared = problem.shared;
    let (layout, inv) = (shared.layout, shared.inv);
    let naux = problem.naux;
    let maps = shared.maps();
    let r = problem.context.plan.orbitals.len();
    let at = &problem.at;
    let n = shared.space(p).n;
    let size = naux * n;
    let slot = usize::from(x != layout.pairs[p].0);
    let beta_x = &data.beta[slot * size..(slot + 1) * size];
    let column = &hole[&x];
    let btkx = |k: usize| &orbital.bt[Orbital::range(at, r, naux, k, x)];

    // Σ_c 𝔉_ac t^{xy}_cb
    let mut h = product(fancy, txy, (n, n, n), flops);

    for &(k, q) in &maps.partners[y] {
        let Some(s) = inv.overlap(p, q) else { continue };
        let Some((_, tky)) = shared.ordered(k, y) else {
            continue;
        };
        let nq = shared.space(q).n;
        let tkyt = transpose(tky, nq, nq);
        let mut u = tky.to_vec();
        for (a, b) in u.iter_mut().zip(&tkyt) {
            *a = 2.0 * *a - b;
        }
        // − 𝔥_kx S t^{ky} Sᵀ
        if at[k] != NONE {
            let projected = congruence(s, tky, n, nq, flops);
            axpy(-column[at[k]], &projected, &mut h, flops);
        }

        let Some(bqk) = problem.b(q, k) else { continue };
        // D (n × nq) and the doubles part of E.
        let mut d = product_tn(beta_x, bqk, (n, naux, nq), flops);
        let mut e = vec![0.0; n * nq];
        for &(l, rr) in &maps.partners[x] {
            let Some(spr) = inv.overlap(p, rr) else {
                continue;
            };
            let Some((_, txl)) = shared.ordered(x, l) else {
                continue;
            };
            let nr = shared.space(rr).n;
            let Some(brl) = problem.b(rr, l) else {
                continue;
            };
            // L2 = Σ_Q b_rl ⊗ b_qk, L3 = Σ_Q b_rk ⊗ b_ql (n_r × n_q).
            let l2 = product_tn(brl, bqk, (nr, naux, nq), flops);
            let l3 = match (problem.b(rr, k), problem.b(q, l)) {
                (Some(brk), Some(bql)) => Some(product_tn(brk, bql, (nr, naux, nq), flops)),
                _ => None,
            };
            let txlt = transpose(txl, nr, nr);
            let st = product(spr, txl, (n, nr, nr), flops);
            let stt = product(spr, &txlt, (n, nr, nr), flops);
            // D += ½ S t^{xl} (2 L2 − L3) − ½ S t^{xlᵀ} L2
            gemm(1.0, &st, &l2, (n, nr, nq), &mut d, flops);
            gemm(-0.5, &stt, &l2, (n, nr, nq), &mut d, flops);
            if let Some(l3) = l3 {
                gemm(-0.5, &st, &l3, (n, nr, nq), &mut d, flops);
                // E −= ½ S t^{xlᵀ} L3
                gemm(-0.5, &stt, &l3, (n, nr, nq), &mut e, flops);
            }
        }
        // E += Σ_Q B̃_kx G_pq − Σ_{k′} s_pk′ ⊗ (Σ_Q B̃_kx b_qk′)
        if at[k] != NONE {
            if let Some(g) = problem.g(p, q) {
                gemm_tn(1.0, btkx(k), g, (1, naux, n * nq), &mut e, flops);
            }
            for (position, &kk) in maps.touching[p].iter().enumerate() {
                let Some(bqkk) = problem.b(q, kk) else {
                    continue;
                };
                let v = product_tn(btkx(k), bqkk, (1, naux, nq), flops);
                gemm(-1.0, shared.s(p, position), &v, (n, 1, nq), &mut e, flops);
            }
        }
        // h += D u Sᵀ − E t Sᵀ − S t Eᵀ
        let du = product(&d, &u, (n, nq, nq), flops);
        gemm_nt(1.0, &du, s, (n, nq, n), &mut h, flops);
        let et = product(&e, tky, (n, nq, nq), flops);
        gemm_nt(-1.0, &et, s, (n, nq, n), &mut h, flops);
        let st = product(s, tky, (n, nq, nq), flops);
        gemm_nt(-1.0, &st, &e, (n, nq, n), &mut h, flops);
    }
    h
}

/// The singles residual of orbital `i`, in its space.
fn singles_phase<C: FitContext>(
    problem: &Problem<'_, C>,
    orbital: &Orbital,
    derived: &BTreeMap<usize, SpaceData>,
    i: usize,
    flops: &mut Flops,
) -> Vec<f64> {
    let shared = problem.shared;
    let (layout, inv) = (shared.layout, shared.inv);
    let naux = problem.naux;
    let maps = shared.maps();
    let r = problem.context.plan.orbitals.len();
    let at = &problem.at;
    let s = layout.singles(i);
    let n = shared.space(s).n;
    let mut out = derived[&s].singles.clone();
    for &(k, q) in &maps.partners[i] {
        let Some(overlap) = inv.overlap(s, q) else {
            continue;
        };
        let Some((_, tki)) = shared.ordered(k, i) else {
            continue;
        };
        let nq = shared.space(q).n;
        // ũᵀ = 2 t^{kiᵀ} − t^{ki}
        let mut ut = transpose(tki, nq, nq);
        for (a, b) in ut.iter_mut().zip(tki) {
            *a = 2.0 * *a - b;
        }
        // S1: S ũᵀ f′_qk
        if let (Some(position), Some(data)) = (maps.at(q, k), derived.get(&q)) {
            let f = &data.f[position * nq..(position + 1) * nq];
            let uf = product(&ut, f, (nq, nq, 1), flops);
            gemm(1.0, overlap, &uf, (n, nq, 1), &mut out, flops);
        }
        // S2: Σ_Q (G_sq − Σ_k′ s_sk′ ⊗ b_qk′) w_Q, w_Q = ũᵀ b_qk[Q]
        let Some(bqk) = problem.b(q, k) else { continue };
        let w = product_nt(bqk, &ut, (naux, nq, nq), flops);
        if let Some(g) = problem.g(s, q) {
            for qq in 0..naux {
                gemm(
                    1.0,
                    &g[qq * n * nq..(qq + 1) * n * nq],
                    &w[qq * nq..(qq + 1) * nq],
                    (n, nq, 1),
                    &mut out,
                    flops,
                );
            }
        }
        for (position, &kk) in maps.touching[s].iter().enumerate() {
            let Some(bqkk) = problem.b(q, kk) else {
                continue;
            };
            let scale = dot(bqkk, &w, flops);
            axpy(-scale, shared.s(s, position), &mut out, flops);
        }
    }
    // S3: − Σ_kl S_sq ũ^{kl} (Σ_Q B̃_ki b_ql)
    for (q, &(a, b)) in layout.pairs.iter().enumerate() {
        let Some(overlap) = inv.overlap(s, q) else {
            continue;
        };
        let nq = shared.space(q).n;
        let orders: &[(usize, usize)] = if a == b { &[(a, b)] } else { &[(a, b), (b, a)] };
        for &(k, l) in orders {
            if at[k] == NONE {
                continue;
            }
            let Some((_, tkl)) = shared.ordered(k, l) else {
                continue;
            };
            let Some(bql) = problem.b(q, l) else { continue };
            let btki = &orbital.bt[Orbital::range(at, r, naux, k, i)];
            let v = product_tn(bql, btki, (nq, naux, 1), flops);
            let mut u = tkl.to_vec();
            let tt = transpose(tkl, nq, nq);
            for (x, y) in u.iter_mut().zip(&tt) {
                *x = 2.0 * *x - y;
            }
            let uv = product(&u, &v, (nq, nq, 1), flops);
            gemm(-1.0, overlap, &uv, (n, nq, 1), &mut out, flops);
        }
    }
    out
}

/// What one context owns of the energy: its pairs' doubles shares (with
/// their singles products) and its orbitals' singles terms.
fn energy<C: FitContext>(
    problem: &Problem<'_, C>,
    orbital: &Orbital,
    flops: &mut Flops,
) -> (f64, Vec<(usize, f64)>) {
    let shared = problem.shared;
    let (ints, layout) = (shared.ints, shared.layout);
    let nbf = ints.paos;
    let naux = problem.naux;
    let maps = shared.maps();
    let plan = &problem.context.plan;
    let r = plan.orbitals.len();
    let at = &problem.at;
    let y = |k: usize, l: usize| &orbital.y[Orbital::range(at, r, naux, k, l)];
    let mut total = 0.0;
    for &i in &plan.singles {
        let space = shared.space(layout.singles(i));
        for (&mu, &z) in space.functions.iter().zip(&shared.zt[i]) {
            total += 2.0 * ints.f_ov[i * nbf + mu] * z;
        }
        flops.add(space.m());
        // Σ_j 2 y_ii·y_jj over the context's orbitals, − Σ_j y_ij·y_ji over
        // its neighbours.
        for &j in &plan.orbitals {
            total += 2.0 * dot(y(i, i), y(j, j), flops);
        }
        for &j in &maps.neighbours[i] {
            if at[j] != NONE {
                total -= dot(y(i, j), y(j, i), flops);
            }
        }
    }
    let mut shares = Vec::with_capacity(plan.pairs.len());
    for &p in &plan.pairs {
        let (i, j) = layout.pairs[p];
        let n = shared.space(p).n;
        let t = &shared.amps.doubles[p];
        let weight = if i == j { 1.0 } else { 2.0 };
        let mut share =
            weight * (2.0 * dot(y(i, i), y(j, j), flops) - dot(y(i, j), y(j, i), flops));
        if let (Some(bi), Some(bj)) = (problem.b(p, i), problem.b(p, j)) {
            let k = product_tn(bi, bj, (n, naux, n), flops);
            let mut acc = 0.0;
            for a in 0..n {
                for b in 0..n {
                    acc += (2.0 * k[a * n + b] - k[b * n + a]) * t[a * n + b];
                }
            }
            flops.add(2 * n * n);
            share += weight * acc;
            total += weight * acc;
        }
        shares.push((p, share));
    }
    (total, shares)
}

/// What one context's evaluation returns.
struct Owned {
    doubles: Vec<(usize, Vec<f64>)>,
    singles: Vec<(usize, Vec<f64>)>,
    energy: f64,
    shares: Vec<(usize, f64)>,
    flops: Flops,
}

fn evaluate_context<C: FitContext>(shared: &Shared<'_, C>, context: &Context<C>) -> Owned {
    let mut flops = Flops::default();
    let o = shared.layout.o;
    let mut at = vec![NONE; o];
    for (position, &k) in context.plan.orbitals.iter().enumerate() {
        at[k] = position;
    }
    let problem = Problem {
        shared,
        context,
        naux: context.fit.naux(),
        at,
    };
    let orbital = orbital_phase(&problem, &mut flops);
    let mut derived = BTreeMap::new();
    for &s in &context.plan.derived {
        derived.insert(s, space_phase(&problem, &orbital, s, &mut flops));
    }
    let hole = hole_phase(&problem, &orbital, &mut flops);
    let doubles = context
        .plan
        .pairs
        .iter()
        .map(|&p| {
            (
                p,
                pair_phase(&problem, &orbital, &derived[&p], &hole, p, &mut flops),
            )
        })
        .collect();
    let singles = context
        .plan
        .singles
        .iter()
        .map(|&i| {
            (
                i,
                singles_phase(&problem, &orbital, &derived, i, &mut flops),
            )
        })
        .collect();
    let (energy, shares) = energy(&problem, &orbital, &mut flops);
    Owned {
        doubles,
        singles,
        energy,
        shares,
        flops,
    }
}

/// Evaluate the projected equations at `amps`.
///
/// # Errors
/// Propagates cancellation.
pub(super) fn evaluate<C: FitContext>(
    ctx: &Ctx,
    ints: &Integrals,
    layout: &Layout,
    inv: &Invariants<C>,
    amps: &Amplitudes,
) -> Result<Evaluation> {
    ctx.check_cancelled()?;
    let o = layout.o;
    let nbf = ints.paos;
    let mut flops = Flops::default();
    let transposed = (0..layout.pairs.len())
        .map(|p| {
            let n = layout.spaces[p].n;
            transpose(&amps.doubles[p], n, n)
        })
        .collect();
    let zt: Vec<Vec<f64>> = (0..o)
        .map(|k| {
            let s = &layout.spaces[layout.singles(k)];
            product(&s.z, &amps.singles[k], (s.m(), s.n, 1), &mut flops)
        })
        .collect();
    // d_σᵀ t_k for every space and touching orbital: no fit enters.
    let overlaps: Vec<(Vec<f64>, Flops)> = layout
        .spaces
        .par_iter()
        .enumerate()
        .map(|(s, space)| {
            let mut local = Flops::default();
            let mut out = Vec::with_capacity(inv.maps.touching[s].len() * space.n);
            for &k in &inv.maps.touching[s] {
                let other = &layout.spaces[layout.singles(k)];
                let block = gather(&ints.metric, nbf, &space.functions, &other.functions);
                let half = product(&block, &zt[k], (space.m(), other.m(), 1), &mut local);
                out.extend(product_tn(
                    &space.z,
                    &half,
                    (space.n, space.m(), 1),
                    &mut local,
                ));
            }
            (out, local)
        })
        .collect();
    let mut s = Vec::with_capacity(overlaps.len());
    for (row, work) in overlaps {
        s.push(row);
        flops.merge(work);
    }
    let shared = Shared {
        ints,
        layout,
        inv,
        amps,
        transposed,
        zt,
        s,
    };
    ctx.check_cancelled()?;
    let owned: Vec<Owned> = inv
        .contexts
        .par_iter()
        .map(|context| evaluate_context(&shared, context))
        .collect();
    let mut doubles = vec![Vec::new(); layout.pairs.len()];
    let mut singles = vec![Vec::new(); o];
    let mut pair_energies = vec![0.0; layout.pairs.len()];
    let mut energy = 0.0;
    for part in owned {
        for (p, r) in part.doubles {
            doubles[p] = r;
        }
        for (i, r) in part.singles {
            singles[i] = r;
        }
        for (p, e) in part.shares {
            pair_energies[p] = e;
        }
        energy += part.energy;
        flops.merge(part.flops);
    }
    Ok(Evaluation {
        singles,
        doubles,
        energy,
        pair_energies,
        flops,
    })
}

/// Converged amplitudes and what solving them took.
pub(super) struct Solution {
    pub(super) amplitudes: Amplitudes,
    pub(super) energy: f64,
    pub(super) pair_energies: Vec<f64>,
    pub(super) history: Vec<Iteration>,
    /// Multiply-adds of the last evaluation.
    pub(super) per_evaluation: Flops,
    /// Multiply-adds of every evaluation.
    pub(super) total: Flops,
}

/// Solve the projected equations from `guess` (doubles) and the first-order
/// singles `f_ia / (f_ii − ε)`.
///
/// # Errors
/// Returns [`qemicore_common::QError::Numeric`] when the equations diverge or
/// do not converge (the message carries the history), and
/// [`qemicore_common::QError::Cancelled`] on cancellation.
pub(super) fn solve<C: FitContext>(
    ctx: &Ctx,
    ints: &Integrals,
    layout: &Layout,
    inv: &Invariants<C>,
    guess: Vec<Vec<f64>>,
    convergence: Convergence,
) -> Result<Solution> {
    let (o, nbf) = (layout.o, ints.paos);
    let singles: Vec<Vec<f64>> = (0..o)
        .map(|i| {
            let space = &layout.spaces[layout.singles(i)];
            let row: Vec<f64> = space
                .functions
                .iter()
                .map(|&mu| ints.f_ov[i * nbf + mu])
                .collect();
            let mut scratch = Flops::default();
            let mut t = product_tn(&space.z, &row, (space.n, space.m(), 1), &mut scratch);
            for (x, e) in t.iter_mut().zip(&space.eps) {
                *x /= ints.eo[i] - e;
            }
            t
        })
        .collect();
    let mut amps = Amplitudes {
        singles,
        doubles: guess,
    };
    let mut diis = Diis::new(convergence.diis_space);
    let mut history: Vec<Iteration> = Vec::new();
    let mut previous = 0.0;
    let mut total = Flops::default();
    for iteration in 0..=convergence.max_iterations {
        let evaluation = evaluate(ctx, ints, layout, inv, &amps)?;
        total.merge(evaluation.flops);
        let mut squared = 0.0;
        let mut step = Vec::new();
        for (i, r) in evaluation.singles.iter().enumerate() {
            let space = &layout.spaces[layout.singles(i)];
            for (x, e) in r.iter().zip(&space.eps) {
                squared += x * x;
                step.push(x / (ints.eo[i] - e));
            }
        }
        for (p, r) in evaluation.doubles.iter().enumerate() {
            let (i, j) = layout.pairs[p];
            let space = &layout.spaces[p];
            let n = space.n;
            let weight = if i == j { 1.0 } else { 2.0 };
            for (ab, x) in r.iter().enumerate() {
                squared += weight * x * x;
                step.push(x / (ints.eo[i] + ints.eo[j] - space.eps[ab / n] - space.eps[ab % n]));
            }
        }
        let record = Iteration {
            iteration,
            correlation: evaluation.energy,
            energy_change: evaluation.energy - previous,
            residual_norm: squared.sqrt(),
        };
        super::super::check_finite(ctx, "domain PNO-LCCSD", record)?;
        history.push(record);
        ctx.progress(Some(u64::from(iteration)), Some(evaluation.energy), None);
        if convergence.met(record) {
            return Ok(Solution {
                amplitudes: amps,
                energy: evaluation.energy,
                pair_energies: evaluation.pair_energies,
                history,
                per_evaluation: evaluation.flops,
                total,
            });
        }
        if iteration == convergence.max_iterations {
            break;
        }
        previous = evaluation.energy;
        let vector: Vec<f64> = amps
            .singles
            .iter()
            .chain(&amps.doubles)
            .flatten()
            .zip(&step)
            .map(|(t, s)| t + s)
            .collect();
        let next = diis.extrapolate(vector, step);
        let mut offset = 0;
        for t in amps.singles.iter_mut().chain(&mut amps.doubles) {
            let len = t.len();
            t.copy_from_slice(&next[offset..offset + len]);
            offset += len;
        }
    }
    Err(super::super::not_converged(
        ctx,
        "domain PNO-LCCSD",
        convergence,
        &history,
    ))
}

#[cfg(test)]
mod tests {
    use super::super::super::super::ccsd::{Combined, Virtuals, amplitude_equations};
    use super::super::super::super::factorized::{
        self as factorised, Factors, MeanField, Origin, Reference,
    };
    use super::super::super::super::system;
    use super::super::super::super::tensor::Tensor;
    use super::super::fit::{GlobalFit, LocalFit};
    use super::super::integrals;
    use super::*;
    use qemicore_tensor::dense::Matrix;
    use qemicore_tensor::linalg;

    fn noise(seed: f64, n: usize) -> f64 {
        (seed * 12.9898 + n as f64 * 78.233).sin() * 0.5
    }

    /// A random symmetric factorised Hamiltonian over an orthonormal basis
    /// that is its own set of orbitals (`S = C = 1`), the mean field built
    /// from the factors so that `f_ov` and the off-diagonal Fock blocks are
    /// non-zero.
    struct Synthetic {
        o: usize,
        v: usize,
        core: Matrix<f64>,
        identity: Matrix<f64>,
        factors: Vec<f64>,
        naux: usize,
    }

    impl Synthetic {
        fn new(o: usize, v: usize, naux: usize) -> Self {
            let nbf = o + v;
            let mut core = Matrix::zeros(nbf, nbf);
            for p in 0..nbf {
                for q in 0..=p {
                    let mut value = 0.05 * noise(1.0, p * nbf + q);
                    if p == q {
                        value += if p < o { -3.0 } else { 2.0 + 0.3 * p as f64 };
                    }
                    core.set(p, q, value);
                    core.set(q, p, value);
                }
            }
            let mut factors = vec![0.0; naux * nbf * nbf];
            for q in 0..naux {
                for p in 0..nbf {
                    for r in 0..=p {
                        let value = 0.15 * noise(2.0 + q as f64, p * nbf + r);
                        factors[q * nbf * nbf + p * nbf + r] = value;
                        factors[q * nbf * nbf + r * nbf + p] = value;
                    }
                }
            }
            let mut identity = Matrix::zeros(nbf, nbf);
            for p in 0..nbf {
                identity.set(p, p, 1.0);
            }
            Self {
                o,
                v,
                core,
                identity,
                factors,
                naux,
            }
        }

        fn reference(&self) -> Reference<'_> {
            Reference {
                core_hamiltonian: &self.core,
                overlap: &self.identity,
                factors: Factors {
                    nbf: self.o + self.v,
                    vectors: self.naux,
                    data: &self.factors,
                    origin: Origin::DensityFitting {
                        auxiliary: "synthetic",
                        offered: self.naux,
                        n_atoms: 1,
                    },
                },
                mean_field: MeanField::Factors,
                coefficients: &self.identity,
                alpha: self.o,
                beta: self.o,
            }
        }
    }

    /// A semicanonical space of `n` random directions in the virtual space,
    /// on the PAOs of the virtual basis functions.
    fn space(ctx: &Ctx, ints: &Integrals, n: usize, seed: f64) -> Space {
        let (o, v, nbf) = (ints.o, ints.v, ints.paos);
        let functions: Vec<usize> = (o..nbf).collect();
        // Random v × n, orthonormalised by Gram–Schmidt (the metric is the
        // identity on these PAOs).
        let mut z = vec![0.0; v * n];
        for c in 0..n {
            for a in 0..v {
                z[a * n + c] = noise(seed + c as f64, a) + if a == c { 1.0 } else { 0.0 };
            }
            for prior in 0..c {
                let overlap: f64 = (0..v).map(|a| z[a * n + c] * z[a * n + prior]).sum();
                for a in 0..v {
                    z[a * n + c] -= overlap * z[a * n + prior];
                }
            }
            let norm: f64 = (0..v).map(|a| z[a * n + c].powi(2)).sum::<f64>().sqrt();
            for a in 0..v {
                z[a * n + c] /= norm;
            }
        }
        let mut flops = Flops::default();
        let block = gather(&ints.fock, nbf, &functions, &functions);
        let fock = sandwich(&z, &block, &z, (v, n), (v, n), &mut flops);
        let (eps, w) =
            linalg::eigh(ctx, &Matrix::from_col_major(n, n, fock).expect("matrix")).expect("eigh");
        let mut rotated = vec![0.0; v * n];
        for a in 0..v {
            for q in 0..n {
                for p in 0..n {
                    rotated[a * n + q] += z[a * n + p] * w.get(p, q);
                }
            }
        }
        Space {
            functions,
            z: rotated,
            n,
            eps,
            atoms: vec![0],
        }
    }

    /// The residual in pair spaces is the canonical residual projected, for
    /// amplitudes in truncated random spaces, singles and doubles both non-
    /// zero, a non-zero `f_ov` and off-diagonal occupied and virtual Fock
    /// blocks: the identity the whole method rests on, against the canonical
    /// module's `amplitude_equations`, which shares no code with it.
    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one setup, one evaluation each way and the comparison of every block"
    )]
    fn the_pair_space_residual_is_the_canonical_residual_projected() {
        let ctx = Ctx::new();
        let (o, v) = (3, 5);
        let synthetic = Synthetic::new(o, v, 12);
        let reference = synthetic.reference();
        let shape = factorised::shape(&reference, None).expect("shape");
        let (sys, factored) =
            factorised::prepare_ccsd(&ctx, &reference, shape).expect("canonical system");
        let mut rotation = vec![0.0; o * o];
        for k in 0..o {
            rotation[k * o + k] = 1.0;
        }
        let mut flops = Flops::default();
        let (ints, global) =
            integrals::prepare_factored(&ctx, &reference, &shape, &rotation, &mut flops)
                .expect("integrals");
        assert!(ints.brillouin > 1e-3, "the test needs a non-zero f_ov");

        let mut pairs = Vec::new();
        let mut spaces = Vec::new();
        for i in 0..o {
            for j in i..o {
                pairs.push((i, j));
                spaces.push(space(
                    &ctx,
                    &ints,
                    3 + (i + j) % 2,
                    0.3 * (i * o + j) as f64,
                ));
            }
        }
        for i in 0..o {
            spaces.push(space(&ctx, &ints, 4, 7.0 + i as f64));
        }
        let layout = Layout::new(o, pairs.clone(), spaces, vec![vec![0]; o]);
        let amps = Amplitudes {
            singles: (0..o)
                .map(|i| (0..4).map(|a| 0.05 * noise(20.0 + i as f64, a)).collect())
                .collect(),
            doubles: pairs
                .iter()
                .enumerate()
                .map(|(p, &(i, j))| {
                    let n = layout.spaces[p].n;
                    let mut t: Vec<f64> = (0..n * n)
                        .map(|ab| 0.04 * noise(30.0 + p as f64, ab))
                        .collect();
                    if i == j {
                        let tt = transpose(&t, n, n);
                        for (a, b) in t.iter_mut().zip(&tt) {
                            *a = 0.5 * (*a + b);
                        }
                    }
                    t
                })
                .collect(),
        };
        let global_fit = GlobalFit {
            factors: &global,
            o,
            nbf: o + v,
        };
        // The synthetic factors as raw three-centre integrals over a unit
        // metric: a local fit over every function is the same set of factors.
        let nbf = o + v;
        let naux = synthetic.naux;
        let mut raw = vec![0.0; nbf * nbf * naux];
        for q in 0..naux {
            for pair in 0..nbf * nbf {
                raw[pair * naux + q] = synthetic.factors[q * nbf * nbf + pair];
            }
        }
        let mut unit = Matrix::zeros(naux, naux);
        for q in 0..naux {
            unit.set(q, q, 1.0);
        }
        let (aux_atoms, ao_atoms) = (vec![0; naux], vec![0; nbf]);
        let local_fit = LocalFit {
            three: &raw,
            metric: &unit,
            auxiliary_atoms: &aux_atoms,
            atom_of_function: &ao_atoms,
            ints: &ints,
        };
        let mut evaluations = Vec::new();
        for local in [false, true] {
            let maps = Maps::new(&layout);
            let plans = plans(&layout, &maps, local);
            let inv = Invariants::new(&ctx, &ints, &layout, maps, plans, &global_fit)
                .expect("invariants");
            evaluations.push(evaluate(&ctx, &ints, &layout, &inv, &amps).expect("evaluate"));
        }
        let maps = Maps::new(&layout);
        let plans = plans(&layout, &maps, true);
        let inv =
            Invariants::new(&ctx, &ints, &layout, maps, plans, &local_fit).expect("invariants");
        evaluations.push(evaluate(&ctx, &ints, &layout, &inv, &amps).expect("evaluate"));

        // The amplitudes in the canonical virtual basis: d = X·Z, and X is
        // the identity on the virtual basis functions here.
        let d = |s: usize| &layout.spaces[s].z;
        let mut t1 = vec![0.0; o * v];
        for i in 0..o {
            let s = &layout.spaces[layout.singles(i)];
            for a in 0..v {
                for p in 0..s.n {
                    t1[i * v + a] += s.z[a * s.n + p] * amps.singles[i][p];
                }
            }
        }
        let mut t2 = vec![0.0; o * o * v * v];
        let mut scratch = Flops::default();
        for (p, &(i, j)) in pairs.iter().enumerate() {
            let n = layout.spaces[p].n;
            let half = product(d(p), &amps.doubles[p], (v, n, n), &mut scratch);
            let block = product_nt(&half, d(p), (v, n, v), &mut scratch);
            for a in 0..v {
                for b in 0..v {
                    t2[((i * o + j) * v + a) * v + b] = block[a * v + b];
                    t2[((j * o + i) * v + b) * v + a] = block[a * v + b];
                }
            }
        }
        let virtuals = Virtuals::Factored(&factored);
        let combined = Combined::new(&sys, virtuals).expect("combined");
        let (r1, r2) = amplitude_equations(
            &ctx,
            &sys,
            &combined,
            virtuals,
            &Tensor::from_data(&[o, v], t1.clone()).expect("t1"),
            &Tensor::from_data(&[o, o, v, v], t2.clone()).expect("t2"),
        )
        .expect("canonical residual");
        let energy = system::correlation_energy(&sys, &t1, &t2);
        for (variant, here) in [
            "one global context",
            "global factors in per-residual contexts",
            "domain-local fit, every function",
        ]
        .iter()
        .zip(&evaluations)
        {
            assert!(
                (here.energy - energy).abs() < 1e-12,
                "{} {energy}",
                here.energy
            );

            let mut worst = 0.0_f64;
            for i in 0..o {
                let s = &layout.spaces[layout.singles(i)];
                let full: Vec<f64> = (0..v)
                    .map(|a| r1.data()[i * v + a] - (sys.eo[i] - sys.ev[a]) * t1[i * v + a])
                    .collect();
                let want = product_tn(&s.z, &full, (s.n, v, 1), &mut scratch);
                for (x, y) in here.singles[i].iter().zip(&want) {
                    worst = worst.max((x - y).abs());
                }
            }
            let singles_worst = worst;
            for (p, &(i, j)) in pairs.iter().enumerate() {
                let n = layout.spaces[p].n;
                let full: Vec<f64> = (0..v * v)
                    .map(|ab| {
                        let (a, b) = (ab / v, ab % v);
                        let at = ((i * o + j) * v + a) * v + b;
                        r2.data()[at] - (sys.eo[i] + sys.eo[j] - sys.ev[a] - sys.ev[b]) * t2[at]
                    })
                    .collect();
                let half = product(&full, d(p), (v, v, n), &mut scratch);
                let want = product_tn(d(p), &half, (n, v, n), &mut scratch);
                for (x, y) in here.doubles[p].iter().zip(&want) {
                    worst = worst.max((x - y).abs());
                }
            }
            println!("{variant}: largest difference: singles {singles_worst:.2e}, all {worst:.2e}");
            assert!(worst < 1e-12, "{variant}: {worst:e}");
        }
    }
}

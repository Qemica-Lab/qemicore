//! `(T0)` and `(T1)` in triple natural orbitals built in the union of the
//! pair domains.
//!
//! For each occupied triple `ijk` whose three pairs are all strong:
//!
//! 1. The *triple domain* is the union of the three pair domains' atoms
//!    (equivalently of `[i]`, `[j]`, `[k]`), and its PAOs are given an
//!    orthonormal semicanonical basis as any domain is.
//! 2. Each pair's first-order density, kept from the pair's construction in
//!    its own domain basis, is carried into the triple basis by the overlap of
//!    the two bases — exact, because a pair domain lies inside the triple
//!    domain — and the three are averaged, `D^{ijk} = (D^{ij} + D^{ik} +
//!    D^{jk}) / 3`.
//! 3. The natural orbitals of `D^{ijk}` with occupation at least `T_CutTNO`
//!    are the triple's space, made semicanonical.
//! 4. The integrals the closed-shell `(T)` expression reads — `(pa|bd)`,
//!    `(pa|ql)`, `(pa|qb)` — are formed in a fitting context of the triple's
//!    own, and the amplitudes are projected into the space through overlaps;
//!    the occupied index `l` of the `(pa|ql) t_{lr}` term runs only over the
//!    orbitals forming a strong pair with `r`, the others having no
//!    amplitudes. The energy is the shared per-triple kernel
//!    (`super::super::triples::Local`) with the
//!    denominator `f_ii + f_jj + f_kk − ε_a − ε_b − ε_c`.
//!
//! [`semicanonical`] neglects the occupied Fock coupling between triples:
//! with canonical occupied orbitals, complete
//! domains and a zero `T_CutTNO` the result is canonical `(T)`, which is
//! tested. [`iterative`] keeps the terms `W` and `V` of every triple and
//! solves the coupling (`super::super::triples::iterative`), carrying another
//! triple's amplitudes into a triple's space by the overlap `Z_τᵀ S̄ Z_σ` of
//! the two spaces' PAO coefficients: with complete domains and a zero
//! `T_CutTNO` the result is canonical `(T)` in localised orbitals too, which
//! is tested. Each triple's cost is set by its space and its fitting context,
//! not by the molecule; `(T1)` adds per iterate a sum over coupled triples
//! of `O(n⁴)` products.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use rayon::prelude::*;

use super::super::spaces;
use super::super::triples::iterative::{self, Fixed, Iterated, Tolerances};
use super::super::triples::{Local, strong_triples};
use super::fit::{Fit, FitContext};
use super::integrals::Integrals;
use super::linear::{Flops, gather, product, product_nt, product_tn, sandwich};
use super::paos::{self, DomainBasis};
use super::residual::{Amplitudes, Layout, Space};

/// What the domain `(T0)` evaluation produced.
pub(super) struct DomainTriples {
    pub(super) correction: f64,
    pub(super) evaluated: usize,
    pub(super) skipped: usize,
    pub(super) smallest_space: usize,
    pub(super) largest_space: usize,
    pub(super) mean_space: f64,
    pub(super) flops: Flops,
}

/// What each strong pair contributes to the triples: its domain basis and
/// its first-order density in that basis.
pub(super) struct PairDensity {
    pub(super) basis: DomainBasis,
    pub(super) density: Vec<f64>,
}

/// Everything the evaluation reads.
pub(super) struct Input<'a> {
    pub(super) ints: &'a Integrals,
    pub(super) layout: &'a Layout,
    pub(super) amplitudes: &'a Amplitudes,
    /// Per strong pair, in layout order.
    pub(super) densities: &'a [PairDensity],
    pub(super) atom_of_function: &'a [usize],
    pub(super) atom_count: usize,
    pub(super) cut_orthogonal: f64,
    pub(super) cut_tno: f64,
}

/// `Z_aᵀ S̄ Z_b`.
fn overlap(ints: &Integrals, a: &Space, b: &Space, flops: &mut Flops) -> Vec<f64> {
    let block = gather(&ints.metric, ints.paos, &a.functions, &b.functions);
    sandwich(&a.z, &block, &b.z, (a.m(), a.n), (b.m(), b.n), flops)
}

/// `S t Sᵀ`.
fn project(s: &[f64], t: &[f64], (m, n): (usize, usize), flops: &mut Flops) -> Vec<f64> {
    let half = product(s, t, (m, n, n), flops);
    product_nt(&half, s, (m, n, m), flops)
}

/// The space of one triple.
fn triple_space(
    ctx: &Ctx,
    input: &Input<'_>,
    pairs: [usize; 3],
    flops: &mut Flops,
) -> Result<Space> {
    let ints = input.ints;
    let mut atoms = Vec::new();
    for &p in &pairs {
        atoms = paos::union(&atoms, &input.densities[p].basis.atoms);
    }
    let complete = atoms.len() == input.atom_count;
    let basis = paos::domain_basis(
        ctx,
        ints,
        input.atom_of_function,
        atoms,
        complete,
        input.cut_orthogonal,
        flops,
    )?;
    let r = basis.rank;
    let mut density = vec![0.0; r * r];
    let triple = Space {
        functions: basis.functions.clone(),
        z: basis.y.clone(),
        n: r,
        eps: basis.eps.clone(),
        atoms: basis.atoms.clone(),
    };
    for &p in &pairs {
        let pair = &input.densities[p];
        let own = Space {
            functions: pair.basis.functions.clone(),
            z: pair.basis.y.clone(),
            n: pair.basis.rank,
            eps: pair.basis.eps.clone(),
            atoms: pair.basis.atoms.clone(),
        };
        let w = overlap(ints, &triple, &own, flops);
        let carried = project(&w, &pair.density, (r, own.n), flops);
        for (acc, x) in density.iter_mut().zip(&carried) {
            *acc += x / 3.0;
        }
    }
    let natural = spaces::natural(ctx, &density, &basis.eps, input.cut_tno)?;
    flops.add(r * r * r);
    let z = product(
        &basis.y,
        &natural.d,
        (basis.functions.len(), r, natural.n),
        flops,
    );
    Ok(Space {
        functions: basis.functions,
        z,
        n: natural.n,
        eps: natural.eps,
        atoms: basis.atoms,
    })
}

/// The space of triple `ijk`, whose three pairs must be strong.
fn space_of(
    ctx: &Ctx,
    input: &Input<'_>,
    [i, j, k]: [usize; 3],
    flops: &mut Flops,
) -> Result<Space> {
    let layout = input.layout;
    let pair = |a: usize, b: usize| layout.pair(a, b);
    let (Some(pij), Some(pik), Some(pjk)) = (pair(i, j), pair(i, k), pair(j, k)) else {
        return Err(QError::Internal {
            location: "corr/cc/pno/domain/triples".into(),
            message: format!("triple ({i}, {j}, {k}) evaluated without its three strong pairs"),
        });
    };
    triple_space(ctx, input, [pij, pik, pjk], flops)
}

/// One triple's energy, with the orderings it stands for.
fn triple_energy<F: Fit>(
    ctx: &Ctx,
    input: &Input<'_>,
    fit: &F,
    [i, j, k]: [usize; 3],
    flops: &mut Flops,
) -> Result<(f64, usize)> {
    let space = space_of(ctx, input, [i, j, k], flops)?;
    let local = triple_local(ctx, input, fit, [i, j, k], &space, flops)?;
    let energy = local.energy(
        input.ints.eo[i] + input.ints.eo[j] + input.ints.eo[k],
        &space.eps,
    );
    let (n, lo) = (space.n, local.o);
    flops.add(6 * n * n * n * (n + lo) + 3 * n * n * n);
    let orderings = if i == j || j == k { 3.0 } else { 6.0 };
    Ok((orderings * energy, n))
}

/// Everything the `(T)` expression reads for triple `ijk` in its `space`.
fn triple_local<F: Fit>(
    ctx: &Ctx,
    input: &Input<'_>,
    fit: &F,
    [i, j, k]: [usize; 3],
    space: &Space,
    flops: &mut Flops,
) -> Result<Local> {
    let (ints, layout) = (input.ints, input.layout);
    let o = layout.o;
    let pair = |a: usize, b: usize| layout.pair(a, b);
    let n = space.n;
    let slots = [i, j, k];
    let mut others: Vec<usize> = Vec::new();
    for &r in &slots {
        others.extend((0..o).filter(|&l| pair(l, r).is_some()));
    }
    others.sort_unstable();
    others.dedup();
    let mut atoms = space.atoms.clone();
    for &l in &others {
        atoms = paos::union(&atoms, &layout.orbital_atoms[l]);
    }
    let mut orbitals = others.clone();
    orbitals.extend(slots);
    orbitals.sort_unstable();
    orbitals.dedup();
    let context = fit.context(ctx, &atoms, &orbitals, flops)?;
    let naux = context.naux();
    let g = context.space_space(space, space, flops);
    let b: Vec<Vec<f64>> = slots
        .iter()
        .map(|&p| context.occ_space(p, space, flops))
        .collect();
    // An ordered pair's amplitudes projected into the triple's space.
    let projected = |a: usize, c: usize, flops: &mut Flops| -> Vec<f64> {
        let Some(q) = pair(a, c) else {
            return vec![0.0; n * n];
        };
        let other = &layout.spaces[q];
        let s = overlap(ints, space, other, flops);
        let t = if a <= c {
            input.amplitudes.doubles[q].clone()
        } else {
            super::linear::transpose(&input.amplitudes.doubles[q], other.n, other.n)
        };
        project(&s, &t, (n, other.n), flops)
    };
    let lo = others.len();
    let mut local = Local {
        n,
        o: lo,
        particle: Vec::with_capacity(3),
        hole: Vec::with_capacity(9),
        inner: Vec::with_capacity(9),
        outer: Vec::with_capacity(3),
        exchange: Vec::with_capacity(9),
        singles: Vec::with_capacity(3),
    };
    for (slot, &p) in slots.iter().enumerate() {
        // (pa|bd) = Σ_Q b_p[Q][a] G[Q][b][d]
        local
            .particle
            .push(product_tn(&b[slot], &g, (n, naux, n * n), flops));
        let singles = &layout.spaces[layout.singles(p)];
        let s = overlap(ints, space, singles, flops);
        local.singles.push(product(
            &s,
            &input.amplitudes.singles[p],
            (n, singles.n, 1),
            flops,
        ));
        let mut outer = Vec::with_capacity(lo * n * n);
        for &l in &others {
            outer.extend(projected(l, p, flops));
        }
        local.outer.push(outer);
        for (other, &q) in slots.iter().enumerate() {
            local.inner.push(projected(p, q, flops));
            local
                .exchange
                .push(product_tn(&b[slot], &b[other], (n, naux, n), flops));
            let mut factors = Vec::with_capacity(naux * lo);
            for &l in &others {
                factors.extend(context.occ_occ(q, l, flops));
            }
            // (pa|ql) = Σ_Q b_p[Q][a] B_ql[Q]: [a][l]
            let lq = super::linear::transpose(&factors, lo, naux);
            local
                .hole
                .push(product_tn(&b[slot], &lq, (n, naux, lo), flops));
        }
    }
    Ok(local)
}

/// `(T0)` over every triple whose three pairs are strong.
///
/// # Errors
/// Returns [`QError::Numeric`] for a non-finite result; propagates the
/// eigensolver's and the fits' failures and cancellation.
pub(super) fn semicanonical<F: Fit>(
    ctx: &Ctx,
    input: &Input<'_>,
    fit: &F,
) -> Result<DomainTriples> {
    let layout = input.layout;
    let (list, skipped) = strong_triples(layout.o, |i, j| layout.pair(i, j).is_some());
    let evaluated = list
        .par_iter()
        .map(|&triple| -> Result<(f64, usize, Flops)> {
            ctx.check_cancelled()?;
            let mut flops = Flops::default();
            let (energy, n) = triple_energy(ctx, input, fit, triple, &mut flops)?;
            Ok((energy, n, flops))
        })
        .collect::<Result<Vec<_>>>()?;
    let (mut correction, mut total) = (0.0, 0_usize);
    let (mut smallest, mut largest) = (usize::MAX, 0_usize);
    let mut flops = Flops::default();
    for (energy, n, work) in &evaluated {
        correction += energy;
        total += n;
        smallest = smallest.min(*n);
        largest = largest.max(*n);
        flops.merge(*work);
    }
    if !correction.is_finite() {
        return Err(QError::Numeric {
            operation: "pno/domain/(T0)".into(),
            message: "the triples correction is not finite".into(),
        });
    }
    Ok(DomainTriples {
        correction,
        evaluated: list.len(),
        skipped,
        smallest_space: if list.is_empty() { 0 } else { smallest },
        largest_space: largest,
        mean_space: if list.is_empty() {
            0.0
        } else {
            total as f64 / list.len() as f64
        },
        flops,
    })
}

/// `(T1)` over every triple whose three pairs are strong: the spaces and
/// terms of [`semicanonical`], the occupied Fock coupling between triples
/// solved by [`iterative::solve`], each coupling carried between the two
/// triples' spaces by their overlap in the PAO metric. Everything the
/// iteration holds is admitted against the budget above the `held` bytes.
///
/// # Errors
/// As [`semicanonical`], plus everything [`iterative::admit`] and
/// [`iterative::solve`] refuse.
pub(super) fn iterative<F: Fit>(
    ctx: &Ctx,
    input: &Input<'_>,
    fit: &F,
    tolerances: Tolerances,
    held: u64,
) -> Result<(DomainTriples, Iterated)> {
    let (ints, layout) = (input.ints, input.layout);
    let o = layout.o;
    let (list, skipped) = strong_triples(o, |i, j| layout.pair(i, j).is_some());
    let built = list
        .par_iter()
        .map(|&triple| -> Result<(Space, Flops)> {
            ctx.check_cancelled()?;
            let mut flops = Flops::default();
            let space = space_of(ctx, input, triple, &mut flops)?;
            Ok((space, flops))
        })
        .collect::<Result<Vec<_>>>()?;
    let dims: Vec<usize> = built.iter().map(|(space, _)| space.n).collect();
    let mut neighbours = iterative::neighbours(&list, &ints.f_oo, o);
    let threads = rayon::current_num_threads();
    let elements = iterative::fixed_elements(&dims, &neighbours)
        .zip(iterative::iteration_elements(
            &dims,
            tolerances.diis_space,
            threads,
        ))
        .and_then(|(a, b)| a.checked_add(b));
    let _held = iterative::admit(ctx, elements, held)?;
    let fixed = list
        .par_iter()
        .zip(&built)
        .zip(neighbours.par_iter_mut())
        .map(
            |((&slots, (space, _)), coupled)| -> Result<(Fixed, Flops)> {
                ctx.check_cancelled()?;
                let mut flops = Flops::default();
                let local = triple_local(ctx, input, fit, slots, space, &mut flops)?;
                for neighbour in coupled.iter_mut() {
                    neighbour.overlap = overlap(ints, space, &built[neighbour.sigma].0, &mut flops);
                }
                let n = space.n;
                flops.add(6 * n * n * n * (n + local.o) + 3 * n * n * n);
                let fixed = Fixed {
                    slots,
                    n,
                    connected: local.connected_sum(),
                    disconnected: local.disconnected(),
                    eps: space.eps.clone(),
                };
                Ok((fixed, flops))
            },
        )
        .collect::<Result<Vec<_>>>()?;
    let mut flops = Flops::default();
    for (_, work) in &built {
        flops.merge(*work);
    }
    let fixed: Vec<Fixed> = fixed
        .into_iter()
        .map(|(x, work)| {
            flops.merge(work);
            x
        })
        .collect();
    drop(built);
    let iterated = iterative::solve(ctx, &fixed, &neighbours, &ints.f_oo, o, tolerances)?;
    flops.add(usize::try_from(iterated.work).unwrap_or(usize::MAX));
    let (mut smallest, mut largest, mut total) = (usize::MAX, 0_usize, 0_usize);
    for &n in &dims {
        smallest = smallest.min(n);
        largest = largest.max(n);
        total += n;
    }
    Ok((
        DomainTriples {
            correction: iterated.correction,
            evaluated: list.len(),
            skipped,
            smallest_space: if list.is_empty() { 0 } else { smallest },
            largest_space: largest,
            mean_space: if list.is_empty() {
                0.0
            } else {
                total as f64 / list.len() as f64
            },
            flops,
        },
        iterated,
    ))
}

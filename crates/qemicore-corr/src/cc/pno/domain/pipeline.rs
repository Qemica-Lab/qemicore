//! The calculation once the reference is prepared: domains, screening, pair
//! construction, the two local MP2 solutions, the natural orbitals, the
//! projected CCSD equations, the triples and the account, for either fit.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::Budget;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::workspace::Reservation;
use rayon::prelude::*;

use super::super::super::ccsd::{CcsdResult, Iteration};
use super::super::super::factorized::{self as factorised, Factorization, Reference};
use super::super::super::system::{self, Shape};
use super::super::{LocalizationReport, Triples, TriplesReport, spaces};
use super::differential::{self, DomainCriterion, Selection};
use super::fit::{Fit, FitContext};
use super::integrals::{GlobalFactors, Integrals};
use super::linear::{Flops, product, product_nt, product_tn};
use super::paos::{self, DomainBasis};
use super::residual::{self, Invariants, Layout, Maps, Space};
use super::{
    DOMAIN_PROBE_FACTOR, DomainMp2, DomainPair, DomainResult, DomainSettings, Energies, LocalData,
    PairClass, WorkCounters, account, invalid, lmp2, screening, triples,
};

/// Where the reference came from, for what only one path can do.
pub(super) enum Path<'a> {
    /// Global factors: canonical triples are available, and the factors'
    /// own error measure.
    Factored {
        reference: &'a Reference<'a>,
        localised: Reference<'a>,
        global: &'a GlobalFactors,
    },
    /// Raw three-centre integrals fitted locally.
    Fitted { factorization: Factorization },
}

/// What the pipeline starts from.
pub(super) struct Inputs<'a> {
    pub(super) shape: Shape,
    pub(super) ints: &'a Integrals,
    pub(super) coefficients: Matrix<f64>,
    pub(super) report: LocalizationReport,
    pub(super) overlap: &'a Matrix<f64>,
    pub(super) local: &'a LocalData<'a>,
    pub(super) transformation: Flops,
    /// Bytes already admitted for the preparation.
    pub(super) preparation: u64,
    /// An upper bound on any context's vectors, for admission.
    pub(super) naux: usize,
    /// The vector count the ceiling is stated with.
    pub(super) vectors: usize,
    /// How the orbital domains are chosen.
    pub(super) criterion: &'a DomainCriterion<'a>,
}

/// Doubles the unscreened pairs hold from their construction to the end, for
/// admission, from each pair domain's PAO count `m` (its rank `r ≤ min(m,
/// v)`): the domain basis and the first-order `K`, `T` and density (`m·r +
/// 3r²`), the natural orbitals and their `K` (`m·r + r²`), and for each local
/// MP2 solution the amplitudes, step, transpose and extrapolation history
/// (`(3 + 2·diis)·r²`) and at most `2o` coupling overlaps of `r·r_max`.
pub(super) fn pair_elements(
    functions: &[usize],
    (o, v): (usize, usize),
    diis: usize,
) -> Option<u128> {
    let largest = functions.iter().map(|&m| m.min(v)).max().unwrap_or(0) as u128;
    let (o, diis) = (o as u128, diis as u128);
    let mut total: u128 = 0;
    for &m in functions {
        let r = m.min(v) as u128;
        let m = m as u128;
        let per_solution = r
            .checked_mul(r)?
            .checked_mul(diis.checked_mul(2)?.checked_add(3)?)?
            .checked_add(o.checked_mul(2)?.checked_mul(r)?.checked_mul(largest)?)?;
        total = total
            .checked_add(m.checked_mul(r)?.checked_mul(2)?)?
            .checked_add(r.checked_mul(r)?.checked_mul(4)?)?
            .checked_add(per_solution.checked_mul(2)?)?;
    }
    Some(total)
}

/// `(2 − δ_ij) Σ_ab [2K_ab − K_ba] T_ab`.
fn pair_energy(k: &[f64], t: &[f64], n: usize, diagonal: bool, flops: &mut Flops) -> f64 {
    let mut acc = 0.0;
    for a in 0..n {
        for b in 0..n {
            acc += (2.0 * k[a * n + b] - k[b * n + a]) * t[a * n + b];
        }
    }
    flops.add(2 * n * n);
    if diagonal { acc } else { 2.0 * acc }
}

/// A domain basis as a [`Space`].
fn as_space(basis: &DomainBasis) -> Space {
    Space {
        functions: basis.functions.clone(),
        z: basis.y.clone(),
        n: basis.rank,
        eps: basis.eps.clone(),
        atoms: basis.atoms.clone(),
    }
}

/// The semicanonical first-order amplitudes of a pair in a semicanonical
/// space, from one fitting context, and its energy: `(K, T, E)`.
fn first_order<C: FitContext>(
    fit: &C,
    ints: &Integrals,
    space: &Space,
    (i, j): (usize, usize),
    flops: &mut Flops,
) -> (Vec<f64>, Vec<f64>, f64) {
    let (naux, r) = (fit.naux(), space.n);
    let bi = fit.occ_space(i, space, flops);
    let bj = if i == j {
        bi.clone()
    } else {
        fit.occ_space(j, space, flops)
    };
    let k = product_tn(&bi, &bj, (r, naux, r), flops);
    let (fi, fj) = (ints.f_oo[i * ints.o + i], ints.f_oo[j * ints.o + j]);
    let mut t = vec![0.0; r * r];
    for a in 0..r {
        for b in 0..r {
            t[a * r + b] = k[a * r + b] / (fi + fj - space.eps[a] - space.eps[b]);
        }
    }
    let e = pair_energy(&k, &t, r, i == j, flops);
    (k, t, e)
}

/// What one unscreened pair's construction produced.
struct Built {
    basis: DomainBasis,
    t: Vec<f64>,
    k: Vec<f64>,
    energy: f64,
    probe: f64,
    full: Option<f64>,
    flops: Flops,
    fitting: Flops,
    measured: Flops,
}

/// The natural orbitals of a pair's first-order density at occupation
/// `cut`, as a [`Space`] on PAOs, with the occupation dropped and `(ia|jb)`
/// in the kept orbitals.
fn natural_space(
    ctx: &Ctx,
    built: &Built,
    diagonal: bool,
    cut: f64,
    flops: &mut Flops,
) -> Result<(Space, f64, Vec<f64>)> {
    let basis = &built.basis;
    let r = basis.rank;
    let density = spaces::pair_density(&built.t, r, diagonal);
    flops.add(2 * r * r * r);
    let natural = spaces::natural(ctx, &density, &basis.eps, cut)?;
    flops.add(r * r * r);
    let n = natural.n;
    let z = product(&basis.y, &natural.d, (basis.functions.len(), r, n), flops);
    let half = product(&built.k, &natural.d, (r, r, n), flops);
    let k = product_tn(&natural.d, &half, (n, r, n), flops);
    Ok((
        Space {
            functions: basis.functions.clone(),
            z,
            n,
            eps: natural.eps,
            atoms: basis.atoms.clone(),
        },
        natural.discarded_occupation,
        k,
    ))
}

/// The calculation from a prepared reference.
///
/// # Errors
/// Everything [`super::run`] and [`super::run_local_fit`] return past their
/// preparation.
#[allow(
    clippy::too_many_lines,
    reason = "the calculation's steps in order, each a call with its admission"
)]
pub(super) fn solve<F: Fit>(
    ctx: &Ctx,
    inputs: Inputs<'_>,
    fit: &F,
    settings: &DomainSettings,
    path: &Path<'_>,
) -> Result<DomainResult> {
    let Inputs {
        shape,
        ints,
        coefficients,
        report,
        overlap,
        local,
        transformation,
        preparation,
        naux,
        vectors,
        criterion,
    } = inputs;
    let (o, v) = (shape.o, shape.v);

    // Domains of the orbitals, at the criterion's threshold and at the probe
    // threshold.
    let mut domains_work = Flops::default();
    let mut fitting = Flops::default();
    let Selection {
        domains,
        probes,
        report: criterion_report,
    } = differential::select(
        ctx,
        criterion,
        settings.cut_mulliken,
        DOMAIN_PROBE_FACTOR,
        ints,
        local.atom_of_function,
        &coefficients,
        overlap,
        shape.frozen..shape.occupied,
        &mut domains_work,
    )?;
    let atom_count = local.atom_of_function.iter().max().map_or(0, |a| a + 1);
    let basis_of = |atoms: Vec<usize>, flops: &mut Flops| {
        let complete = atoms.len() == atom_count;
        paos::domain_basis(
            ctx,
            ints,
            local.atom_of_function,
            atoms,
            complete,
            settings.cut_orthogonal,
            flops,
        )
    };
    let orbital_bases: Vec<(DomainBasis, Flops)> = domains
        .par_iter()
        .map(|atoms| -> Result<_> {
            let mut flops = Flops::default();
            Ok((basis_of(atoms.clone(), &mut flops)?, flops))
        })
        .collect::<Result<Vec<_>>>()?;
    let dipoles = screening::Dipoles::new(
        ints,
        &coefficients,
        local.dipole,
        (shape.frozen, shape.occupied),
        &mut domains_work,
    );
    let mut transition = Vec::with_capacity(o);
    for (i, (basis, work)) in orbital_bases.iter().enumerate() {
        domains_work.merge(*work);
        transition.push(dipoles.transition(i, basis, &mut domains_work));
    }

    // Classify every pair: distant by the dipole estimate, else built.
    let mut all_pairs = Vec::with_capacity(o * (o + 1) / 2);
    let mut estimates = Vec::with_capacity(o * (o + 1) / 2);
    for i in 0..o {
        for j in i..o {
            all_pairs.push((i, j));
            let disjoint = i != j && !paos::intersects(&domains[i], &domains[j]);
            estimates.push(disjoint.then(|| {
                let (bi, bj) = (&orbital_bases[i].0, &orbital_bases[j].0);
                screening::estimate(
                    (
                        &transition[i],
                        &bi.eps,
                        ints.f_oo[i * o + i],
                        dipoles.centroids[i],
                    ),
                    (
                        &transition[j],
                        &bj.eps,
                        ints.f_oo[j * o + j],
                        dipoles.centroids[j],
                    ),
                    &mut domains_work,
                )
            }));
        }
    }
    let distant: Vec<bool> = estimates
        .iter()
        .map(|e| e.is_some_and(|e| e.abs() < settings.cut_distant))
        .collect();
    ctx.check_cancelled()?;
    let survivors: Vec<usize> = (0..all_pairs.len()).filter(|&p| !distant[p]).collect();
    let functions: Vec<usize> = survivors
        .iter()
        .map(|&p| {
            let (i, j) = all_pairs[p];
            let atoms = paos::union(&probes[i], &probes[j]);
            local
                .atom_of_function
                .iter()
                .filter(|a| atoms.binary_search(a).is_ok())
                .count()
        })
        .collect();
    let pair_bytes = pair_elements(&functions, (o, v), settings.pno.diis_space)
        .and_then(system::mebibytes)
        .ok_or_else(|| invalid("corr.pno.domain", "workspace byte count overflow".into()))?;
    let held = preparation.saturating_add(pair_bytes);
    factorised::check_ceiling("domain PNO-LCCSD(T)", &shape, vectors, held)?;
    let _pairs = Reservation::new(ctx, pair_bytes)?;

    // The whole virtual space and a context over every atom, only when the
    // domain error is to be measured against it.
    let complete = if settings.measure_full_space && o > 0 {
        let mut flops = Flops::default();
        let basis = basis_of((0..atom_count).collect(), &mut flops)?;
        let all: Vec<usize> = (0..o).collect();
        let context = fit.context(ctx, &basis.atoms, &all, &mut fitting)?;
        domains_work.merge(flops);
        Some((as_space(&basis), context))
    } else {
        None
    };

    // One task per unscreened pair: its domain, amplitudes and energies, its
    // probe, and on request its full-space energy.
    let built: Vec<Built> = survivors
        .par_iter()
        .map(|&p| -> Result<Built> {
            ctx.check_cancelled()?;
            let (i, j) = all_pairs[p];
            let mut flops = Flops::default();
            let mut fit_work = Flops::default();
            let atoms = paos::union(&domains[i], &domains[j]);
            let basis = if atoms == domains[i] {
                orbital_bases[i].0.clone()
            } else if atoms == domains[j] {
                orbital_bases[j].0.clone()
            } else {
                basis_of(atoms.clone(), &mut flops)?
            };
            let probe_atoms = paos::union(&atoms, &paos::union(&probes[i], &probes[j]));
            let context = fit.context(ctx, &probe_atoms, &[i, j], &mut fit_work)?;
            let space = as_space(&basis);
            let (k, t, energy) = first_order(&context, ints, &space, (i, j), &mut flops);
            let probe = if probe_atoms == atoms {
                energy
            } else {
                let wider = as_space(&basis_of(probe_atoms, &mut flops)?);
                first_order(&context, ints, &wider, (i, j), &mut flops).2
            };
            let mut measured = Flops::default();
            let full = complete
                .as_ref()
                .map(|(space, context)| first_order(context, ints, space, (i, j), &mut measured).2);
            Ok(Built {
                basis,
                t,
                k,
                energy,
                probe,
                full,
                flops,
                fitting: fit_work,
                measured,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let mut measurement = Flops::default();
    for b in &built {
        domains_work.merge(b.flops);
        fitting.merge(b.fitting);
        measurement.merge(b.measured);
    }
    let strong: Vec<bool> = survivors
        .iter()
        .zip(&built)
        .map(|(&p, b)| {
            let (i, j) = all_pairs[p];
            i == j || b.energy.abs() >= settings.pno.cut_pairs
        })
        .collect();

    // Local MP2 with every unscreened pair in its domain.
    let survivor_pairs: Vec<(usize, usize)> = survivors.iter().map(|&p| all_pairs[p]).collect();
    let domain_spaces: Vec<Space> = built.iter().map(|b| as_space(&b.basis)).collect();
    let domain_k: Vec<Vec<f64>> = built.iter().map(|b| b.k.clone()).collect();
    let lmp2_domain = lmp2::solve(
        &ctx.child("lmp2"),
        ints,
        &survivor_pairs,
        &domain_spaces.iter().collect::<Vec<_>>(),
        &domain_k,
        settings.pno.convergence(),
    )?;

    // Natural orbitals of the strong pairs, and the singles spaces from the
    // diagonal pairs.
    let strong_list: Vec<usize> = (0..survivors.len()).filter(|&s| strong[s]).collect();
    let naturals: Vec<(Space, f64, Vec<f64>, Flops)> = strong_list
        .par_iter()
        .map(|&s| -> Result<_> {
            let (i, j) = all_pairs[survivors[s]];
            let mut flops = Flops::default();
            let (space, discarded, k) =
                natural_space(ctx, &built[s], i == j, settings.pno.cut_pno, &mut flops)?;
            Ok((space, discarded, k, flops))
        })
        .collect::<Result<Vec<_>>>()?;
    let singles_cut = settings.pno.cut_pno * settings.pno.singles_scale;
    let singles: Vec<(Space, Flops)> = (0..o)
        .into_par_iter()
        .map(|i| -> Result<_> {
            let s = survivors
                .iter()
                .position(|&p| all_pairs[p] == (i, i))
                .ok_or_else(|| QError::Internal {
                    location: "corr/cc/pno/domain".into(),
                    message: format!("diagonal pair ({i}, {i}) was screened"),
                })?;
            let mut flops = Flops::default();
            let (space, _, _) = natural_space(ctx, &built[s], true, singles_cut, &mut flops)?;
            Ok((space, flops))
        })
        .collect::<Result<Vec<_>>>()?;

    // Local MP2 with the strong pairs in their natural orbitals.
    let mut position = vec![usize::MAX; survivors.len()];
    for (q, &s) in strong_list.iter().enumerate() {
        position[s] = q;
    }
    let mixed: Vec<&Space> = (0..survivors.len())
        .map(|s| {
            if strong[s] {
                &naturals[position[s]].0
            } else {
                &domain_spaces[s]
            }
        })
        .collect();
    let mixed_k: Vec<Vec<f64>> = (0..survivors.len())
        .map(|s| {
            if strong[s] {
                naturals[position[s]].2.clone()
            } else {
                built[s].k.clone()
            }
        })
        .collect();
    let lmp2_truncated = lmp2::solve(
        &ctx.child("pno-lmp2"),
        ints,
        &survivor_pairs,
        &mixed,
        &mixed_k,
        settings.pno.convergence(),
    )?;
    let mut lmp2_work = lmp2_domain.flops;
    lmp2_work.merge(lmp2_truncated.flops);

    let mut pair_spaces = Vec::with_capacity(strong_list.len());
    let mut guess = Vec::with_capacity(strong_list.len());
    let mut pairs = Vec::with_capacity(strong_list.len());
    let mut discarded = Vec::with_capacity(strong_list.len());
    let mut densities = Vec::with_capacity(strong_list.len());
    for (&s, (space, lost, _, work)) in strong_list.iter().zip(naturals) {
        let (i, j) = all_pairs[survivors[s]];
        pairs.push((i, j));
        pair_spaces.push(space);
        guess.push(lmp2_truncated.amplitudes[s].clone());
        discarded.push(lost);
        let r = built[s].basis.rank;
        densities.push(triples::PairDensity {
            basis: built[s].basis.clone(),
            density: spaces::pair_density(&built[s].t, r, i == j),
        });
        domains_work.merge(work);
    }
    let mut singles_dims = Vec::with_capacity(o);
    for (space, work) in singles {
        singles_dims.push(space.n);
        pair_spaces.push(space);
        domains_work.merge(work);
    }
    let layout = Layout::new(o, pairs.clone(), pair_spaces, domains.clone());
    let maps = Maps::new(&layout);
    let (mean_touching, largest_touching, coupled_spaces) = maps.sizes();
    let plans = residual::plans(&layout, &maps, fit.local());
    let elements = residual::elements(&layout, &maps, &plans, naux, settings.pno.diis_space)
        .and_then(system::mebibytes)
        .ok_or_else(|| invalid("corr.pno.domain", "workspace byte count overflow".into()))?;
    factorised::check_ceiling(
        "domain PNO-LCCSD(T)",
        &shape,
        vectors,
        held.saturating_add(elements),
    )?;
    let _spaces = Reservation::new(ctx, elements)?;
    ctx.check_cancelled()?;
    let invariants = Invariants::new(ctx, ints, &layout, maps, plans, fit)?;
    domains_work.merge(invariants.flops);
    fitting.merge(invariants.fitting);
    let fit_sizes: Vec<usize> = invariants
        .contexts
        .iter()
        .map(|c| c.plan.atoms.len())
        .collect();

    let solution = if o == 0 {
        None
    } else {
        Some(residual::solve(
            ctx,
            ints,
            &layout,
            &invariants,
            guess,
            settings.pno.convergence(),
        )?)
    };

    // Triples.
    let mut neglected_fock = 0.0_f64;
    for (ij, f) in ints.f_oo.iter().enumerate() {
        if ij / o.max(1) != ij % o.max(1) {
            neglected_fock = neglected_fock.max(f.abs());
        }
    }
    let mut triples_work = Flops::default();
    let triples = match (&solution, settings.pno.triples, path) {
        (
            Some(solution),
            Triples::Canonical,
            Path::Factored {
                reference, global, ..
            },
        ) => Some(canonical_triples(
            ctx,
            reference,
            &shape,
            ints,
            global,
            &layout,
            &report.rotation,
            solution,
            neglected_fock,
        )?),
        (Some(solution), Triples::SemicanonicalTno, _) => {
            let input = triples::Input {
                ints,
                layout: &layout,
                amplitudes: &solution.amplitudes,
                densities: &densities,
                atom_of_function: local.atom_of_function,
                atom_count,
                cut_orthogonal: settings.cut_orthogonal,
                cut_tno: settings.pno.cut_tno,
            };
            let t0 = triples::semicanonical(&ctx.child("(T0)"), &input, fit)?;
            triples_work = t0.flops;
            Some(TriplesReport {
                mode: Triples::SemicanonicalTno,
                correction: t0.correction,
                evaluated: t0.evaluated,
                skipped: t0.skipped,
                spaces: (t0.smallest_space, t0.largest_space, t0.mean_space),
                neglected_fock,
                semicanonical: None,
                iterations: 0,
            })
        }
        (Some(solution), Triples::IterativeTno, _) => {
            let input = triples::Input {
                ints,
                layout: &layout,
                amplitudes: &solution.amplitudes,
                densities: &densities,
                atom_of_function: local.atom_of_function,
                atom_count,
                cut_orthogonal: settings.cut_orthogonal,
                cut_tno: settings.pno.cut_tno,
            };
            let (t1, iterated) = triples::iterative(
                &ctx.child("(T1)"),
                &input,
                fit,
                settings.pno.triples_tolerances(),
                held.saturating_add(elements),
            )?;
            triples_work = t1.flops;
            Some(TriplesReport {
                mode: Triples::IterativeTno,
                correction: t1.correction,
                evaluated: t1.evaluated,
                skipped: t1.skipped,
                spaces: (t1.smallest_space, t1.largest_space, t1.mean_space),
                neglected_fock,
                semicanonical: Some(iterated.semicanonical),
                iterations: iterated.iterations,
            })
        }
        (Some(_), Triples::Canonical, Path::Fitted { .. }) => {
            return Err(QError::Internal {
                location: "corr/cc/pno/domain".into(),
                message: "canonical triples reached the local-fit path".into(),
            });
        }
        _ => None,
    };

    // Assemble.
    let mut weak_energy = 0.0;
    let mut domain_error = 0.0;
    let mut distant_energy = 0.0;
    let mut reports = Vec::with_capacity(all_pairs.len());
    let mut domain_paos = Vec::new();
    let mut measured_full = true;
    for (p, &(i, j)) in all_pairs.iter().enumerate() {
        let frozen = shape.frozen;
        let mut row = DomainPair {
            orbitals: [frozen + i, frozen + j],
            class: PairClass::Distant,
            dipole_estimate: estimates[p],
            domain_atoms: 0,
            domain_rank: 0,
            semicanonical: None,
            probe_semicanonical: None,
            full_semicanonical: None,
            mp2: None,
            pno_mp2: None,
            pnos: 0,
            discarded_occupation: 0.0,
            ccsd: None,
        };
        if distant[p] {
            distant_energy += estimates[p].unwrap_or(0.0);
        } else if let Some(s) = survivors.iter().position(|&q| q == p) {
            let b = &built[s];
            row.domain_atoms = b.basis.atoms.len();
            row.domain_rank = b.basis.rank;
            row.semicanonical = Some(b.energy);
            row.probe_semicanonical = Some(b.probe);
            row.full_semicanonical = b.full;
            row.mp2 = Some(lmp2_domain.pair_energies[s]);
            row.pno_mp2 = Some(lmp2_truncated.pair_energies[s]);
            if let Some(full) = b.full {
                domain_error += full - b.energy;
            } else {
                measured_full = false;
                domain_error += b.probe - b.energy;
            }
            if strong[s] {
                let q = position[s];
                row.class = PairClass::Strong;
                row.pnos = layout.spaces[q].n;
                row.discarded_occupation = discarded[q];
                row.ccsd = solution
                    .as_ref()
                    .and_then(|s| s.pair_energies.get(q).copied());
                domain_paos.push(b.basis.functions.len());
            } else {
                row.class = PairClass::Weak;
                weak_energy += lmp2_truncated.pair_energies[s];
            }
        }
        reports.push(row);
    }
    let pno_correction = lmp2_domain.energy - lmp2_truncated.energy;
    let iterations = |history: &[Iteration]| history.last().map_or(0, |it| it.iteration);
    let mp2 = DomainMp2 {
        domain: lmp2_domain.energy,
        truncated: lmp2_truncated.energy,
        correction: pno_correction,
        weak_pairs: weak_energy,
        domain_iterations: iterations(&lmp2_domain.history),
        truncated_iterations: iterations(&lmp2_truncated.history),
    };
    let strong_energy = solution.as_ref().map_or(0.0, |s| s.energy);
    let ccsd_correlation = strong_energy + weak_energy + distant_energy + pno_correction;
    let strong_pairs = reports
        .iter()
        .filter(|r| r.class == PairClass::Strong)
        .count();
    let weak_pairs = reports
        .iter()
        .filter(|r| r.class == PairClass::Weak)
        .count();
    let distant_pairs = reports.len() - strong_pairs - weak_pairs;
    let pno_counts: Vec<usize> = (0..pairs.len()).map(|q| layout.spaces[q].n).collect();
    let mean = |values: &[usize]| {
        if values.is_empty() {
            0.0
        } else {
            values.iter().sum::<usize>() as f64 / values.len() as f64
        }
    };
    let work = WorkCounters {
        transformation: transformation.0,
        fitting: fitting.0,
        domains: domains_work.0,
        measurement: measurement.0,
        local_mp2: lmp2_work.0,
        per_iteration: solution.as_ref().map_or(0, |s| s.per_evaluation.0),
        iterations_total: solution.as_ref().map_or(0, |s| s.total.0),
        triples: triples_work.0,
        canonical_ladder: (o as u64)
            .saturating_mul(o as u64)
            .saturating_mul((v as u64).saturating_pow(4)),
        mean_domain_paos: mean(&domain_paos),
        largest_domain_paos: domain_paos.iter().copied().max().unwrap_or(0),
        mean_pnos: mean(&pno_counts),
        largest_pnos: pno_counts.iter().copied().max().unwrap_or(0),
        mean_touching,
        largest_touching,
        coupled_spaces,
        contexts: fit_sizes.len(),
        mean_fitting_atoms: mean(&fit_sizes),
        largest_fitting_atoms: fit_sizes.iter().copied().max().unwrap_or(0),
    };
    let mut norm_squared = 0.0;
    if let Some(s) = &solution {
        for t in &s.amplitudes.singles {
            for x in t {
                norm_squared += x * x;
            }
        }
    }
    let energies = Energies {
        strong: strong_energy,
        weak: weak_energy,
        distant: distant_energy,
        pno: pno_correction,
        domains: domain_error,
        measured_full,
        triples: triples.as_ref(),
        mp2_scale: lmp2_domain.energy + distant_energy,
    };
    let (truncation, mut budget) =
        account(settings, &criterion_report, &energies, o, solution.as_ref());
    let factorization = match path {
        Path::Factored { localised, .. } => factorised::scale(localised, &shape),
        Path::Fitted { factorization } => factorization.clone(),
    };
    if o > 0 {
        budget.push(factorization.error_term());
    }
    Ok(DomainResult {
        correlation: ccsd_correlation + triples.as_ref().map_or(0.0, |t| t.correction),
        ccsd_correlation,
        strong_pair_correlation: strong_energy,
        weak_pair_correlation: weak_energy,
        distant_pair_correlation: distant_energy,
        pno_correction,
        triples,
        reference_energy: ints.reference_energy,
        mp2,
        pairs: reports,
        strong_pairs,
        weak_pairs,
        distant_pairs,
        singles_spaces: singles_dims,
        orbital_domains: domains,
        criterion: criterion_report,
        localization: report,
        localized_coefficients: coefficients,
        settings: *settings,
        active_occupied: o,
        virtuals: v,
        frozen_core: shape.frozen,
        t1_diagnostic: if o == 0 {
            0.0
        } else {
            (norm_squared / (2.0 * o as f64)).sqrt()
        },
        history: solution.map(|s| s.history).unwrap_or_default(),
        truncation,
        work,
        factorization,
        budget,
    })
}

/// Projected CCSD amplitudes in the whole canonical virtual space.
struct Expanded {
    /// `[i, a]`.
    t1: Vec<f64>,
    /// `[i, j, a, b]`.
    t2: Vec<f64>,
    /// The CCSD energy functional at these amplitudes.
    correlation: f64,
}

/// The projected amplitudes expanded to the whole canonical virtual space,
/// `T^{ij} = d t̃ dᵀ` with `d = X Z`, in the localised occupied orbitals, and
/// the CCSD functional they give with the canonical integrals — the number
/// canonical `(T)` recomputes and checks.
fn dense_amplitudes(
    ints: &Integrals,
    global: &GlobalFactors,
    layout: &Layout,
    solution: &residual::Solution,
) -> Expanded {
    let (o, v, nbf, naux) = (ints.o, ints.v, ints.paos, global.naux);
    let mut scratch = Flops::default();
    let expand = |space: &Space, scratch: &mut Flops| {
        let mut x = Vec::with_capacity(v * space.functions.len());
        for a in 0..v {
            for &mu in &space.functions {
                x.push(ints.x[a * nbf + mu]);
            }
        }
        product(&x, &space.z, (v, space.functions.len(), space.n), scratch)
    };
    let mut t1 = vec![0.0; o * v];
    for i in 0..o {
        let space = &layout.spaces[layout.pairs.len() + i];
        let d = expand(space, &mut scratch);
        let t = product(
            &d,
            &solution.amplitudes.singles[i],
            (v, space.n, 1),
            &mut scratch,
        );
        t1[i * v..(i + 1) * v].copy_from_slice(&t);
    }
    let mut t2 = vec![0.0; o * o * v * v];
    for (p, &(i, j)) in layout.pairs.iter().enumerate() {
        let space = &layout.spaces[p];
        let d = expand(space, &mut scratch);
        let half = product(
            &d,
            &solution.amplitudes.doubles[p],
            (v, space.n, space.n),
            &mut scratch,
        );
        let block = product_nt(&half, &d, (v, space.n, v), &mut scratch);
        for a in 0..v {
            for b in 0..v {
                t2[((i * o + j) * v + a) * v + b] = block[a * v + b];
                t2[((j * o + i) * v + b) * v + a] = block[a * v + b];
            }
        }
    }
    let mut correlation = 0.0;
    for (i, t) in solution.amplitudes.singles.iter().enumerate() {
        let space = &layout.spaces[layout.pairs.len() + i];
        let zt = product(
            &space.z,
            t,
            (space.functions.len(), space.n, 1),
            &mut scratch,
        );
        for (&mu, z) in space.functions.iter().zip(&zt) {
            correlation += 2.0 * ints.f_ov[i * nbf + mu] * z;
        }
    }
    for i in 0..o {
        for j in 0..o {
            let bi = &global.mo_ov[i * v * naux..(i + 1) * v * naux];
            let bj = &global.mo_ov[j * v * naux..(j + 1) * v * naux];
            let k = product_nt(bi, bj, (v, naux, v), &mut scratch);
            for a in 0..v {
                for b in 0..v {
                    let tau = t2[((i * o + j) * v + a) * v + b] + t1[i * v + a] * t1[j * v + b];
                    correlation += (2.0 * k[a * v + b] - k[b * v + a]) * tau;
                }
            }
        }
    }
    Expanded {
        t1,
        t2,
        correlation,
    }
}

/// Canonical `(T)` on the amplitudes expanded to the whole virtual space and
/// rotated back to the supplied occupied orbitals.
#[allow(
    clippy::too_many_arguments,
    reason = "the calculation's pieces the triples read"
)]
fn canonical_triples(
    ctx: &Ctx,
    reference: &Reference<'_>,
    shape: &Shape,
    ints: &Integrals,
    global: &GlobalFactors,
    layout: &Layout,
    rotation: &[f64],
    solution: &residual::Solution,
    neglected_fock: f64,
) -> Result<TriplesReport> {
    let (o, v) = (shape.o, shape.v);
    let dense = system::mebibytes(2 * (o * o * v * v + o * v) as u128)
        .ok_or_else(|| invalid("corr.pno.domain", "workspace byte count overflow".into()))?;
    let _dense = Reservation::new(ctx, dense)?;
    let lccsd = dense_amplitudes(ints, global, layout, solution);
    let correlation = lccsd.correlation;
    let (t1, t2) = super::super::triples::back_rotated(o, v, rotation, (&lccsd.t1, &lccsd.t2));
    let amplitudes = CcsdResult {
        correlation,
        reference_energy: ints.reference_energy,
        mp2_correlation: None,
        t1_diagnostic: 0.0,
        largest_singles: Vec::new(),
        largest_doubles: Vec::new(),
        t1,
        t2,
        active_occupied: o,
        virtuals: v,
        frozen_core: shape.frozen,
        iterations: 0,
        residual_norm: 0.0,
        history: Vec::new(),
        brillouin_violation: ints.brillouin,
        off_diagonal_fock: ints.virtual_off_diagonal,
        canonical: false,
        budget: Budget::new(),
    };
    let result = factorised::triples::run(ctx, reference, &amplitudes)?;
    Ok(TriplesReport {
        mode: Triples::Canonical,
        correction: result.triples.correction,
        evaluated: result.triples.triples,
        skipped: 0,
        spaces: (v, v, v as f64),
        neglected_fock,
        semicanonical: None,
        iterations: 0,
    })
}

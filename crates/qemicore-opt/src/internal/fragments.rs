//! Opt-in numerical links between explicitly disconnected molecular fragments.
//!
//! Links define coordinates, not chemical connectivity. Prefer short admissible
//! links joining different components; then add redundant interfragment links
//! if needed to span all non-rigid motion. Each tentative graph must have valid
//! primitives. Nothing changes after construction: the optimizer retains this
//! graph and chart, including when fragments move apart or exchange neighbours.
use super::{Coordinates, LINEARIZATION_BYTES, MAX_ATOMS, MAX_PRIMITIVES, invalid};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_mol::Molecule;
use std::collections::BTreeSet;

/// Versioned, deterministic distance-ordered coordinate-link policy.
pub const ALGORITHM: &str = "native-distance-rank-fragment-links-v1";
/// Distance ordering with fixed linear frames and physical-subspace admission.
pub const FRAMED_ALGORITHM: &str = "native-distance-physical-frame-fragment-links-v1";

/// Completed coordinates and their separately reported numerical links.
#[derive(Debug, Clone)]
pub struct Completed {
    /// Versioned selection policy used for this graph.
    pub algorithm: &'static str,
    /// Original and generated primitive coordinates, in canonical order.
    pub coordinates: Coordinates,
    /// Components of the input graph, including isolated atoms; zero-based.
    pub fragments: Vec<Vec<usize>>,
    /// Added undirected numerical links, sorted by zero-based endpoints.
    pub links: Vec<[usize; 2]>,
    /// Complete chart rank at the starting geometry, including any orientation gauge.
    pub rank: usize,
}

/// Complete an explicit bond graph using interfragment coordinate links.
///
/// Empty bonds explicitly treat every atom as a fragment. Candidates are sorted
/// by squared Cartesian separation, then atom indices. First connect components;
/// only then add redundant links until the Wilson matrix has full non-rigid rank.
/// Singular/oversized tentative graphs are skipped, never silently stripped of
/// their undefined angles or torsions. The input graph must itself be valid.
///
/// The 32-atom/512-primitive bounds and linearization memory allowance apply.
/// No bond perception, chemical force constants, linear bends, TRIC rotations,
/// geometry mutation, energy callback or external engine is involved.
///
/// # Errors
/// Invalid input graph/geometry, insufficient memory, cancellation, numerical
/// failure, or inability to obtain a full-rank nonsingular graph within bounds.
pub fn complete(ctx: &Ctx, mol: &Molecule, bonds: &[[usize; 2]]) -> Result<Completed> {
    complete_impl(ctx, mol, bonds, false)
}

/// Complete fragments with opt-in fixed-frame near-linear bend coordinates.
/// The final selected frames, graph and orientation rows remain fixed thereafter.
///
/// # Errors
/// Same bounds and failures as [`complete`], including incomplete physical coverage.
pub fn complete_with_linear_bends(
    ctx: &Ctx,
    mol: &Molecule,
    bonds: &[[usize; 2]],
) -> Result<Completed> {
    complete_impl(ctx, mol, bonds, true)
}

fn complete_impl(
    ctx: &Ctx,
    mol: &Molecule,
    bonds: &[[usize; 2]],
    framed: bool,
) -> Result<Completed> {
    ctx.check_cancelled()?;
    let stage = ctx.stage("internal_fragments");
    let ctx = &*stage;
    ctx.check_cancelled()?;
    if !(2..=MAX_ATOMS).contains(&mol.len()) || bonds.len() > MAX_PRIMITIVES {
        return Err(invalid(
            "fragment completion requires 2..=32 atoms and at most 512 input bonds",
        ));
    }
    mol.validate()?;
    ctx.memory().check(LINEARIZATION_BYTES)?;
    let mut graph = BTreeSet::new();
    let mut labels: Vec<_> = (0..mol.len()).collect();
    for &[a, b] in bonds {
        if a >= mol.len() || b >= mol.len() || a == b {
            return Err(invalid(
                "fragment bond endpoints must be distinct valid atom indices",
            ));
        }
        graph.insert([a.min(b), a.max(b)]);
        join(&mut labels, a, b);
    }
    let fragments = groups(&labels);
    let candidates = candidates(mol, &labels)?;
    let mut current = if graph.is_empty() {
        None
    } else {
        Some(evaluate(ctx, mol, &graph, framed)?)
    };
    let mut links = Vec::new();
    // A complete connected input remains exactly the existing coordinate set.
    if labels.iter().all(|l| *l == labels[0]) {
        return finish(current, fragments, links, framed);
    }
    for redundant in [false, true] {
        for &(_, a, b) in &candidates {
            ctx.check_cancelled()?;
            if graph.contains(&[a, b]) || (!redundant && labels[a] == labels[b]) {
                continue;
            }
            let mut trial = graph.clone();
            trial.insert([a, b]);
            let evaluated = match evaluate(ctx, mol, &trial, framed) {
                Ok(value) => value,
                // Only candidate-domain refusals are skippable. In particular
                // memory, cancellation and eigensolver failures propagate.
                Err(QError::InvalidInput { .. }) => continue,
                Err(error) => return Err(error),
            };
            graph = trial;
            links.push([a, b]);
            join(&mut labels, a, b);
            let done = evaluated.2 == 0 && labels.iter().all(|l| *l == labels[0]);
            current = Some(evaluated);
            if done {
                return finish(current, fragments, links, framed);
            }
        }
    }
    finish(current, fragments, links, framed)
}

fn join(labels: &mut [usize], a: usize, b: usize) {
    let (keep, remove) = (labels[a].min(labels[b]), labels[a].max(labels[b]));
    for label in labels {
        if *label == remove {
            *label = keep;
        }
    }
}

fn groups(labels: &[usize]) -> Vec<Vec<usize>> {
    (0..labels.len())
        .filter(|&i| labels[i] == i)
        .map(|i| (0..labels.len()).filter(|&j| labels[j] == i).collect())
        .collect()
}

fn candidates(mol: &Molecule, labels: &[usize]) -> Result<Vec<(f64, usize, usize)>> {
    let mut out = Vec::new();
    for a in 0..mol.len() {
        for b in a + 1..mol.len() {
            if labels[a] == labels[b] {
                continue;
            }
            let x = mol.atoms[a].position;
            let y = mol.atoms[b].position;
            let squared = (x.x - y.x).powi(2) + (x.y - y.y).powi(2) + (x.z - y.z).powi(2);
            if !squared.is_finite() {
                return Err(invalid("nonfinite fragment separation"));
            }
            out.push((squared, a, b));
        }
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    Ok(out)
}

fn evaluate(
    ctx: &Ctx,
    mol: &Molecule,
    graph: &BTreeSet<[usize; 2]>,
    framed: bool,
) -> Result<(Coordinates, usize, usize)> {
    let bonds = graph.iter().copied().collect::<Vec<_>>();
    let coordinates = if framed {
        Coordinates::from_bonds_with_linear_bends(ctx, mol, &bonds)?
    } else {
        Coordinates::from_bonds(ctx, mol, &bonds)?
    };
    let frame = coordinates.linearize(ctx, mol)?;
    Ok((coordinates, frame.rank(), frame.missing_degrees()))
}

fn finish(
    current: Option<(Coordinates, usize, usize)>,
    fragments: Vec<Vec<usize>>,
    mut links: Vec<[usize; 2]>,
    framed: bool,
) -> Result<Completed> {
    let Some((coordinates, rank, 0)) = current else {
        return Err(invalid(
            "fragment links cannot span all non-rigid motion within the nonsingular 512-primitive domain; linear bends or additional explicit coordinates are needed",
        ));
    };
    if rank == 0 {
        return Err(invalid("fragment completion has no non-rigid coordinates"));
    }
    links.sort_unstable();
    Ok(Completed {
        algorithm: if framed { FRAMED_ALGORITHM } else { ALGORITHM },
        coordinates,
        fragments,
        links,
        rank,
    })
}

#[cfg(test)]
mod tests;

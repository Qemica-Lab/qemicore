//! Internally contracted functions as explicit vectors.
//!
//! The first-order interacting space of an internally contracted theory is
//! spanned by products of two spin-free excitation operators
//! `E_pq = Σ_σ a†_pσ a_qσ` acting on the reference, with at least one index
//! outside the active space. Sorted by which core orbitals are emptied and
//! which external ones filled — a [`Group`] — they are, with `i, j` core,
//! `t, u, v` active and `a, b` external:
//!
//! | class        | functions                                   |
//! |--------------|---------------------------------------------|
//! | `V(0)_ij,ab` | `E_ai E_bj`, `E_aj E_bi`                    |
//! | `V(−1)_i,ab` | `E_at E_bi`, `E_bt E_ai`                    |
//! | `V(+1)_ij,a` | `E_ti E_aj`, `E_tj E_ai`                    |
//! | `V(−2)_ab`   | `E_at E_bu`                                 |
//! | `V(+2)_ij`   | `E_ti E_uj`                                 |
//! | `V(0)_i,a`   | `E_ai E_tu`, `E_ti E_au`                    |
//! | `V(−1)_a`    | `E_at E_uv`                                 |
//! | `V(+1)_i`    | `E_ti E_uv`                                 |
//!
//! with the second of a pair omitted when two outer indices coincide, and
//! `t ≤ u` when both do. The single excitations `E_ai|0⟩`, `E_at|0⟩` and
//! `E_ti|0⟩` are the sums over `t = u` (or `u = v`) of the last three rows
//! divided by the number of active electrons, so they are listed separately
//! only when there are no active electrons.
//!
//! Each function is built by applying its two operators to the reference
//! determinant by determinant. A group's functions are then orthonormalised:
//! those with squared norm under [`NORM_THRESHOLD`] are discarded, the rest
//! are normalised, their overlap matrix is diagonalised, and directions with
//! eigenvalue under the caller's threshold are discarded. Because the vectors
//! are explicit, the orthonormalisation is repeated once on the result,
//! which takes its error from `ε/λ_min` to roundoff.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, linalg};

use super::frame::{Frame, Group, dot, internal};
use super::ipea::{self, Canonical};
use super::{Class, NORM_THRESHOLD};
use crate::casci::ladder;

/// A sparse vector over determinants, ascending by determinant.
type Sparse = Vec<(u64, f64)>;

/// `E_pq` applied to a sparse vector.
fn excite(p: usize, q: usize, source: &[(u64, f64)]) -> Sparse {
    let mut out: Sparse = Vec::with_capacity(2 * source.len());
    for &(state, coefficient) in source {
        for spin in 0..2 {
            if let Some((without, first)) = ladder(state, 2 * q + spin, false)
                && let Some((target, second)) = ladder(without, 2 * p + spin, true)
            {
                out.push((target, first * second * coefficient));
            }
        }
    }
    out.sort_unstable_by_key(|&(state, _)| state);
    let mut merged: Sparse = Vec::with_capacity(out.len());
    for (state, value) in out {
        match merged.last_mut() {
            Some((last, sum)) if *last == state => *sum += value,
            _ => merged.push((state, value)),
        }
    }
    merged
}

/// `E_rs|0⟩` for every right-hand operator of the table.
#[derive(Debug)]
pub(super) struct Primitives {
    orbitals: usize,
    vectors: Vec<Sparse>,
}

impl Primitives {
    /// Apply every single excitation from a correlated core or active
    /// orbital into an active or external one to the reference.
    pub(super) fn new(ctx: &Ctx, frame: &Frame<'_>) -> Result<Self> {
        let layout = frame.layout;
        let n = layout.orbitals;
        let mut vectors = vec![Sparse::new(); n * n];
        for r in layout.core..n {
            ctx.check_cancelled()?;
            for s in layout.frozen..layout.core + layout.active {
                vectors[r * n + s] = excite(r, s, &frame.reference);
            }
        }
        Ok(Self {
            orbitals: n,
            vectors,
        })
    }

    fn get(&self, (r, s): (usize, usize)) -> &[(u64, f64)] {
        &self.vectors[r * self.orbitals + s]
    }
}

/// One function: `E_left E_right|0⟩`, or `E_right|0⟩`.
#[derive(Debug, Clone, Copy)]
struct Product {
    left: Option<(usize, usize)>,
    right: (usize, usize),
}

/// The functions of a group, in the order of the table.
#[allow(
    clippy::too_many_lines,
    reason = "one arm per row of the table; splitting it would hide the table"
)]
fn products(frame: &Frame<'_>, group: &Group) -> Vec<Product> {
    let layout = frame.layout;
    let active = layout.active_range();
    let empty = layout.sector.alpha + layout.sector.beta == 0;
    let pair = |left, right| Product {
        left: Some(left),
        right,
    };
    let hole = |k: usize| group.holes[k];
    let particle = |k: usize| group.particles[k];
    let mut out = Vec::new();
    match group.class {
        Class::TwoCoreTwoExternal => {
            let (i, j, a, b) = (hole(0), hole(1), particle(0), particle(1));
            out.push(pair((a, i), (b, j)));
            if i != j && a != b {
                out.push(pair((a, j), (b, i)));
            }
        }
        Class::CoreTwoExternal => {
            let (i, a, b) = (hole(0), particle(0), particle(1));
            for t in active {
                out.push(pair((a, t), (b, i)));
                if a != b {
                    out.push(pair((b, t), (a, i)));
                }
            }
        }
        Class::TwoCoreExternal => {
            let (i, j, a) = (hole(0), hole(1), particle(0));
            for t in active {
                out.push(pair((t, i), (a, j)));
                if i != j {
                    out.push(pair((t, j), (a, i)));
                }
            }
        }
        Class::TwoExternal => {
            let (a, b) = (particle(0), particle(1));
            for t in active.clone() {
                for u in active.clone() {
                    if a != b || t <= u {
                        out.push(pair((a, t), (b, u)));
                    }
                }
            }
        }
        Class::TwoCore => {
            let (i, j) = (hole(0), hole(1));
            for t in active.clone() {
                for u in active.clone() {
                    if i != j || t <= u {
                        out.push(pair((t, i), (u, j)));
                    }
                }
            }
        }
        Class::CoreExternal => {
            let (i, a) = (hole(0), particle(0));
            for t in active.clone() {
                for u in active.clone() {
                    out.push(pair((a, i), (t, u)));
                    out.push(pair((t, i), (a, u)));
                }
            }
            if empty {
                out.push(Product {
                    left: None,
                    right: (a, i),
                });
            }
        }
        Class::External => {
            let a = particle(0);
            for t in active.clone() {
                for u in active.clone() {
                    for v in active.clone() {
                        out.push(pair((a, t), (u, v)));
                    }
                }
            }
        }
        Class::Core => {
            let i = hole(0);
            for t in active.clone() {
                for u in active.clone() {
                    for v in active.clone() {
                        out.push(pair((t, i), (u, v)));
                    }
                }
            }
            if empty {
                for t in active {
                    out.push(Product {
                        left: None,
                        right: (t, i),
                    });
                }
            }
        }
    }
    out
}

/// An orthonormal basis of a group's internally contracted functions.
#[derive(Debug)]
pub(super) struct Basis {
    /// One function per row, each over the group's span.
    vectors: Vec<f64>,
    length: usize,
    /// Functions kept.
    pub(super) kept: usize,
    /// Functions listed for the group before any was discarded.
    pub(super) generated: usize,
    /// The IPEA shift among the kept functions, `kept × kept`, when one was
    /// asked for and the class has one.
    pub(super) ipea: Option<Matrix<f64>>,
}

impl Basis {
    /// The `k`-th orthonormal function over the group's span.
    pub(super) fn vector(&self, k: usize) -> &[f64] {
        &self.vectors[k * self.length..(k + 1) * self.length]
    }
}

/// `matrix^{-1/2}` applied to rows: `out_k = Σ_j (U λ^{-1/2})_{jk} rows_j`
/// over the eigenpairs with `λ > threshold`.
pub(super) fn contract(
    ctx: &Ctx,
    rows: &[Vec<f64>],
    length: usize,
    threshold: f64,
    symmetric: bool,
) -> Result<Vec<Vec<f64>>> {
    let count = rows.len();
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut overlap = Matrix::square(count);
    for i in 0..count {
        ctx.check_cancelled()?;
        for j in 0..=i {
            let value = dot(&rows[i], &rows[j]);
            overlap.set(i, j, value);
            overlap.set(j, i, value);
        }
    }
    let (values, vectors) = linalg::eigh(ctx, &overlap)?;
    let kept: Vec<usize> = (0..count).filter(|&k| values[k] > threshold).collect();
    // Canonical form `U λ^{-1/2}`, or the symmetric `U λ^{-1/2} Uᵀ` that
    // leaves an already orthonormal set where it is.
    let mut canonical = Vec::with_capacity(kept.len());
    for &k in &kept {
        let mut vector = vec![0.0; length];
        let scale = values[k].sqrt().recip();
        for (j, row) in rows.iter().enumerate() {
            let factor = vectors.get(j, k) * scale;
            if factor != 0.0 {
                for (target, &value) in vector.iter_mut().zip(row) {
                    *target += factor * value;
                }
            }
        }
        canonical.push(vector);
    }
    if !symmetric {
        return Ok(canonical);
    }
    let mut out = Vec::with_capacity(count);
    for j in 0..count {
        let mut vector = vec![0.0; length];
        for (&k, source) in kept.iter().zip(&canonical) {
            let factor = vectors.get(j, k);
            for (target, &value) in vector.iter_mut().zip(source) {
                *target += factor * value;
            }
        }
        out.push(vector);
    }
    Ok(out)
}

/// Build and orthonormalise the internally contracted functions of a group,
/// with the IPEA shift among them when `canonical` asks for one
/// (`mrpt/ipea.rs`).
///
/// # Errors
/// Cancellation and eigensolver failures; an internal error if a function
/// leaves its group, which the operator table rules out.
pub(super) fn basis(
    ctx: &Ctx,
    frame: &Frame<'_>,
    primitives: &Primitives,
    group: &Group,
    threshold: f64,
    canonical: Option<&Canonical>,
) -> Result<Basis> {
    let list = products(frame, group);
    let length = group.span.len();
    let coincide = |labels: &[usize]| labels.len() == 2 && labels[0] == labels[1];
    let generators = canonical.and_then(|canonical| {
        ipea::generators(
            canonical,
            group.class,
            coincide(&group.holes),
            coincide(&group.particles),
            frame.layout.sector.alpha + frame.layout.sector.beta == 0,
        )
    });
    // Every function as built, for the generating functions of the shift.
    let mut listed = Vec::new();
    let mut raw = Vec::new();
    for product in &list {
        ctx.check_cancelled()?;
        let mut vector = vec![0.0; length];
        let mut put = |state: u64, value: f64| -> Result<()> {
            let at = frame
                .position(state)
                .filter(|at| group.span.contains(at))
                .ok_or_else(|| internal("an internally contracted function left its group"))?;
            vector[at - group.span.start] += value;
            Ok(())
        };
        let source = primitives.get(product.right);
        match product.left {
            None => {
                for &(state, coefficient) in source {
                    put(state, coefficient)?;
                }
            }
            Some((p, q)) => {
                for &(state, coefficient) in source {
                    for spin in 0..2 {
                        if let Some((without, first)) = ladder(state, 2 * q + spin, false)
                            && let Some((target, second)) = ladder(without, 2 * p + spin, true)
                        {
                            put(target, first * second * coefficient)?;
                        }
                    }
                }
            }
        }
        if generators.is_some() {
            listed.push(vector.clone());
        }
        let norm_squared = dot(&vector, &vector);
        if norm_squared > NORM_THRESHOLD {
            let scale = norm_squared.sqrt().recip();
            for x in &mut vector {
                *x *= scale;
            }
            raw.push(vector);
        }
    }
    let first = contract(ctx, &raw, length, threshold, false)?;
    let second = contract(ctx, &first, length, 0.5, true)?;
    let ipea = match &generators {
        Some(generators) => {
            let kept: Vec<&[f64]> = second.iter().map(Vec::as_slice).collect();
            Some(ipea::matrix(ctx, generators, &listed, &kept, threshold)?)
        }
        None => None,
    };
    Ok(Basis {
        kept: second.len(),
        generated: list.len(),
        length,
        vectors: second.concat(),
        ipea,
    })
}

//! Direct configuration interaction: the lowest states of a determinant
//! sector from products of the Hamiltonian with vectors, never its matrix.
//!
//! [`super::run`] holds the sector matrix, `64·D²` bytes at its admission,
//! and stops at [`super::MAX_DETERMINANTS`]. Here a state is a vector over
//! pairs of an alpha and a beta occupation string (the `strings` submodule),
//! the Hamiltonian is applied to it in the three parts of Olsen, Roos,
//! Jørgensen and Jensen from precomputed single-excitation lists (`sigma`),
//! and the lowest roots come from a block Davidson iteration with the
//! diagonal preconditioner and an in-place collapse (`davidson`). The
//! memory is [`SUBSPACE_PER_ROOT`] vectors and their products per root and
//! the string tables — [`workspace_bytes`] is the formula — so the ceiling
//! is the memory budget, not a constant.
//!
//! Everything returned is in the convention of the dense solver: the
//! determinant list is its ascending interleaved list and the coefficients
//! are in that order with its phases, so a [`Reference`] from either solver
//! is read by the same code. The densities (`density`) are contracted from
//! the same string tables in the conventions of
//! [`super::one_particle_density`] and
//! [`crate::casscf::two_particle_density`].
//!
//! The string tables and the product are also offered to code outside the
//! solver that works in one sector ([`shared`]): the particle-number-sector
//! simulator of `qemicore_estim` holds its states in this layout and evolves
//! them with this product.
//!
//! # What an iterative solver does not give
//!
//! The dense solver diagonalises completely; this one converges the roots
//! it is asked for to a residual norm of [`RESIDUAL_TOLERANCE`] and fails,
//! with the residuals, when [`MAX_ITERATIONS`] do not reach it. The start
//! vectors sit on the determinants of lowest diagonal energy with a fixed
//! small admixture over the whole sector, so that no root is excluded by
//! symmetry; that the iteration then converges to the *lowest* roots is the
//! ordinary behaviour of the method, not a theorem. Degenerate roots are
//! whatever orthonormal basis of their eigenspace the iteration ends on.
//!
//! # Spin
//!
//! A sector fixes `M_S`, not `S`. [`super::lowest_of_spin_with`] on this
//! route solves `H + μ (S² − S(S + 1))` with `μ =` [`SPIN_PENALTY`] and `S`
//! the spin the sector is high-spin for: the states of spin `S` keep their
//! energies and every other state rises by at least `2μ(S + 1)`, so they
//! are no longer interleaved with the wanted ones. The penalty decides only
//! how much work is done, not which states are returned: every converged
//! root has its `⟨S²⟩` measured (with `S²` diagonalised first within any
//! level of several roots, as the dense solver does), the roots of spin `S`
//! are kept with their energies as Rayleigh quotients of the unpenalised
//! Hamiltonian, and more roots are solved for until one more state of spin
//! `S` than asked for is in hand or the sector is exhausted. The lowest `k`
//! eigenvectors of the penalised operator that have spin `S` are the lowest
//! `k` eigenvectors of `H` with spin `S`, because on that spin the two
//! operators are equal.

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, linalg, workspace::Reservation};

use super::{
    DEGENERACY, OneParticleDensity, Reference, SPIN_TOLERANCE, Sector, SpinRoot, invalid, numeric,
    validate,
};
use crate::active::ActiveHamiltonian;

mod davidson;
mod density;
pub mod shared;
mod sigma;
mod strings;
#[cfg(test)]
mod tests;

pub use davidson::SUBSPACE_PER_ROOT;
use sigma::{Operator, Tables};
use strings::{Space, binomial};

/// Largest sector the direct solver addresses: a string-pair index is held
/// in 32 bits. Memory admission refuses long before this.
pub const MAX_DETERMINANTS: usize = u32::MAX as usize;

/// Largest Euclidean norm of the residual `H c − E c` of a converged root,
/// in the units of the Hamiltonian.
pub const RESIDUAL_TOLERANCE: f64 = 1e-10;

/// Davidson iterations allowed before the solve is declared unconverged.
pub const MAX_ITERATIONS: usize = 300;

/// `μ` of the spin penalty `μ (S² − S(S + 1))`, in the units of the
/// Hamiltonian.
pub const SPIN_PENALTY: f64 = 0.5;

/// Bytes of the string tables of `sector` over `orbitals`: per spin (once
/// when both have as many electrons) 4 a string and 14 an excitation, and
/// with `matrices` the same-spin Hamiltonian — 8 a row, 24 a stored element
/// (12 held, and as many again while the rows are gathered) at the bound of
/// `1 + k(m − k) + C(k, 2)·C(m − k, 2)` elements a row, and 576 a string of
/// assembly scratch (13 a string for each thread that assembles rows, so
/// what 44 threads hold).
fn table_bytes(orbitals: usize, sector: Sector, matrices: bool) -> Option<u128> {
    let m = orbitals;
    let spin = |k: usize| -> Option<u128> {
        let strings = binomial(m, k);
        let per = (k * (m - k + 1)) as u128;
        let mut bytes = strings
            .checked_mul(4)?
            .checked_add(strings.checked_mul(per)?.checked_mul(14)?)?;
        if matrices {
            let reach = 1 + (k * (m - k)) as u128 + binomial(k, 2) * binomial(m - k, 2);
            bytes = bytes
                .checked_add(strings.checked_add(1)?.checked_mul(8)?)?
                .checked_add(strings.checked_mul(reach)?.checked_mul(24)?)?
                .checked_add(strings.checked_mul(576)?)?;
        }
        Some(bytes)
    };
    let alpha = spin(sector.alpha)?;
    if sector.alpha == sector.beta {
        Some(alpha)
    } else {
        alpha.checked_add(spin(sector.beta)?)
    }
}

fn mebibytes(bytes: Option<u128>) -> Result<u64> {
    bytes
        .and_then(|x| x.checked_add(4096 + (1 << 20) - 1))
        .map(|x| (x >> 20) << 20)
        .and_then(|x| u64::try_from(x).ok())
        .ok_or_else(|| invalid("workspace byte count overflow"))
}

/// The sector's dimension, admitted for this solver.
fn dimension(orbitals: usize, sector: Sector) -> Result<u128> {
    let d = super::sector_dimension(orbitals, sector)?;
    if d > MAX_DETERMINANTS as u128 {
        return Err(QError::Unsupported {
            what: format!(
                "a determinant sector of {d}; the direct configuration solver addresses at \
                 most {MAX_DETERMINANTS}"
            ),
            hint: Some("a smaller active space, or selected CI in fixed orbitals".into()),
        });
    }
    Ok(d)
}

/// Peak admission of a direct solve for `roots` roots of a sector of `D`
/// determinants over `m` orbitals:
///
/// ```text
/// 8·D·(2·SUBSPACE_PER_ROOT·roots + 2) + tables + 24·m⁴ + 4096,
/// ```
///
/// rounded up to a mebibyte. The vectors are the subspace and its products,
/// one residual and the diagonal; `tables` is the string tables with the
/// same-spin matrices (see the module source for its terms); `24·m⁴` is the
/// mixed-spin integrals of the Hamiltonian, the penalised Hamiltonian and
/// `S²`. The returned references — a coefficient vector and a determinant
/// list each — replace the subspace at the end and are the caller's
/// afterwards, as with the dense solver. A spin-targeted solve for `k`
/// states asks for `k + 1` roots, or more when states of another spin
/// intervene.
///
/// # Errors
/// [`QError::InvalidInput`] for an impossible sector or an overflowing
/// count; [`QError::Unsupported`] above [`MAX_DETERMINANTS`].
pub fn workspace_bytes(orbitals: usize, sector: Sector, roots: usize) -> Result<u64> {
    let d = dimension(orbitals, sector)?;
    let vectors = (2 * SUBSPACE_PER_ROOT * roots + 2) as u128;
    let m = orbitals as u128;
    mebibytes(
        d.checked_mul(8)
            .and_then(|x| x.checked_mul(vectors))
            .and_then(|x| x.checked_add(table_bytes(orbitals, sector, true)?))
            .and_then(|x| x.checked_add(24 * m.pow(4))),
    )
}

/// Peak admission of a density contraction on this route:
/// `16·D + tables + (BLOCKS + 2)·8·(m⁴ + m²) + 4096` bytes rounded up to a
/// mebibyte — the vector in the string-pair layout and one product, the
/// string tables without the same-spin matrices, and one set of
/// accumulators for each of the 64 blocks the contraction is summed in.
///
/// # Errors
/// As [`workspace_bytes`].
pub fn density_workspace_bytes(orbitals: usize, sector: Sector) -> Result<u64> {
    let d = dimension(orbitals, sector)?;
    let m = orbitals as u128;
    mebibytes(
        d.checked_mul(16)
            .and_then(|x| x.checked_add(table_bytes(orbitals, sector, false)?))
            .and_then(|x| x.checked_add((density::BLOCKS as u128 + 2) * 8 * (m.pow(4) + m * m))),
    )
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0;
    for (x, y) in a.iter().zip(b) {
        acc += x * y;
    }
    acc
}

/// The record of the unit vector `vector` (string-pair layout) as an
/// eigenvector of `operator`: its Rayleigh quotient and measured residual.
fn record(
    ctx: &Ctx,
    space: &Space,
    operator: &Operator<'_>,
    core_energy: f64,
    determinants: &[u64],
    vector: &[f64],
    scratch: &mut [f64],
) -> Result<Reference> {
    operator.apply(ctx, vector, scratch)?;
    let norm = dot(vector, vector);
    let active_energy = dot(vector, scratch) / norm;
    let mut residual = 0.0_f64;
    for (&applied, &c) in scratch.iter().zip(vector) {
        residual = residual.hypot(applied - active_energy * c);
    }
    let energy = active_energy + core_energy;
    let norm_error = (norm - 1.0).abs();
    if ![active_energy, energy, residual, norm_error]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(numeric("nonfinite energy or eigenpair diagnostics"));
    }
    Ok(Reference {
        active_energy,
        energy,
        determinants: determinants.to_vec(),
        coefficients: space.ordered(vector),
        residual_norm: residual,
        norm_error,
    })
}

/// The `count` lowest eigenpairs of `h` in `sector`, ascending, of whatever
/// spin, by the direct solver: [`super::roots`] without the matrix, each
/// root converged to [`RESIDUAL_TOLERANCE`] and returned in the dense
/// solver's determinant order and phase convention.
///
/// # Errors
/// [`QError::InvalidInput`] for a Hamiltonian [`super::run`] refuses, an
/// impossible sector, zero roots or more roots than the sector holds;
/// [`QError::Unsupported`] above [`MAX_DETERMINANTS`];
/// [`QError::MemoryExceeded`] when [`workspace_bytes`] does not fit the
/// budget; [`QError::Numeric`] when [`MAX_ITERATIONS`] Davidson iterations
/// leave a residual above the tolerance or the subspace stops growing, with
/// the residual norms; cancellation.
pub fn solve_roots(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    sector: Sector,
    count: usize,
) -> Result<Vec<Reference>> {
    ctx.check_cancelled()?;
    let n = h.one_body.rows();
    let d = dimension(n, sector)?;
    if count == 0 || count as u128 > d {
        return Err(invalid(
            "root count must be between one and the sector dimension",
        ));
    }
    let _memory = Reservation::new(ctx, workspace_bytes(n, sector, count)?)?;
    validate(ctx, h)?;
    let space = Space::new(n, sector, true)?;
    let tables = Tables::new(ctx, &space, h)?;
    let operator = Operator::hamiltonian(&space, &tables, h, 0.0);
    let diagonal = operator.diagonal();
    let found = davidson::solve(
        ctx,
        &operator,
        &diagonal,
        count,
        Vec::new(),
        RESIDUAL_TOLERANCE,
        MAX_ITERATIONS,
    )?;
    drop(diagonal);
    let determinants = space.determinants();
    let mut scratch = vec![0.0; space.dimension()];
    let mut out = Vec::with_capacity(count);
    for vector in found.vectors {
        ctx.check_cancelled()?;
        out.push(record(
            ctx,
            &space,
            &operator,
            h.core_energy,
            &determinants,
            &vector,
            &mut scratch,
        )?);
    }
    out.sort_by(|a, b| a.active_energy.total_cmp(&b.active_energy));
    Ok(out)
}

/// One converged root, classified.
struct Classified {
    /// Rayleigh quotient of the unpenalised Hamiltonian.
    energy: f64,
    spin_squared: f64,
    vector: Vec<f64>,
}

/// The roots of the penalised operator as spin eigenstates: `S²` measured,
/// and diagonalised first within every level of several roots.
fn classify(
    ctx: &Ctx,
    plain: &Operator<'_>,
    spin: &Operator<'_>,
    values: &[f64],
    mut vectors: Vec<Vec<f64>>,
    scratch: &mut [f64],
) -> Result<Vec<Classified>> {
    let count = vectors.len();
    let mut out = Vec::with_capacity(count);
    let mut first = 0;
    while first < count {
        ctx.check_cancelled()?;
        let mut last = first + 1;
        while last < count && values[last] - values[first] <= DEGENERACY {
            last += 1;
        }
        let size = last - first;
        let mut level: Vec<Vec<f64>> = vectors[first..last]
            .iter_mut()
            .map(std::mem::take)
            .collect();
        let mut measured = vec![0.0; size];
        if size == 1 {
            spin.apply(ctx, &level[0], scratch)?;
            measured[0] = dot(&level[0], scratch);
        } else {
            let mut matrix = Matrix::square(size);
            for a in 0..size {
                spin.apply(ctx, &level[a], scratch)?;
                for (b, other) in level.iter().enumerate() {
                    matrix.set(b, a, dot(other, scratch));
                }
            }
            for a in 0..size {
                for b in 0..a {
                    let mean = 0.5 * matrix.get(a, b) + 0.5 * matrix.get(b, a);
                    matrix.set(a, b, mean);
                    matrix.set(b, a, mean);
                }
            }
            let (eigen, rotation) = linalg::eigh(ctx, &matrix)?;
            let length = scratch.len();
            let mut rotated = vec![vec![0.0; length]; size];
            for (j, target) in rotated.iter_mut().enumerate() {
                for (a, source) in level.iter().enumerate() {
                    let weight = rotation.get(a, j);
                    for (t, x) in target.iter_mut().zip(source) {
                        *t += weight * x;
                    }
                }
            }
            level = rotated;
            measured = eigen;
        }
        for (vector, spin_squared) in level.into_iter().zip(measured) {
            plain.apply(ctx, &vector, scratch)?;
            let energy = dot(&vector, scratch) / dot(&vector, &vector);
            out.push(Classified {
                energy,
                spin_squared,
                vector,
            });
        }
        first = last;
    }
    Ok(out)
}

/// The `count` lowest roots of `h` in `sector` of the spin the sector is
/// high-spin for ([module docs](self)).
#[expect(
    clippy::too_many_lines,
    reason = "the solve, the classification, the escalation and the dense solver's refusals, \
              in the order they happen"
)]
pub(super) fn lowest_of_spin(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    sector: Sector,
    count: usize,
) -> Result<Vec<SpinRoot>> {
    ctx.check_cancelled()?;
    let n = h.one_body.rows();
    let d = dimension(n, sector)?;
    if count == 0 {
        return Err(invalid("at least one root is needed"));
    }
    let d = usize::try_from(d).map_err(|_| invalid("sector dimension overflow"))?;
    let mut want = count.saturating_add(1).min(d);
    let mut reserved = workspace_bytes(n, sector, want)?;
    let mut memory = vec![Reservation::new(ctx, reserved)?];
    validate(ctx, h)?;
    let space = Space::new(n, sector, true)?;
    let tables = Tables::new(ctx, &space, h)?;
    let plain = Operator::hamiltonian(&space, &tables, h, 0.0);
    let penalised = Operator::hamiltonian(&space, &tables, h, SPIN_PENALTY);
    let spin_operator = Operator::spin_squared(&space);
    let diagonal = penalised.diagonal();
    let spin = 0.5 * sector.alpha.abs_diff(sector.beta) as f64;
    let target = spin * (spin + 1.0);
    // A spin value S' ≥ S has S'(S' + 1) on the half-integer ladder above S.
    let allowed = |s2: f64| {
        let s = 0.5 * ((1.0 + 4.0 * s2.max(0.0)).sqrt() - 1.0);
        let nearest = spin + (s - spin).round().max(0.0);
        (s2 - nearest * (nearest + 1.0)).abs() <= SPIN_TOLERANCE
    };
    let mut scratch = vec![0.0; d];
    let mut guesses: Vec<Vec<f64>> = Vec::new();
    let kept = loop {
        let found = davidson::solve(
            ctx,
            &penalised,
            &diagonal,
            want,
            std::mem::take(&mut guesses),
            RESIDUAL_TOLERANCE,
            MAX_ITERATIONS,
        )?;
        let states = classify(
            ctx,
            &plain,
            &spin_operator,
            &found.values,
            found.vectors,
            &mut scratch,
        )?;
        if let Some(state) = states.iter().find(|state| !allowed(state.spin_squared)) {
            return Err(numeric(&format!(
                "a root of the sector is not a spin eigenstate: <S^2> = {:.9}, between the \
                 values of two multiplicities; levels of different spin lie closer than the \
                 {DEGENERACY:e} Eh that groups a level",
                state.spin_squared
            )));
        }
        let of_spin = states
            .iter()
            .filter(|state| (state.spin_squared - target).abs() <= SPIN_TOLERANCE)
            .count();
        if of_spin > count || want == d {
            let mut kept: Vec<Classified> = states
                .into_iter()
                .filter(|state| (state.spin_squared - target).abs() <= SPIN_TOLERANCE)
                .collect();
            kept.sort_by(|a, b| a.energy.total_cmp(&b.energy));
            break kept;
        }
        // States of another spin took the places: ask for as many more.
        want = (want + count + 1 - of_spin).min(d);
        let needed = workspace_bytes(n, sector, want)?;
        memory.push(Reservation::new(ctx, needed.saturating_sub(reserved))?);
        reserved = reserved.max(needed);
        guesses = states.into_iter().map(|state| state.vector).collect();
    };
    drop(diagonal);
    if kept.len() < count {
        return Err(invalid(&format!(
            "the sector holds {} states of spin S = {spin}; {count} were asked for",
            kept.len()
        )));
    }
    // Levels as the dense solver walks them: a level is every state within
    // DEGENERACY of its lowest, and the count may not end inside one.
    let complete = want == d;
    let mut first = 0;
    while first < count {
        let mut last = first + 1;
        while last < kept.len() && kept[last].energy - kept[first].energy <= DEGENERACY {
            last += 1;
        }
        if last > count {
            let open = last == kept.len() && !complete;
            let qualifier = if open { "at least " } else { "" };
            return Err(QError::Unsupported {
                what: format!(
                    "{count} states of spin S = {spin}: the last falls inside a level of \
                     {qualifier}{} degenerate states of that spin (within {DEGENERACY:e} Eh), \
                     and which of them would be taken is the eigensolver's choice",
                    last - first
                ),
                hint: Some(format!(
                    "take the whole level: {first} or {qualifier}{last} states"
                )),
            });
        }
        first = last;
    }
    let determinants = space.determinants();
    let mut out = Vec::with_capacity(count);
    for state in kept.into_iter().take(count) {
        ctx.check_cancelled()?;
        out.push(SpinRoot {
            reference: record(
                ctx,
                &space,
                &plain,
                h.core_energy,
                &determinants,
                &state.vector,
                &mut scratch,
            )?,
            spin_squared: state.spin_squared,
        });
    }
    drop(memory);
    Ok(out)
}

/// `H c` for the Hamiltonian `h` and a vector over the determinants of
/// `sector` in the dense solver's order — one product of the direct
/// solver, exposed so it can be compared with a matrix.
///
/// # Errors
/// [`QError::InvalidInput`] for a Hamiltonian [`super::run`] refuses or a
/// vector that is not the sector's length; memory admission; cancellation.
pub fn hamiltonian_product(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    sector: Sector,
    vector: &[f64],
) -> Result<Vec<f64>> {
    ctx.check_cancelled()?;
    let n = h.one_body.rows();
    let d = dimension(n, sector)?;
    if vector.len() as u128 != d {
        return Err(invalid("the vector does not have the sector's length"));
    }
    let _memory = Reservation::new(ctx, workspace_bytes(n, sector, 1)?)?;
    validate(ctx, h)?;
    let space = Space::new(n, sector, true)?;
    let tables = Tables::new(ctx, &space, h)?;
    let operator = Operator::hamiltonian(&space, &tables, h, 0.0);
    let paired = space.paired(vector);
    let mut product = vec![0.0; paired.len()];
    operator.apply(ctx, &paired, &mut product)?;
    Ok(space.ordered(&product))
}

/// The space of `sector` and the vector of `reference` in its layout, after
/// the checks the dense contractions make: the complete ascending
/// determinant list, finite amplitudes, unit norm to `1e-10`.
fn admitted(
    orbitals: usize,
    sector: Sector,
    reference: &Reference,
    excitations: bool,
) -> Result<(Space, Vec<f64>)> {
    let space = Space::new(orbitals, sector, excitations)?;
    if reference.coefficients.len() != space.dimension() || !space.lists(&reference.determinants) {
        return Err(invalid(
            "density determinant list does not match the declared sector",
        ));
    }
    let mut norm = 0.0;
    for &coefficient in &reference.coefficients {
        if !coefficient.is_finite() {
            return Err(invalid("density amplitudes must be finite"));
        }
        norm += coefficient * coefficient;
    }
    if !norm.is_finite() || (norm - 1.0).abs() > 1e-10 {
        return Err(invalid(
            "density amplitudes must have unit squared norm within 1e-10",
        ));
    }
    let paired = space.paired(&reference.coefficients);
    Ok((space, paired))
}

/// [`super::one_particle_density`] from the string tables.
pub(super) fn one_particle_density(
    ctx: &Ctx,
    orbitals: usize,
    sector: Sector,
    reference: &Reference,
) -> Result<OneParticleDensity> {
    ctx.check_cancelled()?;
    let _memory = Reservation::new(ctx, density_workspace_bytes(orbitals, sector)?)?;
    let (space, paired) = admitted(orbitals, sector, reference, true)?;
    let [alpha, beta] = density::one_body(ctx, &space, &paired)?;
    if alpha.iter().chain(&beta).any(|value| !value.is_finite()) {
        return Err(numeric("nonfinite density contraction"));
    }
    // The sums hold ⟨E_qp⟩ = D[p, q] at p·m + q.
    let block = |flat: &[f64]| {
        let mut matrix = Matrix::square(orbitals);
        for p in 0..orbitals {
            for q in 0..orbitals {
                matrix.set(p, q, flat[p * orbitals + q]);
            }
        }
        matrix
    };
    Ok(OneParticleDensity {
        alpha: block(&alpha),
        beta: block(&beta),
    })
}

/// [`crate::casscf::two_particle_density`] from the string tables.
pub(crate) fn two_particle_density(
    ctx: &Ctx,
    orbitals: usize,
    sector: Sector,
    reference: &Reference,
) -> Result<Vec<f64>> {
    ctx.check_cancelled()?;
    let _memory = Reservation::new(ctx, density_workspace_bytes(orbitals, sector)?)?;
    let (space, paired) = admitted(orbitals, sector, reference, true)?;
    let gamma = density::two_body(ctx, &space, &paired)?;
    if gamma.iter().any(|value| !value.is_finite()) {
        return Err(numeric("nonfinite density contraction"));
    }
    Ok(gamma)
}

/// `⟨Ψ|S²|Ψ⟩` of `reference` from the string tables.
pub(super) fn spin_squared(
    ctx: &Ctx,
    orbitals: usize,
    sector: Sector,
    reference: &Reference,
) -> Result<f64> {
    ctx.check_cancelled()?;
    let _memory = Reservation::new(ctx, density_workspace_bytes(orbitals, sector)?)?;
    let (space, paired) = admitted(orbitals, sector, reference, true)?;
    let operator = Operator::spin_squared(&space);
    let mut product = vec![0.0; paired.len()];
    operator.apply(ctx, &paired, &mut product)?;
    let value = dot(&paired, &product);
    if value.is_finite() {
        Ok(value)
    } else {
        Err(numeric("the spin expectation value is not finite"))
    }
}

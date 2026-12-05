//! Active-space operations on orbital-pair factors, with no full AO tensor.
//!
//! `(pq|rs) = Σ_L W^L_pq W^L_rs`. Core folding and the outside-correlation
//! diagnostic stream these products in factor order. Natural selection keeps
//! the MP2 amplitudes (`o²v²`), but never the AO or full MO four-index array.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use rayon::prelude::*;

use super::{ActiveSpace, NaturalOrbitals};

/// A core-embedded Hamiltonian retaining its two-body factors.
#[derive(Debug)]
pub struct Hamiltonian {
    /// Active one-body operator, including the frozen-core mean field.
    pub one_body: Matrix<f64>,
    /// Active slices of the factors; recompress before costing their rank.
    pub vectors: Vec<Matrix<f64>>,
    /// Electronic frozen-core energy, excluding nuclear repulsion.
    pub core_energy: f64,
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "active.factorized".into(),
        message: message.into(),
    }
}

fn validate(ctx: &Ctx, vectors: &[Matrix<f64>], n: usize) -> Result<()> {
    for vector in vectors {
        ctx.check_cancelled()?;
        if vector.rows() != n
            || vector.cols() != n
            || vector.as_slice().iter().any(|x| !x.is_finite())
        {
            return Err(invalid(
                "expected finite square factors matching the orbital count",
            ));
        }
        for p in 0..n {
            for q in 0..p {
                let (a, b) = (vector.get(p, q), vector.get(q, p));
                if (a - b).abs() > 1e-10 * (1.0 + a.abs().max(b.abs())) {
                    return Err(invalid("orbital-pair factors must be symmetric"));
                }
            }
        }
    }
    Ok(())
}

fn validate_space(space: &ActiveSpace, n: usize) -> Result<()> {
    let mut seen = std::collections::BTreeSet::new();
    if space
        .core
        .iter()
        .chain(&space.active)
        .any(|&i| i >= n || !seen.insert(i))
        || !space.electrons.is_multiple_of(2)
        || space.electrons / 2 > space.orbitals()
    {
        return Err(invalid(
            "core and active indices must be distinct and in range, with a valid paired electron count",
        ));
    }
    Ok(())
}

fn integral(vectors: &[Matrix<f64>], p: usize, q: usize, r: usize, s: usize) -> f64 {
    let mut value = 0.0;
    for vector in vectors {
        value += vector.get(p, q) * vector.get(r, s);
    }
    value
}

/// Fold doubly occupied core orbitals into the active Hamiltonian.
/// Inputs are in one common MO basis; output memory is checked before allocation.
///
/// # Errors
/// Refuses malformed factors or spaces, and propagates memory/cancellation errors.
pub fn hamiltonian(
    ctx: &Ctx,
    one_body: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    space: &ActiveSpace,
) -> Result<Hamiltonian> {
    ctx.check_cancelled()?;
    let n = one_body.rows();
    if one_body.cols() != n || one_body.as_slice().iter().any(|x| !x.is_finite()) {
        return Err(invalid("expected a finite square one-body operator"));
    }
    validate(ctx, vectors, n)?;
    validate_space(space, n)?;
    let m = space.orbitals();
    let bytes = (m as u64)
        .saturating_mul(m as u64)
        .saturating_mul(vectors.len() as u64 + 1)
        .saturating_mul(8);
    ctx.memory().check(bytes)?;
    let mut core_energy = 0.0;
    for &c in &space.core {
        ctx.check_cancelled()?;
        core_energy += 2.0 * one_body.get(c, c);
        for &d in &space.core {
            core_energy += 2.0 * integral(vectors, c, c, d, d) - integral(vectors, c, d, d, c);
        }
    }
    let mut active_one = Matrix::zeros(m, m);
    for (p, &pp) in space.active.iter().enumerate() {
        ctx.check_cancelled()?;
        for (q, &qq) in space.active.iter().enumerate() {
            let mut value = one_body.get(pp, qq);
            for &c in &space.core {
                value += 2.0 * integral(vectors, pp, qq, c, c) - integral(vectors, pp, c, c, qq);
            }
            active_one.set(p, q, value);
        }
    }
    let mut active_vectors = Vec::with_capacity(vectors.len());
    for vector in vectors {
        ctx.check_cancelled()?;
        let mut active = Matrix::zeros(m, m);
        for (p, &pp) in space.active.iter().enumerate() {
            for (q, &qq) in space.active.iter().enumerate() {
                active.set(p, q, vector.get(pp, qq));
            }
        }
        active_vectors.push(active);
    }
    Ok(Hamiltonian {
        one_body: active_one,
        vectors: active_vectors,
        core_energy,
    })
}

/// MP2 natural orbitals from factors in the reference's canonical MO basis.
/// Reuses the dense path's density construction, without materializing `(ia|jb)`.
///
/// # Errors
/// Refuses inconsistent references, non-finite factors or nonnegative gaps;
/// propagates memory admission and cancellation failures.
pub fn natural_orbitals(
    ctx: &Ctx,
    vectors: &[Matrix<f64>],
    coefficients: &Matrix<f64>,
    energies: &[f64],
    occupied: usize,
) -> Result<NaturalOrbitals> {
    ctx.check_cancelled()?;
    let n = coefficients.cols();
    validate(ctx, vectors, n)?;
    if occupied == 0 || occupied >= n || energies.len() != n {
        return Err(invalid(
            "natural selection needs occupied and virtual canonical orbitals",
        ));
    }
    super::natural_orbitals_with(ctx, coefficients, energies, occupied, 0, |i, a, j, b| {
        integral(vectors, i, occupied + a, j, occupied + b)
    })
}

/// Occupied partners `j` whose `(ia|jb)` blocks one wave of
/// [`correlation_outside`] holds.
pub const OUTSIDE_WAVE: usize = 16;

/// MP2 correlation outside a canonical window, streaming factor contractions.
/// For rotated selections, pass the canonical window of the same size, as the
/// dense diagnostic does. This is a heuristic, not a truncation bound.
///
/// For an occupied `i`, the blocks `V_j[a, b] = Σ_L W^L_ia W^L_jb` of a wave
/// of [`OUTSIDE_WAVE`] partners are formed a partner a thread, each element
/// the sum over the factors in their order, and the pair energies are then
/// added in the order `j, a, b`: the result is the element-by-element sweep's
/// to the bit, at every thread count (2026-12-03; that sweep walked every
/// factor for every `(i, a, j, b)` twice, serially, and is what still runs
/// when the budget has no room for a wave of blocks, which is not required).
///
/// # Errors
/// Refuses inconsistent dimensions, invalid spaces or nonnegative/non-finite
/// energy denominators or nonfinite diagnostic arithmetic; propagates cancellation.
pub fn correlation_outside(
    ctx: &Ctx,
    vectors: &[Matrix<f64>],
    energies: &[f64],
    occupied: usize,
    space: &ActiveSpace,
) -> Result<f64> {
    ctx.check_cancelled()?;
    let n = energies.len();
    validate(ctx, vectors, n)?;
    validate_space(space, n)?;
    if occupied > n || energies.iter().any(|x| !x.is_finite()) {
        return Err(invalid(
            "invalid canonical orbital energies or occupied count",
        ));
    }
    let virtuals = n - occupied;
    let wave = OUTSIDE_WAVE.min(occupied);
    let block = virtuals * virtuals;
    // One row of every factor for `i`, and a wave of blocks.
    let workspace = vectors
        .len()
        .checked_mul(virtuals)
        .and_then(|left| wave.checked_mul(block)?.checked_add(left))
        .and_then(|values| values.checked_mul(8))
        .and_then(|bytes| u64::try_from(bytes).ok());
    let held = match workspace {
        Some(bytes) if block > 0 && wave > 0 => {
            qemicore_tensor::workspace::Reservation::new(ctx, bytes).ok()
        }
        _ => None,
    };
    if held.is_none() {
        return outside_by_elements(ctx, vectors, energies, occupied, space);
    }
    let mut active = vec![false; n];
    for &orbital in &space.active {
        active[orbital] = true;
    }
    let mut left = vec![0.0; vectors.len() * virtuals];
    let mut blocks = vec![0.0; wave * block];
    let mut total = 0.0;
    let mut inside = 0.0;
    for i in 0..occupied {
        ctx.check_cancelled()?;
        for (vector, row) in vectors.iter().zip(left.chunks_exact_mut(virtuals)) {
            for (a, slot) in row.iter_mut().enumerate() {
                *slot = vector.get(i, occupied + a);
            }
        }
        for first in (0..occupied).step_by(wave) {
            let count = wave.min(occupied - first);
            blocks[..count * block]
                .par_chunks_mut(block)
                .enumerate()
                .try_for_each(|(offset, values)| -> Result<()> {
                    ctx.check_cancelled()?;
                    let j = first + offset;
                    values.fill(0.0);
                    let mut right = vec![0.0; virtuals];
                    for (vector, row) in vectors.iter().zip(left.chunks_exact(virtuals)) {
                        for (b, slot) in right.iter_mut().enumerate() {
                            *slot = vector.get(j, occupied + b);
                        }
                        for (line, &w_ia) in values.chunks_exact_mut(virtuals).zip(row) {
                            for (value, &w_jb) in line.iter_mut().zip(&right) {
                                *value += w_ia * w_jb;
                            }
                        }
                    }
                    Ok(())
                })?;
            for (offset, values) in blocks[..count * block].chunks_exact(block).enumerate() {
                ctx.check_cancelled()?;
                let j = first + offset;
                for a in 0..virtuals {
                    for b in 0..virtuals {
                        let denominator = energies[i] + energies[j]
                            - energies[occupied + a]
                            - energies[occupied + b];
                        if !denominator.is_finite() || denominator >= 0.0 {
                            return Err(QError::Numeric {
                                operation: "correlation_outside".into(),
                                message: "the reference is not a finite, gapped ground state"
                                    .into(),
                            });
                        }
                        // (ia|jb) and (ib|ja), the latter the transposed element.
                        let direct = values[a * virtuals + b];
                        let term = super::finite_outside(
                            direct * (2.0 * direct - values[b * virtuals + a]) / denominator,
                        )?;
                        total = super::finite_outside(total + term)?;
                        if active[i] && active[j] && active[occupied + a] && active[occupied + b] {
                            inside = super::finite_outside(inside + term)?;
                        }
                    }
                }
            }
        }
    }
    ctx.check_cancelled()?;
    super::finite_outside(total - inside)
}

/// [`correlation_outside`] an element at a time, with no workspace: what it
/// is under a budget with no room for a wave of blocks, and its reference.
fn outside_by_elements(
    ctx: &Ctx,
    vectors: &[Matrix<f64>],
    energies: &[f64],
    occupied: usize,
    space: &ActiveSpace,
) -> Result<f64> {
    let n = energies.len();
    let mut total = 0.0;
    let mut inside = 0.0;
    for i in 0..occupied {
        ctx.check_cancelled()?;
        for j in 0..occupied {
            ctx.check_cancelled()?;
            for a in occupied..n {
                for b in occupied..n {
                    let denominator = energies[i] + energies[j] - energies[a] - energies[b];
                    if !denominator.is_finite() || denominator >= 0.0 {
                        return Err(QError::Numeric {
                            operation: "correlation_outside".into(),
                            message: "the reference is not a finite, gapped ground state".into(),
                        });
                    }
                    let direct = integral(vectors, i, a, j, b);
                    let term = super::finite_outside(
                        direct * (2.0 * direct - integral(vectors, i, b, j, a)) / denominator,
                    )?;
                    total = super::finite_outside(total + term)?;
                    if [i, j, a, b].iter().all(|k| space.active.contains(k)) {
                        inside = super::finite_outside(inside + term)?;
                    }
                }
            }
        }
    }
    ctx.check_cancelled()?;
    super::finite_outside(total - inside)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn factors(n: usize) -> Vec<Matrix<f64>> {
        (0..3)
            .map(|l| {
                let mut w = Matrix::zeros(n, n);
                for p in 0..n {
                    for q in 0..n {
                        w.set(
                            p,
                            q,
                            0.03 * f64::from(
                                u32::try_from((p + 1) * (q + 1) + l * (p + q + 2))
                                    .expect("small index"),
                            ),
                        );
                    }
                }
                w
            })
            .collect()
    }

    #[test]
    fn core_folding_naturals_and_outside_match_dense_contractions() {
        let ctx = Ctx::new();
        let n = 4;
        let vectors = factors(n);
        let mut eri = vec![0.0; n * n * n * n];
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        eri[((p * n + q) * n + r) * n + s] = integral(&vectors, p, q, r, s);
                    }
                }
            }
        }
        let c = Matrix::identity(n);
        let energies = [-1.5, -0.8, 0.3, 0.9];
        let mut h = Matrix::identity(n);
        h.set(0, 0, -2.0);
        let space = super::super::window(2, n, 2, 2).expect("space");
        let dense = super::super::hamiltonian(&ctx, &h, &eri, &c, &space).expect("dense");
        let projected = hamiltonian(&ctx, &h, &vectors, &space).expect("factors");
        assert!((dense.core_energy - projected.core_energy).abs() < 1e-12);
        for p in 0..2 {
            for q in 0..2 {
                assert!((dense.one_body.get(p, q) - projected.one_body.get(p, q)).abs() < 1e-12);
                for r in 0..2 {
                    for s in 0..2 {
                        assert!(
                            (dense.two_body[((p * 2 + q) * 2 + r) * 2 + s]
                                - integral(&projected.vectors, p, q, r, s))
                            .abs()
                                < 1e-12
                        );
                    }
                }
            }
        }
        let a =
            super::super::natural_orbitals(&ctx, &eri, &c, &energies, 2).expect("dense naturals");
        let b = natural_orbitals(&ctx, &vectors, &c, &energies, 2).expect("factor naturals");
        for (x, y) in a.occupations.iter().zip(&b.occupations) {
            assert!((x - y).abs() < 1e-12);
        }
        for (x, y) in a
            .coefficients
            .as_slice()
            .iter()
            .zip(b.coefficients.as_slice())
        {
            assert!((x.abs() - y.abs()).abs() < 1e-10);
        }
        let a = super::super::correlation_outside(&ctx, &eri, &c, &energies, 2, &space)
            .expect("dense outside");
        let b = correlation_outside(&ctx, &vectors, &energies, 2, &space).expect("factor outside");
        assert!((a - b).abs() < 1e-12);
        let full = super::super::window(2, n, 4, 4).expect("full space");
        assert_eq!(
            correlation_outside(&ctx, &vectors, &energies, 2, &full)
                .expect("zero outside")
                .to_bits(),
            0.0_f64.to_bits()
        );
    }

    #[test]
    fn invalid_inputs_and_large_amplitudes_are_refused() {
        let ctx = Ctx::new();
        let h = Matrix::identity(4);
        let mut vectors = factors(4);
        let mut space = super::super::window(2, 4, 2, 2).expect("space");
        space.core.push(1); // Overlap with the active space.
        assert!(hamiltonian(&ctx, &h, &vectors, &space).is_err());
        vectors[0].set(0, 1, f64::NAN);
        assert!(natural_orbitals(&ctx, &vectors, &h, &[-1.0, -0.5, 0.2, 0.5], 2).is_err());
        let limit = Ctx::new().with_memory_limit(2 << 20);
        let large = Matrix::identity(256);
        let energies: Vec<f64> = (0..256).map(|i| f64::from(i) - 128.0).collect();
        let error = natural_orbitals(&limit, &[], &large, &energies, 128)
            .expect_err("amplitudes do not fit");
        assert_eq!(error.code(), "MEM_EXCEEDED");
        assert_eq!(
            limit.memory().used(),
            0,
            "a refusal must not leak a reservation"
        );
    }
    #[test]
    fn the_blocked_outside_correlation_is_the_element_sweep_to_the_bit() {
        // 5 occupied and 19 virtual orbitals with 7 factors: more partners
        // than a thread count, fewer than a wave; and 40 occupied, so that a
        // wave is full and the last one short.
        for (occupied, virtuals) in [(5usize, 19usize), (40, 3)] {
            let n = occupied + virtuals;
            let mut state = 0x2545_f491_4f6c_dd1d_u64;
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            };
            let vectors: Vec<Matrix<f64>> = (0..7)
                .map(|_| {
                    let mut w = Matrix::zeros(n, n);
                    for p in 0..n {
                        for q in 0..=p {
                            let value = next();
                            w.set(p, q, value);
                            w.set(q, p, value);
                        }
                    }
                    w
                })
                .collect();
            let energies: Vec<f64> = (0..n)
                .map(|p| if p < occupied { -2.0 } else { 1.0 } + 0.01 * p as f64)
                .collect();
            let space = super::super::window(occupied, n, 4, 4).expect("window");
            let ctx = Ctx::new();
            let reference =
                outside_by_elements(&ctx, &vectors, &energies, occupied, &space).expect("sweep");
            assert!(reference.abs() > 1e-6);
            let blocked =
                correlation_outside(&ctx, &vectors, &energies, occupied, &space).expect("blocks");
            assert_eq!(blocked.to_bits(), reference.to_bits());
            assert_eq!(ctx.memory().used(), 0);
            for threads in [1, 3] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("pool");
                let found = pool
                    .install(|| correlation_outside(&ctx, &vectors, &energies, occupied, &space))
                    .expect("blocks");
                assert_eq!(found.to_bits(), reference.to_bits());
            }
            // No room for a wave: the sweep itself, and nothing refused.
            let tight = Ctx::new().with_memory_limit(64);
            let found = correlation_outside(&tight, &vectors, &energies, occupied, &space)
                .expect("no workspace is required");
            assert_eq!(found.to_bits(), reference.to_bits());
        }
    }
}

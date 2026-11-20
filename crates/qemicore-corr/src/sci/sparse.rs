//! The Hamiltonian in a selected determinant space, stored sparse and grown
//! as the space grows, and the Davidson solver for its lowest eigenpair.
//!
//! Rows are kept in the order determinants were selected, so adding
//! determinants appends rows and appends to existing rows without moving
//! anything. A new row needs the earlier determinants it is connected to —
//! those differing from it in at most four spin orbitals — and finds them
//! through the α and β occupation strings of the space, by the index of
//! [`super::strings`]: each row costs the determinants that share one of its
//! strings, plus those of the α strings one excitation away. A search that
//! compared every pair of determinants, `D²/2` tests, built the same matrix
//! to the bit and was never faster; removed 2026-11-18.
//!
//! A row is stored by ascending column. Both triangles are stored: that
//! doubles the memory and lets the product with a vector be computed row by
//! row into disjoint outputs, in a fixed summation order, on any number of
//! threads.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use qemicore_tensor::workspace::Reservation;
use rayon::prelude::*;

use super::slater::Integrals;
use super::strings::Index;

/// Rows compared with their predecessors between two admissions of the
/// storage they produced. Independent of the thread count.
const ROW_CHUNK: usize = 512;

/// Largest Davidson subspace before it is collapsed to the current vector.
pub(super) const MAX_SUBSPACE: usize = 24;

/// Bytes one stored off-diagonal entry occupies.
const ENTRY_BYTES: u64 = size_of::<(u32, f64)>() as u64;

/// Bytes admitted for `rows` rows holding `lower` off-diagonal entries in
/// their lower triangle: each entry is stored in both triangles, and each
/// row has its diagonal element and its list header. What [`Sparse::extend`]
/// reserves, chunk by chunk, and what [`super::workspace_bytes`] bounds.
pub(super) fn stored_bytes(rows: u128, lower: u128) -> Option<u128> {
    let header = (8 + size_of::<Vec<(u32, f64)>>()) as u128;
    lower
        .checked_mul(2 * u128::from(ENTRY_BYTES))?
        .checked_add(rows.checked_mul(header)?)
}

/// Bytes [`lowest`] leases for a space of `d` determinants: the Davidson
/// basis and its images, up to [`MAX_SUBSPACE`] vectors of each with two
/// more for the collapse, and one work vector.
pub(super) fn subspace_bytes(d: u128) -> Option<u128> {
    let limit = (MAX_SUBSPACE as u128).min(d);
    (2 * (limit + 2) + 1).checked_mul(d)?.checked_mul(8)
}

/// A symmetric sparse matrix over determinants in selection order.
pub(super) struct Sparse<'a> {
    ctx: &'a Ctx,
    /// `⟨I|H|I⟩`.
    pub diagonal: Vec<f64>,
    /// The diagonal averaged over the determinants of the space that share
    /// a spatial configuration: what the solver preconditions with.
    pub preconditioner: Vec<f64>,
    /// Off-diagonal entries of each row, by ascending column.
    rows: Vec<Vec<(u32, f64)>>,
    /// Bytes reserved against the memory budget for the rows, released
    /// with the matrix. Reserved directly, not through a `Reservation`:
    /// that guard does not account allocations under a mebibyte, and this
    /// matrix is built of many chunks that small.
    reserved: u64,
}

impl Drop for Sparse<'_> {
    fn drop(&mut self) {
        self.ctx.memory().release(self.reserved);
    }
}

impl<'a> Sparse<'a> {
    pub(super) fn new(ctx: &'a Ctx) -> Self {
        Self {
            ctx,
            diagonal: Vec::new(),
            preconditioner: Vec::new(),
            rows: Vec::new(),
            reserved: 0,
        }
    }

    /// Stored off-diagonal entries, both triangles.
    pub(super) fn entries(&self) -> usize {
        let mut count = 0;
        for row in &self.rows {
            count += row.len();
        }
        count
    }

    /// Add the rows of the determinants in `states` beyond those the matrix
    /// already has.
    ///
    /// The storage of each chunk of rows is admitted against the memory
    /// budget when the chunk has been compared and before it is merged, so
    /// at most one chunk's lower triangle exists unadmitted. On a refusal
    /// the chunks merged so far stay, and are released with the matrix. The
    /// string index is leased while rows are being added.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "a row index is below the selected-space ceiling of 2^18"
    )]
    pub(super) fn extend(&mut self, integrals: &Integrals<'_>, states: &[u64]) -> Result<()> {
        let ctx = self.ctx;
        let mut start = self.rows.len();
        if start < states.len() {
            let index = Index::new(ctx, states)?;
            while start < states.len() {
                ctx.check_cancelled()?;
                let end = (start + ROW_CHUNK).min(states.len());
                let lower = (start..end)
                    .into_par_iter()
                    .map(|i| -> Result<Vec<(u32, f64)>> {
                        ctx.check_cancelled()?;
                        let state = states[i];
                        let mut row = Vec::new();
                        let mut partners = Vec::new();
                        index.earlier(states, integrals.n, i, |j| partners.push(j));
                        // Ascending column.
                        partners.sort_unstable();
                        for j in partners {
                            let value = integrals.element(state, states[j]);
                            if value != 0.0 {
                                row.push((j as u32, value));
                            }
                        }
                        Ok(row)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let mut entries = 0_u64;
                for row in &lower {
                    entries += row.len() as u64;
                }
                let rows = (end - start) as u64;
                let bytes = stored_bytes(u128::from(rows), u128::from(entries))
                    .and_then(|bytes| u64::try_from(bytes).ok())
                    .ok_or_else(|| QError::InvalidInput {
                        field: "corr.sci".into(),
                        message: "sparse Hamiltonian byte count overflow".into(),
                    })?;
                ctx.memory().reserve(bytes)?;
                self.reserved += bytes;
                for (offset, row) in lower.into_iter().enumerate() {
                    let i = start + offset;
                    for &(j, value) in &row {
                        self.rows[j as usize].push((i as u32, value));
                    }
                    self.rows.push(row);
                    self.diagonal.push(integrals.diagonal(states[i]));
                }
                start = end;
            }
        }
        self.preconditioner = configuration_average(states, &self.diagonal);
        Ok(())
    }

    /// `out = H x`.
    pub(super) fn apply(&self, x: &[f64], out: &mut [f64]) {
        out.par_iter_mut().enumerate().for_each(|(i, y)| {
            let mut acc = self.diagonal[i] * x[i];
            for &(j, value) in &self.rows[i] {
                acc += value * x[j as usize];
            }
            *y = acc;
        });
    }
}

/// `diagonal` averaged over the determinants that have the same doubly and
/// the same singly occupied orbitals.
///
/// `S²` only moves spins among the singly occupied orbitals of a
/// determinant, so an operator that depends on the spatial configuration
/// alone commutes with it. Preconditioning with this average instead of the
/// diagonal itself therefore keeps a spin-pure vector spin-pure in a space
/// that is closed under spin flips — where the bare diagonal, which differs
/// between the spin arrangements of one configuration by exchange integrals,
/// would mix every multiplicity into the subspace.
fn configuration_average(states: &[u64], diagonal: &[f64]) -> Vec<f64> {
    let alpha_mask = 0x5555_5555_5555_5555_u64;
    let key = |state: u64| {
        let (alpha, beta) = (state & alpha_mask, (state >> 1) & alpha_mask);
        (alpha & beta, alpha ^ beta)
    };
    let mut order: Vec<usize> = (0..states.len()).collect();
    // Stable: equal configurations stay in selection order, which fixes the
    // order of each sum.
    order.sort_by_key(|&i| key(states[i]));
    let mut out = vec![0.0; states.len()];
    let mut start = 0;
    while start < order.len() {
        let mut end = start;
        let mut sum = 0.0;
        while end < order.len() && key(states[order[end]]) == key(states[order[start]]) {
            sum += diagonal[order[end]];
            end += 1;
        }
        let mean = sum / (end - start) as f64;
        for &i in &order[start..end] {
            out[i] = mean;
        }
        start = end;
    }
    out
}

/// Smallest overlap with the starting vector at which a Ritz vector counts
/// as a state the start overlaps: a weight of `1e-8`.
///
/// An eigenvector of another symmetry than the start has an overlap at the
/// level of rounding, and a Ritz vector converging to one loses its overlap
/// in proportion to its residual — it falls under this floor long before
/// the residual reaches a convergence tolerance. A state the start
/// genuinely contains is orders above it.
pub(super) const OVERLAP_FLOOR: f64 = 1e-4;

/// The eigenpair Davidson's method found.
pub(super) struct Eigenpair {
    pub value: f64,
    /// Unit vector.
    pub vector: Vec<f64>,
    /// `‖H x − θ x‖`.
    pub residual_norm: f64,
    /// Products with the matrix.
    pub iterations: u32,
    /// Ritz values of the final subspace below `value`, belonging to
    /// vectors the start does not overlap. Each is an upper bound to a
    /// distinct eigenvalue of the matrix, so at least this many eigenstates
    /// lie below the one returned.
    pub below: Vec<f64>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0;
    for (x, y) in a.iter().zip(b) {
        acc += x * y;
    }
    acc
}

fn stalled(message: String) -> QError {
    QError::Numeric {
        operation: "sci/davidson".into(),
        message,
    }
}

/// The unit vector the subspace grows by: the residual divided by
/// `θ − P_i`, with `P` the preconditioning diagonal, or the residual itself
/// when the preconditioned one adds nothing the subspace does not hold,
/// orthogonalised twice against `basis`. `None` when neither has a component
/// outside it.
fn expansion(
    basis: &[Vec<f64>],
    residual: &[f64],
    diagonal: &[f64],
    theta: f64,
) -> Option<Vec<f64>> {
    let preconditioned: Vec<f64> = residual
        .iter()
        .zip(diagonal)
        .map(|(r, diagonal)| {
            let gap = theta - diagonal;
            let guarded = if gap.abs() < 1e-6 {
                if gap > 0.0 { 1e-6 } else { -1e-6 }
            } else {
                gap
            };
            r / guarded
        })
        .collect();
    for mut direction in [preconditioned, residual.to_vec()] {
        let before = dot(&direction, &direction).sqrt();
        for _ in 0..2 {
            for held in basis {
                let overlap = dot(held, &direction);
                for (value, component) in direction.iter_mut().zip(held) {
                    *value -= overlap * component;
                }
            }
        }
        let after = dot(&direction, &direction).sqrt();
        if after > 1e-10 * before.max(f64::MIN_POSITIVE) && after.is_finite() {
            for value in &mut direction {
                *value /= after;
            }
            return Some(direction);
        }
    }
    None
}

/// The lowest eigenpair of `matrix` that `guess` overlaps.
///
/// Davidson's method. The subspace grows by the residual of the target Ritz
/// vector divided by `θ − P_i`, with `P` the configuration-averaged diagonal,
/// orthogonalised twice against what the subspace holds, and collapses to
/// the target at [`MAX_SUBSPACE`].
///
/// The target is the lowest Ritz vector whose overlap with the normalised
/// guess is at least [`OVERLAP_FLOOR`] — not simply the lowest. The
/// difference matters when the subspace comes to contain an exact
/// eigenvector of another symmetry than the guess: its residual is zero, so
/// a solver that followed the lowest Ritz value would stop there, on a state
/// it was not asked for and which need not even be the lowest of its own
/// kind, with the wanted state unresolved above it. Such vectors stay in the
/// subspace and are reported through [`Eigenpair::below`].
///
/// # Errors
/// [`QError::Numeric`] when the residual is still above `tolerance` after
/// `max_iterations` products or the subspace cannot be extended;
/// [`QError::MemoryExceeded`] for the subspace; [`QError::Cancelled`].
pub(super) fn lowest(
    ctx: &Ctx,
    matrix: &Sparse<'_>,
    guess: &[f64],
    tolerance: f64,
    max_iterations: u32,
) -> Result<Eigenpair> {
    let d = guess.len();
    let limit = MAX_SUBSPACE.min(d);
    let _lease = Reservation::new(
        ctx,
        subspace_bytes(d as u128)
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or_else(|| QError::InvalidInput {
                field: "corr.sci".into(),
                message: "solver subspace byte count overflow".into(),
            })?,
    )?;
    let norm = dot(guess, guess).sqrt();
    if !(norm.is_finite() && norm > 0.0) {
        return Err(stalled("the starting vector has no norm".into()));
    }
    let start: Vec<f64> = guess.iter().map(|x| x / norm).collect();
    let mut image = vec![0.0; d];
    matrix.apply(&start, &mut image);
    let mut basis = vec![start.clone()];
    let mut images = vec![image];
    let mut residual_norm = f64::INFINITY;

    for iteration in 1..=max_iterations {
        ctx.check_cancelled()?;
        let k = basis.len();
        let mut projected = Matrix::square(k);
        for a in 0..k {
            for b in 0..=a {
                let value = 0.5 * dot(&basis[a], &images[b]) + 0.5 * dot(&basis[b], &images[a]);
                projected.set(a, b, value);
                projected.set(b, a, value);
            }
        }
        let (values, vectors) = linalg::eigh(ctx, &projected)?;
        let weights: Vec<f64> = basis.iter().map(|held| dot(held, &start)).collect();
        let overlaps = |root: usize| {
            let mut acc = 0.0;
            for (a, weight) in weights.iter().enumerate() {
                acc += vectors.get(a, root) * weight;
            }
            acc
        };
        let Some(target) = (0..k).find(|&root| overlaps(root).abs() >= OVERLAP_FLOOR) else {
            return Err(stalled(
                "the subspace lost every state the starting vector overlaps".into(),
            ));
        };
        let theta = values[target];
        let mut x = vec![0.0; d];
        let mut hx = vec![0.0; d];
        for a in 0..k {
            let weight = vectors.get(a, target);
            for i in 0..d {
                x[i] += weight * basis[a][i];
                hx[i] += weight * images[a][i];
            }
        }
        let residual: Vec<f64> = hx.iter().zip(&x).map(|(h, v)| h - theta * v).collect();
        residual_norm = dot(&residual, &residual).sqrt();
        if !(theta.is_finite() && residual_norm.is_finite()) {
            return Err(stalled("the projected eigenvalue is not finite".into()));
        }
        if residual_norm <= tolerance {
            let scale = dot(&x, &x).sqrt();
            for value in &mut x {
                *value /= scale;
            }
            return Ok(Eigenpair {
                value: theta,
                vector: x,
                residual_norm,
                iterations: iteration,
                below: values[..target].to_vec(),
            });
        }
        if k >= limit && limit < d {
            let scale = dot(&x, &x).sqrt();
            for (value, image) in x.iter_mut().zip(&mut hx) {
                *value /= scale;
                *image /= scale;
            }
            basis = vec![x];
            images = vec![hx];
        }

        let Some(direction) = expansion(&basis, &residual, &matrix.preconditioner, theta) else {
            return Err(stalled(format!(
                "the subspace cannot be extended at a residual of {residual_norm:e}, above the \
                 tolerance {tolerance:e}"
            )));
        };
        let mut image = vec![0.0; d];
        matrix.apply(&direction, &mut image);
        basis.push(direction);
        images.push(image);
    }
    Err(stalled(format!(
        "no convergence in {max_iterations} products with the Hamiltonian: residual \
         {residual_norm:e}, tolerance {tolerance:e}"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::active::ActiveHamiltonian;

    /// A diagonally dominant random Hamiltonian over three orbitals.
    fn hamiltonian() -> ActiveHamiltonian {
        random(3, 17)
    }

    /// A diagonally dominant random Hamiltonian over `n` orbitals.
    fn random(n: usize, seed: u64) -> ActiveHamiltonian {
        let mut state = seed;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64 / (1_u64 << 53) as f64) * 2.0 - 1.0
        };
        let mut one_body = Matrix::square(n);
        for p in 0..n {
            for q in 0..=p {
                let value = if p == q { p as f64 } else { 0.2 * next() };
                one_body.set(p, q, value);
                one_body.set(q, p, value);
            }
        }
        let mut two_body = vec![0.0; n.pow(4)];
        for p in 0..n {
            for q in 0..=p {
                for r in 0..n {
                    for s in 0..=r {
                        if (p, q) < (r, s) {
                            continue;
                        }
                        let value = 0.3 * next();
                        for (a, b, c, e) in [
                            (p, q, r, s),
                            (q, p, r, s),
                            (p, q, s, r),
                            (q, p, s, r),
                            (r, s, p, q),
                            (s, r, p, q),
                            (r, s, q, p),
                            (s, r, q, p),
                        ] {
                            two_body[((a * n + b) * n + c) * n + e] = value;
                        }
                    }
                }
            }
        }
        ActiveHamiltonian {
            one_body,
            two_body,
            core_energy: 0.0,
        }
    }

    /// Every determinant of two α and one β electron in three orbitals.
    fn sector() -> Vec<u64> {
        let mut states = Vec::new();
        for alpha in [0b00_0101_u64, 0b01_0001, 0b01_0100] {
            for beta in [0b00_0010_u64, 0b00_1000, 0b10_0000] {
                states.push(alpha | beta);
            }
        }
        states
    }

    /// Two electrons in two degenerate orbitals with a positive exchange
    /// integral: the triplet lies below every singlet (Hund), and a small
    /// one-electron-like coupling `s` joins the closed and open shells.
    fn hund() -> ActiveHamiltonian {
        let mut two_body = vec![0.0; 16];
        let mut set = |p: usize, q: usize, r: usize, s: usize, value: f64| {
            for (a, b, c, d) in [
                (p, q, r, s),
                (q, p, r, s),
                (p, q, s, r),
                (q, p, s, r),
                (r, s, p, q),
                (s, r, p, q),
                (r, s, q, p),
                (s, r, q, p),
            ] {
                two_body[((a * 2 + b) * 2 + c) * 2 + d] = value;
            }
        };
        set(0, 0, 0, 0, 0.6);
        set(1, 1, 1, 1, 0.6);
        set(0, 0, 1, 1, 0.4);
        set(0, 1, 0, 1, 0.1);
        set(0, 0, 0, 1, 0.05);
        set(1, 1, 0, 1, 0.05);
        ActiveHamiltonian {
            one_body: Matrix::square(2),
            two_body,
            core_energy: 0.0,
        }
    }

    #[test]
    fn the_solver_follows_the_state_its_guess_overlaps_past_a_lower_one() {
        let ctx = Ctx::new();
        let h = hund();
        let integrals = Integrals::new(&h);
        // 0α0β, 0β1α, 0α1β, 1α1β.
        let states = [0b0011_u64, 0b0110, 0b1001, 0b1100];
        let mut sparse = Sparse::new(&ctx);
        sparse.extend(&integrals, &states).unwrap();
        // The two open-shell determinants are one configuration, the closed
        // shells one each.
        assert_eq!(
            sparse.preconditioner[1].to_bits(),
            sparse.preconditioner[2].to_bits()
        );
        let mut dense = Matrix::square(4);
        for i in 0..4 {
            for j in 0..4 {
                dense.set(i, j, integrals.element(states[i], states[j]));
            }
        }
        let (values, vectors) = linalg::eigh(&ctx, &dense).unwrap();
        // The triplet, J − K, is lowest and has no closed-shell component.
        assert!((values[0] - 0.3).abs() < 1e-14);
        assert!(vectors.get(0, 0).abs() < 1e-14 && vectors.get(3, 0).abs() < 1e-14);
        let root = 0.5_f64.sqrt();

        // From the closed shell, with a trace of the triplet far below the
        // overlap floor: the lowest singlet is returned and the triplet is
        // reported below it.
        let trace = 1e-6 * root;
        let pair = lowest(&ctx, &sparse, &[1.0, trace, trace, 0.0], 1e-10, 50).unwrap();
        assert!((pair.value - values[1]).abs() < 1e-12, "{}", pair.value);
        assert_eq!(pair.below.len(), 1);
        assert!((pair.below[0] - 0.3).abs() < 1e-10);
        let overlap: f64 = (0..4).map(|i| pair.vector[i] * vectors.get(i, 1)).sum();
        assert!((overlap.abs() - 1.0).abs() < 1e-10);

        // From the pure closed shell the triplet never enters the subspace,
        // because the preconditioner cannot create it.
        let pure = lowest(&ctx, &sparse, &[1.0, 0.0, 0.0, 0.0], 1e-10, 50).unwrap();
        assert!((pure.value - values[1]).abs() < 1e-12);
        assert!(pure.below.is_empty());

        // From one open-shell determinant, half triplet: the triplet.
        let open = lowest(&ctx, &sparse, &[0.0, 1.0, 0.0, 0.0], 1e-10, 50).unwrap();
        assert!((open.value - 0.3).abs() < 1e-12);
        assert!(open.below.is_empty());
        assert!((open.vector[1] - open.vector[2]).abs() < 1e-9);
    }

    #[test]
    fn growing_the_matrix_in_pieces_gives_the_matrix_built_at_once() {
        let ctx = Ctx::new();
        let h = hamiltonian();
        let integrals = Integrals::new(&h);
        let states = sector();
        let mut whole = Sparse::new(&ctx);
        whole.extend(&integrals, &states).unwrap();
        let mut grown = Sparse::new(&ctx);
        grown.extend(&integrals, &states[..2]).unwrap();
        grown.extend(&integrals, &states[..5]).unwrap();
        grown.extend(&integrals, &states).unwrap();
        assert_eq!(whole.entries(), grown.entries());
        let x: Vec<f64> = (0..9).map(|i| 1.0 / (1.0 + f64::from(i))).collect();
        let (mut a, mut b) = (vec![0.0; 9], vec![0.0; 9]);
        whole.apply(&x, &mut a);
        grown.apply(&x, &mut b);
        assert_eq!(a, b);
        // And both are the element function, entry for entry.
        for i in 0..9 {
            let mut expected = 0.0;
            for j in 0..9 {
                expected += integrals.element(states[i], states[j]) * x[j];
            }
            assert!((a[i] - expected).abs() < 1e-13);
        }
    }

    /// A fixed pseudo-random selection, in a scrambled order, of one
    /// determinant in `keep_one_in` of the sector with `electrons` of each
    /// spin in `n` orbitals.
    fn scattered(n: usize, electrons: u32, keep_one_in: u64) -> Vec<u64> {
        let mut strings = Vec::new();
        for bits in 0..1_u64 << n {
            if bits.count_ones() == electrons {
                let mut spread = 0_u64;
                for p in 0..n {
                    spread |= ((bits >> p) & 1) << (2 * p);
                }
                strings.push(spread);
            }
        }
        let mut seed = 7_u64;
        let mut draw = move || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            seed >> 33
        };
        let mut states = Vec::new();
        for &alpha in &strings {
            for &beta in &strings {
                if draw() % keep_one_in == 0 {
                    states.push(alpha | (beta << 1));
                }
            }
        }
        for i in (1..states.len()).rev() {
            let j = usize::try_from(draw()).unwrap() % (i + 1);
            states.swap(i, j);
        }
        states
    }

    /// The rows of the matrix over `states` found by comparing every pair of
    /// determinants, one `xor` and one population count each: the oracle of
    /// the string index. Both triangles, each row by ascending column.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "a row index is below the selected-space ceiling of 2^18"
    )]
    fn pair_scan(integrals: &Integrals<'_>, states: &[u64]) -> Vec<Vec<(u32, f64)>> {
        let lower: Vec<Vec<(u32, f64)>> = (0..states.len())
            .into_par_iter()
            .map(|i| {
                let state = states[i];
                let mut row = Vec::new();
                for (j, &other) in states[..i].iter().enumerate() {
                    if (state ^ other).count_ones() <= 4 {
                        let value = integrals.element(state, other);
                        if value != 0.0 {
                            row.push((j as u32, value));
                        }
                    }
                }
                row
            })
            .collect();
        let mut rows: Vec<Vec<(u32, f64)>> = Vec::with_capacity(states.len());
        for (i, row) in lower.into_iter().enumerate() {
            for &(j, value) in &row {
                rows[j as usize].push((i as u32, value));
            }
            rows.push(row);
        }
        rows
    }

    /// The string index builds the rows a scan of every pair finds, in
    /// pieces or at once, on sparse selections from sectors where most pairs
    /// are not connected; the time of each is printed, not asserted.
    #[test]
    fn the_string_index_builds_the_matrix_of_the_pair_scan() {
        let ctx = Ctx::new();
        // (4,4) in 12 orbitals, 245025 determinants, a twelfth kept; and
        // (5,5) in 14 orbitals, 4008004 determinants, one in 200 kept.
        for (n, electrons, keep_one_in) in [(12, 4, 12), (14, 5, 200)] {
            let h = random(n, 5);
            let integrals = Integrals::new(&h);
            let states = scattered(n, electrons, keep_one_in);
            assert!(states.len() > 19_000 && states.len() < 22_000);

            let clock = std::time::Instant::now();
            let mut indexed = Sparse::new(&ctx);
            indexed.extend(&integrals, &states[..700]).unwrap();
            indexed.extend(&integrals, &states).unwrap();
            let indexed_time = clock.elapsed().as_secs_f64();
            let clock = std::time::Instant::now();
            let scanned = pair_scan(&integrals, &states);
            let scanned_time = clock.elapsed().as_secs_f64();
            println!(
                "({electrons},{electrons}) in {n} orbitals: {} determinants, {} stored entries: \
                 string index {indexed_time:.3} s, pair scan {scanned_time:.3} s, index {} bytes \
                 beside {} of matrix",
                states.len(),
                indexed.entries(),
                crate::sci::strings::index_bytes(states.len() as u128).unwrap(),
                indexed.reserved
            );
            assert_eq!(indexed.rows.len(), scanned.len());
            for (a, b) in indexed.rows.iter().zip(&scanned) {
                assert_eq!(a.len(), b.len());
                for (x, y) in a.iter().zip(b) {
                    assert_eq!(x.0, y.0);
                    assert_eq!(x.1.to_bits(), y.1.to_bits());
                }
            }
            // What the rows were admitted at is their stored size.
            assert_eq!(
                u128::from(indexed.reserved),
                stored_bytes(states.len() as u128, indexed.entries() as u128 / 2).unwrap()
            );
            // Sparse: far fewer entries than pairs.
            assert!(
                indexed.entries() > states.len() && indexed.entries() < states.len().pow(2) / 20
            );
        }
    }

    #[test]
    fn davidson_finds_the_lowest_eigenpair_of_the_dense_matrix() {
        let ctx = Ctx::new();
        let h = hamiltonian();
        let integrals = Integrals::new(&h);
        let states = sector();
        let mut sparse = Sparse::new(&ctx);
        sparse.extend(&integrals, &states).unwrap();
        let mut dense = Matrix::square(9);
        for i in 0..9 {
            for j in 0..9 {
                dense.set(i, j, integrals.element(states[i], states[j]));
            }
        }
        let (values, vectors) = linalg::eigh(&ctx, &dense).unwrap();
        let mut guess = vec![0.0; 9];
        guess[0] = 1.0;
        let pair = lowest(&ctx, &sparse, &guess, 1e-10, 100).unwrap();
        assert!((pair.value - values[0]).abs() < 1e-12);
        let overlap: f64 = (0..9).map(|i| pair.vector[i] * vectors.get(i, 0)).sum();
        assert!((overlap.abs() - 1.0).abs() < 1e-12);
        assert!(pair.residual_norm <= 1e-10);

        // One product is not enough, and says so.
        let error = lowest(&ctx, &sparse, &guess, 1e-10, 1).err().unwrap();
        assert_eq!(error.code(), "NUMERIC");
        // A vector with no norm is not a guess.
        assert!(lowest(&ctx, &sparse, &[0.0; 9], 1e-10, 10).is_err());
    }
}

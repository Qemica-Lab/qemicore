//! Exact diagonalisation of a complex Hermitian qubit Hamiltonian.
//!
//! [`super::ground_state_in_sector`] goes through [`PauliSum::to_matrix`],
//! which serves operators that are real in the occupation basis and refuses the
//! rest. A Hamiltonian over complex orbitals — a plane-wave one in any frame
//! but the momentum frame, or any basis carrying orbital phases — is Hermitian
//! with complex entries: its Pauli coefficients are still real, and the
//! imaginary parts live in the strings with an odd number of `Y`s. This module
//! is the same oracle for that case. The real functions and their arithmetic
//! are untouched.
//!
//! # One entry per `x` mask
//!
//! A Pauli string sends a basis state `|b⟩` to a phase times `|b ⊕ x⟩`, so the
//! matrix entry between two basis states collects exactly the strings whose
//! `x` mask is the difference of the two. [`PauliSum::terms`] iterates sorted
//! by `x` first, so those strings are adjacent: each run of equal `x` is summed
//! per source state, in canonical term order, and written to its one entry.
//! Only the rows and columns of the requested states are ever formed, which is
//! why a sector of a register too large for a dense `2^n × 2^n` matrix can
//! still be diagonalised.
//!
//! # What is refused rather than repaired
//!
//! * A block that is not Hermitian to [`HERMITICITY_TOLERANCE`]. Below that,
//!   the defect is roundoff and the Hermitian part is taken, because the
//!   eigensolver requires exact Hermiticity; above it nothing is symmetrised.
//! * An operator that couples the sector to basis states outside it, above the
//!   same tolerance. The lowest eigenvalue of a block is the sector
//!   ground-state energy only when the sector is an invariant subspace, so
//!   here — unlike the real function, which restricts a dense matrix without
//!   looking — leakage is measured and refused. A Pauli string alone conserves
//!   nothing; it is the sum that must.
//! * Nonfinite coefficients, a coefficient whose modulus overflows, registers
//!   and blocks above the stated ceilings, an exhausted memory budget, and
//!   cancellation.
//!
//! An anti-Hermitian part above the tolerance is a refusal; it is never dropped
//! to make a Hermitian or a real matrix. Below the tolerance it is dropped, and
//! that is all the Hermitian part does.
//!
//! # The scalar offset decides nothing
//!
//! A mapped Hamiltonian carries its whole scalar offset — nuclear repulsion,
//! a frozen core — in the identity string, and that constant can be orders of
//! magnitude larger than anything the electrons do. Adding a constant changes
//! neither whether an operator is Hermitian nor whether a sector is closed
//! under it, so the tolerance is taken relative to the operator *without* its
//! identity term: the block is assembled and judged offset-free, and the
//! identity coefficient is judged on its own. The diagonal handed to the
//! eigensolver is the whole one, identity included, summed in canonical term
//! order.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::hermitian;

use crate::complex::Complex;
use crate::pauli::{MAX_MATRIX_QUBITS, PauliString, PauliSum};

/// The most qubits [`ground_state_in_sector`] serves.
///
/// The block is built without the dense matrix, so the ceiling is not
/// [`MAX_MATRIX_QUBITS`]; it is set by what the function still enumerates and
/// returns in full: `2^20` basis states to pick the sector from, and a
/// 16 MiB state vector.
pub const MAX_SECTOR_QUBITS: usize = 20;

/// The largest sector block [`ground_state_in_sector`] diagonalises.
///
/// The eigensolver is a cyclic Jacobi iteration, cubic in this dimension per
/// sweep. 512 covers every sector of a 12-qubit register (the largest is 400)
/// and the two-electron `S_z = 0` sector up to 20 qubits (100).
pub const MAX_SECTOR_DIMENSION: usize = 512;

/// Relative size of the largest departure from Hermiticity, and of the largest
/// amplitude leaving the sector, that is accepted as roundoff.
///
/// Relative to the operator with its identity term removed: the larger of the
/// largest coefficient magnitude among the other strings and the largest
/// magnitude among the entries they assemble to. The scalar offset is not part
/// of that scale, so a constant shift of the operator moves no refusal.
///
/// The identity coefficient is the one number judged apart: its imaginary part
/// is accepted up to this fraction of the larger of its own magnitude and the
/// largest other coefficient magnitude.
pub const HERMITICITY_TOLERANCE: f64 = 1e-10;

/// The gauge of the returned eigenvector: the first sector component, in
/// ascending basis-state index, whose magnitude is at least this fraction of
/// the largest one is made real and positive.
pub const GAUGE_FRACTION: f64 = 0.5;

fn magnitude(z: Complex) -> f64 {
    z.re.hypot(z.im)
}

fn numeric(operation: &str, message: String) -> QError {
    QError::Numeric {
        operation: operation.into(),
        message,
    }
}

/// `n` choose `k`, for the at most ten orbitals of one spin the qubit ceiling
/// leaves. Each partial product is itself a binomial coefficient, so the
/// division is exact.
fn binomial(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    (0..k.min(n - k)).fold(1, |acc, i| acc * (n - i) / (i + 1))
}

/// The number of basis states with `electrons` occupied spin orbitals of which
/// `alpha_excess` more are α than β, in the interleaved layout of this crate
/// (qubit `2p` is α, `2p + 1` is β).
///
/// # Errors
/// Returns [`QError::Unsupported`] above [`MAX_SECTOR_QUBITS`] and
/// [`QError::InvalidInput`] for a combination that is not a sector of the
/// register or that no basis state belongs to.
pub fn sector_dimension(qubits: usize, electrons: usize, alpha_excess: usize) -> Result<usize> {
    if qubits > MAX_SECTOR_QUBITS {
        return Err(QError::Unsupported {
            what: format!("a complex sector ground state on {qubits} qubits"),
            hint: Some(format!(
                "the sector solver stops at {MAX_SECTOR_QUBITS} qubits, where the state vector \
                 it returns is {} amplitudes",
                1usize << MAX_SECTOR_QUBITS
            )),
        });
    }
    if electrons > qubits
        || alpha_excess > electrons
        || !(electrons - alpha_excess).is_multiple_of(2)
    {
        return Err(QError::InvalidInput {
            field: "sector".into(),
            message: format!(
                "{electrons} electrons with an α excess of {alpha_excess} is not a sector of \
                 {qubits} spin orbitals"
            ),
        });
    }
    let alpha = electrons.midpoint(alpha_excess);
    let beta = electrons - alpha;
    let dimension = binomial(qubits.div_ceil(2), alpha) * binomial(qubits / 2, beta);
    if dimension == 0 {
        return Err(QError::InvalidInput {
            field: "sector".into(),
            message: format!(
                "no basis state has {alpha} α and {beta} β electrons in {qubits} spin orbitals"
            ),
        });
    }
    Ok(dimension)
}

/// Bytes of a complex `rows × cols` array, refused where they cannot be held.
fn complex_bytes(rows: usize, cols: usize) -> Result<u64> {
    rows.checked_mul(cols)
        .and_then(|n| n.checked_mul(size_of::<Complex>()))
        .filter(|&n| isize::try_from(n).is_ok())
        .and_then(|n| u64::try_from(n).ok())
        .ok_or_else(|| {
            numeric(
                "fock::complex",
                "a complex array size overflows the address space".into(),
            )
        })
}

/// Scratch held while [`ground_state_in_sector`] runs: the block, the
/// eigenvector matrix, the eigensolver's own workspace, and the member list
/// with its accumulator and the real diagonal (8 + 16 + 8 bytes a member).
fn sector_scratch_bytes(dimension: usize) -> Result<u64> {
    let square = complex_bytes(dimension, dimension)?;
    let lists = complex_bytes(dimension, 2)?;
    let solver = hermitian::eigh_workspace_bytes(dimension)?;
    square
        .checked_mul(2)
        .and_then(|v| v.checked_add(solver))
        .and_then(|v| v.checked_add(lists))
        .ok_or_else(|| numeric("fock::complex", "sector workspace size overflows".into()))
}

/// What [`ground_state_in_sector`] needs free in the caller's budget: its
/// scratch, reserved until it returns, plus the full-space state vector it
/// hands back, which is admitted but — being the caller's to keep — not held.
///
/// # Errors
/// As [`sector_dimension`], plus [`QError::Unsupported`] for a block above
/// [`MAX_SECTOR_DIMENSION`] and [`QError::Numeric`] on byte overflow.
pub fn workspace_bytes(qubits: usize, electrons: usize, alpha_excess: usize) -> Result<u64> {
    let dimension = admitted_dimension(qubits, electrons, alpha_excess)?;
    sector_scratch_bytes(dimension)?
        .checked_add(complex_bytes(1usize << qubits, 1)?)
        .ok_or_else(|| numeric("fock::complex", "sector workspace size overflows".into()))
}

/// [`sector_dimension`], refused above [`MAX_SECTOR_DIMENSION`].
fn admitted_dimension(qubits: usize, electrons: usize, alpha_excess: usize) -> Result<usize> {
    let dimension = sector_dimension(qubits, electrons, alpha_excess)?;
    if dimension > MAX_SECTOR_DIMENSION {
        return Err(QError::Unsupported {
            what: format!("a complex sector block of dimension {dimension}"),
            hint: Some(format!(
                "{electrons} electrons with an α excess of {alpha_excess} in {qubits} spin \
                 orbitals span {dimension} basis states; the dense Hermitian eigensolver behind \
                 this function stops at {MAX_SECTOR_DIMENSION}"
            )),
        });
    }
    Ok(dimension)
}

/// Bytes of the matrix [`PauliSum::to_hermitian_matrix`] returns: sixteen per
/// entry, twice the real matrix of the same register.
///
/// # Errors
/// Returns [`QError::Unsupported`] above [`MAX_MATRIX_QUBITS`].
pub fn matrix_bytes(qubits: usize) -> Result<u64> {
    if qubits > MAX_MATRIX_QUBITS {
        return Err(QError::Unsupported {
            what: format!("an exact complex {qubits}-qubit matrix"),
            hint: Some(format!(
                "dense matrices stop at {MAX_MATRIX_QUBITS} qubits ({} × {} complex doubles, \
                 256 MiB); fock::complex::ground_state_in_sector builds one sector block instead",
                1usize << MAX_MATRIX_QUBITS,
                1usize << MAX_MATRIX_QUBITS
            )),
        });
    }
    complex_bytes(1usize << qubits, 1usize << qubits)
}

/// The largest coefficient magnitude apart from the identity string's, having
/// refused a nonfinite coefficient, a modulus that overflows, and an identity
/// coefficient that is not real.
///
/// Every later tolerance is a fraction of a scale that starts here, so the
/// scale must be finite — an infinite one would pass every comparison — and
/// must not contain the scalar offset.
fn coefficient_scale(ctx: &Ctx, h: &PauliSum, operation: &str) -> Result<f64> {
    let mut scale = 0.0_f64;
    let mut offset = Complex::ZERO;
    for (index, (string, c)) in h.terms().enumerate() {
        if index.is_multiple_of(256) {
            ctx.check_cancelled()?;
        }
        if !c.re.is_finite() || !c.im.is_finite() {
            return Err(numeric(
                operation,
                format!(
                    "the coefficient of {} is not finite",
                    string.label(h.qubits())
                ),
            ));
        }
        // Finite parts near the top of the range have no finite modulus.
        let size = magnitude(*c);
        if !size.is_finite() {
            return Err(numeric(
                operation,
                format!(
                    "the magnitude of the coefficient of {} overflows",
                    string.label(h.qubits())
                ),
            ));
        }
        if *string == PauliString::IDENTITY {
            offset = *c;
        } else {
            scale = scale.max(size);
        }
    }
    let allowed = HERMITICITY_TOLERANCE * scale.max(magnitude(offset));
    if offset.im.abs() > allowed {
        return Err(numeric(
            operation,
            format!(
                "the identity term has imaginary part {:.3e}, above {HERMITICITY_TOLERANCE:e} \
                 of the larger of its own magnitude and the largest other coefficient \
                 ({allowed:.3e}); the operator is not Hermitian and is not symmetrised into one",
                offset.im
            ),
        ));
    }
    Ok(scale)
}

/// Write one finished run of equal-`x` strings to its entries and clear the
/// accumulator. Returns the largest amplitude sent outside `members`.
fn flush(members: &[u64], x: u64, column: &mut [Complex], block: &mut Matrix<Complex>) -> f64 {
    let mut leak = 0.0_f64;
    for (source, (acc, &bits)) in column.iter_mut().zip(members).enumerate() {
        match members.binary_search(&(bits ^ x)) {
            Ok(target) => block.set(target, source, *acc),
            Err(_) => leak = leak.max(magnitude(*acc)),
        }
        *acc = Complex::ZERO;
    }
    leak
}

/// An operator restricted to a list of basis states, its scalar offset held
/// apart from everything a tolerance is applied to.
struct Assembled {
    /// The operator without its identity term: entry `(r, c)` is
    /// `⟨members[r]| H − h_I |members[c]⟩`.
    block: Matrix<Complex>,
    /// The real part of each diagonal entry of the whole operator, identity
    /// term included.
    diagonal: Vec<f64>,
    /// The largest amplitude sent from a member to a state outside the list.
    leak: f64,
}

/// The operator restricted to the ascending basis states `members`.
///
/// An entry is summed over the run of strings with `x = members[r] ⊕
/// members[c]` in canonical term order. No entry is touched twice, so nothing
/// depends on the order of the runs. The identity string is left out of the
/// block and kept in `diagonal`, which is summed over the whole `x = 0` run in
/// that same order — the identity first — and is therefore, for real
/// coefficients, the diagonal [`PauliSum::to_matrix`] sums, to the bit.
fn assemble(ctx: &Ctx, h: &PauliSum, members: &[u64], operation: &str) -> Result<Assembled> {
    let dimension = members.len();
    let mut block = Matrix::zeros(dimension, dimension);
    let mut column = vec![Complex::ZERO; dimension];
    let mut diagonal = vec![0.0_f64; dimension];
    let mut leak = 0.0_f64;
    let mut run: Option<u64> = None;
    for (string, c) in h.terms() {
        ctx.check_cancelled()?;
        if string.x == 0 {
            for (d, &bits) in diagonal.iter_mut().zip(members) {
                *d += (*c * string.apply_basis(bits).0).re;
            }
        }
        if *string == PauliString::IDENTITY {
            continue;
        }
        if run != Some(string.x) {
            if let Some(x) = run {
                leak = leak.max(flush(members, x, &mut column, &mut block));
            }
            run = Some(string.x);
        }
        for (acc, &bits) in column.iter_mut().zip(members) {
            let (phase, _) = string.apply_basis(bits);
            *acc += *c * phase;
        }
    }
    if let Some(x) = run {
        leak = leak.max(flush(members, x, &mut column, &mut block));
    }
    // Every addend is finite, so a sum is finite or infinite and never NaN.
    if !leak.is_finite() {
        return Err(numeric(
            operation,
            "an amplitude leaving the listed states is not finite; the coefficients overflow \
             when summed"
                .into(),
        ));
    }
    Ok(Assembled {
        block,
        diagonal,
        leak,
    })
}

/// The scale tolerances are relative to: the larger of the largest coefficient
/// magnitude and the largest entry magnitude, both of the operator without its
/// identity term, having refused a nonfinite entry or modulus.
fn entry_scale(
    ctx: &Ctx,
    block: &Matrix<Complex>,
    coefficient_scale: f64,
    operation: &str,
) -> Result<f64> {
    let mut scale = coefficient_scale;
    for chunk in block.as_slice().chunks(4096) {
        ctx.check_cancelled()?;
        for z in chunk {
            if !z.re.is_finite() || !z.im.is_finite() {
                return Err(numeric(
                    operation,
                    "a matrix entry is not finite; the coefficients overflow when summed".into(),
                ));
            }
            let size = magnitude(*z);
            if !size.is_finite() {
                return Err(numeric(
                    operation,
                    "the magnitude of a matrix entry overflows".into(),
                ));
            }
            scale = scale.max(size);
        }
    }
    Ok(scale)
}

/// Check the offset-free block, replace it by its Hermitian part, and put the
/// whole real diagonal — scalar offset included — in place.
///
/// `scale` is finite, so a defect that overflows is above the tolerance like
/// any other. The Hermitian part of an exactly Hermitian block is that block
/// bit for bit: each pair is moved by half its own defect, which is zero.
fn hermitian_part(
    ctx: &Ctx,
    assembled: Assembled,
    scale: f64,
    operation: &str,
) -> Result<Matrix<Complex>> {
    let Assembled {
        mut block,
        diagonal,
        ..
    } = assembled;
    let dimension = block.rows();
    let tolerance = HERMITICITY_TOLERANCE * scale;
    let mut defect = 0.0_f64;
    for c in 0..dimension {
        ctx.check_cancelled()?;
        for r in 0..c {
            defect = defect.max(magnitude(block.get(r, c) - block.get(c, r).conj()));
        }
        defect = defect.max(block.get(c, c).im.abs());
    }
    if defect > tolerance {
        return Err(numeric(
            operation,
            format!(
                "the matrix departs from Hermitian by {defect:.3e}, above \
                 {HERMITICITY_TOLERANCE:e} of the scale {scale:.3e} of the operator without \
                 its identity term; the operator is not Hermitian and is not symmetrised into \
                 one"
            ),
        ));
    }
    for (c, &whole) in diagonal.iter().enumerate() {
        ctx.check_cancelled()?;
        for r in 0..c {
            let upper = block.get(r, c);
            let middle = upper + (block.get(c, r).conj() - upper).scale(0.5);
            block.set(r, c, middle);
            block.set(c, r, middle.conj());
        }
        if !whole.is_finite() {
            return Err(numeric(
                operation,
                "a matrix entry is not finite; the coefficients overflow when summed".into(),
            ));
        }
        block.set(c, c, Complex::real(whole));
    }
    Ok(block)
}

/// The exact complex `2^n × 2^n` matrix behind [`PauliSum::to_hermitian_matrix`].
pub(crate) fn hermitian_matrix(ctx: &Ctx, h: &PauliSum) -> Result<Matrix<Complex>> {
    const OPERATION: &str = "PauliSum::to_hermitian_matrix";
    ctx.check_cancelled()?;
    let qubits = h.qubits();
    let bytes = matrix_bytes(qubits)?;
    let scale = coefficient_scale(ctx, h, OPERATION)?;
    // Admission only: the matrix is returned, so its lifetime is the caller's.
    ctx.memory().check(bytes)?;
    let members: Vec<u64> = (0..1u64 << qubits).collect();
    let assembled = assemble(ctx, h, &members, OPERATION)?;
    // Every state of the register is a member, so the only way out is a string
    // that flips a qubit the register does not have. No tolerance applies.
    if assembled.leak > 0.0 {
        return Err(QError::InvalidInput {
            field: "pauli_sum".into(),
            message: format!(
                "a term flips a qubit outside the {qubits}-qubit register (amplitude {:.3e})",
                assembled.leak
            ),
        });
    }
    let scale = entry_scale(ctx, &assembled.block, scale, OPERATION)?;
    let matrix = hermitian_part(ctx, assembled, scale, OPERATION)?;
    ctx.check_cancelled()?;
    Ok(matrix)
}

/// The ascending basis states of one sector.
fn sector_members(
    ctx: &Ctx,
    qubits: usize,
    electrons: usize,
    alpha_excess: usize,
    dimension: usize,
) -> Result<Vec<u64>> {
    let alpha_mask: u64 = (0..qubits)
        .filter(|q| q % 2 == 0)
        .fold(0, |mask, q| mask | (1u64 << q));
    let mut members = Vec::with_capacity(dimension);
    for bits in 0..1u64 << qubits {
        if bits.trailing_zeros() >= 16 {
            ctx.check_cancelled()?;
        }
        let occupied = bits.count_ones() as usize;
        let alpha = (bits & alpha_mask).count_ones() as usize;
        if occupied == electrons && 2 * alpha == electrons + alpha_excess {
            members.push(bits);
        }
    }
    if members.len() != dimension {
        return Err(QError::Internal {
            location: "fock::complex::sector_members".into(),
            message: format!(
                "{} basis states enumerated for a sector counted as {dimension}",
                members.len()
            ),
        });
    }
    Ok(members)
}

/// The lowest eigenvalue and eigenvector of a complex Hermitian operator within
/// one particle-number and spin sector: `electrons` occupied spin orbitals, of
/// which `alpha_excess` more α than β.
///
/// The complex counterpart of [`super::ground_state_in_sector`], with the same
/// sector convention (spin orbital `2p` is α, `2p + 1` is β) and the same
/// meaning: for a mapped electronic Hamiltonian it is full configuration
/// interaction in that sector, including whatever scalar offset the identity
/// string carries. The vector comes back in the full space, zero outside the
/// sector.
///
/// Only the sector block is built (see the module documentation), it must be
/// Hermitian and closed to [`HERMITICITY_TOLERANCE`] — a tolerance relative to
/// the operator without its identity term, so that the scalar offset does not
/// decide either question — and it is diagonalised by [`hermitian::eigh`] with
/// the offset on its diagonal. For a sum with exactly real coefficients the
/// real part of the block is the real function's block bit for bit, the terms
/// being summed in the same order; the eigensolvers differ, so the energies
/// agree to roundoff and not to the bit.
///
/// # Gauge
///
/// An eigenvector is defined up to a phase. The one returned has its first
/// component, in ascending basis-state index, whose magnitude is at least
/// [`GAUGE_FRACTION`] of the largest one real and positive (its imaginary part
/// is exactly zero). That is deterministic, and stable against the noise in
/// components that vanish by symmetry; it is not a continuous choice along a
/// path on which that component changes. In a degenerate ground space the
/// vector is one member of it and no particular one is promised.
///
/// # Memory
///
/// [`workspace_bytes`] is the quote. The scratch part is reserved from `ctx`
/// until return; the returned vector is checked against the budget and not
/// held, as its lifetime is the caller's.
///
/// # Errors
/// Returns [`QError::Unsupported`] above [`MAX_SECTOR_QUBITS`] or
/// [`MAX_SECTOR_DIMENSION`]; [`QError::InvalidInput`] for a combination that is
/// not a sector, or an operator that couples the sector to states outside it;
/// [`QError::Numeric`] for a nonfinite coefficient or entry, a coefficient or
/// entry whose modulus overflows, or a block or identity coefficient that is
/// not Hermitian; [`QError::MemoryExceeded`]; [`QError::Cancelled`]; and the
/// eigensolver's own failures.
#[allow(
    clippy::cast_possible_truncation,
    reason = "a member index is below 2^20, the qubit ceiling of this function"
)]
pub fn ground_state_in_sector(
    ctx: &Ctx,
    h: &PauliSum,
    electrons: usize,
    alpha_excess: usize,
) -> Result<(f64, Vec<Complex>)> {
    const OPERATION: &str = "fock::complex::ground_state_in_sector";
    ctx.check_cancelled()?;
    let qubits = h.qubits();
    let dimension = admitted_dimension(qubits, electrons, alpha_excess)?;
    let scale = coefficient_scale(ctx, h, OPERATION)?;
    ctx.memory()
        .check(workspace_bytes(qubits, electrons, alpha_excess)?)?;
    let work = ctx
        .child("fock/complex/sector")
        .reserve_memory(sector_scratch_bytes(dimension)?)?;

    let members = sector_members(&work, qubits, electrons, alpha_excess, dimension)?;
    let assembled = assemble(&work, h, &members, OPERATION)?;
    let scale = entry_scale(&work, &assembled.block, scale, OPERATION)?;
    let leak = assembled.leak;
    if leak > HERMITICITY_TOLERANCE * scale {
        return Err(QError::InvalidInput {
            field: "sector".into(),
            message: format!(
                "the operator sends a basis state of the sector outside it with amplitude \
                 {leak:.3e}, above {HERMITICITY_TOLERANCE:e} of the scale {scale:.3e} of the \
                 operator without its identity term; the sector is not an invariant subspace, \
                 so no eigenvalue of its block is an eigenvalue of the operator"
            ),
        });
    }
    let block = hermitian_part(&work, assembled, scale, OPERATION)?;
    let (values, vectors) = hermitian::eigh(&work, &block)?;

    let largest = (0..dimension).fold(0.0_f64, |m, r| m.max(magnitude(vectors.get(r, 0))));
    let pivot = (0..dimension)
        .find(|&r| magnitude(vectors.get(r, 0)) >= GAUGE_FRACTION * largest)
        .filter(|_| largest > 0.0 && largest.is_finite())
        .ok_or_else(|| numeric(OPERATION, "the eigenvector has no finite norm".into()))?;
    let anchor = vectors.get(pivot, 0);
    let modulus = magnitude(anchor);
    let phase = Complex::new(anchor.re / modulus, -anchor.im / modulus);
    let mut vector = vec![Complex::ZERO; 1usize << qubits];
    for (r, &bits) in members.iter().enumerate() {
        vector[bits as usize] = vectors.get(r, 0) * phase;
    }
    vector[members[pivot] as usize] = Complex::real(modulus);
    work.check_cancelled()?;
    Ok((values[0], vector))
}

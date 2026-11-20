//! Native Mayer and Löwdin-Wiberg atom-pair indices.
//!
//! For total density P, spin density R = P_alpha - P_beta and overlap S,
//! Mayer's index sums `(PS)_mu,nu (PS)_nu,mu + (RS)_mu,nu (RS)_nu,mu`
//! over functions mu in A and nu in B. The Löwdin-Wiberg convention sums
//! `[(S^(1/2) P S^(1/2))_mu,nu]^2` over the same functions, using the
//! **total density only**, including for open shells. It is not an NBO/NAO
//! index or a silently spin-corrected variant. Atomic diagonals are excluded;
//! every unordered atom pair is retained, without thresholding or clamping.
//!
//! These are basis-dependent partitions, not observables. Negative Mayer
//! indices are retained. Supplied densities need not be idempotent; these
//! routines do not certify density representability or physical accuracy.
//! Scalar-generic contraction kernels preserve supplied density/metric tangents;
//! the native f64 overlap square root does not supply its own AD or SCF response.
//!
//! Equations: ORCA 6.1 manual §5.1.2 (5.10, 5.12) and §5.1.4 (5.13),
//! <https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/population.html>.
//! This is a native implementation of the equations, not an ORCA interface.

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{basis::SampleScalar, dense::Matrix, dual::Real, workspace::Reservation};

#[cfg(test)]
mod tests;

/// Versioned conventions, packing, and density interpretation.
pub const METHOD: &str = "native-mayer-lowdin-wiberg/1";
/// Relative leading-value symmetry tolerance for supplied real matrices.
pub const SYMMETRY_TOLERANCE: f64 = 1e-9;

/// Separate contributions to the Mayer index; their sum is the reported index.
#[derive(Debug, Clone, Copy)]
pub struct Mayer<T> {
    /// Total-density contribution.
    pub charge: T,
    /// Spin-density contribution, zero when no spin density was supplied.
    pub spin: T,
}

/// One unordered atom pair, using zero-based caller atom indices.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pair {
    /// Atom indices in strictly increasing order.
    pub atoms: [usize; 2],
    /// Mayer index, including the explicit spin contribution.
    pub mayer: f64,
    /// Part of Mayer's index contributed by R = P_alpha - P_beta.
    pub mayer_spin: f64,
    /// Wiberg index in the symmetric Löwdin basis, using total density only.
    pub wiberg_lowdin: f64,
}

/// Owned indices; output/conversion storage remains charged until this drops.
#[derive(Debug)]
pub struct Analysis<'a> {
    pairs: Vec<Pair>,
    /// Number of supplied basis functions.
    pub functions: usize,
    /// Number of caller atom labels, including labels with no functions.
    pub atoms: usize,
    /// Tr(P S), without electron-count normalization.
    pub electrons: f64,
    /// Tr(R S), when a spin density was supplied.
    pub spin_electrons: Option<f64>,
    /// Relative max-element residual of the native square root, ||root²-S||max.
    /// This is a numerical diagnostic, not an index-error bound.
    pub overlap_root_residual: f64,
    _retained: Reservation<'a>,
}

impl Analysis<'_> {
    /// Lexicographically ordered pairs; no zero or negative index is omitted.
    #[must_use]
    pub fn pairs(&self) -> &[Pair] {
        &self.pairs
    }
}

/// Conservative simultaneous work plus retained/conversion storage.
/// Caller input matrices and any later retained result document are additional.
///
/// # Errors
/// Refuses empty dimensions, invalid atom counts and size overflow.
pub fn workspace_bytes(functions: usize, atoms: usize) -> Result<u64> {
    let (work, retained) = storage(functions, atoms)?;
    work.checked_add(retained).ok_or_else(overflow)
}

/// Count upper-triangle atom pairs, excluding the diagonal.
///
/// # Errors
/// Refuses zero atoms and count overflow.
pub fn pair_count(atoms: usize) -> Result<usize> {
    if atoms == 0 {
        return Err(invalid("at least one atom label is required"));
    }
    atoms
        .checked_mul(atoms - 1)
        .map(|n| n / 2)
        .ok_or_else(overflow)
}

fn storage(n: usize, atoms: usize) -> Result<(u64, u64)> {
    if n == 0 {
        return Err(invalid("at least one basis function is required"));
    }
    let pairs = pair_count(atoms)?;
    let work = n
        .checked_mul(n)
        .and_then(|x| x.checked_mul(12 * 8))
        .and_then(|x| n.checked_mul(64).and_then(|v| x.checked_add(v)))
        .ok_or_else(overflow)?;
    // Mayer/Wiberg temporary vectors, native pairs and schema conversion coexist.
    let retained = pairs
        .checked_mul(128)
        .and_then(|x| atoms.checked_mul(64).and_then(|v| x.checked_add(v)))
        .and_then(|x| x.checked_add(16 * 1024))
        .ok_or_else(overflow)?;
    Ok((class_bytes(work)?, class_bytes(retained)?))
}

fn class_bytes(bytes: usize) -> Result<u64> {
    let bytes = bytes.checked_add((1 << 20) - 1).ok_or_else(overflow)?;
    let bytes = (bytes >> 20).max(1) << 20;
    if isize::try_from(bytes).is_err() {
        return Err(overflow());
    }
    u64::try_from(bytes).map_err(|_| overflow())
}

/// Analyze a supplied real coefficient density with a native symmetric overlap
/// square root. `spin` is the difference density, not the alpha density.
/// Owners explicitly map each function to an atom; shell contiguity is not assumed.
/// The established Löwdin helper refuses eigenvalues below -1e-10 and clamps
/// smaller negative roundoff to zero; no overlap-rank truncation is introduced.
///
/// # Errors
/// Refuses shape/owner/symmetry/finiteness errors, negative overlap eigenvalues outside
/// the stated roundoff policy, nonfinite arithmetic, memory failure and cancellation.
pub fn analyze<'a>(
    ctx: &'a Ctx,
    total: &Matrix<f64>,
    spin: Option<&Matrix<f64>>,
    overlap: &Matrix<f64>,
    owners: &[usize],
    atoms: usize,
) -> Result<Analysis<'a>> {
    let n = total.rows();
    validate(ctx, total, spin, overlap, owners, atoms)?;
    let (work, retained) = storage(n, atoms)?;
    ctx.memory()
        .check(work.checked_add(retained).ok_or_else(overflow)?)?;
    let retained = Reservation::new(ctx, retained)?;
    let _work = Reservation::new(ctx, work)?;
    let _stage = ctx.stage("properties/bond-orders");
    let root = crate::population::sqrt_sym(ctx, overlap)?;
    let half = multiply(ctx, &root, total)?;
    let mut orthogonal = multiply(ctx, &half, &root)?;
    // Mathematically symmetric; make its floating-point representation explicit
    // before the squared-density convention, independent of atom-label order.
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..i {
            let value = 0.5 * orthogonal.get(i, j) + 0.5 * orthogonal.get(j, i);
            orthogonal.set(i, j, value);
            orthogonal.set(j, i, value);
        }
    }
    let count = pair_count(atoms)?;
    let mut mayer = vec![
        Mayer {
            charge: 0.0,
            spin: 0.0
        };
        count
    ];
    mayer_unchecked(ctx, total, spin, overlap, owners, atoms, &mut mayer)?;
    let mut wiberg = vec![0.0; count];
    wiberg_into(ctx, &orthogonal, owners, atoms, &mut wiberg)?;
    let mut pairs = Vec::with_capacity(count);
    for a in 0..atoms {
        ctx.check_cancelled()?;
        for b in a + 1..atoms {
            let i = pair_index(a, b, atoms, count);
            pairs.push(Pair {
                atoms: [a, b],
                mayer: finite(mayer[i].charge + mayer[i].spin)?,
                mayer_spin: mayer[i].spin,
                wiberg_lowdin: wiberg[i],
            });
        }
    }
    Ok(Analysis {
        pairs,
        functions: n,
        atoms,
        electrons: trace_product(ctx, total, overlap)?,
        spin_electrons: spin.map(|r| trace_product(ctx, r, overlap)).transpose()?,
        overlap_root_residual: root_residual(ctx, &root, overlap)?,
        _retained: retained,
    })
}

/// Scalar-generic Mayer contraction into caller-owned upper-triangle storage.
/// Leading values must be symmetric; supplied tangents are propagated, not
/// inferred. No overlap square root or density representability check is made.
/// The output is overwritten and may be partial after an error. Input/output
/// storage belongs to the caller; matrix-product scratch is admitted here.
///
/// # Errors
/// Refuses malformed/nonfinite inputs, wrong output length, memory failure,
/// nonfinite arithmetic (including derivative components), and cancellation.
pub fn mayer_into<T: Real + SampleScalar>(
    ctx: &Ctx,
    total: &Matrix<T>,
    spin: Option<&Matrix<T>>,
    overlap: &Matrix<T>,
    owners: &[usize],
    atoms: usize,
    output: &mut [Mayer<T>],
) -> Result<()> {
    validate(ctx, total, spin, overlap, owners, atoms)?;
    if output.len() != pair_count(atoms)? {
        return Err(invalid("wrong Mayer output length"));
    }
    let bytes = total
        .rows()
        .checked_mul(total.rows())
        .and_then(|x| x.checked_mul(size_of::<T>()))
        .ok_or_else(overflow)?;
    let _work = Reservation::new(ctx, class_bytes(bytes)?)?;
    mayer_unchecked(ctx, total, spin, overlap, owners, atoms, output)
}

fn mayer_unchecked<T: Real + SampleScalar>(
    ctx: &Ctx,
    total: &Matrix<T>,
    spin: Option<&Matrix<T>>,
    overlap: &Matrix<T>,
    owners: &[usize],
    atoms: usize,
    output: &mut [Mayer<T>],
) -> Result<()> {
    output.fill(Mayer {
        charge: T::ZERO,
        spin: T::ZERO,
    });
    for (is_spin, density) in [(false, Some(total)), (true, spin)] {
        let Some(density) = density else {
            continue;
        };
        let ps = multiply(ctx, density, overlap)?;
        for (mu, &a) in owners.iter().enumerate() {
            ctx.check_cancelled()?;
            for (nu, &b) in owners.iter().enumerate() {
                if a >= b {
                    continue;
                }
                let i = pair_index(a, b, atoms, output.len());
                let value = finite(ps.get(mu, nu) * ps.get(nu, mu))?;
                let entry = if is_spin {
                    &mut output[i].spin
                } else {
                    &mut output[i].charge
                };
                *entry = finite(*entry + value)?;
            }
        }
    }
    ctx.check_cancelled()
}

/// Scalar-generic Wiberg contraction of a supplied orthonormal-basis **total**
/// density. This function does not construct or differentiate the Löwdin root.
/// Output packing and partial-error behavior are the same as [`mayer_into`].
/// No spin correction is added. No matrix or output allocation occurs here.
///
/// # Errors
/// Refuses shape/owner/symmetry/finiteness errors, wrong output length,
/// nonfinite arithmetic (including derivative components), and cancellation.
pub fn wiberg_into<T: Real + SampleScalar>(
    ctx: &Ctx,
    orthogonal_density: &Matrix<T>,
    owners: &[usize],
    atoms: usize,
    output: &mut [T],
) -> Result<()> {
    labels(ctx, orthogonal_density.rows(), owners, atoms)?;
    matrix(ctx, orthogonal_density, owners.len())?;
    if output.len() != pair_count(atoms)? {
        return Err(invalid("wrong Wiberg output length"));
    }
    output.fill(T::ZERO);
    for (mu, &a) in owners.iter().enumerate() {
        ctx.check_cancelled()?;
        for (nu, &b) in owners.iter().enumerate() {
            if a >= b {
                continue;
            }
            let i = pair_index(a, b, atoms, output.len());
            let value = orthogonal_density.get(mu, nu);
            output[i] = finite(output[i] + value * value)?;
        }
    }
    ctx.check_cancelled()
}

fn multiply<T: Real + SampleScalar>(ctx: &Ctx, a: &Matrix<T>, b: &Matrix<T>) -> Result<Matrix<T>> {
    let n = a.rows();
    let mut out = Matrix::zeros(n, n);
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..n {
            if j.is_multiple_of(32) {
                ctx.check_cancelled()?;
            }
            let mut value = T::ZERO;
            for k in 0..n {
                value += a.get(i, k) * b.get(k, j);
            }
            out.set(i, j, finite(value)?);
        }
    }
    Ok(out)
}

fn validate<T: Real + SampleScalar>(
    ctx: &Ctx,
    p: &Matrix<T>,
    r: Option<&Matrix<T>>,
    s: &Matrix<T>,
    owners: &[usize],
    atoms: usize,
) -> Result<()> {
    labels(ctx, p.rows(), owners, atoms)?;
    matrix(ctx, p, owners.len())?;
    matrix(ctx, s, owners.len())?;
    if let Some(r) = r {
        matrix(ctx, r, owners.len())?;
    }
    Ok(())
}

fn labels(ctx: &Ctx, n: usize, owners: &[usize], atoms: usize) -> Result<()> {
    ctx.check_cancelled()?;
    pair_count(atoms)?;
    if n == 0 || owners.len() != n || owners.iter().any(|&a| a >= atoms) {
        return Err(invalid(
            "provide one valid atom owner per nonempty basis function",
        ));
    }
    Ok(())
}

fn matrix<T: Real + SampleScalar>(ctx: &Ctx, a: &Matrix<T>, n: usize) -> Result<()> {
    if a.rows() != n || a.cols() != n {
        return Err(invalid("matrices must be square and conforming"));
    }
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..n {
            if !a.get(i, j).is_finite() {
                return Err(invalid("matrix contains nonfinite components"));
            }
            let x = a.get(i, j).value();
            let y = a.get(j, i).value();
            if (x - y).abs() > SYMMETRY_TOLERANCE * (1.0 + x.abs().max(y.abs())) {
                return Err(invalid("real input matrices must be symmetric"));
            }
        }
    }
    Ok(())
}

fn pair_index(a: usize, b: usize, atoms: usize, count: usize) -> usize {
    count - (atoms - a) * (atoms - a - 1) / 2 + b - a - 1
}

fn trace_product(ctx: &Ctx, p: &Matrix<f64>, s: &Matrix<f64>) -> Result<f64> {
    let mut total = 0.0;
    for i in 0..p.rows() {
        ctx.check_cancelled()?;
        for j in 0..p.cols() {
            total += p.get(i, j) * s.get(j, i);
        }
    }
    finite(total)
}

fn root_residual(ctx: &Ctx, root: &Matrix<f64>, s: &Matrix<f64>) -> Result<f64> {
    let squared = multiply(ctx, root, root)?;
    let mut difference = 0.0_f64;
    let mut scale = 1.0_f64;
    for (&a, &b) in squared.as_slice().iter().zip(s.as_slice()) {
        difference = difference.max(finite(a - b)?.abs());
        scale = scale.max(b.abs());
    }
    finite(difference / scale)
}

fn finite<T: SampleScalar>(value: T) -> Result<T> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(QError::Numeric {
            operation: "bond-orders".into(),
            message: "nonfinite index or matrix arithmetic".into(),
        })
    }
}
fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "bond_orders".into(),
        message: message.into(),
    }
}
fn overflow() -> QError {
    invalid("bond-order allocation/count overflow")
}

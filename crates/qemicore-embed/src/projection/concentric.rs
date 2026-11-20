//! Concentric localisation of the embedded subsystem's virtual orbitals.
//!
//! The truncation of Claudino and Mayhall. The correlated method of a
//! projection embedding otherwise sees every virtual orbital of the
//! molecule, so it costs per electron pair what it would cost on the whole
//! molecule. Here the virtual space is rebuilt as a sequence of **shells**
//! that grow outwards from the subsystem's atoms, and only the first few are
//! handed to the correlated method.
//!
//! # Construction
//!
//! The virtual orbitals are the embedded canonical orbitals above the
//! subsystem's occupied ones, *without* the environment's level-shifted
//! orbitals: those are occupied orbitals of the environment that the
//! projector lifted, not virtuals, and they are removed from the correlated
//! space altogether (they are recognised as [`crate::pipeline`] recognises
//! them, by an energy above [`SHIFTED_ORBITAL_CUT`] times the shift, and the
//! step is refused when their number is not the environment's).
//!
//! * **Shell 0.** With `A` the basis functions on the subsystem's atoms, the
//!   virtuals are projected onto them, `C′ = S_AA⁻¹ S_A· C_vir`, and the
//!   overlap of the projections with the virtuals themselves is decomposed,
//!
//!   ```text
//!   C′ᵀ S_A· C_vir = (S_AA^{-1/2} S_A· C_vir)ᵀ (S_AA^{-1/2} S_A· C_vir) = V Σ Vᵀ.
//!   ```
//!
//!   The right vectors with a singular value above the threshold span shell
//!   0, at most as many as `A` has functions; the rest are the kernel. The
//!   decomposition is taken of the factor `S_AA^{-1/2} S_A· C_vir`, whose
//!   right vectors are the same and whose singular values are the square
//!   roots, so the threshold is compared with their squares.
//! * **Shell n + 1.** The embedded Fock operator couples the last shell to
//!   the kernel, `C_nᵀ F C_ker,n = U Σ Vᵀ`, and the kernel's rotation by the
//!   right vectors with a singular value above the threshold is the next
//!   shell; the remainder is the next kernel. `F` is diagonal in the
//!   embedded canonical orbitals, with their energies, so the coupling is
//!   formed there.
//! * A kernel the last shell does not couple to at all (every singular
//!   value at or below the threshold) can never be reached by the recursion.
//!   If shells are still asked for it is taken whole as the last shell and
//!   reported as [`VirtualTruncation::decoupled_remainder`], so that asking
//!   for enough shells always returns the whole virtual space.
//!
//! The retained shells are then diagonalised in `F` (pseudo-canonical
//! orbitals), which leaves the occupied–virtual block zero and makes the
//! reference canonical for `(T)`.
//!
//! # Counting
//!
//! [`ConcentricSettings::shells`] counts shells from the zeroth: `1` is the
//! projection shell alone, `2` adds one Fock-coupled shell — the "double-ζ"
//! model of the Q-Chem manual — and so on.
//!
//! # Sources
//!
//! The equations are those of the Q-Chem manual's account of the method
//! (§11.6.1, eqs. 11.111–11.117), read in full; the JCTC article itself
//! could not be read (paywalled), so where the two might differ this follows
//! the manual: **unverified convention** against the article for the choice
//! of coupling each new shell to the last shell only (the `nbed` package
//! couples to all shells so far) and for the treatment of a decoupled
//! kernel (as `nbed`: appended).

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use qemicore_tensor::workspace::Reservation;

use super::Embedded;
use crate::Reference;
use crate::linear::{self, mebibytes, symmetrized};
use crate::pipeline::SHIFTED_ORBITAL_CUT;

/// Settings of the concentric-localisation truncation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConcentricSettings {
    /// Shells kept, counted from the zeroth (the projection shell): at
    /// least one.
    pub shells: usize,
    /// Singular values at or below this are the kernel: of the projected
    /// overlap for shell 0 (dimensionless, in `[0, 1]`), of the Fock
    /// coupling for the later shells (Hartree). In `(0, 1e-2]`.
    pub threshold: f64,
}

impl Default for ConcentricSettings {
    fn default() -> Self {
        Self {
            shells: 2,
            threshold: 1e-10,
        }
    }
}

/// What a concentric-localisation truncation kept.
#[derive(Debug, Clone, PartialEq)]
pub struct VirtualTruncation {
    /// Shells asked for.
    pub shells_requested: usize,
    /// Orbitals in each shell built, the zeroth first. Shorter than
    /// `shells_requested` when the virtual space ran out first.
    pub shell_sizes: Vec<usize>,
    /// Virtual orbitals handed to the correlated method.
    pub retained: usize,
    /// Virtual orbitals of the embedded subsystem, the environment's
    /// level-shifted orbitals not counted.
    pub total: usize,
    /// The environment's level-shifted orbitals removed from the correlated
    /// space; the untruncated calculation keeps them.
    pub environment_orbitals_removed: usize,
    /// Orbitals of the last shell that are a kernel no shell couples to,
    /// taken whole; zero when the recursion did not run dry.
    pub decoupled_remainder: usize,
    /// The singular-value threshold used.
    pub threshold: f64,
}

impl VirtualTruncation {
    /// Whether every virtual orbital was retained: the truncation then
    /// differs from the untruncated calculation only by the environment's
    /// level-shifted orbitals.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.retained == self.total
    }
}

/// The subsystem's occupied orbitals and the retained virtual shells.
#[derive(Debug, Clone)]
pub(crate) struct Truncated {
    /// `nbf × (n_A + retained)`: occupied first, then pseudo-canonical
    /// virtuals ascending.
    pub(crate) coefficients: Matrix<f64>,
    /// Their energies.
    pub(crate) orbital_energies: Vec<f64>,
    /// What was kept.
    pub(crate) report: VirtualTruncation,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

/// Refuse settings that cannot be honoured.
///
/// # Errors
/// [`QError::InvalidInput`] for no shells or a threshold outside
/// `(0, 1e-2]`.
pub(crate) fn check(settings: &ConcentricSettings) -> Result<()> {
    if settings.shells == 0 {
        return Err(invalid(
            "embed.projection.concentric.shells",
            "at least one shell is kept: the zeroth is the projection of the subsystem's basis \
             functions onto the virtual space"
                .into(),
        ));
    }
    if !(settings.threshold.is_finite() && settings.threshold > 0.0 && settings.threshold <= 1e-2) {
        return Err(invalid(
            "embed.projection.concentric.threshold",
            format!(
                "the singular-value threshold must lie in (0, 1e-2]; got {:e}",
                settings.threshold
            ),
        ));
    }
    Ok(())
}

/// Storage the truncation is admitted for, in bytes: twelve `nbf × nbf`
/// matrices, rounded up to a mebibyte.
///
/// # Errors
/// [`QError::InvalidInput`] if the count overflows.
pub fn workspace_bytes(nbf: usize) -> Result<u64> {
    mebibytes(linear::squares(12, nbf))
}

/// The first `count` columns of `m`, and the rest.
fn split(m: &Matrix<f64>, count: usize) -> Result<(Matrix<f64>, Matrix<f64>)> {
    Ok((
        linear::columns(m, 0..count)?,
        linear::columns(m, count..m.cols())?,
    ))
}

/// `leftᵀ diag(energies) right`.
fn coupling(left: &Matrix<f64>, energies: &[f64], right: &Matrix<f64>) -> Result<Matrix<f64>> {
    let mut scaled = right.clone();
    for col in 0..right.cols() {
        for (row, energy) in energies.iter().enumerate() {
            scaled.set(row, col, energy * right.get(row, col));
        }
    }
    left.transpose().matmul(&scaled)
}

/// The shells, each as columns over the virtual orbitals, and the size of a
/// decoupled kernel taken as the last of them.
fn shells(
    ctx: &Ctx,
    projection: &Matrix<f64>,
    energies: &[f64],
    settings: &ConcentricSettings,
) -> Result<(Vec<Matrix<f64>>, usize)> {
    let first = linear::svd(ctx, projection)?;
    let zeroth = first
        .sigma
        .iter()
        .filter(|s| **s * **s > settings.threshold)
        .count();
    let (span, mut kernel) = split(&first.v, zeroth)?;
    let mut built = vec![span];
    let mut decoupled = 0;
    while built.len() < settings.shells && kernel.cols() > 0 {
        ctx.check_cancelled()?;
        let last = &built[built.len() - 1];
        let (count, rotated) = if last.cols() == 0 {
            (0, None)
        } else {
            let decomposed = linear::svd(ctx, &coupling(last, energies, &kernel)?)?;
            let count = decomposed
                .sigma
                .iter()
                .filter(|s| **s > settings.threshold)
                .count();
            (count, Some(kernel.matmul(&decomposed.v)?))
        };
        let Some(rotated) = rotated.filter(|_| count > 0) else {
            decoupled = kernel.cols();
            built.push(kernel);
            break;
        };
        let (span, rest) = split(&rotated, count)?;
        built.push(span);
        kernel = rest;
    }
    Ok((built, decoupled))
}

/// Build the shells of `embedded`'s virtual space around the atoms flagged
/// in `inside` and return the subsystem's orbitals with the first
/// `settings.shells` of them.
///
/// # Errors
/// [`QError::Numeric`] when the embedded orbitals do not separate into the
/// subsystem's and the environment's shifted ones, or the subsystem's block
/// of the overlap is not positive definite; [`QError::MemoryExceeded`] and
/// [`QError::Cancelled`].
pub(crate) fn truncate(
    ctx: &Ctx,
    reference: &Reference<'_>,
    inside: &[bool],
    embedded: &Embedded,
    level_shift: f64,
    settings: &ConcentricSettings,
) -> Result<Truncated> {
    ctx.check_cancelled()?;
    let nbf = embedded.coefficients.rows();
    let nmo = embedded.coefficients.cols();
    let (n_a, n_b) = (embedded.subsystem, embedded.environment);
    let kept = nmo - n_b;
    let energies = &embedded.orbital_energies;
    let cut = SHIFTED_ORBITAL_CUT * level_shift;
    if energies[..kept].iter().any(|e| *e >= cut) || energies[kept..].iter().any(|e| *e < cut) {
        return Err(QError::Numeric {
            operation: "embed/projection/concentric".into(),
            message: format!(
                "the embedded orbitals do not separate into {kept} below and {n_b} above half \
                 the level shift: the environment's orbitals cannot be told from the \
                 subsystem's virtuals"
            ),
        });
    }
    let _workspace = Reservation::new(ctx, workspace_bytes(nbf)?)?;
    let total = kept - n_a;
    let virtual_energies = &energies[n_a..kept];
    let virtuals = linear::columns(&embedded.coefficients, n_a..kept)?;

    // S_AA^{-1/2} S_A· C_vir over the subsystem's basis functions.
    let functions: Vec<usize> = (0..nbf)
        .filter(|&mu| inside[reference.function_atoms[mu]])
        .collect();
    let mut block = Matrix::zeros(functions.len(), functions.len());
    for (row, &mu) in functions.iter().enumerate() {
        for (col, &nu) in functions.iter().enumerate() {
            block.set(row, col, reference.overlap.get(mu, nu));
        }
    }
    let inverse_half = linear::lowdin(ctx, &symmetrized(&block))?.inverse_half;
    let overlapped = reference.overlap.matmul(&virtuals)?;
    let mut rows = Matrix::zeros(functions.len(), total);
    for (row, &mu) in functions.iter().enumerate() {
        for a in 0..total {
            rows.set(row, a, overlapped.get(mu, a));
        }
    }
    let projection = inverse_half.matmul(&rows)?;

    let (built, decoupled_remainder) = shells(ctx, &projection, virtual_energies, settings)?;
    let shell_sizes: Vec<usize> = built.iter().map(Matrix::cols).collect();
    let retained: usize = shell_sizes.iter().sum();
    let mut data = Vec::with_capacity(total * retained);
    for shell in &built {
        data.extend_from_slice(shell.as_slice());
    }
    let span = Matrix::from_col_major(total, retained, data)?;

    // Pseudo-canonical orbitals of the retained space.
    let (shell_energies, canonical) = if retained == 0 {
        (Vec::new(), Matrix::zeros(nbf, 0))
    } else {
        let fock = symmetrized(&coupling(&span, virtual_energies, &span)?);
        let (shell_energies, rotation) = linalg::eigh(ctx, &fock)?;
        (shell_energies, virtuals.matmul(&span)?.matmul(&rotation)?)
    };

    let mut data = Vec::with_capacity(nbf * (n_a + retained));
    for i in 0..n_a {
        data.extend_from_slice(embedded.coefficients.column(i));
    }
    data.extend_from_slice(canonical.as_slice());
    let coefficients = Matrix::from_col_major(nbf, n_a + retained, data)?;
    let mut orbital_energies = energies[..n_a].to_vec();
    orbital_energies.extend_from_slice(&shell_energies);
    if !coefficients.all_finite() || orbital_energies.iter().any(|e| !e.is_finite()) {
        return Err(QError::Numeric {
            operation: "embed/projection/concentric".into(),
            message: "the truncated virtual orbitals are not finite".into(),
        });
    }
    Ok(Truncated {
        coefficients,
        orbital_energies,
        report: VirtualTruncation {
            shells_requested: settings.shells,
            shell_sizes,
            retained,
            total,
            environment_orbitals_removed: n_b,
            decoupled_remainder,
            threshold: settings.threshold,
        },
    })
}

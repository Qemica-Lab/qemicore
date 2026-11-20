//! Parent-funded sampling and text ownership for complete cube requests.
use super::{
    BasisSet, CHUNK, Ctx, CubeFile, CubeGrid, Field, Matrix, Molecule, OrbitalSource, Orbitals,
    Point, QError, Result, SpinDensity, Which,
};

/// Rendered cubes whose full output/scratch allowance remains parent-funded.
///
/// Borrow the files while their owner is live, or explicitly transfer them to
/// caller-owned storage with [`Self::into_files`]. Cloning does not silently
/// duplicate large strings under the same quota: this type is not `Clone`.
#[derive(Debug)]
pub struct OwnedCubes {
    files: Vec<CubeFile>,
    // Declaration order drops all text before releasing the quota.
    _memory: Option<Ctx>,
}

impl OwnedCubes {
    /// Borrow the rendered files without releasing their admission.
    pub fn files(&self) -> &[CubeFile] {
        &self.files
    }

    /// Transfer the files to caller ownership and release their quota.
    /// The caller assumes responsibility for storage after this boundary.
    pub fn into_files(self) -> Vec<CubeFile> {
        self.files
    }
}

const SUBTITLE_BYTES: usize = 1024;

/// Whole owned-rendering peak, excluding caller-owned inputs.
///
/// Includes every accumulated cube string/name plus the largest sampling peak:
/// grid, values, typed coordinate chunk, field row and Gaussian scratch, or the
/// native potential output/kernel quote. It does no numerical sampling and
/// returns zero for an empty request. This quotes storage; [`render_owned`]
/// reserves and retains it. Not a process-RSS or worker-stack bound.
///
/// # Errors
/// Refuses invalid native bases/grids/geometry, overflow and cancellation.
pub fn workspace_bytes(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    fields: &[Field],
    grid: &CubeGrid,
) -> Result<u64> {
    ctx.check_cancelled()?;
    if fields.is_empty() {
        return Ok(0);
    }
    let title = title_bytes(basis)?;
    let text =
        qemicore_props::cube::text_workspace_bytes_with_lengths(mol, grid, title, SUBTITLE_BYTES)?;
    // The text quote excludes the originals. Fund their growth, file names and
    // CubeFile headers independently; the vector is allocated at exact length.
    let originals = add(
        multiply(
            3,
            number(title.checked_add(SUBTITLE_BYTES).ok_or_else(invalid)?)?,
        )?,
        512,
    )?;
    let all_text = multiply(number(fields.len())?, add(text, originals)?)?;
    let gaussian = qemicore_dft::basis_eval::workspace_bytes(ctx, basis, 1, false)?;
    let points = grid.len(); // checked by the source text quote above
    let n = basis.n_functions();
    let mut sampling = 0;
    for field in fields {
        ctx.check_cancelled()?;
        let bytes = if *field == Field::Potential {
            // Probe coordinates and final molecular values coexist with the
            // electronic output and native block scratch inside this quote.
            add(
                multiply(32, number(points)?)?,
                qemicore_ints::esp::workspace_bytes(ctx, basis, points)?,
            )?
        } else {
            if matches!(
                field,
                Field::Orbital(0) | Field::SpinOrbital(_, Which::Index(0))
            ) {
                return Err(invalid());
            }
            add(
                add(
                    multiply(32, number(points)?)?,
                    multiply(number(CHUNK.min(points))?, number(size_of::<Point>())?)?,
                )?,
                add(qemicore_props::field::workspace_bytes::<f64>(n)?, gaussian)?,
            )?
        };
        sampling = sampling.max(bytes);
    }
    let total = add(add(all_text, sampling)?, 4096)?;
    isize::try_from(total).map_err(|_| invalid())?;
    ctx.check_cancelled()?;
    Ok(total)
}

/// Render all fields while keeping complete output and scratch admission live.
///
/// Uses the existing native samplers and cube format. Does not run SCF, select
/// a reference or substitute an active-space density. All input buffers are
/// borrowed, so their own lifetime/admission remains the caller's responsibility.
/// The existing [`super::render`] API is unchanged; this is its owned counterpart.
///
/// # Errors
/// Propagates quote/input failures, insufficient memory and cancellation;
/// nonfinite sampled values are refused without returning partial files.
pub fn render_owned(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    orbitals: Option<Orbitals<'_>>,
    fields: &[Field],
    grid: &CubeGrid,
) -> Result<OwnedCubes> {
    render_owned_with_spin(ctx, mol, basis, density, None, orbitals, fields, grid)
}

/// Parent-funded cube rendering with an explicit spin-density source.
/// Input matrices remain caller-owned, including any spin difference.
///
/// # Errors
/// Propagates [`render_owned`]'s failures and refuses missing or malformed
/// requested spin density. No partial files escape on failure.
pub fn render_owned_with_spin(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    spin: Option<SpinDensity<'_>>,
    orbitals: Option<Orbitals<'_>>,
    fields: &[Field],
    grid: &CubeGrid,
) -> Result<OwnedCubes> {
    render_owned_with_orbitals(
        ctx,
        mol,
        basis,
        density,
        spin,
        orbitals.map(OrbitalSource::Restricted),
        fields,
        grid,
    )
}

/// Parent-funded cube rendering from any reference's orbitals.
///
/// The owned counterpart of [`super::render_with_orbitals`]. Every orbital set
/// is borrowed, so an open-shell orbital cube adds no coefficient storage to
/// the quote: [`workspace_bytes`] prices a spin-labelled field exactly as it
/// prices a plain one.
///
/// # Errors
/// Propagates [`render_owned_with_spin`]'s failures and refuses an orbital
/// spelling that does not belong to the supplied reference. No partial files
/// escape on failure.
pub fn render_owned_with_orbitals(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    spin: Option<SpinDensity<'_>>,
    orbitals: Option<OrbitalSource<'_>>,
    fields: &[Field],
    grid: &CubeGrid,
) -> Result<OwnedCubes> {
    let bytes = workspace_bytes(ctx, mol, basis, fields, grid)?;
    if bytes == 0 {
        return Ok(OwnedCubes {
            files: Vec::new(),
            _memory: None,
        });
    }
    super::spin::validate(ctx, basis.n_functions(), spin, fields)?;
    validate(ctx, basis.n_functions(), density, orbitals, fields)?;
    let work = ctx.reserve_memory(bytes)?;
    let stage = work.stage("exports/cubes");
    let files = render_checked(&stage, mol, basis, density, spin, orbitals, fields, grid)?;
    stage.check_cancelled()?;
    drop(stage);
    Ok(OwnedCubes {
        files,
        _memory: Some(work),
    })
}

fn render_checked(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    spin: Option<SpinDensity<'_>>,
    orbitals: Option<OrbitalSource<'_>>,
    fields: &[Field],
    grid: &CubeGrid,
) -> Result<Vec<CubeFile>> {
    let mut out = Vec::with_capacity(fields.len());
    for (index, field) in fields.iter().enumerate() {
        ctx.progress(Some(number(index)?), None, None);
        ctx.check_cancelled()?;
        let (values, subtitle) =
            super::evaluate(ctx, mol, basis, density, spin, orbitals, *field, grid)?;
        for chunk in values.chunks(CHUNK) {
            ctx.check_cancelled()?;
            if chunk.iter().any(|v| !v.is_finite()) {
                return Err(QError::Numeric {
                    operation: "cube export".into(),
                    message: "nonfinite cube values".into(),
                });
            }
        }
        let title = format!("{} in {}, {} points", field.name(), basis.name, grid.len());
        if title.len() > title_bytes(basis)? || subtitle.len() > SUBTITLE_BYTES {
            return Err(invalid());
        }
        out.push(CubeFile {
            name: field.file_name(),
            contents: super::write(mol, grid, &values, &title, &subtitle)?,
        });
    }
    ctx.check_cancelled()?;
    Ok(out)
}

fn validate(
    ctx: &Ctx,
    n: usize,
    density: &Matrix<f64>,
    orbitals: Option<OrbitalSource<'_>>,
    fields: &[Field],
) -> Result<()> {
    if density.rows() != n || density.cols() != n {
        return Err(invalid());
    }
    finite(ctx, density.as_slice())?;
    if fields.iter().any(|f| f.needs_orbitals()) {
        let source = orbitals.ok_or_else(invalid)?;
        if !source.consistent() {
            return Err(invalid());
        }
        // One set for a restricted or restricted open-shell reference, two for
        // an unrestricted one; each is checked whether or not a field names it.
        for set in source.sets().into_iter().flatten() {
            if set.coefficients.rows() != n
                || set.energies.len() != set.coefficients.cols()
                || set.occupied > set.coefficients.cols()
            {
                return Err(invalid());
            }
            finite(ctx, set.coefficients.as_slice())?;
            finite(ctx, set.energies)?;
        }
        // Every spelling, HOMO, LUMO and index is resolved before the quota is
        // reserved, so a refusal never holds memory.
        for &field in fields.iter().filter(|f| f.needs_orbitals()) {
            super::orbitals::locate(field, source, n)?;
        }
    }
    Ok(())
}

fn finite(ctx: &Ctx, values: &[f64]) -> Result<()> {
    for chunk in values.chunks(256) {
        ctx.check_cancelled()?;
        if chunk.iter().any(|v| !v.is_finite()) {
            return Err(invalid());
        }
    }
    Ok(())
}
fn title_bytes(basis: &BasisSet) -> Result<usize> {
    // Canonical field name/index, point count and fixed punctuation fit in 128.
    basis.name.len().checked_add(128).ok_or_else(invalid)
}
fn number(value: usize) -> Result<u64> {
    u64::try_from(value).map_err(|_| invalid())
}
fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b).ok_or_else(invalid)
}
fn multiply(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b).ok_or_else(invalid)
}
fn invalid() -> QError {
    QError::InvalidInput {
        field: "cube.owned_workspace".into(),
        message: "invalid cube inputs or overflowing owned-render workspace".into(),
    }
}

#[cfg(test)]
mod tests;

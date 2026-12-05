//! Evaluating the fields a cube file carries.
//!
//! [`qemicore_props::cube`] knows the format; this knows how to fill it. The
//! workflow selects the molecular Gaussian representation and names the output.
//! Orbital/density contractions live in `qemicore_props::field`, against the
//! shared numerical basis interface, without a DFT or periodic dependency there.
//! The electrostatic-potential path still uses molecular Gaussian integrals.
//!
//! # What can be asked for
//!
//! [`Field::Density`] and [`Field::Potential`] need only the total density, so
//! they work for every reference this build converges. [`Field::Orbital`],
//! [`Field::Homo`] and [`Field::Lumo`] need molecular orbitals, and the plain
//! names are unambiguous only for a restricted closed-shell reference: an
//! unrestricted calculation has two sets, and silently picking the alpha one
//! would produce a picture that is right half the time with nothing on it saying
//! which half. So an open-shell reference is asked by spin instead —
//! [`Field::SpinOrbital`], spelled `alpha-homo`, `beta-lumo`, `alpha:<n>` — and
//! a plain name there is refused, naming the spelling to use. `orbitals`
//! holds the rule for each reference; no spin is ever chosen by default.
//! [`Field::SpinDensity`] uses an explicit actual alpha-minus-beta density,
//! or a known closed-shell zero. Atomic spin populations are not substituted.

use qemicore_basis::BasisSet;
use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_common::error::QError;
use qemicore_mol::{Molecule, Point};
use qemicore_props::cube::{CubeGrid, write};
use qemicore_tensor::dense::Matrix;

mod orbitals;
pub use orbitals::{OccupiedSet, OrbitalSource, Reference, Spin, Which, admit, admit_in_basis};
mod owned;
pub use owned::{
    OwnedCubes, render_owned, render_owned_with_orbitals, render_owned_with_spin, workspace_bytes,
};
mod spin;
pub(crate) use spin::SpinDifference;
pub(crate) mod reference;

/// Points evaluated per pass.
///
/// Bounds the temporary typed-coordinate vector. The property sampler streams
/// one basis row; the full grid and scalar output are admission-checked together
/// with this coordinate buffer and the sampler's additional scratch. Returned
/// cube values retain the existing admission-only ownership policy.
const CHUNK: usize = 8192;

/// The nuclear term of the electrostatic potential diverges at a nucleus, and a
/// grid point can land on one. Distances below this are treated as this, in
/// Bohr.
///
/// A cube of the potential is a picture of the valence region; the core is a
/// spike no colour scale renders anyway. Clamping keeps a single unlucky voxel
/// from turning the whole file into infinities, and it is documented rather than
/// silent because the value *at* a nucleus is then not the potential there.
const NUCLEAR_FLOOR: f64 = 1e-3;

/// Which field a cube carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Field {
    /// The total electron density, `ρ(r) = Σ_μν P_μν φ_μ(r) φ_ν(r)`.
    Density,
    /// Signed alpha-minus-beta electron-number density, in e/bohr^3.
    SpinDensity,
    /// The molecular electrostatic potential — the same quantity the charge fit
    /// is made against, on a grid instead of a surface.
    Potential,
    /// One molecular orbital, by its one-based index in ascending energy.
    Orbital(usize),
    /// The highest occupied molecular orbital.
    Homo,
    /// The lowest unoccupied molecular orbital.
    Lumo,
    /// An orbital of an open-shell reference, asked for by spin: the frontier
    /// orbitals of either an unrestricted or a restricted open-shell reference,
    /// or one column of an unrestricted spin's own set by its one-based index.
    SpinOrbital(Spin, Which),
}

impl Field {
    /// Parse the spelling a job spec uses.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for an unknown name or an unparseable
    /// orbital index, listing what exists.
    pub fn parse(name: &str) -> Result<Self> {
        let lowered = name.trim().to_ascii_lowercase();
        if let Some(index) = lowered.strip_prefix("mo:") {
            let parsed: usize = index.parse().map_err(|_| QError::InvalidInput {
                field: "task.cubes".into(),
                message: format!(
                    "{index:?} is not an orbital number; write \"mo:5\" for the fifth \
                     orbital in ascending energy, counting from one"
                ),
            })?;
            if parsed == 0 {
                return Err(QError::InvalidInput {
                    field: "task.cubes".into(),
                    message: "orbitals are numbered from one, so \"mo:0\" names nothing".into(),
                });
            }
            return Ok(Self::Orbital(parsed));
        }
        for spin in [Spin::Alpha, Spin::Beta] {
            let label = spin.label();
            let Some(rest) = lowered.strip_prefix(label) else {
                continue;
            };
            if let Some(index) = rest.strip_prefix(':') {
                let parsed: usize = index.parse().map_err(|_| QError::InvalidInput {
                    field: "task.cubes".into(),
                    message: format!(
                        "{index:?} is not an orbital number; write \"{label}:5\" for the fifth \
                         {label} orbital, counting from one within that spin's own set"
                    ),
                })?;
                if parsed == 0 {
                    return Err(QError::InvalidInput {
                        field: "task.cubes".into(),
                        message: format!(
                            "orbitals are numbered from one, so \"{label}:0\" names nothing"
                        ),
                    });
                }
                return Ok(Self::SpinOrbital(spin, Which::Index(parsed)));
            }
            match rest {
                "-homo" => return Ok(Self::SpinOrbital(spin, Which::Homo)),
                "-lumo" => return Ok(Self::SpinOrbital(spin, Which::Lumo)),
                _ => {}
            }
        }
        match lowered.as_str() {
            "density" => Ok(Self::Density),
            "spin-density" => Ok(Self::SpinDensity),
            "esp" | "potential" => Ok(Self::Potential),
            "homo" => Ok(Self::Homo),
            "lumo" => Ok(Self::Lumo),
            other => Err(QError::InvalidInput {
                field: "task.cubes".into(),
                message: format!(
                    "unknown cube field {other:?}; this build has \"density\", \"spin-density\", \"esp\", \
                     \"homo\", \"lumo\" and \"mo:<n>\", and for an open-shell reference \
                     \"alpha-homo\", \"alpha-lumo\", \"beta-homo\", \"beta-lumo\", \"alpha:<n>\" \
                     and \"beta:<n>\""
                ),
            }),
        }
    }

    /// The canonical spelling, the one that enters the job's identity and names
    /// the file.
    #[must_use]
    pub fn name(self) -> String {
        match self {
            Self::Density => "density".into(),
            Self::SpinDensity => "spin-density".into(),
            Self::Potential => "esp".into(),
            Self::Homo => "homo".into(),
            Self::Lumo => "lumo".into(),
            Self::Orbital(n) => format!("mo:{n}"),
            Self::SpinOrbital(spin, Which::Homo) => format!("{}-homo", spin.label()),
            Self::SpinOrbital(spin, Which::Lumo) => format!("{}-lumo", spin.label()),
            Self::SpinOrbital(spin, Which::Index(n)) => format!("{}:{n}", spin.label()),
        }
    }

    /// The file name this field is written under, with no colon in it.
    #[must_use]
    pub fn file_name(self) -> String {
        format!("{}.cube", self.name().replace(':', "-"))
    }

    /// Whether the field needs molecular orbitals rather than just a density.
    #[must_use]
    pub fn needs_orbitals(self) -> bool {
        matches!(
            self,
            Self::Orbital(_) | Self::Homo | Self::Lumo | Self::SpinOrbital(..)
        )
    }
}

/// A rendered cube file, ready for a caller to write wherever it likes.
///
/// The contents travel as text rather than being written here on purpose: a
/// chemistry crate that opens files for output has taken a decision — where,
/// under what name, overwriting what — that belongs to whoever invoked it.
#[derive(Debug, Clone, PartialEq)]
pub struct CubeFile {
    /// The suggested file name, e.g. `density.cube`.
    pub name: String,
    /// The cube text.
    pub contents: String,
}

/// One set of orbitals a cube may be taken of.
///
/// On its own this is the set of a restricted closed-shell reference, the one
/// case the plain names are unambiguous for. An open-shell reference supplies
/// its sets through [`OrbitalSource`].
#[derive(Debug, Clone, Copy)]
pub struct Orbitals<'a> {
    /// Coefficients, columns in ascending energy.
    pub coefficients: &'a Matrix<f64>,
    /// Orbital energies, ascending.
    pub energies: &'a [f64],
    /// Occupied orbital count: doubly occupied for a restricted closed-shell
    /// set, singly occupied for one spin of an unrestricted pair.
    pub occupied: usize,
}

/// Explicit source of the signed spin-density field. Absence is not zero.
#[derive(Debug, Clone, Copy)]
pub enum SpinDensity<'a> {
    /// A known restricted closed-shell reference, with exactly zero spin density.
    ClosedShell,
    /// Actual alpha-minus-beta AO density in the supplied full basis.
    Difference(&'a Matrix<f64>),
}

/// Render every requested field.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if an orbital cube was asked for without
/// orbitals or with an index past the basis, and propagates cancellation and
/// memory refusals from the evaluation.
pub fn render(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    orbitals: Option<Orbitals<'_>>,
    fields: &[Field],
    grid: &CubeGrid,
) -> Result<Vec<CubeFile>> {
    render_with_spin(ctx, mol, basis, density, None, orbitals, fields, grid)
}

/// Render fields with an explicitly supplied spin-density convention.
///
/// Spin density is alpha minus beta electron-number density, not magnetization
/// or spin angular momentum. The inputs remain caller-owned. Other fields use
/// exactly the same sampling and formatting as [`render`].
///
/// # Errors
/// In addition to [`render`]'s errors, refuses a requested spin field without
/// a source or with a malformed/nonfinite/non-Hermitian difference matrix.
pub fn render_with_spin(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    spin: Option<SpinDensity<'_>>,
    orbitals: Option<Orbitals<'_>>,
    fields: &[Field],
    grid: &CubeGrid,
) -> Result<Vec<CubeFile>> {
    render_with_orbitals(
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

/// Render fields from any reference's orbitals: one restricted set, the two
/// sets of an unrestricted reference, or the shared set of a restricted
/// open-shell one.
///
/// [`render`] and [`render_with_spin`] are this with a restricted set, and
/// their output for the fields they already drew is unchanged. Nothing is
/// copied: every set in `orbitals` is borrowed for the duration of the call.
///
/// # Errors
/// As [`render_with_spin`], plus a refusal for an orbital spelling that does
/// not belong to the supplied reference — a plain name on two spin sets, a
/// spin-labelled one on a closed shell, `alpha:<n>` on the one shared ROHF set
/// — a HOMO of a spin with no electrons, and a LUMO with no virtual column.
pub fn render_with_orbitals(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    spin: Option<SpinDensity<'_>>,
    orbitals: Option<OrbitalSource<'_>>,
    fields: &[Field],
    grid: &CubeGrid,
) -> Result<Vec<CubeFile>> {
    if fields.contains(&Field::SpinDensity) {
        let view = qemicore_basis::view::GaussianBasis::new(ctx, basis)?;
        spin::validate(ctx, view.dimension(), spin, fields)?;
    }
    let mut out = Vec::with_capacity(fields.len());
    for field in fields {
        ctx.check_cancelled()?;
        let (values, subtitle) = evaluate(ctx, mol, basis, density, spin, orbitals, *field, grid)?;
        let title = format!("{} in {}, {} points", field.name(), basis.name, grid.len());
        out.push(CubeFile {
            name: field.file_name(),
            contents: write(mol, grid, &values, &title, &subtitle)?,
        });
    }
    Ok(out)
}

/// One field on the grid, and the line describing it.
fn evaluate(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    spin: Option<SpinDensity<'_>>,
    orbitals: Option<OrbitalSource<'_>>,
    field: Field,
    grid: &CubeGrid,
) -> Result<(Vec<f64>, String)> {
    match field {
        Field::Density => Ok((
            on_grid(ctx, basis, grid, |representation, points, out| {
                qemicore_props::field::density_into(ctx, representation, density, points, out)
            })?,
            "electron density, e/bohr^3".into(),
        )),
        Field::SpinDensity => Ok((
            on_grid(ctx, basis, grid, |representation, points, out| {
                match spin.ok_or_else(spin::missing)? {
                    SpinDensity::ClosedShell => out.fill(0.),
                    SpinDensity::Difference(matrix) => {
                        qemicore_props::field::density_into(
                            ctx,
                            representation,
                            matrix,
                            points,
                            out,
                        )?;
                    }
                }
                Ok(())
            })?,
            "alpha-minus-beta electron-number density, e/bohr^3; not magnetization".into(),
        )),
        Field::Potential => Ok((
            potential(ctx, mol, basis, density, grid)?,
            "molecular electrostatic potential, Hartree per unit charge".into(),
        )),
        Field::Orbital(_) | Field::Homo | Field::Lumo | Field::SpinOrbital(..) => {
            let source = orbitals.ok_or_else(|| orbitals::missing(field))?;
            let located = orbitals::locate(field, source, basis.n_functions())?;
            let values = on_grid(ctx, basis, grid, |representation, points, out| {
                qemicore_props::field::orbital_into(
                    ctx,
                    representation,
                    located.set.coefficients.column(located.index),
                    points,
                    out,
                )
            })?;
            Ok((values, located.subtitle()))
        }
    }
}

/// One column of `coefficients` as the cube of `field`, under a subtitle the
/// caller writes.
///
/// For orbitals that are not a self-consistent-field reference's — the natural
/// orbitals of a multireference job — whose occupation and energy line
/// [`render_with_orbitals`] would word as "occupied" or "virtual".
///
/// # Errors
/// [`QError::InvalidInput`] for a column past the matrix or a matrix that is
/// not in `basis`, and the failures of the evaluation.
#[allow(
    clippy::too_many_arguments,
    reason = "one cube's molecule, basis, orbital, name and grid"
)]
pub(crate) fn render_column(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    coefficients: &Matrix<f64>,
    index: usize,
    field: Field,
    subtitle: &str,
    grid: &CubeGrid,
) -> Result<CubeFile> {
    if coefficients.rows() != basis.n_functions() || index >= coefficients.cols() {
        return Err(QError::InvalidInput {
            field: "task.cubes".into(),
            message: format!(
                "column {index} of a {} by {} orbital matrix in a basis of {} functions",
                coefficients.rows(),
                coefficients.cols(),
                basis.n_functions()
            ),
        });
    }
    let values = on_grid(ctx, basis, grid, |representation, points, out| {
        qemicore_props::field::orbital_into(
            ctx,
            representation,
            coefficients.column(index),
            points,
            out,
        )
    })?;
    let title = format!("{} in {}, {} points", field.name(), basis.name, grid.len());
    Ok(CubeFile {
        name: field.file_name(),
        contents: write(mol, grid, &values, &title, subtitle)?,
    })
}

/// Dispatch a representation-independent field over the molecular cube grid.
///
/// The points are walked in chunks so the typed-coordinate buffer stays small, and in
/// the grid's own order so the output needs no permutation on the way out.
fn on_grid(
    ctx: &Ctx,
    basis: &BasisSet,
    grid: &CubeGrid,
    fill: impl Fn(&qemicore_dft::basis_eval::Gaussian<'_>, &[Point], &mut [f64]) -> Result<()>,
) -> Result<Vec<f64>> {
    ctx.check_cancelled()?;
    let representation = qemicore_dft::basis_eval::Gaussian::new(ctx, basis)?;
    let count = grid
        .counts
        .iter()
        .try_fold(1_usize, |n, &c| n.checked_mul(c))
        .filter(|&n| n > 0 && n <= 20_000_000)
        .ok_or_else(|| QError::InvalidInput {
            field: "cube.grid".into(),
            message: "grid must contain 1 through 20 million points".into(),
        })?;
    let owned_bytes = count
        .checked_mul(4 * size_of::<f64>())
        .and_then(|n| n.checked_add(CHUNK.min(count) * size_of::<Point>()))
        .ok_or_else(|| QError::InvalidInput {
            field: "cube.grid".into(),
            message: "grid workspace size overflow".into(),
        })? as u64;
    let scratch = qemicore_props::field::workspace_bytes::<f64>(basis.n_functions())?;
    ctx.memory()
        .check(
            owned_bytes
                .checked_add(scratch)
                .ok_or_else(|| QError::InvalidInput {
                    field: "cube.grid".into(),
                    message: "grid workspace size overflow".into(),
                })?,
        )?;
    let points = grid.points();
    let mut out = vec![0.0; points.len()];
    for (chunk, output) in points.chunks(CHUNK).zip(out.chunks_mut(CHUNK)) {
        ctx.check_cancelled()?;
        let coordinates: Vec<Point> = chunk
            .iter()
            .map(|p| Point::bohr(p[0], p[1], p[2]))
            .collect();
        fill(&representation, &coordinates, output)?;
    }
    Ok(out)
}

/// The molecular electrostatic potential on the grid.
///
/// The electron term is the same routine the charge fit uses, so a cube and a
/// set of ESP charges are pictures of one quantity rather than two
/// implementations of it.
fn potential(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    grid: &CubeGrid,
) -> Result<Vec<f64>> {
    let points = grid.points();
    let electronic = qemicore_ints::esp::electron_potential(ctx, basis, density, &points)?;
    Ok(points
        .iter()
        .zip(electronic)
        .map(|(point, electron)| {
            let nuclear: f64 = mol
                .atoms
                .iter()
                .map(|atom| {
                    let d = [
                        point[0] - atom.position.x,
                        point[1] - atom.position.y,
                        point[2] - atom.position.z,
                    ];
                    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    f64::from(atom.z) / r.max(NUCLEAR_FLOOR)
                })
                .sum();
            nuclear - electron
        })
        .collect())
}

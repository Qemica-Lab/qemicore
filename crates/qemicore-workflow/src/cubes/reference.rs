//! Cube and Molden files of one converged single-point reference, for a route
//! that has to say more about its fields than an ordinary job does.
//!
//! The paired ECP route exports valence pseudo-fields and the X2C route a
//! picture-changed density beside orbitals that are not picture-changed. What
//! each file *means* is that route's business and lives with it. What the two
//! share is everything that does not depend on the meaning, and it lives here
//! so that neither relativistic family reaches into the other:
//!
//! * [`request`] parses and bounds `task.cubes` and `task.molden` for a route
//!   that has no truthful electrostatic-potential cube;
//! * [`Reference`] is the borrowed view of a converged state that the shared
//!   renderers resolve a field name against, checked on arrival against the
//!   kind and occupation the request was admitted for;
//! * [`Plan`] carries what was admitted before any integral and owns the
//!   rendered files, under their reservation, until the job hands them over;
//! * [`relabel`] and [`molden_title`] append a route's own words to the lines
//!   every viewer shows, and refuse a layout they do not recognise.
//!
//! Nothing here draws a field. The sampling, the spin-labelled orbital names
//! and their refusals remain [`super::render_owned_with_orbitals`] and
//! [`super::admit_in_basis`].

use crate::{
    cubes::{self, CubeFile, Field, OrbitalSource, Orbitals},
    execute::Exports,
};
use qemicore_common::{QError, Result, ctx::Ctx, schema::job::JobSpec};
use qemicore_mol::Molecule;
use qemicore_props::{cube::CubeGrid, molden};
use qemicore_scf::uhf::SpinChannel;
use qemicore_tensor::dense::Matrix;
use std::{borrow::Cow, sync::OnceLock};

/// Cube field names accepted in one request, as on the retained route.
pub(crate) const MAX_FIELDS: usize = 132;
/// Bytes in one field name before it is parsed.
pub(crate) const MAX_FIELD_BYTES: usize = 32;
/// The jobs whose one converged reference the files describe.
pub(crate) const PROPERTIES: [&str; 3] = ["energy", "dipole", "quadrupole"];
/// Upper bound on a relabelled cube comment line, for the storage quote.
pub(crate) const SUBTITLE_BYTES: usize = 2048;

/// Whether the job asks for any file.
pub(crate) fn requested(spec: &JobSpec) -> bool {
    !spec.task.cubes.is_empty() || spec.task.molden
}

/// The files one job asks for, parsed and bounded.
#[derive(Debug)]
pub(crate) struct Request {
    /// Cube fields, in the order asked for; never [`Field::Potential`].
    pub fields: Vec<Field>,
    /// Whether the orbitals are to be written as Molden text.
    pub molden: bool,
}

/// Parse `task.cubes` and `task.molden` for a route that exports its
/// single-point reference and has no truthful electrostatic-potential cube.
///
/// `route` names the family in a refusal and `potential` is that route's reason
/// for refusing `esp`. Order is kept and a repeated field is refused, exactly
/// as for an ordinary job, because the canonical names enter the identity.
///
/// # Errors
/// Returns [`QError::InvalidInput`] on `task.cubes` or `task.molden` for a
/// property other than [`PROPERTIES`], an oversized request, an unknown or
/// repeated field, and `esp`.
pub(crate) fn request(spec: &JobSpec, route: &str, potential: &str) -> Result<Option<Request>> {
    if !requested(spec) {
        return Ok(None);
    }
    let refuse = |field: &str, message: String| QError::InvalidInput {
        field: field.into(),
        message,
    };
    let named = if spec.task.cubes.is_empty() {
        "task.molden"
    } else {
        "task.cubes"
    };
    if !PROPERTIES
        .iter()
        .any(|p| spec.task.prop.eq_ignore_ascii_case(p))
    {
        return Err(refuse(
            named,
            format!(
                "{route} jobs write cube and Molden files from the one converged reference of \
                 an energy, dipole or quadrupole job; a {:?} job does not export files in this \
                 build",
                spec.task.prop
            ),
        ));
    }
    if spec.task.cubes.len() > MAX_FIELDS
        || spec.task.cubes.iter().any(|n| n.len() > MAX_FIELD_BYTES)
    {
        return Err(refuse(
            "task.cubes",
            format!(
                "{route} jobs accept at most {MAX_FIELDS} cube fields of at most \
                 {MAX_FIELD_BYTES} bytes each"
            ),
        ));
    }
    let mut fields = Vec::with_capacity(spec.task.cubes.len());
    for name in &spec.task.cubes {
        let field = Field::parse(name)?;
        if field == Field::Potential {
            return Err(refuse("task.cubes", potential.into()));
        }
        if fields.contains(&field) {
            return Err(refuse(
                "task.cubes",
                format!(
                    "{} is asked for twice; one cube per field, and a repeated name is more \
                     likely a typo for another orbital than a request for the same file",
                    field.name()
                ),
            ));
        }
        fields.push(field);
    }
    Ok(Some(Request {
        fields,
        molden: spec.task.molden,
    }))
}

/// The two spin densities of a reference, or the one a closed shell has.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Densities<'a> {
    /// The total density of a restricted closed-shell reference, whose spin
    /// density is exactly zero.
    Closed(&'a Matrix<f64>),
    /// The alpha and the beta density.
    Spins(&'a Matrix<f64>, &'a Matrix<f64>),
}

/// One converged reference as the exports need it, entirely borrowed.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Reference<'a> {
    /// The orbitals, by the kind of reference; this is what the shared cube
    /// renderer resolves a field name against.
    pub orbitals: OrbitalSource<'a>,
    /// The density the orbitals were converged with.
    pub densities: Densities<'a>,
}

impl<'a> Reference<'a> {
    /// A restricted closed-shell reference from its one set and total density.
    pub(crate) fn closed(
        coefficients: &'a Matrix<f64>,
        energies: &'a [f64],
        occupied: usize,
        density: &'a Matrix<f64>,
    ) -> Self {
        Self {
            orbitals: OrbitalSource::Restricted(Orbitals {
                coefficients,
                energies,
                occupied,
            }),
            densities: Densities::Closed(density),
        }
    }

    /// A restricted Kohn–Sham reference a solver carries as two identical spin
    /// channels: one doubly occupied set, named as a closed shell is.
    pub(crate) fn paired(alpha: &'a SpinChannel, beta: &'a SpinChannel) -> Self {
        Self {
            orbitals: OrbitalSource::Restricted(channel(alpha)),
            densities: Densities::Spins(&alpha.density, &beta.density),
        }
    }

    /// An unrestricted reference from its two spin channels.
    pub(crate) fn unrestricted(alpha: &'a SpinChannel, beta: &'a SpinChannel) -> Self {
        Self {
            orbitals: OrbitalSource::Unrestricted {
                alpha: channel(alpha),
                beta: channel(beta),
            },
            densities: Densities::Spins(&alpha.density, &beta.density),
        }
    }

    /// A restricted open-shell reference: one spatial set, `[n_alpha, n_beta]`
    /// occupied counts and the two spin densities.
    pub(crate) fn restricted_open(
        coefficients: &'a Matrix<f64>,
        energies: &'a [f64],
        occupied: [usize; 2],
        alpha: &'a Matrix<f64>,
        beta: &'a Matrix<f64>,
    ) -> Self {
        Self {
            orbitals: OrbitalSource::RestrictedOpen {
                coefficients,
                energies,
                alpha: occupied[0],
                beta: occupied[1],
            },
            densities: Densities::Spins(alpha, beta),
        }
    }

    /// `[n_alpha, n_beta]` as the orbitals themselves record them.
    fn occupied(&self) -> [usize; 2] {
        match self.orbitals {
            OrbitalSource::Restricted(set) => [set.occupied; 2],
            OrbitalSource::Unrestricted { alpha, beta } => [alpha.occupied, beta.occupied],
            OrbitalSource::RestrictedOpen { alpha, beta, .. } => [alpha, beta],
        }
    }

    /// Each distinct coefficient set with its energies and the largest count
    /// occupied in it.
    fn sets(&self) -> Vec<Orbitals<'a>> {
        match self.orbitals {
            OrbitalSource::Restricted(set) => vec![set],
            OrbitalSource::Unrestricted { alpha, beta } => vec![alpha, beta],
            OrbitalSource::RestrictedOpen {
                coefficients,
                energies,
                alpha,
                ..
            } => vec![Orbitals {
                coefficients,
                energies,
                occupied: alpha,
            }],
        }
    }

    /// Refuse a reference that is not the one the request was admitted for.
    ///
    /// The names were checked against the method and the electron count before
    /// the SCF ran. A solver that came back with another kind of reference, or
    /// other occupied counts, would put the wrong orbital under a confident
    /// title, so the mismatch is an internal error rather than a silent redraw.
    pub(crate) fn admitted(
        &self,
        kind: cubes::Reference,
        occupied: [usize; 2],
        functions: usize,
    ) -> Result<()> {
        let shapes = self.sets().iter().all(|set| {
            set.coefficients.rows() == functions
                && set.coefficients.cols() <= functions
                && set.energies.len() == set.coefficients.cols()
                && set.occupied <= set.coefficients.cols()
        });
        let densities = match self.densities {
            Densities::Closed(total) => vec![total],
            Densities::Spins(alpha, beta) => vec![alpha, beta],
        };
        if self.orbitals.reference() != kind
            || self.occupied() != occupied
            || !shapes
            || densities
                .iter()
                .any(|d| d.rows() != functions || d.cols() != functions)
        {
            return Err(QError::Internal {
                location: "exports::reference".into(),
                message: "the converged reference is not the kind, occupation or shape the \
                          export request was admitted for"
                    .into(),
            });
        }
        Ok(())
    }

    /// Whether this is a closed-shell restricted reference, whose spin density
    /// is zero by construction rather than by subtraction.
    pub(crate) fn closed_shell(&self) -> bool {
        self.orbitals.reference() == cubes::Reference::ClosedShell
    }

    /// The total density, summed from the spins where the solver kept two.
    ///
    /// # Errors
    /// Returns [`QError::Numeric`] if the two spin densities differ in shape.
    pub(crate) fn total(&self) -> Result<Cow<'a, Matrix<f64>>> {
        Ok(match self.densities {
            Densities::Closed(total) => Cow::Borrowed(total),
            Densities::Spins(alpha, beta) => Cow::Owned(alpha.axpy(1., beta)?),
        })
    }

    /// The alpha-minus-beta density of an open-shell reference, when a field
    /// needs it; `None` for a closed shell and for a request without the field.
    ///
    /// # Errors
    /// Propagates [`cubes::SpinDifference::new`]'s refusals and memory limits.
    pub(crate) fn difference(
        &self,
        ctx: &Ctx,
        fields: &[Field],
    ) -> Result<Option<cubes::SpinDifference>> {
        match self.densities {
            Densities::Spins(alpha, beta)
                if !self.closed_shell() && fields.contains(&Field::SpinDensity) =>
            {
                cubes::SpinDifference::new(ctx, alpha, beta).map(Some)
            }
            _ => Ok(None),
        }
    }

    /// The occupation row Molden is given for each set: `2/0` for a closed
    /// shell, `1/0` per spin, `2/1/0` for the shared restricted open-shell set.
    pub(crate) fn occupation_rows(&self) -> Vec<Vec<f64>> {
        let row = |columns: usize, alpha: usize, beta: usize| -> Vec<f64> {
            (0..columns)
                .map(|i| f64::from(u8::from(i < alpha)) + f64::from(u8::from(i < beta)))
                .collect()
        };
        match self.orbitals {
            OrbitalSource::Restricted(set) => {
                vec![row(set.coefficients.cols(), set.occupied, set.occupied)]
            }
            OrbitalSource::Unrestricted { alpha, beta } => vec![
                row(alpha.coefficients.cols(), alpha.occupied, 0),
                row(beta.coefficients.cols(), beta.occupied, 0),
            ],
            OrbitalSource::RestrictedOpen {
                coefficients,
                alpha,
                beta,
                ..
            } => vec![row(coefficients.cols(), alpha, beta)],
        }
    }

    /// The sets Molden writes, with `rows` from [`Self::occupation_rows`].
    pub(crate) fn molden_sets(&self, rows: &'a [Vec<f64>]) -> Vec<molden::OrbitalSet<'a>> {
        self.sets()
            .into_iter()
            .zip(rows)
            .zip(["Alpha", "Beta"])
            .map(|((set, occupations), spin)| molden::OrbitalSet {
                spin,
                coefficients: set.coefficients,
                energies: set.energies,
                occupations,
            })
            .collect()
    }
}

fn channel(channel: &SpinChannel) -> Orbitals<'_> {
    Orbitals {
        coefficients: &channel.coefficients,
        energies: &channel.orbital_energies,
        occupied: channel.n_occupied,
    }
}

/// Rendered files with the quota that admitted them still held.
///
/// The strings are mutated after the shared renderers return them, so they are
/// owned here under one parent reservation rather than by the renderers' own
/// child reservations. Dropping this without [`Self::into_exports`] discards
/// the files, which is what a failed job does.
#[derive(Debug)]
pub(crate) struct Rendered {
    cubes: Vec<CubeFile>,
    molden: Option<String>,
    // Declaration order drops all text before releasing the quota.
    _memory: Ctx,
}

impl Rendered {
    /// Bind finished files to the reservation that paid for them.
    pub(crate) fn new(cubes: Vec<CubeFile>, molden: Option<String>, memory: Ctx) -> Self {
        Self {
            cubes,
            molden,
            _memory: memory,
        }
    }

    /// Transfer the files to caller ownership at the workflow boundary.
    pub(crate) fn into_exports(self) -> Exports {
        Exports {
            cubes: self.cubes,
            molden: self.molden,
            // The routes this plan serves write no FCIDUMP; the door refuses
            // the request on each of them.
            fcidump: None,
            ..Exports::default()
        }
    }
}

/// What one job's files need, settled before any integral, and the files
/// themselves once they are drawn.
///
/// The default is the plan of a job that asked for nothing: no kind, no bytes,
/// and [`Self::take`] hands back an empty set.
#[derive(Debug, Default)]
pub(crate) struct Plan {
    /// Cube fields, in the order asked for.
    pub fields: Vec<Field>,
    /// Whether a Molden text was asked for.
    pub molden: bool,
    /// The reference kind the names were admitted against; `None` when the
    /// job asked for no file.
    pub kind: Option<cubes::Reference>,
    /// `[n_alpha, n_beta]` the names were admitted against.
    pub occupied: [usize; 2],
    /// The cube grid; `None` when no cube was asked for.
    pub grid: Option<CubeGrid>,
    /// The whole parent-funded export peak; zero when nothing was asked for.
    pub bytes: u64,
    /// The part of [`Self::bytes`] held only while rendering.
    pub scratch: u64,
    rendered: OnceLock<Rendered>,
}

impl Plan {
    /// The plan of an admitted request. `bytes` is the route's quote for the
    /// files and their sampling, to which `scratch` is added here.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] if the sum is not addressable.
    pub(crate) fn admitted(
        request: Request,
        kind: cubes::Reference,
        occupied: [usize; 2],
        grid: Option<CubeGrid>,
        bytes: u64,
        scratch: u64,
    ) -> Result<Self> {
        Ok(Self {
            fields: request.fields,
            molden: request.molden,
            kind: Some(kind),
            occupied,
            grid,
            bytes: add(bytes, scratch)?,
            scratch,
            rendered: OnceLock::new(),
        })
    }

    /// The number of orbital sets the Molden text of `kind` holds.
    pub(crate) fn molden_sets(kind: cubes::Reference) -> usize {
        if kind == cubes::Reference::Unrestricted {
            2
        } else {
            1
        }
    }

    /// Keep the finished files until [`Self::take`]. `location` names the
    /// route in the error.
    ///
    /// # Errors
    /// Returns [`QError::Internal`] if this job's files were already kept.
    pub(crate) fn keep(&self, rendered: Rendered, location: &str) -> Result<()> {
        self.rendered.set(rendered).map_err(|_| QError::Internal {
            location: location.into(),
            message: "one job's exports were rendered twice".into(),
        })
    }

    /// The finished files, transferred to the caller; empty for a job that
    /// asked for none. `location` names the route in the error.
    ///
    /// # Errors
    /// Returns [`QError::Internal`] if files were admitted and the job reached
    /// its end without rendering them: a result with none of the files it was
    /// asked for must not look like a success.
    pub(crate) fn take(&mut self, location: &str) -> Result<Exports> {
        match (self.rendered.take(), self.kind) {
            (Some(rendered), _) => Ok(rendered.into_exports()),
            (None, None) => Ok(Exports::default()),
            (None, Some(_)) => Err(QError::Internal {
                location: location.into(),
                message: "the requested files were admitted and never rendered".into(),
            }),
        }
    }
}

/// Scratch a rendering holds beside its text: the summed density, the
/// occupation rows with their growth, and the spin difference when one is drawn.
pub(crate) fn scratch_bytes(functions: usize, difference: bool) -> Result<u64> {
    let overflow = || workspace("export scratch workspace overflow");
    let n = u64::try_from(functions).map_err(|_| overflow())?;
    let mut bytes = n
        .checked_mul(n)
        .and_then(|v| v.checked_mul(24))
        .and_then(|v| v.checked_add(n.checked_mul(48)?))
        .and_then(|v| v.checked_add(4096))
        .ok_or_else(overflow)?;
    if difference {
        bytes = bytes
            .checked_add(cubes::SpinDifference::workspace_bytes(functions)?)
            .ok_or_else(overflow)?;
    }
    Ok(bytes)
}

/// Storage for relabelling `fields` rendered cubes in place: inserting into a
/// string can reallocate it, so one more text per file is quoted.
pub(crate) fn relabel_bytes(
    mol: &Molecule,
    basis: &qemicore_basis::BasisSet,
    grid: &CubeGrid,
    fields: usize,
) -> Result<u64> {
    let overflow = || workspace("export relabelling workspace overflow");
    let title = basis.name.len().checked_add(128).ok_or_else(overflow)?;
    let text =
        qemicore_props::cube::text_workspace_bytes_with_lengths(mol, grid, title, SUBTITLE_BYTES)?;
    u64::try_from(fields)
        .ok()
        .and_then(|n| n.checked_mul(text))
        .ok_or_else(overflow)
}

/// Storage for the Molden text of `sets` full-basis orbital sets, twice: the
/// title and section edits made after the shared writer returns can reallocate.
pub(crate) fn molden_bytes(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &qemicore_basis::BasisSet,
    sets: usize,
) -> Result<u64> {
    let overflow = || workspace("Molden export workspace overflow");
    let orbitals = basis.n_functions().checked_mul(sets).ok_or_else(overflow)?;
    molden::text_workspace_bytes_for_orbitals(ctx, mol, basis, orbitals, 5)?
        .checked_mul(2)
        .and_then(|v| v.checked_add(8192))
        .ok_or_else(overflow)
}

/// Checked sum of export quotes, bounded to an addressable size.
pub(crate) fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .filter(|v| isize::try_from(*v).is_ok())
        .ok_or_else(|| workspace("export workspace overflow"))
}

// Shared by two routes, so the field names neither family.
fn workspace(message: &str) -> QError {
    QError::InvalidInput {
        field: "exports.workspace".into(),
        message: message.into(),
    }
}

/// Append `note` to the second comment line of a rendered cube.
///
/// The shared renderer writes the line that says which field and which orbital
/// the file holds; a route whose fields mean something narrower than that line
/// says adds the rest here, where every viewer shows it.
///
/// # Errors
/// Returns [`QError::Internal`] if the text does not begin with two lines.
pub(crate) fn relabel(file: &mut CubeFile, note: &str) -> Result<()> {
    let end = file
        .contents
        .match_indices('\n')
        .nth(1)
        .map(|(at, _)| at)
        .ok_or_else(|| layout("a cube without its two comment lines"))?;
    file.contents.insert_str(end, &one_line(note));
    Ok(())
}

/// Append `note` to the title line of a Molden text from the shared writer.
///
/// # Errors
/// Returns [`QError::Internal`] if the text does not open with that writer's
/// format and title sections.
pub(crate) fn molden_title(text: &mut String, note: &str) -> Result<()> {
    const HEAD: &str = "[Molden Format]\n[Title]\n";
    let end = text
        .strip_prefix(HEAD)
        .and_then(|rest| rest.find('\n'))
        .map(|at| HEAD.len() + at)
        .ok_or_else(|| layout("a Molden text without its title section"))?;
    text.insert_str(end, &one_line(note));
    Ok(())
}

// Both formats count lines, so a note can never bring one of its own.
fn one_line(note: &str) -> String {
    note.replace(['\n', '\r'], " ")
}

/// The error of an edit that found a text it does not recognise.
pub(crate) fn layout(what: &str) -> QError {
    QError::Internal {
        location: "exports::relabel".into(),
        message: format!("the shared writer returned {what}; nothing was relabelled"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_mol::{Atom, Point};

    fn cube() -> CubeFile {
        let mol = Molecule::new(
            vec![
                Atom::new("Na", Point::bohr(0., 0., 0.)).unwrap(),
                Atom::new("Cl", Point::bohr(0., 0., 4.5)).unwrap(),
            ],
            0,
            1,
        )
        .unwrap();
        let grid = CubeGrid::around(&mol, 2., 1.).unwrap();
        let values = vec![0.25; grid.len()];
        CubeFile {
            name: "density.cube".into(),
            contents: qemicore_props::cube::write(&mol, &grid, &values, "title", "what").unwrap(),
        }
    }

    /// A note lands at the end of the second comment line, on that line, and
    /// every other byte of the shared writer's text survives.
    #[test]
    fn a_note_extends_the_second_comment_line_and_nothing_else() {
        let original = cube();
        let mut edited = cube();
        relabel(&mut edited, "; valence only\nstill one line").unwrap();
        let before: Vec<&str> = original.contents.lines().collect();
        let after: Vec<&str> = edited.contents.lines().collect();
        assert_eq!(before.len(), after.len());
        assert_eq!(after[1], "what; valence only still one line");
        for (index, (a, b)) in before.iter().zip(&after).enumerate() {
            assert!(a == b || index == 1, "line {index} changed");
        }
    }

    /// A layout these edits do not recognise is an internal error that leaves
    /// the text alone, never a guess at which line to rewrite.
    #[test]
    fn an_unrecognised_layout_is_refused_untouched() {
        let mut short = CubeFile {
            name: "x.cube".into(),
            contents: "one line\n".into(),
        };
        assert_eq!(
            relabel(&mut short, "; note").unwrap_err().code(),
            "INTERNAL"
        );
        assert_eq!(short.contents, "one line\n");
        for text in [
            "[Molden Format]\n[Atoms] AU\n",
            "[Molden Format]\n[Title]\nNaCl",
        ] {
            let mut text = text.to_owned();
            let kept = text.clone();
            assert_eq!(
                molden_title(&mut text, ": note").unwrap_err().code(),
                "INTERNAL"
            );
            assert_eq!(text, kept);
        }
    }

    /// Occupation rows are exact 2/1/0 literals in an occupied prefix, the
    /// form the shared cube machinery and the Molden writer both expect.
    #[test]
    fn occupation_rows_follow_the_reference_kind() {
        let c = Matrix::zeros(3, 3);
        let e = [0.; 3];
        let closed = Reference::closed(&c, &e, 1, &c);
        assert_eq!(closed.occupation_rows(), [[2., 0., 0.]]);
        assert!(closed.closed_shell());
        let open = Reference::restricted_open(&c, &e, [2, 1], &c, &c);
        assert_eq!(open.occupation_rows(), [[2., 1., 0.]]);
        assert_eq!(open.occupied(), [2, 1]);
        assert_eq!(open.molden_sets(&open.occupation_rows()).len(), 1);
        // Admitted only as the kind, counts and shape it was planned with.
        assert!(
            open.admitted(cubes::Reference::RestrictedOpen, [2, 1], 3)
                .is_ok()
        );
        for (kind, occupied, functions) in [
            (cubes::Reference::Unrestricted, [2, 1], 3),
            (cubes::Reference::RestrictedOpen, [1, 1], 3),
            (cubes::Reference::RestrictedOpen, [2, 1], 4),
        ] {
            assert_eq!(
                open.admitted(kind, occupied, functions).unwrap_err().code(),
                "INTERNAL"
            );
        }
    }

    /// A plan that asked for nothing hands back nothing; one that admitted
    /// files and never drew them is an error under the route's own name, and
    /// files are kept once.
    #[test]
    fn an_admitted_plan_must_be_rendered_exactly_once() {
        assert_eq!(Plan::default().take("route").unwrap(), Exports::default());
        let request = || Request {
            fields: vec![Field::Density],
            molden: false,
        };
        let admitted = || {
            Plan::admitted(
                request(),
                cubes::Reference::ClosedShell,
                [1, 1],
                None,
                40,
                2,
            )
        };
        let mut unrendered = admitted().unwrap();
        assert_eq!(unrendered.bytes, 42);
        let error = unrendered.take("x2c::exports").unwrap_err();
        assert_eq!(error.code(), "INTERNAL");
        assert!(error.to_string().contains("x2c::exports"), "{error}");

        let ctx = Ctx::new();
        let mut plan = admitted().unwrap();
        let files = || Rendered::new(vec![cube()], None, ctx.reserve_memory(64).unwrap());
        plan.keep(files(), "ecp::exports").unwrap();
        assert_eq!(ctx.memory().used(), 64);
        let again = plan.keep(files(), "ecp::exports").unwrap_err();
        assert_eq!(again.code(), "INTERNAL");
        assert!(again.to_string().contains("ecp::exports"), "{again}");
        // The refused second set is dropped with its quota; the first is held
        // until it is handed over.
        assert_eq!(ctx.memory().used(), 64);
        let taken = plan.take("ecp::exports").unwrap();
        assert_eq!(taken.cubes.len(), 1);
        assert_eq!(ctx.memory().used(), 0);
        assert!(
            Plan::admitted(
                request(),
                cubes::Reference::ClosedShell,
                [1, 1],
                None,
                u64::MAX,
                1
            )
            .is_err()
        );
        assert_eq!(Plan::molden_sets(cubes::Reference::Unrestricted), 2);
        assert_eq!(Plan::molden_sets(cubes::Reference::RestrictedOpen), 1);
    }
}

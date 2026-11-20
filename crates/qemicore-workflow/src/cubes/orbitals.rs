//! Which orbital a cube field names, for each kind of reference.
//!
//! A closed-shell restricted reference has one doubly occupied set, so `homo`,
//! `lumo` and `mo:<n>` each name one thing. An unrestricted reference has two
//! sets, and a request must say which: `alpha-homo`, `beta-lumo`, `alpha:<n>`.
//! A restricted open-shell reference sits between them — one spatial set that
//! both spins share, with two occupied counts — so an index is spelled plainly
//! as `mo:<n>` and only the frontier orbitals, which do depend on the spin, are
//! spin-labelled.
//!
//! Each reference accepts one family of names, and a spin label is accepted
//! only where the spin changes which orbital is meant. The spelling is hashed
//! into the job's identity, so accepting `alpha:3` and `mo:3` for the same ROHF
//! orbital would run one calculation under two ids. That is a rule about the
//! spin label, not a promise that an orbital has one name: a frontier name and
//! the matching index draw the same orbital under two names, as `homo` and
//! `mo:<n>` always have, and with no open shell `alpha-homo` and `beta-homo`
//! of a ROHF reference coincide. The wrong spelling is refused with the right
//! one in the message, and [`admit`] makes that refusal before any SCF has run;
//! [`admit_in_basis`] adds an index or a LUMO that the basis is too small to
//! hold. No spin is ever picked by default.

use super::{Field, Matrix, Orbitals, QError, Result};

/// The spin a labelled orbital field names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spin {
    /// Spin-up, the majority spin of every reference this build converges.
    Alpha,
    /// Spin-down.
    Beta,
}

impl Spin {
    /// The lowercase word used in a field name and in a subtitle.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Alpha => "alpha",
            Self::Beta => "beta",
        }
    }
}

/// Which orbital of a set a field names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Which {
    /// The last occupied column.
    Homo,
    /// The first unoccupied column.
    Lumo,
    /// A one-based column, in the set's own order.
    Index(usize),
}

/// The kind of reference a request is checked against before it runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reference {
    /// Restricted closed shell: one doubly occupied set.
    ClosedShell,
    /// Unrestricted (UHF or UKS): one set per spin.
    Unrestricted,
    /// Restricted open shell (ROHF): one spatial set, two occupied counts.
    RestrictedOpen,
}

impl From<crate::execute::Flavour> for Reference {
    fn from(flavour: crate::execute::Flavour) -> Self {
        match flavour {
            crate::execute::Flavour::Rhf => Self::ClosedShell,
            crate::execute::Flavour::Uhf => Self::Unrestricted,
            crate::execute::Flavour::Rohf => Self::RestrictedOpen,
        }
    }
}

/// The orbitals a cube may be taken of, by the kind of reference they belong to.
///
/// Every matrix is borrowed: the two unrestricted sets and the shared ROHF set
/// are the ones the caller already holds for the Molden writer, so an orbital
/// cube of an open-shell reference allocates no coefficient storage of its own.
#[derive(Debug, Clone, Copy)]
pub enum OrbitalSource<'a> {
    /// One doubly occupied set; named by `homo`, `lumo` and `mo:<n>`.
    Restricted(Orbitals<'a>),
    /// One set per spin; named by `alpha-*`, `beta-*`, `alpha:<n>`, `beta:<n>`.
    /// `occupied` is that spin's own occupied count.
    Unrestricted {
        /// The alpha set.
        alpha: Orbitals<'a>,
        /// The beta set.
        beta: Orbitals<'a>,
    },
    /// One spatial set shared by both spins; named by `mo:<n>` and by the
    /// spin-labelled frontier names.
    RestrictedOpen {
        /// Coefficients of the shared spatial orbitals.
        coefficients: &'a Matrix<f64>,
        /// Their energies, which depend on the ROHF canonicalization, as does
        /// the mixing of the orbitals inside one occupation block.
        energies: &'a [f64],
        /// Columns occupied by an alpha electron: doubly plus singly occupied.
        alpha: usize,
        /// Columns occupied by a beta electron: the doubly occupied ones.
        beta: usize,
    },
}

/// One orbital set as the executor holds it for the Molden writer:
/// coefficients, energies and the occupation row.
pub type OccupiedSet<'a> = (&'a Matrix<f64>, &'a [f64], &'a [f64]);

impl<'a> OrbitalSource<'a> {
    /// The source the executor's captured sets describe.
    ///
    /// `closed_shell` is the doubly occupied count of a restricted closed-shell
    /// reference, which decides the first case outright. Otherwise the kind is
    /// read from the occupation rows the Molden writer is handed: two rows of
    /// `1`/`0` are an unrestricted pair, one row of `2`/`1`/`0` is the shared
    /// ROHF set, with `n_alpha` the count of occupied columns and `n_beta` the
    /// count of doubly occupied ones.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for any other shape: a row that is not
    /// an occupied prefix of exactly those values is not a reference whose
    /// orbitals this build can name, and guessing a count from it would put the
    /// wrong orbital under a confident title.
    pub fn from_sets(closed_shell: Option<usize>, sets: &[OccupiedSet<'a>]) -> Result<Self> {
        match (closed_shell, sets) {
            (Some(occupied), &[(coefficients, energies, _)]) => Ok(Self::Restricted(Orbitals {
                coefficients,
                energies,
                occupied,
            })),
            (None, &[alpha, beta]) => {
                let set = |(coefficients, energies, occupations): OccupiedSet<'a>| {
                    let (occupied, rest) = leading(occupations, 1.);
                    empty(rest).then_some(Orbitals {
                        coefficients,
                        energies,
                        occupied,
                    })
                };
                match (set(alpha), set(beta)) {
                    (Some(alpha), Some(beta)) => Ok(Self::Unrestricted { alpha, beta }),
                    _ => Err(unrecognized()),
                }
            }
            (None, &[(coefficients, energies, occupations)]) => {
                let (beta, rest) = leading(occupations, 2.);
                let (open, rest) = leading(rest, 1.);
                if !empty(rest) {
                    return Err(unrecognized());
                }
                Ok(Self::RestrictedOpen {
                    coefficients,
                    energies,
                    alpha: beta + open,
                    beta,
                })
            }
            _ => Err(unrecognized()),
        }
    }

    /// The kind of reference these orbitals belong to.
    #[must_use]
    pub fn reference(&self) -> Reference {
        match self {
            Self::Restricted(_) => Reference::ClosedShell,
            Self::Unrestricted { .. } => Reference::Unrestricted,
            Self::RestrictedOpen { .. } => Reference::RestrictedOpen,
        }
    }

    /// Every distinct coefficient set with its energies and the largest
    /// occupied count any field may resolve against, for shape validation.
    pub(super) fn sets(&self) -> [Option<Orbitals<'a>>; 2] {
        match *self {
            Self::Restricted(set) => [Some(set), None],
            Self::Unrestricted { alpha, beta } => [Some(alpha), Some(beta)],
            Self::RestrictedOpen {
                coefficients,
                energies,
                alpha,
                ..
            } => [
                Some(Orbitals {
                    coefficients,
                    energies,
                    occupied: alpha,
                }),
                None,
            ],
        }
    }

    /// Whether the occupied counts are ordered as the reference requires.
    pub(super) fn consistent(&self) -> bool {
        match *self {
            Self::RestrictedOpen { alpha, beta, .. } => beta <= alpha,
            _ => true,
        }
    }
}

/// Leading entries exactly equal to `value`, and what follows them.
#[allow(clippy::float_cmp)] // The executor writes exact 0/1/2 literals; anything else is refused.
fn leading(occupations: &[f64], value: f64) -> (usize, &[f64]) {
    let count = occupations.iter().take_while(|o| **o == value).count();
    (count, &occupations[count..])
}

/// Whether every remaining column is exactly unoccupied.
#[allow(clippy::float_cmp)] // As `leading`: an exact literal or a refusal, never a tolerance.
fn empty(occupations: &[f64]) -> bool {
    occupations.iter().all(|o| *o == 0.)
}

fn unrecognized() -> QError {
    QError::InvalidInput {
        field: "task.cubes".into(),
        message: "the reference's orbital occupations are not an occupied prefix of a \
                  closed-shell (2/0), unrestricted (1/0 per spin) or restricted open-shell \
                  (2/1/0) set, so an orbital cube cannot say which orbital it shows; the \
                  density, spin density and electrostatic potential do not need orbitals"
            .into(),
    }
}

/// Refuse every orbital spelling that does not belong to this reference.
///
/// This needs only the method and the electron counts, so it runs before any
/// integral or SCF iteration: a request that names the wrong kind of orbital
/// fails in microseconds instead of after the calculation it could never have
/// been drawn from. `occupied` is `[n_alpha, n_beta]`.
///
/// What it cannot know yet — whether an index or a LUMO lies past the columns
/// the basis can hold — is refused by [`admit_in_basis`] once the basis is
/// counted, which is still before the SCF.
///
/// # Errors
/// Returns [`QError::InvalidInput`] on `task.cubes`, naming the accepted
/// spelling.
pub fn admit(fields: &[Field], reference: Reference, occupied: [usize; 2]) -> Result<()> {
    for &field in fields {
        spelling(field, reference)?;
        let empty_spin = match (field, reference) {
            (Field::Homo, Reference::ClosedShell) if occupied[0] == 0 => Some(None),
            (Field::SpinOrbital(Spin::Alpha, Which::Homo), _) if occupied[0] == 0 => {
                Some(Some(Spin::Alpha))
            }
            (Field::SpinOrbital(Spin::Beta, Which::Homo), _) if occupied[1] == 0 => {
                Some(Some(Spin::Beta))
            }
            _ => None,
        };
        if let Some(spin) = empty_spin {
            return Err(no_homo(spin));
        }
    }
    Ok(())
}

/// Everything [`admit`] refuses, and what the basis-function count settles.
///
/// An orbital set has at most `functions` columns. An index beyond that, or
/// the LUMO of a spin whose electrons already fill every one of them, can never
/// be drawn, and the count is known as soon as the basis is built: before the
/// SCF, and before an optimization that runs ahead of it. Refusing here keeps a
/// finished calculation from being thrown away for a request that was
/// impossible from the start. `occupied` is `[n_alpha, n_beta]`, and the
/// messages are the ones the same request gets where the orbitals exist.
///
/// This is the whole of what can be refused before any orbital exists, so a
/// planner needs only this call. A set that ends up with fewer columns than
/// the basis has functions is still refused where the orbitals exist.
///
/// # Errors
/// Returns [`QError::InvalidInput`] on `task.cubes`.
pub fn admit_in_basis(
    fields: &[Field],
    reference: Reference,
    occupied: [usize; 2],
    functions: usize,
) -> Result<()> {
    admit(fields, reference, occupied)?;
    for &field in fields {
        match (reference, field) {
            (_, Field::Orbital(n) | Field::SpinOrbital(_, Which::Index(n))) if n > functions => {
                return Err(past_basis(n, functions));
            }
            (Reference::ClosedShell, Field::Lumo) if occupied[0] >= functions => {
                return Err(past_basis(occupied[0] + 1, functions));
            }
            (
                Reference::Unrestricted | Reference::RestrictedOpen,
                Field::SpinOrbital(spin, Which::Lumo),
            ) if occupied[usize::from(spin == Spin::Beta)] >= functions => {
                return Err(no_lumo(functions, spin));
            }
            _ => {}
        }
    }
    Ok(())
}

/// The spin-label rule for a single field.
fn spelling(field: Field, reference: Reference) -> Result<()> {
    let refuse = |message: String| {
        Err(QError::InvalidInput {
            field: "task.cubes".into(),
            message,
        })
    };
    match (reference, field) {
        (Reference::Unrestricted, Field::Homo | Field::Lumo | Field::Orbital(_)) => {
            refuse(format!(
                "{:?} does not say which spin, and an unrestricted reference has two sets of \
                 orbitals; this build will not pick one for you. Write \"alpha-homo\", \
                 \"alpha-lumo\", \"beta-homo\", \"beta-lumo\", \"alpha:<n>\" or \"beta:<n>\"",
                field.name()
            ))
        }
        (Reference::RestrictedOpen, Field::Homo | Field::Lumo) => refuse(format!(
            "{:?} does not say which spin, and the frontier orbitals of a restricted \
             open-shell reference depend on it: the singly occupied orbitals are occupied \
             for alpha and empty for beta. Write \"alpha-homo\", \"alpha-lumo\", \
             \"beta-homo\" or \"beta-lumo\"; \"mo:<n>\" names an orbital of the one shared \
             spatial set by number",
            field.name()
        )),
        (Reference::RestrictedOpen, Field::SpinOrbital(_, Which::Index(n))) => refuse(format!(
            "{:?} names one spin's own orbital set, and a restricted open-shell reference \
             has one spatial set that both spins share; write \"mo:{n}\" for the same \
             orbital. A spin label is accepted only where the spin changes which orbital \
             is meant",
            field.name()
        )),
        (Reference::ClosedShell, Field::SpinOrbital(_, which)) => refuse(format!(
            "{:?} names a spin, and a closed-shell restricted reference has one doubly \
             occupied set that both spins share; write {:?} for the same orbital. A spin \
             label is accepted only where the spin changes which orbital is meant",
            field.name(),
            match which {
                Which::Homo => Field::Homo,
                Which::Lumo => Field::Lumo,
                Which::Index(n) => Field::Orbital(n),
            }
            .name()
        )),
        _ => Ok(()),
    }
}

fn no_homo(spin: Option<Spin>) -> QError {
    QError::InvalidInput {
        field: "task.cubes".into(),
        message: match spin {
            None => "this system has no occupied orbitals, so it has no HOMO".into(),
            Some(spin) => format!(
                "this system has no {0} electrons, so it has no {0} HOMO",
                spin.label()
            ),
        },
    }
}

/// A LUMO of a spin whose electrons fill every one of its `columns` orbitals.
fn no_lumo(columns: usize, spin: Spin) -> QError {
    QError::InvalidInput {
        field: "task.cubes".into(),
        message: format!(
            "every one of this reference's {columns} {0} orbitals is occupied, so it has \
             no {0} LUMO",
            spin.label()
        ),
    }
}

/// An orbital number past the functions the basis has.
fn past_basis(number: usize, functions: usize) -> QError {
    QError::InvalidInput {
        field: "task.cubes".into(),
        message: format!("orbital {number} was asked for and this basis has {functions}"),
    }
}

/// The refusal for an orbital field with no orbitals supplied at all.
pub(super) fn missing(field: Field) -> QError {
    QError::InvalidInput {
        field: "task.cubes".into(),
        message: format!(
            "a cube of {} needs molecular orbitals, and none were supplied for this \
             reference. \"homo\", \"lumo\" and \"mo:<n>\" name the one set of a restricted \
             closed-shell reference; an unrestricted calculation has two sets, is asked for \
             by spin as \"alpha-homo\", \"beta-lumo\" or \"alpha:<n>\", and this build will \
             not pick one for you. The density and the electrostatic potential are \
             available for every reference",
            field.name()
        ),
    }
}

/// A field resolved to one column of one borrowed set.
#[derive(Debug, Clone, Copy)]
pub(super) struct Located<'a> {
    /// The set the column belongs to; `occupied` is the count the field was
    /// resolved against.
    pub set: Orbitals<'a>,
    /// Zero-based column.
    pub index: usize,
    /// The spin the request named, if it named one.
    spin: Option<Spin>,
    /// The frontier name the request used, if it used one.
    which: Which,
    /// `[n_alpha, n_beta]` of a shared restricted open-shell set.
    shared: Option<[usize; 2]>,
}

/// Resolve an orbital field against the supplied orbitals.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a spelling that does not belong to the
/// reference, a HOMO of a spin with no electrons, a LUMO when every column is
/// occupied, an index of zero or past the columns, and a coefficient matrix
/// that is not the requested basis.
pub(super) fn locate(field: Field, source: OrbitalSource<'_>, nbf: usize) -> Result<Located<'_>> {
    spelling(field, source.reference())?;
    let (set, which, spin, shared) = match (source, field) {
        (OrbitalSource::Restricted(set), Field::Homo) => (set, Which::Homo, None, None),
        (OrbitalSource::Restricted(set), Field::Lumo) => (set, Which::Lumo, None, None),
        (OrbitalSource::Restricted(set), Field::Orbital(n)) => (set, Which::Index(n), None, None),
        (OrbitalSource::Unrestricted { alpha, beta }, Field::SpinOrbital(spin, which)) => (
            match spin {
                Spin::Alpha => alpha,
                Spin::Beta => beta,
            },
            which,
            Some(spin),
            None,
        ),
        (
            OrbitalSource::RestrictedOpen {
                coefficients,
                energies,
                alpha,
                beta,
            },
            Field::Orbital(_) | Field::SpinOrbital(_, Which::Homo | Which::Lumo),
        ) => {
            let (which, spin) = match field {
                Field::SpinOrbital(spin, which) => (which, Some(spin)),
                Field::Orbital(n) => (Which::Index(n), None),
                _ => return Err(not_an_orbital()),
            };
            (
                Orbitals {
                    coefficients,
                    energies,
                    occupied: if spin == Some(Spin::Beta) {
                        beta
                    } else {
                        alpha
                    },
                },
                which,
                spin,
                Some([alpha, beta]),
            )
        }
        _ => return Err(not_an_orbital()),
    };
    let columns = set.coefficients.cols();
    let index = match which {
        Which::Homo => set.occupied.checked_sub(1).ok_or_else(|| no_homo(spin))?,
        Which::Lumo => set.occupied,
        Which::Index(n) => n.checked_sub(1).ok_or_else(|| QError::InvalidInput {
            field: "task.cubes".into(),
            message: "orbital indices start at one".into(),
        })?,
    };
    // Named for the spin-labelled spellings; the plain ones keep the refusals
    // below, which predate them.
    if let (Which::Lumo, Some(spin)) = (which, spin)
        && index >= columns
    {
        return Err(no_lumo(columns, spin));
    }
    if index >= nbf {
        return Err(past_basis(index + 1, nbf));
    }
    if set.coefficients.rows() != nbf || index >= columns {
        return Err(QError::InvalidInput {
            field: "task.cubes".into(),
            message: "orbital coefficient shape does not match the requested basis/column".into(),
        });
    }
    Ok(Located {
        set,
        index,
        spin,
        which,
        shared,
    })
}

fn not_an_orbital() -> QError {
    QError::InvalidInput {
        field: "task.cubes".into(),
        message: "this cube field does not name an orbital of the supplied reference".into(),
    }
}

impl Located<'_> {
    /// The line under the title: which orbital this is, in words that cannot be
    /// mistaken for another reference's convention.
    pub(super) fn subtitle(&self) -> String {
        let number = self.index + 1;
        let energy = self
            .set
            .energies
            .get(self.index)
            .copied()
            .unwrap_or(f64::NAN);
        match (self.shared, self.spin) {
            (None, spin) => {
                let occupancy = if self.index < self.set.occupied {
                    "occupied"
                } else {
                    "virtual"
                };
                // The restricted line is unchanged; an unrestricted one leads
                // with its spin.
                let spin = spin.map_or_else(String::new, |spin| format!("{} ", spin.label()));
                format!("{spin}molecular orbital {number} ({occupancy}), energy {energy:.6} Eh")
            }
            (Some([alpha, beta]), spin) => {
                let occupancy = if self.index < beta {
                    "doubly occupied"
                } else if self.index < alpha {
                    "singly occupied"
                } else {
                    "virtual"
                };
                let frontier = match (spin, self.which) {
                    (Some(spin), Which::Homo) => format!("{} HOMO: ", spin.label()),
                    (Some(spin), Which::Lumo) => format!("{} LUMO: ", spin.label()),
                    _ => String::new(),
                };
                // Only the three occupation subspaces are fixed by the theory.
                // Roothaan and Davidson differ in the doubly occupied and the
                // virtual block of the effective Fock matrix, so the canonical
                // orbitals inside such a block are rotated among themselves
                // from one convention to the other, not just renumbered in
                // energy. The line says so rather than naming the energy alone.
                format!(
                    "{frontier}ROHF spatial orbital {number} ({occupancy}), shared by both \
                     spins; energy {energy:.6} Eh and the mixing within its occupation block \
                     depend on the ROHF canonicalization"
                )
            }
        }
    }
}

#[cfg(test)]
mod tests;

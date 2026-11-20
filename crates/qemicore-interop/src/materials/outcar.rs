//! VASP `OUTCAR`: the energies, forces and stress of the last ionic step.
//!
//! # Conventions
//!
//! `OUTCAR` is a log for people. The VASP wiki has no specification of it:
//! its `OUTCAR` page lists what the file holds, and the layout of a block is
//! shown only where a tutorial or a tag page prints a piece of one. This
//! reader takes the blocks whose printed form it could point to there, finds
//! them by their text, and reads nothing else. Each was read in the wiki's
//! own text on 2026-10-14:
//!
//! | lines in the file                                             | field                | shown in                                  |
//! |---------------------------------------------------------------|----------------------|-------------------------------------------|
//! | `FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)`, a rule, then  |                      | "O atom", `OUTCAR`: information on the energy; heading also in `VCAIMAGES` |
//! | `free  energy   TOTEN  =  … eV`                               | [`Energies::free_energy_toten_ev`] | same; also "Thermodynamic integration between a machine-learned force field and a density functional", step 3 |
//! | `energy  without entropy=  …  energy(sigma->0) =  …`          | the other two of [`Energies`] | "O atom", as above                |
//! | `POSITION  TOTAL-FORCE (eV/Angst)`, a rule, rows, a rule      | [`Forces`]           | "Cd Si relaxation"; "Ni 100 surface relaxation"; `EFOR`, "Output" |
//! | `total drift:  … … …`                                         | [`Forces::total_drift_ev_per_angstrom`] | same; "Energy cutoff and FFT meshes" |
//! | `FORCE on cell =-STRESS in cart. coord.  units (eV):`,        |                      | "O atom", `OUTCAR`: information on stress tensor |
//! | `Direction XX YY ZZ XY YZ ZX`, …, `Total …`, `in kB …`        | [`Stress`]           | same; "Cd Si volume relaxation"           |
//! | `external pressure = … kB  Pullay stress = … kB`              | [`Pressure`]         | same two; `ISIF`; "Volume relaxation"     |
//!
//! **Each energy keeps the name the file gives it.** The block prints three:
//! `TOTEN`, which the wiki calls the free energy of the ion-electron system
//! ("Molecular-dynamics calculations", output table); the energy without
//! entropy; and `energy(sigma->0)`. They differ by the electronic entropy of
//! the smearing, the tutorial says which of them is "the relevant energy for
//! molecules and atoms", and a caller chooses; none is offered here as "the"
//! energy. All three are in eV, the unit of the block's heading.
//!
//! **The last block of each kind is kept.** The `NWRITE` page tabulates what
//! is written when: the total energy and the stress at each ionic step at
//! every verbosity, the forces at each ionic step except at `NWRITE = 0`,
//! where they are written for the first and the last only. So the number of
//! energy blocks is the number of ionic steps recorded
//! ([`Outcar::ionic_steps`]), and the counts of the other two are returned
//! beside it. Each kept block carries the line of its heading.
//!
//! **Units and signs are the file's.** Positions are Cartesian, in Å (the
//! "Ni 100 surface relaxation" table is its `POSCAR` positions times the
//! scaling of 3.53); forces are in eV/Å as the heading says; the two stress
//! rows are in eV and in kB as their labels say, with components in the
//! order of the column heading, which is checked. The block is headed
//! `FORCE on cell =-STRESS`, and the `ISIF` page defines the stress as minus
//! the strain derivative of the energy, positive on the diagonal when the
//! system "wants to expand". The rows are returned as printed and this
//! reader asserts nothing about their sign beyond quoting those two
//! statements. The same page warns that at `ISIF = 1` only the trace is
//! computed and the components "must be disregarded"; `ISIF` is not among
//! the lines read here, so that is the caller's to know.
//!
//! # What a log reader cannot refuse
//!
//! Almost every line of the file is one this reader does not know, so the
//! rule is that of [`crate::chem::gaussian_log`]: a recognised line whose
//! payload does not parse — a field overflowed to asterisks, two numbers run
//! together, a table cut short — is an error with its line, never a skipped
//! value; and a condition that changes what the numbers mean goes into
//! [`Outcar::flags`]. The flags raised are: no energy block; no force table;
//! counts of blocks that differ, so that the kept energies, forces and
//! stress may be of different steps (a file that stops inside a step, or
//! `NWRITE = 0`); a force table whose number of rows differs from the one
//! before; machine-learned force-field energy blocks, headed
//! `ML FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)` (`VCAIMAGES`), which
//! are passed over; and a force or stress heading in a form other than the
//! documented one, which is passed over with its table.
//!
//! # What is not read
//!
//! Named because each is something a caller might expect:
//!
//! - **Whether the run finished.** The wiki shows no line that closes an
//!   `OUTCAR`, so none is looked for. A file cut off after a whole ionic
//!   step reads exactly like a finished one; only a cut inside a step shows,
//!   as differing counts or a truncated block.
//! - **Convergence**, electronic or ionic. The wiki prints the message that
//!   ends a relaxation only in listings of the terminal output.
//! - **The contributions** to the energy and to the stress (`PSCENC`,
//!   `TEWEN`, …, and the `Alpha Z`, `Ewald`, … rows): shown in the tutorial,
//!   printed per electronic step or varying in their set of rows, and not
//!   the final quantities.
//! - **The thermostat block** of a molecular-dynamics run (`EKIN`, `ETOTAL`),
//!   the lattice vectors and volume, the Fermi energy, eigenvalues, charges
//!   and magnetic moments, and the number of ions: a force table is read by
//!   its two rules and not checked against a count from elsewhere.
//!
//! No file written by VASP was read in the tests; the fixtures are written by
//! hand to the documentation.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;

use crate::text::{self, excerpt, fortran_decimal, invalid};

const FORMAT: &str = "outcar";

/// Bytes the reader may build per byte of source: a table row of at least
/// twelve bytes becomes two triples of forty-eight, in vectors that may hold
/// twice what they use while they grow. Only the table being read is held.
const BYTES_PER_SOURCE_BYTE: u64 = 8;

const ENERGY_HEADING: [&str; 7] = [
    "FREE",
    "ENERGIE",
    "OF",
    "THE",
    "ION-ELECTRON",
    "SYSTEM",
    "(eV)",
];
const ML_ENERGY_HEADING: [&str; 8] = [
    "ML",
    "FREE",
    "ENERGIE",
    "OF",
    "THE",
    "ION-ELECTRON",
    "SYSTEM",
    "(eV)",
];
const FORCE_HEADING: [&str; 3] = ["POSITION", "TOTAL-FORCE", "(eV/Angst)"];
const STRESS_HEADING: [&str; 9] = [
    "FORCE", "on", "cell", "=-STRESS", "in", "cart.", "coord.", "units", "(eV):",
];
const STRESS_COLUMNS: [&str; 7] = ["Direction", "XX", "YY", "ZZ", "XY", "YZ", "ZX"];

/// The three energies of one `FREE ENERGIE OF THE ION-ELECTRON SYSTEM`
/// block, each under the file's name for it, in eV.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Energies {
    /// The line of the block's heading, counted from one.
    pub line: usize,
    /// `free  energy   TOTEN`: the free energy of the ion-electron system.
    pub free_energy_toten_ev: f64,
    /// `energy  without entropy`.
    pub energy_without_entropy_ev: f64,
    /// `energy(sigma->0)`.
    pub energy_sigma_to_zero_ev: f64,
}

/// One `POSITION … TOTAL-FORCE (eV/Angst)` table.
#[derive(Debug, Clone, PartialEq)]
pub struct Forces {
    /// The line of the table's heading, counted from one.
    pub line: usize,
    /// The `POSITION` columns: Cartesian, in Å, one row per ion.
    pub positions_angstrom: Vec<[f64; 3]>,
    /// The `TOTAL-FORCE` columns, in eV/Å, one row per ion.
    pub total_force_ev_per_angstrom: Vec<[f64; 3]>,
    /// The `total drift:` line beneath the table, in eV/Å, when there is one.
    pub total_drift_ev_per_angstrom: Option<[f64; 3]>,
}

/// The two summary rows of one `FORCE on cell =-STRESS` block, components
/// in the order `XX YY ZZ XY YZ ZX`, signs as printed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stress {
    /// The line of the block's heading, counted from one.
    pub line: usize,
    /// The row labelled `Total`, in eV.
    pub total_ev: [f64; 6],
    /// The row labelled `in kB`, in kilobar.
    pub in_kb: [f64; 6],
}

/// One `external pressure = … kB` line.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pressure {
    /// The line, counted from one.
    pub line: usize,
    /// `external pressure`, in kilobar.
    pub external_pressure_kb: f64,
    /// `Pullay stress`, in kilobar, when the line carries it. The spelling is
    /// the file's.
    pub pulay_stress_kb: Option<f64>,
}

/// What an `OUTCAR` says about the last ionic step it records.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcar {
    /// How many `FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)` blocks the
    /// file holds: one per ionic step recorded.
    pub ionic_steps: usize,
    /// How many force tables the file holds.
    pub force_tables: usize,
    /// How many stress blocks the file holds.
    pub stress_blocks: usize,
    /// The energies of the last energy block.
    pub energies: Option<Energies>,
    /// The last force table.
    pub forces: Option<Forces>,
    /// The last stress block. Absent from a run that computes no stress,
    /// which is not flagged.
    pub stress: Option<Stress>,
    /// The last `external pressure` line.
    pub pressure: Option<Pressure>,
    /// Conditions that change what the fields above mean. A caller should
    /// treat a record with flags as needing a person.
    pub flags: Vec<String>,
}

// ───────────────────────────── lines ─────────────────────────────

/// The lines of the source with their numbers, polled for cancellation.
struct Cursor<'a> {
    ctx: &'a Ctx,
    lines: std::str::Lines<'a>,
    /// Number of the line last returned, counted from one; zero before it.
    line: usize,
}

impl<'a> Cursor<'a> {
    fn next(&mut self) -> Result<Option<&'a str>> {
        if self.line.is_multiple_of(text::CANCEL_STRIDE) {
            self.ctx.check_cancelled()?;
        }
        let Some(raw) = self.lines.next() else {
            return Ok(None);
        };
        self.line += 1;
        Ok(Some(raw))
    }
}

/// The fields of a line when there are exactly `N` of them.
fn exactly<const N: usize>(raw: &str) -> Option<[&str; N]> {
    let mut fields = raw.split_whitespace();
    let mut out = [""; N];
    for slot in &mut out {
        *slot = fields.next()?;
    }
    fields.next().is_none().then_some(out)
}

/// Whether the words of `raw` are exactly `words`, however they are spaced.
fn reads_as(raw: &str, words: &[&str]) -> bool {
    raw.split_whitespace().eq(words.iter().copied())
}

fn is_rule(raw: &str) -> bool {
    let trimmed = raw.trim();
    trimmed.len() > 10 && trimmed.bytes().all(|b| b == b'-')
}

/// What the reader takes a line for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Line {
    Energy,
    MlEnergy,
    Forces,
    /// Begins like the force heading and is not it.
    ForcesVariant,
    Stress,
    /// Begins like the stress heading and is not it.
    StressVariant,
    Drift,
    Pressure,
    Other,
}

fn classify(raw: &str) -> Line {
    let mut words = raw.split_whitespace();
    match words.next() {
        Some("FREE") if reads_as(raw, &ENERGY_HEADING) => Line::Energy,
        Some("ML") if reads_as(raw, &ML_ENERGY_HEADING) => Line::MlEnergy,
        Some("POSITION") if reads_as(raw, &FORCE_HEADING) => Line::Forces,
        Some("POSITION") if words.next() == Some("TOTAL-FORCE") => Line::ForcesVariant,
        Some("FORCE") if reads_as(raw, &STRESS_HEADING) => Line::Stress,
        Some("FORCE") if words.next() == Some("on") && words.next() == Some("cell") => {
            Line::StressVariant
        }
        Some("total") if words.next() == Some("drift:") => Line::Drift,
        Some("external") if words.next() == Some("pressure") => Line::Pressure,
        _ => Line::Other,
    }
}

fn number(token: &str, line: usize, what: &str) -> Result<f64> {
    fortran_decimal(token).ok_or_else(|| {
        invalid(
            FORMAT,
            line,
            if token.contains('*') {
                format!(
                    "{what} is a field that overflowed to asterisks, {:?}: the number was \
                     never written",
                    excerpt(token, 30)
                )
            } else {
                format!("{what}: {:?} is not a finite number", excerpt(token, 30))
            },
        )
    })
}

fn numbers<const N: usize>(fields: [&str; N], line: usize, what: &str) -> Result<[f64; N]> {
    let mut out = [0.0; N];
    for (slot, field) in out.iter_mut().zip(fields) {
        *slot = number(field, line, what)?;
    }
    Ok(out)
}

// ───────────────────────────── blocks ─────────────────────────────

struct Reader<'a> {
    cursor: Cursor<'a>,
    out: Outcar,
    /// Rows of the force table before the one kept.
    previous_rows: Option<usize>,
    rows_flagged: bool,
    ml_blocks: usize,
    unknown_headings: usize,
}

impl<'a> Reader<'a> {
    /// The next line that is neither blank nor a rule.
    fn payload(&mut self) -> Result<Option<&'a str>> {
        loop {
            match self.cursor.next()? {
                Some(raw) if raw.trim().is_empty() || is_rule(raw) => {}
                other => return Ok(other),
            }
        }
    }

    /// The two lines under `FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)`.
    fn energies(&mut self, heading: usize) -> Result<()> {
        let truncated = || {
            invalid(
                FORMAT,
                heading,
                "this energy block is cut short: the file is truncated",
            )
        };
        let raw = self.payload()?.ok_or_else(truncated)?;
        let line = self.cursor.line;
        let spaced = raw.replace('=', " = ");
        let Some(["free", "energy", "TOTEN", "=", toten, "eV"]) = exactly::<6>(&spaced) else {
            return Err(invalid(
                FORMAT,
                line,
                format!(
                    "expected `free  energy   TOTEN  = … eV` under the heading of line \
                     {heading}, found {:?}",
                    excerpt(raw, 80)
                ),
            ));
        };
        let free_energy_toten_ev = number(toten, line, "TOTEN")?;

        let raw = self.payload()?.ok_or_else(truncated)?;
        let line = self.cursor.line;
        let spaced = raw.replace('=', " = ");
        let Some(
            [
                "energy",
                "without",
                "entropy",
                "=",
                without,
                "energy(sigma->0)",
                "=",
                sigma,
            ],
        ) = exactly::<8>(&spaced)
        else {
            return Err(invalid(
                FORMAT,
                line,
                format!(
                    "expected `energy  without entropy= …  energy(sigma->0) = …` after TOTEN, \
                     found {:?}",
                    excerpt(raw, 80)
                ),
            ));
        };
        self.out.energies = Some(Energies {
            line: heading,
            free_energy_toten_ev,
            energy_without_entropy_ev: number(without, line, "the energy without entropy")?,
            energy_sigma_to_zero_ev: number(sigma, line, "energy(sigma->0)")?,
        });
        self.out.ionic_steps += 1;
        Ok(())
    }

    /// The table under `POSITION … TOTAL-FORCE (eV/Angst)`: a rule, one row
    /// per ion, a rule.
    fn forces(&mut self, heading: usize) -> Result<()> {
        let truncated = || {
            invalid(
                FORMAT,
                heading,
                "this force table is cut short: the file is truncated",
            )
        };
        // Only the table being read is held.
        self.previous_rows = self
            .out
            .forces
            .take()
            .map(|table| table.positions_angstrom.len())
            .or(self.previous_rows);
        let rule = self.cursor.next()?.ok_or_else(truncated)?;
        if !is_rule(rule) {
            return Err(invalid(
                FORMAT,
                self.cursor.line,
                "a force-table heading that is not followed by its rule",
            ));
        }
        let mut positions = Vec::new();
        let mut forces = Vec::new();
        loop {
            let raw = self.cursor.next()?.ok_or_else(truncated)?;
            if is_rule(raw) {
                break;
            }
            let line = self.cursor.line;
            let [x, y, z, fx, fy, fz] = exactly::<6>(raw).ok_or_else(|| {
                invalid(
                    FORMAT,
                    line,
                    format!(
                        "a force-table row is three position and three force components, \
                         found {:?}",
                        excerpt(raw, 90)
                    ),
                )
            })?;
            positions.push(numbers([x, y, z], line, "a position")?);
            forces.push(numbers([fx, fy, fz], line, "a force component")?);
        }
        if positions.is_empty() {
            return Err(invalid(FORMAT, heading, "a force table with no rows"));
        }
        if let Some(before) = self.previous_rows
            && before != positions.len()
            && !self.rows_flagged
        {
            // Once: a file that does this may do it at every step.
            self.rows_flagged = true;
            let rows = positions.len();
            self.out.flags.push(format!(
                "line {heading}: this force table has {rows} rows and the one before it had \
                 {before}"
            ));
        }
        self.out.forces = Some(Forces {
            line: heading,
            positions_angstrom: positions,
            total_force_ev_per_angstrom: forces,
            total_drift_ev_per_angstrom: None,
        });
        self.out.force_tables += 1;
        Ok(())
    }

    /// `total drift:   …   …   …`, beneath a force table.
    fn drift(&mut self, raw: &str, line: usize) -> Result<()> {
        let Some(["total", "drift:", x, y, z]) = exactly::<5>(raw) else {
            return Err(invalid(
                FORMAT,
                line,
                format!(
                    "a `total drift:` line that does not read: {:?}",
                    excerpt(raw, 90)
                ),
            ));
        };
        let drift = numbers([x, y, z], line, "a drift component")?;
        if let Some(table) = &mut self.out.forces {
            table.total_drift_ev_per_angstrom = Some(drift);
        }
        Ok(())
    }

    /// The block under `FORCE on cell =-STRESS …`: the column heading, rows
    /// that are passed over, then `Total` and `in kB`.
    fn stress(&mut self, heading: usize) -> Result<()> {
        let truncated = || {
            invalid(
                FORMAT,
                heading,
                "this stress block is cut short: the file is truncated",
            )
        };
        let columns = self.cursor.next()?.ok_or_else(truncated)?;
        if !reads_as(columns, &STRESS_COLUMNS) {
            return Err(invalid(
                FORMAT,
                self.cursor.line,
                format!(
                    "expected the column heading `Direction XX YY ZZ XY YZ ZX`, found {:?}",
                    excerpt(columns, 90)
                ),
            ));
        }
        let total_ev = loop {
            let raw = self.cursor.next()?.ok_or_else(truncated)?;
            let line = self.cursor.line;
            if raw.split_whitespace().next() == Some("Total") {
                let Some(["Total", xx, yy, zz, xy, yz, zx]) = exactly::<7>(raw) else {
                    return Err(invalid(
                        FORMAT,
                        line,
                        format!(
                            "a `Total` row that is not six numbers: {:?}",
                            excerpt(raw, 90)
                        ),
                    ));
                };
                break numbers([xx, yy, zz, xy, yz, zx], line, "a `Total` component")?;
            }
            if classify(raw) != Line::Other {
                return Err(invalid(
                    FORMAT,
                    heading,
                    format!("this stress block has no `Total` row before line {line}"),
                ));
            }
        };
        let raw = self.cursor.next()?.ok_or_else(truncated)?;
        let line = self.cursor.line;
        let Some(["in", "kB", xx, yy, zz, xy, yz, zx]) = exactly::<8>(raw) else {
            return Err(invalid(
                FORMAT,
                line,
                format!(
                    "expected the `in kB` row of six numbers under `Total`, found {:?}",
                    excerpt(raw, 90)
                ),
            ));
        };
        self.out.stress = Some(Stress {
            line: heading,
            total_ev,
            in_kb: numbers([xx, yy, zz, xy, yz, zx], line, "an `in kB` component")?,
        });
        self.out.stress_blocks += 1;
        Ok(())
    }

    /// `external pressure = … kB`, alone or followed by `Pullay stress = … kB`.
    fn pressure(&mut self, raw: &str, line: usize) -> Result<()> {
        let spaced = raw.replace('=', " = ");
        if spaced.split_whitespace().nth(2) != Some("=") {
            // Prose that begins with the two words.
            return Ok(());
        }
        let (external, pulay) =
            if let Some(["external", "pressure", "=", external, "kB"]) = exactly::<5>(&spaced) {
                (external, None)
            } else if let Some(
                [
                    "external",
                    "pressure",
                    "=",
                    external,
                    "kB",
                    "Pullay",
                    "stress",
                    "=",
                    pulay,
                    "kB",
                ],
            ) = exactly::<10>(&spaced)
            {
                (external, Some(pulay))
            } else {
                return Err(invalid(
                    FORMAT,
                    line,
                    format!(
                        "an `external pressure` line that does not read: {:?}",
                        excerpt(raw, 90)
                    ),
                ));
            };
        self.out.pressure = Some(Pressure {
            line,
            external_pressure_kb: number(external, line, "the external pressure")?,
            pulay_stress_kb: pulay
                .map(|token| number(token, line, "the Pulay stress"))
                .transpose()?,
        });
        Ok(())
    }

    /// The flags that only the whole file can raise.
    fn summarise(&mut self) {
        let Outcar {
            ionic_steps,
            force_tables,
            stress_blocks,
            ..
        } = self.out;
        if self.ml_blocks > 0 {
            let blocks = self.ml_blocks;
            self.out.flags.push(format!(
                "{blocks} machine-learned force-field energy block(s) (`ML FREE ENERGIE …`) \
                 were passed over: the energies kept are those of the last first-principles \
                 step, which need not be the last step"
            ));
        }
        if self.unknown_headings > 0 {
            let headings = self.unknown_headings;
            self.out.flags.push(format!(
                "{headings} force or stress heading(s) in a form this reader does not know \
                 were passed over with their tables"
            ));
        }
        if ionic_steps == 0 {
            self.out.flags.push(
                "no `FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)` block: no energy is returned"
                    .to_owned(),
            );
        }
        if force_tables == 0 {
            self.out.flags.push(
                "no `POSITION … TOTAL-FORCE (eV/Angst)` table: no forces are returned".to_owned(),
            );
        }
        if ionic_steps > 0 && force_tables > 0 && ionic_steps != force_tables {
            self.out.flags.push(format!(
                "{force_tables} force table(s) and {ionic_steps} energy block(s): the forces \
                 and the energies kept may be of different ionic steps (the file stops inside \
                 a step, or forces were written for the first and last step only)"
            ));
        }
        if stress_blocks > 0 && stress_blocks != ionic_steps {
            self.out.flags.push(format!(
                "{stress_blocks} stress block(s) and {ionic_steps} energy block(s): the stress \
                 and the energies kept may be of different ionic steps"
            ));
        }
    }
}

/// Read an `OUTCAR`.
///
/// # Errors
/// [`QError::InvalidInput`](qemicore_common::QError::InvalidInput) with a
/// line number for a recognised line whose payload does not parse (a field
/// of asterisks, numbers run together, a missing column) and for a block
/// that is malformed or cut short.
/// [`QError::Unsupported`](qemicore_common::QError::Unsupported) for a source
/// above [`MAX_SOURCE_BYTES`](crate::text::MAX_SOURCE_BYTES).
/// [`QError::MemoryExceeded`](qemicore_common::QError::MemoryExceeded) and
/// [`QError::Cancelled`](qemicore_common::QError::Cancelled) from the
/// context. A file with none of the blocks is not an error: it reads as a
/// record with every field empty and a flag for each of the two blocks
/// every ionic step prints.
pub fn run(ctx: &Ctx, text: &str) -> Result<Outcar> {
    text::admit(ctx, FORMAT, text, BYTES_PER_SOURCE_BYTE)?;
    let mut reader = Reader {
        cursor: Cursor {
            ctx,
            lines: text.lines(),
            line: 0,
        },
        out: Outcar {
            ionic_steps: 0,
            force_tables: 0,
            stress_blocks: 0,
            energies: None,
            forces: None,
            stress: None,
            pressure: None,
            flags: Vec::new(),
        },
        previous_rows: None,
        rows_flagged: false,
        ml_blocks: 0,
        unknown_headings: 0,
    };
    while let Some(raw) = reader.cursor.next()? {
        let line = reader.cursor.line;
        match classify(raw) {
            Line::Energy => reader.energies(line)?,
            Line::Forces => reader.forces(line)?,
            Line::Stress => reader.stress(line)?,
            Line::Drift => reader.drift(raw, line)?,
            Line::Pressure => reader.pressure(raw, line)?,
            Line::MlEnergy => reader.ml_blocks += 1,
            Line::ForcesVariant | Line::StressVariant => reader.unknown_headings += 1,
            Line::Other => {}
        }
    }
    reader.summarise();
    Ok(reader.out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_are_taken_for_what_their_words_say() {
        let cases = [
            (
                "  FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)",
                Line::Energy,
            ),
            (
                "ML FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)",
                Line::MlEnergy,
            ),
            // The block printed at each electronic step is headed in lower
            // case and is not the ionic-step block.
            (" Free energy of the ion-electron system (eV)", Line::Other),
            (
                " POSITION                 TOTAL-FORCE (eV/Angst)",
                Line::Forces,
            ),
            (" POSITION    TOTAL-FORCE  (eV/Angst)", Line::Forces),
            (
                " POSITION    TOTAL-FORCE (eV/Angst) (other)",
                Line::ForcesVariant,
            ),
            (" POSITION of the ions", Line::Other),
            (
                "  FORCE on cell =-STRESS in cart. coord.  units (eV):",
                Line::Stress,
            ),
            (" FORCE on cell = something else", Line::StressVariant),
            (" FORCES acting on ions", Line::Other),
            ("    total drift:   0.0 0.0 0.0", Line::Drift),
            ("  external pressure =   1.0 kB", Line::Pressure),
            ("  free  energy   TOTEN  =   -1.0 eV", Line::Other),
            ("", Line::Other),
        ];
        for (raw, expected) in cases {
            assert_eq!(classify(raw), expected, "{raw:?}");
        }
    }

    #[test]
    fn a_rule_is_a_line_of_dashes() {
        assert!(is_rule(" ---------------------------"));
        assert!(!is_rule(" -----"));
        assert!(!is_rule(" ----------- x -----------"));
        assert!(!is_rule(""));
    }

    #[test]
    fn numbers_name_the_field_that_did_not_read() {
        let read = numbers(["1.5", "-2", "3D0"], 4, "x").unwrap();
        for (got, expected) in read.iter().zip([1.5_f64, -2.0, 3.0]) {
            assert_eq!(got.to_bits(), expected.to_bits());
        }
        for bad in ["********", "nan", "1.0-2.0", ""] {
            let message = number(bad, 9, "TOTEN").unwrap_err().to_string();
            assert!(message.contains("outcar:line 9"), "{message}");
            assert!(message.contains("TOTEN"), "{message}");
        }
        assert!(
            number("*****", 1, "x")
                .unwrap_err()
                .to_string()
                .contains("asterisks")
        );
    }
}

//! ORCA output files (`.out`): the results, as structured data.
//!
//! # Conventions
//!
//! As for a Gaussian log (see [`crate::chem::gaussian_log`]): the reader
//! finds a few fixed-layout lines by their text, keeps the **last**
//! occurrence of each, and reads nothing else.
//!
//! | text in the output                                | field                       |
//! |---------------------------------------------------|-----------------------------|
//! | `Total Charge           Charge          ....    0` | `charge`                   |
//! | `Multiplicity           Mult            ....    1` | `multiplicity`             |
//! | `CARTESIAN COORDINATES (ANGSTROEM)` and its rows  | `geometry`                  |
//! | `Total Energy       :  -76.32… Eh` under `TOTAL SCF ENERGY` | `scf_energy`      |
//! | `SCF CONVERGED AFTER  11 CYCLES`                  | `scf_converged`, `scf_cycles` |
//! | `FINAL SINGLE POINT ENERGY      -76.32…`          | `final_single_point_energy` |
//! | `THE OPTIMIZATION HAS CONVERGED`                  | `optimization_converged`    |
//! | `VIBRATIONAL FREQUENCIES` and its rows            | `frequencies`               |
//! | `****ORCA TERMINATED NORMALLY****`                | `normal_termination`        |
//!
//! Two energies are kept because they are different numbers:
//! `scf_energy` is the self-consistent-field total energy, and
//! `final_single_point_energy` is the program's last word, which adds
//! whatever the job computed on top — a dispersion correction, a correlation
//! energy. Both are in hartree. Coordinates are printed in angstrom and
//! stored in bohr.
//!
//! The frequency table lists every mode, the translations and rotations
//! among them as `0.00`, and this reader keeps all of them in the order
//! printed, in cm⁻¹; an imaginary mode is printed, and kept, as a negative
//! number. Removing the zero modes is a decision about linearity that the
//! table does not state.
//!
//! Conditions that change what the numbers mean — an SCF or an optimisation
//! that did not converge, an error termination, an energy printed with a
//! convergence warning — are recorded in [`OrcaLog::flags`], as for a
//! Gaussian log, and a recognised line that does not parse is an error with
//! its line number.
//!
//! Layouts were written from memory of the program's output and tested on
//! hand-written fixtures; see [`crate::chem`]. On 2026-10-15 the reader was
//! run on the logs of five ORCA 6.1.1 jobs — RHF, UHF, MP2 and B3LYP single
//! points and an HF optimisation followed by frequencies — and every field
//! above matched what the log prints, read a second way by plain search and
//! by a separate extraction script (`tests/orca_files.rs`; that test is
//! ignored by default because ORCA's licence keeps its logs out of the
//! repository, and the README beside the fixtures records the run). Two
//! layouts were met there that the hand-written fixtures did not have:
//! `SCF CONVERGED AFTER` sits inside a box of asterisks, and the dipole
//! section prints a second, differently laid out `Multiplicity :` line;
//! neither disturbed the reader.
//! Orbital energies, Mulliken charges and the dipole, which those logs
//! print, are not read.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_mol::Atom;

use crate::chem::cartesian_atom;
use crate::text::{self, decimal, excerpt, invalid};

const FORMAT: &str = "orca_log";

/// Bytes the reader may build per byte of source.
const BYTES_PER_SOURCE_BYTE: u64 = 2;

/// Most flags a log may raise before the rest are summarised.
pub const MAX_FLAGS: usize = 32;

/// What an ORCA output says about the calculation it records.
#[derive(Debug, Clone, PartialEq)]
pub struct OrcaLog {
    /// Whether the output holds the normal-termination banner and no error
    /// termination.
    pub normal_termination: bool,
    /// Total charge.
    pub charge: Option<i32>,
    /// Spin multiplicity.
    pub multiplicity: Option<u32>,
    /// The last `Total Energy` of a `TOTAL SCF ENERGY` block, in hartree.
    pub scf_energy: Option<f64>,
    /// `Some(true)` after `SCF CONVERGED AFTER`, `Some(false)` after
    /// `SCF NOT CONVERGED`; the last of either.
    pub scf_converged: Option<bool>,
    /// The cycle count of the last `SCF CONVERGED AFTER` line.
    pub scf_cycles: Option<u32>,
    /// The last `FINAL SINGLE POINT ENERGY`, in hartree.
    pub final_single_point_energy: Option<f64>,
    /// The last `CARTESIAN COORDINATES (ANGSTROEM)` block, in bohr.
    pub geometry: Option<Vec<Atom>>,
    /// `Some(true)` after `THE OPTIMIZATION HAS CONVERGED`, `Some(false)`
    /// when the output says it did not, `None` when it says neither.
    pub optimization_converged: Option<bool>,
    /// Every mode of the last frequency table, zero modes included, in cm⁻¹.
    pub frequencies: Option<Vec<f64>>,
    /// Conditions that change what the fields above mean, each with the line
    /// it was seen on.
    pub flags: Vec<String>,
}

/// The integer after the dots of a `Label   Name   ....   value` line.
fn dotted_integer<T: std::str::FromStr>(raw: &str, line: usize) -> Result<T> {
    raw.rsplit_once("....")
        .and_then(|(_, value)| value.trim().parse::<T>().ok())
        .ok_or_else(|| {
            invalid(
                FORMAT,
                line,
                format!("a `....` line that does not read: {:?}", excerpt(raw, 80)),
            )
        })
}

/// The rows under `CARTESIAN COORDINATES (ANGSTROEM)`. Returns the index of
/// the line after the block.
fn coordinates(lines: &[&str], heading: usize) -> Result<(Vec<Atom>, usize)> {
    let mut at = heading + 1;
    if lines.get(at).is_some_and(|l| l.trim().starts_with("---")) {
        at += 1;
    }
    let mut atoms = Vec::new();
    while let Some(raw) = lines.get(at) {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            break;
        }
        let line = at + 1;
        let fields: Vec<&str> = trimmed.split_whitespace().collect();
        let [symbol, x, y, z] = fields.as_slice() else {
            return Err(invalid(
                FORMAT,
                line,
                format!(
                    "a coordinate row that does not read: {:?}",
                    excerpt(raw, 80)
                ),
            ));
        };
        atoms.push(cartesian_atom(FORMAT, line, symbol, [*x, *y, *z], false)?);
        at += 1;
    }
    if atoms.is_empty() {
        return Err(invalid(
            FORMAT,
            heading + 1,
            "a coordinate heading with no rows under it: the output is truncated",
        ));
    }
    Ok((atoms, at))
}

/// The rows under `VIBRATIONAL FREQUENCIES`: `   6:   1639.47 cm**-1`.
/// Returns the index of the line after the table.
fn frequencies(lines: &[&str], heading: usize) -> Result<(Vec<f64>, usize)> {
    let mut values = Vec::new();
    let mut at = heading + 1;
    while let Some(raw) = lines.get(at) {
        let fields: Vec<&str> = raw.split_whitespace().collect();
        let line = at + 1;
        match fields.as_slice() {
            [index, value, "cm**-1", ..] if index.ends_with(':') => {
                let expected = values.len();
                if index.trim_end_matches(':').parse::<usize>().ok() != Some(expected) {
                    return Err(invalid(
                        FORMAT,
                        line,
                        format!("expected mode {expected} here, found {index:?}"),
                    ));
                }
                values.push(decimal(value).ok_or_else(|| {
                    invalid(
                        FORMAT,
                        line,
                        format!("frequency {value:?} is not a finite number"),
                    )
                })?);
            }
            // The rule, blank lines and the scaling-factor line precede the rows.
            _ if values.is_empty()
                && (fields.is_empty()
                    || raw.trim().starts_with("---")
                    || raw.trim().starts_with("Scaling factor for frequencies")) => {}
            _ => break,
        }
        at += 1;
    }
    if values.is_empty() {
        return Err(invalid(
            FORMAT,
            heading + 1,
            "a frequency heading with no table under it: the output is truncated",
        ));
    }
    Ok((values, at))
}

/// The energy on a `Total Energy       :   -76.3 Eh   -2076.8 eV` line.
fn total_energy(raw: &str, line: usize) -> Result<f64> {
    let fields: Vec<&str> = raw.split_whitespace().collect();
    match fields.as_slice() {
        ["Total", "Energy", ":", energy, "Eh", ..] => decimal(energy),
        _ => None,
    }
    .ok_or_else(|| {
        invalid(
            FORMAT,
            line,
            format!(
                "a `Total Energy` line that does not read: {:?}",
                excerpt(raw, 80)
            ),
        )
    })
}

struct Reader {
    log: OrcaLog,
    terminated: bool,
    errors: usize,
    suppressed: usize,
    /// Inside a `TOTAL SCF ENERGY` block, before its `Total Energy` line.
    in_scf_energy: bool,
}

impl Reader {
    fn flag(&mut self, message: String) {
        if self.log.flags.len() < MAX_FLAGS {
            self.log.flags.push(message);
        } else {
            self.suppressed += 1;
        }
    }

    /// The energy and SCF lines. `false` when `trimmed` is none of them.
    fn energy_line(&mut self, trimmed: &str, line: usize) -> Result<bool> {
        if trimmed == "TOTAL SCF ENERGY" {
            self.in_scf_energy = true;
        } else if self.in_scf_energy && trimmed.starts_with("Total Energy") {
            self.log.scf_energy = Some(total_energy(trimmed, line)?);
            self.in_scf_energy = false;
        } else if trimmed.starts_with("FINAL SINGLE POINT ENERGY") {
            let value = trimmed
                .split_whitespace()
                .next_back()
                .and_then(decimal)
                .ok_or_else(|| {
                    invalid(
                        FORMAT,
                        line,
                        format!(
                            "a final-energy line that does not read: {:?}",
                            excerpt(trimmed, 80)
                        ),
                    )
                })?;
            self.log.final_single_point_energy = Some(value);
            if trimmed.contains('(') {
                self.flag(format!(
                    "line {line}: the final energy is printed with a warning: {}",
                    excerpt(trimmed, 80)
                ));
            }
        } else if trimmed.contains("SCF NOT CONVERGED") {
            self.log.scf_converged = Some(false);
            self.flag(format!("line {line}: the SCF did not converge"));
        } else if let Some((_, rest)) = trimmed.split_once("SCF CONVERGED AFTER") {
            let cycles = rest
                .split_whitespace()
                .next()
                .and_then(|n| n.parse::<u32>().ok())
                .ok_or_else(|| {
                    invalid(
                        FORMAT,
                        line,
                        "an `SCF CONVERGED AFTER` line with no cycle count",
                    )
                })?;
            self.log.scf_converged = Some(true);
            self.log.scf_cycles = Some(cycles);
        } else {
            return Ok(false);
        }
        Ok(true)
    }

    /// The charge, multiplicity, optimisation and termination lines.
    fn status_line(&mut self, trimmed: &str, line: usize) -> Result<()> {
        if trimmed.starts_with("Total Charge") && trimmed.contains("....") {
            self.log.charge = Some(dotted_integer(trimmed, line)?);
        } else if trimmed.starts_with("Multiplicity") && trimmed.contains("....") {
            self.log.multiplicity = Some(dotted_integer(trimmed, line)?);
        } else if trimmed.contains("THE OPTIMIZATION HAS CONVERGED") {
            self.log.optimization_converged = Some(true);
        } else if trimmed.contains("The optimization did not converge") {
            self.log.optimization_converged = Some(false);
            self.flag(format!("line {line}: the optimization did not converge"));
        } else if trimmed.contains("ORCA TERMINATED NORMALLY") {
            self.terminated = true;
        } else if trimmed.contains("ORCA finished by error termination")
            || trimmed.contains("aborting the run")
        {
            self.errors += 1;
            self.flag(format!("line {line}: error termination"));
        }
        Ok(())
    }
}

/// Read an ORCA output file.
///
/// # Errors
/// [`QError::InvalidInput`](qemicore_common::QError::InvalidInput) with a
/// line number for a recognised line whose payload does not parse, a
/// coordinate or frequency heading with nothing under it, a frequency table
/// whose mode numbers do not count from zero, or an element that is not
/// known. [`QError::Unsupported`](qemicore_common::QError::Unsupported) for
/// a dummy atom or point charge among the coordinates and for a source above
/// [`MAX_SOURCE_BYTES`](crate::text::MAX_SOURCE_BYTES).
/// [`QError::MemoryExceeded`](qemicore_common::QError::MemoryExceeded) and
/// [`QError::Cancelled`](qemicore_common::QError::Cancelled) from the
/// context. An output with none of the lines above is not an error: it reads
/// as a record with every field empty and `normal_termination` false.
pub fn run(ctx: &Ctx, text: &str) -> Result<OrcaLog> {
    text::admit(ctx, FORMAT, text, BYTES_PER_SOURCE_BYTE)?;
    let lines: Vec<&str> = text.lines().collect();
    let mut reader = Reader {
        log: OrcaLog {
            normal_termination: false,
            charge: None,
            multiplicity: None,
            scf_energy: None,
            scf_converged: None,
            scf_cycles: None,
            final_single_point_energy: None,
            geometry: None,
            optimization_converged: None,
            frequencies: None,
            flags: Vec::new(),
        },
        terminated: false,
        errors: 0,
        suppressed: 0,
        in_scf_energy: false,
    };
    let mut at = 0;
    while at < lines.len() {
        if at.is_multiple_of(text::CANCEL_STRIDE) {
            ctx.check_cancelled()?;
        }
        let trimmed = lines[at].trim();
        let line = at + 1;
        at += 1;
        if trimmed == "CARTESIAN COORDINATES (ANGSTROEM)" {
            let (atoms, next) = coordinates(&lines, at - 1)?;
            reader.log.geometry = Some(atoms);
            at = next;
        } else if trimmed == "VIBRATIONAL FREQUENCIES" {
            let (values, next) = frequencies(&lines, at - 1)?;
            reader.log.frequencies = Some(values);
            at = next;
        } else if !reader.energy_line(trimmed, line)? {
            reader.status_line(trimmed, line)?;
        }
    }
    reader.log.normal_termination = reader.terminated && reader.errors == 0;
    if reader.suppressed > 0 {
        let more = reader.suppressed;
        reader
            .log
            .flags
            .push(format!("{more} further flags not listed"));
    }
    Ok(reader.log)
}

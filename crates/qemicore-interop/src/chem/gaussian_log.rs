//! Gaussian output logs (`.log`, `.out`): the results, as structured data.
//!
//! # Conventions
//!
//! A log is prose around a few fixed-layout lines. This reader finds those
//! lines by their text and reads nothing else:
//!
//! | line in the log                                   | field                         |
//! |---------------------------------------------------|-------------------------------|
//! | ` Charge =  0 Multiplicity = 1`                   | `charge`, `multiplicity`      |
//! | ` SCF Done:  E(RB3LYP) =  -76.40…  A.U. after …`  | `scf_energy`, `scf_method`, `scf_cycles` |
//! | `Standard orientation:` and its table             | `standard_orientation`        |
//! | `Input orientation:` / `Z-Matrix orientation:`    | `input_orientation`           |
//! | ` Optimization completed.` / ` Optimization stopped.` | `optimization_converged`  |
//! | ` Frequencies --   1713.01   3727.37   3849.42`   | `frequencies`                 |
//! | ` Normal termination of Gaussian …`               | `normal_termination`          |
//!
//! Where a line occurs more than once the **last** is kept, which for an
//! optimisation is the final energy and the final geometry. The two
//! orientations are different frames of the same structure — the program
//! rotates and translates the input into its standard orientation unless
//! told not to — so both are returned and neither is called "the" geometry.
//! Coordinates are printed in angstrom and stored in bohr. Energies are in
//! hartree and frequencies in cm⁻¹, as printed; an imaginary mode is printed,
//! and kept, as a negative number.
//!
//! # What a log reader cannot refuse
//!
//! Almost every line of a log is one this reader does not know, so "refuse
//! what is not recognised" cannot be the rule here as it is for a deck. The
//! rule is instead: a recognised line whose payload does not parse is an
//! error with its line number, never a skipped value; and a condition that
//! changes what the extracted numbers mean is recorded in
//! [`GaussianLog::flags`] — an error termination, an SCF that did not
//! converge, an optimisation that stopped, several job steps in one file,
//! high-precision frequency lines that were passed over. A caller should
//! treat a log with flags, or with `normal_termination` false, as needing a
//! person.
//!
//! Layouts were written from memory of the program's output and tested on
//! hand-written fixtures; see [`crate::chem`].

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_mol::{Atom, Point};

use crate::chem::atom_at;
use crate::text::{self, decimal, excerpt, fortran_decimal, invalid, unsupported};

const FORMAT: &str = "gaussian_log";

/// Bytes the reader may build per byte of source: an orientation row of
/// seventy bytes becomes an atom of under forty.
const BYTES_PER_SOURCE_BYTE: u64 = 2;

/// Most distinct flags a log may raise before the rest are summarised: a
/// long failed optimisation would otherwise repeat one message per step.
pub const MAX_FLAGS: usize = 32;

/// What a Gaussian log says about the calculation it records.
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianLog {
    /// Whether the log ends with a normal termination and holds no error
    /// termination.
    pub normal_termination: bool,
    /// Number of termination lines, normal or not: the number of job steps
    /// (links from `--Link1--`, or an `Opt Freq` compound job) recorded.
    pub job_steps: usize,
    /// Total charge, from the first `Charge = … Multiplicity = …` line.
    pub charge: Option<i32>,
    /// Spin multiplicity, from the same line.
    pub multiplicity: Option<u32>,
    /// The last `SCF Done` energy, in hartree.
    pub scf_energy: Option<f64>,
    /// The label inside `E(…)` on that line, such as `RB3LYP`.
    pub scf_method: Option<String>,
    /// The cycle count on that line.
    pub scf_cycles: Option<u32>,
    /// How many `SCF Done` lines the log holds.
    pub scf_done_count: usize,
    /// The last standard-orientation table, in bohr.
    pub standard_orientation: Option<Vec<Atom>>,
    /// The last input-orientation (or Z-matrix-orientation) table, in bohr.
    pub input_orientation: Option<Vec<Atom>>,
    /// `Some(true)` after `Optimization completed.`, `Some(false)` after
    /// `Optimization stopped.`, `None` when the log has neither.
    pub optimization_converged: Option<bool>,
    /// The harmonic frequencies of the last frequency section, in cm⁻¹.
    pub frequencies: Option<Vec<f64>>,
    /// Conditions that change what the fields above mean, each with the line
    /// it was seen on.
    pub flags: Vec<String>,
}

struct Reader {
    log: GaussianLog,
    last_termination_normal: bool,
    errors: usize,
    suppressed: usize,
}

impl Reader {
    fn flag(&mut self, message: String) {
        if self.log.flags.len() < MAX_FLAGS {
            self.log.flags.push(message);
        } else {
            self.suppressed += 1;
        }
    }

    /// ` SCF Done:  E(RB3LYP) =  -76.4089533263     A.U. after   10 cycles`
    fn scf_done(&mut self, raw: &str, line: usize) -> Result<()> {
        let bad = || {
            invalid(
                FORMAT,
                line,
                format!(
                    "a `SCF Done` line that does not read: {:?}",
                    excerpt(raw, 80)
                ),
            )
        };
        let (_, rest) = raw.split_once("SCF Done:").ok_or_else(bad)?;
        let rest = rest.trim().strip_prefix("E(").ok_or_else(bad)?;
        let (label, rest) = rest.split_once(')').ok_or_else(bad)?;
        let fields: Vec<&str> = rest.split_whitespace().collect();
        let ["=", energy, "A.U.", "after", cycles, "cycles", ..] = fields.as_slice() else {
            return Err(bad());
        };
        self.log.scf_energy = Some(fortran_decimal(energy).ok_or_else(bad)?);
        self.log.scf_cycles = Some(cycles.parse::<u32>().map_err(|_| bad())?);
        self.log.scf_method = Some(label.to_owned());
        self.log.scf_done_count += 1;
        Ok(())
    }

    /// ` Charge =  0 Multiplicity = 1`
    fn charge(&mut self, raw: &str, line: usize) -> Result<()> {
        let fields: Vec<&str> = raw.split_whitespace().collect();
        let ["Charge", "=", charge, "Multiplicity", "=", multiplicity] = fields.as_slice() else {
            // Other lines begin with the word (`Charge distribution …`).
            return Ok(());
        };
        let bad = || {
            invalid(
                FORMAT,
                line,
                "a charge and multiplicity line that does not read",
            )
        };
        let charge = charge.parse::<i32>().map_err(|_| bad())?;
        let multiplicity = multiplicity.parse::<u32>().map_err(|_| bad())?;
        match (self.log.charge, self.log.multiplicity) {
            (None, _) => {
                self.log.charge = Some(charge);
                self.log.multiplicity = Some(multiplicity);
            }
            (Some(c), Some(m)) if c == charge && m == multiplicity => {}
            _ => self.flag(format!(
                "line {line}: charge {charge} and multiplicity {multiplicity} differ from the \
                 first step's"
            )),
        }
        Ok(())
    }

    /// The table under an orientation heading. Returns the index of the line
    /// after its closing rule.
    fn orientation(lines: &[&str], heading: usize) -> Result<(Vec<Atom>, usize)> {
        let truncated = || {
            invalid(
                FORMAT,
                heading + 1,
                "this orientation table is cut short: the log is truncated",
            )
        };
        let is_rule = |index: usize| {
            lines
                .get(index)
                .map(|l| l.trim())
                .map(|l| l.len() > 10 && l.bytes().all(|b| b == b'-'))
        };
        // Rule, two heading lines, rule, rows, rule.
        if !(is_rule(heading + 1).ok_or_else(truncated)?
            && is_rule(heading + 4).ok_or_else(truncated)?)
        {
            return Err(invalid(
                FORMAT,
                heading + 1,
                "an orientation heading that is not followed by its table",
            ));
        }
        let mut atoms = Vec::new();
        let mut at = heading + 5;
        loop {
            if is_rule(at).ok_or_else(truncated)? {
                return Ok((atoms, at + 1));
            }
            let line = at + 1;
            let fields: Vec<&str> = lines[at].split_whitespace().collect();
            // Centre number, atomic number, (atomic type,) x, y, z.
            let (number, xyz) = match fields.as_slice() {
                [_, number, _, x, y, z] | [_, number, x, y, z] => (*number, [*x, *y, *z]),
                _ => {
                    return Err(invalid(
                        FORMAT,
                        line,
                        format!(
                            "an orientation row that does not read: {:?}",
                            excerpt(lines[at], 80)
                        ),
                    ));
                }
            };
            if number.parse::<i64>().is_ok_and(|z| z <= 0) {
                return Err(unsupported(
                    FORMAT,
                    line,
                    &format!("a centre with atomic number {number}"),
                    "dummy and ghost atoms and translation vectors are not read",
                ));
            }
            let mut position = [0.0; 3];
            for (slot, field) in position.iter_mut().zip(xyz) {
                *slot = decimal(field).ok_or_else(|| {
                    invalid(
                        FORMAT,
                        line,
                        format!("coordinate {field:?} is not a finite number"),
                    )
                })?;
            }
            let [x, y, z] = position;
            atoms.push(atom_at(FORMAT, line, number, Point::angstrom(x, y, z))?);
            at += 1;
        }
    }

    /// ` Frequencies --   1713.0153   3727.3731   3849.4287`
    fn frequencies(&mut self, raw: &str, line: usize) -> Result<()> {
        let fields: Vec<&str> = raw.split_whitespace().collect();
        match fields.as_slice() {
            ["Frequencies", "--", values @ ..] if !values.is_empty() => {
                let list = self.log.frequencies.get_or_insert_with(Vec::new);
                for value in values {
                    list.push(fortran_decimal(value).ok_or_else(|| {
                        invalid(
                            FORMAT,
                            line,
                            format!("frequency {value:?} is not a finite number"),
                        )
                    })?);
                }
            }
            ["Frequencies", "---", ..] => {
                if !self.log.flags.iter().any(|f| f.contains("high-precision")) {
                    self.flag(format!(
                        "line {line}: high-precision (`Frequencies ---`) lines were passed over; \
                         the frequencies kept are the standard-precision ones"
                    ));
                }
            }
            _ => {
                return Err(invalid(
                    FORMAT,
                    line,
                    format!(
                        "a frequency line that does not read: {:?}",
                        excerpt(raw, 80)
                    ),
                ));
            }
        }
        Ok(())
    }
}

/// Read a Gaussian log.
///
/// # Errors
/// [`QError::InvalidInput`](qemicore_common::QError::InvalidInput) with a
/// line number for a recognised line whose payload does not parse, an
/// orientation table that is malformed or cut short, or an atomic number
/// outside the elements known.
/// [`QError::Unsupported`](qemicore_common::QError::Unsupported) for a dummy
/// or ghost centre in an orientation table and for a source above
/// [`MAX_SOURCE_BYTES`](crate::text::MAX_SOURCE_BYTES).
/// [`QError::MemoryExceeded`](qemicore_common::QError::MemoryExceeded) and
/// [`QError::Cancelled`](qemicore_common::QError::Cancelled) from the
/// context. A log with none of the lines above is not an error: it reads as
/// a record with every field empty and `normal_termination` false.
pub fn run(ctx: &Ctx, text: &str) -> Result<GaussianLog> {
    text::admit(ctx, FORMAT, text, BYTES_PER_SOURCE_BYTE)?;
    let lines: Vec<&str> = text.lines().collect();
    let mut reader = Reader {
        log: GaussianLog {
            normal_termination: false,
            job_steps: 0,
            charge: None,
            multiplicity: None,
            scf_energy: None,
            scf_method: None,
            scf_cycles: None,
            scf_done_count: 0,
            standard_orientation: None,
            input_orientation: None,
            optimization_converged: None,
            frequencies: None,
            flags: Vec::new(),
        },
        last_termination_normal: false,
        errors: 0,
        suppressed: 0,
    };
    let mut at = 0;
    while at < lines.len() {
        if at.is_multiple_of(text::CANCEL_STRIDE) {
            ctx.check_cancelled()?;
        }
        let raw = lines[at];
        let trimmed = raw.trim();
        let line = at + 1;
        at += 1;
        if trimmed == "Standard orientation:" {
            let (atoms, next) = Reader::orientation(&lines, at - 1)?;
            reader.log.standard_orientation = Some(atoms);
            at = next;
        } else if trimmed == "Input orientation:" || trimmed == "Z-Matrix orientation:" {
            let (atoms, next) = Reader::orientation(&lines, at - 1)?;
            reader.log.input_orientation = Some(atoms);
            at = next;
        } else if trimmed.starts_with("SCF Done:") {
            reader.scf_done(trimmed, line)?;
        } else if trimmed.starts_with("Charge =") {
            reader.charge(trimmed, line)?;
        } else if trimmed.starts_with("Frequencies --") {
            reader.frequencies(trimmed, line)?;
        } else if trimmed.starts_with("Harmonic frequencies (cm**-1)") {
            // A new frequency section replaces an earlier one.
            reader.log.frequencies = None;
        } else if trimmed.starts_with("Optimization completed") {
            reader.log.optimization_converged = Some(true);
        } else if trimmed.starts_with("Optimization stopped") {
            reader.log.optimization_converged = Some(false);
            reader.flag(format!(
                "line {line}: the optimization stopped without converging"
            ));
        } else if trimmed.starts_with(">>>>>>>>>> Convergence criterion not met")
            || trimmed.starts_with("Convergence failure")
        {
            reader.flag(format!("line {line}: the SCF did not converge"));
        } else if trimmed.starts_with("Normal termination of Gaussian") {
            reader.log.job_steps += 1;
            reader.last_termination_normal = true;
        } else if trimmed.starts_with("Error termination") {
            // The program prints the line twice for one failure; count steps once.
            if reader.last_termination_normal || reader.errors == 0 {
                reader.log.job_steps += 1;
            }
            reader.errors += 1;
            reader.last_termination_normal = false;
            reader.flag(format!("line {line}: error termination"));
        }
    }
    reader.log.normal_termination = reader.last_termination_normal && reader.errors == 0;
    if reader.log.job_steps > 1 {
        let steps = reader.log.job_steps;
        reader.flag(format!(
            "{steps} job steps in one log: each field holds the last value printed"
        ));
    }
    if reader.suppressed > 0 {
        let more = reader.suppressed;
        reader
            .log
            .flags
            .push(format!("{more} further flags not listed"));
    }
    Ok(reader.log)
}

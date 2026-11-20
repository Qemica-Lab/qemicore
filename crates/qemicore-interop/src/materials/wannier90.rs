//! Wannier90: the files around a wannierisation, read and written.
//!
//! | module  | file            | holds                                             |
//! |---------|-----------------|---------------------------------------------------|
//! | [`win`] | `seedname.win`  | the system part of the master input               |
//! | [`eig`] | `seedname.eig`  | band energies `ε_nk`, eV                          |
//! | [`mmn`] | `seedname.mmn`  | overlaps `M_mn^(k,b)` between neighbouring k-points |
//! | [`amn`] | `seedname.amn`  | projections `A_mn^(k)` on trial functions         |
//! | [`hr`]  | `seedname_hr.dat` | the Hamiltonian `H_mn(R)` between Wannier functions |
//!
//! Each module has a reader `run(ctx, text)` and a writer `export(record)`,
//! and each record is one file: plain fields, no reference to another record
//! and no dependence on `qemicore_wannier`, whose shapes they follow (a
//! complex number is `[re, im]`, a matrix is one row-major vector, a lattice
//! vector is `[i32; 3]`) so that a consumer converts units and nothing else.
//!
//! # Where the layouts come from
//!
//! The Wannier90 user guide, as its Markdown sources stood in the repository
//! `wannier-developers/wannier90`, branch `develop`, tree
//! `86e487dfb580a66389eed1f3100568411b38bfdb`, read on 2026-10-14:
//! `docs/docs/user_guide/wannier90/parameters.md` for the master input,
//! `postproc.md` for `.eig`, `.mmn` and `.amn`, and `files.md` for
//! `_hr.dat` and the units. Each module names the section behind every rule
//! it enforces and, separately, what that section leaves unsaid. No file
//! written by Wannier90 or by an interface to it was read, and none written
//! here was given to it: the fixtures of the tests were typed by hand from
//! those sections.
//!
//! # Conventions
//!
//! **Units are the file's.** Energies are electronvolts (`postproc.md`,
//! "`seedname.eig` file"; `files.md`, "Units": "Energy is always in eV"),
//! lengths are ångström or bohr as the block that holds them says, k-points
//! are fractions of the reciprocal lattice vectors. Nothing is converted.
//!
//! **Counting.** Files count bands, Wannier functions and k-points from one;
//! records count from zero, and a k-point's index is its position in the
//! `kpoints` block of the master input, which is what every other file's
//! k-point number refers to (`postproc.md`: "the ordinal corresponding to
//! its position in the list of k-points in `seedname.win`").
//!
//! **Numbers.** The guide fixes no number format, so a number is read if it
//! is a finite decimal, with an `E` or a Fortran `D` exponent, and written
//! in the shortest decimal form that reads back to the same bits rather than
//! in the fixed-width form of the guide's examples, which would not. A file
//! written here and read here is the same record bit for bit.
//!
//! **Blank lines.** In the four data files a line of white space carries
//! nothing and is skipped wherever it stands after the first line, which is
//! a comment and is kept as written. The guide gives a blank line no meaning
//! in any of them; every other departure from a file's layout is refused
//! with its line.
//!
//! **Size.** A reader is handed at most
//! [`MAX_SOURCE_BYTES`](crate::text::MAX_SOURCE_BYTES) of text. The readers
//! of the three matrix files compute what their header asks for before they
//! allocate, refuse a header the text is too short to honour, and admit the
//! rest against the memory budget of the context.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

use crate::text::{self, excerpt, fortran_decimal, invalid, invalid_whole};

pub mod amn;
pub mod eig;
pub mod hr;
pub mod mmn;
pub mod win;

/// The two length units a block of the master input may be written in.
///
/// `parameters.md`, "Cell Lattice Vectors" and "Ionic Positions": the first
/// line of the block is `Ang` or `Bohr`, and ångström when it is absent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LengthUnit {
    /// Ångström, the default.
    Angstrom,
    /// Bohr.
    Bohr,
}

/// Check that the files of one calculation describe the same calculation.
///
/// Only relations the guide states are checked:
///
/// - the band count of `.mmn` and of `.amn` is `num_bands` of the master
///   input, or `num_wann` when that is absent (`parameters.md`,
///   "`num_bands`": "Total number of bands passed to the code in the
///   `seedname.mmn` file. Default `num_bands`=`num_wann`");
/// - the Wannier-function count of `.amn` and of `_hr.dat` is `num_wann`;
/// - the k-point count of `.eig`, `.mmn` and `.amn` is the length of the
///   `kpoints` block, whose positions their k-point numbers refer to.
///
/// Not checked, because the sections read do not state them: that the band
/// count of `.eig` is `num_bands`, and that the `kpoints` block has as many
/// entries as `mp_grid` has points. A caller that needs either checks it.
///
/// # Errors
/// [`QError::InvalidInput`] with field `wannier90.set`, naming the first two
/// numbers that disagree.
pub fn consistent(
    win: &win::Win,
    eig: Option<&eig::Eig>,
    mmn: Option<&mmn::Mmn>,
    amn: Option<&amn::Amn>,
    hr: Option<&hr::Hr>,
) -> Result<()> {
    let bands = win.num_bands.unwrap_or(win.num_wann);
    let kpoints = win.kpoints.len();
    let checks = [
        ("num_bands", ".mmn", mmn.map(|m| m.num_bands), bands),
        ("num_bands", ".amn", amn.map(|a| a.num_bands), bands),
        ("num_wann", ".amn", amn.map(|a| a.num_wann), win.num_wann),
        ("num_wann", "_hr.dat", hr.map(|h| h.num_wann), win.num_wann),
        (
            "the k-point count",
            ".eig",
            eig.map(eig::Eig::num_kpts),
            kpoints,
        ),
        (
            "the k-point count",
            ".mmn",
            mmn.map(|m| m.num_kpts),
            kpoints,
        ),
        (
            "the k-point count",
            ".amn",
            amn.map(|a| a.num_kpts),
            kpoints,
        ),
    ];
    for (what, file, found, expected) in checks {
        if let Some(found) = found
            && found != expected
        {
            return Err(QError::InvalidInput {
                field: "wannier90.set".to_owned(),
                message: format!("{what} is {found} in {file} and {expected} in .win"),
            });
        }
    }
    Ok(())
}

// ───────────────────────── shared by the readers ─────────────────────────

/// The lines of a data file that carry something, with their numbers, polled
/// for cancellation as they are taken.
struct Records<'a> {
    ctx: &'a Ctx,
    lines: std::iter::Enumerate<std::str::Lines<'a>>,
    /// Number of the last line taken, blank or not; zero before the first.
    last: usize,
}

impl<'a> Records<'a> {
    fn new(ctx: &'a Ctx, text: &'a str) -> Self {
        Self {
            ctx,
            lines: text.lines().enumerate(),
            last: 0,
        }
    }

    /// The first line exactly as written: the comment of a data file.
    fn comment(&mut self, format: &str) -> Result<&'a str> {
        match self.lines.next() {
            Some((_, raw)) => {
                self.last = 1;
                Ok(raw)
            }
            None => Err(invalid_whole(format, "the file is empty")),
        }
    }

    /// The next line that is not blank, or `None` at the end of the text.
    fn next(&mut self) -> Result<Option<(usize, &'a str)>> {
        for (index, raw) in self.lines.by_ref() {
            if index.is_multiple_of(text::CANCEL_STRIDE) {
                self.ctx.check_cancelled()?;
            }
            self.last = index.saturating_add(1);
            if !raw.trim().is_empty() {
                return Ok(Some((self.last, raw)));
            }
        }
        Ok(None)
    }

    /// The next line that is not blank; the end of the text is a refusal at
    /// the last line there was.
    fn expect(&mut self, format: &str, what: &str) -> Result<(usize, &'a str)> {
        match self.next()? {
            Some(found) => Ok(found),
            None => Err(invalid(
                format,
                self.last,
                format!("the file ends here, where {what} was expected"),
            )),
        }
    }

    /// How many lines that are not blank are still to come, and the number of
    /// the last of them (of the last line taken, when there is none).
    fn remaining(&self) -> (usize, usize) {
        let mut count = 0_usize;
        let mut last = self.last;
        for (index, raw) in self.lines.clone() {
            if !raw.trim().is_empty() {
                count = count.saturating_add(1);
                last = index.saturating_add(1);
            }
        }
        (count, last)
    }
}

/// Exactly `N` white-space separated fields, or `None`.
fn fields<const N: usize>(line: &str) -> Option<[&str; N]> {
    let mut out = [""; N];
    let mut words = line.split_whitespace();
    for slot in &mut out {
        *slot = words.next()?;
    }
    words.next().is_none().then_some(out)
}

/// A line that does not have the fields its place in the file calls for.
fn misshapen(format: &str, line: usize, expected: &str, raw: &str) -> QError {
    invalid(
        format,
        line,
        format!("expected `{expected}`, found {:?}", excerpt(raw, 60)),
    )
}

/// A finite real number.
fn real(format: &str, line: usize, token: &str) -> Result<f64> {
    fortran_decimal(token).ok_or_else(|| {
        invalid(
            format,
            line,
            format!("{:?} is not a finite number", excerpt(token, 40)),
        )
    })
}

/// A count: a whole number of at least one.
fn count(format: &str, line: usize, token: &str, what: &str) -> Result<usize> {
    token
        .parse::<usize>()
        .ok()
        .filter(|value| *value >= 1)
        .ok_or_else(|| {
            invalid(
                format,
                line,
                format!(
                    "{what} = {:?} is not a positive integer",
                    excerpt(token, 40)
                ),
            )
        })
}

/// An index written from one, returned from zero; it must lie in `1..=limit`.
fn ordinal(format: &str, line: usize, token: &str, what: &str, limit: usize) -> Result<usize> {
    token
        .parse::<usize>()
        .ok()
        .filter(|value| (1..=limit).contains(value))
        .map(|value| value - 1)
        .ok_or_else(|| {
            invalid(
                format,
                line,
                format!("{what} {:?} is not in 1..={limit}", excerpt(token, 40)),
            )
        })
}

/// A signed integer: a component of a lattice vector.
fn integer(format: &str, line: usize, token: &str, what: &str) -> Result<i32> {
    token.parse::<i32>().map_err(|_| {
        invalid(
            format,
            line,
            format!("{what} {:?} is not an integer", excerpt(token, 40)),
        )
    })
}

/// The refusal of a file whose text ends before its header is honoured.
fn truncated(format: &str, last: usize, have: usize, need: usize, shape: &str) -> QError {
    invalid(
        format,
        last,
        format!(
            "the file ends here with {have} line(s) after its header, which promises at least \
             {need}: {shape}"
        ),
    )
}

/// The refusal of a header whose counts multiply past what can be addressed.
fn overflowing(format: &str, line: usize, counts: &str) -> QError {
    invalid(
        format,
        line,
        format!("the counts {counts} overflow: no file holds that many lines"),
    )
}

// ───────────────────────── shared by the writers ─────────────────────────

/// A record that cannot be written as its format.
fn unwritable(format: &str, part: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: format!("{format}.{part}"),
        message: message.into(),
    }
}

/// Whether `line` survives being written as one line and read back: it holds
/// no line feed and does not end in the carriage return a reader strips.
fn is_one_line(line: &str) -> bool {
    !line.contains('\n') && !line.ends_with('\r')
}

/// Refuse a comment that would not read back as the first line it is.
fn check_comment(format: &str, comment: &str) -> Result<()> {
    if is_one_line(comment) {
        Ok(())
    } else {
        Err(unwritable(
            format,
            "comment",
            "the comment is one line: it may not hold a line feed or end in a carriage return",
        ))
    }
}

/// Refuse a complex array with a component that is not finite.
fn check_finite(format: &str, part: &str, values: &[[f64; 2]]) -> Result<()> {
    if values.iter().flatten().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(unwritable(format, part, "a value is not finite"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields_are_counted_exactly() {
        assert_eq!(fields::<3>(" 1\t2  3 "), Some(["1", "2", "3"]));
        assert_eq!(fields::<3>("1 2"), None);
        assert_eq!(fields::<3>("1 2 3 4"), None);
        assert_eq!(fields::<0>("   "), Some([]));
    }

    #[test]
    fn integers_are_held_to_their_ranges() {
        assert_eq!(count("x", 1, "3", "n").unwrap(), 3);
        for bad in ["0", "-1", "1.0", "", "99999999999999999999999", "two"] {
            assert!(count("x", 1, bad, "n").is_err(), "{bad}");
        }
        assert_eq!(ordinal("x", 1, "1", "k", 2).unwrap(), 0);
        assert_eq!(ordinal("x", 1, "2", "k", 2).unwrap(), 1);
        for bad in ["0", "3", "-1", "1.5"] {
            assert!(ordinal("x", 1, bad, "k", 2).is_err(), "{bad}");
        }
        assert_eq!(integer("x", 1, "-3", "G").unwrap(), -3);
        assert!(integer("x", 1, "2147483648", "G").is_err());
        assert!(real("x", 1, "nan").is_err());
        assert_eq!(
            real("x", 1, "-2.5D-01").unwrap().to_bits(),
            (-0.25_f64).to_bits()
        );
    }

    #[test]
    fn blank_lines_are_skipped_and_counted_past() {
        let ctx = Ctx::new();
        let mut records = Records::new(&ctx, "a comment\n\n 1 2\n   \n 3\n\n");
        assert_eq!(records.comment("x").unwrap(), "a comment");
        assert_eq!(records.remaining(), (2, 5));
        assert_eq!(records.next().unwrap(), Some((3, " 1 2")));
        assert_eq!(records.next().unwrap(), Some((5, " 3")));
        assert_eq!(records.remaining(), (0, 5));
        assert_eq!(records.next().unwrap(), None);
        // The end of the text is refused at the last line there was.
        let error = records.expect("x", "more").unwrap_err();
        assert!(
            matches!(&error, QError::InvalidInput { field, .. } if field == "x:line 6"),
            "{error:?}"
        );
        assert!(Records::new(&ctx, "").comment("x").is_err());
    }

    #[test]
    fn the_lines_are_polled_for_cancellation_as_they_are_taken() {
        // Cancelled after admission, as a caller on another thread would: the
        // next line taken at a multiple of the stride notices.
        let ctx = Ctx::new();
        let text = "c\n".repeat(2 * text::CANCEL_STRIDE + 2);
        let mut records = Records::new(&ctx, &text);
        for _ in 0..=text::CANCEL_STRIDE {
            assert!(records.next().unwrap().is_some());
        }
        ctx.cancel_token().cancel();
        let mut taken = 0;
        let stopped = loop {
            match records.next() {
                Ok(Some(_)) => taken += 1,
                Ok(None) => break false,
                Err(error) => break matches!(error, QError::Cancelled { .. }),
            }
        };
        assert!(stopped, "read to the end of a cancelled file");
        assert!(
            taken < text::CANCEL_STRIDE,
            "{taken} lines after the cancellation"
        );
    }

    #[test]
    fn a_comment_must_read_back_as_one_line() {
        assert!(check_comment("x", "written by hand").is_ok());
        assert!(check_comment("x", "").is_ok());
        assert!(check_comment("x", "two\nlines").is_err());
        assert!(check_comment("x", "stripped\r").is_err());
    }
}

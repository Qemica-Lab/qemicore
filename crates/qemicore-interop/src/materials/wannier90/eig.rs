//! `seedname.eig`: the band energies at every k-point, read and written.
//!
//! # Layout
//!
//! From the Wannier90 user guide, `postproc.md`, section "`seedname.eig`
//! file" (see the [parent module](super) for the revision and date): the
//! file "contains the Kohn-Sham eigenvalues ε_nk (in eV) at each point in
//! the Monkhorst-Pack mesh", and "each line consist of two integers and a
//! real number. The first integer is the band index, the second integer
//! gives the ordinal corresponding to the k-point in the list of k-points in
//! `seedname.win`, and the real number is the eigenvalue." There is no
//! header and no comment line.
//!
//! # The order of the lines
//!
//! The prose of that section states no order. Its example lists bands 1 to 4
//! of k-point 1 in sequence, and that is the order this reader requires: the
//! band index runs fastest and the k-point slowest, both from one, without a
//! gap or a repeat. With no header, the order is also what tells the reader
//! the two counts: the number of bands is where the first k-point stops, and
//! every later k-point must have as many. A file in another order is refused
//! at the first line out of place rather than sorted, because nothing read
//! says Wannier90 would take it.
//!
//! # What is refused
//!
//! A line that is not `band k energy`; an energy that is not finite; an
//! index out of sequence, which is how a missing or repeated line shows; a
//! file that ends inside a k-point; an empty file.

use std::fmt::Write as _;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

use super::{Records, fields, misshapen, real, unwritable};
use crate::text::{self, excerpt, invalid, invalid_whole, shortest};

const FORMAT: &str = "eig";

/// Bytes the reader builds per byte of source.
///
/// The shortest line, `1 1 0`, is six bytes and becomes one double; at one
/// band per k-point it also becomes a vector of its own, about forty bytes
/// with its allocation. Sixteen covers that and the slack of a growing
/// vector.
const BYTES_PER_SOURCE_BYTE: u64 = 16;

/// The contents of a `.eig` file.
#[derive(Debug, Clone, PartialEq)]
pub struct Eig {
    /// `energies_ev[k][band]`: the eigenvalue `ε_nk` in electronvolts, with
    /// the k-point and the band counted from zero. Every k-point has the same
    /// number of bands.
    pub energies_ev: Vec<Vec<f64>>,
}

impl Eig {
    /// Number of k-points.
    #[must_use]
    pub fn num_kpts(&self) -> usize {
        self.energies_ev.len()
    }

    /// Number of bands at each k-point.
    #[must_use]
    pub fn num_bands(&self) -> usize {
        self.energies_ev.first().map_or(0, Vec::len)
    }
}

fn index(line: usize, token: &str, what: &str) -> Result<usize> {
    token.parse::<usize>().map_err(|_| {
        invalid(
            FORMAT,
            line,
            format!("{what} {:?} is not a whole number", excerpt(token, 40)),
        )
    })
}

/// The refusal of a line whose indices are not the next in sequence.
fn out_of_order(
    line: usize,
    found: (usize, usize),
    filled: usize,
    kpoint: usize,
    bands: Option<usize>,
) -> QError {
    let next_band = format!("band {} of k-point {kpoint}", filled.saturating_add(1));
    let next_kpoint = format!("band 1 of k-point {}", kpoint.saturating_add(1));
    let expected = match bands {
        Some(n) if filled < n => next_band,
        Some(_) => next_kpoint,
        None if filled == 0 => next_band,
        None => format!("{next_band} or {next_kpoint}"),
    };
    invalid(
        FORMAT,
        line,
        format!(
            "expected {expected}, found band {} of k-point {}: bands run fastest and both \
             indices count from one without a gap or a repeat",
            found.0, found.1
        ),
    )
}

/// Read a `.eig` file.
///
/// # Errors
/// [`QError::InvalidInput`] with the line for a line that is not
/// `band k energy`, an energy that is not finite, an index out of sequence,
/// and a file that ends inside a k-point; without a line for an empty file.
/// [`QError::Unsupported`] for a source above
/// [`MAX_SOURCE_BYTES`](crate::text::MAX_SOURCE_BYTES).
/// [`QError::MemoryExceeded`] when the record does not fit the budget of
/// `ctx`, and [`QError::Cancelled`].
pub fn run(ctx: &Ctx, text: &str) -> Result<Eig> {
    text::admit(ctx, FORMAT, text, BYTES_PER_SOURCE_BYTE)?;
    let mut records = Records::new(ctx, text);
    let mut energies_ev: Vec<Vec<f64>> = Vec::new();
    // Bands per k-point: known once the first k-point has closed.
    let mut bands: Option<usize> = None;
    let mut current: Vec<f64> = Vec::new();
    while let Some((line, raw)) = records.next()? {
        let [band, kpoint, energy] =
            fields(raw).ok_or_else(|| misshapen(FORMAT, line, "band k energy", raw))?;
        let found = (
            index(line, band, "the band index")?,
            index(line, kpoint, "the k-point index")?,
        );
        let energy = real(FORMAT, line, energy)?;
        let here = energies_ev.len().saturating_add(1);
        let filled = current.len();
        let room = bands.is_none_or(|n| filled < n);
        let full = filled > 0 && bands.is_none_or(|n| filled == n);
        if room && found == (filled.saturating_add(1), here) {
            current.push(energy);
        } else if full && found == (1, here.saturating_add(1)) {
            bands = Some(filled);
            energies_ev.push(std::mem::replace(&mut current, Vec::with_capacity(filled)));
            current.push(energy);
        } else {
            return Err(out_of_order(line, found, filled, here, bands));
        }
    }
    if current.is_empty() {
        return Err(invalid_whole(FORMAT, "the file holds no eigenvalue"));
    }
    if let Some(n) = bands
        && current.len() != n
    {
        return Err(invalid(
            FORMAT,
            records.last,
            format!(
                "the file ends inside k-point {}: {} of {n} bands",
                energies_ev.len().saturating_add(1),
                current.len()
            ),
        ));
    }
    energies_ev.push(current);
    Ok(Eig { energies_ev })
}

/// Write a `.eig` file.
///
/// One line per eigenvalue, `band k energy`, bands fastest and both indices
/// from one, each energy in the shortest decimal form that reads back to the
/// same bits. [`run`] reads the result back to an equal [`Eig`].
///
/// # Errors
/// [`QError::InvalidInput`] when there is no k-point or no band, the
/// k-points do not all have the same number of bands, or an energy is not
/// finite.
pub fn export(eig: &Eig) -> Result<String> {
    let bands = eig.num_bands();
    if bands == 0 {
        return Err(unwritable(
            FORMAT,
            "energies_ev",
            "a file holds at least one band at one k-point",
        ));
    }
    let mut out = String::new();
    for (k, row) in eig.energies_ev.iter().enumerate() {
        if row.len() != bands {
            return Err(unwritable(
                FORMAT,
                "energies_ev",
                format!(
                    "k-point {k} has {} bands and the first has {bands}",
                    row.len()
                ),
            ));
        }
        for (band, energy) in row.iter().enumerate() {
            if !energy.is_finite() {
                return Err(unwritable(FORMAT, "energies_ev", "a value is not finite"));
            }
            let _ = writeln!(
                out,
                "{:>5} {:>5}  {}",
                band.saturating_add(1),
                k.saturating_add(1),
                shortest(*energy)
            );
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_band_count_is_where_the_first_k_point_stops() {
        let ctx = Ctx::new();
        let one = run(&ctx, "1 1 0.5\n2 1 1.5\n3 1 2.5\n").unwrap();
        assert_eq!((one.num_kpts(), one.num_bands()), (1, 3));
        let two = run(&ctx, "1 1 0.5\n1 2 1.5\n1 3 2.5\n").unwrap();
        assert_eq!((two.num_kpts(), two.num_bands()), (3, 1));
        // A second k-point may not be longer or shorter than the first.
        assert!(run(&ctx, "1 1 0.5\n1 2 1.5\n2 2 2.5\n").is_err());
        assert!(run(&ctx, "1 1 0.5\n2 1 1.5\n1 2 2.5\n1 3 0.0\n").is_err());
    }

    #[test]
    fn the_expected_line_is_named() {
        let message = |text: &str| match run(&Ctx::new(), text).unwrap_err() {
            QError::InvalidInput { message, .. } => message,
            other => panic!("{other:?}"),
        };
        assert!(message("2 1 0.5\n").starts_with("expected band 1 of k-point 1,"));
        assert!(
            message("1 1 0.5\n3 1 0.5\n")
                .starts_with("expected band 2 of k-point 1 or band 1 of k-point 2,")
        );
        assert!(
            message("1 1 0.5\n2 1 0.5\n1 2 0.5\n1 3 0.5\n")
                .starts_with("expected band 2 of k-point 2,")
        );
        assert!(
            message("1 1 0.5\n1 2 0.5\n2 2 0.5\n").starts_with("expected band 1 of k-point 3,")
        );
    }
}

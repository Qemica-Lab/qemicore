//! Native, structure-only POSCAR import; no VASP/POTCAR or filesystem access.
//!
//! Scaling follows the [POSCAR specification](https://vasp.at/wiki/POSCAR).
//! Declared H–Rn element symbols are required and treated as authoritative here;
//! this does not certify the species of a VASP run, which also depends on POTCAR.
//! The caller explicitly supplies periodic lattice axes. Comment text and empty
//! species groups are not part of crystal identity; sites are never reordered.
//!
//! This deliberately strict subset refuses selective dynamics, velocities,
//! restart data, decorated species labels and extra columns. It accepts one
//! positive scale, one negative target volume, or three positive Cartesian-axis
//! scales, and explicit Direct/D, Cartesian/C or Kartesian/K modes (case ignored).
//! Blank records inside the structure are errors; trailing blank lines are allowed.

use qemicore_common::ctx::Ctx;
use qemicore_common::units::Length;
use qemicore_common::{QError, Result};
use qemicore_mol::{Point, element};

use crate::crystal::admit;
use crate::lattice::invalid;
use crate::{Crystal, Lattice, Site};

/// Read a self-contained POSCAR text into the native crystal representation.
///
/// The supplied `periodic` flags refer to lattice vectors, not Cartesian axes;
/// they cannot be inferred from vacuum spacing. Angstrom conversion happens here.
/// Scratch and site storage are admitted before allocation, and cancellation is
/// checked per record/site. Returned storage is caller-owned after admission ends.
///
/// # Errors
/// Returns `INVALID_INPUT` with a source line for malformed records or invalid
/// geometry, `UNSUPPORTED` for selective dynamics or species-less legacy files,
/// and propagates memory-admission and cancellation failures. Nonblank trailing
/// records are refused rather than silently discarding velocities/restart data.
///
/// ```
/// use qemicore_common::ctx::Ctx;
/// use qemicore_pbc::poscar;
/// # fn main() -> qemicore_common::Result<()> {
/// let text = "silicon\n1\n5 0 0\n0 5 0\n0 0 5\nSi\n1\nDirect\n0 0 0\n";
/// let crystal = poscar::parse(&Ctx::new(), text, [true; 3])?;
/// assert_eq!(crystal.sites()[0].z, 14);
/// # Ok(())
/// # }
/// ```
pub fn parse(ctx: &Ctx, text: &str, periodic: [bool; 3]) -> Result<Crystal> {
    ctx.check_cancelled()?;
    let _input_memory = admit(ctx, text.len(), 64)?;
    let mut input = Records {
        ctx,
        lines: text.lines(),
        number: 0,
    };
    input.next()?; // Free comment: deliberately excluded from structure identity.
    let scales = numbers(input.next()?, 2)?;
    let mut raw = [[0.0; 3]; 3];
    for vector in &mut raw {
        *vector = triple(input.next()?, input.number)?;
    }
    let scale = scaling(&scales, raw)?;
    let vectors = raw.map(|v| std::array::from_fn(|axis| Length::angstrom(v[axis] * scale[axis])));
    let lattice = Lattice::new(vectors).map_err(|e| located(e, 3))?;
    let species_line = input.next()?;
    let mut species = Vec::new();
    for token in species_line.split_whitespace() {
        ctx.check_cancelled()?;
        if token.parse::<usize>().is_ok() {
            return Err(unsupported(
                6,
                "species-less POSCAR needs external element information; supply H–Rn element symbols",
            ));
        }
        species.push(element::atomic_number(token).map_err(|e| located(e, 6))?);
    }
    if species.is_empty() {
        return Err(at(6, "explicit H–Rn element symbols are required"));
    }
    let mut counts = Vec::new();
    let mut total = 0_usize;
    for token in input.next()?.split_whitespace() {
        ctx.check_cancelled()?;
        let count = token
            .parse::<usize>()
            .map_err(|_| at(7, "expected nonnegative integer species counts"))?;
        total = total
            .checked_add(count)
            .ok_or_else(|| at(7, "site count overflow"))?;
        counts.push(count);
    }
    if counts.len() != species.len() || total == 0 {
        return Err(at(
            7,
            "one count per species and at least one site are required",
        ));
    }
    let mode = input.next()?.trim();
    if mode.starts_with(['S', 's']) {
        return Err(unsupported(
            8,
            "selective dynamics cannot be preserved by the current Crystal type",
        ));
    }
    let cartesian = match mode.to_ascii_lowercase().as_str() {
        "direct" | "d" => false,
        "cartesian" | "c" | "kartesian" | "k" => true,
        _ => {
            return Err(at(
                8,
                "expected explicit Direct/D, Cartesian/C or Kartesian/K mode",
            ));
        }
    };
    let _site_memory = admit(ctx, total, 128).map_err(|e| located(e, 7))?;
    // The declared count is not yet backed by text: a site record is at least
    // six bytes, so the input length bounds what can be read before truncation.
    let mut sites = Vec::with_capacity(total.min(text.len() / 6));
    for (z, count) in species.into_iter().zip(counts) {
        for _ in 0..count {
            let position = triple(input.next()?, input.number)?;
            let fractional = if cartesian {
                let xyz: [f64; 3] = std::array::from_fn(|axis| position[axis] * scale[axis]);
                lattice
                    .fractional(Point::angstrom(xyz[0], xyz[1], xyz[2]))
                    .map_err(|e| located(e, input.number))?
            } else {
                position
            };
            lattice
                .cartesian(fractional)
                .map_err(|e| located(e, input.number))?;
            sites.push(Site { z, fractional });
        }
    }
    for line in input.lines {
        ctx.check_cancelled()?;
        input.number += 1;
        if !line.trim().is_empty() {
            return Err(at(
                input.number,
                "extra sites, velocities and restart records are not supported",
            ));
        }
    }
    Crystal::new(ctx, lattice, periodic, sites)
}

struct Records<'a> {
    ctx: &'a Ctx,
    lines: std::str::Lines<'a>,
    number: usize,
}

impl<'a> Records<'a> {
    fn next(&mut self) -> Result<&'a str> {
        self.ctx.check_cancelled()?;
        self.number += 1;
        self.lines
            .next()
            .ok_or_else(|| at(self.number, "truncated POSCAR record"))
    }
}

fn numbers(line: &str, number: usize) -> Result<Vec<f64>> {
    line.split_whitespace()
        .map(|token| {
            // Fortran scientific notation is common in local structure exports.
            token
                .replace(['D', 'd'], "E")
                .parse::<f64>()
                .ok()
                .filter(|x| x.is_finite())
                .ok_or_else(|| at(number, "expected finite numeric components"))
        })
        .collect()
}

fn triple(line: &str, number: usize) -> Result<[f64; 3]> {
    numbers(line, number)?.try_into().map_err(|_| {
        at(
            number,
            "expected exactly three components; extra columns are not supported",
        )
    })
}

fn scaling(values: &[f64], raw: [[f64; 3]; 3]) -> Result<[f64; 3]> {
    let out = match values {
        [s] if *s > 0.0 => [*s; 3],
        [s] if *s < 0.0 => {
            // Normalize first: the unscaled vectors need not themselves be in
            // the final lattice's length domain, and their raw determinant can
            // overflow/underflow even when the requested final cell is ordinary.
            let largest = raw.iter().flatten().fold(0.0_f64, |m, x| m.max(x.abs()));
            if largest == 0.0 {
                return Err(at(3, "zero cell cannot be scaled to a target volume"));
            }
            let [a, b, c] = raw.map(|v| v.map(|x| x / largest));
            let det = ((a[0] * (b[1] * c[2] - b[2] * c[1])) + (a[1] * (b[2] * c[0] - b[0] * c[2])))
                + (a[2] * (b[0] * c[1] - b[1] * c[0]));
            if det == 0.0 {
                return Err(at(3, "singular or unrepresentable unscaled cell volume"));
            }
            [(-s).cbrt() / det.abs().cbrt() / largest; 3]
        }
        [x, y, z] if *x > 0.0 && *y > 0.0 && *z > 0.0 => [*x, *y, *z],
        _ => {
            return Err(at(
                2,
                "expected one nonzero scale or three positive axis scales",
            ));
        }
    };
    if out.iter().all(|s| s.is_finite() && *s > 0.0) {
        Ok(out)
    } else {
        Err(at(2, "effective scale is not positive and representable"))
    }
}

fn at(line: usize, message: &str) -> QError {
    invalid(&format!("cell.poscar:line {line}"), message)
}

fn located(error: QError, line: usize) -> QError {
    match error {
        QError::InvalidInput { message, .. } => at(line, &message),
        other => other,
    }
}

fn unsupported(line: usize, message: &str) -> QError {
    QError::Unsupported {
        what: format!("POSCAR line {line}: {message}"),
        hint: None,
    }
}

//! Z-matrix (internal coordinates): reader and writer.
//!
//! The one structure format here that is not Cartesian, so unlike [`super::xyz`]
//! the reader does real work: the file states bond lengths, valence angles and
//! torsions, and a Cartesian frame has to be built from them. Two conventions
//! are baked in because the format carries no way to state them:
//!
//! * **Units** are Angstrom and degrees. Every z-matrix dialect in circulation
//!   agrees and no file declares it, so it is fixed here rather than
//!   configurable — a knob would only let a caller silently reinterpret a file.
//! * **Torsion sign** is IUPAC: looking along `B -> C`, the torsion `A-B-C-D` is
//!   positive when `A-B` must be rotated clockwise to eclipse `C-D`.
//!   Equivalently `sign(phi) == sign((B-A) . ((C-B) x (D-C)))`, which is the
//!   form `torsion` actually computes. Getting this backwards builds the
//!   mirror image of the intended molecule — which has the same distance
//!   matrix, the same formula and the same energy for every achiral property,
//!   so it survives any test that does not look at a signed volume. That is
//!   what `chirality_survives_a_round_trip` exists for.
//!
//! A z-matrix fixes geometry only up to a rigid motion. [`parse`] pins the
//! remaining freedom by putting entry 1 at the origin, entry 2 on `+z`, and
//! entry 3 in the `x >= 0` half of the `xz` plane. Nothing downstream may depend
//! on that choice; it exists so that output is deterministic, not because the
//! orientation means anything.
//!
//! Dummy atoms (`X`, `XX`) are read and dropped once construction finishes. They
//! are not decoration: a torsion whose three reference atoms are collinear has
//! no value at all, so a linear fragment can only be extended through an
//! off-axis dummy.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use qemicore_common::units::Length;
use qemicore_common::{QError, Result};

use crate::geometry::Point;
use crate::molecule::{Atom, Molecule};

use super::at_line;

/// Sine of the angle at the middle reference atom below which a torsion is
/// refused on read.
///
/// The torsion plane normal is `(B-A) x (C-B)`; as the three references become
/// collinear that normal shrinks toward round-off and its *direction* — which is
/// the entire out-of-plane placement — becomes noise. The direction error is
/// `~eps/sin`, so the placement error is `~r*eps/sin`: at `1e-6` that is `1e-10`
/// Angstrom, four orders below anything chemically meaningful, and it grows
/// linearly as the threshold is relaxed.
const MIN_REFERENCE_SINE: f64 = 1e-6;

/// The same quantity for the *writer*, which unlike the reader gets to choose
/// its references and should therefore choose well: a file written at the
/// reader's floor would be reconstructable only just.
const WRITER_MIN_SINE: f64 = 1e-3;

/// Two positions closer than this are treated as one point, which makes every
/// direction derived from them meaningless.
const MIN_SEPARATION_ANGSTROM: f64 = 1e-10;

/// A vector in Angstrom.
///
/// [`Point`] deliberately exposes no vector algebra — it is a position in Bohr,
/// and giving it `+`/`-` would invite mixing positions with displacements. The
/// z-matrix construction is the one place in this crate that needs cross
/// products, so it carries its own three-vector rather than widening `Point`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct V3 {
    x: f64,
    y: f64,
    z: f64,
}

impl V3 {
    const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }

    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }

    fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }

    fn norm(self) -> f64 {
        self.dot(self).sqrt()
    }

    /// `None` when the vector is too short for its direction to mean anything.
    fn unit(self) -> Option<Self> {
        let n = self.norm();
        (n > MIN_SEPARATION_ANGSTROM).then(|| self.scale(1.0 / n))
    }
}

/// Angle at `b` in `a-b-c`, in radians.
///
/// Uses `atan2` of the cross and dot products rather than `acos` of the
/// normalized dot: `acos` loses half its significant digits near 0 and 180
/// degrees, which is exactly where z-matrix angles cluster.
fn angle_at(a: V3, b: V3, c: V3) -> Option<f64> {
    let (u, v) = (a.sub(b), c.sub(b));
    if u.norm() <= MIN_SEPARATION_ANGSTROM || v.norm() <= MIN_SEPARATION_ANGSTROM {
        return None;
    }
    Some(u.cross(v).norm().atan2(u.dot(v)))
}

/// IUPAC torsion `a-b-c-d`, in radians, in `(-pi, pi]`.
///
/// The numerator is `|b2| * b1 . (b2 x b3)` — a scalar triple product — so the
/// sign is manifestly the handedness of the three bond vectors, which is the
/// property the IUPAC clockwise rule encodes.
fn torsion(a: V3, b: V3, c: V3, d: V3) -> Option<f64> {
    let (b1, b2, b3) = (b.sub(a), c.sub(b), d.sub(c));
    let len2 = b2.norm();
    if len2 <= MIN_SEPARATION_ANGSTROM {
        return None;
    }
    let (n1, n2) = (b1.cross(b2), b2.cross(b3));
    if n1.norm() <= MIN_SEPARATION_ANGSTROM || n2.norm() <= MIN_SEPARATION_ANGSTROM {
        return None;
    }
    Some((len2 * b1.dot(b2.cross(b3))).atan2(n1.dot(n2)))
}

/// One parsed z-matrix line, before geometry is built.
struct Entry {
    symbol: String,
    /// Zero-based references; only the first `rank` entries are meaningful.
    refs: [usize; 3],
    /// Bond length (Angstrom), angle (degrees), torsion (degrees).
    values: [f64; 3],
    /// How many internal coordinates this entry carries: 0, 1, 2 or 3.
    rank: usize,
    /// One-based source line, for error messages.
    line: usize,
}

/// Parse a z-matrix.
///
/// Accepts an optional trailing variable block, introduced either by a blank
/// line or by a `Variables:` / `Constants:` header, whose entries are
/// `name = value` or `name value`. A reference may be written `-name` to negate
/// the variable, which is how mirror-image torsions are normally expressed.
///
/// # Errors
/// Returns [`QError::InvalidInput`], naming the offending line, for a wrong
/// field count, an unparsable or undefined value, a reference to an entry that
/// does not exist yet, a repeated reference, a non-positive bond length, or a
/// torsion whose three reference atoms are collinear.
pub fn parse(text: &str, charge: i32, multiplicity: u32) -> Result<Molecule> {
    let (body, variable_lines) = split_sections(text);
    let variables = parse_variables(&variable_lines)?;
    let entries = parse_entries(&body, &variables)?;
    let positions = build_cartesian(&entries)?;

    let mut atoms = Vec::with_capacity(entries.len());
    for (entry, p) in entries.iter().zip(&positions) {
        if is_dummy(&entry.symbol) {
            continue;
        }
        atoms.push(
            Atom::new(&entry.symbol, Point::angstrom(p.x, p.y, p.z))
                .map_err(|e| at_line(e, entry.line))?,
        );
    }
    if atoms.is_empty() {
        return Err(QError::InvalidInput {
            field: "mol.geom".into(),
            message: "z-matrix defines no real atoms (only dummies)".into(),
        });
    }
    Molecule::new(atoms, charge, multiplicity)
}

/// `X` and `XX` are the two spellings in circulation. The element table already
/// refuses `X`, so a dummy that reached [`Atom::new`] would be a confusing
/// "unknown element" rather than the intended placeholder.
fn is_dummy(symbol: &str) -> bool {
    let s = symbol.trim();
    s.eq_ignore_ascii_case("x") || s.eq_ignore_ascii_case("xx")
}

/// Split into the geometry body and the variable block.
///
/// The body ends at the first blank line *after* at least one entry, or at an
/// explicit header. Leading blank lines are therefore harmless, which matters
/// because job files embed these blocks with surrounding whitespace.
fn split_sections(text: &str) -> (Vec<(usize, String)>, Vec<(usize, String)>) {
    let mut body = Vec::new();
    let mut variables = Vec::new();
    let mut in_variables = false;

    for (index, raw) in text.lines().enumerate() {
        let line = raw.trim();
        let number = index + 1;
        if line.is_empty() {
            in_variables |= !body.is_empty();
            continue;
        }
        if line.starts_with('#') {
            continue;
        }
        let key = line.trim_end_matches(':').to_ascii_lowercase();
        if key == "variables" || key == "constants" {
            in_variables = true;
            continue;
        }
        if in_variables {
            variables.push((number, line.to_string()));
        } else {
            body.push((number, line.to_string()));
        }
    }
    (body, variables)
}

/// `BTreeMap` rather than `HashMap`: the error message for a duplicate name is
/// part of the output, and iteration order must not depend on hash seed.
fn parse_variables(lines: &[(usize, String)]) -> Result<BTreeMap<String, f64>> {
    let mut map = BTreeMap::new();
    for (number, line) in lines {
        let (name, value) = match line.split_once('=') {
            Some((n, v)) => (n.trim(), v.trim()),
            None => line
                .split_once(char::is_whitespace)
                .map_or(("", ""), |(n, v)| (n.trim(), v.trim())),
        };
        let parsed = value.parse::<f64>().ok().filter(|v| v.is_finite());
        let (Some(parsed), false) = (parsed, name.is_empty()) else {
            return Err(QError::InvalidInput {
                field: format!("mol.geom:line {number}"),
                message: format!("expected a `name = value` assignment, got {line:?}"),
            });
        };
        if map.insert(name.to_string(), parsed).is_some() {
            return Err(QError::InvalidInput {
                field: format!("mol.geom:line {number}"),
                message: format!(
                    "variable {name:?} is defined twice; which definition wins would be \
                     silent and arbitrary"
                ),
            });
        }
    }
    Ok(map)
}

/// Field count for entry `index` (zero-based): symbol, then one reference/value
/// pair per internal coordinate.
fn expected_fields(index: usize) -> usize {
    1 + 2 * index.min(3)
}

fn parse_entries(
    body: &[(usize, String)],
    variables: &BTreeMap<String, f64>,
) -> Result<Vec<Entry>> {
    if body.is_empty() {
        return Err(QError::InvalidInput {
            field: "mol.geom".into(),
            message: "no atoms found".into(),
        });
    }
    let mut entries: Vec<Entry> = Vec::with_capacity(body.len());
    for (index, (number, line)) in body.iter().enumerate() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        let want = expected_fields(index);
        if fields.len() != want {
            return Err(QError::InvalidInput {
                field: format!("mol.geom:line {number}"),
                message: format!(
                    "z-matrix entry {} takes exactly {want} field(s), got {}: {line:?}",
                    index + 1,
                    fields.len()
                ),
            });
        }
        entries.push(build_entry(index, *number, &fields, variables)?);
    }
    Ok(entries)
}

fn build_entry(
    index: usize,
    number: usize,
    fields: &[&str],
    variables: &BTreeMap<String, f64>,
) -> Result<Entry> {
    let rank = index.min(3);
    let mut refs = [usize::MAX; 3];
    let mut values = [0.0; 3];
    for slot in 0..rank {
        let reference = parse_reference(fields[1 + 2 * slot], index, number)?;
        if refs[..slot].contains(&reference) {
            return Err(QError::InvalidInput {
                field: format!("mol.geom:line {number}"),
                message: format!(
                    "entry {} references atom {} twice; the three reference atoms must \
                     be distinct or the internal coordinates are not independent",
                    index + 1,
                    reference + 1
                ),
            });
        }
        refs[slot] = reference;
        values[slot] = resolve_value(fields[2 + 2 * slot], number, variables)?;
    }
    // Spelled to catch NaN: `x <= 0.0` is false for NaN, so the old form waved
    // a NaN bond length straight through into the coordinates.
    if rank >= 1 && (values[0].is_nan() || values[0] <= 0.0) {
        return Err(QError::InvalidInput {
            field: format!("mol.geom:line {number}"),
            message: format!("bond length must be positive, got {}", values[0]),
        });
    }
    Ok(Entry {
        symbol: fields[0].to_string(),
        refs,
        values,
        rank,
        line: number,
    })
}

/// References are one-based and may only look backwards, which is what makes a
/// z-matrix constructible in a single pass.
fn parse_reference(field: &str, index: usize, number: usize) -> Result<usize> {
    let raw = field.parse::<usize>().ok().filter(|r| *r >= 1);
    let Some(raw) = raw else {
        return Err(QError::InvalidInput {
            field: format!("mol.geom:line {number}"),
            message: format!("reference {field:?} is not a positive atom index"),
        });
    };
    if raw > index {
        return Err(QError::InvalidInput {
            field: format!("mol.geom:line {number}"),
            message: format!(
                "entry {} references atom {raw}, which is not defined yet; z-matrix \
                 references must point backwards",
                index + 1
            ),
        });
    }
    Ok(raw - 1)
}

fn resolve_value(field: &str, number: usize, variables: &BTreeMap<String, f64>) -> Result<f64> {
    // Finite only: "nan" and "inf" parse as f64 and would otherwise be taken
    // as literal values instead of falling through to the variable table,
    // where they fail with a message that names them.
    if let Some(value) = field.parse::<f64>().ok().filter(|v| v.is_finite()) {
        return Ok(value);
    }
    let (sign, name) = match field.strip_prefix('-') {
        Some(rest) => (-1.0, rest),
        None => (1.0, field),
    };
    variables
        .get(name)
        .map(|v| sign * v)
        .ok_or_else(|| QError::InvalidInput {
            field: format!("mol.geom:line {number}"),
            message: format!(
                "{field:?} is neither a number nor a defined variable \
                 ({} variable(s) in scope)",
                variables.len()
            ),
        })
}

/// Build Cartesian positions, in Angstrom.
fn build_cartesian(entries: &[Entry]) -> Result<Vec<V3>> {
    let mut positions: Vec<V3> = Vec::with_capacity(entries.len());
    for entry in entries {
        let p = match entry.rank {
            0 => Some(V3::new(0.0, 0.0, 0.0)),
            1 => Some(V3::new(0.0, 0.0, entry.values[0])),
            2 => place_with_angle(
                positions[entry.refs[0]],
                positions[entry.refs[1]],
                entry.values[0],
                entry.values[1].to_radians(),
            ),
            _ => place_with_torsion(
                positions[entry.refs[2]],
                positions[entry.refs[1]],
                positions[entry.refs[0]],
                entry.values[0],
                entry.values[1].to_radians(),
                entry.values[2].to_radians(),
            ),
        };
        positions.push(p.ok_or_else(|| degenerate(entry))?);
    }
    Ok(positions)
}

fn degenerate(entry: &Entry) -> QError {
    let references: Vec<usize> = entry.refs[..entry.rank].iter().map(|r| r + 1).collect();
    let what = if entry.rank >= 3 {
        "collinear (or coincident), so the torsion on this entry has no defined value; \
         insert a dummy atom `X` off the axis"
    } else {
        "coincident, so the angle on this entry has no defined value"
    };
    QError::InvalidInput {
        field: format!("mol.geom:line {}", entry.line),
        message: format!("reference atoms {references:?} are {what}"),
    }
}

/// Place an atom from a bond length and an angle only (the third entry, or any
/// entry whose torsion is not given).
///
/// The out-of-plane freedom is unconstrained, so it is spent on a fixed
/// convention — the component of `x` perpendicular to the bond, falling back to
/// `y` when the bond is along `x`.
fn place_with_angle(c: V3, b: V3, r: f64, theta: f64) -> Option<V3> {
    let u = b.sub(c).unit()?;
    let mut reference = V3::new(1.0, 0.0, 0.0);
    if reference.sub(u.scale(reference.dot(u))).norm() < 1e-6 {
        reference = V3::new(0.0, 1.0, 0.0);
    }
    let p = reference.sub(u.scale(reference.dot(u))).unit()?;
    Some(
        c.add(u.scale(r * theta.cos()))
            .add(p.scale(r * theta.sin())),
    )
}

/// Natural-extension placement: put `D` at distance `r` from `c`, with angle
/// `theta` at `c` to `b`, and torsion `phi` about the `b-c` bond measured from
/// `a`.
///
/// `-cos(theta)` rather than `+cos(theta)` because `theta` is the interior angle
/// `b-c-D`, so its cosine is taken against `c -> b`, and the frame's first axis
/// points the other way (`b -> c`).
fn place_with_torsion(a: V3, b: V3, c: V3, r: f64, theta: f64, phi: f64) -> Option<V3> {
    let (b1, b2) = (b.sub(a), c.sub(b));
    let bc = b2.unit()?;
    let normal = b1.cross(b2);
    // Collinear references make `normal` a round-off artefact pointing anywhere.
    if normal.norm() <= MIN_REFERENCE_SINE * b1.norm() * b2.norm() {
        return None;
    }
    let n = normal.unit()?;
    let m = n.cross(bc);
    Some(
        c.add(bc.scale(-r * theta.cos()))
            .add(m.scale(r * theta.sin() * phi.cos()))
            .add(n.scale(r * theta.sin() * phi.sin())),
    )
}

/// Render a molecule as a z-matrix, in Angstrom and degrees.
///
/// References are chosen greedily — nearest previously written atom for the
/// bond, then its nearest neighbour for the angle, then whichever remaining atom
/// is furthest from the line through those two. That last criterion is the whole
/// difficulty: a reference triple that is nearly collinear defines no torsion,
/// so the file would parse and rebuild a different molecule.
///
/// # Errors
/// Returns [`QError::Unsupported`] for a molecule whose first four atoms admit
/// no non-collinear reference triple — a strictly linear system such as
/// acetylene. That is a limitation of the format, not of this writer: expressing
/// it needs dummy atoms, which have no representation in [`Molecule`]. Write
/// such a system as XYZ.
///
/// Returns [`QError::InvalidInput`] if two atoms coincide, or if an atomic
/// number has no symbol.
pub fn write(mol: &Molecule) -> Result<String> {
    let positions: Vec<V3> = mol
        .atoms
        .iter()
        .map(|a| {
            V3::new(
                Length::bohr(a.position.x).as_angstrom(),
                Length::bohr(a.position.y).as_angstrom(),
                Length::bohr(a.position.z).as_angstrom(),
            )
        })
        .collect();

    let mut out = String::new();
    for (index, atom) in mol.atoms.iter().enumerate() {
        let symbol = atom.symbol()?;
        if index == 0 {
            let _ = writeln!(out, "{symbol}");
            continue;
        }
        let refs = choose_references(&positions, index)?;
        let coordinates = measure(&positions, index, &refs)?;
        let _ = write!(out, "{symbol:<3}");
        for (slot, value) in coordinates.iter().enumerate() {
            let _ = write!(out, " {:>4} {value:>18.10}", refs[slot] + 1);
        }
        out.push('\n');
    }
    Ok(out)
}

/// The internal coordinates of `index` against `refs`, in Angstrom and degrees.
fn measure(positions: &[V3], index: usize, refs: &[usize]) -> Result<Vec<f64>> {
    let coincident = || QError::InvalidInput {
        field: "mol.geom".into(),
        message: format!(
            "atom {} coincides with one of its reference atoms",
            index + 1
        ),
    };
    let p = positions[index];
    let mut values = vec![p.sub(positions[refs[0]]).norm()];
    if values[0] <= MIN_SEPARATION_ANGSTROM {
        return Err(coincident());
    }
    if refs.len() >= 2 {
        let angle = angle_at(p, positions[refs[0]], positions[refs[1]]).ok_or_else(coincident)?;
        values.push(angle.to_degrees());
    }
    if refs.len() >= 3 {
        let phi = torsion(
            positions[refs[2]],
            positions[refs[1]],
            positions[refs[0]],
            p,
        )
        .ok_or_else(coincident)?;
        values.push(phi.to_degrees());
    }
    Ok(values)
}

/// Pick 1, 2 or 3 backward references for atom `index`.
fn choose_references(positions: &[V3], index: usize) -> Result<Vec<usize>> {
    let nearest_to = |target: usize, exclude: &[usize]| -> Vec<usize> {
        let mut candidates: Vec<usize> = (0..index).filter(|p| !exclude.contains(p)).collect();
        // `sort_by` with a total order on (distance, index) keeps ties resolved
        // by index, so the written file does not depend on sort stability.
        candidates.sort_by(|a, b| {
            let (da, db) = (
                positions[*a].sub(positions[target]).norm(),
                positions[*b].sub(positions[target]).norm(),
            );
            da.total_cmp(&db).then(a.cmp(b))
        });
        candidates
    };

    let bond = nearest_to(index, &[])[0];
    if index == 1 {
        return Ok(vec![bond]);
    }
    let angle_candidates = nearest_to(bond, &[bond]);
    if index == 2 {
        return Ok(vec![bond, angle_candidates[0]]);
    }
    for &angle in &angle_candidates {
        if let Some(torsion_ref) = best_torsion_reference(positions, index, bond, angle) {
            return Ok(vec![bond, angle, torsion_ref]);
        }
    }
    Err(QError::Unsupported {
        what: format!("z-matrix for this geometry (atom {})", index + 1),
        hint: Some(
            "every candidate reference triple is collinear, which a z-matrix cannot \
             express without dummy atoms; write the structure as XYZ instead"
                .into(),
        ),
    })
}

/// The previously written atom furthest from the line through `bond` and
/// `angle`, measured as the sine of the angle at `angle` — `None` if none of
/// them clears [`WRITER_MIN_SINE`].
fn best_torsion_reference(
    positions: &[V3],
    index: usize,
    bond: usize,
    angle: usize,
) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for candidate in 0..index {
        if candidate == bond || candidate == angle {
            continue;
        }
        let Some(theta) = angle_at(positions[candidate], positions[angle], positions[bond]) else {
            continue;
        };
        let sine = theta.sin().abs();
        if sine > WRITER_MIN_SINE && best.is_none_or(|(_, b)| sine > b) {
            best = Some((candidate, sine));
        }
    }
    best.map(|(candidate, _)| candidate)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Angstrom positions of a parsed z-matrix, for comparison against
    /// hand-derived coordinates.
    fn cartesian(text: &str, charge: i32, multiplicity: u32) -> Vec<V3> {
        let mol = parse(text, charge, multiplicity).expect("parse");
        mol.atoms
            .iter()
            .map(|a| {
                V3::new(
                    Length::bohr(a.position.x).as_angstrom(),
                    Length::bohr(a.position.y).as_angstrom(),
                    Length::bohr(a.position.z).as_angstrom(),
                )
            })
            .collect()
    }

    fn max_deviation(got: &[V3], want: &[V3]) -> f64 {
        got.iter()
            .zip(want)
            .map(|(g, w)| g.sub(*w).norm())
            .fold(0.0, f64::max)
    }

    /// CO2: an angle of exactly 180 degrees must put the two oxygens on opposite
    /// sides of the carbon, at exactly the stated distance. Nothing here depends
    /// on the placement convention except the sign of `z`, so the oracle is the
    /// geometry itself.
    ///
    /// Measured maximum deviation from the exact answer: 1.4e-16 Angstrom, which
    /// is the Angstrom/Bohr round trip rather than the construction. The
    /// tolerance below sits two orders above that.
    #[test]
    fn a_180_degree_angle_gives_a_collinear_molecule() {
        let got = cartesian("C\nO 1 1.16\nO 1 1.16 2 180.0\n", 0, 1);
        let want = [
            V3::new(0.0, 0.0, 0.0),
            V3::new(0.0, 0.0, 1.16),
            V3::new(0.0, 0.0, -1.16),
        ];
        assert!(max_deviation(&got, &want) < 1e-14, "{got:?}");
    }

    /// Hydrogen peroxide skeleton with every bond 1 Angstrom, both angles 90
    /// degrees and the torsion +90 degrees. The Cartesian answer is a unit cube
    /// walk and can be read off without any code:
    ///
    /// * atom 1 at the origin, atom 2 on `+z` by convention;
    /// * atom 3 is at 90 degrees to `3->2->1`, one Angstrom away, in the `xz`
    ///   plane, so `(1, 0, 1)`;
    /// * atom 4 is at 90 degrees to `4->3->2` and 90 degrees of torsion, which
    ///   puts it purely along the `1-2-3` plane normal: `(1, 1, 1)`.
    ///
    /// The last coordinate is the sign test. Under IUPAC, viewing along
    /// `B -> C = +x` with `up = +z` (hence `right = -y`), `B->A = (0,0,-1)`
    /// points down and `C->D = (0,1,0)` points left; rotating `A-B` clockwise
    /// from down to left is +90 degrees. A reader with the opposite sign
    /// convention places atom 4 at `(1, -1, 1)` and fails here.
    ///
    /// Measured maximum deviation: 2.5e-16 Angstrom; tolerance two orders above.
    #[test]
    fn torsion_sign_follows_the_iupac_rule() {
        let got = cartesian("H\nO 1 1.0\nO 2 1.0 1 90.0\nH 3 1.0 2 90.0 1 90.0\n", 0, 1);
        let want = [
            V3::new(0.0, 0.0, 0.0),
            V3::new(0.0, 0.0, 1.0),
            V3::new(1.0, 0.0, 1.0),
            V3::new(1.0, 1.0, 1.0),
        ];
        assert!(max_deviation(&got, &want) < 1e-14, "{got:?}");
    }

    /// A perfect tetrahedron, checked by a closed form rather than by numbers
    /// copied out of the construction: with all four bonds equal to `r` and all
    /// angles `acos(-1/3)`, the law of cosines gives every ligand-ligand
    /// distance as `r * sqrt(8/3)`, and all six must be equal.
    ///
    /// This is a real oracle for the torsion machinery: atoms 4 and 5 are placed
    /// with torsions of +120 and -120 degrees, and any error in the angle, the
    /// torsion or the frame breaks the equality. Measured worst deviation across
    /// the six distances: 1.0e-12 Angstrom — larger than the other cases here
    /// because `109.4712206344` degrees is itself a truncation of `acos(-1/3)`.
    /// The tolerance is an order above the measurement.
    #[test]
    fn tetrahedral_centre_has_six_equal_ligand_distances() {
        let r = 1.09_f64;
        let text = format!(
            "C\nH 1 {r}\nH 1 {r} 2 109.4712206344\nH 1 {r} 2 109.4712206344 3 120.0\n\
             H 1 {r} 2 109.4712206344 3 -120.0\n"
        );
        let p = cartesian(&text, 0, 1);
        let expected = r * (8.0_f64 / 3.0).sqrt();
        for i in 1..5 {
            for j in 1..i {
                let d = p[i].sub(p[j]).norm();
                assert!(
                    (d - expected).abs() < 1e-11,
                    "H{i}-H{j} = {d}, want {expected}"
                );
            }
        }
    }

    /// The bond length and angle that went in must come back out, computed by a
    /// route that does not touch the placement code: three distances and the law
    /// of cosines. Measured error: 0 in both bond lengths, 1.4e-14 degrees in the
    /// recovered angle.
    #[test]
    fn bond_length_and_angle_are_recovered_by_the_law_of_cosines() {
        let p = cartesian("O\nH 1 0.9584\nH 1 0.9584 2 104.45\n", 0, 1);
        let (a, b) = (p[1].sub(p[0]).norm(), p[2].sub(p[0]).norm());
        let c = p[2].sub(p[1]).norm();
        assert!(
            (a - 0.9584).abs() < 1e-12 && (b - 0.9584).abs() < 1e-12,
            "{a} {b}"
        );
        let theta = ((a * a + b * b - c * c) / (2.0 * a * b))
            .acos()
            .to_degrees();
        assert!((theta - 104.45).abs() < 1e-11, "recovered angle {theta}");
    }

    /// Round trip through the writer, compared on the full distance matrix —
    /// which is invariant under the rigid motion that a z-matrix cannot carry,
    /// so this compares the *molecule*, not the frame. Measured maximum distance
    /// error: 1.9e-12 Angstrom over the 28 pairs of ethane; the tolerance sits a
    /// factor of five above it, because the writer's reference choice — and so
    /// the exact round-off — depends on the geometry.
    #[test]
    fn distance_matrix_survives_a_round_trip() {
        let start = parse(ETHANE, 0, 1).expect("ethane");
        let written = write(&start).expect("write");
        let back = parse(&written, 0, 1).expect("reparse");
        assert_eq!(back.len(), start.len());
        for i in 0..start.len() {
            for j in 0..i {
                let d0 = start.atoms[i].position.distance(&start.atoms[j].position);
                let d1 = back.atoms[i].position.distance(&back.atoms[j].position);
                assert!((d0 - d1).abs() < 1e-11, "pair {j}-{i}: {d0} vs {d1}");
            }
        }
    }

    /// The distance matrix cannot see a mirror image, so it cannot see a torsion
    /// sign error either. The signed volume can: it is invariant under rotation
    /// and translation and flips under reflection. Measured relative error in the
    /// volume for this geometry: 0, the round trip reproduces it bit for bit. The
    /// tolerance is 1e-10 rather than exact equality because which reference
    /// atoms the writer picks, and hence the round-off, depends on the
    /// geometry.
    #[test]
    fn chirality_survives_a_round_trip() {
        // Gauche ethane-like fragment: four atoms with a non-planar torsion, so
        // the signed volume is well clear of zero.
        let start = parse(
            "H\nC 1 1.09\nC 2 1.52 1 110.0\nF 3 1.40 2 110.0 1 57.0\n",
            0,
            1,
        )
        .expect("chiral fragment");
        let back = parse(&write(&start).expect("write"), 0, 1).expect("reparse");
        let volume = |m: &Molecule| {
            let p = |i: usize| {
                V3::new(
                    m.atoms[i].position.x,
                    m.atoms[i].position.y,
                    m.atoms[i].position.z,
                )
            };
            p(1).sub(p(0)).dot(p(2).sub(p(0)).cross(p(3).sub(p(0))))
        };
        let (v0, v1) = (volume(&start), volume(&back));
        assert!(v0.abs() > 0.1, "test geometry must be chiral, got {v0}");
        assert!(
            (v0 - v1).abs() / v0.abs() < 1e-10,
            "signed volume {v0} became {v1}: a mirror image would show as a sign flip"
        );
    }

    /// Dummy atoms carry the frame and then disappear. Here the dummy is the
    /// only thing that makes the torsion on the last line definable.
    #[test]
    fn dummy_atoms_are_dropped_from_the_molecule() {
        let mol = parse(
            "N\nX 1 1.0\nH 1 1.01 2 90.0\nH 1 1.01 2 90.0 3 120.0\n\
             H 1 1.01 2 90.0 3 -120.0\n",
            0,
            1,
        )
        .expect("ammonia via a dummy axis");
        assert_eq!(mol.len(), 4);
        assert_eq!(mol.formula(), "H3N");
    }

    #[test]
    fn variables_are_substituted_and_may_be_negated() {
        let with_variables = parse(
            "C\nH 1 r\nH 1 r 2 a\nH 1 r 2 a 3 d\nH 1 r 2 a 3 -d\n\n\
             r = 1.09\na = 109.4712206344\nd = 120.0\n",
            0,
            1,
        )
        .expect("variables");
        let literal = parse(
            "C\nH 1 1.09\nH 1 1.09 2 109.4712206344\nH 1 1.09 2 109.4712206344 3 120.0\n\
             H 1 1.09 2 109.4712206344 3 -120.0\n",
            0,
            1,
        )
        .expect("literal");
        for (a, b) in with_variables.atoms.iter().zip(&literal.atoms) {
            assert!(a.position.distance(&b.position) < 1e-14);
        }
    }

    #[test]
    fn undefined_variable_names_itself_and_its_line() {
        let err = parse("O\nH 1 rOH\n", 0, 1).expect_err("must fail");
        assert_eq!(err.code(), "INVALID_INPUT");
        let text = err.to_string();
        assert!(text.contains("line 2") && text.contains("rOH"), "{text}");
    }

    /// An unknown element must point at its line like every other failure; the
    /// element table itself reports no location.
    #[test]
    fn an_unknown_element_names_its_line() {
        let err = parse("O\nH 1 0.96\nQq 1 0.96 2 104.5\n", 0, 1).expect_err("must fail");
        assert_eq!(err.code(), "INVALID_INPUT");
        assert!(err.to_string().contains("line 3"), "{err}");
    }

    #[test]
    fn forward_reference_is_rejected() {
        let err = parse("O\nH 3 0.96\n", 0, 1).expect_err("must fail");
        assert_eq!(err.code(), "INVALID_INPUT");
        assert!(err.to_string().contains("not defined yet"), "{err}");
    }

    #[test]
    fn repeated_reference_is_rejected() {
        let err = parse("O\nH 1 0.96\nH 1 0.96 1 104.5\n", 0, 1).expect_err("must fail");
        assert!(err.to_string().contains("twice"), "{err}");
    }

    #[test]
    fn wrong_field_count_names_the_line() {
        let err = parse("O\nH 1 0.96\nH 1 0.96 2\n", 0, 1).expect_err("must fail");
        assert!(err.to_string().contains("line 3"), "{err}");
    }

    #[test]
    fn non_positive_bond_length_is_rejected() {
        let err = parse("O\nH 1 0.0\n", 0, 1).expect_err("must fail");
        assert!(err.to_string().contains("positive"), "{err}");
    }

    /// A torsion measured against three collinear atoms is not a small error, it
    /// is undefined — so it must fail rather than pick an arbitrary plane.
    #[test]
    fn collinear_torsion_references_are_refused() {
        let err = parse(
            "C\nO 1 1.16\nO 1 1.16 2 180.0\nH 3 1.0 1 90.0 2 90.0\n",
            0,
            1,
        )
        .expect_err("collinear reference triple must fail");
        assert_eq!(err.code(), "INVALID_INPUT");
        assert!(err.to_string().contains("collinear"), "{err}");
    }

    /// The writer's counterpart: a strictly linear molecule has no usable
    /// reference triple, and saying so is better than emitting a file that
    /// rebuilds a bent molecule.
    #[test]
    fn writing_a_linear_molecule_is_refused() {
        // Built Cartesian, because a plain z-matrix cannot express it either —
        // which is the point: `parse` refuses the collinear torsion reference
        // that writing this molecule would have to invent.
        let linear = Molecule::new(
            [0.0, 1.06, 2.26, 3.32]
                .iter()
                .zip(["H", "C", "C", "H"])
                .map(|(z, symbol)| Atom::new(symbol, Point::angstrom(0.0, 0.0, *z)))
                .collect::<Result<Vec<_>>>()
                .expect("acetylene atoms"),
            0,
            1,
        )
        .expect("acetylene");
        let err = write(&linear).expect_err("linear systems have no z-matrix");
        assert_eq!(err.code(), "UNSUPPORTED");
        assert!(err.to_string().contains("collinear"), "{err}");
    }

    #[test]
    fn duplicate_variable_definition_is_rejected() {
        let err = parse("O\nH 1 r\n\nr = 0.96\nr = 0.97\n", 0, 1).expect_err("must fail");
        assert!(err.to_string().contains("twice"), "{err}");
    }

    #[test]
    fn empty_input_is_rejected() {
        assert_eq!(
            parse("\n  \n", 0, 1).expect_err("must fail").code(),
            "INVALID_INPUT"
        );
    }

    #[test]
    fn a_lone_dummy_atom_is_not_a_molecule() {
        let err = parse("X\nX 1 1.0\n", 0, 1).expect_err("must fail");
        assert!(err.to_string().contains("only dummies"), "{err}");
    }

    const ETHANE: &str = "C\nC 1 1.5300\nH 1 1.0900 2 111.20\n\
        H 1 1.0900 2 111.20 3 120.00\nH 1 1.0900 2 111.20 3 -120.00\n\
        H 2 1.0900 1 111.20 3 60.00\nH 2 1.0900 1 111.20 3 180.00\n\
        H 2 1.0900 1 111.20 3 -60.00\n";
}

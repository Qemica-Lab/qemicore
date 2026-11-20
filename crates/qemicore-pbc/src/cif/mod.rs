//! Bounded, native CIF 1.1 structure import, with no external symmetry database.
//!
//! Reads conventional cell parameters and fractional H–Rn sites with explicit
//! plain element symbols. Expands listed affine symmetry operations, or accepts
//! an explicitly declared P1 block. This is not an archival CIF representation:
//! unconsumed tags and source measurement uncertainties are returned separately.
//! Quoted numbers, partial/unknown occupancy, disorder, Cartesian-only sites,
//! CIF 2.0, save frames and implicit non-P1 symmetry are refused.
//!
//! Syntax follows the [IUCr CIF 1.1 specification](https://www.iucr.org/what-we-do/digital-standards/cif/cif1/file-syntax).
//! Limits are 1 MiB source, 384 operations, 512 candidate sites and 8 million
//! operation/site-pair checks; exceeding a limit never returns a partial import.

mod affine;
mod number;
mod syntax;

use crate::{
    Crystal, Lattice, Site,
    crystal::admit,
    symmetry::{self, Operation},
};
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    hash::{ContentHash, content_hash},
    units::{Angle, Length},
};
use qemicore_mol::element;
use std::collections::BTreeSet;
use syntax::{Block, Column, Token};

/// A reported standard uncertainty, retained in the source tag's units.
/// These measurements are not propagated errors on symmetry-expanded positions.
#[derive(Debug, PartialEq)]
pub struct Uncertainty {
    /// Lowercase CIF tag: lengths in Angstrom, angles in degrees, sites fractional.
    pub tag: String,
    /// Zero-based source loop row; `None` for a scalar cell parameter.
    pub row: Option<usize>,
    /// Nominal source value.
    pub value: f64,
    /// Nonnegative standard uncertainty in the same units.
    pub standard_uncertainty: f64,
}

/// Structure-only import and its retained source provenance.
#[derive(Debug)]
pub struct Import {
    crystal: Crystal,
    block: String,
    source_hash: ContentHash,
    operations: Vec<Operation>,
    uncertainties: Vec<Uncertainty>,
    omitted_tags: Vec<String>,
    source_rows: Vec<usize>,
}
impl Import {
    /// Take ownership of the expanded crystal, explicitly discarding the report.
    /// Read/retain source provenance first when it is needed downstream.
    #[must_use]
    pub fn into_crystal(self) -> Crystal {
        self.crystal
    }
    /// Validated, symmetry-expanded structure; no charge, spin or Hamiltonian implied.
    #[must_use]
    pub fn crystal(&self) -> &Crystal {
        &self.crystal
    }
    /// Selected block name, without the `data_` prefix.
    #[must_use]
    pub fn block(&self) -> &str {
        &self.block
    }
    /// Hash of the complete original text, including unselected blocks/comments.
    #[must_use]
    pub fn source_hash(&self) -> ContentHash {
        self.source_hash
    }
    /// Validated affine group; not an international space-group type assignment.
    #[must_use]
    pub fn operations(&self) -> &[Operation] {
        &self.operations
    }
    /// Reported source uncertainties, not propagated covariance estimates.
    #[must_use]
    pub fn uncertainties(&self) -> &[Uncertainty] {
        &self.uncertainties
    }
    /// Sorted tags in the selected block not consumed as geometry/occupancy/symmetry.
    #[must_use]
    pub fn omitted_tags(&self) -> &[String] {
        &self.omitted_tags
    }
    /// Source asymmetric-site row for each expanded site, in stored site order.
    #[must_use]
    pub fn source_rows(&self) -> &[usize] {
        &self.source_rows
    }
}

/// Import a single-block CIF. Periodic flags and matching tolerance are explicit.
///
/// # Errors
/// Refuses ambiguous/malformed input, unrepresented physical features, incomplete
/// or inconsistent symmetry, overlapping source orbits and stated work limits.
/// Propagates cancellation and budget admission; output storage becomes caller-owned.
pub fn parse(ctx: &Ctx, text: &str, periodic: [bool; 3], tolerance: Length) -> Result<Import> {
    read(ctx, text, None, periodic, tolerance)
}

/// Select one block by case-insensitive name (without `data_`) from a CIF file.
/// Other blocks are syntax-checked but not interpreted as structures.
///
/// # Errors
/// Same as [`parse`], plus a missing selected block.
pub fn parse_block(
    ctx: &Ctx,
    text: &str,
    name: &str,
    periodic: [bool; 3],
    tolerance: Length,
) -> Result<Import> {
    read(ctx, text, Some(name), periodic, tolerance)
}

fn read(
    ctx: &Ctx,
    text: &str,
    name: Option<&str>,
    periodic: [bool; 3],
    tolerance: Length,
) -> Result<Import> {
    ctx.check_cancelled()?;
    if text.len() > 1_048_576 {
        return Err(unsupported("source exceeds the 1 MiB import limit"));
    }
    let _input_memory = admit(ctx, text.len(), 256)?;
    let blocks = syntax::blocks(ctx, text)?;
    let selected = if let Some(name) = name {
        blocks
            .into_iter()
            .find(|b| b.name.eq_ignore_ascii_case(name))
            .ok_or_else(|| at(1, "selected data block not found"))?
    } else {
        if blocks.len() != 1 {
            return Err(at(
                1,
                "expected exactly one data block; select a block explicitly",
            ));
        }
        blocks
            .into_iter()
            .next()
            .ok_or_else(|| at(1, "missing data block"))?
    };
    let mut reader = Reader {
        block: selected,
        used: BTreeSet::new(),
        uncertainties: Vec::new(),
    };
    reader.refuse_unrepresented()?;
    let mut cell = [0.; 6];
    for (i, tag) in CELL.iter().enumerate() {
        cell[i] = reader.scalar_number(tag)?;
    }
    let lattice = Lattice::from_parameters(
        [cell[0], cell[1], cell[2]].map(Length::angstrom),
        [cell[3], cell[4], cell[5]].map(Angle::degrees),
    )?;
    let sites = reader.sites(ctx)?;
    let source = Crystal::new(ctx, lattice, periodic, sites)?;
    symmetry::validate_group(ctx, &source, &[], tolerance)?; // validates tolerance before orbit matching
    let operations = reader.operations(ctx, periodic)?;
    let (crystal, source_rows) = expand(ctx, &source, &operations, tolerance)?;
    let operations = symmetry::validate_group(ctx, &crystal, &operations, tolerance)?.operations;
    ctx.check_cancelled()?;
    let source_hash = content_hash(&text, "cif-source/0.1")?;
    ctx.check_cancelled()?;
    Ok(Import {
        crystal,
        block: reader.block.name.to_owned(),
        source_hash,
        operations,
        uncertainties: reader.uncertainties,
        source_rows,
        omitted_tags: reader
            .block
            .items
            .into_keys()
            .filter(|k| !reader.used.contains(k))
            .collect(),
    })
}

const CELL: [&str; 6] = [
    "_cell_length_a",
    "_cell_length_b",
    "_cell_length_c",
    "_cell_angle_alpha",
    "_cell_angle_beta",
    "_cell_angle_gamma",
];
const SITE: [&str; 4] = [
    "_atom_site_type_symbol",
    "_atom_site_fract_x",
    "_atom_site_fract_y",
    "_atom_site_fract_z",
];
const OPS: [&str; 2] = [
    "_space_group_symop_operation_xyz",
    "_symmetry_equiv_pos_as_xyz",
];
const NUMBERS: [&str; 2] = ["_space_group_it_number", "_symmetry_int_tables_number"];
const NAMES: [&str; 3] = [
    "_space_group_name_h-m_alt",
    "_symmetry_space_group_name_h-m",
    "_space_group_name_hall",
];

struct Reader<'a> {
    block: Block<'a>,
    used: BTreeSet<String>,
    uncertainties: Vec<Uncertainty>,
}
impl<'a> Reader<'a> {
    fn column(&mut self, tag: &str) -> Result<&Column<'a>> {
        self.used.insert(tag.to_owned());
        self.block
            .items
            .get(tag)
            .ok_or_else(|| at(1, &format!("missing required tag {tag}")))
    }
    fn scalar(&mut self, tag: &str) -> Result<Token<'a>> {
        let col = self.column(tag)?;
        if col.values.len() != 1 {
            return Err(at(
                col.values[0].line,
                "expected a single cell or symmetry declaration",
            ));
        }
        Ok(col.values[0])
    }
    fn value(&mut self, tag: &str, row: Option<usize>, t: Token<'_>) -> Result<f64> {
        let (value, su) = number::number(t)?;
        if let Some(standard_uncertainty) = su {
            self.uncertainties.push(Uncertainty {
                tag: tag.to_owned(),
                row,
                value,
                standard_uncertainty,
            });
        }
        Ok(value)
    }
    fn scalar_number(&mut self, tag: &str) -> Result<f64> {
        let token = self.scalar(tag)?;
        self.value(tag, None, token)
    }
    fn refuse_unrepresented(&self) -> Result<()> {
        for tag in self.block.items.keys() {
            let supported_site = SITE.contains(&tag.as_str())
                || [
                    "_atom_site_occupancy",
                    "_atom_site_label",
                    "_atom_site_u_iso_or_equiv",
                    "_atom_site_b_iso_or_equiv",
                    "_atom_site_adp_type",
                ]
                .contains(&tag.as_str())
                || tag.starts_with("_atom_site_aniso_");
            // The first two tests already refuse the disorder, calc_flag, Cartesian,
            // moment and modulation site families; none is a supported site tag.
            if (tag.starts_with("_atom_site_") && !supported_site)
                || tag.starts_with("_atom_sites_")
                || tag.starts_with("_cell_wave_vector")
                || tag.starts_with("_space_group_magn")
                || tag.starts_with("_symmetry_ssg")
                || tag.starts_with("_space_group_symop_magn")
                || tag.starts_with("_cell_modulation")
                || tag.starts_with("_space_group_ssg")
            {
                return Err(unsupported(&format!(
                    "unrepresented structural field {tag}"
                )));
            }
        }
        Ok(())
    }
    fn sites(&mut self, ctx: &Ctx) -> Result<Vec<Site>> {
        let first = self.column(SITE[0])?;
        let (count, group) = (first.values.len(), first.group);
        if count > 512 {
            return Err(unsupported("at most 512 source sites are supported"));
        }
        let mut tags = SITE.to_vec();
        if self.block.items.contains_key("_atom_site_occupancy") {
            tags.push("_atom_site_occupancy");
        }
        for tag in &tags {
            let col = self.column(tag)?;
            if col.group != group || col.values.len() != count {
                return Err(at(
                    1,
                    "site columns must belong to the same loop (or single-site scalar records)",
                ));
            }
        }
        let mut sites = Vec::with_capacity(count);
        for row in 0..count {
            ctx.check_cancelled()?;
            let t = self.block.items[SITE[0]].values[row];
            let z=element::atomic_number(t.text).map_err(|_|unsupported("explicit plain H–Rn type symbols are required; decorated/ionic types need caller conversion"))?;
            let mut fractional = [0.; 3];
            for axis in 0..3 {
                let tag = SITE[axis + 1];
                let token = self.block.items[tag].values[row];
                fractional[axis] = self.value(tag, Some(row), token)?;
            }
            if let Some(col) = self.block.items.get("_atom_site_occupancy") {
                let (value, su) = number::number(col.values[row])?;
                // Exact occupancy is a representation constraint, not a noisy fit.
                if value.to_bits() != 1_f64.to_bits() || su.is_some_and(|s| s != 0.) {
                    return Err(unsupported("only exact full occupancy is represented"));
                }
            }
            sites.push(Site { z, fractional });
        }
        Ok(sites)
    }
    fn operations(&mut self, ctx: &Ctx, periodic: [bool; 3]) -> Result<Vec<Operation>> {
        let mut sets = Vec::new();
        for tag in OPS {
            if !self.block.items.contains_key(tag) {
                continue;
            }
            let col = self.column(tag)?;
            if col.values.len() > 384 {
                return Err(unsupported(
                    "at most 384 listed symmetry operations are supported",
                ));
            }
            let mut ops = Vec::new();
            for t in &col.values {
                ctx.check_cancelled()?;
                let mut op = affine::operation(*t)?;
                op.translation = Lattice::wrap(op.translation, periodic)?;
                if !ops.iter().any(|old| symmetry::same(*old, op, periodic)) {
                    ops.push(op);
                }
            }
            sets.push(ops);
        }
        if sets.len() == 2
            && (sets[0].len() != sets[1].len()
                || sets[0]
                    .iter()
                    .any(|a| !sets[1].iter().any(|b| symmetry::same(*a, *b, periodic))))
        {
            return Err(at(
                1,
                "conflicting modern and legacy symmetry operation lists",
            ));
        }
        if let Some(ops) = sets.into_iter().next() {
            return Ok(ops);
        }
        let mut declared = false;
        for tag in NUMBERS {
            if self.block.items.contains_key(tag) {
                let token = self.scalar(tag)?;
                if number::number(token)? != (1., None) {
                    return Err(unsupported("non-P1 symmetry requires explicit operations"));
                }
                declared = true;
            }
        }
        for tag in NAMES {
            if self.block.items.contains_key(tag) {
                let token = self.scalar(tag)?;
                let name: String = token
                    .text
                    .chars()
                    .filter(|c| !c.is_ascii_whitespace())
                    .collect();
                if !name.eq_ignore_ascii_case("P1") {
                    return Err(unsupported("non-P1 symmetry requires explicit operations"));
                }
                declared = true;
            }
        }
        if !declared {
            return Err(unsupported(
                "list symmetry operations or explicitly declare P1; no symmetry database lookup is performed",
            ));
        }
        Ok(vec![Operation::IDENTITY])
    }
}

fn expand(
    ctx: &Ctx,
    source: &Crystal,
    ops: &[Operation],
    tol: Length,
) -> Result<(Crystal, Vec<usize>)> {
    let count = source.sites().len() * ops.len(); // both factors already bounded
    if count > 512 || count * count * ops.len() > 8_000_000 {
        return Err(unsupported(
            "symmetry expansion exceeds 512 candidates or 8 million operation/site-pair checks",
        ));
    }
    let _memory = admit(ctx, count, 256)?;
    for op in ops {
        symmetry::validate_rotation(source, op.rotation)?;
    }
    let mut sites: Vec<Site> = Vec::new();
    let mut rows = Vec::new();
    for (row, site) in source.sites().iter().enumerate() {
        for op in ops {
            ctx.check_cancelled()?;
            let fractional = std::array::from_fn(|i| {
                let w = op.rotation[i];
                ((f64::from(w[0]) * site.fractional[0] + f64::from(w[1]) * site.fractional[1])
                    + f64::from(w[2]) * site.fractional[2])
                    + op.translation[i]
            });
            let fractional = Lattice::wrap(fractional, source.periodic())?;
            let mut duplicate = false;
            for (index, old) in sites.iter().enumerate() {
                ctx.check_cancelled()?;
                let delta = std::array::from_fn(|i| {
                    let d = fractional[i] - old.fractional[i];
                    if source.periodic()[i] {
                        d - d.round()
                    } else {
                        d
                    }
                });
                let p = source.lattice().cartesian(delta)?;
                if p.x.hypot(p.y).hypot(p.z) <= tol.as_bohr() {
                    if rows[index] != row {
                        return Err(at(
                            1,
                            "distinct source-site symmetry orbits overlap; disorder or redundant full-cell input is not represented",
                        ));
                    }
                    duplicate = true;
                    break;
                }
            }
            if !duplicate {
                sites.push(Site {
                    z: site.z,
                    fractional,
                });
                rows.push(row);
            }
        }
    }
    Ok((
        Crystal::new(ctx, *source.lattice(), source.periodic(), sites)?,
        rows,
    ))
}
fn at(line: usize, message: &str) -> QError {
    crate::lattice::invalid(&format!("cell.cif:line {line}"), message)
}
fn unsupported(message: &str) -> QError {
    QError::Unsupported {
        what: format!("CIF: {message}"),
        hint: None,
    }
}

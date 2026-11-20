//! `vasprun.xml`: what a VASP run says about its final structure, its
//! k-points and bands, and its last ionic step.
//!
//! # Where the layout comes from
//!
//! `vasprun.xml` has no published schema. What is documented is the VASP
//! Wiki (`https://vasp.at/wiki/`), whose wikitext was read on 2026-10-14.
//! No file written by VASP was read; the fixtures of the tests were typed by
//! hand from the pages below. Each path this reader follows is listed with
//! the page and section that shows it, and — separately — the paths and
//! units no page shows, which rest on how the format is generally described
//! and were **not verified against documentation**.
//!
//! ## Verified
//!
//! | what is read | page, section |
//! |--------------|---------------|
//! | root `<modeling>`; the primitives `<i name type>`, `<v>`, `<varray name>` of `<v>` rows, `<array>` with `<dimension>`, `<field>` and rows inside `<set>` | "vasprun.xml", "File format" |
//! | `atominfo`: `<atoms>`, `<types>`, `array[name=atoms]` (fields `element`, `atomtype`, rows `<rc><c>`), `array[name=atomtypes]` (fields `atomspertype`, `element`, `mass` in u, `valence`, `pseudopotential`) | "vasprun.xml", "Atom info" |
//! | `structure[name=finalpos]`: `crystal/varray[name=basis]` in Å, `varray[name=positions]` in fractional (direct) coordinates | "vasprun.xml", "Initial structure", "Final structure" |
//! | `kpoints/varray[name=kpointlist]` ("coordinates in reciprocal space"), `kpoints/varray[name=weights]` ("normalized to sum to 1") | "vasprun.xml", "k points" |
//! | `<parameters>` is "a complete record of all effective INCAR parameters", in nested `<separator>` groups; `<incar>` writes a tag as `<i type="…" name="TAG">value</i>` | "vasprun.xml", "Parameters", "INCAR" |
//! | an ionic step as blocks directly under `<modeling>`: an unnamed `<structure>`, `varray[name=forces]` in eV/Å, `varray[name=stress]` "in kB", `<energy>` with `e_fr_energy`, `e_wo_entrp`, `e_0_energy` (and `kinetic`, `lattice kinetic`, `total` for molecular dynamics) in eV | "vasprun.xml", "Ionic steps" |
//! | a single-point run writes one `<calculation>` block, which holds `<eigenvalues>` and the density of states | "vasprun.xml", "Electronic-structure calculation block" |
//! | nested `<set comment="…">` blocks, the highest `<dimension dim>` outermost, rows as `<r>` | "LORBIT", "Partial density of states (pDOS)" |
//! | a line holding `efermi` carries the Fermi energy | "Fcc Si DOS" (its `awk` one-liner) |
//! | `ISPIN` is 1 or 2 and is ignored in a noncollinear run; `NBANDS` is the number of orbitals; `NELECT` the number of electrons | "ISPIN", "NBANDS", "NELECT" |
//!
//! ## Not verified against documentation
//!
//! - **`<calculation>` as the home of a step.** The wiki says a run with
//!   ionic motion writes its steps as flat blocks under `<modeling>` with
//!   "no enclosing `<calculation>` element", and names only eigenvalues and
//!   densities of states as contents of `<calculation>`. Files are
//!   generally described otherwise: one `<calculation>` per ionic step,
//!   holding that step's `<structure>`, forces, stress and `<energy>` as
//!   direct children. Both layouts are read (see "Ionic steps" below); the
//!   second is not the documented one.
//! - **The inside of `<eigenvalues>`**: one `<array>` with dimensions
//!   `band`, `kpoint`, `spin`, fields `eigene` and `occ`, and sets labelled
//!   `spin N` and `kpoint N`. No page shows it. The reader therefore
//!   requires the file to declare exactly those dimensions and fields and
//!   refuses any other declaration, so an array laid out differently is
//!   never read as this one.
//! - **Units of the eigenvalues and the Fermi energy.** Electronvolt is
//!   VASP's energy unit throughout; no page states it for these elements.
//! - **The path `dos/i[name=efermi]`** for the Fermi energy.
//! - **The scale of the occupations.** Whether a filled band of a run
//!   without spin polarisation reads 1 or 2 is stated nowhere that was
//!   read. Occupations are kept as written and never rescaled or summed.
//! - **How `<parameters>` writes a tag.** The wiki shows the items of
//!   `<incar>` and none of `<parameters>`; the reader looks in
//!   `<parameters>`, at any depth of its separators, for `<i name="TAG">`
//!   as `<incar>` writes one. A tag not found is `None` in the record and
//!   is cross-checked against nothing, so if the inference is wrong the
//!   record says less, not something false.
//! - **How a logical is written.** `LNONCOLLINEAR` is read as `T` or `F`;
//!   anything else in it is refused.
//! - **What the k-point coordinates are fractions of.** The wiki says
//!   "coordinates in reciprocal space" and no more; the field carries no
//!   unit in its name.
//! - **`kB`.** The wiki gives the stress "in kB", which VASP documentation
//!   uses for kilobar (the "PREC" page speaks of a stress tensor converged
//!   "within a few kBar"); no page read equates the two in so many words,
//!   so the field is named for the label the wiki uses.
//!
//! # Conventions
//!
//! **Units are the file's**: Å, eV, eV/Å, kB, atomic mass units. Nothing is
//! converted. **Elements are the file's symbols**, trimmed of padding.
//!
//! **No energy is "the" energy.** A step's `<energy>` block is kept whole,
//! every named value under the name the file gives it. The wiki describes
//! `e_fr_energy` as the free energy, `e_wo_entrp` as the energy without
//! entropy and `e_0_energy` as the energy extrapolated to zero smearing;
//! which of them a caller wants depends on the smearing, and the reader
//! does not choose. Names are kept and never matched, so a file that spells
//! one of them differently from the wiki is read all the same.
//!
//! **Ionic steps.** Steps are counted in whichever layout the file uses —
//! `<calculation>` blocks, or unnamed `<structure>` blocks under
//! `<modeling>` — and the **last** is read. A file that has both is refused,
//! because nothing says which is last. In the flat layout a step is its
//! `<structure>` and the blocks that follow it up to the next unnamed
//! `<structure>`. Within a step each block may appear once. The forces,
//! stress and energies
//! belong to the step's own structure, which is returned beside them;
//! [`Vasprun::final_structure`] is the `finalpos` block and is not assumed
//! to be the same geometry.
//!
//! **Spin.** The number of spin channels is the number of spin sets the
//! eigenvalue array holds, one or two. Where `<parameters>` gives `ISPIN`
//! the two must agree, unless `LNONCOLLINEAR` is `T`, when one set is
//! required: the bands of a noncollinear run are spinors, and the record
//! says so in [`Parameters::noncollinear`] rather than leaving a caller to
//! read spinor bands as doubly occupied ones. Where `<parameters>` does not
//! give `LNONCOLLINEAR` that field is `None` and the caller does not know.
//!
//! **Numbers.** A number is a finite decimal with an `E` or Fortran `D`
//! exponent. A Fortran field too narrow for its value is printed as
//! asterisks; that is not a number, and the file is refused at that line.
//!
//! # What is passed over
//!
//! `<generator>`, `<incar>`, `<primitive_cell>`, the k-point generation
//! scheme, every parameter but the four named, `structure[name=initialpos]`,
//! the cell volume and reciprocal basis, every other `<varray>` of a
//! structure (the velocities of a molecular-dynamics run among them), the
//! electronic steps (`<scstep>`), timings, the density of states and its
//! projections, dielectric functions, and every ionic step before the
//! last. None of them changes what the fields read here mean.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;

use crate::materials::xml::{self, Element};
use crate::text::{excerpt, fortran_decimal};

const FORMAT: &str = "vasprun";

/// Most named values one `<energy>` block may hold.
///
/// The wiki lists six. Names are checked for repeats against one another,
/// and the ceiling keeps that check small on a block written to make it
/// large.
pub const MAX_ENERGY_TERMS: usize = 64;

/// One atomic species, a row of `atominfo`'s `atomtypes` table.
#[derive(Debug, Clone, PartialEq)]
pub struct Species {
    /// The element symbol as the file writes it, trimmed.
    pub element: String,
    /// Number of atoms of this species (`atomspertype`).
    pub atoms: usize,
    /// Atomic mass, in unified atomic mass units.
    pub mass_u: f64,
    /// Number of valence electrons of the potential (`valence`).
    pub valence_electrons: f64,
    /// The label of the potential (`pseudopotential`), trimmed.
    pub pseudopotential: String,
}

/// One atom, a row of `atominfo`'s `atoms` table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Atom {
    /// The element symbol as the file writes it, trimmed.
    pub element: String,
    /// Index into [`Vasprun::species`], counted from zero (the file counts
    /// from one).
    pub species: usize,
}

/// A `<structure>` block: a cell and the atoms in it.
#[derive(Debug, Clone, PartialEq)]
pub struct Structure {
    /// The three lattice vectors, one per row, in ångström.
    pub lattice_angstrom: [[f64; 3]; 3],
    /// One position per atom, in fractional (direct) coordinates.
    pub positions_fractional: Vec<[f64; 3]>,
}

/// The parameters of `<parameters>` that say how the bands are laid out.
#[derive(Debug, Clone, PartialEq)]
pub struct Parameters {
    /// `ISPIN`: 1 without spin polarisation, 2 with.
    pub ispin: Option<u8>,
    /// `LNONCOLLINEAR`. When true the bands are spinors and `ISPIN` is
    /// ignored by the program.
    pub noncollinear: Option<bool>,
    /// `NBANDS`.
    pub nbands: Option<usize>,
    /// `NELECT`.
    pub nelect: Option<f64>,
}

/// One named value of an `<energy>` block.
#[derive(Debug, Clone, PartialEq)]
pub struct Energy {
    /// The name the file gives it (`e_fr_energy`, `e_0_energy`, …).
    pub name: String,
    /// The value, in electronvolt.
    pub value_ev: f64,
}

/// The band energies and occupations of one `<eigenvalues>` block.
#[derive(Debug, Clone, PartialEq)]
pub struct Eigenvalues {
    /// Number of spin channels: 1 or 2.
    pub spins: usize,
    /// Number of k-points.
    pub kpoints: usize,
    /// Number of bands at every k-point of every spin channel.
    pub bands: usize,
    /// Band energies in electronvolt, spin outermost and band innermost:
    /// the value for `(spin, kpoint, band)` is at
    /// `(spin * kpoints + kpoint) * bands + band`.
    pub energies_ev: Vec<f64>,
    /// Occupations in the same order, as the file writes them.
    pub occupations: Vec<f64>,
}

impl Eigenvalues {
    /// The energy in electronvolt and the occupation of one band, indices
    /// counted from zero; `None` outside the array.
    pub fn band(&self, spin: usize, kpoint: usize, band: usize) -> Option<(f64, f64)> {
        if spin >= self.spins || kpoint >= self.kpoints || band >= self.bands {
            return None;
        }
        let at = spin
            .checked_mul(self.kpoints)?
            .checked_add(kpoint)?
            .checked_mul(self.bands)?
            .checked_add(band)?;
        Some((*self.energies_ev.get(at)?, *self.occupations.get(at)?))
    }
}

/// The last ionic step of a run.
#[derive(Debug, Clone, PartialEq)]
pub struct IonicStep {
    /// The structure the step was computed at.
    pub structure: Option<Structure>,
    /// The force on each atom, in eV/Å.
    pub forces_ev_per_angstrom: Option<Vec<[f64; 3]>>,
    /// The stress tensor, one row per line of the file, in the unit the
    /// VASP Wiki labels kB (kilobar; see the module documentation).
    pub stress_kb: Option<[[f64; 3]; 3]>,
    /// Every named value of the step's `<energy>` block, in file order;
    /// empty when the step has no such block.
    pub energies_ev: Vec<Energy>,
    /// The band energies and occupations.
    pub eigenvalues: Option<Eigenvalues>,
    /// The Fermi energy, in electronvolt.
    pub fermi_energy_ev: Option<f64>,
}

/// What a `vasprun.xml` says about the run it records.
#[derive(Debug, Clone, PartialEq)]
pub struct Vasprun {
    /// The species, in the order of the `atomtypes` table.
    pub species: Vec<Species>,
    /// The atoms, in the order of the `atoms` table, which is the order of
    /// every per-atom array below.
    pub atoms: Vec<Atom>,
    /// The `finalpos` structure.
    pub final_structure: Structure,
    /// The k-points, "coordinates in reciprocal space" as the file gives
    /// them.
    pub kpoints: Vec<[f64; 3]>,
    /// One integration weight per k-point.
    pub kpoint_weights: Vec<f64>,
    /// The parameters that say how the bands are laid out.
    pub parameters: Parameters,
    /// Number of ionic steps the file records.
    pub ionic_steps: usize,
    /// The last of them; `None` when the file records none.
    pub final_step: Option<IonicStep>,
}

/// The child `<element name="label">` of `parent`, at most one.
fn labelled<'d, 'a>(
    parent: Element<'d, 'a>,
    element: &str,
    label: &str,
) -> Result<Option<Element<'d, 'a>>> {
    let mut found = None;
    for child in parent.named(element) {
        if child.attribute("name").map(str::trim) == Some(label) {
            if found.is_some() {
                return Err(child.invalid(format!(
                    "a second `<{element} name=\"{label}\">` in `<{}>`",
                    parent.name()
                )));
            }
            found = Some(child);
        }
    }
    Ok(found)
}

fn required_labelled<'d, 'a>(
    parent: Element<'d, 'a>,
    element: &str,
    label: &str,
) -> Result<Element<'d, 'a>> {
    labelled(parent, element, label)?.ok_or_else(|| {
        parent.invalid(format!(
            "`<{}>` holds no `<{element} name=\"{label}\">`",
            parent.name()
        ))
    })
}

/// The character data of `element` as a count: digits and nothing else.
fn count(element: Element<'_, '_>) -> Result<usize> {
    let text = element.text().trim();
    let digits = !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
    digits
        .then(|| text.parse::<usize>().ok())
        .flatten()
        .ok_or_else(|| {
            element.invalid(format!(
                "`{}` in `<{}>` is not a count",
                excerpt(text, 32),
                element.name()
            ))
        })
}

/// The one number an element holds.
fn scalar(element: Element<'_, '_>) -> Result<f64> {
    let [value] = xml::fixed::<1>(element, fortran_decimal)?;
    Ok(value)
}

/// The `<v>` rows of a `<varray>`, `N` numbers each.
fn rows<const N: usize>(ctx: &Ctx, varray: Element<'_, '_>) -> Result<Vec<[f64; N]>> {
    let expected = varray.children().count();
    xml::admit_rows(ctx, expected, size_of::<[f64; N]>())?;
    let mut rows = Vec::with_capacity(expected);
    for (index, row) in varray.children().enumerate() {
        xml::poll(ctx, index)?;
        if row.name() != "v" {
            return Err(row.invalid(format!(
                "`<{}>` in a `<varray>`, where only `<v>` rows are read",
                row.name()
            )));
        }
        rows.push(xml::fixed::<N>(row, fortran_decimal)?);
    }
    Ok(rows)
}

/// Three rows of three numbers: a lattice or a stress tensor.
fn three_by_three(ctx: &Ctx, varray: Element<'_, '_>, what: &str) -> Result<[[f64; 3]; 3]> {
    <[[f64; 3]; 3]>::try_from(rows::<3>(ctx, varray)?).map_err(|rows| {
        varray.invalid(format!(
            "{what} holds {} rows where 3 are expected",
            rows.len()
        ))
    })
}

fn structure(ctx: &Ctx, block: Element<'_, '_>, atoms: usize) -> Result<Structure> {
    let crystal = block.required("crystal")?;
    let basis = required_labelled(crystal, "varray", "basis")?;
    let lattice_angstrom = three_by_three(ctx, basis, "the basis")?;
    let positions = required_labelled(block, "varray", "positions")?;
    let positions_fractional = rows::<3>(ctx, positions)?;
    if positions_fractional.len() != atoms {
        return Err(positions.invalid(format!(
            "{} positions for the {atoms} atoms of `<atominfo>`",
            positions_fractional.len()
        )));
    }
    Ok(Structure {
        lattice_angstrom,
        positions_fractional,
    })
}

/// Check that an `<array>` declares exactly `dimensions` and `fields`, and
/// return its one outer `<set>`.
///
/// The declaration is what says how the rows are to be read, so an array
/// that declares anything else is refused: it is not the table expected.
fn table<'d, 'a>(
    array: Element<'d, 'a>,
    dimensions: &[&str],
    fields: &[&str],
) -> Result<Element<'d, 'a>> {
    let (mut dimension, mut field) = (0usize, 0usize);
    for child in array.children() {
        match child.name() {
            "dimension" => {
                let number = dimension + 1;
                let expected = dimensions.get(dimension).copied();
                let declared = child.text().trim();
                let numbered = child
                    .attribute("dim")
                    .is_some_and(|dim| dim.trim().parse::<usize>() == Ok(number));
                if expected != Some(declared) || !numbered {
                    return Err(child.invalid(format!(
                        "dimension `{}` (dim {:?}) where dimension {number} of this array is \
                         read as `{}`",
                        excerpt(declared, 32),
                        child.attribute("dim").unwrap_or(""),
                        expected.unwrap_or("nothing: the array has fewer dimensions")
                    )));
                }
                dimension = number;
            }
            "field" => {
                let expected = fields.get(field).copied();
                let declared = child.text().trim();
                if expected != Some(declared) {
                    return Err(child.invalid(format!(
                        "field `{}` where field {} of this array is read as `{}`",
                        excerpt(declared, 32),
                        field + 1,
                        expected.unwrap_or("nothing: the array has fewer fields")
                    )));
                }
                field += 1;
            }
            "set" => {}
            other => {
                return Err(child.invalid(format!(
                    "`<{other}>` in an `<array>`, where `<dimension>`, `<field>` and `<set>` \
                     are read"
                )));
            }
        }
    }
    if dimension != dimensions.len() || field != fields.len() {
        return Err(array.invalid(format!(
            "the array declares {dimension} dimensions and {field} fields where {} and {} are \
             expected ({} / {})",
            dimensions.len(),
            fields.len(),
            dimensions.join(", "),
            fields.join(", ")
        )));
    }
    array.required("set")
}

/// The `<c>` cells of one `<rc>` row.
fn cells<'d, 'a, const N: usize>(row: Element<'d, 'a>) -> Result<[Element<'d, 'a>; N]> {
    if row.name() != "rc" {
        return Err(row.invalid(format!(
            "`<{}>` where an `<rc>` row is expected",
            row.name()
        )));
    }
    let mut cells = Vec::with_capacity(N);
    for cell in row.children() {
        if cell.name() != "c" || cells.len() >= N {
            return Err(cell.invalid(format!(
                "an `<rc>` row of this table holds {N} `<c>` cells and nothing else"
            )));
        }
        cells.push(cell);
    }
    <[Element<'d, 'a>; N]>::try_from(cells).map_err(|cells| {
        row.invalid(format!(
            "an `<rc>` row with {} cells where {N} are expected",
            cells.len()
        ))
    })
}

/// A trimmed, non-empty element symbol.
fn symbol(cell: Element<'_, '_>) -> Result<String> {
    let text = cell.text().trim();
    if text.is_empty() {
        return Err(cell.invalid("an empty element symbol"));
    }
    Ok(text.to_owned())
}

fn atominfo(ctx: &Ctx, block: Element<'_, '_>) -> Result<(Vec<Species>, Vec<Atom>)> {
    let atoms_declared = count(block.required("atoms")?)?;
    let types_declared = count(block.required("types")?)?;

    let types_array = required_labelled(block, "array", "atomtypes")?;
    let types_set = table(
        types_array,
        &["type"],
        &[
            "atomspertype",
            "element",
            "mass",
            "valence",
            "pseudopotential",
        ],
    )?;
    let mut species = Vec::new();
    for (index, row) in types_set.children().enumerate() {
        xml::poll(ctx, index)?;
        let [atoms, element, mass, valence, pseudopotential] = cells::<5>(row)?;
        species.push(Species {
            element: symbol(element)?,
            atoms: count(atoms)?,
            mass_u: scalar(mass)?,
            valence_electrons: scalar(valence)?,
            pseudopotential: pseudopotential.text().trim().to_owned(),
        });
    }
    if species.len() != types_declared {
        return Err(types_array.invalid(format!(
            "{} rows in the `atomtypes` table for the {types_declared} of `<types>`",
            species.len()
        )));
    }

    let atoms_array = required_labelled(block, "array", "atoms")?;
    let atoms_set = table(atoms_array, &["ion"], &["element", "atomtype"])?;
    let mut atoms = Vec::new();
    let mut per_species = vec![0usize; species.len()];
    for (index, row) in atoms_set.children().enumerate() {
        xml::poll(ctx, index)?;
        let [element, atomtype] = cells::<2>(row)?;
        let element = symbol(element)?;
        let number = count(atomtype)?;
        let located = number
            .checked_sub(1)
            .and_then(|at| Some((at, species.get(at)?, per_species.get_mut(at)?)));
        let Some((at, kind, seen)) = located else {
            return Err(atomtype.invalid(format!(
                "atom type {number} where the `atomtypes` table has {} rows",
                species.len()
            )));
        };
        if kind.element != element {
            return Err(row.invalid(format!(
                "an atom `{element}` of type {number}, which the `atomtypes` table calls `{}`",
                kind.element
            )));
        }
        *seen += 1;
        atoms.push(Atom {
            element,
            species: at,
        });
    }
    if atoms.len() != atoms_declared {
        return Err(atoms_array.invalid(format!(
            "{} rows in the `atoms` table for the {atoms_declared} of `<atoms>`",
            atoms.len()
        )));
    }
    for (kind, seen) in species.iter().zip(&per_species) {
        if kind.atoms != *seen {
            return Err(atoms_array.invalid(format!(
                "{seen} atoms of `{}` in the `atoms` table where `atomspertype` says {}",
                kind.element, kind.atoms
            )));
        }
    }
    Ok((species, atoms))
}

/// The four tags read from `<parameters>`, wherever its separators put them.
fn parameters(ctx: &Ctx, root: Element<'_, '_>) -> Result<Parameters> {
    const TAGS: [&str; 4] = ["ISPIN", "LNONCOLLINEAR", "NBANDS", "NELECT"];
    let mut found: [Option<Element<'_, '_>>; 4] = [None; 4];
    if let Some(block) = root.optional("parameters")? {
        let mut pending = vec![block];
        let mut visited = 0usize;
        while let Some(element) = pending.pop() {
            xml::poll(ctx, visited)?;
            visited = visited.wrapping_add(1);
            let slot = element
                .attribute("name")
                .filter(|_| element.name() == "i")
                .and_then(|label| TAGS.iter().position(|tag| *tag == label.trim()))
                .and_then(|at| found.get_mut(at));
            if let Some(slot) = slot {
                if slot.is_some() {
                    return Err(element.invalid(format!(
                        "`{}` appears twice in `<parameters>`",
                        element.attribute("name").unwrap_or("").trim()
                    )));
                }
                *slot = Some(element);
            }
            // Children go on the stack reversed, so that elements are met
            // in document order and "twice" blames the second.
            let from = pending.len();
            pending.extend(element.children());
            if let Some(children) = pending.get_mut(from..) {
                children.reverse();
            }
        }
    }
    let [ispin, noncollinear, nbands, nelect] = found;
    let ispin = match ispin {
        Some(element) => match element.text().trim() {
            "1" => Some(1),
            "2" => Some(2),
            other => {
                return Err(element.invalid(format!(
                    "`ISPIN` is `{}`, neither 1 nor 2",
                    excerpt(other, 32)
                )));
            }
        },
        None => None,
    };
    let noncollinear = match noncollinear {
        Some(element) => match element.text().trim() {
            "T" => Some(true),
            "F" => Some(false),
            other => {
                return Err(element.invalid(format!(
                    "`LNONCOLLINEAR` is `{}`, neither `T` nor `F`",
                    excerpt(other, 32)
                )));
            }
        },
        None => None,
    };
    Ok(Parameters {
        ispin,
        noncollinear,
        nbands: nbands.map(count).transpose()?,
        nelect: nelect.map(scalar).transpose()?,
    })
}

/// Every named value of an `<energy>` block.
fn energies(block: Element<'_, '_>) -> Result<Vec<Energy>> {
    let mut energies: Vec<Energy> = Vec::new();
    for child in block.children() {
        if child.name() != "i" {
            return Err(child.invalid(format!(
                "`<{}>` in `<energy>`, where only named `<i>` values are read",
                child.name()
            )));
        }
        let name = child.attribute("name").map_or("", str::trim);
        if name.is_empty() {
            return Err(child.invalid("an `<i>` without a name in `<energy>`"));
        }
        if energies.iter().any(|energy| energy.name == name) {
            return Err(child.invalid(format!("`{name}` appears twice in one `<energy>`")));
        }
        if energies.len() >= MAX_ENERGY_TERMS {
            return Err(child.unsupported(
                &format!("an `<energy>` block of more than {MAX_ENERGY_TERMS} values"),
                "",
            ));
        }
        energies.push(Energy {
            name: name.to_owned(),
            value_ev: scalar(child)?,
        });
    }
    Ok(energies)
}

/// Check that `set` is a `<set>` and, where it carries a comment, that the
/// comment is `word number`: the file's own label of what the set holds.
fn labelled_set(set: Element<'_, '_>, word: &str, number: usize) -> Result<()> {
    if set.name() != "set" {
        return Err(set.invalid(format!(
            "`<{}>` where the `<set>` of {word} {number} is expected",
            set.name()
        )));
    }
    if let Some(comment) = set.attribute("comment") {
        let mut parts = comment.split_whitespace();
        let matches = parts.next() == Some(word)
            && parts.next().map(str::parse::<usize>) == Some(Ok(number))
            && parts.next().is_none();
        if !matches {
            return Err(set.invalid(format!(
                "a set labelled `{}` where `{word} {number}` is expected",
                excerpt(comment, 32)
            )));
        }
    }
    Ok(())
}

fn eigenvalues(
    ctx: &Ctx,
    block: Element<'_, '_>,
    kpoints: usize,
    parameters: &Parameters,
) -> Result<Eigenvalues> {
    let array = block.required("array")?;
    let outer = table(array, &["band", "kpoint", "spin"], &["eigene", "occ"])?;

    // The shape first, so that what is allocated is what the file holds.
    let spins = outer.children().count();
    if !(1..=2).contains(&spins) {
        return Err(outer.unsupported(
            &format!("an eigenvalue array of {spins} spin sets"),
            "one set (no spin polarisation, or spinor bands) and two sets (collinear spin \
             polarisation) are read",
        ));
    }
    let mut bands: Option<usize> = None;
    let mut visited = 0usize;
    for (spin, spin_set) in outer.children().enumerate() {
        labelled_set(spin_set, "spin", spin + 1)?;
        let sets = spin_set.children().count();
        if sets != kpoints {
            return Err(spin_set.invalid(format!(
                "{sets} k-point sets for the {kpoints} k-points of `<kpoints>`"
            )));
        }
        for (kpoint, kpoint_set) in spin_set.children().enumerate() {
            xml::poll(ctx, visited)?;
            visited = visited.wrapping_add(1);
            labelled_set(kpoint_set, "kpoint", kpoint + 1)?;
            let rows = kpoint_set.children().count();
            if *bands.get_or_insert(rows) != rows {
                return Err(kpoint_set.invalid(format!(
                    "{rows} bands at this k-point where earlier ones have {}",
                    bands.unwrap_or(rows)
                )));
            }
        }
    }
    let bands = bands
        .filter(|bands| *bands > 0)
        .ok_or_else(|| array.invalid("the eigenvalue array holds no bands"))?;
    if let Some(declared) = parameters.nbands
        && declared != bands
    {
        return Err(array.invalid(format!(
            "{bands} bands per k-point where `NBANDS` is {declared}"
        )));
    }
    if parameters.noncollinear == Some(true) {
        if spins != 1 {
            return Err(array.invalid(format!(
                "{spins} spin sets in a run with `LNONCOLLINEAR` set, whose bands are spinors"
            )));
        }
    } else if let Some(ispin) = parameters.ispin
        && usize::from(ispin) != spins
    {
        return Err(array.invalid(format!("{spins} spin sets where `ISPIN` is {ispin}")));
    }

    let total = spins
        .checked_mul(kpoints)
        .and_then(|sets| sets.checked_mul(bands))
        .ok_or_else(|| array.invalid("the eigenvalue array is too large to index"))?;
    xml::admit_rows(ctx, total, 2 * size_of::<f64>())?;
    let mut energies_ev = Vec::with_capacity(total);
    let mut occupations = Vec::with_capacity(total);
    for spin_set in outer.children() {
        for kpoint_set in spin_set.children() {
            xml::poll(ctx, visited)?;
            visited = visited.wrapping_add(1);
            for row in kpoint_set.children() {
                if row.name() != "r" {
                    return Err(row.invalid(format!(
                        "`<{}>` where an `<r>` row of an energy and an occupation is expected",
                        row.name()
                    )));
                }
                let [energy, occupation] = xml::fixed::<2>(row, fortran_decimal)?;
                energies_ev.push(energy);
                occupations.push(occupation);
            }
        }
    }
    Ok(Eigenvalues {
        spins,
        kpoints,
        bands,
        energies_ev,
        occupations,
    })
}

/// The blocks of one ionic step, as found.
#[derive(Default)]
struct Parts<'d, 'a> {
    structure: Option<Element<'d, 'a>>,
    forces: Option<Element<'d, 'a>>,
    stress: Option<Element<'d, 'a>>,
    energy: Option<Element<'d, 'a>>,
    eigenvalues: Option<Element<'d, 'a>>,
    dos: Option<Element<'d, 'a>>,
}

impl<'d, 'a> Parts<'d, 'a> {
    /// File `child` under the part it is, refusing a second of any.
    fn take(&mut self, child: Element<'d, 'a>) -> Result<()> {
        let label = child.attribute("name").map(str::trim);
        let slot = match (child.name(), label) {
            ("structure", None) => &mut self.structure,
            ("varray", Some("forces")) => &mut self.forces,
            ("varray", Some("stress")) => &mut self.stress,
            ("energy", _) => &mut self.energy,
            ("eigenvalues", _) => &mut self.eigenvalues,
            ("dos", _) => &mut self.dos,
            _ => return Ok(()),
        };
        if slot.is_some() {
            return Err(child.invalid(format!(
                "a second `<{}{}>` in one ionic step",
                child.name(),
                label
                    .map(|label| format!(" name=\"{label}\""))
                    .unwrap_or_default()
            )));
        }
        *slot = Some(child);
        Ok(())
    }
}

/// Count the ionic steps and gather the blocks of the last.
fn last_step<'d, 'a>(ctx: &Ctx, root: Element<'d, 'a>) -> Result<(usize, Parts<'d, 'a>)> {
    let mut calculations = 0usize;
    let mut last_calculation = None;
    let mut flat = 0usize;
    let mut parts = Parts::default();
    for (index, child) in root.children().enumerate() {
        xml::poll(ctx, index)?;
        if child.name() == "calculation" {
            calculations += 1;
            last_calculation = Some(child);
        } else if child.name() == "structure" && child.attribute("name").is_none() {
            flat += 1;
            parts = Parts::default();
            parts.take(child)?;
        } else if flat > 0 {
            parts.take(child)?;
        }
        if calculations > 0 && flat > 0 {
            return Err(child.unsupported(
                "both `<calculation>` blocks and unnamed `<structure>` blocks under `<modeling>`",
                "ionic steps are read in one layout or the other; with both, nothing says \
                 which step is the last",
            ));
        }
    }
    if let Some(calculation) = last_calculation {
        let mut parts = Parts::default();
        for (index, child) in calculation.children().enumerate() {
            xml::poll(ctx, index)?;
            parts.take(child)?;
        }
        return Ok((calculations, parts));
    }
    Ok((flat, parts))
}

/// Read a `vasprun.xml`.
///
/// # Errors
/// [`QError::InvalidInput`](qemicore_common::QError::InvalidInput) with a
/// line number for text that is not well-formed XML (see
/// [`xml::parse`]); a root that is not `<modeling>`; a missing `<atominfo>`,
/// `<kpoints>` or `structure[name=finalpos]`, or a missing part of one; a
/// table or array that declares other dimensions or fields than the ones
/// read; a number that is not a finite decimal, a Fortran overflow field of
/// asterisks included; a vector of the wrong length; counts that disagree —
/// atoms and positions or forces, k-points and weights or k-point sets,
/// bands between k-points, bands and `NBANDS`, spin sets and `ISPIN`; a
/// block repeated within one ionic step.
/// [`QError::Unsupported`](qemicore_common::QError::Unsupported) for XML
/// outside the subset read, an eigenvalue array of more than two spin sets,
/// a file with ionic steps in both layouts, an `<energy>` block of more
/// than [`MAX_ENERGY_TERMS`] values, and a source above
/// [`MAX_SOURCE_BYTES`](crate::text::MAX_SOURCE_BYTES).
/// [`QError::MemoryExceeded`](qemicore_common::QError::MemoryExceeded) and
/// [`QError::Cancelled`](qemicore_common::QError::Cancelled) from the
/// context.
pub fn run(ctx: &Ctx, text: &str) -> Result<Vasprun> {
    let document = xml::parse(ctx, FORMAT, text)?;
    let root = document.root();
    if root.name() != "modeling" {
        return Err(root.invalid(format!(
            "the root element is `<{}>`, not `<modeling>`",
            excerpt(root.name(), 32)
        )));
    }
    let (species, atoms) = atominfo(ctx, root.required("atominfo")?)?;
    let final_structure = structure(
        ctx,
        required_labelled(root, "structure", "finalpos")?,
        atoms.len(),
    )?;

    let kpoints_block = root.required("kpoints")?;
    let kpoints = rows::<3>(
        ctx,
        required_labelled(kpoints_block, "varray", "kpointlist")?,
    )?;
    let weights_block = required_labelled(kpoints_block, "varray", "weights")?;
    let kpoint_weights: Vec<f64> = rows::<1>(ctx, weights_block)?
        .into_iter()
        .map(|[weight]| weight)
        .collect();
    if kpoint_weights.len() != kpoints.len() {
        return Err(weights_block.invalid(format!(
            "{} weights for {} k-points",
            kpoint_weights.len(),
            kpoints.len()
        )));
    }

    let parameters = parameters(ctx, root)?;
    let (ionic_steps, parts) = last_step(ctx, root)?;
    let final_step = if ionic_steps == 0 {
        None
    } else {
        let forces_ev_per_angstrom = match parts.forces {
            Some(block) => {
                let forces = rows::<3>(ctx, block)?;
                if forces.len() != atoms.len() {
                    return Err(block.invalid(format!(
                        "{} forces for the {} atoms of `<atominfo>`",
                        forces.len(),
                        atoms.len()
                    )));
                }
                Some(forces)
            }
            None => None,
        };
        let fermi_energy_ev = match parts.dos {
            Some(dos) => labelled(dos, "i", "efermi")?.map(scalar).transpose()?,
            None => None,
        };
        Some(IonicStep {
            structure: parts
                .structure
                .map(|block| structure(ctx, block, atoms.len()))
                .transpose()?,
            forces_ev_per_angstrom,
            stress_kb: parts
                .stress
                .map(|block| three_by_three(ctx, block, "the stress tensor"))
                .transpose()?,
            energies_ev: parts.energy.map(energies).transpose()?.unwrap_or_default(),
            eigenvalues: parts
                .eigenvalues
                .map(|block| eigenvalues(ctx, block, kpoints.len(), &parameters))
                .transpose()?,
            fermi_energy_ev,
        })
    };
    Ok(Vasprun {
        species,
        atoms,
        final_structure,
        kpoints,
        kpoint_weights,
        parameters,
        ionic_steps,
        final_step,
    })
}

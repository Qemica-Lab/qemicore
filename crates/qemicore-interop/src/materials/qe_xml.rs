//! `data-file-schema.xml`: what a Quantum ESPRESSO run says about its
//! structure, its bands, its energy and its forces.
//!
//! # Where the layout comes from
//!
//! The file has a published schema, and every element path this reader
//! follows was read in it on 2026-10-14: `PW_CPV/qes_current_master.xsd` of
//! the repository `QEF/qeschemas` (datecode 250521, in the tree
//! `02afc7df576658492a9b2f1aa47218a3b153ebd9`). The types named below are
//! the same in `PW_CPV/qes_current_develop.xsd` (datecode 260928) but for
//! three — `speciesType`, `band_structureType`, `scf_convType` — whose
//! differences (the type of `pseudo_file`, two comments, the integer type
//! of `n_scf_steps`) change no path read here. No file written by Quantum
//! ESPRESSO was read; the fixtures of the tests were typed by hand from the
//! schema.
//!
//! | what is read | type in the schema |
//! |--------------|--------------------|
//! | root `espresso`, its optional `Units` attribute, its `step` elements (any number) and its one `output` | `espressoType` |
//! | `output`: `convergence_info`, `atomic_species`, `atomic_structure`, `total_energy`, `band_structure`, `forces`, `two_chem` | `outputType` |
//! | `convergence_info/scf_conv/convergence_achieved`, `…/opt_conv/convergence_achieved` | `convergence_infoType`, `scf_convType`, `opt_convType` |
//! | `atomic_species[ntyp]/species[name]/pseudo_file` | `atomic_speciesType`, `speciesType` |
//! | `atomic_structure[nat, alat]`: `atomic_positions/atom[name, index]`, `cell/a1`, `a2`, `a3` | `atomic_structureType`, `atomic_positionsType`, `atomType`, `cellType`, `d3vectorType` |
//! | `total_energy/etot` and every other child, each one `double` | `total_energyType` |
//! | `band_structure`: `lsda`, `noncolin`, `spinorbit`, `nbnd`, `nbnd_up`, `nbnd_dw`, `nelec`, `fermi_energy`, `highestOccupiedLevel`, `lowestUnoccupiedLevel`, `two_fermi_energies`, `nks`, `occupations_kind`, `ks_energies` | `band_structureType` |
//! | `ks_energies`: `k_point[weight]`, `eigenvalues[size]`, `occupations[size]` | `ks_energiesType`, `k_pointType`, `vectorType` |
//! | `forces[rank, dims, order]` | `matrixType` |
//!
//! The namespace `http://www.quantum-espresso.org/ns/qes/qes-1.0` is the
//! schema's `targetNamespace`. The schema does not set `elementFormDefault`,
//! so only the root carries the prefix that names it and every other
//! element is written bare; the reader requires a prefixed root to bind its
//! prefix to that namespace.
//!
//! # Units
//!
//! **The schema states no units.** It has no annotations, and what it has
//! of units are `Units` attributes, free strings: an optional one on the
//! root, and one on the scalar quantities of the Car-Parrinello status
//! block, which is not read. The statement relied on is in the developer
//! documentation of the program, the wiki page "Format of data files" of
//! the repository `QEF/q-e` on GitLab, section "Format of xml file", read
//! on 2026-10-14:
//! "All physical quantities have a rather obvious and unambiguous meaning
//! and are in atomic (Hartree) units." From that sentence: energies are in
//! hartree, lengths in bohr, forces in hartree per bohr, and the fields of
//! the record are named so. The root's `Units` attribute is returned as
//! written; a file whose attribute is present and does not name Hartree is
//! refused, since nothing then says what its numbers are.
//!
//! # Not stated in the schema or that page, and what the reader does
//!
//! - **How the two spin channels share `eigenvalues` when `lsda` is true.**
//!   The schema has `nbnd_up` and `nbnd_dw` and gives each k-point one
//!   `eigenvalues` vector with one `size`; it does not say in what order
//!   the channels stand in it. Files are generally described as holding
//!   the `nbnd_up` spin-up values first and the spin-down values after
//!   them; that was **not verified against documentation**. The reader
//!   therefore returns each vector whole, in file order, with the three
//!   band counts beside it, and does not split it.
//! - **The unit of the k-point coordinates.** By the sentence above they
//!   would be in bohr⁻¹; files are generally described as carrying them in
//!   units of 2π/`alat`. Neither was verified. They are kept as written in
//!   a field whose name carries no unit, and `alat` is returned.
//! - **The normalisation of the k-point weights and the scale of the
//!   occupations** (whether a filled band of a run without spin
//!   polarisation reads 1 or 2). Kept as written; never summed or rescaled.
//! - **What `order="F"` means, and the shape of `forces`.** The schema
//!   allows `F` and `C` and defines neither. The reader takes `F` with
//!   `dims="3 nat"` in the usual sense of the letter — the first index
//!   runs fastest, so each consecutive three numbers are one atom's force —
//!   and refuses every other `rank`, `dims` or `order`, a missing `order`
//!   included.
//! - **The order of the two numbers of `two_fermi_energies`.** Returned as
//!   the pair the file holds.
//! - **The unit of a species' `mass`.** Not read.
//! - **What `atom[index]` counts.** Where present it must be the atom's
//!   position in the list, counted from one; any other value is refused,
//!   since the per-atom arrays would then be in an order this reader does
//!   not know.
//!
//! # Conventions
//!
//! **`output`, not `input`.** Every field is from the `output` element,
//! which holds the results; `input` repeats the request and is not read. A
//! relaxation or a dynamics run also writes `step` elements, one per
//! intermediate configuration (by default at most 250 of them, the *PWscf
//! User's Guide*, "Data files"): they are counted in [`QeXml::steps`] and
//! not read. A file with no `output` records no finished calculation and
//! is refused.
//!
//! **Convergence is reported, not judged.** `convergence_achieved` of the
//! self-consistency and of the optimisation are returned as the file has
//! them. A caller that reads the energy of a record whose
//! [`QeXml::scf_converged`] is not `Some(true)` takes the energy of a run
//! that did not say it converged.
//!
//! **Labels, not elements.** An atom's `name` is the label of its species
//! (`Fe1`), which need not be an element symbol; it is kept as written and
//! must be one of the species listed.
//!
//! **Numbers** are finite decimals with an optional `E` exponent, the
//! lexical form of the schema's `double` less its `INF` and `NaN`, which
//! are refused. Booleans are `true`, `false`, `1` and `0`.
//!
//! # What is passed over
//!
//! `general_info`, `parallel_info`, `input`, every `step`, timings and
//! status; and in `output`: `algorithmic_info`, `symmetries`, `basis_set`,
//! `dft`, `boundary_conditions`, `magnetization`, `stress`,
//! `electric_field`, the starting k-points, the smearing, and the number of
//! plane waves of each k-point. A `two_chem` element whose `twochem` is
//! true is refused: it describes a calculation with two chemical
//! potentials, whose occupations and Fermi energy the fields below do not
//! describe. `wyckoff_positions` and `crystal_positions` are refused by
//! name.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;

use crate::materials::xml::{self, Element};
use crate::text::{decimal, excerpt};

const FORMAT: &str = "qe_xml";

/// The namespace of the schema read: its `targetNamespace`.
pub const NAMESPACE: &str = "http://www.quantum-espresso.org/ns/qes/qes-1.0";

/// Most species a file may list.
///
/// Each atom's label is looked up among the species and species names are
/// checked for repeats; the ceiling keeps both small.
pub const MAX_SPECIES: usize = 1024;

/// Most children `total_energy` may hold.
///
/// The schema lists thirteen. Names are checked for repeats against one
/// another, and the ceiling keeps that check small.
pub const MAX_ENERGY_TERMS: usize = 64;

/// One species of `atomic_species`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Species {
    /// The label atoms refer to it by.
    pub name: String,
    /// The pseudopotential file named for it.
    pub pseudo_file: String,
}

/// One atom of `atomic_positions`.
#[derive(Debug, Clone, PartialEq)]
pub struct Atom {
    /// The label of its species.
    pub name: String,
    /// Cartesian position, in bohr.
    pub position_bohr: [f64; 3],
}

/// One child of `total_energy` other than `etot`.
#[derive(Debug, Clone, PartialEq)]
pub struct EnergyTerm {
    /// The element's name in the schema (`eband`, `ehart`, `demet`, …).
    pub name: String,
    /// Its value, in hartree.
    pub value_hartree: f64,
}

/// One `ks_energies` element: a k-point and what was computed at it.
#[derive(Debug, Clone, PartialEq)]
pub struct KPoint {
    /// The coordinates as written; see the module documentation for why
    /// the name carries no unit.
    pub coordinates: [f64; 3],
    /// The `weight` attribute, as written.
    pub weight: Option<f64>,
    /// The `eigenvalues` vector whole, in file order, in hartree. With
    /// `lsda` it holds both spin channels and is not split.
    pub eigenvalues_hartree: Vec<f64>,
    /// The `occupations` vector, in the same order, as written.
    pub occupations: Vec<f64>,
}

/// The `band_structure` element.
#[derive(Debug, Clone, PartialEq)]
pub struct BandStructure {
    /// Collinear spin polarisation.
    pub lsda: bool,
    /// Noncollinear magnetism: the bands are spinors.
    pub noncolin: bool,
    /// Spin-orbit coupling.
    pub spinorbit: bool,
    /// `nbnd`, where the file gives it.
    pub nbnd: Option<usize>,
    /// `nbnd_up`, where the file gives it.
    pub nbnd_up: Option<usize>,
    /// `nbnd_dw`, where the file gives it.
    pub nbnd_dw: Option<usize>,
    /// `nelec`, the number of electrons.
    pub nelec: f64,
    /// `fermi_energy`, in hartree.
    pub fermi_energy_hartree: Option<f64>,
    /// `highestOccupiedLevel`, in hartree.
    pub highest_occupied_level_hartree: Option<f64>,
    /// `lowestUnoccupiedLevel`, in hartree.
    pub lowest_unoccupied_level_hartree: Option<f64>,
    /// `two_fermi_energies`, the pair as written, in hartree.
    pub two_fermi_energies_hartree: Option<[f64; 2]>,
    /// `occupations_kind`, as written.
    pub occupations_kind: String,
    /// Length of every k-point's `eigenvalues` and `occupations` vector.
    pub values_per_kpoint: usize,
    /// The k-points, in file order.
    pub kpoints: Vec<KPoint>,
}

/// What a `data-file-schema.xml` says about the run it records.
#[derive(Debug, Clone, PartialEq)]
pub struct QeXml {
    /// The root's `Units` attribute, as written.
    pub units: Option<String>,
    /// Number of `step` elements, counted and not read.
    pub steps: usize,
    /// `convergence_info/scf_conv/convergence_achieved`.
    pub scf_converged: Option<bool>,
    /// `convergence_info/opt_conv/convergence_achieved`.
    pub optimization_converged: Option<bool>,
    /// The species, in file order.
    pub species: Vec<Species>,
    /// The `alat` attribute of `atomic_structure`, in bohr.
    pub alat_bohr: Option<f64>,
    /// The cell vectors `a1`, `a2`, `a3`, one per row, in bohr.
    pub cell_bohr: [[f64; 3]; 3],
    /// The atoms, in file order, which is the order of the forces.
    pub atoms: Vec<Atom>,
    /// `total_energy/etot`, in hartree.
    pub total_energy_hartree: f64,
    /// Every other child of `total_energy`, in file order.
    pub energy_terms_hartree: Vec<EnergyTerm>,
    /// The bands.
    pub bands: BandStructure,
    /// The force on each atom, in hartree per bohr.
    pub forces_hartree_per_bohr: Option<Vec<[f64; 3]>>,
}

/// The one number an element holds.
fn scalar(element: Element<'_, '_>) -> Result<f64> {
    let [value] = xml::fixed::<1>(element, decimal)?;
    Ok(value)
}

/// `text` as a count: digits and nothing else.
fn digits(text: &str) -> Option<usize> {
    let text = text.trim();
    (!text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit()))
        .then(|| text.parse::<usize>().ok())
        .flatten()
}

/// The character data of `element` as a count.
fn count(element: Element<'_, '_>) -> Result<usize> {
    digits(element.text()).ok_or_else(|| {
        element.invalid(format!(
            "`{}` in `<{}>` is not a count",
            excerpt(element.text(), 32),
            element.name()
        ))
    })
}

/// The attribute `name` of `element` as a count, where present.
fn count_attribute(element: Element<'_, '_>, name: &str) -> Result<Option<usize>> {
    element
        .attribute(name)
        .map(|value| {
            digits(value).ok_or_else(|| {
                element.invalid(format!(
                    "attribute `{name}` of `<{}>` is `{}`, not a count",
                    element.name(),
                    excerpt(value, 32)
                ))
            })
        })
        .transpose()
}

/// The attribute `name` of `element` as a finite number, where present.
fn real_attribute(element: Element<'_, '_>, name: &str) -> Result<Option<f64>> {
    element
        .attribute(name)
        .map(|value| {
            decimal(value.trim()).ok_or_else(|| {
                element.invalid(format!(
                    "attribute `{name}` of `<{}>` is `{}`, not a finite number",
                    element.name(),
                    excerpt(value, 32)
                ))
            })
        })
        .transpose()
}

/// The schema's `boolean`.
fn boolean(element: Element<'_, '_>) -> Result<bool> {
    match element.text().trim() {
        "true" | "1" => Ok(true),
        "false" | "0" => Ok(false),
        other => Err(element.invalid(format!(
            "`{}` in `<{}>` is not a boolean",
            excerpt(other, 32),
            element.name()
        ))),
    }
}

fn species(ctx: &Ctx, block: Element<'_, '_>) -> Result<Vec<Species>> {
    let mut species: Vec<Species> = Vec::new();
    for (index, child) in block.named("species").enumerate() {
        xml::poll(ctx, index)?;
        if species.len() >= MAX_SPECIES {
            return Err(child.unsupported(&format!("more than {MAX_SPECIES} species"), ""));
        }
        let name = child.attribute("name").map_or("", str::trim);
        if name.is_empty() {
            return Err(child.invalid("a `<species>` without a name"));
        }
        if species.iter().any(|known| known.name == name) {
            return Err(child.invalid(format!("the species `{name}` is listed twice")));
        }
        species.push(Species {
            name: name.to_owned(),
            pseudo_file: child.required("pseudo_file")?.text().trim().to_owned(),
        });
    }
    if species.is_empty() {
        return Err(block.invalid("`<atomic_species>` lists no species"));
    }
    if let Some(declared) = count_attribute(block, "ntyp")?
        && declared != species.len()
    {
        return Err(block.invalid(format!(
            "{} species where `ntyp` is {declared}",
            species.len()
        )));
    }
    Ok(species)
}

fn atoms(ctx: &Ctx, structure: Element<'_, '_>, species: &[Species]) -> Result<Vec<Atom>> {
    for other in ["wyckoff_positions", "crystal_positions"] {
        if let Some(block) = structure.named(other).next() {
            return Err(block.unsupported(
                &format!("positions given as `<{other}>`"),
                "only Cartesian `<atomic_positions>` are read",
            ));
        }
    }
    let block = structure.required("atomic_positions")?;
    let expected = block.children().count();
    xml::admit_rows(ctx, expected, size_of::<Atom>())?;
    let mut atoms = Vec::with_capacity(expected);
    for (index, child) in block.children().enumerate() {
        xml::poll(ctx, index)?;
        if child.name() != "atom" {
            return Err(child.invalid(format!(
                "`<{}>` in `<atomic_positions>`, where only `<atom>` is read",
                child.name()
            )));
        }
        let name = child.attribute("name").map_or("", str::trim);
        if !species.iter().any(|known| known.name == name) {
            return Err(child.invalid(format!(
                "an atom named `{}`, which is none of the species listed",
                excerpt(name, 32)
            )));
        }
        if let Some(position) = count_attribute(child, "index")?
            && position != index + 1
        {
            return Err(child.invalid(format!(
                "atom {} of the list carries `index` {position}",
                index + 1
            )));
        }
        atoms.push(Atom {
            name: name.to_owned(),
            position_bohr: xml::fixed::<3>(child, decimal)?,
        });
    }
    if atoms.is_empty() {
        return Err(block.invalid("`<atomic_positions>` lists no atoms"));
    }
    if let Some(declared) = count_attribute(structure, "nat")?
        && declared != atoms.len()
    {
        return Err(structure.invalid(format!("{} atoms where `nat` is {declared}", atoms.len())));
    }
    Ok(atoms)
}

fn total_energy(block: Element<'_, '_>) -> Result<(f64, Vec<EnergyTerm>)> {
    let mut etot = None;
    let mut terms: Vec<EnergyTerm> = Vec::new();
    for (index, child) in block.children().enumerate() {
        if index >= MAX_ENERGY_TERMS {
            return Err(child.unsupported(
                &format!("a `<total_energy>` of more than {MAX_ENERGY_TERMS} values"),
                "",
            ));
        }
        let name = child.name();
        let repeated = terms.iter().any(|term| term.name == name);
        if name == "etot" {
            if etot.replace(scalar(child)?).is_some() {
                return Err(child.invalid("`<etot>` appears twice in `<total_energy>`"));
            }
        } else if repeated {
            return Err(child.invalid(format!("`<{name}>` appears twice in `<total_energy>`")));
        } else {
            terms.push(EnergyTerm {
                name: name.to_owned(),
                value_hartree: scalar(child)?,
            });
        }
    }
    let etot = etot.ok_or_else(|| block.invalid("`<total_energy>` holds no `<etot>`"))?;
    Ok((etot, terms))
}

/// The declared length of a `vectorType` element.
fn declared_size(vector: Element<'_, '_>) -> Result<usize> {
    count_attribute(vector, "size")?.ok_or_else(|| {
        vector.invalid(format!(
            "`<{}>` carries no `size`, which the schema requires",
            vector.name()
        ))
    })
}

/// The numbers of a vector or matrix element, exactly the `size` its
/// attributes declare.
fn vector(element: Element<'_, '_>, size: usize) -> Result<Vec<f64>> {
    // A number costs two bytes of text at the least, so the text bounds
    // what a false `size` can make this allocate.
    let mut values = Vec::with_capacity(size.min(element.text().len() / 2 + 1));
    xml::reals(element, decimal, size, &mut values)?;
    if values.len() != size {
        return Err(element.invalid(format!(
            "`<{}>` holds {} numbers where it declares {size}",
            element.name(),
            values.len()
        )));
    }
    Ok(values)
}

fn band_structure(ctx: &Ctx, block: Element<'_, '_>) -> Result<BandStructure> {
    let lsda = boolean(block.required("lsda")?)?;
    let noncolin = boolean(block.required("noncolin")?)?;
    let spinorbit = boolean(block.required("spinorbit")?)?;
    if lsda && noncolin {
        return Err(block.invalid(
            "both `lsda` and `noncolin` are true: the bands cannot be both collinear spin \
             channels and spinors",
        ));
    }
    let nbnd = block.optional("nbnd")?.map(count).transpose()?;

    // The shape first: every vector's declared size, and their sum admitted.
    let mut size: Option<usize> = None;
    let mut points = 0usize;
    for point in block.named("ks_energies") {
        xml::poll(ctx, points)?;
        points += 1;
        for name in ["eigenvalues", "occupations"] {
            let element = point.required(name)?;
            let declared = declared_size(element)?;
            if *size.get_or_insert(declared) != declared {
                return Err(element.invalid(format!(
                    "`<{name}>` of size {declared} where earlier vectors have {}",
                    size.unwrap_or(declared)
                )));
            }
        }
    }
    let values_per_kpoint = size
        .filter(|size| *size > 0)
        .ok_or_else(|| block.invalid("`<band_structure>` holds no band energies"))?;
    let nks = count(block.required("nks")?)?;
    if nks != points {
        return Err(block.invalid(format!(
            "{points} `<ks_energies>` elements where `nks` is {nks}"
        )));
    }
    if !lsda
        && let Some(nbnd) = nbnd
        && nbnd != values_per_kpoint
    {
        return Err(block.invalid(format!(
            "vectors of {values_per_kpoint} values where `nbnd` is {nbnd}"
        )));
    }
    let total = points
        .checked_mul(values_per_kpoint)
        .ok_or_else(|| block.invalid("the band energies are too many to index"))?;
    xml::admit_rows(ctx, total, 2 * size_of::<f64>())?;
    xml::admit_rows(ctx, points, size_of::<KPoint>())?;

    let mut kpoints = Vec::with_capacity(points);
    for (index, point) in block.named("ks_energies").enumerate() {
        xml::poll(ctx, index)?;
        let k_point = point.required("k_point")?;
        kpoints.push(KPoint {
            coordinates: xml::fixed::<3>(k_point, decimal)?,
            weight: real_attribute(k_point, "weight")?,
            eigenvalues_hartree: vector(point.required("eigenvalues")?, values_per_kpoint)?,
            occupations: vector(point.required("occupations")?, values_per_kpoint)?,
        });
    }
    let level = |name: &str| block.optional(name)?.map(scalar).transpose();
    Ok(BandStructure {
        lsda,
        noncolin,
        spinorbit,
        nbnd,
        nbnd_up: block.optional("nbnd_up")?.map(count).transpose()?,
        nbnd_dw: block.optional("nbnd_dw")?.map(count).transpose()?,
        nelec: scalar(block.required("nelec")?)?,
        fermi_energy_hartree: level("fermi_energy")?,
        highest_occupied_level_hartree: level("highestOccupiedLevel")?,
        lowest_unoccupied_level_hartree: level("lowestUnoccupiedLevel")?,
        two_fermi_energies_hartree: block
            .optional("two_fermi_energies")?
            .map(|pair| xml::fixed::<2>(pair, decimal))
            .transpose()?,
        occupations_kind: block.required("occupations_kind")?.text().trim().to_owned(),
        values_per_kpoint,
        kpoints,
    })
}

/// The `forces` matrix: `rank="2" dims="3 nat" order="F"` and nothing else.
fn forces(ctx: &Ctx, block: Element<'_, '_>, atoms: usize) -> Result<Vec<[f64; 3]>> {
    let rank = block.attribute("rank").map_or("", str::trim);
    let dims = block.attribute("dims").unwrap_or("");
    let order = block.attribute("order").map(str::trim);
    let mut extents = dims.split_whitespace().map(digits);
    let shaped = rank == "2"
        && extents.next() == Some(Some(3))
        && extents.next() == Some(Some(atoms))
        && extents.next().is_none()
        && order == Some("F");
    if !shaped {
        return Err(block.unsupported(
            &format!(
                "forces with rank `{}`, dims `{}` and order `{}` for {atoms} atoms",
                excerpt(rank, 16),
                excerpt(dims, 32),
                excerpt(order.unwrap_or("(none)"), 16)
            ),
            "the one layout read is rank=\"2\" dims=\"3 nat\" order=\"F\", three numbers per atom",
        ));
    }
    let total = atoms
        .checked_mul(3)
        .ok_or_else(|| block.invalid("the forces are too many to index"))?;
    xml::admit_rows(ctx, atoms, size_of::<[f64; 3]>())?;
    let values = vector(block, total)?;
    Ok(values
        .chunks_exact(3)
        .filter_map(|force| <[f64; 3]>::try_from(force).ok())
        .collect())
}

/// Read a Quantum ESPRESSO `data-file-schema.xml`.
///
/// # Errors
/// [`QError::InvalidInput`](qemicore_common::QError::InvalidInput) with a
/// line number for text that is not well-formed XML (see [`xml::parse`]); a
/// root that is not `espresso`; a missing `output`, or a missing required
/// element of it; a number that is not a finite decimal, a boolean that is
/// not one, a count that is not digits; a vector of the wrong length or
/// without its `size`; counts that disagree — `ntyp` and species, `nat`
/// and atoms, `nks` and `ks_energies`, vector sizes between k-points,
/// `nbnd` and the vector size without `lsda`; an atom of no listed species
/// or out of its `index`; an element repeated where the schema has one;
/// `lsda` and `noncolin` both true.
/// [`QError::Unsupported`](qemicore_common::QError::Unsupported) for XML
/// outside the subset read; a root bound to another namespace; a `Units`
/// attribute that does not name Hartree; `wyckoff_positions` or
/// `crystal_positions`; forces in any layout but `rank="2" dims="3 nat"
/// order="F"`; a two-chemical-potential calculation; more than
/// [`MAX_SPECIES`] species or [`MAX_ENERGY_TERMS`] energy terms; and a
/// source above [`MAX_SOURCE_BYTES`](crate::text::MAX_SOURCE_BYTES).
/// [`QError::MemoryExceeded`](qemicore_common::QError::MemoryExceeded) and
/// [`QError::Cancelled`](qemicore_common::QError::Cancelled) from the
/// context.
pub fn run(ctx: &Ctx, text: &str) -> Result<QeXml> {
    let document = xml::parse(ctx, FORMAT, text)?;
    let root = document.root();
    let (prefix, local) = match root.name().rsplit_once(':') {
        Some((prefix, local)) => (Some(prefix), local),
        None => (None, root.name()),
    };
    if local != "espresso" {
        return Err(root.invalid(format!(
            "the root element is `<{}>`, not `espresso`",
            excerpt(root.name(), 32)
        )));
    }
    if let Some(prefix) = prefix {
        let bound = root.attribute(&format!("xmlns:{prefix}"));
        if bound != Some(NAMESPACE) {
            return Err(root.unsupported(
                &format!(
                    "a root whose prefix `{}` is bound to `{}`",
                    excerpt(prefix, 16),
                    excerpt(bound.unwrap_or("(nothing)"), 64)
                ),
                "the schema read has the namespace \
                 http://www.quantum-espresso.org/ns/qes/qes-1.0",
            ));
        }
    }
    let units = root.attribute("Units").map(str::to_owned);
    if let Some(units) = &units
        && !units.to_ascii_lowercase().contains("hartree")
    {
        return Err(root.unsupported(
            &format!("a file whose `Units` are `{}`", excerpt(units, 32)),
            "the schema's quantities are read as Hartree atomic units",
        ));
    }
    let steps = root.named("step").count();
    let output = root.optional("output")?.ok_or_else(|| {
        root.invalid("the file holds no `<output>`: it records no finished calculation")
    })?;

    if let Some(two_chem) = output.optional("two_chem")?
        && boolean(two_chem.required("twochem")?)?
    {
        return Err(two_chem.unsupported(
            "a calculation with two chemical potentials (`two_chem`)",
            "its occupations and Fermi energies are not described by what is read",
        ));
    }
    let (mut scf_converged, mut optimization_converged) = (None, None);
    if let Some(info) = output.optional("convergence_info")? {
        let achieved = |block: Element<'_, '_>| boolean(block.required("convergence_achieved")?);
        scf_converged = Some(achieved(info.required("scf_conv")?)?);
        optimization_converged = info.optional("opt_conv")?.map(achieved).transpose()?;
    }

    let species = species(ctx, output.required("atomic_species")?)?;
    let structure = output.required("atomic_structure")?;
    let atoms = atoms(ctx, structure, &species)?;
    let cell = structure.required("cell")?;
    let cell_bohr = [
        xml::fixed::<3>(cell.required("a1")?, decimal)?,
        xml::fixed::<3>(cell.required("a2")?, decimal)?,
        xml::fixed::<3>(cell.required("a3")?, decimal)?,
    ];
    let (total_energy_hartree, energy_terms_hartree) =
        total_energy(output.required("total_energy")?)?;
    let bands = band_structure(ctx, output.required("band_structure")?)?;
    let forces_hartree_per_bohr = output
        .optional("forces")?
        .map(|block| forces(ctx, block, atoms.len()))
        .transpose()?;
    Ok(QeXml {
        units,
        steps,
        scf_converged,
        optimization_converged,
        species,
        alat_bohr: real_attribute(structure, "alat")?,
        cell_bohr,
        atoms,
        total_energy_hartree,
        energy_terms_hartree,
        bands,
        forces_hartree_per_bohr,
    })
}

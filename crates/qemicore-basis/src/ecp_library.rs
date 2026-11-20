//! Embedded orbital-basis/ECP pairs, separate from the all-electron registry.
//!
//! A valence basis must never silently acquire all-electron nuclear attraction.
//! [`build`] therefore returns an immutable, parent-funded [`PairedBasis`], not
//! an entry in [`BasisSet::build`]. Pass its physical molecule, basis and complete
//! potentials together to a native model-HF evaluator. Numerical domain and
//! convergence checks remain the evaluator's responsibility.
//!
//! BSE-v0 LANL2DZ Na/Cl/Fe and an explicit LANL2DZ+6-31G composite (H/He
//! all-electron 6-31G) are registered, and so are def2-SVP and def2-TZVP with
//! the def2 ECP (all-electron H-Kr, valence Rb-La and Hf-Rn; see `def2`). This selects published parameters;
//! it does not certify transferability, physical accuracy, spin-orbit effects,
//! general transition-metal coverage or arbitrary basis substitutions. No filesystem,
//! external chemistry runtime or network resource is consulted.

use qemicore_common::{QError, Result, ctx::Ctx, hash::content_hash};
use qemicore_mol::{Molecule, Occupation};

use crate::{
    BasisSet, Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};

mod def2;
mod lanl2dz;
mod mixed;

/// Maximum number of centres admitted by the paired-data constructor.
/// Integral/SCF implementations impose their own, generally smaller domains.
pub const MAX_ATOMS: usize = 128;
const REVISION: &str = "4adaf1372c7101620ca1a9f3130be9ae97fb8f30";
const CITATIONS: &[&str] = &[
    "doi:10.1063/1.448800",
    "doi:10.1063/1.448975",
    "doi:10.1021/acs.jcim.9b00725",
    "doi:10.1002/(SICI)1096-987X(199610)17:13<1571::AID-JCC9>3.0.CO;2-P",
    "doi:10.1021/ci600510j",
];
const DATA_HASH: &str = "16dd798fd295bb85b047e1af109fb41e5d7f9f6bce36f5250728603e95b14102";

/// Auditable identity and declared coverage of an embedded pair.
#[derive(Debug)]
pub struct Entry {
    /// Canonical family name; not accepted by the all-electron registry.
    pub name: &'static str,
    /// Complete supported physical atomic numbers, in ascending order.
    pub elements: &'static [u32],
    /// Exact LANL2DZ upstream repository revision; that component version is zero.
    /// Composite light-atom provenance is additionally bound by its data hash.
    pub upstream_revision: &'static str,
    /// Data redistribution terms; the full notice is available through [`license`].
    pub license: &'static str,
    /// Original ECP and Basis Set Exchange attribution.
    pub citations: &'static [&'static str],
    /// Canonical hash of the complete paired tables, conventions and provenance.
    pub data_hash: &'static str,
}

static ENTRIES: [Entry; 4] = [LANL2DZ, mixed::ENTRY, def2::SVP, def2::TZVP];

const LANL2DZ: Entry = Entry {
    name: "LANL2DZ",
    elements: &[11, 17, 26],
    upstream_revision: REVISION,
    license: "BSD-3-Clause",
    citations: CITATIONS,
    data_hash: DATA_HASH,
};

/// All registered pairs. Element lists describe data coverage, not accuracy.
pub fn entries() -> &'static [Entry] {
    &ENTRIES
}

/// Complete retained BSE notice, compiled into consumers for redistribution.
pub fn license() -> &'static str {
    include_str!("../../../data/basis/LICENSE.BSE")
}

/// Fixed physical molecule and its inseparable, completely assigned valence model.
/// No unchecked deserialization, mutation or unbudgeted cloning is provided.
#[derive(Debug)]
pub struct PairedBasis {
    entry: &'static Entry,
    molecule: Molecule,
    basis: BasisSet,
    potentials: Vec<SemilocalEcp>,
    occupation: Occupation,
    removed_core_electrons: u32,
    _storage: Ctx,
}

impl PairedBasis {
    /// The original physical elements, coordinates, charge and multiplicity.
    pub fn molecule(&self) -> &Molecule {
        &self.molecule
    }

    /// Matched atom-attached orbitals, in atom then s/p/d contraction order.
    /// Na/Cl have four contractions; Fe has three s, three p and two pure d;
    /// explicitly assigned all-electron H/He have two Cartesian s shells.
    /// These orbitals require [`Self::potentials`], not all-electron attraction.
    pub fn basis(&self) -> &BasisSet {
        &self.basis
    }

    /// One complete potential per physical atom, in the same order.
    /// The slice index is the native ECP site's atom index; no sites are omitted.
    pub fn potentials(&self) -> &[SemilocalEcp] {
        &self.potentials
    }

    /// Spin occupations after explicit paired-core removal.
    pub fn occupation(&self) -> Occupation {
        self.occupation
    }

    /// Total removed paired-core electrons, not a change to physical charge.
    pub fn removed_core_electrons(&self) -> u32 {
        self.removed_core_electrons
    }

    /// Verified embedded data identity and redistribution attribution.
    pub fn entry(&self) -> &'static Entry {
        self.entry
    }
}

/// Resolve an explicit paired assignment without loading or constructing data.
/// # Errors
/// Refuses unknown or oversized names; no all-electron fallback is selected.
pub fn entry(name: &str) -> Result<&'static Entry> {
    ENTRIES
        .iter()
        .find(|entry| name.len() <= 256 && name.trim().eq_ignore_ascii_case(entry.name))
        .ok_or_else(|| QError::Unsupported {
            what: "embedded ECP/basis pair".into(),
            hint: Some(HINT.into()),
        })
}

const HINT: &str = "choose LANL2DZ (Na/Cl/Fe) or LANL2DZ+6-31G (also all-electron H/He), \
    or def2-SVP / def2-TZVP (all-electron H-Kr, def2 ECP for Rb-La and Hf-Rn)";

/// Every embedded valence-orbital and ECP-set file as `(path, contents)`.
///
/// For the gates that check them against `data/ecp/manifest.toml` and the
/// release staging recipe.
#[must_use]
pub fn embedded_files() -> Vec<(&'static str, &'static str)> {
    def2::files().to_vec()
}

/// Complete constructor/retained-output allowance, including identity scratch.
/// # Errors
/// Refuses unknown pairs, zero or more than [`MAX_ATOMS`] centres, and cancellation.
pub fn workspace_bytes(ctx: &Ctx, name: &str, atoms: usize) -> Result<u64> {
    ctx.check_cancelled()?;
    let entry = entry(name)?;
    if !(1..=MAX_ATOMS).contains(&atoms) {
        return Err(invalid("paired construction requires 1..=128 atoms"));
    }
    // The fixed 1 MiB region covers canonical serialization of the embedded
    // ECP tables and normalization temporaries. The composite additionally uses
    // the all-electron loader's source-owned quote for full-file parsing/hashing
    // and one centre's temporary shell work. Per centre, at most eight five-primitive
    // shells, sixteen radial terms, vectors and the physical atom need well
    // below 32 KiB, including collection capacity and the copied basis label.
    let light = if entry.name == mixed::ENTRY.name {
        BasisSet::build_workspace_bytes(ctx, "6-31G", 1)?
    } else {
        0
    };
    // def2: the all-electron family's own quote plus the same element-blind
    // quote over the valence file and ECP set, all centres priced as heavy.
    let light = match def2::data(entry.name) {
        Some(data) => BasisSet::build_workspace_bytes(ctx, entry.name, atoms)?
            .checked_add(crate::library::text_quote(
                ctx,
                &[data.valence_text(), data.ecp_text()],
                atoms,
            )?)
            .ok_or_else(|| invalid("paired allowance overflow"))?,
        None => light,
    };
    Ok(light
        + (1 << 20)
        + u64::try_from(atoms).map_err(|_| invalid("atom count overflow"))? * (32 << 10))
}

/// Construct a complete paired model from embedded licensed data.
/// Orbital contractions alone are normalized; potential coefficients stay raw.
/// Physical atomic numbers and the input molecule are never modified.
/// # Errors
/// Refuses unsupported elements/pairs, invalid molecular or valence occupations,
/// corrupted embedded identity, memory exhaustion and cancellation. No partial
/// model is returned and failed construction releases its complete reservation.
pub fn build(ctx: &Ctx, name: &str, molecule: &Molecule) -> Result<PairedBasis> {
    let bytes = workspace_bytes(ctx, name, molecule.len())?;
    let entry = entry(name)?;
    molecule.validate()?;
    for atom in &molecule.atoms {
        ctx.check_cancelled()?;
        if ![atom.position.x, atom.position.y, atom.position.z]
            .iter()
            .all(|coordinate| coordinate.is_finite())
        {
            return Err(invalid("paired atoms require finite coordinates"));
        }
        if !entry.elements.contains(&atom.z) {
            return Err(QError::Unsupported {
                what: format!("{} paired data for Z={}", entry.name, atom.z),
                hint: Some(format!(
                    "no unassigned-element or all-electron fallback; use an explicit supported assignment{}",
                    gap(entry)
                )),
            });
        }
    }
    let storage = ctx.reserve_memory(bytes)?;
    if let Some(data) = def2::data(entry.name) {
        let heavy = molecule.atoms.iter().any(|a| a.z > 36);
        let loaded = def2::load(entry, data, heavy)?;
        let mut shells = Vec::with_capacity(16 * molecule.len());
        let mut potentials = Vec::with_capacity(molecule.len());
        let mut removed = 0_u32;
        for (index, atom) in molecule.atoms.iter().enumerate() {
            ctx.check_cancelled()?;
            removed += def2::append(&loaded, atom, index, &mut shells, &mut potentials)?;
        }
        let name = if heavy {
            format!("{} (def2-ECP on Z >= 37)", entry.name)
        } else {
            entry.name.to_string()
        };
        return finish(
            ctx, entry, molecule, name, shells, potentials, removed, storage,
        );
    }
    verify_data()?;
    let light = if entry.name == mixed::ENTRY.name {
        Some(mixed::load()?)
    } else {
        None
    };
    let mut shells = Vec::with_capacity(8 * molecule.len());
    let mut potentials = Vec::with_capacity(molecule.len());
    let mut removed_core_electrons = 0;
    for (index, atom) in molecule.atoms.iter().enumerate() {
        ctx.check_cancelled()?;
        if let Some(file) = light.as_ref().filter(|_| atom.z <= 2) {
            mixed::append(file, atom, index, &mut shells, &mut potentials)?;
            continue;
        }
        let data = lanl2dz::DATA
            .iter()
            .find(|data| data.z == atom.z)
            .ok_or_else(|| invalid("registered element lacks its paired tables"))?;
        for (l, exponents, contractions) in data.orbitals {
            for coefficients in *contractions {
                let mut shell =
                    Shell::new(*l, exponents.to_vec(), coefficients, atom.position, index)?;
                shell.pure = true;
                shells.push(shell);
            }
        }
        potentials.push(potential(data)?);
        removed_core_electrons += data.core;
    }
    let name = if light.is_some() {
        "LANL2DZ+6-31G (Na/Cl/Fe ECP; H/He all-electron)"
    } else if molecule.atoms.iter().any(|a| a.z == 26) {
        "LANL2DZ (paired Na/Cl/Fe valence)"
    } else {
        "LANL2DZ (paired Na/Cl valence)"
    };
    finish(
        ctx,
        entry,
        molecule,
        name.into(),
        shells,
        potentials,
        removed_core_electrons,
        storage,
    )
}

/// Why an element of a registered family is not in its pair, if documented.
fn gap(entry: &Entry) -> String {
    if def2::data(entry.name).is_some() {
        return format!(". {} covers H-La and Hf-Rn; {}", entry.name, def2::GAP);
    }
    String::new()
}

/// Valence occupation and the published pair, shared by every family.
#[allow(clippy::too_many_arguments)]
fn finish(
    ctx: &Ctx,
    entry: &'static Entry,
    molecule: &Molecule,
    name: String,
    shells: Vec<Shell>,
    potentials: Vec<SemilocalEcp>,
    removed_core_electrons: u32,
    storage: Ctx,
) -> Result<PairedBasis> {
    let electrons = molecule
        .n_electrons()?
        .checked_sub(removed_core_electrons)
        .ok_or_else(|| invalid("charge removes more than the available valence electrons"))?;
    let unpaired = molecule.multiplicity - 1;
    if electrons == 0 || unpaired > electrons || !(electrons - unpaired).is_multiple_of(2) {
        return Err(invalid(
            "positive valence count and compatible multiplicity are required",
        ));
    }
    let alpha = u32::midpoint(electrons, unpaired);
    let occupation = Occupation {
        alpha: usize::try_from(alpha).map_err(|_| invalid("occupation overflow"))?,
        beta: usize::try_from(electrons - alpha).map_err(|_| invalid("occupation overflow"))?,
    };
    let basis = BasisSet { shells, name };
    if occupation.alpha > basis.n_functions() {
        return Err(invalid(
            "valence occupation exceeds the paired orbital space",
        ));
    }
    ctx.check_cancelled()?;
    Ok(PairedBasis {
        entry,
        molecule: molecule.clone(),
        basis,
        potentials,
        occupation,
        removed_core_electrons,
        _storage: storage,
    })
}

fn potential(data: &lanl2dz::Element) -> Result<SemilocalEcp> {
    let terms = |rows: &[lanl2dz::Radial]| -> Result<Vec<GaussianTerm>> {
        rows.iter()
            .map(|&(p, a, c)| GaussianTerm::new(p, a, c))
            .collect()
    };
    SemilocalEcp::new(
        LocalEcp::new(data.z, data.core, terms(data.radial[0])?)?,
        vec![
            ProjectorChannel::new(0, terms(data.radial[1])?)?,
            ProjectorChannel::new(1, terms(data.radial[2])?)?,
        ],
    )
}

fn data_hash() -> Result<String> {
    Ok(content_hash(&(
        "LANL2DZ", "Basis Set Exchange", "0", REVISION, "BSD-3-Clause", CITATIONS,
        "spherical; normalized orbital primitives; local d; actual powers; s/p delta-from-local; raw ECP coefficients",
        &lanl2dz::DATA,
    ), "embedded-ecp-pair/1")?.to_string())
}

fn verify_data() -> Result<()> {
    if data_hash()? != DATA_HASH {
        return Err(invalid("embedded paired orbital/ECP data hash mismatch"));
    }
    Ok(())
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "ecp.library".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;

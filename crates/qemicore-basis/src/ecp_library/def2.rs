//! def2-SVP and def2-TZVP with the def2 effective core potential.
//!
//! Weigend and Ahlrichs's Karlsruhe sets are all-electron through krypton and
//! valence-only from rubidium, where each element's basis is published with a
//! Stuttgart–Köln ECP (28, 46 or 60 core electrons). A basis NAME therefore
//! implies its potential for Z ≥ 37, exactly as LANL2DZ's does: H–Kr come from
//! the all-electron registry file (`data/basis/def2-*.qbas`) with a zero-core
//! Coulomb centre, Rb–La and Hf–Rn from the valence file and its bound ECP set
//! (`data/ecp/def2-*-valence.qbas`, `data/ecp/def2-*.qecp`).
//!
//! # What is not here
//!
//! Ce–Lu. BSE publishes their def2 ECP (ECP28MWB, 4f in the valence) with a
//! local h potential and s–g semilocal projectors; the native model's
//! projector ceiling is below g, so `tools/basis-vendor` refused them by name
//! and they are not vendored. Nor is any claim made about physical accuracy, spin-orbit
//! coupling, core polarization, or the integral/SCF domain of any evaluator:
//! constructing a pair selects published parameters and nothing more.
use super::{Entry, LocalEcp, Result, SemilocalEcp, content_hash, invalid};
use crate::{
    Shell,
    ecp_format::{self, EcpSet},
    format::{BasisFile, Harmonic},
};
use qemicore_mol::Atom;

/// One registered family: its all-electron registry name and its embedded,
/// hash-pinned valence/ECP pair.
pub(super) struct Data {
    /// Content stamp of the all-electron H–Kr registry file.
    all_electron_hash: &'static str,
    valence_path: &'static str,
    valence_text: &'static str,
    valence_hash: &'static str,
    ecp_path: &'static str,
    ecp_text: &'static str,
    ecp_hash: &'static str,
}

impl Data {
    pub(super) fn valence_text(&self) -> &'static str {
        self.valence_text
    }
    pub(super) fn ecp_text(&self) -> &'static str {
        self.ecp_text
    }
}

/// H–La and Hf–Rn: every element BSE publishes for def2 that the native model holds.
const ELEMENTS: [u32; 72] = {
    let mut out = [0_u32; 72];
    let (mut i, mut z) = (0_usize, 1_u32);
    while i < 72 {
        out[i] = z;
        i += 1;
        z = if z == 57 { 72 } else { z + 1 };
    }
    out
};

const UPSTREAM: &str = "BSE data version 1, revised 2018-09-07, retrieved 2026-10-25";

/// Orbital basis, then each ECP family's source, then the database.
/// Taken from the BSE bibliography endpoint for these elements.
const CITATIONS: &[&str] = &[
    "doi:10.1039/b508541a",
    "doi:10.1016/0009-2614(96)00382-x",
    "doi:10.1063/1.459993",
    "doi:10.1007/bf01114537",
    "doi:10.1063/1.1305880",
    "doi:10.1063/1.1622924",
    "doi:10.1007/BF00528565",
    "doi:10.1007/BF01112983",
    "doi:10.1007/s002149900101",
    "doi:10.1021/acs.jcim.9b00725",
];

const ASSIGNMENT: &str = "Z=1-36: spherical all-electron def2 orbitals, zero core and empty \
    local/projector terms; Z=37-57,72-86: spherical def2 valence orbitals with the def2 ECP \
    bound to them by content hash (local f, s/p/d delta-from-local, actual powers, raw \
    coefficients); Z=58-71 refused";

/// Why lanthanides are refused, quoted in the refusal.
pub(super) const GAP: &str = "Ce-Lu: the def2 ECP published for them (4f in valence) has \
    semilocal projectors through g (l = 4), past the projector ceiling of the native ECP model, \
    so they are not vendored";

pub(super) const SVP: Entry = Entry {
    name: "def2-SVP",
    elements: &ELEMENTS,
    upstream_revision: UPSTREAM,
    license: "BSD-3-Clause",
    citations: CITATIONS,
    data_hash: "543f8e3e40f8c48ccd51b4bd082c20819967ab9cf04ef5679a93b6c31e57a22d",
};

pub(super) const TZVP: Entry = Entry {
    name: "def2-TZVP",
    elements: &ELEMENTS,
    upstream_revision: UPSTREAM,
    license: "BSD-3-Clause",
    citations: CITATIONS,
    data_hash: "a18e74318d9176c233501b66dcc659eeb6ef69bc54d3f129f9a587c3b6d7dbc7",
};

static SVP_DATA: Data = Data {
    all_electron_hash: "blake3:c99e1869271372ebfacbdf05189280442e691bd9e42d48eb8dd26dbdf707b2ce",
    valence_path: "data/ecp/def2-svp-valence.qbas",
    valence_text: include_str!("../../../../data/ecp/def2-svp-valence.qbas"),
    valence_hash: "blake3:d0bd4c314f988ded8e2654a63a639afde4137a1dbf3f228821b5d22a089c2db3",
    ecp_path: "data/ecp/def2-svp.qecp",
    ecp_text: include_str!("../../../../data/ecp/def2-svp.qecp"),
    ecp_hash: "blake3:720d3c821061a2555bb112bcb4e51876d4e549a5b39efa0ff047aece218805c0",
};

static TZVP_DATA: Data = Data {
    all_electron_hash: "blake3:dcfeb68c32d3e1eebae23c995731ce984cf01f04ded278288394fb1004fec320",
    valence_path: "data/ecp/def2-tzvp-valence.qbas",
    valence_text: include_str!("../../../../data/ecp/def2-tzvp-valence.qbas"),
    valence_hash: "blake3:02ae776c82265bee3d265a2c14b8a2c85bfbb365decfe3ef309996f565ae376d",
    ecp_path: "data/ecp/def2-tzvp.qecp",
    ecp_text: include_str!("../../../../data/ecp/def2-tzvp.qecp"),
    ecp_hash: "blake3:de171eb9b3667022a005b97d15adf2bdd2c3b021383eeed2eb210313ba0fee50",
};

/// The embedded pair behind a def2 entry name, if it is one.
pub(super) fn data(name: &str) -> Option<&'static Data> {
    match name {
        "def2-SVP" => Some(&SVP_DATA),
        "def2-TZVP" => Some(&TZVP_DATA),
        _ => None,
    }
}

/// Every embedded valence/ECP file as `(path, contents)`, for the gates.
pub(super) fn files() -> [(&'static str, &'static str); 4] {
    [
        (SVP_DATA.valence_path, SVP_DATA.valence_text),
        (SVP_DATA.ecp_path, SVP_DATA.ecp_text),
        (TZVP_DATA.valence_path, TZVP_DATA.valence_text),
        (TZVP_DATA.ecp_path, TZVP_DATA.ecp_text),
    ]
}

pub(super) fn data_hash(entry: &Entry, data: &Data) -> Result<String> {
    Ok(content_hash(
        &(
            entry.name,
            entry.elements,
            entry.upstream_revision,
            data.all_electron_hash,
            data.valence_hash,
            data.ecp_hash,
            ASSIGNMENT,
            entry.license,
            entry.citations,
        ),
        "embedded-ecp-def2/1",
    )?
    .to_string())
}

/// Verified files a molecule needs. The valence pair is parsed only when a
/// centre has Z ≥ 37, so a light molecule never reads the heavy tables.
pub(super) struct Loaded {
    all_electron: Vec<BasisFile>,
    valence: Option<(BasisFile, EcpSet)>,
}

pub(super) fn load(entry: &Entry, data: &Data, heavy: bool) -> Result<Loaded> {
    if data_hash(entry, data)? != entry.data_hash {
        return Err(invalid("embedded def2 pair identity hash mismatch"));
    }
    let all_electron = crate::library::family_files(entry.name)?;
    if all_electron.len() != 1
        || all_electron[0].stamp()? != data.all_electron_hash
        || all_electron[0].harmonic != Harmonic::Spherical
    {
        return Err(invalid(
            "embedded def2 all-electron file does not match its pair",
        ));
    }
    let valence = if heavy {
        let basis = crate::loader::load_str(data.valence_path, data.valence_text)?;
        let set = ecp_format::load_set_str(data.ecp_path, data.ecp_text)?;
        set.verify_basis(data.valence_path, &basis)?;
        if basis.stamp()? != data.valence_hash
            || set.stamp()? != data.ecp_hash
            || basis.harmonic != Harmonic::Spherical
            || basis.name != entry.name
        {
            return Err(invalid(
                "embedded def2 valence/ECP files do not match their pair",
            ));
        }
        Some((basis, set))
    } else {
        None
    };
    Ok(Loaded {
        all_electron,
        valence,
    })
}

/// Append one centre's shells and its complete potential; returns the
/// replaced core electrons.
pub(super) fn append(
    loaded: &Loaded,
    atom: &Atom,
    index: usize,
    shells: &mut Vec<Shell>,
    potentials: &mut Vec<SemilocalEcp>,
) -> Result<u32> {
    if atom.z <= 36 {
        let file = &loaded.all_electron[0];
        let block = file
            .element(atom.z)
            .ok_or_else(|| invalid("registered def2 element lacks all-electron orbitals"))?;
        file.append_shells(block, index, atom.position, shells)?;
        potentials.push(SemilocalEcp::new(
            LocalEcp::new(atom.z, 0, Vec::new())?,
            Vec::new(),
        )?);
        return Ok(0);
    }
    let (basis, set) = loaded
        .valence
        .as_ref()
        .ok_or_else(|| invalid("def2 valence data was not loaded for a heavy centre"))?;
    let block = basis
        .element(atom.z)
        .ok_or_else(|| invalid("registered def2 element lacks valence orbitals"))?;
    let model = set
        .model(atom.z)
        .ok_or_else(|| invalid("registered def2 element lacks its potential"))?;
    basis.append_shells(block, index, atom.position, shells)?;
    potentials.push(model.clone());
    Ok(model.local().core_electrons())
}

#[cfg(test)]
mod tests;

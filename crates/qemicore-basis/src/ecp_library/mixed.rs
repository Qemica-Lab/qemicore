//! Explicit assignment of existing data, never a fallback or a refitted basis.
use super::{Entry, LocalEcp, Result, SemilocalEcp, Shell, content_hash, invalid};
use crate::format::{BasisFile, Harmonic};
use qemicore_mol::Atom;

const BASIS_HASH: &str = "3280737762aaba30a78d78b5d781d0582fb0676be328f15fdc336ef7fdf9a7e2";
const ASSIGNMENT: &str = "Z=1,2: Cartesian all-electron 6-31G, zero core and empty local/projector terms; Z=11,17,26: complete spherical LANL2DZ orbital/ECP pair";
pub(super) const ENTRY: Entry = Entry {
    name: "LANL2DZ+6-31G",
    elements: &[1, 2, 11, 17, 26],
    upstream_revision: super::REVISION,
    license: "BSD-3-Clause",
    citations: &[
        "doi:10.1063/1.448800",
        "doi:10.1063/1.448975",
        "doi:10.1063/1.1674902",
        "doi:10.1021/acs.jcim.9b00725",
        "doi:10.1002/(SICI)1096-987X(199610)17:13<1571::AID-JCC9>3.0.CO;2-P",
        "doi:10.1021/ci600510j",
    ],
    data_hash: "ad93247ffa04c30ff5a8f50cb0306de97650c2d6251649a2e4494d4afc5e0c1e",
};

fn data_hash() -> Result<String> {
    Ok(content_hash(
        &(
            ENTRY.name,
            ENTRY.elements,
            super::DATA_HASH,
            BASIS_HASH,
            ASSIGNMENT,
            ENTRY.license,
            ENTRY.citations,
        ),
        "embedded-ecp-composite/1",
    )?
    .to_string())
}

pub(super) fn load() -> Result<BasisFile> {
    let file = crate::loader::load_str(
        "embedded mixed 6-31G",
        include_str!("../../../../data/basis/6-31g.qbas"),
    )?;
    if file.content_hash()?.to_string() != BASIS_HASH
        || file.harmonic != Harmonic::Cartesian
        || data_hash()? != ENTRY.data_hash
    {
        return Err(invalid("embedded composite assignment/basis hash mismatch"));
    }
    Ok(file)
}

pub(super) fn append(
    file: &BasisFile,
    atom: &Atom,
    index: usize,
    shells: &mut Vec<Shell>,
    potentials: &mut Vec<SemilocalEcp>,
) -> Result<()> {
    let block = file
        .elements
        .iter()
        .find(|e| e.z == atom.z)
        .ok_or_else(|| invalid("registered light element lacks orbital data"))?;
    for shell in &block.shells {
        shells.push(Shell::new(
            shell.l,
            shell.exponents.clone(),
            &shell.coefficients,
            atom.position,
            index,
        )?);
    }
    potentials.push(SemilocalEcp::new(
        LocalEcp::new(atom.z, 0, Vec::new())?,
        Vec::new(),
    )?);
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn composite_identity_pins_assignment_components_and_attribution() {
        assert_eq!(super::data_hash().unwrap(), super::ENTRY.data_hash);
        super::load().unwrap();
    }
}

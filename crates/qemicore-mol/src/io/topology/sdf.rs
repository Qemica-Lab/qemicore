use super::{Structure, integer, invalid, unsupported, zero};
use crate::{
    io::column,
    topology::{Bond, MAX_ATOMS, Topology},
};
use qemicore_common::Result;

// H-Ar isotope reference masses for the legacy mass-difference convention.
// Element identity reaches Rn, but isotope data stop at Ar: a K-Rn isotope
// (M  ISO or a nonzero mass difference) is refused by name, not inferred.
const MASS: [i32; 18] = [
    1, 4, 7, 9, 11, 12, 14, 16, 19, 20, 23, 24, 27, 28, 31, 32, 35, 40,
];

const ISOTOPE_BEYOND_AR: &str =
    "SDF isotope on an element past argon: isotope data beyond Ar not vendored";

pub(super) fn parse(
    text: &str,
    charge: i32,
    mult: u32,
    charges: &[i8],
    isotopes: &[u16],
) -> Result<Structure> {
    if crate::io::v3000::has_version(text) {
        return crate::io::v3000::parse(text, charge, mult, charges, isotopes);
    }
    let lines: Vec<_> = text.lines().take_while(|l| l.trim() != "$$$$").collect();
    let counts = lines
        .get(3)
        .ok_or_else(|| invalid(4, "missing counts line"))?;
    crate::io::require_ascii(counts, 4, "molfile")?;
    let n: usize = integer(column(counts, 1, 3), 4, "atom count")?;
    let nb: usize = integer(column(counts, 4, 6), 4, "bond count")?;
    if n == 0 || n > MAX_ATOMS || nb > n * (n - 1) / 2 {
        return Err(invalid(
            4,
            "invalid atom/bond count for a 256-atom simple graph",
        ));
    }
    for (a, b, name) in [
        (7, 9, "atom lists"),
        (13, 15, "chiral flag"),
        (16, 18, "stext entries"),
    ] {
        zero(column(counts, a, b), 4, name)?;
    }
    let properties = 4 + n + nb;
    if lines.len() <= properties {
        return Err(invalid(properties + 1, "missing property block/M END"));
    }
    let end = lines
        .iter()
        .enumerate()
        .skip(properties)
        .find(|(_, l)| l.trim_end() == "M  END")
        .map(|(i, _)| i)
        .ok_or_else(|| invalid(properties + 1, "missing M END"))?;
    for (i, line) in lines[..=end].iter().enumerate() {
        crate::io::require_ascii(line, i + 1, "molfile")?;
    }
    let mut formal = vec![0_i8; n];
    let mut masses = None;
    let mut seen_charge = vec![false; n];
    let mut seen_mass = vec![false; n];
    for (i, line) in lines.iter().enumerate().take(end).skip(properties) {
        if line.trim().is_empty() {
            continue;
        }
        match column(line, 1, 6) {
            "M  CHG" => labels(line, i + 1, &mut formal, &mut seen_charge)?,
            "M  ISO" => labels(
                line,
                i + 1,
                masses.get_or_insert_with(|| vec![0_u16; n]),
                &mut seen_mass,
            )?,
            _ => {
                return Err(unsupported(&format!(
                    "SDF property at line {}: only M CHG and M ISO are represented",
                    i + 1
                )));
            }
        }
    }
    if formal.iter().any(|&q| !(-15..=15).contains(&q)) {
        return Err(invalid(0, "SDF formal charges must be in -15..=15"));
    }
    // Existing geometry semantics (including legacy-only charge-code refusal)
    // remain shared with ordinary SDF jobs.
    let length: usize = text.split_inclusive('\n').take(end + 1).map(str::len).sum();
    let molecule = crate::io::sdf::parse(&text[..length], charge, mult)?;
    if let Some(masses) = &masses {
        for (i, &mass) in masses.iter().enumerate() {
            if !seen_mass[i] {
                continue;
            }
            let reference = MASS
                .get((molecule.atoms[i].z as usize).wrapping_sub(1))
                .ok_or_else(|| unsupported(ISOTOPE_BEYOND_AR))?;
            if mass == 0 || !(-18..=12).contains(&(i32::from(mass) - reference)) {
                return Err(invalid(
                    0,
                    "M ISO requires positive masses within the CTfile isotope range",
                ));
            }
        }
    }
    let atom_masses = atom_labels(&lines[4..4 + n], &molecule)?;
    let masses = masses.unwrap_or(atom_masses);
    if (!charges.is_empty() && charges != formal) || (!isotopes.is_empty() && isotopes != masses) {
        return Err(invalid(
            0,
            "caller labels disagree with SDF formal charges or isotopes",
        ));
    }
    let bonds = lines[4 + n..properties]
        .iter()
        .enumerate()
        .map(|(i, line)| bond(line, 5 + n + i, n))
        .collect::<Result<Vec<_>>>()?;
    let topology = Topology::new(&molecule, &bonds, &formal, &masses)?;
    Ok(Structure { molecule, topology })
}

fn labels<T: Copy + std::str::FromStr>(
    line: &str,
    number: usize,
    values: &mut [T],
    seen: &mut [bool],
) -> Result<()> {
    let fields: Vec<_> = line[6..].split_whitespace().collect();
    let count: usize = integer(
        fields.first().copied().unwrap_or(""),
        number,
        "property count",
    )?;
    if !(1..=8).contains(&count) || fields.len() != 1 + 2 * count {
        return Err(invalid(number, "property requires 1..=8 index/value pairs"));
    }
    for pair in fields[1..].chunks_exact(2) {
        let index: usize = integer(pair[0], number, "property atom index")?;
        if index == 0 || index > values.len() || seen[index - 1] {
            return Err(invalid(
                number,
                "property atom index is out of range or repeated",
            ));
        }
        seen[index - 1] = true;
        values[index - 1] = integer(pair[1], number, "property value")?;
    }
    Ok(())
}

fn atom_labels(lines: &[&str], mol: &crate::Molecule) -> Result<Vec<u16>> {
    // Most abundant isotope masses for H-Ar, as required by the legacy mass
    // difference convention. These are labels, not masses used by dynamics.
    lines
        .iter()
        .enumerate()
        .map(|(i, line)| {
            let number = i + 5;
            for (a, b, name) in [
                (40, 42, "atom parity"),
                (43, 45, "query H count"),
                (46, 48, "stereo care"),
                (49, 51, "marked valence"),
                (52, 54, "H0 designation"),
                (61, 63, "atom mapping"),
                (64, 66, "inversion/retention"),
                (67, 69, "exact-change flag"),
            ] {
                zero(column(line, a, b), number, name)?;
            }
            let field = column(line, 35, 36).trim();
            let delta: i32 = if field.is_empty() {
                0
            } else {
                integer(field, number, "mass difference")?
            };
            if !(-3..=4).contains(&delta) {
                return Err(invalid(number, "mass difference must be -3..=4"));
            }
            if delta == 0 {
                return Ok(0);
            }
            let z = mol.atoms[i].z as usize;
            let mass = MASS
                .get(z.wrapping_sub(1))
                .ok_or_else(|| unsupported(ISOTOPE_BEYOND_AR))?
                + delta;
            u16::try_from(mass).map_err(|_| invalid(number, "invalid isotope mass"))
        })
        .collect()
}

fn bond(line: &str, number: usize, n: usize) -> Result<Bond> {
    let mut atoms = [0; 2];
    for (slot, first) in atoms.iter_mut().zip([1, 4]) {
        let index: usize = integer(column(line, first, first + 2), number, "bond endpoint")?;
        if index == 0 || index > n {
            return Err(invalid(number, "bond endpoint out of range"));
        }
        *slot = index - 1;
    }
    let order: u8 = integer(column(line, 7, 9), number, "bond order")?;
    if !(1..=4).contains(&order) {
        return Err(unsupported(
            "query/unknown SDF bond orders are not chemical bonds",
        ));
    }
    for (a, b, name) in [
        (10, 12, "bond stereo"),
        (16, 18, "bond topology query"),
        (19, 21, "reacting center"),
    ] {
        zero(column(line, a, b), number, name)?;
    }
    Ok(Bond { atoms, order })
}

//! Bounded shared V3000 geometry/graph reader.
//!
//! Original implementation against a bounded V3000 reader contract, after a review of the
//! format syntax reference and of the scoped rights.
//! No external parser code, fixtures, dependencies or runtime resources.

mod records;
#[cfg(test)]
mod tests;

use super::{at_line, topology::Structure};
use crate::{
    Molecule,
    geometry::Point,
    molecule::Atom,
    topology::{Bond, MAX_ATOMS, Topology},
};
use qemicore_common::{QError, Result};
use records::{Record, Records};
use std::collections::{BTreeMap, BTreeSet};

// Only version dispatch, never a replacement for complete record validation.
// A malformed/non-ASCII header still reaches the legacy reader's typed refusal.
pub(super) fn has_version(text: &str) -> bool {
    text.lines().nth(3).is_some_and(|line| {
        line.is_ascii()
            && super::column(line, 34, 39)
                .trim()
                .eq_ignore_ascii_case("V3000")
    })
}

pub(super) fn parse(
    text: &str,
    charge: i32,
    multiplicity: u32,
    charges: &[i8],
    isotopes: &[u16],
) -> Result<Structure> {
    let mut records = Records::new(text)?;
    records.next()?.expect(&["BEGIN", "CTAB"])?;
    let (n, nb) = counts(&records.next()?)?;
    records.next()?.expect(&["BEGIN", "ATOM"])?;
    let mut atoms = Vec::with_capacity(n);
    let mut formal = Vec::with_capacity(n);
    let mut masses = Vec::with_capacity(n);
    let mut indices = BTreeMap::new();
    for index in 0..n {
        let record = records.next()?;
        let (id, atom, q, mass) = atom(&record)?;
        if indices.insert(id, index).is_some() {
            return Err(invalid(record.line, "repeated atom identifier"));
        }
        atoms.push(atom);
        formal.push(q);
        masses.push(mass);
    }
    records.next()?.expect(&["END", "ATOM"])?;
    let mut bonds = Vec::with_capacity(nb);
    let mut ids = BTreeSet::new();
    let mut after_atoms = records.next()?;
    if nb != 0 || after_atoms.matches(&["BEGIN", "BOND"]) {
        after_atoms.expect(&["BEGIN", "BOND"])?;
        for _ in 0..nb {
            let record = records.next()?;
            let (id, bond) = bond(&record, &indices)?;
            if !ids.insert(id) {
                return Err(invalid(record.line, "repeated bond identifier"));
            }
            bonds.push(bond);
        }
        records.next()?.expect(&["END", "BOND"])?;
        after_atoms = records.next()?;
    }
    after_atoms.expect(&["END", "CTAB"])?;
    records.finish()?;
    if (!charges.is_empty() && charges != formal) || (!isotopes.is_empty() && isotopes != masses) {
        return Err(invalid(
            0,
            "caller labels disagree with V3000 charges or isotopes",
        ));
    }
    let molecule = Molecule::new(atoms, charge, multiplicity)?;
    let topology = Topology::new(&molecule, &bonds, &formal, &masses)?;
    Ok(Structure { molecule, topology })
}

fn counts(record: &Record) -> Result<(usize, usize)> {
    let f = &record.fields;
    if f.len() != 6 || !f[0].eq_ignore_ascii_case("COUNTS") {
        return Err(unsupported(
            record.line,
            "expected COUNTS with five values and no extensions",
        ));
    }
    let n: usize = number(&f[1], record.line, "atom count")?;
    let nb: usize = number(&f[2], record.line, "bond count")?;
    if n == 0 || n > MAX_ATOMS || nb > n * (n - 1) / 2 {
        return Err(invalid(record.line, "expected a 1..=256 atom simple graph"));
    }
    for value in &f[3..] {
        zero(value, record.line, "Sgroups, 3D constraints and chirality")?;
    }
    Ok((n, nb))
}

fn atom(record: &Record) -> Result<(usize, Atom, i8, u16)> {
    let f = &record.fields;
    if f.len() < 6 {
        return Err(invalid(
            record.line,
            "atom requires identifier, element, x y z and mapping",
        ));
    }
    let id = identifier(&f[0], record.line)?;
    if matches!(
        f[1].to_ascii_uppercase().as_str(),
        "A" | "Q" | "R#" | "*" | "NOT"
    ) || f[1].contains(['[', ']'])
    {
        return Err(unsupported(
            record.line,
            "query/R-group atoms are not represented",
        ));
    }
    let position = Point::angstrom(
        number(&f[2], record.line, "x coordinate")?,
        number(&f[3], record.line, "y coordinate")?,
        number(&f[4], record.line, "z coordinate")?,
    );
    let atom = Atom::new(&f[1], position).map_err(|e| at_line(e, record.line))?;
    zero(&f[5], record.line, "atom mapping")?;
    let mut charge = 0;
    let mut mass = 0;
    for (key, value) in attributes(&f[6..], record.line)? {
        match key.as_str() {
            "CHG" => {
                charge = number(value, record.line, "formal charge")?;
                if !(-15..=15).contains(&charge) {
                    return Err(invalid(record.line, "formal charge must be in -15..=15"));
                }
            }
            "MASS" => {
                mass = number(value, record.line, "integer isotope mass number")?;
                if u32::from(mass) < atom.z {
                    return Err(invalid(
                        record.line,
                        "explicit isotope mass number must be at least Z",
                    ));
                }
            }
            "RAD" | "CFG" | "VAL" | "HCOUNT" | "STBOX" | "INVRET" | "EXACHG" | "SUBST"
            | "UNSAT" | "RBCNT" => zero(value, record.line, &key)?,
            _ => {
                return Err(unsupported(
                    record.line,
                    &format!("atom attribute {key} is not represented"),
                ));
            }
        }
    }
    Ok((id, atom, charge, mass))
}

fn bond(record: &Record, indices: &BTreeMap<usize, usize>) -> Result<(usize, Bond)> {
    let f = &record.fields;
    if f.len() < 4 {
        return Err(invalid(
            record.line,
            "bond requires identifier, type and two endpoints",
        ));
    }
    let id = identifier(&f[0], record.line)?;
    let order = number(&f[1], record.line, "bond type")?;
    if !(1..=4).contains(&order) {
        return Err(unsupported(
            record.line,
            "only explicit bond types 1..=4 are represented",
        ));
    }
    let mut atoms = [0; 2];
    for (slot, token) in atoms.iter_mut().zip(&f[2..4]) {
        let endpoint = identifier(token, record.line)?;
        *slot = *indices
            .get(&endpoint)
            .ok_or_else(|| invalid(record.line, "unknown bond endpoint"))?;
    }
    for (key, value) in attributes(&f[4..], record.line)? {
        match key.as_str() {
            "CFG" | "TOPO" | "RXCTR" | "STBOX" => zero(value, record.line, &key)?,
            _ => {
                return Err(unsupported(
                    record.line,
                    &format!("bond attribute {key} is not represented"),
                ));
            }
        }
    }
    Ok((id, Bond { atoms, order }))
}

fn attributes(fields: &[String], line: usize) -> Result<Vec<(String, &str)>> {
    let mut seen = BTreeSet::new();
    fields
        .iter()
        .map(|field| {
            let (key, value) = field
                .split_once('=')
                .ok_or_else(|| invalid(line, "expected KEY=value"))?;
            let key = key.to_ascii_uppercase();
            if key.is_empty() || value.is_empty() || !seen.insert(key.clone()) {
                return Err(invalid(line, "empty or repeated attribute"));
            }
            Ok((key, value))
        })
        .collect()
}

fn identifier(text: &str, line: usize) -> Result<usize> {
    let id = number(text, line, "identifier")?;
    if id == 0 {
        return Err(invalid(line, "identifiers must be positive"));
    }
    Ok(id)
}

fn number<T: std::str::FromStr>(text: &str, line: usize, what: &str) -> Result<T> {
    text.parse()
        .map_err(|_| invalid(line, &format!("invalid {what}: {text:?}")))
}

fn zero(text: &str, line: usize, what: &str) -> Result<()> {
    if number::<i32>(text, line, what)? != 0 {
        return Err(unsupported(
            line,
            &format!("nonzero {what} is not represented"),
        ));
    }
    Ok(())
}

fn invalid(line: usize, message: &str) -> QError {
    QError::InvalidInput {
        field: format!("mol.geom.v3000:line {line}"),
        message: message.into(),
    }
}

fn unsupported(line: usize, message: &str) -> QError {
    QError::Unsupported {
        what: format!("V3000 line {line}: {message}"),
        hint: Some(
            "provide an explicit H-Rn connectivity-only structure without unrepresented chemistry"
                .into(),
        ),
    }
}

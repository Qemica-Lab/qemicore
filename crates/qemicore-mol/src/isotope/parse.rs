use super::{ENTRY_COUNT, Isotope, SourceTable};
use qemicore_common::{QError, Result};

const HEADER: &str = "atomic_number,symbol,mass_number,mass_u,uncertainty_u,source_table,source_page,mass_micro_u,uncertainty_micro_u";
const SELECTED: [&[u16]; 18] = [
    &[1, 2, 3],
    &[3, 4],
    &[6, 7],
    &[9],
    &[10, 11],
    &[12, 13, 14],
    &[14, 15],
    &[16, 17, 18],
    &[19],
    &[20, 21, 22],
    &[23],
    &[24, 25, 26],
    &[27],
    &[28, 29, 30],
    &[31],
    &[32, 33, 34, 36],
    &[35, 37],
    &[36, 38, 40],
];

pub(super) fn entries(data: &str) -> Result<[Isotope; ENTRY_COUNT]> {
    let mut lines = data.lines();
    if lines.next() != Some(HEADER) {
        return Err(corrupt());
    }
    let placeholder = Isotope {
        atomic_number: 0,
        symbol: "",
        mass_number: 0,
        mass_u: 0.0,
        uncertainty_u: 0.0,
        source_table: SourceTable::I,
        source_page: 0,
    };
    let mut entries = [placeholder; ENTRY_COUNT];
    let mut previous = (0, 0);
    for entry in &mut entries {
        *entry = row(lines.next().ok_or_else(corrupt)?)?;
        let key = (entry.atomic_number, entry.mass_number);
        if key <= previous {
            return Err(corrupt());
        }
        previous = key;
    }
    if lines.next().is_some() {
        return Err(corrupt());
    }
    Ok(entries)
}

fn row(line: &str) -> Result<Isotope> {
    let mut columns = line.split(',');
    let mut fields = [""; 9];
    for field in &mut fields {
        *field = columns.next().ok_or_else(corrupt)?;
    }
    if columns.next().is_some() {
        return Err(corrupt());
    }
    let z: u32 = fields[0].parse().map_err(|_| corrupt())?;
    let a: u16 = fields[2].parse().map_err(|_| corrupt())?;
    let symbol = crate::element::symbol(z).map_err(|_| corrupt())?;
    if symbol != fields[1]
        || !SELECTED
            .get(z as usize - 1)
            .is_some_and(|list| list.contains(&a))
    {
        return Err(corrupt());
    }
    for (units, micro) in [(fields[3], fields[7]), (fields[4], fields[8])] {
        let u = decimal(units).ok_or_else(corrupt)?;
        let micro_u = decimal(micro).ok_or_else(corrupt)?;
        if u.checked_mul(1_000_000) != Some(micro_u) {
            return Err(corrupt());
        }
    }
    let mass_u: f64 = fields[3].parse().map_err(|_| corrupt())?;
    let uncertainty_u: f64 = fields[4].parse().map_err(|_| corrupt())?;
    if !mass_u.is_finite()
        || (mass_u - f64::from(a)).abs() >= 0.1
        || !uncertainty_u.is_finite()
        || !(0.0..1.0).contains(&uncertainty_u)
        || ((uncertainty_u == 0.0) != ((z, a) == (6, 12)))
        || ((z, a) == (6, 12) && mass_u.to_bits() != 12.0_f64.to_bits())
    {
        return Err(corrupt());
    }
    let source_page = fields[6]
        .strip_prefix("030003-")
        .and_then(|page| page.parse::<u8>().ok())
        .ok_or_else(corrupt)?;
    let source_table = match (fields[5], source_page) {
        ("A", 2) => SourceTable::A,
        ("I", 6..=12) => SourceTable::I,
        _ => return Err(corrupt()),
    };
    Ok(Isotope {
        atomic_number: z,
        symbol,
        mass_number: a,
        mass_u,
        uncertainty_u,
        source_table,
        source_page,
    })
}

/// Nonnegative plain decimal as an exact integer in units of 10^-18. Fixed
/// precision bounds checked arithmetic; signs, exponents and source '#' marks
/// are not part of the adopted printed-data format.
fn decimal(text: &str) -> Option<u128> {
    let (integer, fraction) = text.split_once('.')?;
    if integer.is_empty()
        || fraction.is_empty()
        || fraction.len() > 18
        || !integer
            .bytes()
            .chain(fraction.bytes())
            .all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let whole: u128 = integer.parse().ok()?;
    let tail: u128 = fraction.parse().ok()?;
    let digits = u32::try_from(fraction.len()).ok()?;
    whole
        .checked_mul(10_u128.pow(18))?
        .checked_add(tail.checked_mul(10_u128.pow(18 - digits))?)
}

fn corrupt() -> QError {
    QError::Internal {
        location: "isotope::entries".into(),
        message: "invalid bundled AME2020 isotope artifact".into(),
    }
}

use super::{Abundance, ENTRY_COUNT};
use qemicore_common::{QError, Result};

const HEADER: &str =
    "atomic_number,symbol,mass_number,abundance_percent,uncertainty_digits,source_page";
// Exact versioned coverage and printed pages, not an approximate Z/A range.
const SELECTED: [(u32, u16, u8); ENTRY_COUNT] = [
    (1, 1, 20),
    (1, 2, 20),
    (2, 3, 20),
    (2, 4, 20),
    (3, 6, 20),
    (3, 7, 20),
    (4, 9, 21),
    (5, 10, 21),
    (5, 11, 22),
    (6, 12, 22),
    (6, 13, 22),
    (7, 14, 23),
    (7, 15, 23),
    (8, 16, 23),
    (8, 17, 23),
    (8, 18, 24),
    (9, 19, 24),
    (10, 20, 24),
    (10, 21, 25),
    (10, 22, 25),
    (11, 23, 26),
    (12, 24, 26),
    (12, 25, 26),
    (12, 26, 27),
    (13, 27, 27),
    (14, 28, 28),
    (14, 29, 28),
    (14, 30, 28),
    (15, 31, 29),
    (16, 32, 29),
    (16, 33, 30),
    (16, 34, 30),
    (16, 36, 31),
    (17, 35, 30),
    (17, 37, 31),
    (18, 36, 31),
    (18, 38, 32),
    (18, 40, 33),
];

pub(super) fn entries(data: &str) -> Result<[Abundance; ENTRY_COUNT]> {
    let mut lines = data.lines();
    if lines.next() != Some(HEADER) {
        return Err(corrupt());
    }
    let placeholder = Abundance {
        atomic_number: 0,
        symbol: "",
        mass_number: 0,
        percent: 0.0,
        uncertainty_percent: None,
        source_page: 0,
    };
    let mut entries = [placeholder; ENTRY_COUNT];
    for (entry, expected) in entries.iter_mut().zip(SELECTED) {
        *entry = row(lines.next().ok_or_else(corrupt)?, expected)?;
    }
    if lines.next().is_some() {
        return Err(corrupt());
    }
    Ok(entries)
}

fn row(line: &str, expected: (u32, u16, u8)) -> Result<Abundance> {
    let mut columns = line.split(',');
    let mut fields = [""; 6];
    for field in &mut fields {
        *field = columns.next().ok_or_else(corrupt)?;
    }
    if columns.next().is_some() {
        return Err(corrupt());
    }
    let z = integer(fields[0]).ok_or_else(corrupt)?;
    let a = integer(fields[2]).ok_or_else(corrupt)?;
    let page = fields[5]
        .strip_prefix("030001-")
        .and_then(integer)
        .ok_or_else(corrupt)?;
    if (z, a, page) != (expected.0, u32::from(expected.1), u32::from(expected.2)) {
        return Err(corrupt());
    }
    let symbol = crate::element::symbol(z).map_err(|_| corrupt())?;
    if fields[1] != symbol {
        return Err(corrupt());
    }
    let (percent, scale) = decimal(fields[3]).ok_or_else(corrupt)?;
    if !(0.0 < percent && percent <= 100.0) {
        return Err(corrupt());
    }
    let monoisotopic = matches!(z, 4 | 9 | 11 | 13 | 15);
    let uncertainty_percent = if monoisotopic {
        if fields[3] != "100" || !fields[4].is_empty() {
            return Err(corrupt());
        }
        None
    } else {
        let digits = integer(fields[4]).filter(|&n| n > 0).ok_or_else(corrupt)?;
        let uncertainty = f64::from(digits) / f64::from(scale);
        if uncertainty > 100.0 || percent >= 100.0 {
            return Err(corrupt());
        }
        Some(uncertainty)
    };
    Ok(Abundance {
        atomic_number: z,
        symbol,
        mass_number: expected.1,
        percent,
        uncertainty_percent,
        source_page: expected.2,
    })
}

fn integer(text: &str) -> Option<u32> {
    if text.is_empty()
        || (text.len() > 1 && text.starts_with('0'))
        || !text.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    text.parse().ok()
}

// At most six fractional digits, no signs/exponents/estimated-value markers.
// Integer arithmetic defines the decimal scale used by ENSDF uncertainties.
fn decimal(text: &str) -> Option<(f64, u32)> {
    let (whole, fraction) = text.split_once('.').unwrap_or((text, ""));
    let whole = integer(whole)?;
    if (text.contains('.') && fraction.is_empty())
        || fraction.len() > 6
        || !fraction.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let scale = 10_u32.pow(u32::try_from(fraction.len()).ok()?);
    let tail = if fraction.is_empty() {
        0
    } else {
        fraction.parse().ok()?
    };
    let numerator = whole.checked_mul(scale)?.checked_add(tail)?;
    Some((f64::from(numerator) / f64::from(scale), scale))
}

fn corrupt() -> QError {
    QError::Internal {
        location: "isotope::abundance::entries".into(),
        message: "invalid bundled NUBASE2020 abundance artifact".into(),
    }
}

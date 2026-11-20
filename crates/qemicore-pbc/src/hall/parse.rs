//! Bounded table parsing and exact affine-group validation.
use super::{
    Centering, ENTRY_COUNT, Entry, ExactOperation, Metadata, OPERATION_COUNT, PRODUCT_COUNT,
};
use crate::{lattice::invalid, symmetry::Operation};
use qemicore_common::{Result, ctx::Ctx};
use std::collections::BTreeSet;

const HEADER: &str = "hall_index\tinternational_number\thall_symbol\tchoice\tinternational_short\tinternational_full\tcentering\tpoint_group_index\tencoded_operations";

pub(super) fn entries<'data>(ctx: &Ctx, text: &'data str) -> Result<Vec<Entry<'data>>> {
    if text.len() > 100_000 || !text.starts_with("# qemicore.hall-reference/1\n") {
        return Err(invalid("hall.table", "unexpected size or schema"));
    }
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    if lines.next() != Some(HEADER) {
        return Err(invalid("hall.table", "unexpected field header"));
    }
    let mut entries = Vec::with_capacity(ENTRY_COUNT);
    let mut numbers = [false; 230];
    let mut operations = 0;
    let mut products = 0;
    for line in lines {
        ctx.check_cancelled()?;
        if entries.len() == ENTRY_COUNT {
            return Err(invalid("hall.table", "too many entries"));
        }
        let entry = entry(ctx, line)?;
        if usize::from(entry.metadata.hall_index) != entries.len() + 1 {
            return Err(invalid("hall.table", "noncontiguous Hall indices"));
        }
        numbers[usize::from(entry.metadata.international_number - 1)] = true;
        operations += entry.operations.len();
        if operations > OPERATION_COUNT {
            return Err(invalid("hall.table", "too many operations"));
        }
        products += validate(ctx, &entry)?;
        entries.push(entry);
        ctx.progress(
            Some(entries.len() as u64),
            None,
            Some(entries.len() as f64 / ENTRY_COUNT as f64),
        );
    }
    if entries.len() != ENTRY_COUNT
        || operations != OPERATION_COUNT
        || products != PRODUCT_COUNT
        || numbers.contains(&false)
    {
        return Err(invalid("hall.table", "incomplete reference coverage"));
    }
    Ok(entries)
}

fn entry<'data>(ctx: &Ctx, line: &'data str) -> Result<Entry<'data>> {
    let mut fields = line.split('\t');
    let mut next = || {
        fields
            .next()
            .ok_or_else(|| invalid("hall.table", "missing field"))
    };
    let hall_index = number(next()?, 530)?;
    let international_number = number(next()?, 230)?;
    let hall_symbol = label(next()?, false)?;
    let choice = label(next()?, true)?;
    let international_short = label(next()?, false)?;
    let international_full = label(next()?, false)?;
    let source_centering = next()?;
    let point_group_index = u8::try_from(number(next()?, 32)?)
        .map_err(|_| invalid("hall.table", "point-group index overflow"))?;
    let encoded = next()?;
    if fields.next().is_some() {
        return Err(invalid("hall.table", "extra field"));
    }
    let count = encoded.split(',').count();
    if count > 192 {
        return Err(invalid(
            "hall.operations",
            "more than 192 reference operations",
        ));
    }
    let mut operations = Vec::with_capacity(count);
    for code in encoded.split(',') {
        ctx.check_cancelled()?;
        let code = code
            .parse()
            .map_err(|_| invalid("hall.operations", "invalid packed integer"))?;
        operations.push(decode(code)?);
    }
    let centering = infer_centering(&operations, hall_symbol, source_centering)?;
    Ok(Entry {
        metadata: Metadata {
            hall_index,
            international_number,
            hall_symbol,
            choice,
            international_short,
            international_full,
            centering,
            source_centering,
            point_group_index,
        },
        operations,
    })
}

fn number(text: &str, maximum: u16) -> Result<u16> {
    let n = text
        .parse::<u16>()
        .map_err(|_| invalid("hall.table", "invalid index"))?;
    if n == 0 || n > maximum {
        return Err(invalid("hall.table", "index out of range"));
    }
    Ok(n)
}

fn label(text: &str, empty: bool) -> Result<&str> {
    if (!empty && text.is_empty())
        || text.len() > 64
        || !text.is_ascii()
        || text.bytes().any(|b| b.is_ascii_control())
    {
        return Err(invalid("hall.table", "invalid reference label"));
    }
    Ok(text)
}

pub(super) fn decode(code: u32) -> Result<ExactOperation> {
    if code >= 34_012_224 {
        return Err(invalid("hall.operations", "packed integer out of range"));
    }
    let code = i32::try_from(code).map_err(|_| invalid("hall.operations", "integer overflow"))?;
    let mut rotation = [[0; 3]; 3];
    let mut r = code % 19_683;
    for value in rotation.iter_mut().flatten().rev() {
        *value = r % 3 - 1;
        r /= 3;
    }
    let mut translation_twelfths = [0; 3];
    let mut t = code / 19_683;
    for value in translation_twelfths.iter_mut().rev() {
        *value = t % 12;
        t /= 12;
    }
    let [a, b, c] = rotation;
    let det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0]);
    if det != 1 && det != -1 {
        return Err(invalid("hall.operations", "nonunimodular rotation"));
    }
    Ok(ExactOperation {
        rotation,
        translation_twelfths,
    })
}

fn validate(ctx: &Ctx, entry: &Entry<'_>) -> Result<usize> {
    let ops: BTreeSet<_> = entry.operations.iter().copied().collect();
    let identity = ExactOperation {
        rotation: Operation::IDENTITY.rotation,
        translation_twelfths: [0; 3],
    };
    if ops.len() != entry.operations.len() || !ops.contains(&identity) {
        return Err(invalid("hall.operations", "duplicates or missing identity"));
    }
    let translations: BTreeSet<_> = ops
        .iter()
        .filter(|o| o.rotation == identity.rotation)
        .map(|o| o.translation_twelfths)
        .collect();
    if translations != centers(entry.metadata.centering) {
        return Err(invalid(
            "hall.operations",
            "centering label disagrees with translations",
        ));
    }
    for a in &ops {
        for b in &ops {
            ctx.check_cancelled()?;
            let rotation = std::array::from_fn(|i| {
                std::array::from_fn(|j| (0..3).map(|k| a.rotation[i][k] * b.rotation[k][j]).sum())
            });
            let translation_twelfths = std::array::from_fn(|i| {
                (a.translation_twelfths[i]
                    + (0..3)
                        .map(|k| a.rotation[i][k] * b.translation_twelfths[k])
                        .sum::<i32>())
                .rem_euclid(12)
            });
            if !ops.contains(&ExactOperation {
                rotation,
                translation_twelfths,
            }) {
                return Err(invalid("hall.operations", "reference group is not closed"));
            }
        }
    }
    Ok(ops.len() * ops.len())
}

fn centers(centering: Centering) -> BTreeSet<[i32; 3]> {
    let mut set = BTreeSet::from([[0; 3]]);
    match centering {
        Centering::P => {}
        Centering::A => {
            set.insert([0, 6, 6]);
        }
        Centering::B => {
            set.insert([6, 0, 6]);
        }
        Centering::C => {
            set.insert([6, 6, 0]);
        }
        Centering::I => {
            set.insert([6, 6, 6]);
        }
        Centering::F => {
            set.extend([[0, 6, 6], [6, 0, 6], [6, 6, 0]]);
        }
        Centering::R => {
            set.extend([[8, 4, 4], [4, 8, 8]]);
        }
    }
    set
}

fn infer_centering(operations: &[ExactOperation], hall: &str, source: &str) -> Result<Centering> {
    let translations: BTreeSet<_> = operations
        .iter()
        .filter(|o| o.rotation == Operation::IDENTITY.rotation)
        .map(|o| o.translation_twelfths)
        .collect();
    // The upstream internal enum has no B_FACE entries: all forty B settings
    // record PRIMITIVE there. Retain that field, but derive physical centering
    // from the exact translation subgroup and require its Hall symbol too.
    for (centering, symbol, source_label) in [
        (Centering::P, b'P', "PRIMITIVE"),
        (Centering::A, b'A', "A_FACE"),
        (Centering::B, b'B', "PRIMITIVE"),
        (Centering::C, b'C', "C_FACE"),
        (Centering::I, b'I', "BODY"),
        (Centering::F, b'F', "FACE"),
        (Centering::R, b'R', "R_CENTER"),
    ] {
        if translations == centers(centering) {
            if hall.strip_prefix('-').unwrap_or(hall).as_bytes().first() != Some(&symbol)
                || source != source_label
            {
                return Err(invalid(
                    "hall.table",
                    "centering metadata disagrees with exact translations",
                ));
            }
            return Ok(centering);
        }
    }
    Err(invalid(
        "hall.operations",
        "unrecognized exact centering translations",
    ))
}

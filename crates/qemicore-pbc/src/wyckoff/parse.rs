//! Bounded parsing and exact symbolic group-action checks; no numeric fitting.
use super::{POSITION_COUNT, PRODUCT_COUNT, Position, SETTING_COUNT};
use crate::{hall, lattice::invalid};
use qemicore_common::{Result, ctx::Ctx};
use std::collections::BTreeSet;

const HEADER: &str = "hall_index\tletter\tmultiplicity\tsite_symmetry\tencoded_coordinate";
type Parsed<'a> = (Vec<Position<'a>>, [usize; SETTING_COUNT + 1]);

pub(super) fn positions<'a>(
    ctx: &Ctx,
    hall: &hall::Catalogue<'_>,
    text: &'a str,
) -> Result<Parsed<'a>> {
    if text.len() > 150_000 || !text.starts_with("# qemicore.wyckoff-reference/1\n") {
        return Err(invalid("wyckoff.table", "unexpected size or schema"));
    }
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    if lines.next() != Some(HEADER) {
        return Err(invalid("wyckoff.table", "unexpected field header"));
    }
    let mut positions = Vec::with_capacity(POSITION_COUNT);
    let mut offsets = [0; SETTING_COUNT + 1];
    let mut current = 0;
    let mut products = 0;
    let mut ranks = [0; 4];
    for line in lines {
        ctx.check_cancelled()?;
        if positions.len() == POSITION_COUNT {
            return Err(invalid("wyckoff.table", "too many positions"));
        }
        let p = position(line)?;
        let index = usize::from(p.hall_index);
        if index != current {
            if index != current + 1 {
                return Err(invalid("wyckoff.table", "noncontiguous Hall indices"));
            }
            offsets[current] = positions.len();
            if current != 0 {
                check_letters(&positions[offsets[current - 1]..])?;
            }
            current = index;
            let group = hall.entry(p.hall_index)?;
            if p.coefficients != [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
                || p.translation_twenty_fourths != [0; 3]
                || usize::from(p.multiplicity) != group.operations().len()
            {
                return Err(invalid("wyckoff.table", "missing general position"));
            }
        }
        products += validate_orbit(ctx, &p, hall.entry(p.hall_index)?)?;
        ranks[usize::from(p.rank)] += 1;
        positions.push(p);
        ctx.progress(
            Some(positions.len() as u64),
            None,
            Some(positions.len() as f64 / POSITION_COUNT as f64),
        );
    }
    if current != SETTING_COUNT
        || positions.len() != POSITION_COUNT
        || products != PRODUCT_COUNT
        || ranks != [1259, 1304, 374, 530]
    {
        return Err(invalid("wyckoff.table", "incomplete reference coverage"));
    }
    offsets[SETTING_COUNT] = positions.len();
    check_letters(&positions[offsets[SETTING_COUNT - 1]..])?;
    ctx.check_cancelled()?;
    Ok((positions, offsets))
}

fn check_letters(positions: &[Position<'_>]) -> Result<()> {
    if positions.is_empty() || positions.len() > 27 {
        return Err(invalid("wyckoff.letter", "expected 1 through 27 positions"));
    }
    for (i, p) in positions.iter().rev().enumerate() {
        let ordinal = u8::try_from(i).map_err(|_| invalid("wyckoff.letter", "overflow"))?;
        let expected = if ordinal == 26 {
            'A'
        } else {
            char::from(b'a' + ordinal)
        };
        if p.letter != expected {
            return Err(invalid("wyckoff.letter", "incorrect case or ordering"));
        }
    }
    Ok(())
}

fn position(line: &str) -> Result<Position<'_>> {
    let mut fields = line.split('\t');
    let mut next = || {
        fields
            .next()
            .ok_or_else(|| invalid("wyckoff.table", "missing field"))
    };
    let hall_index = number(next()?, 530)?;
    let letter = next()?;
    if letter.len() != 1 || !letter.is_ascii() {
        return Err(invalid("wyckoff.letter", "expected one ASCII letter"));
    }
    let letter = char::from(letter.as_bytes()[0]);
    let multiplicity = number(next()?, 192)?;
    let site_symmetry = next()?;
    if site_symmetry.is_empty()
        || site_symmetry.len() > 6
        || !site_symmetry.bytes().all(|b| b.is_ascii_graphic())
    {
        return Err(invalid("wyckoff.symbol", "invalid site-symmetry symbol"));
    }
    let code = next()?
        .parse::<u32>()
        .map_err(|_| invalid("wyckoff.coordinate", "invalid packed integer"))?;
    if fields.next().is_some() {
        return Err(invalid("wyckoff.table", "extra field"));
    }
    let (coefficients, translation_twenty_fourths, rank) = decode(code)?;
    Ok(Position {
        hall_index,
        letter,
        multiplicity,
        site_symmetry,
        coefficients,
        translation_twenty_fourths,
        rank,
    })
}

fn number(text: &str, maximum: u16) -> Result<u16> {
    let n = text
        .parse::<u16>()
        .map_err(|_| invalid("wyckoff.table", "invalid integer"))?;
    if n == 0 || n > maximum {
        return Err(invalid("wyckoff.table", "integer outside allowed range"));
    }
    Ok(n)
}

type Coordinate = ([[i32; 3]; 3], [i32; 3], u8);

pub(super) fn decode(code: u32) -> Result<Coordinate> {
    if code >= 1_259_712_000 {
        return Err(invalid("wyckoff.coordinate", "packed integer out of range"));
    }
    let code =
        i32::try_from(code).map_err(|_| invalid("wyckoff.coordinate", "integer overflow"))?;
    let r = code % 91_125;
    let a = [r / 2025, (r % 2025) / 45, r % 45]
        .map(|row| [row / 9 - 2, (row % 9) / 3 - 1, row % 3 - 1]);
    let t = code / 91_125;
    let n = [t / 576, (t % 576) / 24, t % 24];
    for i in 0..3 {
        for j in 0..3 {
            if (0..3).map(|k| a[i][k] * a[k][j]).sum::<i32>() != a[i][j] {
                return Err(invalid(
                    "wyckoff.coordinate",
                    "nonidempotent coordinate matrix",
                ));
            }
        }
        if (0..3).map(|k| a[i][k] * n[k]).sum::<i32>().rem_euclid(24) != 0 {
            return Err(invalid("wyckoff.coordinate", "nonidempotent affine shift"));
        }
    }
    // An idempotent matrix's exact rank equals its trace.
    let trace = a[0][0] + a[1][1] + a[2][2];
    if !(0..=3).contains(&trace) {
        return Err(invalid("wyckoff.coordinate", "invalid projector rank"));
    }
    let rank = u8::try_from(trace).map_err(|_| invalid("wyckoff.coordinate", "invalid rank"))?;
    Ok((a, n, rank))
}

fn validate_orbit(ctx: &Ctx, p: &Position<'_>, group: &hall::Entry<'_>) -> Result<usize> {
    let mut orbit = BTreeSet::new();
    for op in group.operations() {
        ctx.check_cancelled()?;
        let a: [[i32; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                (0..3)
                    .map(|k| op.rotation[i][k] * p.coefficients[k][j])
                    .sum()
            })
        });
        let n: [i32; 3] = std::array::from_fn(|i| {
            (2 * op.translation_twelfths[i]
                + (0..3)
                    .map(|k| op.rotation[i][k] * p.translation_twenty_fourths[k])
                    .sum::<i32>())
            .rem_euclid(24)
        });
        orbit.insert((a, n));
    }
    if orbit.len() != usize::from(p.multiplicity) {
        return Err(invalid(
            "wyckoff.multiplicity",
            "symbolic orbit size disagrees with reference",
        ));
    }
    Ok(group.operations().len())
}

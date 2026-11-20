//! Deliberately small affine-expression grammar; never evaluates source code.
use super::{at, number::number, syntax::Token};
use crate::symmetry::Operation;
use qemicore_common::Result;

pub(super) fn operation(t: Token<'_>) -> Result<Operation> {
    if t.text.len() > 1024 {
        return Err(at(t.line, "symmetry expression exceeds 1024 bytes"));
    }
    let compact: String = t
        .text
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    let axes: Vec<_> = compact.split(',').collect();
    if axes.len() != 3 {
        return Err(at(
            t.line,
            "symmetry operation needs three comma-separated expressions",
        ));
    }
    let mut op = Operation {
        rotation: [[0; 3]; 3],
        translation: [0.; 3],
    };
    for (row, axis) in axes.iter().enumerate() {
        let mut rest = *axis;
        if rest.is_empty() {
            return Err(at(t.line, "empty symmetry expression"));
        }
        while !rest.is_empty() {
            let sign = if rest.starts_with('-') {
                rest = &rest[1..];
                -1
            } else {
                if rest.starts_with('+') {
                    rest = &rest[1..];
                }
                1
            };
            let end = rest.find(['+', '-']).unwrap_or(rest.len());
            let term = &rest[..end];
            if let Some(col) = ["x", "y", "z"]
                .iter()
                .position(|v| term.eq_ignore_ascii_case(v))
            {
                op.rotation[row][col] = op.rotation[row][col]
                    .checked_add(sign)
                    .ok_or_else(|| at(t.line, "rotation coefficient overflow"))?;
            } else {
                // Constants allow ordinary decimals or integer ratios, not exponent
                // notation, multiplications, functions or non-integer rotations.
                if term.is_empty()
                    || !term
                        .bytes()
                        .all(|b| b.is_ascii_digit() || b == b'.' || b == b'/')
                {
                    return Err(at(
                        t.line,
                        "unsupported affine term (use signed x/y/z and decimal or rational constants)",
                    ));
                }
                let scalar = |s| {
                    number(Token {
                        text: s,
                        line: t.line,
                        bare: true,
                    })
                    .map(|v| v.0)
                };
                let value = if let Some((n, d)) = term.split_once('/') {
                    if n.contains('.') || d.contains('.') {
                        return Err(at(
                            t.line,
                            "rational translations require integer numerator and denominator",
                        ));
                    }
                    let d = scalar(d)?;
                    if d == 0. {
                        return Err(at(t.line, "zero symmetry denominator"));
                    }
                    scalar(n)? / d
                } else {
                    scalar(term)?
                };
                op.translation[row] += f64::from(sign) * value;
            }
            // An empty term was refused above, so `end` is nonzero and this advances.
            rest = &rest[end..];
        }
    }
    Ok(op)
}

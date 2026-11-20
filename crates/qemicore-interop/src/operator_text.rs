//! Operators as plain text: the forms other tools print, read and written.
//!
//! # Conventions
//!
//! Three dialects, chosen by the caller and never guessed from the text:
//!
//! - **[`Dialect::OpenFermionQubit`]** — `0.5 [X0 Y1 Z3] +`, one term per
//!   bracket, terms joined by `+`, the identity written `[]`. The index after
//!   a letter is the qubit, and qubit `j` is bit `j` of a basis-state index,
//!   the convention of `qemicore_ops`; nothing is reordered.
//! - **[`Dialect::QiskitLabels`]** — `0.5 * XIZY`, one term per line. A label
//!   has one letter per qubit and is **little-endian, read right to left**:
//!   the rightmost letter acts on qubit 0. `XIZY` on four qubits is `Y` on
//!   qubit 0, `Z` on qubit 1 and `X` on qubit 3, which is the Kronecker
//!   product `X ⊗ I ⊗ Z ⊗ Y` with the leftmost factor most significant. This
//!   is the opposite of [`qemicore_ops::PauliString::label`], which prints
//!   qubit 0 first, and the reason this dialect is named for the tool whose
//!   order it follows.
//! - **[`Dialect::OpenFermionFermion`]** — `1.0 [0^ 1] +`, where `p^` is the
//!   creation operator on mode `p` and a bare `p` the annihilation operator,
//!   multiplied in the order written. [`run`] maps it through
//!   `qemicore_ops::jordan_wigner::ladder`, mode `p` to qubit `p`; for a
//!   molecular Hamiltonian in the usual interleaved order that is spin
//!   orbital `2p` for α and `2p + 1` for β of spatial orbital `p`, which is
//!   also the order of `qemicore_ops::jordan_wigner::hamiltonian`.
//!
//! A coefficient is a real decimal (`-0.5`, `1e-05`) or a complex number as
//! Python prints one (`(0.5+0j)`, `(-1-2.5j)`, `1j`). The writers use the
//! shortest decimal form that reads back to the same bits, so a write followed
//! by a read is the identity on every coefficient.
//!
//! None of the three texts says how wide its register is — a term can only
//! show the qubits it acts on — so the reader takes the width from the caller
//! and refuses an index outside it. Inferring it from the largest index would
//! silently narrow an operator whose top qubits happen to be idle.
//!
//! The zero operator is `0` in the bracket dialects and the empty text in the
//! label dialect. A string that appears twice has its coefficients added, in
//! file order, as the sum it is.
//!
//! # Checked against the two libraries' documentation
//!
//! Read on 2026-10-14, from the libraries' repositories.
//!
//! - **`OpenFermion`**, `SymbolicOperator.__str__` and the class
//!   documentation of `QubitOperator` and `FermionOperator`
//!   (`src/openfermion/ops/operators/`): a term prints as the coefficient, a
//!   space and the bracketed factors, terms are joined by `" +\n"`, the zero
//!   operator prints as `0`; a qubit factor is the letter then the index
//!   (`X0`), a fermion factor the index then `^` for creation (`2^ 1`
//!   "creates at orbital 2 and destroys at orbital 1"). Its Jordan–Wigner
//!   transform (`transforms/opconversions/jordan_wigner.py`) puts `Z` on
//!   every index below the mode and `(X ∓ iY)/2` on it, the minus for
//!   creation — the map [`run`] applies. As implemented.
//! - **Qiskit**, the class documentation of `quantum_info.Pauli`: "In the
//!   string representation qubit-0 corresponds to the right-most Pauli
//!   character", so `'XYZ'` is `X ⊗ Y ⊗ Z` with `Z` on qubit 0. As
//!   implemented.
//!
//! One finding the dialect's name hides: **the line layout
//! `coefficient * LABEL` is not something the current library prints or
//! reads.** `SparsePauliOp` prints as a Python expression and exchanges
//! data as a list of `(label, coefficient)` pairs (`to_list`, `from_list`);
//! the `coefficient * LABEL` lines were the printed form of the operator
//! classes Qiskit has since removed. What [`Dialect::QiskitLabels`] carries
//! from Qiskit is the order of a label, which is verified; the layout
//! around it is this module's, and a file in it needs a line of script on
//! the other side.
//!
//! Not checked: no text printed by either library was read.

use std::fmt::Write as _;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::{Complex, Pauli, PauliString, PauliSum, jordan_wigner};

use crate::text::{self, decimal, excerpt, invalid, invalid_whole, shortest, unsupported};

const FORMAT: &str = "operator_text";

/// Most ladder operators one fermion term may multiply.
///
/// A product of `k` ladder operators is up to `2^k` Pauli strings before any
/// cancel. Eight covers a four-body operator; the electronic Hamiltonian
/// needs four.
pub const MAX_LADDER_PRODUCT: usize = 8;

/// Bytes the reader may build per byte of source for the terms it parses.
const BYTES_PER_SOURCE_BYTE: u64 = 16;

/// Bytes one term of a [`PauliSum`] is charged at when a fermion operator is
/// mapped: two masks, a coefficient and the map's node overhead.
const BYTES_PER_PAULI_TERM: u64 = 64;

/// Which text an operator is read from or written to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dialect {
    /// `0.5 [X0 Y1 Z3] +` — a qubit operator, qubits named by index.
    OpenFermionQubit,
    /// `0.5 * XIZY` — a qubit operator, one letter per qubit, qubit 0 rightmost.
    QiskitLabels,
    /// `1.0 [0^ 1] +` — a fermion operator; read through Jordan–Wigner.
    OpenFermionFermion,
}

/// One creation or annihilation operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ladder {
    /// The mode (spin orbital) acted on.
    pub mode: usize,
    /// `true` for `a†`, written `p^`; `false` for `a`, written `p`.
    pub creation: bool,
}

/// A coefficient times a product of ladder operators, leftmost first.
#[derive(Debug, Clone, PartialEq)]
pub struct FermionTerm {
    /// The coefficient.
    pub coefficient: Complex,
    /// The operators, in the order they are multiplied.
    pub ladder: Vec<Ladder>,
}

/// A sum of products of ladder operators, exactly as written: not normal
/// ordered, and with repeated products left as separate terms.
#[derive(Debug, Clone, PartialEq)]
pub struct FermionOperator {
    /// Number of modes; every [`Ladder::mode`] is below it.
    pub modes: usize,
    /// The terms, in file order.
    pub terms: Vec<FermionTerm>,
}

// ───────────────────────────── coefficients ─────────────────────────────

fn coefficient_text(c: Complex) -> String {
    if c.im.to_bits() == 0 {
        shortest(c.re)
    } else {
        let sign = if c.im.is_sign_negative() { '-' } else { '+' };
        format!("({}{sign}{}j)", shortest(c.re), shortest(c.im.abs()))
    }
}

/// A real decimal or a Python complex literal.
fn coefficient(raw: &str, line: usize) -> Result<Complex> {
    let bad = || {
        invalid(
            FORMAT,
            line,
            format!(
                "{:?} is not a coefficient: expected a finite real number or a complex \
                 number such as (0.5+0j)",
                excerpt(raw, 40)
            ),
        )
    };
    let trimmed = raw.trim();
    let inner = match trimmed.strip_prefix('(') {
        Some(rest) => rest.strip_suffix(')').ok_or_else(bad)?,
        None => trimmed,
    };
    let Some(without_j) = inner.strip_suffix('j') else {
        return decimal(inner).map(Complex::real).ok_or_else(bad);
    };
    // The split between the parts is the last sign that is neither the
    // leading one nor the sign of an exponent.
    let bytes = without_j.as_bytes();
    let split = (1..bytes.len())
        .rev()
        .find(|&i| matches!(bytes[i], b'+' | b'-') && !matches!(bytes[i - 1], b'e' | b'E'));
    match split {
        Some(at) => {
            let re = decimal(&without_j[..at]).ok_or_else(bad)?;
            let im = decimal(&without_j[at..]).ok_or_else(bad)?;
            Ok(Complex::new(re, im))
        }
        None => decimal(without_j)
            .map(|im| Complex::new(0.0, im))
            .ok_or_else(bad),
    }
}

fn finite(c: Complex) -> Result<()> {
    if c.re.is_finite() && c.im.is_finite() {
        Ok(())
    } else {
        Err(QError::InvalidInput {
            field: format!("{FORMAT}.coefficient"),
            message: "a coefficient is not finite".into(),
        })
    }
}

// ───────────────────────────── bracket dialects ─────────────────────────────

/// One `coefficient [factors]` term of a bracket dialect.
struct Bracket<'a> {
    coefficient: Complex,
    factors: Vec<&'a str>,
    line: usize,
}

fn newlines(text: &str) -> usize {
    text.bytes().filter(|b| *b == b'\n').count()
}

/// Split `coefficient [factors] + coefficient [factors] …` into its terms.
fn brackets<'a>(ctx: &Ctx, src: &'a str) -> Result<Vec<Bracket<'a>>> {
    let mut terms = Vec::new();
    if src.trim() == "0" {
        return Ok(terms);
    }
    if src.trim().is_empty() {
        return Err(invalid_whole(
            FORMAT,
            "the text is empty; the zero operator is written `0`",
        ));
    }
    // `at` is the first unread byte and `line` the line it is on.
    let (mut at, mut line) = (0, 1);
    let skip_space = |at: &mut usize, line: &mut usize| {
        let rest = &src[*at..];
        let lead = rest.len() - rest.trim_start().len();
        *line += newlines(&rest[..lead]);
        *at += lead;
    };
    loop {
        if terms.len().is_multiple_of(text::CANCEL_STRIDE) {
            ctx.check_cancelled()?;
        }
        skip_space(&mut at, &mut line);
        let rest = &src[at..];
        let Some(open) = rest.find('[') else {
            return Err(invalid(
                FORMAT,
                line,
                format!(
                    "expected `coefficient [factors]`, found {:?}",
                    excerpt(rest, 40)
                ),
            ));
        };
        let coefficient = coefficient(&rest[..open], line)?;
        let Some(close) = rest[open + 1..].find([']', '[']) else {
            return Err(invalid(FORMAT, line, "a `[` is never closed"));
        };
        let close = open + 1 + close;
        if rest.as_bytes()[close] == b'[' {
            return Err(invalid(FORMAT, line, "a `[` inside a `[`"));
        }
        terms.push(Bracket {
            coefficient,
            factors: rest[open + 1..close].split_whitespace().collect(),
            line,
        });
        line += newlines(&rest[..=close]);
        at += close + 1;
        skip_space(&mut at, &mut line);
        let rest = &src[at..];
        if rest.is_empty() {
            return Ok(terms);
        }
        let Some(next) = rest.strip_prefix('+') else {
            return Err(invalid(
                FORMAT,
                line,
                format!("expected `+` between terms, found {:?}", excerpt(rest, 20)),
            ));
        };
        if next.trim().is_empty() {
            return Err(invalid(FORMAT, line, "a `+` with no term after it"));
        }
        at += 1;
    }
}

fn index(digits: &str, limit: usize, what: &str, line: usize) -> Result<usize> {
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(invalid(
            FORMAT,
            line,
            format!("{digits:?} is not {what} index"),
        ));
    }
    digits
        .parse::<usize>()
        .ok()
        .filter(|v| *v < limit)
        .ok_or_else(|| {
            invalid(
                FORMAT,
                line,
                format!("{what} {digits} is outside a register of {limit}"),
            )
        })
}

fn qubit_string(factors: &[&str], qubits: usize, line: usize) -> Result<PauliString> {
    let mut string = PauliString::IDENTITY;
    for factor in factors {
        let mut chars = factor.chars();
        let pauli = match chars.next() {
            Some('X') => Pauli::X,
            Some('Y') => Pauli::Y,
            Some('Z') => Pauli::Z,
            _ => {
                return Err(invalid(
                    FORMAT,
                    line,
                    format!("{factor:?} is not a Pauli factor such as X0, Y3 or Z12"),
                ));
            }
        };
        let qubit = index(chars.as_str(), qubits, "qubit", line)?;
        if (string.x | string.z) >> qubit & 1 == 1 {
            return Err(invalid(
                FORMAT,
                line,
                format!("qubit {qubit} appears twice in one term"),
            ));
        }
        let single = PauliString::single(qubit, pauli);
        string = PauliString {
            x: string.x | single.x,
            z: string.z | single.z,
        };
    }
    Ok(string)
}

fn ladder_product(factors: &[&str], modes: usize, line: usize) -> Result<Vec<Ladder>> {
    if factors.len() > MAX_LADDER_PRODUCT {
        return Err(unsupported(
            FORMAT,
            line,
            &format!("a product of {} ladder operators", factors.len()),
            &format!("terms stop at {MAX_LADDER_PRODUCT} operators"),
        ));
    }
    factors
        .iter()
        .map(|factor| {
            let (digits, creation) = match factor.strip_suffix('^') {
                Some(digits) => (digits, true),
                None => (*factor, false),
            };
            index(digits, modes, "mode", line).map(|mode| Ladder { mode, creation })
        })
        .collect()
}

// ───────────────────────────── label dialect ─────────────────────────────

fn negate(c: Complex) -> Complex {
    // A real coefficient stays real: negating a +0.0 imaginary part would
    // turn `- 0.5` into the complex number (-0.5-0j).
    if c.im.to_bits() == 0 {
        Complex::real(-c.re)
    } else {
        Complex::new(-c.re, -c.im)
    }
}

fn label_string(label: &str, qubits: usize, line: usize) -> Result<PauliString> {
    if label.chars().count() != qubits {
        return Err(invalid(
            FORMAT,
            line,
            format!(
                "the label {:?} has {} letters for a register of {qubits}",
                excerpt(label, 40),
                label.chars().count()
            ),
        ));
    }
    let mut string = PauliString::IDENTITY;
    // Rightmost letter first: it is qubit 0.
    for (qubit, letter) in label.chars().rev().enumerate() {
        let pauli = match letter {
            'I' => Pauli::I,
            'X' => Pauli::X,
            'Y' => Pauli::Y,
            'Z' => Pauli::Z,
            other => {
                return Err(invalid(
                    FORMAT,
                    line,
                    format!("{other:?} in a label; the letters are I, X, Y and Z"),
                ));
            }
        };
        let single = PauliString::single(qubit, pauli);
        string = PauliString {
            x: string.x | single.x,
            z: string.z | single.z,
        };
    }
    Ok(string)
}

fn labels(ctx: &Ctx, src: &str, qubits: usize) -> Result<PauliSum> {
    let mut sum = PauliSum::new(qubits)?;
    for (offset, raw) in src.lines().enumerate() {
        if offset.is_multiple_of(text::CANCEL_STRIDE) {
            ctx.check_cancelled()?;
        }
        if raw.trim().is_empty() {
            continue;
        }
        let line = offset + 1;
        let mut parts = raw.split('*');
        let (Some(left), Some(right), None) = (parts.next(), parts.next(), parts.next()) else {
            return Err(invalid(
                FORMAT,
                line,
                format!(
                    "expected `coefficient * LABEL`, found {:?}",
                    excerpt(raw, 40)
                ),
            ));
        };
        let left = left.trim();
        // A leading sign may stand apart from the number, as in `- 0.5 * ZZ`.
        let value = match left.strip_prefix(['+', '-']) {
            Some(rest) if rest.starts_with(char::is_whitespace) => {
                let magnitude = coefficient(rest, line)?;
                if left.starts_with('-') {
                    negate(magnitude)
                } else {
                    magnitude
                }
            }
            _ => coefficient(left, line)?,
        };
        sum.add(label_string(right.trim(), qubits, line)?, value);
    }
    Ok(sum)
}

// ───────────────────────────── entry points ─────────────────────────────

fn check_width(qubits: usize) -> Result<()> {
    if qubits > qemicore_ops::pauli::MAX_QUBITS {
        return Err(QError::Unsupported {
            what: format!("{FORMAT}: an operator on {qubits} qubits"),
            hint: Some(format!(
                "Pauli strings stop at {} qubits",
                qemicore_ops::pauli::MAX_QUBITS
            )),
        });
    }
    Ok(())
}

/// Read a fermion operator, keeping it as the products of ladder operators
/// the text holds.
///
/// # Errors
/// As [`run`] for [`Dialect::OpenFermionFermion`], without the mapping.
pub fn read_fermion(ctx: &Ctx, text: &str, modes: usize) -> Result<FermionOperator> {
    text::admit(ctx, FORMAT, text, BYTES_PER_SOURCE_BYTE)?;
    check_width(modes)?;
    let terms = brackets(ctx, text)?
        .into_iter()
        .map(|term| {
            Ok(FermionTerm {
                coefficient: term.coefficient,
                ladder: ladder_product(&term.factors, modes, term.line)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(FermionOperator { modes, terms })
}

/// Write a fermion operator in the OpenFermion form, one term per line.
///
/// # Errors
/// [`QError::InvalidInput`] for a non-finite coefficient or a mode outside
/// [`FermionOperator::modes`].
pub fn write_fermion(operator: &FermionOperator) -> Result<String> {
    if operator.terms.is_empty() {
        return Ok("0\n".into());
    }
    let mut out = String::new();
    for (i, term) in operator.terms.iter().enumerate() {
        finite(term.coefficient)?;
        let _ = write!(out, "{} [", coefficient_text(term.coefficient));
        for (k, ladder) in term.ladder.iter().enumerate() {
            if ladder.mode >= operator.modes {
                return Err(QError::InvalidInput {
                    field: format!("{FORMAT}.mode"),
                    message: format!(
                        "mode {} is outside an operator on {} modes",
                        ladder.mode, operator.modes
                    ),
                });
            }
            let _ = write!(
                out,
                "{}{}{}",
                if k == 0 { "" } else { " " },
                ladder.mode,
                if ladder.creation { "^" } else { "" }
            );
        }
        out.push_str(if i + 1 == operator.terms.len() {
            "]\n"
        } else {
            "] +\n"
        });
    }
    Ok(out)
}

/// Map a fermion operator to qubits by Jordan–Wigner, mode `p` to qubit `p`.
///
/// Each term is the product of its ladder operators in the order written,
/// through `qemicore_ops::jordan_wigner::ladder`, scaled and added in term
/// order. Nothing is pruned: a string whose coefficients cancel stays in the
/// sum with the residue the arithmetic left.
///
/// # Errors
/// [`QError::Unsupported`] above 64 modes or for a term of more than
/// [`MAX_LADDER_PRODUCT`] operators; [`QError::InvalidInput`] for a mode
/// outside the operator or a non-finite coefficient;
/// [`QError::MemoryExceeded`] when the sum outgrows the budget of `ctx`; and
/// [`QError::Cancelled`].
pub fn jordan_wigner_map(ctx: &Ctx, operator: &FermionOperator) -> Result<PauliSum> {
    check_width(operator.modes)?;
    let mut sum = PauliSum::new(operator.modes)?;
    let mut identity = PauliSum::new(operator.modes)?;
    identity.add(PauliString::IDENTITY, Complex::ONE);
    for (i, term) in operator.terms.iter().enumerate() {
        if i.is_multiple_of(64) {
            ctx.check_cancelled()?;
            let held = u64::try_from(sum.len()).unwrap_or(u64::MAX);
            ctx.memory()
                .check(held.saturating_mul(BYTES_PER_PAULI_TERM))?;
        }
        finite(term.coefficient)?;
        if term.ladder.len() > MAX_LADDER_PRODUCT {
            return Err(QError::Unsupported {
                what: format!(
                    "{FORMAT}: a product of {} ladder operators",
                    term.ladder.len()
                ),
                hint: Some(format!("terms stop at {MAX_LADDER_PRODUCT} operators")),
            });
        }
        let mut product = identity.clone();
        for ladder in &term.ladder {
            let factor = jordan_wigner::ladder(operator.modes, ladder.mode, ladder.creation)?;
            product = product.mul(&factor);
        }
        product.scale(term.coefficient);
        sum.add_sum(&product);
    }
    Ok(sum)
}

/// Read an operator from text into a Pauli sum on `qubits` qubits.
///
/// `dialect` says which text this is and `qubits` how wide the register is;
/// see the module documentation for why neither is inferred. A fermion
/// operator is mapped by [`jordan_wigner_map`], with `qubits` as its number
/// of modes.
///
/// # Errors
/// [`QError::InvalidInput`] with a line number for text that is not in the
/// dialect: a malformed coefficient, a factor that is not a Pauli or a ladder
/// operator, an index outside the register, a qubit named twice in one term,
/// a label of the wrong length, a missing `+` or bracket.
/// [`QError::Unsupported`] above 64 qubits, for a fermion term longer than
/// [`MAX_LADDER_PRODUCT`], and for a source above
/// [`MAX_SOURCE_BYTES`](crate::text::MAX_SOURCE_BYTES).
/// [`QError::MemoryExceeded`] and [`QError::Cancelled`] from the context.
pub fn run(ctx: &Ctx, text: &str, dialect: Dialect, qubits: usize) -> Result<PauliSum> {
    match dialect {
        Dialect::OpenFermionFermion => {
            let operator = read_fermion(ctx, text, qubits)?;
            jordan_wigner_map(ctx, &operator)
        }
        Dialect::OpenFermionQubit => {
            text::admit(ctx, FORMAT, text, BYTES_PER_SOURCE_BYTE)?;
            check_width(qubits)?;
            let mut sum = PauliSum::new(qubits)?;
            for term in brackets(ctx, text)? {
                sum.add(
                    qubit_string(&term.factors, qubits, term.line)?,
                    term.coefficient,
                );
            }
            Ok(sum)
        }
        Dialect::QiskitLabels => {
            text::admit(ctx, FORMAT, text, BYTES_PER_SOURCE_BYTE)?;
            check_width(qubits)?;
            labels(ctx, text, qubits)
        }
    }
}

/// Write a Pauli sum in a qubit dialect, terms in the sum's canonical order.
///
/// [`run`] with the same dialect and the sum's width reads the result back to
/// an equal sum.
///
/// # Errors
/// [`QError::Unsupported`] for [`Dialect::OpenFermionFermion`]: a Pauli sum
/// is not turned back into ladder operators here. [`QError::InvalidInput`]
/// for a non-finite coefficient, or a term acting outside the sum's register,
/// which neither text could state.
pub fn export(operator: &PauliSum, dialect: Dialect) -> Result<String> {
    let qubits = operator.qubits();
    if dialect == Dialect::OpenFermionFermion {
        return Err(QError::Unsupported {
            what: format!("{FORMAT}: writing a Pauli sum as a fermion operator"),
            hint: Some(
                "the inverse Jordan–Wigner mapping is not provided; see write_fermion".into(),
            ),
        });
    }
    let mut out = String::new();
    let count = operator.len();
    for (i, (string, c)) in operator.terms().enumerate() {
        finite(*c)?;
        let support = string.x | string.z;
        if qubits < 64 && support >> qubits != 0 {
            return Err(QError::InvalidInput {
                field: format!("{FORMAT}.term"),
                message: format!("a term acts outside the operator's {qubits} qubits"),
            });
        }
        if dialect == Dialect::QiskitLabels {
            let label: String = string.label(qubits).chars().rev().collect();
            let _ = writeln!(out, "{} * {label}", coefficient_text(*c));
            continue;
        }
        let _ = write!(out, "{} [", coefficient_text(*c));
        let mut first = true;
        for qubit in 0..qubits {
            let letter = match string.at(qubit) {
                Pauli::I => continue,
                Pauli::X => 'X',
                Pauli::Y => 'Y',
                Pauli::Z => 'Z',
            };
            let _ = write!(out, "{}{letter}{qubit}", if first { "" } else { " " });
            first = false;
        }
        out.push_str(if i + 1 == count { "]\n" } else { "] +\n" });
    }
    if count == 0 && dialect == Dialect::OpenFermionQubit {
        out.push_str("0\n");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coefficients_read_as_python_prints_them() {
        let read = |s: &str| coefficient(s, 1).unwrap();
        assert_eq!(read("0.5"), Complex::real(0.5));
        assert_eq!(read(" -1e-05 "), Complex::real(-1e-5));
        assert_eq!(read("(0.5+0j)"), Complex::new(0.5, 0.0));
        assert_eq!(read("(-1-2.5j)"), Complex::new(-1.0, -2.5));
        assert_eq!(read("(1e-05+2e-07j)"), Complex::new(1e-5, 2e-7));
        assert_eq!(read("(1e+05-2E-07j)"), Complex::new(1e5, -2e-7));
        assert_eq!(read("1j"), Complex::new(0.0, 1.0));
        assert_eq!(read("-1e-05j"), Complex::new(0.0, -1e-5));
        assert_eq!(read("(-0-0j)").im.to_bits(), (-0.0_f64).to_bits());
        for bad in [
            "", "j", "(0.5", "0.5)", "(0.5+j)", "nan", "(inf+0j)", "0.5+", "1+2", "(1+2j", "++1j",
            "1jj", "1 2",
        ] {
            assert!(coefficient(bad, 3).is_err(), "{bad}");
        }
    }

    #[test]
    fn coefficients_write_in_a_form_that_reads_back_to_the_bits() {
        let samples = [
            Complex::real(0.5),
            Complex::real(-0.0),
            Complex::new(0.5, -0.0),
            Complex::new(-1.0 / 3.0, 5e-324),
            Complex::new(1e300, -1e-300),
            Complex::new(0.0, 1.0),
        ];
        for c in samples {
            let back = coefficient(&coefficient_text(c), 1).unwrap();
            assert_eq!(back.re.to_bits(), c.re.to_bits(), "{c:?}");
            assert_eq!(back.im.to_bits(), c.im.to_bits(), "{c:?}");
        }
        assert_eq!(coefficient_text(Complex::real(0.5)), "0.5");
        assert_eq!(coefficient_text(Complex::new(0.5, -2.0)), "(0.5-2.0j)");
    }

    #[test]
    fn terms_carry_the_line_they_start_on() {
        let ctx = Ctx::new();
        let terms = brackets(&ctx, "1.0 [X0] +\n\n  2.0 [\n Y1] +\n3.0 []").unwrap();
        let lines: Vec<usize> = terms.iter().map(|t| t.line).collect();
        assert_eq!(lines, [1, 3, 5]);
        assert_eq!(terms[1].factors, ["Y1"]);
        assert!(terms[2].factors.is_empty());
        assert!(brackets(&ctx, "0").unwrap().is_empty());
        assert!(brackets(&ctx, "  ").is_err());
    }
}

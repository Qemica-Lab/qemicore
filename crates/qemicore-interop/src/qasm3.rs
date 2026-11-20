//! OpenQASM 3: a circuit written out as gate-level text, and the same subset
//! read back.
//!
//! # Conventions
//!
//! [`export`] writes one quantum register `q` and one classical register `c`,
//! with qubit `j` of the circuit as `q[j]`, which is bit `j` of a basis-state
//! index in `qemicore_qir` and in `qemicore_ops`. OpenQASM does not fix an
//! endianness; a consumer that prints `q[0]` leftmost is displaying the same
//! register. Controls come first in an operand list and the target last, in
//! the circuit and in `stdgates.inc` alike.
//!
//! The gates are those of `stdgates.inc` under their names there, with two
//! exceptions the standard library does not contain: `Sxdg` is written
//! `inv @ sx` and `Ccz` is written `ctrl @ cz`, both with the language's own
//! gate modifiers, so the exported text needs no gate definition. The global
//! phase `φ` of a circuit is one `gphase(φ);` statement at global scope. A
//! gate conditioned on classical bit `i` is `if (c[i]) { … }`, the form
//! types.rst states ("it is legal to use a `bit`-valued expression as the
//! condition of an `if` statement"). The `if (c[i] == 1)` written before
//! 2026-10-18 mixes the special type `bit` with `int`, for which the
//! specification defines no operator and asks for an explicit cast unless
//! one reads it through the interchangeability of `bit` and `bool`; Qiskit's
//! importer refused it (below). The reader still takes both spellings.
//!
//! Angles are written in the shortest decimal form that reads back to the
//! same bits, so export followed by [`run`] reproduces the circuit exactly —
//! every angle bit for bit — and not merely to a tolerance. The one thing not
//! carried is the sign of a zero global phase.
//!
//! # What the reader takes
//!
//! [`run`] reads more than [`export`] writes: several registers (laid out in
//! declaration order), `qreg`/`creg` declarations, both measurement
//! spellings, whole-register `reset`, measurement and one-qubit gates, `if`
//! with or without braces, every gate of `stdgates.inc`, gate definitions,
//! `barrier`, the built-in `U(θ, φ, λ)` and `gphase(γ)`, the modifiers `inv @`, `ctrl @`,
//! `negctrl @` (each with an optional count, `ctrl(2) @`) and `pow(k) @` for
//! an integer `k`, and angle expressions over float and integer literals,
//! `pi`, `tau`, `euler`, `+ - * /`, unary sign and parentheses. Three names
//! that are not in `stdgates.inc` but mean one thing wherever they are
//! written — `cnot`, `sxdg`, `ccz` — are read as that thing.
//!
//! A gate outside the circuit's own set is read as the gates of the set that
//! are *equal* to it, global phase included — an identity of matrices, held
//! by the tests on the `2ⁿ × 2ⁿ` matrix of every such gate against the action
//! the specification writes out — and never as an approximation or up to a
//! phase:
//!
//! | written | read as, in circuit order |
//! |---|---|
//! | `U(θ, φ, λ) q` | `p(λ) q; ry(θ) q; p(φ) q;` and `gphase(θ/2)` |
//! | `u3(θ, φ, λ) q` | `rz(λ) q; ry(θ) q; rz(φ) q;` |
//! | `u2(φ, λ) q` | `u3(π/2, φ, λ) q` |
//! | `u1(λ) q`, `phase(λ) q` | `p(λ) q` |
//! | `id q` | nothing |
//! | `cp`, `cphase`, `crx`, `cry`, `crz`, `ch`, `cswap` | `ctrl @` on `p`, `rx`, `ry`, `rz`, `h`, `swap`, as `stdgates.inc` defines each |
//! | `cu(θ, φ, λ, γ) c, t` | `p(γ-θ/2) c; ctrl @ U(θ, φ, λ) c, t;`, as `stdgates.inc` defines it |
//! | a gate the program defined | its body, with the parameters bound to the call's values and the qubit arguments to the operands |
//! | `ctrl @ g` | each gate of `g` controlled, by `qemicore_qir::control`; a global phase `γ` of `g` becomes `p(γ)` on the control |
//! | `negctrl @ g` | `x c; ctrl @ g; x c;` |
//! | `inv @ g` | the gates of `g` reversed, each inverted, the phase negated |
//! | `pow(k) @ g` | `g` written `k` times, or `inv @ g` written `-k` times |
//!
//! A control is the first operand and the outermost modifier's control comes
//! first, as the language prepends it. A gate that already spans three qubits
//! cannot take another control: the set has no four-qubit gate and a modifier
//! has no ancilla.
//!
//! **Gate definitions.** `gate name(p, …) a, … { … }` is kept as written and
//! read at each call, the body with the call's parameter values bound and
//! its qubit arguments as local qubits in the order declared, so a defined
//! gate takes modifiers like any other. As the language requires, a body
//! holds gate calls and `gphase` only and names only its own arguments, and
//! a gate may call only gates defined before it, which rules out recursion.
//! A definition may not reuse a name of `stdgates.inc` when the file is
//! included; it may define `sxdg`, `ccz` or `cnot`, and the program's own
//! definition is then what the name means — Qiskit, for one, writes
//! `gate sxdg a { s a; h a; s a; }`, which is `e^{iπ/4}·sxdg`. A chain of
//! definitions deeper than [`MAX_NESTING`] is refused, and an expansion is
//! admitted against the memory budget as it grows, so eight definitions that
//! each call the one before eight times cannot build `8⁸` gates unasked.
//!
//! **`barrier`** is read for its operands, which must be declared, and
//! writes nothing: it only stops a compiler from moving gates across it,
//! changes no state, and the circuit has no instruction for it, so
//! [`export`] does not write it back.
//!
//! Everything else is refused, by name and line, and never skipped: a
//! skipped statement is a different circuit that imported without complaint.
//! Three refusals are choices rather than gaps:
//!
//! - **A fractional `pow`.** `pow(0.5) @ x` is a square root, a matrix has
//!   more than one, and the specification fixes the branch for `s`, `t` and
//!   `sx` only by naming those gates.
//! - **A phase-carrying gate inside an `if`.** A circuit has one global
//!   phase, and it is not conditional; `if (c[0]) U(θ, φ, λ) q;` is refused
//!   and `if (c[0]) u3(θ, φ, λ) q;`, which carries none, is read.
//! - **Integer division.** `1/2` is integer division in OpenQASM 3 and is
//!   zero. An angle written `rz(1/2)` is more often a mistake than an
//!   intention, so an inexact integer quotient is refused with the fix
//!   (`1.0/2`) instead of being evaluated either way.
//!
//! # Checked against the specification
//!
//! Read on 2026-10-14: the OpenQASM 3 language specification in the
//! `openqasm/openqasm` repository — `source/language/gates.rst`,
//! `standard_library.rst`, `insts.rst` and `types.rst`, and
//! `examples/stdgates.inc` — on the branches `stable/3.0`, `stable/3.1` and
//! `main`, which agree on everything used here.
//!
//! - **`U` (gates.rst, "Built-in gates").** The matrix is
//!   `½ [[1+e^{iθ}, -i e^{iλ}(1-e^{iθ})], [i e^{iφ}(1-e^{iθ}), e^{i(φ+λ)}(1+e^{iθ})]]`,
//!   which is `e^{iθ/2}` times the OpenQASM 2 matrix. The footnote there and
//!   the entry for `u3` in standard_library.rst say the same from the other
//!   side: `u3(θ, φ, λ) = e^{-i(θ+φ+λ)/2}·U(θ, φ, λ)`, the `U` of OpenQASM 2.
//!   So `u1(λ)` is `p(λ)` and is *not* `u3(0, 0, λ)`, which is `rz(λ)`. An
//!   earlier version of this module refused `U`, `u2` and `u3` on the belief
//!   that the specification left the phase open; it does not.
//! - **`gphase` and `ctrl @` (gates.rst, "Quantum gate modifiers").**
//!   `gphase(γ)` multiplies by `e^{iγ}`; `ctrl @ gphase(γ) q` is `p(γ) q`;
//!   `inv @ ctrl @ g` is `ctrl @ inv @ g`; the new control is prepended to
//!   the operand list.
//! - **The standard gates (standard_library.rst).** Each gate's action is
//!   written out there as a map of basis states, with the convention that
//!   the `n`-th operand is the `n`-th factor from the right — the same as
//!   bit `j` of an index being qubit `j` here. `rz(θ) = exp(-iθZ/2)` and
//!   `p(θ)` differ by `e^{-iθ/2}`, so `crz` and `cp` are different gates.
//! - **Measurement and reset (insts.rst).** `c = measure q;` and
//!   `measure q -> c;` are equivalent; both broadcast over registers of one
//!   size; `reset` takes a qubit or a register.
//!
//! Two places where the published text disagrees with itself:
//!
//! - **`cu(θ, φ, λ, γ)`.** standard_library.rst gives its action as
//!   `|0⟩⟨0|⊗I + e^{iγ}·|1⟩⟨1|⊗U(θ, φ, λ)`; `stdgates.inc` defines it as
//!   `p(γ-θ/2) a; ctrl @ U(θ, φ, λ) a, b;`, which puts `e^{i(γ-θ/2)}` there.
//!   The difference is a relative phase. Until 2026-10-15 `cu` was refused;
//!   it is now read as `stdgates.inc` defines it, because that is the file a
//!   program includes and because Qiskit 2.4.2, which writes its `CUGate`
//!   as `cu`, computes exactly that operator (see below).
//! - **`CX`.** standard_library.rst calls it "a convenience alias for `cx`"
//!   and gates.rst builds the standard CNOT under that name; `stdgates.inc`
//!   defines it as `ctrl @ U(π, 0, π)`, which with the `U` above is a
//!   controlled `iX`. It is read as `cx`, on the strength of the two texts
//!   and of the file's own comment (`// CNOT`).
//!
//! # Checked against Qiskit
//!
//! On 2026-10-15 Qiskit 2.4.2, a local installation, was run once
//! offline (`tests/fixtures/qiskit/README.md`; no test runs Python). Every
//! unitary program it wrote with `qasm3.dumps` — Bell, GHZ, a three-qubit
//! QFT as a gate definition and decomposed, parameterised rotations, every
//! gate of `stdgates.inc`, `cu`, barriers, nested and parameterised gate
//! definitions, named registers, and fourteen gates outside `stdgates.inc`
//! that it writes as definitions — reads to a matrix equal to the operator
//! Qiskit computed, to `1e-12`, measurement, reset and `if` programs read
//! as the instructions Qiskit recorded (`tests/qiskit_files.rs`). The run
//! showed three conventions of Qiskit's exporter, each pinned by a test:
//!
//! - it writes its `UGate`, `U3Gate` and `U2Gate`, which are the OpenQASM 2
//!   matrix, as `U`, `u3` and `u2`, which this specification defines with
//!   other global phases (`e^{iθ/2}`, `e^{-i(φ+λ)/2}`): the same gate up to
//!   a global phase, but not under a control;
//! - it does not write a circuit's global phase at all;
//! - it writes a definition's body without the global phase Qiskit's own
//!   definition carries, so `gate sxdg { s; h; s; }` is `e^{iπ/4}·sxdg`.
//!
//! The other direction, on 2026-10-18 (`tests/fixtures/qiskit_loads/`,
//! `tests/qiskit_reads_ours.rs`): Qiskit 2.4.2's full importer
//! `qasm3.loads` (`qiskit_qasm3_import` 0.6.0) read six programs written by
//! [`export`] — Bell and GHZ with measurement, a Trotter step, a measured
//! phase-estimation fragment, every gate of the set with a global phase,
//! and a measure/reset/`if` circuit — to an operator equal to ours to
//! `1e-12` with no phase between the two, and the dynamic one to our
//! instruction list. Its first run refused `if (c[0] == 1)`, which led to
//! the spelling above. The experimental reader `qasm3.loads_experimental`,
//! tried on 2026-10-15, refused `ctrl @ cz q[2], q[0], q[1];` (it counts
//! `cz`'s two qubits and not the control the modifier adds) and `reset`;
//! those are its own limits, and the full importer reads both.

use std::fmt::Write as _;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_qir::circuit::{Circuit, Gate, Instruction};
use qemicore_qir::control;

use crate::text::{self, invalid, shortest, unsupported};

const FORMAT: &str = "qasm3";

/// Deepest nesting of parentheses and unary signs an angle expression may
/// have. The reader recurses once per level, so the ceiling is what keeps a
/// hostile `((((…` from exhausting the stack.
pub const MAX_NESTING: usize = 64;

/// Bytes the reader may build per byte of source: no statement is shorter
/// than four bytes and an instruction with its operand list is under 128.
const BYTES_PER_SOURCE_BYTE: u64 = 32;

/// Bytes one instruction is counted as when a statement expands into several.
const INSTRUCTION_BYTES: u64 = 128;

/// Largest `|k|` read in `pow(k) @`: the gate is written out `|k|` times.
pub const MAX_POWER: u32 = 1024;

/// Most operands a gate statement may list, and most qubit arguments a gate
/// definition may declare, before either is refused unread. The gates of the
/// set span three qubits at most; a defined gate may span more.
const MAX_OPERANDS: usize = 64;

/// Most parameters a gate call or a gate definition may list.
const MAX_PARAMETERS: usize = 16;

/// Bytes one stored token of a gate definition's body is counted as.
const TOKEN_BYTES: u64 = 64;

/// The gates `stdgates.inc` defines, under the names it defines them by.
/// A program that includes the file cannot define a gate of the same name.
pub const STDGATES: [&str; 32] = [
    "p", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "rx", "ry", "rz", "cx", "cy", "cz",
    "cp", "crx", "cry", "crz", "ch", "swap", "ccx", "cswap", "cu", "CX", "phase", "cphase", "id",
    "u1", "u2", "u3",
];

/// Names a gate definition cannot take: statement keywords, the modifiers,
/// the language's own gates and the built-in constants.
const RESERVED: [&str; 23] = [
    "OPENQASM", "include", "qubit", "bit", "qreg", "creg", "gate", "barrier", "measure", "reset",
    "if", "inv", "ctrl", "negctrl", "pow", "U", "gphase", "pi", "tau", "euler", "π", "τ", "ℇ",
];

// ───────────────────────────── export ─────────────────────────────

/// The OpenQASM 3 spelling of a gate: its `stdgates.inc` name, or a modifier
/// form for the two gates the standard library lacks.
fn spelling(gate: Gate) -> &'static str {
    match gate {
        Gate::Sxdg => "inv @ sx",
        Gate::Ccz => "ctrl @ cz",
        other => other.name(),
    }
}

fn gate_call(gate: Gate, qubits: &[usize]) -> String {
    let mut call = spelling(gate).to_owned();
    if let Some(angle) = gate.angle() {
        let _ = write!(call, "({})", shortest(angle));
    }
    for (i, q) in qubits.iter().enumerate() {
        let _ = write!(call, "{} q[{q}]", if i == 0 { "" } else { "," });
    }
    call.push(';');
    call
}

/// Write a circuit as an OpenQASM 3.0 program.
///
/// The program declares `qubit[n] q;` and `bit[m] c;` (each omitted when
/// empty, since the language has no zero-width register), includes
/// `stdgates.inc`, and holds one statement per instruction in order. See the
/// module documentation for the spellings; [`run`] reads the result back to
/// an equal circuit.
#[must_use]
pub fn export(circuit: &Circuit) -> String {
    let mut out = String::from("OPENQASM 3.0;\ninclude \"stdgates.inc\";\n");
    if circuit.qubits() > 0 {
        let _ = writeln!(out, "qubit[{}] q;", circuit.qubits());
    }
    if circuit.clbits() > 0 {
        let _ = writeln!(out, "bit[{}] c;", circuit.clbits());
    }
    if circuit.global_phase() != 0.0 {
        let _ = writeln!(out, "gphase({});", shortest(circuit.global_phase()));
    }
    for instruction in circuit.instructions() {
        match instruction {
            Instruction::Gate {
                gate,
                qubits,
                condition,
            } => {
                let call = gate_call(*gate, qubits);
                let _ = match condition {
                    Some(c) => writeln!(out, "if (c[{c}]) {{ {call} }}"),
                    None => writeln!(out, "{call}"),
                };
            }
            Instruction::Measure { qubit, clbit } => {
                let _ = writeln!(out, "c[{clbit}] = measure q[{qubit}];");
            }
            Instruction::Reset { qubit } => {
                let _ = writeln!(out, "reset q[{qubit}];");
            }
        }
    }
    out
}

// ───────────────────────────── lexer ─────────────────────────────

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    /// An identifier or keyword; `$3` lexes as one so it can be refused by name.
    Ident(String),
    /// An unsigned decimal integer literal, digit separators removed.
    Int(String),
    /// An unsigned decimal float literal.
    Float(String),
    /// A double-quoted string, without its quotes.
    Str(String),
    /// `==`
    EqEq,
    /// `->`
    Arrow,
    /// `**`
    Pow,
    /// Any other single character of punctuation.
    Punct(char),
}

impl Tok {
    fn describe(&self) -> String {
        match self {
            Self::Ident(s) | Self::Int(s) | Self::Float(s) => format!("`{s}`"),
            Self::Str(s) => format!("\"{s}\""),
            Self::EqEq => "`==`".into(),
            Self::Arrow => "`->`".into(),
            Self::Pow => "`**`".into(),
            Self::Punct(c) => format!("`{c}`"),
        }
    }
}

#[derive(Debug, Clone)]
struct Token {
    tok: Tok,
    line: usize,
}

struct Lexer<'a> {
    src: &'a str,
    pos: usize,
    line: usize,
}

fn is_ident_start(c: char) -> bool {
    c.is_alphabetic() || c == '_' || c == '$'
}

impl<'a> Lexer<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            pos: 0,
            line: 1,
        }
    }

    fn peek_char(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }

    fn second_char(&self) -> Option<char> {
        let mut chars = self.src[self.pos..].chars();
        chars.next();
        chars.next()
    }

    fn bump(&mut self) -> Option<char> {
        let c = self.peek_char()?;
        self.pos += c.len_utf8();
        if c == '\n' {
            self.line += 1;
        }
        Some(c)
    }

    /// Skip whitespace and both comment forms.
    fn skip_trivia(&mut self) -> Result<()> {
        loop {
            match (self.peek_char(), self.second_char()) {
                (Some(c), _) if c.is_whitespace() => {
                    self.bump();
                }
                (Some('/'), Some('/')) => {
                    while self.peek_char().is_some_and(|c| c != '\n') {
                        self.bump();
                    }
                }
                (Some('/'), Some('*')) => {
                    let opened = self.line;
                    self.bump();
                    self.bump();
                    loop {
                        match (self.peek_char(), self.second_char()) {
                            (Some('*'), Some('/')) => {
                                self.bump();
                                self.bump();
                                break;
                            }
                            (Some(_), _) => {
                                self.bump();
                            }
                            (None, _) => {
                                return Err(invalid(
                                    FORMAT,
                                    opened,
                                    "this block comment is never closed",
                                ));
                            }
                        }
                    }
                }
                _ => return Ok(()),
            }
        }
    }

    fn take_while(&mut self, keep: impl Fn(char) -> bool) -> &'a str {
        let start = self.pos;
        while self.peek_char().is_some_and(&keep) {
            self.bump();
        }
        &self.src[start..self.pos]
    }

    fn number(&mut self) -> Result<Tok> {
        let line = self.line;
        let start = self.pos;
        let whole = self.take_while(|c| c.is_ascii_digit() || c == '_');
        if whole.starts_with('0')
            && self
                .peek_char()
                .is_some_and(|c| matches!(c, 'x' | 'X' | 'b' | 'B' | 'o' | 'O'))
        {
            return Err(unsupported(
                FORMAT,
                line,
                "a hexadecimal, octal or binary literal",
                "write the number in decimal",
            ));
        }
        let mut float = false;
        if self.peek_char() == Some('.') {
            float = true;
            self.bump();
            self.take_while(|c| c.is_ascii_digit() || c == '_');
        }
        let exponent_follows = matches!(self.peek_char(), Some('e' | 'E'))
            && match self.second_char() {
                Some(c) if c.is_ascii_digit() => true,
                Some('+' | '-') => self.src[self.pos..]
                    .chars()
                    .nth(2)
                    .is_some_and(|c| c.is_ascii_digit()),
                _ => false,
            };
        if exponent_follows {
            float = true;
            self.bump();
            if matches!(self.peek_char(), Some('+' | '-')) {
                self.bump();
            }
            self.take_while(|c| c.is_ascii_digit());
        }
        let raw = &self.src[start..self.pos];
        if self.peek_char().is_some_and(is_ident_start) {
            let suffix = self.take_while(|c| is_ident_start(c) || c.is_ascii_digit());
            return Err(unsupported(
                FORMAT,
                line,
                &format!("the literal `{raw}{suffix}`"),
                "timing and imaginary literals are not read",
            ));
        }
        if raw.starts_with('_') || raw.ends_with('_') || raw.contains("__") {
            return Err(invalid(
                FORMAT,
                line,
                format!("`{raw}` has a misplaced digit separator"),
            ));
        }
        let digits = raw.replace('_', "");
        Ok(if float {
            Tok::Float(digits)
        } else {
            Tok::Int(digits)
        })
    }

    fn string(&mut self) -> Result<Tok> {
        let line = self.line;
        self.bump();
        let body = self.take_while(|c| c != '"' && c != '\n');
        if self.peek_char() != Some('"') {
            return Err(invalid(FORMAT, line, "this string is never closed"));
        }
        self.bump();
        Ok(Tok::Str(body.to_owned()))
    }

    fn next(&mut self) -> Result<Option<Token>> {
        self.skip_trivia()?;
        let line = self.line;
        let Some(c) = self.peek_char() else {
            return Ok(None);
        };
        let tok = if is_ident_start(c) {
            let word = self.take_while(|c| is_ident_start(c) || c.is_ascii_digit());
            Tok::Ident(word.to_owned())
        } else if c.is_ascii_digit()
            || (c == '.' && self.second_char().is_some_and(|d| d.is_ascii_digit()))
        {
            self.number()?
        } else if c == '"' {
            self.string()?
        } else {
            self.bump();
            match (c, self.peek_char()) {
                ('=', Some('=')) => {
                    self.bump();
                    Tok::EqEq
                }
                ('-', Some('>')) => {
                    self.bump();
                    Tok::Arrow
                }
                ('*', Some('*')) => {
                    self.bump();
                    Tok::Pow
                }
                _ => Tok::Punct(c),
            }
        };
        Ok(Some(Token { tok, line }))
    }
}

// ───────────────────────────── values ─────────────────────────────

/// A classical value in an angle expression. OpenQASM 3 keeps integers and
/// floats apart, and so does this: it is what makes `1/2` visible.
#[derive(Debug, Clone, Copy)]
enum Value {
    Int(i64),
    Float(f64),
}

/// Largest integer magnitude an `f64` holds exactly.
const EXACT_INTEGER: i64 = 1 << 53;

impl Value {
    fn float(self, line: usize) -> Result<f64> {
        match self {
            Self::Float(v) => Ok(v),
            Self::Int(v) if v.abs() <= EXACT_INTEGER =>
            {
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "guarded: |v| <= 2^53 converts exactly"
                )]
                Ok(v as f64)
            }
            Self::Int(v) => Err(invalid(
                FORMAT,
                line,
                format!("the integer {v} is not exactly representable as an angle"),
            )),
        }
    }
}

fn overflow(line: usize) -> QError {
    invalid(FORMAT, line, "integer arithmetic overflows 64 bits")
}

fn combine(op: char, a: Value, b: Value, line: usize) -> Result<Value> {
    if let (Value::Int(x), Value::Int(y)) = (a, b) {
        let result = match op {
            '+' => x.checked_add(y),
            '-' => x.checked_sub(y),
            '*' => x.checked_mul(y),
            _ => {
                if y == 0 {
                    return Err(invalid(FORMAT, line, "division by zero"));
                }
                if x.checked_rem(y) != Some(0) {
                    return Err(unsupported(
                        FORMAT,
                        line,
                        &format!("the integer division `{x}/{y}`"),
                        "integer division truncates in OpenQASM 3; write a float literal, \
                         as in `1.0/2`",
                    ));
                }
                x.checked_div(y)
            }
        };
        return result.map(Value::Int).ok_or_else(|| overflow(line));
    }
    let (x, y) = (a.float(line)?, b.float(line)?);
    let result = match op {
        '+' => x + y,
        '-' => x - y,
        '*' => x * y,
        _ => x / y,
    };
    if result.is_finite() {
        Ok(Value::Float(result))
    } else {
        Err(invalid(
            FORMAT,
            line,
            "the expression is not finite (overflow or division by zero)",
        ))
    }
}

// ───────────────────────────── program ─────────────────────────────

#[derive(Debug, Clone)]
struct Register {
    name: String,
    start: usize,
    size: usize,
    /// Declared with a designator (`qubit[3] q`), so a bare `q` is the whole
    /// register and not one qubit.
    indexed: bool,
}

#[derive(Debug, Clone, Copy)]
enum Operand {
    One(usize),
    Whole { start: usize, size: usize },
}

#[derive(Debug, Clone, Copy)]
enum Modifier {
    /// `inv @`
    Inv,
    /// `ctrl @`, once per control.
    Ctrl,
    /// `negctrl @`, once per control.
    NegCtrl,
    /// `pow(k) @` with an integer `k`.
    Pow(i64),
}

/// Statement keywords of the language this reader does not take, each with
/// what it is, so the refusal says more than "unexpected".
const REFUSED_KEYWORDS: [(&str, &str); 31] = [
    ("def", "a subroutine definition"),
    ("defcal", "a calibration definition"),
    ("defcalgrammar", "a calibration grammar"),
    ("cal", "a calibration block"),
    ("extern", "an extern declaration"),
    ("opaque", "an opaque gate declaration"),
    ("for", "a loop"),
    ("while", "a loop"),
    ("switch", "a switch statement"),
    ("else", "an `else` without an `if`"),
    ("break", "loop control"),
    ("continue", "loop control"),
    ("return", "a return statement"),
    ("end", "the `end` statement"),
    ("input", "an input parameter"),
    ("output", "an output declaration"),
    ("const", "a classical declaration"),
    ("let", "an alias"),
    ("int", "a classical declaration"),
    ("uint", "a classical declaration"),
    ("float", "a classical declaration"),
    ("angle", "a classical declaration"),
    ("bool", "a classical declaration"),
    ("complex", "a classical declaration"),
    ("array", "a classical declaration"),
    ("duration", "a timing declaration"),
    ("stretch", "a timing declaration"),
    ("delay", "a delay"),
    ("box", "a box"),
    ("pragma", "a pragma"),
    ("nop", "a `nop`"),
];

/// The phase `stdgates.inc` puts on the control of `cu(θ, φ, λ, γ)` besides
/// the controlled `U`: its definition is `p(γ-θ/2) c; ctrl @ U(θ, φ, λ) c, t;`.
fn cu_control_phase(p: &[f64]) -> f64 {
    let angle = |index: usize| p.get(index).copied().unwrap_or_default();
    angle(3) - angle(0) / 2.0
}

/// What a gate name stands for before any modifier: how many parameters it
/// takes, how many qubits its gates act on, and how many `ctrl @` its
/// `stdgates.inc` definition applies to them. `None` for a name that is no
/// gate of the standard library and not built in.
fn gate_shape(name: &str) -> Option<(usize, usize, usize)> {
    Some(match name {
        "gphase" => (1, 0, 0),
        "U" | "u3" => (3, 1, 0),
        "u2" => (2, 1, 0),
        "rx" | "ry" | "rz" | "p" | "phase" | "u1" => (1, 1, 0),
        "h" | "x" | "y" | "z" | "s" | "sdg" | "sx" | "sxdg" | "t" | "tdg" | "id" => (0, 1, 0),
        "cp" | "cphase" | "crx" | "cry" | "crz" => (1, 1, 1),
        "cu" => (4, 1, 1),
        "ch" => (0, 1, 1),
        "cx" | "CX" | "cnot" | "cy" | "cz" | "swap" => (0, 2, 0),
        "cswap" => (0, 2, 1),
        "ccx" | "ccz" => (0, 3, 0),
        _ => return None,
    })
}

/// The gates of a name's definition, each on local qubits `0..arity`, and
/// the global phase that goes with them. `p` holds as many parameters as
/// [`gate_shape`] says.
///
/// The decompositions of the built-in `U` and of the OpenQASM 2 gates are
/// identities of matrices, global phase included:
/// `U(θ, φ, λ) = e^{iθ/2}·P(φ)·Ry(θ)·P(λ)` and
/// `u3(θ, φ, λ) = e^{-i(θ+φ+λ)/2}·U(θ, φ, λ) = Rz(φ)·Ry(θ)·Rz(λ)`.
fn gate_body(name: &str, p: &[f64]) -> (Vec<Gate>, f64) {
    let angle = |index: usize| p.get(index).copied().unwrap_or_default();
    let (first, second, third) = (angle(0), angle(1), angle(2));
    let gates = match name {
        "gphase" => return (Vec::new(), first),
        // Circuit order is right to left in the product: λ acts first. The
        // target of `cu` sees `U`; the rest of its definition is on the
        // control, in `cu_control_phase`.
        "U" | "cu" => {
            return (
                vec![Gate::Phase(third), Gate::Ry(first), Gate::Phase(second)],
                first / 2.0,
            );
        }
        "u3" => vec![Gate::Rz(third), Gate::Ry(first), Gate::Rz(second)],
        "u2" => vec![
            Gate::Rz(second),
            Gate::Ry(std::f64::consts::FRAC_PI_2),
            Gate::Rz(first),
        ],
        "h" | "ch" => vec![Gate::H],
        "x" => vec![Gate::X],
        "y" => vec![Gate::Y],
        "z" => vec![Gate::Z],
        "s" => vec![Gate::S],
        "sdg" => vec![Gate::Sdg],
        "sx" => vec![Gate::Sx],
        "sxdg" => vec![Gate::Sxdg],
        "t" => vec![Gate::T],
        "tdg" => vec![Gate::Tdg],
        "rx" | "crx" => vec![Gate::Rx(first)],
        "ry" | "cry" => vec![Gate::Ry(first)],
        "rz" | "crz" => vec![Gate::Rz(first)],
        "p" | "phase" | "u1" | "cp" | "cphase" => vec![Gate::Phase(first)],
        "cx" | "CX" | "cnot" => vec![Gate::Cx],
        "cy" => vec![Gate::Cy],
        "cz" => vec![Gate::Cz],
        "swap" | "cswap" => vec![Gate::Swap],
        "ccx" => vec![Gate::Ccx],
        "ccz" => vec![Gate::Ccz],
        // `id`, and any name `gate_shape` does not know.
        _ => Vec::new(),
    };
    (gates, 0.0)
}

/// A gate the program defined: `gate name(parameters) qubits { body }`.
#[derive(Debug, Clone)]
struct Definition {
    name: String,
    parameters: Vec<String>,
    qubits: Vec<String>,
    /// The tokens between the braces, in order.
    body: Vec<Token>,
}

/// What is in force while the body of a definition is read for one call.
struct Scope {
    name: String,
    /// Each parameter's name with the value the call gave it.
    parameters: Vec<(String, f64)>,
    qubits: Vec<String>,
    /// The body's tokens still to read, the next one last.
    rest: Vec<Token>,
    /// How many definitions the body may call: those before its own, so a
    /// gate cannot call itself or a gate defined after it.
    visible: usize,
}

struct Parser<'a> {
    lexer: Lexer<'a>,
    peeked: Option<Token>,
    ctx: &'a Ctx,
    last_line: usize,
    statements: usize,
    stdgates: bool,
    qregs: Vec<Register>,
    cregs: Vec<Register>,
    qubits: usize,
    clbits: usize,
    phases: Vec<f64>,
    ops: Vec<(usize, Instruction)>,
    definitions: Vec<Definition>,
    /// Bodies being read, innermost last; empty at global scope.
    scopes: Vec<Scope>,
    /// Tokens kept in definition bodies, for the memory admission.
    stored_tokens: usize,
    /// Instructions pushed so far, at every level of expansion: an upper
    /// bound on what the reading has built, for the memory admission.
    pushed: usize,
}

impl<'a> Parser<'a> {
    fn new(ctx: &'a Ctx, text: &'a str) -> Self {
        Self {
            lexer: Lexer::new(text),
            peeked: None,
            ctx,
            last_line: 1,
            statements: 0,
            stdgates: false,
            qregs: Vec::new(),
            cregs: Vec::new(),
            qubits: 0,
            clbits: 0,
            phases: Vec::new(),
            ops: Vec::new(),
            definitions: Vec::new(),
            scopes: Vec::new(),
            stored_tokens: 0,
            pushed: 0,
        }
    }

    /// The next token from the body being read, or from the source at global
    /// scope. A body that runs out ends there and never reads on into the
    /// source.
    fn pull(&mut self) -> Result<Option<Token>> {
        match self.scopes.last_mut() {
            Some(scope) => Ok(scope.rest.pop()),
            None => self.lexer.next(),
        }
    }

    fn peek(&mut self) -> Result<Option<&Tok>> {
        if self.peeked.is_none() {
            self.peeked = self.pull()?;
        }
        Ok(self.peeked.as_ref().map(|t| &t.tok))
    }

    fn next(&mut self) -> Result<Option<Token>> {
        let token = match self.peeked.take() {
            Some(token) => Some(token),
            None => self.pull()?,
        };
        if let Some(token) = &token {
            self.last_line = token.line;
        }
        Ok(token)
    }

    /// The next token, which must exist: `what` names what was expected.
    fn require(&mut self, what: &str) -> Result<Token> {
        let line = self.last_line;
        self.next()?.ok_or_else(|| {
            invalid(
                FORMAT,
                line,
                format!("the program ends where {what} was expected"),
            )
        })
    }

    fn expect_punct(&mut self, wanted: char) -> Result<usize> {
        let token = self.require(&format!("`{wanted}`"))?;
        if token.tok == Tok::Punct(wanted) {
            Ok(token.line)
        } else {
            Err(invalid(
                FORMAT,
                token.line,
                format!("expected `{wanted}`, found {}", token.tok.describe()),
            ))
        }
    }

    fn peek_is(&mut self, wanted: char) -> Result<bool> {
        Ok(self.peek()? == Some(&Tok::Punct(wanted)))
    }

    fn expect_ident(&mut self, what: &str) -> Result<(String, usize)> {
        let token = self.require(what)?;
        match token.tok {
            Tok::Ident(name) => Ok((name, token.line)),
            other => Err(invalid(
                FORMAT,
                token.line,
                format!("expected {what}, found {}", other.describe()),
            )),
        }
    }

    /// An unsigned integer literal: a register size or an index.
    fn expect_index(&mut self, what: &str) -> Result<(usize, usize)> {
        let token = self.require(what)?;
        match &token.tok {
            Tok::Int(digits) => digits
                .parse::<usize>()
                .map(|v| (v, token.line))
                .map_err(|_| invalid(FORMAT, token.line, format!("`{digits}` is too large"))),
            Tok::Punct('-') => Err(unsupported(
                FORMAT,
                token.line,
                "a negative index",
                "write the index counted from zero",
            )),
            other => Err(unsupported(
                FORMAT,
                token.line,
                &format!("{} as {what}", other.describe()),
                "only an integer literal is read here",
            )),
        }
    }

    // ── expressions ──

    fn expression(&mut self, depth: usize) -> Result<Value> {
        let mut value = self.term(depth)?;
        loop {
            let op = match self.peek()? {
                Some(Tok::Punct(c @ ('+' | '-'))) => *c,
                _ => return Ok(value),
            };
            let line = self.require("an operator")?.line;
            let rhs = self.term(depth)?;
            value = combine(op, value, rhs, line)?;
        }
    }

    fn term(&mut self, depth: usize) -> Result<Value> {
        let mut value = self.unary(depth)?;
        loop {
            let op = match self.peek()? {
                Some(Tok::Punct(c @ ('*' | '/'))) => *c,
                Some(Tok::Pow) => {
                    return Err(unsupported(
                        FORMAT,
                        self.lexer.line,
                        "the power operator `**`",
                        "write the value out",
                    ));
                }
                _ => return Ok(value),
            };
            let line = self.require("an operator")?.line;
            let rhs = self.unary(depth)?;
            value = combine(op, value, rhs, line)?;
        }
    }

    fn unary(&mut self, depth: usize) -> Result<Value> {
        if depth > MAX_NESTING {
            return Err(unsupported(
                FORMAT,
                self.lexer.line,
                "an expression nested this deeply",
                &format!("expressions stop at {MAX_NESTING} levels"),
            ));
        }
        let token = self.require("an expression")?;
        let line = token.line;
        match token.tok {
            Tok::Punct('-') => match self.unary(depth + 1)? {
                Value::Int(v) => v
                    .checked_neg()
                    .map(Value::Int)
                    .ok_or_else(|| overflow(line)),
                Value::Float(v) => Ok(Value::Float(-v)),
            },
            Tok::Punct('+') => self.unary(depth + 1),
            Tok::Punct('(') => {
                let inner = self.expression(depth + 1)?;
                self.expect_punct(')')?;
                Ok(inner)
            }
            Tok::Int(digits) => digits
                .parse::<i64>()
                .map(Value::Int)
                .map_err(|_| invalid(FORMAT, line, format!("`{digits}` overflows 64 bits"))),
            Tok::Float(digits) => text::decimal(&digits)
                .map(Value::Float)
                .ok_or_else(|| invalid(FORMAT, line, format!("`{digits}` is not a finite number"))),
            Tok::Ident(name) => self.constant(&name, line),
            other => Err(invalid(
                FORMAT,
                line,
                format!("expected an expression, found {}", other.describe()),
            )),
        }
    }

    fn constant(&mut self, name: &str, line: usize) -> Result<Value> {
        let bound = self.scopes.last().and_then(|scope| {
            scope
                .parameters
                .iter()
                .find(|(parameter, _)| parameter == name)
                .map(|(_, value)| *value)
        });
        if let Some(value) = bound {
            return Ok(Value::Float(value));
        }
        let value = match name {
            "pi" | "π" => std::f64::consts::PI,
            "tau" | "τ" => std::f64::consts::TAU,
            "euler" | "ℇ" => std::f64::consts::E,
            _ => {
                let what = if self.peek_is('(')? {
                    format!("the function call `{name}(…)`")
                } else {
                    format!("the identifier `{name}` in an expression")
                };
                return Err(unsupported(
                    FORMAT,
                    line,
                    &what,
                    "only literals, the constants pi, tau and euler, and inside a gate body \
                     the gate's own parameters are read",
                ));
            }
        };
        Ok(Value::Float(value))
    }

    // ── declarations ──

    fn find(&self, name: &str) -> Option<(&Register, bool)> {
        self.qregs
            .iter()
            .find(|r| r.name == name)
            .map(|r| (r, true))
            .or_else(|| {
                self.cregs
                    .iter()
                    .find(|r| r.name == name)
                    .map(|r| (r, false))
            })
    }

    fn declare(
        &mut self,
        quantum: bool,
        name: String,
        size: Option<usize>,
        line: usize,
    ) -> Result<()> {
        if self.find(&name).is_some() {
            return Err(invalid(FORMAT, line, format!("`{name}` is declared twice")));
        }
        if name.starts_with('$') {
            return Err(invalid(FORMAT, line, format!("`{name}` is not a name")));
        }
        if size == Some(0) {
            return Err(invalid(
                FORMAT,
                line,
                format!("register `{name}` has size zero"),
            ));
        }
        let total = if quantum {
            &mut self.qubits
        } else {
            &mut self.clbits
        };
        let width = size.unwrap_or(1);
        let register = Register {
            name,
            start: *total,
            size: width,
            indexed: size.is_some(),
        };
        *total = total
            .checked_add(width)
            .filter(|n| *n <= qemicore_qir::circuit::MAX_QUBITS)
            .ok_or_else(|| {
                unsupported(
                    FORMAT,
                    line,
                    "registers this large",
                    &format!(
                        "a circuit holds at most {} bits of each kind",
                        qemicore_qir::circuit::MAX_QUBITS
                    ),
                )
            })?;
        if quantum {
            self.qregs.push(register);
        } else {
            self.cregs.push(register);
        }
        Ok(())
    }

    /// `qubit[n] q;`, `qubit q;`, `bit[n] c;`, `bit c;`.
    fn typed_declaration(&mut self, quantum: bool, line: usize) -> Result<()> {
        let size = if self.peek_is('[')? {
            self.expect_punct('[')?;
            let (size, _) = self.expect_index("a register size")?;
            self.expect_punct(']')?;
            Some(size)
        } else {
            None
        };
        let (name, _) = self.expect_ident("a register name")?;
        self.end_declaration(line)?;
        self.declare(quantum, name, size, line)
    }

    /// `qreg q[n];`, `creg c[n];` — the OpenQASM 2 spellings the language keeps.
    fn legacy_declaration(&mut self, quantum: bool, line: usize) -> Result<()> {
        let (name, _) = self.expect_ident("a register name")?;
        let size = if self.peek_is('[')? {
            self.expect_punct('[')?;
            let (size, _) = self.expect_index("a register size")?;
            self.expect_punct(']')?;
            Some(size)
        } else {
            None
        };
        self.end_declaration(line)?;
        self.declare(quantum, name, size, line)
    }

    fn end_declaration(&mut self, line: usize) -> Result<()> {
        if self.peek_is('=')? {
            return Err(unsupported(
                FORMAT,
                line,
                "a declaration with an initialiser",
                "declare the register, then assign",
            ));
        }
        self.expect_punct(';').map(|_| ())
    }

    // ── operands ──

    fn index_suffix(&mut self, register: &Register, line: usize) -> Result<Operand> {
        if !self.peek_is('[')? {
            return Ok(if register.indexed {
                Operand::Whole {
                    start: register.start,
                    size: register.size,
                }
            } else {
                Operand::One(register.start)
            });
        }
        self.expect_punct('[')?;
        if self.peek_is('{')? {
            return Err(unsupported(
                FORMAT,
                line,
                "an index set",
                "index one bit at a time",
            ));
        }
        let (index, _) = self.expect_index("an index")?;
        if self.peek_is(':')? {
            return Err(unsupported(
                FORMAT,
                line,
                "a slice",
                "index one bit at a time",
            ));
        }
        self.expect_punct(']')?;
        if index >= register.size {
            return Err(invalid(
                FORMAT,
                line,
                format!(
                    "`{}[{index}]` is outside a register of {}",
                    register.name, register.size
                ),
            ));
        }
        Ok(Operand::One(register.start + index))
    }

    fn operand(&mut self, quantum: bool) -> Result<(Operand, usize)> {
        let kind = if quantum {
            "a qubit"
        } else {
            "a classical bit"
        };
        let (name, line) = self.expect_ident(kind)?;
        self.named_operand(&name, quantum, line).map(|o| (o, line))
    }

    fn named_operand(&mut self, name: &str, quantum: bool, line: usize) -> Result<Operand> {
        if let Some(scope) = self.scopes.last() {
            let gate = scope.name.clone();
            let Some(index) = scope.qubits.iter().position(|q| q == name) else {
                return Err(invalid(
                    FORMAT,
                    line,
                    format!(
                        "`{name}` is not a qubit argument of gate `{gate}`; a gate body names \
                         only its own qubits"
                    ),
                ));
            };
            if self.peek_is('[')? {
                return Err(invalid(
                    FORMAT,
                    line,
                    format!("the qubit argument `{name}` of gate `{gate}` takes no index"),
                ));
            }
            return Ok(Operand::One(index));
        }
        if name.starts_with('$') {
            return Err(unsupported(
                FORMAT,
                line,
                &format!("the physical qubit `{name}`"),
                "declare a register",
            ));
        }
        let register = match self.find(name) {
            Some((register, is_quantum)) if is_quantum == quantum => register.clone(),
            Some(_) => {
                let (is, wanted) = if quantum {
                    ("classical", "a qubit")
                } else {
                    ("quantum", "a classical bit")
                };
                return Err(invalid(
                    FORMAT,
                    line,
                    format!("`{name}` is a {is} register where {wanted} is needed"),
                ));
            }
            None => {
                return Err(invalid(FORMAT, line, format!("`{name}` is not declared")));
            }
        };
        self.index_suffix(&register, line)
    }

    // ── statements ──

    fn push(&mut self, line: usize, instruction: Instruction) {
        self.pushed = self.pushed.saturating_add(1);
        self.ops.push((line, instruction));
    }

    fn measure_into(&mut self, target: Operand, source: Operand, line: usize) -> Result<()> {
        match (source, target) {
            (Operand::One(qubit), Operand::One(clbit)) => {
                self.push(line, Instruction::Measure { qubit, clbit });
            }
            (Operand::Whole { start: q, size: n }, Operand::Whole { start: c, size: m })
                if n == m =>
            {
                for k in 0..n {
                    self.push(
                        line,
                        Instruction::Measure {
                            qubit: q + k,
                            clbit: c + k,
                        },
                    );
                }
            }
            _ => {
                return Err(invalid(
                    FORMAT,
                    line,
                    "a measurement needs one qubit and one bit, or two registers of one size",
                ));
            }
        }
        Ok(())
    }

    /// `measure q -> c;`
    fn measure_arrow(&mut self, line: usize) -> Result<()> {
        let (source, _) = self.operand(true)?;
        if self.peek_is(';')? {
            return Err(unsupported(
                FORMAT,
                line,
                "a measurement whose outcome is discarded",
                "assign it to a classical bit",
            ));
        }
        let arrow = self.require("`->`")?;
        if arrow.tok != Tok::Arrow {
            return Err(invalid(
                FORMAT,
                arrow.line,
                format!("expected `->`, found {}", arrow.tok.describe()),
            ));
        }
        let (target, _) = self.operand(false)?;
        self.expect_punct(';')?;
        self.measure_into(target, source, line)
    }

    /// `c = measure q;`, entered after the name of a classical register.
    fn measure_assignment(&mut self, name: &str, line: usize) -> Result<()> {
        let target = self.named_operand(name, false, line)?;
        self.expect_punct('=')?;
        let keyword = self.require("`measure`")?;
        if keyword.tok != Tok::Ident("measure".into()) {
            return Err(unsupported(
                FORMAT,
                keyword.line,
                "a classical assignment",
                "only `= measure` is read",
            ));
        }
        let (source, _) = self.operand(true)?;
        self.expect_punct(';')?;
        self.measure_into(target, source, line)
    }

    fn reset(&mut self, line: usize) -> Result<()> {
        let (target, _) = self.operand(true)?;
        self.expect_punct(';')?;
        match target {
            Operand::One(qubit) => self.push(line, Instruction::Reset { qubit }),
            Operand::Whole { start, size } => {
                for qubit in start..start + size {
                    self.push(line, Instruction::Reset { qubit });
                }
            }
        }
        Ok(())
    }

    fn gphase(&mut self, line: usize) -> Result<()> {
        self.expect_punct('(')?;
        let phase = self.expression(0)?.float(line)?;
        self.expect_punct(')')?;
        self.expect_punct(';')?;
        self.phases.push(phase);
        Ok(())
    }

    fn include(&mut self, line: usize) -> Result<()> {
        let token = self.require("a file name")?;
        self.expect_punct(';')?;
        match token.tok {
            Tok::Str(name) if name == "stdgates.inc" => {
                self.stdgates = true;
                Ok(())
            }
            Tok::Str(name) => Err(unsupported(
                FORMAT,
                line,
                &format!("the include file \"{name}\""),
                "only stdgates.inc is known; a file is not opened",
            )),
            other => Err(invalid(
                FORMAT,
                line,
                format!("expected a file name, found {}", other.describe()),
            )),
        }
    }

    fn version(&mut self, line: usize) -> Result<()> {
        let token = self.require("a version")?;
        self.expect_punct(';')?;
        match &token.tok {
            Tok::Int(v) | Tok::Float(v) if matches!(v.as_str(), "3" | "3.0" | "3.1") => Ok(()),
            other => Err(unsupported(
                FORMAT,
                line,
                &format!("OPENQASM version {}", other.describe()),
                "versions 3, 3.0 and 3.1 are read; OpenQASM 2 is a different language",
            )),
        }
    }

    /// The classical bit an `if` tests: `c[i]`, `c[i] == 1`, `c[i] == true`.
    fn condition(&mut self, line: usize) -> Result<usize> {
        self.expect_punct('(')?;
        if matches!(self.peek()?, Some(Tok::Punct('!' | '~'))) {
            return Err(unsupported(
                FORMAT,
                line,
                "a negated condition",
                "a gate can be conditioned on a bit holding 1 only",
            ));
        }
        let (target, at) = self.operand(false)?;
        let Operand::One(clbit) = target else {
            return Err(unsupported(
                FORMAT,
                at,
                "a condition on a whole register",
                "a gate can be conditioned on one classical bit",
            ));
        };
        if self.peek()? == Some(&Tok::EqEq) {
            self.require("`==`")?;
            let value = self.require("a value")?;
            let holds_one = match &value.tok {
                Tok::Int(v) => v == "1",
                Tok::Ident(v) => v == "true",
                _ => false,
            };
            if !holds_one {
                return Err(unsupported(
                    FORMAT,
                    value.line,
                    &format!("a condition `== {}`", value.tok.describe()),
                    "a gate can be conditioned on a bit holding 1 only",
                ));
            }
        }
        let close = self.require("`)`")?;
        if close.tok != Tok::Punct(')') {
            return Err(unsupported(
                FORMAT,
                close.line,
                &format!("{} in a condition", close.tok.describe()),
                "only `c[i]`, `c[i] == 1` and `c[i] == true` are read",
            ));
        }
        Ok(clbit)
    }

    fn conditional(&mut self, line: usize) -> Result<()> {
        let clbit = self.condition(line)?;
        if self.peek_is('{')? {
            self.expect_punct('{')?;
            while !self.peek_is('}')? {
                self.conditioned_statement(clbit)?;
            }
            self.expect_punct('}')?;
        } else {
            self.conditioned_statement(clbit)?;
        }
        if matches!(self.peek()?, Some(Tok::Ident(word)) if word == "else") {
            return Err(unsupported(
                FORMAT,
                self.lexer.line,
                "an `else` branch",
                "a gate can be conditioned on a bit holding 1 only",
            ));
        }
        Ok(())
    }

    fn conditioned_statement(&mut self, clbit: usize) -> Result<()> {
        let (name, line) = self.expect_ident("a gate")?;
        if matches!(
            name.as_str(),
            "measure"
                | "reset"
                | "if"
                | "gphase"
                | "qubit"
                | "bit"
                | "qreg"
                | "creg"
                | "include"
                | "gate"
                | "barrier"
        ) || self.find(&name).is_some()
        {
            return Err(unsupported(
                FORMAT,
                line,
                &format!("`{name}` inside an `if`"),
                "only gates can be conditioned",
            ));
        }
        self.gate_application(name, line, Some(clbit))
    }

    /// The count in `ctrl(n) @` or `negctrl(n) @`.
    fn control_count(&mut self, name: &str, line: usize) -> Result<usize> {
        self.expect_punct('(')?;
        let value = self.expression(0)?;
        self.expect_punct(')')?;
        match value {
            Value::Int(n) if n >= 1 => usize::try_from(n)
                .ok()
                .filter(|n| *n <= MAX_NESTING)
                .ok_or_else(|| {
                    unsupported(
                        FORMAT,
                        line,
                        &format!("`{name}({n}) @`"),
                        &format!("modifiers stop at {MAX_NESTING}"),
                    )
                }),
            _ => Err(invalid(
                FORMAT,
                line,
                format!("`{name}(n) @` takes a positive integer"),
            )),
        }
    }

    /// The exponent in `pow(k) @`.
    fn power(&mut self, line: usize) -> Result<i64> {
        self.expect_punct('(')?;
        let value = self.expression(0)?;
        self.expect_punct(')')?;
        match value {
            Value::Int(k) if k.unsigned_abs() <= u64::from(MAX_POWER) => Ok(k),
            Value::Int(k) => Err(unsupported(
                FORMAT,
                line,
                &format!("`pow({k}) @`"),
                &format!("integer powers stop at {MAX_POWER}"),
            )),
            Value::Float(_) => Err(unsupported(
                FORMAT,
                line,
                "`pow(k) @` with a floating-point exponent",
                "a fractional power of a gate has more than one value and the specification \
                 fixes none; only integer powers are read",
            )),
        }
    }

    fn modifiers(&mut self, mut name: String, line: usize) -> Result<(Vec<Modifier>, String)> {
        let mut modifiers = Vec::new();
        loop {
            let (modifier, count) = match name.as_str() {
                "inv" => (Modifier::Inv, 1),
                "ctrl" | "negctrl" => {
                    let count = if self.peek_is('(')? {
                        self.control_count(&name, line)?
                    } else {
                        1
                    };
                    let modifier = if name == "ctrl" {
                        Modifier::Ctrl
                    } else {
                        Modifier::NegCtrl
                    };
                    (modifier, count)
                }
                "pow" => (Modifier::Pow(self.power(line)?), 1),
                _ => return Ok((modifiers, name)),
            };
            self.expect_punct('@')?;
            if modifiers.len() + count > MAX_NESTING {
                return Err(unsupported(
                    FORMAT,
                    line,
                    "this many gate modifiers",
                    &format!("modifiers stop at {MAX_NESTING}"),
                ));
            }
            modifiers.extend(std::iter::repeat_n(modifier, count));
            name = self.expect_ident("a gate")?.0;
        }
    }

    fn parameters(&mut self, line: usize) -> Result<Vec<f64>> {
        let mut parameters = Vec::new();
        if !self.peek_is('(')? {
            return Ok(parameters);
        }
        self.expect_punct('(')?;
        if self.peek_is(')')? {
            self.expect_punct(')')?;
            return Ok(parameters);
        }
        loop {
            parameters.push(self.expression(0)?.float(line)?);
            if parameters.len() > MAX_PARAMETERS {
                return Err(unsupported(
                    FORMAT,
                    line,
                    "a gate call with this many parameters",
                    &format!("a gate here takes at most {MAX_PARAMETERS}"),
                ));
            }
            if self.peek_is(',')? {
                self.expect_punct(',')?;
            } else {
                self.expect_punct(')')?;
                return Ok(parameters);
            }
        }
    }

    fn gate_application(
        &mut self,
        first: String,
        line: usize,
        condition: Option<usize>,
    ) -> Result<()> {
        let (modifiers, name) = self.modifiers(first, line)?;
        if let Some((_, why)) = REFUSED_KEYWORDS.iter().find(|(word, _)| *word == name) {
            return Err(unsupported(
                FORMAT,
                line,
                why,
                "this reader takes gate-level programs",
            ));
        }
        let parameters = self.parameters(line)?;
        let mut operands = Vec::new();
        while !self.peek_is(';')? {
            operands.push(self.operand(true)?.0);
            if operands.len() > MAX_OPERANDS {
                return Err(unsupported(
                    FORMAT,
                    line,
                    "a gate call with this many operands",
                    &format!("a gate here takes at most {MAX_OPERANDS} qubits"),
                ));
            }
            if self.peek_is(',')? {
                self.expect_punct(',')?;
            } else {
                break;
            }
        }
        self.expect_punct(';')?;

        let (mut local, implicit, control_phase) = self.definition(&name, &parameters, line)?;
        let targets = local.qubits();
        let mut controls = implicit;
        for _ in 0..implicit {
            local = self.controlled(&local, false, line)?;
        }
        if control_phase != 0.0 {
            local.gate(Gate::Phase(control_phase), &[targets])?;
        }
        let located = |error| text::at_line(FORMAT, line, error);
        for modifier in modifiers.iter().rev() {
            local = match *modifier {
                Modifier::Inv => local.adjoint().map_err(located)?,
                Modifier::Ctrl | Modifier::NegCtrl => {
                    controls += 1;
                    self.controlled(&local, matches!(modifier, Modifier::NegCtrl), line)?
                }
                Modifier::Pow(k) => {
                    let base = if k < 0 {
                        local.adjoint().map_err(located)?
                    } else {
                        local
                    };
                    let times = u32::try_from(k.unsigned_abs()).map_err(|_| overflow(line))?;
                    qemicore_qir::program::repeat(self.ctx, &base, times).map_err(located)?
                }
            };
        }
        self.emit(&local, targets, controls, &operands, condition, &name, line)
    }

    /// The circuit a gate name and its parameters stand for, on local qubits;
    /// the number of `ctrl @` its standard-library definition applies; and a
    /// phase that definition puts on the first of those controls besides,
    /// which is zero for every gate but `cu`.
    ///
    /// A gate the program defined, before this point, comes first: the only
    /// names a definition can share with the built-in readings are `cnot`,
    /// `sxdg` and `ccz`, which are not in `stdgates.inc`, and the program's
    /// own definition is what it means by them.
    fn definition(
        &mut self,
        name: &str,
        parameters: &[f64],
        line: usize,
    ) -> Result<(Circuit, usize, f64)> {
        let visible = self
            .scopes
            .last()
            .map_or(self.definitions.len(), |scope| scope.visible);
        if let Some(index) = self.definitions[..visible]
            .iter()
            .position(|d| d.name == name)
        {
            return Ok((self.expand(index, parameters, line)?, 0, 0.0));
        }
        let Some((wanted, qubits, controls)) = gate_shape(name) else {
            return Err(invalid(
                FORMAT,
                line,
                format!(
                    "`{name}` is not a gate of stdgates.inc and no gate of that name is defined \
                     before this point"
                ),
            ));
        };
        if parameters.len() != wanted {
            let takes = [
                "no parameter",
                "one parameter",
                "two parameters",
                "three parameters",
                "four parameters",
            ];
            return Err(invalid(
                FORMAT,
                line,
                format!(
                    "`{name}` takes {}, {} given",
                    takes.get(wanted).copied().unwrap_or("fewer parameters"),
                    parameters.len()
                ),
            ));
        }
        // `U` and `gphase` are the language's own; everything else is the library's.
        if !self.stdgates && !matches!(name, "U" | "gphase") {
            return Err(invalid(
                FORMAT,
                line,
                format!("`{name}` is used but the program does not include \"stdgates.inc\""),
            ));
        }
        let (gates, phase) = gate_body(name, parameters);
        let mut local = Circuit::new(qubits, 0)?;
        for gate in gates {
            let on: Vec<usize> = (0..gate.arity()).collect();
            local.gate(gate, &on)?;
        }
        local.add_global_phase(phase)?;
        let control_phase = if name == "cu" {
            cu_control_phase(parameters)
        } else {
            0.0
        };
        Ok((local, controls, control_phase))
    }

    /// The circuit one call of the `index`-th definition stands for: its
    /// body read with the parameters bound to the call's values and its
    /// qubit arguments as local qubits `0..n`, in the order declared.
    fn expand(&mut self, index: usize, parameters: &[f64], line: usize) -> Result<Circuit> {
        let definition = self.definitions[index].clone();
        if parameters.len() != definition.parameters.len() {
            return Err(invalid(
                FORMAT,
                line,
                format!(
                    "gate `{}` is defined with {} parameter(s), {} given",
                    definition.name,
                    definition.parameters.len(),
                    parameters.len()
                ),
            ));
        }
        if self.scopes.len() >= MAX_NESTING {
            return Err(unsupported(
                FORMAT,
                line,
                "gate definitions nested this deeply",
                &format!("a call may reach at most {MAX_NESTING} definitions deep"),
            ));
        }
        let mut rest = definition.body;
        rest.reverse();
        let saved_ops = std::mem::take(&mut self.ops);
        let saved_phases = std::mem::take(&mut self.phases);
        let saved_peek = self.peeked.take();
        self.scopes.push(Scope {
            name: definition.name,
            parameters: definition
                .parameters
                .into_iter()
                .zip(parameters.iter().copied())
                .collect(),
            qubits: definition.qubits,
            rest,
            visible: index,
        });
        let read = self.body();
        let scope = self.scopes.pop();
        let ops = std::mem::replace(&mut self.ops, saved_ops);
        let phases = std::mem::replace(&mut self.phases, saved_phases);
        self.peeked = saved_peek;
        read?;
        let width = scope.map_or(0, |scope| scope.qubits.len());
        let mut local = Circuit::new(width, 0)?;
        for phase in phases {
            local.add_global_phase(phase)?;
        }
        for (at, instruction) in ops {
            let Instruction::Gate {
                gate,
                qubits,
                condition: None,
            } = instruction
            else {
                return Err(QError::Internal {
                    location: format!("{FORMAT}:line {at}"),
                    message: "a gate body produced an instruction that is not a gate".into(),
                });
            };
            local
                .gate(gate, &qubits)
                .map_err(|e| text::at_line(FORMAT, at, e))?;
        }
        Ok(local)
    }

    /// Read the statements of the innermost scope's body until it runs out.
    fn body(&mut self) -> Result<()> {
        while let Some(first) = self.next()? {
            self.ctx.check_cancelled()?;
            self.statement(first)?;
        }
        Ok(())
    }

    /// Refuse a name a new gate definition cannot take.
    fn check_gate_name(&self, name: &str, line: usize) -> Result<()> {
        if RESERVED.contains(&name)
            || REFUSED_KEYWORDS.iter().any(|(word, _)| *word == name)
            || name.starts_with('$')
        {
            return Err(invalid(
                FORMAT,
                line,
                format!("`{name}` is a keyword or a built-in name and cannot name a gate"),
            ));
        }
        if self.stdgates && STDGATES.contains(&name) {
            return Err(invalid(
                FORMAT,
                line,
                format!("`{name}` is defined by stdgates.inc, which the program includes"),
            ));
        }
        if self.definitions.iter().any(|d| d.name == name) {
            return Err(invalid(
                FORMAT,
                line,
                format!("gate `{name}` is defined twice"),
            ));
        }
        if self.find(name).is_some() {
            return Err(invalid(
                FORMAT,
                line,
                format!("`{name}` is already a register"),
            ));
        }
        Ok(())
    }

    /// The tokens of a gate body, after its `{` and up to its `}`.
    fn gate_body_tokens(&mut self) -> Result<Vec<Token>> {
        self.expect_punct('{')?;
        let mut body = Vec::new();
        let mut depth = 0usize;
        loop {
            let token = self.require("the `}` that closes the gate body")?;
            match token.tok {
                Tok::Punct('{') => depth += 1,
                Tok::Punct('}') if depth == 0 => return Ok(body),
                Tok::Punct('}') => depth -= 1,
                _ => {}
            }
            body.push(token);
        }
    }

    /// `gate name(p, …) a, … { … }`: kept, checked for its shape, and read
    /// when it is called, once per call with that call's parameters.
    fn gate_definition(&mut self, line: usize) -> Result<()> {
        let (name, _) = self.expect_ident("a gate name")?;
        self.check_gate_name(&name, line)?;
        let mut parameters: Vec<String> = Vec::new();
        if self.peek_is('(')? {
            self.expect_punct('(')?;
            while !self.peek_is(')')? {
                let (parameter, at) = self.expect_ident("a parameter name")?;
                if parameters.contains(&parameter) || RESERVED.contains(&parameter.as_str()) {
                    return Err(invalid(
                        FORMAT,
                        at,
                        format!(
                            "`{parameter}` cannot be a parameter of gate `{name}`: it is named twice or \
                             is a built-in name"
                        ),
                    ));
                }
                parameters.push(parameter);
                if parameters.len() > MAX_PARAMETERS {
                    return Err(unsupported(
                        FORMAT,
                        at,
                        "a gate definition with this many parameters",
                        &format!("a gate here takes at most {MAX_PARAMETERS}"),
                    ));
                }
                if self.peek_is(',')? {
                    self.expect_punct(',')?;
                } else {
                    break;
                }
            }
            self.expect_punct(')')?;
        }
        let mut qubits: Vec<String> = Vec::new();
        loop {
            let (qubit, at) = self.expect_ident("a qubit argument")?;
            if qubits.contains(&qubit) || parameters.contains(&qubit) {
                return Err(invalid(
                    FORMAT,
                    at,
                    format!("`{qubit}` is named twice in the definition of gate `{name}`"),
                ));
            }
            qubits.push(qubit);
            if qubits.len() > MAX_OPERANDS {
                return Err(unsupported(
                    FORMAT,
                    at,
                    "a gate definition on this many qubits",
                    &format!("a gate here takes at most {MAX_OPERANDS} qubits"),
                ));
            }
            if self.peek_is(',')? {
                self.expect_punct(',')?;
            } else {
                break;
            }
        }
        let body = self.gate_body_tokens()?;
        self.stored_tokens = self.stored_tokens.saturating_add(body.len());
        let bytes = u64::try_from(self.stored_tokens)
            .unwrap_or(u64::MAX)
            .saturating_mul(TOKEN_BYTES);
        self.ctx.memory().check(bytes)?;
        self.definitions.push(Definition {
            name,
            parameters,
            qubits,
            body,
        });
        Ok(())
    }

    /// `barrier a, b;` or `barrier;`: the operands are checked and nothing is
    /// written. A barrier only stops a compiler from moving gates across it;
    /// it changes no state, and the circuit has no instruction for it.
    fn barrier(&mut self) -> Result<()> {
        while !self.peek_is(';')? {
            self.operand(true)?;
            if self.peek_is(',')? {
                self.expect_punct(',')?;
            } else {
                break;
            }
        }
        self.expect_punct(';').map(|_| ())
    }

    /// `local` with one more control, on the qubit after its own. A negative
    /// control is the positive one between two `X` on the control.
    fn controlled(&self, local: &Circuit, negative: bool, line: usize) -> Result<Circuit> {
        if control::needs_scratch(local) {
            return Err(unsupported(
                FORMAT,
                line,
                "a control on a gate that already spans three qubits",
                "the gate set holds no gate on four qubits, and a modifier has no ancilla to \
                 build one with",
            ));
        }
        let located = |error| text::at_line(FORMAT, line, error);
        let positive = control::controlled(self.ctx, local).map_err(located)?;
        if !negative {
            return Ok(positive);
        }
        let control = local.qubits();
        let mut out = Circuit::new(positive.qubits(), 0)?;
        out.gate(Gate::X, &[control])?;
        out.append(&positive)?;
        out.gate(Gate::X, &[control])?;
        Ok(out)
    }

    /// Place `local` on the operands of a statement. Its first `targets`
    /// qubits are the gate's own and take the last operands; each control
    /// added after them takes the operand before the previous one, so the
    /// outermost modifier's control is the first operand, as the language
    /// prepends it.
    #[allow(clippy::too_many_arguments, reason = "one statement's worth of state")]
    fn emit(
        &mut self,
        local: &Circuit,
        targets: usize,
        controls: usize,
        operands: &[Operand],
        condition: Option<usize>,
        name: &str,
        line: usize,
    ) -> Result<()> {
        let arity = targets + controls;
        if let [Operand::Whole { start, size }] = operands
            && arity == 1
        {
            for qubit in *start..*start + *size {
                self.place(local, &[qubit], condition, line)?;
            }
            return Ok(());
        }
        if operands.len() != arity {
            return Err(invalid(
                FORMAT,
                line,
                format!(
                    "`{name}` takes {arity} qubit{}, {} given",
                    if arity == 1 { "" } else { "s" },
                    operands.len()
                ),
            ));
        }
        let mut given = Vec::with_capacity(operands.len());
        for operand in operands {
            match operand {
                Operand::One(qubit) if given.contains(qubit) => {
                    return Err(invalid(
                        FORMAT,
                        line,
                        format!("`{name}` names qubit {qubit} twice"),
                    ));
                }
                Operand::One(qubit) => given.push(*qubit),
                Operand::Whole { .. } => {
                    return Err(unsupported(
                        FORMAT,
                        line,
                        "a multi-qubit gate broadcast over a register",
                        "name each qubit",
                    ));
                }
            }
        }
        let placed: Vec<usize> = (0..arity)
            .map(|local_qubit| {
                if local_qubit < targets {
                    given[controls + local_qubit]
                } else {
                    given[controls - 1 - (local_qubit - targets)]
                }
            })
            .collect();
        self.place(local, &placed, condition, line)
    }

    /// Append `local` with its qubit `j` on `placed[j]`.
    fn place(
        &mut self,
        local: &Circuit,
        placed: &[usize],
        condition: Option<usize>,
        line: usize,
    ) -> Result<()> {
        let finite = local.global_phase().is_finite()
            && local
                .instructions()
                .iter()
                .all(|instruction| match instruction {
                    Instruction::Gate { gate, .. } => gate.angle().is_none_or(f64::is_finite),
                    _ => true,
                });
        if !finite {
            return Err(invalid(
                FORMAT,
                line,
                "the angles of this statement do not stay finite once it is written out",
            ));
        }
        if local.global_phase() != 0.0 {
            if condition.is_some() {
                return Err(unsupported(
                    FORMAT,
                    line,
                    "a gate whose reading carries a global phase, inside an `if`",
                    "a circuit has one unconditional global phase; `U(θ, φ, λ)` carries e^{iθ/2}",
                ));
            }
            self.phases.push(local.global_phase());
        }
        if local.len() > 1 {
            // A statement that expands is not covered by the admission of
            // the source, which counts one instruction per statement.
            let total = u64::try_from(self.pushed.saturating_add(local.len()))
                .unwrap_or(u64::MAX)
                .saturating_mul(INSTRUCTION_BYTES);
            self.ctx.memory().check(total)?;
        }
        for instruction in local.instructions() {
            if let Instruction::Gate { gate, qubits, .. } = instruction {
                let qubits = qubits
                    .iter()
                    .map(|q| {
                        placed.get(*q).copied().ok_or_else(|| QError::Internal {
                            location: format!("{FORMAT}:line {line}"),
                            message: format!("local qubit {q} has no operand"),
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                self.push(
                    line,
                    Instruction::Gate {
                        gate: *gate,
                        qubits,
                        condition,
                    },
                );
            }
        }
        Ok(())
    }

    fn statement(&mut self, first: Token) -> Result<()> {
        let line = first.line;
        let name = match first.tok {
            Tok::Ident(name) => name,
            Tok::Punct(';') => return Ok(()),
            Tok::Punct('@') => {
                return Err(unsupported(FORMAT, line, "an annotation", ""));
            }
            Tok::Punct('#') => {
                return Err(unsupported(FORMAT, line, "a pragma", ""));
            }
            other => {
                return Err(invalid(
                    FORMAT,
                    line,
                    format!("a statement cannot start with {}", other.describe()),
                ));
            }
        };
        if let Some(scope) = self.scopes.last()
            && (matches!(
                name.as_str(),
                "OPENQASM"
                    | "include"
                    | "qubit"
                    | "bit"
                    | "qreg"
                    | "creg"
                    | "gate"
                    | "barrier"
                    | "reset"
                    | "measure"
                    | "if"
            ) || matches!(self.find(&name), Some((_, false))))
        {
            return Err(invalid(
                FORMAT,
                line,
                format!(
                    "`{name}` cannot appear in the body of gate `{}`: a body holds gate calls \
                     and gphase only",
                    scope.name
                ),
            ));
        }
        match name.as_str() {
            "OPENQASM" => {
                if self.statements == 0 {
                    self.version(line)
                } else {
                    Err(invalid(
                        FORMAT,
                        line,
                        "the version must be the first statement",
                    ))
                }
            }
            "include" => self.include(line),
            "qubit" => self.typed_declaration(true, line),
            "bit" => self.typed_declaration(false, line),
            "qreg" => self.legacy_declaration(true, line),
            "creg" => self.legacy_declaration(false, line),
            "gphase" => self.gphase(line),
            "gate" => self.gate_definition(line),
            "barrier" => self.barrier(),
            "reset" => self.reset(line),
            "measure" => self.measure_arrow(line),
            "if" => self.conditional(line),
            _ if matches!(self.find(&name), Some((_, false))) => {
                self.measure_assignment(&name, line)
            }
            _ => self.gate_application(name, line, None),
        }
    }

    fn program(&mut self) -> Result<()> {
        while let Some(first) = self.next()? {
            if self.statements.is_multiple_of(text::CANCEL_STRIDE) {
                self.ctx.check_cancelled()?;
            }
            self.statement(first)?;
            self.statements += 1;
        }
        Ok(())
    }
}

/// Read an OpenQASM 3 program into a circuit.
///
/// The subset is the one the module documentation states. Registers are laid
/// out in declaration order; a bit of the `k`-th declared register follows
/// every bit of the registers before it.
///
/// # Errors
/// [`QError::InvalidInput`] with a line number for text that is not valid in
/// the subset — a syntax error, an undeclared or out-of-range operand, a gate
/// given the wrong number of parameters or qubits. [`QError::Unsupported`]
/// with a line number for a construct of the language this reader does not
/// take, named; for a source above
/// [`MAX_SOURCE_BYTES`](crate::text::MAX_SOURCE_BYTES); and for registers
/// above the circuit's limit. [`QError::MemoryExceeded`] and
/// [`QError::Cancelled`] from the context.
pub fn run(ctx: &Ctx, text: &str) -> Result<Circuit> {
    text::admit(ctx, FORMAT, text, BYTES_PER_SOURCE_BYTE)?;
    let mut parser = Parser::new(ctx, text);
    parser.program()?;
    let mut circuit = Circuit::new(parser.qubits, parser.clbits)?;
    for phase in &parser.phases {
        circuit.add_global_phase(*phase)?;
    }
    if !circuit.global_phase().is_finite() {
        return Err(text::invalid_whole(
            FORMAT,
            "the global phases of the program sum to a value that is not finite",
        ));
    }
    for (line, instruction) in parser.ops {
        let pushed = match instruction {
            Instruction::Gate {
                gate,
                qubits,
                condition: None,
            } => circuit.gate(gate, &qubits).map(|_| ()),
            Instruction::Gate {
                gate,
                qubits,
                condition: Some(clbit),
            } => circuit.gate_if(clbit, gate, &qubits).map(|_| ()),
            Instruction::Measure { qubit, clbit } => circuit.measure(qubit, clbit).map(|_| ()),
            Instruction::Reset { qubit } => circuit.reset(qubit).map(|_| ()),
        };
        pushed.map_err(|e| text::at_line(FORMAT, line, e))?;
    }
    Ok(circuit)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens(src: &str) -> Vec<Tok> {
        let mut lexer = Lexer::new(src);
        let mut out = Vec::new();
        while let Some(token) = lexer.next().unwrap() {
            out.push(token.tok);
        }
        out
    }

    #[test]
    fn the_lexer_separates_numbers_names_and_compound_punctuation() {
        assert_eq!(
            tokens("rz(1e-7) q[1_0]; // tail\n/* a\nb */ c -> d == 3.5E+2 ** π"),
            vec![
                Tok::Ident("rz".into()),
                Tok::Punct('('),
                Tok::Float("1e-7".into()),
                Tok::Punct(')'),
                Tok::Ident("q".into()),
                Tok::Punct('['),
                Tok::Int("10".into()),
                Tok::Punct(']'),
                Tok::Punct(';'),
                Tok::Ident("c".into()),
                Tok::Arrow,
                Tok::Ident("d".into()),
                Tok::EqEq,
                Tok::Float("3.5E+2".into()),
                Tok::Pow,
                Tok::Ident("π".into()),
            ]
        );
        // A leading point is a float; a bare point is punctuation.
        assert_eq!(tokens(".5"), vec![Tok::Float(".5".into())]);
        assert_eq!(tokens("."), vec![Tok::Punct('.')]);
    }

    #[test]
    fn the_lexer_counts_lines_through_comments() {
        let mut lexer = Lexer::new("a\n/* x\n y */\n// z\nb");
        assert_eq!(lexer.next().unwrap().unwrap().line, 1);
        assert_eq!(lexer.next().unwrap().unwrap().line, 5);
        assert!(Lexer::new("/* open").next().is_err());
        assert!(Lexer::new("10ns").next().is_err());
        assert!(Lexer::new("0x1F").next().is_err());
        assert!(Lexer::new("1__0").next().is_err());
        assert!(Lexer::new("\"open").next().is_err());
    }

    #[test]
    fn integers_and_floats_combine_as_the_language_says() {
        let int = |v| Value::Int(v);
        assert!(matches!(combine('/', int(6), int(3), 1), Ok(Value::Int(2))));
        assert!(matches!(
            combine('/', int(1), int(2), 1),
            Err(QError::Unsupported { .. })
        ));
        assert!(combine('/', int(1), int(0), 1).is_err());
        assert!(combine('*', int(i64::MAX), int(2), 1).is_err());
        assert!(combine('/', int(i64::MIN), int(-1), 1).is_err());
        assert!(combine('/', Value::Float(1.0), int(0), 1).is_err());
        let Ok(Value::Float(half)) = combine('/', Value::Float(1.0), int(2), 1) else {
            panic!("a float quotient");
        };
        assert_eq!(half.to_bits(), 0.5_f64.to_bits());
        assert!(int(EXACT_INTEGER + 1).float(1).is_err());
    }

    #[test]
    fn the_refused_keyword_table_has_no_name_the_reader_takes() {
        for (word, why) in REFUSED_KEYWORDS {
            assert!(
                !matches!(
                    word,
                    "include"
                        | "qubit"
                        | "bit"
                        | "qreg"
                        | "creg"
                        | "gphase"
                        | "reset"
                        | "measure"
                        | "if"
                        | "inv"
                        | "ctrl"
                ),
                "{word}"
            );
            assert!(!why.is_empty());
        }
    }
}

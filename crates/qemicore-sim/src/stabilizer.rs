//! Stabilizer (Clifford) simulation by the Aaronson–Gottesman tableau.
//!
//! A stabilizer state on `n` qubits is the unique state fixed by `n`
//! independent commuting Pauli operators. Tracking those `n` generators
//! through a circuit of Clifford gates and Pauli measurements costs `O(n²)`
//! bits, not `2^n` amplitudes, which is what puts a quantum-error-correcting
//! code — thousands of qubits, nothing but Clifford gates and measurements —
//! within reach of an exact simulation. This module is the validator for such
//! circuits.
//!
//! # Representation
//!
//! The tableau holds `2n` rows: rows `0..n` are the *destabilizers* and rows
//! `n..2n` the *stabilizer generators*. Row `i` and row `n + i` anticommute
//! and every other pair commutes; the destabilizers are what make a
//! measurement `O(n²)` instead of a Gaussian elimination. A row is a Pauli
//! string in the symplectic representation `qemicore_ops` uses — an `x` bit
//! and a `z` bit per qubit, both set meaning the Hermitian `Y` — packed 64
//! qubits to a word, and a sign bit. Destabilizer signs carry no meaning and
//! are not maintained.
//!
//! # Conventions
//!
//! Qubit `j` is bit `j`, least significant first. A measurement outcome
//! `true` is the eigenvalue `−1`, the classical bit `1`. The circuit's global
//! phase has no representation in a tableau — a stabilizer state is a ray —
//! and is dropped; nothing this module returns depends on it.
//!
//! # Measurement and the seed
//!
//! `Measure` and `Reset` each consume exactly one draw of the stream in
//! [`crate::rng`], whether or not the outcome was determined, and a random
//! outcome reads `1` when the draw is below one half. That is the rule the
//! statevector backend follows, so the two agree outcome for outcome on one
//! seed. Every outcome is reported with whether it was determined by the
//! state or drawn.
//!
//! # Limits
//!
//! [`MAX_QUBITS`] qubits. Only the Clifford gates of the logical gate set are
//! simulated; anything else is refused by name before the first instruction
//! runs. A rotation is refused even at a multiple of `π/2`: deciding that
//! from a float is a tolerance, and `crate::logical` is where it is stated.

use qemicore_common::ctx::{Ctx, MemoryBudget};
use qemicore_common::{QError, Result};
use qemicore_ops::{Pauli, PauliString};
use qemicore_qir::circuit::{Circuit, Gate, Instruction};

use crate::rng::SplitMix64;

/// Largest register a tableau is built for: the largest a circuit may declare.
pub const MAX_QUBITS: usize = 4096;

/// A draw below this reads `1` when the outcome of a measurement is random.
const RANDOM_OUTCOME_THRESHOLD: f64 = 0.5;

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn internal(message: &str) -> QError {
    QError::Internal {
        location: "qemicore_sim::stabilizer".into(),
        message: message.into(),
    }
}

/// Power of `i`, modulo four after summation, in the qubit-wise product
/// `left · right` of two packed Pauli words.
///
/// The six ordered pairs of distinct non-identity Paulis each contribute
/// `i` or `−i`: `XY`, `YZ`, `ZX` give `+i` and the reverses `−i`, which is
/// counted as `i³`.
fn phase_exponent(x1: u64, z1: u64, x2: u64, z2: u64) -> u32 {
    let plus = (x1 & !z1 & x2 & z2) | (x1 & z1 & !x2 & z2) | (!x1 & z1 & x2 & !z2);
    let minus = (x1 & z1 & x2 & !z2) | (!x1 & z1 & x2 & z2) | (x1 & !z1 & !x2 & z2);
    plus.count_ones() + 3 * minus.count_ones()
}

/// `acc ← left · acc` on packed words; returns the power of `i`, modulo four,
/// of the product's phase, both signs included.
fn multiply_into(
    left_x: &[u64],
    left_z: &[u64],
    left_negative: bool,
    acc_x: &mut [u64],
    acc_z: &mut [u64],
    acc_negative: bool,
) -> u32 {
    let mut exponent = 2 * (u32::from(left_negative) + u32::from(acc_negative));
    for (((&x1, &z1), x2), z2) in left_x.iter().zip(left_z).zip(acc_x).zip(acc_z) {
        exponent += phase_exponent(x1, z1, *x2, *z2);
        *x2 ^= x1;
        *z2 ^= z1;
    }
    exponent % 4
}

/// Whether two packed Pauli strings anticommute: the symplectic product.
fn anticommute(x1: &[u64], z1: &[u64], x2: &[u64], z2: &[u64]) -> bool {
    let mut parity = 0;
    for (((a, b), c), d) in x1.iter().zip(z1).zip(x2).zip(z2) {
        parity ^= ((a & d) ^ (b & c)).count_ones() & 1;
    }
    parity == 1
}

/// A Pauli string of any length with a sign: `±P₀ ⊗ P₁ ⊗ …`.
///
/// `qemicore_ops::PauliString` stops at 64 qubits; this is the same symplectic
/// representation over as many words as the register needs.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SignedPauli {
    qubits: usize,
    x: Vec<u64>,
    z: Vec<u64>,
    negative: bool,
}

impl SignedPauli {
    /// `+I` on every qubit.
    #[must_use]
    pub fn identity(qubits: usize) -> Self {
        let words = qubits.div_ceil(64);
        Self {
            qubits,
            x: vec![0; words],
            z: vec![0; words],
            negative: false,
        }
    }

    /// The string with the listed factors and identity elsewhere.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a qubit outside the register or named
    /// twice.
    pub fn from_sparse(qubits: usize, factors: &[(usize, Pauli)], negative: bool) -> Result<Self> {
        let mut out = Self::identity(qubits);
        out.negative = negative;
        for &(q, pauli) in factors {
            if q >= qubits {
                return Err(invalid(
                    "pauli.qubit",
                    format!("qubit {q} is outside a register of {qubits}"),
                ));
            }
            if out.at(q) != Pauli::I {
                return Err(invalid(
                    "pauli.qubit",
                    format!("qubit {q} is given two factors"),
                ));
            }
            let (x, z) = pauli.bits();
            out.x[q / 64] |= u64::from(x) << (q % 64);
            out.z[q / 64] |= u64::from(z) << (q % 64);
        }
        Ok(out)
    }

    /// A string from a label such as `"XIZY"`, `"+XX"` or `"-ZZI"`, qubit
    /// zero first.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a character other than `I`, `X`, `Y`, `Z`
    /// after the optional sign.
    pub fn from_label(label: &str) -> Result<Self> {
        let (negative, body) = match label.as_bytes().first() {
            Some(b'-') => (true, &label[1..]),
            Some(b'+') => (false, &label[1..]),
            _ => (false, label),
        };
        let mut out = Self::identity(body.chars().count());
        out.negative = negative;
        for (q, c) in body.chars().enumerate() {
            let (x, z) = match c {
                'I' => (false, false),
                'X' => (true, false),
                'Y' => (true, true),
                'Z' => (false, true),
                other => {
                    return Err(invalid(
                        "pauli.label",
                        format!("`{other}` is not one of I, X, Y, Z"),
                    ));
                }
            };
            out.x[q / 64] |= u64::from(x) << (q % 64);
            out.z[q / 64] |= u64::from(z) << (q % 64);
        }
        Ok(out)
    }

    /// A string of `qemicore_ops` placed on a register of `qubits` qubits.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when the string acts outside the register.
    pub fn from_string(qubits: usize, string: &PauliString, negative: bool) -> Result<Self> {
        if qubits < 64 && (string.x | string.z) >> qubits != 0 {
            return Err(invalid(
                "pauli.string",
                format!("the Pauli string acts outside a register of {qubits} qubits"),
            ));
        }
        let mut out = Self::identity(qubits);
        out.negative = negative;
        if let (Some(x), Some(z)) = (out.x.first_mut(), out.z.first_mut()) {
            *x = string.x;
            *z = string.z;
        }
        Ok(out)
    }

    /// The unsigned string, when the register fits `qemicore_ops`' 64 qubits.
    #[must_use]
    pub fn to_string_unsigned(&self) -> Option<PauliString> {
        (self.qubits <= 64).then(|| PauliString {
            x: self.x.first().copied().unwrap_or(0),
            z: self.z.first().copied().unwrap_or(0),
        })
    }

    /// Size of the register.
    #[must_use]
    pub const fn qubits(&self) -> usize {
        self.qubits
    }

    /// Whether the sign is `−`.
    #[must_use]
    pub const fn negative(&self) -> bool {
        self.negative
    }

    /// The factor on one qubit; identity outside the register.
    #[must_use]
    pub fn at(&self, qubit: usize) -> Pauli {
        if qubit >= self.qubits {
            return Pauli::I;
        }
        let x = (self.x[qubit / 64] >> (qubit % 64)) & 1 == 1;
        let z = (self.z[qubit / 64] >> (qubit % 64)) & 1 == 1;
        match (x, z) {
            (false, false) => Pauli::I,
            (true, false) => Pauli::X,
            (true, true) => Pauli::Y,
            (false, true) => Pauli::Z,
        }
    }

    /// Number of qubits the string acts on non-trivially.
    #[must_use]
    pub fn weight(&self) -> u32 {
        self.x
            .iter()
            .zip(&self.z)
            .map(|(x, z)| (x | z).count_ones())
            .sum()
    }

    /// Whether the two strings commute.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for strings on registers of different sizes.
    pub fn commutes(&self, other: &Self) -> Result<bool> {
        self.same_register(other)?;
        Ok(!anticommute(&self.x, &self.z, &other.x, &other.z))
    }

    /// `self · other`, for two strings that commute.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for strings on different registers, or that
    /// anticommute — their product is `±i` times a string and has no sign.
    pub fn product(&self, other: &Self) -> Result<Self> {
        self.same_register(other)?;
        let mut out = other.clone();
        let exponent = multiply_into(
            &self.x,
            &self.z,
            self.negative,
            &mut out.x,
            &mut out.z,
            other.negative,
        );
        if !exponent.is_multiple_of(2) {
            return Err(invalid(
                "pauli.product",
                "the strings anticommute, so their product is not ± a Pauli string".into(),
            ));
        }
        out.negative = exponent == 2;
        Ok(out)
    }

    /// A label like `+XIZY`, sign first and then qubit zero first.
    #[must_use]
    pub fn label(&self) -> String {
        let sign = if self.negative { '-' } else { '+' };
        std::iter::once(sign)
            .chain((0..self.qubits).map(|q| match self.at(q) {
                Pauli::I => 'I',
                Pauli::X => 'X',
                Pauli::Y => 'Y',
                Pauli::Z => 'Z',
            }))
            .collect()
    }

    fn same_register(&self, other: &Self) -> Result<()> {
        if self.qubits != other.qubits {
            return Err(invalid(
                "pauli.qubits",
                format!(
                    "strings on {} and {} qubits are on different registers",
                    self.qubits, other.qubits
                ),
            ));
        }
        Ok(())
    }
}

/// Rows `target` (mutable) and `source` of a row-major array of `w`-word rows.
fn two_rows(data: &mut [u64], w: usize, target: usize, source: usize) -> (&mut [u64], &[u64]) {
    if target < source {
        let (head, tail) = data.split_at_mut(source * w);
        (&mut head[target * w..(target + 1) * w], &tail[..w])
    } else {
        let (head, tail) = data.split_at_mut(target * w);
        (&mut tail[..w], &head[source * w..(source + 1) * w])
    }
}

/// The outcome of one measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Measurement {
    /// `true` for the eigenvalue `−1`, the classical bit `1`.
    pub outcome: bool,
    /// Whether the state determined the outcome; `false` when it was drawn.
    pub deterministic: bool,
}

/// One `Measure` or `Reset` of a circuit, as it happened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Record {
    /// Index of the instruction in the circuit.
    pub instruction: usize,
    /// The qubit measured.
    pub qubit: usize,
    /// The outcome and whether it was determined.
    pub measurement: Measurement,
    /// Whether the instruction was a `Reset`, whose outcome is discarded.
    pub reset: bool,
}

/// How a run is seeded.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Options {
    /// Seed of the measurement stream; `None` takes `Ctx::seed`.
    pub seed: Option<u64>,
}

/// What a run returns.
#[derive(Debug, Clone)]
pub struct Output {
    /// The final state.
    pub tableau: Tableau,
    /// The classical register; a bit never written reads `false`.
    pub clbits: Vec<bool>,
    /// Every measurement and reset, in execution order.
    pub records: Vec<Record>,
}

/// How one qubit of a shot gets its outcome.
#[derive(Debug, Clone)]
enum ShotRule {
    /// From the shot's own draw.
    Drawn,
    /// From the state and the outcomes drawn before it: `negative`
    /// exclusive-or the parity of the drawn outcomes at the positions `set`.
    Determined {
        /// The outcome when every outcome of `set` read `0`.
        negative: bool,
        /// Positions in the shot, one bit each.
        set: Vec<u64>,
    },
}

/// The outcomes of measuring a list of qubits of one stabilizer state, a
/// shot at a time: [`Tableau::shot_sampler`].
#[derive(Debug, Clone)]
pub struct ShotSampler {
    rules: Vec<ShotRule>,
    /// Words of a set of positions.
    width: usize,
}

impl ShotSampler {
    /// One shot: the outcome of every qubit, in the order the sampler was
    /// built for, into `outcome` (cleared first). Consumes one draw a qubit,
    /// determined or not, as a measurement does.
    pub fn shot(&self, rng: &mut SplitMix64, outcome: &mut Vec<bool>) {
        outcome.clear();
        let mut drawn = vec![0u64; self.width];
        for (position, rule) in self.rules.iter().enumerate() {
            let draw = rng.next_f64();
            let bit = match rule {
                ShotRule::Drawn => {
                    let bit = draw < RANDOM_OUTCOME_THRESHOLD;
                    drawn[position / 64] |= u64::from(bit) << (position % 64);
                    bit
                }
                ShotRule::Determined { negative, set } => {
                    let parity = set
                        .iter()
                        .zip(&drawn)
                        .fold(0, |acc, (a, b)| acc ^ ((a & b).count_ones() & 1));
                    negative ^ (parity == 1)
                }
            };
            outcome.push(bit);
        }
    }

    /// Qubits a shot reads.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rules.len()
    }

    /// Whether a shot reads no qubit.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }
}

/// The stabilizer tableau of an `n`-qubit stabilizer state.
#[derive(Debug, Clone)]
pub struct Tableau {
    qubits: usize,
    words: usize,
    /// `x` bits, row-major: `2n` rows of `words` words.
    x: Vec<u64>,
    /// `z` bits, same layout.
    z: Vec<u64>,
    /// One sign per row.
    sign: Vec<bool>,
}

/// What a one-qubit Clifford does to the `(x, z)` bits of a row at its
/// qubit: the new bits and whether the row's sign flips.
type OneQubitRule = fn(bool, bool) -> (bool, bool, bool);

/// The conjugation rule of a one-qubit Clifford gate, `None` for any other.
///
/// Each rule is the action `P ↦ U P U†` on `X`, `Y`, `Z`, written on the
/// symplectic bits: `H` exchanges `X` and `Z` and negates `Y`; `S` sends
/// `X → Y → −X`; `√X` sends `Z → −Y → −Z`; the daggers run the other way.
fn one_qubit_rule(gate: Gate) -> Option<OneQubitRule> {
    Some(match gate {
        Gate::H => |x: bool, z: bool| (z, x, x & z),
        Gate::X => |x: bool, z: bool| (x, z, z),
        Gate::Y => |x: bool, z: bool| (x, z, x ^ z),
        Gate::Z => |x: bool, z: bool| (x, z, x),
        Gate::S => |x: bool, z: bool| (x, x ^ z, x & z),
        Gate::Sdg => |x: bool, z: bool| (x, x ^ z, x && !z),
        Gate::Sx => |x: bool, z: bool| (x ^ z, z, z && !x),
        Gate::Sxdg => |x: bool, z: bool| (x ^ z, z, x & z),
        _ => return None,
    })
}

fn refuse_non_clifford(gate: Gate) -> QError {
    QError::Unsupported {
        what: format!(
            "the non-Clifford gate `{}` on the stabilizer backend",
            gate.name()
        ),
        hint: Some(
            "a tableau simulates h, x, y, z, s, sdg, sx, sxdg, cx, cy, cz and swap; a \
             rotation is refused even at a multiple of π/2, and qemicore_sim::logical \
             lowers those under a stated tolerance"
                .into(),
        ),
    }
}

impl Tableau {
    /// The tableau of `|0…0⟩`: stabilizers `Z_j`, destabilizers `X_j`.
    ///
    /// # Errors
    /// [`QError::Unsupported`] above [`MAX_QUBITS`];
    /// [`QError::MemoryExceeded`] when the `n²/2` bytes do not fit the budget.
    pub fn new(ctx: &Ctx, qubits: usize) -> Result<Self> {
        if qubits > MAX_QUBITS {
            return Err(QError::Unsupported {
                what: format!("a stabilizer tableau on {qubits} qubits"),
                hint: Some(format!("this backend stops at {MAX_QUBITS} qubits")),
            });
        }
        let words = qubits.div_ceil(64);
        let cells = 2 * qubits * words;
        let bytes = u64::try_from(2 * cells * size_of::<u64>() + 2 * qubits).unwrap_or(u64::MAX);
        if bytes >= MemoryBudget::THRESHOLD {
            ctx.memory().check(bytes)?;
        }
        let mut x = vec![0; cells];
        let mut z = vec![0; cells];
        for q in 0..qubits {
            x[q * words + q / 64] = 1 << (q % 64);
            z[(qubits + q) * words + q / 64] = 1 << (q % 64);
        }
        Ok(Self {
            qubits,
            words,
            x,
            z,
            sign: vec![false; 2 * qubits],
        })
    }

    /// Number of qubits.
    #[must_use]
    pub const fn qubits(&self) -> usize {
        self.qubits
    }

    fn row_x(&self, row: usize) -> &[u64] {
        &self.x[row * self.words..(row + 1) * self.words]
    }

    fn row_z(&self, row: usize) -> &[u64] {
        &self.z[row * self.words..(row + 1) * self.words]
    }

    fn check_qubit(&self, qubit: usize) -> Result<()> {
        if qubit >= self.qubits {
            return Err(invalid(
                "stabilizer.qubit",
                format!("qubit {qubit} is outside a register of {}", self.qubits),
            ));
        }
        Ok(())
    }

    fn check_register(&self, pauli: &SignedPauli) -> Result<()> {
        if pauli.qubits != self.qubits {
            return Err(invalid(
                "stabilizer.pauli",
                format!(
                    "the Pauli string is on {} qubits and the tableau on {}",
                    pauli.qubits, self.qubits
                ),
            ));
        }
        Ok(())
    }

    fn one_qubit(&mut self, rule: OneQubitRule, qubit: usize) {
        let (word, shift) = (qubit / 64, qubit % 64);
        let mask = 1u64 << shift;
        for row in 0..2 * self.qubits {
            let at = row * self.words + word;
            let (x, z) = (self.x[at] & mask != 0, self.z[at] & mask != 0);
            let (nx, nz, flip) = rule(x, z);
            self.x[at] = (self.x[at] & !mask) | (u64::from(nx) << shift);
            self.z[at] = (self.z[at] & !mask) | (u64::from(nz) << shift);
            self.sign[row] ^= flip;
        }
    }

    /// `CX`: `X_c → X_c X_t`, `Z_t → Z_c Z_t`, and the sign flips exactly
    /// when the row holds `X_c Z_t` with `x_t = z_c` (Aaronson–Gottesman).
    fn controlled_x(&mut self, control: usize, target: usize) {
        let (cw, cs) = (control / 64, control % 64);
        let (tw, ts) = (target / 64, target % 64);
        for row in 0..2 * self.qubits {
            let base = row * self.words;
            let xc = (self.x[base + cw] >> cs) & 1;
            let zc = (self.z[base + cw] >> cs) & 1;
            let xt = (self.x[base + tw] >> ts) & 1;
            let zt = (self.z[base + tw] >> ts) & 1;
            self.sign[row] ^= (xc & zt & (xt ^ zc ^ 1)) == 1;
            self.x[base + tw] ^= xc << ts;
            self.z[base + cw] ^= zt << cs;
        }
    }

    fn swap(&mut self, a: usize, b: usize) {
        let (aw, a_shift) = (a / 64, a % 64);
        let (bw, b_shift) = (b / 64, b % 64);
        for row in 0..2 * self.qubits {
            let base = row * self.words;
            for bits in [&mut self.x, &mut self.z] {
                let pa = (bits[base + aw] >> a_shift) & 1;
                let pb = (bits[base + bw] >> b_shift) & 1;
                let differ = pa ^ pb;
                bits[base + aw] ^= differ << a_shift;
                bits[base + bw] ^= differ << b_shift;
            }
        }
    }

    /// Apply one Clifford gate.
    ///
    /// # Errors
    /// [`QError::Unsupported`], naming the gate, for anything outside the
    /// Clifford gates of the logical gate set; [`QError::InvalidInput`] for a
    /// wrong operand count, an operand outside the register or a repeated one.
    pub fn apply_gate(&mut self, gate: Gate, qubits: &[usize]) -> Result<()> {
        if !gate.is_clifford() {
            return Err(refuse_non_clifford(gate));
        }
        if qubits.len() != gate.arity() {
            return Err(invalid(
                "stabilizer.gate",
                format!(
                    "{} takes {} qubits, {} given",
                    gate.name(),
                    gate.arity(),
                    qubits.len()
                ),
            ));
        }
        for (i, &q) in qubits.iter().enumerate() {
            self.check_qubit(q)?;
            if qubits[..i].contains(&q) {
                return Err(invalid(
                    "stabilizer.gate",
                    format!("{} names qubit {q} twice", gate.name()),
                ));
            }
        }
        let rule = |g: Gate| {
            one_qubit_rule(g).ok_or_else(|| internal("a Clifford gate without a tableau rule"))
        };
        match (gate, qubits) {
            (Gate::Cx, &[c, t]) => self.controlled_x(c, t),
            (Gate::Cz, &[c, t]) => {
                // CZ = H_t · CX · H_t.
                self.one_qubit(rule(Gate::H)?, t);
                self.controlled_x(c, t);
                self.one_qubit(rule(Gate::H)?, t);
            }
            (Gate::Cy, &[c, t]) => {
                // CY = S_t · CX · S_t†, the S† acting first.
                self.one_qubit(rule(Gate::Sdg)?, t);
                self.controlled_x(c, t);
                self.one_qubit(rule(Gate::S)?, t);
            }
            (Gate::Swap, &[a, b]) => self.swap(a, b),
            (one, &[q]) => self.one_qubit(rule(one)?, q),
            _ => return Err(internal("a gate reached the tableau unvalidated")),
        }
        Ok(())
    }

    fn row_anticommutes(&self, row: usize, pauli: &SignedPauli) -> bool {
        anticommute(self.row_x(row), self.row_z(row), &pauli.x, &pauli.z)
    }

    /// `row h ← row i · row h`.
    fn row_multiply(&mut self, h: usize, i: usize) {
        let w = self.words;
        let (target_x, source_x) = two_rows(&mut self.x, w, h, i);
        let (target_z, source_z) = two_rows(&mut self.z, w, h, i);
        let exponent = multiply_into(
            source_x,
            source_z,
            self.sign[i],
            target_x,
            target_z,
            self.sign[h],
        );
        // An odd power of i can only arise on a destabilizer row, whose sign
        // is not maintained.
        self.sign[h] = exponent >= 2;
    }

    /// Whether `±P` is in the stabilizer group: `None` when some generator
    /// anticommutes with `P`, otherwise `Some(negative)` for the sign with
    /// which the *unsigned* string appears in the group.
    ///
    /// The destabilizers name the generators whose product it is: generator
    /// `i` is a factor exactly when destabilizer `i` anticommutes with `P`.
    fn group_sign(&self, pauli: &SignedPauli) -> Result<Option<bool>> {
        let n = self.qubits;
        if (n..2 * n).any(|row| self.row_anticommutes(row, pauli)) {
            return Ok(None);
        }
        let mut acc = SignedPauli::identity(n);
        for i in 0..n {
            if self.row_anticommutes(i, pauli) {
                let row = n + i;
                let exponent = multiply_into(
                    self.row_x(row),
                    self.row_z(row),
                    self.sign[row],
                    &mut acc.x,
                    &mut acc.z,
                    acc.negative,
                );
                if !exponent.is_multiple_of(2) {
                    return Err(internal("two stabilizer generators anticommute"));
                }
                acc.negative = exponent == 2;
            }
        }
        if acc.x != pauli.x || acc.z != pauli.z {
            return Err(internal(
                "a Pauli commuting with every generator is not their product",
            ));
        }
        Ok(Some(acc.negative))
    }

    /// `⟨P⟩` in the state: `+1` or `−1` when `±P` stabilizes it, `0`
    /// otherwise. The state is not disturbed.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a string on a different register.
    pub fn expectation(&self, pauli: &SignedPauli) -> Result<i8> {
        self.check_register(pauli)?;
        Ok(match self.group_sign(pauli)? {
            None => 0,
            Some(negative) if negative ^ pauli.negative => -1,
            Some(_) => 1,
        })
    }

    fn measure_with_draw(&mut self, pauli: &SignedPauli, draw: f64) -> Result<Measurement> {
        self.check_register(pauli)?;
        let n = self.qubits;
        let Some(pivot) = (n..2 * n).find(|&row| self.row_anticommutes(row, pauli)) else {
            let negative = self
                .group_sign(pauli)?
                .ok_or_else(|| internal("a generator anticommutes after none was found"))?;
            return Ok(Measurement {
                outcome: negative ^ pauli.negative,
                deterministic: true,
            });
        };
        for row in 0..2 * n {
            if row != pivot && self.row_anticommutes(row, pauli) {
                self.row_multiply(row, pivot);
            }
        }
        let w = self.words;
        let outcome = draw < RANDOM_OUTCOME_THRESHOLD;
        // The old generator becomes the destabilizer of the new one, which is
        // the measured operator with the sign the outcome gives it.
        self.x
            .copy_within(pivot * w..(pivot + 1) * w, (pivot - n) * w);
        self.z
            .copy_within(pivot * w..(pivot + 1) * w, (pivot - n) * w);
        self.sign[pivot - n] = self.sign[pivot];
        self.x[pivot * w..(pivot + 1) * w].copy_from_slice(&pauli.x);
        self.z[pivot * w..(pivot + 1) * w].copy_from_slice(&pauli.z);
        self.sign[pivot] = pauli.negative ^ outcome;
        Ok(Measurement {
            outcome,
            deterministic: false,
        })
    }

    /// Measure an arbitrary Pauli string, collapsing the state. Consumes one
    /// draw whether or not the outcome was determined.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a string on a different register.
    pub fn measure_pauli(
        &mut self,
        pauli: &SignedPauli,
        rng: &mut SplitMix64,
    ) -> Result<Measurement> {
        let draw = rng.next_f64();
        self.measure_with_draw(pauli, draw)
    }

    /// Measure `qubit` in the computational basis. Consumes one draw.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a qubit outside the register.
    pub fn measure(&mut self, qubit: usize, rng: &mut SplitMix64) -> Result<Measurement> {
        self.check_qubit(qubit)?;
        let z = SignedPauli::from_sparse(self.qubits, &[(qubit, Pauli::Z)], false)?;
        self.measure_pauli(&z, rng)
    }

    /// Return `qubit` to `|0⟩`: a measurement, then an `X` if it read `1`.
    /// Consumes one draw and returns the measurement that was discarded.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a qubit outside the register.
    pub fn reset(&mut self, qubit: usize, rng: &mut SplitMix64) -> Result<Measurement> {
        let measurement = self.measure(qubit, rng)?;
        if measurement.outcome {
            self.apply_gate(Gate::X, &[qubit])?;
        }
        Ok(measurement)
    }

    /// The sampler of the computational-basis outcomes of `qubits`, read in
    /// that order: what measuring them one after another on a copy of the
    /// tableau reads, shot after shot, without the copy.
    ///
    /// Which of the measurements is drawn and which the earlier outcomes
    /// determine is a property of the stabilizer group and not of the
    /// outcomes: only the signs of the generators carry them, and a sign is
    /// an exclusive-or of a constant and earlier drawn outcomes through every
    /// row product of a measurement. The sequence is therefore run once with
    /// those sums in place of the signs, and a shot evaluates them: `k`
    /// draws and a parity over at most `k` bits a determined qubit, where a
    /// shot on a copy is a sweep of the tableau a qubit. The outcomes are the
    /// copy's for the same stream, bit for bit, and the stream is consumed
    /// as the copy consumes it, one draw a qubit.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a qubit outside the register.
    pub fn shot_sampler(&self, qubits: &[usize]) -> Result<ShotSampler> {
        let n = self.qubits;
        let w = self.words;
        let width = qubits.len().div_ceil(64).max(1);
        let mut work = self.clone();
        // The sign of every row: a constant and a set of drawn outcomes.
        let mut constant = self.sign.clone();
        let mut drawn = vec![0u64; 2 * n * width];
        let mut rules = Vec::with_capacity(qubits.len());
        for (position, &qubit) in qubits.iter().enumerate() {
            self.check_qubit(qubit)?;
            let pauli = SignedPauli::from_sparse(n, &[(qubit, Pauli::Z)], false)?;
            let Some(pivot) = (n..2 * n).find(|&row| work.row_anticommutes(row, &pauli)) else {
                // Determined: the product of the generators whose
                // destabilizers anticommute with the string, as `group_sign`
                // takes it, with the signs carried as their sums.
                let mut acc = SignedPauli::identity(n);
                let mut negative = false;
                let mut set = vec![0u64; width];
                for i in 0..n {
                    if work.row_anticommutes(i, &pauli) {
                        let row = n + i;
                        let exponent = multiply_into(
                            work.row_x(row),
                            work.row_z(row),
                            false,
                            &mut acc.x,
                            &mut acc.z,
                            false,
                        );
                        if !exponent.is_multiple_of(2) {
                            return Err(internal("two stabilizer generators anticommute"));
                        }
                        negative ^= constant[row] ^ (exponent == 2);
                        for (into, from) in set.iter_mut().zip(&drawn[row * width..]) {
                            *into ^= from;
                        }
                    }
                }
                if acc.x != pauli.x || acc.z != pauli.z {
                    return Err(internal(
                        "a Pauli commuting with every generator is not their product",
                    ));
                }
                rules.push(ShotRule::Determined { negative, set });
                continue;
            };
            for row in 0..2 * n {
                if row != pivot && work.row_anticommutes(row, &pauli) {
                    let (target_x, source_x) = two_rows(&mut work.x, w, row, pivot);
                    let (target_z, source_z) = two_rows(&mut work.z, w, row, pivot);
                    let exponent =
                        multiply_into(source_x, source_z, false, target_x, target_z, false);
                    constant[row] ^= constant[pivot] ^ (exponent >= 2);
                    let (target, source) = two_rows(&mut drawn, width, row, pivot);
                    for (into, from) in target.iter_mut().zip(source) {
                        *into ^= from;
                    }
                }
            }
            work.x
                .copy_within(pivot * w..(pivot + 1) * w, (pivot - n) * w);
            work.z
                .copy_within(pivot * w..(pivot + 1) * w, (pivot - n) * w);
            constant[pivot - n] = constant[pivot];
            drawn.copy_within(pivot * width..(pivot + 1) * width, (pivot - n) * width);
            work.x[pivot * w..(pivot + 1) * w].copy_from_slice(&pauli.x);
            work.z[pivot * w..(pivot + 1) * w].copy_from_slice(&pauli.z);
            // The measured string, with the sign its own outcome gives it.
            constant[pivot] = false;
            let own = &mut drawn[pivot * width..(pivot + 1) * width];
            own.fill(0);
            own[position / 64] |= 1 << (position % 64);
            rules.push(ShotRule::Drawn);
        }
        Ok(ShotSampler { rules, width })
    }

    /// The `n` stabilizer generators as the tableau holds them. They generate
    /// the state's stabilizer group but depend on the circuit that produced
    /// it; [`Self::canonical_stabilizers`] does not.
    #[must_use]
    pub fn stabilizers(&self) -> Vec<SignedPauli> {
        (self.qubits..2 * self.qubits)
            .map(|row| SignedPauli {
                qubits: self.qubits,
                x: self.row_x(row).to_vec(),
                z: self.row_z(row).to_vec(),
                negative: self.sign[row],
            })
            .collect()
    }

    /// The generators in reduced row-echelon form over the column order
    /// `x₀ … x_{n−1}, z₀ … z_{n−1}`, signs carried through every product.
    ///
    /// The reduced echelon basis of a subspace is unique and the sign of each
    /// group element is fixed by the group, so two tableaus describe the same
    /// state exactly when this list is equal.
    ///
    /// # Errors
    /// [`QError::Internal`] if the generators fail to commute or to be
    /// independent, which no sequence of operations here can produce.
    pub fn canonical_stabilizers(&self) -> Result<Vec<SignedPauli>> {
        let n = self.qubits;
        let mut rows = self.stabilizers();
        let mut next = 0;
        for column in 0..2 * n {
            let (word, shift) = ((column % n) / 64, (column % n) % 64);
            let bit = |row: &SignedPauli| {
                let bits = if column < n { &row.x } else { &row.z };
                (bits[word] >> shift) & 1 == 1
            };
            let Some(found) = (next..n).find(|&r| bit(&rows[r])) else {
                continue;
            };
            rows.swap(next, found);
            let pivot = rows[next].clone();
            for (r, row) in rows.iter_mut().enumerate() {
                if r != next && bit(row) {
                    *row = pivot
                        .product(row)
                        .map_err(|_| internal("two stabilizer generators anticommute"))?;
                }
            }
            next += 1;
        }
        if next != n {
            return Err(internal("the stabilizer generators are not independent"));
        }
        Ok(rows)
    }
}

/// Execute a Clifford circuit from `|0…0⟩`.
///
/// # Errors
/// [`QError::Unsupported`] above [`MAX_QUBITS`], or naming the first gate
/// outside the Clifford set — found before any instruction runs;
/// [`QError::MemoryExceeded`]; [`QError::Cancelled`], checked before every
/// instruction.
pub fn run(ctx: &Ctx, circuit: &Circuit, options: &Options) -> Result<Output> {
    ctx.check_cancelled()?;
    refuse_unsupported(circuit)?;
    let tableau = Tableau::new(ctx, circuit.qubits())?;
    evolve(ctx, tableau, circuit, options)
}

fn refuse_unsupported(circuit: &Circuit) -> Result<()> {
    for instruction in circuit.instructions() {
        if let Instruction::Gate { gate, .. } = instruction
            && !gate.is_clifford()
        {
            return Err(refuse_non_clifford(*gate));
        }
    }
    Ok(())
}

/// Execute a Clifford circuit on a tableau the caller prepared.
///
/// # Errors
/// As [`run`], and [`QError::InvalidInput`] when the tableau and the circuit
/// are on registers of different sizes.
pub fn evolve(
    ctx: &Ctx,
    mut tableau: Tableau,
    circuit: &Circuit,
    options: &Options,
) -> Result<Output> {
    if tableau.qubits() != circuit.qubits() {
        return Err(invalid(
            "stabilizer.state",
            format!(
                "the tableau is on {} qubits and the circuit on {}",
                tableau.qubits(),
                circuit.qubits()
            ),
        ));
    }
    refuse_unsupported(circuit)?;
    let mut rng = SplitMix64::new(options.seed.unwrap_or_else(|| ctx.seed()));
    let mut clbits = vec![false; circuit.clbits()];
    let mut records = Vec::new();
    for (index, instruction) in circuit.instructions().iter().enumerate() {
        ctx.check_cancelled()?;
        match instruction {
            Instruction::Gate {
                gate,
                qubits,
                condition,
            } => {
                if condition.is_none_or(|c| clbits[c]) {
                    tableau.apply_gate(*gate, qubits)?;
                }
            }
            Instruction::Measure { qubit, clbit } => {
                let measurement = tableau.measure(*qubit, &mut rng)?;
                clbits[*clbit] = measurement.outcome;
                records.push(Record {
                    instruction: index,
                    qubit: *qubit,
                    measurement,
                    reset: false,
                });
            }
            Instruction::Reset { qubit } => {
                let measurement = tableau.reset(*qubit, &mut rng)?;
                records.push(Record {
                    instruction: index,
                    qubit: *qubit,
                    measurement,
                    reset: true,
                });
            }
        }
    }
    Ok(Output {
        tableau,
        clbits,
        records,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAULIS: [Pauli; 4] = [Pauli::I, Pauli::X, Pauli::Y, Pauli::Z];

    /// The packed phase rule against `qemicore_ops`' product table, which is
    /// itself checked against 2×2 matrices: every ordered pair of one-qubit
    /// Paulis, each at several bit positions.
    #[test]
    fn the_packed_phase_rule_matches_the_pauli_product_table() {
        for a in PAULIS {
            for b in PAULIS {
                for qubit in [0, 17, 63] {
                    let (pa, pb) = (PauliString::single(qubit, a), PauliString::single(qubit, b));
                    let (phase, _) = pa.mul(&pb);
                    let exponent = phase_exponent(pa.x, pa.z, pb.x, pb.z) % 4;
                    assert_eq!(qemicore_ops::Complex::i_pow(exponent), phase, "{a:?}·{b:?}");
                }
            }
        }
    }

    /// Whole 64-qubit strings: the exponent summed over a word is the phase
    /// of the string product.
    #[test]
    fn the_packed_phase_rule_matches_products_of_long_strings() {
        let mut rng = SplitMix64::new(11);
        for _ in 0..500 {
            let a = PauliString {
                x: rng.next_u64(),
                z: rng.next_u64(),
            };
            let b = PauliString {
                x: rng.next_u64(),
                z: rng.next_u64(),
            };
            let (phase, product) = a.mul(&b);
            let (mut x, mut z) = ([b.x], [b.z]);
            let exponent = multiply_into(&[a.x], &[a.z], false, &mut x, &mut z, false);
            assert_eq!(qemicore_ops::Complex::i_pow(exponent), phase);
            assert_eq!((x[0], z[0]), (product.x, product.z));
            assert_eq!(anticommute(&[a.x], &[a.z], &[b.x], &[b.z]), !a.commutes(&b));
        }
    }

    #[test]
    fn labels_round_trip_and_reject_other_characters() {
        let p = SignedPauli::from_label("-XIZY").unwrap();
        assert_eq!(p.label(), "-XIZY");
        assert_eq!(p.weight(), 3);
        assert_eq!(p.at(3), Pauli::Y);
        assert_eq!(p.at(9), Pauli::I);
        assert!(SignedPauli::from_label("XQ").is_err());
        assert!(SignedPauli::from_sparse(2, &[(2, Pauli::X)], false).is_err());
        assert!(SignedPauli::from_sparse(2, &[(1, Pauli::X), (1, Pauli::Z)], false).is_err());
    }
}

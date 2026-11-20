//! Shared by the integration tests: a fixed-seed generator, random circuits
//! and the text mutator behind every "never panics" test.

#![allow(
    dead_code,
    reason = "each test binary compiles this module and uses a different part of it"
)]

use qemicore_qir::circuit::{Circuit, Gate};

/// SplitMix64: small, seedable, and good enough to scatter test inputs.
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `0..n`; `n` must be positive.
    pub(crate) fn below(&mut self, n: usize) -> usize {
        usize::try_from(self.next_u64() % u64::try_from(n).unwrap()).unwrap()
    }

    /// A finite double drawn from raw bits, so every exponent and every
    /// awkward mantissa turns up, not only tidy decimals.
    pub(crate) fn finite(&mut self) -> f64 {
        loop {
            let value = f64::from_bits(self.next_u64());
            if value.is_finite() {
                return value;
            }
        }
    }

    /// Uniform in `[-1, 1)`.
    pub(crate) fn unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        #[allow(clippy::cast_precision_loss, reason = "53 bits convert exactly")]
        let fraction = bits as f64 / (1u64 << 53) as f64;
        2.0 * fraction - 1.0
    }
}

/// Which instruction kinds [`random_circuit`] may draw.
#[derive(Clone, Copy)]
pub(crate) struct Kinds {
    /// Gates outside the QIR base-profile set (`sx`, `sxdg`, `p`, `cy`, `ccz`).
    pub(crate) wide_gates: bool,
    /// Measurement, reset and classically conditioned gates anywhere.
    pub(crate) dynamic: bool,
}

fn distinct(rng: &mut Rng, qubits: usize, count: usize) -> Vec<usize> {
    let mut chosen = Vec::new();
    while chosen.len() < count {
        let q = rng.below(qubits);
        if !chosen.contains(&q) {
            chosen.push(q);
        }
    }
    chosen
}

fn random_gate(rng: &mut Rng, wide: bool) -> Gate {
    let narrow = [
        Gate::H,
        Gate::X,
        Gate::Y,
        Gate::Z,
        Gate::S,
        Gate::Sdg,
        Gate::T,
        Gate::Tdg,
        Gate::Rx(rng.finite()),
        Gate::Ry(rng.finite()),
        Gate::Rz(rng.finite()),
        Gate::Cx,
        Gate::Cz,
        Gate::Swap,
        Gate::Ccx,
    ];
    let extra = [
        Gate::Sx,
        Gate::Sxdg,
        Gate::Phase(rng.finite()),
        Gate::Cy,
        Gate::Ccz,
    ];
    let pool = narrow.len() + if wide { extra.len() } else { 0 };
    let pick = rng.below(pool);
    if pick < narrow.len() {
        narrow[pick]
    } else {
        extra[pick - narrow.len()]
    }
}

/// A random circuit on `qubits >= 3` qubits and `clbits >= 1` classical bits.
pub(crate) fn random_circuit(
    rng: &mut Rng,
    qubits: usize,
    clbits: usize,
    len: usize,
    kinds: Kinds,
) -> Circuit {
    let mut circuit = Circuit::new(qubits, clbits).unwrap();
    if rng.below(2) == 0 {
        circuit.add_global_phase(rng.finite() % 1e3).unwrap();
    }
    for _ in 0..len {
        let roll = if kinds.dynamic { rng.below(10) } else { 0 };
        match roll {
            7 => {
                let (q, c) = (rng.below(qubits), rng.below(clbits));
                circuit.measure(q, c).unwrap();
            }
            8 => {
                let q = rng.below(qubits);
                circuit.reset(q).unwrap();
            }
            9 => {
                let gate = random_gate(rng, kinds.wide_gates);
                let operands = distinct(rng, qubits, gate.arity());
                let c = rng.below(clbits);
                circuit.gate_if(c, gate, &operands).unwrap();
            }
            _ => {
                let gate = random_gate(rng, kinds.wide_gates);
                let operands = distinct(rng, qubits, gate.arity());
                circuit.gate(gate, &operands).unwrap();
            }
        }
    }
    circuit
}

/// One random edit of `text`: a deletion, a duplication, a splice of a token
/// from `dictionary`, a byte replacement, or a truncation. Invalid UTF-8 the
/// edit produces is replaced, as a reader given a `&str` would see it.
pub(crate) fn mutate(rng: &mut Rng, text: &str, dictionary: &[&str]) -> String {
    let mut bytes = text.as_bytes().to_vec();
    let edits = 1 + rng.below(4);
    for _ in 0..edits {
        if bytes.is_empty() {
            bytes.extend_from_slice(dictionary[rng.below(dictionary.len())].as_bytes());
            continue;
        }
        let at = rng.below(bytes.len());
        let span = (1 + rng.below(12)).min(bytes.len() - at);
        match rng.below(6) {
            0 => {
                bytes.drain(at..at + span);
            }
            1 => {
                let copy = bytes[at..at + span].to_vec();
                bytes.splice(at..at, copy);
            }
            2 | 3 => {
                let token = dictionary[rng.below(dictionary.len())].as_bytes().to_vec();
                bytes.splice(at..at, token);
            }
            4 => {
                bytes[at] = u8::try_from(rng.below(256)).unwrap();
            }
            _ => bytes.truncate(at),
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

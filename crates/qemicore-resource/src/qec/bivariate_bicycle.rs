//! Bivariate bicycle qLDPC codes, costed as quantum memories.
//!
//! Bravyi, Cross, Gambetta, Maslov, Rall and Yoder, "High-threshold and
//! low-overhead fault-tolerant quantum memory", Nature 627, 778–782 (2024),
//! arXiv:2308.07915v2. Every number below is transcribed from the arXiv v2
//! source: the code parameters and polynomials of Table 3 (`table:codes`),
//! the performance columns of Table 1 (`table:codes_intro`) and the fitted
//! constants of the supplement's Table 4 (`table:fit`).
//!
//! # The law
//!
//! A `[[n,k,d]]` bivariate bicycle code stores `k` logical qubits in `n` data
//! qubits and uses `n` check qubits for its depth-8 syndrome cycle, so a block
//! is `2n` physical qubits (Table 1 caption). Under the paper's circuit-based
//! depolarizing noise of strength `p`, the logical error rate of the block per
//! syndrome cycle — any of its `k` logical qubits failing — is fitted as
//!
//! ```text
//! p_L(p) = p^(d_circ/2) · exp(c0 + c1·p + c2·p²)
//! ```
//!
//! with `d_circ` the upper bound on the circuit-level distance printed in
//! Table 1 (main text: "`d'_circ` is an upper bound on `d_circ`") and
//! `c0, c1, c2` from Table 4. The paper simulated `p ≥ 10⁻³` and extrapolated
//! below with this formula. Here the formula is applied below each code's
//! printed pseudo-threshold `p0` (Table 1) and refused at or above it.
//!
//! # A tile is a block, and this is a memory
//!
//! [`QecScheme`]'s factory methods speak of a *tile*. For this scheme a tile is
//! one code block — `2n` physical qubits holding `k` logical qubits — and
//! [`QecScheme::tile_cycle_error`] is the block's `p_L`, not a per-logical-qubit
//! rate. The only admissible distance is the code's own.
//!
//! The paper establishes a memory. Its supplement sketches load/store
//! operations through ancilla systems and automorphism gates, with no cycle
//! counts this crate could cost, and gives no lattice-surgery logical gate
//! set. So the scheme answers [`QecScheme::logical_operations`] with a
//! refusal: every factory scenario refuses it, and [`QecScheme::physical`],
//! which charges logical operations, returns the unachievable sentinel with a
//! model line that starts `REFUSED`. [`QecScheme::cycles_per_step`] is one,
//! one memory round, and costs nothing because nothing reaches it. What *is*
//! costed is [`BivariateBicycle::memory`]: blocks, physical qubits and the
//! union-bounded failure of holding logical qubits for a number of syndrome
//! cycles, and [`cheapest_memory`] over the five codes.
//!
//! # Held to the paper's tables
//!
//! `tests/bivariate_bicycle_tables.rs`. The `p = 10⁻⁴` column of Table 1 (the
//! extrapolated one) is reproduced for all five codes; the `p = 10⁻³` column
//! (simulated) for three of five; the printed pseudo-thresholds for two of
//! five, a third within one unit of the last printed digit. The two codes the
//! fit misses at `10⁻³` are named there with the gap.

use qemicore_common::{QError, Result};

use super::{Device, Physical, QecScheme, Relations, SurfaceCode, unachievable};

/// One monomial `x^i y^j` of a bivariate bicycle polynomial.
pub type Monomial = (u32, u32);

/// One bivariate bicycle code with the paper's fitted performance.
///
/// The check matrices are `H_X = [A|B]` and `H_Z = [Bᵀ|Aᵀ]`, with `A` and `B`
/// sums of three monomials in commuting cyclic shifts `x` (order `ℓ`) and `y`
/// (order `m`), so `n = 2ℓm` (Table 3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Code {
    /// `[[n,k,d]]`, as the tables print it.
    pub label: &'static str,
    /// Provenance name, `bivariate-bicycle-[[n,k,d]]`.
    pub name: &'static str,
    /// Data qubits.
    pub n: u32,
    /// Logical qubits.
    pub k: u32,
    /// Code distance.
    pub distance: u32,
    /// The upper bound on the circuit-level distance used in the fit.
    pub circuit_distance: u32,
    /// Order of `x`.
    pub l: u32,
    /// Order of `y`.
    pub m: u32,
    /// `A`, as three monomials `x^i y^j`.
    pub a: [Monomial; 3],
    /// `B`, as three monomials.
    pub b: [Monomial; 3],
    /// Table 4 fit constant `c0`.
    pub c0: f64,
    /// Table 4 fit constant `c1`.
    pub c1: f64,
    /// Table 4 fit constant `c2`.
    pub c2: f64,
    /// Table 1 pseudo-threshold `p0`, the solution of `p_L(p) = kp`.
    pub pseudo_threshold: f64,
}

/// `[[72,12,6]]`, Tables 1, 3 and 4.
pub const BB_72: Code = Code {
    label: "[[72,12,6]]",
    name: "bivariate-bicycle-[[72,12,6]]",
    n: 72,
    k: 12,
    distance: 6,
    circuit_distance: 6,
    l: 6,
    m: 6,
    a: [(3, 0), (0, 1), (0, 2)],
    b: [(0, 3), (1, 0), (2, 0)],
    c0: 11.09,
    c1: 365.6,
    c2: -16088.0,
    pseudo_threshold: 0.0048,
};

/// `[[90,8,10]]`, Tables 1, 3 and 4.
pub const BB_90: Code = Code {
    label: "[[90,8,10]]",
    name: "bivariate-bicycle-[[90,8,10]]",
    n: 90,
    k: 8,
    distance: 10,
    circuit_distance: 8,
    l: 15,
    m: 3,
    a: [(9, 0), (0, 1), (0, 2)],
    b: [(0, 0), (2, 0), (7, 0)],
    c0: 15.08,
    c1: 524.8,
    c2: -12670.0,
    pseudo_threshold: 0.0053,
};

/// `[[108,8,10]]`, Tables 1, 3 and 4.
pub const BB_108: Code = Code {
    label: "[[108,8,10]]",
    name: "bivariate-bicycle-[[108,8,10]]",
    n: 108,
    k: 8,
    distance: 10,
    circuit_distance: 8,
    l: 9,
    m: 6,
    a: [(3, 0), (0, 1), (0, 2)],
    b: [(0, 3), (1, 0), (2, 0)],
    c0: 13.91,
    c1: 895.0,
    c2: -46137.0,
    pseudo_threshold: 0.0058,
};

/// `[[144,12,12]]`, the "gross" code, Tables 1, 3 and 4.
pub const GROSS: Code = Code {
    label: "[[144,12,12]]",
    name: "bivariate-bicycle-[[144,12,12]]",
    n: 144,
    k: 12,
    distance: 12,
    circuit_distance: 10,
    l: 12,
    m: 6,
    a: [(3, 0), (0, 1), (0, 2)],
    b: [(0, 3), (1, 0), (2, 0)],
    c0: 18.04,
    c1: 1337.0,
    c2: -96007.0,
    pseudo_threshold: 0.0065,
};

/// `[[288,12,18]]`, Tables 1, 3 and 4.
pub const BB_288: Code = Code {
    label: "[[288,12,18]]",
    name: "bivariate-bicycle-[[288,12,18]]",
    n: 288,
    k: 12,
    distance: 18,
    circuit_distance: 18,
    l: 12,
    m: 12,
    a: [(3, 0), (0, 2), (0, 7)],
    b: [(0, 3), (1, 0), (2, 0)],
    c0: 32.04,
    c1: 3522.0,
    c2: -294_482.0,
    pseudo_threshold: 0.0069,
};

/// The five codes of Table 1 with fitted constants, in the table's order.
///
/// Table 3 also lists `[[360,12,≤24]]` and `[[756,16,≤34]]`, whose distances
/// are upper bounds and which have no fitted constants; they are not schemes.
pub const CODES: [Code; 5] = [BB_72, BB_90, BB_108, GROSS, BB_288];

const REFUSAL: &str = "a bivariate bicycle code is costed here as a memory only: Bravyi et al. \
     (2024) give syndrome-cycle error rates, not a lattice-surgery logical gate set or the \
     cycle cost of a logical operation, so magic-state consumption and logical steps cannot \
     be scheduled on it";

/// One bivariate bicycle code as a [`QecScheme`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BivariateBicycle {
    /// The code and its fitted performance.
    pub code: Code,
}

impl Default for BivariateBicycle {
    /// The gross code, the paper's headline example.
    fn default() -> Self {
        Self { code: GROSS }
    }
}

/// A memory: logical qubits held in code blocks for a number of cycles.
#[derive(Debug, Clone, PartialEq)]
pub struct Memory {
    /// The code, `[[n,k,d]]`.
    pub code: &'static str,
    /// Code blocks, `⌈logical qubits / k⌉`.
    pub blocks: u64,
    /// Physical qubits, `2n` per block, check qubits included.
    pub physical_qubits: u64,
    /// The block's logical error per syndrome cycle, the fitted `p_L`.
    pub block_cycle_error: f64,
    /// Union bound over blocks and cycles: `blocks · cycles · p_L`.
    pub failure: f64,
    /// Whether `failure` is within the requested target.
    pub meets_target: bool,
    /// Wall-clock seconds: cycles × the device cycle time.
    pub seconds: f64,
    /// The formulas and sources that produced these numbers.
    pub model: String,
}

impl BivariateBicycle {
    /// The block's fitted logical error per syndrome cycle at noise `p`, or
    /// `None` outside `0 ≤ p < p0`, the code's printed pseudo-threshold.
    #[must_use]
    pub fn logical_error_per_cycle(&self, p: f64) -> Option<f64> {
        let c = &self.code;
        if !p.is_finite() || p < 0.0 || p >= c.pseudo_threshold {
            return None;
        }
        Some(p.powf(f64::from(c.circuit_distance) / 2.0) * (c.c0 + c.c1 * p + c.c2 * p * p).exp())
    }

    /// Hold `logical_qubits` for `cycles` syndrome cycles.
    ///
    /// Blocks are `⌈logical_qubits / k⌉`; every block accrues `p_L` in every
    /// cycle, union-bounded. `Ok(None)` when the device is at or above the
    /// code's pseudo-threshold, where the fit is not applied.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for zero logical qubits, a cycle count that is
    /// not finite and positive, a target outside `(0, 1)`, an error rate
    /// outside `[0, 1]` or a cycle time that is not finite and positive;
    /// [`QError::Numeric`] for a count that overflows.
    pub fn memory(
        &self,
        device: Device,
        logical_qubits: u64,
        cycles: f64,
        target_failure: f64,
    ) -> Result<Option<Memory>> {
        check_memory(device, logical_qubits, cycles, target_failure)?;
        self.validate()
            .map_err(|message| invalid("code", message))?;
        let Some(rate) = self.logical_error_per_cycle(device.error_rate) else {
            return Ok(None);
        };
        let blocks = logical_qubits.div_ceil(u64::from(self.code.k));
        let per_block = 2 * u64::from(self.code.n);
        let physical_qubits = blocks
            .checked_mul(per_block)
            .ok_or_else(|| QError::Numeric {
                operation: "bivariate bicycle memory".into(),
                message: "physical qubit count overflows u64".into(),
            })?;
        #[expect(
            clippy::cast_precision_loss,
            reason = "a block count enters a failure probability, not a count"
        )]
        let failure = blocks as f64 * cycles * rate;
        Ok(Some(Memory {
            code: self.code.label,
            blocks,
            physical_qubits,
            block_cycle_error: rate,
            failure,
            meets_target: failure <= target_failure,
            seconds: cycles * device.cycle_seconds,
            model: self.memory_model(),
        }))
    }

    fn memory_model(&self) -> String {
        let c = &self.code;
        format!(
            "bivariate bicycle memory {}: 2n = {} physical qubits per block of k = {} logical \
             qubits (data and check); block logical error per syndrome cycle \
             p_L = p^({}/2)*exp({} + {}*p + {}*p^2), the fit of Bravyi et al. (2024), \
             arXiv:2308.07915v2, supplement Table 4, applied for p below the Table 1 \
             pseudo-threshold {}; failure = blocks * cycles * p_L, a union bound. \
             BP-OSD decoding as simulated by the paper; no decoder latency, leakage or \
             idle noise beyond the paper's model. A memory only: no logical gates.",
            c.label,
            2 * c.n,
            c.k,
            c.circuit_distance,
            c.c0,
            c.c1,
            c.c2,
            c.pseudo_threshold
        )
    }
}

/// The code of [`CODES`] with the fewest physical qubits whose memory meets
/// the target, ties to the smaller block; `Ok(None)` when none does.
///
/// # Errors
/// As [`BivariateBicycle::memory`].
pub fn cheapest_memory(
    device: Device,
    logical_qubits: u64,
    cycles: f64,
    target_failure: f64,
) -> Result<Option<Memory>> {
    let mut best: Option<Memory> = None;
    for code in CODES {
        let Some(memory) =
            BivariateBicycle { code }.memory(device, logical_qubits, cycles, target_failure)?
        else {
            continue;
        };
        if memory.meets_target
            && best
                .as_ref()
                .is_none_or(|b| memory.physical_qubits < b.physical_qubits)
        {
            best = Some(memory);
        }
    }
    Ok(best)
}

fn check_memory(device: Device, qubits: u64, cycles: f64, target: f64) -> Result<()> {
    if qubits == 0 {
        return Err(invalid("logical_qubits", "must be positive"));
    }
    if !cycles.is_finite() || cycles <= 0.0 {
        return Err(invalid("cycles", "must be finite and positive"));
    }
    if !target.is_finite() || target <= 0.0 || target >= 1.0 {
        return Err(invalid("target_failure", "must be finite and in (0, 1)"));
    }
    if !device.error_rate.is_finite()
        || !(0.0..=1.0).contains(&device.error_rate)
        || !device.cycle_seconds.is_finite()
        || device.cycle_seconds <= 0.0
    {
        return Err(invalid(
            "device",
            "requires a finite probability and a positive finite cycle time",
        ));
    }
    Ok(())
}

fn invalid(field: &str, message: &str) -> QError {
    QError::InvalidInput {
        field: format!("qec.bivariate_bicycle.{field}"),
        message: message.into(),
    }
}

/// The number of logical qubits the check matrices of `code` encode,
/// `n − rank(H_X) − rank(H_Z)` over GF(2).
///
/// Computed from Table 3's `ℓ`, `m`, `A` and `B` alone, so it checks the
/// transcription of the polynomials against the printed `k` independently of
/// the fit.
#[must_use]
pub fn encoded_qubits(code: &Code) -> u32 {
    let (l, m) = (code.l as usize, code.m as usize);
    let half = l * m;
    // The lm × lm matrix of a polynomial: column (i, j) maps to row
    // ((i + a) mod ℓ, (j + b) mod m) for each monomial x^a y^b.
    let matrix = |poly: &[Monomial; 3]| {
        let mut rows = vec![vec![false; half]; half];
        for i in 0..l {
            for j in 0..m {
                for &(a, b) in poly {
                    let r = ((i + a as usize) % l) * m + (j + b as usize) % m;
                    rows[r][i * m + j] ^= true;
                }
            }
        }
        rows
    };
    let (a, b) = (matrix(&code.a), matrix(&code.b));
    let transpose = |mat: &Vec<Vec<bool>>| {
        let mut t = vec![vec![false; half]; half];
        for (r, row) in mat.iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                t[c][r] = v;
            }
        }
        t
    };
    let join = |left: &Vec<Vec<bool>>, right: &Vec<Vec<bool>>| -> Vec<Vec<bool>> {
        left.iter()
            .zip(right)
            .map(|(x, y)| x.iter().chain(y).copied().collect())
            .collect()
    };
    let hx = join(&a, &b);
    let hz = join(&transpose(&b), &transpose(&a));
    let n = 2 * half;
    let encoded = n - gf2_rank(hx) - gf2_rank(hz);
    u32::try_from(encoded).unwrap_or(u32::MAX)
}

fn gf2_rank(mut rows: Vec<Vec<bool>>) -> usize {
    let columns = rows.first().map_or(0, Vec::len);
    let mut rank = 0;
    for column in 0..columns {
        let Some(pivot) = (rank..rows.len()).find(|&r| rows[r][column]) else {
            continue;
        };
        rows.swap(rank, pivot);
        let pivot_row = rows[rank].clone();
        for (r, row) in rows.iter_mut().enumerate() {
            if r != rank && row[column] {
                for (x, &p) in row.iter_mut().zip(&pivot_row) {
                    *x ^= p;
                }
            }
        }
        rank += 1;
    }
    rank
}

impl QecScheme for BivariateBicycle {
    fn name(&self) -> &'static str {
        self.code.name
    }

    fn model(&self) -> String {
        format!(
            "REFUSED for logical operations: {REFUSAL}. As a memory: {}",
            self.memory_model()
        )
    }

    /// Refused: this charges logical operations, which the scheme cannot
    /// schedule. Returns the unachievable sentinel; use
    /// [`BivariateBicycle::memory`].
    fn physical(
        &self,
        _device: Device,
        _logical_qubits: u64,
        _logical_operations: f64,
        _target_failure: f64,
    ) -> Physical {
        unachievable(self.model())
    }

    fn validate(&self) -> std::result::Result<(), &'static str> {
        let c = &self.code;
        if c.k == 0
            || c.k > c.n
            || c.circuit_distance == 0
            || c.distance == 0
            || !(c.c0.is_finite() && c.c1.is_finite() && c.c2.is_finite())
            || !c.pseudo_threshold.is_finite()
            || c.pseudo_threshold <= 0.0
            || c.pseudo_threshold > 1.0
        {
            return Err(
                "a bivariate bicycle code needs 0 < k <= n, positive distances, \
                 finite fit constants and a pseudo-threshold in (0, 1]",
            );
        }
        Ok(())
    }

    fn below_threshold(&self, device: Device) -> bool {
        self.logical_error_per_cycle(device.error_rate).is_some()
    }

    fn tile_cycle_error(&self, device: Device, distance: u32) -> Option<f64> {
        if !self.admissible_distance(distance) {
            return None;
        }
        self.logical_error_per_cycle(device.error_rate)
    }

    fn tile_qubits(&self, distance: u32) -> Option<u64> {
        self.admissible_distance(distance)
            .then(|| 2 * u64::from(self.code.n))
    }

    fn cycles_per_step(&self, _distance: u32) -> f64 {
        // One memory round; no logical step exists to time.
        1.0
    }

    fn admissible_distance(&self, distance: u32) -> bool {
        distance == self.code.distance
    }

    fn relations(&self) -> Relations {
        let c = &self.code;
        Relations {
            tile_cycle_error: format!(
                "p_L(block)=p^({}/2)*exp({}+{}*p+{}*p^2)",
                c.circuit_distance, c.c0, c.c1, c.c2
            ),
            source: "Bravyi et al. (2024), arXiv:2308.07915v2, supplement Table 4",
            tile_qubits: "2n per block",
            step: "one-syndrome-cycle",
            distances: "the code's own",
        }
    }

    fn as_surface_code(&self) -> Option<SurfaceCode> {
        None
    }

    fn logical_operations(&self) -> std::result::Result<(), &'static str> {
        Err(REFUSAL)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fit_is_refused_at_and_above_the_pseudo_threshold() {
        let gross = BivariateBicycle::default();
        assert!(gross.logical_error_per_cycle(0.0065).is_none());
        assert!(gross.logical_error_per_cycle(0.0064).is_some());
        assert_eq!(gross.logical_error_per_cycle(0.0), Some(0.0));
        assert!(gross.logical_error_per_cycle(f64::NAN).is_none());
        assert!(!gross.below_threshold(Device {
            error_rate: 0.007,
            cycle_seconds: 1e-6
        }));
    }

    #[test]
    fn a_tile_is_a_block_at_the_codes_own_distance() {
        let gross = BivariateBicycle::default();
        assert_eq!(gross.tile_qubits(12), Some(288));
        assert_eq!(gross.tile_qubits(11), None);
        assert!(gross.admissible_distance(12) && !gross.admissible_distance(13));
        let device = Device::default();
        assert_eq!(
            gross.tile_cycle_error(device, 12),
            gross.logical_error_per_cycle(1e-3)
        );
        assert_eq!(gross.tile_cycle_error(device, 10), None);
    }

    #[test]
    fn logical_operations_are_refused_and_physical_says_so() {
        let gross = BivariateBicycle::default();
        assert!(gross.logical_operations().is_err());
        let out = gross.physical(Device::default(), 12, 1e6, 0.01);
        assert_eq!(out.distance, super::super::UNACHIEVABLE);
        assert!(out.model.starts_with("REFUSED"), "{}", out.model);
    }

    #[test]
    fn memory_charges_whole_blocks_for_every_cycle() {
        let gross = BivariateBicycle::default();
        let device = Device::default();
        let memory = gross
            .memory(device, 13, 1e3, 0.5)
            .expect("valid")
            .expect("below threshold");
        assert_eq!(memory.blocks, 2);
        assert_eq!(memory.physical_qubits, 576);
        let rate = gross.logical_error_per_cycle(1e-3).expect("below");
        assert_eq!(memory.failure.to_bits(), (2.0 * 1e3 * rate).to_bits());
        assert!(memory.meets_target);
        assert!(gross.memory(device, 0, 1.0, 0.1).is_err());
        assert!(gross.memory(device, 1, f64::NAN, 0.1).is_err());
        let hot = Device {
            error_rate: 0.01,
            ..device
        };
        assert_eq!(gross.memory(hot, 1, 1.0, 0.1).expect("valid"), None);
    }
}

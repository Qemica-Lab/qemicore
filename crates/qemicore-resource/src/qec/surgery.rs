//! Lattice-surgery layouts of the surface code: data blocks, distillation
//! blocks and the routing they cost (Litinski 2019).
//!
//! [`QecScheme::physical`] charges the tiles it is handed and nothing else,
//! so given an algorithm's logical qubits it counts no routing: on the same
//! computation it is a smaller machine than any lattice-surgery layout, and
//! can pick a smaller distance. This module supplies the layout. It is
//! Litinski's, "A Game of Surface Codes: Large-Scale Quantum Computing with
//! Lattice Surgery", Quantum 3, 128 (2019), read as arXiv:1808.02892v3:
//! every logical qubit is a surface-code patch on a tile, a computation is a
//! sequence of `π/8` Pauli-product rotations, each consuming one magic state
//! by a Pauli-product measurement that lasts one time step of `d` code
//! cycles, and the machine is a **data block**, which stores the qubits and
//! consumes magic states, beside **distillation blocks**, which make them.
//!
//! # Data blocks (§2)
//!
//! | block | tiles for `n` qubits | steps per rotation |
//! |---|---|---|
//! | compact | `1.5n + 3` | up to 9 |
//! | intermediate | `2n + 4` | up to 5 |
//! | fast | `2n + √(8n) + 1` | 1 |
//!
//! A compact block holds square patches in two rows beside one ancilla row,
//! so only one Pauli of each patch is reachable: a rotation may need two
//! explicit `π/4` rotations (one step each), two rows of patch rotations
//! (three steps each) and the measurement — nine steps. An intermediate
//! block has one row, and rotates every patch at once — five. A fast block
//! stores two qubits per two-tile patch with every Pauli reachable — one.
//! The tile counts are integers here: a compact block is
//! `3(⌈n/2⌉ + 1)` tiles (three rows of `⌈n/2⌉ + 1`), an intermediate block
//! `2n + 4`, and a fast block lays `⌈n/2⌉` patches in `r` rows, `r` the
//! integer closest to `√(n/2)`, and `⌈n/2⌉/r` columns rounded up, "picking
//! the closest integer as a side length and shortening the last column":
//! `(2c + 1)(2r + 1)` tiles less the four per patch missing from the last
//! column. For `n/2` a perfect square that is the paper's `2n + √(8n) + 1`;
//! for its 100-qubit example it is the printed 231, where the formula gives
//! 229.3.
//!
//! # Distillation blocks (§3)
//!
//! A protocol from an `n`-qubit triorthogonal code with `m_x` `X` stabilizers
//! and `k` logical qubits runs `n − m_x` steps on `1.5(m_x + k) + 4` tiles
//! and succeeds with probability `≈ (1 − p)^n`, so a block yields a state on
//! average every `(n − m_x)/(k(1 − p)^n)` steps
//! ([`DistillationBlock::triorthogonal`]). The paper's concrete blocks are
//! smaller than that formula: 15-to-1 on 11 tiles (formula 11.5) and
//! 116-to-12 on 44 (formula 47.5); [`DistillationBlock::fifteen_to_one`]
//! uses the printed 11. A block's storage tiles, which hold outputs until
//! the data block consumes them, are the setup's choice and are stated per
//! layout.
//!
//! # A layout (§4)
//!
//! A [`Layout`] is one data block, some copies of one distillation block,
//! and any further tiles (unused tiles that connect storage lines). A `T`
//! gate takes the longer of the data block's steps per rotation and the
//! distillation blocks' steps per state, `max(s_block, s_state / f)`, and
//! the whole layout — every tile, distillation tiles included — is charged
//! the scheme's per-tile error in every code cycle of every step: the
//! paper's Step 3, which is exactly [`QecScheme::physical`] handed the
//! layout's tiles and steps. [`Layout::estimate`] does that.
//!
//! # What is not here
//!
//! The T-depth-limited schemes of §5 (units, `T`-layer parallelization,
//! Table 2's L–P), Clifford+φ circuits and shorter measurements (§6),
//! auto-corrected rotations' correction qubits, reduced-distance lower
//! distillation levels, and any layout that is not a data block beside
//! identical distillation blocks. The steps per rotation are worst cases, as
//! the paper uses them. Only schemes that answer
//! [`QecScheme::lattice_surgery`] — the surface code — are laid out.

use std::fmt;

use qemicore_common::{QError, Result};

use super::{Device, Physical, QecScheme};

/// The rules of the tile game, as the surface code answers them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurgeryRules {
    /// Steps of `d` code cycles one Pauli-product measurement lasts: one.
    pub pauli_product_measurement_steps: u32,
    /// Steps to rotate a square patch so its other Pauli faces the ancilla
    /// region (Fig. 11a): three.
    pub patch_rotation_steps: u32,
    /// Steps of one explicit `π/4` rotation, a `P ⊗ Y` measurement with a
    /// `|0⟩` ancilla (Fig. 11b): one.
    pub pi_over_4_rotation_steps: u32,
    /// The data blocks the layout model offers.
    pub blocks: [DataBlock; 3],
    /// Where the rules are stated.
    pub source: &'static str,
}

/// Litinski's rules.
pub const LITINSKI: SurgeryRules = SurgeryRules {
    pauli_product_measurement_steps: 1,
    patch_rotation_steps: 3,
    pi_over_4_rotation_steps: 1,
    blocks: [DataBlock::Compact, DataBlock::Intermediate, DataBlock::Fast],
    source: "Litinski, A Game of Surface Codes, Quantum 3, 128 (2019), arXiv:1808.02892, \
             sections 1-4",
};

/// A data block design.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DataBlock {
    /// `1.5n + 3` tiles, up to 9 steps per rotation.
    Compact,
    /// `2n + 4` tiles, up to 5 steps per rotation.
    Intermediate,
    /// `2n + √(8n) + 1` tiles, 1 step per rotation.
    Fast,
}

impl fmt::Display for DataBlock {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Compact => "compact",
            Self::Intermediate => "intermediate",
            Self::Fast => "fast",
        })
    }
}

impl DataBlock {
    /// Tiles holding `qubits` logical qubits, ancilla region included;
    /// `None` for zero qubits or a count past `u64`.
    #[must_use]
    pub fn tiles(self, qubits: u64) -> Option<u64> {
        if qubits == 0 {
            return None;
        }
        match self {
            Self::Compact => qubits.div_ceil(2).checked_add(1)?.checked_mul(3),
            Self::Intermediate => qubits.checked_mul(2)?.checked_add(4),
            Self::Fast => {
                let patches = qubits.div_ceil(2);
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    clippy::cast_precision_loss,
                    reason = "the square root of a patch count, rounded, is far below 2^53"
                )]
                let rows = ((patches as f64).sqrt().round() as u64).max(1);
                let columns = patches.div_ceil(rows);
                let last = patches - rows * (columns - 1);
                let width = columns.checked_mul(2)?.checked_add(1)?;
                let height = rows.checked_mul(2)?.checked_add(1)?;
                width.checked_mul(height)?.checked_sub(4 * (rows - last))
            }
        }
    }

    /// Worst-case time steps to consume one magic state.
    #[must_use]
    pub const fn steps_per_rotation(self) -> u32 {
        match self {
            Self::Compact => 9,
            Self::Intermediate => 5,
            Self::Fast => 1,
        }
    }

    /// The tile count as the paper prints it.
    #[must_use]
    pub const fn formula(self) -> &'static str {
        match self {
            Self::Compact => "1.5n+3",
            Self::Intermediate => "2n+4",
            Self::Fast => "2n+sqrt(8n)+1",
        }
    }
}

/// A distillation block: its tiles, its run and what a run yields.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DistillationBlock {
    /// The protocol, for the model line.
    pub name: &'static str,
    /// Tiles the protocol runs on.
    pub tiles: u64,
    /// Time steps one run lasts.
    pub steps: f64,
    /// Magic states one successful run yields.
    pub outputs: u32,
    /// Probability that a run succeeds.
    pub acceptance: f64,
}

impl DistillationBlock {
    /// Litinski's 15-to-1 block (§3.3, Fig. 13c): 11 tiles, 11 steps, one
    /// state per run, accepted with `acceptance` — for instance
    /// [`crate::factory::fifteen_to_one`]'s exact value, or 1 for the
    /// paper's "a magic state every 11 steps".
    #[must_use]
    pub const fn fifteen_to_one(acceptance: f64) -> Self {
        Self {
            name: "15-to-1",
            tiles: 11,
            steps: 11.0,
            outputs: 1,
            acceptance,
        }
    }

    /// The general triorthogonal-code block of §3.3: `⌈1.5(m_x + k) + 4⌉`
    /// tiles, `n − m_x` steps, `k` outputs, acceptance `(1 − p)^n`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] unless `0 < k`, `m_x < n` and `p` is a
    /// probability.
    pub fn triorthogonal(name: &'static str, n: u32, m_x: u32, k: u32, p: f64) -> Result<Self> {
        if k == 0 || m_x >= n || !(0.0..=1.0).contains(&p) {
            return Err(invalid(
                "distillation",
                "a triorthogonal block needs k > 0, m_x < n and p in [0, 1]",
            ));
        }
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "1.5(m_x + k) + 4 for u32 inputs fits u64"
        )]
        let tiles = (1.5 * f64::from(m_x + k) + 4.0).ceil() as u64;
        Ok(Self {
            name,
            tiles,
            steps: f64::from(n - m_x),
            outputs: k,
            acceptance: (1.0 - p).powf(f64::from(n)),
        })
    }

    /// Average time steps per output state: `steps / (outputs · acceptance)`.
    #[must_use]
    pub fn steps_per_state(&self) -> f64 {
        self.steps / (f64::from(self.outputs) * self.acceptance)
    }
}

/// A data block beside identical distillation blocks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Layout {
    /// The data block.
    pub block: DataBlock,
    /// Logical qubits it stores.
    pub qubits: u64,
    /// The distillation block.
    pub distillation: DistillationBlock,
    /// Copies of it.
    pub factories: u32,
    /// Storage tiles per distillation block.
    pub storage_per_factory: u64,
    /// Further tiles: unused tiles that connect storage to the data block.
    pub extra_tiles: u64,
}

/// A layout costed under a scheme.
#[derive(Debug, Clone, PartialEq)]
pub struct Estimate {
    /// Tiles of the data block.
    pub data_tiles: u64,
    /// Of those, the ancilla region: `data_tiles − qubits`.
    pub routing_tiles: u64,
    /// Distillation and storage tiles of every factory.
    pub distillation_tiles: u64,
    /// Every tile of the layout.
    pub tiles: u64,
    /// Time steps per `T` gate.
    pub steps_per_t: f64,
    /// Time steps of the computation.
    pub steps: f64,
    /// The scheme's distance, qubits (`tiles` tiles) and seconds.
    pub physical: Physical,
    /// The layout and composition, stated.
    pub model: String,
}

impl Layout {
    /// Tiles of the data block.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for zero qubits or a count past `u64`.
    pub fn data_tiles(&self) -> Result<u64> {
        self.block
            .tiles(self.qubits)
            .ok_or_else(|| invalid("qubits", "a data block needs 1 to 2^62 qubits"))
    }

    /// Every tile of the layout.
    ///
    /// # Errors
    /// As [`Layout::data_tiles`]; [`QError::InvalidInput`] on overflow.
    pub fn tiles(&self) -> Result<u64> {
        let per_factory = self
            .distillation
            .tiles
            .checked_add(self.storage_per_factory);
        per_factory
            .and_then(|t| t.checked_mul(u64::from(self.factories)))
            .and_then(|t| t.checked_add(self.data_tiles().ok()?))
            .and_then(|t| t.checked_add(self.extra_tiles))
            .ok_or_else(|| invalid("tiles", "the layout's tile count does not fit a u64"))
    }

    /// Time steps per `T` gate: `max(s_block, s_state / factories)`.
    #[must_use]
    pub fn steps_per_t(&self) -> f64 {
        let distillation = self.distillation.steps_per_state() / f64::from(self.factories);
        f64::from(self.block.steps_per_rotation()).max(distillation)
    }

    /// Cost `t_count` sequential `T` gates on this layout under `scheme`, with
    /// a total failure probability at most `target`.
    ///
    /// # Errors
    /// [`QError::Unsupported`] for a scheme without lattice surgery;
    /// [`QError::InvalidInput`] for no factories, a factory that never
    /// yields, zero qubits, or a non-positive `T` count.
    pub fn estimate<S: QecScheme>(
        &self,
        scheme: &S,
        device: Device,
        t_count: f64,
        target: f64,
    ) -> Result<Estimate> {
        let rules = scheme
            .lattice_surgery()
            .map_err(|reason| QError::Unsupported {
                what: format!("a lattice-surgery layout under {}", scheme.name()),
                hint: Some(reason.into()),
            })?;
        if self.factories == 0
            || self.distillation.outputs == 0
            || !(self.distillation.acceptance > 0.0 && self.distillation.acceptance <= 1.0)
            || !(self.distillation.steps.is_finite() && self.distillation.steps > 0.0)
        {
            return Err(invalid(
                "distillation",
                "at least one factory that yields states in finite time is required",
            ));
        }
        if !(t_count.is_finite() && t_count > 0.0) {
            return Err(invalid("t_count", "a positive, finite T count is required"));
        }
        let data_tiles = self.data_tiles()?;
        let tiles = self.tiles()?;
        let steps_per_t = self.steps_per_t();
        let steps = t_count * steps_per_t;
        let physical = scheme.physical(device, tiles, steps, target);
        let model = format!(
            "lattice-surgery layout ({}): {} data block for {} qubits, {} tiles ({}), up to {} \
             steps per rotation; {} {} block(s) of {} tiles + {} storage, {} steps per run, {} \
             output(s), acceptance {}; {} extra tiles; T gate every max({}, {:.4}/{}) = {:.4} \
             steps; every tile charged in every code cycle of every step (Step 3). The scheme \
             below is applied per tile to all {} tiles of this layout, routing and distillation \
             blocks included; where its own text says routing space and factories are not \
             counted, that describes the scheme costed alone, not this estimate. Scheme: {}",
            rules.source,
            self.block,
            self.qubits,
            data_tiles,
            self.block.formula(),
            self.block.steps_per_rotation(),
            self.factories,
            self.distillation.name,
            self.distillation.tiles,
            self.storage_per_factory,
            self.distillation.steps,
            self.distillation.outputs,
            self.distillation.acceptance,
            self.extra_tiles,
            self.block.steps_per_rotation(),
            self.distillation.steps_per_state(),
            self.factories,
            steps_per_t,
            tiles,
            physical.model
        );
        Ok(Estimate {
            data_tiles,
            routing_tiles: data_tiles - self.qubits,
            distillation_tiles: tiles - data_tiles - self.extra_tiles,
            tiles,
            steps_per_t,
            steps,
            physical,
            model,
        })
    }
}

fn invalid(field: &str, message: &str) -> QError {
    QError::InvalidInput {
        field: format!("qec.surgery.{field}"),
        message: message.into(),
    }
}

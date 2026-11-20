//! Which error-correcting code and which magic-state source a resource
//! estimate is costed under: the top-level `resource` block of a job, and the
//! cultivation figures a `resource.factory_model = "cultivation"` job reports.
//!
//! The serialized names are the stable spellings of
//! `qemicore_resource::qec::QecSchemeId` and
//! `qemicore_resource::factory::FactoryModelId`; this crate sits below that
//! one, so the selectors are mirrored here and the workflow maps each name to
//! its library selector exhaustively (and a test there holds the spellings
//! equal).
use serde::{Deserialize, Serialize};

/// `resource`: the costing choices of a `task.prop = "resource"` job.
///
/// Additive and optional: absent from every document that does not name one,
/// whose identity is therefore what it was before the block existed. A
/// member spelling its default (`surface_code`, `fifteen_to_one`) is the
/// member left out, and is dropped from the canonical document, so the two
/// are one run id. Refused, by name, on every job that is not a resource
/// estimate and on every route a choice is not wired for.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "ResourceCostingSpec"))]
#[serde(deny_unknown_fields)]
pub struct CostingSpec {
    /// The error-correcting code the logical counts are costed under;
    /// `surface_code` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qec_scheme: Option<QecSchemeName>,
    /// The magic-state source of the factory scenario; `fifteen_to_one` when
    /// absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub factory_model: Option<FactoryModelName>,
    /// A lattice-surgery layout (Litinski 2019) each encoding row is also
    /// laid out on: tiles, physical qubits and time beside the data-only
    /// figures. Absent: no layout.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layout: Option<LayoutSpec>,
    /// The surface code's per-cycle logical error measured by simulation
    /// beside the law the estimate is costed with
    /// (`qemicore_resource::qec::simulated`). Reported under
    /// `resource.refinement`; it changes no other figure. Absent: no
    /// simulation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refine: Option<RefineSpec>,
}

impl CostingSpec {
    /// Whether no member is given.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.qec_scheme.is_none()
            && self.factory_model.is_none()
            && self.layout.is_none()
            && self.refine.is_none()
    }
}

/// `resource.refine`: a rotated surface-code memory simulated at the
/// device's error rate, at one distance (compared with the law) or two
/// (the law's threshold and prefactor fitted).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RefineSpec {
    /// The circuit noise; `uniform` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noise: Option<RefineNoiseName>,
    /// The decoder; `union_find` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decoder: Option<DecoderName>,
    /// One distance, simulated for as many rounds and compared with the law;
    /// or two ascending, from which the law's constants are fitted.
    pub distances: Vec<u32>,
    /// Shots per basis; 20,000 when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shots: Option<u64>,
    /// The `Z`-basis seed of the first distance; 0 when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
}

/// A circuit-noise model, by the name `resource.refine.noise` takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum RefineNoiseName {
    /// Every gate, reset and measurement at `p`, no idling.
    Uniform,
    /// Uniform plus idle depolarizing (Gidney *et al.* 2021, SD6).
    Sd6,
    /// Gidney *et al.*'s superconducting-inspired model (SI1000).
    Si1000,
}

impl RefineNoiseName {
    /// Every name, in declaration order.
    pub const ALL: [Self; 3] = [Self::Uniform, Self::Sd6, Self::Si1000];

    /// The serialized spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Uniform => "uniform",
            Self::Sd6 => "sd6",
            Self::Si1000 => "si1000",
        }
    }
}

/// A surface-code decoder, by the name `resource.refine.decoder` takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum DecoderName {
    /// Unweighted union-find (Delfosse and Nickerson).
    UnionFind,
    /// Union-find on log-likelihood weights (Huang, Newman and Brown 2020).
    Weighted,
    /// Exact minimum-weight perfect matching.
    Matching,
}

impl DecoderName {
    /// Every name, in declaration order.
    pub const ALL: [Self; 3] = [Self::UnionFind, Self::Weighted, Self::Matching];

    /// The serialized spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UnionFind => "union_find",
            Self::Weighted => "weighted",
            Self::Matching => "matching",
        }
    }
}

/// What `resource.refine` measured: the simulated per-cycle logical error
/// at each distance beside the law's, and the law fitted to two.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RefinementInfo {
    /// The noise model simulated.
    pub noise: String,
    /// The decoder.
    pub decoder: String,
    /// The device's physical error rate the circuit was simulated at.
    pub error_rate: f64,
    /// Shots per basis per distance.
    pub shots: u64,
    /// The `Z`-basis seed of the first distance.
    pub seed: u64,
    /// One row per distance, ascending.
    pub distances: Vec<RefinementRow>,
    /// The law through both simulated points, for two distances.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitted: Option<FittedLaw>,
    /// The simulation, decoder and law, stated.
    pub model: String,
}

/// One simulated distance of [`RefinementInfo`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RefinementRow {
    /// Code distance.
    pub distance: u32,
    /// Rounds simulated (the distance).
    pub rounds: u32,
    /// Measured per-round logical error, either basis failing.
    pub per_round: f64,
    /// Its 95% Wilson sampling interval.
    pub interval: [f64; 2],
    /// The law's `tile_cycle_error` at this distance.
    pub tile_cycle_error: f64,
    /// `per_round / tile_cycle_error`.
    pub ratio: f64,
    /// Logical failures in the `Z` and `X` bases.
    pub failures: [u64; 2],
}

/// The surface-code law `p_L = A·(p/p_th)^((d+1)/2)` fitted to two
/// simulated distances.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FittedLaw {
    /// `p_th`.
    pub threshold: f64,
    /// `A`.
    pub prefactor: f64,
}

/// `resource.layout`: one data block beside identical 15-to-1 distillation
/// blocks, as `qemicore_resource::qec::surgery::Layout` lays them out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LayoutSpec {
    /// The data block design.
    pub block: DataBlockName,
    /// Copies of the 15-to-1 distillation block; 1 when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub factories: Option<u32>,
    /// Storage tiles per distillation block; 0 when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub storage_per_factory: Option<u64>,
    /// Further tiles connecting storage to the data block; 0 when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_tiles: Option<u64>,
}

/// A Litinski data block, by the name `resource.layout.block` takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum DataBlockName {
    /// `1.5n + 3` tiles, up to 9 time steps per rotation.
    Compact,
    /// `2n + 4` tiles, up to 5 time steps per rotation.
    Intermediate,
    /// `2n + √(8n) + 1` tiles, 1 time step per rotation.
    Fast,
}

impl DataBlockName {
    /// Every name, in declaration order.
    pub const ALL: [Self; 3] = [Self::Compact, Self::Intermediate, Self::Fast];

    /// The serialized spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compact => "compact",
            Self::Intermediate => "intermediate",
            Self::Fast => "fast",
        }
    }
}

/// The layout every encoding row was laid out on, and each row's figures.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct LayoutInfo {
    /// `"compact"`, `"intermediate"` or `"fast"`.
    pub block: String,
    /// Distillation blocks.
    pub factories: u32,
    /// Storage tiles per distillation block.
    pub storage_per_factory: u64,
    /// Further connecting tiles.
    pub extra_tiles: u64,
    /// The distillation protocol (`"15-to-1"`, 11 tiles, 11 steps).
    pub distillation: String,
    /// Its acceptance at the default device's injection error.
    pub acceptance: f64,
    /// One row per encoding, in `encodings` order.
    pub rows: Vec<LayoutRowInfo>,
}

/// One encoding row laid out: `T = 4 × Toffolis` sequential `T` gates on
/// the row's logical qubits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct LayoutRowInfo {
    /// The encoding's name, as in `encodings[].encoding`.
    pub encoding: String,
    /// Logical qubits stored in the data block.
    pub logical_qubits: u64,
    /// `T` gates: four per Toffoli.
    pub t_count: f64,
    /// Tiles of the data block.
    pub data_tiles: u64,
    /// Of those, the ancilla (routing) region.
    pub routing_tiles: u64,
    /// Distillation and storage tiles of every factory.
    pub distillation_tiles: u64,
    /// Every tile of the layout.
    pub tiles: u64,
    /// Time steps per `T` gate.
    pub steps_per_t: f64,
    /// Time steps of the computation.
    pub steps: f64,
    /// Code distance meeting the target failure over every tile and step.
    pub code_distance: u32,
    /// Physical qubits of every tile.
    pub physical_qubits: u64,
    /// Wall-clock seconds at the device's cycle time.
    pub seconds: f64,
    /// The layout, composition and scheme, stated.
    pub model: String,
}

/// An error-correcting code, by the name `resource.qec_scheme` takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub enum QecSchemeName {
    /// The rotated surface code with Litinski's Eq. (10) constants; the
    /// default.
    #[serde(rename = "surface_code")]
    SurfaceCode,
    /// The `[[72,12,6]]` bivariate bicycle code (costed as a memory only).
    #[serde(rename = "bb_72_12_6")]
    Bb72,
    /// The `[[90,8,10]]` bivariate bicycle code (memory only).
    #[serde(rename = "bb_90_8_10")]
    Bb90,
    /// The `[[108,8,10]]` bivariate bicycle code (memory only).
    #[serde(rename = "bb_108_8_10")]
    Bb108,
    /// The `[[144,12,12]]` "gross" bivariate bicycle code (memory only).
    #[serde(rename = "bb_144_12_12")]
    Gross,
    /// The `[[288,12,18]]` bivariate bicycle code (memory only).
    #[serde(rename = "bb_288_12_18")]
    Bb288,
}

impl QecSchemeName {
    /// Every name, in declaration order.
    pub const ALL: [Self; 6] = [
        Self::SurfaceCode,
        Self::Bb72,
        Self::Bb90,
        Self::Bb108,
        Self::Gross,
        Self::Bb288,
    ];

    /// The serialized spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SurfaceCode => "surface_code",
            Self::Bb72 => "bb_72_12_6",
            Self::Bb90 => "bb_90_8_10",
            Self::Bb108 => "bb_108_8_10",
            Self::Gross => "bb_144_12_12",
            Self::Bb288 => "bb_288_12_18",
        }
    }
}

/// A magic-state source, by the name `resource.factory_model` takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub enum FactoryModelName {
    /// The serial 15-to-1 distillation scenario; the default.
    #[serde(rename = "fifteen_to_one")]
    FifteenToOne,
    /// Magic-state cultivation from the printed table of Gidney, Shutty and
    /// Jones (2024): errors and attempts, no physical qubits or time.
    #[serde(rename = "cultivation")]
    Cultivation,
}

impl FactoryModelName {
    /// Every name, in declaration order.
    pub const ALL: [Self; 2] = [Self::FifteenToOne, Self::Cultivation];

    /// The serialized spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FifteenToOne => "fifteen_to_one",
            Self::Cultivation => "cultivation",
        }
    }
}

/// What magic-state cultivation's printed table supports for one encoding's
/// `T` states. No physical qubits and no time: the paper gives those only as
/// plots, and they are refused by name in the model line beside this.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CultivationResources {
    /// Uniform depolarizing circuit-noise strength of the row used.
    pub noise: f64,
    /// Target fault distance `d1` of the cultivation stage of that row.
    pub fault_distance: u32,
    /// Distance of the matchable code the escape stage ends in.
    pub final_distance: u32,
    /// `T` states consumed: four per Toffoli.
    pub t_states: u64,
    /// End-to-end logical error per kept state.
    pub t_state_error: f64,
    /// End-to-end discard rate per attempt.
    pub discard_rate: f64,
    /// Expected attempts per kept state, `1/(1 - discard)`.
    pub attempts_per_state: f64,
    /// Expected attempts for all states.
    pub expected_attempts: f64,
    /// Modeled failure, `N_T · ε`.
    pub magic_state_failure: f64,
    /// The modeled failure target the row was chosen against.
    pub target_failure: f64,
}

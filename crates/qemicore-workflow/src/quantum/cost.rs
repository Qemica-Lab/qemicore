//! The cost verb: published fault-tolerant cost models for materials
//! Hamiltonians, from their parameters alone.
//!
//! A molecule reaches a resource estimate through a job, which computes its
//! integrals first (`task.prop = "resource"`). The models here need no
//! integrals: a lattice size and two couplings, a cell volume and an electron
//! count, or a one-norm and the ranks of a factorization are their whole
//! input, and the paper that states the model tabulates its output. Each is a
//! method module of `qemicore_resource` with its own card —
//! `hubbard::trotter`, `hubbard::qubitization`, `first_quantized`,
//! `first_quantized::pseudopotential`, and `bloch::{sparse,
//! single_factorization, double_factorization}` — and this file hands a
//! request's numbers to one of them unchanged and writes down what it
//! returned.
//!
//! One model constructs instead of costing: `hubbard_block_encoding` hands
//! an open chain to `hubbard::block_encoding::run`, which builds and lowers
//! the LCU block encoding the qubitization model costs, and the result
//! carries that circuit (`circuit`: registers, structural and gate counts,
//! `OpenQASM` 3) with its Toffolis beside the cost model's per walk query.
//! One query is not a computation, so it has no physical estimate.
//!
//! # What a result carries
//!
//! - the **logical cost**: Toffolis, T gates where the model counts them,
//!   steps, logical qubits, the one-norm and its parts, and under `details`
//!   everything else the module returned — error constants, register widths,
//!   QROM splits — member for member;
//! - **`table_check`**, as a field of its own and never dropped: each module
//!   says in a sentence which rows of its source's tables it reproduces and
//!   which it does not, and marks the latter `UNVERIFIED AGAINST TABLE`. The
//!   sentence is carried verbatim and `unverified` says whether the marker
//!   is in it. A number from a model that did not reproduce its table is
//!   still the model's number; what it is not is the paper's;
//! - the **citations**, as the module's card gives them;
//! - where the module yields the block-encoding cost shape of the molecular
//!   estimates, that shape (`house_cost`) and the **physical estimate** made
//!   from it by the same two calls a resource job makes per encoding:
//!   `SurfaceCode::physical` for the data qubits and
//!   `qemicore_resource::factory::estimate` for the distillation. The device,
//!   the code and the failure target are the job's defaults, written into
//!   the resolved request (`physical`), so they are part of the identity and
//!   can be set. The pseudopotential model has no logical-qubit expression
//!   in its source, so it has neither, and says so.
//!
//! # Refusals
//!
//! A tensor-hypercontraction cost for Bloch orbitals is refused in the words
//! of `qemicore_resource::bloch::tensor_hypercontraction_refusal`. A
//! parameter that belongs to another scheme or representation is refused
//! before an identity exists, by name; a value outside a model's domain is
//! the model's own refusal, as a failed result.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::result::FactoryInfo;
use qemicore_common::{QError, Result};
use qemicore_interop::qasm3;
use qemicore_qir::optimize;
use qemicore_resource::encoding::{self, BlockEncoding, Inputs};
use qemicore_resource::first_quantized::{self, pseudopotential};
use qemicore_resource::hubbard::{self, block_encoding, qubitization, trotter};
use qemicore_resource::{Device, QecScheme, SurfaceCode, bloch, factory, qec};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::compile::{GateCountsDoc, RegisterDoc, StructureDoc, role_name};
use super::invalid;

/// The marker a cost module puts in its `table_check` where its source's
/// table did not reproduce.
pub const UNVERIFIED_MARKER: &str = "UNVERIFIED AGAINST TABLE";

/// Campbell (2022), as `hubbard/trotter.card.json` cites it.
const CAMPBELL: &str = "E. T. Campbell, \"Early fault-tolerant simulations of the Hubbard \
                        model\", Quantum Sci. Technol. 7, 015007 (2022). Read as \
                        arXiv:2012.09238v4.";
/// Kivlichan et al. (2020), as `hubbard/trotter.card.json` cites it.
const KIVLICHAN: &str = "I. D. Kivlichan, C. Gidney, D. W. Berry, N. Wiebe, J. McClean, W. Sun, \
                         Z. Jiang, N. Rubin, A. Fowler, A. Aspuru-Guzik, H. Neven and R. Babbush, \
                         \"Improved fault-tolerant quantum simulation of condensed-phase \
                         correlated electrons via Trotterization\", Quantum 4, 296 (2020). Read \
                         as arXiv:1902.10673v4.";
/// Babbush et al. (2018), as `hubbard/qubitization.card.json` cites it.
const BABBUSH: &str = "R. Babbush, C. Gidney, D. W. Berry, N. Wiebe, J. McClean, A. Paler, \
                       A. Fowler and H. Neven, \"Encoding Electronic Spectra in Quantum Circuits \
                       with Linear T Complexity\", Phys. Rev. X 8, 041015 (2018).";
/// Jordan and Wigner (1928), as `hubbard/block_encoding.card.json` cites it.
const JORDAN: &str = "P. Jordan and E. Wigner, \"Ueber das Paulische Aequivalenzverbot\", Z. \
                      Phys. 47, 631 (1928).";
/// Childs and Wiebe (2012), as `hubbard/block_encoding.card.json` cites it.
const CHILDS: &str = "A. M. Childs and N. Wiebe, \"Hamiltonian simulation using linear \
                      combinations of unitary operations\", Quantum Inf. Comput. 12, 901 (2012).";
/// Su et al. (2021), as `first_quantized.card.json` cites it.
const SU: &str = "Y. Su, D. W. Berry, N. Wiebe, N. Rubin and R. Babbush, \"Fault-tolerant quantum \
                  simulation of chemistry in first quantization\", PRX Quantum 2, 040332 (2021). \
                  Read as arXiv:2105.12767v3.";
/// Berry et al. (2024), as `first_quantized/pseudopotential.card.json` cites it.
const BERRY: &str = "D. W. Berry, N. C. Rubin, A. O. Elnabawy, G. Ahlers, A. E. DePrince III, \
                     J. Lee, C. Gogolin and R. Babbush, \"Quantum simulation of realistic \
                     materials in first quantization using non-local pseudopotentials\", npj \
                     Quantum Information 10, 130 (2024). Read as arXiv:2312.07654v2.";
/// Rubin et al. (2023), as the `bloch` cards cite it.
const RUBIN: &str = "N. C. Rubin, D. W. Berry, F. D. Malone, A. F. White, T. Khattar, \
                     A. E. DePrince III, S. Sicolo, M. Kuhn, M. Kaicher, J. Lee and R. Babbush, \
                     \"Fault-tolerant quantum simulation of materials using Bloch orbitals\", PRX \
                     Quantum 4, 040303 (2023). Read as arXiv:2302.05531v1.";
/// Lee et al. (2021), as the `bloch` factorization cards cite it.
const LEE: &str = "J. Lee, D. W. Berry, C. Gidney, W. J. Huggins, J. R. McClean, N. Wiebe and \
                   R. Babbush, \"Even More Efficient Quantum Computations of Chemistry Through \
                   Tensor Hypercontraction\", PRX Quantum 2, 030305 (2021).";

/// The failure target of a resource job's physical estimate.
const DEFAULT_TARGET_FAILURE: f64 = crate::execute::DEFAULT_TARGET_FAILURE;

// ───────────────────────────── the request ─────────────────────────────

/// Which step of the Hubbard model is costed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HubbardScheme {
    /// Campbell's plaquette Trotterization.
    Plaquette,
    /// The split-operator step with the fast fermionic Fourier transform and
    /// Kivlichan *et al.*'s tabulated error norm.
    SoFfft,
    /// The same circuit with Campbell's shifted interaction and analytic
    /// error bound.
    SoFfftPlus,
    /// The qubitized walk of Babbush *et al.*.
    Qubitization,
}

impl HubbardScheme {
    const fn trotter(self) -> Option<trotter::Scheme> {
        match self {
            Self::Plaquette => Some(trotter::Scheme::Plaquette),
            Self::SoFfft => Some(trotter::Scheme::SplitOperatorFfft),
            Self::SoFfftPlus => Some(trotter::Scheme::SplitOperatorFfftPlus),
            Self::Qubitization => None,
        }
    }
}

/// The register widths of the first-quantized model, when the request fixes
/// them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegistersSpec {
    /// `n_M`: bits of the inequality test preparing the `1/‖ν‖` state.
    pub inequality_bits: u32,
    /// `n_R`: bits per component of a nuclear position.
    pub position_bits: u32,
    /// `n_T`: bits of the rotation selecting `T` against `U + V`.
    pub selection_bits: u32,
    /// Whether the `1/‖ν‖` preparation is amplitude-amplified.
    pub amplified: bool,
}

/// One nuclear species of the pseudopotential model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpeciesSpec {
    /// Nuclei of this species in the cell.
    pub nuclei: u64,
    /// Parts of the local potential.
    pub local_terms: u32,
    /// Parts of the non-local potential.
    pub nonlocal_terms: u32,
    /// The largest angular momentum of its projectors.
    pub max_angular_momentum: u32,
    /// The largest projector index with a nonzero coefficient.
    pub max_projectors: u32,
}

/// How the negative exponential is interpolated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterpolationSpec {
    /// First order.
    Linear,
    /// Second order.
    Quadratic,
}

/// Which momentum differences the electron–electron one-norm is summed over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DifferenceSetSpec {
    /// `G₀` as the source's Section II defines it.
    Defined,
    /// The range that reproduces the `λ_V` column of its Tables X and XI.
    Tabulated,
}

/// The arithmetic widths of the pseudopotential block encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArithmeticSpec {
    /// The interpolation order. Required: the source costs both and the
    /// module has no default between them.
    pub interpolation: InterpolationSpec,
    /// `b`; resolved to the module's default.
    #[serde(default)]
    pub bits: Option<u32>,
    /// Interpolation points, a power of two; resolved to the module's
    /// default.
    #[serde(default)]
    pub interpolation_points: Option<u64>,
    /// `b_r`; resolved to the module's default.
    #[serde(default)]
    pub rotation_bits: Option<u32>,
    /// Toffolis of one `‖k_ν‖²`; resolved to the module's worst-case
    /// expression for the request's grid.
    #[serde(default)]
    pub norm_toffolis: Option<u64>,
    /// Toffolis of one `k_p · k_q`; resolved likewise.
    #[serde(default)]
    pub dot_toffolis: Option<u64>,
    /// The shifts of the nested boxes for reciprocal vectors of unequal
    /// length; resolved to zero, the module's value for vectors of similar
    /// length.
    #[serde(default)]
    pub box_shifts: Option<[u32; 3]>,
}

/// How the Bloch-orbital Hamiltonian is represented.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlochRepresentation {
    /// The sparse representation.
    Sparse,
    /// Single factorization.
    Sf,
    /// Double factorization.
    Df,
    /// Tensor hypercontraction: named so that it can be refused in the
    /// words of `qemicore_resource::bloch`.
    Thc,
}

/// The model a cost is asked of.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CostModel {
    /// The periodic square-lattice Fermi–Hubbard model with spin.
    Hubbard {
        /// The lattice side `L`.
        side: usize,
        /// The hopping `τ`.
        hopping: f64,
        /// The on-site interaction `u`, in the unit of the hopping.
        interaction: f64,
        /// The step that is costed.
        scheme: HubbardScheme,
        /// The total error in the energy, in the unit of the hopping.
        precision: f64,
        /// For a Trotter scheme: the fraction of the error given to
        /// rotation synthesis. Resolved to the module's default; refused
        /// for `qubitization`.
        #[serde(default)]
        synthesis_fraction: Option<f64>,
        /// For a Trotter scheme: logical ancillas allotted to Hamming
        /// weight phasing. Resolved to zero; refused for `qubitization`.
        #[serde(default)]
        hwp_ancillas: Option<u64>,
    },
    /// The Hubbard LCU block encoding of an open chain, **constructed** and
    /// lowered (`qemicore_resource::hubbard::block_encoding`), its gate
    /// counts set beside the cost model's.
    HubbardBlockEncoding {
        /// Sites of the open chain, `S`.
        chain: usize,
        /// The hopping `t`.
        hopping: f64,
        /// The on-site interaction `u`, in the unit of the hopping.
        interaction: f64,
    },
    /// All-electron first quantization in plane waves, in a cubic cell.
    FirstQuantized {
        /// Electrons, `η`.
        electrons: u64,
        /// The sum of the nuclear charges.
        nuclear_charge: u64,
        /// The cell volume in cubic bohr.
        volume: f64,
        /// Bits per momentum component, `n_p`.
        momentum_bits: u32,
        /// The total RMS error in the energy, in hartree.
        precision: f64,
        /// `b_r`; resolved to the module's default.
        #[serde(default)]
        rotation_bits: Option<u32>,
        /// The register widths, or `null` for those that minimise the
        /// Toffoli count, which the result then reports.
        #[serde(default)]
        registers: Option<RegistersSpec>,
    },
    /// First quantization in plane waves with non-local pseudopotentials.
    FirstQuantizedPseudopotential {
        /// Electrons, `η`.
        electrons: u64,
        /// The reciprocal lattice vectors as rows, in inverse bohr.
        reciprocal: [[f64; 3]; 3],
        /// Bits per momentum component along each reciprocal vector.
        bits: [u32; 3],
        /// The nuclear species.
        species: Vec<SpeciesSpec>,
        /// The arithmetic widths.
        arithmetic: ArithmeticSpec,
        /// Which momentum differences `λ_V` is summed over. Required: the
        /// source's definition and its tables disagree, and the module
        /// offers both.
        difference_set: DifferenceSetSpec,
        /// `λ_loc`, an input: the module does not compute it.
        lambda_local: f64,
        /// `λ_nonloc`, an input likewise.
        lambda_nonlocal: f64,
        /// The error in the energy, in hartree.
        precision: f64,
    },
    /// Second quantization in Bloch orbitals on a k-point mesh.
    Bloch {
        /// The representation of the two-electron integrals.
        representation: BlochRepresentation,
        /// Spin orbitals in the primitive cell.
        spin_orbitals: u64,
        /// The k-point mesh.
        mesh: [u64; 3],
        /// Bits of one crystal-momentum register, or `null` for the
        /// source's Eq. (A12).
        #[serde(default)]
        momentum_register: Option<u64>,
        /// The one-norm the walk operator normalises by, an input.
        lambda: f64,
        /// The error in the energy, in hartree; for the whole cell or per
        /// cell as `lambda` is.
        precision: f64,
        /// `ℵ`; resolved to the default of `qemicore_resource::encoding`.
        #[serde(default)]
        coefficient_bits: Option<u32>,
        /// `b_r`; resolved to the default of `qemicore_resource::bloch`.
        #[serde(default)]
        rotation_bits: Option<u32>,
        /// For `sparse`: the symmetry-unique nonzero coefficients, `d`.
        #[serde(default)]
        nonzero: Option<u64>,
        /// For `sf` and `df`: the auxiliary rank, `M`.
        #[serde(default)]
        auxiliary_rank: Option<u64>,
        /// For `df`: the eigenvectors kept by the second factorization.
        #[serde(default)]
        eigenvectors: Option<u64>,
        /// For `df`: bits of a rotation angle; resolved to the module's
        /// default.
        #[serde(default)]
        angle_bits: Option<u32>,
    },
}

/// The device, the code and the failure target a physical estimate is made
/// for. Every member is resolved to the value a resource job uses.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhysicalSpec {
    /// Total failure probability the estimate is to meet.
    #[serde(default)]
    pub target_failure: Option<f64>,
    /// Physical error rate per operation.
    #[serde(default)]
    pub error_rate: Option<f64>,
    /// Syndrome-extraction cycle time, in seconds.
    #[serde(default)]
    pub cycle_seconds: Option<f64>,
    /// Threshold error rate of the surface code.
    #[serde(default)]
    pub threshold: Option<f64>,
    /// Prefactor of its logical error rate.
    #[serde(default)]
    pub prefactor: Option<f64>,
}

/// The cost verb.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cost {
    /// The model and its parameters.
    pub model: CostModel,
    /// What the physical estimate is made for; resolved to a resource job's
    /// defaults, member by member.
    #[serde(default)]
    pub physical: PhysicalSpec,
}

fn not_read(field: &str, set: bool, by: &str) -> Result<()> {
    if set {
        return Err(invalid(
            &format!("cost.model.{field}"),
            format!("`{field}` is read by {by} only; leave it out"),
        ));
    }
    Ok(())
}

fn needed<T>(field: &str, value: Option<T>, by: &str) -> Result<T> {
    value.ok_or_else(|| {
        invalid(
            &format!("cost.model.{field}"),
            format!("{by} needs `{field}`; the model has no default for it"),
        )
    })
}

pub(super) fn resolve_cost(cost: &mut Cost) -> Result<()> {
    match &mut cost.model {
        CostModel::Hubbard {
            scheme,
            synthesis_fraction,
            hwp_ancillas,
            ..
        } => {
            if scheme.trotter().is_some() {
                synthesis_fraction.get_or_insert(trotter::DEFAULT_SYNTHESIS_FRACTION);
                hwp_ancillas.get_or_insert(0);
            } else {
                let by = "the Trotter schemes (plaquette, so_ffft, so_ffft_plus)";
                not_read("synthesis_fraction", synthesis_fraction.is_some(), by)?;
                not_read("hwp_ancillas", hwp_ancillas.is_some(), by)?;
            }
        }
        CostModel::FirstQuantized { rotation_bits, .. } => {
            rotation_bits.get_or_insert(first_quantized::DEFAULT_ROTATION_BITS);
        }
        CostModel::HubbardBlockEncoding { .. } => {}
        CostModel::FirstQuantizedPseudopotential {
            bits, arithmetic, ..
        } => {
            let width = *arithmetic
                .bits
                .get_or_insert(pseudopotential::DEFAULT_ARITHMETIC_BITS);
            arithmetic
                .interpolation_points
                .get_or_insert(pseudopotential::DEFAULT_INTERPOLATION_POINTS);
            arithmetic
                .rotation_bits
                .get_or_insert(pseudopotential::DEFAULT_ROTATION_BITS);
            arithmetic.box_shifts.get_or_insert([0; 3]);
            if arithmetic.norm_toffolis.is_none() {
                arithmetic.norm_toffolis =
                    Some(pseudopotential::worst_case_norm_toffolis(*bits, width)?);
            }
            if arithmetic.dot_toffolis.is_none() {
                arithmetic.dot_toffolis =
                    Some(pseudopotential::worst_case_dot_toffolis(*bits, width)?);
            }
        }
        CostModel::Bloch {
            representation,
            coefficient_bits,
            rotation_bits,
            nonzero,
            auxiliary_rank,
            eigenvectors,
            angle_bits,
            ..
        } => {
            let (sparse, sf, df) = (
                *representation == BlochRepresentation::Sparse,
                *representation == BlochRepresentation::Sf,
                *representation == BlochRepresentation::Df,
            );
            not_read("nonzero", nonzero.is_some() && !sparse, "`sparse`")?;
            not_read(
                "auxiliary_rank",
                auxiliary_rank.is_some() && !(sf || df),
                "`sf` and `df`",
            )?;
            not_read("eigenvectors", eigenvectors.is_some() && !df, "`df`")?;
            not_read("angle_bits", angle_bits.is_some() && !df, "`df`")?;
            if sparse {
                needed("nonzero", *nonzero, "the sparse representation")?;
            }
            if sf || df {
                needed("auxiliary_rank", *auxiliary_rank, "a factorization")?;
            }
            if df {
                needed("eigenvectors", *eigenvectors, "the double factorization")?;
                angle_bits.get_or_insert(bloch::double_factorization::DEFAULT_ANGLE_BITS);
            }
            // A hypercontraction request is refused when it runs, in the
            // module's words; it has no widths to resolve.
            if *representation != BlochRepresentation::Thc {
                coefficient_bits.get_or_insert(encoding::DEFAULT_COEFFICIENT_BITS);
                rotation_bits.get_or_insert(bloch::DEFAULT_ROTATION_BITS);
            }
        }
    }
    let (code, device) = (SurfaceCode::default(), Device::default());
    let physical = &mut cost.physical;
    physical
        .target_failure
        .get_or_insert(DEFAULT_TARGET_FAILURE);
    physical.error_rate.get_or_insert(device.error_rate);
    physical.cycle_seconds.get_or_insert(device.cycle_seconds);
    physical.threshold.get_or_insert(code.threshold);
    physical.prefactor.get_or_insert(code.prefactor);
    Ok(())
}

// ───────────────────────────── the result ─────────────────────────────

/// What a cost module says about its source's tables.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TableCheckDoc {
    /// `verified` when the statement holds no `UNVERIFIED AGAINST TABLE`
    /// marker, `unverified` when it begins with one, and
    /// `partly_unverified` when it names both rows that reproduce and rows
    /// that do not.
    pub status: &'static str,
    /// Whether the statement holds the marker at all.
    pub unverified: bool,
    /// The module's statement, verbatim.
    pub statement: String,
}

/// The logical cost of a model.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LogicalCostDoc {
    /// Qubits of the system register.
    pub system_qubits: u64,
    /// Logical qubits of the whole computation, magic-state factories and
    /// routing excluded; `null` where the source gives no expression.
    pub logical_qubits: Option<u64>,
    /// Steps: Trotter steps for a product formula, walk steps otherwise.
    pub steps: u64,
    /// Toffolis of one step, where the model costs a step in Toffolis.
    pub toffolis_per_step: Option<u64>,
    /// Toffolis of the whole computation, as the model counts them. For a
    /// Trotter model this excludes the T gates of rotation synthesis.
    pub toffolis: u64,
    /// T gates of the whole computation, where the model counts T gates.
    pub t_gates: Option<u64>,
    /// The one-norm, where the model has one.
    pub lambda: Option<f64>,
    /// Its parts, by name, where the model splits it.
    pub lambda_parts: Value,
}

/// The block-encoding cost shape of the molecular estimates.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HouseCostDoc {
    /// The encoding's name.
    pub encoding: &'static str,
    /// Toffolis (or Toffoli equivalents) per step.
    pub toffolis_per_step: u64,
    /// Steps.
    pub steps: u64,
    /// Toffolis (or Toffoli equivalents) for the whole computation.
    pub toffolis: u64,
    /// Logical qubits.
    pub logical_qubits: u64,
    /// First-register angle width, where the encoding has one.
    pub rotation_bits: u32,
    /// The formulas, constants and sources that produced these numbers.
    pub model: String,
}

/// The physical estimate of a logical cost.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CostPhysicalDoc {
    /// The failure target the estimate is made for.
    pub target_failure: f64,
    /// Whether the code reaches the target on this device at all.
    pub achievable: bool,
    /// The code distance of the data qubits; `null` when unachievable.
    pub code_distance: Option<u32>,
    /// Physical qubits of the data registers; `null` when unachievable.
    pub physical_qubits: Option<u64>,
    /// Wall-clock seconds from the logical operation count; `null` when
    /// unachievable.
    pub seconds: Option<f64>,
    /// The formulas of the data-qubit estimate.
    pub model: String,
    /// The magic-state factory estimate.
    pub factory: FactoryInfo,
}

/// What a cost produced.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CostData {
    /// The model, by its request name.
    pub model: &'static str,
    /// The scheme or encoding, by the module's own name.
    pub encoding: &'static str,
    /// The method module that produced the numbers.
    pub module: &'static str,
    /// The sources, as the module's card cites them.
    pub citations: Vec<&'static str>,
    /// What the module says about its source's tables.
    pub table_check: TableCheckDoc,
    /// Further statements of the module about what its numbers leave out.
    pub notes: Vec<&'static str>,
    /// The logical cost.
    pub logical: LogicalCostDoc,
    /// Everything else the module returned, member for member.
    pub details: Value,
    /// The module's own description of its formulas and inputs.
    pub description: String,
    /// The block-encoding cost shape, where the model yields it.
    pub house_cost: Option<HouseCostDoc>,
    /// The physical estimate made from it.
    pub physical: Option<CostPhysicalDoc>,
    /// Why there is no physical estimate, where there is none.
    pub physical_omitted: Option<&'static str>,
    /// The constructed circuit, for a model that constructs one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub circuit: Option<CostCircuitDoc>,
}

/// A circuit a cost model constructed: its registers, counts and text.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CostCircuitDoc {
    /// Number of qubits.
    pub qubits: usize,
    /// The registers, in qubit order.
    pub registers: Vec<RegisterDoc>,
    /// The structural counts of the construction's node.
    pub structure: StructureDoc,
    /// The gates of the lowered circuit, counted the way a Clifford+T
    /// estimate counts them; it is not optimized.
    pub gates: GateCountsDoc,
    /// The lowered circuit as `OpenQASM` 3.
    pub qasm3: String,
}

fn table_check(statement: &str) -> TableCheckDoc {
    let unverified = statement.contains(UNVERIFIED_MARKER);
    TableCheckDoc {
        status: if !unverified {
            "verified"
        } else if statement.trim_start().starts_with(UNVERIFIED_MARKER) {
            "unverified"
        } else {
            "partly_unverified"
        },
        unverified,
        statement: statement.to_owned(),
    }
}

fn internal(message: &str) -> QError {
    QError::Internal {
        location: "quantum::cost".into(),
        message: message.into(),
    }
}

fn resolved<T: Copy>(value: Option<T>, what: &str) -> Result<T> {
    value.ok_or_else(|| internal(&format!("{what} reached the cost verb unresolved")))
}

fn house(cost: &encoding::Cost) -> HouseCostDoc {
    HouseCostDoc {
        encoding: cost.encoding,
        toffolis_per_step: cost.toffolis_per_step,
        steps: cost.steps,
        toffolis: cost.toffolis,
        logical_qubits: cost.logical_qubits,
        rotation_bits: cost.rotation_bits,
        model: cost.model.clone(),
    }
}

/// The physical estimate of a cost: the two calls a resource job makes for
/// each of its encodings, with the request's device, code and target.
#[expect(
    clippy::cast_precision_loss,
    reason = "logical Toffoli count passed to the physical model, as the resource job passes it"
)]
fn physical(ctx: &Ctx, spec: &PhysicalSpec, cost: &encoding::Cost) -> Result<CostPhysicalDoc> {
    let target_failure = resolved(spec.target_failure, "physical.target_failure")?;
    let code = SurfaceCode {
        threshold: resolved(spec.threshold, "physical.threshold")?,
        prefactor: resolved(spec.prefactor, "physical.prefactor")?,
    };
    let device = Device {
        error_rate: resolved(spec.error_rate, "physical.error_rate")?,
        cycle_seconds: resolved(spec.cycle_seconds, "physical.cycle_seconds")?,
    };
    code.validate()
        .map_err(|why| invalid("cost.physical", why))?;
    for (name, value) in [
        ("target_failure", target_failure),
        ("error_rate", device.error_rate),
        ("cycle_seconds", device.cycle_seconds),
    ] {
        if !(value.is_finite() && value > 0.0) {
            return Err(invalid(
                &format!("cost.physical.{name}"),
                format!("{value} is not positive and finite"),
            ));
        }
    }
    let data = code.physical(
        device,
        cost.logical_qubits,
        cost.toffolis as f64,
        target_failure,
    );
    let factory = factory::estimate(
        ctx,
        code,
        device,
        cost.logical_qubits,
        cost.toffolis,
        factory::Settings {
            target_failure,
            ..factory::Settings::default()
        },
    )?;
    let achievable = data.distance != qec::UNACHIEVABLE;
    Ok(CostPhysicalDoc {
        target_failure,
        achievable,
        code_distance: achievable.then_some(data.distance),
        physical_qubits: achievable.then_some(data.data_qubits),
        seconds: achievable.then_some(data.seconds),
        model: data.model,
        factory,
    })
}

/// A count the Bloch modules hold in 128 bits, as a document holds it.
fn wide(value: u128) -> Option<u64> {
    u64::try_from(value).ok()
}

fn qrom(q: &bloch::Qrom) -> Value {
    json!({"split": q.split, "toffolis": wide(q.toffolis)})
}

/// What one model returned, before the physical estimate.
struct Costed {
    model: &'static str,
    encoding: &'static str,
    module: &'static str,
    citations: Vec<&'static str>,
    table_check: &'static str,
    notes: Vec<&'static str>,
    logical: LogicalCostDoc,
    details: Value,
    description: String,
    house: Option<encoding::Cost>,
    physical_omitted: Option<&'static str>,
    circuit: Option<CostCircuitDoc>,
}

fn hubbard_trotter(
    ctx: &Ctx,
    lattice: hubbard::Lattice,
    scheme: trotter::Scheme,
    precision: f64,
    synthesis_fraction: f64,
    hwp_ancillas: u64,
) -> Result<Costed> {
    let estimate = trotter::run(
        ctx,
        &trotter::Settings {
            lattice,
            scheme,
            precision,
            synthesis_fraction,
            hwp_ancillas,
        },
    )?;
    let house = estimate.cost()?;
    let constant = estimate.error_constant;
    let notes = if lattice.side == 4 && scheme != trotter::Scheme::SplitOperatorFfft {
        vec![trotter::SIDE_FOUR_NOTE]
    } else {
        Vec::new()
    };
    Ok(Costed {
        model: "hubbard",
        encoding: estimate.scheme,
        module: "qemicore_resource::hubbard::trotter",
        citations: vec![CAMPBELL, KIVLICHAN],
        table_check: estimate.table_check,
        notes,
        logical: LogicalCostDoc {
            system_qubits: estimate.system_qubits,
            logical_qubits: Some(estimate.logical_qubits),
            steps: estimate.steps,
            toffolis_per_step: Some(estimate.step.toffolis),
            toffolis: estimate.toffolis,
            t_gates: Some(estimate.t_gates),
            lambda: None,
            lambda_parts: Value::Null,
        },
        details: json!({
            "error_constant": {
                "value": constant.value,
                "so1": constant.so1,
                "so2": constant.so2,
                "plaquette_extra": constant.plaquette_extra,
                "hopping_norm": constant.hopping_norm,
            },
            "step": {
                "toffolis": estimate.step.toffolis,
                "t_gates": estimate.step.t_gates,
                "rotations": estimate.step.rotations,
                "batch": estimate.step.batch,
                "ancillas_used": estimate.step.ancillas_used,
            },
            "step_time": estimate.step_time,
            "step_error": estimate.step_error,
            "t_per_rotation": estimate.t_per_rotation,
            "t_gates_per_step": estimate.t_gates_per_step(),
            "catalysed_toffolis": estimate.catalysed_toffolis,
        }),
        description: estimate.model,
        house: Some(house),
        physical_omitted: None,
        circuit: None,
    })
}

fn hubbard_qubitization(lattice: hubbard::Lattice, precision: f64) -> Result<Costed> {
    let model = qubitization::HubbardQubitization { lattice };
    let details = model.details(precision)?;
    let house = model.cost(&model.inputs(precision)?)?;
    Ok(Costed {
        model: "hubbard",
        encoding: house.encoding,
        module: "qemicore_resource::hubbard::qubitization",
        citations: vec![BABBUSH],
        table_check: qubitization::TABLE_CHECK,
        notes: vec![qubitization::LEADING_ORDER],
        logical: LogicalCostDoc {
            system_qubits: lattice.spin_orbitals(),
            logical_qubits: Some(house.logical_qubits),
            steps: details.queries,
            toffolis_per_step: Some(house.toffolis_per_step),
            toffolis: house.toffolis,
            t_gates: Some(details.t_gates),
            lambda: Some(details.lambda),
            lambda_parts: Value::Null,
        },
        details: json!({
            "phase_bits": details.phase_bits,
            "queries": details.queries,
            "t_per_query": details.t_per_query,
            "logical_ancillas": details.logical_ancillas,
        }),
        description: house.model.clone(),
        house: Some(house),
        physical_omitted: None,
        circuit: None,
    })
}

/// What the constructed block encoding is checked against, in place of a
/// table of its source.
pub const CONSTRUCTION_TABLE_CHECK: &str = "UNVERIFIED AGAINST TABLE: no table of the source \
    tabulates this construction. Its λ is the Eq. (60) one-norm 2Bt + Su (lambda_formula \
    beside lambda), and the block it encodes is H/λ, which the module's tests verify column \
    by column on a dense state vector; its gate counts are its own";

/// How the construction relates to the cost model it is set beside.
pub const CONSTRUCTION_NOTE: &str = "the same block (the same strings, the same λ) as the \
    qubitization cost model's but not the same circuit: this SELECT indexes the 4B + 3S + 1 \
    strings directly, about 2L Toffolis, while the model's 10N/4 Toffolis per walk query \
    (Babbush et al. Eq. (61), four T gates per compute-AND) index the Hamiltonian by orbital \
    registers; PREPARE's rotations, which the model leaves out, are counted here";

/// Why a constructed block encoding has no physical estimate.
const CONSTRUCTION_NO_PHYSICAL: &str = "one block-encoding query is not a computation: it has \
    no precision and no step count, so no physical estimate is made; --model hubbard \
    --scheme qubitization costs the walk of the periodic lattice";

/// The Hubbard LCU block encoding of an open chain of `chain` sites,
/// constructed and lowered by `block_encoding::run`, with its circuit.
fn hubbard_construction(ctx: &Ctx, chain: usize, hopping: f64, interaction: f64) -> Result<Costed> {
    let instance = block_encoding::Instance::chain(chain, hopping, interaction)?;
    let built = block_encoding::run(ctx, &instance)?;
    let circuit = &built.lowered.circuit;
    let spin_orbitals = instance.spin_orbitals() as u64;
    let model_t = qubitization::T_PER_SPIN_ORBITAL * spin_orbitals;
    let doc = CostCircuitDoc {
        qubits: circuit.qubits(),
        registers: built
            .lowered
            .layout
            .registers()
            .iter()
            .map(|register| RegisterDoc {
                role: role_name(register.role),
                start: register.start,
                len: register.len,
            })
            .collect(),
        structure: built.lowered.counts.into(),
        gates: optimize::gate_counts(circuit).into(),
        qasm3: qasm3::export(circuit),
    };
    Ok(Costed {
        model: "hubbard_block_encoding",
        encoding: "hubbard-lcu-block-encoding",
        module: "qemicore_resource::hubbard::block_encoding",
        citations: vec![JORDAN, BABBUSH, CHILDS],
        table_check: CONSTRUCTION_TABLE_CHECK,
        notes: vec![CONSTRUCTION_NOTE],
        logical: LogicalCostDoc {
            system_qubits: spin_orbitals,
            logical_qubits: Some(circuit.qubits() as u64),
            steps: 1,
            toffolis_per_step: Some(built.toffolis as u64),
            toffolis: built.toffolis as u64,
            t_gates: None,
            lambda: Some(built.lambda),
            lambda_parts: json!({
                "hopping": 2.0 * instance.bonds.len() as f64 * hopping,
                "interaction": instance.sites as f64 * interaction,
            }),
        },
        details: json!({
            "sites": instance.sites,
            "bonds": instance.bonds.len(),
            "strings": built.strings,
            "lambda_formula": built.lambda_formula,
            "toffolis": built.toffolis,
            "rotations": built.rotations,
            "gates": built.gates,
            "model_toffolis_per_query": built.model_toffolis,
            "model_t_gates_per_query": model_t,
            "max_sites": block_encoding::MAX_SITES,
        }),
        description: format!(
            "PREPARE† · SELECT · PREPARE of the {} Jordan–Wigner strings of an open {}-site \
             Hubbard chain (t = {hopping}, u = {interaction}), lowered: {} Toffolis and {} Ry \
             rotations in {} gates on {} qubits, against the cost model's {} Toffolis per walk \
             query at N = {spin_orbitals}",
            built.strings,
            instance.sites,
            built.toffolis,
            built.rotations,
            built.gates,
            circuit.qubits(),
            built.model_toffolis
        ),
        house: None,
        physical_omitted: Some(CONSTRUCTION_NO_PHYSICAL),
        circuit: Some(doc),
    })
}

fn first_quantization(ctx: &Ctx, settings: &first_quantized::Settings) -> Result<Costed> {
    let estimate = first_quantized::run(ctx, settings)?;
    let house = estimate.cost();
    let (registers, errors, sums) = (estimate.registers, estimate.errors, estimate.sums);
    Ok(Costed {
        model: "first_quantized",
        encoding: house.encoding,
        module: "qemicore_resource::first_quantized",
        citations: vec![SU],
        table_check: estimate.table_check,
        notes: Vec::new(),
        logical: LogicalCostDoc {
            system_qubits: estimate.system_qubits,
            logical_qubits: Some(estimate.logical_qubits),
            steps: estimate.steps,
            toffolis_per_step: Some(estimate.toffolis_per_step),
            toffolis: estimate.toffolis,
            t_gates: None,
            lambda: Some(estimate.lambda),
            lambda_parts: json!({
                "kinetic": estimate.lambda_kinetic,
                "external": estimate.lambda_external,
                "electron": estimate.lambda_electron,
            }),
        },
        details: json!({
            "plane_waves": estimate.plane_waves,
            "lattice_sums": {
                "lambda_nu": sums.lambda_nu,
                "lambda_nu_prepared": sums.lambda_nu_prepared,
                "success_probability": sums.success_probability,
                "inverse_norm_sum": sums.inverse_norm_sum,
            },
            "equal_superposition_success": estimate.equal_superposition_success,
            "registers": {
                "inequality_bits": registers.inequality_bits,
                "position_bits": registers.position_bits,
                "selection_bits": registers.selection_bits,
                "amplified": registers.amplified,
                "chosen_by": if settings.registers.is_some() { "the request" }
                             else { "the Toffoli-minimising search of the module" },
            },
            "errors": {
                "preparation": errors.preparation,
                "position": errors.position,
                "selection": errors.selection,
                "phase_estimation": errors.phase_estimation,
            },
            "swap_iteration_toffolis": estimate.swap_iteration_toffolis,
        }),
        description: estimate.model,
        house: Some(house),
        physical_omitted: None,
        circuit: None,
    })
}

const PSEUDOPOTENTIAL_NO_PHYSICAL: &str = "the source gives no expression for the logical \
    qubits of the pseudopotential block encoding, and the module computes none; a physical \
    estimate needs one, so none is made";

fn pseudopotential_cost(ctx: &Ctx, settings: &pseudopotential::Settings) -> Result<Costed> {
    let estimate = pseudopotential::run(ctx, settings)?;
    let block = estimate.block_encoding;
    Ok(Costed {
        model: "first_quantized_pseudopotential",
        encoding: "first-quantized-pseudopotential",
        module: "qemicore_resource::first_quantized::pseudopotential",
        citations: vec![BERRY, SU],
        table_check: estimate.table_check,
        notes: Vec::new(),
        logical: LogicalCostDoc {
            system_qubits: estimate.system_qubits,
            logical_qubits: None,
            steps: estimate.steps,
            toffolis_per_step: Some(block.total),
            toffolis: estimate.toffolis,
            t_gates: None,
            lambda: Some(estimate.lambda),
            lambda_parts: json!({
                "kinetic": estimate.lambda_kinetic,
                "electron": estimate.lambda_electron,
                "local": estimate.lambda_local,
                "nonlocal": estimate.lambda_nonlocal,
            }),
        },
        details: json!({
            "plane_waves": estimate.plane_waves,
            "volume": estimate.volume,
            "block_encoding": {
                "electron_selection": block.electron_selection,
                "momentum_swaps": block.momentum_swaps,
                "kinetic_selection": block.kinetic_selection,
                "electron_preparation": block.electron_preparation,
                "momentum_arithmetic": block.momentum_arithmetic,
                "phase": block.phase,
                "pseudopotential_preparation": block.pseudopotential_preparation,
                "pseudopotential_arithmetic": block.pseudopotential_arithmetic,
                "total": block.total,
            },
        }),
        description: estimate.model,
        house: None,
        physical_omitted: Some(PSEUDOPOTENTIAL_NO_PHYSICAL),
        circuit: None,
    })
}

/// A Bloch-orbital cost in the shape every representation shares.
#[allow(
    clippy::too_many_arguments,
    reason = "one representation's module, citations, statement and the three things it returned"
)]
fn bloch_costed(
    cell: &bloch::Cell,
    inputs: &Inputs,
    module: &'static str,
    citations: Vec<&'static str>,
    statement: &'static str,
    house: encoding::Cost,
    momentum_bits: u64,
    details: Value,
) -> Costed {
    let mut details = details;
    if let Value::Object(members) = &mut details {
        members.insert("k_points".into(), cell.k_points().into());
        members.insert("momentum_bits".into(), momentum_bits.into());
        members.insert("coefficient_bits".into(), inputs.coefficient_bits.into());
    }
    Costed {
        model: "bloch",
        encoding: house.encoding,
        module,
        citations,
        table_check: statement,
        notes: Vec::new(),
        logical: LogicalCostDoc {
            system_qubits: cell.system_qubits(),
            logical_qubits: Some(house.logical_qubits),
            steps: house.steps,
            toffolis_per_step: Some(house.toffolis_per_step),
            toffolis: house.toffolis,
            t_gates: None,
            lambda: Some(inputs.lambda),
            lambda_parts: Value::Null,
        },
        details,
        description: house.model.clone(),
        house: Some(house),
        physical_omitted: None,
        circuit: None,
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "one arm per model, each handing the request's members to its module unchanged"
)]
fn evaluate(ctx: &Ctx, model: &CostModel) -> Result<Costed> {
    match model {
        CostModel::Hubbard {
            side,
            hopping,
            interaction,
            scheme,
            precision,
            synthesis_fraction,
            hwp_ancillas,
        } => {
            let lattice = hubbard::Lattice {
                side: *side,
                hopping: *hopping,
                interaction: *interaction,
            };
            match scheme.trotter() {
                Some(step) => hubbard_trotter(
                    ctx,
                    lattice,
                    step,
                    *precision,
                    resolved(*synthesis_fraction, "synthesis_fraction")?,
                    resolved(*hwp_ancillas, "hwp_ancillas")?,
                ),
                None => hubbard_qubitization(lattice, *precision),
            }
        }
        CostModel::HubbardBlockEncoding {
            chain,
            hopping,
            interaction,
        } => hubbard_construction(ctx, *chain, *hopping, *interaction),
        CostModel::FirstQuantized {
            electrons,
            nuclear_charge,
            volume,
            momentum_bits,
            precision,
            rotation_bits,
            registers,
        } => first_quantization(
            ctx,
            &first_quantized::Settings {
                system: first_quantized::System {
                    electrons: *electrons,
                    nuclear_charge: *nuclear_charge,
                    volume: *volume,
                    momentum_bits: *momentum_bits,
                },
                precision: *precision,
                rotation_bits: resolved(*rotation_bits, "rotation_bits")?,
                registers: registers.map(|r| first_quantized::Registers {
                    inequality_bits: r.inequality_bits,
                    position_bits: r.position_bits,
                    selection_bits: r.selection_bits,
                    amplified: r.amplified,
                }),
            },
        ),
        CostModel::FirstQuantizedPseudopotential {
            electrons,
            reciprocal,
            bits,
            species,
            arithmetic,
            difference_set,
            lambda_local,
            lambda_nonlocal,
            precision,
        } => pseudopotential_cost(
            ctx,
            &pseudopotential::Settings {
                electrons: *electrons,
                lattice: pseudopotential::Lattice {
                    reciprocal: *reciprocal,
                    bits: *bits,
                },
                species: species
                    .iter()
                    .map(|s| pseudopotential::Species {
                        nuclei: s.nuclei,
                        local_terms: s.local_terms,
                        nonlocal_terms: s.nonlocal_terms,
                        max_angular_momentum: s.max_angular_momentum,
                        max_projectors: s.max_projectors,
                    })
                    .collect(),
                arithmetic: pseudopotential::Arithmetic {
                    bits: resolved(arithmetic.bits, "arithmetic.bits")?,
                    interpolation: match arithmetic.interpolation {
                        InterpolationSpec::Linear => pseudopotential::Interpolation::Linear,
                        InterpolationSpec::Quadratic => pseudopotential::Interpolation::Quadratic,
                    },
                    interpolation_points: resolved(
                        arithmetic.interpolation_points,
                        "arithmetic.interpolation_points",
                    )?,
                    rotation_bits: resolved(arithmetic.rotation_bits, "arithmetic.rotation_bits")?,
                    norm_toffolis: resolved(arithmetic.norm_toffolis, "arithmetic.norm_toffolis")?,
                    dot_toffolis: resolved(arithmetic.dot_toffolis, "arithmetic.dot_toffolis")?,
                    box_shifts: resolved(arithmetic.box_shifts, "arithmetic.box_shifts")?,
                },
                difference_set: match difference_set {
                    DifferenceSetSpec::Defined => pseudopotential::DifferenceSet::Defined,
                    DifferenceSetSpec::Tabulated => pseudopotential::DifferenceSet::Tabulated,
                },
                lambda_local: *lambda_local,
                lambda_nonlocal: *lambda_nonlocal,
                precision: *precision,
            },
        ),
        CostModel::Bloch {
            representation,
            spin_orbitals,
            mesh,
            momentum_register,
            lambda,
            precision,
            coefficient_bits,
            rotation_bits,
            nonzero,
            auxiliary_rank,
            eigenvectors,
            angle_bits,
        } => {
            if *representation == BlochRepresentation::Thc {
                return Err(bloch::tensor_hypercontraction_refusal());
            }
            let cell = bloch::Cell {
                spin_orbitals: *spin_orbitals,
                mesh: *mesh,
                momentum_register: *momentum_register,
            };
            cell.validate()?;
            let inputs = Inputs {
                spin_orbitals: usize::try_from(cell.system_qubits()).map_err(|_| {
                    internal("a validated cell has more spin orbitals than this target addresses")
                })?,
                lambda: *lambda,
                precision: *precision,
                coefficient_bits: resolved(*coefficient_bits, "coefficient_bits")?,
            };
            let rotation_bits = resolved(*rotation_bits, "rotation_bits")?;
            match representation {
                BlochRepresentation::Sparse => {
                    let encoding = bloch::sparse::Sparse {
                        cell,
                        nonzero: resolved(*nonzero, "nonzero")?,
                        rotation_bits,
                    };
                    let d = encoding.details(&inputs)?;
                    Ok(bloch_costed(
                        &cell,
                        &inputs,
                        "qemicore_resource::bloch::sparse",
                        vec![RUBIN],
                        bloch::sparse::TABLE_CHECK,
                        encoding.cost(&inputs)?,
                        d.momentum_bits,
                        json!({
                            "nonzero": encoding.nonzero,
                            "output_bits": d.output_bits,
                            "preparation": qrom(&d.preparation),
                            "erasure": qrom(&d.erasure),
                        }),
                    ))
                }
                BlochRepresentation::Sf => {
                    let encoding = bloch::single_factorization::SingleFactorization {
                        cell,
                        auxiliary_rank: resolved(*auxiliary_rank, "auxiliary_rank")?,
                        rotation_bits,
                    };
                    let d = encoding.details(&inputs)?;
                    Ok(bloch_costed(
                        &cell,
                        &inputs,
                        "qemicore_resource::bloch::single_factorization",
                        vec![RUBIN, LEE],
                        bloch::single_factorization::TABLE_CHECK,
                        encoding.cost(&inputs)?,
                        d.momentum_bits,
                        json!({
                            "auxiliary_rank": encoding.auxiliary_rank,
                            "inner_items": d.inner_items,
                            "inner_output_bits": d.inner_output_bits,
                            "inner_qrom": {
                                "first": d.inner_qrom.first,
                                "second": d.inner_qrom.second,
                                "toffolis": wide(d.inner_qrom.toffolis),
                            },
                        }),
                    ))
                }
                BlochRepresentation::Df => {
                    let encoding = bloch::double_factorization::DoubleFactorization {
                        cell,
                        auxiliary_rank: resolved(*auxiliary_rank, "auxiliary_rank")?,
                        eigenvectors: resolved(*eigenvectors, "eigenvectors")?,
                        angle_bits: resolved(*angle_bits, "angle_bits")?,
                        rotation_bits,
                    };
                    let d = encoding.details(&inputs)?;
                    Ok(bloch_costed(
                        &cell,
                        &inputs,
                        "qemicore_resource::bloch::double_factorization",
                        vec![RUBIN, LEE],
                        bloch::double_factorization::TABLE_CHECK,
                        encoding.cost(&inputs)?,
                        d.momentum_bits,
                        json!({
                            "auxiliary_rank": encoding.auxiliary_rank,
                            "eigenvectors": encoding.eigenvectors,
                            "angle_bits": encoding.angle_bits,
                            "first_rank": d.first_rank,
                            "offset_output_bits": d.offset_output_bits,
                            "rotation_output_bits": d.rotation_output_bits,
                            "rotation_qrom": qrom(&d.rotation_qrom),
                        }),
                    ))
                }
                BlochRepresentation::Thc => Err(bloch::tensor_hypercontraction_refusal()),
            }
        }
    }
}

/// Run a resolved cost request.
pub(super) fn cost(ctx: &Ctx, request: &Cost) -> Result<CostData> {
    ctx.check_cancelled()?;
    let costed = evaluate(ctx, &request.model)?;
    ctx.check_cancelled()?;
    let physical = costed
        .house
        .as_ref()
        .map(|house| physical(ctx, &request.physical, house))
        .transpose()?;
    Ok(CostData {
        model: costed.model,
        encoding: costed.encoding,
        module: costed.module,
        citations: costed.citations,
        table_check: table_check(costed.table_check),
        notes: costed.notes,
        logical: costed.logical,
        details: costed.details,
        description: costed.description,
        house_cost: costed.house.as_ref().map(house),
        physical,
        physical_omitted: costed.physical_omitted,
        circuit: costed.circuit,
    })
}

/// What the cost verb offers, for the capability document.
#[allow(
    clippy::too_many_lines,
    reason = "one block per model, each ceiling and statement read from its module"
)]
pub(super) fn capabilities() -> Value {
    let (code, device) = (SurfaceCode::default(), Device::default());
    json!({
        "input": "a model's parameters; no integrals and no Hamiltonian file",
        "models": {
            "hubbard": {
                "what": "the periodic L x L Fermi-Hubbard model with spin",
                "parameters": ["side", "hopping", "interaction", "scheme", "precision",
                               "synthesis_fraction", "hwp_ancillas"],
                "schemes": {
                    "plaquette": {"module": "qemicore_resource::hubbard::trotter",
                                  "table_check": trotter::TOTALS_UNVERIFIED},
                    "so_ffft": {"module": "qemicore_resource::hubbard::trotter",
                                "table_check": trotter::SPLIT_TOTALS_UNVERIFIED},
                    "so_ffft_plus": {"module": "qemicore_resource::hubbard::trotter",
                                     "table_check": trotter::SPLIT_TOTALS_UNVERIFIED},
                    "qubitization": {"module": "qemicore_resource::hubbard::qubitization",
                                     "table_check": qubitization::TABLE_CHECK,
                                     "note": qubitization::LEADING_ORDER},
                },
                "min_side": hubbard::MIN_SIDE,
                "max_side": hubbard::MAX_SIDE,
                "default_synthesis_fraction": trotter::DEFAULT_SYNTHESIS_FRACTION,
                "precision_unit": "the hopping",
            },
            "hubbard_block_encoding": {
                "what": "the Hubbard LCU block encoding of an open chain, constructed and \
                         lowered, its gate counts beside the qubitization cost model's",
                "module": "qemicore_resource::hubbard::block_encoding",
                "parameters": ["chain", "hopping", "interaction"],
                "cli": "qemicore cost --construct hubbard --chain <S> --hopping <t> \
                        --interaction <u> [--qasm <out.qasm>]",
                "max_sites": block_encoding::MAX_SITES,
                "result": "data.circuit: registers, structural counts, gate counts and the \
                           lowered circuit as OpenQASM 3; data.logical the Toffolis of one \
                           query; data.details the strings, λ and Eq. (60) λ, rotations, \
                           gates and the cost model's Toffolis and T gates per walk query",
                "table_check": CONSTRUCTION_TABLE_CHECK,
                "note": CONSTRUCTION_NOTE,
                "physical": CONSTRUCTION_NO_PHYSICAL,
            },
            "first_quantized": {
                "what": "all-electron plane-wave first quantization in a cubic cell",
                "module": "qemicore_resource::first_quantized",
                "parameters": ["electrons", "nuclear_charge", "volume", "momentum_bits",
                               "precision", "rotation_bits", "registers"],
                "min_momentum_bits": first_quantized::MIN_MOMENTUM_BITS,
                "max_momentum_bits": first_quantized::MAX_MOMENTUM_BITS,
                "max_register_bits": first_quantized::MAX_REGISTER_BITS,
                "default_rotation_bits": first_quantized::DEFAULT_ROTATION_BITS,
                "registers": "null takes the widths that minimise the Toffoli count",
                "table_check": first_quantized::TABLE_UNVERIFIED,
            },
            "first_quantized_pseudopotential": {
                "what": "plane-wave first quantization with non-local pseudopotentials",
                "module": "qemicore_resource::first_quantized::pseudopotential",
                "parameters": ["electrons", "reciprocal", "bits", "species", "arithmetic",
                               "difference_set", "lambda_local", "lambda_nonlocal",
                               "precision"],
                "inputs_not_computed": ["lambda_local", "lambda_nonlocal"],
                "difference_set": ["defined", "tabulated"],
                "interpolation": ["linear", "quadratic"],
                "default_arithmetic_bits": pseudopotential::DEFAULT_ARITHMETIC_BITS,
                "default_interpolation_points": pseudopotential::DEFAULT_INTERPOLATION_POINTS,
                "default_rotation_bits": pseudopotential::DEFAULT_ROTATION_BITS,
                "max_angular_momentum": pseudopotential::MAX_ANGULAR_MOMENTUM,
                "logical_qubits": false,
                "physical": PSEUDOPOTENTIAL_NO_PHYSICAL,
                "table_check": pseudopotential::TABLE_CHECK,
            },
            "bloch": {
                "what": "second quantization in Bloch orbitals on a k-point mesh",
                "parameters": ["representation", "spin_orbitals", "mesh", "momentum_register",
                               "lambda", "precision", "coefficient_bits", "rotation_bits",
                               "nonzero", "auxiliary_rank", "eigenvectors", "angle_bits"],
                "inputs_not_computed": ["lambda", "nonzero", "auxiliary_rank", "eigenvectors"],
                "representations": {
                    "sparse": {"module": "qemicore_resource::bloch::sparse",
                               "needs": ["nonzero"],
                               "table_check": bloch::sparse::TABLE_CHECK},
                    "sf": {"module": "qemicore_resource::bloch::single_factorization",
                           "needs": ["auxiliary_rank"],
                           "table_check": bloch::single_factorization::TABLE_CHECK},
                    "df": {"module": "qemicore_resource::bloch::double_factorization",
                           "needs": ["auxiliary_rank", "eigenvectors"],
                           "table_check": bloch::double_factorization::TABLE_CHECK},
                    "thc": {"refused": bloch::tensor_hypercontraction_refusal()},
                },
                "default_coefficient_bits": encoding::DEFAULT_COEFFICIENT_BITS,
                "default_rotation_bits": bloch::DEFAULT_ROTATION_BITS,
                "default_angle_bits": bloch::double_factorization::DEFAULT_ANGLE_BITS,
                "max_mesh": bloch::MAX_MESH,
                "max_cell_spin_orbitals": bloch::MAX_CELL_SPIN_ORBITALS,
            },
        },
        "table_check": {
            "field": "data.table_check, on every result",
            "marker": UNVERIFIED_MARKER,
            "status": ["verified", "partly_unverified", "unverified"],
            "meaning": "which rows of its source's tables the module reproduces; a number \
                        from a model that did not reproduce its table is the model's, not the \
                        paper's",
        },
        "physical": {
            "made_from": "the block-encoding cost shape (data.house_cost), by \
                          SurfaceCode::physical and qemicore_resource::factory::estimate: the \
                          two calls a task.prop = resource job makes per encoding",
            "parameters": ["target_failure", "error_rate", "cycle_seconds", "threshold",
                           "prefactor"],
            "default_target_failure": DEFAULT_TARGET_FAILURE,
            "default_error_rate": device.error_rate,
            "default_cycle_seconds": device.cycle_seconds,
            "default_threshold": code.threshold,
            "default_prefactor": code.prefactor,
            "trotter_models": "T gates folded into Toffoli equivalents at four per Toffoli, \
                               as the module's own cost() does",
            "none_for": ["first_quantized_pseudopotential", "hubbard_block_encoding"],
        },
    })
}

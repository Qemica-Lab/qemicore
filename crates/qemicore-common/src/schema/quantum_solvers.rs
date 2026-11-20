//! Quantum solver steps inside classical workflows (**research track**):
//! the records a job writes when a step is handed to the solver
//! seam — the quantum Krylov impurity and active-space solver, bosonic
//! Hamiltonian simulation, Gaussian boson sampling, the grid wavepacket
//! circuit — and the request and result blocks of the plane-wave point-defect
//! job (`task.prop = "qdet"`, `cell.qdet`, `PlaneWaveResult::qdet`).
//!
//! Plain strings and numbers only: this crate sits below `qemicore_embed`,
//! `qemicore_estim` and `qemicore_opt` and cannot name their types. The job
//! layer copies each result back field by field, every error term with its
//! basis, and the solver registry's record of each selection as the one line
//! `qemicore_wannier::solver::Choice::summary` writes.
//!
//! Every block is additive: absent, key and all, from every document that
//! does not ask for it, so no other run id or result moves. **None of these
//! steps is an advantage claim**: each quantum solver runs on a native
//! simulation of its device and is compared with its classical default on
//! the same discretisation.

use serde::{Deserialize, Serialize};

/// One typed error term of a solver step, as the library states it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SolverErrorTerm {
    /// The term's name.
    pub name: String,
    /// The number, when one was obtained.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// Unit of the number.
    pub unit: String,
    /// `"measured"`, `"bound"` or `"heuristic"`.
    pub basis: String,
    /// What was compared, or why there is no number.
    pub detail: String,
}

// ───────────────────────── the point-defect job ─────────────────────────

/// A point defect in a supercell of the job's cell.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct QdetDefectSpec {
    /// `"vacancy"` (the atom is removed) or `"substitution"` (it is
    /// replaced by the element `substituent`).
    pub kind: String,
    /// Atomic number of the substituent; read by a substitution only, and
    /// required there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub substituent: Option<u32>,
    /// Index of the site of the job's cell whose copy in the image at the
    /// origin is the defect.
    pub site: usize,
    /// Repetitions of the job's cell along its three lattice vectors.
    pub supercell: [u32; 3],
    /// Net charge of the supercell in elementary charges, compensated by a
    /// uniform background. Zero when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub charge: Option<i32>,
}

/// Controls of `task.prop = "qdet"` on a plane-wave cell job: quantum defect
/// embedding of one point defect (`qemicore_embed::qdet_pw`). The plane-wave
/// reference reads `cell.plane_wave` (cutoff, bands, tolerances), at Γ only,
/// unpolarised and with fixed occupations; every member here is optional
/// but `defect`, and the resolved values are written back.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CellQdetSpec {
    /// The defect.
    pub defect: QdetDefectSpec,
    /// Radius of the sphere around the defect the localisation factor is
    /// integrated over, Bohr. `3.0` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius_bohr: Option<f64>,
    /// Smallest mean localisation factor of an active group of degenerate
    /// orbitals, in `(0, 1]`. `0.5` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f64>,
    /// The interaction of the screened effective Hamiltonian, solved beside
    /// the bare one: `"bare"` (the bare one only), `"crpa"` (static
    /// constrained RPA, the default) or `"rpa"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screening: Option<String>,
    /// Lowest states of the `S_z = 0` sector reported. `4` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub states: Option<usize>,
    /// Who solves the effective Hamiltonians: `"auto"` (the default — no
    /// crossover verdict is held at this step, so the classical default
    /// runs), `"classical"` (exact diagonalisation) or `"quantum"` (the
    /// quantum Krylov solver on the statevector simulator, falling back to
    /// exact diagonalisation when it refuses; research).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solver: Option<String>,
    /// The double counting subtracted from the Kohn–Sham Hamiltonian of the
    /// screened effective Hamiltonian: `"hartree_fock"` (Hartree and
    /// exchange of the effective interaction on the active density; what
    /// runs when the member is absent) or `"exact_g0w0"` (the exact double
    /// counting at the G₀W₀ level, the self-energy a closed-form RPA pole
    /// sum over the computed bands, made static at the quasiparticle
    /// energies). The exact form needs `screening = "crpa"`. The bare
    /// effective Hamiltonian keeps the Hartree–Fock form. Written into the
    /// canonical document only when it names `"exact_g0w0"`, so a job that
    /// names none keeps its identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub double_counting: Option<String>,
    /// The `G = 0` term of the screened interaction: `"bare"` (the Madelung
    /// constant of the supercell, unscreened; what runs when the member is
    /// absent) or `"screened"` (the Madelung constant of the kernel
    /// `4π/(q·ε·q)`, `ε` the static macroscopic dielectric tensor of the
    /// screening transitions). `"screened"` needs a screened interaction
    /// (`screening = "crpa"` or `"rpa"`). Written into the canonical
    /// document only when it names `"screened"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head: Option<String>,
    /// Sectors of nonzero spin projection solved beside `S_z = 0` for both
    /// effective Hamiltonians: with `k` here, `S_z = 1, …, k` — the
    /// triplets and higher alone. At most the number of active electron
    /// pairs and of empty active orbitals, which the run finds. Zero when
    /// absent; written into the canonical document only when not zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin_flips: Option<usize>,
}

/// One state of a defect's effective Hamiltonian.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct QdetState {
    /// Eigenvalue of the effective Hamiltonian, Hartree (its constant is
    /// zero: only differences mean anything).
    pub energy_ha: f64,
    /// Vertical excitation energy above the lowest state, Hartree.
    pub excitation_ha: f64,
    /// The same, eV.
    pub excitation_ev: f64,
    /// `⟨S²⟩`.
    pub spin_squared: f64,
    /// `2S + 1`, when `⟨S²⟩` is an eigenvalue within the library's
    /// tolerance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multiplicity: Option<u32>,
}

/// An effective Hamiltonian of the defect and its lowest states.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct QdetSolved {
    /// `"bare"`, `"crpa"` or `"rpa"`.
    pub screening: String,
    /// The solver that found the states, as `name (module, kind)`.
    pub solver: String,
    /// The lowest states, ascending.
    pub states: Vec<QdetState>,
    /// The error terms that solver stated for them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub solver_errors: Vec<SolverErrorTerm>,
    /// `"exact_g0w0"` when the one-body term carries the exact double
    /// counting (`cell.qdet.double_counting`). Additive: absent, key and
    /// all, with the Hartree–Fock double counting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub double_counting: Option<String>,
    /// What the exact double counting was made of, when it was applied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exact: Option<QdetExactDoubleCounting>,
    /// The sectors of nonzero spin projection, `S_z = 1` first, when
    /// `cell.qdet.spin_flips` asked for them. Additive.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spin_sectors: Vec<QdetSpinSector>,
}

/// The G₀W₀ quasiparticle energy of one active orbital and its parts,
/// Hartree ([`QdetExactDoubleCounting::quasiparticles`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct QdetQuasiparticle {
    /// Index of the orbital among the Kohn–Sham orbitals kept.
    pub orbital: usize,
    /// Its Kohn–Sham level.
    pub reference_ha: f64,
    /// `⟨p|Σ_x|p⟩`, the bare exchange of every occupied orbital.
    pub exchange_ha: f64,
    /// `⟨p|v_xc|p⟩` of the ground state.
    pub potential_ha: f64,
    /// `Σ_c,pp(E)` at the quasiparticle energy.
    pub correlation_ha: f64,
    /// The quasiparticle energy `E`.
    pub energy_ha: f64,
    /// The quasiparticle weight `Z = 1/(1 − Σ_c′(E))`, in `(0, 1]`.
    pub weight: f64,
}

/// What the exact double counting at the G₀W₀ level was made of, over the
/// active orbitals ([`QdetSolved::exact`]). The self-energy is a
/// closed-form sum over the poles of the random-phase approximation of the
/// computed bands, not a contour deformation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct QdetExactDoubleCounting {
    /// The quasiparticle energies the correlation self-energy was evaluated
    /// at, one per active orbital.
    pub quasiparticles: Vec<QdetQuasiparticle>,
    /// The smallest quasiparticle weight `Z` among them.
    pub smallest_weight: f64,
    /// Smallest distance of a quasiparticle energy from a pole of the
    /// environment's self-energy that carries weight on that orbital,
    /// Hartree; absent when the environment is empty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pole_distance_ha: Option<f64>,
    /// The lowest excitation energy of the reference's direct RPA, Hartree.
    pub lowest_excitation_ha: f64,
    /// Transitions of that RPA.
    pub transitions: usize,
    /// Largest element of the difference between this one-body term and the
    /// one the Hartree–Fock double counting gives for the same interaction,
    /// Hartree.
    pub hartree_fock_difference_ha: f64,
    /// `⟨p|v_xc|q⟩` of the ground state over the active orbitals, Hartree.
    pub potential_ha: Vec<Vec<f64>>,
    /// The Hartree term of the effective interaction on the active density.
    pub hartree_ha: Vec<Vec<f64>>,
    /// `ΔΣ_x`: bare exchange with the occupied orbitals outside the active
    /// space.
    pub exchange_ha: Vec<Vec<f64>>,
    /// `ΔΣ_c`: the static correlation self-energy of the environment's
    /// Green's function.
    pub correlation_ha: Vec<Vec<f64>>,
}

/// The lowest states of an effective Hamiltonian in one sector of nonzero
/// spin projection ([`QdetSolved::spin_sectors`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct QdetSpinSector {
    /// α electrons.
    pub alpha: usize,
    /// β electrons; `S_z = (alpha − beta)/2`.
    pub beta: usize,
    /// The solver that found the states, as `name (module, kind)`.
    pub solver: String,
    /// The lowest states, ascending, each with its `⟨S²⟩`; the excitation
    /// energies are measured from the lowest state of the `S_z = 0` sector.
    pub states: Vec<QdetState>,
    /// The error terms that solver stated for them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub solver_errors: Vec<SolverErrorTerm>,
}

/// The long-wavelength limit of the screening, when the head of the
/// screened interaction was screened (`cell.qdet.head = "screened"`,
/// [`PlaneWaveQdet::head`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct QdetScreenedHead {
    /// The static macroscopic dielectric tensor of the screening
    /// transitions, local fields included, Cartesian.
    pub tensor: [[f64; 3]; 3],
    /// The same without local fields.
    pub without_local_fields: [[f64; 3]; 3],
    /// Eigenvalues of `tensor`, ascending.
    pub principal: [f64; 3],
    /// `ξ`, the Madelung constant of the supercell, Hartree: the `G = 0`
    /// term of the bare interaction.
    pub xi_ha: f64,
    /// `ξ_ε`, the Madelung constant of the kernel `4π/(q·ε·q)` on the
    /// supercell, Hartree: the `G = 0` term of the screened interaction.
    pub xi_screened_ha: f64,
    /// The dielectric cutoff of the local fields, Hartree.
    pub cutoff_ha: f64,
    /// Transitions that entered the tensor.
    pub transitions: usize,
}

/// What the point-defect job computed (`PlaneWaveResult::qdet`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveQdet {
    /// `"research"`.
    pub track: String,
    /// The engine call, `qemicore_embed::qdet_pw::run`.
    pub library: String,
    /// `"vacancy"` or `"substitution"`.
    pub kind: String,
    /// Atomic number of the substituent, for a substitution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub substituent: Option<u32>,
    /// Atomic number of the host atom at the site.
    pub host: u32,
    /// The site of the job's cell.
    pub site: usize,
    /// Repetitions of the job's cell.
    pub supercell: [u32; 3],
    /// Atoms in the supercell.
    pub atoms: usize,
    /// Net charge of the supercell.
    pub charge: f64,
    /// Cartesian centre of the defect, Bohr.
    pub centre_bohr: [f64; 3],
    /// Total energy of the supercell's Γ-only ground state, Hartree.
    pub total_energy_ha: f64,
    /// Kohn–Sham levels at Γ of every real orbital kept, Hartree.
    pub levels_ha: Vec<f64>,
    /// Doubly occupied orbitals.
    pub occupied: usize,
    /// The localisation factor `L_V` of every orbital kept.
    pub localisation: Vec<f64>,
    /// `1/∫|f|⁴` of every orbital kept, as a fraction of the cell volume.
    pub participation: Vec<f64>,
    /// The degenerate groups, as `[start, end)` orbital ranges.
    pub groups: Vec<[usize; 2]>,
    /// The active orbitals, ascending.
    pub active: Vec<usize>,
    /// Electrons in the active space.
    pub active_electrons: usize,
    /// Radius of the localisation sphere, Bohr.
    pub radius_bohr: f64,
    /// The localisation threshold.
    pub threshold: f64,
    /// The bare effective Hamiltonian's states.
    pub bare: QdetSolved,
    /// The screened one's, when screening was asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screened: Option<QdetSolved>,
    /// The long-wavelength limit of the screening, when the job screened
    /// the head (`cell.qdet.head = "screened"`). Additive: absent, key and
    /// all, from every other job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head: Option<QdetScreenedHead>,
    /// Occupied-to-empty transitions that screened.
    pub screening_transitions: usize,
    /// The solver registry's record of each selection, bare first
    /// (`qemicore_wannier::solver::Choice::summary`).
    pub choices: Vec<String>,
    /// The pipeline's typed terms.
    pub errors: Vec<SolverErrorTerm>,
}

// ───────────────────── quantum vibrations and dynamics ─────────────────────

/// The anharmonic fundamentals by bosonic Hamiltonian simulation beside VCI
/// in the same truncated space (`engine.anharmonic.quantum = true`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct AnharmonicQuantumInfo {
    /// `"research"`.
    pub track: String,
    /// The registry's record of the selection.
    pub choice: String,
    /// The verdict `qemicore_opt::anharmonic::quantum::vibrational::verdict`
    /// gives the problem on its own: classical whenever VCI holds the
    /// truncated space.
    pub library_verdict: String,
    /// The solver that produced [`Self::fundamentals`].
    pub solver: String,
    /// Levels kept in every mode: the job's `levels`.
    pub levels: usize,
    /// The vibrational ground-state energy, cm⁻¹, zero-point included.
    pub ground: f64,
    /// The fundamental of each mode above the ground state, cm⁻¹.
    pub fundamentals: Vec<f64>,
    /// The classical default's (VCI in the full truncated space)
    /// fundamentals, cm⁻¹.
    pub vci_fundamentals: Vec<f64>,
    /// Its ground-state energy, cm⁻¹.
    pub vci_ground: f64,
    /// Qubits of the encoding the solver ran; absent when VCI ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qubits: Option<usize>,
    /// Non-identity Pauli strings of the encoded operator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pauli_terms: Option<usize>,
    /// Largest probability outside the code space at the end of a series.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leakage: Option<f64>,
    /// The solver's own error terms.
    pub errors: Vec<SolverErrorTerm>,
    /// The fault-tolerant cost of the same operator
    /// (`qemicore_resource::bosonic::run`, binary encoding).
    pub resource: BosonicSimulationCost,
}

/// Commutator-scaling steps and the Clifford+T count of simulating a
/// vibrational Hamiltonian (`qemicore_resource::bosonic::run`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BosonicSimulationCost {
    /// The encoding costed.
    pub encoding: String,
    /// Logical qubits.
    pub qubits: usize,
    /// Non-identity Pauli strings.
    pub terms: usize,
    /// `Σ|c_P|` over them, cm⁻¹.
    pub one_norm: f64,
    /// The spectral resolution the evolution time is for, cm⁻¹.
    pub resolution: f64,
    /// Evolution time `2π/Δν`, cm (phases `E·t` with `E` in cm⁻¹).
    pub time: f64,
    /// Operator-norm Trotter error the steps guarantee.
    pub trotter_error: f64,
    /// Total rotation-synthesis error allowed.
    pub synthesis_error: f64,
    /// Product-formula order.
    pub order: u32,
    /// Trotter steps by the commutator bound.
    pub steps: u64,
    /// Pauli rotations of the whole evolution.
    pub rotations: u64,
    /// T gates per synthesised rotation.
    pub t_per_rotation: f64,
    /// T gates of the whole evolution.
    pub t_count: u64,
    /// The formulas and what they omit, in the library's words.
    pub model: String,
}

/// A nuclear wavepacket along one normal mode of the anharmonic force field
/// (`engine.anharmonic.wavepacket`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AnharmonicWavepacketSpec {
    /// The mode, zero-based in the order of the harmonic wavenumbers.
    pub mode: usize,
    /// Qubits of the grid: `2^qubits` points. `7` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qubits: Option<usize>,
    /// The grid spans `[−extent, extent)` in the dimensionless normal
    /// coordinate. `7.0` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extent: Option<f64>,
    /// Centre of the initial Gaussian packet (the harmonic ground state
    /// displaced), dimensionless. `1.0` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub displacement: Option<f64>,
    /// Propagation steps. `40` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<u32>,
    /// Time step, cm (phases `E·t` with `E` in cm⁻¹). A fortieth of the
    /// mode's harmonic period when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_step: Option<f64>,
    /// Propagate with the first-quantized grid circuit on the statevector
    /// simulator (research) instead of the FFT split-operator. Written only
    /// when true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantum: Option<bool>,
}

/// The propagated packet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct WavepacketInfo {
    /// `"research"` with the grid circuit, `"classical"` otherwise.
    pub track: String,
    /// The registry's record of the selection.
    pub choice: String,
    /// The solver that propagated it.
    pub solver: String,
    /// The mode.
    pub mode: usize,
    /// Its harmonic wavenumber, cm⁻¹.
    pub harmonic: f64,
    /// Grid qubits.
    pub qubits: usize,
    /// First grid point, dimensionless.
    pub start: f64,
    /// Grid spacing, dimensionless.
    pub spacing: f64,
    /// The mass of the coordinate, `1/ω` (energies cm⁻¹, times cm).
    pub mass: f64,
    /// Time step, cm.
    pub time_step: f64,
    /// Steps.
    pub steps: u32,
    /// Centre of the initial packet.
    pub displacement: f64,
    /// `|⟨ψ(0)|ψ(kδ)⟩|` for `k = 0 … steps`.
    pub autocorrelation: Vec<f64>,
    /// `⟨q⟩` of the final packet.
    pub final_position: f64,
    /// Norm of the final packet.
    pub final_norm: f64,
    /// Pauli rotations per step of the circuit; absent classically.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotations_per_step: Option<u64>,
    /// Largest `|ψ_solver − ψ_split-operator|` of the final packet, when the
    /// grid circuit ran: the two are the same discretised propagator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub classical_deviation: Option<f64>,
    /// The solver's own error terms.
    pub errors: Vec<SolverErrorTerm>,
}

/// Sampling controls of the vibronic workflow's boson sampler
/// (`vibronic.quantum = true`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct VibronicSamplingSpec {
    /// Samples drawn. `4096` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub samples: Option<u64>,
    /// Histogram bin width, cm⁻¹. `100` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bin_width: Option<f64>,
    /// Seed of the sampler's stream. `0` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
}

/// The photonic device's resource figures
/// (`qemicore_resource::bosonic::photonic`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhotonicCost {
    /// Optical modes: one per vibrational mode.
    pub modes: usize,
    /// Squeezing per mode, dB of quadrature variance.
    pub squeezing_db: Vec<f64>,
    /// The largest of them.
    pub max_squeezing_db: f64,
    /// Coherent amplitude of each input before its squeezer.
    pub input_displacement: Vec<f64>,
    /// Mean photons at the detectors per shot.
    pub mean_photons: f64,
    /// Samples for the histogram guarantee the sampler's own bound states.
    pub samples: u64,
    /// The formulas and what they omit, in the library's words.
    pub model: String,
}

/// A Franck–Condon profile by Gaussian boson sampling, beside the exact one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct VibronicQuantum {
    /// `"research"`.
    pub track: String,
    /// The registry's record of the selection.
    pub choice: String,
    /// The library's own verdict on the problem.
    pub library_verdict: String,
    /// The solver that produced [`Self::histogram`].
    pub solver: String,
    /// Samples drawn; absent when the exact profile ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub samples: Option<u64>,
    /// The sampler's seed.
    pub seed: u64,
    /// Bin width, cm⁻¹; bin `b` holds `[b·w, (b+1)·w)` above the 0–0 line.
    pub bin_width: f64,
    /// The binned profile of the solver.
    pub histogram: Vec<f64>,
    /// The exact profile binned the same way (`ExactFranckCondon`).
    pub exact_histogram: Vec<f64>,
    /// Intensity beyond the listed states.
    pub overflow: f64,
    /// Largest `|histogram − exact_histogram|` over the bins.
    pub largest_bin_deviation: f64,
    /// The photonic device's figures; absent when the exact profile ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub photonic: Option<PhotonicCost>,
    /// The solver's own error terms.
    pub errors: Vec<SolverErrorTerm>,
}

// ─────────────────────────── finite-temperature DMFT ───────────────────────────

/// The physical temperature of a DMFT job (`model.dmft.temperature`): one of
/// the two members.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ModelTemperatureSpec {
    /// Kelvin; only for a model in Hartree (a tight-binding document).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kelvin: Option<f64>,
    /// The inverse temperature `β = 1/T`, in inverse units of the model's
    /// energies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beta: Option<f64>,
}

/// The temperature a finite-temperature DMFT loop ran at.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ModelDmftTemperature {
    /// `β`, inverse model units: the grid's and the impurity's.
    pub beta: f64,
    /// `T = 1/β`, model units.
    pub temperature: f64,
    /// Kelvin, when the job gave them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kelvin: Option<f64>,
    /// The engine call, `qemicore_embed::dmft::run_thermal`.
    pub library: String,
}

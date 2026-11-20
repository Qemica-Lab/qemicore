//! Quantum defect embedding: the many-body states of a point defect from an
//! active space of defect-localised orbitals, with the rest of the system
//! acting through a mean field and through screening (Ma, Sheng, Govoni and
//! Galli).
//!
//! # What is taken
//!
//! A [`Reference`]: a closed-shell **Hartree–Fock** determinant of a
//! supercell or cluster holding the defect, with its Hamiltonian as dense
//! arrays, and the position of every atom. The orbitals must be the
//! canonical ones of the Hartree–Fock operator of that Hamiltonian; that is
//! measured, and a determinant that is not — a Kohn–Sham one — is refused by
//! name, because its double counting needs the exchange–correlation
//! potential, which this module does not have.
//!
//! # The active space
//!
//! Orbital `a` has the weight `w_a = Σ_{μ ∈ sphere} |(S^½ C)_μa|²` inside a
//! sphere around the defect: its Löwdin population on the atoms within
//! [`Selection::radius`] of [`Selection::centre`]. Orbitals with
//! `w_a ≥` [`Selection::threshold`] are active. Every weight is returned, and
//! the largest weight left out is an error term.
//!
//! # The effective Hamiltonian
//!
//! With `F` the Fock matrix in the reference's orbitals, `D_A` the density of
//! the active occupied orbitals and `W` the effective interaction among
//! active orbitals,
//!
//! ```text
//! H_eff = Σ_pq t_pq a†_pσ a_qσ + ½ Σ W_pqrs a†_pσ a†_rτ a_sτ a_qσ ,
//! t_pq  = F_pq − Σ_{k ∈ occ, active} [2 W_pqkk − W_pkqk] .
//! ```
//!
//! The second line is the **double counting** correction: `F` already holds
//! the mean field of the active electrons, and what is subtracted is exactly
//! the mean field `H_eff` will generate for them. It is defined by, and
//! tested for, one property — the Hartree–Fock determinant of `H_eff` is the
//! reference's, with the reference's orbital energies — which is the
//! Hartree–Fock-level statement of the exact double counting of Sheng,
//! Vorwerk, Govoni and Galli, in the static limit.
//!
//! [`run_with_options`] can replace it, for the constrained interaction, by
//! that exact double counting itself ([`DoubleCounting::ExactG0W0`],
//! [`crate::qdet_dc`]): `t = F − V_xc − W ρ^A + ΔΣ_xc`, with `V_xc = −K` of
//! the Hartree–Fock reference and `ΔΣ_xc` the G₀W₀ self-energy of the
//! environment's Green's function with the fully screened interaction, in
//! closed form over the reference's RPA excitations and evaluated at the
//! quasiparticle energies of the active orbitals. With every orbital active
//! the two coincide; otherwise their difference is a measured term of the
//! result. The default is the Hartree–Fock form, bit for bit.
//!
//! * [`Screening::Bare`]: `W = (pq|rs)`. Then `t = h + G[D_core]` and `H_eff`
//!   is the frozen-core active-space Hamiltonian, built by
//!   `qemicore_corr::active::hamiltonian`; nothing is approximated but the
//!   truncation to the active space, and its ground-state energy plus the
//!   core energy and the nuclear repulsion is a variational total energy.
//!   This is always computed.
//! * [`Screening::Crpa`]: the static constrained random-phase interaction.
//!   With `R` the occupied-to-virtual transitions `i → a` that are **not**
//!   internal to the active space, `L_{t,pq} = (ia|pq)` and
//!   `M_{tt′} = δ_tt′ (ε_a − ε_i)/4 + (ia|jb)`,
//!
//!   ```text
//!   W_pqrs = (pq|rs) − Σ_{tt′ ∈ R} L_{t,pq} [M⁻¹]_{tt′} L_{t′,rs} ,
//!   ```
//!
//!   which is `W = v + v P_r W` with the independent-particle polarisation
//!   `P_r` of those transitions, solved in closed form; `M` is positive
//!   definite for a gapped reference and is factorised by Cholesky. The
//!   construction is the one `qemicore_wannier::crpa` makes in plane waves —
//!   total polarisation minus the target's own — here over dense integrals
//!   in the orbital basis, where it needs no band to be isolated. A
//!   reference without a gap between a screening pair is refused.
//! * [`Screening::Rpa`]: every transition screens, the active ones too. It
//!   counts the active space's own screening twice and is here as the limit
//!   the constrained interaction is compared with: on every diagonal element
//!   `W_RPA ≤ W_cRPA ≤ W_bare`, a consequence of the formula that is tested.
//!
//! For a screened interaction only energy *differences* between states of
//! `H_eff` mean anything; its `core_energy` is zero.
//!
//! # The states
//!
//! `H_eff` is handed to a [`Solver`] in the `S_z = 0` sector of the active
//! electrons, and its lowest states are returned with `⟨S²⟩`, a multiplicity
//! where `⟨S²⟩` is within `1e-6` of `S(S + 1)`, and the vertical excitation
//! energy from the lowest. [`run`] uses the classical default, exact
//! diagonalisation ([`qemicore_wannier::active_ed`]), which diagonalises the
//! sector densely; [`run_with`] takes any solver, and each [`Solved`] records
//! which one answered and the error terms it stated.
//!
//! [`Options::spin_flips`] adds the sectors of nonzero spin projection:
//! with `k` flips, `S_z = k` — `k` more α than pairs and `k` fewer β — for
//! `k = 1, …`. A sector of `S_z = k` holds only states of spin `S ≥ k`, so
//! the first is the triplets (and higher) alone, in a smaller space than the
//! `S_z = 0` sector they also appear in, and deeper into their spectrum for
//! the same number of states. Their energies are those of the same
//! multiplets in the `S_z = 0` sector (tested), their excitation energies
//! are measured from its lowest state, and the `S_z = 0` results are
//! unchanged to the bit.
//!
//! # What is not here
//!
//! Kohn–Sham references and periodic supercells from the plane-wave engine:
//! those are the point-defect pipeline of [`crate::qdet_pw`], which shares
//! this module's screening, labelling and solver hand-off (here the defect is
//! whatever cluster or supercell the dense reference describes).
//! Frequency-dependent screening; charged defects and finite-size
//! corrections; open-shell references — the sectors of nonzero spin
//! projection are those of a closed-shell reference's active space, so a
//! defect whose ground state is a triplet is reached only from a
//! closed-shell determinant of the same cell, not from its own
//! spin-polarised one.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_corr::active::{self, ActiveHamiltonian, ActiveSpace};
use qemicore_corr::ao2mo;
use qemicore_corr::casci::{self, Sector};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::workspace::Reservation;
use qemicore_wannier::active_ed::ExactDiagonalisation;
use qemicore_wannier::solver::{
    Identity, Particles, Problem, Request, Solution, Solver, Temperature,
};

use crate::Reference;
use crate::lattice::{Basis, ErrorTerm};
use crate::linear::{self, congruence, mebibytes};
use crate::pipeline::QuantumRegion;
use crate::qdet_dc::{self, Input};
pub use crate::qdet_dc::{
    DoubleCounting, ExactDoubleCounting, QP_MAX_BISECTIONS, QP_MAX_INTERVALS, QP_TOLERANCE,
    QP_WEIGHT, Quasiparticle, RESIDUE_FLOOR,
};
use crate::solve;

/// Most basis functions: the transformed integrals are a dense fourth-rank
/// array.
pub const MAX_BASIS_FUNCTIONS: usize = 64;

/// Most transitions that may screen.
pub const MAX_TRANSITIONS: usize = 2048;

/// Largest off-diagonal element of the Fock matrix in the reference's
/// orbitals, and largest disagreement of a density with its own Fock matrix,
/// that still counts as a canonical Hartree–Fock determinant.
pub const CANONICAL_TOLERANCE: f64 = 1e-6;

/// Largest `|⟨S²⟩ − S(S + 1)|` at which a state is given a multiplicity.
pub const SPIN_TOLERANCE: f64 = 1e-6;

/// Where the defect is, and what counts as belonging to it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Selection {
    /// Centre of the sphere, in the units of the atom positions.
    pub centre: [f64; 3],
    /// Radius of the sphere; an atom at exactly this distance is inside.
    pub radius: f64,
    /// Smallest weight inside the sphere at which an orbital is active.
    pub threshold: f64,
}

/// The interaction among active electrons.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Screening {
    /// The bare Coulomb integrals.
    Bare,
    /// Static constrained RPA: screened by every transition not internal to
    /// the active space.
    Crpa,
    /// Static RPA: screened by every transition. A limit for comparison.
    Rpa,
}

/// Settings of a defect-embedding calculation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// The defect's sphere and weight threshold.
    pub selection: Selection,
    /// The interaction of the effective Hamiltonian whose states are
    /// returned beside the bare ones.
    pub screening: Screening,
    /// Lowest states returned, at most the sector's dimension.
    pub states: usize,
}

/// Choices beyond [`Settings`], each of whose defaults reproduces
/// [`run_with`] bit for bit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// The double counting of the screened effective Hamiltonian. The bare
    /// one is the frozen-core Hamiltonian whatever is chosen here.
    pub double_counting: DoubleCounting,
    /// Sectors of nonzero spin projection solved beside `S_z = 0`: with `k`
    /// here, `S_z = 1, …, k`. At most the number of active electron pairs
    /// and of empty active orbitals.
    pub spin_flips: usize,
}

// Written out so the card can bind each default to a literal.
#[allow(clippy::derivable_impls)]
impl Default for Options {
    fn default() -> Self {
        Self {
            double_counting: DoubleCounting::HartreeFock,
            spin_flips: 0, // the S_z = 0 sector alone
        }
    }
}

/// The lowest states of an effective Hamiltonian in one sector of nonzero
/// spin projection `S_z = (alpha − beta)/2`.
#[derive(Debug, Clone)]
pub struct SpinSector {
    /// α electrons.
    pub alpha: usize,
    /// β electrons.
    pub beta: usize,
    /// The lowest states, ascending; `excitation` is measured from the
    /// lowest state of the `S_z = 0` sector.
    pub states: Vec<State>,
    /// The solver that found them.
    pub solver: Identity,
    /// The error terms that solver stated for them.
    pub solver_errors: Vec<ErrorTerm>,
}

/// One many-body state of the defect.
#[derive(Debug, Clone, PartialEq)]
pub struct State {
    /// Eigenvalue of the effective Hamiltonian's one- and two-body terms.
    pub energy: f64,
    /// Energy above the lowest state: the vertical excitation energy.
    pub excitation: f64,
    /// `⟨S²⟩`.
    pub spin_squared: f64,
    /// `2S + 1`, when `⟨S²⟩` is an eigenvalue within [`SPIN_TOLERANCE`].
    pub multiplicity: Option<u32>,
}

/// An effective Hamiltonian and its lowest states.
#[derive(Debug, Clone)]
pub struct Solved {
    /// The interaction used.
    pub screening: Screening,
    /// The effective Hamiltonian over the active orbitals.
    pub hamiltonian: ActiveHamiltonian,
    /// The lowest states, ascending.
    pub states: Vec<State>,
    /// The solver that found them.
    pub solver: Identity,
    /// The error terms that solver stated for them.
    pub solver_errors: Vec<ErrorTerm>,
    /// The double counting of the one-body term.
    pub double_counting: DoubleCounting,
    /// What the exact double counting was made of, when it was applied.
    pub exact: Option<ExactDoubleCounting>,
    /// The sectors of nonzero spin projection, `S_z = 1` first, when
    /// [`Options::spin_flips`] asked for them.
    pub spin_sectors: Vec<SpinSector>,
}

/// What a defect-embedding calculation produced.
#[derive(Debug, Clone)]
pub struct QdetResult {
    /// The weight of every orbital of the reference inside the sphere.
    pub weights: Vec<f64>,
    /// The active orbitals, ascending.
    pub active: Vec<usize>,
    /// The doubly occupied orbitals outside the active space, ascending.
    pub core: Vec<usize>,
    /// Electrons in the active space.
    pub electrons: usize,
    /// The reference's orbital energies.
    pub orbital_energies: Vec<f64>,
    /// The bare effective Hamiltonian and its states.
    pub bare: Solved,
    /// The screened one, when screening was asked for.
    pub screened: Option<Solved>,
    /// Transitions that screened.
    pub screening_transitions: usize,
    /// The chosen effective Hamiltonian as the quantum stack consumes it.
    /// For the bare interaction its ground-state energy plus `core_energy`
    /// and `classical_energy` is a total energy; for a screened one only
    /// differences between its states mean anything.
    pub region: QuantumRegion,
    /// The typed terms: the weight left out of the active space, the size of
    /// the screening, and the terms that have no number.
    pub errors: Vec<ErrorTerm>,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn numeric(message: String) -> QError {
    QError::Numeric {
        operation: "embed/qdet".into(),
        message,
    }
}

/// Storage a calculation is admitted for, in bytes: three `nbf⁴` arrays (the
/// transformed integrals and the transformation's intermediates), sixteen
/// `nbf²` matrices and, for a screened interaction, the transition matrix of
/// `occupied · (nbf − occupied)` rows. Rounded up to a mebibyte.
///
/// # Errors
/// [`QError::InvalidInput`] if the count overflows.
pub fn workspace_bytes(nbf: usize, occupied: usize) -> Result<u64> {
    let count = || -> Option<u128> {
        let square = linear::squares(1, nbf)?;
        let transitions = (occupied as u128).checked_mul(nbf.saturating_sub(occupied) as u128)?;
        square
            .checked_mul(square)?
            .checked_mul(3)?
            .checked_add(square.checked_mul(16)?)?
            .checked_add(transitions.checked_mul(transitions)?.checked_mul(2)?)
    };
    mebibytes(count())
}

/// The lower Cholesky factor of a symmetric positive-definite matrix, flat
/// `n²`; `None` when a pivot is not positive.
fn cholesky(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut acc = a[i * n + j];
            for k in 0..j {
                acc -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !(acc.is_finite() && acc > 0.0) {
                    return None;
                }
                l[i * n + i] = acc.sqrt();
            } else {
                l[i * n + j] = acc / l[j * n + j];
            }
        }
    }
    Some(l)
}

/// `y` with `l y = b`.
fn forward(l: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut acc = b[i];
        for k in 0..i {
            acc -= l[i * n + k] * y[k];
        }
        y[i] = acc / l[i * n + i];
    }
    y
}

/// The statically screened interaction among the active orbitals, flat `m⁴`,
/// and the number of transitions that screened.
fn screened(
    ctx: &Ctx,
    mo: &[f64],
    nmo: usize,
    occupied: usize,
    energies: &[f64],
    chosen: &[usize],
    constrained: bool,
) -> Result<(Vec<f64>, usize)> {
    let m = chosen.len();
    let g = |p: usize, q: usize, r: usize, s: usize| mo[((p * nmo + q) * nmo + r) * nmo + s];
    let transitions = screening_transitions(occupied, nmo, chosen, constrained);
    let mut bare = vec![0.0; m * m * m * m];
    for (p, &cp) in chosen.iter().enumerate() {
        for (q, &cq) in chosen.iter().enumerate() {
            for (r, &cr) in chosen.iter().enumerate() {
                for (s, &cs) in chosen.iter().enumerate() {
                    bare[((p * m + q) * m + r) * m + s] = g(cp, cq, cr, cs);
                }
            }
        }
    }
    let count = transitions.len();
    let out = screen(
        ctx,
        &transitions,
        energies,
        chosen,
        bare,
        |row, col| {
            let ((i, a), (j, b)) = (transitions[row], transitions[col]);
            g(i, a, j, b)
        },
        |t, cp, cq| {
            let (i, a) = transitions[t];
            g(i, a, cp, cq)
        },
    )?;
    Ok((out, count))
}

/// The occupied-to-virtual transitions `i → a` over orbitals `0..nmo` with
/// `occupied` of them filled, in row order; for a constrained interaction,
/// without those internal to `chosen`.
pub(crate) fn screening_transitions(
    occupied: usize,
    nmo: usize,
    chosen: &[usize],
    constrained: bool,
) -> Vec<(usize, usize)> {
    let mut transitions = Vec::new();
    for i in 0..occupied {
        for a in occupied..nmo {
            if constrained && chosen.contains(&i) && chosen.contains(&a) {
                continue;
            }
            transitions.push((i, a));
        }
    }
    transitions
}

/// `W = v − Lᵀ M⁻¹ L` over `transitions`, flat `m⁴` over `chosen`, from the
/// bare elements among `chosen`, `kernel(t, t′) = (ia|jb)` and
/// `coupling(t, p, q) = (ia|pq)` with `p`, `q` orbital indices (not
/// positions in `chosen`). Shared by the dense-integral reference of
/// [`run_with`] and the plane-wave one of [`crate::qdet_pw`].
///
/// # Errors
/// [`QError::Unsupported`] above [`MAX_TRANSITIONS`] and for a transition
/// without a gap; [`QError::Numeric`] when the screening matrix is not
/// positive definite; [`QError::Cancelled`].
pub(crate) fn screen(
    ctx: &Ctx,
    transitions: &[(usize, usize)],
    energies: &[f64],
    chosen: &[usize],
    bare: Vec<f64>,
    kernel: impl Fn(usize, usize) -> f64,
    coupling: impl Fn(usize, usize, usize) -> f64,
) -> Result<Vec<f64>> {
    let m = chosen.len();
    let count = transitions.len();
    if count > MAX_TRANSITIONS {
        return Err(QError::Unsupported {
            what: format!(
                "a screened interaction from {count} transitions; the ceiling is \
                 {MAX_TRANSITIONS}"
            ),
            hint: Some("use a smaller reference, or the bare interaction".into()),
        });
    }
    if count == 0 {
        return Ok(bare);
    }
    let mut matrix = vec![0.0; count * count];
    for (row, &(i, a)) in transitions.iter().enumerate() {
        let gap = energies[a] - energies[i];
        if gap <= 0.0 || gap.is_nan() {
            return Err(QError::Unsupported {
                what: format!(
                    "static screening by the transition {i} -> {a}, whose orbital energies \
                     differ by {gap:.3e}: the reference has no gap there"
                ),
                hint: Some("a metallic reference needs a finite-frequency treatment".into()),
            });
        }
        for col in 0..count {
            matrix[row * count + col] = kernel(row, col);
        }
        matrix[row * count + row] += 0.25 * gap;
    }
    let factor = cholesky(&matrix, count).ok_or_else(|| {
        numeric(
            "the screening matrix is not positive definite: the integrals are not a \
                 Coulomb kernel"
                .into(),
        )
    })?;
    // y_{t,pq} = (L⁻¹ ·)_{t,pq}, so that the correction is yᵀy.
    let pairs = m * m;
    let mut half = vec![0.0; count * pairs];
    for (p, &cp) in chosen.iter().enumerate() {
        ctx.check_cancelled()?;
        for (q, &cq) in chosen.iter().enumerate() {
            let column: Vec<f64> = (0..count).map(|t| coupling(t, cp, cq)).collect();
            let solved = forward(&factor, count, &column);
            for (t, value) in solved.iter().enumerate() {
                half[t * pairs + p * m + q] = *value;
            }
        }
    }
    let mut out = bare;
    for pq in 0..pairs {
        for rs in 0..pairs {
            let mut acc = 0.0;
            for t in 0..count {
                acc += half[t * pairs + pq] * half[t * pairs + rs];
            }
            out[pq * pairs + rs] -= acc;
        }
    }
    Ok(out)
}

/// The problem of the lowest `wanted` states of an effective Hamiltonian in
/// the `S_z = 0` sector of `pairs` electron pairs.
pub(crate) fn sector_problem(
    hamiltonian: &ActiveHamiltonian,
    pairs: usize,
    wanted: usize,
) -> Problem {
    Problem {
        hamiltonian: hamiltonian.clone(),
        particles: Particles::Sector(Sector {
            alpha: pairs,
            beta: pairs,
        }),
        temperature: Temperature::Zero,
        request: Request {
            states: wanted,
            ..Request::energy()
        },
    }
}

/// The sectors `S_z = 1, …, spin_flips` of `pairs` electron pairs in `m`
/// orbitals.
///
/// # Errors
/// [`QError::InvalidInput`] for more flips than there are pairs to break or
/// empty orbitals to fill.
pub(crate) fn flipped_sectors(m: usize, pairs: usize, spin_flips: usize) -> Result<Vec<Sector>> {
    let most = pairs.min(m.saturating_sub(pairs));
    if spin_flips > most {
        return Err(invalid(
            "embed.qdet.spin_flips",
            format!(
                "{spin_flips} spin flips of {pairs} electron pairs in {m} active orbitals; at \
                 most {most} are possible"
            ),
        ));
    }
    Ok((1..=spin_flips)
        .map(|k| Sector {
            alpha: pairs + k,
            beta: pairs - k,
        })
        .collect())
}

/// The problem of the lowest `wanted` states of an effective Hamiltonian in
/// `sector`, at most the sector's dimension.
///
/// # Errors
/// [`QError::Unsupported`] for a sector above the exact solver's ceiling.
pub(crate) fn flipped_problem(
    hamiltonian: &ActiveHamiltonian,
    sector: Sector,
    wanted: usize,
) -> Result<Problem> {
    let dimension = solve::determinant_ceiling(hamiltonian.one_body.rows(), sector)?;
    Ok(Problem {
        hamiltonian: hamiltonian.clone(),
        particles: Particles::Sector(sector),
        temperature: Temperature::Zero,
        request: Request {
            states: wanted.min(dimension),
            ..Request::energy()
        },
    })
}

/// The lowest `wanted` states of a solution, with excitation energies and
/// multiplicities.
///
/// # Errors
/// [`QError::Numeric`] when the solution holds no state.
pub(crate) fn labelled(solution: &Solution, wanted: usize) -> Result<Vec<State>> {
    let Some(lowest) = solution.states.first() else {
        return Err(numeric(format!(
            "{} returned no state",
            solution.solver.label()
        )));
    };
    labelled_from(solution, wanted, lowest.energy)
}

/// [`labelled`] with the excitation energies measured from `ground`.
///
/// # Errors
/// [`QError::Numeric`] when the solution holds no state.
pub(crate) fn labelled_from(solution: &Solution, wanted: usize, ground: f64) -> Result<Vec<State>> {
    if solution.states.is_empty() {
        return Err(numeric(format!(
            "{} returned no state",
            solution.solver.label()
        )));
    }
    let mut out = Vec::with_capacity(solution.states.len());
    for found in solution.states.iter().take(wanted) {
        let (energy, spin_squared) = (found.energy, found.spin_squared);
        let spin = 0.5 * ((1.0 + 4.0 * spin_squared.max(0.0)).sqrt() - 1.0);
        let twice = (2.0 * spin).round();
        let exact = 0.25 * twice * (twice + 2.0);
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a rounded non-negative spin no larger than the orbital count"
        )]
        let multiplicity =
            ((spin_squared - exact).abs() <= SPIN_TOLERANCE).then_some(twice as u32 + 1);
        out.push(State {
            energy,
            excitation: energy - ground,
            spin_squared,
            multiplicity,
        });
    }
    Ok(out)
}

/// The lowest states of an effective Hamiltonian in the `S_z = 0` sector,
/// from `solver`.
fn states(
    ctx: &Ctx,
    hamiltonian: &ActiveHamiltonian,
    pairs: usize,
    wanted: usize,
    solver: &dyn Solver,
) -> Result<(Vec<State>, Identity, Vec<ErrorTerm>)> {
    let problem = sector_problem(hamiltonian, pairs, wanted);
    let mut solution = solver.solve(ctx, &problem)?;
    // The record is the solver's own identity, as before the solution
    // carried one.
    solution.solver = solver.identity();
    let out = labelled(&solution, wanted)?;
    Ok((out, solver.identity(), solution.errors))
}

/// The lowest states of an effective Hamiltonian in each of `sectors`, from
/// `solver`, with excitation energies measured from `ground`.
fn spin_sectors(
    ctx: &Ctx,
    hamiltonian: &ActiveHamiltonian,
    sectors: &[Sector],
    wanted: usize,
    ground: f64,
    solver: &dyn Solver,
) -> Result<Vec<SpinSector>> {
    sectors
        .iter()
        .map(|&sector| {
            let problem = flipped_problem(hamiltonian, sector, wanted)?;
            let mut solution = solver.solve(ctx, &problem)?;
            solution.solver = solver.identity();
            Ok(SpinSector {
                alpha: sector.alpha,
                beta: sector.beta,
                states: labelled_from(&solution, wanted, ground)?,
                solver: solver.identity(),
                solver_errors: solution.errors,
            })
        })
        .collect()
}

/// Quantum defect embedding of `reference`, whose atoms sit at `positions`,
/// the effective Hamiltonians solved by exact diagonalisation.
///
/// # Errors
/// As [`run_with`].
pub fn run(
    ctx: &Ctx,
    reference: &Reference<'_>,
    positions: &[[f64; 3]],
    settings: Settings,
) -> Result<QdetResult> {
    run_with(
        ctx,
        reference,
        positions,
        settings,
        &ExactDiagonalisation::default(),
    )
}

/// Quantum defect embedding of `reference`, whose atoms sit at `positions`,
/// the effective Hamiltonians solved by `solver`.
///
/// # Errors
/// [`QError::Unsupported`] for an open-shell reference, a reference that is
/// not the canonical Hartree–Fock determinant of the supplied Hamiltonian,
/// more than [`MAX_BASIS_FUNCTIONS`] basis functions, an active space above
/// the exact solver's ceiling, more than [`MAX_TRANSITIONS`] screening
/// transitions, and screening without a gap; [`QError::InvalidInput`] for an
/// inconsistent reference, a position list that does not match its atoms, a
/// sphere or threshold out of range, no state asked for, and a selection
/// that leaves no active orbital; [`QError::Numeric`] for a basis too close
/// to linear dependence and solver failures; whatever `solver` refuses;
/// [`QError::MemoryExceeded`] and [`QError::Cancelled`].
pub fn run_with(
    ctx: &Ctx,
    reference: &Reference<'_>,
    positions: &[[f64; 3]],
    settings: Settings,
    solver: &dyn Solver,
) -> Result<QdetResult> {
    run_with_options(
        ctx,
        reference,
        positions,
        settings,
        &Options::default(),
        solver,
    )
}

/// The transitions, `(ia|jb)`, `(ia|pn)`, `(pk|qk)` and `V_xc` over the
/// active orbitals: the integrals of [`qdet_dc::Input`].
type ExactIntegrals = (
    Vec<(usize, usize)>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Matrix<f64>,
);

/// [`ExactIntegrals`] from the transformed integrals `mo` of a Hartree–Fock
/// reference, whose exchange–correlation potential is minus its exchange
/// operator.
fn exact_integrals(mo: &[f64], nmo: usize, occupied: usize, chosen: &[usize]) -> ExactIntegrals {
    let m = chosen.len();
    let g = |p: usize, q: usize, r: usize, s: usize| mo[((p * nmo + q) * nmo + r) * nmo + s];
    let transitions = screening_transitions(occupied, nmo, chosen, false);
    let t = transitions.len();
    let mut kernel = vec![0.0; t * t];
    let mut coupling = vec![0.0; t * m * nmo];
    for (row, &(i, a)) in transitions.iter().enumerate() {
        for (col, &(j, b)) in transitions.iter().enumerate() {
            kernel[row * t + col] = g(i, a, j, b);
        }
        for (p, &cp) in chosen.iter().enumerate() {
            for n in 0..nmo {
                coupling[(row * m + p) * nmo + n] = g(i, a, cp, n);
            }
        }
    }
    let mut exchange = vec![0.0; occupied * m * m];
    let mut potential = Matrix::zeros(m, m);
    for (p, &cp) in chosen.iter().enumerate() {
        for (q, &cq) in chosen.iter().enumerate() {
            let mut sum = 0.0;
            for k in 0..occupied {
                let value = g(cp, k, cq, k);
                exchange[(k * m + p) * m + q] = value;
                sum -= value;
            }
            potential.set(p, q, sum);
        }
    }
    (transitions, kernel, coupling, exchange, potential)
}

/// [`run_with`] with the choices of [`Options`]: the exact double counting
/// at the G₀W₀ level for the screened effective Hamiltonian
/// ([`DoubleCounting::ExactG0W0`], see the module docs), for which the
/// low-level theory is G₀W₀ on the Hartree–Fock reference, and the sectors
/// of nonzero spin projection ([`Options::spin_flips`]).
///
/// # Errors
/// As [`run_with`]; [`QError::Unsupported`] for the exact double counting
/// with any interaction but [`Screening::Crpa`] — the bare interaction has no
/// screening to be consistent with and the full RPA counts the active
/// space's own twice; [`QError::InvalidInput`] for more spin flips than the
/// active space has pairs to break or empty orbitals to fill;
/// [`QError::Numeric`] for a quasiparticle equation without a root.
#[allow(
    clippy::too_many_lines,
    reason = "one linear recipe: select, transform, screen, correct, diagonalise, report"
)]
pub fn run_with_options(
    ctx: &Ctx,
    reference: &Reference<'_>,
    positions: &[[f64; 3]],
    settings: Settings,
    options: &Options,
    solver: &dyn Solver,
) -> Result<QdetResult> {
    let ctx = ctx.child("embed/qdet");
    if options.double_counting == DoubleCounting::ExactG0W0 && settings.screening != Screening::Crpa
    {
        return Err(QError::Unsupported {
            what: format!(
                "the exact double counting at the G0W0 level with the {:?} interaction",
                settings.screening
            ),
            hint: Some(
                "it is defined for the constrained-RPA interaction: choose Screening::Crpa".into(),
            ),
        });
    }
    ctx.check_cancelled()?;
    let shape = reference.validate("quantum defect embedding")?;
    let selection = settings.selection;
    if positions.len() != reference.atoms
        || positions.iter().flatten().any(|x| !x.is_finite())
        || selection.centre.iter().any(|x| !x.is_finite())
        || !(selection.radius.is_finite() && selection.radius >= 0.0)
        || !(selection.threshold > 0.0 && selection.threshold <= 1.0)
        || settings.states == 0
    {
        return Err(invalid(
            "embed.qdet",
            format!(
                "one finite position per atom ({} for {} atoms), a finite centre, a radius that \
                 is not negative, a threshold in (0, 1] and at least one state are needed",
                positions.len(),
                reference.atoms
            ),
        ));
    }
    let (nbf, nmo, occupied) = (shape.nbf, shape.nmo, shape.occupied);
    if nbf > MAX_BASIS_FUNCTIONS {
        return Err(QError::Unsupported {
            what: format!(
                "quantum defect embedding over {nbf} basis functions; the dense-integral \
                 ceiling is {MAX_BASIS_FUNCTIONS}"
            ),
            hint: Some("use a smaller supercell or basis".into()),
        });
    }
    let _workspace = Reservation::new(&ctx, workspace_bytes(nbf, occupied)?)?;

    // The Fock matrix in the reference's orbitals, and whether they are its
    // canonical ones.
    let density = reference.density(occupied);
    let (coulomb, exchange) = linear::coulomb_exchange(&ctx, reference.eri, &density)?;
    let fock_ao = reference
        .core_hamiltonian
        .axpy(2.0, &coulomb)?
        .axpy(-1.0, &exchange)?;
    let fock = congruence(&fock_ao, reference.coefficients)?;
    let mut off_diagonal = 0.0_f64;
    for p in 0..nmo {
        for q in 0..p {
            off_diagonal = off_diagonal.max(fock.get(p, q).abs());
        }
    }
    let orbital_energies: Vec<f64> = (0..nmo).map(|p| fock.get(p, p)).collect();
    let ordered = occupied == nmo
        || orbital_energies[..occupied]
            .iter()
            .fold(f64::NEG_INFINITY, |m, e| m.max(*e))
            < orbital_energies[occupied..]
                .iter()
                .fold(f64::INFINITY, |m, e| m.min(*e));
    if off_diagonal > CANONICAL_TOLERANCE || !ordered {
        return Err(QError::Unsupported {
            what: format!(
                "quantum defect embedding of a reference that is not the canonical Hartree-Fock \
                 determinant of the supplied Hamiltonian (largest off-diagonal Fock element \
                 {off_diagonal:.3e}, aufbau order {ordered})"
            ),
            hint: Some(
                "a Kohn-Sham reference needs the exchange-correlation double counting, which is \
                 not implemented; supply converged canonical Hartree-Fock orbitals"
                    .into(),
            ),
        });
    }

    // Weights inside the sphere, in the symmetrically orthogonalised basis.
    let lowdin = linear::lowdin(&ctx, reference.overlap)?;
    let orthogonal = lowdin.half.matmul(reference.coefficients)?;
    let inside: Vec<bool> = reference
        .function_atoms
        .iter()
        .map(|&atom| {
            let mut square = 0.0;
            for (x, c) in positions[atom].iter().zip(&selection.centre) {
                square += (x - c) * (x - c);
            }
            square.sqrt() <= selection.radius
        })
        .collect();
    let weights: Vec<f64> = (0..nmo)
        .map(|a| {
            let mut acc = 0.0;
            for (mu, within) in inside.iter().enumerate() {
                if *within {
                    acc += orthogonal.get(mu, a) * orthogonal.get(mu, a);
                }
            }
            acc
        })
        .collect();
    let chosen: Vec<usize> = (0..nmo)
        .filter(|&a| weights[a] >= selection.threshold)
        .collect();
    if chosen.is_empty() {
        return Err(invalid(
            "embed.qdet.selection",
            format!(
                "no orbital has a weight of {} inside the sphere; the largest is {:.4}",
                selection.threshold,
                weights.iter().fold(0.0_f64, |m, w| m.max(*w))
            ),
        ));
    }
    let core: Vec<usize> = (0..occupied).filter(|i| !chosen.contains(i)).collect();
    let pairs = chosen.iter().filter(|&&a| a < occupied).count();
    let m = chosen.len();
    solve::determinant_ceiling(
        m,
        Sector {
            alpha: pairs,
            beta: pairs,
        },
    )?;
    let flipped = flipped_sectors(m, pairs, options.spin_flips)?;

    // Bare: the frozen-core active-space Hamiltonian.
    let space = ActiveSpace {
        core: core.clone(),
        active: chosen.clone(),
        electrons: 2 * pairs,
    };
    let frozen = active::hamiltonian(
        &ctx,
        reference.core_hamiltonian,
        reference.eri,
        reference.coefficients,
        &space,
    )?;
    let bare = ActiveHamiltonian {
        one_body: linear::symmetrized(&frozen.one_body),
        two_body: frozen.two_body,
        core_energy: frozen.core_energy,
    };
    casci::dimension(
        m,
        Sector {
            alpha: pairs,
            beta: pairs,
        },
    )?;
    let (bare_states, bare_solver, bare_errors) =
        states(&ctx, &bare, pairs, settings.states, solver)?;
    let bare_sectors = spin_sectors(
        &ctx,
        &bare,
        &flipped,
        settings.states,
        bare_states[0].energy,
        solver,
    )?;

    let mut screening_transitions = 0;
    let mut effect = None;
    let screened_solution = if settings.screening == Screening::Bare {
        None
    } else {
        let mo = ao2mo::full(&ctx, reference.eri, reference.coefficients)?;
        let (interaction, count) = screened(
            &ctx,
            &mo,
            nmo,
            occupied,
            &orbital_energies,
            &chosen,
            settings.screening == Screening::Crpa,
        )?;
        screening_transitions = count;
        let at = |p: usize, q: usize, r: usize, s: usize| ((p * m + q) * m + r) * m + s;
        let mut largest = 0.0_f64;
        for p in 0..m {
            largest =
                largest.max((bare.two_body[at(p, p, p, p)] - interaction[at(p, p, p, p)]).abs());
        }
        effect = Some(largest);
        // t = F − G_W[D_A]: the double counting.
        let mut one_body = Matrix::zeros(m, m);
        for (p, &cp) in chosen.iter().enumerate() {
            for (q, &cq) in chosen.iter().enumerate() {
                let mut mean_field = 0.0;
                for k in 0..pairs {
                    mean_field += 2.0 * interaction[at(p, q, k, k)] - interaction[at(p, k, q, k)];
                }
                one_body.set(p, q, fock.get(cp, cq) - mean_field);
            }
        }
        let mut one_body = linear::symmetrized(&one_body);
        let mut exact = None;
        if options.double_counting == DoubleCounting::ExactG0W0 {
            let (transitions, kernel, coupling, exchange, potential) =
                exact_integrals(&mo, nmo, occupied, &chosen);
            let mut block = Matrix::zeros(m, m);
            for (p, &cp) in chosen.iter().enumerate() {
                for (q, &cq) in chosen.iter().enumerate() {
                    block.set(p, q, fock.get(cp, cq));
                }
            }
            let (corrected, parts) = qdet_dc::one_body(
                &ctx,
                &Input {
                    count: nmo,
                    occupied,
                    energies: &orbital_energies,
                    active: &chosen,
                    reference: &block,
                    potential: &potential,
                    interaction: &interaction,
                    transitions: &transitions,
                    kernel: &kernel,
                    coupling: &coupling,
                    exchange: &exchange,
                },
            )?;
            one_body = corrected;
            exact = Some(parts);
        }
        let hamiltonian = ActiveHamiltonian {
            one_body,
            two_body: interaction,
            core_energy: 0.0,
        };
        let (found, identity, solver_errors) =
            states(&ctx, &hamiltonian, pairs, settings.states, solver)?;
        let sectors = spin_sectors(
            &ctx,
            &hamiltonian,
            &flipped,
            settings.states,
            found[0].energy,
            solver,
        )?;
        Some(Solved {
            screening: settings.screening,
            hamiltonian,
            states: found,
            solver: identity,
            solver_errors,
            double_counting: options.double_counting,
            exact,
            spin_sectors: sectors,
        })
    };

    let rejected = (0..nmo)
        .filter(|a| !chosen.contains(a))
        .fold(0.0_f64, |m, a| m.max(weights[a]));
    let kept = chosen.iter().fold(1.0_f64, |m, &a| m.min(weights[a]));
    let mut errors = vec![ErrorTerm {
        name: "active_space.localisation",
        value: Some(rejected),
        unit: "1",
        basis: Basis::Measured,
        detail: format!(
            "largest weight inside the sphere (radius {}, {} of {} basis functions) of an \
             orbital left out of the active space; the smallest weight kept is {kept:.4} \
             against a threshold of {}",
            selection.radius,
            inside.iter().filter(|w| **w).count(),
            nbf,
            selection.threshold
        ),
    }];
    errors.push(match effect {
        Some(value) => ErrorTerm {
            name: "screening.effect",
            value: Some(value),
            unit: "Ha",
            basis: Basis::Measured,
            detail: format!(
                "largest bare minus screened diagonal element (pp|pp) among the active \
                 orbitals, from {screening_transitions} screening transitions"
            ),
        },
        None => ErrorTerm {
            name: "screening.effect",
            value: None,
            unit: "Ha",
            basis: Basis::Heuristic,
            detail: "the interaction is bare: the environment acts through its mean field \
                     only, and what its screening would change was not evaluated"
                .into(),
        },
    });
    errors.push(ErrorTerm {
        name: "screening.model",
        value: None,
        unit: "Ha",
        basis: Basis::Heuristic,
        detail: "static screening in the random-phase approximation over Hartree-Fock \
                 orbital energies: the frequency dependence of the interaction and what the \
                 RPA misses are in no term here"
            .into(),
    });
    errors.push(ErrorTerm {
        name: "supercell.size",
        value: None,
        unit: "Ha",
        basis: Basis::Heuristic,
        detail: "one supercell or cluster measures nothing about its own size; run a larger \
                 one and take `size_term` of the two"
            .into(),
    });
    if let Some(parts) = screened_solution.as_ref().and_then(|s| s.exact.as_ref()) {
        errors.extend(double_counting_terms(parts, "Hartree-Fock"));
    }

    let chosen_solution = screened_solution.as_ref().map_or(&bare, |s| &s.hamiltonian);
    let h = chosen_solution;
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * m + q) * m + r) * m + s;
    let mut determinant = 0.0;
    for i in 0..pairs {
        determinant += 2.0 * h.one_body.get(i, i);
        for j in 0..pairs {
            determinant += 2.0 * h.two_body[at(i, i, j, j)] - h.two_body[at(i, j, j, i)];
        }
    }
    let region = QuantumRegion {
        hamiltonian: h.clone(),
        orbitals: linear::columns(reference.coefficients, chosen.iter().copied())?,
        alpha: pairs,
        beta: pairs,
        frozen_orbitals: core.len(),
        classical_energy: reference.nuclear_repulsion,
        mean_field_energy: determinant + h.core_energy + reference.nuclear_repulsion,
        window: None,
    };
    ctx.check_cancelled()?;
    Ok(QdetResult {
        weights,
        active: chosen,
        core,
        electrons: 2 * pairs,
        orbital_energies,
        bare: Solved {
            screening: Screening::Bare,
            hamiltonian: bare,
            states: bare_states,
            solver: bare_solver,
            solver_errors: bare_errors,
            double_counting: DoubleCounting::HartreeFock,
            exact: None,
            spin_sectors: bare_sectors,
        },
        screened: screened_solution,
        screening_transitions,
        region,
        errors,
    })
}

/// The terms the exact double counting adds to a result: the measured size
/// of its departure from the Hartree–Fock form and the distance of the
/// nearest environment pole, and what it leaves out. `levels` names the
/// reference's orbital energies.
pub(crate) fn double_counting_terms(parts: &ExactDoubleCounting, levels: &str) -> Vec<ErrorTerm> {
    let mut out = vec![ErrorTerm {
        name: "double_counting.exact",
        value: Some(parts.hartree_fock_difference),
        unit: "Ha",
        basis: Basis::Measured,
        detail: format!(
            "largest element of the one-body term with the exact G0W0 double counting (Sheng \
             et al. Eq. 26) minus the one with the Hartree-Fock double counting, for the same \
             interaction; the RPA of {} transitions over {levels} energies, lowest excitation \
             {:.6} Ha",
            parts.transitions, parts.lowest_excitation
        ),
    }];
    out.push(match parts.pole_distance {
        Some(distance) => ErrorTerm {
            name: "double_counting.pole_distance",
            value: Some(distance),
            unit: "Ha",
            basis: Basis::Measured,
            detail: "smallest distance of an active orbital's quasiparticle energy from a pole \
                     of the environment's correlation self-energy with weight on it: the \
                     static approximation (Sheng et al. Eq. 29) is only as good as this is large"
                .into(),
        },
        None => ErrorTerm {
            name: "double_counting.pole_distance",
            value: None,
            unit: "Ha",
            basis: Basis::Measured,
            detail: "the environment is empty: the exact double counting has no \
                     frequency-dependent part"
                .into(),
        },
    });
    out.push(ErrorTerm {
        name: "double_counting.quasiparticle_weight",
        value: Some(parts.smallest_weight()),
        unit: "1",
        basis: Basis::Measured,
        detail: "smallest weight Z of the G0W0 quasiparticle of an active orbital, the \
                 heaviest solution of its quasiparticle equation: where it is far below one \
                 the orbital has no quasiparticle and the energy the double counting is \
                 evaluated at means little"
            .into(),
    });
    out.push(ErrorTerm {
        name: "double_counting.model",
        value: None,
        unit: "Ha",
        basis: Basis::Heuristic,
        detail: "G0W0 as the low-level theory with retardation neglected: the self-energy of \
                 the environment is evaluated at the quasiparticle energies and averaged \
                 (Eq. 29), over the orbitals of the reference only; what a self-consistent or \
                 vertex-corrected low level would change is in no term here"
            .into(),
    });
    out
}

/// The supercell-size term from two calculations of one defect in cells of
/// different size: the change of the lowest vertical excitation energy of
/// the chosen interaction. A measured difference, not a bound; `None` when
/// either calculation returned fewer than two states.
#[must_use]
pub fn size_term(smaller: &QdetResult, larger: &QdetResult) -> Option<ErrorTerm> {
    let first = |result: &QdetResult| {
        result
            .screened
            .as_ref()
            .unwrap_or(&result.bare)
            .states
            .get(1)
            .map(|state| state.excitation)
    };
    let (a, b) = (first(smaller)?, first(larger)?);
    Some(ErrorTerm {
        name: "supercell.size",
        value: Some((b - a).abs()),
        unit: "Ha",
        basis: Basis::Measured,
        detail: format!(
            "lowest vertical excitation energy in the two cells: {a:.8} and {b:.8} Ha; a \
             measured change, not a bound"
        ),
    })
}

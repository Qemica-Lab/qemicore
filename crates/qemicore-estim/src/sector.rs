//! A simulator of number-conserving fermionic circuits in one
//! `(N_α, N_β)` sector.
//!
//! The statevector backend of `qemicore_sim` holds `2^{2m}` amplitudes for
//! `m` spatial orbitals. A circuit built from orbital rotations, diagonal
//! number–number phases and evolution under a molecular Hamiltonian never
//! leaves the sector it starts in, and that sector has
//! `C(m, N_α)·C(m, N_β)` determinants: 4 900 against 65 536 for four
//! electrons of each spin in eight orbitals, `1.66·10⁸` against `4.3·10⁹`
//! for eight of each in sixteen. This module holds the state as a vector
//! over the sector only.
//!
//! # Where it lives, and what it shares
//!
//! The state is a vector over pairs of an alpha and a beta occupation
//! string, in the layout of the direct configuration-interaction solver of
//! `qemicore_corr::casci::direct`, and every table it uses is that
//! solver's own, through `qemicore_corr::casci::direct::shared`: the
//! strings and their addresses, the single-excitation lists, the map to the
//! dense solver's determinant order and the product of the Hamiltonian with
//! a vector. It lives in this crate and not in `qemicore_sim` because this
//! is the lowest crate that already reads both the simulators and the
//! correlation layer; the simulator crate does not depend on the classical
//! stack and is not made to.
//!
//! # The kernels
//!
//! - [`Simulator::rotate_orbitals`] — the orbital rotation `R(U)` of a
//!   unitary `U`, `R(U) a†_q R(U)† = Σ_p U_pq a†_p`, which by Thouless's
//!   theorem is `exp(Σ_pq (ln U)_pq a†_p a_q)`. `U` is reduced to a diagonal
//!   by Givens rotations of neighbouring orbitals; a rotation of orbitals
//!   `p` and `p + 1` of one spin mixes the two strings that hold exactly one
//!   of them and carries no sign, because no operator stands between the
//!   two in a string. The rotations are exact: `m(m − 1)/2` of them, each a
//!   pass over the vector.
//! - [`Simulator::evolve_diagonal`] — `exp(−i t D)` for an operator
//!   diagonal in the determinants, [`Diagonal`]: one-body occupations and
//!   same-spin and opposite-spin number–number terms. A phase per
//!   determinant.
//! - [`Simulator::evolve`] — `exp(−i t H)` for the molecular Hamiltonian by
//!   a Chebyshev expansion on the direct solver's product, with the
//!   truncation bounded ([`Evolution`]).
//!
//! # A program
//!
//! [`run`] applies a list of [`Step`]s to a determinant and returns the
//! state with the simulator and the Hamiltonian tables it was built on, so
//! that a caller who wants only "this circuit on Hartree–Fock" does not
//! assemble the parts.
//!
//! # Reading a state
//!
//! [`Simulator::energy`], [`Simulator::one_particle_density`] and
//! [`Simulator::two_particle_density`] are exact expectation values;
//! [`Simulator::sample`] draws determinants from `|c|²` with the generator
//! and the draw discipline of `Statevector::sample`, summing the cumulative
//! distribution in ascending order of the basis-state index — so for one
//! seed it returns the outcomes the statevector backend returns for the
//! same state. [`State::inner`] is the overlap of two states, which is the
//! signal `⟨ψ|e^{−iHt}|ψ⟩` of the phase-estimation modules without an
//! ancilla.
//!
//! # Conventions
//!
//! A determinant is named by its basis-state index under the Jordan–Wigner
//! mapping of this workspace: bit `2p` is spatial orbital `p` with α spin
//! and bit `2p + 1` with β spin. Amplitudes are reported and accepted in
//! that basis ([`Simulator::amplitude`], [`Simulator::to_statevector`],
//! [`Simulator::from_statevector`]); inside, a determinant's amplitude
//! carries the sign between the interleaved operator order and the order
//! with every α operator first.
//!
//! # What is not here
//!
//! Gates that change `N_α` or `N_β` — a Hadamard, a single-qubit rotation,
//! the ancilla of a Hadamard test — have no action on this state and stay
//! on the statevector backend. There is no noise and no measurement that
//! collapses the state.
//!
//! # Determinism
//!
//! Every update of an amplitude is a fixed expression of amplitudes, every
//! sum runs over fixed blocks added in order, and the Hamiltonian product
//! is the direct solver's: results are bitwise independent of the thread
//! count.

use qemicore_common::ctx::{Ctx, MemoryBudget};
use qemicore_common::{QError, Result};
use qemicore_corr::active::ActiveHamiltonian;
use qemicore_corr::casci::Sector;
use qemicore_corr::casci::direct::shared::{SectorHamiltonian, SectorSpace};
use qemicore_ops::Complex;
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::statevector::{self, Statevector};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::workspace::Reservation;
use rayon::prelude::*;

mod density;
mod diagonal;
mod evolution;
mod rotation;

pub use diagonal::Diagonal;
pub use evolution::{DEFAULT_TOLERANCE, Evolution, MAX_TERMS, spectral_enclosure};
pub use rotation::{Spins, UNITARITY_TOLERANCE};

/// Largest deviation of a squared norm from one that a state built from
/// amplitudes may have; the vector is refused, never rescaled.
pub const NORM_TOLERANCE: f64 = 1e-10;

/// Amplitudes per partial sum: a constant, so the order a reduction adds in
/// does not depend on the machine.
const GRAIN: usize = 1 << 12;

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: format!("estim.sector.{field}"),
        message,
    }
}

fn admit(ctx: &Ctx, bytes: u64) -> Result<()> {
    if bytes >= MemoryBudget::THRESHOLD {
        ctx.memory().check(bytes)?;
    }
    Ok(())
}

/// `Σ a_i b_i`, summed over fixed grains in order.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let parts: Vec<f64> = a
        .par_chunks(GRAIN)
        .zip(b.par_chunks(GRAIN))
        .map(|(x, y)| {
            let mut acc = 0.0;
            for (u, v) in x.iter().zip(y) {
                acc += u * v;
            }
            acc
        })
        .collect();
    parts.into_iter().fold(0.0, |acc, x| acc + x)
}

/// A pure state of one sector.
#[derive(Debug, Clone, PartialEq)]
pub struct State {
    orbitals: usize,
    sector: Sector,
    re: Vec<f64>,
    im: Vec<f64>,
}

impl State {
    /// Spatial orbitals.
    #[must_use]
    pub const fn orbitals(&self) -> usize {
        self.orbitals
    }

    /// The particle numbers.
    #[must_use]
    pub const fn sector(&self) -> Sector {
        self.sector
    }

    /// Amplitudes held: the sector's dimension.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.re.len()
    }

    /// The real parts, in the string-pair layout of
    /// `qemicore_corr::casci::direct::shared` (α operators first).
    #[must_use]
    pub fn real(&self) -> &[f64] {
        &self.re
    }

    /// The imaginary parts, in the same layout.
    #[must_use]
    pub fn imaginary(&self) -> &[f64] {
        &self.im
    }

    /// `⟨ψ|ψ⟩`.
    #[must_use]
    pub fn norm_squared(&self) -> f64 {
        dot(&self.re, &self.re) + dot(&self.im, &self.im)
    }

    /// `⟨self|other⟩`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for states of different sectors.
    pub fn inner(&self, other: &Self) -> Result<Complex> {
        if self.orbitals != other.orbitals || self.sector != other.sector {
            return Err(invalid(
                "state",
                "the two states are not in one sector".into(),
            ));
        }
        Ok(Complex::new(
            dot(&self.re, &other.re) + dot(&self.im, &other.im),
            dot(&self.re, &other.im) - dot(&self.im, &other.re),
        ))
    }
}

/// A molecular Hamiltonian in one sector: the direct solver's tables and an
/// interval that encloses its spectrum.
#[derive(Debug)]
pub struct Hamiltonian {
    tables: SectorHamiltonian,
    lower: f64,
    upper: f64,
}

impl Hamiltonian {
    /// Bytes the tables occupy:
    /// `qemicore_corr::casci::direct::shared::SectorHamiltonian::bytes`.
    ///
    /// # Errors
    /// As [`Self::new`], for the sector.
    pub fn workspace_bytes(orbitals: usize, sector: Sector) -> Result<u64> {
        SectorHamiltonian::bytes(orbitals, sector)
    }

    /// The tables of `h` in `sector` and the enclosure of its spectrum
    /// ([`spectral_enclosure`]).
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a Hamiltonian `qemicore_corr::casci`
    /// refuses or an impossible sector; [`QError::Unsupported`] above the
    /// direct solver's sector ceiling; [`QError::MemoryExceeded`] when
    /// [`Self::workspace_bytes`] does not fit the budget; cancellation.
    pub fn new(ctx: &Ctx, h: &ActiveHamiltonian, sector: Sector) -> Result<Self> {
        admit(ctx, Self::workspace_bytes(h.one_body.rows(), sector)?)?;
        let tables = SectorHamiltonian::new(ctx, h, sector)?;
        let (lower, upper) = spectral_enclosure(ctx, h, sector)?;
        Ok(Self {
            tables,
            lower,
            upper,
        })
    }

    /// An interval that holds every eigenvalue of the active Hamiltonian in
    /// the sector, the core energy not included.
    #[must_use]
    pub const fn bounds(&self) -> (f64, f64) {
        (self.lower, self.upper)
    }

    /// The core energy, which [`Simulator::energy`] adds and
    /// [`Simulator::evolve`] carries as a phase.
    #[must_use]
    pub fn core_energy(&self) -> f64 {
        self.tables.core_energy()
    }

    /// The direct solver's tables.
    #[must_use]
    pub const fn tables(&self) -> &SectorHamiltonian {
        &self.tables
    }
}

/// The strings of one sector and the operations on states over them.
#[derive(Debug)]
pub struct Simulator {
    space: SectorSpace,
}

impl Simulator {
    /// Bytes a simulator of `sector` over `orbitals` and one state occupy:
    /// the string tables of
    /// `qemicore_corr::casci::direct::shared::SectorSpace::bytes` and
    /// `16·C(m, N_α)·C(m, N_β)` for the amplitudes. Every further state is
    /// the second term again; an evolution, a density and a sampling admit
    /// their own workspace.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] above 32 orbitals, for an impossible sector
    /// or an overflowing count; [`QError::Unsupported`] above the direct
    /// solver's sector ceiling of `2³² − 1` determinants.
    pub fn workspace_bytes(orbitals: usize, sector: Sector) -> Result<u64> {
        let tables = SectorSpace::bytes(orbitals, sector)?;
        tables
            .checked_add(Self::state_bytes(orbitals, sector)?)
            .ok_or_else(|| invalid("sector", "workspace byte count overflow".into()))
    }

    /// Bytes of one state: sixteen an amplitude.
    ///
    /// # Errors
    /// As [`Self::workspace_bytes`].
    pub fn state_bytes(orbitals: usize, sector: Sector) -> Result<u64> {
        let d = qemicore_corr::casci::sector_dimension(orbitals, sector)?;
        d.checked_mul(16)
            .and_then(|x| u64::try_from(x).ok())
            .ok_or_else(|| invalid("sector", "workspace byte count overflow".into()))
    }

    /// The simulator of `sector` over `orbitals`.
    ///
    /// # Errors
    /// As [`Self::workspace_bytes`], and [`QError::MemoryExceeded`] when
    /// that many bytes do not fit the budget.
    pub fn new(ctx: &Ctx, orbitals: usize, sector: Sector) -> Result<Self> {
        ctx.check_cancelled()?;
        admit(ctx, Self::workspace_bytes(orbitals, sector)?)?;
        Ok(Self {
            space: SectorSpace::new(orbitals, sector)?,
        })
    }

    /// The string tables.
    #[must_use]
    pub const fn space(&self) -> &SectorSpace {
        &self.space
    }

    /// Determinants in the sector.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.space.dimension()
    }

    fn check(&self, state: &State) -> Result<()> {
        if state.orbitals == self.space.orbitals()
            && state.sector == self.space.sector()
            && state.re.len() == self.space.dimension()
            && state.im.len() == self.space.dimension()
        {
            Ok(())
        } else {
            Err(invalid(
                "state",
                format!(
                    "the state is over {} orbitals with ({}, {}) electrons and the simulator \
                     over {} with ({}, {})",
                    state.orbitals,
                    state.sector.alpha,
                    state.sector.beta,
                    self.space.orbitals(),
                    self.space.sector().alpha,
                    self.space.sector().beta
                ),
            ))
        }
    }

    fn check_hamiltonian(&self, h: &Hamiltonian) -> Result<()> {
        let other = h.tables.space();
        if other.orbitals() == self.space.orbitals() && other.sector() == self.space.sector() {
            Ok(())
        } else {
            Err(invalid(
                "hamiltonian",
                "the Hamiltonian was built for another sector".into(),
            ))
        }
    }

    fn empty(&self, ctx: &Ctx) -> Result<State> {
        let d = self.space.dimension();
        admit(ctx, 16 * d as u64)?;
        Ok(State {
            orbitals: self.space.orbitals(),
            sector: self.space.sector(),
            re: vec![0.0; d],
            im: vec![0.0; d],
        })
    }

    /// The basis state of the determinant `word` (bit `2p` α, bit `2p + 1`
    /// β of orbital `p`): amplitude one on that basis state of the
    /// Jordan–Wigner register.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a word outside the sector;
    /// [`QError::MemoryExceeded`].
    pub fn determinant(&self, ctx: &Ctx, word: u64) -> Result<State> {
        let Some((index, sign)) = self.space.locate(word) else {
            return Err(invalid(
                "determinant",
                format!("{word:#b} is not a determinant of the sector"),
            ));
        };
        let mut state = self.empty(ctx)?;
        state.re[index] = sign;
        Ok(state)
    }

    /// The state `Σ c_i |d_i⟩` over the listed determinants, in the bit and
    /// phase convention of `qemicore_corr::casci` — a reference of the dense
    /// or the direct solver, a selected-CI state, or the state a
    /// sample-based diagonalisation returns.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for lists of different lengths, a
    /// determinant outside the sector or listed twice, a nonfinite
    /// amplitude, or a squared norm further than [`NORM_TOLERANCE`] from
    /// one; [`QError::MemoryExceeded`].
    pub fn from_determinants(
        &self,
        ctx: &Ctx,
        determinants: &[u64],
        coefficients: &[f64],
    ) -> Result<State> {
        if determinants.len() != coefficients.len() {
            return Err(invalid(
                "amplitudes",
                format!(
                    "{} determinants and {} amplitudes",
                    determinants.len(),
                    coefficients.len()
                ),
            ));
        }
        let mut state = self.empty(ctx)?;
        let mut seen = vec![false; state.re.len()];
        for (&word, &c) in determinants.iter().zip(coefficients) {
            let Some((index, sign)) = self.space.locate(word) else {
                return Err(invalid(
                    "amplitudes",
                    format!("{word:#b} is not a determinant of the sector"),
                ));
            };
            if !c.is_finite() {
                return Err(invalid("amplitudes", "an amplitude is not finite".into()));
            }
            if std::mem::replace(&mut seen[index], true) {
                return Err(invalid(
                    "amplitudes",
                    format!("determinant {word:#b} is listed twice"),
                ));
            }
            state.re[index] = sign * c;
        }
        let norm = state.norm_squared();
        if (norm - 1.0).abs() > NORM_TOLERANCE {
            return Err(invalid(
                "amplitudes",
                format!(
                    "the squared norm is {norm}, further than {NORM_TOLERANCE:e} from one; \
                     normalise the vector before handing it over"
                ),
            ));
        }
        Ok(state)
    }

    /// The part of a statevector over the `2m` qubits of the Jordan–Wigner
    /// register that lies in the sector.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a register of another size or a state
    /// with a weight above [`NORM_TOLERANCE`] outside the sector — it is
    /// refused, never projected; [`QError::MemoryExceeded`].
    pub fn from_statevector(&self, ctx: &Ctx, full: &Statevector) -> Result<State> {
        let qubits = 2 * self.space.orbitals();
        if full.qubits() != qubits {
            return Err(invalid(
                "statevector",
                format!(
                    "the state is on {} qubits and the sector's register has {qubits}",
                    full.qubits()
                ),
            ));
        }
        let mut state = self.empty(ctx)?;
        let amplitudes = full.amplitudes();
        self.space.visit(|index, _, word, sign| {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "a word of a register the statevector holds is below 2^30"
            )]
            let z = amplitudes[word as usize];
            state.re[index] = sign * z.re;
            state.im[index] = sign * z.im;
        });
        let outside = full.norm_squared() - state.norm_squared();
        if outside.abs() > NORM_TOLERANCE {
            return Err(invalid(
                "statevector",
                format!(
                    "a weight of {outside:e} lies outside the sector of ({}, {}) electrons",
                    self.space.sector().alpha,
                    self.space.sector().beta
                ),
            ));
        }
        Ok(state)
    }

    /// The state on the `2m` qubits of the Jordan–Wigner register.
    ///
    /// # Errors
    /// [`QError::Unsupported`] above the statevector backend's register;
    /// [`QError::MemoryExceeded`]; the refusals of
    /// `Statevector::from_amplitudes` for a state that lost its norm.
    pub fn to_statevector(&self, ctx: &Ctx, state: &State) -> Result<Statevector> {
        self.check(state)?;
        let qubits = 2 * self.space.orbitals();
        if qubits > statevector::MAX_QUBITS {
            return Err(QError::Unsupported {
                what: format!("a statevector of {qubits} qubits"),
                hint: Some(format!(
                    "the statevector backend holds at most {} qubits; read the sector state \
                     directly",
                    statevector::MAX_QUBITS
                )),
            });
        }
        admit(ctx, 16_u64 << qubits)?;
        let mut amplitudes = vec![Complex::ZERO; 1_usize << qubits];
        self.space.visit(|index, _, word, sign| {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "a word of at most 30 qubits"
            )]
            let at = word as usize;
            amplitudes[at] = Complex::new(sign * state.re[index], sign * state.im[index]);
        });
        Statevector::from_amplitudes(qubits, amplitudes)
    }

    /// The amplitude of the determinant `word` in the Jordan–Wigner basis.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a word outside the sector or a state of
    /// another sector.
    pub fn amplitude(&self, state: &State, word: u64) -> Result<Complex> {
        self.check(state)?;
        let Some((index, sign)) = self.space.locate(word) else {
            return Err(invalid(
                "determinant",
                format!("{word:#b} is not a determinant of the sector"),
            ));
        };
        Ok(Complex::new(sign * state.re[index], sign * state.im[index]))
    }

    /// Apply the orbital rotation `R(U)`, `R(U) a†_qσ R(U)† = Σ_p U_pq
    /// a†_pσ`, to the spins `spins`; returns the number of Givens rotations
    /// applied per spin.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a matrix that is not `m × m` or whose
    /// `U†U` differs from the identity by more than
    /// [`UNITARITY_TOLERANCE`] in any element; cancellation.
    pub fn rotate_orbitals(
        &self,
        ctx: &Ctx,
        state: &mut State,
        spins: Spins,
        u: &Matrix<Complex>,
    ) -> Result<usize> {
        self.check(state)?;
        rotation::rotate(ctx, &self.space, &mut state.re, &mut state.im, spins, u)
    }

    /// Apply `exp(θ (a†_qσ a_pσ − a†_pσ a_qσ))` for the spins `spins`: the
    /// rotation that carries `a†_p` to `cos θ a†_p + sin θ a†_q`. Orbitals
    /// that are not neighbours are reached through neighbours, exactly.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for `p = q`, an orbital outside the space or
    /// a nonfinite angle; cancellation.
    pub fn givens(
        &self,
        ctx: &Ctx,
        state: &mut State,
        spins: Spins,
        p: usize,
        q: usize,
        theta: f64,
    ) -> Result<usize> {
        let m = self.space.orbitals();
        if p == q || p >= m || q >= m || !theta.is_finite() {
            return Err(invalid(
                "givens",
                format!("a rotation of orbitals {p} and {q} by {theta} over {m} orbitals"),
            ));
        }
        let mut u = Matrix::<Complex>::zeros(m, m);
        for r in 0..m {
            u.set(r, r, Complex::ONE);
        }
        let (c, s) = (theta.cos(), theta.sin());
        u.set(p, p, Complex::real(c));
        u.set(q, q, Complex::real(c));
        u.set(q, p, Complex::real(s));
        u.set(p, q, Complex::real(-s));
        self.rotate_orbitals(ctx, state, spins, &u)
    }

    /// Apply `exp(−i·time·D)` for the diagonal operator `operator`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for an operator over another number of
    /// orbitals, a same-spin matrix that is not symmetric, a nonfinite
    /// entry or a nonfinite time; cancellation.
    pub fn evolve_diagonal(
        &self,
        ctx: &Ctx,
        state: &mut State,
        operator: &Diagonal,
        time: f64,
    ) -> Result<()> {
        self.check(state)?;
        diagonal::evolve(
            ctx,
            &self.space,
            &mut state.re,
            &mut state.im,
            operator,
            time,
        )
    }

    /// Apply `exp(−i·time·H)`, `H` the Hamiltonian with its core energy, to
    /// within `tolerance` in the Euclidean norm of the state
    /// ([`Evolution`] states what that bound covers).
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a Hamiltonian of another sector, a
    /// nonfinite time or a tolerance outside `[1e-14, 1]`;
    /// [`QError::Unsupported`] when the expansion needs more than
    /// [`MAX_TERMS`] terms; [`QError::MemoryExceeded`] when the forty bytes
    /// a determinant of [`Self::evolution_bytes`] do not fit;
    /// [`QError::Numeric`] for a state that came out nonfinite;
    /// cancellation.
    pub fn evolve(
        &self,
        ctx: &Ctx,
        state: &mut State,
        h: &Hamiltonian,
        time: f64,
        tolerance: f64,
    ) -> Result<Evolution> {
        self.check(state)?;
        self.check_hamiltonian(h)?;
        let _memory = Reservation::new(ctx, self.evolution_bytes())?;
        evolution::evolve(ctx, h, &mut state.re, &mut state.im, time, tolerance)
    }

    /// Bytes [`Self::evolve`] holds beside the state and the tables while
    /// it runs: five real vectors, `40·D`.
    #[must_use]
    pub fn evolution_bytes(&self) -> u64 {
        40 * self.space.dimension() as u64
    }

    /// `⟨ψ|H|ψ⟩ / ⟨ψ|ψ⟩`, the core energy included.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a Hamiltonian or a state of another
    /// sector; [`QError::MemoryExceeded`] for the one vector of scratch;
    /// [`QError::Numeric`] for a state of zero or nonfinite norm;
    /// cancellation.
    pub fn energy(&self, ctx: &Ctx, state: &State, h: &Hamiltonian) -> Result<f64> {
        self.check(state)?;
        self.check_hamiltonian(h)?;
        let d = self.space.dimension();
        let _memory = Reservation::new(ctx, 8 * d as u64)?;
        let mut scratch = vec![0.0; d];
        h.tables.apply(ctx, &state.re, &mut scratch)?;
        let mut value = dot(&state.re, &scratch);
        if state.im.iter().any(|&v| v != 0.0) {
            h.tables.apply(ctx, &state.im, &mut scratch)?;
            value += dot(&state.im, &scratch);
        }
        let norm = state.norm_squared();
        let energy = value / norm + h.core_energy();
        if energy.is_finite() {
            Ok(energy)
        } else {
            Err(QError::Numeric {
                operation: "sector::energy".into(),
                message: format!("the squared norm is {norm} and the expectation value {value}"),
            })
        }
    }

    /// The one-particle density by spin, alpha then beta:
    /// `D[i, j] = ⟨a†_jσ a_iσ⟩`, Hermitian, with trace `N_σ` for a
    /// normalised state — the convention of
    /// `qemicore_corr::casci::one_particle_density`, complex because the
    /// state is.
    ///
    /// # Errors
    /// A state of another sector; [`QError::MemoryExceeded`] for the
    /// accumulators; cancellation.
    pub fn one_particle_density(&self, ctx: &Ctx, state: &State) -> Result<[Matrix<Complex>; 2]> {
        self.check(state)?;
        density::one_body(ctx, &self.space, &state.re, &state.im)
    }

    /// The spin-summed two-particle density
    /// `Γ[t, u, v, w] = Σ_στ ⟨a†_tσ a†_vτ a_wτ a_uσ⟩`, flat `m⁴` at
    /// `((t·m + u)·m + v)·m + w` — the convention of
    /// `qemicore_corr::casscf::two_particle_density`, with which
    /// `E = Σ h_pq ⟨E_pq⟩ + ½ Σ (pq|rs) Γ_pqrs`.
    ///
    /// # Errors
    /// As [`Self::one_particle_density`].
    pub fn two_particle_density(&self, ctx: &Ctx, state: &State) -> Result<Vec<Complex>> {
        self.check(state)?;
        density::two_body(ctx, &self.space, &state.re, &state.im)
    }

    /// Draw `shots` determinants from `|c|²` without disturbing the state;
    /// each is a basis-state index of the Jordan–Wigner register.
    ///
    /// One draw per shot from a stream seeded with `seed`, inverted through
    /// the cumulative distribution summed serially in ascending order of
    /// that index: the discipline of `Statevector::sample`, whose outcomes
    /// these are for a state with the same amplitudes.
    ///
    /// # Errors
    /// [`QError::MemoryExceeded`] for the eight bytes a determinant of the
    /// cumulative table or the sixteen a shot; [`QError::Numeric`] for a
    /// state of zero or nonfinite norm; cancellation.
    pub fn sample(&self, ctx: &Ctx, state: &State, shots: usize, seed: u64) -> Result<Vec<u64>> {
        self.check(state)?;
        ctx.check_cancelled()?;
        let d = self.space.dimension();
        let _memory = Reservation::new(ctx, 8 * d as u64)?;
        admit(ctx, 16 * shots as u64)?;
        let mut cumulative = vec![0.0; d];
        self.space.visit(|index, position, _, _| {
            cumulative[position] =
                state.re[index] * state.re[index] + state.im[index] * state.im[index];
        });
        let mut running = 0.0;
        for value in &mut cumulative {
            running += *value;
            *value = running;
        }
        if !(running > 0.0 && running.is_finite()) {
            return Err(QError::Numeric {
                operation: "sector::sample".into(),
                message: format!("the squared norm is {running}"),
            });
        }
        let mut rng = SplitMix64::new(seed);
        let last = d - 1;
        let mut positions = Vec::with_capacity(shots);
        for shot in 0..shots {
            if shot.is_multiple_of(GRAIN) {
                ctx.check_cancelled()?;
            }
            let r = rng.next_f64() * running;
            positions.push(cumulative.partition_point(|&c| c <= r).min(last));
        }
        drop(cumulative);
        let mut distinct = positions.clone();
        distinct.sort_unstable();
        distinct.dedup();
        let mut words = vec![0_u64; distinct.len()];
        self.space.visit(|_, position, word, _| {
            if let Ok(at) = distinct.binary_search(&position) {
                words[at] = word;
            }
        });
        // Every drawn position is in `distinct`, so the search finds it.
        Ok(positions
            .into_iter()
            .map(|position| distinct.binary_search(&position).map_or(0, |at| words[at]))
            .collect())
    }
}

/// Distinct determinants with their multiplicities, ascending: the counts a
/// sample-based diagonalisation reads.
#[must_use]
pub fn counts(mut samples: Vec<u64>) -> Vec<(u64, u64)> {
    samples.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for sample in samples {
        match out.last_mut() {
            Some((last, count)) if *last == sample => *count += 1,
            _ => out.push((sample, 1)),
        }
    }
    out
}

/// One operation of a program for [`run`].
#[derive(Debug, Clone, PartialEq)]
pub enum Step {
    /// [`Simulator::rotate_orbitals`] with this unitary.
    Rotate {
        /// The spins it acts on.
        spins: Spins,
        /// `U`, `m × m`.
        unitary: Matrix<Complex>,
    },
    /// [`Simulator::givens`]: `exp(θ (a†_q a_p − a†_p a_q))`.
    Givens {
        /// The spins it acts on.
        spins: Spins,
        /// The first orbital.
        p: usize,
        /// The second orbital.
        q: usize,
        /// The angle `θ`.
        theta: f64,
    },
    /// [`Simulator::evolve_diagonal`]: `exp(−i·time·D)`.
    Diagonal {
        /// `D`.
        operator: Diagonal,
        /// The time.
        time: f64,
    },
    /// [`Simulator::evolve`] under the Hamiltonian the program was given:
    /// `exp(−i·time·H)` to `tolerance`.
    Evolve {
        /// The time.
        time: f64,
        /// The bound on the truncation error of this step.
        tolerance: f64,
    },
}

/// What [`run`] returns.
#[derive(Debug)]
pub struct Output {
    /// The simulator of the sector.
    pub simulator: Simulator,
    /// The Hamiltonian's tables and spectral enclosure.
    pub hamiltonian: Hamiltonian,
    /// The state after every step.
    pub state: State,
    /// `⟨H⟩` of that state, the core energy included.
    pub energy: f64,
    /// `⟨ψ|ψ⟩ − 1` of that state: what rounding and truncation left.
    pub norm_error: f64,
    /// Givens rotations applied, summed over the rotation steps.
    pub rotations: usize,
    /// The report of every [`Step::Evolve`], in order.
    pub evolutions: Vec<Evolution>,
    /// The sum of their truncation bounds: the bound on the distance of
    /// the state from the exact one, in exact arithmetic.
    pub truncation_bound: f64,
}

/// Apply `steps`, in order, to the determinant `start` of `sector` (bit
/// `2p` α and bit `2p + 1` β of orbital `p`) and read the energy of `h` in
/// the state that results.
///
/// # Errors
/// Every refusal of [`Simulator::new`], [`Hamiltonian::new`],
/// [`Simulator::determinant`] and of the method each step names;
/// cancellation.
pub fn run(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    sector: Sector,
    start: u64,
    steps: &[Step],
) -> Result<Output> {
    let ctx = ctx.child("estim/sector");
    ctx.check_cancelled()?;
    let simulator = Simulator::new(&ctx, h.one_body.rows(), sector)?;
    let hamiltonian = Hamiltonian::new(&ctx, h, sector)?;
    let mut state = simulator.determinant(&ctx, start)?;
    let mut rotations = 0;
    let mut evolutions = Vec::new();
    for step in steps {
        ctx.check_cancelled()?;
        match step {
            Step::Rotate { spins, unitary } => {
                rotations += simulator.rotate_orbitals(&ctx, &mut state, *spins, unitary)?;
            }
            Step::Givens { spins, p, q, theta } => {
                rotations += simulator.givens(&ctx, &mut state, *spins, *p, *q, *theta)?;
            }
            Step::Diagonal { operator, time } => {
                simulator.evolve_diagonal(&ctx, &mut state, operator, *time)?;
            }
            Step::Evolve { time, tolerance } => {
                evolutions.push(simulator.evolve(
                    &ctx,
                    &mut state,
                    &hamiltonian,
                    *time,
                    *tolerance,
                )?);
            }
        }
    }
    let energy = simulator.energy(&ctx, &state, &hamiltonian)?;
    let truncation_bound = evolutions.iter().map(|e| e.truncation_bound).sum();
    Ok(Output {
        norm_error: state.norm_squared() - 1.0,
        simulator,
        hamiltonian,
        state,
        energy,
        rotations,
        evolutions,
        truncation_bound,
    })
}

#[cfg(test)]
mod tests {
    use super::dot;

    /// A sum over many grains is the same number on one thread and on
    /// several: the grains are fixed and are added in order.
    #[test]
    fn a_long_dot_product_does_not_depend_on_the_thread_count() {
        let n = 50_000;
        let a: Vec<f64> = (0..n).map(|i| (f64::from(i) * 0.37).sin()).collect();
        let b: Vec<f64> = (0..n).map(|i| (f64::from(i) * 1.13).cos() / 3.0).collect();
        let on = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool")
                .install(|| dot(&a, &b))
        };
        let one = on(1);
        assert_eq!(one.to_bits(), on(3).to_bits());
        assert_eq!(one.to_bits(), on(8).to_bits());
    }
}

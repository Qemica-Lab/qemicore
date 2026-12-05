//! Single-site dynamical mean-field theory for the one-band Hubbard model,
//! with the impurity behind the [`ImpuritySolver`] seam of [`crate::solver`]:
//! the exact diagonalisation of [`crate::active_ed`] by default ([`run`]) —
//! the solver `qemicore_embed::dmft` and the solver registry default to — and
//! any solver, such as a quantum solver through
//! [`crate::solver::AsImpurity`], through [`run_with`].
//!
//! # The loop
//!
//! The lattice is given by its non-interacting local density of states
//! ([`Lattice`]): the semicircle of the Bethe lattice, or any discrete set
//! of weighted levels — a band sampled on a k mesh, the levels of a finite
//! cluster. With `ζ_n = iω_n + μ − Σ(iω_n)` and `ε̄` the mean of the
//! density of states (the lattice's on-site energy), one iteration is
//!
//! 1. solve the Anderson impurity with level `ε̄ − μ`, interaction `U` and
//!    the current bath through the solver: `G_imp(iω_n)`;
//! 2. `Σ = (iω_n + μ − ε̄ − Δ_bath) − G_imp⁻¹`, with `Δ_bath` the bath's own
//!    hybridisation — so that at `U = 0` the self-energy vanishes exactly,
//!    whatever the bath;
//! 3. `G_loc(iω_n) = ∫ D(ε) dε / (ζ_n − ε)`;
//! 4. the new hybridisation `Δ_new = ζ_n − ε̄ − G_loc⁻¹` — on the Bethe
//!    lattice the identical `t² G_loc`, `t = D/2`, which is the form used
//!    there;
//! 5. mix, `Δ_target = α Δ_new + (1 − α) Δ_bath`, and fit a new bath.
//!
//! **Convergence** is declared when three changes between consecutive
//! iterations all fall below [`Settings::tolerance`]: the lattice function,
//! `max_n |G_loc^{(k)}(iω_n) − G_loc^{(k−1)}(iω_n)|`; the bath, measured by
//! the hybridisation its parameters define, `max_n |Δ_bath^{(k)}(iω_n) −
//! Δ_bath^{(k−1)}(iω_n)|`; and the energy per site. `G_loc` alone is not
//! enough: at `U = 0` the self-energy vanishes whatever the bath, so `G_loc`
//! is exact from the first iteration while the bath — and the impurity
//! energy computed from it — still remembers where it started (a loop that
//! stopped on `G_loc` alone gave −0.4020 or −0.3969 on the `D = 1` Bethe
//! lattice depending on the starting bath). The bath is compared through
//! `Δ_bath` rather than through `(ε_l, V_l)` directly because a level whose
//! coupling vanishes has an energy nothing depends on, which may drift
//! without changing anything. Every number reported comes from the last
//! impurity solve and the lattice function built from it. A run that reaches
//! [`Settings::max_iterations`] is returned with [`Dmft::converged`] false
//! and its last changes, not as a converged result.
//!
//! # The energy uncertainty
//!
//! [`Dmft::energy_uncertainty`] is the linear sum of four measured parts
//! ([`EnergyUncertainty`]), none of them a bound:
//!
//! - **convergence**: the last energy change carried to the fixed point of a
//!   loop contracting by `1 − α` per iteration, `|ΔE| (1 − α)/α` — the exact
//!   rate at `U = 0`, an estimate elsewhere;
//! - **discretisation**: `|E_kin − E_kin^lattice|`, the impurity's kinetic
//!   energy against the lattice's for the same self-energy,
//!   `E_kin^lattice = (4/β) Σ_n Re[Δ_new(iω_n) G_loc(iω_n)]` (both spins),
//!   with the leading tail `−var/ω_n²` beyond the grid summed in closed form
//!   through the trigamma function. A few bath poles cannot reproduce a
//!   continuous `Δ`; this is that error, and at `U = 0` it is all of it (with
//!   three bath sites on the `D = 1` Bethe lattice, 0.036 against the closed
//!   form `−4D/3π`);
//! - **truncation**: the change of `E_kin^lattice` when only the first half
//!   of the frequencies is summed, tail still added — the error of the
//!   truncated sum and, at the fictitious `β`, of the Matsubara sum standing
//!   for the zero-temperature integral;
//! - **occupation**: `|ε̄| |⟨n⟩_imp − n^lattice|`, the error the term `ε̄ ⟨n⟩`
//!   takes from a discrete bath, with
//!   `n^lattice = 1 + (4/β) Σ_n Re G_loc(iω_n)` (both spins) and the tail
//!   `Re G_loc ≈ −a/ω_n²` beyond the grid summed in closed form, `a` read
//!   from the last frequency. Zero for a band whose mean level is zero.
//!
//! # The bath fit
//!
//! The bath `(ε_l, V_l)` minimises
//!
//! ```text
//! χ² = Σ_{n < N_fit} |Δ_target(iω_n) − Σ_l V_l²/(iω_n − ε_l)|² / ω_n
//!      / Σ_{n < N_fit} 1/ω_n
//! ```
//!
//! over the first [`Settings::fit_frequencies`] frequencies — the weight
//! `1/ω_n` favours the low frequencies that decide the quasiparticle weight
//! — by Levenberg–Marquardt with the analytic Jacobian, started from the
//! previous bath. [`Dmft::fit_residual`] is `√χ²` of the last fit. A target
//! that is identically zero (the atomic limit) is fitted exactly by `V = 0`.
//!
//! # Outputs
//!
//! `G_imp`, `G_loc` and `Σ` on the grid; the quasiparticle weight from the
//! lowest frequency, `Z = [1 − Im Σ(iω₀)/ω₀]⁻¹`, which depends on the
//! fictitious `β` and is a Matsubara estimate, not a derivative on the real
//! axis; the impurity double occupancy; the kinetic energy per site as half
//! the impurity's hybridisation energy `⟨Σ_lσ V_l (d†a + a†d)⟩ = 2·2T Σ_n Δ G`
//! — the lattice kinetic energy `2T Σ_n Σ_k (ε_k − ε̄) G_k`, measured from the
//! mean level, when the bath reproduces the self-consistent `Δ`, by the
//! identity `Σ_k (ε_k − ε̄) G_k = Δ G_loc` (from `Σ_k ε_k G_k = ζ G_loc − 1`
//! and `Δ = ζ − ε̄ − G_loc⁻¹`); the half is the bond shared by two sites — and
//! the energy per site `E_kin + U ⟨n↑n↓⟩`.
//!
//! **The energy per site** is that of the lattice as given,
//! `E_kin + U ⟨n↑n↓⟩ + ε̄ ⟨n⟩`: the kinetic energy about the mean level, the
//! interaction, and the mean level times the impurity's occupation. On the
//! Bethe lattice and on any band whose mean level is zero the last term
//! vanishes. (Until 2026-11-30 it was left out and the energy was the one
//! measured from the on-site level, which differs for
//! [`Lattice::from_tight_binding`] of a real band or a supplied level list
//! with `ε̄ ≠ 0`; this paragraph also gave the identity above as
//! `Σ_k ε_k G_k = Δ G_loc`, which holds only for `ε̄ = 0`.)
//!
//! The mismatch `max_n |G_imp − G_loc|` measures how far the discrete bath is
//! from the self-consistent one, and is reported.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{complex::Complex, linalg::eigh};
use serde::{Deserialize, Serialize};

use crate::{
    CMatrix,
    fock::inverse,
    hubbard::Cluster,
    interpolate::{TightBinding, hamiltonian},
    linear::{invalid, unsupported},
    solver::{self, ImpurityModel, ImpuritySolver},
};

/// Most bath sites [`Settings`] and a [`Bath`] accept.
pub const MAX_BATH_SITES: usize = 5;

/// Most Matsubara frequencies [`Settings`] accepts.
pub const MAX_FREQUENCIES: usize = 4096;

/// A discrete bath.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bath {
    /// Levels `ε_l`, measured from the chemical potential.
    pub energies: Vec<f64>,
    /// Couplings `V_l` to the impurity.
    pub couplings: Vec<f64>,
}

impl Bath {
    /// Check shape, finiteness and the ceiling.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for mismatched lengths or
    /// nonfinite values; [`qemicore_common::QError::Unsupported`] above
    /// [`MAX_BATH_SITES`].
    pub fn validate(&self) -> Result<()> {
        if self.energies.len() != self.couplings.len() {
            return Err(invalid(
                "impurity.bath",
                "one coupling per bath level is required",
            ));
        }
        if self.energies.len() > MAX_BATH_SITES {
            return Err(unsupported(
                format!("a bath of {} sites", self.energies.len()),
                "the exact-diagonalisation solver accepts at most 5 bath sites",
            ));
        }
        if self
            .energies
            .iter()
            .chain(&self.couplings)
            .any(|x| !x.is_finite())
        {
            return Err(invalid("impurity.bath", "bath parameters must be finite"));
        }
        Ok(())
    }

    /// Number of bath sites.
    #[must_use]
    pub fn len(&self) -> usize {
        self.energies.len()
    }

    /// Whether the bath has no sites.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.energies.is_empty()
    }
}

/// `Δ(iω) = Σ_l V_l² / (iω − ε_l)` at each frequency.
#[must_use]
pub fn hybridisation(bath: &Bath, frequencies: &[f64]) -> Vec<Complex> {
    frequencies
        .iter()
        .map(|&w| {
            bath.energies
                .iter()
                .zip(&bath.couplings)
                .fold(Complex::ZERO, |s, (e, v)| {
                    s + inverse(Complex::new(-e, w)).scale(v * v)
                })
        })
        .collect()
}

/// The Matsubara grid `ω_n = (2n + 1)π/β`, `n = 0 … count − 1`.
fn matsubara(beta: f64, count: usize) -> Result<Vec<f64>> {
    if !(beta.is_finite() && beta > 0.0) {
        return Err(invalid("impurity.beta", "β must be positive and finite"));
    }
    if count == 0 {
        return Err(invalid("impurity.frequencies", "at least one frequency"));
    }
    if count > MAX_FREQUENCIES {
        return Err(unsupported(
            format!("{count} Matsubara frequencies"),
            "at most 4096",
        ));
    }
    Ok((0..count)
        .map(|n| (2.0 * n as f64 + 1.0) * std::f64::consts::PI / beta)
        .collect())
}

/// Most levels a discrete density of states may hold.
pub const MAX_LEVELS: usize = 1_000_000;

/// Largest Levenberg–Marquardt iteration count of one bath fit.
pub const FIT_ITERATIONS: usize = 2000;

/// The lattice, through its non-interacting local density of states.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Lattice {
    /// The Bethe lattice of infinite coordination: the semicircle of
    /// half-bandwidth `D`, `D(ε) = 2√(D² − ε²)/(πD²)`, hopping `t = D/2`.
    Bethe {
        /// Half-bandwidth `D ≥ 0`; `D = 0` is the atomic limit.
        half_bandwidth: f64,
    },
    /// Weighted levels: `D(ε) = Σ_k w_k δ(ε − ε_k)`, weights summing to one.
    Discrete {
        /// Levels `ε_k`.
        energies: Vec<f64>,
        /// Weights `w_k ≥ 0`, summing to one.
        weights: Vec<f64>,
    },
}

fn sqrt(z: Complex) -> Complex {
    let r = z.abs();
    let re = (0.5 * (r + z.re)).max(0.0).sqrt();
    let im = (0.5 * (r - z.re)).max(0.0).sqrt();
    Complex::new(re, if z.im < 0.0 { -im } else { im })
}

impl Lattice {
    /// Check the lattice.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for a negative or nonfinite
    /// half-bandwidth, mismatched or empty levels, negative or nonfinite
    /// weights, or weights not summing to one within `1e-12`;
    /// [`qemicore_common::QError::Unsupported`] above [`MAX_LEVELS`].
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Bethe { half_bandwidth } => {
                if !(half_bandwidth.is_finite() && *half_bandwidth >= 0.0) {
                    return Err(invalid(
                        "dmft.lattice.half_bandwidth",
                        "D must be finite and nonnegative",
                    ));
                }
            }
            Self::Discrete { energies, weights } => {
                if energies.is_empty() || energies.len() != weights.len() {
                    return Err(invalid(
                        "dmft.lattice.levels",
                        "one weight per level, at least one level",
                    ));
                }
                if energies.len() > MAX_LEVELS {
                    return Err(unsupported(
                        format!("{} levels", energies.len()),
                        "at most 1000000 levels",
                    ));
                }
                if energies.iter().any(|e| !e.is_finite())
                    || weights.iter().any(|w| !(w.is_finite() && *w >= 0.0))
                {
                    return Err(invalid(
                        "dmft.lattice.levels",
                        "levels must be finite and weights finite and nonnegative",
                    ));
                }
                let total = weights.iter().fold(0.0, |s, w| s + w);
                if (total - 1.0).abs() > 1e-12 {
                    return Err(invalid(
                        "dmft.lattice.weights",
                        format!("weights must sum to one, got {total}"),
                    ));
                }
            }
        }
        Ok(())
    }

    /// The density of states of a finite cluster: the eigenvalues of its
    /// hopping matrix, each of weight `1/N`.
    ///
    /// # Errors
    /// As [`Cluster::validate`]; eigensolver failures and cancellation.
    pub fn from_cluster(ctx: &Ctx, cluster: &Cluster) -> Result<Self> {
        cluster.validate()?;
        let n = cluster.sites;
        let k = cluster.hopping_matrix();
        let matrix = qemicore_tensor::dense::Matrix::from_col_major(n, n, k)?;
        let (energies, _) = eigh(ctx, &matrix)?;
        Ok(Self::Discrete {
            energies,
            weights: vec![1.0 / n as f64; n],
        })
    }

    /// The band of a one-orbital tight-binding model sampled on the
    /// Γ-centred `mesh`, each point of weight `1/N_k`.
    ///
    /// # Errors
    /// [`qemicore_common::QError::Unsupported`] for more than one orbital
    /// (multi-orbital DMFT is not implemented) or more than [`MAX_LEVELS`]
    /// points; [`qemicore_common::QError::InvalidInput`] for an empty mesh,
    /// a malformed model or a non-real `H(k)`; cancellation.
    pub fn from_tight_binding(ctx: &Ctx, model: &TightBinding, mesh: [usize; 3]) -> Result<Self> {
        model.validate()?;
        if model.wannier != 1 {
            return Err(unsupported(
                format!("DMFT on a {}-orbital model", model.wannier),
                "only single-orbital DMFT is implemented",
            ));
        }
        let points = mesh.iter().try_fold(1_usize, |p, &m| p.checked_mul(m));
        let Some(points) = points.filter(|&p| p > 0) else {
            return Err(invalid(
                "dmft.mesh",
                "every mesh dimension must be positive",
            ));
        };
        if points > MAX_LEVELS {
            return Err(unsupported(
                format!("a mesh of {points} points"),
                "at most 1000000 points",
            ));
        }
        let mut energies = Vec::with_capacity(points);
        for i in 0..mesh[0] {
            ctx.check_cancelled()?;
            for j in 0..mesh[1] {
                for l in 0..mesh[2] {
                    let k = [
                        i as f64 / mesh[0] as f64,
                        j as f64 / mesh[1] as f64,
                        l as f64 / mesh[2] as f64,
                    ];
                    let h: CMatrix = hamiltonian(model, k);
                    let e = h.get(0, 0);
                    if e.im.abs() > 1e-10 * e.re.abs().max(1.0) {
                        return Err(invalid(
                            "dmft.lattice",
                            "H(k) of a one-orbital model must be real",
                        ));
                    }
                    energies.push(e.re);
                }
            }
        }
        Ok(Self::Discrete {
            energies,
            weights: vec![1.0 / points as f64; points],
        })
    }

    /// Mean `ε̄` and variance of the density of states.
    #[must_use]
    pub fn moments(&self) -> (f64, f64) {
        match self {
            Self::Bethe { half_bandwidth } => (0.0, 0.25 * half_bandwidth * half_bandwidth),
            Self::Discrete { energies, weights } => {
                let mean = energies
                    .iter()
                    .zip(weights)
                    .fold(0.0, |s, (e, w)| s + e * w);
                let var = energies
                    .iter()
                    .zip(weights)
                    .fold(0.0, |s, (e, w)| s + w * (e - mean) * (e - mean));
                (mean, var)
            }
        }
    }

    /// `∫ D(ε) dε / (ζ − ε)`.
    #[must_use]
    pub fn local_green(&self, zeta: Complex) -> Complex {
        match self {
            Self::Bethe { half_bandwidth } => {
                let d = *half_bandwidth;
                if d == 0.0 {
                    return inverse(zeta);
                }
                // G = 2/(ζ + w), w = ±√(ζ² − D²) on the branch with w ~ ζ, so
                // that G ~ 1/ζ and no cancellation occurs.
                let mut w = sqrt(zeta * zeta - Complex::real(d * d));
                if w.re * zeta.re + w.im * zeta.im < 0.0 {
                    w = Complex::ZERO - w;
                }
                inverse(zeta + w).scale(2.0)
            }
            Self::Discrete { energies, weights } => energies
                .iter()
                .zip(weights)
                .fold(Complex::ZERO, |s, (e, w)| {
                    s + inverse(zeta - Complex::real(*e)).scale(*w)
                }),
        }
    }

    /// The hybridisation that makes the impurity reproduce `g = G_loc(ζ)`.
    fn hybridisation(&self, zeta: Complex, g: Complex) -> Complex {
        match self {
            Self::Bethe { half_bandwidth } => g.scale(0.25 * half_bandwidth * half_bandwidth),
            Self::Discrete { .. } => {
                let (mean, _) = self.moments();
                zeta - Complex::real(mean) - inverse(g)
            }
        }
    }
}

/// Controls of a DMFT run. Energies in the lattice's unit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    /// On-site interaction `U`.
    pub u: f64,
    /// Chemical potential `μ`; half filling of a particle–hole symmetric
    /// density of states is `μ = ε̄ + U/2`.
    pub mu: f64,
    /// Fictitious inverse temperature of the Matsubara grid.
    pub beta: f64,
    /// Number of positive Matsubara frequencies.
    pub frequencies: usize,
    /// Number of the lowest frequencies the bath is fitted on.
    pub fit_frequencies: usize,
    /// Bath sites, 1 to [`MAX_BATH_SITES`]. At half filling an odd
    /// count (an even number of orbitals, a singlet impurity ground state)
    /// is the better choice: with an even count the impurity and bath hold an
    /// odd number of electrons, a spin is left unscreened, and the metal is
    /// lost at smaller `U`.
    pub bath_sites: usize,
    /// Weight `α` of the new hybridisation in the mixing, in `(0, 1]`.
    pub mixing: f64,
    /// Convergence threshold, applied to each of `max_n |ΔG_loc(iω_n)|`,
    /// `max_n |ΔΔ_bath(iω_n)|` and `|ΔE|` between consecutive iterations.
    pub tolerance: f64,
    /// Most iterations.
    pub max_iterations: usize,
    /// Starting bath; when absent, levels spread symmetrically over
    /// `±2√var` (`±1` for a zero variance) around zero and couplings
    /// `V_l = √(var/N_b)`, which reproduce the high-frequency tail of `Δ`.
    pub initial_bath: Option<Bath>,
}

impl Settings {
    /// Defaults for interaction `u` and chemical potential `mu`.
    #[must_use]
    pub fn new(u: f64, mu: f64) -> Self {
        Self {
            u,
            mu,
            beta: 100.0,
            frequencies: 256,
            fit_frequencies: 64,
            bath_sites: 3,
            mixing: 0.5,
            tolerance: 1e-6,
            max_iterations: 100,
            initial_bath: None,
        }
    }

    fn validate(&self) -> Result<()> {
        if !(self.u.is_finite() && self.mu.is_finite()) {
            return Err(invalid("dmft.settings", "U and μ must be finite"));
        }
        if self.bath_sites == 0 || self.bath_sites > MAX_BATH_SITES {
            return Err(unsupported(
                format!("{} bath sites", self.bath_sites),
                "1 to 5 bath sites",
            ));
        }
        if self.fit_frequencies == 0 || self.fit_frequencies > self.frequencies {
            return Err(invalid(
                "dmft.settings.fit_frequencies",
                "between one and the number of frequencies",
            ));
        }
        if self.fit_frequencies < self.bath_sites {
            return Err(invalid(
                "dmft.settings.fit_frequencies",
                "at least as many fit frequencies as bath sites (2N_b real equations for 2N_b parameters)",
            ));
        }
        if !(self.mixing > 0.0 && self.mixing <= 1.0) {
            return Err(invalid("dmft.settings.mixing", "α must lie in (0, 1]"));
        }
        if !(self.tolerance.is_finite() && self.tolerance > 0.0) {
            return Err(invalid("dmft.settings.tolerance", "must be positive"));
        }
        if self.max_iterations == 0 {
            return Err(invalid("dmft.settings.max_iterations", "at least one"));
        }
        if let Some(bath) = &self.initial_bath {
            bath.validate()?;
            if bath.len() != self.bath_sites {
                return Err(invalid(
                    "dmft.settings.initial_bath",
                    "the starting bath must have bath_sites sites",
                ));
            }
        }
        Ok(())
    }
}

/// What a DMFT run cost.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Cost {
    /// Self-consistency iterations.
    pub iterations: u64,
    /// Impurity solves.
    pub impurity_solves: u64,
    /// Largest sector a Lanczos run worked in.
    pub largest_dimension: u64,
    /// Applications of an impurity `H` to a vector, over the run.
    pub matvecs: u64,
    /// Lanczos runs over the run.
    pub lanczos_runs: u64,
    /// Levenberg–Marquardt iterations over every bath fit.
    pub fit_iterations: u64,
}

/// The result of a DMFT run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Dmft {
    /// Whether the convergence criterion was met.
    pub converged: bool,
    /// `max_n |ΔG_loc|` of every iteration (the first is infinite).
    pub history: Vec<f64>,
    /// `max_n |ΔΔ_bath(iω_n)|`, the change of the bath between consecutive
    /// iterations measured by the hybridisation it defines, of every
    /// iteration (the first is infinite).
    pub bath_history: Vec<f64>,
    /// `|ΔE|` of the energy per site of every iteration (the first is
    /// infinite).
    pub energy_history: Vec<f64>,
    /// The Matsubara frequencies.
    pub frequencies: Vec<f64>,
    /// `G_imp(iω_n)` as `[re, im]`.
    pub impurity_green: Vec<[f64; 2]>,
    /// `G_loc(iω_n)` as `[re, im]`.
    pub local_green: Vec<[f64; 2]>,
    /// `Σ(iω_n)` as `[re, im]`.
    pub self_energy: Vec<[f64; 2]>,
    /// `Z = [1 − Im Σ(iω₀)/ω₀]⁻¹`.
    pub quasiparticle_weight: f64,
    /// `⟨n↑ n↓⟩` of the impurity.
    pub double_occupancy: f64,
    /// `⟨n↑ + n↓⟩` of the impurity.
    pub occupation: f64,
    /// Kinetic energy per site, measured from the mean level `ε̄`, as half the
    /// impurity's hybridisation energy.
    pub kinetic_energy: f64,
    /// Kinetic energy per site from the lattice side,
    /// `(4/β) Σ_n Re[Δ_new G_loc]` with the `−var/ω²` tail summed in closed
    /// form: what the kinetic energy is for the self-energy found, whatever
    /// the bath.
    pub lattice_kinetic_energy: f64,
    /// `kinetic_energy + U · double_occupancy + ε̄ · occupation`, with `ε̄`
    /// the mean level of the density of states: the energy per site of the
    /// lattice as given.
    pub energy_per_site: f64,
    /// The stated uncertainty of [`Dmft::energy_per_site`]: the sum of the
    /// parts in [`Dmft::uncertainty`].
    pub energy_uncertainty: f64,
    /// The parts of [`Dmft::energy_uncertainty`].
    pub uncertainty: EnergyUncertainty,
    /// `max_n |G_imp − G_loc|`: how far the discrete bath is from the
    /// self-consistent hybridisation.
    pub bath_mismatch: f64,
    /// The last bath.
    pub bath: Bath,
    /// `√χ²` of the last fit.
    pub fit_residual: f64,
    /// Degeneracy of the last impurity ground state.
    pub degeneracy: usize,
    /// What it cost.
    pub cost: Cost,
}

/// The parts of the energy uncertainty of a DMFT run, each nonnegative and
/// in the lattice's energy unit; they are added linearly.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct EnergyUncertainty {
    /// The last energy change carried to the fixed point of a loop that
    /// contracts by `1 − α` per iteration: `|ΔE| (1 − α)/α`.
    pub convergence: f64,
    /// `|E_kin − E_kin^lattice|`: how far the discrete bath's kinetic energy
    /// is from the lattice's for the same self-energy. It is the error of
    /// representing `Δ` by a few poles, and at `U = 0` the whole error.
    pub discretisation: f64,
    /// The change of the lattice kinetic energy when its Matsubara sum keeps
    /// only the first half of the frequencies (tail still added): an
    /// estimate of the error of the truncated, tail-corrected sum.
    pub truncation: f64,
    /// `|ε̄| |⟨n⟩_imp − n^lattice|`: what the term `ε̄ ⟨n⟩` of the energy takes
    /// from the impurity's occupation differing from the lattice's for the
    /// same self-energy. Zero for a band whose mean level is zero, and absent
    /// from results written before the term was.
    #[serde(default)]
    pub occupation: f64,
}

impl EnergyUncertainty {
    /// The parts added linearly.
    #[must_use]
    pub fn total(&self) -> f64 {
        self.convergence + self.discretisation + self.truncation + self.occupation
    }
}

/// The lattice occupation per site, both spins, from the first `count`
/// frequencies: `1 + (4/β) Σ_{n<N} Re G_loc(iω_n) − a (β/π²) ψ′(N + ½)`, the
/// last term being `(4/β) Σ_{n≥N}` of the tail `Re G_loc ≈ −a/ω_n²`, with `a`
/// read from the last frequency kept.
fn lattice_occupation(green: &[Complex], frequencies: &[f64], beta: f64, count: usize) -> f64 {
    let count = count.min(green.len()).min(frequencies.len());
    if count == 0 {
        return 1.0;
    }
    let sum = green.iter().take(count).fold(0.0, |s, g| s + g.re);
    let last = frequencies[count - 1];
    let a = -green[count - 1].re * last * last;
    let tail =
        -a * beta / (std::f64::consts::PI * std::f64::consts::PI) * trigamma(count as f64 + 0.5);
    1.0 + 4.0 / beta * sum + tail
}

/// `ψ′(x)`, the trigamma function, for `x > 0`: the recurrence
/// `ψ′(x) = ψ′(x + 1) + 1/x²` up to `x ≥ 10`, then the asymptotic series
/// through `x⁻⁹`, whose next term is below `1e-12` there.
fn trigamma(mut x: f64) -> f64 {
    let mut s = 0.0;
    while x < 10.0 {
        s += 1.0 / (x * x);
        x += 1.0;
    }
    let r = 1.0 / x;
    let r2 = r * r;
    s + r + 0.5 * r2 + r * r2 * (1.0 / 6.0 - r2 * (1.0 / 30.0 - r2 * (1.0 / 42.0 - r2 / 30.0)))
}

/// The lattice kinetic energy per site, both spins, from the first `count`
/// frequencies: `(4/β) Σ_{n<N} Re[Δ G] − var (β/π²) ψ′(N + ½)`, the second
/// term being `(4/β) Σ_{n≥N}` of the leading tail `Re[Δ G] ≈ −var/ω_n²`
/// (`Δ ≈ var/iω` and `G ≈ 1/iω` at large `ω`, for any self-energy).
fn lattice_kinetic_energy(
    delta: &[Complex],
    green: &[Complex],
    variance: f64,
    beta: f64,
    count: usize,
) -> f64 {
    let sum = delta
        .iter()
        .zip(green)
        .take(count)
        .fold(0.0, |s, (d, g)| s + (*d * *g).re);
    let tail = -variance * beta / (std::f64::consts::PI * std::f64::consts::PI)
        * trigamma(count as f64 + 0.5);
    4.0 / beta * sum + tail
}

fn initial_bath(sites: usize, variance: f64) -> Bath {
    let spread = if variance > 0.0 {
        2.0 * variance.sqrt()
    } else {
        1.0
    };
    let energies = (0..sites)
        .map(|l| spread * (2.0 * l as f64 - (sites as f64 - 1.0)) / sites as f64)
        .collect();
    let couplings = vec![(variance / sites as f64).sqrt(); sites];
    Bath {
        energies,
        couplings,
    }
}

/// Solve `a x = b` (dense, row-major `n × n`) by Gaussian elimination with
/// partial pivoting; `None` when singular.
fn solve(mut a: Vec<f64>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let pivot =
            (col..n).max_by(|&i, &j| a[i * n + col].abs().total_cmp(&a[j * n + col].abs()))?;
        if a[pivot * n + col] == 0.0 {
            return None;
        }
        if pivot != col {
            for k in 0..n {
                a.swap(col * n + k, pivot * n + k);
            }
            b.swap(col, pivot);
        }
        for row in col + 1..n {
            let f = a[row * n + col] / a[col * n + col];
            for k in col..n {
                a[row * n + k] -= f * a[col * n + k];
            }
            b[row] -= f * b[col];
        }
    }
    for col in (0..n).rev() {
        let mut s = b[col];
        for k in col + 1..n {
            s -= a[col * n + k] * b[k];
        }
        b[col] = s / a[col * n + col];
    }
    b.iter().all(|x| x.is_finite()).then_some(b)
}

/// The weighted distance `χ²` of a bath from the target.
fn chi2(bath: &Bath, target: &[Complex], frequencies: &[f64]) -> f64 {
    let delta = hybridisation(bath, frequencies);
    let (mut s, mut norm) = (0.0, 0.0);
    for ((d, t), w) in delta.iter().zip(target).zip(frequencies) {
        s += (*d - *t).norm_sqr() / w;
        norm += 1.0 / w;
    }
    s / norm
}

/// Fit a bath to `target` on `frequencies` by Levenberg–Marquardt from
/// `start`. Returns the bath, `√χ²` and the iteration count.
fn fit(start: &Bath, target: &[Complex], frequencies: &[f64]) -> (Bath, f64, u64) {
    if target.iter().all(|t| t.re == 0.0 && t.im == 0.0) {
        let bath = Bath {
            energies: start.energies.clone(),
            couplings: vec![0.0; start.len()],
        };
        return (bath, 0.0, 0);
    }
    let nb = start.len();
    let np = 2 * nb;
    let norm = frequencies.iter().fold(0.0, |s, w| s + 1.0 / w);
    let mut bath = start.clone();
    let mut current = chi2(&bath, target, frequencies);
    let mut lambda = 1e-3;
    let mut iterations = 0;
    for _ in 0..FIT_ITERATIONS {
        iterations += 1;
        // Normal equations of the weighted residual r_n = Δ_bath − Δ_target.
        let mut a = vec![0.0; np * np];
        let mut g = vec![0.0; np];
        for (&w, t) in frequencies.iter().zip(target) {
            let weight = 1.0 / (w * norm);
            let mut jac = vec![Complex::ZERO; np];
            let mut delta = Complex::ZERO;
            for l in 0..nb {
                let inv = inverse(Complex::new(-bath.energies[l], w));
                let v = bath.couplings[l];
                delta += inv.scale(v * v);
                jac[l] = (inv * inv).scale(v * v);
                jac[nb + l] = inv.scale(2.0 * v);
            }
            let r = delta - *t;
            for p in 0..np {
                g[p] += weight * (jac[p].re * r.re + jac[p].im * r.im);
                for q in 0..np {
                    a[p * np + q] += weight * (jac[p].re * jac[q].re + jac[p].im * jac[q].im);
                }
            }
        }
        let trace = (0..np).fold(0.0, |s, p| s + a[p * np + p]);
        let floor = 1e-14 * trace.max(f64::MIN_POSITIVE);
        let mut accepted = false;
        while lambda < 1e12 {
            let mut damped = a.clone();
            for p in 0..np {
                damped[p * np + p] += lambda * (a[p * np + p] + floor);
            }
            let rhs: Vec<f64> = g.iter().map(|x| -x).collect();
            if let Some(step) = solve(damped, rhs) {
                let trial = Bath {
                    energies: (0..nb).map(|l| bath.energies[l] + step[l]).collect(),
                    couplings: (0..nb).map(|l| bath.couplings[l] + step[nb + l]).collect(),
                };
                let value = chi2(&trial, target, frequencies);
                if value.is_finite() && value < current {
                    let relative = (current - value) / current.max(f64::MIN_POSITIVE);
                    bath = trial;
                    current = value;
                    lambda = (lambda / 3.0).max(1e-12);
                    accepted = true;
                    if relative < 1e-12 {
                        lambda = 1e12;
                    }
                    break;
                }
            }
            lambda *= 4.0;
        }
        if !accepted || lambda >= 1e12 {
            break;
        }
    }
    for v in &mut bath.couplings {
        *v = v.abs();
    }
    (bath, current.sqrt(), iterations)
}

fn max_difference(a: &[Complex], b: &[Complex]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((*x - *y).abs()))
}

/// Run single-site DMFT with the default impurity solver,
/// [`crate::active_ed::ExactDiagonalisation`]: the solver
/// `qemicore_embed::dmft` and the solver registry default to.
///
/// Until 2026-10-18 the default was a Hubbard-only Fock-space solver with
/// deflation; the two agreed to `4e-9` relative on the tests' loops, and it
/// was removed on 2026-11-18.
///
/// # Errors
/// As [`run_with`].
pub fn run(ctx: &Ctx, lattice: &Lattice, settings: &Settings) -> Result<Dmft> {
    run_with(
        ctx,
        lattice,
        settings,
        &crate::active_ed::ExactDiagonalisation::default(),
    )
}

/// Run single-site DMFT with the impurity solved by `solver`.
///
/// # Errors
/// [`qemicore_common::QError::InvalidInput`] and
/// [`qemicore_common::QError::Unsupported`] for a malformed lattice or
/// settings and above the bath ceiling [`MAX_BATH_SITES`];
/// [`qemicore_common::QError::Numeric`] for a solver that returns a Green's
/// function of the wrong length; whatever the impurity solver returns;
/// [`qemicore_common::QError::Cancelled`].
#[allow(
    clippy::too_many_lines,
    reason = "one loop: the solve, the lattice function, the three convergence measures, then the result"
)]
pub fn run_with(
    ctx: &Ctx,
    lattice: &Lattice,
    settings: &Settings,
    solver: &dyn ImpuritySolver,
) -> Result<Dmft> {
    lattice.validate()?;
    settings.validate()?;
    let frequencies = matsubara(settings.beta, settings.frequencies)?;
    let seam = solver::Matsubara {
        beta: settings.beta,
        count: settings.frequencies,
    };
    let fit_frequencies = &frequencies[..settings.fit_frequencies];
    let (mean, variance) = lattice.moments();
    let mut bath = settings
        .initial_bath
        .clone()
        .unwrap_or_else(|| initial_bath(settings.bath_sites, variance));
    let mut cost = Cost::default();
    let mut history = Vec::new();
    let mut bath_history = Vec::new();
    let mut energy_history = Vec::new();
    let mut previous: Option<Vec<Complex>> = None;
    let mut previous_bath: Option<Vec<Complex>> = None;
    let mut previous_energy: Option<f64> = None;
    let mut fit_residual = f64::NAN;
    loop {
        ctx.check_cancelled()?;
        cost.iterations += 1;
        let model = ImpurityModel {
            level: mean - settings.mu,
            interaction: settings.u,
            bath_levels: bath.energies.clone(),
            bath_couplings: bath.couplings.clone(),
        };
        let solution = solver.solve(&ctx.child("impurity"), &model, seam)?;
        if solution.green.len() != frequencies.len() {
            return Err(qemicore_common::QError::Numeric {
                operation: "wannier/dmft".into(),
                message: format!(
                    "the impurity solver {} returned {} values on a grid of {}",
                    solution.solver,
                    solution.green.len(),
                    frequencies.len()
                ),
            });
        }
        cost.impurity_solves += 1;
        cost.matvecs += solution.matvecs;
        cost.lanczos_runs += solution.lanczos_runs;
        cost.largest_dimension = cost
            .largest_dimension
            .max(u64::try_from(solution.largest_sector).unwrap_or(u64::MAX));
        let g_imp = solution.green.clone();
        let delta_bath = hybridisation(&bath, &frequencies);
        let mut sigma = Vec::with_capacity(frequencies.len());
        let mut g_loc = Vec::with_capacity(frequencies.len());
        let mut delta_new = Vec::with_capacity(frequencies.len());
        for ((&w, g), d) in frequencies.iter().zip(&g_imp).zip(&delta_bath) {
            let g0_inv = Complex::new(settings.mu - mean, w) - *d;
            let s = g0_inv - inverse(*g);
            let zeta = Complex::new(settings.mu, w) - s;
            let local = lattice.local_green(zeta);
            sigma.push(s);
            g_loc.push(local);
            delta_new.push(lattice.hybridisation(zeta, local));
        }
        let change = previous
            .as_ref()
            .map_or(f64::INFINITY, |p| max_difference(p, &g_loc));
        let bath_change = previous_bath
            .as_ref()
            .map_or(f64::INFINITY, |p| max_difference(p, &delta_bath));
        let kinetic = 0.5 * solution.hybridisation_energy;
        // The on-site level's own term, `ε̄ ⟨n⟩`: nothing for a band centred
        // on zero, where the sum is the energy it was before the term.
        let level = if mean == 0.0 {
            0.0
        } else {
            mean * solution.occupation
        };
        let energy = kinetic + settings.u * solution.double_occupancy + level;
        let energy_change = previous_energy.map_or(f64::INFINITY, |e: f64| (energy - e).abs());
        history.push(change);
        bath_history.push(bath_change);
        energy_history.push(energy_change);
        let converged = change < settings.tolerance
            && bath_change < settings.tolerance
            && energy_change < settings.tolerance;
        let last = cost.iterations >= settings.max_iterations as u64;
        ctx.progress(
            Some(cost.iterations),
            Some(change.max(bath_change).max(energy_change)),
            None,
        );
        if converged || last {
            let omega0 = frequencies[0];
            let z = 1.0 / (1.0 - sigma[0].im / omega0);
            let pairs = |v: &[Complex]| v.iter().map(|c| c.to_pair()).collect::<Vec<_>>();
            let lattice_kinetic = lattice_kinetic_energy(
                &delta_new,
                &g_loc,
                variance,
                settings.beta,
                frequencies.len(),
            );
            let half = lattice_kinetic_energy(
                &delta_new[..frequencies.len().div_ceil(2)],
                &g_loc[..frequencies.len().div_ceil(2)],
                variance,
                settings.beta,
                frequencies.len().div_ceil(2),
            );
            let uncertainty = EnergyUncertainty {
                convergence: energy_change * (1.0 - settings.mixing) / settings.mixing,
                discretisation: (kinetic - lattice_kinetic).abs(),
                truncation: (lattice_kinetic - half).abs(),
                occupation: if mean == 0.0 {
                    0.0
                } else {
                    let lattice =
                        lattice_occupation(&g_loc, &frequencies, settings.beta, frequencies.len());
                    mean.abs() * (solution.occupation - lattice).abs()
                },
            };
            return Ok(Dmft {
                converged,
                history,
                bath_history,
                energy_history,
                quasiparticle_weight: z,
                double_occupancy: solution.double_occupancy,
                occupation: solution.occupation,
                kinetic_energy: kinetic,
                lattice_kinetic_energy: lattice_kinetic,
                energy_per_site: energy,
                energy_uncertainty: uncertainty.total(),
                uncertainty,
                bath_mismatch: max_difference(&g_imp, &g_loc),
                impurity_green: pairs(&g_imp),
                local_green: pairs(&g_loc),
                self_energy: pairs(&sigma),
                frequencies,
                bath,
                fit_residual,
                degeneracy: solution.degeneracy,
                cost,
            });
        }
        let target: Vec<Complex> = delta_new
            .iter()
            .zip(&delta_bath)
            .take(settings.fit_frequencies)
            .map(|(n, o)| n.scale(settings.mixing) + o.scale(1.0 - settings.mixing))
            .collect();
        let (next, residual, iterations) = fit(&bath, &target, fit_frequencies);
        cost.fit_iterations += iterations;
        fit_residual = residual;
        bath = next;
        previous = Some(g_loc);
        previous_bath = Some(delta_bath);
        previous_energy = Some(energy);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_semicircle_matches_its_quadrature() {
        // G(ζ) = ∫ D(ε)/(ζ − ε) by the midpoint rule on ε = D cos θ.
        let lattice = Lattice::Bethe {
            half_bandwidth: 1.3,
        };
        for zeta in [
            Complex::new(0.0, 0.05),
            Complex::new(0.4, 0.7),
            Complex::new(-2.0, 0.01),
            Complex::new(0.3, -0.2),
        ] {
            let m = 20000;
            let mut sum = Complex::ZERO;
            for k in 0..m {
                let theta = std::f64::consts::PI * (f64::from(k) + 0.5) / f64::from(m);
                let e = 1.3 * theta.cos();
                // D(ε) dε = (2/π) sin²θ dθ.
                let weight =
                    2.0 / std::f64::consts::PI * theta.sin().powi(2) * std::f64::consts::PI
                        / f64::from(m);
                sum += inverse(zeta - Complex::real(e)).scale(weight);
            }
            let g = lattice.local_green(zeta);
            assert!((g - sum).abs() < 1e-6, "{zeta:?}: {g:?} vs {sum:?}");
        }
    }

    #[test]
    fn a_bath_is_refitted_to_its_own_hybridisation() {
        let frequencies: Vec<f64> = (0..64)
            .map(|n| (2.0 * f64::from(n) + 1.0) * std::f64::consts::PI / 50.0)
            .collect();
        let truth = Bath {
            energies: vec![-0.8, -0.1, 0.3, 1.1],
            couplings: vec![0.3, 0.2, 0.25, 0.4],
        };
        let target = hybridisation(&truth, &frequencies);
        let start = initial_bath(4, 0.3);
        let (bath, residual, _) = fit(&start, &target, &frequencies);
        assert!(residual < 1e-8, "{residual}");
        let mut levels = bath.energies.clone();
        levels.sort_by(f64::total_cmp);
        for (a, b) in levels.iter().zip(&truth.energies) {
            assert!((a - b).abs() < 1e-5, "{levels:?}");
        }
    }
}

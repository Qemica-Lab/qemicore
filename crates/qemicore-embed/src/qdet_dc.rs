//! The exact double counting of quantum defect embedding at the G₀W₀ level
//! (Sheng, Vorwerk, Govoni and Galli 2022), in the orbital space of a
//! reference: shared by the dense-integral module [`crate::qdet`] and the
//! plane-wave pipeline [`crate::qdet_pw`].
//!
//! # What replaces what
//!
//! The Hartree–Fock double counting subtracts from the reference's one-body
//! Hamiltonian `H` the Hartree and exchange terms of the effective
//! interaction on the active density (their Eq. 6). The exact one (their
//! Eq. 26) is derived by taking G₀W₀ as the low-level theory of the whole
//! system and requiring that the same theory applied to the active space
//! alone removes exactly what the active space will generate:
//!
//! ```text
//! t^dc  = V_xc + W^R(ω = 0) ρ^A − i G^R W₀ ,
//! t^eff = H − V_xc − W^R ρ^A + ΔΣ_xc ,        ΔΣ_xc = i G^R W₀ ,
//! ```
//!
//! with `V_xc` the reference's exchange–correlation potential (minus the
//! exchange operator for a Hartree–Fock reference), `W^R` the partially
//! screened interaction of the effective Hamiltonian, `G^R` the reference's
//! Green's function over the orbitals **outside** the active space (their
//! Eq. 27) and `W₀` the fully screened RPA interaction of the reference.
//! `ΔΣ_xc` is the G₀W₀ exchange–correlation self-energy with the sum over
//! intermediate orbitals restricted to the environment.
//!
//! # How `ΔΣ_xc` is evaluated
//!
//! In the reference's own finite orbital space — every transition `i → a` of
//! the computed orbitals, the same space the static screening of
//! [`crate::qdet`] is truncated to — the RPA is solved once in the symmetric
//! form of the fully analytic G₀W₀ (van Setten, Weigend and Evers 2013; the
//! form of `qemicore_corr::gw::exact`),
//!
//! ```text
//! Δ^½ (Δ + 4K) Δ^½ Z_s = Ω_s² Z_s ,     (X + Y)_s = Δ^½ Z_s / √Ω_s ,
//! w^s_pn = √2 Σ_ia (pn|ia) (X + Y)^s_ia ,
//! ```
//!
//! and the frequency convolution is closed-form, with no frequency grid:
//!
//! ```text
//! [ΔΣ_x]_pq    = − Σ_{k ∈ occ ∩ E} (pk|qk) ,
//! [ΔΣ_c]_pq(ω) = Σ_s Σ_{n ∈ E} w^s_pn w^s_qn / (ω − ε_n ± Ω_s) ,
//! ```
//!
//! `+Ω_s` for an occupied `n` and `−Ω_s` for an empty one. At `ω = 0` the
//! pole form of `W₀` is the static RPA interaction of [`crate::qdet`]
//! (tested), so the two share one screening. The static matrix is their
//! Eq. 29,
//!
//! ```text
//! [ΔΣ_c]_pq = ½ [ΔΣ_c,pq(E_p) + ΔΣ_c,pq(E_q)] ,
//! E_p = ε_p + Σ_x,pp + Σ_c,pp(E_p) − V_xc,pp ,
//! ```
//!
//! with `E_p` the G₀W₀ quasiparticle energy of the active orbital `p` from
//! the **whole** self-energy (every `n`). `ω − ε − Σ(ω)` is increasing
//! between two poles and runs from `−∞` to `+∞` there, so every pole-free
//! interval holds exactly one solution, found by bisection, with a weight
//! `Z = 1/(1 − Σ_c′)`; the weights of all solutions sum to one. The
//! quasiparticle is the heaviest solution, found by searching the intervals
//! outwards from `ε_p + Σ_x − V_xc` until one holds more than half the
//! weight (no other can be heavier) or [`QP_MAX_INTERVALS`] have been
//! searched. Its weight is returned: where it is small the orbital has no
//! quasiparticle, its weight is spread over satellites, and Eq. 29 is
//! evaluated at an energy that means little — a measured term of the result.
//!
//! # Limits that hold exactly (and are tested)
//!
//! * Every orbital active: the environment is empty, `ΔΣ_xc = 0`, `W^R = v`,
//!   and `t^eff = H − V_xc − V_H[ρ]` is the bare one-electron Hamiltonian in
//!   the orbital space, so the effective Hamiltonian is the full
//!   Hamiltonian of that space. For a Hartree–Fock reference the two double
//!   countings coincide there; for a Kohn–Sham reference only the exact one
//!   has this limit — the Hartree–Fock form leaves `V_xc − Σ_x` behind.
//! * No interaction: both reduce to `H`.
//!
//! # What is not here
//!
//! The frequency dependence of `W^R` (static, as in the paper); a
//! self-consistent or vertex-corrected low level; transitions to orbitals
//! beyond those of the reference (the same truncation as the screening);
//! any regularisation of `ΔΣ_c` near a pole — the distance of the nearest
//! environment pole from the evaluation energies is returned instead.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use qemicore_tensor::workspace::Reservation;

use crate::linear::{self, mebibytes};

/// Smallest residue `|w^s_pn|²`, in Hartree², at which a pole of the
/// self-energy bounds the interval a quasiparticle energy is sought in.
pub const RESIDUE_FLOOR: f64 = 1e-14;

/// Width of the bracket, relative to `max(1, |E|)`, at which the bisection
/// for a quasiparticle energy stops.
pub const QP_TOLERANCE: f64 = 1e-13;

/// Most bisections of one quasiparticle energy.
pub const QP_MAX_BISECTIONS: u32 = 400;

/// Weight `Z` of a solution of the quasiparticle equation above which the
/// search for the heaviest stops. The weights of all solutions sum to one,
/// so none can outweigh one above a half.
pub const QP_WEIGHT: f64 = 0.5;

/// Most pole-free intervals searched for the quasiparticle of one orbital.
pub const QP_MAX_INTERVALS: usize = 4096;

/// Which double counting is subtracted from the reference's one-body
/// Hamiltonian.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DoubleCounting {
    /// Hartree and exchange of the effective interaction on the active
    /// density (Ma et al. Eq. 11; Sheng et al. Eq. 6).
    #[default]
    HartreeFock,
    /// The exact double counting at the G₀W₀ level (Sheng et al. Eq. 26),
    /// made static at the quasiparticle energies (their Eq. 29).
    ExactG0W0,
}

/// The G₀W₀ quasiparticle energy of one active orbital and its parts, in
/// Hartree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quasiparticle {
    /// Index of the orbital among the reference's.
    pub orbital: usize,
    /// The reference's level `ε`.
    pub reference: f64,
    /// `⟨p|Σ_x|p⟩`, the bare exchange of every occupied orbital.
    pub exchange: f64,
    /// `⟨p|V_xc|p⟩` of the reference.
    pub potential: f64,
    /// `Σ_c,pp(E)` at the quasiparticle energy.
    pub correlation: f64,
    /// The quasiparticle energy `E`.
    pub energy: f64,
    /// `Z = 1/(1 − Σ_c′(E))`, in `(0, 1]`.
    pub renormalisation: f64,
}

/// What the exact double counting was made of, over the active orbitals.
#[derive(Debug, Clone)]
pub struct ExactDoubleCounting {
    /// `V_xc` of the reference.
    pub potential: Matrix<f64>,
    /// `W^R ρ^A`: the Hartree term of the effective interaction on the
    /// active density.
    pub hartree: Matrix<f64>,
    /// `ΔΣ_x`: bare exchange with the occupied orbitals of the environment.
    pub exchange: Matrix<f64>,
    /// `ΔΣ_c`: the static correlation self-energy of the environment's
    /// Green's function with the fully screened interaction (Eq. 29).
    pub correlation: Matrix<f64>,
    /// The quasiparticle energies the correlation was evaluated at, one per
    /// active orbital.
    pub quasiparticles: Vec<Quasiparticle>,
    /// The lowest excitation energy of the reference's direct RPA.
    pub lowest_excitation: f64,
    /// Transitions of the RPA.
    pub transitions: usize,
    /// Smallest distance of a quasiparticle energy from a pole of the
    /// environment's self-energy that carries weight on that orbital;
    /// `None` when the environment is empty.
    pub pole_distance: Option<f64>,
    /// Largest element of the difference between this one-body term and the
    /// one the Hartree–Fock double counting gives for the same interaction.
    pub hartree_fock_difference: f64,
}

impl ExactDoubleCounting {
    /// The smallest quasiparticle weight `Z` among the active orbitals.
    #[must_use]
    pub fn smallest_weight(&self) -> f64 {
        self.quasiparticles
            .iter()
            .fold(1.0_f64, |least, found| least.min(found.renormalisation))
    }
}

/// The reference in its own orbitals, with the integrals the double counting
/// needs. `m` active orbitals, `count` orbitals, `T` transitions.
pub(crate) struct Input<'a> {
    /// Orbitals of the reference.
    pub(crate) count: usize,
    /// Doubly occupied orbitals, the lowest.
    pub(crate) occupied: usize,
    /// The reference's levels.
    pub(crate) energies: &'a [f64],
    /// The active orbitals, ascending.
    pub(crate) active: &'a [usize],
    /// The reference's one-body Hamiltonian over the active orbitals.
    pub(crate) reference: &'a Matrix<f64>,
    /// Its exchange–correlation potential over the active orbitals.
    pub(crate) potential: &'a Matrix<f64>,
    /// The effective interaction `W^R`, flat `m⁴`, chemists' notation.
    pub(crate) interaction: &'a [f64],
    /// Every occupied-to-empty transition `(i, a)`.
    pub(crate) transitions: &'a [(usize, usize)],
    /// `(ia|jb)`, flat `T²`.
    pub(crate) kernel: &'a [f64],
    /// `(ia|pn)` at `(t·m + p)·count + n`, `p` a position among the active
    /// orbitals and `n` any orbital.
    pub(crate) coupling: &'a [f64],
    /// `(pk|qk)` at `(k·m + p)·m + q` for every occupied `k`.
    pub(crate) exchange: &'a [f64],
}

fn numeric(message: String) -> QError {
    QError::Numeric {
        operation: "embed/qdet double counting".into(),
        message,
    }
}

/// The neutral excitations of the reference's direct RPA and the transition
/// amplitudes `w^s_pn` at `(s·m + p)·count + n`.
struct Excitations {
    omegas: Vec<f64>,
    amplitudes: Vec<f64>,
    m: usize,
    count: usize,
}

impl Excitations {
    fn new(ctx: &Ctx, input: &Input<'_>) -> Result<Self> {
        let (m, count) = (input.active.len(), input.count);
        let t = input.transitions.len();
        let mut roots = Vec::with_capacity(t);
        for &(i, a) in input.transitions {
            let gap = input.energies[a] - input.energies[i];
            if gap <= 0.0 || gap.is_nan() {
                return Err(QError::Unsupported {
                    what: format!(
                        "the exact double counting with the transition {i} -> {a}, whose \
                         orbital energies differ by {gap:.3e}: the reference has no gap there"
                    ),
                    hint: Some("a metallic reference has no G0W0 double counting here".into()),
                });
            }
            roots.push(gap.sqrt());
        }
        let mut matrix = Matrix::zeros(t, t);
        for row in 0..t {
            for col in 0..=row {
                let mut value = 4.0 * roots[row] * input.kernel[row * t + col] * roots[col];
                if row == col {
                    let gap = roots[row] * roots[row];
                    value += gap * gap;
                }
                matrix.set(row, col, value);
                matrix.set(col, row, value);
            }
        }
        let (squares, vectors) = linalg::eigh(ctx, &matrix)?;
        let mut omegas = Vec::with_capacity(t);
        for (s, &square) in squares.iter().enumerate() {
            if !(square.is_finite() && square > 0.0) {
                return Err(numeric(format!(
                    "RPA root {s} has omega squared {square:.3e}: the integrals are not a \
                     Coulomb kernel"
                )));
            }
            omegas.push(square.sqrt());
        }
        let mut amplitudes = vec![0.0; t * m * count];
        let stride = m * count;
        for (s, omega) in omegas.iter().enumerate() {
            ctx.check_cancelled()?;
            let scale = std::f64::consts::SQRT_2 / omega.sqrt();
            let weights: Vec<f64> = (0..t).map(|row| roots[row] * vectors.get(row, s)).collect();
            let out = &mut amplitudes[s * stride..(s + 1) * stride];
            for (row, weight) in weights.iter().enumerate() {
                let source = &input.coupling[row * stride..(row + 1) * stride];
                for (acc, value) in out.iter_mut().zip(source) {
                    *acc += weight * value;
                }
            }
            for value in out.iter_mut() {
                *value *= scale;
            }
        }
        Ok(Self {
            omegas,
            amplitudes,
            m,
            count,
        })
    }

    fn amplitude(&self, s: usize, p: usize, n: usize) -> f64 {
        self.amplitudes[(s * self.m + p) * self.count + n]
    }

    /// The pole `ε_n ∓ Ω_s` of the intermediate orbital `n`.
    fn pole(&self, input: &Input<'_>, s: usize, n: usize) -> f64 {
        if n < input.occupied {
            input.energies[n] - self.omegas[s]
        } else {
            input.energies[n] + self.omegas[s]
        }
    }

    /// `Σ_c,pq(ω)` and its derivative, the intermediate orbitals being those
    /// `keep` accepts.
    fn correlation(
        &self,
        input: &Input<'_>,
        p: usize,
        q: usize,
        omega: f64,
        keep: impl Fn(usize) -> bool,
    ) -> (f64, f64) {
        let (mut value, mut slope) = (0.0, 0.0);
        for n in (0..self.count).filter(|&n| keep(n)) {
            for s in 0..self.omegas.len() {
                let residue = self.amplitude(s, p, n) * self.amplitude(s, q, n);
                let distance = omega - self.pole(input, s, n);
                value += residue / distance;
                slope -= residue / (distance * distance);
            }
        }
        (value, slope)
    }

    /// The static limit of the fully screened interaction among the active
    /// orbitals from its poles, `W₀(0)_pqrs = v_pqrs − 2 Σ_s w^s_pq w^s_rs /
    /// Ω_s`, flat `m⁴`: the static RPA interaction of [`crate::qdet`].
    #[cfg(test)]
    fn static_interaction(&self, active: &[usize], bare: &[f64]) -> Vec<f64> {
        let m = self.m;
        let mut out = bare.to_vec();
        for p in 0..m {
            for q in 0..m {
                for r in 0..m {
                    for u in 0..m {
                        let mut acc = 0.0;
                        for (s, omega) in self.omegas.iter().enumerate() {
                            acc += self.amplitude(s, p, active[q])
                                * self.amplitude(s, r, active[u])
                                / omega;
                        }
                        out[((p * m + q) * m + r) * m + u] -= 2.0 * acc;
                    }
                }
            }
        }
        out
    }
}

/// The root of `ω − level − shift − Σ_c,pp(ω)` between the poles `low` and
/// `high` (either may be infinite), with `Σ_c,pp` there and its derivative:
/// the residual rises from `−∞` to `+∞` across the interval, so the root is
/// unique and bisection finds it.
fn root_between(
    residual: &impl Fn(f64) -> (f64, f64, f64),
    low: f64,
    high: f64,
    start: f64,
) -> Option<(f64, f64, f64)> {
    // An open end is walked outwards until the residual has the sign a pole
    // would have given it.
    let walk = |from: f64, sign: f64| -> Option<f64> {
        let mut step = 1.0_f64;
        for _ in 0..64 {
            let omega = from + sign * step;
            if residual(omega).0 * sign > 0.0 {
                return Some(omega);
            }
            step *= 2.0;
        }
        None
    };
    let anchor = |fallback: f64| {
        if fallback.is_finite() {
            fallback
        } else {
            start
        }
    };
    let mut low = if low.is_finite() {
        low
    } else {
        walk(anchor(high), -1.0)?
    };
    let mut high = if high.is_finite() {
        high
    } else {
        walk(anchor(low), 1.0)?
    };
    let mut energy = 0.5 * (low + high);
    for _ in 0..QP_MAX_BISECTIONS {
        energy = 0.5 * (low + high);
        if energy <= low || energy >= high {
            break;
        }
        let (value, _, _) = residual(energy);
        if value < 0.0 {
            low = energy;
        } else if value > 0.0 {
            high = energy;
        } else {
            break;
        }
        if high - low <= QP_TOLERANCE * energy.abs().max(1.0) {
            energy = 0.5 * (low + high);
            break;
        }
    }
    let (_, correlation, slope) = residual(energy);
    Some((energy, correlation, slope))
}

/// The quasiparticle energy of the active orbital at position `p`, with
/// `Σ_c,pp` there and its derivative.
///
/// `ω − level − shift − Σ_c,pp(ω)` has one root between every two
/// neighbouring poles, each with a weight `Z = 1/(1 − Σ_c′)`, and the weights
/// of all roots sum to one. The quasiparticle is the heaviest root: the
/// intervals are searched outwards from `level + shift` until one holds
/// more than [`QP_WEIGHT`] — no other can be heavier — or
/// [`QP_MAX_INTERVALS`] have been searched, and the heaviest found is taken.
fn quasiparticle(
    input: &Input<'_>,
    excitations: &Excitations,
    p: usize,
    level: f64,
    shift: f64,
) -> Result<(f64, f64, f64)> {
    let residual = |omega: f64| {
        let (value, slope) = excitations.correlation(input, p, p, omega, |_| true);
        (omega - level - shift - value, value, slope)
    };
    let mut poles = Vec::new();
    for n in 0..input.count {
        for s in 0..excitations.omegas.len() {
            let amplitude = excitations.amplitude(s, p, n);
            if amplitude * amplitude > RESIDUE_FLOOR {
                poles.push(excitations.pole(input, s, n));
            }
        }
    }
    poles.sort_by(f64::total_cmp);
    poles.dedup();
    let guess = level + shift;
    let edge = |index: usize, below: bool| -> f64 {
        // Interval `index` lies between pole `index − 1` and pole `index`.
        if below {
            index
                .checked_sub(1)
                .map_or(f64::NEG_INFINITY, |lower| poles[lower])
        } else {
            poles.get(index).copied().unwrap_or(f64::INFINITY)
        }
    };
    let first = poles.partition_point(|pole| *pole < guess);
    let mut heaviest: Option<(f64, f64, f64)> = None;
    let mut visited = 0_usize;
    for distance in 0..=poles.len() {
        for index in [first.checked_sub(distance), first.checked_add(distance)]
            .into_iter()
            .flatten()
            .take(if distance == 0 { 1 } else { 2 })
        {
            if index > poles.len() {
                continue;
            }
            visited += 1;
            if visited > QP_MAX_INTERVALS {
                break;
            }
            let Some((energy, correlation, slope)) =
                root_between(&residual, edge(index, true), edge(index, false), guess)
            else {
                continue;
            };
            // A steeper slope is a smaller weight: the heaviest solution is
            // the one whose slope is nearest zero.
            if heaviest.is_none_or(|(_, _, best)| slope > best) {
                heaviest = Some((energy, correlation, slope));
            }
            if 1.0 / (1.0 - slope) > QP_WEIGHT {
                break;
            }
        }
        let decided = heaviest.is_some_and(|(_, _, slope)| 1.0 / (1.0 - slope) > QP_WEIGHT);
        if decided || visited > QP_MAX_INTERVALS {
            break;
        }
    }
    let Some((energy, correlation, slope)) = heaviest else {
        return Err(numeric(format!(
            "the quasiparticle equation of orbital {} has no solution near {guess:.6} Ha",
            input.active[p]
        )));
    };
    let value = energy - level - shift - correlation;
    if !(value.is_finite() && value.abs() <= 1e-8 * (1.0 - slope)) {
        return Err(numeric(format!(
            "the quasiparticle equation of orbital {} left a residual of {value:.3e} Ha at \
             {energy:.6} Ha",
            input.active[p]
        )));
    }
    Ok((energy, correlation, slope))
}

/// The one-body term of the effective Hamiltonian with the exact double
/// counting, symmetrised, and what it was made of.
///
/// # Errors
/// [`QError::InvalidInput`] when the shapes disagree; [`QError::Unsupported`]
/// for a transition without a gap; [`QError::Numeric`] for integrals that are
/// not a Coulomb kernel and a quasiparticle equation without a root;
/// [`QError::MemoryExceeded`] and [`QError::Cancelled`].
#[allow(
    clippy::too_many_lines,
    reason = "one recipe: check, RPA, quasiparticles, the four terms, assemble"
)]
pub(crate) fn one_body(ctx: &Ctx, input: &Input<'_>) -> Result<(Matrix<f64>, ExactDoubleCounting)> {
    let (m, count, occupied) = (input.active.len(), input.count, input.occupied);
    let t = input.transitions.len();
    let pairs = input.active.iter().filter(|&&a| a < occupied).count();
    let consistent = input.energies.len() == count
        && occupied <= count
        && input.active.iter().all(|&a| a < count)
        && input.active.windows(2).all(|w| w[0] < w[1])
        && input.reference.rows() == m
        && input.reference.cols() == m
        && input.potential.rows() == m
        && input.potential.cols() == m
        && input.interaction.len() == m * m * m * m
        && input.kernel.len() == t * t
        && input.coupling.len() == t * m * count
        && input.exchange.len() == occupied * m * m
        && input
            .transitions
            .iter()
            .all(|&(i, a)| i < occupied && a >= occupied && a < count);
    if !consistent {
        return Err(QError::InvalidInput {
            field: "embed.qdet.double_counting".into(),
            message: format!(
                "the integrals do not match {m} active orbitals among {count} with {occupied} \
                 occupied and {t} transitions"
            ),
        });
    }
    let _workspace = Reservation::new(
        ctx,
        mebibytes((|| -> Option<u128> {
            let t = t as u128;
            let stride = (m as u128).checked_mul(count as u128)?;
            t.checked_mul(t)?
                .checked_mul(3)?
                .checked_add(t.checked_mul(stride)?)
        })())?,
    )?;
    let excitations = Excitations::new(ctx, input)?;
    let inside = |n: usize| input.active.contains(&n);
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * m + q) * m + r) * m + s;

    let mut quasiparticles = Vec::with_capacity(m);
    for (p, &orbital) in input.active.iter().enumerate() {
        ctx.check_cancelled()?;
        let mut exchange = 0.0;
        for k in 0..occupied {
            exchange -= input.exchange[(k * m + p) * m + p];
        }
        let potential = input.potential.get(p, p);
        let level = input.energies[orbital];
        let (energy, correlation, slope) =
            quasiparticle(input, &excitations, p, level, exchange - potential)?;
        quasiparticles.push(Quasiparticle {
            orbital,
            reference: level,
            exchange,
            potential,
            correlation,
            energy,
            renormalisation: 1.0 / (1.0 - slope),
        });
    }

    let mut pole_distance: Option<f64> = None;
    for (p, found) in quasiparticles.iter().enumerate() {
        for n in (0..count).filter(|&n| !inside(n)) {
            for s in 0..excitations.omegas.len() {
                let amplitude = excitations.amplitude(s, p, n);
                if amplitude * amplitude > RESIDUE_FLOOR {
                    let distance = (found.energy - excitations.pole(input, s, n)).abs();
                    pole_distance = Some(pole_distance.map_or(distance, |d| d.min(distance)));
                }
            }
        }
    }

    let mut hartree = Matrix::zeros(m, m);
    let mut exchange = Matrix::zeros(m, m);
    let mut correlation = Matrix::zeros(m, m);
    let mut one_body = Matrix::zeros(m, m);
    let mut difference = 0.0_f64;
    for p in 0..m {
        ctx.check_cancelled()?;
        for q in 0..m {
            let mut mean_field = 0.0;
            let mut fock_exchange = 0.0;
            for k in 0..pairs {
                mean_field += 2.0 * input.interaction[at(p, q, k, k)];
                fock_exchange += input.interaction[at(p, k, q, k)];
            }
            let mut bare_exchange = 0.0;
            for k in (0..occupied).filter(|&k| !inside(k)) {
                bare_exchange -= input.exchange[(k * m + p) * m + q];
            }
            let first =
                excitations.correlation(input, p, q, quasiparticles[p].energy, |n| !inside(n));
            let second =
                excitations.correlation(input, p, q, quasiparticles[q].energy, |n| !inside(n));
            let dynamic = 0.5 * (first.0 + second.0);
            let base = input.reference.get(p, q);
            let exact = base - input.potential.get(p, q) - mean_field + bare_exchange + dynamic;
            let hartree_fock = base - mean_field + fock_exchange;
            difference = difference.max((exact - hartree_fock).abs());
            hartree.set(p, q, mean_field);
            exchange.set(p, q, bare_exchange);
            correlation.set(p, q, dynamic);
            one_body.set(p, q, exact);
        }
    }
    let lowest_excitation = excitations
        .omegas
        .iter()
        .fold(f64::INFINITY, |least, omega| least.min(*omega));
    Ok((
        linear::symmetrized(&one_body),
        ExactDoubleCounting {
            potential: input.potential.clone(),
            hartree,
            exchange,
            correlation,
            quasiparticles,
            lowest_excitation,
            transitions: t,
            pole_distance,
            hartree_fock_difference: difference,
        },
    ))
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        reason = "exact zeros of an empty environment are compared exactly"
    )]

    use qemicore_corr::gw::exact::{self, Poles};
    use qemicore_corr::gw::mo::MoTensor;
    use qemicore_corr::gw::{Interaction, Source};

    use super::*;
    use crate::qdet;

    /// A model with `count` orbitals and `rank` factor vectors
    /// `B^P_pq = B^P_qp` from a fixed linear congruential sequence:
    /// `(pq|rs) = Σ_P B^P_pq B^P_rs`, a positive semidefinite kernel.
    struct Model {
        count: usize,
        occupied: usize,
        rank: usize,
        factors: Vec<f64>,
        energies: Vec<f64>,
    }

    impl Model {
        fn new(count: usize, occupied: usize, rank: usize) -> Self {
            let mut state = 0x2545_f491_4f6c_dd1d_u64;
            let mut next = || {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                #[allow(clippy::cast_precision_loss, reason = "a 53-bit mantissa")]
                let unit = (state >> 11) as f64 / (1_u64 << 53) as f64;
                unit - 0.5
            };
            let mut factors = vec![0.0; rank * count * count];
            for aux in 0..rank {
                for p in 0..count {
                    for q in 0..=p {
                        let value = 0.6 * next();
                        factors[(aux * count + p) * count + q] = value;
                        factors[(aux * count + q) * count + p] = value;
                    }
                }
            }
            #[allow(clippy::cast_precision_loss, reason = "a handful of orbitals")]
            let energies = (0..count)
                .map(|n| {
                    let step = 0.31 * n as f64 + 0.05 * next();
                    if n < occupied {
                        -1.4 + step
                    } else {
                        0.2 + step
                    }
                })
                .collect();
            Self {
                count,
                occupied,
                rank,
                factors,
                energies,
            }
        }

        fn integral(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
            let n = self.count;
            (0..self.rank)
                .map(|aux| {
                    self.factors[(aux * n + p) * n + q] * self.factors[(aux * n + r) * n + s]
                })
                .sum()
        }
    }

    struct Arrays {
        transitions: Vec<(usize, usize)>,
        kernel: Vec<f64>,
        coupling: Vec<f64>,
        exchange: Vec<f64>,
        bare: Vec<f64>,
        reference: Matrix<f64>,
        potential: Matrix<f64>,
    }

    /// The arrays of [`Input`] for `model` with a Hartree–Fock-like
    /// reference: `V_xc = Σ_x`, a diagonal one-body Hamiltonian.
    fn arrays(model: &Model, active: &[usize]) -> Arrays {
        let (count, occupied, m) = (model.count, model.occupied, active.len());
        let transitions = qdet::screening_transitions(occupied, count, active, false);
        let t = transitions.len();
        let mut kernel = vec![0.0; t * t];
        let mut coupling = vec![0.0; t * m * count];
        for (row, &(i, a)) in transitions.iter().enumerate() {
            for (col, &(j, b)) in transitions.iter().enumerate() {
                kernel[row * t + col] = model.integral(i, a, j, b);
            }
            for (p, &cp) in active.iter().enumerate() {
                for n in 0..count {
                    coupling[(row * m + p) * count + n] = model.integral(i, a, cp, n);
                }
            }
        }
        let mut exchange = vec![0.0; occupied * m * m];
        let mut potential = Matrix::zeros(m, m);
        let mut reference = Matrix::zeros(m, m);
        let mut bare = vec![0.0; m * m * m * m];
        for (p, &cp) in active.iter().enumerate() {
            reference.set(p, p, model.energies[cp]);
            for (q, &cq) in active.iter().enumerate() {
                let mut sum = 0.0;
                for k in 0..occupied {
                    let value = model.integral(cp, k, cq, k);
                    exchange[(k * m + p) * m + q] = value;
                    sum -= value;
                }
                potential.set(p, q, sum);
                for (r, &cr) in active.iter().enumerate() {
                    for (s, &cs) in active.iter().enumerate() {
                        bare[((p * m + q) * m + r) * m + s] = model.integral(cp, cq, cr, cs);
                    }
                }
            }
        }
        Arrays {
            transitions,
            kernel,
            coupling,
            exchange,
            bare,
            reference,
            potential,
        }
    }

    fn input<'a>(
        model: &'a Model,
        active: &'a [usize],
        arrays: &'a Arrays,
        interaction: &'a [f64],
    ) -> Input<'a> {
        Input {
            count: model.count,
            occupied: model.occupied,
            energies: &model.energies,
            active,
            reference: &arrays.reference,
            potential: &arrays.potential,
            interaction,
            transitions: &arrays.transitions,
            kernel: &arrays.kernel,
            coupling: &arrays.coupling,
            exchange: &arrays.exchange,
        }
    }

    /// The self-energy and the quasiparticle energies of this module against
    /// the fully analytic G₀W₀ of `qemicore_corr::gw::exact` — written
    /// independently, over factor vectors, and validated against PySCF on
    /// molecules — for the same model integrals.
    #[test]
    fn the_self_energy_is_that_of_the_fully_analytic_g0w0() {
        let ctx = Ctx::new();
        let model = Model::new(6, 2, 9);
        let active: Vec<usize> = (0..model.count).collect();
        let arrays = arrays(&model, &active);
        let given = input(&model, &active, &arrays, &arrays.bare);
        let excitations = Excitations::new(&ctx, &given).expect("rpa");

        let interaction = Interaction {
            nbf: model.count,
            rank: model.rank,
            vectors: &model.factors,
            source: Source::Cholesky { threshold: 0.0 },
        };
        let mo = MoTensor::transform(&ctx, &interaction, &Matrix::identity(model.count))
            .expect("factors");
        let rpa = exact::rpa(&ctx, &mo, &model.energies, 0, model.occupied).expect("reference rpa");
        let mut mine = excitations.omegas.clone();
        mine.sort_by(f64::total_cmp);
        for (a, b) in mine.iter().zip(&rpa.energies) {
            assert!((a - b).abs() < 1e-10, "{a} vs {b}");
        }
        let mut largest = 0.0_f64;
        for p in 0..model.count {
            let poles = Poles::of(&mo, &rpa, &model.energies, p, 0, model.occupied);
            for omega in [-2.0, -0.61, 0.013, 0.47, 1.9] {
                let theirs = poles.evaluate(omega);
                let ours = excitations.correlation(&given, p, p, omega, |_| true);
                largest = largest.max((ours.0 - theirs.0).abs() / theirs.0.abs().max(1.0));
                largest = largest.max((ours.1 - theirs.1).abs() / theirs.1.abs().max(1.0));
            }
            // The quasiparticle energy is a root of their equation too.
            let (energy, correlation, slope) =
                quasiparticle(&given, &excitations, p, model.energies[p], 0.0).expect("root");
            let (value, _) = poles.evaluate(energy);
            assert!((energy - model.energies[p] - value).abs() < 1e-9);
            assert!((correlation - value).abs() < 1e-9);
            assert!(slope <= 0.0);
        }
        println!("largest relative difference of the self-energy: {largest:.2e}");
        assert!(largest < 1e-10);
    }

    /// The pole form of the fully screened interaction at zero frequency is
    /// the static RPA interaction the screening module builds by Cholesky.
    #[test]
    fn the_poles_reproduce_the_static_interaction() {
        let ctx = Ctx::new();
        let model = Model::new(6, 2, 9);
        let active = vec![1, 2, 4];
        let arrays = arrays(&model, &active);
        let given = input(&model, &active, &arrays, &arrays.bare);
        let excitations = Excitations::new(&ctx, &given).expect("rpa");
        let from_poles = excitations.static_interaction(&active, &arrays.bare);
        let (m, t) = (active.len(), arrays.transitions.len());
        let position = |orbital: usize| active.iter().position(|&a| a == orbital).expect("active");
        let reference = qdet::screen(
            &ctx,
            &arrays.transitions,
            &model.energies,
            &active,
            arrays.bare.clone(),
            |row, col| arrays.kernel[row * t + col],
            |row, cp, cq| arrays.coupling[(row * m + position(cp)) * model.count + cq],
        )
        .expect("static");
        let mut largest = 0.0_f64;
        let mut effect = 0.0_f64;
        for ((a, b), bare) in from_poles.iter().zip(&reference).zip(&arrays.bare) {
            largest = largest.max((a - b).abs());
            effect = effect.max((bare - b).abs());
        }
        println!("pole form against Cholesky: {largest:.2e}; screening {effect:.3} Ha");
        assert!(largest < 1e-11 && effect > 1e-2);
    }

    /// With every orbital active nothing is left in the environment: the
    /// exact one-body term is `H − V_xc − V_H`, to the bit of that
    /// expression, and for this Hartree–Fock-like reference (`V_xc = Σ_x`)
    /// it is the Hartree–Fock one. With a proper subset the two differ, the
    /// term is symmetric, and the environment's poles keep their distance.
    #[test]
    fn the_limits_of_the_exact_double_counting() {
        let ctx = Ctx::new();
        let model = Model::new(6, 2, 9);
        let all: Vec<usize> = (0..model.count).collect();
        let whole = arrays(&model, &all);
        let (one_body, parts) =
            one_body(&ctx, &input(&model, &all, &whole, &whole.bare)).expect("whole");
        let m = all.len();
        assert!(parts.pole_distance.is_none());
        assert!(parts.hartree_fock_difference < 1e-12);
        for p in 0..m {
            for q in 0..m {
                assert_eq!(parts.exchange.get(p, q), 0.0);
                assert_eq!(parts.correlation.get(p, q), 0.0);
                let mut hartree = 0.0;
                for k in 0..model.occupied {
                    hartree += 2.0 * whole.bare[((p * m + q) * m + k) * m + k];
                }
                let expected = whole.reference.get(p, q) - whole.potential.get(p, q) - hartree;
                assert!((one_body.get(p, q) - expected).abs() < 1e-13);
            }
        }
        for found in &parts.quasiparticles {
            assert!(found.renormalisation > 0.0 && found.renormalisation <= 1.0);
            assert!((found.exchange - found.potential).abs() < 1e-13);
        }

        let active = vec![1, 2, 4];
        let part = arrays(&model, &active);
        let constrained = qdet::screening_transitions(model.occupied, model.count, &active, true);
        let all_transitions = &part.transitions;
        let index = |pair: &(usize, usize)| {
            all_transitions
                .iter()
                .position(|t| t == pair)
                .expect("transition")
        };
        let (m, t) = (active.len(), all_transitions.len());
        let position = |orbital: usize| active.iter().position(|&a| a == orbital).expect("active");
        let rows: Vec<usize> = constrained.iter().map(index).collect();
        let screened = qdet::screen(
            &ctx,
            &constrained,
            &model.energies,
            &active,
            part.bare.clone(),
            |row, col| part.kernel[rows[row] * t + rows[col]],
            |row, cp, cq| part.coupling[(rows[row] * m + position(cp)) * model.count + cq],
        )
        .expect("crpa");
        let (one_body, parts) =
            super::one_body(&ctx, &input(&model, &active, &part, &screened)).expect("part");
        println!(
            "exact minus Hartree-Fock one-body term: {:.4} Ha; nearest pole {:.4} Ha; \
             quasiparticles {:.4?}",
            parts.hartree_fock_difference,
            parts.pole_distance.expect("environment"),
            parts
                .quasiparticles
                .iter()
                .map(|q| q.energy)
                .collect::<Vec<_>>()
        );
        assert!(parts.hartree_fock_difference > 1e-3);
        assert!(parts.pole_distance.expect("environment") > 1e-3);
        for p in 0..m {
            for q in 0..p {
                assert_eq!(one_body.get(p, q).to_bits(), one_body.get(q, p).to_bits());
                assert!((parts.correlation.get(p, q) - parts.correlation.get(q, p)).abs() < 1e-14);
            }
        }
        // Whole self-energy = active part + environment part, at any energy.
        let given = input(&model, &active, &part, &screened);
        let excitations = Excitations::new(&ctx, &given).expect("rpa");
        let inside = |n: usize| active.contains(&n);
        let total = excitations.correlation(&given, 0, 1, 0.07, |_| true).0;
        let split = excitations.correlation(&given, 0, 1, 0.07, inside).0
            + excitations
                .correlation(&given, 0, 1, 0.07, |n| !inside(n))
                .0;
        assert!((total - split).abs() < 1e-13);
    }
}

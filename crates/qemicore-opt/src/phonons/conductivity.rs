//! Lattice thermal conductivity from three-phonon scattering, in the
//! relaxation-time approximation, with the optional coherence term of the
//! Wigner transport equation.
//!
//! # The interaction
//!
//! With the eigenvectors of [`super::dynamical`] (phase on the lattice
//! translation only) and the third-order force constants of
//! [`super::regression::HigherOrder`], the coupling of three modes whose
//! wave vectors sum to a reciprocal lattice vector is
//!
//! ```text
//! V(λ, λ′, λ″) = N^{−1/2} (8 ω ω′ ω″)^{−1/2} Σ Φ̃_{κα,κ′β,κ″γ}(q′, q″) e_λ(κα) e_λ′(κ′β) e_λ″(κ″γ) / √(m_κ m_κ′ m_κ″)
//! Φ̃(q′, q″)  = Σ_{l′l″} Φ_{αβγ}(0κ, l′κ′, l″κ″) e^{i q′·R_l′ + i q″·R_l″}
//! ```
//!
//! (atomic units, `ħ = 1`; `N` the number of mesh points), the cubic
//! Hamiltonian `H₃ = (1/3!) Σ V A_λ A_λ′ A_λ″` with
//! `A_λ = a_λ + a†_{−λ}`. Each supercell force constant is Fourier
//! transformed with the nearest-image translation of each of its two
//! partners, shared equally among equally near images, as
//! [`super::dynamical`] does for the second order and as phono3py does for
//! the third ([`fourier`]).
//!
//! # The scattering rate
//!
//! The imaginary part of the bubble self-energy (Maradudin and Fein 1962; in
//! the notation of Togo, Chaput and Tanaka 2015) at the mode's own
//! frequency:
//!
//! ```text
//! Γ_λ = (π/2) Σ_{q′} Σ_{λ′λ″} |V(−λ, λ′, λ″)|² [ (n′ + n″ + 1) δ(ω − ω′ − ω″)
//!                                            + (n′ − n″) (δ(ω + ω′ − ω″) − δ(ω − ω′ + ω″)) ]
//! ```
//!
//! with `q″ = q − q′` on the mesh, Bose–Einstein occupations `n` at the
//! temperature, and `δ` a normalised Gaussian of width
//! [`Settings::smearing`] cut beyond [`GAUSSIAN_CUT`] widths. `Γ` is the
//! half width; the lifetime is `τ = 1/(2Γ)`. Within a set of degenerate modes
//! the rates are averaged. Modes at or below the zero threshold (the
//! acoustic modes at Γ) neither scatter nor are scattered.
//!
//! # The conductivity
//!
//! ```text
//! κ_P,αβ = (1/(N Ω)) Σ_q Σ_S C_S τ_S Tr_S(V_α V_β) / (4 ω_S²)
//! κ_C,αβ = (1/(N Ω)) Σ_q Σ_{s≠s′ not degenerate} (ω_s + ω_s′)/2 · Re(𝒱^α_{ss′} 𝒱^β_{s′s})
//!          · (C_s/ω_s + C_s′/ω_s′) · (Γ̃_s + Γ̃_s′) / (4 (ω_s − ω_s′)² + (Γ̃_s + Γ̃_s′)²)
//! ```
//!
//! `S` runs over the sets of degenerate modes, `V_α = E_S† ∂D/∂q_α E_S` is
//! the derivative of the dynamical matrix in the set (so `Tr_S(V_α V_β)/4ω²`
//! is the sum of `v_α v_β` over the set, whatever basis the eigensolver
//! chose), `C` the mode heat capacity, `Ω` the primitive volume. The first
//! is the relaxation-time (single-mode) solution of the Peierls–Boltzmann
//! equation. The second, with [`Settings::wigner`], is the coherence term of
//! Simoncelli, Marzari and Mauri (2019), their equation (12) with
//! `C_s/ω_s = ħ² ω_s n_s(n_s+1)/k_B T²`, the velocity operator
//! `𝒱_{ss′} = ⟨s|∂D/∂q|s′⟩/(ω_s + ω_s′)` and `Γ̃ = 2Γ` the full linewidth;
//! degenerate pairs are in the first term already.
//!
//! # What is not here
//!
//! Isotope and boundary scattering, four-phonon scattering, the iterative
//! (beyond single-mode) solution of the Boltzmann equation, the tetrahedron
//! method, and any symmetry reduction of the mesh: every mesh point is
//! computed. The non-analytic term of a polar crystal is absent from the
//! modes, as in [`super::mesh`].

use qemicore_common::ctx::Ctx;
use qemicore_common::units::{
    BOLTZMANN_HARTREE_PER_KELVIN, ELECTRON_MASSES_PER_U, FS_PER_ATOMIC_TIME, JOULES_PER_HARTREE,
    METRES_PER_BOHR, WAVENUMBERS_PER_HARTREE,
};
use qemicore_common::{QError, Result};
use qemicore_tensor::complex::Complex;
use qemicore_tensor::workspace::Reservation;

use super::dynamical;
use super::force_constants::ForceConstants;
use super::lattice::{det, row_times};
use super::regression::HigherOrder;

/// Watts per metre per Kelvin in one atomic unit of thermal conductivity
/// (Hartree per Bohr per Kelvin per atomic time).
pub const WATTS_PER_METRE_KELVIN: f64 =
    JOULES_PER_HARTREE / (METRES_PER_BOHR * FS_PER_ATOMIC_TIME * 1e-15);
/// Widths beyond which the Gaussian is taken as zero.
pub const GAUSSIAN_CUT: f64 = 6.0;
/// Frequencies within this fraction of the largest on the mesh are
/// degenerate.
pub const DEGENERACY: f64 = 1e-7;
/// Largest number of mesh points: the triplet sum costs the square.
pub const MAX_POINTS: usize = 4_096;

/// What [`run`] is asked for.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// Divisions of the uniform wave-vector mesh, Γ included.
    pub mesh: [usize; 3],
    /// Temperatures, Kelvin, each positive.
    pub temperatures: Vec<f64>,
    /// Gaussian width of the energy-conserving delta, Hartree. No default:
    /// it must shrink with the mesh spacing.
    pub smearing: f64,
    /// Whether the coherence term is added.
    pub wigner: bool,
    /// Zero-mode threshold, cm⁻¹: modes at or below it are excluded.
    pub zero_wavenumber: f64,
}

impl Settings {
    /// The mesh, temperatures and smearing; no coherence term, the
    /// thermodynamics' zero-mode threshold.
    #[must_use]
    pub fn new(mesh: [usize; 3], temperatures: Vec<f64>, smearing: f64) -> Self {
        Self {
            mesh,
            temperatures,
            smearing,
            wigner: false,
            zero_wavenumber: super::thermo::ZERO_WAVENUMBER,
        }
    }
}

/// The conductivity and its mode-resolved ingredients.
#[derive(Debug, Clone, PartialEq)]
pub struct Conductivity {
    /// Mesh divisions.
    pub mesh: [usize; 3],
    /// Wave vectors, reduced coordinates, first index slowest.
    pub points: Vec<[f64; 3]>,
    /// Modes per point.
    pub modes: usize,
    /// `ħω`, Hartree, `[point][mode]`.
    pub frequencies: Vec<f64>,
    /// Group velocity `Re⟨e|∂D/∂q|e⟩/2ω`, Bohr per atomic time,
    /// `[point][mode]`; within a degenerate set the eigensolver's basis.
    pub velocities: Vec<[f64; 3]>,
    /// Temperatures, Kelvin.
    pub temperatures: Vec<f64>,
    /// Half linewidth `Γ`, Hartree, `[temperature][point · modes + mode]`;
    /// zero for an excluded mode.
    pub linewidths: Vec<Vec<f64>>,
    /// Relaxation-time conductivity per temperature, W/(m K).
    pub kappa: Vec<[[f64; 3]; 3]>,
    /// Coherence term per temperature, W/(m K), when asked for.
    pub coherence: Option<Vec<[[f64; 3]; 3]>>,
    /// Modes excluded as zero modes.
    pub excluded_modes: usize,
    /// Modes with no scattering channel at some temperature, left out of
    /// the conductivity (their lifetime would be infinite).
    pub unscattered_modes: usize,
    /// What these results do not contain.
    pub omitted: Vec<String>,
}

impl Conductivity {
    /// Lifetime `1/(2Γ)` of a mode, seconds; `None` when excluded.
    #[must_use]
    pub fn lifetime(&self, temperature: usize, point: usize, mode: usize) -> Option<f64> {
        let gamma = self.linewidths[temperature][point * self.modes + mode];
        (gamma > 0.0).then(|| 0.5 / gamma * FS_PER_ATOMIC_TIME * 1e-15)
    }
}

/// What every [`Conductivity`] leaves out.
pub const OMITTED: [&str; 4] = [
    "isotope, boundary and four-phonon scattering",
    "the iterative solution of the Boltzmann equation: single-mode relaxation times only",
    "the non-analytic term of a polar crystal near the zone centre",
    "symmetry reduction of the mesh and the tetrahedron method: Gaussian smearing on the full mesh",
];

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "phonons.conductivity".into(),
        message,
    }
}

/// The mean of `e^{2πi q·l}` over a pair's nearest images.
fn mean_phase(translations: &[[i32; 3]], q: [f64; 3]) -> Complex {
    let mut phase = Complex::ZERO;
    for l in translations {
        let angle = std::f64::consts::TAU
            * (q[0] * f64::from(l[0]) + q[1] * f64::from(l[1]) + q[2] * f64::from(l[2]));
        phase += Complex::new(angle.cos(), angle.sin());
    }
    phase.scale(1.0 / translations.len() as f64)
}

/// `Φ̃_{κα,κ′β,κ″γ}(q′, q″)`, Hartree per Bohr³, row-major over
/// `(3κ+α, 3κ′+β, 3κ″+γ)`: the third-order force constants of the home
/// cell Fourier transformed over the second and third atoms.
///
/// # Errors
/// [`QError::InvalidInput`] for force constants not of order three or a
/// non-finite wave vector.
pub fn fourier(third: &HigherOrder, q2: [f64; 3], q3: [f64; 3]) -> Result<Vec<Complex>> {
    if third.order != 3 {
        return Err(invalid(format!(
            "third-order force constants are needed, got order {}",
            third.order
        )));
    }
    if !q2.iter().chain(&q3).all(|x| x.is_finite()) {
        return Err(invalid("non-finite wave vector".into()));
    }
    let n = 3 * third.primitive_atoms();
    let mut out = vec![Complex::ZERO; n * n * n];
    for entry in third.entries() {
        let (home, b, c) = (entry.atoms[0], entry.atoms[1], entry.atoms[2]);
        let phase = mean_phase(third.images(home, b), q2) * mean_phase(third.images(home, c), q3);
        accumulate(&mut out, n, third, entry, phase);
    }
    Ok(out)
}

fn accumulate(
    out: &mut [Complex],
    n: usize,
    third: &HigherOrder,
    entry: &super::regression::Entry,
    phase: Complex,
) {
    let primitive = third.primitive_atoms();
    let (home, b, c) = (entry.atoms[0], entry.atoms[1], entry.atoms[2]);
    let (kb, kc) = (b % primitive, c % primitive);
    for (flat, value) in entry.values.iter().enumerate() {
        if *value == 0.0 {
            continue;
        }
        let (alpha, beta, gamma) = (flat / 9, (flat / 3) % 3, flat % 3);
        let index = ((3 * home + alpha) * n + 3 * kb + beta) * n + 3 * kc + gamma;
        out[index] += phase.scale(*value);
    }
}

/// The mesh index of the point `q_a − q_b`.
fn difference(mesh: [usize; 3], a: usize, b: usize) -> usize {
    let split = |i: usize| {
        [
            i / (mesh[1] * mesh[2]),
            (i / mesh[2]) % mesh[1],
            i % mesh[2],
        ]
    };
    let (x, y) = (split(a), split(b));
    let d: [usize; 3] = std::array::from_fn(|k| (x[k] + mesh[k] - y[k]) % mesh[k]);
    (d[0] * mesh[1] + d[1]) * mesh[2] + d[2]
}

fn occupation(omega: f64, kt: f64) -> f64 {
    1.0 / (omega / kt).exp_m1()
}

fn heat_capacity(omega: f64, kt: f64) -> f64 {
    let x = omega / kt;
    if x > 700.0 {
        return 0.0;
    }
    let depleted = -(-x).exp_m1();
    BOLTZMANN_HARTREE_PER_KELVIN * x * x * (-x).exp() / (depleted * depleted)
}

/// The modes of one point, with the eigenvectors divided by `√m` and the
/// derivative of the dynamical matrix in the eigenbasis.
struct PointModes {
    frequencies: Vec<f64>,
    /// `e_λ(κα)/√m_κ`, column-major by mode: `[mode · n + row]`.
    scaled: Vec<Complex>,
    /// `E† ∂D/∂q_α E`, `n × n` row-major, per Cartesian direction.
    velocity: [Vec<Complex>; 3],
}

#[allow(
    clippy::needless_range_loop,
    reason = "Cartesian blocks and mode matrices are indexed by their components"
)]
fn point_modes(ctx: &Ctx, second: &ForceConstants, q: [f64; 3]) -> Result<PointModes> {
    let modes = dynamical::solve(ctx, second, q)?;
    let primitive = second.primitive_atoms();
    let n = 3 * primitive;
    let masses: Vec<f64> = second
        .masses
        .iter()
        .map(|m| m * ELECTRON_MASSES_PER_U)
        .collect();
    let mut scaled = vec![Complex::ZERO; n * n];
    for s in 0..n {
        for row in 0..n {
            scaled[s * n + row] = modes
                .eigenvectors
                .get(row, s)
                .scale(1.0 / masses[row / 3].sqrt());
        }
    }
    // ∂D/∂q_d = Σ_b Φ(0κ; b)/√(m m′) ⟨i R_d e^{iq·R}⟩ over the images.
    let lattice = &second.supercell.primitive_lattice;
    let mut derivative: [Vec<Complex>; 3] = std::array::from_fn(|_| vec![Complex::ZERO; n * n]);
    for home in 0..primitive {
        for (other, image) in second.supercell.images.iter().enumerate() {
            let translations = second.images(home, other);
            let weight = 1.0 / translations.len() as f64;
            let mut moment = [Complex::ZERO; 3];
            for l in translations {
                let angle = std::f64::consts::TAU
                    * (q[0] * f64::from(l[0]) + q[1] * f64::from(l[1]) + q[2] * f64::from(l[2]));
                let r = row_times(l.map(f64::from), lattice);
                for (d, m) in moment.iter_mut().enumerate() {
                    // i R_d e^{iθ} = R_d (−sin θ + i cos θ).
                    *m += Complex::new(-angle.sin(), angle.cos()).scale(weight * r[d]);
                }
            }
            let block = second.block(home, other);
            let scale = 1.0 / (masses[home] * masses[image.primitive]).sqrt();
            for alpha in 0..3 {
                for beta in 0..3 {
                    let value = block[alpha][beta] * scale;
                    if value == 0.0 {
                        continue;
                    }
                    let index = (3 * home + alpha) * n + 3 * image.primitive + beta;
                    for d in 0..3 {
                        derivative[d][index] += moment[d].scale(value);
                    }
                }
            }
        }
    }
    let velocity = derivative.map(|matrix| {
        // Hermitian part, then into the eigenbasis.
        let mut hermitian = vec![Complex::ZERO; n * n];
        for i in 0..n {
            for j in 0..n {
                hermitian[i * n + j] = (matrix[i * n + j] + matrix[j * n + i].conj()).scale(0.5);
            }
        }
        let mut out = vec![Complex::ZERO; n * n];
        for s in 0..n {
            for t in 0..n {
                let mut sum = Complex::ZERO;
                for i in 0..n {
                    let left = modes.eigenvectors.get(i, s).conj();
                    for j in 0..n {
                        sum += left * hermitian[i * n + j] * modes.eigenvectors.get(j, t);
                    }
                }
                out[s * n + t] = sum;
            }
        }
        out
    });
    Ok(PointModes {
        frequencies: modes.frequencies,
        scaled,
        velocity,
    })
}

/// Bytes [`run`] reserves: modes, velocity matrices and phase tables of
/// every mesh point, and the linewidths.
#[must_use]
pub fn workspace_bytes(points: usize, modes: usize, pairs: usize, temperatures: usize) -> u64 {
    let (p, m) = (points as u64, modes as u64);
    16 * p * (4 * m * m + pairs as u64) + 8 * p * m * (temperatures as u64 + 4)
}

/// The three-phonon relaxation-time conductivity, and the coherence term
/// when asked for.
///
/// # Errors
/// [`QError::InvalidInput`] for force constants of different crystals,
/// third-order constants of another order, a mesh with a zero division or
/// more than [`MAX_POINTS`] points, no temperature or one that is not finite
/// and positive, or a smearing or zero threshold that is not finite and
/// positive; [`QError::Unsupported`] when a mode on the mesh is imaginary;
/// [`QError::MemoryExceeded`]; [`QError::Cancelled`]; and whatever the
/// diagonalisation returns.
#[allow(
    clippy::too_many_lines,
    clippy::needless_range_loop,
    reason = "modes, triplets, linewidths and conductivity in one pass; tensors indexed by component"
)]
pub fn run(
    ctx: &Ctx,
    second: &ForceConstants,
    third: &HigherOrder,
    settings: &Settings,
) -> Result<Conductivity> {
    ctx.check_cancelled()?;
    if third.order != 3 {
        return Err(invalid(format!(
            "third-order force constants are needed, got order {}",
            third.order
        )));
    }
    if second.primitive_atoms() != third.primitive_atoms()
        || second.masses != third.masses
        || second.primitive_fractional != third.primitive_fractional
        || second.supercell.primitive_lattice != third.supercell.primitive_lattice
    {
        return Err(invalid(
            "the second- and third-order force constants are not of the same crystal and masses"
                .into(),
        ));
    }
    let count = settings
        .mesh
        .iter()
        .try_fold(1_usize, |n, d| n.checked_mul(*d))
        .filter(|n| (1..=MAX_POINTS).contains(n))
        .ok_or_else(|| invalid(format!("expected a mesh of 1 to {MAX_POINTS} points")))?;
    if settings.temperatures.is_empty()
        || settings
            .temperatures
            .iter()
            .any(|t| !(t.is_finite() && *t > 0.0))
    {
        return Err(invalid(
            "give at least one temperature, each finite and positive".into(),
        ));
    }
    if !(settings.smearing.is_finite() && settings.smearing > 0.0) {
        return Err(invalid(format!(
            "the smearing must be finite and positive, got {}",
            settings.smearing
        )));
    }
    if !(settings.zero_wavenumber.is_finite() && settings.zero_wavenumber > 0.0) {
        return Err(invalid(
            "the zero-mode threshold must be finite and positive".into(),
        ));
    }
    let primitive = second.primitive_atoms();
    let n = 3 * primitive;
    let pairs = primitive * third.supercell.atoms();
    let _workspace = Reservation::new(
        ctx,
        workspace_bytes(count, n, pairs, settings.temperatures.len()),
    )?;
    let stage = ctx.stage("phonon_conductivity");
    let ctx = &*stage;
    let mesh = settings.mesh;
    let points: Vec<[f64; 3]> = (0..count)
        .map(|i| {
            let idx = [
                i / (mesh[1] * mesh[2]),
                (i / mesh[2]) % mesh[1],
                i % mesh[2],
            ];
            std::array::from_fn(|k| idx[k] as f64 / mesh[k] as f64)
        })
        .collect();
    let zero = settings.zero_wavenumber / WAVENUMBERS_PER_HARTREE;
    let mut modes = Vec::with_capacity(count);
    for q in &points {
        ctx.check_cancelled()?;
        let m = point_modes(ctx, second, *q)?;
        if let Some(bad) = m.frequencies.iter().find(|w| **w < -zero) {
            return Err(QError::Unsupported {
                what: format!(
                    "a thermal conductivity with an imaginary mode on the mesh: {:.3}i cm^-1 at \
                     q = ({}, {}, {})",
                    -bad * WAVENUMBERS_PER_HARTREE,
                    q[0],
                    q[1],
                    q[2]
                ),
                hint: Some(
                    "stabilise the crystal first (relaxation, a larger supercell, or effective \
                     force constants from tdep)"
                        .into(),
                ),
            });
        }
        modes.push(m);
    }
    let active = |w: f64| w > zero;

    // Phases of every (home, other) pair of the third order at every point.
    let atoms3 = third.supercell.atoms();
    let mut phases = vec![Complex::ZERO; pairs * count];
    for home in 0..primitive {
        for other in 0..atoms3 {
            let translations = third.images(home, other);
            for (p, q) in points.iter().enumerate() {
                phases[(home * atoms3 + other) * count + p] = mean_phase(translations, *q);
            }
        }
    }

    let temperatures = &settings.temperatures;
    let kts: Vec<f64> = temperatures
        .iter()
        .map(|t| BOLTZMANN_HARTREE_PER_KELVIN * t)
        .collect();
    let sigma = settings.smearing;
    let gaussian = |x: f64| -> f64 {
        if x.abs() > GAUSSIAN_CUT * sigma {
            0.0
        } else {
            (-0.5 * (x / sigma).powi(2)).exp() / (sigma * std::f64::consts::TAU.sqrt())
        }
    };
    let mut linewidths = vec![vec![0.0; count * n]; temperatures.len()];
    let normalisation = 1.0 / count as f64;
    let mut tensor = vec![Complex::ZERO; n * n * n];
    let mut partial = vec![Complex::ZERO; n * n * n];
    let mut coupling = vec![Complex::ZERO; n * n * n];
    for p in 0..count {
        ctx.check_cancelled()?;
        let here = &modes[p];
        if !here.frequencies.iter().any(|w| active(*w)) {
            continue;
        }
        for pp in 0..count {
            let k = difference(mesh, p, pp);
            let (first, last) = (&modes[pp], &modes[k]);
            tensor.fill(Complex::ZERO);
            for entry in third.entries() {
                let (home, b, c) = (entry.atoms[0], entry.atoms[1], entry.atoms[2]);
                let phase = phases[(home * atoms3 + b) * count + pp]
                    * phases[(home * atoms3 + c) * count + k];
                accumulate(&mut tensor, n, third, entry, phase);
            }
            // Contract the third index with e″, the second with e′, the
            // first with e*.
            for a in 0..n {
                for b in 0..n {
                    for s2 in 0..n {
                        let mut sum = Complex::ZERO;
                        for c in 0..n {
                            sum += tensor[(a * n + b) * n + c] * last.scaled[s2 * n + c];
                        }
                        partial[(a * n + b) * n + s2] = sum;
                    }
                }
            }
            for a in 0..n {
                for s1 in 0..n {
                    for s2 in 0..n {
                        let mut sum = Complex::ZERO;
                        for b in 0..n {
                            sum += partial[(a * n + b) * n + s2] * first.scaled[s1 * n + b];
                        }
                        tensor[(a * n + s1) * n + s2] = sum;
                    }
                }
            }
            for s in 0..n {
                for s1 in 0..n {
                    for s2 in 0..n {
                        let mut sum = Complex::ZERO;
                        for a in 0..n {
                            sum += tensor[(a * n + s1) * n + s2] * here.scaled[s * n + a].conj();
                        }
                        coupling[(s * n + s1) * n + s2] = sum;
                    }
                }
            }
            for s in 0..n {
                let w = here.frequencies[s];
                if !active(w) {
                    continue;
                }
                for s1 in 0..n {
                    let w1 = first.frequencies[s1];
                    if !active(w1) {
                        continue;
                    }
                    for s2 in 0..n {
                        let w2 = last.frequencies[s2];
                        if !active(w2) {
                            continue;
                        }
                        let (sum, plus, minus) = (
                            gaussian(w - w1 - w2),
                            gaussian(w + w1 - w2),
                            gaussian(w - w1 + w2),
                        );
                        if sum == 0.0 && plus == 0.0 && minus == 0.0 {
                            continue;
                        }
                        let strength = coupling[(s * n + s1) * n + s2].norm_sqr() * normalisation
                            / (8.0 * w * w1 * w2);
                        for (t, kt) in kts.iter().enumerate() {
                            let (n1, n2) = (occupation(w1, *kt), occupation(w2, *kt));
                            linewidths[t][p * n + s] += 0.5
                                * std::f64::consts::PI
                                * strength
                                * ((n1 + n2 + 1.0) * sum + (n1 - n2) * (plus - minus));
                        }
                    }
                }
            }
        }
        ctx.progress(
            Some(p as u64 + 1),
            None,
            Some((p + 1) as f64 / count as f64),
        );
    }

    // Degenerate sets, and the linewidths averaged over them.
    let highest = modes
        .iter()
        .flat_map(|m| m.frequencies.iter().copied())
        .fold(0.0_f64, f64::max);
    let tolerance = DEGENERACY * highest.max(f64::MIN_POSITIVE);
    let sets: Vec<Vec<Vec<usize>>> = modes
        .iter()
        .map(|m| {
            let mut out: Vec<Vec<usize>> = Vec::new();
            for s in 0..n {
                match out.last_mut() {
                    Some(set) if (m.frequencies[s] - m.frequencies[set[0]]).abs() <= tolerance => {
                        set.push(s);
                    }
                    _ => out.push(vec![s]),
                }
            }
            out
        })
        .collect();
    for widths in &mut linewidths {
        for (p, point_sets) in sets.iter().enumerate() {
            for set in point_sets {
                let mean = set.iter().map(|s| widths[p * n + s]).sum::<f64>() / set.len() as f64;
                for s in set {
                    widths[p * n + s] = mean;
                }
            }
        }
    }

    let volume = det(&second.supercell.primitive_lattice).abs();
    let prefactor = WATTS_PER_METRE_KELVIN / (count as f64 * volume);
    let mut kappa = Vec::with_capacity(temperatures.len());
    let mut coherence = settings.wigner.then(Vec::new);
    let mut unscattered = std::collections::BTreeSet::new();
    let mut excluded_modes = 0;
    for m in &modes {
        excluded_modes += m.frequencies.iter().filter(|w| !active(**w)).count();
    }
    for (t, kt) in kts.iter().enumerate() {
        let mut total = [[0.0; 3]; 3];
        let mut coherent = [[0.0; 3]; 3];
        for (p, m) in modes.iter().enumerate() {
            for set in &sets[p] {
                let w = m.frequencies[set[0]];
                let gamma = linewidths[t][p * n + set[0]];
                if !active(w) {
                    continue;
                }
                if gamma <= 0.0 {
                    unscattered.extend(set.iter().map(|s| p * n + s));
                    continue;
                }
                let weight = heat_capacity(w, *kt) * 0.5 / gamma / (4.0 * w * w);
                for alpha in 0..3 {
                    for beta in 0..3 {
                        let mut trace = 0.0;
                        for &s in set {
                            for &u in set {
                                trace +=
                                    (m.velocity[alpha][s * n + u] * m.velocity[beta][u * n + s]).re;
                            }
                        }
                        total[alpha][beta] += weight * trace;
                    }
                }
            }
            if settings.wigner {
                for s in 0..n {
                    for u in 0..n {
                        let (ws, wu) = (m.frequencies[s], m.frequencies[u]);
                        if !(active(ws) && active(wu)) || (ws - wu).abs() <= tolerance {
                            continue;
                        }
                        let (gs, gu) = (
                            2.0 * linewidths[t][p * n + s],
                            2.0 * linewidths[t][p * n + u],
                        );
                        let width = gs + gu;
                        if width <= 0.0 {
                            continue;
                        }
                        let lorentz = width / (4.0 * (ws - wu).powi(2) + width * width);
                        let capacity = heat_capacity(ws, *kt) / ws + heat_capacity(wu, *kt) / wu;
                        let scale = 0.5 * (ws + wu) * capacity * lorentz / ((ws + wu) * (ws + wu));
                        for alpha in 0..3 {
                            for beta in 0..3 {
                                let product =
                                    (m.velocity[alpha][s * n + u] * m.velocity[beta][u * n + s]).re;
                                coherent[alpha][beta] += scale * product;
                            }
                        }
                    }
                }
            }
        }
        kappa.push(total.map(|row| row.map(|x| x * prefactor)));
        if let Some(c) = coherence.as_mut() {
            c.push(coherent.map(|row| row.map(|x| x * prefactor)));
        }
    }
    let frequencies = modes.iter().flat_map(|m| m.frequencies.clone()).collect();
    let velocities = modes
        .iter()
        .flat_map(|m| {
            (0..n)
                .map(|s| {
                    let w = m.frequencies[s];
                    if active(w) {
                        std::array::from_fn(|d| m.velocity[d][s * n + s].re / (2.0 * w))
                    } else {
                        [0.0; 3]
                    }
                })
                .collect::<Vec<[f64; 3]>>()
        })
        .collect();
    Ok(Conductivity {
        mesh,
        points,
        modes: n,
        frequencies,
        velocities,
        temperatures: temperatures.clone(),
        linewidths,
        kappa,
        coherence,
        excluded_modes,
        unscattered_modes: unscattered.len(),
        omitted: OMITTED.iter().map(|s| (*s).to_string()).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_differences_wrap() {
        let mesh = [2, 3, 4];
        // (1,2,3) − (1,0,1) = (0,2,2).
        let a = (3 + 2) * 4 + 3;
        let b = 3 * 4 + 1;
        assert_eq!(difference(mesh, a, b), 2 * 4 + 2);
        // (1,0,1) − (1,2,3) = (0,−2,−2) ≡ (0,1,2).
        assert_eq!(difference(mesh, b, a), 4 + 2);
    }

    #[test]
    fn the_unit_of_conductivity_is_the_atomic_one() {
        // E_h / (a₀ t_au) ≈ 3.4e9 W/(m K) per K-normalised unit.
        assert!((WATTS_PER_METRE_KELVIN / 3.406e9 - 1.0).abs() < 1e-3);
    }
}

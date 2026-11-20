//! The Gaussian boson sampler whose photon-count statistics are a molecule's
//! Franck–Condon profile (Huh, Guerreschi, Peropadre, `McClean` and
//! Aspuru-Guzik 2015), and an exact classical simulation of its output state.
//!
//! # From the Duschinsky relation to a device
//!
//! The vibrationless initial state, seen in the final state's modes, is the
//! vacuum transformed by the Doktorov operator. Huh *et al.* (Eqs. 13–19, read
//! as arXiv:1412.8427v1) write it with the scaled Duschinsky matrix
//!
//! ```text
//! J_s = Ω′ J Ω⁻¹,   Ω = diag(√ω_k),  Ω′ = diag(√ω′_k),   δ = Ω′ K
//! ```
//!
//! and its singular value decomposition `J_s = C_L Σ C_Rᵀ` (Eq. 18), as
//! `U_Dok = R(C_L) S_Σ† R(C_R) D(J_s⁻¹δ/√2)` (Eq. 19). Acting on the vacuum the
//! first rotation does nothing, so the device is: squeezed coherent inputs —
//! single-mode squeezing `r_k = ln σ_k` (the `ln Σ` of Eq. 21) of coherent
//! amplitudes `β = Σ⁻¹ C_Lᵀ δ/√2` (Eq. 20) — through the interferometer `C_L`,
//! and photon counting in every output mode. A pattern `m` is the final
//! vibrational state `|m⟩`, at `ω_vib = Σ_k ω′_k m_k` (Eq. 16).
//! `δ` is `qemicore_opt`'s dimensionless displacement `d = Γ′^{1/2} K`.
//!
//! # The output state, built from the device
//!
//! Equivalently, with every displacement moved to the output: the state is
//! `D(α) R(C_L) S(r)|0⟩` with `α = δ/√2` (the `D_{δ/√2}` of Eq. 14) and the
//! squeezer `S(r) = exp[r(a†² − a²)/2]`. A pure Gaussian state is
//! `|ψ⟩ = ⟨0|ψ⟩ exp(½ a†ᵀ B a† + γᵀ a†)|0⟩`, and for this one
//!
//! ```text
//! B = C_L diag(tanh r_k) C_Lᵀ,   γ = (1 − B) α,
//! ⟨0|ψ⟩ = Π_k (cosh r_k)^{−1/2} · exp(−½ αᵀ (1 − B) α)
//! ```
//!
//! (all real: the Duschinsky problem has no phases). Expanding the exponential,
//! the amplitude of the pattern `m` is a **loop hafnian**,
//!
//! ```text
//! ⟨m|ψ⟩ = ⟨0|ψ⟩ · lhaf(B̃_m) / √(Π_k m_k!)
//! ```
//!
//! with `B̃_m` the matrix whose row and column `k` are repeated `m_k` times and
//! whose diagonal is `γ` — the sum over every way of pairing the photons
//! (`B`) or leaving one unpaired (`γ`). [`loop_hafnian`] evaluates it by the
//! recursion on the lowest index, memoised over subsets; the cost is
//! exponential in the photon number, which is the reason a classical machine
//! loses to the device and the reason [`MAX_PHOTONS`] exists.
//!
//! This is a different computation from `qemicore_opt::anharmonic::duschinsky`:
//! that module recurses on overlaps from `W` and `d` directly (Sharp–Rosenstock
//! / Doktorov), while this one starts from the squeezers, the interferometer
//! and the displacement a photonic device would be set to. That they agree is
//! the check that the device is right.
//!
//! # What is not here
//!
//! - Hot bands: a finite-temperature initial state is a thermal mixture (Huh
//!   *et al.* Sec. III defer it), not built.
//! - Herzberg–Teller (non-Condon) intensities, and anharmonicity in either
//!   state.
//! - Optical loss, detector inefficiency and dark counts: the state is the
//!   ideal one.
//! - The sampling itself and the photonic resource count: those consume this
//!   module from `qemicore_opt::anharmonic::quantum` and
//!   `qemicore_resource::bosonic`.

use std::f64::consts::SQRT_2;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;

/// Most modes: the patterns grow as `C(M + N, N)`, and this simulator is for
/// the few-mode cases where every pattern can be listed.
pub const MAX_MODES: usize = 8;

/// Most photons in a pattern: the loop hafnian is memoised over `2^N` subsets.
pub const MAX_PHOTONS: usize = 16;

/// Ceiling on the listed patterns.
pub const MAX_PATTERNS: usize = 200_000;

/// Smallest singular value of `J_s` accepted: below it a squeezing of more
/// than `ln(10⁶) ≈ 14` nepers (120 dB) would be asked for.
pub const MIN_SINGULAR_VALUE: f64 = 1e-6;

fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message: message.into(),
    }
}

/// The Gaussian boson sampler for one vibronic transition.
#[derive(Debug, Clone, PartialEq)]
pub struct Device {
    /// Squeezing `r_k = ln σ_k` per input mode, nepers.
    pub squeezing: Vec<f64>,
    /// `C_L`: the real orthogonal interferometer, output × input.
    pub interferometer: Matrix<f64>,
    /// `C_R` of the decomposition, for the record; it acts on the vacuum.
    pub right: Matrix<f64>,
    /// `β = Σ⁻¹ C_Lᵀ δ/√2`: the coherent amplitude of each input before its
    /// squeezer (Huh *et al.* Eq. 20).
    pub input_displacement: Vec<f64>,
    /// `α = δ/√2`: the same displacement applied at the output.
    pub output_displacement: Vec<f64>,
    /// `B = C_L diag(tanh r) C_Lᵀ`.
    pub pairing: Matrix<f64>,
    /// `γ = (1 − B) α`.
    pub loops: Vec<f64>,
    /// `⟨0|ψ⟩`.
    pub vacuum_amplitude: f64,
}

impl Device {
    /// The sampler for a transition from the vibrationless initial state.
    ///
    /// `rotation` is the Duschinsky `J` (final × initial modes), used as
    /// orthogonal; `displacement` is `δ = Γ′^{1/2} K`; wavenumbers in any one
    /// unit (only their ratios enter).
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for mismatched or empty shapes, more than
    /// [`MAX_MODES`] modes, non-positive or non-finite frequencies, a
    /// non-finite rotation or displacement, or a singular value of `J_s`
    /// below [`MIN_SINGULAR_VALUE`]; the eigensolver's failures.
    pub fn new(
        ctx: &Ctx,
        initial_wavenumbers: &[f64],
        final_wavenumbers: &[f64],
        rotation: &Matrix<f64>,
        displacement: &[f64],
    ) -> Result<Self> {
        let m = final_wavenumbers.len();
        if m == 0
            || m > MAX_MODES
            || initial_wavenumbers.len() != m
            || rotation.rows() != m
            || rotation.cols() != m
            || displacement.len() != m
        {
            return Err(invalid(
                "vibronic.device",
                format!(
                    "expected 1..={MAX_MODES} modes with matching frequencies, a square \
                     rotation and one displacement per mode"
                ),
            ));
        }
        if initial_wavenumbers
            .iter()
            .chain(final_wavenumbers)
            .any(|w| !(w.is_finite() && *w > 0.0))
            || !rotation.all_finite()
            || displacement.iter().any(|d| !d.is_finite())
        {
            return Err(invalid(
                "vibronic.device",
                "frequencies must be positive and finite; the rotation and displacement finite",
            ));
        }
        // J_s = Ω′ J Ω⁻¹.
        let mut scaled = Matrix::zeros(m, m);
        for (j, w) in initial_wavenumbers.iter().enumerate() {
            for (i, w_final) in final_wavenumbers.iter().enumerate() {
                scaled.set(i, j, w_final.sqrt() * rotation.get(i, j) / w.sqrt());
            }
        }
        // J_s J_sᵀ = C_L Σ² C_Lᵀ.
        let gram = scaled.matmul(&scaled.transpose())?;
        let (values, left) = eigh(ctx, &gram)?;
        let mut sigma = Vec::with_capacity(m);
        for value in &values {
            if !(value.is_finite() && *value >= MIN_SINGULAR_VALUE * MIN_SINGULAR_VALUE) {
                return Err(invalid(
                    "vibronic.rotation",
                    format!(
                        "the scaled Duschinsky matrix has a singular value {:.3e}, below \
                         {MIN_SINGULAR_VALUE:e}: J is singular or the frequencies are extreme",
                        value.max(0.0).sqrt()
                    ),
                ));
            }
            sigma.push(value.sqrt());
        }
        // C_R = J_sᵀ C_L Σ⁻¹.
        let mut right = scaled.transpose().matmul(&left)?;
        for (k, value) in sigma.iter().enumerate() {
            for i in 0..m {
                right.set(i, k, right.get(i, k) / value);
            }
        }
        Ok(Self::assemble(&sigma, left, right, displacement))
    }

    /// The device from the decomposition `J_s = C_L Σ C_Rᵀ` and `δ`.
    fn assemble(
        sigma: &[f64],
        left: Matrix<f64>,
        right: Matrix<f64>,
        displacement: &[f64],
    ) -> Self {
        let m = sigma.len();
        let squeezing: Vec<f64> = sigma.iter().map(|s| s.ln()).collect();
        let output_displacement: Vec<f64> = displacement.iter().map(|d| d / SQRT_2).collect();
        let input_displacement: Vec<f64> = (0..m)
            .map(|k| {
                (0..m)
                    .map(|i| left.get(i, k) * output_displacement[i])
                    .sum::<f64>()
                    / sigma[k]
            })
            .collect();
        let mut pairing = Matrix::zeros(m, m);
        for j in 0..m {
            for i in 0..m {
                let value: f64 = (0..m)
                    .map(|k| left.get(i, k) * squeezing[k].tanh() * left.get(j, k))
                    .sum();
                pairing.set(i, j, value);
            }
        }
        let loops: Vec<f64> = (0..m)
            .map(|i| {
                output_displacement[i]
                    - (0..m)
                        .map(|j| pairing.get(i, j) * output_displacement[j])
                        .sum::<f64>()
            })
            .collect();
        let quadratic: f64 = output_displacement
            .iter()
            .zip(&loops)
            .map(|(a, g)| a * g)
            .sum();
        let vacuum_amplitude = squeezing
            .iter()
            .map(|r| r.cosh().sqrt().recip())
            .product::<f64>()
            * (-0.5 * quadratic).exp();
        Self {
            squeezing,
            interferometer: left,
            right,
            input_displacement,
            output_displacement,
            pairing,
            loops,
            vacuum_amplitude,
        }
    }

    /// Number of optical modes.
    #[must_use]
    pub fn modes(&self) -> usize {
        self.squeezing.len()
    }

    /// Squeezing of each mode in decibels of quadrature variance,
    /// `20 log₁₀(e) |r|`.
    #[must_use]
    pub fn squeezing_db(&self) -> Vec<f64> {
        self.squeezing
            .iter()
            .map(|r| 20.0 * std::f64::consts::LOG10_E * r.abs())
            .collect()
    }

    /// Mean photon number at the detectors, `Σ sinh² r_k + |α|²`.
    #[must_use]
    pub fn mean_photons(&self) -> f64 {
        self.squeezing.iter().map(|r| r.sinh().powi(2)).sum::<f64>()
            + self.output_displacement.iter().map(|a| a * a).sum::<f64>()
    }

    /// The amplitude `⟨m|ψ⟩` of one photon pattern.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a pattern of the wrong length;
    /// [`QError::Unsupported`] above [`MAX_PHOTONS`] photons.
    pub fn amplitude(&self, pattern: &[usize]) -> Result<f64> {
        if pattern.len() != self.modes() {
            return Err(invalid(
                "vibronic.pattern",
                format!("expected {} modes, got {}", self.modes(), pattern.len()),
            ));
        }
        let photons: usize = pattern.iter().sum();
        if photons > MAX_PHOTONS {
            return Err(QError::Unsupported {
                what: format!("a loop hafnian over {photons} photons"),
                hint: Some(format!(
                    "the exact simulation stops at {MAX_PHOTONS} photons; that the cost \
                     grows exponentially with them is the point of the device"
                )),
            });
        }
        let mut index = Vec::with_capacity(photons);
        let mut factorial = 1.0;
        for (mode, &count) in pattern.iter().enumerate() {
            for k in 1..=count {
                index.push(mode);
                factorial *= k as f64;
            }
        }
        let repeated = |i: usize, j: usize| {
            if i == j {
                self.loops[index[i]]
            } else {
                self.pairing.get(index[i], index[j])
            }
        };
        Ok(self.vacuum_amplitude * loop_hafnian(photons, repeated) / factorial.sqrt())
    }
}

/// The loop hafnian of the symmetric `n × n` matrix `a(i, j)`: the sum over
/// partitions of `0..n` into pairs and singletons of the product of `a(i, j)`
/// over pairs and `a(i, i)` over singletons. One for `n = 0`.
///
/// Recursion on the lowest remaining index, memoised over the `2^n` subsets.
///
/// # Panics
/// If `n` exceeds [`MAX_PHOTONS`].
#[must_use]
pub fn loop_hafnian(n: usize, a: impl Fn(usize, usize) -> f64) -> f64 {
    assert!(n <= MAX_PHOTONS, "loop hafnian above {MAX_PHOTONS}");
    let full = (1_usize << n) - 1;
    let mut memo = vec![f64::NAN; 1 << n];
    memo[0] = 1.0;
    loop_hafnian_of(full, &mut memo, &a)
}

/// The loop hafnian of the rows and columns in `set`, memoised.
fn loop_hafnian_of(set: usize, memo: &mut [f64], a: &dyn Fn(usize, usize) -> f64) -> f64 {
    if !memo[set].is_nan() {
        return memo[set];
    }
    let i = set.trailing_zeros() as usize;
    let rest = set & !(1 << i);
    let mut total = a(i, i) * loop_hafnian_of(rest, memo, a);
    let mut others = rest;
    while others != 0 {
        let j = others.trailing_zeros() as usize;
        others &= others - 1;
        total += a(i, j) * loop_hafnian_of(rest & !(1 << j), memo, a);
    }
    memo[set] = total;
    total
}

/// Every pattern of at most `max_photons` photons with its amplitude.
#[derive(Debug, Clone, PartialEq)]
pub struct Gbs {
    /// The device.
    pub device: Device,
    /// `(pattern, ⟨m|ψ⟩)`, by ascending total photons and then
    /// lexicographically — the order `qemicore_opt`'s Franck–Condon profile
    /// lists final states in.
    pub amplitudes: Vec<(Vec<usize>, f64)>,
    /// `Σ|⟨m|ψ⟩|²` over the listed patterns: the probability the cutoff
    /// holds. The remainder is the chance a sample has more photons.
    pub captured: f64,
}

/// Build the device and list the amplitude of every pattern of at most
/// `max_photons` photons.
///
/// # Errors
/// As [`Device::new`]; [`QError::InvalidInput`] for a cutoff above
/// [`MAX_PHOTONS`] or a pattern count above [`MAX_PATTERNS`];
/// [`QError::MemoryExceeded`] and [`QError::Cancelled`].
pub fn run(
    ctx: &Ctx,
    initial_wavenumbers: &[f64],
    final_wavenumbers: &[f64],
    rotation: &Matrix<f64>,
    displacement: &[f64],
    max_photons: usize,
) -> Result<Gbs> {
    ctx.check_cancelled()?;
    let device = Device::new(
        ctx,
        initial_wavenumbers,
        final_wavenumbers,
        rotation,
        displacement,
    )?;
    if max_photons > MAX_PHOTONS {
        return Err(invalid(
            "vibronic.max_photons",
            format!("at most {MAX_PHOTONS} photons per pattern"),
        ));
    }
    let patterns = patterns(device.modes(), max_photons)?;
    ctx.memory().check(
        (patterns.len() as u64).saturating_mul(8 * device.modes() as u64 + 64)
            + (8_u64 << max_photons),
    )?;
    let mut amplitudes = Vec::with_capacity(patterns.len());
    let mut captured = 0.0;
    for (index, pattern) in patterns.into_iter().enumerate() {
        if index % 256 == 0 {
            ctx.check_cancelled()?;
        }
        let amplitude = device.amplitude(&pattern)?;
        captured += amplitude * amplitude;
        amplitudes.push((pattern, amplitude));
    }
    Ok(Gbs {
        device,
        amplitudes,
        captured,
    })
}

/// Patterns of `modes` modes with at most `max_photons` in total, by
/// ascending total and then lexicographically.
fn patterns(modes: usize, max_photons: usize) -> Result<Vec<Vec<usize>>> {
    let mut out = Vec::new();
    for total in 0..=max_photons {
        let mut current = vec![0; modes];
        fill(&mut current, 0, total, &mut out);
        if out.len() > MAX_PATTERNS {
            return Err(invalid(
                "vibronic.max_photons",
                format!(
                    "{max_photons} photons in {modes} modes is more than {MAX_PATTERNS} patterns"
                ),
            ));
        }
    }
    Ok(out)
}

/// Lexicographically ascending compositions of `left` over `current[slot..]`.
fn fill(current: &mut Vec<usize>, slot: usize, left: usize, out: &mut Vec<Vec<usize>>) {
    if slot + 1 == current.len() {
        current[slot] = left;
        out.push(current.clone());
        current[slot] = 0;
        return;
    }
    for here in 0..=left {
        current[slot] = here;
        fill(current, slot + 1, left - here, out);
    }
    current[slot] = 0;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No frequency change and no rotation: a coherent state of amplitude
    /// `δ/√2`, a Poisson distribution of mean `δ²/2` — the displaced-oscillator
    /// Franck–Condon factors `e^{−S} Sⁿ/n!` with `S = δ²/2`.
    #[test]
    fn a_pure_displacement_is_a_poisson_progression() {
        let ctx = Ctx::new();
        let delta = 1.3;
        let gbs = run(
            &ctx,
            &[1000.0],
            &[1000.0],
            &Matrix::identity(1),
            &[delta],
            12,
        )
        .unwrap();
        assert!(gbs.device.squeezing[0].abs() < 1e-14);
        let s = 0.5 * delta * delta;
        let mut factorial = 1.0;
        for (n, (pattern, amplitude)) in gbs.amplitudes.iter().enumerate() {
            assert_eq!(pattern, &[n]);
            if n > 0 {
                factorial *= n as f64;
            }
            let poisson = (-s).exp() * s.powi(i32::try_from(n).unwrap()) / factorial;
            assert!((amplitude * amplitude - poisson).abs() < 1e-14, "{n}");
        }
        assert!((gbs.device.mean_photons() - s).abs() < 1e-14);
    }

    /// A frequency change alone: a squeezed vacuum with only even counts and
    /// `|⟨2k|ψ⟩|² = (2k)!/(4^k k!²) · tanh^{2k} r / cosh r`, and the sum rule.
    #[test]
    fn a_frequency_change_is_a_squeezed_vacuum() {
        let ctx = Ctx::new();
        let (w, w_final) = (1000.0, 1600.0);
        let gbs = run(&ctx, &[w], &[w_final], &Matrix::identity(1), &[0.0], 16).unwrap();
        let r = 0.5 * (w_final / w).ln();
        assert!((gbs.device.squeezing[0] - r).abs() < 1e-14);
        let t = r.tanh();
        for (pattern, amplitude) in &gbs.amplitudes {
            let n = pattern[0];
            if n % 2 == 1 {
                assert!(amplitude.abs() < 1e-15);
                continue;
            }
            let k = n / 2;
            let mut ratio = 1.0; // (2k)! / (4^k k!^2)
            for j in 1..=k {
                ratio *= (2 * j - 1) as f64 / (2 * j) as f64;
            }
            let expected = ratio * t.powi(2 * i32::try_from(k).unwrap()) / r.cosh();
            assert!((amplitude * amplitude - expected).abs() < 1e-14, "{n}");
        }
        assert!((gbs.captured - 1.0).abs() < 1e-5, "{}", gbs.captured);
    }

    #[test]
    fn the_loop_hafnian_counts_partitions() {
        // All-ones: the telephone numbers 1, 1, 2, 4, 10, 26, 76.
        let counts: Vec<f64> = (0..7).map(|n| loop_hafnian(n, |_, _| 1.0)).collect();
        assert_eq!(counts, [1.0, 1.0, 2.0, 4.0, 10.0, 26.0, 76.0]);
        // Zero diagonal: the hafnian, (n−1)!! perfect matchings for even n.
        let hafnian: Vec<f64> = (0..7)
            .map(|n| loop_hafnian(n, |i, j| if i == j { 0.0 } else { 1.0 }))
            .collect();
        assert_eq!(hafnian, [1.0, 0.0, 1.0, 0.0, 3.0, 0.0, 15.0]);
    }

    #[test]
    fn the_device_decomposes_the_scaled_duschinsky_matrix() {
        let ctx = Ctx::new();
        let (c, s) = (0.8_f64, 0.6_f64);
        let mut j = Matrix::zeros(2, 2);
        j.set(0, 0, c);
        j.set(0, 1, -s);
        j.set(1, 0, s);
        j.set(1, 1, c);
        let (wi, wf) = ([900.0, 1500.0], [800.0, 1700.0]);
        let device = Device::new(&ctx, &wi, &wf, &j, &[0.4, -0.7]).unwrap();
        // C_L e^{r} C_Rᵀ rebuilds Ω′ J Ω⁻¹.
        for (row, w_final) in wf.iter().enumerate() {
            for (col, w) in wi.iter().enumerate() {
                let rebuilt: f64 = (0..2)
                    .map(|k| {
                        device.interferometer.get(row, k)
                            * device.squeezing[k].exp()
                            * device.right.get(col, k)
                    })
                    .sum();
                let expected = w_final.sqrt() * j.get(row, col) / w.sqrt();
                assert!((rebuilt - expected).abs() < 1e-13);
            }
        }
        assert!(Device::new(&ctx, &wi, &wf, &Matrix::zeros(2, 2), &[0.0, 0.0]).is_err());
        assert!(Device::new(&ctx, &wi, &[800.0], &j, &[0.0, 0.0]).is_err());
        assert!(device.amplitude(&[1]).is_err());
        assert!(device.amplitude(&[17, 0]).is_err());
    }
}

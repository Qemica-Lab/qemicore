//! Iterative stockholder populations with integer-reference interpolation.
//!
//! Bultinck et al., J. Chem. Phys. 126, 144111 (2007), Eqs. (18)-(19),
//! DOI 10.1063/1.2715563. Reference generation is a separate provider: this
//! kernel never invents an ionic density or extrapolates outside its range.
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{dual::Real, reduce, workspace::Reservation};

/// Fixed-point controls, not a physical charge-accuracy target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Maximum population updates; at least one.
    pub max_iterations: u32,
    /// Maximum absolute fixed-point residual and unassigned mass, in electrons.
    pub convergence: f64,
    /// Linear mixing of the next reference populations, in (0,1].
    pub mixing: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            max_iterations: 200,
            convergence: 1e-6,
            mixing: 1.0,
        }
    }
}

impl Settings {
    /// Validate bounded iteration and finite convergence/mixing controls.
    /// # Errors
    /// Refuses invalid controls.
    pub fn validate(self) -> Result<Self> {
        if self.max_iterations == 0
            || self.max_iterations > 10_000
            || !self.convergence.is_finite()
            || self.convergence <= 0.0
            || !self.mixing.is_finite()
            || self.mixing <= 0.0
            || self.mixing > 1.0
        {
            return Err(invalid(
                "requires 1..10000 iterations, positive finite convergence and mixing in (0,1]",
            ));
        }
        Ok(self)
    }
}

/// Raw discrete fixed-point result. No rescaling enforces an electron count.
#[derive(Debug, Clone, PartialEq)]
pub struct Partition {
    /// Populations obtained by the final partition, in atom order.
    pub populations: Vec<f64>,
    /// Populations defining the interpolated references used for that partition.
    pub reference_populations: Vec<f64>,
    /// True only when the unmixed residual and unassigned mass meet the threshold.
    pub converged: bool,
    /// Number of partition evaluations, including the first.
    pub iterations: u32,
    /// Maximum absolute difference of populations and reference populations.
    pub residual: f64,
    /// Molecular electron count on the supplied quadrature.
    pub electrons: f64,
    /// Reference promolecule count on the same quadrature.
    pub promolecule_electrons: f64,
    /// Molecular density at points where every reference underflows to zero.
    pub unassigned_electrons: f64,
}

/// Working memory, excluding supplied arrays and provider-owned storage.
/// Every integer-reference callback writes a supplied output slice; additional
/// callback allocations must be admitted against the same parent context.
/// Returned vectors are caller-owned/admission-only after the call.
/// # Errors
/// Refuses empty/overflowing dimensions.
pub fn workspace_bytes(atoms: usize, points: usize) -> Result<u64> {
    if atoms == 0 || points == 0 {
        return Err(invalid("requires atoms and quadrature points"));
    }
    let bytes = atoms
        .checked_add(8)
        .and_then(|n| n.checked_mul(points))
        .and_then(|n| n.checked_mul(8))
        .and_then(|n| atoms.checked_mul(256).and_then(|a| n.checked_add(a)))
        .and_then(|n| n.checked_add(4096 + (1 << 20) - 1))
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| invalid("workspace size overflow"))?;
    u64::try_from((bytes >> 20) << 20).map_err(|_| invalid("workspace size overflow"))
}

/// Iterate populations against supplied finite, nonnegative integer-ion samples.
/// `ranges[a]` gives inclusive integer population bounds; `initial[a]` must
/// lie inside them. The callback overwrites all samples for (atom, electrons).
/// It must return the same fixed, spherically averaged reference every time.
/// Their all-space normalization and physical identity are provider duties.
///
/// Weights and molecular density must be nonnegative. Zero-reference points
/// are not divided by a floor: their unassigned molecular mass is reported.
/// A cycle limit returns `converged=false` with the actual last partition.
/// No uniqueness, grid convergence or charge-accuracy guarantee is supplied.
///
/// # Errors
/// Refuses malformed arrays/controls, negative/nonfinite samples, out-of-range
/// reference populations, callback failures, memory exhaustion and cancellation.
// One loop owns the current references and every scratch array, including the
// exact pair of populations used to report the final unmixed residual.
#[allow(clippy::too_many_lines)]
pub fn partition_grid<F>(
    ctx: &Ctx,
    weights: &[f64],
    density: &[f64],
    initial: &[f64],
    ranges: &[[u32; 2]],
    settings: Settings,
    mut reference: F,
) -> Result<Partition>
where
    F: FnMut(&Ctx, usize, u32, &mut [f64]) -> Result<()>,
{
    ctx.check_cancelled()?;
    settings.validate()?;
    if density.len() != weights.len()
        || ranges.len() != initial.len()
        || ranges.iter().any(|r| r[0] > r[1])
    {
        return Err(invalid(
            "array dimensions or reference ranges are inconsistent",
        ));
    }
    let bytes = workspace_bytes(initial.len(), weights.len())?;
    let _memory = Reservation::new(ctx, bytes)?;
    let mut weighted = Vec::with_capacity(weights.len());
    for (&w, &rho) in weights.iter().zip(density) {
        ctx.check_cancelled()?;
        if !w.is_finite() || w < 0.0 || !rho.is_finite() || rho < 0.0 {
            return Err(invalid(
                "quadrature weights and molecular density must be finite and nonnegative",
            ));
        }
        weighted.push(finite(w * rho)?);
    }
    let electrons = finite(reduce::sum(&weighted))?;
    let mut current = initial.to_vec();
    let mut atomic = vec![vec![0.0; weights.len()]; initial.len()];
    let mut low = vec![0.0; weights.len()];
    let mut high = low.clone();
    let mut promo = low.clone();
    let mut terms = low.clone();
    for iteration in 1..=settings.max_iterations {
        ctx.check_cancelled()?;
        promo.fill(0.0);
        for (a, &population) in current.iter().enumerate() {
            let (lower, upper, fraction) = bracket(population, ranges[a])?;
            low.fill(f64::NAN);
            reference(ctx, a, lower, &mut low)?;
            if upper == lower {
                high.copy_from_slice(&low);
            } else {
                high.fill(f64::NAN);
                reference(ctx, a, upper, &mut high)?;
            }
            for i in 0..weights.len() {
                if i % 256 == 0 {
                    ctx.check_cancelled()?;
                }
                if !low[i].is_finite() || low[i] < 0.0 || !high[i].is_finite() || high[i] < 0.0 {
                    return Err(invalid(
                        "integer references must overwrite every sample with finite nonnegative density",
                    ));
                }
                atomic[a][i] = finite(interpolate(low[i], high[i], fraction))?;
                promo[i] = finite(promo[i] + atomic[a][i])?;
            }
        }
        let mut populations = Vec::with_capacity(initial.len());
        for own in &atomic {
            for i in 0..weights.len() {
                if i % 256 == 0 {
                    ctx.check_cancelled()?;
                }
                terms[i] = if promo[i] > 0.0 {
                    weighted[i] * (own[i] / promo[i])
                } else {
                    0.0
                };
            }
            populations.push(finite(reduce::sum(&terms))?);
        }
        for i in 0..weights.len() {
            terms[i] = finite(weights[i] * promo[i])?;
        }
        let promolecule_electrons = finite(reduce::sum(&terms))?;
        for i in 0..weights.len() {
            terms[i] = if promo[i] == 0.0 { weighted[i] } else { 0.0 };
        }
        let unassigned_electrons = finite(reduce::sum(&terms))?;
        let residual = populations
            .iter()
            .zip(&current)
            .fold(0.0_f64, |v, (a, b)| v.max((a - b).abs()));
        let converged =
            residual <= settings.convergence && unassigned_electrons <= settings.convergence;
        let result = Partition {
            populations,
            reference_populations: current.clone(),
            converged,
            iterations: iteration,
            residual,
            electrons,
            promolecule_electrons,
            unassigned_electrons,
        };
        if converged || iteration == settings.max_iterations {
            return Ok(result);
        }
        for (old, &next) in current.iter_mut().zip(&result.populations) {
            *old = interpolate(*old, next, settings.mixing);
        }
    }
    // Settings require at least one iteration.
    Err(invalid("iteration loop was empty"))
}

fn bracket(population: f64, range: [u32; 2]) -> Result<(u32, u32, f64)> {
    if !population.is_finite()
        || population < f64::from(range[0])
        || population > f64::from(range[1])
    {
        return Err(invalid(
            "population lies outside the supplied integer-reference range; extrapolation is not supported",
        ));
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let lower = population.floor() as u32;
    let fraction = population - f64::from(lower);
    let upper = if fraction == 0.0 {
        lower
    } else {
        lower
            .checked_add(1)
            .ok_or_else(|| invalid("reference population overflow"))?
    };
    Ok((lower, upper, fraction))
}

fn interpolate<T: Real>(low: T, high: T, fraction: T) -> T {
    (T::from_f64(1.0) - fraction) * low + fraction * high
}
fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "hirshfeld_i".into(),
        message: message.into(),
    }
}
fn finite(value: f64) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(QError::Numeric {
            operation: "Hirshfeld-I partition".into(),
            message: "nonfinite arithmetic".into(),
        })
    }
}

#[cfg(test)]
mod tests;

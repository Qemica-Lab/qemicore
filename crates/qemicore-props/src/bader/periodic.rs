//! Supplied real/complex density to regular periodic site populations.
//!
//! The caller asserts basis/cell compatibility and the reference-charge
//! convention. No periodic SCF state, core reconstruction, density positivity
//! between samples, normalization or physical charge accuracy is inferred.
//! Ambiguous maxima retain raw integrals and never receive fallback charges.

use super::{
    Basin, Ctx, Grid, Length, Partition, Reservation, Result, association, finite, invalid,
};
use crate::field::{self, FieldScalar};
use qemicore_tensor::{basis::Basis, dense::Matrix, reduce};

pub mod convergence;

/// Versioned sampling, periodic partition and geometric association composition.
pub const METHOD: &str = "periodic-density-sites-orthogonal/1";
/// Versioned native Bravais sampling, partition and actual-cell site association.
pub const BRAVAIS_METHOD: &str = "periodic-density-sites-bravais/1";
const CHUNK: usize = 256;

impl Populations<'_> {
    /// Actual sampling/partition/association composition convention.
    #[must_use]
    pub fn method(&self) -> &'static str {
        if self.grid.is_bravais() {
            BRAVAIS_METHOD
        } else {
            METHOD
        }
    }
}

/// Caller-asserted meaning of density and corresponding supplied site charges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Convention {
    /// Density includes all electrons; site reference charges denote nuclei.
    AllElectron,
    /// Density includes only valence electrons; charges denote ionic cores.
    /// No absent core density or charge is added by this API.
    ValenceOnly,
}

/// Ordered site with an explicit charge in units of positive elementary charge.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Site {
    /// Original Cartesian coordinates, not silently wrapped in the result.
    pub position: [Length; 3],
    /// Finite nonnegative caller-supplied nuclear or ionic-core charge.
    pub reference_charge: f64,
}

/// Exactly Hermitian matrices in the supplied basis's coefficient convention.
/// Collinear inputs determine total and spin together, avoiding inconsistent
/// independent total/spin matrices. Sampled alpha and beta must be nonnegative.
#[derive(Clone, Copy)]
pub enum Density<'a, S: FieldScalar<Density = f64>> {
    /// Spin-summed density; no spin populations are invented.
    Total(&'a Matrix<S>),
    /// Separate alpha and beta densities; spin means alpha minus beta.
    Collinear {
        /// Alpha-electron density.
        alpha: &'a Matrix<S>,
        /// Beta-electron density.
        beta: &'a Matrix<S>,
    },
}

/// Raw integrals for one maximum, including geometrically unresolved basins.
#[derive(Debug, Clone)]
pub struct BasinIntegral {
    /// Unmodified discrete maximum diagnostics.
    pub maximum: Basin,
    /// Integrated electron population, not renormalized.
    pub electrons: f64,
    /// Integrated basin volume in Bohr cubed.
    pub volume_bohr3: f64,
    /// Integrated alpha-minus-beta population, if supplied.
    pub spin: Option<f64>,
}

/// Complete result, with sampling/result storage charged until drop.
/// Input matrices/provider ownership and provider-internal scratch are additional.
#[derive(Debug)]
pub struct Populations<'ctx> {
    /// Exact supplied periodic sample grid.
    pub grid: Grid,
    /// Caller-asserted all-electron or valence convention.
    pub convention: Convention,
    /// Original ordered sites and reference charges.
    pub sites: Vec<Site>,
    /// Every basin, in native representative order.
    pub basins: Vec<BasinIntegral>,
    /// Complete independent geometric acceptance/rejection evidence.
    pub association: association::Association<'ctx>,
    /// Reference charge minus population; absent for unassigned sites.
    pub charges: Vec<Option<f64>>,
    /// Site alpha-minus-beta population; absent for unassigned sites/no spin.
    pub spins: Option<Vec<Option<f64>>>,
    /// Direct grid integral of total density.
    pub electrons: f64,
    /// Direct grid integral of alpha minus beta, if supplied.
    pub spin: Option<f64>,
    /// Sum of all reference charges minus the direct electron integral.
    /// Defined even when individual site charges are unresolved.
    pub cell_charge: f64,
    /// Raw electron population in all unassigned basins.
    pub unassigned_electrons: f64,
    /// Basin electron sum minus direct electron integral, not an error bound.
    pub partition_difference: f64,
    /// Basin volume sum minus grid volume, not a convergence certificate.
    pub volume_difference_bohr3: f64,
    /// Basin spin sum minus direct spin integral, if supplied.
    pub spin_partition_difference: Option<f64>,
    _memory: Reservation<'ctx>,
}

fn retained_bytes(points: usize, sites: usize) -> Result<u64> {
    // Two sampled fields; three basin output fields; complete returned rows;
    // positions, nullable site fields, fixed chunk, reduction/container padding.
    let bytes = points
        .checked_mul(5 * size_of::<f64>() + size_of::<BasinIntegral>())
        .and_then(|v| v.checked_add(sites.checked_mul(128)?))
        .and_then(|v| v.checked_add(CHUNK * size_of::<[Length; 3]>() + 8192))
        .filter(|&n| isize::try_from(n).is_ok())
        .and_then(|v| v.checked_add((1 << 20) - 1))
        .ok_or_else(|| invalid("periodic population storage overflow"))?;
    u64::try_from((bytes >> 20) << 20).map_err(|_| invalid("periodic population storage overflow"))
}

/// Conservative peak for complete sampling, integration, association and result.
/// Includes worst-case one basin per sample and both spin fields. Excludes the
/// caller's inputs and any provider-internal scratch. No allocations are made.
///
/// # Errors
/// Refuses nonperiodic grids, empty/excessive site counts, zero basis dimension
/// and arithmetic overflow. It does not certify density or cell compatibility.
pub fn workspace_bytes<S: FieldScalar<Density = f64>>(
    grid: &Grid,
    functions: usize,
    sites: usize,
) -> Result<u64> {
    if !grid.is_periodic() {
        return Err(invalid(
            "periodic populations require a fully periodic grid",
        ));
    }
    let n = grid.len();
    [
        retained_bytes(n, sites)?,
        super::partition_bytes(n)?,
        super::integration_bytes::<f64>(n)?,
        field::workspace_bytes::<S>(functions)?,
        association::workspace_bytes(n, sites)?,
    ]
    .into_iter()
    .try_fold(0u64, |a, b| {
        a.checked_add(b)
            .ok_or_else(|| invalid("periodic population peak overflow"))
    })
}

/// Sample a supplied representation and return raw periodic/site populations.
/// The provider must describe the supplied orthogonal cell; the generic basis
/// interface cannot establish this, nor that the density is an SCF solution.
/// No samples are clamped, rescaled or silently dropped. Exact Hermiticity is
/// checked by the shared field evaluator, including complex off-diagonal terms.
///
/// # Errors
/// Refuses nonperiodic grids, malformed matrices/sites/radius, negative sampled
/// electron channels, zero total density, overflow, exhausted memory, provider
/// failures and cancellation. No partial result escapes on any failure.
pub fn run<'ctx, B: Basis + ?Sized>(
    ctx: &'ctx Ctx,
    basis: &B,
    density: Density<'_, B::Value>,
    grid: &Grid,
    sites: &[Site],
    radius: Length,
    convention: Convention,
) -> Result<Populations<'ctx>>
where
    B::Value: FieldScalar<Density = f64>,
{
    ctx.check_cancelled()?;
    let bytes = workspace_bytes::<B::Value>(grid, basis.dimension(), sites.len())?;
    if !radius.as_bohr().is_finite() || radius.as_bohr() <= 0. {
        return Err(invalid("association radius must be finite and positive"));
    }
    for site in sites {
        if !site.reference_charge.is_finite()
            || site.reference_charge < 0.
            || site.position.iter().any(|p| !p.as_bohr().is_finite())
        {
            return Err(invalid(
                "site coordinates/charges must be finite; charges nonnegative",
            ));
        }
    }
    ctx.memory().check(bytes)?;
    let memory = Reservation::new(ctx, retained_bytes(grid.len(), sites.len())?)?;
    let mut rho = vec![0.; grid.len()];
    let mut buffer = vec![0.; grid.len()];
    let has_spin = sample_densities(ctx, basis, density, grid, &mut rho, &mut buffer)?;
    let partition = Partition::new(ctx, grid, &rho)?;
    let positions: Vec<_> = sites.iter().map(|s| s.position).collect();
    let association = association::run(ctx, &partition, &positions, radius)?;
    let n = partition.basins().len();
    let mut populations = vec![0.; n];
    let mut volumes = vec![0.; n];
    let mut spin_populations = has_spin.then(|| vec![0.; n]);
    partition.integrate_into(ctx, &rho, &mut populations)?;
    let electrons = integral(ctx, rho.iter().copied(), grid.cell_volume())?;
    let spin = if let Some(out) = &mut spin_populations {
        partition.integrate_into(ctx, &buffer, out)?;
        Some(integral(ctx, buffer.iter().copied(), grid.cell_volume())?)
    } else {
        None
    };
    buffer.fill(1.);
    partition.integrate_into(ctx, &buffer, &mut volumes)?;
    let mut charges = vec![None; sites.len()];
    let mut spins = has_spin.then(|| vec![None; sites.len()]);
    let mut basins = Vec::with_capacity(n);
    for (i, maximum) in partition.basins().iter().enumerate() {
        ctx.check_cancelled()?;
        let spin = spin_populations.as_ref().map(|values| values[i]);
        if let Some(site) = association.basins[i].site {
            charges[site] = Some(finite(sites[site].reference_charge - populations[i])?);
            if let Some(values) = &mut spins {
                values[site] = spin;
            }
        }
        basins.push(BasinIntegral {
            maximum: maximum.clone(),
            electrons: populations[i],
            volume_bohr3: volumes[i],
            spin,
        });
    }
    let partition_difference = finite(integral(ctx, populations.iter().copied(), 1.)? - electrons)?;
    let volume_difference_bohr3 = finite(
        integral(ctx, volumes.iter().copied(), 1.)?
            - finite(grid.len() as f64 * grid.cell_volume())?,
    )?;
    let spin_partition_difference = spin_populations
        .as_ref()
        .zip(spin)
        .map(|(values, total)| finite(integral(ctx, values.iter().copied(), 1.)? - total))
        .transpose()?;
    let unassigned_electrons = integral(
        ctx,
        populations
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| association.basins[i].site.is_none().then_some(p)),
        1.,
    )?;
    let cell_charge =
        finite(integral(ctx, sites.iter().map(|s| s.reference_charge), 1.)? - electrons)?;
    ctx.child("bader_periodic_publish")
        .progress(Some(n as u64), None, Some(1.));
    ctx.check_cancelled()?;
    Ok(Populations {
        grid: grid.clone(),
        convention,
        sites: sites.to_vec(),
        basins,
        association,
        charges,
        spins,
        electrons,
        spin,
        cell_charge,
        unassigned_electrons,
        partition_difference,
        volume_difference_bohr3,
        spin_partition_difference,
        _memory: memory,
    })
}

fn sample_densities<B: Basis + ?Sized>(
    ctx: &Ctx,
    basis: &B,
    density: Density<'_, B::Value>,
    grid: &Grid,
    rho: &mut [f64],
    buffer: &mut [f64],
) -> Result<bool>
where
    B::Value: FieldScalar<Density = f64>,
{
    match density {
        Density::Total(p) => {
            sample(ctx, basis, p, grid, rho)?;
            Ok(false)
        }
        Density::Collinear { alpha, beta } => {
            sample(ctx, basis, alpha, grid, rho)?;
            sample(ctx, basis, beta, grid, buffer)?;
            for i in 0..grid.len() {
                if i.is_multiple_of(CHUNK) {
                    ctx.check_cancelled()?;
                }
                let (a, b) = (rho[i], buffer[i]);
                rho[i] = finite(a + b)?;
                buffer[i] = finite(a - b)?;
            }
            Ok(true)
        }
    }
}

fn sample<B: Basis + ?Sized>(
    ctx: &Ctx,
    basis: &B,
    density: &Matrix<B::Value>,
    grid: &Grid,
    output: &mut [f64],
) -> Result<()>
where
    B::Value: FieldScalar<Density = f64>,
{
    let mut points = Vec::with_capacity(CHUNK);
    for (chunk, out) in output.chunks_mut(CHUNK).enumerate() {
        ctx.check_cancelled()?;
        points.clear();
        for offset in 0..out.len() {
            points.push(
                grid.point(chunk * CHUNK + offset)
                    .ok_or_else(|| invalid("invalid sample index"))?,
            );
        }
        field::density_into(ctx, basis, density, &points, out)?;
        if out.iter().any(|&rho| rho < 0.) {
            return Err(invalid(
                "sampled electron density channels must be nonnegative",
            ));
        }
        ctx.child("bader_periodic_sample").progress(
            Some((chunk * CHUNK + out.len()) as u64),
            None,
            None,
        );
        ctx.check_cancelled()?;
    }
    Ok(())
}

fn integral(ctx: &Ctx, values: impl Iterator<Item = f64>, weight: f64) -> Result<f64> {
    finite(reduce::try_sum_in_order(
        0.,
        values.enumerate().map(|(i, value)| {
            if i.is_multiple_of(CHUNK) {
                ctx.check_cancelled()?;
            }
            finite(value * weight)
        }),
    )?)
}

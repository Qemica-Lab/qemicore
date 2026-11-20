//! Analytic angular projections with native radial quadrature and admission.
//! Same-radius channel products are integrated: this is not a separable ECP.

use super::{
    PreparedShell, analytic_projection, exponent_limits, invalid, numeric, radial_nodes,
    separate_terms, triangle,
};
use qemicore_basis::ecp::{ProjectorChannel, SemilocalEcp};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{
    basis::SampleScalar,
    dual::Real,
    reduce::{dot_real, sum, sum_real},
    workspace::Reservation,
};

pub(super) mod extended;

/// Retains conservative scratch admission for the entire result lifetime, so
/// simultaneously held fine/coarse grids are priced together. Prepared shells
/// are caller-owned and excluded. No polar-grid/error field exists here.
#[derive(Debug)]
pub(super) struct RadialIntegral<'a, R> {
    pub(super) order: usize,
    pub(super) matrix: Vec<R>,
    pub(super) term_matrices: Vec<Vec<R>>,
    _memory: Reservation<'a>,
}

#[derive(Debug)]
pub(super) struct Difference {
    pub(super) net: f64,
    pub(super) terms: Vec<f64>,
    pub(super) term_sum: f64,
}

impl<R: Real + SampleScalar> RadialIntegral<'_, R> {
    /// Compare the SAME basis/model at two radial orders in one scalar channel.
    /// These changes are convergence diagnostics, never certified error bounds.
    pub(super) fn difference(&self, coarse: &Self, channel: fn(R) -> f64) -> Result<Difference> {
        if self.order <= coarse.order
            || self.matrix.len() != coarse.matrix.len()
            || self.term_matrices.len() != coarse.term_matrices.len()
            || self
                .term_matrices
                .iter()
                .zip(&coarse.term_matrices)
                .any(|(a, b)| a.len() != b.len())
        {
            return Err(invalid(
                "radial comparison requires matching shapes and a lower coarse order",
            ));
        }
        let change = |a: &[R], b: &[R]| -> Result<f64> {
            let mut maximum = 0.0_f64;
            for (&a, &b) in a.iter().zip(b) {
                let delta = (channel(a) - channel(b)).abs();
                if !a.is_finite() || !b.is_finite() || !delta.is_finite() {
                    return Err(numeric("nonfinite radial comparison value or derivative"));
                }
                maximum = maximum.max(delta);
            }
            Ok(maximum)
        };
        let net = change(&self.matrix, &coarse.matrix)?;
        let terms = self
            .term_matrices
            .iter()
            .zip(&coarse.term_matrices)
            .map(|(a, b)| change(a, b))
            .collect::<Result<Vec<_>>>()?;
        let term_sum = sum(&terms);
        if !term_sum.is_finite() {
            return Err(numeric("nonfinite termwise radial change sum"));
        }
        Ok(Difference {
            net,
            terms,
            term_sum,
        })
    }
}

/// Bounded quote includes four radial pair arrays, retained term triangles,
/// matrix/projections, term scratch and radial-grid construction. The fixed
/// allowance covers vector metadata and small preparation overhead and ensures
/// admission is tracked even for tiny fixtures.
pub(super) fn workspace_bytes<R>(nbf: usize, terms: usize, radial: usize) -> Result<u64> {
    bounded_workspace_bytes::<R>(nbf, terms, radial, 512)
}

fn bounded_workspace_bytes<R>(
    nbf: usize,
    terms: usize,
    radial: usize,
    limit: usize,
) -> Result<u64> {
    if !(1..=32).contains(&nbf) || terms > 48 || !(16..=limit).contains(&radial) {
        return Err(invalid(
            "require 1..=32 AOs, at most 48 terms and an admitted radial node count",
        ));
    }
    let pairs = nbf * (nbf + 1) / 2;
    let scalars = 4 * pairs * radial + terms * pairs + nbf * nbf + 9 * nbf + 2 * radial;
    let fixed = (1 << 20) + (8 * radial + 128) * size_of::<f64>();
    let bytes = scalars
        .checked_mul(size_of::<R>())
        .and_then(|n| n.checked_add(fixed))
        .ok_or_else(|| invalid("radial workspace quote overflow"))?;
    u64::try_from(bytes).map_err(|_| invalid("radial workspace quote overflow"))
}

fn validate<R: Real + SampleScalar>(
    ctx: &Ctx,
    shells: &[PreparedShell<'_>],
    offsets: &[[R; 3]],
    model: &SemilocalEcp,
    spread_limit: f64,
    displacement_limit: f64,
) -> Result<(usize, f64, f64)> {
    ctx.check_cancelled()?;
    super::require_spd_channels(model)?;
    if shells.is_empty()
        || shells.len() > 32
        || shells.len() != offsets.len()
        || offsets.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(invalid(
            "require 1..=32 shells and matching finite offset channels",
        ));
    }
    let mut nbf = 0;
    for (shell, &offset) in shells.iter().zip(offsets) {
        if shell.shell.l > 2
            || shell.offset != nbf
            || shell.shell.coefficients.iter().any(|c| c.abs() > 1e6)
        {
            return Err(invalid(
                "require contiguous s/p/d shells and bounded coefficients",
            ));
        }
        nbf += shell.shell.size();
        if nbf > 32 {
            return Err(invalid("analytic radial domain is limited to 32 AOs"));
        }
        // Fixed-stack projection validates mutable primitive/component/transform
        // shapes before the radial buffers are allocated.
        analytic_projection::project(ctx, shell, 0., offset)?;
    }
    let (min, max) = exponent_limits(shells.iter().map(|s| s.shell), model);
    if min < 1e-6
        || max > 1e6
        || max / min > spread_limit
        || model
            .channels()
            .iter()
            .flat_map(ProjectorChannel::corrections)
            .any(|t| t.coefficient().abs() > 1e6)
        || offsets.iter().any(|o| {
            let d = o.map(Real::value);
            (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() * max.sqrt() > displacement_limit
        })
    {
        return Err(invalid(
            "analytic radial input exceeds the selected bounded domain",
        ));
    }
    Ok((nbf, 1. / min.sqrt(), max / min))
}

pub(super) fn integrate<'a, R: Real + SampleScalar>(
    ctx: &'a Ctx,
    shells: &[PreparedShell<'_>],
    offsets: &[[R; 3]],
    model: &SemilocalEcp,
    radial: usize,
) -> Result<RadialIntegral<'a, R>> {
    let (nbf, scale, spread) = validate(ctx, shells, offsets, model, 4096., 8.)?;
    let terms = model.channels().iter().map(|c| c.corrections().len()).sum();
    let memory = Reservation::new(ctx, workspace_bytes::<R>(nbf, terms, radial)?)?;
    let (nodes, weights) = radial_nodes(radial, spread);
    assemble(
        ctx,
        shells,
        offsets,
        model,
        nbf,
        Grid {
            scale,
            nodes,
            weights,
            memory,
        },
    )
}

struct Grid<'a> {
    scale: f64,
    nodes: Vec<f64>,
    weights: Vec<f64>,
    memory: Reservation<'a>,
}

fn assemble<'a, R: Real + SampleScalar>(
    ctx: &'a Ctx,
    shells: &[PreparedShell<'_>],
    offsets: &[[R; 3]],
    model: &SemilocalEcp,
    nbf: usize,
    grid: Grid<'a>,
) -> Result<RadialIntegral<'a, R>> {
    let Grid {
        scale,
        nodes,
        weights,
        memory,
    } = grid;
    let radial = nodes.len();
    let pairs = nbf * (nbf + 1) / 2;
    let mut integrands = vec![R::ZERO; pairs * radial];
    let mut samples = vec![R::ZERO; 3 * pairs * radial];
    let mut rule = Vec::with_capacity(radial);
    let mut projections = vec![R::ZERO; 9 * nbf];
    for (index, (&t, &weight)) in nodes.iter().zip(&weights).enumerate() {
        ctx.check_cancelled()?;
        let radius = scale * t / (1. - t);
        let jacobian = scale / (1. - t).powi(2);
        let measure = weight * jacobian;
        rule.push((radius, measure));
        for (shell, &offset) in shells.iter().zip(offsets) {
            let values = analytic_projection::project(ctx, shell, radius, offset)?;
            for (row, values) in values.iter().enumerate().take(shell.shell.size()) {
                let start = 9 * (shell.offset + row);
                projections[start..start + 9].copy_from_slice(values);
            }
        }
        let mut radial_weights = [0.; 3];
        for channel in model.channels() {
            let mut values = [0.; 16];
            for (value, term) in values.iter_mut().zip(channel.corrections()) {
                *value = term.coefficient()
                    * radius.powi(term.power() + 2)
                    * (-term.exponent() * radius * radius).exp();
            }
            radial_weights[channel.l() as usize] = measure * sum(&values);
        }
        for mu in 0..nbf {
            for nu in 0..=mu {
                let pair = triangle(mu, nu);
                let mut channels = [R::ZERO; 3];
                for (l, &weight) in radial_weights.iter().enumerate() {
                    let start = l * l;
                    let end = (l + 1) * (l + 1);
                    let overlap = dot_real(
                        &projections[mu * 9 + start..mu * 9 + end],
                        &projections[nu * 9 + start..nu * 9 + end],
                    );
                    samples[(l * pairs + pair) * radial + index] = overlap;
                    channels[l] = R::from_f64(weight) * overlap;
                }
                integrands[pair * radial + index] = sum_real(&channels);
            }
        }
    }
    let mut matrix = vec![R::ZERO; nbf * nbf];
    for mu in 0..nbf {
        for nu in 0..=mu {
            let start = triangle(mu, nu) * radial;
            let value = sum_real(&integrands[start..start + radial]);
            matrix[mu * nbf + nu] = value;
            matrix[nu * nbf + mu] = value;
        }
    }
    let term_matrices = separate_terms(ctx, model, &samples, &rule, pairs)?;
    if matrix
        .iter()
        .chain(term_matrices.iter().flatten())
        .any(|v| !v.is_finite())
    {
        return Err(numeric(
            "nonfinite analytic radial matrix value or derivative",
        ));
    }
    ctx.check_cancelled()?;
    Ok(RadialIntegral {
        order: radial,
        matrix,
        term_matrices,
        _memory: memory,
    })
}

#[cfg(test)]
#[path = "analytic_radial/tests.rs"]
mod tests;

#[path = "analytic_radial/wide.rs"]
pub(super) mod wide;

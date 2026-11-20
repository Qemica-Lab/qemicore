//! Exponent-only panel construction with an explicit physical coverage envelope.
use super::super::{analytic::extended::Envelope, gauss_legendre_on};
use super::{
    Ctx, Grid, PreparedShell, RadialIntegral, Real, Reservation, Result, SampleScalar,
    SemilocalEcp, assemble, bounded_workspace_bytes, invalid, validate,
};

// Maximum 4112 uniform panels, ten outer panels and four tail-order units.
const MAX_NODES: usize = 100_000;

struct Plan {
    width: f64,
    inner: u32,
    outer: usize,
    end: f64,
    order: usize,
    count: usize,
}

impl Plan {
    fn new(spread: f64, order: usize, envelope: Envelope) -> Result<Self> {
        envelope.validate()?;
        if !(1. ..=f64::from(envelope.exponent_ratio)).contains(&spread)
            || !(4..=24).contains(&order)
        {
            return Err(invalid(
                "extended mesh requires admitted spread and panel order 4..=24",
            ));
        }
        let tightest = 1. / spread.sqrt();
        let mut width = 1.;
        while width > tightest {
            width *= 0.5;
        }
        if width < tightest {
            width *= 2.;
        }
        let inner = envelope.scaled_displacement + 16;
        let mut end = f64::from(inner) * width;
        let mut outer = 0;
        while end < 1. {
            end = (2. * end).min(1.);
            outer += 1;
        }
        let count = (inner as usize + outer + 4) * order;
        if count > MAX_NODES {
            return Err(invalid("extended radial node count overflow"));
        }
        Ok(Self {
            width,
            inner,
            outer,
            end,
            order,
            count,
        })
    }

    fn nodes(&self, ctx: &Ctx) -> Result<(Vec<f64>, Vec<f64>)> {
        let mut nodes = Vec::with_capacity(self.count);
        let mut weights = Vec::with_capacity(self.count);
        let mut edge = 0.;
        for index in 1..=self.inner as usize + self.outer {
            if index == 1 || index.is_multiple_of(32) {
                ctx.child("ecp_extended_radial_grid")
                    .progress(Some(index as u64), None, None);
            }
            ctx.check_cancelled()?;
            let end = if index <= self.inner as usize {
                index as f64 * self.width
            } else {
                (2. * edge).min(1.)
            };
            let (x, w) = gauss_legendre_on(self.order, edge, end);
            nodes.extend(x.iter().map(|u| u / (1. + u)));
            weights.extend(x.iter().zip(w).map(|(u, w)| w / (1. + u).powi(2)));
            edge = end;
        }
        let (x, w) = gauss_legendre_on(4 * self.order, self.end / (1. + self.end), 1.);
        nodes.extend(x);
        weights.extend(w);
        ctx.check_cancelled()?;
        Ok((nodes, weights))
    }
}

pub(in crate::relativistic::semilocal) fn work_plan<R: Real + SampleScalar>(
    ctx: &Ctx,
    shells: &[PreparedShell<'_>],
    offsets: &[[R; 3]],
    model: &SemilocalEcp,
    order: usize,
    envelope: Envelope,
) -> Result<(usize, u64)> {
    envelope.validate()?;
    let (nbf, _, spread) = validate(
        ctx,
        shells,
        offsets,
        model,
        f64::from(envelope.exponent_ratio),
        f64::from(envelope.scaled_displacement),
    )?;
    let plan = Plan::new(spread, order, envelope)?;
    let terms = model.channels().iter().map(|c| c.corrections().len()).sum();
    Ok((
        plan.count,
        bounded_workspace_bytes::<R>(nbf, terms, plan.count, MAX_NODES)?,
    ))
}

pub(in crate::relativistic::semilocal) fn integrate<'a, R: Real + SampleScalar>(
    ctx: &'a Ctx,
    shells: &[PreparedShell<'_>],
    offsets: &[[R; 3]],
    model: &SemilocalEcp,
    order: usize,
    envelope: Envelope,
) -> Result<RadialIntegral<'a, R>> {
    envelope.validate()?;
    let (nbf, scale, spread) = validate(
        ctx,
        shells,
        offsets,
        model,
        f64::from(envelope.exponent_ratio),
        f64::from(envelope.scaled_displacement),
    )?;
    let plan = Plan::new(spread, order, envelope)?;
    let terms = model.channels().iter().map(|c| c.corrections().len()).sum();
    let memory = Reservation::new(
        ctx,
        bounded_workspace_bytes::<R>(nbf, terms, plan.count, MAX_NODES)?,
    )?;
    let (nodes, weights) = plan.nodes(ctx)?;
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

#[cfg(test)]
mod tests;

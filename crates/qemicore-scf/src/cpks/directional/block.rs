//! Many nuclear (or other moving-metric) perturbations of one KS or UHF
//! reference, solved in one shared reduced space.
//!
//! The per-direction [`super::solve_rks`]/[`super::solve_uks`] each run a
//! restarted GMRES. Here every direction's metric transport is formed with one
//! batched density response, the coupled orbital equations are solved
//! together by [`crate::cphf::block::solve`], and the relaxed densities are
//! finished with one more batched response. Coulomb and exact exchange of a
//! batch share one pass over stored dense integrals
//! ([`crate::cphf::block::FockBatch`]); the exchange–correlation kernel is
//! applied once per vector through [`FockResponse::response`], since that
//! trait has no batched form.
//!
//! Without a kernel this is the UHF (or closed-shell HF in the unrestricted
//! layout) response with full exchange. The equations, gauges and factors are
//! those of [`super`]: one electron per spin orbital, right-hand side
//! `−2 D^σ`, and for a restricted reference the shared rotation with both
//! spin blocks summed. The residual-to-Hessian-error identity of
//! [`crate::cphf::directional::molecular::hessian::block`] carries over with
//! these factors (`2 F'^σ_ai = −r^σ_ai`), so the same
//! [`crate::cphf::block::first_order_error`] applies to the returned pieces.

use super::{Channel, Perturbation, Reference, Response, output_bytes, validate, validate_metric};
use crate::cphf::block::{self, Batch, FockBatch, Progress, Solution};
use crate::cphf::{directional as hf, open_shell};
use crate::fock::FockResponse;
use crate::soscf::{self, Rotation};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, mean_field::TwoElectron, workspace::Reservation};
use std::cell::Cell;

/// Quantities fixed before the solve, handed to the stopping monitor.
#[derive(Debug)]
pub struct Setup<'s> {
    /// Right-hand sides in the solver's rotation space.
    pub rhs: &'s [Rotation],
    /// Virtual–occupied blocks of `C_σᵀ S' C_σ` in the same space (one block
    /// for a restricted reference: the common spatial metric).
    pub metric: &'s [Rotation],
    /// The response at zero orbital rotation: metric transport only.
    pub zero: &'s [[Channel; 2]],
}

/// Solver controls (tolerance and rounds).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Controls {
    /// Relative residual target of every column.
    pub tolerance: f64,
    /// Expansion rounds before the solve is declared stalled.
    pub max_rounds: usize,
}

/// The block-solved responses and everything needed to assess them.
#[derive(Debug)]
pub struct Block<'ctx> {
    /// One relaxed response per perturbation, as the per-direction solvers
    /// return. `iterations` is the block round count for every direction.
    pub responses: Vec<Response<'ctx>>,
    /// The block solution: rotations, residuals, cost.
    pub solution: Solution,
    /// Right-hand sides, metric blocks and zero-rotation responses.
    pub rhs: Vec<Rotation>,
    /// See [`Setup::metric`].
    pub metric: Vec<Rotation>,
    /// See [`Setup::zero`].
    pub zero: Vec<[Channel; 2]>,
    /// Fock-response builds (one per rotation vector: J/K of both spins and
    /// the kernel), right-hand sides and finishing included.
    pub response_builds: usize,
}

/// Solve every perturbation of one reference in a shared subspace.
///
/// `kernel` is the KS exchange–correlation response (its exact-exchange
/// fraction is used); `None` gives Hartree–Fock with full exchange.
/// `restricted` selects the shared-orbital RKS/RHF space, which requires
/// identical spin frames and explicit derivatives.
///
/// # Errors
/// As [`super::solve_uks`] for every perturbation, plus block-solver refusals.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "one solver entry with its reference, perturbations, kernel and controls"
)]
pub fn solve_block<'ctx>(
    ctx: &'ctx Ctx,
    reference: Reference<'_>,
    perturbations: &[Perturbation<'_>],
    kernel: Option<&dyn FockResponse>,
    restricted: bool,
    controls: Controls,
    monitor: &mut dyn FnMut(&Setup<'_>, &Progress<'_>) -> Result<bool>,
) -> Result<Block<'ctx>> {
    ctx.check_cancelled()?;
    for perturbation in perturbations {
        validate(ctx, reference, *perturbation)?;
    }
    validate_metric(ctx, reference.into())?;
    let n = reference.coefficients[0].rows();
    let exchange = kernel.map_or(1.0, crate::fock::FockContribution::exact_exchange);
    if !exchange.is_finite() || !(0.0..=1.0).contains(&exchange) {
        return Err(invalid("exact exchange must be finite and in [0, 1]"));
    }
    if restricted
        && (reference.occupied[0] != reference.occupied[1]
            || !std::ptr::eq(reference.coefficients[0], reference.coefficients[1])
                && reference.coefficients[0] != reference.coefficients[1])
    {
        return Err(invalid(
            "a restricted block solve needs identical spin frames",
        ));
    }
    let interaction = crate::cpks::interaction::linearized(
        ctx,
        reference.repulsion,
        reference.coefficients,
        reference.occupied,
        restricted,
    )?;
    let hybrid = soscf::Uhf::with_exact_exchange(
        ctx,
        reference.fock,
        reference.coefficients,
        reference.occupied,
        &interaction,
        exchange,
    )?;
    open_shell::stationary(&hybrid, reference.fock)?;
    let operator = Operator::new(ctx, reference, &interaction, kernel, exchange, restricted)?;
    // Metric transport and right-hand sides, one batched response.
    let mut transports = Vec::with_capacity(perturbations.len());
    let mut metric_densities = Vec::with_capacity(perturbations.len());
    let mut metric = Vec::with_capacity(perturbations.len());
    let fmo: Vec<Matrix<f64>> = (0..2)
        .map(|s| {
            let c = reference.coefficients[s];
            c.transpose().matmul(reference.fock[s])?.matmul(c)
        })
        .collect::<Result<_>>()?;
    for p in perturbations {
        let mut u = Vec::with_capacity(2);
        let mut density = Vec::with_capacity(2);
        let mut blocks = Vec::with_capacity(2);
        for spin in 0..2 {
            let c = reference.coefficients[spin];
            let s = c.transpose().matmul(p.overlap)?.matmul(c)?;
            let transport = soscf::scaled(&s, -0.5);
            density.push(hf::unrestricted::density_derivative(
                ctx,
                c,
                &c.matmul(&transport)?,
                reference.occupied[spin],
            )?);
            blocks.push(vo(&s, reference.occupied[spin], 1.0));
            u.push(transport);
        }
        metric.push(if restricted {
            vec![blocks.swap_remove(0)]
        } else {
            blocks
        });
        transports.push(u);
        metric_densities.push([density.swap_remove(0), density.swap_remove(0)]);
    }
    let metric_g = operator.density_response(&metric_densities)?;
    let mut rhs = Vec::with_capacity(perturbations.len());
    let mut zero = Vec::with_capacity(perturbations.len());
    for (((p, u), g), dp) in perturbations
        .iter()
        .zip(&transports)
        .zip(&metric_g)
        .zip(&metric_densities)
    {
        let mut blocks = Vec::with_capacity(2);
        let mut channels = Vec::with_capacity(2);
        for spin in 0..2 {
            let c = reference.coefficients[spin];
            let fock = p.fock_explicit[spin].axpy(1.0, &g[spin])?;
            let mo_fock = c
                .transpose()
                .matmul(&fock)?
                .matmul(c)?
                .axpy(1.0, &u[spin].transpose().matmul(&fmo[spin])?)?
                .axpy(1.0, &fmo[spin].matmul(&u[spin])?)?;
            blocks.push(vo(&mo_fock, reference.occupied[spin], -2.0));
            channels.push(Channel {
                coefficients: c.matmul(&u[spin])?,
                density: dp[spin].clone(),
                fock,
                mo_fock,
            });
        }
        rhs.push(project(blocks, restricted)?);
        zero.push(two(channels)?);
    }
    let setup = Setup {
        rhs: &rhs,
        metric: &metric,
        zero: &zero,
    };
    let solution = block::solve(
        ctx,
        &operator,
        &rhs,
        controls.tolerance,
        controls.max_rounds,
        &mut |progress| monitor(&setup, progress),
    )?;
    // Finish: relaxed frames and densities, one batched response.
    let mut frames = Vec::with_capacity(perturbations.len());
    let mut densities = Vec::with_capacity(perturbations.len());
    for (u, kappa) in transports.into_iter().zip(&solution.solutions) {
        let mut spin_frames = Vec::with_capacity(2);
        let mut spin_densities = Vec::with_capacity(2);
        for (spin, mut transport) in u.into_iter().enumerate() {
            let k = &kappa[if restricted { 0 } else { spin }];
            let occupied = reference.occupied[spin];
            for a in occupied..n {
                for i in 0..occupied {
                    let v = k.get(a - occupied, i);
                    transport.set(a, i, transport.get(a, i) + v);
                    transport.set(i, a, transport.get(i, a) - v);
                }
            }
            let c = reference.coefficients[spin];
            let dc = c.matmul(&transport)?;
            spin_densities.push(hf::unrestricted::density_derivative(ctx, c, &dc, occupied)?);
            spin_frames.push((transport, dc));
        }
        frames.push(spin_frames);
        densities.push([spin_densities.swap_remove(0), spin_densities.swap_remove(0)]);
    }
    let relaxed_g = operator.density_response(&densities)?;
    let mut responses = Vec::with_capacity(perturbations.len());
    for ((((p, spin_frames), dp), g), relative) in perturbations
        .iter()
        .zip(frames)
        .zip(densities)
        .zip(relaxed_g)
        .zip(&solution.relative)
    {
        let memory = Reservation::new(ctx, output_bytes(n)?)?;
        let mut channels = Vec::with_capacity(2);
        for (spin, ((u, dc), (density, g))) in spin_frames
            .into_iter()
            .zip(dp.into_iter().zip(g))
            .enumerate()
        {
            let c = reference.coefficients[spin];
            let fock = p.fock_explicit[spin].axpy(1.0, &g)?;
            let mo_fock = c
                .transpose()
                .matmul(&fock)?
                .matmul(c)?
                .axpy(1.0, &u.transpose().matmul(&fmo[spin])?)?
                .axpy(1.0, &fmo[spin].matmul(&u)?)?;
            for m in [&dc, &density, &fock, &mo_fock] {
                if !m.all_finite() {
                    return Err(numeric("nonfinite block KS response"));
                }
            }
            channels.push(Channel {
                coefficients: dc,
                density,
                fock,
                mo_fock,
            });
        }
        responses.push(Response {
            spin: two(channels)?,
            iterations: solution.rounds,
            residual: *relative,
            _memory: memory,
        });
    }
    ctx.check_cancelled()?;
    let response_builds = operator.responses.get();
    Ok(Block {
        responses,
        solution,
        rhs,
        metric,
        zero,
        response_builds,
    })
}

/// The coupled KS/UHF orbital Jacobian, applied to a batch of rotations.
struct Operator<'a> {
    ctx: &'a Ctx,
    fock: FockBatch<'a>,
    kernel: Option<&'a dyn FockResponse>,
    exchange: f64,
    restricted: bool,
    occupied: [Matrix<f64>; 2],
    virtual_: [Matrix<f64>; 2],
    oo: [Matrix<f64>; 2],
    vv: [Matrix<f64>; 2],
    density: [Matrix<f64>; 2],
    responses: Cell<usize>,
}

impl<'a> Operator<'a> {
    fn new(
        ctx: &'a Ctx,
        reference: Reference<'a>,
        interaction: &'a dyn TwoElectron<Value = f64>,
        kernel: Option<&'a dyn FockResponse>,
        exchange: f64,
        restricted: bool,
    ) -> Result<Self> {
        let n = reference.coefficients[0].rows();
        let split =
            |s: usize| soscf::split_blocks(reference.coefficients[s], reference.occupied[s]);
        let (oa, va) = split(0);
        let (ob, vb) = split(1);
        let block = |f: &Matrix<f64>, x: &Matrix<f64>| x.transpose().matmul(&f.matmul(x)?);
        Ok(Self {
            ctx,
            fock: FockBatch::with_operator(ctx, interaction, reference.repulsion.as_dense(), n)?,
            kernel,
            exchange,
            restricted,
            oo: [
                block(reference.fock[0], &oa)?,
                block(reference.fock[1], &ob)?,
            ],
            vv: [
                block(reference.fock[0], &va)?,
                block(reference.fock[1], &vb)?,
            ],
            density: [oa.matmul(&oa.transpose())?, ob.matmul(&ob.transpose())?],
            occupied: [oa, ob],
            virtual_: [va, vb],
            responses: Cell::new(0),
        })
    }

    /// `δF^σ = J(δP_α + δP_β) − x K(δP^σ) + δV_xc^σ` for every density pair.
    fn density_response(&self, densities: &[[Matrix<f64>; 2]]) -> Result<Vec<[Matrix<f64>; 2]>> {
        self.ctx.check_cancelled()?;
        self.responses.set(self.responses.get() + densities.len());
        let flat: Vec<Matrix<f64>> = densities
            .iter()
            .flat_map(|pair| pair.iter().cloned())
            .collect();
        let built = self.fock.jk(&flat)?;
        let mut out = Vec::with_capacity(densities.len());
        for (pair, jk) in densities.iter().zip(built.chunks(2)) {
            let [(ja, ka), (jb, kb)] = jk else {
                return Err(numeric("batched build lost a spin channel"));
            };
            let j = ja.axpy(1.0, jb)?;
            let mut delta = [j.axpy(-self.exchange, ka)?, j.axpy(-self.exchange, kb)?];
            if let Some(kernel) = self.kernel {
                let change = kernel.response(
                    self.ctx,
                    [&self.density[0], &self.density[1]],
                    [&pair[0], &pair[1]],
                )?;
                for (spin, matrix) in [change.alpha(), change.beta()].into_iter().enumerate() {
                    let scale = matrix.max_abs().max(1.0);
                    if matrix.rows() != delta[spin].rows()
                        || !matrix.all_finite()
                        || !matrix.is_symmetric(1e-12 * scale)
                    {
                        return Err(numeric("kernel returned a malformed AO matrix"));
                    }
                    delta[spin] = delta[spin].axpy(1.0, matrix)?;
                }
            }
            out.push(delta);
        }
        Ok(out)
    }
}

impl Batch for Operator<'_> {
    fn apply(&self, vectors: &[Rotation]) -> Result<Vec<Rotation>> {
        let mut expanded = Vec::with_capacity(vectors.len());
        let mut densities = Vec::with_capacity(vectors.len());
        for v in vectors {
            let kappa = if self.restricted {
                let [shared] = v.as_slice() else {
                    return Err(numeric("restricted rotation needs one shared block"));
                };
                [shared.clone(), shared.clone()]
            } else {
                let [a, b] = v.as_slice() else {
                    return Err(numeric("unrestricted rotation needs two blocks"));
                };
                [a.clone(), b.clone()]
            };
            densities.push([
                soscf::response_density(&self.occupied[0], &self.virtual_[0], &kappa[0])?,
                soscf::response_density(&self.occupied[1], &self.virtual_[1], &kappa[1])?,
            ]);
            expanded.push(kappa);
        }
        let delta = self.density_response(&densities)?;
        expanded
            .iter()
            .zip(&delta)
            .map(|(kappa, delta)| {
                let mut blocks = Vec::with_capacity(2);
                for spin in 0..2 {
                    let coupling = self.virtual_[spin]
                        .transpose()
                        .matmul(&delta[spin])?
                        .matmul(&self.occupied[spin])?;
                    let total = self.vv[spin]
                        .matmul(&kappa[spin])?
                        .axpy(-1.0, &kappa[spin].matmul(&self.oo[spin])?)?
                        .axpy(1.0, &coupling)?;
                    blocks.push(soscf::scaled(&total, 2.0));
                }
                project(blocks, self.restricted)
            })
            .collect()
    }

    fn diagonal(&self) -> Rotation {
        let blocks = (0..2)
            .map(|s| {
                let mut d = Matrix::zeros(self.vv[s].rows(), self.oo[s].rows());
                for a in 0..self.vv[s].rows() {
                    for i in 0..self.oo[s].rows() {
                        d.set(a, i, 2.0 * (self.vv[s].get(a, a) - self.oo[s].get(i, i)));
                    }
                }
                d
            })
            .collect();
        project(blocks, self.restricted).unwrap_or_default()
    }
}

fn project(blocks: Rotation, restricted: bool) -> Result<Rotation> {
    if !restricted {
        return Ok(blocks);
    }
    let [alpha, beta] = blocks.as_slice() else {
        return Err(numeric("shared rotation requires two spin blocks"));
    };
    Ok(vec![alpha.axpy(1.0, beta)?])
}

fn two(channels: Vec<Channel>) -> Result<[Channel; 2]> {
    channels
        .try_into()
        .map_err(|_| invalid("two spin channels required"))
}

/// `factor · M_vo` of a square MO-basis matrix.
fn vo(m: &Matrix<f64>, occupied: usize, factor: f64) -> Matrix<f64> {
    let n = m.rows();
    let mut block = Matrix::zeros(n - occupied, occupied);
    for a in occupied..n {
        for i in 0..occupied {
            block.set(a - occupied, i, factor * m.get(a, i));
        }
    }
    block
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "cpks.directional.block".into(),
        message: message.into(),
    }
}

fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "cpks.directional.block".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;

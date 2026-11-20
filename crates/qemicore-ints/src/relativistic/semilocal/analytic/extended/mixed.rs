//! Complete mixed model operators on the fixed finest extended radial mesh.
//! Every value/first/mixed net and raw-term comparison must pass independently.
//! This is not an SCF Hessian; returned matrices are caller-owned, like `terms`.
use super::{BasisSet, Ctx, DirectionalSettings, Envelope, Molecule, Result, Site};
use crate::relativistic::{
    ecp,
    semilocal::{
        analytic::{self, Changes},
        analytic_radial, invalid, numeric, prepare,
    },
};
use qemicore_tensor::{basis::SampleScalar, dual::HyperDual, workspace::Reservation};

/// Independent radial comparison thresholds, not physical error bounds.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Value/first thresholds and one or two radial rounds.
    pub first: DirectionalSettings,
    /// Mixed net AND raw-term sum threshold, in Ha/Bohr squared.
    pub mixed_tolerance: f64,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            first: DirectionalSettings::default(),
            mixed_tolerance: 1e-10,
        }
    }
}

/// Shape/envelope-only admission, independent of either directional seed.
#[derive(Debug, Clone, Copy)]
pub struct WorkPlan {
    /// Existing local/first-order validation and valence bookkeeping.
    pub first: super::WorkPlan,
    /// Complete local/driver and simultaneous fine/coarse nested-dual peak.
    pub memory_bytes: u64,
}

/// All four independently checked channels for one physical ECP site.
#[derive(Debug, Clone, PartialEq)]
pub struct Refinement {
    /// Physical atom index; reports are ordered by atom.
    pub atom: usize,
    /// Actual fine radial node count.
    pub radial_order: usize,
    /// Actual independently evaluated coarse node count.
    pub comparison_order: usize,
    /// Operator values, Ha.
    pub value: Changes,
    /// First channels in input-direction order, Ha/Bohr.
    pub first: [Changes; 2],
    /// Mixed derivative channel, Ha/Bohr squared.
    pub mixed: Changes,
}

impl Refinement {
    fn passes(&self, settings: Settings) -> bool {
        self.value.passes(settings.first.value.tolerance)
            && self
                .first
                .iter()
                .all(|d| d.passes(settings.first.derivative_tolerance))
            && self.mixed.passes(settings.mixed_tolerance)
    }
}

/// Complete effective attraction/ion derivatives and radial-only diagnostics.
#[derive(Debug)]
pub struct Terms {
    /// Includes local and all raw semilocal corrections, with fixed occupation.
    pub hamiltonian: ecp::mixed::Terms,
    /// Local-only sites have no radial report.
    pub refinement: Vec<Refinement>,
}

fn orders(settings: Settings) -> Result<(usize, usize)> {
    if !(1e-13..=1e-6).contains(&settings.mixed_tolerance) {
        return Err(invalid(
            "mixed derivative tolerance must be in [1e-13,1e-6] Ha/Bohr squared",
        ));
    }
    match settings.first.value.max_rounds {
        1 => Ok((16, 12)),
        2 => Ok((24, 20)),
        _ => Err(invalid("require one or two radial rounds")),
    }
}

/// Validate and price the fixed finest mesh without a numerical radial solve.
///
/// # Errors
/// Inherits extended first-order planning and mixed-threshold validation. No
/// numerical refinement success, overlap rank or physical pairing is promised.
pub fn work_plan(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    envelope: Envelope,
    settings: Settings,
) -> Result<WorkPlan> {
    ctx.check_cancelled()?;
    let (fine, coarse) = orders(settings)?;
    let first = super::work_plan(ctx, mol, basis, sites, envelope, settings.first)?;
    let _storage = Reservation::new(ctx, 2 << 20)?;
    let shells = prepare(basis);
    let mut memory_bytes = 32 << 20;
    for &site in sites.iter().filter(|&&s| analytic::active(s)) {
        ctx.check_cancelled()?;
        let c = mol.atoms[site.atom].position;
        let offsets: Vec<_> = basis
            .shells
            .iter()
            .map(|s| {
                [c.x - s.center.x, c.y - s.center.y, c.z - s.center.z]
                    .map(|x| HyperDual::directions(x, 0., 0.))
            })
            .collect();
        let (_, a) = analytic_radial::extended::work_plan(
            ctx,
            &shells,
            &offsets,
            site.potential,
            fine,
            envelope,
        )?;
        let (_, b) = analytic_radial::extended::work_plan(
            ctx,
            &shells,
            &offsets,
            site.potential,
            coarse,
            envelope,
        )?;
        memory_bytes = memory_bytes.max((32 << 20) + a + b);
    }
    ctx.check_cancelled()?;
    Ok(WorkPlan {
        first,
        memory_bytes,
    })
}

/// Complete second mixed operator derivative at fixed exponent/core topology.
/// R(t,u)=R+t*a+u*b; both seeds have one bounded dimensionless triple per atom.
/// Returns only the finest requested mesh; no earlier-mesh fallback, numerical
/// difference, core reconstruction, orbital response or physical error claim.
///
/// # Errors
/// Refuses malformed inputs/seeds, complete-peak admission failure, cancellation,
/// nonfinite channels and failure of ANY net or noncancelling raw-term gate.
pub fn terms(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    directions: [&[[f64; 3]]; 2],
    envelope: Envelope,
    settings: Settings,
) -> Result<Terms> {
    ctx.check_cancelled()?;
    ecp::mixed::validate_directions(mol, directions)?;
    let plan = work_plan(ctx, mol, basis, sites, envelope, settings)?;
    ctx.memory().check(plan.memory_bytes)?;
    let _storage = Reservation::new(ctx, 8 << 20)?;
    let local: Vec<_> = sites
        .iter()
        .map(|s| ecp::Site {
            atom: s.atom,
            potential: s.potential.local(),
        })
        .collect();
    let mut hamiltonian = ecp::mixed::terms(ctx, mol, basis, &local, directions)?;
    let shells = prepare(basis);
    let mut ordered = sites.to_vec();
    ordered.sort_by_key(|s| s.atom);
    let mut refinement = Vec::new();
    let (fine_order, coarse_order) = orders(settings)?;
    for site in ordered.into_iter().filter(|&s| analytic::active(s)) {
        let c = mol.atoms[site.atom].position;
        let offsets: Vec<_> = basis
            .shells
            .iter()
            .map(|s| {
                let p = [c.x - s.center.x, c.y - s.center.y, c.z - s.center.z];
                std::array::from_fn(|d| {
                    HyperDual::directions(
                        p[d],
                        directions[0][site.atom][d] - directions[0][s.atom][d],
                        directions[1][site.atom][d] - directions[1][s.atom][d],
                    )
                })
            })
            .collect();
        let fine = analytic_radial::extended::integrate(
            ctx,
            &shells,
            &offsets,
            site.potential,
            fine_order,
            envelope,
        )?;
        let coarse = analytic_radial::extended::integrate(
            ctx,
            &shells,
            &offsets,
            site.potential,
            coarse_order,
            envelope,
        )?;
        let change = |channel: fn(HyperDual) -> f64| -> Result<Changes> {
            Ok(Changes::from_difference(
                site,
                fine.difference(&coarse, channel)?,
            ))
        };
        let report = Refinement {
            atom: site.atom,
            radial_order: fine.order,
            comparison_order: coarse.order,
            value: change(|v| v.value.value)?,
            first: [
                change(|v| v.value.derivative)?,
                change(|v| v.derivative.value)?,
            ],
            mixed: change(|v| v.derivative.derivative)?,
        };
        if !report.passes(settings) {
            return Err(numeric(&format!(
                "atom {} failed mixed ECP finest-mesh refinement: {report:?}; thresholds={settings:?}",
                site.atom
            )));
        }
        accumulate(&mut hamiltonian, &fine.matrix)?;
        refinement.push(report);
    }
    ctx.check_cancelled()?;
    Ok(Terms {
        hamiltonian,
        refinement,
    })
}

fn accumulate(terms: &mut ecp::mixed::Terms, delta: &[HyperDual]) -> Result<()> {
    let n = terms.hamiltonian.attraction.rows();
    for i in 0..n {
        for j in 0..=i {
            let d = delta[i * n + j];
            if !d.is_finite() {
                return Err(numeric("nonfinite mixed radial correction"));
            }
            for (matrix, v) in [
                (&mut terms.hamiltonian.attraction, d.value.value),
                (&mut terms.attraction_mixed, d.derivative.derivative),
            ] {
                let value = matrix.get(i, j) + v;
                if !value.is_finite() {
                    return Err(numeric("nonfinite mixed operator sum"));
                }
                matrix.set(i, j, value);
                matrix.set(j, i, value);
            }
            for (matrix, v) in terms
                .attraction_first
                .iter_mut()
                .zip([d.value.derivative, d.derivative.value])
            {
                let value = matrix.get(i, j) + v;
                if !value.is_finite() {
                    return Err(numeric("nonfinite first operator sum"));
                }
                matrix.set(i, j, value);
                matrix.set(j, i, value);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_channel_and_non_cancelling_sum_is_an_independent_gate() {
        let controls = Settings {
            first: DirectionalSettings {
                value: analytic::Settings {
                    tolerance: 1e-8,
                    max_rounds: 2,
                },
                derivative_tolerance: 1e-9,
            },
            mixed_tolerance: 1e-10,
        };
        let change = Changes {
            net: 0.,
            term_sum: 0.,
            terms: vec![],
        };
        let clean = Refinement {
            atom: 0,
            radial_order: 24,
            comparison_order: 20,
            value: change.clone(),
            first: [change.clone(), change.clone()],
            mixed: change,
        };
        assert!(clean.passes(controls));
        for channel in 0..4 {
            let threshold = [1e-8, 1e-9, 1e-9, 1e-10][channel];
            for raw_sum in [false, true] {
                for value in [2. * threshold, f64::INFINITY, f64::NAN] {
                    let mut bad = clean.clone();
                    let field = match channel {
                        0 => &mut bad.value,
                        1 => &mut bad.first[0],
                        2 => &mut bad.first[1],
                        _ => &mut bad.mixed,
                    };
                    if raw_sum {
                        field.term_sum = value;
                    } else {
                        field.net = value;
                    }
                    assert!(!bad.passes(controls));
                }
            }
        }
    }
}

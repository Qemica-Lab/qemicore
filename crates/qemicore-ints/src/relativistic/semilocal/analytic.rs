//! Native analytic-angular semilocal model terms with radial refinement.
//!
//! This explicit alternative leaves the numerical reference API unchanged.
//! Gaussian-weighted angular moments replace sampling, including a shifted
//! expansion for tight/displaced AOs. Only radial mesh changes are reported;
//! they are convergence diagnostics, not rigorous error/accuracy certificates.
//!
//! The domain remains 32 atoms/shells/AOs, atom-attached Cartesian/pure s/p/d
//! shells with 1..=12 primitives, and the reference exponent/coefficient and
//! scaled-displacement limits documented on [`crate::relativistic::semilocal::terms`]. Local-only sites
//! preserve the native local operator's behavior. The explicit
//! [`wide`](crate::relativistic::semilocal::analytic::wide) module
//! uses a finer composite radial rule and separately documented wider limits.
//! No physical basis/ECP pairing,
//! new SCF/job dispatch, spin-orbit operator or relaxed energy gradient is added.
//!
//! Temporary admission includes fixed driver scratch and scalar-sized radial
//! reservations for both live fine/coarse grids. Public Hamiltonian outputs
//! are caller-owned as in the existing local API; admission releases on return.

use super::{
    PreparedShell, Site, analytic_radial, ecp, exponent_limits, invalid, numeric, prepare,
    reference_scale,
};
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_mol::Molecule;
use qemicore_tensor::{
    basis::SampleScalar,
    dual::{Dual, Real},
    workspace::Reservation,
};

pub mod extended;
pub mod wide;

#[derive(Clone, Copy, PartialEq)]
enum Mesh {
    Reference,
    Wide,
    Extended(extended::Envelope),
}

#[derive(Clone, Copy)]
struct Strategy {
    mesh: Mesh,
    first: usize,
}

impl Mesh {
    fn integrate<'a, R: Real + SampleScalar>(
        self,
        ctx: &'a Ctx,
        shells: &[PreparedShell<'_>],
        offsets: &[[R; 3]],
        site: Site<'_>,
        order: usize,
    ) -> Result<analytic_radial::RadialIntegral<'a, R>> {
        match self {
            Self::Reference => {
                analytic_radial::integrate(ctx, shells, offsets, site.potential, order)
            }
            Self::Wide => {
                analytic_radial::wide::integrate(ctx, shells, offsets, site.potential, order)
            }
            Self::Extended(envelope) => analytic_radial::extended::integrate(
                ctx,
                shells,
                offsets,
                site.potential,
                order,
                envelope,
            ),
        }
    }
}

/// Radial convergence controls, not physical accuracy targets.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Absolute net AND sum-of-term changes in Ha, in `[1e-13,1e-6]`.
    pub tolerance: f64,
    /// One or two rounds: 96/192 nodes for exponent spread <=16, otherwise
    /// 128/256. Coarse rules use half the order normally, three quarters at
    /// scaled displacement >4, or sixteen fewer nodes for spread >16.
    pub max_rounds: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            tolerance: 1e-10,
            max_rounds: 2,
        }
    }
}

/// Independently required value and first-derivative convergence.
#[derive(Debug, Clone, Copy)]
pub struct DirectionalSettings {
    /// Value convergence and allowed radial rounds.
    pub value: Settings,
    /// Net AND sum-of-term derivative changes in Ha/Bohr, in `[1e-13,1e-6]`.
    pub derivative_tolerance: f64,
}

impl Default for DirectionalSettings {
    fn default() -> Self {
        Self {
            value: Settings::default(),
            derivative_tolerance: 1e-10,
        }
    }
}

/// Change of one raw radial correction, without cancellation against other terms.
#[derive(Debug, Clone, PartialEq)]
pub struct TermChange {
    /// Angular projector l, in canonical ascending order.
    pub l: u32,
    /// Index in that channel's original correction list, including zero terms.
    pub term_index: usize,
    /// Maximum absolute matrix-element change in Ha (values) or Ha/Bohr (derivatives).
    pub change: f64,
}

/// Independent net and noncancelling per-term radial changes.
#[derive(Debug, Clone, PartialEq)]
pub struct Changes {
    /// Maximum absolute change of the complete channel-correction matrix.
    pub net: f64,
    /// Sum of each raw term's maximum absolute change.
    pub term_sum: f64,
    /// Canonical channel then original radial-term order.
    pub terms: Vec<TermChange>,
}

impl Changes {
    fn from_difference(site: Site<'_>, difference: analytic_radial::Difference) -> Self {
        let mut changes = difference.terms.into_iter();
        let mut terms = Vec::new();
        for channel in site.potential.channels() {
            for term_index in 0..channel.corrections().len() {
                terms.push(TermChange {
                    l: channel.l(),
                    term_index,
                    change: changes.next().expect("one radial matrix per raw term"),
                });
            }
        }
        Self {
            net: difference.net,
            term_sum: difference.term_sum,
            terms,
        }
    }

    fn passes(&self, tolerance: f64) -> bool {
        [self.net, self.term_sum]
            .iter()
            .all(|&v| v.is_finite() && v <= tolerance)
    }
}

/// Accepted radial comparisons for one physical ECP site. No angular mesh is used.
#[derive(Debug, Clone, PartialEq)]
pub struct Refinement {
    /// Atom index, with reports returned in ascending atom order.
    pub atom: usize,
    /// Fine radial order used for the returned correction.
    pub radial_order: usize,
    /// Independently evaluated coarse radial order.
    pub comparison_order: usize,
    /// Matrix-value changes in Ha.
    pub value: Changes,
    /// First directional changes in Ha/Bohr; absent from value-only calls.
    pub derivative: Option<Changes>,
}

/// Complete native model Hamiltonian and radial-only diagnostics.
#[derive(Debug)]
pub struct Terms {
    /// Effective attraction, ion repulsion and consistent valence occupation.
    pub hamiltonian: ecp::LocalTerms,
    /// One entry per site with raw channel terms; local-only sites are skipped.
    pub refinement: Vec<Refinement>,
}

/// Complete native model Hamiltonian and its first directional derivative.
#[derive(Debug)]
pub struct DirectionalTerms {
    /// Local plus semilocal operator values/derivatives, not an SCF energy gradient.
    pub hamiltonian: ecp::LocalDirectionalTerms,
    /// Value and derivative changes on the same accepted radial mesh.
    pub refinement: Vec<Refinement>,
}

fn validate(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
) -> Result<()> {
    ctx.check_cancelled()?;
    super::validate_reference(
        mol,
        basis,
        sites,
        super::Settings {
            tolerance: settings.tolerance,
            max_rounds: settings.max_rounds,
        },
    )?;
    if basis.shells.iter().any(|s| s.l > 2) || basis.n_functions() > 32 {
        return Err(invalid(
            "analytic-angular driver requires s/p/d shells and at most 32 AOs",
        ));
    }
    Ok(())
}

fn active(site: Site<'_>) -> bool {
    site.potential
        .channels()
        .iter()
        .any(|c| !c.corrections().is_empty())
}

/// Assemble a complete model operator using analytic angular projections.
///
/// Uses 2 MiB driver scratch plus local assembly and simultaneously live radial
/// grid quotes. Every active site must independently satisfy radial convergence.
/// Empty channels preserve local values/occupation/repulsion exactly.
///
/// # Errors
/// Inherits local-model validation and the bounded domain described above.
/// Returns typed invalid-input, memory, cancellation or numeric/nonconvergence
/// errors; no partially converged Hamiltonian is returned.
pub fn terms(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
) -> Result<Terms> {
    terms_impl(ctx, mol, basis, sites, settings, Mesh::Reference)
}

fn terms_impl(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
    mesh: Mesh,
) -> Result<Terms> {
    validate(ctx, mol, basis, sites, settings)?;
    let _memory = Reservation::new(ctx, 2 << 20)?;
    let local: Vec<_> = sites
        .iter()
        .map(|s| ecp::Site {
            atom: s.atom,
            potential: s.potential.local(),
        })
        .collect();
    let mut hamiltonian = ecp::local_terms(ctx, mol, basis, &local)?;
    let shells = prepare(basis);
    let mut ordered = sites.to_vec();
    ordered.sort_by_key(|s| s.atom);
    let mut refinement = Vec::new();
    let nbf = basis.n_functions();
    for site in ordered.into_iter().filter(|&s| active(s)) {
        if mesh == Mesh::Reference {
            reference_scale(mol, basis, site)?;
        }
        let c = mol.atoms[site.atom].position;
        let offsets: Vec<_> = basis
            .shells
            .iter()
            .map(|s| [c.x - s.center.x, c.y - s.center.y, c.z - s.center.z])
            .collect();
        let (fine, report) = refine(
            ctx,
            &shells,
            &offsets,
            site,
            settings,
            None,
            Strategy { mesh, first: 0 },
        )?;
        for mu in 0..nbf {
            for nu in 0..=mu {
                let value = hamiltonian.attraction.get(mu, nu) + fine.matrix[mu * nbf + nu];
                hamiltonian.attraction.set(mu, nu, value);
                hamiltonian.attraction.set(nu, mu, value);
            }
        }
        refinement.push(report);
    }
    ctx.check_cancelled()?;
    if !hamiltonian.attraction.all_finite() {
        return Err(numeric("nonfinite analytic-angular Hamiltonian"));
    }
    Ok(Terms {
        hamiltonian,
        refinement,
    })
}

/// Adapt the radial mesh until both model values and directional derivatives converge.
/// Seeds and units follow [`ecp::local_directional_terms`]. Exponents, coefficients,
/// occupations and radial meshes are fixed during differentiation. Uses 4 MiB
/// driver scratch plus local assembly and both scalar-sized radial grid quotes.
///
/// # Errors
/// Inherits [`terms`] and local directional validation; derivative thresholds
/// must be in `[1e-13,1e-6]`. Both net and termwise derivative changes must pass.
pub fn directional_terms(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    direction: &[[f64; 3]],
    settings: DirectionalSettings,
) -> Result<DirectionalTerms> {
    directional_impl(
        ctx,
        mol,
        basis,
        sites,
        direction,
        settings,
        Strategy {
            mesh: Mesh::Reference,
            first: 0,
        },
    )
}

/// Evaluate directional terms on the finest allowed radial mesh, never an earlier one.
/// Value bits are seed-independent on this fixed mesh; convergence is still required.
///
/// # Errors
/// Inherits [`directional_terms`], including independent derivative convergence.
pub fn directional_terms_on_finest_mesh(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    direction: &[[f64; 3]],
    settings: DirectionalSettings,
) -> Result<DirectionalTerms> {
    directional_impl(
        ctx,
        mol,
        basis,
        sites,
        direction,
        settings,
        Strategy {
            mesh: Mesh::Reference,
            first: settings.value.max_rounds.saturating_sub(1),
        },
    )
}

fn directional_impl(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    direction: &[[f64; 3]],
    settings: DirectionalSettings,
    strategy: Strategy,
) -> Result<DirectionalTerms> {
    validate(ctx, mol, basis, sites, settings.value)?;
    if !(1e-13..=1e-6).contains(&settings.derivative_tolerance) {
        return Err(invalid(
            "derivative tolerance must be in [1e-13,1e-6] Ha/Bohr",
        ));
    }
    let _memory = Reservation::new(ctx, 4 << 20)?;
    let local: Vec<_> = sites
        .iter()
        .map(|s| ecp::Site {
            atom: s.atom,
            potential: s.potential.local(),
        })
        .collect();
    let mut hamiltonian = ecp::local_directional_terms(ctx, mol, basis, &local, direction)?;
    let shells = prepare(basis);
    let mut ordered = sites.to_vec();
    ordered.sort_by_key(|s| s.atom);
    let mut refinement = Vec::new();
    let nbf = basis.n_functions();
    for site in ordered.into_iter().filter(|&s| active(s)) {
        if strategy.mesh == Mesh::Reference {
            reference_scale(mol, basis, site)?;
        }
        let c = mol.atoms[site.atom].position;
        let offsets: Vec<_> = basis
            .shells
            .iter()
            .map(|s| {
                let value = [c.x - s.center.x, c.y - s.center.y, c.z - s.center.z];
                std::array::from_fn(|i| Dual {
                    value: value[i],
                    derivative: direction[site.atom][i] - direction[s.atom][i],
                })
            })
            .collect();
        let (fine, report) = refine(
            ctx,
            &shells,
            &offsets,
            site,
            settings.value,
            Some((|x: Dual| x.derivative, settings.derivative_tolerance)),
            strategy,
        )?;
        for mu in 0..nbf {
            for nu in 0..=mu {
                let delta = fine.matrix[mu * nbf + nu];
                let value = hamiltonian.hamiltonian.attraction.get(mu, nu) + delta.value;
                let derivative = hamiltonian.attraction_derivative.get(mu, nu) + delta.derivative;
                hamiltonian.hamiltonian.attraction.set(mu, nu, value);
                hamiltonian.hamiltonian.attraction.set(nu, mu, value);
                hamiltonian.attraction_derivative.set(mu, nu, derivative);
                hamiltonian.attraction_derivative.set(nu, mu, derivative);
            }
        }
        refinement.push(report);
    }
    ctx.check_cancelled()?;
    if !hamiltonian.hamiltonian.attraction.all_finite()
        || !hamiltonian.attraction_derivative.all_finite()
    {
        return Err(numeric(
            "nonfinite analytic-angular Hamiltonian or derivative",
        ));
    }
    Ok(DirectionalTerms {
        hamiltonian,
        refinement,
    })
}

type Channel<R> = fn(R) -> f64;

fn refine<'a, R: Real + SampleScalar>(
    ctx: &'a Ctx,
    shells: &[PreparedShell<'_>],
    offsets: &[[R; 3]],
    site: Site<'_>,
    settings: Settings,
    derivative: Option<(Channel<R>, f64)>,
    strategy: Strategy,
) -> Result<(analytic_radial::RadialIntegral<'a, R>, Refinement)> {
    let (min, max) = exponent_limits(shells.iter().map(|s| s.shell), site.potential);
    let multiscale = max / min > 16.;
    let distant = offsets.iter().any(|o| {
        let p = o.map(Real::value);
        (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() * max.sqrt() > 4.
    });
    // The halving reference rule compares its second round against the order
    // its first round integrated as `fine`. The same shells, offsets, site and
    // order give the same integral, so it is carried over, not integrated again.
    let mut carried: Option<(usize, analytic_radial::RadialIntegral<'a, R>)> = None;
    for round in strategy.first..settings.max_rounds {
        let (radial, comparison) = match strategy.mesh {
            Mesh::Reference => {
                let radial = if multiscale { 128 } else { 96 } << round;
                let comparison = if multiscale {
                    radial - 16
                } else if distant {
                    radial - radial / 4
                } else {
                    radial / 2
                };
                (radial, comparison)
            }
            Mesh::Wide | Mesh::Extended(_) => ([16, 24][round], [12, 20][round]),
        };
        // An integral of any other order is released here, before the fine one
        // is admitted, so no more than two grids are ever priced together.
        let reused = carried
            .take()
            .filter(|(order, _)| *order == comparison)
            .map(|(_, integral)| integral);
        let fine = strategy
            .mesh
            .integrate(ctx, shells, offsets, site, radial)?;
        let coarse = if let Some(coarse) = reused {
            coarse
        } else {
            strategy
                .mesh
                .integrate(ctx, shells, offsets, site, comparison)?
        };
        let value = Changes::from_difference(site, fine.difference(&coarse, R::value)?);
        let tangent = derivative
            .map(|(channel, _)| {
                fine.difference(&coarse, channel)
                    .map(|d| Changes::from_difference(site, d))
            })
            .transpose()?;
        let passes = value.passes(settings.tolerance)
            && tangent
                .as_ref()
                .zip(derivative)
                .is_none_or(|(d, (_, tolerance))| d.passes(tolerance));
        let report = Refinement {
            atom: site.atom,
            radial_order: fine.order,
            comparison_order: coarse.order,
            value,
            derivative: tangent,
        };
        if passes {
            return Ok((fine, report));
        }
        if round + 1 == settings.max_rounds {
            return Err(numeric(&format!(
                "atom {} failed analytic-angular radial refinement: {report:?}; value threshold={:e}, derivative threshold={:?}",
                site.atom,
                settings.tolerance,
                derivative.map(|(_, t)| t)
            )));
        }
        carried = Some((radial, fine));
    }
    unreachable!("validated radial rounds")
}

#[cfg(test)]
mod tests;

//! Bounded native multicentre semilocal ECP reference quadrature.
//!
//! For each centre C and channel l, integrate
//! `∫ dr r² ΔU_l(r) Σ_m A_mu,lm(r) A_nu,lm(r)`, where
//! `A_mu,lm(r) = ∫ dΩ Y_lm(Ω) phi_mu(C+rΩ)`.
//! The angular operator follows <https://nwchemgit.github.io/ECP.html>;
//! this is not a separable radial projector. No physical ECP data, SCF dispatch
//! or full energy-gradient implementation is supplied here. [`directional_terms`]
//! differentiates the bounded model attraction and ion repulsion only.
//! These bounded evaluators keep their s/p/d, 32-AO domain and refuse an f
//! channel by name; [`general`] has no atom/AO envelope and takes s–f
//! projectors over s–g shells.

/// Native analytic-angular model operator with independent radial refinement.
pub mod analytic;
mod analytic_angular;
mod analytic_projection;
mod analytic_radial;
/// General streamed s–f projector integrals with no atom/AO envelope.
pub mod general;

use std::f64::consts::PI;

use super::ecp::{self, LocalTerms};
use qemicore_basis::{BasisSet, Shell, ecp::SemilocalEcp, ordering};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_mol::Molecule;
use qemicore_tensor::{
    dual::{Certificate, Dual, Real},
    quadrature::{gauss_legendre, gauss_legendre_on},
    reduce::{dot_real, sum, sum_real},
    workspace::Reservation,
};

const REFERENCE_WORKSPACE_BYTES: u64 = 8 << 20;
const DIRECTIONAL_WORKSPACE_BYTES: u64 = 16 << 20;

/// One semilocal model assigned to a physical atom.
#[derive(Debug, Clone, Copy)]
pub struct Site<'a> {
    /// Atom index in the molecule.
    pub atom: usize,
    /// Local reference plus explicit `U_l−U_local` corrections.
    pub potential: &'a SemilocalEcp,
}

/// Bounded refinement controls, not an accuracy certificate.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Absolute matrix-element refinement threshold in Ha, in `[1e-13, 1e-6]`.
    /// Applied independently to each site's net angular/radial changes AND
    /// sums of individual radial-term changes, so cancellation cannot mask
    /// unresolved terms. These remain diagnostics, not certified error bounds.
    pub tolerance: f64,
    /// One or two rounds: fine `(radial, polar, azimuthal)` orders are
    /// `(96,24,48)` then `(192,48,96)` for exponent spread ≤16; larger spreads
    /// use `(128,24,48)` then `(256,48,96)`, divided over exponent-only panels.
    /// Orders are total node counts, not per-panel counts. Independent radial
    /// and angular comparisons ordinarily halve one order at a time.
    /// Multiscale radial comparisons use 112/240 nodes; at scaled separation
    /// above four with spread ≤16 they use 72/144. Beyond four, angular
    /// comparisons use polar 21/42 for spread ≤16, otherwise 23/45; azimuthal
    /// orders are always twice the corresponding polar order.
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

/// Independent value and first-derivative mesh controls.
#[derive(Debug, Clone, Copy)]
pub struct DirectionalSettings {
    /// Value threshold in Ha and maximum refinement rounds.
    pub value: Settings,
    /// Absolute derivative threshold in Ha/Bohr, in `[1e-13,1e-6]`.
    /// Applied to both net changes and sums of individual term changes.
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

/// Measured changes of a site's complete channel-correction matrix.
/// These are not rigorous integration-error bounds, nor energy error bars.
#[derive(Debug, Clone, PartialEq)]
pub struct Refinement {
    /// Physical atom index. Reports are returned in ascending atom order.
    pub atom: usize,
    /// Fine radial order accepted for this site.
    pub radial_order: usize,
    /// Total nodes in the radial-only comparison: half the fine order on the
    /// original domain, three quarters for distant-site narrow-exponent grids,
    /// sixteen fewer nodes for multiscale grids.
    pub radial_comparison_order: usize,
    /// Fine polar order; the azimuthal order is twice this value.
    pub polar_order: usize,
    /// Polar order of the angular-only comparison; azimuthal order is twice
    /// this value. Half the fine order ordinarily; beyond scaled separation
    /// four, 21/42 for exponent spread ≤16 and 23/45 for larger spreads.
    pub polar_comparison_order: usize,
    /// Maximum absolute element change on reducing only the angular orders to
    /// `polar_comparison_order` and twice that many azimuthal nodes.
    pub angular_change: f64,
    /// Maximum absolute element change on reducing only the radial order to
    /// `radial_comparison_order`.
    pub radial_change: f64,
    /// Sum of each radial term's maximum absolute angular mesh change.
    /// Unlike `angular_change`, opposite signed terms cannot cancel here.
    pub angular_change_sum: f64,
    /// Sum of each radial term's maximum absolute radial mesh change.
    pub radial_change_sum: f64,
    /// Per-term changes, in ascending channel l then original radial order.
    pub terms: Vec<TermRefinement>,
}

impl Refinement {
    fn passes(&self, tolerance: f64) -> bool {
        [
            self.angular_change,
            self.radial_change,
            self.angular_change_sum,
            self.radial_change_sum,
        ]
        .iter()
        .all(|&change| change.is_finite() && change <= tolerance)
    }
}

/// Mesh changes of one raw Gaussian correction in one angular channel.
/// No cancellation with other terms or channels occurs in these diagnostics.
/// Contraction cancellation within an AO and errors shared by both meshes
/// remain possible; these are not rigorous error bounds.
#[derive(Debug, Clone, PartialEq)]
pub struct TermRefinement {
    /// Angular momentum of the projector (0, 1 or 2).
    pub l: u32,
    /// Index in that channel's original correction list, including zero terms.
    pub term_index: usize,
    /// Maximum absolute element change on angular-only coarsening, in Ha
    /// (Ha/Bohr inside [`DirectionalRefinement::derivative`]).
    pub angular_change: f64,
    /// Maximum absolute element change on radial-only coarsening, in Ha
    /// (Ha/Bohr inside [`DirectionalRefinement::derivative`]).
    pub radial_change: f64,
}

/// Complete effective Hamiltonian terms plus quadrature diagnostics.
#[derive(Debug)]
pub struct Terms {
    /// Replaces ordinary all-electron attraction and ion/occupation bookkeeping.
    pub hamiltonian: LocalTerms,
    /// One report per site with nonempty radial corrections. Empty-channel
    /// sites need no quadrature and preserve the local result's bits.
    pub refinement: Vec<Refinement>,
}

/// Independent diagnostics on the same accepted mesh, not error bounds.
#[derive(Debug, Clone, PartialEq)]
pub struct DirectionalRefinement {
    /// Matrix-value mesh changes in Ha.
    pub value: Refinement,
    /// Directional-derivative mesh changes in Ha/Bohr. The atom, mesh orders
    /// and term ordering match `value`; signed derivative terms cannot cancel
    /// in the termwise diagnostic sums.
    pub derivative: Refinement,
}

/// Complete bounded semilocal model terms and first directional derivatives.
#[derive(Debug)]
pub struct DirectionalTerms {
    /// Includes local AND semilocal attraction and derivative contributions;
    /// ion repulsion and occupation use the same effective charges throughout.
    pub hamiltonian: ecp::LocalDirectionalTerms,
    /// One report per site with nonempty radial corrections, in atom order.
    pub refinement: Vec<DirectionalRefinement>,
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "ecp.semilocal".into(),
        message: message.into(),
    }
}

fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "semilocal ECP quadrature".into(),
        message: message.into(),
    }
}

/// Assemble small, moderately scaled multicentre model potentials natively.
///
/// Angular Gauss–Legendre × uniform-azimuth quadrature projects each AO onto
/// real normalized s/p/d harmonics. Radial Gauss–Legendre uses
/// `r = scale*t/(1-t)` on `(0,1)`, so there is no finite-radius truncation or
/// singularity cutoff. Exponent spreads above 16 use fixed geometric-width
/// panels integrated directly in radius, plus a mapped infinite tail, with the
/// same total node count. The panel layout
/// depends only on the basis/channel exponents, never geometry or memory.
/// The existing analytic local integrals are unchanged.
/// All sums have fixed index order, independent of Rayon thread count.
///
/// # Errors
/// Inherits [`ecp::local_terms`] validation, additionally limiting atoms,
/// shells and AOs to 32 and settings to their documented ranges. For every
/// site with radial corrections, basis and channel exponents must lie in
/// `[1e-6,1e6]` Bohr⁻² with max/min ≤4096; each AO displacement from that site
/// times `sqrt(max exponent)` must be ≤8, including multiscale exponents.
/// Normalized basis and channel
/// coefficient magnitudes must be ≤1e6. These reference-domain restrictions
/// limit unresolved narrow peaks/dynamic range; they do not certify accuracy.
/// Returns `NUMERIC` on nonfinite arithmetic or failure of either refinement
/// check, never a silently unconverged result. Cancellation and an 8 MiB
/// workspace admission (plus local assembly's reservation) are enforced.
/// No physical basis/ECP pairing is validated and no ECP job is enabled.
pub fn terms(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
) -> Result<Terms> {
    ctx.check_cancelled()?;
    validate_reference(mol, basis, sites, settings)?;
    // Covers the retained local matrix, three refinement results (including
    // 48 term triangles each), angular samples and triangular radial scratch.
    // Maximum public f64 scratch stays below 8 MiB; see the layout-size test.
    let _memory = Reservation::new(ctx, REFERENCE_WORKSPACE_BYTES)?;
    let local_sites: Vec<_> = sites
        .iter()
        .map(|s| ecp::Site {
            atom: s.atom,
            potential: s.potential.local(),
        })
        .collect();
    // Validate public/mutable shells before calling n_functions or preparing
    // fixed-size s/p/d scratch. Also validates site uniqueness and identity.
    let mut hamiltonian = ecp::local_terms(ctx, mol, basis, &local_sites)?;
    let nbf = basis.n_functions();
    if nbf > 32 {
        return Err(invalid("multicentre reference is limited to 32 AOs"));
    }
    let mut ordered = sites.to_vec();
    ordered.sort_by_key(|s| s.atom);
    let prepared = prepare(basis);
    let mut refinement = Vec::new();
    for site in ordered {
        if site
            .potential
            .channels()
            .iter()
            .all(|c| c.corrections().is_empty())
        {
            continue;
        }
        let scale = reference_scale(mol, basis, site)?;
        let center = mol.atoms[site.atom].position;
        // Relative coordinates avoid subtracting a large translated grid point.
        let offsets: Vec<_> = basis
            .shells
            .iter()
            .map(|s| {
                [
                    center.x - s.center.x,
                    center.y - s.center.y,
                    center.z - s.center.z,
                ]
            })
            .collect();
        let (correction, report) = refine(ctx, &prepared, &offsets, site, scale, settings)?;
        for mu in 0..nbf {
            for nu in 0..=mu {
                let value = hamiltonian.attraction.get(mu, nu) + correction[mu * nbf + nu];
                hamiltonian.attraction.set(mu, nu, value);
                hamiltonian.attraction.set(nu, mu, value);
            }
        }
        refinement.push(report);
    }
    ctx.check_cancelled()?;
    if !hamiltonian.attraction.all_finite() {
        return Err(numeric("nonfinite complete attraction matrix"));
    }
    Ok(Terms {
        hamiltonian,
        refinement,
    })
}

fn validate_reference(
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
) -> Result<()> {
    if !(1e-13..=1e-6).contains(&settings.tolerance)
        || !(1..=2).contains(&settings.max_rounds)
        || mol.len() > 32
        || basis.shells.len() > 32
        || sites.len() > 32
    {
        return Err(invalid(
            "require valid settings and at most 32 atoms, shells and sites",
        ));
    }
    for site in sites {
        require_spd_channels(site.potential)?;
    }
    Ok(())
}

/// Refuse an f projector in the bounded s/p/d evaluators by name.
///
/// The reference quadrature and the analytic-angular drivers index fixed
/// three-channel arrays; an f channel (accepted by the data layer since the
/// def2/cc-pVnZ-PP extension) is evaluated only by the general streamed
/// evaluator, `relativistic::semilocal::general`. Never drop the channel.
pub(crate) fn require_spd_channels(model: &SemilocalEcp) -> Result<()> {
    if model.channels().iter().any(|c| c.l() > 2) {
        return Err(QError::InvalidInput {
            field: "ecp.semilocal".into(),
            message: "this bounded evaluator supports s, p and d projectors only; \
                      an f projector is evaluated by relativistic::semilocal::general"
                .into(),
        });
    }
    Ok(())
}

/// Differentiate the complete bounded model along atom-attached AO/site motion.
///
/// Seeds follow [`ecp::local_directional_terms`]: one dimensionless Cartesian
/// vector per physical atom, each component in `[-1,1]`, with derivatives in
/// Ha/Bohr. Exponents, coefficients and occupations are fixed. Native dual
/// numbers differentiate each AO projection in coordinates relative to its
/// moving ECP centre; no finite differences are performed by this routine.
/// Radial mappings and mesh choices are held fixed while differentiating.
/// Both value and derivative must independently pass angular, radial and
/// termwise checks on the accepted mesh. Derivative refinement can select a
/// finer mesh than [`terms`], so value bits need not match that separate call.
/// Empty channels retain the analytic local directional result's bits.
///
/// This is not an SCF energy gradient: kinetic/overlap, density/Pulay response,
/// physical ECP/basis validation and ECP workflow dispatch remain unavailable.
/// Mesh changes are diagnostics, not certified integration or energy bounds.
///
/// # Errors
/// Inherits [`terms`] reference-domain and [`ecp::local_directional_terms`]
/// input checks. Refuses invalid derivative tolerances, nonfinite values or
/// tangents, and failure of either refinement test. A 16 MiB dual workspace
/// is reserved in addition to temporary analytic local derivative/value
/// reservations. Cancellation and memory failures release all reservations.
pub fn directional_terms(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    direction: &[[f64; 3]],
    settings: DirectionalSettings,
) -> Result<DirectionalTerms> {
    directional_terms_impl(ctx, mol, basis, sites, direction, settings, 0)
}

/// Differentiate on the finest mesh allowed by `settings`, without selecting
/// a different mesh for each direction. One round fixes `(96,24,48)` orders;
/// two rounds fix `(192,48,96)`. Sites with exponent spread >16 instead use
/// 128/256 radial nodes; angular orders are unchanged. Both value and tangent must still pass all
/// independent refinement checks against angular-only and radial-only
/// coarsenings. There is no fallback to an earlier mesh on failure.
///
/// This permits multiple Cartesian components to share exactly the same
/// Hamiltonian. Meshes and radial mappings remain fixed during differentiation;
/// the diagnostics do not certify physical ECP or derivative accuracy.
/// Empty channels preserve the analytic local result as in [`directional_terms`].
///
/// # Errors
/// Inherits all validation, numeric, cancellation and 16 MiB workspace
/// admission checks of [`directional_terms`].
pub fn directional_terms_on_finest_mesh(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    direction: &[[f64; 3]],
    settings: DirectionalSettings,
) -> Result<DirectionalTerms> {
    directional_terms_impl(
        ctx,
        mol,
        basis,
        sites,
        direction,
        settings,
        settings.value.max_rounds.saturating_sub(1),
    )
}

fn directional_terms_impl(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    direction: &[[f64; 3]],
    settings: DirectionalSettings,
    first_round: usize,
) -> Result<DirectionalTerms> {
    ctx.check_cancelled()?;
    validate_reference(mol, basis, sites, settings.value)?;
    if !(1e-13..=1e-6).contains(&settings.derivative_tolerance) {
        return Err(invalid(
            "derivative tolerance must be in [1e-13,1e-6] Ha/Bohr",
        ));
    }
    let _memory = Reservation::new(ctx, DIRECTIONAL_WORKSPACE_BYTES)?;
    let local_sites: Vec<_> = sites
        .iter()
        .map(|s| ecp::Site {
            atom: s.atom,
            potential: s.potential.local(),
        })
        .collect();
    let mut hamiltonian = ecp::local_directional_terms(ctx, mol, basis, &local_sites, direction)?;
    let nbf = basis.n_functions();
    if nbf > 32 {
        return Err(invalid("multicentre reference is limited to 32 AOs"));
    }
    let prepared = prepare(basis);
    let mut ordered = sites.to_vec();
    ordered.sort_by_key(|s| s.atom);
    let mut refinement = Vec::new();
    for site in ordered {
        if site
            .potential
            .channels()
            .iter()
            .all(|c| c.corrections().is_empty())
        {
            continue;
        }
        let scale = reference_scale(mol, basis, site)?;
        let center = mol.atoms[site.atom].position;
        let offsets: Vec<_> = basis
            .shells
            .iter()
            .map(|s| {
                let offset = [
                    center.x - s.center.x,
                    center.y - s.center.y,
                    center.z - s.center.z,
                ];
                [0, 1, 2].map(|d| Dual {
                    value: offset[d],
                    derivative: direction[site.atom][d] - direction[s.atom][d],
                })
            })
            .collect();
        let (correction, report) =
            refine_directional(ctx, &prepared, &offsets, site, scale, settings, first_round)?;
        for mu in 0..nbf {
            for nu in 0..=mu {
                let delta = correction[mu * nbf + nu];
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
        return Err(numeric("nonfinite complete attraction value or derivative"));
    }
    Ok(DirectionalTerms {
        hamiltonian,
        refinement,
    })
}

fn exponent_limits<'a>(
    shells: impl Iterator<Item = &'a Shell>,
    model: &SemilocalEcp,
) -> (f64, f64) {
    let exponents = shells.flat_map(|s| s.exponents.iter().copied()).chain(
        model
            .channels()
            .iter()
            .flat_map(|c| c.corrections().iter().map(|t| t.exponent())),
    );
    let (mut min, mut max) = (f64::INFINITY, 0.0_f64);
    for exponent in exponents {
        min = min.min(exponent);
        max = max.max(exponent);
    }
    (min, max)
}

fn reference_scale(mol: &Molecule, basis: &BasisSet, site: Site<'_>) -> Result<f64> {
    let (min, max) = exponent_limits(basis.shells.iter(), site.potential);
    let coefficients_ok = basis
        .shells
        .iter()
        .flat_map(|s| s.coefficients.iter().copied())
        .chain(
            site.potential
                .channels()
                .iter()
                .flat_map(|c| c.corrections().iter().map(|t| t.coefficient())),
        )
        .all(|c| c.abs() <= 1e6);
    let center = mol.atoms[site.atom].position;
    if min < 1e-6
        || max > 1e6
        || max / min > 4096.0
        || !coefficients_ok
        || basis
            .shells
            .iter()
            .any(|s| center.distance(&s.center) * max.sqrt() > 8.0)
    {
        return Err(invalid(
            "exponents, coefficients or displacements exceed the bounded reference domain",
        ));
    }
    Ok(1.0 / min.sqrt())
}

fn refine(
    ctx: &Ctx,
    shells: &[PreparedShell<'_>],
    offsets: &[[f64; 3]],
    site: Site<'_>,
    scale: f64,
    settings: Settings,
) -> Result<(Vec<f64>, Refinement)> {
    let (min, max) = exponent_limits(shells.iter().map(|s| s.shell), site.potential);
    for round in 0..settings.max_rounds {
        let radial = if max / min > 16.0 { 128 } else { 96 } << round;
        let polar = 24 << round;
        let [fine, angular_coarse, radial_coarse] =
            refinement_grids(ctx, shells, offsets, site.potential, scale, (radial, polar))?;
        let report = refinement_report(site, radial, polar, &fine, &angular_coarse, &radial_coarse);
        if report.passes(settings.tolerance) {
            return Ok((fine.matrix, report));
        }
        if round + 1 == settings.max_rounds {
            return Err(numeric(&format!(
                "atom {} failed refinement: net angular={:e}, net radial={:e}, termwise angular={:e}, termwise radial={:e}, threshold={:e}",
                site.atom,
                report.angular_change,
                report.radial_change,
                report.angular_change_sum,
                report.radial_change_sum,
                settings.tolerance,
            )));
        }
    }
    unreachable!("settings validated before refinement")
}

fn refinement_grids<R: Real>(
    ctx: &Ctx,
    shells: &[PreparedShell<'_>],
    offsets: &[[R; 3]],
    model: &SemilocalEcp,
    scale: f64,
    orders: (usize, usize),
) -> Result<[Integrated<R>; 3]> {
    let (radial, polar) = orders;
    let (min, max) = exponent_limits(shells.iter().map(|s| s.shell), model);
    let distant = offsets.iter().any(|o| {
        let p = qemicore_mol::Point::bohr(o[0].value(), o[1].value(), o[2].value());
        p.distance(&qemicore_mol::Point::bohr(0.0, 0.0, 0.0)) * max.sqrt() > 4.0
    });
    let coarse_radial = if max / min > 16.0 {
        radial - 16
    } else if distant {
        radial - radial / 4
    } else {
        radial / 2
    };
    let coarse_polar = if distant && max / min > 16.0 {
        polar - polar / 16
    } else if distant {
        polar - polar / 8
    } else {
        polar / 2
    };
    Ok([
        integrate(ctx, shells, offsets, model, scale, (radial, polar))?,
        integrate(ctx, shells, offsets, model, scale, (radial, coarse_polar))?,
        integrate(ctx, shells, offsets, model, scale, (coarse_radial, polar))?,
    ])
}

fn refine_directional(
    ctx: &Ctx,
    shells: &[PreparedShell<'_>],
    offsets: &[[Dual; 3]],
    site: Site<'_>,
    scale: f64,
    settings: DirectionalSettings,
    first_round: usize,
) -> Result<(Vec<Dual>, DirectionalRefinement)> {
    let (min, max) = exponent_limits(shells.iter().map(|s| s.shell), site.potential);
    for round in first_round..settings.value.max_rounds {
        let radial = if max / min > 16.0 { 128 } else { 96 } << round;
        let polar = 24 << round;
        let [fine, angular, coarse_radial] =
            refinement_grids(ctx, shells, offsets, site.potential, scale, (radial, polar))?;
        let report = directional_report(site, (radial, polar), &fine, &angular, &coarse_radial)?;
        if report.value.passes(settings.value.tolerance)
            && report.derivative.passes(settings.derivative_tolerance)
        {
            return Ok((fine.matrix, report));
        }
        if round + 1 == settings.value.max_rounds {
            return Err(numeric(&format!(
                "atom {} failed directional refinement: value={:?}, derivative={:?}, value threshold={:e}, derivative threshold={:e}",
                site.atom,
                report.value,
                report.derivative,
                settings.value.tolerance,
                settings.derivative_tolerance,
            )));
        }
    }
    unreachable!("settings validated before refinement")
}

fn directional_report(
    site: Site<'_>,
    orders: (usize, usize),
    fine: &Integrated<Dual>,
    angular: &Integrated<Dual>,
    radial: &Integrated<Dual>,
) -> Result<DirectionalRefinement> {
    // Check BOTH channels before max reductions: f64::max can ignore NaNs.
    for grid in [fine, angular, radial] {
        if grid
            .matrix
            .iter()
            .chain(grid.term_matrices.iter().flatten())
            .any(|x| !x.value.is_finite() || !x.derivative.is_finite())
        {
            return Err(numeric(
                "nonfinite channel value or derivative on refinement mesh",
            ));
        }
    }
    Ok(DirectionalRefinement {
        value: refinement_report_by(site, orders.0, orders.1, fine, angular, radial, |x| x.value),
        derivative: refinement_report_by(site, orders.0, orders.1, fine, angular, radial, |x| {
            x.derivative
        }),
    })
}

fn max_change<R: Copy>(fine: &[R], coarse: &[R], project: fn(R) -> f64) -> f64 {
    fine.iter()
        .zip(coarse)
        .map(|(&a, &b)| (project(a) - project(b)).abs())
        .fold(0.0_f64, f64::max)
}

fn refinement_report(
    site: Site<'_>,
    radial: usize,
    polar: usize,
    fine: &Integrated<f64>,
    angular: &Integrated<f64>,
    coarse_radial: &Integrated<f64>,
) -> Refinement {
    refinement_report_by(site, radial, polar, fine, angular, coarse_radial, |x| x)
}

fn refinement_report_by<R: Copy>(
    site: Site<'_>,
    radial: usize,
    polar: usize,
    fine: &Integrated<R>,
    angular: &Integrated<R>,
    coarse_radial: &Integrated<R>,
    project: fn(R) -> f64,
) -> Refinement {
    let mut terms = Vec::new();
    for channel in site.potential.channels() {
        for term_index in 0..channel.corrections().len() {
            let i = terms.len();
            terms.push(TermRefinement {
                l: channel.l(),
                term_index,
                angular_change: max_change(
                    &fine.term_matrices[i],
                    &angular.term_matrices[i],
                    project,
                ),
                radial_change: max_change(
                    &fine.term_matrices[i],
                    &coarse_radial.term_matrices[i],
                    project,
                ),
            });
        }
    }
    Refinement {
        atom: site.atom,
        radial_order: radial,
        radial_comparison_order: coarse_radial.radial_order,
        polar_order: polar,
        polar_comparison_order: angular.polar_order,
        angular_change: max_change(&fine.matrix, &angular.matrix, project),
        radial_change: max_change(&fine.matrix, &coarse_radial.matrix, project),
        angular_change_sum: sum(&terms.iter().map(|t| t.angular_change).collect::<Vec<_>>()),
        radial_change_sum: sum(&terms.iter().map(|t| t.radial_change).collect::<Vec<_>>()),
        terms,
    }
}

#[derive(Debug)]
struct Integrated<R> {
    radial_order: usize,
    polar_order: usize,
    matrix: Vec<R>,
    // Packed lower triangles, in canonical channel then radial term order.
    term_matrices: Vec<Vec<R>>,
}

fn triangle(mu: usize, nu: usize) -> usize {
    mu * (mu + 1) / 2 + nu
}

struct PreparedShell<'a> {
    shell: &'a Shell,
    offset: usize,
    components: Vec<([i32; 3], f64)>,
    transform: Vec<f64>,
}

fn prepare(basis: &BasisSet) -> Vec<PreparedShell<'_>> {
    basis
        .shells
        .iter()
        .zip(basis.shell_offsets())
        .map(|(shell, offset)| PreparedShell {
            shell,
            offset,
            components: ordering::cartesian_components(shell.l)
                .iter()
                .map(|&(i, j, k)| {
                    (
                        [
                            i32::try_from(i).expect("s/p/d"),
                            i32::try_from(j).expect("s/p/d"),
                            i32::try_from(k).expect("s/p/d"),
                        ],
                        shell.component_norm(i, j, k),
                    )
                })
                .collect(),
            transform: shell.transform(),
        })
        .collect()
}

impl PreparedShell<'_> {
    fn values<R: Real>(&self, displacement: [R; 3]) -> [R; 6] {
        let [x, y, z] = displacement;
        let r2 = z.mul_add(z, x.mul_add(x, y * y));
        let mut primitives = [R::ZERO; 12];
        for ((value, &alpha), &coefficient) in primitives
            .iter_mut()
            .zip(&self.shell.exponents)
            .zip(&self.shell.coefficients)
        {
            *value = R::from_f64(coefficient) * (-R::from_f64(alpha) * r2).exp();
        }
        let radial = sum_real(&primitives[..self.shell.exponents.len()]);
        let mut cartesian = [R::ZERO; 6];
        for (value, &(powers, norm)) in cartesian.iter_mut().zip(&self.components) {
            *value = x.powi(powers[0])
                * y.powi(powers[1])
                * z.powi(powers[2])
                * radial
                * R::from_f64(norm);
        }
        let mut values = [R::ZERO; 6];
        for (pure, value) in values.iter_mut().enumerate().take(self.shell.size()) {
            let mut products = [R::ZERO; 6];
            for (cart, product) in products.iter_mut().enumerate().take(self.components.len()) {
                *product =
                    cartesian[cart] * R::from_f64(self.transform[cart * self.shell.size() + pure]);
            }
            *value = sum_real(&products[..self.components.len()]);
        }
        values
    }
}

struct AngularPoint {
    direction: [f64; 3],
    harmonics: [f64; 9],
    weight: f64,
}

fn angular_grid(polar: usize) -> Vec<AngularPoint> {
    let (nodes, weights) = gauss_legendre(polar);
    let azimuthal = 2 * polar;
    let phi_weight = 2.0 * PI / f64::from(u32::try_from(azimuthal).expect("bounded order"));
    let mut grid = Vec::with_capacity(polar * azimuthal);
    for (&z, &weight) in nodes.iter().zip(&weights) {
        for phi_index in 0..azimuthal {
            let phi = phi_weight * f64::from(u32::try_from(phi_index).expect("bounded order"));
            let rho = (1.0 - z * z).sqrt();
            let (x, y) = (rho * phi.cos(), rho * phi.sin());
            let s = (1.0 / (4.0 * PI)).sqrt();
            let p = (3.0 / (4.0 * PI)).sqrt();
            let d = (15.0 / (4.0 * PI)).sqrt();
            grid.push(AngularPoint {
                direction: [x, y, z],
                weight: weight * phi_weight,
                harmonics: [
                    s,
                    p * x,
                    p * y,
                    p * z,
                    d * x * y,
                    d * y * z,
                    d * (3.0 * z * z - 1.0) / (2.0 * 3.0_f64.sqrt()),
                    d * x * z,
                    d * (x * x - y * y) / 2.0,
                ],
            });
        }
    }
    grid
}

// The old rule is retained bitwise on its original domain. For larger spreads,
// panels resolve Gaussian widths from 1/sqrt(max) to 1/sqrt(min), then the
// mapped infinite tail. A fixed inner band covers displaced tight peaks;
// outer widths double. At most eleven panels share the requested total order,
// not that order per panel. Refinement must resolve both peaks and the tail.
// Fine/coarse rules use identical boundaries and independently refined orders.
fn radial_nodes(order: usize, spread: f64) -> (Vec<f64>, Vec<f64>) {
    if spread <= 16.0 {
        return gauss_legendre_on(order, 0.0, 1.0);
    }
    let mut boundaries = vec![0.0];
    // Quantize the smallest relative width up to a power of two. Exact
    // power-of-two boundaries avoid near-zero panels at a spread transition
    // (and nodes collapsing to one float when a boundary nearly equals 1).
    let mut width = 1.0;
    let tightest = 1.0 / spread.sqrt();
    while width > tightest {
        width *= 0.5;
    }
    if width < tightest {
        width *= 2.0;
    }
    // Cover the entire allowed displacement (8 tightest widths) and its
    // Gaussian shoulder with uniform panels. Since tightest <= width < 2*tightest,
    // sixteen quantized widths cover that displacement and its outer shoulder.
    // This is determined solely by exponents, not the current geometry or seed.
    let step = 2.0 * width;
    for index in 1..=8 {
        let edge = f64::from(index) * step;
        if edge < 1.0 {
            boundaries.push(edge);
        }
    }
    width *= 32.0;
    while width < 1.0 {
        boundaries.push(width);
        width *= 2.0;
    }
    boundaries.push(1.0);
    let panels = boundaries.len(); // finite intervals plus the infinite tail
    let (mut nodes, mut weights) = (Vec::with_capacity(order), Vec::with_capacity(order));
    // The broadest Gaussian's outer maximum needs a resolved infinite tail:
    // reserve three eighths of all nodes there. Finite panels split the other
    // five eighths, distributing remainder nodes in fixed panel-index order.
    // Reducing the total order by sixteen reduces EVERY panel's order,
    // including the tail (at most ten finite panels share ten fewer nodes).
    let tail = 3 * order / 8;
    let finite = order - tail;
    let share = finite / (panels - 1);
    let remainder = finite % (panels - 1);
    for (index, ends) in boundaries.windows(2).enumerate() {
        // Integrate directly in u=r/scale on finite panels, avoiding rational
        // distortion of their Gaussian peaks. Express nodes/weights in t for
        // the shared kernel; its Jacobian restores the physical dr measure.
        let (x, w) = gauss_legendre_on(share + usize::from(index < remainder), ends[0], ends[1]);
        nodes.extend(x.iter().map(|u| u / (1.0 + u)));
        weights.extend(x.iter().zip(w).map(|(u, w)| w / (1.0 + u).powi(2)));
    }
    let (x, w) = gauss_legendre_on(tail, 0.5, 1.0);
    nodes.extend(x);
    weights.extend(w);
    (nodes, weights)
}

/// Derivative orders the fixed-mesh kernel [`integrate`] is certified to.
///
/// The measure at order `k` is the absolute error, in Hartree per Bohr^k, of
/// a coordinate derivative against a central difference of the next-lower
/// order on the same fixed quadrature. A dual differentiates the quadrature
/// sum exactly, so this is a statement about the sum and not about the
/// integral: whether the mesh has resolved the integral is the refinement
/// reports' question, and they answer it for the value and the first tangent
/// only. No job requests a second derivative from this kernel; the second
/// order exists as the dense-mesh oracle the analytic radial path is tested
/// against, and the ceiling is the order the tests reach.
const FIXED_MESH_CERTIFICATE: Certificate = Certificate::new(
    "qemicore_ints::relativistic::semilocal::integrate",
    &[1e-9, 2e-9],
);

// One fixed-grid kernel for values and directional coordinate duals. Scale and
// grid orders are fixed parameters, not differentiated adaptive decisions.
// All reductions use the shared deterministic implementation, with no pruning.
#[allow(clippy::too_many_lines)]
fn integrate<R: Real>(
    ctx: &Ctx,
    shells: &[PreparedShell<'_>],
    offsets: &[[R; 3]],
    model: &SemilocalEcp,
    scale: f64,
    orders: (usize, usize),
) -> Result<Integrated<R>> {
    FIXED_MESH_CERTIFICATE.admit::<R>()?;
    let (radial, polar) = orders;
    let nbf: usize = shells.iter().map(|s| s.shell.size()).sum();
    let angular = angular_grid(polar);
    let nang = angular.len();
    let mut weighted_harmonics = vec![R::ZERO; 9 * nang];
    for (a, point) in angular.iter().enumerate() {
        for m in 0..9 {
            weighted_harmonics[m * nang + a] = R::from_f64(point.weight * point.harmonics[m]);
        }
    }
    let (min, max) = exponent_limits(shells.iter().map(|s| s.shell), model);
    let (nodes, weights) = radial_nodes(radial, max / min);
    let pairs = nbf * (nbf + 1) / 2;
    let mut radial_integrands = vec![R::ZERO; pairs * radial];
    // Retain each channel's angular overlap, not one radial array per term.
    // This keeps the maximal 48-term public case in the existing memory class.
    let mut channel_samples = vec![R::ZERO; 3 * pairs * radial];
    let mut radial_rule = Vec::with_capacity(radial);
    let mut samples = vec![R::ZERO; nbf * nang];
    let mut projections = vec![R::ZERO; nbf * 9];
    for (r_index, (&t, &weight)) in nodes.iter().zip(&weights).enumerate() {
        ctx.check_cancelled()?;
        let radius = scale * t / (1.0 - t);
        let jacobian = scale / (1.0 - t).powi(2);
        radial_rule.push((radius, weight * jacobian));
        for (shell, offset) in shells.iter().zip(offsets) {
            for (a, point) in angular.iter().enumerate() {
                let displacement = std::array::from_fn(|axis| {
                    offset[axis] + R::from_f64(radius * point.direction[axis])
                });
                let values = shell.values(displacement);
                for (mu, value) in values.iter().enumerate().take(shell.shell.size()) {
                    samples[(shell.offset + mu) * nang + a] = *value;
                }
            }
        }
        for mu in 0..nbf {
            for m in 0..9 {
                projections[mu * 9 + m] = dot_real(
                    &samples[mu * nang..(mu + 1) * nang],
                    &weighted_harmonics[m * nang..(m + 1) * nang],
                );
            }
        }
        let mut radial_weights = [0.0; 3];
        for channel in model.channels() {
            let mut terms = [0.0; 16];
            for (value, term) in terms.iter_mut().zip(channel.corrections()) {
                // r² measure absorbs inverse powers: no evaluation at a pole.
                *value = term.coefficient()
                    * radius.powi(term.power() + 2)
                    * (-term.exponent() * radius * radius).exp();
            }
            radial_weights[channel.l() as usize] = weight * jacobian * sum(&terms);
        }
        for mu in 0..nbf {
            for nu in 0..=mu {
                let mut channels = [R::ZERO; 3];
                for (l, &radial_weight) in radial_weights.iter().enumerate() {
                    let start = l * l;
                    let end = (l + 1) * (l + 1);
                    let angular_overlap = dot_real(
                        &projections[mu * 9 + start..mu * 9 + end],
                        &projections[nu * 9 + start..nu * 9 + end],
                    );
                    channel_samples[(l * pairs + triangle(mu, nu)) * radial + r_index] =
                        angular_overlap;
                    channels[l] = R::from_f64(radial_weight) * angular_overlap;
                }
                radial_integrands[triangle(mu, nu) * radial + r_index] = sum_real(&channels);
            }
        }
    }
    let mut matrix = vec![R::ZERO; nbf * nbf];
    for mu in 0..nbf {
        for nu in 0..=mu {
            let pair = triangle(mu, nu);
            let value = sum_real(&radial_integrands[pair * radial..(pair + 1) * radial]);
            if !value.value().is_finite() {
                return Err(numeric("nonfinite channel matrix"));
            }
            matrix[mu * nbf + nu] = value;
            matrix[nu * nbf + mu] = value;
        }
    }
    ctx.check_cancelled()?;
    let term_matrices = separate_terms(ctx, model, &channel_samples, &radial_rule, pairs)?;
    Ok(Integrated {
        radial_order: radial,
        polar_order: polar,
        matrix,
        term_matrices,
    })
}

// Preserve the original net-matrix arithmetic above. The separate projections
// below are used only for admission diagnostics, not to re-sum the Hamiltonian.
fn separate_terms<R: Real>(
    ctx: &Ctx,
    model: &SemilocalEcp,
    samples: &[R],
    radial_rule: &[(f64, f64)],
    pairs: usize,
) -> Result<Vec<Vec<R>>> {
    let radial = radial_rule.len();
    let mut output = Vec::new();
    let mut products = vec![R::ZERO; radial];
    for channel in model.channels() {
        for term in channel.corrections() {
            ctx.check_cancelled()?;
            let weights: Vec<_> = radial_rule
                .iter()
                .map(|&(radius, measure)| {
                    R::from_f64(
                        measure
                            * (term.coefficient()
                                * radius.powi(term.power() + 2)
                                * (-term.exponent() * radius * radius).exp()),
                    )
                })
                .collect();
            let mut matrix = Vec::with_capacity(pairs);
            for pair in 0..pairs {
                let start = (channel.l() as usize * pairs + pair) * radial;
                for r in 0..radial {
                    products[r] = weights[r] * samples[start + r];
                }
                let value = sum_real(&products);
                if !value.value().is_finite() {
                    return Err(numeric("nonfinite individual radial-term matrix"));
                }
                matrix.push(value);
            }
            output.push(matrix);
        }
    }
    ctx.check_cancelled()?;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_basis::ecp::{GaussianTerm, LocalEcp, ProjectorChannel};
    use qemicore_mol::{Atom, Point};
    use qemicore_tensor::dual::Dual;

    fn move_geometry(
        mol: &Molecule,
        basis: &BasisSet,
        direction: &[[f64; 3]],
        step: f64,
    ) -> (Molecule, BasisSet) {
        let mut mol = mol.clone();
        let mut basis = basis.clone();
        for (atom, seed) in mol.atoms.iter_mut().zip(direction) {
            atom.position.x += step * seed[0];
            atom.position.y += step * seed[1];
            atom.position.z += step * seed[2];
        }
        for shell in &mut basis.shells {
            shell.center = mol.atoms[shell.atom].position;
        }
        (mol, basis)
    }

    #[test]
    fn fixed_mesh_directional_values_are_seed_independent_and_refined() {
        let mol = molecule(&[[0.0; 3], [0.5, -0.3, 0.7]]);
        let basis = basis(&mol, &[(0, 0, false), (1, 0, false)]);
        let potential = model(vec![channel(1, -1, -0.2), channel(2, 0, 0.3)]);
        let sites = [Site {
            atom: 0,
            potential: &potential,
        }];
        let ctx = Ctx::new().with_memory_limit(22 << 20);
        let mut value_bits = None;
        for direction in [
            [[0.0; 3]; 2],
            [[1.0, 0.0, 0.0], [0.0; 3]],
            [[0.0; 3], [0.0, 0.0, 1.0]],
        ] {
            let settings = DirectionalSettings::default();
            let got =
                directional_terms_on_finest_mesh(&ctx, &mol, &basis, &sites, &direction, settings)
                    .unwrap();
            assert_eq!(got.refinement[0].value.radial_order, 192);
            assert_eq!(got.refinement[0].derivative.polar_order, 48);
            assert!(got.refinement[0].value.passes(settings.value.tolerance));
            assert!(
                got.refinement[0]
                    .derivative
                    .passes(settings.derivative_tolerance)
            );
            let bits: Vec<_> = got
                .hamiltonian
                .hamiltonian
                .attraction
                .as_slice()
                .iter()
                .map(|x| x.to_bits())
                .collect();
            if let Some(expected) = &value_bits {
                assert_eq!(&bits, expected);
            } else {
                value_bits = Some(bits);
            }
            let adaptive =
                directional_terms(&ctx, &mol, &basis, &sites, &direction, settings).unwrap();
            assert_eq!(adaptive.refinement[0].value.radial_order, 96);
            for (a, b) in got
                .hamiltonian
                .attraction_derivative
                .as_slice()
                .iter()
                .zip(adaptive.hamiltonian.attraction_derivative.as_slice())
            {
                assert!((a - b).abs() < 3e-10);
            }
            let mut one_round = settings;
            one_round.value.max_rounds = 1;
            let fixed =
                directional_terms_on_finest_mesh(&ctx, &mol, &basis, &sites, &direction, one_round)
                    .unwrap();
            assert_eq!(fixed.refinement, adaptive.refinement);
            assert_eq!(ctx.memory().used(), 0);
        }
    }

    #[test]
    fn fixed_mesh_directional_keeps_validation_and_local_bits() {
        let mol = molecule(&[[0.0; 3], [0.5, -0.3, 0.7]]);
        let basis = basis(&mol, &[(0, 0, false), (1, 0, false)]);
        let ctx = Ctx::new();
        let direction = [[0.2, 0.1, -0.3], [-0.1, 0.3, 0.0]];
        let settings = DirectionalSettings::default();
        let got = directional_terms_on_finest_mesh(&ctx, &mol, &basis, &[], &direction, settings)
            .unwrap();
        let want = directional_terms(&ctx, &mol, &basis, &[], &direction, settings).unwrap();
        assert!(got.refinement.is_empty());
        for (a, b) in got
            .hamiltonian
            .attraction_derivative
            .as_slice()
            .iter()
            .zip(want.hamiltonian.attraction_derivative.as_slice())
        {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for rounds in [0, 3, usize::MAX] {
            let mut bad = settings;
            bad.value.max_rounds = rounds;
            assert_eq!(
                directional_terms_on_finest_mesh(&ctx, &mol, &basis, &[], &direction, bad)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        let mut bad = settings;
        bad.derivative_tolerance = f64::NAN;
        assert_eq!(
            directional_terms_on_finest_mesh(&ctx, &mol, &basis, &[], &direction, bad)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(
            directional_terms_on_finest_mesh(&ctx, &mol, &basis, &[], &[], settings)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        let limited = Ctx::new().with_memory_limit(16 << 20);
        assert_eq!(
            directional_terms_on_finest_mesh(&limited, &mol, &basis, &[], &direction, settings)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(limited.memory().used(), 0);
        ctx.cancel_token().cancel();
        assert_eq!(
            directional_terms_on_finest_mesh(&ctx, &mol, &basis, &[], &direction, settings)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn directional_complete_models_match_comoving_finite_differences() {
        let mol = molecule(&[[0.0; 3], [0.5, -0.3, 0.7]]);
        let corrections: Vec<_> = [-2, -1, 0, 2]
            .map(|p| GaussianTerm::new(p, 0.6, 0.1 * f64::from(p + 1)).unwrap())
            .to_vec();
        let potential = SemilocalEcp::new(
            LocalEcp::new(2, 0, vec![GaussianTerm::new(-2, 0.5, 0.2).unwrap()]).unwrap(),
            (0..=2)
                .map(|l| ProjectorChannel::new(l, corrections.clone()).unwrap())
                .collect(),
        )
        .unwrap();
        let other = model(vec![channel(1, -1, -0.2), channel(2, 0, 0.3)]);
        let sites = [
            Site {
                atom: 1,
                potential: &other,
            },
            Site {
                atom: 0,
                potential: &potential,
            },
        ];
        let direction = [[0.2, -0.3, 0.1], [-0.1, 0.4, -0.2]];
        for pure in [false, true] {
            let basis = basis(&mol, &[(0, 0, false), (0, 1, false), (1, 2, pure)]);
            let ctx = Ctx::new().with_memory_limit(22 << 20);
            let got = directional_terms(
                &ctx,
                &mol,
                &basis,
                &sites,
                &direction,
                DirectionalSettings::default(),
            )
            .unwrap();
            let value = terms(&ctx, &mol, &basis, &sites, Settings::default()).unwrap();
            let step = 2e-5;
            let (mp, bp) = move_geometry(&mol, &basis, &direction, step);
            let (mm, bm) = move_geometry(&mol, &basis, &direction, -step);
            let plus = terms(&ctx, &mp, &bp, &sites, Settings::default()).unwrap();
            let minus = terms(&ctx, &mm, &bm, &sites, Settings::default()).unwrap();
            for i in 0..basis.n_functions() {
                for j in 0..basis.n_functions() {
                    let derivative = got.hamiltonian.attraction_derivative.get(i, j);
                    let fd = (plus.hamiltonian.attraction.get(i, j)
                        - minus.hamiltonian.attraction.get(i, j))
                        / (2.0 * step);
                    assert!(
                        (derivative - fd).abs() < 3e-8,
                        "({i},{j}) AD={derivative:e}, FD={fd:e}"
                    );
                    assert_eq!(
                        derivative.to_bits(),
                        got.hamiltonian.attraction_derivative.get(j, i).to_bits()
                    );
                    assert!(
                        (got.hamiltonian.hamiltonian.attraction.get(i, j)
                            - value.hamiltonian.attraction.get(i, j))
                        .abs()
                            < 3e-10
                    );
                }
            }
            let fd = (plus.hamiltonian.nuclear_repulsion - minus.hamiltonian.nuclear_repulsion)
                / (2.0 * step);
            assert!((got.hamiltonian.nuclear_repulsion_derivative - fd).abs() < 3e-8);
            assert_eq!(
                got.refinement
                    .iter()
                    .map(|r| r.value.atom)
                    .collect::<Vec<_>>(),
                vec![0, 1]
            );
            for report in got.refinement {
                assert!(report.value.passes(1e-10));
                assert!(report.derivative.passes(1e-10));
                assert_eq!(report.value.radial_order, report.derivative.radial_order);
                assert_eq!(report.value.polar_order, report.derivative.polar_order);
            }
            assert_eq!(ctx.memory().used(), 0);
        }
    }

    #[test]
    fn directional_complete_channels_match_analytic_local_derivatives() {
        let mol = molecule(&[[0.0; 3], [0.5, -0.3, 0.7]]);
        let basis = basis(
            &mol,
            &[(0, 0, false), (0, 1, false), (0, 2, false), (1, 2, true)],
        );
        let corrections = [-2, -1, 0, 2]
            .map(|p| GaussianTerm::new(p, 0.6, 0.2).unwrap())
            .to_vec();
        let potential = model(
            (0..=2)
                .map(|l| ProjectorChannel::new(l, corrections.clone()).unwrap())
                .collect(),
        );
        let equivalent = LocalEcp::new(2, 0, corrections).unwrap();
        let direction = [[0.3, -0.2, 0.4], [-0.1, 0.2, 0.0]];
        let got = directional_terms(
            &Ctx::new(),
            &mol,
            &basis,
            &[Site {
                atom: 0,
                potential: &potential,
            }],
            &direction,
            DirectionalSettings::default(),
        )
        .unwrap();
        let want = ecp::local_directional_terms(
            &Ctx::new(),
            &mol,
            &basis,
            &[ecp::Site {
                atom: 0,
                potential: &equivalent,
            }],
            &direction,
        )
        .unwrap();
        // Completeness holds when at least one AO stays on the projector,
        // including its geometry derivative under co-moving centre motion.
        for i in 0..10 {
            for j in 0..basis.n_functions() {
                assert!(
                    (got.hamiltonian.attraction_derivative.get(i, j)
                        - want.attraction_derivative.get(i, j))
                    .abs()
                        < 3e-10
                );
            }
        }
    }

    #[test]
    fn directional_translation_linearity_and_thread_site_determinism() {
        let mol = molecule(&[[0.0; 3], [0.5, -0.3, 0.7]]);
        let basis = basis(&mol, &[(0, 0, false), (1, 0, false)]);
        let potential = model(vec![
            channel(0, -2, 0.2),
            channel(1, -1, -0.3),
            channel(2, 2, 0.4),
        ]);
        let sites = [
            Site {
                atom: 0,
                potential: &potential,
            },
            Site {
                atom: 1,
                potential: &potential,
            },
        ];
        let a = [[0.2, -0.1, 0.3], [0.0; 3]];
        let b = [[0.0; 3], [-0.1, 0.2, 0.4]];
        let ab = [a[0], b[1]];
        let eval = |direction: &[[f64; 3]]| {
            directional_terms(
                &Ctx::new(),
                &mol,
                &basis,
                &sites,
                direction,
                DirectionalSettings::default(),
            )
            .unwrap()
        };
        let (ra, rb, rab) = (eval(&a), eval(&b), eval(&ab));
        for ((&x, &y), &z) in ra
            .hamiltonian
            .attraction_derivative
            .as_slice()
            .iter()
            .zip(rb.hamiltonian.attraction_derivative.as_slice())
            .zip(rab.hamiltonian.attraction_derivative.as_slice())
        {
            assert!((x + y - z).abs() < 3e-10);
        }
        for seed in [[0.0; 3], [0.2, -0.3, 0.4]] {
            let translated = eval(&[seed; 2]);
            assert!(
                translated
                    .hamiltonian
                    .attraction_derivative
                    .as_slice()
                    .iter()
                    .all(|x| x.abs() < 2e-13)
            );
            for r in translated.refinement {
                assert_eq!(r.derivative.radial_change_sum.to_bits(), 0);
            }
        }
        for threads in [1, 2, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let got = pool.install(|| {
                directional_terms(
                    &Ctx::new(),
                    &mol,
                    &basis,
                    &[sites[1], sites[0]],
                    &ab,
                    DirectionalSettings::default(),
                )
                .unwrap()
            });
            assert_eq!(got.refinement, rab.refinement);
            for (x, y) in got
                .hamiltonian
                .attraction_derivative
                .as_slice()
                .iter()
                .zip(rab.hamiltonian.attraction_derivative.as_slice())
            {
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
    }

    #[test]
    fn directional_empty_channels_preserve_local_bits_and_valence_bookkeeping() {
        let mol = Molecule::new(
            vec![
                Atom::new("Na", Point::bohr(0.0, 0.0, 0.0)).unwrap(),
                Atom::new("H", Point::bohr(1.0, 0.0, 0.0)).unwrap(),
            ],
            0,
            1,
        )
        .unwrap();
        let basis = basis(&mol, &[(0, 0, false), (1, 0, false)]);
        let local = LocalEcp::new(11, 10, vec![GaussianTerm::new(-1, 0.6, 0.2).unwrap()]).unwrap();
        let direction = [[0.3, 0.1, -0.2], [-0.1, 0.2, 0.4]];
        let want = ecp::local_directional_terms(
            &Ctx::new(),
            &mol,
            &basis,
            &[ecp::Site {
                atom: 0,
                potential: &local,
            }],
            &direction,
        )
        .unwrap();
        for channels in [vec![], vec![channel(0, -2, 0.0)]] {
            let potential = SemilocalEcp::new(local.clone(), channels).unwrap();
            let got = directional_terms(
                &Ctx::new(),
                &mol,
                &basis,
                &[Site {
                    atom: 0,
                    potential: &potential,
                }],
                &direction,
                DirectionalSettings::default(),
            )
            .unwrap();
            for (x, y) in got
                .hamiltonian
                .attraction_derivative
                .as_slice()
                .iter()
                .zip(want.attraction_derivative.as_slice())
            {
                assert_eq!(x.to_bits(), y.to_bits());
            }
            assert_eq!(got.hamiltonian.hamiltonian.effective_charges, vec![1, 1]);
            assert_eq!(got.hamiltonian.hamiltonian.removed_core_electrons, 10);
            assert_eq!(
                (
                    got.hamiltonian.hamiltonian.occupation.alpha,
                    got.hamiltonian.hamiltonian.occupation.beta
                ),
                (1, 1)
            );
            assert_eq!(mol.atoms[0].z, 11);
            assert_eq!(
                got.hamiltonian.nuclear_repulsion_derivative.to_bits(),
                want.nuclear_repulsion_derivative.to_bits()
            );
        }
    }

    #[test]
    fn directional_reports_cannot_hide_termwise_tangents_or_nan() {
        let potential = model(vec![
            ProjectorChannel::new(0, vec![GaussianTerm::new(0, 0.6, 1.0).unwrap(); 2]).unwrap(),
        ]);
        let site = Site {
            atom: 0,
            potential: &potential,
        };
        let mut fine = Integrated {
            radial_order: 192,
            polar_order: 48,
            matrix: vec![Dual::constant(0.0)],
            term_matrices: vec![
                vec![Dual {
                    value: 0.0,
                    derivative: 3.0,
                }],
                vec![Dual {
                    value: 0.0,
                    derivative: -3.0,
                }],
            ],
        };
        let coarse = Integrated {
            radial_order: 96,
            polar_order: 24,
            matrix: vec![Dual::constant(0.0)],
            term_matrices: vec![vec![Dual::constant(0.0)]; 2],
        };
        let report = directional_report(site, (96, 24), &fine, &coarse, &coarse).unwrap();
        assert!(report.value.passes(1e-13));
        assert_eq!(report.derivative.angular_change.to_bits(), 0);
        assert_eq!(
            report.derivative.angular_change_sum.to_bits(),
            6.0_f64.to_bits()
        );
        assert!(!report.derivative.passes(1e-6));
        for bad in [f64::NAN, f64::INFINITY] {
            fine.term_matrices[0][0].derivative = bad;
            for grids in [
                (&fine, &coarse, &coarse),
                (&coarse, &fine, &coarse),
                (&coarse, &coarse, &fine),
            ] {
                assert_eq!(
                    directional_report(site, (96, 24), grids.0, grids.1, grids.2)
                        .unwrap_err()
                        .code(),
                    "NUMERIC"
                );
            }
        }
    }

    #[test]
    fn directional_derivative_gate_refuses_value_converged_meshes() {
        let distance = 4.0 / 1.6_f64.sqrt();
        let mol = molecule(&[[0.0; 3], [distance, 0.0, 0.0]]);
        let basis = BasisSet {
            name: "synthetic derivative refinement".into(),
            shells: (0..2)
                .map(|atom| {
                    let mut s = Shell::new(
                        2,
                        vec![1.6, 0.1],
                        &[0.7, 0.3],
                        mol.atoms[atom].position,
                        atom,
                    )
                    .unwrap();
                    s.pure = true;
                    s
                })
                .collect(),
        };
        let settings = DirectionalSettings {
            value: Settings {
                tolerance: 1e-6,
                max_rounds: 1,
            },
            derivative_tolerance: 1e-13,
        };
        for coefficients in [vec![0.01], vec![0.01, -0.01]] {
            let potential = model(vec![
                ProjectorChannel::new(
                    2,
                    coefficients
                        .iter()
                        .map(|&c| GaussianTerm::new(-2, 0.6, c).unwrap())
                        .collect(),
                )
                .unwrap(),
            ]);
            let site = Site {
                atom: 0,
                potential: &potential,
            };
            let ctx = Ctx::new().with_memory_limit(22 << 20);
            terms(&ctx, &mol, &basis, &[site], settings.value).unwrap();
            let error = directional_terms(
                &ctx,
                &mol,
                &basis,
                &[site],
                &[[0.0; 3], [1.0, 0.0, 0.0]],
                settings,
            )
            .unwrap_err();
            assert_eq!(error.code(), "NUMERIC");
            assert!(error.to_string().contains("failed directional refinement"));
            let resolved = directional_terms(
                &ctx,
                &mol,
                &basis,
                &[site],
                &[[0.0; 3], [1.0, 0.0, 0.0]],
                DirectionalSettings {
                    value: Settings {
                        max_rounds: 2,
                        ..settings.value
                    },
                    ..settings
                },
            )
            .unwrap();
            assert_eq!(resolved.refinement[0].derivative.radial_order, 192);
            assert_eq!(ctx.memory().used(), 0);
        }
    }

    #[test]
    fn directional_refusals_release_all_reservations() {
        let mol = molecule(&[[0.0; 3], [0.5, -0.3, 0.7]]);
        let basis = basis(&mol, &[(0, 0, false), (1, 0, false)]);
        let potential = model(vec![channel(0, 0, 0.2)]);
        let sites = [Site {
            atom: 0,
            potential: &potential,
        }];
        let ctx = Ctx::new().with_memory_limit(22 << 20);
        for tolerance in [f64::NAN, 0.0, 1e-14, 1e-5] {
            let settings = DirectionalSettings {
                derivative_tolerance: tolerance,
                ..DirectionalSettings::default()
            };
            assert_eq!(
                directional_terms(&ctx, &mol, &basis, &sites, &[[0.0; 3]; 2], settings)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        for direction in [
            vec![],
            vec![[f64::NAN, 0.0, 0.0]; 2],
            vec![[1.1, 0.0, 0.0]; 2],
        ] {
            assert_eq!(
                directional_terms(
                    &ctx,
                    &mol,
                    &basis,
                    &sites,
                    &direction,
                    DirectionalSettings::default()
                )
                .unwrap_err()
                .code(),
                "INVALID_INPUT"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
        let mut bad = basis.clone();
        bad.shells[0].atom = usize::MAX;
        assert!(
            directional_terms(
                &ctx,
                &mol,
                &bad,
                &sites,
                &[[0.0; 3]; 2],
                DirectionalSettings::default()
            )
            .is_err()
        );
        bad = basis.clone();
        bad.shells[0].exponents[0] = 100.0;
        assert_eq!(
            directional_terms(
                &ctx,
                &mol,
                &bad,
                &sites,
                &[[0.0; 3]; 2],
                DirectionalSettings::default()
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
        for limit in [1, 16 << 20, 20 << 20] {
            let ctx = Ctx::new().with_memory_limit(limit);
            assert_eq!(
                directional_terms(
                    &ctx,
                    &mol,
                    &basis,
                    &sites,
                    &[[0.0; 3]; 2],
                    DirectionalSettings::default()
                )
                .unwrap_err()
                .code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
        ctx.cancel_token().cancel();
        assert_eq!(
            directional_terms(
                &ctx,
                &mol,
                &basis,
                &sites,
                &[[0.0; 3]; 2],
                DirectionalSettings::default()
            )
            .unwrap_err()
            .code(),
            "CANCELLED"
        );
    }

    #[test]
    fn cancelling_terms_do_not_cancel_the_refinement_diagnostics() {
        let potential = model(vec![
            ProjectorChannel::new(0, vec![GaussianTerm::new(0, 0.6, 1.0).unwrap(); 2]).unwrap(),
            channel(2, 0, 0.0),
        ]);
        let fine = Integrated {
            radial_order: 192,
            polar_order: 48,
            matrix: vec![0.0; 4],
            term_matrices: vec![vec![3.0, -1.0, 1.0], vec![-3.0, 1.0, -1.0], vec![0.0; 3]],
        };
        let angular = Integrated {
            radial_order: 192,
            polar_order: 24,
            matrix: vec![0.0; 4],
            term_matrices: vec![vec![0.0; 3]; 3],
        };
        let radial = Integrated {
            radial_order: 96,
            polar_order: 48,
            matrix: vec![0.0; 4],
            term_matrices: vec![vec![2.0, -0.5, 1.0], vec![-2.0, 0.5, -1.0], vec![0.0; 3]],
        };
        let report = refinement_report(
            Site {
                atom: 7,
                potential: &potential,
            },
            96,
            24,
            &fine,
            &angular,
            &radial,
        );
        assert_eq!(report.angular_change.to_bits(), 0);
        assert_eq!(report.radial_change.to_bits(), 0);
        assert_eq!(report.angular_change_sum.to_bits(), 6.0_f64.to_bits());
        assert_eq!(report.radial_change_sum.to_bits(), 2.0_f64.to_bits());
        assert_eq!(
            report
                .terms
                .iter()
                .map(|t| (t.l, t.term_index))
                .collect::<Vec<_>>(),
            vec![(0, 0), (0, 1), (2, 0)]
        );
        assert_eq!(report.terms[2].angular_change.to_bits(), 0);
    }

    #[test]
    fn unresolved_equal_and_opposite_gaussians_are_refused_despite_zero_net_change() {
        let mol = molecule(&[[0.0; 3], [0.5, -0.3, 0.7]]);
        let basis = basis(&mol, &[(0, 0, false), (1, 0, false)]);
        let potential = model(vec![
            ProjectorChannel::new(
                0,
                vec![
                    GaussianTerm::new(2, 0.6, 1e6).unwrap(),
                    GaussianTerm::new(2, 0.6, -1e6).unwrap(),
                ],
            )
            .unwrap(),
        ]);
        let ctx = Ctx::new().with_memory_limit(10 << 20);
        let error = terms(
            &ctx,
            &mol,
            &basis,
            &[Site {
                atom: 0,
                potential: &potential,
            }],
            Settings {
                tolerance: 1e-13,
                max_rounds: 1,
            },
        )
        .unwrap_err();
        assert_eq!(error.code(), "NUMERIC");
        let message = error.to_string();
        assert!(
            message.contains("net angular=0e0, net radial=0e0"),
            "{message}"
        );
        assert!(message.contains("termwise radial="), "{message}");
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn resolved_cancellation_keeps_local_values_but_reports_each_term() {
        let mol = molecule(&[[0.0; 3], [0.5, -0.3, 0.7]]);
        let basis = basis(&mol, &[(0, 0, false), (1, 0, false)]);
        let potential = model(vec![
            ProjectorChannel::new(
                0,
                vec![
                    GaussianTerm::new(2, 0.6, 0.7).unwrap(),
                    GaussianTerm::new(2, 0.6, -0.7).unwrap(),
                    GaussianTerm::new(-2, 0.6, 0.0).unwrap(),
                ],
            )
            .unwrap(),
        ]);
        let got = run(&mol, &basis, &potential);
        let local = ecp::local_terms(&Ctx::new(), &mol, &basis, &[]).unwrap();
        for mu in 0..2 {
            for nu in 0..2 {
                assert_eq!(
                    got.hamiltonian.attraction.get(mu, nu).to_bits(),
                    local.attraction.get(mu, nu).to_bits()
                );
            }
        }
        let report = &got.refinement[0];
        assert_eq!(report.terms.len(), 3);
        assert_eq!(report.angular_change.to_bits(), 0);
        assert_eq!(report.radial_change.to_bits(), 0);
        assert!(report.radial_change_sum > 0.0);
        assert!(report.radial_change_sum <= Settings::default().tolerance);
        assert!(report.angular_change_sum <= Settings::default().tolerance);
        assert_eq!(report.terms[2].radial_change.to_bits(), 0);
    }

    #[test]
    fn near_cancellation_with_distinct_exponents_cannot_pass_the_old_net_only_gate() {
        let distance = 4.0 / 0.8_f64.sqrt();
        let mol = molecule(&[[0.0; 3], [distance, 0.0, 0.0]]);
        let basis = basis(&mol, &[(0, 0, false), (1, 0, false)]);
        let potential = model(vec![
            ProjectorChannel::new(
                2,
                vec![
                    GaussianTerm::new(2, 0.6, 1e4).unwrap(),
                    GaussianTerm::new(2, 0.600_000_001, -1e4).unwrap(),
                ],
            )
            .unwrap(),
        ]);
        let site = Site {
            atom: 0,
            potential: &potential,
        };
        let scale = reference_scale(&mol, &basis, site).unwrap();
        let shells = prepare(&basis);
        let offsets = [[0.0; 3], [-distance, 0.0, 0.0]];
        let ctx = Ctx::new();
        let fine = integrate(&ctx, &shells, &offsets, &potential, scale, (96, 24)).unwrap();
        let angular = integrate(&ctx, &shells, &offsets, &potential, scale, (96, 12)).unwrap();
        let radial = integrate(&ctx, &shells, &offsets, &potential, scale, (48, 24)).unwrap();
        let report = refinement_report(site, 96, 24, &fine, &angular, &radial);
        let threshold = 1e-8;
        assert!(
            report.angular_change < threshold && report.radial_change < threshold,
            "{report:?}"
        );
        assert!(
            report.angular_change_sum > threshold || report.radial_change_sum > threshold,
            "{report:?}"
        );
        // Distinct exponents: the true operator is small, not identically zero.
        assert!(fine.matrix.iter().any(|v| v.abs() > 1e-12));
        assert_eq!(
            terms(
                &ctx,
                &mol,
                &basis,
                &[site],
                Settings {
                    tolerance: threshold,
                    max_rounds: 1
                }
            )
            .unwrap_err()
            .code(),
            "NUMERIC"
        );
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn individual_term_triangles_match_exact_atomic_projectors() {
        use crate::backend::native::mcmurchie_davidson as md;
        let mol = molecule(&[[0.0; 3]]);
        let potential = model(
            (0..=2)
                .map(|l| {
                    ProjectorChannel::new(
                        l,
                        [-2, -1, 0, 2]
                            .iter()
                            .map(|&p| GaussianTerm::new(p, 0.6, 0.2 + f64::from(p)).unwrap())
                            .collect(),
                    )
                    .unwrap()
                })
                .collect(),
        );
        for pure in [false, true] {
            let basis = basis(&mol, &[(0, 0, pure), (0, 1, pure), (0, 2, pure)]);
            let shells = prepare(&basis);
            let got = integrate(
                &Ctx::new(),
                &shells,
                &[[0.0; 3]; 3],
                &potential,
                1.5,
                (96, 24),
            )
            .unwrap();
            let mut index = 0;
            for channel in potential.channels() {
                for term in channel.corrections() {
                    for (i, si) in shells.iter().enumerate() {
                        for sj in &shells[..=i] {
                            let reference = md::one_center_projector(
                                si.shell,
                                sj.shell,
                                channel.l(),
                                term.power(),
                                term.exponent(),
                                term.coefficient(),
                            );
                            for mu in 0..si.shell.size() {
                                for nu in 0..sj.shell.size() {
                                    let (row, col) = (si.offset + mu, sj.offset + nu);
                                    if col > row {
                                        continue;
                                    }
                                    assert!(
                                        (got.term_matrices[index][triangle(row, col)]
                                            - reference[mu * sj.shell.size() + nu])
                                            .abs()
                                            < 2e-11
                                    );
                                }
                            }
                        }
                    }
                    index += 1;
                }
            }
            assert_eq!(index, 12);
        }
    }

    #[test]
    fn term_sampling_refuses_nonfinite_values_and_checks_cancellation() {
        let potential = model(vec![channel(0, 0, 1.0)]);
        let ctx = Ctx::new();
        let error = separate_terms(
            &ctx,
            &potential,
            &[f64::INFINITY, 0.0, 0.0],
            &[(1.0, 1.0)],
            1,
        )
        .unwrap_err();
        assert_eq!(error.code(), "NUMERIC");
        ctx.cancel_token().cancel();
        assert_eq!(
            separate_terms(&ctx, &potential, &[1.0, 0.0, 0.0], &[(1.0, 1.0)], 1)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
    }

    #[test]
    fn maximal_public_workspace_layout_fits_existing_admission() {
        let (nbf, radial, polar, term_count) = (32, 256, 48, 48);
        let pairs = nbf * (nbf + 1) / 2;
        let angular = 2 * polar * polar;
        // Live f64 arrays: total integrands + three channel grids; AO samples;
        // weighted harmonics; three retained term results; matrix/projection
        // scratch. Extra 1 MiB covers small vectors, prepared shells, allocator
        // capacity and the output retained from analytic local assembly.
        let floats = 4 * pairs * radial
            + nbf * angular
            + 9 * angular
            + 3 * term_count * pairs
            + 4 * nbf * nbf
            + nbf * 9
            + 8 * radial;
        let bytes = floats * size_of::<f64>() + angular * size_of::<AngularPoint>() + (1 << 20);
        assert!(u64::try_from(bytes).unwrap() < REFERENCE_WORKSPACE_BYTES);
        // Projecting reports does not copy the retained Dual arrays. The
        // doubled scalar storage plus 2 MiB slack covers the directional path.
        let dual_bytes =
            floats * size_of::<Dual>() + angular * size_of::<AngularPoint>() + (2 << 20);
        assert!(u64::try_from(dual_bytes).unwrap() < DIRECTIONAL_WORKSPACE_BYTES);
    }

    fn molecule(points: &[[f64; 3]]) -> Molecule {
        Molecule::new(
            points
                .iter()
                .map(|p| Atom::new("He", Point::bohr(p[0], p[1], p[2])).unwrap())
                .collect(),
            0,
            1,
        )
        .unwrap()
    }

    fn basis(mol: &Molecule, entries: &[(usize, u32, bool)]) -> BasisSet {
        BasisSet {
            name: "synthetic-semilocal-reference".into(),
            shells: entries
                .iter()
                .map(|&(atom, l, pure)| {
                    let mut shell = Shell::new(
                        l,
                        vec![0.8, 0.4],
                        &[0.7, 0.3],
                        mol.atoms[atom].position,
                        atom,
                    )
                    .unwrap();
                    shell.pure = pure;
                    shell
                })
                .collect(),
        }
    }

    fn model(channels: Vec<ProjectorChannel>) -> SemilocalEcp {
        SemilocalEcp::new(LocalEcp::new(2, 0, vec![]).unwrap(), channels).unwrap()
    }

    fn channel(l: u32, power: i32, coefficient: f64) -> ProjectorChannel {
        ProjectorChannel::new(l, vec![GaussianTerm::new(power, 0.6, coefficient).unwrap()]).unwrap()
    }

    fn run(mol: &Molecule, basis: &BasisSet, model: &SemilocalEcp) -> Terms {
        terms(
            &Ctx::new(),
            mol,
            basis,
            &[Site {
                atom: 0,
                potential: model,
            }],
            Settings::default(),
        )
        .unwrap()
    }

    #[test]
    fn multiscale_radial_nodes_preserve_budget_measure_and_legacy_bits() {
        for order in [48, 72, 96, 112, 128, 144, 192, 240, 256] {
            assert_eq!(
                radial_nodes(order, 16.0),
                gauss_legendre_on(order, 0.0, 1.0)
            );
        }
        for order in [112, 128, 240, 256] {
            for spread in [
                16.0001,
                f64::from_bits(16.0_f64.to_bits() + 1),
                64.0,
                f64::from_bits(64.0_f64.to_bits() - 1),
                f64::from_bits(64.0_f64.to_bits() + 1),
                255.0,
                f64::from_bits(256.0_f64.to_bits() - 1),
                f64::from_bits(256.0_f64.to_bits() + 1),
                f64::from_bits(1024.0_f64.to_bits() - 1),
                f64::from_bits(1024.0_f64.to_bits() + 1),
                4096.0,
            ] {
                let (x, w) = radial_nodes(order, spread);
                assert_eq!(x.len(), order);
                assert_eq!(w.len(), order);
                assert!(x.windows(2).all(|p| p[0] < p[1]));
                assert!(x.iter().all(|&t| t > 0.0 && t < 1.0));
                assert!(w.iter().all(|&v| v > 0.0));
                for power in 0..=5 {
                    let values: Vec<_> = x.iter().zip(&w).map(|(t, w)| w * t.powi(power)).collect();
                    // Finite panels integrate in r, so t-polynomials are
                    // rational integrands, not exactly integrated polynomials.
                    let tolerance = 2e-14;
                    assert!((sum(&values) - 1.0 / f64::from(power + 1)).abs() < tolerance);
                }
            }
        }
    }

    fn multiscale_basis(mol: &Molecule, l: u32, spread: f64, pure: bool) -> BasisSet {
        BasisSet {
            name: "native multiscale fixture".into(),
            shells: mol
                .atoms
                .iter()
                .enumerate()
                .map(|(atom, a)| {
                    let mut s =
                        Shell::new(l, vec![16.0, 16.0 / spread], &[0.7, 0.3], a.position, atom)
                            .unwrap();
                    s.pure = pure;
                    s
                })
                .collect(),
        }
    }

    #[test]
    fn multiscale_one_center_matches_analytic_channels() {
        let mol = molecule(&[[0.0; 3]]);
        for (l, pure, spread) in [
            (0, false, 64.0),
            (1, false, 256.0),
            (2, false, 4096.0),
            (2, true, 4096.0),
        ] {
            let basis = multiscale_basis(&mol, l, spread, pure);
            let potential = model(
                (0..=2)
                    .map(|channel_l| {
                        ProjectorChannel::new(
                            channel_l,
                            [-2, -1, 0, 2]
                                .into_iter()
                                .map(|power| {
                                    GaussianTerm::new(
                                        power,
                                        16.0 / spread,
                                        (f64::from(power) + 0.3) * (f64::from(channel_l) + 0.2),
                                    )
                                    .unwrap()
                                })
                                .collect(),
                        )
                        .unwrap()
                    })
                    .collect(),
            );
            let got = run(&mol, &basis, &potential);
            let want = ecp::one_center_terms(&Ctx::new(), &mol, &basis, &potential).unwrap();
            for mu in 0..basis.n_functions() {
                for nu in 0..basis.n_functions() {
                    let error = (got.hamiltonian.attraction.get(mu, nu)
                        - want.attraction.get(mu, nu))
                    .abs();
                    assert!(
                        error < 2e-10,
                        "l={l} pure={pure} spread={spread} error={error:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn multiscale_displaced_values_and_derivatives_match_analytic_local_blocks() {
        let mol = molecule(&[[0.0; 3], [0.15, -0.1, 0.2]]);
        let basis = multiscale_basis(&mol, 1, 4096.0, false);
        let corrections = vec![
            GaussianTerm::new(-1, 0.125, 0.3).unwrap(),
            GaussianTerm::new(2, 2.0, -0.2).unwrap(),
        ];
        let potential = model(
            (0..=2)
                .map(|l| ProjectorChannel::new(l, corrections.clone()).unwrap())
                .collect(),
        );
        let local = LocalEcp::new(2, 0, corrections).unwrap();
        let sites = [Site {
            atom: 0,
            potential: &potential,
        }];
        // Keep the bra on the projector. Channel completeness then reduces
        // these value/derivative blocks to the independent analytic local path.
        let direction = [[0.1, 0.2, -0.1], [0.3, -0.2, 0.4]];
        let ctx = Ctx::new().with_memory_limit(32 << 20);
        let got = directional_terms_on_finest_mesh(
            &ctx,
            &mol,
            &basis,
            &sites,
            &direction,
            DirectionalSettings::default(),
        )
        .unwrap();
        let want = ecp::local_directional_terms(
            &ctx,
            &mol,
            &basis,
            &[ecp::Site {
                atom: 0,
                potential: &local,
            }],
            &direction,
        )
        .unwrap();
        for mu in 0..3 {
            for nu in 0..6 {
                assert!(
                    (got.hamiltonian.hamiltonian.attraction.get(mu, nu)
                        - want.hamiltonian.attraction.get(mu, nu))
                    .abs()
                        < 2e-10
                );
                assert!(
                    (got.hamiltonian.attraction_derivative.get(mu, nu)
                        - want.attraction_derivative.get(mu, nu))
                    .abs()
                        < 2e-9
                );
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn multiscale_displaced_s_projection_matches_closed_form_and_finite_difference() {
        let mol = molecule(&[[0.0; 3], [0.15, -0.1, 0.2], [-0.2, 0.1, 0.05]]);
        let mut basis = multiscale_basis(&mol, 0, 4096.0, false);
        basis.shells.remove(0);
        let potential = model(vec![channel(0, 0, -0.7)]);
        let sites = [Site {
            atom: 0,
            potential: &potential,
        }];
        let ctx = Ctx::new();
        let got = run(&mol, &basis, &potential);
        let local = ecp::local_terms(&ctx, &mol, &basis, &[]).unwrap();
        for mu in 0..2 {
            for nu in 0..2 {
                let a = &basis.shells[mu];
                let b = &basis.shells[nu];
                let da = a.center.distance(&mol.atoms[0].position);
                let db = b.center.distance(&mol.atoms[0].position);
                let mut contributions = Vec::new();
                for (&alpha, &ca) in a.exponents.iter().zip(&a.coefficients) {
                    for (&beta, &cb) in b.exponents.iter().zip(&b.coefficients) {
                        let q = alpha + beta + 0.6;
                        let ka = 2.0 * alpha * da;
                        let kb = 2.0 * beta * db;
                        // Same closed form as the narrow-domain oracle, using
                        // expm1 to avoid cancellation for diffuse primitives.
                        contributions.push(
                            -0.7 * ca * cb * PI * PI.sqrt() / q.sqrt()
                                * (-alpha * da * da - beta * db * db
                                    + (ka - kb).powi(2) / (4.0 * q))
                                    .exp()
                                * (ka * kb / q).exp_m1()
                                / (ka * kb),
                        );
                    }
                }
                let actual = got.hamiltonian.attraction.get(mu, nu) - local.attraction.get(mu, nu);
                assert!((actual - sum(&contributions)).abs() < 2e-10);
            }
        }
        let direction = [[0.1, 0.2, -0.1], [-0.2, 0.3, 0.1], [0.3, -0.2, 0.2]];
        let derivative = directional_terms_on_finest_mesh(
            &ctx,
            &mol,
            &basis,
            &sites,
            &direction,
            DirectionalSettings::default(),
        )
        .unwrap();
        let step = 1e-5;
        let (mp, bp) = move_geometry(&mol, &basis, &direction, step);
        let (mm, bm) = move_geometry(&mol, &basis, &direction, -step);
        let plus = run(&mp, &bp, &potential);
        let minus = run(&mm, &bm, &potential);
        for mu in 0..2 {
            for nu in 0..2 {
                let fd = (plus.hamiltonian.attraction.get(mu, nu)
                    - minus.hamiltonian.attraction.get(mu, nu))
                    / (2.0 * step);
                assert!(
                    (derivative.hamiltonian.attraction_derivative.get(mu, nu) - fd).abs() < 2e-8
                );
            }
        }
    }

    #[test]
    fn multiscale_domain_refinement_memory_and_determinism_guards() {
        let mol = molecule(&[[0.0; 3]]);
        let basis = multiscale_basis(&mol, 0, 4096.0, false);
        let potential = model(vec![channel(0, 0, 0.3)]);
        let sites = [Site {
            atom: 0,
            potential: &potential,
        }];
        let mut bits = None;
        for threads in [1, 3] {
            let got = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| run(&mol, &basis, &potential));
            let current = got.hamiltonian.attraction.get(0, 0).to_bits();
            if let Some(expected) = bits {
                assert_eq!(current, expected);
            }
            bits = Some(current);
        }
        let outside = multiscale_basis(&mol, 0, 4096.01, false);
        assert_eq!(
            terms(&Ctx::new(), &mol, &outside, &sites, Settings::default())
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        let limited = Ctx::new().with_memory_limit(1);
        assert_eq!(
            terms(&limited, &mol, &basis, &sites, Settings::default())
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(limited.memory().used(), 0);
        let cancelled = Ctx::new();
        cancelled.cancel_token().cancel();
        assert_eq!(
            terms(&cancelled, &mol, &basis, &sites, Settings::default())
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        let hard = model(vec![channel(0, 2, 1e6)]);
        assert_eq!(
            terms(
                &Ctx::new(),
                &mol,
                &basis,
                &[Site {
                    atom: 0,
                    potential: &hard
                }],
                Settings {
                    tolerance: 1e-13,
                    max_rounds: 1
                }
            )
            .unwrap_err()
            .code(),
            "NUMERIC"
        );
    }

    #[test]
    fn distant_spd_blocks_match_native_analytic_local_potentials() {
        let mol = molecule(&[[0.0; 3], [4.8, 0.0, 6.4]]);
        for pure in [false, true] {
            let basis = distant_basis(
                &mol,
                &[
                    (0, 0, pure),
                    (0, 1, pure),
                    (0, 2, pure),
                    (1, 0, pure),
                    (1, 1, pure),
                    (1, 2, pure),
                ],
            );
            let corrections: Vec<_> = [-2, -1, 0, 2]
                .into_iter()
                .map(|p| GaussianTerm::new(p, 0.0625, 0.1 * f64::from(p + 3)).unwrap())
                .collect();
            let potential = model(
                (0..=2)
                    .map(|l| ProjectorChannel::new(l, corrections.clone()).unwrap())
                    .collect(),
            );
            let got = run(&mol, &basis, &potential);
            let local = LocalEcp::new(2, 0, corrections).unwrap();
            let want = ecp::local_terms(
                &Ctx::new(),
                &mol,
                &basis,
                &[ecp::Site {
                    atom: 0,
                    potential: &local,
                }],
            )
            .unwrap();
            let on_center = if pure { 9 } else { 10 };
            for mu in 0..on_center {
                for nu in 0..basis.n_functions() {
                    let error = (got.hamiltonian.attraction.get(mu, nu)
                        - want.attraction.get(mu, nu))
                    .abs();
                    assert!(error < 2e-10, "pure={pure} ({mu},{nu}) error={error:e}");
                }
            }
            let r = &got.refinement[0];
            assert_eq!((r.radial_order, r.radial_comparison_order), (192, 144));
            assert_eq!((r.polar_order, r.polar_comparison_order), (48, 42));
        }
    }

    fn distant_basis(mol: &Molecule, entries: &[(usize, u32, bool)]) -> BasisSet {
        BasisSet {
            name: "native distant-centre fixture".into(),
            shells: entries
                .iter()
                .map(|&(atom, l, pure)| {
                    let mut s = Shell::new(
                        l,
                        vec![1.0, 0.5],
                        &[0.7, 0.3],
                        mol.atoms[atom].position,
                        atom,
                    )
                    .unwrap();
                    s.pure = pure;
                    s
                })
                .collect(),
        }
    }

    #[test]
    fn distant_p_derivatives_match_native_analytic_local_blocks() {
        let mol = molecule(&[[0.0; 3], [4.5, 0.0, 6.0]]);
        let basis = distant_basis(&mol, &[(0, 1, false), (1, 1, false)]);
        let corrections = vec![
            GaussianTerm::new(-1, 0.0625, 0.3).unwrap(),
            GaussianTerm::new(2, 0.1, -0.2).unwrap(),
        ];
        let potential = model(
            (0..=2)
                .map(|l| ProjectorChannel::new(l, corrections.clone()).unwrap())
                .collect(),
        );
        let local = LocalEcp::new(2, 0, corrections).unwrap();
        let direction = [[0.1, -0.2, 0.3], [-0.2, 0.3, 0.1]];
        let ctx = Ctx::new().with_memory_limit(32 << 20);
        let got = directional_terms_on_finest_mesh(
            &ctx,
            &mol,
            &basis,
            &[Site {
                atom: 0,
                potential: &potential,
            }],
            &direction,
            DirectionalSettings::default(),
        )
        .unwrap();
        let want = ecp::local_directional_terms(
            &ctx,
            &mol,
            &basis,
            &[ecp::Site {
                atom: 0,
                potential: &local,
            }],
            &direction,
        )
        .unwrap();
        for mu in 0..3 {
            for nu in 0..6 {
                assert!(
                    (got.hamiltonian.hamiltonian.attraction.get(mu, nu)
                        - want.hamiltonian.attraction.get(mu, nu))
                    .abs()
                        < 2e-10
                );
                assert!(
                    (got.hamiltonian.attraction_derivative.get(mu, nu)
                        - want.attraction_derivative.get(mu, nu))
                    .abs()
                        < 2e-9
                );
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn distant_s_projection_matches_closed_form_on_axes_and_rotation() {
        for point in [
            [8.0, 0.0, 0.0],
            [0.0, 8.0, 0.0],
            [0.0, 0.0, 8.0],
            [4.8, 0.0, 6.4],
        ] {
            let mol = molecule(&[[0.0; 3], point]);
            let basis = distant_basis(&mol, &[(1, 0, false)]);
            let potential = model(vec![
                ProjectorChannel::new(0, vec![GaussianTerm::new(0, 0.0625, 0.5).unwrap()]).unwrap(),
            ]);
            let got = run(&mol, &basis, &potential);
            let local = ecp::local_terms(&Ctx::new(), &mol, &basis, &[]).unwrap();
            let shell = &basis.shells[0];
            let distance = shell.center.distance(&mol.atoms[0].position);
            let mut contributions = Vec::new();
            for (&a, &ca) in shell.exponents.iter().zip(&shell.coefficients) {
                for (&b, &cb) in shell.exponents.iter().zip(&shell.coefficients) {
                    let q = a + b + 0.0625;
                    let ka = 2.0 * a * distance;
                    let kb = 2.0 * b * distance;
                    contributions.push(
                        0.5 * ca * cb * PI * PI.sqrt() / q.sqrt()
                            * (-(a + b) * distance * distance + (ka - kb).powi(2) / (4.0 * q))
                                .exp()
                            * (ka * kb / q).exp_m1()
                            / (ka * kb),
                    );
                }
            }
            let actual = got.hamiltonian.attraction.get(0, 0) - local.attraction.get(0, 0);
            assert!(
                (actual - sum(&contributions)).abs() < 2e-10,
                "point={point:?}"
            );
            assert!(
                actual > 1e-6,
                "test must resolve a non-negligible correction"
            );
        }
    }

    #[test]
    fn distant_domain_boundaries_and_comparison_orders_are_explicit() {
        let potential = model(vec![
            ProjectorChannel::new(0, vec![GaussianTerm::new(0, 0.0625, 0.5).unwrap()]).unwrap(),
        ]);
        for distance in [4.0, f64::from_bits(4.0_f64.to_bits() + 1), 8.0] {
            let mol = molecule(&[[0.0; 3], [distance, 0.0, 0.0]]);
            let basis = distant_basis(&mol, &[(1, 0, false)]);
            let r = run(&mol, &basis, &potential).refinement.remove(0);
            let (radial, polar) = if distance > 4.0 {
                (
                    r.radial_order - r.radial_order / 4,
                    r.polar_order - r.polar_order / 8,
                )
            } else {
                (r.radial_order / 2, r.polar_order / 2)
            };
            assert_eq!(r.radial_comparison_order, radial);
            assert_eq!(r.polar_comparison_order, polar);
        }
        for (distance, spread) in [
            (f64::from_bits(8.0_f64.to_bits() + 1), 16.0),
            (f64::from_bits(8.0_f64.to_bits() + 1), 4096.0),
        ] {
            let mol = molecule(&[[0.0; 3], [distance, 0.0, 0.0]]);
            let mut basis = distant_basis(&mol, &[(1, 0, false)]);
            basis.shells[0] = Shell::new(
                0,
                vec![1.0, 1.0 / spread],
                &[0.7, 0.3],
                mol.atoms[1].position,
                1,
            )
            .unwrap();
            assert_eq!(
                terms(
                    &Ctx::new(),
                    &mol,
                    &basis,
                    &[Site {
                        atom: 0,
                        potential: &potential
                    }],
                    Settings::default()
                )
                .unwrap_err()
                .code(),
                "INVALID_INPUT"
            );
        }
    }

    #[test]
    fn distant_fixed_mesh_is_seed_independent_and_smooth_across_comparison_boundary() {
        let potential = model(vec![
            ProjectorChannel::new(0, vec![GaussianTerm::new(0, 0.0625, 0.5).unwrap()]).unwrap(),
        ]);
        let direction = [[0.0; 3], [1.0, 0.0, 0.0]];
        let ctx = Ctx::new().with_memory_limit(32 << 20);
        let eval = |distance: f64, seed: &[[f64; 3]]| {
            let mol = molecule(&[[0.0; 3], [distance, 0.0, 0.0]]);
            let basis = distant_basis(&mol, &[(1, 0, false)]);
            directional_terms_on_finest_mesh(
                &ctx,
                &mol,
                &basis,
                &[Site {
                    atom: 0,
                    potential: &potential,
                }],
                seed,
                DirectionalSettings::default(),
            )
            .unwrap()
        };
        let step = 1e-5;
        for distance in [4.0, 7.5] {
            let got = eval(distance, &direction);
            let zero = eval(distance, &[[0.0; 3]; 2]);
            assert_eq!(
                got.hamiltonian.hamiltonian.attraction.get(0, 0).to_bits(),
                zero.hamiltonian.hamiltonian.attraction.get(0, 0).to_bits()
            );
            let plus = eval(distance + step, &[[0.0; 3]; 2]);
            let minus = eval(distance - step, &[[0.0; 3]; 2]);
            let fd = (plus.hamiltonian.hamiltonian.attraction.get(0, 0)
                - minus.hamiltonian.hamiltonian.attraction.get(0, 0))
                / (2.0 * step);
            assert!((got.hamiltonian.attraction_derivative.get(0, 0) - fd).abs() < 2e-8);
        }
        let translation = eval(7.5, &[[0.2, -0.1, 0.3]; 2]);
        // The analytic local part differentiates weighted Gaussian centres;
        // common translation cancels to rounding, not necessarily bitwise zero.
        assert!(
            translation
                .hamiltonian
                .attraction_derivative
                .get(0, 0)
                .abs()
                < 2e-13
        );
        assert!(translation.hamiltonian.nuclear_repulsion_derivative.abs() < 2e-13);
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn distant_refinement_resource_and_thread_guards() {
        let mol = molecule(&[[0.0; 3], [8.0, 0.0, 0.0]]);
        let basis = distant_basis(&mol, &[(1, 0, false)]);
        let potential = model(vec![
            ProjectorChannel::new(0, vec![GaussianTerm::new(2, 0.0625, 0.5).unwrap()]).unwrap(),
        ]);
        let sites = [Site {
            atom: 0,
            potential: &potential,
        }];
        let mut bits = None;
        for threads in [1, 3] {
            let got = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| run(&mol, &basis, &potential));
            let current = got.hamiltonian.attraction.get(0, 0).to_bits();
            if let Some(expected) = bits {
                assert_eq!(current, expected);
            }
            bits = Some(current);
        }
        let limited = Ctx::new().with_memory_limit(1);
        assert_eq!(
            terms(&limited, &mol, &basis, &sites, Settings::default())
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(limited.memory().used(), 0);
        let cancelled = Ctx::new();
        cancelled.cancel_token().cancel();
        assert_eq!(
            terms(&cancelled, &mol, &basis, &sites, Settings::default())
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        let hard = model(vec![
            ProjectorChannel::new(0, vec![GaussianTerm::new(2, 0.0625, 1e6).unwrap()]).unwrap(),
        ]);
        assert_eq!(
            terms(
                &Ctx::new(),
                &mol,
                &basis,
                &[Site {
                    atom: 0,
                    potential: &hard
                }],
                Settings {
                    tolerance: 1e-13,
                    max_rounds: 1
                }
            )
            .unwrap_err()
            .code(),
            "NUMERIC"
        );
    }

    #[test]
    fn combined_spd_blocks_match_analytic_local_at_both_domain_limits() {
        let mol = molecule(&[[0.0; 3], [1.2, 0.0, 1.6]]);
        for (spread, pure) in [
            (f64::from_bits(16.0_f64.to_bits() + 1), false),
            (f64::from_bits(64.0_f64.to_bits() - 1), false),
            (64.0, false),
            (f64::from_bits(256.0_f64.to_bits() - 1), false),
            (256.0, false),
            (f64::from_bits(1024.0_f64.to_bits() - 1), false),
            (4096.0, false),
            (4096.0, true),
        ] {
            let mut basis = multiscale_basis(&mol, 0, spread, pure);
            for l in [1, 2] {
                basis
                    .shells
                    .extend(multiscale_basis(&mol, l, spread, pure).shells);
            }
            let corrections: Vec<_> = [-2, -1, 0, 2]
                .into_iter()
                .map(|power| {
                    GaussianTerm::new(power, 16.0 / spread, 0.1 * f64::from(power + 3)).unwrap()
                })
                .collect();
            let potential = model(
                (0..=2)
                    .map(|l| ProjectorChannel::new(l, corrections.clone()).unwrap())
                    .collect(),
            );
            let got = terms(
                &Ctx::new(),
                &mol,
                &basis,
                &[Site {
                    atom: 0,
                    potential: &potential,
                }],
                Settings::default(),
            )
            .unwrap_or_else(|error| panic!("spread={spread} pure={pure}: {error:?}"));
            let local = LocalEcp::new(2, 0, corrections).unwrap();
            let want = ecp::local_terms(
                &Ctx::new(),
                &mol,
                &basis,
                &[ecp::Site {
                    atom: 0,
                    potential: &local,
                }],
            )
            .unwrap();
            let mut offset = 0;
            for shell in &basis.shells {
                if shell.atom == 0 {
                    for mu in offset..offset + shell.size() {
                        for nu in 0..basis.n_functions() {
                            let error = (got.hamiltonian.attraction.get(mu, nu)
                                - want.attraction.get(mu, nu))
                            .abs();
                            assert!(
                                error < 2e-10,
                                "spread={spread} pure={pure} ({mu},{nu}) error={error:e}"
                            );
                        }
                    }
                }
                offset += shell.size();
            }
            let report = &got.refinement[0];
            assert_eq!(
                (report.radial_order, report.radial_comparison_order),
                (256, 240)
            );
            assert_eq!(
                (report.polar_order, report.polar_comparison_order),
                (48, 45)
            );
        }
    }

    #[test]
    fn combined_p_derivatives_match_analytic_local_blocks() {
        let mol = molecule(&[[0.0; 3], [1.125, 0.0, 1.5]]);
        let basis = multiscale_basis(&mol, 1, 4096.0, false);
        let corrections: Vec<_> = [-2, -1, 0, 2]
            .into_iter()
            .map(|power| GaussianTerm::new(power, 0.125, 0.1 * f64::from(power + 3)).unwrap())
            .collect();
        let potential = model(
            (0..=2)
                .map(|l| ProjectorChannel::new(l, corrections.clone()).unwrap())
                .collect(),
        );
        let local = LocalEcp::new(2, 0, corrections).unwrap();
        let direction = [[0.1, -0.2, 0.3], [-0.2, 0.3, 0.1]];
        let ctx = Ctx::new().with_memory_limit(32 << 20);
        let got = directional_terms_on_finest_mesh(
            &ctx,
            &mol,
            &basis,
            &[Site {
                atom: 0,
                potential: &potential,
            }],
            &direction,
            DirectionalSettings::default(),
        )
        .unwrap();
        let want = ecp::local_directional_terms(
            &ctx,
            &mol,
            &basis,
            &[ecp::Site {
                atom: 0,
                potential: &local,
            }],
            &direction,
        )
        .unwrap();
        for mu in 0..3 {
            for nu in 0..6 {
                assert!(
                    (got.hamiltonian.hamiltonian.attraction.get(mu, nu)
                        - want.hamiltonian.attraction.get(mu, nu))
                    .abs()
                        < 2e-10
                );
                assert!(
                    (got.hamiltonian.attraction_derivative.get(mu, nu)
                        - want.attraction_derivative.get(mu, nu))
                    .abs()
                        < 2e-9
                );
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }

    // Independent analytic l=0 projection for two displaced contracted s AOs.
    // expm1 retains the diffuse-primitive difference without subtracting two
    // nearly equal exponentials. All distances in these fixtures are nonzero.
    fn combined_s_oracle(a: &Shell, b: &Shell, center: Point) -> f64 {
        let da = a.center.distance(&center);
        let db = b.center.distance(&center);
        let mut contributions = Vec::new();
        for (&alpha, &ca) in a.exponents.iter().zip(&a.coefficients) {
            for (&beta, &cb) in b.exponents.iter().zip(&b.coefficients) {
                let q = alpha + beta + 0.0625;
                let ka = 2.0 * alpha * da;
                let kb = 2.0 * beta * db;
                contributions.push(
                    0.5 * ca * cb * PI * PI.sqrt() / q.sqrt()
                        * (-alpha * da * da - beta * db * db + (ka - kb).powi(2) / (4.0 * q)).exp()
                        * (ka * kb / q).exp_m1()
                        / (ka * kb),
                );
            }
        }
        sum(&contributions)
    }

    #[test]
    fn combined_displaced_projections_match_closed_form_and_its_derivative() {
        let potential = model(vec![
            ProjectorChannel::new(0, vec![GaussianTerm::new(0, 0.0625, 0.5).unwrap()]).unwrap(),
        ]);
        let direction = [[0.1, -0.2, 0.3], [-0.2, 0.3, 0.1], [0.3, 0.1, -0.2]];
        for (spread, point) in [
            (256.0, [2.0, 0.0, 0.0]),
            (4096.0, [0.0, 2.0, 0.0]),
            (4096.0, [0.0, 0.0, 2.0]),
            (4096.0, [1.2, 0.0, 1.6]),
        ] {
            let mol = molecule(&[[0.0; 3], point, [-1.125, 0.0, 1.5]]);
            let mut basis = multiscale_basis(&mol, 0, spread, false);
            basis.shells.remove(0);
            let ctx = Ctx::new();
            let got = directional_terms_on_finest_mesh(
                &ctx,
                &mol,
                &basis,
                &[Site {
                    atom: 0,
                    potential: &potential,
                }],
                &direction,
                DirectionalSettings::default(),
            )
            .unwrap();
            let local = ecp::local_directional_terms(&ctx, &mol, &basis, &[], &direction).unwrap();
            let step = 1e-5;
            let (mp, bp) = move_geometry(&mol, &basis, &direction, step);
            let (mm, bm) = move_geometry(&mol, &basis, &direction, -step);
            for mu in 0..2 {
                for nu in 0..2 {
                    let want = combined_s_oracle(
                        &basis.shells[mu],
                        &basis.shells[nu],
                        mol.atoms[0].position,
                    );
                    assert!(want.abs() > 1e-6, "non-negligible reference required");
                    let actual = got.hamiltonian.hamiltonian.attraction.get(mu, nu)
                        - local.hamiltonian.attraction.get(mu, nu);
                    assert!(
                        (actual - want).abs() < 2e-10,
                        "spread={spread} point={point:?} error={:e}",
                        actual - want
                    );
                    let fd =
                        (combined_s_oracle(&bp.shells[mu], &bp.shells[nu], mp.atoms[0].position)
                            - combined_s_oracle(
                                &bm.shells[mu],
                                &bm.shells[nu],
                                mm.atoms[0].position,
                            ))
                            / (2.0 * step);
                    let derivative = got.hamiltonian.attraction_derivative.get(mu, nu)
                        - local.attraction_derivative.get(mu, nu);
                    assert!((derivative - fd).abs() < 2e-8);
                }
            }
            assert_eq!(ctx.memory().used(), 0);
        }
    }

    #[test]
    fn combined_domain_resource_refinement_and_thread_guards() {
        let mol = molecule(&[[0.0; 3], [2.0, 0.0, 0.0]]);
        let mut basis = multiscale_basis(&mol, 0, 4096.0, false);
        basis.shells.remove(0);
        let potential = model(vec![channel(0, 0, 0.3)]);
        let sites = [Site {
            atom: 0,
            potential: &potential,
        }];
        // Adjacent-float refusal at each independent boundary, plus exact
        // admission at their intersection. No numerical integration is needed
        // to check the domain predicate itself.
        assert!(reference_scale(&mol, &basis, sites[0]).is_ok());
        let mut outside = basis.clone();
        outside.shells[0].center.x = f64::from_bits(2.0_f64.to_bits() + 1);
        assert_eq!(
            reference_scale(&mol, &outside, sites[0])
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        outside = basis.clone();
        outside.shells[0].exponents[1] = f64::from_bits((16.0_f64 / 4096.0).to_bits() - 1);
        assert_eq!(
            reference_scale(&mol, &outside, sites[0])
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        let mut bits = None;
        for threads in [1, 3] {
            let ctx = Ctx::new().with_memory_limit(32 << 20);
            let got = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| terms(&ctx, &mol, &basis, &sites, Settings::default()).unwrap());
            let current = got.hamiltonian.attraction.get(0, 0).to_bits();
            if let Some(expected) = bits {
                assert_eq!(current, expected);
            }
            bits = Some(current);
            assert_eq!(ctx.memory().used(), 0);
        }
        let limited = Ctx::new().with_memory_limit(1);
        assert_eq!(
            terms(&limited, &mol, &basis, &sites, Settings::default())
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(limited.memory().used(), 0);
        let cancelled = Ctx::new();
        cancelled.cancel_token().cancel();
        assert_eq!(
            terms(&cancelled, &mol, &basis, &sites, Settings::default())
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        let hard = model(vec![channel(0, 2, 1e6)]);
        let ctx = Ctx::new().with_memory_limit(32 << 20);
        assert_eq!(
            terms(
                &ctx,
                &mol,
                &basis,
                &[Site {
                    atom: 0,
                    potential: &hard
                }],
                Settings {
                    tolerance: 1e-13,
                    max_rounds: 1
                }
            )
            .unwrap_err()
            .code(),
            "NUMERIC"
        );
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn combined_fixed_mesh_seed_translation_and_comparison_boundary() {
        let potential = model(vec![channel(0, 0, 0.3)]);
        let ctx = Ctx::new().with_memory_limit(32 << 20);
        let eval = |distance, direction: &[[f64; 3]]| {
            let mol = molecule(&[[0.0; 3], [distance, 0.0, 0.0]]);
            let mut basis = multiscale_basis(&mol, 0, 4096.0, false);
            basis.shells.remove(0);
            directional_terms_on_finest_mesh(
                &ctx,
                &mol,
                &basis,
                &[Site {
                    atom: 0,
                    potential: &potential,
                }],
                direction,
                DirectionalSettings::default(),
            )
            .unwrap()
        };
        let direction = [[0.0; 3], [1.0, 0.0, 0.0]];
        let zero = [[0.0; 3]; 2];
        let step = 1e-5;
        for distance in [1.0, 1.875] {
            // scaled separations four and 7.5
            let got = eval(distance, &direction);
            let unseeded = eval(distance, &zero);
            assert_eq!(
                got.hamiltonian.hamiltonian.attraction.get(0, 0).to_bits(),
                unseeded
                    .hamiltonian
                    .hamiltonian
                    .attraction
                    .get(0, 0)
                    .to_bits()
            );
            let plus = eval(distance + step, &zero);
            let minus = eval(distance - step, &zero);
            let fd = (plus.hamiltonian.hamiltonian.attraction.get(0, 0)
                - minus.hamiltonian.hamiltonian.attraction.get(0, 0))
                / (2.0 * step);
            assert!((got.hamiltonian.attraction_derivative.get(0, 0) - fd).abs() < 2e-8);
            let translation = eval(distance, &[[0.2, -0.1, 0.3]; 2]);
            assert!(
                translation
                    .hamiltonian
                    .attraction_derivative
                    .get(0, 0)
                    .abs()
                    < 2e-13
            );
            assert!(translation.hamiltonian.nuclear_repulsion_derivative.abs() < 2e-13);
        }
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn combined_offsite_pd_blocks_agree_with_independently_denser_mesh() {
        let mol = molecule(&[[0.0; 3], [1.2, 0.0, 1.6]]);
        let spread = f64::from_bits(1024.0_f64.to_bits() - 1);
        let mut basis = multiscale_basis(&mol, 1, spread, false);
        basis.shells.remove(0);
        let mut d = multiscale_basis(&mol, 2, spread, true);
        basis.shells.push(d.shells.remove(1));
        let potential = model(
            (0..=2)
                .map(|l| {
                    ProjectorChannel::new(
                        l,
                        [-2, -1, 0, 2]
                            .into_iter()
                            .map(|power| {
                                GaussianTerm::new(
                                    power,
                                    16.0 / spread,
                                    (f64::from(l) + 0.2) * (f64::from(power) + 0.3),
                                )
                                .unwrap()
                            })
                            .collect(),
                    )
                    .unwrap()
                })
                .collect(),
        );
        let ctx = Ctx::new().with_memory_limit(32 << 20);
        let got = terms(
            &ctx,
            &mol,
            &basis,
            &[Site {
                atom: 0,
                potential: &potential,
            }],
            Settings::default(),
        )
        .unwrap();
        let local = ecp::local_terms(&ctx, &mol, &basis, &[]).unwrap();
        // No on-projector AO makes channel completeness a local identity here.
        // This is a separate high-order convergence check, not an analytic
        // oracle or a certified bound. The analytic s/p/d tests remain separate.
        let scratch = Reservation::new(&ctx, 16 << 20).unwrap();
        let prepared = prepare(&basis);
        let offsets = vec![[-1.2, 0.0, -1.6]; 2];
        let scale = reference_scale(
            &mol,
            &basis,
            Site {
                atom: 0,
                potential: &potential,
            },
        )
        .unwrap();
        let reference = integrate(&ctx, &prepared, &offsets, &potential, scale, (384, 64)).unwrap();
        let n = basis.n_functions();
        for mu in 0..n {
            for nu in 0..n {
                let value = got.hamiltonian.attraction.get(mu, nu) - local.attraction.get(mu, nu);
                assert!((value - reference.matrix[mu * n + nu]).abs() < 2e-10);
            }
        }
        drop(scratch);
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn angular_harmonics_are_orthonormal() {
        let grid = angular_grid(12);
        for i in 0..9 {
            for j in 0..9 {
                let values: Vec<_> = grid
                    .iter()
                    .map(|p| p.weight * p.harmonics[i] * p.harmonics[j])
                    .collect();
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((sum(&values) - want).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn quadrature_recovers_exact_one_center_channels_for_all_powers_and_shell_types() {
        let mol = molecule(&[[0.0; 3]]);
        for pure in [false, true] {
            let basis = basis(&mol, &[(0, 0, pure), (0, 1, pure), (0, 2, pure)]);
            // Distinct signed radial functions prevent a completeness identity
            // from concealing a swap of the angular channels.
            let model = model(
                (0..=2)
                    .map(|l| {
                        ProjectorChannel::new(
                            l,
                            [-2, -1, 0, 2]
                                .iter()
                                .map(|&power| {
                                    GaussianTerm::new(
                                        power,
                                        0.5 + 0.1 * f64::from(l),
                                        (f64::from(power) + 0.3) * (f64::from(l) + 0.2),
                                    )
                                    .unwrap()
                                })
                                .collect(),
                        )
                        .unwrap()
                    })
                    .collect(),
            );
            let got = run(&mol, &basis, &model);
            let want = ecp::one_center_terms(&Ctx::new(), &mol, &basis, &model).unwrap();
            for mu in 0..basis.n_functions() {
                for nu in 0..basis.n_functions() {
                    assert!(
                        (got.hamiltonian.attraction.get(mu, nu) - want.attraction.get(mu, nu))
                            .abs()
                            < 2e-11
                    );
                }
            }
            assert_eq!(got.refinement.len(), 1);
        }
    }

    #[test]
    fn displaced_spd_blocks_match_analytic_local_integrals_when_one_side_is_on_projector() {
        let mol = molecule(&[[0.0; 3], [0.5, -0.3, 0.7]]);
        // Cartesian bra includes the d trace; pure displaced ket exercises
        // different-size transforms. Completeness only holds on these blocks,
        // NOT when both sides are displaced (which generates l > 2 content).
        let basis = basis(
            &mol,
            &[
                (0, 0, false),
                (0, 1, false),
                (0, 2, false),
                (1, 0, true),
                (1, 1, true),
                (1, 2, true),
            ],
        );
        let corrections: Vec<_> = [-2, -1, 0, 2]
            .iter()
            .map(|&p| GaussianTerm::new(p, 0.6, 0.35 + 0.1 * f64::from(p)).unwrap())
            .collect();
        let model = model(
            (0..=2)
                .map(|l| ProjectorChannel::new(l, corrections.clone()).unwrap())
                .collect(),
        );
        let got = run(&mol, &basis, &model);
        let equivalent = LocalEcp::new(2, 0, corrections).unwrap();
        let want = ecp::local_terms(
            &Ctx::new(),
            &mol,
            &basis,
            &[ecp::Site {
                atom: 0,
                potential: &equivalent,
            }],
        )
        .unwrap();
        for mu in 0..10 {
            for nu in 0..basis.n_functions() {
                let error =
                    (got.hamiltonian.attraction.get(mu, nu) - want.attraction.get(mu, nu)).abs();
                assert!(error < 2e-11, "({mu},{nu}) error={error:e}");
            }
        }
    }

    #[test]
    fn two_displaced_s_functions_match_closed_form_s_projection() {
        let mol = molecule(&[[0.0; 3], [0.5, -0.3, 0.7], [-0.4, 0.6, 0.2]]);
        let basis = basis(&mol, &[(1, 0, false), (2, 0, false)]);
        let model = model(vec![channel(0, 0, -0.7)]);
        let got = run(&mol, &basis, &model);
        let local = ecp::local_terms(&Ctx::new(), &mol, &basis, &[]).unwrap();
        for mu in 0..2 {
            for nu in 0..2 {
                let a = &basis.shells[mu];
                let b = &basis.shells[nu];
                let da = a.center.distance(&mol.atoms[0].position);
                let db = b.center.distance(&mol.atoms[0].position);
                let mut contributions = Vec::new();
                for (&alpha, &ca) in a.exponents.iter().zip(&a.coefficients) {
                    for (&beta, &cb) in b.exponents.iter().zip(&b.coefficients) {
                        let q = alpha + beta + 0.6;
                        let ka = 2.0 * alpha * da;
                        let kb = 2.0 * beta * db;
                        // Analytic integral of exp(-q r²) sinh(ka r)sinh(kb r).
                        let radial = PI.sqrt() / (4.0 * q.sqrt() * ka * kb)
                            * (((ka + kb).powi(2) / (4.0 * q)).exp()
                                - ((ka - kb).powi(2) / (4.0 * q)).exp());
                        contributions.push(
                            -0.7 * ca
                                * cb
                                * 4.0
                                * PI
                                * (-alpha * da * da - beta * db * db).exp()
                                * radial,
                        );
                    }
                }
                let actual = got.hamiltonian.attraction.get(mu, nu) - local.attraction.get(mu, nu);
                assert!((actual - sum(&contributions)).abs() < 2e-12);
            }
        }
    }

    #[test]
    fn canonical_sites_threads_translation_and_rotation_preserve_the_operator() {
        let mol = molecule(&[[0.0; 3], [0.5, -0.3, 0.7]]);
        let original = basis(&mol, &[(0, 0, false), (1, 0, false)]);
        let model = model(vec![
            channel(2, -1, 0.4),
            channel(0, 2, -0.2),
            channel(1, -2, 0.3),
        ]);
        let sites = [
            Site {
                atom: 1,
                potential: &model,
            },
            Site {
                atom: 0,
                potential: &model,
            },
        ];
        let ctx = Ctx::new().with_memory_limit(10 << 20);
        let expected = terms(&ctx, &mol, &original, &sites, Settings::default()).unwrap();
        assert_eq!(ctx.memory().used(), 0);
        assert_eq!(
            expected
                .refinement
                .iter()
                .map(|r| r.atom)
                .collect::<Vec<_>>(),
            vec![0, 1]
        );
        for threads in [1, 2, 4] {
            let got = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    terms(
                        &ctx,
                        &mol,
                        &original,
                        &[sites[1], sites[0]],
                        Settings::default(),
                    )
                    .unwrap()
                });
            assert_eq!(got.refinement, expected.refinement);
            for mu in 0..2 {
                for nu in 0..2 {
                    assert_eq!(
                        got.hamiltonian.attraction.get(mu, nu).to_bits(),
                        expected.hamiltonian.attraction.get(mu, nu).to_bits()
                    );
                    assert_eq!(
                        got.hamiltonian.attraction.get(mu, nu).to_bits(),
                        got.hamiltonian.attraction.get(nu, mu).to_bits()
                    );
                }
            }
        }
        // General z-axis rotation plus translation, not just swapping axes.
        let (sin, cos) = 0.37_f64.sin_cos();
        let rotated = molecule(&[
            [1.0, -2.0, 0.5],
            [
                1.0 + 0.5 * cos + 0.3 * sin,
                -2.0 + 0.5 * sin - 0.3 * cos,
                1.2,
            ],
        ]);
        let rotated_basis = basis(&rotated, &[(0, 0, false), (1, 0, false)]);
        let got = terms(&ctx, &rotated, &rotated_basis, &sites, Settings::default()).unwrap();
        for mu in 0..2 {
            for nu in 0..2 {
                assert!(
                    (got.hamiltonian.attraction.get(mu, nu)
                        - expected.hamiltonian.attraction.get(mu, nu))
                    .abs()
                        < 2e-11
                );
            }
        }
    }

    #[test]
    fn empty_channels_keep_local_bits_and_core_bookkeeping() {
        let mol = Molecule::new(
            vec![
                Atom::new("Na", Point::bohr(0.0, 0.0, 0.0)).unwrap(),
                Atom::new("H", Point::bohr(1.0, 0.0, 0.0)).unwrap(),
            ],
            0,
            1,
        )
        .unwrap();
        let basis = basis(&mol, &[(0, 0, false), (1, 0, false)]);
        let local = LocalEcp::new(11, 10, vec![GaussianTerm::new(-1, 0.6, 0.2).unwrap()]).unwrap();
        let model = SemilocalEcp::new(local.clone(), vec![]).unwrap();
        let got = run(&mol, &basis, &model);
        let want = ecp::local_terms(
            &Ctx::new(),
            &mol,
            &basis,
            &[ecp::Site {
                atom: 0,
                potential: &local,
            }],
        )
        .unwrap();
        assert!(got.refinement.is_empty());
        assert_eq!(got.hamiltonian.effective_charges, vec![1, 1]);
        assert_eq!(got.hamiltonian.removed_core_electrons, 10);
        assert_eq!(
            (
                got.hamiltonian.occupation.alpha,
                got.hamiltonian.occupation.beta
            ),
            (1, 1)
        );
        assert_eq!(
            got.hamiltonian.nuclear_repulsion.to_bits(),
            want.nuclear_repulsion.to_bits()
        );
        for mu in 0..2 {
            for nu in 0..2 {
                assert_eq!(
                    got.hamiltonian.attraction.get(mu, nu).to_bits(),
                    want.attraction.get(mu, nu).to_bits()
                );
            }
        }
        assert_eq!(mol.atoms[0].z, 11);
        let nonlocal = SemilocalEcp::new(local, vec![channel(0, -2, 0.3)]).unwrap();
        let projected = run(&mol, &basis, &nonlocal);
        assert_eq!(projected.refinement.len(), 1);
        assert_eq!(projected.hamiltonian.effective_charges, vec![1, 1]);
        assert_eq!(projected.hamiltonian.removed_core_electrons, 10);
        assert_eq!(
            (
                projected.hamiltonian.occupation.alpha,
                projected.hamiltonian.occupation.beta
            ),
            (1, 1)
        );
        assert_eq!(
            projected.hamiltonian.nuclear_repulsion.to_bits(),
            want.nuclear_repulsion.to_bits()
        );
        for mu in 0..2 {
            assert!(projected.hamiltonian.attraction.get(mu, mu) > want.attraction.get(mu, mu));
        }
    }

    #[test]
    fn fixed_grid_coordinate_duals_match_finite_differences() {
        let mol = molecule(&[[0.0; 3], [0.5, -0.3, 0.7]]);
        let basis = basis(&mol, &[(0, 1, false), (1, 2, true)]);
        let shells = prepare(&basis);
        let model = model(vec![
            channel(0, -2, 0.2),
            channel(1, -1, -0.3),
            channel(2, 2, 0.4),
        ]);
        let offsets = [[0.0; 3], [-0.5, 0.3, -0.7]];
        let mut duals = offsets.map(|p| p.map(Dual::constant));
        duals[1][0] = Dual::variable(-0.5);
        let ctx = Ctx::new();
        let dual = integrate(&ctx, &shells, &duals, &model, 1.5, (48, 12)).unwrap();
        let plain = integrate(&ctx, &shells, &offsets, &model, 1.5, (48, 12)).unwrap();
        let mut plus = offsets;
        let mut minus = offsets;
        plus[1][0] += 1e-5;
        minus[1][0] -= 1e-5;
        let plus = integrate(&ctx, &shells, &plus, &model, 1.5, (48, 12)).unwrap();
        let minus = integrate(&ctx, &shells, &minus, &model, 1.5, (48, 12)).unwrap();
        let dual_values = dual
            .matrix
            .iter()
            .chain(dual.term_matrices.iter().flatten());
        let plain_values = plain
            .matrix
            .iter()
            .chain(plain.term_matrices.iter().flatten());
        let plus_values = plus
            .matrix
            .iter()
            .chain(plus.term_matrices.iter().flatten());
        let minus_values = minus
            .matrix
            .iter()
            .chain(minus.term_matrices.iter().flatten());
        for (((dual, plain), plus), minus) in dual_values
            .zip(plain_values)
            .zip(plus_values)
            .zip(minus_values)
        {
            assert_eq!(dual.value.to_bits(), plain.to_bits());
            assert!((dual.derivative - (plus - minus) / 2e-5).abs() < 1e-9);
        }
    }

    /// The fixed mesh's two certified orders, and the refusal above them.
    /// Each order is checked against a central difference of the order below
    /// whose error is read off the step itself: halving the step divides the
    /// truncation by four, so the change between the two differences is three
    /// times what remains in the finer one, and the lower order's own rounding
    /// is a few ulps of its largest element divided by the step.
    #[test]
    fn fixed_mesh_derivatives_match_step_derived_differences_and_third_order_is_refused() {
        use qemicore_tensor::dual::HyperDual;
        let mol = molecule(&[[0.0; 3], [0.5, -0.3, 0.7]]);
        let basis = basis(&mol, &[(0, 1, false), (1, 2, true)]);
        let shells = prepare(&basis);
        let model = model(vec![
            channel(0, -2, 0.2),
            channel(1, -1, -0.3),
            channel(2, 2, 0.4),
        ]);
        let offsets = [[0.0; 3], [-0.5, 0.3, -0.7]];
        let ctx = Ctx::new();
        let value = |shift: f64| {
            let mut moved = offsets;
            moved[1][0] += shift;
            integrate(&ctx, &shells, &moved, &model, 1.5, (48, 12))
                .unwrap()
                .matrix
        };
        let tangent = |shift: f64| -> Vec<f64> {
            let mut duals = offsets.map(|p| p.map(Dual::constant));
            duals[1][0] = Dual::variable(-0.5 + shift);
            integrate(&ctx, &shells, &duals, &model, 1.5, (48, 12))
                .unwrap()
                .matrix
                .iter()
                .map(|x| x.derivative)
                .collect()
        };
        let mut nested = offsets.map(|p| p.map(|x| HyperDual::directions(x, 0.0, 0.0)));
        nested[1][0] = HyperDual::directions(-0.5, 1.0, 1.0);
        let curvature: Vec<f64> = integrate(&ctx, &shells, &nested, &model, 1.5, (48, 12))
            .unwrap()
            .matrix
            .iter()
            .map(|x| x.derivative.derivative)
            .collect();
        assert_eq!(FIXED_MESH_CERTIFICATE.order(), 2);
        let h = 1e-5;
        let orders: [(u32, &dyn Fn(f64) -> Vec<f64>, Vec<f64>); 2] =
            [(1, &value, tangent(0.0)), (2, &tangent, curvature)];
        for (order, lower, got) in orders {
            let (near_plus, near_minus) = (lower(h), lower(-h));
            let (far_plus, far_minus) = (lower(2.0 * h), lower(-2.0 * h));
            let largest = near_plus.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            for i in 0..got.len() {
                let fine = (near_plus[i] - near_minus[i]) / (2.0 * h);
                let coarse = (far_plus[i] - far_minus[i]) / (4.0 * h);
                let allowed = (coarse - fine).abs() + 16.0 * f64::EPSILON * largest / h;
                assert!(
                    allowed <= FIXED_MESH_CERTIFICATE.tolerance(order),
                    "order {order}: the step leaves a vacuous test: {allowed:e}"
                );
                assert!(
                    (got[i] - fine).abs() <= allowed,
                    "order {order}, element {i}: {} != {fine} (allowed {allowed:e})",
                    got[i]
                );
            }
        }
        // One level deeper nothing has been measured, so the kernel and the
        // refinement that calls it both refuse.
        let third = offsets.map(|p| {
            p.map(|x| Dual {
                value: HyperDual::directions(x, 1.0, 1.0),
                derivative: HyperDual::directions(1.0, 0.0, 0.0),
            })
        });
        for refused in [
            integrate(&ctx, &shells, &third, &model, 1.5, (48, 12)).err(),
            refinement_grids(&ctx, &shells, &third, &model, 1.5, (96, 24)).err(),
        ] {
            let refused = refused.expect("a third-order scalar must be refused");
            assert_eq!(refused.code(), "UNSUPPORTED");
            let text = refused.to_string();
            assert!(text.contains("semilocal::integrate"), "{text}");
            assert!(text.contains("through derivative order 2"), "{text}");
        }
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn invalid_inputs_are_refused() {
        let mol = molecule(&[[0.0; 3], [0.5, -0.3, 0.7]]);
        let basis = basis(&mol, &[(0, 0, false), (1, 0, false)]);
        let model = model(vec![channel(0, 0, 1.0)]);
        let site = Site {
            atom: 0,
            potential: &model,
        };
        for settings in [
            Settings {
                tolerance: f64::NAN,
                ..Settings::default()
            },
            Settings {
                tolerance: 0.0,
                ..Settings::default()
            },
            Settings {
                max_rounds: 0,
                ..Settings::default()
            },
            Settings {
                max_rounds: 3,
                ..Settings::default()
            },
        ] {
            assert!(matches!(
                terms(&Ctx::new(), &mol, &basis, &[site], settings),
                Err(QError::InvalidInput { .. })
            ));
        }
        for sites in [vec![site, site], vec![Site { atom: 2, ..site }]] {
            assert!(terms(&Ctx::new(), &mol, &basis, &sites, Settings::default()).is_err());
        }
        for exponent in [1e-7, 1e7, 100.0] {
            let mut invalid_basis = basis.clone();
            invalid_basis.shells[0].exponents[0] = exponent;
            assert!(
                terms(
                    &Ctx::new(),
                    &mol,
                    &invalid_basis,
                    &[site],
                    Settings::default()
                )
                .is_err()
            );
        }
        let mut invalid_basis = basis.clone();
        invalid_basis.shells[0].l = u32::MAX;
        assert!(
            terms(
                &Ctx::new(),
                &mol,
                &invalid_basis,
                &[site],
                Settings::default()
            )
            .is_err()
        );
        let mut invalid_basis = basis.clone();
        invalid_basis.shells[0].coefficients[0] = 1e7;
        assert!(
            terms(
                &Ctx::new(),
                &mol,
                &invalid_basis,
                &[site],
                Settings::default()
            )
            .is_err()
        );
        let mut invalid_basis = basis.clone();
        invalid_basis.shells = vec![basis.shells[0].clone(); 33];
        assert!(
            terms(
                &Ctx::new(),
                &mol,
                &invalid_basis,
                &[site],
                Settings::default()
            )
            .is_err()
        );
    }

    #[test]
    fn memory_cancellation_and_nonconvergence_are_refused() {
        let mol = molecule(&[[0.0; 3], [0.5, -0.3, 0.7]]);
        let basis = basis(&mol, &[(0, 0, false), (1, 0, false)]);
        let potential = model(vec![channel(0, 0, 1.0)]);
        let site = Site {
            atom: 0,
            potential: &potential,
        };
        let limited = Ctx::new().with_memory_limit(8 << 20);
        assert_eq!(
            terms(&limited, &mol, &basis, &[site], Settings::default())
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(limited.memory().used(), 0);
        let cancelled = Ctx::new();
        cancelled.cancel_token().cancel();
        assert_eq!(
            terms(&cancelled, &mol, &basis, &[site], Settings::default())
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(cancelled.memory().used(), 0);
        // Large but admitted coefficients make the insufficient first radial
        // grid's absolute error observable. No unconverged matrix is returned.
        let hard = model(vec![channel(0, 2, 1e6)]);
        let ctx = Ctx::new();
        let error = terms(
            &ctx,
            &mol,
            &basis,
            &[Site {
                atom: 0,
                potential: &hard,
            }],
            Settings {
                tolerance: 1e-13,
                max_rounds: 1,
            },
        )
        .unwrap_err();
        assert_eq!(error.code(), "NUMERIC");
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn domain_boundary_uses_second_round_and_matches_analytic_d_projection() {
        let distance = 4.0 / 1.6_f64.sqrt();
        let mol = molecule(&[[0.0; 3], [distance, 0.0, 0.0]]);
        let make_basis = |mol: &Molecule| BasisSet {
            name: "synthetic-boundary".into(),
            shells: (0..2)
                .map(|atom| {
                    let mut shell = Shell::new(
                        2,
                        vec![1.6, 0.1],
                        &[0.7, 0.3],
                        mol.atoms[atom].position,
                        atom,
                    )
                    .unwrap();
                    shell.pure = true;
                    shell
                })
                .collect(),
        };
        let basis = make_basis(&mol);
        let potential = model(vec![channel(2, -2, 0.7)]);
        let got = run(&mol, &basis, &potential);
        assert_eq!(got.refinement[0].radial_order, 192);
        let local = LocalEcp::new(2, 0, vec![GaussianTerm::new(-2, 0.6, 0.7).unwrap()]).unwrap();
        let want = ecp::local_terms(
            &Ctx::new(),
            &mol,
            &basis,
            &[ecp::Site {
                atom: 0,
                potential: &local,
            }],
        )
        .unwrap();
        for mu in 0..5 {
            for nu in 0..10 {
                assert!(
                    (got.hamiltonian.attraction.get(mu, nu) - want.attraction.get(mu, nu)).abs()
                        < 2e-11
                );
            }
        }
        let outside = molecule(&[[0.0; 3], [distance * 2.0001, 0.0, 0.0]]);
        let site = Site {
            atom: 0,
            potential: &potential,
        };
        assert_eq!(
            terms(
                &Ctx::new(),
                &outside,
                &make_basis(&outside),
                &[site],
                Settings::default()
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
        let mut spread = basis.clone();
        spread.shells[0].exponents[0] = 0.1 * 4096.0 * 1.0001;
        assert_eq!(
            terms(&Ctx::new(), &mol, &spread, &[site], Settings::default())
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
}

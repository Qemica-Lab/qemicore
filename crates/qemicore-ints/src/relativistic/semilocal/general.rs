//! General multicentre semilocal ECP integrals: s–f projectors, s–g shells,
//! streamed over radial panels with no fixed atom or AO envelope.
//!
//! The operator of one centre C is the local part plus angular corrections,
//!
//! ```text
//! U_C = U_L(r_C) + Σ_{l≤3} ΔU_l(r_C) Σ_m |lm⟩⟨lm|,    ΔU_l = U_l − U_L,
//! ```
//!
//! with every radial function a sum of `c r^n e^{−ζr²}`. This module returns
//! `Σ_C ⟨μ|U_C|ν⟩` and, through [`terms`], the complete valence attraction
//! `−Σ_A Z_eff,A/r_A + Σ_C U_C` with the matching ion repulsion and
//! occupation — exactly what PySCF's `ECPscalar` and `int1e_nuc` with
//! effective charges give between them.
//!
//! # How each piece is integrated
//!
//! - **Local part (type 1)**: analytic, through the McMurchie–Davidson
//!   three-centre Gaussian kernel already used by the bounded local API, for
//!   every power the data layer admits and every shell to g.
//! - **Projectors, both AOs on C (one-centre type 2)**: exact. The angular
//!   factor is `∫ Y_lm Ω^{ijk}`, the radial factor `Γ((k+1)/2)/(2p^{(k+1)/2})`.
//! - **Projectors, any AO off C (multicentre type 2)**: each shell's angular
//!   projection `A_{μ,lm}(r) = ∫dΩ Y_lm φ_μ(C+rΩ)` is analytic in angle (the
//!   plane-wave expansion into scaled modified spherical Bessel functions,
//!   McMurchie and Davidson 1981, as in Flores-Moreno et al. 2006 and Shaw
//!   and Hill 2017), and only `∫ r² ΔU_l Σ_m A_μ,lm A_ν,lm dr` is
//!   quadrature: composite Gauss–Legendre on panels fitted to the exponents
//!   and distances (see `radial`), each panel at 16 and at 24 points. The
//!   largest elementwise change between the two is the named quadrature
//!   estimate; a site whose change exceeds [`Settings::tolerance`] is refined
//!   (every panel split in two) and refused by name if it still does not pass.
//!
//! # The envelope, and what replaces it
//!
//! There is no atom, shell-pair or 32-AO limit. Work is streamed: one centre
//! at a time, panels in fixed groups, projections only for shells whose
//! radial window reaches the centre's potential, and pair sums only where
//! two windows overlap. Memory is priced up front by `workspace_bytes` and
//! admitted through the context budget; the only hard bounds are numerical
//! (exponent and coordinate ranges, `MAX_FUNCTIONS`, `MAX_PANELS`).
//!
//! # Determinism
//!
//! Each matrix element is summed in a fixed order (centre, panel group,
//! node, channel, m). Parallel tasks own disjoint shells or shell rows and
//! are combined in index order, so results are bitwise identical at any
//! thread count.
//!
//! # What is not here
//!
//! g and higher projectors (refused by the data layer), spin-orbit ECP terms,
//! separable/nonlocal projector forms and a physical basis/ECP pairing check.
//! The SCF and its gradients live in `qemicore_scf::model::general`, the
//! def2-SVP/def2-TZVP jobs in `qemicore_workflow`'s ECP route.
//! [`directional_terms`] differentiates the complete model attraction along
//! one nuclear direction with the radial panels held fixed; it is not an SCF
//! gradient.

mod angular;
mod bessel;
mod projection;
mod radial;
#[cfg(test)]
mod tests;

use super::Site;
use crate::backend::native::mcmurchie_davidson as md;
use crate::relativistic::ecp::{LocalDirectionalTerms, LocalTerms};
use projection::{MAX_LM, Projector};
use qemicore_basis::{BasisSet, Shell, ecp::GaussianTerm};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_mol::{Molecule, Occupation};
use qemicore_tensor::{
    basis::SampleScalar,
    dense::Matrix,
    dual::{Dual, Real},
    quadrature::gauss_legendre,
    reduce::sum,
    workspace::Reservation,
};
use rayon::prelude::*;

/// Coarse Gauss–Legendre points per panel.
const COARSE_POINTS: usize = 16;
/// Fine Gauss–Legendre points per panel; the accepted result.
const FINE_POINTS: usize = 24;
/// Fine nodes per streamed panel group.
const CHUNK_NODES: usize = 480;
/// `−ln ε` for radial windows and reach: contributions below `e^{−46} ≈ 1e−20`
/// (times the coefficient and polynomial allowance) are not integrated.
const NEGLIGIBLE: f64 = 46.0;
/// Largest AO count admitted (overflow guard; memory admission decides first).
pub const MAX_FUNCTIONS: usize = 16384;
/// Largest radial panel count for one centre and round.
pub const MAX_PANELS: usize = 1 << 15;
/// Largest primitive count per shell.
const MAX_PRIMITIVES: usize = 32;
/// Largest `l_a + l_b` of the analytic local `r^-2` kernel.
const INVERSE_SQUARE_LMAX_PAIR: u32 = 5;

/// Quadrature controls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Largest accepted elementwise change between the 16- and 24-point
    /// panel rules, in Ha (and Ha/Bohr for derivatives), in `[1e-14, 1e-6]`.
    pub tolerance: f64,
    /// Refinement rounds, 1..=3; each further round halves every panel.
    pub max_rounds: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            tolerance: 1e-12,
            max_rounds: 2,
        }
    }
}

/// Quadrature report for one ECP centre with projector terms.
#[derive(Debug, Clone, PartialEq)]
pub struct SiteQuadrature {
    /// Atom index of the centre; reports are in ascending atom order.
    pub atom: usize,
    /// Rounds used (0 when every projector pair was one-centre and exact).
    pub rounds: usize,
    /// Radial panels of the accepted round.
    pub panels: usize,
    /// Fine radial nodes of the accepted round.
    pub nodes: usize,
    /// Shells whose radial window reaches the centre's potential.
    pub shells: usize,
    /// Shell pairs integrated exactly (both on the centre).
    pub one_centre_pairs: usize,
    /// Shell pairs integrated by radial quadrature.
    pub quadrature_pairs: usize,
    /// Largest elementwise change between the coarse and fine panel rules,
    /// in Ha: the quadrature error estimate of the accepted (fine) values.
    pub change: f64,
    /// The same for the directional derivative, in Ha/Bohr (zero for values).
    pub derivative_change: f64,
}

/// The ECP operator matrix and its quadrature estimate.
#[derive(Debug)]
pub struct EcpMatrix {
    /// `Σ_C ⟨μ|U_C|ν⟩` in Ha: local and projector parts, no `−Z/r`.
    pub matrix: Matrix<f64>,
    /// One report per centre with projector terms, ascending atom order.
    pub quadrature: Vec<SiteQuadrature>,
    /// Sum over centres of [`SiteQuadrature::change`]: the named
    /// quadrature error term of any element, in Ha.
    pub quadrature_change: f64,
}

/// Complete valence model terms, in the bundle the model SCF consumes.
#[derive(Debug)]
pub struct Terms {
    /// `−Σ_A Z_eff,A/r_A + Σ_C U_C`, effective-charge ion repulsion and
    /// valence occupation. Replaces all-electron attraction.
    pub hamiltonian: LocalTerms,
    /// Per-centre quadrature reports.
    pub quadrature: Vec<SiteQuadrature>,
    /// Sum over centres of the elementwise quadrature changes, in Ha.
    pub quadrature_change: f64,
}

/// Complete model terms and their first directional derivative.
#[derive(Debug)]
pub struct DirectionalTerms {
    /// Values and derivatives; the value bundle is that of [`terms`] computed
    /// on the same panels.
    pub hamiltonian: LocalDirectionalTerms,
    /// Per-centre reports; both `change` and `derivative_change` passed.
    pub quadrature: Vec<SiteQuadrature>,
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "ecp.general".into(),
        message: message.into(),
    }
}

fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "general semilocal ECP integrals".into(),
        message: message.into(),
    }
}

/// The ECP operator `Σ_C ⟨μ|U_C|ν⟩` (local plus s–f projectors), in Ha.
///
/// # Errors
/// Refuses invalid settings, molecules, shells above g or with more than 32
/// primitives, nonphysical or duplicate sites, exponents outside
/// `[1e-7, 1e9]` (basis) or `[1e-3, 1e7]` (ECP), ECP coefficients above
/// `1e8` in magnitude, coordinates beyond `1e4` Bohr and more than
/// `MAX_FUNCTIONS` AOs. Returns `MEM_EXCEEDED` when [`workspace_bytes`] is
/// not admitted, `CANCELLED` on cancellation, and `NUMERIC` when a centre's
/// quadrature change still exceeds the tolerance after the last round or a
/// value is not finite. No partially converged matrix is returned.
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
) -> Result<EcpMatrix> {
    ctx.check_cancelled()?;
    let sites = validate(mol, basis, sites, settings)?;
    let nbf = basis.n_functions();
    let _memory = Reservation::new(ctx, quote::<f64>(basis, false)?)?;
    let positions = positions_of(mol);
    let (values, quadrature) =
        operator::<f64>(ctx, basis, &positions, &sites, settings, &[identity])?;
    let matrix = to_matrix(&values, nbf, identity)?;
    let quadrature_change = sum(&quadrature.iter().map(|q| q.change).collect::<Vec<_>>());
    Ok(EcpMatrix {
        matrix,
        quadrature,
        quadrature_change,
    })
}

/// Complete valence attraction, effective-charge ion repulsion and occupation.
///
/// Atoms without a site keep their physical charge. The molecule is not
/// modified; its charge and multiplicity apply to the valence electrons.
///
/// # Errors
/// As [`run`], plus an impossible valence charge/multiplicity.
pub fn terms(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
) -> Result<Terms> {
    ctx.check_cancelled()?;
    let sites = validate(mol, basis, sites, settings)?;
    let (charges, removed, occupation) = bookkeeping(mol, &sites)?;
    let nbf = basis.n_functions();
    let _memory = Reservation::new(ctx, quote::<f64>(basis, false)?)?;
    let positions = positions_of(mol);
    let (mut values, quadrature) =
        operator::<f64>(ctx, basis, &positions, &sites, settings, &[identity])?;
    add_attraction(ctx, basis, &positions, &charges, &mut values)?;
    let attraction = to_matrix(&values, nbf, identity)?;
    let mut repulsion = Vec::new();
    for i in 0..mol.len() {
        for j in 0..i {
            repulsion.push(
                f64::from(charges[i]) * f64::from(charges[j])
                    / mol.atoms[i].position.distance(&mol.atoms[j].position),
            );
        }
    }
    let nuclear_repulsion = sum(&repulsion);
    if !nuclear_repulsion.is_finite() {
        return Err(numeric("nonfinite effective ion repulsion"));
    }
    let quadrature_change = sum(&quadrature.iter().map(|q| q.change).collect::<Vec<_>>());
    Ok(Terms {
        hamiltonian: LocalTerms {
            attraction,
            nuclear_repulsion,
            effective_charges: charges,
            removed_core_electrons: removed,
            occupation,
        },
        quadrature,
        quadrature_change,
    })
}

/// Differentiate [`terms`] along `R_A(t) = R_A + t·direction_A`.
///
/// AO centres and potentials move with their atoms; exponents, coefficients,
/// occupations and the radial panels (laid out at `t = 0`) are fixed. Dual
/// numbers carry the derivative through the analytic local, nuclear and
/// angular parts; both the value and the derivative must pass the panel
/// comparison. One-centre projector integrals are translation invariant and
/// contribute no derivative.
///
/// # Errors
/// As [`terms`]; seeds must be one finite triple per atom with components in
/// `[-1, 1]`.
pub fn directional_terms(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    direction: &[[f64; 3]],
    settings: Settings,
) -> Result<DirectionalTerms> {
    ctx.check_cancelled()?;
    if direction.len() != mol.len()
        || direction
            .iter()
            .flatten()
            .any(|x| !x.is_finite() || x.abs() > 1.0)
    {
        return Err(invalid(
            "require one finite Cartesian seed per atom, each component in [-1,1]",
        ));
    }
    let sites = validate(mol, basis, sites, settings)?;
    let (charges, removed, occupation) = bookkeeping(mol, &sites)?;
    let nbf = basis.n_functions();
    let _memory = Reservation::new(ctx, quote::<Dual>(basis, true)?)?;
    let positions: Vec<[Dual; 3]> = mol
        .atoms
        .iter()
        .zip(direction)
        .map(|(atom, seed)| {
            let p = [atom.position.x, atom.position.y, atom.position.z];
            [0, 1, 2].map(|d| Dual {
                value: p[d],
                derivative: seed[d],
            })
        })
        .collect();
    let (mut values, quadrature) = operator::<Dual>(
        ctx,
        basis,
        &positions,
        &sites,
        settings,
        &[dual_value, dual_tangent],
    )?;
    add_attraction(ctx, basis, &positions, &charges, &mut values)?;
    let attraction = to_matrix(&values, nbf, dual_value)?;
    let attraction_derivative = to_matrix(&values, nbf, dual_tangent)?;
    let mut repulsion = Vec::new();
    let mut slope = Vec::new();
    for i in 0..mol.len() {
        for j in 0..i {
            let distance = mol.atoms[i].position.distance(&mol.atoms[j].position);
            let zz = f64::from(charges[i]) * f64::from(charges[j]);
            repulsion.push(zz / distance);
            let radial = sum(&[0, 1, 2].map(|d| {
                ((positions[i][d].value - positions[j][d].value) / distance)
                    * (direction[i][d] - direction[j][d])
            }));
            slope.push(-zz * radial / distance / distance);
        }
    }
    let nuclear_repulsion = sum(&repulsion);
    let nuclear_repulsion_derivative = sum(&slope);
    if !nuclear_repulsion.is_finite() || !nuclear_repulsion_derivative.is_finite() {
        return Err(numeric("nonfinite effective ion repulsion or derivative"));
    }
    Ok(DirectionalTerms {
        hamiltonian: LocalDirectionalTerms {
            hamiltonian: LocalTerms {
                attraction,
                nuclear_repulsion,
                effective_charges: charges,
                removed_core_electrons: removed,
                occupation,
            },
            attraction_derivative,
            nuclear_repulsion_derivative,
        },
        quadrature,
    })
}

/// Bytes admitted by [`run`]/[`terms`] (`directional = false`) or
/// [`directional_terms`] (`true`) for this basis, before any allocation.
///
/// Prices the returned matrix, the accumulated operator, one centre's coarse
/// and fine accumulators and one panel group's projections for every AO,
/// plus 1 MiB of tables and metadata. Independent of the molecule: the
/// streamed layout bounds every buffer by the AO count.
///
/// # Errors
/// Refuses more than `MAX_FUNCTIONS` AOs or arithmetic overflow.
pub fn workspace_bytes(basis: &BasisSet, directional: bool) -> Result<u64> {
    if directional {
        quote::<Dual>(basis, true)
    } else {
        quote::<f64>(basis, false)
    }
}

fn quote<R>(basis: &BasisSet, directional: bool) -> Result<u64> {
    let nbf = basis.n_functions();
    if nbf > MAX_FUNCTIONS {
        return Err(invalid("more than MAX_FUNCTIONS AOs"));
    }
    let square = nbf * nbf;
    let outputs = if directional { 2 } else { 1 };
    // Live operator, one centre's coarse+fine pair accumulators and one
    // group's pair blocks: three nbf² scalars between them.
    let scalars = 3 * square;
    let projections = nbf * MAX_LM * (CHUNK_NODES + CHUNK_NODES * COARSE_POINTS / FINE_POINTS);
    // Angular tensors of one centre: [comp][lm][n ≤ l][λ ≤ l+3] per shell.
    let tensors: usize = basis
        .shells
        .iter()
        .map(|s| {
            let l = s.l as usize;
            s.cart_size() * MAX_LM * (l + 1) * (l + 4) + s.cart_size() * s.size()
        })
        .sum();
    let bytes = (scalars + projections + tensors)
        .checked_mul(size_of::<R>())
        .and_then(|b| b.checked_add(outputs * square * size_of::<f64>()))
        .and_then(|b| b.checked_add(1 << 20))
        .ok_or_else(|| invalid("workspace quote overflow"))?;
    u64::try_from(bytes).map_err(|_| invalid("workspace quote overflow"))
}

fn identity(x: f64) -> f64 {
    x
}

fn dual_value(x: Dual) -> f64 {
    x.value
}

fn dual_tangent(x: Dual) -> f64 {
    x.derivative
}

fn positions_of(mol: &Molecule) -> Vec<[f64; 3]> {
    mol.atoms
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect()
}

fn validate<'a>(
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'a>],
    settings: Settings,
) -> Result<Vec<Site<'a>>> {
    if !(1e-14..=1e-6).contains(&settings.tolerance) || !(1..=3).contains(&settings.max_rounds) {
        return Err(invalid(
            "tolerance must be in [1e-14,1e-6] Ha and max_rounds in 1..=3",
        ));
    }
    if mol.is_empty() || basis.shells.is_empty() {
        return Err(invalid("require at least one atom and one shell"));
    }
    if mol.atoms.iter().any(|a| {
        !(1..=118).contains(&a.z)
            || [a.position.x, a.position.y, a.position.z]
                .iter()
                .any(|x| !x.is_finite() || x.abs() > 1e4)
    }) {
        return Err(invalid(
            "require physical Z in 1..=118 and finite coordinates within 1e4 Bohr",
        ));
    }
    mol.validate()?;
    mol.nuclear_repulsion()?;
    for shell in &basis.shells {
        if shell.l as usize > angular::SHELL_L_MAX
            || shell.exponents.is_empty()
            || shell.exponents.len() > MAX_PRIMITIVES
            || shell.exponents.len() != shell.coefficients.len()
            || shell
                .exponents
                .iter()
                .any(|x| !x.is_finite() || !(1e-7..=1e9).contains(x))
            || shell.coefficients.iter().any(|x| !x.is_finite())
            || mol
                .atoms
                .get(shell.atom)
                .is_none_or(|a| a.position != shell.center)
        {
            return Err(invalid(
                "require finite s-g shells with 1..=32 primitives, exponents in [1e-7,1e9] Bohr^-2, attached to their atoms",
            ));
        }
    }
    if basis.n_functions() > MAX_FUNCTIONS {
        return Err(invalid("more than MAX_FUNCTIONS AOs"));
    }
    let mut seen = vec![false; mol.len()];
    for site in sites {
        let Some(atom) = mol.atoms.get(site.atom) else {
            return Err(invalid("ECP atom index is out of range"));
        };
        if atom.z != site.potential.local().atomic_number() || seen[site.atom] {
            return Err(invalid(
                "ECP sites must be unique and match the physical atomic number",
            ));
        }
        seen[site.atom] = true;
        let terms = site.potential.local().terms().iter().chain(
            site.potential
                .channels()
                .iter()
                .flat_map(qemicore_basis::ecp::ProjectorChannel::corrections),
        );
        for t in terms {
            if !(1e-3..=1e7).contains(&t.exponent()) || t.coefficient().abs() > 1e8 {
                return Err(invalid(
                    "ECP exponents must lie in [1e-3,1e7] Bohr^-2 and coefficients within 1e8",
                ));
            }
        }
    }
    // The analytic r^-2 local kernel's Kummer ladder is written and tested
    // through total shell angular momentum five (d–f); it is not extended
    // silently. Projector channels integrate r^-2 terms without that ladder.
    let lmax = basis.shells.iter().map(|s| s.l).max().unwrap_or(0);
    if 2 * lmax > INVERSE_SQUARE_LMAX_PAIR
        && sites.iter().any(|s| {
            s.potential
                .local()
                .terms()
                .iter()
                .any(|t| t.power() == -2 && t.coefficient() != 0.0)
        })
    {
        return Err(invalid(
            "a local r^-2 ECP term with a shell pair above total angular momentum 5 (f-f) is not implemented",
        ));
    }
    let mut ordered = sites.to_vec();
    ordered.sort_by_key(|s| s.atom);
    Ok(ordered)
}

fn bookkeeping(mol: &Molecule, sites: &[Site<'_>]) -> Result<(Vec<u32>, u32, Occupation)> {
    let mut charges: Vec<u32> = mol.atoms.iter().map(|a| a.z).collect();
    let mut removed = 0;
    for site in sites {
        charges[site.atom] = site.potential.local().effective_charge();
        removed += site.potential.local().core_electrons();
    }
    let electrons = charges.iter().map(|&z| i64::from(z)).sum::<i64>() - i64::from(mol.charge);
    let unpaired = i64::from(mol.multiplicity) - 1;
    if electrons < unpaired || (electrons - unpaired) % 2 != 0 {
        return Err(invalid(
            "molecular charge/multiplicity is impossible after core replacement",
        ));
    }
    let occupation = Occupation {
        alpha: usize::try_from(i64::midpoint(electrons, unpaired))
            .map_err(|_| invalid("valence occupation overflow"))?,
        beta: usize::try_from((electrons - unpaired) / 2)
            .map_err(|_| invalid("valence occupation overflow"))?,
    };
    Ok((charges, removed, occupation))
}

fn to_matrix<R: Real + SampleScalar>(
    values: &[R],
    nbf: usize,
    channel: fn(R) -> f64,
) -> Result<Matrix<f64>> {
    let mut out = Matrix::zeros(nbf, nbf);
    for mu in 0..nbf {
        for nu in 0..=mu {
            let v = values[mu * nbf + nu];
            if !v.is_finite() {
                return Err(numeric("nonfinite ECP matrix value or derivative"));
            }
            let x = channel(v);
            out.set(mu, nu, x);
            out.set(nu, mu, x);
        }
    }
    Ok(out)
}

/// `−Σ_A Z_A ⟨μ|1/r_A|ν⟩` with the given charges, added to the lower triangle.
fn add_attraction<R: Real + SampleScalar + Send + Sync>(
    ctx: &Ctx,
    basis: &BasisSet,
    positions: &[[R; 3]],
    charges: &[u32],
    values: &mut [R],
) -> Result<()> {
    crate::boys::BOYS_CERTIFICATE.admit::<R>()?;
    let nbf = basis.n_functions();
    let offsets = basis.shell_offsets();
    let nuclei: Vec<(f64, [R; 3])> = charges
        .iter()
        .zip(positions)
        .map(|(&z, &p)| (f64::from(z), p))
        .collect();
    let rows: Vec<Vec<Vec<R>>> = (0..basis.shells.len())
        .into_par_iter()
        .map(|i| {
            let si = &basis.shells[i];
            basis.shells[..=i]
                .iter()
                .map(|sj| md::nuclear_at(si, sj, positions[si.atom], positions[sj.atom], &nuclei))
                .collect()
        })
        .collect();
    ctx.check_cancelled()?;
    for (i, row) in rows.iter().enumerate() {
        let si = &basis.shells[i];
        for (j, block) in row.iter().enumerate() {
            let sj = &basis.shells[j];
            scatter(
                values,
                nbf,
                offsets[i],
                offsets[j],
                si.size(),
                sj.size(),
                i == j,
                block,
            );
        }
    }
    Ok(())
}

/// Add a `size_i × size_j` block into the lower triangle at the given offsets.
#[allow(clippy::too_many_arguments)]
fn scatter<R: Real>(
    values: &mut [R],
    nbf: usize,
    oi: usize,
    oj: usize,
    ni: usize,
    nj: usize,
    diagonal: bool,
    block: &[R],
) {
    for mu in 0..ni {
        for nu in 0..nj {
            if diagonal && nu > mu {
                continue;
            }
            let (row, col) = (oi + mu, oj + nu);
            let (row, col) = if row >= col { (row, col) } else { (col, row) };
            values[row * nbf + col] += block[mu * nj + nu];
        }
    }
}

/// The complete ECP operator (lower triangle of an `nbf × nbf` buffer).
fn operator<R: Real + SampleScalar + Send + Sync>(
    ctx: &Ctx,
    basis: &BasisSet,
    positions: &[[R; 3]],
    sites: &[Site<'_>],
    settings: Settings,
    measures: &[fn(R) -> f64],
) -> Result<(Vec<R>, Vec<SiteQuadrature>)> {
    crate::boys::BOYS_CERTIFICATE.admit::<R>()?;
    md::INVERSE_SQUARE_CERTIFICATE.admit::<R>()?;
    bessel::CERTIFICATE.admit::<R>()?;
    let nbf = basis.n_functions();
    let mut values = vec![R::ZERO; nbf * nbf];
    local_part(ctx, basis, positions, sites, &mut values)?;
    let mut reports = Vec::new();
    for &site in sites {
        ctx.check_cancelled()?;
        if let Some(report) =
            semilocal_site(ctx, basis, positions, site, settings, measures, &mut values)?
        {
            reports.push(report);
        }
    }
    Ok((values, reports))
}

/// Analytic local (type-1) integrals of every centre, with a primitive-level
/// Gaussian-product screen for nonsingular powers.
fn local_part<R: Real + SampleScalar + Send + Sync>(
    ctx: &Ctx,
    basis: &BasisSet,
    positions: &[[R; 3]],
    sites: &[Site<'_>],
    values: &mut [R],
) -> Result<()> {
    let nbf = basis.n_functions();
    let offsets = basis.shell_offsets();
    let terms: Vec<(usize, GaussianTerm)> = sites
        .iter()
        .flat_map(|s| {
            s.potential
                .local()
                .terms()
                .iter()
                .filter(|t| t.coefficient() != 0.0)
                .map(move |&t| (s.atom, t))
        })
        .collect();
    if terms.is_empty() {
        return Ok(());
    }
    let rows: Vec<Vec<Option<Vec<R>>>> = (0..basis.shells.len())
        .into_par_iter()
        .map(|i| {
            let si = &basis.shells[i];
            basis.shells[..=i]
                .iter()
                .map(|sj| {
                    let mut block: Option<Vec<R>> = None;
                    for &(atom, term) in &terms {
                        if term.power() >= 0 && negligible_local(si, sj, positions, atom, term) {
                            continue;
                        }
                        let part = md::local_gaussian_at(
                            si,
                            sj,
                            [positions[si.atom], positions[sj.atom], positions[atom]],
                            term,
                        );
                        match &mut block {
                            Some(b) => {
                                for (x, y) in b.iter_mut().zip(part) {
                                    *x += y;
                                }
                            }
                            None => block = Some(part),
                        }
                    }
                    block
                })
                .collect()
        })
        .collect();
    ctx.check_cancelled()?;
    for (i, row) in rows.iter().enumerate() {
        for (j, block) in row.iter().enumerate() {
            if let Some(block) = block {
                let (si, sj) = (&basis.shells[i], &basis.shells[j]);
                scatter(
                    values,
                    nbf,
                    offsets[i],
                    offsets[j],
                    si.size(),
                    sj.size(),
                    i == j,
                    block,
                );
            }
        }
    }
    Ok(())
}

/// Primitive Gaussian-product bound on `|⟨a|c r^n e^{−ζr²}|b⟩|` below 1e-18.
fn negligible_local<R: Real>(
    si: &Shell,
    sj: &Shell,
    positions: &[[R; 3]],
    atom: usize,
    term: GaussianTerm,
) -> bool {
    let value = |p: [R; 3]| p.map(Real::value);
    let (a, b, c) = (
        value(positions[si.atom]),
        value(positions[sj.atom]),
        value(positions[atom]),
    );
    let d2 = |x: [f64; 3], y: [f64; 3]| (0..3).map(|k| (x[k] - y[k]) * (x[k] - y[k])).sum::<f64>();
    let (ab, ac, bc) = (d2(a, b), d2(a, c), d2(b, c));
    let zeta = term.exponent();
    let norm = |l: u32| qemicore_basis::double_factorial_odd(l).sqrt();
    let mut bound = 0.0;
    for (&x, &cx) in si.exponents.iter().zip(&si.coefficients) {
        for (&y, &cy) in sj.exponents.iter().zip(&sj.coefficients) {
            let q = x + y + zeta;
            let exponent = (x * y * ab + x * zeta * ac + y * zeta * bc) / q;
            let centre: Vec<f64> = (0..3)
                .map(|k| (x * a[k] + y * b[k] + zeta * c[k]) / q)
                .collect();
            let qa = d2([centre[0], centre[1], centre[2]], a).sqrt();
            let qb = d2([centre[0], centre[1], centre[2]], b).sqrt();
            let spread = 3.0 / q.sqrt() + 1.0;
            let polynomial = (qa + spread).powi(angular::pow(si.l as usize))
                * (qb + spread).powi(angular::pow(sj.l as usize))
                * (1.0 + c_reach(term, q));
            bound += (cx * cy).abs()
                * (-exponent).exp()
                * (std::f64::consts::PI / q).powf(1.5)
                * polynomial;
        }
    }
    bound * term.coefficient().abs() * norm(si.l) * norm(sj.l) < 1e-18
}

/// Allowance for the `r^n` factor of a positive-power local term.
fn c_reach(term: GaussianTerm, q: f64) -> f64 {
    if term.power() > 0 {
        (10.0 / q.sqrt()).powi(term.power())
    } else {
        0.0
    }
}

/// Distance beyond which `|c| r^n e^{−ζ r²} < e^{−NEGLIGIBLE}`, in Bohr.
fn term_reach(term: GaussianTerm) -> f64 {
    let base = NEGLIGIBLE + term.coefficient().abs().max(1.0).ln();
    let mut r = (base / term.exponent()).sqrt();
    if term.power() > 0 {
        for _ in 0..8 {
            r = ((base + f64::from(term.power()) * r.max(1.0).ln()) / term.exponent()).sqrt();
        }
    }
    r
}

struct Channel {
    l: usize,
    terms: Vec<GaussianTerm>,
}

/// Exact `∫_0^∞ r^k e^{−p r²} dr = Γ((k+1)/2) / (2 p^{(k+1)/2})`, `k ≥ 0`.
fn gaussian_moment(k: i32, p: f64) -> f64 {
    // Γ((k+1)/2) by the half-integer recurrence from Γ(1/2) or Γ(1).
    let mut gamma = if k % 2 == 0 {
        std::f64::consts::PI.sqrt()
    } else {
        1.0
    };
    let mut s = if k % 2 == 0 { 0.5 } else { 1.0 };
    let target = f64::from(k + 1) / 2.0;
    while s < target - 0.25 {
        gamma *= s;
        s += 1.0;
    }
    gamma / (2.0 * p.powf(target))
}

/// Projector integrals of one centre, added to `values`. `None` when the
/// centre has no nonzero projector term.
#[allow(clippy::too_many_lines)]
fn semilocal_site<R: Real + SampleScalar + Send + Sync>(
    ctx: &Ctx,
    basis: &BasisSet,
    positions: &[[R; 3]],
    site: Site<'_>,
    settings: Settings,
    measures: &[fn(R) -> f64],
    values: &mut [R],
) -> Result<Option<SiteQuadrature>> {
    let channels: Vec<Channel> = site
        .potential
        .channels()
        .iter()
        .map(|c| Channel {
            l: c.l() as usize,
            terms: c
                .corrections()
                .iter()
                .copied()
                .filter(|t| t.coefficient() != 0.0)
                .collect(),
        })
        .filter(|c| !c.terms.is_empty())
        .collect();
    if channels.is_empty() {
        return Ok(None);
    }
    let lproj = channels.iter().map(|c| c.l).max().unwrap_or(0);
    let all_terms = || channels.iter().flat_map(|c| c.terms.iter());
    let reach = all_terms().map(|&t| term_reach(t)).fold(0.0, f64::max);
    let tight_channel = all_terms().map(|t| t.exponent()).fold(0.0, f64::max);
    let diffuse = all_terms()
        .map(|t| t.exponent())
        .fold(f64::INFINITY, f64::min);
    let nbf = basis.n_functions();
    let offsets = basis.shell_offsets();
    let centre = positions[site.atom];
    let projectors: Vec<Projector<'_, R>> = basis
        .shells
        .iter()
        .enumerate()
        .filter_map(|(index, shell)| {
            let a = positions[shell.atom];
            let s = [0, 1, 2].map(|d| a[d] - centre[d]);
            let p = Projector::new(shell, offsets[index], s, lproj, reach, NEGLIGIBLE);
            (p.window.0 < reach).then_some(p)
        })
        .collect();
    let lm = (lproj + 1) * (lproj + 1);
    // Exact one-centre pairs.
    let mut one_centre = 0;
    for (a, pa) in projectors.iter().enumerate() {
        if !pa.on_centre {
            continue;
        }
        let rows_a = pa.angular_rows();
        for pb in projectors[..=a].iter().filter(|p| p.on_centre) {
            one_centre += 1;
            let rows_b = pb.angular_rows();
            let mut block = vec![R::ZERO; pa.size * pb.size];
            for channel in &channels {
                let mut radial = 0.0;
                let mut parts = Vec::new();
                for t in &channel.terms {
                    let k =
                        2 + i32::try_from(pa.shell.l + pb.shell.l).expect("small l") + t.power();
                    for (&x, &cx) in pa.shell.exponents.iter().zip(&pa.shell.coefficients) {
                        for (&y, &cy) in pb.shell.exponents.iter().zip(&pb.shell.coefficients) {
                            parts.push(
                                cx * cy
                                    * t.coefficient()
                                    * gaussian_moment(k, x + y + t.exponent()),
                            );
                        }
                    }
                }
                radial += sum(&parts);
                let range = channel.l * channel.l..(channel.l + 1) * (channel.l + 1);
                for mu in 0..pa.size {
                    for nu in 0..pb.size {
                        let mut angular = 0.0;
                        for m in range.clone() {
                            angular += rows_a[mu * lm + m] * rows_b[nu * lm + m];
                        }
                        block[mu * pb.size + nu] += R::from_f64(radial * angular);
                    }
                }
            }
            scatter(
                values,
                nbf,
                pa.offset,
                pb.offset,
                pa.size,
                pb.size,
                pa.offset == pb.offset,
                &block,
            );
        }
    }
    // Quadrature pairs: at least one shell off the centre, windows overlapping.
    let overlap = |a: &Projector<'_, R>, b: &Projector<'_, R>| {
        a.window.0.max(b.window.0) < a.window.1.min(b.window.1).min(reach)
    };
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for a in 0..projectors.len() {
        for b in 0..=a {
            let (pa, pb) = (&projectors[a], &projectors[b]);
            if !(pa.on_centre && pb.on_centre) && overlap(pa, pb) {
                pairs.push((a, b));
            }
        }
    }
    let mut report = SiteQuadrature {
        atom: site.atom,
        rounds: 0,
        panels: 0,
        nodes: 0,
        shells: projectors.len(),
        one_centre_pairs: one_centre,
        quadrature_pairs: pairs.len(),
        change: 0.0,
        derivative_change: 0.0,
    };
    if pairs.is_empty() {
        return Ok(Some(report));
    }
    let tight = projectors
        .iter()
        .filter(|p| p.on_centre)
        .flat_map(|p| p.shell.exponents.iter().copied())
        .fold(tight_channel, f64::max);
    // Distinct off-centre peaks, in a canonical order (equivalent atoms and
    // repeated exponents collapse; the order never depends on input order).
    let mut keys: Vec<(u64, u64)> = projectors
        .iter()
        .filter(|p| !p.on_centre)
        .flat_map(|p| {
            let distance = p.distance.value().to_bits();
            p.shell
                .exponents
                .iter()
                .map(move |e| (distance, e.to_bits()))
        })
        .collect();
    keys.sort_unstable();
    keys.dedup();
    let features: Vec<radial::Feature> = keys
        .into_iter()
        .map(|(d, e)| radial::Feature {
            distance: f64::from_bits(d),
            exponent: f64::from_bits(e),
        })
        .collect();
    let (coarse_x, coarse_w) = gauss_legendre(COARSE_POINTS);
    let (fine_x, fine_w) = gauss_legendre(FINE_POINTS);
    for round in 0..settings.max_rounds {
        let panels = radial::panels(&features, tight, diffuse, reach, NEGLIGIBLE, 1 << round);
        if panels.len() > MAX_PANELS {
            return Err(invalid(
                "radial panel count exceeds MAX_PANELS for one ECP centre",
            ));
        }
        let mut fine = vec![
            R::ZERO;
            pairs
                .iter()
                .map(|&(a, b)| projectors[a].size * projectors[b].size)
                .sum()
        ];
        let mut coarse = fine.clone();
        let mut starts = Vec::with_capacity(pairs.len());
        let mut cursor = 0;
        for &(a, b) in &pairs {
            starts.push(cursor);
            cursor += projectors[a].size * projectors[b].size;
        }
        for (first, last) in radial::chunks(panels.len(), FINE_POINTS, CHUNK_NODES) {
            ctx.check_cancelled()?;
            let group = &panels[first..last];
            let rule = |x: &[f64], w: &[f64]| -> (Vec<f64>, Vec<f64>) {
                let mut nodes = Vec::with_capacity(group.len() * x.len());
                let mut weights = Vec::with_capacity(group.len() * x.len());
                for panel in group {
                    let half = 0.5 * (panel.hi - panel.lo);
                    let mid = 0.5 * (panel.hi + panel.lo);
                    for (&xi, &wi) in x.iter().zip(w) {
                        nodes.push(mid + half * xi);
                        weights.push(half * wi);
                    }
                }
                (nodes, weights)
            };
            let (rf, wf) = rule(&fine_x, &fine_w);
            let (rc, wc) = rule(&coarse_x, &coarse_w);
            let (lo, hi) = (group[0].lo, group[group.len() - 1].hi);
            let measure = |nodes: &[f64], weights: &[f64]| -> Vec<[f64; 4]> {
                nodes
                    .iter()
                    .zip(weights)
                    .map(|(&r, &w)| {
                        let mut u = [0.0; 4];
                        for channel in &channels {
                            let parts: Vec<f64> = channel
                                .terms
                                .iter()
                                .map(|t| {
                                    t.coefficient()
                                        * r.powi(t.power())
                                        * (-t.exponent() * r * r).exp()
                                })
                                .collect();
                            u[channel.l] = w * r * r * sum(&parts);
                        }
                        u
                    })
                    .collect()
            };
            let (uf, uc) = (measure(&rf, &wf), measure(&rc, &wc));
            // Projections of every shell active on this group, both rules.
            let active: Vec<bool> = projectors
                .iter()
                .map(|p| p.window.0 < hi && p.window.1 > lo)
                .collect();
            let evaluated: Vec<Option<(Vec<R>, Vec<R>)>> = projectors
                .par_iter()
                .zip(&active)
                .map(|(p, &on)| {
                    on.then(|| {
                        let mut scratch = Vec::new();
                        let mut eval = |nodes: &[f64]| {
                            let mut out = vec![R::ZERO; nodes.len() * p.size * p.lm];
                            for (k, &r) in nodes.iter().enumerate() {
                                if r >= p.window.0 && r <= p.window.1 {
                                    p.evaluate(
                                        r,
                                        &mut out[k * p.size * p.lm..(k + 1) * p.size * p.lm],
                                        &mut scratch,
                                    );
                                }
                            }
                            out
                        };
                        let fine = eval(&rf);
                        (fine, eval(&rc))
                    })
                })
                .collect();
            ctx.check_cancelled()?;
            let blocks: Vec<Option<(Vec<R>, Vec<R>)>> = pairs
                .par_iter()
                .map(|&(a, b)| {
                    let (Some(ea), Some(eb)) = (&evaluated[a], &evaluated[b]) else {
                        return None;
                    };
                    let (pa, pb) = (&projectors[a], &projectors[b]);
                    let accumulate = |xa: &[R], xb: &[R], nodes: &[f64], u: &[[f64; 4]]| {
                        let (wlo, whi) =
                            (pa.window.0.max(pb.window.0), pa.window.1.min(pb.window.1));
                        let mut block = vec![R::ZERO; pa.size * pb.size];
                        for (k, &r) in nodes.iter().enumerate() {
                            if r < wlo || r > whi {
                                continue;
                            }
                            let sa = &xa[k * pa.size * lm..(k + 1) * pa.size * lm];
                            let sb = &xb[k * pb.size * lm..(k + 1) * pb.size * lm];
                            for mu in 0..pa.size {
                                for nu in 0..pb.size {
                                    let mut acc = R::ZERO;
                                    for channel in &channels {
                                        let mut inner = R::ZERO;
                                        for m in
                                            channel.l * channel.l..(channel.l + 1) * (channel.l + 1)
                                        {
                                            inner += sa[mu * lm + m] * sb[nu * lm + m];
                                        }
                                        acc += R::from_f64(u[k][channel.l]) * inner;
                                    }
                                    block[mu * pb.size + nu] += acc;
                                }
                            }
                        }
                        block
                    };
                    Some((
                        accumulate(&ea.0, &eb.0, &rf, &uf),
                        accumulate(&ea.1, &eb.1, &rc, &uc),
                    ))
                })
                .collect();
            for ((block, &start), &(a, b)) in blocks.iter().zip(&starts).zip(&pairs) {
                if let Some((f, c)) = block {
                    let n = projectors[a].size * projectors[b].size;
                    for (x, y) in fine[start..start + n].iter_mut().zip(f) {
                        *x += *y;
                    }
                    for (x, y) in coarse[start..start + n].iter_mut().zip(c) {
                        *x += *y;
                    }
                }
            }
        }
        let mut changes = [0.0_f64; 2];
        for (x, y) in fine.iter().zip(&coarse) {
            if !x.is_finite() || !y.is_finite() {
                return Err(numeric("nonfinite projector quadrature"));
            }
            for (slot, measure) in changes.iter_mut().zip(measures) {
                *slot = slot.max((measure(*x) - measure(*y)).abs());
            }
        }
        report.rounds = round + 1;
        report.panels = panels.len();
        report.nodes = panels.len() * FINE_POINTS;
        report.change = changes[0];
        report.derivative_change = changes[1];
        if changes.iter().all(|&c| c <= settings.tolerance) {
            for ((&(a, b), &start), _) in pairs.iter().zip(&starts).zip(0..) {
                let (pa, pb) = (&projectors[a], &projectors[b]);
                let n = pa.size * pb.size;
                scatter(
                    values,
                    nbf,
                    pa.offset,
                    pb.offset,
                    pa.size,
                    pb.size,
                    pa.offset == pb.offset,
                    &fine[start..start + n],
                );
            }
            return Ok(Some(report));
        }
    }
    Err(numeric(&format!(
        "ECP centre at atom {} failed radial refinement after {} rounds: value change {:e} Ha, derivative change {:e}, tolerance {:e}",
        site.atom, report.rounds, report.change, report.derivative_change, settings.tolerance
    )))
}

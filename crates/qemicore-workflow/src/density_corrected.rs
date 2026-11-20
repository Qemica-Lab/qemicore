//! Density-corrected DFT (HF-DFT) through the job layer: a functional's
//! energy on the converged Hartree–Fock density, and the density sensitivity
//! that says when that matters.
//!
//! ```text
//! E = E_HF − E_x^exact[P_HF] + a_f E_x^exact[P_HF] + E_xc^f[P_HF]  (+ E_disp)
//! S = | E_f[n_LDA] − E_f[n_HF] |
//! ```
//!
//! # What runs
//!
//! `method.density = "hf"` on a Kohn–Sham job (`method.method` HF, RHF or
//! UHF with `method.functional`), `task.prop = "energy"`:
//!
//! 1. the Hartree–Fock cycle of the job — restricted on a closed shell,
//!    unrestricted otherwise — over the dense integrals;
//! 2. [`run`]: the exact-exchange energy of the converged spin densities
//!    from one exchange build over the same integrals, the functional's
//!    quadrature on `engine.grid` (a grid it admits: the floor of a meta-GGA
//!    is resolved as for its self-consistent job), and
//!    [`qemicore_dft::density_corrected::energy_on_density`];
//! 3. with `method.density_sensitivity = true`, one self-consistent SVWN
//!    cycle on the same grid, the functional's energy on that density the
//!    same way, and the published classification of their difference
//!    against 2 kcal/mol;
//! 4. `method.dispersion`, added afterwards as on any Kohn–Sham job.
//!
//! `energy.scf` is the Hartree–Fock energy that was converged, and
//! `energy.total` the functional's energy on its density plus any
//! dispersion correction. `diag.mean_field.density_corrected` itemises the
//! rest.
//!
//! # What is refused
//!
//! The energy is not variational in the density it is evaluated on, so its
//! gradient is not the Kohn–Sham expression and no derivative is offered:
//! the door is a positive list over the request (`validate_request`) that
//! refuses gradients, optimisations, frequencies and every response
//! property by name, with range-separated and nonlocal-correlation
//! functionals (neither is a quadrature beside a scaled exchange matrix),
//! double hybrids, a composed `method.xc`, effective core potentials, X2C,
//! cells, environments, fitted and integral-direct Fock builds (the
//! exchange energy is taken through the route the SCF used, and only the
//! dense one is wired), ladders, the contract and exports.
//! `method.density_sensitivity` without `density = "hf"` is refused.
//!
//! # The error budget
//!
//! The Hartree–Fock convergence term passes through. The functional's
//! quadrature on a density it did not converge and the functional's own
//! error are named as not estimated ([`NOT_ESTIMATED`]); the density
//! sensitivity is a diagnostic, not an error bar.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{DensityCorrectedInfo, DensitySensitivityInfo};
use qemicore_common::{QError, Result};
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::density_corrected::{
    SENSITIVITY_CUTOFF_KCAL_PER_MOL, Source, classify, energy_on_density, exact_exchange_energy,
};
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::lda::Svwn;
use qemicore_dft::grid::GridSettings;
use qemicore_ints::IntegralEngine;
use qemicore_ints::two_electron::build_jk;
use qemicore_mol::Molecule;
use qemicore_scf::ScfSettings;
use qemicore_scf::fock::Density;
use qemicore_scf::stability::StabilityMode;
use qemicore_tensor::dense::Matrix;

/// The values of `method.density`: the default, and the one this module
/// answers to.
pub const DENSITIES: [&str; 2] = ["self-consistent", "hf"];

/// What the budget of a density-corrected job leaves unestimated.
pub const NOT_ESTIMATED: &str = "the functional's quadrature on the Hartree-Fock density and the \
    functional's own error on a density it did not converge: neither is estimated. The density \
    sensitivity is a diagnostic of when the choice of density matters, not an error bar";

/// What a density-corrected result says of itself.
pub const STATEMENT: &str = "The energy is the functional's energy expression at the \
    Hartree–Fock density. It is not variational in that density, so no gradient or response \
    property is offered for it, and the functional's own error on it is not estimated.";

/// Where the density sensitivity comes from and what its cutoff was
/// established on.
pub const SENSITIVITY_SOURCE: &str = "Sim, Song and Burke, J. Phys. Chem. Lett. 9, 6385 (2018): \
    above the cutoff the Hartree–Fock density is the published recommendation, below it the \
    self-consistent result stands. The cutoff is a heuristic established on small molecules and \
    chemical energy differences; the sensitivity of a total energy grows with the system, and \
    nothing here rescales it.";

/// Members of `method` the route reads.
const METHOD: [&str; 7] = [
    "method",
    "functional",
    "basis",
    "density",
    "density_sensitivity",
    "dispersion",
    "dispersion_parameters",
];

/// Members of `engine` it reads: the SCF controls and the quadrature.
/// `fock` is read only to be held to the dense array.
const ENGINE: [&str; 10] = [
    "convergence",
    "max_iterations",
    "linear_dependency_threshold",
    "diis_space",
    "guess",
    "level_shift",
    "fock",
    "second_order",
    "stability",
    "grid",
];

const HINT: &str = "density-corrected DFT (method.density = \"hf\") runs as a plain molecular \
    single-point energy (task.prop = \"energy\", method.method HF, RHF or UHF with \
    method.functional) on one basis set over the dense integrals, with method.dispersion, \
    engine.grid and SCF controls only. The energy is not variational in the Hartree-Fock \
    density, so derivatives and response properties are not offered for it; drop the named \
    member, or drop method.density for the self-consistent job";

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.to_owned(),
        message,
    }
}

fn refuse(what: String, hint: &str) -> QError {
    QError::Unsupported {
        what,
        hint: Some(hint.to_owned()),
    }
}

/// `method.density` as `true` for the Hartree–Fock density, `false` for the
/// self-consistent one (named or left out).
fn parse(spec: &JobSpec) -> Result<bool> {
    match spec.method.density.as_deref() {
        None => Ok(false),
        Some(name) if name.trim().eq_ignore_ascii_case(DENSITIES[0]) => Ok(false),
        Some(name) if name.trim().eq_ignore_ascii_case(DENSITIES[1]) => Ok(true),
        Some(other) => Err(invalid(
            "method.density",
            format!(
                "expected \"{}\" (the functional's own density, the default) or \"{}\" (the \
                 Hartree-Fock density: density-corrected DFT); got {other:?}",
                DENSITIES[0], DENSITIES[1]
            ),
        )),
    }
}

/// Whether the job asks for the functional on the Hartree–Fock density. A
/// spelling [`validate_request`] refuses reads as `false`.
pub(crate) fn requested(spec: &JobSpec) -> bool {
    parse(spec).unwrap_or(false)
}

/// Whether the job asks for the density sensitivity beside it.
pub(crate) fn sensitivity_requested(spec: &JobSpec) -> bool {
    requested(spec) && spec.method.density_sensitivity == Some(true)
}

/// How a density-corrected job's level names its functional: `HF-PBE` for
/// PBE on the Hartree–Fock density.
pub(crate) fn level_label(functional: &str) -> String {
    format!("HF-{functional}")
}

/// The functional label of a job's level: [`level_label`] of it for a
/// density-corrected job, the label itself for every other.
pub(crate) fn level_of(
    spec: &JobSpec,
    functional: Option<&(String, Box<dyn Functional>)>,
) -> Option<String> {
    functional.map(|(label, _)| {
        if requested(spec) {
            level_label(label)
        } else {
            label.clone()
        }
    })
}

/// The door every entry point passes before routing.
///
/// # Errors
/// [`QError::InvalidInput`] for an unknown density, a sensitivity without
/// the Hartree–Fock density, and a job with no functional;
/// [`QError::Unsupported`] naming the member of the request the route is
/// not wired with, and for a functional that is not a quadrature beside a
/// scaled exchange matrix.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    let corrected = parse(spec)?;
    if !corrected {
        if spec.method.density_sensitivity.is_some() {
            return Err(invalid(
                "method.density_sensitivity",
                "the density sensitivity is reported beside a functional's energy on the \
                 Hartree-Fock density: name method.density = \"hf\" with it, or drop it"
                    .into(),
            ));
        }
        return Ok(());
    }
    if spec.method.xc.is_none() && spec.method.functional.trim().is_empty() {
        return Err(invalid(
            "method.density",
            "density-corrected DFT evaluates a functional on the Hartree-Fock density: name \
             method.functional, or drop method.density"
                .into(),
        ));
    }
    let functional = spec.method.functional.trim();
    if crate::double_hybrid::named(spec).is_some() || crate::double_hybrid::resembles(functional) {
        return Err(refuse(
            format!("method.density = \"hf\" with the double hybrid {functional}"),
            "a double hybrid's perturbative term is defined on its own Kohn-Sham orbitals; the \
             density-corrected form of one is not implemented. Name a pure functional or a \
             global hybrid",
        ));
    }
    let method = spec.method.method.trim().to_ascii_uppercase();
    if !matches!(method.as_str(), "HF" | "RHF" | "UHF") {
        return Err(refuse(
            format!("method.density = \"hf\" with method.method = {method:?}"),
            "the density is the Hartree-Fock one of the job's own reference: method.method HF, \
             RHF or UHF (restricted on a closed shell, unrestricted otherwise) with \
             method.functional. A restricted open-shell reference takes no functional, and a \
             correlated method has no functional to evaluate",
        ));
    }
    if let Some(member) = crate::mp2_variants::outside_single_point(spec, &METHOD, &ENGINE)? {
        return Err(refuse(
            format!("method.density = \"hf\" on a job with {member}"),
            HINT,
        ));
    }
    if let Some(fock) = spec.engine.fock.as_deref().filter(|fock| *fock != "dense") {
        return Err(refuse(
            format!("method.density = \"hf\" on a job with engine.fock = {fock:?}"),
            "the exact-exchange energy of the Hartree-Fock density is taken through the \
             integral route the SCF used, and only the dense one is wired. Drop engine.fock",
        ));
    }
    // A functional that is not a quadrature beside a scaled exchange matrix
    // cannot be held by the term the energy is evaluated with.
    if let Some((label, chosen)) = crate::execute::select_functional(spec, &mut Vec::new())? {
        let kind = if chosen.range_separation().is_some() {
            Some("range-separated")
        } else if chosen.nonlocal_correlation().is_some() {
            Some("nonlocal-correlation (VV10)")
        } else {
            None
        };
        if let Some(kind) = kind {
            return Err(refuse(
                format!("method.density = \"hf\" with the {kind} functional {label}"),
                "the energy on a foreign density is formed from one semilocal quadrature and \
                 the exact-exchange energy of that density; a range-separated exchange or a \
                 nonlocal correlation is neither. Name a pure functional or a global hybrid",
            ));
        }
    }
    Ok(())
}

/// Write the resolved members into the canonical document: `density` only
/// when it names the Hartree–Fock density and `density_sensitivity` only
/// when it is asked for, so that every other job is the document it was.
///
/// # Errors
/// As [`validate_request`] for the spelling.
pub(crate) fn canonicalize(spec: &JobSpec, canonical: &mut JobSpec) -> Result<()> {
    let corrected = parse(spec)?;
    canonical.method.density = corrected.then(|| DENSITIES[1].to_owned());
    canonical.method.density_sensitivity =
        (corrected && spec.method.density_sensitivity == Some(true)).then_some(true);
    Ok(())
}

/// The converged Hartree–Fock state the functional is evaluated on.
#[derive(Debug, Clone, Copy)]
pub enum Reference<'a> {
    /// A closed shell: the total density and total energy of RHF.
    Restricted {
        /// The total density matrix.
        density: &'a Matrix<f64>,
        /// The converged total energy, Hartree.
        energy: f64,
    },
    /// An open shell: the spin densities and total energy of UHF.
    Unrestricted {
        /// The α density matrix.
        alpha: &'a Matrix<f64>,
        /// The β density matrix.
        beta: &'a Matrix<f64>,
        /// The converged total energy, Hartree.
        energy: f64,
    },
}

/// What [`run`] found.
#[derive(Debug, Clone)]
pub struct Outcome {
    /// The functional's energy on the Hartree–Fock density, Hartree, before
    /// any dispersion correction.
    pub total: f64,
    /// The block a result carries.
    pub info: DensityCorrectedInfo,
}

/// The exact-exchange energy of a pair of spin densities over the dense
/// integrals.
fn exchange(ctx: &Ctx, alpha: &Matrix<f64>, beta: &Matrix<f64>, eri: &[f64]) -> Result<f64> {
    let (_, k_alpha) = build_jk(ctx, alpha, eri)?;
    if std::ptr::eq(alpha, beta) {
        return exact_exchange_energy(alpha, &k_alpha, alpha, &k_alpha);
    }
    let (_, k_beta) = build_jk(ctx, beta, eri)?;
    exact_exchange_energy(alpha, &k_alpha, beta, &k_beta)
}

/// The density sensitivity of `target` on `reference`: SVWN converged
/// self-consistently on `grid` with `settings` (its stability analysis off),
/// the functional's energy on that density, and the classification of its
/// difference from `on_hf`, the functional's energy on the Hartree–Fock
/// density.
#[allow(clippy::too_many_arguments)] // One reference, its integrals and the two quadratures.
fn density_sensitivity(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    eri: &[f64],
    reference: Reference<'_>,
    target: &XcContribution,
    grid: GridSettings,
    settings: ScfSettings,
    on_hf: f64,
) -> Result<DensitySensitivityInfo> {
    let mut settings = ScfSettings {
        keep_integrals: false,
        ..settings
    };
    // The analysis is of the job's own reference, not of the
    // diagnostic's second density.
    settings.stability.mode = StabilityMode::Off;
    let lda_term = XcContribution::new(ctx, mol, basis, Box::new(Svwn), grid)?;
    let (energy_lda, on_lda) = match reference {
        Reference::Restricted { .. } => {
            let lda =
                qemicore_scf::rhf::run_with(ctx, mol, basis, engine, settings, Some(&lda_term))?;
            let lda_half = lda.density.axpy(-0.5, &lda.density)?;
            let exact = exchange(ctx, &lda_half, &lda_half, eri)?;
            let on_lda = energy_on_density(
                ctx,
                target,
                &Source::kohn_sham(lda.energy_total, &lda_term),
                &lda_half,
                &lda_half,
                Some(exact),
            )?;
            (lda.energy_total, on_lda)
        }
        Reference::Unrestricted { .. } => {
            let lda =
                qemicore_scf::uhf::run_with(ctx, mol, basis, engine, settings, Some(&lda_term))?;
            let exact = exchange(ctx, &lda.alpha.density, &lda.beta.density, eri)?;
            let on_lda = energy_on_density(
                ctx,
                target,
                &Source::kohn_sham(lda.energy_total, &lda_term),
                &lda.alpha.density,
                &lda.beta.density,
                Some(exact),
            )?;
            (lda.energy_total, on_lda)
        }
    };
    let found = classify(on_lda.total, on_hf)?;
    Ok(DensitySensitivityInfo {
        energy_lda,
        energy_on_lda_density: on_lda.total,
        sensitivity_hartree: found.hartree,
        sensitivity_kcal_per_mol: found.kcal_per_mol,
        cutoff_kcal_per_mol: SENSITIVITY_CUTOFF_KCAL_PER_MOL,
        sensitive: found.sensitive,
        source: SENSITIVITY_SOURCE.to_owned(),
    })
}

/// The energy of `functional` on the Hartree–Fock density of `reference`.
///
/// `eri` is the dense two-electron integrals the Hartree–Fock cycle ran on.
/// With `sensitivity` — the SCF settings of the extra cycle — SVWN is
/// converged self-consistently on the same grid (restricted for a
/// restricted reference, unrestricted otherwise, its stability analysis
/// off), the functional is evaluated on that density the same way, and the
/// difference is classified.
///
/// # Errors
/// Whatever the quadrature, the exchange build, the LDA cycle and
/// [`energy_on_density`] return: a grid below the functional's floor,
/// [`QError::ScfNoConvergence`] for the LDA cycle, memory admission and
/// cancellation.
#[allow(clippy::too_many_arguments)] // One reference, its integrals and the quadrature.
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    eri: &[f64],
    reference: Reference<'_>,
    functional: Box<dyn Functional>,
    label: &str,
    grid: GridSettings,
    sensitivity: Option<ScfSettings>,
) -> Result<Outcome> {
    let ctx = ctx.child("density-corrected");
    let ctx = &ctx;
    ctx.check_cancelled()?;
    let floor = functional
        .minimum_grid()
        .map(|floor| (floor.radial, floor.angular_degree));
    let target = XcContribution::new(ctx, mol, basis, functional, grid)?;
    let exact_fraction = target.integrator().exact_exchange();

    let half;
    let (alpha, beta, energy_hf, electrons) = match reference {
        Reference::Restricted { density, energy } => {
            half = density.axpy(-0.5, density)?;
            let electrons = target.electrons(ctx, &Density::Restricted(density))?;
            (&half, &half, energy, electrons)
        }
        Reference::Unrestricted {
            alpha,
            beta,
            energy,
        } => {
            let electrons = target.electrons(ctx, &Density::Unrestricted { alpha, beta })?;
            (alpha, beta, energy, electrons)
        }
    };
    let exact_exchange = exchange(ctx, alpha, beta, eri)?;
    let on_hf = energy_on_density(
        ctx,
        &target,
        &Source::hartree_fock(energy_hf),
        alpha,
        beta,
        Some(exact_exchange),
    )?;

    let sensitivity = sensitivity
        .map(|settings| {
            density_sensitivity(
                ctx,
                mol,
                basis,
                engine,
                eri,
                reference,
                &target,
                grid,
                settings,
                on_hf.total,
            )
        })
        .transpose()?;

    Ok(Outcome {
        total: on_hf.total,
        info: DensityCorrectedInfo {
            density: DENSITIES[1].to_owned(),
            functional: label.to_owned(),
            exact_exchange_fraction: exact_fraction,
            energy_hf,
            energy_on_hf_density: on_hf.total,
            xc_energy: on_hf.xc,
            exact_exchange_energy: exact_exchange,
            grid: crate::mean_field::quadrature(grid, Some(target.points()), floor),
            grid_electrons: electrons,
            sensitivity,
            statement: STATEMENT.to_owned(),
        },
    })
}

/// What the capabilities document says of density-corrected DFT.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "method.density = \"hf\" with method.functional on method.method HF, RHF or UHF; task.prop = energy",
        "library": "qemicore_dft::density_corrected::{energy_on_density, exact_exchange_energy, classify} through qemicore_workflow::density_corrected::run",
        "density": {"member": "method.density", "values": DENSITIES, "default": DENSITIES[0], "written_back": "only when it names hf"},
        "density_sensitivity": {"member": "method.density_sensitivity", "default": false, "cost": "one extra self-consistent SVWN cycle on the job's grid, its stability analysis off", "cutoff_kcal_per_mol": SENSITIVITY_CUTOFF_KCAL_PER_MOL, "source": SENSITIVITY_SOURCE, "written_back": "only when true", "requires": "method.density = hf"},
        "functionals": "the pure functionals and global hybrids of the molecular table (SVWN, PBE, PBE0, B3LYP, B3LYP-G, BLYP, SCAN and the r2SCAN family); a meta-GGA keeps its grid floor",
        "steps": [
            "RHF (closed shell) or UHF over the dense integrals",
            "one exchange build on the converged density over the same integrals, the functional's quadrature on engine.grid, and E = E_HF - E_x + a E_x + E_xc",
            "with density_sensitivity: SVWN converged self-consistently, the functional on that density, S = |E[n_LDA] - E[n_HF]|",
            "method.dispersion added afterwards, as on a Kohn-Sham job"
        ],
        "method_members": METHOD,
        "engine_members": ENGINE,
        "result": "energy.scf (the Hartree-Fock energy), energy.total (the functional on its density, plus dispersion); diag.mean_field.density_corrected = {density, functional, exact_exchange_fraction, energy_hf, energy_on_hf_density, xc_energy, exact_exchange_energy, grid, grid_electrons, sensitivity: {energy_lda, energy_on_lda_density, sensitivity_hartree, sensitivity_kcal_per_mol, cutoff_kcal_per_mol, sensitive, source}, statement}",
        "budget": NOT_ESTIMATED,
        "refused": "every member of the request outside the lists above, by name: gradients, optimisations, frequencies and every response property (the energy is not variational in the Hartree-Fock density); range-separated and nonlocal-correlation functionals; double hybrids; a composed method.xc; ROHF and correlated methods; fitted and integral-direct Fock builds; solvation and external charges; ECP; X2C; cells; embedding; counterpoise; ladders; the accuracy contract; exports. density_sensitivity without density = hf"
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(extra: &str) -> JobSpec {
        JobSpec::from_json(&format!(
            r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74"}},{extra}}}"#
        ))
        .expect("job")
    }

    #[test]
    fn the_density_is_read_case_insensitively_and_written_back_only_when_it_is_hartree_fock() {
        for (body, corrected, sensitivity) in [
            (r#""method":{"functional":"PBE"}"#, false, false),
            (
                r#""method":{"functional":"PBE","density":"self-consistent"}"#,
                false,
                false,
            ),
            (
                r#""method":{"functional":"PBE","density":"HF"}"#,
                true,
                false,
            ),
            (
                r#""method":{"functional":"PBE0","density":"hf","density_sensitivity":true}"#,
                true,
                true,
            ),
            (
                r#""method":{"functional":"PBE0","density":"hf","density_sensitivity":false}"#,
                true,
                false,
            ),
        ] {
            let spec = job(body);
            validate_request(&spec).expect(body);
            assert_eq!(requested(&spec), corrected, "{body}");
            assert_eq!(sensitivity_requested(&spec), sensitivity, "{body}");
            let mut canonical = spec.clone();
            canonicalize(&spec, &mut canonical).expect(body);
            assert_eq!(
                canonical.method.density.as_deref(),
                corrected.then_some("hf"),
                "{body}"
            );
            assert_eq!(
                canonical.method.density_sensitivity,
                sensitivity.then_some(true),
                "{body}"
            );
        }
    }

    #[test]
    fn a_spelling_a_sensitivity_alone_and_a_job_with_no_functional_are_invalid() {
        for (body, field) in [
            (
                r#""method":{"functional":"PBE","density":"lda"}"#,
                "method.density",
            ),
            (
                r#""method":{"functional":"PBE","density_sensitivity":true}"#,
                "method.density_sensitivity",
            ),
            (r#""method":{"density":"hf"}"#, "method.density"),
        ] {
            let error = validate_request(&job(body)).expect_err(body);
            assert!(
                matches!(&error, QError::InvalidInput { field: f, .. } if f == field),
                "{body}: {error}"
            );
        }
    }

    #[test]
    fn everything_outside_the_single_point_is_refused_by_name() {
        for (body, member) in [
            (
                r#""method":{"functional":"PBE","density":"hf"},"task":{"prop":"gradient"}"#,
                "task.prop",
            ),
            (
                r#""method":{"functional":"PBE","density":"hf"},"task":{"prop":"optimize"}"#,
                "task.prop",
            ),
            (
                r#""method":{"functional":"PBE","density":"hf"},"task":{"prop":"frequencies"}"#,
                "task.prop",
            ),
            (
                r#""method":{"functional":"PBE","density":"hf"},"task":{"prop":"polarizability"}"#,
                "task.prop",
            ),
            (
                r#""method":{"functional":"PBE","density":"hf"},"task":{"prop":"excitations","excitations":{"roots":2}}"#,
                "task.prop",
            ),
            (
                r#""method":{"functional":"wB97M-V","density":"hf"}"#,
                "range-separated",
            ),
            (
                r#""method":{"functional":"B2PLYP","density":"hf"}"#,
                "double hybrid",
            ),
            (
                r#""method":{"method":"ROHF","functional":"PBE","density":"hf"}"#,
                "method.method",
            ),
            (
                r#""method":{"method":"MP2","functional":"PBE","density":"hf"}"#,
                "method.method",
            ),
            (
                r#""method":{"functional":"PBE","density":"hf","solvent":"water"}"#,
                "method.solvent",
            ),
            (
                r#""method":{"functional":"PBE","density":"hf","basis":"cc-pV[DT]Z"}"#,
                "basis-set ladder",
            ),
            (
                r#""method":{"functional":"PBE","density":"hf"},"engine":{"fock":"df"}"#,
                "engine.fock",
            ),
            (
                r#""method":{"functional":"PBE","density":"hf"},"engine":{"fock":"direct"}"#,
                "engine.fock",
            ),
            (
                r#""method":{"functional":"PBE","density":"hf"},"task":{"molden":true}"#,
                "task.molden",
            ),
            (
                r#""method":{"functional":"PBE","density":"hf"},"task":{"target":"1 kcal/mol"}"#,
                "task.target",
            ),
            (
                r#""method":{"density":"hf","xc":{"exact":0.25,"terms":[[0.75,"pbe_x"],[1.0,"pbe_c"]]}}"#,
                "method.xc",
            ),
        ] {
            let error = validate_request(&job(body)).expect_err(body);
            assert!(
                matches!(&error, QError::Unsupported { what, .. } if what.contains(member)),
                "{body}: {error}"
            );
        }
        validate_request(&job(
            r#""method":{"method":"UHF","functional":"r2SCAN","density":"hf","density_sensitivity":true,"dispersion":"d4"},"engine":{"convergence":1e-9}"#,
        ))
        .expect("a meta-GGA with dispersion on an unrestricted reference");
    }
}

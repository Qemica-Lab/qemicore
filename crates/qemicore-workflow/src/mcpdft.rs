//! Multiconfiguration pair-density functional theory through the job layer.
//!
//! ```text
//! E = λ E_CASSCF + (1 − λ) E_PDFT
//! E_PDFT = V_nn + Σ h D + ½ Σ D J[D] + E_ot[ρ, Π]
//! ```
//!
//! # What runs
//!
//! `method.method = "MC-PDFT"` with `method.multireference.on_top` naming one
//! of [`ON_TOP`], on the CASSCF reference a `CASSCF` job runs: the job's own
//! RHF or ROHF orbitals, `task.active_space`, the CASSCF controls of
//! `method.multireference` (tolerances, `ci_solver`, `states`, `weights`,
//! `target`) and `method.frozen_core`. Two steps:
//!
//! 1. CASSCF exactly as a `CASSCF` job converges it, state-specific or state
//!    averaged;
//! 2. [`run`]: for each state, the spin-summed one- and two-particle
//!    densities — a state-specific CASSCF's own, or each averaged state's
//!    from its own CI vector in the shared orbitals, never the averaged
//!    densities — the classical energy with the core Hamiltonian the CASSCF
//!    used and one Coulomb matrix of the dense integrals, and the on-top
//!    functional by quadrature on `engine.grid`
//!    ([`qemicore_dft::mcpdft`]).
//!
//! `method.multireference.pdft_lambda` is the fraction of the CASSCF energy
//! mixed in; absent it is zero, or a quarter under the name `tPBE0`. The
//! canonical document carries the on-top functional under its own name
//! (`tPBE0` as `tPBE`) and the `λ` that ran, so `tPBE0` and
//! `tPBE` with `pdft_lambda = 0.25` are one job.
//!
//! `energy.total` is the state's energy, the target's on a state average
//! that names one (`method.multireference.target`), or the weighted average.
//! `multireference.pdft` lists every state: the energy, `E_PDFT`, the CASSCF
//! energy, the on-top and classical energies, and the electron count the
//! quadrature integrated.
//!
//! # What is refused
//!
//! The door is a positive list over the request (`validate_request`):
//! nothing of the pair-density energy is differentiated here — there is no
//! on-top potential — so every derivative, optimisation, frequency and
//! property job is refused by name, with every member of the request this
//! route does not read: factorised integrals (`engine.fock = "df"`,
//! `engine.cholesky_threshold`), environments, effective core potentials,
//! X2C, cells, embedding, counterpoise, ladders, the accuracy contract, a
//! functional or a dispersion correction, exports. A selected-CI reference
//! is not a method name this route answers to; the multi-state names
//! (`CMS-PDFT`, `XMS-PDFT`, `L-PDFT`, `MS-PDFT`) are refused in their own
//! words, and `tLDA` is refused as ambiguous between programs.
//!
//! # The error budget
//!
//! The CASSCF convergence terms pass through. Two things are named as not
//! estimated ([`NOT_ESTIMATED`]): the on-top quadrature, whose integrand has
//! a kink where `4Π/ρ²` crosses one, and the on-top functional's own error.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{PairDensityInfo, PairDensityState};
use qemicore_common::{QError, Result};
use qemicore_corr::casci;
use qemicore_corr::casscf::{self, CasscfResult};
use qemicore_dft::grid::{GridSettings, MolecularGrid};
use qemicore_dft::mcpdft::{self as pdft, PdftEnergy, Wavefunction};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

/// The method name, as the canonical document spells it.
pub const METHOD: &str = "MC-PDFT";

/// The names `method.multireference.on_top` takes.
pub const ON_TOP: [&str; 7] = [
    "tPBE", "tBLYP", "tSVWN", "ftPBE", "ftBLYP", "ftSVWN", "tPBE0",
];

/// The multi-state pair-density methods, none of which is implemented.
const MULTISTATE: [&str; 4] = ["CMS-PDFT", "XMS-PDFT", "L-PDFT", "MS-PDFT"];

/// What the budget of an MC-PDFT job leaves unestimated.
pub const NOT_ESTIMATED: &str = "the on-top quadrature (a translated functional has a kink where \
    4Π/ρ² crosses one: 2e-6 to 4e-6 Eh was left on the fine grid for an excited state of a state \
    average, and fully translated gradient functionals scatter by 1e-5 to 1e-4 Eh between grids \
    on stretched bonds and open-shell singlets, worst for a linear molecule lying on z) and the \
    on-top functional's own error: neither is estimated";

/// Members of `task` the route reads; the last two are provenance.
const TASK: [&str; 4] = ["prop", "active_space", "intent", "experiment"];

/// Members of `method` it reads.
const METHOD_MEMBERS: [&str; 4] = ["method", "basis", "frozen_core", "multireference"];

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

const HINT: &str = "MC-PDFT runs as a single-point energy (task.prop = \"energy\") on a CASSCF \
    reference over the dense integrals, with task.active_space, method.frozen_core, the CASSCF \
    controls of method.multireference, engine.grid and SCF controls only. The pair-density \
    energy has no on-top potential here, so nothing differentiates it: derivatives, properties, \
    environments and the special routes are not offered; drop the named member";

/// What an MC-PDFT job's controls resolve to.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Controls {
    /// The on-top functional, by its own name (never a hybrid's).
    pub(crate) functional: &'static str,
    /// The fraction of the CASSCF energy mixed in.
    pub(crate) lambda: f64,
    /// The quadrature the on-top functional is integrated on.
    pub(crate) grid: GridSettings,
}

impl Controls {
    /// The name the method goes by: `tPBE0` for tPBE at a quarter, otherwise
    /// the functional's own.
    pub(crate) fn name(&self) -> &'static str {
        if self.functional == ON_TOP[0] && self.lambda == pdft::TPBE0_LAMBDA {
            ON_TOP[6]
        } else {
            self.functional
        }
    }
}

/// Whether the job names MC-PDFT.
pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.method.method.eq_ignore_ascii_case(METHOD)
}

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

/// Resolve `method.multireference.on_top` and `pdft_lambda`, and the grid.
///
/// # Errors
/// [`QError::InvalidInput`] naming the member for a missing or unknown
/// functional and a `λ` outside `[0, 1]`; [`QError::Unsupported`] for `tLDA`,
/// in the library's words; whatever the grid resolver refuses.
pub(crate) fn controls(spec: &JobSpec) -> Result<Controls> {
    let block = spec.method.multireference.as_ref();
    let Some(name) = block.and_then(|block| block.on_top.as_deref()) else {
        return Err(invalid(
            "method.multireference.on_top",
            format!(
                "{METHOD} needs its on-top functional: one of {}. There is no default",
                ON_TOP.join(", ")
            ),
        ));
    };
    let trimmed = name.trim();
    let Some(listed) = ON_TOP
        .iter()
        .find(|candidate| candidate.eq_ignore_ascii_case(trimmed))
    else {
        // `tLDA` is refused by the library, which says what to name instead.
        if trimmed.eq_ignore_ascii_case("tLDA") || trimmed.eq_ignore_ascii_case("ftLDA") {
            pdft::OnTopFunctional::named(trimmed)?;
        }
        return Err(invalid(
            "method.multireference.on_top",
            format!("expected one of {}; got {name:?}", ON_TOP.join(", ")),
        ));
    };
    let named = pdft::Method::named(listed)?;
    let lambda = match block.and_then(|block| block.pdft_lambda) {
        None => named.lambda,
        Some(value) if value.is_finite() && (0.0..=1.0).contains(&value) => value,
        Some(value) => {
            return Err(invalid(
                "method.multireference.pdft_lambda",
                format!("the fraction of the CASSCF energy mixed in lies in [0, 1]; got {value:e}"),
            ));
        }
    };
    let functional = ON_TOP
        .iter()
        .find(|candidate| candidate.eq_ignore_ascii_case(named.functional.name()))
        .ok_or_else(|| QError::Internal {
            location: "mcpdft::controls".into(),
            message: format!(
                "the on-top functional {} is not in the job layer's list",
                named.functional.name()
            ),
        })?;
    Ok(Controls {
        functional,
        lambda,
        grid: crate::settings::resolve_grid(spec.engine.grid.as_ref())?,
    })
}

/// The door every entry point passes before routing.
///
/// # Errors
/// [`QError::Unsupported`] naming the method and the member of the request
/// it is not wired with, and for a multi-state method name;
/// [`QError::InvalidInput`] as [`controls`].
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    let name = spec.method.method.trim().to_ascii_uppercase();
    if MULTISTATE.contains(&name.as_str()) {
        return Err(refuse(
            format!("the multi-state pair-density method {name}"),
            "no multi-state treatment is implemented: MC-PDFT on a state average \
             (method.method = \"MC-PDFT\" with method.multireference.states) evaluates each \
             state on its own densities in the shared orbitals, and the states do not interact \
             through the functional",
        ));
    }
    if !requested(spec) {
        return Ok(());
    }
    if let Some(member) =
        crate::mp2_variants::outside_single_point_with(spec, &TASK, &METHOD_MEMBERS, &ENGINE)?
    {
        return Err(refuse(format!("{METHOD} on a job with {member}"), HINT));
    }
    if let Some(fock) = spec.engine.fock.as_deref().filter(|fock| *fock != "dense") {
        return Err(refuse(
            format!("{METHOD} on a job with engine.fock = {fock:?}"),
            "the classical Coulomb energy and the CASSCF are taken over the dense integrals; \
             the factorised and integral-direct routes are not wired to the pair-density \
             energy. Drop engine.fock",
        ));
    }
    controls(spec).map(|_| ())
}

/// What [`run`] found.
#[derive(Debug, Clone)]
pub struct Outcome {
    /// The block a result carries.
    pub info: PairDensityInfo,
    /// The energy of each state, `λ E_CASSCF + (1 − λ) E_PDFT`, in the order
    /// of the CASSCF's states.
    pub energies: Vec<f64>,
    /// Each state's pair-density energy with its parts, in the same order.
    pub states: Vec<PdftEnergy>,
}

/// The spin-summed active one-particle density, flat and row-major.
fn spin_summed(density: &casci::OneParticleDensity) -> Vec<f64> {
    let m = density.alpha.rows();
    let mut out = Vec::with_capacity(m * m);
    for t in 0..m {
        for u in 0..m {
            out.push(density.alpha.get(t, u) + density.beta.get(t, u));
        }
    }
    out
}

/// Each state of a CASSCF: its weight, its CASSCF energy and its
/// spin-summed one- and two-particle densities. A state-specific result is
/// one state with its own densities; each state of an average has those of
/// its own configuration vector in the shared orbitals.
fn state_densities(
    ctx: &Ctx,
    optimised: &CasscfResult,
    solver: casci::Solver,
) -> Result<Vec<(f64, f64, Vec<f64>, Vec<f64>)>> {
    let active = optimised.space.active.len();
    Ok(match optimised.state_average.as_deref() {
        None => vec![(
            1.0,
            optimised.energy_total,
            spin_summed(&optimised.density),
            optimised.two_particle_density.clone(),
        )],
        Some(states) => states
            .iter()
            .map(|state| -> Result<_> {
                let one = casci::one_particle_density_with(
                    ctx,
                    active,
                    optimised.sector,
                    &state.wavefunction,
                    solver,
                )?;
                let two = casscf::two_particle_density_with(
                    ctx,
                    active,
                    optimised.sector,
                    &state.wavefunction,
                    solver,
                )?;
                Ok((state.weight, state.energy_total, spin_summed(&one), two))
            })
            .collect::<Result<_>>()?,
    })
}

/// The pair-density functional energy of every state of a converged CASSCF.
///
/// `core_hamiltonian` and `eri` are the one-electron operator and the dense
/// two-electron integrals the CASSCF was computed with; `solver` is its
/// configuration solver, by which an averaged state's densities are formed.
/// A state-specific result yields one state; a state average one per
/// averaged state, each from its own densities in the shared orbitals.
///
/// # Errors
/// Whatever the grid, the densities and [`qemicore_dft::mcpdft`] return:
/// [`QError::MemoryExceeded`] when the quadrature's workspace does not fit,
/// [`QError::InvalidInput`] for densities that do not belong to one state,
/// and [`QError::Cancelled`].
#[allow(clippy::too_many_arguments)] // One CASSCF, its Hamiltonian and the quadrature.
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    core_hamiltonian: &Matrix<f64>,
    eri: &[f64],
    optimised: &CasscfResult,
    solver: casci::Solver,
    functional: &str,
    lambda: f64,
    grid_settings: GridSettings,
) -> Result<Outcome> {
    let ctx = ctx.child("mcpdft");
    let ctx = &ctx;
    ctx.check_cancelled()?;
    let method = pdft::Method::named(functional)?.with_lambda(lambda)?;
    let grid = MolecularGrid::build(ctx, mol, grid_settings)?;
    let active = optimised.space.active.len();
    ctx.memory().check(pdft::workspace_bytes(
        ctx,
        basis,
        grid.len(),
        optimised.space.core.len(),
        active,
        method.functional.needs_gradient(),
    )?)?;
    let states = state_densities(ctx, optimised, solver)?;
    let mut energies = Vec::with_capacity(states.len());
    let mut parts = Vec::with_capacity(states.len());
    let mut listed = Vec::with_capacity(states.len());
    for (weight, casscf_energy, one, two) in &states {
        ctx.check_cancelled()?;
        let wavefunction = Wavefunction {
            coefficients: &optimised.coefficients,
            core: &optimised.space.core,
            active: &optimised.space.active,
            one,
            two,
        };
        let total_density = pdft::density(ctx, &wavefunction)?;
        let coulomb = qemicore_ints::two_electron::build_j(ctx, &total_density, eri)?;
        let classical = pdft::classical(
            core_hamiltonian,
            optimised.energy_nuclear,
            &total_density,
            &coulomb,
        )?;
        let on_top = pdft::on_top(ctx, &method.functional, &wavefunction, basis, &grid)?;
        let energy = PdftEnergy::assemble(classical, on_top, &method.functional);
        let total = method.energy(*casscf_energy, energy.total)?;
        let lowest = energies.first().copied().unwrap_or(total);
        listed.push(PairDensityState {
            weight: *weight,
            energy: total,
            excitation_energy: total - lowest,
            energy_pdft: energy.total,
            energy_casscf: *casscf_energy,
            on_top_energy: energy.on_top.energy,
            classical_energy: energy.classical.total(),
            grid_electrons: energy.on_top.electrons,
        });
        energies.push(total);
        parts.push(energy);
    }
    let name = Controls {
        functional: ON_TOP
            .iter()
            .find(|candidate| candidate.eq_ignore_ascii_case(method.functional.name()))
            .copied()
            .unwrap_or(ON_TOP[0]),
        lambda,
        grid: grid_settings,
    }
    .name();
    Ok(Outcome {
        info: PairDensityInfo {
            functional: method.functional.name().to_owned(),
            on_top: name.to_owned(),
            lambda,
            grid: crate::mean_field::quadrature(grid_settings, Some(grid.len()), None),
            states: listed,
            not_estimated: NOT_ESTIMATED.to_owned(),
        },
        energies,
        states: parts,
    })
}

/// What the capabilities document says of MC-PDFT.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "method.method = MC-PDFT with method.multireference.on_top; task.prop = energy; task.active_space and the CASSCF controls as for a CASSCF job",
        "library": "qemicore_corr::casscf::{run, run_state_averaged} (the reference), qemicore_dft::mcpdft::{density, classical, on_top} through qemicore_workflow::mcpdft::run",
        "on_top": ON_TOP,
        "lambda": {"member": "method.multireference.pdft_lambda", "range": "[0, 1]", "default": "0, or 0.25 under the name tPBE0", "written_back": true, "energy": "lambda * E_CASSCF + (1 - lambda) * E_PDFT"},
        "canonical": "on_top is written as the functional's own name and pdft_lambda as the fraction that ran: tPBE0 and tPBE with pdft_lambda = 0.25 are one job",
        "state_average": "method.multireference.states: each state from its own one- and two-particle densities in the shared orbitals, never the averaged densities; states do not interact through the functional; energy.total is the target's energy or the weighted average",
        "grid": "engine.grid, resolved and written back as for a Kohn-Sham job; the default grid when absent",
        "task_members": TASK,
        "method_members": METHOD_MEMBERS,
        "engine_members": ENGINE,
        "result": "multireference.pdft = {functional, on_top, lambda, grid, states: [{weight, energy, excitation_energy, energy_pdft, energy_casscf, on_top_energy, classical_energy, grid_electrons}], not_estimated}; multireference.casscf as for a CASSCF job; energy.correlation is energy.total less the reference's SCF energy",
        "budget": NOT_ESTIMATED,
        "refused": format!("every member of the request outside the lists above, by name: gradients, optimisations, frequencies and every property; factorised and integral-direct integrals; environments; ECP; X2C; cells; embedding; counterpoise; ladders; the accuracy contract; a functional or dispersion correction; exports. The multi-state names {} are refused, and the on-top name tLDA (ambiguous between programs; this build's local functional is tSVWN). A selected-CI reference is not offered", MULTISTATE.join(", "))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPACE: &str =
        r#""task":{"active_space":{"selection":"window","electrons":2,"orbitals":2}}"#;

    fn job(extra: &str) -> JobSpec {
        JobSpec::from_json(&format!(
            r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74"}},{extra}}}"#
        ))
        .expect("job")
    }

    fn pdft_job(block: &str, extra: &str) -> JobSpec {
        job(&format!(
            r#""method":{{"method":"MC-PDFT","basis":"6-31G","multireference":{block}}},{SPACE}{extra}"#
        ))
    }

    #[test]
    fn every_listed_functional_resolves_and_a_hybrid_is_its_functional_with_a_fraction() {
        for name in ON_TOP {
            let spec = pdft_job(&format!(r#"{{"on_top":"{name}"}}"#), "");
            validate_request(&spec).expect(name);
            let resolved = controls(&spec).expect(name);
            assert_eq!(resolved.name(), name, "{name}");
            let expected = if name == "tPBE0" { 0.25 } else { 0.0 };
            assert_eq!(resolved.lambda.to_bits(), f64::to_bits(expected), "{name}");
        }
        let hybrid = controls(&pdft_job(r#"{"on_top":"tpbe0"}"#, "")).expect("hybrid");
        let spelled =
            controls(&pdft_job(r#"{"on_top":"TPBE","pdft_lambda":0.25}"#, "")).expect("spelled");
        assert_eq!(hybrid, spelled);
        assert_eq!(hybrid.functional, "tPBE");
        let half = controls(&pdft_job(r#"{"on_top":"ftBLYP","pdft_lambda":0.5}"#, ""))
            .expect("a fraction of one's own");
        assert_eq!((half.functional, half.name()), ("ftBLYP", "ftBLYP"));
        assert!(requested(&job(r#""method":{"method":"mc-pdft"}"#)));
        assert!(!requested(&job(r#""method":{"method":"CASSCF"}"#)));
    }

    #[test]
    fn a_missing_unknown_or_ambiguous_functional_and_a_fraction_out_of_range_are_refused() {
        for (block, field) in [
            ("{}", "on_top"),
            (r#"{"on_top":"PBE"}"#, "on_top"),
            (r#"{"on_top":"tBLYP0"}"#, "on_top"),
            (r#"{"on_top":"tPBE","pdft_lambda":1.5}"#, "pdft_lambda"),
            (r#"{"on_top":"tPBE","pdft_lambda":-0.1}"#, "pdft_lambda"),
        ] {
            let error = validate_request(&pdft_job(block, "")).expect_err(block);
            assert!(
                matches!(&error, QError::InvalidInput { field: f, .. } if f.ends_with(field)),
                "{block}: {error}"
            );
        }
        let error = validate_request(&pdft_job(r#"{"on_top":"tLDA"}"#, "")).expect_err("tLDA");
        assert_eq!(error.code(), "UNSUPPORTED");
        assert!(error.to_string().contains("tSVWN"), "{error}");
    }

    #[test]
    fn everything_outside_the_single_point_is_refused_by_name() {
        const ON: &str = r#"{"on_top":"tPBE"}"#;
        for (extra, member) in [
            (r#","engine":{"fock":"df"}"#, "engine.fock"),
            (
                r#","engine":{"cholesky_threshold":1e-6}"#,
                "engine.cholesky_threshold",
            ),
            (r#","engine":{"certify":{}}"#, "engine.certify"),
        ] {
            let error = validate_request(&pdft_job(ON, extra)).expect_err(extra);
            assert!(
                matches!(&error, QError::Unsupported { what, .. } if what.contains(member)),
                "{extra}: {error}"
            );
        }
        for (body, member) in [
            (
                r#""method":{"method":"MC-PDFT","multireference":{"on_top":"tPBE"}},"task":{"prop":"gradient","active_space":{"selection":"window","electrons":2,"orbitals":2}}"#,
                "task.prop",
            ),
            (
                r#""method":{"method":"MC-PDFT","multireference":{"on_top":"tPBE"}},"task":{"prop":"dipole","active_space":{"selection":"window","electrons":2,"orbitals":2}}"#,
                "task.prop",
            ),
            (
                r#""method":{"method":"MC-PDFT","functional":"PBE","multireference":{"on_top":"tPBE"}}"#,
                "method.functional",
            ),
            (
                r#""method":{"method":"MC-PDFT","solvent":"water","multireference":{"on_top":"tPBE"}}"#,
                "method.solvent",
            ),
            (
                r#""method":{"method":"MC-PDFT","dispersion":"d3bj","multireference":{"on_top":"tPBE"}}"#,
                "method.dispersion",
            ),
            (
                r#""method":{"method":"MC-PDFT","basis":"cc-pV[DT]Z","multireference":{"on_top":"tPBE"}}"#,
                "basis-set ladder",
            ),
            (
                r#""method":{"method":"MC-PDFT","multireference":{"on_top":"tPBE"}},"task":{"fcidump":true}"#,
                "task.fcidump",
            ),
            (
                r#""method":{"method":"MC-PDFT","multireference":{"on_top":"tPBE"}},"task":{"target":"1 kcal/mol"}"#,
                "task.target",
            ),
        ] {
            let error = validate_request(&job(body)).expect_err(body);
            assert!(
                matches!(&error, QError::Unsupported { what, .. } if what.contains(member)),
                "{body}: {error}"
            );
        }
        for name in MULTISTATE {
            let error = validate_request(&job(&format!(r#""method":{{"method":"{name}"}}"#)))
                .expect_err(name);
            assert!(
                matches!(&error, QError::Unsupported { what, .. } if what.contains(name)),
                "{name}: {error}"
            );
        }
    }
}

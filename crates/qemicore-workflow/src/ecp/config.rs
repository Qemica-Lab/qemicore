use super::{CONVENTION, METHODS, invalid};
use crate::x2c::stability;
use qemicore_basis::ecp_library;
use qemicore_common::{
    Result,
    schema::{
        ecp::EcpSpec,
        job::{EngineSpec, JobSpec, MethodSpec, StabilitySpec, TaskSpec},
        version::JOB_SCHEMA,
    },
};
use qemicore_scf::{model, rohf::Convention};

pub(super) fn identity(entry: &ecp_library::Entry, spec: &JobSpec) -> EcpSpec {
    EcpSpec {
        data_hash: entry.data_hash.into(),
        convention: if super::general::admits(entry) {
            super::general::convention(spec)
        } else if super::correlation::requested(spec) {
            super::correlation::PAIRED_CONVENTION
        } else if super::multireference::requested(spec) {
            super::multireference::PAIRED_CONVENTION
        } else if super::resource::requested(spec) {
            super::resource::convention(spec)
        } else if super::frequencies::requested(spec) {
            super::frequencies::convention(spec)
        } else if super::polarizability::requested(spec) {
            super::polarizability::CONVENTION
        } else if super::ks::requested(spec) && spec.task.prop.eq_ignore_ascii_case("optimize") {
            "native-paired-valence-ks-optimization/1"
        } else if super::ks::requested(spec) && spec.task.prop.eq_ignore_ascii_case("gradient") {
            "native-paired-valence-ks-gradient/1"
        } else if super::ks::requested(spec)
            && super::properties::MOMENTS
                .iter()
                .any(|p| spec.task.prop.eq_ignore_ascii_case(p))
        {
            "native-paired-valence-ks-moments/1"
        } else if super::ks::requested(spec) {
            "native-paired-valence-ks/1"
        } else {
            CONVENTION
        }
        .into(),
    }
}

pub(crate) fn canonical(spec: &JobSpec) -> Result<JobSpec> {
    if spec.schema != JOB_SCHEMA || !super::requested(spec) {
        return Err(invalid(
            "schema/method",
            "requires the current job schema and ECP-RHF/UHF/ROHF/RKS/UKS",
        ));
    }
    // A correlated name this route does not answer to, refused by its own
    // name before anything else is judged.
    super::correlation::refuse_name(spec)?;
    if spec.mol.geom.len() > 16384
        || spec.mol.geom.lines().take(513).count() > 512
        || spec.mol.geom.split_whitespace().take(4097).count() > 4096
        || spec.mol.format.as_ref().is_some_and(|x| x.len() > 32)
        || spec.method.basis.len() > 256
        || [&spec.task.intent, &spec.task.experiment]
            .iter()
            .any(|s| s.as_ref().is_some_and(|s| s.len() > 4096))
    {
        return Err(invalid(
            "input",
            "requires bounded geometry (16 KiB/512 lines/4096 tokens), format and annotations",
        ));
    }
    let entry = ecp_library::entry(&spec.method.basis).map_err(|_| {
        invalid(
            "method.basis",
            "choose LANL2DZ (Na/Cl/Fe), LANL2DZ+6-31G (also all-electron H/He), or def2-SVP / def2-TZVP (all-electron H-Kr, def2 ECP on Rb-La and Hf-Rn)",
        )
    })?;
    let correlated = super::correlation::requested(spec);
    let multireference = super::multireference::requested(spec);
    // Both families: the correlated and multireference refusals first, so
    // they name the method's reason.
    super::correlation::validate(spec)?;
    super::multireference::validate(spec)?;
    if super::general::admits(entry) {
        super::general::validate(spec)?;
    }
    let ks = super::ks::requested(spec);
    validate_property(spec)?;
    let current = identity(entry, spec);
    if spec.method.ecp.as_ref().is_some_and(|id| id != &current) {
        return Err(invalid(
            "method.ecp",
            "embedded pair hash or numerical convention is not current",
        ));
    }
    let mut allowed_method = MethodSpec {
        ecp: spec.method.ecp.clone(),
        method: spec.method.method.clone(),
        basis: spec.method.basis.clone(),
        // Resolved below; judged by `correlation::canonical_frozen_core` or
        // `multireference::canonical`.
        frozen_core: if correlated || multireference {
            spec.method.frozen_core.clone()
        } else {
            None
        },
        // Judged by `multireference::validate` and written back resolved.
        multireference: if multireference {
            spec.method.multireference.clone()
        } else {
            None
        },
        ..MethodSpec::default()
    };
    if ks {
        super::ks::validate_functional(spec)?;
        allowed_method
            .functional
            .clone_from(&spec.method.functional);
        allowed_method.xc.clone_from(&spec.method.xc);
    }
    if spec.method != allowed_method
        || spec.task != allowed_task(spec)
        || spec.cell.is_some()
        || spec.product.is_some()
        || !spec.params.is_empty()
        || spec.rng_seed != 0
    {
        return Err(invalid(
            "request",
            "paired ECP-HF refuses unimplemented properties, targets, correlation, nuclei, periodic and solvent controls",
        ));
    }
    let engine = controls(spec)?;
    let mut result = spec.clone();
    result.method.method = method_name(spec).into();
    result.method.frozen_core = super::correlation::canonical_frozen_core(spec)?;
    super::multireference::canonical(spec, &mut result)?;
    result.method.basis = entry.name.into();
    result.method.ecp = Some(current);
    result.task.prop = spec.task.prop.to_ascii_lowercase();
    super::exports::canonical(&mut result)?;
    result.task.intent = None;
    result.task.experiment = None;
    result.engine = engine;
    if ks {
        super::ks::canonical_functional(&mut result)?;
    }
    super::optimization::canonical(&mut result)?;
    super::resource::canonical(&mut result)?;
    Ok(result)
}

/// The canonical spelling of an ECP method: HF/KS, correlated or
/// multireference.
fn method_name(spec: &JobSpec) -> &'static str {
    METHODS
        .iter()
        .find(|m| spec.method.method.eq_ignore_ascii_case(m))
        .copied()
        .or_else(|| super::correlation::canonical_name(spec))
        .or_else(|| super::multireference::canonical_name(spec))
        .expect("an ECP method")
}

/// The task fields a paired job may carry; anything else is refused whole.
fn allowed_task(spec: &JobSpec) -> TaskSpec {
    TaskSpec {
        active_space: if super::resource::requested(spec) || super::multireference::requested(spec)
        {
            spec.task.active_space.clone()
        } else {
            None
        },
        precision: if super::resource::requested(spec) {
            spec.task.precision
        } else {
            None
        },
        encoding: if super::resource::requested(spec) {
            spec.task.encoding.clone()
        } else {
            None
        },
        prop: spec.task.prop.clone(),
        // The stencil of a numerical correlated gradient, which sets its
        // answer and so is in its identity; the analytic gradients take none.
        step: if super::numerical::requested(spec) {
            spec.task.step
        } else {
            None
        },
        // Which files are legal is decided by `exports::canonical` below; here
        // the two fields are only kept out of the catch-all refusal.
        cubes: spec.task.cubes.clone(),
        molden: spec.task.molden,
        intent: spec.task.intent.clone(),
        experiment: spec.task.experiment.clone(),
        ..TaskSpec::default()
    }
}

fn validate_property(spec: &JobSpec) -> Result<()> {
    // First, so a response request this route cannot answer is refused by
    // its own name rather than by a list it is merely absent from.
    super::polarizability::validate(spec)?;
    if super::ks::requested(spec) {
        super::ks::validate_property(spec)?;
    }
    super::optimization::validate(spec)?;
    super::frequencies::validate(spec)?;
    super::properties::validate(spec)?;
    if ![
        "energy",
        "gradient",
        "optimize",
        "dipole",
        "quadrupole",
        "octupole",
        "hexadecapole",
        "polarizability",
        "frequencies",
        "resource",
    ]
    .iter()
    .any(|p| spec.task.prop.eq_ignore_ascii_case(p))
    {
        return Err(invalid(
            "task.prop",
            "paired ECP-HF/KS supports energy, analytic gradient, Cartesian optimization, dipole, quadrupole, octupole, hexadecapole, explicit-family analytic frequencies or full-valence SF/DF resources; ECP-HF also supports the analytic static valence polarizability",
        ));
    }
    Ok(())
}

fn validate_engine(spec: &JobSpec) -> Result<()> {
    let e = &spec.engine;
    let ks = super::ks::requested(spec);
    let frequencies = super::frequencies::requested(spec);
    let allowed = EngineSpec {
        cholesky_threshold: if super::resource::requested(spec) {
            e.cholesky_threshold
        } else {
            None
        },
        ir_response: if frequencies {
            e.ir_response.clone()
        } else {
            None
        },
        // Also on an optimization that verifies its final geometry harmonically.
        hessian_response: if super::frequencies::needed(spec) {
            e.hessian_response.clone()
        } else {
            None
        },
        // The def2 route differences its gradients, and the numerical
        // correlated route its numerical gradients; each judges the step by
        // name.
        hessian_step: if (super::frequencies::needed(spec) && super::general::route(spec))
            || super::numerical::frequencies_requested(spec)
        {
            e.hessian_step
        } else {
            None
        },
        thermo: if super::frequencies::needed(spec) || super::numerical::frequencies_requested(spec)
        {
            e.thermo.clone()
        } else {
            None
        },
        // The finite field and mode steps of a correlated property or
        // intensity, judged by `numerical::validate`.
        field: if super::numerical::field_needed(spec) {
            e.field
        } else {
            None
        },
        ir_step: if super::numerical::frequencies_requested(spec) {
            e.ir_step
        } else {
            None
        },
        raman_step: if super::numerical::frequencies_requested(spec) {
            e.raman_step
        } else {
            None
        },
        // Required and judged by name in `polarizability::validate`.
        response: if super::polarizability::requested(spec) {
            e.response.clone()
        } else {
            None
        },
        grid: if ks { e.grid.clone() } else { None },
        level_shift: if ks { e.level_shift } else { None },
        opt: e.opt.clone(),
        convergence: e.convergence,
        max_iterations: e.max_iterations,
        linear_dependency_threshold: e.linear_dependency_threshold,
        diis_space: e.diis_space,
        guess: e.guess.clone(),
        fock: e.fock.clone(),
        rohf_convention: e.rohf_convention.clone(),
        // Judged field by field in `controls`, where a refusal can name it.
        stability: e.stability.clone(),
        ..EngineSpec::default()
    };
    if &allowed != e
        || e.guess
            .as_ref()
            .is_some_and(|x| !x.eq_ignore_ascii_case("core") && !super::general::sad(spec))
        || e.fock
            .as_ref()
            .is_some_and(|x| !x.eq_ignore_ascii_case("dense"))
    {
        return Err(invalid(
            "engine",
            "paired ECP-HF uses native dense ERIs, the core guess, no rescue and report-only stability analysis; unimplemented controls are refused",
        ));
    }
    Ok(())
}

/// The Hartree–Fock family a stability analysis would examine; none for KS.
fn stability_family(spec: &JobSpec) -> Option<stability::Family> {
    let method = |name: &str| spec.method.method.eq_ignore_ascii_case(name);
    if method("ECP-RHF") {
        Some(stability::Family::Rhf)
    } else if method("ECP-UHF") {
        Some(stability::Family::Uhf)
    } else if method("ECP-ROHF") {
        Some(stability::Family::Rohf)
    } else {
        None
    }
}

/// The opt-in orbital-Hessian controls of a canonical job, with the family
/// they examine; `None` unless it asked with `engine.stability.mode = "check"`.
pub(super) fn stability(
    spec: &JobSpec,
) -> Option<(
    stability::Family,
    qemicore_scf::stability::StabilitySettings,
)> {
    stability_family(spec).zip(stability::settings(spec.engine.stability.as_ref()))
}

/// The materialized analysis request: `None` for an absent, empty or `off`
/// block, which keeps the canonical engine — and so the identity — of every
/// job that does not ask.
fn stability_request(spec: &JobSpec) -> Result<Option<StabilitySpec>> {
    // Kohn-Sham references take their own analysis, on the functional's
    // kernel; the HF probe below would be the wrong Hessian for them.
    if super::ks::requested(spec) && !super::general::route(spec) {
        return super::ks::stability::canonical(spec);
    }
    stability::canonical(
        spec.engine.stability.as_ref(),
        &stability::Scope {
            route: "ecp",
            family: stability_family(spec),
            // The single points whose one reference is the published one.
            // Gradient, optimization, frequency and resource jobs converge
            // their own references and are not wired to the analysis.
            single_point: ["energy", "dipole", "quadrupole"]
                .iter()
                .any(|p| spec.task.prop.eq_ignore_ascii_case(p)),
        },
    )
}

#[allow(clippy::too_many_lines)] // One line per engine control the route canonicalises.
fn controls(spec: &JobSpec) -> Result<EngineSpec> {
    validate_engine(spec)?;
    let e = &spec.engine;
    let ks = super::ks::requested(spec);
    let analysis = stability_request(spec)?;
    let frequencies = super::frequencies::requested(spec);
    let defaults = model::Settings::default();
    let grid = if ks {
        Some(super::ks::canonical_grid(spec)?)
    } else {
        None
    };
    let shift = if ks {
        Some(super::ks::level_shift(spec)?)
    } else {
        None
    };
    let gradient = ["gradient", "optimize", "frequencies"]
        .iter()
        .any(|p| spec.task.prop.eq_ignore_ascii_case(p));
    let iterations = if gradient && spec.method.method.eq_ignore_ascii_case("ECP-RHF") {
        200
    } else {
        256
    };
    let convergence = e.convergence.unwrap_or(1e-11);
    let max_iterations = e.max_iterations.unwrap_or(iterations);
    // The analytic Hessian fixes its own full-rank cutoff; the def2 route's
    // differenced gradients keep the gradient jobs' controls.
    let general = super::general::route(spec);
    let cutoff = if frequencies && !general {
        1e-10
    } else {
        defaults.linear_dependency_threshold
    };
    let linear = e.linear_dependency_threshold.unwrap_or(cutoff);
    let diis = e
        .diis_space
        .unwrap_or(u32::try_from(defaults.diis_space).expect("bounded native default"));
    if !(1e-12..=1e-6).contains(&convergence)
        || !(1..=256).contains(&max_iterations)
        || !(1e-12..=1e-4).contains(&linear)
        || !(2..=16).contains(&diis)
        || (gradient
            && (convergence.to_bits() != 1e-11_f64.to_bits()
                || max_iterations != iterations
                || linear.to_bits() != cutoff.to_bits()
                || diis as usize != defaults.diis_space))
    {
        return Err(invalid(
            "engine",
            "invalid native SCF controls; derivatives fix 1e-11 stationarity, DIIS 8 and 200 RHF or 256 spin iterations; LANL2DZ frequencies fix the full-rank cutoff at 1e-10",
        ));
    }
    let rohf = if spec.method.method.eq_ignore_ascii_case("ECP-ROHF") {
        let value = e.rohf_convention.as_deref().unwrap_or("roothaan");
        if !["roothaan", "davidson"]
            .iter()
            .any(|s| value.eq_ignore_ascii_case(s))
        {
            return Err(invalid(
                "engine.rohf_convention",
                "requires roothaan or davidson",
            ));
        }
        Some(value.to_ascii_lowercase())
    } else {
        if e.rohf_convention.is_some() {
            return Err(invalid("engine.rohf_convention", "requires ECP-ROHF"));
        }
        None
    };
    Ok(EngineSpec {
        cholesky_threshold: if super::resource::requested(spec) {
            e.cholesky_threshold
        } else {
            None
        },
        ir_response: if frequencies {
            e.ir_response.as_ref().map(|s| s.to_ascii_lowercase())
        } else {
            None
        },
        hessian_response: super::frequencies::hessian_response(spec),
        hessian_step: super::frequencies::hessian_step(spec)
            .or_else(|| super::numerical::hessian_step(spec)),
        // Explicit masses as before; conditions only when thermochemistry was asked for.
        thermo: super::frequencies::thermo_controls(spec)?
            .or_else(|| super::numerical::thermo_controls(spec)),
        // Present only on a polarizability job, where it was required.
        response: super::polarizability::requested(spec).then(|| "analytic".into()),
        field: super::numerical::field(spec),
        ir_step: e
            .ir_step
            .filter(|_| super::numerical::frequencies_requested(spec)),
        raman_step: e
            .raman_step
            .filter(|_| super::numerical::frequencies_requested(spec)),
        grid,
        level_shift: shift,
        opt: e.opt.clone(),
        convergence: Some(convergence),
        max_iterations: Some(max_iterations),
        linear_dependency_threshold: Some(linear),
        diis_space: Some(diis),
        guess: Some(super::general::guess(spec).into()),
        fock: Some("dense".into()),
        rohf_convention: rohf,
        stability: analysis,
        ..EngineSpec::default()
    })
}

pub(super) fn settings(spec: &JobSpec) -> model::extended::Settings {
    model::extended::Settings {
        envelope: super::ENVELOPE,
        scf: model::Settings {
            convergence: spec.engine.convergence.unwrap(),
            max_iterations: spec.engine.max_iterations.unwrap(),
            linear_dependency_threshold: spec.engine.linear_dependency_threshold.unwrap(),
            diis_space: spec.engine.diis_space.unwrap() as usize,
            ..model::Settings::default()
        },
    }
}
pub(super) fn rohf(spec: &JobSpec) -> Convention {
    if spec.engine.rohf_convention.as_deref() == Some("davidson") {
        Convention::Davidson
    } else {
        Convention::Roothaan
    }
}

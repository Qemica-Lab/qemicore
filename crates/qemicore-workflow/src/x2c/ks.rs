//! Canonical native KS controls, primitive/grid-aware planning and cache guards.
use super::{Input as JobInput, invalid};
use qemicore_basis::BasisSet;
use qemicore_common::{
    Result,
    ctx::Ctx,
    hash::content_hash,
    schema::{
        job::{GridSpec, JobSpec},
        result::{CalcResult, PlanInfo},
        x2c::{X2cKs, X2cKsPlan, X2cSpin},
    },
};
use qemicore_dft::{
    functional::Functional,
    grid::GridSettings,
    x2c::{self as dft, Spin},
};
use qemicore_mol::Molecule;
use qemicore_scf::x2c::Settings;

pub(crate) const RKS_METHOD: &str = "X2C-RKS";
pub(crate) const UKS_METHOD: &str = "X2C-UKS";
pub(super) const SPIN_CONVENTION: &str = "two-component-auxiliary-ks-determinant/1";
const ORBITALS: &str = "generalized-ks-occupied-blocks/1-not-ionization-energies";

pub(super) fn requested(spec: &JobSpec) -> bool {
    [RKS_METHOD, UKS_METHOD]
        .iter()
        .any(|m| spec.method.method.eq_ignore_ascii_case(m))
}
pub(super) fn spin(spec: &JobSpec) -> Spin {
    if spec.method.method.eq_ignore_ascii_case(UKS_METHOD) {
        Spin::Unrestricted
    } else {
        Spin::Restricted
    }
}
pub(super) fn convention(spec: &JobSpec) -> &'static str {
    if spin(spec) == Spin::Restricted {
        "sf-x2c-1e-rks-ao-density/1"
    } else {
        "sf-x2c-1e-uks-ao-density/1"
    }
}

pub(super) fn validate_functional_size(spec: &JobSpec) -> Result<()> {
    if spec.method.functional.len() > 64
        || spec.method.xc.as_ref().is_some_and(|x| {
            x.label.len() > 256
                || x.terms.len() > 64
                || x.terms.iter().any(|(_, name)| name.len() > 32)
        })
    {
        return Err(invalid(
            "method.functional/xc",
            "requires at most 64-byte functional, 256-byte label and 64 mixture terms with 32-byte component names",
        ));
    }
    if spec.method.xc.is_some() && !spec.method.functional.is_empty() {
        return Err(invalid(
            "method.functional/xc",
            "choose a named functional or an explicit mixture, not both",
        ));
    }
    Ok(())
}

pub(super) fn canonical_functional(spec: &mut JobSpec) -> Result<()> {
    validate_functional_size(spec)?;
    if let Some(xc) = &mut spec.method.xc {
        if xc.label.is_empty() {
            xc.label = "custom".into();
        }
        // Preserve term order: reordering the native floating-point sum would
        // change the requested computation. Labels are retained in identity.
        for (_, name) in &mut xc.terms {
            *name = name.to_ascii_lowercase();
        }
    } else {
        let name = spec.method.functional.to_ascii_uppercase();
        spec.method.functional = match name.as_str() {
            "LDA" | "LSDA" => "SVWN".into(),
            _ => name,
        };
    }
    functional(spec)?;
    Ok(())
}

pub(super) fn functional(spec: &JobSpec) -> Result<Box<dyn Functional>> {
    crate::execute::select_functional(spec, &mut Vec::new())?
        .map(|(_, functional)| functional)
        .ok_or_else(|| {
            invalid(
                "method.functional",
                "X2C-RKS/UKS require a named functional or explicit xc mixture",
            )
        })
}

pub(super) fn canonical_grid(spec: &JobSpec) -> Result<Option<GridSpec>> {
    if !requested(spec) {
        return Ok(None);
    }
    let grid = resolved_grid(spec)?;
    Ok(Some(GridSpec {
        preset: None,
        radial: Some(u32::try_from(grid.radial).expect("bounded radial count")),
        angular_degree: Some(grid.angular_degree),
        prune: Some(grid.prune),
    }))
}
fn resolved_grid(spec: &JobSpec) -> Result<GridSettings> {
    if spec
        .engine
        .grid
        .as_ref()
        .and_then(|g| g.preset.as_ref())
        .is_some_and(|p| p.len() > 16)
    {
        return Err(invalid(
            "engine.grid.preset",
            "requires coarse, medium or fine",
        ));
    }
    let mut input = spec.engine.grid.clone();
    if let Some(preset) = input.as_mut().and_then(|g| g.preset.as_mut()) {
        *preset = preset.to_ascii_lowercase();
    }
    let grid = crate::settings::resolve_grid(input.as_ref())?;
    if grid.radial > 90 || !(5..=41).contains(&grid.angular_degree) {
        return Err(invalid(
            "engine.grid",
            "X2C KS requires 1..=90 radial points and odd angular degree 5..=41",
        ));
    }
    Ok(grid)
}

pub(super) struct Input {
    pub(super) work: dft::WorkPlan,
    pub(super) identity: X2cKsPlan,
    exact_exchange: f64,
}

pub(super) fn load(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    nuclei: &qemicore_scf::x2c::NuclearModel,
) -> Result<Input> {
    let grid = resolved_grid(spec)?;
    let work = dft::work_plan_with_nuclei(ctx, mol, basis, settings, spin(spec), grid, nuclei)?;
    let identity = X2cKsPlan {
        functional: label(spec),
        functional_hash: content_hash(
            &(&spec.method.functional, &spec.method.xc),
            "x2c-functional/1",
        )?
        .to_string(),
        grid: canonical_grid(spec)?.expect("KS job"),
        max_points: work.max_points,
        grid_bytes: work.grid_bytes,
    };
    Ok(Input {
        work,
        identity,
        exact_exchange: functional(spec)?.exact_exchange(),
    })
}
fn label(spec: &JobSpec) -> String {
    spec.method
        .xc
        .as_ref()
        .map_or_else(|| spec.method.functional.clone(), |x| x.label.clone())
}

pub(super) fn info(spec: &JobSpec) -> PlanInfo {
    PlanInfo {level:format!("{}({})/{}",spec.method.method,label(spec),spec.method.basis),
        rationale:"Point-nuclear SF-X2C-1e with native XC on the untransformed two-component AO density, ordinary Coulomb/scaled exact exchange and explicit grid; no stability or complete physical accuracy certification".into(),contract:None}
}

pub(super) fn solve(
    ctx: &Ctx,
    input: &JobInput<'_>,
    spec: &JobSpec,
    result: &mut CalcResult,
) -> Result<Option<Ctx>> {
    let controls = input.ks.as_ref().expect("KS dispatch has KS input");
    let (got, gradient) = if input.gradient {
        let got = dft::gradient::run_with_nuclei(
            ctx,
            &input.mol,
            &input.basis,
            input.settings,
            spin(spec),
            functional(spec)?,
            controls.work.grid,
            &input.nuclei,
        )?;
        (got.reference, Some(got.gradient))
    } else {
        (
            dft::run_with_nuclei(
                ctx,
                &input.mol,
                &input.basis,
                input.settings,
                spin(spec),
                functional(spec)?,
                controls.work.grid,
                &input.nuclei,
            )?,
            None,
        )
    };
    let state = &got.state;
    record(
        input,
        state,
        got.points,
        got.integrated_electrons,
        got.xc_energy,
        result,
    )?;
    if let Some(gradient) = gradient {
        super::gradient::record(result, gradient)?;
    }
    super::exports::record(
        ctx,
        input,
        &state.hamiltonian,
        if spin(spec) == Spin::Restricted {
            super::exports::Reference::paired(state.alpha(), state.beta())
        } else {
            super::exports::Reference::unrestricted(state.alpha(), state.beta())
        },
    )?;
    super::resource::record(
        ctx,
        input,
        &state.alpha().coefficients,
        &state.alpha().orbital_energies,
        result,
    )?;
    super::record_electric(
        ctx,
        input,
        &state.hamiltonian,
        &state.alpha().density,
        Some(&state.beta().density),
        result,
    )
}

pub(super) fn record(
    input: &JobInput<'_>,
    state: &qemicore_scf::x2c::ks::KohnSham<'_>,
    points: usize,
    electrons: f64,
    xc_energy: f64,
    result: &mut CalcResult,
) -> Result<()> {
    let spin = X2cSpin {
        convention: SPIN_CONVENTION.into(),
        alpha_electrons: state.alpha().n_occupied,
        beta_electrons: state.beta().n_occupied,
    };
    let mut metadata = super::diagnostics(input, &state.hamiltonian, Some(spin))?;
    metadata.ks = Some(X2cKs {
        density_model: dft::DENSITY_MODEL.into(),
        exact_exchange: state.exact_exchange,
        grid_points: points,
        integrated_electrons: electrons,
        xc_energy,
        orbital_energy_interpretation: ORBITALS.into(),
        alpha_orbital_energies: state.alpha().orbital_energies.clone(),
        beta_orbital_energies: state.beta().orbital_energies.clone(),
    });
    result.x2c = Some(metadata);
    result.energy = super::energies(state.energy_total(), state.energy_nuclear());
    result.diag.iterations = state.iterations();
    result.diag.residual = state.residual();
    result.diag.xc_electrons = Some(electrons);
    result.diag.s_squared = Some(state.s_squared());
    result.diag.s_squared_exact = Some(state.s_squared_exact());
    if let Some(warning) = super::spin_warning(state.s_squared(), state.s_squared_exact()) {
        result.warnings.push(warning);
    }
    result.unc = state.budget().clone();
    Ok(())
}

pub(super) fn valid_result(
    result: &CalcResult,
    spec: &JobSpec,
    expected: &super::CachedInput,
) -> bool {
    let metadata = result.x2c.as_ref().and_then(|x| x.ks.as_ref());
    let Some(input) = &expected.ks else {
        return metadata.is_none() && result.diag.xc_electrons.is_none();
    };
    let Some(ks) = metadata else {
        return false;
    };
    let n = expected.plan.original_functions;
    let Some(occupation) = expected.occupation else {
        return false;
    };
    let spectrum = |values: &[f64], occupied: usize| {
        occupied <= n
            && values.len() == n
            && values.iter().all(|x| x.is_finite())
            && values[..occupied].windows(2).all(|w| w[0] <= w[1])
            && values[occupied..].windows(2).all(|w| w[0] <= w[1])
    };
    ks.density_model == dft::DENSITY_MODEL
        && ks.exact_exchange.to_bits() == input.exact_exchange.to_bits()
        && (1..=input.work.max_points).contains(&ks.grid_points)
        && ks.integrated_electrons.is_finite()
        && ks.integrated_electrons >= 0.0
        && result.diag.xc_electrons.map(f64::to_bits) == Some(ks.integrated_electrons.to_bits())
        && ks.xc_energy.is_finite()
        && ks.orbital_energy_interpretation == ORBITALS
        && spectrum(&ks.alpha_orbital_energies, occupation.alpha)
        && spectrum(&ks.beta_orbital_energies, occupation.beta)
        && result.diag.homo.is_none()
        && result.diag.lumo.is_none()
        && (spin(spec) != Spin::Restricted
            || (result.diag.s_squared == Some(0.0)
                && ks
                    .alpha_orbital_energies
                    .iter()
                    .zip(&ks.beta_orbital_energies)
                    .all(|(a, b)| a.to_bits() == b.to_bits())))
        && result
            .unc
            .omitted
            .iter()
            .any(|omitted| omitted == dft::OMISSION)
}

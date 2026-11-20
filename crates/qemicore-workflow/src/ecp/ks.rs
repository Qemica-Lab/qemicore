//! Public valence-only KS energy, gradient and moments; no HF fallback.
use super::{config, invalid, sites};
use qemicore_basis::ecp_library::PairedBasis;
use qemicore_common::{
    Result,
    ctx::Ctx,
    hash::content_hash,
    schema::{
        ecp::EcpKsPlan,
        job::{GridSpec, JobSpec},
        result::{CalcResult, PlanInfo},
    },
};
use qemicore_dft::{
    ecp::{self as dft, Spin},
    functional::Functional,
    grid::GridSettings,
};

pub(crate) mod stability;

pub(crate) const GRADIENT_CONVENTION: &str = "native-paired-valence-ks-stationary-finest-mesh/1";

pub(crate) fn requested(spec: &JobSpec) -> bool {
    ["ECP-RKS", "ECP-UKS"]
        .iter()
        .any(|m| spec.method.method.eq_ignore_ascii_case(m))
}

pub(super) fn spin(spec: &JobSpec) -> Spin {
    if spec.method.method.eq_ignore_ascii_case("ECP-RKS") {
        Spin::Restricted
    } else {
        Spin::Unrestricted
    }
}

/// Elements a paired ECP-RKS/UKS job admits: those its valence-only
/// exchange-correlation was validated on (H, He, Na, Cl, Fe).
pub(crate) const ELEMENTS: [u32; 5] = [1, 2, 11, 17, 26];

/// The properties a paired KS job on iron admits: those validated against
/// PySCF (`tests/fixtures/ecp-ks`): energies of Fe³⁺ and Fe⁸⁺ (2026-10-26),
/// and energy, analytic gradient, dipole and quadrupole of the FeCl²⁺
/// sextet (2026-11-04).
pub(crate) const IRON_PROPERTIES: [&str; 4] = ["energy", "gradient", "dipole", "quadrupole"];

/// The functionals iron's properties beyond the energy are validated in
/// as the SCF lands: PBE.
pub(crate) const IRON_PROPERTY_FUNCTIONALS: [&str; 1] = ["PBE"];

/// The functionals iron's properties beyond the energy are validated in
/// only with `engine.stability.mode = "follow"`: B3LYP. Until 2026-11-05 its
/// paired SCF from the core guess stopped FeCl²⁺ on a saddle 9.8e-3 Eh above
/// PySCF's state (`<S^2>` 8.7627 against 8.7558; lowest real Kohn–Sham
/// Hessian eigenvalue -0.085), which following descended from. The
/// second-order rescue on the Kohn–Sham surface now reaches PySCF's state
/// without it; the validation, and so the admission, is still the followed
/// request's.
pub(crate) const IRON_FOLLOW_FUNCTIONALS: [&str; 1] = ["B3LYP"];

/// Whether the job follows Kohn–Sham instabilities.
fn follows(spec: &JobSpec) -> bool {
    spec.engine
        .stability
        .as_ref()
        .and_then(|s| s.mode.as_deref())
        .is_some_and(|m| m.eq_ignore_ascii_case("follow"))
}

/// Refuse a paired KS job on an element outside [`ELEMENTS`], or a property
/// on iron outside [`IRON_PROPERTIES`], by name.
///
/// Until 2026-10-20 the molecular grid refused paired iron for want of
/// reviewed atomic-grid data; until 2026-10-26 this route refused iron's
/// valence-only exchange-correlation as unvalidated. The LANL2DZ Fe³⁺ and
/// Fe⁸⁺ PBE and B3LYP energies agree with PySCF fed the same pair. Until
/// 2026-11-04 no Fe molecule had a reference, because PySCF's DIIS does not
/// converge the FeCl²⁺ sextet; its second-order solver reaches an orbital
/// gradient of 1.5e-7 and stalls there with the energy fixed to the last
/// digit, and that state (checked by finite differences of PySCF's own
/// energies) validates the energy, analytic gradient, dipole and quadrupole
/// in PBE ([`IRON_PROPERTY_FUNCTIONALS`]), and in B3LYP when instabilities
/// are followed ([`IRON_FOLLOW_FUNCTIONALS`]). Octupole and hexadecapole
/// moments, optimization, frequencies and resource estimates on iron stay
/// refused, as do its gradient and moments otherwise.
pub(super) fn validate_elements(spec: &JobSpec, mol: &qemicore_mol::Molecule) -> Result<()> {
    if let Some(atom) = mol.atoms.iter().find(|a| !ELEMENTS.contains(&a.z)) {
        let symbol = qemicore_mol::element::symbol(atom.z).unwrap_or("?");
        return Err(qemicore_common::QError::Unsupported {
            what: format!("paired ECP-RKS/UKS on {symbol} (Z = {})", atom.z),
            hint: Some(
                "the valence-only exchange-correlation of the paired route is validated for H, \
                 He, Na, Cl and Fe only; ECP-RHF/UHF/ROHF remain available"
                    .into(),
            ),
        });
    }
    if mol.atoms.iter().any(|a| a.z == 26)
        && !IRON_PROPERTIES
            .iter()
            .any(|p| spec.task.prop.eq_ignore_ascii_case(p))
    {
        return Err(qemicore_common::QError::Unsupported {
            what: format!("paired ECP-RKS/UKS {} on Fe", spec.task.prop),
            hint: Some(
                "paired KS on iron is validated for energy, gradient, dipole and quadrupole \
                 only (PySCF, tests/fixtures/ecp-ks: Fe³⁺, Fe⁸⁺ and the FeCl²⁺ sextet); its \
                 octupole and hexadecapole, optimization, frequencies and resource estimates \
                 are not, and ECP-RHF/UHF/ROHF serve them"
                    .into(),
            ),
        });
    }
    let named = |list: &[&str]| {
        spec.method.xc.is_none()
            && list
                .iter()
                .any(|f| spec.method.functional.eq_ignore_ascii_case(f))
    };
    let functional_validated =
        named(&IRON_PROPERTY_FUNCTIONALS) || (named(&IRON_FOLLOW_FUNCTIONALS) && follows(spec));
    if mol.atoms.iter().any(|a| a.z == 26)
        && !spec.task.prop.eq_ignore_ascii_case("energy")
        && !functional_validated
    {
        let functional = spec
            .method
            .xc
            .as_ref()
            .map_or(spec.method.functional.as_str(), |x| x.label.as_str());
        return Err(qemicore_common::QError::Unsupported {
            what: format!(
                "paired ECP-RKS/UKS {} on Fe with {functional}",
                spec.task.prop
            ),
            hint: Some(
                "paired KS gradients and moments on iron are validated in PBE, and in B3LYP \
                 with engine.stability.mode = \"follow\" (the FeCl²⁺ sextet, \
                 tests/fixtures/ecp-ks): the B3LYP SCF stops on a saddle that only a followed \
                 Kohn-Sham instability leaves; other functionals are energy-only on Fe"
                    .into(),
            ),
        });
    }
    Ok(())
}

pub(super) fn validate_property(spec: &JobSpec) -> Result<()> {
    // The def2 pairs also answer the static polarizability, with the valence
    // XC kernel (`polarizability::ks`); its own validation runs first.
    if super::general::route(spec) && super::polarizability::requested(spec) {
        return Ok(());
    }
    if ![
        "energy",
        "gradient",
        "dipole",
        "quadrupole",
        "octupole",
        "hexadecapole",
        "optimize",
        "frequencies",
        "resource",
    ]
    .iter()
    .any(|p| spec.task.prop.eq_ignore_ascii_case(p))
    {
        return Err(invalid(
            "task.prop",
            "valence ECP-RKS/UKS support energy, analytic gradient/frequencies, dipole, quadrupole, octupole, hexadecapole, Cartesian optimization or full-valence SF/DF resources; no HF fallback",
        ));
    }
    Ok(())
}

pub(super) fn validate_functional(spec: &JobSpec) -> Result<()> {
    if spec.method.functional.len() > 64
        || spec.method.xc.as_ref().is_some_and(|x| {
            x.label.len() > 256 || x.terms.len() > 64 || x.terms.iter().any(|(_, n)| n.len() > 32)
        })
    {
        return Err(invalid(
            "method.functional/xc",
            "requires bounded functional (64 bytes), label (256 bytes), and up to 64 terms with 32-byte component names",
        ));
    }
    if spec.method.xc.is_some() && !spec.method.functional.is_empty() {
        return Err(invalid(
            "method.functional/xc",
            "choose one named functional or explicit mixture, not both",
        ));
    }
    Ok(())
}

pub(super) fn canonical_functional(spec: &mut JobSpec) -> Result<()> {
    validate_functional(spec)?;
    if let Some(xc) = &mut spec.method.xc {
        if xc.label.is_empty() {
            xc.label = "custom".into();
        }
        // Term order affects floating-point evaluation and remains in the hash.
        for (_, name) in &mut xc.terms {
            *name = name.to_ascii_lowercase();
        }
    } else {
        let name = spec.method.functional.to_ascii_uppercase();
        spec.method.functional = if matches!(name.as_str(), "LDA" | "LSDA") {
            "SVWN".into()
        } else {
            name
        };
    }
    functional(spec)?;
    Ok(())
}

pub(super) fn functional(spec: &JobSpec) -> Result<(String, Box<dyn Functional>)> {
    crate::execute::select_functional(spec, &mut Vec::new())?.ok_or_else(|| {
        invalid(
            "method.functional/xc",
            "ECP-RKS/UKS require a named functional or explicit mixture",
        )
    })
}

pub(super) fn grid(spec: &JobSpec) -> Result<GridSettings> {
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
    if let Some(p) = input.as_mut().and_then(|g| g.preset.as_mut()) {
        *p = p.to_ascii_lowercase();
    }
    let grid = crate::settings::resolve_grid(input.as_ref())?;
    if grid.radial > 90 || !(5..=41).contains(&grid.angular_degree) {
        return Err(invalid(
            "engine.grid",
            "requires 1..=90 radial points and odd angular degree 5..=41",
        ));
    }
    Ok(grid)
}

pub(super) fn canonical_grid(spec: &JobSpec) -> Result<GridSpec> {
    let grid = grid(spec)?;
    Ok(GridSpec {
        preset: None,
        radial: Some(u32::try_from(grid.radial).expect("bounded radial count")),
        angular_degree: Some(grid.angular_degree),
        prune: Some(grid.prune),
    })
}

pub(super) fn settings(spec: &JobSpec) -> dft::Settings {
    dft::Settings {
        model: config::settings(spec),
        level_shift: spec.engine.level_shift.unwrap(),
        stability: stability::settings(spec),
    }
}

pub(super) fn level_shift(spec: &JobSpec) -> Result<f64> {
    let value = spec.engine.level_shift.unwrap_or(0.0);
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(invalid(
            "engine.level_shift",
            "requires a finite explicit shift in 0..=1 Ha",
        ));
    }
    Ok(value)
}

pub(super) fn gradient_settings(spec: &JobSpec) -> dft::gradient::Settings {
    dft::gradient::Settings {
        energy: settings(spec),
        ..Default::default()
    }
}

pub(super) fn memory_bytes(ctx: &Ctx, spec: &JobSpec, pair: &PairedBasis) -> Result<u64> {
    if super::frequencies::requested(spec) {
        return Ok(dft::response::hessian::work_plan(
            ctx,
            pair.molecule(),
            pair.basis(),
            &sites(pair),
            gradient_settings(spec),
            spin(spec),
            grid(spec)?,
            dft::response::hessian::HessianSettings::default(),
        )?
        .memory_bytes);
    }
    if matches!(spec.task.prop.as_str(), "gradient" | "optimize") {
        return Ok(dft::gradient::work_plan(
            ctx,
            pair.molecule(),
            pair.basis(),
            &sites(pair),
            gradient_settings(spec),
            spin(spec),
            grid(spec)?,
        )?
        .memory_bytes);
    }
    Ok(dft::work_plan(
        ctx,
        pair.molecule(),
        pair.basis(),
        &sites(pair),
        settings(spec),
        spin(spec),
        grid(spec)?,
    )?
    .memory_bytes)
}

pub(super) fn plan(ctx: &Ctx, spec: &JobSpec, pair: &PairedBasis) -> Result<Option<EcpKsPlan>> {
    if !requested(spec) {
        return Ok(None);
    }
    memory_bytes(ctx, spec, pair)?;
    record(spec).map(Some)
}

/// The functional, grid, spin and shift a KS job records in `ecp.plan.ks`,
/// on either ECP model.
pub(super) fn record(spec: &JobSpec) -> Result<EcpKsPlan> {
    let (name, functional) = functional(spec)?;
    Ok(EcpKsPlan {
        functional: name,
        functional_hash: content_hash(
            &(&spec.method.functional, &spec.method.xc),
            "paired-ecp-functional/1",
        )?
        .to_string(),
        exact_exchange: functional.exact_exchange(),
        grid: canonical_grid(spec)?,
        restricted: spin(spec) == Spin::Restricted,
        level_shift: spec.engine.level_shift.unwrap(),
        density_model: dft::DENSITY_MODEL.into(),
    })
}

pub(super) fn info(spec: &JobSpec) -> PlanInfo {
    PlanInfo { level: format!("{}/{}", spec.method.method, spec.method.basis),
        rationale: "Pinned embedded ECP/basis pair and native valence-only XC; physical nuclear grids restricted to reviewed atomic-grid data, explicit valence occupations and effective-ion repulsion. Fixed quadrature and explicit level shift; no core-density correction, physical-accuracy, stability or root-selection certificate.".into(),
        contract: None }
}

/// Same paired model at trial coordinates; temporary copies stay caller-funded.
pub(super) fn gradient_at(
    ctx: &Ctx,
    spec: &JobSpec,
    input: &super::Input,
    mol: &qemicore_mol::Molecule,
    native_bytes: u64,
    result: &mut CalcResult,
) -> Result<()> {
    ctx.check_cancelled()?;
    let initial = input.pair.molecule();
    if mol.charge != initial.charge
        || mol.multiplicity != initial.multiplicity
        || mol.len() != initial.len()
        || mol
            .atoms
            .iter()
            .zip(&initial.atoms)
            .any(|(a, b)| a.z != b.z)
    {
        return Err(invalid(
            "opt.geometry",
            "trial must preserve ordered physical atoms, charge and multiplicity",
        ));
    }
    // <=4 atoms/32 AOs, bounded paired shell/primitive lists and site views.
    // The existing optimization allowance includes this one-MiB surface copy.
    let _copy = ctx.reserve_memory(1 << 20)?;
    let mut basis = input.pair.basis().clone();
    for shell in &mut basis.shells {
        shell.center = mol.atoms[shell.atom].position;
    }
    let sites = sites(&input.pair);
    let controls = gradient_settings(spec);
    let grid = grid(spec)?;
    let quote = dft::gradient::work_plan(ctx, mol, &basis, &sites, controls, spin(spec), grid)?;
    if quote.memory_bytes != native_bytes {
        return Err(invalid(
            "opt.memory",
            "same-topology KS trial changed its admitted native gradient quote",
        ));
    }
    let (_, functional) = functional(spec)?;
    let got = dft::gradient::run(
        ctx,
        mol,
        &basis,
        &sites,
        controls,
        spin(spec),
        functional,
        grid,
    )?;
    let mut plan = input.identity.clone();
    plan.basis_hash = super::basis_hash(&basis, mol)?;
    super::solve::record_ks_gradient(&plan, result, &got)?;
    result.diag.converged = true;
    ctx.check_cancelled()
}

pub(super) fn run(
    ctx: &Ctx,
    spec: &JobSpec,
    input: &super::Input,
    result: &mut CalcResult,
) -> Result<()> {
    let pair = &input.pair;
    let (_, functional) = functional(spec)?;
    if spec.task.prop == "gradient" {
        let got = dft::gradient::run(
            ctx,
            pair.molecule(),
            pair.basis(),
            &sites(pair),
            gradient_settings(spec),
            spin(spec),
            functional,
            grid(spec)?,
        )?;
        super::solve::record_ks_gradient(&input.identity, result, &got)?;
        record_stability(spec, result, got.state.reference.stability())?;
        return ctx.check_cancelled();
    }
    let got = dft::run(
        ctx,
        pair.molecule(),
        pair.basis(),
        &sites(pair),
        settings(spec),
        spin(spec),
        functional,
        grid(spec)?,
    )?;
    super::solve::record_ks(&input.identity, result, &got)?;
    super::solve::record_ks_moments(ctx, spec, pair, &input.exports, result, &got.state)?;
    record_stability(spec, result, got.state.stability())?;
    ctx.check_cancelled()
}

/// Publish the Kohn–Sham stability analysis a canonical job asked for.
fn record_stability(
    spec: &JobSpec,
    result: &mut CalcResult,
    report: Option<&qemicore_scf::stability::Report>,
) -> Result<()> {
    match (stability::settings(spec), report) {
        (Some(controls), Some(report)) => stability::record(result, report, controls),
        (None, None) => Ok(()),
        _ => Err(qemicore_common::QError::Internal {
            location: "workflow::ecp::ks".into(),
            message: "the stability analysis asked for and the one that ran disagree".into(),
        }),
    }
}

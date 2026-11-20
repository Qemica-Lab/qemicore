//! Resolution of a Gaussian periodic job: every refusal the engine's door
//! gives from the document alone, and the one spelling of a request it
//! accepts.
//!
//! What needs the structure — the electron count, the elements, the basis
//! functions per cell, the k-points — is checked by [`super::geometry`],
//! which the door also calls.

use qemicore_common::{
    QError, Result,
    schema::{
        cell::{
            CellSpec, GaussianCellFiniteSizeSpec, GaussianCellForcesSpec,
            GaussianCellFragmentCorrectionSpec, GaussianCellGridSpec, GaussianCellMp2Spec,
            GaussianCellSpec, GaussianCellSpinSpec, PlaneWaveOccupationsSpec, PlaneWaveSmearing,
        },
        job::{FrozenCoreSpec, JobSpec, MethodSpec, TaskSpec},
        version::JOB_SCHEMA,
    },
};
use qemicore_corr::mp2::Mp2Variant;
use qemicore_corr::mp2::variant::{KAPPA_RECOMMENDED, SIGMA_SQUARED_RECOMMENDED};
use qemicore_dft::functional::{
    Functional,
    b3lyp::B3lyp,
    lda::Svwn,
    pbe::{Pbe, Pbe0},
};
use qemicore_gbloch::{
    ExchangeContraction, FitScheme, Occupations, PairStorage, Settings,
    cell::MAX_K_POINTS,
    forces::{self, Stencil},
    grid::GridSettings,
    occupations::MAX_METHFESSEL_PAXTON_ORDER,
    rks::KsSettings,
    uhf::Spin,
};
use qemicore_pbc::kpoints::{Centering, MeshSpec};

use super::{FUNCTIONALS, Level, PROPERTIES, invalid, unsupported};

/// A Gaussian periodic request, validated and spelled one way.
pub(crate) struct Resolved {
    /// The canonical document: what is hashed, planned and run.
    pub spec: JobSpec,
    /// Which method.
    pub level: Level,
    /// The orbital basis, by its canonical name.
    pub basis: &'static str,
    /// The auxiliary basis, by its canonical name.
    pub auxiliary: &'static str,
    /// The lattice-sum, fit and cycle controls.
    pub settings: Settings,
    /// The quadrature of a Kohn–Sham job.
    pub ks: Option<KsSettings>,
    /// The functional of a Kohn–Sham job.
    pub functional: Option<Box<dyn Functional>>,
    /// The mesh.
    pub mesh: MeshSpec,
    /// Whether the result carries the band energies.
    pub eigenvalues: bool,
    /// The spin state of an unrestricted job; `None` for a restricted one.
    pub spin: Option<Spin>,
    /// The site moments of an unrestricted start, one per atom; `None` for
    /// the core start.
    pub initial_moments: Option<Vec<f64>>,
    /// The finite-difference stencil of a gradient job; `None` for an
    /// energy.
    pub forces: Option<Stencil>,
    /// The options of a `GTO-MP2` job; the defaults on every other.
    pub mp2: Mp2Controls,
    /// The coarser mesh of a two-mesh extrapolation; `None` for one mesh.
    pub coarse: Option<MeshSpec>,
    /// The fragment correction of a `GTO-MP2` job; `None` on every other.
    pub fragment: Option<FragmentControls>,
}

/// `cell.gaussian.fragment_correction`, resolved.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FragmentControls {
    /// The fragments, as atoms of the primitive cell numbered from zero.
    pub fragments: Vec<Vec<usize>>,
    /// The high-level solver.
    pub solver: qemicore_embed::Solver,
    /// The bath threshold.
    pub bath_threshold: f64,
    /// The bath natural orbital threshold.
    pub bno_threshold: f64,
}

impl FragmentControls {
    /// The block as the canonical document writes it: every member at the
    /// value that runs.
    fn written(&self) -> GaussianCellFragmentCorrectionSpec {
        GaussianCellFragmentCorrectionSpec {
            fragments: self
                .fragments
                .iter()
                .map(|atoms| {
                    atoms
                        .iter()
                        .map(|&atom| u32::try_from(atom + 1).unwrap_or(u32::MAX))
                        .collect()
                })
                .collect(),
            solver: Some(fragment_solver_name(self.solver).to_owned()),
            bath_threshold: Some(self.bath_threshold),
            bno_threshold: Some(self.bno_threshold),
        }
    }
}

/// How many bands per cell a `GTO-MP2` job leaves out of the correlation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Frozen {
    /// A count, from the lowest; zero correlates every band.
    Count(usize),
    /// The molecular convention summed over the atoms of the cell, which
    /// needs the structure ([`super::geometry`]).
    Conventional,
}

/// `cell.gaussian.mp2`, resolved.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Mp2Controls {
    /// The named second-order energy.
    pub variant: Mp2Variant,
    /// The frozen bands.
    pub frozen: Frozen,
    /// The correlation-fitting set of a second fit; `None` for the mean
    /// field's own fit.
    pub auxiliary: Option<&'static str>,
}

impl Mp2Controls {
    /// Conventional all-electron MP2 over the mean field's fit.
    const DEFAULT: Self = Self {
        variant: Mp2Variant::Plain,
        frozen: Frozen::Count(0),
        auxiliary: None,
    };

    /// The block as the canonical document writes it: absent when it asks
    /// for nothing the default does not do.
    fn written(&self) -> Option<GaussianCellMp2Spec> {
        if *self == Self::DEFAULT {
            return None;
        }
        let (kappa, sigma) = match self.variant {
            Mp2Variant::Kappa { kappa } => (Some(kappa), None),
            Mp2Variant::SigmaSquared { sigma } => (None, Some(sigma)),
            _ => (None, None),
        };
        Some(GaussianCellMp2Spec {
            variant: (self.variant != Mp2Variant::Plain).then(|| self.variant.name().to_owned()),
            kappa,
            sigma,
            frozen_core: match self.frozen {
                Frozen::Count(0) => None,
                Frozen::Count(n) => {
                    Some(FrozenCoreSpec::Count(u32::try_from(n).unwrap_or(u32::MAX)))
                }
                Frozen::Conventional => Some(FrozenCoreSpec::Named("conventional".into())),
            },
            auxiliary: self.auxiliary.map(str::to_owned),
        })
    }
}

impl Resolved {
    /// Whether the cell is built for an odd electron count: an unrestricted
    /// job, or one with smeared occupations.
    pub(crate) fn open(&self) -> bool {
        self.spin.is_some() || self.settings.occupations != Occupations::Fixed
    }
}

/// The names of the members in which two serialisable values differ.
fn differing(given: &impl serde::Serialize, allowed: &impl serde::Serialize) -> Vec<String> {
    let (Ok(serde_json::Value::Object(given)), Ok(serde_json::Value::Object(allowed))) =
        (serde_json::to_value(given), serde_json::to_value(allowed))
    else {
        return vec!["?".into()];
    };
    given
        .iter()
        .filter(|(key, value)| allowed.get(*key) != Some(value))
        .map(|(key, _)| key.clone())
        .collect()
}

fn top_level(spec: &JobSpec, method: &str) -> Result<()> {
    if spec.schema != JOB_SCHEMA {
        return Err(invalid("schema", "unsupported job schema"));
    }
    for (member, present, reason) in [
        (
            "embedding",
            spec.embedding.is_some(),
            "point-charge embedding of a periodic cell is not implemented",
        ),
        (
            "product",
            spec.product.is_some(),
            "reaction paths in a cell are not implemented",
        ),
        (
            "engine",
            !spec.engine.is_empty(),
            "the engine block holds the settings of the molecular SCF; the Gaussian periodic controls are cell.gaussian",
        ),
        (
            "params",
            !spec.params.is_empty(),
            "free-form options are read by nothing",
        ),
    ] {
        if present {
            return Err(unsupported(
                &format!("{member} on a Gaussian periodic cell job ({method}): {reason}"),
                "a Gaussian periodic job takes method.method, method.basis, method.functional (GTO-DFT), task.prop = \"energy\" and cell.gaussian",
            ));
        }
    }
    if spec.mol.charge != 0 {
        return Err(unsupported(
            &format!(
                "a cell of net charge {} in the Gaussian periodic engine ({method})",
                spec.mol.charge
            ),
            "a charged cell needs a compensating background and a finite-size correction, neither of which is implemented in the Gaussian Bloch route; the cell must be neutral",
        ));
    }
    if spec.mol.mult != 1 {
        return Err(unsupported(
            &format!(
                "mol.mult = {} on a Gaussian periodic cell job ({method})",
                spec.mol.mult
            ),
            "a cell's spin is per cell and is set in cell.gaussian.spin (unpaired = N_alpha - N_beta, fixed_moment), which runs the unrestricted cycle of GTO-HF or GTO-DFT; an odd electron count without it needs smearing (cell.gaussian.occupations). Leave mol.mult at 1",
        ));
    }
    Ok(())
}

/// The functional of a `GTO-DFT` job, by the name molecular jobs give it.
///
/// The four the engine is validated for are named here. Every other name the
/// molecular table knows is handed to the engine's own admission first, so a
/// meta-GGA, a range-separated hybrid and a functional with nonlocal
/// correlation are refused in the engine's words, and what passes it is
/// refused as not validated.
fn functional(spec: &JobSpec) -> Result<(&'static str, Box<dyn Functional>)> {
    if spec.method.xc.is_some() {
        return Err(unsupported(
            "method.xc on a Gaussian periodic cell job: a composed functional has not been validated in the Gaussian Bloch route",
            &format!(
                "name the functional: method.functional = one of {}",
                FUNCTIONALS.join(", ")
            ),
        ));
    }
    let name = spec.method.functional.to_ascii_uppercase();
    match name.as_str() {
        "LDA" | "SVWN" | "LSDA" => return Ok((FUNCTIONALS[0], Box::new(Svwn))),
        "PBE" => return Ok((FUNCTIONALS[1], Box::new(Pbe))),
        "PBE0" => return Ok((FUNCTIONALS[2], Box::new(Pbe0))),
        "B3LYP" => return Ok((FUNCTIONALS[3], Box::new(B3lyp))),
        "" => {
            return Err(invalid(
                "method.functional",
                &format!(
                    "a GTO-DFT cell job names its functional, one of {}; none is assumed",
                    FUNCTIONALS.join(", ")
                ),
            ));
        }
        _ => {}
    }
    let mut ignored = Vec::new();
    if let Some((_, known)) = crate::execute::select_functional(spec, &mut ignored)
        .ok()
        .flatten()
    {
        qemicore_gbloch::xc::admit(known.as_ref())?;
    }
    Err(unsupported(
        &format!("functional {name} in the Gaussian periodic engine"),
        &format!(
            "the Gaussian Bloch route is validated for method.functional = {}",
            FUNCTIONALS.join(", ")
        ),
    ))
}

/// Whether `name` is one of the vendored auxiliary fitting sets.
fn fitting_set(name: &str) -> bool {
    crate::settings::JK_FITTING_SETS.contains(&name)
        || crate::settings::RI_FITTING_SETS.contains(&name)
}

fn method(
    spec: &JobSpec,
    level: Level,
) -> Result<(&'static str, Option<(&'static str, Box<dyn Functional>)>)> {
    let m = &spec.method;
    let label = level.label();
    if m.basis.contains('[') {
        return Err(unsupported(
            &format!(
                "a basis-set ladder ({}) in the Gaussian periodic engine",
                m.basis
            ),
            "name one orbital basis; no extrapolation is implemented for a cell",
        ));
    }
    let basis = qemicore_basis::library::canonical_name(&m.basis)?;
    if fitting_set(basis) {
        return Err(invalid(
            "method.basis",
            &format!(
                "{basis} is an auxiliary fitting set, not an orbital basis; the auxiliary basis of a Gaussian cell job is cell.gaussian.auxiliary"
            ),
        ));
    }
    let functional = match level {
        Level::Ks => Some(functional(spec)?),
        Level::Hf | Level::Mp2 => {
            if !m.functional.is_empty() || m.xc.is_some() {
                return Err(invalid(
                    "method.functional",
                    &format!(
                        "{label} reads no functional and would accept and discard it; name GTO-DFT for Kohn–Sham DFT"
                    ),
                ));
            }
            None
        }
    };
    let mut allowed = MethodSpec::default();
    allowed.method.clone_from(&m.method);
    allowed.functional.clone_from(&m.functional);
    allowed.basis.clone_from(&m.basis);
    allowed.xc.clone_from(&m.xc);
    if *m != allowed {
        let member = differing(m, &allowed)
            .into_iter()
            .next()
            .unwrap_or_else(|| "?".into());
        let reason = match member.as_str() {
            "solvent" | "dielectric" | "cavity" | "smd_solvent" | "smd" | "smd_electrostatics" => {
                "implicit solvation of a periodic cell is not implemented"
            }
            "dispersion" => {
                "no periodic dispersion correction is implemented: the molecular D3 and D4 sums are not lattice sums"
            }
            "ecp" => "the Gaussian Bloch route is all-electron",
            "nuclei" => "the Gaussian Bloch route uses point nuclei",
            "frozen_core" => {
                "the frozen core of a periodic MP2 job is cell.gaussian.mp2.frozen_core, counted in bands per cell"
            }
            _ => "the Gaussian periodic engine does not read it",
        };
        return Err(unsupported(
            &format!("method.{member} on a Gaussian periodic cell job ({label}): {reason}"),
            "a Gaussian periodic job takes method.method, method.basis and, for GTO-DFT, method.functional; every other control is in cell.gaussian",
        ));
    }
    Ok((basis, functional))
}

fn task(spec: &JobSpec, level: Level) -> Result<()> {
    let label = level.label();
    let t = &spec.task;
    if t.prop == "gradient" && level == Level::Mp2 {
        return Err(unsupported(
            "task.prop = \"gradient\" on GTO-MP2: no periodic MP2 forces, analytic or finite-difference, are implemented",
            "finite-difference forces are offered for GTO-HF and GTO-DFT; ask for the GTO-MP2 energy",
        ));
    }
    if !PROPERTIES.contains(&t.prop.as_str()) {
        let reason = match t.prop.as_str() {
            "stress" => {
                "no stress tensor, analytic or finite-difference, is implemented in the Gaussian Bloch route"
            }
            "optimize" | "saddle" | "frequencies" | "phonons" | "irc" | "neb" | "dynamics" => {
                "the Gaussian Bloch route has finite-difference forces (task.prop = \"gradient\") but no optimizer, Hessian or dynamics driver, and no stress"
            }
            "bands" | "dos" | "downfold" => {
                "it is a property of the plane-wave engine (method.method = \"PW-DFT\")"
            }
            _ => "it is not a property of the Gaussian periodic engine",
        };
        return Err(unsupported(
            &format!(
                "task.prop = {:?} on a Gaussian periodic cell job ({label}): {reason}",
                t.prop
            ),
            "the Gaussian periodic engine computes task.prop = \"energy\", the energy per unit cell, and for GTO-HF and GTO-DFT task.prop = \"gradient\", finite-difference forces",
        ));
    }
    if let Some(target) = &t.target {
        return Err(unsupported(
            &format!("task.target = {target:?} on a Gaussian periodic cell job ({label})"),
            "no measured ladder of basis, k-mesh or thresholds exists for the Gaussian periodic engine, so no target can be held; pin the mesh and the thresholds in cell.gaussian",
        ));
    }
    let mut allowed = TaskSpec::default();
    allowed.prop.clone_from(&t.prop);
    allowed.intent.clone_from(&t.intent);
    allowed.experiment.clone_from(&t.experiment);
    if *t != allowed {
        let member = differing(t, &allowed)
            .into_iter()
            .next()
            .unwrap_or_else(|| "?".into());
        return Err(unsupported(
            &format!(
                "task.{member} on a Gaussian periodic cell job ({label}): it is a molecular control the Gaussian periodic engine does not read"
            ),
            "a Gaussian periodic job takes task.prop (\"energy\" or \"gradient\"), task.intent and task.experiment",
        ));
    }
    Ok(())
}

fn cell_members(cell: &CellSpec, label: &str) -> Result<()> {
    if cell.periodic != [true; 3] {
        return Err(unsupported(
            &format!("a slab, wire or isolated cell in the Gaussian periodic engine ({label})"),
            "the Coulomb lattice sums of the Gaussian Bloch route are implemented for three periodic directions only; a slab runs on the plane-wave engine (method.method = \"PW-DFT\")",
        ));
    }
    for (member, present) in [
        ("charges_e", !cell.charges_e.is_empty()),
        ("ewald", cell.ewald.is_some()),
        ("bader", cell.bader.is_some()),
        ("symmetry", cell.symmetry.is_some()),
        ("automatic_symmetry", cell.automatic_symmetry.is_some()),
        ("kmesh", cell.kmesh.is_some()),
        ("plane_wave", cell.plane_wave.is_some()),
        ("bands", cell.bands.is_some()),
        ("dos", cell.dos.is_some()),
        ("ladder", cell.ladder.is_some()),
        ("wannier", cell.wannier.is_some()),
        ("downfold", cell.downfold.is_some()),
        ("relax", cell.relax.is_some()),
        ("phonons", cell.phonons.is_some()),
        ("budget", cell.budget.is_some()),
    ] {
        if present {
            return Err(invalid(
                &format!("cell.{member}"),
                &format!(
                    "not read by a Gaussian periodic cell job ({label}), which would accept and discard it; its controls are cell.gaussian"
                ),
            ));
        }
    }
    Ok(())
}

fn auxiliary(block: &GaussianCellSpec) -> Result<&'static str> {
    let given = block
        .auxiliary
        .as_deref()
        .unwrap_or(crate::settings::JK_FITTING_SETS[0]);
    let name = qemicore_basis::library::canonical_name(given)?;
    if crate::settings::RI_FITTING_SETS.contains(&name) {
        return Err(unsupported(
            &format!(
                "a correlation-fitting auxiliary set ({name}) in the Gaussian periodic engine (cell.gaussian.auxiliary)"
            ),
            &format!(
                "the one auxiliary basis of the cell fits the Coulomb and exchange terms of the mean field, and MP2 reads the same tensors; a set fitted for correlation energies fits a Fock matrix badly. Use {}",
                crate::settings::JK_FITTING_SETS.join(" or ")
            ),
        ));
    }
    if !crate::settings::JK_FITTING_SETS.contains(&name) {
        return Err(unsupported(
            &format!(
                "{name} as the auxiliary basis of the Gaussian periodic engine (cell.gaussian.auxiliary)"
            ),
            &format!(
                "the fit needs a set designed for Coulomb and exchange; this build vendors {}",
                crate::settings::JK_FITTING_SETS.join(", ")
            ),
        ));
    }
    Ok(name)
}

/// The engine's own range check, with the fields named as the job names them.
fn validated(settings: Settings) -> Result<Settings> {
    settings.validate().map_err(|error| match error {
        QError::InvalidInput { field, message } => QError::InvalidInput {
            field: field.replace("gbloch.", "cell.gaussian."),
            message,
        },
        other => other,
    })?;
    Ok(settings)
}

fn grid(spec: GaussianCellGridSpec, field: &str) -> Result<GridSettings> {
    if spec.radial == 0 || spec.angular_degree == 0 {
        return Err(invalid(
            field,
            "a quadrature needs at least one radial shell and an angular degree of at least one",
        ));
    }
    Ok(GridSettings {
        radial: spec.radial as usize,
        angular_degree: spec.angular_degree,
        prune: true,
    })
}

#[allow(clippy::cast_possible_truncation)] // The engine's default grid is far below 2^32.
fn written(grid: GridSettings) -> GaussianCellGridSpec {
    GaussianCellGridSpec {
        radial: grid.radial as u32,
        angular_degree: grid.angular_degree,
    }
}

/// The occupations `cell.gaussian.occupations` names, refused by name where
/// the engine has none.
fn occupations(block: &GaussianCellSpec, level: Level) -> Result<Occupations> {
    let Some(given) = block.occupations else {
        return Ok(Occupations::Fixed);
    };
    let field = "cell.gaussian.occupations.width_ha";
    let order_field = "cell.gaussian.occupations.order";
    match (given.kind, given.order) {
        (PlaneWaveSmearing::MethfesselPaxton, None) => {
            return Err(invalid(
                order_field,
                &format!(
                    "Methfessel-Paxton smearing names its order, 1 to {MAX_METHFESSEL_PAXTON_ORDER}; none is assumed (order 0 is gaussian smearing)"
                ),
            ));
        }
        (PlaneWaveSmearing::MethfesselPaxton, Some(_)) | (_, None) => {}
        (_, Some(_)) => {
            return Err(invalid(
                order_field,
                "an order is read by methfessel_paxton smearing only; remove it",
            ));
        }
    }
    let scheme = match (given.kind, given.width_ha) {
        (PlaneWaveSmearing::Fixed, None) => return Ok(Occupations::Fixed),
        (PlaneWaveSmearing::Fixed, Some(_)) => {
            return Err(invalid(
                field,
                "fixed occupations have no width; remove it or name a smearing",
            ));
        }
        (_, None) => {
            return Err(invalid(
                field,
                "a smearing needs its width in Hartree; none is assumed",
            ));
        }
        (PlaneWaveSmearing::FermiDirac, Some(width)) => Occupations::FermiDirac { width },
        (PlaneWaveSmearing::Gaussian, Some(width)) => Occupations::Gaussian { width },
        (PlaneWaveSmearing::MethfesselPaxton, Some(width)) => Occupations::MethfesselPaxton {
            order: given.order.unwrap_or(0),
            width,
        },
        (PlaneWaveSmearing::Cold, Some(width)) => Occupations::Cold { width },
    };
    if level == Level::Mp2 {
        return Err(unsupported(
            &format!(
                "{} smearing on GTO-MP2 (cell.gaussian.occupations)",
                scheme.name()
            ),
            "the periodic MP2 energy is defined for integer occupations and a gap; smear the GTO-HF or GTO-DFT state, or use fixed occupations on an insulator",
        ));
    }
    scheme.validate().map_err(|error| match error {
        QError::InvalidInput {
            field: engine,
            message,
        } => invalid(
            if engine == "gbloch.occupations.order" {
                order_field
            } else {
                field
            },
            &message,
        ),
        other => other,
    })?;
    Ok(scheme)
}

/// The spin state `cell.gaussian.spin` names.
fn spin(block: &GaussianCellSpec, level: Level, scheme: Occupations) -> Result<Option<Spin>> {
    let Some(given) = block.spin else {
        return Ok(None);
    };
    if level == Level::Mp2 {
        return Err(unsupported(
            "cell.gaussian.spin on GTO-MP2: unrestricted periodic MP2 is not implemented",
            "run the unrestricted state as GTO-HF or GTO-DFT, or drop cell.gaussian.spin",
        ));
    }
    let fixed_moment = given.fixed_moment.unwrap_or(true);
    if !fixed_moment && scheme == Occupations::Fixed {
        return Err(invalid(
            "cell.gaussian.spin.fixed_moment",
            "fixed occupations hold the moment; a free moment needs smearing (cell.gaussian.occupations)",
        ));
    }
    Ok(Some(Spin {
        unpaired: given.unpaired,
        fixed_moment,
    }))
}

/// Validate a Gaussian periodic request and spell it one way.
///
/// # Errors
/// Every refusal of the Gaussian door that follows from the document alone.
#[allow(clippy::too_many_lines)] // The door in order: the document, the method, the block.
pub(crate) fn resolve(spec: &JobSpec, level: Level) -> Result<Resolved> {
    let label = level.label();
    top_level(spec, label)?;
    let cell = spec.cell.as_ref().ok_or_else(|| {
        unsupported(
            &format!(
                "method.method = {label:?} without a [cell] block: the Gaussian periodic engine computes periodic cells"
            ),
            "add the cell block with cell.periodic and cell.gaussian, and give the structure as CIF or POSCAR",
        )
    })?;
    let format = super::super::input_format(spec, cell)?;
    let (basis, functional) = method(spec, level)?;
    task(spec, level)?;
    cell_members(cell, label)?;
    let block = cell.gaussian.as_ref().ok_or_else(|| {
        invalid(
            "cell.gaussian",
            &format!("a {label} job needs cell.gaussian with its kmesh: the mesh has no default"),
        )
    })?;
    let divisions = block.kmesh;
    let points = divisions
        .iter()
        .try_fold(1_usize, |total, n| total.checked_mul(*n as usize));
    if divisions.contains(&0) || points.is_none_or(|n| n > MAX_K_POINTS) {
        return Err(invalid(
            "cell.gaussian.kmesh",
            &format!(
                "every division at least 1 and at most {MAX_K_POINTS} k-points in all: the fitted tensors are stored for every ordered pair of k-points"
            ),
        ));
    }
    let auxiliary = auxiliary(block)?;
    let defaults = Settings::default();
    let fit = fit(spec, block)?;
    let settings = validated(Settings {
        fit,
        eta: block.eta.unwrap_or(defaults.eta),
        pair_threshold: block.pair_threshold.unwrap_or(defaults.pair_threshold),
        short_range_threshold: block
            .short_range_threshold
            .unwrap_or(defaults.short_range_threshold),
        reciprocal_threshold: block
            .reciprocal_threshold
            .unwrap_or(defaults.reciprocal_threshold),
        metric_threshold: block.metric_threshold.unwrap_or(defaults.metric_threshold),
        linear_dependency_threshold: block
            .linear_dependency_threshold
            .unwrap_or(defaults.linear_dependency_threshold),
        convergence: block.convergence.unwrap_or(defaults.convergence),
        max_iterations: block.max_iterations.unwrap_or(defaults.max_iterations),
        occupations: occupations(block, level)?,
        exchange_contraction: exchange_contraction(block, functional.as_ref(), label)?,
        pair_storage: pair_storage(spec, block)?,
        ..defaults
    })?;
    let spin = spin(block, level, settings.occupations)?;
    let initial_moments = initial_moments(block, spin)?;
    let forces = stencil(spec, block)?;
    let mp2 = mp2_controls(block, level)?;
    let coarse = coarse_mesh(
        spec,
        block,
        label,
        functional.as_ref(),
        settings.occupations,
    )?;
    let fragment = fragment_correction(block, level, &settings, &mp2, coarse.is_some())?;
    let ks = match level {
        Level::Ks => {
            let defaults = KsSettings::default();
            let cycle = block
                .grid
                .map(|g| grid(g, "cell.gaussian.grid"))
                .transpose()?
                .unwrap_or(defaults.grid);
            let reference = block
                .reference_grid
                .map(|g| grid(g, "cell.gaussian.reference_grid"))
                .transpose()?;
            if reference == Some(cycle) {
                return Err(invalid(
                    "cell.gaussian.reference_grid",
                    "the reference grid is the grid of the cycle and would measure nothing; name a different one",
                ));
            }
            Some(KsSettings {
                grid: cycle,
                reference_grid: reference,
                ..defaults
            })
        }
        Level::Hf | Level::Mp2 => {
            for (member, present) in [
                ("grid", block.grid.is_some()),
                ("reference_grid", block.reference_grid.is_some()),
            ] {
                if present {
                    return Err(invalid(
                        &format!("cell.gaussian.{member}"),
                        &format!(
                            "a quadrature is read by GTO-DFT only; {label} would accept and discard it"
                        ),
                    ));
                }
            }
            None
        }
    };
    let eigenvalues = block.eigenvalues.unwrap_or(true);

    let mut canonical = spec.clone();
    canonical.method.method = label.into();
    canonical.method.basis = basis.into();
    canonical.method.functional = functional
        .as_ref()
        .map_or_else(String::new, |(name, _)| (*name).to_owned());
    canonical.mol.format = Some(format);
    // Provenance does not fork the computation identity, as on every path.
    canonical.task.intent = None;
    canonical.task.experiment = None;
    let resolved_cell = canonical
        .cell
        .as_mut()
        .expect("the cell was read from this document");
    if let Some(name) = resolved_cell.cif_block.as_mut() {
        name.make_ascii_lowercase();
    }
    resolved_cell.gaussian = Some(GaussianCellSpec {
        kmesh: divisions,
        auxiliary: Some(auxiliary.to_owned()),
        // The range-separated fit does not read the exponent, and refuses
        // it; every other job writes it as it always has.
        eta: (settings.fit == FitScheme::Compensated).then_some(settings.eta),
        pair_threshold: Some(settings.pair_threshold),
        short_range_threshold: Some(settings.short_range_threshold),
        reciprocal_threshold: Some(settings.reciprocal_threshold),
        metric_threshold: Some(settings.metric_threshold),
        linear_dependency_threshold: Some(settings.linear_dependency_threshold),
        convergence: Some(settings.convergence),
        max_iterations: Some(settings.max_iterations),
        grid: ks.map(|k| written(k.grid)),
        reference_grid: ks.and_then(|k| k.reference_grid.map(written)),
        eigenvalues: Some(eigenvalues),
        // Written only when they are not the defaults, so that the identity
        // of every restricted job with fixed occupations is what it was.
        occupations: match settings.occupations {
            Occupations::Fixed => None,
            Occupations::FermiDirac { width } => Some(PlaneWaveOccupationsSpec {
                kind: PlaneWaveSmearing::FermiDirac,
                width_ha: Some(width),
                order: None,
            }),
            Occupations::Gaussian { width } => Some(PlaneWaveOccupationsSpec {
                kind: PlaneWaveSmearing::Gaussian,
                width_ha: Some(width),
                order: None,
            }),
            Occupations::MethfesselPaxton { order, width } => Some(PlaneWaveOccupationsSpec {
                kind: PlaneWaveSmearing::MethfesselPaxton,
                width_ha: Some(width),
                order: Some(order),
            }),
            Occupations::Cold { width } => Some(PlaneWaveOccupationsSpec {
                kind: PlaneWaveSmearing::Cold,
                width_ha: Some(width),
                order: None,
            }),
        },
        spin: spin.map(|s| GaussianCellSpinSpec {
            unpaired: s.unpaired,
            fixed_moment: Some(s.fixed_moment),
        }),
        // Both written only when given, so that no energy job's identity
        // moves: the moments as stated, the stencil resolved.
        initial_moments: initial_moments.clone(),
        forces: forces.map(|s| GaussianCellForcesSpec {
            step_bohr: Some(s.step),
            richardson: Some(s.richardson),
        }),
        // Written only when it names the orbital contraction: `density` and
        // the member left out are one job, with the identity it had before
        // the member existed.
        exchange_contraction: (settings.exchange_contraction == ExchangeContraction::Orbitals)
            .then(|| EXCHANGE_CONTRACTIONS[1].0.to_owned()),
        // Written only when it names the lean storage, for the same reason.
        pair_storage: (settings.pair_storage == PairStorage::Unique)
            .then(|| PAIR_STORAGES[1].0.to_owned()),
        // Written only for the range-separated fit, with the parameter it
        // resolved to.
        fit: matches!(settings.fit, FitScheme::RangeSeparated { .. })
            .then(|| FIT_SCHEMES[1].to_owned()),
        fit_omega: match settings.fit {
            FitScheme::Compensated => None,
            FitScheme::RangeSeparated { omega } => Some(omega),
        },
        // Both written only when they ask for something: a job without them
        // is the job it was before they existed.
        mp2: mp2.written(),
        finite_size: coarse.map(|coarse_kmesh| GaussianCellFiniteSizeSpec { coarse_kmesh }),
        // Written whole, resolved, and only by the job that asks for it.
        fragment_correction: fragment.as_ref().map(FragmentControls::written),
    });
    Ok(Resolved {
        spec: canonical,
        level,
        basis,
        auxiliary,
        settings,
        ks,
        functional: functional.map(|(_, f)| f),
        mesh: MeshSpec {
            divisions,
            centering: Centering::Gamma,
            half_shift: [false; 3],
        },
        eigenvalues,
        spin,
        initial_moments,
        forces,
        mp2,
        coarse: coarse.map(|divisions| MeshSpec {
            divisions,
            centering: Centering::Gamma,
            half_shift: [false; 3],
        }),
        fragment,
    })
}

/// The member of the fragment correction.
pub(crate) const FRAGMENT_FIELD: &str = "cell.gaussian.fragment_correction";

/// The spellings of its high-level solver.
pub(crate) const FRAGMENT_SOLVERS: [(&str, qemicore_embed::Solver); 2] = [
    ("ccsd(t)", qemicore_embed::Solver::CcsdT),
    ("ccsd", qemicore_embed::Solver::Ccsd),
];

fn fragment_solver_name(solver: qemicore_embed::Solver) -> &'static str {
    FRAGMENT_SOLVERS
        .iter()
        .find(|(_, candidate)| *candidate == solver)
        .map_or(FRAGMENT_SOLVERS[0].0, |(name, _)| name)
}

/// The fragments a job lists, as atoms of the primitive cell numbered from
/// zero: at least one fragment, each holding at least one atom, numbered
/// from one, none twice. That they are the atoms of the cell is the
/// structure's to say ([`super::structure`]).
fn fragment_atoms(given: &[Vec<u32>]) -> Result<Vec<Vec<usize>>> {
    let field = format!("{FRAGMENT_FIELD}.fragments");
    if given.is_empty() {
        return Err(invalid(
            &field,
            "the fragments have no default: list the atoms of the primitive cell, numbered from \
             one, as one or more disjoint fragments that together hold every atom ([[1, 2]] is \
             one fragment of a two-atom cell)",
        ));
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut fragments = Vec::with_capacity(given.len());
    for (index, atoms) in given.iter().enumerate() {
        if atoms.is_empty() {
            return Err(invalid(
                &format!("{field}[{index}]"),
                "a fragment holds at least one atom",
            ));
        }
        let mut fragment = Vec::with_capacity(atoms.len());
        for &atom in atoms {
            if atom == 0 {
                return Err(invalid(
                    &format!("{field}[{index}]"),
                    "atoms are numbered from one",
                ));
            }
            if !seen.insert(atom) {
                return Err(invalid(
                    &format!("{field}[{index}]"),
                    &format!("atom {atom} is in more than one fragment, or twice in one"),
                ));
            }
            fragment.push(atom as usize - 1);
        }
        fragment.sort_unstable();
        fragments.push(fragment);
    }
    Ok(fragments)
}

/// `cell.gaussian.fragment_correction`: the fragments, the solver and the
/// two thresholds of `qemicore_embed::periodic_sie`. Absent is no
/// correction. What follows from the document alone is refused here, each
/// under the member's name: another method than `GTO-MP2`; a named MP2
/// variant, a frozen core or a second fit (the fragment's MP2 is
/// conventional, all-electron, over the mean field's fit, and the composite
/// subtracts like from like); the lean pair storage and the range-separated
/// fit, which the fold was not measured on; and a two-mesh extrapolation.
/// What needs the structure — the size of the supercell, the atoms of the
/// cell — is refused by [`super::structure`].
fn fragment_correction(
    block: &GaussianCellSpec,
    level: Level,
    settings: &Settings,
    mp2: &Mp2Controls,
    two_meshes: bool,
) -> Result<Option<FragmentControls>> {
    let Some(given) = block.fragment_correction.as_ref() else {
        return Ok(None);
    };
    let refuse = |message: &str| Err(invalid(FRAGMENT_FIELD, message));
    if level != Level::Mp2 {
        return refuse(&format!(
            "the fragment correction is added to the periodic MP2 energy and is read by GTO-MP2 \
             only; {} would accept and discard it",
            level.label()
        ));
    }
    if *mp2 != Mp2Controls::DEFAULT {
        return refuse(
            "cell.gaussian.mp2 beside the fragment correction: the composite subtracts the \
             fragments' conventional all-electron MP2 over the mean field's fit from their \
             coupled-cluster energy and adds the difference to the same MP2 on the mesh; a named \
             variant, a frozen core or a second fit would subtract unlike from like. Drop \
             cell.gaussian.mp2 or the correction",
        );
    }
    if settings.pair_storage == PairStorage::Unique {
        return refuse(
            "cell.gaussian.pair_storage = \"unique\" with the fragment correction: the fold to \
             the supercell was measured on the stored tensors of every k-pair only; drop one of \
             the two",
        );
    }
    if matches!(settings.fit, FitScheme::RangeSeparated { .. }) {
        return refuse(
            "cell.gaussian.fit = \"range_separated\" with the fragment correction: the fold to \
             the supercell was measured on the compensated fit only; drop one of the two",
        );
    }
    if two_meshes {
        return refuse(
            "cell.gaussian.finite_size with the fragment correction: the correction is that of \
             one mesh's supercell and has no extrapolation of its own; drop one of the two",
        );
    }
    let solver = match given.solver.as_deref() {
        None => FRAGMENT_SOLVERS[0].1,
        Some(name) => FRAGMENT_SOLVERS
            .iter()
            .find(|(spelling, _)| spelling.eq_ignore_ascii_case(name.trim()))
            .map(|(_, solver)| *solver)
            .ok_or_else(|| {
                invalid(
                    &format!("{FRAGMENT_FIELD}.solver"),
                    &format!(
                        "expected \"ccsd(t)\" or \"ccsd\" (with MP2 the correction is zero by \
                         construction); got {name:?}"
                    ),
                )
            })?,
    };
    let defaults = qemicore_embed::periodic_sie::Settings::default();
    let bath_threshold = given.bath_threshold.unwrap_or(defaults.bath_threshold);
    if !(bath_threshold.is_finite() && bath_threshold > 0.0 && bath_threshold <= 0.1) {
        return Err(invalid(
            &format!("{FRAGMENT_FIELD}.bath_threshold"),
            &format!("the bath threshold must lie in (0, 0.1]; got {bath_threshold:e}"),
        ));
    }
    let bno_threshold = given.bno_threshold.unwrap_or(defaults.bno_threshold);
    if !(bno_threshold.is_finite() && (0.0..=1.0).contains(&bno_threshold)) {
        return Err(invalid(
            &format!("{FRAGMENT_FIELD}.bno_threshold"),
            &format!(
                "the bath natural orbital threshold must lie in [0, 1]; got {bno_threshold:e}"
            ),
        ));
    }
    let fragments = fragment_atoms(&given.fragments)?;
    Ok(Some(FragmentControls {
        fragments,
        solver,
        bath_threshold,
        bno_threshold,
    }))
}

/// The spellings `cell.gaussian.mp2.variant` takes: conventional MP2 and the
/// molecular variants' method names.
pub(crate) const MP2_VARIANTS: [&str; 5] = [
    "MP2",
    crate::mp2_variants::METHODS[0],
    crate::mp2_variants::METHODS[1],
    crate::mp2_variants::METHODS[2],
    crate::mp2_variants::METHODS[3],
];

/// `cell.gaussian.mp2`: the variant, the frozen bands and the correlation
/// fit of a `GTO-MP2` job. Refused on every other method, which would accept
/// and discard it.
fn mp2_controls(block: &GaussianCellSpec, level: Level) -> Result<Mp2Controls> {
    let Some(given) = block.mp2.as_ref() else {
        return Ok(Mp2Controls::DEFAULT);
    };
    if level != Level::Mp2 {
        return Err(invalid(
            "cell.gaussian.mp2",
            &format!(
                "the options of the second-order energy are read by GTO-MP2 only; {} would accept and discard them",
                level.label()
            ),
        ));
    }
    let field = "cell.gaussian.mp2.variant";
    let name = given.variant.as_deref().unwrap_or(MP2_VARIANTS[0]).trim();
    let spelled = if name.eq_ignore_ascii_case(MP2_VARIANTS[0]) {
        MP2_VARIANTS[0]
    } else {
        crate::mp2_variants::canonical_name(name).ok_or_else(|| {
            invalid(
                field,
                &format!("expected one of {}; got {name:?}", MP2_VARIANTS.join(", ")),
            )
        })?
    };
    let unread = |member: &str, reader: &str| {
        Err(invalid(
            &format!("cell.gaussian.mp2.{member}"),
            &format!(
                "`{member}` is the strength of {reader} and cell.gaussian.mp2.variant = {spelled:?} does not read it; a setting accepted and discarded is refused"
            ),
        ))
    };
    let kappa_name = MP2_VARIANTS[3];
    let sigma_name = MP2_VARIANTS[4];
    if given.kappa.is_some() && spelled != kappa_name {
        return unread("kappa", kappa_name);
    }
    if given.sigma.is_some() && spelled != sigma_name {
        return unread("sigma", sigma_name);
    }
    let variant = if spelled == MP2_VARIANTS[1] {
        Mp2Variant::Scs
    } else if spelled == MP2_VARIANTS[2] {
        Mp2Variant::Sos
    } else if spelled == kappa_name {
        Mp2Variant::Kappa {
            kappa: given.kappa.unwrap_or(KAPPA_RECOMMENDED),
        }
    } else if spelled == sigma_name {
        Mp2Variant::SigmaSquared {
            sigma: given.sigma.unwrap_or(SIGMA_SQUARED_RECOMMENDED),
        }
    } else {
        Mp2Variant::Plain
    };
    variant.validate().map_err(|error| match error {
        QError::InvalidInput { message, .. } => invalid("cell.gaussian.mp2", &message),
        other => other,
    })?;
    let frozen = match given.frozen_core.as_ref() {
        None => Frozen::Count(0),
        Some(FrozenCoreSpec::Count(n)) => Frozen::Count(*n as usize),
        Some(FrozenCoreSpec::Named(name)) => match name.trim().to_ascii_lowercase().as_str() {
            "none" => Frozen::Count(0),
            "conventional" => Frozen::Conventional,
            _ => {
                return Err(invalid(
                    "cell.gaussian.mp2.frozen_core",
                    &format!(
                        "expected a count of bands per cell, \"none\" or \"conventional\"; got {name:?}"
                    ),
                ));
            }
        },
    };
    let auxiliary = given
        .auxiliary
        .as_deref()
        .map(|given| {
            let name = qemicore_basis::library::canonical_name(given)?;
            if crate::settings::RI_FITTING_SETS.contains(&name) {
                return Ok(name);
            }
            Err(unsupported(
                &format!(
                    "{name} as the correlation-fitting set of a GTO-MP2 job (cell.gaussian.mp2.auxiliary)"
                ),
                &format!(
                    "the member names a second fit, over a set designed for correlation integrals, beside the mean field's (cell.gaussian.auxiliary); this build vendors {}. Leave it out to read the mean field's fit",
                    crate::settings::RI_FITTING_SETS.join(", ")
                ),
            ))
        })
        .transpose()?;
    Ok(Mp2Controls {
        variant,
        frozen,
        auxiliary,
    })
}

/// `cell.gaussian.finite_size`: the coarser mesh of a two-mesh `1/N_k`
/// extrapolation. Refused, by name, wherever that law does not describe the
/// mesh error: a functional without exact exchange, smeared occupations, and
/// a pair of meshes that fold to supercells of different shapes; and on a
/// gradient, which no extrapolation is defined for.
fn coarse_mesh(
    spec: &JobSpec,
    block: &GaussianCellSpec,
    label: &str,
    functional: Option<&(&'static str, Box<dyn Functional>)>,
    scheme: Occupations,
) -> Result<Option<[u32; 3]>> {
    let Some(given) = block.finite_size else {
        return Ok(None);
    };
    let what = "the two-mesh 1/N_k extrapolation (cell.gaussian.finite_size)";
    if spec.task.prop != "energy" {
        return Err(unsupported(
            &format!("{what} with task.prop = {:?}", spec.task.prop),
            "the extrapolation is of the energy per cell; forces on two meshes are not extrapolated. Drop cell.gaussian.finite_size or ask for the energy",
        ));
    }
    if let Some((name, definition)) = functional
        && definition.exact_exchange() == 0.0
    {
        return Err(unsupported(
            &format!("{what} on {label} with the functional {name}, which has no exact exchange"),
            "the 1/N_k law is that of exact exchange and of the second-order energy; the mesh error of an insulator with a semilocal functional falls faster than any power of 1/N_k, and a linear extrapolation would overshoot. Compare two meshes directly, or use a hybrid, GTO-HF or GTO-MP2",
        ));
    }
    if scheme != Occupations::Fixed {
        return Err(unsupported(
            &format!("{what} with {} smearing", scheme.name()),
            "the 1/N_k law is stated for an insulator with integer occupations; the mesh error of a smeared state follows the Fermi surface. Use fixed occupations, or converge the mesh directly",
        ));
    }
    qemicore_gbloch::finite_size::admit(given.coarse_kmesh, block.kmesh).map_err(|error| {
        match error {
            QError::InvalidInput { message, .. } => invalid(
                "cell.gaussian.finite_size.coarse_kmesh",
                &format!("{message} (the coarse mesh first, cell.gaussian.kmesh second)"),
            ),
            other => other,
        }
    })?;
    Ok(Some(given.coarse_kmesh))
}

/// The spellings of [`ExchangeContraction`].
pub(crate) const EXCHANGE_CONTRACTIONS: [(&str, ExchangeContraction); 2] = [
    ("density", ExchangeContraction::Density),
    ("orbitals", ExchangeContraction::Orbitals),
];

/// `cell.gaussian.exchange_contraction`: how the fitted exchange matrix is
/// contracted. Absent is the density form. The orbital form is refused on a
/// functional without exact exchange, which builds no exchange matrix and
/// would accept and discard the member.
fn exchange_contraction(
    block: &GaussianCellSpec,
    functional: Option<&(&'static str, Box<dyn Functional>)>,
    label: &str,
) -> Result<ExchangeContraction> {
    let Some(name) = block.exchange_contraction.as_deref() else {
        return Ok(ExchangeContraction::Density);
    };
    let contraction = EXCHANGE_CONTRACTIONS
        .iter()
        .find(|(spelling, _)| spelling.eq_ignore_ascii_case(name))
        .map(|(_, contraction)| *contraction)
        .ok_or_else(|| {
            invalid(
                "cell.gaussian.exchange_contraction",
                &format!("expected \"density\" or \"orbitals\"; got {name:?}"),
            )
        })?;
    if contraction == ExchangeContraction::Orbitals
        && let Some((functional, definition)) = functional
        && definition.exact_exchange() == 0.0
    {
        return Err(invalid(
            "cell.gaussian.exchange_contraction",
            &format!(
                "{label} with the functional {functional} builds no exchange matrix: the orbital \
                 contraction would be accepted and discarded; drop the member"
            ),
        ));
    }
    Ok(contraction)
}

/// The spellings of [`PairStorage`].
pub(crate) const PAIR_STORAGES: [(&str, PairStorage); 2] = [
    ("every", PairStorage::Every),
    ("unique", PairStorage::Unique),
];

/// `cell.gaussian.pair_storage`: which fitted k-pair tensors are kept.
/// Absent is every pair. One tensor per set of related pairs is refused on a
/// gradient job: the finite-difference forces were never measured on it.
fn pair_storage(spec: &JobSpec, block: &GaussianCellSpec) -> Result<PairStorage> {
    let Some(name) = block.pair_storage.as_deref() else {
        return Ok(PairStorage::Every);
    };
    let storage = PAIR_STORAGES
        .iter()
        .find(|(spelling, _)| spelling.eq_ignore_ascii_case(name))
        .map(|(_, storage)| *storage)
        .ok_or_else(|| {
            invalid(
                "cell.gaussian.pair_storage",
                &format!("expected \"every\" or \"unique\"; got {name:?}"),
            )
        })?;
    if storage == PairStorage::Unique && spec.task.prop == "gradient" {
        return Err(invalid(
            "cell.gaussian.pair_storage",
            "task.prop = \"gradient\" with one tensor per set of related k-pairs: the \
             finite-difference forces were not measured on the rebuilt tensors; drop the member \
             or ask for the energy",
        ));
    }
    Ok(storage)
}

/// The spellings of `cell.gaussian.fit`: [`FitScheme::Compensated`] and
/// [`FitScheme::RangeSeparated`].
pub(crate) const FIT_SCHEMES: [&str; 2] = ["compensated", "range_separated"];

/// The allowed range of `cell.gaussian.fit_omega`, in Bohr⁻¹: the engine's
/// own (`Settings::validate`).
pub(crate) const FIT_OMEGA_RANGE: [f64; 2] = [0.1, 3.0];

/// `cell.gaussian.fit` and `cell.gaussian.fit_omega`: how the Coulomb
/// interaction of the fit is divided. Absent is the compensated fit. The
/// range-separated fit is refused on a gradient job, whose finite-difference
/// forces were never measured on it; with a second quadrature, whose
/// measurement belongs to the engine's entry point that does not return the
/// fit's cutoffs; and with an explicit `eta`, which it does not read.
fn fit(spec: &JobSpec, block: &GaussianCellSpec) -> Result<FitScheme> {
    let separated = match block.fit.as_deref() {
        None => false,
        Some(name) if name.eq_ignore_ascii_case(FIT_SCHEMES[0]) => false,
        Some(name) if name.eq_ignore_ascii_case(FIT_SCHEMES[1]) => true,
        Some(name) => {
            return Err(invalid(
                "cell.gaussian.fit",
                &format!("expected \"compensated\" or \"range_separated\"; got {name:?}"),
            ));
        }
    };
    if !separated {
        if block.fit_omega.is_some() {
            return Err(invalid(
                "cell.gaussian.fit_omega",
                "the range-separation parameter is read by cell.gaussian.fit = \
                 \"range_separated\" only; remove it or name that fit",
            ));
        }
        return Ok(FitScheme::Compensated);
    }
    if spec.task.prop == "gradient" {
        return Err(invalid(
            "cell.gaussian.fit",
            "task.prop = \"gradient\" with the range-separated fit: the finite-difference \
             forces were not measured on it; drop the member or ask for the energy",
        ));
    }
    if block.reference_grid.is_some() {
        return Err(invalid(
            "cell.gaussian.fit",
            "cell.gaussian.reference_grid with the range-separated fit: the second quadrature \
             is measured by the engine's own entry point, which does not return the fit's \
             cutoffs; drop one of the two",
        ));
    }
    if block.eta.is_some() {
        return Err(invalid(
            "cell.gaussian.eta",
            "the range-separated fit does not read the exponent of the compensating \
             Gaussians; remove it (cell.gaussian.fit_omega is its parameter)",
        ));
    }
    let omega = block.fit_omega.unwrap_or(FitScheme::DEFAULT_OMEGA);
    if !(omega.is_finite() && (FIT_OMEGA_RANGE[0]..=FIT_OMEGA_RANGE[1]).contains(&omega)) {
        return Err(invalid(
            "cell.gaussian.fit_omega",
            &format!(
                "the range-separation parameter must be between {} and {} Bohr^-1, got {omega:e}",
                FIT_OMEGA_RANGE[0], FIT_OMEGA_RANGE[1]
            ),
        ));
    }
    Ok(FitScheme::RangeSeparated { omega })
}

/// The site moments of an unrestricted start, as given. Their count, range
/// and sum need the structure and are checked by [`super::geometry`].
fn initial_moments(block: &GaussianCellSpec, spin: Option<Spin>) -> Result<Option<Vec<f64>>> {
    let Some(moments) = block.initial_moments.as_ref() else {
        return Ok(None);
    };
    if spin.is_none() {
        return Err(invalid(
            "cell.gaussian.initial_moments",
            "site moments start an unrestricted cycle; name the spin state in cell.gaussian.spin (unpaired = 0 for an antiferromagnet)",
        ));
    }
    if moments.is_empty() {
        return Err(invalid(
            "cell.gaussian.initial_moments",
            "give one moment per atom of the cell, or leave the member out for the core start",
        ));
    }
    if let Some(index) = moments.iter().position(|m| !m.is_finite()) {
        return Err(invalid(
            "cell.gaussian.initial_moments",
            &format!("the moment of atom {index} is not finite"),
        ));
    }
    Ok(Some(moments.clone()))
}

/// The stencil of a gradient job, and the convergence it needs stated.
fn stencil(spec: &JobSpec, block: &GaussianCellSpec) -> Result<Option<Stencil>> {
    if spec.task.prop != "gradient" {
        if block.forces.is_some() {
            return Err(invalid(
                "cell.gaussian.forces",
                "the finite-difference stencil is read by task.prop = \"gradient\" only; remove it",
            ));
        }
        return Ok(None);
    }
    match block.convergence {
        Some(threshold) if threshold <= forces::MAX_CONVERGENCE => {}
        given => {
            return Err(invalid(
                "cell.gaussian.convergence",
                &format!(
                    "finite-difference forces difference converged energies, and every stencil point must converge to {:e} Hartree or tighter: state cell.gaussian.convergence explicitly at or below it (got {}; the engine's default is {:e})",
                    forces::MAX_CONVERGENCE,
                    given.map_or_else(|| "none".to_owned(), |t| format!("{t:e}")),
                    Settings::default().convergence
                ),
            ));
        }
    }
    let defaults = Stencil::default();
    let given = block.forces.unwrap_or(GaussianCellForcesSpec {
        step_bohr: None,
        richardson: None,
    });
    let step = given.step_bohr.unwrap_or(defaults.step);
    if !(step.is_finite() && (forces::MIN_STEP..=forces::MAX_STEP).contains(&step)) {
        return Err(invalid(
            "cell.gaussian.forces.step_bohr",
            &format!(
                "the displacement must be between {:e} and {:e} Bohr, got {step:e}",
                forces::MIN_STEP,
                forces::MAX_STEP
            ),
        ));
    }
    Ok(Some(Stencil {
        step,
        richardson: given.richardson.unwrap_or(defaults.richardson),
    }))
}

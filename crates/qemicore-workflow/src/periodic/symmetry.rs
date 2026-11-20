//! Geometry-only diagnostic adapter. Never replaces the Ewald cell or charges.
mod assignment;
mod fitting;
use super::invalid;
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        cell::{
            CellOperation, CellSite, CellSymmetryResult, CellSymmetrySpec, CellSymmetryWork,
            ConventionalCellResult, ConventionalCellSpec, ConventionalSiteSource,
            PrimitiveCellResult,
        },
        job::JobSpec,
        space_group::{SpaceGroupResult, SpaceGroupSpec},
    },
    units::Length,
};
use qemicore_pbc::{Crystal, conventional, niggli, point_group, primitive, spacegroup};

/// Workflow convention: element-resolved geometry only, explicitly named basis.
pub const METHOD: &str = "native-periodic-symmetry-diagnostics/1";

pub(super) fn validate(settings: CellSymmetrySpec) -> Result<()> {
    if let Some(fit) = settings.fit {
        fitting::validate(fit)?;
    }
    if !settings.tolerance_bohr.as_bohr().is_finite()
        || settings.tolerance_bohr.as_bohr() <= 0.
        || settings.max_vector_trials == 0
        || settings.max_rotation_trials == 0
        || settings.max_site_tests == 0
    {
        return Err(invalid(
            "cell.symmetry",
            "positive finite tolerance and positive explicit search ceilings are required",
        ));
    }
    if let Some(c) = settings.conventional
        && (!settings.primitive
            || !c.relative_metric_tolerance.is_finite()
            || !(1e-14..=1e-6).contains(&c.relative_metric_tolerance)
            || !c.site_tolerance_bohr.as_bohr().is_finite()
            || c.site_tolerance_bohr.as_bohr() <= 0.
            || c.max_matching_steps == 0)
    {
        return Err(invalid(
            "cell.symmetry.conventional",
            "requires primitive=true, metric tolerance in 1e-14..=1e-6, positive finite site tolerance and positive matching ceiling",
        ));
    }
    if let Some(s) = settings.space_group {
        if !settings.primitive || settings.conventional.is_none() {
            return Err(invalid(
                "cell.symmetry.space_group",
                "requires primitive=true and explicit conventional-cell controls",
            ));
        }
        assignment::validate(s)?;
    }
    Ok(())
}

pub(super) fn validate_geometry(
    ctx: &Ctx,
    crystal: &Crystal,
    settings: Option<CellSymmetrySpec>,
) -> Result<()> {
    if let Some(settings) = settings {
        validate(settings)?;
        // Empty supplied operations mean identity validation, not detection.
        // This exercises the native unique-image/tolerance guards in planning.
        point_group::classify(ctx, crystal, &[], settings.tolerance_bohr)?;
        if let Some(fit) = settings.fit {
            fitting::validate_geometry(ctx, crystal, fit)?;
        }
    }
    Ok(())
}

pub(super) fn retained_bytes(spec: &JobSpec) -> u64 {
    let Some(cell) = &spec.cell else {
        return 0;
    };
    let Some(settings) = cell.symmetry else {
        return 0;
    };
    let n = cell.charges_e.len() as u64;
    settings
        .space_group
        .map_or(0, |_| assignment::retained_bytes(n))
        .saturating_add(settings.fit.map_or(0, |_| fitting::retained_bytes(n)))
}

pub(super) fn scratch_bytes(spec: &JobSpec) -> u64 {
    let Some(cell) = &spec.cell else {
        return 0;
    };
    let Some(settings) = cell.symmetry else {
        return 0;
    };
    let n = cell.charges_e.len() as u64;
    // Conventional expansion has index at most four. Include expanded matching
    // scratch, retained source/output copies and content-hash serialization while
    // the primitive reduction remains live. Leave legacy admission unchanged.
    let conventional_bytes = if settings.conventional.is_some() {
        let expanded = n.saturating_mul(4);
        expanded
            .saturating_mul(expanded)
            .saturating_add(expanded.saturating_mul(8192))
            .saturating_add(2_097_152)
    } else {
        0
    };
    // Each detector reserves trials*64, n*128, fixed group storage and
    // n*n+n*128 matching scratch, each with a 4096-byte allowance. Primitive
    // reduction retains n*256 plus fixed groups across two sequential searches;
    // hashing admits n*2048. The larger allowance covers all these lifetimes.
    // Charge/site equality is checked before analysis. Saturation refuses
    // impossible requests through normal admission, never wraps a large ceiling.
    settings
        .max_vector_trials
        .saturating_mul(64)
        .saturating_add(n.saturating_mul(n))
        .saturating_add(n.saturating_mul(4096))
        .saturating_add(2_097_152)
        .saturating_add(conventional_bytes)
        .saturating_add(settings.fit.map_or(0, |_| fitting::scratch_bytes(n)))
        .saturating_add(
            settings
                .space_group
                .map_or(0, |_| assignment::scratch_bytes(n)),
        )
}

pub(super) fn analyze(
    ctx: &Ctx,
    crystal: &Crystal,
    settings: Option<CellSymmetrySpec>,
) -> Result<Option<CellSymmetryResult>> {
    let Some(settings) = settings else {
        return Ok(None);
    };
    validate_geometry(ctx, crystal, Some(settings))?;
    let fitted = settings
        .fit
        .map(|s| fitting::run(ctx, crystal, s))
        .transpose()?;
    let source = fitted.as_ref().map_or(crystal, |(f, _)| f.crystal());
    let limits = spacegroup::SearchLimits {
        vector_trials: settings.max_vector_trials,
        rotation_trials: settings.max_rotation_trials,
        site_tests: settings.max_site_tests,
    };
    let reduced;
    let detected;
    let mut conventional = None;
    let mut space_group = None;
    let (analyzed, detection, primitive) = if settings.primitive {
        reduced = primitive::run(ctx, source, settings.tolerance_bohr, limits)?;
        if let Some(controls) = settings.conventional {
            let (converted, assigned) =
                convert_conventional(ctx, &reduced, controls, settings.space_group)?;
            conventional = Some(converted);
            space_group = assigned;
        }
        let primitive = PrimitiveCellResult {
            source_crystal_hash: fitted.as_ref().map(|(_, f)| f.crystal_hash.clone()),
            method: primitive::METHOD.into(),
            crystal_hash: reduced.crystal().content_hash(ctx)?.to_string(),
            vectors_bohr: reduced
                .crystal()
                .lattice()
                .vectors_bohr()
                .map(|v| v.map(Length::bohr)),
            sites: reduced
                .crystal()
                .sites()
                .iter()
                .map(|site| CellSite {
                    z: site.z,
                    fractional: site.fractional,
                })
                .collect(),
            numerator: reduced.numerator(),
            multiplicity: reduced.multiplicity(),
            mapping: reduced.mapping().to_vec(),
            representatives: reduced.representatives().to_vec(),
            max_site_residual_bohr: reduced.max_site_residual(),
        };
        (reduced.crystal(), reduced.symmetry(), Some(primitive))
    } else {
        detected = spacegroup::detect(ctx, source, settings.tolerance_bohr, limits)?;
        (source, &detected, None)
    };
    let class = point_group::from_detection(ctx, detection)?;
    let point_group = serde_json::from_value(
        serde_json::to_value(class).map_err(|e| invalid("cell.symmetry", &e.to_string()))?,
    )
    .map_err(|e| invalid("cell.symmetry", &e.to_string()))?;
    let result = CellSymmetryResult {
        method: METHOD.into(),
        settings: settings.into(),
        input_crystal_hash: crystal.content_hash(ctx)?.to_string(),
        analyzed_crystal_hash: analyzed.content_hash(ctx)?.to_string(),
        operations: detection
            .operations()
            .iter()
            .map(|op| CellOperation {
                rotation: op.rotation,
                translation: op.translation,
            })
            .collect(),
        point_group,
        work: CellSymmetryWork {
            vector_trials: detection.vector_trials(),
            rotation_trials: detection.rotation_trials(),
            site_tests: detection.site_tests(),
        },
        primitive,
        conventional,
        space_group,
        fit: fitted.map(|(_, result)| result),
    };
    ctx.check_cancelled()?;
    Ok(Some(result))
}

fn convert_conventional(
    ctx: &Ctx,
    primitive: &primitive::Reduction<'_>,
    settings: ConventionalCellSpec,
    space_group: Option<SpaceGroupSpec>,
) -> Result<(ConventionalCellResult, Option<SpaceGroupResult>)> {
    let out = conventional::crystal::run(
        ctx,
        primitive,
        conventional::crystal::Settings {
            basis: conventional::Settings {
                niggli: niggli::Settings {
                    relative_tolerance: settings.relative_metric_tolerance,
                    max_steps: settings.max_niggli_steps as usize,
                },
                max_plane_steps: settings.max_plane_steps as usize,
            },
            site_tolerance: settings.site_tolerance_bohr,
            max_matching_steps: settings.max_matching_steps,
        },
    )?;
    let assigned = space_group
        .map(|s| assignment::run(ctx, &out, s))
        .transpose()?;
    let basis = out.basis();
    let centering = match basis.centering {
        conventional::Centering::P => "P",
        conventional::Centering::A => "A",
        conventional::Centering::B => "B",
        conventional::Centering::C => "C",
        conventional::Centering::I => "I",
        conventional::Centering::F => "F",
        conventional::Centering::R => "R",
    };
    let sites = out.crystal().sites();
    let result = ConventionalCellResult {
        method: conventional::crystal::METHOD.into(),
        basis_method: conventional::METHOD.into(),
        source_primitive_hash: primitive.crystal().content_hash(ctx)?.to_string(),
        crystal_hash: out.crystal().content_hash(ctx)?.to_string(),
        vectors_bohr: basis.lattice.vectors_bohr().map(|v| v.map(Length::bohr)),
        sites: sites
            .iter()
            .map(|s| CellSite {
                z: s.z,
                fractional: s.fractional,
            })
            .collect(),
        transform: basis.transform,
        index: basis.index,
        centering: centering.into(),
        translation_numerators: basis.translation_numerators[..basis.index as usize].to_vec(),
        sources: (0..sites.len())
            .map(|i| {
                let (primitive_site, centering_index) =
                    out.source(i).expect("existing output site");
                ConventionalSiteSource {
                    primitive_site,
                    centering_index,
                }
            })
            .collect(),
        operations: out
            .operations()
            .iter()
            .map(|op| CellOperation {
                rotation: op.rotation,
                translation: op.translation,
            })
            .collect(),
        max_cartesian_residual_bohr: out.max_cartesian_residual(),
        relative_volume_residual: basis.relative_volume_residual,
        niggli_steps: basis.niggli_steps,
        plane_steps: basis.plane_steps,
        matching_steps_bound: out.matching_steps_bound(),
    };
    ctx.check_cancelled()?;
    Ok((result, assigned))
}

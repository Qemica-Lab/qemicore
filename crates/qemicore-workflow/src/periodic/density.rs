//! Public supplied plane-wave density jobs; no periodic SCF or energy model.
use super::{canonical, formula, invalid, load};
use qemicore_common::{
    Result,
    ctx::Ctx,
    error::{Severity, Warning},
    hash::content_hash,
    schema::{
        job::JobSpec,
        periodic_bader::{self as wire, Density, Spec},
        plan::{BasisNeed, CostEstimate, MemoryNeed, PlanDocument},
        result::{CalcResult, PlanInfo, Status},
        version::PLAN_SCHEMA,
    },
    units::Length,
};
use qemicore_pbc::{Crystal, plane_wave::PlaneWaves};
use qemicore_props::bader::{Grid, periodic as native};
use qemicore_tensor::{
    basis::{Basis, Position},
    complex::Complex,
    dense::Matrix,
    reduce,
};
use std::time::Instant;

mod convergence;

pub(crate) const METHOD: &str = "native-periodic-bader-supplied-plane-wave-density/1";
pub(crate) const BRAVAIS_METHOD: &str =
    "native-periodic-bader-bravais-supplied-plane-wave-density/1";
pub(crate) const ENGINE: &str = "native-periodic-density";
pub(crate) const MAX_FUNCTIONS: usize = 256;
pub(crate) const MAX_BASINS: usize = 4096;
pub(crate) const MODEL: &str = "Supplied Gamma-point density, not periodic SCF or an energy calculation. All-electron/valence reference charges are caller assertions; no core reconstruction, density representability, cutoff/grid convergence or physical charge accuracy is certified. Conservation residuals are diagnostics, not error bounds. Geometrically unresolved site charges remain null.";

pub(crate) fn requested(s: &JobSpec) -> bool {
    s.method.method.eq_ignore_ascii_case("PERIODIC-BADER")
}

fn controls(s: &JobSpec) -> Result<&Spec> {
    s.cell
        .as_ref()
        .and_then(|c| c.bader.as_ref())
        .ok_or_else(|| {
            invalid(
                "cell.bader",
                "PERIODIC-BADER requires explicit density controls",
            )
        })
}

fn matrices(s: &Spec) -> (&[[f64; 2]], Option<&[[f64; 2]]>) {
    match &s.density {
        Density::Total { matrix } => (matrix, None),
        Density::Collinear { alpha, beta } => (alpha, Some(beta)),
    }
}

#[allow(clippy::float_cmp)] // Exact Hermiticity is the public density contract.
pub(crate) fn validate(job: &JobSpec) -> Result<()> {
    if job.mol.geom.len() > 1_048_576 {
        return Err(invalid("mol.geom", "periodic geometry is limited to 1 MiB"));
    }
    let s = controls(job)?;
    let cell = job.cell.as_ref().expect("controls require cell");
    if cell.ewald.is_some() || cell.symmetry.is_some() || cell.automatic_symmetry.is_some() {
        return Err(invalid(
            "cell",
            "PERIODIC-BADER refuses Ewald and symmetry-diagnostic controls",
        ));
    }
    if cell.periodic != [true; 3]
        || !(1..=128).contains(&cell.charges_e.len())
        || cell
            .charges_e
            .iter()
            .any(|q| !q.as_elementary().is_finite() || q.as_elementary() < 0.)
    {
        return Err(invalid(
            "cell",
            "requires full periodicity and 1..=128 finite nonnegative explicit reference charges",
        ));
    }
    if !(1..=MAX_FUNCTIONS).contains(&s.modes.len())
        || !s.cutoff.as_hartree().is_finite()
        || s.cutoff.as_hartree() < 0.
        || !s.association_radius.as_bohr().is_finite()
        || s.association_radius.as_bohr() <= 0.
        || s.origin.iter().any(|x| !x.as_bohr().is_finite())
    {
        return Err(invalid(
            "cell.bader",
            "invalid cutoff, mode count, sample origin or association radius",
        ));
    }
    let n = s.modes.len();
    let (a, b) = matrices(s);
    for matrix in std::iter::once(a).chain(b) {
        if matrix.len() != n * n {
            return Err(invalid(
                "cell.bader.density",
                "matrix must be complete square column-major data in the declared mode order",
            ));
        }
        for i in 0..n {
            for j in 0..n {
                let x = matrix[i + n * j];
                let y = matrix[j + n * i];
                if !x.iter().all(|x| x.is_finite()) || x[0] != y[0] || x[1] != -y[1] {
                    return Err(invalid(
                        "cell.bader.density",
                        "density must be finite and exactly Hermitian",
                    ));
                }
            }
        }
    }
    // Quote shape only. Actual cell-derived steps and origin are checked after import.
    let grid = Grid::periodic([Length::bohr(0.); 3], [Length::bohr(1.); 3], s.counts)?;
    if s.convergence.is_some() {
        convergence::workspace(s, &grid, cell.charges_e.len())?;
    }
    Ok(())
}

pub(crate) fn cache_payload_bytes(job: &JobSpec) -> Result<u64> {
    validate(job)?;
    let s = controls(job)?;
    let points = if s.convergence.is_some() {
        MAX_BASINS
    } else {
        s.counts.iter().product::<usize>()
    };
    let bytes = (2 << 20)
        + points.min(MAX_BASINS) as u64 * 2048
        + job.mol.geom.len() as u64 * 32
        + s.modes.len() as u64 * 128
        + convergence::history_payload(
            s,
            job.cell.as_ref().expect("validated cell").charges_e.len(),
        );
    if bytes > 64 << 20 {
        return Err(invalid(
            "cell.bader",
            "complete result exceeds 64 MiB cache envelope",
        ));
    }
    Ok(bytes)
}

pub(crate) fn cache_storage_bytes(job: &JobSpec) -> Result<u64> {
    Ok(65 * cache_payload_bytes(job)?)
}

fn input_bytes(job: &JobSpec) -> Result<u64> {
    let s = controls(job)?;
    let (a, b) = matrices(s);
    Ok((32 << 20)
        + 64 * ((a.len() + b.map_or(0, <[_]>::len)) as u64 * 16 + job.mol.geom.len() as u64))
}

pub(crate) fn workspace(job: &JobSpec) -> Result<u64> {
    validate(job)?;
    let s = controls(job)?;
    let grid = Grid::periodic([Length::bohr(0.); 3], [Length::bohr(1.); 3], s.counts)?;
    let kernel = convergence::workspace(
        s,
        &grid,
        job.cell.as_ref().expect("validated cell").charges_e.len(),
    )?;
    let report = cache_storage_bytes(job)?;
    // Shape-only admission precedes importing the cell. Price both routes,
    // including the independently retained shared geometry, before selecting one.
    let compute = input_bytes(job)?
        + report
        + kernel
        + (16 << 20)
        + qemicore_props::bader::BRAVAIS_WORKSPACE_BYTES;
    let replay = 2 * report + crate::store::audit::REPLAY_WORKSPACE_BYTES;
    Ok(compute.max(replay))
}

fn geometry(ctx: &Ctx, crystal: &Crystal, job: &JobSpec) -> Result<Grid> {
    let s = controls(job)?;
    let vectors = crystal.lattice().vectors_bohr();
    if crystal.sites().len() != job.cell.as_ref().expect("validated cell").charges_e.len() {
        return Err(invalid(
            "cell.bader",
            "requires one reference charge per expanded site",
        ));
    }
    let waves = PlaneWaves::from_cutoff(ctx, *crystal.lattice(), s.cutoff)?;
    if waves.modes() != s.modes {
        return Err(invalid(
            "cell.bader.modes",
            "declared modes must equal the complete native cutoff basis in its FFT order",
        ));
    }
    let grid =
        if (0..3).all(|i| vectors[i][i] > 0. && (0..3).all(|j| i == j || vectors[i][j] == 0.)) {
            Grid::periodic(
                s.origin,
                std::array::from_fn(|a| Length::bohr(vectors[a][a] / s.counts[a] as f64)),
                s.counts,
            )?
        } else {
            Grid::bravais(
                ctx,
                s.origin,
                std::array::from_fn(|a| vectors[a].map(|x| Length::bohr(x / s.counts[a] as f64))),
                s.counts,
            )?
        };
    if s.convergence.is_some() {
        convergence::workspace(s, &grid, crystal.sites().len())?;
    }
    Ok(grid)
}

fn info() -> PlanInfo {
    PlanInfo {
        level: "PERIODIC-BADER/plane-waves".into(),
        rationale: MODEL.into(),
        contract: None,
    }
}

pub(crate) fn plan(ctx: &Ctx, job: &JobSpec) -> Result<PlanDocument> {
    ctx.check_cancelled()?;
    let required = workspace(job)?;
    let work = ctx.reserve_memory(required)?;
    let _input = work.reserve_memory(input_bytes(job)?)?;
    let spec = canonical(job)?;
    let (crystal, _) = load(&work, &spec)?;
    geometry(&work, &crystal, &spec)?;
    Ok(PlanDocument {
        ecp: None,
        x2c: None, schema: PLAN_SCHEMA.into(), run_id: spec.content_hash()?.short(),
        formula: formula(&crystal)?, plan: info(),
        basis: BasisNeed { name: "plane-waves".into(), functions: controls(&spec)?.modes.len(), auxiliary_functions: None },
        memory: MemoryNeed {fock: "not_applicable/supplied-density".into(), dense_bytes: 0, fitted_bytes: None,
            required_bytes: required, ceiling_bytes: ctx.memory().limit(), fits:true, dense_fits:true},
        cost: CostEstimate::NotYet {not_yet: "Explicit finite density sampling, no calibrated timing model; planning validates input/mode order and admission, not density representability, basin topology or convergence.".into()},
        calibration:Vec::new(), spec,
    })
}

pub(crate) fn execute(ctx: &Ctx, job: &JobSpec) -> Result<CalcResult> {
    ctx.check_cancelled()?;
    let work = ctx.reserve_memory(workspace(job)?)?;
    let _input = work.reserve_memory(input_bytes(job)?)?;
    let _output = work.reserve_memory(cache_storage_bytes(job)?)?;
    let spec = canonical(job)?;
    let started = Instant::now();
    let id = spec.content_hash()?.short();
    let mut result = CalcResult::failed(
        crate::run_info(ctx, &id, 0.),
        String::new(),
        invalid("cell.bader", "analysis not completed"),
    );
    result.run.engine = ENGINE.into();
    result.run.intent.clone_from(&job.task.intent);
    result.run.experiment.clone_from(&job.task.experiment);
    result.plan = info();
    let calculation = (|| -> Result<()> {
        let (crystal, cell) = load(&work, &spec)?;
        result.formula = formula(&crystal)?;
        result.cell = Some(cell);
        let grid = geometry(&work, &crystal, &spec)?;
        let report = compute(&work, &crystal, &spec, &grid)?;
        work.child("periodic_bader_publish")
            .progress(None, None, Some(1.));
        work.check_cancelled()?;
        if report
            .convergence
            .as_ref()
            .is_some_and(|c| c.stop != wire::convergence::Stop::Converged)
        {
            result.warnings.push(Warning {
                code: "PERIODIC_DENSITY_GRID_UNCONVERGED".into(), severity:Severity::Warning,
                stage:"periodic/bader/convergence".into(),
                message:"Requested grid-stability criteria were not met; the complete history and actual nonconverged stop are retained. No charge-accuracy certificate is implied.".into(),
            });
        }
        result.cell.as_mut().expect("loaded cell").bader = Some(report);
        result.status = Status::Warn;
        result.error = None;
        // This flag is not repurposed for measured grid stability: no SCF ran.
        result.diag.converged = false;
        result.unc.omitted.push(MODEL.into());
        result.warnings.push(Warning {
            code: "PERIODIC_DENSITY_UNVALIDATED".into(),
            severity: Severity::Warning,
            stage: "periodic/bader".into(),
            message: MODEL.into(),
        });
        Ok(())
    })();
    if let Err(error) = calculation {
        result.error = Some(error);
    }
    result.run.wall_seconds = started.elapsed().as_secs_f64();
    Ok(result)
}

fn matrix(values: &[[f64; 2]], n: usize) -> Result<Matrix<Complex>> {
    Matrix::from_col_major(
        n,
        n,
        values
            .iter()
            .map(|&[re, im]| Complex::new(re, im))
            .collect(),
    )
}

fn trace(values: &[[f64; 2]], n: usize) -> Result<f64> {
    let value = reduce::try_sum_in_order(0., (0..n).map(|i| finite(values[i + n * i][0])))?;
    finite(value)
}

fn finite(value: f64) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(invalid("cell.bader", "nonfinite density/report arithmetic"))
    }
}

fn sites(crystal: &Crystal, job: &JobSpec) -> Result<Vec<native::Site>> {
    crystal
        .sites()
        .iter()
        .zip(&job.cell.as_ref().expect("validated cell").charges_e)
        .map(|(site, q)| {
            Ok(native::Site {
                position: crystal.lattice().cartesian(site.fractional)?.coordinates(),
                reference_charge: q.as_elementary(),
            })
        })
        .collect()
}

fn convention(s: &Spec) -> native::Convention {
    match s.convention {
        wire::Convention::AllElectron => native::Convention::AllElectron,
        wire::Convention::ValenceOnly => native::Convention::ValenceOnly,
    }
}

fn traces(s: &Spec) -> Result<(f64, Option<f64>)> {
    let (a, b) = matrices(s);
    let ta = trace(a, s.modes.len())?;
    let tb = b.map(|b| trace(b, s.modes.len())).transpose()?;
    Ok((
        finite(ta + tb.unwrap_or(0.))?,
        tb.map(|tb| finite(ta - tb)).transpose()?,
    ))
}

fn compute(ctx: &Ctx, crystal: &Crystal, job: &JobSpec, grid: &Grid) -> Result<wire::Report> {
    let s = controls(job)?;
    let waves = PlaneWaves::from_cutoff(ctx, *crystal.lattice(), s.cutoff)?;
    let basis_hash = waves.content_hash(ctx)?.to_hex();
    let (a, b) = matrices(s);
    let first = matrix(a, s.modes.len())?;
    let second = b.map(|b| matrix(b, s.modes.len())).transpose()?;
    let density = match &second {
        Some(beta) => native::Density::Collinear {
            alpha: &first,
            beta,
        },
        None => native::Density::Total(&first),
    };
    let sites = sites(crystal, job)?;
    if let Some(settings) = convergence::settings(s)? {
        let analysis = native::convergence::run(ctx, &waves, density, grid, &sites, settings)?;
        let info = convergence::report(ctx, s, &analysis)?;
        build_report(ctx, crystal, job, &analysis.data, basis_hash, Some(info))
    } else {
        let data = native::run(
            ctx,
            &waves,
            density,
            grid,
            &sites,
            s.association_radius,
            convention(s),
        )?;
        build_report(ctx, crystal, job, &data, basis_hash, None)
    }
}

fn build_report(
    ctx: &Ctx,
    crystal: &Crystal,
    job: &JobSpec,
    native: &native::Populations<'_>,
    basis_hash: String,
    convergence: Option<wire::convergence::Info>,
) -> Result<wire::Report> {
    let s = controls(job)?;
    let charges = &job.cell.as_ref().expect("validated cell").charges_e;
    let grid = &native.grid;
    if native.basins.len() > MAX_BASINS {
        return Err(invalid(
            "cell.bader",
            "more than 4096 basins; no basin was dropped or merged",
        ));
    }
    let mut basins = Vec::with_capacity(native.basins.len());
    for (b, a) in native.basins.iter().zip(&native.association.basins) {
        ctx.check_cancelled()?;
        basins.push(wire::Basin {
            representative: b.maximum.representative,
            position_bohr: grid.point(b.maximum.representative).expect("native index"),
            maximum_points: b.maximum.maximum_points,
            maximum_density: b.maximum.maximum_density,
            electrons: b.electrons,
            volume_bohr3: b.volume_bohr3,
            spin: b.spin,
            site: a.site,
            checked_points: a.checked_points,
            outside_points: a.outside_points,
            overlapping_points: a.overlapping_points,
            inconsistent_sites: a.inconsistent_sites,
            multiple_maxima: a.multiple_maxima,
        });
    }
    let (density_trace, spin_trace) = traces(s)?;
    let report = wire::Report {
        method: if grid.is_bravais() {
            BRAVAIS_METHOD
        } else {
            METHOD
        }
        .into(),
        population_method: native.method().into(),
        crystal_hash: crystal.content_hash(ctx)?.to_hex(),
        basis_hash,
        density_hash: content_hash(s, "periodic-supplied-density/1")?.to_hex(),
        cutoff: s.cutoff,
        modes: s.modes.clone(),
        density_kind: if matches!(s.density, Density::Collinear { .. }) {
            "collinear"
        } else {
            "total"
        }
        .into(),
        convention: s.convention,
        reference_charges_e: charges.iter().map(|q| q.as_elementary()).collect(),
        origin_bohr: if convergence.is_some() {
            grid.point(0).expect("native grid")
        } else {
            s.origin
        },
        spacing_bohr: grid.spacing(),
        grid_cell_lengths_bohr: native.association.cell_lengths,
        bravais: bravais_report(grid, native.association.method())?,
        counts: grid.counts(),
        association_radius_bohr: s.association_radius,
        basins,
        site_basins: native.association.site_basins.clone(),
        charges_e: native.charges.clone(),
        spins: native.spins.clone(),
        electrons: native.electrons,
        density_trace,
        electron_difference: finite(native.electrons - density_trace)?,
        spin: native.spin,
        spin_trace,
        cell_charge_e: native.cell_charge,
        unassigned_electrons: native.unassigned_electrons,
        partition_difference: native.partition_difference,
        volume_difference_bohr3: native.volume_difference_bohr3,
        spin_partition_difference: native.spin_partition_difference,
        model: MODEL.into(),
        convergence,
    };
    ctx.check_cancelled()?;
    Ok(report)
}

fn bravais_report(grid: &Grid, association: &str) -> Result<Option<wire::BravaisGeometry>> {
    let Some(sample) = grid.sample_cell()? else {
        return Ok(None);
    };
    let cell = grid.bravais_cell().expect("Bravais sample has period");
    let diagnostics = |c: &qemicore_pbc::voronoi::Cell| wire::GeometryDiagnostics {
        candidates: c.candidates(),
        unresolved_contacts: c.unresolved_contacts(),
        volume_residual: c.volume_residual(),
        metric_residual: c.metric_residual(),
    };
    Ok(Some(wire::BravaisGeometry {
        method: qemicore_pbc::voronoi::METHOD.into(),
        partition_method: grid.method().into(),
        association_method: association.into(),
        steps_bohr: grid.steps_bohr().map(|v| v.map(Length::bohr)),
        cell_vectors_bohr: cell.lattice().vectors_bohr().map(|v| v.map(Length::bohr)),
        faces: sample
            .faces()
            .iter()
            .map(|f| wire::Face {
                offset: f.offset,
                distance_bohr: Length::bohr(f.distance_bohr),
                area_bohr2: f.area_bohr2,
            })
            .collect(),
        sample_diagnostics: diagnostics(&sample),
        cell_diagnostics: diagnostics(cell),
    }))
}

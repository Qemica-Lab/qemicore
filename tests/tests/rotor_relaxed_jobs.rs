//! Ordinary native relaxed models: real derivatives, metrics, thermal sums and cache replay.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
    units::{ELECTRON_MASSES_PER_U, Energy},
};
use qemicore_mol::Molecule;
use qemicore_workflow::{execute, plan, settings::canonical_spec};
use std::sync::OnceLock;

fn request() -> JobSpec {
    JobSpec::from_toml(include_str!("../../doc/examples/relaxed-rotor-scan.toml")).unwrap()
}

fn fixture() -> &'static (JobSpec, CalcResult, u64) {
    static DATA: OnceLock<(JobSpec, CalcResult, u64)> = OnceLock::new();
    DATA.get_or_init(|| {
        let mut spec = request();
        let mol = qemicore_mol::io::xyz::parse(&spec.mol.geom, 0, 1).unwrap();
        let optimized = qemicore_opt::rfo::run(
            &Ctx::new(),
            &mol,
            qemicore_opt::Settings {
                max_cycles: 1000,
                max_force: 1e-9,
                rms_force: 1e-9,
                max_displacement: 1e-8,
                rms_displacement: 1e-8,
                ..Default::default()
            },
            |ctx, mol| {
                let basis = qemicore_basis::BasisSet::build("STO-3G", mol)?;
                let reference =
                    qemicore_scf::cphf::directional::molecular::Reference::new(ctx, mol, &basis)?;
                Ok((
                    reference.state().energy_total,
                    qemicore_scf::grad::analytic::gradient(ctx, mol, &basis, reference.state())?,
                ))
            },
        )
        .unwrap();
        assert!(
            optimized.converged,
            "native fixture force {} after {} cycles",
            optimized.max_force,
            optimized.cycles.len()
        );
        spec.mol.geom = qemicore_mol::io::xyz::write(
            &optimized.molecule,
            "native optimized relaxed-rotor fixture",
        )
        .unwrap();
        let spec = canonical_spec(&spec).unwrap();
        let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
        let ctx = Ctx::new().with_memory_limit(bytes);
        let result = execute(&ctx, &spec).unwrap();
        assert_ne!(result.status, Status::Fail, "{:?}", result.error);
        assert_eq!(ctx.memory().used(), 0);
        (spec, result, bytes)
    })
}

#[test]
fn relaxed_job_retains_actual_geometry_changes_fresh_curvatures_and_path_metrics() {
    let (spec, result, bytes) = fixture();
    let ctx = Ctx::new().with_memory_limit(*bytes);
    let block = result
        .thermo
        .as_ref()
        .unwrap()
        .rotor_scans
        .as_ref()
        .unwrap();
    assert_eq!(block.method, "native-fresh-relaxed-rotor-thermochemistry/1");
    let r = &block.records[0];
    let source = r.relaxation.as_ref().unwrap();
    let controls = r.request.relaxation.unwrap();
    assert_eq!(
        r.evaluations.len(),
        r.history.iter().map(|s| 2 * s.points + 1).sum::<usize>()
    );
    assert_eq!(
        r.history
            .iter()
            .map(|s| s.stable_intervals)
            .collect::<Vec<_>>(),
        [0, 1, 2]
    );
    assert!(
        r.history
            .iter()
            .all(|s| s.sampling.is_none() && s.relaxed_sampling.is_some())
    );
    assert!(
        source
            .primary_reference_rmsds_bohr
            .iter()
            .all(|&x| x <= controls.geometry_tolerance_bohr)
    );
    let mol = qemicore_mol::io::xyz::parse(&spec.mol.geom, 0, 1).unwrap();
    check_relaxed_points(&mol, block);
    check_fresh_derivatives(&ctx, spec, &mol, block);
    independent_thermochemistry(&ctx, &mol, result);
    assert_eq!(
        CalcResult::from_json(&result.to_json().unwrap())
            .unwrap()
            .thermo,
        result.thermo
    );
    let report = qemicore_common::report::markdown::render(result).unwrap();
    assert!(report.contains("Relaxed sources"));
    assert!(report.contains("not all optimizer trials"));
    assert_eq!(ctx.memory().used(), 0);
}

fn check_relaxed_points(
    mol: &Molecule,
    block: &qemicore_common::schema::rotor::scan::RotorScanBlock,
) {
    let source = block.records[0].relaxation.as_ref().unwrap();
    let controls = block.records[0].request.relaxation.unwrap();
    let original_bond = distance(mol, 0, 2);
    let mut largest_bond_change = 0_f64;
    let mut inertias = Vec::new();
    for p in source
        .training
        .iter()
        .chain(&source.midpoints)
        .chain([&source.closure])
    {
        let mut moved = mol.clone();
        for (atom, &[x, y, z]) in moved.atoms.iter_mut().zip(&p.geometry_bohr) {
            atom.position = qemicore_mol::Point::bohr(x, y, z);
        }
        largest_bond_change =
            largest_bond_change.max((distance(&moved, 0, 2) - original_bond).abs());
        assert_eq!(p.analysis.status, "resolved-minimum");
        assert!(
            p.analysis
                .curvatures
                .iter()
                .all(|&v| v > p.analysis.curvature_threshold)
        );
        let metric = p.analysis.metric.as_ref().unwrap();
        let inertia: f64 = metric
            .tangent
            .iter()
            .zip(&block.masses_u)
            .map(|(v, m)| m * ELECTRON_MASSES_PER_U * v.iter().map(|x| x * x).sum::<f64>())
            .sum();
        assert!((inertia / metric.inertia_au - 1.).abs() < 1e-12);
        inertias.push(metric.inertia_au);
        assert!(p.optimization.forces[0] <= controls.optimization.max_force);
        assert!(p.optimization.forces[1] <= controls.optimization.rms_force);
        assert!(p.optimization.displacements[0] <= controls.optimization.max_displacement);
        assert!(p.optimization.displacements[1] <= controls.optimization.rms_displacement);
        assert!(
            p.audit_gradient_difference_hartree_per_bohr
                <= controls.gradient_tolerance_hartree_per_bohr
        );
        assert!(p.audit_energy_difference_hartree <= controls.energy_tolerance_hartree);
    }
    assert!(
        largest_bond_change > 1e-3,
        "the source must actually relax, not wrap rigid samples"
    );
    let min = inertias.iter().copied().fold(f64::INFINITY, f64::min);
    let max = inertias.iter().copied().fold(0., f64::max);
    assert!((max - min) / min > 1e-3);
}

fn check_fresh_derivatives(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    block: &qemicore_common::schema::rotor::scan::RotorScanBlock,
) {
    let source = block.records[0].relaxation.as_ref().unwrap();
    let controls = block.records[0].request.relaxation.unwrap();
    for point in [&source.training[0], &source.midpoints[3], &source.closure] {
        let mut moved = mol.clone();
        for (atom, &[x, y, z]) in moved.atoms.iter_mut().zip(&point.geometry_bohr) {
            atom.position = qemicore_mol::Point::bohr(x, y, z);
        }
        let basis = qemicore_basis::BasisSet::build(&spec.method.basis, &moved).unwrap();
        let reference =
            qemicore_scf::cphf::directional::molecular::Reference::new(ctx, &moved, &basis)
                .unwrap();
        let h = reference.hessian().unwrap();
        assert_eq!(
            reference.state().energy_total.to_bits(),
            point.audit_energy_hartree.to_bits()
        );
        let path = qemicore_opt::thermo::rotor::path::run(
            ctx,
            &moved,
            controls.torsion,
            &block.masses_u,
            &h.gradient,
            &h.matrix,
            qemicore_opt::thermo::rotor::path::Settings {
                stationarity_tolerance: controls.stationarity_tolerance_hartree_per_bohr,
                curvature_floor: controls.curvature_floor_hartree_per_bohr2,
                relative_curvature_floor: controls.relative_curvature_floor,
                hessian_tolerance: controls.hessian_tolerance,
            },
        )
        .unwrap();
        assert_eq!(path.curvatures, point.analysis.curvatures);
        assert_eq!(
            path.into_metric().unwrap().tangent,
            point.analysis.metric.as_ref().unwrap().tangent
        );
    }
}

fn distance(m: &Molecule, a: usize, b: usize) -> f64 {
    let a = m.atoms[a].position;
    let b = m.atoms[b].position;
    ((a.x - b.x).powi(2) + (a.y - b.y).powi(2) + (a.z - b.z).powi(2)).sqrt()
}

fn independent_thermochemistry(ctx: &Ctx, mol: &Molecule, result: &CalcResult) {
    use qemicore_opt::thermo::{
        self,
        rotor::{Fourier, replacement, variable},
    };
    let t = result.thermo.as_ref().unwrap();
    let block = t.rotor_scans.as_ref().unwrap();
    let r = &block.records[0];
    let spectrum = r.history.last().unwrap().spectral.as_ref().unwrap();
    let coefficients: Vec<_> = r
        .potential_coefficients_hartree
        .iter()
        .map(|p| p.map(Energy::hartree))
        .collect();
    let direct = variable::run(
        ctx,
        variable::Inertia {
            mean: r.inertia_mean_au,
            coefficients: &r.inertia_coefficients_au,
        },
        Fourier {
            offset: Energy::hartree(r.potential_offset_hartree),
            coefficients: &coefficients,
        },
        variable::Settings {
            cutoff: spectrum.history.last().unwrap().cutoff,
            symmetry: r.request.symmetry.unwrap(),
            points: r.request.quadrature_points,
            energy_tolerance: Energy::hartree(r.request.quadrature_energy_tolerance_hartree),
            overlap_tolerance: r.request.quadrature_overlap_tolerance,
        },
    )
    .unwrap()
    .into_accepted()
    .unwrap();
    assert_eq!(
        direct.spectrum.levels_relative_to_offset(),
        spectrum.levels_relative_to_offset_hartree
    );
    let corrected = replacement::run_with_masses(
        ctx,
        mol,
        &result.freq_analytic.as_ref().unwrap().wavenumbers,
        1,
        thermo::Conditions {
            temperature: 300.,
            ..Default::default()
        },
        &block.masses_u,
        &[replacement::Replacement {
            mode: r.request.mode.unwrap(),
            spectrum: &direct.spectrum,
        }],
    )
    .unwrap();
    assert_eq!(t.entropy.to_bits(), corrected.entropy.to_bits());
    assert!((t.enthalpy - corrected.enthalpy - r.reference_shift_hartree).abs() < 1e-14);
    assert!(
        (t.thermal_energy - corrected.thermal_energy - r.reference_shift_hartree).abs() < 1e-14
    );
    assert!((t.gibbs - t.enthalpy + t.temperature * t.entropy).abs() < 1e-14);
}

#[test]
fn relaxed_cache_rebuilds_optimized_geometries_gradients_metrics_and_grid_evidence() {
    use qemicore_workflow::store::{CacheKey, ResultStore, SqliteStore, execute_cached};
    let (spec, result, bytes) = fixture();
    let ctx = Ctx::new().with_memory_limit(*bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    let key = CacheKey::of(spec).unwrap();
    store.record(&key, result, None).unwrap();
    let hit = execute_cached(&ctx, spec, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.thermo, result.thermo);
    for pointer in [
        "/thermo/rotor_scans/records/0/relaxation/training/0/geometry_bohr/0/0",
        "/thermo/rotor_scans/records/0/relaxation/training/0/gradient_hartree_per_bohr/0/0",
        "/thermo/rotor_scans/records/0/relaxation/training/0/analysis/metric/tangent/0/0",
        "/thermo/rotor_scans/records/0/history/1/relaxed_sampling/closure_rmsd_bohr",
    ] {
        let mut value = serde_json::to_value(result).unwrap();
        let cell = value.pointer_mut(pointer).unwrap();
        *cell = serde_json::json!(cell.as_f64().unwrap() + 0.01);
        let altered = CalcResult::from_json(&value.to_string()).unwrap();
        store.record(&key, &altered, None).unwrap();
        let rebuilt = execute_cached(&ctx, spec, Some(&mut store)).unwrap();
        assert!(!rebuilt.run.cached, "{pointer}");
        assert_ne!(rebuilt.status, Status::Fail, "{:?}", rebuilt.error);
        assert_eq!(rebuilt.thermo, result.thermo);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn relaxed_admission_precedes_cache_lookup_and_nonstationary_reference_is_refused() {
    use qemicore_workflow::store::execute_cached;
    let spec = canonical_spec(&request()).unwrap();
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        execute_cached(&short, &spec, Some(&mut NoLookup))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let ctx = Ctx::new().with_memory_limit(bytes);
    let owner = ctx.reserve_memory(1 << 20).unwrap();
    assert_eq!(
        execute_cached(&ctx, &spec, Some(&mut NoLookup))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(owner);
    ctx.cancel_token().cancel();
    assert_eq!(
        execute_cached(&ctx, &spec, Some(&mut NoLookup))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    let (accepted, _, _) = fixture();
    let mut distorted = accepted.clone();
    let mut mol = qemicore_mol::io::xyz::parse(&distorted.mol.geom, 0, 1).unwrap();
    let o = mol.atoms[0].position;
    let h = mol.atoms[2].position;
    mol.atoms[2].position = qemicore_mol::Point::bohr(
        o.x + 1.001 * (h.x - o.x),
        o.y + 1.001 * (h.y - o.y),
        o.z + 1.001 * (h.z - o.z),
    );
    distorted.mol.geom =
        qemicore_mol::io::xyz::write(&mol, "deliberately nonstationary reference").unwrap();
    let rejected = execute(&Ctx::new().with_memory_limit(bytes), &distorted).unwrap();
    assert_eq!(rejected.status, Status::Fail);
    assert!(rejected.thermo.is_none());
    let error = rejected.error.unwrap();
    assert_eq!(error.code(), "TARGET_UNREACHABLE");
    assert!(format!("{error:?}").contains("primary frequency geometry"));
}

struct NoLookup;
impl qemicore_workflow::store::ResultStore for NoLookup {
    fn lookup(
        &self,
        _: &qemicore_workflow::store::CacheKey,
    ) -> qemicore_common::Result<Option<CalcResult>> {
        panic!("admission before lookup")
    }
    fn lookup_bounded(
        &self,
        _: &qemicore_workflow::store::CacheKey,
        _: u64,
    ) -> qemicore_common::Result<Option<CalcResult>> {
        panic!("admission before bounded lookup")
    }
    fn record(
        &mut self,
        _: &qemicore_workflow::store::CacheKey,
        _: &CalcResult,
        _: Option<&std::path::Path>,
    ) -> qemicore_common::Result<()> {
        panic!("no admitted job")
    }
    fn backend(&self) -> &'static str {
        "test-no-lookup"
    }
}

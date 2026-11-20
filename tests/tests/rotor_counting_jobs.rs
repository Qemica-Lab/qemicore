//! Nontrivial joint counting on a fresh native RHF ethane surface.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
    units::BOLTZMANN_HARTREE_PER_KELVIN,
};
use qemicore_workflow::{execute, plan, settings::canonical_spec};
use std::sync::OnceLock;

fn fixture() -> &'static (JobSpec, CalcResult, u64) {
    static FIXTURE: OnceLock<(JobSpec, CalcResult, u64)> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let mut spec = JobSpec::from_toml(include_str!(
            "../../doc/examples/joint-counted-rotor-scan.toml"
        ))
        .unwrap();
        let mol = qemicore_mol::io::xyz::parse(&spec.mol.geom, 0, 1).unwrap();
        let optimized = qemicore_opt::rfo::run(
            &Ctx::new(),
            &mol,
            qemicore_opt::Settings {
                max_cycles: 400,
                max_force: 1e-7,
                rms_force: 1e-7,
                max_displacement: 1e-6,
                rms_displacement: 1e-6,
                ..Default::default()
            },
            |c, m| {
                let basis = qemicore_basis::BasisSet::build("STO-3G", m)?;
                let reference = qemicore_scf::rhf::run(
                    c,
                    m,
                    &basis,
                    &qemicore_ints::MdEngine::new(),
                    qemicore_scf::ScfSettings {
                        convergence: 1e-11,
                        max_iterations: 200,
                        ..Default::default()
                    },
                )?;
                let gradient = qemicore_scf::grad::analytic::gradient(c, m, &basis, &reference)?;
                Ok((reference.energy_total, gradient))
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
            "native optimized joint-counting fixture",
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
fn nontrivial_joint_count_changes_entropy_once_and_leaves_all_spectra_undivided() {
    let (spec, result, bytes) = fixture();
    let ctx = Ctx::new().with_memory_limit(*bytes);
    let t = result.thermo.as_ref().unwrap();
    let b = t.rotor_scans.as_ref().unwrap();
    let c = b.counting.as_ref().unwrap();
    assert_eq!(
        (
            c.group.orders.external,
            c.group.orders.joint,
            c.group.orders.internal_index
        ),
        (6, 18, 3)
    );
    assert_eq!(c.group.permutations.len(), 18);
    assert_eq!(c.actions.len(), 18);
    assert_eq!(c.checks.len(), 18);
    assert!(c.checks.iter().all(|v| v.accepted));
    assert_eq!(t.symmetry_number, Some(6));
    assert_eq!(
        c.models[0].potential_coefficients_hartree,
        b.records[0].potential_coefficients_hartree
    );
    assert_eq!(
        c.models[0].inertia_coefficients_au,
        b.records[0].inertia_coefficients_au
    );
    assert!(b.records[0].request.symmetry.is_none());
    assert!(b.records[0].request.mode.is_none());
    assert_eq!(
        b.records[0].assigned_mode,
        Some(b.matching.as_ref().unwrap().candidates[0].mode)
    );
    let mut undivided = spec.clone();
    let request = undivided.engine.thermo.as_mut().unwrap();
    request.rotor_counting = None;
    request.rotor_scans.as_mut().unwrap()[0].symmetry = Some(1);
    let baseline = execute(&ctx, &undivided).unwrap();
    assert_ne!(baseline.status, Status::Fail, "{:?}", baseline.error);
    let old = baseline.thermo.as_ref().unwrap();
    assert_ne!(baseline.run.id, result.run.id);
    assert_eq!(baseline.freq_analytic, result.freq_analytic);
    assert_eq!(baseline.energy, result.energy);
    for (a, z) in [
        (t.thermal_energy, old.thermal_energy),
        (t.enthalpy, old.enthalpy),
        (t.zero_point_energy, old.zero_point_energy),
        (t.entropy_vibrational, old.entropy_vibrational),
    ] {
        assert_eq!(a.to_bits(), z.to_bits());
    }
    let mut original = old.rotor_scans.as_ref().unwrap().records[0].clone();
    original.request.symmetry = None;
    assert_eq!(original, b.records[0]);
    let external =
        BOLTZMANN_HARTREE_PER_KELVIN * (f64::from(old.symmetry_number.unwrap()) / 6.).ln();
    let internal = -BOLTZMANN_HARTREE_PER_KELVIN * 3_f64.ln();
    assert!((t.entropy - old.entropy - external - internal).abs() < 1e-18);
    assert!((t.entropy_rotational - old.entropy_rotational - external).abs() < 1e-18);
    assert!((t.gibbs - old.gibbs + t.temperature * (external + internal)).abs() < 1e-14);
    assert_eq!(
        c.external_entropy_adjustment_hartree_per_kelvin.to_bits(),
        external.to_bits()
    );
    assert_eq!(
        c.internal_entropy_adjustment_hartree_per_kelvin.to_bits(),
        internal.to_bits()
    );
    let report = qemicore_common::report::markdown::render(result).unwrap();
    assert!(report.contains("Joint configurational counting"));
    assert!(report.contains("applied once"));
    assert!(report.contains("not nuclear-spin statistics or physical calibration"));
    assert_eq!(
        CalcResult::from_json(&result.to_json().unwrap())
            .unwrap()
            .thermo,
        result.thermo
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn joint_counting_cache_rebuilds_group_actions_polynomials_and_entropy() {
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
        "/thermo/rotor_scans/counting/group/permutations/0/0",
        "/thermo/rotor_scans/counting/group/model_operations/0/fragment_errors_bohr/0/0",
        "/thermo/rotor_scans/counting/actions/0/phases_radians/0",
        "/thermo/rotor_scans/counting/checks/0/total_potential_error_hartree",
        "/thermo/rotor_scans/counting/internal_entropy_adjustment_hartree_per_kelvin",
        "/thermo/rotor_scans/counting/group/orders/joint",
    ] {
        let mut wire = serde_json::to_value(result).unwrap();
        let v = wire.pointer_mut(pointer).unwrap();
        *v = v.as_u64().map_or_else(
            || serde_json::json!(v.as_f64().unwrap() + 0.01),
            |n| serde_json::json!(n + 1),
        );
        let altered = CalcResult::from_json(&wire.to_string()).unwrap();
        store.record(&key, &altered, None).unwrap();
        let repaired = execute_cached(&ctx, spec, Some(&mut store)).unwrap();
        assert!(!repaired.run.cached, "{pointer}");
        assert_ne!(repaired.status, Status::Fail, "{:?}", repaired.error);
        assert_eq!(repaired.thermo, result.thermo);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn joint_admission_work_ceilings_and_cancellation_do_not_return_partial_counts() {
    use qemicore_workflow::store::execute_cached;
    let (spec, _, bytes) = fixture();
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(execute(&short, spec).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(
        execute_cached(&short, spec, Some(&mut NoLookup))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let ctx = Ctx::new().with_memory_limit(*bytes);
    let held = ctx.reserve_memory(1 << 20).unwrap();
    assert_eq!(execute(&ctx, spec).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(
        execute_cached(&ctx, spec, Some(&mut NoLookup))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    ctx.cancel_token().cancel();
    assert_eq!(execute(&ctx, spec).unwrap_err().code(), "CANCELLED");
    assert_eq!(
        execute_cached(&ctx, spec, Some(&mut NoLookup))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    for action in [true, false] {
        let mut limited = spec.clone();
        let s = limited
            .engine
            .thermo
            .as_mut()
            .unwrap()
            .rotor_counting
            .as_mut()
            .unwrap();
        if action {
            s.max_action_products = 1;
        } else {
            s.max_model_comparisons = 1;
        }
        let failure = execute(&Ctx::new().with_memory_limit(*bytes), &limited).unwrap();
        assert_eq!(failure.status, Status::Fail);
        assert!(failure.thermo.is_none());
        assert_eq!(failure.error.unwrap().code(), "TARGET_UNREACHABLE");
    }
}

#[test]
fn explicit_mode_joint_counting_uses_the_same_complete_model_evidence() {
    let (spec, matched, bytes) = fixture();
    let mut explicit = spec.clone();
    let controls = explicit.engine.thermo.as_mut().unwrap();
    controls.rotor_matching = None;
    let original = matched
        .thermo
        .as_ref()
        .unwrap()
        .rotor_scans
        .as_ref()
        .unwrap();
    controls.rotor_scans.as_mut().unwrap()[0].mode = original.records[0].assigned_mode;
    let result = execute(&Ctx::new().with_memory_limit(*bytes), &explicit).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    let block = result
        .thermo
        .as_ref()
        .unwrap()
        .rotor_scans
        .as_ref()
        .unwrap();
    assert!(block.matching.is_none());
    assert_eq!(block.counting, original.counting);
    assert_eq!(
        block.method,
        "native-joint-counted-rigid-rotor-thermochemistry/1"
    );
    assert_eq!(result.freq_analytic, matched.freq_analytic);
    assert_eq!(
        result.thermo.as_ref().unwrap().entropy.to_bits(),
        matched.thermo.as_ref().unwrap().entropy.to_bits()
    );
}

struct NoLookup;
impl qemicore_workflow::store::ResultStore for NoLookup {
    fn lookup(
        &self,
        _: &qemicore_workflow::store::CacheKey,
    ) -> qemicore_common::Result<Option<CalcResult>> {
        panic!("admission must precede lookup")
    }
    fn lookup_bounded(
        &self,
        _: &qemicore_workflow::store::CacheKey,
        _: u64,
    ) -> qemicore_common::Result<Option<CalcResult>> {
        panic!("admission must precede bounded lookup")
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

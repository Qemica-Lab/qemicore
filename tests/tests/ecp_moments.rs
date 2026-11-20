//! Native paired electric properties, scientific identity and complete replay.
use qemicore_basis::ecp_library;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_ints::relativistic::semilocal::{Site, analytic::extended::Envelope};
use qemicore_mol::io;
use qemicore_props::ecp;
use qemicore_scf::{
    model::{self, extended},
    rohf::Convention,
};
use qemicore_tensor::dense::Matrix;
use qemicore_workflow::{
    execute,
    plan::plan_with_ctx,
    settings::canonical_spec,
    store::{self, CacheKey, ResultStore, SqliteStore, Verification},
};
use serde_json::{Value, json};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

struct CancelMoment {
    root: Ctx,
    bytes: u64,
    leave: bool,
    seen: AtomicUsize,
}
impl ProgressSink for CancelMoment {
    fn emit(&self, progress: &Progress) {
        if !progress.stage.contains("ecp-moments/") {
            return;
        }
        let leave = match progress.detail {
            Detail::Enter => false,
            Detail::Leave { .. } => true,
            _ => return,
        };
        assert_eq!(self.root.memory().used(), self.bytes);
        self.seen.fetch_add(1, Ordering::SeqCst);
        if leave == self.leave {
            self.root.cancel_token().cancel();
        }
    }
}

#[test]
fn cancellation_during_property_work_keeps_no_partial_moment_or_cache_entry() {
    for leave in [false, true] {
        let request = atom("quadrupole");
        let bytes = plan_with_ctx(&Ctx::new(), &request)
            .unwrap()
            .memory
            .required_bytes;
        let root = Ctx::new().with_memory_limit(bytes);
        let sink = Arc::new(CancelMoment {
            root: root.clone(),
            bytes,
            leave,
            seen: AtomicUsize::new(0),
        });
        let ctx = root.with_progress(sink.clone());
        let mut db = SqliteStore::in_memory().unwrap();
        let result = store::execute_cached(&ctx, &request, Some(&mut db)).unwrap();
        assert_eq!(result.status, Status::Fail);
        assert_eq!(result.error.unwrap().code(), "CANCELLED");
        assert!(sink.seen.load(Ordering::SeqCst) > 0);
        let ecp = result.ecp.unwrap();
        assert!(ecp.dipole.is_none() && ecp.quadrupole.is_none());
        assert!(
            db.lookup(&CacheKey::of(&request).unwrap())
                .unwrap()
                .is_none()
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn job(method: &str, prop: &str, geom: &str, mult: u32) -> JobSpec {
    serde_json::from_value(json!({"mol":{"geom":geom,"mult":mult},"method":{"method":method,"basis":"LANL2DZ"},"task":{"prop":prop}})).unwrap()
}
fn atom(prop: &str) -> JobSpec {
    job("ECP-UHF", prop, "Na 0.1 -0.2 0.3", 2)
}
fn passed(r: &CalcResult) {
    assert_eq!(r.status, Status::Warn, "{:?}", r.error);
    assert!(r.diag.converged);
    assert!(
        r.unc
            .omitted
            .iter()
            .any(|s| s.contains("energy budget does not bound these moments"))
    );
    assert!(
        r.warnings
            .iter()
            .any(|w| w.code == "ECP_ACCURACY_UNCALIBRATED")
    );
    assert!(r.props.is_none() && r.gradient.is_none());
    assert!(!r.ecp.as_ref().unwrap().physical_accuracy_certified);
}
fn sum(a: &Matrix<f64>, b: &Matrix<f64>) -> Matrix<f64> {
    let mut p = a.clone();
    for i in 0..p.rows() {
        for j in 0..p.cols() {
            p.set(i, j, a.get(i, j) + b.get(i, j));
        }
    }
    p
}
fn family(method: &str, convention: Option<&str>) {
    let ctx = Ctx::new();
    let mut request = if method == "ECP-RHF" {
        job(method, "dipole", "Na 0 0 0\nCl 0 0 2.38", 1)
    } else {
        job(
            method,
            "dipole",
            &format!(
                "Fe 0 0 0\nCl 0 0 {:.17}",
                qemicore_common::units::Length::bohr(4.5).as_angstrom()
            ),
            6,
        )
    };
    request.engine.rohf_convention = convention.map(str::to_string);
    let mol = io::parse(&request.mol.geom, io::Format::Xyz, 0, request.mol.mult).unwrap();
    let pair = ecp_library::build(&ctx, "LANL2DZ", &mol).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    let settings = extended::Settings {
        envelope: Envelope {
            exponent_ratio: 65536,
            scaled_displacement: 256,
        },
        scf: model::Settings {
            convergence: 1e-11,
            max_iterations: 256,
            ..Default::default()
        },
    };
    let (energy, density) = match method {
        "ECP-RHF" => {
            let s = extended::run_rhf(&ctx, &mol, pair.basis(), &sites, settings)
                .unwrap()
                .result;
            (s.scf.energy_total, s.scf.density)
        }
        "ECP-UHF" => {
            let s = extended::run_uhf(&ctx, &mol, pair.basis(), &sites, settings)
                .unwrap()
                .result;
            (s.energy_total(), sum(&s.alpha().density, &s.beta().density))
        }
        _ => {
            let c = if convention == Some("davidson") {
                Convention::Davidson
            } else {
                Convention::Roothaan
            };
            let s = extended::run_rohf(&ctx, &mol, pair.basis(), &sites, settings, c)
                .unwrap()
                .result;
            (s.energy_total(), sum(s.density_alpha(), s.density_beta()))
        }
    };
    let expected = ecp::moments(&ctx, &pair, &density).unwrap();
    for prop in ["dipole", "quadrupole"] {
        request.task.prop = prop.into();
        let plan = plan_with_ctx(&ctx, &request).unwrap();
        let result = execute(&ctx, &request).unwrap();
        passed(&result);
        assert_eq!(result.energy.total.to_bits(), energy.to_bits());
        assert_eq!(result.run.id, plan.run_id);
        let e = result.ecp.as_ref().unwrap();
        assert_eq!(Some(&e.plan), plan.ecp.as_ref());
        assert_moment(e, &expected, prop);
        let report = qemicore_common::report::markdown::render(&result).unwrap();
        assert!(
            report.contains("physical nuclear charge centre")
                && report.contains("energy budget does not bound these moments")
        );
    }
    drop(pair);
    assert_eq!(ctx.memory().used(), 0);
}

fn assert_moment(e: &qemicore_common::schema::ecp::EcpResult, expected: &ecp::Moments, prop: &str) {
    if prop == "dipole" {
        assert!(e.quadrupole.is_none());
        let d = e.dipole.as_ref().unwrap();
        assert_eq!(d.au.map(f64::to_bits), expected.dipole.au.map(f64::to_bits));
        assert_eq!(
            d.debye.map(f64::to_bits),
            expected.dipole.debye().map(f64::to_bits)
        );
        assert_eq!(
            d.magnitude_debye.to_bits(),
            expected.dipole.magnitude_debye().to_bits()
        );
        assert_eq!(
            d.origin_bohr.map(f64::to_bits),
            expected.dipole.origin.map(f64::to_bits)
        );
        assert_eq!(
            d.electron_count.to_bits(),
            expected.electron_count.to_bits()
        );
        assert_eq!(d.convention, ecp::CONVENTION);
    } else {
        assert!(e.dipole.is_none());
        let q = e.quadrupole.as_ref().unwrap();
        assert_eq!(
            q.traceless_au.map(|row| row.map(f64::to_bits)),
            expected
                .quadrupole
                .traceless_au
                .map(|row| row.map(f64::to_bits))
        );
        assert_eq!(
            q.debye_angstrom.map(|row| row.map(f64::to_bits)),
            expected
                .quadrupole
                .debye_angstrom()
                .map(|row| row.map(f64::to_bits))
        );
        assert_eq!(
            q.origin_bohr.map(f64::to_bits),
            expected.quadrupole.origin.map(f64::to_bits)
        );
        assert_eq!(
            q.electron_count.to_bits(),
            expected.electron_count.to_bits()
        );
        assert_eq!(q.convention, ecp::CONVENTION);
    }
}

#[test]
fn rhf_nacl_matches_native_moments_and_energy() {
    family("ECP-RHF", None);
}
#[test]
fn uhf_fecl_matches_native_moments_and_energy() {
    family("ECP-UHF", None);
}
#[test]
fn roothaan_fecl_matches_native_moments_and_energy() {
    family("ECP-ROHF", Some("roothaan"));
}

#[test]
fn nonconverged_fecl_roothaan_reference_never_publishes_a_property() {
    // The 2.38-Angstrom geometry is the one the first property probe found
    // not to converge. Since the integral kernel's rounding moved it does,
    // so the iteration cap now keeps the reference unconverged: what is
    // tested is that an unconverged reference publishes nothing, not where
    // the solver fails on its own. Nearby 4.5-Bohr parity cases do not
    // establish root continuity.
    let ctx = Ctx::new();
    let mut db = SqliteStore::in_memory().unwrap();
    for prop in ["dipole", "quadrupole"] {
        let mut request = job("ECP-ROHF", prop, "Fe 0 0 0\nCl 0 0 2.38", 6);
        request.engine.max_iterations = Some(6);
        let result = store::execute_cached(&ctx, &request, Some(&mut db)).unwrap();
        assert_eq!(result.status, Status::Fail);
        assert_eq!(result.error.unwrap().code(), "SCF_NO_CONV");
        assert!(!result.diag.converged && result.ecp.is_none() && result.props.is_none());
        assert!(
            db.lookup(&CacheKey::of(&request).unwrap())
                .unwrap()
                .is_none()
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}
#[test]
fn davidson_fecl_matches_native_moments_and_energy() {
    family("ECP-ROHF", Some("davidson"));
}

#[test]
fn canonicalization_controls_admission_and_legacy_absence_are_explicit() {
    let ctx = Ctx::new();
    let energy = atom("energy");
    let plain = execute(&ctx, &energy).unwrap();
    assert_eq!(plain.status, Status::Warn);
    let value = serde_json::to_value(&plain).unwrap();
    assert!(value["ecp"].get("dipole").is_none() && value["ecp"].get("quadrupole").is_none());
    let base = canonical_spec(&energy).unwrap();
    let base_plan = plan_with_ctx(&ctx, &energy).unwrap();
    for prop in ["dipole", "quadrupole"] {
        let mut request = atom(prop);
        let canonical = canonical_spec(&request).unwrap();
        assert_eq!(canonical.engine, base.engine);
        assert_eq!(canonical.method, base.method);
        assert_ne!(
            canonical.content_hash().unwrap(),
            base.content_hash().unwrap()
        );
        request.task.prop = prop.to_uppercase();
        assert_eq!(canonical_spec(&request).unwrap(), canonical);
        assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
        let from_toml = JobSpec::from_toml(&request.to_toml().unwrap()).unwrap();
        assert_eq!(canonical_spec(&from_toml).unwrap(), canonical);
        let plan = plan_with_ctx(&ctx, &request).unwrap();
        assert!(plan.memory.required_bytes > base_plan.memory.required_bytes);
        let exact = Ctx::new().with_memory_limit(plan.memory.required_bytes);
        let r = execute(&exact, &request).unwrap();
        passed(&r);
        assert_eq!(r.energy, plain.energy);
        assert_eq!(exact.memory().used(), 0);
        let held = exact.reserve_memory(1).unwrap();
        let refused = execute(&exact, &request).unwrap();
        assert_eq!(refused.status, Status::Fail);
        assert_eq!(refused.error.unwrap().code(), "MEM_EXCEEDED");
        assert!(refused.ecp.is_none());
        assert_eq!(exact.memory().used(), 1);
        drop(held);
        let short = Ctx::new().with_memory_limit(plan.memory.required_bytes - 1);
        assert_eq!(
            execute(&short, &request).unwrap().error.unwrap().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        let cancelled = Ctx::new();
        cancelled.cancel_token().cancel();
        assert_eq!(
            execute(&cancelled, &request).unwrap().error.unwrap().code(),
            "CANCELLED"
        );
        assert_eq!(cancelled.memory().used(), 0);
        request.engine.convergence = Some(1e-8);
        assert!(canonical_spec(&request).is_ok());
        request.engine.guess = Some("sad".into());
        assert!(canonical_spec(&request).is_err());
    }
    for prop in ["hyperpolarizability", "dotriacontapole"] {
        assert!(canonical_spec(&atom(prop)).is_err());
    }
    let mut frequency = atom("frequencies");
    assert!(canonical_spec(&frequency).is_ok());
    frequency.method.method = "ECP-ROHF".into();
    let shared = canonical_spec(&frequency).unwrap();
    assert_eq!(shared.engine.rohf_convention.as_deref(), Some("roothaan"));
    assert_eq!(shared.engine.hessian_response.as_deref(), Some("analytic"));
    assert_eq!(shared.engine.max_iterations, Some(256));
    for method in ["ECP-RKS", "ECP-UKS"] {
        frequency.method.method = method.into();
        assert!(canonical_spec(&frequency).is_err());
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn cache_replay_rejects_every_changed_missing_or_unrequested_moment() {
    let ctx = Ctx::new();
    let mut db = SqliteStore::in_memory().unwrap();
    for prop in ["dipole", "quadrupole"] {
        let request = atom(prop);
        let key = CacheKey::of(&request).unwrap();
        let clean = store::execute_cached(&ctx, &request, Some(&mut db)).unwrap();
        passed(&clean);
        assert!(
            store::execute_cached(&ctx, &request, Some(&mut db))
                .unwrap()
                .run
                .cached
        );
        let base = serde_json::to_value(&clean).unwrap();
        let root = format!("/ecp/{prop}");
        let component = if prop == "dipole" {
            "au/0"
        } else {
            "traceless_au/0/1"
        };
        let converted = if prop == "dipole" {
            "debye/0"
        } else {
            "debye_angstrom/0/1"
        };
        for (pointer, value) in [
            (format!("{root}/convention"), json!("wrong")),
            (format!("{root}/origin_bohr/0"), json!(9.)),
            (format!("{root}/electron_count"), json!(11.)),
            (format!("{root}/{component}"), json!(1.)),
            (format!("{root}/{converted}"), json!(2.)),
            (root.clone(), Value::Null),
        ] {
            let mut value0 = base.clone();
            *value0.pointer_mut(&pointer).unwrap() = value;
            db.record(&key, &serde_json::from_value(value0).unwrap(), None)
                .unwrap();
            let fresh = store::execute_cached(&ctx, &request, Some(&mut db)).unwrap();
            passed(&fresh);
            assert!(!fresh.run.cached, "{pointer}");
            assert_eq!(fresh.ecp, clean.ecp);
            assert_eq!(ctx.memory().used(), 0);
        }
        let mut altered = clean.clone();
        if prop == "dipole" {
            altered
                .ecp
                .as_mut()
                .unwrap()
                .dipole
                .as_mut()
                .unwrap()
                .magnitude_debye = 2.;
        } else {
            altered
                .ecp
                .as_mut()
                .unwrap()
                .quadrupole
                .as_mut()
                .unwrap()
                .traceless_au[0][0] = 2.;
        }
        db.record(&key, &altered, None).unwrap();
        let audit =
            store::execute_cached_verified(&ctx, &request, &mut db, Verification::default())
                .unwrap();
        assert_eq!(audit.status, Status::Fail);
        assert_eq!(db.lookup(&key).unwrap().unwrap().ecp, altered.ecp);
        let energy = atom("energy");
        let energy_key = CacheKey::of(&energy).unwrap();
        let mut plain = store::execute_cached(&ctx, &energy, Some(&mut db)).unwrap();
        plain.ecp.as_mut().unwrap().dipole = clean.ecp.as_ref().unwrap().dipole.clone();
        plain.ecp.as_mut().unwrap().quadrupole = clean.ecp.as_ref().unwrap().quadrupole.clone();
        db.record(&energy_key, &plain, None).unwrap();
        let fresh = store::execute_cached(&ctx, &energy, Some(&mut db)).unwrap();
        assert!(!fresh.run.cached);
        assert!(
            fresh.ecp.as_ref().unwrap().dipole.is_none()
                && fresh.ecp.as_ref().unwrap().quadrupole.is_none()
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

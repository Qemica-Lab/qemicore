//! Public KS moments retain their actual reference, charge model and full replay.
use qemicore_basis::ecp_library;
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_dft::{
    ecp::{self as dft, Spin},
    functional::{
        Functional,
        b3lyp::B3lyp,
        lda::Svwn,
        mixture::Mixture,
        pbe::{Pbe, Pbe0},
    },
    grid::GridSettings,
};
use qemicore_ints::relativistic::semilocal::Site;
use qemicore_mol::io;
use qemicore_props::ecp;
use qemicore_workflow::{
    execute,
    plan::plan_with_ctx,
    settings::canonical_spec,
    store::{self, CacheKey, ResultStore, SqliteStore, Verification},
};
use serde_json::{Value, json};

#[path = "ecp_ks_moments/guards.rs"]
mod guards;
#[path = "ecp_ks_moments/reference.rs"]
mod reference;

fn request(prop: &str) -> JobSpec {
    serde_json::from_value(json!({
        "mol":{"geom":"Na 0 0 0\nH 1.85 0.1 -0.05"},
        "method":{"method":"ECP-RKS","basis":"LANL2DZ+6-31G","functional":"PBE0"},
        "task":{"prop":prop}, "engine":{"grid":{"preset":"coarse"}}
    }))
    .unwrap()
}

fn passed(r: &CalcResult, prop: &str) {
    assert_eq!(r.status, Status::Warn, "{:?}", r.error);
    assert!(r.error.is_none() && r.diag.converged);
    assert!(r.props.is_none() && r.gradient.is_none());
    let e = r.ecp.as_ref().unwrap();
    assert!(e.ks.is_some() && e.plan.ks.is_some());
    assert!(e.gradient.is_none() && e.optimization.is_none());
    assert!(!e.physical_accuracy_certified && !e.stability_analyzed);
    assert_eq!(
        e.plan.identity.convention,
        "native-paired-valence-ks-moments/1"
    );
    assert_eq!(e.dipole.is_some(), prop == "dipole");
    assert_eq!(e.quadrupole.is_some(), prop == "quadrupole");
    assert!(
        r.unc
            .omitted
            .iter()
            .any(|s| s.contains("energy budget does not bound these moments"))
    );
    assert!(
        r.unc
            .omitted
            .iter()
            .any(|s| s.contains("core-density corrections"))
    );
}

fn functional(job: &JobSpec) -> Box<dyn Functional> {
    if let Some(xc) = &job.method.xc {
        let terms: Vec<_> = xc.terms.iter().map(|(c, n)| (*c, n.as_str())).collect();
        return Box::new(Mixture::new(&xc.label, xc.exact, &terms).unwrap());
    }
    match job.method.functional.as_str() {
        "SVWN" => Box::new(Svwn),
        "PBE" => Box::new(Pbe),
        "B3LYP" => Box::new(B3lyp),
        _ => Box::new(Pbe0),
    }
}

fn native(job: &JobSpec) -> (f64, ecp::Moments, usize, f64, f64) {
    let ctx = Ctx::new();
    let mol = io::parse(&job.mol.geom, io::Format::Xyz, job.mol.charge, job.mol.mult).unwrap();
    let pair = ecp_library::build(&ctx, &job.method.basis, &mol).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    let mut settings = dft::Settings::default();
    settings.model.envelope.exponent_ratio = 65536;
    settings.model.envelope.scaled_displacement = 256;
    settings.model.scf.convergence = 1e-11;
    settings.model.scf.max_iterations = 256;
    settings.level_shift = job.engine.level_shift.unwrap_or(0.);
    let state = dft::run(
        &ctx,
        &mol,
        pair.basis(),
        &sites,
        settings,
        if job.method.method == "ECP-RKS" {
            Spin::Restricted
        } else {
            Spin::Unrestricted
        },
        functional(job),
        GridSettings::coarse(),
    )
    .unwrap();
    let mut density = state.state.alpha().density.clone();
    for i in 0..density.rows() {
        for j in 0..density.cols() {
            density.set(
                i,
                j,
                density.get(i, j) + state.state.beta().density.get(i, j),
            );
        }
    }
    let moments = ecp::moments(&ctx, &pair, &density).unwrap();
    reference::unshifted(&ctx, &pair, &density, &moments);
    let result = (
        state.state.energy_total(),
        moments,
        state.points,
        state.xc_energy,
        state.integrated_electrons,
    );
    drop(state);
    drop(pair);
    assert_eq!(ctx.memory().used(), 0);
    result
}

fn assert_moment(got: &CalcResult, expected: &ecp::Moments, prop: &str) {
    passed(got, prop);
    let e = got.ecp.as_ref().unwrap();
    if prop == "dipole" {
        let d = e.dipole.as_ref().unwrap();
        assert_eq!(d.convention, ecp::CONVENTION);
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
    } else {
        let q = e.quadrupole.as_ref().unwrap();
        assert_eq!(q.convention, ecp::CONVENTION);
        assert_eq!(
            q.traceless_au.map(|r| r.map(f64::to_bits)),
            expected
                .quadrupole
                .traceless_au
                .map(|r| r.map(f64::to_bits))
        );
        assert_eq!(
            q.debye_angstrom.map(|r| r.map(f64::to_bits)),
            expected
                .quadrupole
                .debye_angstrom()
                .map(|r| r.map(f64::to_bits))
        );
        assert_eq!(
            q.origin_bohr.map(f64::to_bits),
            expected.quadrupole.origin.map(f64::to_bits)
        );
        assert_eq!(
            q.electron_count.to_bits(),
            expected.electron_count.to_bits()
        );
    }
}

#[test]
fn native_ks_densities_and_independent_charge_contractions_match_public_moments() {
    for (name, charge, mult, method) in [
        ("SVWN", 0, 1, "ECP-RKS"),
        ("PBE", 0, 1, "ECP-RKS"),
        ("PBE0", 0, 1, "ECP-RKS"),
        ("B3LYP", 0, 1, "ECP-RKS"),
        ("PBE", -1, 2, "ECP-UKS"),
        ("PBE0", 1, 2, "ECP-UKS"),
    ] {
        let mut job = request("dipole");
        job.method.functional = name.into();
        job.method.method = method.into();
        job.mol.charge = charge;
        job.mol.mult = mult;
        let (energy, moments, points, xc, count) = native(&job);
        for prop in ["dipole", "quadrupole"] {
            job.task.prop = prop.into();
            let result = execute(&Ctx::new(), &job).unwrap();
            assert_moment(&result, &moments, prop);
            assert_eq!(result.energy.total.to_bits(), energy.to_bits());
            let e = result.ecp.as_ref().unwrap();
            let k = e.ks.as_ref().unwrap();
            assert_eq!(
                e.plan,
                plan_with_ctx(&Ctx::new(), &job).unwrap().ecp.unwrap()
            );
            assert_eq!(k.grid_points, points);
            assert_eq!(k.xc_energy.to_bits(), xc.to_bits());
            assert_eq!(k.integrated_electrons.to_bits(), count.to_bits());
        }
    }
}

#[test]
fn composition_identity_shift_workers_and_reports_use_the_actual_ks_reference() {
    let ctx = Ctx::new();
    let mut job = request("dipole");
    job.method.functional.clear();
    job.method.xc = Some(
        serde_json::from_value(json!({"label":"same-label","exact":0.37,
        "terms":[[0.63,"pbe-x"],[0.81,"pbe-c"]]}))
        .unwrap(),
    );
    job.engine.level_shift = Some(0.3);
    let expected = native(&job);
    let got = execute(&ctx, &job).unwrap();
    assert_moment(&got, &expected.1, "dipole");
    let canonical = canonical_spec(&job).unwrap();
    let mut alias = job.clone();
    alias.task.prop = "DIPOLE".into();
    alias.method.method = "ecp-rks".into();
    assert_eq!(canonical_spec(&alias).unwrap(), canonical);
    assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
    for prop in ["energy", "gradient", "quadrupole"] {
        let mut other = job.clone();
        other.task.prop = prop.into();
        assert_ne!(CacheKey::of(&job).unwrap(), CacheKey::of(&other).unwrap());
    }
    let mut other = job.clone();
    other.method.xc.as_mut().unwrap().terms[1].0 = 0.62;
    let changed = execute(&ctx, &other).unwrap();
    passed(&changed, "dipole");
    assert_ne!(
        got.ecp.as_ref().unwrap().plan.ks,
        changed.ecp.as_ref().unwrap().plan.ks
    );
    assert_ne!(
        got.ecp.as_ref().unwrap().dipole,
        changed.ecp.as_ref().unwrap().dipole
    );
    for n in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap();
        let next = pool.install(|| execute(&ctx, &job).unwrap());
        assert_eq!(next.ecp, got.ecp);
        assert_eq!(next.energy, got.energy);
        assert_eq!(next.unc, got.unc);
    }
    let report = qemicore_common::report::markdown::render(&got).unwrap();
    assert!(
        report.contains("Valence ECP-DFT") && report.contains("Frozen-core ECP electric dipole")
    );
    assert!(
        report.contains("physical nuclear charge centre")
            && report.contains("energy budget does not bound these moments")
    );
    let caps = qemicore_workflow::capabilities::capabilities_document().unwrap();
    assert_eq!(
        caps["ecp"]["ks"]["properties"],
        json!([
            "energy",
            "gradient",
            "dipole",
            "quadrupole",
            "octupole",
            "hexadecapole",
            "optimize",
            "frequencies",
            "resource"
        ])
    );
    assert_eq!(ctx.memory().used(), 0);
}

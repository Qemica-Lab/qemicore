//! Standalone paired UHF frequencies preserve the native model and full evidence.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::{execute, plan::plan_with_ctx, settings::canonical_spec};
use serde_json::{Value, json};

#[path = "ecp_frequency_jobs/cache.rs"]
mod cache;
#[path = "ecp_frequency_jobs/controls.rs"]
mod controls;
#[path = "ecp_frequency_jobs/guards.rs"]
mod guards;
#[path = "ecp_frequency_jobs/ks.rs"]
mod ks;
#[path = "ecp_frequency_jobs/ks_cache.rs"]
mod ks_cache;
#[path = "ecp_frequency_jobs/ks_guards.rs"]
mod ks_guards;
#[path = "ecp_frequency_jobs/rhf.rs"]
mod rhf;
#[path = "ecp_frequency_jobs/rohf.rs"]
mod rohf;

fn job(geometry: &str, mult: u32) -> JobSpec {
    serde_json::from_value(json!({
        "mol": {"geom":geometry,"mult":mult},
        "method":{"method":"ECP-UHF","basis":"LANL2DZ+6-31G"},
        "task":{"prop":"frequencies"}
    }))
    .unwrap()
}
fn atom() -> JobSpec {
    job("Na 0 0 0", 2)
}
fn passed(r: &CalcResult) {
    assert_eq!(r.status, Status::Warn, "{:?}", r.error);
    assert!(r.error.is_none() && r.diag.converged);
    assert!(r.freq.is_none() && r.freq_analytic.is_none() && r.thermo.is_none());
    let e = r.ecp.as_ref().unwrap();
    assert!(!e.physical_accuracy_certified && !e.stability_analyzed);
    let f = e.frequencies.as_ref().unwrap();
    assert_eq!(f.harmonic.reference, "ECP-UHF");
    assert_eq!(f.harmonic.scf_evaluations, 1);
    assert_eq!(
        f.harmonic.reference_energy_hartree.to_bits(),
        r.energy.total.to_bits()
    );
    assert!(f.harmonic.infrared.is_none() && f.harmonic.raman.is_none());
    assert!(
        r.warnings
            .iter()
            .any(|w| w.code == "ECP_ACCURACY_UNCALIBRATED")
    );
    assert!(
        r.unc
            .omitted
            .iter()
            .any(|s| s.contains("ECP harmonic modes"))
    );
}

#[test]
fn paired_nah_matches_native_reference_hessian_modes_and_every_radial_channel() {
    use qemicore_basis::ecp_library;
    use qemicore_ints::relativistic::semilocal::{Site, analytic};
    use qemicore_scf::model::response::{Reference, Settings, hessian};
    let ctx = Ctx::new();
    let spec = job("Na 0 0 0\nH 1.85 0.1 -0.05", 1);
    let plan = plan_with_ctx(&ctx, &spec).unwrap();
    let result = execute(&ctx, &spec).unwrap();
    passed(&result);
    assert_eq!(Some(&result.ecp.as_ref().unwrap().plan), plan.ecp.as_ref());
    assert_eq!(ctx.memory().used(), 0);
    let mol = qemicore_mol::io::parse(&spec.mol.geom, qemicore_mol::io::Format::Xyz, 0, 1).unwrap();
    let pair = ecp_library::build(&ctx, &spec.method.basis, &mol).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    let reference = Reference::new(
        &ctx,
        pair.molecule(),
        pair.basis(),
        &sites,
        Settings {
            envelope: analytic::extended::Envelope {
                exponent_ratio: 65536,
                scaled_displacement: 256,
            },
            ..Settings::default()
        },
    )
    .unwrap();
    let expected = reference.hessian(hessian::Settings::default()).unwrap();
    let modes = qemicore_opt::vibrations::run(&ctx, &mol, &expected.matrix).unwrap();
    let got = result.ecp.as_ref().unwrap().frequencies.as_ref().unwrap();
    assert_eq!(
        result.energy.total.to_bits(),
        reference.state().energy_total().to_bits()
    );
    assert_eq!(got.harmonic.gradient_hartree_per_bohr, expected.gradient);
    for i in 0..6 {
        for j in 0..6 {
            assert_eq!(
                got.harmonic.hessian_hartree_per_bohr2[i][j].to_bits(),
                expected.matrix.get(i, j).to_bits()
            );
        }
    }
    assert_eq!(got.harmonic.wavenumbers, modes.wavenumbers);
    assert_eq!(got.harmonic.response_iterations, expected.iterations);
    assert_eq!(got.harmonic.response_residuals, expected.residuals);
    assert_eq!(
        got.harmonic.zero_point_energy.to_bits(),
        modes.zero_point_energy.to_bits()
    );
    assert_eq!(
        got.harmonic.normal_modes.modes.len(),
        modes.normal_modes.len()
    );
    for (g, e) in got
        .harmonic
        .normal_modes
        .modes
        .iter()
        .zip(&modes.normal_modes)
    {
        assert_eq!(g.displacements, e.displacements);
    }
    same_radial(got, &expected);
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "FREQ_NOT_STATIONARY")
    );
    let markdown = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(markdown.contains("Native analytic ECP-UHF Hessian"));
    assert!(
        markdown.contains("ecp.frequencies.harmonic") && markdown.contains("raw radial evidence")
    );
    assert!(!markdown.contains("Hessian and analytic IR"));
    assert!(serde_json::to_vec(&result).unwrap().len() < 4 << 20);
}

fn same_radial(
    got: &qemicore_common::schema::ecp::frequency::EcpFrequencies,
    expected: &qemicore_scf::model::response::hessian::Hessian<'_>,
) {
    same_radial_parts(got, &expected.directional_refinement, &expected.refinement);
}

fn same_radial_parts(
    got: &qemicore_common::schema::ecp::frequency::EcpFrequencies,
    directions: &[Vec<qemicore_ints::relativistic::semilocal::analytic::Refinement>],
    pairs: &[qemicore_scf::model::response::hessian::PairRefinement],
) {
    assert_eq!(got.directional_refinement.len(), directions.len());
    for (g, e) in got.directional_refinement.iter().zip(directions) {
        assert_eq!(g.len(), e.len());
        for (g, e) in g.iter().zip(e) {
            assert_eq!(
                (g.atom, g.radial_order, g.comparison_order),
                (e.atom, e.radial_order, e.comparison_order)
            );
            same_changes(&g.value, &e.value);
            same_changes(&g.derivative, e.derivative.as_ref().unwrap());
        }
    }
    assert_eq!(got.mixed_refinement.len(), pairs.len());
    for (g, e) in got.mixed_refinement.iter().zip(pairs) {
        assert_eq!(g.coordinates, e.coordinates);
        assert_eq!(g.sites.len(), e.sites.len());
        for (g, e) in g.sites.iter().zip(&e.sites) {
            assert_eq!(
                (g.atom, g.radial_order, g.comparison_order),
                (e.atom, e.radial_order, e.comparison_order)
            );
            for (g, e) in [&g.value, &g.first[0], &g.first[1], &g.mixed]
                .into_iter()
                .zip([&e.value, &e.first[0], &e.first[1], &e.mixed])
            {
                same_changes(g, e);
            }
        }
    }
}

fn same_changes(
    g: &qemicore_common::schema::ecp::EcpChanges,
    e: &qemicore_ints::relativistic::semilocal::analytic::Changes,
) {
    assert_eq!(g.net.to_bits(), e.net.to_bits());
    assert_eq!(g.term_sum.to_bits(), e.term_sum.to_bits());
    assert_eq!(g.terms.len(), e.terms.len());
    for (g, e) in g.terms.iter().zip(&e.terms) {
        assert_eq!(
            (g.l, g.term_index, g.change.to_bits()),
            (e.l, e.term_index, e.change.to_bits())
        );
    }
}

#[test]
fn light_only_model_matches_native_hessian_and_mass_changes_only_modes() {
    let ctx = Ctx::new();
    let spec = job("H 0 0 0\nH 0 0 .74", 1);
    let result = execute(&ctx, &spec).unwrap();
    passed(&result);
    let a = &result
        .ecp
        .as_ref()
        .unwrap()
        .frequencies
        .as_ref()
        .unwrap()
        .harmonic;
    let mol = qemicore_mol::io::parse(&spec.mol.geom, qemicore_mol::io::Format::Xyz, 0, 1).unwrap();
    let basis = qemicore_basis::BasisSet::build("6-31G", &mol).unwrap();
    let native = qemicore_scf::cphf::directional::unrestricted::molecular::Reference::new(
        &ctx, &mol, &basis,
    )
    .unwrap();
    let hessian = native.hessian().unwrap();
    for i in 0..6 {
        for j in 0..6 {
            assert!((a.hessian_hartree_per_bohr2[i][j] - hessian.matrix.get(i, j)).abs() < 2e-9);
        }
    }
    drop(hessian);
    drop(native);
    let mut heavy = spec;
    heavy.engine.thermo = Some(qemicore_common::schema::job::ThermoSpec {
        masses_u: Some(a.normal_modes.masses_u.iter().map(|m| 2. * m).collect()),
        ..qemicore_common::schema::job::ThermoSpec::default()
    });
    let heavy = execute(&ctx, &heavy).unwrap();
    passed(&heavy);
    let b = &heavy
        .ecp
        .as_ref()
        .unwrap()
        .frequencies
        .as_ref()
        .unwrap()
        .harmonic;
    assert_ne!(result.run.id, heavy.run.id);
    assert_eq!(a.hessian_hartree_per_bohr2, b.hessian_hartree_per_bohr2);
    assert_eq!(result.energy.total.to_bits(), heavy.energy.total.to_bits());
    assert_eq!(a.wavenumbers.len(), 1);
    assert!((b.wavenumbers[0] * 2_f64.sqrt() - a.wavenumbers[0]).abs() < 1e-8);
    assert!(
        heavy
            .ecp
            .as_ref()
            .unwrap()
            .frequencies
            .as_ref()
            .unwrap()
            .mixed_refinement
            .iter()
            .all(|p| p.sites.is_empty())
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn atomic_translation_limit_and_worker_identity_keep_complete_results() {
    let mut baseline = None;
    for workers in [1, 2, 8] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| execute(&Ctx::new(), &atom()).unwrap());
        passed(&result);
        let e = result.ecp.as_ref().unwrap();
        let h = &e.frequencies.as_ref().unwrap().harmonic;
        assert!(h.wavenumbers.is_empty() && h.normal_modes.modes.is_empty());
        assert_eq!((h.response_evaluations, h.mixed_evaluations), (3, 6));
        assert!(
            h.hessian_hartree_per_bohr2
                .iter()
                .flatten()
                .all(|v| v.abs() < 1e-10)
        );
        let bytes = serde_json::to_vec(e).unwrap();
        if let Some(base) = &baseline {
            assert_eq!(&bytes, base);
        } else {
            baseline = Some(bytes);
        }
    }
}

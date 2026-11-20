//! Public Fe jobs against independently retained raw numerical fixtures.
#[path = "../../crates/qemicore-ints/tests/fixtures/lanl2dz_fe.rs"]
mod fixture;

use qemicore_basis::ecp_library;
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
    units::Length,
};
use qemicore_ints::relativistic::semilocal::{Site, analytic::extended::Envelope};
use qemicore_mol::{Point, io};
use qemicore_scf::{
    model::{
        self,
        extended::{self, gradient},
    },
    rohf::Convention,
};
use qemicore_workflow::{
    execute,
    plan::plan_with_ctx,
    settings::canonical_spec,
    store::{self, SqliteStore},
};
use serde_json::json;

const ENVELOPE: Envelope = Envelope {
    exponent_ratio: 65536,
    scaled_displacement: 256,
};

fn job(method: &str, convention: Option<&str>, prop: &str, molecular: bool) -> JobSpec {
    let geom = if molecular {
        format!("Fe 0 0 0\nCl 0 0 {:.17}", Length::bohr(4.5).as_angstrom())
    } else {
        "Fe 0 0 0".into()
    };
    let mut value = json!({"mol":{"geom":geom,"mult":if molecular {6} else {5}},
        "method":{"method":method,"basis":"LANL2DZ"},"task":{"prop":prop}});
    if let Some(convention) = convention {
        value["engine"]["rohf_convention"] = json!(convention);
    }
    serde_json::from_value(value).unwrap()
}

fn passed(result: &CalcResult) {
    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
    assert!(result.error.is_none() && result.diag.converged);
    let ecp = result.ecp.as_ref().unwrap();
    assert_eq!(
        ecp.plan.identity.data_hash,
        ecp_library::entries()[0].data_hash
    );
    assert!(
        ecp.plan
            .citations
            .iter()
            .any(|s| s == "doi:10.1063/1.448975")
    );
    assert_eq!(ecp.plan.data_license, "BSD-3-Clause");
    assert!(!ecp.physical_accuracy_certified && !ecp.stability_analyzed);
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "ECP_ACCURACY_UNCALIBRATED")
    );
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|s| s.contains("ECP transferability"))
    );
    assert_eq!(ecp.refinement[0].changes.terms.len(), 10);
    if ecp.refinement.len() == 2 {
        assert_eq!(ecp.refinement[1].changes.terms.len(), 11);
    }
}

#[test]
fn plans_and_pairing_keep_physical_identity_and_exact_independent_fixture_rows() {
    assert!(fixture::NOTICE.contains("POSSIBILITY OF SUCH DAMAGE."));
    assert!(fixture::SOURCES[0].contains("10.1063/1.448975"));
    assert!(fixture::SOURCES[1].contains("10.1063/1.448800"));
    let ctx = Ctx::new();
    for molecular in [false, true] {
        let request = job("ECP-UHF", None, "energy", molecular);
        let plan = plan_with_ctx(&ctx, &request).unwrap();
        assert_eq!(plan.formula, if molecular { "ClFe" } else { "Fe" });
        assert_eq!(plan.basis.functions, if molecular { 30 } else { 22 });
        let identity = plan.ecp.unwrap();
        assert_eq!(identity.physical_electrons, if molecular { 43 } else { 26 });
        assert_eq!(
            identity.removed_core_electrons,
            if molecular { 20 } else { 10 }
        );
        assert_eq!(
            (identity.alpha_electrons, identity.beta_electrons),
            if molecular { (14, 9) } else { (10, 6) }
        );
        assert_eq!(
            identity.effective_charges,
            if molecular { vec![16, 7] } else { vec![16] }
        );
        let parsed = io::parse(&request.mol.geom, io::Format::Xyz, 0, request.mol.mult).unwrap();
        let (mol, basis) = if molecular {
            fixture::molecule(parsed.atoms[1].position.z, Point::bohr(0., 0., 0.))
        } else {
            fixture::atom(26)
        };
        assert_eq!(parsed, mol);
        let pair = ecp_library::build(&ctx, "LANL2DZ", &parsed).unwrap();
        assert_eq!(pair.basis().shells, basis.shells);
        assert_eq!(pair.potentials()[0], fixture::potential(26));
        if molecular {
            assert_eq!(pair.potentials()[1], fixture::potential(17));
        }
        drop(pair);
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn spin_matches(convention: Option<Convention>) {
    let method = if convention.is_some() {
        "ECP-ROHF"
    } else {
        "ECP-UHF"
    };
    let label = convention.map(|c| match c {
        Convention::Roothaan => "roothaan",
        Convention::Davidson => "davidson",
    });
    let ctx = Ctx::new();
    for prop in ["energy", "gradient"] {
        let request = job(method, label, prop, true);
        let parsed = io::parse(&request.mol.geom, io::Format::Xyz, 0, 6).unwrap();
        let (mol, basis) = fixture::molecule(parsed.atoms[1].position.z, Point::bohr(0., 0., 0.));
        let potentials = [fixture::potential(26), fixture::potential(17)];
        let sites: Vec<_> = potentials
            .iter()
            .enumerate()
            .map(|(atom, potential)| Site { atom, potential })
            .collect();
        let settings = extended::Settings {
            envelope: ENVELOPE,
            scf: model::Settings {
                convergence: 1e-11,
                max_iterations: 256,
                ..Default::default()
            },
        };
        let controls = gradient::Settings {
            envelope: ENVELOPE,
            ..Default::default()
        };
        let (energy, grad) = if prop == "gradient" {
            if let Some(c) = convention {
                let g = gradient::rohf(&ctx, &mol, &basis, &sites, controls, c)
                    .unwrap()
                    .result;
                (g.reference.energy_total(), Some(g.gradient.clone()))
            } else {
                let g = gradient::uhf(&ctx, &mol, &basis, &sites, controls)
                    .unwrap()
                    .result;
                (g.reference.energy_total(), Some(g.gradient.clone()))
            }
        } else if let Some(c) = convention {
            (
                extended::run_rohf(&ctx, &mol, &basis, &sites, settings, c)
                    .unwrap()
                    .result
                    .energy_total(),
                None,
            )
        } else {
            (
                extended::run_uhf(&ctx, &mol, &basis, &sites, settings)
                    .unwrap()
                    .result
                    .energy_total(),
                None,
            )
        };
        assert_eq!(ctx.memory().used(), 0);
        let result = execute(&ctx, &request).unwrap();
        passed(&result);
        assert_eq!(result.formula, "ClFe");
        assert_eq!(result.energy.total.to_bits(), energy.to_bits());
        assert_eq!(
            result.gradient.as_ref().map(|g| &g.components),
            grad.as_ref()
        );
        let report = qemicore_common::report::markdown::render(&result).unwrap();
        assert!(report.contains("ClFe") && report.contains("effective-ion repulsion"));
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn fecl_uhf_energy_and_gradient_match_independent_native_fixture() {
    spin_matches(None);
}
#[test]
fn fecl_roothaan_energy_and_gradient_match_independent_native_fixture() {
    spin_matches(Some(Convention::Roothaan));
}
#[test]
fn fecl_davidson_energy_and_gradient_match_independent_native_fixture() {
    spin_matches(Some(Convention::Davidson));
}

#[test]
fn closed_valence_iron_ion_uses_rhf_without_changing_physical_charge() {
    let ctx = Ctx::new();
    let mut request = job("ECP-RHF", None, "gradient", false);
    request.mol.charge = 8;
    request.mol.mult = 1;
    let result = execute(&ctx, &request).unwrap();
    passed(&result);
    let plan = &result.ecp.as_ref().unwrap().plan;
    assert_eq!(plan.physical_electrons, 18);
    assert_eq!(plan.removed_core_electrons, 10);
    assert_eq!((plan.alpha_electrons, plan.beta_electrons), (4, 4));
    let (mut mol, basis) = fixture::atom(26);
    mol.charge = 8;
    mol.multiplicity = 1;
    let potential = fixture::potential(26);
    let native = gradient::rhf(
        &ctx,
        &mol,
        &basis,
        &[Site {
            atom: 0,
            potential: &potential,
        }],
        gradient::Settings {
            envelope: ENVELOPE,
            ..Default::default()
        },
    )
    .unwrap()
    .result;
    assert_eq!(
        result.energy.total.to_bits(),
        native.reference.scf.energy_total.to_bits()
    );
    assert_eq!(
        result.gradient.as_ref().unwrap().components,
        native.gradient
    );
    drop(native);
    assert!(
        result.gradient.as_ref().unwrap().components[0]
            .iter()
            .all(|x| x.abs() < 1e-10)
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn iron_cache_replays_and_stale_nacl_bundle_identities_are_refused() {
    let ctx = Ctx::new();
    let request = job("ECP-UHF", None, "energy", false);
    let mut db = SqliteStore::in_memory().unwrap();
    let first = store::execute_cached(&ctx, &request, Some(&mut db)).unwrap();
    let second = store::execute_cached(&ctx, &request, Some(&mut db)).unwrap();
    passed(&first);
    passed(&second);
    assert!(!first.run.cached && second.run.cached);
    assert_eq!(first.energy, second.energy);
    assert_eq!(first.ecp, second.ecp);
    let canonical = canonical_spec(&request).unwrap();
    assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
    let mut stale = canonical;
    stale.method.ecp.as_mut().unwrap().data_hash =
        "0c42beac562c5bd77c7632e39f4af5601d67bf65741682bd6586ce4c2d3df1e6".into();
    assert!(canonical_spec(&stale).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn iron_domain_metadata_and_live_resource_limits_never_fall_back() {
    let request = job("ECP-UHF", None, "gradient", true);
    let ctx = Ctx::new();
    let plan = plan_with_ctx(&ctx, &request).unwrap();
    let live = Ctx::new().with_memory_limit(plan.memory.required_bytes);
    let held = live.reserve_memory(1).unwrap();
    assert_eq!(
        execute(&live, &request).unwrap().error.unwrap().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(live.memory().used(), 1);
    drop(held);
    ctx.cancel_token().cancel();
    let cancelled = execute(&ctx, &request).unwrap();
    assert_eq!(cancelled.status, Status::Fail);
    assert_eq!(cancelled.error.unwrap().code(), "CANCELLED");
    assert!(cancelled.ecp.is_none());
    assert_eq!(ctx.memory().used(), 0);
    for changes in [
        json!({"mol":{"geom":"Fe 0 0 0\nFe 0 0 3","mult":1}}),
        json!({"mol":{"geom":"Fe 0 0 0\nH 0 0 3","mult":2}}),
        json!({"method":{"method":"RHF","basis":"LANL2DZ"}}),
        json!({"engine":{"guess":"sad"}}),
    ] {
        let mut value = serde_json::to_value(&request).unwrap();
        for (key, row) in changes.as_object().unwrap() {
            value[key] = row.clone();
        }
        let invalid: JobSpec = serde_json::from_value(value).unwrap();
        assert!(plan_with_ctx(&Ctx::new(), &invalid).is_err(), "{changes}");
    }
    // Frequencies were refused while Fe had no tabulated mass; since the
    // element table reached krypton (2026-10-20) Fe carries its most-abundant
    // isotope mass, so the frequency plan is admitted.
    let mut value = serde_json::to_value(&request).unwrap();
    value["task"] = json!({"prop":"frequencies"});
    let frequencies: JobSpec = serde_json::from_value(value).unwrap();
    assert!(plan_with_ctx(&Ctx::new(), &frequencies).is_ok());
}

#[test]
fn iron_cartesian_optimization_needs_no_invented_mass_and_retains_final_state() {
    let ctx = Ctx::new();
    let mut request = job("ECP-UHF", None, "optimize", true);
    let mut value = serde_json::to_value(&request).unwrap();
    value["engine"]["opt"] = json!({"max_cycles":1});
    request = serde_json::from_value(value).unwrap();
    let result = execute(&ctx, &request).unwrap();
    assert_eq!(result.status, Status::Fail, "{:?}", result.error);
    assert_eq!(result.error.as_ref().unwrap().code(), "OPT_NO_CONV");
    let opt = result.opt.as_ref().unwrap();
    let journal = result.ecp.as_ref().unwrap().optimization.as_ref().unwrap();
    assert_eq!(opt.cycles, 1);
    assert_ne!(journal.requested_geometry, opt.geometry);
    assert_eq!(journal.final_evaluation.geometry, opt.geometry);
    assert_eq!(
        journal.final_evaluation.energy.to_bits(),
        result.energy.total.to_bits()
    );
    assert_eq!(
        journal.final_evaluation.gradient,
        result.gradient.as_ref().unwrap().components
    );
    let xyz: Vec<_> = ["Fe", "Cl"]
        .iter()
        .zip(&opt.geometry)
        .map(|(s, p)| {
            format!(
                "{s} {:.17} {:.17} {:.17}",
                Length::bohr(p[0]).as_angstrom(),
                Length::bohr(p[1]).as_angstrom(),
                Length::bohr(p[2]).as_angstrom()
            )
        })
        .collect();
    request.mol.geom = xyz.join("\n");
    request.task.prop = "gradient".into();
    request.engine.opt = None;
    let final_state = execute(&ctx, &request).unwrap();
    passed(&final_state);
    assert!((final_state.energy.total - result.energy.total).abs() < 1e-10);
    for (a, b) in final_state
        .gradient
        .unwrap()
        .components
        .iter()
        .flatten()
        .zip(result.gradient.unwrap().components.iter().flatten())
    {
        assert!((a - b).abs() < 1e-9);
    }
    assert_eq!(ctx.memory().used(), 0);
}

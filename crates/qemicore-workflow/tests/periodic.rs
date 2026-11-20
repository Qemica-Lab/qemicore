//! Native periodic jobs on the existing schemas, plans, stores and containers.
#[path = "periodic/assignment.rs"]
mod assignment;
#[path = "periodic/automatic.rs"]
mod automatic;
#[path = "periodic/fitting.rs"]
mod fitting;
#[path = "periodic/kmesh.rs"]
mod kmesh;
#[path = "periodic/symmetry.rs"]
mod symmetry;
use qemicore_common::{
    ctx::Ctx,
    schema::{
        error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind},
        job::JobSpec,
        result::{CalcResult, Status},
    },
    units::{Charge, Energy, Length},
};
use qemicore_pbc::{ewald, poscar};
use qemicore_workflow::{
    container::sqlite::Campaign,
    execute, periodic, plan,
    query::{self, Query, QueryRow},
    settings,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

const POSCAR: &str = "salt\n1\n2 0 0\n0 2 0\n0 0 2\nNa Cl\n1 1\nDirect\n0 0 0\n.5 .5 .5\n";
const CIF: &str = "data_salt\n_cell_length_a 2.000(1)\n_cell_length_b 2\n_cell_length_c 2\n_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n_space_group_IT_number 1\n_chemical_name_common 'test salt'\nloop_\n_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\nNa 0 0 0\nCl .5 .5 .5\n";
fn document() -> Value {
    json!({"mol":{"geom":POSCAR,"format":"poscar"},"method":{"method":"EWALD","basis":"none"},"cell":{"periodic":[true,true,true],"charges_e":[1.,-1.],"ewald":{"screening_length_bohr":1.,"real_cutoff_bohr":6.,"reciprocal_cutoff_hartree":12.,"charge_policy":"require_neutral","max_real_trials":1_000_000,"max_reciprocal_trials":1_000_000}}})
}
fn spec(v: &Value) -> JobSpec {
    JobSpec::from_json(&v.to_string()).unwrap()
}
fn cif_document() -> Value {
    let mut v = document();
    v["mol"] = json!({"geom":CIF,"format":"cif"});
    v["cell"]["cif_tolerance_bohr"] = json!(1e-7);
    v
}
fn run(v: &Value) -> CalcResult {
    execute(&Ctx::new(), &spec(v)).unwrap()
}
fn scratch() -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "qemicore-periodic-jobs-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&dir).unwrap();
    dir
}

#[test]
fn standard_job_matches_native_energy_forces_and_complete_cell_document() {
    let v = document();
    let s = spec(&v);
    let ctx = Ctx::new();
    let result = execute(&ctx, &s).unwrap();
    assert_eq!(result.status, Status::Warn);
    let c = poscar::parse(&ctx, POSCAR, [true; 3]).unwrap();
    let native = ewald::compute(
        &ctx,
        &c,
        &[Charge::elementary(1.), Charge::elementary(-1.)],
        ewald::Settings {
            screening_length: Length::bohr(1.),
            real_cutoff: Length::bohr(6.),
            reciprocal_cutoff: Energy::hartree(12.),
            charge_policy: ewald::ChargePolicy::RequireNeutral,
            max_real_trials: 1_000_000,
            max_reciprocal_trials: 1_000_000,
        },
    )
    .unwrap();
    assert_eq!(
        result.energy.total.to_bits(),
        native.components().total.as_hartree().to_bits()
    );
    let cell = result.cell.as_ref().unwrap();
    assert_eq!(cell.crystal_hash, c.content_hash(&ctx).unwrap().to_string());
    assert_eq!(
        serde_json::to_value(cell.ewald.as_ref().unwrap()).unwrap(),
        serde_json::from_str::<Value>(&native.to_json(&ctx).unwrap()).unwrap()
    );
    // The bound travels beside that document, not inside it.
    let bound = cell.ewald_truncation_bound.as_ref().unwrap();
    let expected = native.truncation_bound().unwrap();
    assert_eq!(bound.method, ewald::BOUND_METHOD);
    assert_eq!(bound.boundary, "3d_tin_foil");
    assert_eq!(bound.real_hartree, expected.real);
    assert_eq!(bound.reciprocal_hartree, expected.reciprocal);
    assert_eq!(bound.total_hartree, expected.total);
    assert_eq!(cell.sites.len(), 2);
    assert_eq!(cell.periodic, [true; 3]);
    assert!(result.energy.scf.is_nan());
    assert!(result.energy.nuclear.is_nan());
    assert_eq!(result.run.engine, "native-ewald");
    assert_eq!(ctx.memory().used(), 0);
}

/// A flat checkerboard sheet: Na at the corners and Cl at the centres of a
/// 2 Angstrom square, so nearest neighbours are sqrt(2) Angstrom apart.
const SHEET: &str = "sheet\n1\n2 0 0\n0 2 0\n0.3 -0.2 9\nNa Cl\n1 1\nDirect\n0 0 .5\n.5 .5 .5\n";
fn slab_document() -> Value {
    json!({"mol":{"geom":SHEET,"format":"poscar"},"method":{"method":"EWALD","basis":"none"},"cell":{"periodic":[true,true,false],"charges_e":[1.,-1.],"ewald":{"screening_length_bohr":1.5,"real_cutoff_bohr":14.,"reciprocal_cutoff_hartree":100.,"charge_policy":"require_neutral","max_real_trials":1_000_000,"max_reciprocal_trials":1_000_000}}})
}

#[test]
fn slab_job_returns_madelung_energy_and_forces_under_the_2d_vacuum_boundary() {
    let v = slab_document();
    let s = spec(&v);
    let ctx = Ctx::new();
    let result = execute(&ctx, &s).unwrap();
    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
    // Two sites of the alternating square lattice: E = 2 * M / (2 d), with the
    // exact lattice-sum constant M = 4 (sqrt(2) - 1) zeta(1/2) beta(1/2).
    let nearest = Length::angstrom(2.0_f64.sqrt()).as_bohr();
    let expected = -1.615_542_626_712_8 / nearest;
    assert!(
        (result.energy.total - expected).abs() < 2e-10,
        "{} != {expected}",
        result.energy.total
    );
    let cell = result.cell.as_ref().unwrap();
    assert_eq!(cell.periodic, [true, true, false]);
    let summed = cell.ewald.as_ref().unwrap();
    assert_eq!(summed.boundary, "2d_vacuum");
    assert_eq!(summed.schema, "ewald/0.2");
    assert!(summed.stress.is_none());
    assert_eq!(summed.forces_hartree_per_bohr.len(), 2);
    assert!(
        summed
            .forces_hartree_per_bohr
            .iter()
            .flatten()
            .all(|f| f.abs() < 2e-10)
    );
    assert_eq!(
        summed.components_hartree.background.as_hartree().to_bits(),
        0.0_f64.to_bits()
    );
    // The workflow adds nothing to the native sum and retains its document.
    let c = poscar::parse(&ctx, SHEET, [true, true, false]).unwrap();
    let native = ewald::compute(
        &ctx,
        &c,
        &[Charge::elementary(1.), Charge::elementary(-1.)],
        ewald::Settings {
            screening_length: Length::bohr(1.5),
            real_cutoff: Length::bohr(14.),
            reciprocal_cutoff: Energy::hartree(100.),
            charge_policy: ewald::ChargePolicy::RequireNeutral,
            max_real_trials: 1_000_000,
            max_reciprocal_trials: 1_000_000,
        },
    )
    .unwrap();
    assert_eq!(native.boundary(), ewald::Boundary::Slab);
    assert_eq!(
        result.energy.total.to_bits(),
        native.components().total.as_hartree().to_bits()
    );
    assert_eq!(
        serde_json::to_value(summed).unwrap(),
        serde_json::from_str::<Value>(&native.to_json(&ctx).unwrap()).unwrap()
    );
    assert_eq!(ctx.memory().used(), 0);

    // Plan and run agree, and each names its own boundary.
    let p = plan(&s, 1 << 28).unwrap();
    assert_eq!(p.run_id, result.run.id);
    assert_eq!(p.plan, result.plan);
    assert!(
        p.plan
            .rationale
            .starts_with("Explicit 2D vacuum-boundary (slab)")
    );
    assert!(p.plan.rationale.contains("no cell stress"));
    let bulk = spec(&document());
    assert_eq!(
        plan(&bulk, 1 << 28).unwrap().plan.rationale,
        "Explicit 3D tin-foil finite point-charge lattice sum; the run bounds the energy its cutoffs omit where the native bound applies; no electronic SCF, nuclear-charge inference, force/stress truncation bound or floating-point error estimate"
    );
    assert_ne!(CacheKey::of(&s).unwrap(), CacheKey::of(&bulk).unwrap());

    // Containers and the report.
    assert_eq!(
        CalcResult::from_json(&result.to_json().unwrap())
            .unwrap()
            .cell,
        result.cell
    );
    assert_eq!(JobSpec::from_toml(&s.to_toml().unwrap()).unwrap(), s);
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("## Point-charge slab sum"));
    assert!(report.contains("Boundary `2d_vacuum` (schema `ewald/0.2`)"));
    assert!(report.contains("periodic along lattice vectors 1 and 2 only"));
    assert!(report.contains("Lattice vector 3 only locates sites"));
    assert!(!report.contains("Point-charge cell stress"));
    assert!(report.contains("not estimated"));
    let bulk_report = qemicore_common::report::markdown::render(&run(&document())).unwrap();
    assert!(!bulk_report.contains("Point-charge slab sum"));

    let caps = qemicore_workflow::capabilities_document().unwrap();
    let boundaries = &caps["periodic"]["ewald_boundaries"]["supported"];
    assert_eq!(boundaries[0]["boundary"], "3d_tin_foil");
    assert_eq!(boundaries[0]["schema"], "ewald/0.1");
    assert_eq!(boundaries[1]["boundary"], "2d_vacuum");
    assert_eq!(boundaries[1]["schema"], "ewald/0.2");
    assert_eq!(boundaries[1]["stress"], false);
    assert_eq!(boundaries[1]["charge_policies"], json!(["require_neutral"]));
}

/// An alternating chain: Na and Cl one Angstrom apart along the one periodic
/// vector, with both open vectors leaning along it.
const CHAIN: &str = "chain\n1\n2 0 0\n0.3 5 0\n-0.2 0.4 7\nNa Cl\n1 1\nDirect\n0 .3 .2\n.5 .3 .2\n";
fn wire_document() -> Value {
    json!({"mol":{"geom":CHAIN,"format":"poscar"},"method":{"method":"EWALD","basis":"none"},"cell":{"periodic":[true,false,false],"charges_e":[1.,-1.],"ewald":{"screening_length_bohr":1.5,"real_cutoff_bohr":14.,"reciprocal_cutoff_hartree":60.,"charge_policy":"require_neutral","max_real_trials":1_000_000,"max_reciprocal_trials":1_000_000}}})
}

#[test]
fn wire_job_returns_madelung_energy_and_forces_under_the_1d_vacuum_boundary() {
    let v = wire_document();
    let s = spec(&v);
    let ctx = Ctx::new();
    let result = execute(&ctx, &s).unwrap();
    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
    // Two sites of the alternating chain: E = -2 ln 2 / d, the Madelung
    // constant of the linear chain over the nearest-neighbour distance.
    let nearest = Length::angstrom(1.0).as_bohr();
    let expected = -2. * 2.0_f64.ln() / nearest;
    assert!(
        (result.energy.total - expected).abs() < 2e-12,
        "{} != {expected}",
        result.energy.total
    );
    let cell = result.cell.as_ref().unwrap();
    assert_eq!(cell.periodic, [true, false, false]);
    let summed = cell.ewald.as_ref().unwrap();
    assert_eq!(summed.boundary, "1d_vacuum");
    assert_eq!(summed.schema, "ewald/0.3");
    assert!(summed.stress.is_none());
    assert_eq!(summed.forces_hartree_per_bohr.len(), 2);
    assert!(
        summed
            .forces_hartree_per_bohr
            .iter()
            .flatten()
            .all(|f| f.abs() < 2e-12)
    );
    assert_eq!(
        summed.components_hartree.background.as_hartree().to_bits(),
        0.0_f64.to_bits()
    );
    // The workflow adds nothing to the native sum and retains its document.
    let c = poscar::parse(&ctx, CHAIN, [true, false, false]).unwrap();
    let native = ewald::compute(
        &ctx,
        &c,
        &[Charge::elementary(1.), Charge::elementary(-1.)],
        ewald::Settings {
            screening_length: Length::bohr(1.5),
            real_cutoff: Length::bohr(14.),
            reciprocal_cutoff: Energy::hartree(60.),
            charge_policy: ewald::ChargePolicy::RequireNeutral,
            max_real_trials: 1_000_000,
            max_reciprocal_trials: 1_000_000,
        },
    )
    .unwrap();
    assert_eq!(native.boundary(), ewald::Boundary::Wire);
    assert_eq!(
        result.energy.total.to_bits(),
        native.components().total.as_hartree().to_bits()
    );
    assert_eq!(
        serde_json::to_value(summed).unwrap(),
        serde_json::from_str::<Value>(&native.to_json(&ctx).unwrap()).unwrap()
    );
    assert_eq!(ctx.memory().used(), 0);

    // Plan and run agree, and each names its own boundary.
    let p = plan(&s, 1 << 28).unwrap();
    assert_eq!(p.run_id, result.run.id);
    assert_eq!(p.plan, result.plan);
    assert!(
        p.plan
            .rationale
            .starts_with("Explicit 1D vacuum-boundary (wire)")
    );
    assert!(p.plan.rationale.contains("no cell stress"));
    assert!(p.plan.rationale.ends_with("or certified cutoff error"));
    // The same text and controls under the slab or bulk flags are other jobs.
    for flags in [[true, true, false], [true; 3]] {
        let mut other = wire_document();
        other["cell"]["periodic"] = json!(flags);
        assert_ne!(
            CacheKey::of(&s).unwrap(),
            CacheKey::of(&spec(&other)).unwrap()
        );
    }
}

#[test]
fn wire_job_round_trips_containers_and_the_report_and_capabilities_name_the_boundary() {
    let s = spec(&wire_document());
    let result = execute(&Ctx::new(), &s).unwrap();
    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
    assert_eq!(
        CalcResult::from_json(&result.to_json().unwrap())
            .unwrap()
            .cell,
        result.cell
    );
    assert_eq!(JobSpec::from_toml(&s.to_toml().unwrap()).unwrap(), s);
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("## Point-charge wire sum"));
    assert!(report.contains("Boundary `1d_vacuum` (schema `ewald/0.3`)"));
    assert!(report.contains("periodic along lattice vector 1 only"));
    assert!(report.contains("Lattice vectors 2 and 3 only locate sites"));
    assert!(!report.contains("Point-charge cell stress"));
    assert!(!report.contains("Point-charge slab sum"));
    assert!(report.contains("not estimated"));
    for other in [document(), slab_document()] {
        let report = qemicore_common::report::markdown::render(&run(&other)).unwrap();
        assert!(!report.contains("Point-charge wire sum"));
    }

    let caps = qemicore_workflow::capabilities_document().unwrap();
    let boundaries = caps["periodic"]["ewald_boundaries"]["supported"]
        .as_array()
        .unwrap();
    assert_eq!(boundaries.len(), 3);
    let wire = &boundaries[2];
    assert_eq!(wire["boundary"], "1d_vacuum");
    assert_eq!(wire["schema"], "ewald/0.3");
    assert_eq!(wire["periodic_axes"], 1);
    assert_eq!(wire["stress"], false);
    assert_eq!(wire["outputs"], json!(["energy", "forces"]));
    assert_eq!(wire["charge_policies"], json!(["require_neutral"]));
    assert_eq!(wire["reciprocal_kernel"]["argument_min"], 1e-12);
    assert_eq!(wire["reciprocal_kernel"]["argument_max"], 700.0);
    assert_eq!(wire["reciprocal_kernel"]["accuracy_certified"], false);
    assert_eq!(
        caps["periodic"]["ewald_boundaries"]["refused"],
        "zero periodic axes (isolated)"
    );
}

#[test]
fn wire_job_carries_no_bound_or_stress_and_its_cache_requires_the_wire_document() {
    // No truncation bound is derived for a wire: none in the cell block, no
    // budget term, no report section, and the omission and warning are the
    // unbounded ones.
    let s = spec(&wire_document());
    let fresh = execute(&Ctx::new(), &s).unwrap();
    assert_eq!(fresh.status, Status::Warn, "{:?}", fresh.error);
    let cell = fresh.cell.as_ref().unwrap();
    assert!(cell.ewald_truncation_bound.is_none());
    assert!(fresh.unc.terms.is_empty());
    assert_eq!(fresh.unc.omitted, [periodic::UNCERTAINTY_OMISSION]);
    assert_eq!(fresh.warnings.len(), 1);
    assert_eq!(fresh.warnings[0].code, "EWALD_UNCERTAINTY_UNESTIMATED");
    assert_eq!(fresh.warnings[0].message, periodic::UNCERTAINTY_OMISSION);
    let report = qemicore_common::report::markdown::render(&fresh).unwrap();
    assert!(!report.contains("truncation bound"));
    assert!(report.contains("No error terms were reported"));
    let caps = qemicore_workflow::capabilities_document().unwrap();
    let advertised = &caps["periodic"]["ewald_boundaries"]["supported"][2];
    assert_eq!(advertised["truncation_bound"], false);
    assert_eq!(
        advertised["uncertainty_omission"],
        periodic::UNCERTAINTY_OMISSION
    );
    assert!(
        caps["periodic"]["uncertainty_omission_applies_to"]
            .as_str()
            .unwrap()
            .contains("1d_vacuum")
    );

    // A stored wire result is reused; one that carries a stress block, the
    // boundary or schema of another sum, a bulk bound or a rigorous budget
    // term was not produced by this code and is recomputed.
    let bulk = execute(&Ctx::new(), &spec(&document())).unwrap();
    let bulk_cell = bulk.cell.as_ref().unwrap();
    let key = CacheKey::of(&s).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    store.record(&key, &fresh, None).unwrap();
    let hit = execute_cached(&Ctx::new(), &s, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.cell, fresh.cell);
    for mutation in 0..6 {
        let mut value = serde_json::to_value(&fresh).unwrap();
        match mutation {
            0 => {
                value["cell"]["ewald"]["stress"] =
                    serde_json::to_value(bulk_cell.ewald.as_ref().unwrap().stress.as_ref())
                        .unwrap();
            }
            1 => value["cell"]["ewald"]["boundary"] = json!("2d_vacuum"),
            2 => value["cell"]["ewald"]["boundary"] = json!("3d_tin_foil"),
            3 => value["cell"]["ewald"]["schema"] = json!("ewald/0.2"),
            4 => {
                value["cell"]["ewald_truncation_bound"] =
                    serde_json::to_value(bulk_cell.ewald_truncation_bound.as_ref()).unwrap();
            }
            _ => value["unc"]["terms"] = serde_json::to_value(&bulk.unc.terms).unwrap(),
        }
        let foreign: CalcResult = serde_json::from_value(value).unwrap();
        if mutation == 4 {
            // Nor does the report present a bulk bound as a bound on a wire
            // energy: the grafted block is named as not reported.
            let report = qemicore_common::report::markdown::render(&foreign).unwrap();
            assert!(report.contains("## Point-charge truncation block not reported"));
            assert!(
                report.contains(
                    "for boundary `3d_tin_foil`, but its point-charge sum is `1d_vacuum`"
                )
            );
            assert!(!report.contains("## Point-charge energy truncation bound"));
        }
        store.record(&key, &foreign, None).unwrap();
        let computed = execute_cached(&Ctx::new(), &s, Some(&mut store)).unwrap();
        assert!(!computed.run.cached, "mutation {mutation}");
        assert_eq!(computed.cell, fresh.cell);
        assert_eq!(computed.unc, fresh.unc);
        let hit = execute_cached(&Ctx::new(), &s, Some(&mut store)).unwrap();
        assert!(hit.run.cached);
        assert_eq!(hit.energy.total.to_bits(), fresh.energy.total.to_bits());
    }
}

#[test]
fn wire_job_refuses_background_net_charge_and_out_of_range_kernel_and_bending_gives_forces() {
    let mut v = wire_document();
    v["cell"]["ewald"]["charge_policy"] = json!("uniform_background");
    let r = run(&v);
    assert_eq!(r.status, Status::Fail);
    assert_eq!(r.error.as_ref().unwrap().code(), "INVALID_INPUT");
    assert!(
        r.error
            .as_ref()
            .unwrap()
            .to_string()
            .contains("ewald.charge_policy")
    );
    assert!(r.cell.as_ref().unwrap().ewald.is_none());
    assert!(plan(&spec(&v), 1 << 28).is_err());
    let mut v = wire_document();
    v["cell"]["charges_e"] = json!([1., -0.5]);
    let r = run(&v);
    assert_eq!(r.status, Status::Fail);
    assert!(r.error.as_ref().unwrap().to_string().contains("1d_vacuum"));
    assert!(plan(&spec(&v), 1 << 28).is_err());
    // A screening length and reciprocal cutoff that put an included wavevector
    // outside the validated range of the reciprocal kernel: refused by plan and
    // run with the same typed error, which says what to change.
    let mut v = wire_document();
    v["cell"]["ewald"]["screening_length_bohr"] = json!(6.);
    v["cell"]["ewald"]["real_cutoff_bohr"] = json!(54.);
    v["cell"]["ewald"]["reciprocal_cutoff_hartree"] = json!(200.);
    let r = run(&v);
    assert_eq!(r.status, Status::Fail);
    let error = r.error.as_ref().unwrap();
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("ewald.controls"), "{error}");
    assert!(error.to_string().contains("lower the reciprocal cutoff"));
    assert!(r.cell.as_ref().unwrap().ewald.is_none());
    assert_eq!(
        plan(&spec(&v), 1 << 28).unwrap_err().to_string(),
        error.to_string()
    );
    // With the cutoff lowered the same screening length is summed, to the
    // same energy as the reference controls.
    v["cell"]["ewald"]["reciprocal_cutoff_hartree"] = json!(30.);
    let long = run(&v);
    assert_eq!(long.status, Status::Warn, "{:?}", long.error);
    let straight = run(&wire_document());
    assert!((long.energy.total - straight.energy.total).abs() < 2e-12);
    // Moving the anion off the axis: the two sites pull each other back,
    // equal and opposite, the open coordinate is used as given, and the
    // chain is less bound.
    let mut v = wire_document();
    v["mol"]["geom"] = json!(CHAIN.replace(".5 .3 .2", ".5 .35 .2"));
    let r = run(&v);
    assert_eq!(r.status, Status::Warn, "{:?}", r.error);
    let forces = &r
        .cell
        .as_ref()
        .unwrap()
        .ewald
        .as_ref()
        .unwrap()
        .forces_hartree_per_bohr;
    for (up, down) in forces[0].iter().zip(&forces[1]) {
        assert!((up + down).abs() < 2e-12);
    }
    assert!(forces[1][1] < -1e-3, "{forces:?}");
    assert!(r.energy.total > straight.energy.total);
}

#[test]
fn wire_job_names_the_screening_length_where_the_wavevector_box_is_also_too_large() {
    // A period of 100 Angstrom and a screening length 2.6e-7 of it, under the
    // lower end of the kernel range, with a converged cutoff: the wavevector
    // box would hold over seven million vectors, beyond the image limit, and the
    // refusal still names the screening length, from plan and run alike.
    let mut v = wire_document();
    v["mol"]["geom"] = json!(CHAIN.replace("2 0 0", "100 0 0"));
    v["cell"]["ewald"]["screening_length_bohr"] = json!(5e-5);
    v["cell"]["ewald"]["real_cutoff_bohr"] = json!(4.5e-4);
    v["cell"]["ewald"]["reciprocal_cutoff_hartree"] = json!(3.2e10);
    let r = run(&v);
    assert_eq!(r.status, Status::Fail);
    let error = r.error.as_ref().unwrap();
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("ewald.lengths"), "{error}");
    assert!(error.to_string().contains("3.2e-7 of the period"));
    assert!(r.cell.as_ref().unwrap().ewald.is_none());
    assert_eq!(
        plan(&spec(&v), 1 << 28).unwrap_err().to_string(),
        error.to_string()
    );
    // Inside the kernel range the image limit is the refusal.
    v["cell"]["ewald"]["screening_length_bohr"] = json!(2e-4);
    v["cell"]["ewald"]["real_cutoff_bohr"] = json!(1.8e-3);
    v["cell"]["ewald"]["reciprocal_cutoff_hartree"] = json!(2e9);
    let r = run(&v);
    assert_eq!(r.status, Status::Fail);
    let error = r.error.as_ref().unwrap();
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(
        error.to_string().contains("integer image bounds"),
        "{error}"
    );
    assert_eq!(
        plan(&spec(&v), 1 << 28).unwrap_err().to_string(),
        error.to_string()
    );
}

#[test]
fn slab_job_carries_no_truncation_bound_and_capabilities_say_which_boundary_does() {
    // No truncation bound is derived for a slab: none in the cell block, no
    // budget term, no report section, and the omission, warning and plan
    // rationale are the unbounded ones.
    let result = run(&slab_document());
    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
    let cell = result.cell.as_ref().unwrap();
    assert_eq!(cell.ewald.as_ref().unwrap().boundary, "2d_vacuum");
    assert!(cell.ewald_truncation_bound.is_none());
    assert!(result.unc.terms.is_empty());
    assert_eq!(result.unc.omitted, [periodic::UNCERTAINTY_OMISSION]);
    assert_eq!(result.warnings.len(), 1);
    assert_eq!(result.warnings[0].code, "EWALD_UNCERTAINTY_UNESTIMATED");
    assert_eq!(result.warnings[0].message, periodic::UNCERTAINTY_OMISSION);
    assert!(periodic::UNCERTAINTY_OMISSION.starts_with("Ewald real/reciprocal cutoff errors"));
    assert!(result.plan.rationale.ends_with("or certified cutoff error"));
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(!report.contains("truncation bound"));
    assert!(report.contains("No error terms were reported"));
    let bulk_report = qemicore_common::report::markdown::render(&run(&document())).unwrap();
    assert!(bulk_report.contains("## Point-charge energy truncation bound"));
    let caps = qemicore_workflow::capabilities_document().unwrap();
    let boundaries = &caps["periodic"]["ewald_boundaries"]["supported"];
    // The capability document says which boundary carries a bound, and that
    // the slab does not.
    assert_eq!(boundaries[1]["truncation_bound"], false);
    assert_eq!(
        boundaries[1]["uncertainty_omission"],
        periodic::UNCERTAINTY_OMISSION
    );
    let advertised = &boundaries[0]["truncation_bound"];
    assert_eq!(advertised["method"], ewald::BOUND_METHOD);
    assert_eq!(advertised["result"], "cell.ewald_truncation_bound");
    assert_eq!(advertised["in_native_document"], false);
    assert_eq!(advertised["rigorous"], true);
    assert_eq!(advertised["tight"], false);
    assert_eq!(advertised["covers"], json!(["energy"]));
    assert_eq!(
        advertised["budget_term"],
        json!({"kind":"numeric","basis":"bound","source":periodic::TRUNCATION_BOUND_SOURCE})
    );
    assert_eq!(
        advertised["uncertainty_omission"],
        periodic::BOUNDED_UNCERTAINTY_OMISSION
    );
    assert_eq!(
        caps["periodic"]["uncertainty_omission"],
        periodic::UNCERTAINTY_OMISSION
    );
    assert!(
        caps["periodic"]["uncertainty_omission_applies_to"]
            .as_str()
            .unwrap()
            .contains("without an energy truncation bound")
    );
}

#[test]
fn capabilities_qualify_method_level_stress_outputs_as_bulk_only() {
    let caps = qemicore_workflow::capabilities_document().unwrap();
    let boundaries = &caps["periodic"]["ewald_boundaries"]["supported"];
    // The method-level stress entries are qualified in the document a client
    // reads: they belong to the bulk boundary, and the slab entry lists none.
    let qualified = &caps["periodic"]["ewald_boundaries"];
    assert_eq!(qualified["top_level_outputs_describe"], "3d_tin_foil");
    for key in qualified["top_level_output_keys"].as_array().unwrap() {
        assert!(!caps["periodic"][key.as_str().unwrap()].is_null(), "{key}");
    }
    assert!(
        qualified["top_level_output_keys"]
            .as_array()
            .unwrap()
            .contains(&json!("included_point_charge_outputs"))
    );
    assert_eq!(
        caps["periodic"]["included_point_charge_outputs"],
        json!(["forces", "stress", "configurational_pressure"])
    );
    assert_eq!(boundaries[1]["outputs"], json!(["energy", "forces"]));
}

#[test]
fn slab_job_refuses_background_and_net_charge_and_buckling_gives_normal_forces() {
    let mut v = slab_document();
    v["cell"]["ewald"]["charge_policy"] = json!("uniform_background");
    let r = run(&v);
    assert_eq!(r.status, Status::Fail);
    assert_eq!(r.error.as_ref().unwrap().code(), "INVALID_INPUT");
    assert!(
        r.error
            .as_ref()
            .unwrap()
            .to_string()
            .contains("ewald.charge_policy")
    );
    assert!(r.cell.as_ref().unwrap().ewald.is_none());
    assert!(plan(&spec(&v), 1 << 28).is_err());
    let mut v = slab_document();
    v["cell"]["charges_e"] = json!([1., -0.5]);
    assert_eq!(run(&v).status, Status::Fail);
    assert!(plan(&spec(&v), 1 << 28).is_err());
    // Lifting the anion out of the plane: the sheets attract along the normal,
    // equal and opposite, and the open coordinate is used as given.
    let mut v = slab_document();
    v["mol"]["geom"] = json!(SHEET.replace(".5 .5 .5", ".5 .5 .6"));
    let r = run(&v);
    assert_eq!(r.status, Status::Warn, "{:?}", r.error);
    let forces = &r
        .cell
        .as_ref()
        .unwrap()
        .ewald
        .as_ref()
        .unwrap()
        .forces_hartree_per_bohr;
    for (up, down) in forces[0].iter().zip(&forces[1]) {
        assert!((up + down).abs() < 2e-12);
    }
    assert!(forces[0][2] > 1e-3, "{forces:?}");
    assert!(r.energy.total > run(&slab_document()).energy.total);
}

#[test]
fn slab_cache_hits_require_the_slab_document_and_refuse_a_foreign_stress_block() {
    let s = spec(&slab_document());
    let fresh = execute(&Ctx::new(), &s).unwrap();
    let bulk = execute(&Ctx::new(), &spec(&document())).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let key = CacheKey::of(&s).unwrap();
    for mutation in 0..4 {
        let mut value = serde_json::to_value(&fresh).unwrap();
        let ewald = &mut value["cell"]["ewald"];
        match mutation {
            // A stress block does not belong to this boundary.
            0 => {
                ewald["stress"] = serde_json::to_value(
                    bulk.cell
                        .as_ref()
                        .unwrap()
                        .ewald
                        .as_ref()
                        .unwrap()
                        .stress
                        .as_ref()
                        .unwrap(),
                )
                .unwrap();
            }
            1 => ewald["boundary"] = json!("3d_tin_foil"),
            2 => ewald["schema"] = json!("ewald/0.1"),
            _ => ewald["boundary"] = json!("1d_vacuum"),
        }
        let foreign: CalcResult = serde_json::from_value(value).unwrap();
        store.record(&key, &foreign, None).unwrap();
        let computed = execute_cached(&Ctx::new(), &s, Some(&mut store)).unwrap();
        assert!(!computed.run.cached, "mutation {mutation}");
        assert_eq!(computed.cell, fresh.cell);
        let hit = execute_cached(&Ctx::new(), &s, Some(&mut store)).unwrap();
        assert!(hit.run.cached);
        assert_eq!(hit.cell, fresh.cell);
        assert_eq!(hit.energy.total.to_bits(), fresh.energy.total.to_bits());
    }
}

#[test]
fn reduced_periodicity_refuses_geometry_diagnostics_in_plan_execute_and_cache_alike() {
    // Before the slab sum existed no job with an open axis reached the geometry
    // diagnostics. Primitive reduction, fitting and the automatic history are
    // bulk-only natively, and the plain detector admits only integer matrices
    // in the supplied basis, so its group for this sheet would change with the
    // tilt of the open vector. Every such request is refused during resolution:
    // the same typed error from plan, execute, the cache path and the identity.
    let detector = |primitive: bool| {
        json!({"tolerance_bohr":1e-7,"primitive":primitive,"max_vector_trials":1_000_000,
            "max_rotation_trials":1_000_000,"max_site_tests":100_000})
    };
    let mut conventional = detector(true);
    conventional["conventional"] = json!({"relative_metric_tolerance":1e-10,
        "max_niggli_steps":10000,"max_plane_steps":10000,"site_tolerance_bohr":1e-9,
        "max_matching_steps":1_000_000_000});
    let automatic = JobSpec::from_toml(include_str!(
        "../../../doc/examples/automatic-symmetry.toml"
    ))
    .unwrap();
    let open = [
        [true, true, false],
        [true, false, true],
        [false, true, true],
        [true, false, false],
        [false; 3],
    ];
    let refused = |s: &JobSpec, field: &str| {
        let planned = plan(s, 1 << 30).unwrap_err();
        let executed = execute(&Ctx::new(), s).unwrap_err();
        let mut store = SqliteStore::in_memory().unwrap();
        let cached = execute_cached(&Ctx::new(), s, Some(&mut store)).unwrap_err();
        for error in [&planned, &executed, &cached] {
            assert_eq!(error.code(), "INVALID_INPUT", "{error}");
            assert_eq!(error.to_string(), planned.to_string());
        }
        let text = planned.to_string();
        assert!(text.contains(field), "{text}");
        assert!(text.contains(periodic::DIAGNOSTICS_NEED_BULK), "{text}");
        assert!(text.contains("three periodic axes"), "{text}");
        assert!(CacheKey::of(s).is_err());
    };
    for flags in open {
        for block in [detector(false), detector(true), conventional.clone()] {
            let mut v = slab_document();
            v["cell"]["periodic"] = json!(flags);
            v["cell"]["symmetry"] = block;
            refused(&spec(&v), "cell.symmetry");
        }
        let mut s = automatic.clone();
        s.cell.as_mut().unwrap().periodic = flags;
        refused(&s, "cell.automatic_symmetry");
        // Both blocks at once name the first one; neither search starts.
        s.cell.as_mut().unwrap().symmetry = Some(serde_json::from_value(detector(false)).unwrap());
        refused(&s, "cell.symmetry");
    }
    // The refusal is about periodicity alone: the same blocks plan on the same
    // sheet declared fully periodic, and the slab job without them still runs.
    for block in [detector(false), detector(true), conventional] {
        let mut v = slab_document();
        v["cell"]["periodic"] = json!([true, true, true]);
        v["cell"]["symmetry"] = block;
        plan(&spec(&v), 1 << 28).unwrap();
    }
    plan(&automatic, 1 << 30).unwrap();
    assert_eq!(run(&slab_document()).status, Status::Warn);
    let caps = qemicore_workflow::capabilities_document().unwrap();
    assert_eq!(
        caps["periodic"]["ewald_boundaries"]["geometry_diagnostics"]["refusal"],
        periodic::DIAGNOSTICS_NEED_BULK
    );
}

#[test]
fn native_detector_on_a_slab_follows_the_open_vector_while_the_energy_does_not() {
    // Why the plain detector is refused on a slab as well. The native detector
    // does run on a slab crystal, but for one and the same sheet it finds the
    // full sixteen operations only when the open vector is perpendicular to the
    // plane, and two when that vector is tilted, while the slab energy does not
    // move.
    let ctx = Ctx::new();
    let found = [SHEET.to_string(), SHEET.replace("0.3 -0.2 9", "0 0 9")].map(|text| {
        let c = poscar::parse(&ctx, &text, [true, true, false]).unwrap();
        let operations = qemicore_pbc::spacegroup::detect(
            &ctx,
            &c,
            Length::bohr(1e-7),
            qemicore_pbc::spacegroup::SearchLimits {
                vector_trials: 1_000_000,
                rotation_trials: 1_000_000,
                site_tests: 100_000,
            },
        )
        .unwrap()
        .operations()
        .len();
        let energy = ewald::compute(
            &ctx,
            &c,
            &[Charge::elementary(1.), Charge::elementary(-1.)],
            ewald::Settings {
                screening_length: Length::bohr(1.5),
                real_cutoff: Length::bohr(14.),
                reciprocal_cutoff: Energy::hartree(100.),
                charge_policy: ewald::ChargePolicy::RequireNeutral,
                max_real_trials: 1_000_000,
                max_reciprocal_trials: 1_000_000,
            },
        )
        .unwrap()
        .components()
        .total
        .as_hartree();
        (operations, energy)
    });
    assert_eq!((found[0].0, found[1].0), (2, 16));
    assert!((found[0].1 - found[1].1).abs() < 1e-12, "{found:?}");
}

#[test]
fn stress_round_trips_reports_and_replaces_obsolete_cache_documents() {
    let s = spec(&document());
    let fresh = execute(&Ctx::new(), &s).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let key = CacheKey::of(&s).unwrap();
    for mutation in 0..5 {
        let mut value = serde_json::to_value(&fresh).unwrap();
        let ewald = &mut value["cell"]["ewald"];
        match mutation {
            0 => {
                ewald.as_object_mut().unwrap().remove("stress");
            }
            1 => ewald["stress"]["algorithm"] = json!("obsolete"),
            2 => ewald["stress"]["convention"] = json!("opposite_sign"),
            3 => ewald["stress"]["pressure_hartree_per_bohr3"] = json!(12.),
            _ => ewald["stress"]["tensor_hartree_per_bohr3"][0][1] = json!(12.),
        }
        // Old additive documents remain readable, but cannot fulfill a current
        // request through a stale/internally inconsistent cached stress.
        let old: CalcResult = serde_json::from_value(value).unwrap();
        if mutation == 0 {
            assert!(
                old.cell
                    .as_ref()
                    .unwrap()
                    .ewald
                    .as_ref()
                    .unwrap()
                    .stress
                    .is_none()
            );
        }
        store.record(&key, &old, None).unwrap();
        let computed = execute_cached(&Ctx::new(), &s, Some(&mut store)).unwrap();
        assert!(!computed.run.cached);
        assert_eq!(computed.cell, fresh.cell);
        assert!(
            execute_cached(&Ctx::new(), &s, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
    }
    let report = qemicore_common::report::markdown::render(&fresh).unwrap();
    assert!(report.contains("Point-charge cell stress"));
    assert!(report.contains("fixed fractional"));
    assert!(report.contains("cutoff crossings"));
    assert!(report.contains("excludes electronic and kinetic"));
    let caps = qemicore_workflow::capabilities::capabilities_document().unwrap();
    assert_eq!(
        caps["periodic"]["stress_algorithm"],
        ewald::STRESS_ALGORITHM
    );
}

#[test]
fn cif_import_uncertainties_metadata_and_charge_order_reach_results() {
    let result = run(&cif_document());
    let cell = result.cell.as_ref().unwrap();
    assert_eq!(result.status, Status::Warn);
    assert_eq!(cell.format, "cif");
    let cif = cell.cif.as_ref().unwrap();
    assert_eq!(cif.block, "salt");
    assert_eq!(cif.source_rows, [0, 1]);
    assert_eq!(cif.uncertainties.len(), 1);
    assert_eq!(cif.omitted_tags, ["_chemical_name_common"]);
    assert_eq!(
        result.energy.total.to_bits(),
        run(&document()).energy.total.to_bits()
    );
}

#[test]
fn cif_expanded_sites_need_explicit_expanded_charge_vector() {
    let mut v = cif_document();
    v["mol"]["geom"] = json!(
        CIF.replace(
            "_space_group_IT_number 1",
            "loop_\n_space_group_symop_operation_xyz\n'x,y,z'\n'-x,-y,-z'"
        )
        .replace("Cl .5 .5 .5", "Cl .125 .25 .375")
    );
    assert_eq!(run(&v).status, Status::Fail);
    v["cell"]["charges_e"] = json!([1., -0.5, -0.5]);
    let r = run(&v);
    assert_eq!(r.status, Status::Warn);
    assert_eq!(r.cell.unwrap().sites.len(), 3);
}

#[test]
fn canonical_plan_run_cache_and_campaign_identities_agree() {
    let mut v = document();
    v["task"] = json!({"intent":"inspect salt","experiment":"periodic-test"});
    let s = spec(&v);
    let p = plan(&s, 1 << 28).unwrap();
    let r = run(&v);
    assert_eq!(p.run_id, r.run.id);
    assert_eq!(p.plan, r.plan);
    assert_eq!(p.basis.functions, 0);
    assert_eq!(p.basis.name, "none");
    assert_eq!(
        CacheKey::of(&s).unwrap().spec_hash,
        settings::canonical_spec(&s)
            .unwrap()
            .content_hash()
            .unwrap()
            .to_string()
    );
    assert_eq!(r.run.intent.as_deref(), Some("inspect salt"));
    assert!(p.spec.task.intent.is_none());
    assert!(p.spec.engine.is_empty());
    let mut other = v.clone();
    other["method"]["method"] = json!("ewald");
    other["mol"]["format"] = json!("POSCAR");
    other["task"]["intent"] = json!("different reason");
    assert_eq!(
        CacheKey::of(&s).unwrap(),
        CacheKey::of(&spec(&other)).unwrap()
    );
    other["cell"]["ewald"]["real_cutoff_bohr"] = json!(7.);
    assert_ne!(
        CacheKey::of(&s).unwrap(),
        CacheKey::of(&spec(&other)).unwrap()
    );
}

#[test]
fn json_toml_and_sqlite_roundtrip_the_same_cell_job_and_result() {
    let s = spec(&cif_document());
    let toml = s.to_toml().unwrap();
    let restored = JobSpec::from_toml(&toml).unwrap();
    assert_eq!(s, restored);
    let mut db = Campaign::in_memory().unwrap();
    let id = db.add(&s).unwrap();
    assert_eq!(db.get(id).unwrap().unwrap().spec, s);
    db.claim(id).unwrap();
    let r = execute(&Ctx::new(), &restored).unwrap();
    db.finish(id, &r).unwrap();
    let back = db.result(id).unwrap().unwrap();
    assert_eq!(r.to_json().unwrap(), back.to_json().unwrap());
    assert_eq!(
        CalcResult::from_json(&r.to_json().unwrap())
            .unwrap()
            .to_json()
            .unwrap(),
        r.to_json().unwrap()
    );
}

#[test]
fn absent_periodic_fields_preserve_legacy_serialization_and_hashes() {
    let s = JobSpec::from_json(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"}}"#).unwrap();
    assert!(!s.to_json().unwrap().contains("\"cell\""));
    let mut v: Value = serde_json::from_str(&s.to_json().unwrap()).unwrap();
    v["cell"] = Value::Null;
    assert_eq!(s.content_hash().unwrap(), spec(&v).content_hash().unwrap());
    let b = Budget::new();
    assert!(!serde_json::to_string(&b).unwrap().contains("omitted"));
}

#[test]
fn periodic_formats_cannot_fall_through_to_molecular_scf() {
    let mut v = document();
    v.as_object_mut().unwrap().remove("cell");
    assert!(execute(&Ctx::new(), &spec(&v)).is_err());
    assert!(plan(&spec(&v), 1 << 28).is_err());
    let mut v = document();
    v["method"] = json!({"method":"HF","basis":"STO-3G"});
    assert!(execute(&Ctx::new(), &spec(&v)).is_err());
    assert!(settings::resolve(&spec(&document())).is_err());
    let mut v = document();
    v["mol"]["format"] = json!("xyz");
    assert!(plan(&spec(&v), 1 << 28).is_err());
}

#[test]
fn ignored_electronic_export_accuracy_and_random_controls_are_refused() {
    for (key, value) in [
        ("engine", json!({"max_iterations":1})),
        ("method", json!({"method":"EWALD","basis":"STO-3G"})),
        ("task", json!({"prop":"gradient"})),
        ("task", json!({"target":"1 kcal/mol"})),
        ("task", json!({"cubes":["density"]})),
        ("params", json!({"x":1})),
        ("rng_seed", json!(1)),
        ("mol", json!({"geom":POSCAR,"format":"poscar","charge":1})),
    ] {
        let mut v = document();
        v[key] = value;
        let s = spec(&v);
        assert!(plan(&s, 1 << 28).is_err(), "{key}");
        assert!(execute(&Ctx::new(), &s).is_err(), "{key}");
    }
    let mut v = document();
    v["cell"]["cif_tolerance_bohr"] = json!(1e-7);
    assert!(plan(&spec(&v), 1 << 28).is_err());
    let mut v = cif_document();
    v["cell"]
        .as_object_mut()
        .unwrap()
        .remove("cif_tolerance_bohr");
    assert!(plan(&spec(&v), 1 << 28).is_err());
    let mut v = document();
    v["cell"]["typo"] = json!(true);
    assert!(JobSpec::from_json(&v.to_string()).is_err());
    let mut v = document();
    v["cell"]["ewald"]["typo"] = json!(true);
    assert!(JobSpec::from_json(&v.to_string()).is_err());
}

#[test]
fn native_refusals_carry_canonical_ids_and_failures_are_not_cached() {
    let mut v = document();
    v["cell"]["ewald"]["max_real_trials"] = json!(1);
    let s = spec(&v);
    let r = run(&v);
    assert_eq!(r.status, Status::Fail);
    assert_eq!(r.error.as_ref().unwrap().code(), "UNSUPPORTED");
    assert_eq!(r.run.id, CacheKey::of(&s).unwrap().spec_hash[..8]);
    assert!(r.cell.is_some());
    assert!(plan(&s, 1 << 28).is_err());
    // Isolated cells are refused by the native sum, naming the three
    // boundaries it supports; the failed result's plan block does not claim a
    // bulk sum.
    let mut v = document();
    v["cell"]["periodic"] = json!([false, false, false]);
    let r = run(&v);
    assert_eq!(r.status, Status::Fail);
    let error = r.error.as_ref().unwrap();
    assert_eq!(error.code(), "UNSUPPORTED");
    for named in [
        "3D tin-foil",
        "exactly two periodic axes",
        "1D vacuum (wire)",
        "isolated",
    ] {
        assert!(error.to_string().contains(named), "{error}");
    }
    assert!(r.plan.rationale.contains("refused"));
    assert!(r.plan.rationale.contains("exactly one (1D vacuum wire)"));
    assert!(!r.plan.rationale.contains("Explicit 3D"));
    assert!(r.cell.as_ref().unwrap().ewald.is_none());
    assert!(plan(&spec(&v), 1 << 28).is_err());
    // One periodic axis, in any position, is the wire sum of the same cell.
    for flags in [[true, false, false], [false, false, true]] {
        let mut v = document();
        v["cell"]["periodic"] = json!(flags);
        let r = run(&v);
        assert_eq!(r.status, Status::Warn, "{:?}", r.error);
        assert_eq!(
            r.cell.as_ref().unwrap().ewald.as_ref().unwrap().boundary,
            "1d_vacuum"
        );
        assert!(
            r.plan
                .rationale
                .starts_with("Explicit 1D vacuum-boundary (wire)")
        );
    }
    let mut v = document();
    v["cell"]["charges_e"] = json!([1., 0.]);
    assert!(plan(&spec(&v), 1 << 28).is_err());
    assert_eq!(run(&v).status, Status::Fail);
    v["cell"]["ewald"]["charge_policy"] = json!("uniform_background");
    assert_eq!(run(&v).status, Status::Warn);
}

#[test]
fn incomplete_budget_never_becomes_a_zero_or_certified_accuracy_claim() {
    let mut b = Budget::new();
    b.push(ErrorTerm::symmetric(
        TermKind::Numeric,
        1e-8,
        ConfidenceBasis::Bound,
    ));
    b.omitted.push("unknown cutoff error".into());
    assert!(b.total().0.is_nan());
    assert!(b.basis().is_none());
    assert!(b.dominant().is_none());
    let back: Budget = serde_json::from_str(&serde_json::to_string(&b).unwrap()).unwrap();
    assert_eq!(back, b);
    // A bulk sum carries a rigorous truncation term, and its budget is still
    // incomplete: rounding and the force/stress truncation are named as missing,
    // so the term never becomes a total, a basis or a dominant-term claim.
    let r = run(&document());
    assert!(r.unc.total().0.is_nan() && r.unc.total().1.is_nan());
    assert!(r.unc.basis().is_none());
    assert!(r.unc.dominant().is_none());
    assert_eq!(r.unc.omitted, [periodic::BOUNDED_UNCERTAINTY_OMISSION]);
    assert_eq!(r.unc.terms.len(), 1);
    assert_eq!(r.unc.terms[0].basis, ConfidenceBasis::Bound);
    assert_eq!(r.unc.terms[0].kind, TermKind::Numeric);
    let report = qemicore_common::report::markdown::render(&r).unwrap();
    assert!(report.contains("not estimated"));
    assert!(report.contains("Unestimated contributions"));
    assert!(report.contains("The error budget is incomplete"));
    assert!(!report.contains("| E(scf)"));
}

/// CsCl-type cell of `POSCAR`: a 2 Angstrom cube, nearest neighbours sqrt(3)
/// Angstrom apart. Madelung constant of PTP 113 (2005) 327.
fn salt_exact() -> f64 {
    -1.762_674_773_070_988_4 / Length::angstrom(3.0_f64.sqrt()).as_bohr()
}

#[test]
fn bulk_truncation_bound_enters_the_budget_as_a_rigorous_term_and_bounds_the_madelung_error() {
    // Deliberately loose to converged cutoffs. The reference is the published
    // lattice constant, not this code.
    let mut previous = f64::INFINITY;
    for (real, reciprocal) in [(3., 2.), (4., 4.), (6., 12.), (9., 30.)] {
        let mut v = document();
        v["cell"]["ewald"]["real_cutoff_bohr"] = json!(real);
        v["cell"]["ewald"]["reciprocal_cutoff_hartree"] = json!(reciprocal);
        let r = run(&v);
        assert_eq!(r.status, Status::Warn, "{:?}", r.error);
        let bound = r
            .cell
            .as_ref()
            .unwrap()
            .ewald_truncation_bound
            .as_ref()
            .unwrap();
        let total = bound.total_hartree.as_hartree();
        assert!(total.is_finite() && total > 0. && total < previous);
        previous = total;
        assert_eq!(
            total.to_bits(),
            (bound.real_hartree.as_hartree() + bound.reciprocal_hartree.as_hartree()).to_bits()
        );
        let error = (r.energy.total - salt_exact()).abs();
        // Every rung is resolved far above rounding and the digits of the
        // constant: the smallest bound here is 1.3e-6 Hartree against an error
        // of 9e-9. The term is therefore held to a margin, not to equality.
        // The error is 8 to 140 times below the bound on these rungs; a factor
        // of four is required.
        assert!(
            total > 1e-6 && error > 1e-9 && 4. * error <= total,
            "{real} {reciprocal}: {error:e} vs {total:e}"
        );
        // The budget term is that bound and nothing else.
        assert_eq!(r.unc.terms.len(), 1);
        let term = &r.unc.terms[0];
        assert_eq!(term.kind, TermKind::Numeric);
        assert_eq!(term.basis, ConfidenceBasis::Bound);
        assert_eq!(term.plus.to_bits(), total.to_bits());
        assert_eq!(term.minus.to_bits(), total.to_bits());
        assert_eq!(term.coverage, None);
        assert_eq!(
            term.source.as_deref(),
            Some(periodic::TRUNCATION_BOUND_SOURCE)
        );
        // The omission is narrowed to what the term does not cover, and the
        // warning repeats it under the unchanged code.
        assert_eq!(r.unc.omitted, [periodic::BOUNDED_UNCERTAINTY_OMISSION]);
        assert!(!periodic::BOUNDED_UNCERTAINTY_OMISSION.contains("cutoff errors"));
        assert!(periodic::BOUNDED_UNCERTAINTY_OMISSION.contains("floating-point"));
        assert!(periodic::BOUNDED_UNCERTAINTY_OMISSION.contains("force/stress truncation"));
        assert!(periodic::BOUNDED_UNCERTAINTY_OMISSION.contains("exclude electronic structure"));
        assert_eq!(r.warnings.len(), 1);
        assert_eq!(r.warnings[0].code, "EWALD_UNCERTAINTY_UNESTIMATED");
        assert_eq!(
            r.warnings[0].message,
            periodic::BOUNDED_UNCERTAINTY_OMISSION
        );
        assert!(r.unc.total().1.is_nan());
        let report = qemicore_common::report::markdown::render(&r).unwrap();
        assert!(report.contains("## Point-charge energy truncation bound"));
        assert!(report.contains(ewald::BOUND_METHOD));
        assert!(report.contains(&format!("at most `{total:.3e}` Hartree")));
        assert!(report.contains("| Numeric |") && report.contains("| bnd |"));
        assert!(report.contains("not an estimate of the actual error"));
        // Containers keep the block, and it is absent from the native document.
        let back = CalcResult::from_json(&r.to_json().unwrap()).unwrap();
        assert_eq!(back.cell, r.cell);
        assert_eq!(back.unc, r.unc);
        let value = serde_json::to_value(&r).unwrap();
        assert!(value["cell"]["ewald"].get("truncation_bound").is_none());
        assert_eq!(value["cell"]["ewald"]["schema"], "ewald/0.1");
        assert_eq!(
            value["cell"]["ewald_truncation_bound"]["method"],
            ewald::BOUND_METHOD
        );
    }
    // The charge policy does not change what the cutoffs omit.
    let mut v = document();
    v["cell"]["ewald"]["charge_policy"] = json!("uniform_background");
    assert_eq!(
        run(&v).cell.unwrap().ewald_truncation_bound,
        run(&document()).cell.unwrap().ewald_truncation_bound
    );
}

#[test]
fn stored_results_without_the_current_bound_are_recomputed_and_slab_hits_never_carry_one() {
    let s = spec(&document());
    let fresh = execute(&Ctx::new(), &s).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let key = CacheKey::of(&s).unwrap();
    for mutation in 0..7 {
        let mut value = serde_json::to_value(&fresh).unwrap();
        match mutation {
            // A document written before the bound existed: no block, no term,
            // the historical omission and warning text.
            0 => {
                value["cell"]
                    .as_object_mut()
                    .unwrap()
                    .remove("ewald_truncation_bound");
                value["unc"]["terms"] = json!([]);
                value["unc"]["omitted"] = json!([periodic::UNCERTAINTY_OMISSION]);
                value["warnings"][0]["message"] = json!(periodic::UNCERTAINTY_OMISSION);
            }
            1 => {
                value["cell"]
                    .as_object_mut()
                    .unwrap()
                    .remove("ewald_truncation_bound");
            }
            2 => value["cell"]["ewald_truncation_bound"]["total_hartree"] = json!(1e-30),
            3 => value["cell"]["ewald_truncation_bound"]["method"] = json!("obsolete"),
            4 => {
                value["unc"]["terms"][0]["plus"] = json!(1e-30);
                value["unc"]["terms"][0]["minus"] = json!(1e-30);
            }
            5 => value["unc"]["terms"] = json!([]),
            _ => value["unc"]["omitted"] = json!([periodic::UNCERTAINTY_OMISSION]),
        }
        // Older and altered documents stay readable; they cannot fulfil a
        // current request.
        let old: CalcResult = serde_json::from_value(value).unwrap();
        if mutation == 0 {
            assert!(old.cell.as_ref().unwrap().ewald_truncation_bound.is_none());
            assert_eq!(
                old.cell.as_ref().unwrap().ewald,
                fresh.cell.as_ref().unwrap().ewald
            );
        }
        store.record(&key, &old, None).unwrap();
        let computed = execute_cached(&Ctx::new(), &s, Some(&mut store)).unwrap();
        assert!(!computed.run.cached, "mutation {mutation}");
        assert_eq!(computed.cell, fresh.cell);
        assert_eq!(computed.unc, fresh.unc);
        let hit = execute_cached(&Ctx::new(), &s, Some(&mut store)).unwrap();
        assert!(hit.run.cached, "mutation {mutation}");
        assert_eq!(hit.cell, fresh.cell);
        assert_eq!(hit.unc, fresh.unc);
    }

    // A slab document is unchanged by this feature, so one stored before it is
    // still a hit. A bulk bound grafted onto it, or a rigorous term in its
    // budget, is not.
    let slab = spec(&slab_document());
    let slab_fresh = execute(&Ctx::new(), &slab).unwrap();
    assert!(
        slab_fresh
            .cell
            .as_ref()
            .unwrap()
            .ewald_truncation_bound
            .is_none()
    );
    let slab_key = CacheKey::of(&slab).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    store.record(&slab_key, &slab_fresh, None).unwrap();
    assert!(
        execute_cached(&Ctx::new(), &slab, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for mutation in 0..2 {
        let mut value = serde_json::to_value(&slab_fresh).unwrap();
        if mutation == 0 {
            value["cell"]["ewald_truncation_bound"] =
                serde_json::to_value(fresh.cell.as_ref().unwrap().ewald_truncation_bound.as_ref())
                    .unwrap();
        } else {
            value["unc"]["terms"] = serde_json::to_value(&fresh.unc.terms).unwrap();
        }
        let foreign: CalcResult = serde_json::from_value(value).unwrap();
        if mutation == 0 {
            // Nor does the report present a bulk bound as a bound on a slab
            // energy: the grafted block is named as not reported.
            let report = qemicore_common::report::markdown::render(&foreign).unwrap();
            assert!(report.contains("## Point-charge truncation block not reported"));
            assert!(
                report.contains(
                    "for boundary `3d_tin_foil`, but its point-charge sum is `2d_vacuum`"
                )
            );
            assert!(!report.contains("## Point-charge energy truncation bound"));
            assert!(!report.contains("cutoffs omit at most"));
        }
        store.record(&slab_key, &foreign, None).unwrap();
        let computed = execute_cached(&Ctx::new(), &slab, Some(&mut store)).unwrap();
        assert!(!computed.run.cached, "slab mutation {mutation}");
        assert_eq!(computed.cell, slab_fresh.cell);
        assert_eq!(computed.unc, slab_fresh.unc);
        assert!(computed.unc.terms.is_empty());
    }
}

#[test]
fn bulk_job_whose_bound_is_refused_keeps_the_unestimated_omission_and_caches() {
    // A real cutoff eight orders below the cell size: the sum is defined and
    // completes, but the native code will not stand behind a bound for it.
    let mut v = document();
    v["mol"]["geom"] = json!(POSCAR.replace("2 0 0\n0 2 0\n0 0 2", "100 0 0\n0 100 0\n0 0 100"));
    v["cell"]["ewald"]["real_cutoff_bohr"] = json!(1e-6);
    v["cell"]["ewald"]["reciprocal_cutoff_hartree"] = json!(0.001);
    let s = spec(&v);
    let r = execute(&Ctx::new(), &s).unwrap();
    assert_eq!(r.status, Status::Warn, "{:?}", r.error);
    let cell = r.cell.as_ref().unwrap();
    assert_eq!(cell.ewald.as_ref().unwrap().boundary, "3d_tin_foil");
    assert!(cell.ewald_truncation_bound.is_none());
    assert!(r.unc.terms.is_empty());
    assert_eq!(r.unc.omitted, [periodic::UNCERTAINTY_OMISSION]);
    // The warning says that a bound was attempted and refused, and why: the
    // unbounded omission followed by the native refusal text. Without it this
    // result would read exactly like one written before the bound existed.
    assert_eq!(r.warnings.len(), 1);
    assert_eq!(r.warnings[0].code, "EWALD_UNCERTAINTY_UNESTIMATED");
    let message = &r.warnings[0].message;
    let reason = message
        .strip_prefix(periodic::UNCERTAINTY_OMISSION)
        .and_then(|rest| rest.strip_prefix("; "))
        .unwrap_or_else(|| panic!("{message}"));
    assert!(
        reason.starts_with("energy truncation bound refused:"),
        "{reason}"
    );
    assert!(reason.contains("real cutoff far below the cell size"));
    let caps = qemicore_workflow::capabilities_document().unwrap();
    assert!(
        caps["periodic"]["ewald_boundaries"]["supported"][0]["truncation_bound"]["refused_for"]
            .as_str()
            .unwrap()
            .contains("warning message ends with the refusal")
    );
    // The plan rationale still says what the boundary can offer; the report
    // has no bound section and no error term, and prints the refusal.
    let report = qemicore_common::report::markdown::render(&r).unwrap();
    assert!(!report.contains("## Point-charge energy truncation bound"));
    assert!(report.contains("No error terms were reported"));
    assert!(report.contains(reason), "{report}");
    let ctx = Ctx::new();
    let c = poscar::parse(&ctx, &s.mol.geom, [true; 3]).unwrap();
    let native = s.cell.as_ref().unwrap().ewald.unwrap();
    let refusal = ewald::truncation_bound(
        &ctx,
        &c,
        &[Charge::elementary(1.), Charge::elementary(-1.)],
        ewald::Settings {
            screening_length: native.screening_length_bohr,
            real_cutoff: native.real_cutoff_bohr,
            reciprocal_cutoff: native.reciprocal_cutoff_hartree,
            charge_policy: ewald::ChargePolicy::RequireNeutral,
            max_real_trials: native.max_real_trials,
            max_reciprocal_trials: native.max_reciprocal_trials,
        },
    )
    .unwrap_err();
    assert_eq!(refusal.code(), "UNSUPPORTED");
    // The warning carries the text with which the native entry refuses.
    assert!(refusal.to_string().contains(reason), "{refusal}");
    // Its cache entry is current as it stands: no bound is expected, and the
    // hit keeps the reason.
    let mut store = SqliteStore::in_memory().unwrap();
    let first = execute_cached(&Ctx::new(), &s, Some(&mut store)).unwrap();
    assert!(!first.run.cached);
    let hit = execute_cached(&Ctx::new(), &s, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.cell, r.cell);
    assert_eq!(hit.unc, r.unc);
    assert_eq!(hit.warnings, r.warnings);
    // A result of the same job stored before the bound existed has the plain
    // omission as its warning. Nothing the guard compares differs, so it is
    // still a hit: the refusal is a reason, not a result.
    let mut value = serde_json::to_value(&r).unwrap();
    value["warnings"][0]["message"] = json!(periodic::UNCERTAINTY_OMISSION);
    let older: CalcResult = serde_json::from_value(value).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    store
        .record(&CacheKey::of(&s).unwrap(), &older, None)
        .unwrap();
    let hit = execute_cached(&Ctx::new(), &s, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.unc, r.unc);
    // A bounded bulk result and a slab result keep their omission as the whole
    // message: nothing was refused for the first, and no bound exists to refuse
    // for the second.
    let bounded = run(&document());
    assert_eq!(
        bounded.warnings[0].message,
        periodic::BOUNDED_UNCERTAINTY_OMISSION
    );
    assert_eq!(
        run(&slab_document()).warnings[0].message,
        periodic::UNCERTAINTY_OMISSION
    );
}

#[test]
fn cache_hits_keep_cell_provenance_and_honor_cancel_and_admission() {
    let dir = scratch();
    let path = dir.join("cache.qdb");
    let mut store = SqliteStore::open(&path).unwrap();
    let s = spec(&document());
    let fresh = execute_cached(&Ctx::new(), &s, Some(&mut store)).unwrap();
    let mut caller = s.clone();
    caller.task.intent = Some("new intent".into());
    let hit = execute_cached(&Ctx::new(), &caller, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.cell, fresh.cell);
    assert_eq!(hit.run.intent, caller.task.intent);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        execute_cached(&cancelled, &s, Some(&mut store))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    let tiny = Ctx::new().with_memory_limit(1_048_576);
    assert_eq!(
        execute_cached(&tiny, &s, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(tiny.memory().used(), 0);
    let mut collision = document();
    collision["mol"]["geom"] = json!(POSCAR.replace(".5 .5 .5", "0 0 0"));
    let bad = spec(&collision);
    let failed = execute_cached(&Ctx::new(), &bad, Some(&mut store)).unwrap();
    assert_eq!(failed.status, Status::Fail);
    assert!(
        store
            .lookup(&CacheKey::of(&bad).unwrap())
            .unwrap()
            .is_none()
    );
    drop(store);
    fs::remove_file(&path).unwrap();
    fs::remove_dir(&dir).unwrap();
}

#[test]
fn queries_preserve_unknown_uncertainty_and_exclude_it_from_accuracy_filters() {
    let dir = scratch();
    let path = dir.join("query.qdb");
    let mut store = SqliteStore::open(&path).unwrap();
    execute_cached(&Ctx::new(), &spec(&document()), Some(&mut store)).unwrap();
    drop(store);
    let rows = query::query(&path, &Query::default()).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(
        query::query(
            &path,
            &Query {
                method: Some("EWALD".into()),
                basis: Some("none".into()),
                ..Query::default()
            }
        )
        .unwrap()
        .len(),
        1
    );
    assert!(rows[0].unc_total.is_nan());
    assert!(rows[0].unc_confidence.is_none());
    let json = serde_json::to_string(&rows[0]).unwrap();
    assert!(json.contains("\"unc_total\":null"));
    assert!(
        serde_json::from_str::<QueryRow>(&json)
            .unwrap()
            .unc_total
            .is_nan()
    );
    assert!(
        query::query(
            &path,
            &Query {
                max_uncertainty: Some(1e9),
                ..Query::default()
            }
        )
        .unwrap()
        .is_empty()
    );
    fs::remove_file(&path).unwrap();
    fs::remove_dir(&dir).unwrap();
}

#[test]
fn reported_admission_ceiling_admits_the_same_native_job() {
    for v in [document(), cif_document()] {
        let s = spec(&v);
        let p = plan(&s, 1 << 28).unwrap();
        let ctx = Ctx::new().with_memory_limit(p.memory.required_bytes);
        assert_eq!(execute(&ctx, &s).unwrap().status, Status::Warn);
        assert_eq!(ctx.memory().used(), 0);
        assert!(plan(&s, p.memory.required_bytes - 1).is_err());
        let low = Ctx::new().with_memory_limit(p.memory.required_bytes - 1);
        assert_eq!(execute(&low, &s).unwrap_err().code(), "MEM_EXCEEDED");
        assert_eq!(low.memory().used(), 0);
    }
}

#[test]
fn capabilities_advertise_the_dispatch_without_claiming_periodic_scf() {
    let c = qemicore_workflow::capabilities_document().unwrap();
    assert_eq!(c["periodic"]["methods"], json!(periodic::METHODS));
    assert_eq!(c["periodic"]["formats"], json!(periodic::FORMATS));
    // The point-charge and supplied-density methods still run no SCF; the
    // electronic engine beside them is plane-wave DFT, under its own method.
    assert_eq!(c["periodic"]["electronic_engine"], true);
    assert_eq!(c["periodic"]["plane_wave"]["method"], "PW-DFT");
    assert!(!periodic::METHODS.contains(&"PW-DFT"));
}

#[test]
fn context_planning_and_additive_results_obey_public_contracts() {
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert_eq!(
        qemicore_workflow::plan_with_ctx(&ctx, &spec(&document()))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    let result = run(&document());
    let mut value: Value = serde_json::from_str(&result.to_json().unwrap()).unwrap();
    value["cell"]["future_geometry_annotation"] = json!(true);
    value["cell"]["ewald"]["settings"]["future_setting_metadata"] =
        json!("ignored additive result field");
    let back = CalcResult::from_json(&value.to_string()).unwrap();
    assert_eq!(back.cell, result.cell);
    let mut too_long = document();
    too_long["task"] = json!({"intent":"x".repeat(4097)});
    assert!(settings::canonical_spec(&spec(&too_long)).is_err());
}

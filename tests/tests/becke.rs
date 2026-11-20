//! Native Becke populations: quadrature, public jobs and conservation diagnostics.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{BeckeBlock, BeckeResult, CalcResult, Status},
    },
};
use qemicore_dft::grid::GridSettings;
use qemicore_tensor::{dense::Matrix, reduce};
use qemicore_workflow::{
    becke, execute,
    settings::canonical_spec,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};

#[path = "becke/ownership.rs"]
mod ownership;

fn request(fock: &str) -> Value {
    json!({"mol":{"geom":"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"},"method":{"method":"RHF","basis":"6-31G"},"engine":{"fock":fock,"stability":{"mode":"off"}},"task":{"prop":"energy","charges":"becke"}})
}
fn spec(value: &Value) -> JobSpec {
    JobSpec::from_json(&value.to_string()).unwrap()
}
fn data(result: &CalcResult) -> &BeckeBlock {
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    match result.props.as_ref().unwrap().becke.as_ref().unwrap() {
        BeckeResult::Computed { data } => data,
        BeckeResult::Unavailable { error } => panic!("{error}"),
    }
}

#[test]
fn workflow_preserves_energy_and_reports_unrenormalized_populations() {
    for fock in ["dense", "direct", "df"] {
        let mut value = request(fock);
        let ctx = Ctx::new();
        let result = execute(&ctx, &spec(&value)).unwrap();
        let block = data(&result);
        assert_eq!(block.method, becke::METHOD);
        assert!(block.spin.is_none());
        assert!((reduce::sum(&block.populations) - block.electrons).abs() < 1e-12);
        assert!((reduce::sum(&block.charges) + block.electron_difference).abs() < 1e-12);
        assert!(block.electron_difference.abs() < 2e-4);
        assert!((block.charges[1] - block.charges[2]).abs() < 1e-8);
        assert!(block.charges[0] < 0.0);
        assert_eq!(block.grid.radial, Some(60));
        let rendered = qemicore_common::report::markdown::render(&result).unwrap();
        assert!(rendered.contains("Becke fuzzy-cell populations"));
        assert!(rendered.contains("unrenormalized"));
        let roundtrip = CalcResult::from_json(&result.to_json().unwrap()).unwrap();
        assert_eq!(roundtrip.props, result.props);
        value["task"].as_object_mut().unwrap().remove("charges");
        let plain = execute(&ctx, &spec(&value)).unwrap();
        assert_eq!(result.energy, plain.energy);
        assert_eq!(result.unc, plain.unc);
        let mut old_props = result.props.unwrap();
        old_props.becke = None;
        assert_eq!(Some(old_props), plain.props);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn independent_charge_grid_is_canonical_and_never_changes_the_scf_grid() {
    let value = request("dense");
    let original = spec(&value);
    let resolved = canonical_spec(&original).unwrap();
    assert!(resolved.engine.grid.is_none());
    assert_eq!(resolved, canonical_spec(&resolved).unwrap());
    assert_eq!(
        CacheKey::of(&original).unwrap(),
        CacheKey::of(&resolved).unwrap()
    );
    let mut alias = value.clone();
    alias["task"]["charges"] = json!(" BECKE ");
    alias["task"]["charge_grid"] = json!({"preset":"medium"});
    assert_eq!(
        CacheKey::of(&original).unwrap(),
        CacheKey::of(&spec(&alias)).unwrap()
    );
    for (field, val) in [
        ("radial", json!(90)),
        ("angular_degree", json!(41)),
        ("prune", json!(false)),
    ] {
        let mut changed = value.clone();
        changed["task"]["charge_grid"] = json!({field:val});
        assert_ne!(
            CacheKey::of(&original).unwrap(),
            CacheKey::of(&spec(&changed)).unwrap()
        );
    }
    let mut invalid = value.clone();
    invalid["task"]["charge_grid"] = json!({"angular_degree":4});
    assert!(canonical_spec(&spec(&invalid)).is_err());
    invalid["task"]["charge_grid"] = json!({"radial":0});
    assert!(canonical_spec(&spec(&invalid)).is_err());
    invalid["task"]["charge_grid"] = json!({"preset":"fine"});
    invalid["task"]["charges"] = json!("hirshfeld");
    assert!(canonical_spec(&spec(&invalid)).is_err());
}

#[test]
fn refinement_and_spin_populations_cover_open_shell_and_dft_references() {
    let mut value = request("dense");
    let medium = execute(&Ctx::new(), &spec(&value)).unwrap();
    value["task"]["charge_grid"] = json!({"preset":"fine"});
    let fine = execute(&Ctx::new(), &spec(&value)).unwrap();
    assert_eq!(medium.energy, fine.energy);
    for (a, b) in data(&medium).charges.iter().zip(&data(&fine).charges) {
        assert!((a - b).abs() < 2e-4, "{a} {b}");
    }
    for method in ["UHF", "ROHF"] {
        value["mol"] = json!({"geom":"O 0 0 0\nH 0 0 0.97", "mult":2});
        value["method"]["method"] = json!(method);
        let result = execute(&Ctx::new(), &spec(&value)).unwrap();
        let block = data(&result);
        let total = reduce::sum(block.spin.as_ref().unwrap());
        assert!((total - 1.0).abs() < 2e-4);
        assert!((total - block.integrated_spin.unwrap()).abs() < 1e-12);
        assert_eq!(block.expected_spin.unwrap().to_bits(), 1.0_f64.to_bits());
    }
    value = request("dense");
    value["method"]["functional"] = json!("PBE");
    value["engine"]["grid"] = json!({"preset":"coarse"});
    let dft = execute(&Ctx::new(), &spec(&value)).unwrap();
    assert_eq!(data(&dft).grid.radial, Some(60));
    value["task"].as_object_mut().unwrap().remove("charges");
    let plain = execute(&Ctx::new(), &spec(&value)).unwrap();
    assert_eq!(dft.energy, plain.energy);
}

#[test]
fn atomic_limit_independent_quadrature_domain_and_thread_determinism() {
    use qemicore_mol::{Atom, Molecule, Point};
    let mol = Molecule::new(
        vec![Atom::new("He", Point::bohr(0.0, 0.0, 0.0)).unwrap()],
        0,
        1,
    )
    .unwrap();
    let basis = qemicore_basis::BasisSet::build("STO-3G", &mol).unwrap();
    let mut density = Matrix::zeros(1, 1);
    density.set(0, 0, 2.0);
    let ctx = Ctx::new();
    let block = becke::charges(&ctx, &mol, &basis, &density, None, GridSettings::fine()).unwrap();
    assert!(block.charges[0].abs() < 1e-7);
    assert_eq!(block.populations[0].to_bits(), block.electrons.to_bits());
    let mut value = request("direct");
    value["task"]["charge_grid"] = json!({"preset":"fine"});
    let mut previous = None;
    for threads in [1, 3] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| execute(&ctx, &spec(&value)).unwrap());
        if let Some(ref old) = previous {
            assert_eq!(data(&result), old);
        }
        previous = Some(data(&result).clone());
    }
    let tiny = Ctx::new().with_memory_limit(1);
    assert_eq!(
        becke::charges(&tiny, &mol, &basis, &density, None, GridSettings::default())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(tiny.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        becke::charges(
            &cancelled,
            &mol,
            &basis,
            &density,
            None,
            GridSettings::default()
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
    density.set(0, 0, f64::NAN);
    assert_eq!(
        becke::charges(&ctx, &mol, &basis, &density, None, GridSettings::default())
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn every_population_integrates_over_the_full_grid_without_count_rescaling() {
    use qemicore_dft::{basis_eval, grid::MolecularGrid};
    use qemicore_mol::{Atom, Molecule, Point};
    let mol = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(0.0, 0.0, -0.7)).unwrap(),
            Atom::new("H", Point::bohr(0.0, 0.0, 0.7)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let basis = qemicore_basis::BasisSet::build("STO-3G", &mol).unwrap();
    // Deliberately only one electron on a two-electron molecule: no hidden
    // normalization may conceal this supplied-density count discrepancy.
    let mut density = Matrix::zeros(2, 2);
    density.set(0, 0, 1.0);
    let settings = GridSettings::default();
    let ctx = Ctx::new();
    let got = becke::charges(&ctx, &mol, &basis, &density, None, settings).unwrap();
    let grid = MolecularGrid::build(&ctx, &mol, settings).unwrap();
    let phi = basis_eval::evaluate(&ctx, &basis, &grid.points, false).unwrap();
    for atom in 0..2 {
        let samples: Vec<_> = grid
            .points
            .iter()
            .enumerate()
            .map(|(i, p)| grid.weights[i] * phi.row(i)[0].powi(2) * grid.partition.weight(atom, *p))
            .collect();
        assert!((got.populations[atom] - reduce::sum(&samples)).abs() < 2e-14);
    }
    assert!((got.electron_difference + 1.0).abs() < 2e-5);
    assert!((reduce::sum(&got.charges) - 1.0).abs() < 2e-5);
    assert!(got.populations[0] > got.populations[1]);
    // Rigid motion changes quadrature orientation, not the fuzzy-cell definition.
    let mut moved = mol.clone();
    for atom in &mut moved.atoms {
        atom.position = Point::bohr(atom.position.z + 1.25, -0.75, 0.4);
    }
    let moved_basis = qemicore_basis::BasisSet::build("STO-3G", &moved).unwrap();
    let moved_data = becke::charges(&ctx, &moved, &moved_basis, &density, None, settings).unwrap();
    for (a, b) in got.charges.iter().zip(&moved_data.charges) {
        assert!((a - b).abs() < 1e-5);
    }
    moved.atoms[1].position = moved.atoms[0].position;
    assert!(becke::charges(&ctx, &moved, &moved_basis, &density, None, settings).is_err());
    let mut alpha = density.clone();
    alpha.set(0, 0, 0.75);
    let beta = Matrix::zeros(2, 2);
    assert!(
        becke::charges(
            &ctx,
            &mol,
            &basis,
            &density,
            Some((&alpha, &beta)),
            settings
        )
        .is_err()
    );
    density.set(0, 1, 0.1);
    assert!(becke::charges(&ctx, &mol, &basis, &density, None, settings).is_err());
}

#[test]
fn cache_refreshes_missing_failed_or_obsolete_becke_results() {
    let root = std::env::temp_dir().join(format!("qemicore-becke-cache-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let path = root.join("store.qdb");
    let request = spec(&request("dense"));
    let fresh = execute(&Ctx::new(), &request).unwrap();
    data(&fresh);
    let key = CacheKey::of(&request).unwrap();
    let mut store = SqliteStore::open(&path).unwrap();
    for index in 0..3 {
        let mut old = fresh.clone();
        match index {
            0 => old.props.as_mut().unwrap().becke = None,
            1 => {
                old.props.as_mut().unwrap().becke = Some(BeckeResult::Unavailable {
                    error: qemicore_common::QError::InvalidInput {
                        field: "test".into(),
                        message: "fixture".into(),
                    },
                });
            }
            _ => {
                if let Some(BeckeResult::Computed { data }) = &mut old.props.as_mut().unwrap().becke
                {
                    data.method = "obsolete".into();
                }
            }
        }
        store.record(&key, &old, None).unwrap();
        let refreshed = execute_cached(&Ctx::new(), &request, Some(&mut store)).unwrap();
        assert!(!refreshed.run.cached);
        assert_eq!(refreshed.props, fresh.props);
        let hit = execute_cached(&Ctx::new(), &request, Some(&mut store)).unwrap();
        assert!(hit.run.cached);
        assert_eq!(hit.props, fresh.props);
    }
    drop(store);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(root).unwrap();
}

#[test]
fn impossible_charge_grid_fails_with_a_typed_memory_refusal() {
    let mut value = request("dense");
    value["task"]["charge_grid"] = json!({"radial":u32::MAX});
    let ctx = Ctx::new().with_memory_limit(64 << 20);
    let result = execute(&ctx, &spec(&value)).unwrap();
    assert_eq!(result.status, Status::Fail);
    assert_eq!(result.error.unwrap().code(), "MEM_EXCEEDED");
    assert!(result.props.is_none());
    assert_eq!(ctx.memory().used(), 0);
}

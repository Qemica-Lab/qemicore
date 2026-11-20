use super::*;

fn fixtures() -> BTreeMap<String, Measurement> {
    let mut records = BTreeMap::new();
    for (index, species) in super::super::SPECIES.iter().enumerate() {
        for functional in std::iter::once(None).chain(FUNCTIONALS.iter().copied().map(Some)) {
            let spec = request(species, functional).unwrap();
            let ordinal = u32::try_from(index + 1).unwrap();
            let reference = -f64::from(ordinal);
            // Synthetic algebra fixture only; never a chemistry reference.
            let total = if functional.is_some() {
                reference * 1.01
            } else {
                reference
            };
            let record = Measurement {
                species: species.name.into(),
                level: level(functional),
                request_hash: spec.content_hash().unwrap().to_string(),
                spec,
                total,
                scf: total,
                correlation: functional.is_none().then_some(0.0),
                iterations: 1,
                residual: 0.0,
                xc_electrons: functional.map(|_| 1.0),
                seconds: 1.0,
            };
            records.insert(key(species.name, &level(functional)), record);
        }
    }
    records
}

#[test]
fn vendored_measurements_reproduce_models_and_observed_timing_envelope() {
    let artifact: Artifact = serde_json::from_str(include_str!(
        "../../../../data/benchmarks/dft-ladder-reactions.json"
    ))
    .unwrap();
    let rebuilt = fit(
        &Ctx::new(),
        &artifact.measurements,
        &artifact.executable_hash,
        0.9,
    )
    .unwrap();
    assert_eq!(rebuilt.measurement_hash, artifact.measurement_hash);
    assert_eq!(rebuilt.calibration, artifact.calibration);
    assert_eq!(
        serde_json::to_value(&rebuilt.costs).unwrap(),
        serde_json::to_value(&artifact.costs).unwrap()
    );
    for record in artifact
        .measurements
        .values()
        .filter(|r| r.correlation.is_none())
    {
        let mol =
            qemicore_mol::io::parse(&record.spec.mol.geom, qemicore_mol::io::Format::Xyz, 0, 1)
                .unwrap();
        let n = f64::from(
            u32::try_from(
                qemicore_basis::BasisSet::build(BASIS, &mol)
                    .unwrap()
                    .n_functions(),
            )
            .unwrap(),
        );
        let atoms = f64::from(u32::try_from(mol.atoms.len()).unwrap());
        let cost = &artifact.costs[&record.level];
        let prediction =
            cost.scf_seconds_per_n4 * n.powi(4) + cost.seconds_per_atom_n2 * atoms * n.powi(2);
        assert!(prediction >= record.seconds * (1.0 - 1e-14));
    }
}

#[test]
fn dft_options_are_explicit_and_smoke_preflight_does_not_fit() {
    let args = ["--set", "dft-ladder", "--dry-run", "--limit", "2"].map(String::from);
    let options = super::super::Options::parse(&args).unwrap();
    assert!(options.dry_run);
    assert_eq!(options.limit, Some(2));
    assert_eq!(options.set.as_deref(), Some("dft-ladder"));
}

#[test]
fn fits_require_the_complete_exact_native_request_set() {
    let records = fixtures();
    let artifact = fit(&Ctx::new(), &records, "synthetic", 0.9).unwrap();
    assert_eq!(artifact.calibration.models.len(), 5);
    for model in artifact.calibration.models.values() {
        assert_eq!(model.residuals.len(), super::super::REACTIONS.len());
        let first = &super::super::REACTIONS[0];
        let expected: f64 = first
            .terms
            .iter()
            .map(|(c, name)| {
                f64::from(*c) * records[&key(name, &Calibration::key(&model.method, BASIS))].total
            })
            .sum::<f64>()
            - first
                .terms
                .iter()
                .map(|(c, name)| f64::from(*c) * records[&key(name, REFERENCE)].total)
                .sum::<f64>();
        assert_eq!(model.residuals[0].to_bits(), expected.to_bits());
    }
    let serialized = serde_json::to_string(&artifact).unwrap();
    assert_eq!(
        Calibration::from_json(&serialized).unwrap(),
        artifact.calibration
    );
    for mutation in 0..5 {
        let mut changed = records.clone();
        let first_key = changed.keys().next().unwrap().clone();
        match mutation {
            0 => {
                changed.remove(&first_key);
            }
            1 => changed.get_mut(&first_key).unwrap().total = f64::NAN,
            2 => changed.get_mut(&first_key).unwrap().iterations = 0,
            3 => changed.get_mut(&first_key).unwrap().request_hash.clear(),
            _ => changed.get_mut(&first_key).unwrap().spec.method.basis = "STO-3G".into(),
        }
        assert!(
            fit(&Ctx::new(), &changed, "synthetic", 0.9).is_err(),
            "mutation {mutation}"
        );
    }
    assert!(fit(&Ctx::new(), &records, "synthetic", 0.99).is_err());
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        fit(&cancelled, &records, "synthetic", 0.9),
        Err(QError::Cancelled { .. })
    ));
}

#[test]
fn scientific_identity_excludes_timings_but_tracks_actual_energy_changes() {
    let mut records = fixtures();
    let first = fit(&Ctx::new(), &records, "synthetic", 0.9).unwrap();
    for record in records.values_mut() {
        record.seconds += 10.0;
    }
    let timing = fit(&Ctx::new(), &records, "synthetic", 0.9).unwrap();
    assert_eq!(first.measurement_hash, timing.measurement_hash);
    assert_eq!(first.calibration, timing.calibration);
    records.values_mut().next().unwrap().total += 0.01;
    assert_ne!(
        first.measurement_hash,
        fit(&Ctx::new(), &records, "synthetic", 0.9)
            .unwrap()
            .measurement_hash
    );
}

#[test]
fn checkpoints_refuse_wrong_build_and_corruption_without_rewriting_the_source() {
    let root =
        std::env::temp_dir().join(format!("qemicore-dft-calibration-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let path = root.join("cache.json");
    let mut state = cache::load(&path, "synthetic").unwrap();
    state.measurements = fixtures();
    cache::save(&path, &mut state).unwrap();
    assert_eq!(
        cache::load(&path, "synthetic").unwrap().measurements.len(),
        state.measurements.len()
    );
    assert!(cache::load(&path, "different-build").is_err());
    let mut value: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let record = value["measurements"]
        .as_object_mut()
        .unwrap()
        .values_mut()
        .next()
        .unwrap();
    record["total"] = 123.0.into();
    let bytes = serde_json::to_vec(&value).unwrap();
    std::fs::write(&path, &bytes).unwrap();
    assert!(cache::load(&path, "synthetic").is_err());
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    std::fs::remove_file(&path).unwrap();
    std::fs::remove_dir(root).unwrap();
}

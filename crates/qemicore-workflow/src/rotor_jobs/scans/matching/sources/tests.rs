use super::*;
use qemicore_common::schema::rotor::scan::matching::RotorMatchingSpec;

fn job() -> JobSpec {
    let mut spec = JobSpec::from_toml(include_str!(
        "../../../../../../../doc/examples/relaxed-rotor-scan.toml"
    ))
    .unwrap();
    spec.engine.thermo.as_mut().unwrap().rotor_matching = Some(RotorMatchingSpec {
        tangent_source: RotorTangentSource::ModelPath,
        degeneracy_tolerance_cm1: 1.,
        minimum_support: 0.8,
        minimum_margin: 0.5,
        maximum_coupling: 0.2,
    });
    crate::settings::canonical_spec(&spec).unwrap()
}

#[test]
fn fresh_primary_derivatives_verify_energy_modes_and_frame_before_path_adoption() {
    let spec = job();
    let mol = crate::settings::molecule_of(&spec).unwrap();
    let thermo = spec.engine.thermo.as_ref().unwrap();
    let masses = thermo.masses_u.as_ref().unwrap();
    let models = thermo.rotor_scans.as_ref().unwrap();
    let ctx = Ctx::new();
    let basis = qemicore_basis::BasisSet::build("STO-3G", &mol).unwrap();
    let reference = frequency_response::Reference::new(&ctx, &spec, &mol, &basis).unwrap();
    let hessian = reference.hessian().unwrap();
    let view = hessian.view();
    let v = vibrations::run_with_masses(&ctx, &mol, view.matrix, masses).unwrap();
    let normal = frequency_response::normal_modes(&spec, &mol, &v).unwrap();
    let bytes = super::super::super::callback_workspace(&spec, &mol).unwrap();
    let matching_ctx = Ctx::new().with_memory_limit(bytes);
    let controls = correspondence::Settings {
        degeneracy_tolerance_cm1: 1.,
        minimum_support: 0.8,
        minimum_margin: 0.5,
        maximum_coupling: 0.2,
    };
    let input = |waves, stored_modes, primary_energy| Input {
        ctx: &matching_ctx,
        spec: &spec,
        mol: &mol,
        masses,
        models,
        modes: &v.normal_modes,
        waves,
        stored_modes,
        primary_energy,
        controls,
    };
    let fresh = input(&v.wavenumbers, &normal, reference.energy())
        .fresh()
        .unwrap();
    assert_eq!(
        fresh.evidence.energy_hartree.to_bits(),
        reference.energy().to_bits()
    );
    assert_eq!(fresh.evidence.iterations, reference.iterations());
    assert_eq!(
        fresh.evidence.algorithm,
        frequency_response::algorithm(&spec)
    );
    assert_eq!(fresh.evidence.geometry_bohr, normal.geometry_bohr);
    assert_eq!(fresh.evidence.masses_u, *masses);
    assert_eq!(fresh.evidence.gradient_hartree_per_bohr, view.gradient);
    for i in 0..3 * mol.len() {
        for j in 0..3 * mol.len() {
            assert_eq!(
                fresh.hessian.get(i, j).to_bits(),
                view.matrix.get(i, j).to_bits()
            );
            assert_eq!(
                fresh.evidence.hessian_hartree_per_bohr2[i][j].to_bits(),
                view.matrix.get(i, j).to_bits()
            );
        }
    }
    assert!(
        input(&v.wavenumbers, &normal, reference.energy() + 1e-8)
            .fresh()
            .is_err()
    );
    let mut waves = v.wavenumbers.clone();
    waves[0] += 1e-8;
    assert!(input(&waves, &normal, reference.energy()).fresh().is_err());
    let mut changed = normal.clone();
    changed.modes[0].displacements[0][0] += 1e-8;
    assert!(
        input(&v.wavenumbers, &changed, reference.energy())
            .fresh()
            .is_err()
    );
    let mut changed_geometry = normal.clone();
    changed_geometry.geometry_bohr[0][0] += 1e-8;
    assert!(
        input(&v.wavenumbers, &changed_geometry, reference.energy())
            .fresh()
            .is_err()
    );
    let short = Ctx::new().with_memory_limit(bytes - 1);
    let request = Input {
        ctx: &short,
        ..input(&v.wavenumbers, &normal, reference.energy())
    };
    assert_eq!(request.fresh().err().unwrap().code(), "MEM_EXCEEDED");
    assert_eq!(short.memory().used(), 0);
    assert_eq!(matching_ctx.memory().used(), 0);
}

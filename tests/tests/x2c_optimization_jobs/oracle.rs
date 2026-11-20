//! Reconstruct every evaluated molecule directly from exact native Bohr values.
use super::{CalcResult, Ctx, JobSpec, canonical_spec};
use qemicore_basis::BasisSet;
use qemicore_mol::{Molecule, geometry::Point, io};
use qemicore_scf::x2c::{self, NuclearModel, Settings};

fn native(spec: &JobSpec, mol: &Molecule) -> (f64, Vec<[f64; 3]>) {
    let ctx = Ctx::new();
    let basis = BasisSet::build(&spec.method.basis, mol).unwrap();
    let settings = Settings {
        convergence: spec.engine.convergence.unwrap(),
        max_iterations: spec.engine.max_iterations.unwrap(),
        linear_dependency_threshold: spec.engine.linear_dependency_threshold.unwrap(),
        diis_space: spec.engine.diis_space.unwrap() as usize,
        direct: spec.engine.fock.as_deref() == Some("direct"),
    };
    let nuclei = match &spec.method.nuclei {
        Some(qemicore_common::schema::job::NucleiSpec::Gaussian { rms_radii_bohr }) => {
            NuclearModel::Gaussian(x2c::GaussianNuclei::from_rms_radii(rms_radii_bohr).unwrap())
        }
        _ => NuclearModel::Point,
    };
    match spec.method.method.as_str() {
        "X2C-RHF" => {
            let s = x2c::run_rhf_with_nuclei(&ctx, mol, &basis, settings, &nuclei).unwrap();
            (
                s.energy_total(),
                x2c::gradient::rhf(&ctx, mol, &basis, &s)
                    .unwrap()
                    .components,
            )
        }
        "X2C-UHF" => {
            let s = x2c::run_uhf_with_nuclei(&ctx, mol, &basis, settings, &nuclei).unwrap();
            (
                s.energy_total(),
                x2c::gradient::uhf(&ctx, mol, &basis, &s)
                    .unwrap()
                    .components,
            )
        }
        "X2C-ROHF" => {
            let convention = if spec.engine.rohf_convention.as_deref() == Some("davidson") {
                qemicore_scf::rohf::Convention::Davidson
            } else {
                qemicore_scf::rohf::Convention::Roothaan
            };
            let s = x2c::run_rohf_with_nuclei(&ctx, mol, &basis, settings, convention, &nuclei)
                .unwrap();
            (
                s.energy_total(),
                x2c::gradient::rohf(&ctx, mol, &basis, &s)
                    .unwrap()
                    .components,
            )
        }
        _ => {
            let grid = spec.engine.grid.as_ref().unwrap();
            let s = qemicore_dft::x2c::gradient::run_with_nuclei(
                &ctx,
                mol,
                &basis,
                settings,
                if spec.method.method == "X2C-RKS" {
                    x2c::ks::Spin::Restricted
                } else {
                    x2c::ks::Spin::Unrestricted
                },
                Box::new(qemicore_dft::functional::pbe::Pbe0),
                qemicore_dft::grid::GridSettings {
                    radial: grid.radial.unwrap() as usize,
                    angular_degree: grid.angular_degree.unwrap(),
                    prune: grid.prune.unwrap(),
                },
                &nuclei,
            )
            .unwrap();
            (s.reference.state.energy_total(), s.gradient.components)
        }
    }
}

pub(super) fn check(spec: &JobSpec, result: &CalcResult) {
    let canonical = canonical_spec(spec).unwrap();
    let mut mol = io::parse(
        &spec.mol.geom,
        io::Format::classify(&spec.mol.geom).unwrap(),
        spec.mol.charge,
        spec.mol.mult,
    )
    .unwrap();
    let x = result.x2c.as_ref().unwrap();
    let o = x.optimization.as_ref().unwrap();
    assert_eq!(Some(&o.controls), canonical.engine.opt.as_ref());
    assert_eq!(
        o.requested_geometry,
        mol.atoms
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z])
            .collect::<Vec<_>>()
    );
    assert_eq!(
        o.starting_plan,
        qemicore_workflow::plan::plan_with_ctx(&Ctx::new(), spec)
            .unwrap()
            .x2c
            .unwrap()
    );
    assert!(!o.minimum_verified);
    for row in &o.evaluations {
        for (atom, &[x, y, z]) in mol.atoms.iter_mut().zip(&row.geometry) {
            atom.position = Point::bohr(x, y, z);
        }
        let (energy, gradient) = native(&canonical, &mol);
        assert_eq!(energy.to_bits(), row.energy.to_bits());
        assert_eq!(
            gradient
                .iter()
                .flatten()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            row.gradient
                .iter()
                .flatten()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
    }
    let mut accepted = 0;
    for c in &o.cycles {
        accepted += c.rejected + 1;
        assert_eq!(accepted, c.accepted);
        assert_eq!(c.energy.to_bits(), o.evaluations[accepted].energy.to_bits());
    }
    assert_eq!(accepted + 1, o.evaluations.len());
    assert_eq!(o.final_evaluation, o.evaluations[accepted]);
    assert_eq!(
        o.final_evaluation.energy.to_bits(),
        result.energy.total.to_bits()
    );
    assert_eq!(
        o.final_evaluation.gradient,
        result.gradient.as_ref().unwrap().components
    );
    assert_eq!(
        serde_json::from_str::<CalcResult>(&result.to_json().unwrap())
            .unwrap()
            .x2c,
        result.x2c
    );
    let report = qemicore_common::report::markdown::render(result).unwrap();
    assert!(
        report.contains("X2C Cartesian optimization")
            && report.contains("independently replayed final state")
    );
}

pub(super) fn harmonic(spec: &JobSpec, result: &CalcResult) {
    use qemicore_scf::x2c::response;
    let ctx = Ctx::new();
    let s = canonical_spec(spec).unwrap();
    let v = result
        .x2c
        .as_ref()
        .unwrap()
        .optimization
        .as_ref()
        .unwrap()
        .verification
        .as_ref()
        .unwrap();
    let (mol, basis, settings, nuclei) = harmonic_inputs(&s, &v.geometry);
    let h = &v.frequencies.harmonic;
    macro_rules! check {
        ($r:expr) => {{
            let r = $r.unwrap();
            let native = r.hessian(&ctx).unwrap();
            assert_eq!(
                h.reference_energy_hartree.to_bits(),
                r.state().energy_total().to_bits()
            );
            assert_eq!(h.gradient_hartree_per_bohr, native.gradient);
            assert_eq!(h.response_iterations, native.iterations);
            assert_eq!(h.response_residuals, native.residuals);
            for i in 0..3 * mol.len() {
                for j in 0..3 * mol.len() {
                    assert_eq!(
                        h.hessian_hartree_per_bohr2[i][j].to_bits(),
                        native.matrix.get(i, j).to_bits()
                    );
                }
            }
            let modes = qemicore_opt::vibrations::run_with_masses(
                &ctx,
                &mol,
                &native.matrix,
                &v.plan.masses_u,
            )
            .unwrap();
            assert_eq!(h.wavenumbers, modes.wavenumbers);
        }};
    }
    match s.method.method.as_str() {
        "X2C-RHF" => check!(response::Reference::new(
            &ctx, &mol, &basis, settings, &nuclei
        )),
        "X2C-UHF" => check!(response::unrestricted::Reference::new(
            &ctx, &mol, &basis, settings, &nuclei
        )),
        "X2C-ROHF" => check!(response::restricted_open::Reference::new(
            &ctx,
            &mol,
            &basis,
            settings,
            if s.engine.rohf_convention.as_deref() == Some("davidson") {
                qemicore_scf::rohf::Convention::Davidson
            } else {
                qemicore_scf::rohf::Convention::Roothaan
            },
            &nuclei
        )),
        _ => {
            let grid = s.engine.grid.as_ref().unwrap();
            let grid = qemicore_dft::grid::MolecularGrid::build(
                &ctx,
                &mol,
                qemicore_dft::grid::GridSettings {
                    radial: grid.radial.unwrap() as usize,
                    angular_degree: grid.angular_degree.unwrap(),
                    prune: grid.prune.unwrap(),
                },
            )
            .unwrap();
            check!(qemicore_dft::x2c::response::Reference::new_second_order(
                &ctx,
                &mol,
                &basis,
                settings,
                if s.method.method == "X2C-RKS" {
                    x2c::ks::Spin::Restricted
                } else {
                    x2c::ks::Spin::Unrestricted
                },
                Box::new(qemicore_dft::functional::pbe::Pbe0),
                grid,
                &nuclei
            ));
        }
    }
}

fn harmonic_inputs(
    s: &JobSpec,
    geometry: &[[f64; 3]],
) -> (Molecule, BasisSet, Settings, NuclearModel) {
    let mut mol = io::parse(
        &s.mol.geom,
        io::Format::classify(&s.mol.geom).unwrap(),
        s.mol.charge,
        s.mol.mult,
    )
    .unwrap();
    for (a, &[x, y, z]) in mol.atoms.iter_mut().zip(geometry) {
        a.position = Point::bohr(x, y, z);
    }
    let basis = BasisSet::build(&s.method.basis, &mol).unwrap();
    let settings = Settings {
        convergence: s.engine.convergence.unwrap(),
        max_iterations: s.engine.max_iterations.unwrap(),
        linear_dependency_threshold: s.engine.linear_dependency_threshold.unwrap(),
        diis_space: s.engine.diis_space.unwrap() as usize,
        direct: s.engine.fock.as_deref() == Some("direct"),
    };
    let nuclei = match &s.method.nuclei {
        Some(qemicore_common::schema::job::NucleiSpec::Gaussian { rms_radii_bohr }) => {
            NuclearModel::Gaussian(x2c::GaussianNuclei::from_rms_radii(rms_radii_bohr).unwrap())
        }
        _ => NuclearModel::Point,
    };
    (mol, basis, settings, nuclei)
}

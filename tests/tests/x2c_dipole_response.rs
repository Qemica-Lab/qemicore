//! Complete picture-change plus independently relaxed native HF/KS densities.
use qemicore_basis::BasisSet;
use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_dft::{
    functional::{Functional, lda::Svwn, mixture::Mixture, pbe::Pbe0},
    grid::{GridSettings, MolecularGrid},
};
use qemicore_mol::Molecule;
use qemicore_props::x2c::{self as props, directional};
use qemicore_scf::{
    rohf::Convention,
    x2c::{self, NuclearModel, Settings, response},
};

const D: [[f64; 3]; 2] = [[0.13, -0.21, 0.07], [-0.1, 0.04, 0.31]];
#[derive(Clone, Copy, Debug)]
enum Family {
    Rhf,
    Uhf,
    Rohf(Convention),
    Ks(x2c::ks::Spin, usize),
}
fn functional(i: usize) -> Box<dyn Functional> {
    match i {
        0 => Box::new(Svwn),
        1 => Box::new(Pbe0),
        _ => {
            Box::new(Mixture::new("same-name", 0.23, &[(0.37, "slater"), (0.4, "pbe-c")]).unwrap())
        }
    }
}

#[derive(Clone, Copy)]
struct Model {
    family: Family,
    finite: bool,
    direct: bool,
}
fn calculate(
    ctx: &Ctx,
    m: &Molecule,
    model: Model,
    seeds: Option<&[[f64; 3]]>,
) -> (props::DipoleExpectation, Option<directional::Response>) {
    let b = BasisSet::build("STO-3G", m).unwrap();
    let settings = Settings {
        convergence: 1e-12,
        max_iterations: 256,
        direct: model.direct,
        ..Default::default()
    };
    let nuclei = if model.finite {
        NuclearModel::Gaussian(
            x2c::GaussianNuclei::from_rms_radii(&[Length::bohr(0.1), Length::bohr(0.2)]).unwrap(),
        )
    } else {
        NuclearModel::Point
    };
    match model.family {
        Family::Rhf => {
            let r = response::Reference::new(ctx, m, &b, settings, &nuclei).unwrap();
            let s = r.state();
            let old = props::dipole(ctx, m, &s.hamiltonian, s.density()).unwrap();
            let got = seeds.map(|d| {
                let dp = r.directional(ctx, d).unwrap();
                directional::evaluate(ctx, m, &s.hamiltonian, s.density(), &dp.relaxed.density, d)
                    .unwrap()
            });
            (old, got)
        }
        Family::Uhf => {
            let r = response::unrestricted::Reference::new(ctx, m, &b, settings, &nuclei).unwrap();
            let s = r.state();
            let p = s.alpha().density.axpy(1., &s.beta().density).unwrap();
            let old = props::dipole(ctx, m, &s.hamiltonian, &p).unwrap();
            let got = seeds.map(|d| {
                let dp = r.directional(ctx, d).unwrap();
                let dp = dp.relaxed.spin[0]
                    .density
                    .axpy(1., &dp.relaxed.spin[1].density)
                    .unwrap();
                directional::evaluate(ctx, m, &s.hamiltonian, &p, &dp, d).unwrap()
            });
            (old, got)
        }
        Family::Rohf(c) => {
            let r = response::restricted_open::Reference::new(ctx, m, &b, settings, c, &nuclei)
                .unwrap();
            let s = r.state();
            let p = s.density_alpha().axpy(1., s.density_beta()).unwrap();
            let old = props::dipole(ctx, m, &s.hamiltonian, &p).unwrap();
            let got = seeds.map(|d| {
                let dp = r.directional(ctx, d).unwrap();
                let dp = dp.relaxed.density[0]
                    .axpy(1., &dp.relaxed.density[1])
                    .unwrap();
                directional::evaluate(ctx, m, &s.hamiltonian, &p, &dp, d).unwrap()
            });
            (old, got)
        }
        Family::Ks(spin, i) => ks(ctx, m, &b, settings, &nuclei, (spin, i), seeds),
    }
}

fn ks(
    ctx: &Ctx,
    m: &Molecule,
    b: &BasisSet,
    settings: Settings,
    nuclei: &NuclearModel,
    controls: (x2c::ks::Spin, usize),
    seeds: Option<&[[f64; 3]]>,
) -> (props::DipoleExpectation, Option<directional::Response>) {
    let (spin, i) = controls;
    let grid = MolecularGrid::build(
        ctx,
        m,
        GridSettings {
            radial: 24,
            angular_degree: 11,
            prune: i == 2,
        },
    )
    .unwrap();
    let r = qemicore_dft::x2c::response::Reference::new(
        ctx,
        m,
        b,
        settings,
        spin,
        functional(i),
        grid,
        nuclei,
    )
    .unwrap();
    let s = r.state();
    let p = s.alpha().density.axpy(1., &s.beta().density).unwrap();
    let old = props::dipole(ctx, m, &s.hamiltonian, &p).unwrap();
    let got = seeds.map(|d| {
        let dp = r.directional(ctx, d).unwrap();
        let dp = dp.relaxed.spin[0]
            .density
            .axpy(1., &dp.relaxed.spin[1].density)
            .unwrap();
        directional::evaluate(ctx, m, &s.hamiltonian, &p, &dp, d).unwrap()
    });
    (old, got)
}

fn system(family: Family, empty_beta: bool) -> Molecule {
    let open = matches!(
        family,
        Family::Uhf | Family::Rohf(_) | Family::Ks(x2c::ks::Spin::Unrestricted, _)
    );
    let atom = if open && !empty_beta { "Li" } else { "He" };
    qemicore_mol::io::xyz::parse(
        &format!("{atom} 0.1 -0.2 -0.4\nH 0.3 0.1 0.7"),
        if open && empty_beta { 2 } else { 1 },
        if open { 2 } else { 1 },
    )
    .unwrap()
}
fn shifted(m: &Molecule, d: &[[f64; 3]], step: f64) -> Molecule {
    let mut moved = m.clone();
    for (a, d) in moved.atoms.iter_mut().zip(d) {
        a.position.x += step * d[0];
        a.position.y += step * d[1];
        a.position.z += step * d[2];
    }
    moved
}
fn check(model: Model, empty_beta: bool) {
    let mut directions = vec![D];
    for coordinate in 0..6 {
        let mut seed = [[0.; 3]; 2];
        seed[coordinate / 3][coordinate % 3] = 1.;
        directions.push(seed);
    }
    for direction in directions {
        check_direction(model, empty_beta, &direction);
    }
}

fn check_direction(model: Model, empty_beta: bool, direction: &[[f64; 3]]) {
    let ctx = Ctx::new();
    let mol = system(model.family, empty_beta);
    let (old, got) = calculate(&ctx, &mol, model, Some(direction));
    let got = got.unwrap();
    for k in 0..3 {
        assert!((old.dipole.au[k] - got.dipole.au[k]).abs() < 2e-10);
    }
    assert!(got.electron_count_derivative.abs() < 2e-8);
    assert_eq!(ctx.memory().used(), 0);
    for step in [2e-4, 1e-4] {
        let (plus, _) = calculate(&ctx, &shifted(&mol, direction, step), model, None);
        let (minus, _) = calculate(&ctx, &shifted(&mol, direction, -step), model, None);
        for k in 0..3 {
            let moving = (plus.dipole.au[k] - minus.dipole.au[k]) / (2. * step);
            let charge = f64::from(mol.charge);
            let fixed = (plus.dipole.au[k] + charge * plus.dipole.origin[k]
                - minus.dipole.au[k]
                - charge * minus.dipole.origin[k])
                / (2. * step);
            assert!(
                (moving - got.moving_origin_derivative[k]).abs() < 5e-6,
                "{:?}/{}/{}/{step}/{k}: {moving} vs {}",
                model.family,
                model.finite,
                model.direct,
                got.moving_origin_derivative[k]
            );
            assert!((fixed - got.fixed_origin_derivative[k]).abs() < 5e-6);
        }
    }
}

#[test]
fn all_hf_families_conventions_nuclei_and_eri_builds_match_reconverged_dipoles() {
    for family in [
        Family::Rhf,
        Family::Uhf,
        Family::Rohf(Convention::Roothaan),
        Family::Rohf(Convention::Davidson),
    ] {
        for finite in [false, true] {
            for direct in [false, true] {
                check(
                    Model {
                        family,
                        finite,
                        direct,
                    },
                    false,
                );
            }
        }
    }
}

#[test]
fn lda_hybrid_and_actual_custom_pruned_ks_responses_match_reconverged_dipoles() {
    for spin in [x2c::ks::Spin::Restricted, x2c::ks::Spin::Unrestricted] {
        for i in 0..3 {
            for finite in [false, true] {
                for direct in [false, true] {
                    check(
                        Model {
                            family: Family::Ks(spin, i),
                            finite,
                            direct,
                        },
                        false,
                    );
                }
            }
        }
    }
}

#[test]
fn empty_beta_and_translation_keep_fixed_and_moving_origin_response_distinct() {
    for family in [
        Family::Uhf,
        Family::Rohf(Convention::Davidson),
        Family::Ks(x2c::ks::Spin::Unrestricted, 1),
    ] {
        let model = Model {
            family,
            finite: true,
            direct: true,
        };
        check(model, true);
        let ctx = Ctx::new();
        let mol = system(family, true);
        let d = [0.2, -0.3, 0.4];
        let (_, got) = calculate(&ctx, &mol, model, Some(&[d; 2]));
        let got = got.unwrap();
        for (k, seed) in d.iter().enumerate() {
            assert!(got.moving_origin_derivative[k].abs() < 2e-8);
            assert!((got.fixed_origin_derivative[k] - f64::from(mol.charge) * seed).abs() < 2e-8);
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn worker_count_does_not_change_native_dipole_response_bits() {
    for family in [
        Family::Rhf,
        Family::Uhf,
        Family::Rohf(Convention::Davidson),
        Family::Ks(x2c::ks::Spin::Restricted, 1),
        Family::Ks(x2c::ks::Spin::Unrestricted, 2),
    ] {
        let model = Model {
            family,
            finite: true,
            direct: true,
        };
        let mol = system(family, false);
        let results: Vec<_> = [1, 2, 8]
            .into_iter()
            .map(|workers| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()
                    .unwrap()
                    .install(|| calculate(&Ctx::new(), &mol, model, Some(&D)).1.unwrap())
            })
            .collect();
        let bits = |r: &directional::Response| {
            r.dipole
                .au
                .iter()
                .chain(&r.dipole.origin)
                .chain(&r.fixed_origin_au)
                .chain(&r.fixed_origin_derivative)
                .chain(&r.moving_origin_derivative)
                .chain(&r.origin_derivative)
                .chain(&[
                    r.electron_count,
                    r.electron_count_derivative,
                    r.metric_residual,
                ])
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&results[0]), bits(&results[1]));
        assert_eq!(bits(&results[0]), bits(&results[2]));
    }
}

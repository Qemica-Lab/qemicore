//! Actual relaxed native valence densities feed the supplied dipole product rule.
use qemicore_basis::ecp_library::{self, PairedBasis};
use qemicore_common::ctx::Ctx;
use qemicore_dft::{
    ecp::{Spin, response as ks},
    functional::{
        Functional,
        b3lyp::B3lyp,
        lda::{Pw92Correlation, Svwn},
        mixture::Mixture,
        pbe::{Pbe, Pbe0},
    },
    grid::GridSettings,
};
use qemicore_ints::relativistic::semilocal::Site;
use qemicore_props::ecp::{self, directional};
use qemicore_scf::{model::response as hf, rohf::Convention};
use qemicore_tensor::dense::Matrix;

const D: [[f64; 3]; 2] = [[0.13, -0.21, 0.07], [-0.1, 0.04, 0.31]];
#[derive(Clone, Copy, Debug)]
enum Family {
    Rhf,
    Uhf,
    Rohf(Convention),
    Ks(Spin, usize),
}
fn functional(i: usize) -> Box<dyn Functional> {
    match i {
        0 => Box::new(Svwn),
        1 => Box::new(Pw92Correlation),
        2 => Box::new(Pbe),
        3 => Box::new(Pbe0),
        4 => Box::new(B3lyp),
        5 => Box::new(Mixture::new("BLYP", 0., &[(1., "b88"), (1., "lyp")]).unwrap()),
        _ => Box::new(Mixture::new("custom", 0.23, &[(0.37, "slater"), (0.4, "pbe-c")]).unwrap()),
    }
}
fn pair(ctx: &Ctx, charge: i32, mult: u32) -> PairedBasis {
    let m = qemicore_mol::io::xyz::parse("Na 0 0 0\nH 1.85 0.1 -0.05", charge, mult).unwrap();
    ecp_library::build(ctx, "LANL2DZ+6-31G", &m).unwrap()
}
fn moved(ctx: &Ctx, pair: &PairedBasis, h: f64) -> PairedBasis {
    let mut m = pair.molecule().clone();
    for (a, d) in m.atoms.iter_mut().zip(D) {
        a.position.x += h * d[0];
        a.position.y += h * d[1];
        a.position.z += h * d[2];
    }
    ecp_library::build(ctx, "LANL2DZ+6-31G", &m).unwrap()
}
fn densities(
    ctx: &Ctx,
    pair: &PairedBasis,
    family: Family,
    d: Option<&[[f64; 3]]>,
) -> (Matrix<f64>, Matrix<f64>) {
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    let (m, b) = (pair.molecule(), pair.basis());
    let controls = hf::Settings {
        envelope: qemicore_scf::model::extended::Envelope {
            exponent_ratio: 65536,
            scaled_displacement: 256,
        },
        ..Default::default()
    };
    let zero = || Matrix::zeros(b.n_functions(), b.n_functions());
    match family {
        Family::Rhf => {
            let r = hf::restricted::Reference::new(ctx, m, b, &sites, controls).unwrap();
            let dp = d.map_or_else(zero, |d| r.directional(d).unwrap().relaxed.density.clone());
            (r.state().scf.density.clone(), dp)
        }
        Family::Uhf => {
            let r = hf::Reference::new(ctx, m, b, &sites, controls).unwrap();
            let dp = d.map_or_else(zero, |d| {
                let x = r.directional(d).unwrap();
                x.relaxed.spin[0]
                    .density
                    .axpy(1., &x.relaxed.spin[1].density)
                    .unwrap()
            });
            (
                r.state()
                    .alpha()
                    .density
                    .axpy(1., &r.state().beta().density)
                    .unwrap(),
                dp,
            )
        }
        Family::Rohf(c) => {
            let r = hf::restricted_open::Reference::new(ctx, m, b, &sites, controls, c).unwrap();
            let dp = d.map_or_else(zero, |d| {
                let x = r.directional(d).unwrap();
                x.relaxed.density[0]
                    .axpy(1., &x.relaxed.density[1])
                    .unwrap()
            });
            (
                r.state()
                    .density_alpha()
                    .axpy(1., r.state().density_beta())
                    .unwrap(),
                dp,
            )
        }
        Family::Ks(spin, i) => {
            let mut controls = ks::Settings::default();
            controls.energy.model.envelope = qemicore_scf::model::extended::Envelope {
                exponent_ratio: 65536,
                scaled_displacement: 256,
            };
            let r = ks::Reference::new(
                ctx,
                m,
                b,
                &sites,
                controls,
                spin,
                functional(i),
                GridSettings {
                    radial: 24,
                    angular_degree: 11,
                    prune: false,
                },
            )
            .unwrap();
            let dp = d.map_or_else(zero, |d| {
                let x = r.directional(d).unwrap();
                x.relaxed.spin[0]
                    .density
                    .axpy(1., &x.relaxed.spin[1].density)
                    .unwrap()
            });
            (
                r.state()
                    .alpha()
                    .density
                    .axpy(1., &r.state().beta().density)
                    .unwrap(),
                dp,
            )
        }
    }
}
fn check(charge: i32, mult: u32, family: Family) {
    let ctx = Ctx::new();
    let pair = pair(&ctx, charge, mult);
    let held = ctx.memory().used();
    let (p, dp) = densities(&ctx, &pair, family, Some(&D));
    let got = directional::evaluate(&ctx, &pair, &p, &dp, &D).unwrap();
    let old = ecp::moments(&ctx, &pair, &p).unwrap().dipole;
    for k in 0..3 {
        assert!((got.dipole.au[k] - old.au[k]).abs() < 2e-10);
    }
    assert!(got.electron_count_derivative.abs() < 2e-8);
    // The existing SVWN cutoff regression requires a local smooth interval;
    // preserve its reviewed smaller steps, not a looser derivative gate.
    let steps = if matches!(family, Family::Ks(_, 0)) {
        [1e-5, 5e-6]
    } else {
        [1e-4, 5e-5]
    };
    for h in steps {
        let value = |h| {
            let pair = moved(&ctx, &pair, h);
            let (p, _) = densities(&ctx, &pair, family, None);
            ecp::moments(&ctx, &pair, &p).unwrap().dipole
        };
        let (a, b) = (value(h), value(-h));
        for k in 0..3 {
            let moving = (a.au[k] - b.au[k]) / (2. * h);
            let fixed = (a.au[k] + f64::from(charge) * a.origin[k]
                - b.au[k]
                - f64::from(charge) * b.origin[k])
                / (2. * h);
            assert!(
                (moving - got.moving_origin_derivative[k]).abs() < 3e-6,
                "{family:?} axis{k} h{h}: moving {moving:e} vs {:?}",
                got.moving_origin_derivative
            );
            assert!(
                (fixed - got.fixed_origin_derivative[k]).abs() < 3e-6,
                "{family:?} fixed axis{k}"
            );
        }
    }
    assert_eq!(ctx.memory().used(), held);
    drop(pair);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn rhf_uhf_and_both_rohf_conventions_match_reconverged_native_dipoles() {
    check(0, 1, Family::Rhf);
    check(-1, 2, Family::Uhf);
    for c in [Convention::Roothaan, Convention::Davidson] {
        check(-1, 2, Family::Rohf(c));
    }
}
#[test]
fn all_curated_restricted_ks_functionals_match_reconverged_native_dipoles() {
    for i in 0..6 {
        check(0, 1, Family::Ks(Spin::Restricted, i));
    }
}
#[test]
fn open_empty_beta_and_custom_ks_responses_match_reconverged_native_dipoles() {
    check(-1, 2, Family::Ks(Spin::Unrestricted, 2));
    check(1, 2, Family::Ks(Spin::Unrestricted, 3));
    check(0, 1, Family::Ks(Spin::Restricted, 6));
}
fn bits(r: directional::Response) -> Vec<u64> {
    r.dipole
        .au
        .into_iter()
        .chain(r.dipole.origin)
        .chain(r.fixed_origin_au)
        .chain(r.fixed_origin_derivative)
        .chain(r.moving_origin_derivative)
        .chain(r.origin_derivative)
        .chain([r.electron_count, r.electron_count_derivative])
        .map(f64::to_bits)
        .collect()
}
#[test]
fn actual_native_reference_and_dipole_response_are_worker_identical() {
    let run = || {
        let ctx = Ctx::new();
        let pair = pair(&ctx, 0, 1);
        let (p, dp) = densities(&ctx, &pair, Family::Ks(Spin::Restricted, 3), Some(&D));
        bits(directional::evaluate(&ctx, &pair, &p, &dp, &D).unwrap())
    };
    let expected = run();
    for n in [1, 2, 8] {
        let got = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(run);
        assert_eq!(got, expected);
    }
}

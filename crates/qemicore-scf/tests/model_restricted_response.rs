//! Restricted valence response checked against independent native reconvergence.
use qemicore_basis::{
    BasisSet, Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_common::ctx::Ctx;
use qemicore_ints::relativistic::semilocal::{Site, analytic::extended::Envelope};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::model::response::restricted::{self as response, Reference, Response, Settings};
use qemicore_tensor::dense::Matrix;

#[path = "model_restricted_response/guards.rs"]
mod guards;

const D: [[f64; 3]; 2] = [[0.2, -0.1, 0.3], [-0.3, 0.4, -0.2]];
fn fixture(charge: i32, multiplicity: u32) -> (Molecule, BasisSet, SemilocalEcp) {
    let m = Molecule::new(
        vec![
            Atom::new("Na", Point::bohr(0.1, -0.2, 0.3)).unwrap(),
            Atom::new("H", Point::bohr(1.4, 0.3, -0.2)).unwrap(),
        ],
        charge,
        multiplicity,
    )
    .unwrap();
    let b = BasisSet {
        name: "relaxed valence response".into(),
        shells: vec![
            Shell::new(0, vec![0.7], &[1.], m.atoms[0].position, 0).unwrap(),
            Shell::new(0, vec![0.2], &[1.], m.atoms[0].position, 0).unwrap(),
            Shell::new(0, vec![0.8], &[1.], m.atoms[1].position, 1).unwrap(),
        ],
    };
    let ecp = SemilocalEcp::new(
        LocalEcp::new(11, 10, vec![GaussianTerm::new(0, 0.6, -0.15).unwrap()]).unwrap(),
        vec![ProjectorChannel::new(0, vec![GaussianTerm::new(-2, 0.6, 0.03).unwrap()]).unwrap()],
    )
    .unwrap();
    (m, b, ecp)
}
fn settings() -> Settings {
    Settings {
        envelope: Envelope {
            exponent_ratio: 64,
            scaled_displacement: 8,
        },
        ..Settings::default()
    }
}
fn moved(m: &Molecule, b: &BasisSet, h: f64) -> (Molecule, BasisSet) {
    let mut m = m.clone();
    let mut b = b.clone();
    for (a, d) in m.atoms.iter_mut().zip(D) {
        a.position.x += h * d[0];
        a.position.y += h * d[1];
        a.position.z += h * d[2];
    }
    for s in &mut b.shells {
        s.center = m.atoms[s.atom].position;
    }
    (m, b)
}
fn scaled(a: &Matrix<f64>, s: f64) -> Matrix<f64> {
    Matrix::from_col_major(
        a.rows(),
        a.cols(),
        a.as_slice().iter().map(|v| s * v).collect(),
    )
    .unwrap()
}
fn near(a: &Matrix<f64>, b: &Matrix<f64>, tol: f64) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    let error = a.axpy(-1., b).unwrap().max_abs();
    assert!(error <= tol, "matrix error {error:e}, gate {tol:e}");
}
fn trace(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    a.as_slice()
        .iter()
        .zip(b.as_slice())
        .map(|(a, b)| a * b)
        .sum()
}

fn bits(r: &Response<'_>) -> Vec<u64> {
    let mut out: Vec<_> = [
        &r.relaxed.density,
        &r.relaxed.coefficients,
        &r.relaxed.fock,
        &r.relaxed.mo_fock,
        &r.weighted_density,
        &r.explicit.overlap_derivative,
        &r.explicit.core_derivative,
        &r.explicit.fock_derivative[0],
    ]
    .into_iter()
    .flat_map(Matrix::as_slice)
    .map(|x| x.to_bits())
    .chain([
        r.energy_derivative.to_bits(),
        r.energy_consistency_change.to_bits(),
        r.relaxed.residual.to_bits(),
        r.relaxed.iterations as u64,
    ])
    .collect();
    for site in &r.refinement {
        out.extend([
            site.atom as u64,
            site.radial_order as u64,
            site.comparison_order as u64,
        ]);
        for channel in [&site.value, site.derivative.as_ref().unwrap()] {
            out.extend([channel.net.to_bits(), channel.term_sum.to_bits()]);
            for term in &channel.terms {
                out.extend([
                    u64::from(term.l),
                    term.term_index as u64,
                    term.change.to_bits(),
                ]);
            }
        }
    }
    out
}
fn check(ctx: &Ctx, m: &Molecule, b: &BasisSet, sites: &[Site<'_>], controls: Settings) {
    let reference = Reference::new(ctx, m, b, sites, controls).unwrap();
    let r = reference.directional(&D).unwrap();
    assert!(r.energy_consistency_change < 1e-10);
    let settings = response::scf_settings();
    assert_eq!(settings.convergence.to_bits(), 1e-11_f64.to_bits());
    assert_eq!(
        settings.linear_dependency_threshold.to_bits(),
        1e-10_f64.to_bits()
    );
    assert_eq!((settings.max_iterations, settings.diis_space), (200, 8));
    assert!(reference.state().scf.eri.is_none());
    for h in [1e-4, 5e-5] {
        let (mp, bp) = moved(m, b, h);
        let (mm, bm) = moved(m, b, -h);
        let plus = Reference::new(ctx, &mp, &bp, sites, controls).unwrap();
        let minus = Reference::new(ctx, &mm, &bm, sites, controls).unwrap();
        for (actual, p, n) in [
            (
                &r.relaxed.density,
                &plus.state().scf.density,
                &minus.state().scf.density,
            ),
            (&r.relaxed.fock, plus.fock(), minus.fock()),
            (
                &r.weighted_density,
                plus.weighted_density(),
                minus.weighted_density(),
            ),
        ] {
            near(actual, &scaled(&p.axpy(-1., n).unwrap(), 0.5 / h), 2e-6);
        }
        let fd = (plus.state().scf.energy_total - minus.state().scf.energy_total) / (2. * h);
        assert!(
            (r.energy_derivative - fd).abs() < 2e-7,
            "{} vs {fd}",
            r.energy_derivative
        );
    }
    let g = qemicore_scf::model::extended::gradient::rhf(ctx, m, b, sites, controls).unwrap();
    let projected: f64 = g
        .result
        .gradient
        .iter()
        .flatten()
        .zip(D.iter().flatten())
        .map(|(g, d)| g * d)
        .sum();
    assert!((projected - r.energy_derivative).abs() < 2e-8);
    check_metric(&reference, &r);
}
fn check_metric(reference: &Reference<'_>, r: &Response<'_>) {
    let state = &reference.state().scf;
    let p = &state.density;
    let dp = &r.relaxed.density;
    let s = reference.overlap();
    let ds = &r.explicit.overlap_derivative;
    assert!((trace(dp, s) + trace(p, ds)).abs() < 2e-9);
    let idempotency = dp
        .matmul(s)
        .unwrap()
        .matmul(p)
        .unwrap()
        .axpy(1., &p.matmul(s).unwrap().matmul(dp).unwrap())
        .unwrap()
        .axpy(1., &p.matmul(ds).unwrap().matmul(p).unwrap())
        .unwrap();
    near(&idempotency, &scaled(dp, 2.), 2e-9);
    let c = &state.coefficients;
    let dc = &r.relaxed.coefficients;
    let normalization = dc
        .transpose()
        .matmul(s)
        .unwrap()
        .matmul(c)
        .unwrap()
        .axpy(1., &c.transpose().matmul(s).unwrap().matmul(dc).unwrap())
        .unwrap()
        .axpy(1., &c.transpose().matmul(ds).unwrap().matmul(c).unwrap())
        .unwrap();
    assert!(normalization.max_abs() < 2e-9);
}

#[test]
fn restricted_density_fock_pulay_and_energy_match_two_step_reconvergence() {
    let ctx = Ctx::new();
    for charge in [0, -2, -4] {
        let (m, b, ecp) = fixture(charge, 1);
        check(
            &ctx,
            &m,
            &b,
            &[Site {
                atom: 0,
                potential: &ecp,
            }],
            settings(),
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn paired_nah_uses_embedded_data_and_native_reconvergence() {
    let ctx = Ctx::new();
    let m = qemicore_mol::io::parse(
        "Na 0 0 0\nH 1.85 0.1 -0.05",
        qemicore_mol::io::Format::Xyz,
        0,
        1,
    )
    .unwrap();
    let pair = qemicore_basis::ecp_library::build(&ctx, "LANL2DZ+6-31G", &m).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    check(
        &ctx,
        pair.molecule(),
        pair.basis(),
        &sites,
        Settings {
            envelope: Envelope {
                exponent_ratio: 65536,
                scaled_displacement: 256,
            },
            ..Settings::default()
        },
    );
    drop(pair);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn cartesian_and_pure_spd_restricted_response_matches_reconvergence() {
    let ctx = Ctx::new();
    for pure in [false, true] {
        let (m, mut b, ecp) = fixture(0, 1);
        for (l, atom) in [(1, 1), (2, 0)] {
            let mut shell = Shell::new(
                l,
                vec![0.8, 0.35],
                &[0.7, -0.2],
                m.atoms[atom].position,
                atom,
            )
            .unwrap();
            shell.pure = pure;
            b.shells.push(shell);
        }
        check(
            &ctx,
            &m,
            &b,
            &[Site {
                atom: 0,
                potential: &ecp,
            }],
            settings(),
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn all_electron_and_closed_shell_uhf_limits_match_native_references() {
    let ctx = Ctx::new();
    let m = qemicore_mol::io::parse(
        "Li 0 0 0\nH 1.1 0.2 -0.1",
        qemicore_mol::io::Format::Xyz,
        0,
        1,
    )
    .unwrap();
    let b = BasisSet::build("STO-3G", &m).unwrap();
    let restricted = Reference::new(&ctx, &m, &b, &[], settings()).unwrap();
    let ordinary =
        qemicore_scf::cphf::directional::molecular::Reference::new(&ctx, &m, &b).unwrap();
    let a = restricted.directional(&D).unwrap();
    let ordinary = ordinary.directional(&D).unwrap();
    near(&a.relaxed.density, &ordinary.relaxed.density, 2e-9);
    near(&a.relaxed.fock, &ordinary.relaxed.fock, 2e-9);
    assert!((a.energy_derivative - ordinary.energy_derivative).abs() < 2e-9);
    let (m, b, ecp) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let restricted = Reference::new(&ctx, &m, &b, &sites, settings()).unwrap();
    let unrestricted =
        qemicore_scf::model::response::Reference::new(&ctx, &m, &b, &sites, settings()).unwrap();
    let a = restricted.directional(&D).unwrap();
    let u = unrestricted.directional(&D).unwrap();
    near(
        &a.relaxed.density,
        &u.relaxed.spin[0]
            .density
            .axpy(1., &u.relaxed.spin[1].density)
            .unwrap(),
        2e-9,
    );
    near(&a.weighted_density, &u.weighted_density, 2e-9);
    assert!((a.energy_derivative - u.energy_derivative).abs() < 2e-9);
}

#[test]
fn zero_translation_seed_scaling_and_complete_worker_bits() {
    let (m, b, ecp) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let mut baseline = None;
    for workers in [1, 2, 8] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let reference = Reference::new(&ctx, &m, &b, &sites, settings()).unwrap();
                let r = reference.directional(&D).unwrap();
                for d in [[[0.; 3]; 2], [[0.2, -0.3, 0.1]; 2]] {
                    let zero = reference.directional(&d).unwrap();
                    assert!(zero.energy_derivative.abs() < 1e-12);
                    for matrix in [
                        &zero.relaxed.density,
                        &zero.relaxed.fock,
                        &zero.weighted_density,
                    ] {
                        assert!(matrix.max_abs() < 1e-12);
                    }
                }
                let reversed = reference
                    .directional(&D.map(|d| d.map(|v| -0.5 * v)))
                    .unwrap();
                for (a, b) in [
                    (&reversed.relaxed.density, &r.relaxed.density),
                    (&reversed.relaxed.fock, &r.relaxed.fock),
                    (&reversed.weighted_density, &r.weighted_density),
                ] {
                    near(a, &scaled(b, -0.5), 2e-10);
                }
                assert!((reversed.energy_derivative + 0.5 * r.energy_derivative).abs() < 1e-12);
                let current = bits(&r);
                if let Some(expected) = &baseline {
                    assert_eq!(&current, expected);
                }
                baseline = Some(current);
            });
    }
}

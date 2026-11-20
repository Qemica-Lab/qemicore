//! Native reconvergence checks for reusable relaxed valence UHF response.
use qemicore_basis::{
    BasisSet, Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_common::ctx::Ctx;
use qemicore_ints::relativistic::semilocal::{Site, analytic::extended::Envelope};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::model::response::{self, Reference, Response, Settings};
use qemicore_tensor::dense::Matrix;

#[path = "model_response/guards.rs"]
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
    r.relaxed
        .spin
        .iter()
        .flat_map(|s| [&s.density, &s.coefficients, &s.fock, &s.mo_fock])
        .chain([&r.weighted_density])
        .flat_map(Matrix::as_slice)
        .map(|x| x.to_bits())
        .chain([r.energy_derivative.to_bits()])
        .collect()
}
fn check(ctx: &Ctx, m: &Molecule, b: &BasisSet, sites: &[Site<'_>], settings: Settings) {
    let reference = Reference::new(ctx, m, b, sites, settings).unwrap();
    let r = reference.directional(&D).unwrap();
    assert!(r.energy_consistency_change < 1e-10);
    assert_eq!(
        reference
            .state()
            .settings()
            .linear_dependency_threshold
            .to_bits(),
        1e-10_f64.to_bits()
    );
    // Fixed gates: two independent reconvergences at each of two step sizes.
    for h in [1e-4, 5e-5] {
        let (mp, bp) = moved(m, b, h);
        let (mm, bm) = moved(m, b, -h);
        let plus = Reference::new(ctx, &mp, &bp, sites, settings).unwrap();
        let minus = Reference::new(ctx, &mm, &bm, sites, settings).unwrap();
        for (spin, (p, n)) in [
            (
                &plus.state().alpha().density,
                &minus.state().alpha().density,
            ),
            (&plus.state().beta().density, &minus.state().beta().density),
        ]
        .into_iter()
        .enumerate()
        {
            near(
                &r.relaxed.spin[spin].density,
                &scaled(&p.axpy(-1., n).unwrap(), 0.5 / h),
                2e-6,
            );
            near(
                &r.relaxed.spin[spin].fock,
                &scaled(
                    &plus.fock()[spin].axpy(-1., minus.fock()[spin]).unwrap(),
                    0.5 / h,
                ),
                2e-6,
            );
        }
        near(
            &r.weighted_density,
            &scaled(
                &plus
                    .weighted_density()
                    .axpy(-1., minus.weighted_density())
                    .unwrap(),
                0.5 / h,
            ),
            2e-6,
        );
        let fd = (plus.state().energy_total() - minus.state().energy_total()) / (2. * h);
        assert!(
            (r.energy_derivative - fd).abs() < 2e-7,
            "{} vs {fd}",
            r.energy_derivative
        );
    }
    let gradient =
        qemicore_scf::model::extended::gradient::uhf(ctx, m, b, sites, settings).unwrap();
    let projected: f64 = gradient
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
    for (spin, state) in [reference.state().alpha(), reference.state().beta()]
        .into_iter()
        .enumerate()
    {
        let p = &state.density;
        let dp = &r.relaxed.spin[spin].density;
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
        near(&idempotency, dp, 2e-9);
        let c = &state.coefficients;
        let dc = &r.relaxed.spin[spin].coefficients;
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
}

#[test]
fn relaxed_spin_density_fock_pulay_and_energy_match_two_step_native_reconvergence() {
    let ctx = Ctx::new();
    for (charge, mult) in [(0, 1), (1, 2), (-1, 2)] {
        let (m, b, ecp) = fixture(charge, mult);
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
fn actual_embedded_paired_nah_reconverges_without_external_resources() {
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
fn cartesian_and_pure_spd_relaxed_response_matches_native_reconvergence() {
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
fn zero_translation_seed_scaling_spin_limits_and_worker_bits() {
    let (m, b, ecp) = fixture(1, 2);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let mut baseline = None;
    for threads in [1, 2, 8] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let reference = Reference::new(&ctx, &m, &b, &sites, settings()).unwrap();
                let r = reference.directional(&D).unwrap();
                let zero = reference.directional(&[[0.; 3]; 2]).unwrap();
                let translation = reference.directional(&[[0.2, -0.3, 0.1]; 2]).unwrap();
                for result in [&zero, &translation] {
                    assert!(result.energy_derivative.abs() < 1e-12);
                    assert!(result.weighted_density.max_abs() < 1e-12);
                    for s in &result.relaxed.spin {
                        assert!(s.density.max_abs() < 1e-12);
                        assert!(s.fock.max_abs() < 1e-12);
                    }
                }
                assert!(r.relaxed.spin[1].density.max_abs() < 1e-14);
                let reversed = reference
                    .directional(&D.map(|d| d.map(|v| -0.5 * v)))
                    .unwrap();
                near(
                    &reversed.weighted_density,
                    &scaled(&r.weighted_density, -0.5),
                    2e-10,
                );
                for spin in 0..2 {
                    near(
                        &reversed.relaxed.spin[spin].density,
                        &scaled(&r.relaxed.spin[spin].density, -0.5),
                        2e-10,
                    );
                    near(
                        &reversed.relaxed.spin[spin].fock,
                        &scaled(&r.relaxed.spin[spin].fock, -0.5),
                        2e-10,
                    );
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

#[test]
fn all_electron_limit_matches_existing_coupled_molecular_response() {
    let ctx = Ctx::new();
    let m = qemicore_mol::io::parse(
        "Li 0 0 0\nH 1.1 0.2 -0.1",
        qemicore_mol::io::Format::Xyz,
        1,
        2,
    )
    .unwrap();
    let b = BasisSet::build("STO-3G", &m).unwrap();
    let model = Reference::new(&ctx, &m, &b, &[], settings()).unwrap();
    let legacy =
        qemicore_scf::cphf::directional::unrestricted::molecular::Reference::new(&ctx, &m, &b)
            .unwrap();
    let a = model.directional(&D).unwrap();
    let b = legacy.directional(&D).unwrap();
    for spin in 0..2 {
        near(
            &a.relaxed.spin[spin].density,
            &b.relaxed.spin[spin].density,
            2e-9,
        );
        near(&a.relaxed.spin[spin].fock, &b.relaxed.spin[spin].fock, 2e-9);
    }
    assert!((a.energy_derivative - b.energy_derivative).abs() < 2e-10);
}

//! Shared-orbital valence response checked against independent native reconvergence.
use qemicore_basis::{
    BasisSet, Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_common::ctx::Ctx;
use qemicore_ints::relativistic::semilocal::{Site, analytic::extended::Envelope};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::{
    model::response::restricted_open::{self as response, Reference, Response, Settings},
    rohf::Convention,
};
use qemicore_tensor::dense::Matrix;

#[path = "model_rohf_response/guards.rs"]
mod guards;

const D: [[f64; 3]; 2] = [[0.2, -0.1, 0.3], [-0.3, 0.4, -0.2]];
const CONVENTIONS: [Convention; 2] = [Convention::Roothaan, Convention::Davidson];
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
        &r.relaxed.coefficients,
        &r.relaxed.density[0],
        &r.relaxed.density[1],
        &r.relaxed.fock[0],
        &r.relaxed.fock[1],
        &r.relaxed.mo_fock[0],
        &r.relaxed.mo_fock[1],
        &r.weighted_density,
        &r.explicit.overlap_derivative,
        &r.explicit.core_derivative,
        &r.explicit.fock_derivative[0],
        &r.explicit.fock_derivative[1],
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
    for convention in CONVENTIONS {
        let reference = Reference::new(ctx, m, b, sites, controls, convention).unwrap();
        assert_eq!(reference.state().convention(), convention);
        let scf = reference.state().settings();
        assert_eq!((scf.max_iterations, scf.diis_space), (256, 8));
        assert_eq!(scf.convergence.to_bits(), 1e-11_f64.to_bits());
        assert_eq!(
            scf.linear_dependency_threshold.to_bits(),
            1e-10_f64.to_bits()
        );
        assert!(reference.state().initial_orbitals_hash().is_none());
        let r = reference.directional(&D).unwrap();
        assert!(r.energy_consistency_change < 1e-10);
        for h in [1e-4, 5e-5] {
            let (mp, bp) = moved(m, b, h);
            let (mm, bm) = moved(m, b, -h);
            let plus = Reference::new(ctx, &mp, &bp, sites, controls, convention).unwrap();
            let minus = Reference::new(ctx, &mm, &bm, sites, controls, convention).unwrap();
            for (spin, (p, n)) in [
                (plus.state().density_alpha(), minus.state().density_alpha()),
                (plus.state().density_beta(), minus.state().density_beta()),
            ]
            .into_iter()
            .enumerate()
            {
                near(
                    &r.relaxed.density[spin],
                    &scaled(&p.axpy(-1., n).unwrap(), 0.5 / h),
                    2e-6,
                );
                near(
                    &r.relaxed.fock[spin],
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
                "{convention:?}: {} vs {fd}",
                r.energy_derivative
            );
        }
        let g =
            qemicore_scf::model::extended::gradient::rohf(ctx, m, b, sites, controls, convention)
                .unwrap();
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
}
fn check_metric(reference: &Reference<'_>, r: &Response<'_>) {
    let s = reference.overlap();
    let ds = &r.explicit.overlap_derivative;
    for (spin, p) in [
        reference.state().density_alpha(),
        reference.state().density_beta(),
    ]
    .into_iter()
    .enumerate()
    {
        let dp = &r.relaxed.density[spin];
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
    }
    let c = reference.state().coefficients();
    let dc = &r.relaxed.coefficients;
    let norm = dc
        .transpose()
        .matmul(s)
        .unwrap()
        .matmul(c)
        .unwrap()
        .axpy(1., &c.transpose().matmul(s).unwrap().matmul(dc).unwrap())
        .unwrap()
        .axpy(1., &c.transpose().matmul(ds).unwrap().matmul(c).unwrap())
        .unwrap();
    assert!(norm.max_abs() < 2e-9);
}

#[test]
fn both_conventions_spin_density_fock_shared_pulay_and_energy_match_two_steps() {
    let ctx = Ctx::new();
    for (charge, mult) in [(0, 1), (1, 2), (-1, 2), (0, 3), (-2, 3), (-4, 1)] {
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
fn shared_pulay_cannot_be_replaced_by_effective_orbital_energies() {
    let ctx = Ctx::new();
    let (m, b, ecp) = fixture(-1, 2);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    for convention in CONVENTIONS {
        let r = Reference::new(&ctx, &m, &b, &sites, settings(), convention).unwrap();
        let c = r.state().coefficients();
        let occ = r.state().occupation();
        let mut diagonal = Matrix::square(c.cols());
        for (i, &energy) in r.state().effective_orbital_energies().iter().enumerate() {
            let occupation = f64::from(u8::from(i < occ.alpha) + u8::from(i < occ.beta));
            diagonal.set(i, i, occupation * energy);
        }
        let wrong = c.matmul(&diagonal).unwrap().matmul(&c.transpose()).unwrap();
        assert!(r.weighted_density().axpy(-1., &wrong).unwrap().max_abs() > 1e-6);
        let d = r.directional(&D).unwrap();
        check_metric(&r, &d);
    }
    assert_eq!(ctx.memory().used(), 0);
}
#[test]
fn embedded_open_shell_nah_reconverges_both_conventions_without_external_resources() {
    let ctx = Ctx::new();
    for charge in [1, -1] {
        let m = qemicore_mol::io::parse(
            "Na 0 0 0\nH 1.85 0.1 -0.05",
            qemicore_mol::io::Format::Xyz,
            charge,
            2,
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
}
#[test]
fn cartesian_and_pure_spd_shared_orbital_response_matches_reconvergence() {
    let ctx = Ctx::new();
    for pure in [false, true] {
        let (m, mut b, ecp) = fixture(-1, 2);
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
fn all_electron_and_closed_shell_limits_match_actual_native_references() {
    let ctx = Ctx::new();
    let m = qemicore_mol::io::parse(
        "Li 0 0 0\nH 1.1 0.2 -0.1",
        qemicore_mol::io::Format::Xyz,
        1,
        2,
    )
    .unwrap();
    let b = BasisSet::build("STO-3G", &m).unwrap();
    for convention in CONVENTIONS {
        let model = Reference::new(&ctx, &m, &b, &[], settings(), convention).unwrap();
        let ordinary = qemicore_scf::cphf::directional::restricted_open::molecular::Reference::new(
            &ctx, &m, &b, convention,
        )
        .unwrap();
        let a = model.directional(&D).unwrap();
        let o = ordinary.directional(&D).unwrap();
        for spin in 0..2 {
            near(&a.relaxed.density[spin], &o.relaxed.density[spin], 2e-9);
            near(&a.relaxed.fock[spin], &o.relaxed.fock[spin], 2e-9);
        }
        assert!((a.energy_derivative - o.energy_derivative).abs() < 2e-9);
    }
    let (m, b, ecp) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let rhf =
        qemicore_scf::model::response::restricted::Reference::new(&ctx, &m, &b, &sites, settings())
            .unwrap();
    let a = rhf.directional(&D).unwrap();
    for convention in CONVENTIONS {
        let model = Reference::new(&ctx, &m, &b, &sites, settings(), convention).unwrap();
        let o = model.directional(&D).unwrap();
        near(
            &a.relaxed.density,
            &o.relaxed.density[0]
                .axpy(1., &o.relaxed.density[1])
                .unwrap(),
            2e-9,
        );
        near(&a.weighted_density, &o.weighted_density, 2e-9);
        assert!((a.energy_derivative - o.energy_derivative).abs() < 2e-9);
    }
}
#[test]
fn zero_translation_scaling_and_complete_worker_bits_for_each_convention() {
    let (m, b, ecp) = fixture(-1, 2);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    for convention in CONVENTIONS {
        let mut baseline = None;
        for workers in [1, 2, 8] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| {
                    let ctx = Ctx::new();
                    let reference =
                        Reference::new(&ctx, &m, &b, &sites, settings(), convention).unwrap();
                    let r = reference.directional(&D).unwrap();
                    for d in [[[0.; 3]; 2], [[0.2, -0.3, 0.1]; 2]] {
                        let z = reference.directional(&d).unwrap();
                        assert!(z.energy_derivative.abs() < 1e-12);
                        for a in [
                            &z.relaxed.density[0],
                            &z.relaxed.density[1],
                            &z.relaxed.fock[0],
                            &z.relaxed.fock[1],
                            &z.weighted_density,
                        ] {
                            assert!(a.max_abs() < 1e-12);
                        }
                    }
                    let reversed = reference
                        .directional(&D.map(|d| d.map(|v| -0.5 * v)))
                        .unwrap();
                    for (a, b) in [
                        (&reversed.relaxed.density[0], &r.relaxed.density[0]),
                        (&reversed.relaxed.density[1], &r.relaxed.density[1]),
                        (&reversed.relaxed.fock[0], &r.relaxed.fock[0]),
                        (&reversed.relaxed.fock[1], &r.relaxed.fock[1]),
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
}

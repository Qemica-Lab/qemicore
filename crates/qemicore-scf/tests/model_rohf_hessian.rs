//! Native gradient reconvergence and invariants for the relaxed model Hessian.
use qemicore_basis::{
    BasisSet, Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_common::ctx::Ctx;
use qemicore_ints::relativistic::semilocal::{Site, analytic::extended::Envelope};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::model::{
    extended::gradient,
    response::restricted_open::{self as response, Reference, Settings, hessian},
};
use qemicore_tensor::dense::Matrix;

#[path = "model_rohf_hessian/guards.rs"]
mod guards;
#[path = "model_rohf_hessian/planning.rs"]
mod planning;

use qemicore_scf::rohf::Convention;
const CONVENTIONS: [Convention; 2] = [Convention::Roothaan, Convention::Davidson];

fn make_ref<'a>(
    ctx: &'a Ctx,
    m: &'a Molecule,
    b: &'a BasisSet,
    sites: &'a [Site<'a>],
    settings: Settings,
) -> qemicore_common::Result<Reference<'a>> {
    Reference::new(ctx, m, b, sites, settings, Convention::Roothaan)
}

const D: [[f64; 3]; 2] = [[0.2, -0.1, 0.3], [-0.3, 0.4, -0.2]];
fn fixture(charge: i32, mult: u32) -> (Molecule, BasisSet, SemilocalEcp) {
    let m = Molecule::new(
        vec![
            Atom::new("Na", Point::bohr(0.1, -0.2, 0.3)).unwrap(),
            Atom::new("H", Point::bohr(1.4, 0.3, -0.2)).unwrap(),
        ],
        charge,
        mult,
    )
    .unwrap();
    let b = BasisSet {
        name: "model Hessian fixture".into(),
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
fn seed(coordinate: usize) -> [[f64; 3]; 2] {
    let mut d = [[0.; 3]; 2];
    d[coordinate / 3][coordinate % 3] = 1.;
    d
}
fn moved(m: &Molecule, b: &BasisSet, d: &[[f64; 3]], h: f64) -> (Molecule, BasisSet) {
    let mut m = m.clone();
    for (a, d) in m.atoms.iter_mut().zip(d) {
        a.position.x += h * d[0];
        a.position.y += h * d[1];
        a.position.z += h * d[2];
    }
    let mut b = b.clone();
    for s in &mut b.shells {
        s.center = m.atoms[s.atom].position;
    }
    (m, b)
}
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a:e} != {b:e}, gate {tol:e}");
}
fn near(a: &Matrix<f64>, b: &Matrix<f64>, tol: f64) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    for (a, b) in a.as_slice().iter().zip(b.as_slice()) {
        close(*a, *b, tol);
    }
}

fn bits(h: &hessian::Hessian<'_>) -> Vec<u64> {
    let mut out: Vec<_> = h
        .matrix
        .as_slice()
        .iter()
        .chain(h.gradient.iter().flatten())
        .chain(&h.residuals)
        .map(|x| x.to_bits())
        .collect();
    out.extend(
        [
            h.asymmetry,
            h.translational_residual,
            h.energy_consistency_change,
            h.gradient_consistency_change,
            h.settings.mixed_tolerance,
        ]
        .map(f64::to_bits),
    );
    out.extend(h.iterations.iter().map(|&n| n as u64));
    for direction in &h.directional_refinement {
        out.push(direction.len() as u64);
        for site in direction {
            out.extend([site.atom, site.radial_order, site.comparison_order].map(|n| n as u64));
            changes_bits(&mut out, &site.value);
            changes_bits(&mut out, site.derivative.as_ref().unwrap());
        }
    }
    for pair in &h.refinement {
        out.extend(pair.coordinates.map(|n| n as u64));
        out.push(pair.sites.len() as u64);
        for site in &pair.sites {
            out.extend([site.atom, site.radial_order, site.comparison_order].map(|n| n as u64));
            for changes in [&site.value, &site.first[0], &site.first[1], &site.mixed] {
                changes_bits(&mut out, changes);
            }
        }
    }
    out
}
fn changes_bits(
    out: &mut Vec<u64>,
    changes: &qemicore_ints::relativistic::semilocal::analytic::Changes,
) {
    out.extend([
        changes.net.to_bits(),
        changes.term_sum.to_bits(),
        changes.terms.len() as u64,
    ]);
    for term in &changes.terms {
        out.extend([
            u64::from(term.l),
            term.term_index as u64,
            term.change.to_bits(),
        ]);
    }
}
fn check(
    ctx: &Ctx,
    m: &Molecule,
    b: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
    all_columns: bool,
) {
    for convention in CONVENTIONS {
        check_convention(ctx, m, b, sites, settings, all_columns, convention);
    }
}
#[allow(clippy::too_many_arguments)]
fn check_convention(
    ctx: &Ctx,
    m: &Molecule,
    b: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
    all_columns: bool,
    convention: Convention,
) {
    let plan =
        hessian::work_plan(ctx, m, b, sites, settings, hessian::Settings::default()).unwrap();
    let reference = Reference::new(ctx, m, b, sites, settings, convention).unwrap();
    assert_eq!(plan.reference, reference.work_plan());
    planning::same(
        plan.hessian,
        reference
            .hessian_work_plan(hessian::Settings::default())
            .unwrap(),
    );
    let hessian = reference.hessian(hessian::Settings::default()).unwrap();
    planning::same(plan.hessian, hessian.work_plan);
    assert_eq!(hessian.iterations.len(), 3 * m.len());
    assert_eq!(hessian.refinement.len(), hessian.work_plan.pairs);
    assert!(hessian.asymmetry < 2e-8, "{}", hessian.asymmetry);
    assert!(hessian.translational_residual < 2e-8);
    assert!(hessian.energy_consistency_change < 1e-9);
    assert!(hessian.gradient_consistency_change < 1e-9);
    near(&hessian.matrix, &hessian.matrix.transpose(), 0.);
    let baseline = gradient::rohf(ctx, m, b, sites, settings, convention).unwrap();
    for (a, b) in hessian
        .gradient
        .iter()
        .flatten()
        .zip(baseline.result.gradient.iter().flatten())
    {
        close(*a, *b, 2e-8);
    }
    drop(baseline);
    let directions = if all_columns {
        (0..6).map(seed).collect()
    } else {
        vec![D]
    };
    for d in directions {
        let projected: Vec<_> = (0..6)
            .map(|row| {
                d.iter()
                    .flatten()
                    .enumerate()
                    .map(|(col, v)| hessian.matrix.get(row, col) * v)
                    .sum::<f64>()
            })
            .collect();
        // Gates fixed before comparison: 2e-6 Ha/Bohr² at both steps.
        for step in [1e-4, 5e-5] {
            let (mp, bp) = moved(m, b, &d, step);
            let (mm, bm) = moved(m, b, &d, -step);
            let gp = gradient::rohf(ctx, &mp, &bp, sites, settings, convention).unwrap();
            let gm = gradient::rohf(ctx, &mm, &bm, sites, settings, convention).unwrap();
            for (got, (plus, minus)) in projected.iter().zip(
                gp.result
                    .gradient
                    .iter()
                    .flatten()
                    .zip(gm.result.gradient.iter().flatten()),
            ) {
                close(*got, (plus - minus) / (2. * step), 2e-6);
            }
        }
    }
    for (index, pair) in hessian.refinement.iter().enumerate() {
        let [a, b] = pair.coordinates;
        assert!(b <= a);
        assert_eq!(index, a * (a + 1) / 2 + b);
        for site in &pair.sites {
            assert!(site.value.net <= settings.radial.value.tolerance);
            assert!(site.mixed.net <= hessian.settings.mixed_tolerance);
            assert!(site.mixed.term_sum <= hessian.settings.mixed_tolerance);
            assert!(!site.mixed.terms.is_empty());
        }
    }
}

#[test]
fn every_cartesian_column_matches_two_step_native_gradients_for_shared_orbital_occupations() {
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
            true,
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn actual_paired_nah_matches_native_gradient_curvature() {
    let ctx = Ctx::new();
    let m = qemicore_mol::io::parse(
        "Na 0 0 0\nH 1.85 0.1 -0.05",
        qemicore_mol::io::Format::Xyz,
        0,
        1,
    )
    .unwrap();
    for (charge, mult) in [(1, 2), (-1, 2)] {
        let mut m = m.clone();
        m.charge = charge;
        m.multiplicity = mult;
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
            true,
        );
        drop(pair);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn cartesian_and_pure_spd_curvature_matches_native_gradients() {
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
            false,
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn empty_model_matches_existing_native_all_electron_hessian() {
    for convention in CONVENTIONS {
        let ctx = Ctx::new();
        let m = qemicore_mol::io::parse(
            "Li 0 0 0\nH 1.1 0.2 -0.1",
            qemicore_mol::io::Format::Xyz,
            1,
            2,
        )
        .unwrap();
        let b = BasisSet::build("STO-3G", &m).unwrap();
        let model = Reference::new(&ctx, &m, &b, &[], settings(), convention).unwrap();
        let legacy = qemicore_scf::cphf::directional::restricted_open::molecular::Reference::new(
            &ctx, &m, &b, convention,
        )
        .unwrap();
        let a = model.hessian(hessian::Settings::default()).unwrap();
        let b = legacy.hessian().unwrap();
        near(&a.matrix, &b.matrix, 2e-9);
        assert!(a.refinement.iter().all(|p| p.sites.is_empty()));
    }
}

#[test]
fn single_atom_full_shared_occupation_has_zero_nuclear_hessian() {
    for convention in CONVENTIONS {
        let ctx = Ctx::new();
        let (mut m, mut b, ecp) = fixture(0, 1);
        m.atoms.truncate(1);
        m.charge = -1;
        b.shells.truncate(1);
        let sites = [Site {
            atom: 0,
            potential: &ecp,
        }];
        let r = Reference::new(&ctx, &m, &b, &sites, settings(), convention).unwrap();
        assert_eq!(r.state().model().hamiltonian.occupation.alpha, 1);
        let h = r.hessian(hessian::Settings::default()).unwrap();
        near(&h.matrix, &Matrix::square(3), 1e-13);
        assert!(h.gradient.iter().flatten().all(|x| x.abs() < 1e-13));
    }
}

#[test]
fn rigid_rotation_translation_and_worker_bits_preserve_the_hessian() {
    for convention in CONVENTIONS {
        let (m, b, ecp) = fixture(-1, 2);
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
                    let r = Reference::new(&ctx, &m, &b, &sites, settings(), convention).unwrap();
                    let h = r.hessian(hessian::Settings::default()).unwrap();
                    let bits = bits(&h);
                    if let Some(previous) = &baseline {
                        assert_eq!(previous, &bits);
                    }
                    baseline = Some(bits);
                    // The rigid motions are compared against bits already held
                    // equal across worker counts, so one pass carries them.
                    if threads != 1 {
                        return;
                    }
                    let (mt, bt) = moved(&m, &b, &[[0.3, -0.2, 0.4]; 2], 1.);
                    let translated =
                        Reference::new(&ctx, &mt, &bt, &sites, settings(), convention).unwrap();
                    near(
                        &h.matrix,
                        &translated
                            .hessian(hessian::Settings::default())
                            .unwrap()
                            .matrix,
                        2e-9,
                    );
                    let mut mr = m.clone();
                    for atom in &mut mr.atoms {
                        atom.position =
                            Point::bohr(-atom.position.y, atom.position.x, atom.position.z);
                    }
                    let mut br = b.clone();
                    for shell in &mut br.shells {
                        shell.center = mr.atoms[shell.atom].position;
                    }
                    let rotated =
                        Reference::new(&ctx, &mr, &br, &sites, settings(), convention).unwrap();
                    let rotated = rotated.hessian(hessian::Settings::default()).unwrap();
                    let axes = [1, 0, 2];
                    let signs = [-1., 1., 1.];
                    for i in 0..6 {
                        for j in 0..6 {
                            close(
                                rotated.matrix.get(i, j),
                                signs[i % 3]
                                    * signs[j % 3]
                                    * h.matrix
                                        .get(3 * (i / 3) + axes[i % 3], 3 * (j / 3) + axes[j % 3]),
                                2e-9,
                            );
                        }
                    }
                });
        }
    }
}

#[test]
fn closed_shell_rohf_and_actual_rhf_hessians_agree_without_substitution() {
    for convention in CONVENTIONS {
        let ctx = Ctx::new();
        let (m, b, ecp) = fixture(0, 1);
        let sites = [Site {
            atom: 0,
            potential: &ecp,
        }];
        let r = Reference::new(&ctx, &m, &b, &sites, settings(), convention).unwrap();
        let u = qemicore_scf::model::response::restricted::Reference::new(
            &ctx,
            &m,
            &b,
            &sites,
            settings(),
        )
        .unwrap();
        let a = r.hessian(hessian::Settings::default()).unwrap();
        let b = u.hessian(hessian::Settings::default()).unwrap();
        near(&a.matrix, &b.matrix, 2e-9);
        for (a, b) in a.gradient.iter().flatten().zip(b.gradient.iter().flatten()) {
            close(*a, *b, 2e-9);
        }
        assert_eq!(a.refinement.len(), b.refinement.len());
        for (a, b) in a.refinement.iter().zip(&b.refinement) {
            assert_eq!(a.coordinates, b.coordinates);
            assert_eq!(a.sites.len(), b.sites.len());
            for (a, b) in a.sites.iter().zip(&b.sites) {
                assert_eq!(a.value, b.value);
                assert_eq!(a.first, b.first);
                assert_eq!(a.mixed, b.mixed);
            }
        }
    }
}

//! Native actual-functional/grid valence response, not transferability evidence.
use qemicore_basis::{BasisSet, ecp_library};
use qemicore_common::ctx::Ctx;
use qemicore_dft::{
    ecp::{
        self, Spin,
        response::{self, Reference, Settings},
    },
    functional::{
        Functional,
        b3lyp::B3lyp,
        lda::Svwn,
        mixture::Mixture,
        pbe::{Pbe, Pbe0},
    },
    grid::GridSettings,
};
use qemicore_ints::relativistic::semilocal::Site;
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

#[path = "ecp_response/cancellation.rs"]
mod cancellation;
#[path = "ecp_response/cutoff.rs"]
mod cutoff;
#[path = "ecp_response/guards.rs"]
mod guards;
#[path = "ecp_response/hessian.rs"]
mod hessian;
#[path = "ecp_response/limits.rs"]
mod limits;

const D: [[f64; 3]; 2] = [[0.13, -0.21, 0.07], [-0.1, 0.04, 0.31]];
fn settings() -> Settings {
    let mut s = Settings::default();
    s.energy.model.envelope = qemicore_scf::model::extended::Envelope {
        exponent_ratio: 65536,
        scaled_displacement: 256,
    };
    s
}
fn grid() -> GridSettings {
    GridSettings {
        radial: 24,
        angular_degree: 11,
        prune: false,
    }
}
fn molecule(charge: i32, mult: u32) -> Molecule {
    qemicore_mol::io::parse(
        "Na 0 0 0\nH 1.85 0.1 -0.05",
        qemicore_mol::io::Format::Xyz,
        charge,
        mult,
    )
    .unwrap()
}
fn functional(index: usize) -> Box<dyn Functional> {
    match index {
        0 => Box::new(Svwn),
        1 => Box::new(Pbe),
        2 => Box::new(Pbe0),
        3 => Box::new(B3lyp),
        _ => Box::new(
            Mixture::new(
                "same-label",
                0.23,
                &[
                    (if index == 4 { 0.37 } else { 0.73 }, "slater"),
                    (0.4, "pbe-c"),
                ],
            )
            .unwrap(),
        ),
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
fn delta(a: &Matrix<f64>, b: &Matrix<f64>, h: f64) -> Matrix<f64> {
    let d = a.axpy(-1., b).unwrap();
    d.axpy(0.5 / h - 1., &d).unwrap()
}
fn near(a: &Matrix<f64>, b: &Matrix<f64>, t: f64) {
    let e = a.axpy(-1., b).unwrap().max_abs();
    assert!(e < t, "matrix error {e:e}, gate {t:e}");
}

/// Returns the reference total energy it converged.
fn check(
    ctx: &Ctx,
    m: &Molecule,
    b: &BasisSet,
    sites: &[Site<'_>],
    spin: Spin,
    index: usize,
) -> f64 {
    let r = Reference::new(
        ctx,
        m,
        b,
        sites,
        settings(),
        spin,
        functional(index),
        grid(),
    )
    .unwrap();
    let response = r.directional(&D).unwrap();
    assert!(response.energy_consistency_change < 1e-8);
    assert!(response.relaxed.residual <= qemicore_scf::cpks::TOLERANCE);
    assert_eq!(
        r.state().contribution().name,
        r.integrator().integrator().name()
    );
    // Independent ordinary native analytic-gradient route uses only first XC
    // derivatives, never this adapter's geometry potential response/kernel.
    let old = ecp::gradient::run(
        ctx,
        m,
        b,
        sites,
        settings(),
        spin,
        functional(index),
        grid(),
    )
    .unwrap();
    assert!((old.state.reference.energy_total() - r.state().energy_total()).abs() < 2e-9);
    let gradient = old
        .state
        .gradient
        .iter()
        .zip(D)
        .flat_map(|(g, d)| g.iter().zip(d).map(|(g, d)| g * d))
        .sum::<f64>();
    assert!((gradient - response.energy_derivative).abs() < 2e-8);
    // SVWN coarse probes cross a density cutoff: the separate cutoff regression
    // retains that case. Compare local derivatives at two smaller steps without
    // changing any energy, density, Fock or multiplier tolerance.
    let steps = if index == 0 {
        [1e-5, 5e-6]
    } else {
        [1e-4, 5e-5]
    };
    for h in steps {
        let (mp, bp) = moved(m, b, h);
        let (mm, bm) = moved(m, b, -h);
        let plus = Reference::new(
            ctx,
            &mp,
            &bp,
            sites,
            settings(),
            spin,
            functional(index),
            grid(),
        )
        .unwrap();
        let minus = Reference::new(
            ctx,
            &mm,
            &bm,
            sites,
            settings(),
            spin,
            functional(index),
            grid(),
        )
        .unwrap();
        let de = (plus.state().energy_total() - minus.state().energy_total()) / (2. * h);
        assert!(
            (de - response.energy_derivative).abs() < 3e-7,
            "functional {index}: energy error {}",
            de - response.energy_derivative
        );
        for (s, (p, n)) in [
            (plus.state().alpha(), minus.state().alpha()),
            (plus.state().beta(), minus.state().beta()),
        ]
        .into_iter()
        .enumerate()
        {
            near(
                &response.relaxed.spin[s].density,
                &delta(&p.density, &n.density, h),
                4e-6,
            );
            near(
                &response.relaxed.spin[s].fock,
                &delta(plus.fock()[s], minus.fock()[s], h),
                4e-6,
            );
        }
        near(
            &response.weighted_density,
            &delta(plus.weighted_density(), minus.weighted_density(), h),
            5e-6,
        );
    }
    r.state().energy_total()
}

#[test]
fn paired_rks_lda_gga_hybrids_match_native_reconvergence_and_gradient() {
    let ctx = Ctx::new();
    let m = molecule(0, 1);
    let pair = ecp_library::build(&ctx, "LANL2DZ+6-31G", &m).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    for index in 0..4 {
        check(&ctx, &m, pair.basis(), &sites, Spin::Restricted, index);
    }
    drop(pair);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn paired_uks_open_and_empty_beta_match_native_reconvergence() {
    let ctx = Ctx::new();
    for charge in [-1, 1] {
        let m = molecule(charge, 2);
        let pair = ecp_library::build(&ctx, "LANL2DZ+6-31G", &m).unwrap();
        let sites: Vec<_> = pair
            .potentials()
            .iter()
            .enumerate()
            .map(|(atom, potential)| Site { atom, potential })
            .collect();
        check(&ctx, &m, pair.basis(), &sites, Spin::Unrestricted, 2);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn custom_same_label_compositions_remain_distinct_and_reconverge() {
    let ctx = Ctx::new();
    let m = molecule(0, 1);
    let pair = ecp_library::build(&ctx, "LANL2DZ+6-31G", &m).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    let mut energies = Vec::new();
    for index in [4, 5] {
        energies.push(check(
            &ctx,
            &m,
            pair.basis(),
            &sites,
            Spin::Restricted,
            index,
        ));
    }
    assert!((energies[0] - energies[1]).abs() > 1e-3);
}

#[test]
fn all_electron_limit_uses_the_same_native_functional_and_grid() {
    let ctx = Ctx::new();
    let m = qemicore_mol::io::parse(
        "He 0 0 0\nH 0.8 0.1 -0.05",
        qemicore_mol::io::Format::Xyz,
        1,
        1,
    )
    .unwrap();
    let b = BasisSet::build("STO-3G", &m).unwrap();
    check(&ctx, &m, &b, &[], Spin::Restricted, 2);
    let r = Reference::new(
        &ctx,
        &m,
        &b,
        &[],
        settings(),
        Spin::Restricted,
        functional(2),
        grid(),
    )
    .unwrap();
    let ordinary = qemicore_dft::molecular::Reference::new(
        &ctx,
        &m,
        &b,
        functional(2),
        qemicore_dft::grid::MolecularGrid::build(&ctx, &m, grid()).unwrap(),
        qemicore_dft::molecular::Spin::Restricted,
    )
    .unwrap();
    let a = r.directional(&D).unwrap();
    let b = ordinary.directional(&D).unwrap();
    assert!((r.state().energy_total() - ordinary.state().energy_total()).abs() < 2e-9);
    near(&a.relaxed.spin[0].density, &b.relaxed.spin[0].density, 2e-8);
    assert!((a.energy_derivative - b.energy_derivative).abs() < 2e-9);
}

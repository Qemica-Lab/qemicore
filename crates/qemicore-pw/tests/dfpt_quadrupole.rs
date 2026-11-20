//! Dynamical quadrupoles from finite-`q` charge responses under
//! short-circuit conditions: the site symmetry of silicon, the Born charges
//! of the odd part against the zone-centre driver, and the literature value.
//!
//! Cutoffs and k meshes are far below convergence so that the tests stay
//! fast in debug; the literature comparison names its own settings.

#![allow(
    clippy::float_cmp,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

mod common;

use qemicore_common::{ctx::Ctx, units::Energy};
use qemicore_dft::functional::{Functional, lda::Svwn, pbe::Pbe};
use qemicore_pbc::kpoints::Centering;
use qemicore_pw::{
    dfpt::{self, Request, quadrupole},
    scf::{self, Ground, Settings},
    system::System,
};

fn tight(cutoff: f64, divisions: [u32; 3]) -> Settings {
    let mut settings = Settings::new(Energy::hartree(cutoff), divisions);
    settings.allow_low_cutoff = true;
    settings.extra_bands = 2;
    settings.energy_tolerance = 1e-11;
    settings.density_tolerance = 1e-9;
    settings.davidson.tolerance = 1e-10;
    settings.max_iterations = 80;
    settings.kmesh.centering = Centering::Gamma;
    settings
}

/// Diamond-structure pair at `∓(1/8, 1/8, 1/8)`: atom 1 sits `a/4 (1,1,1)`
/// from atom 0.
fn pair(
    ctx: &Ctx,
    a: f64,
    z: [u32; 2],
    cutoff: f64,
    divisions: [u32; 3],
    functional: &dyn Functional,
) -> Ground {
    let crystal = common::crystal(
        ctx,
        common::fcc(a),
        &[(z[0], [-0.125; 3]), (z[1], [0.125; 3])],
    );
    let ground = scf::run(ctx, &crystal, functional, &tight(cutoff, divisions)).unwrap();
    assert!(ground.converged, "history {:?}", ground.history.last());
    ground
}

/// The pair of [`pair`] at explicit k points.
fn pair_at(
    ctx: &Ctx,
    a: f64,
    z: [u32; 2],
    cutoff: f64,
    points: &[([f64; 3], f64)],
    functional: &dyn Functional,
) -> Ground {
    let crystal = common::crystal(
        ctx,
        common::fcc(a),
        &[(z[0], [-0.125; 3]), (z[1], [0.125; 3])],
    );
    let settings = tight(cutoff, [1, 1, 1]);
    let system = System::new(ctx, &crystal, settings.cutoff, None).unwrap();
    let ground = scf::run_with(ctx, system, points, functional, &settings).unwrap();
    assert!(ground.converged, "history {:?}", ground.history.last());
    ground
}

#[test]
fn silicon_quadrupoles_obey_the_site_symmetry_and_the_odd_part_gives_the_born_charges() {
    let ctx = Ctx::new();
    // The one k point L, (1/2, 1/2, 1/2), which time reversal maps onto
    // itself; the atoms at ∓(1/8, 1/8, 1/8) are exchanged by inversion
    // through the origin, which maps the grid and L onto themselves.
    let ground = pair_at(&ctx, 10.26, [14, 14], 3.0, &[([0.5; 3], 1.0)], &Pbe);
    let start = std::time::Instant::now();
    let report = quadrupole::run(
        &ctx,
        &ground,
        &Pbe,
        &quadrupole::Request {
            components: vec![(1, 0), (2, 2)],
            displacements: vec![(0, 2), (1, 2)],
        },
        &quadrupole::Settings::default(),
    )
    .unwrap();
    println!(
        "quadrupoles {:?}, {} wave vectors, gap {:.4} Ha, state residual {:.1e}",
        start.elapsed(),
        report.wave_vectors.len(),
        report.gap,
        report.state_residual
    );
    for c in &report.components {
        println!("{c:?}");
    }
    assert_eq!(report.wave_vectors.len(), 6);
    assert!(report.tensors.is_none());
    let find = |atom: usize, gamma: usize, delta: usize| {
        report
            .components
            .iter()
            .find(|c| c.atom == atom && c.gamma == gamma && c.delta == delta)
            .unwrap()
    };
    // Inversion exchanges the atoms and reverses the quadrupoles. (The full
    // T_d pattern, Q^zz_z = 0, needs a k set with the cubic operations; L
    // keeps the threefold axis and inversion only.)
    let (q0, q1) = (find(0, 0, 1), find(1, 0, 1));
    assert!(q0.value.abs() > 1.0);
    assert!((q0.value + q1.value).abs() < 1e-6 * q0.value.abs());
    let (d0, d1) = (find(0, 2, 2), find(1, 2, 2));
    assert!((d0.value + d1.value).abs() < 1e-6 * q0.value.abs());
    // The extrapolation's change is reported and small beside the value.
    let error = q0.step_error.unwrap();
    assert!(error > 0.0 && error < 0.1 * q0.value.abs());
    // The odd part: the Born charges of the zone-centre driver.
    let gamma = dfpt::run(
        &ctx,
        &ground,
        &Pbe,
        &Request {
            electric_field: true,
            ..Request::default()
        },
        &dfpt::Settings::default(),
    )
    .unwrap()
    .dielectric
    .unwrap();
    for c in &report.born_charges {
        let expected = gamma.born_charges[c.atom][c.gamma][c.axis];
        println!("{c:?} against {expected}");
        assert!(
            (c.value - expected).abs() < 0.02 * expected.abs().max(0.1),
            "{c:?} against {expected}"
        );
    }
}

#[test]
fn malformed_quadrupole_requests_are_refused() {
    let ctx = Ctx::new();
    let ground = pair_at(&ctx, 10.26, [14, 14], 2.0, &[([0.5; 3], 1.0)], &Pbe);
    let good = quadrupole::Request {
        components: vec![(0, 1)],
        displacements: vec![(0, 2)],
    };
    let settings = quadrupole::Settings::default();
    for request in [
        quadrupole::Request {
            components: vec![],
            ..good.clone()
        },
        quadrupole::Request {
            components: vec![(0, 3)],
            ..good.clone()
        },
        quadrupole::Request {
            displacements: vec![(2, 0)],
            ..good.clone()
        },
    ] {
        assert!(quadrupole::run(&ctx, &ground, &Pbe, &request, &settings).is_err());
    }
    for step in [0.0, -0.01, f64::NAN] {
        let bad = quadrupole::Settings { step, ..settings };
        assert!(quadrupole::run(&ctx, &ground, &Pbe, &good, &bad).is_err());
    }
    assert_eq!(quadrupole::Request::all(2).components.len(), 6);
    assert_eq!(quadrupole::Request::all(2).displacements.len(), 6);
}

/// Silicon's one quadrupole constant against Royo and Stengel (2019), who
/// report Q = 13.368 e·Bohr at LDA (Troullier–Martins, a₀ = 10.102 Bohr,
/// 20 Ha, 12³ k points). Here: SVWN with the PseudoDojo potential at their
/// lattice constant, 10 Ha and a Γ-centred 12³ mesh; recorded 13.44 ± 0.19
/// (step-error estimate) with ε∞ = 13.34 in about half an hour in release.
/// `QF=pbe`, `QC`, `QK` and `QA` override functional, cutoff, mesh and
/// lattice constant for the convergence ladder of the method card, which
/// does not assert.
#[test]
#[ignore = "half an hour in release; the literature comparison"]
fn silicon_quadrupole_matches_the_literature_at_lda() {
    let ctx = Ctx::new();
    let read = |name: &str| std::env::var(name).ok().and_then(|s| s.parse::<f64>().ok());
    let overridden = ["QF", "QC", "QK", "QA"]
        .iter()
        .any(|v| std::env::var(v).is_ok());
    let cutoff = read("QC").unwrap_or(10.0);
    let n: u32 = std::env::var("QK")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(12);
    let lda = !std::env::var("QF").is_ok_and(|s| s == "pbe");
    let a = read("QA").unwrap_or(10.102);
    let functional: &dyn Functional = if lda { &Svwn } else { &Pbe };
    let ground = pair(&ctx, a, [14, 14], cutoff, [n; 3], functional);
    let start = std::time::Instant::now();
    let report = quadrupole::run(
        &ctx,
        &ground,
        functional,
        &quadrupole::Request {
            components: vec![(0, 1)],
            displacements: vec![(0, 2)],
        },
        &quadrupole::Settings::default(),
    )
    .unwrap();
    let field = dfpt::run(
        &ctx,
        &ground,
        functional,
        &Request {
            electric_field: true,
            ..Request::default()
        },
        &dfpt::Settings::default(),
    )
    .unwrap()
    .dielectric
    .unwrap();
    let q = &report.components[0];
    println!(
        "lda={lda} cutoff={cutoff} mesh={n} a={a}: Q^xy_z = {:.4} +- {:.4} e Bohr, eps {:.4}, Z*_xx {:.4} ({:?})",
        q.value,
        q.step_error.unwrap_or(0.0),
        field.epsilon[0][0],
        field.born_charges[0][0][0],
        start.elapsed()
    );
    if !overridden {
        // Atom 0 sits a/4 (1,1,1) below atom 1: their κ = 1, positive.
        assert!((q.value - 13.368).abs() < 0.03 * 13.368, "{q:?}");
    }
}

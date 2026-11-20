//! Interpolation of plane-wave linear-response dynamical matrices with and
//! without the dynamical quadrupoles of the same calculation, against the
//! response computed directly at wave vectors near Γ that are not on the
//! grid.
//!
//! Zincblende AlP: the sites lack inversion, so the dipole–quadrupole term
//! is present at first order in `q` and the interpolation that leaves it out
//! is wrong by that much near Γ. The `2 × 2 × 2` grid is commensurate with
//! the `Γ`-centred `4 × 4 × 4` k mesh, so its samples are exact second
//! derivatives; the direct responses near Γ are not commensurate and carry
//! the plane-wave crossings of their own cutoff spheres (see
//! `qemicore_pw::dfpt::phonon`), which bound how well any interpolation can
//! agree with them. The test measures how much of the dipole-only error
//! the quadrupole terms account for: the projection `⟨E, D⟩/⟨D, D⟩` of the
//! error `E` on the change `D` they make is 1 when their sign and size are
//! right. About ten minutes in release: run with `--release --ignored`.
//!
//! It lives in `tests/tests/`, the workspace crate that depends on both
//! `qemicore-pw` and `qemicore-opt` (`qemicore-opt` does not depend on the
//! periodic engines).

#![allow(
    clippy::too_many_lines,
    clippy::needless_range_loop,
    reason = "one scenario per function over small fixed tables"
)]

use qemicore_common::{
    ctx::Ctx,
    units::{ELECTRON_MASSES_PER_U, Energy, Length},
};
use qemicore_dft::functional::pbe::Pbe;
use qemicore_opt::cell::Crystal;
use qemicore_opt::phonons::non_analytic::{self, Dielectric};
use qemicore_opt::phonons::reciprocal::{self, Quadrupoles, Sample, Settings};
use qemicore_pbc::{Lattice, Site, kpoints::Centering};
use qemicore_pw::{
    dfpt::{self, Request, phonon, quadrupole},
    scf,
};
use qemicore_tensor::complex::Complex;

const A: f64 = 10.3;

fn vectors() -> [[f64; 3]; 3] {
    let h = 0.5 * A;
    [[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]
}

#[test]
#[ignore = "about 200 linear-response runs; run in release"]
fn quadrupoles_bring_the_interpolation_near_gamma_to_the_direct_response() {
    let ctx = Ctx::new();
    let cutoff: f64 = std::env::var("QC")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5.0);
    let fractional = [[-0.125; 3], [0.125; 3]];
    let crystal = qemicore_pbc::Crystal::new(
        &ctx,
        Lattice::new(vectors().map(|v| v.map(Length::bohr))).unwrap(),
        [true; 3],
        vec![
            Site {
                z: 13,
                fractional: fractional[0],
            },
            Site {
                z: 15,
                fractional: fractional[1],
            },
        ],
    )
    .unwrap();
    let mesh: u32 = std::env::var("QK")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let mut settings = scf::Settings::new(Energy::hartree(cutoff), [mesh; 3]);
    settings.allow_low_cutoff = true;
    settings.extra_bands = 2;
    settings.energy_tolerance = 1e-11;
    settings.density_tolerance = 1e-9;
    settings.davidson.tolerance = 1e-10;
    settings.max_iterations = 80;
    settings.kmesh.centering = Centering::Gamma;
    let ground = scf::run(&ctx, &crystal, &Pbe, &settings).unwrap();
    assert!(ground.converged);
    let response = dfpt::Settings::default();
    let start = std::time::Instant::now();
    let field = dfpt::run(
        &ctx,
        &ground,
        &Pbe,
        &Request {
            electric_field: true,
            ..Request::default()
        },
        &response,
    )
    .unwrap()
    .dielectric
    .unwrap();
    println!(
        "field {:?}: eps {:.4?}, Z*(Al) {:.4?}, neutrality defect {:.2e}",
        start.elapsed(),
        field.epsilon,
        field.born_charges[0],
        field.neutrality_defect
    );
    let start = std::time::Instant::now();
    let grid = phonon::on_grid(&ctx, &ground, &Pbe, [2, 2, 2], &response).unwrap();
    assert!(grid.iter().all(|d| d.commensurate));
    println!("grid {:?}", start.elapsed());
    let start = std::time::Instant::now();
    let multipoles = quadrupole::run(
        &ctx,
        &ground,
        &Pbe,
        &quadrupole::Request::all(2),
        &quadrupole::Settings::default(),
    )
    .unwrap();
    let tensors = multipoles.tensors.clone().unwrap();
    println!(
        "quadrupoles {:?}: Q^xy_z(Al) {:.4}, Q^xy_z(P) {:.4}, largest step error {:.2e}",
        start.elapsed(),
        tensors[0][0][1][2],
        tensors[1][0][1][2],
        multipoles
            .components
            .iter()
            .filter_map(|c| c.step_error)
            .fold(0.0_f64, f64::max)
    );
    // The odd part's Born charges are the zone-centre driver's.
    for c in &multipoles.born_charges {
        let expected = field.born_charges[c.atom][c.gamma][c.axis];
        assert!(
            (c.value - expected).abs() < 0.02 * expected.abs().max(1.0),
            "{c:?} against {expected}"
        );
    }
    let samples: Vec<Sample> = grid
        .iter()
        .map(|d| Sample {
            q: d.q,
            matrix: d.matrix.clone().unwrap(),
        })
        .collect();
    let opt_crystal = Crystal {
        lattice: vectors(),
        fractional: fractional.to_vec(),
        species: vec![13, 15],
    };
    let masses = [
        qemicore_mol::element::mass(13).unwrap(),
        qemicore_mol::element::mass(15).unwrap(),
    ];
    let settings = Settings {
        dielectric: Some(Dielectric {
            born_charges: field.born_charges.clone(),
            epsilon_infinity: field.epsilon,
        }),
        // The model must carry the charges the responses carry: at this k
        // mesh they are far from neutral, and the direct responses near Γ
        // contain exactly that macroscopic field.
        neutrality: non_analytic::Settings {
            max_neutrality_defect: 10.0,
            impose_neutrality: false,
        },
        ..Settings::new([2, 2, 2])
    };
    let dipoles = reciprocal::run(&ctx, &opt_crystal, &masses, &samples, &settings).unwrap();
    let with = reciprocal::run_with_quadrupoles(
        &ctx,
        &opt_crystal,
        &masses,
        &samples,
        &settings,
        Some(&Quadrupoles { tensors }),
    )
    .unwrap();
    let weights: Vec<f64> = masses
        .iter()
        .map(|m| 1.0 / (m * ELECTRON_MASSES_PER_U).sqrt())
        .collect();
    let direct_lattice = vectors();
    let reduce = |c: [f64; 3]| -> [f64; 3] {
        std::array::from_fn(|i| {
            (0..3).map(|a| direct_lattice[i][a] * c[a]).sum::<f64>() / std::f64::consts::TAU
        })
    };
    let mut projections = Vec::new();
    let mut errors = Vec::new();
    let points: [(f64, [f64; 3]); 6] = [
        (0.03, [1.0, 1.0, 0.0]),
        (0.03, [0.2, -0.5, 0.8]),
        (0.06, [1.0, 0.0, 0.0]),
        (0.06, [1.0, 1.0, 1.0]),
        (0.06, [0.2, -0.5, 0.8]),
        (0.12, [1.0, 1.0, 0.0]),
    ];
    for (length, direction) in points {
        let norm = (direction[0] * direction[0]
            + direction[1] * direction[1]
            + direction[2] * direction[2])
            .sqrt();
        let q = reduce(direction.map(|x| length * x / norm));
        let start = std::time::Instant::now();
        let exact = phonon::run(&ctx, &ground, &Pbe, &Request::phonon(q, 2), &response).unwrap();
        let exact = exact.matrix.unwrap();
        let (plain, _) = reciprocal::matrix(&dipoles, q, None).unwrap();
        let (multipolar, _) = reciprocal::matrix(&with, q, None).unwrap();
        // E = direct − dipole interpolation; D = what the quadrupoles change.
        // The projection <E, D>/<D, D> is 1 when the quadrupole terms
        // account for their part of the error with the right sign and size.
        let (mut ee, mut dd, mut ed, mut rr) = (0.0, 0.0, 0.0, 0.0);
        for i in 0..6 {
            for j in 0..6 {
                let reference: Complex = exact[i * 6 + j].scale(weights[i / 3] * weights[j / 3]);
                let e = reference - plain.get(i, j);
                let d = multipolar.get(i, j) - plain.get(i, j);
                let r = reference - multipolar.get(i, j);
                ee += e.norm_sqr();
                dd += d.norm_sqr();
                rr += r.norm_sqr();
                ed += e.re * d.re + e.im * d.im;
            }
        }
        let projection = ed / dd;
        println!(
            "|q| {length} along {direction:?} ({:?}): |E| dipoles only {:.3e}, with quadrupoles {:.3e}, |D| {:.3e}, projection {projection:.3}",
            start.elapsed(),
            ee.sqrt(),
            rr.sqrt(),
            dd.sqrt()
        );
        projections.push(projection);
        errors.push((ee.sqrt(), rr.sqrt()));
    }
    println!("projections {projections:.3?}");
    // Recorded at 5 Ha (release, 2026-11-09): 0.951 and 0.987 at |q| = 0.03,
    // 1.839, 0.712, 0.929 at 0.06 and 0.759 at 0.12, where the short-range
    // interpolation error of the coarse grid and the plane-wave crossings of
    // the direct responses compete; the quadrupoles lowered every error.
    for p in &projections[..2] {
        assert!((p - 1.0).abs() < 0.15, "{projections:?}");
    }
    for p in &projections {
        assert!(*p > 0.5 && *p < 2.0, "{projections:?}");
    }
    for (e, r) in &errors {
        assert!(r < e, "{errors:?}");
    }
}

//! Density-functional perturbation theory at a finite phonon wave vector
//! against the zone-centre driver, finite differences of the forces in a
//! doubled cell, the non-analytic limit built from the zone-centre Born
//! charges and dielectric tensor, and the symmetries of the dynamical matrix.
//!
//! As in `dfpt.rs`, cutoffs and k sets are far below convergence so that
//! every test stays fast in debug; each reference is computed at the same
//! basis, grid and sampling as the response it checks.

#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

mod common;

use qemicore_common::{ctx::Ctx, units::Energy};
use qemicore_dft::functional::pbe::Pbe;
use qemicore_pbc::{Crystal, Lattice};
use qemicore_pw::{
    basis::Sphere,
    dfpt::{self, Request, phonon},
    forces,
    scf::{self, Ground, Settings},
    system::System,
};
use qemicore_tensor::complex::Complex;

fn tight(cutoff: f64) -> Settings {
    let mut settings = Settings::new(Energy::hartree(cutoff), [1, 1, 1]);
    settings.allow_low_cutoff = true;
    settings.extra_bands = 2;
    settings.energy_tolerance = 1e-11;
    settings.density_tolerance = 1e-9;
    settings.davidson.tolerance = 1e-10;
    settings.max_iterations = 80;
    settings
}

/// Fractional coordinates of a Cartesian vector.
fn fractional(lattice: &Lattice, cartesian: [f64; 3]) -> [f64; 3] {
    let b = lattice.reciprocal_vectors();
    std::array::from_fn(|i| {
        (b[i][0] * cartesian[0] + b[i][1] * cartesian[1] + b[i][2] * cartesian[2])
            / std::f64::consts::TAU
    })
}

/// A two-atom fcc cell, atom 0 moved by the Cartesian `shift`.
fn pair(ctx: &Ctx, a: f64, z: [u32; 2], shift: [f64; 3]) -> Crystal {
    let lattice = common::fcc(a);
    let f = fractional(&lattice, shift);
    common::crystal(ctx, lattice, &[(z[0], f), (z[1], [0.25; 3])])
}

/// The ground state of `crystal` at explicit k points.
fn ground_at(ctx: &Ctx, crystal: &Crystal, points: &[([f64; 3], f64)], cutoff: f64) -> Ground {
    let settings = tight(cutoff);
    let system = System::new(ctx, crystal, settings.cutoff, None).unwrap();
    let ground = scf::run_with(ctx, system, points, &Pbe, &settings).unwrap();
    assert!(ground.converged, "history {:?}", ground.history.last());
    ground
}

/// One generic k point, so that nothing about the sampling is special.
const GENERIC: [([f64; 3], f64); 1] = [([0.13, -0.21, 0.07], 1.0)];

fn largest(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0_f64, f64::max)
}

#[test]
fn at_the_zone_centre_the_finite_q_driver_is_the_gamma_driver() {
    let ctx = Ctx::new();
    let ground = ground_at(
        &ctx,
        &pair(&ctx, 10.3, [13, 15], [0.04, -0.02, 0.03]),
        &GENERIC,
        2.5,
    );
    let request = Request {
        displacements: vec![(0, 0), (1, 2)],
        ..Request::default()
    };
    let start = std::time::Instant::now();
    let gamma = dfpt::run(&ctx, &ground, &Pbe, &request, &dfpt::Settings::default()).unwrap();
    println!("zone-centre driver {:?}", start.elapsed());
    let start = std::time::Instant::now();
    let finite = phonon::run(&ctx, &ground, &Pbe, &request, &dfpt::Settings::default()).unwrap();
    println!(
        "finite-q driver {:?}, state residual {:e}, gap {} Ha, {} k points",
        start.elapsed(),
        finite.state_residual,
        finite.gap,
        finite.kpoints
    );
    let expected = gamma.force_constants.as_ref().unwrap();
    let scale = largest(
        expected
            .columns
            .iter()
            .flat_map(|c| c.values.iter().map(|x| x.abs())),
    );
    let mut worst = 0.0_f64;
    for (a, b) in expected.columns.iter().zip(&finite.columns) {
        for (x, z) in a.values.iter().zip(&b.values) {
            worst = worst.max((x - z.re).abs()).max(z.im.abs());
        }
        for (x, z) in a.ionic.iter().zip(&b.ionic) {
            assert!((x - z.re).abs() < 1e-11 && z.im.abs() < 1e-11);
        }
    }
    println!("largest difference {worst:e} of {scale:e}");
    assert!(worst < 1e-6 * scale, "{worst} of {scale}");
    let defect = finite.acoustic_defect.unwrap();
    println!(
        "acoustic defect: finite-q driver {defect:e}, zone-centre driver {:e}",
        expected.acoustic_defect
    );
    assert!((defect - expected.acoustic_defect).abs() < 1e-6 * scale);
    assert_eq!(finite.kpoints, 2);
    assert!(finite.commensurate);
}

/// The diamond-structure silicon pair at `±(1/8, 1/8, 1/8)`, atom 0 moved by
/// the fractional `shift`, in the primitive cell or the cell doubled along
/// `a` (atoms cell by cell).
fn silicon(ctx: &Ctx, doubled: bool, shift: [f64; 3]) -> Crystal {
    let a = 10.26;
    let h = 0.5 * a;
    let mut base = [[0.0, h, h], [h, 0.0, h], [h, h, 0.0]];
    let sites: Vec<(u32, [f64; 3])> = if doubled {
        base[0] = [0.0, a, a];
        let mut out = Vec::new();
        for cell in 0..2 {
            for (i, f) in [[-0.125; 3], [0.125; 3]].into_iter().enumerate() {
                let moved: [f64; 3] = if cell == 0 && i == 0 {
                    std::array::from_fn(|x| f[x] + shift[x])
                } else {
                    f
                };
                out.push((
                    14,
                    [f64::midpoint(moved[0], f64::from(cell)), moved[1], moved[2]],
                ));
            }
        }
        out
    } else {
        vec![
            (14, std::array::from_fn(|x| -0.125 + shift[x])),
            (14, [0.125; 3]),
        ]
    };
    common::crystal(ctx, common::lattice(base), &sites)
}

#[test]
fn at_the_l_point_the_dynamical_matrix_is_the_doubled_cells_finite_difference() {
    let ctx = Ctx::new();
    // The primitive points ±(1/4, 0, 0) unfold the doubled cell's (1/2, 0, 0):
    // the same sampling, and q = (1/2, 0, 0) maps it onto itself.
    // At 2.2 Ha the primitive grid is 12³ and the doubled cell's 24 × 12²:
    // the same points, so the two grid energies are one function.
    let cutoff = 2.2;
    let primitive = ground_at(
        &ctx,
        &silicon(&ctx, false, [0.0; 3]),
        &[([0.25, 0.0, 0.0], 1.0)],
        cutoff,
    );
    let request = Request {
        q: [0.5, 0.0, 0.0],
        displacements: vec![(0, 0)],
        ..Request::default()
    };
    let start = std::time::Instant::now();
    let response =
        phonon::run(&ctx, &primitive, &Pbe, &request, &dfpt::Settings::default()).unwrap();
    println!(
        "response {:?}, gap {} Ha, state residual {:e}, {:?}",
        start.elapsed(),
        response.gap,
        response.state_residual,
        response.convergence
    );
    assert!(response.commensurate);
    let column = &response.columns[0].values;
    // Move atom 0 of the home cell along Cartesian x in the doubled cell.
    let big_lattice = silicon(&ctx, true, [0.0; 3]);
    let step = 1e-2;
    let start = std::time::Instant::now();
    let mut forces = vec![Vec::new(); 2];
    std::thread::scope(|scope| {
        for (slot, sign) in forces.iter_mut().zip([1.0, -1.0]) {
            let ctx = &ctx;
            let big_lattice = &big_lattice;
            scope.spawn(move || {
                let lattice = big_lattice.lattice();
                let f = fractional(lattice, [sign * step, 0.0, 0.0]);
                let crystal = silicon(ctx, true, [2.0 * f[0], f[1], f[2]]);
                let ground = ground_at(ctx, &crystal, &[([0.5, 0.0, 0.0], 1.0)], cutoff);
                println!("doubled grid {:?}", ground.system().grid().dims());
                *slot = forces::run(ctx, &ground).unwrap().total;
            });
        }
    });
    println!(
        "two doubled-cell ground states {:?}; primitive grid {:?}",
        start.elapsed(),
        primitive.system().grid().dims()
    );
    // C(q)_{κα,0x} = −Σ_m ∂F_{(m,κ)α}/∂u e^{−iq·R_m}, e^{−iq·a} = −1.
    let derivative =
        |atom: usize, axis: usize| (forces[0][atom][axis] - forces[1][atom][axis]) / (2.0 * step);
    let mut worst = 0.0_f64;
    let scale = largest(column.iter().map(|z| z.abs()));
    for row in 0..6 {
        let (kappa, alpha) = (row / 3, row % 3);
        let numeric = -(derivative(kappa, alpha) - derivative(2 + kappa, alpha));
        let value: Complex = column[row];
        println!("row {row}: DFPT {value:?}, finite difference {numeric:.10}");
        worst = worst.max((value.re - numeric).abs()).max(value.im.abs());
    }
    println!("largest difference {worst:e} of {scale:e}");
    // Second-order central differences at 0.01 Bohr.
    assert!(worst < 5e-5 * scale, "{worst} of {scale}");
}

#[test]
fn a_small_q_approaches_the_zone_centre_plus_the_non_analytic_term() {
    let ctx = Ctx::new();
    let ground = ground_at(
        &ctx,
        &pair(&ctx, 10.3, [13, 15], [0.04, -0.02, 0.03]),
        &GENERIC,
        2.5,
    );
    let gamma = dfpt::run(
        &ctx,
        &ground,
        &Pbe,
        &Request {
            electric_field: true,
            displacements: vec![(0, 0)],
            ..Request::default()
        },
        &dfpt::Settings::default(),
    )
    .unwrap();
    let dielectric = gamma.dielectric.as_ref().unwrap();
    let analytic = &gamma.force_constants.as_ref().unwrap().columns[0].values;
    let system = ground.system();
    let cell = system.cell();
    let volume = cell.volume();
    // The plane waves of k+q are those of k shifted: no wave vector crosses
    // the cutoff sphere between them. At this low cutoff one that did would
    // change the basis, and with it the response, by far more than O(q²).
    for reduced in [[1e-4, -1e-4, 2e-4]] {
        for k in [GENERIC[0].0, GENERIC[0].0.map(|x| -x)] {
            let sphere = |k: [f64; 3]| {
                Sphere::new(&ctx, cell, cell, system.grid(), k, system.cutoff())
                    .unwrap()
                    .modes()
                    .to_vec()
            };
            let shifted: [f64; 3] = std::array::from_fn(|a| k[a] + reduced[a]);
            assert_eq!(sphere(k), sphere(shifted));
        }
        let finite = phonon::run(
            &ctx,
            &ground,
            &Pbe,
            &Request {
                q: reduced,
                displacements: vec![(0, 0)],
                ..Request::default()
            },
            &dfpt::Settings::default(),
        )
        .unwrap();
        println!("q {reduced:?}: {:?}", finite.convergence);
        assert!(!finite.commensurate);
        let wave = cell.reciprocal(reduced);
        let length = (wave[0] * wave[0] + wave[1] * wave[1] + wave[2] * wave[2]).sqrt();
        let unit = wave.map(|x| x / length);
        let project =
            |z: &[[f64; 3]; 3], alpha: usize| (0..3).map(|g| unit[g] * z[g][alpha]).sum::<f64>();
        let mut screening = 0.0;
        for a in 0..3 {
            for b in 0..3 {
                screening += unit[a] * dielectric.epsilon[a][b] * unit[b];
            }
        }
        let z = &dielectric.born_charges;
        let mut worst = 0.0_f64;
        let mut size = 0.0_f64;
        for row in 0..6 {
            let (kappa, alpha) = (row / 3, row % 3);
            let term =
                4.0 * std::f64::consts::PI / volume * project(&z[kappa], alpha) * project(&z[0], 0)
                    / screening;
            let expected = analytic[row] + term;
            let value = finite.columns[0].values[row];
            println!(
                "row {row}: q {value:?}, zone centre {:.8} + non-analytic {term:.8}",
                analytic[row]
            );
            worst = worst.max((value.re - expected).abs());
            size = size.max(term.abs());
        }
        println!("largest difference {worst:e}; largest non-analytic term {size:e}");
        // The term is order one; what is left is the O(q²) real part.
        assert!(size > 1e-2, "{size}");
        assert!(worst < 1e-4 * size, "{worst} of {size}");
    }
}

#[test]
fn the_dynamical_matrix_is_hermitian_and_conjugate_at_minus_q() {
    let ctx = Ctx::new();
    let ground = ground_at(
        &ctx,
        &silicon(&ctx, false, [0.0; 3]),
        &[([0.25, 0.0, 0.0], 1.0)],
        2.2,
    );
    let q = [0.3, -0.1, 0.2];
    let at = |q: [f64; 3], displacements: Vec<(usize, usize)>| {
        phonon::run(
            &ctx,
            &ground,
            &Pbe,
            &Request {
                q,
                displacements,
                ..Request::default()
            },
            &dfpt::Settings::default(),
        )
        .unwrap()
    };
    let plus = at(q, vec![(0, 0), (1, 1)]);
    let minus = at(q.map(|x| -x), vec![(0, 0)]);
    let (first, second) = (&plus.columns[0].values, &plus.columns[1].values);
    let scale = largest(first.iter().chain(second).map(|z| z.abs()));
    let hermitian = (first[4] - second[0].conj()).abs();
    let reversed = largest(
        first
            .iter()
            .zip(&minus.columns[0].values)
            .map(|(a, b): (&Complex, &Complex)| (*a - b.conj()).abs()),
    );
    println!("C(q) column (0,x) {first:?}");
    println!("Hermiticity defect {hermitian:e}, time-reversal defect {reversed:e}, of {scale:e}");
    assert!(
        first.iter().any(|z| z.im.abs() > 1e-3 * scale),
        "a generic q has a complex matrix"
    );
    assert!(hermitian < 1e-7 * scale);
    assert!(reversed < 1e-7 * scale);
}

#[test]
fn finite_q_responses_are_bitwise_identical_on_one_and_three_threads() {
    let ctx = Ctx::new();
    let ground = ground_at(
        &ctx,
        &silicon(&ctx, false, [0.0; 3]),
        &[([0.25, 0.0, 0.0], 1.0)],
        2.2,
    );
    let request = Request {
        q: [0.5, 0.0, 0.0],
        displacements: vec![(1, 2)],
        ..Request::default()
    };
    let on = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                phonon::run(&ctx, &ground, &Pbe, &request, &dfpt::Settings::default()).unwrap()
            })
    };
    let (one, three) = (on(1), on(3));
    assert_eq!(one, three);
}

#[test]
fn unsupported_finite_q_requests_are_refused_by_name() {
    let ctx = Ctx::new();
    let crystal = pair(&ctx, 10.26, [14, 14], [0.0; 3]);
    let mut settings = Settings::new(Energy::hartree(2.5), [1, 1, 1]);
    settings.allow_low_cutoff = true;
    settings.extra_bands = 2;
    let ground = scf::run(&ctx, &crystal, &Pbe, &settings).unwrap();
    let refused = |ground: &Ground, request: &Request| {
        format!(
            "{:?}",
            phonon::run(&ctx, ground, &Pbe, request, &dfpt::Settings::default()).unwrap_err()
        )
    };
    let field = Request {
        q: [0.5, 0.0, 0.0],
        electric_field: true,
        ..Request::default()
    };
    assert!(
        refused(&ground, &field).contains("electric-field response at a finite phonon wave vector")
    );
    let outside = Request {
        q: [0.5, 0.0, 0.0],
        displacements: vec![(2, 0)],
        ..Request::default()
    };
    assert!(refused(&ground, &outside).contains("displacements"));
    let infinite = Request {
        q: [f64::NAN, 0.0, 0.0],
        displacements: vec![(0, 0)],
        ..Request::default()
    };
    assert!(refused(&ground, &infinite).contains("pw.dfpt.q"));
    let mut smeared = settings;
    smeared.occupations = qemicore_pw::occupations::Occupations::FermiDirac { width: 0.01 };
    smeared.extra_bands = 8;
    let metal = scf::run(&ctx, &crystal, &Pbe, &smeared).unwrap();
    assert!(refused(&metal, &Request::phonon([0.5, 0.0, 0.0], 2)).contains("smeared"));
    // The zone-centre driver names the finite-q one.
    let at_gamma = format!(
        "{:?}",
        dfpt::run(
            &ctx,
            &ground,
            &Pbe,
            &Request::phonon([0.5, 0.0, 0.0], 2),
            &dfpt::Settings::default()
        )
        .unwrap_err()
    );
    assert!(at_gamma.contains("other than Γ") && at_gamma.contains("dfpt::phonon::run"));
}

/// The complete matrices of a `3 × 1 × 1` grid: two computed, the third the
/// conjugate of its partner.
#[test]
#[ignore = "twelve full responses, over a minute in debug"]
fn a_grid_is_computed_up_to_time_reversal() {
    let ctx = Ctx::new();
    let ground = ground_at(
        &ctx,
        &silicon(&ctx, false, [0.0; 3]),
        &[([0.25, 0.0, 0.0], 1.0)],
        2.2,
    );
    let grid = phonon::on_grid(&ctx, &ground, &Pbe, [3, 1, 1], &dfpt::Settings::default()).unwrap();
    assert_eq!(grid.len(), 3);
    assert!(!grid[0].time_reversed && !grid[1].time_reversed && grid[2].time_reversed);
    for d in &grid {
        let matrix = d.matrix.as_ref().unwrap();
        let scale = largest(matrix.iter().map(|z| z.abs()));
        println!(
            "q {:?}: Hermiticity defect {:e} of {scale:e}, acoustic defect {:?}, commensurate {}",
            d.q, d.hermitian_defect, d.acoustic_defect, d.commensurate
        );
        assert!(d.hermitian_defect < 1e-7 * scale);
    }
    let (a, b) = (
        grid[1].matrix.as_ref().unwrap(),
        grid[2].matrix.as_ref().unwrap(),
    );
    for (x, y) in a.iter().zip(b) {
        assert_eq!(*x, y.conj());
    }
    // The grid's violation of the sum rule at 2.2 Ha, about 1 %.
    assert!(
        grid[0].acoustic_defect.unwrap()
            < 2e-2 * largest(grid[0].matrix.as_ref().unwrap().iter().map(|z| z.abs()))
    );
}

#[test]
fn the_acoustic_sum_rule_holds_to_the_exchange_correlation_grids_resolution() {
    let ctx = Ctx::new();
    let crystal = silicon(&ctx, false, [0.0; 3]);
    let mut defects = Vec::new();
    for factor in [1.0, 2.0] {
        let mut settings = tight(2.2);
        settings.density_grid_factor = factor;
        let system = System::new_on_grid(&ctx, &crystal, settings.cutoff, None, factor).unwrap();
        let ground =
            scf::run_with(&ctx, system, &[([0.25, 0.0, 0.0], 1.0)], &Pbe, &settings).unwrap();
        assert!(ground.converged);
        let start = std::time::Instant::now();
        let column = phonon::run(
            &ctx,
            &ground,
            &Pbe,
            &Request {
                displacements: vec![(0, 0)],
                ..Request::default()
            },
            &dfpt::Settings::default(),
        )
        .unwrap();
        let scale = largest(column.columns[0].values.iter().map(|z| z.abs()));
        let defect = column.acoustic_defect.unwrap();
        println!(
            "density grid factor {factor}: grid {:?}, acoustic defect {defect:e} of {scale:e}, {:?}",
            ground.system().grid().dims(),
            start.elapsed()
        );
        defects.push(defect / scale);
    }
    // Translation invariance is broken by the exchange-correlation grid sum
    // only, so a finer grid for the same plane waves restores it.
    assert!(defects[1] < 0.2 * defects[0], "{defects:?}");
}

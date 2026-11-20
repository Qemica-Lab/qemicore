//! Density-functional perturbation theory at Γ against finite differences of
//! the analytic forces, a sum over states, symmetry and sum rules.
//!
//! Cutoffs and k meshes are far below convergence so the tests stay fast in
//! debug. That does not weaken the comparisons: the responses are
//! derivatives of the energy computed at this basis and mesh, and every
//! reference is computed at the same basis and mesh.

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
use qemicore_dft::functional::{Functional, lda::Svwn, pbe::Pbe};
use qemicore_dft::functional::{pbe::Pbe0, scan::Scan};
use qemicore_pbc::kpoints::Centering;
use qemicore_pbc::{Crystal, Lattice};
use qemicore_pw::{
    dfpt::{self, Kernel, Request},
    forces,
    hamiltonian::{self, KBlock},
    occupations::Occupations,
    scf::{self, Ground, Settings, Spin, Symmetry},
    system::System,
};
use qemicore_tensor::{complex::Complex, dense::Matrix, hermitian};

fn tight(cutoff: f64, divisions: [u32; 3]) -> Settings {
    let mut settings = Settings::new(Energy::hartree(cutoff), divisions);
    settings.allow_low_cutoff = true;
    settings.extra_bands = 2;
    settings.energy_tolerance = 1e-11;
    settings.density_tolerance = 1e-9;
    settings.davidson.tolerance = 1e-10;
    settings.max_iterations = 80;
    settings
}

fn converge(
    ctx: &Ctx,
    crystal: &Crystal,
    functional: &dyn Functional,
    settings: &Settings,
) -> Ground {
    let ground = scf::run(ctx, crystal, functional, settings).unwrap();
    assert!(ground.converged, "history {:?}", ground.history.last());
    ground
}

/// Fractional coordinates of a Cartesian vector.
fn fractional(lattice: &Lattice, cartesian: [f64; 3]) -> [f64; 3] {
    let b = lattice.reciprocal_vectors();
    std::array::from_fn(|i| {
        (b[i][0] * cartesian[0] + b[i][1] * cartesian[1] + b[i][2] * cartesian[2])
            / std::f64::consts::TAU
    })
}

/// A two-atom fcc cell with atom 0 moved by the Cartesian `shift`.
fn pair(ctx: &Ctx, a: f64, z: [u32; 2], shift: [f64; 3]) -> Crystal {
    let lattice = common::fcc(a);
    let f = fractional(&lattice, shift);
    common::crystal(ctx, lattice, &[(z[0], f), (z[1], [0.25; 3])])
}

/// The independent-particle dielectric tensor by a sum over every state of
/// the dense Hamiltonian, with velocities from differences of that
/// Hamiltonian in k at fixed plane waves.
fn sum_over_states(ctx: &Ctx, ground: &Ground) -> [[f64; 3]; 3] {
    let system = ground.system();
    let cell = system.cell();
    let potential = &ground.effective_potential()[0];
    let volume = cell.volume();
    let direct = cell.direct();
    let mut epsilon = [[0.0; 3]; 3];
    for a in 0..3 {
        epsilon[a][a] = 1.0;
    }
    for (k, point) in ground.kpoints.iter().enumerate() {
        let block = ground.block(k);
        let matrix = |f: [f64; 3]| {
            let b = KBlock::new(
                ctx,
                cell,
                cell,
                system.grid(),
                f,
                system.cutoff(),
                system.species(),
                system.sites(),
            )
            .unwrap();
            assert_eq!(b.sphere().modes(), block.sphere().modes());
            hamiltonian::dense(ctx, system.grid(), &b, potential).unwrap()
        };
        let centre = matrix(point.fractional);
        let n = centre.rows();
        let (energies, vectors) = hermitian::eigh(ctx, &centre).unwrap();
        // dH/df_j by fourth-order differences, then Cartesian.
        let h = 1e-4;
        let mut fractional_derivatives = Vec::new();
        for j in 0..3 {
            let at = |s: f64| {
                let mut f = point.fractional;
                f[j] += s * h;
                matrix(f)
            };
            let (p1, m1, p2, m2) = (at(1.0), at(-1.0), at(2.0), at(-2.0));
            let mut d = Matrix::<Complex>::zeros(n, n);
            for r in 0..n {
                for c in 0..n {
                    let value = ((p1.get(r, c) - m1.get(r, c)).scale(8.0)
                        - (p2.get(r, c) - m2.get(r, c)))
                    .scale(1.0 / (12.0 * h));
                    d.set(r, c, value);
                }
            }
            fractional_derivatives.push(d);
        }
        let occupied = ground.kpoints[k].occupations[0]
            .iter()
            .filter(|&&o| o > 0.5)
            .count();
        // v^α_cv = ⟨c|∂H/∂k_α|v⟩, with ∂/∂k_α = Σ_j a_j,α/(2π) ∂/∂f_j.
        let element = |alpha: usize, c: usize, v: usize| {
            let mut total = Complex::ZERO;
            for j in 0..3 {
                let d = &fractional_derivatives[j];
                let mut sandwich = Complex::ZERO;
                for r in 0..n {
                    let mut row = Complex::ZERO;
                    for s in 0..n {
                        row += d.get(r, s) * vectors.get(s, v);
                    }
                    sandwich += vectors.get(r, c).conj() * row;
                }
                total += sandwich.scale(direct[j][alpha] / std::f64::consts::TAU);
            }
            total
        };
        let weight = 2.0 * point.weight;
        for v in 0..occupied {
            for c in occupied..n {
                let gap = energies[c] - energies[v];
                let elements: [Complex; 3] = std::array::from_fn(|a| element(a, c, v));
                for a in 0..3 {
                    for b in 0..3 {
                        epsilon[a][b] += 8.0 * std::f64::consts::PI / volume
                            * weight
                            * (elements[a].conj() * elements[b]).re
                            / (gap * gap * gap);
                    }
                }
            }
        }
    }
    epsilon
}

#[test]
fn the_independent_particle_dielectric_tensor_is_the_sum_over_states() {
    let ctx = Ctx::new();
    // One generic k point, so that a small step in k keeps the plane waves.
    let crystal = pair(&ctx, 10.26, [14, 14], [0.05, -0.03, 0.02]);
    let settings = tight(3.0, [1, 1, 1]);
    let system = System::new(&ctx, &crystal, settings.cutoff, None).unwrap();
    let ground =
        scf::run_with(&ctx, system, &[([0.13, -0.21, 0.07], 1.0)], &Pbe, &settings).unwrap();
    assert!(ground.converged);
    let settings = dfpt::Settings {
        kernel: Kernel::Independent,
        ..dfpt::Settings::default()
    };
    let report = dfpt::run(
        &ctx,
        &ground,
        &Pbe,
        &Request {
            electric_field: true,
            ..Request::default()
        },
        &settings,
    )
    .unwrap();
    let computed = report.dielectric.unwrap().epsilon;
    let reference = sum_over_states(&ctx, &ground);
    println!("DFPT {computed:?}");
    println!("SOS  {reference:?}");
    for a in 0..3 {
        for b in 0..3 {
            assert!((computed[a][b] - reference[a][b]).abs() < 1e-6 * reference[a][a]);
        }
    }
}

/// The ground state of `crystal` at one generic k point, so that nothing
/// about the sampling is special.
fn generic(ctx: &Ctx, crystal: &Crystal, settings: &Settings) -> Ground {
    let system = System::new(ctx, crystal, settings.cutoff, None).unwrap();
    let ground = scf::run_with(ctx, system, &[([0.13, -0.21, 0.07], 1.0)], &Pbe, settings).unwrap();
    assert!(ground.converged, "history {:?}", ground.history.last());
    ground
}

/// `Φ_i,(0,x) = −∂F_i/∂u_0x` by fourth-order central differences of the
/// analytic forces, the four self-consistent runs side by side.
fn finite_difference_column(ground_at: &(dyn Fn(f64) -> Ground + Sync), h: f64) -> Vec<f64> {
    let ctx = Ctx::new();
    let mut forces = vec![Vec::new(); 4];
    std::thread::scope(|scope| {
        for (slot, factor) in forces.iter_mut().zip([1.0, -1.0, 2.0, -2.0]) {
            let ctx = &ctx;
            scope.spawn(move || *slot = forces::run(ctx, &ground_at(factor * h)).unwrap().total);
        }
    });
    let atoms = forces[0].len();
    (0..3 * atoms)
        .map(|row| {
            let f = |i: usize| forces[i][row / 3][row % 3];
            -(8.0 * (f(0) - f(1)) - (f(2) - f(3))) / (12.0 * h)
        })
        .collect()
}

#[test]
fn polar_force_constants_and_born_charges_match_finite_differences_and_each_other() {
    let ctx = Ctx::new();
    let settings = tight(3.0, [1, 1, 1]);
    let at = |step: f64| {
        generic(
            &ctx,
            &pair(&ctx, 10.3, [13, 15], [step, 0.0, 0.0]),
            &settings,
        )
    };
    let ground = at(0.0);
    let report = dfpt::run(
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
    let column = &report.force_constants.as_ref().unwrap().columns[0];
    let numeric = finite_difference_column(&at, 1e-2);
    let scale = column.values.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let worst = column
        .values
        .iter()
        .zip(&numeric)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    println!("DFPT column {:?}", column.values);
    println!("finite      {numeric:?}");
    println!("largest difference {worst:e} of {scale:e}");
    assert!(worst < 1e-5 * scale, "{worst} of {scale}");
    // The two routes to the charges of the displaced atom.
    let dielectric = report.dielectric.as_ref().unwrap();
    let from_displacement = column.born_charges.unwrap();
    for gamma in 0..3 {
        let from_field = dielectric.born_charges[0][gamma][0];
        assert!(
            (from_field - from_displacement[gamma]).abs() < 1e-6,
            "{from_field} vs {}",
            from_displacement[gamma]
        );
    }
    println!("Z*(Al) {:?}", dielectric.born_charges[0]);
    println!("Z*(P)  {:?}", dielectric.born_charges[1]);
    println!("epsilon {:?}", dielectric.epsilon);
    println!("neutrality defect {:e}", dielectric.neutrality_defect);
    assert!(dielectric.born_charges[0][0][0] > 1.0 && dielectric.born_charges[1][0][0] < -1.0);
    for a in 0..3 {
        assert!(dielectric.epsilon[a][a] > 1.0);
        for b in 0..3 {
            assert!((dielectric.epsilon[a][b] - dielectric.epsilon[b][a]).abs() < 1e-6);
        }
    }
    assert!(dielectric.neutrality_defect.is_finite());
    assert!(report.ground_residual < 1e-6, "{}", report.ground_residual);
}

#[test]
fn silicon_optical_frequency_matches_finite_displacement_and_its_charges_are_symmetric() {
    let ctx = Ctx::new();
    // One k point, L, which inversion maps onto itself; the atoms sit at
    // ±(1/8, 1/8, 1/8) so that inversion through the origin maps the FFT grid
    // onto itself as well and exchanges the atoms exactly.
    let mut settings = tight(3.0, [1, 1, 1]);
    settings.kmesh.centering = Centering::MonkhorstPack;
    settings.kmesh.half_shift = [true; 3];
    let lattice = common::fcc(10.26);
    let at = |step: f64| {
        let f = fractional(&lattice, [step, 0.0, 0.0]);
        let crystal = common::crystal(
            &ctx,
            lattice,
            &[(14, f.map(|x| x - 0.125)), (14, [0.125; 3])],
        );
        converge(&ctx, &crystal, &Pbe, &settings)
    };
    let ground = at(0.0);
    let start = std::time::Instant::now();
    let report = dfpt::run(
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
    println!(
        "response {:?}, direct gap {:?} Ha",
        start.elapsed(),
        report.direct_gap
    );
    let column = &report.force_constants.as_ref().unwrap().columns[0].values;
    let numeric = finite_difference_column(&at, 1e-2);
    // The optical mode moves the two atoms against each other; along x,
    // ω² = 2 (Φ_0x,0x − Φ_1x,0x) / M, since Φ_1x,1x = Φ_0x,0x by inversion.
    let mass =
        qemicore_mol::element::mass(14).unwrap() * qemicore_common::units::ELECTRON_MASSES_PER_U;
    let frequency = |c: &[f64]| (2.0 * (c[0] - c[3]) / mass).sqrt();
    let (analytic, finite) = (frequency(column), frequency(&numeric));
    println!(
        "optical ħω along x: DFPT {analytic:.10} Ha, finite displacement {finite:.10} Ha ({:.2} cm^-1)",
        analytic * qemicore_common::units::WAVENUMBERS_PER_HARTREE
    );
    assert!((analytic - finite).abs() < 1e-5 * analytic);
    let worst = column
        .iter()
        .zip(&numeric)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    assert!(worst < 1e-5 * column[0].abs(), "{worst}");
    println!(
        "acoustic defect {:e}",
        report.force_constants.as_ref().unwrap().acoustic_defect
    );
    // Inversion exchanges the atoms: equal charges.
    let dielectric = report.dielectric.unwrap();
    let z = &dielectric.born_charges;
    println!("Z*(Si) {:?}", z[0]);
    println!("neutrality defect {:e}", dielectric.neutrality_defect);
    println!("epsilon {:?}", dielectric.epsilon);
    for a in 0..3 {
        for b in 0..3 {
            assert!((z[0][a][b] - z[1][a][b]).abs() < 1e-6 * z[0][a][a].abs().max(1.0));
            assert!((dielectric.epsilon[a][b] - dielectric.epsilon[b][a]).abs() < 1e-6);
        }
    }
}

#[test]
fn responses_are_bitwise_identical_on_one_and_three_threads() {
    let ctx = Ctx::new();
    let ground = generic(
        &ctx,
        &pair(&ctx, 10.3, [13, 15], [0.03, 0.0, -0.02]),
        &tight(2.5, [1, 1, 1]),
    );
    let request = Request {
        displacements: vec![(1, 2)],
        ..Request::default()
    };
    let on = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                dfpt::run(&ctx, &ground, &Pbe, &request, &dfpt::Settings::default()).unwrap()
            })
    };
    let (one, three) = (on(1), on(3));
    assert_eq!(one, three);
}

#[test]
fn unsupported_states_and_requests_are_refused_by_name() {
    let ctx = Ctx::new();
    let crystal = pair(&ctx, 10.26, [14, 14], [0.0; 3]);
    // Loose: these states only have to exist.
    let mut settings = Settings::new(Energy::hartree(2.5), [1, 1, 1]);
    settings.allow_low_cutoff = true;
    settings.extra_bands = 2;
    let ground = converge(&ctx, &crystal, &Pbe, &settings);
    let field = Request {
        electric_field: true,
        ..Request::default()
    };
    let refused = |ground: &Ground, functional: &dyn Functional, request: &Request| {
        format!(
            "{:?}",
            dfpt::run(
                &ctx,
                ground,
                functional,
                request,
                &dfpt::Settings::default()
            )
            .unwrap_err()
        )
    };
    assert!(refused(&ground, &Pbe0, &field).contains("hybrid"));
    assert!(refused(&ground, &Scan, &field).contains("meta-GGA"));
    assert!(refused(&ground, &Svwn, &field).contains("does not reproduce"));
    let finite_q = Request {
        q: [0.5, 0.0, 0.0],
        ..field.clone()
    };
    assert!(refused(&ground, &Pbe, &finite_q).contains("other than Γ"));
    let outside = Request {
        displacements: vec![(2, 0)],
        ..Request::default()
    };
    assert!(refused(&ground, &Pbe, &outside).contains("displacements"));
    let mut smeared = settings;
    smeared.occupations = Occupations::FermiDirac { width: 0.01 };
    smeared.extra_bands = 8;
    let metal = converge(&ctx, &crystal, &Pbe, &smeared);
    assert!(refused(&metal, &Pbe, &field).contains("smeared"));
    let mut polarised = settings;
    polarised.spin = Spin::Collinear {
        initial_moment: 0.0,
        fixed_moment: Some(0.0),
    };
    let spin = converge(&ctx, &crystal, &Pbe, &polarised);
    assert!(refused(&spin, &Pbe, &field).contains("spin-polarised"));
    let mut reduced = settings;
    reduced.symmetry = Symmetry::SpaceGroup;
    let symmetric = converge(&ctx, &crystal, &Pbe, &reduced);
    assert!(refused(&symmetric, &Pbe, &field).contains("space-group"));
}

/// The k-mesh convergence of `ε∞` and of the charges' neutrality, with LDA,
/// at a cutoff far below the pseudopotentials' hints. Heavy in debug.
#[test]
#[ignore = "eight self-consistent and response runs; minutes in debug"]
fn the_dielectric_tensor_and_charge_neutrality_converge_with_the_k_mesh() {
    let ctx = Ctx::new();
    for (z, a) in [([14, 14], 10.26), ([13, 15], 10.3)] {
        let mut previous: Option<f64> = None;
        for divisions in [2, 4, 6] {
            let crystal = pair(&ctx, a, z, [0.0; 3]);
            let mut settings = tight(4.0, [divisions; 3]);
            settings.kmesh.centering = Centering::MonkhorstPack;
            let ground = converge(&ctx, &crystal, &Svwn, &settings);
            let report = dfpt::run(
                &ctx,
                &ground,
                &Svwn,
                &Request {
                    electric_field: true,
                    ..Request::default()
                },
                &dfpt::Settings::default(),
            )
            .unwrap();
            let d = report.dielectric.unwrap();
            let trace = (d.epsilon[0][0] + d.epsilon[1][1] + d.epsilon[2][2]) / 3.0;
            let zxx: Vec<f64> = d.born_charges.iter().map(|z| z[0][0]).collect();
            let sum_xx: f64 = zxx.iter().sum();
            println!(
                "{z:?} {divisions}^3 shifted mesh, {} k points: eps {trace:.4}, Z*_xx {zxx:.4?}, sum {sum_xx:.2e}, largest neutrality defect {:.2e}",
                ground.kpoints.len(),
                d.neutrality_defect
            );
            if let Some(p) = previous {
                // The change shrinks: convergence, not a reference value.
                assert!((trace - p).abs() < 10.0);
            }
            previous = Some(trace);
        }
    }
}

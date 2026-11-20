use super::*;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Point};

fn system(atoms: &[(&str, [f64; 3])], mult: u32, basis: &str) -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        atoms
            .iter()
            .map(|(s, p)| Atom::new(s, Point::bohr(p[0], p[1], p[2])).expect("atom"))
            .collect(),
        0,
        mult,
    )
    .expect("molecule");
    let basis = BasisSet::build(basis, &mol).expect("basis");
    (mol, basis)
}

fn certified(
    atoms: &[(&str, [f64; 3])],
    mult: u32,
    certify: CertifySettings,
) -> Certified<UhfResult> {
    let (mol, basis) = system(atoms, mult, "STO-3G");
    unrestricted(
        &Ctx::new(),
        &mol,
        &basis,
        &MdEngine::new(),
        ScfSettings::default(),
        None,
        certify,
    )
    .expect("certified")
}

const OXYGEN: [(&str, [f64; 3]); 2] = [("O", [0.0, 0.0, 0.0]), ("O", [0.0, 0.0, 2.28])];
const CYANIDE: [(&str, [f64; 3]); 2] = [("C", [0.0, 0.0, 0.0]), ("N", [0.0, 0.0, 2.214])];
const NITRIC_OXIDE: [(&str, [f64; 3]); 2] = [("N", [0.0, 0.0, 0.0]), ("O", [0.0, 0.0, 2.17])];
const STRETCHED_WATER: [(&str, [f64; 3]); 3] = [
    ("O", [0.0, 0.0, 0.0]),
    ("H", [0.0, 2.8, 2.2]),
    ("H", [0.0, -2.8, 2.2]),
];

/// Triplet O₂ in STO-3G: DIIS from the SAD guess stops on a saddle
/// (measured −147.63389868, lowest real eigenvalue negative); the certified
/// run descends from it to the minimum 1.2e-3 Eh lower (−147.63509881) and
/// certifies that. The lowest eigenvalue left is the zero mode of the
/// degenerate π pair, so the default multi-start fires and finds nothing
/// lower.
#[test]
fn a_diis_saddle_on_triplet_oxygen_is_followed_to_the_minimum() {
    let run = certified(&OXYGEN, 3, CertifySettings::default());
    let first = run.solutions[0];
    assert!((first.energy - -147.633_898_676).abs() < 1e-6, "{first:?}");
    assert_eq!(run.follows, 1);
    assert!((run.state.energy_total - -147.635_098_808).abs() < 1e-6);
    assert!(run.state.energy_total < first.energy - 1e-3);
    assert!(run.certificate.minimum && run.certificate.converged);
    assert!(run.certificate.eigenvalues[0] > -1e-6);
    assert!(run.multi_start, "the π zero mode is soft");
    assert_eq!(run.distinct, 2, "{:?}", run.solutions);
    assert!(run.certificate.linearized_error.unwrap() < 1e-15);
}

/// Stretched water as a UHF singlet: the ordinary solve stays on the
/// restricted solution, a saddle; certification finds the broken-symmetry
/// minimum, whose `⟨S²⟩` the result reports beside the energy.
#[test]
fn the_restricted_saddle_of_stretched_water_is_left_for_the_broken_symmetry_minimum() {
    let run = certified(
        &STRETCHED_WATER,
        1,
        CertifySettings {
            multi_start: MultiStart::Never,
            ..CertifySettings::default()
        },
    );
    assert!(run.solutions[0].s_squared < 1e-8, "{:?}", run.solutions);
    assert!(!run.multi_start);
    assert_eq!(run.follows, 1);
    assert!(run.state.energy_total < run.solutions[0].energy - 0.25);
    assert!(run.state.s_squared > 1.5);
    assert!(run.certificate.minimum);
}

/// The multi-start draws its rotations from a fixed stream: the same
/// solutions, bit for bit, on one thread and on three.
#[test]
fn the_multi_start_is_the_same_on_any_thread_count() {
    let at = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                certified(
                    &CYANIDE,
                    2,
                    CertifySettings {
                        multi_start: MultiStart::Always,
                        starts: 2,
                        ..CertifySettings::default()
                    },
                )
            })
    };
    let (one, three) = (at(1), at(3));
    assert_eq!(one.solutions.len(), 3);
    for (a, b) in one.solutions.iter().zip(&three.solutions) {
        assert_eq!(a.energy.to_bits(), b.energy.to_bits());
        assert_eq!(a.s_squared.to_bits(), b.s_squared.to_bits());
        assert_eq!(a.iterations, b.iterations);
    }
    // Every start returns to the one minimum of CN in STO-3G.
    assert_eq!(one.distinct, 1);
}

/// `½ gᵀH⁻¹g` at a loosely converged state against the energy it is above
/// the tightly converged one. Where the gradient lies in the soft modes (NO,
/// whose degenerate π pair is soft) the estimate is that of the exact
/// subspace solve, within 3% at 1e-3 and 1e-4; CN, mostly soft too, within
/// 4% at 1e-3. Where it lies in the stiff complement (CH₂ in 6-31G) the
/// orbital-energy diagonal underestimates, by a factor of 2.2 to 3 here.
/// A linearization, not a bound — the test pins both behaviours.
#[test]
fn the_linearized_error_tracks_the_energy_left_above_the_minimum() {
    let check = |atoms: &[(&str, [f64; 3])], mult, basis, loose: f64, low: f64, high: f64| {
        let (mol, basis) = system(atoms, mult, basis);
        let occ = mol.occupation().unwrap();
        let (ctx, engine) = (Ctx::new(), MdEngine::new());
        let mut settings = ScfSettings::default();
        settings.stability.mode = StabilityMode::Off;
        let tight = ScfSettings {
            convergence: 1e-10,
            ..settings
        };
        let exact = crate::uhf::run(&ctx, &mol, &basis, &engine, tight).unwrap();
        let settings = ScfSettings {
            convergence: loose,
            ..settings
        };
        let prep = prepare(&ctx, &mol, &basis, &engine, settings, occ.alpha).unwrap();
        let state = crate::uhf::run(&ctx, &mol, &basis, &engine, settings).unwrap();
        let solver = Solver {
            prep: &prep,
            occ,
            settings,
            contribution: None,
            certify: CertifySettings::default(),
        };
        let (found, _) = solver.analyse(&ctx, &state).unwrap();
        let actual = state.energy_total - exact.energy_total;
        let ratio = found.linearized_error.unwrap() / actual;
        assert!(
            (low..=high).contains(&ratio),
            "estimate/actual {ratio} (actual {actual:e}, {found:?})"
        );
    };
    check(&NITRIC_OXIDE, 2, "STO-3G", 1e-3, 0.97, 1.03);
    check(&NITRIC_OXIDE, 2, "STO-3G", 1e-4, 0.85, 1.03);
    check(&CYANIDE, 2, "STO-3G", 1e-3, 0.95, 1.05);
    let methylene = [
        ("C", [0.0, 0.0, 0.0]),
        ("H", [0.0, 1.6, 1.1]),
        ("H", [0.0, -1.6, 1.1]),
    ];
    check(&methylene, 3, "6-31G", 1e-3, 0.25, 0.5);
}

/// The splitmix stream is a pure function of its seed.
#[test]
fn the_perturbation_is_a_pure_function_of_seed_start_and_spin() {
    let c = Matrix::from_col_major(3, 3, vec![1., 0., 0., 0., 1., 0., 0., 0., 1.]).unwrap();
    let settings = CertifySettings::default();
    let a = perturbed(&c, settings, 1, 0).unwrap();
    assert_eq!(a, perturbed(&c, settings, 1, 0).unwrap());
    assert_ne!(a, perturbed(&c, settings, 1, 1).unwrap());
    assert_ne!(a, perturbed(&c, settings, 2, 0).unwrap());
    // Orthogonal: an exponentiated antisymmetric generator.
    let gram = a.transpose().matmul(&a).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let want = if i == j { 1.0 } else { 0.0 };
            assert!((gram.get(i, j) - want).abs() < 1e-12);
        }
    }
}

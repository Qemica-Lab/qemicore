//! NMR shieldings, hyperfine tensors and the spin–orbit-free `g`-shift terms
//! against PySCF and the PySCF properties extension, and against identities
//! that share none of their arithmetic.
//!
//! * **PySCF 2.13 + `pyscf.prop`**, generated once (`fixtures/SPECTRO.md`):
//!   GIAO (coupled and uncoupled) and common-origin RHF shielding tensors of
//!   water (STO-3G, 6-31G), HF (6-31G) and methane (STO-3G); UHF Fermi-contact
//!   plus spin-dipolar tensors and the RMC + one-electron GC `g`-shift of CH₃
//!   (STO-3G), NH₂ (6-31G) and the H atom (6-31G). Stored in atomic units
//!   with PySCF's unit factor divided out, so the comparison is of
//!   definitions; the MHz values are checked separately with each code's
//!   own constants. The SCF energies are compared first, so a basis-library
//!   or state difference fails loudly rather than as a property mismatch.
//! * **Gauge invariance**: GIAO tensors are unchanged when the molecule is
//!   translated (common-origin ones are not); the common-origin result moves
//!   with its origin.
//! * **The H atom in a near-complete `s` basis** gives `A_iso` within 0.5 %
//!   of the point-nucleus 1422.81 MHz, and below it.
//! * Kohn–Sham bookkeeping, refusals.

// Generated numbers; formatting would only add lines.
#[rustfmt::skip]
#[allow(clippy::unreadable_literal)]
#[path = "fixtures/spectro_pyscf.rs"]
mod fixture;

use qemicore_basis::{BasisSet, Shell};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_ints::{MdEngine, Repulsion};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_props::spectroscopy::FINE_STRUCTURE;
use qemicore_props::{gtensor, hyperfine, nmr};
use qemicore_scf::guess::InitialGuess;
use qemicore_scf::{ScfSettings, rhf, uhf};

fn molecule(atoms: &[(&str, [f64; 3])], shift: [f64; 3], multiplicity: u32) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(s, p)| {
                Atom::new(
                    s,
                    Point::bohr(p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]),
                )
                .unwrap()
            })
            .collect(),
        0,
        multiplicity,
    )
    .unwrap()
}

fn settings() -> ScfSettings {
    ScfSettings {
        convergence: 1e-11,
        max_iterations: 200,
        keep_integrals: true,
        guess: InitialGuess::Core,
        ..ScfSettings::default()
    }
}

/// PySCF's own shells, so no basis-library difference can enter.
fn basis(spec: &[fixture::Spec], mol: &Molecule) -> BasisSet {
    let shells = spec
        .iter()
        .map(|s| {
            let p = mol.atoms[s.atom].position;
            Shell::new(s.l, s.exponents.to_vec(), s.coefficients, p, s.atom).unwrap()
        })
        .collect();
    BasisSet {
        shells,
        name: "PySCF fixture".into(),
    }
}

/// σ/α² per atom, row-major, from a closed-shell run.
fn shieldings(
    case: &fixture::NmrCase,
    shift: [f64; 3],
    gauge: nmr::Gauge,
    coupled: bool,
) -> (f64, Vec<f64>) {
    let ctx = Ctx::new();
    let mol = molecule(case.atoms, shift, 1);
    let basis = basis(case.basis, &mol);
    let scf = rhf::run(&ctx, &mol, &basis, &MdEngine, settings()).unwrap();
    let eri = Repulsion::from(scf.eri.clone().unwrap());
    let reference = nmr::ClosedShell {
        coefficients: &scf.coefficients,
        orbital_energies: &scf.orbital_energies,
        n_occupied: scf.n_occupied,
        eri: &eri,
        hamiltonian: nmr::Hamiltonian::HartreeFock,
    };
    let atoms: Vec<usize> = (0..mol.atoms.len()).collect();
    let run = nmr::run(
        &ctx,
        &mol,
        &basis,
        &reference,
        &atoms,
        &nmr::Settings {
            gauge,
            coupled,
            tolerance: 1e-11,
            ..nmr::Settings::default()
        },
    )
    .unwrap();
    assert!(
        run.errors.budget.total().0.is_nan(),
        "the budget names omissions"
    );
    let unit = FINE_STRUCTURE * FINE_STRUCTURE * nmr::PPM;
    let values = run
        .nuclei
        .iter()
        .flat_map(|n| {
            n.tensor_ppm
                .iter()
                .flatten()
                .map(|v| v / unit)
                .collect::<Vec<_>>()
        })
        .collect();
    (scf.energy_total, values)
}

fn compare(label: &str, ours: &[f64], reference: &[f64], tolerance: f64) -> f64 {
    assert_eq!(ours.len(), reference.len(), "{label}");
    let mut worst = 0.0_f64;
    for (i, (a, b)) in ours.iter().zip(reference).enumerate() {
        let d = (a - b).abs();
        worst = worst.max(d);
        assert!(d < tolerance, "{label}[{i}]: {a} vs PySCF {b}");
    }
    worst
}

fn nmr_agrees(case: &fixture::NmrCase) {
    // PySCF's α is CODATA 2014's: the stored σ/α² is free of it, and the two
    // editions differ by parts in 10¹⁰.
    assert!((FINE_STRUCTURE / fixture::PYSCF_ALPHA - 1.0).abs() < 1e-9);
    let mut worst = 0.0_f64;
    for (label, gauge, coupled, reference) in [
        ("london", nmr::Gauge::London, true, case.london),
        (
            "london uncoupled",
            nmr::Gauge::London,
            false,
            case.london_uncoupled,
        ),
        (
            "common",
            nmr::Gauge::Common(fixture::ORIGIN),
            true,
            case.common,
        ),
    ] {
        let (energy, ours) = shieldings(case, [0.0; 3], gauge, coupled);
        assert!(
            (energy - case.energy).abs() < 1e-9,
            "SCF energy {energy} vs {}",
            case.energy
        );
        // σ/α² ~ 10 a.u.; 1e-7 a.u. is 5e-6 ppm.
        worst = worst.max(compare(label, &ours, reference, 1e-7));
    }
    eprintln!("largest deviation from PySCF: {worst:.1e} a.u. (sigma / alpha^2)");
}

#[test]
fn water_sto3g_shieldings_match_pyscf() {
    nmr_agrees(&fixture::WATER_STO3G);
}

#[test]
fn water_631g_shieldings_match_pyscf() {
    nmr_agrees(&fixture::WATER_631G);
}

#[test]
fn hydrogen_fluoride_631g_shieldings_match_pyscf() {
    nmr_agrees(&fixture::HF_631G);
}

#[test]
fn methane_sto3g_shieldings_match_pyscf() {
    nmr_agrees(&fixture::METHANE_STO3G);
}

#[test]
fn giao_shieldings_do_not_move_with_the_molecule_and_common_origin_ones_do() {
    let case = &fixture::WATER_631G;
    let shift = [1.7, -2.3, 0.9];
    let (_, here) = shieldings(case, [0.0; 3], nmr::Gauge::London, true);
    let (_, there) = shieldings(case, shift, nmr::Gauge::London, true);
    let unit = FINE_STRUCTURE * FINE_STRUCTURE * nmr::PPM;
    let moved = here
        .iter()
        .zip(&there)
        .map(|(a, b)| (a - b).abs() * unit)
        .fold(0.0, f64::max);
    let largest = here.iter().map(|v| v.abs() * unit).fold(0.0, f64::max);
    assert!(
        moved < 1e-8 * largest,
        "GIAO shielding moved by {moved:e} ppm of {largest} ppm"
    );
    let origin = nmr::Gauge::Common([0.0; 3]);
    let (_, c_here) = shieldings(case, [0.0; 3], origin, true);
    let (_, c_there) = shieldings(case, shift, origin, true);
    let moved = c_here
        .iter()
        .zip(&c_there)
        .map(|(a, b)| (a - b).abs() * unit)
        .fold(0.0, f64::max);
    assert!(
        moved > 1.0,
        "a common-origin shielding should move; moved {moved} ppm"
    );
}

#[test]
fn kohn_sham_bookkeeping() {
    let ctx = Ctx::new();
    let case = &fixture::WATER_STO3G;
    let mol = molecule(case.atoms, [0.0; 3], 1);
    let basis = basis(case.basis, &mol);
    let scf = rhf::run(&ctx, &mol, &basis, &MdEngine, settings()).unwrap();
    let eri = Repulsion::from(scf.eri.clone().unwrap());
    let reference = |hamiltonian| nmr::ClosedShell {
        coefficients: &scf.coefficients,
        orbital_energies: &scf.orbital_energies,
        n_occupied: scf.n_occupied,
        eri: &eri,
        hamiltonian,
    };
    let common = nmr::Settings {
        gauge: nmr::Gauge::Common(fixture::ORIGIN),
        ..nmr::Settings::default()
    };
    let run = |h, s: &nmr::Settings| nmr::run(&ctx, &mol, &basis, &reference(h), &[0, 1], s);
    let hf = run(nmr::Hamiltonian::HartreeFock, &common).unwrap();
    let full = run(
        nmr::Hamiltonian::KohnSham {
            exact_exchange: 1.0,
        },
        &common,
    )
    .unwrap();
    assert_eq!(hf.nuclei, full.nuclei, "c = 1 is the Hartree-Fock response");
    let pure = run(
        nmr::Hamiltonian::KohnSham {
            exact_exchange: 0.0,
        },
        &common,
    )
    .unwrap();
    let uncoupled = run(
        nmr::Hamiltonian::HartreeFock,
        &nmr::Settings {
            coupled: false,
            ..common
        },
    )
    .unwrap();
    assert_eq!(
        pure.nuclei, uncoupled.nuclei,
        "a pure functional is uncoupled"
    );
    assert!(matches!(
        run(
            nmr::Hamiltonian::KohnSham {
                exact_exchange: 0.25
            },
            &nmr::Settings::default()
        ),
        Err(QError::Unsupported { .. })
    ));
}

#[test]
fn nmr_refusals() {
    let ctx = Ctx::new();
    let case = &fixture::WATER_STO3G;
    let mol = molecule(case.atoms, [0.0; 3], 1);
    let basis = basis(case.basis, &mol);
    let scf = rhf::run(&ctx, &mol, &basis, &MdEngine, settings()).unwrap();
    let eri = Repulsion::from(scf.eri.clone().unwrap());
    let mut reference = nmr::ClosedShell {
        coefficients: &scf.coefficients,
        orbital_energies: &scf.orbital_energies,
        n_occupied: scf.n_occupied,
        eri: &eri,
        hamiltonian: nmr::Hamiltonian::HartreeFock,
    };
    let s = nmr::Settings::default();
    assert!(matches!(
        nmr::run(&ctx, &mol, &basis, &reference, &[0, 0], &s),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        nmr::run(&ctx, &mol, &basis, &reference, &[3], &s),
        Err(QError::InvalidInput { .. })
    ));
    let short = &scf.orbital_energies[1..];
    reference.orbital_energies = short;
    assert!(matches!(
        nmr::run(&ctx, &mol, &basis, &reference, &[0], &s),
        Err(QError::InvalidInput { .. })
    ));
    reference.orbital_energies = &scf.orbital_energies;
    let stalled = nmr::Settings {
        max_iterations: 1,
        tolerance: 1e-14,
        ..s
    };
    assert!(matches!(
        nmr::run(&ctx, &mol, &basis, &reference, &[0], &stalled),
        Err(QError::Numeric { .. })
    ));
}

/// The UHF densities of an open-shell fixture, after checking the state.
fn open_shell(case: &fixture::OpenCase) -> (Molecule, BasisSet, uhf::UhfResult) {
    let ctx = Ctx::new();
    let mol = molecule(case.atoms, [0.0; 3], case.multiplicity);
    let basis = basis(case.basis, &mol);
    let scf = uhf::run(&ctx, &mol, &basis, &MdEngine, settings()).unwrap();
    assert!(
        (scf.energy_total - case.energy).abs() < 1e-9,
        "UHF energy {} vs PySCF {}",
        scf.energy_total,
        case.energy
    );
    assert!((scf.s_squared - case.s_squared).abs() < 1e-7);
    (mol, basis, scf)
}

fn open_shell_agrees(case: &fixture::OpenCase) {
    let ctx = Ctx::new();
    let (mol, basis, scf) = open_shell(case);
    let nuclei = hyperfine::every_nucleus(&mol);
    assert_eq!(nuclei.len(), mol.atoms.len());
    let hfc = hyperfine::run(
        &ctx,
        &mol,
        &basis,
        &scf.alpha.density,
        &scf.beta.density,
        &nuclei,
    )
    .unwrap();
    let alpha2 = FINE_STRUCTURE * FINE_STRUCTURE;
    let mut raw = Vec::new();
    let mut mhz = Vec::new();
    for n in &hfc.nuclei {
        let factor = alpha2 * 2.002_319_304_362_56 * n.isotope.g_factor
            / (2.0 * qemicore_props::spectroscopy::PROTON_ELECTRON_MASS_RATIO)
            / (4.0 * hfc.spin)
            * qemicore_props::spectroscopy::HARTREE_MHZ;
        raw.extend(n.tensor_mhz.iter().flatten().map(|v| v / factor));
        mhz.extend(n.tensor_mhz.iter().flatten());
        let iso = n.tensor_mhz[0][0] + n.tensor_mhz[1][1] + n.tensor_mhz[2][2];
        assert!((iso / 3.0 - n.isotropic_mhz).abs() < 1e-9 * n.isotropic_mhz.abs().max(1.0));
    }
    let w = compare("hyperfine (a.u.)", &raw, case.hyperfine_au, 1e-7);
    // Two CODATA editions (2014 in PySCF, 2018 here): ~1e-9 relative.
    for (i, (a, b)) in mhz.iter().zip(case.hyperfine_mhz).enumerate() {
        assert!(
            (a - b).abs() < 1e-6 * b.abs().max(1.0),
            "hyperfine MHz [{i}]: {a} vs PySCF {b}"
        );
    }
    for (london, reference) in [(true, case.g_london_au), (false, case.g_common_au)] {
        let gauge = if london {
            nmr::Gauge::London
        } else {
            nmr::Gauge::Common(fixture::ORIGIN)
        };
        let g = gtensor::run(
            &ctx,
            &MdEngine,
            &mol,
            &basis,
            &scf.alpha.density,
            &scf.beta.density,
            &gtensor::Settings {
                gauge,
                ..gtensor::Settings::default()
            },
        )
        .unwrap();
        let ours: Vec<f64> = g
            .partial_shift_ppt
            .iter()
            .flatten()
            .map(|v| v / (alpha2 * gtensor::PPT))
            .collect();
        compare("g-shift", &ours, reference, 1e-8);
        assert!(g.errors.budget.total().0.is_nan());
    }
    eprintln!("largest hyperfine deviation from PySCF: {w:.1e} a.u.");
}

#[test]
fn methyl_sto3g_matches_pyscf() {
    open_shell_agrees(&fixture::METHYL_STO3G);
}

#[test]
fn amidogen_631g_matches_pyscf() {
    open_shell_agrees(&fixture::AMIDOGEN_631G);
}

#[test]
fn hydrogen_atom_631g_matches_pyscf() {
    open_shell_agrees(&fixture::HYDROGEN_631G);
}

#[test]
fn hydrogen_atom_approaches_the_point_nucleus_value() {
    // Fifteen even-tempered s functions, 0.01 to 4.8e4: the energy is within
    // 3e-5 E_h and the cusp is resolved to about 0.3 % at the nucleus.
    let ctx = Ctx::new();
    let mol = molecule(&[("H", [0.0; 3])], [0.0; 3], 2);
    let shells = (0..15)
        .map(|k| {
            let exponent = 0.01 * 3.0_f64.powi(k);
            Shell::new(0, vec![exponent], &[1.0], Point::bohr(0.0, 0.0, 0.0), 0).unwrap()
        })
        .collect();
    let basis = BasisSet {
        shells,
        name: "even-tempered s".into(),
    };
    let scf = uhf::run(&ctx, &mol, &basis, &MdEngine, settings()).unwrap();
    assert!((scf.energy_total + 0.5).abs() < 1e-4);
    let hfc = hyperfine::run(
        &ctx,
        &mol,
        &basis,
        &scf.alpha.density,
        &scf.beta.density,
        &hyperfine::every_nucleus(&mol),
    )
    .unwrap();
    let a = hfc.nuclei[0].isotropic_mhz;
    // (8π/3)(1/π) K_N with S = ½: the exact point-nucleus value, ≈ 1422.81 MHz.
    let alpha2 = FINE_STRUCTURE * FINE_STRUCTURE;
    let exact = alpha2
        * qemicore_props::spectroscopy::G_ELECTRON
        * 5.585_694_68
        * qemicore_props::spectroscopy::NUCLEAR_MAGNETON_AU
        / 2.0
        * qemicore_props::spectroscopy::HARTREE_MHZ
        * 8.0
        / 3.0;
    assert!((exact - 1422.81).abs() < 0.01, "{exact}");
    eprintln!("A_iso = {a} MHz against {exact} MHz");
    // Short, as basis incompleteness at the nucleus always leaves it here.
    assert!(a < exact && a / exact > 0.995, "A_iso = {a} MHz");
    assert!(
        hfc.nuclei[0]
            .dipolar_mhz
            .iter()
            .flatten()
            .all(|v| v.abs() < 1e-8)
    );
}

#[test]
fn open_shell_refusals() {
    let ctx = Ctx::new();
    let (mol, basis, scf) = open_shell(&fixture::METHYL_STO3G);
    let (a, b) = (&scf.alpha.density, &scf.beta.density);
    let run = |nuclei: &[hyperfine::Nucleus]| hyperfine::run(&ctx, &mol, &basis, a, b, nuclei);
    let carbon = |mass_number| hyperfine::Nucleus {
        atom: 0,
        mass_number,
    };
    assert!(matches!(
        run(&[carbon(Some(12))]),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        run(&[carbon(None), carbon(None)]),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        run(&[hyperfine::Nucleus {
            atom: 9,
            mass_number: None
        }]),
        Err(QError::InvalidInput { .. })
    ));
    // ¹³C and ¹²C… only ¹³C is magnetic; ²H scales ¹H by the g-factor ratio.
    let h1 = run(&[hyperfine::Nucleus {
        atom: 1,
        mass_number: None,
    }])
    .unwrap();
    let h2 = run(&[hyperfine::Nucleus {
        atom: 1,
        mass_number: Some(2),
    }])
    .unwrap();
    let ratio = h2.nuclei[0].isotropic_mhz / h1.nuclei[0].isotropic_mhz;
    assert!((ratio - 0.857_438_2 / 5.585_694_68).abs() < 1e-12);
    let closed = molecule(fixture::WATER_STO3G.atoms, [0.0; 3], 1);
    let wb = BasisSet::build("STO-3G", &closed).unwrap();
    let zero = qemicore_tensor::dense::Matrix::zeros(wb.n_functions(), wb.n_functions());
    assert!(matches!(
        hyperfine::run(&ctx, &closed, &wb, &zero, &zero, &[]),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        gtensor::run(
            &ctx,
            &MdEngine,
            &mol,
            &basis,
            a,
            b,
            &gtensor::Settings {
                spin_orbit: gtensor::SpinOrbit::MeanField,
                ..gtensor::Settings::default()
            }
        ),
        Err(QError::Unsupported { .. })
    ));
    assert!(matches!(
        gtensor::run(
            &ctx,
            &MdEngine,
            &mol,
            &basis,
            a,
            b,
            &gtensor::Settings {
                charges: gtensor::Charges::Supplied(vec![1.0]),
                ..gtensor::Settings::default()
            }
        ),
        Err(QError::InvalidInput { .. })
    ));
}

#[test]
fn shieldings_are_the_same_bits_on_any_number_of_threads() {
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                shieldings(&fixture::WATER_STO3G, [0.0; 3], nmr::Gauge::London, true)
                    .1
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<u64>>()
            })
    };
    assert_eq!(run(1), run(3));
}

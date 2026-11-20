//! GIAO (London-orbital) Kohn–Sham NMR shieldings against PySCF and the
//! PySCF properties extension, run on the **same grid**, and against
//! identities that share none of their arithmetic.
//!
//! * **PySCF 2.13 + `pyscf.prop.nmr.rks`**, generated once
//!   (`fixtures/GIAOKS.md`): SVWN (Slater + VWN5), PBE and PBE0 shielding
//!   tensors of every atom of water (STO-3G, 6-31G), HF (6-31G) and methane
//!   (STO-3G) — GIAO coupled, GIAO uncoupled and common-origin coupled. PySCF
//!   integrated on qemicore's own [`GridSettings::coarse`] grid, written out
//!   by the ignored test below and handed to it as `grids.coords` and
//!   `grids.weights`, so no grid difference can enter; the geometries and
//!   basis numbers are those of `fixtures/spectro_pyscf.rs`. The SCF
//!   energies are compared first.
//! * **Gauge invariance**: the GIAO tensors do not move with the molecule.
//! * **Determinism**: the same bits on one thread and on three.
//! * Bookkeeping and refusals: Hartree–Fock and a mismatched exact-exchange
//!   fraction through [`nmr::run_kohn_sham`], GIAO Kohn–Sham without the
//!   functional through [`nmr::run`], and a meta-GGA by name.

// Generated numbers; formatting would only add lines.
#[rustfmt::skip]
#[allow(clippy::unreadable_literal, dead_code)]
#[path = "fixtures/spectro_pyscf.rs"]
mod fixture;

#[rustfmt::skip]
#[allow(clippy::unreadable_literal)]
#[path = "fixtures/giaoks_pyscf.rs"]
mod reference;

use qemicore_basis::{BasisSet, Shell};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::lda::Svwn;
use qemicore_dft::functional::pbe::{Pbe, Pbe0};
use qemicore_dft::functional::scan::Scan;
use qemicore_dft::grid::{GridSettings, MolecularGrid};
use qemicore_ints::{MdEngine, Repulsion};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_props::nmr;
use qemicore_props::spectroscopy::FINE_STRUCTURE;
use qemicore_scf::guess::InitialGuess;
use qemicore_scf::{ScfSettings, rhf};

fn molecule(atoms: &[(&str, [f64; 3])], shift: [f64; 3]) -> Molecule {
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
        1,
    )
    .unwrap()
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

fn molecule_case(name: &str) -> &'static fixture::NmrCase {
    match name {
        "WATER_STO3G" => &fixture::WATER_STO3G,
        "WATER_631G" => &fixture::WATER_631G,
        "HF_631G" => &fixture::HF_631G,
        "METHANE_STO3G" => &fixture::METHANE_STO3G,
        other => panic!("unknown molecule {other}"),
    }
}

fn functional(name: &str) -> Box<dyn Functional> {
    match name {
        "SVWN" => Box::new(Svwn),
        "PBE" => Box::new(Pbe),
        "PBE0" => Box::new(Pbe0),
        other => panic!("unknown functional {other}"),
    }
}

/// The grid of every case: the coarse one, which PySCF was given too.
fn grid() -> GridSettings {
    GridSettings::coarse()
}

fn scf_settings() -> ScfSettings {
    ScfSettings {
        convergence: 1e-11,
        max_iterations: 200,
        keep_integrals: true,
        guess: InitialGuess::Core,
        ..ScfSettings::default()
    }
}

/// `(E, σ/α² per atom row-major)` of one Kohn–Sham run.
fn shieldings(
    molecule_name: &str,
    xc: &str,
    shift: [f64; 3],
    gauge: nmr::Gauge,
    coupled: bool,
) -> (f64, Vec<f64>) {
    let ctx = Ctx::new();
    let case = molecule_case(molecule_name);
    let mol = molecule(case.atoms, shift);
    let basis = basis(case.basis, &mol);
    let term = XcContribution::new(&ctx, &mol, &basis, functional(xc), grid()).unwrap();
    let scf = rhf::run_with(&ctx, &mol, &basis, &MdEngine, scf_settings(), Some(&term)).unwrap();
    let eri = Repulsion::from(scf.eri.clone().unwrap());
    let integrator = term.integrator();
    let reference = nmr::ClosedShell {
        coefficients: &scf.coefficients,
        orbital_energies: &scf.orbital_energies,
        n_occupied: scf.n_occupied,
        eri: &eri,
        hamiltonian: nmr::Hamiltonian::KohnSham {
            exact_exchange: integrator.exact_exchange(),
        },
    };
    let atoms: Vec<usize> = (0..mol.atoms.len()).collect();
    let run = nmr::run_kohn_sham(
        &ctx,
        &mol,
        &basis,
        &reference,
        integrator,
        &atoms,
        &nmr::Settings {
            gauge,
            coupled,
            tolerance: 1e-11,
            ..nmr::Settings::default()
        },
    )
    .unwrap();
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

/// Writes the grids PySCF integrates on (`fixtures/GIAOKS.md`): run once,
/// with `QEMICORE_GIAOKS_GRIDS=<path>`, before the generator script.
#[test]
#[ignore = "writes the fixture generator's input; not a test"]
fn write_the_fixture_grids() {
    let path = std::env::var("QEMICORE_GIAOKS_GRIDS").expect("QEMICORE_GIAOKS_GRIDS=<path>");
    let ctx = Ctx::new();
    let mut out = serde_json::Map::new();
    for name in ["WATER_STO3G", "HF_631G", "METHANE_STO3G"] {
        let mol = molecule(molecule_case(name).atoms, [0.0; 3]);
        let g = MolecularGrid::build(&ctx, &mol, grid()).unwrap();
        let points: Vec<[f64; 3]> = g.points.iter().map(|p| [p.x, p.y, p.z]).collect();
        out.insert(
            name.into(),
            serde_json::json!({ "points": points, "weights": g.weights }),
        );
    }
    std::fs::write(path, serde_json::Value::Object(out).to_string()).unwrap();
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

/// SCF-energy and shielding (`σ/α²`, a.u.) tolerances: 1e-8 E_h and 1e-7 a.u.
/// (5e-6 ppm) for every functional. SVWN is libxc's `slater,vwn5` in the
/// fixture and here; PBE and PBE0 are libxc's `pbe,pbe` and `pbe0`, whose
/// correlation is built on `LDA_C_PW_MOD`, as qemicore's is
/// (`fixtures/GIAOKS.md`).
const ENERGY_TOLERANCE: f64 = 1e-8;
const SHIELDING_TOLERANCE: f64 = 1e-7;

/// Every functional of one molecule and basis against the fixture.
fn agrees(molecule_name: &str) {
    let ctx = Ctx::new();
    let case = molecule_case(molecule_name);
    let mol = molecule(case.atoms, [0.0; 3]);
    let points = MolecularGrid::build(&ctx, &mol, grid()).unwrap().len();
    let mut worst = 0.0_f64;
    let mut seen = 0;
    for expected in reference::CASES
        .iter()
        .filter(|c| c.molecule == molecule_name)
    {
        seen += 1;
        assert_eq!(points, expected.points, "the grid PySCF integrated on");
        for (label, gauge, coupled, values) in [
            ("london", nmr::Gauge::London, true, expected.london),
            (
                "london uncoupled",
                nmr::Gauge::London,
                false,
                expected.london_uncoupled,
            ),
            (
                "common",
                nmr::Gauge::Common(reference::ORIGIN),
                true,
                expected.common,
            ),
        ] {
            let (energy, ours) = shieldings(molecule_name, expected.xc, [0.0; 3], gauge, coupled);
            eprintln!(
                "{molecule_name} {} {label}: SCF energy {:.1e} Eh from PySCF",
                expected.xc,
                (energy - expected.energy).abs()
            );
            assert!(
                (energy - expected.energy).abs() < ENERGY_TOLERANCE,
                "{} SCF energy {energy} vs PySCF {}",
                expected.xc,
                expected.energy
            );
            // σ/α² ~ 10 a.u.; 1e-7 a.u. is 5e-6 ppm.
            let label = format!("{molecule_name} {} {label}", expected.xc);
            let deviation = compare(&label, &ours, values, SHIELDING_TOLERANCE);
            eprintln!("{label}: {deviation:.1e} a.u.");
            worst = worst.max(deviation);
        }
    }
    assert_eq!(seen, 3, "SVWN, PBE and PBE0");
    eprintln!("largest deviation from PySCF: {worst:.1e} a.u. (sigma / alpha^2)");
}

#[test]
fn water_sto3g_kohn_sham_shieldings_match_pyscf() {
    agrees("WATER_STO3G");
}

#[test]
fn water_631g_kohn_sham_shieldings_match_pyscf() {
    agrees("WATER_631G");
}

#[test]
fn hydrogen_fluoride_631g_kohn_sham_shieldings_match_pyscf() {
    agrees("HF_631G");
}

#[test]
fn methane_sto3g_kohn_sham_shieldings_match_pyscf() {
    agrees("METHANE_STO3G");
}

#[test]
fn giao_kohn_sham_shieldings_do_not_move_with_the_molecule() {
    // The grid is atom-centred and moves too; what is left is the London
    // construction. PBE0 exercises the GGA phase term and the exact exchange.
    let shift = [1.7, -2.3, 0.9];
    let (_, here) = shieldings("WATER_631G", "PBE0", [0.0; 3], nmr::Gauge::London, true);
    let (_, there) = shieldings("WATER_631G", "PBE0", shift, nmr::Gauge::London, true);
    let unit = FINE_STRUCTURE * FINE_STRUCTURE * nmr::PPM;
    let moved = here
        .iter()
        .zip(&there)
        .map(|(a, b)| (a - b).abs() * unit)
        .fold(0.0, f64::max);
    eprintln!("GIAO PBE0 shielding moved by {moved:e} ppm");
    assert!(moved < 1e-8, "GIAO shielding moved by {moved:e} ppm");
}

#[test]
fn kohn_sham_shieldings_are_the_same_bits_on_any_number_of_threads() {
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                shieldings("WATER_STO3G", "PBE0", [0.0; 3], nmr::Gauge::London, true)
                    .1
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<u64>>()
            })
    };
    assert_eq!(run(1), run(3));
}

#[test]
fn kohn_sham_bookkeeping_and_refusals() {
    let ctx = Ctx::new();
    let case = &fixture::WATER_STO3G;
    let mol = molecule(case.atoms, [0.0; 3]);
    let basis = basis(case.basis, &mol);
    let term = XcContribution::new(&ctx, &mol, &basis, Box::new(Pbe), grid()).unwrap();
    let scf = rhf::run_with(&ctx, &mol, &basis, &MdEngine, scf_settings(), Some(&term)).unwrap();
    let eri = Repulsion::from(scf.eri.clone().unwrap());
    let reference = |hamiltonian| nmr::ClosedShell {
        coefficients: &scf.coefficients,
        orbital_energies: &scf.orbital_energies,
        n_occupied: scf.n_occupied,
        eri: &eri,
        hamiltonian,
    };
    let pure = nmr::Hamiltonian::KohnSham {
        exact_exchange: 0.0,
    };
    let giao = nmr::Settings::default();
    let common = nmr::Settings {
        gauge: nmr::Gauge::Common(reference::ORIGIN),
        ..giao
    };
    let integrator = term.integrator();
    let with = |h, s: &nmr::Settings| {
        nmr::run_kohn_sham(&ctx, &mol, &basis, &reference(h), integrator, &[0, 1], s)
    };

    // A pure functional is uncoupled, so the coupled flag changes nothing.
    let coupled = with(pure, &giao).unwrap();
    let uncoupled = with(
        pure,
        &nmr::Settings {
            coupled: false,
            ..giao
        },
    )
    .unwrap();
    assert_eq!(coupled.nuclei, uncoupled.nuclei);
    assert_eq!(coupled.iterations, [0; 3]);
    assert!(
        coupled
            .errors
            .budget
            .omitted
            .iter()
            .any(|o| o.contains("integration-grid")),
        "the grid error is named"
    );
    // A common origin reads no functional: run_kohn_sham is run's result.
    assert_eq!(
        with(pure, &common).unwrap().nuclei,
        nmr::run(&ctx, &mol, &basis, &reference(pure), &[0, 1], &common)
            .unwrap()
            .nuclei
    );

    // GIAO Kohn-Sham without the functional, named.
    let Err(QError::Unsupported { what, .. }) =
        nmr::run(&ctx, &mol, &basis, &reference(pure), &[0], &giao)
    else {
        panic!("GIAO Kohn-Sham through nmr::run must be refused");
    };
    assert!(what.contains("without its functional"), "{what}");
    // A Hartree-Fock reference, and a fraction that is not the functional's.
    for h in [
        nmr::Hamiltonian::HartreeFock,
        nmr::Hamiltonian::KohnSham {
            exact_exchange: 0.25,
        },
    ] {
        assert!(matches!(with(h, &giao), Err(QError::InvalidInput { .. })));
    }
}

#[test]
fn a_meta_gga_is_refused_by_name() {
    // SCAN's grid floor is 350 radial shells; refused before any integral.
    let ctx = Ctx::new();
    let case = &fixture::WATER_STO3G;
    let mol = molecule(case.atoms, [0.0; 3]);
    let basis = basis(case.basis, &mol);
    let scf = rhf::run(&ctx, &mol, &basis, &MdEngine, scf_settings()).unwrap();
    let eri = Repulsion::from(scf.eri.clone().unwrap());
    let grid = MolecularGrid::build(
        &ctx,
        &mol,
        GridSettings {
            radial: 350,
            angular_degree: 29,
            prune: true,
        },
    )
    .unwrap();
    let scan = qemicore_dft::xc::XcIntegrator::new(&ctx, Box::new(Scan), grid, &basis).unwrap();
    let reference = nmr::ClosedShell {
        coefficients: &scf.coefficients,
        orbital_energies: &scf.orbital_energies,
        n_occupied: scf.n_occupied,
        eri: &eri,
        hamiltonian: nmr::Hamiltonian::KohnSham {
            exact_exchange: 0.0,
        },
    };
    let Err(QError::Unsupported { what, .. }) = nmr::run_kohn_sham(
        &ctx,
        &mol,
        &basis,
        &reference,
        &scan,
        &[0],
        &nmr::Settings::default(),
    ) else {
        panic!("a meta-GGA must be refused");
    };
    assert!(what.contains("meta-GGA"), "{what}");
}

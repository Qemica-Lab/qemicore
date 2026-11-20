//! General-model SCF against the PySCF 2.13 fixtures of the integral crate,
//! and gradients against central differences. Tiny systems only.

use super::*;
use qemicore_basis::ecp_library::{self, PairedBasis};
use qemicore_mol::{Atom, Point};

/// Atoms (Bohr) and PySCF's RHF energy from an `ecp_general` fixture.
fn fixture(text: &str) -> (Molecule, usize, f64) {
    let mut lines = text.lines();
    let n: usize = lines
        .find_map(|l| l.strip_prefix("atoms "))
        .unwrap()
        .parse()
        .unwrap();
    let atoms = (0..n)
        .map(|_| {
            let v: Vec<f64> = lines
                .next()
                .unwrap()
                .split_whitespace()
                .map(|t| t.parse().unwrap())
                .collect();
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            Atom {
                z: v[0] as u32,
                position: Point::bohr(v[1], v[2], v[3]),
            }
        })
        .collect();
    let rhf: Vec<f64> = text
        .lines()
        .find_map(|l| l.strip_prefix("rhf_sph "))
        .unwrap()
        .split_whitespace()
        .map(|t| t.parse().unwrap())
        .collect();
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    (Molecule::new(atoms, 0, 1).unwrap(), rhf[0] as usize, rhf[1])
}

const HI: &str =
    include_str!("../../../../qemicore-ints/tests/fixtures/ecp_general/hi_def2svp.txt");
const XE: &str =
    include_str!("../../../../qemicore-ints/tests/fixtures/ecp_general/xe_def2svp.txt");

fn sites(pair: &PairedBasis) -> Vec<Site<'_>> {
    pair.potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect()
}

fn settings() -> Settings {
    Settings {
        scf: crate::model::Settings {
            convergence: 1e-10,
            max_iterations: 128,
            ..crate::model::Settings::default()
        },
        quadrature: general::Settings::default(),
        guess: Guess::Core,
    }
}

/// The registry's def2-SVP pair on the fixture geometry reproduces PySCF's
/// RHF energy: same data, same integrals, same SCF.
#[test]
fn rhf_on_the_registered_def2_pair_matches_pyscf() {
    let ctx = Ctx::new();
    for text in [HI, XE] {
        let (mol, nao, want) = fixture(text);
        let pair = ecp_library::build(&ctx, "def2-SVP", &mol).unwrap();
        assert_eq!(pair.basis().n_functions(), nao);
        let got = run_rhf(&ctx, &mol, pair.basis(), &sites(&pair), settings()).unwrap();
        let e = got.scf.energy_total;
        eprintln!("E(RHF) {e:.12} PySCF {want:.12} diff {:e}", e - want);
        assert!((e - want).abs() < 1e-8, "{e} vs PySCF {want}");
        // One report per projector centre, in the shared row shape.
        let heavy = mol.atoms.iter().position(|a| a.z > 36).unwrap();
        assert_eq!(got.model.refinement.len(), 1);
        let row = &got.model.refinement[0];
        assert_eq!(row.atom, heavy);
        assert!(row.derivative.is_none() && row.value.terms.is_empty());
        assert_eq!(row.value.net.to_bits(), row.value.term_sum.to_bits());
        assert!(row.value.net <= general::Settings::default().tolerance);
    }
}

/// Open-shell HI⁺: UHF lies at or below ROHF, and both are above neutral.
#[test]
fn spin_references_of_the_cation_are_ordered() {
    let ctx = Ctx::new();
    let (neutral, _, e0) = fixture(HI);
    let mol = Molecule::new(neutral.atoms.clone(), 1, 2).unwrap();
    let pair = ecp_library::build(&ctx, "def2-SVP", &mol).unwrap();
    assert_eq!(pair.occupation().alpha, pair.occupation().beta + 1);
    let uhf = run_uhf(&ctx, &mol, pair.basis(), &sites(&pair), settings()).unwrap();
    let rohf = run_rohf(
        &ctx,
        &mol,
        pair.basis(),
        &sites(&pair),
        settings(),
        Convention::Roothaan,
    )
    .unwrap();
    assert!(uhf.energy_total() <= rohf.energy_total() + 1e-9);
    assert!(rohf.energy_total() > e0);
    assert!((rohf.s_squared() - 0.75).abs() < 1e-10);
}

fn displaced(mol: &Molecule, atom: usize, axis: usize, h: f64) -> Molecule {
    let mut atoms = mol.atoms.clone();
    let p = &mut atoms[atom].position;
    match axis {
        0 => p.x += h,
        1 => p.y += h,
        _ => p.z += h,
    }
    Molecule::new(atoms, mol.charge, mol.multiplicity).unwrap()
}

/// RHF gradient of HI on the general model against a central difference of
/// the same route's energies, and the translational sum rule.
#[test]
fn rhf_gradient_matches_central_differences() {
    let ctx = Ctx::new();
    let (mol, _, _) = fixture(HI);
    let pair = ecp_library::build(&ctx, "def2-SVP", &mol).unwrap();
    let got = gradient_rhf(
        &ctx,
        &mol,
        pair.basis(),
        &sites(&pair),
        general::Settings::default(),
    )
    .unwrap();
    let energy = |m: &Molecule| {
        let p = ecp_library::build(&ctx, "def2-SVP", m).unwrap();
        let s = Settings {
            scf: crate::model::Settings {
                convergence: 1e-11,
                max_iterations: 200,
                ..crate::model::Settings::default()
            },
            ..settings()
        };
        run_rhf(&ctx, m, p.basis(), &sites(&p), s)
            .unwrap()
            .scf
            .energy_total
    };
    let h = 1e-4;
    for axis in [1, 2] {
        let fd = (energy(&displaced(&mol, 1, axis, h)) - energy(&displaced(&mol, 1, axis, -h)))
            / (2.0 * h);
        let an = got.gradient[1][axis];
        eprintln!("RHF axis {axis}: {an:.10} FD {fd:.10} diff {:e}", an - fd);
        assert!((fd - an).abs() < 2e-8, "axis {axis}: {an} vs FD {fd}");
    }
    for axis in 0..3 {
        let net: f64 = got.gradient.iter().map(|g| g[axis]).sum();
        assert!(net.abs() < 1e-7, "net {axis}: {net}");
    }
    assert!(got.gradient[1].iter().any(|g| g.abs() > 1e-3));
}

/// UHF gradient of HI⁺ along one component against a central difference.
#[test]
fn uhf_gradient_matches_a_central_difference() {
    let ctx = Ctx::new();
    let (neutral, _, _) = fixture(HI);
    let mol = Molecule::new(neutral.atoms.clone(), 1, 2).unwrap();
    let pair = ecp_library::build(&ctx, "def2-SVP", &mol).unwrap();
    let got = gradient_uhf(
        &ctx,
        &mol,
        pair.basis(),
        &sites(&pair),
        general::Settings::default(),
    )
    .unwrap();
    let energy = |m: &Molecule| {
        let p = ecp_library::build(&ctx, "def2-SVP", m).unwrap();
        let s = Settings {
            scf: spin(),
            ..settings()
        };
        run_uhf(&ctx, m, p.basis(), &sites(&p), s)
            .unwrap()
            .energy_total()
    };
    let h = 1e-4;
    let fd = (energy(&displaced(&mol, 1, 2, h)) - energy(&displaced(&mol, 1, 2, -h))) / (2.0 * h);
    let an = got.gradient[1][2];
    eprintln!("UHF: {an:.10} FD {fd:.10} diff {:e}", an - fd);
    assert!((fd - an).abs() < 2e-8, "{an} vs FD {fd}");
}

/// The assembled gradients reproduce the previous dual-number assembly of
/// the same model wherever both run (s/p/d, at most 32 AOs): HI RHF and the
/// HI⁺ UHF and ROHF references.
#[test]
fn assembled_gradients_reproduce_the_dual_number_assembly() {
    let ctx = Ctx::new();
    let (neutral, _, _) = fixture(HI);
    let quadrature = general::Settings::default();
    let pair = ecp_library::build(&ctx, "def2-SVP", &neutral).unwrap();
    let got = gradient_rhf(&ctx, &neutral, pair.basis(), &sites(&pair), quadrature).unwrap();
    let want = dual::gradient_rhf(&ctx, &neutral, pair.basis(), &sites(&pair), quadrature).unwrap();
    let mut worst = 0f64;
    for (g, w) in got.gradient.iter().zip(&want.gradient) {
        for axis in 0..3 {
            worst = worst.max((g[axis] - w[axis]).abs());
        }
    }
    assert_eq!(
        got.reference.scf.energy_total.to_bits(),
        want.reference.scf.energy_total.to_bits()
    );
    let mol = Molecule::new(neutral.atoms.clone(), 1, 2).unwrap();
    let pair = ecp_library::build(&ctx, "def2-SVP", &mol).unwrap();
    let got = gradient_uhf(&ctx, &mol, pair.basis(), &sites(&pair), quadrature).unwrap();
    let want = dual::gradient_uhf(&ctx, &mol, pair.basis(), &sites(&pair), quadrature).unwrap();
    for (g, w) in got.gradient.iter().zip(&want.gradient) {
        for axis in 0..3 {
            worst = worst.max((g[axis] - w[axis]).abs());
        }
    }
    let convention = Convention::Roothaan;
    let got = gradient_rohf(
        &ctx,
        &mol,
        pair.basis(),
        &sites(&pair),
        quadrature,
        convention,
    );
    let want = dual::gradient_rohf(
        &ctx,
        &mol,
        pair.basis(),
        &sites(&pair),
        quadrature,
        convention,
    );
    for (g, w) in got.unwrap().gradient.iter().zip(&want.unwrap().gradient) {
        for axis in 0..3 {
            worst = worst.max((g[axis] - w[axis]).abs());
        }
    }
    eprintln!("assembled vs dual-number gradients: {worst:e} Ha/Bohr");
    assert!(worst < 1e-10, "{worst:e}");
}

/// f shells (Ag in def2-SVP) are inside the assembled gradient's domain: the
/// AgH bond component against a central difference of the route's energies,
/// and the translational sum rule.
#[test]
fn f_shell_gradient_matches_a_central_difference() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("Ag", Point::bohr(0.0, 0.0, 0.0)).unwrap(),
            Atom::new("H", Point::bohr(0.3, -0.2, 3.06)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let pair = ecp_library::build(&ctx, "def2-SVP", &mol).unwrap();
    assert!(pair.basis().shells.iter().any(|s| s.l == 3));
    let got = gradient_rhf(
        &ctx,
        &mol,
        pair.basis(),
        &sites(&pair),
        general::Settings::default(),
    )
    .unwrap();
    let energy = |m: &Molecule| {
        let p = ecp_library::build(&ctx, "def2-SVP", m).unwrap();
        let s = Settings {
            scf: crate::model::Settings {
                convergence: 1e-11,
                max_iterations: 200,
                ..crate::model::Settings::default()
            },
            ..settings()
        };
        run_rhf(&ctx, m, p.basis(), &sites(&p), s)
            .unwrap()
            .scf
            .energy_total
    };
    let h = 1e-4;
    for axis in [0, 2] {
        let fd = (energy(&displaced(&mol, 0, axis, h)) - energy(&displaced(&mol, 0, axis, -h)))
            / (2.0 * h);
        let an = got.gradient[0][axis];
        eprintln!("AgH axis {axis}: {an:.10} FD {fd:.10} diff {:e}", an - fd);
        assert!((fd - an).abs() < 2e-8, "axis {axis}: {an} vs FD {fd}");
    }
    for axis in 0..3 {
        let net: f64 = got.gradient.iter().map(|g| g[axis]).sum();
        assert!(net.abs() < 1e-7, "net {axis}: {net}");
    }
}

/// The valence guess starts every fixture system at the same state the core
/// guess reaches, in fewer iterations where the core guess is far away.
#[test]
fn the_valence_guess_converges_to_the_core_guess_state() {
    let ctx = Ctx::new();
    let sad = Settings {
        guess: Guess::Sad,
        ..settings()
    };
    for text in [HI, XE] {
        let (mol, _, want) = fixture(text);
        let pair = ecp_library::build(&ctx, "def2-SVP", &mol).unwrap();
        let core = run_rhf(&ctx, &mol, pair.basis(), &sites(&pair), settings()).unwrap();
        let got = run_rhf(&ctx, &mol, pair.basis(), &sites(&pair), sad).unwrap();
        eprintln!(
            "RHF iterations: core {} valence SAD {}",
            core.scf.iterations, got.scf.iterations
        );
        assert!((got.scf.energy_total - want).abs() < 1e-8);
        assert!(got.scf.iterations <= core.scf.iterations);
    }
    let (neutral, _, _) = fixture(HI);
    let mol = Molecule::new(neutral.atoms.clone(), 1, 2).unwrap();
    let pair = ecp_library::build(&ctx, "def2-SVP", &mol).unwrap();
    let core = run_uhf(&ctx, &mol, pair.basis(), &sites(&pair), settings()).unwrap();
    let got = run_uhf(&ctx, &mol, pair.basis(), &sites(&pair), sad).unwrap();
    assert!((got.energy_total() - core.energy_total()).abs() < 1e-8);
    let core = run_rohf(
        &ctx,
        &mol,
        pair.basis(),
        &sites(&pair),
        settings(),
        Convention::Roothaan,
    )
    .unwrap();
    let got = run_rohf(
        &ctx,
        &mol,
        pair.basis(),
        &sites(&pair),
        sad,
        Convention::Roothaan,
    )
    .unwrap();
    assert!((got.energy_total() - core.energy_total()).abs() < 1e-8);
}

//! DFT-D3(BJ) against simple-dftd3's own tabulated results, and the
//! properties a dispersion energy must have whatever its parameters.
//!
//! The reference numbers are the upstream test suite's (transcribed by
//! script into `dispersion_support`, each with its file and line), computed by
//! a different program from the same tables. Upstream's own tester accepts
//! `1e-6` absolute. Here they agree to a relative `4e-7` (at most `2.8e-8`
//! Hartree, `2.1e-9` Hartree/Bohr). The residual behaves as one length scale:
//! measured during development and not asserted, an Angstrom-to-Bohr factor
//! of `1.8897257110` in the radii and the Angstrom geometries brings all five
//! energies to `1.5e-12` Hartree and the gradient to `1.1e-13`, and the
//! per-pair residual of the pair-resolved case grows with distance to the
//! `−6 × 2.2e-7` of an `r⁻⁶` tail under a rescaled length. It is not the
//! current library's factor: mctc-lib v0.6.1 derives its factor from CODATA
//! 2018 (`src/mctc/io/convert.f90` lines 26–35), equal to Qemicore's to
//! `3e-12`, and with that conversion dftd4's newer reference files are
//! reproduced to `4e-14` (`dispersion_d4.rs`). The validation files here were
//! written by simple-dftd3 0.4.2; why they carry the rescaling was not
//! established, so the tolerances stay at the measured level.
//!
//! Every system is under 40 atoms, so the whole suite costs milliseconds.

// Exact equalities are contracts here: one addition, two-body bits unchanged
// by the three-body switch, vendored decimals.
#![allow(clippy::float_cmp)]

mod dispersion_support;

use dispersion_support as fixtures;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::BOHR_PER_ANGSTROM;
use qemicore_dft::dispersion::d3::{self, Cutoffs, Derivatives, Dispersion, MAX_ATOMS, Parameters};
use qemicore_mol::{Atom, Point};

fn atoms(list: &[(&str, [f64; 3])], scale: f64) -> Vec<Atom> {
    list.iter()
        .map(|(s, r)| {
            let position = Point::bohr(r[0] * scale, r[1] * scale, r[2] * scale);
            match *s {
                // qemicore-mol's symbol table stops at krypton.
                "I" => Atom { z: 53, position },
                _ => Atom::new(s, position).unwrap(),
            }
        })
        .collect()
}

fn relative(value: f64, reference: f64) -> f64 {
    ((value - reference) / reference).abs()
}

fn run(atoms: &[Atom], p: &Parameters, d: Derivatives) -> Dispersion {
    d3::run(&Ctx::new(), atoms, p, Cutoffs::default(), d).unwrap()
}

fn custom(s6: f64, s8: f64, a1: f64, a2: f64, s9: f64) -> Parameters {
    Parameters {
        label: "custom".into(),
        s6,
        s8,
        a1,
        a2,
        s9,
        alp: 14.0,
    }
}

/// OLYP's row, transcribed from simple-dftd3 assets/parameters.toml line 154
/// (`d3.bj = {a1=0.5299, s8=2.6205, a2=2.8065}`); not a curated functional,
/// so it is not in the vendored table.
fn olyp() -> Parameters {
    custom(1.0, 2.6205, 0.5299, 2.8065, 0.0)
}

#[test]
fn pbe0_reproduces_the_upstream_interface_test_with_and_without_three_body() {
    let mol = atoms(&fixtures::MB16_43, 1.0);
    let two = Parameters::for_functional("PBE0").unwrap();
    let e2 = run(&mol, &two, Derivatives::Energy);
    let three = two.clone().with_three_body().unwrap();
    let e3 = run(&mol, &three, Derivatives::Energy);
    println!(
        "MB16-43 PBE0: {:.17e} (ref {:.17e}), ATM {:.17e} (ref {:.17e})",
        e2.energy,
        fixtures::MB16_43_PBE0,
        e3.energy,
        fixtures::MB16_43_PBE0_ATM
    );
    assert_eq!(e2.three_body, 0.0);
    assert!(
        relative(e2.energy, fixtures::MB16_43_PBE0) < 2e-7,
        "{}",
        e2.energy
    );
    assert!(
        relative(e3.energy, fixtures::MB16_43_PBE0_ATM) < 2e-7,
        "{}",
        e3.energy
    );
    assert_eq!(e2.two_body, e3.two_body);
    assert!(e3.three_body > 0.0);
}

#[test]
fn olyp_energy_and_gradient_reproduce_the_upstream_validation_case() {
    let mol = atoms(&fixtures::CASE_06, BOHR_PER_ANGSTROM);
    let d = run(&mol, &olyp(), Derivatives::Gradient);
    let g = d.gradient.as_ref().unwrap();
    let worst = g
        .iter()
        .flatten()
        .zip(fixtures::CASE_06_GRADIENT)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    println!(
        "06 OLYP: {:.17e} (ref {:.17e}), worst gradient deviation {worst:.2e}",
        d.energy,
        fixtures::CASE_06_ENERGY
    );
    assert!(
        relative(d.energy, fixtures::CASE_06_ENERGY) < 5e-7,
        "{}",
        d.energy
    );
    assert!(worst < 5e-9, "{worst}");
}

#[test]
fn pbe_with_three_body_reproduces_the_upstream_validation_case() {
    let mol = atoms(&fixtures::CASE_01, BOHR_PER_ANGSTROM);
    let p = Parameters::for_functional("pbe")
        .unwrap()
        .with_three_body()
        .unwrap();
    let d = run(&mol, &p, Derivatives::Energy);
    println!(
        "01 PBE+ATM: {:.17e} (ref {:.17e})",
        d.energy,
        fixtures::CASE_01_ENERGY
    );
    assert!(
        relative(d.energy, fixtures::CASE_01_ENERGY) < 5e-7,
        "{}",
        d.energy
    );
}

#[test]
fn custom_parameters_reproduce_the_upstream_validation_case() {
    let mol = atoms(&fixtures::CASE_11, BOHR_PER_ANGSTROM);
    let d = run(
        &mol,
        &custom(1.0, 2.9491, 0.4466, 6.1742, 0.0),
        Derivatives::Energy,
    );
    println!(
        "11 custom: {:.17e} (ref {:.17e})",
        d.energy,
        fixtures::CASE_11_ENERGY
    );
    assert!(
        relative(d.energy, fixtures::CASE_11_ENERGY) < 5e-7,
        "{}",
        d.energy
    );
}

/// Central differences of the energy, step 1e-4 Bohr, against the analytic
/// gradient, with and without the three-body term.
#[test]
fn the_gradient_is_the_derivative_of_the_energy() {
    let mol = atoms(&fixtures::MB16_43, 1.0);
    for p in [
        Parameters::for_functional("PBE0").unwrap(),
        Parameters::for_functional("PBE0")
            .unwrap()
            .with_three_body()
            .unwrap(),
        Parameters::for_functional("SCAN")
            .unwrap()
            .with_three_body()
            .unwrap(),
    ] {
        let analytic = run(&mol, &p, Derivatives::Gradient).gradient.unwrap();
        let h = 1e-4;
        let mut worst = 0.0_f64;
        for (i, row) in analytic.iter().enumerate() {
            for (k, value) in row.iter().enumerate() {
                let displaced = |delta: f64| {
                    let mut m = mol.clone();
                    let pos = &mut m[i].position;
                    match k {
                        0 => pos.x += delta,
                        1 => pos.y += delta,
                        _ => pos.z += delta,
                    }
                    run(&m, &p, Derivatives::Energy).energy
                };
                let numeric = (displaced(h) - displaced(-h)) / (2.0 * h);
                worst = worst.max((numeric - value).abs());
            }
        }
        println!(
            "{} s9={}: worst |FD - analytic| = {worst:.2e}",
            p.label, p.s9
        );
        assert!(worst < 1e-9, "{worst}");
    }
}

fn rotate(mol: &[Atom], shift: [f64; 3]) -> Vec<Atom> {
    // A proper rotation by Euler angles (0.3, -1.1, 2.0) followed by a shift.
    let (a, b, c) = (0.3_f64, -1.1_f64, 2.0_f64);
    let rz = |t: f64| {
        [
            [t.cos(), -t.sin(), 0.0],
            [t.sin(), t.cos(), 0.0],
            [0.0, 0.0, 1.0],
        ]
    };
    let ry = |t: f64| {
        [
            [t.cos(), 0.0, t.sin()],
            [0.0, 1.0, 0.0],
            [-t.sin(), 0.0, t.cos()],
        ]
    };
    let mul = |m: [[f64; 3]; 3], n: [[f64; 3]; 3]| {
        let mut o = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                o[i][j] = (0..3).map(|k| m[i][k] * n[k][j]).sum();
            }
        }
        o
    };
    let r = mul(mul(rz(a), ry(b)), rz(c));
    mol.iter()
        .map(|atom| {
            let p = [atom.position.x, atom.position.y, atom.position.z];
            let q: Vec<f64> = (0..3)
                .map(|i| (0..3).map(|j| r[i][j] * p[j]).sum::<f64>() + shift[i])
                .collect();
            Atom {
                z: atom.z,
                position: Point::bohr(q[0], q[1], q[2]),
            }
        })
        .collect()
}

#[test]
fn energy_is_invariant_and_gradient_covariant_under_rigid_motion() {
    let mol = atoms(&fixtures::MB16_43, 1.0);
    let p = Parameters::for_functional("B3LYP")
        .unwrap()
        .with_three_body()
        .unwrap();
    let base = run(&mol, &p, Derivatives::Gradient);
    let moved = rotate(&mol, [3.0, -7.5, 11.25]);
    let after = run(&moved, &p, Derivatives::Gradient);
    assert!(
        (after.energy - base.energy).abs() < 1e-15,
        "{} {}",
        after.energy,
        base.energy
    );
    // Zero net force and zero net torque: the gradient of a function of
    // distances alone.
    let g = base.gradient.as_ref().unwrap();
    let mut force = [0.0_f64; 3];
    let mut torque = [0.0_f64; 3];
    for (atom, gi) in mol.iter().zip(g) {
        let r = [atom.position.x, atom.position.y, atom.position.z];
        for k in 0..3 {
            force[k] += gi[k];
        }
        torque[0] += r[1] * gi[2] - r[2] * gi[1];
        torque[1] += r[2] * gi[0] - r[0] * gi[2];
        torque[2] += r[0] * gi[1] - r[1] * gi[0];
    }
    assert!(
        force.iter().chain(&torque).all(|v| v.abs() < 1e-15),
        "{force:?} {torque:?}"
    );
    // The rotated gradient's norm per atom is unchanged.
    for (a, b) in base.gradient.unwrap().iter().zip(after.gradient.unwrap()) {
        let na: f64 = a.iter().map(|v| v * v).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((na - nb).abs() < 1e-15);
    }
}

#[test]
fn the_correction_adds_to_the_scf_energy_and_gradient_exactly() {
    let mol = atoms(&fixtures::MB16_43, 1.0);
    let d = run(
        &mol,
        &Parameters::for_functional("PBE").unwrap(),
        Derivatives::Gradient,
    );
    let scf = -1_234.567_890_123_4;
    let total = d.add_to_energy(scf).unwrap();
    assert_eq!(total, scf + d.energy);
    let scf_gradient: Vec<[f64; 3]> = (0..mol.len())
        .map(|i| [0.1 * i as f64, -0.01, 1e-3 * i as f64])
        .collect();
    let corrected = d.add_to_gradient(&scf_gradient).unwrap();
    for ((c, s), g) in corrected
        .iter()
        .zip(&scf_gradient)
        .zip(d.gradient.as_ref().unwrap())
    {
        for k in 0..3 {
            assert_eq!(c[k], s[k] + g[k]);
        }
    }
    assert!(matches!(
        d.add_to_energy(f64::NAN),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        d.add_to_gradient(&scf_gradient[1..]),
        Err(QError::InvalidInput { .. })
    ));
    let energy_only = run(
        &mol,
        &Parameters::for_functional("PBE").unwrap(),
        Derivatives::Energy,
    );
    assert_eq!(energy_only.energy, d.energy);
    assert!(matches!(
        energy_only.add_to_gradient(&scf_gradient),
        Err(QError::InvalidInput { .. })
    ));
}

#[test]
fn far_fragments_add_and_beyond_the_cutoff_do_not_interact() {
    // Two water-like fragments far apart: the energy is the sum of the
    // fragments' energies plus a pair term, and beyond every cutoff it is
    // exactly the sum.
    let water = [
        ("O", [0.0, 0.0, 0.0]),
        ("H", [1.8, 0.0, 0.0]),
        ("H", [-0.45, 1.75, 0.0]),
    ];
    let p = Parameters::for_functional("PBE")
        .unwrap()
        .with_three_body()
        .unwrap();
    let one = run(&atoms(&water, 1.0), &p, Derivatives::Energy).energy;
    let pair = |gap: f64| {
        let mut both = atoms(&water, 1.0);
        both.extend(
            water
                .iter()
                .map(|(s, r)| Atom::new(s, Point::bohr(r[0] + gap, r[1], r[2])).unwrap()),
        );
        run(&both, &p, Derivatives::Energy).energy
    };
    assert_eq!(pair(100.0), 2.0 * one);
    assert!(pair(12.0) < 2.0 * one);
}

#[test]
fn curated_names_resolve_and_the_others_are_refused() {
    for (name, a1) in [
        ("pbe", 0.4289),
        ("PBE0", 0.4145),
        ("B3LYP", 0.3981),
        ("B3LYP-VWN5", 0.3981),
        ("scan", 0.5380),
        ("BLYP", 0.4298),
        ("HF", 0.3385),
    ] {
        let p = Parameters::for_functional(name).unwrap();
        assert_eq!(p.a1, a1);
        assert_eq!((p.s6, p.s9, p.alp), (1.0, 0.0, 14.0));
    }
    for name in ["wB97M-V", "ωB97M-V", "WB97M-V"] {
        assert!(
            matches!(
                Parameters::for_functional(name),
                Err(QError::Unsupported { .. })
            ),
            "{name}"
        );
    }
    for name in ["olyp", "SVWN"] {
        assert!(matches!(
            Parameters::for_functional(name),
            Err(QError::Unsupported { .. })
        ));
    }
}

#[test]
fn malformed_inputs_are_refused() {
    let ctx = Ctx::new();
    let p = Parameters::for_functional("PBE").unwrap();
    let h2 = atoms(&[("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.4])], 1.0);
    let go = |a: &[Atom], p: &Parameters, c: Cutoffs| d3::run(&ctx, a, p, c, Derivatives::Gradient);
    assert!(matches!(
        go(&[], &p, Cutoffs::default()),
        Err(QError::InvalidInput { .. })
    ));
    let coincident = atoms(&[("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 0.0])], 1.0);
    assert!(matches!(
        go(&coincident, &p, Cutoffs::default()),
        Err(QError::InvalidInput { .. })
    ));
    let mut nan = h2.clone();
    nan[1].position.z = f64::NAN;
    assert!(matches!(
        go(&nan, &p, Cutoffs::default()),
        Err(QError::InvalidInput { .. })
    ));
    let americium = vec![
        Atom {
            z: 95,
            position: Point::bohr(0.0, 0.0, 0.0),
        },
        h2[1].clone(),
    ];
    assert!(matches!(
        go(&americium, &p, Cutoffs::default()),
        Err(QError::Unsupported { .. })
    ));
    let ghost = vec![
        Atom {
            z: 0,
            position: Point::bohr(0.0, 0.0, 0.0),
        },
        h2[1].clone(),
    ];
    assert!(matches!(
        go(&ghost, &p, Cutoffs::default()),
        Err(QError::Unsupported { .. })
    ));
    let mut bad = p.clone();
    bad.a2 = f64::INFINITY;
    assert!(matches!(
        go(&h2, &bad, Cutoffs::default()),
        Err(QError::InvalidInput { .. })
    ));
    bad = p.clone();
    bad.alp = 0.0;
    assert!(matches!(
        go(&h2, &bad, Cutoffs::default()),
        Err(QError::InvalidInput { .. })
    ));
    let cut = Cutoffs {
        two_body: -1.0,
        ..Cutoffs::default()
    };
    assert!(matches!(go(&h2, &p, cut), Err(QError::InvalidInput { .. })));
}

#[test]
fn the_size_ceiling_is_enforced_before_any_work() {
    assert!(d3::workspace_bytes(MAX_ATOMS, Derivatives::Gradient).is_ok());
    assert!(matches!(
        d3::workspace_bytes(MAX_ATOMS + 1, Derivatives::Energy),
        Err(QError::InvalidInput { .. })
    ));
    let many: Vec<Atom> = (0..=MAX_ATOMS)
        .map(|i| Atom {
            z: 1,
            position: Point::bohr(i as f64 * 1.5, 0.0, 0.0),
        })
        .collect();
    let p = Parameters::for_functional("PBE").unwrap();
    assert!(matches!(
        d3::run(
            &Ctx::new(),
            &many,
            &p,
            Cutoffs::default(),
            Derivatives::Energy
        ),
        Err(QError::InvalidInput { .. })
    ));
}

#[test]
fn memory_and_cancellation_are_honoured() {
    let mol = atoms(&fixtures::MB16_43, 1.0);
    let p = Parameters::for_functional("PBE").unwrap();
    let need = d3::workspace_bytes(mol.len(), Derivatives::Gradient).unwrap();
    let tight = Ctx::new().with_memory_limit(need - 1);
    assert!(matches!(
        d3::run(&tight, &mol, &p, Cutoffs::default(), Derivatives::Gradient),
        Err(QError::MemoryExceeded { .. })
    ));
    let enough = Ctx::new().with_memory_limit(need);
    assert!(d3::run(&enough, &mol, &p, Cutoffs::default(), Derivatives::Gradient).is_ok());
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        d3::run(
            &cancelled,
            &mol,
            &p,
            Cutoffs::default(),
            Derivatives::Energy
        ),
        Err(QError::Cancelled { .. })
    ));
}

#[test]
fn coordination_numbers_follow_the_counting_function() {
    // H2 at 1.4 Bohr: each atom's CN is one counting-function value,
    // 1 / (1 + exp(-16 (2 R_cov / r - 1))) with R_cov = 4/3 · 0.32 Å.
    let h2 = atoms(&[("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.4])], 1.0);
    let d = run(
        &h2,
        &Parameters::for_functional("PBE").unwrap(),
        Derivatives::Energy,
    );
    let rc = 2.0 * 4.0 / 3.0 * 0.32 * BOHR_PER_ANGSTROM;
    let expected = 1.0 / (1.0 + (-16.0 * (rc / 1.4 - 1.0)).exp());
    for cn in &d.coordination_numbers {
        assert!((cn - expected).abs() < 1e-15);
    }
}

/// Every vendored file under `data/dispersion/` is the one the manifest
/// hashes, and the manifest names the release it came from.
#[test]
fn the_manifest_records_every_hash() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/dispersion");
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
    let mut listed = Vec::new();
    for section in ["files", "license_files"] {
        for entry in manifest[section].as_array().unwrap() {
            let file = entry["file"].as_str().unwrap();
            let bytes = std::fs::read(dir.join(file)).unwrap();
            assert_eq!(
                blake3::hash(&bytes).to_hex().as_str(),
                entry["blake3"].as_str().unwrap(),
                "{file}"
            );
            listed.push(file.to_owned());
        }
    }
    let mut present: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|f| f != "manifest.json" && f != "README.md")
        .collect();
    present.sort();
    listed.sort();
    assert_eq!(
        present, listed,
        "a file under data/dispersion/ is not in the manifest"
    );
    let commits: Vec<&str> = manifest["sources"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["commit"].as_str().unwrap())
        .collect();
    assert_eq!(
        commits,
        [
            "6004cfd62ad2a248ad32167392bd08c674da6161",
            "d5f891808c2145becdcce742f67ecc7e711067d7",
            "6a5d63f9e9e29dcf13cc47cc27f33bf9015681bf",
            "c86c80002e74e7cfc48b7cc9878dd9caa85d4e70"
        ]
    );
}

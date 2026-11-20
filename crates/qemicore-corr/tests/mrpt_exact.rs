//! NEVPT2 and CASPT2 against results that are exact by construction.
//!
//! No published energy is asserted: none is known to this author with its
//! geometry, basis, active space and frozen core to the digits a test
//! needs. Every reference is one of
//!
//! - **A limit that is a theorem.** With every orbital active there is no
//!   first-order space and the correction is zero. With no active orbital
//!   the reference is one determinant, the Dyall Hamiltonian and the
//!   projected Fock operator are both the Møller–Plesset one, and both
//!   theories are MP2 — compared with `mp2::run`.
//! - **An independent evaluation.** `mrpt_support` builds every operator as a
//!   matrix over the full determinant space from the spin-free generators
//!   and solves the first-order equations by elimination, sharing nothing
//!   with the library's block-wise determinant algebra.
//! - **Perturbation theory itself.** The uncontracted energy is half the
//!   second derivative of the exact ground energy of `H_D + λ(H − H_D)`.
//! - **The variational bound** `E(uncontracted) ≤ E(PC) ≤ E(SC) ≤ 0`.

mod cc_support;
mod mrpt_support;

use cc_support::{Molecular, molecular, molecule};
use mrpt_support::{
    Stream, dense_theory, orbital_hamiltonian, scaled_ground_energy, set_symmetric,
};
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{ActiveHamiltonian, ActiveSpace};
use qemicore_corr::casci::Sector;
use qemicore_corr::mp2::{self, Mp2Settings};
use qemicore_corr::mrpt::{self, Class, Reference, caspt2, nevpt2};
use qemicore_tensor::dense::Matrix;

fn chain(count: usize, spacing: f64) -> Vec<(&'static str, [f64; 3])> {
    (0..count)
        .map(|k| ("H", [0.0, 0.0, spacing * k as f64]))
        .collect()
}

fn lih(ctx: &Ctx) -> Molecular {
    let atoms = [("Li", [0.0; 3]), ("H", [0.0, 0.0, 3.015])];
    molecular(ctx, &molecule(&atoms, 0), "STO-3G")
}

fn water(ctx: &Ctx) -> Molecular {
    let atoms = [
        ("O", [0.0, -0.143_225_816_552, 0.0]),
        ("H", [1.638_036_840_407, 1.136_548_822_547, 0.0]),
        ("H", [-1.638_036_840_407, 1.136_548_822_547, 0.0]),
    ];
    molecular(ctx, &molecule(&atoms, 0), "STO-3G")
}

fn hamiltonian(ctx: &Ctx, mol: &Molecular) -> ActiveHamiltonian {
    orbital_hamiltonian(ctx, &mol.core, &mol.eri, &mol.coefficients)
}

fn every_variant() -> nevpt2::Settings {
    nevpt2::Settings {
        partially_contracted: true,
        uncontracted: true,
        ..nevpt2::Settings::default()
    }
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: {actual} against {expected}, difference {:e}",
        actual - expected
    );
}

/// `core` doubly occupied orbitals, then `active` orbitals holding the given
/// electrons, in molecular-orbital order.
fn window(core: usize, active: usize, sector: Sector) -> ActiveSpace {
    ActiveSpace {
        core: (0..core).collect(),
        active: (core..core + active).collect(),
        electrons: sector.alpha + sector.beta,
    }
}

const SINGLET_PAIR: Sector = Sector { alpha: 1, beta: 1 };

#[test]
fn a_split_valence_molecule_is_within_reach() {
    let ctx = Ctx::new();
    let atoms = [
        ("O", [0.0, -0.143_225_816_552, 0.0]),
        ("H", [1.638_036_840_407, 1.136_548_822_547, 0.0]),
        ("H", [-1.638_036_840_407, 1.136_548_822_547, 0.0]),
    ];
    let mol = molecular(&ctx, &molecule(&atoms, 0), "6-31G");
    let h = hamiltonian(&ctx, &mol);
    let sector = Sector { alpha: 2, beta: 2 };
    let space = window(3, 4, sector);
    let reference = Reference {
        hamiltonian: &h,
        space: &space,
        sector,
    };
    let n = nevpt2::run(&ctx, &reference, &every_variant()).expect("nevpt2");
    let (sc, pc, uc) = (
        n.strongly_contracted.correction,
        n.partially_contracted.as_ref().expect("pc").correction,
        n.uncontracted.as_ref().expect("uc").correction,
    );
    println!(
        "H2O/6-31G CAS(4,4): support {}, SC {sc:.8} PC {pc:.8} UC {uc:.8}, SC/UC {:.5}, by class {:?}",
        n.support,
        sc / uc,
        n.strongly_contracted.classes
    );
    assert!(uc < pc && pc < sc && sc < 0.0);
    assert!(sc / uc > 0.99);
    assert!(n.strongly_contracted.classes.iter().all(|&e| e < -1e-4));
    assert!(n.discarded_functions > 0 && n.discarded_functions < n.contracted_functions);
    assert!(n.strongly_contracted.smallest_denominator.expect("gap") > mrpt::SMALL_DENOMINATOR);
    assert_eq!(n.small_denominator(), None);
    // The rotation returned is orthogonal and leaves the active orbitals alone.
    let product = n.rotation.transpose().matmul(&n.rotation).expect("product");
    assert!(
        product
            .axpy(-1.0, &Matrix::identity(13))
            .expect("difference")
            .max_abs()
            < 1e-12
    );
    for t in 3..7 {
        assert_eq!(n.rotation.get(t, t).to_bits(), 1.0_f64.to_bits());
    }
}

#[test]
fn with_no_active_orbital_both_theories_are_mp2() {
    let ctx = Ctx::new();
    for (name, mol) in [("LiH", lih(&ctx)), ("H2O", water(&ctx))] {
        let h = hamiltonian(&ctx, &mol);
        let sector = Sector { alpha: 0, beta: 0 };
        let space = window(mol.occupied, 0, sector);
        let reference = Reference {
            hamiltonian: &h,
            space: &space,
            sector,
        };
        for frozen in [0, 1] {
            let expected = mp2::run(
                &ctx,
                &mol.eri,
                &mol.coefficients,
                &mol.orbital_energies,
                mol.occupied,
                Mp2Settings {
                    frozen_core: Some(frozen),
                    ..Mp2Settings::default()
                },
            )
            .expect("mp2");
            let n = nevpt2::run(
                &ctx,
                &reference,
                &nevpt2::Settings {
                    frozen_core: frozen,
                    ..every_variant()
                },
            )
            .expect("nevpt2");
            close(n.reference_energy, mol.scf_electronic, 1e-9, name);
            let what = format!("{name}, {frozen} frozen");
            close(
                n.strongly_contracted.correction,
                expected.correlation,
                1e-10,
                &what,
            );
            let pc = n.partially_contracted.expect("pc");
            let uc = n.uncontracted.expect("uc");
            close(pc.correction, expected.correlation, 1e-10, &what);
            close(uc.correction, expected.correlation, 1e-10, &what);
            // Only V(0)_ij,ab exists; the single excitations vanish by
            // Brillouin's theorem.
            for variant in [&n.strongly_contracted, &pc, &uc] {
                close(variant.classes[0], expected.correlation, 1e-10, &what);
                assert!(
                    variant.classes[1..].iter().all(|e| e.abs() < 1e-14),
                    "{what}"
                );
                // The smallest pair denominator — or the HOMO–LUMO gap when
                // the SCF residual lets a single excitation couple at all.
                let smallest = variant.smallest_denominator.expect("gap");
                let gap =
                    mol.orbital_energies[mol.occupied] - mol.orbital_energies[mol.occupied - 1];
                assert!(
                    (smallest - expected.smallest_denominator).abs() < 1e-8
                        || (smallest - gap).abs() < 1e-8,
                    "{what}: {smallest}"
                );
            }
            let c = caspt2::run(
                &ctx,
                &reference,
                &caspt2::Settings {
                    frozen_core: frozen,
                    ..caspt2::Settings::default()
                },
            )
            .expect("caspt2");
            close(c.correction, expected.correlation, 1e-10, &what);
            close(c.classes[0], expected.correlation, 1e-10, &what);
            println!(
                "{what}: MP2 {:.10}, CASPT2 functions {} kept {}",
                expected.correlation, c.functions, c.retained
            );
        }
    }
}

#[test]
fn with_every_orbital_active_there_is_nothing_to_correct() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&chain(4, 1.8), 0), "STO-3G");
    let h = hamiltonian(&ctx, &mol);
    let sector = Sector { alpha: 2, beta: 2 };
    let space = window(0, 4, sector);
    let reference = Reference {
        hamiltonian: &h,
        space: &space,
        sector,
    };
    let n = nevpt2::run(&ctx, &reference, &every_variant()).expect("nevpt2");
    close(
        n.reference_energy,
        mol.full_ci_electronic(&ctx, 0),
        1e-10,
        "FCI",
    );
    for variant in [
        &n.strongly_contracted,
        n.partially_contracted.as_ref().expect("pc"),
        n.uncontracted.as_ref().expect("uc"),
    ] {
        assert_eq!(variant.correction.to_bits(), 0.0_f64.to_bits());
        assert_eq!(variant.smallest_denominator, None);
        assert_eq!(variant.reference_weight.to_bits(), 1.0_f64.to_bits());
    }
    assert_eq!(n.support, 0);
    let c = caspt2::run(&ctx, &reference, &caspt2::Settings::default()).expect("caspt2");
    assert_eq!(c.correction.to_bits(), 0.0_f64.to_bits());
    assert_eq!((c.functions, c.retained), (0, 0));
    assert_eq!(c.intruder(), None);
}

/// The library's four energies beside the dense route's three.
fn compare(
    ctx: &Ctx,
    name: &str,
    h: &ActiveHamiltonian,
    space: &ActiveSpace,
    sector: Sector,
    frozen: usize,
    tolerance: f64,
) -> (nevpt2::Nevpt2Result, caspt2::Caspt2Result) {
    let dense = dense_theory(h, space, sector, frozen, 1e-7);
    let reference = Reference {
        hamiltonian: h,
        space,
        sector,
    };
    let n = nevpt2::run(
        ctx,
        &reference,
        &nevpt2::Settings {
            frozen_core: frozen,
            ..every_variant()
        },
    )
    .expect("nevpt2");
    let c = caspt2::run(
        ctx,
        &reference,
        &caspt2::Settings {
            frozen_core: frozen,
            ..caspt2::Settings::default()
        },
    )
    .expect("caspt2");
    let sc = n.strongly_contracted.correction;
    let pc = n.partially_contracted.as_ref().expect("pc").correction;
    let uc = n.uncontracted.as_ref().expect("uc").correction;
    println!(
        "{name}: E_ref {:.8}  SC {sc:.10}  PC {pc:.10}  UC {uc:.10}  SC/UC {:.5}  PC/UC {:.5}  \
         CASPT2 {:.10} ({} functions, {} kept; dense rank {})",
        n.reference_energy,
        sc / uc,
        pc / uc,
        c.correction,
        c.functions,
        c.retained,
        dense.rank,
    );
    close(n.reference_energy, dense.reference, 1e-9, name);
    close(
        uc,
        dense.nevpt2_uncontracted,
        tolerance,
        &format!("{name} UC"),
    );
    close(
        pc,
        dense.nevpt2_contracted,
        tolerance,
        &format!("{name} PC"),
    );
    close(
        c.correction,
        dense.caspt2,
        tolerance,
        &format!("{name} CASPT2"),
    );
    assert_eq!(
        c.retained, dense.rank,
        "{name}: first-order space dimension"
    );
    assert!(
        uc <= pc + 1e-11 && pc <= sc + 1e-11 && sc <= 0.0,
        "{name}: bound"
    );
    (n, c)
}

#[test]
fn the_dense_route_gives_the_same_energies_on_small_molecules() {
    let ctx = Ctx::new();
    let h4 = molecular(&ctx, &molecule(&chain(4, 1.8), 0), "STO-3G");
    let h = hamiltonian(&ctx, &h4);
    let (n, _) = compare(
        &ctx,
        "H4 CAS(2,2)",
        &h,
        &window(1, 2, SINGLET_PAIR),
        SINGLET_PAIR,
        0,
        1e-9,
    );
    // Strong contraction loses little on a system this small.
    let uc = n.uncontracted.expect("uc").correction;
    assert!(n.strongly_contracted.correction / uc > 0.9);

    // A triplet reference: two alpha electrons in the two active orbitals.
    let triplet = Sector { alpha: 2, beta: 0 };
    compare(
        &ctx,
        "H4 triplet CAS(2,2)",
        &h,
        &window(1, 2, triplet),
        triplet,
        0,
        1e-9,
    );

    let mol = lih(&ctx);
    let h = hamiltonian(&ctx, &mol);
    compare(
        &ctx,
        "LiH CAS(2,2)",
        &h,
        &window(1, 2, SINGLET_PAIR),
        SINGLET_PAIR,
        0,
        1e-9,
    );
    compare(
        &ctx,
        "LiH CAS(2,2) frozen 1s",
        &h,
        &window(1, 2, SINGLET_PAIR),
        SINGLET_PAIR,
        1,
        1e-9,
    );
    compare(
        &ctx,
        "LiH CAS(2,3)",
        &h,
        &window(1, 3, SINGLET_PAIR),
        SINGLET_PAIR,
        0,
        1e-9,
    );
}

#[test]
fn the_dense_route_agrees_where_contraction_matters() {
    let ctx = Ctx::new();
    let h6 = molecular(&ctx, &molecule(&chain(6, 1.8), 0), "STO-3G");
    let h = hamiltonian(&ctx, &h6);
    let quartet = Sector { alpha: 2, beta: 2 };
    let t = std::time::Instant::now();
    compare(
        &ctx,
        "H6 CAS(4,4)",
        &h,
        &window(1, 4, quartet),
        quartet,
        0,
        1e-9,
    );
    println!("{:?}", t.elapsed());
    compare(
        &ctx,
        "H6 CAS(2,2)",
        &h,
        &window(2, 2, SINGLET_PAIR),
        SINGLET_PAIR,
        0,
        1e-9,
    );
    println!("{:?}", t.elapsed());
}

#[test]
fn the_uncontracted_energy_is_the_second_derivative_of_the_exact_energy() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&chain(4, 1.8), 0), "STO-3G");
    let h = hamiltonian(&ctx, &mol);
    let space = window(1, 2, SINGLET_PAIR);
    let dense = dense_theory(&h, &space, SINGLET_PAIR, 0, 1e-7);
    let step = 2e-3;
    let energy = |lambda: f64| scaled_ground_energy(&dense, lambda);
    // Richardson-extrapolated central second difference: error O(step⁴).
    let second = |d: f64| (energy(d) - 2.0 * energy(0.0) + energy(-d)) / (d * d);
    let derivative = (4.0 * second(step) - second(2.0 * step)) / 3.0;
    let reference = Reference {
        hamiltonian: &h,
        space: &space,
        sector: SINGLET_PAIR,
    };
    let n = nevpt2::run(&ctx, &reference, &every_variant()).expect("nevpt2");
    let uc = n.uncontracted.expect("uc").correction;
    println!(
        "d2E/dlambda2 / 2 = {:.10}, uncontracted NEVPT2 = {uc:.10}",
        derivative / 2.0
    );
    close(uc, derivative / 2.0, 2e-7, "second derivative");
}

/// A model Hamiltonian in which `H|0⟩` reaches one excitation class only.
///
/// Orbitals are `core`, then two active, then `external`; two active
/// electrons. The one-body part has well-separated core, active and external
/// levels; the two-electron integrals are random inside the active space and
/// in the index pattern of `class`, and zero elsewhere; and the one-body
/// elements between spaces are set so that the core's mean field adds
/// nothing between them, apart from the single-excitation drive the three
/// one-electron classes have.
fn isolating_model(class: Class, core: usize, external: usize, seed: u64) -> ActiveHamiltonian {
    const CORE: usize = 0;
    const ACTIVE: usize = 1;
    const EXTERNAL: usize = 2;
    let n = core + 2 + external;
    let kind = |p: usize| {
        if p < core {
            CORE
        } else if p < core + 2 {
            ACTIVE
        } else {
            EXTERNAL
        }
    };
    let pair = |p: usize, q: usize| (kind(p).min(kind(q)), kind(p).max(kind(q)));
    let (ca, ce, ae, aa) = (
        (CORE, ACTIVE),
        (CORE, EXTERNAL),
        (ACTIVE, EXTERNAL),
        (ACTIVE, ACTIVE),
    );
    let patterns: &[((usize, usize), (usize, usize))] = match class {
        Class::TwoCoreTwoExternal => &[(ce, ce)],
        Class::CoreTwoExternal => &[(ce, ae)],
        Class::TwoCoreExternal => &[(ca, ce)],
        Class::TwoExternal => &[(ae, ae)],
        Class::TwoCore => &[(ca, ca)],
        Class::CoreExternal => &[(ce, aa), (ca, ae)],
        Class::External => &[(aa, ae)],
        Class::Core => &[(ca, aa)],
    };
    let driven = match class {
        Class::CoreExternal => Some(ce),
        Class::External => Some(ae),
        Class::Core => Some(ca),
        _ => None,
    };
    let mut stream = Stream(seed);
    let mut g = vec![0.0; n.pow(4)];
    for p in 0..n {
        for q in 0..=p {
            for r in 0..=p {
                for s in 0..=r {
                    if (r, s) > (p, q) {
                        continue;
                    }
                    let (left, right) = (pair(p, q), pair(r, s));
                    let (first, second) = (left.min(right), left.max(right));
                    let value = 0.15 * stream.next();
                    if (first, second) == (aa, aa) || patterns.contains(&(first, second)) {
                        set_symmetric(&mut g, n, [p, q, r, s], value);
                    }
                }
            }
        }
    }
    let eri = |p: usize, q: usize, r: usize, s: usize| g[((p * n + q) * n + r) * n + s];
    let mut h = Matrix::square(n);
    for p in 0..n {
        let level = match kind(p) {
            CORE => -2.0 - 0.4 * p as f64,
            ACTIVE => -0.6 + 0.25 * (p - core) as f64,
            _ => 1.0 + 0.5 * (p - core - 2) as f64,
        };
        h.set(p, p, level);
        for q in 0..p {
            let fold: f64 = (0..core)
                .map(|i| 2.0 * eri(p, q, i, i) - eri(p, i, i, q))
                .sum();
            let drive = 0.1 * stream.next();
            let value = if pair(p, q) == aa {
                drive
            } else if kind(p) == kind(q) {
                0.0
            } else if driven == Some(pair(p, q)) {
                drive - fold
            } else {
                -fold
            };
            h.set(p, q, value);
            h.set(q, p, value);
        }
    }
    ActiveHamiltonian {
        one_body: h,
        two_body: g,
        core_energy: 0.0,
    }
}

#[test]
fn each_class_alone_carries_the_whole_energy_when_the_others_are_switched_off() {
    let ctx = Ctx::new();
    // The smallest layout with two distinct outer indices of each kind the
    // class has.
    let layouts = [
        (Class::TwoCoreTwoExternal, 2, 2),
        (Class::CoreTwoExternal, 1, 2),
        (Class::TwoCoreExternal, 2, 1),
        (Class::TwoExternal, 0, 2),
        (Class::TwoCore, 2, 0),
        (Class::CoreExternal, 2, 1),
        (Class::External, 0, 2),
        (Class::Core, 2, 0),
    ];
    for (class, core, external) in layouts {
        let h = isolating_model(class, core, external, 17 + class.index() as u64);
        let space = window(core, 2, SINGLET_PAIR);
        let name = format!("only {}", class.label());
        let (n, c) = compare(&ctx, &name, &h, &space, SINGLET_PAIR, 0, 1e-10);
        let pc = n.partially_contracted.expect("pc");
        let uc = n.uncontracted.expect("uc");
        for (label, classes, total) in [
            (
                "SC",
                n.strongly_contracted.classes,
                n.strongly_contracted.correction,
            ),
            ("PC", pc.classes, pc.correction),
            ("UC", uc.classes, uc.correction),
            ("CASPT2", c.classes, c.correction),
        ] {
            assert!(total < -1e-5, "{name} {label}: the class is switched on");
            for other in Class::ALL {
                let expected = if other == class { total } else { 0.0 };
                close(
                    classes[other.index()],
                    expected,
                    1e-13,
                    &format!("{name} {label} {}", other.label()),
                );
            }
        }
    }
}

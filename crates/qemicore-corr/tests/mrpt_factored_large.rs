//! NEVPT2 above the 32 orbitals a determinant word holds.
//!
//! The determinant frame cannot run there, so nothing in this file above
//! that size is compared with it. What stands in for it:
//!
//! - **A realistic size under the ceiling.** Water in cc-pVDZ, 24 orbitals,
//!   where both evaluations run: the same agreement as on the small cases
//!   of `mrpt_factored_agree.rs`.
//! - **A limit that is a theorem.** With no active orbital NEVPT2 is MP2,
//!   compared with `mp2::run` at 41 orbitals.
//! - **Exact additivity with an independent reference for each part.** A
//!   molecule with an active space beside a closed-shell atom it does not
//!   interact with: the energy of the pair, 38 orbitals, must be the
//!   molecule's energy — from the *frame*, at 24 orbitals — plus the atom's
//!   MP2 energy from `mp2::run`, class by class.
//! - **Properties of the theory.** Every class energy is negative and they
//!   add up; `E(UC) ≤ E(PC) ≤ E(SC) ≤ 0`; the energies do not depend on the
//!   orbitals chosen within the core, active and external spaces; and they
//!   are the same bits on one, two and eight threads.

mod cc_support;
mod mrpt_support;

use std::sync::OnceLock;

use cc_support::{Molecular, molecular, molecule, rotated};
use mrpt_support::orbital_hamiltonian;
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{ActiveHamiltonian, ActiveSpace};
use qemicore_corr::casci::Sector;
use qemicore_corr::mp2::{self, Mp2Settings};
use qemicore_corr::mrpt::nevpt2::{self, Evaluation, Nevpt2Result, Variant};
use qemicore_corr::mrpt::{self, Class, Reference};
use qemicore_tensor::dense::Matrix;

/// A converged molecule with its integrals over the SCF orbitals, computed
/// once for the tests that share it.
struct System {
    mol: Molecular,
    h: ActiveHamiltonian,
}

fn water(basis: &str) -> System {
    let ctx = Ctx::new();
    let atoms = [
        ("O", [0.0, -0.143_225_816_552, 0.0]),
        ("H", [1.638_036_840_407, 1.136_548_822_547, 0.0]),
        ("H", [-1.638_036_840_407, 1.136_548_822_547, 0.0]),
    ];
    let mol = molecular(&ctx, &molecule(&atoms, 0), basis);
    let h = orbital_hamiltonian(&ctx, &mol.core, &mol.eri, &mol.coefficients);
    System { mol, h }
}

/// Water in cc-pVDZ: 24 orbitals, within reach of the frame.
fn double_zeta() -> &'static System {
    static SYSTEM: OnceLock<System> = OnceLock::new();
    SYSTEM.get_or_init(|| water("cc-pVDZ"))
}

/// Water in aug-cc-pVDZ: 41 orbitals, beyond it.
fn augmented() -> &'static System {
    static SYSTEM: OnceLock<System> = OnceLock::new();
    SYSTEM.get_or_init(|| water("aug-cc-pVDZ"))
}

fn window(core: usize, active: usize, sector: Sector) -> ActiveSpace {
    ActiveSpace {
        core: (0..core).collect(),
        active: (core..core + active).collect(),
        electrons: sector.alpha + sector.beta,
    }
}

fn settings(evaluation: Evaluation, frozen: usize, uncontracted: bool) -> nevpt2::Settings {
    nevpt2::Settings {
        frozen_core: frozen,
        partially_contracted: true,
        uncontracted,
        evaluation,
        ..nevpt2::Settings::default()
    }
}

fn evaluate(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    space: &ActiveSpace,
    sector: Sector,
    settings: &nevpt2::Settings,
) -> Nevpt2Result {
    let reference = Reference {
        hamiltonian: h,
        space,
        sector,
    };
    nevpt2::run(ctx, &reference, settings).expect("nevpt2")
}

/// The variants a result holds, strongly contracted first.
fn variants(n: &Nevpt2Result) -> Vec<(&'static str, &Variant)> {
    let mut out = vec![("SC", &n.strongly_contracted)];
    out.extend(n.partially_contracted.as_ref().map(|v| ("PC", v)));
    out.extend(n.uncontracted.as_ref().map(|v| ("UC", v)));
    out
}

/// What must hold of any NEVPT2 result whatever the molecule: negative
/// class energies that add up, the variational order of the contractions,
/// positive denominators and a reference weight below one.
fn consistent(n: &Nevpt2Result, name: &str) {
    let list = variants(n);
    for (label, variant) in &list {
        assert!(
            variant.classes.iter().all(|&e| e <= 0.0),
            "{name} {label}: a positive class energy in {:?}",
            variant.classes
        );
        let sum: f64 = variant.classes.iter().sum();
        assert!(
            (sum - variant.correction).abs() < 1e-12,
            "{name} {label}: classes sum to {sum}, not {}",
            variant.correction
        );
        assert!(
            (variant.total - (n.reference_energy + variant.correction)).abs() < 1e-10,
            "{name} {label}: total"
        );
        assert!(variant.correction < -1e-3, "{name} {label}");
        assert!(variant.smallest_denominator.expect("gap") > 0.0);
        assert!(variant.reference_weight > 0.5 && variant.reference_weight < 1.0);
        let weight = 1.0 / (1.0 + variant.first_order_norm);
        assert!((variant.reference_weight - weight).abs() < 1e-15);
    }
    // Each first-order space contains the next one.
    for pair in list.windows(2) {
        let ((upper_label, upper), (lower_label, lower)) = (pair[0], pair[1]);
        assert!(
            lower.correction <= upper.correction + 1e-12,
            "{name}: {lower_label} {} above {upper_label} {}",
            lower.correction,
            upper.correction
        );
        for class in Class::ALL {
            assert!(
                lower.classes[class.index()] <= upper.classes[class.index()] + 1e-12,
                "{name}: {lower_label} above {upper_label} in {}",
                class.label()
            );
        }
    }
    assert!(n.reference_residual_norm < 1e-9);
    assert!(n.perturbers > 0 && n.support > 0);
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: {actual} against {expected}, difference {:e}",
        actual - expected
    );
}

fn report(name: &str, orbitals: usize, n: &Nevpt2Result, elapsed: std::time::Duration) {
    let list: Vec<String> = variants(n)
        .iter()
        .map(|(label, variant)| format!("{label} {:.10}", variant.correction))
        .collect();
    println!(
        "{name}, {orbitals} orbitals: {} in {elapsed:.2?}; support {}, {} perturbers, smallest \
         denominator {:.4}; SC by class {:?}",
        list.join("  "),
        n.support,
        n.perturbers,
        n.strongly_contracted.smallest_denominator.expect("gap"),
        n.strongly_contracted.classes
    );
}

#[test]
fn water_in_a_double_zeta_basis_agrees_with_the_frame() {
    let ctx = Ctx::new();
    let System { mol, h } = double_zeta();
    assert_eq!(mol.nmo(), 24);
    let sector = Sector { alpha: 2, beta: 2 };
    let space = window(3, 4, sector);
    let clock = std::time::Instant::now();
    let new = evaluate(
        &ctx,
        h,
        &space,
        sector,
        &settings(Evaluation::Factored, 1, true),
    );
    let factored = clock.elapsed();
    report("H2O/cc-pVDZ CAS(4,4), 1s frozen", 24, &new, factored);
    let clock = std::time::Instant::now();
    let old = evaluate(
        &ctx,
        h,
        &space,
        sector,
        &settings(Evaluation::Frame, 1, true),
    );
    println!("the frame takes {:.2?}", clock.elapsed());
    consistent(&new, "H2O/cc-pVDZ");
    for ((label, new), (_, old)) in variants(&new).into_iter().zip(variants(&old)) {
        let tolerance = if label == "PC" { 1e-9 } else { 1e-10 };
        close(new.correction, old.correction, tolerance, label);
        close(new.first_order_norm, old.first_order_norm, tolerance, label);
        close(new.reference_weight, old.reference_weight, tolerance, label);
        close(
            new.smallest_denominator.expect("gap"),
            old.smallest_denominator.expect("gap"),
            1e-9,
            label,
        );
        for class in Class::ALL {
            close(
                new.classes[class.index()],
                old.classes[class.index()],
                tolerance,
                &format!("{label} {}", class.label()),
            );
        }
    }
    assert_eq!(
        (
            new.perturbers,
            new.support,
            new.contracted_functions,
            new.discarded_functions
        ),
        (
            old.perturbers,
            old.support,
            old.contracted_functions,
            old.discarded_functions
        )
    );
}

#[test]
fn water_in_an_augmented_basis_runs_where_the_frame_refuses() {
    let ctx = Ctx::new();
    let System { mol, h } = augmented();
    let n = mol.nmo();
    assert_eq!(n, 41);
    let sector = Sector { alpha: 2, beta: 2 };
    let space = window(3, 4, sector);
    let reference = Reference {
        hamiltonian: h,
        space: &space,
        sector,
    };
    let refused = nevpt2::run(&ctx, &reference, &settings(Evaluation::Frame, 1, true));
    assert!(
        refused.is_err(),
        "the frame holds {} orbitals",
        mrpt::FRAME_ORBITALS
    );

    let all = settings(Evaluation::Factored, 1, true);
    let clock = std::time::Instant::now();
    let base = evaluate(&ctx, h, &space, sector, &all);
    report(
        "H2O/aug-cc-pVDZ CAS(4,4), 1s frozen",
        n,
        &base,
        clock.elapsed(),
    );
    consistent(&base, "H2O/aug-cc-pVDZ CAS(4,4)");
    assert!(base.strongly_contracted.classes.iter().all(|&e| e < -1e-5));
    assert!(base.support > mrpt::MAX_SUPPORT / 64);

    // The same bits on any number of threads.
    let bits = |n: &Nevpt2Result| -> Vec<u64> {
        variants(n)
            .iter()
            .flat_map(|(_, variant)| {
                let mut bits = vec![
                    variant.correction.to_bits(),
                    variant.first_order_norm.to_bits(),
                    variant.smallest_denominator.expect("gap").to_bits(),
                ];
                bits.extend(variant.classes.iter().map(|e| e.to_bits()));
                bits
            })
            .collect()
    };
    for threads in [1, 2, 8] {
        let again = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| evaluate(&ctx, h, &space, sector, &all));
        assert_eq!(bits(&again), bits(&base), "{threads} threads");
    }

    // Six electrons in six orbitals: sectors of up to 400 determinants.
    let triple = Sector { alpha: 3, beta: 3 };
    let larger = window(2, 6, triple);
    let clock = std::time::Instant::now();
    let six = evaluate(
        &ctx,
        h,
        &larger,
        triple,
        &settings(Evaluation::Factored, 1, false),
    );
    report(
        "H2O/aug-cc-pVDZ CAS(6,6), 1s frozen",
        n,
        &six,
        clock.elapsed(),
    );
    consistent(&six, "H2O/aug-cc-pVDZ CAS(6,6)");
    assert!(six.discarded_functions > 0);
}

#[test]
fn the_energies_do_not_depend_on_the_orbitals_inside_each_space() {
    let ctx = Ctx::new();
    let System { mol, h } = augmented();
    let sector = Sector { alpha: 2, beta: 2 };
    let space = window(3, 4, sector);
    let all = settings(Evaluation::Factored, 1, true);
    let base = evaluate(&ctx, h, &space, sector, &all);

    // Orbitals mixed inside the correlated core and inside the external
    // space: the same energies in all three contractions. Water has no
    // degenerate orbitals, so the strongly contracted energy is included.
    let same = |turned: &Nevpt2Result, base: &Nevpt2Result, skip: &str, what: &str| {
        for ((label, new), (_, old)) in variants(turned).into_iter().zip(variants(base)) {
            if label == skip {
                continue;
            }
            close(
                new.correction,
                old.correction,
                1e-9,
                &format!("{what} {label}"),
            );
            for class in Class::ALL {
                close(
                    new.classes[class.index()],
                    old.classes[class.index()],
                    1e-9,
                    &format!("{what} {label} {}", class.label()),
                );
            }
        }
    };
    let at = |coefficients: &Matrix<f64>, settings: &nevpt2::Settings| {
        let turned = orbital_hamiltonian(&ctx, &mol.core, &mol.eri, coefficients);
        evaluate(&ctx, &turned, &space, sector, settings)
    };
    let outside = rotated(&rotated(&mol.coefficients, 1, 2, 0.61), 11, 29, 0.27);
    same(&at(&outside, &all), &base, "", "core and external rotation");

    // Orbitals mixed inside the active space, an occupied one with an empty
    // one. The strongly contracted and uncontracted energies do not move.
    // The partially contracted one is invariant as a theory, and is here
    // once the overlap threshold is small enough to discard exact linear
    // dependence only; at the default threshold the mixed orbitals lose
    // directions the canonical ones keep, and what that costs is printed.
    let inside = rotated(&mol.coefficients, 4, 6, -0.9);
    let turned = at(&inside, &all);
    same(&turned, &base, "PC", "active rotation");
    let exact = nevpt2::Settings {
        overlap_threshold: 1e-13,
        uncontracted: false,
        ..all
    };
    same(
        &at(&inside, &exact),
        &evaluate(&ctx, h, &space, sector, &exact),
        "",
        "active rotation, threshold 1e-13",
    );
    let (kept, mixed) = (
        base.partially_contracted.as_ref().expect("pc"),
        turned.partially_contracted.as_ref().expect("pc"),
    );
    println!(
        "PC at the default overlap threshold: {:.12} in canonical active orbitals ({} functions \
         discarded), {:.12} in mixed ones ({} discarded): {:.1e} Eh",
        kept.correction,
        base.discarded_functions,
        mixed.correction,
        turned.discarded_functions,
        mixed.correction - kept.correction
    );
    assert!(turned.discarded_functions > base.discarded_functions);
    assert!(mixed.correction >= kept.correction - 1e-12);
    assert!(mixed.correction - kept.correction < 1e-5);

    // A rotation between the spaces changes the reference and the energy.
    let across = rotated(&mol.coefficients, 2, 3, 0.2);
    let across = orbital_hamiltonian(&ctx, &mol.core, &mol.eri, &across);
    let across = evaluate(
        &ctx,
        &across,
        &space,
        sector,
        &settings(Evaluation::Factored, 1, false),
    );
    assert!(
        (across.strongly_contracted.correction - base.strongly_contracted.correction).abs() > 1e-5
    );
}

#[test]
fn with_no_active_orbital_it_is_mp2_in_forty_one_orbitals() {
    let ctx = Ctx::new();
    let System { mol, h } = augmented();
    let sector = Sector { alpha: 0, beta: 0 };
    let space = window(mol.occupied, 0, sector);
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
        let n = evaluate(
            &ctx,
            h,
            &space,
            sector,
            &settings(Evaluation::Factored, frozen, true),
        );
        close(n.reference_energy, mol.scf_electronic, 1e-9, "RHF energy");
        for (label, variant) in variants(&n) {
            let what = format!("{label}, {frozen} frozen");
            close(variant.correction, expected.correlation, 1e-10, &what);
            close(variant.classes[0], expected.correlation, 1e-10, &what);
            // The single excitations vanish by Brillouin's theorem.
            assert!(
                variant.classes[1..].iter().all(|e| e.abs() < 1e-14),
                "{what}"
            );
        }
        println!(
            "H2O/aug-cc-pVDZ, {frozen} frozen: MP2 {:.10}, NEVPT2 without an active space {:.10}",
            expected.correlation, n.strongly_contracted.correction
        );
    }
}

/// Two systems that do not interact at all: every integral with indices on
/// both is zero. The first keeps its partition; every occupied orbital of
/// the second is core and the rest external.
fn beside(
    h: &ActiveHamiltonian,
    space: &ActiveSpace,
    spectator: &ActiveHamiltonian,
    occupied: usize,
) -> (ActiveHamiltonian, ActiveSpace) {
    let (na, nb) = (h.one_body.rows(), spectator.one_body.rows());
    let n = na + nb;
    let mut one_body = Matrix::square(n);
    let mut two_body = vec![0.0; n.pow(4)];
    for (part, offset, size) in [(h, 0, na), (spectator, na, nb)] {
        for p in 0..size {
            for q in 0..size {
                one_body.set(offset + p, offset + q, part.one_body.get(p, q));
                for r in 0..size {
                    for s in 0..size {
                        two_body
                            [(((offset + p) * n + offset + q) * n + offset + r) * n + offset + s] =
                            part.two_body[((p * size + q) * size + r) * size + s];
                    }
                }
            }
        }
    }
    let mut core = space.core.clone();
    core.extend(na..na + occupied);
    (
        ActiveHamiltonian {
            one_body,
            two_body,
            core_energy: 0.0,
        },
        ActiveSpace {
            core,
            active: space.active.clone(),
            electrons: space.electrons,
        },
    )
}

#[test]
fn a_closed_shell_spectator_adds_exactly_its_mp2_energy() {
    let ctx = Ctx::new();
    let System { h, .. } = double_zeta();
    let sector = Sector { alpha: 2, beta: 2 };
    let space = window(3, 4, sector);
    // The molecule alone, by the frame: 24 orbitals.
    let alone = evaluate(
        &ctx,
        h,
        &space,
        sector,
        &settings(Evaluation::Frame, 1, true),
    );

    let neon = molecular(&ctx, &molecule(&[("Ne", [0.0; 3])], 0), "cc-pVDZ");
    let atom = orbital_hamiltonian(&ctx, &neon.core, &neon.eri, &neon.coefficients);
    let expected = mp2::run(
        &ctx,
        &neon.eri,
        &neon.coefficients,
        &neon.orbital_energies,
        neon.occupied,
        Mp2Settings {
            frozen_core: Some(0),
            ..Mp2Settings::default()
        },
    )
    .expect("mp2")
    .correlation;

    let (pair, together) = beside(h, &space, &atom, neon.occupied);
    let orbitals = pair.one_body.rows();
    assert_eq!(orbitals, 38);
    let clock = std::time::Instant::now();
    let both = evaluate(
        &ctx,
        &pair,
        &together,
        sector,
        &settings(Evaluation::Factored, 1, true),
    );
    report(
        "H2O CAS(4,4) beside Ne, cc-pVDZ",
        orbitals,
        &both,
        clock.elapsed(),
    );
    println!(
        "Ne MP2 {expected:.10}; H2O alone SC {:.10}",
        alone.strongly_contracted.correction
    );
    close(
        both.reference_energy,
        alone.reference_energy + neon.scf_electronic,
        1e-8,
        "reference energy",
    );
    for ((label, pair), (_, molecule)) in variants(&both).into_iter().zip(variants(&alone)) {
        let tolerance = if label == "PC" { 1e-9 } else { 1e-10 };
        close(
            pair.correction,
            molecule.correction + expected,
            tolerance,
            label,
        );
        // The atom has no active orbital: everything it adds is two core
        // electrons to two external orbitals.
        for class in Class::ALL {
            let atom = if class == Class::TwoCoreTwoExternal {
                expected
            } else {
                0.0
            };
            close(
                pair.classes[class.index()],
                molecule.classes[class.index()] + atom,
                tolerance,
                &format!("{label} {}", class.label()),
            );
        }
    }
}

#[test]
fn hydrogen_cyanide_with_its_pi_space_active_and_degenerate_inactive_orbitals() {
    let ctx = Ctx::new();
    let atoms = [
        ("H", [0.0; 3]),
        ("C", [0.0, 0.0, 2.0125]),
        ("N", [0.0, 0.0, 4.1915]),
    ];
    let mol = molecular(&ctx, &molecule(&atoms, 0), "cc-pVDZ");
    let n = mol.nmo();
    assert_eq!((n, mol.occupied), (33, 7));
    // The two bonding and the two antibonding pi orbitals: the highest
    // occupied pair, and the pair above the lowest empty orbital, which is
    // sigma and stays external. The active orbitals are not contiguous.
    let e = &mol.orbital_energies;
    assert!(
        (e[5] - e[6]).abs() < 1e-7 && (e[8] - e[9]).abs() < 1e-7,
        "{:?}",
        &e[..12]
    );
    assert!(e[5] - e[4] > 1e-2 && e[8] - e[7] > 1e-3 && e[10] - e[9] > 1e-2);
    let h = orbital_hamiltonian(&ctx, &mol.core, &mol.eri, &mol.coefficients);
    let sector = Sector { alpha: 2, beta: 2 };
    let space = ActiveSpace {
        core: (0..5).collect(),
        active: vec![5, 6, 8, 9],
        electrons: 4,
    };
    let all = settings(Evaluation::Factored, 2, true);
    let clock = std::time::Instant::now();
    let base = evaluate(&ctx, &h, &space, sector, &all);
    report(
        "HCN/cc-pVDZ CAS(4,4), two 1s frozen",
        n,
        &base,
        clock.elapsed(),
    );
    consistent(&base, "HCN/cc-pVDZ");
    let reference = Reference {
        hamiltonian: &h,
        space: &space,
        sector,
    };
    assert!(nevpt2::run(&ctx, &reference, &settings(Evaluation::Frame, 2, true)).is_err());

    // The external space of a linear molecule has degenerate pairs, where
    // semicanonical orbitals are not unique. The partially contracted and
    // uncontracted energies are invariant all the same; the strongly
    // contracted one is defined by the orbitals the rotation settles on, so
    // it is printed and not asserted.
    let pair = (10..n - 1)
        .find(|&p| (e[p] - e[p + 1]).abs() < 1e-7)
        .expect("a degenerate external pair");
    let mixed = rotated(&rotated(&mol.coefficients, 2, 4, -0.4), pair, pair + 1, 0.8);
    let turned = orbital_hamiltonian(&ctx, &mol.core, &mol.eri, &mixed);
    let turned = evaluate(&ctx, &turned, &space, sector, &all);
    for (new, old) in [
        (&turned.partially_contracted, &base.partially_contracted),
        (&turned.uncontracted, &base.uncontracted),
    ] {
        let (new, old) = (
            new.as_ref().expect("variant"),
            old.as_ref().expect("variant"),
        );
        close(new.correction, old.correction, 1e-9, "rotated");
    }
    let (kept, moved) = (
        base.strongly_contracted.correction,
        turned.strongly_contracted.correction,
    );
    println!(
        "strongly contracted in the supplied orbitals {kept:.12}, with a degenerate external \
         pair mixed {moved:.12}: {:.1e} Eh",
        moved - kept
    );
    assert!((moved - kept).abs() < 1e-4);
}

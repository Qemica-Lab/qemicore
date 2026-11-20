//! The unrestricted methods on a closed shell against the closed-shell ones.
//!
//! A closed-shell determinant handed to the unrestricted code with the same
//! orbitals for both spins must give the closed-shell answer. The two
//! implementations share the DIIS routine and the dense contraction, and
//! nothing else: one is the spin-adapted equations over spatial orbitals in
//! chemists' notation, the other the spin-orbital equations over
//! antisymmetrised integrals in spin blocks; they sort their integrals, build
//! their Fock matrices and sum their triples separately. Agreement at `1e-9`
//! Eh in the energy — and in the amplitudes, after the unrestricted ones are
//! spin-adapted — therefore checks every term of each against the other,
//! and the closed-shell code is itself pinned to full CI and to published
//! values in `cc_exact.rs` and `cc_published.rs`.
//!
//! The comparison is made for canonical Hartree–Fock orbitals and for
//! orbitals that are not: mixed within the occupied space, where the Fock
//! matrix stops being diagonal, and between occupied and virtual, where its
//! occupied–virtual block stops being zero. The second is what a restricted
//! open-shell reference looks like to these equations.

mod cc_support;

use cc_support::{Molecular, molecular, molecule, rotated, tight};
use qemicore_common::ctx::Ctx;
use qemicore_corr::cc::unrestricted::{self, ccsd as uccsd, triples as utriples};
use qemicore_corr::cc::{self, CcsdSettings, ccsd, triples};
use qemicore_tensor::dense::Matrix;

/// Agreement required between the two implementations' energies, in Hartree.
const TOL: f64 = 1e-9;

/// Agreement required between amplitudes: both sets are converged to a
/// residual of `1e-10` Eh, which bounds an amplitude to a few times that
/// over the smallest denominator.
const AMPLITUDE_TOL: f64 = 1e-8;

fn water() -> [(&'static str, [f64; 3]); 3] {
    [
        ("O", [0.0, -0.143_225_816_552, 0.0]),
        ("H", [1.638_036_840_407, 1.136_548_822_547, 0.0]),
        ("H", [-1.638_036_840_407, 1.136_548_822_547, 0.0]),
    ]
}

/// Both implementations on one determinant; returns the unrestricted result
/// after every comparison that does not need canonical orbitals.
fn compare_ccsd(
    ctx: &Ctx,
    name: &str,
    mol: &Molecular,
    coefficients: &Matrix<f64>,
    frozen_core: Option<usize>,
) -> (cc::CcsdResult, unrestricted::UccsdResult) {
    let settings = CcsdSettings {
        frozen_core,
        ..tight()
    };
    let closed_reference = mol.reference_with(coefficients);
    let open_reference = unrestricted::Reference::from_restricted(&closed_reference);
    let closed = ccsd::run(ctx, &closed_reference, settings).expect("closed-shell CCSD");
    let open = uccsd::run(ctx, &open_reference, settings).expect("UCCSD");
    println!(
        "{name} frozen {frozen_core:?}: o={} v={}  RCCSD {:.12}  UCCSD - RCCSD {:+.2e}  \
         iterations {} / {}  T1 {:.6} / {:.6}",
        closed.active_occupied,
        closed.virtuals,
        closed.correlation,
        open.correlation - closed.correlation,
        closed.iterations,
        open.iterations,
        closed.t1_diagnostic,
        open.t1_diagnostic
    );
    let (o, v) = (closed.active_occupied, closed.virtuals);
    assert_eq!((open.active_occupied, open.virtuals), ([o, o], [v, v]));
    assert_eq!(open.frozen_core, closed.frozen_core);
    assert!(closed.correlation < -1e-3, "{name}: nothing to compare");
    assert!(
        (open.correlation - closed.correlation).abs() < TOL,
        "{name}: {} vs {}",
        open.correlation,
        closed.correlation
    );
    // One determinant, two Fock builds.
    assert!((open.reference_energy - closed.reference_energy).abs() < 1e-10);
    assert!((open.brillouin_violation - closed.brillouin_violation).abs() < 1e-10);
    assert!((open.off_diagonal_fock - closed.off_diagonal_fock).abs() < 1e-10);
    assert_eq!(open.canonical, closed.canonical);
    // The first-order energy: MP2 when the reference is canonical.
    match (open.mp2_correlation, closed.mp2_correlation) {
        (Some(open), Some(closed)) => assert!((open - closed).abs() < 1e-11),
        (None, None) => {}
        other => panic!("{name}: {other:?}"),
    }
    assert!((open.history[0].correlation - closed.history[0].correlation).abs() < 1e-11);
    // The unrestricted diagnostic reduces to the closed-shell one.
    assert!((open.t1_diagnostic - closed.t1_diagnostic).abs() < AMPLITUDE_TOL);
    // A closed shell is a singlet, as a determinant and as a wavefunction.
    assert_eq!(open.s_squared_exact.to_bits(), 0.0_f64.to_bits());
    assert!(open.s_squared_reference.abs() < 1e-10);
    assert!(open.s_squared_projected.abs() < 1e-10);

    // Singles: both spin blocks are the spin-adapted amplitudes.
    let mut worst = 0.0_f64;
    for spin in 0..2 {
        for (x, y) in open.t1[spin].iter().zip(&closed.t1) {
            worst = worst.max((x - y).abs());
        }
    }
    // Doubles: the opposite-spin block is the spin-adapted amplitude, and
    // the same-spin block its antisymmetrised form t_ij^ab − t_ij^ba.
    let spatial = |i: usize, j: usize, a: usize, b: usize| closed.t2[((i * o + j) * v + a) * v + b];
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let index = ((i * o + j) * v + a) * v + b;
                    worst = worst.max((open.t2_opposite_spin[index] - spatial(i, j, a, b)).abs());
                    let same = spatial(i, j, a, b) - spatial(i, j, b, a);
                    for spin in 0..2 {
                        worst = worst.max((open.t2_same_spin[spin][index] - same).abs());
                    }
                }
            }
        }
    }
    println!("    largest amplitude difference {worst:.2e}");
    assert!(
        worst < AMPLITUDE_TOL,
        "{name}: amplitudes differ by {worst:e}"
    );
    (closed, open)
}

/// The triples of both implementations on a canonical determinant.
fn compare_triples(
    ctx: &Ctx,
    name: &str,
    mol: &Molecular,
    closed: &cc::CcsdResult,
    open: &unrestricted::UccsdResult,
) {
    let closed_reference = mol.reference();
    let open_reference = unrestricted::Reference::from_restricted(&closed_reference);
    let closed_t = triples::run(ctx, &closed_reference, closed).expect("closed-shell (T)");
    let open_t = utriples::run(ctx, &open_reference, open).expect("unrestricted (T)");
    println!(
        "    (T) {:.12e}  unrestricted - closed {:+.2e}  by spin case {:?}  triples {:?}",
        closed_t.correction,
        open_t.correction - closed_t.correction,
        open_t.by_spin_case,
        open_t.triples
    );
    assert!(closed_t.correction < -1e-6, "{name}: no triples to compare");
    assert!(
        (open_t.correction - closed_t.correction).abs() < TOL,
        "{name}: {} vs {}",
        open_t.correction,
        closed_t.correction
    );
    assert!((open_t.correlation - closed_t.correlation).abs() < 2.0 * TOL);
    assert_eq!(open_t.frozen_core, closed_t.frozen_core);
    // Exchanging the spins of a closed shell changes nothing.
    let [aaa, aab, abb, bbb] = open_t.by_spin_case;
    assert!((aaa - bbb).abs() < 1e-13 && (aab - abb).abs() < 1e-13);
    assert!(((aaa + aab + abb + bbb) - open_t.correction).abs() < 1e-15);
    assert_eq!(open_t.triples[0], open_t.triples[3]);
    assert_eq!(open_t.triples[1], open_t.triples[2]);
    // Every unordered triple of the 2o occupied spin orbitals.
    let n = 2 * closed.active_occupied;
    assert_eq!(
        open_t.triples.iter().sum::<usize>(),
        n * n.saturating_sub(1) * n.saturating_sub(2) / 6
    );
}

/// Water, nitrogen and lithium hydride at canonical Hartree–Fock orbitals,
/// all-electron and with a frozen core: energies, first-order energies,
/// diagnostics, amplitudes and triples.
#[test]
fn a_closed_shell_gives_the_closed_shell_energies_and_amplitudes() {
    let ctx = Ctx::new();
    let nitrogen = [("N", [0.0; 3]), ("N", [0.0, 0.0, 2.074])];
    let lithium_hydride = [("Li", [0.0; 3]), ("H", [0.0, 0.0, 3.015])];
    for (name, atoms, basis, frozen) in [
        ("H2O/STO-3G", &water()[..], "STO-3G", 1),
        ("N2/STO-3G", &nitrogen[..], "STO-3G", 2),
        ("LiH/6-31G", &lithium_hydride[..], "6-31G", 1),
    ] {
        let mol = molecular(&ctx, &molecule(atoms, 0), basis);
        for frozen_core in [None, Some(frozen)] {
            let (closed, open) = compare_ccsd(&ctx, name, &mol, &mol.coefficients, frozen_core);
            assert!(open.canonical);
            assert_eq!(open.history.len(), open.iterations as usize + 1);
            // LiH with its core frozen has one valence pair: two correlated
            // electrons of opposite spin, no triple excitation at all.
            if closed.active_occupied > 1 {
                compare_triples(&ctx, name, &mol, &closed, &open);
            } else {
                let reference = unrestricted::Reference::from_restricted(&mol.reference());
                let t = utriples::run(&ctx, &reference, &open).expect("(T)");
                assert_eq!(t.correction.to_bits(), 0.0_f64.to_bits());
                assert_eq!(t.triples, [0; 4]);
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// Orbitals that are not canonical, and orbitals that are not Hartree–Fock:
/// the closed-shell code keeps every Fock term and so does this one, and
/// they agree term for term where the terms that vanish for a UHF reference
/// are all alive.
#[test]
fn a_closed_shell_that_is_not_canonical_hartree_fock_agrees_too() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&water(), 0), "STO-3G");
    let canonical = uccsd::run(
        &ctx,
        &unrestricted::Reference::from_restricted(&mol.reference()),
        tight(),
    )
    .expect("UCCSD");

    // Occupied orbitals mixed among themselves, then virtuals: the same
    // determinant, so the same energy as the canonical one as well.
    for (p, q, angle) in [(1, 2, 0.3), (5, 6, -0.4)] {
        let orbitals = rotated(&mol.coefficients, p, q, angle);
        let (_, open) = compare_ccsd(&ctx, "H2O rotated within a space", &mol, &orbitals, None);
        assert!(open.off_diagonal_fock > 1e-2 && open.brillouin_violation < 1e-8);
        assert!(!open.canonical && open.mp2_correlation.is_none());
        assert!((open.correlation - canonical.correlation).abs() < TOL);
    }

    // An occupied orbital mixed with a virtual one: another determinant,
    // with a non-zero occupied-virtual Fock block and large singles.
    for (p, q, angle, frozen_core) in [(4, 5, 0.05, None), (3, 6, -0.08, Some(1))] {
        let orbitals = rotated(&mol.coefficients, p, q, angle);
        let (closed, open) =
            compare_ccsd(&ctx, "H2O off Hartree-Fock", &mol, &orbitals, frozen_core);
        assert!(open.brillouin_violation > 1e-3);
        assert!(open.reference_energy > mol.scf_electronic + 1e-4);
        assert!(open.t1_diagnostic > 2.0 * canonical.t1_diagnostic);
        assert!(!open.canonical);
        // The triples formula does not apply, and both implementations say
        // so rather than evaluate it with terms missing.
        let closed_reference = mol.reference_with(&orbitals);
        assert_eq!(
            triples::run(&ctx, &closed_reference, &closed)
                .expect_err("closed-shell (T)")
                .code(),
            "UNSUPPORTED"
        );
        assert_eq!(
            utriples::run(
                &ctx,
                &unrestricted::Reference::from_restricted(&closed_reference),
                &open
            )
            .expect_err("unrestricted (T)")
            .code(),
            "UNSUPPORTED"
        );
    }

    // Different rotations for the two spins: no closed-shell counterpart
    // any more, but still the same determinant and the same energy when each
    // rotation stays inside its own occupied or virtual space.
    let alpha = rotated(&mol.coefficients, 0, 3, 0.7);
    let beta = rotated(&rotated(&mol.coefficients, 5, 6, 1.1), 2, 4, -0.2);
    let closed_reference = mol.reference();
    let mut reference = unrestricted::Reference::from_restricted(&closed_reference);
    reference.alpha.coefficients = &alpha;
    reference.beta.coefficients = &beta;
    let mixed = uccsd::run(&ctx, &reference, tight()).expect("UCCSD");
    println!(
        "spin-dependent rotation: UCCSD - canonical {:+.2e}, off-diagonal Fock {:.3}",
        mixed.correlation - canonical.correlation,
        mixed.off_diagonal_fock
    );
    assert!(mixed.off_diagonal_fock > 1e-2 && !mixed.canonical);
    assert!((mixed.correlation - canonical.correlation).abs() < TOL);
    assert!((mixed.reference_energy - canonical.reference_energy).abs() < 1e-10);
    assert!(mixed.s_squared_reference.abs() < 1e-10);
    assert_eq!(ctx.memory().used(), 0);
}

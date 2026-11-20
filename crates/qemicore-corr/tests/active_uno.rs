//! The UNO criterion on converged UHF determinants.
//!
//! The unit tests of `active/uno.rs` hold the natural occupations to closed
//! forms on constructed determinants. Here the determinants are the SCF's:
//! a symmetry-broken singlet reached by following the instability of a
//! stretched bond, a singlet that has nothing to break, and a doublet. For
//! each, `⟨S²⟩` recomputed from the natural occupations alone must be the
//! SCF's own, the trace must be the electron count, and the selection must
//! be the one the occupations dictate.

mod ucc_support;

use qemicore_common::ctx::Ctx;
use qemicore_corr::active::uno::{self, UNO_OCCUPATION, UhfNaturalOrbitals};
use ucc_support::{Open, molecule, unrestricted};

fn naturals(ctx: &Ctx, open: &Open) -> UhfNaturalOrbitals {
    let found = uno::uhf_natural_orbitals(
        ctx,
        &open.overlap,
        &open.coefficients[0],
        &open.coefficients[1],
        open.occupied[0],
        open.occupied[1],
    )
    .expect("natural orbitals");
    let electrons: f64 = found.occupations.iter().sum();
    assert!((electrons - (open.occupied[0] + open.occupied[1]) as f64).abs() < 1e-9);
    assert!(found.occupations.windows(2).all(|w| w[0] >= w[1]));
    assert!(
        (found.spin_squared() - open.s_squared).abs() < 1e-8,
        "<S^2> from the occupations {} against the SCF's {}",
        found.spin_squared(),
        open.s_squared
    );
    // The naturals are orthonormal in the overlap.
    let metric = open.overlap.matmul(&found.coefficients).expect("metric");
    let gram = found
        .coefficients
        .transpose()
        .matmul(&metric)
        .expect("gram");
    for p in 0..gram.rows() {
        for q in 0..gram.cols() {
            assert!((gram.get(p, q) - f64::from(u8::from(p == q))).abs() < 1e-9);
        }
    }
    found
}

#[test]
fn a_stretched_bond_breaks_symmetry_and_its_pair_is_the_active_space() {
    let ctx = Ctx::new();
    let stretched = molecule(&[("H", [0.0; 3]), ("H", [0.0, 0.0, 4.0])], 0, 1);
    let broken = unrestricted(&ctx, &stretched, "6-31G", true);
    assert!(
        broken.s_squared > 0.5,
        "the determinant must have broken symmetry"
    );
    let natural = naturals(&ctx, &broken);
    println!(
        "H2 at 4.0 bohr, 6-31G, <S^2> {:.6}: occupations {:?}",
        broken.s_squared, natural.occupations
    );
    // One pair, split almost evenly; nothing else is occupied.
    assert!(natural.occupations[0] < 1.9 && natural.occupations[1] > 0.1);
    assert!((natural.occupations[0] + natural.occupations[1] - 2.0).abs() < 1e-9);
    let window = uno::by_uno(&natural, UNO_OCCUPATION).expect("selection");
    assert!(window.space.core.is_empty());
    assert_eq!(window.space.active, [0, 1]);
    assert_eq!(
        (window.space.electrons, window.alpha, window.beta),
        (2, 1, 1)
    );
    let gate =
        uno::selection_gate(&natural.occupations, &window.space, UNO_OCCUPATION).expect("gate");
    assert!(gate.passed && gate.excluded_electrons < 1e-9);

    // Near equilibrium the same molecule has nothing to break: every
    // occupation is 2 or 0, and the criterion says so.
    let bound = molecule(&[("H", [0.0; 3]), ("H", [0.0, 0.0, 1.4])], 0, 1);
    let closed = unrestricted(&ctx, &bound, "6-31G", true);
    assert!(closed.s_squared.abs() < 1e-8);
    let natural = naturals(&ctx, &closed);
    assert!((natural.occupations[0] - 2.0).abs() < 1e-9);
    assert_eq!(
        uno::by_uno(&natural, UNO_OCCUPATION).unwrap_err().code(),
        "NUMERIC"
    );
}

#[test]
fn a_doublet_selects_its_open_shell_and_the_gate_reports_the_polarisation() {
    let ctx = Ctx::new();
    let radical = molecule(&[("O", [0.0; 3]), ("H", [0.0, 0.0, 1.83])], 0, 2);
    let open = unrestricted(&ctx, &radical, "6-31G", false);
    let natural = naturals(&ctx, &open);
    println!(
        "OH, 6-31G, <S^2> {:.6}: occupations {:?}",
        open.s_squared, natural.occupations
    );
    let window = uno::by_uno(&natural, UNO_OCCUPATION).expect("selection");
    // Four pairs and the singly occupied orbital: spin polarisation moves
    // the pairs' occupations off 2 by far less than the threshold.
    assert_eq!(window.space.core, [0, 1, 2, 3]);
    assert_eq!(window.space.active, [4]);
    assert_eq!((window.alpha, window.beta), (1, 0));
    assert!((natural.occupations[4] - 1.0).abs() < 1e-9);
    let gate =
        uno::selection_gate(&natural.occupations, &window.space, UNO_OCCUPATION).expect("gate");
    assert!(gate.passed);
    // The contamination is carried by the orbitals left out, and the gate
    // measures it: <S²> − 3/4 = ½ Σ n(2 − n) over them, to second order
    // their summed distance from an integer filling.
    let (_, worst) = gate.worst_excluded.expect("orbitals left out");
    assert!(worst > 0.0 && worst < UNO_OCCUPATION);
    assert!(gate.excluded_electrons > 0.0 && gate.excluded_electrons < 0.05);
    let contamination: f64 = natural
        .occupations
        .iter()
        .enumerate()
        .filter(|(k, _)| *k != 4)
        .map(|(_, n)| 0.5 * n * (2.0 - n))
        .sum();
    assert!((open.s_squared - 0.75 - contamination).abs() < 1e-8);
}

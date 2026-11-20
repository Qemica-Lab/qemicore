//! MP2 against pyscf.
//!
//! `pyscf/mp/test/test_mp2.py` states its geometry inline and asserts three
//! numbers to fourteen digits: the correlation energy and **both spin
//! components separately**. That decomposition is what makes it a good fixture
//! rather than merely a precise one.
//!
//! The exchange integral `(ib|ja)` enters the same-spin term and nothing else.
//! So an index transposition or a sign error there moves `E_SS` and leaves
//! `E_OS` untouched — while the total, which is what most references publish,
//! can absorb compensating errors between them. Checking the components
//! separately is the difference between "the answer agrees" and "the expression
//! is right".
//!
//! The same geometry already anchors an RHF/6-31G comparison against the same
//! code in `golden_pople.rs`, so the reference underneath this is independently
//! validated: a correlation energy is only as trustworthy as the orbitals it was
//! built from.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_corr::{Mp2Settings, mp2};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Screening};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::{ScfSettings, rhf};

const A: f64 = 1.889_726_124_625_770_2;

/// Tolerance in Hartree. Measured agreement on the total is `8.0e-12`.
const TOL: f64 = 1e-9;

/// The `pyscf/mp/test/test_mp2.py` molecule: water, Angstrom, cc-pVDZ.
fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
            Atom::new("H", Point::bohr(0.0, -0.757 * A, 0.587 * A)).expect("H"),
            Atom::new("H", Point::bohr(0.0, 0.757 * A, 0.587 * A)).expect("H"),
        ],
        0,
        1,
    )
    .expect("water")
}

fn mp2(settings: Mp2Settings) -> mp2::Mp2Result {
    let mol = water();
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    let engine = MdEngine::new();
    let ctx = Ctx::new();
    let scf = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).expect("scf");
    let eri = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .expect("eri");
    mp2::run(
        &ctx,
        &eri,
        &scf.coefficients,
        &scf.orbital_energies,
        scf.n_occupied,
        settings,
    )
    .expect("mp2")
}

/// **The anchor**: correlation energy and both spin components.
///
/// pyscf `test_mp2`: `emp2 = -0.204019967288338`,
/// `e_corr_ss = -0.05153088565639835`, `e_corr_os = -0.15248908163191538`.
/// All-electron — pyscf's default is no frozen core, and this build's is too.
#[test]
fn water_cc_pvdz_against_pyscf() {
    let got = mp2(Mp2Settings::default());
    assert_eq!(got.frozen_core, 0, "the fixture is all-electron");

    for (name, value, want) in [
        ("correlation", got.correlation, -0.204_019_967_288_338),
        ("same spin", got.same_spin, -0.051_530_885_656_398_35),
        (
            "opposite spin",
            got.opposite_spin,
            -0.152_489_081_631_915_38,
        ),
    ] {
        assert!(
            (value - want).abs() < TOL,
            "{name}: got {value:.12}, pyscf {want:.12} (difference {:.2e} exceeds {TOL:e})",
            (value - want).abs()
        );
    }
}

/// Freezing oxygen's `1s` changes the answer, and by about the right amount.
///
/// Not a published fixture — it is here because the frozen-core *option* is the
/// thing most likely to be silently wrong in a comparison against another code,
/// and a test that pins the difference makes the default explicit. Water's `1s`
/// correlation is a few millihartree, which is far larger than the tolerance the
/// anchor above runs at: two calculations differing only in this are not
/// comparable, and this is how much.
#[test]
fn freezing_the_core_removes_a_few_millihartree() {
    let all = mp2(Mp2Settings::default());
    let frozen = mp2(Mp2Settings {
        fno_threshold: None,
        frozen_core: Some(mp2::conventional_frozen_core(8).expect("oxygen")),
    });
    assert_eq!(frozen.frozen_core, 1, "oxygen freezes 1s");

    // Frozen core recovers *less* correlation: fewer excitations are allowed.
    assert!(
        frozen.correlation > all.correlation,
        "frozen {:.9} must be above all-electron {:.9}",
        frozen.correlation,
        all.correlation
    );
    let difference = frozen.correlation - all.correlation;
    assert!(
        (0.001..0.02).contains(&difference),
        "freezing oxygen's 1s changed the correlation by {difference:.6} Ha, \
         which is outside the few-millihartree range core correlation occupies"
    );
}

/// The reported gap is the real HOMO-LUMO-derived one, and comfortably large.
///
/// Water is a well-behaved single-reference system, so this is the negative
/// control for the small-gap warning: if it fired here, it would fire on
/// everything and mean nothing.
#[test]
fn a_well_behaved_molecule_has_a_large_denominator() {
    let got = mp2(Mp2Settings::default());
    assert!(
        got.smallest_denominator > mp2::SMALL_GAP,
        "water's smallest denominator is {:.4}, at or below the {:.2} Ha \
         threshold that marks perturbation theory as untrustworthy",
        got.smallest_denominator,
        mp2::SMALL_GAP
    );
}

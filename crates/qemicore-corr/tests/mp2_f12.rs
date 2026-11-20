//! Closed-shell MP2-F12 (research track) against an independent
//! implementation and against the basis-set limit.
//!
//! * **PySCF 2.13**, generated once (`fixtures/F12.md`): the SCF, the MP2,
//!   the CABS and the MP2-F12 energy expression of
//!   `pyscf/mp/mp2f12_slow.py`, with the geminal integrals libcint lacks
//!   supplied by an independent Gauss–Hermite evaluator over the same STG-6G
//!   fit, and with the kinetic energy kept in the Fock operators of `B`
//!   (`qemicore_corr::mp2_f12` explains the one change). That module has no
//!   coupling to the conventional doubles, so it is compared with
//!   3*C(FIX), `f12 − ebc_coupling`. CABS singles are computed by the
//!   script from PySCF's matrices.
//! * **The MP2 basis-set limit**, computed here: the cc-pVTZ/cc-pVQZ
//!   two-point `X⁻³` extrapolation of the helium MP2 correlation energy.
//!   MP2-F12 in cc-pVDZ must land several times closer to it than MP2 in
//!   cc-pVDZ.

// Generated numbers (fixtures/F12.md), kept as the generator wrote them.
#[rustfmt::skip]
#[allow(clippy::unreadable_literal)]
#[path = "fixtures/mp2_f12_pyscf.rs"]
mod fixture;

use qemicore_basis::BasisSet;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_corr::mp2::{self, Mp2Settings};
use qemicore_corr::mp2_f12::{self, Mp2F12Settings, Reference};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Screening};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::{ScfSettings, rhf};

struct System {
    molecule: Molecule,
    basis: BasisSet,
    scf: rhf::RhfResult,
}

impl System {
    fn new(ctx: &Ctx, atoms: &[(&str, [f64; 3])], basis: &str) -> Self {
        let molecule = Molecule::new(
            atoms
                .iter()
                .map(|(s, [x, y, z])| Atom::new(s, Point::bohr(*x, *y, *z)).expect("atom"))
                .collect(),
            0,
            1,
        )
        .expect("molecule");
        let basis = BasisSet::build(basis, &molecule).expect("basis");
        let settings = ScfSettings {
            convergence: 1e-11,
            max_iterations: 200,
            ..ScfSettings::default()
        };
        let scf = rhf::run(ctx, &molecule, &basis, &MdEngine::new(), settings).expect("scf");
        Self {
            molecule,
            basis,
            scf,
        }
    }

    fn reference(&self) -> Reference<'_> {
        Reference {
            molecule: &self.molecule,
            basis: &self.basis,
            coefficients: &self.scf.coefficients,
            orbital_energies: &self.scf.orbital_energies,
            occupied: self.scf.n_occupied,
        }
    }

    fn auxiliary(&self, name: &str) -> BasisSet {
        BasisSet::build(name, &self.molecule).expect("auxiliary")
    }

    fn mp2(&self, ctx: &Ctx) -> f64 {
        let eri = MdEngine::new()
            .eri_dense(ctx, &self.basis, Screening::default(), Derivative::Value)
            .expect("eri");
        mp2::run(
            ctx,
            &eri,
            &self.scf.coefficients,
            &self.scf.orbital_energies,
            self.scf.n_occupied,
            Mp2Settings::default(),
        )
        .expect("mp2")
        .correlation
    }
}

const HELIUM: [(&str, [f64; 3]); 1] = [("He", [0.0, 0.0, 0.0])];
const HYDROGEN: [(&str, [f64; 3]); 2] = [("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.4])];

#[test]
fn matches_pyscf_mp2f12_slow_over_the_same_geminal_integrals() {
    let ctx = Ctx::new();
    for (name, atoms, reference) in [
        ("He", &HELIUM[..], fixture::HELIUM),
        ("H2", &HYDROGEN[..], fixture::HYDROGEN),
    ] {
        let (scf, mp2, f12, singles, ncabs) = reference;
        let system = System::new(&ctx, atoms, "cc-pVDZ");
        let ri = system.auxiliary("cc-pVDZ-RIFIT");
        let result = mp2_f12::run(&ctx, system.reference(), &ri, Mp2F12Settings::default())
            .expect("mp2-f12");
        // The fixture is 3*C(FIX): PySCF's module has no coupling term.
        let fixed = result.f12 - result.ebc_coupling;
        println!(
            "{name}: MP2 {:+.3e}  F12(3*C) {fixed:.10} ({:+.3e})  coupling {:.3e}  singles {:.10} \
             ({:+.3e})  CABS {}",
            result.mp2.correlation - mp2,
            fixed - f12,
            result.ebc_coupling,
            result.cabs_singles,
            result.cabs_singles - singles,
            result.cabs.retained
        );
        assert!((system.scf.energy_total - scf).abs() < 1e-8, "{name}: SCF");
        assert!((result.mp2.correlation - mp2).abs() < 1e-10, "{name}: MP2");
        assert_eq!(result.cabs.retained, ncabs, "{name}: CABS size");
        assert!((fixed - f12).abs() < 1e-10, "{name}: F12 {fixed}");
        assert!(
            (result.cabs_singles - singles).abs() < 1e-10,
            "{name}: singles {}",
            result.cabs_singles
        );
        assert!(
            (result.correlation - (result.mp2.correlation + result.f12 + result.cabs_singles))
                .abs()
                < 1e-15
        );
        // The F12 correction lowers the energy, the coupling to the
        // conventional doubles gives a little of it back, and the budget
        // names the four sources.
        assert!(result.f12 < 0.0 && result.cabs_singles <= 0.0);
        assert!(result.ebc_coupling > 0.0 && result.ebc_coupling < 0.2 * result.f12.abs());
        assert_eq!(result.budget.terms.len(), 4);
    }
}

#[test]
fn helium_mp2_f12_in_double_zeta_is_much_closer_to_the_mp2_limit() {
    let ctx = Ctx::new();
    // MP2 limit: two-point X⁻³ extrapolation from cc-pVTZ and cc-pVQZ.
    let e3 = System::new(&ctx, &HELIUM, "cc-pVTZ").mp2(&ctx);
    let e4 = System::new(&ctx, &HELIUM, "cc-pVQZ").mp2(&ctx);
    let limit = (64.0 * e4 - 27.0 * e3) / (64.0 - 27.0);

    let dz = System::new(&ctx, &HELIUM, "cc-pVDZ");
    let ri = dz.auxiliary("cc-pVDZ-RIFIT");
    let result =
        mp2_f12::run(&ctx, dz.reference(), &ri, Mp2F12Settings::default()).expect("mp2-f12");
    let conventional = result.mp2.correlation - limit;
    let explicit = result.mp2.correlation + result.f12 - limit;
    println!(
        "He: MP2 limit {limit:.6}; MP2/DZ off by {conventional:+.6}, MP2-F12/DZ off by \
         {explicit:+.6} (TZ {:+.6}, QZ {:+.6})",
        e3 - limit,
        e4 - limit
    );
    assert!(conventional > 0.0, "a finite basis misses correlation");
    assert!(
        explicit.abs() < 0.25 * conventional,
        "MP2-F12/cc-pVDZ ({explicit:+.6}) is not much closer to the limit than MP2 \
         ({conventional:+.6})"
    );
}

#[test]
fn the_energy_does_not_depend_on_the_thread_count() {
    let ctx = Ctx::new();
    let system = System::new(&ctx, &HYDROGEN, "cc-pVDZ");
    let ri = system.auxiliary("cc-pVDZ-RIFIT");
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                mp2_f12::run(&ctx, system.reference(), &ri, Mp2F12Settings::default())
                    .expect("mp2-f12")
            })
    };
    let (one, three) = (run(1), run(3));
    assert_eq!(one.f12.to_bits(), three.f12.to_bits());
    assert_eq!(one.cabs_singles.to_bits(), three.cabs_singles.to_bits());
}

#[test]
fn refusals() {
    let ctx = Ctx::new();
    let system = System::new(&ctx, &HELIUM, "cc-pVDZ");
    let ri = system.auxiliary("cc-pVDZ-RIFIT");
    let settings = Mp2F12Settings::default();

    let frozen = Mp2F12Settings {
        frozen_core: Some(1),
        ..settings
    };
    assert!(matches!(
        mp2_f12::run(&ctx, system.reference(), &ri, frozen),
        Err(QError::Unsupported { what, .. }) if what.contains("frozen-core")
    ));

    let triplet = Molecule::new(system.molecule.atoms.clone(), 0, 3).expect("triplet");
    let open = Reference {
        molecule: &triplet,
        ..system.reference()
    };
    assert!(matches!(
        mp2_f12::run(&ctx, open, &ri, settings),
        Err(QError::Unsupported { what, .. }) if what.contains("open-shell")
    ));

    // The orbital basis as its own auxiliary leaves no CABS.
    assert!(matches!(
        mp2_f12::run(&ctx, system.reference(), &system.basis, settings),
        Err(QError::Unsupported { what, .. }) if what.contains("complementary auxiliary")
    ));

    let shifted: Vec<f64> = system
        .scf
        .orbital_energies
        .iter()
        .map(|e| e + 0.01)
        .collect();
    let wrong = Reference {
        orbital_energies: &shifted,
        ..system.reference()
    };
    assert!(matches!(
        mp2_f12::run(&ctx, wrong, &ri, settings),
        Err(QError::InvalidInput { .. })
    ));

    for gamma in [0.0, -1.0, f64::NAN] {
        let bad = Mp2F12Settings { gamma, ..settings };
        assert!(mp2_f12::run(&ctx, system.reference(), &ri, bad).is_err());
    }
}

#[test]
#[ignore = "about 200 s in a debug build (dense mixed-basis geminal arrays over 108 RI \
            functions); run with --ignored, preferably --release"]
fn water_in_double_zeta_runs_and_recovers_correlation() {
    let ctx = Ctx::new();
    let water = [
        ("O", [0.0, -0.143_225_816_552, 0.0]),
        ("H", [1.638_036_840_407, 1.136_548_822_547, 0.0]),
        ("H", [-1.638_036_840_407, 1.136_548_822_547, 0.0]),
    ];
    let system = System::new(&ctx, &water, "cc-pVDZ");
    let ri = system.auxiliary("cc-pVDZ-RIFIT");
    let start = std::time::Instant::now();
    let result =
        mp2_f12::run(&ctx, system.reference(), &ri, Mp2F12Settings::default()).expect("mp2-f12");
    println!(
        "H2O: MP2 {:.6} F12 {:.6} (coupling {:.6}) singles {:.6} CABS {} in {:.1?}",
        result.mp2.correlation,
        result.f12,
        result.ebc_coupling,
        result.cabs_singles,
        result.cabs.retained,
        start.elapsed()
    );
    // Measured 2026-10-18 (debug): MP2 −0.214348, F12 −0.094515 (coupling
    // +0.000597), CABS singles −0.014403, 84 CABS orbitals.
    assert!(result.f12 < 0.0 && result.f12 > result.mp2.correlation);
    assert!(result.cabs_singles < 0.0);
    assert_eq!(result.cabs.retained, 84);
}

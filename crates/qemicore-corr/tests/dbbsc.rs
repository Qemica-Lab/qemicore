//! Density-based basis-set correction against an independent evaluation of
//! the published equations, against the basis-set limit, and against the
//! CABS singles of the MP2-F12 module.
//!
//! * **An independent evaluation**, generated once (`fixtures/DBBSC.md`).
//!   PySCF has no density-based basis-set correction; the fixture script
//!   evaluates the working equations of the papers in NumPy from PySCF's
//!   orbitals, integrals, Becke grid and libxc's PBE correlation. It shares
//!   no code, grid or functional implementation with qemicore, so it checks
//!   the algebra, the quadrature and the functional — not the equations
//!   themselves, for which no tabulated absolute numbers were found.
//! * **The exact energies** of He and H₂ (two electrons, so CCSD is full
//!   CI): the corrected energy must land much closer to them.
//! * **`mp2_f12`** for the CABS singles, which carries its own PySCF fixture.

// Generated numbers (fixtures/DBBSC.md), kept as the generator wrote them.
#[rustfmt::skip]
#[allow(clippy::unreadable_literal)]
#[path = "fixtures/dbbsc_pyscf.rs"]
mod fixture;

use qemicore_basis::BasisSet;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_corr::cc::{self, CcsdSettings, ccsd};
use qemicore_corr::dbbsc::{self, DbbscSettings, OnTop, Reference};
use qemicore_corr::mp2_f12::{self, Mp2F12Settings};
use qemicore_dft::grid::{GridSettings, MolecularGrid};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::{ScfSettings, rhf, rohf, uhf};

/// Agreement required with the independent evaluation, in Hartree. The two
/// sides integrate on different Becke grids (PySCF level 9 unpruned against
/// qemicore's pruned grids), so this is a quadrature tolerance: the largest
/// deviation measured is 1.8e-7 (water). LiH is integrated on the fine grid
/// because the default one misses its electron count by 1.8e-5 and the
/// correction by 1.6e-6; on the fine grid both agree to 3e-8.
const QUADRATURE: f64 = 5e-7;

const HELIUM: [(&str, [f64; 3]); 1] = [("He", [0.0, 0.0, 0.0])];
const HYDROGEN: [(&str, [f64; 3]); 2] = [("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.4])];
const LITHIUM_HYDRIDE: [(&str, [f64; 3]); 2] = [("Li", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 3.015])];
const WATER: [(&str, [f64; 3]); 3] = [
    ("O", [0.0, 0.0, 0.0]),
    ("H", [0.0, 1.430_429, 1.107_157]),
    ("H", [0.0, -1.430_429, 1.107_157]),
];
const LITHIUM: [(&str, [f64; 3]); 1] = [("Li", [0.0, 0.0, 0.0])];

fn molecule(atoms: &[(&str, [f64; 3])], multiplicity: u32) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(s, [x, y, z])| Atom::new(s, Point::bohr(*x, *y, *z)).expect("atom"))
            .collect(),
        0,
        multiplicity,
    )
    .expect("molecule")
}

fn scf_settings() -> ScfSettings {
    ScfSettings {
        convergence: 1e-11,
        max_iterations: 200,
        ..ScfSettings::default()
    }
}

/// A closed-shell molecule taken to converged RHF, with its integrals and
/// quadrature grid.
struct System {
    molecule: Molecule,
    basis: BasisSet,
    scf: rhf::RhfResult,
    eri: Vec<f64>,
    grid: MolecularGrid,
}

impl System {
    fn new(ctx: &Ctx, atoms: &[(&str, [f64; 3])], basis: &str) -> Self {
        Self::on_grid(ctx, atoms, basis, GridSettings::medium())
    }

    fn on_grid(ctx: &Ctx, atoms: &[(&str, [f64; 3])], basis: &str, grid: GridSettings) -> Self {
        let molecule = molecule(atoms, 1);
        let basis = BasisSet::build(basis, &molecule).expect("basis");
        let engine = MdEngine::new();
        let scf = rhf::run(ctx, &molecule, &basis, &engine, scf_settings()).expect("scf");
        let eri = engine
            .eri_dense(ctx, &basis, Screening::default(), Derivative::Value)
            .expect("eri");
        let grid = MolecularGrid::build(ctx, &molecule, grid).expect("grid");
        Self {
            molecule,
            basis,
            scf,
            eri,
            grid,
        }
    }

    fn reference(&self) -> Reference<'_> {
        Reference::restricted(&self.basis, &self.scf.coefficients, self.scf.n_occupied)
    }

    fn closed_shell(&self) -> mp2_f12::Reference<'_> {
        mp2_f12::Reference {
            molecule: &self.molecule,
            basis: &self.basis,
            coefficients: &self.scf.coefficients,
            orbital_energies: &self.scf.orbital_energies,
            occupied: self.scf.n_occupied,
        }
    }

    fn correction(&self, ctx: &Ctx, on_top: OnTop, frozen_core: usize) -> dbbsc::DensityCorrection {
        let settings = DbbscSettings {
            on_top,
            frozen_core,
            ..DbbscSettings::default()
        };
        dbbsc::density_correction(ctx, &self.reference(), &self.eri, &self.grid, settings)
            .expect("dbbsc")
    }

    /// CCSD total energy: full CI for two electrons.
    fn ccsd(&self, ctx: &Ctx) -> f64 {
        let engine = MdEngine::new();
        let one = |operator| {
            engine
                .one_electron(
                    ctx,
                    &self.molecule,
                    &self.basis,
                    operator,
                    Derivative::Value,
                )
                .expect("one-electron integrals")
        };
        let core = one(OneElectronOperator::Kinetic)
            .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
            .expect("core Hamiltonian");
        let overlap = one(OneElectronOperator::Overlap);
        let reference = cc::Reference {
            core_hamiltonian: &core,
            overlap: &overlap,
            eri: &self.eri,
            coefficients: &self.scf.coefficients,
            alpha: self.scf.n_occupied,
            beta: self.scf.n_occupied,
        };
        let result = ccsd::run(ctx, &reference, CcsdSettings::default()).expect("ccsd");
        result.reference_energy + result.correlation + self.scf.energy_nuclear
    }
}

type Row = (f64, f64, f64, f64, f64);

fn compare(
    name: &str,
    scf: f64,
    ueg: &dbbsc::DensityCorrection,
    ot: &dbbsc::DensityCorrection,
    row: Row,
) {
    let (e_scf, e_ueg, e_ot, mu, electrons) = row;
    println!(
        "{name}: SCF {:+.2e}  PBE-UEG {:.9} ({:+.2e})  PBE-OT {:.9} ({:+.2e})  <mu> {:.5} \
         ({:+.1e})  N {:.8}  f<=0 points {}",
        scf - e_scf,
        ueg.energy,
        ueg.energy - e_ueg,
        ot.energy,
        ot.energy - e_ot,
        ueg.mean_mu,
        ueg.mean_mu - mu,
        ueg.electrons,
        ueg.uncorrected_points
    );
    assert!((scf - e_scf).abs() < 1e-8, "{name}: SCF");
    assert!((ueg.energy - e_ueg).abs() < QUADRATURE, "{name}: PBE-UEG");
    assert!((ot.energy - e_ot).abs() < QUADRATURE, "{name}: PBE-OT");
    assert!(
        (ueg.electrons - electrons).abs() < 1e-5,
        "{name}: electrons"
    );
    assert!((ueg.mean_mu - mu).abs() < 1e-4 * mu, "{name}: mean mu");
    assert_eq!(ueg.mean_mu.to_bits(), ot.mean_mu.to_bits(), "{name}");
    assert!(ueg.energy < 0.0 && ot.energy < 0.0, "{name}: sign");
}

#[test]
fn closed_shell_corrections_match_the_independent_evaluation() {
    let ctx = Ctx::new();
    let (medium, fine) = (GridSettings::medium(), GridSettings::fine());
    for (name, atoms, basis, frozen, grid, row) in [
        (
            "He/cc-pVDZ",
            &HELIUM[..],
            "cc-pVDZ",
            0,
            medium,
            fixture::HE_DZ,
        ),
        (
            "He/cc-pVTZ",
            &HELIUM[..],
            "cc-pVTZ",
            0,
            medium,
            fixture::HE_TZ,
        ),
        (
            "H2/cc-pVDZ",
            &HYDROGEN[..],
            "cc-pVDZ",
            0,
            medium,
            fixture::H2_DZ,
        ),
        (
            "H2/cc-pVTZ",
            &HYDROGEN[..],
            "cc-pVTZ",
            0,
            medium,
            fixture::H2_TZ,
        ),
        (
            "LiH/cc-pVDZ",
            &LITHIUM_HYDRIDE[..],
            "cc-pVDZ",
            0,
            fine,
            fixture::LIH_DZ,
        ),
        (
            "LiH/cc-pVDZ fc",
            &LITHIUM_HYDRIDE[..],
            "cc-pVDZ",
            1,
            fine,
            fixture::LIH_DZ_FC,
        ),
        (
            "H2O/cc-pVDZ fc",
            &WATER[..],
            "cc-pVDZ",
            1,
            medium,
            fixture::H2O_DZ_FC,
        ),
    ] {
        let system = System::on_grid(&ctx, atoms, basis, grid);
        let ueg = system.correction(&ctx, OnTop::Ueg, frozen);
        let ot = system.correction(&ctx, OnTop::Extrapolated, frozen);
        compare(name, system.scf.energy_total, &ueg, &ot, row);
        assert_eq!(ueg.uncorrected_points, 0, "{name}");
        assert_eq!((ueg.frozen_core, ueg.on_top), (frozen, OnTop::Ueg));
    }
}

#[test]
fn open_shell_corrections_match_the_independent_evaluation() {
    let ctx = Ctx::new();
    let lithium = molecule(&LITHIUM, 2);
    let basis = BasisSet::build("cc-pVDZ", &lithium).expect("basis");
    let engine = MdEngine::new();
    let eri = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .expect("eri");
    let grid = MolecularGrid::build(&ctx, &lithium, GridSettings::medium()).expect("grid");
    let run = |reference: &Reference<'_>, on_top| {
        let settings = DbbscSettings {
            on_top,
            ..DbbscSettings::default()
        };
        dbbsc::density_correction(&ctx, reference, &eri, &grid, settings).expect("dbbsc")
    };

    let restricted = rohf::run(&ctx, &lithium, &basis, &engine, scf_settings()).expect("rohf");
    let reference = Reference::restricted_open(
        &basis,
        &restricted.coefficients,
        restricted.occupation.alpha,
        restricted.occupation.beta,
    );
    compare(
        "Li/cc-pVDZ ROHF",
        restricted.energy_total,
        &run(&reference, OnTop::Ueg),
        &run(&reference, OnTop::Extrapolated),
        fixture::LI_DZ_ROHF,
    );

    let unrestricted = uhf::run(&ctx, &lithium, &basis, &engine, scf_settings()).expect("uhf");
    let reference = Reference::unrestricted(
        &basis,
        &unrestricted.alpha.coefficients,
        unrestricted.alpha.n_occupied,
        &unrestricted.beta.coefficients,
        unrestricted.beta.n_occupied,
    );
    compare(
        "Li/cc-pVDZ UHF",
        unrestricted.energy_total,
        &run(&reference, OnTop::Ueg),
        &run(&reference, OnTop::Extrapolated),
        fixture::LI_DZ_UHF,
    );

    // The same determinant given as an unrestricted pair is the same number.
    let closed = System::new(&ctx, &HYDROGEN, "cc-pVDZ");
    let c = &closed.scf.coefficients;
    let pair = Reference::unrestricted(&closed.basis, c, 1, c, 1);
    let as_pair = dbbsc::density_correction(
        &ctx,
        &pair,
        &closed.eri,
        &closed.grid,
        DbbscSettings::default(),
    )
    .expect("dbbsc");
    assert_eq!(
        as_pair.energy.to_bits(),
        closed.correction(&ctx, OnTop::Ueg, 0).energy.to_bits()
    );
}

#[test]
fn one_electron_systems_are_not_corrected() {
    let ctx = Ctx::new();
    let hydrogen = molecule(&[("H", [0.0, 0.0, 0.0])], 2);
    let basis = BasisSet::build("cc-pVDZ", &hydrogen).expect("basis");
    let engine = MdEngine::new();
    let scf = uhf::run(&ctx, &hydrogen, &basis, &engine, scf_settings()).expect("uhf");
    let eri = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .expect("eri");
    let grid = MolecularGrid::build(&ctx, &hydrogen, GridSettings::coarse()).expect("grid");
    let reference = Reference::unrestricted(
        &basis,
        &scf.alpha.coefficients,
        1,
        &scf.beta.coefficients,
        0,
    );
    let result = dbbsc::density_correction(&ctx, &reference, &eri, &grid, DbbscSettings::default())
        .expect("dbbsc");
    assert_eq!(result.energy.to_bits(), 0.0_f64.to_bits());
    assert_eq!(result.points, grid.len());

    // Freezing the only pair leaves nothing to correct either.
    let helium = System::new(&ctx, &HELIUM, "cc-pVDZ");
    assert_eq!(
        helium.correction(&ctx, OnTop::Ueg, 1).energy.to_bits(),
        0.0_f64.to_bits()
    );
}

#[test]
fn the_correction_shrinks_with_the_basis_and_closes_most_of_the_gap_to_the_exact_energy() {
    let ctx = Ctx::new();
    // Nonrelativistic clamped-nucleus energies: He (Pekeris; Sims, Padhy and
    // Ruiz 2021 give -2.903 724 377 034) and H2 at 1.4 bohr (Sims and
    // Hagstrom 2006: -1.174 475 714 220).
    for (name, atoms, exact) in [
        ("He", &HELIUM[..], -2.903_724_377),
        ("H2", &HYDROGEN[..], -1.174_475_714),
    ] {
        let mut last: Option<dbbsc::DensityCorrection> = None;
        for basis in ["cc-pVDZ", "cc-pVTZ"] {
            let system = System::new(&ctx, atoms, basis);
            let ri = BasisSet::build(&format!("{basis}-RIFIT"), &system.molecule).expect("ri");
            let full_ci = system.ccsd(&ctx);
            let result = dbbsc::run(
                &ctx,
                system.closed_shell(),
                &system.eri,
                &system.grid,
                Some(&ri),
                DbbscSettings::default(),
            )
            .expect("dbbsc");
            let singles = result.cabs_singles.as_ref().expect("singles").energy;
            let bare = full_ci - exact;
            let corrected = full_ci + result.total - exact;
            println!(
                "{name}/{basis}: FCI {full_ci:.6} ({:+.2} mEh)  density {:+.3} mEh  CABS singles \
                 {:+.3} mEh  corrected {:+.2} mEh  <mu> {:.3}",
                1e3 * bare,
                1e3 * result.density.energy,
                1e3 * singles,
                1e3 * corrected,
                result.density.mean_mu
            );
            assert!(
                result.density.energy < 0.0 && singles < 0.0,
                "{name}/{basis}"
            );
            assert!(
                (result.total - (result.density.energy + singles)).abs() < 1e-15,
                "{name}/{basis}"
            );
            assert_eq!(result.budget.terms.len(), 2);
            assert!(bare > 0.0, "{name}/{basis}: a finite basis lies above");
            assert!(
                corrected.abs() < 0.4 * bare,
                "{name}/{basis}: corrected {corrected:+.6} against {bare:+.6}"
            );
            if let Some(smaller) = last {
                assert!(
                    result.density.energy.abs() < 0.5 * smaller.energy.abs(),
                    "{name}: the correction must shrink from cc-pVDZ to cc-pVTZ"
                );
                assert!(result.density.mean_mu > smaller.mean_mu, "{name}: mu grows");
            }
            last = Some(result.density);
        }
    }
}

#[test]
fn cabs_singles_are_those_of_the_mp2_f12_module() {
    let ctx = Ctx::new();
    for (name, atoms) in [("He", &HELIUM[..]), ("H2", &HYDROGEN[..])] {
        let system = System::new(&ctx, atoms, "cc-pVDZ");
        let ri = BasisSet::build("cc-pVDZ-RIFIT", &system.molecule).expect("ri");
        let f12 = mp2_f12::run(&ctx, system.closed_shell(), &ri, Mp2F12Settings::default())
            .expect("mp2-f12");
        let singles = dbbsc::cabs_singles(&ctx, system.closed_shell(), &ri, 1e-8).expect("singles");
        println!(
            "{name}: CABS singles {:.12} (mp2_f12 {:+.2e})",
            singles.energy,
            singles.energy - f12.cabs_singles
        );
        assert!((singles.energy - f12.cabs_singles).abs() < 1e-12, "{name}");
        assert_eq!(singles.cabs, f12.cabs, "{name}");
        // Without an auxiliary basis the Hartree-Fock energy is left alone.
        let bare = dbbsc::run(
            &ctx,
            system.closed_shell(),
            &system.eri,
            &system.grid,
            None,
            DbbscSettings::default(),
        )
        .expect("dbbsc");
        assert!(bare.cabs_singles.is_none());
        assert_eq!(bare.total.to_bits(), bare.density.energy.to_bits());
    }
}

#[test]
fn the_correction_does_not_depend_on_the_thread_count() {
    let ctx = Ctx::new();
    let system = System::new(&ctx, &HYDROGEN, "cc-pVDZ");
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| system.correction(&ctx, OnTop::Ueg, 0))
    };
    let (one, three) = (run(1), run(3));
    assert_eq!(one.energy.to_bits(), three.energy.to_bits());
    assert_eq!(one.mean_mu.to_bits(), three.mean_mu.to_bits());
}

#[test]
fn refusals() {
    let ctx = Ctx::new();
    let system = System::new(&ctx, &HELIUM, "cc-pVDZ");
    let settings = DbbscSettings::default();
    let run = |reference: &Reference<'_>, eri: &[f64], settings| {
        dbbsc::density_correction(&ctx, reference, eri, &system.grid, settings)
    };

    let pseudo = Reference {
        effective_core: true,
        ..system.reference()
    };
    assert!(matches!(
        run(&pseudo, &system.eri, settings),
        Err(QError::Unsupported { what, .. }) if what.contains("pseudopotential")
    ));

    let frozen = DbbscSettings {
        frozen_core: 2,
        ..settings
    };
    assert!(matches!(
        run(&system.reference(), &system.eri, frozen),
        Err(QError::InvalidInput { field, .. }) if field == "method.frozen_core"
    ));
    assert!(matches!(
        run(&system.reference(), &system.eri[1..], settings),
        Err(QError::InvalidInput { field, .. }) if field == "eri"
    ));
    let too_many = Reference {
        n_alpha: 99,
        ..system.reference()
    };
    assert!(matches!(
        run(&too_many, &system.eri, settings),
        Err(QError::InvalidInput { field, .. }) if field == "reference"
    ));

    // CABS singles and the combined entry point are closed shell only.
    let ri = BasisSet::build("cc-pVDZ-RIFIT", &system.molecule).expect("ri");
    let triplet = Molecule::new(system.molecule.atoms.clone(), 0, 3).expect("triplet");
    let open = mp2_f12::Reference {
        molecule: &triplet,
        ..system.closed_shell()
    };
    assert!(matches!(
        dbbsc::cabs_singles(&ctx, open, &ri, 1e-8),
        Err(QError::Unsupported { what, .. }) if what.contains("open-shell")
    ));
    assert!(matches!(
        dbbsc::run(&ctx, open, &system.eri, &system.grid, None, settings),
        Err(QError::Unsupported { what, .. }) if what.contains("open-shell")
    ));
    assert!(matches!(
        dbbsc::cabs_singles(&ctx, system.closed_shell(), &system.basis, 1e-8),
        Err(QError::Unsupported { what, .. }) if what.contains("complementary auxiliary")
    ));
    for threshold in [0.0, -1.0, f64::NAN] {
        assert!(matches!(
            dbbsc::cabs_singles(&ctx, system.closed_shell(), &ri, threshold),
            Err(QError::InvalidInput { .. })
        ));
    }
}

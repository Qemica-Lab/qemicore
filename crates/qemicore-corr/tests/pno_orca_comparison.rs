//! The native domain-based PNO-LCCSD(T) beside ORCA's DLPNO-CCSD(T) and
//! DLPNO-CCSD(T1), from energies ORCA produced once, outside the repository.
//! ORCA is never run here, and no ORCA number is kept in the repository:
//! the tests are ignored unless `QEMICORE_ORCA_DLPNO` names a tab-separated
//! file of `system`, `calculation`, `quantity`, `value_hartree` rows (`#`
//! starts a comment), e.g.
//! `QEMICORE_ORCA_DLPNO=/path/energies.tsv cargo test -p qemicore-corr --test
//! pno_orca_comparison -- --ignored --nocapture`.
//!
//! Systems `water` (the crate's test water, O 1s frozen), `h2_chain3`
//! (three H2, 4.5 bohr apart), `ammonia`, `methane`, `water_dimer` and
//! `ethane` (geometries below, heavy-atom 1s frozen), cc-pVDZ, Foster–Boys;
//! calculations `canonical_ccsd_t` (quantities `scf`, `mp2_correlation`,
//! `ccsd_correlation`, `triples`), `dlpno_t1_limit`, `dlpno_t1_normalpno` and
//! `dlpno_t1_tightpno` (`ccsd_correlation`, `triples`, `t0_conventional`),
//! and, where present, `dlpno_t0_normalpno` and `dlpno_t0_tightpno`.
//!
//! What is asserted is what must be the same number: the Hartree–Fock
//! energy, MP2 and canonical CCSD(T) on exact integrals in the same basis and
//! geometry. Everything about the truncated methods is *measured* and
//! printed — our error and ORCA's against canonical CCSD(T), and the gap
//! between the two codes — because the two implementations truncate by
//! different rules, and no agreement is claimed. Each ORCA preset is run
//! here twice: with Mulliken domains at `T_CutMKN`, and with
//! differential-overlap domains at the preset's `T_CutDO`
//! ([`domain::default_cut_differential_overlap`]) on the medium DFT grid.
//! Lines starting `SUMMARY` collect the gaps.

mod cc_support;
mod pno_support;

use cc_support::{Molecular, molecule};
use pno_support::{Local, canonical, converged, local, water_atoms};
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_corr::cc::factorized::{self, Factors, MeanField};
use qemicore_corr::cc::pno::domain::{
    self, DomainCriterion, DomainSettings, FittedReference, LocalData, QuadratureGrid,
};
use qemicore_corr::cc::pno::{PnoSettings, Preset, Triples};
use qemicore_corr::mp2::Fitting;
use qemicore_dft::basis_eval;
use qemicore_dft::grid::{GridSettings, MolecularGrid};
use qemicore_ints::df::{self, Fitted, ThreeCentre};
use qemicore_tensor::basis::BasisValues;

const AUXILIARY: &str = "cc-pVDZ-RIFIT";
/// The environment variable naming the reference energies.
const REFERENCES: &str = "QEMICORE_ORCA_DLPNO";

/// One number from the reference file.
fn orca(system: &str, calculation: &str, quantity: &str) -> f64 {
    orca_if_present(system, calculation, quantity)
        .unwrap_or_else(|| panic!("no {system}/{calculation}/{quantity} in the reference file"))
}

/// One number from the reference file, if it is there.
fn orca_if_present(system: &str, calculation: &str, quantity: &str) -> Option<f64> {
    let path = std::env::var(REFERENCES).expect("QEMICORE_ORCA_DLPNO names the reference file");
    let text = std::fs::read_to_string(&path).expect("the reference file is readable");
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() == 4
            && fields[0] == system
            && fields[1] == calculation
            && fields[2] == quantity
        {
            return Some(fields[3].parse().expect("a number"));
        }
    }
    None
}

struct System {
    local: Local,
    raw: ThreeCentre,
    fitted: Fitted,
    atoms: usize,
    weights: Vec<f64>,
    values: BasisValues,
}

fn system(ctx: &Ctx, atoms: &[(&'static str, [f64; 3])]) -> System {
    let mol = molecule(atoms, 0);
    let orbital = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    let auxiliary = BasisSet::build(AUXILIARY, &mol).expect("auxiliary");
    let grid = MolecularGrid::build(ctx, &mol, GridSettings::medium()).expect("grid");
    let values = basis_eval::evaluate(ctx, &orbital, &grid.points, false).expect("values");
    System {
        local: local(ctx, &mol, "cc-pVDZ"),
        raw: df::three_centre(ctx, &orbital, &auxiliary).expect("three-centre"),
        fitted: df::fit(ctx, &orbital, &auxiliary).expect("fit"),
        atoms: atoms.len(),
        weights: grid.weights,
        values,
    }
}

fn local_data(system: &Local) -> LocalData<'_> {
    LocalData {
        atom_of_function: &system.atoms,
        dipole: [&system.dipole[0], &system.dipole[1], &system.dipole[2]],
    }
}

fn global<'a>(mol: &'a Molecular, system: &'a System) -> factorized::Reference<'a> {
    factorized::Reference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        factors: Factors::from_fitted(
            &system.fitted,
            Fitting {
                auxiliary: AUXILIARY,
                n_atoms: system.atoms,
            },
        ),
        mean_field: MeanField::Canonical {
            orbital_energies: &mol.orbital_energies,
        },
        coefficients: &mol.coefficients,
        alpha: mol.occupied,
        beta: mol.occupied,
    }
}

fn fitted<'a>(mol: &'a Molecular, system: &'a System) -> FittedReference<'a> {
    FittedReference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        coefficients: &mol.coefficients,
        orbital_energies: &mol.orbital_energies,
        alpha: mol.occupied,
        beta: mol.occupied,
        three_centre: &system.raw.three,
        metric: &system.raw.metric,
        auxiliary_atoms: &system.raw.auxiliary_atoms,
        auxiliary: AUXILIARY,
    }
}

/// Our settings closest to ORCA's preset: the same `T_CutPNO`,
/// `T_CutPairs`, singles ratio (0.03), `T_CutTNO` (1e-9) and `T_CutMKN`
/// (1e-3); `T_CutDistant` at ORCA's `TCutPre`. `TCutDO` is the criterion's
/// threshold when the differential-overlap criterion is asked for. ORCA's
/// `TCutMKN` selects fitting domains apart from the PAO domains; nothing
/// here does, so under the differential-overlap criterion it has no
/// counterpart.
fn closest(preset: Preset, triples: Triples, frozen_core: Option<usize>) -> DomainSettings {
    let base = DomainSettings::preset(preset);
    DomainSettings {
        pno: converged(PnoSettings {
            triples,
            frozen_core,
            ..base.pno
        }),
        cut_distant: match preset {
            Preset::Tight => 1e-7,
            Preset::Normal | Preset::Loose => 1e-6,
        },
        ..base
    }
}

/// Run the comparison for one system and print it.
#[allow(
    clippy::too_many_lines,
    reason = "one measurement report, identities first, then one row per preset and criterion"
)]
fn compare(name: &str, atoms: &[(&'static str, [f64; 3])], frozen_core: Option<usize>) {
    let ctx = Ctx::new();
    let system = system(&ctx, atoms);
    let mol = &system.local.mol;
    let data = local_data(&system.local);
    let localization = system.local.foster_boys();

    // Identities: the same Hartree–Fock and canonical CCSD(T).
    let exact = canonical(&ctx, &system.local, frozen_core);
    let orca_scf = orca(name, "canonical_ccsd_t", "scf");
    let (orca_ccsd, orca_t) = (
        orca(name, "canonical_ccsd_t", "ccsd_correlation"),
        orca(name, "canonical_ccsd_t", "triples"),
    );
    println!(
        "{name}/cc-pVDZ: SCF {:.10} (ORCA {orca_scf:.10}, {:+.1e}); canonical CCSD {:.9} (ORCA \
         {orca_ccsd:.9}, {:+.1e}), (T) {:.9} (ORCA {orca_t:.9}, {:+.1e}), MP2 {:+.1e} from ORCA's",
        mol.scf_total,
        mol.scf_total - orca_scf,
        exact.ccsd,
        exact.ccsd - orca_ccsd,
        exact.triples,
        exact.triples - orca_t,
        exact.mp2 - orca(name, "canonical_ccsd_t", "mp2_correlation"),
    );
    // The SCF and the MP2 starting point agree to ORCA's printed digits;
    // CCSD and (T) to ORCA's coupled-cluster convergence, which is looser
    // than ours.
    assert!((mol.scf_total - orca_scf).abs() < 1e-8);
    assert!((exact.mp2 - orca(name, "canonical_ccsd_t", "mp2_correlation")).abs() < 1e-7);
    assert!((exact.ccsd - orca_ccsd).abs() < 1e-7);
    assert!((exact.triples - orca_t).abs() < 1e-8);
    let reference = exact.ccsd + exact.triples;

    // Our density-fitting limit: every threshold zero on the global fit.
    let limit = DomainSettings {
        pno: converged(PnoSettings {
            triples: Triples::Canonical,
            frozen_core,
            ..PnoSettings::untruncated()
        }),
        ..DomainSettings::untruncated()
    };
    let fit_limit = domain::run(&ctx, &global(mol, &system), &localization, &data, &limit)
        .expect("fitted limit");
    let orca_limit =
        orca(name, "dlpno_t1_limit", "ccsd_correlation") + orca(name, "dlpno_t1_limit", "triples");
    println!(
        "  limits against canonical CCSD(T): ours (zero thresholds, {AUXILIARY}) {:+.3e}, \
         ORCA DLPNO-CCSD(T1) at TCutPNO = TCutPairs = 1e-12, TCutMKN = TCutDO = 0 {:+.3e}; \
         ours - ORCA {:+.1e}",
        fit_limit.correlation - reference,
        orca_limit - reference,
        fit_limit.correlation - orca_limit
    );

    // One (T1) run per row: its first iterate is (T0) in the same spaces,
    // which the semicanonical evaluation reproduces to 1e-11 Eh
    // (`pno_iterative_triples`).
    let grid = QuadratureGrid {
        weights: &system.weights,
        values: &system.values,
    };
    let rows = [
        (Preset::Normal, "normalpno", false),
        (Preset::Normal, "normalpno", true),
        (Preset::Tight, "tightpno", false),
        (Preset::Tight, "tightpno", true),
    ];
    for (preset, label, overlap) in rows {
        let settings = closest(preset, Triples::IterativeTno, frozen_core);
        let criterion = if overlap {
            DomainCriterion::DifferentialOverlap {
                grid,
                cut: domain::default_cut_differential_overlap(preset),
            }
        } else {
            DomainCriterion::Mulliken
        };
        let started = std::time::Instant::now();
        let ours = domain::run_local_fit_with_criterion(
            &ctx,
            &fitted(mol, &system),
            &localization,
            &data,
            &settings,
            &criterion,
        )
        .expect("local fit");
        let seconds = started.elapsed().as_secs_f64();
        let triples = ours.triples.expect("triples");
        let t0 = triples.semicanonical.expect("first iterate");
        let ccsd = ours.ccsd_correlation;
        let domains: Vec<usize> = ours.orbital_domains.iter().map(Vec::len).collect();
        let run = format!("dlpno_t1_{label}");
        let (orca_ccsd, orca_t0, orca_t1) = (
            orca(name, &run, "ccsd_correlation"),
            orca(name, &run, "t0_conventional"),
            orca(name, &run, "triples"),
        );
        let ours_error = ccsd + triples.correction - reference;
        let orca_error = orca_ccsd + orca_t1 - reference;
        let gap = ours_error - orca_error;
        let criterion_name = if overlap {
            format!(
                "T_CutDO {:e}",
                domain::default_cut_differential_overlap(preset)
            )
        } else {
            format!("T_CutMKN {:e}", settings.cut_mulliken)
        };
        println!(
            "  {preset:?}, {criterion_name} (orbital domains of {domains:?} atoms; smallest kept \
             {:.2e}, largest left out {:.2e}): ours CCSD {:+.2e}, (T0) {:+.2e}, (T1) {:+.2e} | \
             ORCA {label} CCSD {:+.2e}, (T0) {:+.2e}, (T1) {:+.2e} | CCSD(T1) against canonical: \
             ours {ours_error:+.2e}, ORCA {orca_error:+.2e}, ours - ORCA {gap:+.2e}; triples ours \
             - ORCA: (T0) {:+.1e}, (T1) {:+.1e}; ours {} strong {} weak {} distant pairs, {} \
             PNOs, PNO correction {:+.2e}, account {:.1e}, {} (T1) updates, {seconds:.1} s",
            ours.criterion.smallest_included,
            ours.criterion.largest_excluded,
            ccsd - exact.ccsd,
            t0 - exact.triples,
            triples.correction - exact.triples,
            orca_ccsd - exact.ccsd,
            orca_t0 - exact.triples,
            orca_t1 - exact.triples,
            t0 - orca_t0,
            triples.correction - orca_t1,
            ours.strong_pairs,
            ours.weak_pairs,
            ours.distant_pairs,
            ours.pairs.iter().map(|p| p.pnos).sum::<usize>(),
            ours.pno_correction,
            ours.truncation_uncertainty(),
            triples.iterations
        );
        println!(
            "SUMMARY\t{name}\t{label}\t{}\tours {ours_error:+.3e}\tORCA {orca_error:+.3e}\tgap \
             {gap:+.3e}\tgap/|ORCA| {:.2}\tCCSD gap {:+.3e}\t(T1) gap {:+.3e}",
            if overlap { "doi" } else { "mulliken" },
            gap.abs() / orca_error.abs(),
            ccsd - orca_ccsd,
            triples.correction - orca_t1
        );
        // ORCA's (T0) runs, where present, give the (T0) its (T1) runs
        // start from.
        if let Some(orca_t0_run) = orca_if_present(name, &format!("dlpno_t0_{label}"), "triples") {
            assert!((orca_t0_run - orca_t0).abs() < 1e-9);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// Water, cc-pVDZ over cc-pVDZ-RIFIT, frozen O 1s, Foster–Boys.
#[test]
#[ignore = "needs ORCA reference energies outside the repository: set QEMICORE_ORCA_DLPNO"]
fn water_beside_orca() {
    compare("water", &water_atoms([0.0; 3]), Some(1));
}

/// Three hydrogen molecules 4.5 bohr apart, cc-pVDZ over cc-pVDZ-RIFIT,
/// Foster–Boys.
#[test]
#[ignore = "needs ORCA reference energies outside the repository: set QEMICORE_ORCA_DLPNO"]
fn hydrogen_chain_beside_orca() {
    let mut atoms = Vec::new();
    for n in 0..3 {
        let x = 4.5 * f64::from(n);
        atoms.push(("H", [x, 0.0, -0.7]));
        atoms.push(("H", [x, 0.0, 0.7]));
    }
    compare("h2_chain3", &atoms, None);
}

/// Ammonia, N–H 1.012 Å, H–N–H 106.7°, in bohr; N 1s frozen.
#[test]
#[ignore = "needs ORCA reference energies outside the repository: set QEMICORE_ORCA_DLPNO"]
fn ammonia_beside_orca() {
    let atoms = [
        ("N", [0.0, 0.0, 0.0]),
        ("H", [1.771_674_127_961, 0.0, -0.720_038_470_893]),
        (
            "H",
            [-0.885_837_063_981, 1.534_314_802_042, -0.720_038_470_893],
        ),
        (
            "H",
            [-0.885_837_063_981, -1.534_314_802_042, -0.720_038_470_893],
        ),
    ];
    compare("ammonia", &atoms, Some(1));
}

/// Methane, C–H 1.087 Å, tetrahedral, in bohr; C 1s frozen.
#[test]
#[ignore = "needs ORCA reference energies outside the repository: set QEMICORE_ORCA_DLPNO"]
fn methane_beside_orca() {
    let r = 1.185_953_834_894;
    let atoms = [
        ("C", [0.0, 0.0, 0.0]),
        ("H", [r, r, r]),
        ("H", [-r, -r, r]),
        ("H", [-r, r, -r]),
        ("H", [r, -r, -r]),
    ];
    compare("methane", &atoms, Some(1));
}

/// The water dimer near its equilibrium structure, in bohr; both O 1s
/// frozen.
#[test]
#[ignore = "needs ORCA reference energies outside the repository: set QEMICORE_ORCA_DLPNO"]
fn water_dimer_beside_orca() {
    let atoms = [
        ("O", [-2.930_978_447_377, -0.216_411_435_792, 0.0]),
        ("H", [-3.655_219_764_093, 1.440_921_839_206, 0.0]),
        ("H", [-1.133_225_293_237, 0.076_934_529_986, 0.0]),
        ("O", [2.552_311_347_073, 0.210_645_881_386, 0.0]),
        (
            "H",
            [3.175_492_000_369, -0.706_268_131_544, -1.433_472_538_822],
        ),
        (
            "H",
            [3.175_492_000_369, -0.706_268_131_544, 1.433_472_538_822],
        ),
    ];
    compare("water_dimer", &atoms, Some(2));
}

/// Staggered ethane, C–C 1.531 Å, C–H 1.094 Å, H–C–C 111.2°, in bohr; both
/// C 1s frozen.
#[test]
#[ignore = "needs ORCA reference energies outside the repository: set QEMICORE_ORCA_DLPNO"]
fn ethane_beside_orca() {
    let atoms = [
        ("C", [0.0, 0.0, 1.446_585_348_401]),
        ("C", [0.0, 0.0, -1.446_585_348_401]),
        ("H", [1.927_449_288_281, 0.0, 2.194_193_657_146]),
        (
            "H",
            [-0.963_724_644_141, 1.669_220_048_158, 2.194_193_657_146],
        ),
        (
            "H",
            [-0.963_724_644_141, -1.669_220_048_158, 2.194_193_657_146],
        ),
        (
            "H",
            [0.963_724_644_141, 1.669_220_048_158, -2.194_193_657_146],
        ),
        ("H", [-1.927_449_288_281, 0.0, -2.194_193_657_146]),
        (
            "H",
            [0.963_724_644_141, -1.669_220_048_158, -2.194_193_657_146],
        ),
    ];
    compare("ethane", &atoms, Some(2));
}

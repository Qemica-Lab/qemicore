//! The drivers admit a stability analysis whole, on the quote a planner prices.
//!
//! A converged RHF, UHF or ROHF determinant is analysed one rotation class at
//! a time, and each class is an operator and a Davidson solve. The solve
//! admitted its own vectors and the operator its own matrices, each when it
//! was reached, so a later and larger class could be refused after the SCF
//! and the earlier classes had been paid for, and nothing a planner could ask
//! said what the analysis as a whole would request. The drivers now admit
//! `stability::analysis_bytes` as soon as their preparation has counted the
//! orbitals, before a starting density is built, and these tests
//! hold that figure to arithmetic written out here: 136 rotation vectors of
//! eight bytes a parameter for the largest class, beside eight square
//! matrices a spin channel for its operator.
//!
//! The rotation counts are counted by hand from the electron and function
//! counts, for a class small enough to be diagonalized outright (at most 48
//! parameters) and for one that is searched, and the search record the
//! analysis returns says which of the two each case is. On these molecules
//! the analysis is the largest request the whole SCF makes, so the quote is
//! the smallest ceiling the run completes under, to the byte, for stored and
//! for direct integrals alike.
use std::sync::atomic::{AtomicUsize, Ordering};

use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::Molecule;
use qemicore_scf::{
    ScfSettings,
    driver::{FockBuild, prepare},
    guess::InitialGuess,
    rhf, rohf,
    stability::{Classes, Determinant, MAX_SUBSPACE, Report, StabilityMode, analysis_bytes},
    uhf,
};
use qemicore_tensor::dense::Matrix;

const WATER: &str = "3\nwater\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n";
const AMMONIA: &str = "4\nnh3\nN 0 0 0.1173\nH 0 0.9377 -0.2737\nH 0.8121 -0.4689 -0.2737\n\
                       H -0.8121 -0.4689 -0.2737\n";
const OH: &str = "2\noh\nO 0.000000 0.000000 0.107851\nH 0.000000 0.000000 -0.862809\n";
const CH3: &str = "4\nch3\nC 0.0 0.0 0.0\nH 1.079 0.0 0.0\nH -0.5395 0.934441 0.0\n\
                   H -0.5395 -0.934441 0.0\n";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Rhf,
    Uhf,
    Rohf,
}

/// One determinant and its rotation counts, counted by hand.
struct Case {
    label: &'static str,
    kind: Kind,
    xyz: &'static str,
    multiplicity: u32,
    basis: &'static str,
    /// Basis functions, and the alpha and beta occupations.
    counts: (usize, usize, usize),
    /// Parameters of the classes that rotate each spin among its own
    /// orbitals: the real and the complex one.
    own: usize,
    /// Parameters of the largest class when spin-flip rotations are analysed.
    largest: usize,
}

const CASES: [Case; 6] = [
    // Five occupied and eight virtual orbitals: 5 x 8 in every class.
    Case {
        label: "RHF water 6-31G",
        kind: Kind::Rhf,
        xyz: WATER,
        multiplicity: 1,
        basis: "6-31G",
        counts: (13, 5, 5),
        own: 40,
        largest: 40,
    },
    // Five occupied and ten virtual: 5 x 10, two past the outright limit.
    Case {
        label: "RHF ammonia 6-31G",
        kind: Kind::Rhf,
        xyz: AMMONIA,
        multiplicity: 1,
        basis: "6-31G",
        counts: (15, 5, 5),
        own: 50,
        largest: 50,
    },
    // Six functions: 5 x 1 + 4 x 2 among each spin's own orbitals, and
    // 5 x 2 + 4 x 1 into the other spin's virtuals.
    Case {
        label: "UHF hydroxyl STO-3G",
        kind: Kind::Uhf,
        xyz: OH,
        multiplicity: 2,
        basis: "STO-3G",
        counts: (6, 5, 4),
        own: 13,
        largest: 14,
    },
    // Eleven functions: 5 x 6 + 4 x 7, and 5 x 7 + 4 x 6.
    Case {
        label: "UHF hydroxyl 6-31G",
        kind: Kind::Uhf,
        xyz: OH,
        multiplicity: 2,
        basis: "6-31G",
        counts: (11, 5, 4),
        own: 58,
        largest: 59,
    },
    // Four closed, one open, one virtual: 1 x 4 + 1 x 4 + 1 x 1, and the
    // unrestricted spin-flip count on shared orbitals, 5 x 2 + 4 x 1.
    Case {
        label: "ROHF hydroxyl STO-3G",
        kind: Kind::Rohf,
        xyz: OH,
        multiplicity: 2,
        basis: "STO-3G",
        counts: (6, 5, 4),
        own: 9,
        largest: 14,
    },
    // Four closed, one open, ten virtual: 1 x 4 + 10 x 4 + 10 x 1, and
    // 5 x 11 + 4 x 10.
    Case {
        label: "ROHF methyl 6-31G",
        kind: Kind::Rohf,
        xyz: CH3,
        multiplicity: 2,
        basis: "6-31G",
        counts: (15, 5, 4),
        own: 54,
        largest: 95,
    },
];

impl Case {
    fn channels(&self) -> u64 {
        if self.kind == Kind::Rhf { 1 } else { 2 }
    }

    /// The quote, from the counts above: eight `n x n` matrices of doubles a
    /// channel and 136 vectors of doubles a parameter.
    fn bytes(&self, parameters: usize) -> u64 {
        let n = self.counts.0 as u64;
        self.channels() * 8 * n * n * 8 + 136 * 8 * parameters as u64
    }

    fn determinant(&self) -> Determinant {
        let (_, alpha, beta) = self.counts;
        match self.kind {
            Kind::Rhf => Determinant::Restricted { occupied: alpha },
            Kind::Uhf => Determinant::Unrestricted { alpha, beta },
            Kind::Rohf => Determinant::RestrictedOpen { alpha, beta },
        }
    }

    fn system(&self) -> (Molecule, BasisSet) {
        let mol = qemicore_mol::io::xyz::parse(self.xyz, 0, self.multiplicity).expect("molecule");
        let basis = BasisSet::build(self.basis, &mol).expect("basis");
        let occupation = mol.occupation().expect("occupation");
        assert_eq!(
            (basis.n_functions(), occupation.alpha, occupation.beta),
            self.counts,
            "{}",
            self.label
        );
        (mol, basis)
    }

    fn run(&self, ctx: &Ctx, settings: ScfSettings) -> Result<(f64, Option<Report>)> {
        self.run_on(ctx, settings, &MdEngine)
    }

    fn run_on(
        &self,
        ctx: &Ctx,
        settings: ScfSettings,
        engine: &dyn IntegralEngine,
    ) -> Result<(f64, Option<Report>)> {
        let (mol, basis) = self.system();
        Ok(match self.kind {
            Kind::Rhf => {
                let r = rhf::run(ctx, &mol, &basis, engine, settings)?;
                (r.energy_total, r.stability)
            }
            Kind::Uhf => {
                let r = uhf::run(ctx, &mol, &basis, engine, settings)?;
                (r.energy_total, r.stability)
            }
            Kind::Rohf => {
                let r = rohf::run(ctx, &mol, &basis, engine, settings)?;
                (r.energy_total, r.stability)
            }
        })
    }
}

fn settings(fock: FockBuild, mode: StabilityMode, classes: Classes) -> ScfSettings {
    let mut settings = ScfSettings {
        fock,
        ..ScfSettings::default()
    };
    settings.stability.mode = mode;
    settings.stability.classes = classes;
    settings
}

fn refusal(result: Result<(f64, Option<Report>)>) -> (u64, u64) {
    match result {
        Err(QError::MemoryExceeded {
            requested_bytes,
            available_bytes,
        }) => (requested_bytes, available_bytes),
        other => panic!("{:?}", other.map(|(energy, _)| energy)),
    }
}

#[test]
fn the_quote_is_the_largest_class_and_its_operator() {
    let all = Classes::default();
    let collinear = Classes {
        spin_flip: false,
        ..all
    };
    for case in &CASES {
        let (n, alpha, beta) = case.counts;
        // An unrestricted frame may hold fewer orbitals than functions; the
        // planner's bound takes every function.
        assert_eq!(
            analysis_bytes(n, n, case.determinant(), all),
            Some(case.bytes(case.largest)),
            "{}",
            case.label
        );
        assert_eq!(
            analysis_bytes(n, n, case.determinant(), collinear),
            Some(case.bytes(case.own)),
            "{}",
            case.label
        );
        assert!(case.own <= case.largest, "{}", case.label);
        assert!(alpha >= beta && alpha < n, "{}", case.label);
    }
    // Both regimes are here for every kind of determinant: a largest class
    // that is diagonalized outright, and one that is searched.
    for kind in [Kind::Rhf, Kind::Uhf, Kind::Rohf] {
        let of = |searched: bool| {
            CASES
                .iter()
                .filter(|case| case.kind == kind && (case.largest > MAX_SUBSPACE) == searched)
                .count()
        };
        assert_eq!((of(false), of(true)), (1, 1), "{kind:?}");
    }
}

#[test]
fn an_analysis_runs_at_its_quote_and_names_it_one_byte_under() {
    let all = Classes::default();
    for case in &CASES {
        let bytes = case.bytes(case.largest);
        for fock in [FockBuild::Dense, FockBuild::Direct] {
            for mode in [StabilityMode::Check, StabilityMode::Follow] {
                let name = format!("{} {fock:?} {mode:?}", case.label);
                let asked = settings(fock, mode, all);
                let (energy, report) = case.run(&Ctx::new(), asked).expect("unlimited");
                let report = report.expect("analysed");
                // Every class of these determinants is stable or a zero mode
                // of the spin rotation, so nothing is followed and both modes
                // do the same work.
                assert_eq!(report.follows, 0, "{name}");
                assert!(report.converged, "{name}");
                // The record says which regime the counts above put it in:
                // exhaustive only when every class was diagonalized outright.
                assert_eq!(
                    report.search.exhaustive,
                    case.largest <= MAX_SUBSPACE,
                    "{name}"
                );

                let exact = Ctx::new().with_memory_limit(bytes);
                let (limited, analysed) = case.run(&exact, asked).expect("at the quote");
                assert_eq!(limited.to_bits(), energy.to_bits(), "{name}");
                let analysed = analysed.expect("analysed");
                assert_eq!(
                    analysed.internal.to_bits(),
                    report.internal.to_bits(),
                    "{name}"
                );
                assert_eq!(analysed.search, report.search, "{name}");
                assert_eq!(exact.memory().used(), 0, "{name}");

                let short = Ctx::new().with_memory_limit(bytes - 1);
                assert_eq!(
                    refusal(case.run(&short, asked)),
                    (bytes, bytes - 1),
                    "{name}"
                );
                assert_eq!(short.memory().used(), 0, "{name}");
                // The request is the analysis: the same ceiling runs the SCF
                // with the analysis off.
                let (unanalysed, none) = case
                    .run(&short, settings(fock, StabilityMode::Off, all))
                    .expect("no analysis");
                assert_eq!(unanalysed.to_bits(), energy.to_bits(), "{name}");
                assert!(none.is_none(), "{name}");
            }
        }
    }
}

#[test]
fn the_classes_asked_for_set_the_quote() {
    // Without spin-flip rotations an open-shell analysis ends at its own-spin
    // classes, which are smaller, and is admitted on them.
    let collinear = Classes {
        spin_flip: false,
        ..Classes::default()
    };
    for case in CASES.iter().filter(|case| case.kind != Kind::Rhf) {
        let bytes = case.bytes(case.own);
        assert!(bytes < case.bytes(case.largest), "{}", case.label);
        let asked = settings(FockBuild::Dense, StabilityMode::Check, collinear);
        let exact = Ctx::new().with_memory_limit(bytes);
        let (_, report) = case.run(&exact, asked).expect("at the quote");
        let report = report.expect("analysed");
        assert!(report.spin_flip.is_none(), "{}", case.label);
        assert_eq!(
            report.search.exhaustive,
            case.own <= MAX_SUBSPACE,
            "{}",
            case.label
        );
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            refusal(case.run(&short, asked)),
            (bytes, bytes - 1),
            "{}",
            case.label
        );
        // With every class asked for, that ceiling refuses the larger quote
        // before the first iteration.
        let all = settings(FockBuild::Dense, StabilityMode::Check, Classes::default());
        assert_eq!(
            refusal(case.run(&exact, all)),
            (case.bytes(case.largest), bytes),
            "{}",
            case.label
        );
    }
}

#[test]
fn the_analysis_is_admitted_on_the_orbitals_the_orthogonalizer_kept() {
    // H2/STO-3G with every shell given twice: four functions of which the
    // orthogonalizer keeps two. One occupied orbital rotates into the one
    // virtual that is left, not into the three a count of functions gives,
    // which is the bound a planner takes.
    let mol = qemicore_mol::io::xyz::parse("2\nh2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).expect("h2");
    let mut basis = BasisSet::build("STO-3G", &mol).expect("basis");
    basis.shells.extend(basis.shells.clone());
    assert_eq!(basis.n_functions(), 4);
    let bytes = 8 * 4 * 4 * 8 + 136 * 8;
    let kept = Determinant::Restricted { occupied: 1 };
    assert_eq!(analysis_bytes(4, 2, kept, Classes::default()), Some(bytes));
    assert_eq!(
        analysis_bytes(4, 4, kept, Classes::default()),
        Some(bytes + 136 * 8 * 2)
    );

    // The atomic guess is laid down on a named basis's own shell blocks, so
    // this one starts from the core Hamiltonian.
    let mut asked = settings(FockBuild::Direct, StabilityMode::Check, Classes::default());
    asked.guess = InitialGuess::Core;
    let exact = Ctx::new().with_memory_limit(bytes);
    let solved = rhf::run(&exact, &mol, &basis, &MdEngine, asked).expect("at the quote");
    assert_eq!(solved.coefficients.cols(), 2);
    assert!(solved.stability.expect("analysed").search.exhaustive);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    let refused = rhf::run(&short, &mol, &basis, &MdEngine, asked).map(|r| (r.energy_total, None));
    assert_eq!(refusal(refused), (bytes, bytes - 1));
    assert_eq!(short.memory().used(), 0);
}

/// The integral engine, counting what is asked of it.
#[derive(Default)]
struct Counted(AtomicUsize);

impl IntegralEngine for Counted {
    fn name(&self) -> &'static str {
        MdEngine.name()
    }

    fn one_electron(
        &self,
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        operator: OneElectronOperator,
        derivative: Derivative,
    ) -> Result<Matrix<f64>> {
        self.0.fetch_add(1, Ordering::Relaxed);
        MdEngine.one_electron(ctx, mol, basis, operator, derivative)
    }

    fn eri_dense(
        &self,
        ctx: &Ctx,
        basis: &BasisSet,
        screening: Screening,
        derivative: Derivative,
    ) -> Result<Vec<f64>> {
        self.0.fetch_add(1, Ordering::Relaxed);
        MdEngine.eri_dense(ctx, basis, screening, derivative)
    }
}

#[test]
fn a_refused_analysis_is_refused_before_a_starting_density_is_built() {
    // The default guess converges every element as an isolated atom, on
    // integrals it asks the engine for. A run refused for its analysis has
    // asked the engine for what the preparation asks and nothing more: the
    // refusal comes as soon as the orbital count is known, not after the
    // guess has been paid for.
    for case in &CASES {
        for fock in [FockBuild::Dense, FockBuild::Direct] {
            let name = format!("{} {fock:?}", case.label);
            let asked = settings(fock, StabilityMode::Check, Classes::default());
            assert_eq!(asked.guess, InitialGuess::Sad, "{name}");
            let (mol, basis) = case.system();
            let bytes = case.bytes(case.largest);

            let prepared = Counted::default();
            let occupied = case.counts.1;
            prepare(&Ctx::new(), &mol, &basis, &prepared, asked, occupied).expect("prepared");
            let prepared = prepared.0.into_inner();
            assert!(prepared > 0, "{name}");

            let engine = Counted::default();
            let short = Ctx::new().with_memory_limit(bytes - 1);
            assert_eq!(
                refusal(case.run_on(&short, asked, &engine)),
                (bytes, bytes - 1),
                "{name}"
            );
            assert_eq!(engine.0.into_inner(), prepared, "{name}");

            // With the analysis off the same ceiling runs the SCF, and its
            // guess asks for more: two elements' integrals at the least.
            let engine = Counted::default();
            let off = settings(fock, StabilityMode::Off, Classes::default());
            case.run_on(&short, off, &engine).expect("no analysis");
            assert!(engine.0.into_inner() >= prepared + 2, "{name}");
        }
    }
}

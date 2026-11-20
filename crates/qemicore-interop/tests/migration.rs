//! The migration layer: decks and logs of other programs, on fixtures
//! written by hand in those programs' layouts.

mod common;

use common::{Rng, mutate};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_interop::chem::{
    ForeignJob, Program, Reference, Task, gaussian_input, gaussian_log, orca_input, orca_log,
    pyscf_input,
};
use qemicore_mol::Atom;

const GAUSSIAN_WATER: &str = include_str!("fixtures/water_b3lyp.gjf");
const GAUSSIAN_HYDROXYL: &str = include_str!("fixtures/hydroxyl_uhf_bohr.com");
const ORCA_WATER: &str = include_str!("fixtures/water_b3lyp.inp");
const PYSCF_WATER: &str = include_str!("fixtures/water_rks.py");
const GAUSSIAN_LOG: &str = include_str!("fixtures/water_opt_freq.log");
const ORCA_LOG: &str = include_str!("fixtures/water_opt_freq.out");

/// CODATA 2018 bohr radius in angstrom, typed here and not taken from the
/// crate under test.
const ANGSTROM_PER_BOHR: f64 = 0.529_177_210_903;

type Reader = fn(&Ctx, &str) -> qemicore_common::Result<ForeignJob>;

fn message(error: QError) -> String {
    match error {
        QError::InvalidInput { field, message } => format!("{field}: {message}"),
        QError::Unsupported { what, hint } => format!("{what} {}", hint.unwrap_or_default()),
        other => panic!("unexpected error {other:?}"),
    }
}

fn refusal(reader: Reader, text: &str) -> String {
    message(reader(&Ctx::new(), text).expect_err(text))
}

fn strings(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| (*s).to_owned()).collect()
}

fn pairs(list: &[(&str, &str)]) -> Vec<(String, String)> {
    list.iter()
        .map(|(a, b)| ((*a).to_owned(), (*b).to_owned()))
        .collect()
}

/// The water geometry of every fixture, in angstrom as the fixtures print it.
const WATER_ANGSTROM: [(u32, [f64; 3]); 3] = [
    (8, [0.0, 0.0, 0.117_790]),
    (1, [0.0, 0.755_453, -0.471_161]),
    (1, [0.0, -0.755_453, -0.471_161]),
];

fn assert_geometry(atoms: &[Atom], expected: &[(u32, [f64; 3])]) {
    assert_eq!(atoms.len(), expected.len());
    for (atom, (z, angstrom)) in atoms.iter().zip(expected) {
        assert_eq!(atom.z, *z);
        let got = [atom.position.x, atom.position.y, atom.position.z];
        for (bohr, angstrom) in got.iter().zip(angstrom) {
            assert!(
                (bohr - angstrom / ANGSTROM_PER_BOHR).abs() < 1e-12,
                "{bohr} vs {angstrom}"
            );
        }
    }
}

#[test]
fn a_gaussian_deck_reads_into_a_neutral_job() {
    let job = gaussian_input::run(&Ctx::new(), GAUSSIAN_WATER).unwrap();
    assert_eq!(job.program, Program::Gaussian);
    assert_eq!(
        job.title.as_deref(),
        Some("Water, optimisation and frequencies")
    );
    assert_eq!(job.method.as_deref(), Some("b3lyp"));
    assert_eq!(job.reference, None);
    assert_eq!(job.basis.as_deref(), Some("6-31g(d)"));
    assert_eq!(job.task, Task::OptimizeThenFrequencies);
    assert_eq!((job.charge, job.multiplicity), (0, 1));
    assert_eq!((job.molecule.charge, job.molecule.multiplicity), (0, 1));
    assert_eq!(
        job.resources,
        pairs(&[("chk", "water.chk"), ("mem", "2GB"), ("nprocshared", "4")])
    );
    assert!(job.blocks.is_empty());
    assert_eq!(
        job.unmapped,
        strings(&["SCF=Tight", "EmpiricalDispersion=GD3BJ"])
    );
    assert_geometry(&job.molecule.atoms, &WATER_ANGSTROM);
}

#[test]
fn a_gaussian_deck_in_bohr_with_numbers_for_symbols_reads() {
    let job = gaussian_input::run(&Ctx::new(), GAUSSIAN_HYDROXYL).unwrap();
    assert_eq!(
        job.title.as_deref(),
        Some("Hydroxyl radical second title line")
    );
    assert_eq!(job.method.as_deref(), Some("hf"));
    assert_eq!(job.reference, Some(Reference::Unrestricted));
    assert_eq!(job.basis.as_deref(), Some("sto-3g"));
    assert_eq!(job.task, Task::Optimize);
    assert_eq!((job.charge, job.multiplicity), (0, 2));
    assert!(job.resources.is_empty());
    // `Units=AU`: the numbers are bohr and are stored as written.
    assert_eq!(job.molecule.atoms[0].z, 8);
    assert_eq!(job.molecule.atoms[1].z, 1);
    assert_eq!(
        job.molecule.atoms[1].position.z.to_bits(),
        1.8324_f64.to_bits()
    );
    assert_eq!(
        job.unmapped,
        strings(&[
            "Pop=Full",
            "Opt=(MaxCycles=50)",
            "freeze code -1 on atom 2",
            "section at line 13: B 1 2 F"
        ])
    );
}

#[test]
fn an_orca_deck_reads_into_a_neutral_job() {
    let job = orca_input::run(&Ctx::new(), ORCA_WATER).unwrap();
    assert_eq!(job.program, Program::Orca);
    assert_eq!(job.title, None);
    assert_eq!(job.method.as_deref(), Some("b3lyp"));
    assert_eq!(job.basis.as_deref(), Some("def2-svp"));
    assert_eq!(job.task, Task::OptimizeThenFrequencies);
    assert_eq!((job.charge, job.multiplicity), (0, 1));
    assert_eq!(
        job.resources,
        pairs(&[("maxcore", "2000"), ("pal", "nprocs 4")])
    );
    // Comments are gone, including the one closed by a second `#`.
    assert_eq!(
        job.blocks,
        pairs(&[("scf", "MaxIter 200\nTolE 1e-8  TolMaxP 1e-6")])
    );
    assert_eq!(
        job.unmapped,
        strings(&["TightSCF", "D3BJ", "RIJCOSX", "def2/J", "%scf block"])
    );
    assert_geometry(&job.molecule.atoms, &WATER_ANGSTROM);
}

#[test]
fn a_pyscf_script_reads_into_a_neutral_job_without_being_run() {
    let job = pyscf_input::run(&Ctx::new(), PYSCF_WATER).unwrap();
    assert_eq!(job.program, Program::Pyscf);
    assert_eq!(job.method.as_deref(), Some("b3lyp"));
    assert_eq!(job.reference, Some(Reference::Restricted));
    assert_eq!(job.basis.as_deref(), Some("cc-pvdz"));
    assert_eq!(job.task, Task::SinglePoint);
    assert_eq!((job.charge, job.multiplicity), (0, 1));
    assert_eq!(
        job.unmapped,
        strings(&[
            "molecule setting `verbose` (line 14)",
            "mf.conv_tol = 1e-10",
            "print(energy)"
        ])
    );
    assert_geometry(&job.molecule.atoms, &WATER_ANGSTROM);
}

#[test]
fn the_three_decks_of_one_molecule_give_one_molecule() {
    let ctx = Ctx::new();
    let gaussian = gaussian_input::run(&ctx, GAUSSIAN_WATER).unwrap();
    let orca = orca_input::run(&ctx, ORCA_WATER).unwrap();
    let pyscf = pyscf_input::run(&ctx, PYSCF_WATER).unwrap();
    assert_eq!(gaussian.molecule, orca.molecule);
    assert_eq!(gaussian.molecule, pyscf.molecule);
    // The same functional name from two programs is kept apart by `program`.
    assert_eq!(gaussian.method, orca.method);
    assert_ne!(gaussian.program, orca.program);
}

fn gaussian_deck(route: &str, specification: &str) -> String {
    format!("{route}\n\ntitle\n\n{specification}\n\n")
}

#[test]
fn gaussian_routes_place_every_keyword_or_list_it() {
    let read = |route: &str| {
        gaussian_input::run(&Ctx::new(), &gaussian_deck(route, "0 1\nHe 0 0 0")).unwrap()
    };
    let job = read("# hf/sto-3g");
    assert_eq!(
        (job.method.as_deref(), job.basis.as_deref(), job.task),
        (Some("hf"), Some("sto-3g"), Task::SinglePoint)
    );
    assert!(job.unmapped.is_empty());

    // Method and basis without a slash, in either order and any case.
    let job = read("#N cc-pVTZ CCSD(T) SP");
    assert_eq!(
        (job.method.as_deref(), job.basis.as_deref()),
        (Some("ccsd(t)"), Some("cc-pvtz"))
    );
    assert!(job.unmapped.is_empty());

    // The print level is a level only when it stands alone.
    let job = read("#PBE1PBE/def2TZVP force");
    assert_eq!(
        (job.method.as_deref(), job.basis.as_deref(), job.task),
        (Some("pbe1pbe"), Some("def2tzvp"), Task::Gradient)
    );

    // A method this layer does not know is still the method, by position.
    let job = read("# UNewFunctional/6-311+G(2d,p) freq=noraman");
    assert_eq!(job.method.as_deref(), Some("unewfunctional"));
    assert_eq!(job.reference, None);
    assert_eq!(job.basis.as_deref(), Some("6-311+g(2d,p)"));
    assert_eq!(job.task, Task::Frequencies);
    assert_eq!(job.unmapped, strings(&["freq=noraman"]));

    let job = read(
        "# ROB3LYP/6-31G* opt=(ts,calcfc,noeigentest) scrf=(pcm,solvent=water) nosymm iop(3/33=1) geom=connectivity units=(ang,deg)",
    );
    assert_eq!(job.reference, Some(Reference::RestrictedOpen));
    assert_eq!(job.method.as_deref(), Some("b3lyp"));
    assert_eq!(job.task, Task::Optimize);
    assert_eq!(
        job.unmapped,
        strings(&[
            "opt=(ts,calcfc,noeigentest)",
            "scrf=(pcm,solvent=water)",
            "nosymm",
            "iop(3/33=1)",
            "geom=connectivity",
            "units=(ang,deg)"
        ])
    );

    let job = read("# blyp/tzvp/tzvpfit");
    assert_eq!(job.unmapped, strings(&["density-fitting basis `tzvpfit`"]));
}

#[test]
fn no_keyword_is_dropped_silently() {
    // Whatever is written in a route or on a `!` line is either understood
    // or in `unmapped`: random tokens that are no keyword must all be listed.
    let mut rng = Rng::new(0x0dd);
    let alphabet = b"abcdefghijklmnopqrstuvwxyz0123456789-";
    for _ in 0..200 {
        let tokens: Vec<String> = (0..=rng.below(5))
            .map(|_| {
                let body: String = (0..3 + rng.below(8))
                    .map(|_| char::from(alphabet[rng.below(alphabet.len())]))
                    .collect();
                format!("zq{body}x")
            })
            .collect();
        let route = format!("# hf/sto-3g {}", tokens.join(" "));
        let job =
            gaussian_input::run(&Ctx::new(), &gaussian_deck(&route, "0 1\nHe 0 0 0")).unwrap();
        assert_eq!(job.unmapped, tokens);
        let deck = format!("! HF STO-3G {}\n* xyz 0 1\nHe 0 0 0\n*\n", tokens.join(" "));
        let job = orca_input::run(&Ctx::new(), &deck).unwrap();
        assert_eq!(job.unmapped, tokens);
    }
}

#[test]
#[allow(clippy::too_many_lines, reason = "one table of cases")]
fn gaussian_decks_that_cannot_be_read_faithfully_are_refused() {
    let deck = |route: &str, specification: &str| gaussian_deck(route, specification);
    let cases = [
        (
            "gaussian_input:line 6",
            "Z-matrix",
            deck("# hf/sto-3g", "0 1\nO\nH 1 0.96\nH 1 0.96 2 104.5"),
        ),
        (
            "gaussian_input:line 8",
            "Z-matrix",
            deck("# hf/sto-3g", "0 1\nO 0 0 0\nH 0 0 0.96\nH 1 0.96 2 104.5"),
        ),
        (
            "gaussian_input:line 7",
            "Z-matrix",
            deck("# hf/sto-3g", "0 1\nO 0 0 0\nH 1 0.96"),
        ),
        (
            "gaussian_input:line 1",
            "checkpoint",
            deck("# hf/sto-3g geom=check", "0 1\nHe 0 0 0"),
        ),
        (
            "gaussian_input:line 1",
            "checkpoint",
            deck("# hf/sto-3g Geom=(AllCheck,NewDefinition)", "0 1\nHe 0 0 0"),
        ),
        (
            "gaussian_input:line 1",
            "option `furlongs` of `Units`",
            deck("# hf/sto-3g units=furlongs", "0 1\nHe 0 0 0"),
        ),
        (
            "gaussian_input:line 1",
            "two methods",
            deck("# hf/sto-3g mp2", "0 1\nHe 0 0 0"),
        ),
        (
            "gaussian_input:line 1",
            "two basis sets",
            deck("# hf/sto-3g 6-31g", "0 1\nHe 0 0 0"),
        ),
        (
            "gaussian_input:line 1",
            "never closed",
            deck("# hf/sto-3g opt=(ts", "0 1\nHe 0 0 0"),
        ),
        (
            "gaussian_input:line 1",
            "empty side",
            deck("# hf/", "0 1\nHe 0 0 0"),
        ),
        (
            "gaussian_input:line 5",
            "expected `charge multiplicity`",
            deck("# hf/sto-3g", "0\nHe 0 0 0"),
        ),
        (
            "gaussian_input:line 5",
            "expected `charge multiplicity`",
            deck("# hf/sto-3g", "zero 1\nHe 0 0 0"),
        ),
        (
            "gaussian_input:line 5",
            "several charge and multiplicity pairs",
            deck("# hf/sto-3g", "0 1 0 1 0 1\nHe 0 0 0"),
        ),
        (
            "gaussian_input:line 5",
            "no atoms follow",
            deck("# hf/sto-3g", "0 1"),
        ),
        (
            "gaussian_input:line 6",
            "not a finite number",
            deck("# hf/sto-3g", "0 1\nHe 0 0 zz"),
        ),
        (
            "gaussian_input:line 6",
            "not a finite number",
            deck("# hf/sto-3g", "0 1\nHe 0 0 nan"),
        ),
        (
            "gaussian_input:line 6",
            "unknown element",
            deck("# hf/sto-3g", "0 1\nFr 0 0 0"),
        ),
        (
            "gaussian_input:line 6",
            "atom label",
            deck("# hf/sto-3g", "0 1\nH(Iso=2) 0 0 0"),
        ),
        (
            "gaussian_input:line 6",
            "atom label",
            deck("# hf/sto-3g", "0 1\nC-CT-0.1 0 0 0"),
        ),
        (
            "gaussian_input:line 6",
            "dummy, ghost",
            deck("# hf/sto-3g", "0 1\nBq 0 0 0"),
        ),
        (
            "gaussian_input:line 6",
            "expected `symbol x y z`",
            deck("# hf/sto-3g", "0 1\nHe 0"),
        ),
        (
            "gaussian_input.mol.mult",
            "parity",
            deck("# hf/sto-3g", "0 2\nHe 0 0 0"),
        ),
        (
            "gaussian_input:line 3",
            "--Link1--",
            "# hf/sto-3g\n\n--Link1--\n".to_owned(),
        ),
        (
            "gaussian_input:line 1",
            "expected a `%` line or the route",
            "hf/sto-3g\n".to_owned(),
        ),
        (
            "gaussian_input",
            "no route section",
            "%chk=a.chk\n".to_owned(),
        ),
        (
            "gaussian_input",
            "before its title",
            "# hf/sto-3g\n".to_owned(),
        ),
        (
            "gaussian_input",
            "before its charge",
            "# hf/sto-3g\n\ntitle\n".to_owned(),
        ),
    ];
    for (location, needle, text) in cases {
        let message = refusal(gaussian_input::run, &text);
        assert!(
            message.starts_with(location),
            "{location:?} not at the head of {message:?}"
        );
        assert!(message.contains(needle), "{needle:?} not in {message:?}");
    }
}

fn orca_deck(keywords: &str, rest: &str) -> String {
    format!("! {keywords}\n{rest}")
}

#[test]
fn orca_keywords_units_and_references_are_placed() {
    let geometry = "* xyz 0 1\nHe 0.0 0.0 1.5\n*\n";
    let read =
        |keywords: &str| orca_input::run(&Ctx::new(), &orca_deck(keywords, geometry)).unwrap();
    let job = read("HF STO-3G");
    assert_eq!(
        (job.method.as_deref(), job.basis.as_deref(), job.task),
        (Some("hf"), Some("sto-3g"), Task::SinglePoint)
    );
    assert!((job.molecule.atoms[0].position.z - 1.5 / ANGSTROM_PER_BOHR).abs() < 1e-12);

    // `Bohrs` changes the unit of the geometry wherever it stands.
    let job = orca_input::run(&Ctx::new(), &format!("{geometry}! hf sto-3g\n! Bohrs\n")).unwrap();
    assert_eq!(
        job.molecule.atoms[0].position.z.to_bits(),
        1.5_f64.to_bits()
    );
    assert!(job.unmapped.is_empty());

    let job = read("UKS PBE0 def2-TZVP EnGrad");
    assert_eq!(job.reference, Some(Reference::Unrestricted));
    assert_eq!(
        (job.method.as_deref(), job.task),
        (Some("pbe0"), Task::Gradient)
    );
    let job = read("ROHF cc-pVDZ");
    assert_eq!(
        (job.method.as_deref(), job.reference),
        (Some("hf"), Some(Reference::RestrictedOpen))
    );
    let job = read("DLPNO-CCSD(T) aug-cc-pVTZ aug-cc-pVTZ/C TightPNO NumFreq");
    assert_eq!(job.method.as_deref(), Some("dlpno-ccsd(t)"));
    assert_eq!(job.task, Task::Frequencies);
    assert_eq!(
        job.unmapped,
        strings(&["aug-cc-pVTZ/C", "TightPNO", "NumFreq"])
    );
    let job = read("B3LYP def2-SVP OptTS");
    assert_eq!(job.task, Task::Optimize);
    assert_eq!(job.unmapped, strings(&["OptTS"]));

    // Single-line commands and the star header without a space.
    let deck = "! hf sto-3g\n%base \"job\"\n%moinp \"old.gbw\"\n*xyz 1 2\nHe 0 0 0\n*\n";
    let job = orca_input::run(&Ctx::new(), deck).unwrap();
    assert_eq!((job.charge, job.multiplicity), (1, 2));
    assert_eq!(job.resources, pairs(&[("base", "\"job\"")]));
    assert_eq!(job.unmapped, strings(&["%moinp \"old.gbw\""]));
}

#[test]
#[allow(clippy::too_many_lines, reason = "one table of cases")]
fn orca_decks_that_cannot_be_read_faithfully_are_refused() {
    let geometry = "* xyz 0 1\nHe 0 0 0\n*\n";
    let cases = [
        (
            "orca_input:line 2",
            "`*xyzfile`",
            "! hf sto-3g\n*xyzfile 0 1 water.xyz\n".to_owned(),
        ),
        (
            "orca_input:line 2",
            "internal coordinates",
            "! hf sto-3g\n* int 0 1\nO 0 0 0 0 0 0\n*\n".to_owned(),
        ),
        (
            "orca_input:line 2",
            "internal coordinates",
            "! hf sto-3g\n* gzmt 0 1\nO\n*\n".to_owned(),
        ),
        (
            "orca_input:line 2",
            "`%coords`",
            "! hf sto-3g\n%coords\n CTyp xyz\nend\n".to_owned(),
        ),
        (
            "orca_input:line 5",
            "$new_job",
            format!("! hf sto-3g\n{geometry}$new_job\n"),
        ),
        (
            "orca_input:line 5",
            "second geometry",
            format!("! hf sto-3g\n{geometry}{geometry}"),
        ),
        (
            "orca_input:line 4",
            "closes no block",
            "! hf sto-3g\n%basis\n NewGTO H \"cc-pVTZ\" end\nend\n".to_owned(),
        ),
        (
            "orca_input:line 2",
            "text after the `end`",
            "! hf sto-3g\n%geom Constraints {B 0 1 C} end end\n".to_owned(),
        ),
        (
            "orca_input:line 2",
            "never closed by `end`",
            "! hf sto-3g\n%scf\n MaxIter 5\n".to_owned(),
        ),
        (
            "orca_input:line 2",
            "never closed by `*`",
            "! hf sto-3g\n* xyz 0 1\nHe 0 0 0\n".to_owned(),
        ),
        (
            "orca_input:line 3",
            "the atom line",
            "! hf sto-3g\n* xyz 0 1\nQ -0.8 0 0 0\n*\n".to_owned(),
        ),
        (
            "orca_input:line 3",
            "atom label",
            "! hf sto-3g\n* xyz 0 1\nH(1) 0 0 0\n*\n".to_owned(),
        ),
        (
            "orca_input:line 3",
            "the atom line",
            "! hf sto-3g\n* xyz 0 1\nH 0 0 0 newgto \"sto-3g\" end\n*\n".to_owned(),
        ),
        (
            "orca_input:line 3",
            "atom label",
            "! hf sto-3g\n* xyz 0 1\nH: 0 0 0\n*\n".to_owned(),
        ),
        (
            "orca_input:line 3",
            "dummy, ghost",
            "! hf sto-3g\n* xyz 0 1\nDA 0 0 0\n*\n".to_owned(),
        ),
        (
            "orca_input:line 3",
            "not a finite number",
            "! hf sto-3g\n* xyz 0 1\nHe 0 0 inf\n*\n".to_owned(),
        ),
        (
            "orca_input:line 3",
            "unknown element",
            "! hf sto-3g\n* xyz 0 1\nFr 0 0 0\n*\n".to_owned(),
        ),
        (
            "orca_input:line 2",
            "expected `* xyz charge multiplicity`",
            "! hf sto-3g\n* xyz 0\nHe 0 0 0\n*\n".to_owned(),
        ),
        (
            "orca_input:line 2",
            "expected `* xyz charge multiplicity`",
            "! hf sto-3g\n* cartesian 0 1\n*\n".to_owned(),
        ),
        (
            "orca_input:line 1",
            "two methods",
            format!("! hf b3lyp sto-3g\n{geometry}"),
        ),
        (
            "orca_input:line 2",
            "is not a `!` line",
            format!("! hf sto-3g\nMaxIter 200\n{geometry}"),
        ),
        (
            "orca_input:line 2",
            "no block name",
            format!("! hf sto-3g\n%\n{geometry}"),
        ),
        ("orca_input", "no `* xyz", "! hf sto-3g\n".to_owned()),
        (
            "orca_input",
            "no atoms",
            "! hf sto-3g\n* xyz 0 1\n*\n".to_owned(),
        ),
        (
            "orca_input.mol.mult",
            "parity",
            "! hf sto-3g\n* xyz 0 2\nHe 0 0 0\n*\n".to_owned(),
        ),
    ];
    for (location, needle, text) in cases {
        let message = refusal(orca_input::run, &text);
        assert!(
            message.starts_with(location),
            "{location:?} not at the head of {message:?}"
        );
        assert!(message.contains(needle), "{needle:?} not in {message:?}");
    }
}

#[test]
fn pyscf_scripts_in_the_literal_shape_read_in_their_variants() {
    let ctx = Ctx::new();
    // Attribute style, a list for `atom`, bohr, an open shell, Hartree-Fock.
    let script = "import pyscf\nfrom pyscf import scf\nmol = pyscf.gto.Mole()\nmol.atom = [['O', (0, 0, 0)], [1, 0.0, 0.0, 1.8324]]\nmol.basis = 'sto-3g'\nmol.spin = 1\nmol.unit = 'Bohr'\nmol.symmetry = True\nmol.build()\nmf = scf.UHF(mol).run()\n";
    let job = pyscf_input::run(&ctx, script).unwrap();
    assert_eq!((job.charge, job.multiplicity), (0, 2));
    assert_eq!(job.method.as_deref(), Some("hf"));
    assert_eq!(job.reference, Some(Reference::Unrestricted));
    assert_eq!(job.basis.as_deref(), Some("sto-3g"));
    assert_eq!(job.molecule.atoms[1].z, 1);
    assert_eq!(
        job.molecule.atoms[1].position.z.to_bits(),
        1.8324_f64.to_bits()
    );
    assert_eq!(job.unmapped, strings(&["mol.symmetry = True"]));

    // One-line string, `;` separators, commas, chained build, xc keyword.
    let script = "from pyscf import gto, dft\nm = gto.Mole(atom=\"He 0 0 0; He, 0, 0, 3.0\", basis='def2-svp').build(charge=1, spin=1, unit='ANG')\nks = m.UKS(xc='PBE0')\nks.kernel()\n";
    let job = pyscf_input::run(&ctx, script).unwrap();
    assert_eq!((job.charge, job.multiplicity), (1, 2));
    assert_eq!(job.method.as_deref(), Some("pbe0"));
    assert!((job.molecule.atoms[1].position.z - 3.0 / ANGSTROM_PER_BOHR).abs() < 1e-12);
    assert!(job.unmapped.is_empty());

    // Kohn-Sham with no functional named is the package default.
    let script = "from pyscf import gto, dft\nmol = gto.M(atom='He 0 0 0')\nmf = dft.KS(mol)\n";
    let job = pyscf_input::run(&ctx, script).unwrap();
    assert_eq!(job.method.as_deref(), Some(pyscf_input::DEFAULT_XC));
    assert_eq!(job.reference, None);
    assert_eq!(job.basis, None);
    assert_eq!(
        job.unmapped,
        strings(&["no kernel() or run() call on the mean-field object"])
    );

    // A molecule and nothing else: no method, nothing unmapped.
    let job = pyscf_input::run(
        &ctx,
        "from pyscf import gto\nmol = gto.M(atom='He 0 0 0', basis='sto-3g')\n",
    )
    .unwrap();
    assert_eq!(job.method, None);
    assert!(job.unmapped.is_empty());

    // What follows the mean field is listed, statement by statement.
    let script = "from pyscf import gto, scf, cc\nmol = gto.M(atom='He 0 0 0', basis='cc-pvdz')\nmf = scf.RHF(mol).density_fit().run()\nmycc = cc.CCSD(mf).run()\net = mycc.ccsd_t()\n";
    let job = pyscf_input::run(&ctx, script).unwrap();
    assert_eq!(job.method.as_deref(), Some("hf"));
    assert_eq!(
        job.unmapped,
        strings(&[
            "mf = scf.RHF(mol).density_fit().run()",
            "mycc = cc.CCSD(mf).run()",
            "et = mycc.ccsd_t()",
            "no kernel() or run() call on the mean-field object"
        ])
    );
}

#[test]
#[allow(clippy::too_many_lines, reason = "one table of cases")]
fn pyscf_scripts_that_would_have_to_be_run_are_refused() {
    let head = "from pyscf import gto, scf\n";
    let cases = [
        (
            "pyscf_input:line 2",
            "`for` statement",
            "for r in [0.7, 0.8]:\n    mol = gto.M(atom='H 0 0 0; H 0 0 %f' % r)\n",
        ),
        (
            "pyscf_input:line 2",
            "`def` statement",
            "def build():\n    return gto.M(atom='H 0 0 0')\n",
        ),
        (
            "pyscf_input:line 2",
            "`if` statement",
            "if __name__ == '__main__':\n    mol = gto.M(atom='He 0 0 0')\n",
        ),
        (
            "pyscf_input:line 2",
            "`with` statement",
            "with open('g.xyz') as f:\n    geom = f.read()\n",
        ),
        (
            "pyscf_input:line 3",
            "indented statement",
            "x = 1\n  y = 2\n",
        ),
        (
            "pyscf_input:line 3",
            "`atom` that is not a literal",
            "geom = 'He 0 0 0'\nmol = gto.M(atom=geom)\n",
        ),
        (
            "pyscf_input:line 2",
            "`atom` that is not a literal",
            "mol = gto.M(atom='H 0 0 0; H 0 0 %f' % 0.74)\n",
        ),
        (
            "pyscf_input:line 2",
            "`atom` that is not a literal",
            "mol = gto.M(atom='H 0 0 0; H 0 0 {}'.format(0.74))\n",
        ),
        (
            "pyscf_input:line 2",
            "`atom` that is not a literal",
            "mol = gto.M(atom='H 0 0 0;' + 'H 0 0 1')\n",
        ),
        (
            "pyscf_input:line 2",
            "adjacent string literals",
            "mol = gto.M(atom='H 0 0 0;' 'H 0 0 1')\n",
        ),
        (
            "pyscf_input:line 2",
            "`f`-prefixed string",
            "mol = gto.M(atom=f'H 0 0 0; H 0 0 {r}')\n",
        ),
        (
            "pyscf_input:line 2",
            "`basis` that is not a literal",
            "mol = gto.M(atom='He 0 0 0', basis=name)\n",
        ),
        (
            "pyscf_input:line 2",
            "dictionary for `basis`",
            "mol = gto.M(atom='He 0 0 0', basis={'He': 'sto-3g'})\n",
        ),
        (
            "pyscf_input:line 2",
            "`charge` that is not a literal",
            "mol = gto.M(atom='He 0 0 0', charge=1+1)\n",
        ),
        (
            "pyscf_input:line 2",
            "`spin` must be",
            "mol = gto.M(atom='He 0 0 0', spin=None)\n",
        ),
        (
            "pyscf_input:line 2",
            "`spin` must be",
            "mol = gto.M(atom='He 0 0 0', spin=-1)\n",
        ),
        (
            "pyscf_input:line 2",
            "`charge` must be",
            "mol = gto.M(atom='He 0 0 0', charge=0.5)\n",
        ),
        (
            "pyscf_input:line 2",
            "`unit` must be",
            "mol = gto.M(atom='He 0 0 0', unit='furlong')\n",
        ),
        (
            "pyscf_input:line 2",
            "`basis` must be",
            "mol = gto.M(atom='He 0 0 0', basis=3)\n",
        ),
        (
            "pyscf_input:line 2",
            "positional or computed argument",
            "mol = gto.M('He 0 0 0')\n",
        ),
        (
            "pyscf_input:line 3",
            "second molecule",
            "a = gto.M(atom='He 0 0 0')\nb = gto.M(atom='Ne 0 0 0')\n",
        ),
        (
            "pyscf_input:line 3",
            "second `atom` setting",
            "mol = gto.M(atom='He 0 0 0')\nmol.atom = 'Ne 0 0 0'\n",
        ),
        (
            "pyscf_input:line 4",
            "second mean-field object",
            "mol = gto.M(atom='He 0 0 0')\na = scf.RHF(mol)\nb = scf.UHF(mol)\n",
        ),
        (
            "pyscf_input:line 3",
            "other than the molecule",
            "mol = gto.M(atom='He 0 0 0')\nmf = scf.RHF(other)\n",
        ),
        (
            "pyscf_input:line 3",
            "`xc` that is not a literal",
            "mol = gto.M(atom='He 0 0 0')\nmf = mol.RKS(xc=functional)\n",
        ),
        (
            "pyscf_input:line 2",
            "chained on the molecule",
            "mol = gto.M(atom='He 0 0 0').set(verbose=0)\n",
        ),
        (
            "pyscf_input:line 3",
            "the atom entry",
            "mol = gto.M(atom='''He 0 0 0\nH 1 0.96\n''')\n",
        ),
        (
            "pyscf_input:line 2",
            "atom label",
            "mol = gto.M(atom='H1 0 0 0')\n",
        ),
        (
            "pyscf_input:line 2",
            "dummy, ghost",
            "mol = gto.M(atom='ghost 0 0 0')\n",
        ),
        (
            "pyscf_input:line 3",
            "unknown element",
            "mol = gto.M(atom='''He 0 0 0\nFr 0 0 1''')\n",
        ),
        (
            "pyscf_input:line 2",
            "list entry must be",
            "mol = gto.M(atom=[['He', 0, 0]])\n",
        ),
        (
            "pyscf_input:line 2",
            "list entry must be",
            "mol = gto.M(atom=['He', 0, 0, 0])\n",
        ),
        (
            "pyscf_input:line 2",
            "`atom` must be",
            "mol = gto.M(atom=3)\n",
        ),
        (
            "pyscf_input:line 2",
            "names no atoms",
            "mol = gto.M(atom='')\n",
        ),
        (
            "pyscf_input:line 2",
            "never closed",
            "mol = gto.M(atom='He 0 0 0\n",
        ),
        (
            "pyscf_input:line 2",
            "bracket is never closed",
            "mol = gto.M(atom='He 0 0 0'\n",
        ),
        (
            "pyscf_input.mol.mult",
            "parity",
            "mol = gto.M(atom='He 0 0 0', spin=1)\n",
        ),
        ("pyscf_input", "builds no molecule", "print('hello')\n"),
    ];
    for (location, needle, body) in cases {
        let message = refusal(pyscf_input::run, &format!("{head}{body}"));
        assert!(
            message.starts_with(location),
            "{location:?} not at the head of {message:?}"
        );
        assert!(message.contains(needle), "{needle:?} not in {message:?}");
    }
}

/// The optimised water geometry both log fixtures end with, in angstrom.
const WATER_FINAL: [(u32, [f64; 3]); 3] = [
    (8, [0.0, 0.0, 0.119_262]),
    (1, [0.0, 0.763_239, -0.477_047]),
    (1, [0.0, -0.763_239, -0.477_047]),
];

#[test]
fn a_gaussian_log_gives_its_last_energy_geometry_and_frequencies() {
    let log = gaussian_log::run(&Ctx::new(), GAUSSIAN_LOG).unwrap();
    assert!(log.normal_termination);
    assert_eq!(log.job_steps, 2);
    assert_eq!((log.charge, log.multiplicity), (Some(0), Some(1)));
    assert_eq!(
        log.scf_energy.map(f64::to_bits),
        Some((-76.408_953_326_3_f64).to_bits())
    );
    assert_eq!(log.scf_method.as_deref(), Some("RB3LYP"));
    assert_eq!(log.scf_cycles, Some(1));
    assert_eq!(log.scf_done_count, 3);
    assert_eq!(log.optimization_converged, Some(true));
    assert_eq!(log.frequencies, Some(vec![1713.0153, 3727.3731, 3849.4287]));
    assert_geometry(log.standard_orientation.as_deref().unwrap(), &WATER_FINAL);
    assert_geometry(log.input_orientation.as_deref().unwrap(), &WATER_FINAL);
    assert_eq!(
        log.flags,
        strings(&["2 job steps in one log: each field holds the last value printed"])
    );
}

#[test]
fn an_orca_output_gives_its_last_energies_geometry_and_frequencies() {
    let log = orca_log::run(&Ctx::new(), ORCA_LOG).unwrap();
    assert!(log.normal_termination);
    assert_eq!((log.charge, log.multiplicity), (Some(0), Some(1)));
    assert_eq!(
        log.scf_energy.map(f64::to_bits),
        Some((-76.321_987_65_f64).to_bits())
    );
    assert_eq!((log.scf_converged, log.scf_cycles), (Some(true), Some(7)));
    assert_eq!(
        log.final_single_point_energy.map(f64::to_bits),
        Some((-76.323_098_765_432_f64).to_bits())
    );
    assert_eq!(log.optimization_converged, Some(true));
    assert_eq!(
        log.frequencies,
        Some(vec![
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1639.47, 3807.54, 3903.25
        ])
    );
    assert_geometry(log.geometry.as_deref().unwrap(), &WATER_FINAL);
    assert!(log.flags.is_empty(), "{:?}", log.flags);
}

#[test]
fn logs_of_failed_or_truncated_runs_say_so() {
    let ctx = Ctx::new();
    // Cut before the final termination line: no longer a normal termination.
    let cut = &GAUSSIAN_LOG[..GAUSSIAN_LOG.rfind(" Normal termination").unwrap()];
    let log = gaussian_log::run(&ctx, cut).unwrap();
    assert!(
        log.normal_termination,
        "the first step's termination line is still the last one seen"
    );
    assert_eq!(log.job_steps, 1);
    let cut = &GAUSSIAN_LOG[..GAUSSIAN_LOG.find(" Normal termination").unwrap()];
    let log = gaussian_log::run(&ctx, cut).unwrap();
    assert!(!log.normal_termination);
    assert_eq!(log.frequencies, None);

    let failed = " SCF Done:  E(RHF) =  -1.5     A.U. after   64 cycles\n >>>>>>>>>> Convergence criterion not met.\n Optimization stopped.\n    -- Number of steps exceeded,  NStep= 20\n Error termination via Lnk1e in /g16/l9999.exe at Tue Oct 13 2026.\n Error termination via Lnk1e in /g16/l9999.exe at Tue Oct 13 2026.\n";
    let log = gaussian_log::run(&ctx, failed).unwrap();
    assert!(!log.normal_termination);
    assert_eq!(log.job_steps, 1);
    assert_eq!(log.optimization_converged, Some(false));
    assert_eq!(log.scf_energy, Some(-1.5));
    assert_eq!(log.flags.len(), 4, "{:?}", log.flags);
    assert!(log.flags[0].starts_with("line 2: the SCF did not converge"));
    assert!(log.flags[1].starts_with("line 3: the optimization stopped"));
    assert!(log.flags[2].starts_with("line 5: error termination"));

    let hp = " Harmonic frequencies (cm**-1)\n Frequencies ---  1713.0153  3727.3731\n Frequencies --   1713.02   3727.37\n";
    let log = gaussian_log::run(&ctx, hp).unwrap();
    assert_eq!(log.frequencies, Some(vec![1713.02, 3727.37]));
    assert!(log.flags[0].contains("high-precision"));

    let failed = "                      *           SCF NOT CONVERGED AFTER 125 CYCLES      *\nFINAL SINGLE POINT ENERGY (Wavefunction not fully converged!)   -76.123456789012\n     The optimization did not converge but reached the maximum number of\nORCA finished by error termination in SCF\n";
    let log = orca_log::run(&ctx, failed).unwrap();
    assert!(!log.normal_termination);
    assert_eq!(log.scf_converged, Some(false));
    assert_eq!(log.optimization_converged, Some(false));
    assert_eq!(log.final_single_point_energy, Some(-76.123_456_789_012));
    assert_eq!(log.flags.len(), 4, "{:?}", log.flags);

    // A file that is not a log reads as an empty record, never as a success.
    let empty = gaussian_log::run(&ctx, "hello\n").unwrap();
    assert!(!empty.normal_termination && empty.scf_energy.is_none() && empty.flags.is_empty());
    let empty = orca_log::run(&ctx, "hello\n").unwrap();
    assert!(!empty.normal_termination && empty.scf_energy.is_none() && empty.geometry.is_none());
}

#[test]
#[allow(clippy::too_many_lines, reason = "one table of cases")]
fn recognised_log_lines_that_do_not_parse_are_errors_with_their_line() {
    let rule = " ---------------------------------------------------------------------";
    let table = |rows: &str| {
        format!(
            " Standard orientation:\n{rule}\n Center Atomic Atomic Coordinates (Angstroms)\n Number Number Type X Y Z\n{rule}\n{rows}"
        )
    };
    let gaussian: Vec<(&str, &str, String)> = vec![
        (
            "gaussian_log:line 1",
            "`SCF Done` line",
            " SCF Done:  E(RHF) =  ********     A.U. after   10 cycles\n".to_owned(),
        ),
        (
            "gaussian_log:line 1",
            "`SCF Done` line",
            " SCF Done:  E(RHF) =  -1.0\n".to_owned(),
        ),
        (
            "gaussian_log:line 2",
            "frequency \"***\"",
            " x\n Frequencies --   1713.0   ***\n".to_owned(),
        ),
        (
            "gaussian_log:line 1",
            "frequency line",
            " Frequencies --\n".to_owned(),
        ),
        (
            "gaussian_log:line 1",
            "charge and multiplicity line",
            " Charge =  x Multiplicity = 1\n".to_owned(),
        ),
        (
            "gaussian_log:line 1",
            "cut short",
            table("      1          8           0        0.0    0.0    0.1\n"),
        ),
        (
            "gaussian_log:line 1",
            "cut short",
            " Standard orientation:\n".to_owned(),
        ),
        (
            "gaussian_log:line 1",
            "not followed by its table",
            " Standard orientation:\n a\n b\n c\n d\n e\n".to_owned(),
        ),
        (
            "gaussian_log:line 6",
            "row that does not read",
            table(&format!("      1          8        0.0\n{rule}\n")),
        ),
        (
            "gaussian_log:line 6",
            "not a finite number",
            table(&format!(
                "      1          8           0        0.0    ****    0.1\n{rule}\n"
            )),
        ),
        (
            "gaussian_log:line 6",
            "atomic number 0",
            table(&format!(
                "      1          0           0        0.0    0.0    0.1\n{rule}\n"
            )),
        ),
        (
            "gaussian_log:line 6",
            "atomic number -2",
            table(&format!(
                "      1         -2           0        0.0    0.0    0.1\n{rule}\n"
            )),
        ),
        (
            "gaussian_log:line 6",
            "no symbol for atomic number 87",
            table(&format!(
                "      1         87           0        0.0    0.0    0.1\n{rule}\n"
            )),
        ),
    ];
    for (location, needle, text) in gaussian {
        let message = message(gaussian_log::run(&Ctx::new(), &text).expect_err(&text));
        assert!(
            message.starts_with(location),
            "{location:?} not at the head of {message:?}"
        );
        assert!(message.contains(needle), "{needle:?} not in {message:?}");
    }
    // The older five-column table reads too.
    let old = table(&format!(
        "    1          8             0.000000    0.000000    0.119262\n{rule}\n"
    ));
    let log = gaussian_log::run(&Ctx::new(), &old).unwrap();
    assert_geometry(
        log.standard_orientation.as_deref().unwrap(),
        &WATER_FINAL[..1],
    );

    let orca: Vec<(&str, &str, &str)> = vec![
        (
            "orca_log:line 2",
            "`Total Energy` line",
            "TOTAL SCF ENERGY\nTotal Energy       :          ******** Eh\n",
        ),
        (
            "orca_log:line 1",
            "final-energy line",
            "FINAL SINGLE POINT ENERGY       ********\n",
        ),
        (
            "orca_log:line 1",
            "no cycle count",
            "  *  SCF CONVERGED AFTER  ** CYCLES  *\n",
        ),
        (
            "orca_log:line 1",
            "`....` line",
            " Total Charge           Charge          ....    x\n",
        ),
        (
            "orca_log:line 1",
            "no rows under it",
            "CARTESIAN COORDINATES (ANGSTROEM)\n---------------------------------\n\n",
        ),
        (
            "orca_log:line 3",
            "coordinate row",
            "CARTESIAN COORDINATES (ANGSTROEM)\n---------------------------------\n  O      0.000000    0.000000\n",
        ),
        (
            "orca_log:line 3",
            "unknown element",
            "CARTESIAN COORDINATES (ANGSTROEM)\n---------------------------------\n  Fr     0.000000    0.000000    0.0\n",
        ),
        (
            "orca_log:line 3",
            "dummy, ghost",
            "CARTESIAN COORDINATES (ANGSTROEM)\n---------------------------------\n  DA     0.000000    0.000000    0.0\n",
        ),
        (
            "orca_log:line 1",
            "no table under it",
            "VIBRATIONAL FREQUENCIES\n-----------------------\n\nsomething else\n",
        ),
        (
            "orca_log:line 4",
            "expected mode 1",
            "VIBRATIONAL FREQUENCIES\n\n   0:         0.00 cm**-1\n   2:         0.00 cm**-1\n",
        ),
        (
            "orca_log:line 3",
            "not a finite number",
            "VIBRATIONAL FREQUENCIES\n\n   0:         **** cm**-1\n",
        ),
    ];
    for (location, needle, text) in orca {
        let message = message(orca_log::run(&Ctx::new(), text).expect_err(text));
        assert!(
            message.starts_with(location),
            "{location:?} not at the head of {message:?}"
        );
        assert!(message.contains(needle), "{needle:?} not in {message:?}");
    }
    // A `Total Energy` line outside the SCF block is not the SCF energy.
    let elsewhere = orca_log::run(&Ctx::new(), "Total Energy       :   -1.0 Eh\n").unwrap();
    assert_eq!(elsewhere.scf_energy, None);
}

#[test]
fn every_reader_honours_its_context() {
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let starved = Ctx::new().with_memory_limit(64);
    let cancel = |result: Option<QError>| assert!(matches!(result, Some(QError::Cancelled { .. })));
    let starve =
        |result: Option<QError>| assert!(matches!(result, Some(QError::MemoryExceeded { .. })));
    cancel(gaussian_input::run(&cancelled, GAUSSIAN_WATER).err());
    cancel(orca_input::run(&cancelled, ORCA_WATER).err());
    cancel(pyscf_input::run(&cancelled, PYSCF_WATER).err());
    cancel(gaussian_log::run(&cancelled, GAUSSIAN_LOG).err());
    cancel(orca_log::run(&cancelled, ORCA_LOG).err());
    starve(gaussian_input::run(&starved, GAUSSIAN_WATER).err());
    starve(orca_input::run(&starved, ORCA_WATER).err());
    starve(pyscf_input::run(&starved, PYSCF_WATER).err());
    starve(gaussian_log::run(&starved, GAUSSIAN_LOG).err());
    starve(orca_log::run(&starved, ORCA_LOG).err());
}

#[test]
fn mutated_decks_and_logs_return_and_never_panic() {
    let dictionary = [
        "\n",
        "\n\n",
        " ",
        "#",
        "!",
        "%",
        "*",
        "=",
        "(",
        ")",
        "[",
        "]",
        "'",
        "\"",
        "'''",
        ",",
        ";",
        "/",
        "\\",
        "0 1",
        "opt=(",
        "end",
        "* xyz 0 1",
        "units=bohr",
        "gto.M(",
        "atom=",
        ".kernel()",
        "for x in y:",
        "    ",
        "SCF Done:  E(",
        " Standard orientation:",
        "Frequencies -- ",
        "CARTESIAN COORDINATES (ANGSTROEM)",
        "VIBRATIONAL FREQUENCIES",
        "   0:   1.0 cm**-1",
        "1e400",
        "nan",
        "Xe",
        "99999999999999999999",
        " ---------------------------------------------------------------------",
    ];
    let mut rng = Rng::new(0x319);
    let ctx = Ctx::new();
    let decks: [(Reader, &str); 4] = [
        (gaussian_input::run, GAUSSIAN_WATER),
        (gaussian_input::run, GAUSSIAN_HYDROXYL),
        (orca_input::run, ORCA_WATER),
        (pyscf_input::run, PYSCF_WATER),
    ];
    let (mut accepted, mut refused) = (0, 0);
    for round in 0..4000 {
        let (reader, seed) = decks[round % decks.len()];
        match reader(&ctx, &mutate(&mut rng, seed, &dictionary)) {
            Ok(job) => {
                accepted += 1;
                assert_eq!(job.charge, job.molecule.charge);
                assert_eq!(job.multiplicity, job.molecule.multiplicity);
                assert!(!job.molecule.atoms.is_empty());
            }
            Err(_) => refused += 1,
        }
    }
    assert!(
        accepted > 200 && refused > 500,
        "{accepted} accepted, {refused} refused"
    );
    for _ in 0..1500 {
        // A log reader returns a record or an error; both are fine, a panic is not.
        let _ = gaussian_log::run(&ctx, &mutate(&mut rng, GAUSSIAN_LOG, &dictionary));
        let _ = orca_log::run(&ctx, &mutate(&mut rng, ORCA_LOG, &dictionary));
    }
}

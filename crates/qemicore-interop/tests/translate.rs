//! Foreign decks translated into native jobs: the supported subset of each
//! program, every refusal, and the report.
mod common;

use common::{Rng, mutate};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_interop::chem::translate::{Report, Translation, run};
use qemicore_interop::chem::{ForeignJob, gaussian_input, orca_input, pyscf_input};
use serde_json::{Value, json};

const WATER: &str = "O 0.0 0.0 0.11779\nH 0.0 0.755453 -0.471161\nH 0.0 -0.755453 -0.471161\n";

fn gaussian(route: &str, charge_line: &str, atoms: &str) -> ForeignJob {
    let deck = format!("{route}\n\ntitle\n\n{charge_line}\n{atoms}\n");
    gaussian_input::run(&Ctx::new(), &deck).unwrap_or_else(|e| panic!("{e}\n{deck}"))
}

fn orca(head: &str, charge_line: &str, atoms: &str) -> ForeignJob {
    let deck = format!("{head}\n* xyz {charge_line}\n{atoms}*\n");
    orca_input::run(&Ctx::new(), &deck).unwrap_or_else(|e| panic!("{e}\n{deck}"))
}

fn pyscf(molecule: &str, rest: &str) -> ForeignJob {
    let script = format!(
        "from pyscf import gto, scf, dft\nmol = gto.M(atom='O 0 0 0.11779; H 0 0.755453 \
         -0.471161; H 0 -0.755453 -0.471161', {molecule})\n{rest}\n"
    );
    pyscf_input::run(&Ctx::new(), &script).unwrap_or_else(|e| panic!("{e}\n{script}"))
}

fn translate(job: &ForeignJob) -> Translation {
    run(&Ctx::new(), job).unwrap()
}

/// The job of a deck that must translate, as the JSON document it is.
fn document(job: &ForeignJob) -> (Value, Report) {
    let translation = translate(job);
    let report = translation.report.clone();
    let spec = translation.into_job().unwrap_or_else(|e| panic!("{e}"));
    // The document survives a trip through its own text.
    let text = serde_json::to_string(&spec).unwrap();
    let back: JobSpec = serde_json::from_str(&text).unwrap();
    assert_eq!(back, spec);
    assert_eq!(back.content_hash().unwrap(), spec.content_hash().unwrap());
    (serde_json::to_value(&spec).unwrap(), report)
}

/// The blocking entries of a deck that must not translate.
fn blocked(job: &ForeignJob) -> String {
    let translation = translate(job);
    assert!(translation.job.is_none(), "{:?}", translation.report);
    let listed: Vec<String> = translation
        .report
        .blocking
        .iter()
        .map(|e| format!("{}: {}", e.keyword, e.note))
        .collect();
    assert!(!listed.is_empty());
    match translation.into_job() {
        Err(QError::Unsupported { what, .. }) => {
            assert!(what.contains("block its translation"), "{what}");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
    listed.join(" | ")
}

fn has(entries: &[qemicore_interop::chem::translate::Entry], keyword: &str, needle: &str) -> bool {
    entries
        .iter()
        .any(|e| e.keyword.eq_ignore_ascii_case(keyword) && e.note.contains(needle))
}

/// The geometry the three water decks share, as the translation writes it:
/// ångström, shortest digits of the stored value.
fn geom(job: &ForeignJob) -> String {
    let mut text = String::new();
    for atom in &job.molecule.atoms {
        let angstrom = |bohr: f64| format!("{:?}", bohr * 0.529_177_210_903);
        text.push_str(atom.symbol().unwrap());
        for bohr in [atom.position.x, atom.position.y, atom.position.z] {
            text.push(' ');
            text.push_str(&angstrom(bohr));
        }
        text.push('\n');
    }
    text
}

#[test]
fn a_gaussian_hartree_fock_deck_is_the_job_written_by_hand() {
    let job = gaussian("%nprocshared=4\n%mem=2GB\n# HF/STO-3G", "0 1", WATER);
    let (doc, report) = document(&job);
    // Written by hand: every key the document has, and no other.
    let expected = json!({
        "schema": "job/0.1",
        "mol": {"geom": geom(&job), "charge": 0, "mult": 1, "format": "xyz"},
        "task": {"prop": "energy"},
        "method": {"method": "HF", "basis": "STO-3G"},
        "rng_seed": 0,
    });
    assert_eq!(doc, expected);
    // The geometry is the deck's to the last digit but one.
    let first = doc["mol"]["geom"]
        .as_str()
        .unwrap()
        .lines()
        .next()
        .unwrap()
        .to_owned();
    let z: f64 = first.split(' ').nth(3).unwrap().parse().unwrap();
    assert!((z - 0.11779).abs() < 1e-15, "{first}");
    assert!(has(&report.mapped, "hf", "method.method = \"HF\""));
    assert!(has(&report.mapped, "sto-3g", "method.basis = \"STO-3G\""));
    assert!(has(&report.ignored, "%nprocshared=4", "resource"));
    assert!(has(&report.ignored, "%mem=2GB", "resource"));
    assert!(has(
        &report.differences,
        "SCF convergence",
        "engine.convergence"
    ));
    assert!(has(
        &report.differences,
        "basis-set data",
        "Basis Set Exchange"
    ));
    assert!(report.blocking.is_empty() && report.defaults.is_empty());
    // No functional, so nothing is said about a grid.
    assert!(
        !report
            .differences
            .iter()
            .any(|e| e.keyword == "integration grid")
    );
}

#[test]
fn gaussian_methods_references_and_tasks_map_to_their_native_names() {
    let method = |route: &str, charge: &str| {
        let atoms = if charge == "0 1" {
            WATER
        } else {
            "O 0 0 0\nH 0 0 0.97\n"
        };
        document(&gaussian(route, charge, atoms)).0
    };
    assert_eq!(method("# RHF/6-31G", "0 1")["method"]["method"], "RHF");
    assert_eq!(method("# UHF/6-31G", "0 2")["method"]["method"], "UHF");
    assert_eq!(method("# ROHF/6-31G", "0 2")["method"]["method"], "ROHF");
    // An open shell without a prefix is UHF in Gaussian and in the native HF.
    assert_eq!(method("# HF/6-31G", "0 2")["method"]["method"], "HF");
    let pbe = method("# PBEPBE/6-31G(d)", "0 1");
    assert_eq!(
        pbe["method"],
        json!({"method": "HF", "functional": "PBE", "basis": "6-31G*"})
    );
    assert_eq!(
        method("# UPBE1PBE/cc-pVDZ", "0 2")["method"]["functional"],
        "PBE0"
    );
    assert_eq!(
        method("# UPBE1PBE/cc-pVDZ", "0 2")["method"]["method"],
        "UHF"
    );
    assert_eq!(
        method("# BLYP/6-31G(d,p)", "0 1")["method"]["basis"],
        "6-31G**"
    );
    assert_eq!(
        method("# SVWN5/STO-3G", "0 1")["method"]["functional"],
        "SVWN"
    );
    assert_eq!(
        method("# CCSD(T)/cc-pVDZ", "0 1")["method"]["method"],
        "CCSD(T)"
    );
    assert_eq!(method("# CCSD/cc-pVDZ", "0 1")["method"]["method"], "CCSD");
    // An open-shell MP2 is UMP2 in both.
    assert_eq!(method("# MP2/cc-pVDZ", "0 2")["method"]["method"], "MP2");
    assert_eq!(method("# UMP2/cc-pVDZ", "0 2")["method"]["method"], "MP2");

    for (keyword, prop) in [
        ("SP", "energy"),
        ("Force", "gradient"),
        ("Opt", "optimize"),
        ("Freq", "frequencies"),
    ] {
        let job = gaussian(&format!("# HF/STO-3G {keyword}"), "0 1", WATER);
        let (doc, report) = document(&job);
        assert_eq!(doc["task"]["prop"], prop, "{keyword}");
        assert!(
            report
                .mapped
                .iter()
                .any(|e| e.note == format!("task.prop = \"{prop}\""))
        );
    }
    // A route with no method is Hartree-Fock, and the report says whose default.
    let (doc, report) = document(&gaussian("# STO-3G", "0 1", WATER));
    assert_eq!(doc["method"]["method"], "HF");
    assert!(has(
        &report.defaults,
        "method",
        "Gaussian's default is Hartree-Fock"
    ));
}

#[test]
fn the_frozen_core_of_a_correlated_method_is_the_programs() {
    // Gaussian freezes the core by default; so the job does, and says so.
    let (doc, report) = document(&gaussian("# MP2/cc-pVDZ", "0 1", WATER));
    assert_eq!(doc["method"]["frozen_core"], "conventional");
    assert!(has(
        &report.defaults,
        "frozen core",
        "largest noble-gas core"
    ));
    // Stated in the deck, it is a mapping and not a default.
    for route in ["# MP2(FC)/cc-pVDZ", "# MP2=FC/cc-pVDZ", "# MP2(FC) cc-pVDZ"] {
        let (doc, report) = document(&gaussian(route, "0 1", WATER));
        assert_eq!(doc["method"]["frozen_core"], "conventional", "{route}");
        assert!(
            has(&report.mapped, "frozen core", "conventional"),
            "{route}"
        );
        assert!(report.defaults.is_empty(), "{route}");
    }
    for route in [
        "# MP2(Full)/cc-pVDZ",
        "# CCSD(T,Full)/cc-pVDZ",
        "# CCSD(Full) cc-pVDZ",
    ] {
        let (doc, report) = document(&gaussian(route, "0 1", WATER));
        assert!(doc["method"].get("frozen_core").is_none(), "{route}");
        assert!(
            has(&report.mapped, "frozen core", "all electrons"),
            "{route}"
        );
    }

    // ORCA's default is its own table: water has one oxygen, two core
    // electrons, one frozen orbital.
    let (doc, report) = document(&orca("! MP2 cc-pVDZ", "0 1", WATER));
    assert_eq!(doc["method"]["frozen_core"], 1);
    assert!(has(&report.defaults, "frozen core", "2 core electrons"));
    // LiH: ORCA freezes nothing where the noble-gas rule would freeze Li 1s.
    let lih = "Li 0 0 0\nH 0 0 1.6\n";
    let (doc, _) = document(&orca("! MP2 cc-pVDZ", "0 1", lih));
    assert_eq!(doc["method"]["frozen_core"], 0);
    let (doc, _) = document(&gaussian("# MP2/cc-pVDZ", "0 1", lih));
    assert_eq!(doc["method"]["frozen_core"], "conventional");
    // NaCl: ORCA freezes 2 + 10 electrons, six orbitals.
    let (doc, _) = document(&orca(
        "! CCSD(T) cc-pVDZ FrozenCore",
        "0 1",
        "Na 0 0 0\nCl 0 0 2.4\n",
    ));
    assert_eq!(doc["method"]["frozen_core"], 6);
    let (doc, report) = document(&orca("! MP2 cc-pVDZ NoFrozenCore", "0 1", WATER));
    assert!(doc["method"].get("frozen_core").is_none());
    assert!(has(&report.mapped, "frozen core", "all electrons"));

    // A frozen-core keyword where nothing is correlated is refused.
    let why = blocked(&orca("! HF cc-pVDZ FrozenCore", "0 1", WATER));
    assert!(why.contains("no correlation treatment"), "{why}");
    let why = blocked(&gaussian("# MP2(FC,SemiDirect)/cc-pVDZ", "0 1", WATER));
    assert!(why.contains("semidirect"), "{why}");
}

#[test]
fn a_functional_is_translated_only_where_it_is_the_same_functional() {
    let why = blocked(&gaussian("# B3LYP/6-31G(d)", "0 1", WATER));
    assert!(
        why.contains("VWN functional III") && why.contains("VWN5"),
        "{why}"
    );
    let why = blocked(&gaussian("# SVWN/STO-3G", "0 1", WATER));
    assert!(why.contains("VWN functional III"), "{why}");
    let why = blocked(&gaussian("# LSDA/STO-3G", "0 1", WATER));
    assert!(why.contains("VWN functional III"), "{why}");

    // The same name from ORCA is the native functional.
    let (doc, report) = document(&orca("! B3LYP cc-pVDZ", "0 1", WATER));
    assert_eq!(
        doc["method"],
        json!({"method": "HF", "functional": "B3LYP", "basis": "cc-pVDZ"})
    );
    assert!(has(&report.differences, "integration grid", "DEFGRID2"));
    assert!(has(&report.differences, "density fitting", "COSX"));
    let (_, report) = document(&orca("! B3LYP cc-pVDZ NORI NOCOSX", "0 1", WATER));
    assert!(
        !report
            .differences
            .iter()
            .any(|e| e.keyword == "density fitting")
    );
    assert!(has(&report.mapped, "NORI", "exact two-electron integrals"));
    let why = blocked(&orca("! B3LYP/G cc-pVDZ", "0 1", WATER));
    assert!(why.contains("VWN functional III"), "{why}");
    let why = blocked(&orca("! LDA cc-pVDZ", "0 1", WATER));
    assert!(why.contains("VWN-5A"), "{why}");
    assert_eq!(
        document(&orca("! PBE cc-pVDZ", "0 1", WATER)).0["method"]["functional"],
        "PBE"
    );
    assert_eq!(
        document(&orca("! PBE0 cc-pVDZ", "0 1", WATER)).0["method"]["functional"],
        "PBE0"
    );
    assert_eq!(
        document(&orca("! UKS BLYP cc-pVDZ", "0 1", WATER)).0["method"]["method"],
        "UHF"
    );

    // PySCF: b3lyp is refused, b3lyp5 is the native one, and the package's
    // default `lda,vwn` is SVWN while a bare `lda` is exchange only.
    let ks = |xc: &str| {
        pyscf(
            "basis='cc-pvdz'",
            &format!("mf = dft.RKS(mol)\nmf.xc = '{xc}'\nmf.kernel()"),
        )
    };
    let why = blocked(&ks("b3lyp"));
    assert!(why.contains("B3LYP_WITH_VWN5"), "{why}");
    let why = blocked(&ks("B3LYPG"));
    assert!(why.contains("VWN-RPA"), "{why}");
    assert_eq!(document(&ks("b3lyp5")).0["method"]["functional"], "B3LYP");
    assert_eq!(document(&ks("lda, vwn")).0["method"]["functional"], "SVWN");
    assert_eq!(document(&ks("PBE")).0["method"]["functional"], "PBE");
    assert_eq!(document(&ks("pbe0")).0["method"]["functional"], "PBE0");
    let why = blocked(&ks("lda"));
    assert!(why.contains("Slater exchange with no correlation"), "{why}");
    let default = pyscf("basis='sto-3g'", "mf = dft.RKS(mol)\nmf.kernel()");
    assert_eq!(document(&default).0["method"]["functional"], "SVWN");

    // A functional nobody listed, and a restricted open-shell Kohn-Sham.
    let why = blocked(&gaussian("# M062X/cc-pVDZ", "0 1", WATER));
    assert!(why.contains("not a method this translation maps"), "{why}");
    let why = blocked(&orca("! ROKS PBE cc-pVDZ", "0 3", WATER));
    assert!(why.contains("ROHF takes no functional"), "{why}");
}

#[test]
fn pure_and_cartesian_functions_are_compared_and_never_assumed() {
    // Gaussian's 6-31G(d) and the native one are both Cartesian: nothing to say.
    let (_, report) = document(&gaussian("# HF/6-31G(d)", "0 1", WATER));
    assert!(
        !report
            .differences
            .iter()
            .any(|e| e.keyword == "d functions")
    );
    // ORCA and PySCF use pure d functions for it: a different basis, listed.
    let (_, report) = document(&orca("! HF 6-31G*", "0 1", WATER));
    assert!(has(
        &report.differences,
        "d functions",
        "different basis sets"
    ));
    let (_, report) = document(&pyscf("basis='6-31g*'", "mf = scf.RHF(mol)\nmf.kernel()"));
    assert!(has(
        &report.differences,
        "d functions",
        "PySCF uses pure d functions"
    ));
    // The correlation-consistent sets are pure everywhere.
    for job in [
        gaussian("# HF/cc-pVDZ", "0 1", WATER),
        orca("! HF cc-pVDZ", "0 1", WATER),
        pyscf("basis='ccpvdz'", "mf = scf.RHF(mol)\nmf.kernel()"),
    ] {
        let (_, report) = document(&job);
        assert!(
            !report
                .differences
                .iter()
                .any(|e| e.keyword.ends_with("functions"))
        );
    }
    // Asked for explicitly, the other kind is a basis the library does not hold.
    let why = blocked(&gaussian("# HF/6-31G(d) 5D", "0 1", WATER));
    assert!(
        why.contains("pure d functions") && why.contains("Cartesian"),
        "{why}"
    );
    let why = blocked(&gaussian("# HF/cc-pVDZ 6D", "0 1", WATER));
    assert!(why.contains("Cartesian d functions"), "{why}");
    let (_, report) = document(&gaussian("# HF/6-31G(d) 6D", "0 1", WATER));
    assert!(has(&report.mapped, "d functions", "Cartesian d functions"));
    let (_, report) = document(&gaussian("# HF/cc-pVDZ 5D 7F", "0 1", WATER));
    assert!(has(&report.mapped, "d functions", "pure d functions"));
    // cc-pVDZ on water has no f function; neither has STO-3G a d function.
    assert!(has(&report.ignored, "7F", "no f function"));
    let (_, report) = document(&gaussian("# HF/STO-3G 5D", "0 1", WATER));
    assert!(has(&report.ignored, "5D", "no d function"));
}

#[test]
#[allow(clippy::too_many_lines, reason = "one table of cases")]
fn what_cannot_be_carried_blocks_the_translation_by_name() {
    let cases: Vec<(ForeignJob, &str)> = vec![
        (gaussian("# HF/def2QZVPP", "0 1", WATER), "basis set"),
        (gaussian("# HF", "0 1", WATER), "default is STO-3G"),
        (
            gaussian("# HF/cc-pVDZ-RIFIT", "0 1", WATER),
            "auxiliary fitting set",
        ),
        (gaussian("# HF/STO-3G Opt Freq", "0 1", WATER), "one task"),
        (gaussian("# HF/STO-3G Opt=Tight", "0 1", WATER), "Opt=Tight"),
        (
            gaussian("# HF/STO-3G SCRF=(CPCM,Solvent=Water)", "0 1", WATER),
            "IEFPCM",
        ),
        (
            gaussian("# HF/STO-3G EmpiricalDispersion=GD3BJ", "0 1", WATER),
            "EmpiricalDispersion=GD3BJ",
        ),
        (gaussian("# HF/STO-3G Pop=NBO", "0 1", WATER), "Pop=NBO"),
        (
            gaussian("# HF/Gen", "0 1", &format!("{WATER}\nO 0\nSTO-3G\n****\n")),
            "section at line",
        ),
        (
            gaussian(
                "# HF/STO-3G Opt",
                "0 1",
                "O 0 0.0 0.0 0.0\nH -1 0.0 0.0 0.96\nH 0 0.0 0.9 -0.3\n",
            ),
            "frozen during optimisation",
        ),
        (
            gaussian("# CCSD/cc-pVDZ", "0 2", "O 0 0 0\nH 0 0 0.97\n"),
            "closed-shell RHF reference",
        ),
        (
            gaussian("# ROMP2/cc-pVDZ", "0 2", "O 0 0 0\nH 0 0 0.97\n"),
            "restricted open-shell reference",
        ),
        (
            gaussian("# UMP2/cc-pVDZ", "0 1", WATER),
            "unrestricted reference",
        ),
        (
            gaussian("# MP4/cc-pVDZ", "0 1", WATER),
            "not a method this translation maps",
        ),
        (orca("! HF def2-QZVPP", "0 1", WATER), "basis set"),
        (
            orca("! HF sto-3g cc-pVDZ", "0 1", WATER),
            "superseded by `cc-pvdz`",
        ),
        (orca("! HF cc-pVDZ D3BJ", "0 1", WATER), "D3BJ"),
        (
            orca("! PBE cc-pVDZ RIJCOSX def2/J", "0 1", WATER),
            "RIJCOSX",
        ),
        (orca("! HF cc-pVDZ Opt Freq", "0 1", WATER), "one task"),
        (orca("! HF cc-pVDZ TightOpt", "0 1", WATER), "TightOpt"),
        (
            orca("! HF cc-pVDZ CPCM(water)", "0 1", WATER),
            "dielectric constant from ORCA's table",
        ),
        (
            orca("! HF cc-pVDZ CPCM", "0 1", WATER),
            "without an explicit dielectric",
        ),
        (
            orca("! HF cc-pVDZ\n%scf MaxIter 200 end", "0 1", WATER),
            "input block",
        ),
        (
            orca(
                "! HF cc-pVDZ CPCM\n%cpcm epsilon 80.4 refrac 1.33 end",
                "0 1",
                WATER,
            ),
            "every other setting",
        ),
        (
            orca("! HF cc-pVDZ CPCM\n%cpcm epsilon 0.5 end", "0 1", WATER),
            "at least 1",
        ),
        (
            orca("! MP2 cc-pVDZ CPCM\n%cpcm epsilon 80.4 end", "0 1", WATER),
            "RHF, UHF and Kohn-Sham only",
        ),
        (
            orca("! RI-MP2 cc-pVDZ", "0 1", WATER),
            "not a method this translation maps",
        ),
        (orca("! cc-pVDZ", "0 1", WATER), "names none"),
        (
            pyscf("basis='def2-qzvpp'", "mf = scf.RHF(mol)\nmf.kernel()"),
            "basis set",
        ),
        (
            pyscf(
                "basis='sto-3g'",
                "mf = scf.RHF(mol)\nmf.kernel()\nmymp = mp.MP2(mf).run()",
            ),
            "not a statement",
        ),
        (
            pyscf(
                "basis='sto-3g'",
                "mf = scf.RHF(mol).density_fit()\nmf.kernel()",
            ),
            "not a statement",
        ),
    ];
    for (job, needle) in cases {
        let why = blocked(&job);
        assert!(why.contains(needle), "{needle:?} not in {why:?}");
    }
    // An element the vendored basis does not cover blocks by the library's
    // own message, never by a neighbouring element's functions. Which K-Kr
    // elements STO-3G covers is the basis library's business, so the element
    // is found rather than named; past krypton the deck reader refuses first.
    let uncovered = (19..=36_u32).find(|&z| {
        let mol = qemicore_mol::Molecule::new(
            vec![qemicore_mol::Atom {
                z,
                position: qemicore_mol::Point::bohr(0.0, 0.0, 0.0),
            }],
            0,
            1 + z % 2,
        )
        .unwrap();
        qemicore_basis::library::BasisSet::build("STO-3G", &mol).is_err()
    });
    if let Some(z) = uncovered {
        let symbol = qemicore_mol::element::symbol(z).unwrap();
        let multiplicity = 1 + z % 2;
        let why = blocked(&gaussian(
            "# UHF/STO-3G",
            &format!("0 {multiplicity}"),
            &format!("{symbol} 0 0 0\n"),
        ));
        assert!(why.contains(&format!("element Z = {z}")), "{why}");
    }
}

/// Past argon the frozen core is written as the count each program's manual
/// gives, read from the report whether or not the basis then covers the atoms
/// (no vendored all-electron set covers most of Rb-Rn, so those decks then
/// block at the basis, by the library's own message).
#[test]
fn the_frozen_core_past_argon_is_each_programs_count() {
    let hbr = "Br 0 0 0\nH 0 0 1.414\n";
    let note = |job: &ForeignJob| -> String {
        let report = translate(job).report;
        report
            .defaults
            .iter()
            .chain(&report.mapped)
            .chain(&report.blocking)
            .filter(|e| e.keyword == "frozen core")
            .map(|e| e.note.clone())
            .collect::<Vec<_>>()
            .join(" | ")
    };
    // ORCA Table 7.15: Br 18, H 0.
    let why = note(&orca("! MP2 cc-pVDZ", "0 1", hbr));
    assert!(why.contains("method.frozen_core = 9"), "{why}");
    assert!(why.contains("18 core electrons"), "{why}");
    // Gaussian outside the 6-31G families: the argon core.
    let why = note(&gaussian("# MP2/cc-pVDZ", "0 1", hbr));
    assert!(why.contains("method.frozen_core = 9"), "{why}");
    assert!(why.contains("largest noble-gas core"), "{why}");
    // Inside them, the G2 convention also freezes bromine's 3d.
    let why = note(&gaussian("# MP2/6-31G*", "0 1", hbr));
    assert!(why.contains("method.frozen_core = 14"), "{why}");
    assert!(why.contains("G2 convention"), "{why}");
    // K and Ca keep their outer s and p core active in both: KCl is 10 + 10.
    let kcl = "K 0 0 0\nCl 0 0 2.67\n";
    for route in ["# MP2/cc-pVDZ", "# MP2/6-31G*"] {
        let why = note(&gaussian(route, "0 1", kcl));
        assert!(why.contains("method.frozen_core = 10"), "{route}: {why}");
    }
    // The G2 convention for a transition metal is not on the page: refused.
    let why = note(&gaussian("# MP2/6-31G*", "0 1", "Zn 0 0 0\n"));
    assert!(why.contains("not stated by its manual"), "{why}");
    assert!(
        translate(&gaussian("# MP2/6-31G*", "0 1", "Zn 0 0 0\n"))
            .job
            .is_none()
    );

    // Rb-Rn. Hydrogen iodide: ORCA's 36 for I; Gaussian's krypton core (36)
    // outside the 6-31G families and krypton core and 4d (46) inside them.
    let hi = "I 0 0 0\nH 0 0 1.61\n";
    let why = note(&orca("! MP2 cc-pVDZ", "0 1", hi));
    assert!(why.contains("method.frozen_core = 18"), "{why}");
    assert!(why.contains("36 core electrons"), "{why}");
    let why = note(&gaussian("# MP2/cc-pVDZ", "0 1", hi));
    assert!(why.contains("method.frozen_core = 18"), "{why}");
    let why = note(&gaussian("# MP2/6-31G*", "0 1", hi));
    assert!(why.contains("method.frozen_core = 23"), "{why}");
    // Caesium iodide: Cs keeps its 5s and 5p active (46), in both families.
    let csi = "Cs 0 0 0\nI 0 0 3.32\n";
    let why = note(&gaussian("# MP2/cc-pVDZ", "0 1", csi));
    assert!(why.contains("method.frozen_core = 41"), "{why}");
    let why = note(&gaussian("# MP2/6-31G*", "0 1", csi));
    assert!(why.contains("method.frozen_core = 46"), "{why}");
    // ORCA's sixth row: 46 for Au (Lu-Hg), 68 for Pb (Tl-Rn).
    let why = note(&orca("! MP2 cc-pVDZ", "0 1", "Au 0 0 0\nH 0 0 1.52\n"));
    assert!(why.contains("method.frozen_core = 23"), "{why}");
    let why = note(&orca("! MP2 cc-pVDZ", "0 1", "Pb 0 0 0\nO 0 0 1.92\n"));
    assert!(why.contains("method.frozen_core = 35"), "{why}");
    // Gaussian's G2 convention for a sixth-row p-block atom names the 5d and
    // not the 4f below it: refused, as for a transition metal.
    let why = note(&gaussian("# MP2/6-31G*", "0 1", "Pb 0 0 0\nO 0 0 1.92\n"));
    assert!(why.contains("not stated by its manual"), "{why}");
}

#[test]
fn an_explicit_dielectric_is_the_only_solvent_that_translates() {
    let job = orca(
        "! PBE cc-pVDZ CPCM\n%cpcm\n  epsilon 78.39\nend",
        "0 1",
        WATER,
    );
    let (doc, report) = document(&job);
    assert_eq!(doc["method"]["solvent"], "cpcm");
    assert_eq!(doc["method"]["dielectric"], 78.39);
    assert!(has(
        &report.mapped,
        "%cpcm epsilon",
        "method.dielectric = 78.39"
    ));
    assert!(has(&report.differences, "solvent cavity", "van der Waals"));
}

#[test]
fn harmless_keywords_are_listed_with_their_reason_and_dropped_from_nothing() {
    let job = gaussian(
        "#P HF/STO-3G NoSymm GFInput Pop=Full SCF=Tight Int=UltraFine",
        "0 1",
        WATER,
    );
    let (_, report) = document(&job);
    for keyword in ["NoSymm", "GFInput", "Pop=Full"] {
        assert!(
            report.ignored.iter().any(|e| e.keyword == keyword),
            "{keyword}"
        );
    }
    assert!(has(&report.differences, "SCF=Tight", "engine.convergence"));
    assert!(has(&report.differences, "Int=UltraFine", "engine.grid"));
    // Every keyword the reader could not place is somewhere in the report.
    for written in &job.unmapped {
        let lists = [
            &report.mapped,
            &report.ignored,
            &report.differences,
            &report.blocking,
        ];
        assert!(
            lists
                .iter()
                .any(|list| list.iter().any(|e| &e.keyword == written)),
            "{written}"
        );
    }

    let job = orca(
        "! HF cc-pVDZ TightSCF DefGrid3 MiniPrint\n%maxcore 2000\n%pal nprocs 4 end",
        "0 1",
        WATER,
    );
    let (_, report) = document(&job);
    assert!(has(&report.differences, "TightSCF", "engine.convergence"));
    assert!(has(&report.differences, "DefGrid3", "engine.grid"));
    assert!(report.ignored.iter().any(|e| e.keyword == "MiniPrint"));
    assert!(
        report
            .ignored
            .iter()
            .any(|e| e.keyword.starts_with("%maxcore"))
    );
    assert!(report.ignored.iter().any(|e| e.keyword.starts_with("%pal")));

    let job = pyscf(
        "basis='sto-3g', verbose=4",
        "mf = scf.RHF(mol)\nmf.conv_tol = 1e-10\ne = mf.kernel()\nprint(e)",
    );
    let (doc, report) = document(&job);
    assert_eq!(doc["method"]["method"], "RHF");
    assert!(
        report
            .differences
            .iter()
            .any(|e| e.keyword.contains("conv_tol"))
    );
    assert!(
        report
            .ignored
            .iter()
            .any(|e| e.keyword.starts_with("print"))
    );
}

#[test]
fn the_fixture_decks_translate_or_say_why_not() {
    let ctx = Ctx::new();
    // The Gaussian water deck: B3LYP, optimisation then frequencies, dispersion.
    let job = gaussian_input::run(&ctx, include_str!("fixtures/water_b3lyp.gjf")).unwrap();
    let why = blocked(&job);
    for needle in [
        "VWN functional III",
        "one task",
        "EmpiricalDispersion=GD3BJ",
    ] {
        assert!(why.contains(needle), "{needle:?} not in {why:?}");
    }
    // The ORCA one: RIJCOSX, D3, a block and two tasks. Its def2-SVP basis
    // is vendored since 2026-10-25 and no longer blocks.
    let job = orca_input::run(&ctx, include_str!("fixtures/water_b3lyp.inp")).unwrap();
    let why = blocked(&job);
    for needle in ["RIJCOSX", "D3BJ", "%scf block", "one task"] {
        assert!(why.contains(needle), "{needle:?} not in {why:?}");
    }
    assert!(!why.contains("def2-svp"), "{why}");
    // The PySCF one: its b3lyp is not the native one.
    let job = pyscf_input::run(&ctx, include_str!("fixtures/water_rks.py")).unwrap();
    let why = blocked(&job);
    assert!(why.contains("VWN-RPA"), "{why}");
    // The hydroxyl radical in bohr: a freeze code, an optimisation option and
    // a trailing section block it; the geometry is not what does.
    let job = gaussian_input::run(&ctx, include_str!("fixtures/hydroxyl_uhf_bohr.com")).unwrap();
    let why = blocked(&job);
    for needle in ["freeze code", "Opt=(MaxCycles=50)", "section at line"] {
        assert!(why.contains(needle), "{needle:?} not in {why:?}");
    }
}

#[test]
fn gaussian_comments_and_spaced_options_read_as_the_manual_says() {
    // "Comments begin with an exclamation point (!), which may appear
    // anywhere on a line", and spaces may surround the equals sign.
    let deck = "%mem=1GB ! memory\n# HF/STO-3G Opt = Tight ! the route\n! a comment line \
                between sections\n\nwater\n\n0 1 ! neutral singlet\nO 0.0 0.0 0.11779 ! \
                oxygen\n! a comment among the atoms\nH 0.0 0.755453 -0.471161\nH,0.0,-0.755453,\
                -0.471161\n\n";
    let job = gaussian_input::run(&Ctx::new(), deck).unwrap();
    assert_eq!(job.unmapped, ["Opt=Tight"]);
    assert_eq!(job.molecule.atoms.len(), 3);
    assert_eq!(job.resources, [("mem".to_owned(), "1GB".to_owned())]);
    // A refusal still names the line of the file, comments counted.
    let bad = "# HF/STO-3G\n! one\n! two\n\nwater\n\n0 1\nO 0.0 0.0 zero\n";
    match gaussian_input::run(&Ctx::new(), bad) {
        Err(QError::InvalidInput { field, .. }) => assert_eq!(field, "gaussian_input:line 8"),
        other => panic!("{other:?}"),
    }
    // ORCA: of two orbital basis sets the later is the deck's (manual §4.5).
    let job = orca("! HF sto-3g cc-pVDZ", "0 1", WATER);
    assert_eq!(job.basis.as_deref(), Some("cc-pvdz"));
    assert_eq!(
        job.unmapped,
        ["orbital basis `sto-3g`, superseded by `cc-pvdz`"]
    );
}

#[test]
fn the_context_is_honoured_and_mutated_decks_never_panic() {
    let cancelled = Ctx::new();
    let job = gaussian("# HF/STO-3G", "0 1", WATER);
    cancelled.cancel_token().cancel();
    assert!(matches!(
        run(&cancelled, &job),
        Err(QError::Cancelled { .. })
    ));

    let seeds = [
        include_str!("fixtures/water_b3lyp.gjf").to_owned(),
        format!("# PBEPBE/6-31G(d) Force 6D\n\nt\n\n0 1\n{WATER}\n"),
        format!("# MP2(Full)/cc-pVDZ\n\nt\n\n0 1\n{WATER}\n"),
        include_str!("fixtures/water_b3lyp.inp").to_owned(),
        format!("! MP2 cc-pVDZ NoFrozenCore CPCM\n%cpcm epsilon 80.4 end\n* xyz 0 1\n{WATER}*\n"),
        include_str!("fixtures/water_rks.py").to_owned(),
    ];
    let dictionary = [
        "(",
        ")",
        "=",
        ",",
        "/",
        "!",
        "#",
        "%",
        "*",
        "\n",
        "\n\n",
        " ",
        "mp2",
        "ccsd(t",
        "full",
        "fc",
        "5d",
        "10f",
        "b3lyp",
        "pbe0",
        "svwn5",
        "cc-pvdz",
        "6-31g(d)",
        "sto-3g",
        "opt",
        "freq",
        "uhf",
        "rohf",
        "0 2",
        "0 3",
        "Fe",
        "Li",
        "epsilon",
        "end",
        "cpcm",
        "nori",
        "frozencore",
        "scrf",
        "1e400",
        "nan",
    ];
    let mut rng = Rng::new(0x7_4a25);
    let ctx = Ctx::new();
    let (mut translated, mut blocked, mut unread) = (0, 0, 0);
    for round in 0..4000 {
        let mutated = mutate(&mut rng, &seeds[round % seeds.len()], &dictionary);
        let job = match round % seeds.len() {
            0..=2 => gaussian_input::run(&ctx, &mutated),
            3 | 4 => orca_input::run(&ctx, &mutated),
            _ => pyscf_input::run(&ctx, &mutated),
        };
        let Ok(job) = job else {
            unread += 1;
            continue;
        };
        let translation = run(&ctx, &job).unwrap();
        // A job exists exactly when nothing blocks, and then it serialises.
        assert_eq!(
            translation.job.is_some(),
            translation.report.blocking.is_empty()
        );
        match translation.job {
            Some(spec) => {
                translated += 1;
                let text = serde_json::to_string(&spec).unwrap();
                assert_eq!(serde_json::from_str::<JobSpec>(&text).unwrap(), spec);
            }
            None => blocked += 1,
        }
    }
    assert!(
        translated > 20 && blocked > 500 && unread > 500,
        "{translated} {blocked} {unread}"
    );
}

//! ORCA decks and outputs, held to what a real ORCA run did: ORCA 6.1.1.
//!
//! The five decks in `tests/fixtures/orca/decks/` whose names do not start
//! with `manual_` were run once, offline, by ORCA 6.1.1 on one core, and
//! `orca_2mkl -molden` was run on two of the results (see the README in
//! that directory for the date, the commands and the extraction script).
//! ORCA's licence restricts sharing the data the program generates, so its
//! output logs, molden files and the numbers extracted from them are **not**
//! committed (a decision of 2026-10-15): the tests that compare
//! with ORCA read `orca_results.json` — numbers and settings pulled out of
//! the logs by a separate Python script, written without reference to this
//! crate's readers — from the path in `QEMICORE_ORCA_RESULTS`, and are
//! ignored by default. No test runs ORCA or Python.
//!
//! What is checked:
//!
//! - **Decks.** Each deck ORCA ran is read and translated, and the job is
//!   held to what ORCA printed that it ran: charge, multiplicity, atoms in
//!   bohr, basis name, spin treatment, task, the frozen core of the MP2 job
//!   and the decomposition of ORCA's `B3LYP`. The `manual_*` decks, written
//!   in the style of the ORCA manual and not run, are held to the meaning the
//!   manual gives them.
//! - **The native engine on ORCA's molecules.** RHF/STO-3G and MP2/6-31G
//!   water and UHF/6-31G hydroxyl run natively on the translated jobs and are
//!   compared with ORCA's energies; the basis exponents ORCA wrote into its
//!   molden files are compared with the vendored sets.
//! - **Logs.** ORCA's own logs are read by [`orca_log::run`] in one test that
//!   needs the logs on disk and is therefore ignored by default
//!   (`QEMICORE_ORCA_RUNS=<dir> cargo test -- --ignored`). It was run on
//!   2026-10-15 against the logs of the run above and passed; the README
//!   records that.

use std::path::{Path, PathBuf};

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_corr::mp2::{self, Mp2Settings};
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::b3lyp::B3lyp;
use qemicore_interop::chem::translate::{self, Translation};
use qemicore_interop::chem::{ForeignJob, Reference, Task, orca_input, orca_log};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Screening};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::{ScfSettings, rhf, uhf};
use serde_json::Value;

/// Bohr per ångström as the translation writes coordinates (CODATA 2018).
const BOHR_ANGSTROM: f64 = 0.529_177_210_903;

/// The decks ORCA ran, by the name of the run.
const RUN: [&str; 5] = [
    "h2o_rhf_sto3g",
    "h2o_mp2_631g",
    "oh_uhf_631g",
    "h2o_b3lyp_def2svp",
    "h2o_hf_sto3g_opt_freq",
];

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/orca")
}

fn fixture(name: &str) -> String {
    let path = dir().join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The numbers extracted from ORCA's own run, which its licence keeps out
/// of the repository: read from the file named by `QEMICORE_ORCA_RESULTS`.
fn results() -> Value {
    let path = std::env::var("QEMICORE_ORCA_RESULTS")
        .expect("QEMICORE_ORCA_RESULTS=<path to orca_results.json from the extraction script>");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    serde_json::from_str(&text).expect("orca_results.json")
}

fn number(value: &Value) -> f64 {
    value
        .as_f64()
        .unwrap_or_else(|| panic!("not a number: {value}"))
}

fn close(a: f64, b: f64, tolerance: f64, what: &str) {
    assert!(
        (a - b).abs() <= tolerance,
        "{what}: {a} vs {b} (difference {:e}, tolerance {tolerance:e})",
        (a - b).abs()
    );
}

fn deck(name: &str) -> (ForeignJob, Translation) {
    let ctx = Ctx::new();
    let text = fixture(&format!("decks/{name}.inp"));
    let job = orca_input::run(&ctx, &text).unwrap_or_else(|e| panic!("{name}: {e}"));
    let translation = translate::run(&ctx, &job).unwrap_or_else(|e| panic!("{name}: {e}"));
    (job, translation)
}

fn has(entries: &[translate::Entry], keyword: &str) -> bool {
    entries.iter().any(|e| e.keyword == keyword)
}

/// The molecule a translated job describes, read back from its `xyz` text.
fn molecule_of(job: &JobSpec) -> Molecule {
    let doc = serde_json::to_value(job).unwrap();
    let mut atoms = Vec::new();
    for line in doc["mol"]["geom"].as_str().unwrap().lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() == 4 {
            let x: Vec<f64> = f[1..]
                .iter()
                .map(|v| v.parse::<f64>().unwrap() / BOHR_ANGSTROM)
                .collect();
            atoms.push(Atom::new(f[0], Point::bohr(x[0], x[1], x[2])).unwrap());
        }
    }
    let charge = i32::try_from(doc["mol"]["charge"].as_i64().unwrap()).unwrap();
    let mult = u32::try_from(doc["mol"]["mult"].as_u64().unwrap()).unwrap();
    Molecule::new(atoms, charge, mult).unwrap()
}

fn method_of(job: &JobSpec) -> Value {
    serde_json::to_value(job).unwrap()["method"].clone()
}

#[test]
#[ignore = "compares with numbers from ORCA's own run, which its licence keeps out of the repository: set QEMICORE_ORCA_RESULTS"]
fn decks_orca_ran_translate_to_what_orca_printed_that_it_ran() {
    let results = results();
    for name in RUN {
        let ran = &results["jobs"][name];
        assert_eq!(ran["program_version"], "6.1.1", "{name}");
        assert_eq!(ran["normal_termination"], true, "{name}");
        let (job, translation) = deck(name);
        // Charge, multiplicity and electrons.
        assert_eq!(
            i64::from(job.charge),
            ran["charge"].as_i64().unwrap(),
            "{name}"
        );
        assert_eq!(
            u64::from(job.multiplicity),
            ran["multiplicity"].as_u64().unwrap(),
            "{name}"
        );
        let electrons = job.molecule.nuclear_charge() - i64::from(job.charge);
        assert_eq!(electrons, ran["electrons"].as_i64().unwrap(), "{name}");
        // Atoms, in bohr, against ORCA's first `CARTESIAN COORDINATES
        // (A.U.)` block (printed to 1e-6; the two programs' bohr agree to
        // far better than that).
        let printed = ran["first_geometry_bohr"].as_array().unwrap();
        assert_eq!(job.molecule.atoms.len(), printed.len(), "{name}");
        for (atom, row) in job.molecule.atoms.iter().zip(printed) {
            assert_eq!(atom.symbol().unwrap(), row[0].as_str().unwrap(), "{name}");
            let p = atom.position;
            for (k, ours) in [p.x, p.y, p.z].into_iter().enumerate() {
                close(ours, number(&row[k + 1]), 6e-7, name);
            }
        }
        // The basis name as ORCA printed it.
        assert!(
            job.basis
                .as_deref()
                .unwrap()
                .eq_ignore_ascii_case(ran["basis_printed"].as_str().unwrap()),
            "{name}"
        );
        // The spin treatment: stated in the deck, or ORCA's choice (RHF for
        // a singlet) when it is not.
        let hf_type = ran["hf_type"].as_str().unwrap();
        match job.reference {
            Some(Reference::Restricted) => assert_eq!(hf_type, "RHF", "{name}"),
            Some(Reference::Unrestricted) => assert_eq!(hf_type, "UHF", "{name}"),
            Some(Reference::RestrictedOpen) => assert_eq!(hf_type, "ROHF", "{name}"),
            None => assert_eq!((hf_type, job.multiplicity), ("RHF", 1), "{name}"),
        }
        // The task: one energy, or an optimisation and then frequencies.
        match job.task {
            Task::SinglePoint => {
                assert_eq!(ran["final_single_point_energy_count"], 1, "{name}");
                assert_eq!(ran["optimization_converged"], false, "{name}");
            }
            Task::OptimizeThenFrequencies => {
                assert_eq!(ran["optimization_converged"], true, "{name}");
                assert_eq!(ran["frequencies_cm1"].as_array().unwrap().len(), 9);
            }
            other => panic!("{name}: {other:?}"),
        }
        what_the_translation_did(name, ran, &translation);
    }
}

/// What the translation of each deck ORCA ran must have done.
fn what_the_translation_did(name: &str, ran: &Value, translation: &Translation) {
    let report = &translation.report;
    let hf_type = ran["hf_type"].as_str().unwrap();
    match name {
        "h2o_rhf_sto3g" | "oh_uhf_631g" => {
            let method = method_of(translation.job.as_ref().unwrap());
            assert_eq!(method["method"], hf_type, "{name}");
            assert_eq!(ran["method"], "Hartree-Fock(GTOs)", "{name}");
        }
        "h2o_mp2_631g" => {
            // ORCA froze two core electrons; the translation writes that
            // default into the job as one frozen orbital.
            let method = method_of(translation.job.as_ref().unwrap());
            assert_eq!(method["method"], "MP2");
            assert_eq!(ran["mp2_frozen_core_electrons"], 2);
            assert_eq!(method["frozen_core"], 1);
            assert!(has(&report.defaults, "frozen core"));
        }
        "h2o_b3lyp_def2svp" => {
            // ORCA's B3LYP as it printed it: Slater exchange (α = 2/3)
            // with Becke 88 (β = 0.0042), LYP over VWN5, and the three
            // coefficients 0.20, 0.72, 0.81. That is the native B3LYP,
            // which is what the translation maps the name to.
            let dft = &ran["dft"];
            assert_eq!(ran["method"], "DFT(GTOs)");
            assert_eq!(dft["exchange"], "B88");
            assert_eq!(dft["correlation"], "LYP");
            assert_eq!(dft["lda_correlation"], "VWN-5");
            close(number(&dft["x_alpha"]), 2.0 / 3.0, 1e-6, "Slater alpha");
            close(number(&dft["becke_beta"]), 0.0042, 0.0, "Becke beta");
            close(
                number(&dft["fraction_hf_exchange"]),
                B3lyp.exact_exchange(),
                0.0,
                "a0",
            );
            close(number(&dft["scale_gga_exchange"]), 0.72, 0.0, "ax");
            close(number(&dft["scale_gga_correlation"]), 0.81, 0.0, "ac");
            assert!(
                report
                    .mapped
                    .iter()
                    .any(|e| e.keyword == "b3lyp" && e.note.contains("\"B3LYP\""))
            );
            // ORCA ran it with RI-J and COSX, which the report lists as a
            // difference from the exact native Fock build.
            assert_eq!(dft["rij_cosx"], true);
            assert_eq!(ran["ri_coulomb"], true);
            assert_eq!(ran["auxiliary_basis_printed"], "def2/J");
            assert!(has(&report.differences, "density fitting"));
            // def2-SVP is vendored since 2026-10-25 (all-electron H-Kr), so
            // nothing blocks and the deck is a job on that basis.
            assert!(report.blocking.is_empty(), "{:?}", report.blocking);
            let method = method_of(translation.job.as_ref().unwrap());
            assert_eq!(method["basis"], "def2-SVP");
        }
        "h2o_hf_sto3g_opt_freq" => {
            assert_eq!(report.blocking.len(), 1);
            assert_eq!(
                report.blocking[0].keyword,
                "optimisation followed by frequencies"
            );
        }
        _ => unreachable!(),
    }
}

#[test]
fn manual_style_decks_translate_to_what_the_manual_says_they_mean() {
    // A comment closed by a second `#` leaves `TightSCF` on the line, the
    // keyword lines add up, and neither D3BJ nor an %scf block is dropped
    // silently: both block, while the functional and basis map.
    let (job, translation) = deck("manual_pbe0_d3bj");
    assert_eq!(job.method.as_deref(), Some("pbe0"));
    assert_eq!(job.reference, Some(Reference::Restricted));
    assert_eq!(job.unmapped, ["TightSCF", "D3BJ", "%scf block"]);
    assert_eq!(job.blocks.len(), 1);
    let keywords: Vec<&str> = translation
        .report
        .blocking
        .iter()
        .map(|e| e.keyword.as_str())
        .collect();
    assert_eq!(keywords, ["D3BJ", "%scf block"]);
    assert!(translation.job.is_none());
    let co = job.molecule.atoms[1].position;
    close(co.z, 1.128 / BOHR_ANGSTROM, 1e-12, "C-O distance");

    // CCSD(T): ORCA freezes the oxygen 1s by default (manual §7.12).
    let (_, translation) = deck("manual_ccsdt_water");
    let method = method_of(translation.job.as_ref().unwrap());
    assert_eq!(method["method"], "CCSD(T)");
    assert_eq!(method["frozen_core"], 1);

    // UKS B3LYP/6-31G* optimisation of a doublet: an unrestricted B3LYP job,
    // with the warning that ORCA's 6-31G* has pure d functions.
    let (job, translation) = deck("manual_uks_b3lyp_methyl");
    assert_eq!(
        (job.multiplicity, job.task, job.reference),
        (2, Task::Optimize, Some(Reference::Unrestricted))
    );
    let method = method_of(translation.job.as_ref().unwrap());
    assert_eq!(
        (method["method"].as_str(), method["functional"].as_str()),
        (Some("UHF"), Some("B3LYP"))
    );
    assert!(has(&translation.report.differences, "d functions"));

    // B3LYP/G is the VWN3 form and is refused, not mapped to B3LYP.
    let (_, translation) = deck("manual_b3lyp_g");
    assert_eq!(translation.report.blocking[0].keyword, "b3lyp/g");

    // A geometry in another file, and a block nested in a block, are refused
    // by name rather than read wrongly.
    let ctx = Ctx::new();
    let message = orca_input::run(&ctx, &fixture("decks/manual_xyzfile.inp"))
        .unwrap_err()
        .to_string();
    assert!(message.contains("*xyzfile"), "{message}");
    let message = orca_input::run(&ctx, &fixture("decks/manual_newgto.inp"))
        .unwrap_err()
        .to_string();
    assert!(message.contains("nests another block"), "{message}");
}

fn settings() -> ScfSettings {
    ScfSettings {
        convergence: 1e-10,
        max_iterations: 200,
        ..ScfSettings::default()
    }
}

#[test]
#[ignore = "compares with numbers from ORCA's own run, which its licence keeps out of the repository: set QEMICORE_ORCA_RESULTS"]
fn native_rhf_and_mp2_on_orcas_water_give_orcas_energies() {
    let results = results();
    let ctx = Ctx::new();
    let engine = MdEngine::new();

    // RHF/STO-3G on the translated job.
    let (_, translation) = deck("h2o_rhf_sto3g");
    let job = translation.job.unwrap();
    let mol = molecule_of(&job);
    let ran = &results["jobs"]["h2o_rhf_sto3g"];
    // The geometry went through ångström text and back; the nuclear
    // repulsion is the check that it is ORCA's geometry.
    close(
        mol.nuclear_repulsion().unwrap(),
        number(&ran["nuclear_repulsion"]),
        1e-10,
        "nuclear repulsion",
    );
    let basis = BasisSet::build(method_of(&job)["basis"].as_str().unwrap(), &mol).unwrap();
    assert_eq!(basis.n_functions(), 7);
    let scf = rhf::run(&ctx, &mol, &basis, &engine, settings()).unwrap();
    // Apart by the rounding of the basis data: the STO-3G data of the two
    // programs differ in their last digits (PySCF's run put its STO-3G
    // energy at the same distance).
    close(
        scf.energy_total,
        number(&ran["total_scf_energy"]),
        5e-8,
        "RHF/STO-3G",
    );
    // Orbital energies against the 15 digits orca_2mkl wrote.
    let molden = results["molden"]["h2o_rhf_sto3g"]["orbitals"]
        .as_array()
        .unwrap();
    assert_eq!(molden.len(), scf.orbital_energies.len());
    for (ours, theirs) in scf.orbital_energies.iter().zip(molden) {
        close(*ours, number(&theirs["energy"]), 2e-7, "RHF orbital energy");
    }

    // MP2/6-31G with ORCA's frozen core, on the translated job.
    let (_, translation) = deck("h2o_mp2_631g");
    let job = translation.job.unwrap();
    let method = method_of(&job);
    let mol = molecule_of(&job);
    let ran = &results["jobs"]["h2o_mp2_631g"];
    let basis = BasisSet::build(method["basis"].as_str().unwrap(), &mol).unwrap();
    assert_eq!(
        basis.n_functions(),
        usize::try_from(ran["basis_functions"].as_u64().unwrap()).unwrap()
    );
    let scf = rhf::run(&ctx, &mol, &basis, &engine, settings()).unwrap();
    close(
        scf.energy_total,
        number(&ran["total_scf_energy"]),
        2e-8,
        "RHF/6-31G",
    );
    let eri = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .unwrap();
    let frozen = usize::try_from(method["frozen_core"].as_u64().unwrap()).unwrap();
    let corr = mp2::run(
        &ctx,
        &eri,
        &scf.coefficients,
        &scf.orbital_energies,
        scf.n_occupied,
        Mp2Settings {
            frozen_core: Some(frozen),
            ..Mp2Settings::default()
        },
    )
    .unwrap();
    assert_eq!(corr.frozen_core, 1);
    // ORCA prints the correlation energy to nine decimals; the two 6-31G
    // data sets differ in the eighth digit of some exponents (see the basis
    // test), which moves it by about the printed precision. Not freezing the
    // core would move it by about 2e-3.
    close(
        corr.correlation,
        number(&ran["mp2_correlation_energy"]),
        5e-8,
        "MP2 correlation (frozen core)",
    );
}

#[test]
#[ignore = "compares with numbers from ORCA's own run, which its licence keeps out of the repository: set QEMICORE_ORCA_RESULTS"]
fn native_uhf_on_orcas_hydroxyl_gives_orcas_energy() {
    let results = results();
    let ctx = Ctx::new();
    let (_, translation) = deck("oh_uhf_631g");
    let job = translation.job.unwrap();
    let mol = molecule_of(&job);
    let ran = &results["jobs"]["oh_uhf_631g"];
    // This deck is in ångström. ORCA's ångström-to-bohr factor is slightly
    // smaller than the CODATA 2018 one the reader uses, so the bond lands a
    // little shorter there and the repulsion a little higher; the water
    // decks, given in bohr, agree to rounding above.
    let ratio = number(&ran["nuclear_repulsion"]) / mol.nuclear_repulsion().unwrap();
    close(ratio, 1.0, 1e-8, "ORCA's bohr against CODATA 2018");
    let basis = BasisSet::build(method_of(&job)["basis"].as_str().unwrap(), &mol).unwrap();
    let scf = uhf::run(&ctx, &mol, &basis, &MdEngine::new(), settings()).unwrap();
    close(
        scf.energy_total,
        number(&ran["total_scf_energy"]),
        2e-8,
        "UHF/6-31G",
    );
    close(scf.s_squared, number(&ran["s_squared"]), 1e-6, "<S^2>");
}

#[test]
#[ignore = "compares with numbers from ORCA's own run, which its licence keeps out of the repository: set QEMICORE_ORCA_RESULTS"]
fn orcas_basis_exponents_are_the_vendored_ones() {
    // orca_2mkl writes each shell with its exponents; for STO-3G and 6-31G
    // on O and H they are the vendored sets', shell by shell (compared per
    // atom and angular momentum, since the two programs order shells
    // differently) — to the digits ORCA carries, which are fewer than the
    // vendored (Basis Set Exchange) data's. That rounding is the size of the
    // difference between the two programs' energies.
    let results = results();
    for (run, basis_name) in [("h2o_rhf_sto3g", "STO-3G"), ("oh_uhf_631g", "6-31G")] {
        let (_, translation) = deck(run);
        let mol = molecule_of(translation.job.as_ref().unwrap());
        let basis = BasisSet::build(basis_name, &mol).unwrap();
        let shells = results["molden"][run]["shells"].as_array().unwrap();
        let mut theirs: Vec<(usize, u32, Vec<f64>)> = shells
            .iter()
            .map(|s| {
                let atom = usize::try_from(s["atom"].as_u64().unwrap()).unwrap() - 1;
                let l = match s["l"].as_str().unwrap() {
                    "s" => 0,
                    "p" => 1,
                    "d" => 2,
                    other => panic!("{other}"),
                };
                let exps = s["exponents"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(number)
                    .collect();
                (atom, l, exps)
            })
            .collect();
        let mut ours: Vec<(usize, u32, Vec<f64>)> = basis
            .shells
            .iter()
            .map(|s| (s.atom, s.l, s.exponents.clone()))
            .collect();
        let key = |a: &(usize, u32, Vec<f64>), b: &(usize, u32, Vec<f64>)| {
            (a.0, a.1).cmp(&(b.0, b.1)).then(b.2[0].total_cmp(&a.2[0]))
        };
        theirs.sort_by(key);
        ours.sort_by(key);
        assert_eq!(ours.len(), theirs.len(), "{run}");
        for (o, t) in ours.iter().zip(&theirs) {
            assert_eq!((o.0, o.1, o.2.len()), (t.0, t.1, t.2.len()), "{run}");
            for (a, b) in o.2.iter().zip(&t.2) {
                close(*a, *b, 5e-7 * b.abs(), run);
            }
        }
    }
}

/// The value after `label` on the last line that holds it, read as the
/// first number found there.
fn last_number_after(text: &str, label: &str) -> Option<f64> {
    text.lines().rev().find_map(|line| {
        let (_, rest) = line.split_once(label)?;
        rest.split(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
            .find(|t| t.parse::<f64>().is_ok())
            .and_then(|t| t.parse().ok())
    })
}

#[test]
#[ignore = "needs ORCA's own logs, which its licence keeps out of the repository: set QEMICORE_ORCA_RUNS"]
fn orca_logs_read_as_orca_printed_them() {
    let runs = std::env::var("QEMICORE_ORCA_RUNS")
        .expect("QEMICORE_ORCA_RUNS=<directory with one <name>/<name>.out per run>");
    let results = results();
    let ctx = Ctx::new();
    for name in RUN {
        let path = Path::new(&runs).join(name).join(format!("{name}.out"));
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
        let log = orca_log::run(&ctx, &text).unwrap_or_else(|e| panic!("{name}: {e}"));
        let ran = &results["jobs"][name];
        assert!(log.normal_termination, "{name}");
        assert!(log.flags.is_empty(), "{name}: {:?}", log.flags);
        // Against the numbers the extraction script pulled out.
        assert_eq!(log.charge.map(i64::from), ran["charge"].as_i64(), "{name}");
        assert_eq!(
            log.multiplicity.map(u64::from),
            ran["multiplicity"].as_u64(),
            "{name}"
        );
        assert_eq!(log.scf_converged, Some(true), "{name}");
        assert_eq!(
            log.scf_cycles.map(u64::from),
            ran["scf_converged_after"].as_u64(),
            "{name}"
        );
        close(
            log.scf_energy.unwrap(),
            number(&ran["total_scf_energy"]),
            0.0,
            name,
        );
        close(
            log.final_single_point_energy.unwrap(),
            number(&ran["final_single_point_energy"]),
            0.0,
            name,
        );
        // Against a second reading made here, by plain search.
        close(
            log.final_single_point_energy.unwrap(),
            last_number_after(&text, "FINAL SINGLE POINT ENERGY").unwrap(),
            0.0,
            name,
        );
        close(
            log.scf_energy.unwrap(),
            last_number_after(&text, "Total Energy       :").unwrap(),
            0.0,
            name,
        );
        let geometry = log.geometry.as_ref().unwrap();
        let printed = ran["geometry_angstrom"].as_array().unwrap();
        assert_eq!(geometry.len(), printed.len(), "{name}");
        for (atom, row) in geometry.iter().zip(printed) {
            assert_eq!(atom.symbol().unwrap(), row[0].as_str().unwrap(), "{name}");
            let p = atom.position;
            for (k, ours) in [p.x, p.y, p.z].into_iter().enumerate() {
                close(ours * BOHR_ANGSTROM, number(&row[k + 1]), 1e-12, name);
            }
        }
        if name == "h2o_hf_sto3g_opt_freq" {
            assert_eq!(log.optimization_converged, Some(true));
            let frequencies = log.frequencies.as_ref().unwrap();
            let printed: Vec<f64> = ran["frequencies_cm1"]
                .as_array()
                .unwrap()
                .iter()
                .map(number)
                .collect();
            assert_eq!(frequencies, &printed);
        } else {
            assert_eq!(log.optimization_converged, None, "{name}");
            assert_eq!(log.frequencies, None, "{name}");
        }
    }
}

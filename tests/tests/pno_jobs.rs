//! PNO-CCSD and PNO-CCSD(T) through the job layer.
//!
//! The method is validated where it lives, in `qemicore-corr`
//! (`cc::pno::domain`). What is held here is the wiring: that a `JobSpec`
//! naming a pair-natural-orbital method reaches it with the factors and the
//! mean field its reference was converged in and the localisation and
//! domain data the job layer supplies, that the numbers it returns are the
//! numbers the result, its JSON and its report carry — the truncation
//! account with every evidence label among them — and that the names and
//! routes this build does not answer to are refused in words that say why.
//!
//! Every PNO job runs the domain-based model on a factorised route. The
//! dense-integral model these names ran before 2026-11-18 was removed, and
//! with it the dense route and the convergence series: both are refusals
//! here.
//!
//! # The references
//!
//! - **Canonical.** At zero thresholds the model has no truncation left, so
//!   a zero-threshold job is held to the canonical CCSD and CCSD(T) jobs of
//!   the same molecule on the same factors, whatever the localisation.
//! - **Direct.** The method called on a reference assembled here from
//!   geometry, with the factors decomposed or fitted here and the position
//!   integrals and the function-to-atom map built here, must return the
//!   job's energy and its whole account to the bit.
//! - **Recorded.** The run ids of two canonical coupled-cluster jobs, taken
//!   when this file was written, so that a later change to what a canonical
//!   job hashes is seen.

use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::ConfidenceBasis;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::{CalcResult, PnoInfo, Status};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_corr::cc::pno::domain::DomainSettings;
use qemicore_corr::cc::pno::{self, Localization, PnoSettings, Preset, Triples};
use qemicore_corr::cc::{self, ccsd};
use qemicore_dft::basis_eval;
use qemicore_dft::grid::{GridSettings, MolecularGrid};
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_scf::{ScfSettings, rhf};
use qemicore_tensor::basis::BasisValues;
use qemicore_tensor::dense::Matrix;

/// What a job that keeps the four-index array holds beyond a Hartree-Fock
/// energy on the same basis: the energy holds the 8-fold packed array, the
/// job the full `8n⁴` beside it (the plan prices both).
fn kept_whole(n: u64) -> u64 {
    let pairs = n * (n + 1) / 2;
    8 * (n.pow(4) - pairs * (pairs + 1) / 2)
}

const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
/// Two hydrogen molecules twelve Ångström apart: the pair between them has
/// domains that share no atom.
const DISTANT_PAIR: &str = "H 0 0 0\nH 0 0 0.74\nH 12 0 0\nH 12 0 0.74";

/// The Cholesky threshold of the water jobs here: the pair-natural-orbital
/// methods run from factors only, and a decomposition needs no auxiliary
/// basis.
const THRESHOLD: f64 = 1e-6;

fn job(geom: &str, body: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom}}},{body}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

/// A water job in 6-31G on the dense route: thirteen orbitals, five pairs,
/// eight virtuals. The SCF is converged well below the default so that
/// comparisons are of the correlated method.
fn dense_water(method: &str, extra: &str) -> JobSpec {
    job(
        WATER,
        &format!(
            r#""method":{{"method":"{method}","basis":"6-31G"{extra}}},"engine":{{"convergence":1e-10}}"#
        ),
    )
}

/// The same job from Cholesky vectors at [`THRESHOLD`]: the route of every
/// PNO job here, and of the canonical jobs they are compared with.
fn cholesky_water(method: &str, extra: &str) -> JobSpec {
    job(
        WATER,
        &format!(
            r#""method":{{"method":"{method}","basis":"6-31G"{extra}}},"engine":{{"convergence":1e-10,"cholesky_threshold":{THRESHOLD:e}}}"#
        ),
    )
}

/// A water job: a pair-natural-orbital method from Cholesky vectors, any
/// other method on the dense route.
fn water(method: &str, extra: &str) -> JobSpec {
    if method.to_ascii_uppercase().starts_with("PNO-") {
        cholesky_water(method, extra)
    } else {
        dense_water(method, extra)
    }
}

fn run(spec: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, spec).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    result
}

fn block(result: &CalcResult) -> &PnoInfo {
    result
        .coupled_cluster
        .as_ref()
        .expect("the coupled-cluster block")
        .pno
        .as_ref()
        .expect("its pair-natural-orbital member")
}

fn refusal(outcome: qemicore::common::Result<CalcResult>) -> QError {
    match outcome {
        Err(error) => error,
        Ok(result) => result.error.expect("the job was refused"),
    }
}

fn id(spec: &JobSpec) -> String {
    workflow::plan(spec, u64::MAX).expect("plan").run_id
}

fn canonical(spec: &JobSpec) -> serde_json::Value {
    let text = workflow::settings::canonical_spec(spec)
        .expect("canonical")
        .to_json()
        .expect("json");
    serde_json::from_str(&text).expect("parse")
}

fn default_job() -> &'static CalcResult {
    static RESULT: OnceLock<CalcResult> = OnceLock::new();
    RESULT.get_or_init(|| run(&water("PNO-CCSD(T)", "")))
}

/// The domain block a job that names no `method.pno.domains` is written
/// back with: the method's defaults, as numbers, with `cut_distant`.
fn default_domains(cut_distant: f64) -> serde_json::Value {
    serde_json::json!({
        "cut_mulliken": pno::domain::DEFAULT_CUT_MULLIKEN,
        "cut_orthogonal": pno::domain::DEFAULT_CUT_ORTHOGONAL,
        "cut_distant": cut_distant,
        "measure_full_space": false,
        "fit": "global"
    })
}

/// A converged closed-shell reference built here from geometry the way a
/// Cholesky job builds it, with what the localisations and the domains read.
struct Native {
    ctx: Ctx,
    core: Matrix<f64>,
    overlap: Matrix<f64>,
    eri: Vec<f64>,
    coefficients: Matrix<f64>,
    occupied: usize,
    orbital_energies: Vec<f64>,
    position: [Matrix<f64>; 3],
    atoms: Vec<usize>,
}

fn native(spec: &JobSpec) -> Native {
    let ctx = Ctx::new();
    let resolved = workflow::resolve(spec).expect("resolve");
    let format = qemicore::mol::io::Format::classify(&spec.mol.geom).expect("format");
    let mol = qemicore::mol::io::parse(&spec.mol.geom, format, spec.mol.charge, 1).expect("mol");
    let basis = BasisSet::build(&resolved.spec.method.basis, &mol).expect("basis");
    let engine = MdEngine::new();
    let one = |operator| {
        engine
            .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let settings = ScfSettings {
        keep_integrals: true,
        ..resolved.scf
    };
    let mut scf = rhf::run(&ctx, &mol, &basis, &engine, settings).expect("scf");
    let eri = scf.eri.take().map_or_else(
        || {
            engine
                .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
                .expect("two-electron integrals")
        },
        qemicore_ints::EriArray::into_vec,
    );
    let mut atoms = Vec::new();
    for shell in &basis.shells {
        for _ in 0..shell.size() {
            atoms.push(shell.atom);
        }
    }
    Native {
        core: one(OneElectronOperator::Kinetic)
            .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
            .expect("core Hamiltonian"),
        overlap: one(OneElectronOperator::Overlap),
        position: Axis::ALL.map(|axis| one(OneElectronOperator::Dipole(axis))),
        eri,
        coefficients: scf.coefficients,
        occupied: scf.n_occupied,
        orbital_energies: scf.orbital_energies,
        atoms,
        ctx,
    }
}

impl Native {
    fn boys(&self) -> Localization<'_> {
        Localization::FosterBoys {
            dipole: [&self.position[0], &self.position[1], &self.position[2]],
        }
    }

    fn pipek_mezey(&self) -> Localization<'_> {
        Localization::PipekMezey {
            atom_of_function: &self.atoms,
        }
    }

    /// `domain::run` on the Cholesky vectors of the SCF's own integrals at
    /// [`THRESHOLD`], decomposed here as the job decomposes them, with the
    /// SCF's orbital energies as the mean field.
    fn domains(
        &self,
        localization: &Localization<'_>,
        settings: &DomainSettings,
    ) -> pno::domain::DomainResult {
        use qemicore_corr::cc::factorized::{Factors, MeanField, Reference};
        let nbf = self.coefficients.rows();
        let decomposition =
            qemicore_ints::cholesky::decompose(&self.ctx, &self.eri, nbf, THRESHOLD)
                .expect("decomposition");
        let reference = Reference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            factors: Factors::from_cholesky(&decomposition, THRESHOLD),
            mean_field: MeanField::Canonical {
                orbital_energies: &self.orbital_energies,
            },
            coefficients: &self.coefficients,
            alpha: self.occupied,
            beta: self.occupied,
        };
        let local = pno::domain::LocalData {
            atom_of_function: &self.atoms,
            dipole: [&self.position[0], &self.position[1], &self.position[2]],
        };
        pno::domain::run(&self.ctx, &reference, localization, &local, settings)
            .expect("domain PNO on Cholesky vectors")
    }
}

/// The thresholds, localisation and counts a block echoes against a direct
/// result; [`assert_domains_are_direct`] holds the energies and the account.
fn assert_echoes(result: &CalcResult, direct: &pno::domain::DomainResult) {
    let cluster = result.coupled_cluster.as_ref().expect("block");
    let got = block(result);
    assert_eq!(
        (
            cluster.frozen_core,
            cluster.active_occupied,
            cluster.virtuals
        ),
        (direct.frozen_core, direct.active_occupied, direct.virtuals)
    );
    assert!(cluster.largest_singles.is_empty() && cluster.largest_doubles.is_empty());
    let settings = &direct.settings.pno;
    assert_eq!(got.cut_pno.to_bits(), settings.cut_pno.to_bits());
    assert_eq!(got.cut_pairs.to_bits(), settings.cut_pairs.to_bits());
    assert_eq!(
        got.singles_scale.to_bits(),
        settings.singles_scale.to_bits()
    );
    assert_eq!(got.localization, direct.localization.scheme);
    assert_eq!(got.localization_sweeps, direct.localization.sweeps);
    for (line, term) in got.truncation.iter().zip(&direct.truncation) {
        assert_eq!(
            line.evidence,
            match term.evidence {
                pno::Evidence::Exact => "exact",
                pno::Evidence::Measured => "measured",
                pno::Evidence::Heuristic => "heuristic",
            }
        );
    }
    let domains = got.domains.as_ref().expect("the domains member");
    assert_eq!(
        domains.cut_orthogonal.to_bits(),
        direct.settings.cut_orthogonal.to_bits()
    );
    assert_eq!(
        domains.cut_distant.to_bits(),
        direct.settings.cut_distant.to_bits()
    );
}

/// **A zero-threshold job is the canonical job**, for every localisation:
/// with complete domains, no pair screened, every pair strong and every pair
/// natural orbital kept, PNO-CCSD is CCSD and PNO-CCSD(T) with canonical
/// triples is CCSD(T), on the same Cholesky vectors. `cut_distant` is not
/// named: unnamed, its default follows `cut_pairs` down to zero.
#[test]
fn a_zero_threshold_job_is_the_canonical_coupled_cluster_job() {
    let canonical_job = run(&cholesky_water("CCSD(T)", ""));
    let reference = canonical_job.coupled_cluster.as_ref().expect("block");
    assert!(reference.pno.is_none());
    for localization in ["boys", "pipek-mezey", "none"] {
        let result = run(&water(
            "PNO-CCSD(T)",
            &format!(
                r#","pno":{{"cut_pno":0,"cut_pairs":0,"localization":"{localization}","domains":{{"cut_mulliken":0}}}}"#
            ),
        ));
        let cluster = result.coupled_cluster.as_ref().expect("block");
        let got = block(&result);
        println!(
            "{localization}: E - E(canonical) = {:+.2e} Eh; CCSD {:+.2e}, (T) {:+.2e}",
            result.energy.total - canonical_job.energy.total,
            cluster.ccsd_correlation - reference.ccsd_correlation,
            cluster.triples_correction.expect("(T)") - reference.triples_correction.expect("(T)")
        );
        assert_eq!(result.plan.level, "PNO-CCSD(T)/6-31G");
        assert_eq!(cluster.method, "PNO-CCSD(T)");
        assert!((result.energy.total - canonical_job.energy.total).abs() < 1e-9);
        assert!((cluster.ccsd_correlation - reference.ccsd_correlation).abs() < 1e-9);
        assert!(
            (cluster.triples_correction.expect("(T)") - reference.triples_correction.expect("(T)"))
                .abs()
                < 1e-9
        );
        // No full-space MP2 is computed by the model.
        assert_eq!(cluster.mp2_correlation, None);
        // Nothing was truncated, and the block says so.
        assert_eq!((got.cut_pno, got.cut_pairs), (0.0, 0.0));
        assert_eq!((got.strong_pairs, got.weak_pairs), (15, 0));
        assert!(got.pair_natural_orbitals.iter().all(|kept| *kept == 8));
        assert!(got.pno_correction.abs() < 1e-9);
        assert_eq!(got.weak_pair_correlation.to_bits(), 0.0_f64.to_bits());
        let domains = got.domains.as_ref().expect("domains");
        assert_eq!(domains.distant_pairs, 0);
        assert_eq!(domains.cut_distant.to_bits(), 0.0_f64.to_bits());
        assert!(
            domains.orbital_domains.iter().all(|atoms| atoms.len() == 3),
            "{:?}",
            domains.orbital_domains
        );
    }
    let doubles = run(&water(
        "PNO-CCSD",
        r#","pno":{"cut_pno":0,"cut_pairs":0,"domains":{"cut_mulliken":0}}"#,
    ));
    let ccsd_job = run(&cholesky_water("CCSD", ""));
    assert!((doubles.energy.total - ccsd_job.energy.total).abs() < 1e-9);
    let cluster = doubles.coupled_cluster.as_ref().expect("block");
    assert_eq!(cluster.method, "PNO-CCSD");
    assert_eq!(cluster.triples_correction, None);
    assert!(block(&doubles).triples.is_none());
}

/// **A PNO job is the method called directly, to the bit**: at the default
/// preset and the default domains with Foster–Boys orbitals from position
/// integrals built here, and with a frozen core, Pipek–Mezey orbitals from
/// the function-to-atom map and `(T0)` triples.
#[test]
fn a_pno_job_is_the_method_called_directly_to_the_bit() {
    let result = default_job();
    let reference = native(&water("PNO-CCSD(T)", ""));
    // No `method.pno.domains`: the method's default domain settings.
    let direct = reference.domains(&reference.boys(), &DomainSettings::default());
    assert_domains_are_direct(result, &direct);
    assert_echoes(result, &direct);
    let got = block(result);
    assert_eq!(got.localization, "Foster-Boys");
    assert_eq!(got.cut_tno, None);
    let triples = got.triples.as_ref().expect("triples");
    assert_eq!(triples.mode, "canonical");
    assert_eq!(triples.approximation, None);
    // The model statement is on every result.
    assert_eq!(got.model, workflow::coupled_cluster::PNO_DOMAIN_MODEL);
    assert!(got.model.contains("not DLPNO-CCSD(T)"), "{}", got.model);
    // The one exact line of the account is the second-order one; the
    // coupled-cluster lines are heuristics and say so.
    assert_eq!(
        got.truncation[0].source,
        "second-order pair natural orbitals"
    );
    assert_eq!(got.truncation[0].evidence, "exact");
    assert!(
        got.truncation
            .iter()
            .any(|line| line.source == "pair natural orbitals" && line.evidence == "heuristic")
    );
    // The domains member states what ran, though the job named none.
    let domains = got.domains.as_ref().expect("domains");
    assert_eq!(domains.fit, "global");
    assert_eq!(
        domains.cut_mulliken,
        Some(pno::domain::DEFAULT_CUT_MULLIKEN)
    );
    assert_eq!(
        domains.cut_distant.to_bits(),
        pno::domain::DEFAULT_CUT_DISTANT.to_bits()
    );
    // The factors' measure is in the block and their term in the budget.
    let cluster = result.coupled_cluster.as_ref().expect("block");
    let factors = cluster
        .factorization
        .as_ref()
        .expect("the factors' measure");
    assert_eq!(factors.kind, "cholesky");
    let term = direct.factorization.error_term();
    assert!(
        result
            .unc
            .terms
            .iter()
            .any(|t| t.source == term.source && t.basis == ConfidenceBasis::Heuristic),
        "{:?}",
        result.unc.terms
    );
    assert_eq!(reference.ctx.memory().used(), 0);

    let spec = water(
        "pno-ccsd(t)",
        r#","frozen_core":1,"pno":{"preset":"loose","localization":"pipek-mezey","triples":"t0","cut_tno":1e-8}"#,
    );
    let result = run(&spec);
    let reference = native(&spec);
    let direct = reference.domains(
        &reference.pipek_mezey(),
        &DomainSettings {
            pno: PnoSettings {
                frozen_core: Some(1),
                cut_tno: 1e-8,
                triples: Triples::SemicanonicalTno,
                ..PnoSettings::preset(Preset::Loose)
            },
            ..DomainSettings::preset(Preset::Loose)
        },
    );
    assert_domains_are_direct(&result, &direct);
    assert_echoes(&result, &direct);
    let got = block(&result);
    assert_eq!(got.localization, "Pipek-Mezey (Loewdin)");
    assert_eq!(got.cut_tno, Some(1e-8));
    let triples = got.triples.as_ref().expect("triples");
    assert_eq!(triples.mode, "t0");
    // (T0) is an approximation, and the result says so in words.
    let statement = triples.approximation.as_deref().expect("the statement");
    assert!(
        statement.contains("(T0) is an approximation to (T)"),
        "{statement}"
    );
    assert_eq!(
        result.coupled_cluster.as_ref().expect("block").frozen_core,
        1
    );
    assert_eq!(result.plan.level, "PNO-CCSD(T)/6-31G");
}

/// **A `(T1)` job is the method called directly, to the bit**, on a tiny
/// system (water in STO-3G, a frozen core, Pipek–Mezey orbitals): the
/// iterative triples are `method.pno.triples = "t1"`, `cut_tno` is read,
/// the result reports the `(T0)` first iterate and the number of updates,
/// and carries no approximation statement — `(T1)` is `(T)` at zero
/// thresholds whatever the localisation.
#[test]
fn a_t1_job_is_the_iterative_triples_called_directly_to_the_bit() {
    let spec = job(
        WATER,
        &format!(
            r#""method":{{"method":"PNO-CCSD(T)","basis":"STO-3G","frozen_core":1,"pno":{{"localization":"pipek-mezey","triples":"t1","cut_tno":1e-8}}}},"engine":{{"convergence":1e-10,"cholesky_threshold":{THRESHOLD:e}}}"#
        ),
    );
    let result = run(&spec);
    let reference = native(&spec);
    let direct = reference.domains(
        &reference.pipek_mezey(),
        &DomainSettings {
            pno: PnoSettings {
                frozen_core: Some(1),
                cut_tno: 1e-8,
                triples: Triples::IterativeTno,
                ..PnoSettings::default()
            },
            ..DomainSettings::default()
        },
    );
    assert_domains_are_direct(&result, &direct);
    assert_echoes(&result, &direct);
    let got = block(&result);
    assert_eq!(got.cut_tno, Some(1e-8));
    let triples = got.triples.as_ref().expect("triples");
    let report = direct.triples.expect("the library's triples");
    assert_eq!(triples.mode, "t1");
    assert_eq!(triples.approximation, None);
    assert_eq!(
        triples.semicanonical.map(f64::to_bits),
        report.semicanonical.map(f64::to_bits)
    );
    assert_eq!(triples.iterations, Some(report.iterations));
    assert!(report.iterations > 0);
    assert_eq!(
        (triples.evaluated, triples.skipped),
        (report.evaluated, report.skipped)
    );
    // The canonical document writes the mode and the threshold back.
    let document = canonical(&spec);
    assert_eq!(document["method"]["pno"]["triples"], "t1");
    assert_eq!(document["method"]["pno"]["cut_tno"], 1e-8);
    // The report says what the occupied coupling was solved in.
    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(report.contains("Triples (`t1`)"), "{report}");
    assert!(
        report.contains("in the same triple natural orbitals"),
        "{report}"
    );
}

/// **The thresholds a result echoes are the ones that ran, and a preset is
/// the numbers it stands for**: in the result, in the canonical document —
/// which carries numbers and no preset name, the domain thresholds among
/// them though the job names none — and in the run id.
#[test]
fn presets_are_echoed_as_the_numbers_they_stand_for() {
    let got = block(default_job());
    let normal = PnoSettings::preset(Preset::Normal);
    assert_eq!((got.cut_pno, got.cut_pairs), (3.33e-7, 1e-4));
    assert_eq!(
        (got.cut_pno, got.cut_pairs),
        (normal.cut_pno, normal.cut_pairs)
    );
    assert_eq!(got.singles_scale.to_bits(), normal.singles_scale.to_bits());

    for (name, cut_pno, cut_pairs) in [
        ("loose", 1e-6, 1e-3),
        ("normal", 3.33e-7, 1e-4),
        ("tight", 1e-7, 1e-5),
    ] {
        let named = water("PNO-CCSD(T)", &format!(r#","pno":{{"preset":"{name}"}}"#));
        let spelled = water(
            "PNO-CCSD(T)",
            &format!(r#","pno":{{"cut_pno":{cut_pno:e},"cut_pairs":{cut_pairs:e}}}"#),
        );
        assert_eq!(id(&named), id(&spelled), "{name}");
        let document = canonical(&named);
        assert_eq!(
            document["method"]["pno"],
            serde_json::json!({"cut_pno": cut_pno, "cut_pairs": cut_pairs,
                "localization": "boys", "triples": "canonical",
                "domains": default_domains(pno::domain::DEFAULT_CUT_DISTANT)}),
            "{name}"
        );
    }
    // The default is the normal preset on the default domains, and an
    // explicit number is written over a preset's.
    let base = id(&water("PNO-CCSD(T)", ""));
    assert_eq!(
        base,
        id(&water("PNO-CCSD(T)", r#","pno":{"preset":"normal"}"#))
    );
    assert_eq!(base, id(&water("PNO-CCSD(T)", r#","pno":{"domains":{}}"#)));
    // A pair threshold under the distant-pair default takes that default
    // down with it, and the block says so.
    let mixed = canonical(&water(
        "PNO-CCSD",
        r#","pno":{"preset":"tight","cut_pairs":0}"#,
    ));
    assert_eq!(
        mixed["method"]["pno"],
        serde_json::json!({"cut_pno": 1e-7, "cut_pairs": 0.0, "localization": "boys",
            "domains": default_domains(0.0)})
    );
    let tight = run(&water("PNO-CCSD", r#","pno":{"preset":"tight"}"#));
    assert_eq!(
        (block(&tight).cut_pno, block(&tight).cut_pairs),
        (1e-7, 1e-5)
    );
}

/// The run ids of two canonical coupled-cluster jobs, recorded when the
/// pair-natural-orbital methods were wired in.
const RECORDED: [(&str, &str); 2] = [
    (
        r#""method":{"method":"CCSD(T)","basis":"STO-3G"}"#,
        "e511c4bf",
    ),
    (
        r#""method":{"method":"ccsd","basis":"STO-3G","frozen_core":1}"#,
        "e70be41e",
    ),
];

/// **Identity, and what a canonical job is unchanged by.** The thresholds,
/// the localisation and the triples mode are in a PNO job's run id; a
/// canonical job's document and result gain no key and its id is the
/// recorded one.
#[test]
fn run_ids_cover_the_controls_and_a_canonical_job_is_unchanged() {
    let base = id(&water("PNO-CCSD(T)", ""));
    assert_eq!(base, default_job().run.id);
    assert_eq!(base, id(&water("pno-ccsd(t)", "")));
    let mut seen = vec![base];
    for extra in [
        r#","pno":{"cut_pno":1e-8}"#,
        r#","pno":{"cut_pairs":1e-6}"#,
        r#","pno":{"localization":"pipek-mezey"}"#,
        r#","pno":{"localization":"none"}"#,
        r#","pno":{"triples":"t0"}"#,
        r#","pno":{"triples":"t0","cut_tno":1e-8}"#,
        r#","pno":{"triples":"t1"}"#,
        r#","pno":{"triples":"t1","cut_tno":1e-8}"#,
        r#","pno":{"domains":{"cut_mulliken":1e-4}}"#,
        r#","frozen_core":1"#,
    ] {
        let other = id(&water("PNO-CCSD(T)", extra));
        assert!(!seen.contains(&other), "{extra} is not in the run id");
        seen.push(other);
    }
    for method in ["PNO-CCSD", "CCSD(T)", "CCSD", "MP2"] {
        let other = id(&water(method, ""));
        assert!(!seen.contains(&other), "{method} shares a run id");
        seen.push(other);
    }
    // The default spelled out is the default.
    assert_eq!(
        seen[0],
        id(&water(
            "PNO-CCSD(T)",
            r#","pno":{"cut_pno":3.33e-7,"cut_pairs":1e-4,"localization":"Boys","triples":"Canonical","domains":{"cut_mulliken":1e-3,"cut_orthogonal":1e-7,"cut_distant":1e-6,"measure_full_space":false,"fit":"Global"}}"#
        ))
    );

    for (body, recorded) in RECORDED {
        let spec = job(WATER, body);
        assert_eq!(id(&spec), recorded, "{body}");
        let document = canonical(&spec);
        assert!(document["method"].get("pno").is_none(), "{document}");
        assert!(document["task"].get("excitations").is_none(), "{document}");
    }
    let canonical_job = run(&job(WATER, RECORDED[0].0));
    assert_eq!(canonical_job.run.id, RECORDED[0].1);
    let json = canonical_job.to_json().expect("json");
    for key in [
        "\"pno\"",
        "\"cut_pno\"",
        "\"truncation\"",
        "\"excitations\"",
    ] {
        assert!(!json.contains(key), "{key} in a canonical CCSD(T) result");
    }
}

/// **The dense route and the convergence series are gone.** A PNO job that
/// names no factorisation is refused, by name, from the run, the plan and
/// the canonical document alike, with the two ways through as patches that
/// plan; `method.pno.convergence` is no member of the block any more.
#[test]
fn the_dense_route_is_refused_and_the_series_is_no_member() {
    use qemicore::common::schema::remediation::{Action, apply};

    for method in ["PNO-CCSD", "PNO-CCSD(T)"] {
        for extra in ["", r#","pno":{"preset":"tight"}"#] {
            let spec = dense_water(method, extra);
            let error = refusal(workflow::execute(&Ctx::new(), &spec));
            assert_eq!(error.code(), "UNSUPPORTED", "{error}");
            let text = error.to_string();
            assert!(
                text.contains(&format!(
                    "pair-natural-orbital coupled cluster ({method}) on the dense-integral route"
                )),
                "{text}"
            );
            assert!(text.contains("engine.cholesky_threshold"), "{text}");
            assert!(text.contains("name CCSD or CCSD(T)"), "{text}");
            assert_eq!(
                workflow::plan(&spec, u64::MAX)
                    .expect_err("plan")
                    .to_string(),
                text
            );
            assert_eq!(
                workflow::settings::canonical_spec(&spec)
                    .expect_err("canonical")
                    .to_string(),
                text
            );
            // Both ways through plan: the Cholesky route of the same
            // method, and the canonical method on the dense array.
            let patches: Vec<_> = workflow::remediation::for_error(&error, &spec)
                .iter()
                .filter_map(|remediation| match &remediation.action {
                    Action::Patch { patch } => Some(patch.clone()),
                    Action::Alternative { .. } => None,
                })
                .collect();
            assert_eq!(patches.len(), 2, "{patches:?}");
            let mut methods = Vec::new();
            for patch in &patches {
                let mut document: serde_json::Value =
                    serde_json::from_str(&spec.to_json().expect("json")).expect("parse");
                apply(&mut document, patch).expect("the patch applies");
                let patched = JobSpec::from_json(&document.to_string()).expect("spec");
                workflow::plan(&patched, u64::MAX).expect("the patched job plans");
                methods.push(patched.method.method);
            }
            assert_eq!(methods, [method, &method[4..]]);
        }
    }
    // The series left the schema with the model it measured.
    let series = format!(
        r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74"}},"method":{{"method":"PNO-CCSD","pno":{{"convergence":[1e-8]}}}},"engine":{{"cholesky_threshold":{THRESHOLD:e}}}}}"#
    );
    assert!(JobSpec::from_json(&series).is_err());
}

/// **`DLPNO-CCSD(T)` is refused, not aliased**, from every entry point, with
/// the name to use and why the two are not the same thing; and the patch the
/// refusal offers runs.
#[test]
fn the_dlpno_names_are_refused_with_the_name_to_use() {
    use qemicore::common::schema::remediation::{Action, apply};

    for (name, instead, why) in [
        (
            "DLPNO-CCSD(T)",
            "PNO-CCSD(T)",
            "domains (Mulliken or differential overlap), local fitting and (T1) exist",
        ),
        (
            "DLPNO-CCSD(T1)",
            "PNO-CCSD(T)",
            "the PNO correction, fitting domains and weak-pair triples follow native rules",
        ),
        (
            "dlpno-ccsd(t)",
            "PNO-CCSD(T)",
            "so numbers differ from ORCA's by about its own truncation error",
        ),
        ("DLPNO-CCSD", "PNO-CCSD", "method.pno.domains"),
        ("PNO-LMP2", "PNO-CCSD", "no entry point that stops there"),
    ] {
        let spec = job(
            WATER,
            &format!(r#""method":{{"method":"{name}","basis":"STO-3G"}}"#),
        );
        let error = refusal(workflow::execute(&Ctx::new(), &spec));
        assert_eq!(error.code(), "UNSUPPORTED", "{error}");
        let text = error.to_string();
        assert!(
            text.contains(&format!("method.method = {name:?}")),
            "{text}"
        );
        assert!(text.contains(&format!("Name {instead}")), "{text}");
        assert!(text.contains(why), "{text}");
        assert_eq!(
            workflow::plan(&spec, u64::MAX)
                .expect_err("plan")
                .to_string(),
            text
        );
        assert_eq!(
            workflow::settings::canonical_spec(&spec)
                .expect_err("canonical")
                .to_string(),
            text
        );
        // The way through is the method under its own name, on the Cholesky
        // route where the job named no factorisation.
        let remediations = workflow::remediation::for_error(&error, &spec);
        let patch = remediations
            .iter()
            .find_map(|remediation| match &remediation.action {
                Action::Patch { patch } => Some(patch.clone()),
                Action::Alternative { .. } => None,
            })
            .expect("a patch");
        let mut document: serde_json::Value =
            serde_json::from_str(&spec.to_json().expect("json")).expect("parse");
        apply(&mut document, &patch).expect("the patch applies");
        assert_eq!(document["method"]["method"], instead);
        assert_eq!(
            document["engine"]["cholesky_threshold"],
            qemicore_ints::cholesky::DEFAULT_THRESHOLD
        );
        let patched = JobSpec::from_json(&document.to_string()).expect("spec");
        workflow::plan(&patched, u64::MAX).expect("the patched job plans");
    }
    let patched = run(&job(
        WATER,
        r#""method":{"method":"PNO-CCSD(T)","basis":"STO-3G"},"engine":{"cholesky_threshold":1e-6}"#,
    ));
    assert_eq!(patched.plan.level, "PNO-CCSD(T)/STO-3G");
}

/// **What a PNO job cannot be combined with is refused as coupled cluster
/// is**, by name and before anything runs, and the block is refused on a
/// method that reads none of it.
#[test]
fn unsupported_combinations_and_misplaced_controls_are_refused() {
    const CHOLESKY: &str = r#","engine":{"cholesky_threshold":1e-6}"#;
    for (extra, rest, names) in [
        (
            "",
            r#","task":{"prop":"gradient"},"engine":{"cholesky_threshold":1e-6}"#,
            "task.prop = \"gradient\"",
        ),
        (
            "",
            r#","task":{"prop":"excitations"},"engine":{"cholesky_threshold":1e-6}"#,
            "excited states",
        ),
        (r#","functional":"PBE""#, CHOLESKY, "Kohn-Sham"),
        (
            "",
            r#","task":{"molden":true},"engine":{"cholesky_threshold":1e-6}"#,
            "task.molden",
        ),
        // In a continuum the method runs (`solvation_jobs.rs`); its
        // derivative there is refused naming the solvent.
        (
            r#","solvent":"cpcm","dielectric":78.39"#,
            r#","task":{"prop":"gradient"},"engine":{"cholesky_threshold":1e-6}"#,
            "solvent",
        ),
        // Each is refused in its own words on the dense route too: the
        // route's refusal comes last.
        (
            "",
            r#","task":{"prop":"gradient"}"#,
            "task.prop = \"gradient\"",
        ),
        ("", r#","task":{"molden":true}"#, "task.molden"),
    ] {
        let spec = job(
            WATER,
            &format!(r#""method":{{"method":"PNO-CCSD(T)","basis":"STO-3G"{extra}}}{rest}"#),
        );
        let error = refusal(workflow::execute(&Ctx::new(), &spec));
        assert_eq!(error.code(), "UNSUPPORTED", "{extra}{rest}: {error}");
        let text = error.to_string();
        assert!(text.contains(names), "{extra}{rest}: {text}");
        assert!(text.contains("PNO-CCSD(T)"), "{text}");
        assert_eq!(
            workflow::plan(&spec, u64::MAX)
                .expect_err("plan")
                .to_string(),
            text
        );
    }
    let open = JobSpec::from_json(
        r#"{"mol":{"geom":"O 0 0 0\nH 0 0 0.97","mult":2},"method":{"method":"PNO-CCSD"}}"#,
    )
    .expect("spec");
    let text = refusal(workflow::execute(&Ctx::new(), &open)).to_string();
    assert!(
        text.contains("open-shell coupled cluster (PNO-CCSD"),
        "{text}"
    );

    for (method, block, engine, field) in [
        ("CCSD(T)", r#"{"preset":"tight"}"#, "", "method.pno"),
        ("RHF", r#"{"cut_pno":1e-7}"#, "", "method.pno"),
        (
            "PNO-CCSD",
            r#"{"triples":"t0"}"#,
            CHOLESKY,
            "method.pno.triples",
        ),
        (
            "PNO-CCSD(T)",
            r#"{"cut_tno":1e-8}"#,
            CHOLESKY,
            "method.pno.cut_tno",
        ),
        (
            "PNO-CCSD(T)",
            r#"{"cut_pno":2.0}"#,
            CHOLESKY,
            "method.pno.cut_pno",
        ),
    ] {
        let spec = job(
            WATER,
            &format!(r#""method":{{"method":"{method}","basis":"STO-3G","pno":{block}}}{engine}"#),
        );
        let error = refusal(workflow::execute(&Ctx::new(), &spec));
        assert_eq!(error.code(), "INVALID_INPUT", "{block}: {error}");
        assert!(error.to_string().contains(field), "{block}: {error}");
        assert_eq!(
            workflow::plan(&spec, u64::MAX)
                .expect_err("plan")
                .to_string(),
            error.to_string()
        );
    }
}

/// **A plan declines to price the time and prices the storage from the
/// method's preparation**; a canonical job on the dense route is priced as
/// it was.
#[test]
fn a_plan_prices_the_storage_and_declines_to_price_the_time() {
    let spec = water("PNO-CCSD(T)", "");
    let plan = workflow::plan(&spec, u64::MAX).expect("plan");
    let result = default_job();
    assert_eq!(plan.run_id, result.run.id);
    assert_eq!(plan.plan.level, result.plan.level);
    match &plan.cost {
        CostEstimate::NotYet { not_yet } => {
            assert!(
                not_yet.contains("no timing model covers coupled cluster"),
                "{not_yet}"
            );
            assert!(not_yet.contains("domain-based PNO-CCSD(T)"), "{not_yet}");
            assert!(
                not_yet.contains("coupled_cluster.pno.domains.work"),
                "{not_yet}"
            );
        }
        CostEstimate::Predicted { .. } => panic!("a PNO plan quoted a time"),
    }
    // Canonical triples are priced beside the preparation: never below the
    // job without them.
    let doubles = workflow::plan(&water("PNO-CCSD", ""), u64::MAX).expect("plan");
    assert!(doubles.memory.required_bytes > 0);
    assert!(plan.memory.required_bytes >= doubles.memory.required_bytes);
    // The canonical job on the dense array is priced as it was.
    let reference = workflow::plan(&dense_water("RHF", ""), u64::MAX).expect("plan");
    let canonical_plan = workflow::plan(&dense_water("CCSD", ""), u64::MAX).expect("plan");
    assert_eq!(
        canonical_plan.memory.required_bytes - reference.memory.required_bytes,
        ccsd::workspace_bytes(5, 8, cc::CcsdSettings::default().diis_space).expect("bytes")
            + kept_whole(13)
    );

    // The plan is the preparation's price, not a ceiling the run is held
    // to: the pair spaces' storage is known only once the domains are built
    // and is admitted by the method then (capabilities, pno.domains.plan).
    // Under a ceiling the run does not fit, it stops with the memory error
    // and holds nothing.
    let ctx = Ctx::new().with_memory_limit(1 << 20);
    let error = refusal(workflow::execute(&ctx, &spec));
    assert_eq!(error.code(), "MEM_EXCEEDED", "{error}");
    assert_eq!(ctx.memory().used(), 0);
    // And a cancelled context stops the job without a number.
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error = refusal(workflow::execute(&cancelled, &spec));
    assert_eq!(error.code(), "CANCELLED", "{error}");
}

/// **The block round-trips, the report carries the account, and a stored
/// result is served and audited with it.**
#[test]
fn the_block_round_trips_is_reported_and_is_audited() {
    use qemicore::common::schema::cache::AuditOutcome;
    use qemicore_workflow::store::{
        CacheKey, ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
    };

    let result = default_job();
    let json = result.to_json().expect("json");
    assert_eq!(&CalcResult::from_json(&json).expect("read"), result);
    let document: serde_json::Value = serde_json::from_str(&json).expect("parse");
    let got = &document["coupled_cluster"]["pno"];
    assert_eq!(got["cut_pno"], 3.33e-7);
    assert_eq!(got["truncation"][0]["evidence"], "exact");
    assert!(got.get("cut_tno").is_none() && got.get("convergence").is_none());
    assert_eq!(got["domains"]["fit"], "global");
    assert!(document.get("correlation").is_none());

    let report = qemicore::common::report::markdown::render(result).expect("report");
    let info = block(result);
    for line in [
        "PNO-CCSD(T)/6-31G".to_owned(),
        "Coupled cluster (PNO-CCSD(T))".to_owned(),
        format!("| ΔE(PNO) | `{:.10}` | Eh | |", info.pno_correction),
        format!(
            "| E(strong pairs) | `{:.10}` | Eh | |",
            info.strong_pair_correlation
        ),
        "Pair natural orbitals: PNO-LCCSD(T) in projected-atomic-orbital domains".to_owned(),
        "Thresholds as used: T_CutPNO `3.33e-7`, T_CutPairs `1e-4` Eh".to_owned(),
        "Localisation: Foster-Boys".to_owned(),
        "| truncation | applied / Eh | may remain / Eh | evidence | note |".to_owned(),
        "| second-order pair natural orbitals |".to_owned(),
        "| exact |".to_owned(),
        "| heuristic |".to_owned(),
        "Domains: T_CutMKN `1e-3`".to_owned(),
        "Triples (`canonical`)".to_owned(),
    ] {
        assert!(report.contains(&line), "missing {line:?} in\n{report}");
    }

    let ctx = Ctx::new();
    let spec = water("PNO-CCSD(T)", "");
    let mut store = SqliteStore::in_memory().expect("store");
    let first = execute_cached(&ctx, &spec, Some(&mut store)).expect("first run");
    assert_eq!(first.coupled_cluster, result.coupled_cluster);
    let hit = execute_cached(&ctx, &spec, Some(&mut store)).expect("second run");
    assert!(hit.run.cached);
    assert_eq!(hit.coupled_cluster, first.coupled_cluster);
    let audited =
        execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).expect("audit");
    let audit = audited.cache_audit.as_ref().expect("audit record");
    assert_eq!(audit.outcome, AuditOutcome::Matched);
    assert_eq!(audit.compared_fields, 51);
    let key = CacheKey::of(&spec).expect("key");
    let mut tampered = first.clone();
    tampered
        .coupled_cluster
        .as_mut()
        .expect("block")
        .pno
        .as_mut()
        .expect("member")
        .pno_correction += 1e-9;
    store.record(&key, &tampered, None).expect("record");
    let error = refusal(execute_cached_verified(
        &ctx,
        &spec,
        &mut store,
        Verification::default(),
    ));
    assert_eq!(error.code(), "NUMERIC", "{error}");
    assert!(error.to_string().contains("/coupled_cluster"), "{error}");
}

/// **The capabilities document** states the model, its thresholds and the
/// names it refuses, from the method's own constants.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one assertion per member of the document, read top to bottom"
)]
fn the_capabilities_document_states_the_pno_model_and_its_limits() {
    let document = workflow::capabilities_document().expect("capabilities");
    let cluster = &document["coupled_cluster"];
    // The canonical statement is what it was.
    assert_eq!(cluster["methods"], serde_json::json!(["CCSD", "CCSD(T)"]));
    let got = &cluster["pno"];
    assert_eq!(
        got["methods"],
        serde_json::json!(["PNO-CCSD", "PNO-CCSD(T)"])
    );
    assert!(
        got["reduced_scaling"]
            .as_str()
            .is_some_and(|text| text.contains("counted, not timed")),
        "{}",
        got["reduced_scaling"]
    );
    assert_eq!(got["comparable_with_dlpno_programs"], false);
    assert_eq!(got["model"], workflow::coupled_cluster::PNO_DOMAIN_MODEL);
    // The dense route and the series are gone, and the document says so.
    assert!(
        got["dense_route"]
            .as_str()
            .is_some_and(|text| text.starts_with("refused")),
        "{}",
        got["dense_route"]
    );
    assert!(got["controls"].get("convergence").is_none());
    assert!(!got.to_string().contains("method.pno.convergence"));
    assert_eq!(
        got["controls"]["extrapolation"]["refused_with"],
        serde_json::json!(["method.pno.cut_pno"])
    );
    let domains = &got["domains"];
    assert_eq!(
        domains["model"],
        workflow::coupled_cluster::PNO_DOMAIN_MODEL
    );
    assert_eq!(
        domains["controls"]["cut_mulliken"]["default"],
        pno::domain::DEFAULT_CUT_MULLIKEN
    );
    assert_eq!(
        domains["controls"]["fit"],
        serde_json::json!(["global", "local"])
    );
    assert_eq!(domains["controls"]["triples_default_with_local_fit"], "t0");
    // The factorised routes no longer say the PNO methods are not offered.
    let factorised = &cluster["factorised"];
    assert!(factorised.get("not_offered_for").is_none(), "{factorised}");
    assert_eq!(
        factorised["pno_methods"]["methods"],
        serde_json::json!(["PNO-CCSD", "PNO-CCSD(T)"])
    );
    assert!(got["refused_names"].get("DLPNO-CCSD(T)").is_some());
    assert_eq!(got["controls"]["preset"]["tight"]["cut_pno"], 1e-7);
    assert_eq!(got["controls"]["preset"]["loose"]["cut_pairs"], 1e-3);
    assert_eq!(got["controls"]["cut_tno"]["default"], pno::DEFAULT_CUT_TNO);
    assert_eq!(
        got["controls"]["triples"],
        serde_json::json!(["canonical", "t0", "t1"])
    );
    assert_eq!(
        got["controls"]["t1"],
        workflow::coupled_cluster::T1_STATEMENT
    );
    assert!(
        got["refused_names"]["DLPNO-CCSD(T)"]
            .as_str()
            .is_some_and(|hint| hint.contains(
                "domains (Mulliken or differential overlap), local fitting and (T1) exist; the \
                 PNO correction, fitting domains and weak-pair triples follow native rules, so \
                 numbers differ from ORCA's by about its own truncation error"
            )),
        "{}",
        got["refused_names"]
    );
    // The criterion, its thresholds by named set, and the grid it runs on.
    assert_eq!(
        domains["controls"]["criterion"],
        serde_json::json!(["mulliken", "differential_overlap"])
    );
    assert_eq!(domains["controls"]["criterion_default"], "mulliken");
    for (name, preset) in [
        ("loose", Preset::Loose),
        ("normal", Preset::Normal),
        ("tight", Preset::Tight),
    ] {
        let cut = pno::domain::default_cut_differential_overlap(preset);
        assert_eq!(
            domains["controls"]["cut_differential_overlap"]["default_by_preset"][name],
            cut
        );
        assert_eq!(
            got["controls"]["preset"][name]["cut_differential_overlap"],
            cut
        );
    }
    assert_eq!(got["controls"]["preset"]["aliases"]["TightPNO"], "tight");
    let grid = &domains["differential_overlap"]["grid"];
    assert_eq!(grid["radial"], GridSettings::medium().radial);
    assert_eq!(
        grid["angular_degree"],
        GridSettings::medium().angular_degree
    );
    assert_eq!(grid["norm_tolerance"], pno::domain::GRID_NORM_TOLERANCE);
    assert!(
        domains["plan"]["memory"]
            .as_str()
            .is_some_and(|text| text.contains("the grid and the basis values on it")),
        "{}",
        domains["plan"]
    );
    assert_eq!(got["controls"]["localization_default"], "boys");
    assert_eq!(got["not_settable"]["singles_scale"], pno::SINGLES_PNO_SCALE);
    assert_eq!(got["error_budget"]["calibrated"], false);
    assert_eq!(
        workflow::coupled_cluster::PNO_METHODS,
        ["PNO-CCSD", "PNO-CCSD(T)"]
    );
}

fn binary() -> Option<PathBuf> {
    let mut dir = std::env::current_exe().ok()?;
    dir.pop();
    dir.pop();
    let path = dir.join(format!("qemicore{}", std::env::consts::EXE_SUFFIX));
    path.is_file().then_some(path)
}

/// **End to end through the command line.** `qemicore run` on a PNO job
/// document writes the result the library returns, and the DLPNO name exits
/// non-zero naming the method to use.
#[test]
fn the_cli_runs_a_pno_job_and_refuses_the_dlpno_name() {
    let Some(bin) = binary() else { return };
    let dir = std::env::temp_dir().join(format!("qemicore-pno-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let request = dir.join("pno.in.json");
    let output = dir.join("pno.out.json");
    std::fs::write(&request, water("PNO-CCSD(T)", "").to_json().expect("json")).expect("write");
    let out = Command::new(&bin)
        .args(["run", "-r"])
        .arg(&request)
        .arg("-o")
        .arg(&output)
        .output()
        .expect("spawn");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let written =
        CalcResult::from_json(&std::fs::read_to_string(&output).expect("result")).expect("parse");
    let library = default_job();
    assert_eq!(written.run.id, library.run.id);
    assert_eq!(written.coupled_cluster, library.coupled_cluster);

    let refused = dir.join("dlpno.in.json");
    let refused_out = dir.join("dlpno.out.json");
    std::fs::write(
        &refused,
        r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"DLPNO-CCSD(T)"}}"#,
    )
    .expect("write");
    let out = Command::new(&bin)
        .args(["run", "-r"])
        .arg(&refused)
        .arg("-o")
        .arg(&refused_out)
        .output()
        .expect("spawn");
    assert!(!out.status.success());
    let said = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stderr),
        std::fs::read_to_string(&refused_out).unwrap_or_default()
    );
    assert!(said.contains("Name PNO-CCSD(T)"), "{said}");
    assert!(said.contains("UNSUPPORTED"), "{said}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A density-fitted reference built here the way a fitted job builds it,
/// with the localisation and domain data the job supplies.
struct FittedNative {
    ctx: Ctx,
    mol: qemicore_mol::Molecule,
    basis: BasisSet,
    core: Matrix<f64>,
    overlap: Matrix<f64>,
    position: [Matrix<f64>; 3],
    atoms: Vec<usize>,
    scf: qemicore_scf::rhf::RhfResult,
    auxiliary: &'static str,
}

fn fitted_native(spec: &JobSpec) -> FittedNative {
    let ctx = Ctx::new();
    let resolved = workflow::resolve(spec).expect("resolve");
    let auxiliary = resolved
        .correlation_auxiliary
        .expect("the fitted route's RI set");
    let format = qemicore::mol::io::Format::classify(&spec.mol.geom).expect("format");
    let mol = qemicore::mol::io::parse(&spec.mol.geom, format, spec.mol.charge, 1).expect("mol");
    let basis = BasisSet::build(&resolved.spec.method.basis, &mol).expect("basis");
    let engine = MdEngine::new();
    let scf = rhf::run_with(&ctx, &mol, &basis, &engine, resolved.scf, None).expect("scf");
    let one = |operator| {
        engine
            .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let mut atoms = Vec::new();
    for shell in &basis.shells {
        for _ in 0..shell.size() {
            atoms.push(shell.atom);
        }
    }
    FittedNative {
        core: one(OneElectronOperator::Kinetic)
            .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
            .expect("core Hamiltonian"),
        overlap: one(OneElectronOperator::Overlap),
        position: Axis::ALL.map(|axis| one(OneElectronOperator::Dipole(axis))),
        atoms,
        scf,
        auxiliary,
        basis,
        mol,
        ctx,
    }
}

impl FittedNative {
    fn local(&self) -> pno::domain::LocalData<'_> {
        pno::domain::LocalData {
            atom_of_function: &self.atoms,
            dipole: [&self.position[0], &self.position[1], &self.position[2]],
        }
    }

    fn boys(&self) -> Localization<'_> {
        Localization::FosterBoys {
            dipole: [&self.position[0], &self.position[1], &self.position[2]],
        }
    }

    /// `domain::run` on the global fit over the job's RI set.
    fn global(&self, settings: &pno::domain::DomainSettings) -> pno::domain::DomainResult {
        use qemicore_corr::cc::factorized::{Factors, MeanField, Reference};
        let aux = BasisSet::build(self.auxiliary, &self.mol).expect("auxiliary");
        let fitted = qemicore_ints::df::fit(&self.ctx, &self.basis, &aux).expect("fit");
        let reference = Reference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            factors: Factors::from_fitted(
                &fitted,
                qemicore_corr::Fitting {
                    auxiliary: self.auxiliary,
                    n_atoms: self.mol.atoms.len(),
                },
            ),
            mean_field: MeanField::Canonical {
                orbital_energies: &self.scf.orbital_energies,
            },
            coefficients: &self.scf.coefficients,
            alpha: self.scf.n_occupied,
            beta: self.scf.n_occupied,
        };
        pno::domain::run(&self.ctx, &reference, &self.boys(), &self.local(), settings)
            .expect("domain PNO, global fit")
    }

    /// `domain::run_local_fit` on the raw three-centre integrals over the
    /// job's RI set.
    fn local_fit(&self, settings: &pno::domain::DomainSettings) -> pno::domain::DomainResult {
        let aux = BasisSet::build(self.auxiliary, &self.mol).expect("auxiliary");
        let raw = qemicore_ints::df::three_centre(&self.ctx, &self.basis, &aux).expect("raw");
        let reference = pno::domain::FittedReference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            coefficients: &self.scf.coefficients,
            orbital_energies: &self.scf.orbital_energies,
            alpha: self.scf.n_occupied,
            beta: self.scf.n_occupied,
            three_centre: &raw.three,
            metric: &raw.metric,
            auxiliary_atoms: &raw.auxiliary_atoms,
            auxiliary: self.auxiliary,
        };
        pno::domain::run_local_fit(&self.ctx, &reference, &self.boys(), &self.local(), settings)
            .expect("domain PNO, local fit")
    }

    /// The molecular grid at the medium settings and the basis values on
    /// it, built here as the DFT layer builds them.
    fn grid(&self) -> (MolecularGrid, BasisValues) {
        let grid =
            MolecularGrid::build(&self.ctx, &self.mol, GridSettings::medium()).expect("grid");
        let values =
            basis_eval::evaluate(&self.ctx, &self.basis, &grid.points, false).expect("values");
        (grid, values)
    }

    /// `domain::run_with_criterion` on the global fit, the differential
    /// overlap at `cut` on [`FittedNative::grid`].
    fn global_overlap(
        &self,
        settings: &pno::domain::DomainSettings,
        cut: f64,
    ) -> pno::domain::DomainResult {
        use qemicore_corr::cc::factorized::{Factors, MeanField, Reference};
        let aux = BasisSet::build(self.auxiliary, &self.mol).expect("auxiliary");
        let fitted = qemicore_ints::df::fit(&self.ctx, &self.basis, &aux).expect("fit");
        let reference = Reference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            factors: Factors::from_fitted(
                &fitted,
                qemicore_corr::Fitting {
                    auxiliary: self.auxiliary,
                    n_atoms: self.mol.atoms.len(),
                },
            ),
            mean_field: MeanField::Canonical {
                orbital_energies: &self.scf.orbital_energies,
            },
            coefficients: &self.scf.coefficients,
            alpha: self.scf.n_occupied,
            beta: self.scf.n_occupied,
        };
        let (grid, values) = self.grid();
        let criterion = pno::domain::DomainCriterion::DifferentialOverlap {
            grid: pno::domain::QuadratureGrid {
                weights: &grid.weights,
                values: &values,
            },
            cut,
        };
        pno::domain::run_with_criterion(
            &self.ctx,
            &reference,
            &self.boys(),
            &self.local(),
            settings,
            &criterion,
        )
        .expect("domain PNO, differential overlap, global fit")
    }

    /// `domain::run_local_fit_with_criterion`, the differential overlap at
    /// `cut` on [`FittedNative::grid`].
    fn local_fit_overlap(
        &self,
        settings: &pno::domain::DomainSettings,
        cut: f64,
    ) -> pno::domain::DomainResult {
        let aux = BasisSet::build(self.auxiliary, &self.mol).expect("auxiliary");
        let raw = qemicore_ints::df::three_centre(&self.ctx, &self.basis, &aux).expect("raw");
        let reference = pno::domain::FittedReference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            coefficients: &self.scf.coefficients,
            orbital_energies: &self.scf.orbital_energies,
            alpha: self.scf.n_occupied,
            beta: self.scf.n_occupied,
            three_centre: &raw.three,
            metric: &raw.metric,
            auxiliary_atoms: &raw.auxiliary_atoms,
            auxiliary: self.auxiliary,
        };
        let (grid, values) = self.grid();
        let criterion = pno::domain::DomainCriterion::DifferentialOverlap {
            grid: pno::domain::QuadratureGrid {
                weights: &grid.weights,
                values: &values,
            },
            cut,
        };
        pno::domain::run_local_fit_with_criterion(
            &self.ctx,
            &reference,
            &self.boys(),
            &self.local(),
            settings,
            &criterion,
        )
        .expect("domain PNO, differential overlap, local fit")
    }
}

/// The job's block against a direct domain-based result, to the bit.
#[allow(
    clippy::too_many_lines,
    reason = "one comparison per reported member, read top to bottom"
)]
fn assert_domains_are_direct(result: &CalcResult, direct: &pno::domain::DomainResult) {
    let cluster = result.coupled_cluster.as_ref().expect("block");
    let got = block(result);
    let scf_total = result.energy.scf;
    assert_eq!(
        result.energy.correlation.expect("correlation").to_bits(),
        direct.correlation.to_bits()
    );
    assert_eq!(
        result.energy.total.to_bits(),
        (scf_total + direct.correlation).to_bits()
    );
    assert_eq!(
        cluster.ccsd_correlation.to_bits(),
        direct.ccsd_correlation.to_bits()
    );
    assert_eq!(
        cluster.triples_correction.map(f64::to_bits),
        direct.triples.map(|report| report.correction.to_bits())
    );
    // No full-space MP2 exists on this path.
    assert_eq!(cluster.mp2_correlation, None);
    assert_eq!(
        cluster.t1_diagnostic.to_bits(),
        direct.t1_diagnostic.to_bits()
    );
    let last = direct.history.last().expect("an iteration");
    assert_eq!(cluster.iterations, last.iteration);
    assert_eq!(
        cluster.residual_norm.to_bits(),
        last.residual_norm.to_bits()
    );
    let factors = cluster
        .factorization
        .as_ref()
        .expect("the factors' measure");
    assert_eq!(factors.vectors, direct.factorization.vectors);
    assert_eq!(
        factors.error_estimate.to_bits(),
        direct.factorization.error_estimate.to_bits()
    );

    assert_eq!(got.model, workflow::coupled_cluster::PNO_DOMAIN_MODEL);
    assert_eq!(
        (got.strong_pairs, got.weak_pairs),
        (direct.strong_pairs, direct.weak_pairs)
    );
    let kept: Vec<usize> = direct
        .pairs
        .iter()
        .filter(|pair| pair.class == pno::domain::PairClass::Strong)
        .map(|pair| pair.pnos)
        .collect();
    assert_eq!(got.pair_natural_orbitals, kept);
    assert_eq!(got.singles_spaces, direct.singles_spaces);
    for (reported, expected) in [
        (got.strong_pair_correlation, direct.strong_pair_correlation),
        (got.weak_pair_correlation, direct.weak_pair_correlation),
        (got.pno_correction, direct.pno_correction),
        (got.truncated_mp2_correlation, direct.mp2.truncated),
        (got.truncation_uncertainty, direct.truncation_uncertainty()),
    ] {
        assert_eq!(reported.to_bits(), expected.to_bits());
    }
    assert_eq!(got.truncation.len(), direct.truncation.len());
    for (line, term) in got.truncation.iter().zip(&direct.truncation) {
        assert_eq!(line.applied.to_bits(), term.applied.to_bits());
        assert_eq!(line.uncertainty.to_bits(), term.uncertainty.to_bits());
        assert_eq!(line.note, term.note);
    }
    let domains = got.domains.as_ref().expect("the domains member");
    assert_eq!(domains.distant_pairs, direct.distant_pairs);
    assert_eq!(
        domains.distant_pair_correlation.to_bits(),
        direct.distant_pair_correlation.to_bits()
    );
    assert_eq!(
        domains.domain_mp2_correlation.to_bits(),
        direct.mp2.domain.to_bits()
    );
    assert_eq!(domains.orbital_domains, direct.orbital_domains);
    let (work, counted) = (&domains.work, &direct.work);
    assert_eq!(
        [
            work.transformation,
            work.fitting,
            work.domains,
            work.measurement,
            work.local_mp2,
            work.per_iteration,
            work.iterations_total,
            work.triples,
            work.canonical_ladder,
        ],
        [
            counted.transformation,
            counted.fitting,
            counted.domains,
            counted.measurement,
            counted.local_mp2,
            counted.per_iteration,
            counted.iterations_total,
            counted.triples,
            counted.canonical_ladder,
        ]
    );
    assert_eq!(work.contexts, counted.contexts);
    assert_eq!(
        work.mean_fitting_atoms.to_bits(),
        counted.mean_fitting_atoms.to_bits()
    );
    assert_eq!(work.largest_domain_paos, counted.largest_domain_paos);
    assert_eq!(work.coupled_spaces, counted.coupled_spaces);
    // The criterion as the method reported it.
    let criterion = domains.criterion.as_ref().expect("the criterion");
    let report = &direct.criterion;
    let mulliken = report.kind == pno::domain::DomainCriterionKind::Mulliken;
    assert_eq!(
        criterion.kind,
        if mulliken {
            "mulliken"
        } else {
            "differential_overlap"
        }
    );
    assert_eq!(criterion.cut.to_bits(), report.cut.to_bits());
    assert_eq!(
        criterion.smallest_included.map(f64::to_bits),
        Some(report.smallest_included.to_bits())
    );
    assert_eq!(
        criterion.largest_excluded.to_bits(),
        report.largest_excluded.to_bits()
    );
    assert_eq!(criterion.grid_points, report.grid_points);
    assert_eq!(
        criterion.norm_deviation.to_bits(),
        report.norm_deviation.to_bits()
    );
    assert_eq!(
        domains.cut_mulliken.map(f64::to_bits),
        mulliken.then(|| direct.settings.cut_mulliken.to_bits())
    );
}

/// Two distant hydrogen molecules in cc-pVDZ on the fitted route.
fn distant_domains(pno_block: &str) -> JobSpec {
    job(
        DISTANT_PAIR,
        &format!(
            r#""method":{{"method":"PNO-CCSD(T)","basis":"cc-pVDZ","pno":{pno_block}}},"engine":{{"fock":"df","convergence":1e-10}}"#
        ),
    )
}

/// **A domain-based PNO job is `domain::run` on the job's factors, and with
/// `fit = "local"` `domain::run_local_fit` on the raw three-centre
/// integrals, to the bit**: two hydrogen molecules twelve Ångström apart in
/// cc-pVDZ over cc-pVDZ-RIFIT, whose one inter-molecular pair has domains
/// that share no atom and is entered by its dipole estimate.
#[test]
fn a_domain_job_is_the_domain_method_called_directly_to_the_bit() {
    use pno::domain::DomainSettings;

    let spec = distant_domains(r#"{"domains":{}}"#);
    let result = run(&spec);
    let native = fitted_native(&spec);
    assert_eq!(native.auxiliary, "cc-pVDZ-RIFIT");
    assert_eq!(
        native.scf.energy_total.to_bits(),
        result.energy.scf.to_bits()
    );
    let settings = DomainSettings {
        pno: PnoSettings {
            frozen_core: None,
            ..PnoSettings::preset(Preset::Normal)
        },
        ..DomainSettings::preset(Preset::Normal)
    };
    let direct = native.global(&settings);
    assert_domains_are_direct(&result, &direct);
    let global_correlation = result.energy.correlation.expect("correlation");
    let got = block(&result);
    let domains = got.domains.as_ref().expect("domains");
    assert_eq!(domains.fit, "global");
    assert_eq!(domains.auxiliary, None);
    assert_eq!(domains.distant_pairs, 1, "{domains:?}");
    assert_eq!(domains.orbital_domains.len(), 2);
    assert_eq!(domains.work.contexts, 1);
    assert_eq!(got.triples.as_ref().expect("triples").mode, "canonical");
    for source in ["distant pairs", "domains"] {
        assert!(
            got.truncation.iter().any(|line| line.source == source),
            "{source}: {:?}",
            got.truncation
        );
    }
    let factors = result
        .coupled_cluster
        .as_ref()
        .and_then(|c| c.factorization.as_ref())
        .expect("factors");
    assert_eq!(factors.kind, "density_fitting");
    assert_eq!(factors.auxiliary.as_deref(), Some("cc-pVDZ-RIFIT"));

    // The local fit, (T0) by default and the full-space measurement asked.
    let spec = distant_domains(r#"{"domains":{"fit":"local","measure_full_space":true}}"#);
    let result = run(&spec);
    let settings = DomainSettings {
        pno: PnoSettings {
            frozen_core: None,
            triples: Triples::SemicanonicalTno,
            ..PnoSettings::preset(Preset::Normal)
        },
        measure_full_space: true,
        ..DomainSettings::preset(Preset::Normal)
    };
    let direct = native.local_fit(&settings);
    assert_domains_are_direct(&result, &direct);
    let got = block(&result);
    let domains = got.domains.as_ref().expect("domains");
    assert_eq!(domains.fit, "local");
    assert_eq!(domains.auxiliary.as_deref(), Some("cc-pVDZ-RIFIT"));
    assert!(domains.measure_full_space && domains.work.measurement > 0);
    assert!(domains.work.contexts > 1);
    assert_eq!(got.triples.as_ref().expect("triples").mode, "t0");
    assert_eq!(got.cut_tno, Some(pno::DEFAULT_CUT_TNO));
    println!(
        "(H2)2 at 12 Å, cc-pVDZ: global fit {global_correlation:.10} ((T)), local fit {:.10} \
         ((T0)) Eh; {} distant pair(s), {} contexts, {} multiply-adds per CCSD evaluation \
         against {} for one canonical ladder",
        result.energy.correlation.expect("correlation"),
        domains.distant_pairs,
        domains.work.contexts,
        domains.work.per_iteration,
        domains.work.canonical_ladder
    );
    assert_eq!(native.ctx.memory().used(), 0);
}

/// **A differential-overlap job is `domain::run_with_criterion`, and with
/// `fit = "local"` `domain::run_local_fit_with_criterion`, on the medium
/// molecular grid and the basis values on it, to the bit**: the same two
/// distant hydrogen molecules, at `T_CutDO` of the default set and, for the
/// local fit, of `LoosePNO` with that set's `T_CutPNO` and `T_CutPairs`.
#[test]
fn a_differential_overlap_job_is_the_criterion_called_directly_to_the_bit() {
    use pno::domain::DomainSettings;

    let spec = distant_domains(r#"{"domains":{"criterion":"differential_overlap"}}"#);
    let result = run(&spec);
    let native = fitted_native(&spec);
    let settings = DomainSettings {
        pno: PnoSettings {
            frozen_core: None,
            ..PnoSettings::preset(Preset::Normal)
        },
        ..DomainSettings::preset(Preset::Normal)
    };
    let cut = pno::domain::default_cut_differential_overlap(Preset::Normal);
    let direct = native.global_overlap(&settings, cut);
    assert_domains_are_direct(&result, &direct);
    let domains = block(&result).domains.as_ref().expect("domains");
    let criterion = domains.criterion.as_ref().expect("criterion");
    assert_eq!(criterion.kind, "differential_overlap");
    assert_eq!(criterion.cut.to_bits(), cut.to_bits());
    let (grid, values) = native.grid();
    assert_eq!(criterion.grid_points, grid.len());
    assert_eq!(values.points, grid.len());
    assert!(criterion.norm_deviation < pno::domain::GRID_NORM_TOLERANCE);
    // The far molecule overlaps neither orbital: one atom pair per domain.
    assert_eq!(domains.orbital_domains.len(), 2);
    assert!(
        domains.orbital_domains.iter().all(|atoms| atoms.len() == 2),
        "{:?}",
        domains.orbital_domains
    );
    assert_eq!(domains.distant_pairs, 1);
    assert_eq!(domains.cut_mulliken, None);
    let global_correlation = direct.correlation;

    let spec = distant_domains(
        r#"{"preset":"LoosePNO","domains":{"criterion":"differential_overlap","fit":"local"}}"#,
    );
    let result = run(&spec);
    let settings = DomainSettings {
        pno: PnoSettings {
            frozen_core: None,
            triples: Triples::SemicanonicalTno,
            ..PnoSettings::preset(Preset::Loose)
        },
        ..DomainSettings::preset(Preset::Loose)
    };
    let loose = pno::domain::default_cut_differential_overlap(Preset::Loose);
    let direct = native.local_fit_overlap(&settings, loose);
    assert_domains_are_direct(&result, &direct);
    let got = block(&result);
    assert_eq!(
        got.cut_pno.to_bits(),
        PnoSettings::preset(Preset::Loose).cut_pno.to_bits()
    );
    let domains = got.domains.as_ref().expect("domains");
    assert_eq!(domains.fit, "local");
    assert_eq!(
        domains.criterion.as_ref().expect("criterion").cut.to_bits(),
        loose.to_bits()
    );
    println!(
        "(H2)2 at 12 Å, cc-pVDZ, differential overlap on {} points (norm departure {:.1e}): \
         global fit {:.10} Eh at T_CutDO = {cut:e}, local fit {:.10} Eh at {loose:e}",
        criterion.grid_points,
        criterion.norm_deviation,
        global_correlation,
        result.energy.correlation.expect("correlation"),
    );
    assert_eq!(native.ctx.memory().used(), 0);
}

/// **The domain controls are refused where they cannot run, by name**, from
/// the run and the plan alike; they are in the identity and written back as
/// numbers; and the plan prices the method's preparation and declines to
/// price the time.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one table of refusals, then the identity, then the plan"
)]
fn domain_controls_are_refused_by_name_written_back_and_planned() {
    for (pno_block, engine, code, names) in [
        (
            r#"{"domains":{}}"#,
            r#""convergence":1e-10"#,
            "UNSUPPORTED",
            "coupled cluster (PNO-CCSD(T)) on the dense-integral route",
        ),
        (
            r#"{"domains":{"fit":"local"}}"#,
            r#""cholesky_threshold":1e-6"#,
            "UNSUPPORTED",
            "domain-local fitting (method.pno.domains.fit = \"local\") on a Cholesky",
        ),
        (
            r#"{"triples":"canonical","domains":{"fit":"local"}}"#,
            r#""fock":"df""#,
            "UNSUPPORTED",
            "canonical (T) with domain-local fitting",
        ),
        (
            r#"{"domains":{"cut_orthogonal":0.5}}"#,
            r#""fock":"df""#,
            "INVALID_INPUT",
            "method.pno.domains.cut_orthogonal",
        ),
        (
            r#"{"domains":{"cut_distant":1}}"#,
            r#""fock":"df""#,
            "INVALID_INPUT",
            "method.pno.domains.cut_distant",
        ),
        (
            r#"{"domains":{"fit":"sparse"}}"#,
            r#""fock":"df""#,
            "INVALID_INPUT",
            "method.pno.domains.fit",
        ),
        (
            r#"{"domains":{"criterion":"doi"}}"#,
            r#""fock":"df""#,
            "INVALID_INPUT",
            "method.pno.domains.criterion",
        ),
        (
            r#"{"domains":{"criterion":"differential_overlap","cut_mulliken":1e-3}}"#,
            r#""fock":"df""#,
            "INVALID_INPUT",
            "method.pno.domains.cut_mulliken",
        ),
        (
            r#"{"domains":{"cut_differential_overlap":1e-2}}"#,
            r#""fock":"df""#,
            "INVALID_INPUT",
            "method.pno.domains.cut_differential_overlap",
        ),
        (
            r#"{"domains":{"criterion":"differential_overlap","cut_differential_overlap":-1}}"#,
            r#""fock":"df""#,
            "INVALID_INPUT",
            "method.pno.domains.cut_differential_overlap",
        ),
        (
            r#"{"domains":{"criterion":"differential_overlap"}}"#,
            r#""convergence":1e-10"#,
            "UNSUPPORTED",
            "coupled cluster (PNO-CCSD(T)) on the dense-integral route",
        ),
    ] {
        let spec = job(
            DISTANT_PAIR,
            &format!(
                r#""method":{{"method":"PNO-CCSD(T)","basis":"cc-pVDZ","pno":{pno_block}}},"engine":{{{engine}}}"#
            ),
        );
        let error = refusal(workflow::execute(&Ctx::new(), &spec));
        assert_eq!(error.code(), code, "{pno_block}: {error}");
        let text = error.to_string();
        assert!(text.contains(names), "{pno_block}: {text}");
        assert_eq!(
            workflow::plan(&spec, u64::MAX)
                .expect_err("plan")
                .to_string(),
            text
        );
    }

    // Written back as numbers, the defaults among them; each control is in
    // the run id, and the defaults spelled out are the defaults.
    let document = canonical(&distant_domains(r#"{"domains":{"fit":"local"}}"#));
    assert_eq!(
        document["method"]["pno"]["domains"],
        serde_json::json!({
            "cut_mulliken": pno::domain::DEFAULT_CUT_MULLIKEN,
            "cut_orthogonal": pno::domain::DEFAULT_CUT_ORTHOGONAL,
            "cut_distant": pno::domain::DEFAULT_CUT_DISTANT,
            "measure_full_space": false,
            "fit": "local"
        })
    );
    assert_eq!(document["method"]["pno"]["triples"], "t0");
    let base = id(&distant_domains(r#"{"domains":{}}"#));
    assert_eq!(
        base,
        id(&distant_domains(
            r#"{"domains":{"cut_mulliken":1e-3,"cut_orthogonal":1e-7,"cut_distant":1e-6,"measure_full_space":false,"fit":"global"}}"#
        ))
    );
    let mut seen = vec![base, id(&distant_domains("{}"))];
    for block in [
        r#"{"domains":{"cut_mulliken":1e-4}}"#,
        r#"{"domains":{"cut_orthogonal":1e-6}}"#,
        r#"{"domains":{"cut_distant":0}}"#,
        r#"{"domains":{"measure_full_space":true}}"#,
        r#"{"domains":{"fit":"local"}}"#,
    ] {
        let other = id(&distant_domains(block));
        assert!(!seen.contains(&other), "{block} is not in the run id");
        seen.push(other);
    }
    // A job without the block runs the same model at the same defaults,
    // and is written back as the job that names them.
    assert_eq!(seen[0], seen[1]);
    assert_eq!(
        canonical(&distant_domains("{}")),
        canonical(&distant_domains(r#"{"domains":{}}"#))
    );
    // The default criterion named is the default job; the differential
    // overlap is written back with its threshold and without T_CutMKN, and
    // its default spelled out is its default.
    assert_eq!(
        id(&distant_domains(r#"{"domains":{"criterion":"mulliken"}}"#)),
        seen[0]
    );
    let overlap = distant_domains(r#"{"domains":{"criterion":"differential_overlap"}}"#);
    assert_eq!(
        canonical(&overlap)["method"]["pno"]["domains"],
        serde_json::json!({
            "criterion": "differential_overlap",
            "cut_differential_overlap": pno::domain::default_cut_differential_overlap(Preset::Normal),
            "cut_orthogonal": pno::domain::DEFAULT_CUT_ORTHOGONAL,
            "cut_distant": pno::domain::DEFAULT_CUT_DISTANT,
            "measure_full_space": false,
            "fit": "global"
        })
    );
    let overlap_id = id(&overlap);
    assert!(!seen.contains(&overlap_id));
    assert_eq!(
        overlap_id,
        id(&distant_domains(
            r#"{"domains":{"criterion":"differential_overlap","cut_differential_overlap":1e-2}}"#
        ))
    );
    // The named sets: the published names are the short ones, and a set's
    // T_CutDO is written back as a number an explicit value overrides.
    assert_eq!(
        id(&distant_domains(
            r#"{"preset":"TightPNO","domains":{"criterion":"differential_overlap"}}"#
        )),
        id(&distant_domains(
            r#"{"preset":"tight","domains":{"criterion":"differential_overlap"}}"#
        ))
    );
    let tight = canonical(&distant_domains(
        r#"{"preset":"TightPNO","domains":{"criterion":"differential_overlap"}}"#,
    ));
    assert_eq!(tight["method"]["pno"].get("preset"), None);
    assert_eq!(
        tight["method"]["pno"]["domains"]["cut_differential_overlap"],
        pno::domain::default_cut_differential_overlap(Preset::Tight)
    );
    assert_eq!(
        tight["method"]["pno"]["cut_pno"],
        PnoSettings::preset(Preset::Tight).cut_pno
    );
    let overridden = canonical(&distant_domains(
        r#"{"preset":"TightPNO","domains":{"criterion":"differential_overlap","cut_differential_overlap":4e-2}}"#,
    ));
    assert_eq!(
        overridden["method"]["pno"]["domains"]["cut_differential_overlap"],
        4e-2
    );
    // Under the Mulliken criterion a set leaves T_CutMKN at its one default.
    assert_eq!(
        canonical(&distant_domains(r#"{"preset":"LoosePNO","domains":{}}"#))["method"]["pno"]["domains"]
            ["cut_mulliken"],
        pno::domain::DEFAULT_CUT_MULLIKEN
    );

    // The plan prices the grid and the basis values on it, beside what the
    // same job under the Mulliken criterion is priced at.
    let mulliken = workflow::plan(&distant_domains(r#"{"domains":{}}"#), u64::MAX).expect("plan");
    let gridded = workflow::plan(&overlap, u64::MAX).expect("plan");
    let mol = qemicore::mol::io::parse(
        DISTANT_PAIR,
        qemicore::mol::io::Format::classify(DISTANT_PAIR).expect("format"),
        0,
        1,
    )
    .expect("mol");
    let points =
        u64::try_from(GridSettings::medium().pruned_points(&mol).expect("points")).expect("count");
    let functions = u64::try_from(gridded.basis.functions).expect("functions");
    assert_eq!(functions, 20);
    assert_eq!(
        gridded.memory.required_bytes - mulliken.memory.required_bytes,
        points * (workflow::coupled_cluster::GRID_BYTES_PER_POINT + 8 * functions)
    );

    let plan =
        workflow::plan(&distant_domains(r#"{"domains":{"fit":"local"}}"#), u64::MAX).expect("plan");
    let reference = workflow::plan(
        &job(
            DISTANT_PAIR,
            r#""method":{"method":"MP2","basis":"cc-pVDZ"},"engine":{"fock":"df"}"#,
        ),
        u64::MAX,
    )
    .expect("plan");
    assert!(plan.memory.required_bytes > 0);
    assert!(reference.memory.required_bytes > 0);
    match &plan.cost {
        CostEstimate::NotYet { not_yet } => {
            assert!(not_yet.contains("domain-based PNO-CCSD(T)"), "{not_yet}");
            assert!(
                not_yet.contains("coupled_cluster.pno.domains.work"),
                "{not_yet}"
            );
        }
        CostEstimate::Predicted { .. } => panic!("a domain PNO plan quoted a time"),
    }
}

//! Two-point extrapolation of PNO-CCSD(T) to the complete pair natural
//! orbital space (`method.pno.extrapolation`), through the job layer.
//!
//! - **The library, to the bit.** On Cholesky factors a job is
//!   [`qemicore_corr::cc::pno::extrapolation::run`] on a reference built
//!   here the way the job builds it.
//! - **Every route.** On Cholesky factors and with both domain fits on the
//!   fitted route
//!   the two component energies of an extrapolating job are, to the bit,
//!   the energies of the two single-threshold jobs at those thresholds (which
//!   `pno_jobs` holds to the library), and the extrapolated energies are
//!   `(1 − F) E_loose + F E_tight` of them.
//! - **Identity.** A job without the block keeps the canonical document it
//!   had; the block's defaults are written back and no single threshold is
//!   written beside them.
//! - **Refusals.** `cut_pno` beside the block, points that do not tighten,
//!   a factor out of range and the dense route, by name.
//!
//! The molecules are tiny, and that is the regime where the published
//! factor overshoots: these tests hold the wiring, not the accuracy of the
//! extrapolation.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare method output to the bit and keep one scenario per function"
)]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, PnoExtrapolationInfo, Status};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_corr::cc::factorized::{Factors, MeanField, Reference};
use qemicore_corr::cc::pno::domain::{DomainCriterion, DomainSettings, LocalData};
use qemicore_corr::cc::pno::extrapolation::{self, ExtrapolationSettings};
use qemicore_corr::cc::pno::{Localization, PnoSettings};
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_scf::{ScfSettings, rhf};

const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
/// Two hydrogen molecules twelve ångström apart.
const DISTANT_PAIR: &str = "H 0 0 0\nH 0 0 0.74\nH 12 0 0\nH 12 0 0.74";

/// The two thresholds every test here extrapolates between: far looser than
/// the published pair, so that the pair spaces of molecules this small
/// differ between the two points.
const LOOSE: f64 = 1e-4;
const TIGHT: f64 = 1e-6;

/// The Cholesky threshold of the water jobs here, and their engine member:
/// the pair-natural-orbital methods run from factors only.
const THRESHOLD: f64 = 1e-6;
const CHOLESKY: &str = r#","engine":{"cholesky_threshold":1e-6}"#;

fn job(geom: &str, body: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom}}},{body}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

fn run(spec: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, spec).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    result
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
    serde_json::to_value(workflow::settings::canonical_spec(spec).expect("canonical"))
        .expect("json")
}

fn extrapolation_of(result: &CalcResult) -> &PnoExtrapolationInfo {
    result
        .coupled_cluster
        .as_ref()
        .and_then(|cluster| cluster.pno.as_ref())
        .and_then(|block| block.extrapolation.as_ref())
        .expect("the extrapolation")
}

/// `(1 − F) E_loose + F E_tight`, as the library writes it.
fn continued(loose: f64, tight: f64, factor: f64) -> f64 {
    (1.0 - factor) * loose + factor * tight
}

/// A job of `route` (the document's `method` and `engine` members after
/// the PNO block) with the PNO block `pno`.
fn routed(geom: &str, method: &str, basis: &str, pno: &str, engine: &str) -> JobSpec {
    job(
        geom,
        &format!(r#""method":{{"method":"{method}","basis":"{basis}","pno":{pno}}}{engine}"#),
    )
}

/// The extrapolating job of a route against the two single-threshold jobs
/// of the same route: components to the bit, the extrapolated energies the
/// library's combination of them, and the block the tighter calculation's.
fn check_route(label: &str, geom: &str, method: &str, basis: &str, extra: &str, engine: &str) {
    let factor = 1.5;
    let both = run(&routed(
        geom,
        method,
        basis,
        &format!(
            r#"{{{extra}"extrapolation":{{"cut_pno_loose":{LOOSE:e},"cut_pno_tight":{TIGHT:e}}}}}"#
        ),
        engine,
    ));
    let single = |cut: f64| {
        run(&routed(
            geom,
            method,
            basis,
            &format!(r#"{{{extra}"cut_pno":{cut:e}}}"#),
            engine,
        ))
    };
    let (loose, tight) = (single(LOOSE), single(TIGHT));
    let found = extrapolation_of(&both);
    let cluster = both.coupled_cluster.as_ref().expect("block");
    let block = cluster.pno.as_ref().expect("pno");
    assert_eq!(found.factor, factor, "{label}");
    assert_eq!((found.cut_pno_loose, found.cut_pno_tight), (LOOSE, TIGHT));
    for (point, job) in [(&found.loose, &loose), (&found.tight, &tight)] {
        let other = job.coupled_cluster.as_ref().expect("block");
        assert_eq!(
            point.ccsd_correlation.to_bits(),
            other.ccsd_correlation.to_bits(),
            "{label}"
        );
        assert_eq!(
            point.triples.map(f64::to_bits),
            other.triples_correction.map(f64::to_bits),
            "{label}"
        );
        assert_eq!(
            point.correlation.to_bits(),
            job.energy.correlation.expect("correlation").to_bits(),
            "{label}"
        );
    }
    // The extrapolated energies are the library's combination of the two.
    let ccsd = continued(
        found.loose.ccsd_correlation,
        found.tight.ccsd_correlation,
        factor,
    );
    assert_eq!(found.ccsd_correlation.to_bits(), ccsd.to_bits(), "{label}");
    assert_eq!(
        cluster.ccsd_correlation.to_bits(),
        ccsd.to_bits(),
        "{label}"
    );
    let triples = found
        .loose
        .triples
        .zip(found.tight.triples)
        .map(|(x, y)| continued(x, y, factor));
    assert_eq!(
        found.triples.map(f64::to_bits),
        triples.map(f64::to_bits),
        "{label}"
    );
    assert_eq!(
        cluster.triples_correction.map(f64::to_bits),
        triples.map(f64::to_bits),
        "{label}"
    );
    assert!(triples.is_some(), "{label}: a (T) method");
    let correlation = both.energy.correlation.expect("correlation");
    assert_eq!(
        correlation.to_bits(),
        found.correlation.to_bits(),
        "{label}"
    );
    assert!(
        (correlation - (ccsd + triples.unwrap_or(0.0))).abs() < 1e-14,
        "{label}"
    );
    assert!(
        (both.energy.total - (both.energy.scf + correlation)).abs() < 1e-12,
        "{label}"
    );
    // The step beyond the tighter calculation, and its heuristic statement.
    assert!(
        (found.ccsd_step - (ccsd - found.tight.ccsd_correlation)).abs() < 1e-15,
        "{label}"
    );
    let step = found.ccsd_step.abs() + found.triples_step.map_or(0.0, f64::abs);
    assert!((found.uncertainty - step).abs() < 1e-15, "{label}");
    assert_eq!(found.evidence, "heuristic", "{label}");
    // The rest of the block is the tighter calculation's.
    let tight_block = tight
        .coupled_cluster
        .as_ref()
        .and_then(|c| c.pno.as_ref())
        .expect("pno");
    assert_eq!(block.cut_pno, TIGHT, "{label}");
    assert_eq!(
        block.pair_natural_orbitals, tight_block.pair_natural_orbitals,
        "{label}"
    );
    assert_eq!(
        block.strong_pair_correlation.to_bits(),
        tight_block.strong_pair_correlation.to_bits(),
        "{label}"
    );
    assert!(tight_block.extrapolation.is_none(), "{label}");
    println!(
        "{label}: loose {:.10}, tight {:.10}, extrapolated {:.10} Eh (step {:.2e})",
        found.loose.correlation, found.tight.correlation, found.correlation, found.uncertainty
    );
}

/// **On Cholesky factors a job is `extrapolation::run` called directly, to
/// the bit**, with the extrapolation's own budget terms on the result.
#[test]
fn a_cholesky_job_is_the_extrapolation_called_directly_to_the_bit() {
    let spec = routed(
        WATER,
        "PNO-CCSD(T)",
        "STO-3G",
        &format!(r#"{{"extrapolation":{{"cut_pno_loose":{LOOSE:e},"cut_pno_tight":{TIGHT:e}}}}}"#),
        CHOLESKY,
    );
    let result = run(&spec);

    let ctx = Ctx::new();
    let resolved = workflow::resolve(&spec).expect("resolve");
    let format = qemicore::mol::io::Format::classify(&spec.mol.geom).expect("format");
    let mol = qemicore::mol::io::parse(&spec.mol.geom, format, 0, 1).expect("mol");
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let engine = MdEngine::new();
    let one = |operator| {
        engine
            .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let mut scf = rhf::run(
        &ctx,
        &mol,
        &basis,
        &engine,
        ScfSettings {
            keep_integrals: true,
            ..resolved.scf
        },
    )
    .expect("scf");
    let eri = scf.eri.take().map_or_else(
        || {
            engine
                .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
                .expect("two-electron integrals")
        },
        qemicore_ints::EriArray::into_vec,
    );
    let core = one(OneElectronOperator::Kinetic)
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
        .expect("core Hamiltonian");
    let overlap = one(OneElectronOperator::Overlap);
    let position = Axis::ALL.map(|axis| one(OneElectronOperator::Dipole(axis)));
    let mut atoms = Vec::new();
    for shell in &basis.shells {
        for _ in 0..shell.size() {
            atoms.push(shell.atom);
        }
    }
    // The job's factors: the SCF's array decomposed at the job's threshold.
    let decomposition =
        qemicore_ints::cholesky::decompose(&ctx, &eri, basis.n_functions(), THRESHOLD)
            .expect("decomposition");
    let reference = Reference {
        core_hamiltonian: &core,
        overlap: &overlap,
        factors: Factors::from_cholesky(&decomposition, THRESHOLD),
        mean_field: MeanField::Canonical {
            orbital_energies: &scf.orbital_energies,
        },
        coefficients: &scf.coefficients,
        alpha: scf.n_occupied,
        beta: scf.n_occupied,
    };
    let dipole = [&position[0], &position[1], &position[2]];
    let points = ExtrapolationSettings {
        cut_pno_loose: LOOSE,
        cut_pno_tight: TIGHT,
        ..ExtrapolationSettings::default()
    };
    // No `method.pno.domains`: the method's default domain settings.
    let direct = extrapolation::run(
        &ctx,
        &reference,
        &Localization::FosterBoys { dipole },
        &LocalData {
            atom_of_function: &atoms,
            dipole,
        },
        &DomainSettings {
            pno: PnoSettings {
                frozen_core: (resolved.frozen_core > 0).then_some(resolved.frozen_core),
                ..PnoSettings::default()
            },
            ..DomainSettings::default()
        },
        &DomainCriterion::Mulliken,
        &points,
    )
    .expect("extrapolation");

    let found = extrapolation_of(&result);
    let outcome = &direct.extrapolation;
    assert_eq!(found.correlation.to_bits(), outcome.correlation.to_bits());
    assert_eq!(
        found.ccsd_correlation.to_bits(),
        outcome.ccsd_correlation.to_bits()
    );
    assert_eq!(
        found.triples.map(f64::to_bits),
        outcome.triples.map(f64::to_bits)
    );
    assert_eq!(found.uncertainty.to_bits(), outcome.uncertainty.to_bits());
    assert_eq!(found.note, outcome.note);
    assert_eq!(
        found.loose.correlation.to_bits(),
        direct.loose.correlation.to_bits()
    );
    assert_eq!(
        found.tight.correlation.to_bits(),
        direct.tight.correlation.to_bits()
    );
    assert_eq!(
        result.energy.total.to_bits(),
        (scf.energy_total + outcome.correlation).to_bits()
    );
    assert_eq!(
        result.energy.correlation.expect("correlation").to_bits(),
        outcome.correlation.to_bits()
    );
    // The extrapolation's own budget, term for term, is on the result.
    for term in &outcome.budget.terms {
        assert!(
            result
                .unc
                .terms
                .iter()
                .any(|listed| listed.source == term.source
                    && listed.plus == term.plus
                    && listed.minus == term.minus),
            "{:?} missing from {:?}",
            term.source,
            result.unc.terms
        );
    }
    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(report.contains("Two-point extrapolation"), "{report}");
    assert_eq!(ctx.memory().used(), 0);
}

/// **Every route extrapolates between its own two single-threshold jobs.**
#[test]
fn the_cholesky_route_combines_its_own_two_points() {
    check_route("Cholesky", WATER, "PNO-CCSD(T)", "STO-3G", "", CHOLESKY);
}

/// **The domain routes likewise**, with the global fit and the local one.
#[test]
fn the_domain_routes_combine_their_own_two_points() {
    const FITTED: &str = r#","engine":{"fock":"df","convergence":1e-10}"#;
    check_route(
        "domains, global fit",
        DISTANT_PAIR,
        "PNO-CCSD(T)",
        "cc-pVDZ",
        r#""domains":{},"#,
        FITTED,
    );
    check_route(
        "domains, local fit",
        DISTANT_PAIR,
        "PNO-CCSD(T)",
        "cc-pVDZ",
        r#""domains":{"fit":"local"},"#,
        FITTED,
    );
}

/// **Identity.** A job without the block is the document it was; the
/// block's defaults are written back, with no single threshold beside them.
#[test]
fn an_absent_block_keeps_the_identity_and_the_defaults_are_written_back() {
    let water = |pno: &str| {
        job(
            WATER,
            &format!(r#""method":{{"method":"PNO-CCSD(T)","basis":"STO-3G"{pno}}}{CHOLESKY}"#),
        )
    };
    let plain = canonical(&water(""));
    let block = &plain["method"]["pno"];
    assert!(block.get("extrapolation").is_none(), "{block}");
    assert!(block.get("cut_pno").is_some(), "{block}");
    let mut members: Vec<&str> = block
        .as_object()
        .expect("block")
        .keys()
        .map(String::as_str)
        .collect();
    members.sort_unstable();
    assert_eq!(
        members,
        ["cut_pairs", "cut_pno", "domains", "localization", "triples"]
    );

    let bare = water(r#","pno":{"extrapolation":{}}"#);
    let spelled = water(
        r#","pno":{"extrapolation":{"cut_pno_loose":1e-6,"cut_pno_tight":1e-7,"factor":1.5}}"#,
    );
    assert_eq!(id(&bare), id(&spelled));
    assert_ne!(id(&bare), id(&water("")));
    let written = &canonical(&bare)["method"]["pno"];
    assert_eq!(
        written["extrapolation"],
        serde_json::json!({"cut_pno_loose": 1e-6, "cut_pno_tight": 1e-7, "factor": 1.5})
    );
    assert!(written.get("cut_pno").is_none(), "{written}");
    // A canonical document resolves to itself.
    let again: JobSpec = serde_json::from_value(canonical(&bare)).expect("document");
    assert_eq!(id(&again), id(&bare));
    // Each member is in the identity.
    for other in [
        r#","pno":{"extrapolation":{"factor":1.3}}"#,
        r#","pno":{"extrapolation":{"cut_pno_tight":1e-8}}"#,
        r#","pno":{"extrapolation":{"cut_pno_loose":1e-5}}"#,
    ] {
        assert_ne!(id(&water(other)), id(&bare), "{other}");
    }
}

/// **Refusals, by name, at the run and at the plan.**
#[test]
fn what_the_block_does_not_read_and_points_out_of_range_are_refused_by_name() {
    for (pno, field) in [
        (
            r#"{"cut_pno":1e-7,"extrapolation":{}}"#,
            "method.pno.cut_pno",
        ),
        (
            r#"{"extrapolation":{"cut_pno_loose":1e-7,"cut_pno_tight":1e-6}}"#,
            "method.pno.extrapolation.cut_pno_tight",
        ),
        (
            r#"{"extrapolation":{"cut_pno_loose":0}}"#,
            "method.pno.extrapolation.cut_pno_loose",
        ),
        (
            r#"{"extrapolation":{"factor":3}}"#,
            "method.pno.extrapolation.factor",
        ),
    ] {
        let spec = routed(WATER, "PNO-CCSD(T)", "STO-3G", pno, CHOLESKY);
        for error in [
            refusal(workflow::execute(&Ctx::new(), &spec)),
            workflow::plan(&spec, u64::MAX).expect_err("plan"),
        ] {
            assert_eq!(error.code(), "INVALID_INPUT", "{pno}: {error}");
            assert!(error.to_string().contains(field), "{pno}: {error}");
        }
    }
    // The removed convergence series is an unknown member: no job document.
    assert!(
        JobSpec::from_json(
            r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"PNO-CCSD(T)","pno":{"convergence":[1e-8],"extrapolation":{}}},"engine":{"cholesky_threshold":1e-6}}"#
        )
        .is_err()
    );
    // The dense route has no pair-natural-orbital method to extrapolate.
    let spec = routed(
        WATER,
        "PNO-CCSD(T)",
        "STO-3G",
        r#"{"extrapolation":{}}"#,
        "",
    );
    for error in [
        refusal(workflow::execute(&Ctx::new(), &spec)),
        workflow::plan(&spec, u64::MAX).expect_err("plan"),
    ] {
        assert_eq!(error.code(), "UNSUPPORTED", "{error}");
        assert!(
            error.to_string().contains("on the dense-integral route"),
            "{error}"
        );
    }
    // A canonical coupled-cluster job reads no PNO block at all.
    let error = refusal(workflow::execute(
        &Ctx::new(),
        &routed(WATER, "CCSD(T)", "STO-3G", r#"{"extrapolation":{}}"#, ""),
    ));
    assert!(error.to_string().contains("method.pno"), "{error}");
    // The capabilities document carries the measured finding.
    let document = workflow::capabilities_document().expect("capabilities");
    let text = document.to_string();
    assert!(text.contains("4 of 16"), "the measured finding is stated");
    assert!(text.contains("prefer the tighter calculation"));
}

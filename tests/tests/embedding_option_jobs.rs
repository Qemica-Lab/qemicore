//! The two embedding options of the 2026-11 round through the job layer:
//! concentric-localisation virtuals on projection embedding
//! (`fragmentation.virtual_shells`) and the systematically improvable
//! embedding on one-shot DMET
//! (`fragmentation.bath_natural_orbital_threshold`).
//!
//! The methods are validated where they live (`qemicore-embed`). What is
//! held here is the wiring:
//!
//! - **The library, to the bit.** A job with `virtual_shells` is
//!   `projection::run_concentric`, one with the threshold is
//!   `sie::run_with`, each on a closed-shell SCF converged here with the
//!   job's resolved settings.
//! - **Limits, through the job.** Enough shells return the untruncated
//!   embedding up to the level-shifted orbitals' contribution; threshold
//!   zero is the solver on the whole molecule, which is the ordinary
//!   coupled-cluster job.
//! - **Refusals**, by name, from the run, the plan and the canonical
//!   document.
//! - **Identity.** Run ids recorded before the members existed are
//!   unchanged, and a job without them gains no key.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare method output to the bit and keep one scenario per function"
)]

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::TermKind;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::CalcResult;
use qemicore_embed::fragment::{self, LocalOrbitals};
use qemicore_embed::projection::{self, ConcentricSettings, HighLevel, ProjectionSettings};
use qemicore_embed::sie::{self, SieSettings};
use qemicore_embed::{Reference, Solver};
use qemicore_ints::{IntegralEngine, MdEngine};
use qemicore_workflow as workflow;

/// Two H2 molecules 3.3 Å apart, end to end.
const H2_PAIR: &str = "H 0 0 0\nH 0 0 0.74\nH 0 0 4.04\nH 0 0 4.78";
/// A linear H4 chain.
const H4: &str = "H 0 0 0\nH 0 0 0.9\nH 0 0 1.8\nH 0 0 2.7";
/// A linear H6 chain: large enough that a bath natural orbital threshold
/// leaves part of the environment outside a two-atom fragment's cluster.
const H6: &str = "H 0 0 0\nH 0 0 0.9\nH 0 0 1.8\nH 0 0 2.7\nH 0 0 3.6\nH 0 0 4.5";

fn job(geom: &str, basis: &str, extra: &str, block: &str) -> JobSpec {
    JobSpec::from_json(&format!(
        r#"{{"mol":{{"geom":{geom}}},"method":{{"method":"RHF","basis":"{basis}"}}{extra},"fragmentation":{block}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    ))
    .expect("job document")
}

fn run(spec: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, spec).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    result
}

fn refusals(spec: &JobSpec) -> [QError; 3] {
    let ran = match workflow::execute(&Ctx::new(), spec) {
        Err(error) => error,
        Ok(result) => result.error.expect("the job was refused"),
    };
    [
        ran,
        workflow::plan(spec, u64::MAX).expect_err("plan"),
        workflow::settings::canonical_spec(spec).expect_err("canonical"),
    ]
}

fn id(spec: &JobSpec) -> String {
    workflow::plan(spec, u64::MAX).expect("plan").run_id
}

fn canonical(spec: &JobSpec) -> serde_json::Value {
    serde_json::to_value(workflow::settings::canonical_spec(spec).expect("canonical"))
        .expect("json")
}

/// The job's low level, converged here: the resolver's SCF settings with
/// the integrals kept, on the same molecule, basis and engine.
struct Low {
    scf: qemicore_scf::rhf::RhfResult,
    core: qemicore_tensor::dense::Matrix<f64>,
    overlap: qemicore_tensor::dense::Matrix<f64>,
    eri: Vec<f64>,
    function_atoms: Vec<usize>,
    atoms: usize,
}

impl Low {
    fn new(ctx: &Ctx, spec: &JobSpec, basis: &str) -> Self {
        let resolved = workflow::resolve(spec).expect("resolve");
        let mol = qemicore_mol::io::parse(
            &spec.mol.geom,
            qemicore_mol::io::Format::classify(&spec.mol.geom).expect("format"),
            0,
            1,
        )
        .expect("molecule");
        let basis = qemicore_basis::BasisSet::build(basis, &mol).expect("basis");
        let engine = MdEngine::new();
        let settings = qemicore_scf::ScfSettings {
            keep_integrals: true,
            ..resolved.scf
        };
        let mut scf =
            qemicore_scf::rhf::run_with(ctx, &mol, &basis, &engine, settings, None).expect("scf");
        let eri = scf.eri.take().expect("kept integrals").into_vec();
        let one = |operator| {
            engine
                .one_electron(
                    ctx,
                    &mol,
                    &basis,
                    operator,
                    qemicore_ints::Derivative::Value,
                )
                .expect("one-electron")
        };
        let kinetic = one(qemicore_ints::OneElectronOperator::Kinetic);
        let nuclear = one(qemicore_ints::OneElectronOperator::NuclearAttraction);
        Self {
            core: kinetic.axpy(1.0, &nuclear).expect("core"),
            overlap: one(qemicore_ints::OneElectronOperator::Overlap),
            eri,
            function_atoms: fragment::function_atoms(&basis),
            atoms: mol.len(),
            scf,
        }
    }

    fn reference(&self) -> Reference<'_> {
        Reference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            eri: &self.eri,
            coefficients: &self.scf.coefficients,
            alpha: self.scf.n_occupied,
            beta: self.scf.n_occupied,
            function_atoms: &self.function_atoms,
            atoms: self.atoms,
            nuclear_repulsion: self.scf.energy_nuclear,
        }
    }
}

/// **A job with `virtual_shells` is `run_concentric`, to the bit**, with
/// what was retained on the result; one shell truncates, enough shells
/// return the whole virtual space.
#[test]
fn a_concentric_job_is_the_library_call_and_converges_to_the_full_space() {
    let ctx = Ctx::new();
    let full_job = job(
        H2_PAIR,
        "6-31G",
        "",
        r#"{"scheme":"projection","atoms":[1,2],"solver":"ccsd(t)"}"#,
    );
    let full = run(&full_job);
    assert!(
        full.fragmentation
            .as_ref()
            .and_then(|block| block.projection.as_ref())
            .expect("projection")
            .virtual_truncation
            .is_none(),
        "a job without the member gains no key"
    );
    let low = Low::new(&ctx, &full_job, "6-31G");
    let settings = ProjectionSettings {
        high_level: HighLevel::Wavefunction(Solver::CcsdT),
        ..ProjectionSettings::default()
    };
    let mut errors = Vec::new();
    for (shells, threshold) in [(1_usize, None), (2, None), (2, Some(1e-6)), (6, None)] {
        let member = threshold.map_or_else(String::new, |value: f64| {
            format!(r#","virtual_shell_threshold":{value:e}"#)
        });
        let spec = job(
            H2_PAIR,
            "6-31G",
            "",
            &format!(
                r#"{{"scheme":"projection","atoms":[1,2],"solver":"ccsd(t)","virtual_shells":{shells}{member}}}"#
            ),
        );
        let result = run(&spec);
        assert_eq!(result.plan.level, "projection[CCSD(T)-in-HF]/6-31G");
        let direct = projection::run_concentric(
            &ctx,
            &low.reference(),
            None,
            &[0, 1],
            settings,
            ConcentricSettings {
                shells,
                threshold: threshold.unwrap_or(1e-10),
            },
        )
        .expect("the method");
        assert_eq!(
            result.energy.total.to_bits(),
            direct.energy_total.to_bits(),
            "{shells} shells"
        );
        let block = result.fragmentation.as_ref().expect("block");
        let projection = block.projection.as_ref().expect("projection");
        assert_eq!(
            projection.correlation_energy.to_bits(),
            direct.correlation_energy.to_bits()
        );
        let kept = projection.virtual_truncation.as_ref().expect("the record");
        let library = direct.virtual_truncation.as_ref().expect("the record");
        assert_eq!(kept.shells_requested, shells);
        assert_eq!(kept.shell_sizes, library.shell_sizes);
        assert_eq!(
            (kept.retained, kept.total),
            (library.retained, library.total)
        );
        assert_eq!(kept.threshold, threshold.unwrap_or(1e-10));
        assert_eq!(kept.complete, library.is_complete());
        assert_eq!(kept.retained, kept.shell_sizes.iter().sum::<usize>());
        assert_eq!(
            kept.environment_orbitals_removed,
            library.environment_orbitals_removed
        );
        // The written-back document: the shells and the threshold that ran.
        let document = canonical(&spec);
        assert_eq!(document["fragmentation"]["virtual_shells"], shells);
        assert_eq!(
            document["fragmentation"]["virtual_shell_threshold"],
            threshold.unwrap_or(1e-10)
        );
        let error = result.energy.total - full.energy.total;
        println!(
            "H2 of two, CCSD(T)/6-31G, {shells} shell(s): shells {:?}, {} of {} virtuals, \
             E - E(full) = {error:+.3e} Eh",
            kept.shell_sizes, kept.retained, kept.total
        );
        if threshold.is_none() {
            errors.push((kept.retained, kept.total, kept.complete, error.abs()));
        }
        let report = qemicore_common::report::markdown::render(&result).expect("report");
        assert!(report.contains("Concentric localisation"), "{report}");
    }
    // One shell keeps part of the virtual space and costs energy; six
    // shells keep all of it, and what is left is the level-shifted
    // orbitals' contribution alone, of order 1/μ.
    let (one, all) = (errors[0], errors[2]);
    assert!(one.0 < one.1 && !one.2, "{one:?}");
    assert!(one.3 > 1e-7, "{one:?}");
    assert!(all.2 && all.0 == all.1, "{all:?}");
    assert!(all.3 < 1e-5, "{all:?}");
    assert!(errors[1].3 <= one.3 + 1e-12, "{errors:?}");
    // The default threshold spelled out is the same job; another number of
    // shells is another job, and so is the untruncated one.
    let spelled = |members: &str| {
        job(
            H2_PAIR,
            "6-31G",
            "",
            &format!(r#"{{"scheme":"projection","atoms":[1,2],"solver":"ccsd(t)"{members}}}"#),
        )
    };
    assert_eq!(
        id(&spelled(r#","virtual_shells":2"#)),
        id(&spelled(
            r#","virtual_shells":2,"virtual_shell_threshold":1e-10"#
        ))
    );
    assert_ne!(
        id(&spelled(r#","virtual_shells":2"#)),
        id(&spelled(r#","virtual_shells":1"#))
    );
    assert_ne!(id(&spelled(r#","virtual_shells":2"#)), id(&full_job));
}

/// **A job with the threshold is `sie::run_with`, to the bit**, for each
/// solver, with every cluster on the result.
#[test]
fn a_systematically_improvable_job_is_the_library_call() {
    let ctx = Ctx::new();
    for (solver_name, solver, threshold) in [
        ("ccsd", Solver::Ccsd, 1e-2),
        ("mp2", Solver::Mp2, 2e-2),
        ("ccsd(t)", Solver::CcsdT, 5e-3),
    ] {
        let spec = job(
            H6,
            "6-31G",
            "",
            &format!(
                r#"{{"scheme":"dmet","fragments":[[1,2],[3,4],[5,6]],"solver":"{solver_name}","bath_natural_orbital_threshold":{threshold:e}}}"#
            ),
        );
        let result = run(&spec);
        assert_eq!(
            result.plan.level,
            format!("SIE[{}-in-HF]/6-31G", solver.name())
        );
        let low = Low::new(&ctx, &spec, "6-31G");
        let direct = sie::run_with(
            &ctx,
            &low.reference(),
            &[vec![0, 1], vec![2, 3], vec![4, 5]],
            LocalOrbitals::Lowdin,
            SieSettings {
                solver,
                bno_threshold: threshold,
                ..SieSettings::default()
            },
        )
        .expect("the method");
        assert_eq!(
            result.energy.total.to_bits(),
            direct.energy_total.to_bits(),
            "{solver_name}"
        );
        assert_eq!(result.energy.scf.to_bits(), low.scf.energy_total.to_bits());
        let block = result.fragmentation.as_ref().expect("block");
        assert_eq!(block.scheme, "dmet");
        assert!(block.dmet.is_none() && block.projection.is_none());
        let record = block.sie.as_ref().expect("the embedding's record");
        assert_eq!(record.bath_natural_orbital_threshold, threshold);
        assert_eq!(
            record.correlation_energy.to_bits(),
            direct.correlation_energy.to_bits()
        );
        assert_eq!(
            record.triples_energy.map(f64::to_bits),
            direct.triples_energy.map(f64::to_bits)
        );
        assert_eq!(record.triples_energy.is_some(), solver == Solver::CcsdT);
        assert_eq!(record.local_orbitals, "lowdin");
        assert_eq!(record.fragments.len(), 3);
        assert_eq!(record.fragments[1].atoms, vec![3, 4]);
        for (got, want) in record.fragments.iter().zip(&direct.fragments) {
            assert_eq!(
                got.correlation_energy.to_bits(),
                want.correlation_energy.to_bits()
            );
            assert_eq!(got.dmet_bath_orbitals, want.dmet_bath_orbitals);
            assert_eq!(
                (
                    got.occupied_bath_natural_orbitals,
                    got.virtual_bath_natural_orbitals
                ),
                (
                    want.occupied_bath_natural_orbitals,
                    want.virtual_bath_natural_orbitals
                )
            );
            assert_eq!(
                (got.cluster_occupied, got.cluster_virtual),
                (want.cluster_occupied, want.cluster_virtual)
            );
            assert_eq!(got.discarded_virtual, want.discarded_virtual);
        }
        println!(
            "SIE H6/6-31G {solver_name} at {threshold:e}: clusters (occ, virt) {:?}, frozen/discarded {:?}",
            record
                .fragments
                .iter()
                .map(|f| (f.cluster_occupied, f.cluster_virtual))
                .collect::<Vec<_>>(),
            record
                .fragments
                .iter()
                .map(|f| (f.frozen_occupied, f.discarded_virtual))
                .collect::<Vec<_>>()
        );
        assert!(!record.complete, "the threshold truncates this bath");
        // What the scheme does not establish is on the result, and its
        // error is named as omitted and warned, not estimated.
        for needle in [
            "not verified against the published SIE+CCSD(T)",
            "no independent SIE reference",
            "not monotone in the threshold",
            "tiny molecules",
        ] {
            assert!(record.statement.contains(needle), "{needle}");
        }
        assert!(
            result
                .unc
                .terms
                .iter()
                .all(|term| term.kind != TermKind::Embedding)
        );
        assert!(
            result
                .warnings
                .iter()
                .any(|warning| warning.code == "EMBEDDING_ERROR_UNESTIMATED")
        );
        let document = canonical(&spec);
        assert_eq!(
            document["fragmentation"]["bath_natural_orbital_threshold"],
            threshold
        );
        assert_eq!(document["fragmentation"]["solver"], solver_name);
        let report = qemicore_common::report::markdown::render(&result).expect("report");
        assert!(report.contains("Systematically improvable embedding"));
        assert!(report.contains("Not established"), "{report}");
        println!(
            "SIE H6/6-31G {solver_name} at {threshold:e}: E_corr {:.10} Eh, clusters {:?}",
            record.correlation_energy,
            record
                .fragments
                .iter()
                .map(|f| (f.cluster_occupied, f.cluster_virtual))
                .collect::<Vec<_>>()
        );
    }
    // The solver defaults to ccsd, and is written back.
    let bare = job(
        H6,
        "6-31G",
        "",
        r#"{"scheme":"dmet","fragments":[[1,2],[3,4],[5,6]],"bath_natural_orbital_threshold":1e-4}"#,
    );
    assert_eq!(canonical(&bare)["fragmentation"]["solver"], "ccsd");
    assert_eq!(
        id(&bare),
        id(&job(
            H6,
            "6-31G",
            "",
            r#"{"scheme":"dmet","fragments":[[1,2],[3,4],[5,6]],"solver":"ccsd","bath_natural_orbital_threshold":1e-4}"#,
        ))
    );
}

/// **At threshold zero the job is the solver on the whole molecule**: the
/// ordinary CCSD(T) job's energy, with a zero embedding term in the budget;
/// and the energy approaches it as the threshold falls.
#[test]
fn threshold_zero_is_the_ordinary_coupled_cluster_job() {
    let plain = run(&JobSpec::from_json(&format!(
        r#"{{"mol":{{"geom":{geom}}},"method":{{"method":"CCSD(T)","basis":"6-31G"}}}}"#,
        geom = serde_json::to_string(H4).expect("geometry"),
    ))
    .expect("job"));
    let at = |threshold: &str| {
        run(&job(
            H4,
            "6-31G",
            "",
            &format!(
                r#"{{"scheme":"dmet","fragments":[[1,2],[3,4]],"solver":"ccsd(t)","bath_natural_orbital_threshold":{threshold}}}"#
            ),
        ))
    };
    let whole = at("0");
    let record = whole
        .fragmentation
        .as_ref()
        .and_then(|block| block.sie.as_ref())
        .expect("record");
    assert!(record.complete);
    assert!(
        record
            .fragments
            .iter()
            .all(|f| f.frozen_occupied == 0 && f.discarded_virtual == 0)
    );
    let difference = whole.energy.total - plain.energy.total;
    println!("SIE at 0 against the CCSD(T) job: {difference:+.3e} Eh");
    assert!(difference.abs() < 1e-8, "{difference:e}");
    let term = whole
        .unc
        .terms
        .iter()
        .find(|term| term.kind == TermKind::Embedding)
        .expect("the zero term");
    assert_eq!(term.magnitude(), 0.0);
    assert!(
        whole
            .warnings
            .iter()
            .all(|warning| warning.code != "EMBEDDING_ERROR_UNESTIMATED")
    );
    // −0 is zero: one job.
    let spelled = |threshold: &str| {
        job(
            H4,
            "6-31G",
            "",
            &format!(
                r#"{{"scheme":"dmet","fragments":[[1,2],[3,4]],"solver":"ccsd(t)","bath_natural_orbital_threshold":{threshold}}}"#
            ),
        )
    };
    assert_eq!(id(&spelled("0")), id(&spelled("-0.0")));
    // A coarse threshold is further from the whole molecule than a fine one
    // here (the error is not monotone in general; this pair is ordered).
    let coarse = (at("1e-2").energy.total - plain.energy.total).abs();
    let fine = (at("1e-6").energy.total - plain.energy.total).abs();
    println!("SIE error: 1e-2 {coarse:.3e}, 1e-6 {fine:.3e} Eh");
    assert!(fine < coarse, "{fine:e} against {coarse:e}");
}

/// **Everything the two options do not combine with is refused by name**,
/// from the run, the plan and the canonical document.
#[test]
fn what_the_options_do_not_combine_with_is_refused_by_name() {
    const SIE: &str = r#""bath_natural_orbital_threshold":1e-4"#;
    // The systematically improvable embedding: unsupported combinations.
    for (extra, block, needle) in [
        (
            "",
            format!(
                r#"{{"scheme":"dmet","fragments":[[1,2],[3,4]],{SIE},"self_consistent":true}}"#
            ),
            "self-consistent DMET",
        ),
        (
            "",
            format!(
                r#"{{"scheme":"dmet","fragments":[[1,2],[3,4]],{SIE},"bath_truncation":1e-3}}"#
            ),
            "bath truncation",
        ),
        (
            "",
            format!(
                r#"{{"scheme":"dmet","fragments":[[1,2],[3,4]],{SIE},"local_orbitals":"iao"}}"#
            ),
            "local_orbitals",
        ),
        (
            "",
            format!(
                r#"{{"scheme":"dmet","fragments":[[1,2],[3,4]],{SIE},"local_orbitals":"meta_lowdin"}}"#
            ),
            "local_orbitals",
        ),
        (
            "",
            format!(r#"{{"scheme":"dmet","fragments":[[1,2],[3,4]],{SIE},"solver":"casci"}}"#),
            "the casci solver",
        ),
        (
            "",
            format!(r#"{{"scheme":"dmet","fragments":[[1,2],[3,4]],{SIE},"solver":"mean-field"}}"#),
            "the mean-field solver",
        ),
        (
            "",
            format!(r#"{{"scheme":"projection","atoms":[1,2],{SIE}}}"#),
            "projection embedding",
        ),
        (
            r#","task":{"prop":"resource"}"#,
            format!(r#"{{"scheme":"dmet","atoms":[1,2],{SIE}}}"#),
            "a resource estimate",
        ),
    ] {
        for error in refusals(&job(H4, "STO-3G", extra, &block)) {
            let text = error.to_string();
            assert_eq!(error.code(), "UNSUPPORTED", "{needle}: {text}");
            assert!(
                text.contains("bath_natural_orbital_threshold"),
                "{needle}: {text}"
            );
            assert!(
                text.to_lowercase().contains(&needle.to_lowercase()),
                "{needle}: {text}"
            );
        }
    }
    // An open shell: unrestricted DMET takes no bath natural orbitals.
    let open = JobSpec::from_json(&format!(
        r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.9\nH 0 0 1.8","mult":2}},"method":{{"method":"UHF","basis":"STO-3G"}},"fragmentation":{{"scheme":"dmet","fragments":[[1],[2,3]],{SIE}}}}}"#
    ))
    .expect("job");
    for error in refusals(&open) {
        let text = error.to_string();
        assert_eq!(error.code(), "UNSUPPORTED", "{text}");
        assert!(
            text.contains("bath_natural_orbital_threshold") && text.contains("open shell"),
            "{text}"
        );
    }
    // Values out of range, by field.
    for (block, field) in [
        (
            r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"bath_natural_orbital_threshold":1.5}"#,
            "bath_natural_orbital_threshold",
        ),
        (
            r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"bath_natural_orbital_threshold":-1e-3}"#,
            "bath_natural_orbital_threshold",
        ),
        (
            r#"{"scheme":"projection","atoms":[1,2],"virtual_shells":0}"#,
            "virtual_shells",
        ),
        (
            r#"{"scheme":"projection","atoms":[1,2],"virtual_shells":2,"virtual_shell_threshold":0.1}"#,
            "virtual_shell_threshold",
        ),
        (
            r#"{"scheme":"projection","atoms":[1,2],"virtual_shells":2,"virtual_shell_threshold":0}"#,
            "virtual_shell_threshold",
        ),
        (
            r#"{"scheme":"projection","atoms":[1,2],"virtual_shell_threshold":1e-8}"#,
            "virtual_shell_threshold",
        ),
        (
            r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"virtual_shells":2}"#,
            "virtual_shells",
        ),
        (
            r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"virtual_shell_threshold":1e-8}"#,
            "virtual_shell_threshold",
        ),
    ] {
        for error in refusals(&job(H4, "STO-3G", "", block)) {
            assert_eq!(error.code(), "INVALID_INPUT", "{block}: {error}");
            assert!(error.to_string().contains(field), "{block}: {error}");
        }
    }
    // Concentric virtuals on a resource estimate, and under a mean-field
    // high level.
    for error in refusals(&job(
        H4,
        "STO-3G",
        r#","task":{"prop":"resource"}"#,
        r#"{"scheme":"projection","atoms":[1,2],"virtual_shells":2}"#,
    )) {
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(error.to_string().contains("virtual_shells"), "{error}");
        assert!(error.to_string().contains("resource estimate"), "{error}");
    }
    for error in refusals(&job(
        H4,
        "STO-3G",
        "",
        r#"{"scheme":"projection","atoms":[1,2],"solver":"mean-field","virtual_shells":2}"#,
    )) {
        let text = error.to_string();
        assert_eq!(error.code(), "UNSUPPORTED", "{text}");
        assert!(
            text.contains("virtual_shells") && text.contains("mean-field"),
            "{text}"
        );
    }
    // One-shot DMET without the threshold still takes neither perturbative
    // solver: the refusal the member lifts is lifted only by the member.
    for solver in ["mp2", "ccsd(t)"] {
        let spec = job(
            H4,
            "STO-3G",
            "",
            &format!(r#"{{"scheme":"dmet","fragments":[[1,2],[3,4]],"solver":"{solver}"}}"#),
        );
        for error in refusals(&spec) {
            assert_eq!(error.code(), "UNSUPPORTED", "{solver}: {error}");
            assert!(
                error.to_string().to_lowercase().contains(solver),
                "{solver}: {error}"
            );
        }
    }
}

/// **No run id recorded before the members existed moves**, a job without
/// them gains no key, and the plan and the capabilities state the options.
#[test]
fn existing_run_ids_are_unchanged_and_the_options_are_stated() {
    const GEOM: &str = "H 0 0 0\nH 0 0 0.74\nH 0 0 2.0\nH 0 0 2.74";
    let fragmentation = |functional: &str, extra: &str, block: &str| {
        JobSpec::from_json(&format!(
            r#"{{"mol":{{"geom":{geom}}},"method":{{"method":"RHF","basis":"STO-3G"{functional}}}{extra},"fragmentation":{block}}}"#,
            geom = serde_json::to_string(GEOM).expect("geometry"),
        ))
        .expect("job")
    };
    // Recorded with the build that preceded the two options.
    for (functional, extra, block, recorded) in [
        (
            "",
            "",
            r#"{"scheme":"dmet","fragments":[[1,2],[3,4]]}"#,
            "6853df38",
        ),
        (
            "",
            "",
            r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"solver":"ccsd"}"#,
            "cfcfc2d8",
        ),
        (
            "",
            "",
            r#"{"scheme":"projection","atoms":[1,2]}"#,
            "b85cd09f",
        ),
        (
            "",
            "",
            r#"{"scheme":"projection","atoms":[1,2],"solver":"mp2"}"#,
            "d41e0a9e",
        ),
        (
            r#","functional":"PBE""#,
            "",
            r#"{"scheme":"projection","atoms":[1,2]}"#,
            "ac45e391",
        ),
        (
            "",
            r#","task":{"prop":"resource"}"#,
            r#"{"scheme":"dmet","atoms":[1,2]}"#,
            "5181aa85",
        ),
    ] {
        let spec = fragmentation(functional, extra, block);
        assert_eq!(id(&spec), recorded, "{block}");
        let document = canonical(&spec);
        for absent in [
            "virtual_shells",
            "virtual_shell_threshold",
            "bath_natural_orbital_threshold",
        ] {
            assert!(
                document["fragmentation"].get(absent).is_none(),
                "{block}: {absent}"
            );
        }
    }
    // The plan: the level, and memory that counts the option's workspace.
    let truncated = job(
        H2_PAIR,
        "6-31G",
        "",
        r#"{"scheme":"projection","atoms":[1,2],"virtual_shells":2}"#,
    );
    let untruncated = job(
        H2_PAIR,
        "6-31G",
        "",
        r#"{"scheme":"projection","atoms":[1,2]}"#,
    );
    let (with, without) = (
        workflow::plan(&truncated, u64::MAX).expect("plan"),
        workflow::plan(&untruncated, u64::MAX).expect("plan"),
    );
    assert_eq!(
        with.memory.required_bytes - without.memory.required_bytes,
        projection::concentric_workspace_bytes(8).expect("bytes")
    );
    assert!(with.plan.rationale.contains("concentric virtual shells"));
    let improvable = job(
        H4,
        "6-31G",
        "",
        r#"{"scheme":"dmet","fragments":[[1,2],[3,4]],"bath_natural_orbital_threshold":1e-4}"#,
    );
    let plan = workflow::plan(&improvable, u64::MAX).expect("plan");
    assert_eq!(plan.plan.level, "SIE[CCSD-in-HF]/6-31G");
    assert!(plan.memory.required_bytes >= sie::workspace_bytes(8, 2, 6).expect("bytes"));

    let document = workflow::capabilities_document().expect("capabilities");
    let block = &document["fragmentation"];
    assert_eq!(block["virtual_shells"]["threshold"]["default"], 1e-10);
    assert_eq!(
        block["systematically_improvable"]["solvers"],
        serde_json::json!(["mp2", "ccsd", "ccsd(t)"])
    );
    let statement = block["systematically_improvable"]["statement"]
        .as_str()
        .expect("statement");
    assert!(statement.contains("not monotone in the threshold"));
    let measured = block["measured"].as_str().expect("measured");
    assert!(measured.contains("2.2e-4") && measured.contains("6.9e-2"));
}

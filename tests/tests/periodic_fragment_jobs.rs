//! `cell.gaussian.fragment_correction`: a fragment coupled-cluster
//! correction of a periodic MP2 energy, through a job.
//!
//! The bridge is validated where it lives
//! (`qemicore_embed::periodic_sie`, `crates/qemicore-embed/tests/periodic_sie.rs`).
//! What is held here is the wiring, on the library test's own cell — one
//! H₂ molecule in 6-31G on a 1×1×2 mesh:
//!
//! - **The library, to the bit.** A job is `periodic_sie::fold`, `run` and
//!   `composite` on the state the job converged, with the job's resolved
//!   controls; `energy.total` is the composite, and every term is in the
//!   block.
//! - **The defining limit.** With the full bath the fragment's MP2 energy
//!   is the k-point MP2 energy per cell — twice it over the supercell — and
//!   its CCSD(T) energy is the molecular coupled-cluster code's on the
//!   supercell Hamiltonian, as the library's own test holds it.
//! - **Identity.** Run ids recorded before the member existed are unchanged
//!   and a job without it gains no key.
//! - **Refusals**, by member, from the run, the plan and the canonical
//!   document.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare method output to the bit and keep one scenario per function"
)]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::cell::GaussianBlochFragmentCorrection;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::CalcResult;
use qemicore::workflow;
use qemicore_corr::cc::{self, CcsdSettings, ccsd, triples};
use qemicore_embed::Solver;
use qemicore_embed::periodic_sie::{self, Composite, Correction, Folded};
use qemicore_gbloch::{Cell, KPoints, Settings, fitting, mp2, overlap, rhf};
use qemicore_pbc::kpoints::{Centering, MeshSpec};
use qemicore_pbc::poscar;
use serde_json::{Value, json};

const SCALE: &str = "0.529177210903";
const JKFIT: &str = "def2-universal-JKFIT";
const FIELD: &str = "cell.gaussian.fragment_correction";

/// One tilted, off-centre H₂ molecule in an orthorhombic cell of 7 × 7 ×
/// 4.9 bohr: the chain of the library's own test.
fn chain() -> String {
    format!(
        "H2 chain\n{SCALE}\n7 0 0\n0 7 0\n0 0 4.9\nH\n2\nDirect\n\
         0.042857142857142858 0.028571428571428571 0.020408163265306121\n\
         0.071428571428571425 0.049999999999999996 0.306122448979591844\n"
    )
}

/// The triclinic H₂ + He cell of `gaussian_cell_jobs.rs`.
fn skew() -> String {
    format!(
        "H2 He\n{SCALE}\n4.5 0 0\n0.5 5.0 0\n0 0.7 5.5\nH He\n2 1\nDirect\n\
         0.062505050505051 0.037454545454545 0.018181818181818\n\
         0.270585858585859 0.164727272727273 0.109090909090909\n\
         0.584888888888889 0.536000000000000 0.600000000000000\n"
    )
}

/// The lattice sums cut loosely, as the library's test cuts them: the fold
/// and its supercell keep the same terms whatever the cuts are.
fn loose() -> Value {
    json!({
        "pair_threshold": 1e-6,
        "short_range_threshold": 1e-6,
        "reciprocal_threshold": 1e-8,
        "convergence": 1e-10
    })
}

fn settings() -> Settings {
    Settings {
        pair_threshold: 1e-6,
        short_range_threshold: 1e-6,
        reciprocal_threshold: 1e-8,
        convergence: 1e-10,
        ..Settings::default()
    }
}

/// A job on the chain in 6-31G on 1×1×2 with `extra` merged into
/// `cell.gaussian`.
fn document(method: &str, extra: &Value) -> Value {
    let mut block = loose();
    block["kmesh"] = json!([1, 1, 2]);
    if let Value::Object(more) = extra {
        for (key, value) in more {
            block[key] = value.clone();
        }
    }
    json!({
        "mol": {"geom": chain(), "format": "poscar"},
        "method": {"method": method, "basis": "6-31G"},
        "cell": {"periodic": [true, true, true], "gaussian": block}
    })
}

fn corrected(block: &Value) -> Value {
    document("GTO-MP2", &json!({ "fragment_correction": block }))
}

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

fn run(document: &Value) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, &spec(document)).expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    result
}

fn run_id(document: &Value) -> String {
    workflow::plan(&spec(document), u64::MAX)
        .expect("plan")
        .run_id
}

fn canonical(document: &Value) -> Value {
    serde_json::to_value(workflow::settings::canonical_spec(&spec(document)).expect("canonical"))
        .expect("json")
}

/// The run, the plan and the canonical document refuse `document` in the
/// same words.
fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ran = match workflow::execute(&Ctx::new(), &spec) {
        Err(error) => error,
        Ok(result) => result.error.expect("the job was refused"),
    };
    let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    let canonical = workflow::settings::canonical_spec(&spec).expect_err("no canonical document");
    assert_eq!(ran.to_string(), planned.to_string());
    assert_eq!(ran.to_string(), canonical.to_string());
    ran
}

fn block(result: &CalcResult) -> &GaussianBlochFragmentCorrection {
    result
        .gaussian_bloch
        .as_ref()
        .and_then(|found| found.fragment_correction.as_ref())
        .expect("the fragment correction")
}

/// The library calls a corrected job stands for, on the chain.
struct Library {
    folded: Folded,
    mp2_per_cell: f64,
}

impl Library {
    fn new() -> Self {
        let ctx = Ctx::new();
        let crystal = poscar::parse(&ctx, &chain(), [true; 3]).expect("a crystal");
        let cell = Cell::new(&ctx, &crystal, 0, "6-31G", JKFIT).expect("cell");
        let kpoints = KPoints::new(
            &ctx,
            &cell,
            MeshSpec {
                divisions: [1, 1, 2],
                centering: Centering::Gamma,
                half_shift: [false; 3],
            },
        )
        .expect("mesh");
        let settings = settings();
        let one = overlap::run(&ctx, &cell, &kpoints, &settings).expect("overlap");
        let fitted = fitting::run(&ctx, &cell, &kpoints, &one, &settings).expect("fit");
        let state = rhf::solve(&ctx, &cell, &kpoints, &one, &fitted, &settings).expect("RHF");
        let second_order = mp2::run(&ctx, &kpoints, &fitted, &state).expect("MP2");
        let folded =
            periodic_sie::fold(&ctx, &cell, &kpoints, &one, &fitted, &state).expect("fold");
        Self {
            folded,
            mp2_per_cell: second_order.energy_correlation,
        }
    }

    fn correct(
        &self,
        fragments: &[Vec<usize>],
        solver: Solver,
        bno_threshold: f64,
    ) -> (Correction, Composite) {
        let correction = periodic_sie::run(
            &Ctx::new(),
            &self.folded.supercell(),
            fragments,
            periodic_sie::Settings {
                solver,
                bno_threshold,
                ..periodic_sie::Settings::default()
            },
        )
        .expect("correction");
        let composite = periodic_sie::composite(
            self.folded.energy_per_cell,
            self.mp2_per_cell,
            &correction,
            1,
        )
        .expect("composite");
        (correction, composite)
    }
}

/// **A job is the library call, to the bit**: the fold of the state the
/// job converged, both levels in the same clusters at the job's thresholds,
/// and the composite over the one cell the fragment holds.
#[test]
fn a_corrected_job_is_the_library_call_to_the_bit() {
    let library = Library::new();
    let asked = corrected(&json!({"fragments": [[1, 2]]}));
    let result = run(&asked);
    let defaults = periodic_sie::Settings::default();
    let (correction, composite) =
        library.correct(&[vec![0, 1]], Solver::CcsdT, defaults.bno_threshold);

    // `energy` is the composite; the periodic MP2 block is what it was.
    assert_eq!(
        result.energy.total.to_bits(),
        composite.energy_total.to_bits()
    );
    assert_eq!(
        result.energy.correlation.expect("correlation").to_bits(),
        composite.correlation_energy.to_bits()
    );
    assert_eq!(
        result.energy.scf.to_bits(),
        composite.reference_energy.to_bits()
    );
    let periodic = result.gaussian_bloch.as_ref().expect("the block");
    assert_eq!(
        periodic.mp2.as_ref().expect("MP2").correlation_ha.to_bits(),
        library.mp2_per_cell.to_bits()
    );
    let plain = run(&document("GTO-MP2", &json!({})));
    assert_eq!(
        plain.energy.correlation.expect("MP2").to_bits(),
        library.mp2_per_cell.to_bits()
    );
    assert_eq!(plain.energy.scf.to_bits(), result.energy.scf.to_bits());
    assert!(
        !serde_json::to_string(&plain)
            .expect("json")
            .contains("fragment_correction")
    );

    // Every term of the composite, per primitive cell.
    let found = block(&result);
    for (ours, theirs) in [
        (found.reference_ha, composite.reference_energy),
        (found.periodic_mp2_ha, composite.periodic_mp2),
        (found.fragment_high_ha, composite.fragment_high),
        (found.fragment_mp2_ha, composite.fragment_mp2),
        (found.correction_ha, composite.correction),
        (found.correlation_ha, composite.correlation_energy),
        (found.total_ha, composite.energy_total),
        (
            found.fragment_triples_ha.expect("(T)"),
            correction.triples.expect("(T)"),
        ),
        (found.fock_defect_ha, correction.fock_defect),
        (found.gap_ha, correction.gap),
        (found.madelung_ha, correction.madelung),
    ] {
        assert_eq!(ours.to_bits(), theirs.to_bits(), "{ours} against {theirs}");
    }
    assert_eq!(found.solver, "ccsd(t)");
    assert_eq!(found.bath_threshold, defaults.bath_threshold);
    assert_eq!(found.bno_threshold, defaults.bno_threshold);
    assert_eq!(found.supercell_cells, 2);
    assert_eq!(found.supercell_functions, 8);
    assert_eq!(found.full_bath, correction.full_bath);
    assert_eq!(found.madelung_ha, periodic.madelung_ha);
    assert!(found.fock_defect_ha < periodic_sie::FOCK_TOLERANCE);
    assert_eq!(found.fragments.len(), 1);
    let (cluster, theirs) = (&found.fragments[0], &correction.fragments[0]);
    assert_eq!(cluster.atoms, vec![1, 2]);
    assert_eq!(cluster.orbitals, theirs.high.orbitals);
    assert_eq!(cluster.cluster_occupied, theirs.high.cluster_occupied);
    assert_eq!(cluster.cluster_virtual, theirs.high.cluster_virtual);
    assert_eq!(cluster.frozen_occupied, theirs.high.frozen_occupied);
    assert_eq!(cluster.discarded_virtual, theirs.high.discarded_virtual);
    assert_eq!(
        cluster.high_ha.to_bits(),
        theirs.high.correlation_energy.to_bits()
    );
    assert_eq!(
        cluster.mp2_ha.to_bits(),
        theirs.mp2.correlation_energy.to_bits()
    );
    assert_eq!(cluster.correction_ha.to_bits(), theirs.correction.to_bits());
    for limit in [
        "Toy scale",
        "no finite-size correction",
        "Loewdin",
        "no external reference",
    ] {
        assert!(
            found.statement.contains(limit),
            "{limit}: {}",
            found.statement
        );
    }
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|omitted| omitted.starts_with("fragment correction")),
        "{:?}",
        result.unc.omitted
    );
    assert_eq!(
        result.plan.level,
        "MP2+ΔCCSD(T)(fragment)/6-31G/GTO-PBC(1×1×2)"
    );
    println!(
        "H2 6-31G 1x1x2, bno 1e-6: HF {:.10}, k-MP2 {:.10}, fragment CCSD(T) {:.10}, fragment \
         MP2 {:.10}, correction {:+.3e}, total {:.10} Eh per cell",
        found.reference_ha,
        found.periodic_mp2_ha,
        found.fragment_high_ha,
        found.fragment_mp2_ha,
        found.correction_ha,
        found.total_ha
    );

    // CCSD as the high level: the library call again, and no (T).
    let singles_doubles = run(&corrected(
        &json!({"fragments": [[1, 2]], "solver": "ccsd"}),
    ));
    let (_, composite) = library.correct(&[vec![0, 1]], Solver::Ccsd, defaults.bno_threshold);
    assert_eq!(
        singles_doubles.energy.total.to_bits(),
        composite.energy_total.to_bits()
    );
    assert_eq!(block(&singles_doubles).solver, "ccsd");
    assert!(block(&singles_doubles).fragment_triples_ha.is_none());

    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(
        report.contains("Fragment correction (`ccsd(t)`"),
        "{report}"
    );
    assert!(
        report.contains("periodic MP2 correlation (k-mesh)"),
        "{report}"
    );
}

/// **The defining limit, through the job.** With the full bath the cell's
/// atoms carry the k-point MP2 energy per cell — over the supercell, twice
/// it — and one cell's share of the supercell's CCSD(T) energy from the
/// molecular coupled-cluster code on the bridge's Hamiltonian; the
/// composite is then CCSD(T) per cell, and two one-atom fragments carry
/// what one two-atom fragment does.
#[test]
fn the_full_bath_is_twice_the_k_point_mp2_and_the_supercell_coupled_cluster() {
    let library = Library::new();
    let result = run(&corrected(
        &json!({"fragments": [[1, 2]], "bno_threshold": 0.0}),
    ));
    let found = block(&result);
    assert!(found.full_bath);
    assert_eq!(found.fragments[0].frozen_occupied, 0);
    assert_eq!(found.fragments[0].discarded_virtual, 0);
    let cells = found.supercell_cells as f64;
    assert_eq!(cells, 2.0);

    // The supercell's CCSD(T) by the molecular code, as the library's own
    // test computes it.
    let ctx = Ctx::new();
    let supercell = library.folded.supercell();
    let form = periodic_sie::molecular_form(&ctx, &supercell).expect("molecular form");
    let reference = cc::Reference {
        core_hamiltonian: &form.core_hamiltonian,
        overlap: supercell.overlap,
        eri: &form.eri,
        coefficients: &form.coefficients,
        alpha: form.occupied,
        beta: form.occupied,
    };
    let singles_doubles = ccsd::run(
        &ctx,
        &reference,
        CcsdSettings {
            energy_tolerance: 1e-11,
            residual_tolerance: 1e-9,
            ..CcsdSettings::default()
        },
    )
    .expect("ccsd");
    let perturbative = triples::run(&ctx, &reference, &singles_doubles).expect("(T)");
    let whole = singles_doubles.correlation + perturbative.correction;
    println!(
        "H2 6-31G 1x1x2, full bath: 2 x fragment MP2 {:.12} against 2 x k-MP2 {:.12}; 2 x \
         fragment CCSD(T) {:.12} against the supercell's {:.12}; (T) {:.3e} against {:.3e}",
        cells * found.fragment_mp2_ha,
        cells * found.periodic_mp2_ha,
        cells * found.fragment_high_ha,
        whole,
        cells * found.fragment_triples_ha.expect("(T)"),
        perturbative.correction
    );
    assert!((cells * found.fragment_mp2_ha - cells * library.mp2_per_cell).abs() < 1e-9);
    assert!((found.fragment_mp2_ha - found.periodic_mp2_ha).abs() < 1e-9);
    // The job's coupled cluster converges to the solver's default
    // tolerances, the reference above to tighter ones.
    assert!((cells * found.fragment_high_ha - whole).abs() < 1e-7);
    assert!(
        (cells * found.fragment_triples_ha.expect("(T)") - perturbative.correction).abs() < 1e-8
    );
    // k-MP2 + [CCSD(T) − MP2] with nothing left out is CCSD(T) per cell.
    assert!((found.correlation_ha - whole / cells).abs() < 1e-7);
    assert!((result.energy.total - (found.reference_ha + whole / cells)).abs() < 1e-7);

    // The partition of the cell does not matter at the full bath.
    let split = run(&corrected(
        &json!({"fragments": [[2], [1]], "bno_threshold": 0.0}),
    ));
    let parts = block(&split);
    assert_eq!(parts.fragments.len(), 2);
    assert_eq!(parts.fragments[0].atoms, vec![2]);
    assert_eq!(parts.fragments[1].atoms, vec![1]);
    let summed: f64 = parts
        .fragments
        .iter()
        .map(|fragment| fragment.high_ha)
        .sum();
    assert!((summed - parts.fragment_high_ha).abs() < 1e-14);
    assert!((parts.fragment_high_ha - found.fragment_high_ha).abs() < 1e-8);
    assert!((parts.fragment_mp2_ha - found.fragment_mp2_ha).abs() < 1e-9);
}

/// **Identity and refusals.** Jobs without the member keep the ids recorded
/// before it existed; the block is written whole and resolved; the plan
/// counts the folded supercell; and everything the bridge does not serve is
/// refused by member.
#[test]
fn the_member_is_in_the_identity_only_when_set_and_refused_by_member() {
    // Recorded by the CLI built before the member existed: the triclinic
    // H2 + He cell in STO-3G on 2×1×1 with loose thresholds.
    let recorded = |method: &str| {
        json!({
            "mol": {"geom": skew(), "format": "poscar"},
            "method": {"method": method, "basis": "STO-3G"},
            "cell": {"periodic": [true, true, true], "gaussian": {
                "pair_threshold": 1e-6, "short_range_threshold": 1e-6,
                "reciprocal_threshold": 1e-8, "convergence": 1e-8, "kmesh": [2, 1, 1]
            }}
        })
    };
    for (method, id) in [("GTO-MP2", "72cb3a1f"), ("GTO-HF", "fc8260c0")] {
        let job = recorded(method);
        assert_eq!(run_id(&job), id);
        assert!(
            canonical(&job)["cell"]["gaussian"]
                .get("fragment_correction")
                .is_none()
        );
    }

    let plain = document("GTO-MP2", &json!({}));
    let asked = corrected(&json!({"fragments": [[1, 2]]}));
    assert_ne!(run_id(&asked), run_id(&plain));
    let written = canonical(&asked);
    assert_eq!(
        written["cell"]["gaussian"]["fragment_correction"],
        json!({
            "fragments": [[1, 2]], "solver": "ccsd(t)",
            "bath_threshold": 1e-6, "bno_threshold": 1e-6
        })
    );
    assert_eq!(run_id(&written), run_id(&asked));
    assert_eq!(canonical(&written), written);
    // Spellings and orders of one request are one job.
    for same in [
        json!({"fragments": [[2, 1]]}),
        json!({"fragments": [[1, 2]], "solver": "CCSD(T)"}),
        json!({"fragments": [[1, 2]], "bath_threshold": 1e-6, "bno_threshold": 1e-6}),
    ] {
        assert_eq!(run_id(&corrected(&same)), run_id(&asked));
    }
    assert_ne!(
        run_id(&corrected(
            &json!({"fragments": [[1, 2]], "solver": "ccsd"})
        )),
        run_id(&asked)
    );

    // The plan: the folded supercell's dense integrals and four matrices,
    // and the bridge's own workspace, over 8 functions.
    let plan = |document: &Value| workflow::plan(&spec(document), u64::MAX).expect("plan");
    let n = 8_u64;
    assert_eq!(
        plan(&asked).memory.required_bytes - plan(&plain).memory.required_bytes,
        8 * (n.pow(4) + 4 * n * n) + periodic_sie::workspace_bytes(8).expect("workspace")
    );
    assert!(plan(&asked).plan.rationale.contains("fragment correction"));

    let field = |document: &Value, expected: &str| {
        let error = refused(document);
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        let stated = serde_json::to_value(&error).expect("json");
        assert_eq!(stated["field"], expected, "{error}");
        error.to_string()
    };
    let good = json!({"fragments": [[1, 2]]});
    let beside = |extra: Value| {
        let mut block = json!({ "fragment_correction": good });
        for (key, value) in extra.as_object().expect("an object") {
            block[key] = value.clone();
        }
        document("GTO-MP2", &block)
    };
    // Another method: Hartree–Fock, and Kohn–Sham, whose pure functionals
    // fit the diagonal k-pairs only.
    for method in ["GTO-HF", "GTO-DFT"] {
        let mut job = document(method, &json!({ "fragment_correction": good }));
        if method == "GTO-DFT" {
            job["method"]["functional"] = json!("PBE");
        }
        let stated = field(&job, FIELD);
        assert!(stated.contains("GTO-MP2 only"), "{stated}");
    }
    // Every option of the second-order energy: the composite subtracts like
    // from like.
    for options in [
        json!({"variant": "SCS-MP2"}),
        json!({"frozen_core": 1}),
        json!({"auxiliary": "cc-pVDZ-RIFIT"}),
    ] {
        let stated = field(&beside(json!({ "mp2": options })), FIELD);
        assert!(stated.contains("cell.gaussian.mp2"), "{stated}");
    }
    // What the fold was not measured on, and a second mesh.
    let stated = field(&beside(json!({"pair_storage": "unique"})), FIELD);
    assert!(stated.contains("pair_storage"), "{stated}");
    let stated = field(&beside(json!({"fit": "range_separated"})), FIELD);
    assert!(stated.contains("range_separated"), "{stated}");
    let mut finer = beside(json!({"finite_size": {"coarse_kmesh": [1, 1, 1]}}));
    finer["cell"]["gaussian"]["kmesh"] = json!([2, 2, 2]);
    let stated = field(&finer, FIELD);
    assert!(stated.contains("finite_size"), "{stated}");
    // A supercell the bridge does not hold dense: 4 functions on 18
    // k-points, refused before anything runs.
    let mut large = corrected(&good);
    large["cell"]["gaussian"]["kmesh"] = json!([3, 3, 2]);
    let stated = field(&large, FIELD);
    assert!(stated.contains("72 basis functions"), "{stated}");
    assert!(
        stated.contains(&periodic_sie::MAX_FUNCTIONS.to_string()),
        "{stated}"
    );
    // The fragments: the atoms of the primitive cell, each once.
    let fragments = format!("{FIELD}.fragments");
    field(&corrected(&json!({})), &fragments);
    field(&corrected(&json!({"fragments": []})), &fragments);
    let stated = field(&corrected(&json!({"fragments": [[1]]})), &fragments);
    assert!(stated.contains("atom 2"), "{stated}");
    let stated = field(
        &corrected(&json!({"fragments": [[1, 2, 3]]})),
        &format!("{fragments}[0]"),
    );
    assert!(stated.contains("outside the primitive cell"), "{stated}");
    field(
        &corrected(&json!({"fragments": [[1], [1, 2]]})),
        &format!("{fragments}[1]"),
    );
    field(
        &corrected(&json!({"fragments": [[0, 1]]})),
        &format!("{fragments}[0]"),
    );
    field(
        &corrected(&json!({"fragments": [[1, 2], []]})),
        &format!("{fragments}[1]"),
    );
    // The solver and the thresholds.
    for solver in ["mp2", "casci", "fci"] {
        field(
            &corrected(&json!({"fragments": [[1, 2]], "solver": solver})),
            &format!("{FIELD}.solver"),
        );
    }
    for threshold in [0.0, 0.5, -1e-6] {
        field(
            &corrected(&json!({"fragments": [[1, 2]], "bath_threshold": threshold})),
            &format!("{FIELD}.bath_threshold"),
        );
    }
    for threshold in [-1e-6, 2.0] {
        field(
            &corrected(&json!({"fragments": [[1, 2]], "bno_threshold": threshold})),
            &format!("{FIELD}.bno_threshold"),
        );
    }
    // What GTO-MP2 itself refuses stays refused beside the member: spin,
    // smearing and a gradient.
    for extra in [
        json!({"spin": {"unpaired": 2}}),
        json!({"occupations": {"kind": "fermi_dirac", "width_ha": 0.01}}),
    ] {
        let error = refused(&beside(extra));
        assert!(error.to_string().contains("GTO-MP2"), "{error}");
    }
    let mut gradient = corrected(&good);
    gradient["task"] = json!({"prop": "gradient"});
    let error = refused(&gradient);
    assert!(error.to_string().contains("GTO-MP2"), "{error}");

    let capabilities = workflow::capabilities_document().expect("capabilities");
    let stated = capabilities.to_string();
    assert!(stated.contains("fragment_correction"), "{stated}");
    assert!(stated.contains("no external reference"), "{stated}");
}

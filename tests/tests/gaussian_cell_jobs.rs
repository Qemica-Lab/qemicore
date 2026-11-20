//! The Gaussian periodic engine through the job layer: `GTO-HF`, `GTO-DFT`
//! and `GTO-MP2` cell jobs.
//!
//! The engine is validated where it lives, in `qemicore-gbloch` (the
//! molecular limit, the supercell identity, the published references). What
//! is held here is the wiring: that a job reaches the engine with the crystal,
//! the bases, the mesh and the thresholds it names; that the result carries
//! what the engine returned, labelled; and that everything the engine cannot
//! answer is refused by name.
//!
//! # The references
//!
//! - **Direct.** The same crystal (parsed from the same POSCAR text) handed to
//!   the library entry points with the settings the job names: Hartree–Fock,
//!   PBE, PBE0 and MP2, bit for bit.
//! - **An identity of Bloch's theorem.** The energy per cell of a primitive
//!   cell on a 2×1×1 mesh is the Γ-point energy per cell of the doubled cell,
//!   as two jobs, to the library's own tolerance (`supercell.rs`, `1e-11`).
//!
//! The cell is the crate's test crystal: one H₂ molecule and one He atom in a
//! triclinic cell with no point symmetry, closed-shell and insulating, in
//! STO-3G with the JK fitting set, at the loose thresholds the crate's own
//! supercell tests use to stay fast. Every lattice-sum cut is a function of
//! the geometry of the term alone, so the identity holds at any threshold.

use std::fmt::Write as _;
use std::sync::OnceLock;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::ConfidenceBasis;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::pbe::{Pbe, Pbe0};
use qemicore_gbloch::rks::{self, KsSettings};
use qemicore_gbloch::{Cell, KPoints, Settings, fitting, mp2, overlap, rhf};
use qemicore_pbc::kpoints::{Centering, MeshSpec};
use qemicore_pbc::{Crystal, poscar};
use serde_json::{Value, json};

/// Ångström per bohr: the POSCAR scale factor that lets the lattice be
/// written in bohr, as the crate's fixture gives it.
const SCALE: &str = "0.529177210903";

/// The crate's triclinic H₂ + He cell, lattice rows in bohr, positions
/// fractional.
fn skew() -> String {
    format!(
        "H2 He\n{SCALE}\n4.5 0 0\n0.5 5.0 0\n0 0.7 5.5\nH He\n2 1\nDirect\n\
         0.062505050505051 0.037454545454545 0.018181818181818\n\
         0.270585858585859 0.164727272727273 0.109090909090909\n\
         0.584888888888889 0.536000000000000 0.600000000000000\n"
    )
}

/// The same cell doubled along its first lattice vector.
fn skew_doubled() -> String {
    let half = |f: f64| f / 2.0;
    let rows = [
        [
            0.062_505_050_505_051,
            0.037_454_545_454_545,
            0.018_181_818_181_818,
        ],
        [
            0.270_585_858_585_859,
            0.164_727_272_727_273,
            0.109_090_909_090_909,
        ],
        [0.584_888_888_888_889, 0.536, 0.6],
    ];
    let mut text = format!("H4 He2\n{SCALE}\n9.0 0 0\n0.5 5.0 0\n0 0.7 5.5\nH He\n4 2\nDirect\n");
    for copy in [0.0, 0.5] {
        for row in &rows[..2] {
            let _ = writeln!(
                text,
                "{:.17} {:.17} {:.17}",
                half(row[0]) + copy,
                row[1],
                row[2]
            );
        }
    }
    for copy in [0.0, 0.5] {
        let row = rows[2];
        let _ = writeln!(
            text,
            "{:.17} {:.17} {:.17}",
            half(row[0]) + copy,
            row[1],
            row[2]
        );
    }
    text
}

/// The thresholds of the crate's own fast supercell tests.
fn loose() -> Value {
    json!({
        "pair_threshold": 1e-6,
        "short_range_threshold": 1e-6,
        "reciprocal_threshold": 1e-8,
        "convergence": 1e-8
    })
}

fn loose_settings() -> Settings {
    Settings {
        pair_threshold: 1e-6,
        short_range_threshold: 1e-6,
        reciprocal_threshold: 1e-8,
        convergence: 1e-8,
        ..Settings::default()
    }
}

/// A coarse quadrature, as the crate's Kohn–Sham supercell tests take one.
const GRID: [u32; 2] = [30, 17];

fn document(geom: &str, method: &str, functional: &str, kmesh: [u32; 3], extra: &Value) -> Value {
    let mut block = loose();
    block["kmesh"] = json!(kmesh);
    if let Value::Object(more) = extra {
        for (key, value) in more {
            block[key] = value.clone();
        }
    }
    let mut method_block = json!({"method": method, "basis": "STO-3G"});
    if !functional.is_empty() {
        method_block["functional"] = json!(functional);
    }
    json!({
        "mol": {"geom": geom, "format": "poscar"},
        "method": method_block,
        "cell": {"periodic": [true, true, true], "gaussian": block}
    })
}

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

fn run(document: &Value) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), &spec(document)).expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
    result
}

fn crystal(ctx: &Ctx, text: &str) -> Crystal {
    poscar::parse(ctx, text, [true; 3]).expect("a crystal")
}

fn mesh(divisions: [u32; 3]) -> MeshSpec {
    MeshSpec {
        divisions,
        centering: Centering::Gamma,
        half_shift: [false; 3],
    }
}

fn ks_settings() -> KsSettings {
    KsSettings {
        grid: qemicore_gbloch::grid::GridSettings {
            radial: GRID[0] as usize,
            angular_degree: GRID[1],
            prune: true,
        },
        ..KsSettings::default()
    }
}

fn grid_extra() -> Value {
    json!({"grid": {"radial": GRID[0], "angular_degree": GRID[1]}})
}

/// The Hartree–Fock job at Γ, run once.
fn hf_gamma() -> &'static CalcResult {
    static RESULT: OnceLock<CalcResult> = OnceLock::new();
    RESULT.get_or_init(|| run(&document(&skew(), "GTO-HF", "", [1, 1, 1], &json!({}))))
}

fn refusal(outcome: qemicore::common::Result<CalcResult>) -> QError {
    match outcome {
        Err(error) => error,
        Ok(result) => result.error.expect("a refusal"),
    }
}

/// The run, the plan and the canonical document refuse `document` in the same
/// words, before a run id exists and with nothing reserved.
fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ctx = Ctx::new();
    let ran = workflow::execute(&ctx, &spec).expect_err("refused before the run id exists");
    let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    let canonical = workflow::settings::canonical_spec(&spec).expect_err("no canonical document");
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(ran.to_string(), planned.to_string());
    assert_eq!(ran.to_string(), canonical.to_string());
    ran
}

/// **A cell with f shells in the orbital basis runs, and is the library
/// call.** One helium atom in a 6 Bohr cube in cc-pVQZ (4s3p2d1f: with
/// hydrogen's, the smallest vendored atom set that holds an f shell; 30
/// functions) at the zone centre, at the loose thresholds: the job's energy
/// and its
/// lattice-sum estimate are `rhf::run`'s on the same cell, to the bit. The
/// engine admitted orbital shells up to d before; the kernels with f shells
/// are validated in `crates/qemicore-gbloch/tests/f_shells.rs`, and this
/// test says nothing of the accuracy of such a cell.
#[test]
fn a_cell_with_f_shells_in_the_orbital_basis_is_the_library_call() {
    let text = format!("He\n{SCALE}\n6.0 0 0\n0 6.0 0\n0 0 6.0\nHe\n1\nCartesian\n1.5 1.5 1.5\n");
    let mut job = document(&text, "GTO-HF", "", [1, 1, 1], &json!({}));
    job["method"]["basis"] = json!("cc-pVQZ");
    let result = run(&job);
    let block = result.gaussian_bloch.as_ref().expect("block");

    let ctx = Ctx::new();
    let crystal = crystal(&ctx, &text);
    let cell = Cell::new(&ctx, &crystal, 0, "cc-pVQZ", "def2-universal-JKFIT").expect("cell");
    assert_eq!(
        cell.basis().shells.iter().map(|shell| shell.l).max(),
        Some(qemicore_gbloch::cell::MAX_ORBITAL_ANGULAR_MOMENTUM)
    );
    let gamma = KPoints::new(&ctx, &cell, mesh([1, 1, 1])).expect("mesh");
    let direct = rhf::run(&ctx, &cell, &gamma, &loose_settings()).expect("RHF");
    println!(
        "He in cc-pVQZ at Γ: {:.12} Eh per cell, lattice-sum estimate {:.2e} Eh",
        result.energy.total, block.lattice_sum_estimate.value_ha
    );
    assert_eq!(result.status, Status::Ok);
    assert_eq!(block.basis_functions, 30);
    assert_eq!(result.energy.total.to_bits(), direct.energy_total.to_bits());
    assert_eq!(
        block.lattice_sum_estimate.value_ha.to_bits(),
        direct.energy_estimate.to_bits()
    );
}

/// **Hartree–Fock and MP2 jobs are the library calls.** The same crystal,
/// bases, mesh and settings handed to `rhf::run`, and to the lattice sums,
/// the fit, the cycle and `mp2::run` in the order the engine composes them:
/// every number of the block, to the bit.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one comparison per member of the block, read top to bottom"
)]
fn hartree_fock_and_mp2_jobs_are_the_library_calls() {
    let ctx = Ctx::new();
    let text = skew();
    let crystal = crystal(&ctx, &text);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", "def2-universal-JKFIT").expect("cell");
    let gamma = KPoints::new(&ctx, &cell, mesh([1, 1, 1])).expect("mesh");
    let settings = loose_settings();
    let direct = rhf::run(&ctx, &cell, &gamma, &settings).expect("RHF");

    let result = hf_gamma();
    let block = result.gaussian_bloch.as_ref().expect("block");
    println!(
        "GTO-HF at Γ: {:.12} Eh per cell, gap {:?}",
        result.energy.total, block.gap_ha
    );
    assert_eq!(result.status, Status::Ok);
    assert_eq!(result.run.engine, "native-gaussian-bloch");
    assert_eq!(result.formula, "H2He");
    assert_eq!(result.energy.total.to_bits(), direct.energy_total.to_bits());
    assert_eq!(result.energy.scf.to_bits(), direct.energy_total.to_bits());
    assert_eq!(
        result.energy.nuclear.to_bits(),
        direct.energy_nuclear_repulsion.to_bits()
    );
    assert_eq!(result.energy.correlation, None);
    let e = &block.energies;
    for (reported, library) in [
        (e.kinetic, direct.energy_kinetic),
        (e.nuclear_attraction, direct.energy_nuclear_attraction),
        (e.coulomb, direct.energy_coulomb),
        (e.exchange, direct.energy_exchange),
        (e.total, direct.energy_total),
        (block.madelung_ha, direct.madelung),
        (block.residual, direct.residual),
        (block.electrons, direct.electrons),
        (block.lattice_sum_estimate.value_ha, direct.energy_estimate),
    ] {
        assert_eq!(reported.to_bits(), library.to_bits());
    }
    assert_eq!(e.xc, None);
    assert_eq!(block.gap_ha.map(f64::to_bits), Some(direct.gap.to_bits()));
    assert_eq!(block.iterations, direct.history.len());
    assert_eq!(block.occupied_bands, 2);
    assert_eq!(block.basis_functions, 3);
    assert_eq!(block.auxiliary_retained, direct.auxiliary_retained);
    assert_eq!(block.auxiliary_functions, direct.auxiliary_functions);
    assert_eq!(block.kpoints.len(), 1);
    assert_eq!(block.kpoints[0].weight.to_bits(), 1.0_f64.to_bits());
    assert_eq!(
        block.kpoints[0]
            .eigenvalues_ha
            .as_ref()
            .map(|e| e.iter().map(|x| x.to_bits()).collect::<Vec<_>>()),
        Some(
            direct.orbital_energies[0]
                .iter()
                .map(|x| x.to_bits())
                .collect()
        )
    );
    assert_eq!(block.kpoints[0].overlap_dropped, direct.overlap_dropped[0]);
    // The two Coulomb-accuracy figures, each under its own label.
    assert_eq!(block.lattice_sum_estimate.kind, "estimate");
    assert!(block.lattice_sum_estimate.statement.contains("not a bound"));
    let bound = block.nuclear_ewald_bound.as_ref().expect("the Ewald bound");
    assert_eq!(bound.kind, "rigorous_bound");
    assert_eq!(
        Some(bound.value_ha.to_bits()),
        direct.nuclear_repulsion_bound.map(f64::to_bits)
    );
    // The budget: a heuristic estimate, the bound, and what neither covers.
    assert!(
        result
            .unc
            .terms
            .iter()
            .any(|t| t.basis == ConfidenceBasis::Heuristic)
    );
    assert!(
        result
            .unc
            .terms
            .iter()
            .any(|t| t.basis == ConfidenceBasis::Bound)
    );
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|o| o.contains("auxiliary-basis"))
    );
    assert!(
        result.unc.total().0.is_nan(),
        "no total for a partial budget"
    );
    assert!(block.reported.contains("per unit cell"));

    // MP2: the cycle on lattice sums and a fit built here, then the
    // correlation energy from the same tensors.
    let one_electron = overlap::run(&ctx, &cell, &gamma, &settings).expect("overlap");
    let fitted = fitting::run(&ctx, &cell, &gamma, &one_electron, &settings).expect("fit");
    let state = rhf::solve(&ctx, &cell, &gamma, &one_electron, &fitted, &settings).expect("RHF");
    let correlation = mp2::run(&ctx, &gamma, &fitted, &state).expect("MP2");
    let result = run(&document(&text, "GTO-MP2", "", [1, 1, 1], &json!({})));
    let block = result.gaussian_bloch.as_ref().expect("block");
    let second = block.mp2.as_ref().expect("the MP2 block");
    println!(
        "GTO-MP2 at Γ: correlation {:.12} Eh per cell",
        second.correlation_ha
    );
    assert_eq!(state.energy_total.to_bits(), direct.energy_total.to_bits());
    assert_eq!(
        second.correlation_ha.to_bits(),
        correlation.energy_correlation.to_bits()
    );
    assert_eq!(
        second.total_ha.to_bits(),
        correlation.energy_total.to_bits()
    );
    assert_eq!(
        result.energy.correlation.map(f64::to_bits),
        Some(correlation.energy_correlation.to_bits())
    );
    assert_eq!(
        result.energy.total.to_bits(),
        (state.energy_total + correlation.energy_correlation).to_bits()
    );
    assert_eq!((second.occupied, second.virtuals), (2, 1));
    assert!(second.fitting.contains("JK set"), "{}", second.fitting);
    assert!(second.correlation_ha < 0.0);
}

/// **Kohn–Sham and a global hybrid are the library calls.** PBE and PBE0 at
/// Γ on the job's quadrature, and PBE with a reference grid whose measured
/// change is reported.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one comparison per member of the block, read top to bottom"
)]
fn pbe_and_pbe0_jobs_are_the_library_calls() {
    let ctx = Ctx::new();
    let text = skew();
    let crystal = crystal(&ctx, &text);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", "def2-universal-JKFIT").expect("cell");
    let gamma = KPoints::new(&ctx, &cell, mesh([1, 1, 1])).expect("mesh");
    let settings = loose_settings();
    let functionals: [(&str, &dyn Functional); 2] = [("PBE", &Pbe), ("PBE0", &Pbe0)];
    for (name, functional) in functionals {
        let direct =
            rks::run(&ctx, &cell, &gamma, functional, &settings, &ks_settings()).expect("RKS");
        let result = run(&document(&text, "GTO-DFT", name, [1, 1, 1], &grid_extra()));
        let block = result.gaussian_bloch.as_ref().expect("block");
        println!("GTO-DFT/{name}: {:.12} Eh per cell", result.energy.total);
        assert_eq!(
            result.energy.total.to_bits(),
            direct.state.energy_total.to_bits()
        );
        assert_eq!(block.functional.as_deref(), Some(direct.functional));
        assert_eq!(block.exchange_fraction, Some(direct.exchange_fraction));
        assert_eq!(
            block.energies.xc.map(f64::to_bits),
            Some(direct.energy_xc.to_bits())
        );
        assert_eq!(
            block.energies.exchange.to_bits(),
            direct.state.energy_exchange.to_bits()
        );
        let quadrature = block.quadrature.as_ref().expect("the quadrature");
        assert_eq!(quadrature.points, direct.grid_points);
        assert_eq!(
            quadrature.electrons.to_bits(),
            direct.electrons_on_grid.to_bits()
        );
        assert!(quadrature.reference.is_none());
        // The engine's budget first, then the Ewald bound the job adds.
        assert_eq!(
            &result.unc.terms[..direct.budget.terms.len()],
            &direct.budget.terms[..]
        );
        assert!(
            result
                .unc
                .omitted
                .iter()
                .any(|o| o.contains("quadrature of the exchange-correlation energy: not measured"))
        );
    }
    assert_eq!(
        run(&document(&text, "GTO-DFT", "PBE", [1, 1, 1], &grid_extra()))
            .gaussian_bloch
            .expect("block")
            .exchange_fraction,
        Some(0.0)
    );

    // A reference grid: the measured quadrature term, as the engine reports it.
    let reference = KsSettings {
        reference_grid: Some(qemicore_gbloch::grid::GridSettings {
            radial: 40,
            angular_degree: 23,
            prune: true,
        }),
        ..ks_settings()
    };
    let direct = rks::run(&ctx, &cell, &gamma, &Pbe, &settings, &reference).expect("RKS");
    let mut extra = grid_extra();
    extra["reference_grid"] = json!({"radial": 40, "angular_degree": 23});
    let result = run(&document(&text, "GTO-DFT", "PBE", [1, 1, 1], &extra));
    let measured = result
        .gaussian_bloch
        .as_ref()
        .and_then(|b| b.quadrature.as_ref())
        .and_then(|q| q.reference.as_ref())
        .expect("the measured term");
    let library = direct.quadrature.expect("the library's measurement");
    println!(
        "PBE quadrature change: {:+.3e} Eh",
        measured.energy_change_ha
    );
    assert_eq!(
        measured.energy_change_ha.to_bits(),
        library.energy_change.to_bits()
    );
    assert_eq!(measured.points, library.points);
    assert_eq!(
        &result.unc.terms[..direct.budget.terms.len()],
        &direct.budget.terms[..]
    );
    assert!(result.unc.terms.iter().any(|t| {
        t.source
            .as_deref()
            .is_some_and(|s| s.starts_with("measured:"))
    }));
}

/// **Supercell = k-mesh, through two jobs.** The 2×1×1 mesh of the primitive
/// cell and the zone centre of the doubled cell give one energy per cell, to
/// the library's own tolerance, when the fit keeps every auxiliary function
/// in both.
#[test]
fn a_two_point_mesh_job_equals_the_doubled_cell_job() {
    let folded = run(&document(&skew(), "GTO-HF", "", [2, 1, 1], &json!({})));
    let unfolded = run(&document(
        &skew_doubled(),
        "GTO-HF",
        "",
        [1, 1, 1],
        &json!({}),
    ));
    let whole = |r: &CalcResult| {
        let block = r.gaussian_bloch.as_ref().expect("block");
        block
            .auxiliary_retained
            .iter()
            .all(|&rank| rank == block.auxiliary_functions)
    };
    assert!(
        whole(&folded) && whole(&unfolded),
        "the fit discarded functions"
    );
    let per_cell = unfolded.energy.total / 2.0;
    let difference = folded.energy.total - per_cell;
    println!(
        "2x1x1 mesh {:.12}  doubled cell {:.12}  difference {difference:.2e}",
        folded.energy.total, per_cell
    );
    assert_eq!(
        folded.gaussian_bloch.as_ref().expect("block").kpoints.len(),
        2
    );
    assert!(difference.abs() < 1e-11, "{difference:e}");
    assert_ne!(folded.run.id, unfolded.run.id);
}

/// **What the engine cannot answer is refused by name**, before a run id
/// exists: a slab, a charged cell, a meta-GGA, forces, a target, a
/// correlation-fitting auxiliary set, an element beyond krypton in a Kohn–Sham
/// job, and the blocks of other periodic methods.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one comparison per member of the block, read top to bottom"
)]
fn everything_the_engine_cannot_answer_is_refused_by_name() {
    let text = skew();
    let hf = || document(&text, "GTO-HF", "", [1, 1, 1], &json!({}));

    let mut slab = hf();
    slab["cell"]["periodic"] = json!([true, true, false]);
    let error = refused(&slab);
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(
        error.to_string().contains("a slab, wire or isolated cell"),
        "{error}"
    );

    let mut charged = hf();
    charged["mol"]["charge"] = json!(2);
    let error = refused(&charged);
    assert!(
        error.to_string().contains("a cell of net charge 2"),
        "{error}"
    );

    let error = refused(&document(&text, "GTO-DFT", "SCAN", [1, 1, 1], &json!({})));
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("SCAN"), "{error}");
    let error = refused(&document(
        &text,
        "GTO-DFT",
        "wB97M-V",
        [1, 1, 1],
        &json!({}),
    ));
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");

    // Forces are finite differences since `forces::run` was wired
    // (`finite_difference_forces_are_the_library_driver`); the stress, an
    // optimisation and MP2 forces are the next boundary out.
    let mut stress = hf();
    stress["task"] = json!({"prop": "stress"});
    let error = refused(&stress);
    assert!(error.to_string().contains("no stress tensor"), "{error}");
    let remediation = workflow::remediation::for_error(&error, &spec(&stress));
    assert!(!remediation.is_empty());
    let mut relax = hf();
    relax["task"] = json!({"prop": "optimize"});
    let error = refused(&relax);
    assert!(error.to_string().contains("no optimizer"), "{error}");
    let mut correlated = document(&text, "GTO-MP2", "", [1, 1, 1], &json!({}));
    correlated["task"] = json!({"prop": "gradient"});
    let error = refused(&correlated);
    assert!(error.to_string().contains("GTO-MP2"), "{error}");

    let mut target = hf();
    target["task"] = json!({"prop": "energy", "target": "1 meV/atom"});
    let error = refused(&target);
    assert!(error.to_string().contains("task.target"), "{error}");

    let error = refused(&document(
        &text,
        "GTO-MP2",
        "",
        [1, 1, 1],
        &json!({"auxiliary": "cc-pVDZ-RIFIT"}),
    ));
    assert!(
        error
            .to_string()
            .contains("a correlation-fitting auxiliary set"),
        "{error}"
    );

    // Iron is inside the cell quadrature's reviewed elements since they
    // reached krypton (2026-10-20), so its cell is not refused by element;
    // it is refused by its default auxiliary set, whose iron h shells (l = 5)
    // are past the lattice kernels' validated l = 4. No structure can name
    // an element past krypton.
    let iron = "Fe2\n1.0\n6 0 0\n0 6 0\n0 0 6\nFe\n2\nDirect\n0 0 0\n0 0 0.5\n";
    let error = refused(&document(iron, "GTO-DFT", "PBE", [1, 1, 1], &json!({})));
    let text = error.to_string();
    assert!(!text.contains("element Fe"), "{text}");
    assert!(
        text.contains("a shell with l = 5 in the auxiliary basis"),
        "{text}"
    );

    for (member, value) in [
        (
            "plane_wave",
            json!({"cutoff_ha": 5.0, "kmesh": {"divisions": [1, 1, 1]}}),
        ),
        ("ewald", json!({"screening_length_bohr": 1.0})),
    ] {
        let mut other = hf();
        other["cell"][member] = value;
        if JobSpec::from_json(&other.to_string()).is_ok() {
            let error = refused(&other);
            assert!(
                error.to_string().contains(&format!("cell.{member}")),
                "{error}"
            );
        }
    }
    // The block on another method: accepted and discarded is not offered.
    let mut stray = json!({
        "mol": {"geom": text, "format": "poscar"},
        "method": {"method": "PW-DFT", "functional": "PBE"},
        "cell": {"periodic": [true, true, true],
                 "plane_wave": {"cutoff_ha": 5.0, "kmesh": {"divisions": [1, 1, 1]}},
                 "gaussian": {"kmesh": [1, 1, 1]}}
    });
    let error = refused(&stray);
    assert!(error.to_string().contains("cell.gaussian"), "{error}");
    // A Gaussian method on a molecule.
    stray = json!({"mol": {"geom": "H 0 0 0\nH 0 0 0.74"}, "method": {"method": "GTO-HF"}});
    let error = refused(&stray);
    assert!(
        error.to_string().contains("without a [cell] block"),
        "{error}"
    );
}

/// **A metal is refused by the engine, as a failed result.** Hydrogen
/// compressed to two atoms in a 2 × 2 × 4 bohr cell is a metal: under LDA on
/// a 2×2×2 mesh its bands cross, the engine refuses fixed occupations for the
/// converged state, and the result names the gap and the way through: the
/// smearing of `cell.gaussian.occupations`.
#[test]
fn a_metallic_state_is_a_failed_result_naming_the_gap() {
    let compressed =
        format!("H2\n{SCALE}\n2.0 0 0\n0 2.0 0\n0 0 4.0\nH\n2\nDirect\n0 0 0\n0 0 0.5\n");
    let job = spec(&document(
        &compressed,
        "GTO-DFT",
        "LDA",
        [2, 2, 2],
        &grid_extra(),
    ));
    // Nothing in the document says metal: the plan accepts it.
    workflow::plan(&job, u64::MAX).expect("planned");
    let outcome = workflow::execute(&Ctx::new(), &job).expect("a failed result");
    assert_eq!(outcome.status, Status::Fail);
    let error = outcome.error.as_ref().expect("the refusal");
    println!("compressed hydrogen: {error}");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(
        error.to_string().contains("metallic or nearly gapless"),
        "{error}"
    );
    assert!(
        outcome
            .remediation
            .iter()
            .any(|r| format!("{r:?}").contains("/cell/gaussian/occupations")),
        "{:?}",
        outcome.remediation
    );
}

/// **Every control is in the run id**, and an existing point-charge job's id
/// does not move.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one comparison per member of the block, read top to bottom"
)]
fn every_control_is_part_of_the_identity() {
    let text = skew();
    let base = document(&text, "GTO-HF", "", [1, 1, 1], &json!({}));
    let id = |document: &Value| {
        workflow::plan(&spec(document), u64::MAX)
            .expect("plan")
            .run_id
    };
    let reference = id(&base);
    assert_eq!(reference, hf_gamma().run.id);
    // The defaults written out are the same job as the defaults left out.
    let defaults = Settings::default();
    let explicit = document(
        &text,
        "GTO-HF",
        "",
        [1, 1, 1],
        &json!({"auxiliary": "def2-universal-jkfit", "eta": defaults.eta,
                "metric_threshold": defaults.metric_threshold,
                "linear_dependency_threshold": defaults.linear_dependency_threshold,
                "max_iterations": defaults.max_iterations, "eigenvalues": true}),
    );
    assert_eq!(id(&explicit), reference);
    let canonical = workflow::settings::canonical_spec(&spec(&base)).expect("canonical");
    let block = canonical
        .cell
        .as_ref()
        .and_then(|c| c.gaussian.as_ref())
        .expect("block");
    assert_eq!(block.eta, Some(defaults.eta));
    assert_eq!(block.metric_threshold, Some(defaults.metric_threshold));
    assert_eq!(block.auxiliary.as_deref(), Some("def2-universal-JKFIT"));
    assert_eq!(block.grid, None, "a Hartree-Fock job reads no quadrature");
    for change in [
        json!({"eta": 0.3}),
        json!({"pair_threshold": 1e-7}),
        json!({"short_range_threshold": 1e-7}),
        json!({"reciprocal_threshold": 1e-9}),
        json!({"metric_threshold": 1e-8}),
        json!({"linear_dependency_threshold": 1e-5}),
        json!({"convergence": 1e-9}),
        json!({"max_iterations": 80}),
        json!({"eigenvalues": false}),
        json!({"kmesh": [1, 1, 2]}),
    ] {
        let mut changed = base.clone();
        for (key, value) in change.as_object().expect("object") {
            changed["cell"]["gaussian"][key] = value.clone();
        }
        assert_ne!(id(&changed), reference, "{change}");
    }
    let mut basis = base.clone();
    basis["method"]["basis"] = json!("6-31G");
    assert_ne!(id(&basis), reference);
    let ks = id(&document(&text, "GTO-DFT", "PBE", [1, 1, 1], &json!({})));
    let ks_grid = id(&document(&text, "GTO-DFT", "PBE", [1, 1, 1], &grid_extra()));
    assert_ne!(ks, ks_grid);
    assert_ne!(
        ks,
        id(&document(&text, "GTO-DFT", "PBE0", [1, 1, 1], &json!({})))
    );
    assert_ne!(
        reference,
        id(&document(&text, "GTO-MP2", "", [1, 1, 1], &json!({})))
    );

    // The point-charge job pinned by `plane_wave_jobs.rs` is unchanged, and
    // its document has no Gaussian key.
    let salt = json!({
        "mol": {"geom": "salt\n1\n2 0 0\n0 2 0\n0 0 2\nNa Cl\n1 1\nDirect\n0 0 0\n.5 .5 .5\n", "format": "poscar"},
        "method": {"method": "EWALD", "basis": "none"},
        "cell": {"periodic": [true, true, true], "charges_e": [1.0, -1.0],
                 "ewald": {"screening_length_bohr": 1.0, "real_cutoff_bohr": 6.0,
                           "reciprocal_cutoff_hartree": 12.0, "charge_policy": "require_neutral",
                           "max_real_trials": 1_000_000, "max_reciprocal_trials": 1_000_000}}
    });
    assert_eq!(
        workflow::plan(&spec(&salt), 1 << 28).expect("plan").run_id,
        "dd4d4fbb"
    );
    let text = workflow::settings::canonical_spec(&spec(&salt))
        .expect("canonical")
        .to_json()
        .expect("json");
    assert!(!text.contains("gaussian"), "{text}");
}

/// **The block is data and prose**: a JSON round trip with every number
/// intact, and a Markdown report naming the energy per cell and the two
/// accuracy figures for what they are.
#[test]
fn the_block_round_trips_and_is_rendered() {
    let result = hf_gamma();
    let json = result.to_json().expect("json");
    let back = CalcResult::from_json(&json).expect("round trip");
    assert_eq!(back.gaussian_bloch, result.gaussian_bloch);
    assert_eq!(back.energy.total.to_bits(), result.energy.total.to_bits());
    let value: Value = serde_json::from_str(&json).expect("json");
    assert!(value.get("plane_wave").is_none());
    assert_eq!(
        value["gaussian_bloch"]["lattice_sum_estimate"]["kind"],
        "estimate"
    );
    assert_eq!(
        value["gaussian_bloch"]["nuclear_ewald_bound"]["kind"],
        "rigorous_bound"
    );
    let report = qemicore::common::report::markdown::render(result).expect("report");
    for needle in [
        "E(scf) per cell",
        "### Gaussian Bloch calculation",
        "**a rigorous bound**",
        "**an estimate, not a bound**",
        "def2-universal-JKFIT",
    ] {
        assert!(report.contains(needle), "{needle}\n{report}");
    }
}

/// **A stored result is served and audited.** The second run is a cache hit
/// with the same block, and a full audit recomputes it and finds every field
/// equal.
#[test]
fn a_stored_result_is_served_and_audited() {
    use qemicore::workflow::store::{
        ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
    };
    let dir = std::env::temp_dir().join(format!("qemicore-gaussian-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("dir");
    let mut store = SqliteStore::open(&dir.join("store.qdb")).expect("store");
    let job = spec(&document(&skew(), "GTO-HF", "", [1, 1, 1], &json!({})));
    let ctx = Ctx::new();
    let first = execute_cached(&ctx, &job, Some(&mut store as &mut dyn ResultStore)).expect("run");
    assert!(!first.run.cached);
    let second = execute_cached(&ctx, &job, Some(&mut store as &mut dyn ResultStore)).expect("hit");
    assert!(second.run.cached);
    assert_eq!(second.gaussian_bloch, first.gaussian_bloch);
    assert_eq!(second.energy.total.to_bits(), first.energy.total.to_bits());
    let audited = execute_cached_verified(
        &ctx,
        &job,
        &mut store,
        Verification::every(1).expect("policy"),
    )
    .expect("audit");
    let audit = audited.cache_audit.as_ref().expect("the audit block");
    assert_eq!(
        audit.outcome,
        qemicore::common::schema::cache::AuditOutcome::Matched,
        "{:?}",
        audit.differing_fields
    );
    assert_eq!(audit.compared_fields, 51);
    let _ = std::fs::remove_dir_all(&dir);
}

/// **A plan sizes the job and declines to price the time.** The fitted bytes
/// are the engine's formal count, the run id is the run's, and the run fits
/// under the plan's ceiling.
#[test]
fn a_plan_sizes_the_fit_and_declines_to_price_the_time() {
    let document = document(&skew(), "GTO-HF", "", [2, 1, 1], &json!({}));
    let plan = workflow::plan(&spec(&document), u64::MAX).expect("plan");
    let fitted =
        fitting::formal_bytes(2, plan.basis.auxiliary_functions.expect("aux"), 3).expect("bytes");
    assert_eq!(plan.memory.fitted_bytes, Some(fitted));
    assert!(plan.memory.required_bytes >= 2 * fitted);
    assert_eq!(plan.basis.name, "STO-3G");
    assert_eq!(plan.basis.functions, 3);
    assert_eq!(plan.plan.level, "HF/STO-3G/GTO-PBC(2×1×1)");
    match &plan.cost {
        CostEstimate::NotYet { not_yet } => {
            assert!(not_yet.contains("No calibrated timing model"), "{not_yet}");
            assert!(not_yet.contains("N_k = 2"), "{not_yet}");
        }
        CostEstimate::Predicted { seconds, .. } => panic!("quoted {seconds} s"),
    }
    let ctx = Ctx::new().with_memory_limit(plan.memory.required_bytes);
    let result = workflow::execute(&ctx, &spec(&document)).expect("runs under its plan");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_eq!(result.run.id, plan.run_id);
    assert_eq!(ctx.memory().used(), 0);
    // One byte under the fit's own reservation is refused as memory.
    let starved = Ctx::new().with_memory_limit(fitted);
    let error = refusal(workflow::execute(&starved, &spec(&document)));
    assert_eq!(error.code(), "MEM_EXCEEDED", "{error}");
}

/// **A pure functional is charged for the tensors it fits.** PBE on a
/// two-point mesh reads the diagonal k-pairs only, so the plan's fitted
/// bytes are `formal_bytes_for(Pairs::Diagonal, ..)` — half the all-pairs
/// figure here — and the admission is smaller than the one that charged
/// every pair by at least twice the difference. Under a ceiling equal to the
/// new admission, which the all-pairs admission exceeded and refused, the
/// job runs and returns the energy of the unbudgeted run to the bit. A
/// hybrid on the same mesh is still charged for every pair.
#[test]
fn a_pure_functional_is_admitted_for_the_diagonal_pairs_it_fits() {
    use qemicore_gbloch::fitting::Pairs;
    let pure = document(&skew(), "GTO-DFT", "PBE", [2, 1, 1], &grid_extra());
    let plan = workflow::plan(&spec(&pure), u64::MAX).expect("plan");
    let naux = plan.basis.auxiliary_functions.expect("aux");
    let diagonal = fitting::formal_bytes_for(Pairs::Diagonal, 2, naux, 3).expect("bytes");
    let all = fitting::formal_bytes(2, naux, 3).expect("bytes");
    assert_eq!(all, 2 * diagonal);
    assert_eq!(plan.memory.fitted_bytes, Some(diagonal));
    match &plan.cost {
        CostEstimate::NotYet { not_yet } => {
            assert!(not_yet.contains("diagonal k-pairs only"), "{not_yet}");
            assert!(!not_yet.contains("O(N_k² N_aux N² · images)"), "{not_yet}");
        }
        CostEstimate::Predicted { seconds, .. } => panic!("quoted {seconds} s"),
    }
    // What the admission charged before the fit was restricted: the same
    // sum with the all-pairs tensors (twice, rows and fitted tensors alive
    // together), and at least as much fitting workspace.
    let ceiling = plan.memory.required_bytes;
    let charged_before = ceiling + 2 * (all - diagonal);
    assert!(charged_before > ceiling);

    let open = run(&pure);
    let ctx = Ctx::new().with_memory_limit(ceiling);
    let budgeted = workflow::execute(&ctx, &spec(&pure)).expect("admitted under its plan");
    assert!(budgeted.error.is_none(), "{:?}", budgeted.error);
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(budgeted.run.id, open.run.id);
    assert_eq!(
        budgeted.energy.total.to_bits(),
        open.energy.total.to_bits(),
        "the budget changes the admission, not the number"
    );
    assert_eq!(budgeted.gaussian_bloch, open.gaussian_bloch);

    // A hybrid reads every pair and is charged for them: under the pure
    // functional's ceiling it is refused as memory.
    let hybrid = document(&skew(), "GTO-DFT", "PBE0", [2, 1, 1], &grid_extra());
    let hybrid_plan = workflow::plan(&spec(&hybrid), u64::MAX).expect("plan");
    assert_eq!(hybrid_plan.memory.fitted_bytes, Some(all));
    assert!(hybrid_plan.memory.required_bytes >= charged_before);
    match &hybrid_plan.cost {
        CostEstimate::NotYet { not_yet } => {
            assert!(not_yet.contains("O(N_k² N_aux N² · images)"), "{not_yet}");
        }
        CostEstimate::Predicted { seconds, .. } => panic!("quoted {seconds} s"),
    }
    let starved = Ctx::new().with_memory_limit(ceiling);
    let error = refusal(workflow::execute(&starved, &spec(&hybrid)));
    assert_eq!(error.code(), "MEM_EXCEEDED", "{error}");
}

/// **The orbital contraction of the exchange matrix is an opt-in control.**
/// `cell.gaussian.exchange_contraction = "orbitals"` is the library cycle
/// with [`ExchangeContraction::Orbitals`], to the bit, for Hartree–Fock on a
/// two-point mesh and a hybrid at the zone centre; its energy is the default
/// contraction's to rounding and not to the bit, which is why `"density"`
/// stays the default; `"density"` spelled out is the member left out, whose
/// run id is the one every job had; a functional without exact exchange
/// builds no exchange matrix and refuses the member by name.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "the library cycle, the identity and the refusals of one control, read top to bottom"
)]
fn the_orbital_exchange_contraction_is_the_library_cycle_and_opt_in() {
    use qemicore_gbloch::ExchangeContraction;
    let ctx = Ctx::new();
    let text = skew();
    let crystal = crystal(&ctx, &text);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", "def2-universal-JKFIT").expect("cell");
    let orbitals = Settings {
        exchange_contraction: ExchangeContraction::Orbitals,
        ..loose_settings()
    };
    let selector = json!({"exchange_contraction": "orbitals"});

    // Hartree-Fock on a two-point mesh.
    let two = KPoints::new(&ctx, &cell, mesh([2, 1, 1])).expect("mesh");
    let direct = rhf::run(&ctx, &cell, &two, &orbitals).expect("RHF");
    let by_orbitals = run(&document(&text, "GTO-HF", "", [2, 1, 1], &selector));
    let by_density = run(&document(&text, "GTO-HF", "", [2, 1, 1], &json!({})));
    assert_eq!(
        by_orbitals.energy.total.to_bits(),
        direct.energy_total.to_bits()
    );
    let difference = by_orbitals.energy.total - by_density.energy.total;
    println!("GTO-HF 2x1x1: orbitals - density = {difference:+.2e} Eh per cell");
    assert!(difference.abs() < 1e-10, "{difference:e}");
    let block = by_orbitals.gaussian_bloch.as_ref().expect("block");
    assert_eq!(block.exchange_contraction.as_deref(), Some("orbitals"));
    assert!(
        by_density
            .gaussian_bloch
            .as_ref()
            .expect("block")
            .exchange_contraction
            .is_none()
    );
    let report = qemicore::common::report::markdown::render(&by_orbitals).expect("report");
    assert!(
        report.contains("contracted with the `orbitals`"),
        "{report}"
    );

    // A hybrid at the zone centre.
    let gamma = KPoints::new(&ctx, &cell, mesh([1, 1, 1])).expect("mesh");
    let direct = rks::run(&ctx, &cell, &gamma, &Pbe0, &orbitals, &ks_settings()).expect("RKS");
    let mut extra = grid_extra();
    extra["exchange_contraction"] = json!("Orbitals");
    let hybrid = run(&document(&text, "GTO-DFT", "PBE0", [1, 1, 1], &extra));
    assert_eq!(
        hybrid.energy.total.to_bits(),
        direct.state.energy_total.to_bits()
    );
    let plain = run(&document(
        &text,
        "GTO-DFT",
        "PBE0",
        [1, 1, 1],
        &grid_extra(),
    ));
    assert!((hybrid.energy.total - plain.energy.total).abs() < 1e-10);

    // Identity: the default spelled out is the member left out, and the
    // canonical document of a job that names none carries no key.
    let id = |document: &Value| {
        workflow::plan(&spec(document), u64::MAX)
            .expect("plan")
            .run_id
    };
    let canonical = |document: &Value| {
        serde_json::to_value(
            workflow::settings::canonical_spec(&spec(document)).expect("canonical"),
        )
        .expect("json")
    };
    let base = document(&text, "GTO-HF", "", [1, 1, 1], &json!({}));
    assert_eq!(id(&base), hf_gamma().run.id);
    assert_eq!(
        id(&base),
        id(&document(
            &text,
            "GTO-HF",
            "",
            [1, 1, 1],
            &json!({"exchange_contraction": "density"})
        ))
    );
    assert!(
        canonical(&base)["cell"]["gaussian"]
            .get("exchange_contraction")
            .is_none()
    );
    let named = document(&text, "GTO-HF", "", [1, 1, 1], &selector);
    assert_ne!(id(&named), id(&base));
    assert_eq!(
        canonical(&named)["cell"]["gaussian"]["exchange_contraction"],
        "orbitals"
    );
    // MP2 reads the reference's exchange and takes the member too.
    let mp2_named = document(&text, "GTO-MP2", "", [1, 1, 1], &selector);
    assert_eq!(
        canonical(&mp2_named)["cell"]["gaussian"]["exchange_contraction"],
        "orbitals"
    );

    // Refusals: an unknown spelling, and a functional with no exchange
    // matrix to contract.
    let unknown = refused(&document(
        &text,
        "GTO-HF",
        "",
        [1, 1, 1],
        &json!({"exchange_contraction": "factors"}),
    ));
    assert_eq!(unknown.code(), "INVALID_INPUT", "{unknown}");
    assert!(
        unknown
            .to_string()
            .contains("cell.gaussian.exchange_contraction"),
        "{unknown}"
    );
    let mut pure = grid_extra();
    pure["exchange_contraction"] = json!("orbitals");
    let discarded = refused(&document(&text, "GTO-DFT", "PBE", [1, 1, 1], &pure));
    assert_eq!(discarded.code(), "INVALID_INPUT", "{discarded}");
    let text = discarded.to_string();
    assert!(
        text.contains("cell.gaussian.exchange_contraction"),
        "{text}"
    );
    assert!(text.contains("PBE"), "{text}");
}

/// **The capabilities document states the second engine** from the constants
/// the engine enforces.
#[test]
fn the_capabilities_document_states_the_gaussian_engine() {
    let document = workflow::capabilities_document().expect("document");
    let periodic = document
        .as_object()
        .and_then(|d| d.values().find(|v| v.get("gaussian").is_some()))
        .expect("the periodic block");
    let gaussian = &periodic["gaussian"];
    assert_eq!(gaussian["methods"], json!(["GTO-HF", "GTO-DFT", "GTO-MP2"]));
    assert_eq!(
        gaussian["functionals"],
        json!(["LDA", "PBE", "PBE0", "B3LYP"])
    );
    assert_eq!(
        gaussian["ceilings"]["basis_functions_per_cell"],
        qemicore_gbloch::cell::MAX_BASIS_FUNCTIONS
    );
    assert_eq!(
        gaussian["kmesh"]["max_points"],
        qemicore_gbloch::cell::MAX_K_POINTS
    );
    assert_eq!(gaussian["controls"]["eta"], Settings::default().eta);
    assert_eq!(gaussian["properties"], json!(["energy", "gradient"]));
    assert!(
        gaussian["forces"]["method"]
            .as_str()
            .is_some_and(|m| m.starts_with("finite-difference")),
        "{}",
        gaussian["forces"]
    );
    assert_eq!(
        gaussian["forces"]["default_step_bohr"],
        qemicore_gbloch::forces::DEFAULT_STEP
    );
    assert_eq!(
        gaussian["forces"]["max_atoms"],
        qemicore_gbloch::forces::MAX_ATOMS
    );
    assert_eq!(
        gaussian["occupations"]["kinds"],
        json!([
            "fixed",
            "fermi_dirac",
            "gaussian",
            "methfessel_paxton",
            "cold"
        ])
    );
}

/// **Smeared occupations are the library's cycle.** Fermi–Dirac smearing of
/// 0.01 Ha on the test cell at Γ: the cell built with `Cell::open`, the
/// engine's `Settings::occupations` set, `rhf::run` called — and the job's
/// numbers are its, to the bit, with `energy.total` the free energy
/// `F = E − σS` as on the plane-wave route and the internal energy, entropy,
/// Fermi level and zero-width estimate in the block. Fixed occupations
/// written out are the default job, under the default job's id.
#[test]
fn a_smeared_job_is_the_library_cycle_and_reports_the_free_energy() {
    let ctx = Ctx::new();
    let text = skew();
    let crystal = crystal(&ctx, &text);
    let cell = Cell::open(&ctx, &crystal, 0, "STO-3G", "def2-universal-JKFIT").expect("cell");
    let gamma = KPoints::new(&ctx, &cell, mesh([1, 1, 1])).expect("mesh");
    let settings = Settings {
        occupations: qemicore_gbloch::Occupations::FermiDirac { width: 0.01 },
        ..loose_settings()
    };
    let direct = rhf::run(&ctx, &cell, &gamma, &settings).expect("smeared RHF");
    let smeared = direct.smearing.as_ref().expect("the library's smearing");

    let result = run(&document(
        &text,
        "GTO-HF",
        "",
        [1, 1, 1],
        &json!({"occupations": {"kind": "fermi_dirac", "width_ha": 0.01}}),
    ));
    let block = result.gaussian_bloch.as_ref().expect("block");
    let record = block.smearing.as_ref().expect("the smearing block");
    println!(
        "smeared GTO-HF: F {:.12}, E {:.12}, S {:.3e}, mu {:?}",
        record.energy_free_ha, record.energy_internal_ha, record.entropy, record.fermi_levels_ha
    );
    assert_eq!(result.energy.total.to_bits(), smeared.energy_free.to_bits());
    assert_eq!(result.energy.scf.to_bits(), smeared.energy_free.to_bits());
    assert_eq!(
        block.energies.total.to_bits(),
        direct.energy_total.to_bits()
    );
    assert_eq!(
        record.energy_internal_ha.to_bits(),
        direct.energy_total.to_bits()
    );
    assert_eq!(
        record.energy_free_ha.to_bits(),
        smeared.energy_free.to_bits()
    );
    assert_eq!(
        record.energy_zero_width_ha.to_bits(),
        smeared.energy_zero_width.to_bits()
    );
    assert_eq!(record.entropy.to_bits(), smeared.entropy.to_bits());
    assert_eq!(
        record
            .fermi_levels_ha
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        smeared
            .fermi_levels
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(record.kind, "fermi_dirac");
    assert_eq!(record.reported, "free");
    assert_eq!(record.occupations.as_ref(), Some(&smeared.occupations));
    // F = E − σS, by definition.
    assert_eq!(
        record.energy_free_ha.to_bits(),
        (record.energy_internal_ha + record.entropy_energy_ha).to_bits()
    );
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|o| o.starts_with("smearing:")),
        "{:?}",
        result.unc.omitted
    );
    let canonical = workflow::settings::canonical_spec(&spec(&document(
        &text,
        "GTO-HF",
        "",
        [1, 1, 1],
        &json!({"occupations": {"kind": "fermi_dirac", "width_ha": 0.01}}),
    )))
    .expect("canonical");
    let written = canonical
        .cell
        .as_ref()
        .and_then(|c| c.gaussian.as_ref())
        .and_then(|g| g.occupations)
        .expect("the smearing is written");
    assert_eq!(written.width_ha, Some(0.01));

    let fixed = document(
        &text,
        "GTO-HF",
        "",
        [1, 1, 1],
        &json!({"occupations": {"kind": "fixed"}}),
    );
    assert_eq!(
        workflow::plan(&spec(&fixed), u64::MAX)
            .expect("plan")
            .run_id,
        hf_gamma().run.id
    );
}

/// **A spin state is the library's unrestricted cycle.** Two unpaired
/// electrons per cell held on the test cell at Γ: `uhf::run` on a
/// `Cell::open`, and `uks::run` with PBE on the same grid — the job's
/// energies, moment, channels and band energies to the bit.
#[test]
fn a_spin_polarised_job_is_the_library_unrestricted_cycle() {
    use qemicore_gbloch::uhf::{self, Spin};
    use qemicore_gbloch::uks;
    let ctx = Ctx::new();
    let text = skew();
    let crystal = crystal(&ctx, &text);
    let cell = Cell::open(&ctx, &crystal, 0, "STO-3G", "def2-universal-JKFIT").expect("cell");
    let gamma = KPoints::new(&ctx, &cell, mesh([1, 1, 1])).expect("mesh");
    let settings = loose_settings();
    let spin = Spin::fixed(2);
    let direct = uhf::run(&ctx, &cell, &gamma, &settings, spin).expect("UHF");
    let spin_block = json!({"spin": {"unpaired": 2}});
    let result = run(&document(&text, "GTO-HF", "", [1, 1, 1], &spin_block));
    let block = result.gaussian_bloch.as_ref().expect("block");
    let record = block.spin.as_ref().expect("the spin block");
    println!(
        "GTO-HF (UHF, 2 unpaired): {:.12}, moment {}, gaps {:?} {:?}",
        result.energy.total, record.moment, record.alpha.gap_ha, record.beta.gap_ha
    );
    assert!(
        result.plan.level.starts_with("UHF/"),
        "{}",
        result.plan.level
    );
    assert_eq!(result.energy.total.to_bits(), direct.energy_total.to_bits());
    assert_eq!(record.moment.to_bits(), direct.moment.to_bits());
    assert_eq!(record.unpaired, 2);
    assert!(record.fixed_moment);
    assert_eq!(record.alpha.occupied_bands, direct.alpha.occupied);
    assert_eq!(record.beta.occupied_bands, direct.beta.occupied);
    assert_eq!(
        record.alpha.gap_ha.map(f64::to_bits),
        direct
            .alpha
            .gap
            .is_finite()
            .then_some(direct.alpha.gap.to_bits())
    );
    assert_eq!(
        record.alpha.eigenvalues_ha.as_ref(),
        Some(&direct.alpha.orbital_energies)
    );
    assert_eq!(
        record.beta.eigenvalues_ha.as_ref(),
        Some(&direct.beta.orbital_energies)
    );
    assert_eq!(block.kpoints[0].eigenvalues_ha, None);
    assert!((record.moment - 2.0).abs() < 1e-8, "{}", record.moment);

    let functional = Pbe;
    let ks = ks_settings();
    let direct = uks::run(&ctx, &cell, &gamma, &functional, &settings, &ks, spin).expect("UKS");
    let mut extra = grid_extra();
    extra["spin"] = json!({"unpaired": 2, "fixed_moment": true});
    let result = run(&document(&text, "GTO-DFT", "PBE", [1, 1, 1], &extra));
    let block = result.gaussian_bloch.as_ref().expect("block");
    assert_eq!(
        result.energy.total.to_bits(),
        direct.state.energy_total.to_bits()
    );
    assert_eq!(
        block.energies.xc.map(f64::to_bits),
        Some(direct.energy_xc.to_bits())
    );
    assert_eq!(
        block.spin.as_ref().expect("spin").moment.to_bits(),
        direct.state.moment.to_bits()
    );
}

/// **What the occupations and the spin cannot be combined with is refused by
/// name**, before a run id exists.
#[test]
fn smearing_and_spin_refusals_are_by_name() {
    let text = skew();
    for (method, extra, phrase) in [
        (
            "GTO-MP2",
            json!({"occupations": {"kind": "cold", "width_ha": 0.01}}),
            "GTO-MP2",
        ),
        (
            "GTO-MP2",
            json!({"occupations": {"kind": "gaussian", "width_ha": 0.01}}),
            "GTO-MP2",
        ),
        ("GTO-MP2", json!({"spin": {"unpaired": 2}}), "GTO-MP2"),
    ] {
        let error = refused(&document(&text, method, "", [1, 1, 1], &extra));
        assert_eq!(error.code(), "UNSUPPORTED", "{extra}: {error}");
        assert!(error.to_string().contains(phrase), "{extra}: {error}");
    }
    for (extra, field) in [
        (
            json!({"spin": {"unpaired": 2, "fixed_moment": false}}),
            "cell.gaussian.spin.fixed_moment",
        ),
        (
            json!({"spin": {"unpaired": 1}}),
            "cell.gaussian.spin.unpaired",
        ),
        (
            json!({"occupations": {"kind": "fermi_dirac"}}),
            "cell.gaussian.occupations.width_ha",
        ),
        (
            json!({"occupations": {"kind": "gaussian", "width_ha": 5.0}}),
            "cell.gaussian.occupations.width_ha",
        ),
        // Methfessel–Paxton names its order, within the engine's range, and
        // no other scheme takes one.
        (
            json!({"occupations": {"kind": "methfessel_paxton", "width_ha": 0.01}}),
            "cell.gaussian.occupations.order",
        ),
        (
            json!({"occupations": {"kind": "methfessel_paxton", "width_ha": 0.01, "order": 5}}),
            "cell.gaussian.occupations.order",
        ),
        (
            json!({"occupations": {"kind": "cold", "width_ha": 0.01, "order": 1}}),
            "cell.gaussian.occupations.order",
        ),
        // Site moments start an unrestricted cycle, one per atom, summing to
        // the moment.
        (
            json!({"initial_moments": [0.5, -0.5, 0.0]}),
            "cell.gaussian.initial_moments",
        ),
        (
            json!({"spin": {"unpaired": 0}, "initial_moments": [0.5, -0.5]}),
            "cell.gaussian.initial_moments",
        ),
        (
            json!({"spin": {"unpaired": 0}, "initial_moments": [0.5, 0.5, 0.0]}),
            "cell.gaussian.initial_moments",
        ),
        (
            json!({"spin": {"unpaired": 0}, "initial_moments": [1.5, -1.5, 0.0]}),
            "cell.gaussian.initial_moments",
        ),
        // A stencil belongs to a gradient job.
        (
            json!({"forces": {"step_bohr": 0.005}}),
            "cell.gaussian.forces",
        ),
    ] {
        let error = refused(&document(&text, "GTO-HF", "", [1, 1, 1], &extra));
        assert_eq!(error.code(), "INVALID_INPUT", "{extra}: {error}");
        assert!(error.to_string().contains(field), "{extra}: {error}");
    }
    let mut open = document(&text, "GTO-HF", "", [1, 1, 1], &json!({}));
    open["mol"]["mult"] = json!(3);
    let error = refused(&open);
    assert!(error.to_string().contains("cell.gaussian.spin"), "{error}");
}

/// **Methfessel–Paxton and cold smearing are the library's cycle.** Order-2
/// Methfessel–Paxton and Marzari–Vanderbilt smearing of 0.01 Ha on the test
/// cell at Γ: `rhf::run` with the engine's `Occupations` arm, and the job's
/// free energy, zero-width estimate, entropy and Fermi level to the bit, the
/// scheme and its order named in the block and in the identity. The
/// zero-width estimate is held to the closed form the scheme's leading power
/// gives, `[E + (p − 1)F]/p` with `p = 2N + 2` and `p = 3`, computed here
/// from the block's own `E` and `F`.
#[test]
fn methfessel_paxton_and_cold_jobs_are_the_library_cycle() {
    use qemicore_gbloch::Occupations;
    let ctx = Ctx::new();
    let text = skew();
    let crystal = crystal(&ctx, &text);
    let cell = Cell::open(&ctx, &crystal, 0, "STO-3G", "def2-universal-JKFIT").expect("cell");
    let gamma = KPoints::new(&ctx, &cell, mesh([1, 1, 1])).expect("mesh");
    for (scheme, given, kind, power) in [
        (
            Occupations::MethfesselPaxton {
                order: 2,
                width: 0.01,
            },
            json!({"kind": "methfessel_paxton", "width_ha": 0.01, "order": 2}),
            "methfessel_paxton",
            6.0,
        ),
        (
            Occupations::Cold { width: 0.01 },
            json!({"kind": "cold", "width_ha": 0.01}),
            "cold",
            3.0,
        ),
    ] {
        let settings = Settings {
            occupations: scheme,
            ..loose_settings()
        };
        let direct = rhf::run(&ctx, &cell, &gamma, &settings).expect("smeared RHF");
        let smeared = direct.smearing.as_ref().expect("the library's smearing");
        let job = document(
            &text,
            "GTO-HF",
            "",
            [1, 1, 1],
            &json!({"occupations": given}),
        );
        let result = run(&job);
        let block = result.gaussian_bloch.as_ref().expect("block");
        let record = block.smearing.as_ref().expect("the smearing block");
        assert_eq!(record.kind, kind);
        assert_eq!(
            record.order,
            match scheme {
                Occupations::MethfesselPaxton { order, .. } => Some(order),
                _ => None,
            }
        );
        assert_eq!(result.energy.total.to_bits(), smeared.energy_free.to_bits());
        assert_eq!(
            record.energy_zero_width_ha.to_bits(),
            smeared.energy_zero_width.to_bits()
        );
        assert_eq!(record.entropy.to_bits(), smeared.entropy.to_bits());
        assert_eq!(
            record.fermi_levels_ha.first().map(|x| x.to_bits()),
            smeared.fermi_levels.first().map(|x| x.to_bits())
        );
        let closed = (record.energy_internal_ha + (power - 1.0) * record.energy_free_ha) / power;
        assert!(
            (record.energy_zero_width_ha - closed).abs() <= 1e-12,
            "{kind}: {} against {closed}",
            record.energy_zero_width_ha
        );
        let canonical = workflow::settings::canonical_spec(&spec(&job)).expect("canonical");
        let written = canonical
            .cell
            .as_ref()
            .and_then(|c| c.gaussian.as_ref())
            .and_then(|g| g.occupations)
            .expect("the smearing is written");
        assert_eq!(written.order, record.order);
        assert_eq!(written.width_ha, Some(0.01));
        assert!(
            result.plan.rationale.contains(&scheme.name().to_string()),
            "{}",
            result.plan.rationale
        );
    }
}

/// **Site moments start the library's unrestricted cycle.** Zero moment per
/// cell from a start that puts `+½` on one hydrogen and `−½` on the other:
/// `uhf::run_from` with those moments, and the job's energy, site moments,
/// spin contamination and `⟨S²⟩` to the bit. The moments the job reports sum
/// to its moment (Mulliken's populations partition it), and `⟨S²⟩` is the
/// closed form `S_z(S_z + 1) + N_k δ` of the block's own `δ` at `S_z = 0`.
#[test]
fn site_moments_start_the_library_unrestricted_cycle() {
    use qemicore_gbloch::uhf::{self, Spin};
    let ctx = Ctx::new();
    let text = skew();
    let crystal = crystal(&ctx, &text);
    let cell = Cell::open(&ctx, &crystal, 0, "STO-3G", "def2-universal-JKFIT").expect("cell");
    let gamma = KPoints::new(&ctx, &cell, mesh([1, 1, 1])).expect("mesh");
    let moments = [0.5, -0.5, 0.0];
    let direct = uhf::run_from(
        &ctx,
        &cell,
        &gamma,
        &loose_settings(),
        Spin::fixed(0),
        &moments,
    )
    .expect("UHF from site moments");
    let result = run(&document(
        &text,
        "GTO-HF",
        "",
        [1, 1, 1],
        &json!({"spin": {"unpaired": 0}, "initial_moments": moments}),
    ));
    let block = result.gaussian_bloch.as_ref().expect("block");
    let record = block.spin.as_ref().expect("the spin block");
    assert_eq!(result.energy.total.to_bits(), direct.energy_total.to_bits());
    assert_eq!(record.initial_moments.as_deref(), Some(&moments[..]));
    assert_eq!(
        record
            .site_moments
            .iter()
            .map(|m| m.to_bits())
            .collect::<Vec<_>>(),
        direct
            .site_moments
            .iter()
            .map(|m| m.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        record.spin_contamination.map(f64::to_bits),
        direct.spin_contamination.map(f64::to_bits)
    );
    assert_eq!(
        record.s_squared.map(f64::to_bits),
        direct.s_squared.map(f64::to_bits)
    );
    let sum: f64 = record.site_moments.iter().sum();
    assert!(
        (sum - record.moment).abs() < 1e-10,
        "{sum} against {}",
        record.moment
    );
    let delta = record.spin_contamination.expect("fixed occupations");
    assert!(
        (record.s_squared.expect("fixed occupations") - delta).abs() < 1e-12,
        "S_z = 0 and N_k = 1: <S^2> = delta"
    );
    // The moments are part of the identity; the core start is another job.
    let core = workflow::plan(
        &spec(&document(
            &text,
            "GTO-HF",
            "",
            [1, 1, 1],
            &json!({"spin": {"unpaired": 0}}),
        )),
        u64::MAX,
    )
    .expect("plan");
    assert_ne!(core.run_id, result.run.id);
}

/// An H₂ molecule in a 6-bohr cubic cell, centred off the origin: two atoms,
/// so the stencil is twelve calculations.
fn hydrogen_box() -> String {
    format!(
        "H2\n{SCALE}\n6 0 0\n0 6 0\n0 0 6\nH\n2\nDirect\n\
         0.25 0.25 0.25\n0.25 0.25 0.483333333333333\n"
    )
}

/// **Finite-difference forces are the library's driver.** `task.prop =
/// "gradient"` on the boxed molecule at Γ, two-point stencil: the job's
/// forces, central differences, net force and evaluations are
/// `qemicore_gbloch::forces::run` with the same method, settings and
/// stencil, to the bit; `gradient` is `−F`, labelled finite-difference. Two
/// independent checks: translational invariance makes the net force zero up
/// to the truncation noise, and the molecule's axis is a symmetry axis of the
/// box, so the forces across it vanish and the two atoms feel opposite forces
/// along it. A convergence left at the engine's default, or looser than the
/// driver's floor, is refused by name.
#[test]
fn finite_difference_forces_are_the_library_driver() {
    use qemicore_gbloch::forces::{self, Method, Stencil};
    let ctx = Ctx::new();
    let text = hydrogen_box();
    let stencil = Stencil {
        step: 5e-3,
        richardson: false,
    };
    let mut job = document(
        &text,
        "GTO-HF",
        "",
        [1, 1, 1],
        &json!({"forces": {"step_bohr": 5e-3, "richardson": false}}),
    );
    job["task"] = json!({"prop": "gradient"});
    let result = run(&job);
    let crystal = crystal(&ctx, &text);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", "def2-universal-JKFIT").expect("cell");
    let gamma = KPoints::new(&ctx, &cell, mesh([1, 1, 1])).expect("mesh");
    let direct =
        forces::run(&ctx, &cell, &gamma, Method::Rhf, &loose_settings(), stencil).expect("forces");
    let block = result
        .gaussian_bloch
        .as_ref()
        .and_then(|b| b.forces.as_ref())
        .expect("the forces block");
    let bits = |v: &[[f64; 3]]| {
        v.iter()
            .flat_map(|f| f.map(f64::to_bits))
            .collect::<Vec<_>>()
    };
    assert_eq!(block.method, "finite-difference");
    assert_eq!(block.differentiated, "energy");
    assert_eq!(bits(&block.forces), bits(&direct.forces));
    assert_eq!(bits(&block.central), bits(&direct.central));
    assert_eq!(block.error_estimate, None);
    assert_eq!(bits(&[block.net_force]), bits(&[direct.net_force]));
    assert_eq!(block.evaluations, direct.evaluations);
    assert_eq!(block.energy_ha.to_bits(), direct.energy.to_bits());
    let gradient = result.gradient.as_ref().expect("the gradient block");
    assert_eq!(gradient.method, "finite-difference");
    assert_eq!(gradient.step, Some(5e-3));
    for (g, f) in gradient.components.iter().zip(&block.forces) {
        assert_eq!(bits(&[*g]), bits(&[f.map(|c| -c)]));
    }
    // Translational invariance, and the axis of the box.
    assert!(
        block.net_force.iter().all(|f| f.abs() < 1e-5),
        "{:?}",
        block.net_force
    );
    for atom in &block.forces {
        assert!(atom[0].abs() < 1e-6 && atom[1].abs() < 1e-6, "{atom:?}");
    }
    assert!(
        (block.forces[0][2] + block.forces[1][2]).abs() < 1e-5,
        "{:?}",
        block.forces
    );
    assert!(block.forces[0][2].abs() > 1e-4, "a stretched bond pulls");

    // The stencil is part of the identity.
    let canonical = workflow::settings::canonical_spec(&spec(&job)).expect("canonical");
    let written = canonical
        .cell
        .as_ref()
        .and_then(|c| c.gaussian.as_ref())
        .and_then(|g| g.forces)
        .expect("the stencil is written");
    assert_eq!(written.step_bohr, Some(5e-3));
    assert_eq!(written.richardson, Some(false));
    let plan = workflow::plan(&spec(&job), u64::MAX).expect("plan");
    let CostEstimate::NotYet { not_yet } = &plan.cost else {
        panic!("a cost: {:?}", plan.cost);
    };
    assert!(not_yet.contains("13 more times"), "{not_yet}");

    // The convergence the driver needs, stated.
    for convergence in [None, Some(1e-7)] {
        let mut loose_job = job.clone();
        match convergence {
            None => {
                loose_job["cell"]["gaussian"]
                    .as_object_mut()
                    .expect("block")
                    .remove("convergence");
            }
            Some(value) => loose_job["cell"]["gaussian"]["convergence"] = json!(value),
        }
        let error = refused(&loose_job);
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(
            error.to_string().contains("cell.gaussian.convergence"),
            "{error}"
        );
    }
}

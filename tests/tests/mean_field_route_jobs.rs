//! SCAN, ωB97M-V, seminumerical exchange and density-weighted screening
//! through the job layer.
//!
//! The methods are validated where they live, in `qemicore-dft` and
//! `qemicore-scf`. What is held here is the wiring: that a `JobSpec` naming
//! one of them reaches it with the grids, the integrals and the controls the
//! job describes, that the numbers it returns are the numbers the result
//! carries, and that every request this build cannot answer with it is
//! refused in words that say so.
//!
//! # The references
//!
//! - **Direct.** Each method called on inputs assembled here from geometry,
//!   with the job's own resolved settings, must return the job's energy to
//!   the bit.
//! - **Finite differences.** The analytic SCAN gradient a job reports,
//!   against the central difference of two SCAN energy jobs.
//! - **Exact exchange.** A seminumerical job against the job of the same
//!   request with the exchange built from the integrals, inside the bracket
//!   the method documents.
//! - **The unscreened build.** A density-screened job at a threshold that
//!   skips nothing, against the integral-direct job of the same request, to
//!   the bit; and at the default threshold, inside its own bound.
//! - **Hartree–Fock.** Two helium atoms do not bind at the Hartree–Fock
//!   level at any separation; a functional with nonlocal correlation binds
//!   them at the van der Waals distance.
//! - **Recorded identities.** The run ids of jobs that name none of these
//!   were computed by a build that predates them; they are pinned here.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare method output to the bit and keep one scenario per function"
)]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::bond_order::BondOrderResult;
use qemicore::common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::cosx;
use qemicore_dft::functional::scan::{self, Scan};
use qemicore_dft::functional::wb97m_v::{self, Wb97mV};
use qemicore_dft::range_separated;
use qemicore_ints::screening::{DEFAULT_THRESHOLD, DensityScreening};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Repulsion, Screening};
use qemicore_mol::Molecule;
use qemicore_scf::fock::FockContribution;
use qemicore_scf::{finite_basis, provider, rhf};
use qemicore_tensor::mean_field::TwoElectron;

const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
const H2: &str = "H 0 0 0\nH 0 0 0.74";
const BOHR: f64 = 0.529_177_210_903;
/// Two hydrogen molecules nine ångström apart.
const PAIR: &str = "H 0 0 0\nH 0 0 0.74\nH 0 0 9.0\nH 0 0 9.74";
/// The charge and multiplicity of the water cation.
const CATION: &str = r#","charge":1,"mult":2"#;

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

/// The refusal a request meets at each entry point: the run, the plan and
/// the canonical document.
fn refusals(spec: &JobSpec) -> [QError; 3] {
    [
        refusal(workflow::execute(&Ctx::new(), spec)),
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

fn molecule(spec: &JobSpec) -> Molecule {
    let format = qemicore::mol::io::Format::classify(&spec.mol.geom).expect("format");
    qemicore::mol::io::parse(&spec.mol.geom, format, spec.mol.charge, spec.mol.mult).expect("mol")
}

/// The finite-basis controls that say what resolved molecular ones say.
fn finite(settings: qemicore_scf::ScfSettings) -> finite_basis::Settings {
    finite_basis::Settings {
        convergence: settings.convergence,
        max_iterations: settings.max_iterations,
        linear_dependency_threshold: settings.linear_dependency_threshold,
        diis_space: settings.diis_space,
        level_shift: qemicore::common::units::Energy::hartree(settings.level_shift),
        second_order: settings.second_order,
        stability: settings.stability,
        ..finite_basis::Settings::default()
    }
}

fn scan(geom: &str, method: &str, extra: &str) -> JobSpec {
    job(
        geom,
        &format!(r#""method":{{"method":"{method}","functional":"SCAN","basis":"STO-3G"}}{extra}"#),
    )
}

/// **A SCAN job is the functional through the ordinary Kohn–Sham driver, to
/// the bit**, on the grid the job layer resolved for it: the floor, since
/// the job named none.
#[test]
fn a_scan_job_is_the_functional_called_directly_to_the_bit() {
    let spec = scan(H2, "RHF", "");
    let result = run(&spec);
    assert_eq!(result.plan.level, "SCAN/STO-3G");

    let ctx = Ctx::new();
    let resolved = workflow::resolve(&spec).expect("resolve");
    let grid = resolved.grid.expect("a functional has a grid");
    assert_eq!(grid.radial, scan::MINIMUM_RADIAL);
    assert_eq!(grid.angular_degree, scan::MINIMUM_ANGULAR_DEGREE);
    let mol = molecule(&spec);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let xc = XcContribution::new(&ctx, &mol, &basis, Box::new(Scan), grid).expect("quadrature");
    let direct = rhf::run_with(
        &ctx,
        &mol,
        &basis,
        &MdEngine::new(),
        resolved.scf,
        Some(&xc as &dyn FockContribution),
    )
    .expect("scf");
    assert_eq!(
        result.energy.total.to_bits(),
        direct.energy_total.to_bits(),
        "{} against {}",
        result.energy.total,
        direct.energy_total
    );
    assert_eq!(result.diag.iterations, direct.iterations);

    // The grid that ran is on the result, with the floor it was held to.
    let record = result.diag.mean_field.as_ref().expect("the route's record");
    let quadrature = record.xc_grid.as_ref().expect("the grid");
    assert_eq!(quadrature.radial, grid.radial);
    assert_eq!(quadrature.angular_degree, grid.angular_degree);
    assert_eq!(quadrature.points, Some(xc.points()));
    assert_eq!(
        quadrature.floor,
        Some((scan::MINIMUM_RADIAL, scan::MINIMUM_ANGULAR_DEGREE))
    );
    assert!(record.interaction.is_none() && record.exchange.is_none());
    // The grid recovers the two electrons.
    assert!((result.diag.xc_electrons.expect("electrons") - 2.0).abs() < 1e-6);
    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(report.contains("Exchange-correlation grid"), "{report}");
    assert!(report.contains("(350, 29)"), "{report}");
}

/// **The grid of a SCAN job is resolved, then hashed.** No grid resolves to
/// the floor and is written back; the floor spelled out is the same job; a
/// named level is below the floor and is refused with the spelling that
/// reaches it; a finer explicit grid is taken as given and is another job.
#[test]
fn a_scan_job_resolves_its_grid_to_the_floor_and_refuses_a_named_level() {
    let bare = scan(H2, "RHF", "");
    let document = canonical(&bare);
    assert_eq!(document["method"]["functional"], "SCAN");
    assert_eq!(document["engine"]["grid"]["radial"], 350);
    assert_eq!(document["engine"]["grid"]["angular_degree"], 29);
    let spelled = scan(
        H2,
        "RHF",
        r#","engine":{"grid":{"radial":350,"angular_degree":29}}"#,
    );
    assert_eq!(id(&bare), id(&spelled));
    // Two spellings of the name are one job.
    let lower = job(
        H2,
        r#""method":{"method":"RHF","functional":"scan","basis":"STO-3G"}"#,
    );
    assert_eq!(id(&bare), id(&lower));
    let finer = scan(
        H2,
        "RHF",
        r#","engine":{"grid":{"radial":400,"angular_degree":35}}"#,
    );
    assert_ne!(id(&bare), id(&finer));
    assert_eq!(canonical(&finer)["engine"]["grid"]["radial"], 400);

    for grid in [
        r#"{"preset":"coarse"}"#,
        r#"{"preset":"medium"}"#,
        r#"{"preset":"fine"}"#,
        r#"{"radial":349,"angular_degree":29}"#,
        r#"{"radial":350,"angular_degree":27}"#,
    ] {
        let spec = scan(H2, "RHF", &format!(r#","engine":{{"grid":{grid}}}"#));
        for error in refusals(&spec) {
            assert_eq!(error.code(), "INVALID_INPUT", "{grid}: {error}");
            let text = error.to_string();
            assert!(text.contains("engine.grid"), "{grid}: {text}");
            assert!(
                text.contains("350") && text.contains("29"),
                "{grid}: {text}"
            );
            assert!(
                text.contains(r#"{"radial": 350, "angular_degree": 29}"#),
                "{grid}: {text}"
            );
        }
    }
}

/// **The analytic SCAN gradient of a job is the derivative of its energy**:
/// against the central difference of two energy jobs along the bond.
#[test]
fn a_scan_gradient_job_agrees_with_finite_differences_of_energy_jobs() {
    let result = run(&scan(H2, "RHF", r#","task":{"prop":"gradient"}"#));
    let gradient = result.gradient.as_ref().expect("gradient");
    assert_eq!(gradient.method, "analytic");
    let step = 0.004;
    let displaced = |shift: f64| {
        let geom = format!("H 0 0 0\nH 0 0 {:.6}", 0.74 + shift);
        run(&scan(&geom, "RHF", "")).energy.total
    };
    let numeric = (displaced(step) - displaced(-step)) / (2.0 * step / BOHR);
    let analytic = gradient.components[1][2];
    assert!(
        (analytic - numeric).abs() < 2e-5,
        "analytic {analytic} against finite difference {numeric}"
    );
    // The two atoms pull against each other.
    assert!((gradient.components[0][2] + analytic).abs() < 1e-6);
    assert!(analytic.abs() > 1e-3, "the bond is not at its SCAN minimum");
}

/// **What SCAN has no kernel for is refused from the door, by name.**
#[test]
fn what_scan_cannot_answer_is_refused_by_name_from_every_entry_point() {
    for (method, extra, needle) in [
        // Frequencies, saddle searches and reaction paths run on a closed
        // shell from a Hessian of central differences of the analytic
        // gradient; what needs the kernel, and the open shell, are refused.
        (
            "RHF",
            r#","task":{"prop":"frequencies"},"engine":{"ir_response":"analytic"}"#,
            "analytic IR",
        ),
        (
            "RHF",
            r#","task":{"prop":"frequencies"},"engine":{"raman_step":0.01}"#,
            "Raman",
        ),
        (
            "RHF",
            r#","task":{"prop":"saddle"},"engine":{"hessian_response":"analytic"}"#,
            "analytic Hessian",
        ),
        ("UHF", r#","task":{"prop":"frequencies"}"#, "unrestricted"),
        ("RHF", r#","task":{"prop":"anharmonic"}"#, "anharmonic"),
        (
            "RHF",
            r#","task":{"prop":"polarizability"}"#,
            "polarizability",
        ),
        (
            "RHF",
            r#","task":{"prop":"hyperpolarizability"}"#,
            "hyperpolarizability",
        ),
        ("RHF", r#","task":{"prop":"excitations"}"#, "excitations"),
        (
            "RHF",
            r#","engine":{"exchange":"seminumerical"}"#,
            "meta-GGA",
        ),
        (
            "RHF",
            r#","engine":{"screening":"density","fock":"direct"}"#,
            "meta-GGA",
        ),
        ("X2C-RKS", "", "X2C"),
        ("ROHF", "", "ROHF"),
    ] {
        for error in refusals(&scan(H2, method, extra)) {
            let text = error.to_string();
            assert_eq!(error.code(), "UNSUPPORTED", "{method} {extra}: {text}");
            assert!(text.contains("SCAN"), "{method} {extra}: {text}");
            assert!(text.contains(needle), "{method} {extra}: {text}");
        }
    }
}

fn wb97m_v(geom: &str, extra: &str) -> JobSpec {
    job(
        geom,
        &format!(r#""method":{{"method":"RHF","functional":"wB97M-V","basis":"STO-3G"}}{extra}"#),
    )
}

/// **An ωB97M-V job is the range-separated driver called directly, to the
/// bit**, with the parameters and both grids of the canonical document.
#[test]
fn a_wb97m_v_job_is_the_method_called_directly_to_the_bit() {
    let spec = wb97m_v(H2, "");
    let result = run(&spec);
    assert_eq!(result.plan.level, "wB97M-V/STO-3G");

    let ctx = Ctx::new();
    let resolved = workflow::resolve(&spec).expect("resolve");
    let grid = resolved.grid.expect("grid");
    assert_eq!(grid.radial, wb97m_v::MINIMUM_RADIAL.max(grid.radial));
    assert!(grid.angular_degree >= wb97m_v::MINIMUM_ANGULAR_DEGREE);
    let mol = molecule(&spec);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let direct = range_separated::run_molecular(
        &ctx,
        Box::new(Wb97mV),
        &range_separated::Job {
            mol: &mol,
            basis: &basis,
            grid,
            nonlocal_grid: range_separated::NONLOCAL_GRID,
            integrals: range_separated::Integrals::Dense,
            screening: Screening::default(),
            reference: range_separated::Reference::Restricted,
            scf: finite(resolved.scf),
            guess: None,
        },
        resolved.scf.guess,
    )
    .expect("the method");
    assert_eq!(
        result.energy.total.to_bits(),
        direct.outcome.energy_total.to_bits(),
        "{} against {}",
        result.energy.total,
        direct.outcome.energy_total
    );

    // The parameters, the nonlocal energy and both grids are on the result.
    let record = result.diag.mean_field.as_ref().expect("the route's record");
    let split = record.range_separation.as_ref().expect("the split");
    assert_eq!(split.omega, wb97m_v::OMEGA);
    assert_eq!(
        split.short_range_exchange,
        wb97m_v::SHORT_RANGE_EXACT_EXCHANGE
    );
    assert_eq!(
        split.long_range_exchange,
        wb97m_v::LONG_RANGE_EXACT_EXCHANGE
    );
    assert!(split.reassembly_deviation < 1e-8, "{split:?}");
    let nonlocal = record.nonlocal.as_ref().expect("the nonlocal correlation");
    assert_eq!((nonlocal.b, nonlocal.c), (wb97m_v::VV10_B, wb97m_v::VV10_C));
    assert_eq!(
        nonlocal.energy.to_bits(),
        direct.outcome.evaluation.nonlocal.to_bits()
    );
    assert_eq!(nonlocal.grid.points, Some(direct.outcome.nonlocal_points));
    assert_eq!(nonlocal.grid.radial, range_separated::NONLOCAL_GRID.radial);
    let quadrature = record.xc_grid.as_ref().expect("the grid");
    assert_eq!(quadrature.points, Some(direct.outcome.points));
    assert_eq!(
        record.interaction.as_deref(),
        Some(direct.provider.identity.as_str())
    );
    assert!(record.second_order.is_some());
    // What the route does not estimate is listed, not hidden.
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|entry| entry.contains("nonlocal correlation")),
        "{:?}",
        result.unc.omitted
    );

    // The functional's own constants are in the canonical document, with
    // both grids; every spelling is one job; another nonlocal grid is
    // another job; a parameter that is not the functional's is refused.
    let document = canonical(&spec);
    let block = &document["method"]["range_separated"];
    assert_eq!(block["omega"], wb97m_v::OMEGA);
    assert_eq!(
        block["short_range_exchange"],
        wb97m_v::SHORT_RANGE_EXACT_EXCHANGE
    );
    assert_eq!(
        block["long_range_exchange"],
        wb97m_v::LONG_RANGE_EXACT_EXCHANGE
    );
    assert_eq!(block["vv10_b"], wb97m_v::VV10_B);
    assert_eq!(block["vv10_c"], wb97m_v::VV10_C);
    assert_eq!(block["nonlocal_grid"]["radial"], 75);
    assert_eq!(document["method"]["functional"], "wB97M-V");
    assert!(
        document["engine"]["grid"]["radial"]
            .as_u64()
            .expect("radial")
            >= 75
    );
    for spelling in ["wb97m-v", "WB97MV", "ωB97M-V"] {
        let other = job(
            H2,
            &format!(r#""method":{{"method":"RHF","functional":"{spelling}","basis":"STO-3G"}}"#),
        );
        assert_eq!(id(&other), id(&spec), "{spelling}");
    }
    let spelled = job(
        H2,
        r#""method":{"method":"RHF","functional":"wB97M-V","basis":"STO-3G","range_separated":{"omega":0.3,"vv10_b":6.0,"nonlocal_grid":{"radial":75,"angular_degree":29,"prune":true}}}"#,
    );
    assert_eq!(id(&spelled), id(&spec));
    let coarser = job(
        H2,
        r#""method":{"method":"RHF","functional":"wB97M-V","basis":"STO-3G","range_separated":{"nonlocal_grid":{"radial":50,"angular_degree":23}}}"#,
    );
    assert_ne!(id(&coarser), id(&spec));
    let other = job(
        H2,
        r#""method":{"method":"RHF","functional":"wB97M-V","basis":"STO-3G","range_separated":{"omega":0.2}}"#,
    );
    for error in refusals(&other) {
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(error.to_string().contains("method.range_separated.omega"));
    }
}

/// **Two helium atoms: bound by ωB97M-V, not by Hartree–Fock.** At the van
/// der Waals distance against far apart, the functional with nonlocal
/// correlation lowers the energy and its nonlocal term is what does it;
/// Hartree–Fock, which has no dispersion, does not bind at any distance.
/// The signs only: the basis is minimal and the grids are the floor.
#[test]
fn a_wb97m_v_job_binds_two_helium_atoms_where_hartree_fock_does_not() {
    let dimer = |functional: &str, separation: f64| {
        run(&job(
            &format!("He 0 0 0\nHe 0 0 {separation}"),
            &format!(r#""method":{{"method":"RHF"{functional},"basis":"STO-3G"}}"#),
        ))
    };
    let (near, far) = (3.0, 8.0);
    let nonlocal = |result: &CalcResult| {
        result
            .diag
            .mean_field
            .as_ref()
            .and_then(|record| record.nonlocal.as_ref())
            .expect("nonlocal")
            .energy
    };
    let bound = dimer(r#","functional":"wB97M-V""#, near);
    let apart = dimer(r#","functional":"wB97M-V""#, far);
    let binding = bound.energy.total - apart.energy.total;
    let dispersion = nonlocal(&bound) - nonlocal(&apart);
    println!("wB97M-V: E({near}) - E({far}) = {binding:e}; nonlocal part {dispersion:e}");
    assert!(binding < 0.0, "{binding:e}");
    assert!(dispersion < 0.0, "{dispersion:e}");
    let hartree_fock = dimer("", near).energy.total - dimer("", far).energy.total;
    println!("HF: E({near}) - E({far}) = {hartree_fock:e}");
    assert!(hartree_fock >= 0.0, "{hartree_fock:e}");
    // PBE is not the contrast: measured here it lowers the energy by
    // 2.2e-5 Eh at this distance, the spurious exchange binding of rare-gas
    // dimers that functional is known for, against 2.9e-5 for ωB97M-V and
    // +6.0e-6 for Hartree–Fock. Hartree–Fock is the method that cannot bind.
}

/// The bond orders of a result, by atom pair.
fn bond_orders(result: &CalcResult) -> Vec<([usize; 2], f64, f64)> {
    match result.props.as_ref().and_then(|p| p.bond_orders.as_ref()) {
        Some(BondOrderResult::Computed { data }) => data
            .pairs
            .iter()
            .map(|pair| (pair.atoms, pair.mayer, pair.wiberg_lowdin))
            .collect(),
        other => panic!("no bond orders: {other:?}"),
    }
}

/// **The density analyses and exports run on the supplied-interaction
/// routes**, through the native route's own code: bond orders, Hirshfeld and
/// CM5 charges and the molden file of an ωB97M-V state, restricted and
/// unrestricted, each physically sensible and under the plan's memory; and,
/// as the wiring's proof to the bit, a density-screened job at a threshold
/// that skips nothing reports the integral-direct job's analyses exactly.
#[test]
fn the_density_analyses_and_exports_run_on_the_supplied_routes() {
    const ANALYSES: &str = r#","task":{"prop":"energy","bond_orders":true,"charges":"cm5","molden":true,"fchk":true,"cubes":["density"]}"#;
    for open in [false, true] {
        let mut spec = wb97m_v(WATER, ANALYSES);
        if open {
            spec.mol.charge = 1;
            spec.mol.mult = 2;
            spec.method.method = "UHF".into();
        }
        let plan = workflow::plan(&spec, u64::MAX).expect("plan");
        let ctx = Ctx::new().with_memory_limit(plan.memory.required_bytes);
        let (result, exports) = workflow::execute_with_exports(&ctx, &spec).expect("the job runs");
        assert!(result.error.is_none(), "{:?}", result.error);
        assert_eq!(ctx.memory().used(), 0);

        let pairs = bond_orders(&result);
        let (oh, hh): (Vec<_>, Vec<_>) = pairs.iter().partition(|(atoms, ..)| atoms[0] == 0);
        for (atoms, mayer, wiberg) in &oh {
            println!("wB97M-V {open}: O-H {atoms:?} Mayer {mayer:.4} Wiberg {wiberg:.4}");
            let range = if open { 0.5..1.2 } else { 0.8..1.2 };
            assert!(range.contains(mayer), "{atoms:?} {mayer}");
            assert!(range.contains(wiberg), "{atoms:?} {wiberg}");
        }
        assert_eq!(oh.len(), 2);
        assert!((oh[0].1 - oh[1].1).abs() < 1e-6, "symmetric O-H");
        assert!(hh.iter().all(|(_, mayer, _)| mayer.abs() < 0.1), "{hh:?}");

        let partition = result
            .props
            .as_ref()
            .and_then(|p| p.hirshfeld.as_ref())
            .expect("the partition");
        assert_eq!(partition.scheme, "cm5");
        let cm5 = partition.cm5.as_ref().expect("cm5");
        println!(
            "wB97M-V {open}: Hirshfeld {:?} CM5 {cm5:?}",
            partition.charges
        );
        let total = f64::from(spec.mol.charge);
        assert!((cm5.iter().sum::<f64>() - total).abs() < 1e-3, "{cm5:?}");
        assert!((partition.charges.iter().sum::<f64>() - total).abs() < 1e-2);
        assert!(cm5[1] > 0.0 && (cm5[1] - cm5[2]).abs() < 1e-6, "{cm5:?}");
        if !open {
            assert!(cm5[0] < 0.0, "{cm5:?}");
            assert!(cm5[0] < partition.charges[0], "CM5 is the larger magnitude");
        }

        let molden = exports.molden.expect("the molden file");
        assert!(molden.contains("[MO]"), "{molden}");
        let spins = molden.matches("Spin=").count();
        let beta = molden.matches("Beta").count();
        assert_eq!(beta > 0, open, "{spins} sets");
        let fchk = exports.fchk.expect("the checkpoint");
        assert!(fchk.contains("Alpha MO coefficients"), "{fchk}");
        assert_eq!(fchk.contains("Beta MO coefficients"), open);
        assert_eq!(exports.cubes.len(), 1);
        assert!(result.diag.mean_field.is_some());
    }

    // The screened route at a threshold that skips nothing is the direct job.
    let analyses = r#","task":{"prop":"energy","bond_orders":true,"charges":"hirshfeld"}"#;
    let screened = run(&job(
        WATER,
        &format!(
            r#""method":{{"method":"RHF","basis":"STO-3G"}},"engine":{{"screening":"density","screening_threshold":1e-300,"fock":"direct"}}{analyses}"#
        ),
    ));
    let direct = run(&job(
        WATER,
        &format!(
            r#""method":{{"method":"RHF","basis":"STO-3G"}},"engine":{{"fock":"direct"}}{analyses}"#
        ),
    ));
    assert_eq!(
        screened.energy.total.to_bits(),
        direct.energy.total.to_bits()
    );
    let bits = |r: &CalcResult| {
        let p = r.props.as_ref().expect("props");
        (
            bond_orders(r)
                .iter()
                .map(|(a, m, w)| (*a, m.to_bits(), w.to_bits()))
                .collect::<Vec<_>>(),
            p.hirshfeld
                .as_ref()
                .expect("hirshfeld")
                .charges
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
        )
    };
    assert_eq!(bits(&screened), bits(&direct));
}

/// **Everything but the energy is refused for ωB97M-V, by name.**
#[test]
fn what_wb97m_v_cannot_answer_is_refused_by_name_from_every_entry_point() {
    for (extra, needle) in [
        (r#","task":{"prop":"gradient"}"#, "task.prop"),
        (r#","task":{"prop":"optimize"}"#, "task.prop"),
        (r#","task":{"prop":"frequencies"}"#, "task.prop"),
        (r#","task":{"prop":"polarizability"}"#, "task.prop"),
        (r#","task":{"prop":"excitations"}"#, "wB97M-V"),
        (r#","engine":{"fock":"df"}"#, "engine.fock"),
        (
            r#","engine":{"exchange":"seminumerical"}"#,
            "engine.exchange",
        ),
        (
            r#","engine":{"screening":"density","fock":"direct"}"#,
            "engine.screening",
        ),
        (r#","task":{"localize":"boys"}"#, "task.localize"),
        (r#","task":{"irreps":true}"#, "task.irreps"),
    ] {
        for error in refusals(&wb97m_v(H2, extra)) {
            let text = error.to_string();
            assert_eq!(error.code(), "UNSUPPORTED", "{extra}: {text}");
            assert!(text.contains(needle), "{extra}: {text}");
        }
    }
}

fn hf(basis: &str, engine: &str) -> JobSpec {
    job(
        WATER,
        &format!(r#""method":{{"method":"RHF","basis":"{basis}"}},"engine":{{{engine}}}"#),
    )
}

/// **A seminumerical job is the chain-of-spheres driver called directly, to
/// the bit**, with the exact Coulomb build the job's `engine.fock` names.
#[test]
fn a_seminumerical_job_is_the_method_called_directly_to_the_bit() {
    let spec = hf("6-31G", r#""exchange":"seminumerical","fock":"dense""#);
    let result = run(&spec);

    let ctx = Ctx::new();
    let resolved = workflow::resolve(&spec).expect("resolve");
    let mol = molecule(&spec);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let dense = Repulsion::Dense(
        MdEngine::new()
            .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
            .expect("integrals"),
    );
    let level = cosx::GridLevel::default();
    let check = level.finer().expect("a finer level");
    let direct = cosx::run_molecular(
        &ctx,
        &cosx::Job {
            mol: &mol,
            basis: &basis,
            coulomb: &dense as &dyn TwoElectron<Value = f64>,
            xc: None,
            xc_workspace_bytes: 0,
            reference: cosx::Reference::Restricted,
            exchange: cosx::Settings {
                level,
                fitting: cosx::Fitting::default(),
                screening: qemicore_ints::seminumerical_k::PairScreening::default(),
            },
            check: Some(check),
            scf: finite(resolved.scf),
            guess: None,
        },
        cosx::Molecular {
            guess: resolved.scf.guess,
            coulomb: "dense",
        },
    )
    .expect("the method");
    assert_eq!(
        result.energy.total.to_bits(),
        direct.outcome.energy_total.to_bits(),
        "{} against {}",
        result.energy.total,
        direct.outcome.energy_total
    );

    // The record: level, points, the check level and the measured change.
    let record = result.diag.mean_field.as_ref().expect("the route's record");
    let exchange = record.exchange.as_ref().expect("exchange");
    assert_eq!(exchange.grid_level, cosx::DEFAULT_LEVEL);
    assert_eq!(exchange.points, direct.outcome.points);
    assert_eq!(exchange.fitting, "overlap");
    assert_eq!(exchange.coulomb, "dense");
    assert_eq!(exchange.check_level, check.number());
    assert_eq!(
        exchange.grid_change.to_bits(),
        direct.outcome.grid.change.to_bits()
    );
    assert!(
        exchange
            .grid_change_label
            .contains("a measurement, not a bound")
    );
    assert!(exchange.grid_change_label.contains("7 of 10"));
    // The measured change is a numeric term of the budget under the
    // method's own label, and what it does not cover is listed.
    let term = result
        .unc
        .terms
        .iter()
        .find(|term| {
            term.kind == TermKind::Numeric
                && term
                    .source
                    .as_deref()
                    .is_some_and(|s| s.contains("seminumerical exchange"))
        })
        .expect("the grid term");
    assert_eq!(term.plus.to_bits(), exchange.grid_change.abs().to_bits());
    assert_eq!(term.basis, ConfidenceBasis::Heuristic);
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|entry| entry.contains("seminumerical-exchange quadrature error"))
    );

    // Against the same job with the exchange from the integrals: inside the
    // 100 micro-Hartree per atom the method documents for this level.
    let exact = run(&hf("6-31G", r#""fock":"dense""#));
    let error = result.energy.total - exact.energy.total;
    println!("COSX - exact, water/6-31G RHF: {error:e} Eh");
    assert!(error.abs() > 1e-9, "the two builds are different builds");
    assert!(error.abs() < 3.0 * 100e-6, "{error:e}");
    // The default populations are those of a converged state.
    assert!(result.props.is_some());
    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(report.contains("Seminumerical exchange"), "{report}");
}

/// **RIJCOSX and a hybrid functional**: a fitted Coulomb matrix beside the
/// seminumerical exchange, with both approximations in the budget, and a
/// hybrid Kohn–Sham job, each inside the method's bracket of the job of the
/// same request with every integral exact.
#[test]
fn rijcosx_and_a_hybrid_run_inside_the_documented_bracket() {
    let fitted = run(&hf("6-31G", r#""exchange":"seminumerical","fock":"df""#));
    let exact = run(&hf("6-31G", r#""fock":"dense""#));
    let error = fitted.energy.total - exact.energy.total;
    println!("RIJCOSX - exact, water/6-31G RHF: {error:e} Eh");
    // The grid's bracket and the fit's own budgeted error, per atom.
    assert!(
        error.abs() < 3.0 * (100e-6 + qemicore_scf::driver::FITTING_ERROR_PER_ATOM),
        "{error:e}"
    );
    let exchange = fitted
        .diag
        .mean_field
        .as_ref()
        .and_then(|record| record.exchange.as_ref())
        .expect("exchange");
    assert!(exchange.coulomb.contains("density-fitted"), "{exchange:?}");
    let fit = fitted.fitting.as_ref().expect("the fit of J is reported");
    assert_eq!(fit.auxiliary, "def2-universal-JKFIT");
    assert!(
        fitted
            .unc
            .terms
            .iter()
            .any(|term| term.kind == TermKind::Factorization)
    );
    assert_eq!(
        canonical(&hf("6-31G", r#""exchange":"seminumerical","fock":"df""#))["engine"]["fock"],
        "df"
    );

    let hybrid = |engine: &str| {
        run(&job(
            WATER,
            &format!(
                r#""method":{{"method":"RHF","functional":"B3LYP","basis":"6-31G"}},"engine":{{{engine}}}"#
            ),
        ))
    };
    let grid = hybrid(r#""exchange":"seminumerical","fock":"dense""#);
    let integrals = hybrid(r#""fock":"dense""#);
    let error = grid.energy.total - integrals.energy.total;
    println!("COSX - exact, water/6-31G B3LYP: {error:e} Eh");
    assert!(
        error.abs() > 1e-10 && error.abs() < 3.0 * 100e-6,
        "{error:e}"
    );
    let exchange = grid
        .diag
        .mean_field
        .as_ref()
        .and_then(|record| record.exchange.as_ref())
        .expect("exchange");
    assert!((exchange.exact_exchange - 0.2).abs() < 1e-12);
    assert!(grid.diag.xc_electrons.is_some());
}

/// **A density-screened job is the screened driver called directly, to the
/// bit; at a threshold that skips nothing it is the integral-direct job, to
/// the bit; and at the default it lies inside its own bound.**
#[test]
fn a_screened_job_is_the_method_the_direct_job_in_the_limit_and_inside_its_bound() {
    let spec = hf("STO-3G", r#""screening":"density","fock":"direct""#);
    let result = run(&spec);

    let ctx = Ctx::new();
    let resolved = workflow::resolve(&spec).expect("resolve");
    let mol = molecule(&spec);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let direct = provider::screened::run_rhf(
        &ctx,
        &mol,
        &basis,
        &MdEngine::new(),
        provider::molecular_settings(finite(resolved.scf), resolved.scf.guess),
        DensityScreening {
            threshold: DEFAULT_THRESHOLD,
        },
        None,
    )
    .expect("the method");
    assert_eq!(
        result.energy.total.to_bits(),
        direct.outcome.scf.energy_total.to_bits()
    );

    // The ledger and the bound, labelled a bound.
    let record = result.diag.mean_field.as_ref().expect("the route's record");
    let screening = record.screening.as_ref().expect("screening");
    assert_eq!(screening.threshold, DEFAULT_THRESHOLD);
    assert_eq!(screening.builds, direct.screening.ledger.builds);
    assert_eq!(
        screening.quartets_tested,
        direct.screening.ledger.counts.quartets
    );
    assert!(screening.quartets_evaluated <= screening.quartets_tested);
    assert_eq!(
        screening.energy_bound.to_bits(),
        direct.screening.energy_bound.to_bits()
    );
    assert!(
        screening
            .energy_bound_label
            .contains("a bound, not an estimate")
    );
    let term = result
        .unc
        .terms
        .iter()
        .find(|term| {
            term.source
                .as_deref()
                .is_some_and(|s| s.contains("density-weighted Schwarz screening"))
        })
        .expect("the bound's term");
    assert_eq!(term.basis, ConfidenceBasis::Bound);
    assert_eq!(term.plus.to_bits(), screening.energy_bound.to_bits());

    // The unscreened integral-direct job of the same request.
    let unscreened = run(&hf("STO-3G", r#""fock":"direct""#));
    let error = (result.energy.total - unscreened.energy.total).abs();
    assert!(error <= screening.energy_bound + 1e-12, "{error:e}");

    // Two hydrogen molecules far apart, where the screening has quartets to
    // skip: fewer are evaluated than tested, the bound is not zero, and the
    // energy lies inside it of the unscreened job's.
    let far = |engine: &str| {
        run(&job(
            PAIR,
            &format!(r#""method":{{"method":"RHF","basis":"6-31G"}},"engine":{{{engine}}}"#),
        ))
    };
    let screened = far(r#""screening":"density","fock":"direct""#);
    let exact = far(r#""fock":"direct""#);
    let ledger = screened
        .diag
        .mean_field
        .as_ref()
        .and_then(|record| record.screening.as_ref())
        .expect("screening");
    let error = (screened.energy.total - exact.energy.total).abs();
    println!(
        "screened - direct at {DEFAULT_THRESHOLD:e}: {error:e} Eh, bound {:e}; {} of {} quartets \
         evaluated",
        ledger.energy_bound, ledger.quartets_evaluated, ledger.quartets_tested
    );
    assert!(ledger.quartets_evaluated < ledger.quartets_tested);
    assert!(ledger.energy_bound > 0.0);
    assert!(error <= ledger.energy_bound + 1e-10, "{error:e}");

    // A threshold that skips nothing.
    let limit = run(&hf(
        "STO-3G",
        r#""screening":"density","screening_threshold":1e-300,"fock":"direct""#,
    ));
    assert_eq!(
        limit.energy.total.to_bits(),
        unscreened.energy.total.to_bits(),
        "{} against {}",
        limit.energy.total,
        unscreened.energy.total
    );
    assert_eq!(limit.diag.iterations, unscreened.diag.iterations);
    let skipped = limit
        .diag
        .mean_field
        .as_ref()
        .and_then(|record| record.screening.as_ref())
        .expect("screening");
    assert_eq!(skipped.energy_bound, 0.0);
    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(report.contains("Density-weighted screening"), "{report}");
}

/// **The two engine routes compute the energy and nothing else**, and a
/// control with no route to read it is refused by field.
#[test]
fn what_the_engine_routes_cannot_answer_is_refused_by_name_from_every_entry_point() {
    const SEMI: &str = r#""exchange":"seminumerical""#;
    const SCREEN: &str = r#""screening":"density","fock":"direct""#;
    for (method, engine, task, code, needle) in [
        (
            "RHF",
            SEMI,
            r#","task":{"prop":"gradient"}"#,
            "UNSUPPORTED",
            "seminumerical",
        ),
        (
            "RHF",
            SEMI,
            r#","task":{"prop":"optimize"}"#,
            "UNSUPPORTED",
            "seminumerical",
        ),
        (
            "RHF",
            SEMI,
            r#","task":{"prop":"frequencies"}"#,
            "UNSUPPORTED",
            "seminumerical",
        ),
        (
            "RHF",
            SEMI,
            r#","task":{"prop":"polarizability"}"#,
            "UNSUPPORTED",
            "seminumerical",
        ),
        (
            "RHF",
            SCREEN,
            r#","task":{"prop":"gradient"}"#,
            "UNSUPPORTED",
            "density-weighted",
        ),
        (
            "RHF",
            SCREEN,
            r#","task":{"prop":"frequencies"}"#,
            "UNSUPPORTED",
            "density-weighted",
        ),
        (
            "RHF",
            SEMI,
            r#","task":{"irreps":true}"#,
            "UNSUPPORTED",
            "task.irreps",
        ),
        (
            "RHF",
            SCREEN,
            r#","task":{"localize":"boys"}"#,
            "UNSUPPORTED",
            "task.localize",
        ),
        ("MP2", SEMI, "", "UNSUPPORTED", "method.method"),
        ("ROHF", SCREEN, "", "UNSUPPORTED", "ROHF"),
        (
            "RHF",
            r#""screening":"density""#,
            "",
            "UNSUPPORTED",
            "engine.fock",
        ),
        (
            "RHF",
            r#""screening":"density","fock":"df""#,
            "",
            "UNSUPPORTED",
            "engine.fock",
        ),
        (
            "RHF",
            r#""exchange":"seminumerical","screening":"density","fock":"direct""#,
            "",
            "UNSUPPORTED",
            "engine.screening",
        ),
        (
            "RHF",
            r#""exchange":"cosx""#,
            "",
            "INVALID_INPUT",
            "engine.exchange",
        ),
        (
            "RHF",
            r#""exchange_grid":3"#,
            "",
            "INVALID_INPUT",
            "engine.exchange_grid",
        ),
        (
            "RHF",
            r#""exchange":"seminumerical","exchange_grid":6"#,
            "",
            "INVALID_INPUT",
            "engine.exchange_grid",
        ),
        (
            "RHF",
            r#""exchange":"seminumerical","exchange_fitting":"density""#,
            "",
            "INVALID_INPUT",
            "engine.exchange_fitting",
        ),
        (
            "RHF",
            r#""exchange":"seminumerical","exchange_grid":3,"exchange_grid_check":3"#,
            "",
            "INVALID_INPUT",
            "engine.exchange_grid_check",
        ),
        (
            "RHF",
            r#""screening_threshold":1e-9"#,
            "",
            "INVALID_INPUT",
            "engine.screening_threshold",
        ),
        (
            "RHF",
            r#""screening":"density","fock":"direct","screening_threshold":0.0"#,
            "",
            "INVALID_INPUT",
            "engine.screening_threshold",
        ),
    ] {
        let spec = job(
            WATER,
            &format!(
                r#""method":{{"method":"{method}","basis":"STO-3G"}},"engine":{{{engine}}}{task}"#
            ),
        );
        for error in refusals(&spec) {
            let text = error.to_string();
            assert_eq!(error.code(), code, "{method} {engine} {task}: {text}");
            assert!(text.contains(needle), "{method} {engine} {task}: {text}");
        }
    }
    // A pure functional has no exchange for the grid to build.
    let pure = job(
        WATER,
        r#""method":{"method":"RHF","functional":"PBE","basis":"STO-3G"},"engine":{"exchange":"seminumerical"}"#,
    );
    for error in refusals(&pure) {
        assert_eq!(error.code(), "UNSUPPORTED");
        assert!(error.to_string().contains("pure functional PBE"), "{error}");
    }
}

/// **Identity.** A job that names none of these keeps the run id it had
/// before they existed and gains no key; one that does records its resolved
/// controls, so a default spelled out is the default and every control is
/// part of the id.
#[test]
fn existing_run_ids_are_unchanged_and_the_controls_are_part_of_the_identity() {
    // Recorded with a build that predates these routes.
    let water = |method: &str, extra: &str, engine: &str, mol: &str| {
        JobSpec::from_json(&format!(
            r#"{{"mol":{{"geom":{geom}{mol}}},"method":{{"method":"{method}"{extra},"basis":"STO-3G"}},"engine":{{{engine}}}}}"#,
            geom = serde_json::to_string(WATER).expect("geometry"),
        ))
        .expect("job")
    };
    for (spec, recorded) in vec![
        (
            JobSpec::from_json(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"}}"#).expect("job"),
            "4763de7f",
        ),
        (water("RHF", r#","functional":"PBE""#, "", ""), "cecfdf8e"),
        (water("RHF", r#","functional":"B3LYP""#, "", ""), "08d6ad4f"),
        (water("RHF", r#","functional":"PBE0""#, "", ""), "9e6c0f8d"),
        (
            water(
                "RHF",
                r#","functional":"PBE0""#,
                r#""grid":{"preset":"fine"}"#,
                "",
            ),
            "1af714c9",
        ),
        (
            water("UHF", r#","functional":"PBE""#, "", CATION),
            "09c6b74e",
        ),
        (water("RHF", "", r#""fock":"direct""#, ""), "61a3e21e"),
        (water("RHF", "", r#""fock":"df""#, ""), "52a5f995"),
        (water("UHF", "", "", CATION), "4c84f320"),
    ] {
        assert_eq!(id(&spec), recorded, "{}", spec.to_json().expect("json"));
        let document = canonical(&spec);
        for key in [
            "exchange",
            "exchange_grid",
            "exchange_fitting",
            "exchange_grid_check",
            "screening",
            "screening_threshold",
        ] {
            assert!(document["engine"].get(key).is_none(), "{key}");
        }
        assert!(document["method"].get("range_separated").is_none());
    }

    // Seminumerical exchange: resolved and written back, all four.
    let bare = hf("STO-3G", r#""exchange":"seminumerical""#);
    let document = canonical(&bare);
    assert_eq!(document["engine"]["exchange"], "seminumerical");
    assert_eq!(document["engine"]["exchange_grid"], cosx::DEFAULT_LEVEL);
    assert_eq!(document["engine"]["exchange_fitting"], "overlap");
    assert_eq!(
        document["engine"]["exchange_grid_check"],
        cosx::DEFAULT_LEVEL + 1
    );
    assert_eq!(
        id(&hf(
            "STO-3G",
            r#""exchange":"seminumerical","exchange_grid":2,"exchange_fitting":"overlap","exchange_grid_check":3"#
        )),
        id(&bare)
    );
    let exact = id(&hf("STO-3G", ""));
    let mut seen = vec![exact, id(&bare)];
    for engine in [
        r#""exchange":"seminumerical","exchange_grid":3"#,
        r#""exchange":"seminumerical","exchange_fitting":"none""#,
        r#""exchange":"seminumerical","exchange_grid_check":1"#,
        r#""exchange":"seminumerical","fock":"df""#,
        r#""screening":"density","fock":"direct""#,
        r#""screening":"density","fock":"direct","screening_threshold":1e-12"#,
        r#""fock":"direct""#,
    ] {
        let next = id(&hf("STO-3G", engine));
        assert!(!seen.contains(&next), "{engine}");
        seen.push(next);
    }
    // Screening: the default threshold spelled out is the default.
    let screened = hf("STO-3G", r#""screening":"density","fock":"direct""#);
    assert_eq!(
        canonical(&screened)["engine"]["screening_threshold"],
        DEFAULT_THRESHOLD
    );
    assert_eq!(
        id(&hf(
            "STO-3G",
            r#""screening":"density","fock":"direct","screening_threshold":1e-10"#
        )),
        id(&screened)
    );
}

/// **A plan prices what the routes hold and declines to price the time**,
/// and the capabilities document states their limits from the methods' own
/// constants.
#[test]
fn plans_and_the_capabilities_document_state_the_routes() {
    let reference = workflow::plan(&hf("STO-3G", ""), u64::MAX).expect("plan");
    let cases: [(&dyn Fn() -> JobSpec, &str); 4] = [
        (&|| scan(H2, "RHF", ""), "SCAN"),
        (&|| wb97m_v(H2, ""), "wB97M-V"),
        (
            &|| hf("STO-3G", r#""exchange":"seminumerical""#),
            "seminumerical exchange",
        ),
        (
            &|| hf("STO-3G", r#""screening":"density","fock":"direct""#),
            "density-screened",
        ),
    ];
    for (build, needle) in cases {
        let spec = build();
        let plan = workflow::plan(&spec, u64::MAX).expect(needle);
        match &plan.cost {
            CostEstimate::NotYet { not_yet } => {
                assert!(not_yet.contains(needle), "{not_yet}");
                assert!(not_yet.contains("no timing model"), "{not_yet}");
            }
            CostEstimate::Predicted { seconds, .. } => panic!("{needle}: quoted {seconds} s"),
        }
        assert!(plan.memory.required_bytes > 0);
    }
    // The floor's quadrature is priced: a SCAN plan asks for more than the
    // same molecule's PBE plan.
    let pbe = workflow::plan(
        &job(
            H2,
            r#""method":{"method":"RHF","functional":"PBE","basis":"STO-3G"}"#,
        ),
        u64::MAX,
    )
    .expect("plan");
    let meta = workflow::plan(&scan(H2, "RHF", ""), u64::MAX).expect("plan");
    assert!(meta.memory.required_bytes > pbe.memory.required_bytes);
    assert!(matches!(reference.cost, CostEstimate::Predicted { .. }));

    let document = workflow::capabilities_document().expect("capabilities");
    let routes = &document["mean_field"];
    assert_eq!(
        routes["functionals"]["SCAN"]["grid_floor"]["radial"],
        scan::MINIMUM_RADIAL
    );
    assert_eq!(
        routes["functionals"]["SCAN"]["grid_floor"]["angular_degree"],
        scan::MINIMUM_ANGULAR_DEGREE
    );
    assert_eq!(
        routes["functionals"]["wB97M-V"]["parameters"]["vv10_b"],
        wb97m_v::VV10_B
    );
    assert_eq!(
        routes["functionals"]["wB97M-V"]["grid_floor"]["radial"],
        wb97m_v::MINIMUM_RADIAL
    );
    assert_eq!(
        routes["seminumerical_exchange"]["controls"]["exchange_grid"]["levels"],
        cosx::LEVELS.len()
    );
    assert_eq!(
        routes["density_screening"]["controls"]["screening_threshold_hartree"]["default"],
        DEFAULT_THRESHOLD
    );
}

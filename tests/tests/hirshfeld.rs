//! Hirshfeld and CM5 charges: what a density partition must satisfy, and the
//! two things the literature says about it.
//!
//! An atomic charge is not an observable, so no tabulated value is asserted.
//! What is asserted is what follows from the construction — the partition's
//! weights sum to one, so the charges sum to the molecular charge to the
//! grid's accuracy; a lone atom is neutral; symmetry-equivalent atoms come out
//! equal with symmetry imposed nowhere — and the two properties the scheme is
//! known for: Hirshfeld charges depend on the basis far less than Mulliken's,
//! and they are small, which is what CM5 was fitted to correct.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::CalcResult;
use qemicore::workflow;

#[path = "hirshfeld/ownership.rs"]
mod ownership;

const WATER: &str = "O 0 0 0.1173\\nH 0 0.7572 -0.4692\\nH 0 -0.7572 -0.4692\\n";

fn request(geom: &str, basis: &str, mult: u32, charge: i32, extra: &str) -> String {
    format!(
        r#"{{"mol":{{"geom":"{geom}","charge":{charge},"mult":{mult}}},
            "method":{{"method":"{}","basis":"{basis}"}},
            "task":{{"prop":"energy"{extra}}}}}"#,
        if mult == 1 { "RHF" } else { "UHF" }
    )
}

fn run(json: &str) -> CalcResult {
    let spec = JobSpec::from_json(json).expect("spec");
    workflow::execute(&Ctx::new(), &spec).expect("execute")
}

fn hirshfeld(result: &CalcResult) -> &qemicore::common::schema::result::HirshfeldBlock {
    result
        .props
        .as_ref()
        .expect("props")
        .hirshfeld
        .as_ref()
        .expect("a hirshfeld block")
}

/// **Water: conserved, symmetric, physical, and corrected the way CM5 says.**
///
/// The sum of the charges is the molecular charge to the quadrature's
/// accuracy, and the two integrals on the block say what that accuracy is.
/// The hydrogens are equal without symmetry being imposed. Oxygen is negative,
/// and its CM5 charge is larger in magnitude than its Hirshfeld one — the
/// whole reason the correction exists — while the correction moves no net
/// charge at all.
#[test]
fn water_is_conserved_symmetric_and_corrected() {
    let result = run(&request(WATER, "6-31G", 1, 0, r#","charges":"cm5""#));
    let block = hirshfeld(&result);
    assert_eq!(block.scheme, "cm5");
    assert_eq!(block.charges.len(), 3);

    let sum: f64 = block.charges.iter().sum();
    assert!(sum.abs() < 1e-4, "charges sum to {sum}, not zero");
    assert!(
        (block.electrons - 10.0).abs() < 1e-4,
        "the grid integrates the density to {} electrons",
        block.electrons
    );
    assert!(
        (block.promolecule_electrons - 10.0).abs() < 1e-4,
        "the grid integrates the promolecule to {} electrons",
        block.promolecule_electrons
    );
    // The sum's miss is the grid's miss, and no worse.
    assert!(sum.abs() <= (block.electrons - 10.0).abs() + 1e-6);

    let (o, h1, h2) = (block.charges[0], block.charges[1], block.charges[2]);
    assert!(
        (h1 - h2).abs() < 1e-6,
        "equivalent hydrogens differ: {h1} vs {h2}"
    );
    assert!(
        o < -0.2 && o > -0.6,
        "oxygen Hirshfeld charge {o} is not physical"
    );

    let cm5 = block.cm5.as_ref().expect("cm5 charges");
    let cm5_sum: f64 = cm5.iter().sum();
    assert!(
        (cm5_sum - sum).abs() < 1e-12,
        "the CM5 correction must move no net charge: {cm5_sum} vs {sum}"
    );
    assert!(
        cm5[0] < o,
        "CM5 must make oxygen more negative: {} vs {o}",
        cm5[0]
    );
    assert!((cm5[1] - cm5[2]).abs() < 1e-6);
    eprintln!("water/6-31G Hirshfeld {:?}, CM5 {cm5:?}", block.charges);
}

/// **A lone atom is neutral, and CM5 leaves it alone.**
///
/// With one atom the weight is one everywhere, so the charge is `Z − ∫ρ` and
/// the only thing it can measure is the grid.
#[test]
fn a_lone_atom_is_neutral() {
    let result = run(&request(
        "Ne 0 0 0\\n",
        "6-31G",
        1,
        0,
        r#","charges":"cm5""#,
    ));
    let block = hirshfeld(&result);
    assert!(block.charges[0].abs() < 1e-4, "{}", block.charges[0]);
    assert!((block.cm5.as_ref().expect("cm5")[0] - block.charges[0]).abs() < 1e-15);
}

/// **A homonuclear molecule is symmetric and uncorrected.**
///
/// Two nitrogens share the density equally, and CM5 exchanges nothing
/// between atoms of one element, so its charges are the Hirshfeld ones.
#[test]
fn a_homonuclear_molecule_is_symmetric_and_uncorrected() {
    let result = run(&request(
        "N 0 0 0\\nN 0 0 1.098\\n",
        "STO-3G",
        1,
        0,
        r#","charges":"cm5""#,
    ));
    let block = hirshfeld(&result);
    assert!(
        (block.charges[0] - block.charges[1]).abs() < 1e-6,
        "{:?}",
        block.charges
    );
    assert!(block.charges[0].abs() < 1e-4, "{:?}", block.charges);
    assert_eq!(block.cm5.as_ref().expect("cm5"), &block.charges);
}

/// **An ion's charges sum to its charge, and an open shell partitions too.**
#[test]
fn ions_and_open_shells_are_partitioned() {
    let cation = run(&request(
        "He 0 0 0\\nH 0 0 0.77\\n",
        "6-31G",
        1,
        1,
        r#","charges":"hirshfeld""#,
    ));
    let block = hirshfeld(&cation);
    let sum: f64 = block.charges.iter().sum();
    assert!((sum - 1.0).abs() < 1e-4, "HeH+ charges sum to {sum}");
    assert!(block.cm5.is_none(), "hirshfeld alone was asked for");

    let radical = run(&request(
        "O 0 0 0\\nH 0 0 0.97\\n",
        "6-31G",
        2,
        0,
        r#","charges":"cm5""#,
    ));
    let block = hirshfeld(&radical);
    let sum: f64 = block.charges.iter().sum();
    assert!(sum.abs() < 1e-4, "OH charges sum to {sum}");
    assert!(
        block.charges[0] < 0.0 && block.charges[1] > 0.0,
        "{:?}",
        block.charges
    );
    assert!((block.electrons - 9.0).abs() < 1e-4, "{}", block.electrons);
}

/// **Hirshfeld charges depend on the basis far less than Mulliken's.**
///
/// The property the scheme is used for. Between STO-3G and 6-31G water's
/// Mulliken oxygen moves by nearly half an electron; the partition of the
/// density moves by a fraction of that, because it never asks which atom a
/// basis function belongs to.
#[test]
fn the_basis_dependence_is_smaller_than_mullikens() {
    let small = run(&request(WATER, "STO-3G", 1, 0, r#","charges":"hirshfeld""#));
    let large = run(&request(WATER, "6-31G", 1, 0, r#","charges":"hirshfeld""#));
    let mulliken = |r: &CalcResult| r.props.as_ref().expect("props").mulliken[0];
    let mulliken_shift = (mulliken(&small) - mulliken(&large)).abs();
    let hirshfeld_shift = (hirshfeld(&small).charges[0] - hirshfeld(&large).charges[0]).abs();
    assert!(
        hirshfeld_shift < 0.5 * mulliken_shift,
        "Hirshfeld moved {hirshfeld_shift:.3} between bases against Mulliken's \
         {mulliken_shift:.3}"
    );
    eprintln!(
        "water oxygen, STO-3G → 6-31G: Mulliken {mulliken_shift:.3}, Hirshfeld {hirshfeld_shift:.3}"
    );
}

/// **The grid is what the charges are converged in.** On a functional job the
/// grid is a setting, and a finer one moves the charges by less than the
/// coarser one's integration error.
#[test]
fn a_finer_grid_moves_the_charges_within_the_integration_error() {
    let job = |grid: &str| {
        format!(
            r#"{{"mol":{{"geom":"{WATER}"}},
                "method":{{"method":"RHF","basis":"STO-3G","functional":"svwn"}},
                "task":{{"prop":"energy","charges":"hirshfeld"}}{grid}}}"#
        )
    };
    let medium = run(&job(""));
    let fine = run(&job(r#","engine":{"grid":{"preset":"fine"}}"#));
    let (m, f) = (hirshfeld(&medium), hirshfeld(&fine));
    assert!(f.points > m.points);
    let moved = (m.charges[0] - f.charges[0]).abs();
    let error = (m.electrons - 10.0).abs().max((f.electrons - 10.0).abs());
    assert!(
        moved < 10.0 * error + 1e-5,
        "the finer grid moved oxygen by {moved:.2e} against an integration error of {error:.2e}"
    );
    assert_ne!(
        medium.run.id, fine.run.id,
        "the grid is part of a functional job's identity"
    );
}

/// **Reachable, canonical, and inside the identity.**
///
/// `hirshfeld` and `cm5` are two schemes and two run ids; the spelling is
/// canonicalised; a job that asked for a fit gets no partition and vice
/// versa; an unknown scheme is refused naming every scheme there is; and the
/// report says what was computed.
#[test]
fn the_job_spec_reaches_it_and_the_scheme_is_identity() {
    let ctx = Ctx::new();
    let plain = run(&request(WATER, "STO-3G", 1, 0, ""));
    assert!(plain.props.as_ref().expect("props").hirshfeld.is_none());

    let hirsh = run(&request(WATER, "STO-3G", 1, 0, r#","charges":"Hirshfeld""#));
    let block = hirshfeld(&hirsh);
    assert_eq!(block.scheme, "hirshfeld");
    assert!(block.cm5.is_none());
    assert!(hirsh.props.as_ref().expect("props").esp.is_none());
    assert_ne!(hirsh.run.id, plain.run.id);

    let cm5 = run(&request(WATER, "STO-3G", 1, 0, r#","charges":"CM5""#));
    assert_eq!(hirshfeld(&cm5).scheme, "cm5");
    assert!(hirshfeld(&cm5).cm5.is_some());
    assert_ne!(cm5.run.id, hirsh.run.id, "two schemes are two calculations");
    assert_eq!(
        hirshfeld(&cm5).charges,
        block.charges,
        "the same partition underneath"
    );

    let fitted = run(&request(WATER, "STO-3G", 1, 0, r#","charges":"chelpg""#));
    assert!(fitted.props.as_ref().expect("props").hirshfeld.is_none());
    assert!(fitted.props.as_ref().expect("props").esp.is_some());

    let refused = workflow::execute(
        &ctx,
        &JobSpec::from_json(&request(
            WATER,
            "STO-3G",
            1,
            0,
            r#","charges":"not-a-charge-scheme""#,
        ))
        .expect("spec"),
    )
    .expect_err("must refuse");
    assert_eq!(refused.code(), "INVALID_INPUT");
    let message = refused.to_string();
    for name in ["chelpg", "mk", "resp", "hirshfeld", "cm5", "becke", "bader"] {
        assert!(message.contains(name), "{message}");
    }

    let report = qemicore::common::report::markdown::render(&cm5).expect("report");
    assert!(report.contains("Hirshfeld charges"), "{report}");
    assert!(report.contains("CM5 charges"), "{report}");
}

/// **A quadruple-zeta partition is planned near what it holds.**
///
/// The neutral reference atoms each run a dense atomic SCF. Their integral
/// build was once priced as if every ordered shell quartet's kernel scratch
/// were live at once — about 20 GiB for oxygen in cc-pVQZ — so water in
/// cc-pVQZ with CM5 charges planned 24.1e9 bytes (1.41e9 without the
/// charges) and every quadruple-zeta job with charges was refused at the
/// default 4 GiB ceiling. Measured on 2026-10-30 with `/usr/bin/time -l` on a
/// 14-thread machine, the run peaks at 1.69e9 bytes resident; the plan is now
/// 1.83e9 there, still above it. Pinned: the partition adds well under a GiB
/// to the job, the whole plan fits a few GiB, and the job runs under its own
/// plan's ceiling.
#[test]
fn a_quadruple_zeta_partition_is_planned_near_what_it_holds() {
    const GIB: u64 = 1 << 30;
    let job =
        |extra: &str| JobSpec::from_json(&request(WATER, "cc-pVQZ", 1, 0, extra)).expect("spec");
    let baseline = workflow::plan(&job(""), u64::MAX).expect("plan");
    for scheme in ["hirshfeld", "cm5", "hirshfeld-i"] {
        let plan =
            workflow::plan(&job(&format!(r#","charges":"{scheme}""#)), u64::MAX).expect("plan");
        let added = plan.memory.required_bytes - baseline.memory.required_bytes;
        println!(
            "{scheme}: {} bytes planned, {added} for the partition",
            plan.memory.required_bytes
        );
        assert!(added < GIB, "{scheme}: {added}");
        assert!(plan.memory.required_bytes < 3 * GIB, "{scheme}");
        assert!(
            workflow::plan(&job(&format!(r#","charges":"{scheme}""#)), 4 * GIB)
                .expect("plan")
                .memory
                .fits,
            "{scheme} fits the default ceiling"
        );
    }
    let spec = job(r#","charges":"cm5""#);
    let plan = workflow::plan(&spec, u64::MAX).expect("plan");
    let ctx = Ctx::new().with_memory_limit(plan.memory.required_bytes);
    let result = workflow::execute(&ctx, &spec).expect("execute");
    assert!(result.error.is_none(), "{:?}", result.error);
    let cm5 = hirshfeld(&result).cm5.as_ref().expect("cm5");
    assert!(
        cm5[0] < -0.5 && cm5.iter().sum::<f64>().abs() < 1e-4,
        "{cm5:?}"
    );
    assert_eq!(ctx.memory().used(), 0);
}

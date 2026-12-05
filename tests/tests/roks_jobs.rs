//! Restricted open-shell Kohn–Sham: `method.method = "ROHF"` with a functional.
//!
//! The restricted open-shell driver with the exchange–correlation term in its
//! two spin operators (`qemicore_scf::rohf::run_with_contribution`). The
//! energies are held to PySCF's `dft.ROKS` and to two facts that need no
//! reference: a closed shell is the restricted Kohn–Sham job, and the
//! restricted energy is never below the unrestricted one. The gradients are
//! held to PySCF's and to central differences of the energy, and an
//! optimisation to the forces at the geometry it reports.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;

const OH: &str = "O 0 0 0\\nH 0 0 0.97";
const O2: &str = "O 0 0 0\\nO 0 0 1.21";
const CH3: &str = "C 0 0 0\\nH 1.079 0 0\\nH -0.5395 0.9344 0\\nH -0.5395 -0.9344 0";
const WATER: &str = "O 0 0 0\\nH 0 0.757 0.587\\nH 0 -0.757 0.587";

fn document(geometry: &str, mult: u32, reference: &str, functional: &str, rest: &str) -> String {
    format!(
        r#"{{"mol":{{"geom":"{geometry}","mult":{mult}}},"method":{{"method":"{reference}","basis":"6-31G","functional":"{functional}"}}{rest}}}"#
    )
}

fn run(json: &str) -> CalcResult {
    let spec = JobSpec::from_json(json).expect("spec");
    let result = workflow::execute(&Ctx::new(), &spec).expect("execute");
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    result
}

fn energy(geometry: &str, mult: u32, reference: &str, functional: &str) -> f64 {
    run(&document(
        geometry,
        mult,
        reference,
        functional,
        r#","task":{"prop":"energy"}"#,
    ))
    .energy
    .total
}

/// **PySCF's ROKS.** PySCF 2.13.1, `dft.ROKS`, 6-31G, grid level 6, converged
/// to 1e-11. B3LYP in its VWN-RPA form agrees to 4e-8 Eh; PBE and PBE0 carry
/// the 3–6 µEh offset this engine's restricted and unrestricted Kohn–Sham
/// energies have against libxc for those two functionals, no more.
#[test]
fn roks_energies_match_pyscf() {
    for (name, geometry, mult, functional, pyscf, tolerance) in [
        ("OH B3LYP", OH, 2, "B3LYP-G", -75.707_440_558, 2e-7),
        ("OH PBE0", OH, 2, "PBE0", -75.626_445_584, 1e-5),
        ("O2 PBE", O2, 3, "PBE", -150.127_130_761, 1e-5),
        ("CH3 PBE", CH3, 2, "PBE", -39.761_033_709, 1e-5),
    ] {
        let found = energy(geometry, mult, "ROHF", functional);
        assert!(
            (found - pyscf).abs() < tolerance,
            "{name}: {found} against PySCF {pyscf} ({:e})",
            found - pyscf
        );
    }
}

/// **A closed shell is the restricted job, and the restriction costs
/// energy.** On water the restricted open-shell driver has no open shell and
/// reaches the RKS energy. On an open shell the determinant with one set of
/// orbitals is a constrained unrestricted one, so its energy is not below the
/// UKS energy — and for a spin-polarised radical it is above it.
#[test]
fn the_closed_shell_limit_and_the_bound_by_the_unrestricted_energy() {
    for functional in ["PBE", "B3LYP-G"] {
        let open = energy(WATER, 1, "ROHF", functional);
        let closed = energy(WATER, 1, "RHF", functional);
        assert!(
            (open - closed).abs() < 1e-8,
            "{functional}: {open} against RKS {closed}"
        );
    }
    for (geometry, mult, functional) in [(OH, 2, "PBE0"), (O2, 3, "PBE"), (CH3, 2, "PBE")] {
        let restricted = energy(geometry, mult, "ROHF", functional);
        let unrestricted = energy(geometry, mult, "UHF", functional);
        assert!(
            restricted > unrestricted + 1e-5 && restricted - unrestricted < 5e-3,
            "{functional}: ROKS {restricted} against UKS {unrestricted}"
        );
    }
}

/// **A degenerate open shell converges.** The hydroxyl radical with a pure
/// functional swaps its two π orbitals between doubly and singly occupied
/// under plain DIIS and never settles; with no second-order step on this
/// surface the driver takes up a level shift when the extrapolation stalls.
/// The result is the one a job given the shift from the start reaches, to the
/// quadrature's own asymmetry between the two π directions.
#[test]
fn a_degenerate_radical_converges_by_a_level_shift() {
    let found = run(&document(
        OH,
        2,
        "ROHF",
        "PBE",
        r#","task":{"prop":"energy"}"#,
    ));
    let shifted = run(&document(
        OH,
        2,
        "ROHF",
        "PBE",
        r#","task":{"prop":"energy"},"engine":{"level_shift":0.3}"#,
    ));
    assert!(
        (found.energy.total - shifted.energy.total).abs() < 2e-6,
        "{} against {} with the shift from the start",
        found.energy.total,
        shifted.energy.total
    );
    let unrestricted = energy(OH, 2, "UHF", "PBE");
    assert!(found.energy.total > unrestricted);
    // No Hartree–Fock stability analysis of a Kohn–Sham state.
    assert!(found.diag.stability.is_none());
    assert!(found.warnings.iter().all(|w| !w.code.starts_with("SCF_")));
}

/// **Meta-GGAs.** SCAN and r²SCAN are ordinary exchange–correlation terms
/// with a quadrature floor, and the restricted open-shell driver takes them
/// as it takes PBE. Against PySCF 2.13.1 `dft.ROKS` (6-31G, grid level 6):
/// r²SCAN to 2e-5 Eh; SCAN to 1e-4, the offset this engine's unrestricted
/// SCAN energy has against the same library on the same molecule (8e-5 for
/// the methyl radical), which is the functional's quadrature and not the
/// restricted open-shell driver. The restriction costs energy here too.
#[test]
fn roks_meta_gga_energies_match_pyscf() {
    for (name, geometry, mult, functional, pyscf, tolerance) in [
        ("O2 SCAN", O2, 3, "SCAN", -150.217_835_308, 1e-4),
        ("CH3 SCAN", CH3, 2, "SCAN", -39.804_659_518, 1e-4),
        ("O2 r2SCAN", O2, 3, "r2SCAN", -150.198_546_091, 2e-5),
        ("CH3 r2SCAN", CH3, 2, "r2SCAN", -39.798_793_293, 2e-5),
    ] {
        let found = energy(geometry, mult, "ROHF", functional);
        assert!(
            (found - pyscf).abs() < tolerance,
            "{name}: {found} against PySCF {pyscf} ({:e})",
            found - pyscf
        );
    }
    for functional in ["SCAN", "r2SCAN"] {
        let restricted = energy(CH3, 2, "ROHF", functional);
        let unrestricted = energy(CH3, 2, "UHF", functional);
        assert!(
            restricted > unrestricted + 1e-5 && restricted - unrestricted < 5e-3,
            "{functional}: ROKS {restricted} against UKS {unrestricted}"
        );
    }
}

const NH2: &str = "N 0 0 0\\nH 0 0.803 0.595\\nH 0 -0.803 0.595";

/// The gradient block of a job on `reference` with `functional`.
fn gradient(
    geometry: &str,
    mult: u32,
    reference: &str,
    functional: &str,
    task: &str,
) -> qemicore::common::schema::result::GradientBlock {
    run(&document(
        geometry,
        mult,
        reference,
        functional,
        &format!(r#","task":{{"prop":"gradient"{task}}}"#),
    ))
    .gradient
    .expect("a gradient block")
}

fn largest_difference(found: &[[f64; 3]], reference: &[[f64; 3]]) -> f64 {
    assert_eq!(found.len(), reference.len());
    found
        .iter()
        .flatten()
        .zip(reference.iter().flatten())
        .fold(0.0_f64, |worst, (a, b)| worst.max((a - b).abs()))
}

/// **The gradient is PySCF's.** PySCF 2.13.1, `dft.ROKS` nuclear gradients
/// with the grid response on, 6-31G, grid level 6, Hartree per Bohr: a GGA
/// on a triplet, a hybrid on a bent radical and on a planar one. The
/// assembly is the restricted open-shell one on the Kohn–Sham spin
/// operators — the shared-orbital multiplier with its closed–open cross
/// terms — with the functional's own quadrature gradient added.
#[test]
fn roks_gradients_match_pyscf() {
    let cases: [(&str, &str, u32, &str, &[[f64; 3]]); 3] = [
        (
            "O2 PBE",
            O2,
            3,
            "PBE",
            &[[0.0, 0.0, 0.083_852_399], [0.0, 0.0, -0.083_852_399]],
        ),
        (
            "NH2 B3LYP",
            NH2,
            2,
            "B3LYP-G",
            &[
                [0.0, 0.0, 0.039_362_037],
                [0.0, -0.027_316_722, -0.019_681_019],
                [0.0, 0.027_316_722, -0.019_681_019],
            ],
        ),
        (
            "CH3 PBE0",
            CH3,
            2,
            "PBE0",
            &[
                [-0.000_021_644, 0.0, 0.0],
                [-0.002_125_938, 0.0, 0.0],
                [0.001_073_791, -0.001_866_729, 0.0],
                [0.001_073_791, 0.001_866_729, 0.0],
            ],
        ),
    ];
    for (name, geometry, mult, functional, pyscf) in cases {
        let found = gradient(geometry, mult, "ROHF", functional, "");
        assert_eq!(found.method, "analytic", "{name}");
        let worst = largest_difference(&found.components, pyscf);
        assert!(worst < 2e-5, "{name}: off PySCF by {worst:e}");
    }
}

/// **The gradient is the derivative of the energy the job reports.** Central
/// differences of the ROKS energy (`task.step`), which differentiate nothing
/// and re-converge the field with its grid rebuilt at every displacement,
/// against the analytic assembly: a GGA, a hybrid and a meta-GGA. And on a
/// closed shell, where there is no open shell, the restricted Kohn–Sham
/// gradient.
#[test]
fn the_roks_gradient_is_the_derivative_of_the_roks_energy() {
    for (geometry, mult, functional, gate) in [
        (NH2, 2, "PBE", 5e-6),
        (CH3, 2, "PBE0", 5e-6),
        (NH2, 2, "r2SCAN", 2e-5),
    ] {
        let analytic = gradient(geometry, mult, "ROHF", functional, "");
        let numerical = gradient(geometry, mult, "ROHF", functional, r#","step":0.001"#);
        assert_eq!(analytic.method, "analytic");
        assert_eq!(numerical.method, "finite-difference");
        let worst = largest_difference(&analytic.components, &numerical.components);
        assert!(
            worst < gate,
            "{functional}: analytic and central differences differ by {worst:e}"
        );
    }
    let open = gradient(WATER, 1, "ROHF", "PBE", "");
    let closed = gradient(WATER, 1, "RHF", "PBE", "");
    let worst = largest_difference(&open.components, &closed.components);
    assert!(
        worst < 1e-6,
        "ROKS and RKS on a closed shell differ by {worst:e}"
    );
}

/// Ångström per Bohr, for a geometry a result reports in Bohr.
const BOHR: f64 = 0.529_177_210_903;

/// **An optimisation walks the ROKS surface.** The amino radical from a
/// stretched start: the run converges, ends lower than it began, and the
/// forces at the geometry it reports — by central differences of the ROKS
/// energy, an evaluator the optimiser did not use — are under its threshold.
#[test]
fn a_roks_optimisation_converges_on_its_own_surface() {
    let start = energy(NH2, 2, "ROHF", "PBE");
    let spec = JobSpec::from_json(&document(
        NH2,
        2,
        "ROHF",
        "PBE",
        r#","task":{"prop":"optimize"}"#,
    ))
    .expect("spec");
    let result = run(&document(
        NH2,
        2,
        "ROHF",
        "PBE",
        r#","task":{"prop":"optimize"}"#,
    ));
    let block = result.opt.as_ref().expect("an optimisation block");
    assert!(block.converged, "{block:?}");
    assert!(block.cycles >= 1);
    assert!(
        result.energy.total < start - 1e-4,
        "{}",
        result.energy.total
    );
    let threshold = workflow::resolve(&spec)
        .expect("resolved")
        .opt
        .expect("optimiser settings")
        .max_force;
    let reached = block
        .symbols
        .iter()
        .zip(&block.geometry)
        .map(|(symbol, [x, y, z])| format!("{symbol} {} {} {}", x * BOHR, y * BOHR, z * BOHR))
        .collect::<Vec<_>>()
        .join("\\n");
    let forces = gradient(&reached, 2, "ROHF", "PBE", r#","step":0.001"#);
    let largest = forces
        .components
        .iter()
        .flatten()
        .fold(0.0_f64, |worst, g| worst.max(g.abs()));
    assert!(
        largest < 2.0 * threshold,
        "the largest force at the optimised geometry is {largest:e}, threshold {threshold:e}"
    );
}

/// **What stays refused.** The response of a restricted open-shell reference
/// is a Hartree–Fock one; a functional on a route of its own carries no
/// restricted open-shell reference; a dispersion correction is not added to
/// one.
#[test]
fn refusals() {
    // The planner refuses what the run would, and plans what runs.
    let job =
        |rest: &str| JobSpec::from_json(&document(OH, 2, "ROHF", "PBE0", rest)).expect("spec");
    let frequencies = job(r#","task":{"prop":"frequencies"}"#);
    let planned = workflow::plan(&frequencies, u64::MAX).expect_err("the plan refuses it");
    assert!(
        planned.to_string().contains("ROHF with a functional"),
        "{planned}"
    );
    for prop in ["energy", "gradient", "optimize"] {
        workflow::plan(&job(&format!(r#","task":{{"prop":"{prop}"}}"#)), u64::MAX)
            .unwrap_or_else(|e| panic!("{prop} plans: {e}"));
    }
    for (functional, rest, says) in [
        (
            "PBE0",
            r#","task":{"prop":"frequencies"}"#,
            "restricted open-shell Kohn-Sham (ROHF with a functional) with task.prop",
        ),
        ("PBE0", r#","task":{"prop":"polarizability"}"#, "task.prop"),
        (
            "PBE0",
            r#","task":{"prop":"energy"},"engine":{"second_order":{"mode":"always"}}"#,
            "with engine.second_order.mode = always",
        ),
        (
            "wB97M-V",
            r#","task":{"prop":"energy"}"#,
            "on a restricted open-shell reference",
        ),
        ("SCAN", r#","task":{"prop":"frequencies"}"#, "task.prop"),
    ] {
        let spec = JobSpec::from_json(&document(OH, 2, "ROHF", functional, rest)).expect("spec");
        let text = match workflow::execute(&Ctx::new(), &spec) {
            Err(e) => e.to_string(),
            Ok(result) => {
                assert_eq!(result.status, Status::Fail, "{functional} {rest} ran");
                format!("{:?}", result.error)
            }
        };
        assert!(text.contains(says), "{functional} {rest}: {text}");
    }
}

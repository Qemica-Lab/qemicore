//! Dispersion corrections on the combinations mainstream codes run them on:
//! Hartree–Fock and BLYP rows, an implicit solvent or external charges, and
//! jobs that need the Hessian (frequencies on both Hessian routes, saddle
//! searches, reaction paths, bands and anharmonic analyses).
//!
//! # The references
//!
//! - **Direct.** The correction, its gradient and its Hessian are the
//!   library calls (`qemicore_dft::dispersion::{d3, d4}`) on a molecule
//!   parsed from the same geometry, to the bit, added to the uncorrected
//!   job's SCF numbers.
//! - **Two Hessian routes.** A frequency job on the finite-difference route
//!   differences corrected analytic gradients (step 5e-3 Bohr); on the
//!   analytic route the dispersion Hessian (central differences of the
//!   analytic dispersion gradient at 1e-4 Bohr) is added to the CPKS
//!   Hessian. The two are independent routes to the corrected surface's
//!   curvature, and the frequency shifts the correction causes agree between
//!   them.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::common::units::Length;
use qemicore::workflow;
use qemicore_dft::dispersion::d3::{self, Cutoffs, Derivatives, Parameters};
use qemicore_dft::dispersion::d4;
use qemicore_mol::Molecule;
use std::fmt::Write as _;

const WATER: &str = "O 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467";

/// The `H3` guess and saddle of `saddle.rs` and `irc.rs`.
const GUESS: &str = "3\nH3 guess\nH 0.00 0.00 0.00\nH 0.00 0.00 0.90\nH 0.00 0.00 1.95\n";
const SADDLE: &str = "3\nH3 saddle\n\
     H 0.000000000000 0.000000000000 0.036830000000\n\
     H 0.000000000000 0.000000000000 0.950030000000\n\
     H 0.000000000000 0.000000000000 1.863230000000\n";
/// The band endpoints of `neb.rs`.
const REACTANT: &str = "3\nreactant\nH 0 0 0\nH 0 0 0.712\nH 0 0 2.900\n";
const PRODUCT: &str = "3\nproduct\nH 0 0 0\nH 0 0 2.088\nH 0 0 2.800\n";

fn molecule(geom: &str, charge: i32, multiplicity: u32) -> Molecule {
    qemicore_mol::io::parse(
        geom,
        qemicore_mol::io::Format::classify(geom).expect("format"),
        charge,
        multiplicity,
    )
    .expect("molecule")
}

fn spec(value: &serde_json::Value) -> JobSpec {
    JobSpec::from_json(&value.to_string()).expect("job document")
}

fn run(spec: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, spec).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    result
}

fn bits(values: &[[f64; 3]]) -> Vec<u64> {
    values.iter().flat_map(|v| v.map(f64::to_bits)).collect()
}

/// The same document with and without `method.dispersion`.
fn pair(mut value: serde_json::Value, model: &str) -> (JobSpec, JobSpec) {
    let plain = spec(&value);
    value["method"]["dispersion"] = model.into();
    (spec(&value), plain)
}

fn d3_hf(two_body: bool) -> Parameters {
    let row = Parameters::for_functional("HF").expect("row");
    if two_body {
        row
    } else {
        row.with_three_body().expect("row")
    }
}

/// **Hartree–Fock and BLYP take their own rows.** RHF/STO-3G water with
/// D3(BJ): the `hf` row, `energy.total` the library's sum on the untouched
/// SCF energy, and the gradient the library's sum on the SCF gradient; BLYP
/// with D4: the `blyp` row of dftd4.
#[test]
fn hartree_fock_and_blyp_take_their_own_rows() {
    let (corrected, plain) = pair(
        serde_json::json!({"mol":{"geom":WATER},
            "method":{"method":"RHF","basis":"STO-3G"},"task":{"prop":"gradient"}}),
        "d3bj",
    );
    let result = run(&corrected);
    let plain = run(&plain);
    let mol = molecule(WATER, 0, 1);
    let found = d3::run(
        &Ctx::new(),
        &mol.atoms,
        &d3_hf(true),
        Cutoffs::default(),
        Derivatives::Gradient,
    )
    .expect("d3");
    assert!(
        result.plan.level.contains("+D3BJ/"),
        "{}",
        result.plan.level
    );
    assert_eq!(result.energy.scf.to_bits(), plain.energy.scf.to_bits());
    assert_eq!(
        result.energy.total.to_bits(),
        found
            .add_to_energy(plain.energy.scf)
            .expect("sum")
            .to_bits()
    );
    assert_eq!(
        bits(&result.gradient.as_ref().expect("gradient").components),
        bits(
            &found
                .add_to_gradient(&plain.gradient.as_ref().expect("gradient").components)
                .expect("sum")
        )
    );
    let block = result.dispersion.as_ref().expect("block");
    assert_eq!(block.parameters_label, "hf");
    assert_eq!(block.parameters.a1.to_bits(), 0.3385_f64.to_bits());
    assert!(block.hessian.is_none() && block.environment.is_none());

    let (corrected, plain) = pair(
        serde_json::json!({"mol":{"geom":WATER},
            "method":{"method":"RHF","functional":"BLYP","basis":"STO-3G"},
            "task":{"prop":"energy"},"engine":{"grid":{"preset":"coarse"}}}),
        "d4",
    );
    let result = run(&corrected);
    let plain = run(&plain);
    let row = d4::parameters_for_functional("BLYP").expect("row");
    let found = d4::run(
        &Ctx::new(),
        &mol.atoms,
        0,
        &row,
        d4::default_cutoffs(),
        Derivatives::Energy,
    )
    .expect("d4");
    assert_eq!(result.plan.level, "BLYP+D4/STO-3G");
    assert_eq!(
        result.energy.total.to_bits(),
        found
            .add_to_energy(plain.energy.scf)
            .expect("sum")
            .to_bits()
    );
    assert_eq!(
        result.dispersion.as_ref().expect("block").parameters_label,
        "blyp-d4"
    );
}

/// **In an implicit solvent the correction is added to the solvated
/// energy**, by the convention of Gaussian, ORCA and Q-Chem: `energy.scf`
/// and every number of the solvation block are those of the uncorrected
/// job to the bit, `energy.total` is the library's sum on the solvated SCF
/// energy, and the block states the convention. C-PCM with PBE (energy),
/// COSMO with Hartree–Fock and D4 (gradient: the environment gradient plus
/// the library's) and SMD (energy, its free energy untouched).
#[test]
#[allow(clippy::too_many_lines)] // One validation, its jobs side by side.
fn in_an_implicit_solvent_the_correction_is_added_to_the_solvated_energy() {
    let mol = molecule(WATER, 0, 1);
    let (corrected, plain) = pair(
        serde_json::json!({"mol":{"geom":WATER},
            "method":{"method":"RHF","functional":"PBE","basis":"STO-3G",
                      "solvent":"cpcm","dielectric":78.39},
            "task":{"prop":"energy"},"engine":{"grid":{"preset":"coarse"}}}),
        "d3bj",
    );
    let result = run(&corrected);
    let plain = run(&plain);
    let found = d3::run(
        &Ctx::new(),
        &mol.atoms,
        &Parameters::for_functional("PBE").expect("row"),
        Cutoffs::default(),
        Derivatives::Energy,
    )
    .expect("d3");
    assert!(result.plan.level.contains("C-PCM"), "{}", result.plan.level);
    assert!(result.plan.level.contains("+D3BJ"), "{}", result.plan.level);
    assert_eq!(result.energy.scf.to_bits(), plain.energy.scf.to_bits());
    assert_eq!(
        result.energy.total.to_bits(),
        found
            .add_to_energy(plain.energy.scf)
            .expect("sum")
            .to_bits()
    );
    let (solvated, gas) = (
        result.solvation.as_ref().expect("solvation"),
        plain.solvation.as_ref().expect("solvation"),
    );
    assert_eq!(
        solvated, gas,
        "the solvation block is the uncorrected job's"
    );
    assert_eq!(
        solvated.energy_solvated.to_bits(),
        result.energy.scf.to_bits()
    );
    let block = result.dispersion.as_ref().expect("block");
    assert!(
        block
            .environment
            .as_deref()
            .expect("the convention")
            .contains("does not couple to the reaction field")
    );
    println!(
        "water PBE/STO-3G C-PCM: E_scf {:.10}, E_disp {:.3e}, total {:.10}, dG_elec {:.6} (unchanged)",
        result.energy.scf, block.energy, result.energy.total, solvated.free_energy_electrostatic
    );

    let (corrected, plain) = pair(
        serde_json::json!({"mol":{"geom":WATER},
            "method":{"method":"RHF","basis":"STO-3G","solvent":"cosmo","dielectric":35.69},
            "task":{"prop":"gradient"}}),
        "d4",
    );
    let result = run(&corrected);
    let plain = run(&plain);
    let found = d4::run(
        &Ctx::new(),
        &mol.atoms,
        0,
        &d4::parameters_for_functional("HF").expect("row"),
        d4::default_cutoffs(),
        Derivatives::Gradient,
    )
    .expect("d4");
    assert_eq!(result.energy.scf.to_bits(), plain.energy.scf.to_bits());
    assert_eq!(
        result.energy.total.to_bits(),
        found
            .add_to_energy(plain.energy.scf)
            .expect("sum")
            .to_bits()
    );
    let gradient = result.gradient.as_ref().expect("gradient");
    assert_eq!(gradient.method, "analytic");
    assert_eq!(
        bits(&gradient.components),
        bits(
            &found
                .add_to_gradient(&plain.gradient.as_ref().expect("gradient").components)
                .expect("sum")
        )
    );
    assert_eq!(result.solvation, plain.solvation);
    assert!(result.dispersion.as_ref().expect("block").gradient_added);

    let (corrected, plain) = pair(
        serde_json::json!({"mol":{"geom":WATER},
            "method":{"method":"RHF","basis":"STO-3G","solvent":"smd","smd_solvent":"water"},
            "task":{"prop":"energy"}}),
        "d3bj-atm",
    );
    let result = run(&corrected);
    let plain = run(&plain);
    let found = d3::run(
        &Ctx::new(),
        &mol.atoms,
        &d3_hf(false),
        Cutoffs::default(),
        Derivatives::Energy,
    )
    .expect("d3");
    assert_eq!(result.energy.scf.to_bits(), plain.energy.scf.to_bits());
    assert_eq!(
        result.energy.total.to_bits(),
        found
            .add_to_energy(plain.energy.scf)
            .expect("sum")
            .to_bits()
    );
    assert_eq!(
        result.solvation, plain.solvation,
        "SMD's free energy is untouched"
    );
    assert!(result.solvation.as_ref().expect("solvation").smd.is_some());
}

/// **External charges: the molecule's own correction, added.** Point
/// charges are not atoms and have no dispersion partners; the molecule's
/// correction joins the embedded energy and gradient, and the gradient on
/// the charges is the uncorrected job's to the bit.
#[test]
fn with_external_charges_the_molecules_correction_is_added() {
    let (corrected, plain) = pair(
        serde_json::json!({"mol":{"geom":WATER},
            "method":{"method":"RHF","basis":"STO-3G"},
            "embedding":{"unit":"bohr","charges":[{"position":[0,0,9],"charge":0.5},
                                                   {"position":[0,6,-3],"charge":-0.5}]},
            "task":{"prop":"gradient"}}),
        "d3bj",
    );
    let result = run(&corrected);
    let plain = run(&plain);
    let found = d3::run(
        &Ctx::new(),
        &molecule(WATER, 0, 1).atoms,
        &d3_hf(true),
        Cutoffs::default(),
        Derivatives::Gradient,
    )
    .expect("d3");
    assert_eq!(
        result.energy.total.to_bits(),
        found
            .add_to_energy(plain.energy.scf)
            .expect("sum")
            .to_bits()
    );
    let (gradient, without) = (
        result.gradient.as_ref().expect("gradient"),
        plain.gradient.as_ref().expect("gradient"),
    );
    assert_eq!(
        bits(&gradient.components),
        bits(&found.add_to_gradient(&without.components).expect("sum"))
    );
    assert_eq!(gradient.charges, without.charges);
    assert!(gradient.charges.is_some());
    assert!(
        result
            .dispersion
            .as_ref()
            .expect("block")
            .environment
            .is_some()
    );
}

/// The four frequency jobs of the Hessian validation: B3LYP/def2-SVP water,
/// with and without D3(BJ), on the finite-difference and analytic routes.
fn b3lyp_frequencies(analytic: bool, dispersion: bool) -> CalcResult {
    let mut value = serde_json::json!({"mol":{"geom":WATER},
        "method":{"method":"RHF","functional":"B3LYP","basis":"def2-SVP"},
        "task":{"prop":"frequencies"}});
    if analytic {
        value["engine"] = serde_json::json!({"hessian_response":"analytic"});
    } else {
        // The analytic route's reference convergence, so the two routes
        // differ by their Hessians alone.
        value["engine"] = serde_json::json!({"convergence":1e-11});
    }
    if dispersion {
        value["method"]["dispersion"] = "d3bj".into();
    }
    run(&spec(&value))
}

/// **A frequency job follows the corrected surface on both Hessian
/// routes.** On the analytic route the reported Hessian is the CPKS
/// Hessian plus the library's dispersion Hessian, element by element and to
/// the bit, and the gradient likewise. Across routes, the wavenumbers of the
/// corrected surface agree to the finite-difference route's own error, and
/// the shift the correction causes agrees mode by mode.
#[test]
#[allow(clippy::too_many_lines)] // One validation, its jobs side by side.
fn a_frequency_job_follows_the_corrected_surface_on_both_hessian_routes() {
    let analytic = b3lyp_frequencies(true, true);
    let analytic_plain = b3lyp_frequencies(true, false);
    let differenced = b3lyp_frequencies(false, true);
    let differenced_plain = b3lyp_frequencies(false, false);

    let mol = molecule(WATER, 0, 1);
    let row = Parameters::for_functional("B3LYP").expect("row");
    let ctx = Ctx::new();
    let curvature = d3::hessian(
        &ctx,
        &mol.atoms,
        &row,
        Cutoffs::default(),
        qemicore_dft::dispersion::hessian::STEP,
    )
    .expect("dispersion hessian");
    let found = d3::run(
        &ctx,
        &mol.atoms,
        &row,
        Cutoffs::default(),
        Derivatives::Gradient,
    )
    .expect("d3");
    let (block, plain) = (
        analytic
            .freq_analytic
            .as_ref()
            .expect("analytic frequencies"),
        analytic_plain
            .freq_analytic
            .as_ref()
            .expect("analytic frequencies"),
    );
    for i in 0..9 {
        for j in 0..9 {
            assert_eq!(
                block.hessian_hartree_per_bohr2[i][j].to_bits(),
                (plain.hessian_hartree_per_bohr2[i][j] + curvature.matrix.get(i, j)).to_bits(),
                "({i}, {j})"
            );
        }
    }
    assert_eq!(
        bits(&block.gradient_hartree_per_bohr),
        bits(
            &found
                .add_to_gradient(&plain.gradient_hartree_per_bohr)
                .expect("sum")
        )
    );
    assert_eq!(
        analytic.energy.total.to_bits(),
        found
            .add_to_energy(analytic.energy.scf)
            .expect("sum")
            .to_bits()
    );
    let note = analytic.dispersion.as_ref().expect("block").hessian.clone();
    assert!(
        note.expect("hessian note")
            .contains("analytic electronic Hessian")
    );
    let note = differenced
        .dispersion
        .as_ref()
        .expect("block")
        .hessian
        .clone();
    assert!(
        note.expect("hessian note")
            .contains("finite differences of the corrected gradient")
    );

    let fd = &differenced.freq.as_ref().expect("frequencies").wavenumbers;
    let fd_plain = &differenced_plain
        .freq
        .as_ref()
        .expect("frequencies")
        .wavenumbers;
    let vibrational =
        |w: &[f64]| -> Vec<f64> { w.iter().copied().filter(|v| v.abs() > 100.0).collect() };
    let (a, a0, f, f0) = (
        vibrational(&block.wavenumbers),
        vibrational(&plain.wavenumbers),
        vibrational(fd),
        vibrational(fd_plain),
    );
    assert_eq!((a.len(), a0.len(), f.len(), f0.len()), (3, 3, 3, 3));
    let mut worst_total = 0.0_f64;
    let mut worst_shift = 0.0_f64;
    for k in 0..3 {
        let (shift_analytic, shift_fd) = (a[k] - a0[k], f[k] - f0[k]);
        println!(
            "mode {k}: analytic {:.4} (plain {:.4}, shift {shift_analytic:+.4}); \
             finite difference {:.4} (plain {:.4}, shift {shift_fd:+.4}) cm-1",
            a[k], a0[k], f[k], f0[k]
        );
        worst_total = worst_total.max((a[k] - f[k]).abs());
        worst_shift = worst_shift.max((shift_analytic - shift_fd).abs());
        assert!(shift_analytic.abs() > 1e-3, "the correction moves mode {k}");
    }
    println!("routes differ by {worst_total:.3e} cm-1; the shifts by {worst_shift:.3e} cm-1");
    // Measured: 6.9e-2 cm-1 (the finite-difference route's own error) and
    // 2.0e-5 cm-1.
    assert!(worst_total < 0.2, "{worst_total}");
    assert!(worst_shift < 1e-3, "{worst_shift}");
    // PySCF 2.13, run independently: RKS "b3lyp5" (VWN5, as this B3LYP),
    // def2-SVP, grid level 5, its analytic Hessian plus the D3(BJ) Hessian by
    // pyscf/hessian/dispersion.py's procedure (central differences of
    // dftd3 1.4.0's gradient at 1e-5 Bohr), harmonic analysis with and
    // without: shifts +0.02355, -0.05410, -0.07640 cm-1 against wavenumbers
    // 1588.74, 3928.38, 4036.47 (the absolute values differ by the grids).
    for (k, pyscf) in [0.023_549_3, -0.054_098_54, -0.076_403_18]
        .into_iter()
        .enumerate()
    {
        let shift = a[k] - a0[k];
        assert!(
            (shift - pyscf).abs() < 1e-3,
            "mode {k}: {shift} against PySCF's {pyscf}"
        );
    }
    // Thermochemistry follows: the zero-point energies differ by the shift.
    assert!(
        (block.zero_point_energy - plain.zero_point_energy).abs() > 0.0,
        "the zero-point energy follows the corrected modes"
    );
}

/// **Saddle searches, reaction paths and bands follow the corrected
/// surface.** UHF/STO-3G H₃ with D3(BJ): each job converges, reports the
/// corrected energy at the structure it reaches, and states how the
/// correction entered its Hessian.
#[test]
fn saddle_path_and_band_jobs_run_on_the_corrected_surface() {
    for (value, curvature) in [
        (
            serde_json::json!({"mol":{"geom":GUESS,"mult":2},
                "method":{"method":"UHF","basis":"STO-3G","dispersion":"d3bj"},
                "task":{"prop":"saddle"}}),
            true,
        ),
        (
            serde_json::json!({"mol":{"geom":SADDLE,"mult":2},
                "method":{"method":"UHF","basis":"STO-3G","dispersion":"d3bj"},
                "task":{"prop":"irc"},
                "engine":{"irc":{"max_steps":3,"gradient_threshold":1e-12}}}),
            true,
        ),
        (
            serde_json::json!({"mol":{"geom":REACTANT.replace("0.712", "0.900"),"mult":2},
                "product":{"geom":PRODUCT.replace("2.088", "1.900"),"mult":2},
                "method":{"method":"UHF","basis":"STO-3G","dispersion":"d3bj"},
                "task":{"prop":"neb"},
                "engine":{"neb":{"images":3,"max_iterations":8}}}),
            false,
        ),
    ] {
        let job = spec(&value);
        let result = run(&job);
        let block = result.dispersion.as_ref().expect("block");
        assert!(block.gradient_added);
        assert_eq!(block.parameters_label, "hf");
        assert_eq!(block.hessian.is_some(), curvature, "{}", job.task.prop);
        assert_eq!(
            result.energy.total.to_bits(),
            (result.energy.scf + block.energy).to_bits()
        );
        match job.task.prop.as_str() {
            "saddle" => assert!(result.opt.as_ref().expect("search").converged),
            "irc" => assert!(result.irc.is_some()),
            _ => assert!(result.neb.is_some()),
        }
    }
}

/// **An anharmonic analysis runs at a minimum of the corrected surface.**
/// RHF-D3(BJ)/STO-3G water optimised, then analysed: the stationarity check
/// passes only because the optimiser and the analysis see the same surface.
#[test]
fn an_anharmonic_analysis_runs_at_a_minimum_of_the_corrected_surface() {
    let optimized = run(&spec(&serde_json::json!({"mol":{"geom":WATER},
        "method":{"method":"RHF","basis":"STO-3G","dispersion":"d3bj"},
        "task":{"prop":"optimize"},"engine":{"convergence":1e-10}})));
    let opt = optimized.opt.as_ref().expect("optimization");
    assert!(opt.converged);
    let mut geometry = String::new();
    for (symbol, position) in opt.symbols.iter().zip(&opt.geometry) {
        writeln!(
            geometry,
            "{symbol} {:.18} {:.18} {:.18}",
            Length::bohr(position[0]).as_angstrom(),
            Length::bohr(position[1]).as_angstrom(),
            Length::bohr(position[2]).as_angstrom()
        )
        .expect("a string takes the line");
    }
    let result = run(&spec(&serde_json::json!({"mol":{"geom":geometry},
        "method":{"method":"RHF","basis":"STO-3G","dispersion":"d3bj"},
        "task":{"prop":"anharmonic"},
        "engine":{"convergence":1e-10,"anharmonic":{"vci":{"max_total_quanta":4}}}})));
    assert!(result.anharmonic.is_some());
    let block = result.dispersion.as_ref().expect("block");
    assert!(block.hessian.is_some());
}

/// **The extras that converge references of their own stay refused**, by
/// name and with a remediation.
#[test]
fn rotor_scans_and_isotopologue_spectra_stay_refused() {
    let job = spec(&serde_json::json!({"mol":{"geom":WATER},
        "method":{"method":"RHF","basis":"STO-3G","dispersion":"d3bj"},
        "task":{"prop":"frequencies"},
        "engine":{"hessian_response":"analytic",
                  "isotope_spectrum":{"max_isotopologues":4,"max_mode_work":1000}}}));
    let error = workflow::plan(&job, u64::MAX).expect_err("refused");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(
        error.to_string().contains("engine.isotope_spectrum"),
        "{error}"
    );
    assert!(!workflow::remediation::for_error(&error, &job).is_empty());
}

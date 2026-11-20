//! Numerical derivatives through the job layer: the correlated total-energy
//! gradient (MP2, CCSD, CCSD(T)) and the semi-numerical Hessian of the two
//! levels with an analytic gradient and no analytic Hessian (SCAN, and
//! Hartree–Fock in C-PCM).
//!
//! # The references
//!
//! PySCF 2.13.1 (`tests/fixtures` holds no file: the numbers are written out
//! here, with the script that made them described beside each), run at the
//! same geometry and basis, all-electron unless stated, SCF to 1e-12:
//!
//! - **Analytic correlated gradients.** `mp.MP2(mf).nuc_grad_method()`,
//!   `cc.CCSD(mf).nuc_grad_method()`, `pyscf.grad.ccsd_t`, and the
//!   unrestricted `UMP2`/`UCCSD` gradients. A numerical gradient of the
//!   reference energy would miss these by the correlation gradient, which on
//!   water is 4e-3 to 3e-2 Ha/bohr — the bug the old refusal guarded against.
//! - **An MP2 minimum.** scipy BFGS on PySCF's analytic MP2/cc-pVDZ
//!   gradient to 1e-7 Ha/bohr.
//! - **Frequencies.** MP2/6-31G: central differences (5e-3 bohr) of PySCF's
//!   analytic MP2 gradients at PySCF's MP2 minimum. SCAN/def2-SVP: PySCF's
//!   analytic meta-GGA Hessian on a (350, 302) grid, unpruned, at the
//!   qemicore SCAN minimum.

use std::fmt::Write as _;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::plan::CostEstimate;
use qemicore_common::schema::result::{CalcResult, Status};

/// The water geometry every gradient comparison is made at (Å), away from
/// any minimum so every component is non-trivial.
const WATER: &str =
    "O 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161";

fn spec(json: &serde_json::Value) -> JobSpec {
    JobSpec::from_json(&json.to_string()).expect("job spec")
}

fn run(json: &serde_json::Value) -> CalcResult {
    qemicore_workflow::execute(&Ctx::new(), &spec(json)).expect("execution")
}

fn gradient(result: &CalcResult) -> Vec<[f64; 3]> {
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    result
        .gradient
        .as_ref()
        .expect("a gradient block")
        .components
        .clone()
}

fn largest_difference(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    a.iter()
        .zip(b)
        .flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs()))
        .fold(0.0, f64::max)
}

fn refused(json: &serde_json::Value, needles: &[&str]) {
    // A door refuses with an error before any result exists; a refusal
    // after resolution is a failed result carrying it.
    let error = match qemicore_workflow::execute(&Ctx::new(), &spec(json)) {
        Err(error) => error,
        Ok(result) => {
            assert_eq!(result.status, Status::Fail, "{json}");
            result.error.expect("an error")
        }
    };
    assert_eq!(error.code(), "UNSUPPORTED", "{error:?}");
    let text = error.to_string();
    for needle in needles {
        assert!(text.contains(needle), "{needle:?} not in {text}");
    }
    // The plan refuses it from the same door, before anything runs.
    let plan = qemicore_workflow::plan::plan(&spec(json), u64::MAX).expect_err("plan refuses");
    assert_eq!(plan.code(), "UNSUPPORTED");
}

/// PySCF's analytic all-electron MP2/cc-pVDZ gradient at [`WATER`].
const MP2_GRADIENT: [[f64; 3]; 3] = [
    [0.0, 0.0, -0.011_566_791],
    [0.0, -0.002_402_721, 0.005_783_396],
    [0.0, 0.002_402_721, 0.005_783_396],
];
/// The same with the oxygen 1s frozen (`frozen=1`).
const MP2_FROZEN_GRADIENT: [[f64; 3]; 3] = [
    [0.0, 0.0, -0.012_255_628],
    [0.0, -0.002_832_311, 0.006_127_814],
    [0.0, 0.002_832_311, 0.006_127_814],
];
/// PySCF's analytic RHF/cc-pVDZ gradient at [`WATER`].
const RHF_GRADIENT: [[f64; 3]; 3] = [
    [0.0, 0.0, 0.015_941_384],
    [0.0, 0.010_002_905, -0.007_970_692],
    [0.0, -0.010_002_905, -0.007_970_692],
];

/// What central differences of an MP2 energy at 1e-3 bohr, with the SCF at
/// its default convergence, promise against the analytic gradient: measured
/// 1.5e-7 Ha/bohr (the O(h²) truncation), held at about six times that.
const MP2_TOLERANCE: f64 = 1e-6;

#[test]
fn the_mp2_gradient_is_the_gradient_of_the_mp2_energy() {
    let job = |frozen: Option<&str>| {
        let mut method = serde_json::json!({"method": "MP2", "basis": "cc-pVDZ"});
        if let Some(frozen) = frozen {
            method["frozen_core"] = frozen.into();
        }
        run(
            &serde_json::json!({"mol": {"geom": WATER}, "method": method, "task": {"prop": "gradient"}}),
        )
    };
    let all = job(None);
    let found = gradient(&all);
    let block = all.gradient.as_ref().unwrap();
    assert_eq!(block.method, "finite-difference");
    assert_eq!(block.step, Some(1e-3));
    let error = largest_difference(&found, &MP2_GRADIENT);
    assert!(
        error < MP2_TOLERANCE,
        "MP2 gradient off PySCF's analytic one by {error:e}"
    );
    // The guard on the old bug: a reference gradient under the MP2 label
    // would sit on the RHF gradient, 2.7e-2 Ha/bohr away.
    assert!(largest_difference(&found, &RHF_GRADIENT) > 2e-2);
    let statement = all
        .warnings
        .iter()
        .find(|w| w.code == "NUMERICAL_GRADIENT")
        .expect("the route is stated");
    for needle in [
        "MP2 gradient is numerical",
        "step 1e-3 bohr",
        "6N = 18 energies",
    ] {
        assert!(
            statement.message.contains(needle),
            "{needle}: {}",
            statement.message
        );
    }
    assert_eq!(
        all.status,
        Status::Ok,
        "an Info statement does not degrade the result"
    );

    let frozen = gradient(&job(Some("conventional")));
    let error = largest_difference(&frozen, &MP2_FROZEN_GRADIENT);
    assert!(
        error < MP2_TOLERANCE,
        "frozen-core MP2 gradient off by {error:e}"
    );
    // Freezing the core moves the gradient by 7e-4: the frozen core reached
    // every displaced energy.
    assert!(largest_difference(&frozen, &found) > 5e-4);
}

#[test]
fn coupled_cluster_and_open_shell_gradients_match_the_analytic_ones() {
    let water = |method: &str| {
        serde_json::json!({"mol": {"geom": WATER}, "method": {"method": method, "basis": "6-31G"},
                           "task": {"prop": "gradient"}})
    };
    let radical = |method: &str| {
        serde_json::json!({"mol": {"geom": "O 0 0 0\nH 0 0 0.98", "mult": 2},
                           "method": {"method": method, "basis": "6-31G"},
                           "task": {"prop": "gradient"}})
    };
    // PySCF CCSD / UMP2 / UCCSD analytic gradients, 6-31G. For CCSD(T)
    // PySCF's central differences of its own CCSD(T) energy at the same
    // 1e-3 bohr step (its `grad.ccsd_t` driver disagreed with those
    // differences by 9e-4 Ha/bohr and is not used).
    let cases: [(serde_json::Value, [[f64; 3]; 3], f64); 4] = [
        (
            water("CCSD"),
            [
                [0.0, 0.0, -0.009_676_262],
                [0.0, -0.023_347_796, 0.004_838_131],
                [0.0, 0.023_347_796, 0.004_838_131],
            ],
            CC_TOLERANCE,
        ),
        (
            water("CCSD(T)"),
            [
                [0.0, 0.0, -0.010_792_474],
                [0.0, -0.023_986_596, 0.005_396_230],
                [0.0, 0.023_986_596, 0.005_396_230],
            ],
            CC_TOLERANCE,
        ),
        (
            radical("MP2"),
            [
                [0.0, 0.0, 0.009_666_017],
                [0.0, 0.0, -0.009_666_017],
                [0.0; 3],
            ],
            MP2_TOLERANCE,
        ),
        (
            radical("CCSD"),
            [
                [0.0, 0.0, 0.014_188_031],
                [0.0, 0.0, -0.014_188_031],
                [0.0; 3],
            ],
            CC_TOLERANCE,
        ),
    ];
    for (job, reference, tolerance) in cases {
        let found = gradient(&run(&job));
        let reference = &reference[..found.len()];
        let error = largest_difference(&found, reference);
        assert!(
            error < tolerance,
            "{job}: off the analytic gradient by {error:e}"
        );
    }
}

/// What the numerical coupled-cluster gradient promises: measured 1.6e-7
/// (CCSD) and 1.4e-7 (UCCSD) Ha/bohr against the analytic gradients, with
/// the amplitudes at their default residual of 1e-7.
const CC_TOLERANCE: f64 = 1e-6;

#[test]
fn an_mp2_optimisation_reaches_the_mp2_minimum() {
    let result = run(&serde_json::json!({
        "mol": {"geom": WATER}, "method": {"method": "MP2", "basis": "cc-pVDZ"},
        "task": {"prop": "optimize"}
    }));
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    let opt = result.opt.as_ref().expect("an optimisation block");
    assert!(opt.converged);
    let g = &opt.geometry;
    let r = |a: usize, b: usize| {
        let (p, q) = (g[a], g[b]);
        ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
    };
    let (oh1, oh2, hh) = (r(0, 1), r(0, 2), r(1, 2));
    let angle = ((oh1 * oh1 + oh2 * oh2 - hh * hh) / (2.0 * oh1 * oh2))
        .acos()
        .to_degrees();
    // PySCF: r(OH) = 1.822344 bohr, angle 101.9305 degrees, E = -76.2309893735
    // (scipy BFGS on the analytic gradient to 1e-7). Measured here: 1.822350
    // bohr and 101.9216 degrees, inside what the optimiser's own force
    // criterion (4.5e-4 Ha/bohr) leaves; the energy within 2e-9.
    assert!(
        (oh1 - 1.822_344).abs() < 1e-4 && (oh2 - 1.822_344).abs() < 1e-4,
        "{oh1} {oh2}"
    );
    assert!((angle - 101.930_5).abs() < 0.05, "{angle}");
    let energy = result.energy.total;
    assert!((energy - (-76.230_989_373_5)).abs() < 1e-7, "{energy}");
}

#[test]
fn mp2_frequencies_are_differences_of_the_numerical_gradient() {
    // PySCF's MP2/6-31G minimum (Å) and its wavenumbers there from central
    // differences (5e-3 bohr) of analytic MP2 gradients, with the
    // most-abundant-isotope masses qemicore uses: 1662.765, 3656.972,
    // 3833.207. Measured here: 1662.762, 3656.973, 3833.202.
    let geometry = "O 0 0 0.101099741\nH 0 0.794828410 -0.462815871\nH 0 -0.794828410 -0.462815871";
    let result = run(&serde_json::json!({
        "mol": {"geom": geometry}, "method": {"method": "MP2", "basis": "6-31G"},
        "task": {"prop": "frequencies"}
    }));
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    let freq = result.freq.as_ref().expect("frequencies");
    assert!(
        freq.infrared.is_none() && freq.raman.is_none(),
        "no correlated intensities"
    );
    let modes: Vec<f64> = freq
        .wavenumbers
        .iter()
        .copied()
        .filter(|w| *w > 100.0)
        .collect();
    assert_eq!(modes.len(), 3);
    for (found, reference) in modes.iter().zip([1662.765, 3656.972, 3833.207]) {
        assert!(
            (found - reference).abs() < MP2_FREQUENCY_TOLERANCE,
            "{found} vs {reference}"
        );
    }
    let statement = result
        .warnings
        .iter()
        .find(|w| w.code == "NUMERICAL_GRADIENT")
        .unwrap();
    assert!(
        statement
            .message
            .contains("finite differences of finite differences")
    );
}

/// Wavenumbers of the doubly numerical MP2 Hessian against differences of
/// the analytic gradient, cm⁻¹: measured 6e-3.
const MP2_FREQUENCY_TOLERANCE: f64 = 0.05;

#[test]
fn the_plan_prices_a_numerical_gradient_by_its_energies() {
    let single = |prop: &str| {
        qemicore_workflow::plan::plan(
            &spec(&serde_json::json!({"mol": {"geom": WATER},
                "method": {"method": "MP2", "basis": "cc-pVDZ"}, "task": {"prop": prop}})),
            u64::MAX,
        )
        .expect("plan")
        .cost
    };
    let seconds = |cost: CostEstimate| match cost {
        CostEstimate::Predicted { seconds, model, .. } => (seconds, model),
        CostEstimate::NotYet { not_yet } => panic!("{not_yet}"),
    };
    let (energy, _) = seconds(single("energy"));
    let (gradient, model) = seconds(single("gradient"));
    assert!(
        (gradient / energy - 19.0).abs() < 1e-9,
        "{gradient} {energy}"
    );
    assert!(model.contains("19 MP2 energies"), "{model}");
    let (frequencies, _) = seconds(single("frequencies"));
    assert!((frequencies / energy - (1.0 + 18.0 + 18.0 * 19.0)).abs() < 1e-9);
    match single("optimize") {
        CostEstimate::NotYet { not_yet } => assert!(not_yet.contains("6N + 1 = 19 MP2 energies")),
        other @ CostEstimate::Predicted { .. } => panic!("{other:?}"),
    }
}

#[test]
fn what_the_numerical_route_does_not_run_is_refused_by_name() {
    let job = |method: serde_json::Value, task: serde_json::Value, engine: serde_json::Value| serde_json::json!({"mol": {"geom": WATER}, "method": method, "task": task, "engine": engine});
    let mp2 = serde_json::json!({"method": "MP2", "basis": "STO-3G"});
    let none = serde_json::json!({});
    refused(
        &job(
            mp2.clone(),
            serde_json::json!({"prop": "frequencies"}),
            serde_json::json!({"ir_response": "analytic"}),
        ),
        &["IR response route", "field dipole"],
    );
    // The intensities themselves are field properties
    // (tests/tests/field_spectra.rs); the HF finite-field Raman control is not.
    refused(
        &job(
            mp2.clone(),
            serde_json::json!({"prop": "frequencies"}),
            serde_json::json!({"raman_step": 0.01, "raman_field": 0.002}),
        ),
        &["engine.raman_field"],
    );
    refused(
        &job(
            mp2.clone(),
            serde_json::json!({"prop": "neb"}),
            none.clone(),
        ),
        &["elastic band"],
    );
    refused(
        &job(
            serde_json::json!({"method": "MP2", "basis": "STO-3G", "fno_threshold": 1e-4}),
            serde_json::json!({"prop": "gradient"}),
            none.clone(),
        ),
        &["frozen natural orbitals"],
    );
    refused(
        &job(
            serde_json::json!({"method": "PNO-CCSD", "basis": "cc-pVDZ"}),
            serde_json::json!({"prop": "gradient"}),
            serde_json::json!({"fock": "df"}),
        ),
        &["PNO-CCSD"],
    );
    refused(
        &job(
            serde_json::json!({"method": "CCSD", "basis": "cc-pVDZ"}),
            serde_json::json!({"prop": "gradient"}),
            serde_json::json!({"fock": "df"}),
        ),
        &["factorised"],
    );
    refused(
        &job(mp2, serde_json::json!({"prop": "anharmonic"}), none),
        &["numerical gradient (MP2)"],
    );
}

/// The SCAN/def2-SVP minimum qemicore reaches from [`WATER`], Å.
const SCAN_WATER: &str =
    "O 0 0 0.126699905\nH 0 0.753735387 -0.475615953\nH 0 -0.753735387 -0.475615953";

#[test]
fn scan_frequencies_come_from_differences_of_its_analytic_gradient() {
    let result = run(&serde_json::json!({
        "mol": {"geom": SCAN_WATER}, "method": {"method": "RHF", "functional": "SCAN", "basis": "def2-SVP"},
        "task": {"prop": "frequencies"}
    }));
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    let freq = result.freq.as_ref().expect("frequencies");
    assert!(freq.infrared.is_none() && freq.raman.is_none());
    assert!((freq.step - 5e-3).abs() < 1e-15, "{}", freq.step);
    // PySCF's analytic meta-GGA Hessian on an unpruned (500, 590) grid, same
    // masses: 1653.185, 3822.512, 3926.418. Measured here 1653.954,
    // 3823.191, 3926.678; the two quadratures differ (PySCF's own (350, 302)
    // grid puts the bend at 1661.7, while qemicore's moves by 0.1 between its
    // floor and an unpruned (500, 41) grid).
    let modes: Vec<f64> = freq
        .wavenumbers
        .iter()
        .copied()
        .filter(|w| *w > 100.0)
        .collect();
    assert_eq!(modes.len(), 3);
    for (found, reference) in modes.iter().zip([1653.185, 3822.512, 3926.418]) {
        assert!((found - reference).abs() < 1.5, "{found} vs {reference}");
    }
    let statement = result
        .warnings
        .iter()
        .find(|w| w.code == "SEMI_NUMERICAL_HESSIAN")
        .expect("stated");
    for needle in [
        "SCAN",
        "central differences of analytic gradients",
        "6N = 18",
        "No IR or Raman",
    ] {
        assert!(
            statement.message.contains(needle),
            "{needle}: {}",
            statement.message
        );
    }
}

fn frequencies_of(json: &serde_json::Value) -> Vec<f64> {
    let result = run(json);
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    result.freq.expect("frequencies").wavenumbers
}

#[test]
fn hf_frequencies_in_cpcm_come_from_differences_of_the_environment_gradient() {
    let cpcm = |geometry: &str, dielectric: f64, prop: &str| {
        serde_json::json!({"mol": {"geom": geometry},
            "method": {"method": "RHF", "basis": "6-31G", "solvent": "cpcm", "dielectric": dielectric},
            "task": {"prop": prop}})
    };
    let gas = |geometry: &str| {
        serde_json::json!({"mol": {"geom": geometry}, "method": {"method": "RHF", "basis": "6-31G"},
            "task": {"prop": "frequencies"}})
    };
    // Hydrogen fluoride at its C-PCM minimum: the one stretch from the
    // semi-numerical Hessian against the five-point second difference of
    // solvated energies (h = 0.01 bohr). Measured 4072.237 against 4072.122.
    let optimised = run(&cpcm("F 0 0 0\nH 0 0 0.92", 78.39, "optimize"));
    let g = &optimised.opt.as_ref().expect("optimised").geometry;
    let r = (g[1][2] - g[0][2]).abs();
    let at = |r: f64| {
        format!(
            "F 0 0 0\nH 0 0 {:.12}",
            r / qemicore_common::units::BOHR_PER_ANGSTROM
        )
    };
    let result = run(&cpcm(&at(r), 78.39, "frequencies"));
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "SEMI_NUMERICAL_HESSIAN")
    );
    let freq = result.freq.as_ref().unwrap();
    assert!(freq.infrared.is_none() && freq.raman.is_none());
    let stretch = freq.wavenumbers[0];
    let energy = |r: f64| run(&cpcm(&at(r), 78.39, "energy")).energy.total;
    let h = 0.01;
    let e: Vec<f64> = (-2..=2).map(|k| energy(r + f64::from(k) * h)).collect();
    let k = (-e[4] + 16.0 * e[3] - 30.0 * e[2] + 16.0 * e[1] - e[0]) / (12.0 * h * h);
    let (m_h, m_f) = (1.007_825_032_23, 18.998_403_16);
    let mu = m_h * m_f / (m_h + m_f) * 1_822.888_486;
    let omega = (k / mu).sqrt() * 219_474.631_370_5;
    assert!((stretch - omega).abs() < 0.5, "{stretch} vs {omega}");

    // Water, at its C-PCM minimum: the continuum moves the bend by 16 cm⁻¹
    // from the gas-phase Hessian at the same geometry, so a Hessian of
    // gas-phase gradients would be caught; and at ε = 1 the continuum is
    // vacuum, so the frequencies are the gas-phase ones.
    let water = "O 0 0 0.088384960\nH 0 0.780395330 -0.456458480\nH 0 -0.780395330 -0.456458480";
    let solvated = frequencies_of(&cpcm(water, 78.39, "frequencies"));
    let vacuum = frequencies_of(&gas(water));
    assert!(
        (solvated[0] - vacuum[0]).abs() > 10.0,
        "{solvated:?} {vacuum:?}"
    );
    let unit = frequencies_of(&cpcm(water, 1.0, "frequencies"));
    for (a, b) in unit.iter().zip(&vacuum) {
        assert!((a - b).abs() < 1e-6, "{unit:?} {vacuum:?}");
    }
}

#[test]
fn intensities_the_new_hessian_routes_cannot_carry_are_refused() {
    let scan = serde_json::json!({"method": "RHF", "functional": "SCAN", "basis": "def2-SVP"});
    let cpcm = serde_json::json!({"method": "RHF", "basis": "6-31G", "solvent": "cpcm", "dielectric": 78.39});
    let job = |method: &serde_json::Value, prop: &str, engine: serde_json::Value| serde_json::json!({"mol": {"geom": WATER}, "method": method, "task": {"prop": prop}, "engine": engine});
    refused(
        &job(
            &scan,
            "frequencies",
            serde_json::json!({"ir_response": "analytic"}),
        ),
        &["SCAN", "analytic IR"],
    );
    refused(
        &job(
            &scan,
            "frequencies",
            serde_json::json!({"hessian_response": "analytic"}),
        ),
        &["analytic Hessian"],
    );
    refused(&job(&scan, "anharmonic", serde_json::json!({})), &["SCAN"]);
    refused(
        &job(
            &cpcm,
            "frequencies",
            serde_json::json!({"ir_step": 0.01, "ir_response": "finite-difference"}),
        ),
        &["IR intensities"],
    );
    refused(
        &job(&cpcm, "neb", serde_json::json!({})),
        &["implicit solvent"],
    );
    // A Kohn–Sham Hessian of environment gradients is assembled for LDA, GGA
    // and global hybrids (`qemicore_solv::gradient::run_kohn_sham`), so the
    // door admits PBE. The one range-separated functional has two exchange
    // operators that gradient does not assemble, and stays refused in a
    // continuum — by the functional's own door, before the environment's.
    let functional = |name: &str| serde_json::json!({"method": "RHF", "functional": name, "basis": "6-31G", "solvent": "cpcm", "dielectric": 78.39});
    qemicore_workflow::plan::plan(
        &spec(&job(
            &functional("PBE"),
            "frequencies",
            serde_json::json!({}),
        )),
        u64::MAX,
    )
    .expect("the plan admits a GGA Hessian in a continuum");
    refused(
        &job(&functional("wB97M-V"), "frequencies", serde_json::json!({})),
        &["wB97M-V", "solvent model"],
    );
}

/// Ammonia, slightly pyramidal (Å): the planar inversion saddle is one
/// short search away.
const AMMONIA: &str = "N 0 0 0\nH 1.000000 0.000000 0.050000\nH -0.500000 0.866025 0.050000\nH -0.500000 -0.866025 0.050000";

/// How far from planar the four atoms are, bohr: the nitrogen's height
/// over the plane of the three hydrogens.
fn pyramidality(geometry: &[[f64; 3]]) -> f64 {
    let [n, a, b, c] = [geometry[0], geometry[1], geometry[2], geometry[3]];
    let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let normal = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let length = (normal[0].powi(2) + normal[1].powi(2) + normal[2].powi(2)).sqrt();
    ((n[0] - a[0]) * normal[0] + (n[1] - a[1]) * normal[1] + (n[2] - a[2]) * normal[2]).abs()
        / length
}

/// **Saddle searches and reaction paths run on every new route**: the
/// numerical MP2 surface, C-PCM Hartree–Fock and closed-shell SCAN, each
/// finding ammonia's planar inversion saddle from its own (semi-)numerical
/// Hessian, and a three-step path leaving it.
#[test]
fn saddle_searches_and_reaction_paths_run_on_the_new_routes() {
    let methods = [
        serde_json::json!({"method": "MP2", "basis": "STO-3G"}),
        serde_json::json!({"method": "RHF", "basis": "STO-3G", "solvent": "cpcm", "dielectric": 78.39}),
        serde_json::json!({"method": "RHF", "functional": "SCAN", "basis": "STO-3G"}),
    ];
    for method in methods {
        let result = run(
            &serde_json::json!({"mol": {"geom": AMMONIA}, "method": method,
                                             "task": {"prop": "saddle"}}),
        );
        assert_ne!(result.status, Status::Fail, "{method}: {:?}", result.error);
        let opt = result.opt.as_ref().expect("a saddle block");
        assert!(opt.converged, "{method}");
        assert_eq!(opt.sought, "saddle");
        assert!(
            pyramidality(&opt.geometry) < 1e-3,
            "{method}: {:?}",
            opt.geometry
        );
        let code = if method["method"] == "MP2" {
            "NUMERICAL_GRADIENT"
        } else {
            "SEMI_NUMERICAL_HESSIAN"
        };
        assert!(result.warnings.iter().any(|w| w.code == code), "{method}");

        let mut planar = String::new();
        for (symbol, p) in opt.symbols.iter().zip(&opt.geometry) {
            let a = |x: f64| x / qemicore_common::units::BOHR_PER_ANGSTROM;
            writeln!(
                planar,
                "{symbol} {:.10} {:.10} {:.10}",
                a(p[0]),
                a(p[1]),
                a(p[2])
            )
            .expect("a String takes every write");
        }
        let path = run(
            &serde_json::json!({"mol": {"geom": planar}, "method": method,
            "task": {"prop": "irc"}, "engine": {"irc": {"max_steps": 3}}}),
        );
        assert_ne!(path.status, Status::Fail, "{method}: {:?}", path.error);
        assert!(path.irc.is_some(), "{method}");
    }
}

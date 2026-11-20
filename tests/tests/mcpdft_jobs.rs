//! Multiconfiguration pair-density functional theory
//! (`method.method = "MC-PDFT"`) through the job layer.
//!
//! - **The library, to the bit.** A job is CASSCF called directly and
//!   [`qemicore_dft::mcpdft::run`] on its densities, on the job's own grid:
//!   every on-top functional the job layer names, and each state of a state
//!   average from its own densities in the shared orbitals.
//! - **PySCF.** H₂ in 6-31G and a two-singlet average of LiH in STO-3G
//!   against `pyscf.mcpdft`, the reference of the library's own test
//!   (`crates/qemicore-corr/tests/fixtures/MCPDFT.md`).
//! - **Identity.** `tPBE0` and `tPBE` with `pdft_lambda = 0.25` are one job;
//!   the functional, the fraction and the grid are in the identity; a CASSCF
//!   job gains no key.
//! - **Refusals.** Everything but the single-point energy, the multi-state
//!   names and `tLDA`, by name.
//!
//! Every active space is two electrons in two orbitals.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare method output to the bit and keep one scenario per function"
)]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, PairDensityInfo, Status};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::casscf::{self, CasscfResult};
use qemicore_dft::grid::MolecularGrid;
use qemicore_dft::mcpdft::{self, Hamiltonian, Method, PdftEnergy, Wavefunction};
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator, Repulsion, Screening,
};
use qemicore_scf::{ScfSettings, rhf};
use qemicore_tensor::dense::Matrix;

const H2: &str = "H 0 0 0\nH 0.3 0.4 0.55";
const LIH: &str = "Li 0 0 0\nH 0.76 0.95 1.02";
const BOHR: f64 = 0.529_177_210_903;
const SPACE: &str = r#""task":{"active_space":{"electrons":2,"orbitals":2}}"#;
const SINGLET: Sector = Sector { alpha: 1, beta: 1 };

/// The names the job layer takes.
const ON_TOP: [&str; 7] = [
    "tPBE", "tBLYP", "tSVWN", "ftPBE", "ftBLYP", "ftSVWN", "tPBE0",
];

fn job(geom: &str, body: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom}}},{body}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

/// An MC-PDFT job with the multireference block `block` and extra document
/// members `extra`.
fn pdft(geom: &str, basis: &str, block: &str, extra: &str) -> JobSpec {
    job(
        geom,
        &format!(
            r#""method":{{"method":"MC-PDFT","basis":"{basis}","multireference":{block}}},{SPACE}{extra}"#
        ),
    )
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

fn block(result: &CalcResult) -> &PairDensityInfo {
    result
        .multireference
        .as_ref()
        .and_then(|block| block.pdft.as_ref())
        .expect("the pair-density block")
}

/// The closed-shell reference of a job, built here the way the job builds
/// it, with what the pair-density energy reads.
struct Native {
    ctx: Ctx,
    basis: BasisSet,
    core: Matrix<f64>,
    overlap: Matrix<f64>,
    eri: Vec<f64>,
    coefficients: Matrix<f64>,
    occupied: usize,
    nuclear: f64,
    scf_total: f64,
    grid: MolecularGrid,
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
    let grid = MolecularGrid::build(
        &ctx,
        &mol,
        resolved.grid.expect("an MC-PDFT job has a grid"),
    )
    .expect("grid");
    Native {
        core: one(OneElectronOperator::Kinetic)
            .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
            .expect("core Hamiltonian"),
        overlap: one(OneElectronOperator::Overlap),
        eri,
        coefficients: scf.coefficients,
        occupied: scf.n_occupied,
        nuclear: scf.energy_nuclear,
        scf_total: scf.energy_total,
        grid,
        basis,
        ctx,
    }
}

impl Native {
    fn reference(&self) -> casscf::Reference<'_> {
        casscf::Reference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            eri: &self.eri,
            coefficients: &self.coefficients,
            electrons: 2 * self.occupied,
            nuclear_repulsion: self.nuclear,
        }
    }

    fn window(&self) -> ActiveSpace {
        active::window(self.occupied, self.coefficients.cols(), 2, 2).expect("window")
    }

    /// The library's energy of a state given by its densities in the
    /// orbitals of `result`.
    fn energy(
        &self,
        result: &CasscfResult,
        one: &[f64],
        two: &[f64],
        method: &Method,
    ) -> PdftEnergy {
        mcpdft::run(
            &self.ctx,
            &Hamiltonian {
                core_hamiltonian: &self.core,
                nuclear_repulsion: self.nuclear,
            },
            &Repulsion::Dense(self.eri.clone()),
            &Wavefunction {
                coefficients: &result.coefficients,
                core: &result.space.core,
                active: &result.space.active,
                one,
                two,
            },
            &method.functional,
            &self.basis,
            &self.grid,
        )
        .expect("mcpdft")
    }
}

fn spin_summed(density: &casci::OneParticleDensity) -> Vec<f64> {
    let m = density.alpha.rows();
    let mut out = Vec::with_capacity(m * m);
    for t in 0..m {
        for u in 0..m {
            out.push(density.alpha.get(t, u) + density.beta.get(t, u));
        }
    }
    out
}

/// **A state-specific job is CASSCF and the library's pair-density energy
/// called directly, to the bit**, for every functional the job layer names.
#[test]
fn a_job_is_casscf_and_the_pair_density_energy_called_directly_to_the_bit() {
    let reference = native(&pdft(H2, "6-31G", r#"{"on_top":"tPBE"}"#, ""));
    let optimised = casscf::run(
        &reference.ctx,
        &reference.reference(),
        &reference.window(),
        SINGLET,
        casscf::Settings::default(),
    )
    .expect("casscf");
    let one = spin_summed(&optimised.density);
    let casscf_job = run(&job(
        H2,
        &format!(r#""method":{{"method":"CASSCF","basis":"6-31G"}},{SPACE}"#),
    ));
    assert_eq!(
        casscf_job.energy.total.to_bits(),
        optimised.energy_total.to_bits()
    );
    for name in ON_TOP {
        let method = Method::named(name).expect(name);
        let energy = reference.energy(&optimised, &one, &optimised.two_particle_density, &method);
        let total = method
            .energy(optimised.energy_total, energy.total)
            .expect("hybrid");
        let result = run(&pdft(
            H2,
            "6-31G",
            &format!(r#"{{"on_top":"{}"}}"#, name.to_ascii_lowercase()),
            "",
        ));
        assert_eq!(result.plan.level, "MC-PDFT/6-31G");
        assert_eq!(result.energy.total.to_bits(), total.to_bits(), "{name}");
        assert_eq!(result.energy.scf.to_bits(), reference.scf_total.to_bits());
        let outer = result.multireference.as_ref().expect("block");
        assert_eq!(outer.method, "MC-PDFT");
        assert_eq!(outer.reported, format!("MC-PDFT ({name})"));
        // The CASSCF record is the CASSCF job's.
        assert_eq!(
            outer.casscf.as_ref().expect("casscf").iterations,
            optimised.iterations
        );
        assert!(outer.perturbation.is_none() && outer.baseline.is_empty());
        let info = block(&result);
        assert_eq!(info.on_top, name);
        assert_eq!(info.functional, method.functional.name());
        assert_eq!(info.lambda, method.lambda, "{name}");
        assert_eq!(info.grid.points, Some(reference.grid.len()));
        assert_eq!(info.states.len(), 1);
        let state = &info.states[0];
        assert_eq!(state.weight, 1.0);
        assert_eq!(state.energy.to_bits(), total.to_bits(), "{name}");
        assert_eq!(
            state.energy_pdft.to_bits(),
            energy.total.to_bits(),
            "{name}"
        );
        assert_eq!(
            state.energy_casscf.to_bits(),
            optimised.energy_total.to_bits()
        );
        assert_eq!(
            state.on_top_energy.to_bits(),
            energy.on_top.energy.to_bits(),
            "{name}"
        );
        assert_eq!(
            state.classical_energy.to_bits(),
            energy.classical.total().to_bits(),
            "{name}"
        );
        assert_eq!(
            state.grid_electrons.to_bits(),
            energy.on_top.electrons.to_bits()
        );
        assert!((state.grid_electrons - 2.0).abs() < 1e-5, "{name}");
        // The parts add up, and the hybrid lies between its two energies.
        assert!((state.energy_pdft - (state.classical_energy + state.on_top_energy)).abs() < 1e-12);
        if name == "tPBE0" {
            let (low, high) = (
                state.energy_pdft.min(state.energy_casscf),
                state.energy_pdft.max(state.energy_casscf),
            );
            assert!(low < state.energy && state.energy < high);
        }
        // What is not estimated is named, in the block and in the budget.
        assert!(info.not_estimated.contains("on-top quadrature"));
        assert!(
            result
                .unc
                .omitted
                .iter()
                .any(|omission| omission.contains("on-top functional's own error")),
            "{:?}",
            result.unc.omitted
        );
        println!(
            "H2/6-31G {name:6}: E {:.10} (E_PDFT {:.10}, E_ot {:.10}, CASSCF {:.10})",
            state.energy, state.energy_pdft, state.on_top_energy, state.energy_casscf
        );
    }
    // A fraction of one's own.
    let half = run(&pdft(
        H2,
        "6-31G",
        r#"{"on_top":"tPBE","pdft_lambda":0.5}"#,
        "",
    ));
    let plain = Method::named("tPBE").expect("tPBE");
    let energy = reference.energy(&optimised, &one, &optimised.two_particle_density, &plain);
    assert_eq!(
        half.energy.total.to_bits(),
        mcpdft::hybrid(0.5, optimised.energy_total, energy.total)
            .expect("hybrid")
            .to_bits()
    );
    let report = qemicore::common::report::markdown::render(&half).expect("report");
    assert!(
        report.contains("MC-PDFT: on-top functional `tPBE`"),
        "{report}"
    );
    assert_eq!(reference.ctx.memory().used(), 0);
}

/// **Each state of a state average is evaluated from its own densities in
/// the shared orbitals, to the bit**, and the job reports the target's
/// energy or the weighted average.
#[test]
fn a_state_average_evaluates_each_state_from_its_own_densities() {
    const BLOCK: &str = r#"{"on_top":"tPBE","states":2}"#;
    let spec = pdft(LIH, "STO-3G", BLOCK, "");
    let reference = native(&spec);
    let average = casscf::StateAverage::equal(2).expect("average");
    let optimised = casscf::run_state_averaged(
        &reference.ctx,
        &reference.reference(),
        &reference.window(),
        SINGLET,
        &average,
        casscf::Settings::default(),
    )
    .expect("state-averaged casscf");
    let states = optimised.state_average.as_ref().expect("states");
    let method = Method::named("tPBE").expect("tPBE");
    let result = run(&spec);
    let info = block(&result);
    assert_eq!(info.states.len(), 2);
    let mut averaged = 0.0;
    let mut energies = Vec::new();
    for (index, (state, listed)) in states.iter().zip(&info.states).enumerate() {
        let one = casci::one_particle_density_with(
            &reference.ctx,
            2,
            SINGLET,
            &state.wavefunction,
            casci::Solver::Auto,
        )
        .expect("one-particle density");
        let two = casscf::two_particle_density_with(
            &reference.ctx,
            2,
            SINGLET,
            &state.wavefunction,
            casci::Solver::Auto,
        )
        .expect("two-particle density");
        let energy = reference.energy(&optimised, &spin_summed(&one), &two, &method);
        assert_eq!(
            listed.energy.to_bits(),
            energy.total.to_bits(),
            "state {index}"
        );
        assert_eq!(
            listed.energy_casscf.to_bits(),
            state.energy_total.to_bits(),
            "state {index}"
        );
        assert_eq!(listed.weight, 0.5);
        averaged += listed.weight * listed.energy;
        energies.push(listed.energy);
    }
    // Not the averaged densities: the two states have two energies.
    assert!(energies[1] - energies[0] > 0.05, "{energies:?}");
    assert_eq!(
        info.states[1].excitation_energy.to_bits(),
        (energies[1] - energies[0]).to_bits()
    );
    assert_eq!(result.energy.total.to_bits(), averaged.to_bits());
    assert_eq!(
        result.multireference.as_ref().expect("block").reported,
        "MC-PDFT (tPBE)"
    );
    // A target reports that state's own energy.
    let targeted = run(&pdft(
        LIH,
        "STO-3G",
        r#"{"on_top":"tPBE","states":2,"target":1}"#,
        "",
    ));
    assert_eq!(targeted.energy.total.to_bits(), energies[1].to_bits());
    assert_eq!(
        targeted.multireference.as_ref().expect("block").reported,
        "MC-PDFT (tPBE), state 1"
    );
    assert_eq!(reference.ctx.memory().used(), 0);
}

/// **PySCF**: `pyscf.mcpdft` on H₂ at 1.4 Bohr in 6-31G and on the
/// two-singlet average of LiH in STO-3G, on a grid past the fine level, the
/// bond along no axis (the reference's own orientation is immaterial).
#[test]
fn the_energies_agree_with_pyscf() {
    const CONTROLS: &str =
        r#""energy_tolerance":1e-11,"gradient_tolerance":1e-8,"max_iterations":200"#;
    const GRID: &str = r#","engine":{"grid":{"radial":140,"angular_degree":53,"prune":false}}"#;
    // The bond direction of the library's test: a unit vector along no axis.
    let along = |distance: f64| [0.48, 0.6, 0.64].map(|component: f64| component * distance * BOHR);
    let [x, y, z] = along(1.4);
    let h2 = format!("H 0 0 0\nH {x:.15} {y:.15} {z:.15}");
    for (name, e_casscf, e_total) in [
        ("tPBE", -1.146_247_885_880_332_4, -1.166_443_854_987_434_7),
        ("ftPBE", -1.146_247_885_880_332_4, -1.169_872_488_170_929),
        ("tSVWN", -1.146_247_885_880_332_4, -1.135_564_085_779_218),
        ("tPBE0", -1.146_247_885_880_332_4, -1.161_394_862_710_659),
    ] {
        let result = run(&pdft(
            &h2,
            "6-31G",
            &format!(r#"{{"on_top":"{name}",{CONTROLS}}}"#),
            GRID,
        ));
        let state = &block(&result).states[0];
        println!(
            "H2 {name:6}: E {:.10} ({:+.1e} from PySCF), CASSCF {:+.1e}",
            result.energy.total,
            result.energy.total - e_total,
            state.energy_casscf - e_casscf
        );
        assert!((state.energy_casscf - e_casscf).abs() < 2e-8, "{name}");
        assert!((result.energy.total - e_total).abs() < 5e-7, "{name}");
    }
    let [x, y, z] = along(3.015);
    let lih = format!("Li 0 0 0\nH {x:.15} {y:.15} {z:.15}");
    for (name, e_casscf, e_states) in [
        (
            "tPBE",
            [-7.854_926_414_297_507, -7.725_835_672_261_383_5],
            [-7.913_733_558_990_929, -7.770_234_929_926_44],
        ),
        (
            "tPBE0",
            [-7.854_926_414_297_507, -7.725_835_672_261_383_5],
            [-7.899_031_772_817_574, -7.759_135_115_510_176],
        ),
    ] {
        let result = run(&pdft(
            &lih,
            "STO-3G",
            &format!(r#"{{"on_top":"{name}","states":2,{CONTROLS}}}"#),
            GRID,
        ));
        for (index, state) in block(&result).states.iter().enumerate() {
            println!(
                "LiH SA(2) state {index} {name:6}: E {:.10} ({:+.1e} from PySCF)",
                state.energy,
                state.energy - e_states[index]
            );
            assert!(
                (state.energy_casscf - e_casscf[index]).abs() < 5e-8,
                "{name} state {index}"
            );
            assert!(
                (state.energy - e_states[index]).abs() < 1e-6,
                "{name} state {index}"
            );
        }
    }
}

/// **Identity.** The functional, the fraction and the grid are in the
/// identity; `tPBE0` is tPBE at a quarter; a CASSCF job gains no key.
#[test]
fn the_functional_the_fraction_and_the_grid_are_the_identity() {
    let base = pdft(H2, "6-31G", r#"{"on_top":"tPBE"}"#, "");
    let document = canonical(&base);
    assert_eq!(document["method"]["method"], "MC-PDFT");
    assert_eq!(document["method"]["multireference"]["on_top"], "tPBE");
    assert_eq!(document["method"]["multireference"]["pdft_lambda"], 0.0);
    // The grid is resolved and written back, as for a Kohn-Sham job.
    assert!(document["engine"]["grid"]["radial"].is_u64(), "{document}");
    assert_eq!(
        id(&base),
        id(&pdft(H2, "6-31G", r#"{"on_top":"TPBE"}"#, ""))
    );
    assert_eq!(
        id(&base),
        id(&pdft(
            H2,
            "6-31G",
            r#"{"on_top":"tPBE","pdft_lambda":0}"#,
            ""
        ))
    );
    let hybrid = pdft(H2, "6-31G", r#"{"on_top":"tPBE0"}"#, "");
    assert_eq!(
        id(&hybrid),
        id(&pdft(
            H2,
            "6-31G",
            r#"{"on_top":"tPBE","pdft_lambda":0.25}"#,
            ""
        ))
    );
    assert_eq!(
        canonical(&hybrid)["method"]["multireference"]["on_top"],
        "tPBE"
    );
    let mut seen = vec![id(&base), id(&hybrid)];
    for (block, extra) in [
        (r#"{"on_top":"tBLYP"}"#, ""),
        (r#"{"on_top":"ftPBE"}"#, ""),
        (r#"{"on_top":"tPBE","pdft_lambda":0.5}"#, ""),
        (
            r#"{"on_top":"tPBE"}"#,
            r#","engine":{"grid":{"preset":"fine"}}"#,
        ),
        (r#"{"on_top":"tPBE","states":2}"#, ""),
    ] {
        let this = id(&pdft(H2, "6-31G", block, extra));
        assert!(!seen.contains(&this), "{block} {extra}");
        seen.push(this);
    }
    // A canonical document resolves to itself.
    let again: JobSpec = serde_json::from_value(canonical(&hybrid)).expect("document");
    assert_eq!(id(&again), id(&hybrid));
    // A CASSCF job is the document it was: no key, and no grid.
    let casscf = job(
        H2,
        &format!(r#""method":{{"method":"CASSCF","basis":"6-31G"}},{SPACE}"#),
    );
    let document = canonical(&casscf);
    for absent in ["on_top", "pdft_lambda", "ipea_shift", "regularizer"] {
        assert!(
            document["method"]["multireference"].get(absent).is_none(),
            "{absent}"
        );
    }
    assert!(document["engine"].get("grid").is_none(), "{document}");
    assert!(!seen.contains(&id(&casscf)));
}

/// **Refusals, by name, from every entry point.**
#[test]
fn everything_but_the_single_point_energy_is_refused_by_name() {
    const ON: &str = r#"{"on_top":"tPBE"}"#;
    for (block, extra, code, needle) in [
        (
            ON,
            r#","engine":{"fock":"df"}"#,
            "UNSUPPORTED",
            "engine.fock",
        ),
        (
            ON,
            r#","engine":{"cholesky_threshold":1e-6}"#,
            "UNSUPPORTED",
            "engine.cholesky_threshold",
        ),
        ("{}", "", "INVALID_INPUT", "method.multireference.on_top"),
        (
            r#"{"on_top":"PBE"}"#,
            "",
            "INVALID_INPUT",
            "method.multireference.on_top",
        ),
        (r#"{"on_top":"tLDA"}"#, "", "UNSUPPORTED", "tSVWN"),
        (
            r#"{"on_top":"tPBE","pdft_lambda":1.5}"#,
            "",
            "INVALID_INPUT",
            "method.multireference.pdft_lambda",
        ),
        (
            r#"{"on_top":"tPBE","contraction":"pc"}"#,
            "",
            "INVALID_INPUT",
            "method.multireference.contraction",
        ),
        (
            r#"{"on_top":"tPBE","ipea_shift":0.25}"#,
            "",
            "INVALID_INPUT",
            "method.multireference.ipea_shift",
        ),
        (
            r#"{"on_top":"tPBE","states":2,"multistate":"qd"}"#,
            "",
            "INVALID_INPUT",
            "method.multireference.multistate",
        ),
    ] {
        for error in refusals(&pdft(H2, "6-31G", block, extra)) {
            assert_eq!(error.code(), code, "{block} {extra}: {error}");
            assert!(
                error.to_string().contains(needle),
                "{block} {extra}: {error}"
            );
        }
    }
    for (body, needle) in [
        (
            r#""method":{"method":"MC-PDFT","basis":"6-31G","multireference":{"on_top":"tPBE"}},"task":{"prop":"gradient","active_space":{"electrons":2,"orbitals":2}}"#,
            "task.prop",
        ),
        (
            r#""method":{"method":"MC-PDFT","basis":"6-31G","multireference":{"on_top":"tPBE"}},"task":{"prop":"optimize","active_space":{"electrons":2,"orbitals":2}}"#,
            "task.prop",
        ),
        (
            r#""method":{"method":"MC-PDFT","basis":"6-31G","multireference":{"on_top":"tPBE"}},"task":{"prop":"frequencies","active_space":{"electrons":2,"orbitals":2}}"#,
            "task.prop",
        ),
        (
            r#""method":{"method":"MC-PDFT","basis":"6-31G","multireference":{"on_top":"tPBE"}},"task":{"prop":"dipole","active_space":{"electrons":2,"orbitals":2}}"#,
            "task.prop",
        ),
        (
            r#""method":{"method":"MC-PDFT","basis":"6-31G","multireference":{"on_top":"tPBE"}},"task":{"prop":"polarizability","active_space":{"electrons":2,"orbitals":2}}"#,
            "task.prop",
        ),
        (
            r#""method":{"method":"MC-PDFT","basis":"6-31G","functional":"PBE","multireference":{"on_top":"tPBE"}},"task":{"active_space":{"electrons":2,"orbitals":2}}"#,
            "method.functional",
        ),
        (
            r#""method":{"method":"MC-PDFT","basis":"6-31G","dispersion":"d3bj","multireference":{"on_top":"tPBE"}},"task":{"active_space":{"electrons":2,"orbitals":2}}"#,
            "method.dispersion",
        ),
        (
            r#""method":{"method":"MC-PDFT","basis":"6-31G","solvent":"water","multireference":{"on_top":"tPBE"}},"task":{"active_space":{"electrons":2,"orbitals":2}}"#,
            "method.solvent",
        ),
        (
            r#""method":{"method":"MC-PDFT","basis":"cc-pV[DT]Z","multireference":{"on_top":"tPBE"}},"task":{"active_space":{"electrons":2,"orbitals":2}}"#,
            "basis-set ladder",
        ),
        (
            r#""method":{"method":"MC-PDFT","basis":"6-31G","multireference":{"on_top":"tPBE"}},"task":{"fcidump":true,"active_space":{"electrons":2,"orbitals":2}}"#,
            "task.fcidump",
        ),
        (
            r#""method":{"method":"MC-PDFT","basis":"6-31G","multireference":{"on_top":"tPBE"}},"task":{"target":"1 kcal/mol","active_space":{"electrons":2,"orbitals":2}}"#,
            "task.target",
        ),
        (
            r#""method":{"method":"CMS-PDFT","basis":"6-31G","multireference":{"on_top":"tPBE","states":2}},"task":{"active_space":{"electrons":2,"orbitals":2}}"#,
            "CMS-PDFT",
        ),
        (
            r#""method":{"method":"XMS-PDFT","basis":"6-31G"}"#,
            "XMS-PDFT",
        ),
        (r#""method":{"method":"L-PDFT","basis":"6-31G"}"#, "L-PDFT"),
    ] {
        for error in refusals(&job(H2, body)) {
            assert_eq!(error.code(), "UNSUPPORTED", "{body}: {error}");
            assert!(error.to_string().contains(needle), "{body}: {error}");
        }
    }
    // No active space: the field is named, as for CASSCF.
    let error = refusal(workflow::execute(
        &Ctx::new(),
        &job(
            H2,
            r#""method":{"method":"MC-PDFT","basis":"6-31G","multireference":{"on_top":"tPBE"}}"#,
        ),
    ));
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    assert!(error.to_string().contains("task.active_space"), "{error}");
    // The ECP and X2C routes have no such method.
    for method in ["ECP-MC-PDFT", "X2C-MC-PDFT"] {
        let error = refusal(workflow::execute(
            &Ctx::new(),
            &job(
                H2,
                &format!(
                    r#""method":{{"method":"{method}","basis":"6-31G","multireference":{{"on_top":"tPBE"}}}},{SPACE}"#
                ),
            ),
        ));
        assert!(error.to_string().contains(method), "{method}: {error}");
    }
    // The on-top members are refused on the other multireference methods.
    let error = refusal(workflow::execute(
        &Ctx::new(),
        &job(
            H2,
            &format!(
                r#""method":{{"method":"CASSCF","basis":"6-31G","multireference":{{"on_top":"tPBE"}}}},{SPACE}"#
            ),
        ),
    ));
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    assert!(
        error.to_string().contains("method.multireference.on_top"),
        "{error}"
    );
    // The capabilities document carries the functionals and the grid
    // finding.
    let document = workflow::capabilities_document().expect("capabilities");
    let caps = &document["mcpdft"];
    assert_eq!(caps["on_top"], serde_json::json!(ON_TOP));
    assert!(caps["budget"].as_str().expect("budget").contains("4Π/ρ²"));
}

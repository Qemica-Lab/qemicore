//! Excited states through the job layer: `task.prop = "excitations"`.
//!
//! The methods are validated where they live, in `qemicore-dft` (CIS, TDHF,
//! TDA, TDDFT) and `qemicore-corr` (EOM-CCSD). What is held here is the
//! wiring: that a `JobSpec` asking for excited states reaches the method its
//! level names with the reference its SCF converged, that the numbers the
//! method returns are the numbers the result, its JSON and its report carry,
//! and that every request this build cannot answer with excited states is
//! refused in words that say so.
//!
//! # The references
//!
//! - **Direct.** Each method called on a reference assembled here from
//!   geometry — the job's own resolved SCF settings, grid and functional —
//!   must return the job's states to the bit: the job layer adds nothing and
//!   loses nothing.
//! - **Closed form.** Hydrogen in a minimal basis has one occupied and one
//!   virtual orbital, so every response matrix is a number: `ω = Δ + 2K − J`
//!   and `Δ − J` for the CIS singlet and triplet, `ω² = (Δ − J + K)(Δ − J +
//!   3K)` and `(Δ − J + K)(Δ − J − K)` for TDHF, from two orbital energies
//!   and two MO integrals computed here with explicit loops. The values are
//!   the ones `crates/qemicore-dft/tests/tddft_exact.rs` records.
//! - **Exact.** For two electrons EOM-CCSD is full configuration
//!   interaction, so an H₂ job is held to the eigenvalues of the determinant
//!   Hamiltonian, spin-resolved by `⟨S²⟩`, which shares no code with the
//!   amplitude equations.
//! - **Published.** Water in cc-pVDZ at the geometry of PySCF's regression
//!   suite (`pyscf/cc/test/test_eom_rccsd.py`, `test_eomee_ccsd_triplet` and
//!   `test_eomee_ccsd_singlet`), which asserts a lowest triplet at
//!   `0.2757159395886167` Eh and a lowest singlet at `0.3005716731825082` Eh
//!   to five places; the provenance of the two numbers is recorded in
//!   `crates/qemicore-corr/tests/eom_physics.rs`.

use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::{CalcResult, ExcitationsInfo, Status};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_corr::casci::Sector;
use qemicore_corr::cc::eom::{self, EomSettings};
use qemicore_corr::cc::{self, CcsdSettings, ccsd};
use qemicore_corr::sci;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::b3lyp::B3lyp;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_dft::tddft::spectrum::{self, Broadening, LineShape};
use qemicore_dft::tddft::{self, Molecular, casida, tda};
use qemicore_ints::{
    Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening, eri_index,
};
use qemicore_mol::Molecule;
use qemicore_scf::fock::FockContribution;
use qemicore_scf::rhf::{self, RhfResult};
use qemicore_scf::{ScfSettings, driver::FockBuild};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

/// What a job that keeps the four-index array holds beyond a Hartree-Fock
/// energy on the same basis: the energy holds the 8-fold packed array, the
/// job the full `8n⁴` beside it (the plan prices both).
fn kept_whole(n: u64) -> u64 {
    let pairs = n * (n + 1) / 2;
    8 * (n.pow(4) - pairs * (pairs + 1) / 2)
}

/// Water at the geometry of PySCF's coupled-cluster regression tests, as the
/// solvation, Kohn–Sham and multireference job tests write it.
const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
const H2: &str = "H 0 0 0\nH 0 0 0.74";
/// Hydrogen stretched far past the Coulson–Fischer point: the closed-shell
/// determinant is triplet-unstable.
const H2_STRETCHED: &str = "H 0 0 0\nH 0 0 2.5";

/// A small grid, so a Kohn–Sham job is seconds in the debug profile; the
/// direct calls use the same one, through the job's own resolved settings.
const GRID: &str = r#""grid":{"radial":35,"angular_degree":17,"prune":true}"#;

fn job(geom: &str, body: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom}}},{body}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

/// An excitation job on water in STO-3G: seven orbitals, five pairs, ten
/// occupied–virtual pairs.
fn water(method: &str, excitations: &str, engine: &str) -> JobSpec {
    job(
        WATER,
        &format!(
            r#""method":{{{method},"basis":"STO-3G"}},"task":{{"prop":"excitations","excitations":{{{excitations}}}}},"engine":{{{engine}}}"#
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

fn block(result: &CalcResult) -> &ExcitationsInfo {
    result.excitations.as_ref().expect("the excitations block")
}

/// A refusal, wherever it surfaced: before the run id exists it is an `Err`,
/// after it a failed result carrying the error.
fn refusal(outcome: qemicore::common::Result<CalcResult>) -> QError {
    match outcome {
        Err(error) => error,
        Ok(result) => result.error.expect("the job was refused"),
    }
}

/// The run id a job would carry.
fn id(spec: &JobSpec) -> String {
    workflow::plan(spec, u64::MAX).expect("plan").run_id
}

/// The canonical document a job's run id is taken over.
fn canonical(spec: &JobSpec) -> String {
    workflow::settings::canonical_spec(spec)
        .expect("canonical")
        .to_json()
        .expect("json")
}

fn molecule(spec: &JobSpec) -> Molecule {
    let format = qemicore::mol::io::Format::classify(&spec.mol.geom).expect("format");
    qemicore::mol::io::parse(&spec.mol.geom, format, spec.mol.charge, 1).expect("mol")
}

/// A converged closed-shell reference built here from geometry the way the
/// job builds it: the job's own resolved SCF settings and grid, and the
/// functional named here.
struct Native {
    ctx: Ctx,
    mol: Molecule,
    basis: BasisSet,
    settings: ScfSettings,
    xc: Option<XcContribution>,
    scf: RhfResult,
}

fn native(spec: &JobSpec, functional: Option<Box<dyn Functional>>, keep: bool) -> Native {
    let ctx = Ctx::new();
    let resolved = workflow::resolve(spec).expect("resolve");
    let mol = molecule(spec);
    let basis = BasisSet::build(&resolved.spec.method.basis, &mol).expect("basis");
    let xc = functional.map(|f| {
        XcContribution::new(&ctx, &mol, &basis, f, resolved.grid.expect("a grid"))
            .expect("functional")
    });
    let settings = ScfSettings {
        keep_integrals: keep,
        ..resolved.scf
    };
    let scf = rhf::run_with(
        &ctx,
        &mol,
        &basis,
        &MdEngine::new(),
        settings,
        xc.as_ref().map(|x| x as &dyn FockContribution),
    )
    .expect("scf");
    Native {
        ctx,
        mol,
        basis,
        settings,
        xc,
        scf,
    }
}

impl Native {
    /// One linear-response solve on this reference, called directly.
    fn response(&self, settings: tddft::Settings, full: bool) -> tddft::Excitations {
        let molecular = Molecular::new(
            &self.ctx,
            &self.mol,
            &self.basis,
            &MdEngine::new(),
            self.settings,
            &self.scf,
            self.xc.as_ref(),
        )
        .expect("molecular");
        let interaction = molecular.interaction(&self.ctx).expect("interaction");
        let reference = molecular
            .reference(&self.ctx, &self.scf, &interaction)
            .expect("reference");
        if full {
            casida::run(&self.ctx, &reference, settings)
        } else {
            tda::run(&self.ctx, &reference, settings)
        }
        .expect("excitations")
    }

    fn one_electron(&self, operator: OneElectronOperator) -> Matrix<f64> {
        MdEngine::new()
            .one_electron(
                &self.ctx,
                &self.mol,
                &self.basis,
                operator,
                Derivative::Value,
            )
            .expect("one-electron integrals")
    }

    fn core_hamiltonian(&self) -> Matrix<f64> {
        self.one_electron(OneElectronOperator::Kinetic)
            .axpy(
                1.0,
                &self.one_electron(OneElectronOperator::NuclearAttraction),
            )
            .expect("core Hamiltonian")
    }

    fn eri(&self) -> Vec<f64> {
        self.scf.eri.clone().map_or_else(
            || {
                MdEngine::new()
                    .eri_dense(
                        &self.ctx,
                        &self.basis,
                        Screening::default(),
                        Derivative::Value,
                    )
                    .expect("two-electron integrals")
            },
            qemicore_ints::EriArray::into_vec,
        )
    }

    fn position(&self) -> [Matrix<f64>; 3] {
        Axis::ALL.map(|axis| self.one_electron(OneElectronOperator::Dipole(axis)))
    }
}

/// The job's states against a direct solve's, to the bit: energies,
/// residuals, norms, intensities and the leading pairs.
fn assert_response_states(job: &ExcitationsInfo, direct: &[&tddft::Excitations]) {
    let mut expected: Vec<(&tddft::State, &str)> = direct
        .iter()
        .flat_map(|solve| solve.states.iter().map(|state| (state, solve.spin.name())))
        .collect();
    expected.sort_by(|p, q| p.0.energy.total_cmp(&q.0.energy));
    assert_eq!(job.states.len(), expected.len());
    for (got, (want, spin)) in job.states.iter().zip(expected) {
        assert_eq!(got.spin, spin);
        assert_eq!(got.energy.to_bits(), want.energy.to_bits());
        assert_eq!(got.energy_ev.to_bits(), want.energy_ev().to_bits());
        assert_eq!(
            got.wavelength_nm.expect("positive").to_bits(),
            want.wavelength_nm().to_bits()
        );
        assert_eq!(got.residual.to_bits(), want.residual.to_bits());
        assert_eq!(got.x_norm.expect("X").to_bits(), want.x_norm.to_bits());
        assert_eq!(got.y_norm.expect("Y").to_bits(), want.y_norm.to_bits());
        assert_eq!(got.spin_forbidden, want.spin_forbidden);
        if want.spin_forbidden {
            assert_eq!(got.oscillator_strength, None);
            assert_eq!(got.transition_dipole, None);
        } else {
            assert_eq!(
                got.oscillator_strength.expect("f").to_bits(),
                want.oscillator_strength.to_bits()
            );
            let dipole = got.transition_dipole.expect("dipole");
            for (component, reference) in dipole.iter().zip(&want.transition_dipole) {
                assert_eq!(component.to_bits(), reference.to_bits());
            }
        }
        assert_eq!(got.contributions.len(), want.contributions.len());
        for (pair, reference) in got.contributions.iter().zip(&want.contributions) {
            assert_eq!(
                (pair.occupied, pair.virtual_orbital),
                (reference.occupied, reference.virtual_orbital)
            );
            assert_eq!(pair.amplitude.to_bits(), reference.excitation.to_bits());
            assert_eq!(
                pair.weight.expect("weight").to_bits(),
                reference.weight.to_bits()
            );
            assert_eq!(
                pair.deexcitation.map(f64::to_bits),
                want.y.as_ref().map(|_| reference.deexcitation.to_bits())
            );
        }
    }
}

fn hf_both() -> &'static CalcResult {
    static RESULT: OnceLock<CalcResult> = OnceLock::new();
    RESULT.get_or_init(|| run(&water(r#""method":"RHF""#, r#""spin":"both""#, "")))
}

/// **A CIS job is CIS called directly, to the bit**, singlets and triplets
/// merged in ascending energy, with the solver's own account of itself.
#[test]
fn a_cis_job_is_the_method_called_directly_to_the_bit() {
    let spec = water(r#""method":"RHF""#, r#""spin":"both""#, "");
    let result = hf_both();
    let got = block(result);
    assert_eq!(got.method, "CIS");
    assert_eq!(result.plan.level, "RHF/STO-3G");
    assert_eq!((got.occupied, got.virtuals, got.roots), (5, 2, 3));
    assert_eq!(got.approximation.as_deref(), Some("tda"));
    assert_eq!(got.integrals, "dense");
    assert_eq!(got.gauge, "length");
    assert_eq!(got.spin, "both");

    let reference = native(&spec, None, false);
    // The ground state is the job's own SCF, untouched by the property.
    assert_eq!(
        result.energy.total.to_bits(),
        reference.scf.energy_total.to_bits()
    );
    assert_eq!(
        result.energy.scf.to_bits(),
        reference.scf.energy_total.to_bits()
    );
    assert_eq!(result.energy.correlation, None);
    let singlets = reference.response(tddft::Settings::default(), false);
    let triplets = reference.response(
        tddft::Settings {
            spin: tddft::Spin::Triplet,
            ..tddft::Settings::default()
        },
        false,
    );
    assert_eq!(singlets.method, tddft::Method::Cis);
    assert_response_states(got, &[&singlets, &triplets]);
    assert_eq!(got.states.len(), 6);
    assert_eq!(got.solves.len(), 2);
    for (solve, direct) in got.solves.iter().zip([&singlets, &triplets]) {
        assert_eq!(solve.spin, direct.spin.name());
        assert_eq!(solve.algorithm, direct.algorithm);
        assert_eq!(solve.products, direct.products);
        assert_eq!(solve.iterations as usize, direct.history.len());
        assert_eq!(solve.restarts, Some(direct.restarts));
        assert_eq!(solve.exhaustive, Some(direct.exhaustive));
    }
    let sum = got.sum_rule.as_ref().expect("the singlets' sum rule");
    let direct = singlets.sum_rule.expect("sum rule");
    assert_eq!(sum.total.to_bits(), direct.total.to_bits());
    assert_eq!(sum.recovered.to_bits(), direct.recovered.to_bits());
    assert_eq!(sum.electrons, 10);
    // What the method says of its own error, as it said it.
    assert_eq!(got.method_error, tddft::METHOD_ERROR);
    assert!(got.method_error.starts_with("not estimated"));
    assert!(got.eom.is_none() && got.frozen_core.is_none());
    // Triplets lie below the singlets of the same orbital character.
    let lowest = |spin: &str| {
        got.states
            .iter()
            .find(|state| state.spin == spin)
            .expect("a state")
            .energy
    };
    assert!(lowest("triplet") < lowest("singlet"));
    assert_eq!(got.states[0].spin, "triplet");
}

/// **TDHF, TDA and TDDFT jobs are the methods called directly, to the
/// bit**: Hartree–Fock with the full response, PBE both ways, and B3LYP —
/// a hybrid, so the paired solver — with the full response.
#[test]
fn tdhf_tda_and_tddft_jobs_are_the_methods_called_directly_to_the_bit() {
    type Make = fn() -> Option<Box<dyn Functional>>;
    let cases: [(&str, &str, &str, bool, Make, &str); 4] = [
        (r#""method":"RHF""#, "TDHF", "RHF/STO-3G", true, || None, ""),
        (
            r#""method":"RHF","functional":"PBE""#,
            "TDA",
            "PBE/STO-3G",
            false,
            || Some(Box::new(Pbe)),
            GRID,
        ),
        (
            r#""method":"RHF","functional":"PBE""#,
            "TDDFT",
            "PBE/STO-3G",
            true,
            || Some(Box::new(Pbe)),
            GRID,
        ),
        (
            r#""method":"RHF","functional":"B3LYP""#,
            "TDDFT",
            "B3LYP/STO-3G",
            true,
            || Some(Box::new(B3lyp)),
            GRID,
        ),
    ];
    for (method, label, level, full, functional, engine) in cases {
        let approximation = if full { "full" } else { "tda" };
        let spec = water(
            method,
            &format!(r#""roots":2,"approximation":"{approximation}""#),
            engine,
        );
        let result = run(&spec);
        let got = block(&result);
        assert_eq!(got.method, label, "{level}");
        assert_eq!(result.plan.level, level);
        assert_eq!(got.approximation.as_deref(), Some(approximation));
        let reference = native(&spec, functional(), false);
        assert_eq!(
            result.energy.total.to_bits(),
            reference.scf.energy_total.to_bits()
        );
        let direct = reference.response(
            tddft::Settings {
                roots: 2,
                ..tddft::Settings::default()
            },
            full,
        );
        assert_eq!(direct.method.name(), label);
        assert_response_states(got, &[&direct]);
        assert_eq!(got.solves[0].algorithm, direct.algorithm);
        assert_eq!(got.solves[0].products, direct.products);
        // The full problem carries de-excitations; Tamm-Dancoff none.
        for state in &got.states {
            let y = state.y_norm.expect("Y");
            assert_eq!(y > 0.0, full, "{label}: <Y|Y> = {y}");
            assert!((state.x_norm.expect("X") - y - 1.0).abs() < 1e-10);
        }
        let budget = got.budget.as_ref().expect("the numerical budget");
        assert_eq!(budget.terms.len(), direct.budget.terms.len());
        assert_eq!(
            budget.terms[0].plus.to_bits(),
            direct.budget.terms[0].plus.to_bits()
        );
        // The result's own budget brackets the ground-state energy only.
        assert!(result.unc.terms.len() <= 2, "{:?}", result.unc.terms);
    }
}

/// **Tamm–Dancoff energies bound the full ones from above, state by
/// state**, for Hartree–Fock and for PBE, and each triplet set lies below
/// its singlet set.
#[test]
fn tamm_dancoff_energies_bound_the_full_ones_and_triplets_lie_below_singlets() {
    for (method, engine) in [
        (r#""method":"RHF""#, ""),
        (r#""method":"RHF","functional":"PBE""#, GRID),
    ] {
        let states = |approximation: &str| {
            let result = run(&water(
                method,
                &format!(r#""roots":3,"spin":"both","approximation":"{approximation}""#),
                engine,
            ));
            let got = block(&result).clone();
            let of = |spin: &str| -> Vec<f64> {
                got.states
                    .iter()
                    .filter(|state| state.spin == spin)
                    .map(|state| state.energy)
                    .collect()
            };
            (of("singlet"), of("triplet"))
        };
        let (tda_singlets, tda_triplets) = states("tda");
        let (full_singlets, full_triplets) = states("full");
        for (tda, full) in [
            (&tda_singlets, &full_singlets),
            (&tda_triplets, &full_triplets),
        ] {
            assert_eq!((tda.len(), full.len()), (3, 3));
            for (upper, lower) in tda.iter().zip(full.iter()) {
                assert!(upper >= lower, "{method}: TDA {upper} below full {lower}");
                assert!(upper - lower < 0.05, "{method}: {upper} vs {lower}");
            }
        }
        for (triplet, singlet) in full_triplets.iter().zip(&full_singlets) {
            assert!(
                triplet < singlet,
                "{method}: triplet {triplet} vs singlet {singlet}"
            );
        }
    }
}

/// **Hydrogen in a minimal basis reproduces the closed forms**, through
/// jobs: one pair, so each excitation energy is a formula in two orbital
/// energies and two MO integrals evaluated here by explicit loops.
#[test]
fn hydrogen_jobs_reproduce_the_closed_forms_of_cis_and_tdhf() {
    let spec = |approximation: &str| {
        job(
            H2,
            &format!(
                r#""task":{{"prop":"excitations","excitations":{{"roots":1,"spin":"both","approximation":"{approximation}","tolerance":1e-10}}}},"engine":{{"convergence":1e-11}}"#
            ),
        )
    };
    let reference = native(&spec("tda"), None, true);
    let (scf, n) = (&reference.scf, 2);
    let c = &scf.coefficients;
    let eri = scf.eri.as_ref().expect("kept integrals");
    let mo = |p: usize, q: usize, r: usize, s: usize| {
        let mut total = 0.0;
        for mu in 0..n {
            for nu in 0..n {
                for lambda in 0..n {
                    for sigma in 0..n {
                        total += c.get(mu, p)
                            * c.get(nu, q)
                            * c.get(lambda, r)
                            * c.get(sigma, s)
                            * eri[eri_index(n, mu, nu, lambda, sigma)];
                    }
                }
            }
        }
        total
    };
    let gap = scf.orbital_energies[1] - scf.orbital_energies[0];
    let (j, k) = (mo(0, 0, 1, 1), mo(0, 1, 0, 1));
    let closed = [
        (
            "tda",
            "CIS",
            gap + 2.0 * k - j,
            gap - j,
            0.948_407,
            0.585_986,
        ),
        (
            "full",
            "TDHF",
            ((gap - j + k) * (gap - j + 3.0 * k)).sqrt(),
            ((gap - j + k) * (gap - j - k)).sqrt(),
            0.930_934,
            0.557_263,
        ),
    ];
    for (approximation, label, singlet, triplet, recorded_singlet, recorded_triplet) in closed {
        let result = run(&spec(approximation));
        let got = block(&result);
        assert_eq!(got.method, label);
        assert_eq!((got.occupied, got.virtuals), (1, 1));
        let (low, high) = (&got.states[0], &got.states[1]);
        assert_eq!(
            (low.spin.as_str(), high.spin.as_str()),
            ("triplet", "singlet")
        );
        println!(
            "H2/STO-3G {label}: S {:.8} T {:.8} Eh; closed forms {singlet:.8} {triplet:.8}",
            high.energy, low.energy
        );
        assert!((high.energy - singlet).abs() < 1e-9, "{label} singlet");
        assert!((low.energy - triplet).abs() < 1e-9, "{label} triplet");
        // The values `tddft_exact.rs` records, to the six places it prints.
        assert!(
            (high.energy - recorded_singlet).abs() < 5e-7,
            "{}",
            high.energy
        );
        assert!(
            (low.energy - recorded_triplet).abs() < 5e-7,
            "{}",
            low.energy
        );
        // One pair is the whole space: the solve is exhaustive and the one
        // singlet carries the whole sum rule.
        assert!(
            got.solves
                .iter()
                .all(|solve| solve.exhaustive == Some(true))
        );
        let sum = got.sum_rule.as_ref().expect("sum rule");
        assert!((sum.recovered - sum.total).abs() < 1e-10);
        assert!((high.oscillator_strength.expect("f") - sum.total).abs() < 1e-10);
        assert!(low.spin_forbidden && low.oscillator_strength.is_none());
    }
}

/// The reference a coupled-cluster job hands its method, built here.
struct Determinant {
    native: Native,
    core: Matrix<f64>,
    overlap: Matrix<f64>,
    eri: Vec<f64>,
}

fn determinant(spec: &JobSpec) -> Determinant {
    let native = native(spec, None, true);
    Determinant {
        core: native.core_hamiltonian(),
        overlap: native.one_electron(OneElectronOperator::Overlap),
        eri: native.eri(),
        native,
    }
}

impl Determinant {
    fn reference(&self) -> cc::Reference<'_> {
        cc::Reference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            eri: &self.eri,
            coefficients: &self.native.scf.coefficients,
            alpha: self.native.scf.n_occupied,
            beta: self.native.scf.n_occupied,
        }
    }
}

fn water_eom_spec() -> JobSpec {
    water(
        r#""method":"CCSD","frozen_core":1"#,
        r#""roots":2,"spin":"both""#,
        "",
    )
}

fn water_eom() -> &'static CalcResult {
    static RESULT: OnceLock<CalcResult> = OnceLock::new();
    RESULT.get_or_init(|| run(&water_eom_spec()))
}

/// **An EOM-CCSD job is CCSD and EOM-CCSD called directly, to the bit**,
/// with a frozen core, both spins, and the singlets' oscillator strengths
/// from the position integrals the job supplies.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one job against one direct calculation, member by member"
)]
fn an_eom_ccsd_job_is_the_method_called_directly_to_the_bit() {
    let spec = water_eom_spec();
    let result = water_eom();
    let got = block(result);
    assert_eq!(got.method, "EOM-CCSD");
    // The ground state is the CCSD job's: level, energy and block.
    assert_eq!(result.plan.level, "CCSD/STO-3G");
    let cluster = result.coupled_cluster.as_ref().expect("the CCSD block");
    assert_eq!(cluster.method, "CCSD");
    assert!(cluster.pno.is_none());

    let reference = determinant(&spec);
    let ctx = &reference.native.ctx;
    let ground = ccsd::run(
        ctx,
        &reference.reference(),
        CcsdSettings {
            frozen_core: Some(1),
            ..CcsdSettings::default()
        },
    )
    .expect("ccsd");
    assert_eq!(
        cluster.ccsd_correlation.to_bits(),
        ground.correlation.to_bits()
    );
    assert_eq!(
        result.energy.total.to_bits(),
        (reference.native.scf.energy_total + ground.correlation).to_bits()
    );
    let position = reference.native.position();
    let settings = EomSettings {
        singlets: 2,
        triplets: 2,
        ..EomSettings::default()
    };
    let direct = eom::run(
        ctx,
        &reference.reference(),
        &ground,
        Some(&position),
        &settings,
    )
    .expect("eom-ccsd");
    assert_eq!(got.states.len(), 4);
    assert_eq!((got.occupied, got.virtuals), (4, 2));
    assert_eq!(got.frozen_core, Some(1));
    assert_eq!(got.approximation, None);
    for (state, want) in got.states.iter().zip(&direct.states) {
        assert_eq!(state.spin, want.spin.label());
        assert_eq!(state.energy.to_bits(), want.excitation_energy.to_bits());
        assert_eq!(
            state.energy_ev.to_bits(),
            want.excitation_energy_ev.to_bits()
        );
        assert_eq!(state.residual.to_bits(), want.residual_norm.to_bits());
        assert_eq!(state.r0.expect("r0").to_bits(), want.r0.to_bits());
        assert_eq!(
            state.singles_weight.expect("weight").to_bits(),
            want.singles_weight.to_bits()
        );
        assert_eq!(state.spin_forbidden, want.spin == eom::Spin::Triplet);
        match want.transition {
            None => {
                assert_eq!(want.spin, eom::Spin::Triplet);
                assert!(state.oscillator_strength.is_none() && state.transition_moments.is_none());
            }
            Some(transition) => {
                assert_eq!(
                    state.oscillator_strength.expect("f").to_bits(),
                    transition.oscillator_strength.to_bits()
                );
                let moments = state.transition_moments.as_ref().expect("moments");
                for (got, want) in [
                    (&moments.ground_to_excited, &transition.ground_to_excited),
                    (&moments.excited_to_ground, &transition.excited_to_ground),
                ] {
                    for (component, reference) in got.iter().zip(want) {
                        assert_eq!(component.to_bits(), reference.to_bits());
                    }
                }
            }
        }
        assert!(state.transition_dipole.is_none() && state.x_norm.is_none());
        assert_eq!(state.contributions.len(), want.largest_singles.len());
        assert_eq!(state.doubles.len(), want.largest_doubles.len());
        // The method's own per-state terms, unchanged: a heuristic method
        // term, labelled so, and the convergence residue.
        let budget = state.budget.as_ref().expect("the state's budget");
        assert_eq!(budget, &want.budget);
        assert!(budget.terms.iter().all(|term| {
            term.basis == qemicore::common::schema::error_term::ConfidenceBasis::Heuristic
        }));
    }
    let measured = got.eom.as_ref().expect("the ground state, re-measured");
    assert_eq!(
        measured.amplitude_residual.to_bits(),
        direct.amplitude_residual.to_bits()
    );
    let lambda = direct.lambda.as_ref().expect("the Λ equations");
    assert_eq!(measured.lambda_iterations, Some(lambda.iterations));
    assert_eq!(
        measured.lambda_residual.map(f64::to_bits),
        Some(lambda.residual_norm.to_bits())
    );
    assert_eq!(got.solves.len(), direct.convergence.len());
    for (solve, block) in got.solves.iter().zip(&direct.convergence) {
        assert_eq!(solve.spin, block.spin.label());
        assert_eq!(
            (solve.iterations, solve.products),
            (block.iterations, block.products)
        );
    }
    assert!(got.method_error.contains("heuristic") && got.method_error.contains("0.3 eV"));
    assert!(got.budget.is_none() && got.sum_rule.is_none());
    // The result's budget is the CCSD ground state's, and nothing of the
    // excitations'.
    assert_eq!(
        result.unc.terms.len(),
        reference.native.scf.budget.terms.len() + ground.budget.terms.len()
    );
    assert_eq!(ctx.memory().used(), 0);
}

/// Every determinant of the sector over `n` orbitals, ascending.
fn determinants(n: usize, sector: Sector) -> Vec<u64> {
    let alpha_mask = 0x5555_5555_5555_5555_u64;
    (0..1_u64 << (2 * n))
        .filter(|state| {
            (state & alpha_mask).count_ones() as usize == sector.alpha
                && (state & !alpha_mask).count_ones() as usize == sector.beta
        })
        .collect()
}

/// **A two-electron EOM-CCSD job is full configuration interaction.**
/// Singles and doubles are every excitation there is, so each state of an H₂
/// job in 6-31G — every singlet and triplet asked for — is an eigenvalue of
/// the determinant Hamiltonian, which shares nothing with the amplitude
/// equations, measured from its lowest one.
#[test]
fn a_two_electron_eom_ccsd_job_has_the_full_ci_excitation_energies() {
    let spec = job(
        H2,
        r#""method":{"method":"EOM-CCSD","basis":"6-31G"},"task":{"prop":"excitations","excitations":{"roots":3,"spin":"both","tolerance":1e-9}},"engine":{"convergence":1e-11}"#,
    );
    let result = run(&spec);
    let got = block(&result);
    assert_eq!(got.method, "EOM-CCSD");
    assert_eq!((got.occupied, got.virtuals), (1, 3));

    let reference = determinant(&spec);
    let ctx = &reference.native.ctx;
    let orbitals = reference.native.scf.coefficients.cols();
    let space = ActiveSpace {
        core: Vec::new(),
        active: (0..orbitals).collect(),
        electrons: 2,
    };
    let h = active::hamiltonian(
        ctx,
        &reference.core,
        &reference.eri,
        &reference.native.scf.coefficients,
        &space,
    )
    .expect("active Hamiltonian");
    let sector = Sector { alpha: 1, beta: 1 };
    let list = determinants(orbitals, sector);
    let matrix = sci::hamiltonian_matrix(ctx, &h, sector, &list).expect("matrix");
    let (energies, vectors) = linalg::eigh(ctx, &matrix).expect("eigh");
    let (mut singlets, mut triplets) = (Vec::new(), Vec::new());
    for (k, energy) in energies.iter().enumerate() {
        let spin = sci::spin_squared(ctx, orbitals, &list, vectors.column(k)).expect("spin");
        if spin.abs() < 1e-6 {
            singlets.push(*energy);
        } else {
            assert!((spin - 2.0).abs() < 1e-6, "<S^2> = {spin}");
            triplets.push(*energy);
        }
    }
    let ground = singlets[0];
    // The job's ground state is the full CI one.
    let nuclear = reference.native.scf.energy_nuclear;
    assert!((result.energy.total - (ground + h.core_energy + nuclear)).abs() < 1e-8);
    for (spin, exact) in [("singlet", &singlets[1..]), ("triplet", &triplets[..])] {
        let found: Vec<f64> = got
            .states
            .iter()
            .filter(|state| state.spin == spin)
            .map(|state| state.energy)
            .collect();
        assert_eq!(found.len(), 3, "{spin}");
        for (value, level) in found.iter().zip(exact) {
            println!(
                "H2/6-31G {spin}: EOM-CCSD {value:.10} full CI {:.10}",
                level - ground
            );
            assert!((value - (level - ground)).abs() < 1e-7, "{spin}: {value}");
        }
    }
    // Exact for two electrons, and the states' budgets say so.
    for state in &got.states {
        let budget = state.budget.as_ref().expect("budget");
        assert_eq!(budget.terms[0].plus.to_bits(), 0.0_f64.to_bits());
        assert!(
            budget.terms[0]
                .source
                .as_deref()
                .is_some_and(|source| source.contains("exact for two correlated electrons"))
        );
    }
}

/// **Water in cc-pVDZ reproduces PySCF's EOM-CCSD regression values**,
/// through a job: the lowest triplet and the lowest singlet, each within the
/// five places the published test asserts them to. The job converges its
/// roots to `1e-5` in the residual — as far as a test in the debug profile
/// should spend — where the tightly converged method is `1e-8` from the
/// published numbers.
#[test]
fn a_water_job_reproduces_the_published_eom_ccsd_excitation_energies() {
    const PYSCF_TRIPLET: f64 = 0.275_715_939_588_616_7;
    const PYSCF_SINGLET: f64 = 0.300_571_673_182_508_2;
    let spec = job(
        WATER,
        r#""method":{"method":"CCSD","basis":"cc-pVDZ"},"task":{"prop":"excitations","excitations":{"roots":1,"spin":"triplet","tolerance":1e-5}},"engine":{"convergence":1e-10}"#,
    );
    let triplet = run(&spec);
    let got = block(&triplet);
    assert_eq!((got.occupied, got.virtuals), (5, 19));
    assert_eq!(got.states.len(), 1);
    let state = &got.states[0];
    println!(
        "H2O/cc-pVDZ triplet: {:.10} Eh, {:+.2e} from PySCF",
        state.energy,
        state.energy - PYSCF_TRIPLET
    );
    assert!(
        (state.energy - PYSCF_TRIPLET).abs() < 5e-6,
        "{}",
        state.energy
    );
    assert!(state.spin_forbidden && state.oscillator_strength.is_none());
    assert!(state.singles_weight.expect("weight") > 0.9);
    // A triplets-only job solves no left-hand problem.
    assert!(
        got.eom
            .as_ref()
            .expect("ground")
            .lambda_iterations
            .is_none()
    );

    let mut singlets = spec.clone();
    singlets.task.excitations.as_mut().expect("block").spin = Some("singlet".into());
    let singlet = run(&singlets);
    let got = block(&singlet);
    let state = &got.states[0];
    println!(
        "H2O/cc-pVDZ singlet: {:.10} Eh, {:+.2e} from PySCF; f = {:.6}",
        state.energy,
        state.energy - PYSCF_SINGLET,
        state.oscillator_strength.expect("f")
    );
    assert!(
        (state.energy - PYSCF_SINGLET).abs() < 5e-6,
        "{}",
        state.energy
    );
    assert!(state.oscillator_strength.expect("f") > 0.0);
    assert!(
        got.eom
            .as_ref()
            .expect("ground")
            .lambda_iterations
            .is_some()
    );
    // One ground state under both: the same CCSD energy to the bit.
    assert_eq!(
        singlet.energy.total.to_bits(),
        triplet.energy.total.to_bits()
    );
}

/// **A broadened spectrum is the method's own, as arrays with units**: the
/// job's samples are `spectrum::broaden` on the directly computed singlets,
/// to the bit, and their integral over a range that holds every line is the
/// sum of the oscillator strengths.
#[test]
fn a_spectrum_is_the_methods_broadening_of_the_singlets() {
    let spec = water(
        r#""method":"RHF""#,
        r#""spin":"both","spectrum":{"shape":"Gaussian","fwhm_ev":0.5,"start_ev":5,"end_ev":25,"points":2001}"#,
        "",
    );
    let result = run(&spec);
    let got = block(&result);
    let drawn = got.spectrum.as_ref().expect("the spectrum");
    assert_eq!(drawn.shape, "gaussian");
    assert_eq!(drawn.fwhm_ev.to_bits(), 0.5_f64.to_bits());
    assert_eq!(
        (drawn.energies_ev.len(), drawn.intensity_per_ev.len()),
        (2001, 2001)
    );

    let reference = native(&spec, None, false);
    let singlets = reference.response(tddft::Settings::default(), false);
    let direct = spectrum::broaden(
        &singlets.states,
        Broadening {
            shape: LineShape::Gaussian,
            fwhm_ev: 0.5,
            start_ev: 5.0,
            end_ev: 25.0,
            points: 2001,
        },
    )
    .expect("broaden");
    for (got, want) in drawn.energies_ev.iter().zip(&direct.energies_ev) {
        assert_eq!(got.to_bits(), want.to_bits());
    }
    for (got, want) in drawn.intensity_per_ev.iter().zip(&direct.intensity_per_ev) {
        assert_eq!(got.to_bits(), want.to_bits());
    }
    // Trapezoid over the grid: unit-area lines weighted by f.
    let step = drawn.energies_ev[1] - drawn.energies_ev[0];
    let mut integral = 0.0;
    for pair in drawn.intensity_per_ev.windows(2) {
        integral += 0.5 * (pair[0] + pair[1]) * step;
    }
    let total: f64 = got
        .states
        .iter()
        .filter_map(|state| state.oscillator_strength)
        .sum();
    assert!(total > 0.0);
    assert!(
        (integral - total).abs() < 1e-6 * total.max(1.0),
        "{integral} vs {total}"
    );

    // EOM-CCSD draws its singlets the same way, and a triplets-only spectrum
    // is refused before anything runs.
    let eom = run(&water(
        r#""method":"CCSD","frozen_core":1"#,
        r#""roots":2,"spectrum":{"shape":"lorentzian","fwhm_ev":0.5,"start_ev":5,"end_ev":25,"points":11}"#,
        "",
    ));
    let drawn = block(&eom).spectrum.as_ref().expect("the spectrum");
    assert_eq!(drawn.shape, "lorentzian");
    assert_eq!(drawn.energies_ev.len(), 11);
    assert!(drawn.intensity_per_ev.iter().all(|value| *value >= 0.0));
    let error = refusal(workflow::execute(
        &Ctx::new(),
        &water(
            r#""method":"RHF""#,
            r#""spin":"triplet","spectrum":{"shape":"gaussian","fwhm_ev":0.5,"start_ev":5,"end_ev":25,"points":11}"#,
            "",
        ),
    ));
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    assert!(
        error.to_string().contains("task.excitations.spectrum"),
        "{error}"
    );
}

/// **An integral-direct response is the dense one**, to rounding, and says
/// which it was; above the size where the dense array stops being the
/// default, an excitation job's default is the direct build, never the fit.
#[test]
fn a_direct_job_agrees_with_the_dense_one_and_a_large_job_defaults_to_direct() {
    let dense = hf_both();
    let direct = run(&water(
        r#""method":"RHF""#,
        r#""spin":"both""#,
        r#""fock":"direct""#,
    ));
    assert_eq!(block(&direct).integrals, "direct");
    assert_ne!(direct.run.id, dense.run.id);
    for (a, b) in block(&direct).states.iter().zip(&block(dense).states) {
        assert_eq!(a.spin, b.spin);
        assert!(
            (a.energy - b.energy).abs() < 1e-9,
            "{} vs {}",
            a.energy,
            b.energy
        );
    }
    // Hydrogen peroxide in cc-pVQZ: 170 functions, above the 120 at which
    // every other job's default becomes the fit.
    let large = r#""method":{"method":"RHF","basis":"cc-pVQZ"}"#;
    let peroxide = "O 0 0.7 0\nO 0 -0.7 0\nH 0.9 0.9 0\nH -0.9 -0.9 0";
    let energy = workflow::resolve(&job(peroxide, large)).expect("resolve");
    assert!(matches!(energy.scf.fock, FockBuild::DensityFitted { .. }));
    let excited = workflow::resolve(&job(
        peroxide,
        &format!(r#"{large},"task":{{"prop":"excitations"}}"#),
    ))
    .expect("resolve");
    assert_eq!(excited.scf.fock, FockBuild::Direct);
    assert_eq!(excited.spec.engine.fock.as_deref(), Some("direct"));
}

/// **A full-response job on an unstable reference fails, naming the
/// instability, and its remediation closes.** Hydrogen stretched past the
/// Coulson–Fischer point is triplet-unstable: TDHF has no real triplet root,
/// the job ends in `SCF_UNSTABLE` with the Hessian named, and the patch it
/// offers — the Tamm–Dancoff states — runs and warns that its root is not
/// positive.
#[test]
fn an_unstable_reference_fails_a_full_response_job_and_warns_a_tamm_dancoff_one() {
    use qemicore::common::schema::remediation::{Action, apply};

    let document = format!(
        r#"{{"mol":{{"geom":{}}},"task":{{"prop":"excitations","excitations":{{"roots":1,"spin":"triplet","approximation":"full"}}}}}}"#,
        serde_json::to_string(H2_STRETCHED).expect("geometry")
    );
    let spec = JobSpec::from_json(&document).expect("spec");
    let failed = workflow::execute(&Ctx::new(), &spec).expect("a result carrying the failure");
    assert_eq!(failed.status, Status::Fail);
    assert!(failed.excitations.is_none());
    let error = failed.error.as_ref().expect("the failure");
    assert_eq!(error.code(), "SCF_UNSTABLE", "{error}");
    let text = error.to_string();
    assert!(
        text.contains("triplet real (A+B, restricted-to-unrestricted"),
        "{text}"
    );
    // No energy is reported for a job that failed.
    assert!(failed.energy.total.is_nan());

    let patch = failed
        .remediation
        .iter()
        .filter(|remediation| remediation.trigger == "SCF_UNSTABLE")
        .find_map(|remediation| match &remediation.action {
            Action::Patch { patch } => Some(patch.clone()),
            Action::Alternative { .. } => None,
        })
        .expect("a patch through the instability");
    assert!(
        failed.remediation.iter().any(|remediation| matches!(
            remediation.action,
            Action::Alternative { .. }
        ) && remediation.effect.contains("EOM-CCSD")),
        "{:?}",
        failed.remediation
    );
    let mut patched: serde_json::Value = serde_json::from_str(&document).expect("json");
    apply(&mut patched, &patch).expect("the patch applies");
    assert_eq!(patched["task"]["excitations"]["approximation"], "tda");
    let tda = workflow::execute(
        &Ctx::new(),
        &JobSpec::from_json(&patched.to_string()).expect("spec"),
    )
    .expect("runs");
    assert!(tda.error.is_none(), "{:?}", tda.error);
    assert_eq!(tda.status, Status::Warn);
    let got = block(&tda);
    assert_eq!(got.method, "CIS");
    assert!(got.states[0].energy < 0.0, "{}", got.states[0].energy);
    assert_eq!(got.states[0].wavelength_nm, None);
    let warning = tda
        .warnings
        .iter()
        .find(|warning| warning.code == "TDA_NONPOSITIVE_ROOT")
        .expect("the warning");
    assert_eq!(warning.stage, "excitations");
    assert!(
        warning.message.contains("not positive"),
        "{}",
        warning.message
    );
    let offered = tda
        .remediation
        .iter()
        .find(|remediation| remediation.trigger == "TDA_NONPOSITIVE_ROOT")
        .expect("a way through the warning");
    assert!(matches!(offered.action, Action::Alternative { .. }));
    // At equilibrium neither happens.
    assert!(
        hf_both()
            .warnings
            .iter()
            .all(|warning| warning.code != "TDA_NONPOSITIVE_ROOT")
    );
}

/// **A state of double-excitation character is flagged.** The second
/// singlet of minimal-basis hydrogen is the doubly excited determinant: its
/// singles weight is zero, the job warns under `EOM_DOUBLE_EXCITATION`, and
/// the warning names an alternative.
#[test]
fn an_eom_state_of_double_excitation_character_is_warned_about() {
    let result = run(&job(
        H2,
        r#""method":{"method":"CCSD"},"task":{"prop":"excitations","excitations":{"roots":2}}"#,
    ));
    let got = block(&result);
    assert_eq!(got.states.len(), 2);
    assert!(got.states[0].singles_weight.expect("weight") > 0.99);
    let doubly = &got.states[1];
    assert!(doubly.singles_weight.expect("weight") < 1e-6);
    assert_eq!(result.status, Status::Warn);
    let warning = result
        .warnings
        .iter()
        .find(|warning| warning.code == "EOM_DOUBLE_EXCITATION")
        .expect("the warning");
    assert!(
        warning.message.contains("state 2 (singlet"),
        "{}",
        warning.message
    );
    assert!(
        result
            .remediation
            .iter()
            .any(|remediation| remediation.trigger == "EOM_DOUBLE_EXCITATION")
    );
    assert_eq!(
        got.eom
            .as_ref()
            .expect("ground")
            .singles_weight_threshold
            .to_bits(),
        eom::SINGLES_WEIGHT_THRESHOLD.to_bits()
    );
    // Water's valence states are single excitations and carry no such flag.
    assert!(
        water_eom()
            .warnings
            .iter()
            .all(|warning| warning.code != "EOM_DOUBLE_EXCITATION")
    );
}

/// **Identity.** The roots, the spin and the approximation are in the run
/// id; a default spelled out is the default; `EOM-CCSD` and `CCSD` are one
/// excitation job; and the property is not the energy job of the same level.
#[test]
fn run_ids_cover_the_roots_the_spin_and_the_approximation() {
    let base = water(r#""method":"RHF""#, "", "");
    let plain = job(
        WATER,
        r#""method":{"method":"RHF","basis":"STO-3G"},"task":{"prop":"excitations"}"#,
    );
    assert_eq!(id(&base), id(&plain));
    let spelled_out = water(
        r#""method":"RHF""#,
        r#""roots":3,"spin":"Singlet","approximation":"TDA","tolerance":1e-6,"max_iterations":100"#,
        r#""fock":"dense""#,
    );
    assert_eq!(id(&spelled_out), id(&base));
    let mut seen = vec![id(&base)];
    for excitations in [
        r#""roots":2"#,
        r#""spin":"triplet""#,
        r#""spin":"both""#,
        r#""approximation":"full""#,
        r#""tolerance":1e-7"#,
        r#""max_iterations":50"#,
        r#""spectrum":{"shape":"gaussian","fwhm_ev":0.4,"start_ev":5,"end_ev":15,"points":11}"#,
    ] {
        let other = id(&water(r#""method":"RHF""#, excitations, ""));
        assert!(!seen.contains(&other), "{excitations} is not in the run id");
        seen.push(other);
    }
    // The canonical document says what ran.
    let document: serde_json::Value = serde_json::from_str(&canonical(&base)).expect("json");
    assert_eq!(
        document["task"]["excitations"],
        serde_json::json!({"roots": 3, "spin": "singlet", "approximation": "tda",
            "tolerance": 1e-6, "max_iterations": 100})
    );
    assert_eq!(document["engine"]["fock"], "dense");
    // The same level's energy is another job, and so is the functional's.
    let energy = job(WATER, r#""method":{"method":"RHF","basis":"STO-3G"}"#);
    assert!(!seen.contains(&id(&energy)));
    assert!(!seen.contains(&id(&water(
        r#""method":"RHF","functional":"PBE""#,
        "",
        GRID
    ))));

    // EOM-CCSD: the alias is CCSD, in the document and in the id, and its
    // block carries no approximation.
    let ccsd = water(r#""method":"CCSD""#, "", "");
    let alias = water(r#""method":"eom-ccsd""#, "", "");
    assert_eq!(id(&alias), id(&ccsd));
    assert_eq!(canonical(&alias), canonical(&ccsd));
    let text = canonical(&alias);
    assert!(
        !text.contains("EOM-CCSD") && !text.contains("approximation"),
        "{text}"
    );
    let document: serde_json::Value = serde_json::from_str(&text).expect("json");
    assert_eq!(document["method"]["method"], "CCSD");
    assert_eq!(
        document["task"]["excitations"],
        serde_json::json!({"roots": 3, "spin": "singlet", "tolerance": 1e-6,
            "max_iterations": 100})
    );
    assert_ne!(
        id(&ccsd),
        id(&water(r#""method":"CCSD","frozen_core":1"#, "", ""))
    );
    assert_ne!(
        id(&ccsd),
        id(&job(
            WATER,
            r#""method":{"method":"CCSD","basis":"STO-3G"}"#
        ))
    );
    // A run carries the id its plan promised.
    assert_eq!(
        hf_both().run.id,
        id(&water(r#""method":"RHF""#, r#""spin":"both""#, ""))
    );
    assert_eq!(water_eom().run.id, id(&water_eom_spec()));
}

/// **Additive.** A job that asks for no excited states keeps the run id it
/// had before the property existed and gains no key, in its document or in
/// its result.
#[test]
fn a_job_that_asks_for_no_excited_states_keeps_its_run_id_and_gains_no_key() {
    // Recorded before this property existed (`multireference_jobs.rs` holds
    // the same two).
    for (functional, recorded) in [("SVWN", "14365414"), ("PBE", "ec064a83")] {
        let spec = job(
            WATER,
            &format!(
                r#""method":{{"method":"RHF","basis":"6-31G","functional":"{functional}"}},"task":{{"prop":"gradient"}},"engine":{{"fock":"direct","stability":{{"mode":"off"}}}}"#
            ),
        );
        assert_eq!(id(&spec), recorded);
    }
    for body in [
        r#""method":{"method":"RHF","basis":"STO-3G"}"#,
        r#""method":{"method":"MP2","basis":"STO-3G","frozen_core":1}"#,
        r#""method":{"method":"CCSD","basis":"STO-3G"}"#,
        r#""method":{"method":"CCSD(T)","basis":"STO-3G"}"#,
        r#""method":{"method":"RHF","basis":"STO-3G"},"task":{"prop":"polarizability"}"#,
    ] {
        let document = canonical(&job(WATER, body));
        for key in ["\"excitations\":", "\"pno\":", "\"spectrum\":"] {
            assert!(!document.contains(key), "{key} in the document of {body}");
        }
    }
    for body in [
        r#""method":{"method":"RHF","basis":"STO-3G"}"#,
        r#""method":{"method":"CCSD","basis":"STO-3G"}"#,
    ] {
        let result = run(&job(WATER, body));
        assert!(result.excitations.is_none());
        let json = result.to_json().expect("json");
        for key in ["\"excitations\":", "\"pno\":", "\"oscillator_strength\":"] {
            assert!(!json.contains(key), "{key} in the result of {body}");
        }
    }
}

const UNSUPPORTED: &[(&str, &str, &str, &str)] = &[
    (r#""method":"UHF""#, "", "", "method.method = \"UHF\""),
    (r#""method":"MP2""#, "", "", "method.method = \"MP2\""),
    (
        r#""method":"CCSD(T)""#,
        "",
        "",
        "method.method = \"CCSD(T)\"",
    ),
    (r#""method":"CASSCF""#, "", "", "method.method = \"CASSCF\""),
    (
        r#""method":"PNO-CCSD(T)""#,
        "",
        "",
        "method.method = \"PNO-CCSD(T)\"",
    ),
    (r#""method":"X2C-RHF""#, "", "", "X2C"),
    (r#""method":"ECP-RHF""#, "", "", "effective core potential"),
    (r#""method":"CCSD","functional":"PBE""#, "", "", "Kohn-Sham"),
    (
        r#""method":"RHF","functional":"CAM-B3LYP""#,
        "",
        "",
        "range-separated",
    ),
    (r#""method":"RHF","functional":"SCAN""#, "", "", "meta-GGA"),
    (r#""method":"RHF","frozen_core":1"#, "", "", "frozen core"),
    (
        r#""method":"RHF","fno_threshold":1e-4"#,
        "",
        "",
        "frozen natural orbitals",
    ),
    (
        r#""method":"RHF","basis":"cc-pV[DT]Z""#,
        "",
        "",
        "extrapolation",
    ),
    (
        r#""method":"RHF","solvent":"smd","smd_solvent":"water""#,
        "",
        "",
        "solvent",
    ),
    (
        r#""method":"RHF""#,
        "",
        r#","engine":{"fock":"df"}"#,
        "engine.fock = \"df\"",
    ),
    (
        r#""method":"CCSD""#,
        "",
        r#","engine":{"fock":"direct"}"#,
        "engine.fock = \"direct\"",
    ),
    (
        r#""method":"RHF""#,
        "",
        r#","engine":{"cholesky_threshold":1e-6}"#,
        "Cholesky",
    ),
    (
        r#""method":"RHF""#,
        "",
        r#","engine":{"interaction":{"kind":"spectral","cholesky_threshold":1e-6,"spectral_threshold":1e-8}}"#,
        "retained interaction",
    ),
    (
        r#""method":"RHF""#,
        "",
        r#","embedding":{"unit":"bohr","charges":[{"position":[0,0,9],"charge":1.0}]}"#,
        "embedding",
    ),
    (
        r#""method":"RHF""#,
        "",
        r#","cell":{"periodic":[true,true,true],"charges_e":[0.0,0.0]}"#,
        "periodic",
    ),
    (
        r#""method":"RHF""#,
        r#","target":"5 kcal/mol""#,
        "",
        "task.target",
    ),
    (r#""method":"RHF""#, r#","molden":true"#, "", "task.molden"),
    (
        r#""method":"RHF""#,
        r#","cubes":["density"]"#,
        "",
        "task.cubes",
    ),
    (
        r#""method":"RHF""#,
        r#","charges":"hirshfeld""#,
        "",
        "task.charges",
    ),
    (
        r#""method":"CCSD""#,
        r#","fcidump":true"#,
        "",
        "task.fcidump",
    ),
    (
        r#""method":"RHF""#,
        r#","counterpoise":{"fragments":[{"atoms":[0],"charge":0,"multiplicity":2},{"atoms":[1],"charge":0,"multiplicity":2}]}"#,
        "",
        "task.counterpoise",
    ),
];

/// **Every unsupported combination is refused by name before anything
/// runs**, with one text from `execute`, `plan` and `canonical_spec`.
#[test]
fn every_unsupported_combination_is_refused_by_name_from_every_entry_point() {
    let mut cases: Vec<(String, &str, &str)> = UNSUPPORTED
        .iter()
        .map(|(method, task, rest, names)| {
            let body = format!(
                r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74"}},"method":{{{method}}},"task":{{"prop":"excitations"{task}}}{rest}}}"#
            );
            (body, *names, "UNSUPPORTED")
        })
        .collect();
    cases.push((
        r#"{"mol":{"geom":"O 0 0 0\nH 0 0 0.97","mult":2},"task":{"prop":"excitations"}}"#.into(),
        "multiplicity 2",
        "UNSUPPORTED",
    ));
    for (body, names, code) in cases {
        let spec = JobSpec::from_json(&body).expect("spec");
        let error = refusal(workflow::execute(&Ctx::new(), &spec));
        assert_eq!(error.code(), code, "{body}: {error}");
        let text = error.to_string();
        assert!(
            text.contains("excited states (task.prop = \"excitations\")"),
            "{body}: {text}"
        );
        assert!(text.contains(names), "{body}: {text}");
        assert_eq!(
            workflow::plan(&spec, u64::MAX)
                .expect_err("plan")
                .to_string(),
            text,
            "{body}"
        );
        assert_eq!(
            workflow::settings::canonical_spec(&spec)
                .expect_err("canonical")
                .to_string(),
            text,
            "{body}"
        );
    }
}

/// **The refusals with a field of their own**: the controls on a job that
/// asks for no excited states, `approximation` on EOM-CCSD, more roots than
/// the space holds, the `EOM-CCSD` name on an energy job, and a job above
/// the excited-state ceiling — each before the SCF, and the same from the
/// plan.
#[test]
fn misplaced_controls_too_many_roots_and_an_oversized_job_are_refused_before_the_scf() {
    let cases = vec![
        (
            job(H2, r#""task":{"excitations":{"roots":1}}"#),
            "INVALID_INPUT",
            "task.excitations",
        ),
        (
            job(
                H2,
                r#""method":{"method":"CCSD"},"task":{"prop":"excitations","excitations":{"approximation":"tda"}}"#,
            ),
            "INVALID_INPUT",
            "task.excitations.approximation",
        ),
        (
            // One occupied-virtual pair, and the default of three roots.
            job(H2, r#""task":{"prop":"excitations"}"#),
            "INVALID_INPUT",
            "task.excitations.roots",
        ),
        (
            job(H2, r#""method":{"method":"EOM-CCSD"}"#),
            "UNSUPPORTED",
            "method.method = \"EOM-CCSD\" with task.prop = \"energy\"",
        ),
        (
            // 115 functions: under the ground-state ceiling of 128, over the
            // excited-state one of 64.
            job(
                WATER,
                r#""method":{"method":"CCSD","basis":"cc-pVQZ"},"task":{"prop":"excitations"}"#,
            ),
            "UNSUPPORTED",
            "by EOM-CCSD over 115 correlated orbitals",
        ),
    ];
    for (spec, code, names) in cases {
        let started = std::time::Instant::now();
        let error = refusal(workflow::execute(&Ctx::new(), &spec));
        assert_eq!(error.code(), code, "{error}");
        assert!(error.to_string().contains(names), "{names}: {error}");
        let planned = workflow::plan(&spec, u64::MAX).expect_err("plan");
        assert_eq!(planned.to_string(), error.to_string());
        assert!(
            started.elapsed().as_secs() < 30,
            "{names}: refused after the work"
        );
    }
    // The same water job as a ground-state CCSD energy is not refused by
    // the plan: the ceiling is the excited states'.
    workflow::plan(
        &job(WATER, r#""method":{"method":"CCSD","basis":"cc-pVQZ"}"#),
        u64::MAX,
    )
    .expect("a CCSD energy plan");
}

/// **Every remediation closes.** Each refusal at the door that has a way
/// through names it as data, and applying a patch leads to success or to a
/// different code, never to the same refusal again.
#[test]
fn every_excitation_remediation_closes() {
    use qemicore::common::schema::remediation::{Action, apply};

    let outcome = |json: &str| {
        let spec = JobSpec::from_json(json).expect("spec");
        match workflow::execute(&Ctx::new(), &spec) {
            Err(error) => (
                Some(error.code().to_string()),
                workflow::remediation::for_error(&error, &spec),
            ),
            Ok(result) => (
                result.error.as_ref().map(|e| e.code().to_string()),
                result.remediation.clone(),
            ),
        }
    };
    let water = format!(
        r#""mol":{{"geom":{}}}"#,
        serde_json::to_string(WATER).expect("geom")
    );
    let excited = r#""prop":"excitations","excitations":{"roots":1}"#;
    for (name, json, expected) in [
        (
            "a fitted response",
            format!(r#"{{{water},"engine":{{"fock":"df"}},"task":{{{excited}}}}}"#),
            "UNSUPPORTED",
        ),
        (
            "a method with no excited states",
            format!(r#"{{{water},"method":{{"method":"MP2"}},"task":{{{excited}}}}}"#),
            "UNSUPPORTED",
        ),
        (
            "a frozen core under linear response",
            format!(r#"{{{water},"method":{{"frozen_core":1}},"task":{{{excited}}}}}"#),
            "UNSUPPORTED",
        ),
        (
            "an export of the reference",
            format!(r#"{{{water},"task":{{{excited},"molden":true}}}}"#),
            "UNSUPPORTED",
        ),
        (
            "a solvent model without an excited-state kernel",
            format!(
                r#"{{{water},"method":{{"solvent":"smd","smd_solvent":"water"}},"task":{{{excited}}}}}"#
            ),
            "UNSUPPORTED",
        ),
        (
            "the alias on an energy job",
            format!(r#"{{{water},"method":{{"method":"EOM-CCSD"}}}}"#),
            "UNSUPPORTED",
        ),
        (
            "the controls on an energy job",
            format!(r#"{{{water},"task":{{"excitations":{{"roots":1}}}}}}"#),
            "INVALID_INPUT",
        ),
        (
            "an approximation on EOM-CCSD",
            format!(
                r#"{{{water},"method":{{"method":"CCSD"}},"task":{{"prop":"excitations","excitations":{{"roots":1,"approximation":"full"}}}}}}"#
            ),
            "INVALID_INPUT",
        ),
    ] {
        let (code, remediations) = outcome(&json);
        assert_eq!(code.as_deref(), Some(expected), "{name}: code");
        assert!(!remediations.is_empty(), "{name}: no remediation offered");
        let mut patches = 0;
        for remediation in &remediations {
            assert_eq!(remediation.trigger, expected, "{name}");
            assert!(!remediation.effect.is_empty(), "{name}");
            let Action::Patch { patch } = &remediation.action else {
                continue;
            };
            patches += 1;
            let mut document: serde_json::Value = serde_json::from_str(&json).expect("json");
            apply(&mut document, patch).expect("the patch applies");
            let (after, _) = outcome(&document.to_string());
            assert_eq!(after, None, "{name}: {document}");
        }
        assert!(patches > 0, "{name}: no patch among the remediations");
    }
}

/// **A plan prices the storage and declines to price the time**, from the
/// methods' own reservations, and names the run the job will be.
#[test]
fn a_plan_prices_the_storage_and_declines_to_price_the_time() {
    let spec = water(r#""method":"RHF""#, r#""spin":"both""#, "");
    let plan = workflow::plan(&spec, u64::MAX).expect("plan");
    let result = hf_both();
    assert_eq!(plan.run_id, result.run.id);
    assert_eq!(plan.plan.level, result.plan.level);
    assert_eq!(plan.memory.fock, "dense");
    match &plan.cost {
        CostEstimate::NotYet { not_yet } => {
            assert!(
                not_yet.contains("no timing model covers excited states"),
                "{not_yet}"
            );
            assert!(not_yet.contains("10 occupied-virtual pairs"), "{not_yet}");
        }
        CostEstimate::Predicted { seconds, model, .. } => {
            panic!("an excitation plan quoted {seconds} s from {model:?}")
        }
    }
    let reference = workflow::plan(
        &job(WATER, r#""method":{"method":"RHF","basis":"STO-3G"}"#),
        u64::MAX,
    )
    .expect("plan");
    assert!(matches!(reference.cost, CostEstimate::Predicted { .. }));
    // Ten pairs: the subspace is the whole space, five roots followed.
    let settings = tddft::Settings::default();
    assert_eq!(
        plan.memory.required_bytes - reference.memory.required_bytes,
        tddft::workspace_bytes(10, 7, settings.capacity(10).expect("capacity"), 5).expect("bytes")
            + kept_whole(7)
    );

    // EOM-CCSD: the larger of the ground state's reservation and the
    // excited states', beside the reference.
    let eom_plan = workflow::plan(&water_eom_spec(), u64::MAX).expect("plan");
    assert_eq!(eom_plan.plan.level, "CCSD/STO-3G");
    let ground = ccsd::workspace_bytes(4, 2, CcsdSettings::default().diis_space).expect("bytes");
    let excited = eom::workspace_bytes(
        4,
        2,
        &EomSettings {
            singlets: 2,
            triplets: 2,
            ..EomSettings::default()
        },
    )
    .expect("bytes");
    let energy = workflow::plan(
        &job(
            WATER,
            r#""method":{"method":"CCSD","basis":"STO-3G","frozen_core":1}"#,
        ),
        u64::MAX,
    )
    .expect("plan");
    assert_eq!(
        eom_plan.memory.required_bytes - energy.memory.required_bytes,
        excited.saturating_sub(ground)
    );
    match &eom_plan.cost {
        CostEstimate::NotYet { not_yet } => {
            assert!(not_yet.contains("EOM-CCSD"), "{not_yet}");
            assert!(
                not_yet.contains("o = 4") && not_yet.contains("v = 2"),
                "{not_yet}"
            );
        }
        CostEstimate::Predicted { .. } => panic!("an EOM-CCSD plan quoted a time"),
    }

    // A ceiling the plan fits is one the run fits; under the excited
    // states' own reservation the run is refused as memory.
    let ctx = Ctx::new().with_memory_limit(eom_plan.memory.required_bytes);
    let fitted = workflow::execute(&ctx, &water_eom_spec()).expect("runs under its plan");
    assert!(fitted.error.is_none(), "{:?}", fitted.error);
    assert_eq!(ctx.memory().used(), 0);
    let tight = Ctx::new().with_memory_limit(excited - 1);
    let starved = refusal(workflow::execute(&tight, &water_eom_spec()));
    assert_eq!(starved.code(), "MEM_EXCEEDED", "{starved}");
    assert_eq!(tight.memory().used(), 0);
}

/// **A Kohn–Sham linear-response job is planned at what it holds, and runs
/// there.** Its SCF and every product of its solve run the blocked
/// quadrature, which builds no table of basis values: over what the
/// Hartree–Fock job of the same shape is planned at, the plan carries at
/// most the larger of one quadrature's scratch and one kernel response's,
/// and not a reference's table, which the single point of the level is
/// still priced with. Until 2026-12-02 it carried the table: 2.33 GB for caffeine in
/// def2-SVP, where it is 0.33 GB now and the run holds a third of a
/// gigabyte.
#[test]
fn a_kohn_sham_response_job_is_planned_at_what_it_holds_and_runs_there() {
    let mol = molecule(&water(r#""method":"RHF""#, "", ""));
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    for fock in ["dense", "direct"] {
        let engine = format!(r#"{GRID},"fock":"{fock}""#);
        for approximation in ["tda", "full"] {
            let excitations = format!(r#""approximation":"{approximation}""#);
            let spec = water(
                r#""method":"RHF","functional":"B3LYP""#,
                &excitations,
                &engine,
            );
            let plan = workflow::plan(&spec, u64::MAX).expect("plan");
            let hartree_fock = workflow::plan(
                &water(
                    r#""method":"RHF""#,
                    &excitations,
                    &format!(r#""fock":"{fock}""#),
                ),
                u64::MAX,
            )
            .expect("plan");
            let stage = qemicore_dft::xc::scf_workspace_bytes(&basis, true, true)
                .expect("bytes")
                .max(
                    qemicore_dft::xc::response_workspace_bytes(&basis, true, true).expect("bytes"),
                );
            // The stages of a plan are not all alive together, so the
            // difference is the stage at most, and never a table.
            let added = plan.memory.required_bytes - hartree_fock.memory.required_bytes;
            assert!(
                added > 0 && added <= stage,
                "{fock} {approximation}: {added} against {stage}"
            );
            let ctx = Ctx::new().with_memory_limit(plan.memory.required_bytes);
            let fitted = workflow::execute(&ctx, &spec).expect("runs under its plan");
            assert!(
                fitted.error.is_none(),
                "{fock} {approximation}: {:?}",
                fitted.error
            );
            assert_eq!(block(&fitted).states.len(), 3, "{fock} {approximation}");
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

/// A cancelled context stops an excitation job with `CANCELLED`, not with
/// states.
#[test]
fn a_cancelled_excitation_job_returns_no_states() {
    for spec in vec![water(r#""method":"RHF""#, "", ""), water_eom_spec()].into_boxed_slice() {
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        let error = refusal(workflow::execute(&ctx, &spec));
        assert_eq!(error.code(), "CANCELLED", "{error}");
        assert_eq!(ctx.memory().used(), 0);
    }
}

/// **The block round-trips**, with the members its method does not have
/// elided and no other method's block beside it.
#[test]
fn the_block_round_trips_and_says_what_the_energy_is() {
    for (result, own, foreign) in [
        (
            hf_both(),
            ["x_norm", "y_norm", "transition_dipole"],
            ["r0", "singles_weight", "transition_moments", "doubles"],
        ),
        (
            water_eom(),
            ["r0", "singles_weight", "transition_moments"],
            ["x_norm", "y_norm", "transition_dipole", "sum_rule"],
        ),
    ] {
        let json = result.to_json().expect("json");
        assert_eq!(&CalcResult::from_json(&json).expect("read"), result);
        let document: serde_json::Value = serde_json::from_str(&json).expect("parse");
        let got = &document["excitations"];
        let allowed = got["states"]
            .as_array()
            .expect("states")
            .iter()
            .find(|state| state["spin_forbidden"] == false)
            .expect("a singlet");
        for key in own {
            assert!(allowed.get(key).is_some(), "{key} missing: {allowed}");
        }
        for key in foreign {
            assert!(
                allowed.get(key).is_none() && got.get(key).is_none(),
                "{key} written for {}",
                got["method"]
            );
        }
        let forbidden = got["states"]
            .as_array()
            .expect("states")
            .iter()
            .find(|state| state["spin_forbidden"] == true)
            .expect("a triplet");
        for key in [
            "oscillator_strength",
            "transition_dipole",
            "transition_moments",
        ] {
            assert!(
                forbidden.get(key).is_none(),
                "{key} on a spin-forbidden state"
            );
        }
        // The energy is the ground state's, and the block says so.
        assert!(
            got["ground_state"]
                .as_str()
                .expect("statement")
                .contains("energy")
        );
        assert_eq!(document["energy"]["total"], result.energy.total);
        assert!(document.get("multireference").is_none());
        assert!(document.get("correlation").is_none());
    }
    assert!(block(hf_both()).ground_state.contains("Hartree-Fock"));
    assert!(block(water_eom()).ground_state.contains("CCSD"));
}

/// **The report carries the table of states.**
#[test]
fn the_markdown_report_carries_the_table_of_states() {
    let result = hf_both();
    let got = block(result);
    let report = qemicore::common::report::markdown::render(result).expect("report");
    let first = &got.states[0];
    for line in [
        "| state | spin | ω / Eh | ω / eV | λ / nm | f | residual / Eh | character |".to_owned(),
        format!("| ω₁ (CIS, triplet) | `{:.10}` | Eh | |", first.energy),
        format!(
            "| 1 | triplet | `{:.8}` | `{:.4}` | `{:.2}` | spin-forbidden |",
            first.energy,
            first.energy_ev,
            first.wavelength_nm.expect("nm")
        ),
        "Excited states (CIS, Tamm–Dancoff approximation; both): `3` roots per spin over `5` \
         occupied and `2` virtual orbitals, dense integrals, length gauge"
            .to_owned(),
        "**E** is the Hartree-Fock energy of the closed-shell reference".to_owned(),
        "Solve (singlet): block Davidson on A".to_owned(),
        "Sum rule (length gauge)".to_owned(),
        "Method error: not estimated".to_owned(),
    ] {
        assert!(report.contains(&line), "missing {line:?} in\n{report}");
    }
    let singlet = got
        .states
        .iter()
        .find(|state| state.spin == "singlet")
        .expect("a singlet");
    assert!(
        report.contains(&format!("`{:.6}`", singlet.oscillator_strength.expect("f"))),
        "{report}"
    );
    let eom = qemicore::common::report::markdown::render(water_eom()).expect("report");
    for line in [
        "Excited states (EOM-CCSD; both): `2` roots per spin over `4` occupied and `2` virtual \
         orbitals, `1` frozen core orbital",
        "**E** is the CCSD ground-state energy",
        "EOM-CCSD ground state: the amplitude equations re-evaluated",
        "singles weight 0.",
        "Coupled cluster (CCSD)",
    ] {
        assert!(eom.contains(line), "missing {line:?} in\n{eom}");
    }
}

/// **The capabilities document** states what the property runs on and what
/// it refuses, from the methods' own constants.
#[test]
fn the_capabilities_document_states_the_excitation_limits() {
    let document = workflow::capabilities_document().expect("capabilities");
    let got = &document["excitations"];
    assert_eq!(got["levels"].as_array().map(Vec::len), Some(5));
    assert_eq!(got["method_alias"]["name"], "EOM-CCSD");
    assert_eq!(got["method_alias"]["canonical"], "CCSD");
    assert_eq!(
        got["limits"]["eom_max_correlated_orbitals"],
        eom::MAX_CORRELATED_ORBITALS
    );
    assert_eq!(
        got["limits"]["response_subspace_ceiling"],
        tddft::SUBSPACE_CEILING
    );
    assert_eq!(
        got["controls"]["roots"]["default"],
        tddft::Settings::default().roots
    );
    assert_eq!(got["controls"]["approximation_default"], "tda");
    assert_eq!(
        got["controls"]["spin"],
        serde_json::json!(["singlet", "triplet", "both"])
    );
    assert_eq!(
        got["integrals"]["linear_response"],
        serde_json::json!(["dense", "direct"])
    );
    assert_eq!(got["method_error"]["linear_response"], tddft::METHOD_ERROR);
    assert_eq!(got["method_error"]["calibrated"], false);
    assert!(got["warnings"].get("TDA_NONPOSITIVE_ROOT").is_some());
    assert!(got["warnings"].get("EOM_DOUBLE_EXCITATION").is_some());
    assert_eq!(got["external_runtime_required"], false);
    assert_eq!(got["certified_error_bound"], false);
    assert_eq!(
        workflow::excitations::METHODS,
        ["CIS", "TDA", "TDHF", "TDDFT", "EOM-CCSD"]
    );
    let properties = document.to_string();
    assert!(
        properties.contains("\"excitations\""),
        "the property is listed"
    );
}

/// **A stored excitation result is served, and audited, with its block.**
/// The second run of one job is a cache hit carrying the same states; an
/// audited hit recomputes natively and finds every typed field unchanged;
/// and a stored document whose block was altered is caught, by field.
#[test]
fn a_stored_excitation_result_is_served_and_audited_with_its_block() {
    use qemicore::common::schema::cache::AuditOutcome;
    use qemicore_workflow::store::{
        CacheKey, ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
    };

    let ctx = Ctx::new();
    let spec = water_eom_spec();
    let mut store = SqliteStore::in_memory().expect("store");
    let first = execute_cached(&ctx, &spec, Some(&mut store)).expect("first run");
    assert!(!first.run.cached);
    assert_eq!(first.excitations, water_eom().excitations);
    let hit = execute_cached(&ctx, &spec, Some(&mut store)).expect("second run");
    assert!(hit.run.cached);
    assert_eq!(hit.excitations, first.excitations);
    assert_eq!(hit.energy.total.to_bits(), first.energy.total.to_bits());

    let audited =
        execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).expect("audit");
    let audit = audited.cache_audit.as_ref().expect("audit record");
    assert_eq!(audit.outcome, AuditOutcome::Matched);
    assert!(audit.differing_fields.is_empty());
    assert_eq!(audit.cached_digest, audit.recomputed_digest);
    assert_eq!(audit.compared_fields, 51);

    let key = CacheKey::of(&spec).expect("key");
    let mut tampered = first.clone();
    tampered.excitations.as_mut().expect("block").states[0].energy += 1e-9;
    store.record(&key, &tampered, None).expect("record");
    let error = refusal(execute_cached_verified(
        &ctx,
        &spec,
        &mut store,
        Verification::default(),
    ));
    assert_eq!(error.code(), "NUMERIC", "{error}");
    assert!(error.to_string().contains("/excitations"), "{error}");
    assert_eq!(ctx.memory().used(), 0);
}

fn binary() -> Option<PathBuf> {
    let mut dir = std::env::current_exe().ok()?;
    dir.pop();
    dir.pop();
    let path = dir.join(format!("qemicore{}", std::env::consts::EXE_SUFFIX));
    path.is_file().then_some(path)
}

/// **End to end through the command line.** `qemicore run` on an excitation
/// job document writes the result the library returns and a report with the
/// table of states; `qemicore plan` on the same document names the same run;
/// and a refused combination exits non-zero naming the excited states.
#[test]
fn the_cli_runs_plans_and_refuses_an_excitation_job() {
    let Some(bin) = binary() else { return };
    let dir = std::env::temp_dir().join(format!("qemicore-excitations-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let request = dir.join("cis.in.json");
    let output = dir.join("cis.out.json");
    let report = dir.join("cis.md");
    let spec = water(r#""method":"RHF""#, r#""spin":"both""#, "");
    std::fs::write(&request, spec.to_json().expect("job json")).expect("write request");

    let out = Command::new(&bin)
        .args(["run", "-r"])
        .arg(&request)
        .arg("-o")
        .arg(&output)
        .arg("--report")
        .arg(&report)
        .output()
        .expect("spawn");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let written =
        CalcResult::from_json(&std::fs::read_to_string(&output).expect("result")).expect("parse");
    let library = hf_both();
    assert_eq!(written.run.id, library.run.id);
    assert_eq!(written.excitations, library.excitations);
    let text = std::fs::read_to_string(&report).expect("report");
    assert!(text.contains("| state | spin | ω / Eh |"), "{text}");

    let planned = Command::new(&bin)
        .args(["plan", "-r"])
        .arg(&request)
        .output()
        .expect("spawn");
    assert!(
        planned.status.success(),
        "{}",
        String::from_utf8_lossy(&planned.stderr)
    );
    let plan: serde_json::Value = serde_json::from_slice(&planned.stdout).expect("plan JSON");
    assert_eq!(plan["run_id"], library.run.id.as_str());
    assert!(plan["cost"].get("seconds").is_none(), "{}", plan["cost"]);

    let refused = dir.join("uhf.in.json");
    let refused_out = dir.join("uhf.out.json");
    let open = water(r#""method":"UHF""#, "", "");
    std::fs::write(&refused, open.to_json().expect("job json")).expect("write request");
    let out = Command::new(&bin)
        .args(["run", "-r"])
        .arg(&refused)
        .arg("-o")
        .arg(&refused_out)
        .output()
        .expect("spawn");
    assert!(!out.status.success());
    let said = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stderr),
        std::fs::read_to_string(&refused_out).unwrap_or_default()
    );
    assert!(said.contains("excited states"), "{said}");
    assert!(said.contains("UNSUPPORTED"), "{said}");
    let _ = std::fs::remove_dir_all(&dir);
}

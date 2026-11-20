//! G₀W₀ and BSE (research track) on water in cc-pVDZ.
//!
//! * **PySCF 2.13**, generated once (`fixtures/GW.md`): `pyscf.gw.gw_exact`
//!   over exact integrals (here: a Cholesky decomposition at 1e-10) and
//!   `pyscf.gw.gw_ac` over cc-pVDZ-RIFIT, both at a Hartree–Fock and a PBE
//!   start, linearised and iterative, plus one frozen-core run.
//! * **Internal limits** for the BSE, which PySCF 2.13 does not have: with
//!   the screening off and the Hartree–Fock levels on the diagonal it is
//!   TDHF (full) and CIS (Tamm–Dancoff), compared with
//!   `qemicore_dft::tddft`.
//! * **Physics**: the G₀W₀@PBE ionisation potential of water lands in the
//!   10–13 eV window, the excitonic binding is positive, Tamm–Dancoff bounds
//!   the full BSE from above.

// Generated numbers (fixtures/GW.md), kept as the generator wrote them.
#[rustfmt::skip]
#[allow(clippy::unreadable_literal, dead_code)]
#[path = "fixtures/gw_pyscf.rs"]
mod fixture;

use std::sync::OnceLock;

use qemicore_basis::BasisSet;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ErrorTerm, TermKind};
use qemicore_corr::bse::{self, BseSettings, Screening, Spin};
use qemicore_corr::gw::{
    self, Continuation, Frequency, GwResult, GwSettings, Interaction, Orbitals, Reference,
    SelfConsistency, Solution,
};
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_dft::grid::GridSettings;
use qemicore_ints::cholesky::{self, Cholesky};
use qemicore_ints::df::{self, Fitted};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Screening as EriScreening, eri_index};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::ScfSettings;
use qemicore_scf::fock::{Density, FockContribution};
use qemicore_scf::rhf::{self, RhfResult};
use qemicore_scf::stability::StabilityMode;
use qemicore_tensor::complex::Complex;
use qemicore_tensor::dense::Matrix;

const HOMO: usize = 4;
const LUMO: usize = 5;
const HARTREE_EV: f64 = 27.211_386_245_988; // CODATA 2018
const CHOLESKY_THRESHOLD: f64 = 1e-10;

/// A converged water reference and every interaction the tests run over.
struct Water {
    molecule: Molecule,
    basis: BasisSet,
    scf: RhfResult,
    /// `⟨p|v^mf|p⟩`.
    potential: Vec<f64>,
    /// `⟨p|−K|p⟩` from the exact integrals.
    exchange: Vec<f64>,
    cholesky: Cholesky,
    fitted: Fitted,
}

fn molecule() -> Molecule {
    let atom =
        |s: &str, x: f64, y: f64, z: f64| Atom::new(s, Point::angstrom(x, y, z)).expect("atom");
    Molecule::new(
        vec![
            atom("O", 0.0, 0.0, 0.0),
            atom("H", 0.0, 0.757, 0.587),
            atom("H", 0.0, -0.757, 0.587),
        ],
        0,
        1,
    )
    .expect("molecule")
}

/// `−K` in the AO basis from the dense integrals: `K_μν = Σ_λσ (μλ|νσ) D_λσ`
/// with `D = Σ_i C C` over the occupied orbitals.
fn minus_exchange(eri: &[f64], c: &Matrix<f64>, occupied: usize) -> Matrix<f64> {
    let n = c.rows();
    let mut d = vec![0.0; n * n];
    for l in 0..n {
        for s in 0..n {
            d[l * n + s] = (0..occupied).map(|i| c.get(l, i) * c.get(s, i)).sum();
        }
    }
    let mut k = Matrix::zeros(n, n);
    for m in 0..n {
        for v in 0..n {
            let mut sum = 0.0;
            for l in 0..n {
                for s in 0..n {
                    sum += eri[eri_index(n, m, l, v, s)] * d[l * n + s];
                }
            }
            k.set(m, v, -sum);
        }
    }
    k
}

fn build(pbe: bool) -> Water {
    let ctx = Ctx::new();
    let molecule = molecule();
    let basis = BasisSet::build("cc-pVDZ", &molecule).expect("basis");
    let mut settings = ScfSettings {
        convergence: 1e-11,
        max_iterations: 200,
        keep_integrals: true,
        ..ScfSettings::default()
    };
    settings.stability.mode = StabilityMode::Off;
    let xc = pbe.then(|| {
        XcContribution::new(&ctx, &molecule, &basis, Box::new(Pbe), GridSettings::fine())
            .expect("pbe")
    });
    let scf = rhf::run_with(
        &ctx,
        &molecule,
        &basis,
        &MdEngine::new(),
        settings,
        xc.as_ref().map(|x| x as &dyn FockContribution),
    )
    .expect("scf");
    let eri = match &scf.eri {
        Some(eri) => eri.to_vec(),
        None => MdEngine::new()
            .eri_dense(&ctx, &basis, EriScreening::default(), Derivative::Value)
            .expect("eri"),
    };
    let k = minus_exchange(&eri, &scf.coefficients, scf.n_occupied);
    let exchange = gw::diagonal(&k, &scf.coefficients).expect("exchange");
    let potential = match &xc {
        None => exchange.clone(),
        Some(xc) => {
            let evaluated = xc
                .evaluate(&ctx, &Density::Restricted(&scf.density))
                .expect("vxc");
            let vxc = evaluated.fock.expect("potential");
            gw::diagonal(vxc.alpha(), &scf.coefficients).expect("vxc diagonal")
        }
    };
    let nbf = basis.n_functions();
    let cholesky = cholesky::decompose(&ctx, &eri, nbf, CHOLESKY_THRESHOLD).expect("cholesky");
    let auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &molecule).expect("auxiliary");
    let fitted = df::fit(&ctx, &basis, &auxiliary).expect("fit");
    Water {
        molecule,
        basis,
        scf,
        potential,
        exchange,
        cholesky,
        fitted,
    }
}

fn hf() -> &'static Water {
    static CELL: OnceLock<Water> = OnceLock::new();
    CELL.get_or_init(|| build(false))
}

fn pbe() -> &'static Water {
    static CELL: OnceLock<Water> = OnceLock::new();
    CELL.get_or_init(|| build(true))
}

impl Water {
    fn reference(&self) -> Reference<'_> {
        Reference {
            coefficients: &self.scf.coefficients,
            orbital_energies: &self.scf.orbital_energies,
            occupied: self.scf.n_occupied,
            unpaired: 0,
            potential: &self.potential,
            exchange: Some(&self.exchange),
        }
    }

    fn exact(&self) -> Interaction<'_> {
        Interaction::cholesky(&self.cholesky, CHOLESKY_THRESHOLD)
    }

    fn fit(&self) -> Interaction<'_> {
        Interaction::fitted(&self.fitted, "cc-pVDZ-RIFIT")
    }

    fn run(&self, interaction: Interaction<'_>, settings: &GwSettings) -> GwResult {
        gw::run(&Ctx::new(), interaction, self.reference(), settings).expect("g0w0")
    }
}

fn settings(frequency: Frequency, solution: Solution) -> GwSettings {
    GwSettings {
        frequency,
        solution,
        ..GwSettings::default()
    }
}

fn ac() -> Frequency {
    Frequency::AnalyticContinuation(Continuation::default())
}

fn levels(result: &GwResult) -> (f64, f64) {
    (
        result.get(HOMO).expect("homo").energy,
        result.get(LUMO).expect("lumo").energy,
    )
}

fn compare(label: &str, got: (f64, f64), want: (f64, f64), tolerance: f64) {
    let d = (got.0 - want.0, got.1 - want.1);
    println!(
        "{label}: HOMO {:.9} ({:+.2e})  LUMO {:.9} ({:+.2e})",
        got.0, d.0, got.1, d.1
    );
    assert!(
        d.0.abs() < tolerance && d.1.abs() < tolerance,
        "{label}: {got:?} against {want:?}"
    );
}

#[test]
fn hartree_fock_start_matches_pyscf_exact_and_continuation() {
    let water = hf();
    let f = &fixture::HF;
    assert!((water.scf.energy_total - f.energy).abs() < 1e-8);
    assert!((water.scf.orbital_energies[HOMO] - f.mo_homo).abs() < 1e-7);
    // A Hartree–Fock reference: Σx − v^mf vanishes term by term.
    assert_eq!(water.potential, water.exchange);

    let exact = water.run(
        water.exact(),
        &settings(Frequency::Exact, Solution::Iterative),
    );
    compare("exact iterative", levels(&exact), f.exact_iter, 1e-8);
    let lowest = exact.lowest_excitation.expect("rpa");
    assert!((lowest - f.rpa_lowest).abs() < 1e-7, "lowest RPA {lowest}");
    let linear = water.run(
        water.exact(),
        &settings(Frequency::Exact, Solution::Linearised),
    );
    compare("exact linearised", levels(&linear), f.exact_lin, 1e-8);

    assert_eq!(water.fitted.naux, fixture::NAUX);
    println!(
        "interactions: {} Cholesky vectors at {CHOLESKY_THRESHOLD:.0e}, {} fitted",
        water.cholesky.rank, water.fitted.naux
    );
    let iterative = water.run(water.fit(), &settings(ac(), Solution::Iterative));
    compare("AC iterative", levels(&iterative), f.ac_iter, 1e-8);
    compare(
        "AC iterative (standard Thiele)",
        levels(&iterative),
        f.ac_iter_standard_thiele,
        1e-8,
    );
    let linear = water.run(water.fit(), &settings(ac(), Solution::Linearised));
    compare("AC linearised", levels(&linear), f.ac_lin, 1e-8);
    let frozen = GwSettings {
        frozen_core: Some(1),
        ..settings(ac(), Solution::Iterative)
    };
    compare(
        "AC frozen core",
        levels(&water.run(water.fit(), &frozen)),
        f.ac_frozen1_iter,
        1e-8,
    );
}

#[test]
fn pbe_start_matches_pyscf_to_the_reference_agreement() {
    let water = pbe();
    let f = &fixture::PBE;
    let homo_reference = water.scf.orbital_energies[HOMO] - f.mo_homo;
    let lumo_reference = water.scf.orbital_energies[LUMO] - f.mo_lumo;
    println!(
        "PBE reference against PySCF (grid level 9): E {:+.2e}  HOMO {homo_reference:+.2e}  \
         LUMO {lumo_reference:+.2e}",
        water.scf.energy_total - f.energy
    );
    // The two PBE references differ by their grids (fine here, level 9
    // there), and G0W0 inherits that: a few 1e-8 Ha, measured.
    assert!(homo_reference.abs() < 1e-6 && lumo_reference.abs() < 1e-6);

    let exact = water.run(
        water.exact(),
        &settings(Frequency::Exact, Solution::Iterative),
    );
    compare("PBE exact iterative", levels(&exact), f.exact_iter, 2e-7);
    let linear = water.run(
        water.exact(),
        &settings(Frequency::Exact, Solution::Linearised),
    );
    compare("PBE exact linearised", levels(&linear), f.exact_lin, 2e-7);
    let iterative = water.run(water.fit(), &settings(ac(), Solution::Iterative));
    compare(
        "PBE AC iterative (standard Thiele)",
        levels(&iterative),
        f.ac_iter_standard_thiele,
        2e-7,
    );
    // PySCF's own evaluation repeats the last continued-fraction level; at a
    // PBE start, 0.19 Ha from the Fermi level, that moves the HOMO by 1.4e-5.
    compare(
        "PBE AC iterative (PySCF)",
        levels(&iterative),
        f.ac_iter,
        2e-5,
    );

    // Physics: the G0W0@PBE ionisation potential in the 10-13 eV window,
    // far above the PBE HOMO's 6 eV.
    let ip = exact.ionisation_potential.expect("ip") * HARTREE_EV;
    let ks = -water.scf.orbital_energies[HOMO] * HARTREE_EV;
    println!("G0W0@PBE IP {ip:.3} eV (PBE -HOMO {ks:.3} eV)");
    assert!((10.0..13.0).contains(&ip), "IP {ip} eV");
    let homo = exact.get(HOMO).expect("homo");
    assert!(homo.renormalisation > 0.7 && homo.renormalisation < 1.0);
    let kinds: Vec<TermKind> = homo.budget.terms.iter().map(|t| t.kind).collect();
    assert!(kinds.contains(&TermKind::Method) && kinds.contains(&TermKind::Factorization));

    // The starting-point dependence the method term is sized against.
    let hf_start = hf().run(
        hf().exact(),
        &settings(Frequency::Exact, Solution::Iterative),
    );
    let spread = levels(&hf_start).0 - levels(&exact).0;
    println!("HOMO: G0W0@HF - G0W0@PBE = {spread:+.4} Ha");
    assert!(homo.budget.terms[0].magnitude() > spread.abs());
}

#[test]
fn continuation_agrees_with_the_exact_self_energy_on_the_same_fit() {
    for water in [hf(), pbe()] {
        let exact = water.run(
            water.fit(),
            &settings(Frequency::Exact, Solution::Iterative),
        );
        let continued = water.run(water.fit(), &settings(ac(), Solution::Iterative));
        for orbital in [HOMO, LUMO] {
            let (e, c) = (
                exact.get(orbital).expect("exact"),
                continued.get(orbital).expect("ac"),
            );
            let estimate = c
                .budget
                .terms
                .iter()
                .find(|t| t.kind == TermKind::Numeric)
                .expect("numeric term")
                .magnitude();
            println!(
                "orbital {orbital}: AC - exact = {:+.2e}, refit estimate {estimate:.2e}",
                c.energy - e.energy
            );
            assert!((c.energy - e.energy).abs() < 1e-4);
        }
        // The fit against the exact integrals, which RI_ERROR is sized on.
        let dense = water.run(
            water.exact(),
            &settings(Frequency::Exact, Solution::Iterative),
        );
        let fitted = water.run(
            water.fit(),
            &settings(Frequency::Exact, Solution::Iterative),
        );
        let (d, f) = (levels(&dense), levels(&fitted));
        println!(
            "fit error: HOMO {:+.2e}  LUMO {:+.2e}",
            f.0 - d.0,
            f.1 - d.1
        );
        assert!((f.0 - d.0).abs() < gw::RI_ERROR && (f.1 - d.1).abs() < gw::RI_ERROR);
    }
}

#[test]
fn exchange_from_the_interaction_is_the_exact_exchange() {
    let water = hf();
    let reference = Reference {
        exchange: None,
        ..water.reference()
    };
    let s = settings(Frequency::Exact, Solution::Iterative);
    let computed = gw::run(&Ctx::new(), water.exact(), reference, &s).expect("g0w0");
    let supplied = water.run(water.exact(), &s);
    for orbital in [HOMO, LUMO] {
        let (a, b) = (
            computed.get(orbital).expect("a"),
            supplied.get(orbital).expect("b"),
        );
        assert!((a.exchange - b.exchange).abs() < 1e-8);
        assert!((a.energy - b.energy).abs() < 1e-8);
    }
}

#[test]
fn every_orbital_with_the_exact_self_energy() {
    // Core included: the analytic self-energy has no continuation to fail.
    let water = hf();
    let all = GwSettings {
        orbitals: Orbitals::All,
        ..settings(Frequency::Exact, Solution::Linearised)
    };
    let result = water.run(water.fit(), &all);
    assert_eq!(
        result.quasiparticles.len(),
        water.scf.orbital_energies.len()
    );
    let spectrum = result.spectrum(&water.scf.orbital_energies, water.scf.n_occupied);
    assert!(
        spectrum
            .iter()
            .zip(&result.quasiparticles)
            .all(|(e, q)| e.to_bits() == q.energy.to_bits())
    );
    // Occupied levels rise and virtual levels fall from Hartree–Fock's.
    assert!(result.quasiparticles[1..].iter().all(|q| {
        if q.orbital < water.scf.n_occupied {
            q.energy > q.mean_field
        } else {
            q.energy < q.mean_field || q.orbital > LUMO + 4
        }
    }));
}

fn tdhf_energies(water: &Water, tamm_dancoff: bool, spin: qemicore_dft::tddft::Spin) -> Vec<f64> {
    use qemicore_dft::tddft::{self, Molecular, casida, tda};
    let ctx = Ctx::new();
    let mut settings = ScfSettings {
        convergence: 1e-11,
        max_iterations: 200,
        keep_integrals: true,
        ..ScfSettings::default()
    };
    settings.stability.mode = StabilityMode::Off;
    let molecular = Molecular::new(
        &ctx,
        &water.molecule,
        &water.basis,
        &MdEngine::new(),
        settings,
        &water.scf,
        None,
    )
    .expect("molecular");
    let interaction = molecular.interaction(&ctx).expect("interaction");
    let reference = molecular
        .reference(&ctx, &water.scf, &interaction)
        .expect("reference");
    let settings = tddft::Settings {
        roots: 4,
        spin,
        tolerance: 1e-8,
        ..tddft::Settings::default()
    };
    let excitations = if tamm_dancoff {
        tda::run(&ctx, &reference, settings)
    } else {
        casida::tdhf(&ctx, &reference, settings)
    }
    .expect("tdhf");
    excitations.states.iter().map(|s| s.energy).collect()
}

#[test]
fn unscreened_bse_on_hartree_fock_levels_is_tdhf_and_cis() {
    let water = hf();
    let reference = bse::Reference {
        coefficients: &water.scf.coefficients,
        orbital_energies: &water.scf.orbital_energies,
        quasiparticle_energies: &water.scf.orbital_energies,
        occupied: water.scf.n_occupied,
        unpaired: 0,
    };
    for (spin, tddft_spin) in [
        (Spin::Singlet, qemicore_dft::tddft::Spin::Singlet),
        (Spin::Triplet, qemicore_dft::tddft::Spin::Triplet),
    ] {
        for tamm_dancoff in [true, false] {
            let settings = BseSettings {
                spin,
                tamm_dancoff,
                states: 4,
                screening: Screening::Unscreened,
                ..BseSettings::default()
            };
            let result = bse::run(&Ctx::new(), water.exact(), reference, &settings).expect("bse");
            let want = tdhf_energies(water, tamm_dancoff, tddft_spin);
            for (got, want) in result.excitations.iter().zip(&want) {
                println!(
                    "{spin:?} tda={tamm_dancoff}: {:.9} against {want:.9} ({:+.1e})",
                    got.energy,
                    got.energy - want
                );
                assert!((got.energy - want).abs() < 1e-7);
            }
        }
    }
}

#[test]
fn bse_on_g0w0_binds_and_tamm_dancoff_bounds_from_above() {
    let water = hf();
    let all = GwSettings {
        orbitals: Orbitals::All,
        ..settings(Frequency::Exact, Solution::Linearised)
    };
    let quasiparticles = water.run(water.fit(), &all);
    let spectrum = quasiparticles.spectrum(&water.scf.orbital_energies, water.scf.n_occupied);
    let reference = bse::Reference {
        coefficients: &water.scf.coefficients,
        orbital_energies: &water.scf.orbital_energies,
        quasiparticle_energies: &spectrum,
        occupied: water.scf.n_occupied,
        unpaired: 0,
    };
    let run = |spin, tamm_dancoff| {
        let settings = BseSettings {
            spin,
            tamm_dancoff,
            states: 3,
            ..BseSettings::default()
        };
        bse::run(&Ctx::new(), water.fit(), reference, &settings).expect("bse")
    };
    let full = run(Spin::Singlet, false);
    let tda = run(Spin::Singlet, true);
    let triplet = run(Spin::Triplet, false);
    let gap = full.quasiparticle_gap;
    for (f, t) in full.excitations.iter().zip(&tda.excitations) {
        println!(
            "singlet {:.4} eV (TDA {:.4} eV), {}->{} weight {:.3}",
            f.energy * HARTREE_EV,
            t.energy * HARTREE_EV,
            f.hole,
            f.particle,
            f.weight
        );
        assert!(t.energy >= f.energy - 1e-12);
    }
    let lowest = full.excitations[0].energy;
    println!(
        "QP gap {:.4} eV, lowest singlet {:.4} eV, lowest triplet {:.4} eV",
        gap * HARTREE_EV,
        lowest * HARTREE_EV,
        triplet.excitations[0].energy * HARTREE_EV
    );
    assert!(lowest < gap, "the exciton is bound");
    assert!(triplet.excitations[0].energy < lowest);
    assert_eq!(full.excitations[0].hole, HOMO);
}

#[test]
fn refusals() {
    let water = hf();
    let ctx = Ctx::new();
    let base = settings(Frequency::Exact, Solution::Iterative);
    let unsupported = |r: Result<GwResult, QError>, what: &str| match r {
        Err(QError::Unsupported { what: w, .. }) => assert!(w.contains(what), "{w}"),
        other => panic!("expected refusal of {what}, got {other:?}"),
    };
    let invalid = |r: Result<GwResult, QError>, field: &str| match r {
        Err(QError::InvalidInput { field: f, .. }) => assert_eq!(f, field),
        other => panic!("expected invalid {field}, got {other:?}"),
    };
    let open = Reference {
        unpaired: 2,
        ..water.reference()
    };
    unsupported(gw::run(&ctx, water.exact(), open, &base), "open-shell G0W0");
    for (level, what) in [
        (SelfConsistency::Eigenvalue, "evGW"),
        (SelfConsistency::Quasiparticle, "qsGW"),
    ] {
        let s = GwSettings {
            self_consistency: level,
            ..base.clone()
        };
        unsupported(gw::run(&ctx, water.exact(), water.reference(), &s), what);
    }
    let frozen_orbital = GwSettings {
        frozen_core: Some(1),
        orbitals: Orbitals::Selected(vec![0, HOMO]),
        ..base.clone()
    };
    invalid(
        gw::run(&ctx, water.exact(), water.reference(), &frozen_orbital),
        "gw.orbitals",
    );
    let all_frozen = GwSettings {
        frozen_core: Some(5),
        ..base.clone()
    };
    invalid(
        gw::run(&ctx, water.exact(), water.reference(), &all_frozen),
        "gw.frozen_core",
    );
    let odd = GwSettings {
        frequency: Frequency::AnalyticContinuation(Continuation {
            pade_points: 7,
            ..Continuation::default()
        }),
        ..base.clone()
    };
    invalid(
        gw::run(&ctx, water.exact(), water.reference(), &odd),
        "gw.frequency",
    );
    let mut inverted = water.scf.orbital_energies.clone();
    inverted.swap(HOMO, LUMO);
    let bad = Reference {
        orbital_energies: &inverted,
        ..water.reference()
    };
    invalid(
        gw::run(&ctx, water.exact(), bad, &base),
        "gw.reference.orbital_energies",
    );

    let reference = bse::Reference {
        coefficients: &water.scf.coefficients,
        orbital_energies: &water.scf.orbital_energies,
        quasiparticle_energies: &water.scf.orbital_energies,
        occupied: water.scf.n_occupied,
        unpaired: 1,
    };
    match bse::run(&ctx, water.exact(), reference, &BseSettings::default()) {
        Err(QError::Unsupported { what, .. }) => assert!(what.contains("open-shell BSE")),
        other => panic!("expected the open-shell refusal, got {other:?}"),
    }
    let none = BseSettings {
        states: 0,
        ..BseSettings::default()
    };
    let closed = bse::Reference {
        unpaired: 0,
        ..reference
    };
    assert!(matches!(
        bse::run(&ctx, water.exact(), closed, &none),
        Err(QError::InvalidInput { .. })
    ));
}

#[test]
fn the_continuation_does_not_depend_on_the_thread_count() {
    let water = hf();
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| water.run(water.fit(), &settings(ac(), Solution::Iterative)))
    };
    let (one, three) = (run(1), run(3));
    for (a, b) in one.quasiparticles.iter().zip(&three.quasiparticles) {
        assert_eq!(a.energy.to_bits(), b.energy.to_bits());
    }
}

/// The Numeric term of one quasiparticle.
fn numeric_term(result: &GwResult, orbital: usize) -> f64 {
    result
        .get(orbital)
        .expect("orbital")
        .budget
        .terms
        .iter()
        .find(|t| t.kind == TermKind::Numeric)
        .map_or(0.0, ErrorTerm::magnitude)
}

#[test]
fn the_linearised_continuation_spread_is_a_quasiparticle_energy_difference() {
    // A linearised solution takes Sigma^c at eps. Its continuation spread is
    // the difference of the quasiparticle energies the two approximants give,
    // rebuilt here from the public parts; the self-energies compared at E (the
    // old definition) carry the slope times the shift instead. Shifting the
    // mean-field potential by DELTA moves every quasiparticle by about Z DELTA
    // and must leave the spread where it was.
    const DELTA: f64 = 0.2;
    let water = hf();
    let ctx = Ctx::new();
    let linear = settings(ac(), Solution::Linearised);
    let c = Continuation::default();
    let energies = &water.scf.orbital_energies;
    let occupied = water.scf.n_occupied;
    let orbitals = [HOMO, LUMO];
    let interaction = water.fit();
    let mo = gw::MoTensor::transform(&ctx, &interaction, &water.scf.coefficients).expect("mo");
    let fermi = 0.5 * (energies[occupied - 1] + energies[occupied]);
    let (nodes, _) = gw::ac::grid(c.quadrature, c.scale);
    let evaluation: Vec<f64> = std::iter::once(0.0)
        .chain(nodes.iter().copied())
        .filter(|&w| w < c.fit_cutoff)
        .collect();
    let sigma = gw::ac::imaginary_axis(
        &ctx,
        &mo,
        energies,
        0,
        occupied,
        &orbitals,
        fermi,
        &evaluation,
        &c,
    )
    .expect("imaginary axis");
    let pade = |values: &[Complex], count: usize| {
        let chosen = gw::ac::selection(evaluation.len(), count, c.step_ratio).expect("points");
        let z: Vec<Complex> = chosen
            .iter()
            .map(|&k| Complex::new(fermi, evaluation[k]))
            .collect();
        let f: Vec<Complex> = chosen.iter().map(|&k| values[k]).collect();
        gw::ac::Pade::fit(&z, &f).expect("fit")
    };

    let base = water.run(water.fit(), &linear);
    let potential: Vec<f64> = water.potential.iter().map(|v| v + DELTA).collect();
    let shifted = gw::run(
        &ctx,
        water.fit(),
        Reference {
            potential: &potential,
            ..water.reference()
        },
        &linear,
    )
    .expect("shifted g0w0");
    for (&n, values) in orbitals.iter().zip(&sigma) {
        let (primary, secondary) = (pade(values, c.pade_points), pade(values, c.pade_points - 2));
        let mut spreads = Vec::new();
        let mut old = Vec::new();
        for (result, potential) in [(&base, &water.potential), (&shifted, &potential)] {
            let fixed = water.exchange[n] - potential[n];
            let qp = |approximant: &gw::ac::Pade| {
                gw::qp::solve(n, energies[n], fixed, Solution::Linearised, 0.0, 1, |w| {
                    let (v, d) = approximant.evaluate(Complex::real(w));
                    (v.re, d.re)
                })
                .expect("qp")
            };
            let (first, second) = (qp(&primary), qp(&secondary));
            let q = result.get(n).expect("orbital");
            assert_eq!(q.energy.to_bits(), first.energy.to_bits());
            let spread = numeric_term(result, n);
            assert_eq!(
                spread.to_bits(),
                (second.energy - first.energy).abs().to_bits()
            );
            let (at_e, _) = secondary.evaluate(Complex::real(first.energy));
            old.push((first.renormalisation * (at_e.re - first.correlation)).abs());
            spreads.push(spread);
            println!(
                "orbital {n}, shift {:+.4} Ha: spread {spread:.2e}, self-energies at E {:.2e}",
                q.energy - q.mean_field,
                old.last().expect("old")
            );
        }
        // The fits agree to 1e-10 Ha at a Hartree-Fock start; the old
        // definition is milli-Hartree and grows with the shift.
        assert!(spreads.iter().all(|&s| s < 1e-8), "{spreads:?}");
        assert!(old.iter().all(|&s| s > 1e-4), "{old:?}");
        assert!(
            (spreads[1] - spreads[0]).abs() < 1e-3 * (old[1] - old[0]).abs(),
            "spread {spreads:?} against {old:?}"
        );
    }
}

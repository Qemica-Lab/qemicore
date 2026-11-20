//! The ladder's basis-incompleteness term in the *quantum* budget.
//!
//! A resource job that names a correlation-consistent ladder builds its
//! Hamiltonian in the largest rung. Its classical energy is extrapolated; the
//! Hamiltonian is not, and what phase estimation would return for it is an
//! eigenvalue in that rung's basis. `resource.budget` and every
//! `resource.encodings[].budget` therefore carry one `Basis` term for the
//! whole remaining basis error of that rung, re-derivable from
//! `resource.basis`:
//!
//! ```text
//! minus = |E_HF(L) − E_HF(L−1)| + |E_c(CBS) − E_c(L)| + residual(E_c(CBS))
//! plus  = 0
//! ```
//!
//! # What it is held to
//!
//! * **The formula**, against energies this file gets from *separately
//!   executed single-basis jobs* and combines by the Helgaker two-point form
//!   written out here. The ladder job never supplies its own reference.
//! * **The truth, where it can be had.** For helium the full-CI energy in the
//!   next rung is an eigenvalue of a 900-determinant matrix, and the
//!   non-relativistic limit is known to more digits than matter here. The
//!   term is a labelled heuristic and promises neither; that it covered both
//!   on this atom is measured, printed and pinned as a record, and the two
//!   inequalities are asserted so a change that stops covering is noticed.
//! * **What it must not touch**: `λ`, the query count, the registers, the
//!   factorization terms and an allowance search's selection are those of the
//!   same job in the largest rung alone, bit for bit — for the
//!   single-factorization search in the full space, and for the single-,
//!   double-factorization and hypercontraction searches together in a window.
//!   The joint selection over them is refused with any ladder (its payload
//!   envelope), and that refusal is asserted.
//! * **The company it keeps**: listed in one budget with the precision,
//!   factorization and active-space terms, on the dense and the factorized
//!   route and with the `nevpt2` diagnostic. Listed, never summed: the budget
//!   names its omissions and states no total.
//! * **The classical budget beside it**: the same job's MP2 method term is
//!   scaled by the extrapolated correlation energy the result reports, from
//!   independent rungs, which is what lets a store serve a ladder's document.
//!
//! # Limits
//!
//! Composed only for method MP2 with a bracketed ladder on the all-electron
//! restricted route. One basis set, a Hartree–Fock ladder and the enclosed
//! diagnostic name an omission instead, each with its own reason; those
//! sentences are asserted too. The increments are Hartree–Fock and
//! second-order ones standing in for the basis dependence of the
//! exact-in-basis energy, so nothing here shows the term covers a system
//! whose correlation MP2 describes badly.

use qemicore::basis::BasisSet;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, ResourceInfo, Status};
use qemicore::corr::active::ActiveHamiltonian;
use qemicore::corr::{ao2mo, casci};
use qemicore::ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore::mol::io;
use qemicore::scf::driver::ScfSettings;
use qemicore::scf::rhf;
use qemicore::workflow;
use qemicore_ops::fock::ground_state_in_sector;
use qemicore_ops::jordan_wigner;

const H2: &str = "2\nH2\nH 0 0 0\nH 0 0 0.74\n";
const HE: &str = "1\nHe\nHe 0 0 0\n";

/// The non-relativistic, infinite-nuclear-mass ground-state energy of helium
/// (Pekeris 1959 and every variational calculation since), in Hartree.
const HELIUM_LIMIT: f64 = -2.903_724_377;

/// A job document. `task` is what follows `"prop"` inside the task object,
/// starting with a comma when not empty; `engine` is the engine object's body.
fn spec(geom: &str, method: &str, basis: &str, prop: &str, task: &str, engine: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"charge":0,"mult":1,"geom":{geom}}},
             "method":{{"method":"{method}","basis":"{basis}"}},
             "task":{{"prop":"{prop}"{task}}},
             "engine":{{{engine}}}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

fn run(spec: &JobSpec) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), spec).expect("execute");
    assert_eq!(
        result.status,
        Status::Ok,
        "{:?} {:?}",
        result.error,
        result.warnings
    );
    result
}

fn resource(geom: &str, method: &str, basis: &str, task: &str, engine: &str) -> ResourceInfo {
    run(&spec(geom, method, basis, "resource", task, engine))
        .resource
        .expect("resource")
}

/// `(E_HF, E_c)` of one separately executed MP2 single-basis energy job.
fn rung(geom: &str, basis: &str) -> (f64, f64) {
    rung_with(geom, basis, "")
}

/// [`rung`] with the engine object's body stated, for a fitted Fock build.
fn rung_with(geom: &str, basis: &str, engine: &str) -> (f64, f64) {
    let result = run(&spec(geom, "MP2", basis, "energy", "", engine));
    (
        result.energy.scf,
        result.energy.correlation.expect("MP2 correlation energy"),
    )
}

/// The Helgaker two-point `X⁻³` limit, written out here.
fn limit((x, ex): (f64, f64), (y, ey): (f64, f64)) -> f64 {
    (y.powi(3) * ey - x.powi(3) * ex) / (y.powi(3) - x.powi(3))
}

fn basis_terms(budget: &Budget) -> Vec<&ErrorTerm> {
    budget
        .terms
        .iter()
        .filter(|t| t.kind == TermKind::Basis)
        .collect()
}

/// The one basis term of a resource estimate, after checking that every
/// budget of the estimate carries the same one and that it is the labelled,
/// one-sided heuristic.
fn the_basis_term(resource: &ResourceInfo) -> ErrorTerm {
    let budget = resource.budget.as_ref().expect("budget");
    let terms = basis_terms(budget);
    assert_eq!(terms.len(), 1, "{:?}", budget.terms);
    let term = terms[0].clone();
    assert_eq!(term.basis, ConfidenceBasis::Heuristic);
    assert_eq!(term.coverage, None);
    assert!(term.calibration.is_none());
    assert_eq!(term.plus.to_bits(), 0.0_f64.to_bits(), "one-sided");
    assert!(term.minus.is_finite() && term.minus > 0.0, "{}", term.minus);
    for row in &resource.encodings {
        let own = row.budget.as_ref().expect("encoding budget");
        assert_eq!(basis_terms(own), [&term], "{}", row.encoding);
    }
    // The omission it replaces is gone; what cannot be estimated is still named.
    assert!(
        !resource
            .budget_omits
            .iter()
            .any(|o| o.starts_with("basis-set incompleteness")),
        "{:?}",
        resource.budget_omits
    );
    assert_incomplete(resource);
    term
}

/// The budget names what the job names beside it, and so refuses a total.
fn assert_incomplete(resource: &ResourceInfo) {
    let budget = resource.budget.as_ref().expect("budget");
    assert!(
        resource
            .budget_omits
            .iter()
            .any(|o| o.starts_with("logical error")),
        "{:?}",
        resource.budget_omits
    );
    assert!(
        !budget.omitted.is_empty() && budget.omitted.ends_with(&resource.budget_omits),
        "{:?} against {:?}",
        budget.omitted,
        resource.budget_omits
    );
    let (minus, plus) = budget.total();
    assert!(minus.is_nan() && plus.is_nan(), "({minus}, {plus})");
    assert_eq!(budget.basis(), None);
    assert!(budget.dominant().is_none());
}

/// The largest estimated term, by the larger side.
fn largest_term(budget: &Budget) -> &ErrorTerm {
    budget
        .terms
        .iter()
        .max_by(|a, b| a.magnitude().total_cmp(&b.magnitude()))
        .expect("terms")
}

/// **Two rungs: the closed form over independent single-basis jobs.**
///
/// With `E_c(CBS) = (27 E_c(T) − 8 E_c(D)) / 19`, the distance of the
/// triple-zeta correlation energy from the limit is `(8/19)|E_c(T) − E_c(D)|`,
/// and with two rungs the extrapolation's residual is that same correction.
/// So the term is `|ΔE_HF| + 2·(8/19)|ΔE_c|`, from two jobs that know nothing
/// of the ladder.
#[test]
fn two_rungs_give_the_closed_form_over_independent_single_basis_jobs() {
    let result = run(&spec(H2, "MP2", "cc-pV[DT]Z", "resource", "", ""));
    let estimate = result.resource.as_ref().expect("resource");
    let term = the_basis_term(estimate);

    let (hf_d, ec_d) = rung(H2, "cc-pVDZ");
    let (hf_t, ec_t) = rung(H2, "cc-pVTZ");
    let reference = (hf_t - hf_d).abs();
    let gap = 8.0 / 19.0 * (ec_t - ec_d).abs();
    let expected = reference + 2.0 * gap;
    assert!(
        (term.minus - expected).abs() <= 1e-10,
        "the job's term is {:e} Ha, the closed form {expected:e} Ha",
        term.minus
    );
    // Not a rounding-scale number: the comparison above has something to miss.
    assert!(reference > 1e-3 && gap > 1e-4, "{reference:e}, {gap:e}");

    // The record re-derives the term, component by component.
    let record = estimate.basis.as_ref().expect("ladder record");
    assert_eq!(record.largest, "cc-pVTZ");
    assert_eq!(record.rungs, 2);
    assert!((record.reference_residual_ha - reference).abs() <= 1e-10);
    assert!((record.correlation_gap_ha - gap).abs() <= 1e-10);
    assert!((record.correlation_residual_ha - gap).abs() <= 1e-10);
    let source = term.source.as_deref().expect("source");
    for said in ["cc-pVTZ", "largest of 2", "one-sided", "not a bound"] {
        assert!(source.contains(said), "{source}");
    }

    // The Hamiltonian is the largest rung's and nothing about its cost moved:
    // the same job in cc-pVTZ alone, which composes no term.
    let single = resource(H2, "MP2", "cc-pVTZ", "", "");
    assert_eq!(estimate.orbitals, single.orbitals);
    assert_eq!(estimate.system_qubits, single.system_qubits);
    for (ladder, alone) in [
        (estimate.lambda, single.lambda),
        (estimate.queries, single.queries),
        (estimate.seconds, single.seconds),
    ] {
        assert_eq!(ladder.to_bits(), alone.to_bits());
    }
    assert_eq!(estimate.physical_qubits, single.physical_qubits);
    assert!(single.basis.is_none());
    let (with, without) = (
        estimate.budget.as_ref().unwrap(),
        single.budget.as_ref().unwrap(),
    );
    assert_eq!(with.terms[..with.terms.len() - 1], without.terms[..]);

    // The classical budget of the same job describes the extrapolated energy,
    // so its basis term lacks exactly the distance the Hamiltonian still has.
    let classical: Vec<_> = result
        .unc
        .terms
        .iter()
        .filter(|t| t.kind == TermKind::Basis)
        .collect();
    assert_eq!(classical.len(), 1);
    assert!(
        (term.minus - classical[0].magnitude() - gap).abs() <= 1e-10,
        "{:e} against {:e} + {gap:e}",
        term.minus,
        classical[0].magnitude()
    );

    // And its method term brackets the energy the job reports: a multiple of
    // the extrapolated correlation energy, here from the two independent
    // rungs, not of the largest rung's. A reader re-derives it from the
    // reported number, and the store's freshness guard is such a reader.
    let method: Vec<_> = result
        .unc
        .terms
        .iter()
        .filter(|t| t.kind == TermKind::Method)
        .collect();
    assert_eq!(method.len(), 1);
    let extrapolated = limit((2.0, ec_d), (3.0, ec_t));
    let reported = result.energy.correlation.expect("correlation");
    assert!((reported - extrapolated).abs() <= 1e-10);
    let width = |correlation: f64| {
        let term = workflow::contract::mp2_method_term(correlation).expect("model");
        (term.minus, term.plus)
    };
    let (minus, plus) = width(extrapolated);
    assert!(
        (method[0].minus - minus).abs() <= 1e-10 && (method[0].plus - plus).abs() <= 1e-10,
        "({:e}, {:e}) against ({minus:e}, {plus:e})",
        method[0].minus,
        method[0].plus
    );
    let again = width(reported);
    assert_eq!(method[0].minus.to_bits(), again.0.to_bits());
    assert_eq!(method[0].plus.to_bits(), again.1.to_bits());
    // The largest rung's correlation energy would give a visibly narrower one.
    let narrower = width(ec_t).0.max(width(ec_t).1);
    eprintln!(
        "H2 cc-pV[DT]Z method term {:.6e} Ha; scaled by the cc-pVTZ correlation energy it \
         would be {narrower:.6e} Ha",
        method[0].magnitude()
    );
    assert!(
        method[0].magnitude() - narrower > 1e-5,
        "{:e} against {narrower:e}",
        method[0].magnitude()
    );
}

/// The restricted Hartree–Fock frame of helium in one basis, and its full-CI
/// energy by the determinant solver.
fn helium_full_ci(ctx: &Ctx, basis: &str) -> (ActiveHamiltonian, f64) {
    let mol = io::parse(HE, io::Format::Xyz, 0, 1).expect("molecule");
    let basis = BasisSet::build(basis, &mol).expect("basis");
    let engine = MdEngine::new();
    let one_electron = |operator| {
        engine
            .one_electron(ctx, &mol, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let h_core = one_electron(OneElectronOperator::Kinetic)
        .axpy(1.0, &one_electron(OneElectronOperator::NuclearAttraction))
        .expect("core Hamiltonian");
    let settings = ScfSettings {
        keep_integrals: true,
        ..ScfSettings::default()
    };
    let scf = rhf::run(ctx, &mol, &basis, &engine, settings).expect("rhf");
    let eri = scf.eri.expect("the dense integrals the SCF kept");
    let full = ActiveHamiltonian {
        one_body: ao2mo::one_electron(&h_core, &scf.coefficients).expect("h"),
        two_body: ao2mo::full(ctx, &eri, &scf.coefficients).expect("ao2mo"),
        core_energy: 0.0,
    };
    let energy = casci::run(ctx, &full, casci::Sector { alpha: 1, beta: 1 })
        .expect("full CI")
        .active_energy;
    // Full CI is variational and Hartree–Fock is one of its determinants.
    assert!(energy <= scf.energy_total + 1e-10);
    (full, energy)
}

/// **The truth, on the one atom where it is cheap.**
///
/// Helium in cc-pV[DT]Z: the encoded Hamiltonian is the cc-pVTZ one, whose
/// exact ground state is its full-CI energy. The next rung's full CI (900
/// determinants) is a lower bound on how far that is from the complete-basis
/// value, and the known non-relativistic limit is the value itself. The term
/// is a heuristic and is not *required* to cover either; on this atom it
/// covers both, by the margins printed, and the inequalities are asserted so
/// a change that stops covering is seen.
///
/// The determinant solver is first tied to a second, independent
/// diagonalizer — the Jordan–Wigner matrix in the two-electron sector — in
/// cc-pVDZ, where that matrix (ten qubits) exists.
#[test]
fn the_helium_term_covers_the_next_rung_and_the_known_limit() {
    let ctx = Ctx::new();
    let (frame, determinants) = helium_full_ci(&ctx, "cc-pVDZ");
    let operator = jordan_wigner::hamiltonian(&frame.one_body, &frame.two_body).expect("operator");
    let (qubits, _) = ground_state_in_sector(&ctx, &operator, 2, 0).expect("ground state");
    assert!(
        (qubits - determinants).abs() <= 1e-9,
        "the two exact solvers disagree: {qubits} against {determinants}"
    );

    let (_, e_tz) = helium_full_ci(&ctx, "cc-pVTZ");
    let (_, e_qz) = helium_full_ci(&ctx, "cc-pVQZ");
    let estimate = resource(HE, "MP2", "cc-pV[DT]Z", "", "");
    assert_eq!(estimate.orbitals, 14, "the Hamiltonian is the cc-pVTZ one");
    let term = the_basis_term(&estimate);

    let to_next_rung = e_tz - e_qz;
    let to_limit = e_tz - HELIUM_LIMIT;
    eprintln!(
        "He: E_FCI(cc-pVTZ) = {e_tz:.9}, E_FCI(cc-pVQZ) = {e_qz:.9}; next rung {to_next_rung:.6e} \
         Ha, limit {to_limit:.6e} Ha, term {:.6e} Ha",
        term.minus
    );
    assert!(
        to_next_rung > 1e-4,
        "the next rung must lower the energy by something: {to_next_rung:e}"
    );
    assert!(
        to_limit > to_next_rung,
        "cc-pVQZ full CI is itself above the limit"
    );
    assert!(
        term.minus >= to_next_rung,
        "the term {:e} Ha does not reach the next rung's full CI, {to_next_rung:e} Ha below",
        term.minus
    );
    assert!(
        term.minus >= to_limit,
        "the term {:e} Ha does not reach the non-relativistic limit, {to_limit:e} Ha below",
        term.minus
    );
    // What was measured on 2026-10-11. A record, not a target.
    for (name, measured, pinned) in [
        ("E_FCI(cc-pVTZ)", e_tz, MEASURED_HELIUM.0),
        ("E_FCI(cc-pVQZ)", e_qz, MEASURED_HELIUM.1),
        ("the term", term.minus, MEASURED_HELIUM.2),
    ] {
        assert!(
            (measured - pinned).abs() <= 1e-7,
            "{name} moved: {measured:.10} against the pinned {pinned:.10}"
        );
    }
}

/// `(E_FCI(cc-pVTZ), E_FCI(cc-pVQZ), term)` for helium, as measured.
const MEASURED_HELIUM: (f64, f64, f64) = (-2.900_232_169, -2.902_410_878, 1.214_800e-2);

/// **Three rungs: a larger Hamiltonian, a measured residual, a smaller term.**
///
/// The formula again from separately executed single-basis jobs: the limit is
/// the (T, Q) two-point value, and the residual is its disagreement with the
/// (D, T) one. The quadruple-zeta Hamiltonian is closer to the limit than the
/// triple-zeta one, and its term says so.
#[test]
fn three_rungs_give_a_smaller_term_for_a_larger_hamiltonian() {
    let two = resource(HE, "MP2", "cc-pV[DT]Z", "", "");
    let three = resource(HE, "MP2", "cc-pV[DTQ]Z", "", "");
    let (narrow, wide) = (the_basis_term(&three), the_basis_term(&two));
    assert_eq!((two.orbitals, three.orbitals), (14, 30));

    let (hf_d, ec_d) = rung(HE, "cc-pVDZ");
    let (hf_t, ec_t) = rung(HE, "cc-pVTZ");
    let (hf_q, ec_q) = rung(HE, "cc-pVQZ");
    let upper = limit((3.0, ec_t), (4.0, ec_q));
    let lower = limit((2.0, ec_d), (3.0, ec_t));
    let expected = (hf_q - hf_t).abs() + (upper - ec_q).abs() + (upper - lower).abs();
    assert!(
        (narrow.minus - expected).abs() <= 1e-10,
        "the job's term is {:e} Ha, the three-rung form {expected:e} Ha",
        narrow.minus
    );
    let record = three.basis.as_ref().expect("ladder record");
    assert_eq!((record.largest.as_str(), record.rungs), ("cc-pVQZ", 3));
    assert!((record.correlation_residual_ha - (upper - lower).abs()).abs() <= 1e-10);
    // The two-rung form over the same independent energies, for the other job.
    let two_rung = (hf_t - hf_d).abs() + 2.0 * (lower - ec_t).abs();
    assert!((wide.minus - two_rung).abs() <= 1e-10);
    assert!(
        narrow.minus < wide.minus,
        "{:e} is not below {:e}",
        narrow.minus,
        wide.minus
    );
}

/// **The decision the budget is for.** At a precision far below the basis
/// error, more precision is wasted spend and the flag says so, naming the
/// basis as the largest estimated term. At a precision above it the flag
/// turns, and the term is the same number: it does not depend on the knob.
#[test]
fn a_fine_precision_is_not_the_dominant_term_and_the_basis_is() {
    let fine = resource(H2, "MP2", "cc-pV[DT]Z", r#","precision":1e-6"#, "");
    let coarse = resource(H2, "MP2", "cc-pV[DT]Z", r#","precision":0.5"#, "");
    let term = the_basis_term(&fine);
    assert_eq!(term, the_basis_term(&coarse));

    assert!(!fine.precision_is_dominant);
    assert_eq!(
        largest_term(fine.budget.as_ref().unwrap()).kind,
        TermKind::Basis
    );
    assert!(coarse.precision_is_dominant);
    assert_eq!(
        largest_term(coarse.budget.as_ref().unwrap()).kind,
        TermKind::QpePrecision
    );
    // Without the ladder the same fine precision is the largest thing the
    // budget estimates, which is the answer this term exists to correct.
    let single = resource(H2, "MP2", "cc-pVTZ", r#","precision":1e-6"#, "");
    assert!(single.precision_is_dominant);
}

/// The one sentence a resource estimate without a basis term names, after
/// checking that no budget of it carries a term and no record is present.
fn the_basis_omission(resource: &ResourceInfo) -> &str {
    assert!(resource.basis.is_none());
    for budget in std::iter::once(resource.budget.as_ref().expect("budget")).chain(
        resource
            .encodings
            .iter()
            .map(|row| row.budget.as_ref().expect("encoding budget")),
    ) {
        assert!(basis_terms(budget).is_empty(), "{:?}", budget.terms);
        assert_eq!(
            budget
                .omitted
                .iter()
                .filter(|o| o.starts_with("basis-set incompleteness"))
                .count(),
            1,
            "{:?}",
            budget.omitted
        );
    }
    assert_incomplete(resource);
    let named: Vec<_> = resource
        .budget_omits
        .iter()
        .filter(|o| o.starts_with("basis-set incompleteness"))
        .collect();
    assert_eq!(named.len(), 1, "{:?}", resource.budget_omits);
    named[0]
}

/// **No ladder term, and the reason why.** Each route that composes nothing
/// says which it is and how to get the term, in a sentence of its own.
#[test]
fn a_job_without_the_term_says_why_and_how_to_get_it() {
    let cholesky = r#""cholesky_threshold":1e-5"#;

    let single = resource(H2, "MP2", "cc-pVDZ", "", cholesky);
    let one_basis = the_basis_omission(&single).to_string();
    assert!(one_basis.contains("names one basis set"), "{one_basis}");
    assert!(one_basis.contains("cc-pV[DT]Z"), "{one_basis}");

    let reference = resource(H2, "RHF", "cc-pV[DT]Z", "", cholesky);
    let hartree_fock = the_basis_omission(&reference).to_string();
    assert!(
        hartree_fock.contains("Hartree-Fock reference only"),
        "{hartree_fock}"
    );
    assert!(hartree_fock.contains("method MP2"), "{hartree_fock}");
    // The ladder still chose the Hamiltonian's basis; only the term is absent.
    assert_eq!(reference.orbitals, 28);

    let window = r#","active_space":{"selection":"window","electrons":2,"orbitals":2,
        "diagnostic":"enclosed","construction":"enclosed-hermitian"}"#;
    let direct = r#""fock":"direct","cholesky_threshold":1e-5,"stability":{"mode":"off"}"#;
    let enclosed = resource(H2, "RHF", "STO-3G", window, direct);
    let confined = the_basis_omission(&enclosed).to_string();
    assert!(confined.contains("diagnostic = enclosed"), "{confined}");
    assert!(confined.contains("The mp2 diagnostic"), "{confined}");
    assert!(
        confined.contains("nevpt2 where the ladder's largest rung is within its 32-orbital limit"),
        "{confined}"
    );
    // This budget opens with the diagnostic's own scope statements and then
    // repeats the job's list, which names them too: twice each, as documented
    // and as in every encoding's budget on this route. Nothing else repeats.
    let named = &enclosed.budget.as_ref().expect("budget").omitted;
    let listed = &enclosed.budget_omits;
    assert!(named.len() > listed.len(), "{named:?}");
    let (scope, repeated) = named.split_at(named.len() - listed.len());
    assert_eq!(repeated, &listed[..]);
    for text in scope {
        assert!(text.starts_with("Enclosed") || text.contains("enclosed"));
        assert!(listed.contains(text), "{text}");
    }
    for (index, text) in listed.iter().enumerate() {
        assert!(!listed[..index].contains(text), "named twice: {text}");
    }
    // That budget names its scope before anything is projected, so the flag
    // is not a comparison there: false although every estimated term of this
    // two-orbital model is below the precision.
    assert!(!enclosed.precision_is_dominant);
    assert_eq!(
        largest_term(enclosed.budget.as_ref().expect("budget")).kind,
        TermKind::QpePrecision
    );

    assert!(one_basis != hartree_fock && hartree_fock != confined && one_basis != confined);

    // The enclosed diagnostic cannot meet a ladder at all: its own limit of
    // eight full orbitals is below every ladder's largest rung, and the job
    // is refused before any budget exists. Should that limit ever be lifted,
    // this is where the enclosed omission is then exercised with a ladder.
    let refused = workflow::execute(
        &Ctx::new(),
        &spec(HE, "MP2", "cc-pV[DT]Z", "resource", window, direct),
    )
    .expect("a refusal is a result");
    assert_eq!(refused.status, Status::Fail);
    assert!(refused.resource.is_none());
}

/// The single-factorization row's allowance search, as the bits it selected.
fn selection(resource: &ResourceInfo) -> (usize, Vec<(usize, u32, u64, Option<u64>)>, u64) {
    let row = resource
        .encodings
        .iter()
        .find(|e| e.encoding == "single-factorization")
        .expect("single-factorization row");
    let search = row.allocation.as_ref().expect("allowance search");
    let candidates = search
        .candidates
        .iter()
        .map(|c| {
            (
                c.rank,
                c.coefficient_bits,
                c.non_qpe_bound.to_bits(),
                c.qpe_precision.map(f64::to_bits),
            )
        })
        .collect();
    let precision = row
        .budget
        .as_ref()
        .expect("budget")
        .terms
        .iter()
        .find(|t| t.kind == TermKind::QpePrecision)
        .expect("precision term")
        .magnitude();
    (
        search.selected.expect("a selected candidate"),
        candidates,
        precision.to_bits(),
    )
}

/// **Every encoding carries the term, and no allowance search reads it.**
///
/// A basis error is not something a rank, a register width or a phase
/// precision can buy back, so the search that splits an algorithmic allowance
/// among those must select exactly what it selects for the same Hamiltonian
/// without the term: the same job in cc-pVTZ alone.
#[test]
fn every_encoding_carries_the_term_and_allocation_does_not_read_it() {
    let task = r#","encoding":{"sf_allocation":{"algorithm_target_ha":0.05,"min_bits":14,
        "max_bits":20,"min_rank":50}}"#;
    let engine = r#""cholesky_threshold":1e-9"#;
    let ladder = resource(HE, "MP2", "cc-pV[DT]Z", task, engine);
    let alone = resource(HE, "MP2", "cc-pVTZ", task, engine);

    let term = the_basis_term(&ladder);
    assert!(ladder.encodings.len() >= 2, "{}", ladder.encodings.len());
    the_basis_omission(&alone);

    let (selected, candidates, precision) = selection(&ladder);
    assert_eq!((selected, candidates, precision), selection(&alone));
    // The search did move the precision, so the identity is about something.
    assert_ne!(precision, ladder.precision.to_bits());

    for (with, without) in ladder.encodings.iter().zip(&alone.encodings) {
        assert_eq!(with.encoding, without.encoding);
        assert_eq!(
            (with.rank, with.toffolis, with.logical_qubits),
            (without.rank, without.toffolis, without.logical_qubits)
        );
        assert_eq!(with.lambda.to_bits(), without.lambda.to_bits());
        // The term is the only thing the ladder added to the row's budget.
        let mut rest = with.budget.clone().expect("budget");
        rest.terms.retain(|t| *t != term);
        let own = without.budget.as_ref().expect("budget");
        assert_eq!(rest.terms, own.terms, "{}", with.encoding);
        assert_eq!(rest.combination, own.combination);
    }
}

/// A resource estimate as a document with everything about the basis set
/// taken out of it: the term in every budget, the omission in every list, the
/// record, and the dominance flag the term can turn.
fn without_the_basis_part(resource: &ResourceInfo) -> serde_json::Value {
    const NAMED: &str = "basis-set incompleteness";
    let mut rest = resource.clone();
    rest.basis = None;
    rest.precision_is_dominant = false;
    rest.budget_omits.retain(|o| !o.starts_with(NAMED));
    for budget in rest
        .budget
        .iter_mut()
        .chain(rest.encodings.iter_mut().filter_map(|e| e.budget.as_mut()))
    {
        budget.terms.retain(|t| t.kind != TermKind::Basis);
        budget.omitted.retain(|o| !o.starts_with(NAMED));
    }
    serde_json::to_value(&rest).expect("json")
}

fn kinds(budget: &Budget) -> Vec<TermKind> {
    budget.terms.iter().map(|t| t.kind).collect()
}

/// The four terms, in the order a budget lists them.
const FOUR_TERMS: [TermKind; 4] = [
    TermKind::QpePrecision,
    TermKind::Factorization,
    TermKind::ActiveSpace,
    TermKind::Basis,
];

/// **The four terms in one budget.**
///
/// Phase precision, factorization rank, an active-space diagnostic and basis
/// incompleteness, listed together in `resource.budget` and at the head of
/// every encoding's budget — on the dense route, on the factorized route a
/// fitted Fock build takes, and with the `nevpt2` diagnostic. Listed, not
/// summed: the budget names what it omits and so states no total.
///
/// Each term is held to jobs that know nothing of the combination. The
/// basis term is the two-rung closed form over separately executed
/// single-basis energy jobs with the same Fock build (a fitted build fits
/// every rung, so its increments are its own), and it is the full-space
/// ladder job's bit for bit, because the ladder's energies do not depend on
/// which orbitals are then kept. Everything else in the estimate, the
/// active-space term among it, is that of the same window in cc-pVTZ alone.
#[test]
fn the_basis_term_is_listed_beside_an_active_space_term() {
    let window = r#","active_space":{"selection":"window","electrons":2,"orbitals":2}"#;
    let nevpt2 = r#","active_space":{"selection":"window","electrons":2,"orbitals":2,
        "diagnostic":"nevpt2"}"#;
    let dense = r#""cholesky_threshold":1e-6"#;
    let fitted = r#""fock":"df","cholesky_threshold":1e-6"#;
    for (name, geom, task, engine, fock) in [
        ("dense", H2, window, dense, ""),
        ("factorized", H2, window, fitted, r#""fock":"df""#),
        ("nevpt2", HE, nevpt2, dense, ""),
    ] {
        let ladder = resource(geom, "MP2", "cc-pV[DT]Z", task, engine);
        let alone = resource(geom, "MP2", "cc-pVTZ", task, engine);
        let full_space = resource(geom, "MP2", "cc-pV[DT]Z", "", engine);

        let budget = ladder.budget.as_ref().expect("budget");
        assert_eq!(kinds(budget), FOUR_TERMS, "{name}");
        assert!(ladder.encodings.len() >= 2, "{name}");
        for row in &ladder.encodings {
            let own = kinds(row.budget.as_ref().expect("encoding budget"));
            assert_eq!(own[..4], FOUR_TERMS, "{name}: {}", row.encoding);
        }
        assert_eq!(ladder.orbitals, 2, "{name}: the window, not the rung");

        let term = the_basis_term(&ladder);
        let ((hf_d, ec_d), (hf_t, ec_t)) = (
            rung_with(geom, "cc-pVDZ", fock),
            rung_with(geom, "cc-pVTZ", fock),
        );
        let expected = (hf_t - hf_d).abs() + 2.0 * (8.0 / 19.0) * (ec_t - ec_d).abs();
        assert!(
            (term.minus - expected).abs() <= 1e-10,
            "{name}: the job's term is {:e} Ha, the closed form {expected:e} Ha",
            term.minus
        );
        assert_eq!(term, the_basis_term(&full_space), "{name}");
        assert_eq!(ladder.basis, full_space.basis, "{name}");
        assert_eq!(full_space.orbitals, if geom == H2 { 28 } else { 14 });

        the_basis_omission(&alone);
        let active = |r: &ResourceInfo| {
            let budget = r.budget.as_ref().expect("budget");
            let term = budget
                .terms
                .iter()
                .find(|t| t.kind == TermKind::ActiveSpace);
            term.expect("active-space term").clone()
        };
        assert_eq!(active(&ladder), active(&alone), "{name}");
        assert!(active(&ladder).magnitude() > 0.0, "{name}");
        assert_eq!(ladder.active_space, alone.active_space, "{name}");
        assert_eq!(
            without_the_basis_part(&ladder),
            without_the_basis_part(&alone),
            "{name}"
        );
    }
}

/// **No allowance search reads the term.**
///
/// The single-factorization search is held to this in the full space above.
/// Here the single-factorization, double-factorization and
/// tensor-hypercontraction searches run together on one window of the
/// ladder's Hamiltonian, and the whole estimate — every candidate, bound,
/// selected precision and cost — is the document of the same job in cc-pVTZ
/// alone once the basis part is taken out of both.
///
/// The joint selection over the three cannot meet a ladder: its 64 MiB
/// payload envelope is sized by the basis the Hamiltonian is built in, and
/// helium in cc-pVTZ, the smallest largest rung there is, already exceeds
/// it. That refusal is asserted, so the day it is lifted this test says the
/// joint selection has to be held to the same identity.
#[test]
fn no_allowance_search_reads_the_term() {
    let preparation = r#"{"min_root_bits":6,"max_root_bits":7,"min_conditional_bits":6,
        "max_conditional_bits":7}"#;
    let task = |joint: &str| {
        format!(
            r#","active_space":{{"selection":"window","electrons":2,"orbitals":2}},
            "encoding":{{{joint}
                "sf_allocation":{{"algorithm_target_ha":100.0,"min_bits":6,"max_bits":7,
                    "uniform_preparation":{preparation}}},
                "df_allocation":{{"algorithm_target_ha":100.0,"thresholds_ha":[0.0,0.04,10.0],
                    "min_bits":6,"max_bits":7,"min_rotation_bits":6,"max_rotation_bits":7,
                    "uniform_preparation":{preparation}}},
                "thc":{{"rank":2,"max_iterations":0}},
                "thc_allocation":{{"algorithm_target_ha":100.0,"coefficient_bits":[6,7],
                    "rotation_bits":[6,7],"preparation_bits":[6,7]}}}}"#
        )
    };
    let engine = r#""fock":"direct","cholesky_threshold":0.01,"stability":{"mode":"off"}"#;
    // The hypercontraction fit is given no iterations, so it warns that its
    // residual target was not reached; that and the calibration's standing
    // notice are the only warnings either job may carry.
    let estimate = |basis: &str| {
        let job = spec(HE, "MP2", basis, "resource", &task(""), engine);
        let result = workflow::execute(&Ctx::new(), &job).expect("execute");
        assert_ne!(result.status, Status::Fail, "{:?}", result.error);
        for warning in &result.warnings {
            assert!(
                warning.code == "THC_RESIDUAL_NOT_REACHED"
                    || warning.code.starts_with("CALIBRATION_"),
                "{basis}: {warning:?}"
            );
        }
        result.resource.expect("resource")
    };
    let ladder = estimate("cc-pV[DT]Z");
    let alone = estimate("cc-pVTZ");

    the_basis_term(&ladder);
    the_basis_omission(&alone);
    // Each search ran and selected something, so the identity is about them.
    let row = |name: &str| {
        let found = ladder.encodings.iter().find(|e| e.encoding == name);
        found.unwrap_or_else(|| panic!("no {name} row"))
    };
    let single = row("single-factorization").allocation.as_ref();
    assert!(single.expect("SF search").selected.is_some());
    let double = ladder.df_allocation.as_ref().expect("DF search");
    assert!(double.selected.is_some());
    let hyper = row("tensor-hypercontraction").thc_allocation.as_ref();
    assert!(hyper.expect("THC search").selected().is_some());
    assert_eq!(
        without_the_basis_part(&ladder),
        without_the_basis_part(&alone)
    );

    for basis in ["cc-pV[DT]Z", "cc-pVTZ"] {
        let job = spec(
            HE,
            "MP2",
            basis,
            "resource",
            &task(r#""joint_allocation":true,"#),
            engine,
        );
        let refused = workflow::execute(&Ctx::new(), &job);
        let said = match refused {
            Err(error) => error.to_string(),
            Ok(result) => {
                assert_eq!(result.status, Status::Fail, "{basis}");
                assert!(result.resource.is_none(), "{basis}");
                format!("{:?}", result.error)
            }
        };
        assert!(said.contains("64 MiB payload envelope"), "{basis}: {said}");
    }
}

/// The estimate is the same document at one worker, two and eight.
#[test]
fn the_ladder_estimate_is_identical_at_one_two_and_eight_workers() {
    let job = spec(
        H2,
        "MP2",
        "cc-pV[DT]Z",
        "resource",
        "",
        r#""cholesky_threshold":1e-4"#,
    );
    let at = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                let result = run(&job);
                the_basis_term(result.resource.as_ref().expect("resource"));
                (
                    serde_json::to_string(&result.resource).expect("json"),
                    serde_json::to_string(&result.unc).expect("json"),
                    result.energy.total.to_bits(),
                )
            })
    };
    let one = at(1);
    assert_eq!(one, at(2), "one worker against two");
    assert_eq!(one, at(8), "one worker against eight");
}

/// How the Markdown report opens the ladder record of the H2 cc-pV[DT]Z job.
const REPORTED_RECORD: &str =
    "Basis term: the Hamiltonian is built in `cc-pVTZ`, the largest of `2`";

/// What the report says of a resource-level budget that names omissions.
const REPORTED_NO_TOTAL: &str = "no total and no overall confidence label is stated";

/// The run ids of the H2 RHF/STO-3G resource job and of the H2 MP2/cc-pV[DT]Z
/// one, as first printed on 2026-10-11 by the build that added the term.
// Re-recorded 2026-11-01: 1f2b8a1 raised the stability solver's default `max_iterations` from 40
// to 60, and every canonical request carries it (even with the analysis off), so every identity
// moved once.
const PINNED_RUN_IDS: (&str, &str) = ("6d57d88b", "9e9eb6df");

/// **A job without a ladder gains no key.** The term is asked for by naming
/// a ladder, which was already a different request; no setting was added to
/// ask for it. A result without the term has no `basis` record to serialize,
/// and a document written before the record existed still reads.
#[test]
fn a_job_without_a_ladder_gains_no_key_and_old_documents_still_read() {
    let result = run(&spec(H2, "RHF", "STO-3G", "resource", "", ""));
    let resource = result.resource.as_ref().expect("resource");
    the_basis_omission(resource);
    let mut document = serde_json::to_value(resource).expect("json");
    assert!(document.get("basis").is_none(), "{document}");
    // What an older build wrote: no omissions inside the budget.
    document["budget"]
        .as_object_mut()
        .expect("budget")
        .remove("omitted");
    let old: ResourceInfo = serde_json::from_value(document).expect("an older document");
    assert!(old.basis.is_none());
    assert!(old.budget.expect("budget").omitted.is_empty());

    let ladder_job = spec(H2, "MP2", "cc-pV[DT]Z", "resource", "", "");
    let ladder = run(&ladder_job);
    assert_ne!(result.run.id, ladder.run.id);
    // The request for the term is the ladder's name and nothing else: the
    // resolved documents of this job and of the same job in the largest rung
    // alone differ in `method.basis` only.
    let resolved = |job: &JobSpec| {
        serde_json::to_value(workflow::settings::canonical_spec(job).expect("resolved"))
            .expect("json")
    };
    let mut in_ladder = resolved(&ladder_job);
    let alone = resolved(&spec(H2, "MP2", "cc-pVTZ", "resource", "", ""));
    assert_ne!(in_ladder, alone);
    in_ladder["method"]["basis"] = "cc-pVTZ".into();
    assert_eq!(in_ladder, alone);
    // Both identities as this build computes them, pinned so that a change to
    // either is seen: every stored result is keyed by its own.
    eprintln!(
        "run ids: one basis {}, ladder {}",
        result.run.id, ladder.run.id
    );
    assert_eq!(
        (result.run.id.as_str(), ladder.run.id.as_str()),
        PINNED_RUN_IDS,
        "a job's identity moved; if that is deliberate, every stored result is orphaned"
    );
    let written = serde_json::to_value(ladder.resource.as_ref().expect("resource")).expect("json");
    assert_eq!(written["basis"]["largest"], "cc-pVTZ");
    assert_eq!(written["basis"]["rungs"], 2);

    // The report says the same: the record under the ladder's budget and not
    // under the other, and in both that the budget states no total.
    let report =
        |result: &CalcResult| qemicore::common::report::markdown::render(result).expect("report");
    let (with, without) = (report(&ladder), report(&result));
    assert!(with.contains(REPORTED_RECORD), "{with}");
    let term = the_basis_term(ladder.resource.as_ref().expect("resource"));
    let row = format!("| Basis | `{:.6e}` | `{:.6e}` | ", term.minus, 0.0);
    assert!(with.contains(&row), "{row} is not in\n{with}");
    assert!(!without.contains("Basis term:"), "{without}");
    assert!(!without.contains("| Basis |"), "{without}");
    assert!(with.contains(REPORTED_NO_TOTAL) && without.contains(REPORTED_NO_TOTAL));
    assert!(without.contains("names one basis set"), "{without}");
}

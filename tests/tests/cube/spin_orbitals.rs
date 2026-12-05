//! Orbital cubes of an open-shell reference: that the spin in the name is the
//! spin in the file.
//!
//! The failure this guards against is the one the plain names were refused
//! for: a picture of the other spin's orbital, correct in every digit and
//! wrong in what it claims to show. So the references here never read an
//! orbital:
//!
//! * The `density` and `spin-density` cubes are contracted from the alpha and
//!   beta density *matrices*. Occupied orbital cubes, squared and summed with
//!   the sign their name claims, must reproduce both. Exchanging the two spins
//!   keeps the density and flips the spin density, so only the second identity
//!   can tell them apart, and each test asserts that the exchanged assignment
//!   fails it. (The two paths do share the basis-function sampler; what is
//!   independent is the contraction and the spin assignment.)
//! * Grid overlaps `⟨α_i|β_j⟩` are compared with `C_αᵀ S C_β` from the analytic
//!   overlap integrals, which share nothing with the sampler at all.
//! * A hydrogen atom's one orbital is compared with its Gaussian written out.
//!
//! No tolerance is chosen. A cube value is printed with a fixed number of
//! mantissa digits, read back from the file by [`rounding`], and every bound on
//! a sum of squares is derived from that one number.
//!
//! Refusals are checked where they are made. A request the method, the electron
//! count or the basis-function count rules out fails with no SCF iteration —
//! counted by [`Iterations`] — and the planner refuses it in the same words, so
//! a plan is never returned for a job the run turns away at the door.

use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use qemicore_common::schema::result::Status;
use qemicore_ints::{Derivative, IntegralEngine, OneElectronOperator};
use qemicore_scf::rohf::{self, Convention};
use qemicore_workflow::cubes::{
    OrbitalSource, Orbitals, Reference, Spin, SpinDensity, Which, admit, render_with_orbitals,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

const HYDROXYL: &str = "2\nhydroxyl radical\nO 0.0 0.0 0.0\nH 0.0 0.0 0.97\n";

fn open_shell(xyz: &str, multiplicity: u32) -> Molecule {
    qemicore_mol::io::parse(xyz, Format::Xyz, 0, multiplicity).expect("molecule")
}

/// The largest relative error printing can have put on one cube value.
///
/// Read from the file rather than assumed: a value is written as a mantissa
/// with `d` digits after the point and an exponent, so it is within half a unit
/// of the last mantissa digit, `u = 0.5 · 10⁻ᵈ` of a mantissa that is at least
/// one. Every value token must agree on `d`, or the bound would be the wrong
/// one for some of them.
fn rounding(text: &str) -> f64 {
    let atoms: usize = text
        .lines()
        .nth(2)
        .and_then(|line| line.split_whitespace().next())
        .and_then(|count| count.parse().ok())
        .expect("an atom count");
    let mut digits = None;
    for token in text.lines().skip(6 + atoms).flat_map(str::split_whitespace) {
        let (mantissa, _) = token.split_once('E').expect("an exponent");
        let (_, fraction) = mantissa.split_once('.').expect("a decimal point");
        assert_eq!(*digits.get_or_insert(fraction.len()), fraction.len());
    }
    0.5 * 10f64.powi(-i32::try_from(digits.expect("values")).expect("digits"))
}

/// How far a signed sum of squared printed values may sit from a printed value
/// of the same field, when both were rounded by at most `u` of themselves.
///
/// If `p = t(1 + ε)` with `|ε| ≤ u` is the printed form of a true `t`, then
/// `|p² − t²| = t²|2ε + ε²| ≤ p²(2u + u²)/(1 − u)²`, and summing over orbitals
/// with any signs gives that factor times `squares`, the unsigned sum of the
/// printed squares. The printed field itself is within `u/(1 − u)` of its own
/// magnitude. The last term covers double-precision rounding in two different
/// contraction orders, which is twelve orders below the first.
fn bound(u: f64, squares: f64, printed: f64) -> f64 {
    (2. * u + u * u) / ((1. - u) * (1. - u)) * squares
        + u / (1. - u) * printed.abs()
        + 64. * f64::EPSILON * squares
        + f64::MIN_POSITIVE
}

/// Check `Σ plus² − Σ minus² = field` at every voxel, returning the worst
/// deviation as a fraction of [`bound`]. Does not assert, so that a wrong
/// assignment can be shown to exceed the bound rather than merely assumed to.
fn identity(u: f64, plus: &[&[f64]], minus: &[&[f64]], field: &[f64]) -> f64 {
    let mut worst = 0_f64;
    for (point, &printed) in field.iter().enumerate() {
        let up: f64 = plus.iter().map(|cube| cube[point] * cube[point]).sum();
        let down: f64 = minus.iter().map(|cube| cube[point] * cube[point]).sum();
        worst = worst.max((up - down - printed).abs() / bound(u, up + down, printed));
    }
    worst
}

/// Both spin sets of a converged UHF state, each with its own occupied count.
fn both_spins(state: &qemicore_scf::uhf::UhfResult) -> OrbitalSource<'_> {
    OrbitalSource::Unrestricted {
        alpha: Orbitals {
            coefficients: &state.alpha.coefficients,
            energies: &state.alpha.orbital_energies,
            occupied: state.alpha.n_occupied,
        },
        beta: Orbitals {
            coefficients: &state.beta.coefficients,
            energies: &state.beta.orbital_energies,
            occupied: state.beta.n_occupied,
        },
    }
}

fn values_of(files: &[qemicore_workflow::cubes::CubeFile], name: &str) -> Vec<f64> {
    let file = files
        .iter()
        .find(|file| file.name == name)
        .unwrap_or_else(|| panic!("no {name}"));
    parse(&file.contents).values
}

/// **Occupied orbital cubes rebuild both density cubes, each with its spin.**
///
/// A hydroxyl radical at UHF, in a minimal and a split-valence basis. The alpha
/// and beta orbitals are drawn one by one; the density and the spin density are
/// drawn from the density matrices. `Σα² + Σβ²` must be the first and
/// `Σα² − Σβ²` the second. A resolver that handed out the beta matrix for an
/// alpha name passes the first and fails the second, which is asserted, as is
/// the failure of a sum that leaves one occupied orbital out.
#[test]
fn unrestricted_orbital_cubes_rebuild_the_density_and_the_spin_density() {
    let mol = open_shell(HYDROXYL, 2);
    for basis_name in ["STO-3G", "6-31G"] {
        let basis = BasisSet::build(basis_name, &mol).expect("basis");
        let state = qemicore_scf::uhf::run(
            &Ctx::new(),
            &mol,
            &basis,
            &MdEngine::new(),
            ScfSettings::default(),
        )
        .expect("uhf");
        assert_eq!((state.alpha.n_occupied, state.beta.n_occupied), (5, 4));
        let total = state.alpha.density.axpy(1., &state.beta.density).unwrap();
        let difference = state.alpha.density.axpy(-1., &state.beta.density).unwrap();
        let grid = CubeGrid::around(&mol, 0.4, DEFAULT_PADDING).expect("grid");
        let mut fields = vec![Field::Density, Field::SpinDensity];
        fields.extend((1..=5).map(|n| Field::SpinOrbital(Spin::Alpha, Which::Index(n))));
        fields.extend((1..=4).map(|n| Field::SpinOrbital(Spin::Beta, Which::Index(n))));
        let files = render_with_orbitals(
            &Ctx::new(),
            &mol,
            &basis,
            &total,
            Some(SpinDensity::Difference(&difference)),
            Some(both_spins(&state)),
            &fields,
            &grid,
        )
        .expect("cubes");
        let u = rounding(&files[0].contents);
        assert!((u - 5e-6).abs() < 1e-20, "five mantissa digits: {u:e}");
        let cubes: Vec<Vec<f64>> = files.iter().map(|f| parse(&f.contents).values).collect();
        let (density, spin) = (&cubes[0], &cubes[1]);
        let alpha: Vec<&[f64]> = cubes[2..7].iter().map(Vec::as_slice).collect();
        let beta: Vec<&[f64]> = cubes[7..11].iter().map(Vec::as_slice).collect();
        let all: Vec<&[f64]> = alpha.iter().chain(&beta).copied().collect();

        let total_error = identity(u, &all, &[], density);
        let spin_error = identity(u, &alpha, &beta, spin);
        assert!(
            total_error <= 1.,
            "{basis_name}: Σα² + Σβ² misses the density cube by {total_error:.3} of the bound"
        );
        assert!(
            spin_error <= 1.,
            "{basis_name}: Σα² − Σβ² misses the spin-density cube by {spin_error:.3} of the bound"
        );
        // What the bound can see. Exchanged spins, and one orbital left out.
        let exchanged = identity(u, &beta, &alpha, spin);
        let short = identity(u, &all[1..], &[], density);
        let unlabelled = identity(u, &alpha[..4], &beta, spin);
        assert!(
            exchanged > 1e3,
            "{basis_name}: exchanged spins at {exchanged}"
        );
        assert!(short > 1e3, "{basis_name}: a missing orbital at {short}");
        assert!(
            unlabelled > 1e3,
            "{basis_name}: a missing alpha HOMO at {unlabelled}"
        );
        eprintln!(
            "OH UHF/{basis_name}: density identity at {total_error:.3} and spin identity at \
             {spin_error:.3} of the printed-precision bound (u = {u:e}); exchanged spins at \
             {exchanged:.1e}, a dropped orbital at {short:.1e}"
        );
    }
}

/// **Each spin's cubes are orthonormal, and the two spins overlap as `CᵀSC` says.**
///
/// Three hydrogens in a line, stretched, as a UHF doublet: the alpha and beta
/// orbitals are different functions, so `⟨α_i|β_j⟩` is neither zero nor one.
/// The reference is `C_αᵀ S C_β` with `S` from the analytic overlap integrals —
/// no grid, no sampler. A cube taken from the wrong spin's matrix reproduces
/// the wrong block of that matrix.
///
/// The quadrature is not a source of tolerance here. Every function is an s
/// Gaussian, for which a Riemann sum at spacing `h` errs by `exp(−π²/(a h²))`
/// with `a` the product exponent, below `1e-7` at `0.3` bohr for the tightest
/// pair; the box cuts the most diffuse product off below `1e-6`. What is left
/// is the printed precision: each product of two printed values is within
/// `2u + u²` of itself, so each integral is within that fraction of
/// `∫|φ_i φ_j|`, itself at most one by Cauchy–Schwarz on normalized orbitals.
#[test]
fn spin_orbital_cubes_overlap_as_the_analytic_integrals_say() {
    let mol = open_shell("3\nH3\nH 0 0 0\nH 0 0 0.85\nH 0 0 1.8\n", 2);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let state =
        qemicore_scf::uhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).expect("uhf");
    let overlap = engine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .expect("overlap");
    let n = basis.n_functions();
    assert_eq!(n, 3);
    // Columns 0..3 are alpha, 3..6 beta, as plain vectors of AO coefficients.
    let columns: Vec<Vec<f64>> = [&state.alpha.coefficients, &state.beta.coefficients]
        .into_iter()
        .flat_map(|c| (0..n).map(move |j| c.column(j).to_vec()))
        .collect();
    let analytic = |i: usize, j: usize| -> f64 {
        let mut value = 0.;
        for mu in 0..n {
            for nu in 0..n {
                value += columns[i][mu] * overlap.get(mu, nu) * columns[j][nu];
            }
        }
        value
    };

    let grid = CubeGrid::around(&mol, 0.3, 7.).expect("grid");
    let mut fields: Vec<Field> = Vec::new();
    for spin in [Spin::Alpha, Spin::Beta] {
        fields.extend((1..=n).map(|index| Field::SpinOrbital(spin, Which::Index(index))));
    }
    let total = state.alpha.density.axpy(1., &state.beta.density).unwrap();
    let files = render_with_orbitals(
        &ctx,
        &mol,
        &basis,
        &total,
        None,
        Some(both_spins(&state)),
        &fields,
        &grid,
    )
    .expect("cubes");
    let u = rounding(&files[0].contents);
    let cubes: Vec<Vec<f64>> = files.iter().map(|f| parse(&f.contents).values).collect();
    let volume = grid.cell_volume();
    let quadrature = |i: usize, j: usize| -> f64 {
        cubes[i]
            .iter()
            .zip(&cubes[j])
            .map(|(a, b)| a * b)
            .sum::<f64>()
            * volume
    };
    // Printed precision on a product, plus the quadrature and box terms above.
    let tolerance = (2. * u + u * u) / ((1. - u) * (1. - u)) + 2e-6;

    let mut worst = 0_f64;
    let mut mixed = 0_f64;
    let mut wrong_spin = 0_f64;
    for i in 0..2 * n {
        for j in 0..2 * n {
            let reference = analytic(i, j);
            let same_spin = (i < n) == (j < n);
            if same_spin {
                // The SCF's own orthonormality, analytically, before any grid.
                let expected = f64::from(u8::from(i == j));
                assert!(
                    (reference - expected).abs() < 1e-9,
                    "CᵀSC[{i},{j}] = {reference}"
                );
            } else {
                mixed = mixed.max(reference.abs().min(1. - reference.abs()));
                // What the same cube pair would have to match had the beta
                // name been served from the alpha matrix, or the reverse.
                let other = analytic(i, (j + n) % (2 * n));
                wrong_spin = wrong_spin.max((reference - other).abs());
            }
            let error = (quadrature(i, j) - reference).abs();
            assert!(
                error <= tolerance,
                "⟨{i}|{j}⟩ on the grid is {:.8}, analytically {reference:.8}",
                quadrature(i, j)
            );
            worst = worst.max(error);
        }
    }
    assert!(
        mixed > 1e3 * tolerance && wrong_spin > 1e3 * tolerance,
        "the cross-spin block must differ from a permutation by far more than the \
         tolerance for this to test anything: {mixed:.2e}, {wrong_spin:.2e}"
    );
    eprintln!(
        "H3 UHF/STO-3G: 36 grid overlaps within {worst:.2e} of CᵀSC (tolerance {tolerance:.2e}); \
         cross-spin entries up to {mixed:.3} from 0 or 1, wrong-spin block {wrong_spin:.3} away"
    );
}

// The hydroxyl radical and hydrogen fluoride as a job spells them: six STO-3G
// functions each, five alpha and four beta electrons in the first.
const RADICAL: &str = "O 0 0 0\nH 0 0 0.97";
const FLUORIDE: &str = "H 0 0 0\nF 0 0 0.917";

/// Method, geometry, multiplicity, the field asked for, and what the refusal
/// must say.
type Refused = (&'static str, &'static str, u32, &'static str, &'static str);

/// Spellings that belong to another reference, with the one each message names.
const WRONG_SPIN: [Refused; 13] = [
    ("UHF", RADICAL, 2, "homo", "\"alpha-homo\""),
    ("UHF", RADICAL, 2, "lumo", "\"beta-lumo\""),
    ("UHF", RADICAL, 2, "mo:3", "\"alpha:<n>\""),
    ("HF", RADICAL, 2, "homo", "\"alpha-homo\""),
    ("MP2", RADICAL, 2, "lumo", "\"alpha-lumo\""),
    ("ROHF", RADICAL, 2, "homo", "\"alpha-homo\""),
    ("ROHF", RADICAL, 2, "lumo", "\"beta-lumo\""),
    ("ROHF", RADICAL, 2, "alpha:3", "\"mo:3\""),
    ("ROHF", RADICAL, 2, "beta:5", "\"mo:5\""),
    ("RHF", FLUORIDE, 1, "alpha-homo", "\"homo\""),
    ("RHF", FLUORIDE, 1, "beta-lumo", "\"lumo\""),
    ("HF", FLUORIDE, 1, "alpha:2", "\"mo:2\""),
    // A UHF reference has two sets even when every electron is paired.
    ("UHF", FLUORIDE, 1, "homo", "\"alpha-homo\""),
];

/// Correctly spelled requests the basis is too small for: an index one past
/// its six functions, and a LUMO of a spin whose electrons fill the one
/// function a hydrogen or helium atom has in STO-3G.
const PAST_THE_BASIS: [Refused; 9] = [
    (
        "UHF",
        RADICAL,
        2,
        "beta:7",
        "orbital 7 was asked for and this basis has 6",
    ),
    (
        "UHF",
        RADICAL,
        2,
        "alpha:99",
        "orbital 99 was asked for and this basis has 6",
    ),
    (
        "MP2",
        RADICAL,
        2,
        "alpha:7",
        "orbital 7 was asked for and this basis has 6",
    ),
    (
        "ROHF",
        RADICAL,
        2,
        "mo:7",
        "orbital 7 was asked for and this basis has 6",
    ),
    (
        "RHF",
        FLUORIDE,
        1,
        "mo:7",
        "orbital 7 was asked for and this basis has 6",
    ),
    (
        "UHF",
        "H 0 0 0",
        2,
        "alpha-lumo",
        "1 alpha orbitals is occupied",
    ),
    (
        "ROHF",
        "H 0 0 0",
        2,
        "alpha-lumo",
        "1 alpha orbitals is occupied",
    ),
    (
        "UHF",
        "He 0 0 0",
        1,
        "beta-lumo",
        "1 beta orbitals is occupied",
    ),
    (
        "RHF",
        "He 0 0 0",
        1,
        "lumo",
        "orbital 2 was asked for and this basis has 1",
    ),
];

fn job(method: &str, geometry: &str, multiplicity: u32, cubes: &[&str]) -> JobSpec {
    JobSpec::from_json(
        &serde_json::json!({
            "mol": {"geom": geometry, "mult": multiplicity},
            "method": {"method": method, "basis": "STO-3G"},
            "task": {"cubes": cubes},
            "engine": {"convergence": 1e-10, "max_iterations": 256, "stability": {"mode": "off"}}
        })
        .to_string(),
    )
    .expect("spec")
}

/// Counts SCF iterations, so "refused before the SCF" is observed, not inferred.
#[derive(Default)]
struct Iterations(AtomicUsize);

impl ProgressSink for Iterations {
    fn emit(&self, progress: &Progress) {
        if matches!(progress.detail, Detail::ScfIteration { .. }) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
}

/// Run a job and report its files and how many SCF iterations it took.
fn run(
    spec: &JobSpec,
) -> (
    qemicore_common::schema::result::CalcResult,
    Vec<qemicore_workflow::cubes::CubeFile>,
    usize,
) {
    let sink = Arc::new(Iterations::default());
    let ctx = Ctx::new().with_progress(sink.clone());
    let (result, exports) = qemicore_workflow::execute_with_exports(&ctx, spec).expect("document");
    assert_eq!(ctx.memory().used(), 0);
    (result, exports.cubes, sink.0.load(Ordering::SeqCst))
}

// Triplet methylene near its equilibrium: 1.078 Å bonds at 134 degrees.
const METHYLENE: &str = "C 0 0 0\nH 0 0.992 0.421\nH 0 -0.992 0.421";

/// **Through the job spec, for every open-shell reference this build runs.**
///
/// The same two identities as above, but on the files a request produces, so
/// that what is checked includes the executor handing the alpha set to the
/// alpha name. UHF and UKS each draw from their own two sets.
#[test]
fn unrestricted_jobs_deliver_spin_labelled_orbitals_that_rebuild_their_densities() {
    for (method, functional) in [("UHF", ""), ("UHF", "LDA")] {
        let mut spec = job(
            method,
            "O 0 0 0\nH 0 0 0.97",
            2,
            &[
                "density",
                "spin-density",
                "alpha:1",
                "alpha:2",
                "alpha:3",
                "alpha:4",
                "alpha:5",
                "alpha:6",
                "beta:1",
                "beta:2",
                "beta:3",
                "beta:4",
                "beta:5",
                "alpha-homo",
                "alpha-lumo",
                "beta-homo",
                "beta-lumo",
            ],
        );
        spec.method.functional = functional.into();
        let (result, files, iterations) = run(&spec);
        assert_ne!(
            result.status,
            Status::Fail,
            "{functional}: {:?}",
            result.error
        );
        assert!(iterations > 0, "the iteration counter must see a real SCF");
        assert_eq!(files.len(), 17);
        let u = rounding(&files[0].contents);
        let cube = |name: &str| values_of(&files, name);
        let alpha: Vec<Vec<f64>> = (1..=5).map(|n| cube(&format!("alpha-{n}.cube"))).collect();
        let beta: Vec<Vec<f64>> = (1..=4).map(|n| cube(&format!("beta-{n}.cube"))).collect();
        let alpha: Vec<&[f64]> = alpha.iter().map(Vec::as_slice).collect();
        let beta: Vec<&[f64]> = beta.iter().map(Vec::as_slice).collect();
        let all: Vec<&[f64]> = alpha.iter().chain(&beta).copied().collect();
        let total = identity(u, &all, &[], &cube("density.cube"));
        let spin = identity(u, &alpha, &beta, &cube("spin-density.cube"));
        let exchanged = identity(u, &beta, &alpha, &cube("spin-density.cube"));
        assert!(
            total <= 1. && spin <= 1.,
            "{method} {functional}: {total:.3}, {spin:.3}"
        );
        assert!(
            exchanged > 1e3,
            "{method} {functional}: exchanged spins at {exchanged}"
        );
        // The frontier names are the columns the electron count says they are:
        // five alpha electrons and four beta ones.
        assert_eq!(cube("alpha-homo.cube"), cube("alpha-5.cube"));
        assert_eq!(cube("alpha-lumo.cube"), cube("alpha-6.cube"));
        assert_eq!(cube("beta-homo.cube"), cube("beta-4.cube"));
        assert_eq!(cube("beta-lumo.cube"), cube("beta-5.cube"));
        let subtitle = |name: &str| {
            let file = files.iter().find(|f| f.name == name).unwrap();
            file.contents.lines().nth(1).unwrap().to_owned()
        };
        assert!(subtitle("alpha-homo.cube").starts_with("alpha molecular orbital 5 (occupied)"));
        assert!(subtitle("beta-lumo.cube").starts_with("beta molecular orbital 5 (virtual)"));
        eprintln!(
            "OH {method}{}{functional}/STO-3G job: density {total:.3}, spin {spin:.3} of the \
             bound; exchanged spins {exchanged:.1e}",
            if functional.is_empty() { "" } else { "+" }
        );
    }
}

/// **The same, where both spins share one set of spatial orbitals.**
///
/// Triplet methylene at ROHF has three doubly and two singly occupied
/// orbitals, so the density is `2·Σ(mo:1..3)² + (mo:4)² + (mo:5)²` and the spin
/// density is the two singly occupied squares alone — which is also what
/// `beta-lumo² + alpha-homo²` must be, without either name being resolved by
/// the test. The reference again is the pair of density matrices.
#[test]
fn a_restricted_open_shell_job_names_its_shared_orbitals_by_occupation() {
    let spec = job(
        "ROHF",
        METHYLENE,
        3,
        &[
            "density",
            "spin-density",
            "mo:1",
            "mo:2",
            "mo:3",
            "mo:4",
            "mo:5",
            "mo:6",
            "alpha-homo",
            "alpha-lumo",
            "beta-homo",
            "beta-lumo",
        ],
    );
    let (result, files, _) = run(&spec);
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    let u = rounding(&files[0].contents);
    let cube = |name: &str| values_of(&files, name);
    let orbitals: Vec<Vec<f64>> = (1..=5).map(|n| cube(&format!("mo-{n}.cube"))).collect();
    let orbitals: Vec<&[f64]> = orbitals.iter().map(Vec::as_slice).collect();
    // Doubly occupied orbitals are counted once per spin.
    let all: Vec<&[f64]> = orbitals.iter().chain(&orbitals[..3]).copied().collect();
    let total = identity(u, &all, &[], &cube("density.cube"));
    let spin = identity(u, &orbitals[3..], &[], &cube("spin-density.cube"));
    assert!(total <= 1. && spin <= 1., "ROHF: {total:.3}, {spin:.3}");
    let (alpha_homo, beta_lumo) = (cube("alpha-homo.cube"), cube("beta-lumo.cube"));
    let frontier = identity(
        u,
        &[&alpha_homo, &beta_lumo],
        &[],
        &cube("spin-density.cube"),
    );
    assert!(
        frontier <= 1.,
        "ROHF: alpha-homo² + beta-lumo² at {frontier:.3}"
    );
    // And each alone does not: they are two different singly occupied orbitals.
    let one = identity(
        u,
        &[&alpha_homo, &alpha_homo],
        &[],
        &cube("spin-density.cube"),
    );
    assert!(one > 1e3, "ROHF: alpha-homo twice at {one}");
    // The shared set, under the name each spin's count gives it. The files are
    // not byte-identical — the title carries the name asked for — so the value
    // blocks are compared and the two comment lines are shown to differ.
    for (labelled, plain) in [
        ("alpha-homo.cube", "mo-5.cube"),
        ("alpha-lumo.cube", "mo-6.cube"),
        ("beta-homo.cube", "mo-3.cube"),
        ("beta-lumo.cube", "mo-4.cube"),
    ] {
        assert_eq!(cube(labelled), cube(plain), "{labelled} is {plain}");
        let text = |name: &str| &files.iter().find(|f| f.name == name).unwrap().contents;
        let (a, b) = (text(labelled), text(plain));
        let head = |t: &str, line: usize| t.lines().nth(line).unwrap().to_owned();
        assert_ne!(head(a, 0), head(b, 0));
        assert!(
            head(a, 1).ends_with(&head(b, 1)),
            "{} / {}",
            head(a, 1),
            head(b, 1)
        );
        assert!(head(b, 1).starts_with("ROHF spatial orbital"));
        assert!(head(b, 1).contains("shared by both spins"));
        assert!(head(b, 1).ends_with(
            "and the mixing within its occupation block depend on the ROHF canonicalization"
        ));
        assert_eq!(
            a.lines().skip(2).collect::<Vec<_>>(),
            b.lines().skip(2).collect::<Vec<_>>()
        );
    }
    let text = &files
        .iter()
        .find(|f| f.name == "beta-lumo.cube")
        .unwrap()
        .contents;
    assert!(
        text.lines()
            .nth(1)
            .unwrap()
            .starts_with("beta LUMO: ROHF spatial orbital 4 (singly occupied)")
    );
    eprintln!(
        "CH2 triplet ROHF/STO-3G job: density {total:.3}, spin {spin:.3}, frontier pair \
         {frontier:.3} of the bound; one frontier orbital twice {one:.1e}"
    );
}

/// **One electron: the orbital is the Gaussian, and there is no beta HOMO.**
///
/// A hydrogen atom in STO-3G has one basis function, so its occupied alpha
/// orbital is that contracted shell, normalized — written out here from the
/// primitives. The empty beta set's one orbital is the same function, unoccupied.
#[test]
fn a_hydrogen_atom_draws_its_gaussian_and_has_no_beta_homo() {
    let mol = open_shell("1\nH\nH 0 0 0\n", 2);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let shell = &basis.shells[0];
    assert_eq!((basis.shells.len(), shell.l), (1, 0));
    let primitives = || shell.exponents.iter().zip(&shell.coefficients);
    let mut norm = 0.;
    for (&a, &ca) in primitives() {
        for (&b, &cb) in primitives() {
            norm += ca * cb * (std::f64::consts::PI / (a + b)).powf(1.5);
        }
    }
    for method in ["UHF", "ROHF"] {
        let spec = job(
            method,
            "H 0 0 0",
            2,
            &["density", "spin-density", "alpha-homo", "beta-lumo"],
        );
        let (result, files, _) = run(&spec);
        assert_ne!(result.status, Status::Fail, "{method}: {:?}", result.error);
        let u = rounding(&files[0].contents);
        let parsed: Vec<Parsed> = files.iter().map(|f| parse(&f.contents)).collect();
        let grid = &parsed[2];
        let mut index = 0;
        for i in 0..grid.counts[0] {
            for j in 0..grid.counts[1] {
                for k in 0..grid.counts[2] {
                    let r2: f64 = [i, j, k]
                        .iter()
                        .enumerate()
                        .map(|(axis, &step)| {
                            (grid.origin[axis] + step as f64 * grid.spacing[axis]).powi(2)
                        })
                        .sum();
                    let expected = primitives()
                        .map(|(&a, &c)| c * (-a * r2).exp())
                        .sum::<f64>()
                        / norm.sqrt();
                    for orbital in [&parsed[2], &parsed[3]] {
                        // The overall sign of an orbital is not a property of it.
                        let written = orbital.values[index].abs();
                        assert!(
                            (written - expected).abs() <= 1.02 * u * expected,
                            "{method} voxel {index}: {written:e} against {expected:e}"
                        );
                    }
                    index += 1;
                }
            }
        }
        for orbital in [&parsed[2], &parsed[3]] {
            let values = &orbital.values;
            assert!(
                values.iter().all(|v| *v > 0.) || values.iter().all(|v| *v < 0.),
                "an s orbital has no node"
            );
        }
        // One alpha electron: its square is the density and the spin density.
        let homo = [parsed[2].values.as_slice()];
        assert!(identity(u, &homo, &[], &parsed[0].values) <= 1., "{method}");
        assert!(identity(u, &homo, &[], &parsed[1].values) <= 1., "{method}");

        let refused = job(method, "H 0 0 0", 2, &["density", "beta-homo"]);
        let (result, files, iterations) = run(&refused);
        assert_eq!(result.status, Status::Fail);
        assert!(
            files.is_empty(),
            "a refusal writes nothing, the density included"
        );
        assert_eq!(iterations, 0, "{method}: refused before the SCF");
        let error = result.error.expect("error");
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(error.to_string().contains("no beta electrons"), "{error}");

        // One function and one alpha electron leave no alpha virtual. The
        // function count says so, and it is refused before the SCF.
        let refused = job(method, "H 0 0 0", 2, &["alpha-lumo"]);
        let (result, files, iterations) = run(&refused);
        assert_eq!(result.status, Status::Fail);
        assert!(files.is_empty());
        assert_eq!(iterations, 0, "{method}: refused before the SCF");
        let error = result.error.expect("error").to_string();
        assert!(error.contains("no alpha LUMO"), "{method}: {error}");
    }
}

/// **A spelling that belongs to another reference is refused before the SCF.**
///
/// The matrix of the module documentation, through the public request: plain
/// names on two spin sets, spin-labelled names on a closed shell, `alpha:<n>` on
/// the one shared ROHF set, and plain `homo` on ROHF, whose frontier depends on
/// the spin. Each is a failed result naming the spelling to use, with no file
/// and — counted, not assumed — no SCF iteration. An accepted request on the
/// same molecule is run beside them so the counter is known to count.
#[test]
fn wrong_spin_spellings_are_refused_before_any_scf_iteration() {
    let hydroxyl = RADICAL;
    for (method, geometry, multiplicity, field, names) in WRONG_SPIN {
        let spec = job(method, geometry, multiplicity, &["density", field]);
        let (result, files, iterations) = run(&spec);
        assert_eq!(result.status, Status::Fail, "{method} {field}");
        assert!(files.is_empty(), "{method} {field}: no partial files");
        assert_eq!(iterations, 0, "{method} {field}: refused before the SCF");
        let error = result.error.expect("error");
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(
            error.to_string().contains(names),
            "{method} {field}: {error}"
        );
        assert!(error.to_string().contains("task.cubes"), "{error}");
    }
    // The same rule as a function of the reference alone.
    let labelled = Field::SpinOrbital(Spin::Alpha, Which::Homo);
    assert!(admit(&[labelled], Reference::Unrestricted, [5, 4]).is_ok());
    assert!(admit(&[labelled], Reference::RestrictedOpen, [5, 4]).is_ok());
    assert!(admit(&[labelled], Reference::ClosedShell, [5, 5]).is_err());
    assert!(admit(&[Field::Orbital(3)], Reference::RestrictedOpen, [5, 4]).is_ok());
    assert!(admit(&[Field::Homo], Reference::RestrictedOpen, [5, 4]).is_err());

    // The counter counts: an accepted request on a UHF closed shell iterates,
    // and its two HOMOs, one per spin, rebuild the two-electron density.
    let spec = job(
        "UHF",
        "He 0 0 0",
        1,
        &["density", "spin-density", "alpha-homo", "beta-homo"],
    );
    let (result, files, iterations) = run(&spec);
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert!(iterations > 0);
    let u = rounding(&files[0].contents);
    let cubes: Vec<Vec<f64>> = files.iter().map(|f| parse(&f.contents).values).collect();
    assert!(identity(u, &[&cubes[2], &cubes[3]], &[], &cubes[0]) <= 1.);
    assert!(identity(u, &[&cubes[2]], &[&cubes[3]], &cubes[1]) <= 1.);

    // What is not a spelling at all never becomes a job.
    for field in ["alpha:0", "beta:x", "alpha", "up-homo", "alpha-homo-2"] {
        let spec = job("UHF", hydroxyl, 2, &[field]);
        let refused = qemicore_workflow::settings::canonical_spec(&spec).expect_err(field);
        assert_eq!(refused.code(), "INVALID_INPUT");
    }
}

/// **What the basis cannot hold is refused from its function count, before the SCF.**
///
/// A set has at most as many orbitals as the basis has functions, and that
/// count is known as soon as the basis is built. So an index past it, or a LUMO
/// of a spin whose electrons already fill it, fails with no SCF iteration —
/// and with no optimization either, which on this path would have run first
/// and been thrown away. The count each message quotes is not taken from the
/// refusal: it is the one the planner reports for the same molecule with the
/// orbital field left out, and the last orbital that count allows is drawn.
#[test]
fn an_index_or_a_lumo_past_the_basis_is_refused_before_any_scf_iteration() {
    for (method, geometry, multiplicity, field, says) in PAST_THE_BASIS {
        let functions =
            qemicore_workflow::plan(&job(method, geometry, multiplicity, &["density"]), u64::MAX)
                .expect("plan")
                .basis
                .functions;
        assert!(
            says.contains(&format!("basis has {functions}"))
                || says.starts_with(&format!("{functions} ")),
            "{method} {field}: the planner counts {functions} functions"
        );
        for property in ["energy", "optimize"] {
            let mut spec = job(method, geometry, multiplicity, &["density", field]);
            if property == "optimize" {
                // An optimization of a correlated energy or of one atom is
                // refused for its own reasons; those are not this test.
                if method == "MP2" || !geometry.contains('\n') {
                    continue;
                }
                spec.task.prop = property.into();
            }
            let (result, files, iterations) = run(&spec);
            assert_eq!(result.status, Status::Fail, "{method} {field} {property}");
            assert!(files.is_empty(), "{method} {field}: no partial files");
            assert_eq!(
                iterations, 0,
                "{method} {field} {property}: refused before the SCF"
            );
            let error = result.error.expect("error");
            assert_eq!(error.code(), "INVALID_INPUT");
            assert!(
                error.to_string().contains(says),
                "{method} {field}: {error}"
            );
            assert!(error.to_string().contains("task.cubes"), "{error}");
        }
    }
    // The boundary from the other side: the sixth orbital of each spin, and a
    // LUMO where one function is still empty, are drawn.
    for (method, geometry, multiplicity, cubes) in [
        ("UHF", RADICAL, 2, &["alpha:6", "beta:6", "alpha-lumo"][..]),
        ("ROHF", RADICAL, 2, &["mo:6", "alpha-lumo", "beta-lumo"]),
        ("RHF", FLUORIDE, 1, &["mo:6", "lumo"]),
        ("UHF", "H 0 0 0", 2, &["beta-lumo"]),
    ] {
        let (result, files, iterations) = run(&job(method, geometry, multiplicity, cubes));
        assert_ne!(result.status, Status::Fail, "{method}: {:?}", result.error);
        assert!(iterations > 0);
        assert_eq!(files.len(), cubes.len());
    }
    // Six functions, five alpha electrons: the alpha LUMO is the sixth orbital.
    let (_, files, _) = run(&job("UHF", RADICAL, 2, &["alpha:6", "alpha-lumo"]));
    assert_eq!(
        values_of(&files, "alpha-lumo.cube"),
        values_of(&files, "alpha-6.cube")
    );
}

/// **A plan is not returned for a request the run refuses at the door.**
///
/// The planner is asked first by anyone deciding whether to submit a job, and
/// it promises that a plan which succeeds is one the run will not refuse. So
/// every refusal above — a spelling of another reference, a HOMO of a spin with
/// no electrons, an index or a LUMO past the basis — is put to the planner and
/// to the run, and the two must fail with the same code, on the same field, in
/// the same words. Beside them one accepted request per reference is planned
/// and run, and the id the plan promised is the id the run carries.
#[test]
fn the_planner_refuses_what_the_run_refuses_and_promises_the_id_of_what_it_accepts() {
    let no_beta: [Refused; 2] = [
        ("UHF", "H 0 0 0", 2, "beta-homo", "no beta electrons"),
        ("ROHF", "H 0 0 0", 2, "beta-homo", "no beta electrons"),
    ];
    let mut refused = 0;
    for (method, geometry, multiplicity, field, says) in
        WRONG_SPIN.into_iter().chain(PAST_THE_BASIS).chain(no_beta)
    {
        let spec = job(method, geometry, multiplicity, &["density", field]);
        let planned = qemicore_workflow::plan(&spec, u64::MAX)
            .expect_err("a plan for a request the run refuses");
        assert_eq!(planned.code(), "INVALID_INPUT", "{method} {field}");
        let planned = planned.to_string();
        assert!(planned.contains(says), "{method} {field}: {planned}");
        assert!(
            planned.contains("task.cubes"),
            "{method} {field}: {planned}"
        );
        let (result, files, iterations) = run(&spec);
        assert!(files.is_empty() && iterations == 0, "{method} {field}");
        assert_eq!(
            result.error.expect("error").to_string(),
            planned,
            "{method} {field}: the plan and the run give one refusal"
        );
        refused += 1;
    }
    assert_eq!(refused, 24);

    for (method, geometry, multiplicity, cubes) in [
        ("RHF", FLUORIDE, 1, &["homo", "lumo", "mo:6"][..]),
        ("UHF", RADICAL, 2, &["alpha-homo", "beta-lumo", "beta:6"]),
        ("HF", RADICAL, 2, &["alpha-lumo", "beta-homo"]),
        ("ROHF", RADICAL, 2, &["mo:6", "alpha-homo", "beta-lumo"]),
        ("UHF", FLUORIDE, 1, &["alpha-homo", "beta-homo"]),
    ] {
        let spec = job(method, geometry, multiplicity, cubes);
        let planned = qemicore_workflow::plan(&spec, u64::MAX).expect("plan");
        let (result, files, _) = run(&spec);
        assert_ne!(result.status, Status::Fail, "{method}: {:?}", result.error);
        assert_eq!(files.len(), cubes.len());
        assert_eq!(planned.run_id, result.run.id, "{method}");
        assert_eq!(planned.spec.task.cubes, cubes, "{method}");
    }
}

/// The largest difference between two cubes, over the better of the two
/// relative signs, as a fraction of the first one's peak amplitude.
fn apart(a: &[f64], b: &[f64]) -> f64 {
    let gap = |sign: f64| {
        a.iter()
            .zip(b)
            .fold(0_f64, |m, (x, y)| m.max((x - sign * y).abs()))
    };
    let peak = a.iter().fold(0_f64, |m, v| m.max(v.abs()));
    gap(1.).min(gap(-1.)) / peak
}

/// A hydroxyl radical at ROHF/6-31G under one canonicalization: its energy,
/// the `density`, `spin-density` and `mo:1..11` cubes, and the files' rounding.
///
/// Within the convention the occupied orbitals must already rebuild both
/// density cubes — `2·Σ(mo:1..4)² + (mo:5)²` and `(mo:5)²` — and every orbital
/// file must carry the line that warns of the convention.
fn hydroxyl_under(convention: Convention, settings: ScfSettings) -> (f64, Vec<Vec<f64>>, f64) {
    let mol = open_shell(HYDROXYL, 2);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    assert_eq!(basis.n_functions(), 11);
    let grid = CubeGrid::around(&mol, 0.4, DEFAULT_PADDING).expect("grid");
    let state = rohf::run_with(
        &Ctx::new(),
        &mol,
        &basis,
        &MdEngine::new(),
        settings,
        convention,
    )
    .expect("rohf");
    assert_eq!((state.occupation.alpha, state.occupation.beta), (5, 4));
    let total = state.density_alpha.axpy(1., &state.density_beta).unwrap();
    let difference = state.density_alpha.axpy(-1., &state.density_beta).unwrap();
    let mut fields = vec![Field::Density, Field::SpinDensity];
    fields.extend((1..=11).map(Field::Orbital));
    let files = render_with_orbitals(
        &Ctx::new(),
        &mol,
        &basis,
        &total,
        Some(SpinDensity::Difference(&difference)),
        Some(OrbitalSource::RestrictedOpen {
            coefficients: &state.coefficients,
            energies: &state.orbital_energies,
            alpha: state.occupation.alpha,
            beta: state.occupation.beta,
        }),
        &fields,
        &grid,
    )
    .expect("cubes");
    let u = rounding(&files[0].contents);
    for file in &files[2..] {
        assert!(
            file.contents.lines().nth(1).unwrap().ends_with(
                "and the mixing within its occupation block depend on the ROHF canonicalization"
            ),
            "{}",
            file.name
        );
    }
    let cubes: Vec<Vec<f64>> = files.iter().map(|f| parse(&f.contents).values).collect();
    let orbitals: Vec<&[f64]> = cubes[2..7].iter().map(Vec::as_slice).collect();
    let twice: Vec<&[f64]> = orbitals.iter().chain(&orbitals[..4]).copied().collect();
    let total_error = identity(u, &twice, &[], &cubes[0]);
    let spin_error = identity(u, &orbitals[4..], &[], &cubes[1]);
    assert!(
        total_error <= 1. && spin_error <= 1.,
        "{convention:?}: {total_error:.3}, {spin_error:.3}"
    );
    (state.energy_total, cubes, u)
}

/// **An ROHF orbital follows the canonicalization; the reference does not.**
///
/// Only the three occupation subspaces of an ROHF state are fixed. The
/// Roothaan and Davidson conventions put the same averaged operator in the
/// doubly occupied block of the effective Fock matrix and different ones in
/// the open and the virtual block (the average against `F_α`), so the
/// canonical orbitals inside an open or virtual block of more than one are
/// rotated among themselves from one convention to the other. A hydroxyl
/// radical in 6-31G has four doubly occupied orbitals, one singly occupied
/// and six virtual:
///
/// * the energy, the `density` cube and the `spin-density` cube — both from
///   the density matrices — agree between the two conventions;
/// * in each convention `2·Σ(mo:1..4)² + (mo:5)²` rebuilds the density and
///   `(mo:5)²` the spin density;
/// * the doubly occupied orbitals, whose block is the same operator under
///   both, and the one singly occupied orbital, alone in its block, agree up
///   to the sign no orbital has;
/// * and a virtual orbital does not: the same `mo:<n>` is a visibly
///   different function. This is what the file's second line warns of, and a
///   test in a minimal basis, with one virtual orbital, cannot see it.
///
/// Until 2026-11-30 `Convention::Davidson` put `F_β` in the doubly occupied
/// block, and this test saw the rotation there, in STO-3G.
///
/// Printing bounds each comparison. Two printed values of one number differ
/// by at most `2u` of it. Two converged states differ further by what the SCF
/// left unconverged: its residual is under the `1e-11` asked for, an orbital
/// moves by that over an orbital-energy gap, and a thousandfold allowance for
/// the gap is still three orders below the printing.
#[test]
fn rohf_orbitals_within_a_block_follow_the_convention_and_the_densities_do_not() {
    let settings = ScfSettings {
        convergence: 1e-11,
        max_iterations: 512,
        ..ScfSettings::default()
    };
    let drawn = [Convention::Roothaan, Convention::Davidson]
        .map(|convention| hydroxyl_under(convention, settings));
    let u = drawn[0].2;
    let (roothaan, davidson) = (&drawn[0], &drawn[1]);
    let unconverged = (roothaan.0 - davidson.0).abs();
    assert!(
        unconverged < 1e-9,
        "one ROHF energy under both conventions: {unconverged:e}"
    );
    // What two printings of one field may differ by, as a fraction of its
    // largest value: `2u` from rounding, and the unconverged remainder.
    let slack = 2. * u / (1. - u) + 1e3 * settings.convergence;
    let density = apart(&roothaan.1[0], &davidson.1[0]);
    let spin = apart(&roothaan.1[1], &davidson.1[1]);
    assert!(
        density <= slack && spin <= slack,
        "the densities do not depend on the convention: {density:e}, {spin:e} against {slack:e}"
    );
    // Columns 2..6 of the list are the four doubly occupied orbitals, column
    // 6 the singly occupied one and columns 7..13 the six virtual ones.
    let closed = (2..6)
        .map(|index| apart(&roothaan.1[index], &davidson.1[index]))
        .fold(0_f64, f64::max);
    let open = apart(&roothaan.1[6], &davidson.1[6]);
    assert!(
        closed <= slack && open <= slack,
        "the doubly occupied block is one operator under both conventions, and an orbital \
         alone in its block is fixed up to sign: {closed:e}, {open:e} against {slack:e}"
    );
    let virtual_: Vec<f64> = (7..13)
        .map(|index| apart(&roothaan.1[index], &davidson.1[index]))
        .collect();
    let rotated = virtual_.iter().fold(0_f64, |m, v| m.max(*v));
    assert!(
        rotated > 1e3 * slack && rotated > 0.01,
        "a virtual orbital must differ between the conventions by far more than printing \
         allows for this to test anything: {virtual_:?} against {slack:e}"
    );
    eprintln!(
        "OH ROHF/6-31G, roothaan against davidson: energies {unconverged:.1e} apart; density \
         {density:.1e} and spin density {spin:.1e} of peak (allowed {slack:.1e}); doubly \
         occupied mo:1..4 differ by {closed:.1e} of peak, the singly occupied orbital by \
         {open:.1e} and the virtual mo:6..11 by {virtual_:.3?}"
    );
}

/// **The spelling is the identity, and the bytes do not depend on the workers.**
#[test]
fn spin_labelled_fields_are_canonical_identity_and_thread_independent() {
    let hydroxyl = "O 0 0 0\nH 0 0 0.97";
    let written = job(
        "UHF",
        hydroxyl,
        2,
        &[" ALPHA-HOMO ", "Beta:4", "beta-LUMO", "alpha:1"],
    );
    let canonical = qemicore_workflow::settings::canonical_spec(&written).expect("canonical");
    assert_eq!(
        canonical.task.cubes,
        ["alpha-homo", "beta:4", "beta-lumo", "alpha:1"]
    );
    let lowered = job(
        "UHF",
        hydroxyl,
        2,
        &["alpha-homo", "beta:4", "beta-lumo", "alpha:1"],
    );
    assert_eq!(
        qemicore_workflow::settings::canonical_spec(&lowered)
            .unwrap()
            .content_hash()
            .unwrap(),
        canonical.content_hash().unwrap(),
        "two spellings of one request are one job"
    );
    // Each field is part of the identity, and so is its spin.
    let mut hashes = vec![canonical.content_hash().unwrap()];
    for cubes in [
        &["alpha-homo", "beta:4", "beta-lumo"][..],
        &["beta-homo", "beta:4", "beta-lumo", "alpha:1"],
        &["alpha-homo", "alpha:4", "beta-lumo", "alpha:1"],
        &["alpha-homo", "beta:4", "alpha-lumo", "alpha:1"],
    ] {
        let hash = qemicore_workflow::settings::canonical_spec(&job("UHF", hydroxyl, 2, cubes))
            .unwrap()
            .content_hash()
            .unwrap();
        assert!(!hashes.contains(&hash), "{cubes:?}");
        hashes.push(hash);
    }
    // The same field twice is refused under any spelling of it.
    for repeated in [
        &["alpha-homo", "ALPHA-HOMO"][..],
        &["beta:4", " Beta:4"],
        &["beta-lumo", "density", "beta-lumo"],
    ] {
        let refused =
            qemicore_workflow::settings::canonical_spec(&job("UHF", hydroxyl, 2, repeated))
                .expect_err("twice");
        assert!(refused.to_string().contains("twice"), "{refused}");
    }

    for (method, geometry, multiplicity, cubes) in [
        (
            "UHF",
            hydroxyl,
            2,
            &["spin-density", "alpha-homo", "beta:4", "beta-lumo"][..],
        ),
        (
            "ROHF",
            METHYLENE,
            3,
            &["spin-density", "alpha-homo", "mo:4", "beta-lumo"],
        ),
    ] {
        let spec = job(method, geometry, multiplicity, cubes);
        let mut expected: Option<(String, Vec<qemicore_workflow::cubes::CubeFile>)> = None;
        for threads in [1, 2, 8] {
            let (result, exports) = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| qemicore_workflow::execute_with_exports(&Ctx::new(), &spec))
                .expect("run");
            assert_ne!(result.status, Status::Fail, "{:?}", result.error);
            assert_eq!(exports.cubes.len(), cubes.len());
            let payload = (result.run.id.clone(), exports.cubes);
            if let Some(old) = expected.replace(payload.clone()) {
                assert_eq!(old, payload, "{method} at {threads} workers");
            }
        }
    }
}

/// The command line writes the spin-labelled files, with nothing on `PATH`.
#[test]
fn open_shell_orbital_cubes_reach_the_command_line_without_external_programs() {
    let Some(bin) = binary() else { return };
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "qemicore-spin-orbital-cube-{}-{nonce}",
        std::process::id()
    ));
    std::fs::create_dir(&dir).unwrap();
    for (method, geometry, multiplicity, cubes, names) in [
        (
            "UHF",
            "O 0 0 0\nH 0 0 0.97",
            2,
            &["alpha-homo", "beta:4", "beta-lumo"][..],
            ["alpha-homo.cube", "beta-4.cube", "beta-lumo.cube"],
        ),
        (
            "ROHF",
            METHYLENE,
            3,
            &["alpha-homo", "mo:4", "beta-lumo"],
            ["alpha-homo.cube", "mo-4.cube", "beta-lumo.cube"],
        ),
    ] {
        let spec = job(method, geometry, multiplicity, cubes);
        let request = dir.join(format!("{method}.toml"));
        std::fs::write(&request, spec.to_toml().unwrap()).unwrap();
        let (result, expected) =
            qemicore_workflow::execute_with_exports(&Ctx::new(), &spec).unwrap();
        assert_ne!(result.status, Status::Fail, "{:?}", result.error);
        let out = dir.join(method);
        let output = Command::new(&bin)
            .env_clear()
            .env("PATH", "")
            .args(["run", "--request"])
            .arg(&request)
            .arg("--output")
            .arg(dir.join(format!("{method}.json")))
            .arg("--cube-dir")
            .arg(&out)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        for (name, file) in names.iter().zip(&expected.cubes) {
            assert_eq!(file.name, *name);
            assert_eq!(
                std::fs::read_to_string(out.join(name)).unwrap(),
                file.contents
            );
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

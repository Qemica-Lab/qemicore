//! Active-space diagnostics against the exact truncation error.
//!
//! A resource job that chooses an active space puts one `active_space` term in
//! its quantum budget, from one of three diagnostics: the default
//! canonical-window outside-MP2 heuristic, the opt-in selected-frame SC-NEVPT2
//! heuristic, or the opt-in enclosed finite-model bound. What that term stands
//! for is exactly computable wherever the full frame can be diagonalised: the
//! distance from the lowest energy inside the space to the lowest energy of
//! the whole frame, `Δ = E_CAS − E_FCI`, in the same orbitals, the same basis
//! and the same particle sector. This is the test that puts the two side by
//! side, and like `budget_coverage.rs` it is written to *measure* before it
//! asserts: every row is printed, the covered counts are pinned to what was
//! measured, and a term that claims no rate is not held to one.
//!
//! What is asserted rather than recorded:
//!
//! * the job and the reference describe one space — the job's core energy and
//!   one-norm, and for the correlated diagnostic its CAS reference energy, are
//!   those of the space rebuilt here. This says the two sides mean the same
//!   orbitals; it is not a second opinion on the projection, which both sides
//!   take from `active::hamiltonian` on the legacy route (only the enclosed
//!   jobs' Hermitian construction is another routine);
//! * the full-frame energy is found twice: in the canonical orbitals and in a
//!   fixed rotation of them that mixes every orbital with every other, a
//!   different matrix with the same spectrum. Above twelve qubits — the H₂O
//!   and BeH₂ frames, six of the sixteen rows — that is the only second
//!   determination there is, and both come from the determinant solver;
//! * `Δ ≥ 0`, because the determinants of a CAS are a subset of the frame's
//!   and its matrix a principal submatrix;
//! * `Δ` is no larger in a window than in any window it contains;
//! * the enclosed term, which is labelled a bound, covers `Δ` on every row;
//! * a job's whole resource block is the same bytes at one and two workers.
//!
//! What the numbers said at first (2026-10-11, sixteen spaces over six
//! closed-shell systems within seven orbitals, forty-eight jobs):
//!
//! * the default outside-MP2 heuristic covered one canonical window of
//!   fifteen — BeH₂ (4, 6), by three percent — and on the other fourteen
//!   reached between 57.9% and 76.2% of `Δ`. It "covered" the one
//!   natural-orbital space sevenfold, which says nothing for it: the term is
//!   the canonical window's, whose own `Δ` is ten times that space's;
//! * the opt-in SC-NEVPT2 heuristic covered none of the sixteen, reaching
//!   between 48.8% and 91.1% of `Δ`;
//! * the enclosed bound covered all sixteen, at between 7.6 and 388 times
//!   `Δ` — a bound, and a loose one. Loose enough that holding it here says
//!   little about the enclosure's arithmetic: one wrong by a factor of two
//!   would still have covered every row.
//!
//! The extremes of those ranges are pinned beside the counts, so a diagnostic
//! that halves or doubles without crossing `Δ` on any row is still noticed.
//!
//! So both heuristics are the right order of magnitude and both fall short in
//! the same direction. Why is not something this test establishes. Neither is
//! to be read as an interval that contains the truth, and the budget does not
//! call either one that.

use qemicore::basis::BasisSet;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, ResourceInfo, Status};
use qemicore::corr::active::{self, ActiveHamiltonian, ActiveSpace};
use qemicore::corr::casci::{self, Sector};
use qemicore::ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore::mol::io;
use qemicore::scf::{ScfSettings, rhf};
use qemicore::tensor::dense::Matrix;
use qemicore::workflow;
use qemicore_ops::fock::ground_state_in_sector;
use qemicore_ops::jordan_wigner;

/// What the reference's own arithmetic is trusted to, in Hartree: two dense
/// eigensolves and two integral transforms. Every comparison of a job's term
/// with `Δ` allows this much and no more.
const REFERENCE_TOLERANCE: f64 = 1e-10;

/// How closely the job's space must reproduce the rebuilt one, in Hartree.
/// Both come from the same converged orbitals, so this is rounding in two
/// transforms, not a convergence allowance.
const SAME_SPACE: f64 = 1e-8;

/// An active space of a member: its size and the rule that picks its orbitals.
#[derive(Clone, Copy)]
struct Choice {
    electrons: usize,
    orbitals: usize,
    selection: &'static str,
}

const fn window(electrons: usize, orbitals: usize) -> Choice {
    Choice {
        electrons,
        orbitals,
        selection: "window",
    }
}

const fn natural(electrons: usize, orbitals: usize) -> Choice {
    Choice {
        electrons,
        orbitals,
        selection: "natural",
    }
}

/// A neutral closed-shell molecule (xyz, Å) in a basis whose full frame is
/// within the dense determinant ceiling, and the spaces measured on it.
///
/// No space may cut a degenerate shell: which rotation of a degenerate pair
/// the eigensolver returns is not a property of the molecule, so a window
/// holding one of the two is not a space anyone could mean. The linear
/// molecules lie on z and their windows take whole π pairs; [`rebuild`]
/// checks the edges rather than trusting this comment.
struct Member {
    name: &'static str,
    basis: &'static str,
    geom: &'static str,
    choices: &'static [Choice],
}

const MEMBERS: &[Member] = &[
    Member {
        name: "H2",
        basis: "6-31G",
        geom: "2\nH2\nH 0 0 0\nH 0 0 0.74\n",
        choices: &[window(2, 2), window(2, 3)],
    },
    Member {
        name: "H4",
        basis: "STO-3G",
        geom: "4\nH4 chain\nH 0 0 0\nH 0 0 0.9\nH 0 0 1.8\nH 0 0 2.7\n",
        choices: &[window(2, 2), window(4, 3), window(2, 3)],
    },
    Member {
        name: "LiH",
        basis: "STO-3G",
        geom: "2\nLiH\nLi 0 0 0\nH 0 0 1.6\n",
        // σ, σ*; then the 2p π pair entire; (4, 3) takes the 1s core instead.
        choices: &[window(2, 2), window(2, 4), window(4, 3)],
    },
    Member {
        name: "HF",
        basis: "STO-3G",
        geom: "2\nHF\nF 0 0 0\nH 0 0 0.917\n",
        // The HOMO is the 1π pair, so the smallest honest window is both of
        // them and σ*: (2, 2) would hold one π orbital and not the other.
        choices: &[window(4, 3), window(6, 4)],
    },
    Member {
        name: "H2O",
        basis: "STO-3G",
        geom: "3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n",
        choices: &[window(2, 2), window(4, 4), window(6, 5), natural(4, 4)],
    },
    Member {
        name: "BeH2",
        basis: "STO-3G",
        geom: "3\nBeH2\nH 0 0 -1.33\nBe 0 0 0\nH 0 0 1.33\n",
        // The LUMO is the empty 2p π pair: both bonds and the pair, then the
        // whole valence space.
        choices: &[window(4, 4), window(4, 6)],
    },
];

/// The three reachable diagnostics on `task.active_space.diagnostic`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Diagnostic {
    /// The default: no `diagnostic` field at all.
    Mp2,
    Nevpt2,
    /// The enclosure requires an exactly symmetric active operator and does
    /// not repair one, which the legacy projection is not in general (the
    /// refusal is held in the workflow's `hermitian_active` tests), so on the
    /// ordinary HF/RHF route these jobs ask for the explicit Hermitian
    /// construction that route offers.
    Enclosed,
}

impl Diagnostic {
    const ALL: [Self; 3] = [Self::Mp2, Self::Nevpt2, Self::Enclosed];

    fn tag(self) -> &'static str {
        match self {
            Self::Mp2 => "mp2",
            Self::Nevpt2 => "nevpt2",
            Self::Enclosed => "enclosed",
        }
    }

    fn request(self) -> &'static str {
        match self {
            Self::Mp2 => "",
            Self::Nevpt2 => r#","diagnostic":"nevpt2""#,
            Self::Enclosed => r#","diagnostic":"enclosed","construction":"enclosed-hermitian""#,
        }
    }

    /// What the term must call itself.
    fn confidence(self) -> ConfidenceBasis {
        match self {
            Self::Mp2 | Self::Nevpt2 => ConfidenceBasis::Heuristic,
            Self::Enclosed => ConfidenceBasis::Bound,
        }
    }
}

/// The public resource job for one space and one diagnostic.
fn job(member: &Member, choice: Choice, diagnostic: Diagnostic) -> CalcResult {
    let json = format!(
        r#"{{"mol":{{"charge":0,"mult":1,"geom":{geom}}},
             "task":{{"prop":"resource","active_space":{{"electrons":{electrons},
                 "orbitals":{orbitals},"selection":"{selection}"{diagnostic}}}}},
             "method":{{"method":"RHF","basis":"{basis}"}},
             "engine":{{"stability":{{"mode":"off"}}}}}}"#,
        geom = serde_json::to_string(member.geom).expect("geometry"),
        electrons = choice.electrons,
        orbitals = choice.orbitals,
        selection = choice.selection,
        diagnostic = diagnostic.request(),
        basis = member.basis,
    );
    let spec = JobSpec::from_json(&json).expect("job document");
    let result = workflow::execute(&Ctx::new(), &spec).expect("execute");
    assert_eq!(
        result.status,
        Status::Ok,
        "{} {} ({}, {}) {} {}: {:?}",
        member.name,
        member.basis,
        choice.electrons,
        choice.orbitals,
        choice.selection,
        diagnostic.tag(),
        result.error
    );
    result
}

/// Every job of a member, in `choices × Diagnostic::ALL` order, on a pool of
/// `workers` threads.
fn jobs(member: &Member, workers: usize) -> Vec<CalcResult> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .expect("pool");
    pool.install(|| {
        member
            .choices
            .iter()
            .flat_map(|&choice| Diagnostic::ALL.map(|d| job(member, choice, d)))
            .collect()
    })
}

/// The reference side of a member: its integrals, its converged orbitals and
/// the lowest electronic energy of the whole frame in the molecule's sector.
struct Frame {
    ctx: Ctx,
    h_core: Matrix<f64>,
    eri: Vec<f64>,
    scf: rhf::RhfResult,
    e_fci: f64,
    fci_dimension: usize,
}

/// The lowest eigenvalue of a second-quantized Hamiltonian in the closed-shell
/// sector of `electrons`, by the determinant solver — and, where the Jordan–
/// Wigner matrix is small enough to build, by that different route in a
/// different crate too, the two held to each other.
fn lowest(ctx: &Ctx, h: &ActiveHamiltonian, electrons: usize, what: &str) -> (f64, usize) {
    let sector = Sector {
        alpha: electrons / 2,
        beta: electrons / 2,
    };
    let reference = casci::run(ctx, h, sector).expect("determinant solve");
    assert!(
        reference.residual_norm < REFERENCE_TOLERANCE && reference.norm_error < 1e-12,
        "{what}: the reference eigenpair is not converged: residual {:.3e}, norm error {:.3e}",
        reference.residual_norm,
        reference.norm_error
    );
    if 2 * h.one_body.rows() <= CROSS_CHECKED_QUBITS {
        let mapped = jordan_wigner::hamiltonian(&h.one_body, &h.two_body).expect("jw");
        let (e0, _) = ground_state_in_sector(ctx, &mapped, electrons, 0).expect("ground state");
        assert!(
            (e0 - reference.active_energy).abs() < REFERENCE_TOLERANCE,
            "{what}: the determinant solver gives {:.12} and the mapped matrix {e0:.12}",
            reference.active_energy
        );
    }
    (reference.energy, reference.determinants.len())
}

/// Hamiltonians up to this many qubits are diagonalised twice: the dense
/// matrix ceiling of the operator crate, six spatial orbitals.
const CROSS_CHECKED_QUBITS: usize = 12;

/// The same frame in other orbitals: each adjacent pair of columns turned in
/// order through a fixed angle, so that the last column carries a share of
/// every canonical orbital and occupied is mixed with virtual throughout. The
/// product is orthogonal, so the full-frame spectrum is unchanged; the
/// integrals, the determinants' matrix elements and their signs are not.
fn rotated(coefficients: &Matrix<f64>) -> Matrix<f64> {
    let mut turned = coefficients.clone();
    for k in 1..turned.cols() {
        let (sin, cos) = (0.35 + 0.11 * k as f64).sin_cos();
        for mu in 0..turned.rows() {
            let (a, b) = (turned.get(mu, k - 1), turned.get(mu, k));
            turned.set(mu, k - 1, cos * a - sin * b);
            turned.set(mu, k, sin * a + cos * b);
        }
    }
    turned
}

/// The rotated frame's one-body matrix must differ from the canonical one by
/// at least this much somewhere, in Hartree, or the second determination of
/// the full-frame energy is the first one again.
const A_DIFFERENT_MATRIX: f64 = 1e-2;

fn frame(member: &Member) -> Frame {
    let ctx = Ctx::new();
    let mol = io::parse(member.geom, io::Format::Xyz, 0, 1).expect("molecule");
    let basis = BasisSet::build(member.basis, &mol).expect("basis");
    let engine = MdEngine::new();
    let eri = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .expect("eri");
    let one = |operator| {
        engine
            .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let h_core = one(OneElectronOperator::Kinetic)
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
        .expect("h");
    let scf = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).expect("rhf");
    let nmo = scf.coefficients.cols();
    let everything = ActiveSpace {
        core: Vec::new(),
        active: (0..nmo).collect(),
        electrons: 2 * scf.n_occupied,
    };
    let full =
        active::hamiltonian(&ctx, &h_core, &eri, &scf.coefficients, &everything).expect("full");
    let (e_fci, fci_dimension) = lowest(&ctx, &full, everything.electrons, member.name);
    // Full CI does not depend on the orbitals it is written in. Above the
    // operator crate's ceiling this is the only second determination a frame
    // gets, and it is a narrower one than the mapped matrix: it would catch a
    // matrix element misplaced or missigned at this size, not a mistake that
    // rotates with the orbitals — for those the same builder is held to the
    // mapped matrix on every Hamiltonian of six orbitals or fewer.
    let turned = active::hamiltonian(
        &ctx,
        &h_core,
        &eri,
        &rotated(&scf.coefficients),
        &everything,
    )
    .expect("rotated frame");
    let moved = turned
        .one_body
        .axpy(-1.0, &full.one_body)
        .expect("one frame")
        .max_abs();
    assert!(
        moved > A_DIFFERENT_MATRIX,
        "{}: the rotated frame's one-body matrix is within {moved:.3e} of the canonical one",
        member.name
    );
    let (e_turned, turned_dimension) = lowest(
        &ctx,
        &turned,
        everything.electrons,
        &format!("{} rotated", member.name),
    );
    eprintln!(
        "{:<5} {:<7} full CI {e_fci:.12} over {fci_dimension} determinants; rotated frame \
         differs by {:.3e}",
        member.name,
        member.basis,
        e_turned - e_fci
    );
    assert_eq!(turned_dimension, fci_dimension, "{}", member.name);
    assert!(
        (e_turned - e_fci).abs() < REFERENCE_TOLERANCE,
        "{}: full CI is {e_fci:.12} in the canonical orbitals and {e_turned:.12} in rotated ones",
        member.name
    );
    Frame {
        ctx,
        h_core,
        eri,
        scf,
        e_fci,
        fci_dimension,
    }
}

/// A space rebuilt through the public correlation API, and what is exact
/// about it.
struct Rebuilt {
    space: ActiveSpace,
    core_energy: f64,
    /// `2 Σ|h′_pq| + 2 Σ|(pq|rs)|` over the space, summed here.
    lambda: f64,
    /// Lowest electronic energy inside the space, core included.
    e_cas: f64,
    cas_dimension: usize,
}

/// Two levels that the cohort treats as distinct must be this far apart: far
/// above rounding, far below any real splitting in these molecules.
const DISTINCT_LEVELS: f64 = 1e-6;

fn rebuild(frame: &Frame, member: &Member, choice: Choice) -> Rebuilt {
    let label = format!(
        "{} {} ({}, {}) {}",
        member.name, member.basis, choice.electrons, choice.orbitals, choice.selection
    );
    let scf = &frame.scf;
    let nmo = scf.coefficients.cols();
    // The levels whose ordering decided the space: orbital energies for a
    // window, natural occupations for a natural selection. Within a block
    // both are sorted, so an edge is degenerate exactly when the neighbour
    // across it has the same level.
    let (coefficients, space, levels) = match choice.selection {
        "window" => (
            scf.coefficients.clone(),
            active::window(scf.n_occupied, nmo, choice.electrons, choice.orbitals).expect("window"),
            scf.orbital_energies.clone(),
        ),
        "natural" => {
            let orbitals = active::natural_orbitals(
                &frame.ctx,
                &frame.eri,
                &scf.coefficients,
                &scf.orbital_energies,
                scf.n_occupied,
            )
            .expect("naturals");
            let space =
                active::by_occupation(&orbitals, choice.electrons, choice.orbitals).expect("space");
            (orbitals.coefficients, space, orbitals.occupations)
        }
        other => panic!("{label}: no reference for a {other:?} selection"),
    };
    let (first, last) = (space.active[0], space.active[space.active.len() - 1]);
    for (inside, outside) in [(first, first.checked_sub(1)), (last, Some(last + 1))] {
        let Some(outside) = outside.filter(|&k| k < nmo) else {
            continue;
        };
        // The occupied–virtual boundary is a gap, never an edge of a shell.
        if (inside < scf.n_occupied) != (outside < scf.n_occupied) {
            continue;
        }
        assert!(
            (levels[inside] - levels[outside]).abs() > DISTINCT_LEVELS,
            "{label}: orbitals {inside} and {outside} are degenerate ({:.9} and {:.9}), so the \
             space cuts a shell and is not a member of this cohort",
            levels[inside],
            levels[outside]
        );
    }
    let projected =
        active::hamiltonian(&frame.ctx, &frame.h_core, &frame.eri, &coefficients, &space)
            .expect("projected");
    let mut lambda = 0.0;
    for value in projected
        .one_body
        .as_slice()
        .iter()
        .chain(&projected.two_body)
    {
        lambda += 2.0 * value.abs();
    }
    let (e_cas, cas_dimension) = lowest(&frame.ctx, &projected, space.electrons, &label);
    Rebuilt {
        space,
        core_energy: projected.core_energy,
        lambda,
        e_cas,
        cas_dimension,
    }
}

/// **The job's space is the rebuilt space.** Without this the table would
/// compare a term for one space with the truncation error of another and
/// call the result a coverage.
fn authenticate(resource: &ResourceInfo, rebuilt: &Rebuilt, frame: &Frame, label: &str) {
    let space = resource.active_space.as_ref().expect("space on the result");
    assert_eq!(
        (space.electrons, space.orbitals, space.core_orbitals),
        (
            rebuilt.space.electrons,
            rebuilt.space.orbitals(),
            rebuilt.space.core.len()
        ),
        "{label}: the job's partition"
    );
    assert!(
        (space.core_energy - rebuilt.core_energy).abs() < SAME_SPACE,
        "{label}: the job's core energy is {:.10} and the rebuilt space's {:.10}",
        space.core_energy,
        rebuilt.core_energy
    );
    assert!(
        (resource.lambda - rebuilt.lambda).abs() < SAME_SPACE,
        "{label}: the job's one-norm is {:.10} and the rebuilt space's {:.10}",
        resource.lambda,
        rebuilt.lambda
    );
    if let Some(correction) = &space.correction {
        assert_eq!(
            (&correction.core, &correction.active),
            (&rebuilt.space.core, &rebuilt.space.active),
            "{label}: the correction's orbitals"
        );
        assert!(
            (correction.reference_energy_ha - rebuilt.e_cas).abs() < SAME_SPACE,
            "{label}: the correction's CAS reference is {:.10} and the rebuilt space's {:.10}",
            correction.reference_energy_ha,
            rebuilt.e_cas
        );
    }
    if let Some(bound) = &space.bound {
        assert_eq!(
            (&bound.core, &bound.active),
            (&rebuilt.space.core, &rebuilt.space.active),
            "{label}: the bound's orbitals"
        );
        assert_eq!(
            (
                bound.full_dimension,
                bound.selected_dimension,
                bound.alpha_electrons,
                bound.beta_electrons
            ),
            (
                frame.fci_dimension,
                rebuilt.cas_dimension,
                frame.scf.n_occupied,
                frame.scf.n_occupied
            ),
            "{label}: the bound's sector"
        );
    }
}

/// Covered and total rows of one diagnostic, canonical windows apart from
/// rotated selections: the default proxy is computed for the canonical window
/// of the same size whichever orbitals the space uses, so on a rotated space
/// it is not describing the thing it is compared with.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct Count {
    window: (usize, usize),
    rotated: (usize, usize),
}

/// The smallest and largest `term / Δ` a diagnostic reached over some rows.
#[derive(Clone, Copy, Debug)]
struct Reach {
    low: f64,
    high: f64,
}

impl Default for Reach {
    fn default() -> Self {
        Self {
            low: f64::INFINITY,
            high: f64::NEG_INFINITY,
        }
    }
}

impl Reach {
    fn take(&mut self, ratio: f64) {
        self.low = self.low.min(ratio);
        self.high = self.high.max(ratio);
    }

    /// Whether both ends are within [`RECORDED_REACH`] of a recorded pair.
    fn is_recorded(self, (low, high): (f64, f64)) -> bool {
        (self.low - low).abs() <= RECORDED_REACH * low
            && (self.high - high).abs() <= RECORDED_REACH * high
    }
}

/// How far, relatively, an end of a [`Reach`] may sit from its record. The
/// records are written to four figures and the arithmetic is deterministic,
/// so this is room for a platform's rounding and nothing else: a diagnostic
/// that moves by a percent has changed.
const RECORDED_REACH: f64 = 1e-2;

/// What one diagnostic did over the table.
#[derive(Clone, Copy, Default, Debug)]
struct Measured {
    count: Count,
    window: Reach,
    rotated: Reach,
}

#[derive(Default)]
struct Tally {
    mp2: Measured,
    nevpt2: Measured,
    enclosed: Measured,
}

/// Print the table for `members` and count, per diagnostic, the terms that
/// cover the exact truncation error; assert along the way everything the
/// module comment lists as asserted.
#[allow(
    clippy::too_many_lines,
    reason = "one table: the reference, the jobs and the checks on each row read together"
)]
fn coverage(members: &[Member]) -> Tally {
    let mut tally = Tally::default();
    // A heuristic that states a rate is measured against it at the end.
    let mut claimed: [Option<f64>; 3] = [None; 3];
    eprintln!(
        "{:<5} {:<7} {:<7} {:<8} {:<9} {:>12} {:>12} {:>9} {:<5} covered",
        "sys", "basis", "space", "choice", "term", "Δ = CAS−FCI", "−", "−/Δ", "basis"
    );
    for member in members {
        let frame = frame(member);
        let single = jobs(member, 1);
        let double = jobs(member, 2);
        let mut windows: Vec<(Vec<usize>, String, f64)> = Vec::new();
        for (index, &choice) in member.choices.iter().enumerate() {
            let rebuilt = rebuild(&frame, member, choice);
            let delta = rebuilt.e_cas - frame.e_fci;
            let shape = format!("({},{})", choice.electrons, choice.orbitals);
            assert!(
                delta >= -REFERENCE_TOLERANCE,
                "{} {} {shape} {}: a CAS below full CI by {:.3e}",
                member.name,
                member.basis,
                choice.selection,
                -delta
            );
            // Nested windows: a space that contains another cannot do worse.
            // A window's core is everything below it, so containing the
            // active orbitals is containing the determinants.
            if choice.selection == "window" {
                let active = &rebuilt.space.active;
                for (other, other_shape, other_delta) in &windows {
                    let (inner, outer) = if other.iter().all(|k| active.contains(k)) {
                        ((other_shape, *other_delta), (&shape, delta))
                    } else if active.iter().all(|k| other.contains(k)) {
                        ((&shape, delta), (other_shape, *other_delta))
                    } else {
                        continue;
                    };
                    assert!(
                        outer.1 <= inner.1 + REFERENCE_TOLERANCE,
                        "{} {}: Δ rose from {:.3e} in {} to {:.3e} in {}, which contains it",
                        member.name,
                        member.basis,
                        inner.1,
                        inner.0,
                        outer.1,
                        outer.0
                    );
                }
                windows.push((active.clone(), shape.clone(), delta));
            }
            for (slot, diagnostic) in Diagnostic::ALL.into_iter().enumerate() {
                let label = format!(
                    "{} {} {shape} {} {}",
                    member.name,
                    member.basis,
                    choice.selection,
                    diagnostic.tag()
                );
                let at = index * Diagnostic::ALL.len() + slot;
                let resource = single[at].resource.as_ref().expect("resource block");
                assert_eq!(
                    serde_json::to_vec(resource).expect("json"),
                    serde_json::to_vec(&double[at].resource).expect("json"),
                    "{label}: the resource block differs between one and two workers"
                );
                authenticate(resource, &rebuilt, &frame, &label);
                let info = resource.active_space.as_ref().expect("space");
                assert_eq!(
                    (info.correction.is_some(), info.bound.is_some()),
                    (
                        diagnostic == Diagnostic::Nevpt2,
                        diagnostic == Diagnostic::Enclosed
                    ),
                    "{label}: the job ran a different diagnostic"
                );
                let terms: Vec<_> = resource
                    .budget
                    .as_ref()
                    .expect("budget")
                    .terms
                    .iter()
                    .filter(|t| t.kind == TermKind::ActiveSpace)
                    .collect();
                assert_eq!(terms.len(), 1, "{label}: exactly one active-space term");
                let term = terms[0];
                assert_eq!(term.basis, diagnostic.confidence(), "{label}");
                // The quantum answer is E_CAS and the truth lies Δ *below*
                // it, so the side that has to reach is `minus`.
                let is_covered = delta <= term.minus + REFERENCE_TOLERANCE;
                eprintln!(
                    "{:<5} {:<7} {:<7} {:<8} {:<9} {:>12.5e} {:>12.5e} {:>9.2e} {:<5} {}",
                    member.name,
                    member.basis,
                    shape,
                    choice.selection,
                    diagnostic.tag(),
                    delta,
                    term.minus,
                    term.minus / delta,
                    term.basis.tag(),
                    if is_covered { "yes" } else { "NO" }
                );
                if let Some(rate) = term.coverage {
                    assert!(
                        (0.0..=1.0).contains(&rate),
                        "{label}: a coverage of {rate} is not a rate"
                    );
                    let earlier = claimed[slot].replace(rate);
                    assert!(
                        earlier.is_none_or(|p| (p - rate).abs() < 1e-12),
                        "{label}: one diagnostic claims two rates, {earlier:?} and {rate}"
                    );
                }
                if diagnostic == Diagnostic::Enclosed {
                    // A bound is not counted, it is held: one row it fails to
                    // cover is a defect in the bound, not a statistic.
                    assert!(
                        is_covered,
                        "{label}: a term labelled Bound is {:.6e} and the exact truncation error \
                         is {delta:.6e}",
                        term.minus
                    );
                }
                let measured = match diagnostic {
                    Diagnostic::Mp2 => &mut tally.mp2,
                    Diagnostic::Nevpt2 => &mut tally.nevpt2,
                    Diagnostic::Enclosed => &mut tally.enclosed,
                };
                let (cell, reach) = if choice.selection == "window" {
                    (&mut measured.count.window, &mut measured.window)
                } else {
                    (&mut measured.count.rotated, &mut measured.rotated)
                };
                cell.1 += 1;
                if is_covered {
                    cell.0 += 1;
                }
                reach.take(term.minus / delta);
            }
        }
    }
    for (diagnostic, measured, rate) in [
        (Diagnostic::Mp2, tally.mp2, claimed[0]),
        (Diagnostic::Nevpt2, tally.nevpt2, claimed[1]),
        (Diagnostic::Enclosed, tally.enclosed, claimed[2]),
    ] {
        let count = measured.count;
        eprintln!(
            "{:<9} covered {} of {} windows at {:.4e} to {:.4e} of Δ, {} of {} rotated at \
             {:.4e} to {:.4e}",
            diagnostic.tag(),
            count.window.0,
            count.window.1,
            measured.window.low,
            measured.window.high,
            count.rotated.0,
            count.rotated.1,
            measured.rotated.low,
            measured.rotated.high
        );
        // A stated rate is held to within one sample, as the classical
        // budget's is; none of these terms states one today.
        if let Some(rate) = rate {
            let covered = count.window.0 + count.rotated.0;
            let total = count.window.1 + count.rotated.1;
            assert!(
                covered as f64 / total as f64 >= rate - 1.0 / total as f64,
                "{} claims {:.0}% coverage and reached {covered} of {total}",
                diagnostic.tag(),
                100.0 * rate
            );
        }
    }
    tally
}

/// **The coverage table**, and the pinned counts.
#[test]
fn the_active_space_term_against_the_exact_truncation_error() {
    let tally = coverage(MEMBERS);
    assert_eq!(
        tally.enclosed.count,
        Count {
            window: (WINDOWS, WINDOWS),
            rotated: (ROTATED, ROTATED),
        },
        "the enclosed bound is held on every row"
    );
    assert_eq!(
        tally.mp2.count,
        Count {
            window: (COVERED_MP2_WINDOWS, WINDOWS),
            rotated: (COVERED_MP2_ROTATED, ROTATED),
        },
        "the outside-MP2 heuristic's measured coverage moved"
    );
    assert_eq!(
        tally.nevpt2.count,
        Count {
            window: (COVERED_NEVPT2_WINDOWS, WINDOWS),
            rotated: (COVERED_NEVPT2_ROTATED, ROTATED),
        },
        "the SC-NEVPT2 heuristic's measured coverage moved"
    );
    for (what, measured, window, rotated) in [
        (
            "outside-MP2",
            tally.mp2,
            REACH_MP2_WINDOWS,
            REACH_MP2_ROTATED,
        ),
        (
            "SC-NEVPT2",
            tally.nevpt2,
            REACH_NEVPT2_WINDOWS,
            REACH_NEVPT2_ROTATED,
        ),
        (
            "enclosed",
            tally.enclosed,
            REACH_ENCLOSED_WINDOWS,
            REACH_ENCLOSED_ROTATED,
        ),
    ] {
        assert!(
            measured.window.is_recorded(window),
            "the {what} term's reach over canonical windows moved: {:.4e} to {:.4e} of Δ, \
             recorded as {:.4e} to {:.4e}",
            measured.window.low,
            measured.window.high,
            window.0,
            window.1
        );
        assert!(
            measured.rotated.is_recorded((rotated, rotated)),
            "the {what} term's reach on the natural-orbital row moved: {:.4e} of Δ, recorded as \
             {rotated:.4e}",
            measured.rotated.low
        );
    }
}

/// Canonical windows and rotated selections in [`MEMBERS`].
const WINDOWS: usize = 15;
const ROTATED: usize = 1;

/// How many of the default outside-MP2 terms covered the exact truncation
/// error at the last measurement. Not a target — a record: one window of
/// fifteen is what the heuristic did, and a change in either direction is a
/// change in an error model that should be read here before anywhere else.
const COVERED_MP2_WINDOWS: usize = 1;
/// The natural-orbital row. Covered, by the canonical window's term.
const COVERED_MP2_ROTATED: usize = 1;

/// The same for the opt-in SC-NEVPT2 terms: none. Not a target — a record.
const COVERED_NEVPT2_WINDOWS: usize = 0;
const COVERED_NEVPT2_ROTATED: usize = 0;

/// The smallest and largest `term / Δ` over the fifteen canonical windows at
/// the last measurement, and the one natural-orbital row's. Records like the
/// counts, not targets, and there for what the counts cannot see: a term that
/// halves, or a bound that loosens tenfold, without crossing `Δ` on any row.
/// Held to [`RECORDED_REACH`].
const REACH_MP2_WINDOWS: (f64, f64) = (0.5791, 1.032);
const REACH_MP2_ROTATED: f64 = 7.393;
const REACH_NEVPT2_WINDOWS: (f64, f64) = (0.4884, 0.9113);
const REACH_NEVPT2_ROTATED: f64 = 0.5953;
const REACH_ENCLOSED_WINDOWS: (f64, f64) = (7.587, 60.84);
const REACH_ENCLOSED_ROTATED: f64 = 387.8;

/// Ammonia: eight orbitals, a 3136-determinant frame, the largest the
/// enclosed bound admits. The windows are meant to keep the 1e and 2e pairs
/// whole, which [`rebuild`] checks.
///
/// Never run to completion in any profile, so nothing above is a statement
/// about it and nothing in it is known to pass: in a debug profile the
/// reference diagonalisation alone was still running after eleven
/// processor-minutes (2026-10-11), with a second one in rotated orbitals and
/// six enclosures to follow.
#[test]
#[ignore = "never run to completion: two 3136-determinant dense diagonalisations and six \
            enclosures; needs one release run before it is cited"]
fn ammonia_joins_the_table() {
    const AMMONIA: Member = Member {
        name: "NH3",
        basis: "STO-3G",
        geom: "4\nammonia\nN 0 0 0.1173\nH 0 0.9377 -0.2737\nH 0.8121 -0.4689 -0.2737\n\
               H -0.8121 -0.4689 -0.2737\n",
        choices: &[window(2, 2), window(6, 4), window(6, 6)],
    };
    let tally = coverage(&[AMMONIA]);
    assert_eq!(tally.enclosed.count.window, (3, 3));
}

//! Coverage of the composed *quantum* budget against exact diagonalisation.
//!
//! `budget_coverage.rs` asks whether `CalcResult.unc` covers the true error
//! of the number a job computed. This asks the same of the other budget —
//! `resource.budget`, the terms a job attaches to the ground-state energy
//! phase estimation *would* return for the Hamiltonian it constructed — on
//! systems small enough that every energy in the chain is an eigenvalue of a
//! matrix that fits in memory:
//!
//! * `E_FCI`, the lowest eigenvalue of the full Hamiltonian in the basis;
//! * `E_active`, the lowest eigenvalue of the exact Hamiltonian projected on
//!   the job's active space (the same thing, in the full space);
//! * `E_truncated`, the lowest eigenvalue of the rank-truncated operator the
//!   resource-level factorization term is defined on: the exact one-body
//!   part `h` and core constant, with the two-electron integrals replaced by
//!   their rank-truncated reconstruction;
//! * `E_sf`, the lowest eigenvalue of the operator the job's
//!   single-factorization block encoding is costed for, which is not the
//!   operator above (see the next section).
//!
//! Two of the three terms in the resource-level budget are labelled `Bound`,
//! and one of those is not a specification: the factorization term says the
//! truncation moves every eigenvalue by at most the one-norm of the integral
//! difference. That is asserted here on real molecules, member by member:
//! `|E_truncated − E_active|` is within the term. The single-factorization
//! encoding's own budget carries one more `Bound`, its one-body shift, and
//! `|E_sf − E_active|` is asserted to be within the two together. Those are
//! the only assertions in this file about the size of an error. The
//! active-space term is a labelled heuristic and is held to nothing: whether
//! the estimated terms, summed, reach `E_FCI`, and whether `precision_is_dominant`
//! names the error that actually was the larger, are printed, counted and
//! pinned as a record of the measurement.
//!
//! # Two operators, and which bound belongs to which
//!
//! The resource-level term is defined on `(h, truncated integrals)` in
//! normal-ordered form, and no block encoding the job costs is that
//! operator. The single- and double-factorization encodings hold
//! `T′ = h + A(exact)` fixed, with `A(X)_pq = Σ_r X(pq|rr) − ½ Σ_r X(pr|rq)`,
//! and build their two-body part from the truncated vectors, so their
//! normal-ordered one-body part is `T′ − A(truncated) = h + A(D)` for the
//! integral difference `D`. `E_sf` is the lowest eigenvalue of
//! `(h + A(D), truncated integrals)` with the same constants. Its distance
//! from `E_active` includes a one-body shift that the resource-level term
//! does not contain and that only the encoding's own budget
//! (`resource.encodings[].budget`) carries, as `2 Σ_pq |A(D)_pq|`.
//!
//! So the first assertion is about the operator the resource-level term
//! describes and the second about an operator a circuit is costed for, and
//! neither stands in for the other. The double-factorization encoding
//! truncates a second time, inside each vector; its operator is not rebuilt
//! and its budget is not checked here.
//!
//! Neither budget offers a total. Both name what the job cannot estimate —
//! the logical error always, the basis set here — and `Budget::total`
//! refuses a partial budget. The interval that is recorded is this file's
//! own sum of the resource-level budget's *terms*, about `E_truncated`, for a
//! comparison in which none of the named omissions takes part; see
//! `composed`. No such sum is taken about `E_sf`.
//!
//! # What is rebuilt, and how a member earns its place
//!
//! The job reports the budgets but not the operators, so they are rebuilt
//! through public APIs with the dense path's recipe: the restricted
//! Hartree–Fock orbitals; the projected Hamiltonian of the canonical window;
//! then the pivoted Cholesky factorization of the *projected* tensor at the
//! job's threshold inside an active space, or of the AO integrals followed by
//! the four-index transform in the full space. `A(D)` is formed from those
//! arrays by its definition, not by the routine that builds the job's `T′`.
//! A member counts only if the rebuild is the job's — the same `λ`, the same
//! core energy, the same factorization rank, the same one-norm of the
//! integral difference the resource-level term reports, and the same sum of
//! factorization terms in the single-factorization encoding's budget. A
//! mismatch is a failure, not a skipped row.
//!
//! The reference is exact diagonalisation of the Jordan–Wigner matrix in the
//! molecule's sector (`qemicore_ops`), cross-checked against the determinant
//! solver in `qemicore_corr::casci` — a different crate, a different matrix
//! construction and no qubit mapping. Above twelve qubits the dense qubit
//! matrix does not exist and the determinant solver stands alone; in the
//! default cohort that happens only for water's `E_FCI` (441 determinants).
//!
//! # Limits
//!
//! Dense-Fock jobs only: the direct and fitted paths build their term from
//! the factorization's remaining diagonal by a different recipe and are not
//! members here. Canonical windows only. The comparison is in one basis, so
//! basis incompleteness — named by the job in `budget_omits` and in the
//! budget's own `omitted` — is outside it, as is the logical error. The
//! double-factorization encoding's budget is not checked. The fixed-`T′`
//! operator is taken as the resource crate defines it (normal-ordered
//! one-body part `T′ − A(V)`, nuclear and core constants fixed); that a
//! compiled circuit realises it, scalar offset included, is not something a
//! diagonalisation here can show.
//!
//! # What the numbers said (2026-10-10)
//!
//! Thirteen spaces of four molecules at four thresholds: 52 rows. A row is a
//! job, not an operator — two thresholds that keep the same number of
//! vectors of a space build the same operator twice — and the 52 rows are 36
//! distinct operators. Counts are given over rows and, in brackets, over
//! distinct operators.
//!
//! * **The resource-level bound held in all 52 [36], to within the
//!   assertion's 1e-12.** It was tested against a real shift, one above
//!   1e-9 Ha, in 25 [23]. There it came within a factor of two once —
//!   H₄/STO-3G (2,2) at `1e-1`, a shift of 2.73e-2 Ha against 5.59e-2 — and
//!   was otherwise 8 to 3800 times the shift, typically a few hundred: seven
//!   of the 25 rows are below 100, fourteen between 100 and 400, four above
//!   1000. The other 27 rows keep every independent pair. Both sides are
//!   then below 2e-13 and the 1e-12 slack decides; in four of them (LiH
//!   (2,2) and (4,4) at `1e-4` and `1e-8`) the computed shift is above the
//!   computed bound, 1.07e-14 against 3.99e-15 at the widest.
//! * **The single-factorization bound held in all 52 [36]** on the same
//!   terms, and was tested against a real shift in 23 [21]: 10 to 6600 times
//!   the shift, and below 100 in all but two rows. The fixed-`T′` operator
//!   is usually further from the exact one than the truncated operator is
//!   (H₂/6-31G in the full space at `1e-1`: 4.36e-2 Ha against 2.92e-3),
//!   which is what the one-body term is there to pay for. In no row did its
//!   shift exceed even the resource-level term alone; that is an observation
//!   about these molecules and not something that term promises.
//! * **It can also be nearer, to the last bit.** The two operators differ
//!   from the exact one by different things. With `L = Σ_pq W_pq E_pq` for a
//!   dropped vector `W`, the truncated operator is off by `−½ (L² − Σ_pq
//!   (W²)_pq E_pq)` and the fixed-`T′` one by `L (tr W − ½ L)`. Where the
//!   dropped vector is one orbital's own pair, the second is `½ w² n (2 − n)`
//!   in that orbital's occupation `n` and vanishes on every determinant that
//!   has it empty or doubly filled. H₄ (2,2) at `1e-1` is such a case:
//!   `E_sf = E_active` exactly while `E_truncated` is off by 2.73e-2 Ha.
//!   (H₄ (2,3) at `1e-2` reads 8.9e-16 against 1.9e-4.) This is why the
//!   negative control does not ask the single-factorization ground state to
//!   move.
//! * **The summed terms reached `E_FCI` in 32 of 52 rows [28 of 36].**
//!   The twenty misses are eight operators: the full-rank operator of eight
//!   of the ten windows, met again at every threshold that keeps all its
//!   pairs. Said without the repetition, once the factorization is exact the
//!   interval misses in eight windows of ten. It is then the precision plus
//!   the active-space heuristic and nothing else, and the MP2 correlation
//!   outside the window was 60–76% of the truncation the window really made
//!   (H₄ (2,3): 1.93e-2 Ha against 3.22e-2). It exceeded the truncation only
//!   in the two windows where the truncation is itself below the precision
//!   (LiH (2,5), H₂O (8,6)). Where a coarse factorization covers, it covers
//!   because its bound is that loose.
//! * **`precision_is_dominant` agreed with the realized errors in 47 of 52
//!   rows**, the realized errors being `|E_truncated − E_active|` and the
//!   truncation. The five disagreements are five distinct operators and run
//!   one way: the flag says the precision is not the dominant term because
//!   the factorization bound exceeds it, when the shift and the truncation
//!   were both below it. It never called the precision dominant while a
//!   realized error was larger.
//!
//! The `#[ignore]`d cohort — H₂O/STO-3G in the full space and BeH₂/STO-3G
//! in the full space and in (4,6), members whose full frame is fourteen
//! qubits — is twelve rows and twelve distinct operators. Both bounds held
//! in all twelve to within 1e-12 and were tested against a real shift in
//! nine, the resource-level one at 23 to 990 times the shift and the
//! single-factorization one at 11 to 250. In one of the three full-rank rows
//! (H₂O at `1e-8`, 8.5e-14 against 7.1e-14) the computed shift is above the
//! computed bound and the slack decides. The interval reached `E_FCI` in all
//! twelve: two of the three spaces are full, and the window's truncation,
//! 3.4e-4 Ha, is below the precision. The flag agreed in nine, the three
//! disagreements conservative as above. That cohort is run by hand; no
//! workflow asks for it.

use std::collections::BTreeSet;

use qemicore::basis::BasisSet;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{Budget, Combination, ConfidenceBasis, TermKind};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{ResourceInfo, Status};
use qemicore::corr::active::{self, ActiveHamiltonian};
use qemicore::corr::{ao2mo, casci};
use qemicore::ints::cholesky::{self, Cholesky};
use qemicore::ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore::mol::io;
use qemicore::scf::driver::ScfSettings;
use qemicore::scf::rhf;
use qemicore::workflow;
use qemicore_ops::fock::ground_state_in_sector;
use qemicore_ops::jordan_wigner;
use qemicore_ops::pauli::MAX_MATRIX_QUBITS;
use qemicore_resource::hamiltonian::lambda;
use qemicore_tensor::dense::Matrix;

/// The pivot thresholds every member is run at.
///
/// The coarsest is the negative control: it must move the ground state, or
/// the bound was checked against nothing. It is `1e-1` and not `1e-2` because
/// of what was measured: a small window's tensor has so few independent
/// pairs that at `1e-2` four of the ten windows below already keep every one
/// of them, and their bound and their shift are both rounding. At `1e-1`
/// every space loses a vector.
const THRESHOLDS: [f64; 4] = [1e-1, 1e-2, 1e-4, 1e-8];

/// How closely the rebuild must reproduce what the job reports, relative to
/// the larger of the quantity and one. Rounding scale: the rebuild makes the
/// calls the job makes, and at the first measurement every deviation was
/// exactly zero.
const AUTHENTIC: f64 = 1e-12;

/// A shift above this is the truncation's doing and not the eigensolver's.
const REAL_SHIFT: f64 = 1e-9;

/// A molecule in one basis (xyz, Å) and the spaces its jobs are run in:
/// `None` is every orbital, `Some((electrons, orbitals))` a canonical window.
struct System {
    name: &'static str,
    geom: &'static str,
    basis: &'static str,
    spaces: &'static [Option<(usize, usize)>],
}

/// The default cohort: every operator diagonalised for a bound is within
/// twelve qubits.
const SYSTEMS: &[System] = &[
    System {
        name: "H2",
        geom: "2\nH2\nH 0 0 0\nH 0 0 0.74\n",
        basis: "6-31G",
        spaces: &[None, Some((2, 2)), Some((2, 3))],
    },
    System {
        name: "H4",
        geom: "4\nH4\nH 0 0 0\nH 0 0 0.9\nH 0 0 1.8\nH 0 0 2.7\n",
        basis: "STO-3G",
        spaces: &[None, Some((2, 2)), Some((2, 3))],
    },
    System {
        name: "LiH",
        geom: "2\nLiH\nLi 0 0 0\nH 0 0 1.6\n",
        basis: "STO-3G",
        spaces: &[None, Some((2, 2)), Some((4, 4)), Some((2, 5))],
    },
    System {
        name: "H2O",
        geom: "3\nH2O\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n",
        basis: "STO-3G",
        spaces: &[Some((4, 4)), Some((6, 5)), Some((8, 6))],
    },
];

/// What the rebuild shares across one system's members.
struct Frame {
    h_core: Matrix<f64>,
    eri: Vec<f64>,
    coefficients: Matrix<f64>,
    n_occupied: usize,
    e_nuclear: f64,
    /// The full-CI energy in this basis, nuclear repulsion included.
    e_fci: f64,
}

/// One member's measurement. Energies in Hartree.
#[derive(Debug, Clone)]
struct Row {
    label: String,
    threshold: f64,
    rank: usize,
    /// The canonical window, or `None` for every orbital.
    space: Option<(usize, usize)>,
    /// `|E_truncated − E_active|`: what replacing the two-electron integrals
    /// did to the ground state, the one-body part held at the exact `h`.
    shift: f64,
    /// The sum of the resource-level budget's factorization terms: what that
    /// replacement may do at most.
    bound: f64,
    /// `|E_sf − E_active|`: the same for the fixed-`T′` operator the
    /// single-factorization encoding is costed for.
    sf_shift: f64,
    /// The sum of the factorization terms in that encoding's own budget.
    sf_bound: f64,
    /// `E_active − E_FCI`: what the active space left out. Zero in the full space.
    truncation: f64,
    /// The budget's active-space heuristic, zero where it has none.
    heuristic: f64,
    /// `E_truncated − E_FCI`.
    residual: f64,
    /// The side of the summed estimated terms `residual` falls on.
    interval: f64,
    precision: f64,
    covered: bool,
    precision_is_dominant: bool,
    /// Does `precision_is_dominant` name the error that was the larger?
    agrees: bool,
}

impl Row {
    /// Everything measured, bit for bit, for the worker-count comparison.
    fn bits(&self) -> (String, Option<(usize, usize)>, usize, [u64; 10], [bool; 3]) {
        (
            self.label.clone(),
            self.space,
            self.rank,
            [
                self.threshold,
                self.shift,
                self.bound,
                self.sf_shift,
                self.sf_bound,
                self.truncation,
                self.heuristic,
                self.residual,
                self.interval,
                self.precision,
            ]
            .map(f64::to_bits),
            [self.covered, self.precision_is_dominant, self.agrees],
        )
    }
}

/// The lowest eigenvalue of `(one_body, two_body)` with `electrons` electrons
/// and `S_z = 0`, without any constant.
///
/// Jordan–Wigner and a dense diagonalisation in the sector, cross-checked
/// against the determinant solver; above twelve qubits, the determinant
/// solver alone.
fn ground_energy(ctx: &Ctx, one_body: &Matrix<f64>, two_body: &[f64], electrons: usize) -> f64 {
    let determinants = casci::run(
        ctx,
        &ActiveHamiltonian {
            one_body: one_body.clone(),
            two_body: two_body.to_vec(),
            core_energy: 0.0,
        },
        casci::Sector {
            alpha: electrons / 2,
            beta: electrons / 2,
        },
    )
    .expect("determinant-space diagonalisation")
    .active_energy;
    if 2 * one_body.rows() > MAX_MATRIX_QUBITS {
        return determinants;
    }
    let op = jordan_wigner::hamiltonian(one_body, two_body).expect("operator");
    let (qubits, _) = ground_state_in_sector(ctx, &op, electrons, 0).expect("ground state");
    assert!(
        (qubits - determinants).abs() <= 1e-9,
        "the two exact solvers disagree: {qubits} (qubit matrix) against {determinants} \
         (determinants)"
    );
    qubits
}

/// Every reconstructed integral of a factorization, `n⁴` flat.
fn reconstruct(factors: &Cholesky) -> Vec<f64> {
    let n = factors.nbf;
    let mut out = vec![0.0; n.pow(4)];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    out[((p * n + q) * n + r) * n + s] = factors.integral(p, q, r, s);
                }
            }
        }
    }
    out
}

fn frame(ctx: &Ctx, system: &System) -> Frame {
    let mol = io::parse(system.geom, io::Format::Xyz, 0, 1).expect("molecule");
    let basis = BasisSet::build(system.basis, &mol).expect("basis");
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
    let eri = scf
        .eri
        .expect("the dense integrals the SCF kept")
        .into_vec();
    let e_nuclear = mol.nuclear_repulsion().expect("nuclear repulsion");
    let one_body = ao2mo::one_electron(&h_core, &scf.coefficients).expect("h");
    let two_body = ao2mo::full(ctx, &eri, &scf.coefficients).expect("ao2mo");
    let e_fci = ground_energy(ctx, &one_body, &two_body, 2 * scf.n_occupied) + e_nuclear;
    // Full CI is variational and Hartree–Fock is one of its determinants.
    assert!(
        e_fci <= scf.energy_total + 1e-10,
        "{}: full CI {e_fci} above Hartree–Fock {}",
        system.name,
        scf.energy_total
    );
    Frame {
        h_core,
        eri,
        coefficients: scf.coefficients,
        n_occupied: scf.n_occupied,
        e_nuclear,
        e_fci,
    }
}

fn job(system: &System, space: Option<(usize, usize)>, threshold: f64) -> ResourceInfo {
    let space = space.map_or(String::new(), |(electrons, orbitals)| {
        format!(r#","active_space":{{"electrons":{electrons},"orbitals":{orbitals}}}"#)
    });
    let json = format!(
        r#"{{"mol":{{"charge":0,"mult":1,"geom":{geom}}},
             "method":{{"method":"RHF","basis":"{basis}"}},
             "task":{{"prop":"resource"{space}}},
             "engine":{{"cholesky_threshold":{threshold:e}}}}}"#,
        geom = serde_json::to_string(system.geom).expect("geometry"),
        basis = system.basis,
    );
    let spec = JobSpec::from_json(&json).expect("job document");
    let result = workflow::execute(&Ctx::new(), &spec).expect("execute");
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    result.resource.expect("resource")
}

/// What a member's budget may name as omitted and still be summed here: the
/// start of each sentence, and why it has no part in this comparison.
const OUTSIDE_THE_COMPARISON: [&str; 4] = [
    // No machine runs here: every energy is an eigenvalue computed classically.
    "logical error",
    // Every energy in a row is in the member's one basis.
    "basis-set incompleteness",
    // A zero, not a gap: the full-space members have no truncation to estimate.
    "active-space truncation — every orbital is active",
    // The operators diagonalised are the ideal ones, with no finite register.
    "finite coefficient and rotation precision",
];

/// The sum of the terms a job's resource-level budget estimates, `(minus,
/// plus)`, under the budget's own combination rule.
///
/// This is **not a total the budget offers**. `resource.budget` names what
/// the job cannot estimate — the same list as `resource.budget_omits` — and
/// `Budget::total` refuses a partial budget with `(NaN, NaN)`; both are
/// asserted. (Until 2026-10-11 the resource-level budget carried no
/// omissions of its own and did return a total, which the `Budget` type
/// documents as wrong for a partial budget.)
///
/// What is recorded is the question the pinned counts have always been
/// about: do the estimated terms, added, reach `E_FCI` in the same basis? It
/// is put only to a comparison none of the named omissions takes part in,
/// and that is checked by name, sentence by sentence, against
/// [`OUTSIDE_THE_COMPARISON`]. An omission not on that list — one a
/// comparison of exact eigenvalues *would* have to account for — fails the
/// member; it is not summed past.
fn composed(label: &str, resource: &ResourceInfo, budget: &Budget) -> (f64, f64) {
    assert_eq!(
        budget.omitted, resource.budget_omits,
        "{label}: the budget and the job name different omissions"
    );
    for named in ["logical error", "basis-set incompleteness"] {
        assert!(
            budget.omitted.iter().any(|o| o.starts_with(named)),
            "{label}: the budget no longer names {named}: {:?}",
            budget.omitted
        );
    }
    for omission in &budget.omitted {
        assert!(
            OUTSIDE_THE_COMPARISON
                .iter()
                .any(|outside| omission.starts_with(outside)),
            "{label}: the budget omits something an exact-eigenvalue comparison in one basis \
             cannot set aside, so its terms must not be summed here: {omission}"
        );
    }
    let (minus, plus) = budget.total();
    assert!(
        minus.is_nan() && plus.is_nan() && budget.basis().is_none(),
        "{label}: a budget that names omissions offered a total ({minus}, {plus}) or a \
         confidence label"
    );
    assert_eq!(
        budget.combination,
        Combination::Linear,
        "{label}: the sum below is the linear rule"
    );
    let minus: f64 = budget.terms.iter().map(|t| t.minus).sum();
    let plus: f64 = budget.terms.iter().map(|t| t.plus).sum();
    assert!(
        minus.is_finite() && plus.is_finite(),
        "{label}: the estimated terms sum to ({minus}, {plus})"
    );
    (minus, plus)
}

/// Run one member, authenticate the rebuild against it, and measure.
#[allow(
    clippy::too_many_lines,
    reason = "one member's rebuild, authentication and measurement read in order"
)]
fn member(
    ctx: &Ctx,
    system: &System,
    frame: &Frame,
    space: Option<(usize, usize)>,
    threshold: f64,
) -> Row {
    let label = match space {
        None => format!("{}/{} full", system.name, system.basis),
        Some((n, m)) => format!("{}/{} ({n},{m})", system.name, system.basis),
    };
    let resource = job(system, space, threshold);
    let nmo = frame.coefficients.cols();

    // The exact operator the estimate is for, and the two-electron integrals
    // its factorization reconstructs.
    let (exact, electrons, approximate, rank) = match space {
        None => {
            let one_body = ao2mo::one_electron(&frame.h_core, &frame.coefficients).expect("h");
            let two_body = ao2mo::full(ctx, &frame.eri, &frame.coefficients).expect("ao2mo");
            let factors =
                cholesky::decompose(ctx, &frame.eri, frame.coefficients.rows(), threshold)
                    .expect("AO factorization");
            let approximate =
                ao2mo::full(ctx, &reconstruct(&factors), &frame.coefficients).expect("ao2mo");
            let exact = ActiveHamiltonian {
                one_body,
                two_body,
                core_energy: 0.0,
            };
            (exact, 2 * frame.n_occupied, approximate, factors.rank)
        }
        Some((electrons, orbitals)) => {
            let window =
                active::window(frame.n_occupied, nmo, electrons, orbitals).expect("window");
            let exact =
                active::hamiltonian(ctx, &frame.h_core, &frame.eri, &frame.coefficients, &window)
                    .expect("projection");
            let factors = cholesky::decompose(ctx, &exact.two_body, orbitals, threshold)
                .expect("active factorization");
            let approximate = reconstruct(&factors);
            (exact, electrons, approximate, factors.rank)
        }
    };
    let m = exact.one_body.rows();

    // Authentication: the rebuild is the job's operator, or the member fails.
    assert_eq!(resource.orbitals, m, "{label}: orbitals");
    let rebuilt_lambda = lambda(&exact.one_body, &exact.two_body)
        .expect("lambda")
        .total();
    assert!(
        (resource.lambda - rebuilt_lambda).abs() <= AUTHENTIC * rebuilt_lambda.max(1.0),
        "{label}: the job's λ is {}, the rebuild's {rebuilt_lambda}",
        resource.lambda
    );
    match (space, resource.active_space.as_ref()) {
        (None, None) => {}
        (Some((electrons, orbitals)), Some(info)) => {
            assert_eq!((info.electrons, info.orbitals), (electrons, orbitals));
            assert!(
                (info.core_energy - exact.core_energy).abs()
                    <= AUTHENTIC * exact.core_energy.abs().max(1.0),
                "{label}: the job's core energy is {}, the rebuild's {}",
                info.core_energy,
                exact.core_energy
            );
        }
        (asked, reported) => panic!("{label}: asked for {asked:?}, the job reports {reported:?}"),
    }
    let single = resource
        .encodings
        .iter()
        .find(|e| e.encoding == "single-factorization")
        .unwrap_or_else(|| panic!("{label}: no single-factorization encoding"));
    assert_eq!(
        single.rank, rank,
        "{label}: the job's factorization has {} vectors, the rebuild's {rank}",
        single.rank
    );

    let budget = resource.budget.as_ref().expect("structured quantum budget");
    let factorization: Vec<_> = budget
        .terms
        .iter()
        .filter(|t| t.kind == TermKind::Factorization)
        .collect();
    assert!(!factorization.is_empty(), "{label}: no factorization term");
    for term in &factorization {
        assert_eq!(
            term.basis,
            ConfidenceBasis::Bound,
            "{label}: this gate is for a term that claims to be a bound"
        );
    }
    let bound: f64 = factorization.iter().map(|t| t.magnitude()).sum();
    // The term is the one-norm of this difference, recomputed element by
    // element: the rank-truncated operator diagonalised below is the one the
    // resource-level term is defined on.
    let difference: f64 = exact
        .two_body
        .iter()
        .zip(&approximate)
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(
        (bound - 2.0 * difference).abs() <= AUTHENTIC * bound.max(1.0),
        "{label}: the job's term is {bound:e}, the rebuilt difference's one-norm {:e}",
        2.0 * difference
    );

    // The operator the single-factorization encoding is costed for holds
    // `T′ = h + A(exact)` fixed and takes its two-body part from the truncated
    // vectors, so its normal-ordered one-body part is `T′ − A(truncated)`,
    // which is `h + A(D)` for the difference `D` above. Formed here from this
    // file's own arrays: `A(X)_pq = Σ_r X(pq|rr) − ½ Σ_r X(pr|rq)`.
    let at = |p: usize, q: usize, r: usize, s: usize| {
        let i = ((p * m + q) * m + r) * m + s;
        exact.two_body[i] - approximate[i]
    };
    let mut sf_one_body = exact.one_body.clone();
    let mut one_body_shift = 0.0;
    for p in 0..m {
        for q in 0..m {
            let mut a = 0.0;
            for r in 0..m {
                a += at(p, q, r, r) - 0.5 * at(p, r, r, q);
            }
            one_body_shift += a.abs();
            sf_one_body.set(p, q, exact.one_body.get(p, q) + a);
        }
    }
    // That encoding's own budget is the resource-level terms and one more:
    // the one-body shift, `2 Σ_pq |A(D)_pq|` over both spins.
    let sf_budget = single
        .budget
        .as_ref()
        .unwrap_or_else(|| panic!("{label}: the single-factorization encoding has no budget"));
    let sf_factorization: Vec<_> = sf_budget
        .terms
        .iter()
        .filter(|t| t.kind == TermKind::Factorization)
        .collect();
    assert_eq!(
        sf_factorization.len(),
        factorization.len() + 1,
        "{label}: the encoding's budget is the resource-level terms and its one-body shift"
    );
    for term in &sf_factorization {
        assert_eq!(term.basis, ConfidenceBasis::Bound, "{label}: {term:?}");
    }
    // No interval is composed about this operator: its budget refuses one.
    assert!(
        !sf_budget.omitted.is_empty() && sf_budget.total().0.is_nan(),
        "{label}: the encoding's budget is expected to name omissions and refuse a total"
    );
    let sf_bound: f64 = sf_factorization.iter().map(|t| t.magnitude()).sum();
    let rebuilt_sf_bound = bound + 2.0 * one_body_shift;
    assert!(
        (sf_bound - rebuilt_sf_bound).abs() <= AUTHENTIC * sf_bound.max(1.0),
        "{label}: the encoding's factorization terms sum to {sf_bound:e}, the rebuilt \
         differences to {rebuilt_sf_bound:e}"
    );

    // The measurement.
    let constant = exact.core_energy + frame.e_nuclear;
    let e_active = match space {
        // Every orbital active: the exact operator is the full-CI one.
        None => frame.e_fci,
        Some(_) => ground_energy(ctx, &exact.one_body, &exact.two_body, electrons) + constant,
    };
    let e_truncated = ground_energy(ctx, &exact.one_body, &approximate, electrons) + constant;
    let e_sf = ground_energy(ctx, &sf_one_body, &approximate, electrons) + constant;
    let shift = (e_truncated - e_active).abs();
    let sf_shift = (e_sf - e_active).abs();
    let truncation = e_active - frame.e_fci;
    let residual = e_truncated - frame.e_fci;

    // **The bound.** Weyl's inequality on a real molecule: replacing the
    // two-electron integrals by their rank-truncated reconstruction, the
    // one-body part held at the exact `h`, moves the ground state by no more
    // than the resource-level term says.
    assert!(
        shift <= bound + 1e-12,
        "{label} at {threshold:e}: truncating the two-electron integrals moved the ground \
         state by {shift:e} Ha, past the resource-level bound of {bound:e} Ha"
    );
    // **The same for an operator a block encoding is costed for**: the
    // fixed-`T′` single-factorization operator against the factorization
    // terms of that encoding's own budget.
    assert!(
        sf_shift <= sf_bound + 1e-12,
        "{label} at {threshold:e}: the single-factorization operator's ground state is \
         {sf_shift:e} Ha from the exact one, past its encoding's bound of {sf_bound:e} Ha"
    );
    // A projection onto fewer determinants cannot go below full CI.
    assert!(
        truncation >= -1e-10,
        "{label}: the active-space energy is {:e} Ha below full CI",
        -truncation
    );

    let heuristic = budget
        .terms
        .iter()
        .find(|t| t.kind == TermKind::ActiveSpace)
        .map_or(0.0, |t| {
            assert_eq!(t.basis, ConfidenceBasis::Heuristic, "{label}");
            t.magnitude()
        });
    assert_eq!(
        budget.terms.iter().any(|t| t.kind == TermKind::ActiveSpace),
        space.is_some(),
        "{label}: an active-space term belongs to an active space and to nothing else"
    );
    let (minus, plus) = composed(&label, &resource, budget);
    // As in `budget_coverage.rs`: a value above the truth is covered when the
    // truth may lie that far below it, which is the `minus` deviation.
    let interval = if residual >= 0.0 { minus } else { plus };
    let precision = resource.precision;
    Row {
        label,
        threshold,
        rank,
        space,
        shift,
        bound,
        sf_shift,
        sf_bound,
        truncation,
        heuristic,
        residual,
        interval,
        precision,
        covered: residual.abs() <= interval,
        precision_is_dominant: resource.precision_is_dominant,
        agrees: resource.precision_is_dominant == (precision >= shift.max(truncation)),
    }
}

/// Every member of `systems` at every threshold, printed as it is measured.
fn table(systems: &[System]) -> Vec<Row> {
    let ctx = Ctx::new();
    let mut rows = Vec::new();
    eprintln!(
        "{:<20} {:>6} {:>4} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>11} {:>10}  covered  \
         ε-dominant",
        "member",
        "thresh",
        "rank",
        "shift",
        "bound",
        "SF shift",
        "SF bound",
        "truncation",
        "heuristic",
        "E − E_FCI",
        "±"
    );
    for system in systems {
        let frame = frame(&ctx, system);
        for &space in system.spaces {
            for threshold in THRESHOLDS {
                let row = member(&ctx, system, &frame, space, threshold);
                eprintln!(
                    "{:<20} {:>6.0e} {:>4} {:>10.3e} {:>10.3e} {:>10.3e} {:>10.3e} {:>10.3e} \
                     {:>10.3e} {:>11.3e} {:>10.3e}  {:<7}  {} ({})",
                    row.label,
                    row.threshold,
                    row.rank,
                    row.shift,
                    row.bound,
                    row.sf_shift,
                    row.sf_bound,
                    row.truncation,
                    row.heuristic,
                    row.residual,
                    row.interval,
                    if row.covered { "yes" } else { "NO" },
                    if row.precision_is_dominant {
                        "yes"
                    } else {
                        "no"
                    },
                    if row.agrees { "agrees" } else { "DISAGREES" },
                );
                rows.push(row);
            }
        }
    }
    rows
}

fn at_workers(threads: usize, systems: &'static [System]) -> Vec<Row> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("pool")
        .install(|| table(systems))
}

/// What a table says, as counts.
///
/// A row is a job, not an operator: two thresholds that keep the same number
/// of vectors of the same space build the same operator twice. The counts
/// over rows are therefore given beside the counts over distinct operators —
/// distinct `(space, rank)` — and neither is a sample size for the other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Record {
    /// Rows the table has.
    members: usize,
    /// Distinct operators among them.
    distinct: usize,
    /// Rows where truncating the two-electron integrals moved the ground
    /// state by more than [`REAL_SHIFT`], so the resource-level bound was
    /// tested against something.
    tested: usize,
    /// Distinct operators among those.
    tested_distinct: usize,
    /// Rows where the single-factorization operator's ground state is more
    /// than [`REAL_SHIFT`] from the exact one, so that encoding's bound was
    /// tested against something.
    sf_tested: usize,
    /// Distinct operators among those.
    sf_tested_distinct: usize,
    /// Rows where the summed estimated terms about `E_truncated` reach `E_FCI`.
    covered: usize,
    /// Distinct operators among those.
    covered_distinct: usize,
    /// Canonical windows in the table.
    windows: usize,
    /// Windows whose interval misses `E_FCI` at the finest threshold, where
    /// the factorization keeps every independent pair and the interval is the
    /// precision and the active-space heuristic and nothing else.
    windows_missed_at_finest: usize,
    /// Rows where `precision_is_dominant` names the error that was the larger.
    agrees: usize,
    /// Rows where the flag says the precision dominates and a realized error
    /// was in fact larger: the disagreement that would waste a user's spend.
    optimistic: usize,
}

fn record(rows: &[Row]) -> Record {
    let count = |keep: fn(&Row) -> bool| rows.iter().filter(|r| keep(r)).count();
    let distinct = |keep: fn(&Row) -> bool| {
        rows.iter()
            .filter(|r| keep(r))
            .map(|r| (r.label.as_str(), r.rank))
            .collect::<BTreeSet<_>>()
            .len()
    };
    let finest = |r: &Row| r.space.is_some() && r.threshold <= THRESHOLDS[THRESHOLDS.len() - 1];
    Record {
        members: rows.len(),
        distinct: distinct(|_| true),
        tested: count(|r| r.shift > REAL_SHIFT),
        tested_distinct: distinct(|r| r.shift > REAL_SHIFT),
        sf_tested: count(|r| r.sf_shift > REAL_SHIFT),
        sf_tested_distinct: distinct(|r| r.sf_shift > REAL_SHIFT),
        covered: count(|r| r.covered),
        covered_distinct: distinct(|r| r.covered),
        windows: rows.iter().filter(|r| finest(r)).count(),
        windows_missed_at_finest: rows.iter().filter(|r| finest(r) && !r.covered).count(),
        agrees: count(|r| r.agrees),
        optimistic: count(|r| r.precision_is_dominant && !r.agrees),
    }
}

/// The negative controls, both at the coarsest threshold.
///
/// The truncation must have moved the ground state of every space, so no
/// space's resource-level bound went untested. And the single-factorization
/// operator must be a different operator there — a one-body shift its budget
/// charges for, and a ground state that is not the truncated operator's — so
/// the second bound assertion is not the first one made twice.
///
/// What is *not* asserted is that the single-factorization operator's own
/// ground state moved, because it need not: see the module documentation for
/// the space where it stays put to the last bit.
fn assert_not_vacuous(rows: &[Row]) {
    for row in rows.iter().filter(|r| r.threshold >= THRESHOLDS[0]) {
        assert!(
            row.shift > REAL_SHIFT,
            "{}: a threshold of {:e} moved nothing ({:e} Ha); the bound was not tested",
            row.label,
            row.threshold,
            row.shift
        );
        assert!(
            row.sf_bound - row.bound > REAL_SHIFT && (row.sf_shift - row.shift).abs() > REAL_SHIFT,
            "{}: at {:e} the single-factorization operator is the truncated one again (one-body \
             shift bound {:e} Ha, ground states {:e} and {:e} Ha from exact)",
            row.label,
            row.threshold,
            row.sf_bound - row.bound,
            row.sf_shift,
            row.shift
        );
    }
}

/// What the default cohort measured on 2026-10-10. Not a target — a record,
/// pinned so that a change in the factorization, in the active-space
/// heuristic or in how the budget composes them is noticed here rather than
/// discovered downstream. See the module documentation for what it says.
const MEASURED: Record = Record {
    members: 52,
    distinct: 36,
    tested: 25,
    tested_distinct: 23,
    sf_tested: 23,
    sf_tested_distinct: 21,
    covered: 32,
    covered_distinct: 28,
    windows: 10,
    windows_missed_at_finest: 8,
    agrees: 47,
    optimistic: 0,
};

/// **The table**: both factorization bounds on every member, the
/// worker-count identity of everything measured, and the pinned record.
#[test]
fn the_quantum_budget_is_measured_against_exact_diagonalisation() {
    let rows = at_workers(1, SYSTEMS);
    assert_not_vacuous(&rows);
    let again = at_workers(2, SYSTEMS);
    assert_eq!(
        rows.iter().map(Row::bits).collect::<Vec<_>>(),
        again.iter().map(Row::bits).collect::<Vec<_>>(),
        "the table differs between one worker and two"
    );
    let measured = record(&rows);
    eprintln!("{measured:?}");
    assert_eq!(
        measured, MEASURED,
        "the record moved; read the table above before pinning the new one"
    );
}

/// Members whose full frame is fourteen qubits, where the dense qubit matrix
/// does not exist and the determinant solver is the only reference: for
/// `E_FCI` in all three, and for the two full-space operators as well. The
/// BeH₂ window is itself a twelve-qubit operator and keeps both solvers; it
/// is here because its frame's `E_FCI` is the 1225-determinant solve.
///
/// Both bounds and the negative controls are asserted as above and the
/// record is pinned, at one worker only. Nothing runs this cohort unless it
/// is asked for with `--ignored`.
const LARGER: &[System] = &[
    System {
        name: "H2O",
        geom: "3\nH2O\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n",
        basis: "STO-3G",
        spaces: &[None],
    },
    System {
        name: "BeH2",
        geom: "3\nBeH2\nBe 0 0 0\nH 0 0 1.33\nH 0 0 -1.33\n",
        basis: "STO-3G",
        spaces: &[None, Some((4, 6))],
    },
];

/// What that cohort measured on 2026-10-10. A record, not a target.
const LARGER_MEASURED: Record = Record {
    members: 12,
    distinct: 12,
    tested: 9,
    tested_distinct: 9,
    sf_tested: 9,
    sf_tested_distinct: 9,
    covered: 12,
    covered_distinct: 12,
    windows: 1,
    windows_missed_at_finest: 0,
    agrees: 9,
    optimistic: 0,
};

#[test]
#[ignore = "members whose full frame is fourteen qubits: 1225-determinant matrices take minutes \
            in a debug build"]
fn the_fourteen_qubit_frames_join_the_table() {
    let rows = at_workers(1, LARGER);
    assert_not_vacuous(&rows);
    let measured = record(&rows);
    eprintln!("{measured:?}");
    assert_eq!(
        measured, LARGER_MEASURED,
        "the record moved; read the table above before pinning the new one"
    );
}

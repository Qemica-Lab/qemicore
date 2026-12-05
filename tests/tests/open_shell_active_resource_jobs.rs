//! Open-shell ROHF window active spaces on the paired-ECP and X2C resource
//! routes.
//!
//! The references are independent of the selection code: the ROHF energy the
//! job reports, recomputed from the folded active operator of the high-spin
//! determinant; a core folding written out contraction by contraction; a
//! determinant-basis diagonalization built here from second-quantized
//! operator application, on the active operator and on the unfolded full
//! operator; and the enclosed determinant assembly of `qemicore-resource`.

use qemicore_common::{
    ctx::Ctx,
    hash::content_hash,
    schema::{
        error_term::TermKind,
        job::JobSpec,
        result::{ActiveSpaceInfo, CalcResult, Status},
    },
};
use qemicore_corr::active::{self, ActiveHamiltonian};
use qemicore_resource::budget::{ACTIVE_SPACE_OPEN_SHELL, ACTIVE_SPACE_OPEN_SHELL_COMPLETE};
use qemicore_tensor::dense::Matrix;
use qemicore_workflow::{execute, plan::plan_with_ctx, settings::canonical_spec};
use serde_json::json;

const ECP_OPEN: &str = "native-paired-rohf-window-active-resource/1";
const X2C_OPEN: &str = "native-sf-x2c-1e-rohf-window-active-resource/1";

/// One open-shell window request, on either route.
#[derive(Clone, Copy, Debug)]
struct Case {
    method: &'static str,
    geom: &'static str,
    basis: &'static str,
    charge: i32,
    mult: u32,
    electrons: u32,
    orbitals: u32,
    convention: &'static str,
}

impl Case {
    fn ecp(&self) -> bool {
        self.method.starts_with("ECP")
    }

    fn spec(&self) -> JobSpec {
        let mut v = json!({
            "mol": {"geom": self.geom, "charge": self.charge, "mult": self.mult},
            "method": {"method": self.method, "basis": self.basis},
            "task": {"prop": "resource",
                "active_space": {"electrons": self.electrons, "orbitals": self.orbitals}},
            "engine": {"rohf_convention": self.convention}});
        if !self.ecp() {
            v["engine"]["convergence"] = json!(1e-12);
            v["engine"]["max_iterations"] = json!(256);
        }
        serde_json::from_value(v).unwrap()
    }
}

// NaH with one more valence electron: two alpha and one beta in ten orbitals.
const NAH_ANION: Case = Case {
    method: "ECP-ROHF",
    geom: "Na 0 0 0\nH 1.85 0.1 -0.05",
    basis: "LANL2DZ+6-31G",
    charge: -1,
    mult: 2,
    electrons: 1,
    orbitals: 2,
    convention: "roothaan",
};
// Hydroxyl: five alpha and four beta in six orbitals, small enough to
// diagonalize in full.
const OH: Case = Case {
    method: "X2C-ROHF",
    geom: "O 0 0 0\nH 0.1 -0.05 0.97",
    basis: "STO-3G",
    charge: 0,
    mult: 2,
    electrons: 3,
    orbitals: 3,
    convention: "roothaan",
};
// Hydroxyl in a split-valence basis: four pairs, the open orbital and six
// virtual orbitals, the smallest case in which a class the two conventions
// rotate differently has more than one orbital.
const OH_DZ: Case = Case {
    basis: "6-31G",
    electrons: 3,
    orbitals: 4,
    ..OH
};
// Imidogen: five alpha and three beta in six orbitals.
const NH: Case = Case {
    method: "X2C-ROHF",
    geom: "N 0 0 0\nH 0.05 0.1 1.04",
    basis: "STO-3G",
    charge: 0,
    mult: 3,
    electrons: 4,
    orbitals: 4,
    convention: "davidson",
};

fn convention(name: &str) -> qemicore_scf::rohf::Convention {
    if name == "davidson" {
        qemicore_scf::rohf::Convention::Davidson
    } else {
        qemicore_scf::rohf::Convention::Roothaan
    }
}

/// The reference a job is built on, recomputed through the library: the bare
/// full operator in the ROHF frame, that frame and the atomic-orbital overlap
/// it is orthonormal in, the scalar the energy adds beyond the electrons, the
/// occupations and the ROHF total energy.
struct Native {
    one: Matrix<f64>,
    two: Vec<f64>,
    frame: Matrix<f64>,
    overlap: Matrix<f64>,
    constant: f64,
    alpha: usize,
    beta: usize,
    energy: f64,
}

fn overlap(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    basis: &qemicore_basis::BasisSet,
) -> Matrix<f64> {
    use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
    MdEngine::new()
        .one_electron(
            ctx,
            mol,
            basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .unwrap()
}

fn native(ctx: &Ctx, case: &Case) -> Native {
    let spec = case.spec();
    let canonical = canonical_spec(&spec).unwrap();
    let mol = qemicore_mol::io::xyz::parse(case.geom, case.charge, case.mult).unwrap();
    if case.ecp() {
        let pair = qemicore_basis::ecp_library::build(ctx, case.basis, &mol).unwrap();
        let sites: Vec<_> = pair
            .potentials()
            .iter()
            .enumerate()
            .map(
                |(atom, potential)| qemicore_ints::relativistic::semilocal::Site {
                    atom,
                    potential,
                },
            )
            .collect();
        let state = qemicore_scf::model::extended::run_rohf(
            ctx,
            &mol,
            pair.basis(),
            &sites,
            qemicore_scf::model::extended::Settings {
                envelope: qemicore_scf::model::extended::Envelope {
                    exponent_ratio: 65536,
                    scaled_displacement: 256,
                },
                scf: qemicore_scf::model::Settings {
                    convergence: canonical.engine.convergence.unwrap(),
                    max_iterations: canonical.engine.max_iterations.unwrap(),
                    linear_dependency_threshold: canonical
                        .engine
                        .linear_dependency_threshold
                        .unwrap(),
                    diis_space: canonical.engine.diis_space.unwrap() as usize,
                    ..Default::default()
                },
            },
            convention(case.convention),
        )
        .unwrap()
        .result;
        let h = qemicore_corr::ao2mo::ecp::assemble(
            ctx,
            &pair,
            &state.model().hamiltonian,
            state.coefficients(),
        )
        .unwrap();
        Native {
            one: h.one_body().clone(),
            two: h.two_body().to_vec(),
            frame: state.coefficients().clone(),
            overlap: overlap(ctx, &mol, pair.basis()),
            constant: h.ion_repulsion(),
            alpha: h.occupation().alpha,
            beta: h.occupation().beta,
            energy: state.energy_total(),
        }
    } else {
        use qemicore_scf::x2c;
        let basis = qemicore_basis::BasisSet::build(case.basis, &mol).unwrap();
        let nuclei = x2c::NuclearModel::Point;
        let state = x2c::run_rohf_with_nuclei(
            ctx,
            &mol,
            &basis,
            x2c::Settings {
                convergence: canonical.engine.convergence.unwrap(),
                max_iterations: canonical.engine.max_iterations.unwrap(),
                ..Default::default()
            },
            convention(case.convention),
            &nuclei,
        )
        .unwrap();
        let h =
            qemicore_corr::ao2mo::x2c::assemble(ctx, &mol, &basis, &nuclei, state.coefficients())
                .unwrap();
        Native {
            one: h.one_body().clone(),
            two: h.two_body().to_vec(),
            frame: state.coefficients().clone(),
            overlap: overlap(ctx, &mol, &basis),
            constant: h.nuclear_repulsion(),
            alpha: h.occupation().alpha,
            beta: h.occupation().beta,
            energy: state.energy_total(),
        }
    }
}

/// Core folding written out: `E_core = Σ_c 2h_cc + Σ_cd [2(cc|dd) − (cd|dc)]`
/// and `h′_pq = h_pq + Σ_c [2(pq|cc) − (pc|cq)]`, with no library transform.
fn fold(native: &Native, core: &[usize], selected: &[usize]) -> ActiveHamiltonian {
    let n = native.one.rows();
    let g = |p: usize, q: usize, r: usize, s: usize| native.two[((p * n + q) * n + r) * n + s];
    let mut core_energy = 0.;
    for &c in core {
        core_energy += 2. * native.one.get(c, c);
        for &d in core {
            core_energy += 2. * g(c, c, d, d) - g(c, d, d, c);
        }
    }
    let m = selected.len();
    let mut one_body = Matrix::zeros(m, m);
    let mut two_body = Vec::with_capacity(m.pow(4));
    for (p, &pp) in selected.iter().enumerate() {
        for (q, &qq) in selected.iter().enumerate() {
            let mut value = native.one.get(pp, qq);
            for &c in core {
                value += 2. * g(pp, qq, c, c) - g(pp, c, c, qq);
            }
            one_body.set(p, q, value);
            for &rr in selected {
                for &ss in selected {
                    two_body.push(g(pp, qq, rr, ss));
                }
            }
        }
    }
    ActiveHamiltonian {
        one_body,
        two_body,
        core_energy,
    }
}

/// The energy of the determinant with alpha in the first `alpha` orbitals and
/// beta in the first `beta`, from the Slater–Condon diagonal rule.
fn determinant_energy(h: &ActiveHamiltonian, alpha: usize, beta: usize) -> f64 {
    let m = h.one_body.rows();
    let g = |p: usize, q: usize, r: usize, s: usize| h.two_body[((p * m + q) * m + r) * m + s];
    let mut energy = 0.;
    for occupied in [alpha, beta] {
        for p in 0..occupied {
            energy += h.one_body.get(p, p);
            for q in 0..occupied {
                energy += 0.5 * (g(p, p, q, q) - g(p, q, q, p));
            }
        }
    }
    for p in 0..alpha {
        for q in 0..beta {
            energy += g(p, p, q, q);
        }
    }
    energy
}

fn max_difference(a: &ActiveHamiltonian, b: &ActiveHamiltonian) -> f64 {
    a.one_body
        .as_slice()
        .iter()
        .zip(b.one_body.as_slice())
        .chain(a.two_body.iter().zip(&b.two_body))
        .map(|(x, y)| (x - y).abs())
        .fold((a.core_energy - b.core_energy).abs(), f64::max)
}

// --- A determinant-basis Hamiltonian from operator application -------------
//
// Spin orbital `2p` is alpha in spatial orbital `p` and `2p + 1` is beta. A
// determinant is the bit string of its occupied spin orbitals, and every
// sign is the parity of the occupied spin orbitals below the one acted on.

fn annihilate(state: u64, k: usize) -> Option<(u64, f64)> {
    (state >> k & 1 == 1).then(|| {
        let below = (state & ((1 << k) - 1)).count_ones();
        (
            state & !(1 << k),
            if below.is_multiple_of(2) { 1. } else { -1. },
        )
    })
}

fn create(state: u64, k: usize) -> Option<(u64, f64)> {
    (state >> k & 1 == 0).then(|| {
        let below = (state & ((1 << k) - 1)).count_ones();
        (
            state | 1 << k,
            if below.is_multiple_of(2) { 1. } else { -1. },
        )
    })
}

/// Every determinant of `n` spatial orbitals with the given spin counts that
/// doubly occupies `core` and leaves everything outside `core ∪ selected`
/// empty, ascending.
fn determinants(
    n: usize,
    alpha: usize,
    beta: usize,
    core: &[usize],
    selected: &[usize],
) -> Vec<u64> {
    let mut required = 0_u64;
    for &c in core {
        required |= 0b11 << (2 * c);
    }
    let mut allowed = required;
    for &p in selected {
        allowed |= 0b11 << (2 * p);
    }
    let alpha_bits = (0..n).fold(0_u64, |mask, p| mask | 1 << (2 * p));
    (0..1_u64 << (2 * n))
        .filter(|state| {
            state & required == required
                && state & !allowed == 0
                && (state & alpha_bits).count_ones() as usize == alpha
                && (state & !alpha_bits).count_ones() as usize == beta
        })
        .collect()
}

/// `⟨bra|H|ket⟩` over `states` for `H = Σ h_pq a†_pσ a_qσ + ½ Σ (pq|rs)
/// a†_pσ a†_rτ a_sτ a_qσ`, by applying the operators to each ket and keeping
/// the images that are in `states`.
fn hamiltonian_matrix(one: &Matrix<f64>, two: &[f64], states: &[u64]) -> Matrix<f64> {
    let n = one.rows();
    let d = states.len();
    let mut out = Matrix::zeros(d, d);
    let mut add = |bra: u64, ket: usize, value: f64| {
        if let Ok(row) = states.binary_search(&bra) {
            out.set(row, ket, out.get(row, ket) + value);
        }
    };
    for (ket, &state) in states.iter().enumerate() {
        for p in 0..n {
            for q in 0..n {
                for sigma in 0..2 {
                    let Some((a, sa)) = annihilate(state, 2 * q + sigma) else {
                        continue;
                    };
                    if let Some((b, sb)) = create(a, 2 * p + sigma) {
                        add(b, ket, one.get(p, q) * sa * sb);
                    }
                    for r in 0..n {
                        for s in 0..n {
                            let integral = two[((p * n + q) * n + r) * n + s];
                            for tau in 0..2 {
                                let Some((b, sb)) = annihilate(a, 2 * s + tau) else {
                                    continue;
                                };
                                let Some((c, sc)) = create(b, 2 * r + tau) else {
                                    continue;
                                };
                                if let Some((e, se)) = create(c, 2 * p + sigma) {
                                    add(e, ket, 0.5 * integral * sa * sb * sc * se);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // The integrals are symmetric to roundoff only; the eigensolver wants it
    // exactly.
    for i in 0..d {
        for j in 0..i {
            let value = 0.5 * (out.get(i, j) + out.get(j, i));
            out.set(i, j, value);
            out.set(j, i, value);
        }
    }
    out
}

/// The symmetric part of the full operator, with the eight members of every
/// two-electron symmetry class equal to the last bit: one value per class,
/// summed in the order of its canonical index tuple. The enclosed assembly
/// demands exact symmetry and the transformed integrals have it to roundoff.
fn exactly_symmetric(native: &Native) -> (Matrix<f64>, Vec<f64>) {
    let n = native.one.rows();
    let mut one = Matrix::zeros(n, n);
    for p in 0..n {
        for q in 0..n {
            one.set(
                p,
                q,
                0.5 * (native.one.get(p.max(q), p.min(q)) + native.one.get(p.min(q), p.max(q))),
            );
        }
    }
    let g = |p: usize, q: usize, t: usize, u: usize| native.two[((p * n + q) * n + t) * n + u];
    let symmetric = |p: usize, q: usize, t: usize, u: usize| {
        let (bra, ket) = ((p.max(q), p.min(q)), (t.max(u), t.min(u)));
        let ((p, q), (t, u)) = (bra.max(ket), bra.min(ket));
        (g(p, q, t, u)
            + g(q, p, t, u)
            + g(p, q, u, t)
            + g(q, p, u, t)
            + g(t, u, p, q)
            + g(u, t, p, q)
            + g(t, u, q, p)
            + g(u, t, q, p))
            / 8.
    };
    let mut two = vec![0.; n.pow(4)];
    for p in 0..n {
        for q in 0..n {
            for t in 0..n {
                for u in 0..n {
                    two[((p * n + q) * n + t) * n + u] = symmetric(p, q, t, u);
                }
            }
        }
    }
    (one, two)
}

fn lowest(ctx: &Ctx, matrix: &Matrix<f64>) -> f64 {
    qemicore_tensor::linalg::eigh(ctx, matrix).unwrap().0[0]
}

fn warned(r: &CalcResult) -> &ActiveSpaceInfo {
    assert_eq!(r.status, Status::Warn, "{:?}", r.error);
    r.resource.as_ref().unwrap().active_space.as_ref().unwrap()
}

/// What an open-shell window reports, whatever the route: the sector, the
/// absent diagnostic and its named omission, and a budget with no
/// active-space term. A window that leaves something outside says the
/// correlation there is unknown and is never called complete; a window of
/// every orbital and electron says nothing is truncated; neither is a number.
fn reported(case: &Case, r: &CalcResult, native: &Native) {
    let info = warned(r);
    let single = native.alpha - native.beta;
    let pairs = (case.electrons as usize - single) / 2;
    let everything = pairs == native.beta && case.orbitals as usize == native.one.rows();
    let omission = if everything {
        ACTIVE_SPACE_OPEN_SHELL_COMPLETE
    } else {
        ACTIVE_SPACE_OPEN_SHELL
    };
    assert_eq!(info.selection, "window");
    assert_eq!(info.electrons, case.electrons as usize);
    assert_eq!(info.orbitals, case.orbitals as usize);
    assert_eq!(info.core_orbitals, native.beta - pairs);
    assert_eq!(info.spin_electrons, Some([pairs + single, pairs]));
    assert_eq!(info.correlation_outside, None);
    assert_eq!(info.correlation_outside_omitted.as_deref(), Some(omission));
    assert!(info.bound.is_none() && info.correction.is_none());
    assert!(info.occupations.is_none() && info.entropies.is_none() && info.projections.is_none());
    let resource = r.resource.as_ref().unwrap();
    assert_eq!(resource.orbitals, info.orbitals);
    assert_eq!(resource.system_qubits, 2 * info.orbitals as u64);
    assert!(!resource.precision_is_dominant);
    let document = serde_json::to_value(r).unwrap();
    let block = &document["resource"]["active_space"];
    assert!(block["correlation_outside"].is_null(), "{block}");
    assert_eq!(block["spin_electrons"], json!([pairs + single, pairs]));
    assert_eq!(block["correlation_outside_omitted"], json!(omission));
    let budgets = std::iter::once(resource.budget.as_ref().unwrap()).chain(
        resource
            .encodings
            .iter()
            .map(|row| row.budget.as_ref().unwrap()),
    );
    for budget in budgets {
        assert!(
            budget
                .terms
                .iter()
                .all(|term| term.kind != TermKind::ActiveSpace),
            "an absent diagnostic is not a term"
        );
        // `named_once` admits no other active-space omission, so a truncated
        // window is not reported as complete, nor a complete one as unknown.
        named_once(&budget.omitted, omission);
        assert!(
            budget
                .omitted
                .iter()
                .all(|o| !o.contains("every orbital is active")),
            "the full-space wording promises an estimate this reference has none of"
        );
    }
    named_once(&resource.budget_omits, omission);
    assert!(resource.model.contains("unestimated, not zero"));
    for row in &resource.encodings {
        let offset = row.energy_offset.as_ref().unwrap();
        assert_eq!(offset.core_energy.to_bits(), info.core_energy.to_bits());
        assert_eq!(
            offset.nuclear_repulsion.to_bits(),
            native.constant.to_bits()
        );
    }
    if !case.ecp() {
        // The plan says what the job is, not what a closed-shell one would be.
        assert!(
            r.plan
                .rationale
                .contains("no active-space diagnostic exists for this reference")
        );
        assert!(!r.plan.rationale.contains("outside-MP2 heuristic"));
    }
    let report = qemicore_common::report::markdown::render(r).unwrap();
    assert!(report.contains("every singly occupied orbital is active"));
    if case.ecp() {
        assert!(
            report.contains(&format!("occupation `[{}, {}]`", pairs + single, pairs)),
            "the report names the sector"
        );
    }
}

/// `omitted` names the active-space omission `expected` exactly once, names no
/// other active-space omission, and repeats nothing: a list that says one
/// thing twice reads as two missing contributions.
fn named_once(omitted: &[String], expected: &str) {
    let truncation: Vec<&String> = omitted
        .iter()
        .filter(|o| o.starts_with(qemicore_resource::budget::ACTIVE_SPACE_OMISSION_PREFIX))
        .collect();
    assert_eq!(truncation, vec![expected], "{omitted:#?}");
    for (i, entry) in omitted.iter().enumerate() {
        assert!(!omitted[..i].contains(entry), "repeated: {entry}");
    }
}

/// The job's own partition, target-operator hash, frame hash and model text.
struct Binding {
    core: Vec<usize>,
    selected: Vec<usize>,
    occupation: [usize; 2],
    core_energy: f64,
    operator_hash: String,
    frame_hash: String,
    source_hash: String,
    full_hash_convention: &'static str,
    model: String,
    convention: String,
}

fn binding(case: &Case, r: &CalcResult) -> Binding {
    if case.ecp() {
        let e = r.ecp.as_ref().unwrap();
        let raw = e.resource.as_ref().unwrap();
        let a = raw.active.as_ref().unwrap();
        Binding {
            core: a.core.clone(),
            selected: a.selected.clone(),
            occupation: a.occupation,
            core_energy: a.core_energy,
            operator_hash: raw.operator_hash.clone(),
            frame_hash: a.selected_frame_hash.clone(),
            source_hash: a.source_operator_hash.clone(),
            full_hash_convention: ECP_OPEN,
            model: a.model.clone(),
            convention: e.plan.resource.as_ref().unwrap().convention.clone(),
        }
    } else {
        let x = r.x2c.as_ref().unwrap();
        let raw = x.resource.as_ref().unwrap();
        let a = raw.active.as_ref().unwrap();
        Binding {
            core: a.core.clone(),
            selected: a.selected.clone(),
            occupation: a.occupation,
            core_energy: a.core_energy,
            operator_hash: raw.operator_hash.clone(),
            frame_hash: a.selected_frame_hash.clone(),
            source_hash: a.source_operator_hash.clone(),
            full_hash_convention: X2C_OPEN,
            model: a.model.clone(),
            convention: x.plan.resource.as_ref().unwrap().convention.clone(),
        }
    }
}

/// Run one case and check it against the reference rebuilt beside it:
///
/// * class membership is by occupation — the highest doubly occupied
///   columns, every singly occupied one, the lowest virtual columns, in the
///   column order of the reference recomputed in the job's own convention;
/// * the operator the job encoded is, by hash, the library projection of the
///   recomputed full operator onto that partition, and that projection is the
///   contraction-by-contraction folding to roundoff;
/// * **the folded core energy, the high-spin determinant's energy in the
///   active operator and the nuclear or ion constant sum to the ROHF energy
///   the job reports.**
fn check(ctx: &Ctx, case: &Case) -> (CalcResult, Native, ActiveHamiltonian) {
    let (r, native, literal) = check_reference(ctx, case);
    // Selection changes nothing classical, and the source is the full job's.
    let mut full = case.spec();
    full.task.active_space = None;
    let full = execute(ctx, &full).unwrap();
    assert_eq!(full.status, Status::Warn, "{:?}", full.error);
    assert_eq!(r.energy, full.energy);
    assert_eq!(r.diag.iterations, full.diag.iterations);
    let full_hash = if case.ecp() {
        let e = full.ecp.as_ref().unwrap();
        e.resource.as_ref().unwrap().operator_hash.clone()
    } else {
        let x = full.x2c.as_ref().unwrap();
        x.resource.as_ref().unwrap().operator_hash.clone()
    };
    assert_eq!(binding(case, &r).source_hash, full_hash);
    assert_ne!(r.run.id, full.run.id);
    assert_eq!(ctx.memory().used(), 0);
    (r, native, literal)
}

/// Everything [`check`] establishes about the job against the recomputed
/// reference, without the second, full-space job.
fn check_reference(ctx: &Ctx, case: &Case) -> (CalcResult, Native, ActiveHamiltonian) {
    let r = execute(ctx, &case.spec()).unwrap();
    let native = native(ctx, case);
    reported(case, &r, &native);
    let info = warned(&r);
    let b = binding(case, &r);
    let n = native.one.rows();
    let single = native.alpha - native.beta;
    let pairs = (case.electrons as usize - single) / 2;
    let first = native.beta - pairs;
    assert_eq!(b.core, (0..first).collect::<Vec<_>>(), "{case:?}");
    assert_eq!(
        b.selected,
        (first..first + case.orbitals as usize).collect::<Vec<_>>()
    );
    assert!((native.beta..native.alpha).all(|open| b.selected.contains(&open)));
    assert_eq!(b.occupation, [pairs + single, pairs]);
    assert_eq!(b.convention, b.full_hash_convention);
    assert!(b.model.contains("every singly occupied orbital is active"));
    assert_eq!(b.core_energy.to_bits(), info.core_energy.to_bits());

    let window = active::window_open(
        native.beta,
        single,
        n,
        case.electrons as usize,
        case.orbitals as usize,
    )
    .unwrap();
    let target = active::hamiltonian(
        ctx,
        &native.one,
        &native.two,
        &Matrix::identity(n),
        &window.space,
    )
    .unwrap();
    assert_eq!(
        b.operator_hash,
        content_hash(
            &(
                target.one_body.as_slice(),
                &target.two_body,
                native.constant,
                target.core_energy,
                b.occupation
            ),
            b.full_hash_convention
        )
        .unwrap()
        .to_string(),
        "{case:?}: the encoded operator is the recomputed projection"
    );
    assert_eq!(
        b.frame_hash,
        content_hash(
            &(
                native.frame.rows(),
                native.frame.cols(),
                native.frame.as_slice()
            ),
            b.full_hash_convention
        )
        .unwrap()
        .to_string()
    );
    assert_eq!(target.core_energy.to_bits(), info.core_energy.to_bits());
    let literal = fold(&native, &b.core, &b.selected);
    assert!(
        max_difference(&literal, &target) < 1e-11,
        "{case:?}: folding differs by {:.2e}",
        max_difference(&literal, &target)
    );
    let lambda = qemicore_resource::hamiltonian::lambda(&literal.one_body, &literal.two_body)
        .unwrap()
        .total();
    assert!((r.resource.as_ref().unwrap().lambda - lambda).abs() < 1e-10);

    // The energy the job reports is the reference's, and the reference's is
    // the determinant's in the folded operator.
    assert_eq!(r.energy.total.to_bits(), native.energy.to_bits());
    let recomputed = native.constant
        + literal.core_energy
        + determinant_energy(&literal, b.occupation[0], b.occupation[1]);
    assert!(
        (recomputed - r.energy.total).abs() < 1e-9,
        "{case:?}: {recomputed:.12} vs ROHF {:.12}",
        r.energy.total
    );
    // And the unfolded full operator agrees, so the constant is counted once.
    let whole = ActiveHamiltonian {
        one_body: native.one.clone(),
        two_body: native.two.clone(),
        core_energy: 0.,
    };
    let unfolded = native.constant + determinant_energy(&whole, native.alpha, native.beta);
    assert!((unfolded - r.energy.total).abs() < 1e-9, "{case:?}");

    assert_eq!(ctx.memory().used(), 0);
    (r, native, literal)
}

#[test]
fn ecp_rohf_windows_reproduce_the_reference_energy_from_the_folded_operator() {
    let ctx = Ctx::new();
    // The open shell alone above a folded pair; a pair, the open shell and a
    // virtual with nothing folded; a triplet with no doubly occupied orbital.
    for case in [
        NAH_ANION,
        Case {
            electrons: 3,
            orbitals: 4,
            convention: "davidson",
            ..NAH_ANION
        },
        Case {
            charge: 0,
            mult: 3,
            electrons: 2,
            orbitals: 3,
            ..NAH_ANION
        },
    ] {
        let (r, ..) = check(&ctx, &case);
        let e = r.ecp.as_ref().unwrap();
        assert_eq!(
            e.plan.physical_electrons as usize,
            e.plan.alpha_electrons + e.plan.beta_electrons + 10
        );
        let report = qemicore_common::report::markdown::render(&r).unwrap();
        assert!(report.contains("Additional valence-core folding"));
    }
}

#[test]
fn x2c_rohf_windows_reproduce_the_reference_energy_from_the_folded_operator() {
    let ctx = Ctx::new();
    for case in [
        OH,
        Case {
            electrons: 5,
            orbitals: 4,
            convention: "davidson",
            ..OH
        },
        NH,
        Case {
            electrons: 2,
            orbitals: 2,
            convention: "roothaan",
            ..NH
        },
    ] {
        check(&ctx, &case);
    }
}

/// The folded core energy plus the lowest eigenvalue of the folded operator
/// over every determinant of its `(alpha, beta)` sector, built here by
/// operator application.
fn sector_ground(ctx: &Ctx, folded: &ActiveHamiltonian, [alpha, beta]: [usize; 2]) -> f64 {
    let m = folded.one_body.rows();
    let inside: Vec<usize> = (0..m).collect();
    let states = determinants(m, alpha, beta, &[], &inside);
    folded.core_energy
        + lowest(
            ctx,
            &hamiltonian_matrix(&folded.one_body, &folded.two_body, &states),
        )
}

/// How far the columns `set` of the frame `to` reach outside the same
/// columns of the frame `from`: the largest `|⟨p|q⟩|` over `q` in `set` and
/// `p` outside it, in the atomic-orbital overlap both frames are orthonormal
/// in. It is zero exactly when the two sets of columns span one subspace.
fn leak(from: &Native, to: &Native, set: &[usize]) -> f64 {
    let n = from.frame.cols();
    let between = from
        .frame
        .transpose()
        .matmul(&from.overlap)
        .unwrap()
        .matmul(&to.frame)
        .unwrap();
    // One metric and two orthonormal frames: the map between them is
    // orthogonal, or the number below would mean nothing.
    let metric = between.transpose().matmul(&between).unwrap();
    for p in 0..n {
        for q in 0..n {
            let identity = if p == q { 1. } else { 0. };
            assert!((metric.get(p, q) - identity).abs() < 1e-8, "({p}, {q})");
        }
    }
    let mut largest = 0.0_f64;
    for p in (0..n).filter(|p| !set.contains(p)) {
        for &q in set {
            largest = largest.max(between.get(p, q).abs());
        }
    }
    largest
}

/// The figures the manual quotes for hydroxyl's windows under the two
/// conventions, so that it cannot drift from what the two jobs return:
/// `lambda` under Roothaan and Davidson, and the distance between the two
/// in-sector ground energies.
fn quoted_in_the_manual(case: &Case, [roothaan, davidson]: [f64; 2], ground: f64) {
    let quoted = |r: f64, d: f64| (roothaan - r).abs() < 5e-4 && (davidson - d).abs() < 5e-4;
    match (
        case.basis,
        case.method,
        case.mult,
        case.electrons,
        case.orbitals,
    ) {
        ("6-31G", "X2C-ROHF", 2, 3, 4) => {
            assert!(quoted(40.2498, 41.6716), "{case:?}");
            assert!((ground - 1.6e-3).abs() < 5e-5, "{ground:.4e}");
        }
        ("6-31G", "X2C-ROHF", 2, 1, 7) => assert!(quoted(106.638, 107.663), "{case:?}"),
        ("STO-3G", "X2C-ROHF", 2, 5, 4) => assert!(quoted(55.3212, 55.3212), "{case:?}"),
        _ => {}
    }
}

/// **The reference does not depend on the effective-Fock convention; the
/// orbitals inside the virtual class do, and with them a window that splits
/// it.** Roothaan and Davidson put the same averaged operator in the doubly
/// occupied block of the effective Fock operator and different ones in the
/// open and the virtual block (the average against `F_α`), so the same ROHF
/// state comes with the same doubly occupied orbitals and different virtual
/// ones. Every singly occupied orbital is in every window, so the open block
/// is never split. Class membership is by occupation and is the same under
/// both; "the lowest virtual" is not.
///
/// For each window both conventions pass every check of [`check_reference`]
/// (the job's operator is the recomputed projection in *its* convention, and
/// returns the ROHF energy), the ROHF energies agree, the partition is the
/// same by index, and the two are different jobs. Whether the folded and
/// active *subspaces* are the same is then measured, not assumed: [`leak`]
/// between the two recomputed frames. With the sector's ground energy from
/// the determinant matrix built in this file:
///
/// * the folded core is doubly occupied orbitals alone and is the same
///   subspace, with the same energy, for every window;
/// * a window that takes the virtual class whole or not at all spans the
///   same subspaces and has the same ground energy, however it splits the
///   doubly occupied class: in a minimal basis, with one virtual orbital,
///   that is every window;
/// * a window that keeps two of hydroxyl's six 6-31G virtual orbitals spans
///   a different active subspace under the other convention: a different
///   norm and ground energy.
///
/// The norm is not a property of the subspace: the window of every virtual
/// orbital has one ground energy and two norms.
///
/// Until 2026-11-30 `Convention::Davidson` put `F_β` in the doubly occupied
/// block; a window splitting that class then moved too, and hydroxyl in
/// STO-3G showed it.
#[test]
fn a_window_that_splits_a_class_follows_the_rohf_convention() {
    let ctx = Ctx::new();
    let window = |case: Case, electrons, orbitals| Case {
        electrons,
        orbitals,
        ..case
    };
    for (case, splits, moves) in [
        // Two of hydroxyl's three σ pairs folded, the third and the π pair
        // kept: the doubly occupied class is split, and is the same orbitals.
        (window(OH, 5, 4), true, false),
        // Two of imidogen's three pairs folded.
        (window(NH, 4, 4), true, false),
        // Hydroxyl's three σ pairs folded and the π pair kept.
        (window(OH, 3, 3), true, false),
        // Every pair folded and the one virtual kept; nothing folded at all.
        (window(OH, 1, 2), false, false),
        (window(OH, 9, 6), false, false),
        (window(NH, 2, 3), false, false),
        // 6-31G: the π pair, the open orbital and the two lowest virtuals.
        (window(OH_DZ, 3, 4), true, true),
        // 6-31G: the open orbital and every virtual.
        (window(OH_DZ, 1, 7), false, false),
    ] {
        let run = |convention: &'static str| {
            let case = Case { convention, ..case };
            let (r, native, folded) = check_reference(&ctx, &case);
            let b = binding(&case, &r);
            let ground = sector_ground(&ctx, &folded, b.occupation);
            let canonical = canonical_spec(&case.spec()).unwrap();
            assert_eq!(
                canonical.engine.rohf_convention.as_deref(),
                Some(convention),
                "the convention is in the canonical job"
            );
            (r, native, b, ground)
        };
        let (roothaan, r_native, rb, r_ground) = run("roothaan");
        let (davidson, d_native, db, d_ground) = run("davidson");
        // One reference, one partition by index, two jobs.
        assert!(
            (roothaan.energy.total - davidson.energy.total).abs() < 1e-9,
            "{case:?}: ROHF {:.12} vs {:.12}",
            roothaan.energy.total,
            davidson.energy.total
        );
        assert_eq!((&rb.core, &rb.selected), (&db.core, &db.selected));
        assert_eq!(rb.occupation, db.occupation);
        assert_ne!(roothaan.run.id, davidson.run.id, "{case:?}");
        // The classes themselves are the same subspaces under both.
        let n = r_native.one.rows();
        let double: Vec<usize> = (0..r_native.beta).collect();
        let virtual_: Vec<usize> = (r_native.alpha..n).collect();
        for class in [&double, &virtual_] {
            assert!(leak(&r_native, &d_native, class) < 1e-6, "{case:?}");
        }
        assert_eq!(
            splits,
            (!rb.core.is_empty() && rb.core.len() < double.len())
                || virtual_.iter().any(|v| rb.selected.contains(v))
                    && virtual_.iter().any(|v| !rb.selected.contains(v)),
            "{case:?}"
        );
        let splits_virtual = virtual_.iter().any(|v| rb.selected.contains(v))
            && virtual_.iter().any(|v| !rb.selected.contains(v));

        let folded = leak(&r_native, &d_native, &rb.core);
        let moved = folded.max(leak(&r_native, &d_native, &rb.selected));
        let lambda = |r: &CalcResult| r.resource.as_ref().unwrap().lambda;
        let core = (rb.core_energy - db.core_energy).abs();
        let ground = (r_ground - d_ground).abs();
        let norm = (lambda(&roothaan) - lambda(&davidson)).abs();
        assert!(
            splits_virtual || !moves,
            "only a split of the virtual class can move a subspace"
        );
        // The folded core is doubly occupied orbitals, the same under both.
        assert!(folded < 1e-6, "{case:?}: cores differ by {folded:.2e}");
        assert!(core < 1e-8, "{case:?}: core energies differ by {core:.2e}");
        if moves {
            assert!(moved > 1e-3, "{case:?}: subspaces differ by {moved:.2e}");
            assert_ne!(rb.operator_hash, db.operator_hash, "{case:?}");
            assert_ne!(rb.frame_hash, db.frame_hash, "{case:?}");
            assert!(norm > 1e-4, "{case:?}: norms differ by {norm:.2e}");
            assert!(
                ground > 1e-6,
                "{case:?}: ground energies differ by {ground:.2e}"
            );
        } else {
            assert!(moved < 1e-6, "{case:?}: subspaces differ by {moved:.2e}");
            assert!(
                ground < 1e-8,
                "{case:?}: ground energies differ by {ground:.2e}"
            );
        }
        // The norm belongs to the orbitals, not to the subspace: with the
        // virtual class kept whole its orbitals still rotate among
        // themselves, and the same operator has a different norm. In a
        // minimal basis there is one virtual orbital and nothing to rotate.
        let rotates = virtual_.iter().filter(|v| rb.selected.contains(v)).count() > 1;
        if !moves {
            assert_eq!(norm > 1e-4, rotates, "{case:?}: norms differ by {norm:.2e}");
        }
        quoted_in_the_manual(&case, [lambda(&roothaan), lambda(&davidson)], ground);
        assert_eq!(ctx.memory().used(), 0);
    }
}

/// **Exact diagonalization in the `(alpha, beta)` sector.** For the hydroxyl
/// doublet and the imidogen triplet, the lowest eigenvalue of the folded
/// active operator in its sector, plus the folded core energy, is the lowest
/// eigenvalue of the *unfolded* full operator over the determinants that
/// doubly occupy the core and leave the discarded virtuals empty. Both
/// matrices are built here by operator application; the library's CASCI in
/// the same sector agrees with the first, and the enclosed determinant
/// assembly of `qemicore-resource` agrees with the ROHF determinant's energy.
#[test]
fn the_folded_operator_has_the_spectrum_of_the_restricted_full_operator_in_its_sector() {
    use qemicore_resource::budget::active_subspace::determinants as enclosed;
    let ctx = Ctx::new();
    for case in [
        OH,
        Case {
            electrons: 5,
            orbitals: 4,
            ..OH
        },
        NH,
    ] {
        let (r, native, literal) = check(&ctx, &case);
        let b = binding(&case, &r);
        let n = native.one.rows();
        let m = literal.one_body.rows();
        let [alpha, beta] = b.occupation;

        let inside: Vec<usize> = (0..m).collect();
        let active_states = determinants(m, alpha, beta, &[], &inside);
        let active_energy = lowest(
            &ctx,
            &hamiltonian_matrix(&literal.one_body, &literal.two_body, &active_states),
        );
        let full_states = determinants(n, native.alpha, native.beta, &b.core, &b.selected);
        assert_eq!(full_states.len(), active_states.len());
        assert!(active_states.len() > 1, "{case:?}: a one-determinant space");
        let restricted = lowest(
            &ctx,
            &hamiltonian_matrix(&native.one, &native.two, &full_states),
        );
        assert!(
            (literal.core_energy + active_energy - restricted).abs() < 1e-10,
            "{case:?}: folded {:.12} vs restricted full {restricted:.12}",
            literal.core_energy + active_energy
        );
        // Correlation inside the window lowers the energy below the
        // determinant, and never below the full-sector ground state.
        let determinant = determinant_energy(&literal, alpha, beta);
        assert!(active_energy <= determinant + 1e-12, "{case:?}");
        let everything: Vec<usize> = (0..n).collect();
        let all_states = determinants(n, native.alpha, native.beta, &[], &everything);
        let exact = lowest(
            &ctx,
            &hamiltonian_matrix(&native.one, &native.two, &all_states),
        );
        assert!(exact <= restricted + 1e-12, "{case:?}");

        // The library's CASCI, in the sector the job recorded.
        let casci =
            qemicore_corr::casci::run(&ctx, &literal, qemicore_corr::casci::Sector { alpha, beta })
                .unwrap();
        assert!(
            (casci.active_energy - active_energy).abs() < 1e-10,
            "{case:?}"
        );
        assert!((casci.energy - restricted).abs() < 1e-10, "{case:?}");

        // The enclosed assembly evaluates the ROHF determinant in the unfolded
        // operator; the trial is the one determinant.
        let (one, two) = exactly_symmetric(&native);
        let mask = |orbitals: &[usize]| orbitals.iter().fold(0_u32, |m, &p| m | 1 << p);
        let reference = (0..native.alpha).fold(0_u64, |s, p| s | 1 << (2 * p))
            | (0..native.beta).fold(0_u64, |s, p| s | 1 << (2 * p + 1));
        let mut trial = vec![0.; full_states.len()];
        trial[full_states.binary_search(&reference).unwrap()] = 1.;
        let evidence = enclosed::run(
            &ctx,
            &one,
            &two,
            enclosed::Sector {
                alpha: native.alpha,
                beta: native.beta,
            },
            enclosed::Space {
                core: mask(&b.core),
                active: mask(&b.selected),
            },
            &trial,
        )
        .unwrap();
        assert_eq!(evidence.dimensions(), (all_states.len(), full_states.len()));
        let upper = native.constant + evidence.trial_energy_upper_ha();
        assert!(
            upper >= r.energy.total - 1e-10 && upper - r.energy.total < 1e-9,
            "{case:?}: enclosed determinant energy {upper:.12} vs ROHF {:.12}",
            r.energy.total
        );
        // The loss the window leaves is a bound from the same assembly; the
        // job reports none, and this is why it may not report zero.
        assert!(evidence.loss_upper_ha() >= restricted - exact - 1e-10);
        assert_eq!(ctx.memory().used(), 0);
    }
}

/// With every orbital and every electron in the window nothing is folded and
/// the target is the full-space operator: the same norm, queries, ranks and
/// logical costs as the job that selects nothing, on both routes.
#[test]
fn a_window_of_everything_is_the_full_space_job() {
    let ctx = Ctx::new();
    for (case, electrons, orbitals) in [(NAH_ANION, 3, 10), (OH, 9, 6)] {
        let case = Case {
            electrons,
            orbitals,
            ..case
        };
        let selected = execute(&ctx, &case.spec()).unwrap();
        let info = warned(&selected);
        assert_eq!(info.core_orbitals, 0);
        assert_eq!(info.core_energy.to_bits(), 0.0_f64.to_bits());
        // Nothing is outside, and still no diagnostic was computed: absent,
        // with a reason that says nothing is truncated instead of "unknown".
        assert_eq!(info.correlation_outside, None);
        assert_eq!(
            info.correlation_outside_omitted.as_deref(),
            Some(ACTIVE_SPACE_OPEN_SHELL_COMPLETE)
        );
        let resource = selected.resource.as_ref().unwrap();
        let budgets = std::iter::once(resource.budget.as_ref().unwrap()).chain(
            resource
                .encodings
                .iter()
                .map(|row| row.budget.as_ref().unwrap()),
        );
        for budget in budgets {
            assert!(
                budget
                    .terms
                    .iter()
                    .all(|term| term.kind != TermKind::ActiveSpace),
                "not computed is not a zero-width term"
            );
            named_once(&budget.omitted, ACTIVE_SPACE_OPEN_SHELL_COMPLETE);
            // Neither "unknown" nor the full-space promise of an MP2 estimate.
            assert!(budget.omitted.iter().all(
                |o| !o.contains("unknown, not zero") && !o.contains("every orbital is active")
            ));
        }
        named_once(&resource.budget_omits, ACTIVE_SPACE_OPEN_SHELL_COMPLETE);
        let mut full = case.spec();
        full.task.active_space = None;
        let full = execute(&ctx, &full).unwrap();
        assert_eq!(full.status, Status::Warn, "{:?}", full.error);
        let (a, b) = (
            selected.resource.as_ref().unwrap(),
            full.resource.as_ref().unwrap(),
        );
        assert!(b.active_space.is_none());
        assert_eq!(a.orbitals, b.orbitals);
        assert_eq!(a.lambda.to_bits(), b.lambda.to_bits());
        assert_eq!(a.lambda_one_body.to_bits(), b.lambda_one_body.to_bits());
        assert_eq!(a.lambda_two_body.to_bits(), b.lambda_two_body.to_bits());
        assert_eq!(a.queries.to_bits(), b.queries.to_bits());
        assert_eq!(a.code_distance, b.code_distance);
        assert_eq!(a.physical_qubits, b.physical_qubits);
        assert_eq!(a.encodings.len(), b.encodings.len());
        for (x, y) in a.encodings.iter().zip(&b.encodings) {
            assert_eq!(x.toffolis, y.toffolis);
            assert_eq!(x.logical_qubits, y.logical_qubits);
            assert_eq!(x.rank, y.rank);
            assert_eq!(x.lambda.to_bits(), y.lambda.to_bits());
        }
        if case.ecp() {
            let (x, y) = (
                selected.ecp.as_ref().unwrap().resource.as_ref().unwrap(),
                full.ecp.as_ref().unwrap().resource.as_ref().unwrap(),
            );
            assert_eq!(x.factors_hash, y.factors_hash);
            assert_eq!(x.rank, y.rank);
            assert_eq!(x.active.as_ref().unwrap().occupation, [2, 1]);
        } else {
            let (x, y) = (
                selected.x2c.as_ref().unwrap().resource.as_ref().unwrap(),
                full.x2c.as_ref().unwrap().resource.as_ref().unwrap(),
            );
            assert_eq!(x.factors_hash, y.factors_hash);
            assert_eq!(x.rank, y.rank);
            assert_eq!(x.active.as_ref().unwrap().occupation, [5, 4]);
        }
        assert_eq!(selected.energy, full.energy);
        assert_ne!(selected.run.id, full.run.id);
    }
}

/// Refused at canonicalization with the request path as the field (the route
/// puts `ecp.` or `x2c.` before it) and a message that names the reason.
fn refused(spec: &JobSpec, field: &str, said: &str) {
    let error = canonical_spec(spec).expect_err(said);
    assert!(
        matches!(&error, qemicore_common::QError::InvalidInput { field: f, message }
            if f.ends_with(field) && message.contains(said)),
        "expected {field}: ...{said}...; got {error}"
    );
    // Whether the refusal surfaces as an error or as a failed document,
    // nothing of a resource estimate is published.
    if let Ok(result) = execute(&Ctx::new(), spec) {
        assert_eq!(result.status, Status::Fail);
        assert!(result.resource.is_none() && result.ecp.is_none() && result.x2c.is_none());
    }
}

/// The diagnostics and the enclosed construction, none of which an
/// open-shell window has. `patched` is the window with `task.active_space`
/// keys replaced.
fn diagnostics_are_refused(patched: &dyn Fn(serde_json::Value) -> JobSpec) {
    for (diagnostic, said) in [
        ("mp2", "defined for a closed-shell reference only"),
        (
            "nevpt2",
            "SC-NEVPT2 diagnostic is not implemented for an open-shell",
        ),
        // The shared enclosed resolver refuses first, naming this route's
        // closed-shell methods and not the ordinary route's.
        (
            "enclosed",
            "ECP-RHF/RKS or X2C-RHF/RKS on these routes); neither is implemented for an ECP-ROHF or X2C-ROHF window",
        ),
        ("unknown", "takes no diagnostic"),
    ] {
        refused(
            &patched(json!({"diagnostic": diagnostic})),
            "task.active_space.diagnostic",
            said,
        );
    }
    // The enclosed construction exists only with its comparison, and the
    // comparison only for a closed shell: the shared resolver says both.
    refused(
        &patched(json!({"construction": "enclosed-hermitian"})),
        "task.active_space.diagnostic",
        "enclosed-hermitian requires diagnostic=enclosed",
    );
    refused(
        &patched(json!({"construction": "enclosed-hermitian", "diagnostic": "enclosed"})),
        "task.active_space.diagnostic",
        "enclosed-hermitian construction require a closed-shell restricted reference",
    );
    // No refusal here sends the reader to methods of another route.
    for patch in [
        json!({"diagnostic": "enclosed"}),
        json!({"construction": "enclosed-hermitian", "diagnostic": "enclosed"}),
    ] {
        let message = canonical_spec(&patched(patch)).unwrap_err().to_string();
        assert!(!message.contains("HF/RHF/MP2"), "{message}");
    }
}

/// Every combination an open-shell window does not have is refused by field
/// and by name, and nothing is published.
#[test]
fn unsupported_open_shell_selections_are_refused_by_name() {
    for case in [NAH_ANION, OH] {
        let base = case.spec();
        let patched = |patch: serde_json::Value| -> JobSpec {
            let mut v = serde_json::to_value(&base).unwrap();
            for (key, value) in patch.as_object().unwrap() {
                v["task"]["active_space"][key] = value.clone();
            }
            serde_json::from_value(v).unwrap()
        };
        for selection in ["natural", "entropy", "avas"] {
            refused(
                &patched(json!({"selection": selection})),
                "task.active_space.selection",
                "window selection only",
            );
        }
        diagnostics_are_refused(&patched);
        // A doublet's window holds its unpaired electron and whole pairs.
        for (electrons, orbitals) in [(2, 2), (0, 2), (1, 1), (1, 33)] {
            let bad = patched(json!({"electrons": electrons, "orbitals": orbitals}));
            let error = canonical_spec(&bad).expect_err("size");
            assert!(
                matches!(&error, qemicore_common::QError::InvalidInput { field, .. }
                    if field.ends_with("task.active_space")),
                "({electrons}, {orbitals}): {error}"
            );
        }
        // More electrons than the reference, and a window past the basis,
        // are found against the actual occupation at planning.
        for (electrons, orbitals) in [(11, 12), (1, 32)] {
            let bad = patched(json!({"electrons": electrons, "orbitals": orbitals}));
            assert!(
                plan_with_ctx(&Ctx::new(), &bad).is_err(),
                "({electrons}, {orbitals})"
            );
        }
        // Two spin frames have no single core to fold.
        for family in ["UHF", "UKS"] {
            let mut v = serde_json::to_value(&base).unwrap();
            let route = if case.ecp() { "ECP" } else { "X2C" };
            v["method"]["method"] = json!(format!("{route}-{family}"));
            if family == "UKS" {
                v["method"]["functional"] = json!("PBE0");
                v["engine"]["grid"] = json!({"radial": 12, "angular_degree": 9, "prune": false});
            }
            v["engine"]
                .as_object_mut()
                .unwrap()
                .remove("rohf_convention");
            let bad: JobSpec = serde_json::from_value(v).unwrap();
            let error = canonical_spec(&bad).expect_err("unrestricted");
            assert!(
                error.to_string().contains("two spin frames"),
                "{family}: {error}"
            );
        }
        // A closed shell through ROHF would lose the diagnostic it has.
        let mut closed = base.clone();
        closed.mol.mult = 1;
        closed.mol.charge = case.charge + 1;
        closed.task.active_space.as_mut().unwrap().electrons = 2;
        let error = canonical_spec(&closed).expect_err("closed shell");
        assert!(
            error
                .to_string()
                .contains("requires an open-shell reference"),
            "{error}"
        );
    }
    // The ordinary all-electron route is unchanged: no open-shell selection.
    let ordinary: JobSpec = serde_json::from_value(json!({
        "mol": {"geom": "O 0 0 0\nH 0 0 0.97", "mult": 2},
        "method": {"method": "ROHF", "basis": "STO-3G"},
        "task": {"prop": "resource", "active_space": {"electrons": 3, "orbitals": 3}}}))
    .unwrap();
    let result = execute(&Ctx::new(), &ordinary).unwrap();
    assert_eq!(result.status, Status::Fail);
    assert_eq!(result.error.unwrap().code(), "UNSUPPORTED");
    assert!(result.resource.is_none());
}

/// Bitwise identity at one, two and eight workers, and the same request
/// spelled two ways is one job.
#[test]
fn open_shell_windows_repeat_bitwise_across_workers_and_spellings() {
    for case in [NAH_ANION, NH] {
        let spec = case.spec();
        let ctx = Ctx::new();
        let first = execute(&ctx, &spec).unwrap();
        warned(&first);
        let bytes = |r: &CalcResult| {
            (
                serde_json::to_vec(&r.resource).unwrap(),
                serde_json::to_vec(&r.ecp).unwrap(),
                serde_json::to_vec(&r.x2c).unwrap(),
                r.energy.total.to_bits(),
            )
        };
        for workers in [1, 2, 8] {
            let repeated = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| execute(&ctx, &spec).unwrap());
            assert_eq!(bytes(&repeated), bytes(&first), "{case:?}/{workers}");
            assert_eq!(repeated.run.id, first.run.id);
        }
        let mut alias = spec.clone();
        alias.method.method = case.method.to_lowercase();
        alias.task.prop = "RESOURCE".into();
        let a = alias.task.active_space.as_mut().unwrap();
        a.selection = Some("WINDOW".into());
        a.construction = Some("legacy".into());
        let canonical = canonical_spec(&spec).unwrap();
        assert_eq!(canonical_spec(&alias).unwrap(), canonical);
        assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
        assert_eq!(
            canonical
                .task
                .active_space
                .as_ref()
                .unwrap()
                .selection
                .as_deref(),
            Some("window")
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

/// A stored open-shell document is reused only when the recomputation agrees
/// with all of it: the sector, the partition, the absent diagnostic and the
/// omission. A zero written where nothing was computed is not reused.
#[test]
fn open_shell_cache_replay_binds_the_sector_and_the_absent_diagnostic() {
    use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore, Verification};
    for case in [NAH_ANION, NH] {
        let route = if case.ecp() { "ecp" } else { "x2c" };
        let ctx = Ctx::new();
        let spec = case.spec();
        let key = CacheKey::of(&spec).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        let clean = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
        warned(&clean);
        assert!(!clean.run.cached);
        let again = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
        assert!(again.run.cached, "{case:?}");
        assert_eq!(again.resource, clean.resource);
        let document = serde_json::to_value(&clean).unwrap();
        for (path, value) in [
            (
                "/resource/active_space/correlation_outside".to_string(),
                json!(0.),
            ),
            (
                "/resource/active_space/spin_electrons/0".to_string(),
                json!(7),
            ),
            (
                "/resource/active_space/correlation_outside_omitted".to_string(),
                json!("active-space truncation — zero"),
            ),
            // The other reason this build names, which is false of this window.
            (
                "/resource/active_space/correlation_outside_omitted".to_string(),
                json!(ACTIVE_SPACE_OPEN_SHELL_COMPLETE),
            ),
            (format!("/{route}/resource/active/occupation/1"), json!(7)),
            (format!("/{route}/resource/active/selected/0"), json!(9)),
            (format!("/{route}/resource/active/core_energy"), json!(99.)),
        ] {
            let mut bad = document.clone();
            *bad.pointer_mut(&path).unwrap() = value;
            db.record(&key, &serde_json::from_value(bad).unwrap(), None)
                .unwrap();
            let fresh = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
            warned(&fresh);
            assert!(!fresh.run.cached, "{case:?}{path}");
            assert_eq!(fresh.resource, clean.resource);
            assert_eq!(fresh.ecp, clean.ecp);
            assert_eq!(fresh.x2c, clean.x2c);
        }
        let mut bad = clean.clone();
        bad.resource
            .as_mut()
            .unwrap()
            .active_space
            .as_mut()
            .unwrap()
            .correlation_outside = Some(0.);
        db.record(&key, &bad, None).unwrap();
        let audit =
            store::execute_cached_verified(&ctx, &spec, &mut db, Verification::default()).unwrap();
        assert_eq!(
            audit.cache_audit.unwrap().outcome,
            qemicore_common::schema::cache::AuditOutcome::Mismatch
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

/// The planned memory admits the job exactly, one byte less refuses it before
/// anything is published, and a cancelled selection publishes nothing.
#[test]
fn open_shell_selection_is_admitted_before_scf_and_cancels_cleanly() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    struct Watch {
        root: Ctx,
        fired: AtomicBool,
    }
    impl ProgressSink for Watch {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("resource/active") && matches!(p.detail, Detail::Enter) {
                self.fired.store(true, Ordering::SeqCst);
                self.root.cancel_token().cancel();
            }
        }
    }
    for case in [NAH_ANION, OH] {
        let spec = case.spec();
        let bytes = plan_with_ctx(&Ctx::new(), &spec)
            .unwrap()
            .memory
            .required_bytes;
        let mut full = spec.clone();
        full.task.active_space = None;
        assert!(
            bytes
                > plan_with_ctx(&Ctx::new(), &full)
                    .unwrap()
                    .memory
                    .required_bytes
        );
        let exact = Ctx::new().with_memory_limit(bytes);
        warned(&execute(&exact, &spec).unwrap());
        assert_eq!(exact.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(bytes - 1);
        let failed = execute(&short, &spec).unwrap();
        assert_eq!(failed.error.unwrap().code(), "MEM_EXCEEDED");
        assert!(failed.resource.is_none() && failed.ecp.is_none());
        assert_eq!(short.memory().used(), 0);

        let root = Ctx::new();
        let watch = Arc::new(Watch {
            root: root.clone(),
            fired: AtomicBool::new(false),
        });
        let ctx = root.with_progress(watch.clone());
        let cancelled = execute(&ctx, &spec).unwrap();
        assert!(watch.fired.load(Ordering::SeqCst), "{case:?}");
        assert_eq!(cancelled.error.unwrap().code(), "CANCELLED");
        assert!(cancelled.resource.is_none());
        assert_eq!(ctx.memory().used(), 0);
    }
}

/// **A closed-shell document is byte for byte what it was.** The two new
/// fields are absent from it, the diagnostic is still a number in the same
/// place, a document written before the fields existed reads and writes back
/// unchanged, and the example jobs keep the run ids they had.
#[test]
fn closed_shell_documents_and_identities_are_unchanged() {
    // An `active_space` block exactly as written before this change.
    let legacy = r#"{"electrons":2,"orbitals":4,"core_orbitals":3,"selection":"window","core_energy":-15.339123765700618,"correlation_outside":-0.034079463906867176}"#;
    let parsed: ActiveSpaceInfo = serde_json::from_str(legacy).unwrap();
    assert_eq!(parsed.correlation_outside, Some(-0.034_079_463_906_867_176));
    assert_eq!(parsed.spin_electrons, None);
    assert_eq!(parsed.correlation_outside_omitted, None);
    assert_eq!(serde_json::to_string(&parsed).unwrap(), legacy);
    let natural = r#"{"electrons":2,"orbitals":3,"core_orbitals":1,"selection":"natural","core_energy":-7.793890301661257,"occupations":[1.9,0.1,0.0],"correlation_outside":-0.012089777134788064,"threshold":0.1}"#;
    let parsed: ActiveSpaceInfo = serde_json::from_str(natural).unwrap();
    assert_eq!(serde_json::to_string(&parsed).unwrap(), natural);
    // The hash a report is bound by is the hash of that same document.
    let value: serde_json::Value = serde_json::from_str(legacy).unwrap();
    assert_eq!(
        content_hash(&parsed_legacy(legacy), "x").unwrap(),
        content_hash(&value, "x").unwrap()
    );

    let ctx = Ctx::new();
    for (example, id, convention) in [
        (
            include_str!("../../doc/examples/ecp-nacl-active-resource.json"),
            "44f24e31",
            "native-paired-restricted-active-resource/1",
        ),
        (
            include_str!("../../doc/examples/x2c-lih-active-resource.json"),
            "3afddebb",
            "native-sf-x2c-1e-restricted-active-resource/1",
        ),
    ] {
        let spec = JobSpec::from_json(example).unwrap();
        let r = execute(&ctx, &spec).unwrap();
        let info = warned(&r);
        assert_eq!(r.run.id, id, "a closed-shell job identity moved");
        assert!(info.correlation_outside.is_some_and(f64::is_finite));
        let text = serde_json::to_string(&r).unwrap();
        assert!(!text.contains("spin_electrons"));
        assert!(!text.contains("correlation_outside_omitted"));
        assert!(!text.contains(ACTIVE_SPACE_OPEN_SHELL));
        let document = serde_json::to_value(&r).unwrap();
        let block = document["resource"]["active_space"].as_object().unwrap();
        assert!(block["correlation_outside"].is_f64());
        assert!(
            block.keys().all(|k| LEGACY_KEYS.contains(&k.as_str())),
            "{:?}",
            block.keys().collect::<Vec<_>>()
        );
        let plan_convention = document
            .pointer("/ecp/plan/resource/convention")
            .or_else(|| document.pointer("/x2c/plan/resource/convention"))
            .unwrap();
        assert_eq!(plan_convention, convention);
        // Reading the document back and writing it again changes nothing.
        let back: CalcResult = serde_json::from_str(&text).unwrap();
        assert_eq!(serde_json::to_string(&back).unwrap(), text);
        let budget = r.resource.as_ref().unwrap().budget.as_ref().unwrap();
        assert_eq!(
            budget
                .terms
                .iter()
                .filter(|t| t.kind == TermKind::ActiveSpace)
                .count(),
            1
        );
    }
}

/// Every key an `active_space` block could carry before this change.
const LEGACY_KEYS: [&str; 12] = [
    "bound",
    "correction",
    "electrons",
    "orbitals",
    "core_orbitals",
    "selection",
    "core_energy",
    "occupations",
    "correlation_outside",
    "atomic_orbitals",
    "threshold",
    "entropies",
];

fn parsed_legacy(text: &str) -> ActiveSpaceInfo {
    serde_json::from_str(text).unwrap()
}

// Iron monochloride sextet: fourteen alpha and nine beta valence electrons
// in the LANL2DZ pair, five singly occupied orbitals.
const FECL: Case = Case {
    method: "ECP-ROHF",
    geom: "Fe 0 0 0\nCl 0 0 2.38",
    basis: "LANL2DZ",
    charge: 0,
    mult: 6,
    electrons: 7,
    orbitals: 7,
    convention: "davidson",
};

/// **A transition-metal open shell.** The FeCl sextet example keeps its five
/// singly occupied orbitals with one pair below and one virtual above, folds
/// eight doubly occupied valence orbitals, and its folded operator returns
/// the ROHF energy of the job — the same checks as the small cases, on the
/// reference this slice exists for.
#[test]
fn the_iron_chloride_sextet_window_reproduces_its_rohf_energy() {
    let ctx = Ctx::new();
    let example = include_str!("../../doc/examples/ecp-fecl-rohf-active-resource.json");
    assert_eq!(
        canonical_spec(&JobSpec::from_json(example).unwrap()).unwrap(),
        canonical_spec(&FECL.spec()).unwrap()
    );
    let (r, native, _) = check_reference(&ctx, &FECL);
    assert_eq!((native.alpha, native.beta), (14, 9));
    let b = binding(&FECL, &r);
    assert_eq!(b.core, (0..8).collect::<Vec<_>>());
    assert_eq!(b.selected, (8..15).collect::<Vec<_>>());
    assert_eq!(b.occupation, [6, 1]);
    assert_eq!(warned(&r).spin_electrons, Some([6, 1]));
    assert_eq!(r.ecp.as_ref().unwrap().plan.removed_core_electrons, 20);
}

/// The two example requests are the first cases of this file, spelled out:
/// the same canonical jobs, so everything checked above is checked of them,
/// and they run to the documented report.
#[test]
fn the_examples_are_the_tested_open_shell_windows() {
    let ctx = Ctx::new();
    for (example, case) in [
        (
            include_str!("../../doc/examples/ecp-nah-rohf-active-resource.json"),
            NAH_ANION,
        ),
        (
            include_str!("../../doc/examples/x2c-oh-rohf-active-resource.json"),
            OH,
        ),
    ] {
        let spec = JobSpec::from_json(example).unwrap();
        assert_eq!(
            canonical_spec(&spec).unwrap(),
            canonical_spec(&case.spec()).unwrap(),
            "{case:?}"
        );
        let r = execute(&ctx, &spec).unwrap();
        let info = warned(&r);
        assert_eq!(info.correlation_outside, None);
        assert_eq!(info.spin_electrons.map(|[a, b]| a - b), Some(1));
        assert_eq!(
            binding(&case, &r).convention,
            if case.ecp() { ECP_OPEN } else { X2C_OPEN }
        );
    }
}

#[test]
fn capabilities_name_the_open_shell_window_and_what_it_omits() {
    let caps = qemicore_workflow::capabilities::capabilities_document().unwrap();
    for (route, method, convention) in
        [("ecp", "ECP-ROHF", ECP_OPEN), ("x2c", "X2C-ROHF", X2C_OPEN)]
    {
        let block = &caps[route]["resource"]["active_space"];
        let open = &block["open_shell"];
        assert_eq!(open["methods"], json!([method]), "{route}");
        assert_eq!(open["selections"], json!(["window"]));
        assert_eq!(open["convention"], convention);
        assert_eq!(open["diagnostic"], json!(null));
        assert_eq!(open["diagnostic_omission"], ACTIVE_SPACE_OPEN_SHELL);
        assert_eq!(
            open["diagnostic_omission_when_nothing_is_outside"],
            ACTIVE_SPACE_OPEN_SHELL_COMPLETE
        );
        // The window is not claimed to be independent of the convention.
        for key in ["frame", "partition", "convention_dependence"] {
            let text = open[key].as_str().unwrap();
            assert!(text.contains("engine.rohf_convention"), "{route}.{key}");
            assert!(!text.contains("never by"), "{route}.{key}");
        }
        let model = open["uncertainty_omission"].as_str().unwrap();
        assert!(model.contains("depend on engine.rohf_convention"));
        assert!(model.contains("The convention is part of the job identity"));
        // Nor is every split claimed to change the folded core and spectrum:
        // `a_window_that_splits_a_class_follows_the_rohf_convention` has one
        // that does not.
        let exception = "unless the split falls where neither convention mixes orbitals";
        for text in [model, open["convention_dependence"].as_str().unwrap()] {
            assert!(text.contains(exception), "{route}: {text}");
            assert!(!text.contains("whenever the window splits"), "{route}");
        }
        assert!(
            open["open"]
                .as_array()
                .unwrap()
                .iter()
                .any(|o| o.as_str().unwrap().contains("convention-invariant"))
        );
        assert_eq!(
            open["refused"],
            json!([
                "natural",
                "entropy",
                "avas",
                "diagnostic=mp2",
                "diagnostic=nevpt2",
                "diagnostic=enclosed",
                "construction=enclosed-hermitian",
                "unrestricted references",
                "closed-shell references through ROHF"
            ])
        );
        assert_eq!(
            open["report"],
            json!([
                "resource.active_space.spin_electrons",
                "resource.active_space.correlation_outside_omitted"
            ])
        );
        // The closed-shell block is what it was.
        assert_eq!(
            block["selections"],
            json!(["window", "natural", "entropy", "avas"])
        );
        let unsupported = caps[route]["resource"]["unsupported"].as_array().unwrap();
        assert!(
            unsupported
                .iter()
                .all(|u| u != "open-shell active selection"),
            "{route}"
        );
        assert!(
            unsupported.iter().any(
                |u| u == "open-shell natural/entropy/AVAS selection and open-shell diagnostics"
            ),
            "{route}"
        );
    }
}

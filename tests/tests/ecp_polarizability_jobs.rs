//! Static valence polarizability of paired ECP Hartree–Fock jobs.
//!
//! The job solves coupled-perturbed equations at one converged valence
//! reference. Nothing here asks that solver about itself. The references are:
//!
//! * **the job's own dipole and energy in an applied field**, differenced. The
//!   paired SCF takes no external field, so the field SCF is written out in
//!   this file from the native integrals — a level-shifted Roothaan iteration
//!   that shares no line with the response solver — and anchored at zero field
//!   to the dipole and energy the public dipole job publishes. The comparison
//!   tolerance is derived from the steps themselves by Richardson's estimate;
//! * **the sum over states of the bare valence Hamiltonian** for one valence
//!   electron, where the two-electron coupling must cancel exactly;
//! * **the ordinary all-electron route** for hydrogen and helium through the
//!   composite pair, which replaces no core;
//! * **symmetry**: the tensor's own, rotation and translation covariance, the
//!   closed-shell limits of the open-shell families, and the directions an
//!   s-only basis cannot respond in, which parity fixes at zero.
//!
//! What the number means is asserted too: the perturbation acts on the
//! explicit valence electrons, the replaced cores do not respond, and the
//! result says so.
use qemicore_basis::ecp_library::{self, PairedBasis};
use qemicore_common::{
    QError,
    ctx::{Ctx, Detail, Progress, ProgressSink},
    schema::{
        ecp::EcpPolarizability,
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_ints::{
    Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator, Repulsion, Screening,
    relativistic::semilocal::{Site, analytic::extended::Envelope},
};
use qemicore_mol::io;
use qemicore_scf::{
    model::{self, extended},
    rohf::Convention,
};
use qemicore_tensor::{dense::Matrix, linalg};
use qemicore_workflow::{
    capabilities::capabilities_document,
    execute,
    plan::plan_with_ctx,
    settings::canonical_spec,
    store::{self, CacheKey, ResultStore, SqliteStore, Verification},
};
use serde_json::{Value, json};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

/// NaH off every axis and plane, so that all six tensor components differ.
const NAH: &str = "Na 0 0 0\nH 1.1 0.45 1.3";
/// Sodium over helium: a closed helium pair under one open sodium electron,
/// the one paired fixture with closed, open and virtual orbitals together.
const NAHE: &str = "Na 0 0 0\nHe 1.2 -0.5 1.6";
const NACL: &str = "Na 0 0 0\nCl 0 0 2.38";
const COMPOSITE: &str = "LANL2DZ+6-31G";

fn request(method: &str, basis: &str, geom: &str, charge: i32, mult: u32, prop: &str) -> Value {
    let mut value = json!({
        "mol": {"geom": geom, "charge": charge, "mult": mult},
        "method": {"method": method, "basis": basis},
        "task": {"prop": prop}
    });
    if prop == "polarizability" {
        value["engine"] = json!({"response": "analytic"});
    }
    value
}

fn job(method: &str, basis: &str, geom: &str, charge: i32, mult: u32, prop: &str) -> JobSpec {
    serde_json::from_value(request(method, basis, geom, charge, mult, prop)).unwrap()
}

fn passed(result: &CalcResult) -> &EcpPolarizability {
    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
    assert!(result.diag.converged);
    let ecp = result.ecp.as_ref().unwrap();
    assert!(!ecp.physical_accuracy_certified);
    // The ordinary all-electron slot stays empty: this is not that quantity.
    assert!(result.polarizability.is_none() && result.props.is_none());
    assert!(ecp.dipole.is_none() && ecp.quadrupole.is_none());
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|s| s.contains("not an all-electron or experimental polarizability"))
    );
    for code in ["ECP_ACCURACY_UNCALIBRATED", "BASIS_NOT_DIFFUSE"] {
        assert!(result.warnings.iter().any(|w| w.code == code), "{code}");
    }
    let block = ecp.polarizability.as_ref().unwrap();
    assert_eq!(
        block.convention,
        qemicore_props::ecp::POLARIZABILITY_CONVENTION
    );
    assert_eq!(block.algorithm, "paired-ecp-valence-static-cphf-cg/1");
    assert!(!block.core_response);
    assert_eq!(
        block.replaced_core_electrons,
        ecp.plan.removed_core_electrons
    );
    assert_eq!(block.iterations.len(), 3);
    // A direction that was not solved because nothing could respond in it is
    // never left as a bare zero.
    if block.iterations.contains(&0) {
        assert!(empty_response(result).is_some());
    }
    assert_eq!(block.tolerance.to_bits(), 1e-9_f64.to_bits());
    assert!(block.relative_residual <= block.tolerance);
    assert!(block.reference_energy_change <= 1e-8);
    for i in 0..3 {
        for j in 0..3 {
            let mean = 0.5 * (block.raw_au[i][j] + block.raw_au[j][i]);
            assert_eq!(block.au[i][j].to_bits(), mean.to_bits());
        }
    }
    block
}

/// The count the `RESPONSE_SPACE_EMPTY` warning leads with, when it is there.
fn empty_response(result: &CalcResult) -> Option<usize> {
    let mut found = result
        .warnings
        .iter()
        .filter(|w| w.code == "RESPONSE_SPACE_EMPTY");
    let warning = found.next()?;
    assert!(found.next().is_none());
    assert_eq!(warning.stage, "ecp/polarizability");
    assert!(
        warning.message.contains("of the three principal values")
            && warning
                .message
                .contains("no occupied-virtual matrix element")
            && warning.message.contains("artefact of the basis"),
        "{}",
        warning.message
    );
    Some(warning.message.split(' ').next().unwrap().parse().unwrap())
}

fn solved(spec: &JobSpec) -> EcpPolarizability {
    let ctx = Ctx::new();
    let result = execute(&ctx, spec).unwrap();
    let block = passed(&result).clone();
    assert_eq!(ctx.memory().used(), 0);
    block
}

fn refused(spec: &JobSpec) -> (String, String) {
    match canonical_spec(spec).unwrap_err() {
        QError::InvalidInput { field, message } => (field, message),
        other => panic!("expected an invalid-input refusal, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// The independent field SCF.
// ---------------------------------------------------------------------------

/// Largest orbital-gradient entry the field SCF below is converged to.
const SCF_THRESHOLD: f64 = 1e-12;

#[derive(Clone)]
enum Frame {
    /// One spatial set: closed, open and virtual columns (RHF and ROHF).
    Shared(Matrix<f64>),
    /// One set per spin (UHF).
    Spin([Matrix<f64>; 2]),
}

/// The valence model of one job, rebuilt from native integrals, with the
/// zero-field reference the job itself converges.
struct Model {
    ctx: Ctx,
    /// Kinetic energy plus the complete model attraction.
    core: Matrix<f64>,
    /// `⟨μ|r_k − O_k|ν⟩`, built here as `⟨μ|r_k|ν⟩ − O_k S`.
    position: [Matrix<f64>; 3],
    eri: Repulsion,
    /// `Σ_A Z_eff,A (R_A − O)`.
    ions: [f64; 3],
    ion_repulsion: f64,
    occupied: [usize; 2],
    frame: Frame,
    energy: f64,
}

fn sites(pair: &PairedBasis) -> Vec<Site<'_>> {
    pair.potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect()
}

fn job_settings() -> extended::Settings {
    extended::Settings {
        envelope: Envelope {
            exponent_ratio: 65536,
            scaled_displacement: 256,
        },
        scf: model::Settings {
            convergence: 1e-11,
            max_iterations: 256,
            ..Default::default()
        },
    }
}

/// The physical nuclear-charge centre `O`, and `Σ_A Z_eff,A (R_A − O)`, the
/// first moment of the effective ions about it.
fn ion_moments(pair: &PairedBasis) -> ([f64; 3], [f64; 3]) {
    let mol = pair.molecule();
    let charge: f64 = mol.atoms.iter().map(|a| f64::from(a.z)).sum();
    let place = |a: &qemicore_mol::Atom| [a.position.x, a.position.y, a.position.z];
    let origin: [f64; 3] = std::array::from_fn(|k| {
        mol.atoms
            .iter()
            .map(|a| f64::from(a.z) * place(a)[k])
            .sum::<f64>()
            / charge
    });
    let ions = std::array::from_fn(|k| {
        mol.atoms
            .iter()
            .zip(pair.potentials())
            .map(|(a, p)| f64::from(p.local().effective_charge()) * (place(a)[k] - origin[k]))
            .sum()
    });
    (origin, ions)
}

fn model(spec: &JobSpec) -> Model {
    let ctx = Ctx::new();
    let mol = io::parse(
        &spec.mol.geom,
        io::Format::Xyz,
        spec.mol.charge,
        spec.mol.mult,
    )
    .unwrap();
    let pair = ecp_library::build(&ctx, &spec.method.basis, &mol).unwrap();
    let (mol, basis) = (pair.molecule(), pair.basis());
    let sites = sites(&pair);
    let one = |operator| {
        MdEngine
            .one_electron(&ctx, mol, basis, operator, Derivative::Value)
            .unwrap()
    };
    let (attraction, ion_repulsion, occupied, frame, energy) = match spec.method.method.as_str() {
        "ECP-RHF" => {
            let s = extended::run_rhf(&ctx, mol, basis, &sites, job_settings())
                .unwrap()
                .result;
            (
                s.model.hamiltonian.attraction.clone(),
                s.model.hamiltonian.nuclear_repulsion,
                [s.scf.n_occupied; 2],
                Frame::Shared(s.scf.coefficients.clone()),
                s.scf.energy_total,
            )
        }
        "ECP-UHF" => {
            let s = extended::run_uhf(&ctx, mol, basis, &sites, job_settings())
                .unwrap()
                .result;
            (
                s.model().hamiltonian.attraction.clone(),
                s.model().hamiltonian.nuclear_repulsion,
                [s.alpha().n_occupied, s.beta().n_occupied],
                Frame::Spin([
                    s.alpha().coefficients.clone(),
                    s.beta().coefficients.clone(),
                ]),
                s.energy_total(),
            )
        }
        _ => {
            let convention = if spec.engine.rohf_convention.as_deref() == Some("davidson") {
                Convention::Davidson
            } else {
                Convention::Roothaan
            };
            let s = extended::run_rohf(&ctx, mol, basis, &sites, job_settings(), convention)
                .unwrap()
                .result;
            (
                s.model().hamiltonian.attraction.clone(),
                s.model().hamiltonian.nuclear_repulsion,
                [s.occupation().alpha, s.occupation().beta],
                Frame::Shared(s.coefficients().clone()),
                s.energy_total(),
            )
        }
    };
    let (origin, ions) = ion_moments(&pair);
    let overlap = one(OneElectronOperator::Overlap);
    let position = [Axis::X, Axis::Y, Axis::Z]
        .map(|axis| one(OneElectronOperator::Dipole(axis)).axpy(-origin[axis.index()], &overlap))
        .map(Result::unwrap);
    let core = one(OneElectronOperator::Kinetic)
        .axpy(1., &attraction)
        .unwrap();
    let eri = Repulsion::Dense(
        MdEngine
            .eri_dense(&ctx, basis, Screening::default(), Derivative::Value)
            .unwrap(),
    );
    drop(sites);
    drop(pair);
    Model {
        ctx,
        core,
        position,
        eri,
        ions,
        ion_repulsion,
        occupied,
        frame,
        energy,
    }
}

fn density(c: &Matrix<f64>, occupied: usize) -> Matrix<f64> {
    let mut p = Matrix::zeros(c.rows(), c.rows());
    for mu in 0..c.rows() {
        for nu in 0..c.rows() {
            let value: f64 = (0..occupied).map(|i| c.get(mu, i) * c.get(nu, i)).sum();
            p.set(mu, nu, value);
        }
    }
    p
}

fn trace(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    a.as_slice()
        .iter()
        .zip(b.as_slice())
        .map(|(x, y)| x * y)
        .sum()
}

/// `Σ |a_μν b_μν|`: the size of the terms a trace is summed from.
fn magnitude(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    a.as_slice()
        .iter()
        .zip(b.as_slice())
        .map(|(x, y)| (x * y).abs())
        .sum()
}

/// One converged field SCF.
struct Point {
    energy: f64,
    dipole: [f64; 3],
    /// Modelled rounding error of `energy`. Every iteration multiplies the
    /// orbitals by a computed eigenvector matrix: one unit roundoff for that
    /// matrix's own orthogonality and one for the product, so the orbitals
    /// drift from orthonormal by two per iteration and the energy follows to
    /// first order, on the total magnitude of the terms it is summed from.
    /// The energy itself is their small sum.
    rounding: f64,
}

fn in_orbitals(c: &Matrix<f64>, f: &Matrix<f64>) -> Matrix<f64> {
    c.transpose().matmul(&f.matmul(c).unwrap()).unwrap()
}

impl Model {
    /// Energy and dipole of the valence model in the uniform field `field`:
    /// `H = H₀ + Σ_k F_k r_k` for the electrons, `−F·μ_ion` for the ions.
    ///
    /// A level-shifted Roothaan iteration from the zero-field orbitals. The
    /// shift moves the open and virtual blocks up and vanishes from the
    /// converged orbital gradient, so it changes the path and not the answer.
    fn in_field(&self, field: [f64; 3]) -> Point {
        let ctx = &self.ctx;
        let mut h = self.core.clone();
        for (strength, position) in field.iter().zip(&self.position) {
            h = h.axpy(*strength, position).unwrap();
        }
        let [alpha, beta] = self.occupied;
        let mut frame = self.frame.clone();
        for iteration in 1..=20_000_u32 {
            let (ca, cb) = match &frame {
                Frame::Shared(c) => (c, c),
                Frame::Spin([a, b]) => (a, b),
            };
            let (pa, pb) = (density(ca, alpha), density(cb, beta));
            let (ja, ka, jb, kb) = self.eri.build_jk_pair(ctx, &pa, &pb).unwrap();
            let common = h.axpy(1., &ja.axpy(1., &jb).unwrap()).unwrap();
            let fa = common.axpy(-1., &ka).unwrap();
            let fb = common.axpy(-1., &kb).unwrap();
            let (ma, mb) = (in_orbitals(ca, &fa), in_orbitals(cb, &fb));
            let m = ma.rows();
            let (effective, gradient) = match &frame {
                Frame::Shared(_) => {
                    // Closed-open sees the beta operator, open-virtual the
                    // alpha one, closed-virtual their mean.
                    let mut r = ma.axpy(1., &mb).unwrap();
                    let mut gradient = 0.0_f64;
                    for i in 0..m {
                        for j in 0..m {
                            let (low, high) = (i.min(j), i.max(j));
                            let value = if low < beta && (beta..alpha).contains(&high) {
                                mb.get(i, j)
                            } else if (beta..alpha).contains(&low) && high >= alpha {
                                ma.get(i, j)
                            } else {
                                0.5 * r.get(i, j)
                            };
                            let block = |k: usize| usize::from(k >= beta) + usize::from(k >= alpha);
                            if block(i) != block(j) {
                                gradient = gradient.max(value.abs());
                            }
                            r.set(i, j, value);
                        }
                    }
                    (vec![r], gradient)
                }
                Frame::Spin(_) => {
                    let mut gradient = 0.0_f64;
                    for (f, occupied) in [(&ma, alpha), (&mb, beta)] {
                        for a in occupied..m {
                            for i in 0..occupied {
                                gradient = gradient.max(f.get(a, i).abs());
                            }
                        }
                    }
                    (vec![ma, mb], gradient)
                }
            };
            if gradient < SCF_THRESHOLD {
                let (ha, hb) = (h.axpy(1., &fa).unwrap(), h.axpy(1., &fb).unwrap());
                let energy = 0.5 * (trace(&pa, &ha) + trace(&pb, &hb)) + self.ion_repulsion
                    - (0..3).map(|k| field[k] * self.ions[k]).sum::<f64>();
                let total = pa.axpy(1., &pb).unwrap();
                let dipole =
                    std::array::from_fn(|k| self.ions[k] - trace(&total, &self.position[k]));
                return Point {
                    energy,
                    dipole,
                    rounding: 2.
                        * f64::from(iteration)
                        * f64::EPSILON
                        * (0.5 * (magnitude(&pa, &ha) + magnitude(&pb, &hb))
                            + self.ion_repulsion.abs()),
                };
            }
            let rotate = |c: &Matrix<f64>, mut f: Matrix<f64>, levels: [usize; 2]| {
                for k in 0..f.rows() {
                    let shift = 0.3
                        * (f64::from(u8::from(k >= levels[0]))
                            + f64::from(u8::from(k >= levels[1])));
                    f.set(k, k, f.get(k, k) + shift);
                }
                c.matmul(&linalg::eigh(ctx, &f).unwrap().1).unwrap()
            };
            frame = match (&frame, effective.as_slice()) {
                (Frame::Shared(c), [r]) => Frame::Shared(rotate(c, r.clone(), [beta, alpha])),
                (Frame::Spin([a, b]), [ra, rb]) => Frame::Spin([
                    rotate(a, ra.clone(), [alpha, alpha]),
                    rotate(b, rb.clone(), [beta, beta]),
                ]),
                _ => unreachable!(),
            };
        }
        panic!("the field SCF did not converge at {field:?}");
    }

    /// `[i] = (μ_i(+F e_j) − μ_i(−F e_j)) / 2F`: the response to a field
    /// along axis `j`.
    fn dipole_column(&self, step: f64, j: usize) -> [f64; 3] {
        let mut field = [0.; 3];
        field[j] = step;
        let up = self.in_field(field).dipole;
        field[j] = -step;
        let down = self.in_field(field).dipole;
        std::array::from_fn(|i| (up[i] - down[i]) / (2. * step))
    }

    /// `[i][j] = (μ_i(+F e_j) − μ_i(−F e_j)) / 2F`.
    fn dipole_differences(&self, step: f64) -> [[f64; 3]; 3] {
        let columns: [[f64; 3]; 3] = std::array::from_fn(|j| self.dipole_column(step, j));
        std::array::from_fn(|i| std::array::from_fn(|j| columns[j][i]))
    }

    /// `−(E(+F u) − 2E(0) + E(−F u)) / F²` along the unit direction `u`, and
    /// the rounding of those three energies over the same `F²`.
    fn energy_curvature(&self, step: f64, direction: [f64; 3], free: &Point) -> (f64, f64) {
        let up = self.in_field(direction.map(|u| step * u));
        let down = self.in_field(direction.map(|u| -step * u));
        (
            -(up.energy - 2. * free.energy + down.energy) / (step * step),
            (up.rounding + 2. * free.rounding + down.rounding) / (step * step),
        )
    }

    /// What an orbital gradient left at [`SCF_THRESHOLD`] costs a differenced
    /// dipole. The dipole error of a residual `g` is `g·U`, with `U` the
    /// orbital response to the field — the vector the polarizability is
    /// contracted from, so its size goes with the polarizability `scale`.
    fn dipole_floor(scale: f64) -> f64 {
        4. * SCF_THRESHOLD * scale / STEPS[0]
    }
}

/// Central differences at `h`, `2h` and `4h` have errors `a h² + b h⁴ + …`.
/// Returns the value at `h` with Richardson's estimate of its error, and the
/// once-extrapolated value with the estimate of its own.
fn richardson(at: [f64; 3]) -> [(f64, f64); 2] {
    let first = (4. * at[0] - at[1]) / 3.;
    let second = (4. * at[1] - at[2]) / 3.;
    [
        (at[0], (at[1] - at[0]).abs() / 3.),
        (first, (second - first).abs() / 15.),
    ]
}

/// The applied fields, in atomic units: `h`, `2h` and `4h`. Small because the
/// one sodium 3s electron of the open-shell fixtures is far from linear by
/// `8e-3`, where the error series these steps are extrapolated with no longer
/// orders its terms.
const STEPS: [f64; 3] = [2.5e-4, 5e-4, 1e-3];
const DIRECTIONS: [[f64; 3]; 6] = {
    let d = std::f64::consts::FRAC_1_SQRT_2;
    [
        [1., 0., 0.],
        [0., 1., 0.],
        [0., 0., 1.],
        [d, d, 0.],
        [d, 0., d],
        [0., d, d],
    ]
};

/// The job against field differences of its own dipole and of its own energy.
fn against_finite_fields(spec: &JobSpec) -> EcpPolarizability {
    let model = model(spec);
    // Anchor: at zero field this file's SCF is the job's reference.
    let mut dipole = spec.clone();
    dipole.task.prop = "dipole".into();
    dipole.engine.response = None;
    let published = execute(&Ctx::new(), &dipole).unwrap();
    assert_eq!(published.status, Status::Warn, "{:?}", published.error);
    assert_eq!(published.energy.total.to_bits(), model.energy.to_bits());
    let free = model.in_field([0.; 3]);
    assert!(
        (free.energy - published.energy.total).abs() < 1e-10,
        "{}",
        free.energy
    );
    let reported = published.ecp.unwrap().dipole.unwrap().au;
    for (k, (here, there)) in free.dipole.iter().zip(reported).enumerate() {
        assert!((here - there).abs() < 1e-9, "dipole {k}");
    }

    let block = solved(spec);
    let scale = block.isotropic_au.abs().max(1.);

    // Differences of the dipole.
    let differences = STEPS.map(|step| model.dipole_differences(step));
    let floor = Model::dipole_floor(scale);
    for i in 0..3 {
        for j in 0..3 {
            let [raw, extrapolated] = richardson(differences.map(|d| d[i][j]));
            // Field-row, dipole-column: the raw response is not transposed.
            for (name, value) in [("raw", block.raw_au[j][i]), ("symmetrized", block.au[i][j])] {
                for (kind, (estimate, error)) in [("h", raw), ("extrapolated", extrapolated)] {
                    assert!(
                        (value - estimate).abs() <= 2. * error + floor,
                        "{name} ({i},{j}) {kind}: {value} vs {estimate} ± {error}"
                    );
                }
            }
            // The tolerance is worth having only if the steps resolve it.
            assert!(
                2. * extrapolated.1 + floor < 1e-6 * scale,
                "{extrapolated:?}"
            );
        }
    }

    // Second differences of the energy along six directions fix all six
    // components.
    for u in DIRECTIONS {
        let expected: f64 = (0..3)
            .flat_map(|i| (0..3).map(move |j| (i, j)))
            .map(|(i, j)| u[i] * block.au[i][j] * u[j])
            .sum();
        let curvature = STEPS.map(|step| model.energy_curvature(step, u, &free));
        let floor = curvature[0].1;
        let [raw, extrapolated] = richardson(curvature.map(|c| c.0));
        for (kind, (estimate, error)) in [("h", raw), ("extrapolated", extrapolated)] {
            assert!(
                (expected - estimate).abs() <= 2. * error + floor,
                "{u:?} {kind}: {expected} vs {estimate} ± {error}"
            );
        }
        assert!(
            2. * extrapolated.1 + floor < 1e-6 * scale,
            "{extrapolated:?}"
        );
        assert!(expected > 0., "a ground-state response is positive");
    }
    assert_eq!(model.ctx.memory().used(), 0);
    block
}

// ---------------------------------------------------------------------------
// Finite fields.
// ---------------------------------------------------------------------------

#[test]
fn rhf_response_is_the_field_derivative_of_the_jobs_own_dipole_and_energy() {
    let block = against_finite_fields(&job("ECP-RHF", COMPOSITE, NAH, 0, 1, "polarizability"));
    assert_eq!(block.reference, "RHF");
    assert_eq!(block.replaced_core_electrons, 10);
    // An unsymmetric molecule: every off-diagonal component is really there.
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        assert!(block.au[i][j].abs() > 1e-2, "({i},{j})");
    }
    assert!(block.asymmetry < 1e-6 && block.anisotropy_au > 1.);
}

#[test]
fn uhf_response_is_the_field_derivative_of_the_jobs_own_dipole_and_energy() {
    let block = against_finite_fields(&job("ECP-UHF", COMPOSITE, NAHE, 0, 2, "polarizability"));
    assert_eq!(block.reference, "UHF");
    assert!(block.asymmetry < 1e-6);
}

#[test]
fn rohf_response_is_the_field_derivative_under_both_conventions() {
    let mut blocks = Vec::new();
    for convention in ["roothaan", "davidson"] {
        let mut spec = job("ECP-ROHF", COMPOSITE, NAHE, 0, 2, "polarizability");
        spec.engine.rohf_convention = Some(convention.into());
        let block = against_finite_fields(&spec);
        assert_eq!(block.reference, "ROHF");
        blocks.push(block);
    }
    // The diagonal convention relabels orbitals inside a block; the response
    // of the determinant does not know about it.
    for i in 0..3 {
        for j in 0..3 {
            assert!((blocks[0].au[i][j] - blocks[1].au[i][j]).abs() < 1e-6);
        }
    }
    // The constrained response is not the unrestricted one on this fixture.
    let uhf = solved(&job("ECP-UHF", COMPOSITE, NAHE, 0, 2, "polarizability"));
    assert!((uhf.isotropic_au - blocks[0].isotropic_au).abs() > 1e-6);
}

#[test]
fn nacl_response_with_a_potential_on_both_atoms_matches_dipole_differences() {
    let spec: JobSpec = serde_json::from_str(include_str!(
        "../../doc/examples/ecp-nacl-polarizability.json"
    ))
    .unwrap();
    assert_eq!(
        serde_json::to_value(canonical_spec(&spec).unwrap()).unwrap(),
        serde_json::to_value(
            canonical_spec(&job("ECP-RHF", "LANL2DZ", NACL, 0, 1, "polarizability")).unwrap()
        )
        .unwrap()
    );
    let ctx = Ctx::new();
    let result = execute(&ctx, &spec).unwrap();
    let block = passed(&result).clone();
    assert_eq!(block.replaced_core_electrons, 20);
    // A linear molecule on z: two equal perpendicular components, no mixing.
    assert!((block.au[0][0] - block.au[1][1]).abs() < 1e-7);
    assert!(block.au[2][2] > block.au[0][0] && block.au[0][0] > 0.);
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        assert!(block.au[i][j].abs() < 1e-7, "({i},{j})");
    }
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(
        report.contains("Valence-model ECP static polarizability")
            && report.contains("the 20 electrons the potentials replace do not respond")
            && report.contains("Not an all-electron or experimental polarizability")
    );

    let model = model(&spec);
    let zero = model.in_field([0.; 3]).energy;
    assert!((zero - result.energy.total).abs() < 1e-10);
    let differences = STEPS.map(|step| model.dipole_differences(step));
    let scale = block.isotropic_au;
    let floor = Model::dipole_floor(scale);
    for i in 0..3 {
        for j in 0..3 {
            let [raw, extrapolated] = richardson(differences.map(|d| d[i][j]));
            for (kind, (estimate, error)) in [("h", raw), ("extrapolated", extrapolated)] {
                assert!(
                    (block.au[i][j] - estimate).abs() <= 2. * error + floor,
                    "({i},{j}) {kind}: {} vs {estimate} ± {error}",
                    block.au[i][j]
                );
            }
            // The tolerance is worth having only if the steps resolve it.
            assert!(
                2. * extrapolated.1 + floor < 1e-6 * scale,
                "{extrapolated:?}"
            );
        }
    }
    // Every direction responds: nothing here is a basis-made zero.
    assert_eq!(empty_response(&result), None);
    assert_eq!(ctx.memory().used(), 0);
}

/// The open d shell this route exists for: sextet FeCl, the reference the
/// stability example reads as stable with a zero real orbital-Hessian
/// eigenvalue. Fields along and across the axis; the third column follows by
/// the axial symmetry asserted first.
#[test]
fn fecl_sextet_response_matches_field_differences_of_its_own_dipole() {
    let spec = job(
        "ECP-UHF",
        "LANL2DZ",
        "Fe 0 0 0\nCl 0 0 2.38",
        0,
        6,
        "polarizability",
    );
    let ctx = Ctx::new();
    let result = execute(&ctx, &spec).unwrap();
    let block = passed(&result).clone();
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(block.reference, "UHF");
    assert_eq!(block.replaced_core_electrons, 20);
    let scale = block.isotropic_au;
    assert!((block.au[0][0] - block.au[1][1]).abs() < 1e-7 * scale);
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        assert!(block.au[i][j].abs() < 1e-7 * scale, "({i},{j})");
    }

    let model = model(&spec);
    assert_eq!(result.energy.total.to_bits(), model.energy.to_bits());
    let free = model.in_field([0.; 3]);
    assert!((free.energy - result.energy.total).abs() < 1e-10);
    let floor = Model::dipole_floor(scale);
    for j in [0, 2] {
        let columns = STEPS.map(|step| model.dipole_column(step, j));
        for i in 0..3 {
            let [raw, extrapolated] = richardson(columns.map(|c| c[i]));
            for (kind, (estimate, error)) in [("h", raw), ("extrapolated", extrapolated)] {
                assert!(
                    (block.au[i][j] - estimate).abs() <= 2. * error + floor,
                    "({i},{j}) {kind}: {} vs {estimate} ± {error}",
                    block.au[i][j]
                );
            }
            assert!(
                2. * extrapolated.1 + floor < 1e-6 * scale,
                "{extrapolated:?}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// The uncoupled limit.
// ---------------------------------------------------------------------------

/// One valence electron has no electron to repel: `J − K` cancels on the
/// occupied orbital for every orbital, the energy is the bare one-electron
/// functional, and its response is the sum over states of the valence model
/// Hamiltonian, `α_ij = 2 Σ_n ⟨0|r_i|n⟩⟨n|r_j|0⟩ / (ε_n − ε_0)`. The coupled
/// solve has to reproduce that although its virtual orbitals feel `J − K`.
#[test]
fn one_valence_electron_response_is_the_bare_sum_over_states() {
    for (method, geom, charge) in [
        ("ECP-UHF", "Na 0.1 -0.2 0.3", 0),
        ("ECP-ROHF", "Na 0.1 -0.2 0.3", 0),
        ("ECP-UHF", NAH, 1),
        ("ECP-ROHF", NAH, 1),
    ] {
        let spec = job(method, COMPOSITE, geom, charge, 2, "polarizability");
        let block = solved(&spec);
        let ctx = Ctx::new();
        let mol = io::parse(geom, io::Format::Xyz, charge, 2).unwrap();
        let pair = ecp_library::build(&ctx, COMPOSITE, &mol).unwrap();
        let (mol, basis) = (pair.molecule(), pair.basis());
        // The model operator from the integral layer, not from an SCF state.
        let terms = qemicore_ints::relativistic::semilocal::analytic::extended::terms(
            &ctx,
            mol,
            basis,
            &sites(&pair),
            job_settings().envelope,
            qemicore_ints::relativistic::semilocal::analytic::Settings::default(),
        )
        .unwrap();
        assert_eq!(
            (
                terms.hamiltonian.occupation.alpha,
                terms.hamiltonian.occupation.beta
            ),
            (1, 0)
        );
        let one = |operator| {
            MdEngine
                .one_electron(&ctx, mol, basis, operator, Derivative::Value)
                .unwrap()
        };
        let h = one(OneElectronOperator::Kinetic)
            .axpy(1., &terms.hamiltonian.attraction)
            .unwrap();
        let x = linalg::sqrt_inv_sym(&ctx, &one(OneElectronOperator::Overlap), 1e-10).unwrap();
        let (energies, vectors) = linalg::eigh(&ctx, &in_orbitals(&x, &h)).unwrap();
        let c = x.matmul(&vectors).unwrap();
        // Unshifted positions: ⟨0|S|n⟩ vanishes, so the origin does not matter.
        let r = [Axis::X, Axis::Y, Axis::Z]
            .map(|axis| in_orbitals(&c, &one(OneElectronOperator::Dipole(axis))));
        let mut expected = [[0.; 3]; 3];
        for (i, row) in expected.iter_mut().enumerate() {
            for (j, entry) in row.iter_mut().enumerate() {
                *entry = (1..energies.len())
                    .map(|n| 2. * r[i].get(0, n) * r[j].get(n, 0) / (energies[n] - energies[0]))
                    .sum();
            }
        }
        let scale = expected[0][0].abs().max(1.);
        for (i, (solved, summed)) in block.au.iter().zip(&expected).enumerate() {
            for (j, (solved, summed)) in solved.iter().zip(summed).enumerate() {
                // The response is solved to a relative residual of 1e-9.
                assert!(
                    (solved - summed).abs() < 1e-7 * scale,
                    "{method} {geom:?} ({i},{j}): {solved} vs {summed}"
                );
            }
        }
        if charge == 0 {
            // A sodium atom: one s electron, a spherical valence shell.
            assert!(block.anisotropy_au < 1e-7 * scale);
            assert!((block.au[0][0] - block.au[2][2]).abs() < 1e-7 * scale);
        }
        drop(pair);
        assert_eq!(ctx.memory().used(), 0);
    }
}

// ---------------------------------------------------------------------------
// The all-electron limit.
// ---------------------------------------------------------------------------

/// Hydrogen and helium through the composite pair carry no potential: the
/// paired job is then an all-electron 6-31G calculation, and its tensor has to
/// be the one the ordinary route publishes for the same molecule.
#[test]
fn composite_light_atom_jobs_equal_the_ordinary_all_electron_response() {
    for (family, geom, mult) in [
        ("RHF", "H 0 0 0\nH 0.2 0.1 0.74", 1),
        ("RHF", "He 0 0 0\nHe 0.3 -0.4 1.9", 1),
        ("UHF", "He 0 0 0\nH 0.2 0.3 1.1", 2),
        ("ROHF", "He 0 0 0\nH 0.2 0.3 1.1", 2),
    ] {
        let paired = solved(&job(
            &format!("ECP-{family}"),
            COMPOSITE,
            geom,
            0,
            mult,
            "polarizability",
        ));
        assert_eq!(paired.replaced_core_electrons, 0);
        assert_eq!(paired.reference, family);
        let mut ordinary = request(family, "6-31G", geom, 0, mult, "polarizability");
        ordinary["engine"]["convergence"] = json!(1e-11);
        let ordinary = execute(&Ctx::new(), &serde_json::from_value(ordinary).unwrap()).unwrap();
        assert_ne!(ordinary.status, Status::Fail, "{:?}", ordinary.error);
        assert!(ordinary.ecp.is_none());
        let reference = ordinary.polarizability.unwrap();
        assert_eq!(reference.method, "analytic");
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (paired.au[i][j] - reference.au[i][j]).abs() < 1e-7,
                    "{family} {geom:?} ({i},{j}): {} vs {}",
                    paired.au[i][j],
                    reference.au[i][j]
                );
            }
        }
        assert!((paired.isotropic_au - reference.isotropic_au).abs() < 1e-7);
        assert!((paired.anisotropy_au - reference.anisotropy_au).abs() < 1e-7);
    }
}

// ---------------------------------------------------------------------------
// Symmetry.
// ---------------------------------------------------------------------------

fn moved(geom: &str, rotation: &[[f64; 3]; 3], shift: [f64; 3]) -> String {
    geom.lines()
        .map(|line| {
            let mut parts = line.split_whitespace();
            let symbol = parts.next().unwrap();
            let r: Vec<f64> = parts.map(|v| v.parse().unwrap()).collect();
            let p: [f64; 3] = std::array::from_fn(|i| {
                (0..3).map(|j| rotation[i][j] * r[j]).sum::<f64>() + shift[i]
            });
            format!("{symbol} {:.17} {:.17} {:.17}", p[0], p[1], p[2])
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn tensor_is_symmetric_and_covariant_under_rotation_and_translation() {
    // A proper rotation about (1,2,2)/3 by an angle with cos 0.28, sin 0.96.
    let (n, cos, sin) = ([1. / 3., 2. / 3., 2. / 3.], 0.28_f64, 0.96_f64);
    let cross = [[0., -n[2], n[1]], [n[2], 0., -n[0]], [-n[1], n[0], 0.]];
    let rotation: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            (1. - cos) * n[i] * n[j] + sin * cross[i][j] + if i == j { cos } else { 0. }
        })
    });
    // A neutral closed shell, a doublet, and an ion, whose dipole depends on
    // the origin while its polarizability must not.
    for (method, geom, charge, mult) in [
        ("ECP-RHF", NAH, 0, 1),
        ("ECP-UHF", NAHE, 0, 2),
        ("ECP-ROHF", NAHE, 0, 2),
        ("ECP-RHF", NAHE, 1, 1),
    ] {
        let here = solved(&job(
            method,
            COMPOSITE,
            geom,
            charge,
            mult,
            "polarizability",
        ));
        let there = solved(&job(
            method,
            COMPOSITE,
            &moved(geom, &rotation, [0.7, -1.3, 0.4]),
            charge,
            mult,
            "polarizability",
        ));
        assert!(here.asymmetry < 1e-6 && there.asymmetry < 1e-6);
        // The position origin moved with the molecule; the tensor must not care.
        assert!(
            here.origin_bohr
                .iter()
                .zip(&there.origin_bohr)
                .any(|(a, b)| (a - b).abs() > 1e-3)
        );
        for i in 0..3 {
            for j in 0..3 {
                let expected: f64 = (0..3)
                    .flat_map(|k| (0..3).map(move |l| (k, l)))
                    .map(|(k, l)| rotation[i][k] * here.au[k][l] * rotation[j][l])
                    .sum();
                assert!(
                    (there.au[i][j] - expected).abs() < 1e-6,
                    "{method} charge {charge} ({i},{j}): {} vs {expected}",
                    there.au[i][j]
                );
            }
        }
        assert!((here.isotropic_au - there.isotropic_au).abs() < 1e-6);
        assert!((here.anisotropy_au - there.anisotropy_au).abs() < 1e-6);
    }
}

#[test]
fn closed_shell_limits_of_the_open_shell_families_equal_rhf() {
    let rhf = solved(&job("ECP-RHF", COMPOSITE, NAH, 0, 1, "polarizability"));
    for method in ["ECP-UHF", "ECP-ROHF"] {
        let open = solved(&job(method, COMPOSITE, NAH, 0, 1, "polarizability"));
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (open.au[i][j] - rhf.au[i][j]).abs() < 1e-6,
                    "{method} ({i},{j}): {} vs {}",
                    open.au[i][j],
                    rhf.au[i][j]
                );
            }
        }
    }
}

/// `u·α·u` of the symmetrized tensor.
fn along(block: &EcpPolarizability, u: [f64; 3]) -> f64 {
    (0..3)
        .flat_map(|i| (0..3).map(move |j| (i, j)))
        .map(|(i, j)| u[i] * block.au[i][j] * u[j])
        .sum()
}

fn unit(v: [f64; 3]) -> [f64; 3] {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.map(|x| x / norm)
}

/// Hydrogen and helium carry s functions only in the composite pair. Between
/// s functions on centres `A` and `B` the position operator is the overlap
/// times a point on the line `AB`, so by parity a field has no matrix element
/// across the centres' common line or plane, and the response there is zero
/// whatever the molecule's true polarizability is. Those zeros are what the
/// basis gives, the ordinary route gives the same ones, and the job has to
/// say that they are not a response: by principal value, because none of
/// these molecules lies along a Cartesian axis.
#[test]
fn directions_the_basis_cannot_respond_in_are_named_not_left_as_bare_zeros() {
    let run = |method: &str, geom: &str, charge: i32, mult: u32| {
        let ctx = Ctx::new();
        let spec = job(method, COMPOSITE, geom, charge, mult, "polarizability");
        let result = execute(&ctx, &spec).unwrap();
        let block = passed(&result).clone();
        assert_eq!(block.replaced_core_electrons, 0);
        assert_eq!(ctx.memory().used(), 0);
        (block, empty_response(&result))
    };

    // One centre: no direction at all. Nothing is solved and the tensor is
    // exactly zero, off the origin as well.
    let (atom, empty) = run("ECP-RHF", "He 0.3 -0.4 0.5", 0, 1);
    assert_eq!(empty, Some(3));
    assert_eq!(atom.iterations, [0, 0, 0]);
    assert!(atom.raw_au.iter().flatten().all(|&v| v == 0.));
    assert!(atom.isotropic_au == 0. && atom.anisotropy_au == 0.);

    // Two centres: the bond is the only direction, α = α_∥ b bᵀ. Every
    // Cartesian direction is solved, so the solver's own count sees nothing.
    for (method, geom, mult, bond) in [
        ("ECP-RHF", "H 0 0 0\nH 0.2 0.1 0.74", 1, [0.2, 0.1, 0.74]),
        ("ECP-UHF", "He 0 0 0\nH 0.2 0.3 1.1", 2, [0.2, 0.3, 1.1]),
        ("ECP-ROHF", "He 0 0 0\nH 0.2 0.3 1.1", 2, [0.2, 0.3, 1.1]),
    ] {
        let (block, empty) = run(method, geom, 0, mult);
        assert_eq!(empty, Some(2), "{method}");
        assert!(block.iterations.iter().all(|&n| n > 0), "{method}");
        let b = unit(bond);
        let parallel = along(&block, b);
        assert!(parallel > 0.1, "{method}: {parallel}");
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (block.au[i][j] - parallel * b[i] * b[j]).abs() < 1e-7 * parallel,
                    "{method} ({i},{j}): {} vs {}",
                    block.au[i][j],
                    parallel * b[i] * b[j]
                );
            }
        }
    }

    // Three centres: their plane responds, its normal does not.
    let corners = [[0., 0., 0.], [0.9, 0.1, 0.2], [0.3, 0.8, -0.1]];
    let geom = corners
        .iter()
        .map(|r| format!("H {} {} {}", r[0], r[1], r[2]))
        .collect::<Vec<_>>()
        .join("\n");
    let (plane, empty) = run("ECP-RHF", &geom, 1, 1);
    assert_eq!(empty, Some(1));
    assert!(plane.iterations.iter().all(|&n| n > 0));
    let (p, q) = (corners[1], corners[2]);
    let normal = unit([
        p[1] * q[2] - p[2] * q[1],
        p[2] * q[0] - p[0] * q[2],
        p[0] * q[1] - p[1] * q[0],
    ]);
    let scale = plane.isotropic_au;
    assert!(scale > 0.1, "{scale}");
    for row in &plane.au {
        let across: f64 = row.iter().zip(normal).map(|(a, n)| a * n).sum();
        assert!(across.abs() < 1e-7 * scale, "{across}");
    }
    for u in [unit(p), unit(q)] {
        assert!(along(&plane, u) > 0.1 * scale);
    }

    // A basis with p functions on the heavy atom responds in every direction:
    // the tensor is positive definite by its leading minors, and nothing is
    // flagged. A sodium atom's one s electron has the 3p shell to mix with.
    for (method, geom, mult) in [("ECP-RHF", NAH, 1), ("ECP-UHF", "Na 0.1 -0.2 0.3", 2)] {
        let (block, empty) = run_with_core(method, geom, mult);
        assert_eq!(empty, None, "{method}");
        let a = &block.au;
        let second = a[0][0] * a[1][1] - a[0][1] * a[1][0];
        let third = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
            - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
        assert!(a[0][0] > 0. && second > 0. && third > 0., "{method}");
    }
}

fn run_with_core(method: &str, geom: &str, mult: u32) -> (EcpPolarizability, Option<usize>) {
    let ctx = Ctx::new();
    let spec = job(method, COMPOSITE, geom, 0, mult, "polarizability");
    let result = execute(&ctx, &spec).unwrap();
    let block = passed(&result).clone();
    assert_eq!(block.replaced_core_electrons, 10);
    assert_eq!(ctx.memory().used(), 0);
    (block, empty_response(&result))
}

// ---------------------------------------------------------------------------
// The request, and what is refused.
// ---------------------------------------------------------------------------

#[test]
fn unsupported_requests_are_refused_by_name() {
    let base = request(
        "ECP-UHF",
        "LANL2DZ",
        "Na 0.1 -0.2 0.3",
        0,
        2,
        "polarizability",
    );
    let with = |pointer: &str, value: Value| -> JobSpec {
        let mut document = base.clone();
        let (parent, key) = pointer.rsplit_once('/').unwrap();
        document.pointer_mut(parent).unwrap()[key] = value;
        serde_json::from_value(document).unwrap()
    };
    // The schema default is the finite-field route, which is not implemented.
    let mut bare = base.clone();
    bare.as_object_mut().unwrap().remove("engine");
    let (field, message) = refused(&serde_json::from_value(bare).unwrap());
    assert_eq!(field, "ecp.engine.response");
    assert!(message.contains("finite-field") && message.contains("analytic"));
    for (pointer, value, field, words) in [
        (
            "/engine/response",
            json!("finite-field"),
            "ecp.engine.response",
            "finite-field polarizability is not implemented",
        ),
        (
            "/engine/response",
            json!("numeric"),
            "ecp.engine.response",
            "requires analytic",
        ),
        (
            "/engine/field",
            json!(0.002),
            "ecp.engine.field",
            "takes no field step",
        ),
        (
            "/engine/convergence",
            json!(1e-8),
            "ecp.engine.convergence",
            "1e-9 or tighter",
        ),
        (
            "/task/prop",
            json!("hyperpolarizability"),
            "ecp.task.prop",
            "hyperpolarizability is not implemented",
        ),
        (
            "/engine/stability",
            json!({"mode": "check"}),
            "ecp.engine.stability.mode",
            "energy, dipole and quadrupole jobs only",
        ),
    ] {
        let spec = with(pointer, value);
        let (got, message) = refused(&spec);
        assert_eq!(got, field, "{message}");
        assert!(message.contains(words), "{field}: {message}");
        assert!(plan_with_ctx(&Ctx::new(), &spec).is_err());
        let result = execute(&Ctx::new(), &spec);
        assert!(result.is_err() || result.unwrap().ecp.is_none());
    }
    // Kohn-Sham: the Hartree-Fock kernel is not substituted.
    for method in ["ECP-RKS", "ECP-UKS"] {
        let mut document = request(method, COMPOSITE, NAH, 0, 1, "polarizability");
        document["method"]["functional"] = json!("PBE");
        let (field, message) = refused(&serde_json::from_value(document).unwrap());
        assert_eq!(field, "ecp.task.prop");
        assert!(message.contains("ECP-RKS/ECP-UKS") && message.contains("kernel"));
    }
    // Files, and the response control on a job that is not a response.
    assert!(canonical_spec(&with("/task/molden", json!(true))).is_err());
    assert!(canonical_spec(&with("/task/cubes", json!(["density"]))).is_err());
    for prop in ["energy", "dipole", "gradient"] {
        let mut spec = with("/task/prop", json!(prop));
        assert!(canonical_spec(&spec).is_err(), "{prop}");
        spec.engine.response = None;
        assert!(canonical_spec(&spec).is_ok(), "{prop}");
    }
    // A reference that did not converge publishes no response and no entry.
    let ctx = Ctx::new();
    let mut db = SqliteStore::in_memory().unwrap();
    let loose = with("/engine/max_iterations", json!(2));
    let mut loose_nacl = loose.clone();
    loose_nacl.mol.geom = NACL.into();
    loose_nacl.mol.mult = 1;
    loose_nacl.method.method = "ECP-RHF".into();
    let result = store::execute_cached(&ctx, &loose_nacl, Some(&mut db)).unwrap();
    assert_eq!(result.status, Status::Fail);
    assert_eq!(result.error.unwrap().code(), "SCF_NO_CONV");
    assert!(!result.diag.converged && result.ecp.is_none());
    assert!(
        db.lookup(&CacheKey::of(&loose_nacl).unwrap())
            .unwrap()
            .is_none()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn request_identity_is_explicit_and_other_paired_identities_are_untouched() {
    let atom = |prop: &str| job("ECP-UHF", "LANL2DZ", "Na 0.1 -0.2 0.3", 0, 2, prop);
    let canonical = canonical_spec(&atom("polarizability")).unwrap();
    assert_eq!(canonical.engine.response.as_deref(), Some("analytic"));
    assert_eq!(canonical.engine.convergence, Some(1e-11));
    assert_eq!(
        canonical.method.ecp.as_ref().unwrap().convention,
        "native-paired-valence-hf-polarizability/1"
    );
    assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
    let mut shouted = atom("polarizability");
    shouted.task.prop = "POLARIZABILITY".into();
    shouted.engine.response = Some("Analytic".into());
    assert_eq!(canonical_spec(&shouted).unwrap(), canonical);
    let from_toml = JobSpec::from_toml(&atom("polarizability").to_toml().unwrap()).unwrap();
    assert_eq!(canonical_spec(&from_toml).unwrap(), canonical);
    let mut stale = canonical.clone();
    stale.method.ecp.as_mut().unwrap().convention = "native-paired-hf/1".into();
    assert!(canonical_spec(&stale).is_err());

    // Jobs that do not ask keep their canonical document: no response key,
    // the unchanged convention, and so the unchanged content hash.
    let mut hashes = vec![canonical.content_hash().unwrap()];
    for prop in ["energy", "dipole", "quadrupole", "gradient"] {
        let other = canonical_spec(&atom(prop)).unwrap();
        let document = serde_json::to_value(&other).unwrap();
        assert!(document["engine"].get("response").is_none(), "{prop}");
        assert_eq!(
            document["method"]["ecp"]["convention"],
            "native-paired-hf/1"
        );
        if prop != "gradient" {
            let mut same = canonical.clone();
            same.task.prop = prop.into();
            same.engine.response = None;
            same.method.ecp = other.method.ecp.clone();
            assert_eq!(same, other, "{prop}");
        }
        hashes.push(other.content_hash().unwrap());
    }
    for (i, a) in hashes.iter().enumerate() {
        assert!(hashes[i + 1..].iter().all(|b| b != a));
    }
    // Run ids of paired jobs printed by `qemicore plan` from an older tree,
    // the ones `ecp_x2c_export_jobs.rs` pins: this feature moves none of them.
    for (method, geom, mult, prop, id) in [
        ("ECP-RHF", NACL, 1, "dipole", "8e57a056"),
        ("ECP-UHF", "Cl 0 0 0", 2, "energy", "1c0af7f2"),
        ("ECP-ROHF", "Cl 0 0 0", 2, "energy", "cc4c8477"),
    ] {
        let spec = job(method, "LANL2DZ", geom, 0, mult, prop);
        let short = canonical_spec(&spec)
            .unwrap()
            .content_hash()
            .unwrap()
            .short();
        assert_eq!(short, id, "{method} {prop}");
        assert_eq!(plan_with_ctx(&Ctx::new(), &spec).unwrap().run_id, id);
    }
    // Their results do not grow a field either.
    let plain = execute(&Ctx::new(), &atom("energy")).unwrap();
    assert_eq!(plain.status, Status::Warn);
    assert!(
        serde_json::to_value(&plain).unwrap()["ecp"]
            .get("polarizability")
            .is_none()
    );
    assert!(plain.warnings.iter().all(|w| w.code != "BASIS_NOT_DIFFUSE"));
}

#[test]
fn capabilities_name_the_scope_and_everything_that_is_absent() {
    let document = capabilities_document().unwrap();
    let ecp = &document["ecp"];
    assert!(
        ecp["properties"]
            .as_array()
            .unwrap()
            .contains(&json!("polarizability"))
    );
    let scope = &ecp["polarizability"];
    assert_eq!(scope["methods"], json!(["ECP-RHF", "ECP-UHF", "ECP-ROHF"]));
    assert_eq!(scope["result"], "ecp.polarizability");
    assert_eq!(
        scope["request"],
        "task.prop = polarizability; engine.response = analytic"
    );
    for flag in [
        "core_response",
        "core_polarization_potential",
        "property_operator_correction",
        "additional_scf",
        "finite_field",
        "finite_frequency",
        "kohn_sham",
        "hyperpolarizability",
        "physical_accuracy_certified",
    ] {
        assert_eq!(scope[flag], false, "{flag}");
    }
    assert!(
        scope["model"]
            .as_str()
            .unwrap()
            .contains("not an all-electron or experimental one")
    );
    assert_eq!(
        scope["warnings"],
        json!(["ECP_ACCURACY_UNCALIBRATED", "BASIS_NOT_DIFFUSE"])
    );
    assert_eq!(
        scope["conditional_warnings"][0]["code"],
        "RESPONSE_SPACE_EMPTY"
    );
    assert!(
        !ecp["unsupported"]
            .as_array()
            .unwrap()
            .contains(&json!("higher moments and response properties"))
    );
}

// ---------------------------------------------------------------------------
// Admission, cancellation, replay and determinism.
// ---------------------------------------------------------------------------

/// Each family enters the shared solver through its own function, and each is
/// run here with exactly the planned bytes and refused with one byte fewer.
#[test]
fn admission_is_complete_and_cancellation_leaves_nothing() {
    for (method, geom, mult) in [
        ("ECP-RHF", NAH, 1),
        ("ECP-UHF", NAHE, 2),
        ("ECP-ROHF", NAHE, 2),
    ] {
        let spec = job(method, COMPOSITE, geom, 0, mult, "polarizability");
        let mut energy = spec.clone();
        energy.task.prop = "energy".into();
        energy.engine.response = None;
        let ctx = Ctx::new();
        let plan = plan_with_ctx(&ctx, &spec).unwrap();
        let base = plan_with_ctx(&ctx, &energy).unwrap();
        assert!(
            plan.memory.required_bytes > base.memory.required_bytes,
            "{method}"
        );
        assert!(
            plan.plan
                .rationale
                .contains("replaced cores do not respond")
        );
        assert!(!base.plan.rationale.contains("polarizability"));

        let exact = Ctx::new().with_memory_limit(plan.memory.required_bytes);
        let result = execute(&exact, &spec).unwrap();
        passed(&result);
        assert_eq!(result.run.id, plan.run_id);
        assert_eq!(Some(&result.ecp.as_ref().unwrap().plan), plan.ecp.as_ref());
        assert_eq!(exact.memory().used(), 0);
        let held = exact.reserve_memory(1).unwrap();
        let refused = execute(&exact, &spec).unwrap();
        assert_eq!(refused.status, Status::Fail, "{method}");
        assert_eq!(refused.error.unwrap().code(), "MEM_EXCEEDED");
        assert!(refused.ecp.is_none());
        drop(held);
        let short = Ctx::new().with_memory_limit(plan.memory.required_bytes - 1);
        assert_eq!(
            execute(&short, &spec).unwrap().error.unwrap().code(),
            "MEM_EXCEEDED",
            "{method}"
        );
        assert_eq!(short.memory().used(), 0);
        let cancelled = Ctx::new();
        cancelled.cancel_token().cancel();
        let stopped = execute(&cancelled, &spec).unwrap();
        assert_eq!(stopped.error.unwrap().code(), "CANCELLED");
        assert!(stopped.ecp.is_none());
        assert_eq!(cancelled.memory().used(), 0);
    }
}

struct CancelResponse {
    root: Ctx,
    bytes: u64,
    leave: bool,
    seen: AtomicUsize,
}
impl ProgressSink for CancelResponse {
    fn emit(&self, progress: &Progress) {
        if !progress.stage.contains("cphf/") {
            return;
        }
        let leave = match progress.detail {
            Detail::Enter => false,
            Detail::Leave { .. } => true,
            _ => return,
        };
        // The whole planned envelope is held while the response is solved.
        assert_eq!(self.root.memory().used(), self.bytes);
        self.seen.fetch_add(1, Ordering::SeqCst);
        if leave == self.leave {
            self.root.cancel_token().cancel();
        }
    }
}

/// Cancelled on the way into the shared solver, and again on the way out of
/// it with every direction solved: neither leaves a tensor or a cache entry.
#[test]
fn cancellation_during_the_response_keeps_no_partial_tensor_or_cache_entry() {
    for leave in [false, true] {
        let spec = job(
            "ECP-UHF",
            "LANL2DZ",
            "Na 0.1 -0.2 0.3",
            0,
            2,
            "polarizability",
        );
        let bytes = plan_with_ctx(&Ctx::new(), &spec)
            .unwrap()
            .memory
            .required_bytes;
        let root = Ctx::new().with_memory_limit(bytes);
        let sink = Arc::new(CancelResponse {
            root: root.clone(),
            bytes,
            leave,
            seen: AtomicUsize::new(0),
        });
        let ctx = root.with_progress(sink.clone());
        let mut db = SqliteStore::in_memory().unwrap();
        let result = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
        assert_eq!(result.status, Status::Fail);
        assert_eq!(result.error.unwrap().code(), "CANCELLED");
        assert!(sink.seen.load(Ordering::SeqCst) > 0);
        assert!(result.ecp.unwrap().polarizability.is_none());
        assert!(db.lookup(&CacheKey::of(&spec).unwrap()).unwrap().is_none());
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn cache_replay_rejects_every_changed_missing_or_unrequested_tensor() {
    let ctx = Ctx::new();
    let mut db = SqliteStore::in_memory().unwrap();
    let spec = job(
        "ECP-UHF",
        "LANL2DZ",
        "Na 0.1 -0.2 0.3",
        0,
        2,
        "polarizability",
    );
    let key = CacheKey::of(&spec).unwrap();
    let clean = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
    passed(&clean);
    assert!(!clean.run.cached);
    let again = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
    assert!(again.run.cached);
    assert_eq!(again.ecp, clean.ecp);
    let base = serde_json::to_value(&clean).unwrap();
    for (pointer, value) in [
        ("/ecp/polarizability/convention", json!("wrong")),
        ("/ecp/polarizability/algorithm", json!("wrong")),
        ("/ecp/polarizability/reference", json!("RHF")),
        ("/ecp/polarizability/au/0/0", json!(1.)),
        ("/ecp/polarizability/raw_au/1/2", json!(1.)),
        ("/ecp/polarizability/isotropic_au", json!(1.)),
        ("/ecp/polarizability/origin_bohr/2", json!(9.)),
        ("/ecp/polarizability/replaced_core_electrons", json!(0)),
        ("/ecp/polarizability/core_response", json!(true)),
        ("/ecp/polarizability", Value::Null),
    ] {
        let mut altered = base.clone();
        *altered.pointer_mut(pointer).unwrap() = value;
        db.record(&key, &serde_json::from_value(altered).unwrap(), None)
            .unwrap();
        let fresh = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
        passed(&fresh);
        assert!(!fresh.run.cached, "{pointer}");
        assert_eq!(fresh.ecp, clean.ecp);
    }
    let mut altered = clean.clone();
    altered
        .ecp
        .as_mut()
        .unwrap()
        .polarizability
        .as_mut()
        .unwrap()
        .anisotropy_au = 2.;
    db.record(&key, &altered, None).unwrap();
    let audit =
        store::execute_cached_verified(&ctx, &spec, &mut db, Verification::default()).unwrap();
    assert_eq!(audit.status, Status::Fail);
    assert_eq!(db.lookup(&key).unwrap().unwrap().ecp, altered.ecp);
    // A tensor smuggled into an energy entry is not reused either.
    let mut energy = spec.clone();
    energy.task.prop = "energy".into();
    energy.engine.response = None;
    let energy_key = CacheKey::of(&energy).unwrap();
    let mut plain = store::execute_cached(&ctx, &energy, Some(&mut db)).unwrap();
    plain.ecp.as_mut().unwrap().polarizability = clean.ecp.as_ref().unwrap().polarizability.clone();
    db.record(&energy_key, &plain, None).unwrap();
    let fresh = store::execute_cached(&ctx, &energy, Some(&mut db)).unwrap();
    assert!(!fresh.run.cached && fresh.ecp.unwrap().polarizability.is_none());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn results_are_bitwise_identical_at_one_two_and_eight_workers() {
    for (method, geom, mult) in [
        ("ECP-RHF", NAH, 1),
        ("ECP-UHF", NAHE, 2),
        ("ECP-ROHF", NAHE, 2),
    ] {
        let run = || {
            let block = solved(&job(method, COMPOSITE, geom, 0, mult, "polarizability"));
            block
                .au
                .into_iter()
                .chain(block.raw_au)
                .flatten()
                .chain(block.origin_bohr)
                .chain([
                    block.isotropic_au,
                    block.anisotropy_au,
                    block.asymmetry,
                    block.relative_residual,
                    block.reference_energy_change,
                ])
                .map(f64::to_bits)
                .chain(block.iterations.iter().map(|&n| n as u64))
                .collect::<Vec<_>>()
        };
        let expected = run();
        for workers in [1, 2, 8] {
            let got = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(run);
            assert_eq!(got, expected, "{method} at {workers} workers");
        }
    }
}

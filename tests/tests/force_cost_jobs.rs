//! The quantum-force cost model as a job: `task.force_cost` on a
//! resource estimate.
//!
//! # The independent route
//!
//! The job assembles the derivative Hamiltonians of a Hellmann–Feynman force
//! from the nuclear gradient's own derivative integrals, by polarisation of
//! a density-contracted quadratic form. This file assembles the same
//! coefficients a way that shares none of that: it **finite-differences the
//! integrals themselves**. The value integrals are built at displaced
//! geometries, transformed with the reference geometry's orbital
//! coefficients held fixed — basis functions moving with their atoms — and
//! differenced with a five-point stencil. The frozen core's Coulomb and
//! exchange enter the one-body part the same way, from value integrals.
//!
//! Those coefficients go straight into `qemicore_estim::force_cost::run`,
//! and the claim is that the job reports what that call reports: the same
//! count, the same components, the same rule and confidence, and for a
//! refusal the same error, unchanged.

use std::fmt::Write as _;

use qemicore_basis::BasisSet;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{CalcResult, ForceCostInfo, Status};
use qemicore_common::units::Length;
use qemicore_estim::force_cost::{self, Derivative as ForceDerivative, Estimator, Options};
use qemicore_estim::grouping::Commutation;
use qemicore_estim::pauli_estimation::Allocation;
use qemicore_estim::stats::Confidence;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;

/// A molecule on the z axis, heights in Angstrom.
struct System {
    symbols: &'static [&'static str],
    heights: &'static [f64],
    /// Orbitals of the active window and of the core below it.
    active: &'static [usize],
    core: &'static [usize],
}

const H2: System = System {
    symbols: &["H", "H"],
    heights: &[0.0, 0.74],
    active: &[0, 1],
    core: &[],
};

/// Lithium hydride: two electrons in the highest occupied and the lowest
/// virtual orbital, over a frozen lithium 1s core.
const LIH: System = System {
    symbols: &["Li", "H"],
    heights: &[0.0, 1.60],
    active: &[1, 2],
    core: &[0],
};

impl System {
    fn geom(&self) -> String {
        let mut text = String::new();
        for (symbol, z) in self.symbols.iter().zip(self.heights) {
            let _ = writeln!(text, "{symbol} 0 0 {z}");
        }
        text
    }

    fn job(&self, force_cost: &str) -> JobSpec {
        JobSpec::from_json(&format!(
            r#"{{"mol":{{"geom":{:?}}},
                "method":{{"method":"RHF","basis":"STO-3G"}},
                "task":{{"prop":"resource",
                         "active_space":{{"electrons":2,"orbitals":2}}{force_cost}}}}}"#,
            self.geom()
        ))
        .expect("job")
    }

    /// The molecule with one coordinate displaced, in Bohr.
    fn molecule(&self, moved: Option<(usize, usize, f64)>) -> Molecule {
        let atoms = self
            .symbols
            .iter()
            .zip(self.heights)
            .enumerate()
            .map(|(index, (symbol, z))| {
                let mut position = [0.0, 0.0, Length::angstrom(*z).as_bohr()];
                if let Some((atom, axis, by)) = moved
                    && atom == index
                {
                    position[axis] += by;
                }
                Atom::new(symbol, Point::bohr(position[0], position[1], position[2])).unwrap()
            })
            .collect();
        Molecule::new(atoms, 0, 1).unwrap()
    }
}

fn run(spec: &JobSpec) -> CalcResult {
    qemicore_workflow::execute(&Ctx::new(), spec).expect("execution")
}

fn block(result: &CalcResult) -> &ForceCostInfo {
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    result
        .resource
        .as_ref()
        .expect("a resource estimate")
        .force_cost
        .as_ref()
        .expect("a force cost")
}

/// The active-space Hamiltonian's integrals at one geometry, with the
/// orbital coefficients given: `h_pq` with the core folded in, and
/// `(pq|rs)`, by explicit contraction of the value integrals.
fn active_integrals(
    system: &System,
    mol: &Molecule,
    coefficients: &Matrix<f64>,
) -> (Vec<f64>, Vec<f64>) {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let basis = BasisSet::build("STO-3G", mol).unwrap();
    let n = basis.n_functions();
    let one = |operator| {
        engine
            .one_electron(&ctx, mol, &basis, operator, Derivative::Value)
            .unwrap()
    };
    let (kinetic, nuclear) = (
        one(OneElectronOperator::Kinetic),
        one(OneElectronOperator::NuclearAttraction),
    );
    let eri = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .unwrap();
    let c = |mu: usize, orbital: usize| coefficients.get(mu, orbital);
    // (ab|cd) over four molecular orbitals.
    let two = |a: usize, b: usize, cc: usize, d: usize| {
        let mut sum = 0.0;
        for mu in 0..n {
            for nu in 0..n {
                for la in 0..n {
                    for si in 0..n {
                        sum += c(mu, a)
                            * c(nu, b)
                            * c(la, cc)
                            * c(si, d)
                            * eri[((mu * n + nu) * n + la) * n + si];
                    }
                }
            }
        }
        sum
    };
    let m = system.active.len();
    let mut one_body = vec![0.0; m * m];
    let mut two_body = vec![0.0; m * m * m * m];
    for (p, &op) in system.active.iter().enumerate() {
        for (q, &oq) in system.active.iter().enumerate() {
            let mut element = 0.0;
            for mu in 0..n {
                for nu in 0..n {
                    element += c(mu, op) * c(nu, oq) * (kinetic.get(mu, nu) + nuclear.get(mu, nu));
                }
            }
            for &i in system.core {
                element += 2.0 * two(op, oq, i, i) - two(op, i, oq, i);
            }
            one_body[p * m + q] = element;
            for (r, &or) in system.active.iter().enumerate() {
                for (s, &os) in system.active.iter().enumerate() {
                    two_body[((p * m + q) * m + r) * m + s] = two(op, oq, or, os);
                }
            }
        }
    }
    (one_body, two_body)
}

/// The derivative Hamiltonians by a five-point finite difference of the
/// integrals, one per nuclear coordinate, atom by atom.
fn finite_difference(system: &System, spec: &JobSpec) -> Vec<ForceDerivative> {
    let ctx = Ctx::new();
    let reference = system.molecule(None);
    let basis = BasisSet::build("STO-3G", &reference).unwrap();
    let settings = qemicore_workflow::settings::resolve(spec).unwrap().scf;
    let converged =
        qemicore_scf::rhf::run_with(&ctx, &reference, &basis, &MdEngine::new(), settings, None)
            .unwrap();
    let coefficients = &converged.coefficients;
    let m = system.active.len();
    let h = 2e-3;
    let mut out = Vec::new();
    for atom in 0..system.symbols.len() {
        for axis in 0..3 {
            let at = |by: f64| {
                active_integrals(
                    system,
                    &system.molecule(Some((atom, axis, by))),
                    coefficients,
                )
            };
            let (plus2, plus1, minus1, minus2) = (at(2.0 * h), at(h), at(-h), at(-2.0 * h));
            let stencil = |index: usize, pick: &dyn Fn(&(Vec<f64>, Vec<f64>)) -> f64| {
                let _ = index;
                let value = (-pick(&plus2) + 8.0 * pick(&plus1) - 8.0 * pick(&minus1)
                    + pick(&minus2))
                    / (12.0 * h);
                // An integral that vanishes by symmetry differences to
                // rounding, not to zero.
                if value.abs() < 1e-8 { 0.0 } else { value }
            };
            let mut one_body = Matrix::zeros(m, m);
            for p in 0..m {
                for q in 0..m {
                    one_body.set(p, q, stencil(p * m + q, &|set| set.0[p * m + q]));
                }
            }
            let two_body = (0..m * m * m * m)
                .map(|index| stencil(index, &|set| set.1[index]))
                .collect();
            out.push(ForceDerivative { one_body, two_body });
        }
    }
    out
}

fn options(estimator: Estimator, basis: Confidence) -> Options {
    Options {
        epsilon: 1e-4,
        failure_probability: 0.05,
        estimator,
        basis,
    }
}

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance * a.abs().max(b.abs()).max(1.0)
}

fn agrees_with_the_estimator(system: &System) {
    let spec = system.job(r#","force_cost":{}"#);
    let result = run(&spec);
    let reported = block(&result);
    let components = finite_difference(system, &spec);
    let direct = force_cost::run(
        &Ctx::new(),
        &components,
        None,
        &options(Estimator::FermionicShadows, Confidence::Bound),
    )
    .expect("the estimator's own count");

    assert_eq!(reported.components.len(), direct.components.len());
    assert_eq!(reported.components.len(), system.symbols.len() * 3);
    for (index, (job, reference)) in reported
        .components
        .iter()
        .zip(&direct.components)
        .enumerate()
    {
        assert_eq!(
            (job.atom, job.axis.as_str()),
            (index / 3, ["x", "y", "z"][index % 3])
        );
        assert_eq!(job.rdm_terms, reference.rdm_terms, "component {index}");
        assert_eq!(job.pauli_terms, reference.pauli_terms, "component {index}");
        assert!(
            close(job.one_norm, reference.one_norm, 1e-7),
            "component {index}: λ {} against {}",
            job.one_norm,
            reference.one_norm
        );
        assert!(close(job.rdm_weight, reference.rdm_weight, 1e-7));
    }
    // A molecule on the z axis has a force along z only, and one that the
    // two atoms feel with opposite sign: the transverse components vanish.
    for (index, component) in reported.components.iter().enumerate() {
        assert_eq!(
            component.one_norm == 0.0,
            index % 3 != 2,
            "component {index}"
        );
    }
    assert_eq!(reported.distinct_strings, direct.distinct_strings);
    assert_eq!(reported.settings, direct.settings);
    assert!(
        close(
            reported.state_preparations as f64,
            direct.state_preparations as f64,
            1e-6
        ),
        "{} against {}",
        reported.state_preparations,
        direct.state_preparations
    );
    assert!(reported.state_preparations > 0);
    // The label and the rule are the estimator's.
    assert_eq!(reported.confidence, "bound");
    assert_eq!(direct.basis, Confidence::Bound);
    assert_eq!(reported.rule, direct.rule);
    assert!(reported.excluded.starts_with(force_cost::EXCLUDED));
    assert!(reported.excluded.contains("reorthonormalisation"));
    assert!(
        reported
            .included
            .contains("fixed molecular-orbital coefficients")
    );
    assert_eq!(reported.orbitals, system.active.len());
    assert_eq!(
        (reported.tolerance, reported.failure_probability),
        (1e-4, 0.05)
    );
}

#[test]
fn the_job_reports_what_the_estimator_reports_for_h2() {
    agrees_with_the_estimator(&H2);
}

#[test]
fn the_frozen_core_enters_the_one_body_derivative() {
    agrees_with_the_estimator(&LIH);
    // And it matters: without the core's mean field the count is another.
    let spec = LIH.job(r#","force_cost":{}"#);
    let coreless = System { core: &[], ..LIH };
    let without = force_cost::run(
        &Ctx::new(),
        &finite_difference(&coreless, &spec),
        None,
        &options(Estimator::FermionicShadows, Confidence::Bound),
    )
    .expect("counts");
    let with = block(&run(&spec)).state_preparations;
    assert!(
        !close(with as f64, without.state_preparations as f64, 1e-3),
        "{with} against {}",
        without.state_preparations
    );
}

#[test]
fn every_estimator_the_library_counts_is_reported_as_it_counts_it() {
    let spec = H2.job("");
    let components = finite_difference(&H2, &spec);
    for (name, estimator) in [
        ("pauli_shadows", Estimator::PauliShadows),
        (
            "grouped_pauli",
            Estimator::GroupedPauli {
                commutation: Commutation::QubitWise,
                allocation: Allocation::WeightProportional,
            },
        ),
    ] {
        let result = run(&H2.job(&format!(r#","force_cost":{{"estimator":"{name}"}}"#)));
        let reported = block(&result);
        let direct = force_cost::run(
            &Ctx::new(),
            &components,
            None,
            &options(estimator, Confidence::Bound),
        )
        .expect("counts");
        assert!(reported.estimator.starts_with(name));
        assert_eq!(reported.rule, direct.rule, "{name}");
        assert_eq!(reported.settings, direct.settings, "{name}");
        assert!(
            close(
                reported.state_preparations as f64,
                direct.state_preparations as f64,
                1e-6
            ),
            "{name}: {} against {}",
            reported.state_preparations,
            direct.state_preparations
        );
    }
}

#[test]
fn the_library_s_refusals_are_the_job_s_error_unchanged() {
    let components = finite_difference(&H2, &H2.job(""));
    for (request, estimator, basis) in [
        (
            r#""estimator":"number_conserving_shadows""#,
            Estimator::NumberConservingShadows,
            Confidence::Bound,
        ),
        (
            r#""confidence":"estimate""#,
            Estimator::FermionicShadows,
            Confidence::Estimate,
        ),
        (
            r#""estimator":"pauli_shadows","confidence":"estimate""#,
            Estimator::PauliShadows,
            Confidence::Estimate,
        ),
    ] {
        let direct = force_cost::run(&Ctx::new(), &components, None, &options(estimator, basis))
            .expect_err("the library refuses");
        assert_eq!(direct.code(), "UNSUPPORTED");
        let result = run(&H2.job(&format!(r#","force_cost":{{{request}}}"#)));
        assert_eq!(result.status, Status::Fail, "{request}");
        assert_eq!(result.error.as_ref(), Some(&direct), "{request}");
        assert!(
            result.resource.is_none(),
            "{request}: no count beside a refusal"
        );
    }
    // A malformed target is the library's refusal as well.
    let result = run(&H2.job(r#","force_cost":{"tolerance":-1.0}"#));
    let direct = force_cost::run(
        &Ctx::new(),
        &components,
        None,
        &Options {
            epsilon: -1.0,
            ..options(Estimator::FermionicShadows, Confidence::Bound)
        },
    )
    .expect_err("refused");
    assert_eq!(result.error.as_ref(), Some(&direct));
}

#[test]
fn the_multiplied_out_counts_are_plain_arithmetic() {
    let default = run(&H2.job(r#","force_cost":{}"#));
    let reported = block(&default);
    let queries = default.resource.as_ref().expect("resource").queries;
    assert_eq!(reported.optimization_steps, 30);
    assert_eq!(
        reported.preparations_per_geometry_step,
        reported.state_preparations
    );
    assert_eq!(
        reported.preparations_per_optimization,
        30 * reported.state_preparations
    );
    assert_eq!(
        reported.queries_per_preparation.to_bits(),
        queries.to_bits()
    );
    assert_eq!(
        reported.queries_per_force.to_bits(),
        (reported.state_preparations as f64 * queries).to_bits()
    );
    assert_eq!(
        reported.queries_per_optimization.to_bits(),
        ((30 * reported.state_preparations) as f64 * queries).to_bits()
    );
    assert!(reported.arithmetic.contains("Plain arithmetic"));

    let seven = run(&H2.job(r#","force_cost":{"optimization_steps":7}"#));
    let other = block(&seven);
    assert_eq!(other.state_preparations, reported.state_preparations);
    assert_eq!(
        other.preparations_per_optimization,
        7 * other.state_preparations
    );

    // A looser force needs fewer preparations, by the square of the ratio
    // up to the rounding of a count.
    let loose = run(&H2.job(r#","force_cost":{"tolerance":1e-3}"#));
    let ratio = reported.state_preparations as f64 / block(&loose).state_preparations as f64;
    assert!((ratio - 100.0).abs() < 1.0, "{ratio}");

    // The estimate beside it is the estimate of the same job without it.
    let plain = run(&H2.job(""));
    let (with, without) = (
        default.resource.as_ref().expect("resource"),
        plain.resource.as_ref().expect("resource"),
    );
    assert!(without.force_cost.is_none());
    assert_eq!(with.lambda.to_bits(), without.lambda.to_bits());
    assert_eq!(with.queries.to_bits(), without.queries.to_bits());
}

#[test]
fn the_request_is_resolved_into_the_run_id_and_refused_where_it_cannot_be_answered() {
    let id = |spec: &JobSpec| {
        qemicore_workflow::settings::canonical_spec(spec)
            .expect("resolves")
            .content_hash()
            .expect("hashes")
    };
    let sparse = H2.job(r#","force_cost":{}"#);
    let spelled = H2.job(
        r#","force_cost":{"tolerance":1e-4,"failure_probability":0.05,
            "estimator":"Fermionic_Shadows","confidence":"bound","optimization_steps":30}"#,
    );
    assert_eq!(id(&sparse), id(&spelled));
    assert_ne!(id(&sparse), id(&H2.job("")));
    assert_ne!(
        id(&sparse),
        id(&H2.job(r#","force_cost":{"tolerance":2e-4}"#))
    );
    assert_eq!(run(&sparse).run.id, run(&spelled).run.id);

    let refused = |json: &str| {
        qemicore_workflow::execute(&Ctx::new(), &JobSpec::from_json(json).expect("job"))
            .expect_err("refused")
    };
    let geom = H2.geom();
    let energy = refused(&format!(
        r#"{{"mol":{{"geom":{geom:?}}},"method":{{"method":"RHF","basis":"STO-3G"}},
            "task":{{"prop":"energy","force_cost":{{}}}}}}"#
    ));
    assert_eq!(energy.code(), "INVALID_INPUT");
    assert!(
        energy.to_string().contains("task.prop = \"resource\""),
        "{energy}"
    );
    let spaceless = refused(&format!(
        r#"{{"mol":{{"geom":{geom:?}}},"method":{{"method":"RHF","basis":"STO-3G"}},
            "task":{{"prop":"resource","force_cost":{{}}}}}}"#
    ));
    assert!(
        spaceless.to_string().contains("task.active_space"),
        "{spaceless}"
    );
    let wide = refused(
        r#"{"mol":{"geom":"O 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469"},
            "method":{"method":"RHF","basis":"6-31G"},
            "task":{"prop":"resource","active_space":{"electrons":4,"orbitals":9},
                     "force_cost":{}}}"#,
    );
    assert_eq!(wide.code(), "UNSUPPORTED");
    assert!(
        wide.to_string().contains("at most 8 active orbitals"),
        "{wide}"
    );
    for (member, message) in [
        (r#""estimator":"vqe""#, "expected one of"),
        (r#""confidence":"certain""#, "expected one of"),
        (r#""optimization_steps":0"#, "at least one geometry step"),
    ] {
        let error = refused(&format!(
            r#"{{"mol":{{"geom":{geom:?}}},"method":{{"method":"RHF","basis":"STO-3G"}},
                "task":{{"prop":"resource","active_space":{{"electrons":2,"orbitals":2}},
                         "force_cost":{{{member}}}}}}}"#
        ));
        assert!(error.to_string().contains(message), "{error}");
    }
    // The planner refuses what the run refuses.
    let planned = qemicore_workflow::plan(
        &JobSpec::from_json(&format!(
            r#"{{"mol":{{"geom":{geom:?}}},"method":{{"method":"RHF","basis":"STO-3G"}},
                "task":{{"prop":"energy","force_cost":{{}}}}}}"#
        ))
        .expect("job"),
        1 << 30,
    )
    .expect_err("refused");
    assert_eq!(planned, energy);
}

#[test]
fn the_count_is_bitwise_the_same_at_any_thread_count_and_stops_when_cancelled() {
    let spec = LIH.job(r#","force_cost":{}"#);
    let at = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| run(&spec))
    };
    let reference = at(1);
    let one = block(&reference);
    for threads in [2, 5] {
        let other = at(threads);
        let many = block(&other);
        assert_eq!(many.state_preparations, one.state_preparations);
        for (a, b) in one.components.iter().zip(&many.components) {
            assert_eq!(
                a.one_norm.to_bits(),
                b.one_norm.to_bits(),
                "{threads} threads"
            );
            assert_eq!(a.rdm_weight.to_bits(), b.rdm_weight.to_bits());
        }
    }
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    // A cancelled job is a failed result that says so, or the error itself.
    let cancelled = match qemicore_workflow::execute(&ctx, &spec) {
        Ok(result) => result.error.expect("a cancelled job has no count"),
        Err(error) => error,
    };
    assert_eq!(cancelled.code(), "CANCELLED");
    // The derivative assembly itself honours the token and the ceiling.
    let reference = LIH.molecule(None);
    let basis = BasisSet::build("STO-3G", &reference).unwrap();
    let settings = qemicore_workflow::settings::resolve(&spec).unwrap().scf;
    let converged = qemicore_scf::rhf::run_with(
        &Ctx::new(),
        &reference,
        &basis,
        &MdEngine::new(),
        settings,
        None,
    )
    .unwrap();
    let space = qemicore_corr::active::ActiveSpace {
        core: vec![0],
        active: vec![1, 2],
        electrons: 2,
    };
    assert!(matches!(
        qemicore_workflow::force_cost::run(
            &ctx,
            &reference,
            &basis,
            &converged.coefficients,
            &space
        ),
        Err(QError::Cancelled { .. })
    ));
    let starved = Ctx::new().with_memory_limit(64);
    let refused = qemicore_workflow::force_cost::run(
        &starved,
        &reference,
        &basis,
        &converged.coefficients,
        &space,
    )
    .expect_err("no room");
    assert_eq!(refused.code(), "MEM_EXCEEDED");
    let nine = qemicore_corr::active::ActiveSpace {
        core: vec![],
        active: (0..9).collect(),
        electrons: 2,
    };
    let too_many = qemicore_workflow::force_cost::run(
        &Ctx::new(),
        &reference,
        &basis,
        &converged.coefficients,
        &nine,
    )
    .expect_err("past the ceiling");
    assert_eq!(too_many.code(), "UNSUPPORTED");
    // The library's own assembly agrees with the finite differences term by
    // term, not only through the count.
    let analytic = qemicore_workflow::force_cost::run(
        &Ctx::new(),
        &reference,
        &basis,
        &converged.coefficients,
        &space,
    )
    .expect("assembles");
    let numeric = finite_difference(&LIH, &spec);
    for (a, n) in analytic.iter().zip(&numeric) {
        for p in 0..2 {
            for q in 0..2 {
                assert!((a.one_body.get(p, q) - n.one_body.get(p, q)).abs() < 1e-8);
            }
        }
        for (x, y) in a.two_body.iter().zip(&n.two_body) {
            assert!((x - y).abs() < 1e-8, "{x} against {y}");
        }
    }
}

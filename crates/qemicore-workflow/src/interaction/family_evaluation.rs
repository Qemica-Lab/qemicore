//! Exercise the production evaluator with canonical-frame family candidates.
//! This test harness is not ordinary automatic dispatch or cache validation.
use super::*;
use family_provider::Provider;
use qemicore_corr::mp2;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Repulsion};
use qemicore_resource::encoding::{self, BlockEncoding};
use serde_json::json;

pub(super) fn job(method: &str, geometry: &str, multiplicity: usize) -> JobSpec {
    JobSpec::from_json(&json!({
        "mol":{"geom":geometry,"mult":multiplicity},
        "method":{"method":method,"basis":"STO-3G"},
        "task":{"prop":"resource","precision":0.001},
        "engine":{"interaction":{"kind":"spectral","cholesky_threshold":1e-12,"spectral_threshold":0.02},
            "convergence":1e-10,"max_iterations":256,"stability":{"mode":"off"}}
    }).to_string()).unwrap()
}

pub(super) fn controls(n: usize, objective: &str) -> family_config::Resolved {
    family_config::resolve(
        &serde_json::from_value(json!({
            "cholesky_threshold":1e-12,"replacement_target_ha":100.,"objective":"logical_toffolis",
            "candidates":[{"kind":"spectral","spectral_threshold":0.02},
                {"kind":"thc","rank":n}, {"kind":"thc","rank":n*(n+1)/2}],
            "thc":{"max_iterations":0,"objective":objective}
        }))
        .unwrap(),
    )
    .unwrap()
}

pub(super) fn source(ctx: &Ctx, input: &Input<'_>) -> (cholesky::Cholesky, Vec<Matrix<f64>>) {
    let n = input.basis.n_functions();
    let cd =
        cholesky::decompose_direct(ctx, &input.basis, 1e-12, Screening { threshold: 0. }).unwrap();
    let vectors = cd
        .vectors
        .chunks_exact(n * n)
        .map(|row| {
            Matrix::from_col_major(n, n, row.to_vec())
                .unwrap()
                .transpose()
        })
        .collect();
    (cd, vectors)
}

pub(super) fn one(ctx: &Ctx, input: &Input<'_>, op: OneElectronOperator) -> Matrix<f64> {
    MdEngine
        .one_electron(ctx, &input.mol, &input.basis, op, Derivative::Value)
        .unwrap()
}

pub(super) fn report(
    ctx: &Ctx,
    input: &Input<'_>,
    cd: &cholesky::Cholesky,
    model: model::Model<'_, '_>,
) -> FactorizationInfo {
    FactorizationInfo {
        rank: cd.rank,
        pairs: cd.nbf * cd.nbf,
        residual: cd.residual,
        compression: cd.compression(),
        interaction: Some(InteractionInfo {
            family: None,
            convention: CONVENTION.into(),
            request: input.spec.engine.interaction.clone().unwrap(),
            basis_hash: basis_hash(input).unwrap(),
            retained_hash: retained_hash(ctx, cd.nbf, model.factor_count(), |i| {
                model.reconstruct(ctx, i)
            })
            .unwrap(),
            source_rank: cd.rank,
            source_residual_trace: cd.residual_trace,
            spectral_eigenvectors: None,
            thc: None,
            selection: None,
            resource: None,
            properties: None,
            limitations: OMISSION.into(),
        }),
    }
}

fn dense(factors: &[Matrix<f64>]) -> Repulsion {
    let n = factors[0].rows();
    let mut eri = vec![0.; n.pow(4)];
    for w in factors {
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        eri[((p * n + q) * n + r) * n + s] += w.get(p, q) * w.get(r, s);
                    }
                }
            }
        }
    }
    Repulsion::Dense(eri)
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-10, "{a} != {b}");
}

fn same_density(a: &Matrix<f64>, b: &Matrix<f64>) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
        assert!((x - y).abs() < 1e-9, "density {x} != {y}");
    }
}

// Dense SCF is the independent energy/density oracle, not the reported cost
// basis. Lambda is basis-dependent: compare its independent tensor expression
// in the exact retained-provider frame and bind that frame's hash separately.
fn reference_frame(
    ctx: &Ctx,
    input: &Input<'_>,
    provider: &dyn TwoElectron<Value = f64>,
    bytes: u64,
    factors: &[Matrix<f64>],
    result: &CalcResult,
) -> Matrix<f64> {
    let overlap = one(ctx, input, OneElectronOperator::Overlap);
    let core = one(ctx, input, OneElectronOperator::Kinetic)
        .axpy(1., &one(ctx, input, OneElectronOperator::NuclearAttraction))
        .unwrap();
    let eri = dense(factors);
    let h = fb::Hamiltonian {
        overlap: &overlap,
        core: &core,
        interaction: &eri,
        constant: Energy::hartree(input.mol.nuclear_repulsion().unwrap()),
    };
    let native = fb::Hamiltonian {
        interaction: provider,
        ..h
    };
    let settings = config::settings(&input.resolved, bytes);
    let occ = input.mol.occupation().unwrap();
    if input.spec.method.method == "ROHF" {
        let convention = if input.spec.engine.rohf_convention.as_deref() == Some("davidson") {
            qemicore_scf::rohf::Convention::Davidson
        } else {
            qemicore_scf::rohf::Convention::Roothaan
        };
        let state = fb::run_rohf(ctx, h, occ, settings, convention, None).unwrap();
        let retained = fb::run_rohf(ctx, native, occ, settings, convention, None).unwrap();
        close(result.energy.scf, state.energy_total);
        close(result.energy.scf, retained.energy_total);
        same_density(&state.density_alpha, &retained.density_alpha);
        same_density(&state.density_beta, &retained.density_beta);
        retained.coefficients
    } else if occ.alpha != occ.beta || input.spec.method.method == "UHF" {
        let state = fb::run_uhf(ctx, h, occ, settings, None).unwrap();
        let retained = fb::run_uhf(ctx, native, occ, settings, None).unwrap();
        close(result.energy.scf, state.energy_total);
        close(result.energy.scf, retained.energy_total);
        same_density(&state.alpha.density, &retained.alpha.density);
        same_density(&state.beta.density, &retained.beta.density);
        retained.alpha.coefficients
    } else {
        let state = fb::run_rhf(ctx, h, occ.alpha, settings, None).unwrap();
        let retained = fb::run_rhf(ctx, native, occ.alpha, settings, None).unwrap();
        close(result.energy.scf, state.energy_total);
        close(result.energy.scf, retained.energy_total);
        same_density(&state.density, &retained.density);
        if input.spec.method.method == "MP2" {
            let correlation = mp2::run(
                ctx,
                eri.as_dense().unwrap(),
                &state.coefficients,
                &state.orbital_energies,
                occ.alpha,
                mp2::Mp2Settings {
                    frozen_core: Some(input.resolved.frozen_core),
                    fno_threshold: input.resolved.fno_threshold,
                },
            )
            .unwrap();
            close(result.energy.correlation.unwrap(), correlation.correlation);
            close(
                result.energy.total,
                state.energy_total + correlation.correlation,
            );
        }
        retained.coefficients
    }
}

fn project(w: &Matrix<f64>, c: &Matrix<f64>) -> Matrix<f64> {
    let mut out = Matrix::zeros(c.cols(), c.cols());
    for i in 0..c.cols() {
        for j in 0..c.cols() {
            let mut sum = 0.;
            for p in 0..c.rows() {
                for q in 0..c.rows() {
                    sum += c.get(p, i) * w.get(p, q) * c.get(q, j);
                }
            }
            out.set(i, j, sum);
        }
    }
    out
}

fn full_normalization(
    ctx: &Ctx,
    input: &Input<'_>,
    model: model::Model<'_, '_>,
    c: &Matrix<f64>,
    factors: &[Matrix<f64>],
    result: &CalcResult,
) {
    if input.spec.task.active_space.is_some() {
        return;
    }
    let core = one(ctx, input, OneElectronOperator::Kinetic)
        .axpy(1., &one(ctx, input, OneElectronOperator::NuclearAttraction))
        .unwrap();
    let h = project(&core, c);
    let vectors: Vec<_> = factors.iter().map(|w| project(w, c)).collect();
    let eri = dense(&vectors);
    let norm = qemicore_resource::hamiltonian::lambda(&h, eri.as_dense().unwrap()).unwrap();
    let report = result.resource.as_ref().unwrap();
    close(report.lambda, norm.total());
    let corrected = encoding::corrected_one_body(&h, eri.as_dense().unwrap()).unwrap();
    for row in &report.encodings {
        let expected = match row.encoding.as_str() {
            "single-factorization" => encoding::lambda_single(&corrected, &vectors).unwrap(),
            "double-factorization" => {
                let spectral = DoubleFactorized::from_vectors(ctx, &vectors, 0.).unwrap();
                encoding::lambda_double(ctx, &corrected, spectral.summary()).unwrap()
            }
            "tensor-hypercontraction" => {
                let model::Model::SelectedThc { fit, back, .. } = model else {
                    panic!("THC row needs original fit")
                };
                let map = back.transpose().matmul(c).unwrap();
                let view = fit.transform(ctx, &map).unwrap();
                encoding::thc::analyze_transformed(
                    ctx,
                    &h,
                    &view,
                    report.precision,
                    input.resolved.encoding.as_ref().unwrap().precision,
                )
                .unwrap()
                .lambda
            }
            other => panic!("unexpected encoding {other}"),
        };
        close(row.lambda, expected.total());
    }
}

fn check_costs(input: &Input<'_>, result: &CalcResult) {
    let report = result.resource.as_ref().unwrap();
    let widths = input.resolved.encoding.as_ref().unwrap().precision;
    for row in &report.encodings {
        let inputs = encoding::Inputs {
            spin_orbitals: 2 * report.orbitals,
            lambda: row.lambda,
            precision: report.precision,
            coefficient_bits: widths.coefficient_bits,
        };
        let cost = match row.encoding.as_str() {
            "single-factorization" => {
                encoding::SingleFactorization { rank: row.rank }.cost(&inputs)
            }
            "double-factorization" => encoding::DoubleFactorization {
                rank: row.rank,
                eigenvectors: row.eigenvectors.unwrap(),
                rotation_bits: widths.rotation_bits,
            }
            .cost(&inputs),
            "tensor-hypercontraction" => encoding::TensorHypercontraction {
                rank: row.rank,
                rotation_bits: widths.rotation_bits,
            }
            .cost(&inputs),
            other => panic!("unexpected encoding {other}"),
        }
        .unwrap();
        assert_eq!(
            (row.toffolis, row.logical_qubits, row.steps),
            (cost.toffolis, cost.logical_qubits, cost.steps)
        );
    }
}

fn evaluate_family(spec: &JobSpec, objective: &str) -> Vec<(Energy, CalcResult)> {
    let ctx = Ctx::new();
    let mut input = load(&ctx, spec).unwrap();
    let (cd, vectors) = source(&ctx, &input);
    let n = input.basis.n_functions();
    let controls = controls(n, objective);
    let overlap = one(&ctx, &input, OneElectronOperator::Overlap);
    let frame = selection::frame::build(
        &ctx,
        &overlap,
        &vectors,
        input.resolved.scf.linear_dependency_threshold,
    )
    .unwrap();
    let mut results = Vec::new();
    for index in 0..controls.spec().candidates.len() {
        input.spec.engine.interaction = Some(controls.request(index).unwrap());
        let value = family_provider::with_provider(&ctx, &frame, &controls, index, |candidate| {
            assert!(candidate.provider.operator().supports_density_differences());
            let factors = (0..vectors.len())
                .map(|l| candidate.provider.reconstruct(&ctx, l))
                .collect::<Result<Vec<_>>>()?;
            let model = match &candidate.provider {
                Provider::Spectral { ao, .. } => model::Model::Spectral(*ao),
                Provider::Thc { fit, ao } => model::Model::SelectedThc {
                    fit,
                    ao,
                    back: &frame.back,
                },
            };
            let mut source = report(&ctx, &input, &cd, model);
            match &candidate.provider {
                Provider::Spectral { fit, .. } => {
                    source.interaction.as_mut().unwrap().spectral_eigenvectors =
                        Some(fit.summary().eigenvectors);
                }
                Provider::Thc { fit, .. } => {
                    source.interaction.as_mut().unwrap().thc = Some(selection_report::fit(fit));
                }
            }
            let expected = source.interaction.as_ref().unwrap().retained_hash.clone();
            let mut result = initial_result(&ctx, &input)?;
            evaluate(
                &ctx,
                &input,
                model,
                candidate.provider.mean_field_workspace_bytes()?,
                source,
                &mut result,
                &ctx,
            )?;
            let coefficients = reference_frame(
                &ctx,
                &input,
                model.provider(),
                candidate.provider.mean_field_workspace_bytes()?,
                &factors,
                &result,
            );
            full_normalization(&ctx, &input, model, &coefficients, &factors, &result);
            let binding = result
                .factorization
                .as_ref()
                .unwrap()
                .interaction
                .as_ref()
                .unwrap();
            assert_eq!(binding.retained_hash, expected);
            assert!(binding.properties.is_some() && binding.resource.is_some());
            let provenance = binding.resource.as_ref().unwrap();
            let kind = if input.spec.method.method == "ROHF" {
                "rohf"
            } else if input.mol.multiplicity != 1 || input.spec.method.method == "UHF" {
                "alpha"
            } else {
                "restricted"
            };
            assert_eq!(provenance.frame, kind);
            assert_eq!(
                provenance.coefficients_hash,
                content_hash(
                    &(
                        binding.basis_hash.as_str(),
                        overlap.as_slice(),
                        coefficients.as_slice(),
                        kind
                    ),
                    "retained-resource-frame/1",
                )?
                .to_string()
            );
            check_costs(&input, &result);
            Ok((candidate.replacement_bound, result))
        })
        .unwrap();
        results.push(value);
    }
    results
}

#[test]
fn actual_reference_rows_drive_selection_and_retain_the_evaluated_result() {
    let spec = job("MP2", "H 0 0 0\nH 0 0 0.74", 1);
    for objective in ["factors", "integrals"] {
        let results = evaluate_family(&spec, objective);
        let ctx = Ctx::new();
        let mut decision = family_decision::Decision::new(Energy::hartree(100.)).unwrap();
        let mut winner = None;
        let mut enumerated = Vec::new();
        for (index, (bound, result)) in results.into_iter().enumerate() {
            let rows = &result.resource.as_ref().unwrap().encodings;
            assert!(bound.as_hartree() <= 100. && !rows.is_empty());
            for (row_index, row) in rows.iter().enumerate() {
                enumerated.push((
                    row.toffolis,
                    row.logical_qubits,
                    row.steps,
                    index,
                    row_index,
                ));
            }
            let (_, replace) = decision.consider(&ctx, bound, rows).unwrap();
            if replace {
                winner = Some(result);
            }
        }
        assert_eq!(decision.seen(), 3);
        let expected = enumerated.into_iter().min().unwrap();
        let chosen = decision.choice().unwrap();
        assert_eq!(
            (chosen.candidate, chosen.row.unwrap()),
            (expected.3, expected.4)
        );
        let winner = winner.unwrap();
        let row = &winner.resource.as_ref().unwrap().encodings[chosen.row.unwrap()];
        assert_eq!(
            (row.toffolis, row.logical_qubits, row.steps),
            (expected.0, expected.1, expected.2)
        );
    }
}

#[test]
fn actual_open_shell_and_both_rohf_conventions_consume_transported_models() {
    for (method, convention) in [
        ("UHF", None),
        ("ROHF", Some("roothaan")),
        ("ROHF", Some("davidson")),
    ] {
        let mut spec = job(method, "H 0 0 0\nH 0 0 0.85\nH 0 0 1.8", 2);
        spec.engine.rohf_convention = convention.map(str::to_string);
        assert_eq!(evaluate_family(&spec, "factors").len(), 3);
    }
}

#[test]
fn active_costs_preserve_each_candidates_full_classical_reference() {
    let spec = job("MP2", "H 0 0 0\nH 0 0 0.74\nH 0 0 2.5\nH 0 0 3.24", 1);
    let full = evaluate_family(&spec, "factors");
    let mut active = spec;
    active.task.active_space = Some(
        serde_json::from_value(json!({"selection":"window","electrons":2,"orbitals":2})).unwrap(),
    );
    let projected = evaluate_family(&active, "factors");
    for ((bound, a), (other, b)) in full.iter().zip(&projected) {
        assert_eq!(bound, other);
        assert_eq!(a.energy, b.energy);
        assert_eq!(a.props, b.props);
        assert_eq!(a.diag, b.diag);
        assert_eq!(a.resource.as_ref().unwrap().orbitals, 4);
        assert_eq!(b.resource.as_ref().unwrap().orbitals, 2);
    }
}

#[test]
fn shared_evaluator_preserves_callers_nonidentity_annotations_and_failed_status() {
    let mut spec = job("MP2", "H 0 0 0\nH 0 0 0.74", 1);
    spec.task.intent = Some("family evaluator regression".into());
    spec.task.experiment = Some("caller-only provenance".into());
    let canonical = canonical(&spec).unwrap();
    assert!(canonical.task.intent.is_none() && canonical.task.experiment.is_none());
    let ctx = Ctx::new();
    let result = execute(&ctx, &spec).unwrap();
    assert_eq!(result.status, Status::Warn);
    assert!(result.error.is_none() && result.diag.converged);
    assert_eq!(result.run.intent, spec.task.intent);
    assert_eq!(result.run.experiment, spec.task.experiment);
    assert_eq!(ctx.memory().used(), 0);
    spec.engine.max_iterations = Some(1);
    spec.mol.geom = "H 0 0 0\nH 0 0 0.85\nH 0 0 1.8".into();
    spec.mol.mult = 2;
    let failed = execute(&ctx, &spec).unwrap();
    assert_eq!(failed.status, Status::Fail);
    assert!(failed.error.is_some() && !failed.diag.converged);
    assert_eq!(failed.run.intent, spec.task.intent);
    assert_eq!(failed.run.experiment, spec.task.experiment);
    assert_eq!(ctx.memory().used(), 0);
}

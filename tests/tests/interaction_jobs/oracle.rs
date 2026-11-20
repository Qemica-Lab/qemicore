use qemicore_basis::BasisSet;
use qemicore_common::{
    ctx::Ctx,
    schema::{interaction::InteractionSpec, job::JobSpec, result::CalcResult},
    units::Energy,
};
use qemicore_corr::mp2;
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening, cholesky,
    repulsion::Repulsion,
};
use qemicore_resource::{encoding::DoubleFactorized, thc};
use qemicore_scf::{finite_basis as fb, rohf::Convention};
use qemicore_tensor::{dense::Matrix, mean_field::TwoElectron};

#[path = "active_oracle.rs"]
mod active_oracle;
#[path = "allocation_oracle.rs"]
mod allocation_oracle;
#[path = "charges_oracle.rs"]
mod charges_oracle;
#[path = "ensemble_oracle.rs"]
pub(super) mod ensemble_oracle;
#[path = "fock_oracle.rs"]
mod fock_oracle;
#[path = "localization_oracle.rs"]
mod localization_oracle;
#[path = "partitions_oracle.rs"]
mod partitions_oracle;
#[path = "properties_moment_oracle.rs"]
mod properties_moment_oracle;
#[path = "properties_oracle.rs"]
mod properties_oracle;
#[path = "rank_oracle.rs"]
mod rank_oracle;
#[path = "resource_oracle.rs"]
mod resource_oracle;
#[path = "sparsity_oracle.rs"]
mod sparsity_oracle;
#[path = "spectral_oracle.rs"]
mod spectral_oracle;

#[derive(Clone, Copy)]
struct ThcFrame<'a> {
    fit: &'a thc::Factorization<'a>,
    back: Option<&'a Matrix<f64>>,
}

impl ThcFrame<'_> {
    fn map<'a>(&self, c: &'a Matrix<f64>) -> std::borrow::Cow<'a, Matrix<f64>> {
        self.back.map_or_else(
            || std::borrow::Cow::Borrowed(c),
            |b| std::borrow::Cow::Owned(b.transpose().matmul(c).unwrap()),
        )
    }
}

type ThcMatrices<'a> = Option<ThcFrame<'a>>;

pub(super) fn verify(spec: &JobSpec, result: &CalcResult) {
    let ctx = Ctx::new();
    let (canonical, resolved, mol) = reference_input(spec);
    let basis = BasisSet::build(&canonical.method.basis, &mol).unwrap();
    let request = canonical.engine.interaction.as_ref().unwrap();
    let source = source_factors(&ctx, &basis, request);
    let one = |op| {
        MdEngine
            .one_electron(&ctx, &mol, &basis, op, Derivative::Value)
            .unwrap()
    };
    let overlap = one(OneElectronOperator::Overlap);
    let core = one(OneElectronOperator::Kinetic)
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
        .unwrap();
    let check = |provider: &dyn TwoElectron<Value = f64>,
                 factors: Vec<Matrix<f64>>,
                 bytes,
                 thc: ThcMatrices<'_>| {
        let dense = Repulsion::Dense(reconstruct(&factors));
        let s = resolved.scf;
        let settings = fb::Settings {
            convergence: s.convergence,
            max_iterations: s.max_iterations,
            linear_dependency_threshold: s.linear_dependency_threshold,
            diis_space: s.diis_space,
            level_shift: Energy::hartree(s.level_shift),
            second_order: s.second_order,
            stability: s.stability,
            provider_workspace_bytes: bytes,
        };
        let h = fb::Hamiltonian {
            overlap: &overlap,
            core: &core,
            interaction: provider,
            constant: Energy::hartree(mol.nuclear_repulsion().unwrap()),
        };
        let coefficients = compare(
            &ctx,
            (&canonical, result),
            h,
            &dense,
            mol.occupation().unwrap(),
            settings,
            mp2::Mp2Settings {
                frozen_core: Some(resolved.frozen_core),
                fno_threshold: resolved.fno_threshold,
            },
        );
        localization_oracle::verify(&ctx, &canonical, result, &coefficients);
        if canonical.task.prop == "resource" {
            if canonical.task.active_space.is_some() {
                let reference =
                    fb::run_rhf(&ctx, h, mol.occupation().unwrap().alpha, settings, None).unwrap();
                active_oracle::verify(&ctx, (&canonical, result), h, &reference, &factors, thc);
            } else {
                resource_oracle::verify(
                    &ctx,
                    (&canonical, result, None, None),
                    h,
                    &coefficients,
                    &factors,
                    thc,
                );
            }
        }
    };
    if matches!(
        request,
        InteractionSpec::Thc {
            replacement_target_ha: Some(_),
            ..
        }
    ) {
        rank_oracle::with_provider(
            &ctx,
            &source,
            (&overlap, resolved.scf.linear_dependency_threshold),
            request,
            result,
            check,
        );
    } else {
        with_provider(&ctx, &source, request, check);
    }
}

fn reference_input(
    spec: &JobSpec,
) -> (
    JobSpec,
    qemicore_workflow::settings::Resolved,
    qemicore_mol::Molecule,
) {
    let canonical = qemicore_workflow::settings::canonical_spec(spec).unwrap();
    let mut legacy = canonical.clone();
    legacy.engine.interaction = None;
    legacy.engine.rohf_convention = None;
    legacy.engine.fock = Some("dense".into());
    legacy.task.prop = "energy".into();
    legacy.task.precision = None;
    legacy.task.encoding = None;
    legacy.task.active_space = None;
    legacy.task.spectral = None;
    legacy.task.sparsity = None;
    let resolved = qemicore_workflow::settings::resolve(&legacy).unwrap();
    let format = qemicore_mol::io::Format::classify(&canonical.mol.geom).unwrap();
    let mol = qemicore_mol::io::parse(
        &canonical.mol.geom,
        format,
        canonical.mol.charge,
        canonical.mol.mult,
    )
    .unwrap();
    (canonical, resolved, mol)
}

fn source_factors(ctx: &Ctx, basis: &BasisSet, request: &InteractionSpec) -> Vec<Matrix<f64>> {
    let n = basis.n_functions();
    let threshold = match request {
        InteractionSpec::Automatic { .. } => {
            panic!("explicit-job oracle requires fixed provider controls")
        }
        InteractionSpec::Spectral {
            cholesky_threshold, ..
        }
        | InteractionSpec::Thc {
            cholesky_threshold, ..
        } => *cholesky_threshold,
    };
    let cd =
        cholesky::decompose_direct(ctx, basis, threshold, Screening { threshold: 0.0 }).unwrap();
    let mut source: Vec<_> = cd
        .vectors
        .chunks_exact(n * n)
        .map(|row| {
            Matrix::from_col_major(n, n, row.to_vec())
                .unwrap()
                .transpose()
        })
        .collect();
    if source.is_empty() {
        source.push(Matrix::zeros(n, n));
    }
    source
}

fn with_provider(
    ctx: &Ctx,
    source: &[Matrix<f64>],
    request: &InteractionSpec,
    check: impl FnOnce(&dyn TwoElectron<Value = f64>, Vec<Matrix<f64>>, u64, ThcMatrices<'_>),
) {
    let n = source[0].rows();
    match request {
        InteractionSpec::Automatic { .. } => {
            panic!("explicit-job oracle requires fixed provider controls")
        }
        InteractionSpec::Spectral {
            spectral_threshold, ..
        } => {
            let p = DoubleFactorized::from_vectors(ctx, source, *spectral_threshold).unwrap();
            check(
                &p,
                (0..source.len())
                    .map(|i| p.reconstruct_factor(ctx, i).unwrap())
                    .collect(),
                p.mean_field_workspace_bytes().unwrap(),
                None,
            );
        }
        InteractionSpec::Thc {
            rank,
            objective,
            max_iterations,
            residual_target,
            gradient_tolerance,
            metric_cutoff,
            ..
        } => {
            let settings = thc::Settings {
                objective: if objective.as_deref() == Some("integrals") {
                    thc::Objective::Integrals
                } else {
                    thc::Objective::Factors
                },
                max_iterations: max_iterations.unwrap(),
                residual_target: residual_target.unwrap(),
                gradient_tolerance: gradient_tolerance.unwrap(),
                metric_cutoff: metric_cutoff.unwrap(),
            };
            let leaves = thc::pair_leaves(ctx, n, *rank).unwrap();
            let p = thc::fit_thc(ctx, source, &leaves, settings).unwrap();
            check(
                &p,
                (0..source.len())
                    .map(|i| p.reconstruct_factor(ctx, i).unwrap())
                    .collect(),
                p.mean_field_workspace_bytes().unwrap(),
                Some(ThcFrame {
                    fit: &p,
                    back: None,
                }),
            );
        }
    }
}

fn reconstruct(factors: &[Matrix<f64>]) -> Vec<f64> {
    let n = factors[0].rows();
    let mut values = vec![0.0; n.pow(4)];
    for w in factors {
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        values[((p * n + q) * n + r) * n + s] += w.get(p, q) * w.get(r, s);
                    }
                }
            }
        }
    }
    values
}

fn compare(
    ctx: &Ctx,
    document: (&JobSpec, &CalcResult),
    h: fb::Hamiltonian<'_>,
    dense: &Repulsion,
    occupation: qemicore_mol::Occupation,
    settings: fb::Settings,
    mp2_settings: mp2::Mp2Settings,
) -> Matrix<f64> {
    let (spec, result) = document;
    let hd = fb::Hamiltonian {
        interaction: dense,
        ..h
    };
    if spec.method.method == "ROHF" {
        let convention = if spec.engine.rohf_convention.as_deref() == Some("davidson") {
            Convention::Davidson
        } else {
            Convention::Roothaan
        };
        let state = fb::run_rohf(ctx, hd, occupation, settings, convention, None).unwrap();
        close(result.energy.scf, state.energy_total, 1e-10);
        let reference = fb::run_rohf(ctx, h, occupation, settings, convention, None).unwrap();
        let density = reference
            .density_alpha
            .axpy(1.0, &reference.density_beta)
            .unwrap();
        properties_oracle::verify(
            ctx,
            spec,
            result,
            h.overlap,
            &density,
            Some((&reference.density_alpha, &reference.density_beta)),
        );
        reference.coefficients
    } else if occupation.alpha != occupation.beta || spec.method.method == "UHF" {
        let state = fb::run_uhf(ctx, h, occupation, settings, None).unwrap();
        let dense_state = fb::run_uhf(ctx, hd, occupation, settings, None).unwrap();
        close(result.energy.scf, dense_state.energy_total, 1e-10);
        close(result.diag.s_squared.unwrap(), state.s_squared, 1e-12);
        let density = state.alpha.density.axpy(1.0, &state.beta.density).unwrap();
        properties_oracle::verify(
            ctx,
            spec,
            result,
            h.overlap,
            &density,
            Some((&state.alpha.density, &state.beta.density)),
        );
        if spec.method.method == "MP2" {
            let a = mp2::Reference {
                coefficients: &state.alpha.coefficients,
                orbital_energies: &state.alpha.orbital_energies,
                occupied: state.alpha.n_occupied,
            };
            let b = mp2::Reference {
                coefficients: &state.beta.coefficients,
                orbital_energies: &state.beta.orbital_energies,
                occupied: state.beta.n_occupied,
            };
            correlated(
                result,
                &mp2::run_unrestricted(ctx, dense.as_dense().unwrap(), a, b, mp2_settings).unwrap(),
            );
        }
        state.alpha.coefficients
    } else {
        let state = fb::run_rhf(ctx, h, occupation.alpha, settings, None).unwrap();
        let dense_state = fb::run_rhf(ctx, hd, occupation.alpha, settings, None).unwrap();
        close(result.energy.scf, dense_state.energy_total, 1e-10);
        properties_oracle::verify(ctx, spec, result, h.overlap, &state.density, None);
        if spec.method.method == "MP2" {
            correlated(
                result,
                &mp2::run(
                    ctx,
                    dense.as_dense().unwrap(),
                    &state.coefficients,
                    &state.orbital_energies,
                    state.n_occupied,
                    mp2_settings,
                )
                .unwrap(),
            );
        }
        state.coefficients
    }
}

fn correlated(result: &CalcResult, value: &mp2::Mp2Result) {
    close(result.energy.correlation.unwrap(), value.correlation, 1e-12);
    let report = result.correlation.as_ref().unwrap();
    close(report.same_spin, value.same_spin, 1e-12);
    close(report.opposite_spin, value.opposite_spin, 1e-12);
    assert_eq!(report.frozen_core, value.frozen_core);
    if let Some(fno) = &value.fno {
        let got = report.fno.as_ref().unwrap();
        assert_eq!(got.kept, fno.kept);
        close(got.correction, fno.correction, 1e-12);
        close(got.full_correlation, fno.full_correlation, 1e-12);
    }
    close(
        result.energy.total,
        result.energy.scf + value.correlation,
        1e-12,
    );
}

fn close(a: f64, b: f64, tolerance: f64) {
    assert!((a - b).abs() < tolerance, "{a} != {b}");
}

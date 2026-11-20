//! Independently reconstruct the chosen canonical-frame provider, never an AO fit.
use super::*;
use qemicore_common::schema::interaction_family::{Candidate, FitObjective};

struct Source {
    mol: qemicore_mol::Molecule,
    ao: Vec<Matrix<f64>>,
    overlap: Matrix<f64>,
    h: Matrix<f64>,
    eri: Vec<f64>,
}

fn molecular(ctx: &Ctx, spec: &JobSpec, threshold: f64) -> Source {
    let mol = qemicore_mol::io::xyz::parse(&spec.mol.geom, 0, 1).unwrap();
    let basis = BasisSet::build(&spec.method.basis, &mol).unwrap();
    let n = basis.n_functions();
    let cd =
        cholesky::decompose_direct(ctx, &basis, threshold, Screening { threshold: 0. }).unwrap();
    let ao: Vec<_> = cd
        .vectors
        .chunks_exact(n * n)
        .map(|v| {
            Matrix::from_col_major(n, n, v.to_vec())
                .unwrap()
                .transpose()
        })
        .collect();
    let one = |op| {
        MdEngine
            .one_electron(ctx, &mol, &basis, op, Derivative::Value)
            .unwrap()
    };
    let overlap = one(OneElectronOperator::Overlap);
    let h = one(OneElectronOperator::Kinetic)
        .axpy(1., &one(OneElectronOperator::NuclearAttraction))
        .unwrap();
    let eri = MdEngine
        .eri_dense(ctx, &basis, Screening { threshold: 0. }, Derivative::Value)
        .unwrap();
    Source {
        mol,
        ao,
        overlap,
        h,
        eri,
    }
}

pub(super) fn verify(ctx: &Ctx, spec: &JobSpec, result: &CalcResult) {
    let Some(InteractionSpec::Automatic { family }) = &spec.engine.interaction else {
        panic!("automatic")
    };
    let Source {
        mol,
        ao,
        overlap,
        h,
        eri,
    } = molecular(ctx, spec, family.cholesky_threshold);
    let n = overlap.rows();
    let q = qemicore_tensor::linalg::sqrt_inv_sym(
        ctx,
        &overlap,
        spec.engine.linear_dependency_threshold.unwrap(),
    )
    .unwrap();
    let back = overlap.matmul(&q).unwrap();
    let canonical: Vec<_> = ao
        .iter()
        .map(|v| qemicore_corr::ao2mo::one_electron(v, &q).unwrap())
        .collect();
    let report = frame_report(result, &q, &back);
    let compare =
        |provider: &dyn TwoElectron<Value = f64>, factors: Vec<Matrix<f64>>, bytes, fit| {
            let (energy, c) = reference(ctx, spec, &mol, (&overlap, &h), (provider, bytes));
            assert_eq!(result.energy.scf.to_bits(), energy.to_bits());
            check(
                ctx,
                result,
                (&h, &eri, &factors, &c),
                fit,
                mol.nuclear_repulsion().unwrap(),
                spec.task.encoding.as_ref(),
            );
        };
    match family.candidates[report.selected_candidate] {
        Candidate::Spectral { spectral_threshold } => {
            let fit = DoubleFactorized::from_vectors(ctx, &canonical, spectral_threshold).unwrap();
            let view = fit.transform(ctx, &back.transpose()).unwrap();
            let factors = (0..ao.len())
                .map(|i| view.reconstruct_factor(ctx, i).unwrap())
                .collect();
            compare(
                &view,
                factors,
                view.mean_field_workspace_bytes().unwrap(),
                None,
            );
        }
        Candidate::Thc { rank } => {
            let s = family.thc.as_ref().unwrap();
            let leaves = thc::pair_leaves(ctx, n, rank).unwrap();
            let fit = thc::fit_thc(
                ctx,
                &canonical,
                &leaves,
                thc::Settings {
                    objective: if s.objective == Some(FitObjective::Integrals) {
                        thc::Objective::Integrals
                    } else {
                        thc::Objective::Factors
                    },
                    max_iterations: s.max_iterations.unwrap(),
                    residual_target: s.residual_target.unwrap(),
                    gradient_tolerance: s.gradient_tolerance.unwrap(),
                    metric_cutoff: s.metric_cutoff.unwrap(),
                },
            )
            .unwrap();
            let view = fit.transform(ctx, &back.transpose()).unwrap();
            let factors = (0..ao.len())
                .map(|i| view.reconstruct_factor(ctx, i).unwrap())
                .collect();
            compare(
                &view,
                factors,
                view.mean_field_workspace_bytes().unwrap(),
                Some((&fit, Some(&back))),
            );
        }
    }
}

fn frame_report<'a>(
    result: &'a CalcResult,
    q: &Matrix<f64>,
    back: &Matrix<f64>,
) -> &'a qemicore_common::schema::interaction_family::report::Selection {
    let report = result
        .factorization
        .as_ref()
        .unwrap()
        .interaction
        .as_ref()
        .unwrap()
        .family
        .as_ref()
        .unwrap();
    let n = q.rows();
    assert_eq!(
        report.frame.orthogonalizer_hash,
        content_hash(&(n, n, q.as_slice()), "retained-thc-canonical-frame/1")
            .unwrap()
            .to_string()
    );
    assert_eq!(
        report.frame.inverse_map_hash,
        content_hash(&(n, n, back.as_slice()), "retained-thc-inverse-frame/1")
            .unwrap()
            .to_string()
    );
    report
}

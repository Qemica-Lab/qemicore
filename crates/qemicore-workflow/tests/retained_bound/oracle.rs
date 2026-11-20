//! Rebuild the public molecular source/provider/frame without workflow helpers.
use super::{CalcResult, Ctx, JobSpec, canonical_spec};
use qemicore_basis::BasisSet;
use qemicore_common::{hash::content_hash, schema::interaction::InteractionSpec, units::Energy};
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening, cholesky,
};
use qemicore_resource::{
    budget::active_subspace::determinants::{Sector, Space, transformed::factorized as native},
    encoding::DoubleFactorized,
    thc,
};
use qemicore_scf::finite_basis as fb;
use qemicore_tensor::{dense::Matrix, mean_field::TwoElectron};

#[path = "allocation_oracle.rs"]
mod allocation_oracle;
#[path = "automatic_oracle.rs"]
mod automatic_oracle;
#[path = "encoding_oracle.rs"]
mod encoding_oracle;

pub(super) fn verify(spec: &JobSpec, result: &CalcResult) {
    if matches!(
        spec.engine.interaction,
        Some(InteractionSpec::Automatic { .. })
    ) {
        automatic_oracle::verify(&Ctx::new(), &canonical_spec(spec).unwrap(), result);
    } else {
        verify_pinned(spec, result);
    }
}

fn verify_pinned(spec: &JobSpec, result: &CalcResult) {
    let ctx = Ctx::new();
    let canonical = canonical_spec(spec).unwrap();
    let mol = qemicore_mol::io::xyz::parse(&canonical.mol.geom, 0, 1).unwrap();
    let basis = BasisSet::build(&canonical.method.basis, &mol).unwrap();
    let n = basis.n_functions();
    let request = canonical.engine.interaction.as_ref().unwrap();
    let threshold = match request {
        InteractionSpec::Spectral {
            cholesky_threshold, ..
        }
        | InteractionSpec::Thc {
            cholesky_threshold, ..
        } => *cholesky_threshold,
        InteractionSpec::Automatic { .. } => panic!("pinned oracle"),
    };
    let cd =
        cholesky::decompose_direct(&ctx, &basis, threshold, Screening { threshold: 0. }).unwrap();
    let source: Vec<_> = cd
        .vectors
        .chunks_exact(n * n)
        .map(|row| {
            Matrix::from_col_major(n, n, row.to_vec())
                .unwrap()
                .transpose()
        })
        .collect();
    let one = |op| {
        MdEngine
            .one_electron(&ctx, &mol, &basis, op, Derivative::Value)
            .unwrap()
    };
    let overlap = one(OneElectronOperator::Overlap);
    let h = one(OneElectronOperator::Kinetic)
        .axpy(1., &one(OneElectronOperator::NuclearAttraction))
        .unwrap();
    let eri = MdEngine
        .eri_dense(&ctx, &basis, Screening { threshold: 0. }, Derivative::Value)
        .unwrap();
    let compare = |provider: &dyn TwoElectron<Value = f64>,
                   factors: Vec<Matrix<f64>>,
                   bytes,
                   fit: Option<&thc::Factorization<'_>>| {
        let (energy, c) = reference(&ctx, &canonical, &mol, (&overlap, &h), (provider, bytes));
        assert_eq!(result.energy.scf.to_bits(), energy.to_bits());
        check(
            &ctx,
            result,
            (&h, &eri, &factors, &c),
            fit.map(|f| (f, None)),
            mol.nuclear_repulsion().unwrap(),
            canonical.task.encoding.as_ref(),
        );
    };
    match request {
        InteractionSpec::Spectral {
            spectral_threshold, ..
        } => {
            let p = DoubleFactorized::from_vectors(&ctx, &source, *spectral_threshold).unwrap();
            let f = (0..source.len())
                .map(|i| p.reconstruct_factor(&ctx, i).unwrap())
                .collect();
            compare(&p, f, p.mean_field_workspace_bytes().unwrap(), None);
        }
        InteractionSpec::Thc {
            rank,
            max_iterations,
            residual_target,
            gradient_tolerance,
            metric_cutoff,
            objective,
            ..
        } => {
            let leaves = thc::pair_leaves(&ctx, n, *rank).unwrap();
            let p = thc::fit_thc(
                &ctx,
                &source,
                &leaves,
                thc::Settings {
                    objective: if objective.as_deref() == Some("integrals") {
                        thc::Objective::Integrals
                    } else {
                        thc::Objective::Factors
                    },
                    max_iterations: max_iterations.unwrap(),
                    residual_target: residual_target.unwrap(),
                    gradient_tolerance: gradient_tolerance.unwrap(),
                    metric_cutoff: metric_cutoff.unwrap(),
                },
            )
            .unwrap();
            let f = (0..source.len())
                .map(|i| p.reconstruct_factor(&ctx, i).unwrap())
                .collect();
            compare(&p, f, p.mean_field_workspace_bytes().unwrap(), Some(&p));
        }
        InteractionSpec::Automatic { .. } => panic!("pinned oracle"),
    }
}

fn reference(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    (overlap, h): (&Matrix<f64>, &Matrix<f64>),
    (provider, bytes): (&dyn TwoElectron<Value = f64>, u64),
) -> (f64, Matrix<f64>) {
    let mut energy = spec.clone();
    energy.engine.interaction = None;
    energy.engine.fock = Some("dense".into());
    energy.task.prop = "energy".into();
    energy.task.active_space = None;
    energy.task.encoding = None;
    energy.task.precision = None;
    let s = qemicore_workflow::settings::resolve(&energy).unwrap().scf;
    let state = fb::run_rhf(
        ctx,
        fb::Hamiltonian {
            overlap,
            core: h,
            interaction: provider,
            constant: Energy::hartree(mol.nuclear_repulsion().unwrap()),
        },
        mol.occupation().unwrap().alpha,
        fb::Settings {
            convergence: s.convergence,
            max_iterations: s.max_iterations,
            linear_dependency_threshold: s.linear_dependency_threshold,
            diis_space: s.diis_space,
            level_shift: Energy::hartree(s.level_shift),
            second_order: s.second_order,
            stability: s.stability,
            provider_workspace_bytes: bytes,
        },
        None,
    )
    .unwrap();
    (state.energy_total, state.coefficients)
}

fn check(
    ctx: &Ctx,
    result: &CalcResult,
    (h, eri, factors, c): (&Matrix<f64>, &[f64], &[Matrix<f64>], &Matrix<f64>),
    fit: Option<(&thc::Factorization<'_>, Option<&Matrix<f64>>)>,
    nuclear: f64,
    controls: Option<&qemicore_common::schema::job::EncodingSpec>,
) {
    let r = result.resource.as_ref().unwrap();
    let b = r.active_space.as_ref().unwrap().bound.as_ref().unwrap();
    let source = native::Source {
        one_body: h,
        factors,
        coefficients: c,
    };
    let space = Space { core: 0, active: 3 };
    let sector = Sector { alpha: 1, beta: 1 };
    let p = native::project(ctx, source, space).unwrap();
    let transported = fit
        .and_then(|(_, back)| back)
        .map(|back| back.transpose().matmul(c).unwrap());
    let view = fit.map(|(f, _)| f.transform(ctx, transported.as_ref().unwrap_or(c)).unwrap());
    let actual = match &view {
        None => {
            assert_pinned_legacy(result, factors, c);
            p.factors.clone()
        }
        Some(view) => (0..factors.len())
            .map(|i| view.reconstruct_factor(ctx, i).unwrap())
            .collect(),
    };
    let e = native::retained::run_with(
        ctx,
        source,
        sector,
        space,
        &[1., 0., 0., 0.],
        native::Active {
            one_body: &p.one_body,
            factors: &actual,
            scalar_ha: p.core_energy,
        },
        |i| Ok(eri[i]),
    )
    .unwrap();
    let input = b.retained_input.as_ref().unwrap();
    let prior = &input.source_residual;
    assert_eq!(
        input.full_frame_hash,
        content_hash(
            &(c.rows(), c.cols(), c.as_slice()),
            "native-retained-selected-frame/1"
        )
        .unwrap()
        .to_string()
    );
    assert_eq!(
        e.correction_ha().map(f64::to_bits),
        [
            prior.combined_minus_ha.to_bits(),
            prior.combined_plus_ha.to_bits()
        ]
    );
    assert_eq!(
        e.source().operator_norm_upper_ha().to_bits(),
        prior.operator_norm_upper_ha.to_bits()
    );
    assert_eq!(
        e.source().maximum_residual_upper_ha().to_bits(),
        prior.maximum_residual_upper_ha.to_bits()
    );
    assert_eq!(
        e.source().weighted_residual_upper_ha().to_bits(),
        prior.weighted_residual_upper_ha.to_bits()
    );
    assert_eq!(
        e.active().operator_mismatch_upper_ha().to_bits(),
        b.operator_mismatch_upper_ha.to_bits()
    );
    assert_eq!(
        e.active().trial_energy_upper_ha().to_bits(),
        b.trial_upper_ha.to_bits()
    );
    assert_eq!(
        e.active().active_scalar_ha().to_bits(),
        b.active_scalar_ha.to_bits()
    );
    let verify = if controls.is_some_and(|e| {
        e.sf_allocation.is_some() || e.df_allocation.is_some() || e.thc_allocation.is_some()
    }) {
        allocation_oracle::verify
    } else {
        allocation_oracle::fixed
    };
    verify(
        ctx,
        r,
        native::Active {
            one_body: &p.one_body,
            factors: &actual,
            scalar_ha: p.core_energy,
        },
        nuclear,
        view.as_ref(),
        controls,
    );
}

fn assert_asymmetric_legacy(factors: &[Matrix<f64>], c: &Matrix<f64>) {
    let legacy: Vec<_> = factors
        .iter()
        .map(|f| qemicore_corr::ao2mo::one_electron(f, c).unwrap())
        .collect();
    // Exercise rejected legacy transport, not an accidentally symmetric case.
    assert!(
        legacy
            .iter()
            .any(|f| f.get(0, 1).to_bits() != f.get(1, 0).to_bits())
    );
}

fn assert_pinned_legacy(result: &CalcResult, factors: &[Matrix<f64>], c: &Matrix<f64>) {
    if result
        .factorization
        .as_ref()
        .unwrap()
        .interaction
        .as_ref()
        .unwrap()
        .family
        .is_none()
    {
        assert_asymmetric_legacy(factors, c);
    }
}

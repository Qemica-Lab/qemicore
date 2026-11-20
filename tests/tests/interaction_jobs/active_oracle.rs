//! Dense retained-ERI selection/projection oracle, separate from factorized folding.
use super::{CalcResult, Ctx, JobSpec, Matrix, ThcMatrices, close, fb};
use qemicore_corr::active;

pub(super) fn verify(
    ctx: &Ctx,
    document: (&JobSpec, &CalcResult),
    h: fb::Hamiltonian<'_>,
    reference: &fb::RhfResult,
    factors: &[Matrix<f64>],
    thc: ThcMatrices<'_>,
) {
    let (spec, result) = document;
    let mut surrogate = spec.clone();
    surrogate.engine.interaction = None;
    surrogate.engine.fock = Some("dense".into());
    surrogate.engine.cholesky_threshold = Some(1e-12);
    let settings = qemicore_workflow::settings::resolve(&surrogate)
        .unwrap()
        .active_space
        .unwrap();
    let dense = super::reconstruct(factors);
    let allocating = spec.task.spectral.is_some()
        || spec.task.sparsity.is_some()
        || spec
            .task
            .encoding
            .as_ref()
            .is_some_and(|e| e.sf_allocation.is_some() || e.df_allocation.is_some());
    let (coefficients, space) = selection(
        ctx,
        h,
        reference,
        &dense,
        &settings,
        allocating.then_some(factors),
    );
    let expected = active::hamiltonian(ctx, h.core, &dense, &coefficients, &space).unwrap();
    let folded =
        allocating.then(|| folded_one(ctx, h.core, factors, &coefficients, &space, &expected));
    let report = result.resource.as_ref().unwrap();
    let info = report.active_space.as_ref().unwrap();
    let binding = result
        .factorization
        .as_ref()
        .unwrap()
        .interaction
        .as_ref()
        .unwrap()
        .resource
        .as_ref()
        .unwrap()
        .active
        .as_ref()
        .unwrap();
    assert_eq!(binding.core, space.core);
    assert_eq!(binding.selected, space.active);
    assert_eq!(binding.reference_orbitals, reference.coefficients.cols());
    assert_eq!(info.electrons, space.electrons);
    assert_eq!(info.orbitals, space.orbitals());
    close(info.core_energy, expected.core_energy, 1e-10);
    let window = active::window(
        reference.n_occupied,
        reference.coefficients.cols(),
        space.electrons,
        space.orbitals(),
    )
    .unwrap();
    let outside = active::correlation_outside(
        ctx,
        &dense,
        &reference.coefficients,
        &reference.orbital_energies,
        reference.n_occupied,
        &window,
    )
    .unwrap();
    close(info.correlation_outside.unwrap(), outside, 1e-10);
    verify_correction(ctx, info, &settings, h.core, &coefficients, &space, factors);
    let mut selected = Matrix::zeros(coefficients.rows(), space.orbitals());
    for (j, &column) in space.active.iter().enumerate() {
        for i in 0..coefficients.rows() {
            selected.set(i, j, coefficients.get(i, column));
        }
    }
    super::resource_oracle::verify(
        ctx,
        (spec, result, Some(&expected), folded.as_ref()),
        h,
        &selected,
        factors,
        thc,
    );
    super::fock_oracle::verify(
        ctx,
        report,
        &expected,
        &selected,
        factors,
        thc,
        h.constant.as_hartree(),
    );
}

fn verify_correction(
    ctx: &Ctx,
    info: &qemicore_common::schema::result::ActiveSpaceInfo,
    settings: &qemicore_workflow::settings::ActiveSpaceSettings,
    core: &Matrix<f64>,
    coefficients: &Matrix<f64>,
    space: &active::ActiveSpace,
    factors: &[Matrix<f64>],
) {
    assert_eq!(info.correction.is_some(), settings.correlated);
    let Some(report) = &info.correction else {
        return;
    };
    report.validate().unwrap();
    // Independent explicit-index congruences and dense product reconstruction;
    // do not invoke the workflow's factor adapter or use folded CAS integrals.
    let vectors: Vec<_> = factors
        .iter()
        .map(|factor| super::resource_oracle::congruence(factor, coefficients))
        .collect();
    let full = active::ActiveHamiltonian {
        one_body: super::resource_oracle::congruence(core, coefficients),
        two_body: super::reconstruct(&vectors),
        core_energy: 0.0,
    };
    let sector = qemicore_corr::casci::Sector {
        alpha: space.electrons / 2,
        beta: space.electrons / 2,
    };
    let expected = qemicore_corr::mrpt::nevpt2::run(
        ctx,
        &qemicore_corr::mrpt::Reference {
            hamiltonian: &full,
            space,
            sector,
        },
        &qemicore_corr::mrpt::nevpt2::Settings::default(),
    )
    .unwrap();
    assert_eq!(report.core, space.core);
    assert_eq!(report.active, space.active);
    assert_eq!(report.full_orbitals, coefficients.cols());
    assert_eq!(
        report.input,
        qemicore_common::schema::active_correction::ActiveCorrectionInput::OrbitalPairFactors {
            count: factors.len()
        }
    );
    close(report.reference_energy_ha, expected.reference_energy, 1e-9);
    close(
        report.correction_energy_ha,
        expected.strongly_contracted.correction,
        1e-9,
    );
    close(
        report.total_energy_ha,
        expected.strongly_contracted.total,
        1e-9,
    );
    // Individual exactly-zero groups can differ under equivalent contraction
    // roundoff; no claim of bitwise group-count/gap identity across this oracle.
}

fn folded_one(
    ctx: &Ctx,
    core: &Matrix<f64>,
    factors: &[Matrix<f64>],
    coefficients: &Matrix<f64>,
    space: &active::ActiveSpace,
    expected: &active::ActiveHamiltonian,
) -> Matrix<f64> {
    let vectors = factors
        .iter()
        .map(|w| qemicore_corr::ao2mo::one_electron(w, coefficients).unwrap())
        .collect::<Vec<_>>();
    let one = qemicore_corr::ao2mo::one_electron(core, coefficients).unwrap();
    let folded = active::factorized::hamiltonian(ctx, &one, &vectors, space).unwrap();
    for (&a, &b) in folded
        .one_body
        .as_slice()
        .iter()
        .zip(expected.one_body.as_slice())
    {
        close(a, b, 1e-10);
    }
    close(folded.core_energy, expected.core_energy, 1e-10);
    folded.one_body
}

fn selection(
    ctx: &Ctx,
    h: fb::Hamiltonian<'_>,
    reference: &fb::RhfResult,
    dense: &[f64],
    settings: &qemicore_workflow::settings::ActiveSpaceSettings,
    factors: Option<&[Matrix<f64>]>,
) -> (Matrix<f64>, active::ActiveSpace) {
    match settings.selection {
        "window" => (
            reference.coefficients.clone(),
            active::window(
                reference.n_occupied,
                reference.coefficients.cols(),
                settings.electrons,
                settings.orbitals,
            )
            .unwrap(),
        ),
        "avas" => {
            let request = settings.avas.as_ref().unwrap();
            let chosen = active::avas(
                ctx,
                h.overlap,
                &reference.coefficients,
                reference.n_occupied,
                &request.functions,
                request.threshold,
            )
            .unwrap();
            (chosen.coefficients, chosen.space)
        }
        "natural" | "entropy" => {
            let natural = if let Some(factors) = factors {
                let canonical = factors
                    .iter()
                    .map(|w| {
                        qemicore_corr::ao2mo::one_electron(w, &reference.coefficients).unwrap()
                    })
                    .collect::<Vec<_>>();
                active::factorized::natural_orbitals(
                    ctx,
                    &canonical,
                    &reference.coefficients,
                    &reference.orbital_energies,
                    reference.n_occupied,
                )
                .unwrap()
            } else {
                active::natural_orbitals(
                    ctx,
                    dense,
                    &reference.coefficients,
                    &reference.orbital_energies,
                    reference.n_occupied,
                )
                .unwrap()
            };
            let space = if settings.selection == "natural" {
                active::by_occupation(&natural, settings.electrons, settings.orbitals).unwrap()
            } else {
                active::by_entropy(&natural, settings.entropy.unwrap())
                    .unwrap()
                    .0
            };
            (natural.coefficients, space)
        }
        name => panic!("unhandled selector {name}"),
    }
}

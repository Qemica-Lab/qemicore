//! Reconstruct actual selected arrays, scalar offsets and SF/DF cost inputs.
use super::*;
use qemicore_corr::active;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};

pub(super) fn check(s: &JobSpec, r: &CalcResult) {
    let ctx = Ctx::new();
    let (c, energies, overlap) = reference(&ctx, s);
    let h = native_h(&ctx, s);
    let n = c.cols();
    let identity = Matrix::identity(n);
    let info = r.resource.as_ref().unwrap().active_space.as_ref().unwrap();
    let mut occupations = None;
    let mut projections = None;
    let mut entropies = None;
    let (rotation, space) = match info.selection.as_str() {
        "avas" => {
            // STO-3G Li has two s and one Cartesian p shell; H is the last AO.
            let selected = active::avas(&ctx, &overlap, &c, 2, &[n - 1], 0.1).unwrap();
            let rotation = c
                .transpose()
                .matmul(&overlap)
                .unwrap()
                .matmul(&selected.coefficients)
                .unwrap();
            projections = Some(selected.projections);
            (rotation, selected.space)
        }
        "natural" | "entropy" => {
            let no = active::natural_orbitals(&ctx, h.two_body(), &identity, &energies, 2).unwrap();
            let space = if info.selection == "natural" {
                active::by_occupation(&no, 2, 3).unwrap()
            } else {
                let (space, values) = active::by_entropy(&no, 0.1).unwrap();
                entropies = Some(values);
                space
            };
            occupations = Some(
                space
                    .active
                    .iter()
                    .map(|&i| no.occupations[i])
                    .collect::<Vec<_>>(),
            );
            (no.coefficients, space)
        }
        _ => (identity, active::window(2, n, 2, 3).unwrap()),
    };
    assert_eq!(occupations, info.occupations);
    assert_eq!(projections, info.projections);
    assert_eq!(entropies, info.entropies);
    let selected = c.matmul(&rotation).unwrap();
    let target = active::hamiltonian(&ctx, h.one_body(), h.two_body(), &rotation, &space).unwrap();
    let x = r.x2c.as_ref().unwrap().resource.as_ref().unwrap();
    let binding = x.active.as_ref().unwrap();
    assert_eq!(binding.selected, space.active);
    assert_eq!(binding.core, space.core);
    let domain = "native-sf-x2c-1e-restricted-active-resource/1";
    assert_eq!(
        binding.selected_frame_hash,
        content_hash(
            &(selected.rows(), selected.cols(), selected.as_slice()),
            domain
        )
        .unwrap()
        .to_string()
    );
    assert_eq!(
        x.operator_hash,
        content_hash(
            &(
                target.one_body.as_slice(),
                &target.two_body,
                h.nuclear_repulsion(),
                target.core_energy,
                [space.electrons / 2; 2]
            ),
            domain
        )
        .unwrap()
        .to_string()
    );
    let window = active::window(2, n, space.electrons, space.orbitals()).unwrap();
    let outside = active::correlation_outside(
        &ctx,
        h.two_body(),
        &Matrix::identity(n),
        &energies,
        2,
        &window,
    )
    .unwrap();
    assert_eq!(
        outside.to_bits(),
        info.correlation_outside.unwrap().to_bits()
    );
    costs(&ctx, r, &target);
    if let Some(report) = &info.correction {
        correction(&ctx, &h, &rotation, &space, &target, report);
    }
}

fn correction(
    ctx: &Ctx,
    source: &qemicore_corr::ao2mo::x2c::Hamiltonian,
    rotation: &Matrix<f64>,
    space: &active::ActiveSpace,
    target: &active::ActiveHamiltonian,
    got: &qemicore_common::schema::active_correction::ActiveCorrectionInfo,
) {
    use qemicore_corr::{ao2mo, casci, mrpt};
    let full = active::ActiveHamiltonian {
        one_body: ao2mo::one_electron(source.one_body(), rotation).unwrap(),
        two_body: ao2mo::full(ctx, source.two_body(), rotation).unwrap(),
        core_energy: 0.,
    };
    let sector = casci::Sector {
        alpha: space.electrons / 2,
        beta: space.electrons / 2,
    };
    let native = mrpt::nevpt2::run(
        ctx,
        &mrpt::Reference {
            hamiltonian: &full,
            space,
            sector,
        },
        &mrpt::nevpt2::Settings::default(),
    )
    .unwrap();
    let contracted = &native.strongly_contracted;
    assert_eq!(
        got.reference_energy_ha.to_bits(),
        native.reference_energy.to_bits()
    );
    assert_eq!(
        got.correction_energy_ha.to_bits(),
        contracted.correction.to_bits()
    );
    assert_eq!(got.total_energy_ha.to_bits(), contracted.total.to_bits());
    assert_eq!(
        got.reference_residual_norm_ha.to_bits(),
        native.reference_residual_norm.to_bits()
    );
    assert_eq!(got.perturber_count, native.perturbers);
    assert_eq!(got.minimum_gap_ha, contracted.smallest_denominator);
    let cas = casci::run(ctx, target, sector).unwrap();
    assert!((got.reference_energy_ha - cas.energy).abs() < 2e-9);
    assert!((got.reference_energy_ha + source.nuclear_repulsion() - cas.energy).abs() > 0.1);
}

fn costs(ctx: &Ctx, r: &CalcResult, h: &active::ActiveHamiltonian) {
    use qemicore_resource::encoding::{self, BlockEncoding};
    let p = r.x2c.as_ref().unwrap().plan.resource.as_ref().unwrap();
    let n = h.one_body.rows();
    let raw = qemicore_ints::cholesky::decompose(ctx, &h.two_body, n, p.threshold).unwrap();
    let vectors: Vec<_> = raw
        .vectors
        .chunks_exact(n * n)
        .map(|v| {
            let mut m = Matrix::square(n);
            for i in 0..n {
                for j in 0..n {
                    m.set(i, j, 0.5 * v[i * n + j] + 0.5 * v[j * n + i]);
                }
            }
            m
        })
        .collect();
    let t = encoding::corrected_one_body(&h.one_body, &h.two_body).unwrap();
    let df = encoding::double_factorize(ctx, &vectors, p.threshold).unwrap();
    let norms = [
        encoding::lambda_single(&t, &vectors).unwrap(),
        encoding::lambda_double(ctx, &t, &df).unwrap(),
    ];
    let report = r.resource.as_ref().unwrap();
    assert_eq!(report.encodings.len(), 2);
    for (i, norm) in norms.iter().enumerate() {
        let inputs = encoding::Inputs {
            spin_orbitals: 2 * n,
            lambda: norm.total(),
            precision: p.precision,
            coefficient_bits: p.coefficient_bits,
        };
        let cost = if i == 0 {
            encoding::SingleFactorization { rank: raw.rank }
                .cost(&inputs)
                .unwrap()
        } else {
            encoding::DoubleFactorization {
                rank: df.rank,
                eigenvectors: df.eigenvectors,
                rotation_bits: p.rotation_bits,
            }
            .cost(&inputs)
            .unwrap()
        };
        let row = &report.encodings[i];
        assert_eq!(row.toffolis, cost.toffolis);
        assert_eq!(row.logical_qubits, cost.logical_qubits);
        assert!((row.lambda - norm.total()).abs() < 2e-12);
    }
}

fn reference(ctx: &Ctx, s: &JobSpec) -> (Matrix<f64>, Vec<f64>, Matrix<f64>) {
    use qemicore_common::units::Length;
    use qemicore_scf::x2c as native;
    let m = qemicore_mol::io::xyz::parse(&s.mol.geom, 0, 1).unwrap();
    let b = qemicore_basis::BasisSet::build(&s.method.basis, &m).unwrap();
    let nuclei = if s.method.nuclei.is_some() {
        native::NuclearModel::Gaussian(
            native::GaussianNuclei::from_rms_radii(&[Length::bohr(0.4), Length::bohr(0.7)])
                .unwrap(),
        )
    } else {
        native::NuclearModel::Point
    };
    let settings = native::Settings {
        convergence: 1e-12,
        max_iterations: 256,
        direct: s.engine.fock.as_deref() == Some("direct"),
        ..Default::default()
    };
    let (c, e) = if s.method.method == "X2C-RHF" {
        let r = native::run_rhf_with_nuclei(ctx, &m, &b, settings, &nuclei).unwrap();
        (r.coefficients().clone(), r.orbital_energies().to_vec())
    } else {
        let functional: Box<dyn qemicore_dft::functional::Functional> = if s.method.nuclei.is_some()
        {
            Box::new(qemicore_dft::functional::pbe::Pbe0)
        } else {
            Box::new(qemicore_dft::functional::lda::Svwn)
        };
        let r = qemicore_dft::x2c::run_with_nuclei(
            ctx,
            &m,
            &b,
            settings,
            native::ks::Spin::Restricted,
            functional,
            qemicore_dft::grid::GridSettings {
                radial: 12,
                angular_degree: 9,
                prune: false,
            },
            &nuclei,
        )
        .unwrap();
        (
            r.state.alpha().coefficients.clone(),
            r.state.alpha().orbital_energies.clone(),
        )
    };
    let overlap = MdEngine
        .one_electron(ctx, &m, &b, OneElectronOperator::Overlap, Derivative::Value)
        .unwrap();
    (c, e, overlap)
}

//! Public native spectral-sector consumers: molecular oracle and thread bits.
use qemicore_common::ctx::Ctx;
use qemicore_resource::{
    encoding::DoubleFactorized,
    hamiltonian::{
        SpectralHamiltonian,
        sector::{SectorSolverOptions, SectorStop},
    },
};
use qemicore_tensor::dense::Matrix;

#[test]
fn shared_contraction_bits_match_one_two_and_eight_threads() {
    use qemicore_tensor::mean_field::TwoElectron;
    let mut previous = None;
    for threads in [1, 2, 8] {
        let bits = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let matrix = |v: [f64; 4]| Matrix::from_col_major(2, 2, v.to_vec()).unwrap();
                let factors = DoubleFactorized::from_vectors(
                    &ctx,
                    &[
                        matrix([0.8, 0.2, 0.2, -0.3]),
                        matrix([0.1, -0.3, -0.3, 0.7]),
                    ],
                    0.5,
                )
                .unwrap();
                let p = matrix([0.7, -0.2, -0.2, -0.4]);
                let (j, k) = factors.build_jk(&ctx, &p).unwrap();
                j.as_slice()
                    .iter()
                    .chain(k.as_slice())
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            });
        if let Some(old) = previous.replace(bits.clone()) {
            assert_eq!(old, bits);
        }
    }
}

fn reconstructed_interaction(ctx: &Ctx, factors: &DoubleFactorized<'_>) -> Vec<f64> {
    let n = factors.orbitals();
    let mut eri = vec![0.0; n.pow(4)];
    for index in 0..factors.summary().eigenvalues.len() {
        let w = factors.reconstruct_factor(ctx, index).unwrap();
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
    eri
}

fn density_close(a: &Matrix<f64>, b: &Matrix<f64>) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    for (a, b) in a.as_slice().iter().zip(b.as_slice()) {
        assert!((a - b).abs() < 1e-8, "{a} != {b}");
    }
}

fn mp2_close(
    got: &qemicore_corr::mp2::Mp2Result,
    expected: &qemicore_corr::mp2::Mp2Result,
) -> Vec<u64> {
    [
        (got.correlation, expected.correlation),
        (got.same_spin, expected.same_spin),
        (got.opposite_spin, expected.opposite_spin),
    ]
    .into_iter()
    .map(|(a, b)| {
        assert!((a - b).abs() < 1e-12, "{a} != {b}");
        a.to_bits()
    })
    .collect()
}

fn shared_restricted(
    ctx: &Ctx,
    input: qemicore_scf::finite_basis::Hamiltonian<'_>,
    dense: &qemicore_ints::repulsion::Repulsion,
    settings: qemicore_scf::finite_basis::Settings,
) -> Vec<u64> {
    use qemicore_corr::mp2::{self, operators};
    use qemicore_scf::finite_basis as fb;
    let got = fb::run_rhf(ctx, input, 1, settings, None).unwrap();
    let expected = fb::run_rhf(
        ctx,
        fb::Hamiltonian {
            interaction: dense,
            ..input
        },
        1,
        settings,
        None,
    )
    .unwrap();
    assert!((got.energy_total - expected.energy_total).abs() < 1e-10);
    density_close(&got.density, &expected.density);
    let reference = mp2::Reference {
        coefficients: &got.coefficients,
        orbital_energies: &got.orbital_energies,
        occupied: got.n_occupied,
    };
    let controls = operators::Settings {
        provider_workspace_bytes: settings.provider_workspace_bytes,
        ..operators::Settings::default()
    };
    let actual = operators::run_restricted(ctx, input.interaction, reference, controls).unwrap();
    let oracle = mp2::run(
        ctx,
        dense.as_dense().unwrap(),
        reference.coefficients,
        reference.orbital_energies,
        reference.occupied,
        controls.mp2,
    )
    .unwrap();
    let mut bits = mp2_close(&actual, &oracle);
    bits.push(got.energy_total.to_bits());
    bits.extend(got.density.as_slice().iter().map(|x| x.to_bits()));
    bits
}

fn shared_open(
    ctx: &Ctx,
    input: qemicore_scf::finite_basis::Hamiltonian<'_>,
    dense: &qemicore_ints::repulsion::Repulsion,
    settings: qemicore_scf::finite_basis::Settings,
) -> Vec<u64> {
    use qemicore_corr::mp2::{self, operators};
    use qemicore_mol::Occupation;
    use qemicore_scf::{finite_basis as fb, rohf::Convention};
    let occupation = Occupation { alpha: 2, beta: 1 };
    let oracle_input = fb::Hamiltonian {
        interaction: dense,
        ..input
    };
    let got = fb::run_uhf(ctx, input, occupation, settings, None).unwrap();
    let expected = fb::run_uhf(ctx, oracle_input, occupation, settings, None).unwrap();
    assert!((got.energy_total - expected.energy_total).abs() < 1e-10);
    density_close(&got.alpha.density, &expected.alpha.density);
    density_close(&got.beta.density, &expected.beta.density);
    let alpha = mp2::Reference {
        coefficients: &got.alpha.coefficients,
        orbital_energies: &got.alpha.orbital_energies,
        occupied: got.alpha.n_occupied,
    };
    let beta = mp2::Reference {
        coefficients: &got.beta.coefficients,
        orbital_energies: &got.beta.orbital_energies,
        occupied: got.beta.n_occupied,
    };
    let controls = operators::Settings {
        provider_workspace_bytes: settings.provider_workspace_bytes,
        ..operators::Settings::default()
    };
    let actual =
        operators::run_unrestricted(ctx, input.interaction, alpha, beta, controls).unwrap();
    let oracle =
        mp2::run_unrestricted(ctx, dense.as_dense().unwrap(), alpha, beta, controls.mp2).unwrap();
    let mut bits = mp2_close(&actual, &oracle);
    bits.push(got.energy_total.to_bits());
    bits.extend(got.alpha.density.as_slice().iter().map(|x| x.to_bits()));
    bits.extend(got.beta.density.as_slice().iter().map(|x| x.to_bits()));
    for convention in [Convention::Roothaan, Convention::Davidson] {
        let got = fb::run_rohf(ctx, input, occupation, settings, convention, None).unwrap();
        let expected =
            fb::run_rohf(ctx, oracle_input, occupation, settings, convention, None).unwrap();
        assert!((got.energy_total - expected.energy_total).abs() < 1e-10);
        density_close(&got.density_alpha, &expected.density_alpha);
        density_close(&got.density_beta, &expected.density_beta);
        bits.push(got.energy_total.to_bits());
        bits.extend(got.density_alpha.as_slice().iter().map(|x| x.to_bits()));
        bits.extend(got.density_beta.as_slice().iter().map(|x| x.to_bits()));
    }
    bits
}

#[test]
fn retained_spectral_scf_and_mp2_match_dense_across_threads() {
    use qemicore_common::units::Energy;
    use qemicore_ints::repulsion::Repulsion;
    use qemicore_scf::finite_basis as fb;
    let mut previous = None;
    for threads in [1, 2, 8] {
        let bits = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let overlap = Matrix::identity(3);
                let h = Matrix::from_col_major(
                    3,
                    3,
                    vec![-1.4, 0.01, 0., 0.01, -0.2, 0.02, 0., 0.02, 0.8],
                )
                .unwrap();
                let w = Matrix::from_col_major(
                    3,
                    3,
                    vec![0.2, 0.03, 0.01, 0.03, -0.12, 0.02, 0.01, 0.02, 0.01],
                )
                .unwrap();
                let mut bits = Vec::new();
                for (threshold, retained) in [(0.0, 3), (0.02, 2), (100.0, 0)] {
                    let factors =
                        DoubleFactorized::from_vectors(&ctx, std::slice::from_ref(&w), threshold)
                            .unwrap();
                    assert_eq!(factors.summary().eigenvectors, retained);
                    let dense = Repulsion::Dense(reconstructed_interaction(&ctx, &factors));
                    let input = fb::Hamiltonian {
                        overlap: &overlap,
                        core: &h,
                        interaction: &factors,
                        constant: Energy::hartree(0.3),
                    };
                    let settings = fb::Settings {
                        convergence: 1e-11,
                        max_iterations: 200,
                        provider_workspace_bytes: factors.mean_field_workspace_bytes().unwrap(),
                        ..fb::Settings::default()
                    };
                    bits.extend(shared_restricted(&ctx, input, &dense, settings));
                    bits.extend(shared_open(&ctx, input, &dense, settings));
                }
                bits
            });
        if let Some(old) = previous {
            assert_eq!(bits, old);
        }
        previous = Some(bits);
    }
}

#[test]
fn native_hydrogen_chain_matches_dense_correlated_sector() {
    use qemicore_basis::BasisSet;
    use qemicore_ints::{
        Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening, cholesky,
    };
    use qemicore_mol::{Atom, Molecule, Point};
    use qemicore_scf::rhf::{self, ScfSettings};

    let ctx = Ctx::new();
    let mol = Molecule::new(
        (0..4)
            .map(|i| Atom::new("H", Point::bohr(0.0, 0.0, f64::from(i) * 1.6)).unwrap())
            .collect(),
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let engine = MdEngine::new();
    let scf = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).unwrap();
    let c = &scf.coefficients;
    let ct = c.transpose();
    let kinetic = engine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Kinetic,
            Derivative::Value,
        )
        .unwrap();
    let attraction = engine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::NuclearAttraction,
            Derivative::Value,
        )
        .unwrap();
    let h = ct
        .matmul(&kinetic.axpy(1.0, &attraction).unwrap())
        .unwrap()
        .matmul(c)
        .unwrap();
    let eri = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .unwrap();
    let n = basis.n_functions();
    let cd = cholesky::decompose(&ctx, &eri, n, 1e-12).unwrap();
    let vectors: Vec<_> = (0..cd.rank)
        .map(|l| {
            let mut w = Matrix::zeros(n, n);
            for p in 0..n {
                for q in 0..n {
                    w.set(p, q, cd.vectors[l * n * n + p * n + q]);
                }
            }
            ct.matmul(&w).unwrap().matmul(c).unwrap()
        })
        .collect();
    let factors = DoubleFactorized::from_vectors(&ctx, &vectors, 0.0).unwrap();
    let hamiltonian =
        SpectralHamiltonian::new(&ctx, &h, &factors, scf.energy_nuclear, 0.0).unwrap();
    let exact = hamiltonian.ground_state_sector(&ctx, 2, 2).unwrap();
    let sector = hamiltonian.sector(&ctx, 2, 2).unwrap();
    let got = sector
        .lowest_ritz(&ctx, &SectorSolverOptions::default(), None)
        .unwrap();
    assert_eq!(got.stop, SectorStop::ResidualConverged);
    assert!((got.energy - exact.energy).abs() < 1e-10);
    assert!(got.energy < scf.energy_total - 1e-3);
    assert_eq!(sector.determinants(), exact.determinants);
}

#[test]
fn restarted_sector_bits_match_one_two_and_eight_threads() {
    let mut previous = None;
    for threads in [1, 2, 8] {
        let bits = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new().with_memory_limit(4 * 1024 * 1024);
                let n = 9;
                let mut h = Matrix::zeros(n, n);
                let mut w = Matrix::zeros(n, n);
                for p in 0..n {
                    h.set(p, p, p as f64 * 0.5 - 2.0);
                    w.set(p, p, 0.2 - p as f64 * 0.025);
                }
                let factors = DoubleFactorized::from_vectors(&ctx, &[w], 0.0).unwrap();
                let view = SpectralHamiltonian::new(&ctx, &h, &factors, 0.7, -0.3).unwrap();
                let sector = view.sector(&ctx, 2, 2).unwrap();
                assert_eq!(sector.determinants().len(), 1296); // crosses fixed reduction tile
                let options = SectorSolverOptions {
                    max_subspace: 12,
                    residual_tolerance_ha: 1e-8,
                    ..SectorSolverOptions::default()
                };
                let pair = sector.lowest_ritz(&ctx, &options, None).unwrap();
                assert_eq!(pair.stop, SectorStop::ResidualConverged);
                assert!(pair.restarts > 0);
                let mut bits: Vec<_> = pair.coefficients.iter().map(|c| c.to_bits()).collect();
                bits.extend([
                    pair.energy.to_bits(),
                    pair.electronic_energy.to_bits(),
                    pair.residual_norm_ha.to_bits(),
                    pair.iterations as u64,
                    pair.operator_applications as u64,
                    pair.restarts as u64,
                ]);
                bits
            });
        if let Some(old) = previous {
            assert_eq!(bits, old);
        }
        previous = Some(bits);
    }
}

//! Exact retained native replay plus independent small-sector Jordan-Wigner spectra.
use super::{Ctx, Matrix, close};
use qemicore_common::schema::{result::ResourceInfo, spectral::SpectralStop};
use qemicore_resource::{
    encoding::DoubleFactorized,
    hamiltonian::{SpectralHamiltonian, sector::SectorSolverOptions},
};

pub(super) fn verify(
    ctx: &Ctx,
    resource: &ResourceInfo,
    native: (&Matrix<f64>, &[Matrix<f64>]),
    dense: (&Matrix<f64>, &[f64]),
    constants: (f64, f64),
) {
    let Some(info) = &resource.spectral else {
        return;
    };
    let (one, vectors) = native;
    let (nuclear, core) = constants;
    assert_eq!(info.factor_threshold.to_bits(), 0.0_f64.to_bits());
    close(info.nuclear_repulsion_ha, nuclear, 1e-10);
    close(info.core_energy_ha, core, 1e-10);
    assert_eq!(info.orbitals, one.rows());
    if let Some(active) = &resource.active_space {
        assert_eq!(info.alpha_electrons + info.beta_electrons, active.electrons);
    }
    let zero = vectors.is_empty().then(|| vec![Matrix::square(one.rows())]);
    let factors =
        DoubleFactorized::from_vectors(ctx, zero.as_deref().unwrap_or(vectors), 0.0).unwrap();
    assert_eq!(info.factor_rank, factors.summary().rank);
    assert_eq!(info.factor_eigenvectors, factors.summary().eigenvectors);
    let hamiltonian = SpectralHamiltonian::new(ctx, one, &factors, nuclear, core).unwrap();
    let sector = hamiltonian
        .sector(ctx, info.alpha_electrons, info.beta_electrons)
        .unwrap();
    assert_eq!(info.determinants, sector.determinants().len());
    let options = SectorSolverOptions {
        residual_tolerance_ha: info.settings.residual_tolerance_ha.unwrap(),
        max_iterations: info.settings.max_iterations.unwrap(),
        max_subspace: info.settings.max_subspace.unwrap(),
    };
    if let Some(block) = &info.roots {
        let reference = sector
            .lowest_ritz_pairs(ctx, &options, block.states.len(), None)
            .unwrap();
        assert_eq!(info.iterations, reference.iterations);
        assert_eq!(info.operator_applications, reference.operator_applications);
        assert_eq!(info.restarts, reference.restarts);
        close(
            block.orthogonality_error,
            reference.orthogonality_error,
            1e-10,
        );
        for (actual, expected) in block.states.iter().zip(reference.roots) {
            close(
                actual.electronic_energy_ha,
                expected.electronic_energy,
                1e-10,
            );
            close(actual.total_energy_ha, expected.energy, 1e-10);
            close(actual.residual_norm_ha, expected.residual_norm_ha, 1e-10);
        }
    } else {
        let reference = sector.lowest_ritz(ctx, &options, None).unwrap();
        close(
            info.electronic_energy_ha,
            reference.electronic_energy,
            1e-10,
        );
        close(info.total_energy_ha, reference.energy, 1e-10);
        close(info.residual_norm_ha, reference.residual_norm_ha, 1e-10);
        assert_eq!(info.iterations, reference.iterations);
        assert_eq!(info.operator_applications, reference.operator_applications);
        assert_eq!(info.restarts, reference.restarts);
    }
    if one.rows() <= 3 && info.stop == SpectralStop::ResidualConverged {
        let values = dense_spectrum(ctx, dense, info.alpha_electrons, info.beta_electrons);
        if let Some(block) = &info.roots {
            for (actual, expected) in block.states.iter().zip(values) {
                close(actual.electronic_energy_ha, expected, 1e-10);
                close(actual.total_energy_ha, expected + nuclear + core, 1e-10);
            }
        } else {
            close(info.electronic_energy_ha, values[0], 1e-10);
            close(info.total_energy_ha, values[0] + nuclear + core, 1e-10);
        }
    }
}

fn dense_spectrum(
    ctx: &Ctx,
    (one, two): (&Matrix<f64>, &[f64]),
    alpha: usize,
    beta: usize,
) -> Vec<f64> {
    let full = qemicore_ops::jordan_wigner::hamiltonian(one, two)
        .unwrap()
        .to_matrix()
        .unwrap();
    let states: Vec<_> = (0..full.rows())
        .filter(|&state| {
            let a = (0..one.rows())
                .filter(|p| state & (1 << (2 * p)) != 0)
                .count();
            let b = (0..one.rows())
                .filter(|p| state & (1 << (2 * p + 1)) != 0)
                .count();
            a == alpha && b == beta
        })
        .collect();
    let mut sector = Matrix::square(states.len());
    for (i, &row) in states.iter().enumerate() {
        for (j, &column) in states.iter().enumerate() {
            sector.set(i, j, full.get(row, column));
        }
    }
    qemicore_tensor::linalg::eigh(ctx, &sector).unwrap().0
}

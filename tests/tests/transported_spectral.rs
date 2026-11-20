//! Retained spectral transport: the same finite-basis SCF/MP2 and dense-oracle fixtures
//! as transported THC, with nontrivial spectral truncation instead of a local fit.
use qemicore_common::{ctx::Ctx, units::Energy};
use qemicore_corr::mp2::{self, operators};
use qemicore_ints::Repulsion;
use qemicore_mol::Occupation;
use qemicore_resource::encoding::DoubleFactorized;
use qemicore_scf::{finite_basis as fb, rohf::Convention, stability::StabilityMode};
use qemicore_tensor::{dense::Matrix, mean_field::TwoElectron};

#[path = "transported_response/mod.rs"]
mod response_tests;

fn matrix(values: [f64; 9]) -> Matrix<f64> {
    Matrix::from_col_major(3, 3, values.to_vec()).unwrap()
}

fn fit(ctx: &Ctx) -> DoubleFactorized<'_> {
    DoubleFactorized::from_vectors(
        ctx,
        &[
            matrix([0.08, 0.02, -0.01, 0.02, 0.05, 0.01, -0.01, 0.01, 0.03]),
            matrix([0.03, -0.01, 0.02, -0.01, 0.04, -0.02, 0.02, -0.02, 0.06]),
        ],
        0.003,
    )
    .unwrap()
}

fn frame() -> Matrix<f64> {
    matrix([1.2, 0.1, -0.2, -0.1, 0.8, 0.2, 0.2, -0.1, 1.1])
}

fn core() -> Matrix<f64> {
    matrix([-1.2, 0.04, -0.02, 0.04, -0.2, 0.03, -0.02, 0.03, 0.6])
}

fn project(w: &Matrix<f64>, c: &Matrix<f64>) -> Matrix<f64> {
    let mut result = Matrix::zeros(c.cols(), c.cols());
    for i in 0..c.cols() {
        for j in 0..c.cols() {
            let mut value = 0.;
            for p in 0..c.rows() {
                for q in 0..c.rows() {
                    value += c.get(p, i) * w.get(p, q) * c.get(q, j);
                }
            }
            result.set(i, j, value);
        }
    }
    result
}

fn dense(ctx: &Ctx, source: &DoubleFactorized<'_>, c: &Matrix<f64>) -> Repulsion {
    let n = c.cols();
    let mut eri = vec![0.; n.pow(4)];
    for l in 0..source.summary().eigenvalues.len() {
        let w = project(&source.reconstruct_factor(ctx, l).unwrap(), c);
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

fn settings(bytes: u64) -> fb::Settings {
    let mut value = fb::Settings {
        convergence: 1e-11,
        max_iterations: 256,
        provider_workspace_bytes: bytes,
        ..fb::Settings::default()
    };
    value.stability.mode = StabilityMode::Off;
    value
}

fn hamiltonian<'a>(
    overlap: &'a Matrix<f64>,
    core: &'a Matrix<f64>,
    interaction: &'a dyn TwoElectron<Value = f64>,
) -> fb::Hamiltonian<'a> {
    fb::Hamiltonian {
        overlap,
        core,
        interaction,
        constant: Energy::hartree(0.7),
    }
}

fn near(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-10, "{a} != {b}");
}

fn same_density(a: &Matrix<f64>, b: &Matrix<f64>) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    for (a, b) in a.as_slice().iter().zip(b.as_slice()) {
        assert!((a - b).abs() < 1e-9, "{a} != {b}");
    }
}

fn restricted(
    ctx: &Ctx,
    h: fb::Hamiltonian<'_>,
    s: fb::Settings,
) -> (fb::RhfResult, mp2::Mp2Result) {
    let state = fb::run_rhf(ctx, h, 1, s, None).unwrap();
    let correlation = operators::run_restricted(
        ctx,
        h.interaction,
        mp2::Reference {
            coefficients: &state.coefficients,
            orbital_energies: &state.orbital_energies,
            occupied: state.n_occupied,
        },
        operators::Settings {
            provider_workspace_bytes: s.provider_workspace_bytes,
            ..operators::Settings::default()
        },
    )
    .unwrap();
    (state, correlation)
}

#[test]
fn nonorthogonal_and_projected_views_feed_the_same_rhf_and_mp2_interaction() {
    let owner = Ctx::new();
    let source = fit(&owner);
    assert!(source.summary().eigenvectors > 0 && source.summary().eigenvectors < 6);
    for c in [
        frame(),
        Matrix::from_col_major(3, 2, vec![1., 0., 0.2, 0., 1., -0.1]).unwrap(),
    ] {
        let ctx = Ctx::new();
        let view = source.transform(&ctx, &c).unwrap();
        let s = settings(view.mean_field_workspace_bytes().unwrap());
        let overlap = project(&Matrix::identity(3), &c);
        let core = project(&core(), &c);
        let dense = dense(&owner, &source, &c);
        let (actual, mp2) = restricted(&ctx, hamiltonian(&overlap, &core, &view), s);
        let (expected, reference) = restricted(&ctx, hamiltonian(&overlap, &core, &dense), s);
        near(actual.energy_total, expected.energy_total);
        same_density(&actual.density, &expected.density);
        near(mp2.correlation, reference.correlation);
        near(mp2.same_spin, reference.same_spin);
        near(mp2.opposite_spin, reference.opposite_spin);
        drop(view);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn transported_uhf_mp2_and_both_rohf_conventions_match_dense() {
    let owner = Ctx::new();
    let source = fit(&owner);
    let ctx = Ctx::new();
    let c = frame();
    let view = source.transform(&ctx, &c).unwrap();
    let s = settings(view.mean_field_workspace_bytes().unwrap());
    let overlap = project(&Matrix::identity(3), &c);
    let core = project(&core(), &c);
    let dense = dense(&owner, &source, &c);
    let h = hamiltonian(&overlap, &core, &view);
    let hd = hamiltonian(&overlap, &core, &dense);
    let occupation = Occupation { alpha: 2, beta: 1 };
    let actual = fb::run_uhf(&ctx, h, occupation, s, None).unwrap();
    let expected = fb::run_uhf(&ctx, hd, occupation, s, None).unwrap();
    near(actual.energy_total, expected.energy_total);
    near(actual.s_squared, expected.s_squared);
    same_density(&actual.alpha.density, &expected.alpha.density);
    same_density(&actual.beta.density, &expected.beta.density);
    let alpha = mp2::Reference {
        coefficients: &actual.alpha.coefficients,
        orbital_energies: &actual.alpha.orbital_energies,
        occupied: actual.alpha.n_occupied,
    };
    let beta = mp2::Reference {
        coefficients: &actual.beta.coefficients,
        orbital_energies: &actual.beta.orbital_energies,
        occupied: actual.beta.n_occupied,
    };
    let correlation = operators::run_unrestricted(
        &ctx,
        &view,
        alpha,
        beta,
        operators::Settings {
            provider_workspace_bytes: s.provider_workspace_bytes,
            ..operators::Settings::default()
        },
    )
    .unwrap();
    let reference = mp2::run_unrestricted(
        &ctx,
        dense.as_dense().unwrap(),
        alpha,
        beta,
        mp2::Mp2Settings::default(),
    )
    .unwrap();
    near(correlation.correlation, reference.correlation);
    near(correlation.same_spin, reference.same_spin);
    near(correlation.opposite_spin, reference.opposite_spin);
    for convention in [Convention::Roothaan, Convention::Davidson] {
        let actual = fb::run_rohf(&ctx, h, occupation, s, convention, None).unwrap();
        let expected = fb::run_rohf(&ctx, hd, occupation, s, convention, None).unwrap();
        near(actual.energy_total, expected.energy_total);
        same_density(&actual.density_alpha, &expected.density_alpha);
        same_density(&actual.density_beta, &expected.density_beta);
    }
    drop(view);
    assert_eq!(ctx.memory().used(), 0);
}

fn fingerprint() -> Vec<u64> {
    let owner = Ctx::new();
    let source = fit(&owner);
    let ctx = Ctx::new();
    let c = frame();
    let view = source.transform(&ctx, &c).unwrap();
    let s = settings(view.mean_field_workspace_bytes().unwrap());
    let overlap = project(&Matrix::identity(3), &c);
    let original = core();
    let core = project(&original, &c);
    let (actual, correlation) = restricted(&ctx, hamiltonian(&overlap, &core, &view), s);
    let (expected, reference) = restricted(
        &ctx,
        hamiltonian(&Matrix::identity(3), &original, &source),
        s,
    );
    near(actual.energy_total, expected.energy_total);
    near(correlation.correlation, reference.correlation);
    same_density(
        &c.matmul(&actual.density)
            .unwrap()
            .matmul(&c.transpose())
            .unwrap(),
        &expected.density,
    );
    let mut values = vec![
        actual.energy_total.to_bits(),
        correlation.correlation.to_bits(),
    ];
    values.extend(actual.density.as_slice().iter().map(|v| v.to_bits()));
    values.extend(actual.orbital_energies.iter().map(|v| v.to_bits()));
    drop(view);
    assert_eq!(ctx.memory().used(), 0);
    values
}

#[test]
fn full_rank_transport_preserves_reference_energy_density_and_thread_identity() {
    let mut previous = None;
    for threads in [1, 2, 8] {
        let values = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(fingerprint);
        if let Some(old) = previous.replace(values.clone()) {
            assert_eq!(values, old);
        }
    }
}

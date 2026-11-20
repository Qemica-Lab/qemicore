//! Native molecular THC: orthonormal factors, dense J/K reference and determinism.
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Screening, cholesky, two_electron};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_resource::encoding::{self, PrecisionSettings};
use qemicore_resource::thc::{self, Settings, Stop};
use qemicore_scf::rhf::{self, ScfSettings};
use qemicore_tensor::dense::Matrix;

fn close(a: &Matrix<f64>, b: &Matrix<f64>, tolerance: f64) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
        assert!((x - y).abs() < tolerance, "{x} != {y}");
    }
}

#[test]
fn native_water_integral_objective_matches_independent_four_index_residual() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).unwrap(),
            Atom::new("H", Point::bohr(0.0, 1.43, 1.11)).unwrap(),
            Atom::new("H", Point::bohr(0.0, -1.43, 1.11)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let n = basis.n_functions();
    let engine = MdEngine::new();
    let scf = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).unwrap();
    let c = &scf.coefficients;
    let ct = c.transpose();
    let eri = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .unwrap();
    let exact = qemicore_corr::ao2mo::full(&ctx, &eri, c).unwrap();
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
    for rank in [n, n * (n + 1) / 2] {
        let x = thc::pair_leaves(&ctx, n, rank).unwrap();
        let fit = thc::fit_thc(
            &ctx,
            &vectors,
            &x,
            Settings {
                objective: thc::Objective::Integrals,
                max_iterations: 10,
                ..Settings::default()
            },
        )
        .unwrap();
        let rebuilt: Vec<_> = (0..vectors.len())
            .map(|l| fit.reconstruct_factor(&ctx, l).unwrap())
            .collect();
        let mut norm = 0.0;
        let mut loss = 0.0;
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        let mut original = 0.0;
                        let mut fitted = 0.0;
                        for l in 0..vectors.len() {
                            original += vectors[l].get(p, q) * vectors[l].get(r, s);
                            fitted += rebuilt[l].get(p, q) * rebuilt[l].get(r, s);
                        }
                        norm += original * original;
                        loss += (original - fitted).powi(2);
                        if rank > n {
                            assert!((fitted - exact[((p * n + q) * n + r) * n + s]).abs() < 1e-10);
                        }
                    }
                }
            }
        }
        assert!((fit.relative_residual - (loss / norm).sqrt()).abs() < 1e-11);
        if rank == n {
            assert!(fit.loss_history.len() > 1);
            assert!(fit.loss_history.windows(2).all(|w| w[1] < w[0]));
        } else {
            assert!(fit.relative_residual < 1e-12);
        }
    }
}

#[test]
fn native_water_full_pair_and_compact_fits_are_thread_repeatable() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).unwrap(),
            Atom::new("H", Point::bohr(0.0, 1.43, 1.11)).unwrap(),
            Atom::new("H", Point::bohr(0.0, -1.43, 1.11)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let engine = MdEngine::new();
    let n = basis.n_functions();
    let scf = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).unwrap();
    let c = &scf.coefficients;
    let ct = c.transpose();
    let h = native_core(&ctx, &mol, &basis, engine, c);
    let eri = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .unwrap();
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
    let mut density = Matrix::zeros(n, n);
    for p in 0..scf.n_occupied {
        density.set(p, p, 2.0);
    }
    let ao_density = c.matmul(&density).unwrap().matmul(&ct).unwrap();
    let (j, k) = two_electron::build_jk(&ctx, &ao_density, &eri).unwrap();
    let expected_j = ct.matmul(&j).unwrap().matmul(c).unwrap();
    let expected_k = ct.matmul(&k).unwrap().matmul(c).unwrap();
    let mut previous = None;
    for threads in [1, 3] {
        let bits = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let initial = thc::pair_leaves(&ctx, n, n * (n + 1) / 2).unwrap();
                let exact = thc::fit_thc(&ctx, &vectors, &initial, Settings::default()).unwrap();
                assert_eq!(exact.stop, Stop::ResidualTarget);
                assert!(exact.relative_residual < 1e-12);
                for (l, original) in vectors.iter().enumerate() {
                    close(&exact.reconstruct_factor(&ctx, l).unwrap(), original, 1e-12);
                }
                let (j, k) = exact.contract(&ctx, &density).unwrap();
                close(&j, &expected_j, 1e-10);
                close(&k, &expected_k, 1e-10);
                let mut bits = fingerprint(&exact);
                bits.extend(shared_rhf(&ctx, &h, scf.n_occupied, &exact));
                bits.extend(encoding_fingerprint(&ctx, &h, &exact));
                bits.extend(j.as_slice().iter().chain(k.as_slice()).map(|x| x.to_bits()));
                let initial = thc::pair_leaves(&ctx, n, n).unwrap();
                let compact = thc::fit_thc(
                    &ctx,
                    &vectors,
                    &initial,
                    Settings {
                        max_iterations: 20,
                        ..Settings::default()
                    },
                )
                .unwrap();
                assert!(compact.loss_history.len() > 1);
                assert!(compact.loss_history.windows(2).all(|x| x[1] < x[0]));
                assert!(compact.relative_residual > 1e-8);
                assert_ne!(compact.stop, Stop::ResidualTarget);
                bits.extend(shared_rhf(&ctx, &h, scf.n_occupied, &compact));
                bits.extend(fingerprint(&compact));
                bits.extend(encoding_fingerprint(&ctx, &h, &compact));
                bits
            });
        if let Some(ref old) = previous {
            assert_eq!(&bits, old);
        }
        previous = Some(bits);
    }
}

fn reconstructed_eri(ctx: &Ctx, fit: &thc::Factorization<'_>) -> Vec<f64> {
    let n = fit.leaves().rows();
    let mut eri = vec![0.0; n.pow(4)];
    for l in 0..fit.mixing().cols() {
        let w = fit.reconstruct_factor(ctx, l).unwrap();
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

fn shared_rhf(
    ctx: &Ctx,
    h: &Matrix<f64>,
    occupied: usize,
    fit: &thc::Factorization<'_>,
) -> Vec<u64> {
    use qemicore_common::units::Energy;
    use qemicore_scf::finite_basis::{self as fb, Hamiltonian};
    let overlap = Matrix::identity(h.rows());
    let input = Hamiltonian {
        overlap: &overlap,
        core: h,
        interaction: fit,
        constant: Energy::hartree(0.0),
    };
    let settings = fb::Settings {
        convergence: 1e-10,
        max_iterations: 200,
        provider_workspace_bytes: fit.mean_field_workspace_bytes().unwrap(),
        ..fb::Settings::default()
    };
    let got = fb::run_rhf(ctx, input, occupied, settings, Some(&overlap)).unwrap();
    let dense = qemicore_ints::repulsion::Repulsion::Dense(reconstructed_eri(ctx, fit));
    let expected = fb::run_rhf(
        ctx,
        Hamiltonian {
            interaction: &dense,
            ..input
        },
        occupied,
        settings,
        Some(&overlap),
    )
    .unwrap();
    assert!((got.energy_total - expected.energy_total).abs() < 1e-9);
    close(&got.density, &expected.density, 1e-7);
    assert!(!got.budget.omitted.is_empty());
    let transformed = shared_correlated(
        ctx,
        fit,
        &got.coefficients,
        &got.orbital_energies,
        occupied,
        &dense,
    );
    std::iter::once(got.energy_total.to_bits())
        .chain(got.density.as_slice().iter().map(|v| v.to_bits()))
        .chain(transformed)
        .collect()
}

fn shared_correlated(
    ctx: &Ctx,
    fit: &thc::Factorization<'_>,
    coefficients: &Matrix<f64>,
    orbital_energies: &[f64],
    occupied: usize,
    dense: &qemicore_ints::repulsion::Repulsion,
) -> Vec<u64> {
    use qemicore_corr::ao2mo::{self, OrbitalSet, operators};
    let orbitals = OrbitalSet {
        coefficients,
        occupied,
        active: 1,
    };
    let owner = operators::occupied_virtual_pair(
        ctx,
        fit,
        orbitals,
        orbitals,
        operators::Settings {
            provider_workspace_bytes: fit.mean_field_workspace_bytes().unwrap(),
        },
    )
    .unwrap();
    let expected =
        ao2mo::occupied_virtual_pair(ctx, dense.as_dense().unwrap(), orbitals, orbitals).unwrap();
    assert_eq!(owner.view().data.len(), expected.data.len());
    for (got, expected) in owner.view().data.iter().zip(&expected.data) {
        assert!((got - expected).abs() < 1e-10);
    }
    let mut bits: Vec<_> = owner.view().data.iter().map(|v| v.to_bits()).collect();
    drop(owner);
    let reference = qemicore_corr::mp2::Reference {
        coefficients,
        orbital_energies,
        occupied,
    };
    let settings = qemicore_corr::mp2::operators::Settings {
        mp2: qemicore_corr::mp2::Mp2Settings {
            frozen_core: Some(1),
            fno_threshold: None,
        },
        provider_workspace_bytes: fit.mean_field_workspace_bytes().unwrap(),
    };
    let got = qemicore_corr::mp2::operators::run_restricted(ctx, fit, reference, settings).unwrap();
    let expected = qemicore_corr::mp2::run(
        ctx,
        dense.as_dense().unwrap(),
        coefficients,
        orbital_energies,
        occupied,
        settings.mp2,
    )
    .unwrap();
    for (got, expected) in [
        (got.correlation, expected.correlation),
        (got.same_spin, expected.same_spin),
        (got.opposite_spin, expected.opposite_spin),
    ] {
        assert!((got - expected).abs() < 1e-10);
        bits.push(got.to_bits());
    }
    bits
}

#[test]
fn standalone_thc_open_shell_scf_and_active_projection_preserve_the_model() {
    use qemicore_common::units::Energy;
    use qemicore_corr::active::{self, ActiveSpace, operators};
    use qemicore_mol::Occupation;
    use qemicore_scf::{
        finite_basis::{self as fb, Hamiltonian},
        rohf,
    };
    let ctx = Ctx::new();
    let overlap = Matrix::identity(3);
    let fit = thc::fit_thc(
        &ctx,
        std::slice::from_ref(&overlap),
        &thc::pair_leaves(&ctx, 3, 6).unwrap(),
        Settings::default(),
    )
    .unwrap();
    let mut core = Matrix::square(3);
    for (i, value) in [-1.0, 0.25, 1.5].into_iter().enumerate() {
        core.set(i, i, value);
    }
    let input = Hamiltonian {
        overlap: &overlap,
        core: &core,
        interaction: &fit,
        constant: Energy::hartree(0.3),
    };
    let settings = fb::Settings::default();
    let occ = Occupation { alpha: 2, beta: 1 };
    let mut previous = None;
    for threads in [1, 2, 8] {
        let bits = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let uhf = fb::run_uhf(&ctx, input, occ, settings, None).unwrap();
                assert!((uhf.energy_total - 1.55).abs() < 1e-10);
                let mut bits = vec![uhf.energy_total.to_bits()];
                for convention in [rohf::Convention::Roothaan, rohf::Convention::Davidson] {
                    let rohf = fb::run_rohf(&ctx, input, occ, settings, convention, None).unwrap();
                    assert!((rohf.energy_total - 1.55).abs() < 1e-10);
                    let space = ActiveSpace {
                        core: vec![0],
                        active: vec![1, 2],
                        electrons: 1,
                    };
                    let projected = operators::run(
                        &ctx,
                        input,
                        &rohf.coefficients,
                        &space,
                        operators::Settings::default(),
                    )
                    .unwrap();
                    let expected = active::hamiltonian(
                        &ctx,
                        &core,
                        &reconstructed_eri(&ctx, &fit),
                        &rohf.coefficients,
                        &space,
                    )
                    .unwrap();
                    close(&projected.hamiltonian.one_body, &expected.one_body, 1e-11);
                    for (a, b) in projected
                        .hamiltonian
                        .two_body
                        .iter()
                        .zip(&expected.two_body)
                    {
                        assert!((a - b).abs() < 1e-11);
                    }
                    assert!((projected.hamiltonian.core_energy + 1.0).abs() < 1e-11);
                    assert_eq!(projected.energy_constant, Energy::hartree(0.3));
                    assert!(!projected.budget.omitted.is_empty());
                    bits.push(rohf.energy_total.to_bits());
                    bits.extend(
                        projected
                            .hamiltonian
                            .one_body
                            .as_slice()
                            .iter()
                            .chain(&projected.hamiltonian.two_body)
                            .map(|v| v.to_bits()),
                    );
                }
                bits
            });
        if let Some(old) = previous {
            assert_eq!(bits, old);
        }
        previous = Some(bits);
    }
}

fn native_core(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: MdEngine,
    c: &Matrix<f64>,
) -> Matrix<f64> {
    use qemicore_ints::OneElectronOperator::{Kinetic, NuclearAttraction};
    let kinetic = engine
        .one_electron(ctx, mol, basis, Kinetic, Derivative::Value)
        .unwrap();
    let attraction = engine
        .one_electron(ctx, mol, basis, NuclearAttraction, Derivative::Value)
        .unwrap();
    c.transpose()
        .matmul(&kinetic.axpy(1.0, &attraction).unwrap())
        .unwrap()
        .matmul(c)
        .unwrap()
}

fn encoding_fingerprint(ctx: &Ctx, h: &Matrix<f64>, fit: &thc::Factorization<'_>) -> Vec<u64> {
    let analysis =
        encoding::thc::analyze(ctx, h, fit, 0.001, PrecisionSettings::default()).unwrap();
    assert!(analysis.cost.toffolis > 0);
    assert_eq!(
        analysis.cost.toffolis,
        analysis.cost.steps * analysis.cost.toffolis_per_step
    );
    analysis
        .corrected_one_body
        .as_slice()
        .iter()
        .map(|v| v.to_bits())
        .chain([
            analysis.lambda.one_body.to_bits(),
            analysis.lambda.two_body.to_bits(),
            analysis.electronic_offset.to_bits(),
            analysis.cost.toffolis_per_step,
            analysis.cost.steps,
            analysis.cost.toffolis,
            analysis.cost.logical_qubits,
            u64::from(analysis.cost.rotation_bits),
        ])
        .collect()
}

fn fingerprint(fit: &thc::Factorization<'_>) -> Vec<u64> {
    fit.leaves()
        .as_slice()
        .iter()
        .chain(fit.mixing().as_slice())
        .chain(fit.core().as_slice())
        .chain(&fit.loss_history)
        .chain([
            &fit.relative_residual,
            &fit.gradient_norm,
            &fit.metric_ratio,
        ])
        .map(|x| x.to_bits())
        .chain([fit.replacement_error.plus.to_bits()])
        .collect()
}

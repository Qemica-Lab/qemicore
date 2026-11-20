//! Native X2C HF/KS frames feed the existing interacting resource substrate.
use qemicore_basis::BasisSet;
use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_corr::ao2mo::{self, x2c};
use qemicore_dft::{
    functional::{Functional, mixture::Mixture, pbe::Pbe0},
    grid::GridSettings,
    x2c::{self as ks, Spin},
};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Screening, cholesky};
use qemicore_resource::encoding::{self, BlockEncoding};
use qemicore_scf::x2c::{self as scf, GaussianNuclei, NuclearModel, Settings};
use qemicore_tensor::dense::Matrix;

fn energy(one: &Matrix<f64>, two: &[f64], constant: f64, a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    let n = one.rows();
    let mut e = constant;
    for p in 0..n {
        for q in 0..n {
            e += (a.get(p, q) + b.get(p, q)) * one.get(p, q);
            for r in 0..n {
                for s in 0..n {
                    e += 0.5
                        * ((a.get(p, q) + b.get(p, q))
                            * (a.get(r, s) + b.get(r, s))
                            * two[((p * n + q) * n + r) * n + s]
                            - (a.get(p, q) * a.get(r, s) + b.get(p, q) * b.get(r, s))
                                * two[((p * n + r) * n + q) * n + s]);
                }
            }
        }
    }
    e
}

#[test]
fn actual_ks_frames_represent_the_bare_operator_not_the_xc_energy() {
    let ctx = Ctx::new();
    for finite in [false, true] {
        for direct in [false, true] {
            for custom in [false, true] {
                for (charge, mult, spin) in [
                    (1, 1, Spin::Restricted),
                    (0, 2, Spin::Unrestricted),
                    (2, 2, Spin::Unrestricted),
                ] {
                    let mol = qemicore_mol::io::xyz::parse(
                        "He 0.1 -0.2 -0.4\nH 0.3 -0.1 0.4",
                        charge,
                        mult,
                    )
                    .unwrap();
                    let b = BasisSet::build("STO-3G", &mol).unwrap();
                    let nuclei = if finite {
                        NuclearModel::Gaussian(
                            GaussianNuclei::from_rms_radii(&[Length::bohr(0.4), Length::bohr(0.7)])
                                .unwrap(),
                        )
                    } else {
                        NuclearModel::Point
                    };
                    let f: Box<dyn Functional> = if custom {
                        Box::new(
                            Mixture::new("PBE0", 0.23, &[(0.37, "slater"), (0.4, "pbe-c")])
                                .unwrap(),
                        )
                    } else {
                        Box::new(Pbe0)
                    };
                    let r = ks::run_with_nuclei(
                        &ctx,
                        &mol,
                        &b,
                        Settings {
                            convergence: 1e-12,
                            max_iterations: 256,
                            direct,
                            ..Default::default()
                        },
                        spin,
                        f,
                        GridSettings {
                            radial: 12,
                            angular_degree: 9,
                            prune: custom,
                        },
                        &nuclei,
                    )
                    .unwrap();
                    let s = &r.state;
                    let c = &s.alpha().coefficients;
                    let h = x2c::assemble(&ctx, &mol, &b, &nuclei, c).unwrap();
                    assert_eq!(h.nuclear_model(), &nuclei);
                    assert_eq!(h.occupation(), mol.occupation().unwrap());
                    let sc = s.hamiltonian.overlap.matmul(c).unwrap();
                    let a = ao2mo::one_electron(&s.alpha().density, &sc).unwrap();
                    let beta = ao2mo::one_electron(&s.beta().density, &sc).unwrap();
                    let got = energy(h.one_body(), h.two_body(), h.nuclear_repulsion(), &a, &beta);
                    let eri = MdEngine
                        .eri_dense(&ctx, &b, Screening { threshold: 0. }, Derivative::Value)
                        .unwrap();
                    let expected = energy(
                        &s.hamiltonian.hcore,
                        &eri,
                        h.nuclear_repulsion(),
                        &s.alpha().density,
                        &s.beta().density,
                    );
                    assert!((got - expected).abs() < 2e-10);
                    assert!((got - s.energy_total()).abs() > 1e-4);
                    assert!(r.xc_energy.abs() > 1e-3);
                    let core = c
                        .transpose()
                        .matmul(&s.hamiltonian.hcore)
                        .unwrap()
                        .matmul(c)
                        .unwrap();
                    assert!(core.axpy(-1., h.one_body()).unwrap().max_abs() < 2e-12);
                }
            }
        }
    }
}

#[test]
fn native_hamiltonian_feeds_existing_sf_df_resource_models() {
    let ctx = Ctx::new();
    let mol = qemicore_mol::io::xyz::parse("H 0 0 0\nH 0 0 0.74", 0, 1).unwrap();
    let b = BasisSet::build("STO-3G", &mol).unwrap();
    for nuclei in [
        NuclearModel::Point,
        NuclearModel::Gaussian(
            GaussianNuclei::from_rms_radii(&[Length::bohr(0.1), Length::bohr(0.2)]).unwrap(),
        ),
    ] {
        let r = scf::run_rhf_with_nuclei(&ctx, &mol, &b, Settings::default(), &nuclei).unwrap();
        let h = x2c::assemble(&ctx, &mol, &b, &nuclei, r.coefficients()).unwrap();
        let n = h.one_body().rows();
        let chol = cholesky::decompose(&ctx, h.two_body(), n, 1e-10).unwrap();
        let mut factors = Vec::new();
        for l in 0..chol.rank {
            let mut w = Matrix::square(n);
            for p in 0..n {
                for q in 0..n {
                    w.set(
                        p,
                        q,
                        0.5 * (chol.vectors[l * n * n + p * n + q]
                            + chol.vectors[l * n * n + q * n + p]),
                    );
                }
            }
            factors.push(w);
        }
        let mut reconstructed = vec![0.; n.pow(4)];
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        for w in &factors {
                            reconstructed[((p * n + q) * n + r) * n + s] +=
                                w.get(p, q) * w.get(r, s);
                        }
                    }
                }
            }
        }
        for (a, b) in reconstructed.iter().zip(h.two_body()) {
            assert!((a - b).abs() < 1e-9);
        }
        let error =
            qemicore_resource::budget::factorization(h.two_body(), &reconstructed, n).unwrap();
        let lambda = qemicore_resource::hamiltonian::lambda(h.one_body(), h.two_body()).unwrap();
        let estimate = qemicore_resource::estimate_with(lambda, 1e-3, Some(error), None).unwrap();
        assert_eq!(estimate.system_qubits, 4);
        assert!(estimate.queries > 0. && estimate.queries.is_finite());
        let corrected = encoding::corrected_one_body(h.one_body(), h.two_body()).unwrap();
        let sf = encoding::lambda_single(&corrected, &factors).unwrap();
        let df = encoding::double_factorize(&ctx, &factors, 1e-10).unwrap();
        let dl = encoding::lambda_double(&ctx, &corrected, &df).unwrap();
        let inputs = encoding::Inputs {
            spin_orbitals: 2 * n,
            lambda: sf.total(),
            precision: 1e-3,
            coefficient_bits: 10,
        };
        let sf_cost = encoding::SingleFactorization {
            rank: factors.len(),
        }
        .cost(&inputs)
        .unwrap();
        let df_cost = encoding::DoubleFactorization {
            rank: df.rank,
            eigenvectors: df.eigenvectors,
            rotation_bits: 16,
        }
        .cost(&encoding::Inputs {
            lambda: dl.total(),
            ..inputs
        })
        .unwrap();
        for cost in [sf_cost, df_cost] {
            assert!(cost.toffolis > 0 && cost.logical_qubits >= 4);
        }
        // This is a composability check, not a public resource job or a
        // physical/state-preparation/finite-precision error certificate.
    }
}

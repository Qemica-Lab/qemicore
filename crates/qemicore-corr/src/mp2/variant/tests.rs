//! The variants against arithmetic that does not go through the pair loops:
//! the conventional loop written out again, the two-coefficient formula, and
//! the spin-orbital regularised sum of the paper over transformed integrals.
//!
//! Every system is water in STO-3G (seven functions) with the fitted
//! Hamiltonian of `ao2mo::fitted_tests::fixture`.

use super::super::{
    Fitting, Mp2Settings, Reference, run, run_fitted, run_fitted_variant, run_unrestricted,
    run_unrestricted_fitted_variant, run_unrestricted_variant, run_variant,
};
use super::*;
use crate::ao2mo::{self, fitted_tests::fixture};
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::TermKind;
use qemicore_tensor::dense::Matrix;

const FITTING: Fitting<'static> = Fitting {
    auxiliary: "cc-pVDZ-RIFIT",
    n_atoms: 3,
};

/// Occupied levels well below the virtual ones, spread so the gaps differ
/// and the smallest (`2·(0.25 + 0.3)`) is small enough for a regulariser at
/// its published strength to matter.
fn levels(n: usize, occupied: usize, shift: f64) -> Vec<f64> {
    (0..n)
        .map(|k| {
            if k < occupied {
                -1.0 + 0.175 * k as f64 + shift
            } else {
                0.25 + 0.35 * (k - occupied) as f64 - shift
            }
        })
        .collect()
}

fn settings(frozen: Option<usize>) -> Mp2Settings {
    Mp2Settings {
        frozen_core: frozen,
        fno_threshold: None,
    }
}

const VARIANTS: [Mp2Variant; 7] = [
    Mp2Variant::Plain,
    Mp2Variant::Scs,
    Mp2Variant::Sos,
    Mp2Variant::Scaled {
        opposite_spin: 0.27,
        same_spin: 0.0,
    },
    Mp2Variant::Scaled {
        opposite_spin: 0.5,
        same_spin: 0.25,
    },
    Mp2Variant::Kappa {
        kappa: KAPPA_RECOMMENDED,
    },
    Mp2Variant::SigmaSquared {
        sigma: SIGMA_SQUARED_RECOMMENDED,
    },
];

/// `(pq|rs)` in the orbitals `c`, by four plain one-index contractions.
fn molecular_integrals(eri: &[f64], c: &Matrix<f64>, n: usize) -> Vec<f64> {
    let mut current = eri.to_vec();
    for _ in 0..4 {
        // Contract the first index and rotate it to the back: after four
        // passes every index is transformed and the order is restored.
        let mut next = vec![0.0; n * n * n * n];
        for p in 0..n {
            for mu in 0..n {
                let weight = c.get(mu, p);
                for rest in 0..n * n * n {
                    next[rest * n + p] += weight * current[mu * n * n * n + rest];
                }
            }
        }
        current = next;
    }
    current
}

/// The paper's spin-orbital sum, `−¼ Σ |⟨ij‖ab⟩|² w(Δ) / Δ`, split by the
/// spins of `i` and `j`. Returns `(same spin, opposite spin)`.
///
/// Spin orbitals are numbered `2·p + σ`; `⟨ij‖ab⟩ = (ia|jb) − (ib|ja)` with
/// each integral present only when its two charge distributions each hold
/// one spin. Nothing here is spin-summed, which is what makes it a check on
/// the closed-shell formula and on the three unrestricted blocks alike.
fn spin_orbital_sum(
    mo: &[f64],
    n: usize,
    energies: [&[f64]; 2],
    occupied: [usize; 2],
    frozen: usize,
    weight: impl Fn(f64) -> f64,
) -> (f64, f64) {
    let integral = |p: usize, q: usize, r: usize, s: usize| mo[((p * n + q) * n + r) * n + s];
    let (mut same, mut opposite) = (0.0, 0.0);
    for si in 0..2 {
        for sj in 0..2 {
            for sa in 0..2 {
                for sb in 0..2 {
                    for i in frozen..occupied[si] {
                        for j in frozen..occupied[sj] {
                            for a in occupied[sa]..n {
                                for b in occupied[sb]..n {
                                    let mut bar = 0.0;
                                    if si == sa && sj == sb {
                                        bar += integral(i, a, j, b);
                                    }
                                    if si == sb && sj == sa {
                                        bar -= integral(i, b, j, a);
                                    }
                                    let gap = energies[sa][a] + energies[sb][b]
                                        - energies[si][i]
                                        - energies[sj][j];
                                    let term = -0.25 * bar * bar * weight(gap) / gap;
                                    if si == sj {
                                        same += term;
                                    } else {
                                        opposite += term;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    (same, opposite)
}

fn close(name: &str, got: f64, want: f64, tolerance: f64) {
    assert!(
        (got - want).abs() < tolerance,
        "{name}: {got:.15e} vs {want:.15e}"
    );
}

/// **(a) The plain variant is conventional MP2 to the bit**, and so are the
/// unregularised components a regularised run carries. The loops as they
/// stood before the variants existed are written out here, over the same
/// transformed block, and every route's plain numbers are held to them by
/// bit pattern: closed shell and unrestricted, with and without a frozen
/// core.
#[test]
fn the_plain_variant_is_the_conventional_sum_to_the_bit() {
    let ctx = Ctx::new();
    let (_, dense, c, n) = fixture();
    let e = levels(n, 5, 0.0);
    for frozen in [None, Some(1)] {
        let active = frozen.unwrap_or(0);
        let g = ao2mo::occupied_virtual(&ctx, &dense, &c, 5, active).expect("block");
        let (occ, vir) = (&e[active..5], &e[5..]);
        let (mut same, mut opposite) = (0.0, 0.0);
        let (mut half_same, mut mixed) = (0.0, 0.0);
        for i in 0..g.nocc {
            for j in 0..g.nocc {
                for a in 0..g.nvir {
                    for b in 0..g.nvir {
                        let denominator = occ[i] + occ[j] - vir[a] - vir[b];
                        let direct = g.get(i, a, j, b);
                        let exchange = g.get(i, b, j, a);
                        opposite += direct * direct / denominator;
                        same += direct * (direct - exchange) / denominator;
                        half_same += 0.5 * direct * (direct - g.get(i, b, j, a)) / denominator;
                        mixed += direct * direct / denominator;
                    }
                }
            }
        }
        let bits = |name: &str, got: f64, want: f64| {
            assert_eq!(got.to_bits(), want.to_bits(), "{name}: {got:e} vs {want:e}");
        };
        let old = run(&ctx, &dense, &c, &e, 5, settings(frozen)).expect("mp2");
        let plain = run_variant(&ctx, &dense, &c, &e, 5, settings(frozen), Mp2Variant::Plain)
            .expect("plain");
        for out in [&old, &plain] {
            bits("same spin", out.same_spin, same);
            bits("opposite spin", out.opposite_spin, opposite);
            bits("correlation", out.correlation, same + opposite);
            assert_eq!(out.variant, Mp2Variant::Plain);
            assert!(out.unregularised.is_none());
        }
        let kappa = run_variant(
            &ctx,
            &dense,
            &c,
            &e,
            5,
            settings(frozen),
            Mp2Variant::kappa_recommended(),
        )
        .expect("kappa");
        let carried = kappa.unregularised.expect("plain components carried");
        bits("carried same spin", carried.same_spin, same);
        bits("carried opposite spin", carried.opposite_spin, opposite);
        bits(
            "smallest denominator",
            kappa.smallest_denominator,
            old.smallest_denominator,
        );

        // Unrestricted, on the same orbitals for both spins: three blocks
        // that are here one block, summed as `block_sum` always summed them.
        let r = Reference {
            coefficients: &c,
            orbital_energies: &e,
            occupied: 5,
        };
        let old = run_unrestricted(&ctx, &dense, r, r, settings(frozen)).expect("ump2");
        let plain =
            run_unrestricted_variant(&ctx, &dense, r, r, settings(frozen), Mp2Variant::Plain)
                .expect("plain");
        for out in [&old, &plain] {
            bits("u same spin", out.same_spin, half_same + half_same);
            bits("u opposite spin", out.opposite_spin, mixed);
            bits(
                "u correlation",
                out.correlation,
                (half_same + half_same) + mixed,
            );
            assert_eq!(out.variant, Mp2Variant::Plain);
        }
    }
}

/// **(b) A scaled variant is `c_os·E_OS + c_ss·E_SS` of the plain
/// components**, on all four routes, with the components themselves left
/// unscaled and the coefficients on the result. Rescaling a finished plain
/// result gives the same numbers.
#[test]
fn the_scaled_variants_are_two_coefficients_on_the_plain_components() {
    let ctx = Ctx::new();
    let (fitted, dense, c, n) = fixture();
    let e = levels(n, 5, 0.0);
    let e_beta = levels(n, 4, 0.02);
    let alpha = Reference {
        coefficients: &c,
        orbital_energies: &e,
        occupied: 5,
    };
    let beta = Reference {
        coefficients: &c,
        orbital_energies: &e_beta,
        occupied: 4,
    };
    let published = [
        (Mp2Variant::Scs, 1.2, 1.0 / 3.0, "SCS-MP2"),
        (Mp2Variant::Sos, 1.3, 0.0, "SOS-MP2"),
        (VARIANTS[3], 0.27, 0.0, "scaled MP2"),
        (VARIANTS[4], 0.5, 0.25, "scaled MP2"),
    ];
    for frozen in [None, Some(1)] {
        let s = settings(frozen);
        for route in 0..4 {
            let go = |variant: Mp2Variant| match route {
                0 => run_variant(&ctx, &dense, &c, &e, 5, s, variant),
                1 => run_fitted_variant(&ctx, &fitted, &c, &e, 5, s, FITTING, variant),
                2 => run_unrestricted_variant(&ctx, &dense, alpha, beta, s, variant),
                _ => {
                    run_unrestricted_fitted_variant(&ctx, &fitted, alpha, beta, s, FITTING, variant)
                }
            };
            let plain = go(Mp2Variant::Plain).expect("plain");
            assert!(plain.same_spin < -1e-4 && plain.opposite_spin < -1e-4);
            for (variant, c_os, c_ss, name) in published {
                let out = go(variant).expect("scaled");
                assert_eq!(out.variant, variant);
                assert_eq!(out.variant.name(), name);
                assert_eq!(out.variant.spin_scaling(), (c_os, c_ss));
                assert_eq!(out.same_spin.to_bits(), plain.same_spin.to_bits());
                assert_eq!(out.opposite_spin.to_bits(), plain.opposite_spin.to_bits());
                assert!(out.unregularised.is_none());
                close(
                    name,
                    out.correlation,
                    c_os * plain.opposite_spin + c_ss * plain.same_spin,
                    1e-12,
                );
                assert_eq!(out.frozen_core, plain.frozen_core);
                assert_eq!(out.fitting, plain.fitting);
                let method = |r: &super::super::Mp2Result| {
                    r.budget
                        .terms
                        .iter()
                        .find(|t| t.kind == TermKind::Method)
                        .map(|t| (t.minus.to_bits(), t.plus.to_bits()))
                };
                let again = plain.rescaled(variant).expect("rescaled");
                assert_eq!(again.correlation.to_bits(), out.correlation.to_bits());
                assert_eq!(again.variant, variant);
                assert_eq!(method(&again), method(&out));
                assert_eq!(again.budget.terms.len(), out.budget.terms.len());
            }
        }
    }
}

/// **(c) The regularised sums are the paper's**, eqs. 4 (p = 2) and 7 of
/// Shee et al. 2021 evaluated over spin orbitals from integrals transformed
/// in the test: closed shell and a five-α, four-β open shell, with and
/// without a frozen core. The unregularised components carried beside them
/// are the same sum with unit weight, the opposite-spin component shrinks,
/// and a strong regulariser is conventional MP2.
#[test]
fn the_regularised_sums_are_the_published_ones() {
    let ctx = Ctx::new();
    let (_, dense, c, n) = fixture();
    let mo = molecular_integrals(&dense, &c, n);
    let e = levels(n, 5, 0.0);
    let e_beta = levels(n, 4, 0.02);
    let alpha = Reference {
        coefficients: &c,
        orbital_energies: &e,
        occupied: 5,
    };
    let beta = Reference {
        coefficients: &c,
        orbital_energies: &e_beta,
        occupied: 4,
    };
    for frozen in [None, Some(1)] {
        let s = settings(frozen);
        let active = frozen.unwrap_or(0);
        for kappa in [0.4, KAPPA_RECOMMENDED, 1.45] {
            let kappa_weight = |gap: f64| (1.0 - (-kappa * gap).exp()).powi(2);
            let sigma = kappa * 0.4;
            let sigma_weight = |gap: f64| 1.0 - (-sigma * gap * gap).exp();
            let weights: [(Mp2Variant, &dyn Fn(f64) -> f64); 2] = [
                (Mp2Variant::Kappa { kappa }, &kappa_weight),
                (Mp2Variant::SigmaSquared { sigma }, &sigma_weight),
            ];
            for (variant, weight) in weights {
                let closed = run_variant(&ctx, &dense, &c, &e, 5, s, variant).expect("closed");
                let open =
                    run_unrestricted_variant(&ctx, &dense, alpha, beta, s, variant).expect("open");
                let cases = [
                    (closed, [e.as_slice(), e.as_slice()], [5, 5]),
                    (open, [e.as_slice(), e_beta.as_slice()], [5, 4]),
                ];
                for (out, energies, occupied) in cases {
                    let (same, opposite) =
                        spin_orbital_sum(&mo, n, energies, occupied, active, weight);
                    let (plain_same, plain_opposite) =
                        spin_orbital_sum(&mo, n, energies, occupied, active, |_| 1.0);
                    assert_eq!(out.variant, variant);
                    close("same spin", out.same_spin, same, 1e-11);
                    close("opposite spin", out.opposite_spin, opposite, 1e-11);
                    close("total", out.correlation, same + opposite, 1e-11);
                    let carried = out.unregularised.expect("plain components carried");
                    close("plain same spin", carried.same_spin, plain_same, 1e-11);
                    close(
                        "plain opposite spin",
                        carried.opposite_spin,
                        plain_opposite,
                        1e-11,
                    );
                    // Every opposite-spin term is a square over a negative
                    // denominator, and every weight lies strictly inside
                    // (0, 1): the damped component is strictly smaller.
                    assert!(
                        out.opposite_spin < 0.0 && out.opposite_spin > carried.opposite_spin + 1e-6,
                        "{} vs {}",
                        out.opposite_spin,
                        carried.opposite_spin
                    );
                }
            }
        }
        // The smallest gap is 1.1 Ha: at κ = 60 the weight differs from one
        // by e^{-66}, below the last bit.
        let plain = run_variant(&ctx, &dense, &c, &e, 5, s, Mp2Variant::Plain).expect("plain");
        let mut last = f64::INFINITY;
        for kappa in [1.0, 3.0, 9.0, 60.0] {
            let out = run_variant(&ctx, &dense, &c, &e, 5, s, Mp2Variant::Kappa { kappa })
                .expect("kappa");
            let miss = (out.opposite_spin - plain.opposite_spin).abs();
            assert!(miss < last, "kappa = {kappa}: {miss:e} after {last:e}");
            last = miss;
        }
        assert!(last < 1e-13, "{last:e}");
        for variant in [
            Mp2Variant::Kappa { kappa: 60.0 },
            Mp2Variant::SigmaSquared { sigma: 60.0 },
        ] {
            let out = run_variant(&ctx, &dense, &c, &e, 5, s, variant).expect("strong");
            close("limit", out.correlation, plain.correlation, 1e-13);
            close("limit same spin", out.same_spin, plain.same_spin, 1e-13);
        }
    }
}

/// The weights themselves, against the formulas written with `exp`: zero at
/// a closed gap, one at a wide one, and between at the published strengths.
#[test]
fn the_damping_factors_are_the_published_functions() {
    let kappa = Mp2Variant::kappa_recommended();
    let sigma = Mp2Variant::sigma_squared_recommended();
    assert_eq!(kappa, Mp2Variant::Kappa { kappa: 1.1 });
    assert_eq!(sigma, Mp2Variant::SigmaSquared { sigma: 0.4 });
    for gap in [1e-3_f64, 0.1, 0.5, 1.0, 2.2, 7.0] {
        let want = (1.0 - (-1.1 * gap).exp()).powi(2);
        close("kappa", kappa.damping(gap), want, 1e-15);
        let want = 1.0 - (-0.4 * gap * gap).exp();
        close("sigma squared", sigma.damping(gap), want, 1e-15);
        for variant in [kappa, sigma] {
            let w = variant.damping(gap);
            assert!(w > 0.0 && w < 1.0, "{w}");
        }
        for variant in &VARIANTS[..5] {
            assert_eq!(variant.damping(gap).to_bits(), 1.0_f64.to_bits());
            assert!(!variant.is_regularised());
        }
    }
    assert_eq!(kappa.damping(0.0).to_bits(), 0.0_f64.to_bits());
    assert_eq!(sigma.damping(0.0).to_bits(), 0.0_f64.to_bits());
    assert_eq!(kappa.damping(1e3).to_bits(), 1.0_f64.to_bits());
    assert_eq!(Mp2Variant::default(), Mp2Variant::Plain);
    assert_eq!(
        Mp2Variant::Scs.spin_scaling(),
        (SCS_OPPOSITE_SPIN, SCS_SAME_SPIN)
    );
    assert_eq!(Mp2Variant::Sos.spin_scaling(), (SOS_OPPOSITE_SPIN, 0.0));
}

/// **(d) and (e): every variant gives one answer on a closed shell by the
/// restricted and the unrestricted route, and by the dense and the fitted
/// route** on the fitted Hamiltonian, to the tolerance the plain tests use.
#[test]
fn every_variant_agrees_across_reference_and_integral_routes() {
    let ctx = Ctx::new();
    let (fitted, dense, c, n) = fixture();
    let e = levels(n, 5, 0.0);
    let r = Reference {
        coefficients: &c,
        orbital_energies: &e,
        occupied: 5,
    };
    for frozen in [None, Some(1)] {
        let s = settings(frozen);
        for variant in VARIANTS {
            let closed = run_variant(&ctx, &dense, &c, &e, 5, s, variant).expect("rmp2");
            let others = [
                run_unrestricted_variant(&ctx, &dense, r, r, s, variant).expect("ump2"),
                run_fitted_variant(&ctx, &fitted, &c, &e, 5, s, FITTING, variant).expect("ri"),
                run_unrestricted_fitted_variant(&ctx, &fitted, r, r, s, FITTING, variant)
                    .expect("ri-ump2"),
            ];
            assert!(closed.correlation < -1e-4, "trivial fixture");
            for (route, other) in others.iter().enumerate() {
                let name = format!("{} route {route} frozen {frozen:?}", variant.name());
                close(&name, other.correlation, closed.correlation, 1e-11);
                close(&name, other.same_spin, closed.same_spin, 1e-11);
                close(&name, other.opposite_spin, closed.opposite_spin, 1e-11);
                assert_eq!(other.variant, variant);
                assert_eq!(other.frozen_core, frozen.unwrap_or(0));
                assert_eq!(
                    other.unregularised.is_some(),
                    variant.is_regularised(),
                    "{name}"
                );
                if let (Some(a), Some(b)) = (other.unregularised, closed.unregularised) {
                    close(&name, a.same_spin, b.same_spin, 1e-11);
                    close(&name, a.opposite_spin, b.opposite_spin, 1e-11);
                }
            }
            assert!(others[1].fitting.is_some() && others[2].fitting.is_some());
            let plain = run_fitted(&ctx, &fitted, &c, &e, 5, s, FITTING).expect("plain ri");
            assert_eq!(others[1].fitting, plain.fitting);
        }
    }
}

/// What a variant cannot do is refused by name: parameters outside its
/// definition, frozen natural orbitals, and rescaling anything but a plain,
/// untruncated result.
#[test]
fn undefined_variant_requests_are_refused() {
    let ctx = Ctx::new();
    let (fitted, dense, c, n) = fixture();
    let e = levels(n, 5, 0.0);
    let r = Reference {
        coefficients: &c,
        orbital_energies: &e,
        occupied: 5,
    };
    let bad = [
        Mp2Variant::Kappa { kappa: 0.0 },
        Mp2Variant::Kappa { kappa: -1.1 },
        Mp2Variant::Kappa {
            kappa: f64::INFINITY,
        },
        Mp2Variant::Kappa { kappa: f64::NAN },
        Mp2Variant::SigmaSquared { sigma: 0.0 },
        Mp2Variant::SigmaSquared { sigma: f64::NAN },
        Mp2Variant::Scaled {
            opposite_spin: f64::NAN,
            same_spin: 0.0,
        },
        Mp2Variant::Scaled {
            opposite_spin: 1.0,
            same_spin: -0.1,
        },
        Mp2Variant::Scaled {
            opposite_spin: f64::INFINITY,
            same_spin: 1.0,
        },
    ];
    let s = settings(None);
    for variant in bad {
        let errors = [
            run_variant(&ctx, &dense, &c, &e, 5, s, variant).expect_err("dense"),
            run_fitted_variant(&ctx, &fitted, &c, &e, 5, s, FITTING, variant).expect_err("ri"),
            run_unrestricted_variant(&ctx, &dense, r, r, s, variant).expect_err("ump2"),
            run_unrestricted_fitted_variant(&ctx, &fitted, r, r, s, FITTING, variant)
                .expect_err("ri-ump2"),
        ];
        for err in errors {
            assert_eq!(err.code(), "INVALID_INPUT", "{variant:?}: {err}");
            assert!(err.to_string().contains("corr.mp2_variant"), "{err}");
        }
    }
    for variant in VARIANTS {
        assert!(variant.validate().is_ok(), "{variant:?}");
    }

    // Frozen natural orbitals are conventional MP2's.
    let fno = Mp2Settings {
        frozen_core: None,
        fno_threshold: Some(1e-4),
    };
    let truncated = run_variant(&ctx, &dense, &c, &e, 5, fno, Mp2Variant::Plain);
    for variant in &VARIANTS[1..] {
        let errors = [
            run_variant(&ctx, &dense, &c, &e, 5, fno, *variant).expect_err("dense"),
            run_fitted_variant(&ctx, &fitted, &c, &e, 5, fno, FITTING, *variant).expect_err("ri"),
        ];
        for err in errors {
            assert_eq!(err.code(), "UNSUPPORTED", "{err}");
            assert!(err.to_string().contains("frozen natural orbitals"), "{err}");
        }
    }

    let plain = run_variant(&ctx, &dense, &c, &e, 5, s, Mp2Variant::Plain).expect("plain");
    let same = plain.rescaled(Mp2Variant::Plain).expect("unchanged");
    assert_eq!(same.correlation.to_bits(), plain.correlation.to_bits());
    for variant in &VARIANTS[5..] {
        let err = plain.rescaled(*variant).expect_err("regularised");
        assert_eq!(err.code(), "UNSUPPORTED", "{err}");
    }
    let scs = plain.rescaled(Mp2Variant::Scs).expect("scs");
    let err = scs.rescaled(Mp2Variant::Sos).expect_err("already scaled");
    assert_eq!(err.code(), "UNSUPPORTED", "{err}");
    if let Ok(truncated) = truncated {
        assert!(truncated.fno.is_some());
        let err = truncated.rescaled(Mp2Variant::Scs).expect_err("fno");
        assert_eq!(err.code(), "UNSUPPORTED", "{err}");
    }
}

//! The IEF-PCM response against closed forms, with no quantum mechanics.
//!
//! The independent references: Born's ion; Kirkwood's series for point
//! charges inside a dielectric sphere (J. G. Kirkwood, J. Chem. Phys. 2, 351
//! (1934)), in which the multipole of degree `l` is screened by
//! `(l+1)(ε−1)/((l+1)ε + l)`; and the conductor limit, in which IEF-PCM and
//! C-PCM are the same equation. Kirkwood's series is the exact answer of the
//! dielectric boundary problem that IEF-PCM discretises and that C-PCM
//! approximates, so at a low dielectric constant it separates the two.

use qemicore_common::ctx::Ctx;
use qemicore_solv::cavity::{self, Cavity, Sphere};
use qemicore_solv::cpcm::{self, ReactionField, Screening, SoluteCharge};
use qemicore_solv::ief::{self, IefField, MAX_ELEMENTS};

fn sphere_at_origin(radius: f64, frequency: u32) -> Cavity {
    cavity::from_spheres(
        &Ctx::new(),
        &[Sphere {
            centre: [0.0; 3],
            radius,
        }],
        frequency,
    )
    .expect("cavity")
}

fn ief_energy(cavity: Cavity, epsilon: f64, solute: &[SoluteCharge]) -> f64 {
    let ctx = Ctx::new();
    let field = IefField::new(&ctx, cavity, epsilon).expect("field");
    ief::classical(&ctx, &field, solute)
        .expect("classical")
        .energy
}

fn cpcm_energy(cavity: Cavity, epsilon: f64, solute: &[SoluteCharge]) -> f64 {
    let ctx = Ctx::new();
    let field = ReactionField::new(&ctx, cavity, epsilon, Screening::Cpcm).expect("field");
    cpcm::classical(&ctx, &field, solute)
        .expect("classical")
        .energy
}

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// Kirkwood (1934): the reaction-field energy of point charges inside a
/// sphere of radius `a`, centred on the origin, with vacuum inside and a
/// dielectric `ε` outside:
///
/// `E = −½ Σ_ij q_i q_j Σ_l (l+1)(ε−1)/((l+1)ε+l) · s_i^l s_j^l / a^{2l+1} · P_l(cos γ_ij)`.
fn kirkwood_energy(radius: f64, epsilon: f64, solute: &[SoluteCharge]) -> f64 {
    let mut energy = 0.0;
    for a in solute {
        for b in solute {
            let (sa, sb) = (norm(a.position), norm(b.position));
            let cosine = if sa == 0.0 || sb == 0.0 {
                1.0
            } else {
                (a.position[0] * b.position[0]
                    + a.position[1] * b.position[1]
                    + a.position[2] * b.position[2])
                    / (sa * sb)
            };
            let ratio = sa * sb / (radius * radius);
            let (mut previous, mut legendre) = (0.0, 1.0);
            let mut power = 1.0;
            let mut sum = 0.0;
            for l in 0..400_u32 {
                let degree = f64::from(l);
                let screening =
                    (degree + 1.0) * (epsilon - 1.0) / ((degree + 1.0) * epsilon + degree);
                let term = screening * power * legendre;
                sum += term;
                if power < 1e-18 {
                    break;
                }
                let next =
                    ((2.0 * degree + 1.0) * cosine * legendre - degree * previous) / (degree + 1.0);
                previous = legendre;
                legendre = next;
                power *= ratio;
            }
            energy += -0.5 * a.charge * b.charge * sum / radius;
        }
    }
    energy
}

/// A centred charge sees a uniform potential, which the row-sum identity
/// makes an exact eigenvector of the discretised double layer: IEF-PCM must
/// then give C-PCM's `(ε−1)/ε` on the same surface, to rounding, at any `ε`
/// and resolution — and both approach Born's closed form.
#[test]
fn a_centred_charge_gives_the_cpcm_energy_and_converges_to_born() {
    let (radius, charge) = (3.5, -1.0);
    let solute = [SoluteCharge {
        position: [0.0; 3],
        charge,
    }];
    for epsilon in [2.0, 78.39] {
        for frequency in [2, 4] {
            let ief = ief_energy(sphere_at_origin(radius, frequency), epsilon, &solute);
            let cpcm = cpcm_energy(sphere_at_origin(radius, frequency), epsilon, &solute);
            assert!(
                (ief / cpcm - 1.0).abs() < 1e-11,
                "ε {epsilon} ν {frequency}: IEF {ief} vs C-PCM {cpcm}"
            );
            let born = -(1.0 - 1.0 / epsilon) * charge * charge / (2.0 * radius);
            assert!((ief / born - 1.0).abs() < 1e-3, "{ief} vs Born {born}");
        }
    }
}

/// Off-centre charges at `ε = 2`, where the exact screening of the dipole
/// (0.4) differs from C-PCM's (0.5) by a quarter: IEF-PCM converges to
/// Kirkwood's series and C-PCM visibly does not.
#[test]
fn off_centre_charges_converge_to_kirkwoods_series_and_cpcm_does_not() {
    let radius = 3.5;
    let solutes: [Vec<SoluteCharge>; 3] = [
        vec![SoluteCharge {
            position: [0.4, -0.7, 1.1],
            charge: 1.0,
        }],
        vec![
            SoluteCharge {
                position: [0.0, 0.0, 0.9],
                charge: 0.8,
            },
            SoluteCharge {
                position: [0.0, 0.0, -0.9],
                charge: -0.8,
            },
        ],
        vec![
            SoluteCharge {
                position: [1.2, 0.3, 0.0],
                charge: 0.6,
            },
            SoluteCharge {
                position: [-0.5, 1.0, 0.4],
                charge: -1.1,
            },
            SoluteCharge {
                position: [0.1, -0.6, -1.3],
                charge: 0.3,
            },
        ],
    ];
    for (low, epsilon) in [(true, 2.0), (false, 78.39)] {
        for (index, solute) in solutes.iter().enumerate() {
            let exact = kirkwood_energy(radius, epsilon, solute);
            let mut errors = Vec::new();
            for frequency in [4, 8] {
                let ief = ief_energy(sphere_at_origin(radius, frequency), epsilon, solute);
                errors.push((ief / exact - 1.0).abs());
            }
            let cpcm = cpcm_energy(sphere_at_origin(radius, 8), epsilon, solute);
            let cpcm_error = (cpcm / exact - 1.0).abs();
            println!(
                "ε {epsilon} solute {index}: Kirkwood {exact:.8e}; IEF error ν=4 {:.3e} ν=8 {:.3e}; \
                 C-PCM error ν=8 {cpcm_error:.3e}",
                errors[0], errors[1]
            );
            assert!(errors[1] < errors[0], "{errors:?}");
            assert!(errors[0] < 2e-3 && errors[1] < 4e-4, "{errors:?}");
            if low && index > 0 {
                // A dipolar solute at ε = 2: C-PCM's error is the model's,
                // not the discretisation's.
                assert!(
                    cpcm_error > 10.0 * errors[1],
                    "C-PCM {cpcm_error}, IEF {}",
                    errors[1]
                );
            }
        }
    }
}

/// As `ε → ∞` both brackets of the IEF equation become the same matrix and
/// the equation becomes the conductor's: IEF-PCM and C-PCM agree on any
/// cavity, here two overlapping spheres with an off-centre solute.
#[test]
fn the_conductor_limit_is_cpcm_on_any_cavity() {
    let spheres = [
        Sphere {
            centre: [0.0; 3],
            radius: 2.6,
        },
        Sphere {
            centre: [0.4, 0.3, 2.7],
            radius: 2.1,
        },
    ];
    let cavity = || cavity::from_spheres(&Ctx::new(), &spheres, 3).unwrap();
    let solute = [
        SoluteCharge {
            position: [0.1, 0.2, 0.3],
            charge: 0.7,
        },
        SoluteCharge {
            position: [0.3, 0.1, 2.5],
            charge: -0.4,
        },
    ];
    let epsilon = 1e12;
    let ief = ief_energy(cavity(), epsilon, &solute);
    let cpcm = cpcm_energy(cavity(), epsilon, &solute);
    assert!((ief / cpcm - 1.0).abs() < 1e-9, "{ief} vs {cpcm}");
}

/// Gauss's law: a charge `Q` inside the cavity induces `−(ε−1)/ε Q` in all.
#[test]
fn the_surface_charge_obeys_gausss_law() {
    let solute = [
        SoluteCharge {
            position: [0.5, 0.2, 1.0],
            charge: 1.3,
        },
        SoluteCharge {
            position: [-0.3, 0.1, -0.8],
            charge: -0.4,
        },
    ];
    let ctx = Ctx::new();
    for epsilon in [2.0, 78.39] {
        let field = IefField::new(&ctx, sphere_at_origin(4.0, 6), epsilon).unwrap();
        let result = ief::classical(&ctx, &field, &solute).unwrap();
        let ideal = -(epsilon - 1.0) / epsilon * 0.9;
        let error = (result.surface_charge / ideal - 1.0).abs();
        println!("Gauss IEF ε {epsilon}: {error:.3e}");
        assert!(error < 1e-3, "{error}");
    }
}

#[test]
fn the_response_is_bitwise_identical_at_one_two_and_eight_threads() {
    let solute = [SoluteCharge {
        position: [0.3, -0.2, 0.9],
        charge: 1.0,
    }];
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let cavity = cavity::from_spheres(
                    &ctx,
                    &[
                        Sphere {
                            centre: [0.0; 3],
                            radius: 2.5,
                        },
                        Sphere {
                            centre: [0.0, 0.0, 2.4],
                            radius: 2.0,
                        },
                    ],
                    3,
                )
                .unwrap();
                let field = IefField::new(&ctx, cavity, 7.5).unwrap();
                let result = ief::classical(&ctx, &field, &solute).unwrap();
                let mut bits: Vec<u64> = result.charges.iter().map(|q| q.to_bits()).collect();
                bits.push(result.energy.to_bits());
                bits
            })
    };
    let reference = run(1);
    assert_eq!(reference, run(2));
    assert_eq!(reference, run(8));
}

#[test]
fn the_ceiling_memory_and_cancellation_are_refused_before_work() {
    // ν = 15 puts 2252 points on one sphere, above the ceiling.
    let big = sphere_at_origin(3.0, 15);
    assert!(big.len() > MAX_ELEMENTS);
    let error = IefField::new(&Ctx::new(), big, 78.39).unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("2048"));

    // ν = 8: 642 elements, 3.3 MB per matrix; four do not fit in 8 MB.
    let tight = Ctx::new().with_memory_limit(8 << 20);
    let error = IefField::new(&tight, sphere_at_origin(3.0, 8), 78.39).unwrap_err();
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(tight.memory().used(), 0);

    let roomy = Ctx::new().with_memory_limit(1 << 30);
    let field = IefField::new(&roomy, sphere_at_origin(3.0, 8), 78.39).unwrap();
    // One K × K matrix is kept for the life of the field.
    assert_eq!(roomy.memory().used(), 8 * 642 * 642);
    drop(field);
    assert_eq!(roomy.memory().used(), 0);

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error = IefField::new(&cancelled, sphere_at_origin(3.0, 2), 78.39).unwrap_err();
    assert_eq!(error.code(), "CANCELLED");
    let field = IefField::new(&Ctx::new(), sphere_at_origin(3.0, 2), 78.39).unwrap();
    let solute = [SoluteCharge {
        position: [0.0; 3],
        charge: 1.0,
    }];
    assert_eq!(
        ief::classical(&cancelled, &field, &solute)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        ief::classical(&Ctx::new(), &field, &[]).unwrap_err().code(),
        "INVALID_INPUT"
    );
}

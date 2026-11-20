//! The non-analytic term on zone-centre force constants given directly, as a
//! linear-response calculation produces them, against the closed form of a
//! diatomic crystal: with `Φ(q = 0) = k [[I, −I], [−I, I]]`, `ω_TO² = k/μ`
//! and, with charges `±Z` and dielectric tensor `ε∞`, the longitudinal mode
//! along `q̂` at `ω_LO² = ω_TO² + 4π |Zᵀq̂|² / (Ω μ q̂·ε∞·q̂)`.

#![allow(clippy::needless_range_loop, reason = "tests index small fixed tables")]

use qemicore_common::ctx::Ctx;
use qemicore_common::units::ELECTRON_MASSES_PER_U;
use qemicore_opt::phonons::non_analytic::{self, Dielectric, GammaForceConstants};

type Mat3 = [[f64; 3]; 3];

const SPRING: f64 = 0.12;
const MASSES: [f64; 2] = [26.98, 30.97];
const A: f64 = 10.3;
const CHARGE: Mat3 = [[2.1, 0.3, 0.0], [0.1, 1.9, 0.2], [0.0, 0.4, 2.0]];
const EPSILON: Mat3 = [[7.0, 0.2, 0.1], [0.2, 6.5, 0.0], [0.1, 0.0, 8.0]];

fn lattice() -> Mat3 {
    let h = 0.5 * A;
    [[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]
}

fn constants() -> GammaForceConstants {
    let mut matrix = vec![0.0; 36];
    for a in 0..3 {
        for (i, j, sign) in [(0, 0, 1.0), (1, 1, 1.0), (0, 1, -1.0), (1, 0, -1.0)] {
            matrix[(3 * i + a) * 6 + 3 * j + a] = sign * SPRING;
        }
    }
    GammaForceConstants {
        lattice: lattice(),
        masses: MASSES.to_vec(),
        matrix,
    }
}

fn dielectric() -> Dielectric {
    Dielectric {
        born_charges: vec![CHARGE, CHARGE.map(|row| row.map(|z| -z))],
        epsilon_infinity: EPSILON,
    }
}

#[test]
fn the_longitudinal_mode_on_given_zone_centre_constants_has_its_closed_form() {
    let ctx = Ctx::new();
    let mu = MASSES[0] * MASSES[1] / (MASSES[0] + MASSES[1]) * ELECTRON_MASSES_PER_U;
    let l = lattice();
    let volume = (l[0][0] * (l[1][1] * l[2][2] - l[1][2] * l[2][1])
        - l[0][1] * (l[1][0] * l[2][2] - l[1][2] * l[2][0])
        + l[0][2] * (l[1][0] * l[2][1] - l[1][1] * l[2][0]))
        .abs();
    for direction in [[1.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.3, -0.7, 0.2]] {
        let result = non_analytic::run_gamma(
            &ctx,
            &constants(),
            &dielectric(),
            direction,
            &non_analytic::Settings::default(),
        )
        .unwrap();
        let norm = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
        let q = direction.map(|x| x / norm);
        let projected = [0, 1, 2].map(|a| (0..3).map(|g| q[g] * CHARGE[g][a]).sum::<f64>());
        let screening: f64 = (0..3)
            .map(|a| (0..3).map(|b| q[a] * EPSILON[a][b] * q[b]).sum::<f64>())
            .sum();
        let transverse = SPRING / mu;
        let longitudinal = transverse
            + 4.0 * std::f64::consts::PI * projected.iter().map(|z| z * z).sum::<f64>()
                / (volume * mu * screening);
        let values = &result.modes.eigenvalues;
        for v in &values[..3] {
            assert!(v.abs() <= 1e-10 * longitudinal, "acoustic {v:e}");
        }
        for v in &values[3..5] {
            assert!((v - transverse).abs() <= 1e-10 * longitudinal);
        }
        assert!((values[5] - longitudinal).abs() <= 1e-10 * longitudinal);
        for v in &result.analytic.eigenvalues[3..] {
            assert!((v - transverse).abs() <= 1e-10 * longitudinal);
        }
        assert!(longitudinal > 1.05 * transverse);
        assert!(
            result
                .omitted
                .iter()
                .any(|o| o.contains("away from the zone centre"))
        );
    }
}

#[test]
fn malformed_zone_centre_constants_are_refused() {
    let ctx = Ctx::new();
    let settings = non_analytic::Settings::default();
    let mut short = constants();
    short.matrix.pop();
    let mut asymmetric = constants();
    asymmetric.matrix[1] += 0.01;
    let mut massless = constants();
    massless.masses[1] = 0.0;
    let mut flat = constants();
    flat.lattice[2] = flat.lattice[1];
    for (gamma, field) in [
        (&short, "phonons.force_constants"),
        (&asymmetric, "phonons.force_constants"),
        (&massless, "phonons.masses"),
        (&flat, "phonons.lattice"),
    ] {
        let error = non_analytic::run_gamma(&ctx, gamma, &dielectric(), [1.0, 0.0, 0.0], &settings)
            .unwrap_err();
        assert!(format!("{error:?}").contains(field), "{error:?}");
    }
}

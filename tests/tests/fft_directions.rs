//! Native plane-wave directional samples through the public scalar FFT.
use qemicore_common::{
    ctx::Ctx,
    units::{Energy, Length},
};
use qemicore_pbc::{
    Lattice,
    plane_wave::{PlaneWaveDirection, PlaneWaves},
};
use qemicore_tensor::{
    basis::{self, BasisValues, Position},
    complex::Complex as C,
    dual::{Dual, HyperDual},
    fft::Direction,
    scalar::Scalar,
};

fn cell() -> Lattice {
    Lattice::new([[5., 0.4, 0.], [0.2, 4.5, 0.1], [0., 0.3, 6.]].map(|a| a.map(Length::bohr)))
        .unwrap()
}
fn coefficients(waves: &PlaneWaves<'_>) -> Vec<C> {
    waves
        .modes()
        .iter()
        .map(|&m| match m {
            [0, 0, 0] => C::real(0.7),
            [1, 0, 0] => C::new(0.2, 0.3),
            [0, -1, 0] => C::new(-0.1, 0.4),
            _ => C::ZERO,
        })
        .collect()
}
fn points(cell: Lattice, waves: &PlaneWaves<'_>) -> Vec<[Length; 3]> {
    let grid = waves.grid();
    (0..grid.point_count())
        .map(|j| {
            cell.cartesian(grid.fractional(j).unwrap())
                .unwrap()
                .coordinates()
        })
        .collect()
}
fn field(table: &BasisValues<C>, coefficients: &[C]) -> Vec<C> {
    (0..table.points)
        .map(|j| {
            table
                .row(j)
                .iter()
                .zip(coefficients)
                .fold(C::ZERO, |s, (&p, &c)| s + p * c)
        })
        .collect()
}
fn reciprocal(cell: Lattice, mode: [i64; 3]) -> [f64; 3] {
    let b = cell.reciprocal_vectors();
    std::array::from_fn(|i| (0..3).fold(0., |s, j| s + mode[j] as f64 * b[j][i]))
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).fold(0., |s, (a, b)| s + a * b)
}

fn displaced_field<'a>(
    ctx: &'a Ctx,
    waves: &PlaneWaves<'_>,
    coefficients: &[C],
    points: &[[Length; 3]],
    velocity: &[[Length; 3]],
    dilation: f64,
    t: f64,
) -> (qemicore_tensor::fft::Output<'a>, f64) {
    let displaced_cell = Lattice::new(
        cell()
            .vectors_bohr()
            .map(|a| a.map(|x| Length::bohr(x * (1. + dilation * t)))),
    )
    .unwrap();
    let shifted = PlaneWaves::from_cutoff(ctx, displaced_cell, Energy::hartree(1.3)).unwrap();
    assert_eq!(shifted.modes(), waves.modes());
    assert_eq!(shifted.grid().dimensions(), waves.grid().dimensions());
    let moved: Vec<_> = points
        .iter()
        .zip(velocity)
        .map(|(p, v)| std::array::from_fn(|i| Length::bohr(p[i].as_bohr() + t * v[i].as_bohr())))
        .collect();
    let sampled = field(
        &basis::evaluate(ctx, &shifted, &moved, false).unwrap(),
        coefficients,
    );
    let plain: Vec<_> = sampled.iter().map(|z| [z.re, z.im]).collect();
    let plan = waves.grid().fft_plan().unwrap();
    let result = plan.transform(ctx, &plain, Direction::Forward).unwrap();
    let count = plan.point_count() as f64;
    let energy = result.values().iter().enumerate().fold(0., |s, (j, z)| {
        s + (z[0] * z[0] + z[1] * z[1]) * shifted.grid().kinetic_energy(j).unwrap().as_hartree()
    }) * shifted.volume_bohr3()
        / (count * count);
    (result, energy)
}

fn first_field(values: &[C], tangent: &[C]) -> Vec<[Dual; 2]> {
    values
        .iter()
        .zip(tangent)
        .map(|(v, d)| {
            [
                Dual {
                    value: v.re,
                    derivative: d.re,
                },
                Dual {
                    value: v.im,
                    derivative: d.im,
                },
            ]
        })
        .collect()
}

fn nested_field(values: &[C], du: &[C], dv: &[C], mixed: &[C]) -> Vec<[HyperDual; 2]> {
    (0..values.len())
        .map(|j| {
            let make = |value, first, second, mixed| Dual {
                value: Dual {
                    value,
                    derivative: first,
                },
                derivative: Dual {
                    value: second,
                    derivative: mixed,
                },
            };
            [
                make(values[j].re, du[j].re, dv[j].re, mixed[j].re),
                make(values[j].im, du[j].im, dv[j].im, mixed[j].im),
            ]
        })
        .collect()
}

#[test]
fn translated_and_dilated_native_samples_match_displaced_spectra_and_kinetic_energy() {
    let ctx = Ctx::new();
    let cell = cell();
    let waves = PlaneWaves::from_cutoff(&ctx, cell, Energy::hartree(1.3)).unwrap();
    let grid = waves.grid();
    let plan = grid.fft_plan().unwrap();
    let points = points(cell, &waves);
    let coefficients = coefficients(&waves);
    let reference = basis::evaluate(&ctx, &waves, &points, false).unwrap();
    let values = field(&reference, &coefficients);
    let translation = [0.11, -0.07, 0.04];
    let rate = 0.17;
    for dilate in [false, true] {
        let cell_rate = if dilate {
            cell.vectors_bohr()
                .map(|a| a.map(|x| Length::bohr(rate * x)))
        } else {
            [[Length::bohr(0.); 3]; 3]
        };
        let velocity: Vec<_> = points
            .iter()
            .map(|p| {
                if dilate {
                    p.map(|x| Length::bohr(rate * x.as_bohr()))
                } else {
                    translation.map(Length::bohr)
                }
            })
            .collect();
        let direction = PlaneWaveDirection::new(&ctx, &waves, cell_rate).unwrap();
        let tangent = field(
            &basis::evaluate_direction(&ctx, &direction, &points, &velocity, false).unwrap(),
            &coefficients,
        );
        let input = first_field(&values, &tangent);
        let transformed = plan
            .transform_scalar(&ctx, &input, Direction::Forward)
            .unwrap();
        let mut kinetic = Dual::ZERO;
        for (j, z) in transformed.values().iter().enumerate() {
            let energy = grid.kinetic_energy(j).unwrap().as_hartree();
            kinetic += (z[0] * z[0] + z[1] * z[1])
                * Dual {
                    value: energy,
                    derivative: if dilate { -2. * rate * energy } else { 0. },
                };
        }
        let volume = waves.volume_bohr3();
        let count = plan.point_count() as f64;
        kinetic *= Dual {
            value: volume / (count * count),
            derivative: if dilate {
                3. * rate * volume / (count * count)
            } else {
                0.
            },
        };
        let expected = coefficients
            .iter()
            .zip(waves.modes())
            .fold(0., |s, (c, &m)| {
                let g = reciprocal(cell, m);
                s + c.norm_sqr() * 0.5 * dot(g, g)
            });
        assert!((kinetic.value - expected).abs() < 2e-13);
        assert!(
            (kinetic.derivative - if dilate { -2. * rate * expected } else { 0. }).abs() < 2e-13
        );
        for step in [1e-4, 5e-5] {
            let displaced = |t: f64| {
                displaced_field(
                    &ctx,
                    &waves,
                    &coefficients,
                    &points,
                    &velocity,
                    if dilate { rate } else { 0. },
                    t,
                )
            };
            let (plus, ep) = displaced(step);
            let (minus, em) = displaced(-step);
            for ((p, m), a) in plus
                .values()
                .iter()
                .zip(minus.values())
                .zip(transformed.values())
            {
                for i in 0..2 {
                    assert!(((p[i] - m[i]) / (2. * step) - a[i].derivative).abs() < 2e-8);
                }
            }
            assert!(((ep - em) / (2. * step) - kinetic.derivative).abs() < 2e-9);
        }
    }
}

#[test]
fn two_native_point_directions_and_mixed_phase_feed_the_same_public_fft() {
    let ctx = Ctx::new();
    let cell = cell();
    let waves = PlaneWaves::from_cutoff(&ctx, cell, Energy::hartree(1.3)).unwrap();
    let grid = waves.grid();
    let plan = grid.fft_plan().unwrap();
    let points = points(cell, &waves);
    let coefficients = coefficients(&waves);
    let reference = basis::evaluate(&ctx, &waves, &points, false).unwrap();
    let values = field(&reference, &coefficients);
    let u = [0.2, -0.1, 0.07];
    let v = [-0.03, 0.09, 0.11];
    let fixed_cell = PlaneWaveDirection::new(&ctx, &waves, [[Length::bohr(0.); 3]; 3]).unwrap();
    let du = field(
        &basis::evaluate_direction(
            &ctx,
            &fixed_cell,
            &points,
            &vec![u.map(Length::bohr); points.len()],
            false,
        )
        .unwrap(),
        &coefficients,
    );
    let dv = field(
        &basis::evaluate_direction(
            &ctx,
            &fixed_cell,
            &points,
            &vec![v.map(Length::bohr); points.len()],
            false,
        )
        .unwrap(),
        &coefficients,
    );
    let mixed: Vec<_> = (0..points.len())
        .map(|j| {
            reference
                .row(j)
                .iter()
                .zip(&coefficients)
                .zip(waves.modes())
                .fold(C::ZERO, |s, ((&p, &c), &m)| {
                    let g = reciprocal(cell, m);
                    s + (p * c).scale(-dot(g, u) * dot(g, v))
                })
        })
        .collect();
    let input = nested_field(&values, &du, &dv, &mixed);
    let actual = plan
        .transform_scalar(&ctx, &input, Direction::Forward)
        .unwrap();
    let norm = plan.point_count() as f64 / waves.volume_bohr3().sqrt();
    for (j, z) in actual.values().iter().enumerate() {
        let mode = grid.frequency(j).unwrap();
        let g = reciprocal(cell, mode);
        let coefficient = waves
            .modes()
            .iter()
            .position(|&m| m == mode)
            .map_or(C::ZERO, |i| coefficients[i]);
        let value = coefficient.scale(norm);
        let a = C::I * value.scale(dot(g, u));
        let b = C::I * value.scale(dot(g, v));
        let ab = value.scale(-dot(g, u) * dot(g, v));
        for (actual, expected) in [
            [z[0].value.value, z[1].value.value],
            [z[0].value.derivative, z[1].value.derivative],
            [z[0].derivative.value, z[1].derivative.value],
            [z[0].derivative.derivative, z[1].derivative.derivative],
        ]
        .into_iter()
        .zip([
            [value.re, value.im],
            [a.re, a.im],
            [b.re, b.im],
            [ab.re, ab.im],
        ]) {
            assert!((actual[0] - expected[0]).abs() < 3e-12);
            assert!((actual[1] - expected[1]).abs() < 3e-12);
        }
    }
    let mut energy = HyperDual::ZERO;
    for (j, z) in actual.values().iter().enumerate() {
        energy += (z[0] * z[0] + z[1] * z[1])
            * Dual::constant(Dual::constant(grid.kinetic_energy(j).unwrap().as_hartree()));
    }
    assert!(energy.value.derivative.abs() < 2e-11);
    assert!(energy.derivative.value.abs() < 2e-11);
    assert!(energy.derivative.derivative.abs() < 2e-11);
}

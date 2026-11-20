//! Tests of the shared formulas' directional potential derivatives. These do
//! not claim an AO XC kernel or coupled-perturbed Kohn–Sham implementation.

use super::*;
use qemicore_tensor::dual::Dual as Directional;

#[derive(Clone, Copy, Debug)]
enum Component {
    B88Gradient,
    Lyp,
}

impl Component {
    fn evaluate(self, density: &Density) -> Value {
        match self {
            Self::B88Gradient => B88Gradient.evaluate(density),
            Self::Lyp => Lyp.evaluate(density),
        }
    }

    fn nested(self, density: &Density, direction: [f64; 5]) -> Dual<Directional> {
        let values = density_values(density);
        let values = std::array::from_fn(|i| Directional {
            value: values[i],
            derivative: direction[i],
        });
        match self {
            Self::B88Gradient => {
                let [ra, rb, saa, _, sbb] = seed_values(values);
                b88_correction(ra, saa, density.rho_alpha)
                    + b88_correction(rb, sbb, density.rho_beta)
            }
            Self::Lyp => lyp_energy(values, density.total()),
        }
    }
}

fn from_values(x: [f64; 5]) -> Density {
    Density {
        rho_alpha: x[0],
        rho_beta: x[1],
        sigma_aa: x[2],
        sigma_ab: x[3],
        sigma_bb: x[4],
    }
}

fn partials(value: Value) -> [f64; 5] {
    [
        value.v_rho_alpha,
        value.v_rho_beta,
        value.v_sigma_aa,
        value.v_sigma_ab,
        value.v_sigma_bb,
    ]
}

fn interior_points() -> impl Iterator<Item = Density> {
    [0.01_f64, 0.3, 2.0, 40.0].into_iter().flat_map(|total| {
        [0.0_f64, 0.4, 0.9].into_iter().flat_map(move |zeta| {
            [0.01_f64, 1.0, 50.0].into_iter().map(move |gradient| {
                let ra = 0.5 * total * (1.0 + zeta);
                let rb = 0.5 * total * (1.0 - zeta);
                Density {
                    rho_alpha: ra,
                    rho_beta: rb,
                    sigma_aa: gradient * ra * ra,
                    sigma_ab: -0.3 * gradient * ra * rb,
                    sigma_bb: gradient * rb * rb,
                }
            })
        })
    })
}

#[test]
fn nested_functionals_keep_energy_and_potential_bits() {
    let mut densities: Vec<_> = interior_points().collect();
    densities.extend([
        Density::default(),
        Density::restricted(1e-13, 1e-26),
        Density::restricted(1e-11, 1e-22),
        Density::restricted(0.6, 0.0),
        from_values([0.6, 0.0, 0.2, 0.0, 0.0]),
        from_values([-1e-15, 0.6, 0.0, 0.0, 0.2]),
    ]);
    for component in [Component::B88Gradient, Component::Lyp] {
        for density in &densities {
            let plain = component.evaluate(density);
            for direction in [[0.0; 5], [0.2, -0.3, 0.7, -0.9, 0.4], [1.0; 5]] {
                let nested = component.nested(density, direction);
                assert_eq!(
                    plain.e.to_bits(),
                    nested.value.value.to_bits(),
                    "{component:?}: {density:?}"
                );
                for (p, n) in partials(plain).into_iter().zip(nested.partials) {
                    assert_eq!(p.to_bits(), n.value.to_bits(), "{component:?}: {density:?}");
                }
            }
        }
    }
}

#[test]
fn all_five_potential_derivatives_match_finite_differences() {
    // Gates fixed before evaluating this implementation. The five-point
    // differences are test oracles only, never used by production evaluation.
    for component in [Component::B88Gradient, Component::Lyp] {
        for density in interior_points() {
            let values = density_values(&density);
            let mut hessian = [[0.0; 5]; 5];
            for j in 0..5 {
                let mut direction = [0.0; 5];
                direction[j] = 1.0;
                let nested = component.nested(&density, direction);
                let step = 2e-5 * values[j].abs();
                let displaced = [-2.0, -1.0, 1.0, 2.0].map(|factor| {
                    let mut x = values;
                    x[j] += factor * step;
                    partials(component.evaluate(&from_values(x)))
                });
                for i in 0..5 {
                    let numeric = (8.0 * (displaced[2][i] - displaced[1][i])
                        - (displaced[3][i] - displaced[0][i]))
                        / (12.0 * step);
                    let analytic = nested.partials[i].derivative;
                    hessian[i][j] = analytic;
                    assert!(
                        (analytic - numeric).abs()
                            <= 2e-9 + 2e-6 * analytic.abs().max(numeric.abs()),
                        "{component:?}, ({i},{j}) at {density:?}: analytic {analytic:e}, numeric {numeric:e}"
                    );
                }
            }
            for (i, row) in hessian.iter().enumerate() {
                for (j, transposed_row) in hessian.iter().enumerate() {
                    let a = row[j];
                    let b = transposed_row[i];
                    assert!(
                        (a - b).abs() <= 2e-12 * a.abs().max(b.abs()).max(1.0),
                        "{component:?} Hessian asymmetry ({i},{j}) at {density:?}: {a:e}, {b:e}"
                    );
                }
            }
        }
    }
}

#[test]
fn directional_action_is_linear_and_spin_covariant() {
    let swap = |x: [f64; 5]| [x[1], x[0], x[4], x[3], x[2]];
    for component in [Component::B88Gradient, Component::Lyp] {
        for density in interior_points() {
            let values = density_values(&density);
            let a = std::array::from_fn(|i| values[i] * [0.2, -0.3, 0.7, -0.9, 0.4][i]);
            let b = std::array::from_fn(|i| values[i] * [-0.6, 0.5, -0.4, 0.8, 0.3][i]);
            let combined = std::array::from_fn(|i| 0.3 * a[i] - 0.7 * b[i]);
            let da = component.nested(&density, a);
            let db = component.nested(&density, b);
            let result = component.nested(&density, combined);
            let swapped = component.nested(&from_values(swap(values)), swap(combined));
            let exchanged = swap(swapped.partials.map(|p| p.derivative));
            for (i, exchanged_value) in exchanged.into_iter().enumerate() {
                let expected = 0.3 * da.partials[i].derivative - 0.7 * db.partials[i].derivative;
                let got = result.partials[i].derivative;
                assert!((got - expected).abs() < 2e-12 * got.abs().max(expected.abs()).max(1.0));
                assert!(
                    (got - exchanged_value).abs()
                        < 2e-12 * got.abs().max(exchanged_value.abs()).max(1.0)
                );
            }
        }
    }
}

#[test]
fn exact_component_sparsity_and_empty_spin_direction() {
    for density in interior_points() {
        for j in 0..5 {
            let mut direction = [0.0; 5];
            direction[j] = 1.0;
            let b88 = Component::B88Gradient.nested(&density, direction);
            let lyp = Component::Lyp.nested(&density, direction);
            for i in 0..5 {
                let same_spin = ([0, 2].contains(&i) && [0, 2].contains(&j))
                    || ([1, 4].contains(&i) && [1, 4].contains(&j));
                if !same_spin {
                    assert_eq!(b88.partials[i].derivative.abs().to_bits(), 0);
                }
                if i >= 2 && j >= 2 {
                    // LYP is affine in the three gradient invariants.
                    assert_eq!(lyp.partials[i].derivative.abs().to_bits(), 0);
                }
            }
        }
    }
    for component in [Component::B88Gradient, Component::Lyp] {
        let result = component.nested(
            &from_values([0.6, 0.0, 0.2, 0.0, 0.0]),
            [0.3, 0.0, -0.1, 0.0, 0.0],
        );
        assert!(result.value.derivative.is_finite());
        assert!(result.partials.iter().all(|p| p.derivative.is_finite()));
    }
}

#[test]
fn nested_point_actions_have_identical_bits_across_thread_counts() {
    use rayon::prelude::*;

    let densities: Vec<_> = interior_points().collect();
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("local pool")
            .install(|| {
                densities
                    .par_iter()
                    .map(|density| {
                        [Component::B88Gradient, Component::Lyp].map(|component| {
                            let result = component.nested(density, [0.2, -0.3, 0.7, -0.9, 0.4]);
                            let mut bits = [0; 12];
                            bits[0] = result.value.value.to_bits();
                            bits[1] = result.value.derivative.to_bits();
                            for (slot, partial) in
                                bits[2..].chunks_exact_mut(2).zip(result.partials)
                            {
                                slot[0] = partial.value.to_bits();
                                slot[1] = partial.derivative.to_bits();
                            }
                            bits
                        })
                    })
                    .collect::<Vec<_>>()
            })
    };
    let serial = run(1);
    for threads in [2, 8] {
        assert_eq!(serial, run(threads));
    }
}

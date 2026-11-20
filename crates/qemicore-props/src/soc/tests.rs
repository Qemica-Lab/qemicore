//! The closed-form TDA elements against brute-force determinant algebra, and
//! the structure every spin–orbit matrix must have.

use std::collections::BTreeMap;

use super::determinant::ladder;
use super::*;

const O: usize = 2;
const V: usize = 3;
const N: usize = O + V;

fn antisymmetric(k: usize) -> Matrix<f64> {
    let mut m = Matrix::zeros(N, N);
    for p in 0..N {
        for q in 0..N {
            let f = |a: usize, b: usize| (1.0 + k as f64 + 0.7 * a as f64 + 1.3 * b as f64).sin();
            m.set(p, q, f(p, q) - f(q, p));
        }
    }
    m
}

fn symmetric(k: usize) -> Matrix<f64> {
    let mut m = Matrix::zeros(N, N);
    for p in 0..N {
        for q in 0..N {
            let f = |a: usize, b: usize| (0.5 * k as f64 + 0.3 * a as f64 + 0.9 * b as f64).cos();
            m.set(p, q, f(p, q) + f(q, p));
        }
    }
    m
}

/// `count` orthonormal amplitude vectors, Gram–Schmidt on fixed formulas.
fn amplitudes(count: usize, seed: f64) -> Vec<Vec<f64>> {
    let mut out: Vec<Vec<f64>> = Vec::new();
    for n in 0..count {
        let mut x: Vec<f64> = (0..O * V)
            .map(|i| (seed + 1.7 * n as f64 + 0.61 * i as f64 * (n + 1) as f64).sin())
            .collect();
        for prev in &out {
            let d: f64 = prev.iter().zip(&x).map(|(a, b)| a * b).sum();
            for (xi, pi) in x.iter_mut().zip(prev) {
                *xi -= d * pi;
            }
        }
        let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        out.push(x.into_iter().map(|v| v / norm).collect());
    }
    out
}

/// `Σ X_ia (a†_{aα} a_{iα} ± a†_{aβ} a_{iβ}) |0⟩ / √2` as occupation strings.
fn cis(x: &[f64], sign: f64) -> (Vec<u64>, Vec<f64>) {
    let reference: u64 = (1 << (2 * O)) - 1;
    let mut map = BTreeMap::new();
    for i in 0..O {
        for a in 0..V {
            for (spin, weight) in [(0, 1.0), (1, sign)] {
                let (after, s1) = ladder(reference, 2 * i + spin, false).unwrap();
                let (state, s2) = ladder(after, 2 * (O + a) + spin, true).unwrap();
                *map.entry(state).or_insert(0.0) +=
                    s1 * s2 * weight * x[i * V + a] * std::f64::consts::FRAC_1_SQRT_2;
            }
        }
    }
    map.into_iter().unzip()
}

struct Model {
    spatial: [Matrix<f64>; 3],
    position: [Matrix<f64>; 3],
    singlets: Vec<Vec<f64>>,
    triplets: Vec<Vec<f64>>,
}

fn model() -> Model {
    Model {
        spatial: std::array::from_fn(antisymmetric),
        position: std::array::from_fn(symmetric),
        singlets: amplitudes(2, 0.4),
        triplets: amplitudes(2, 2.9),
    }
}

const SINGLET_ENERGIES: [f64; 2] = [0.50, 0.62];
const TRIPLET_ENERGIES: [f64; 2] = [0.31, 0.44];

fn operator(m: &Model) -> Operator<'_> {
    Operator {
        spatial: [&m.spatial[0], &m.spatial[1], &m.spatial[2]],
        position: [&m.position[0], &m.position[1], &m.position[2]],
    }
}

fn tda_coupling(m: &Model) -> Coupling {
    let input = Input {
        operator: operator(m),
        states: States::Tda(Tda {
            occupied: O,
            virtuals: V,
            singlets: m
                .singlets
                .iter()
                .zip(SINGLET_ENERGIES)
                .map(|(x, energy)| Excitation {
                    energy,
                    amplitudes: x,
                })
                .collect(),
            triplets: m
                .triplets
                .iter()
                .zip(TRIPLET_ENERGIES)
                .map(|(x, energy)| Excitation {
                    energy,
                    amplitudes: x,
                })
                .collect(),
        }),
    };
    run(&Ctx::new(), &input, Settings::default()).unwrap()
}

fn determinant_coupling(m: &Model) -> Coupling {
    let ground = (vec![(1_u64 << (2 * O)) - 1], vec![1.0]);
    let mut owned = vec![(0.0, ground)];
    for (x, e) in m.singlets.iter().zip(SINGLET_ENERGIES) {
        owned.push((e, cis(x, 1.0)));
    }
    for (x, e) in m.triplets.iter().zip(TRIPLET_ENERGIES) {
        owned.push((e, cis(x, -1.0)));
    }
    let states = owned
        .iter()
        .map(|(energy, (d, c))| Configuration {
            energy: *energy,
            determinants: d,
            coefficients: c,
        })
        .collect();
    let input = Input {
        operator: operator(m),
        states: States::Determinants {
            orbitals: N,
            states,
        },
    };
    run(&Ctx::new(), &input, Settings::default()).unwrap()
}

fn by_label(c: &Coupling) -> BTreeMap<(String, String), &PairCoupling> {
    c.pairs
        .iter()
        .map(|p| {
            let (a, b) = (c.levels[p.bra].label.clone(), c.levels[p.ket].label.clone());
            ((a.clone().min(b.clone()), a.max(b)), p)
        })
        .collect()
}

#[test]
fn closed_form_tda_elements_equal_brute_force_determinant_algebra() {
    let m = model();
    let (tda, det) = (tda_coupling(&m), determinant_coupling(&m));
    let (a, b) = (by_label(&tda), by_label(&det));
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), 3 * 2 + 1, "every S-T and T-T pair is listed");
    for (key, pa) in &a {
        let pb = b[key];
        // The two list the pair in possibly opposite orders.
        let flipped = tda.levels[pa.bra].label != det.levels[pb.bra].label;
        let mut worst = 0.0_f64;
        for ea in &pa.elements {
            let (bm, km) = if flipped {
                (ea.ket_twice_m, ea.bra_twice_m)
            } else {
                (ea.bra_twice_m, ea.ket_twice_m)
            };
            let eb = pb
                .elements
                .iter()
                .find(|e| e.bra_twice_m == bm && e.ket_twice_m == km)
                .unwrap();
            let expected = if flipped { eb.value.conj() } else { eb.value };
            worst = worst.max((ea.value - expected).abs());
        }
        assert!(
            worst < 1e-12 * pa.root_sum_square.max(1.0),
            "{key:?}: {worst:e}"
        );
        assert!((pa.root_sum_square - pb.root_sum_square).abs() < 1e-10);
        assert!(
            pa.root_sum_square > 1e-2,
            "{key:?} couples: {}",
            pa.root_sum_square
        );
    }
    // Energies one by one. Rates per manifold: the sublevels of a triplet lie
    // within ~1e-9 Eh of each other here, so rounding rotates them among
    // themselves, and only the manifold's total is well conditioned.
    let total = |c: &Coupling, label: &str| -> f64 {
        c.mixed
            .iter()
            .filter(|x| c.levels[x.dominant].label == label)
            .map(|x| x.emission_rate)
            .sum()
    };
    for (x, y) in tda.mixed.iter().zip(&det.mixed) {
        assert!((x.energy - y.energy).abs() < 1e-14);
    }
    for label in ["S1", "S2", "T1", "T2"] {
        let (x, y) = (total(&tda, label), total(&det, label));
        assert!(x > 0.0 && (x - y).abs() <= 1e-9 * x, "{label}: {x} vs {y}");
    }
}

#[test]
fn the_matrix_is_hermitian_and_follows_wigner_eckart() {
    let m = model();
    for c in [tda_coupling(&m), determinant_coupling(&m)] {
        assert!(c.hermiticity_error < 1e-14, "{}", c.hermiticity_error);
        for p in &c.pairs {
            assert!(
                p.wigner_eckart_residual < 1e-10 * p.root_sum_square.max(1.0),
                "{} {}: {}",
                c.levels[p.bra].label,
                c.levels[p.ket].label,
                p.wigner_eckart_residual
            );
        }
    }
}

#[test]
fn ms_components_have_the_condon_shortley_structure() {
    let c = tda_coupling(&model());
    let get = |p: &PairCoupling, mb: i64, mk: i64| {
        p.elements
            .iter()
            .find(|e| e.bra_twice_m == mb && e.ket_twice_m == mk)
            .unwrap()
            .value
    };
    for p in &c.pairs {
        let (lb, lk) = (&c.levels[p.bra], &c.levels[p.ket]);
        let scale = p.root_sum_square;
        match (lb.multiplicity, lk.multiplicity) {
            (1, 3) => {
                // ⟨S|H|T,−1⟩ = conj⟨S|H|T,+1⟩ and ⟨S|H|T,0⟩ is imaginary.
                let (plus, zero, minus) = (get(p, 0, 2), get(p, 0, 0), get(p, 0, -2));
                assert!((minus - plus.conj()).abs() < 1e-12 * scale);
                assert!(zero.re.abs() < 1e-12 * scale);
            }
            (3, 3) => {
                assert!(get(p, 0, 0).abs() < 1e-12 * scale);
                assert!((get(p, 2, 2) + get(p, -2, -2)).abs() < 1e-12 * scale);
                assert!((get(p, 2, 0) - get(p, 0, -2)).abs() < 1e-12 * scale);
            }
            _ => panic!("unexpected pair"),
        }
    }
}

#[test]
fn without_spin_orbit_singlets_keep_their_tda_intensity_and_triplets_are_dark() {
    let mut m = model();
    for z in &mut m.spatial {
        *z = Matrix::zeros(N, N);
    }
    let c = tda_coupling(&m);
    for mixed in &c.mixed[1..] {
        let level = &c.levels[mixed.dominant];
        assert!((mixed.weights[mixed.dominant] - 1.0).abs() < 1e-14);
        if level.multiplicity == 3 {
            assert_eq!(mixed.emission_rate.to_bits(), 0.0_f64.to_bits());
            continue;
        }
        // μ_k = −√2 Σ_ia ⟨a|r_k|i⟩ X_ia
        let n: usize = level.label[1..].parse::<usize>().unwrap() - 1;
        let x = &m.singlets[n];
        let mut mu2 = 0.0;
        for k in 0..3 {
            let mut d = 0.0;
            for i in 0..O {
                for a in 0..V {
                    d += m.position[k].get(O + a, i) * x[i * V + a];
                }
            }
            mu2 += 2.0 * d * d;
        }
        let f = 2.0 / 3.0 * level.energy * mu2;
        assert!((mixed.oscillator_strength - f).abs() < 1e-12 * f.max(1.0));
        let a_au = 4.0 * level.energy.powi(3) * mu2 / (3.0 * SPEED_OF_LIGHT_AU.powi(3));
        let rate = a_au / (FS_PER_ATOMIC_TIME * 1e-15);
        assert!((mixed.emission_rate - rate).abs() < 1e-10 * rate);
    }
    let phos = c.phosphorescence.unwrap();
    assert_eq!(phos.thermal_rate.to_bits(), 0.0_f64.to_bits());
    assert!(phos.radiative_lifetime.is_infinite());
}

#[test]
fn triplet_sublevels_borrow_intensity_and_average_thermally() {
    let c = tda_coupling(&model());
    let phos = c.phosphorescence.as_ref().unwrap();
    assert_eq!(c.levels[phos.triplet].label, "T1");
    let rates: Vec<f64> = phos.sublevels.iter().map(|s| s.rate).collect();
    assert!(rates.iter().all(|&r| r > 0.0), "{rates:?}");
    let (lo, hi) = rates
        .iter()
        .fold((f64::INFINITY, 0.0_f64), |(a, b), &r| (a.min(r), b.max(r)));
    assert!(phos.thermal_rate >= lo && phos.thermal_rate <= hi);
    for s in &phos.sublevels {
        assert!(s.weight > 0.5);
    }
    assert_eq!(phos.sublevels[0].splitting.to_bits(), 0.0_f64.to_bits());
    // At zero kelvin only the lowest sublevel emits.
    let m = model();
    let input = Input {
        operator: operator(&m),
        states: States::Tda(Tda {
            occupied: O,
            virtuals: V,
            singlets: vec![Excitation {
                energy: SINGLET_ENERGIES[0],
                amplitudes: &m.singlets[0],
            }],
            triplets: vec![Excitation {
                energy: TRIPLET_ENERGIES[0],
                amplitudes: &m.triplets[0],
            }],
        }),
    };
    let cold = run(&Ctx::new(), &input, Settings { temperature: 0.0 }).unwrap();
    let phos = cold.phosphorescence.unwrap();
    assert_eq!(
        phos.thermal_rate.to_bits(),
        phos.sublevels[0].rate.to_bits()
    );
}

#[test]
fn malformed_inputs_are_refused() {
    let m = model();
    let ctx = Ctx::new();
    let mut bad = m.spatial[0].clone();
    bad.set(0, 1, bad.get(0, 1) + 1e-3);
    let x = m.singlets[0].clone();
    let unnormalised: Vec<f64> = x.iter().map(|v| 1.01 * v).collect();
    let case = |spatial: &Matrix<f64>, amplitudes: &[f64]| {
        let input = Input {
            operator: Operator {
                spatial: [spatial, &m.spatial[1], &m.spatial[2]],
                position: [&m.position[0], &m.position[1], &m.position[2]],
            },
            states: States::Tda(Tda {
                occupied: O,
                virtuals: V,
                singlets: vec![Excitation {
                    energy: 0.5,
                    amplitudes,
                }],
                triplets: Vec::new(),
            }),
        };
        run(&ctx, &input, Settings::default())
    };
    assert!(matches!(case(&bad, &x), Err(QError::InvalidInput { .. })));
    assert!(matches!(
        case(&m.spatial[0], &unnormalised),
        Err(QError::InvalidInput { .. })
    ));
    assert!(case(&m.spatial[0], &x).is_ok());
    // A spin-contaminated determinant state: one open-shell determinant.
    let contaminated = Configuration {
        energy: 0.0,
        determinants: &[0b1001],
        coefficients: &[1.0],
    };
    let input = Input {
        operator: operator(&m),
        states: States::Determinants {
            orbitals: N,
            states: vec![contaminated],
        },
    };
    assert!(matches!(
        run(&ctx, &input, Settings::default()),
        Err(QError::InvalidInput { .. })
    ));
    for (scope, word) in [
        (OutOfScope::ZeroFieldSplitting, "zero-field"),
        (OutOfScope::QuadraticResponse, "quadratic-response"),
        (OutOfScope::OpenShellReference, "open-shell"),
    ] {
        let QError::Unsupported { what, hint } = scope.refusal() else {
            panic!("{scope:?}");
        };
        assert!(what.contains(word) && hint.is_some());
    }
}

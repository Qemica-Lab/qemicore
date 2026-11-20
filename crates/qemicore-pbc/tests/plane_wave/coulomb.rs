//! Uniform-background Coulomb model: independent tensor, closed forms, refusals.
use super::*;
use qemicore_common::{ctx::MemoryBudget, hash::content_hash};
use qemicore_pbc::fftgrid::Grid;
use qemicore_tensor::{
    dense::Matrix,
    mean_field::{self, TwoElectron},
};
use std::collections::BTreeSet;

const PI: f64 = std::f64::consts::PI;
/// The one canonical spelling of the interaction convention, written out here
/// rather than read from the provider: changing it is an identity change.
const CONVENTION: &str = "(pq|rs)=4pi/(V|Q|^2),Q=Gp-Gq=Gs-Gr;Q=0 excluded (uniform neutralising \
                          background);no Madelung/self-image constant;no exchange finite-size \
                          correction;no ions, pseudopotential, k shift or spinors";

fn skew() -> Lattice {
    lattice([[4., 0., 0.], [1., 5., 0.], [0., 0.7, -6.]])
}

/// Literal `(pq|rs)` by a route that shares nothing with the provider: pair
/// densities sampled in real space on a dense FFT grid, the native forward
/// transform, and the reciprocal kernel from the grid's own kinetic energies.
/// `(pq|rs) = (1/V) sum_{G != 0} (4 pi/G²) rho_pq(-G) rho_rs(G)` with
/// `rho_pq(G) = integral conj(phi_p) phi_q exp(-iG.r)`, `rho_pq(-G) = conj(rho_qp(G))`.
fn literal(ctx: &Ctx, cell: Lattice, pw: &PlaneWaves<'_>, cutoff: f64) -> Vec<Complex> {
    let n = pw.dimension();
    // A pair density carries up to twice the basis momentum: four times the cutoff.
    let dense = Grid::from_cutoff(ctx, cell, Energy::hartree(4.2 * cutoff)).unwrap();
    for a in pw.modes() {
        for b in pw.modes() {
            // Refused if any pair density would alias in the dense box.
            dense
                .index_of(std::array::from_fn(|i| a[i] - b[i]))
                .unwrap();
        }
    }
    let count = dense.point_count();
    let points: Vec<_> = (0..count)
        .map(|i| cell.cartesian(dense.fractional(i).unwrap()).unwrap())
        .collect();
    let samples = basis::evaluate(ctx, pw, &points, false).unwrap();
    let plan = dense.fft_plan().unwrap();
    let weight = pw.volume_bohr3() / count as f64;
    let mut fourier = Vec::with_capacity(n * n);
    for p in 0..n {
        for q in 0..n {
            let field: Vec<_> = (0..count)
                .map(|j| {
                    let z = samples.row(j)[p].conj() * samples.row(j)[q];
                    [z.re, z.im]
                })
                .collect();
            let transformed = plan.transform(ctx, &field, Direction::Forward).unwrap();
            fourier.push(
                transformed
                    .values()
                    .iter()
                    .map(|z| Complex::new(z[0], z[1]).scale(weight))
                    .collect::<Vec<_>>(),
            );
        }
    }
    let kernel: Vec<_> = (0..count)
        .map(|k| {
            if dense.frequency(k).unwrap() == [0; 3] {
                0.
            } else {
                4. * PI / (2. * dense.kinetic_energy(k).unwrap().as_hartree()) / pw.volume_bohr3()
            }
        })
        .collect();
    let mut out = Vec::with_capacity(n.pow(4));
    for p in 0..n {
        for q in 0..n {
            let left: Vec<_> = fourier[q * n + p]
                .iter()
                .zip(&kernel)
                .map(|(z, v)| z.conj().scale(*v))
                .collect();
            for right in &fourier {
                out.push(
                    left.iter()
                        .zip(right)
                        .fold(Complex::ZERO, |sum, (&a, &b)| sum + a * b),
                );
            }
        }
    }
    out
}

/// `J_pq = sum_rs (pq|rs) P_sr` and `K_pq = sum_rs (pr|sq) P_rs`, literally.
fn contract(n: usize, tensor: &[Complex], p: &Matrix<Complex>) -> [Matrix<Complex>; 2] {
    let at = |a: usize, b: usize, c: usize, d: usize| tensor[((a * n + b) * n + c) * n + d];
    let mut j = Matrix::zeros(n, n);
    let mut k = Matrix::zeros(n, n);
    for a in 0..n {
        for b in 0..n {
            let mut coulomb = Complex::ZERO;
            let mut exchange = Complex::ZERO;
            for r in 0..n {
                for s in 0..n {
                    coulomb += at(a, b, r, s) * p.get(s, r);
                    exchange += at(a, r, s, b) * p.get(r, s);
                }
            }
            j.set(a, b, coulomb);
            k.set(a, b, exchange);
        }
    }
    [j, k]
}

/// Bytes of one complex value per distinct mode difference, by brute force.
fn difference_bytes(pw: &PlaneWaves<'_>) -> u64 {
    let distinct: BTreeSet<[i64; 3]> = pw
        .modes()
        .iter()
        .flat_map(|a| {
            pw.modes()
                .iter()
                .map(|b| std::array::from_fn(|i| a[i] - b[i]))
        })
        .collect();
    distinct.len() as u64 * 16
}

/// Deterministic complex matrix with entries in the unit square about zero.
fn noise(n: usize, seed: u64, hermitian: bool) -> Matrix<Complex> {
    let mut state = seed;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
    };
    let mut out = Matrix::zeros(n, n);
    for j in 0..n {
        for i in 0..n {
            let z = Complex::new(next(), next());
            if !hermitian {
                out.set(i, j, z);
            } else if i == j {
                out.set(i, i, Complex::real(z.re));
            } else if i < j {
                out.set(i, j, z);
                out.set(j, i, z.conj());
            }
        }
    }
    out
}

fn combine(a: &Matrix<Complex>, x: f64, b: &Matrix<Complex>, y: f64) -> Matrix<Complex> {
    Matrix::from_col_major(
        a.rows(),
        a.cols(),
        a.as_slice()
            .iter()
            .zip(b.as_slice())
            .map(|(&a, &b)| a.scale(x) + b.scale(y))
            .collect(),
    )
    .unwrap()
}

fn close(a: &Matrix<Complex>, b: &Matrix<Complex>, tol: f64) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    for (&a, &b) in a.as_slice().iter().zip(b.as_slice()) {
        assert!((a - b).abs() < tol, "{a:?} vs {b:?}");
    }
}

fn bits(m: &Matrix<Complex>) -> Vec<[u64; 2]> {
    m.as_slice()
        .iter()
        .map(|z| [z.re.to_bits(), z.im.to_bits()])
        .collect()
}

fn hermitian(m: &Matrix<Complex>) {
    for i in 0..m.rows() {
        for j in 0..m.cols() {
            assert_eq!(m.get(i, j), m.get(j, i).conj());
        }
    }
}

#[test]
fn contractions_match_an_independent_real_space_tensor_on_cubic_and_skew_cells() {
    let ctx = Ctx::new();
    let t = std::f64::consts::TAU;
    for (cell, cutoff, expected) in [
        (lattice([[t, 0., 0.], [0., t, 0.], [0., 0., t]]), 1.1, 19),
        (skew(), 2., 17),
    ] {
        let pw = PlaneWaves::from_cutoff(&ctx, cell, Energy::hartree(cutoff)).unwrap();
        let n = pw.dimension();
        assert_eq!(n, expected);
        let tensor = literal(&ctx, cell, &pw, cutoff);
        mean_field::validate_complex_integrals(&ctx, n, &tensor).unwrap();
        // The real-space reference itself reproduces momentum conservation and
        // the analytic kernel, entry by entry, before any contraction is compared.
        let reciprocal = cell.reciprocal_vectors();
        let mut nonzero = 0;
        for (flat, z) in tensor.iter().enumerate() {
            let [p, q, r, s] = [
                flat / (n * n * n),
                flat / (n * n) % n,
                flat / n % n,
                flat % n,
            ];
            let m = pw.modes();
            let left: [i64; 3] = std::array::from_fn(|i| m[p][i] - m[q][i]);
            let right: [i64; 3] = std::array::from_fn(|i| m[s][i] - m[r][i]);
            let expected = if left == right && left != [0; 3] {
                nonzero += 1;
                let g: [f64; 3] = std::array::from_fn(|a| {
                    (0..3).fold(0., |sum, i| sum + left[i] as f64 * reciprocal[i][a])
                });
                4. * PI / (pw.volume_bohr3() * g.iter().fold(0., |sum, x| sum + x * x))
            } else {
                0.
            };
            assert!(
                (*z - Complex::real(expected)).abs() < 2e-13,
                "{flat}: {z:?}"
            );
        }
        assert!(nonzero > n * n);

        let coulomb = pw.coulomb(&ctx).unwrap();
        assert_eq!(coulomb.dimension(), n);
        let provider: &dyn TwoElectron<Value = Complex> = &coulomb;
        assert!(provider.supports_density_differences());
        let first = noise(n, 7, true);
        let second = noise(n, 11, true);
        // The second case is a signed difference, as incremental SCF supplies.
        for density in [first.clone(), combine(&first, 1., &second, -1.)] {
            assert!(density.as_slice().iter().any(|z| z.im.abs() > 0.1));
            let [j, k] = contract(n, &tensor, &density);
            let built_j = provider.build_j(&ctx, &density).unwrap();
            let (pair_j, pair_k) = provider.build_jk(&ctx, &density).unwrap();
            let g = provider.build_g(&ctx, &density).unwrap();
            close(&built_j, &j, 2e-12);
            close(&pair_j, &j, 2e-12);
            close(&pair_k, &k, 2e-12);
            close(&g, &combine(&j, 1., &k, -0.5), 2e-12);
            close(
                &provider.build_exchange_general(&ctx, &density).unwrap(),
                &k,
                2e-12,
            );
            for m in [&built_j, &pair_j, &pair_k, &g] {
                hermitian(m);
            }
            assert!(pair_j.as_slice().iter().any(|z| z.abs() > 1e-3));
            assert!(pair_k.as_slice().iter().any(|z| z.im.abs() > 1e-3));
        }
        let (ja, ka, jb, kb) = provider.build_jk_pair(&ctx, &first, &second).unwrap();
        for (density, built_j, built_k) in [(&first, &ja, &ka), (&second, &jb, &kb)] {
            let [j, k] = contract(n, &tensor, density);
            close(built_j, &j, 2e-12);
            close(built_k, &k, 2e-12);
        }
        // Response densities are not Hermitian; the general map must not symmetrize.
        let general = noise(n, 13, false);
        let [_, k] = contract(n, &tensor, &general);
        let built = provider.build_exchange_general(&ctx, &general).unwrap();
        close(&built, &k, 2e-12);
        close(
            &provider
                .build_exchange_antisymmetric(&ctx, &general)
                .unwrap(),
            &k,
            2e-12,
        );
        assert!(
            (0..n).any(|i| (0..n).any(|j| (built.get(i, j) - built.get(j, i).conj()).abs() > 1e-3))
        );
    }
}

#[test]
fn closed_shell_electron_gas_has_its_closed_form_energy_and_a_diagonal_fock_matrix() {
    let ctx = Ctx::new();
    let l = 4.;
    let pw = PlaneWaves::from_cutoff(
        &ctx,
        lattice([[l, 0., 0.], [0., l, 0.], [0., 0., l]]),
        Energy::hartree(2.5),
    )
    .unwrap();
    let n = pw.dimension();
    assert_eq!(n, 19);
    let shell = |mu: usize| pw.modes()[mu].iter().map(|i| i * i).sum::<i64>();
    // Fourteen electrons: the constant mode and the six |n| = 1 modes, doubly occupied.
    let mut density = Matrix::zeros(n, n);
    for mu in (0..n).filter(|&mu| shell(mu) <= 1) {
        density.set(mu, mu, Complex::real(2.));
    }
    let coulomb = pw.coulomb(&ctx).unwrap();
    let (j, k) = coulomb.build_jk(&ctx, &density).unwrap();
    let g = coulomb.build_g(&ctx, &density).unwrap();
    // A uniform density has no Hartree potential once Q = 0 is excluded.
    assert!(j.as_slice().iter().all(|z| *z == Complex::ZERO));
    let mut energy = 0.;
    for mu in 0..n {
        let kinetic = pw.kinetic_energy(mu).unwrap().as_hartree();
        for nu in 0..n {
            if mu != nu {
                // Momentum conservation: exactly diagonal, not merely small.
                assert_eq!(k.get(mu, nu), Complex::ZERO);
                assert_eq!(g.get(mu, nu), Complex::ZERO);
            }
        }
        let fock = kinetic + g.get(mu, mu).re;
        // Exchange sums 1/(pi L |m|²) over the occupied modes other than mu.
        let expected = match shell(mu) {
            0 => -6. / (PI * l),
            1 => 2. * PI * PI / (l * l) - 3.25 / (PI * l),
            _ => 4. * PI * PI / (l * l) - (107. / 30.) / (PI * l),
        };
        assert!(
            (fock - expected).abs() < 1e-13,
            "{mu}: {fock} vs {expected}"
        );
        assert_eq!(g.get(mu, mu), Complex::real(g.get(mu, mu).re));
        energy += density.get(mu, mu).re * (kinetic + 0.5 * g.get(mu, mu).re);
    }
    let expected = 24. * PI * PI / (l * l) - 25.5 / (PI * l);
    assert!((energy - expected).abs() < 1e-12, "{energy} vs {expected}");
}

#[test]
fn map_is_linear_translation_covariant_and_scales_inversely_with_length() {
    let ctx = Ctx::new();
    let cell = skew();
    let pw = PlaneWaves::from_cutoff(&ctx, cell, Energy::hartree(2.)).unwrap();
    let n = pw.dimension();
    let coulomb = pw.coulomb(&ctx).unwrap();
    let first = noise(n, 3, true);
    let second = noise(n, 5, true);
    let (j1, k1) = coulomb.build_jk(&ctx, &first).unwrap();
    let (j2, k2) = coulomb.build_jk(&ctx, &second).unwrap();
    let mixed = combine(&first, 0.7, &second, -1.3);
    let (j, k) = coulomb.build_jk(&ctx, &mixed).unwrap();
    close(&j, &combine(&j1, 0.7, &j2, -1.3), 1e-13);
    close(&k, &combine(&k1, 0.7, &k2, -1.3), 1e-13);
    let (g1, g2) = (noise(n, 17, false), noise(n, 19, false));
    close(
        &coulomb
            .build_exchange_general(&ctx, &combine(&g1, 0.7, &g2, -1.3))
            .unwrap(),
        &combine(
            &coulomb.build_exchange_general(&ctx, &g1).unwrap(),
            0.7,
            &coulomb.build_exchange_general(&ctx, &g2).unwrap(),
            -1.3,
        ),
        1e-13,
    );

    // Moving the coordinate origin multiplies function p by exp(i G_p.t). The
    // tensor conserves momentum, so J and K follow the same diagonal phases.
    let origin = [[0.31, -0.17, 0.49].map(Length::bohr)];
    let sampled = basis::evaluate(&ctx, &pw, &origin, false).unwrap();
    let phases: Vec<_> = sampled
        .row(0)
        .iter()
        .map(|z| z.scale(pw.volume_bohr3().sqrt()))
        .collect();
    assert!(phases.iter().any(|z| z.im.abs() > 0.3));
    let mut moved = Matrix::zeros(n, n);
    for q in 0..n {
        moved.set(q, q, first.get(q, q));
        for p in 0..q {
            let z = phases[p] * first.get(p, q) * phases[q].conj();
            moved.set(p, q, z);
            moved.set(q, p, z.conj());
        }
    }
    let (j, k) = coulomb.build_jk(&ctx, &moved).unwrap();
    for p in 0..n {
        for q in 0..n {
            let phase = phases[p] * phases[q].conj();
            assert!((j.get(p, q) - j1.get(p, q) * phase).abs() < 1e-13);
            assert!((k.get(p, q) - k1.get(p, q) * phase).abs() < 1e-13);
        }
    }

    // The same integer modes in a cell dilated by s: every kernel value is 1/s.
    let s = 1.7;
    let dilated = lattice(cell.vectors_bohr().map(|v| v.map(|x| s * x)));
    let scaled = PlaneWaves::from_cutoff(&ctx, dilated, Energy::hartree(2. / (s * s))).unwrap();
    assert_eq!(scaled.modes(), pw.modes());
    let (j, k) = scaled
        .coulomb(&ctx)
        .unwrap()
        .build_jk(&ctx, &first)
        .unwrap();
    close(&j, &combine(&j1, 1. / s, &j1, 0.), 1e-13);
    close(&k, &combine(&k1, 1. / s, &k1, 0.), 1e-13);
}

#[test]
fn builds_repeat_bitwise_across_thread_counts_and_fused_forms_agree() {
    let ctx = Ctx::new();
    let pw = PlaneWaves::from_cutoff(&ctx, cube(), Energy::hartree(2.1)).unwrap();
    let n = pw.dimension();
    let (first, second, general) = (noise(n, 23, true), noise(n, 29, true), noise(n, 31, false));
    let all = || {
        let coulomb = pw.coulomb(&ctx).unwrap();
        let (ja, ka, jb, kb) = coulomb.build_jk_pair(&ctx, &first, &second).unwrap();
        [
            ja,
            ka,
            jb,
            kb,
            coulomb.build_g(&ctx, &first).unwrap(),
            coulomb.build_exchange_general(&ctx, &general).unwrap(),
        ]
        .map(|m| bits(&m))
    };
    let reference = all();
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| assert_eq!(all(), reference));
    }
    let coulomb = pw.coulomb(&ctx).unwrap();
    let (j, k) = coulomb.build_jk(&ctx, &first).unwrap();
    assert_eq!(bits(&j), reference[0]);
    assert_eq!(bits(&k), reference[1]);
    assert_eq!(bits(&coulomb.build_j(&ctx, &first).unwrap()), reference[0]);
    // The fused restricted build is J - K/2 to the bit on the computed
    // triangle; the other triangle is its conjugate by construction.
    let separate = bits(&combine(&j, 1., &k, -0.5));
    for q in 0..n {
        for p in 0..=q {
            assert_eq!(separate[p + q * n], reference[4][p + q * n]);
        }
    }
    hermitian(&coulomb.build_g(&ctx, &first).unwrap());
}

#[test]
fn identity_names_the_convention_and_changes_with_the_basis() {
    let ctx = Ctx::new();
    let pw = PlaneWaves::from_cutoff(&ctx, cube(), Energy::hartree(1.3)).unwrap();
    let identity = pw.coulomb(&ctx).unwrap().content_hash(&ctx).unwrap();
    assert_eq!(
        pw.coulomb(&ctx).unwrap().content_hash(&ctx).unwrap(),
        identity
    );
    assert_ne!(identity, pw.content_hash(&ctx).unwrap());
    // Recomputed from the basis identity and the convention spelled out above:
    // dropping the convention from the identity, or rewording it, fails here.
    let basis = pw.content_hash(&ctx).unwrap().to_hex();
    assert_eq!(
        identity,
        content_hash(&(&basis, CONVENTION), "plane-wave-coulomb/0.1").unwrap()
    );
    for other in [
        PlaneWaves::from_cutoff(&ctx, cube(), Energy::hartree(2.1)).unwrap(),
        PlaneWaves::from_cutoff(&ctx, skew(), Energy::hartree(1.3)).unwrap(),
    ] {
        assert_ne!(
            other.coulomb(&ctx).unwrap().content_hash(&ctx).unwrap(),
            identity
        );
    }
}

#[test]
fn size_shape_finiteness_and_hermiticity_refusals_are_explicit() {
    let ctx = Ctx::new();
    // |n|² <= 24 holds 485 modes and |n|² <= 25 holds 515: the ceiling is 512.
    let within = PlaneWaves::from_cutoff(&ctx, cube(), Energy::hartree(12.1)).unwrap();
    assert_eq!(within.dimension(), 485);
    let largest = within.coulomb(&ctx).unwrap();
    assert_eq!(largest.dimension(), 485);
    // Even here the Fourier scratch is below the accounting threshold, so the
    // reservation that holds it during a build charges nothing.
    assert_eq!(largest.workspace_bytes(), difference_bytes(&within));
    assert!(largest.workspace_bytes() < MemoryBudget::THRESHOLD);
    drop(largest);
    let beyond = PlaneWaves::from_cutoff(&ctx, cube(), Energy::hartree(12.6)).unwrap();
    assert_eq!(beyond.dimension(), 515);
    let refused = beyond.coulomb(&ctx).unwrap_err();
    assert_eq!(refused.code(), "UNSUPPORTED");
    assert!(refused.to_string().contains("512"));

    let pw = PlaneWaves::from_cutoff(&ctx, cube(), Energy::hartree(1.3)).unwrap();
    let n = pw.dimension();
    let coulomb = pw.coulomb(&ctx).unwrap();
    let good = noise(n, 37, true);
    let mut nonfinite = good.clone();
    nonfinite.set(1, 1, Complex::real(f64::NAN));
    let mut infinite = good.clone();
    infinite.set(0, 2, Complex::new(0., f64::INFINITY));
    infinite.set(2, 0, Complex::new(0., f64::NEG_INFINITY));
    let mut skewed = good.clone();
    skewed.set(0, 1, skewed.get(0, 1) + Complex::real(1e-14));
    let mut imaginary_diagonal = good.clone();
    imaginary_diagonal.set(2, 2, Complex::new(0.3, 1e-300));
    let hermitian_only = [&skewed, &imaginary_diagonal, &noise(n, 41, false)];
    let always = [
        &Matrix::zeros(n + 1, n + 1),
        &Matrix::zeros(n, n + 1),
        &Matrix::zeros(0, 0),
        &nonfinite,
        &infinite,
    ];
    for bad in always.into_iter().chain(hermitian_only) {
        for error in [
            coulomb.build_g(&ctx, bad).unwrap_err(),
            coulomb.build_j(&ctx, bad).unwrap_err(),
            coulomb.build_jk(&ctx, bad).unwrap_err(),
            coulomb.build_jk_pair(&ctx, bad, &good).unwrap_err(),
            coulomb.build_jk_pair(&ctx, &good, bad).unwrap_err(),
        ] {
            assert_eq!(error.code(), "INVALID_INPUT");
            assert!(error.to_string().contains("basis.plane_wave.coulomb"));
        }
    }
    for bad in always {
        assert_eq!(
            coulomb
                .build_exchange_general(&ctx, bad)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    for accepted in hermitian_only {
        assert!(coulomb.build_exchange_general(&ctx, accepted).is_ok());
    }
    // A finite density whose contraction overflows is refused, not returned.
    // In a unit cube the exchange kernel sums past one, so f64::MAX overflows.
    let small = PlaneWaves::from_cutoff(
        &ctx,
        lattice([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]),
        Energy::hartree(40.),
    )
    .unwrap();
    let n = small.dimension();
    assert_eq!(n, 19);
    let coulomb = small.coulomb(&ctx).unwrap();
    let mut huge = Matrix::zeros(n, n);
    for mu in 0..n {
        huge.set(mu, mu, Complex::real(f64::MAX));
    }
    assert_eq!(coulomb.build_jk(&ctx, &huge).unwrap_err().code(), "NUMERIC");
    assert_eq!(coulomb.build_g(&ctx, &huge).unwrap_err().code(), "NUMERIC");
    assert_eq!(
        coulomb
            .build_exchange_general(&ctx, &huge)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
}

#[test]
fn tables_and_outputs_are_admitted_and_cancellation_returns_no_matrix() {
    let owner = Ctx::new();
    let pw = PlaneWaves::from_cutoff(&owner, cube(), Energy::hartree(1.3)).unwrap();
    let n = pw.dimension() as u64;
    // Construction holds one MiB of sorting scratch beside one MiB of tables.
    let tight = Ctx::new().with_memory_limit((2 << 20) - 1);
    assert_eq!(pw.coulomb(&tight).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(tight.memory().used(), 0);
    let none = Ctx::new().with_memory_limit((1 << 20) - 1);
    assert_eq!(pw.coulomb(&none).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(none.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(2 << 20);
    let coulomb = pw.coulomb(&exact).unwrap();
    assert_eq!(exact.memory().used(), 1 << 20);

    let density = noise(pw.dimension(), 43, true);
    let matrix = n * n * 16;
    let scratch = coulomb.workspace_bytes();
    assert!(scratch > 0 && scratch == difference_bytes(&pw));
    let build = |limit: u64, which: usize| {
        let ctx = Ctx::new().with_memory_limit(limit);
        let result = match which {
            0 => coulomb.build_j(&ctx, &density).map(drop),
            1 => coulomb.build_g(&ctx, &density).map(drop),
            2 => coulomb.build_jk(&ctx, &density).map(drop),
            3 => coulomb.build_jk_pair(&ctx, &density, &density).map(drop),
            _ => coulomb.build_exchange_general(&ctx, &density).map(drop),
        };
        // Returned matrices are admitted, not reserved for their lifetime, and
        // the scratch reservation ends with the build.
        assert_eq!(ctx.memory().used(), 0);
        result
    };
    for (which, bytes) in [
        (0, matrix + scratch),
        (1, matrix + scratch),
        (2, 2 * matrix + scratch),
        (3, 4 * matrix + scratch),
        (4, matrix),
    ] {
        assert_eq!(build(bytes - 1, which).unwrap_err().code(), "MEM_EXCEEDED");
        build(bytes, which).unwrap();
    }

    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert_eq!(pw.coulomb(&ctx).unwrap_err().code(), "CANCELLED");
    assert_eq!(ctx.memory().used(), 0);
    for error in [
        coulomb.build_j(&ctx, &density).unwrap_err(),
        coulomb.build_g(&ctx, &density).unwrap_err(),
        coulomb.build_jk(&ctx, &density).unwrap_err(),
        coulomb.build_jk_pair(&ctx, &density, &density).unwrap_err(),
        coulomb.build_exchange_general(&ctx, &density).unwrap_err(),
        coulomb.content_hash(&ctx).unwrap_err(),
    ] {
        assert_eq!(error.code(), "CANCELLED");
    }
    drop(coulomb);
    assert_eq!(exact.memory().used(), 0);
}

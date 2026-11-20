use super::*;
use crate::{Derivative, IntegralEngine, MdEngine, Screening};
use qemicore_basis::Shell;
use qemicore_mol::Point;
use qemicore_tensor::workspace::Reservation;

pub(super) fn basis() -> BasisSet {
    BasisSet {
        name: "native workspace fixture".into(),
        shells: vec![
            Shell::new(0, vec![1.3, 0.4], &[0.7, 0.2], Point::bohr(0., 0., 0.), 0).unwrap(),
            Shell::new(1, vec![0.8], &[1.], Point::bohr(0.2, -0.1, 0.3), 1).unwrap(),
            Shell::new_pure(2, vec![0.6], &[1.], Point::bohr(-0.3, 0.4, 0.1), 2).unwrap(),
        ],
    }
}

// Deliberately enumerate every ordered quartet here, independently of the
// production profile's factored sums and angular-histogram convolution.
fn explicit_kernel(shells: [&Shell; 4]) -> u64 {
    let [a, b, c, d] = shells.map(|s| u64::from(s.l));
    let [i, j, k, l] = shells.map(|s| number(s.cart_size()).unwrap());
    let prim = shells.map(|s| number(s.n_primitives()).unwrap());
    let pair = |x: u64, y: u64, p: u64, q: u64| {
        p * q * (number(size_of::<PairData>()).unwrap() + 24 * (x + 1) * (y + 1) * (x + y + 2))
    };
    let dim = a + b + c + d + 1;
    32 * i * j * k * l
        + pair(a, b, prim[0], prim[1])
        + pair(c, d, prim[2], prim[3])
        + 8 * (dim.pow(4) + dim)
        + 8 * k * l * (a + b + 1).pow(3)
        + k * l
            * (2 * number(size_of::<(usize, usize, usize, f64)>()).unwrap()
                * ((c + d + 1).pow(3) + 4)
                + number(size_of::<Vec<(usize, usize, usize, f64)>>()).unwrap())
        + 4 * (i + j + k + l)
            * number(size_of::<Component>() + size_of::<(u32, u32, u32)>()).unwrap()
        + 16 * (i * i + j * j + k * k + l * l)
}

#[test]
fn factored_peak_matches_explicit_all_quartet_storage() {
    let basis = basis();
    let p = Profile::new(&Ctx::new(), &basis).unwrap();
    let mut expected = 0;
    for a in &basis.shells {
        for b in &basis.shells {
            for c in &basis.shells {
                for d in &basis.shells {
                    expected += explicit_kernel([a, b, c, d]);
                }
            }
        }
    }
    assert_eq!(kernels(&p).unwrap(), expected);
    let quote = MdEngine::eri_dense_workspace_bytes(&Ctx::new(), &basis).unwrap();
    assert!(quote > expected + 8 * p.functions.pow(4));
    assert!(quote >= 1 << 20);
}

#[test]
fn every_supported_angular_order_is_in_the_convolution() {
    for l in 0..=6 {
        let mut counts = [0_u64; 7];
        counts[l] = 3;
        let dim = u64::try_from(4 * l + 1).unwrap();
        assert_eq!(
            radial_tables(&counts).unwrap(),
            3_u64.pow(4) * 8 * (dim.pow(4) + dim)
        );
    }
}

#[test]
fn quote_covers_native_value_execution_without_changing_thread_bits() {
    let basis = basis();
    let quote = MdEngine::eri_dense_workspace_bytes(&Ctx::new(), &basis).unwrap();
    let expected = MdEngine
        .eri_dense(&Ctx::new(), &basis, Screening::default(), Derivative::Value)
        .unwrap();
    for threads in [1, 2, 8] {
        let root = Ctx::new().with_memory_limit(quote);
        let held = Reservation::new(&root, quote).unwrap();
        assert_eq!(root.memory().used(), quote);
        let work = root.child("admitted-native-value").with_memory_limit(quote);
        let actual = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| MdEngine.eri_dense(&work, &basis, Screening::default(), Derivative::Value))
            .unwrap();
        assert_eq!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            MdEngine::eri_dense_workspace_bytes(&work, &basis).unwrap(),
            quote
        );
        drop(held);
        assert_eq!(root.memory().used(), 0);
    }
}

#[test]
fn quote_prices_primitives_cartesian_storage_and_repeated_shells() {
    let original = basis();
    let quote = bytes(&Ctx::new(), &original).unwrap();
    let mut reordered = original.clone();
    reordered.shells.reverse();
    assert_eq!(bytes(&Ctx::new(), &reordered).unwrap(), quote);
    let mut cart = original.clone();
    cart.shells[2].pure = false;
    let cart_quote = bytes(&Ctx::new(), &cart).unwrap();
    assert_eq!(cart_quote - quote, 8 * (10_u64.pow(4) - 9_u64.pow(4)));
    let mut more = original.clone();
    more.shells[0].exponents.push(0.2);
    more.shells[0].coefficients.push(0.1);
    assert!(bytes(&Ctx::new(), &more).unwrap() > quote);
    more = original.clone();
    more.shells.push(original.shells[0].clone());
    assert!(bytes(&Ctx::new(), &more).unwrap() > quote);
}

#[test]
fn malformed_cancelled_and_overflowing_quotes_do_not_allocate_provider_storage() {
    let ctx = Ctx::new();
    let mut bad = basis();
    bad.shells[0].coefficients.pop();
    assert_eq!(bytes(&ctx, &bad).unwrap_err().code(), "INVALID_INPUT");
    bad = basis();
    bad.shells[0].l = 7;
    assert_eq!(bytes(&ctx, &bad).unwrap_err().code(), "INVALID_INPUT");
    bad.shells.clear();
    assert_eq!(bytes(&ctx, &bad).unwrap_err().code(), "INVALID_INPUT");
    assert!(
        total(&Profile {
            functions: u64::MAX,
            ..Profile::default()
        })
        .is_err()
    );
    assert!(
        total(&Profile {
            shells: u64::MAX,
            ..Profile::default()
        })
        .is_err()
    );
    assert!(radial_tables(&[u64::MAX; 7]).is_err());
    assert!(
        kernels(&Profile {
            primitives: [u64::MAX; 7],
            ..Profile::default()
        })
        .is_err()
    );
    ctx.cancel_token().cancel();
    assert_eq!(bytes(&ctx, &basis()).unwrap_err().code(), "CANCELLED");
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn one_quartet_term_is_the_explicit_kernel_and_sums_to_the_all_quartet_figure() {
    let basis = basis();
    let shape = |s: &Shell| {
        (
            u64::from(s.l),
            number(s.cart_size()).unwrap(),
            number(s.n_primitives()).unwrap(),
        )
    };
    let mut all = 0;
    for a in &basis.shells {
        for b in &basis.shells {
            for c in &basis.shells {
                for d in &basis.shells {
                    let [p, q, r, s] = [a, b, c, d].map(shape);
                    let one = quartet(
                        [p.0, q.0, r.0, s.0],
                        [p.1, q.1, r.1, s.1],
                        [p.2, q.2, r.2, s.2],
                    )
                    .unwrap();
                    assert_eq!(one, explicit_kernel([a, b, c, d]));
                    all += one;
                }
            }
        }
    }
    assert_eq!(
        all,
        kernels(&Profile::new(&Ctx::new(), &basis).unwrap()).unwrap()
    );
}

#[test]
fn execution_quote_grows_with_workers_up_to_the_all_quartet_ceiling() {
    let basis = basis();
    let ceiling = bytes(&Ctx::new(), &basis).unwrap();
    let one = execution_bytes(&Ctx::new(), &basis, 1).unwrap();
    let eight = execution_bytes(&Ctx::new(), &basis, 8).unwrap();
    assert!(one <= eight && eight <= ceiling);
    // The returned array is in every quote.
    let n = u64::try_from(basis.n_functions()).unwrap();
    assert!(one > 8 * n.pow(4));
    // More workers than ordered quartets are the all-quartet figure's terms.
    assert!(execution_bytes(&Ctx::new(), &basis, usize::MAX).unwrap() <= ceiling);
    assert_eq!(execution_bytes(&Ctx::new(), &basis, 0).unwrap(), one);
}

#[test]
fn execution_quote_covers_native_value_execution_on_every_pool() {
    let basis = basis();
    let expected = MdEngine
        .eri_dense(&Ctx::new(), &basis, Screening::default(), Derivative::Value)
        .unwrap();
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let quote = pool.install(|| MdEngine::eri_dense_execution_bytes(&Ctx::new(), &basis));
        let quote = quote.unwrap();
        assert_eq!(
            quote,
            execution_bytes(&Ctx::new(), &basis, threads).unwrap()
        );
        let work = Ctx::new().with_memory_limit(quote);
        let actual = pool
            .install(|| MdEngine.eri_dense(&work, &basis, Screening::default(), Derivative::Value))
            .unwrap();
        assert_eq!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}

/// Oxygen in cc-pVQZ: the all-quartet ceiling prices ~20 GiB of concurrent
/// kernels for an atom whose dense build holds a 73 MB array. The execution
/// quote on a large pool stays within a small multiple of that array.
#[test]
fn a_quadruple_zeta_atom_is_not_priced_as_every_quartet_at_once() {
    let atom = qemicore_mol::Atom::new("O", Point::bohr(0., 0., 0.)).unwrap();
    let mol = qemicore_mol::Molecule::new(vec![atom], 0, 1).unwrap();
    let basis = BasisSet::build("cc-pVQZ", &mol).unwrap();
    let array = 8 * u64::try_from(basis.n_functions()).unwrap().pow(4);
    let ceiling = bytes(&Ctx::new(), &basis).unwrap();
    assert!(ceiling > 10 << 30, "{ceiling}");
    for workers in [1, 16, 128] {
        let quote = execution_bytes(&Ctx::new(), &basis, workers).unwrap();
        assert!(quote > array, "{workers}: {quote}");
        assert!(
            quote < array + (workers as u64 + 4) * (32 << 20),
            "{workers}: {quote}"
        );
    }
}

use super::*;
use crate::{Derivative, IntegralEngine, MdEngine, Screening, two_electron};
use qemicore_basis::BasisSet;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;

fn molecule(atoms: &[(&str, [f64; 3])]) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(symbol, [x, y, z])| Atom::new(symbol, Point::bohr(*x, *y, *z)).expect("atom"))
            .collect(),
        0,
        1,
    )
    .expect("molecule")
}

fn water() -> Molecule {
    molecule(&[
        ("O", [0.0, 0.0, 0.0]),
        ("H", [0.0, 1.43, 1.11]),
        ("H", [0.0, -1.43, 1.11]),
    ])
}

/// The perf-bench ethanol geometry (`tools/perf-bench/inputs/ethanol.xyz`),
/// in Bohr.
fn ethanol() -> Molecule {
    let angstrom = 1.0 / 0.529_177_210_903;
    let atoms = [
        ("C", [1.1879, -0.3829, 0.0]),
        ("C", [0.0, 0.5526, 0.0]),
        ("O", [-1.1867, -0.2472, 0.0]),
        ("H", [-1.9237, 0.3850, 0.0]),
        ("H", [2.0985, 0.2306, 0.0]),
        ("H", [1.1184, -1.0093, 0.8869]),
        ("H", [1.1184, -1.0093, -0.8869]),
        ("H", [0.0603, 1.1918, 0.8783]),
        ("H", [0.0603, 1.1918, -0.8783]),
    ];
    molecule(&atoms.map(|(s, p)| (s, p.map(|x| x * angstrom))))
}

fn both(mol: &Molecule, basis: &str) -> (Vec<f64>, PackedEri) {
    let ctx = Ctx::new();
    let basis = BasisSet::build(basis, mol).expect("basis");
    let engine = MdEngine::new();
    let dense = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .expect("dense");
    let packed = engine
        .eri_packed(&ctx, &basis, Screening::default(), Derivative::Value)
        .expect("packed")
        .expect("the native engine has a packed path");
    (dense, packed)
}

fn assert_bits(a: &[f64], b: &[f64], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: lengths");
    for (index, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{what}: element {index}: {x} vs {y}"
        );
    }
}

/// A symmetric density with no structure the kernels could lean on.
fn symmetric(n: usize, seed: f64) -> Matrix<f64> {
    let mut m = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let v = ((i * 31 + j * 17) as f64 * 0.37 + seed).sin() * 0.3;
            m.set(i, j, v);
            m.set(j, i, v);
        }
    }
    m
}

fn antisymmetric(n: usize) -> Matrix<f64> {
    let mut m = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..i {
            let v = ((i * 13 + j * 7) as f64 * 0.21).cos() * 0.2;
            m.set(i, j, v);
            m.set(j, i, -v);
        }
    }
    m
}

fn general(n: usize) -> Matrix<f64> {
    let mut m = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            m.set(i, j, ((i * 5 + j * 11) as f64 * 0.13).sin() * 0.25);
        }
    }
    m
}

fn assert_close(got: &Matrix<f64>, want: &Matrix<f64>, what: &str) {
    let scale = want.max_abs().max(1e-300);
    for (index, (x, y)) in got.as_slice().iter().zip(want.as_slice()).enumerate() {
        assert!(
            (x - y).abs() <= 1e-12 * scale,
            "{what}: element {index}: {x} vs {y} (scale {scale})"
        );
    }
}

#[test]
fn the_index_helpers_agree_with_the_layout() {
    assert_eq!(pair_index(0, 0), 0);
    assert_eq!(pair_index(1, 0), 1);
    assert_eq!(pair_index(0, 1), 1);
    assert_eq!(pair_index(2, 2), 5);
    assert_eq!(packed_len(72), Some(3_454_506));
    assert_eq!(packed_index(1, 0, 0, 0), packed_index(0, 0, 0, 1));
    assert_eq!(packed_index(2, 1, 1, 0), packed_index(0, 1, 1, 2));
}

/// The engine's packed values unpack to its dense array to the bit — the
/// last-written-wins rule of the dense scatter on coincident shells is
/// reproduced, not approximated. Water in cc-pVDZ has families of generally
/// contracted `s` and `p` shells and pure `d`; ethanol in STO-3G has nine
/// centres and coincident-shell quartets of every kind.
#[test]
fn unpacking_is_bitwise_the_dense_array() {
    for (mol, basis) in [(water(), "cc-pVDZ"), (ethanol(), "STO-3G")] {
        let (dense, packed) = both(&mol, basis);
        assert_bits(packed.full(), &dense, basis);
        let ctx = Ctx::new();
        assert_bits(&packed.unpack(&ctx).expect("unpack"), &dense, basis);
        assert_bits(&packed.clone().into_full(), &dense, basis);
        // And packing the dense array gives back the engine's packed values.
        let repacked = PackedEri::pack(packed.n(), &dense).expect("pack");
        assert_bits(repacked.values(), packed.values(), basis);
        let fresh = PackedEri::from_values(packed.n(), packed.values().to_vec()).expect("wrap");
        assert_bits(&fresh.into_full(), &dense, basis);
    }
}

#[test]
fn the_packed_quote_is_below_the_dense_quote() {
    let ctx = Ctx::new();
    let basis = BasisSet::build("cc-pVDZ", &water()).expect("basis");
    let dense = MdEngine::eri_dense_execution_bytes(&ctx, &basis).expect("dense quote");
    let packed = MdEngine::eri_packed_execution_bytes(&ctx, &basis).expect("packed quote");
    let n = basis.n_functions() as u64;
    let values = packed_len(basis.n_functions()).expect("len") as u64;
    // The packed path holds a smaller array and no batch of retained blocks.
    assert!(packed + 8 * (n.pow(4) - values) <= dense);
}

/// Every packed builder agrees with the dense builder on the unpacked array
/// to `1e-12` relative: the same contraction, summed in a different order.
#[test]
fn the_packed_builders_match_the_dense_ones() {
    let ctx = Ctx::new();
    let (dense, packed) = both(&water(), "cc-pVDZ");
    let n = packed.n();
    let (pa, pb) = (symmetric(n, 0.0), symmetric(n, 1.3));

    let (j, k) = contract::build_jk(&ctx, &pa, &packed).expect("jk");
    let (jd, kd) = two_electron::build_jk(&ctx, &pa, &dense).expect("jk");
    assert_close(&j, &jd, "J");
    assert_close(&k, &kd, "K");
    assert_close(
        &contract::build_g(&ctx, &pa, &packed).expect("g"),
        &two_electron::build_g(&ctx, &pa, &dense).expect("g"),
        "G",
    );
    let (ja, ka, jb, kb) = contract::build_jk_pair(&ctx, &pa, &pb, &packed).expect("pair");
    let (jad, kad, jbd, kbd) = two_electron::build_jk_pair(&ctx, &pa, &pb, &dense).expect("pair");
    for (got, want, what) in [
        (&ja, &jad, "J_a"),
        (&ka, &kad, "K_a"),
        (&jb, &jbd, "J_b"),
        (&kb, &kbd, "K_b"),
    ] {
        assert_close(got, want, what);
    }
    let anti = antisymmetric(n);
    let ka = contract::build_exchange_antisymmetric(&ctx, &anti, &packed).expect("anti");
    assert_close(
        &ka,
        &two_electron::build_exchange_antisymmetric(&ctx, &anti, &dense).expect("anti"),
        "K antisymmetric",
    );
    for i in 0..n {
        assert_eq!(ka.get(i, i).to_bits(), 0.0_f64.to_bits(), "diagonal {i}");
        for l in 0..i {
            assert_eq!(ka.get(i, l).to_bits(), (-ka.get(l, i)).to_bits());
        }
    }
    let free = general(n);
    assert_close(
        &contract::build_exchange_general(&ctx, &free, &packed).expect("general"),
        &two_electron::build_exchange_general(&ctx, &free, &dense).expect("general"),
        "K general",
    );
    // A symmetric density through the general builder is the symmetric K.
    assert_bits(
        contract::build_exchange_general(&ctx, &pa, &packed)
            .expect("general")
            .as_slice(),
        k.as_slice(),
        "general K of a symmetric density",
    );
}

/// The structural identities the dense builders keep bitwise, kept bitwise:
/// `J` alone is the `J` of `J`+`K`, a paired sweep is two single ones, and
/// `J` and `K` are exactly symmetric.
#[test]
fn the_structural_identities_hold_to_the_bit() {
    let ctx = Ctx::new();
    let (_, packed) = both(&water(), "cc-pVDZ");
    let n = packed.n();
    let (pa, pb) = (symmetric(n, 0.4), symmetric(n, 2.1));
    let (j, k) = contract::build_jk(&ctx, &pa, &packed).expect("jk");
    assert_bits(
        contract::build_j(&ctx, &pa, &packed).expect("j").as_slice(),
        j.as_slice(),
        "J alone",
    );
    let (ja, ka, jb, kb) = contract::build_jk_pair(&ctx, &pa, &pb, &packed).expect("pair");
    let (jb1, kb1) = contract::build_jk(&ctx, &pb, &packed).expect("jk");
    assert_bits(ja.as_slice(), j.as_slice(), "paired J_a");
    assert_bits(ka.as_slice(), k.as_slice(), "paired K_a");
    assert_bits(jb.as_slice(), jb1.as_slice(), "paired J_b");
    assert_bits(kb.as_slice(), kb1.as_slice(), "paired K_b");
    for a in 0..n {
        for b in 0..n {
            assert_eq!(j.get(a, b).to_bits(), j.get(b, a).to_bits());
            assert_eq!(k.get(a, b).to_bits(), k.get(b, a).to_bits());
        }
    }
    let via = Repulsion::Packed(packed.clone());
    assert_bits(
        via.build_g(&ctx, &pa).expect("g").as_slice(),
        j.axpy(-0.5, &k).expect("g").as_slice(),
        "Repulsion::Packed G",
    );
}

#[test]
fn the_packed_builders_are_bitwise_thread_count_independent() {
    let (_, packed) = both(&water(), "cc-pVDZ");
    let n = packed.n();
    let (pa, free) = (symmetric(n, 0.7), general(n));
    let at = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                let ctx = Ctx::new();
                let (j, k) = contract::build_jk(&ctx, &pa, &packed).expect("jk");
                let g = contract::build_exchange_general(&ctx, &free, &packed).expect("k");
                let full = packed.clone().into_full();
                (j, k, g, full)
            })
    };
    let (j1, k1, g1, f1) = at(1);
    for threads in [2, 3, 8] {
        let (j, k, g, f) = at(threads);
        assert_bits(j.as_slice(), j1.as_slice(), "J");
        assert_bits(k.as_slice(), k1.as_slice(), "K");
        assert_bits(g.as_slice(), g1.as_slice(), "general K");
        assert_bits(&f, &f1, "unpacked array");
    }
    // The packed build itself is thread-count independent too.
    let ctx = Ctx::new();
    let basis = BasisSet::build("cc-pVDZ", &water()).expect("basis");
    let built = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                MdEngine::new()
                    .eri_packed(&ctx, &basis, Screening::default(), Derivative::Value)
                    .expect("packed")
                    .expect("native")
            })
    };
    let one = built(1);
    for threads in [3, 8] {
        assert_bits(built(threads).values(), one.values(), "packed build");
    }
}

#[test]
fn the_builders_refuse_what_the_dense_ones_refuse() {
    let ctx = Ctx::new();
    let (_, packed) = both(&water(), "STO-3G");
    let n = packed.n();
    assert!(contract::build_jk(&ctx, &antisymmetric(n), &packed).is_err());
    assert!(contract::build_j(&ctx, &general(n), &packed).is_err());
    assert!(contract::build_exchange_antisymmetric(&ctx, &symmetric(n, 0.0), &packed).is_err());
    assert!(contract::build_jk(&ctx, &symmetric(n + 1, 0.0), &packed).is_err());
    assert!(PackedEri::from_values(3, vec![0.0; 20]).is_err());
    assert!(PackedEri::pack(2, &[0.0; 15]).is_err());
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(contract::build_jk(&cancelled, &symmetric(n, 0.0), &packed).is_err());
}

/// The kept-integral wrapper reads as the full array whatever it holds, and
/// converts back into the representation it came from.
#[test]
fn the_kept_array_reads_as_the_dense_one() {
    let (dense, packed) = both(&water(), "STO-3G");
    let kept = EriArray::from(packed.clone());
    assert!(kept.as_packed().is_some());
    assert_bits(&kept, &dense, "deref");
    assert!(matches!(
        Repulsion::from(kept.clone()),
        Repulsion::Packed(_)
    ));
    assert_bits(&kept.into_vec(), &dense, "into_vec");
    let full = EriArray::from(dense.clone());
    assert!(full.as_packed().is_none());
    assert!(matches!(Repulsion::from(full), Repulsion::Dense(_)));
    let held = Repulsion::Packed(packed);
    assert_bits(held.as_dense().expect("dense view"), &dense, "as_dense");
    assert!(held.as_packed().is_some() && held.as_fitted().is_none());
    assert!(matches!(
        held.clone().into_exact(),
        Some(EriArray::Packed(_))
    ));
    assert_bits(&held.into_dense().expect("dense"), &dense, "into_dense");
}

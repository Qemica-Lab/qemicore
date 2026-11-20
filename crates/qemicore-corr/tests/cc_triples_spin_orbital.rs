//! `(T)` against the spin-orbital expression, evaluated here.
//!
//! The implementation under test sums a spin-adapted formula over spatial
//! orbitals. This file evaluates the correction a second way that shares no
//! algebra with it: the spin-orbital form of Raghavachari, Trucks, Pople and
//! Head-Gordon as written out in the Crawford group's programming project 6,
//!
//! ```text
//! D t(c)_ijk^abc = P(i/jk) P(a/bc) [ Σ_e t_jk^ae ⟨ei||bc⟩ − Σ_m t_im^bc ⟨ma||jk⟩ ]
//! D t(d)_ijk^abc = P(i/jk) P(a/bc) t_i^a ⟨jk||bc⟩
//! E_(T) = (1/36) Σ_ijkabc t(c)_ijk^abc D_ijk^abc [ t(c)_ijk^abc + t(d)_ijk^abc ]
//! ```
//!
//! with `P(i/jk) f(ijk) = f(ijk) − f(jik) − f(kji)`, antisymmetrised
//! integrals `⟨pq||rs⟩ = ⟨pq|rs⟩ − ⟨pq|sr⟩`, and every index a spin orbital.
//! The spatial amplitudes are expanded into spin-orbital ones, the integrals
//! come straight from the full transformation, and the denominators from the
//! SCF's own orbital energies — so neither the sorted integral blocks, nor
//! the Fock build, nor one permutation of the code under test is reused.
//!
//! It matters because the published water value has two virtual orbitals,
//! where most permutations of three virtual indices coincide. The systems
//! here have three to eight.

mod cc_support;

use cc_support::{Molecular, molecular, molecule, tight};
use qemicore_common::ctx::Ctx;
use qemicore_corr::ao2mo;
use qemicore_corr::cc::{CcsdResult, CcsdSettings, ccsd, triples};
use qemicore_tensor::dense::Matrix;

/// The correction from spin orbitals, restricted to `i<j<k`, `a<b<c`: the
/// summand is symmetric under permutations of either triple and vanishes
/// when two indices coincide, so the restriction absorbs the `1/36`.
fn spin_orbital_triples(ctx: &Ctx, mol: &Molecular, result: &CcsdResult) -> f64 {
    let (o, v, frozen) = (result.active_occupied, result.virtuals, result.frozen_core);
    let n = o + v;
    let nbf = mol.coefficients.rows();
    let mut columns = Vec::with_capacity(nbf * n);
    for p in frozen..mol.nmo() {
        columns.extend_from_slice(mol.coefficients.column(p));
    }
    let active = Matrix::from_col_major(nbf, n, columns).expect("active orbitals");
    let g = ao2mo::full(ctx, &mol.eri, &active).expect("transformation");

    // Spin orbital `2P + σ` over the correlated spatial orbitals `P`;
    // ⟨pq|rs⟩ = (pr|qs) when the spins of p, r and of q, s agree.
    let physicist = |p: usize, q: usize, r: usize, s: usize| -> f64 {
        if p % 2 == r % 2 && q % 2 == s % 2 {
            g[(((p / 2) * n + r / 2) * n + q / 2) * n + s / 2]
        } else {
            0.0
        }
    };
    let anti = |p, q, r, s| physicist(p, q, r, s) - physicist(p, q, s, r);
    // Occupied spin orbital `i` is spin orbital `i`; virtual `a` is `2o + a`.
    let vir = |a: usize| 2 * o + a;

    let t1 = |i: usize, a: usize| -> f64 {
        if i % 2 == a % 2 {
            result.t1[(i / 2) * v + a / 2]
        } else {
            0.0
        }
    };
    let spatial = |i: usize, j: usize, a: usize, b: usize| result.t2[((i * o + j) * v + a) * v + b];
    let t2 = |i: usize, j: usize, a: usize, b: usize| -> f64 {
        let mut value = 0.0;
        if i % 2 == a % 2 && j % 2 == b % 2 {
            value += spatial(i / 2, j / 2, a / 2, b / 2);
        }
        if i % 2 == b % 2 && j % 2 == a % 2 {
            value -= spatial(i / 2, j / 2, b / 2, a / 2);
        }
        value
    };

    let energy_of = |p: usize| mol.orbital_energies[frozen + p / 2];
    let connected = |i: usize, j: usize, k: usize, a: usize, b: usize, c: usize| -> f64 {
        let mut sum = 0.0;
        for e in 0..2 * v {
            sum += t2(j, k, a, e) * anti(vir(e), i, vir(b), vir(c));
        }
        for m in 0..2 * o {
            sum -= t2(i, m, b, c) * anti(m, vir(a), j, k);
        }
        sum
    };
    let disconnected = |i: usize, j: usize, k: usize, a: usize, b: usize, c: usize| -> f64 {
        t1(i, a) * anti(j, k, vir(b), vir(c))
    };
    // P(i/jk) P(a/bc) applied to `f`.
    let permuted = |f: &dyn Fn(usize, usize, usize, usize, usize, usize) -> f64,
                    [i, j, k]: [usize; 3],
                    [a, b, c]: [usize; 3]|
     -> f64 {
        let mut sum = 0.0;
        for (sign_o, [p, q, r]) in [(1.0, [i, j, k]), (-1.0, [j, i, k]), (-1.0, [k, j, i])] {
            for (sign_v, [x, y, z]) in [(1.0, [a, b, c]), (-1.0, [b, a, c]), (-1.0, [c, b, a])] {
                sum += sign_o * sign_v * f(p, q, r, x, y, z);
            }
        }
        sum
    };

    let mut energy = 0.0;
    for i in 0..2 * o {
        for j in i + 1..2 * o {
            for k in j + 1..2 * o {
                for a in 0..2 * v {
                    for b in a + 1..2 * v {
                        for c in b + 1..2 * v {
                            let denominator = energy_of(i) + energy_of(j) + energy_of(k)
                                - energy_of(vir(a))
                                - energy_of(vir(b))
                                - energy_of(vir(c));
                            let dtc = permuted(&connected, [i, j, k], [a, b, c]);
                            let dtd = permuted(&disconnected, [i, j, k], [a, b, c]);
                            energy += dtc * (dtc + dtd) / denominator;
                        }
                    }
                }
            }
        }
    }
    energy
}

fn compare(ctx: &Ctx, name: &str, mol: &Molecular, frozen_core: Option<usize>) -> f64 {
    let settings = CcsdSettings {
        frozen_core,
        ..tight()
    };
    let result = ccsd::run(ctx, &mol.reference(), settings).expect("ccsd");
    let got = triples::run(ctx, &mol.reference(), &result).expect("(T)");
    let want = spin_orbital_triples(ctx, mol, &result);
    println!(
        "{name} frozen {frozen_core:?}: o={} v={} (T) = {:.12e}, spin-adapted - spin-orbital = {:+.2e}",
        result.active_occupied,
        result.virtuals,
        got.correction,
        got.correction - want
    );
    // Not a rounding-level coincidence of two zeros.
    assert!(want < -1e-6, "{name}: {want:e}");
    assert!(
        (got.correction - want).abs() < 1e-12,
        "{name}: {} vs {want}",
        got.correction
    );
    got.correction
}

/// Six hydrogens in a line: three occupied and three virtual orbitals, the
/// smallest case in which `i<j<k` and `a<b<c` can all be distinct.
#[test]
fn a_hydrogen_chain_matches_the_spin_orbital_triples() {
    let ctx = Ctx::new();
    let atoms: Vec<_> = (0..6)
        .map(|n| ("H", [0.0, 0.0, 1.8 * f64::from(n)]))
        .collect();
    let mol = molecular(&ctx, &molecule(&atoms, 0), "STO-3G");
    compare(&ctx, "H6/STO-3G", &mol, None);
}

/// Water in a split-valence basis, all-electron and with the oxygen 1s
/// frozen: eight virtual orbitals, and the frozen-core bookkeeping of the
/// triples checked against an evaluation that does its own.
#[test]
fn water_matches_the_spin_orbital_triples_with_and_without_a_frozen_core() {
    let ctx = Ctx::new();
    let mol = molecular(
        &ctx,
        &molecule(
            &[
                ("O", [0.0, -0.143_225_816_552, 0.0]),
                ("H", [1.638_036_840_407, 1.136_548_822_547, 0.0]),
                ("H", [-1.638_036_840_407, 1.136_548_822_547, 0.0]),
            ],
            0,
        ),
        "6-31G",
    );
    let all = compare(&ctx, "H2O/6-31G", &mol, None);
    let frozen = compare(&ctx, "H2O/6-31G", &mol, Some(1));
    // The core's triples are a percent of the whole (measured: 1.3e-5 of
    // 1.6e-3), present and small.
    let core = (all - frozen).abs();
    assert!(core > 1e-7 && core < 1e-4, "{core:e}");
}

//! The constructed Hubbard block encoding against a Hamiltonian built from
//! fermionic ladder operators (no Pauli strings), on a dense state vector,
//! and its normalisation and gate counts against the cost model.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::float_cmp,
    clippy::needless_range_loop,
    reason = "tiny fixed systems; exact small integers in floating point"
)]

use qemicore_common::{QError, ctx::Ctx};
use qemicore_ops::Complex;
use qemicore_qir::{program::Role, unitary};
use qemicore_resource::hubbard::{
    Lattice,
    block_encoding::{self, Instance},
    qubitization::HubbardQubitization,
};

/// `c†_m` or `c_m` on occupation string `b` with the Jordan–Wigner sign of
/// the occupied modes below `m`.
fn ladder(b: usize, m: usize, create: bool) -> Option<(usize, f64)> {
    if (b >> m & 1 == 1) == create {
        return None;
    }
    let sign = if (b & ((1 << m) - 1)).count_ones().is_multiple_of(2) {
        1.0
    } else {
        -1.0
    };
    Some((b ^ (1 << m), sign))
}

/// The dense Hamiltonian, spin orbital `(i, σ)` at mode `σS + i`.
fn fermionic(instance: &Instance) -> Vec<Vec<f64>> {
    let s = instance.sites;
    let dim = 1 << (2 * s);
    let mut h = vec![vec![0.0; dim]; dim];
    for b in 0..dim {
        for spin in 0..2 {
            for &(i, j) in &instance.bonds {
                for (p, q) in [(spin * s + i, spin * s + j), (spin * s + j, spin * s + i)] {
                    if let Some((b1, s1)) = ladder(b, q, false)
                        && let Some((b2, s2)) = ladder(b1, p, true)
                    {
                        h[b2][b] -= instance.hopping * s1 * s2;
                    }
                }
            }
        }
        for i in 0..s {
            if b >> i & 1 == 1 && b >> (s + i) & 1 == 1 {
                h[b][b] += instance.interaction;
            }
        }
    }
    h
}

/// `(⟨0| ⊗ 1) U (|0⟩ ⊗ 1)` on the system register, column by column.
fn block(ctx: &Ctx, c: &block_encoding::Construction, n: usize) -> Vec<Vec<Complex>> {
    let qubits = c.lowered.layout.qubits();
    let mut out = vec![vec![Complex::ZERO; 1 << n]; 1 << n];
    for j in 0..1 << n {
        let mut state = vec![Complex::ZERO; 1 << qubits];
        state[j] = Complex::real(1.0);
        unitary::apply(ctx, &c.lowered.circuit, &mut state).unwrap();
        for (i, row) in out.iter_mut().enumerate() {
            row[j] = state[i];
        }
    }
    out
}

/// Toffolis of the unary-iteration SELECT over `l` indices, counted from the
/// tree: two per visited internal node below the root.
fn tree_toffolis(l: usize) -> usize {
    let m = l.next_power_of_two().trailing_zeros() as usize;
    (1..m).map(|level| 2 * l.div_ceil(1 << level)).sum()
}

#[test]
fn the_block_is_h_over_lambda_on_the_system_register() {
    let ctx = Ctx::new();
    for instance in [
        Instance::chain(2, 1.0, 4.0).unwrap(),
        Instance::chain(3, 0.7, 2.5).unwrap(),
    ] {
        let n = instance.spin_orbitals();
        let c = block_encoding::run(&ctx, &instance).unwrap();
        assert_eq!(c.lowered.layout.range(Role::System), 0..n);
        // λ is the one-norm of the strings, and 2Bt + Su.
        let lambda = instance.lambda();
        assert!((c.lambda - lambda).abs() < 1e-13 * lambda);
        assert_eq!(c.lambda_formula, lambda);
        let h = fermionic(&instance);
        let u = block(&ctx, &c, n);
        let mut worst = 0.0_f64;
        for i in 0..1 << n {
            for j in 0..1 << n {
                let expected = h[i][j] / lambda;
                worst = worst.max((u[i][j] - Complex::real(expected)).abs());
            }
        }
        assert!(worst < 1e-10, "{} sites: {worst:e}", instance.sites);
    }
}

#[test]
fn counts_are_the_tree_walk_and_are_set_beside_the_cost_model() {
    let ctx = Ctx::new();
    for (sites, bonds) in [(2, 1), (3, 2)] {
        let instance = Instance::chain(sites, 1.0, 4.0).unwrap();
        let c = block_encoding::run(&ctx, &instance).unwrap();
        // 4B + 3S + 1 strings: two per bond and spin, Z↑, Z↓ and Z↑Z↓ per
        // site, and the merged identity.
        let strings = 4 * bonds + 3 * sites + 1;
        assert_eq!(c.strings, strings);
        assert_eq!(c.toffolis, tree_toffolis(strings));
        assert_eq!(c.toffolis as u64, c.lowered.counts.toffoli);
        // The cost model's leading order: 10N T gates, 10N/4 Toffolis.
        let n = instance.spin_orbitals() as f64;
        assert_eq!(c.model_toffolis, 2.5 * n);
        assert!(c.rotations > 0);
    }
    // Dimer: 11 strings, 4 selection qubits, 2(⌈11/2⌉ + ⌈11/4⌉ + ⌈11/8⌉) =
    // 2(6 + 3 + 2) = 22 Toffolis against the model's 10.
    let dimer = block_encoding::run(&ctx, &Instance::chain(2, 1.0, 4.0).unwrap()).unwrap();
    assert_eq!((dimer.strings, dimer.toffolis), (11, 22));
    assert_eq!(dimer.model_toffolis, 10.0);
}

#[test]
fn lambda_of_the_cost_models_lattice_is_its_eq_60() {
    // The 4 × 4 torus, the smallest lattice the cost model takes: the strings
    // are built (32 qubits) but no circuit is lowered.
    for (t, u) in [(1.0, 4.0), (0.3, 2.0)] {
        let torus = Instance::torus(4, t, u).unwrap();
        let h = block_encoding::operator(&torus).unwrap();
        let model = HubbardQubitization {
            lattice: Lattice {
                side: 4,
                hopping: t,
                interaction: u,
            },
        }
        .lambda()
        .unwrap();
        assert!((h.one_norm() - model).abs() < 1e-12 * model);
        assert!((torus.lambda() - model).abs() < 1e-12 * model);
        // 4B + 3S + 1 = 4·32 + 3·16 + 1 strings.
        assert_eq!(h.len(), 177);
    }
}

#[test]
fn malformed_and_oversized_instances_are_refused() {
    let ctx = Ctx::new();
    assert!(matches!(
        Instance::chain(0, 1.0, 1.0),
        Err(QError::InvalidInput { .. })
    ));
    assert!(Instance::chain(2, 0.0, 1.0).is_err());
    assert!(Instance::chain(2, 1.0, f64::NAN).is_err());
    assert!(Instance::torus(2, 1.0, 1.0).is_err());
    let mut repeated = Instance::chain(3, 1.0, 1.0).unwrap();
    repeated.bonds.push((0, 1));
    assert!(block_encoding::run(&ctx, &repeated).is_err());
    let mut outside = Instance::chain(3, 1.0, 1.0).unwrap();
    outside.bonds.push((1, 3));
    assert!(block_encoding::run(&ctx, &outside).is_err());
    // Nine sites: eighteen system qubits, past the lowering ceiling.
    let nine = Instance::chain(9, 1.0, 1.0).unwrap();
    assert!(matches!(
        block_encoding::run(&ctx, &nine),
        Err(QError::Unsupported { .. })
    ));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        block_encoding::run(&cancelled, &Instance::chain(2, 1.0, 1.0).unwrap()),
        Err(QError::Cancelled { .. })
    ));
    let tight = Ctx::new().with_memory_limit(64);
    assert!(matches!(
        block_encoding::run(&tight, &Instance::chain(2, 1.0, 1.0).unwrap()),
        Err(QError::MemoryExceeded { .. })
    ));
}

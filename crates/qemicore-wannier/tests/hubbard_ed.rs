//! Exact diagonalisation of Hubbard clusters against a dense diagonalisation
//! of the whole Fock space written independently in this test crate.
#![allow(clippy::float_cmp, reason = "exact zeros")]

mod dense_fock;

use qemicore_common::{QError, ctx::Ctx};
use qemicore_wannier::{
    ed,
    hubbard::{Bond, Boundary, Cluster, Filling},
};

#[test]
fn the_sector_ground_state_matches_the_dense_fock_space() {
    // With μ = U/2 a bipartite cluster is particle–hole symmetric and its
    // grand-canonical ground state is half filled; with S_z = 0 it lies in
    // the sector (N/2, N/2). The dense spectrum is of H − μN.
    for cluster in [
        Cluster::chain(4, 1.0, 3.0, Boundary::Open).unwrap(),
        Cluster::chain(4, 1.0, 3.0, Boundary::Periodic).unwrap(),
        Cluster::new(
            4,
            &[
                Bond { i: 0, j: 1, t: 1.0 },
                Bond { i: 1, j: 2, t: 0.6 },
                Bond { i: 2, j: 3, t: 1.3 },
            ],
            2.5,
        )
        .unwrap(),
    ] {
        let n = cluster.sites;
        let mu = 0.5 * cluster.u;
        let mut one_body = cluster.hopping_matrix();
        for p in 0..n {
            one_body[p * n + p] = -mu;
        }
        let dense = dense_fock::diagonalise(&one_body, &vec![cluster.u; n]);
        let filling = Filling::half(n).unwrap();
        let exact = ed::run(&Ctx::new(), &cluster, filling).unwrap();
        let shifted = exact.energy - mu * n as f64;
        assert!(
            (shifted - dense.values[0]).abs() < 1e-10,
            "{shifted} vs {}",
            dense.values[0]
        );
        let tolerance = 1e-8;
        let double: f64 = (0..n)
            .map(|p| dense.double_occupancy(p, tolerance))
            .sum::<f64>()
            / n as f64;
        assert!((exact.double_occupancy - double).abs() < 1e-9);
        assert!(exact.residual < 1e-9);
        assert!((exact.kinetic + exact.potential - exact.energy).abs() < 1e-12);
    }
}

#[test]
fn ceilings_memory_cancellation_and_malformed_sectors_are_refused() {
    let ctx = Ctx::new();
    // Twelve sites at half filling: 853 776 states, above the ceiling, refused
    // before any work.
    let big = Cluster::chain(12, 1.0, 4.0, Boundary::Open).unwrap();
    assert!(matches!(
        ed::run(&ctx, &big, Filling::half(12).unwrap()),
        Err(QError::Unsupported { .. })
    ));
    let chain = Cluster::chain(4, 1.0, 4.0, Boundary::Open).unwrap();
    assert!(matches!(
        ed::run(&ctx, &chain, Filling { up: 5, down: 0 }),
        Err(QError::InvalidInput { .. })
    ));
    // Eight sites: 4900 states and up to 600 Krylov vectors, 23.6 MB.
    let ladder = Cluster::rectangle(4, 2, 1.0, 4.0, [Boundary::Open; 2]).unwrap();
    let tight = Ctx::new().with_memory_limit(1 << 20);
    assert!(matches!(
        ed::run(&tight, &ladder, Filling::half(8).unwrap()),
        Err(QError::MemoryExceeded { .. })
    ));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        ed::run(&cancelled, &chain, Filling::half(4).unwrap()),
        Err(QError::Cancelled { .. })
    ));
}

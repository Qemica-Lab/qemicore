//! The classical crossover on the half-filled six-site Hubbard chain: every
//! row present with the error it states, ED reproduced, AFQMC within its
//! error bar of ED, DMFT reported without one, DMRG omitted with its reason.
#![allow(
    clippy::float_cmp,
    reason = "the ED row is the same number divided by six"
)]

use qemicore_common::{QError, ctx::Ctx};
use qemicore_wannier::{
    afqmc,
    crossover::{self, DoubleKind, ErrorKind, Method, Settings},
    ed,
    hubbard::{Bond, Boundary, Cluster, Filling},
};

#[test]
fn the_six_site_chain_is_reported_side_by_side() {
    let chain = Cluster::chain(6, 1.0, 4.0, Boundary::Open).unwrap();
    let settings = Settings {
        afqmc: afqmc::Settings {
            time_step: 0.025,
            equilibration_steps: 400,
            measurement_steps: 1600,
            ..afqmc::Settings::default()
        },
        ..Settings::default()
    };
    let result = crossover::run(&Ctx::new(), &chain, &settings).unwrap();
    println!("{}", result.table());
    let methods: Vec<Method> = result.rows.iter().map(|r| r.method).collect();
    assert_eq!(
        methods,
        [Method::ExactDiagonalisation, Method::Afqmc, Method::Dmft]
    );
    let exact = ed::run(&Ctx::new(), &chain, Filling::half(6).unwrap()).unwrap();
    let [ed_row, qmc, dmft] = &result.rows[..] else {
        panic!("three rows");
    };
    assert_eq!(ed_row.energy_per_site, exact.energy / 6.0);
    assert_eq!(ed_row.energy_error_kind, ErrorKind::Residual);
    assert_eq!(ed_row.double_occupancy_kind, DoubleKind::Exact);
    let sigma = qmc.energy_error.unwrap();
    assert_eq!(qmc.energy_error_kind, ErrorKind::Statistical);
    assert!((qmc.energy_per_site - ed_row.energy_per_site).abs() <= 3.0 * sigma);
    assert_eq!(qmc.double_occupancy_kind, DoubleKind::Mixed);
    assert!(dmft.energy_error.is_none());
    assert_eq!(dmft.energy_error_kind, ErrorKind::None);
    assert!(result.rows.iter().all(|r| !r.cost.is_empty()));
    assert_eq!(result.omitted.len(), 1);
    assert_eq!(result.omitted[0].method, Method::Dmrg);
}

#[test]
fn clusters_outside_the_comparison_are_refused() {
    let ctx = Ctx::new();
    let odd = Cluster::chain(5, 1.0, 4.0, Boundary::Open).unwrap();
    assert!(matches!(
        crossover::run(&ctx, &odd, &Settings::default()),
        Err(QError::InvalidInput { .. })
    ));
    let mut bonds: Vec<Bond> = (0..5)
        .map(|i| Bond {
            i,
            j: i + 1,
            t: 1.0,
        })
        .collect();
    bonds.push(Bond { i: 0, j: 2, t: 1.0 });
    let frustrated = Cluster::new(6, &bonds, 4.0).unwrap();
    assert!(matches!(
        crossover::run(&ctx, &frustrated, &Settings::default()),
        Err(QError::Unsupported { .. })
    ));
}

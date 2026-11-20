//! Shared crystal builders for the integration tests.
#![allow(
    dead_code,
    unreachable_pub,
    reason = "each integration test uses its own part of this module"
)]

use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_pbc::{Crystal, Lattice, Site};

/// Lattice from Cartesian rows in Bohr.
pub fn lattice(vectors: [[f64; 3]; 3]) -> Lattice {
    Lattice::new(vectors.map(|v| v.map(Length::bohr))).unwrap()
}

/// Face-centred-cubic primitive vectors for conventional constant `a` (Bohr).
pub fn fcc(a: f64) -> Lattice {
    let h = 0.5 * a;
    lattice([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]])
}

/// Simple cubic cell.
pub fn cubic(a: f64) -> Lattice {
    lattice([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]])
}

/// A fully periodic crystal from `(Z, fractional)` sites.
pub fn crystal(ctx: &Ctx, lattice: Lattice, sites: &[(u32, [f64; 3])]) -> Crystal {
    Crystal::new(
        ctx,
        lattice,
        [true; 3],
        sites
            .iter()
            .map(|&(z, fractional)| Site { z, fractional })
            .collect(),
    )
    .unwrap()
}

/// Diamond structure of element `z` with conventional constant `a` (Bohr).
pub fn diamond(ctx: &Ctx, z: u32, a: f64) -> Crystal {
    crystal(ctx, fcc(a), &[(z, [0.0; 3]), (z, [0.25; 3])])
}

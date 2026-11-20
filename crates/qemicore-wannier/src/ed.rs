//! Exact diagonalisation of a Hubbard cluster ([`crate::hubbard::Cluster`]) in
//! one sector of fixed `(N↑, N↓)`: the reference the stochastic and
//! approximate solvers of the crossover are measured against.
//!
//! # What is computed
//!
//! The lowest eigenvalue of `H` in the sector by fully reorthogonalised
//! Lanczos (`fock.rs`), and every further eigenstate within
//! [`DEGENERACY_TOLERANCE`] (times the largest of `1`, `|t|` and `|U|`) of
//! it, collected by deflation. Observables are averaged over that manifold
//! with equal weights — the zero-temperature limit of the canonical
//! ensemble — so a degenerate ground state gives a defined number rather
//! than that of whichever member Lanczos happened to find.
//!
//! - the energy, and its split into kinetic `⟨K⟩ = E − U Σ_i ⟨n_i↑n_i↓⟩` and
//!   potential `U Σ_i ⟨n_i↑n_i↓⟩`;
//! - the double occupancy per site and its average over sites;
//! - the Lanczos residual `‖Hψ − Eψ‖`, which bounds the distance from the
//!   reported energy to an eigenvalue of `H` (the Weinstein bound): the
//!   error bar of an exact method is that number, not zero.
//!
//! # Ceilings
//!
//! At most [`MAX_DIMENSION`] states in the sector and
//! [`crate::hubbard::MAX_SITES`] sites, and the Krylov storage
//! `(steps + 3) · dimension · 8` bytes is admitted against the context's
//! memory budget before it is allocated. Both are refused, never truncated.

use qemicore_common::{Result, ctx::Ctx};
use serde::{Deserialize, Serialize};

use crate::{
    fock::{self, Operator, Work},
    hubbard::{Cluster, Filling},
    linear::unsupported,
};

/// Largest sector dimension accepted.
pub const MAX_DIMENSION: usize = 250_000;

/// Eigenvalues within this much (times the energy scale) of the lowest are
/// one degenerate ground state.
pub const DEGENERACY_TOLERANCE: f64 = 1e-8;

/// Largest degenerate manifold collected.
pub const MAX_DEGENERACY: usize = 32;

/// What the diagonalisation cost.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cost {
    /// States in the sector.
    pub dimension: u64,
    /// Nonzero off-diagonal elements of `H` in the sector.
    pub nonzeros: u64,
    /// Applications of `H` to a vector.
    pub matvecs: u64,
    /// Lanczos runs (one per state of the manifold, plus the one that found
    /// nothing below the degeneracy ceiling).
    pub runs: u64,
}

/// The exact ground state of a sector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Exact {
    /// The sector.
    pub filling: Filling,
    /// Lowest eigenvalue of `H` in the sector.
    pub energy: f64,
    /// Number of states in the ground manifold.
    pub degeneracy: usize,
    /// Largest Lanczos residual norm over the manifold, in energy units.
    pub residual: f64,
    /// `⟨K⟩` averaged over the manifold.
    pub kinetic: f64,
    /// `U Σ_i ⟨n_i↑ n_i↓⟩` averaged over the manifold.
    pub potential: f64,
    /// `⟨n_i↑ n_i↓⟩` per site, averaged over the manifold.
    pub site_double_occupancy: Vec<f64>,
    /// The average of [`Exact::site_double_occupancy`] over sites.
    pub double_occupancy: f64,
    /// What it cost.
    pub cost: Cost,
}

fn binomial(n: usize, k: usize) -> u128 {
    let mut out: u128 = 1;
    for i in 0..k {
        out = out * (n - i) as u128 / (i + 1) as u128;
    }
    out
}

/// Dimension of the sector `(N↑, N↓)` on `sites` sites.
#[must_use]
pub fn dimension(sites: usize, filling: Filling) -> u128 {
    if filling.up > sites || filling.down > sites {
        return 0;
    }
    binomial(sites, filling.up) * binomial(sites, filling.down)
}

/// The exact ground state of `cluster` in the sector `filling`.
///
/// # Errors
/// [`qemicore_common::QError::InvalidInput`] for a malformed cluster or
/// filling; [`qemicore_common::QError::Unsupported`] above
/// [`MAX_DIMENSION`] or `crate::fock`'s orbital ceiling;
/// [`qemicore_common::QError::MemoryExceeded`] when the Krylov storage does
/// not fit the budget; [`qemicore_common::QError::Numeric`] when Lanczos does
/// not converge or the manifold exceeds [`MAX_DEGENERACY`];
/// [`qemicore_common::QError::Cancelled`].
pub fn run(ctx: &Ctx, cluster: &Cluster, filling: Filling) -> Result<Exact> {
    cluster.validate()?;
    cluster.check_filling(filling)?;
    let dim = dimension(cluster.sites, filling);
    if dim > MAX_DIMENSION as u128 || cluster.sites > fock::MAX_ORBITALS {
        return Err(unsupported(
            format!(
                "exact diagonalisation of {} sites in sector ({}, {}): {dim} states",
                cluster.sites, filling.up, filling.down
            ),
            "the ceiling is 250000 states and 16 sites; use afqmc::run for larger clusters",
        ));
    }
    let op = Operator {
        orbitals: cluster.sites,
        one_body: cluster.hopping_matrix(),
        hubbard: vec![cluster.u; cluster.sites],
    };
    fock::check(&op)?;
    let mut work = Work::default();
    let tolerance = DEGENERACY_TOLERANCE * op.scale();
    let (energy, manifold) = fock::ground_manifold(
        ctx,
        &op,
        &[(filling.up, filling.down)],
        tolerance,
        MAX_DEGENERACY,
        &mut work,
    )?;
    let mut site = vec![0.0; cluster.sites];
    let mut residual = 0.0_f64;
    let mut count = 0;
    let mut nonzeros = 0;
    for (sector, states) in &manifold {
        nonzeros = sector.nonzeros();
        for state in states {
            ctx.check_cancelled()?;
            residual = residual.max(state.residual);
            for (p, d) in site.iter_mut().enumerate() {
                *d += sector.double_occupancy(&state.vector, p);
            }
            count += 1;
        }
    }
    for d in &mut site {
        *d /= f64::from(u32::try_from(count).unwrap_or(u32::MAX));
    }
    let total: f64 = site.iter().sum();
    let potential = cluster.u * total;
    Ok(Exact {
        filling,
        energy,
        degeneracy: count,
        residual,
        kinetic: energy - potential,
        potential,
        double_occupancy: total / cluster.sites as f64,
        site_double_occupancy: site,
        cost: Cost {
            dimension: u64::try_from(dim).unwrap_or(u64::MAX),
            nonzeros: nonzeros as u64,
            matvecs: work.matvecs,
            runs: work.runs,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hubbard::Boundary;

    #[test]
    fn the_two_site_dimer_matches_its_closed_form() {
        // E₀ = (U − √(U² + 16t²))/2 in the singlet sector (1, 1).
        for u in [0.0, 1.0, 4.0, 10.0] {
            let dimer = Cluster::chain(2, 1.0, u, Boundary::Open).unwrap();
            let exact = run(&Ctx::new(), &dimer, Filling { up: 1, down: 1 }).unwrap();
            let closed = 0.5 * (u - (u * u + 16.0).sqrt());
            assert!((exact.energy - closed).abs() < 1e-12, "U = {u}");
            assert_eq!(exact.degeneracy, 1);
            // ⟨D⟩ = ∂E/∂U / 2 sites, from the closed form.
            let derivative = 0.5 * (1.0 - u / (u * u + 16.0).sqrt());
            assert!((exact.double_occupancy - derivative / 2.0).abs() < 1e-10);
        }
    }

    #[test]
    fn free_fermions_fill_the_lowest_levels_and_degeneracy_is_counted() {
        // Open chain of 5: levels −2 cos(kπ/6). Sector (2, 1).
        let chain = Cluster::chain(5, 1.0, 0.0, Boundary::Open).unwrap();
        let levels: Vec<f64> = (1..=5)
            .map(|k| -2.0 * (std::f64::consts::PI * f64::from(k) / 6.0).cos())
            .collect();
        let exact = run(&Ctx::new(), &chain, Filling { up: 2, down: 1 }).unwrap();
        let free = 2.0 * levels[0] + levels[1];
        assert!((exact.energy - free).abs() < 1e-12);
        // The four-site ring at half filling and U = 0: two electrons per spin
        // in the levels −2, 0, 0, 2, so the zero level holds one electron of
        // each spin in either of two orbitals: four states.
        let ring = Cluster::chain(4, 1.0, 0.0, Boundary::Periodic).unwrap();
        let exact = run(&Ctx::new(), &ring, Filling { up: 2, down: 2 }).unwrap();
        assert!((exact.energy + 4.0).abs() < 1e-12);
        assert_eq!(exact.degeneracy, 4);
    }
}

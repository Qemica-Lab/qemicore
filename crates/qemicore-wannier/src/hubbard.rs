//! Finite Hubbard clusters: the model the classical crossover solvers
//! ([`crate::ed`], [`crate::afqmc`], [`crate::dmft`], [`crate::crossover`])
//! are run on.
//!
//! # The model
//!
//! ```text
//! H = − Σ_{⟨ij⟩σ} t_ij (c†_iσ c_jσ + c†_jσ c_iσ) + U Σ_i n_i↑ n_i↓
//! ```
//!
//! on `sites` sites, with one amplitude `t_ij` per listed bond and one
//! on-site `U` for every site. There is no chemical-potential term: a cluster
//! is solved in a sector of fixed `(N↑, N↓)`, and the energies reported are
//! eigenvalues of exactly this `H`. Energies are in whatever unit `t` and `U`
//! are given in; nothing here converts.
//!
//! The one-body matrix [`Cluster::hopping_matrix`] is `K_ij = −t_ij`, so
//! `H = Σ_σ c†_σ K c_σ + U Σ n↑n↓`. A bond listed twice is refused rather than
//! summed: a duplicated bond is almost always a mistake in building the list,
//! and a periodic chain of two sites, whose two bonds join the same pair, is
//! refused by [`Cluster::chain`] for that reason.
//!
//! # Bipartiteness
//!
//! Half filling on a bipartite cluster is where particle–hole symmetry fixes
//! the chemical potential at `U/2` and where the auxiliary-field sampling of
//! [`crate::afqmc`] is free of a sign problem, so [`Cluster::sublattice`]
//! decides it once, by a breadth-first two-colouring of the bond graph.

use qemicore_common::Result;
use serde::{Deserialize, Serialize};

use crate::linear::invalid;

/// Most sites a cluster may have. Bit strings of one spin are stored in a
/// `u32`, and no solver in this crate approaches this size.
pub const MAX_SITES: usize = 24;

/// Boundary condition of a chain or of each direction of a rectangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Boundary {
    /// No bond across the ends.
    Open,
    /// A bond joining the last site to the first.
    Periodic,
}

/// One bond: sites `i < j` joined by amplitude `t`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Bond {
    /// Lower site index.
    pub i: usize,
    /// Higher site index.
    pub j: usize,
    /// Hopping amplitude `t_ij`; the matrix element is `−t_ij`.
    pub t: f64,
}

/// A Hubbard cluster.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cluster {
    /// Number of sites.
    pub sites: usize,
    /// Bonds, each pair at most once.
    pub bonds: Vec<Bond>,
    /// On-site interaction, the same on every site.
    pub u: f64,
}

/// Electrons of each spin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Filling {
    /// Spin-up electrons.
    pub up: usize,
    /// Spin-down electrons.
    pub down: usize,
}

impl Filling {
    /// `N↑ = N↓ = sites/2`, refused for an odd number of sites.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] when `sites` is odd.
    pub fn half(sites: usize) -> Result<Self> {
        if !sites.is_multiple_of(2) {
            return Err(invalid(
                "hubbard.filling",
                format!("half filling with N↑ = N↓ needs an even number of sites, got {sites}"),
            ));
        }
        Ok(Self {
            up: sites / 2,
            down: sites / 2,
        })
    }
}

impl Cluster {
    /// A cluster from an explicit bond list, validated.
    ///
    /// Bonds are stored with `i < j`; a bond given as `(j, i)` is reordered.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for no sites, more than
    /// [`MAX_SITES`], a site index out of range, a self-bond, a duplicated
    /// pair, or a nonfinite `t` or `U`.
    pub fn new(sites: usize, bonds: &[Bond], u: f64) -> Result<Self> {
        let ordered = bonds
            .iter()
            .map(|b| Bond {
                i: b.i.min(b.j),
                j: b.i.max(b.j),
                t: b.t,
            })
            .collect();
        let cluster = Self {
            sites,
            bonds: ordered,
            u,
        };
        cluster.validate()?;
        Ok(cluster)
    }

    /// A chain of `sites` sites with uniform hopping `t`.
    ///
    /// # Errors
    /// As [`Cluster::new`]; a periodic chain needs at least three sites.
    pub fn chain(sites: usize, t: f64, u: f64, boundary: Boundary) -> Result<Self> {
        if boundary == Boundary::Periodic && sites < 3 {
            return Err(invalid(
                "hubbard.boundary",
                "a periodic chain needs at least three sites; with two the closing bond duplicates the open one",
            ));
        }
        let mut bonds: Vec<Bond> = (0..sites.saturating_sub(1))
            .map(|i| Bond { i, j: i + 1, t })
            .collect();
        if boundary == Boundary::Periodic {
            bonds.push(Bond {
                i: 0,
                j: sites - 1,
                t,
            });
        }
        Self::new(sites, &bonds, u)
    }

    /// An `lx × ly` rectangle with uniform hopping `t`, site `(x, y)` at
    /// index `y·lx + x`. A periodic direction needs at least three sites in
    /// it. A `2 × 2` open rectangle is the four-site ring; a `4 × 2` one is the
    /// two-leg ladder of length four.
    ///
    /// # Errors
    /// As [`Cluster::new`], and for a periodic direction shorter than three.
    pub fn rectangle(
        lx: usize,
        ly: usize,
        t: f64,
        u: f64,
        boundary: [Boundary; 2],
    ) -> Result<Self> {
        for (length, b) in [(lx, boundary[0]), (ly, boundary[1])] {
            if b == Boundary::Periodic && length < 3 {
                return Err(invalid(
                    "hubbard.boundary",
                    "a periodic direction needs at least three sites",
                ));
            }
        }
        let index = |x: usize, y: usize| y * lx + x;
        let mut bonds = Vec::new();
        for y in 0..ly {
            for x in 0..lx {
                if x + 1 < lx {
                    bonds.push(Bond {
                        i: index(x, y),
                        j: index(x + 1, y),
                        t,
                    });
                } else if boundary[0] == Boundary::Periodic {
                    bonds.push(Bond {
                        i: index(0, y),
                        j: index(x, y),
                        t,
                    });
                }
                if y + 1 < ly {
                    bonds.push(Bond {
                        i: index(x, y),
                        j: index(x, y + 1),
                        t,
                    });
                } else if boundary[1] == Boundary::Periodic {
                    bonds.push(Bond {
                        i: index(x, 0),
                        j: index(x, y),
                        t,
                    });
                }
            }
        }
        Self::new(lx * ly, &bonds, u)
    }

    /// Check the invariants [`Cluster::new`] establishes, for a cluster built
    /// or deserialised directly.
    ///
    /// # Errors
    /// As [`Cluster::new`].
    pub fn validate(&self) -> Result<()> {
        if self.sites == 0 || self.sites > MAX_SITES {
            return Err(invalid(
                "hubbard.sites",
                format!("a cluster needs 1 to {MAX_SITES} sites, got {}", self.sites),
            ));
        }
        if !self.u.is_finite() {
            return Err(invalid("hubbard.u", "U must be finite"));
        }
        let mut seen = std::collections::BTreeSet::new();
        for b in &self.bonds {
            if b.i >= b.j || b.j >= self.sites {
                return Err(invalid(
                    "hubbard.bonds",
                    format!(
                        "bond ({}, {}) must join two distinct sites below {} with i < j",
                        b.i, b.j, self.sites
                    ),
                ));
            }
            if !b.t.is_finite() {
                return Err(invalid(
                    "hubbard.bonds",
                    "hopping amplitudes must be finite",
                ));
            }
            if !seen.insert((b.i, b.j)) {
                return Err(invalid(
                    "hubbard.bonds",
                    format!("bond ({}, {}) is listed twice", b.i, b.j),
                ));
            }
        }
        Ok(())
    }

    /// Check a filling against the cluster.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] when either spin holds more
    /// electrons than there are sites.
    pub fn check_filling(&self, filling: Filling) -> Result<()> {
        if filling.up > self.sites || filling.down > self.sites {
            return Err(invalid(
                "hubbard.filling",
                format!(
                    "({}, {}) electrons do not fit on {} sites",
                    filling.up, filling.down, self.sites
                ),
            ));
        }
        Ok(())
    }

    /// The one-body matrix `K_ij = −t_ij`, row-major `sites × sites`,
    /// symmetric, zero on the diagonal.
    #[must_use]
    pub fn hopping_matrix(&self) -> Vec<f64> {
        let n = self.sites;
        let mut k = vec![0.0; n * n];
        for b in &self.bonds {
            k[b.i * n + b.j] = -b.t;
            k[b.j * n + b.i] = -b.t;
        }
        k
    }

    /// The two-colouring `±1` of the sites when the bond graph is bipartite,
    /// `None` when it is not. A bond of zero amplitude still counts as a bond.
    #[must_use]
    pub fn sublattice(&self) -> Option<Vec<i8>> {
        let n = self.sites;
        let mut colour = vec![0_i8; n];
        let mut neighbours = vec![Vec::new(); n];
        for b in &self.bonds {
            neighbours[b.i].push(b.j);
            neighbours[b.j].push(b.i);
        }
        for start in 0..n {
            if colour[start] != 0 {
                continue;
            }
            colour[start] = 1;
            let mut queue = std::collections::VecDeque::from([start]);
            while let Some(site) = queue.pop_front() {
                for &next in &neighbours[site] {
                    if colour[next] == 0 {
                        colour[next] = -colour[site];
                        queue.push_back(next);
                    } else if colour[next] == colour[site] {
                        return None;
                    }
                }
            }
        }
        Some(colour)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builders_produce_the_textbook_bond_graphs() {
        let open = Cluster::chain(4, 1.0, 2.0, Boundary::Open).unwrap();
        assert_eq!(open.bonds.len(), 3);
        let ring = Cluster::chain(4, 1.0, 2.0, Boundary::Periodic).unwrap();
        assert_eq!(ring.bonds.len(), 4);
        // The 2 × 2 open square is the four-site ring, up to labels.
        let square = Cluster::rectangle(2, 2, 1.0, 2.0, [Boundary::Open; 2]).unwrap();
        assert_eq!(square.bonds.len(), 4);
        let ladder = Cluster::rectangle(4, 2, 1.0, 2.0, [Boundary::Open; 2]).unwrap();
        assert_eq!(ladder.bonds.len(), 10);
        assert!(ladder.sublattice().is_some());
        // An odd ring is frustrated.
        let triangle = Cluster::chain(3, 1.0, 0.0, Boundary::Periodic).unwrap();
        assert!(triangle.sublattice().is_none());
    }

    #[test]
    fn malformed_clusters_are_refused() {
        assert!(Cluster::chain(2, 1.0, 1.0, Boundary::Periodic).is_err());
        assert!(Cluster::chain(0, 1.0, 1.0, Boundary::Open).is_err());
        assert!(Cluster::chain(4, f64::NAN, 1.0, Boundary::Open).is_err());
        assert!(Cluster::chain(4, 1.0, f64::INFINITY, Boundary::Open).is_err());
        let twice = [Bond { i: 0, j: 1, t: 1.0 }, Bond { i: 1, j: 0, t: 1.0 }];
        assert!(Cluster::new(2, &twice, 1.0).is_err());
        assert!(Cluster::new(2, &[Bond { i: 0, j: 2, t: 1.0 }], 1.0).is_err());
        assert!(Cluster::new(2, &[Bond { i: 1, j: 1, t: 1.0 }], 1.0).is_err());
        assert!(Filling::half(5).is_err());
        let c = Cluster::chain(2, 1.0, 1.0, Boundary::Open).unwrap();
        assert!(c.check_filling(Filling { up: 3, down: 0 }).is_err());
    }
}

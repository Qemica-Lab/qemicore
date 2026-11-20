//! The string tables and the Hamiltonian product of the direct solver, for
//! code outside it that works in one determinant sector.
//!
//! [`super::solve_roots`] keeps its tables to itself: it builds them, finds
//! its roots and drops them. A simulator of number-conserving circuits holds
//! a vector over the same pairs of strings, moves it with the same single
//! excitations and applies the same Hamiltonian to it many times, so the
//! tables are offered here as two values that outlive one product:
//!
//! - [`SectorSpace`] — the occupation strings of both spins, their addresses
//!   and single-excitation lists, the map between the string-pair layout and
//!   the dense solver's determinant order, and the density contractions;
//! - [`SectorHamiltonian`] — a space with the same-spin matrices of one
//!   Hamiltonian, and its product with a vector.
//!
//! Nothing here is a second implementation: every method forwards to the
//! tables and kernels the direct solver itself uses, so a product through
//! [`SectorHamiltonian::apply`] is bit for bit the one a Davidson iteration
//! makes.
//!
//! # The layout
//!
//! A vector over the sector is row-major over (alpha address, beta address);
//! an address is a string's position among the strings of its spin listed by
//! ascending mask, bit `p` of a mask being orbital `p`. A determinant in
//! this layout is the alpha creation operators, ascending, in front of the
//! beta ones; the dense solver of [`crate::casci`] interleaves them by
//! ascending spin orbital, `2p` alpha and `2p + 1` beta, and
//! [`SectorSpace::visit`] gives the sign between the two for every
//! determinant.
//!
//! # Memory
//!
//! Neither value holds a reservation: [`SectorSpace::bytes`] and
//! [`SectorHamiltonian::bytes`] are what they occupy, for a caller to admit
//! against its budget for as long as it keeps them.

use qemicore_common::{Result, ctx::Ctx};

use super::sigma::{Operator, Tables};
use super::strings::{Space, Strings, phase};
use super::{density, dimension, mebibytes, table_bytes};
use crate::active::ActiveHamiltonian;
use crate::casci::{Sector, invalid, validate};

/// One of the two spins.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spin {
    /// The spin of spin orbitals `2p`.
    Alpha,
    /// The spin of spin orbitals `2p + 1`.
    Beta,
}

/// The single excitations of one string: for entry `i`, the excitation
/// `E_pq` with `q·m + p = operators[i]` carries the string to the string of
/// address `targets[i]` with sign `signs[i]`. The `k (m − k + 1)` entries
/// run over `q` occupied, ascending, then `p` empty or `q` itself.
#[derive(Debug, Clone, Copy)]
pub struct Excitations<'a> {
    /// Addresses of the strings reached.
    pub targets: &'a [u32],
    /// `q·m + p` of each excitation `E_pq`.
    pub operators: &'a [u16],
    /// The signs, `±1`.
    pub signs: &'a [f64],
}

/// The strings of one `(N_α, N_β)` sector over `m` orbitals, with their
/// single-excitation lists.
#[derive(Debug)]
pub struct SectorSpace {
    space: Space,
}

impl SectorSpace {
    /// The strings and excitation lists of `sector` over `orbitals`.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] above 32 orbitals or for
    /// particle counts the orbitals cannot hold;
    /// [`qemicore_common::QError::Unsupported`] above
    /// [`super::MAX_DETERMINANTS`].
    pub fn new(orbitals: usize, sector: Sector) -> Result<Self> {
        dimension(orbitals, sector)?;
        Ok(Self {
            space: Space::new(orbitals, sector, true)?,
        })
    }

    /// Bytes the tables of `sector` over `orbitals` occupy, rounded up to a
    /// mebibyte: per spin (once when both have as many electrons) 4 a string
    /// and 14 an excitation, `k (m − k + 1)` excitations a string.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn bytes(orbitals: usize, sector: Sector) -> Result<u64> {
        dimension(orbitals, sector)?;
        mebibytes(table_bytes(orbitals, sector, false))
    }

    /// Spatial orbitals.
    #[must_use]
    pub fn orbitals(&self) -> usize {
        self.space.orbitals
    }

    /// The particle numbers.
    #[must_use]
    pub fn sector(&self) -> Sector {
        self.space.sector
    }

    /// Determinants in the sector: the length of a vector over it.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.space.dimension()
    }

    /// The occupation masks of one spin, ascending; the index is the
    /// address.
    #[must_use]
    pub fn strings(&self, spin: Spin) -> &[u32] {
        match spin {
            Spin::Alpha => &self.space.alpha().masks,
            Spin::Beta => &self.space.beta().masks,
        }
    }

    /// The address of the string `mask` among the strings with as many
    /// electrons.
    #[must_use]
    pub fn address(mask: u32) -> usize {
        Strings::address(mask)
    }

    /// The single excitations of the string of address `index`.
    ///
    /// # Panics
    /// If `index` is not an address of that spin.
    #[must_use]
    pub fn excitations(&self, spin: Spin, index: usize) -> Excitations<'_> {
        let strings = match spin {
            Spin::Alpha => self.space.alpha(),
            Spin::Beta => self.space.beta(),
        };
        let (targets, operators, signs) = strings.excitations(index);
        Excitations {
            targets,
            operators,
            signs,
        }
    }

    /// Visit every determinant with its index in the string-pair layout,
    /// its position in the dense solver's ascending list, its interleaved
    /// word (bit `2p` alpha, `2p + 1` beta of orbital `p`) and the sign
    /// between the two operator orders, in string-pair order.
    pub fn visit(&self, visit: impl FnMut(usize, usize, u64, f64)) {
        self.space.each(visit);
    }

    /// The string-pair index of the interleaved determinant `word` and the
    /// sign between the two operator orders; `None` for a word that is not
    /// a determinant of the sector.
    #[must_use]
    pub fn locate(&self, word: u64) -> Option<(usize, f64)> {
        let m = self.space.orbitals;
        if m < 32 && word >> (2 * m) != 0 {
            return None;
        }
        let (mut alpha, mut beta) = (0_u32, 0_u32);
        for p in 0..m {
            alpha |= u32::from(word >> (2 * p) & 1 == 1) << p;
            beta |= u32::from(word >> (2 * p + 1) & 1 == 1) << p;
        }
        let sector = self.space.sector;
        if alpha.count_ones() as usize != sector.alpha || beta.count_ones() as usize != sector.beta
        {
            return None;
        }
        let index = Strings::address(alpha) * self.space.beta().len() + Strings::address(beta);
        Some((index, phase(alpha, beta)))
    }

    /// The sector's determinants as the dense solver lists them.
    #[must_use]
    pub fn determinants(&self) -> Vec<u64> {
        self.space.determinants()
    }

    /// A vector in the dense solver's order and phases, in the string-pair
    /// layout.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for a vector that is not
    /// the sector's length.
    pub fn paired(&self, ordered: &[f64]) -> Result<Vec<f64>> {
        self.check(ordered)?;
        Ok(self.space.paired(ordered))
    }

    /// A vector in the string-pair layout, in the dense solver's order and
    /// phases.
    ///
    /// # Errors
    /// As [`Self::paired`].
    pub fn ordered(&self, paired: &[f64]) -> Result<Vec<f64>> {
        self.check(paired)?;
        Ok(self.space.ordered(paired))
    }

    fn check(&self, vector: &[f64]) -> Result<()> {
        if vector.len() == self.dimension() {
            Ok(())
        } else {
            Err(invalid("the vector does not have the sector's length"))
        }
    }

    /// `cᵀ E^σ_qp c` of the real vector `c` (string-pair layout, any norm)
    /// for alpha and beta, each flat `m²` at `p·m + q`: for a unit vector
    /// the density `D[p, q] = ⟨a†_q a_p⟩` of
    /// [`crate::casci::one_particle_density`], row-major. Bitwise
    /// independent of the thread count.
    ///
    /// # Errors
    /// A vector of the wrong length; cancellation.
    pub fn one_body_density(&self, ctx: &Ctx, c: &[f64]) -> Result<[Vec<f64>; 2]> {
        self.check(c)?;
        density::one_body(ctx, &self.space, c)
    }

    /// The spin-summed two-particle contraction of the real vector `c`
    /// (string-pair layout, any norm), flat `m⁴` at
    /// `((t·m + u)·m + v)·m + w`: for a unit vector the density of
    /// [`crate::casscf::two_particle_density`]. Bitwise independent of the
    /// thread count.
    ///
    /// # Errors
    /// A vector of the wrong length; cancellation.
    pub fn two_body_density(&self, ctx: &Ctx, c: &[f64]) -> Result<Vec<f64>> {
        self.check(c)?;
        density::two_body(ctx, &self.space, c)
    }
}

/// One Hamiltonian in one sector, ready to be applied to vectors.
#[derive(Debug)]
pub struct SectorHamiltonian {
    space: SectorSpace,
    tables: Tables,
    /// `(pq|rs)`, the coefficient of `E^α_pq E^β_rs`.
    mixed: Vec<f64>,
    core_energy: f64,
}

impl SectorHamiltonian {
    /// The tables of `h` in `sector`.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for a Hamiltonian
    /// [`crate::casci::run`] refuses or an impossible sector;
    /// [`qemicore_common::QError::Unsupported`] above
    /// [`super::MAX_DETERMINANTS`]; [`qemicore_common::QError::Numeric`] for
    /// a nonfinite matrix element; cancellation.
    pub fn new(ctx: &Ctx, h: &ActiveHamiltonian, sector: Sector) -> Result<Self> {
        ctx.check_cancelled()?;
        validate(ctx, h)?;
        let space = SectorSpace::new(h.one_body.rows(), sector)?;
        let tables = Tables::new(ctx, &space.space, h)?;
        Ok(Self {
            space,
            tables,
            mixed: h.two_body.clone(),
            core_energy: h.core_energy,
        })
    }

    /// Bytes the tables of a Hamiltonian in `sector` over `orbitals`
    /// occupy, rounded up to a mebibyte: the strings and excitation lists of
    /// [`SectorSpace::bytes`], the same-spin matrices at the bound
    /// [`super::workspace_bytes`] admits them at, and `8·m⁴` for the
    /// mixed-spin integrals.
    ///
    /// # Errors
    /// As [`SectorSpace::new`].
    pub fn bytes(orbitals: usize, sector: Sector) -> Result<u64> {
        dimension(orbitals, sector)?;
        let m = orbitals as u128;
        mebibytes(table_bytes(orbitals, sector, true).and_then(|x| x.checked_add(8 * m.pow(4))))
    }

    /// The strings the Hamiltonian acts on.
    #[must_use]
    pub fn space(&self) -> &SectorSpace {
        &self.space
    }

    /// The core energy of the Hamiltonian it was built from, which
    /// [`Self::apply`] does not add.
    #[must_use]
    pub fn core_energy(&self) -> f64 {
        self.core_energy
    }

    /// `out = H c` for the active Hamiltonian (no core energy), both in the
    /// string-pair layout: the product of the direct solver, bitwise
    /// independent of the thread count.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for a vector that is not
    /// the sector's length; cancellation.
    pub fn apply(&self, ctx: &Ctx, c: &[f64], out: &mut [f64]) -> Result<()> {
        self.space.check(c)?;
        self.space.check(out)?;
        Operator::borrowed(&self.space.space, &self.tables, &self.mixed).apply(ctx, c, out)
    }

    /// The diagonal of the active Hamiltonian, in the string-pair layout.
    #[must_use]
    pub fn diagonal(&self) -> Vec<f64> {
        Operator::borrowed(&self.space.space, &self.tables, &self.mixed).diagonal()
    }
}

#[cfg(test)]
mod tests {
    use qemicore_tensor::dense::Matrix;

    use super::*;

    /// Integrals with the symmetries of real orbitals, from a function of
    /// the canonical index.
    fn hamiltonian(m: usize) -> ActiveHamiltonian {
        let pair = |p: usize, q: usize| p.max(q) * (p.max(q) + 1) / 2 + p.min(q);
        let mut one_body = Matrix::square(m);
        let mut two_body = vec![0.0; m.pow(4)];
        for p in 0..m {
            for q in 0..m {
                one_body.set(p, q, (0.3 + 1.7 * pair(p, q) as f64).sin());
                for r in 0..m {
                    for s in 0..m {
                        let (a, b) = (pair(p, q), pair(r, s));
                        two_body[((p * m + q) * m + r) * m + s] =
                            0.4 * (1.1 + 0.9 * pair(a, b) as f64).cos();
                    }
                }
            }
        }
        ActiveHamiltonian {
            one_body,
            two_body,
            core_energy: 0.25,
        }
    }

    /// The held tables give the product the solver exposes, to the bit, and
    /// the layout maps are each other's inverses.
    #[test]
    fn the_shared_product_is_the_solvers_own() {
        let ctx = Ctx::new();
        for (m, alpha, beta) in [(3, 2, 1), (4, 2, 2), (4, 1, 3)] {
            let h = hamiltonian(m);
            let sector = Sector { alpha, beta };
            let held = SectorHamiltonian::new(&ctx, &h, sector).unwrap();
            let space = held.space();
            let d = space.dimension();
            let ordered: Vec<f64> = (0..d).map(|i| (0.7 * i as f64 + 0.2).sin()).collect();
            let paired = space.paired(&ordered).unwrap();
            assert_eq!(space.ordered(&paired).unwrap(), ordered);
            let mut product = vec![0.0; d];
            held.apply(&ctx, &paired, &mut product).unwrap();
            let expected = super::super::hamiltonian_product(&ctx, &h, sector, &ordered).unwrap();
            assert_eq!(space.ordered(&product).unwrap(), expected);
            assert!((held.core_energy() - 0.25).abs() < f64::EPSILON);
            // Every determinant is found where the visit puts it.
            let words = space.determinants();
            space.visit(|index, position, word, sign| {
                assert_eq!(words[position], word);
                assert_eq!(space.locate(word), Some((index, sign)));
            });
            assert_eq!(space.locate(0), None);
            assert_eq!(space.locate(1 << (2 * m)), None);
            // The diagonal is the product's diagonal.
            let diagonal = held.diagonal();
            let mut unit = vec![0.0; d];
            unit[d / 2] = 1.0;
            held.apply(&ctx, &unit, &mut product).unwrap();
            assert!((product[d / 2] - diagonal[d / 2]).abs() < 1e-13);
            assert!(held.apply(&ctx, &unit[1..], &mut product).is_err());
            assert!(
                SectorHamiltonian::bytes(m, sector).unwrap()
                    >= SectorSpace::bytes(m, sector).unwrap()
            );
        }
        assert!(SectorSpace::new(4, Sector { alpha: 5, beta: 0 }).is_err());
    }
}

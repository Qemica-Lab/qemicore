//! The molecule: atoms, charge, multiplicity, and the invariants that must hold
//! before any calculation starts.

use qemicore_common::hash::{ContentHash, content_hash};
use qemicore_common::schema::version::JOB_SCHEMA;
use qemicore_common::{QError, Result};
use serde::{Deserialize, Serialize};

use crate::element;
use crate::geometry::Point;

/// Validate explicit per-atom masses in unified atomic mass units.
///
/// The numerical domain is `1e-6..=1e6` u, not a table of physical isotopes.
/// Equal isotope labels must use exactly equal masses; no mass rounding is done.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for wrong length or out-of-domain masses.
pub fn validate_masses(mol: &Molecule, masses_u: &[f64]) -> Result<()> {
    mol.validate()?;
    if masses_u.len() != mol.atoms.len()
        || masses_u
            .iter()
            .any(|m| !m.is_finite() || !(1e-6..=1e6).contains(m))
    {
        return Err(QError::InvalidInput {
            field: "masses_u".into(),
            message: "provide one finite mass per atom in input order, each in 1e-6..=1e6 u".into(),
        });
    }
    Ok(())
}

/// Resolve tabulated or explicit masses, in unified atomic mass units.
///
/// # Errors
/// Propagates invalid mass arrays and unsupported tabulated elements.
pub fn masses_u(mol: &Molecule, requested: Option<&[f64]>) -> Result<Vec<f64>> {
    if let Some(masses) = requested {
        validate_masses(mol, masses)?;
        Ok(masses.to_vec())
    } else {
        mol.atoms.iter().map(|a| element::mass(a.z)).collect()
    }
}

/// One atom. Position is in Bohr.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Atom {
    /// Atomic number.
    pub z: u32,
    /// Position, in Bohr.
    pub position: Point,
}

impl Atom {
    /// Build from a symbol and a position.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for an unknown element symbol.
    pub fn new(symbol: &str, position: Point) -> Result<Self> {
        // The backstop for every reader at once: a NaN or infinite coordinate
        // passes every comparison on its way into the integrals and comes out
        // the other side as a NaN energy — or worse, as a finite one. The
        // format-specific parsers refuse earlier with a line number; this
        // catches the paths that do not go through a parser at all.
        if ![position.x, position.y, position.z]
            .iter()
            .all(|c| c.is_finite())
        {
            return Err(QError::InvalidInput {
                field: "mol.geom".into(),
                message: format!(
                    "atom {symbol} has a non-finite coordinate ({}, {}, {})",
                    position.x, position.y, position.z
                ),
            });
        }
        Ok(Self {
            z: element::atomic_number(symbol)?,
            position,
        })
    }

    /// The element symbol.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] if `z` is outside the supported range.
    pub fn symbol(&self) -> Result<&'static str> {
        element::symbol(self.z)
    }
}

/// Alpha and beta electron counts.
///
/// Kept as a pair rather than "electrons plus multiplicity" because every
/// open-shell method indexes orbitals by spin, and re-deriving the split at each
/// call site is how the two get out of step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Occupation {
    /// Spin-up electrons; always the larger count.
    pub alpha: usize,
    /// Spin-down electrons.
    pub beta: usize,
}

impl Occupation {
    /// Total electrons.
    #[must_use]
    pub fn total(&self) -> usize {
        self.alpha + self.beta
    }

    /// Singly occupied orbitals, `n_alpha - n_beta`.
    #[must_use]
    pub fn unpaired(&self) -> usize {
        self.alpha - self.beta
    }

    /// Whether every electron is paired.
    #[must_use]
    pub fn is_closed_shell(&self) -> bool {
        self.alpha == self.beta
    }

    /// `S_z`, which for a high-spin determinant is also `S`.
    #[must_use]
    pub fn spin_z(&self) -> f64 {
        self.unpaired() as f64 / 2.0
    }

    /// The exact `<S^2>` for a pure spin state of this multiplicity, `S(S+1)`.
    ///
    /// UHF is compared against this to measure spin contamination; ROHF equals
    /// it by construction.
    #[must_use]
    pub fn exact_s_squared(&self) -> f64 {
        let s = self.spin_z();
        s * (s + 1.0)
    }
}

/// A molecular system.
///
/// Field order here is the serialization order, and serialization feeds the
/// content hash — so reordering fields changes every job's
/// identity. Treat this declaration as append-only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Molecule {
    /// Atoms in input order. Order is significant: it fixes basis-function
    /// ordering, and therefore every matrix index downstream.
    pub atoms: Vec<Atom>,
    /// Total charge.
    pub charge: i32,
    /// Spin multiplicity, `2S + 1`.
    pub multiplicity: u32,
}

impl Molecule {
    /// Build and validate.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] if the system is empty, or if the
    /// electron count and multiplicity are inconsistent.
    pub fn new(atoms: Vec<Atom>, charge: i32, multiplicity: u32) -> Result<Self> {
        let mol = Self {
            atoms,
            charge,
            multiplicity,
        };
        mol.validate()?;
        Ok(mol)
    }

    /// Number of atoms.
    #[must_use]
    pub fn len(&self) -> usize {
        self.atoms.len()
    }

    /// Whether the molecule has no atoms.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.atoms.is_empty()
    }

    /// Sum of nuclear charges.
    #[must_use]
    pub fn nuclear_charge(&self) -> i64 {
        self.atoms.iter().map(|a| i64::from(a.z)).sum()
    }

    /// Electron count.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] if the charge strips more electrons than
    /// the system has.
    pub fn n_electrons(&self) -> Result<u32> {
        let z = self.nuclear_charge();
        let n = z - i64::from(self.charge);
        let electrons = u32::try_from(n).map_err(|_| QError::InvalidInput {
            field: "mol.charge".into(),
            message: format!(
                "charge {} leaves {n} electrons; a molecule cannot have negative electrons",
                self.charge
            ),
        })?;
        // A generosity bound, not a physics claim: even H⁻ barely binds its
        // second electron, so 2Z + 2 is far beyond anything a bound state
        // holds. Without it, `charge = i32::MIN` yielded 2.1 billion electrons
        // — inside u32, past the negative-count check — and the failure
        // surfaced as an incomprehensible allocation attempt deep in the
        // integrals instead of an input error naming the charge.
        if i64::from(electrons) > 2 * z + 2 {
            return Err(QError::InvalidInput {
                field: "mol.charge".into(),
                message: format!(
                    "charge {} implies {electrons} electrons on nuclei totalling \
                     Z = {z}; no bound state holds more than about 2Z electrons",
                    self.charge
                ),
            });
        }
        Ok(electrons)
    }

    /// Doubly occupied orbital count for a closed-shell system.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] if the system is not closed shell.
    pub fn n_occupied_closed_shell(&self) -> Result<usize> {
        let n = self.n_electrons()?;
        if self.multiplicity != 1 || n % 2 != 0 {
            return Err(QError::InvalidInput {
                field: "mol.multiplicity".into(),
                message: format!(
                    "closed-shell RHF needs an even electron count and multiplicity 1; \
                     got {n} electrons with multiplicity {}",
                    self.multiplicity
                ),
            });
        }
        Ok(n as usize / 2)
    }

    /// Alpha and beta electron counts implied by the charge and multiplicity.
    ///
    /// `n_alpha + n_beta = N` and `n_alpha - n_beta = mult - 1`, so
    /// `n_alpha = (N + mult - 1) / 2`. [`Molecule::validate`] has already
    /// checked the parity and range, which is why this cannot fail here.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] if the electron count is unobtainable.
    pub fn occupation(&self) -> Result<Occupation> {
        let n = self.n_electrons()?;
        let unpaired = self.multiplicity - 1;
        // A real check, not a debug_assert: the fields are `pub` and the type
        // derives `Deserialize`, so a molecule can reach here without passing
        // through `new`'s validation — and in release the old assert compiled
        // away, `n - unpaired` wrapped, and the occupation came out as two
        // billion alpha electrons instead of an error.
        if unpaired > n || !(n - unpaired).is_multiple_of(2) {
            return Err(QError::InvalidInput {
                field: "mol.mult".into(),
                message: format!(
                    "multiplicity {} is impossible for {n} electron(s): it needs \
                     {unpaired} unpaired electron(s) and matching parity",
                    self.multiplicity
                ),
            });
        }
        let alpha = u32::midpoint(n, unpaired);
        let beta = n - alpha;
        Ok(Occupation {
            alpha: alpha as usize,
            beta: beta as usize,
        })
    }

    /// Nuclear repulsion energy, in Hartree.
    ///
    /// Summation order is fixed by index pair, so the value is bitwise
    /// reproducible.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] if two atoms occupy the same point.
    pub fn nuclear_repulsion(&self) -> Result<f64> {
        let mut terms = Vec::with_capacity(self.len() * self.len().saturating_sub(1) / 2);
        for i in 0..self.len() {
            for j in 0..i {
                let r = self.atoms[i].position.distance(&self.atoms[j].position);
                if r < 1e-8 {
                    return Err(QError::InvalidInput {
                        field: "mol.geom".into(),
                        message: format!("atoms {j} and {i} are coincident (r = {r:e} bohr)"),
                    });
                }
                terms.push(f64::from(self.atoms[i].z) * f64::from(self.atoms[j].z) / r);
            }
        }
        Ok(qemicore_tensor_free_sum(&terms))
    }

    /// Gradient of the nuclear repulsion energy, in Hartree per Bohr.
    ///
    /// `dE/dR_A = −Σ_{B≠A} Z_A Z_B (R_A − R_B) / |R_A − R_B|³`, which is the one
    /// term of a nuclear gradient that involves no integrals at all — pure
    /// geometry, so it lives here beside the energy it differentiates rather
    /// than in the layer that assembles the rest.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] if two atoms are coincident, matching
    /// [`Molecule::nuclear_repulsion`]: the energy is infinite there and the
    /// gradient undefined, so refusing is the only honest answer.
    pub fn nuclear_repulsion_gradient(&self) -> Result<Vec<[f64; 3]>> {
        let mut out = vec![[0.0; 3]; self.len()];
        for (i, gradient) in out.iter_mut().enumerate() {
            for j in 0..self.atoms.len() {
                if i == j {
                    continue;
                }
                let ri = &self.atoms[i].position;
                let rj = &self.atoms[j].position;
                let r = ri.distance(rj);
                if r < 1e-8 {
                    return Err(QError::InvalidInput {
                        field: "mol.geom".into(),
                        message: format!("atoms {j} and {i} are coincident (r = {r:e} bohr)"),
                    });
                }
                let scale = -f64::from(self.atoms[i].z) * f64::from(self.atoms[j].z) / (r * r * r);
                gradient[0] += scale * (ri.x - rj.x);
                gradient[1] += scale * (ri.y - rj.y);
                gradient[2] += scale * (ri.z - rj.z);
            }
        }
        Ok(out)
    }

    /// Structural sanity checks.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] describing the first violation found.
    pub fn validate(&self) -> Result<()> {
        if self.atoms.is_empty() {
            return Err(QError::InvalidInput {
                field: "mol.geom".into(),
                message: "molecule has no atoms".into(),
            });
        }
        if self.multiplicity == 0 {
            return Err(QError::InvalidInput {
                field: "mol.mult".into(),
                message: "multiplicity is 2S+1 and must be at least 1".into(),
            });
        }
        let n = self.n_electrons()?;

        // Electron count and multiplicity must have compatible parity: an odd
        // electron count cannot be a singlet. Catching this here turns a
        // confusing downstream SCF failure into a clear input error.
        let unpaired = self.multiplicity - 1;
        if n % 2 != unpaired % 2 {
            return Err(QError::InvalidInput {
                field: "mol.mult".into(),
                message: format!(
                    "{n} electrons cannot form multiplicity {} \
                     (parity mismatch: {} unpaired electrons implied)",
                    self.multiplicity, unpaired
                ),
            });
        }
        if u64::from(unpaired) > u64::from(n) {
            return Err(QError::InvalidInput {
                field: "mol.mult".into(),
                message: format!(
                    "multiplicity {} implies {unpaired} unpaired electrons but only {n} exist",
                    self.multiplicity
                ),
            });
        }
        Ok(())
    }

    /// Content hash of the molecule, the identity used by the result store and
    /// campaign deduplication.
    ///
    /// # Errors
    /// Returns [`QError::Internal`] if serialization fails.
    pub fn content_hash(&self) -> Result<ContentHash> {
        content_hash(self, JOB_SCHEMA)
    }

    /// Formula with carbon first, then hydrogen, then the rest by symbol, e.g.
    /// `C2H6O`, `H2O`.
    ///
    /// This is Hill notation when carbon is present. Without carbon, Hill sorts
    /// hydrogen alphabetically with everything else (`ClH`, `B2H6`); hydrogen
    /// still leads here (`HCl`, `H6B2`). The string is stored in plan and result
    /// documents and filtered on by queries, so the order is kept as written.
    #[must_use]
    pub fn formula(&self) -> String {
        let mut counts: std::collections::BTreeMap<u32, usize> = std::collections::BTreeMap::new();
        for atom in &self.atoms {
            *counts.entry(atom.z).or_default() += 1;
        }
        // C first, then H, then the rest alphabetically; H leads even without C.
        let carbon = 6;
        let hydrogen = 1;
        let mut parts = Vec::new();
        let push = |z: u32, n: usize, parts: &mut Vec<String>| {
            let sym = element::symbol(z).unwrap_or("X");
            parts.push(if n == 1 {
                sym.to_string()
            } else {
                format!("{sym}{n}")
            });
        };
        if let Some(&n) = counts.get(&carbon) {
            push(carbon, n, &mut parts);
        }
        if let Some(&n) = counts.get(&hydrogen) {
            push(hydrogen, n, &mut parts);
        }
        let mut rest: Vec<(&'static str, usize)> = counts
            .iter()
            .filter(|(z, _)| **z != carbon && **z != hydrogen)
            .map(|(z, n)| (element::symbol(*z).unwrap_or("X"), *n))
            .collect();
        rest.sort_unstable();
        for (sym, n) in rest {
            parts.push(if n == 1 {
                sym.to_string()
            } else {
                format!("{sym}{n}")
            });
        }
        parts.concat()
    }
}

/// Index-ordered sum. `qemicore-mol` sits below `qemicore-tensor` in the DAG, so
/// it cannot call `reduce::sum`; the ordering discipline still applies.
fn qemicore_tensor_free_sum(values: &[f64]) -> f64 {
    let mut acc = 0.0;
    for &v in values {
        acc += v;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h2() -> Molecule {
        Molecule::new(
            vec![
                Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H"),
                Atom::new("H", Point::bohr(0.0, 0.0, 1.4)).expect("H"),
            ],
            0,
            1,
        )
        .expect("h2")
    }

    #[test]
    fn h2_has_two_electrons_and_one_occupied_orbital() {
        let m = h2();
        assert_eq!(m.n_electrons().expect("n"), 2);
        assert_eq!(m.n_occupied_closed_shell().expect("occ"), 1);
    }

    #[test]
    fn nuclear_repulsion_matches_hand_computation() {
        // Two protons 1.4 bohr apart: 1*1/1.4 = 0.714285714... Ha
        let e = h2().nuclear_repulsion().expect("vnn");
        assert!((e - 1.0 / 1.4).abs() < 1e-12, "got {e}");
    }

    #[test]
    fn odd_electron_count_cannot_be_a_singlet() {
        let err = Molecule::new(
            vec![Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H")],
            0,
            1,
        )
        .expect_err("parity mismatch must be rejected");
        assert_eq!(err.code(), "INVALID_INPUT");
    }

    #[test]
    fn odd_electron_count_may_be_a_doublet() {
        Molecule::new(
            vec![Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H")],
            0,
            2,
        )
        .expect("H atom doublet is valid");
    }

    #[test]
    fn overstripping_electrons_is_rejected() {
        let err = Molecule::new(
            vec![Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H")],
            5,
            1,
        )
        .expect_err("must reject");
        assert_eq!(err.code(), "INVALID_INPUT");
    }

    #[test]
    fn coincident_atoms_are_rejected() {
        let m = Molecule {
            atoms: vec![
                Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H"),
                Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H"),
            ],
            charge: 0,
            multiplicity: 1,
        };
        assert_eq!(
            m.nuclear_repulsion().expect_err("must reject").code(),
            "INVALID_INPUT"
        );
    }

    #[test]
    fn formula_uses_hill_notation() {
        assert_eq!(h2().formula(), "H2");
        let water = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::bohr(0.0, 1.4, 0.0)).expect("H"),
                Atom::new("H", Point::bohr(0.0, -1.4, 0.0)).expect("H"),
            ],
            0,
            1,
        )
        .expect("water");
        assert_eq!(water.formula(), "H2O");
    }

    #[test]
    fn identical_molecules_hash_identically() {
        assert_eq!(
            h2().content_hash().expect("a"),
            h2().content_hash().expect("b")
        );
    }

    #[test]
    fn geometry_change_changes_the_hash() {
        let mut moved = h2();
        moved.atoms[1].position.z = 1.5;
        assert_ne!(
            h2().content_hash().expect("a"),
            moved.content_hash().expect("b")
        );
    }

    /// Invariants hold even when construction is bypassed.
    ///
    /// The fields are `pub` and the type derives `Deserialize`, so a molecule
    /// can exist that `new` would have refused. `occupation` used to
    /// `debug_assert` those invariants — absent in release, where the
    /// subtraction wrapped and produced two billion alpha electrons.
    #[test]
    fn a_bypassed_invariant_is_an_error_not_a_wrap() {
        let mut m = h2();
        m.multiplicity = 4; // 3 unpaired electrons out of 2
        let err = m.occupation().expect_err("impossible multiplicity");
        assert_eq!(err.code(), "INVALID_INPUT");
        assert!(err.to_string().contains("multiplicity 4"), "{err}");
    }

    /// An absurd charge is refused by name, not honoured with a few billion
    /// electrons.
    #[test]
    fn an_absurd_charge_is_refused() {
        let mut m = h2();
        m.charge = i32::MIN;
        let err = m.n_electrons().expect_err("2.1 billion electrons on H2");
        assert_eq!(err.code(), "INVALID_INPUT");
        assert!(err.to_string().contains("bound state"), "{err}");
    }
}

//! Structure sanity checks.
//!
//! The invariants themselves live on [`crate::molecule::Molecule::validate`], so
//! they run on construction and cannot be bypassed by building a molecule
//! another way. This module holds checks that are advisory rather than
//! structural: a molecule can fail all of them and still be a perfectly legal
//! input that someone means to run — a transition state has stretched bonds, a
//! van der Waals dimer has contacts a bonded picture would call impossible.
//! Refusing those would make the code wrong. Saying nothing about a geometry
//! that is almost certainly a units error would also make it wrong, in the more
//! expensive direction (a suspicious input is always surfaced,
//! never silently accepted).
//!
//! So [`check`] returns findings and cannot fail. It has no `Result` in its
//! signature at all, which is the enforcement mechanism: there is no way for a
//! caller to accidentally promote an advisory finding into an error, and no way
//! for a future edit here to start rejecting geometries.
//!
//! ## No warning channel exists yet
//!
//! [`qemicore_common::ctx::Ctx`] carries cancellation, progress and a memory
//! budget, but no warning sink; warnings are collected by the caller into
//! [`qemicore_common::schema::result::CalcResult::warnings`], as
//! `crates/qemicore-workflow/src/execute.rs` does today. This module therefore returns
//! [`Finding`] values and offers [`Finding::to_warning`] so the caller can push
//! them into whatever channel it owns. When a sink is added to `Ctx`, the
//! conversion moves and nothing here changes.
//!
//! ## Covalent radii are not shipped here
//!
//! Both checks below need covalent radii, and this crate has none:
//! [`crate::element`] carries symbols and masses only. Radii are published data
//! and must be vendored from a cited source with the citation next to the
//! numbers — inventing them would produce a check that looks like it works and
//! flags the wrong structures. [`CovalentRadii`] is therefore supplied by the
//! caller, and a molecule containing an element the caller has no radius for
//! produces a [`Finding::RadiusUnavailable`] rather than a silently skipped
//! check. Passing [`CovalentRadii::none`] degrades [`check`] to the checks that
//! need no data, and says so in its output.

use std::collections::BTreeMap;

use qemicore_common::error::{Severity, Warning};
use qemicore_common::units::Length;
use qemicore_common::{QError, Result};

use crate::molecule::Molecule;

/// Covalent radii, in Bohr, indexed by atomic number.
///
/// `BTreeMap` and not an array: the caller's table is expected to be partial
/// (a vendored source may stop at some element, and this crate's own element
/// table stops at neon), and iteration order feeds error messages, which must
/// not depend on a hash seed.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CovalentRadii {
    bohr: BTreeMap<u32, f64>,
}

impl CovalentRadii {
    /// An empty table. [`check`] still runs the checks that need no radii and
    /// reports the ones it could not run.
    #[must_use]
    pub fn none() -> Self {
        Self::default()
    }

    /// Build from `(atomic number, radius in Angstrom)` pairs.
    ///
    /// Angstrom because every published table is in Angstrom, and transcribing a
    /// table is where a units slip happens; conversion belongs at this boundary
    /// and nowhere later.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for a non-positive or non-finite radius,
    /// or a repeated atomic number. A duplicate is not resolved by "last wins":
    /// which row of a transcribed table survived would be invisible.
    pub fn from_angstrom(entries: &[(u32, f64)]) -> Result<Self> {
        let mut bohr = BTreeMap::new();
        for (z, radius) in entries {
            if !radius.is_finite() || *radius <= 0.0 {
                return Err(QError::InvalidInput {
                    field: "mol.radii".into(),
                    message: format!("covalent radius for Z={z} is {radius}; must be positive"),
                });
            }
            if bohr
                .insert(*z, Length::angstrom(*radius).as_bohr())
                .is_some()
            {
                return Err(QError::InvalidInput {
                    field: "mol.radii".into(),
                    message: format!("covalent radius for Z={z} is given twice"),
                });
            }
        }
        Ok(Self { bohr })
    }

    /// Radius in Bohr, if the table has one.
    #[must_use]
    pub fn get(&self, z: u32) -> Option<f64> {
        self.bohr.get(&z).copied()
    }
}

/// Thresholds for [`check`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Policy {
    /// A pair closer than this fraction of the sum of covalent radii is
    /// reported. Must sit well below 1: multiple bonds are appreciably shorter
    /// than the sum of *single*-bond radii, and flagging every triple bond in
    /// the input would train the reader to ignore the channel.
    pub close_contact_fraction: f64,
    /// A pair closer than this fraction of the sum of covalent radii counts as
    /// bonded for the coordination check.
    pub bond_fraction: f64,
    /// Absolute floor, in Bohr, applied with no radii at all.
    ///
    /// This exists to catch the two mechanical failures that no chemical
    /// threshold catches: the same atom listed twice, and a geometry in
    /// Angstrom read as Bohr (or the reverse), which compresses everything by
    /// 1.89. Both put nuclei far inside any real bond — the shortest of which,
    /// H-H, is near 1.4 Bohr. The floor is set at 0.5 Bohr rather than close to
    /// 1.4 so that it stays a statement about impossibility rather than about
    /// chemistry; the fraction rule above is what handles chemistry.
    pub absolute_floor_bohr: f64,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            close_contact_fraction: 0.7,
            bond_fraction: 1.2,
            absolute_floor_bohr: 0.5,
        }
    }
}

/// One advisory observation about a geometry. Never an error.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Finding {
    /// Two nuclei are closer than any bond between those elements should be.
    CloseContact {
        /// Index of the first atom, always the smaller.
        i: usize,
        /// Index of the second atom.
        j: usize,
        /// Separation, in Bohr.
        distance_bohr: f64,
        /// The threshold it fell below, in Bohr.
        threshold_bohr: f64,
    },
    /// An atom has more close neighbours than its valence shell can bond to.
    Overcoordinated {
        /// Index of the atom.
        atom: usize,
        /// Its atomic number.
        z: u32,
        /// Neighbours found within the bonding cutoff.
        neighbours: usize,
        /// Upper bound on two-centre bonds for this element.
        limit: usize,
    },
    /// A check could not run because the caller's radii table has no entry for
    /// this element. Reported rather than skipped: a check that quietly did not
    /// run is indistinguishable from a check that passed.
    RadiusUnavailable {
        /// Atomic number with no radius.
        z: u32,
        /// How many atoms of that element are in the molecule.
        atoms: usize,
    },
}

impl Finding {
    /// Stable identifier, in the same namespace as [`QError::code`].
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::CloseContact { .. } => "GEOM_CLOSE_CONTACT",
            Self::Overcoordinated { .. } => "GEOM_VALENCE",
            Self::RadiusUnavailable { .. } => "GEOM_CHECK_DEGRADED",
        }
    }

    /// Human-readable detail. Indices are one-based, matching how the same
    /// atoms are numbered in every structure file this crate reads.
    #[must_use]
    pub fn message(&self) -> String {
        match self {
            Self::CloseContact {
                i,
                j,
                distance_bohr,
                threshold_bohr,
            } => format!(
                "atoms {} and {} are {:.4} bohr apart, below the {:.4} bohr contact \
                 threshold; check the geometry's units",
                i + 1,
                j + 1,
                distance_bohr,
                threshold_bohr
            ),
            Self::Overcoordinated {
                atom,
                z,
                neighbours,
                limit,
            } => format!(
                "atom {} (Z={z}) has {neighbours} neighbours within bonding distance, \
                 more than the {limit} two-centre bonds its valence shell can form",
                atom + 1
            ),
            Self::RadiusUnavailable { z, atoms } => format!(
                "no covalent radius supplied for Z={z} ({atoms} atom(s)); close-contact \
                 and valence checks were not run for them"
            ),
        }
    }

    /// Render as a [`Warning`] for the caller's warning channel.
    ///
    /// Always [`Severity::Warning`]: nothing this module produces may fail a job.
    #[must_use]
    pub fn to_warning(&self, stage: &str) -> Warning {
        Warning {
            code: self.code().to_string(),
            severity: Severity::Warning,
            stage: stage.to_string(),
            message: self.message(),
        }
    }
}

/// Run the advisory checks.
///
/// Cannot fail, by construction — see the module documentation. Findings come
/// back in a fixed order (contacts by atom index, then coordination by atom
/// index, then missing radii by atomic number) so that two runs on the same
/// molecule produce byte-identical output.
///
/// Cost is `O(N^2)` in the atom count, with no neighbour list. That is the right
/// trade for small systems and would need revisiting for systems large enough to
/// notice; the check runs once per job, not once per SCF iteration.
#[must_use]
pub fn check(mol: &Molecule, radii: &CovalentRadii, policy: &Policy) -> Vec<Finding> {
    let mut findings = Vec::new();
    let mut neighbours = vec![0_usize; mol.len()];

    for i in 0..mol.len() {
        for j in 0..i {
            let d = mol.atoms[i].position.distance(&mol.atoms[j].position);
            let sum = radii
                .get(mol.atoms[i].z)
                .zip(radii.get(mol.atoms[j].z))
                .map(|(a, b)| a + b);
            // With no radii for the pair the absolute floor is all there is; with
            // radii, take whichever threshold is larger so the floor still bites
            // on a pair of very small atoms.
            let threshold = sum.map_or(policy.absolute_floor_bohr, |s| {
                (s * policy.close_contact_fraction).max(policy.absolute_floor_bohr)
            });
            if d < threshold {
                findings.push(Finding::CloseContact {
                    i: j,
                    j: i,
                    distance_bohr: d,
                    threshold_bohr: threshold,
                });
            }
            if sum.is_some_and(|s| d < s * policy.bond_fraction) {
                neighbours[i] += 1;
                neighbours[j] += 1;
            }
        }
    }

    for (atom, count) in neighbours.iter().enumerate() {
        let z = mol.atoms[atom].z;
        if let Some(limit) = max_two_centre_bonds(z)
            && *count > limit
        {
            findings.push(Finding::Overcoordinated {
                atom,
                z,
                neighbours: *count,
                limit,
            });
        }
    }
    findings.extend(missing_radii(mol, radii));
    findings
}

/// Convenience wrapper for a caller that already has a warning channel.
#[must_use]
pub fn warnings(
    mol: &Molecule,
    radii: &CovalentRadii,
    policy: &Policy,
    stage: &str,
) -> Vec<Warning> {
    check(mol, radii, policy)
        .iter()
        .map(|f| f.to_warning(stage))
        .collect()
}

/// Upper bound on the number of two-centre bonds an atom of this element can
/// form, derived rather than tabulated: it is the number of valence orbitals.
///
/// Hydrogen and helium have one (1s), so at most one bond. Everything in period
/// 2 has four (2s and three 2p) — the octet rule stated as an orbital count.
/// This is deliberately the loosest possible bound, so a report means the
/// geometry is impossible under *any* bonding picture, not merely unusual.
/// Beyond neon the bound stops being derivable this way, and that day has
/// arrived: [`crate::element`] now reaches radon. Period 3 has four valence
/// orbitals too, but `PCl5` and `SF6` exist, so an orbital count is no longer
/// even a loose bound — d participation and hypervalency put real molecules
/// above it. Periods 4-6 add the transition metals and lanthanides, whose
/// coordination numbers run to eight and beyond. Returning `None` for
/// `Na`–`Rn` means the valence
/// check simply goes quiet there rather than producing confident nonsense
/// about ordinary phosphorus, sulfur or metal chemistry. A real bound past neon
/// needs a source, not a derivation.
fn max_two_centre_bonds(z: u32) -> Option<usize> {
    match z {
        1..=2 => Some(1),
        3..=10 => Some(4),
        _ => None,
    }
}

fn missing_radii(mol: &Molecule, radii: &CovalentRadii) -> Vec<Finding> {
    let mut counts: BTreeMap<u32, usize> = BTreeMap::new();
    for atom in &mol.atoms {
        if radii.get(atom.z).is_none() {
            *counts.entry(atom.z).or_default() += 1;
        }
    }
    counts
        .into_iter()
        .map(|(z, atoms)| Finding::RadiusUnavailable { z, atoms })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Point;
    use crate::molecule::Atom;

    /// Deliberately synthetic radii: 1 Angstrom for hydrogen, 2 for carbon.
    ///
    /// Real values would make every expected number in these tests a quantity
    /// copied out of a table, and would test the table rather than the check.
    /// With these, the thresholds are exact by arithmetic: an H-H contact fires
    /// below `0.7 * 2 = 1.4` Angstrom and a C-H one below `0.7 * 3 = 2.1`.
    fn radii() -> CovalentRadii {
        CovalentRadii::from_angstrom(&[(1, 1.0), (6, 2.0)]).expect("synthetic radii")
    }

    fn molecule(atoms: &[(&str, f64)], multiplicity: u32) -> Molecule {
        // A chain along z, so a stated separation is the separation.
        let built: Vec<Atom> = atoms
            .iter()
            .map(|(symbol, z)| Atom::new(symbol, Point::angstrom(0.0, 0.0, *z)).expect("element"))
            .collect();
        Molecule::new(built, 0, multiplicity).expect("molecule")
    }

    #[test]
    fn a_pair_just_inside_the_threshold_is_reported_and_one_just_outside_is_not() {
        let policy = Policy::default();
        // Threshold is 1.4 Angstrom exactly for this pair.
        let close = molecule(&[("H", 0.0), ("H", 1.39)], 1);
        let far = molecule(&[("H", 0.0), ("H", 1.41)], 1);
        let reported = check(&close, &radii(), &policy);
        assert_eq!(reported.len(), 1, "{reported:?}");
        assert!(matches!(
            reported[0],
            Finding::CloseContact { i: 0, j: 1, .. }
        ));
        // The negative control: the same code path, 0.02 Angstrom further out.
        assert!(check(&far, &radii(), &policy).is_empty());
    }

    /// The reported distance and threshold must be the real ones, in Bohr —
    /// a message quoting Angstrom while claiming Bohr is the kind of wrong that
    /// a "did it fire?" test misses entirely.
    #[test]
    fn the_reported_numbers_are_in_bohr() {
        let mol = molecule(&[("H", 0.0), ("H", 1.0)], 1);
        let found = check(&mol, &radii(), &Policy::default());
        let Finding::CloseContact {
            distance_bohr,
            threshold_bohr,
            ..
        } = found[0]
        else {
            panic!("expected a close contact, got {found:?}");
        };
        assert!((distance_bohr - Length::angstrom(1.0).as_bohr()).abs() < 1e-12);
        assert!((threshold_bohr - Length::angstrom(1.4).as_bohr()).abs() < 1e-12);
    }

    /// The units-error case the absolute floor exists for: a geometry written in
    /// Angstrom and declared in Bohr shrinks by 1.89, which for a short bond
    /// lands under 0.5 Bohr.
    #[test]
    fn the_absolute_floor_fires_with_no_radii_at_all() {
        let mol = Molecule::new(
            vec![
                Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H"),
                Atom::new("H", Point::bohr(0.0, 0.0, 0.4)).expect("H"),
            ],
            0,
            1,
        )
        .expect("compressed h2");
        let found = check(&mol, &CovalentRadii::none(), &Policy::default());
        assert!(
            found
                .iter()
                .any(|f| matches!(f, Finding::CloseContact { .. })),
            "{found:?}"
        );
        // ... and a normal H2 at 1.4 Bohr is not flagged by the floor, so the
        // floor is not simply flagging everything.
        let normal = Molecule::new(
            vec![
                Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H"),
                Atom::new("H", Point::bohr(0.0, 0.0, 1.4)).expect("H"),
            ],
            0,
            1,
        )
        .expect("h2");
        assert!(
            !check(&normal, &CovalentRadii::none(), &Policy::default())
                .iter()
                .any(|f| matches!(f, Finding::CloseContact { .. }))
        );
    }

    /// A missing radius must be visible. Without this the caller cannot tell
    /// "geometry is fine" from "no check ran".
    #[test]
    fn a_missing_radius_is_reported_rather_than_skipped() {
        let mol = molecule(&[("O", 0.0), ("H", 3.0), ("H", 6.0)], 1);
        let found = check(&mol, &radii(), &Policy::default());
        assert_eq!(
            found,
            vec![Finding::RadiusUnavailable { z: 8, atoms: 1 }],
            "oxygen is absent from the synthetic table"
        );
        assert_eq!(found[0].code(), "GEOM_CHECK_DEGRADED");
    }

    /// Five hydrogens around one carbon: no bonding picture supports it, whereas
    /// four is methane and must stay silent.
    #[test]
    fn a_carbon_with_five_close_neighbours_is_flagged_but_four_is_not() {
        // C-H counts as bonded below 1.2 * 3.0 = 3.6 Angstrom and as a close
        // contact below 0.7 * 3.0 = 2.1, so 3.0 is bonded without being a
        // contact; the H-H pairs are 4.24 apart, outside both H-H cutoffs.
        let offsets: [(f64, f64, f64); 5] = [
            (3.0, 0.0, 0.0),
            (-3.0, 0.0, 0.0),
            (0.0, 3.0, 0.0),
            (0.0, -3.0, 0.0),
            (0.0, 0.0, 3.0),
        ];
        let build = |n: usize, multiplicity: u32| {
            let mut atoms = vec![Atom::new("C", Point::angstrom(0.0, 0.0, 0.0)).expect("C")];
            for (x, y, z) in offsets.iter().take(n) {
                atoms.push(Atom::new("H", Point::angstrom(*x, *y, *z)).expect("H"));
            }
            Molecule::new(atoms, 0, multiplicity).expect("molecule")
        };
        let five = check(&build(5, 2), &radii(), &Policy::default());
        assert_eq!(
            five,
            vec![Finding::Overcoordinated {
                atom: 0,
                z: 6,
                neighbours: 5,
                limit: 4,
            }],
            "{five:?}"
        );
        assert!(
            check(&build(4, 1), &radii(), &Policy::default()).is_empty(),
            "four neighbours is methane"
        );
    }

    /// Hydrogen's bound is one, not four — the check must distinguish the two
    /// periods rather than applying a single number everywhere.
    #[test]
    fn hydrogen_is_limited_to_one_bond() {
        let mol = molecule(&[("H", 0.0), ("H", 2.0), ("H", 4.0)], 2);
        let found = check(&mol, &radii(), &Policy::default());
        // The middle hydrogen has two neighbours within 1.2 * 2.0 = 2.4 A.
        assert!(
            found.iter().any(|f| matches!(
                f,
                Finding::Overcoordinated {
                    atom: 1,
                    neighbours: 2,
                    limit: 1,
                    ..
                }
            )),
            "{found:?}"
        );
    }

    #[test]
    fn a_reasonable_molecule_produces_nothing() {
        let mol = molecule(&[("C", 0.0), ("H", 4.0), ("H", 8.0)], 1);
        assert!(check(&mol, &radii(), &Policy::default()).is_empty());
    }

    /// Findings are ordered by construction, not by whatever order the pairs
    /// happen to be visited in.
    #[test]
    fn findings_come_back_in_a_fixed_order() {
        let mol = molecule(&[("H", 0.0), ("H", 0.5), ("H", 1.0)], 2);
        let found = check(&mol, &radii(), &Policy::default());
        let pairs: Vec<(usize, usize)> = found
            .iter()
            .filter_map(|f| match f {
                Finding::CloseContact { i, j, .. } => Some((*i, *j)),
                _ => None,
            })
            .collect();
        assert_eq!(pairs, vec![(0, 1), (0, 2), (1, 2)]);
        assert_eq!(found, check(&mol, &radii(), &Policy::default()));
    }

    #[test]
    fn findings_convert_to_warnings_that_never_fail_a_job() {
        let mol = molecule(&[("H", 0.0), ("H", 0.5)], 1);
        let produced = warnings(&mol, &radii(), &Policy::default(), "input/geometry");
        assert!(!produced.is_empty());
        for warning in &produced {
            assert_eq!(warning.severity, Severity::Warning);
            assert_eq!(warning.stage, "input/geometry");
            assert!(warning.code.starts_with("GEOM_"));
        }
    }

    #[test]
    fn a_bad_radius_table_is_rejected_at_construction() {
        assert_eq!(
            CovalentRadii::from_angstrom(&[(6, 0.0)])
                .expect_err("zero radius")
                .code(),
            "INVALID_INPUT"
        );
        assert!(
            CovalentRadii::from_angstrom(&[(6, 0.76), (6, 0.77)]).is_err(),
            "a repeated element must not silently take one of the two rows"
        );
    }
}

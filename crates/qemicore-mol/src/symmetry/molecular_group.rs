//! The complete Schoenflies classification of a molecular point group.
//!
//! # Why this is a second type
//!
//! [`super::point_group::PointGroup`] is not "the point group" — it is the
//! largest **abelian** group with a character table this crate carries, which is
//! `D2h` and its seven subgroups. That restriction is not arbitrary: those are
//! exactly the groups whose irreps are all one-dimensional, so a character is an
//! `i8` and a projector is a signed sum. `C3v` has a two-dimensional irrep and
//! nothing about that machinery survives contact with it.
//!
//! But a molecule's actual group is a fact about the molecule, and reporting
//! ammonia as `Cs` because that is the largest abelian subgroup we can do
//! representation theory with is reporting the tool rather than the chemistry.
//! Worse, it is *load-bearing*: the rotational symmetry number of a group is
//! what a rotational partition function divides by, and taking it from an
//! abelian subgroup gets methane wrong by a factor of six — `R ln 6`, about
//! 1.1 kcal/mol in a free energy at room temperature, silently.
//!
//! So this type is the answer to "what group does this molecule have", and
//! `PointGroup` remains the answer to "which character table applies". A
//! [`super::Symmetry`] carries both, and they agree exactly when the molecule's
//! group happens to be one of the eight.
//!
//! # Families, not variants
//!
//! `Cn`, `Cnv`, `Cnh`, `Dn`, `Dnd`, `Dnh` and `S2n` carry their order rather
//! than being enumerated one group per variant. That is the difference between
//! twenty variants and a hundred, and it makes the order and symmetry-number
//! arithmetic a formula instead of a table nobody can check.

use serde::{Deserialize, Serialize};

/// A molecular point group in Schoenflies notation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MolecularGroup {
    /// No symmetry but the identity.
    C1,
    /// Identity and inversion. Also written `S2`.
    Ci,
    /// Identity and one mirror plane. Also written `C1h` or `S1`.
    Cs,
    /// One `Cn` axis and nothing else, `n ≥ 2`.
    Cn(u32),
    /// `Cn` with `n` mirror planes containing the axis.
    Cnv(u32),
    /// `Cn` with a mirror plane perpendicular to the axis.
    Cnh(u32),
    /// `Cn` with `n` twofold axes perpendicular to it, and no mirror.
    Dn(u32),
    /// `Dn` with `n` dihedral mirrors and no horizontal one.
    Dnd(u32),
    /// `Dn` with a horizontal mirror.
    Dnh(u32),
    /// An improper axis `S_{2m}` and its powers, and nothing more.
    ///
    /// The payload is `m`, so `S2n(2)` is the group `S4`. Storing the half is
    /// what makes the arithmetic below uniform — the group has order `2m` and
    /// `m` proper rotations — and it is why the variant is named for the `2n` in
    /// the textbook symbol rather than for the number it holds.
    S2n(u32),
    /// Linear without a centre of inversion, e.g. `CO`, `HCN`.
    CInfV,
    /// Linear with a centre of inversion, e.g. `CO2`, `H2`.
    DInfH,
    /// Chiral tetrahedral: the twelve rotations of a tetrahedron.
    T,
    /// Tetrahedral rotations with inversion.
    Th,
    /// Full tetrahedral, e.g. methane.
    Td,
    /// Chiral octahedral: the twenty-four rotations of an octahedron.
    O,
    /// Full octahedral, e.g. `SF6`.
    Oh,
    /// Chiral icosahedral.
    I,
    /// Full icosahedral, e.g. `C60`.
    Ih,
    /// A single atom: every rotation and reflection about its nucleus.
    Kh,
}

impl MolecularGroup {
    /// Schoenflies label, e.g. `"C3v"`, `"D6h"`, `"S4"`, `"Dinfh"`.
    ///
    /// ASCII only. The infinite groups are written `Cinfv` and `Dinfh` rather
    /// than with `∞`, because this string reaches JSON, a SQLite column, a
    /// filename and a terminal that may not be in a Unicode locale, and a label
    /// that renders differently in one of those is a label two consumers
    /// disagree about.
    #[must_use]
    pub fn label(self) -> String {
        match self {
            Self::C1 => "C1".into(),
            Self::Ci => "Ci".into(),
            Self::Cs => "Cs".into(),
            Self::Cn(n) => format!("C{n}"),
            Self::Cnv(n) => format!("C{n}v"),
            Self::Cnh(n) => format!("C{n}h"),
            Self::Dn(n) => format!("D{n}"),
            Self::Dnd(n) => format!("D{n}d"),
            Self::Dnh(n) => format!("D{n}h"),
            Self::S2n(m) => format!("S{}", 2 * m),
            Self::CInfV => "Cinfv".into(),
            Self::DInfH => "Dinfh".into(),
            Self::T => "T".into(),
            Self::Th => "Th".into(),
            Self::Td => "Td".into(),
            Self::O => "O".into(),
            Self::Oh => "Oh".into(),
            Self::I => "I".into(),
            Self::Ih => "Ih".into(),
            Self::Kh => "Kh".into(),
        }
    }

    /// Number of symmetry operations, or `None` for a group with infinitely
    /// many.
    ///
    /// The linear and spherical groups contain a continuum of rotations. `None`
    /// is the honest answer and is not the same as zero or one — a consumer that
    /// treated a missing order as 1 would give `CO2` the same statistical weight
    /// as a structure with no symmetry at all.
    #[must_use]
    pub fn order(self) -> Option<usize> {
        let n = |k: u32| usize::try_from(k).unwrap_or(usize::MAX);
        Some(match self {
            Self::C1 => 1,
            Self::Ci | Self::Cs => 2,
            Self::Cn(k) => n(k),
            Self::Cnv(k) | Self::Cnh(k) | Self::Dn(k) => 2 * n(k),
            Self::Dnd(k) | Self::Dnh(k) => 4 * n(k),
            Self::S2n(m) => 2 * n(m),
            Self::T => 12,
            Self::Th | Self::Td | Self::O => 24,
            Self::Oh => 48,
            Self::I => 60,
            Self::Ih => 120,
            Self::CInfV | Self::DInfH | Self::Kh => return None,
        })
    }

    /// A total order on "how much symmetry", for comparing two groups.
    ///
    /// The near-symmetry advisory and the monotonicity contract both need to ask
    /// "is this group larger than that one", and neither can use
    /// [`MolecularGroup::order`] directly: three groups have no order at all.
    ///
    /// # Why this is a pair and not a number
    ///
    /// The obvious encoding — `order().unwrap_or(usize::MAX)` — is what this was
    /// first, and it silently broke every comparison between two *infinite*
    /// groups. `C∞v` and `D∞h` both saturated at `usize::MAX`, so a linear
    /// molecule that was `C∞v` at a tight tolerance and `D∞h` at a loose one
    /// compared equal and the advisory never fired. That is a diagnostic that
    /// stopped working with no symptom, which is worse than one that was never
    /// written — and it was found by a converged `H3` saddle whose two bonds
    /// differed by `1e-5` bohr, reported as `C∞v`, given a rotational symmetry
    /// number of 1 where the structure it was converging on has 2, and not told.
    ///
    /// The infinite groups do have an order among themselves, by containment:
    /// `C∞v ⊂ D∞h ⊂ Kh`, and every finite group sits below all three. The first
    /// element of the pair is that tier and the second is the order within it.
    #[must_use]
    pub fn rank(self) -> (u8, usize) {
        match self {
            Self::CInfV => (1, 0),
            Self::DInfH => (2, 0),
            Self::Kh => (3, 0),
            other => (0, other.order().unwrap_or(0)),
        }
    }

    /// The rotational symmetry number `σ`: how many proper rotations the group
    /// has, counting the identity.
    ///
    /// What a rigid-rotor partition function is divided by, so that
    /// indistinguishable orientations are not counted separately. Getting it
    /// wrong shifts an entropy by `R ln(σ_wrong/σ_right)` and nothing else in
    /// the calculation shows it.
    ///
    /// `None` for [`MolecularGroup::Kh`], and that is a statement rather than an
    /// omission: a single atom has no rotational degrees of freedom at all, so
    /// there is no rotational partition function for a symmetry number to
    /// divide. Returning `1` there would invite a caller to compute a rotational
    /// entropy for a bare atom, which is not a small error but a meaningless
    /// quantity.
    #[must_use]
    pub fn rotational_symmetry_number(self) -> Option<u32> {
        Some(match self {
            Self::C1 | Self::Ci | Self::Cs | Self::CInfV => 1,
            Self::DInfH => 2,
            Self::Cn(n) | Self::Cnv(n) | Self::Cnh(n) => n,
            Self::Dn(n) | Self::Dnd(n) | Self::Dnh(n) => 2 * n,
            Self::S2n(m) => m,
            Self::T | Self::Th | Self::Td => 12,
            Self::O | Self::Oh => 24,
            Self::I | Self::Ih => 60,
            Self::Kh => return None,
        })
    }

    /// Does the group contain only proper rotations?
    ///
    /// A molecule whose group is chiral can be optically active; one whose group
    /// contains any improper operation — a mirror, an inversion, or an `S_n` —
    /// is superimposable on its mirror image and cannot be.
    #[must_use]
    pub fn is_chiral(self) -> bool {
        matches!(
            self,
            Self::C1 | Self::Cn(_) | Self::Dn(_) | Self::T | Self::O | Self::I
        )
    }

    /// Does the group contain the inversion?
    #[must_use]
    pub fn has_inversion(self) -> bool {
        match self {
            Self::Ci | Self::DInfH | Self::Th | Self::Oh | Self::Ih | Self::Kh => true,
            // `Cnh` contains i exactly when n is even; `S_{2m}` when m is odd
            // (S2 itself being the inversion). `Dnh` when n is even, `Dnd` when
            // n is odd. These four parities are the ones everyone gets backwards
            // at least once, which is why each has a test.
            Self::Cnh(n) | Self::Dnh(n) => n % 2 == 0,
            Self::Dnd(n) => n % 2 == 1,
            Self::S2n(m) => m % 2 == 1,
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The order is a formula rather than a table, so it is worth checking the
    /// formula against the groups whose orders everyone knows.
    #[test]
    fn the_orders_match_the_familiar_groups() {
        for (group, order) in [
            (MolecularGroup::C1, 1),
            (MolecularGroup::Cs, 2),
            (MolecularGroup::Ci, 2),
            (MolecularGroup::Cnv(2), 4),
            (MolecularGroup::Cnv(3), 6),
            (MolecularGroup::Cnh(2), 4),
            (MolecularGroup::Dn(2), 4),
            (MolecularGroup::Dnh(2), 8),
            (MolecularGroup::Dnh(6), 24),
            (MolecularGroup::Dnd(2), 8),
            (MolecularGroup::Dnd(3), 12),
            (MolecularGroup::S2n(2), 4),
            (MolecularGroup::Td, 24),
            (MolecularGroup::Oh, 48),
            (MolecularGroup::Ih, 120),
        ] {
            assert_eq!(group.order(), Some(order), "{}", group.label());
        }
    }

    /// Two infinite groups compare by containment, not equal.
    ///
    /// The regression test for the encoding that saturated them both at
    /// `usize::MAX`: `C∞v ⊂ D∞h ⊂ Kh`, and a comparison that cannot see that
    /// silently disables the near-symmetry advisory for every linear molecule.
    #[test]
    fn the_infinite_groups_are_ordered_among_themselves() {
        use MolecularGroup as G;
        assert!(G::CInfV.rank() < G::DInfH.rank());
        assert!(G::DInfH.rank() < G::Kh.rank());
        // And every finite group ranks below all three, however large.
        assert!(G::Ih.rank() < G::CInfV.rank());
        // While finite groups still order by their order.
        assert!(G::Cnv(2).rank() < G::Dnh(2).rank());
        assert!(G::Dnh(6).rank() < G::Oh.rank());
    }

    /// The infinite groups say so rather than returning a number.
    #[test]
    fn the_infinite_groups_have_no_order_and_kh_has_no_symmetry_number() {
        for group in [
            MolecularGroup::CInfV,
            MolecularGroup::DInfH,
            MolecularGroup::Kh,
        ] {
            assert_eq!(group.order(), None, "{}", group.label());
        }
        // A linear molecule rotates; a single atom does not.
        assert_eq!(MolecularGroup::CInfV.rotational_symmetry_number(), Some(1));
        assert_eq!(MolecularGroup::DInfH.rotational_symmetry_number(), Some(2));
        assert_eq!(MolecularGroup::Kh.rotational_symmetry_number(), None);
    }

    /// The symmetry numbers everyone looks up, including the one that motivated
    /// this whole type.
    #[test]
    fn the_symmetry_numbers_match_the_published_values() {
        for (group, sigma) in [
            (MolecularGroup::C1, 1),
            (MolecularGroup::Cs, 1),
            (MolecularGroup::Cnv(2), 2),
            (MolecularGroup::Cnv(3), 3),
            (MolecularGroup::Dnh(2), 4),
            (MolecularGroup::Dnh(6), 12),
            (MolecularGroup::Dnd(3), 6),
            (MolecularGroup::S2n(2), 2),
            // Methane. Reported as D2 by the abelian detector, whose symmetry
            // number is 4 — a free energy error of R ln 3 at every temperature.
            (MolecularGroup::Td, 12),
            (MolecularGroup::Oh, 24),
            (MolecularGroup::Ih, 60),
        ] {
            assert_eq!(
                group.rotational_symmetry_number(),
                Some(sigma),
                "{}",
                group.label()
            );
        }
    }

    /// A group's symmetry number is exactly half its order when the group has
    /// an improper operation, and equal to it when the group is chiral.
    ///
    /// The relation holds because the improper operations of any group form a
    /// coset of the proper ones, so there are equally many of each — a
    /// structural fact, which makes this a cross-check between two independently
    /// written formulas rather than a restatement of either.
    #[test]
    fn the_symmetry_number_is_the_proper_half_of_the_order() {
        let groups = [
            MolecularGroup::C1,
            MolecularGroup::Ci,
            MolecularGroup::Cs,
            MolecularGroup::Cn(3),
            MolecularGroup::Cnv(4),
            MolecularGroup::Cnh(5),
            MolecularGroup::Dn(2),
            MolecularGroup::Dnd(3),
            MolecularGroup::Dnh(6),
            MolecularGroup::S2n(3),
            MolecularGroup::T,
            MolecularGroup::Th,
            MolecularGroup::Td,
            MolecularGroup::O,
            MolecularGroup::Oh,
            MolecularGroup::I,
            MolecularGroup::Ih,
        ];
        for group in groups {
            let order = group.order().expect("finite");
            let sigma = usize::try_from(
                group
                    .rotational_symmetry_number()
                    .expect("a finite group has one"),
            )
            .expect("small");
            let expected = if group.is_chiral() { order } else { order / 2 };
            assert_eq!(
                sigma,
                expected,
                "{}: order {order}, chiral {}",
                group.label(),
                group.is_chiral()
            );
        }
    }

    /// The four parities in `has_inversion`, each of which is easy to state
    /// backwards.
    #[test]
    fn the_inversion_parities_are_the_right_way_round() {
        // C2h has i; C3h does not.
        assert!(MolecularGroup::Cnh(2).has_inversion());
        assert!(!MolecularGroup::Cnh(3).has_inversion());
        // D2h has i; D3h does not.
        assert!(MolecularGroup::Dnh(2).has_inversion());
        assert!(!MolecularGroup::Dnh(3).has_inversion());
        // D3d has i; D2d does not.
        assert!(MolecularGroup::Dnd(3).has_inversion());
        assert!(!MolecularGroup::Dnd(2).has_inversion());
        // S6 has i; S4 does not.
        assert!(MolecularGroup::S2n(3).has_inversion());
        assert!(!MolecularGroup::S2n(2).has_inversion());
    }

    /// Labels are ASCII and reconstruct the textbook symbol, including `S2n`
    /// storing the half.
    #[test]
    fn the_labels_read_as_the_textbook_symbols() {
        assert_eq!(MolecularGroup::Cnv(3).label(), "C3v");
        assert_eq!(MolecularGroup::Dnh(6).label(), "D6h");
        assert_eq!(MolecularGroup::S2n(2).label(), "S4");
        assert_eq!(MolecularGroup::S2n(3).label(), "S6");
        assert_eq!(MolecularGroup::DInfH.label(), "Dinfh");
        for group in [
            MolecularGroup::Cnv(3),
            MolecularGroup::DInfH,
            MolecularGroup::Ih,
        ] {
            assert!(group.label().is_ascii(), "{}", group.label());
        }
    }

    /// Chirality and the presence of an improper operation are the same
    /// question asked twice.
    #[test]
    fn a_chiral_group_has_no_inversion() {
        for group in [
            MolecularGroup::C1,
            MolecularGroup::Cn(3),
            MolecularGroup::Dn(2),
            MolecularGroup::T,
            MolecularGroup::O,
            MolecularGroup::I,
        ] {
            assert!(
                group.is_chiral() && !group.has_inversion(),
                "{}",
                group.label()
            );
        }
    }
}

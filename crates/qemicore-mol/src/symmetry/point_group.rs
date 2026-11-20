//! The eight D2h subgroups, their operations, and their character tables.
//!
//! # Why only these eight
//!
//! D2h and its subgroups are exactly the point groups whose every irreducible
//! representation is one-dimensional and real. That is not an aesthetic
//! preference: an SCF that classifies orbitals by irrep wants to block-diagonalize
//! the Fock matrix, and a one-dimensional real irrep means each basis function
//! carries a single sign per operation, so the projector is a signed sum of
//! permutations with no complex phases and no degenerate-partner bookkeeping.
//! Every production code that "uses symmetry" in the SCF uses this set for that
//! reason, and reports the largest such subgroup for molecules whose full group
//! is larger (see [`crate::symmetry`] for the policy).
//!
//! # The character tables are group theory, not data
//!
//! For an abelian group of order `2^k` every character is `+/-1`, and the table
//! is fixed by the requirement that each row be a homomorphism into `{+1, -1}`.
//! The tables below are therefore derivable, and the tests assert exactly that:
//! each row is checked against products of the *operation matrices*, and rows and
//! columns are checked for orthogonality. A transcription slip in any entry
//! fails those tests. What is *not* derivable is which sign pattern gets which
//! Mulliken label; that is a naming convention, tied to the axis convention
//! documented on [`crate::symmetry`].

use serde::{Deserialize, Serialize};

/// One of the three axes of the symmetry frame.
///
/// Which physical direction each names is decided by [`crate::symmetry`]'s axis
/// convention; here they are only labels for table columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Axis {
    /// The x axis of the symmetry frame.
    X,
    /// The y axis of the symmetry frame.
    Y,
    /// The z axis of the symmetry frame — the principal axis where one exists.
    Z,
}

impl Axis {
    /// Index into a `[_; 3]` laid out as `[x, y, z]`.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }

    /// `"x"`, `"y"`, `"z"`.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
            Self::Z => "z",
        }
    }

    /// The plane perpendicular to this axis, named by the two axes that span it:
    /// `"yz"`, `"xz"`, `"xy"`.
    #[must_use]
    pub const fn plane_label(self) -> &'static str {
        match self {
            Self::X => "yz",
            Self::Y => "xz",
            Self::Z => "xy",
        }
    }
}

/// A symmetry operation named in the frame, independent of any molecule.
///
/// The concrete 3x3 matrix and the atom permutation live on
/// [`crate::symmetry::SymmetryOperation`]; this is the column heading of the
/// character table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum OperationSpec {
    /// `E`.
    Identity,
    /// `C2` about the named frame axis.
    Rotation2(Axis),
    /// `i`, inversion through the symmetry origin.
    Inversion,
    /// `sigma`, reflection in the plane *perpendicular* to the named axis.
    Reflection(Axis),
}

impl OperationSpec {
    /// Spectroscopist's symbol, e.g. `E`, `C2(z)`, `i`, `sigma(xy)`.
    ///
    /// ASCII on purpose: these strings land in `result.json` and in report
    /// tables, where a Greek sigma buys nothing and costs an encoding question.
    #[must_use]
    pub fn symbol(self) -> String {
        match self {
            Self::Identity => "E".to_string(),
            Self::Rotation2(a) => format!("C2({})", a.label()),
            Self::Inversion => "i".to_string(),
            Self::Reflection(a) => format!("sigma({})", a.plane_label()),
        }
    }
}

/// One irreducible representation: a Mulliken label and its character under each
/// operation, in the order given by [`PointGroup::operations`].
///
/// All characters are `+1` or `-1` because every group here is abelian with
/// one-dimensional real irreps; `i8` rather than `f64` makes that a type-level
/// statement and keeps the later orbital-classification arithmetic exact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Irrep {
    /// Mulliken label, e.g. `B1g`.
    pub label: &'static str,
    /// Characters, aligned with [`PointGroup::operations`].
    pub characters: &'static [i8],
}

/// A point group from the D2h family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PointGroup {
    /// No symmetry beyond the identity.
    C1,
    /// Identity and inversion.
    Ci,
    /// Identity and one mirror plane.
    Cs,
    /// Identity and one C2 axis.
    C2,
    /// C2 with a perpendicular mirror plane, hence inversion.
    C2h,
    /// C2 with two mirror planes containing it.
    C2v,
    /// Three mutually perpendicular C2 axes.
    D2,
    /// Three C2 axes, three planes, and inversion.
    D2h,
}

impl PointGroup {
    /// Schoenflies label, e.g. `"C2v"`.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::C1 => "C1",
            Self::Ci => "Ci",
            Self::Cs => "Cs",
            Self::C2 => "C2",
            Self::C2h => "C2h",
            Self::C2v => "C2v",
            Self::D2 => "D2",
            Self::D2h => "D2h",
        }
    }

    /// Number of operations. Equals the number of irreps, since every group here
    /// is abelian.
    #[must_use]
    pub const fn order(self) -> usize {
        self.operations().len()
    }

    /// Operations in character-table column order.
    ///
    /// This order is a public contract: [`Irrep::characters`] and
    /// [`crate::symmetry::Symmetry::operations`] are both indexed by it.
    #[must_use]
    pub const fn operations(self) -> &'static [OperationSpec] {
        use Axis::{X, Y, Z};
        use OperationSpec::{Identity, Inversion, Reflection, Rotation2};
        match self {
            Self::C1 => &[Identity],
            Self::Ci => &[Identity, Inversion],
            Self::Cs => &[Identity, Reflection(Z)],
            Self::C2 => &[Identity, Rotation2(Z)],
            Self::C2h => &[Identity, Rotation2(Z), Inversion, Reflection(Z)],
            Self::C2v => &[Identity, Rotation2(Z), Reflection(Y), Reflection(X)],
            Self::D2 => &[Identity, Rotation2(Z), Rotation2(Y), Rotation2(X)],
            Self::D2h => &[
                Identity,
                Rotation2(Z),
                Rotation2(Y),
                Rotation2(X),
                Inversion,
                Reflection(Z),
                Reflection(Y),
                Reflection(X),
            ],
        }
    }

    /// The irreps, in the conventional Mulliken order.
    #[must_use]
    pub const fn irreps(self) -> &'static [Irrep] {
        match self {
            Self::C1 => C1_IRREPS,
            Self::Ci => CI_IRREPS,
            Self::Cs => CS_IRREPS,
            Self::C2 => C2_IRREPS,
            Self::C2h => C2H_IRREPS,
            Self::C2v => C2V_IRREPS,
            Self::D2 => D2_IRREPS,
            Self::D2h => D2H_IRREPS,
        }
    }

    /// Which group wins when two are equally large.
    ///
    /// Detection maximizes the number of operations, and among the order-4
    /// groups that maximum can genuinely tie: methane's `Td` contains both a
    /// `D2` (its three C2 axes) and a `C2v` (one C2 with two of the `sigma_d`
    /// planes through it), and allene's `D2d` does the same. Nothing physical
    /// distinguishes them — both give four one-dimensional irreps and the same
    /// block structure — so the tie is settled by this fixed order rather than
    /// by whichever candidate the search happened to visit first.
    ///
    /// Higher wins. The ranking refines [`PointGroup::order`], so comparing
    /// precedence alone never picks a smaller group over a larger one.
    #[must_use]
    pub const fn precedence(self) -> u8 {
        match self {
            Self::C1 => 0,
            Self::Ci => 1,
            Self::Cs => 2,
            Self::C2 => 3,
            Self::C2h => 4,
            Self::C2v => 5,
            Self::D2 => 6,
            Self::D2h => 7,
        }
    }
}

impl std::fmt::Display for PointGroup {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

// ─────────────────────────────────────────────────────────────────────────
// Character tables. Columns follow `PointGroup::operations` exactly.
//
// Every entry is fixed by `chi(a * b) = chi(a) * chi(b)` once the generators are
// assigned; `character_table_rows_are_homomorphisms` in the tests below checks
// that against products of the operation matrices, so these arrays are verified
// rather than trusted.
// ─────────────────────────────────────────────────────────────────────────

const C1_IRREPS: &[Irrep] = &[Irrep {
    label: "A",
    characters: &[1],
}];

const CI_IRREPS: &[Irrep] = &[
    Irrep {
        label: "Ag",
        characters: &[1, 1],
    },
    Irrep {
        label: "Au",
        characters: &[1, -1],
    },
];

const CS_IRREPS: &[Irrep] = &[
    Irrep {
        label: "A'",
        characters: &[1, 1],
    },
    Irrep {
        label: "A''",
        characters: &[1, -1],
    },
];

const C2_IRREPS: &[Irrep] = &[
    Irrep {
        label: "A",
        characters: &[1, 1],
    },
    Irrep {
        label: "B",
        characters: &[1, -1],
    },
];

// Columns: E, C2(z), i, sigma(xy).
const C2H_IRREPS: &[Irrep] = &[
    Irrep {
        label: "Ag",
        characters: &[1, 1, 1, 1],
    },
    Irrep {
        label: "Bg",
        characters: &[1, -1, 1, -1],
    },
    Irrep {
        label: "Au",
        characters: &[1, 1, -1, -1],
    },
    Irrep {
        label: "Bu",
        characters: &[1, -1, -1, 1],
    },
];

// Columns: E, C2(z), sigma(xz), sigma(yz).
const C2V_IRREPS: &[Irrep] = &[
    Irrep {
        label: "A1",
        characters: &[1, 1, 1, 1],
    },
    Irrep {
        label: "A2",
        characters: &[1, 1, -1, -1],
    },
    Irrep {
        label: "B1",
        characters: &[1, -1, 1, -1],
    },
    Irrep {
        label: "B2",
        characters: &[1, -1, -1, 1],
    },
];

// Columns: E, C2(z), C2(y), C2(x).
const D2_IRREPS: &[Irrep] = &[
    Irrep {
        label: "A",
        characters: &[1, 1, 1, 1],
    },
    Irrep {
        label: "B1",
        characters: &[1, 1, -1, -1],
    },
    Irrep {
        label: "B2",
        characters: &[1, -1, 1, -1],
    },
    Irrep {
        label: "B3",
        characters: &[1, -1, -1, 1],
    },
];

// Columns: E, C2(z), C2(y), C2(x), i, sigma(xy), sigma(xz), sigma(yz).
// The gerade/ungerade half is fixed by sigma = i * C2 about the same axis.
const D2H_IRREPS: &[Irrep] = &[
    Irrep {
        label: "Ag",
        characters: &[1, 1, 1, 1, 1, 1, 1, 1],
    },
    Irrep {
        label: "B1g",
        characters: &[1, 1, -1, -1, 1, 1, -1, -1],
    },
    Irrep {
        label: "B2g",
        characters: &[1, -1, 1, -1, 1, -1, 1, -1],
    },
    Irrep {
        label: "B3g",
        characters: &[1, -1, -1, 1, 1, -1, -1, 1],
    },
    Irrep {
        label: "Au",
        characters: &[1, 1, 1, 1, -1, -1, -1, -1],
    },
    Irrep {
        label: "B1u",
        characters: &[1, 1, -1, -1, -1, -1, 1, 1],
    },
    Irrep {
        label: "B2u",
        characters: &[1, -1, 1, -1, -1, 1, -1, 1],
    },
    Irrep {
        label: "B3u",
        characters: &[1, -1, -1, 1, -1, 1, 1, -1],
    },
];

/// Every group in the family, for exhaustive tests and for reporting.
pub const ALL_POINT_GROUPS: [PointGroup; 8] = [
    PointGroup::C1,
    PointGroup::Ci,
    PointGroup::Cs,
    PointGroup::C2,
    PointGroup::C2h,
    PointGroup::C2v,
    PointGroup::D2,
    PointGroup::D2h,
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symmetry::linalg::{
        IDENTITY, INVERSION, Mat3, c2_matrix, mat_mul, max_abs_diff, mirror_matrix,
    };

    /// The operation as a matrix in the canonical Cartesian frame, which is what
    /// makes the group structure testable without any molecule.
    fn matrix(spec: OperationSpec) -> Mat3 {
        const AXES: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        match spec {
            OperationSpec::Identity => IDENTITY,
            OperationSpec::Inversion => INVERSION,
            OperationSpec::Rotation2(a) => c2_matrix(AXES[a.index()]),
            OperationSpec::Reflection(a) => mirror_matrix(AXES[a.index()]),
        }
    }

    /// Index of the operation whose matrix equals `m`.
    fn index_of(group: PointGroup, m: Mat3) -> Option<usize> {
        group
            .operations()
            .iter()
            .position(|&op| max_abs_diff(matrix(op), m) < 1e-12)
    }

    /// The listed operations must actually close under composition — otherwise
    /// they are not a group and the character table has no meaning. The oracle
    /// is 3x3 matrix multiplication, which knows nothing about the tables.
    #[test]
    fn operation_lists_are_closed_under_composition() {
        for group in ALL_POINT_GROUPS {
            let ops = group.operations();
            for &p in ops {
                for &q in ops {
                    let product = mat_mul(matrix(p), matrix(q));
                    assert!(
                        index_of(group, product).is_some(),
                        "{group}: {} * {} is not in the group",
                        p.symbol(),
                        q.symbol()
                    );
                }
            }
        }
    }

    /// Distinct columns must be distinct operations. Catches a table that lists
    /// the same operation twice and thereby claims the wrong order.
    #[test]
    fn operations_are_distinct_and_contain_the_identity() {
        for group in ALL_POINT_GROUPS {
            let ops = group.operations();
            assert_eq!(ops[0], OperationSpec::Identity, "{group}: E must be first");
            for i in 0..ops.len() {
                for j in (i + 1)..ops.len() {
                    assert!(
                        max_abs_diff(matrix(ops[i]), matrix(ops[j])) > 1e-12,
                        "{group}: columns {i} and {j} are the same operation"
                    );
                }
            }
            assert_eq!(group.order(), ops.len());
        }
    }

    /// Each row must be a homomorphism into `{+1, -1}`: `chi(pq) = chi(p)chi(q)`,
    /// with `pq` located by matrix multiplication. This is the test that makes
    /// the hardcoded tables verified rather than recited — flip any single sign
    /// in any table above and this fails.
    #[test]
    fn character_table_rows_are_homomorphisms() {
        for group in ALL_POINT_GROUPS {
            let ops = group.operations();
            for irrep in group.irreps() {
                assert_eq!(
                    irrep.characters.len(),
                    ops.len(),
                    "{group}/{}: character count must match the operation count",
                    irrep.label
                );
                assert_eq!(
                    irrep.characters[0], 1,
                    "{group}/{}: chi(E) is the dimension, which is 1 here",
                    irrep.label
                );
                for (i, &p) in ops.iter().enumerate() {
                    assert!(
                        irrep.characters[i].abs() == 1,
                        "{group}/{}: characters of a 1-D real irrep are +/-1",
                        irrep.label
                    );
                    for (j, &q) in ops.iter().enumerate() {
                        let k = index_of(group, mat_mul(matrix(p), matrix(q)))
                            .expect("closure already checked");
                        assert_eq!(
                            irrep.characters[k],
                            irrep.characters[i] * irrep.characters[j],
                            "{group}/{}: chi({} * {}) != chi * chi",
                            irrep.label,
                            p.symbol(),
                            q.symbol()
                        );
                    }
                }
            }
        }
    }

    /// The great orthogonality theorem, specialized to real 1-D irreps: rows are
    /// orthogonal with norm |G|. Independently pins the table down — a row
    /// duplicated under two labels satisfies the homomorphism test but fails
    /// this one.
    #[test]
    fn character_table_rows_and_columns_are_orthogonal() {
        for group in ALL_POINT_GROUPS {
            let irreps = group.irreps();
            let order = group.order();
            assert_eq!(
                irreps.len(),
                order,
                "{group}: an abelian group has exactly |G| irreps"
            );
            for (a, ia) in irreps.iter().enumerate() {
                for (b, ib) in irreps.iter().enumerate() {
                    let sum: i32 = ia
                        .characters
                        .iter()
                        .zip(ib.characters)
                        .map(|(&x, &y)| i32::from(x) * i32::from(y))
                        .sum();
                    let expect = i32::try_from(if a == b { order } else { 0 }).expect("small");
                    assert_eq!(sum, expect, "{group}: rows {} and {}", ia.label, ib.label);
                }
            }
            for i in 0..order {
                for j in 0..order {
                    let sum: i32 = irreps
                        .iter()
                        .map(|r| i32::from(r.characters[i]) * i32::from(r.characters[j]))
                        .sum();
                    let expect = i32::try_from(if i == j { order } else { 0 }).expect("small");
                    assert_eq!(sum, expect, "{group}: columns {i} and {j}");
                }
            }
        }
    }

    /// Precedence must refine order, or the tie-break could hand back a smaller
    /// group than one that was available.
    #[test]
    fn precedence_never_prefers_a_smaller_group() {
        for a in ALL_POINT_GROUPS {
            for b in ALL_POINT_GROUPS {
                if a.precedence() > b.precedence() {
                    assert!(
                        a.order() >= b.order(),
                        "{a} outranks {b} but is smaller ({} < {})",
                        a.order(),
                        b.order()
                    );
                }
            }
        }
    }

    #[test]
    fn labels_are_unique() {
        for group in ALL_POINT_GROUPS {
            let irreps = group.irreps();
            for i in 0..irreps.len() {
                for j in (i + 1)..irreps.len() {
                    assert_ne!(irreps[i].label, irreps[j].label, "{group}");
                }
            }
        }
    }

    #[test]
    fn operation_symbols_name_the_plane_not_the_normal() {
        // A reflection perpendicular to z is the xy plane; getting this
        // backwards would mislabel every mirror in every report.
        assert_eq!(
            OperationSpec::Reflection(Axis::Z).symbol(),
            "sigma(xy)".to_string()
        );
        assert_eq!(
            OperationSpec::Rotation2(Axis::X).symbol(),
            "C2(x)".to_string()
        );
    }
}

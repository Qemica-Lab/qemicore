//! Point-group symmetry: the full Schoenflies classification, plus the abelian
//! subgroup that carries a character table.
//!
//! ```
//! use qemicore_mol::io::xyz;
//! use qemicore_mol::symmetry;
//!
//! let water = xyz::parse("O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587", 0, 1)?;
//! let sym = symmetry::detect(&water)?;
//! assert_eq!(sym.group.label(), "C2v");
//! assert_eq!(sym.group.rotational_symmetry_number(), Some(2));
//! // The operations belong to the abelian subgroup, which for water is the
//! // whole group.
//! assert_eq!(sym.abelian.to_string(), "C2v");
//! assert_eq!(sym.operations.len(), 4);
//! # Ok::<(), qemicore_common::QError>(())
//! ```
//!
//! # Two groups, and both are answers to real questions
//!
//! [`Symmetry`] carries a pair. [`Symmetry::group`] is the molecule's point
//! group in full Schoenflies notation — `C3v` for ammonia, `Td` for methane,
//! `D6h` for benzene, `Dinfh` for carbon dioxide. [`Symmetry::abelian`] is the
//! largest subgroup from the `D2h` family, which for those four is `Cs`, `D2`,
//! `D2h` and `D2h`.
//!
//! The restriction on the second is the character table's, not the detector's.
//! Only the `D2h` family has exclusively one-dimensional real irreps, and only
//! then can an SCF classify orbitals by a single sign per operation; `C3v` has a
//! two-dimensional irrep and nothing in that machinery survives contact with it.
//! So [`Symmetry::operations`] and [`Symmetry::irreps`] belong to `abelian`, and
//! only to it.
//!
//! Reporting `abelian` as *the* group — which this module used to do — reports
//! the tool rather than the chemistry, and it is load-bearing rather than
//! cosmetic: the rotational symmetry number a thermochemical partition function
//! divides by comes from the group, and `D2`'s is 4 where methane's is 12.
//!
//! The consequence to hold on to: **the abelian group is a subgroup of the full
//! one, never a superset**, and both are subgroups of the true symmetry of exact
//! coordinates. Every operation returned is a real symmetry of the molecule at
//! the stated tolerance.
//!
//! Where two abelian subgroups of the same size are available — methane's `Td`
//! contains both a `D2` and a `C2v`, and so does allene's `D2d` — the tie is
//! broken by [`PointGroup::precedence`], not by search order. Nothing physical
//! distinguishes them; a fixed rule is what makes the answer reproducible.
//!
//! # Tolerance
//!
//! Symmetry detection has no exact answer for inexact coordinates, so the
//! tolerance is a parameter, never a hidden constant: [`DEFAULT_TOLERANCE`] for
//! [`detect`], or your own for [`detect_with_tolerance`]. It is an absolute
//! distance in Bohr with a directly readable meaning — *how far may an atom be
//! displaced and still count as symmetric* — which is why it is not scaled by
//! molecular size. A relative tolerance would make the same 0.001-bohr
//! distortion acceptable in a protein fragment and fatal in H2.
//!
//! Two properties make the tolerance-sensitivity predictable rather than
//! mysterious, and both are asserted in the tests:
//!
//! 1. **Monotonicity.** Loosening the tolerance can only add operations. The
//!    group order is a non-decreasing step function of the tolerance, so a
//!    molecule that is D2h to 1e-3 and only C2v to 1e-6 gives C2v below the
//!    threshold and D2h above it, with nothing else in between and no
//!    dependence on which was asked first.
//! 2. **Every reported operation is real at the reported tolerance.** The search
//!    picks a candidate *group* and requires all of its operations to pass;
//!    it never collects whatever individually passes and hopes the result closes.
//!    Near the threshold that distinction is the difference between a group and
//!    a set — two operations accurate to `tol` compose to one accurate to
//!    `2 tol`.
//!
//! [`Symmetry::tolerance`] records the value used, because the group alone does
//! not determine the answer and a provenance record that omitted it would be
//! unreplayable.
//!
//! # Frame and axis convention
//!
//! The reported [`Symmetry::frame`] is right-handed orthonormal, with z the
//! principal axis where the group has one. Among axes the group does not
//! distinguish, the order is: more atoms lying on the axis first, then smaller
//! second moment about it, then a lexicographic rule on the components. The
//! first two are physical, so rotating the input rotates the frame; the third is
//! pure convention and is reached only when two axes are genuinely equivalent.
//!
//! **This convention decides Mulliken labels.** Which of B1/B2/B3 an orbital
//! carries in D2, D2h or C2v depends on which C2 axis is called z and which
//! plane is called xz, and no convention is universal across programs. The rule
//! above is the one place to change to match another code's labels; the block
//! structure, the operations, and the physics do not depend on it.
//!
//! # What this does not do
//!
//! - **It does not symmetrize.** A geometry that is nearly symmetric is reported
//!   at the tolerance asked for and returned untouched. Snapping coordinates
//!   onto the detected group is a separate, explicit operation, and it belongs
//!   to whatever decided the tolerance was generous enough to justify it.
//! - **It does not classify orbitals.** [`Symmetry`] carries what that needs —
//!   the ordered operations aligned with the character table, their lab-frame
//!   matrices, and the atom permutations. What is still missing is the
//!   AO-level representation: see the type-level notes on [`Symmetry`].
//! - **It does not detect the true point group.** There is no C3, no S4, no
//!   C(inf) here, so "is this molecule Td?" cannot be answered from this module.

mod classify;
mod detect;
mod linalg;
pub mod molecular_group;
pub mod point_group;

pub use detect::{
    DEFAULT_TOLERANCE, Symmetry, SymmetryOperation, detect, detect_with_ctx, detect_with_masses,
    detect_with_tolerance, detect_with_tolerance_ctx, electronic_workspace_bytes,
    mass_workspace_bytes,
};
pub use molecular_group::MolecularGroup;
pub use point_group::{ALL_POINT_GROUPS, Axis, Irrep, OperationSpec, PointGroup};

//! Fragments: atoms made into orthogonal local orbitals.
//!
//! An embedding divides the one-particle space, and atoms are what a user can
//! name. The division used here is the simplest one that is well defined for
//! any basis: the atomic-orbital basis is orthogonalised symmetrically,
//! `φ′ = φ S^{-1/2}` (Löwdin), which among all orthonormal bases is the one
//! closest to the original functions in the least-squares sense, so each
//! orthogonalised function is still recognisably the function it came from
//! and inherits that function's atom. A fragment is then the set of
//! orthogonalised functions on its atoms.
//!
//! Three properties are relied on downstream and tested:
//!
//! * the fragment spaces of disjoint atom sets are orthogonal and together
//!   span the whole basis, so fragments that cover every atom partition the
//!   one-particle space;
//! * a fragment's space does not depend on the molecule's orientation,
//!   because a rotation mixes functions only within a shell on one atom;
//! * the electron counts `N_x = 2 Σ_{i∈x} (S^{1/2} P S^{1/2})_ii` (Löwdin
//!   populations of the determinant's per-spin density `P`) sum to the
//!   electron number over a complete partition.
//!
//! Symmetric orthogonalisation mixes in neighbouring functions with weights
//! that grow as the overlap matrix approaches singularity, at which point
//! "the function on this atom" stops meaning anything. A basis whose smallest
//! overlap eigenvalue is below [`OVERLAP_THRESHOLD`] is refused rather than
//! orthogonalised canonically, which would discard the atom labels.
//!
//! # Intrinsic atomic orbitals
//!
//! [`run_with`] with [`LocalOrbitals::Intrinsic`] builds the local orbitals
//! differently (Knizia, J. Chem. Theory Comput. 9, 4834 (2013)). With the
//! computational basis `B₁` (overlap `S₁`), a minimal basis `B₂` (overlap
//! `S₂`, cross overlap `S₁₂`), the projectors `P₁₂ = S₁⁻¹S₁₂`,
//! `P₂₁ = S₂⁻¹S₂₁`, the occupied orbitals `C` and their depolarised
//! images `C̃ = orth(P₁₂P₂₁C)`, with `O = CCᵀS₁` and `Õ = C̃C̃ᵀS₁`, the
//! intrinsic atomic orbitals are
//!
//! ```text
//! A = orth( [O Õ + (1 − O)(1 − Õ)] P₁₂ ),
//! ```
//!
//! one per minimal-basis function, carrying that function's atom; `orth` is
//! symmetric orthonormalisation in `S₁`. They span the occupied space
//! exactly, which is tested. When `B₁` is larger than `B₂` they do not span
//! it, and the rest of the space is completed here, atom by atom: the
//! functions of atom `a` are projected out of the intrinsic space, the
//! `n_a − m_a` directions of largest norm among them are kept (`n_a`
//! computational and `m_a` minimal functions on the atom), and all kept
//! directions are orthonormalised together, symmetrically. This completion
//! is this module's construction, not one taken from a publication: it
//! leaves every atom with as many local orbitals as it has basis functions,
//! so fragment sizes do not change with the choice of orbitals, and it is
//! refused — not regularised — when the kept and discarded norms on an atom
//! are not separated or the kept directions are near linear dependence.
//! Only fragment *spans* matter downstream, and a span is a union of atoms'
//! spans, so no rotation within an atom is fixed.
//!
//! The minimal basis is the vendored STO-3G ([`MinimalBasis::sto3g`]):
//! the repository vendors no MINAO table, which is what the paper used, so
//! numbers are comparable with intrinsic-orbital results elsewhere only to
//! the extent that STO-3G and MINAO span the same free-atom valence. When
//! the computational basis is itself STO-3G, `P₁₂` is the identity and the
//! intrinsic orbitals are the Löwdin functions.
//!
//! # Meta-Löwdin orbitals
//!
//! [`LocalOrbitals::MetaLowdin`] orthogonalises in three stages instead of
//! one, after Sun and Chan (J. Chem. Theory Comput. 10, 3784 (2014)): the
//! basis functions are divided into **core**, **valence** and **outer**
//! classes; the core functions of all atoms are orthogonalised
//! symmetrically among themselves; the valence functions, with the core
//! projected out, likewise; and the outer functions, with core and valence
//! projected out, last. Each orbital keeps the index and the atom of the
//! function it came from. The diffuse outer functions, which plain Löwdin
//! orthogonalisation lets mix strongly into the neighbours' valence, are
//! thereby kept out of the minimal set, and the valence orbitals stay close
//! to the free-atom ones. The orbitals depend on the basis alone, not on any
//! density, so one set serves both spins of an unrestricted determinant.
//!
//! The division ([`ShellPartition::sto3g`]) needs to know which shells of
//! each atom form its minimal set, and it is taken from the vendored STO-3G:
//! on an atom where STO-3G has `k_l` shells of angular momentum `l`, the
//! first `k_l` shells of that `l` in the computational basis's own order
//! are minimal, of which the last is valence and the earlier ones core; any
//! further shell of that `l` is outer. Two consequences are stated, not
//! hidden:
//!
//! * "last minimal shell of each `l` is valence" makes the core the
//!   preceding noble gas's shells for every element the vendored STO-3G
//!   covers (H–Kr: none for H and He, `[He]` for Li–Ne, `[Ne]` for Na–Ar,
//!   `[Ar]` for K–Kr, so the filled `3d` of Ga–Kr counts as valence), which
//!   is tested against that closed form; heavier elements are refused with
//!   STO-3G's own error;
//! * the published construction first pre-orthogonalises each atom's
//!   functions against a reference atomic natural-orbital basis, so that
//!   "the first `k_l` shells" are the most atom-like combinations. No such
//!   basis is vendored, so that step is **omitted** here and the first
//!   shells in the basis file's order are taken as they are. For segmented
//!   and generally contracted bases that list the core contraction first
//!   (STO-nG, Pople, Dunning) this picks the intended shells; the numbers
//!   are comparable with meta-Löwdin results elsewhere only to the extent
//!   that the pre-orthogonalisation would not have changed the spans.
//!
//! A basis with fewer shells of some `l` on an atom than its minimal set is
//! refused, as is a stage whose projected functions are near linear
//! dependence (metric eigenvalue below [`OVERLAP_THRESHOLD`]). With a
//! minimal computational basis and no core (hydrogen and helium only) the
//! construction is one symmetric orthogonalisation of everything: the Löwdin
//! functions, which is tested.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use qemicore_tensor::workspace::Reservation;

use crate::Reference;
use crate::linear::{self, mebibytes, symmetrized};

/// Smallest overlap eigenvalue a basis may have and still be orthogonalised
/// symmetrically.
pub const OVERLAP_THRESHOLD: f64 = 1e-6;

/// Smallest ratio between the last kept and the first discarded squared norm
/// of an atom's functions projected out of the intrinsic space, below which
/// which directions complete that atom is not decided by the basis.
pub const COMPLETION_SEPARATION: f64 = 10.0;

/// A minimal basis to build intrinsic atomic orbitals against, as the
/// overlaps it has with itself and with the computational basis.
#[derive(Debug, Clone)]
pub struct MinimalBasis {
    /// Its name, for reports.
    pub name: String,
    /// `S₂`, `m × m`.
    pub overlap: Matrix<f64>,
    /// `S₁₂ = ⟨χ_μ|φ_a⟩` between computational function `μ` and minimal
    /// function `a`, `nbf × m`.
    pub cross_overlap: Matrix<f64>,
    /// The atom each minimal function is centred on.
    pub function_atoms: Vec<usize>,
}

impl MinimalBasis {
    /// The vendored STO-3G as the minimal basis for `basis` on `mol`: both
    /// overlaps from one overlap matrix over the union of the two shell
    /// lists, by the native integral engine.
    ///
    /// # Errors
    /// Whatever building STO-3G for the molecule (an element it does not
    /// cover) and the integral engine raise.
    pub fn sto3g(ctx: &Ctx, mol: &Molecule, basis: &BasisSet) -> Result<Self> {
        let minimal = BasisSet::build("STO-3G", mol)?;
        let nbf = basis.n_functions();
        let m = minimal.n_functions();
        let union = BasisSet {
            shells: basis
                .shells
                .iter()
                .chain(&minimal.shells)
                .cloned()
                .collect(),
            name: format!("{} + {}", basis.name, minimal.name),
        };
        let overlap = MdEngine::new().one_electron(
            ctx,
            mol,
            &union,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )?;
        let mut cross = Matrix::zeros(nbf, m);
        let mut own = Matrix::zeros(m, m);
        for a in 0..m {
            for mu in 0..nbf {
                cross.set(mu, a, overlap.get(mu, nbf + a));
            }
            for b in 0..m {
                own.set(a, b, overlap.get(nbf + a, nbf + b));
            }
        }
        Ok(Self {
            name: minimal.name.clone(),
            overlap: symmetrized(&own),
            cross_overlap: cross,
            function_atoms: function_atoms(&minimal),
        })
    }
}

/// The class of a basis function in the meta-Löwdin construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShellClass {
    /// A minimal-set shell below its atom's valence shell of the same
    /// angular momentum.
    Core,
    /// The last minimal-set shell of its angular momentum on its atom.
    Valence,
    /// Any shell beyond the minimal set.
    Outer,
}

/// The core / valence / outer division of a basis that meta-Löwdin orbitals
/// are built on, one class per basis function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellPartition {
    /// Where the minimal set came from, for reports.
    pub name: String,
    /// The class of each basis function, in the basis's function order.
    pub classes: Vec<ShellClass>,
}

impl ShellPartition {
    /// The division of `basis` on `mol` by the shell counts of the vendored
    /// STO-3G (module docs).
    ///
    /// # Errors
    /// What building STO-3G for the molecule raises (an element it does not
    /// cover), and [`QError::InvalidInput`] when `basis` has fewer shells of
    /// some angular momentum on an atom than STO-3G has there.
    pub fn sto3g(mol: &Molecule, basis: &BasisSet) -> Result<Self> {
        let minimal = BasisSet::build("STO-3G", mol)?;
        let atoms = mol.atoms.len();
        let highest = minimal
            .shells
            .iter()
            .chain(&basis.shells)
            .map(|s| s.l as usize)
            .max()
            .unwrap_or(0);
        let mut wanted = vec![vec![0_usize; highest + 1]; atoms];
        for shell in &minimal.shells {
            wanted[shell.atom][shell.l as usize] += 1;
        }
        let mut seen = vec![vec![0_usize; highest + 1]; atoms];
        let mut classes = Vec::with_capacity(basis.n_functions());
        for shell in &basis.shells {
            let (atom, l) = (shell.atom, shell.l as usize);
            if atom >= atoms {
                return Err(QError::InvalidInput {
                    field: "embed.shell_partition".into(),
                    message: format!("a shell names atom {atom}; the molecule has {atoms}"),
                });
            }
            let position = seen[atom][l];
            seen[atom][l] += 1;
            let class = match (position + 1).cmp(&wanted[atom][l]) {
                std::cmp::Ordering::Less => ShellClass::Core,
                std::cmp::Ordering::Equal => ShellClass::Valence,
                std::cmp::Ordering::Greater => ShellClass::Outer,
            };
            classes.extend(std::iter::repeat_n(class, shell.size()));
        }
        for atom in 0..atoms {
            for l in 0..=highest {
                if seen[atom][l] < wanted[atom][l] {
                    return Err(QError::InvalidInput {
                        field: "embed.shell_partition".into(),
                        message: format!(
                            "atom {atom} has {} shells of angular momentum {l} in the basis \
                             {} but {} in STO-3G: the minimal set is not inside the basis, \
                             and meta-Löwdin orbitals need it to be",
                            seen[atom][l], basis.name, wanted[atom][l]
                        ),
                    });
                }
            }
        }
        Ok(Self {
            name: "STO-3G shell counts, basis order, no pre-orthogonalisation".into(),
            classes,
        })
    }
}

/// The orthonormal local orbitals fragments are made of.
#[derive(Debug, Clone, Copy, Default)]
pub enum LocalOrbitals<'a> {
    /// The symmetrically orthogonalised basis functions: what [`run`] uses.
    #[default]
    Lowdin,
    /// Intrinsic atomic orbitals against a minimal basis, completed atom by
    /// atom (module docs).
    Intrinsic(&'a MinimalBasis),
    /// Meta-Löwdin orbitals: core, valence and outer functions orthogonalised
    /// in that order, each class symmetrically (module docs).
    MetaLowdin(&'a ShellPartition),
}

impl LocalOrbitals<'_> {
    /// The name used in reports.
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Self::Lowdin => "lowdin",
            Self::Intrinsic(_) => "intrinsic-atomic-orbitals",
            Self::MetaLowdin(_) => "meta-lowdin",
        }
    }

    /// Whether the orbitals depend on the basis alone and not on the
    /// reference's occupied orbitals.
    #[must_use]
    pub fn density_independent(&self) -> bool {
        !matches!(self, Self::Intrinsic(_))
    }
}

/// One fragment of a molecule.
#[derive(Debug, Clone, PartialEq)]
pub struct Fragment {
    /// The atoms, ascending.
    pub atoms: Vec<usize>,
    /// The local orbitals on those atoms, ascending. For Löwdin orbitals an
    /// index is that of the atomic-orbital function it was made from; in
    /// general it is a column of [`Fragmentation::orthogonalizer`].
    pub orbitals: Vec<usize>,
    /// Electrons the reference determinant puts on the fragment: its Löwdin
    /// population.
    pub electrons: f64,
}

/// A validated set of disjoint fragments and the orthogonal basis they are
/// defined in.
#[derive(Debug, Clone)]
pub struct Fragmentation {
    /// The fragments, in the order given.
    pub fragments: Vec<Fragment>,
    /// Atoms in no fragment, ascending. Empty when the fragments partition
    /// the molecule.
    pub unassigned_atoms: Vec<usize>,
    /// Electrons in the reference determinant.
    pub electrons: usize,
    /// Smallest eigenvalue of the overlap matrix.
    pub smallest_overlap_eigenvalue: f64,
    /// The local orbitals: column `i` holds the atomic-orbital coefficients
    /// of local orbital `i`, and `LᵀSL = 1`. `S^{-1/2}` for Löwdin orbitals.
    pub orthogonalizer: Matrix<f64>,
    /// The determinant's per-spin density in the local orbitals,
    /// `LᵀSPSL` (`S^{1/2} P S^{1/2}` for Löwdin orbitals): a projector of rank
    /// `electrons / 2`.
    pub density: Matrix<f64>,
    /// The atom each local orbital belongs to.
    pub orbital_atoms: Vec<usize>,
    /// Which local orbitals these are: `"lowdin"`,
    /// `"intrinsic-atomic-orbitals"` or `"meta-lowdin"`.
    pub local_orbitals: &'static str,
}

impl Fragmentation {
    /// Whether every atom is in a fragment, so that the fragments partition
    /// the one-particle space.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.unassigned_atoms.is_empty()
    }
}

/// The atom each basis function is centred on, in the basis's function
/// order.
#[must_use]
pub fn function_atoms(basis: &BasisSet) -> Vec<usize> {
    let mut out = Vec::with_capacity(basis.n_functions());
    for shell in &basis.shells {
        for _ in 0..shell.size() {
            out.push(shell.atom);
        }
    }
    out
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "embed.fragments".into(),
        message,
    }
}

/// Storage a fragmentation is admitted for, in bytes: eight `nbf × nbf`
/// matrices, rounded up to a mebibyte.
///
/// # Errors
/// [`QError::InvalidInput`] if the count overflows.
pub fn workspace_bytes(nbf: usize) -> Result<u64> {
    mebibytes(linear::squares(8, nbf))
}

/// Storage the intrinsic-orbital construction is admitted for, in bytes, on
/// top of [`workspace_bytes`]: sixteen `nbf × nbf` matrices, rounded up to a
/// mebibyte.
///
/// # Errors
/// [`QError::InvalidInput`] if the count overflows.
pub fn intrinsic_workspace_bytes(nbf: usize) -> Result<u64> {
    mebibytes(linear::squares(16, nbf))
}

/// Validate atom lists as disjoint fragments of a molecule with `atoms`
/// atoms and return them sorted, with the atoms left over.
///
/// # Errors
/// [`QError::InvalidInput`] for no fragments, an empty fragment, an atom the
/// molecule does not have, or an atom named twice — within one fragment or
/// in two.
pub(crate) fn validate_atoms(
    fragments: &[Vec<usize>],
    atoms: usize,
) -> Result<(Vec<Vec<usize>>, Vec<usize>)> {
    if fragments.is_empty() {
        return Err(invalid("no fragments were given".into()));
    }
    let mut owner: Vec<Option<usize>> = vec![None; atoms];
    let mut sorted = Vec::with_capacity(fragments.len());
    for (index, fragment) in fragments.iter().enumerate() {
        if fragment.is_empty() {
            return Err(invalid(format!("fragment {index} has no atoms")));
        }
        for &atom in fragment {
            if atom >= atoms {
                return Err(invalid(format!(
                    "fragment {index} names atom {atom}; the molecule has {atoms} atoms, \
                     numbered from 0"
                )));
            }
            if let Some(other) = owner[atom] {
                return Err(invalid(if other == index {
                    format!("fragment {index} names atom {atom} twice")
                } else {
                    format!(
                        "fragments {other} and {index} overlap: both contain atom {atom}; \
                         fragments must be disjoint"
                    )
                }));
            }
            owner[atom] = Some(index);
        }
        let mut ascending = fragment.clone();
        ascending.sort_unstable();
        sorted.push(ascending);
    }
    let unassigned = (0..atoms).filter(|&a| owner[a].is_none()).collect();
    Ok((sorted, unassigned))
}

/// Divide the orthogonalised basis of `reference` among `fragments`, each a
/// list of atom indices.
///
/// The fragments must be disjoint and non-empty; they need not cover the
/// molecule, and the result says whether they do.
///
/// # Errors
/// [`QError::Unsupported`] for an open-shell reference;
/// [`QError::InvalidInput`] for an inconsistent reference, for fragments
/// that are empty, overlapping or name atoms the molecule does not have, and
/// for a fragment whose atoms carry no basis function;
/// [`QError::Numeric`] for a basis whose smallest overlap eigenvalue is
/// below [`OVERLAP_THRESHOLD`], or whose orbitals do not span it;
/// [`QError::MemoryExceeded`] and [`QError::Cancelled`].
pub fn run(
    ctx: &Ctx,
    reference: &Reference<'_>,
    fragments: &[Vec<usize>],
) -> Result<Fragmentation> {
    run_with(ctx, reference, fragments, LocalOrbitals::Lowdin)
}

/// [`run`] in the local orbitals `orbitals` chosen: [`LocalOrbitals::Lowdin`]
/// is [`run`], bit for bit.
///
/// # Errors
/// As [`run`]; for intrinsic orbitals also [`QError::InvalidInput`] for a
/// minimal basis whose arrays disagree with the reference, that has more
/// functions than the computational basis or than one of its atoms, or fewer
/// than the occupied orbitals, and [`QError::Numeric`] for a minimal overlap
/// that is not positive definite or a completion that the basis does not
/// decide (module docs); for meta-Löwdin orbitals [`QError::InvalidInput`]
/// for a partition of the wrong length and [`QError::Numeric`] for a stage
/// near linear dependence.
pub fn run_with(
    ctx: &Ctx,
    reference: &Reference<'_>,
    fragments: &[Vec<usize>],
    orbitals: LocalOrbitals<'_>,
) -> Result<Fragmentation> {
    let ctx = ctx.child("embed/fragment");
    ctx.check_cancelled()?;
    let shape = reference.validate("fragmentation")?;
    let (atoms, unassigned_atoms) = validate_atoms(fragments, reference.atoms)?;
    let _workspace = Reservation::new(&ctx, workspace_bytes(shape.nbf)?)?;

    let lowdin = linear::lowdin(&ctx, reference.overlap)?;
    if lowdin.smallest < OVERLAP_THRESHOLD {
        return Err(QError::Numeric {
            operation: "embed/fragment".into(),
            message: format!(
                "the smallest overlap eigenvalue is {:.3e}, below {OVERLAP_THRESHOLD:e}: the \
                 basis is too close to linear dependence for symmetrically orthogonalised \
                 functions to belong to atoms",
                lowdin.smallest
            ),
        });
    }
    if shape.nmo != shape.nbf {
        return Err(QError::Numeric {
            operation: "embed/fragment".into(),
            message: format!(
                "the reference has {} orbitals over {} basis functions: its SCF dropped \
                 linear dependencies, and the fragment spaces would not lie in its orbital \
                 space",
                shape.nmo, shape.nbf
            ),
        });
    }
    ctx.check_cancelled()?;
    let (orthogonalizer, density, orbital_atoms) = match orbitals {
        LocalOrbitals::Lowdin => {
            let density = symmetrized(
                &lowdin
                    .half
                    .matmul(&reference.density(shape.occupied))?
                    .matmul(&lowdin.half)?,
            );
            (
                lowdin.inverse_half,
                density,
                reference.function_atoms.to_vec(),
            )
        }
        LocalOrbitals::Intrinsic(minimal) => {
            let _extra = Reservation::new(&ctx, intrinsic_workspace_bytes(shape.nbf)?)?;
            let (local, atoms_of) = intrinsic(&ctx, reference, shape.occupied, minimal)?;
            let projected = reference.overlap.matmul(&local)?;
            let density = linear::congruence(&reference.density(shape.occupied), &projected)?;
            (local, density, atoms_of)
        }
        LocalOrbitals::MetaLowdin(partition) => {
            let _extra = Reservation::new(&ctx, intrinsic_workspace_bytes(shape.nbf)?)?;
            let local = meta_lowdin(&ctx, reference.overlap, partition)?;
            let projected = reference.overlap.matmul(&local)?;
            let density = linear::congruence(&reference.density(shape.occupied), &projected)?;
            (local, density, reference.function_atoms.to_vec())
        }
    };

    let mut out = Vec::with_capacity(atoms.len());
    for (index, fragment_atoms) in atoms.into_iter().enumerate() {
        let orbitals: Vec<usize> = (0..shape.nbf)
            .filter(|&mu| fragment_atoms.contains(&orbital_atoms[mu]))
            .collect();
        if orbitals.is_empty() {
            return Err(invalid(format!(
                "fragment {index} has no basis functions on its atoms"
            )));
        }
        let mut population = 0.0;
        for &i in &orbitals {
            population += density.get(i, i);
        }
        out.push(Fragment {
            atoms: fragment_atoms,
            orbitals,
            electrons: 2.0 * population,
        });
    }
    ctx.check_cancelled()?;
    Ok(Fragmentation {
        fragments: out,
        unassigned_atoms,
        electrons: 2 * shape.occupied,
        smallest_overlap_eigenvalue: lowdin.smallest,
        orthogonalizer,
        density,
        orbital_atoms,
        local_orbitals: orbitals.name(),
    })
}

fn numeric(message: String) -> QError {
    QError::Numeric {
        operation: "embed/fragment/intrinsic".into(),
        message,
    }
}

fn minimal_invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "embed.minimal_basis".into(),
        message,
    }
}

/// `x (xᵀ S x)^{-1/2}`, refusing a set whose metric is near singular.
fn orthonormalised(ctx: &Ctx, x: &Matrix<f64>, overlap: &Matrix<f64>) -> Result<Matrix<f64>> {
    let metric = linear::congruence(overlap, x)?;
    let powers = linear::lowdin(ctx, &metric)?;
    if powers.smallest < OVERLAP_THRESHOLD {
        return Err(numeric(format!(
            "a set of {} vectors to orthonormalise has a metric eigenvalue of {:.3e}, below \
             {OVERLAP_THRESHOLD:e}",
            x.cols(),
            powers.smallest
        )));
    }
    x.matmul(&powers.inverse_half)
}

/// Meta-Löwdin orbitals of the basis with overlap `overlap` divided by
/// `partition`: column `μ` is the orbital made from basis function `μ`
/// (module docs).
///
/// # Errors
/// [`QError::InvalidInput`] for a partition of the wrong length;
/// [`QError::Numeric`] for a stage whose projected functions have a metric
/// eigenvalue below [`OVERLAP_THRESHOLD`], and what the eigensolver raises.
pub(crate) fn meta_lowdin(
    ctx: &Ctx,
    overlap: &Matrix<f64>,
    partition: &ShellPartition,
) -> Result<Matrix<f64>> {
    let nbf = overlap.rows();
    if partition.classes.len() != nbf {
        return Err(QError::InvalidInput {
            field: "embed.shell_partition".into(),
            message: format!(
                "the shell partition classifies {} functions; the basis has {nbf}",
                partition.classes.len()
            ),
        });
    }
    let mut local = Matrix::zeros(nbf, nbf);
    // The orbitals placed so far, as columns, for projecting them out.
    let mut placed: Vec<f64> = Vec::with_capacity(nbf * nbf);
    for class in [ShellClass::Core, ShellClass::Valence, ShellClass::Outer] {
        ctx.check_cancelled()?;
        let members: Vec<usize> = (0..nbf)
            .filter(|&mu| partition.classes[mu] == class)
            .collect();
        if members.is_empty() {
            continue;
        }
        let mut x = Matrix::zeros(nbf, members.len());
        for (col, &mu) in members.iter().enumerate() {
            x.set(mu, col, 1.0);
        }
        if !placed.is_empty() {
            let q = Matrix::from_col_major(nbf, placed.len() / nbf, placed.clone())?;
            x = x.axpy(
                -1.0,
                &q.matmul(&q.transpose().matmul(&overlap.matmul(&x)?)?)?,
            )?;
        }
        let orthonormal = orthonormalised(ctx, &x, overlap).map_err(|error| match error {
            QError::Numeric { message, .. } => QError::Numeric {
                operation: "embed/fragment/meta-lowdin".into(),
                message: format!("the {class:?} functions: {message}"),
            },
            other => other,
        })?;
        for (col, &mu) in members.iter().enumerate() {
            for row in 0..nbf {
                local.set(row, mu, orthonormal.get(row, col));
            }
        }
        placed.extend_from_slice(orthonormal.as_slice());
    }
    Ok(local)
}

/// Orthonormal local orbitals that depend on the basis alone, for a
/// determinant given per spin: Löwdin or meta-Löwdin.
#[derive(Debug, Clone)]
pub(crate) struct LocalBasis {
    /// Column `i` holds the atomic-orbital coefficients of local orbital `i`.
    pub(crate) orthogonalizer: Matrix<f64>,
    /// `S L`: an atomic-orbital density `P` is `(SL)ᵀ P (SL)` in the local
    /// orbitals.
    pub(crate) to_local: Matrix<f64>,
    /// The atom of each local orbital.
    pub(crate) orbital_atoms: Vec<usize>,
}

/// The local orbitals `orbitals` for the basis with overlap `overlap`,
/// without any reference determinant.
///
/// # Errors
/// [`QError::Unsupported`] for intrinsic atomic orbitals, which are built
/// from one set of occupied orbitals; [`QError::Numeric`] for a basis whose
/// smallest overlap eigenvalue is below [`OVERLAP_THRESHOLD`]; and what
/// [`meta_lowdin`] refuses.
pub(crate) fn local_basis(
    ctx: &Ctx,
    overlap: &Matrix<f64>,
    function_atoms: &[usize],
    orbitals: LocalOrbitals<'_>,
) -> Result<LocalBasis> {
    let lowdin = linear::lowdin(ctx, overlap)?;
    if lowdin.smallest < OVERLAP_THRESHOLD {
        return Err(QError::Numeric {
            operation: "embed/fragment".into(),
            message: format!(
                "the smallest overlap eigenvalue is {:.3e}, below {OVERLAP_THRESHOLD:e}: the \
                 basis is too close to linear dependence for orthogonalised functions to \
                 belong to atoms",
                lowdin.smallest
            ),
        });
    }
    let (orthogonalizer, to_local) = match orbitals {
        LocalOrbitals::Lowdin => (lowdin.inverse_half, lowdin.half),
        LocalOrbitals::MetaLowdin(partition) => {
            let local = meta_lowdin(ctx, overlap, partition)?;
            let to_local = overlap.matmul(&local)?;
            (local, to_local)
        }
        LocalOrbitals::Intrinsic(_) => {
            return Err(QError::Unsupported {
                what: "intrinsic atomic orbitals for an unrestricted determinant".into(),
                hint: Some(
                    "intrinsic orbitals are built from one set of occupied orbitals, and the \
                     two spins of an unrestricted determinant have two; use Löwdin or \
                     meta-Löwdin orbitals, which depend on the basis alone"
                        .into(),
                ),
            });
        }
    };
    Ok(LocalBasis {
        orthogonalizer,
        to_local,
        orbital_atoms: function_atoms.to_vec(),
    })
}

/// `S⁻¹ b` for the positive-definite `S`, by its eigenvectors.
fn solve_metric(ctx: &Ctx, overlap: &Matrix<f64>, b: &Matrix<f64>) -> Result<Matrix<f64>> {
    let (values, vectors) = linalg::eigh(ctx, overlap)?;
    if values.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
        return Err(numeric("an overlap matrix is not positive definite".into()));
    }
    let mut scaled = vectors.transpose().matmul(b)?;
    for (k, value) in values.iter().enumerate() {
        for j in 0..scaled.cols() {
            scaled.set(k, j, scaled.get(k, j) / value);
        }
    }
    vectors.matmul(&scaled)
}

/// The intrinsic atomic orbitals of the occupied space against `minimal`,
/// completed atom by atom to an orthonormal basis of the whole space, and
/// the atom of each.
#[allow(
    clippy::too_many_lines,
    reason = "validation, the intrinsic orbitals and their completion, read top to bottom"
)]
fn intrinsic(
    ctx: &Ctx,
    reference: &Reference<'_>,
    occupied: usize,
    minimal: &MinimalBasis,
) -> Result<(Matrix<f64>, Vec<usize>)> {
    let nbf = reference.overlap.rows();
    let m = minimal.function_atoms.len();
    if minimal.overlap.rows() != m
        || minimal.overlap.cols() != m
        || minimal.cross_overlap.rows() != nbf
        || minimal.cross_overlap.cols() != m
    {
        return Err(minimal_invalid(format!(
            "the minimal basis names {m} functions but its overlap is {}x{} and its cross \
             overlap {}x{}, for {nbf} computational functions",
            minimal.overlap.rows(),
            minimal.overlap.cols(),
            minimal.cross_overlap.rows(),
            minimal.cross_overlap.cols()
        )));
    }
    if !minimal.overlap.all_finite() || !minimal.cross_overlap.all_finite() {
        return Err(minimal_invalid(
            "the minimal basis overlaps are not finite".into(),
        ));
    }
    if let Some(&atom) = minimal
        .function_atoms
        .iter()
        .find(|&&a| a >= reference.atoms)
    {
        return Err(minimal_invalid(format!(
            "the minimal basis names atom {atom}; the molecule has {}",
            reference.atoms
        )));
    }
    if m > nbf || occupied > m {
        return Err(minimal_invalid(format!(
            "{m} minimal functions for {nbf} computational functions and {occupied} occupied \
             orbitals: intrinsic orbitals need occupied <= minimal <= computational"
        )));
    }
    let count = |labels: &[usize], atom: usize| labels.iter().filter(|&&a| a == atom).count();
    for atom in 0..reference.atoms {
        let (n_a, m_a) = (
            count(reference.function_atoms, atom),
            count(&minimal.function_atoms, atom),
        );
        if m_a > n_a {
            return Err(minimal_invalid(format!(
                "atom {atom} has {m_a} minimal functions but {n_a} computational ones"
            )));
        }
    }
    let s1 = reference.overlap;
    let mut c = Matrix::zeros(nbf, occupied);
    for mu in 0..nbf {
        for i in 0..occupied {
            c.set(mu, i, reference.coefficients.get(mu, i));
        }
    }
    // P₁₂ = S₁⁻¹ S₁₂; P₂₁ C = S₂⁻¹ S₂₁ C.
    let p12 = solve_metric(ctx, s1, &minimal.cross_overlap)?;
    let into_minimal = solve_metric(
        ctx,
        &minimal.overlap,
        &minimal.cross_overlap.transpose().matmul(&c)?,
    )?;
    let depolarised = orthonormalised(ctx, &p12.matmul(&into_minimal)?, s1)?;
    ctx.check_cancelled()?;
    // O x = C (Cᵀ S₁ x) and Õ x likewise, applied to the columns of P₁₂.
    let apply = |orbitals: &Matrix<f64>, x: &Matrix<f64>| -> Result<Matrix<f64>> {
        orbitals.matmul(&orbitals.transpose().matmul(&s1.matmul(x)?)?)
    };
    let tilde = apply(&depolarised, &p12)?;
    let o_tilde = apply(&c, &tilde)?;
    let o_p = apply(&c, &p12)?;
    // [1 − O − Õ + 2 O Õ] P₁₂.
    let a = p12
        .axpy(-1.0, &o_p)?
        .axpy(-1.0, &tilde)?
        .axpy(2.0, &o_tilde)?;
    let iao = orthonormalised(ctx, &a, s1)?;
    let mut atoms_of = minimal.function_atoms.clone();
    if m == nbf {
        return Ok((iao, atoms_of));
    }

    // The completion: each atom's functions with the intrinsic space
    // projected out, the directions of largest norm kept.
    let mut kept: Vec<Vec<f64>> = Vec::with_capacity(nbf - m);
    for atom in 0..reference.atoms {
        ctx.check_cancelled()?;
        let functions: Vec<usize> = (0..nbf)
            .filter(|&mu| reference.function_atoms[mu] == atom)
            .collect();
        let keep = functions.len() - count(&minimal.function_atoms, atom);
        if keep == 0 {
            continue;
        }
        let mut unit = Matrix::zeros(nbf, functions.len());
        for (col, &mu) in functions.iter().enumerate() {
            unit.set(mu, col, 1.0);
        }
        let projected = unit.axpy(-1.0, &apply(&iao, &unit)?)?;
        let metric = linear::congruence(s1, &projected)?;
        let (values, vectors) = linalg::eigh(ctx, &metric)?;
        let n_a = functions.len();
        let smallest_kept = values[n_a - keep];
        let largest_dropped = if n_a > keep {
            values[n_a - keep - 1].max(0.0)
        } else {
            0.0
        };
        if !(smallest_kept > OVERLAP_THRESHOLD
            && smallest_kept > COMPLETION_SEPARATION * largest_dropped)
        {
            return Err(numeric(format!(
                "atom {atom}: completing the intrinsic orbitals needs {keep} of its {n_a} \
                 functions outside the intrinsic space, but the squared norms there are \
                 {smallest_kept:.3e} (last kept) and {largest_dropped:.3e} (first dropped), not \
                 separated by {COMPLETION_SEPARATION}"
            )));
        }
        for k in (n_a - keep)..n_a {
            let mut column = vec![0.0; nbf];
            for (col, _) in functions.iter().enumerate() {
                let weight = vectors.get(col, k);
                for (mu, out) in column.iter_mut().enumerate() {
                    *out += weight * projected.get(mu, col);
                }
            }
            kept.push(column);
            atoms_of.push(atom);
        }
    }
    let complement = Matrix::from_col_major(nbf, kept.len(), kept.concat())?;
    let complement = orthonormalised(ctx, &complement, s1)?;
    let mut data = Vec::with_capacity(nbf * nbf);
    data.extend_from_slice(iao.as_slice());
    data.extend_from_slice(complement.as_slice());
    let local = Matrix::from_col_major(nbf, nbf, data)?;
    Ok((local, atoms_of))
}

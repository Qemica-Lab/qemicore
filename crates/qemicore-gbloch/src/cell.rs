//! The periodic problem as this route sees it: a fully periodic cell, its
//! atoms, an orbital and an auxiliary Gaussian basis, and a uniform k-mesh.
//!
//! The structure comes from [`qemicore_pbc::Crystal`] and the mesh from
//! [`qemicore_pbc::kpoints`]; nothing about lattices is re-derived here except
//! the enumeration of lattice vectors inside a sphere, which the lattice sums
//! need about arbitrary centres.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::Length;
use qemicore_common::{QError, Result};
use qemicore_mol::{Atom, Molecule};
use qemicore_pbc::Crystal;
use qemicore_pbc::kpoints::{self, MeshSpec};

/// Largest orbital basis, per cell, the dense k-blocked solver accepts.
pub const MAX_BASIS_FUNCTIONS: usize = 256;
/// Largest auxiliary basis, per cell, the dense metric factorisation accepts.
pub const MAX_AUXILIARY_FUNCTIONS: usize = 4096;
/// Largest k-mesh: the fitted tensors are stored for every ordered k-pair.
pub const MAX_K_POINTS: usize = 512;
/// Highest orbital angular momentum the lattice kernels are validated for:
/// f shells, Cartesian or spherical. The kernels are written for any `l`; the
/// ceiling is where their validation stops (`tests/f_shells.rs`).
pub const MAX_ORBITAL_ANGULAR_MOMENTUM: u32 = 3;
/// Highest auxiliary angular momentum the lattice kernels are validated for.
///
/// A product of two f functions reaches `l = 6`, but a fit only spans what
/// its auxiliary set holds, and the vendored fitting sets stop at g for
/// hydrogen to argon. A set with h or i shells (the fourth-row fitting sets)
/// is refused, with or without f shells in the orbital basis.
pub const MAX_AUXILIARY_ANGULAR_MOMENTUM: u32 = 4;

fn unsupported(what: &str, hint: &str) -> QError {
    QError::Unsupported {
        what: what.into(),
        hint: Some(hint.into()),
    }
}

/// A neutral, fully periodic cell with its two Gaussian bases; closed-shell
/// unless it was built with [`Cell::open`] or [`Cell::open_from_basis_sets`].
#[derive(Debug)]
pub struct Cell<'a> {
    crystal: &'a Crystal,
    vectors: [[f64; 3]; 3],
    dual: [[f64; 3]; 3],
    reciprocal: [[f64; 3]; 3],
    volume: f64,
    atoms: Vec<Atom>,
    basis: BasisSet,
    auxiliary: BasisSet,
    electrons: usize,
}

impl<'a> Cell<'a> {
    /// Build the cell with two vendored basis sets named as the molecular
    /// code names them (`"STO-3G"`, `"def2-universal-JKFIT"`).
    ///
    /// # Errors
    /// As [`Cell::from_basis_sets`], and propagates an unknown basis name or an
    /// element the basis does not cover.
    pub fn new(
        ctx: &Ctx,
        crystal: &'a Crystal,
        charge: i32,
        basis: &str,
        auxiliary: &str,
    ) -> Result<Self> {
        Self::named(ctx, crystal, charge, basis, auxiliary, Parity::Even)
    }

    /// [`Cell::new`] for a cell whose electron count may be odd: the cell of
    /// the unrestricted cycles ([`crate::uhf`], [`crate::uks`]) and of
    /// smeared restricted occupations. The restricted cycle with fixed
    /// occupations refuses an odd count itself.
    ///
    /// # Errors
    /// As [`Cell::new`], without the refusal of an odd electron count.
    pub fn open(
        ctx: &Ctx,
        crystal: &'a Crystal,
        charge: i32,
        basis: &str,
        auxiliary: &str,
    ) -> Result<Self> {
        Self::named(ctx, crystal, charge, basis, auxiliary, Parity::Any)
    }

    fn named(
        ctx: &Ctx,
        crystal: &'a Crystal,
        charge: i32,
        basis: &str,
        auxiliary: &str,
        parity: Parity,
    ) -> Result<Self> {
        let atoms = admitted_atoms(ctx, crystal, charge, parity)?;
        let electrons: usize = atoms.iter().map(|a| a.z as usize).sum();
        // The molecule only carries the atoms to the basis builder; its
        // multiplicity is the lowest the electron count allows.
        let multiplicity = if electrons.is_multiple_of(2) { 1 } else { 2 };
        let molecule = Molecule::new(atoms, 0, multiplicity)?;
        let basis = BasisSet::build(basis, &molecule)?;
        let auxiliary = BasisSet::build(auxiliary, &molecule)?;
        Self::build(ctx, crystal, charge, basis, auxiliary, parity)
    }

    /// Build the cell from explicit shell lists, whose centres must be the
    /// crystal's own atoms in the reference cell.
    ///
    /// # Errors
    /// Returns [`QError::Unsupported`] for a slab, wire or isolated cell, a
    /// charged cell, an odd electron count, a shell above the validated
    /// angular momentum, a Cartesian auxiliary shell with `l ≥ 2` or a basis
    /// above the size ceiling, and [`QError::InvalidInput`] for an empty basis
    /// or a shell that is not centred on its atom.
    pub fn from_basis_sets(
        ctx: &Ctx,
        crystal: &'a Crystal,
        charge: i32,
        basis: BasisSet,
        auxiliary: BasisSet,
    ) -> Result<Self> {
        Self::build(ctx, crystal, charge, basis, auxiliary, Parity::Even)
    }

    /// [`Cell::from_basis_sets`] for a cell whose electron count may be odd,
    /// as [`Cell::open`].
    ///
    /// # Errors
    /// As [`Cell::from_basis_sets`], without the refusal of an odd electron
    /// count.
    pub fn open_from_basis_sets(
        ctx: &Ctx,
        crystal: &'a Crystal,
        charge: i32,
        basis: BasisSet,
        auxiliary: BasisSet,
    ) -> Result<Self> {
        Self::build(ctx, crystal, charge, basis, auxiliary, Parity::Any)
    }

    fn build(
        ctx: &Ctx,
        crystal: &'a Crystal,
        charge: i32,
        basis: BasisSet,
        auxiliary: BasisSet,
        parity: Parity,
    ) -> Result<Self> {
        let atoms = admitted_atoms(ctx, crystal, charge, parity)?;
        let electrons: usize = atoms.iter().map(|a| a.z as usize).sum();
        check_basis(&basis, &atoms, "orbital", MAX_ORBITAL_ANGULAR_MOMENTUM)?;
        check_basis(
            &auxiliary,
            &atoms,
            "auxiliary",
            MAX_AUXILIARY_ANGULAR_MOMENTUM,
        )?;
        if basis.n_functions() > MAX_BASIS_FUNCTIONS {
            return Err(unsupported(
                &format!(
                    "{} orbital functions per cell exceed the ceiling of {MAX_BASIS_FUNCTIONS}",
                    basis.n_functions()
                ),
                "the k-blocked solver is dense; use a smaller basis or cell",
            ));
        }
        if auxiliary.n_functions() > MAX_AUXILIARY_FUNCTIONS {
            return Err(unsupported(
                &format!(
                    "{} auxiliary functions per cell exceed the ceiling of \
                     {MAX_AUXILIARY_FUNCTIONS}",
                    auxiliary.n_functions()
                ),
                "the Coulomb metric is factorised densely",
            ));
        }
        if let Some(shell) = auxiliary.shells.iter().find(|s| s.l >= 2 && !s.pure) {
            return Err(unsupported(
                &format!(
                    "a Cartesian auxiliary shell with l = {} carries a charged s-type component",
                    shell.l
                ),
                "its lattice sum cannot be compensated by a Gaussian of the same l; use a \
                 spherical auxiliary set",
            ));
        }
        let lattice = crystal.lattice();
        let vectors = lattice.vectors_bohr();
        let reciprocal = lattice.reciprocal_vectors();
        let dual = reciprocal.map(|v| v.map(|x| x / std::f64::consts::TAU));
        Ok(Self {
            crystal,
            vectors,
            dual,
            reciprocal,
            volume: lattice.volume_bohr3(),
            atoms,
            basis,
            auxiliary,
            electrons,
        })
    }

    /// The crystal this cell was built from.
    #[must_use]
    pub fn crystal(&self) -> &Crystal {
        self.crystal
    }

    /// Lattice vectors `[a, b, c]` in Bohr.
    #[must_use]
    pub fn vectors(&self) -> [[f64; 3]; 3] {
        self.vectors
    }

    /// Reciprocal vectors including `2π`, in Bohr⁻¹.
    #[must_use]
    pub fn reciprocal(&self) -> [[f64; 3]; 3] {
        self.reciprocal
    }

    /// Cell volume in Bohr³.
    #[must_use]
    pub fn volume(&self) -> f64 {
        self.volume
    }

    /// Atoms of the reference cell, positions in Bohr.
    #[must_use]
    pub fn atoms(&self) -> &[Atom] {
        &self.atoms
    }

    /// Orbital basis of the reference cell.
    #[must_use]
    pub fn basis(&self) -> &BasisSet {
        &self.basis
    }

    /// Auxiliary basis of the reference cell.
    #[must_use]
    pub fn auxiliary(&self) -> &BasisSet {
        &self.auxiliary
    }

    /// Electrons per cell, which for the neutral cell is the nuclear charge.
    #[must_use]
    pub fn electrons(&self) -> usize {
        self.electrons
    }

    /// Half the longest body diagonal of the cell, in Bohr.
    pub(crate) fn half_diagonal(&self) -> f64 {
        let a = self.vectors;
        let mut longest = 0.0_f64;
        for (s1, s2) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
            let d = [0, 1, 2].map(|c| a[0][c] + s1 * a[1][c] + s2 * a[2][c]);
            longest = longest.max((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt());
        }
        0.5 * longest
    }

    /// Lattice translations `T` with `|T − centre| ≤ radius`, in a fixed order.
    pub(crate) fn translations(&self, centre: [f64; 3], radius: f64) -> Result<Vec<[f64; 3]>> {
        lattice_points(&self.vectors, &self.dual, centre, radius)
    }

    /// The lattice vectors and their duals, as [`lattice_points`] reads them:
    /// what [`Self::translations`] is computed from, for a caller that
    /// outlives the cell's borrow.
    pub(crate) fn lattice(&self) -> ([[f64; 3]; 3], [[f64; 3]; 3]) {
        (self.vectors, self.dual)
    }

    /// Reciprocal lattice vectors `G` with `|G − centre| ≤ radius`.
    pub(crate) fn reciprocal_points(&self, centre: [f64; 3], radius: f64) -> Result<Vec<[f64; 3]>> {
        let dual = self.vectors.map(|v| v.map(|x| x / std::f64::consts::TAU));
        lattice_points(&self.reciprocal, &dual, centre, radius)
    }
}

/// Whether a cell may hold an odd number of electrons.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Parity {
    /// Only even counts: the closed-shell restricted cycle.
    Even,
    /// Any count.
    Any,
}

/// The crystal's atoms, after the refusals that do not depend on a basis.
fn admitted_atoms(ctx: &Ctx, crystal: &Crystal, charge: i32, parity: Parity) -> Result<Vec<Atom>> {
    if crystal.periodic() != [true; 3] {
        return Err(unsupported(
            "a slab, wire or isolated cell in the Gaussian Bloch route",
            "the Coulomb lattice sums are implemented for three periodic directions only",
        ));
    }
    if charge != 0 {
        return Err(unsupported(
            &format!("a cell of net charge {charge} in the Gaussian Bloch route"),
            "a charged cell needs a compensating background and a finite-size correction, \
             neither of which is implemented here",
        ));
    }
    let atoms = crystal.cartesian_atoms(ctx)?;
    if atoms.is_empty() {
        return Err(QError::InvalidInput {
            field: "gbloch.cell".into(),
            message: "the cell has no atoms".into(),
        });
    }
    let electrons: usize = atoms.iter().map(|a| a.z as usize).sum();
    if parity == Parity::Even && !electrons.is_multiple_of(2) {
        return Err(unsupported(
            &format!("{electrons} electrons per cell in restricted Hartree-Fock"),
            "an odd count is an open shell or a metal: build the cell with Cell::open for the \
             unrestricted cycle or for smeared occupations",
        ));
    }
    Ok(atoms)
}

fn check_basis(basis: &BasisSet, atoms: &[Atom], role: &str, ceiling: u32) -> Result<()> {
    if basis.n_functions() == 0 {
        return Err(QError::InvalidInput {
            field: format!("gbloch.{role}_basis"),
            message: "the basis has no functions".into(),
        });
    }
    for shell in &basis.shells {
        if shell.l > ceiling {
            return Err(unsupported(
                &format!("a shell with l = {} in the {role} basis", shell.l),
                &format!("the lattice kernels are validated to l = {ceiling} for this role"),
            ));
        }
        let centred = atoms
            .get(shell.atom)
            .is_some_and(|atom| atom.position.distance(&shell.center) < 1e-9);
        if !centred {
            return Err(QError::InvalidInput {
                field: format!("gbloch.{role}_basis"),
                message: format!("a shell names atom {} but is not centred on it", shell.atom),
            });
        }
    }
    Ok(())
}

/// Round a small real to the integer lattice index it bounds.
#[allow(clippy::cast_possible_truncation)] // Checked against the range first.
fn index(value: f64) -> Result<i64> {
    if value.is_finite() && value.abs() < 1e6 {
        Ok(value as i64)
    } else {
        Err(QError::Numeric {
            operation: "gbloch::lattice_points".into(),
            message: "a lattice sum would need more than a million images along one axis".into(),
        })
    }
}

/// Every `v = Σ nᵢ basisᵢ` with `|v − centre| ≤ radius`, ordered by `n`.
///
/// `dual` satisfies `basisᵢ · dualⱼ = δᵢⱼ`, so `nᵢ = v · dualᵢ` and the sphere
/// bounds each index by `radius · |dualᵢ|` about `centre · dualᵢ`.
pub(crate) fn lattice_points(
    basis: &[[f64; 3]; 3],
    dual: &[[f64; 3]; 3],
    centre: [f64; 3],
    radius: f64,
) -> Result<Vec<[f64; 3]>> {
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mut bounds = [(0_i64, 0_i64); 3];
    for (bound, d) in bounds.iter_mut().zip(dual) {
        let (mid, half) = (dot(centre, *d), radius * dot(*d, *d).sqrt());
        *bound = (index((mid - half).floor())?, index((mid + half).ceil())?);
    }
    let mut out = Vec::new();
    for n0 in bounds[0].0..=bounds[0].1 {
        for n1 in bounds[1].0..=bounds[1].1 {
            for n2 in bounds[2].0..=bounds[2].1 {
                let n = [n0 as f64, n1 as f64, n2 as f64];
                let mut v = [0.0; 3];
                for (c, slot) in v.iter_mut().enumerate() {
                    *slot = n[0] * basis[0][c] + n[1] * basis[1][c] + n[2] * basis[2][c];
                }
                let d = [v[0] - centre[0], v[1] - centre[1], v[2] - centre[2]];
                if dot(d, d) <= radius * radius {
                    out.push(v);
                }
            }
        }
    }
    Ok(out)
}

/// A uniform k-mesh with the bookkeeping of momentum transfers.
///
/// Every difference `k_j − k_i` of two mesh points is, modulo a reciprocal
/// lattice vector, one of `N_k` transfers `q` on the Γ-centred mesh of the same
/// divisions; the fitted tensors are organised by that index.
#[derive(Debug, Clone, PartialEq)]
pub struct KPoints {
    divisions: [u32; 3],
    fractional: Vec<[f64; 3]>,
    cartesian: Vec<[f64; 3]>,
    transfer: Vec<usize>,
    transfers: Vec<[f64; 3]>,
    supercell: [[f64; 3]; 3],
}

impl KPoints {
    /// The Γ point alone.
    ///
    /// # Errors
    /// As [`KPoints::new`].
    pub fn gamma(ctx: &Ctx, cell: &Cell<'_>) -> Result<Self> {
        Self::new(
            ctx,
            cell,
            MeshSpec {
                divisions: [1; 3],
                centering: kpoints::Centering::Gamma,
                half_shift: [false; 3],
            },
        )
    }

    /// The full uniform mesh `spec` describes, with no symmetry reduction.
    ///
    /// # Errors
    /// Propagates the mesh builder's refusals and returns
    /// [`QError::Unsupported`] above [`MAX_K_POINTS`] and for a mesh that does
    /// not contain the zone centre.
    pub fn new(ctx: &Ctx, cell: &Cell<'_>, spec: MeshSpec) -> Result<Self> {
        let mesh = kpoints::build(ctx, cell.crystal, spec, &[], false, Length::bohr(1e-7))?;
        let points = mesh.points();
        if points.len() > MAX_K_POINTS {
            return Err(unsupported(
                &format!(
                    "{} k-points exceed the ceiling of {MAX_K_POINTS}",
                    points.len()
                ),
                "the fitted tensors are stored for every ordered pair of k-points",
            ));
        }
        if points.iter().any(|p| p.multiplicity != 1) {
            return Err(QError::Internal {
                location: "gbloch::KPoints::new".into(),
                message: "the unreduced mesh returned a point of multiplicity above one".into(),
            });
        }
        if !points
            .iter()
            .any(|p| p.fractional.iter().all(|f| f.abs() < 1e-12))
        {
            return Err(unsupported(
                "a k-mesh that does not contain the zone centre",
                "shifted meshes are not validated in this route; use Γ centring without half shifts",
            ));
        }
        let n = spec.divisions;
        let b = cell.reciprocal;
        let to_cartesian = |f: [f64; 3]| {
            let mut k = [0.0; 3];
            for (c, slot) in k.iter_mut().enumerate() {
                *slot = f[0] * b[0][c] + f[1] * b[1][c] + f[2] * b[2][c];
            }
            k
        };
        let fractional: Vec<[f64; 3]> = points.iter().map(|p| p.fractional).collect();
        let cartesian = fractional.iter().map(|&f| to_cartesian(f)).collect();
        let sizes = n.map(i64::from);
        let mut transfer = Vec::with_capacity(fractional.len() * fractional.len());
        for fi in &fractional {
            for fj in &fractional {
                let mut flat = 0_usize;
                for c in 0..3 {
                    let steps = index(((fj[c] - fi[c]) * f64::from(n[c])).round())?;
                    let folded = usize::try_from(steps.rem_euclid(sizes[c])).unwrap_or(0);
                    flat = flat * n[c] as usize + folded;
                }
                transfer.push(flat);
            }
        }
        let mut transfers = Vec::with_capacity(fractional.len());
        for d0 in 0..n[0] {
            for d1 in 0..n[1] {
                for d2 in 0..n[2] {
                    transfers.push(to_cartesian([
                        f64::from(d0) / f64::from(n[0]),
                        f64::from(d1) / f64::from(n[1]),
                        f64::from(d2) / f64::from(n[2]),
                    ]));
                }
            }
        }
        let a = cell.vectors;
        let supercell = [0, 1, 2].map(|i| a[i].map(|x| x * f64::from(n[i])));
        Ok(Self {
            divisions: n,
            fractional,
            cartesian,
            transfer,
            transfers,
            supercell,
        })
    }

    /// Number of k-points, each of weight `1/len`.
    #[must_use]
    pub fn len(&self) -> usize {
        self.fractional.len()
    }

    /// Whether the mesh is empty, which a built mesh never is.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.fractional.is_empty()
    }

    /// Mesh divisions along the three reciprocal vectors.
    #[must_use]
    pub fn divisions(&self) -> [u32; 3] {
        self.divisions
    }

    /// Fractional coordinates of the k-points.
    #[must_use]
    pub fn fractional(&self) -> &[[f64; 3]] {
        &self.fractional
    }

    /// Cartesian k-points in Bohr⁻¹.
    #[must_use]
    pub fn cartesian(&self) -> &[[f64; 3]] {
        &self.cartesian
    }

    /// Index of the transfer `q ≡ k_j − k_i`.
    #[must_use]
    pub fn transfer(&self, i: usize, j: usize) -> usize {
        self.transfer[i * self.len() + j]
    }

    /// The transfers `q` in Cartesian Bohr⁻¹; index 0 is `q = 0`.
    #[must_use]
    pub fn transfers(&self) -> &[[f64; 3]] {
        &self.transfers
    }

    /// Lattice vectors of the supercell the mesh is the Γ point of, in Bohr.
    #[must_use]
    pub fn supercell(&self) -> [[f64; 3]; 3] {
        self.supercell
    }
}

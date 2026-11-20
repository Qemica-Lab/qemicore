//! A lattice model on a finite periodic cluster, and its restricted
//! Hartree–Fock solution: the common input of the periodic embeddings (the
//! "Embedding" stage of the pipeline).
//!
//! # The model
//!
//! `n` orthonormal real orbitals per cell, `L₁ × L₂ × L₃` cells, and
//!
//! ```text
//! H = Σ_c Σ_R Σ_ij t_ij(R) a†_{c,iσ} a_{c+R,jσ}
//!   + ½ Σ_c Σ_ij U_ij  a†_{ciσ} a†_{cjτ} a_{cjτ} a_{ciσ}
//!   + ½ Σ_c Σ_{i≠j} J_ij (a†_{ciσ} a†_{cjτ} a_{ciτ} a_{cjσ} + a†_{ciσ} a†_{ciτ} a_{cjτ} a_{cjσ})
//!   + ½ Σ_c Σ_{R≠0} Σ_ij V_ij(R) n_{c,i} n_{c+R,j} ,
//! ```
//!
//! summed over spins. In the chemists' notation of the rest of the crate the
//! two-electron integrals are `(ii|jj) = U_ij` within a cell, `(ij|ji) =
//! (ij|ij) = J_ij` for `i ≠ j` within a cell and `(i0 i0|jR jR) = V_ij(R)`;
//! every other integral is zero. `U_ii` is the Hubbard `U`, `U_ij` the
//! inter-orbital `U′`, `J_ij` Hund's exchange with its pair-hopping partner
//! (the Kanamori form; rotationally invariant when `U′ = U − 2J`). These are
//! exactly the elements `qemicore_wannier::interactions` computes, so a
//! downfolded [`qemicore_wannier::model::Model`] becomes a [`Lattice`] by
//! [`from_model`] without a convention changing hands.
//!
//! Hoppings are **real**. A model with complex `H(R)` is refused: every
//! solver this crate hands a Hamiltonian to works in real arithmetic.
//!
//! # The cluster and its k points
//!
//! The cluster is periodic or antiperiodic along each axis. Its Bloch
//! momenta are `k_d = (m_d + s_d) / L_d` in reciprocal fractional
//! coordinates, with `s_d = 0` for a periodic and `½` for an antiperiodic
//! axis, and
//!
//! ```text
//! H_ij(k) = Σ_R t_ij(R) exp(2πi k·R) ,   D_ij(R) = (1/N) Σ_k D_ij(k) exp(−2πi k·R) .
//! ```
//!
//! A hopping longer than the cluster folds onto it, which is what sampling
//! `H(k)` on the cluster's mesh means; for a Wannier model built with
//! Wigner–Seitz degeneracies this is the interpolated Hamiltonian at the
//! cluster's k points, exactly.
//!
//! # The mean field
//!
//! [`run`] is restricted Hartree–Fock with translational symmetry: the Fock
//! matrix `F(R) = t(R) + G(R)` with
//!
//! ```text
//! G_pq(0) = Σ_rs [2 (pq|rs) − (pr|qs)] D_rs(0) + δ_pq 2 Σ_R Σ_r V_pr(R) D_rr(0) ,
//! G_pq(R) = − V_pq(R) D_pq(R)   (R ≠ 0),
//! ```
//!
//! is diagonalised at every k, the lowest `N_cells · n_e / 2` levels over the
//! whole mesh are filled, and the density is iterated with linear mixing
//! until it stops changing. The energy per cell is
//! `2 Σ_R Σ_pq [t(R) + ½ G(R)]_pq D_pq(R)`.
//!
//! A determinant needs a closed shell. When the highest filled and the lowest
//! empty level of the mesh are closer than [`GAP_TOLERANCE`] the reference is
//! open-shell and is refused by name — the half-filled chain is closed for
//! `4m + 2` sites with periodic and for `4m` sites with antiperiodic
//! boundaries. Spin-polarised and symmetry-broken mean fields are not
//! implemented.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::complex::Complex;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::hermitian;
use qemicore_wannier::interpolate::TightBinding;
use qemicore_wannier::model::Model;

pub use qemicore_wannier::model::{Basis, ErrorTerm};

/// Most orbitals a cell may hold.
pub const MAX_CELL_ORBITALS: usize = 16;

/// Most orbitals the whole cluster may hold: the embeddings build a dense
/// real-space density of that dimension.
pub const MAX_LATTICE_ORBITALS: usize = 2048;

/// Smallest gap between the highest filled and the lowest empty level of the
/// mesh, relative to `max(1, largest |level|)`, that still counts as a closed
/// shell.
pub const GAP_TOLERANCE: f64 = 1e-8;

/// Largest asymmetry accepted in a hopping, interaction or inter-site table,
/// relative to its largest element.
pub const SYMMETRY_TOLERANCE: f64 = 1e-8;

/// How the cluster closes along one axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Boundary {
    /// `ψ(r + L) = ψ(r)`.
    Periodic,
    /// `ψ(r + L) = −ψ(r)`: a hopping across the boundary changes sign.
    Antiperiodic,
}

/// One block of the one-electron Hamiltonian.
#[derive(Debug, Clone, PartialEq)]
pub struct Hopping {
    /// The lattice vector `R`, in cells.
    pub vector: [i32; 3],
    /// `matrix[i * n + j]` is `t_ij(R) = ⟨i, 0| h |j, R⟩`.
    pub matrix: Vec<f64>,
}

/// Density–density interaction between the home cell and another.
#[derive(Debug, Clone, PartialEq)]
pub struct Intersite {
    /// The lattice vector `R`, in cells; not zero on the cluster.
    pub vector: [i32; 3],
    /// `values[i * n + j]` is `V_ij(R)`.
    pub values: Vec<f64>,
}

/// The two-electron part of a lattice model.
#[derive(Debug, Clone, PartialEq)]
pub struct Interaction {
    /// `density[i * n + j]` is `U_ij = (ii|jj)` within a cell.
    pub density: Vec<f64>,
    /// `exchange[i * n + j]` is `J_ij = (ij|ji)` within a cell, `i ≠ j`. The
    /// diagonal is not read.
    pub exchange: Vec<f64>,
    /// Inter-site density–density terms; the list holds `−R` with the
    /// transposed table for every `R`.
    pub intersite: Vec<Intersite>,
}

impl Interaction {
    /// No interaction among `orbitals` orbitals.
    #[must_use]
    pub fn none(orbitals: usize) -> Self {
        Self {
            density: vec![0.0; orbitals * orbitals],
            exchange: vec![0.0; orbitals * orbitals],
            intersite: Vec::new(),
        }
    }
}

/// A lattice model on a finite cluster.
#[derive(Debug, Clone, PartialEq)]
pub struct Lattice {
    /// Orbitals per cell, `n`.
    pub orbitals: usize,
    /// Cells along each axis.
    pub cells: [usize; 3],
    /// How the cluster closes along each axis.
    pub boundary: [Boundary; 3],
    /// The one-electron Hamiltonian; holds `−R` with the transposed block for
    /// every `R`.
    pub hoppings: Vec<Hopping>,
    /// The two-electron Hamiltonian.
    pub interaction: Interaction,
    /// Electrons per cell, both spins.
    pub electrons_per_cell: f64,
    /// Error terms the model arrived with: those of the downfolding that
    /// produced it, unchanged. Empty for a model written down directly.
    pub inherited: Vec<ErrorTerm>,
    /// What was assumed or left out when the model was assembled.
    pub notes: Vec<String>,
}

/// Parameters of a Hubbard-class model with one site per cell.
#[derive(Debug, Clone, PartialEq)]
pub struct HubbardParameters {
    /// Orbitals on the site.
    pub orbitals: usize,
    /// Nearest-neighbour hopping amplitude `t` between like orbitals: the
    /// Hamiltonian holds `−t`.
    pub hopping: f64,
    /// On-site energy of each orbital; empty for all zero.
    pub levels: Vec<f64>,
    /// Intra-orbital repulsion `U`.
    pub u: f64,
    /// Inter-orbital repulsion `U′`.
    pub u_prime: f64,
    /// Hund's exchange and pair hopping `J`.
    pub j: f64,
    /// Nearest-neighbour density–density repulsion `V`, between all orbitals.
    pub v: f64,
    /// Electrons per site, both spins.
    pub electrons: f64,
}

impl HubbardParameters {
    /// The one-band model with hopping `t` and repulsion `u` at half filling.
    #[must_use]
    pub fn one_band(hopping: f64, u: f64) -> Self {
        Self {
            orbitals: 1,
            hopping,
            levels: Vec::new(),
            u,
            u_prime: 0.0,
            j: 0.0,
            v: 0.0,
            electrons: 1.0,
        }
    }
}

/// Which part of a downfolded model becomes the lattice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reduction {
    /// Every hopping and every interaction element the model carries.
    Full,
    /// The model's Hubbard-class reduction: on-site blocks, nearest-neighbour
    /// hoppings and the on-site `U_ii` only. What that drops is in the
    /// model's `hubbard.*` error terms, which are inherited.
    Hubbard,
}

/// Convergence controls of the lattice mean field.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Largest change of a density element between iterations at
    /// convergence.
    pub convergence: f64,
    /// Fock builds allowed.
    pub max_iterations: u32,
    /// Fraction of the new density taken at each iteration, in `(0, 1]`.
    pub mixing: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            convergence: 1e-10,
            max_iterations: 200,
            mixing: 0.5,
        }
    }
}

/// Levels of a one-electron Hamiltonian on the cluster's mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct Bands {
    /// The mesh, in reciprocal fractional coordinates.
    pub kpoints: Vec<[f64; 3]>,
    /// `eigenvalues[k][band]`, ascending.
    pub eigenvalues: Vec<Vec<f64>>,
}

impl Bands {
    /// The density of states per cell and spin on `energies`, each level a
    /// normalised Gaussian of standard deviation `broadening`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a broadening that is not positive and
    /// finite.
    pub fn density_of_states(&self, energies: &[f64], broadening: f64) -> Result<Vec<f64>> {
        if !(broadening.is_finite() && broadening > 0.0) {
            return Err(invalid(
                "embed.lattice.broadening",
                format!("a broadening is a positive finite energy; got {broadening:e}"),
            ));
        }
        let norm =
            1.0 / (broadening * std::f64::consts::TAU.sqrt() * self.kpoints.len().max(1) as f64);
        Ok(energies
            .iter()
            .map(|&e| {
                let mut acc = 0.0;
                for levels in &self.eigenvalues {
                    for &level in levels {
                        let x = (e - level) / broadening;
                        acc += (-0.5 * x * x).exp();
                    }
                }
                acc * norm
            })
            .collect())
    }

    /// Every level of the mesh, ascending.
    #[must_use]
    pub fn levels(&self) -> Vec<f64> {
        let mut all: Vec<f64> = self.eigenvalues.iter().flatten().copied().collect();
        all.sort_by(f64::total_cmp);
        all
    }
}

/// The restricted Hartree–Fock solution of a lattice model.
#[derive(Debug, Clone, PartialEq)]
pub struct MeanField {
    /// Energy per cell.
    pub energy_per_cell: f64,
    /// Its one-electron part, `2 Σ_R tr[t(R) D(R)ᵀ]`.
    pub one_electron_energy: f64,
    /// The Fock matrix `F(R) = t(R) + G(R)`.
    pub fock: Vec<Hopping>,
    /// The per-spin density `D_ij(R) = ⟨a†_{jR} a_{i0}⟩` for `R = 0` and every
    /// vector of the hoppings and the inter-site interaction.
    pub density: Vec<Hopping>,
    /// Levels of the Fock matrix on the mesh.
    pub bands: Bands,
    /// Electron pairs on the whole cluster.
    pub pairs: usize,
    /// The highest filled level.
    pub highest_occupied: f64,
    /// The lowest empty level; infinite when every level is filled.
    pub lowest_empty: f64,
    /// The middle of the gap: the chemical potential of the mean field.
    pub fermi_level: f64,
    /// Fock builds taken.
    pub iterations: u32,
    /// Largest change of a density element at the last iteration.
    pub residual: f64,
}

pub(crate) fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn numeric(message: String) -> QError {
    QError::Numeric {
        operation: "embed/lattice".into(),
        message,
    }
}

fn negated(r: [i32; 3]) -> [i32; 3] {
    [-r[0], -r[1], -r[2]]
}

/// `exp(2πi k·R)`.
pub(crate) fn phase(k: [f64; 3], r: [i32; 3]) -> Complex {
    let angle = std::f64::consts::TAU
        * (k[0] * f64::from(r[0]) + k[1] * f64::from(r[1]) + k[2] * f64::from(r[2]));
    Complex::new(angle.cos(), angle.sin())
}

/// Largest `|a_ij − b_ji|` over two `n × n` tables.
fn transpose_defect(a: &[f64], b: &[f64], n: usize) -> f64 {
    let mut worst = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            worst = worst.max((a[i * n + j] - b[j * n + i]).abs());
        }
    }
    worst
}

fn largest(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
}

impl Lattice {
    /// Cells in the cluster.
    #[must_use]
    pub fn cell_count(&self) -> usize {
        self.cells[0] * self.cells[1] * self.cells[2]
    }

    /// Orbitals in the cluster.
    #[must_use]
    pub fn size(&self) -> usize {
        self.cell_count() * self.orbitals
    }

    /// The cell at index `cell`, as coordinates.
    pub(crate) fn coordinates(&self, cell: usize) -> [usize; 3] {
        let [_, l1, l2] = self.cells;
        [cell / (l1 * l2), (cell / l2) % l1, cell % l2]
    }

    /// `R` reduced into the cluster, as a cell index.
    fn folded(&self, r: [i32; 3]) -> usize {
        let mut index = 0;
        for (&cells, &component) in self.cells.iter().zip(&r) {
            let length = i64::try_from(cells).unwrap_or(i64::MAX);
            let reduced = usize::try_from(i64::from(component).rem_euclid(length)).unwrap_or(0);
            index = index * cells + reduced;
        }
        index
    }

    /// The cluster's Bloch momenta, the last axis fastest.
    #[must_use]
    pub fn kpoints(&self) -> Vec<[f64; 3]> {
        let shift = self.boundary.map(|b| match b {
            Boundary::Periodic => 0.0,
            Boundary::Antiperiodic => 0.5,
        });
        (0..self.cell_count())
            .map(|index| {
                let m = self.coordinates(index);
                [
                    (m[0] as f64 + shift[0]) / self.cells[0] as f64,
                    (m[1] as f64 + shift[1]) / self.cells[1] as f64,
                    (m[2] as f64 + shift[2]) / self.cells[2] as f64,
                ]
            })
            .collect()
    }

    /// The electron pairs the filling puts on the cluster.
    ///
    /// # Errors
    /// [`QError::Unsupported`] when the cluster does not hold an even whole
    /// number of electrons.
    pub fn pairs(&self) -> Result<usize> {
        let electrons = self.electrons_per_cell * self.cell_count() as f64;
        let half = 0.5 * electrons;
        if (half - half.round()).abs() > 1e-9 {
            return Err(QError::Unsupported {
                what: format!(
                    "a lattice reference with {electrons} electrons on {} cells: only an even \
                     whole number is a closed-shell determinant",
                    self.cell_count()
                ),
                hint: Some(
                    "choose a cluster on which the filling gives whole electron pairs; odd and \
                     fractional electron counts need an open-shell or thermal reference that is \
                     not implemented"
                        .into(),
                ),
            });
        }
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "validated to lie between zero and the orbital count of the cluster"
        )]
        Ok(half.round() as usize)
    }

    /// Check the shapes, symmetries and sizes of the model.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a table of the wrong size or with a
    /// non-finite element, a repeated lattice vector, a hopping or inter-site
    /// table without its reverse, an inter-site vector that folds onto the
    /// home cell, and a filling outside `[0, 2n]`; [`QError::Unsupported`]
    /// above [`MAX_CELL_ORBITALS`] or [`MAX_LATTICE_ORBITALS`].
    #[allow(
        clippy::too_many_lines,
        reason = "one check after another, each with its own message"
    )]
    pub fn validate(&self) -> Result<()> {
        let n = self.orbitals;
        if n == 0 || self.cells.contains(&0) {
            return Err(invalid(
                "embed.lattice",
                "a lattice needs at least one orbital and one cell along each axis".into(),
            ));
        }
        let total = self
            .cells
            .iter()
            .try_fold(n, |acc, &l| acc.checked_mul(l))
            .unwrap_or(usize::MAX);
        if n > MAX_CELL_ORBITALS || total > MAX_LATTICE_ORBITALS {
            return Err(QError::Unsupported {
                what: format!(
                    "a lattice of {n} orbitals per cell and {total} in all; the ceilings are \
                     {MAX_CELL_ORBITALS} and {MAX_LATTICE_ORBITALS}"
                ),
                hint: Some("use a smaller cluster".into()),
            });
        }
        if self.cells.iter().any(|&l| i32::try_from(l).is_err()) {
            return Err(invalid("embed.lattice.cells", "too many cells".into()));
        }
        let square = n * n;
        for (index, hop) in self.hoppings.iter().enumerate() {
            if hop.matrix.len() != square || hop.matrix.iter().any(|v| !v.is_finite()) {
                return Err(invalid(
                    "embed.lattice.hoppings",
                    format!("block {index} is not a finite {n}x{n} table"),
                ));
            }
            if self.hoppings[..index]
                .iter()
                .any(|other| other.vector == hop.vector)
            {
                return Err(invalid(
                    "embed.lattice.hoppings",
                    format!("the lattice vector {:?} is listed twice", hop.vector),
                ));
            }
        }
        let scale = self
            .hoppings
            .iter()
            .fold(0.0_f64, |m, hop| m.max(largest(&hop.matrix)));
        for hop in &self.hoppings {
            let reverse = self
                .hoppings
                .iter()
                .find(|other| other.vector == negated(hop.vector));
            let defect = reverse.map_or(f64::INFINITY, |other| {
                transpose_defect(&hop.matrix, &other.matrix, n)
            });
            if defect > SYMMETRY_TOLERANCE * scale {
                return Err(invalid(
                    "embed.lattice.hoppings",
                    format!(
                        "the block at {:?} is not the transpose of the block at the opposite \
                         vector (largest difference {defect:.3e}): the Hamiltonian is not \
                         Hermitian",
                        hop.vector
                    ),
                ));
            }
        }
        let v = &self.interaction;
        if v.density.len() != square
            || v.exchange.len() != square
            || v.density.iter().chain(&v.exchange).any(|x| !x.is_finite())
        {
            return Err(invalid(
                "embed.lattice.interaction",
                format!("the on-site tables are not finite {n}x{n} tables"),
            ));
        }
        let on_site = largest(&v.density).max(largest(&v.exchange));
        if transpose_defect(&v.density, &v.density, n) > SYMMETRY_TOLERANCE * on_site
            || transpose_defect(&v.exchange, &v.exchange, n) > SYMMETRY_TOLERANCE * on_site
        {
            return Err(invalid(
                "embed.lattice.interaction",
                "the on-site density or exchange table is not symmetric".into(),
            ));
        }
        let between = v
            .intersite
            .iter()
            .fold(0.0_f64, |m, term| m.max(largest(&term.values)));
        for (index, term) in v.intersite.iter().enumerate() {
            if term.values.len() != square || term.values.iter().any(|x| !x.is_finite()) {
                return Err(invalid(
                    "embed.lattice.interaction.intersite",
                    format!("table {index} is not a finite {n}x{n} table"),
                ));
            }
            if self.folded(term.vector) == 0 {
                return Err(invalid(
                    "embed.lattice.interaction.intersite",
                    format!(
                        "the vector {:?} folds onto the home cell of a {:?} cluster: an orbital \
                         would repel its own periodic image",
                        term.vector, self.cells
                    ),
                ));
            }
            if v.intersite[..index]
                .iter()
                .any(|other| other.vector == term.vector)
            {
                return Err(invalid(
                    "embed.lattice.interaction.intersite",
                    format!("the lattice vector {:?} is listed twice", term.vector),
                ));
            }
            let reverse = v
                .intersite
                .iter()
                .find(|other| other.vector == negated(term.vector));
            let defect = reverse.map_or(f64::INFINITY, |other| {
                transpose_defect(&term.values, &other.values, n)
            });
            if defect > SYMMETRY_TOLERANCE * between {
                return Err(invalid(
                    "embed.lattice.interaction.intersite",
                    format!(
                        "the table at {:?} is not the transpose of the table at the opposite \
                         vector",
                        term.vector
                    ),
                ));
            }
        }
        let electrons = self.electrons_per_cell;
        if !(electrons.is_finite() && electrons >= 0.0 && electrons <= 2.0 * n as f64) {
            return Err(invalid(
                "embed.lattice.electrons_per_cell",
                format!("{electrons} electrons in a cell of {n} orbitals"),
            ));
        }
        Ok(())
    }

    /// The same model with `factors[0] × factors[1] × factors[2]` cells
    /// merged into one, sub-cell by sub-cell (the last axis fastest) and
    /// orbital by orbital within each.
    ///
    /// The embeddings take the cell as the fragment, so this is how a
    /// multi-site fragment is chosen. Inter-site interactions between
    /// sub-cells of one merged cell become on-site ones, and are then treated
    /// exactly by a fragment solver.
    ///
    /// # Errors
    /// Everything [`Self::validate`] refuses, for this model and for the
    /// merged one, and [`QError::InvalidInput`] for factors that do not
    /// divide the cluster.
    #[allow(
        clippy::too_many_lines,
        reason = "hoppings, on-site and inter-site tables folded in one pass over the sub-cells"
    )]
    pub fn supercell(&self, factors: [usize; 3]) -> Result<Self> {
        self.validate()?;
        if factors
            .iter()
            .zip(&self.cells)
            .any(|(&f, &l)| f == 0 || l % f != 0)
        {
            return Err(invalid(
                "embed.lattice.supercell",
                format!(
                    "{factors:?} does not divide a cluster of {:?} cells",
                    self.cells
                ),
            ));
        }
        let n = self.orbitals;
        let sub = factors[0] * factors[1] * factors[2];
        let merged = n * sub;
        let position = |a: usize| {
            [
                a / (factors[1] * factors[2]),
                (a / factors[2]) % factors[1],
                a % factors[2],
            ]
        };
        // Where sub-cell `a` displaced by `r` lands: the merged lattice
        // vector and the sub-cell there.
        let landing = |a: usize, r: [i32; 3]| -> ([i32; 3], usize) {
            let p = position(a);
            let mut vector = [0_i32; 3];
            let mut b = 0;
            for d in 0..3 {
                let f = i64::try_from(factors[d]).unwrap_or(1);
                let target = i64::try_from(p[d]).unwrap_or(0) + i64::from(r[d]);
                vector[d] = i32::try_from(target.div_euclid(f)).unwrap_or(0);
                b = b * factors[d] + usize::try_from(target.rem_euclid(f)).unwrap_or(0);
            }
            (vector, b)
        };
        let mut hoppings: Vec<Hopping> = Vec::new();
        let mut intersite: Vec<Intersite> = Vec::new();
        let mut interaction = Interaction::none(merged);
        for a in 0..sub {
            for i in 0..n {
                for j in 0..n {
                    let (row, col) = (a * n + i, a * n + j);
                    interaction.density[row * merged + col] = self.interaction.density[i * n + j];
                    interaction.exchange[row * merged + col] = self.interaction.exchange[i * n + j];
                }
            }
            for hop in &self.hoppings {
                let (vector, b) = landing(a, hop.vector);
                let found = hoppings.iter().position(|h| h.vector == vector);
                let slot = found.unwrap_or_else(|| {
                    hoppings.push(Hopping {
                        vector,
                        matrix: vec![0.0; merged * merged],
                    });
                    hoppings.len() - 1
                });
                for i in 0..n {
                    for j in 0..n {
                        hoppings[slot].matrix[(a * n + i) * merged + b * n + j] +=
                            hop.matrix[i * n + j];
                    }
                }
            }
            for term in &self.interaction.intersite {
                let (vector, b) = landing(a, term.vector);
                if vector == [0, 0, 0] {
                    for i in 0..n {
                        for j in 0..n {
                            interaction.density[(a * n + i) * merged + b * n + j] +=
                                term.values[i * n + j];
                        }
                    }
                    continue;
                }
                let found = intersite.iter().position(|t| t.vector == vector);
                let slot = found.unwrap_or_else(|| {
                    intersite.push(Intersite {
                        vector,
                        values: vec![0.0; merged * merged],
                    });
                    intersite.len() - 1
                });
                for i in 0..n {
                    for j in 0..n {
                        intersite[slot].values[(a * n + i) * merged + b * n + j] +=
                            term.values[i * n + j];
                    }
                }
            }
        }
        interaction.intersite = intersite;
        let out = Self {
            orbitals: merged,
            cells: [
                self.cells[0] / factors[0],
                self.cells[1] / factors[1],
                self.cells[2] / factors[2],
            ],
            boundary: self.boundary,
            hoppings,
            interaction,
            electrons_per_cell: self.electrons_per_cell * sub as f64,
            inherited: self.inherited.clone(),
            notes: self.notes.clone(),
        };
        out.validate()?;
        Ok(out)
    }

    /// The on-site two-electron integrals `(pq|rs)` of one cell, flat `n⁴`.
    pub(crate) fn local_integrals(&self) -> Vec<f64> {
        let n = self.orbitals;
        let mut eri = vec![0.0; n * n * n * n];
        let at = |p: usize, q: usize, r: usize, s: usize| ((p * n + q) * n + r) * n + s;
        for p in 0..n {
            for q in 0..n {
                eri[at(p, p, q, q)] = self.interaction.density[p * n + q];
                if p != q {
                    let exchange = self.interaction.exchange[p * n + q];
                    eri[at(p, q, q, p)] = exchange;
                    eri[at(p, q, p, q)] = exchange;
                }
            }
        }
        eri
    }

    /// `H(k) = Σ_R blocks(R) exp(2πi k·R) + shift`, exactly Hermitian.
    pub(crate) fn bloch(
        &self,
        blocks: &[Hopping],
        shift: Option<&Matrix<f64>>,
        k: [f64; 3],
    ) -> Matrix<Complex> {
        let n = self.orbitals;
        let mut raw = vec![Complex::ZERO; n * n];
        for hop in blocks {
            let factor = phase(k, hop.vector);
            for (slot, value) in raw.iter_mut().zip(&hop.matrix) {
                *slot += factor.scale(*value);
            }
        }
        let mut out = Matrix::<Complex>::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let mut value = (raw[i * n + j] + raw[j * n + i].conj()).scale(0.5);
                if let Some(shift) = shift {
                    value += Complex::real(0.5 * shift.get(i, j) + 0.5 * shift.get(j, i));
                }
                if i == j {
                    value = Complex::real(value.re);
                }
                out.set(i, j, value);
                out.set(j, i, value.conj());
            }
        }
        out
    }
}

/// A closed-shell determinant on the cluster, in the Bloch basis.
#[derive(Debug, Clone)]
pub(crate) struct Determinant {
    /// The mesh.
    pub(crate) kpoints: Vec<[f64; 3]>,
    /// `D(k)`, `n × n`, per spin.
    pub(crate) density: Vec<Matrix<Complex>>,
    /// Levels at every k, ascending.
    pub(crate) eigenvalues: Vec<Vec<f64>>,
    /// Highest filled level.
    pub(crate) highest_occupied: f64,
    /// Lowest empty level.
    pub(crate) lowest_empty: f64,
}

impl Determinant {
    /// `D_ij(R) = (1/N) Σ_k D_ij(k) exp(−2πi k·R)`, flat `n²`.
    ///
    /// # Errors
    /// [`QError::Numeric`] when the sum is not real: the mesh is then not
    /// closed under `k → −k`, which no cluster built here is.
    pub(crate) fn block(&self, r: [i32; 3]) -> Result<Vec<f64>> {
        let n = self.density.first().map_or(0, Matrix::rows);
        let mut out = vec![0.0; n * n];
        let mut imaginary = 0.0_f64;
        let weight = 1.0 / self.kpoints.len().max(1) as f64;
        for i in 0..n {
            for j in 0..n {
                let mut acc = Complex::ZERO;
                for (k, density) in self.kpoints.iter().zip(&self.density) {
                    acc += density.get(i, j) * phase(*k, r).conj();
                }
                out[i * n + j] = acc.re * weight;
                imaginary = imaginary.max((acc.im * weight).abs());
            }
        }
        if imaginary > 1e-9 {
            return Err(numeric(format!(
                "the real-space density has an imaginary part of {imaginary:.3e}"
            )));
        }
        Ok(out)
    }
}

/// Fill the lowest `pairs` levels of `Σ_R blocks(R) exp(2πi k·R) + shift`
/// over the mesh.
///
/// Returns `None` when the shell is open: the highest filled and the lowest
/// empty level are within [`GAP_TOLERANCE`].
///
/// # Errors
/// Whatever the eigensolver raises, cancellation included.
pub(crate) fn determinant(
    ctx: &Ctx,
    lattice: &Lattice,
    blocks: &[Hopping],
    shift: Option<&Matrix<f64>>,
    pairs: usize,
) -> Result<Option<Determinant>> {
    let n = lattice.orbitals;
    let kpoints = lattice.kpoints();
    let mut eigenvalues = Vec::with_capacity(kpoints.len());
    let mut vectors = Vec::with_capacity(kpoints.len());
    for k in &kpoints {
        ctx.check_cancelled()?;
        let (values, states) = hermitian::eigh(ctx, &lattice.bloch(blocks, shift, *k))?;
        eigenvalues.push(values);
        vectors.push(states);
    }
    let mut order: Vec<(usize, usize)> = (0..kpoints.len())
        .flat_map(|k| (0..n).map(move |band| (k, band)))
        .collect();
    order.sort_by(|a, b| {
        eigenvalues[a.0][a.1]
            .total_cmp(&eigenvalues[b.0][b.1])
            .then_with(|| a.cmp(b))
    });
    let level = |slot: usize| eigenvalues[order[slot].0][order[slot].1];
    let highest_occupied = if pairs == 0 {
        f64::NEG_INFINITY
    } else {
        level(pairs - 1)
    };
    let lowest_empty = if pairs == order.len() {
        f64::INFINITY
    } else {
        level(pairs)
    };
    let scale = order.first().zip(order.last()).map_or(1.0, |(low, high)| {
        eigenvalues[low.0][low.1]
            .abs()
            .max(eigenvalues[high.0][high.1].abs())
            .max(1.0)
    });
    if pairs > 0 && pairs < order.len() && lowest_empty - highest_occupied <= GAP_TOLERANCE * scale
    {
        return Ok(None);
    }
    let mut filled = vec![0_usize; kpoints.len()];
    for &(k, _) in &order[..pairs] {
        filled[k] += 1;
    }
    let density = vectors
        .iter()
        .zip(&filled)
        .map(|(states, &count)| {
            let mut d = Matrix::<Complex>::zeros(n, n);
            for i in 0..n {
                for j in 0..=i {
                    let mut acc = Complex::ZERO;
                    for band in 0..count {
                        acc += states.get(i, band) * states.get(j, band).conj();
                    }
                    if i == j {
                        acc = Complex::real(acc.re);
                    }
                    d.set(i, j, acc);
                    d.set(j, i, acc.conj());
                }
            }
            d
        })
        .collect();
    Ok(Some(Determinant {
        kpoints,
        density,
        eigenvalues,
        highest_occupied,
        lowest_empty,
    }))
}

/// The refusal of an open-shell lattice reference.
pub(crate) fn open_shell(lattice: &Lattice, what: &str) -> QError {
    QError::Unsupported {
        what: format!(
            "an open-shell lattice reference: {what} has a degenerate Fermi level on the {:?} \
             mesh with {:?} boundaries at {} electrons per cell",
            lattice.cells, lattice.boundary, lattice.electrons_per_cell
        ),
        hint: Some(
            "choose a cluster whose shell is closed (a half-filled chain closes for 4m + 2 \
             sites with periodic and 4m sites with antiperiodic boundaries); open-shell and \
             thermal lattice references are not implemented"
                .into(),
        ),
    }
}

/// The mean-field potential of the on-site integrals alone for the on-site
/// density `local`: `Σ_rs [2 (pq|rs) − (pr|qs)] D_rs`, flat `n²`.
pub(crate) fn local_potential(lattice: &Lattice, local: &[f64]) -> Vec<f64> {
    let n = lattice.orbitals;
    let eri = lattice.local_integrals();
    let mut home = vec![0.0; n * n];
    for p in 0..n {
        for q in 0..n {
            let mut acc = 0.0;
            for r in 0..n {
                for s in 0..n {
                    let coulomb = eri[((p * n + q) * n + r) * n + s];
                    let exchange = eri[((p * n + r) * n + q) * n + s];
                    acc += (2.0 * coulomb - exchange) * local[r * n + s];
                }
            }
            home[p * n + q] = acc;
        }
    }
    home
}

/// The two-electron part of the Fock matrix for a density given as blocks,
/// on the union of the model's vectors.
fn two_electron(lattice: &Lattice, density: &[Hopping]) -> Vec<Hopping> {
    let n = lattice.orbitals;
    let find = |r: [i32; 3]| density.iter().find(|block| block.vector == r);
    let local = find([0, 0, 0]).map_or_else(|| vec![0.0; n * n], |block| block.matrix.clone());
    let mut home = local_potential(lattice, &local);
    let mut out = Vec::with_capacity(1 + lattice.interaction.intersite.len());
    for term in &lattice.interaction.intersite {
        for p in 0..n {
            let mut hartree = 0.0;
            for r in 0..n {
                hartree += term.values[p * n + r] * local[r * n + r];
            }
            home[p * n + p] += 2.0 * hartree;
        }
        let between = find(term.vector).map_or_else(|| vec![0.0; n * n], |b| b.matrix.clone());
        out.push(Hopping {
            vector: term.vector,
            matrix: term
                .values
                .iter()
                .zip(&between)
                .map(|(v, d)| -v * d)
                .collect(),
        });
    }
    out.insert(
        0,
        Hopping {
            vector: [0, 0, 0],
            matrix: home,
        },
    );
    out
}

/// `a + b` over the union of their lattice vectors.
pub(crate) fn added(a: &[Hopping], b: &[Hopping]) -> Vec<Hopping> {
    let mut out = a.to_vec();
    for block in b {
        match out.iter_mut().find(|other| other.vector == block.vector) {
            Some(existing) => {
                for (x, y) in existing.matrix.iter_mut().zip(&block.matrix) {
                    *x += y;
                }
            }
            None => out.push(block.clone()),
        }
    }
    out
}

/// Every lattice vector the Fock matrix or the energy reads the density at.
fn density_vectors(lattice: &Lattice) -> Vec<[i32; 3]> {
    let mut vectors = vec![[0, 0, 0]];
    for r in lattice
        .hoppings
        .iter()
        .map(|hop| hop.vector)
        .chain(lattice.interaction.intersite.iter().map(|t| t.vector))
    {
        if !vectors.contains(&r) {
            vectors.push(r);
        }
    }
    vectors
}

fn density_blocks(determinant: &Determinant, vectors: &[[i32; 3]]) -> Result<Vec<Hopping>> {
    vectors
        .iter()
        .map(|&vector| {
            Ok(Hopping {
                vector,
                matrix: determinant.block(vector)?,
            })
        })
        .collect()
}

/// `2 Σ_R Σ_pq a_pq(R) D_pq(R)`.
fn contracted(a: &[Hopping], density: &[Hopping]) -> f64 {
    let mut acc = 0.0;
    for block in a {
        if let Some(d) = density.iter().find(|d| d.vector == block.vector) {
            for (x, y) in block.matrix.iter().zip(&d.matrix) {
                acc += x * y;
            }
        }
    }
    2.0 * acc
}

/// The mean-field potential `G[D]` of a determinant, as blocks.
pub(crate) fn mean_field_potential(
    lattice: &Lattice,
    determinant: &Determinant,
) -> Result<Vec<Hopping>> {
    let density = density_blocks(determinant, &density_vectors(lattice))?;
    Ok(two_electron(lattice, &density))
}

/// The levels of the model's one-electron Hamiltonian on the cluster's mesh.
///
/// # Errors
/// Everything [`Lattice::validate`] refuses, and whatever the eigensolver
/// raises.
pub fn bands(ctx: &Ctx, lattice: &Lattice) -> Result<Bands> {
    lattice.validate()?;
    let kpoints = lattice.kpoints();
    let mut eigenvalues = Vec::with_capacity(kpoints.len());
    for k in &kpoints {
        ctx.check_cancelled()?;
        eigenvalues.push(hermitian::eigh(ctx, &lattice.bloch(&lattice.hoppings, None, *k))?.0);
    }
    Ok(Bands {
        kpoints,
        eigenvalues,
    })
}

/// Restricted Hartree–Fock of a lattice model on its cluster.
///
/// # Errors
/// Everything [`Lattice::validate`] refuses; [`QError::Unsupported`] for an
/// electron count that is not an even whole number and for an open shell;
/// [`QError::InvalidInput`] for settings out of range;
/// [`QError::ScfNoConvergence`] at the iteration limit; [`QError::Numeric`]
/// for a non-finite energy; [`QError::Cancelled`].
pub fn run(ctx: &Ctx, lattice: &Lattice, settings: Settings) -> Result<MeanField> {
    let ctx = ctx.child("embed/lattice");
    ctx.check_cancelled()?;
    lattice.validate()?;
    if !(settings.convergence.is_finite() && settings.convergence > 0.0)
        || settings.max_iterations == 0
        || !(settings.mixing > 0.0 && settings.mixing <= 1.0)
    {
        return Err(invalid(
            "embed.lattice.settings",
            format!(
                "the convergence must be positive and finite, at least one iteration allowed \
                 and the mixing in (0, 1]; got {settings:?}"
            ),
        ));
    }
    let pairs = lattice.pairs()?;
    let vectors = density_vectors(lattice);
    let start = determinant(&ctx, lattice, &lattice.hoppings, None, pairs)?
        .ok_or_else(|| open_shell(lattice, "the one-electron Hamiltonian"))?;
    let mut density = density_blocks(&start, &vectors)?;
    let mut residual = f64::INFINITY;
    for iteration in 1..=settings.max_iterations {
        ctx.check_cancelled()?;
        let potential = two_electron(lattice, &density);
        let fock = added(&lattice.hoppings, &potential);
        let state = determinant(&ctx, lattice, &fock, None, pairs)?
            .ok_or_else(|| open_shell(lattice, "the Fock matrix"))?;
        let next = density_blocks(&state, &vectors)?;
        residual = 0.0;
        for (new, old) in next.iter().zip(&density) {
            for (a, b) in new.matrix.iter().zip(&old.matrix) {
                residual = residual.max((a - b).abs());
            }
        }
        if residual < settings.convergence {
            let one_electron_energy = contracted(&lattice.hoppings, &next);
            let energy_per_cell =
                one_electron_energy + 0.5 * contracted(&two_electron(lattice, &next), &next);
            if !energy_per_cell.is_finite() {
                return Err(numeric("the mean-field energy is not finite".into()));
            }
            let fermi_level =
                if state.lowest_empty.is_finite() && state.highest_occupied.is_finite() {
                    0.5 * (state.highest_occupied + state.lowest_empty)
                } else if state.highest_occupied.is_finite() {
                    state.highest_occupied
                } else {
                    state.lowest_empty
                };
            return Ok(MeanField {
                energy_per_cell,
                one_electron_energy,
                fock: added(&lattice.hoppings, &two_electron(lattice, &next)),
                density: next,
                bands: Bands {
                    kpoints: state.kpoints,
                    eigenvalues: state.eigenvalues,
                },
                pairs,
                highest_occupied: state.highest_occupied,
                lowest_empty: state.lowest_empty,
                fermi_level,
                iterations: iteration,
                residual,
            });
        }
        for (old, new) in density.iter_mut().zip(&next) {
            for (a, b) in old.matrix.iter_mut().zip(&new.matrix) {
                *a += settings.mixing * (b - *a);
            }
        }
    }
    Err(QError::ScfNoConvergence {
        iterations: settings.max_iterations,
        residual,
        threshold: settings.convergence,
        stage: "embed/lattice".into(),
    })
}

/// A Hubbard-class model with one site per cell on a chain, square or cubic
/// cluster: an axis with one cell has no hopping along it, so `[L, 1, 1]` is a
/// chain and `[L, L, 1]` a square lattice.
///
/// # Errors
/// [`QError::InvalidInput`] for a level list of the wrong length, and
/// everything [`Lattice::validate`] refuses.
pub fn hubbard(
    cells: [usize; 3],
    boundary: [Boundary; 3],
    parameters: &HubbardParameters,
) -> Result<Lattice> {
    let n = parameters.orbitals;
    if !(parameters.levels.is_empty() || parameters.levels.len() == n) {
        return Err(invalid(
            "embed.lattice.levels",
            format!(
                "{} on-site energies for {n} orbitals",
                parameters.levels.len()
            ),
        ));
    }
    let mut home = vec![0.0; n * n];
    for (i, level) in parameters.levels.iter().enumerate() {
        home[i * n + i] = *level;
    }
    let mut hoppings = vec![Hopping {
        vector: [0, 0, 0],
        matrix: home,
    }];
    let mut interaction = Interaction::none(n);
    for i in 0..n {
        for j in 0..n {
            interaction.density[i * n + j] = if i == j {
                parameters.u
            } else {
                parameters.u_prime
            };
            if i != j {
                interaction.exchange[i * n + j] = parameters.j;
            }
        }
    }
    let mut neighbour = vec![0.0; n * n];
    for i in 0..n {
        neighbour[i * n + i] = -parameters.hopping;
    }
    for d in 0..3 {
        if cells[d] < 2 {
            continue;
        }
        for sign in [1, -1] {
            let mut vector = [0, 0, 0];
            vector[d] = sign;
            hoppings.push(Hopping {
                vector,
                matrix: neighbour.clone(),
            });
            if parameters.v != 0.0 {
                interaction.intersite.push(Intersite {
                    vector,
                    values: vec![parameters.v; n * n],
                });
            }
        }
    }
    let lattice = Lattice {
        orbitals: n,
        cells,
        boundary,
        hoppings,
        interaction,
        electrons_per_cell: parameters.electrons,
        inherited: Vec::new(),
        notes: Vec::new(),
    };
    lattice.validate()?;
    Ok(lattice)
}

/// The real hoppings of a Wannier model, each divided by its Wigner–Seitz
/// degeneracy and made exactly Hermitian with its reverse.
fn real_hoppings(tb: &TightBinding) -> Result<Vec<Hopping>> {
    tb.validate()?;
    let n = tb.wannier;
    let scale = tb
        .hoppings
        .iter()
        .flatten()
        .fold(0.0_f64, |m, z| m.max(z[0].abs()).max(z[1].abs()));
    let imaginary = tb
        .hoppings
        .iter()
        .flatten()
        .fold(0.0_f64, |m, z| m.max(z[1].abs()));
    if imaginary > SYMMETRY_TOLERANCE * scale.max(1.0) {
        return Err(QError::Unsupported {
            what: format!(
                "a Wannier model with complex hoppings (largest imaginary part {imaginary:.3e} \
                 Ha)"
            ),
            hint: Some(
                "the embeddings and every solver they hand a Hamiltonian to work in real \
                 arithmetic; a model without time-reversal symmetry or in a complex Wannier \
                 gauge is not supported"
                    .into(),
            ),
        });
    }
    let raw: Vec<Hopping> = tb
        .vectors
        .iter()
        .enumerate()
        .map(|(index, &vector)| Hopping {
            vector,
            matrix: tb.hoppings[index]
                .iter()
                .map(|z| z[0] / f64::from(tb.degeneracy[index]))
                .collect(),
        })
        .collect();
    raw.iter()
        .map(|hop| {
            let reverse = raw
                .iter()
                .find(|other| other.vector == negated(hop.vector))
                .ok_or_else(|| {
                    invalid(
                        "embed.lattice.model",
                        format!(
                            "the Wannier model holds the lattice vector {:?} without its \
                             opposite: it is not Hermitian",
                            hop.vector
                        ),
                    )
                })?;
            let mut matrix = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    matrix[i * n + j] =
                        0.5 * hop.matrix[i * n + j] + 0.5 * reverse.matrix[j * n + i];
                }
            }
            Ok(Hopping {
                vector: hop.vector,
                matrix,
            })
        })
        .collect()
}

/// A table averaged with its transpose.
fn symmetric(values: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = 0.5 * values[i * n + j] + 0.5 * values[j * n + i];
        }
    }
    out
}

/// A downfolded Wannier model on a cluster of `cells` cells with periodic
/// boundaries.
///
/// The hoppings are the model's `H(R)` over its Wigner–Seitz degeneracies;
/// the interaction is its `U_ij`, `J_ij` and `V_ij(R)` as they are, bare or
/// screened, and the model's error terms are carried on the lattice. An
/// inter-site table whose reverse the model does not list is completed by
/// `V_ji(−R) = V_ij(R)`, which is an identity of the integral. A model
/// without interactions gives a non-interacting lattice and a note saying
/// so; nothing is invented.
///
/// # Errors
/// [`QError::Unsupported`] for complex hoppings; [`QError::InvalidInput`] for
/// a malformed model or one without the reverse of a hopping; everything
/// [`Lattice::validate`] refuses, an inter-site vector that folds onto the
/// home cell of the chosen cluster among it.
#[allow(
    clippy::too_many_lines,
    reason = "one case per kind of interaction the model may or may not carry"
)]
pub fn from_model(model: &Model, cells: [usize; 3], reduction: Reduction) -> Result<Lattice> {
    let tb = match reduction {
        Reduction::Full => &model.tight_binding,
        Reduction::Hubbard => &model.hubbard.tight_binding,
    };
    let n = tb.wannier;
    let hoppings = real_hoppings(tb)?;
    let mut notes = Vec::new();
    let mut interaction = Interaction::none(n);
    match (reduction, &model.interactions) {
        (Reduction::Hubbard, _) => match &model.hubbard.u {
            Some(u) if u.len() == n => {
                for (i, value) in u.iter().enumerate() {
                    interaction.density[i * n + i] = *value;
                }
                notes.push(
                    "Hubbard-class reduction: inter-orbital, exchange and inter-site \
                     interactions and all but nearest-neighbour hoppings are dropped; the \
                     inherited hubbard.* terms say how much"
                        .into(),
                );
            }
            Some(_) => {
                return Err(invalid(
                    "embed.lattice.model",
                    "the Hubbard reduction's U list does not match its orbitals".into(),
                ));
            }
            None => notes
                .push("the model carries no interactions: the lattice is non-interacting".into()),
        },
        (Reduction::Full, Some(v)) => {
            if v.wannier != n || v.density.len() != n * n {
                return Err(invalid(
                    "embed.lattice.model",
                    "the interaction tables do not match the Wannier functions".into(),
                ));
            }
            interaction.density = symmetric(&v.density, n);
            if v.exchange.len() == n * n {
                interaction.exchange = symmetric(&v.exchange, n);
            } else {
                notes.push(
                    "the model carries no exchange elements: Hund's exchange and pair hopping \
                     are absent from the lattice, not zero in the solid"
                        .into(),
                );
            }
            for term in &v.intersite {
                if term.values.len() != n * n {
                    return Err(invalid(
                        "embed.lattice.model",
                        "an inter-site table does not match the Wannier functions".into(),
                    ));
                }
                let reverse = v
                    .intersite
                    .iter()
                    .find(|other| other.vector == negated(term.vector));
                let values = (0..n * n)
                    .map(|slot| {
                        let (i, j) = (slot / n, slot % n);
                        reverse.map_or(term.values[slot], |other| {
                            0.5 * term.values[slot] + 0.5 * other.values[j * n + i]
                        })
                    })
                    .collect::<Vec<f64>>();
                if reverse.is_none() {
                    let mut transposed = vec![0.0; n * n];
                    for i in 0..n {
                        for j in 0..n {
                            transposed[j * n + i] = values[i * n + j];
                        }
                    }
                    interaction.intersite.push(Intersite {
                        vector: negated(term.vector),
                        values: transposed,
                    });
                }
                interaction.intersite.push(Intersite {
                    vector: term.vector,
                    values,
                });
            }
            notes.push(format!(
                "interactions as the model carries them: {:?}",
                v.kind
            ));
        }
        (Reduction::Full, None) => {
            notes.push("the model carries no interactions: the lattice is non-interacting".into());
        }
    }
    let lattice = Lattice {
        orbitals: n,
        cells,
        boundary: [Boundary::Periodic; 3],
        hoppings,
        interaction,
        electrons_per_cell: model.filling,
        inherited: model.errors.clone(),
        notes,
    };
    lattice.validate()?;
    Ok(lattice)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scf;

    /// The dense real-space one- and two-electron Hamiltonian of a small
    /// lattice, written from the Hamiltonian in the module docs and from
    /// nothing in the mean-field code.
    #[allow(
        clippy::cast_possible_wrap,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "cell counts of a test lattice, a handful"
    )]
    fn dense(lattice: &Lattice) -> (Matrix<f64>, Vec<f64>) {
        let n = lattice.orbitals;
        let size = lattice.size();
        let target = |cell: usize, r: [i32; 3]| -> (usize, f64) {
            let c = lattice.coordinates(cell);
            let mut index = 0;
            let mut sign = 1.0;
            for d in 0..3 {
                let length = lattice.cells[d] as i64;
                let position = c[d] as i64 + i64::from(r[d]);
                if lattice.boundary[d] == Boundary::Antiperiodic
                    && position.div_euclid(length).rem_euclid(2) == 1
                {
                    sign = -sign;
                }
                index = index * lattice.cells[d] + position.rem_euclid(length) as usize;
            }
            (index, sign)
        };
        let mut h = Matrix::zeros(size, size);
        let mut eri = vec![0.0; size * size * size * size];
        let at = |p: usize, q: usize, r: usize, s: usize| ((p * size + q) * size + r) * size + s;
        for cell in 0..lattice.cell_count() {
            for hop in &lattice.hoppings {
                let (other, sign) = target(cell, hop.vector);
                for i in 0..n {
                    for j in 0..n {
                        let (p, q) = (cell * n + i, other * n + j);
                        h.set(p, q, h.get(p, q) + sign * hop.matrix[i * n + j]);
                    }
                }
            }
            for i in 0..n {
                for j in 0..n {
                    let (p, q) = (cell * n + i, cell * n + j);
                    eri[at(p, p, q, q)] += lattice.interaction.density[i * n + j];
                    if i != j {
                        eri[at(p, q, q, p)] += lattice.interaction.exchange[i * n + j];
                        eri[at(p, q, p, q)] += lattice.interaction.exchange[i * n + j];
                    }
                }
            }
            for term in &lattice.interaction.intersite {
                let (other, _) = target(cell, term.vector);
                for i in 0..n {
                    for j in 0..n {
                        let (p, q) = (cell * n + i, other * n + j);
                        eri[at(p, p, q, q)] += term.values[i * n + j];
                    }
                }
            }
        }
        (h, eri)
    }

    /// Hartree–Fock on the cluster through the crate's dense real-space
    /// solver, per cell.
    fn dense_energy(ctx: &Ctx, lattice: &Lattice) -> f64 {
        let (h, eri) = dense(lattice);
        let pairs = lattice.pairs().expect("pairs");
        let solved = scf::solve(
            ctx,
            "test",
            &h,
            pairs,
            None,
            scf::ScfSettings {
                convergence: 1e-11,
                ..scf::ScfSettings::default()
            },
            &mut |density| scf::hartree_fock_term(ctx, &eri, density),
        )
        .expect("dense scf");
        solved.energy / lattice.cell_count() as f64
    }

    /// The k-space mean field equals a dense real-space Hartree–Fock on the
    /// same cluster, for one band with `U` and `V`, for two orbitals with a
    /// crystal field, `U′` and `J`, and across an antiperiodic boundary.
    #[test]
    fn the_lattice_mean_field_is_dense_hartree_fock_on_the_cluster() {
        let ctx = Ctx::new();
        let one = HubbardParameters {
            v: 0.4,
            ..HubbardParameters::one_band(1.0, 3.0)
        };
        let two = HubbardParameters {
            orbitals: 2,
            hopping: 1.0,
            levels: vec![-0.3, 0.5],
            u: 2.5,
            u_prime: 1.7,
            j: 0.4,
            v: 0.2,
            electrons: 2.0,
        };
        let periodic = [Boundary::Periodic; 3];
        let twisted = [
            Boundary::Antiperiodic,
            Boundary::Periodic,
            Boundary::Periodic,
        ];
        for (cells, boundary, parameters) in [
            ([6, 1, 1], periodic, &one),
            ([4, 1, 1], twisted, &one),
            ([4, 1, 1], twisted, &two),
            ([2, 2, 1], twisted, &one),
        ] {
            let mut lattice = hubbard(cells, boundary, parameters).expect("lattice");
            if parameters.orbitals == 2 {
                // An inter-orbital hopping, so the density has off-diagonal
                // elements for the exchange terms to act on.
                for hop in &mut lattice.hoppings {
                    if hop.vector != [0, 0, 0] {
                        hop.matrix[1] = 0.3;
                        hop.matrix[2] = 0.3;
                    }
                }
            }
            let mean = run(&ctx, &lattice, Settings::default()).expect("mean field");
            let reference = dense_energy(&ctx, &lattice);
            assert!(
                (mean.energy_per_cell - reference).abs() < 1e-8,
                "{cells:?}: {} vs {reference}",
                mean.energy_per_cell
            );
        }
    }

    /// Merging cells changes nothing the model predicts: the dense
    /// Hamiltonian of the merged lattice is the original's, element by
    /// element.
    #[test]
    fn a_supercell_is_the_same_hamiltonian() {
        let parameters = HubbardParameters {
            orbitals: 2,
            hopping: 0.8,
            levels: vec![0.1, -0.2],
            u: 2.0,
            u_prime: 1.2,
            j: 0.3,
            v: 0.25,
            electrons: 2.0,
        };
        let boundary = [
            Boundary::Antiperiodic,
            Boundary::Periodic,
            Boundary::Periodic,
        ];
        let lattice = hubbard([6, 1, 1], boundary, &parameters).expect("lattice");
        let (h, eri) = dense(&lattice);
        for factor in [2, 3] {
            let merged = lattice.supercell([factor, 1, 1]).expect("supercell");
            assert_eq!(merged.orbitals, 2 * factor);
            assert_eq!(merged.size(), lattice.size());
            let (hm, erim) = dense(&merged);
            for (a, b) in h.as_slice().iter().zip(hm.as_slice()) {
                assert!((a - b).abs() < 1e-14);
            }
            for (a, b) in eri.iter().zip(&erim) {
                assert!((a - b).abs() < 1e-14);
            }
        }
        assert!(lattice.supercell([4, 1, 1]).is_err());
    }
}

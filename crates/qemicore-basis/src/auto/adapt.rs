//! A basis set re-contracted for the molecule it is used on.
//!
//! A contracted basis function is a fixed mixture of primitive Gaussians, and
//! the mixture in a published set was optimised for the free atom. This module
//! keeps the primitives and the *number* of functions of a published set and
//! lets the mixtures change: it is the bookkeeping of that change, and holds no
//! electronic-structure code. The energy that decides the mixtures is
//! minimised by the caller (`qemicore_scf::basis_adapt`).
//!
//! # The parametrisation
//!
//! [`Plan::new`] expands the set into its primitives, one single-primitive
//! shell for every distinct exponent of every `(element, l)` block — the
//! *primitive basis*, registered as a derived set so the engine can reach it
//! by name. A block with `p` primitives and `f` published functions is then a
//! `p × f` matrix of coefficients over normalised primitives, and
//! [`Coefficients`] holds one such matrix a block, starting at the published
//! contractions ([`Plan::published`]).
//!
//! Every atom of an element and every `m` component share a block's matrix.
//! The result is therefore an ordinary element-keyed, rotationally invariant
//! basis file ([`Plan::file`]), usable on the molecule, on a displaced
//! geometry of it and on its fragments.
//!
//! # What the caller does with it
//!
//! [`Plan::transformation`] writes the contracted functions over the primitive
//! ones, `φ = χ T`. A variational energy depends on `T` only through the space
//! it spans, and its derivative with respect to `T` is a matrix the caller
//! forms from one Fock build in the primitive basis; [`Plan::block_gradient`]
//! folds that derivative onto the blocks (summing over atoms and `m`), and
//! [`Plan::step`] moves the coefficients along a direction and
//! re-orthonormalises each block in its own metric.
//!
//! # What is and is not adapted
//!
//! A block is adapted when it has more primitives than functions and its
//! functions are angular-momentum pure: any block of a spherical set, and the
//! `s` and `p` blocks of a Cartesian one. A Cartesian `d` block mixes an `s`
//! component into its six functions, so one matrix for every component is not
//! a rotationally invariant change; such a block, and a block that is already
//! uncontracted, is carried over as published ([`BlockReport::adapted`]).
//!
//! # What it guarantees
//!
//! The adapted functions span a subspace of the primitive basis, so a
//! variational energy in an adapted set is never below the same method's
//! energy in the primitive basis; and the published contraction is the
//! starting point, so a caller that only ever accepts a lower energy ends at
//! or below the published set's.
//!
//! Everything is deterministic and the file is content-hashed.

#![allow(
    clippy::needless_range_loop,
    reason = "small dense matrices indexed by (primitive, primitive): the indices are the mathematics"
)]

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;

use crate::BasisSet;
use crate::format::{BasisFile, ElementBlock, Harmonic, Provenance, ShellSpec, render};

/// Eigenvalue of a block's primitive overlap below which a direction is
/// dropped as linearly dependent.
pub const METRIC_FLOOR: f64 = 1e-10;

/// Smallest curvature [`Plan::newton_like`] divides a gradient by, in
/// Hartree: a direction whose estimated curvature is below it (or negative)
/// is taken with this one, so the step stays finite and downhill.
pub const CURVATURE_FLOOR: f64 = 0.05;

/// Smallest occupation of a block function [`Plan::newton_like`] scales by.
pub const OCCUPATION_FLOOR: f64 = 1e-4;

/// Most functions of the primitive basis.
pub const MAX_PRIMITIVE_FUNCTIONS: usize = 4096;

/// The `upstream` line of an adapted file.
pub const UPSTREAM: &str = "qemicore basis adaptation (energy-adapted/1)";

/// One `(element, l)` block of the set.
#[derive(Debug, Clone)]
struct Block {
    z: u32,
    l: u32,
    /// Distinct exponents, in first-encounter order of the published shells.
    exponents: Vec<f64>,
    /// The published contractions over [`Block::exponents`], as written in the
    /// file (coefficients of normalised primitives), one per published shell.
    published: Vec<Vec<f64>>,
    /// Whether the block is re-contracted.
    adaptable: bool,
    /// For each atom of the element: the index of the first function of the
    /// block's first primitive in the primitive basis.
    offsets: Vec<usize>,
    /// Functions per primitive shell: `2l + 1`, or the Cartesian count.
    components: usize,
}

/// The primitive basis of a published set on a molecule, and what is needed to
/// turn a density in it into an adapted set.
#[derive(Debug, Clone)]
pub struct Plan {
    base: String,
    harmonic: Harmonic,
    citation: String,
    base_hashes: Vec<String>,
    primitive_name: String,
    primitive: BasisSet,
    /// Atomic number of every atom, in the molecule's order.
    atom_elements: Vec<u32>,
    blocks: Vec<Block>,
    contracted_functions: usize,
}

/// One block of a set, for a report.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockReport {
    /// Atomic number.
    pub z: u32,
    /// Angular momentum.
    pub l: u32,
    /// Primitives of the block.
    pub primitives: usize,
    /// Functions of the block, published and adapted alike.
    pub functions: usize,
    /// Whether the block is re-contracted; `false` carries it over as
    /// published (already uncontracted, or a Cartesian block above `p`).
    pub adapted: bool,
}

/// The coefficients of every block: for block `b`, `functions` vectors over
/// its primitives, each normalised in the block's metric.
#[derive(Debug, Clone, PartialEq)]
pub struct Coefficients {
    blocks: Vec<Vec<Vec<f64>>>,
}

/// A direction in coefficient space, shaped as [`Coefficients`].
pub type Direction = Vec<Vec<Vec<f64>>>;

/// An adapted set as a file.
#[derive(Debug, Clone)]
pub struct Adapted {
    /// The set, stamped with its content hash.
    pub file: BasisFile,
    /// [`Adapted::file`] as `.qbas` text.
    pub text: String,
}

fn invalid(message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: "basis.adapt".into(),
        message: message.into(),
    }
}

impl Plan {
    /// The primitive basis of the vendored set `name` on `mol`.
    ///
    /// # Errors
    /// What [`BasisSet::build`] refuses; [`QError::Unsupported`] for a set
    /// whose files disagree about the harmonic convention on the molecule's
    /// elements, or whose primitive basis exceeds
    /// [`MAX_PRIMITIVE_FUNCTIONS`].
    pub fn new(name: &str, mol: &Molecule) -> Result<Self> {
        let contracted = BasisSet::build(name, mol)?;
        let files = crate::library::family_files(name)?;
        let mut elements: Vec<u32> = mol.atoms.iter().map(|a| a.z).collect();
        elements.sort_unstable();
        elements.dedup();

        let mut harmonic = None;
        let mut citation = String::new();
        let mut base_hashes = Vec::new();
        let mut blocks: Vec<Block> = Vec::new();
        for &z in &elements {
            let (file, element) = files
                .iter()
                .find_map(|f| f.element(z).map(|e| (f, e)))
                .ok_or_else(|| invalid(format!("no file of {name} covers Z = {z}")))?;
            match harmonic {
                None => harmonic = Some(file.harmonic),
                Some(h) if h == file.harmonic => {}
                Some(_) => {
                    return Err(QError::Unsupported {
                        what: format!(
                            "adapting {name} on a molecule whose elements come from files of \
                             different harmonic conventions"
                        ),
                        hint: Some(
                            "an adapted set is one file with one convention; use a set that \
                             is spherical or Cartesian throughout for these elements"
                                .into(),
                        ),
                    });
                }
            }
            if citation.is_empty() {
                citation.clone_from(&file.provenance.citation);
            }
            if !base_hashes.contains(&file.provenance.recorded_hash) {
                base_hashes.push(file.provenance.recorded_hash.clone());
            }
            blocks.extend(element_blocks(element, file.harmonic));
        }
        let harmonic = harmonic.ok_or_else(|| invalid("the molecule has no atoms"))?;
        Self::assemble(
            contracted.name.clone(),
            harmonic,
            citation,
            base_hashes,
            blocks,
            mol,
            contracted.n_functions(),
        )
    }

    /// Register the primitive basis of `blocks` on `mol` and locate every
    /// block in it.
    fn assemble(
        base: String,
        harmonic: Harmonic,
        citation: String,
        base_hashes: Vec<String>,
        mut blocks: Vec<Block>,
        mol: &Molecule,
        contracted_functions: usize,
    ) -> Result<Self> {
        let mut elements: Vec<u32> = mol.atoms.iter().map(|a| a.z).collect();
        elements.sort_unstable();
        elements.dedup();
        // The primitive basis as a set of its own: for each element its
        // blocks by angular momentum, one single-primitive shell an exponent.
        // It is registered as a derived set, because the engine reaches a
        // basis by name (the starting guess rebuilds it).
        let file = primitive_file(&base, harmonic, &base_hashes, &citation, &elements, &blocks)?;
        let primitive_name = crate::library::register_derived(&render(&file))?;
        let primitive = BasisSet::build(&primitive_name, mol)?;
        if primitive.n_functions() > MAX_PRIMITIVE_FUNCTIONS {
            return Err(QError::Unsupported {
                what: format!(
                    "adapting a basis whose primitives span {} functions",
                    primitive.n_functions()
                ),
                hint: Some(format!("at most {MAX_PRIMITIVE_FUNCTIONS}")),
            });
        }
        // Where each block's first primitive sits, for every atom of its
        // element: shells follow the atoms, and within an atom the file.
        let mut functions = 0usize;
        for block in &mut blocks {
            block.offsets.clear();
        }
        for atom in &mol.atoms {
            for block in blocks.iter_mut().filter(|b| b.z == atom.z) {
                block.offsets.push(functions);
                functions += block.exponents.len() * block.components;
            }
        }
        if functions != primitive.n_functions() {
            return Err(QError::Internal {
                location: "qemicore_basis::auto::adapt".into(),
                message: format!(
                    "the primitive basis has {} functions and the block table {functions}",
                    primitive.n_functions()
                ),
            });
        }
        Ok(Self {
            base,
            harmonic,
            citation,
            base_hashes,
            primitive_name,
            primitive,
            atom_elements: mol.atoms.iter().map(|a| a.z).collect(),
            blocks,
            contracted_functions,
        })
    }

    /// The exponents of every block, in the order of its primitives.
    #[must_use]
    pub fn exponents(&self) -> Vec<Vec<f64>> {
        self.blocks.iter().map(|b| b.exponents.clone()).collect()
    }

    /// The same set with other exponents: every block keeps its number of
    /// primitives and of functions and its published coefficients, now over
    /// primitives of the exponents given. The primitive basis is rebuilt and
    /// registered.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for exponents of another shape, or outside
    /// `[1e-6, 1e6]`; what [`Plan::new`] raises for the primitive basis.
    pub fn with_exponents(&self, mol: &Molecule, exponents: &[Vec<f64>]) -> Result<Self> {
        self.check_exponents(exponents)?;
        let blocks = self
            .blocks
            .iter()
            .zip(exponents)
            .map(|(block, given)| Block {
                exponents: given.clone(),
                offsets: Vec::new(),
                ..block.clone()
            })
            .collect();
        Self::assemble(
            self.base.clone(),
            self.harmonic,
            self.citation.clone(),
            self.base_hashes.clone(),
            blocks,
            mol,
            self.contracted_functions,
        )
    }

    fn check_exponents(&self, exponents: &[Vec<f64>]) -> Result<()> {
        let fits = exponents.len() == self.blocks.len()
            && exponents
                .iter()
                .zip(&self.blocks)
                .all(|(given, block)| given.len() == block.exponents.len());
        if !fits {
            return Err(invalid("exponents of another set's shape"));
        }
        if exponents
            .iter()
            .flatten()
            .any(|x| !x.is_finite() || !(1e-6..=1e6).contains(x))
        {
            return Err(invalid("an exponent is outside [1e-6, 1e6]"));
        }
        Ok(())
    }

    /// The coefficients, over primitives of `exponents`, of the functions
    /// closest to those `coefficients` describe over the plan's own
    /// primitives: each function projected onto the new primitives of its
    /// block, `c' = σ'⁻¹ B c` with `B` the overlap of new primitives with
    /// old, and the block orthonormalised again. Moving the exponents this
    /// way changes the functions as little as the new primitives allow, so
    /// the energy changes by what the exponents are worth and not by a
    /// misfit of the old coefficients. Blocks that are not adapted keep their
    /// coefficients.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for arguments of another shape;
    /// [`QError::Numeric`] when a block's new metric is singular or its
    /// functions become dependent; [`QError::Cancelled`].
    pub fn refit(
        &self,
        ctx: &Ctx,
        coefficients: &Coefficients,
        exponents: &[Vec<f64>],
    ) -> Result<Coefficients> {
        self.check_shape(&coefficients.blocks)?;
        let metrics = self.analytic_metrics(exponents)?;
        let mut blocks = Vec::with_capacity(self.blocks.len());
        for (index, block) in self.blocks.iter().enumerate() {
            ctx.check_cancelled()?;
            if !block.adaptable {
                blocks.push(coefficients.blocks[index].clone());
                continue;
            }
            let power = f64::from(block.l) + 1.5;
            let inverse = inverse_metric(ctx, block, &metrics[index])?;
            let projected: Vec<Vec<f64>> = coefficients.blocks[index]
                .iter()
                .map(|c| {
                    // B c: the overlap of each new primitive with the old function.
                    let overlap: Vec<f64> = exponents[index]
                        .iter()
                        .map(|&new| {
                            block
                                .exponents
                                .iter()
                                .zip(c)
                                .map(|(&old, &ci)| {
                                    ci * (2.0 * (new * old).sqrt() / (new + old)).powf(power)
                                })
                                .sum()
                        })
                        .collect();
                    inverse
                        .iter()
                        .map(|row| row.iter().zip(&overlap).map(|(a, b)| a * b).sum())
                        .collect()
                })
                .collect();
            blocks.push(orthonormal(block, &projected, &metrics[index])?);
        }
        Ok(Coefficients { blocks })
    }

    /// The metric of every block at `exponents`, in closed form: two
    /// normalised primitives of angular momentum `l` on one centre overlap by
    /// `(2√(αβ)/(α+β))^(l+3/2)`. Equal to [`Plan::metrics`] at the plan's own
    /// exponents, without an overlap matrix.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for exponents of another shape or range.
    pub fn analytic_metrics(&self, exponents: &[Vec<f64>]) -> Result<Vec<Vec<Vec<f64>>>> {
        self.check_exponents(exponents)?;
        Ok(self
            .blocks
            .iter()
            .zip(exponents)
            .map(|(block, given)| {
                let power = f64::from(block.l) + 1.5;
                given
                    .iter()
                    .map(|&a| {
                        given
                            .iter()
                            .map(|&b| (2.0 * (a * b).sqrt() / (a + b)).powf(power))
                            .collect()
                    })
                    .collect()
            })
            .collect())
    }

    /// The primitive basis the caller converges a density in.
    #[must_use]
    pub const fn primitive(&self) -> &BasisSet {
        &self.primitive
    }

    /// The name [`Plan::primitive`] is registered under.
    #[must_use]
    pub fn primitive_name(&self) -> &str {
        &self.primitive_name
    }

    /// Functions of the published contraction on the molecule; the adapted
    /// set has as many.
    #[must_use]
    pub const fn contracted_functions(&self) -> usize {
        self.contracted_functions
    }

    /// One entry per block, by element and then angular momentum.
    #[must_use]
    pub fn blocks(&self) -> Vec<BlockReport> {
        self.blocks
            .iter()
            .map(|b| BlockReport {
                z: b.z,
                l: b.l,
                primitives: b.exponents.len(),
                functions: b.published.len(),
                adapted: b.adaptable,
            })
            .collect()
    }

    /// Number of blocks that are re-contracted.
    #[must_use]
    pub fn adaptable_blocks(&self) -> usize {
        self.blocks.iter().filter(|b| b.adaptable).count()
    }

    /// The metric of every block: the overlap of its primitives on one centre,
    /// read from the primitive basis's overlap matrix.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a matrix of another size.
    pub fn metrics(&self, overlap: &Matrix<f64>) -> Result<Vec<Vec<Vec<f64>>>> {
        self.check(overlap)?;
        Ok(self
            .blocks
            .iter()
            .map(|block| {
                let p = block.exponents.len();
                let offset = block.offsets[0];
                let mut metric = vec![vec![0.0; p]; p];
                for i in 0..p {
                    for j in 0..=i {
                        // Component 0 of both: the same for every component of
                        // a pure block, and the normalisation component of a
                        // Cartesian one.
                        let value = 0.5
                            * (overlap
                                .get(offset + i * block.components, offset + j * block.components)
                                + overlap.get(
                                    offset + j * block.components,
                                    offset + i * block.components,
                                ));
                        metric[i][j] = value;
                        metric[j][i] = value;
                    }
                }
                metric
            })
            .collect())
    }

    /// The published contractions, each normalised in its block's metric: the
    /// point every adaptation starts from.
    ///
    /// # Errors
    /// [`QError::Numeric`] for a published contraction of zero norm.
    pub fn published(&self, metrics: &[Vec<Vec<f64>>]) -> Result<Coefficients> {
        let mut blocks = Vec::with_capacity(self.blocks.len());
        for (block, metric) in self.blocks.iter().zip(metrics) {
            let mut functions = Vec::with_capacity(block.published.len());
            for row in &block.published {
                let norm2 = form(row, metric, row);
                if !(norm2 > 0.0 && norm2.is_finite()) {
                    return Err(numeric(format!(
                        "a published contraction of Z = {}, l = {} has norm {norm2}",
                        block.z, block.l
                    )));
                }
                let norm = norm2.sqrt();
                functions.push(row.iter().map(|c| c / norm).collect());
            }
            blocks.push(functions);
        }
        Ok(Coefficients { blocks })
    }

    /// The natural functions of a one-particle density: for every adapted
    /// block, the functions that diagonalise the block of `density` averaged
    /// over the atoms of the element and over `m`, those of largest
    /// occupation kept — as many as the published block has functions. This
    /// is the atomic-natural-orbital contraction, taken from the molecule.
    /// Blocks that are not adapted keep their published contraction.
    ///
    /// `density` is the density matrix `P` in the primitive basis, and the
    /// occupation operator of a block is `σ P̄ σ` with `P̄` the averaged
    /// block and `σ` the block's metric: the density carried by the atom's
    /// own functions. (The block of `S P S`, which also counts what the
    /// neighbours' functions put on the atom, gives sets tens to hundreds of
    /// millihartree worse.) A density with fewer occupied natural functions
    /// in a block than the block has functions — a Hartree–Fock density,
    /// typically — leaves the rest undetermined; a correlated density
    /// determines them all.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a matrix of another size;
    /// [`QError::Numeric`] for a singular block metric or dependent
    /// functions.
    pub fn natural(
        &self,
        ctx: &Ctx,
        density: &Matrix<f64>,
        metrics: &[Vec<Vec<f64>>],
    ) -> Result<Coefficients> {
        let averaged = self.primitive_average(density)?;
        let mut blocks = self.published(metrics)?.blocks;
        for (index, block) in self.blocks.iter().enumerate() {
            if !block.adaptable {
                continue;
            }
            let metric = &metrics[index];
            let p = metric.len();
            // σ^{1/2} and σ^{-1/2}, over the directions of the metric above
            // the floor: σ^{1/2} P̄ σ^{1/2} v = n v, and the function is
            // σ^{-1/2} v.
            let (values, vectors) = eigh(ctx, &to_matrix(metric))?;
            let mut root = vec![vec![0.0; p]; p];
            let mut forward = vec![vec![0.0; p]; p];
            for k in (0..p).filter(|&k| values[k] > METRIC_FLOOR) {
                let scale = 1.0 / values[k].sqrt();
                for i in 0..p {
                    for j in 0..p {
                        forward[i][j] += vectors.get(i, k) * vectors.get(j, k) * values[k].sqrt();
                    }
                }
                for i in 0..p {
                    for j in 0..p {
                        root[i][j] += vectors.get(i, k) * vectors.get(j, k) * scale;
                    }
                }
            }
            let mut orthogonal = Matrix::zeros(p, p);
            for i in 0..p {
                for j in 0..p {
                    let mut value = 0.0;
                    for x in 0..p {
                        for y in 0..p {
                            value += forward[i][x] * averaged[index][x][y] * forward[y][j];
                        }
                    }
                    orthogonal.set(i, j, value);
                }
            }
            let (occupations, naturals) = eigh(ctx, &orthogonal)?;
            let mut order: Vec<usize> = (0..p).collect();
            order.sort_by(|&a, &b| occupations[b].total_cmp(&occupations[a]));
            let functions: Vec<Vec<f64>> = order[..block.published.len()]
                .iter()
                .map(|&k| {
                    (0..p)
                        .map(|i| (0..p).map(|x| root[i][x] * naturals.get(x, k)).sum())
                        .collect()
                })
                .collect();
            blocks[index] = orthonormal(block, &functions, metric)?;
        }
        Ok(Coefficients { blocks })
    }

    /// The set with `coefficients`, as a stamped file. `note` goes into the
    /// file's `upstream_version` line after the name and hashes of the
    /// published set, and so into its identity.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for coefficients of another shape.
    pub fn file(&self, coefficients: &Coefficients, note: &str) -> Result<Adapted> {
        self.file_at(coefficients, &self.exponents(), note)
    }

    /// [`Plan::file`] with the same coefficients over primitives of other
    /// exponents — a trial set, written without rebuilding the primitive
    /// basis. The functions are normalised by the engine when the file is
    /// read; within a block they are no longer orthonormal, which no
    /// calculation in the set needs.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for coefficients or exponents of another
    /// shape, or exponents outside `[1e-6, 1e6]`.
    pub fn file_at(
        &self,
        coefficients: &Coefficients,
        exponents: &[Vec<f64>],
        note: &str,
    ) -> Result<Adapted> {
        self.check_shape(&coefficients.blocks)?;
        self.check_exponents(exponents)?;
        let mut elements: Vec<ElementBlock> = Vec::new();
        for ((block, functions), given) in
            self.blocks.iter().zip(&coefficients.blocks).zip(exponents)
        {
            let shells = functions.iter().map(|c| shell_of(block.l, given, c));
            match elements.iter_mut().find(|e| e.z == block.z) {
                Some(element) => element.shells.extend(shells),
                None => elements.push(ElementBlock {
                    symbol: qemicore_mol::element::symbol(block.z)?.to_string(),
                    z: block.z,
                    shells: shells.collect(),
                }),
            }
        }
        let mut file = BasisFile {
            name: format!("{} adapted", self.base),
            harmonic: self.harmonic,
            provenance: Provenance {
                upstream: UPSTREAM.into(),
                upstream_version: format!(
                    "from {} ({}); {note}",
                    self.base,
                    self.base_hashes.join(", ")
                ),
                citation: self.citation.clone(),
                recorded_hash: String::new(),
            },
            elements,
        };
        file.provenance.recorded_hash = file.stamp()?;
        let text = render(&file);
        Ok(Adapted { file, text })
    }

    /// `T` with `φ = χ T`: the functions of the set with `coefficients`, in
    /// the order [`BasisSet::build`] gives them on the molecule, over the
    /// functions of [`Plan::primitive`].
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for coefficients of another shape.
    pub fn transformation(&self, coefficients: &Coefficients) -> Result<Matrix<f64>> {
        self.check_shape(&coefficients.blocks)?;
        let mut t = Matrix::zeros(self.primitive.n_functions(), self.contracted_functions);
        let mut column = 0usize;
        // Atoms in order; within an atom its element's blocks in order;
        // within a block its functions; within a function its components.
        let atoms = self
            .blocks
            .iter()
            .map(|b| b.offsets.len())
            .max()
            .unwrap_or(0);
        let mut seen: std::collections::BTreeMap<u32, usize> = std::collections::BTreeMap::new();
        for &z in &self.atom_elements {
            let occurrence = *seen.entry(z).and_modify(|n| *n += 1).or_insert(0);
            debug_assert!(occurrence < atoms);
            for (block, functions) in self.blocks.iter().zip(&coefficients.blocks) {
                if block.z != z {
                    continue;
                }
                let offset = block.offsets[occurrence];
                for function in functions {
                    for m in 0..block.components {
                        for (i, &c) in function.iter().enumerate() {
                            t.set(offset + i * block.components + m, column, c);
                        }
                        column += 1;
                    }
                }
            }
        }
        Ok(t)
    }

    /// Fold `g = ∂E/∂T` onto the blocks: for block `b`, function `f` and
    /// primitive `i`, the sum of `g` over the atoms of the element and over
    /// `m`. Zero for a block that is not adapted.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a matrix that is not primitive functions
    /// by contracted functions.
    pub fn block_gradient(&self, g: &Matrix<f64>) -> Result<Direction> {
        if g.rows() != self.primitive.n_functions() || g.cols() != self.contracted_functions {
            return Err(invalid(format!(
                "the derivative must be {} x {}",
                self.primitive.n_functions(),
                self.contracted_functions
            )));
        }
        let mut out: Direction = self
            .blocks
            .iter()
            .map(|b| vec![vec![0.0; b.exponents.len()]; b.published.len()])
            .collect();
        let mut column = 0usize;
        let mut seen: std::collections::BTreeMap<u32, usize> = std::collections::BTreeMap::new();
        for &z in &self.atom_elements {
            let occurrence = *seen.entry(z).and_modify(|n| *n += 1).or_insert(0);
            for (index, block) in self.blocks.iter().enumerate() {
                if block.z != z {
                    continue;
                }
                let offset = block.offsets[occurrence];
                for f in 0..block.published.len() {
                    for m in 0..block.components {
                        if block.adaptable {
                            for i in 0..block.exponents.len() {
                                out[index][f][i] +=
                                    g.get(offset + i * block.components + m, column);
                            }
                        }
                        column += 1;
                    }
                }
            }
        }
        Ok(out)
    }

    /// The steepest-descent direction of a block gradient: `−σ⁻¹ g` with the
    /// part inside the block's own span removed (a change inside the span
    /// does not change the space, and so not the energy), in the metric `σ`
    /// of each block. Zero for a block that is not adapted.
    ///
    /// # Errors
    /// [`QError::Numeric`] when a block's metric is singular;
    /// [`QError::Cancelled`].
    pub fn descent(
        &self,
        ctx: &Ctx,
        coefficients: &Coefficients,
        gradient: &Direction,
        metrics: &[Vec<Vec<f64>>],
    ) -> Result<Direction> {
        self.check_shape(&coefficients.blocks)?;
        self.check_shape(gradient)?;
        let mut out = Vec::with_capacity(self.blocks.len());
        for (index, block) in self.blocks.iter().enumerate() {
            ctx.check_cancelled()?;
            let p = block.exponents.len();
            if !block.adaptable {
                out.push(vec![vec![0.0; p]; block.published.len()]);
                continue;
            }
            let metric = &metrics[index];
            let inverse = inverse_metric(ctx, block, metric)?;
            let basis = orthonormal(block, &coefficients.blocks[index], metric)?;
            let mut rows = Vec::with_capacity(block.published.len());
            for g in &gradient[index] {
                // d = −σ⁻¹ g, then minus its components along the span.
                let mut d: Vec<f64> = (0..p)
                    .map(|i| -inverse[i].iter().zip(g).map(|(a, b)| a * b).sum::<f64>())
                    .collect();
                for c in &basis {
                    let along = form(c, metric, &d);
                    for (di, &ci) in d.iter_mut().zip(c) {
                        *di -= along * ci;
                    }
                }
                rows.push(d);
            }
            out.push(rows);
        }
        Ok(out)
    }

    /// The average, over the atoms of each block's element and over `m`, of
    /// the block of a matrix in the primitive basis: for block `b` a
    /// `primitives × primitives` matrix.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a matrix of another size.
    pub fn primitive_average(&self, matrix: &Matrix<f64>) -> Result<Vec<Vec<Vec<f64>>>> {
        self.check(matrix)?;
        Ok(self
            .blocks
            .iter()
            .map(|block| {
                let p = block.exponents.len();
                let weight = 1.0 / (block.offsets.len() * block.components) as f64;
                let mut out = vec![vec![0.0; p]; p];
                for &offset in &block.offsets {
                    for m in 0..block.components {
                        for i in 0..p {
                            for j in 0..p {
                                out[i][j] += weight
                                    * matrix.get(
                                        offset + i * block.components + m,
                                        offset + j * block.components + m,
                                    );
                            }
                        }
                    }
                }
                symmetrise(&mut out);
                out
            })
            .collect())
    }

    /// The same average of a matrix in the contracted basis: for block `b` a
    /// `functions × functions` matrix.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a matrix of another size.
    pub fn contracted_average(&self, matrix: &Matrix<f64>) -> Result<Vec<Vec<Vec<f64>>>> {
        let n = self.contracted_functions;
        if matrix.rows() != n || matrix.cols() != n {
            return Err(invalid(format!(
                "the matrix must be {n} x {n}, the size of the contracted basis"
            )));
        }
        let mut out: Vec<Vec<Vec<f64>>> = self
            .blocks
            .iter()
            .map(|b| vec![vec![0.0; b.published.len()]; b.published.len()])
            .collect();
        let mut column = 0usize;
        for &z in &self.atom_elements {
            for (index, block) in self.blocks.iter().enumerate() {
                if block.z != z {
                    continue;
                }
                let f = block.published.len();
                let weight = 1.0 / (block.offsets.len() * block.components) as f64;
                for a in 0..f {
                    for b in 0..f {
                        for m in 0..block.components {
                            out[index][a][b] += weight
                                * matrix.get(
                                    column + a * block.components + m,
                                    column + b * block.components + m,
                                );
                        }
                    }
                }
                column += f * block.components;
            }
        }
        for block in &mut out {
            symmetrise(block);
        }
        Ok(out)
    }

    /// An approximate Newton direction: the block gradient divided by an
    /// estimate of the curvature along each direction.
    ///
    /// With the density frozen, the second derivative of the energy along a
    /// change `X` of one block's functions is `2n (F̄ X D̄ − σ X W̄)`, where
    /// `F̄` is the block's averaged primitive Fock matrix, `D̄` and `W̄` the
    /// block's averaged density and energy-weighted density over its own
    /// functions, and `n` the number of atoms times components the block
    /// stands for. Inside the complement of the block's span, and with `D̄`
    /// brought to the identity, that operator is diagonal in the eigenvectors
    /// of `F̄` there and of `D̄^{-1/2} W̄ D̄^{-1/2}`, with eigenvalues
    /// `a_k − μ_q`: the Fock energy of a direction outside the span minus
    /// that of a function inside it. The gradient is divided by them, each
    /// floored at [`CURVATURE_FLOOR`] so the result always descends.
    ///
    /// `fock` is [`Plan::primitive_average`] of the primitive Fock matrix;
    /// `density` and `weighted` are [`Plan::contracted_average`] of the
    /// contracted density and energy-weighted density. The coefficients must
    /// be orthonormal within each block ([`Plan::step`] leaves them so).
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for arguments of another shape;
    /// [`QError::Numeric`] from the eigensolver; [`QError::Cancelled`].
    #[allow(
        clippy::too_many_arguments,
        reason = "the block matrices of one Fock build, each named"
    )]
    pub fn newton_like(
        &self,
        ctx: &Ctx,
        coefficients: &Coefficients,
        gradient: &Direction,
        metrics: &[Vec<Vec<f64>>],
        fock: &[Vec<Vec<f64>>],
        density: &[Vec<Vec<f64>>],
        weighted: &[Vec<Vec<f64>>],
    ) -> Result<Direction> {
        self.check_shape(&coefficients.blocks)?;
        self.check_shape(gradient)?;
        let mut out = Vec::with_capacity(self.blocks.len());
        for (index, block) in self.blocks.iter().enumerate() {
            ctx.check_cancelled()?;
            let p = block.exponents.len();
            let f = block.published.len();
            if !block.adaptable {
                out.push(vec![vec![0.0; p]; f]);
                continue;
            }
            out.push(block_newton(
                ctx,
                block,
                &coefficients.blocks[index],
                &gradient[index],
                &metrics[index],
                &fock[index],
                &density[index],
                &weighted[index],
            )?);
        }
        Ok(out)
    }

    /// The same spaces with each adapted block's functions orthonormal in
    /// its metric, which is the form [`Plan::newton_like`] reads.
    ///
    /// # Errors
    /// [`QError::Numeric`] when a block's functions are linearly dependent.
    pub fn orthonormalised(
        &self,
        coefficients: &Coefficients,
        metrics: &[Vec<Vec<f64>>],
    ) -> Result<Coefficients> {
        self.check_shape(&coefficients.blocks)?;
        let mut blocks = Vec::with_capacity(self.blocks.len());
        for (index, block) in self.blocks.iter().enumerate() {
            blocks.push(if block.adaptable {
                orthonormal(block, &coefficients.blocks[index], &metrics[index])?
            } else {
                coefficients.blocks[index].clone()
            });
        }
        Ok(Coefficients { blocks })
    }

    /// `coefficients + step · direction`, each block then orthonormalised in
    /// its metric (which leaves its span, and so the energy, unchanged).
    ///
    /// # Errors
    /// [`QError::Numeric`] when a block loses rank.
    pub fn step(
        &self,
        coefficients: &Coefficients,
        direction: &Direction,
        step: f64,
        metrics: &[Vec<Vec<f64>>],
    ) -> Result<Coefficients> {
        self.check_shape(&coefficients.blocks)?;
        self.check_shape(direction)?;
        let mut blocks = Vec::with_capacity(self.blocks.len());
        for (index, block) in self.blocks.iter().enumerate() {
            if !block.adaptable {
                blocks.push(coefficients.blocks[index].clone());
                continue;
            }
            let moved: Vec<Vec<f64>> = coefficients.blocks[index]
                .iter()
                .zip(&direction[index])
                .map(|(c, d)| c.iter().zip(d).map(|(ci, di)| ci + step * di).collect())
                .collect();
            blocks.push(orthonormal(block, &moved, &metrics[index])?);
        }
        Ok(Coefficients { blocks })
    }

    /// `Σ g·d` over the adapted blocks: the first-order change of the energy
    /// along `direction`.
    #[must_use]
    pub fn slope(gradient: &Direction, direction: &Direction) -> f64 {
        gradient
            .iter()
            .zip(direction)
            .flat_map(|(g, d)| g.iter().zip(d))
            .flat_map(|(g, d)| g.iter().zip(d))
            .map(|(a, b)| a * b)
            .sum()
    }

    fn check(&self, overlap: &Matrix<f64>) -> Result<()> {
        let n = self.primitive.n_functions();
        if overlap.rows() != n || overlap.cols() != n {
            return Err(invalid(format!(
                "the overlap must be {n} x {n}, the size of the primitive basis"
            )));
        }
        Ok(())
    }

    fn check_shape(&self, blocks: &[Vec<Vec<f64>>]) -> Result<()> {
        let fits = blocks.len() == self.blocks.len()
            && blocks.iter().zip(&self.blocks).all(|(given, block)| {
                given.len() == block.published.len()
                    && given.iter().all(|row| row.len() == block.exponents.len())
            });
        if fits {
            Ok(())
        } else {
            Err(invalid("coefficients of another set's shape"))
        }
    }
}

/// The primitive basis as a stamped file: for each element its blocks by
/// angular momentum, one single-primitive shell an exponent.
fn primitive_file(
    base: &str,
    harmonic: Harmonic,
    base_hashes: &[String],
    citation: &str,
    elements: &[u32],
    blocks: &[Block],
) -> Result<BasisFile> {
    let mut file = BasisFile {
        name: format!("{base} primitives"),
        harmonic,
        provenance: Provenance {
            upstream: UPSTREAM.into(),
            upstream_version: format!("primitives of {base} ({})", base_hashes.join(", ")),
            citation: citation.to_owned(),
            recorded_hash: String::new(),
        },
        elements: elements
            .iter()
            .map(|&z| {
                Ok(ElementBlock {
                    symbol: qemicore_mol::element::symbol(z)?.to_string(),
                    z,
                    shells: blocks
                        .iter()
                        .filter(|b| b.z == z)
                        .flat_map(|b| {
                            b.exponents.iter().map(|&e| ShellSpec {
                                l: b.l,
                                exponents: vec![e],
                                coefficients: vec![1.0],
                            })
                        })
                        .collect(),
                })
            })
            .collect::<Result<_>>()?,
    };
    file.provenance.recorded_hash = file.stamp()?;
    Ok(file)
}

/// The blocks of one element, by angular momentum.
fn element_blocks(element: &ElementBlock, harmonic: Harmonic) -> Vec<Block> {
    let mut momenta: Vec<u32> = element.shells.iter().map(|s| s.l).collect();
    momenta.sort_unstable();
    momenta.dedup();
    momenta
        .into_iter()
        .map(|l| {
            let shells: Vec<&ShellSpec> = element.shells.iter().filter(|s| s.l == l).collect();
            let mut exponents: Vec<f64> = Vec::new();
            for shell in &shells {
                for (&e, &c) in shell.exponents.iter().zip(&shell.coefficients) {
                    if c != 0.0 && !exponents.iter().any(|x| x.to_bits() == e.to_bits()) {
                        exponents.push(e);
                    }
                }
            }
            let published: Vec<Vec<f64>> = shells
                .iter()
                .map(|shell| {
                    let mut row = vec![0.0; exponents.len()];
                    for (&e, &c) in shell.exponents.iter().zip(&shell.coefficients) {
                        if let Some(i) = exponents.iter().position(|x| x.to_bits() == e.to_bits()) {
                            row[i] += c;
                        }
                    }
                    row
                })
                .collect();
            let pure = harmonic == Harmonic::Spherical || l <= 1;
            let components = match harmonic {
                Harmonic::Spherical => 2 * l as usize + 1,
                Harmonic::Cartesian => (l as usize + 1) * (l as usize + 2) / 2,
            };
            Block {
                z: element.z,
                l,
                adaptable: pure && exponents.len() > published.len(),
                exponents,
                published,
                offsets: Vec::new(),
                components,
            }
        })
        .collect()
}

/// `D̄^{-1/2}` (eigenvalues floored at [`OCCUPATION_FLOOR`]) and
/// `M = D̄^{-1/2} W̄ D̄^{-1/2}` of one block.
fn occupation_frame(
    ctx: &Ctx,
    density: &[Vec<f64>],
    weighted: &[Vec<f64>],
) -> Result<(Vec<Vec<f64>>, Matrix<f64>)> {
    let f = density.len();
    let (d_values, dv) = eigh(ctx, &to_matrix(density))?;
    let mut inverse_root = vec![vec![0.0; f]; f];
    for (q, &d) in d_values.iter().enumerate() {
        let scale = 1.0 / d.max(OCCUPATION_FLOOR).sqrt();
        for i in 0..f {
            for j in 0..f {
                inverse_root[i][j] += dv.get(i, q) * dv.get(j, q) * scale;
            }
        }
    }
    let mut m = Matrix::zeros(f, f);
    for i in 0..f {
        for j in 0..=i {
            let mut value = 0.0;
            for x in 0..f {
                for y in 0..f {
                    value += inverse_root[i][x] * weighted[x][y] * inverse_root[y][j];
                }
            }
            m.set(i, j, value);
            m.set(j, i, value);
        }
    }
    Ok((inverse_root, m))
}

/// The approximate Newton direction of one adapted block: see
/// [`Plan::newton_like`].
#[allow(
    clippy::too_many_arguments,
    reason = "the block matrices of one Fock build, each named"
)]
fn block_newton(
    ctx: &Ctx,
    block: &Block,
    functions: &[Vec<f64>],
    gradient: &[Vec<f64>],
    metric: &[Vec<f64>],
    fock: &[Vec<f64>],
    density: &[Vec<f64>],
    weighted: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>> {
    let p = block.exponents.len();
    let f = block.published.len();
    let complement = complement(functions, metric);
    let c = complement.len();
    // A = Qᵀ F̄ Q over the complement.
    let mut a = Matrix::zeros(c, c);
    for (k, qk) in complement.iter().enumerate() {
        for (l, ql) in complement.iter().enumerate().take(k + 1) {
            let value = form(qk, fock, ql);
            a.set(k, l, value);
            a.set(l, k, value);
        }
    }
    let (a_values, u) = eigh(ctx, &a)?;
    // D̄^{-1/2}, and M = D̄^{-1/2} W̄ D̄^{-1/2}.
    let (inverse_root, m) = occupation_frame(ctx, density, weighted)?;
    let (m_values, v) = eigh(ctx, &m)?;
    // R = −Qᵀ ḡ / 2, with ḡ the gradient per atom and component.
    let count = (block.offsets.len() * block.components) as f64;
    // r[k][b]: complement direction k, function b.
    let r: Vec<Vec<f64>> = complement
        .iter()
        .map(|qk| {
            gradient
                .iter()
                .map(|g| -0.5 * qk.iter().zip(g).map(|(x, y)| x * y).sum::<f64>() / count)
                .collect()
        })
        .collect();
    // Z' = Uᵀ (R D̄^{-1/2}) V, divided by the curvatures; Y = U Z' Vᵀ D̄^{-1/2}.
    let rd: Vec<Vec<f64>> = r
        .iter()
        .map(|row| {
            (0..f)
                .map(|j| (0..f).map(|b| row[b] * inverse_root[b][j]).sum())
                .collect()
        })
        .collect();
    let mut z = vec![vec![0.0; f]; c];
    for k in 0..c {
        for q in 0..f {
            let mut value = 0.0;
            for (l, row) in rd.iter().enumerate() {
                for (j, &x) in row.iter().enumerate() {
                    value += u.get(l, k) * x * v.get(j, q);
                }
            }
            z[k][q] = value / (a_values[k] - m_values[q]).max(CURVATURE_FLOOR);
        }
    }
    let mut y = vec![vec![0.0; f]; c];
    for l in 0..c {
        for b in 0..f {
            let mut value = 0.0;
            for k in 0..c {
                for q in 0..f {
                    for j in 0..f {
                        value += u.get(l, k) * z[k][q] * v.get(j, q) * inverse_root[j][b];
                    }
                }
            }
            y[l][b] = value;
        }
    }
    // X = Q Y: one vector over the primitives for each function.
    let mut rows = vec![vec![0.0; p]; f];
    for (l, ql) in complement.iter().enumerate() {
        for (b, row) in rows.iter_mut().enumerate() {
            for (xi, &qi) in row.iter_mut().zip(ql) {
                *xi += y[l][b] * qi;
            }
        }
    }
    Ok(rows)
}

fn symmetrise(m: &mut [Vec<f64>]) {
    for i in 0..m.len() {
        for j in 0..i {
            let mean = 0.5 * (m[i][j] + m[j][i]);
            m[i][j] = mean;
            m[j][i] = mean;
        }
    }
}

fn to_matrix(rows: &[Vec<f64>]) -> Matrix<f64> {
    let n = rows.len();
    let mut m = Matrix::zeros(n, n);
    for (i, row) in rows.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            m.set(i, j, value);
        }
    }
    m
}

/// A basis, orthonormal in the metric, of the directions orthogonal to
/// `functions`: unit vectors projected off the functions and off each other,
/// the one with the largest remainder first (the first index on a tie).
fn complement(functions: &[Vec<f64>], metric: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let p = metric.len();
    let mut chosen: Vec<Vec<f64>> = Vec::new();
    let mut used = vec![false; p];
    while functions.len() + chosen.len() < p {
        let mut best: Option<(usize, f64, Vec<f64>)> = None;
        for i in (0..p).filter(|&i| !used[i]) {
            let mut e = vec![0.0; p];
            e[i] = 1.0;
            for _ in 0..2 {
                for done in functions.iter().chain(&chosen) {
                    let along = form(done, metric, &e);
                    for (ei, &di) in e.iter_mut().zip(done) {
                        *ei -= along * di;
                    }
                }
            }
            let norm2 = form(&e, metric, &e);
            if best.as_ref().is_none_or(|(_, b, _)| norm2 > *b) {
                best = Some((i, norm2, e));
            }
        }
        let Some((i, norm2, mut e)) = best else { break };
        used[i] = true;
        if norm2 <= METRIC_FLOOR {
            break;
        }
        let norm = norm2.sqrt();
        for value in &mut e {
            *value /= norm;
        }
        chosen.push(e);
    }
    chosen
}

/// One function of a block as a file shell: the primitives it has weight on.
fn shell_of(l: u32, exponents: &[f64], coefficients: &[f64]) -> ShellSpec {
    let (exponents, coefficients): (Vec<f64>, Vec<f64>) = exponents
        .iter()
        .zip(coefficients)
        .filter(|&(_, &c)| c != 0.0)
        .map(|(&e, &c)| (e, c))
        .unzip();
    ShellSpec {
        l,
        exponents,
        coefficients,
    }
}

fn numeric(message: String) -> QError {
    QError::Numeric {
        operation: "basis::auto::adapt".into(),
        message,
    }
}

/// `xᵀ M y` for vectors over a block's primitives.
fn form(x: &[f64], m: &[Vec<f64>], y: &[f64]) -> f64 {
    x.iter()
        .zip(m)
        .map(|(&xi, row)| xi * row.iter().zip(y).map(|(a, b)| a * b).sum::<f64>())
        .sum()
}

/// Fix the sign of a function: its coefficient of largest magnitude is
/// positive (the first such on a tie).
fn fix_sign(c: &mut [f64]) {
    let mut pivot = 0;
    for (i, x) in c.iter().enumerate() {
        if x.abs() > c[pivot].abs() {
            pivot = i;
        }
    }
    if c[pivot] < 0.0 {
        for x in c.iter_mut() {
            *x = -*x;
        }
    }
}

/// Gram–Schmidt in the block's metric, in the order given, twice over for the
/// rounding one pass leaves.
fn orthonormal(
    block: &Block,
    functions: &[Vec<f64>],
    metric: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>> {
    let mut out: Vec<Vec<f64>> = Vec::with_capacity(functions.len());
    for function in functions {
        let mut c = function.clone();
        for _ in 0..2 {
            for done in &out {
                let along = form(done, metric, &c);
                for (ci, &di) in c.iter_mut().zip(done) {
                    *ci -= along * di;
                }
            }
        }
        let norm2 = form(&c, metric, &c);
        if !(norm2 > METRIC_FLOOR && norm2.is_finite()) {
            return Err(numeric(format!(
                "the functions of Z = {}, l = {} are linearly dependent",
                block.z, block.l
            )));
        }
        let norm = norm2.sqrt();
        for value in &mut c {
            *value /= norm;
        }
        fix_sign(&mut c);
        out.push(c);
    }
    Ok(out)
}

/// `σ⁻¹` over the directions of the metric above the floor.
fn inverse_metric(ctx: &Ctx, block: &Block, metric: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let p = metric.len();
    let mut m = Matrix::zeros(p, p);
    for (i, row) in metric.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            m.set(i, j, value);
        }
    }
    let (s, u) = eigh(ctx, &m)?;
    if s.iter().all(|&x| x <= METRIC_FLOOR) {
        return Err(numeric(format!(
            "the metric of Z = {}, l = {} is singular",
            block.z, block.l
        )));
    }
    let mut inverse = vec![vec![0.0; p]; p];
    for k in (0..p).filter(|&k| s[k] > METRIC_FLOOR) {
        for i in 0..p {
            for j in 0..p {
                inverse[i][j] += u.get(i, k) * u.get(j, k) / s[k];
            }
        }
    }
    Ok(inverse)
}

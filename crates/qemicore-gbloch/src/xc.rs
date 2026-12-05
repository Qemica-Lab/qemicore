//! Bloch functions on the cell quadrature, the density they carry, and the
//! exchange–correlation energy and matrices of a semilocal functional.
//!
//! # The equations
//!
//! With `φ_μk(r) = Σ_T e^{ik·T} μ(r − T)` and `P(k) = 2 C_occ C_occ†`,
//!
//! ```text
//! ρ(r)      = (1/N_k) Σ_k Σ_μν P_μν(k) φ_μk(r) φ*_νk(r)
//! ∇ρ(r)     = (1/N_k) Σ_k 2 Re Σ_μν P_μν(k) φ_μk(r) ∇φ*_νk(r)
//! E_xc      = Σ_g w_g e(ρ_g, |∇ρ_g|²)                         per cell
//! V_μν(k)   = Σ_g w_g [ v_ρ φ*_μk φ_νk + (2 v_σαα + v_σαβ) ½∇ρ · ∇(φ*_μk φ_νk) ]
//! ```
//!
//! so that `δE_xc = (1/N_k) Σ_k Re tr[V(k) δP(k)]`, the pairing every energy
//! of this crate uses. `ρ` is real at each k-point separately because `P(k)`
//! is Hermitian; the imaginary part of the sum as computed is rounding and
//! is reported. The functional is not written here: every point is handed,
//! as the closed-shell pair of spin densities, to
//! [`qemicore_dft::functional::Functional::evaluate`], with the same density
//! floor as the molecular quadrature.
//!
//! # The lattice sum of a basis function
//!
//! The sum over `T` at a point converges like the Gaussian itself. A shell
//! enters at the image `T` while the rigorous envelope of its functions (and
//! of their gradients, when they are wanted) is at least the threshold at
//! that distance, so the cut is a sphere about the point whose radius depends
//! on the shell alone. What every image beyond the sphere could add is
//! bounded by the lattice sum of the envelope
//! (`crate::bounds::Envelope::lattice_remainder`) and reported as a
//! rigorous bound on the error of one function value. A supercell and the
//! k-mesh it folds to keep the same terms.
//!
//! # Stored or direct
//!
//! The values of every Bloch function at every point and k-point are
//! `16 N_g N_k N` bytes, four times that with gradients: gigabytes for a few
//! atoms on a small mesh, and the largest array of a Kohn–Sham job. [`sample`]
//! holds them for the whole grid. [`sample_direct`] holds nothing: every
//! evaluation recomputes them a batch of points at a time
//! ([`DIRECT_BYTES`] of values), which repeats the lattice sums of the basis
//! at every evaluation (β-cristobalite, 6-31G, 2×2×2, PBE: a job of 27 s
//! and 8.9 GB becomes one of 35 s and 1.2 GB). [`sample_admitted`] stores
//! the table when the memory budget has room for it and is direct otherwise. A point's values are computed
//! by the same loop either way, and its density, its functional values and
//! its terms of every matrix element are formed and summed in the same
//! order, so the two give the same numbers to the bit.
//!
//! # Determinism
//!
//! Points are sampled, and their densities formed, in parallel chunks that
//! own disjoint slots; the energy is folded serially in point order; each
//! element of each `V(k)` is summed over the points in order by the task
//! that owns its row. The thread count cannot reach the numbers.

use rayon::prelude::*;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_dft::functional::{DENSITY_CUTOFF, Density, Functional, composite, kinetic};
use qemicore_tensor::workspace::Reservation;

use crate::bounds::{Envelope, reach};
use crate::cell::{Cell, KPoints, lattice_points};
use crate::grid::Grid;
use crate::hermite::ShellData;
use crate::linalg::{C, CMatrix, phase};

/// Grid points per parallel task.
const POINT_CHUNK: usize = 128;

/// Bytes of Bloch-function values a direct evaluation holds at once: one
/// batch of points, recomputed for every evaluation.
pub const DIRECT_BYTES: usize = 256 << 20;

/// Rows of one `V(k)` per assembly task.
const ROW_BLOCK: usize = 8;

/// Envelope value below which a shell leaves the lattice sum at a point.
pub const DEFAULT_VALUE_THRESHOLD: f64 = 1e-10;

/// The name this consumer gives itself in a refusal.
const CONSUMER: &str = "the periodic Gaussian exchange-correlation quadrature";

/// Refuse what a quadrature of point values of `ρ` and `∇ρ` cannot carry: a
/// functional of the kinetic-energy density, a range-separated hybrid and a
/// functional with nonlocal correlation, each by name.
///
/// # Errors
/// Returns [`QError::Unsupported`] naming the functional and the reason.
pub fn admit(functional: &dyn Functional) -> Result<()> {
    kinetic::refuse(functional, CONSUMER)?;
    composite::refuse(functional, CONSUMER)?;
    let fraction = functional.exact_exchange();
    if !(0.0..=1.0).contains(&fraction) {
        return Err(QError::Unsupported {
            what: format!(
                "{CONSUMER} for {} with an exact-exchange fraction of {fraction}",
                functional.name()
            ),
            hint: Some("a global hybrid keeps between none and all of the exchange".into()),
        });
    }
    Ok(())
}

/// Bytes of the table of Bloch-function values: `16 N_g N_k N` complex
/// numbers, four times that with gradients.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if the product overflows.
pub fn table_bytes(
    points: usize,
    kpoints: usize,
    functions: usize,
    gradients: bool,
) -> Result<u64> {
    let width = if gradients { 4_u64 } else { 1 };
    (points as u64)
        .checked_mul(kpoints as u64)
        .and_then(|v| v.checked_mul(functions as u64))
        .and_then(|v| v.checked_mul(16 * width))
        .ok_or_else(|| QError::InvalidInput {
            field: "gbloch.xc.table".into(),
            message: "the table of basis values overflows its byte count".into(),
        })
}

/// Where the values of a [`Sampled`] are.
#[derive(Debug, Clone)]
enum Storage {
    /// `[((g·N_k + k)·N + μ)·width + c]`: `c = 0` the value, `1..=3` the gradient.
    Table(Vec<C>),
    /// Nowhere: computed from this a batch of points at a time.
    Direct(Box<Source>),
}

/// What the Bloch-function values at a point are computed from.
#[derive(Debug, Clone)]
struct Source {
    /// The lattice vectors and their duals ([`Cell::lattice`]).
    lattice: ([[f64; 3]; 3], [[f64; 3]; 3]),
    shells: Vec<ShellData>,
    /// First basis function of each shell.
    offsets: Vec<usize>,
    atoms: Vec<AtomShells>,
    /// The k-points, Cartesian.
    kvectors: Vec<[f64; 3]>,
    /// The grid points.
    points: Vec<[f64; 3]>,
    /// Most functions, or Cartesian components, of one shell.
    largest: usize,
}

/// The values of a run of consecutive grid points.
struct View<'a> {
    /// The table of those points alone, laid out as [`Storage::Table`].
    table: &'a [C],
    /// The first point.
    first: usize,
    /// Entries per point and k-point: `N × width`.
    row: usize,
    nk: usize,
}

impl View<'_> {
    /// The points the view holds.
    fn points(&self) -> std::ops::Range<usize> {
        self.first..self.first + self.table.len() / (self.row * self.nk).max(1)
    }

    /// The `N × width` entries of one point and k-point.
    fn block(&self, point: usize, k: usize) -> &[C] {
        let at = ((point - self.first) * self.nk + k) * self.row;
        &self.table[at..at + self.row]
    }
}

/// Bloch functions, and optionally their gradients, at every grid point and
/// every k-point: stored, or recomputed a batch of points at a time.
#[derive(Debug, Clone)]
pub struct Sampled {
    nk: usize,
    nbf: usize,
    width: usize,
    storage: Storage,
    weights: Vec<f64>,
    /// Rigorous bound on what the lattice sum of one function value leaves out.
    pub value_tail: f64,
    /// The same for one gradient component; zero without gradients.
    pub gradient_tail: f64,
    /// Largest number of lattice images one atom's shells were visited at for
    /// a single point.
    pub images: usize,
    /// Bytes of the values held at once: the whole table when it is stored,
    /// one batch of points when it is not.
    pub table_bytes: u64,
    /// The threshold the lattice sums were cut on.
    pub threshold: f64,
}

impl Sampled {
    /// Grid points.
    #[must_use]
    pub fn points(&self) -> usize {
        self.weights.len()
    }

    /// k-points.
    #[must_use]
    pub fn kpoints(&self) -> usize {
        self.nk
    }

    /// Basis functions per cell.
    #[must_use]
    pub fn functions(&self) -> usize {
        self.nbf
    }

    /// Whether gradients were sampled.
    #[must_use]
    pub fn gradients(&self) -> bool {
        self.width == 4
    }

    /// The quadrature weights, in point order.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Whether the values are held for the whole grid ([`sample`]) and not
    /// recomputed by every evaluation ([`sample_direct`]).
    #[must_use]
    pub fn stored(&self) -> bool {
        matches!(self.storage, Storage::Table(_))
    }

    /// The `N × width` entries of one point and every k-point: read from the
    /// table, or computed for this point alone.
    fn at(&self, point: usize) -> Vec<C> {
        let stride = self.nk * self.nbf * self.width;
        match &self.storage {
            Storage::Table(table) => table[point * stride..(point + 1) * stride].to_vec(),
            Storage::Direct(source) => {
                let mut out = vec![C::ZERO; stride];
                source
                    .point(point, self.nk, self.nbf, self.width, &mut out)
                    .expect("the lattice sums of a point were enumerated when it was sampled");
                out
            }
        }
    }

    /// `φ_μk` at grid point `point`.
    ///
    /// # Panics
    /// If an index is out of range.
    #[must_use]
    pub fn value(&self, point: usize, k: usize, mu: usize) -> C {
        assert!(point < self.points(), "grid point out of range");
        self.at(point)[(k * self.nbf + mu) * self.width]
    }

    /// `∇φ_μk` at grid point `point`; zero if gradients were not sampled.
    ///
    /// # Panics
    /// If an index is out of range.
    #[must_use]
    pub fn gradient(&self, point: usize, k: usize, mu: usize) -> [C; 3] {
        assert!(point < self.points(), "grid point out of range");
        if self.width == 4 {
            let values = self.at(point);
            let at = (k * self.nbf + mu) * 4;
            [values[at + 1], values[at + 2], values[at + 3]]
        } else {
            [C::ZERO; 3]
        }
    }

    /// Hand `each` the values of the whole grid as runs of consecutive
    /// points, in point order: one run when the table is stored, otherwise
    /// batches of at most [`DIRECT_BYTES`] of values, each computed, handed
    /// over and overwritten by the next.
    fn batches(&self, ctx: &Ctx, mut each: impl FnMut(&View<'_>) -> Result<()>) -> Result<()> {
        let row = self.nbf * self.width;
        let stride = self.nk * row;
        let source = match &self.storage {
            Storage::Table(table) => {
                return each(&View {
                    table,
                    first: 0,
                    row,
                    nk: self.nk,
                });
            }
            Storage::Direct(source) => source,
        };
        // The batch is as large as [`DIRECT_BYTES`] and the budget allow,
        // down to one parallel chunk: its size moves no number.
        let mut batch = direct_batch(stride).min(self.points().next_multiple_of(POINT_CHUNK));
        let _memory = loop {
            match Reservation::new(ctx, (16 * batch * stride) as u64) {
                Ok(memory) => break memory,
                Err(refusal) if batch <= POINT_CHUNK => return Err(refusal),
                Err(_) => batch = (batch / 2).next_multiple_of(POINT_CHUNK),
            }
        };
        let mut table = vec![C::ZERO; batch * stride];
        for first in (0..self.points()).step_by(batch) {
            ctx.check_cancelled()?;
            let count = batch.min(self.points() - first);
            let slots = &mut table[..count * stride];
            slots.fill(C::ZERO);
            source.fill(ctx, first, self.nk, self.nbf, self.width, slots)?;
            each(&View {
                table: slots,
                first,
                row,
                nk: self.nk,
            })?;
        }
        Ok(())
    }
}

/// Points of one batch of a direct evaluation: [`DIRECT_BYTES`] of values in
/// whole parallel chunks, and at least one chunk.
fn direct_batch(stride: usize) -> usize {
    (DIRECT_BYTES / (16 * stride.max(1)) / POINT_CHUNK).max(1) * POINT_CHUNK
}

/// The shells of one atom and how far their lattice sums reach.
#[derive(Debug, Clone)]
struct AtomShells {
    position: [f64; 3],
    /// `(shell, squared radius of its sphere)`.
    shells: Vec<(usize, f64)>,
    radius: f64,
}

/// `x^n` for the small powers of a Cartesian Gaussian.
#[allow(clippy::cast_possible_wrap, clippy::cast_possible_truncation)] // n ≤ 3.
fn power(x: f64, n: usize) -> f64 {
    x.powi(n as i32)
}

/// `∂_x [x^n R(r²)]` given `x^n`, `R` and `slope = (dR/dx)/x`.
fn derivative(x: f64, n: usize, xn: f64, radial: f64, slope: f64) -> f64 {
    let lowered = if n == 0 {
        0.0
    } else {
        n as f64 * power(x, n - 1) * radial
    };
    lowered + xn * x * slope
}

/// The functions of `shell` (and their gradients) at displacement `d` from
/// its centre, as `size × width` values.
fn shell_values(shell: &ShellData, d: [f64; 3], width: usize, cart: &mut [f64], out: &mut [f64]) {
    let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    let (mut radial, mut slope) = (0.0, 0.0);
    for &(alpha, c) in &shell.prims {
        let term = c * (-alpha * r2).exp();
        radial += term;
        slope -= 2.0 * alpha * term;
    }
    let ncart = shell.ncart();
    for (index, comp) in shell.comps.iter().enumerate() {
        let p = [0, 1, 2].map(|c| power(d[c], comp[c]));
        cart[index * width] = p[0] * p[1] * p[2] * radial;
        if width == 4 {
            cart[index * 4 + 1] = derivative(d[0], comp[0], p[0], radial, slope) * p[1] * p[2];
            cart[index * 4 + 2] = derivative(d[1], comp[1], p[1], radial, slope) * p[0] * p[2];
            cart[index * 4 + 3] = derivative(d[2], comp[2], p[2], radial, slope) * p[0] * p[1];
        }
    }
    let size = shell.size;
    for f in 0..size {
        for c in 0..width {
            let mut acc = 0.0;
            for a in 0..ncart {
                acc += shell.to_ao[a * size + f] * cart[a * width + c];
            }
            out[f * width + c] = acc;
        }
    }
}

impl Source {
    /// Add the values of grid point `point` at every k-point into `out`
    /// (`N_k × N × width` entries, zero on entry). Returns the largest
    /// number of lattice images one atom's shells were visited at.
    fn point(
        &self,
        point: usize,
        nk: usize,
        nbf: usize,
        width: usize,
        out: &mut [C],
    ) -> Result<usize> {
        let mut cart = vec![0.0; self.largest * width];
        let mut values = vec![0.0; self.largest * width];
        let mut phases = vec![C::ZERO; nk];
        self.accumulate(point, nbf, width, out, &mut cart, &mut values, &mut phases)
    }

    /// [`Self::point`] with its three work arrays supplied.
    #[allow(clippy::too_many_arguments)] // The point, its slot and the work arrays of the task.
    fn accumulate(
        &self,
        point: usize,
        nbf: usize,
        width: usize,
        out: &mut [C],
        cart: &mut [f64],
        values: &mut [f64],
        phases: &mut [C],
    ) -> Result<usize> {
        let point = self.points[point];
        let mut most = 0_usize;
        for atom in &self.atoms {
            let centre = [0, 1, 2].map(|c| point[c] - atom.position[c]);
            let translations =
                lattice_points(&self.lattice.0, &self.lattice.1, centre, atom.radius)?;
            most = most.max(translations.len());
            for t in translations {
                let d = [0, 1, 2].map(|c| centre[c] - t[c]);
                let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                for (slot, kvec) in phases.iter_mut().zip(&self.kvectors) {
                    *slot = phase(kvec[0] * t[0] + kvec[1] * t[1] + kvec[2] * t[2]);
                }
                for &(index, radius2) in &atom.shells {
                    if r2 > radius2 {
                        continue;
                    }
                    let shell = &self.shells[index];
                    shell_values(shell, d, width, cart, values);
                    let count = shell.size * width;
                    for (k, &factor) in phases.iter().enumerate() {
                        let at = (k * nbf + self.offsets[index]) * width;
                        for (slot, &value) in out[at..at + count].iter_mut().zip(&values[..count]) {
                            *slot += factor.scale(value);
                        }
                    }
                }
            }
        }
        Ok(most)
    }

    /// Add the values of the points from `first` on into `slots` (zero on
    /// entry), one `N_k × N × width` run per point, in parallel chunks that
    /// own disjoint points. Returns the largest number of lattice images one
    /// atom's shells were visited at for a single point.
    fn fill(
        &self,
        ctx: &Ctx,
        first: usize,
        nk: usize,
        nbf: usize,
        width: usize,
        slots: &mut [C],
    ) -> Result<usize> {
        let stride = nk * nbf * width;
        let images: Vec<usize> = slots
            .par_chunks_mut(POINT_CHUNK * stride.max(1))
            .enumerate()
            .map(|(chunk, slots)| -> Result<usize> {
                ctx.check_cancelled()?;
                let mut cart = vec![0.0; self.largest * width];
                let mut values = vec![0.0; self.largest * width];
                let mut phases = vec![C::ZERO; nk];
                let mut most = 0_usize;
                for (offset, out) in slots.chunks_mut(stride).enumerate() {
                    most = most.max(self.accumulate(
                        first + chunk * POINT_CHUNK + offset,
                        nbf,
                        width,
                        out,
                        &mut cart,
                        &mut values,
                        &mut phases,
                    )?);
                }
                Ok(most)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(images.into_iter().max().unwrap_or(0))
    }

    /// The largest number of lattice images one atom's shells are visited at
    /// for a single point, counted without evaluating a function.
    fn images(&self, ctx: &Ctx) -> Result<usize> {
        let most: Vec<usize> = self
            .points
            .par_chunks(POINT_CHUNK)
            .map(|points| -> Result<usize> {
                ctx.check_cancelled()?;
                let mut most = 0_usize;
                for point in points {
                    for atom in &self.atoms {
                        let centre = [0, 1, 2].map(|c| point[c] - atom.position[c]);
                        let translations =
                            lattice_points(&self.lattice.0, &self.lattice.1, centre, atom.radius)?;
                        most = most.max(translations.len());
                    }
                }
                Ok(most)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(most.into_iter().max().unwrap_or(0))
    }
}

/// How [`sampled`] keeps the values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Keep {
    /// The whole table.
    Stored,
    /// Nothing between evaluations.
    Direct,
    /// The whole table when the memory budget admits it beside `held` bytes
    /// the caller holds unreserved, nothing otherwise.
    Admitted {
        /// Bytes held beside the table without a reservation.
        held: u64,
    },
}

/// Sample the Bloch functions of `cell` at every point of `grid` and every
/// k-point of `kpoints`, and hold the values for the whole grid.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a threshold outside `1e-16..=1e-4`
/// and for a grid that is not that of this cell (another atom count,
/// mismatched or non-finite arrays), and propagates memory admission of the
/// table and cancellation.
pub fn sample(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    grid: &Grid,
    gradients: bool,
    threshold: f64,
) -> Result<Sampled> {
    sampled(ctx, cell, kpoints, grid, gradients, threshold, Keep::Stored)
}

/// As [`sample`], holding no values: every evaluation computes them a batch
/// of points at a time ([`DIRECT_BYTES`]), and returns the numbers [`sample`]
/// gives to the bit. The memory of the table is traded for its lattice sums
/// at every evaluation.
///
/// # Errors
/// As [`sample`], without the admission of the table.
pub fn sample_direct(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    grid: &Grid,
    gradients: bool,
    threshold: f64,
) -> Result<Sampled> {
    sampled(ctx, cell, kpoints, grid, gradients, threshold, Keep::Direct)
}

/// [`sample`] when the memory budget has room for the table, and
/// [`sample_direct`] when it has not: the same numbers either way, so the
/// budget decides the time a job takes and never its result.
///
/// `held` is what the caller holds beside the table without a reservation
/// in the budget — the fitted tensors of the job — and the table is stored
/// only when the budget has room for both.
///
/// # Errors
/// As [`sample_direct`].
pub fn sample_admitted(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    grid: &Grid,
    gradients: bool,
    threshold: f64,
    held: u64,
) -> Result<Sampled> {
    let keep = Keep::Admitted { held };
    sampled(ctx, cell, kpoints, grid, gradients, threshold, keep)
}

#[allow(clippy::too_many_lines)] // Setup, one parallel pass, and its bounds.
fn sampled(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    grid: &Grid,
    gradients: bool,
    threshold: f64,
    keep: Keep,
) -> Result<Sampled> {
    let ctx = ctx.child("gbloch/xc/sample");
    ctx.check_cancelled()?;
    if !(threshold.is_finite() && (1e-16..=1e-4).contains(&threshold)) {
        return Err(QError::InvalidInput {
            field: "gbloch.xc.value_threshold".into(),
            message: format!("{threshold:e} is outside 1e-16..=1e-4"),
        });
    }
    let np = grid.len();
    if grid.atoms != cell.atoms().len()
        || grid.weights.len() != np
        || grid.weights.iter().any(|w| !w.is_finite())
        || grid.points.iter().flatten().any(|x| !x.is_finite())
    {
        return Err(QError::InvalidInput {
            field: "gbloch.xc.grid".into(),
            message: "the grid is not a finite quadrature of this cell".into(),
        });
    }
    let (nk, nbf) = (kpoints.len(), cell.basis().n_functions());
    let width = if gradients { 4 } else { 1 };
    let bytes = table_bytes(np, nk, nbf, gradients)?;
    let stored = match keep {
        Keep::Stored => true,
        Keep::Direct => false,
        Keep::Admitted { held } => ctx.memory().check(bytes.saturating_add(held)).is_ok(),
    };
    let _memory = Reservation::new(&ctx, if stored { bytes } else { 0 })?;

    let shells: Vec<ShellData> = cell.basis().shells.iter().map(ShellData::new).collect();
    let offsets = cell.basis().shell_offsets();
    let (half, volume) = (cell.half_diagonal(), cell.volume());
    let mut atoms: Vec<AtomShells> = cell
        .atoms()
        .iter()
        .map(|a| AtomShells {
            position: [a.position.x, a.position.y, a.position.z],
            shells: Vec::new(),
            radius: 0.0,
        })
        .collect();
    let (mut value_tail, mut gradient_tail) = (0.0_f64, 0.0_f64);
    for (index, (shell, source)) in shells.iter().zip(&cell.basis().shells).enumerate() {
        let value = Envelope::value(shell);
        let slope = Envelope::gradient(shell);
        let radius = if gradients {
            reach(|r2| value.at(r2).max(slope.at(r2)), threshold)
        } else {
            reach(|r2| value.at(r2), threshold)
        };
        value_tail = value_tail.max(value.lattice_remainder(radius, half, volume));
        if gradients {
            gradient_tail = gradient_tail.max(slope.lattice_remainder(radius, half, volume));
        }
        let atom = &mut atoms[source.atom];
        atom.shells.push((index, radius * radius));
        atom.radius = atom.radius.max(radius);
    }
    let largest = shells
        .iter()
        .map(|s| s.size.max(s.ncart()))
        .max()
        .unwrap_or(1);
    let stride = nk * nbf * width;
    let source = Source {
        lattice: cell.lattice(),
        shells,
        offsets,
        atoms,
        kvectors: kpoints.cartesian().to_vec(),
        points: grid.points.clone(),
        largest,
    };

    let (storage, images, held) = if stored {
        let mut table = vec![C::ZERO; np * stride];
        let images = source.fill(&ctx, 0, nk, nbf, width, &mut table)?;
        (Storage::Table(table), images, bytes)
    } else {
        let images = source.images(&ctx)?;
        let held = (16 * direct_batch(stride).min(np) * stride) as u64;
        (Storage::Direct(Box::new(source)), images, held)
    };

    Ok(Sampled {
        nk,
        nbf,
        width,
        storage,
        weights: grid.weights.clone(),
        value_tail,
        gradient_tail,
        images,
        table_bytes: held,
        threshold,
    })
}

/// The density on the grid.
#[derive(Debug, Clone, PartialEq)]
pub struct OnGrid {
    /// `ρ` at each point, in Bohr⁻³.
    pub density: Vec<f64>,
    /// `∇ρ` at each point; empty when gradients were not sampled.
    pub gradient: Vec<[f64; 3]>,
    /// Largest `|Im ρ|` over the points before it was dropped.
    pub imaginary: f64,
}

fn check_densities(sampled: &Sampled, densities: &[CMatrix]) -> Result<()> {
    let n = sampled.nbf;
    if densities.len() != sampled.nk || densities.iter().any(|p| p.rows() != n || p.cols() != n) {
        return Err(QError::InvalidInput {
            field: "gbloch.xc.density".into(),
            message: "needs one density matrix per k-point over the sampled basis".into(),
        });
    }
    if let Some(worst) = densities
        .iter()
        .map(CMatrix::anti_hermitian_norm)
        .find(|a| a.is_nan() || *a >= 1e-8)
    {
        return Err(QError::InvalidInput {
            field: "gbloch.xc.density".into(),
            message: format!("a density matrix is not Hermitian (by {worst:e})"),
        });
    }
    Ok(())
}

/// `(ρ, ∇ρ, Im ρ)` at one point.
fn point_density(
    sampled: &Sampled,
    view: &View<'_>,
    point: usize,
    densities: &[CMatrix],
    row: &mut [C],
) -> (f64, [f64; 3], f64) {
    let (n, width) = (sampled.nbf, sampled.width);
    let (mut rho, mut imaginary, mut gradient) = (0.0, 0.0, [0.0; 3]);
    for (k, p) in densities.iter().enumerate() {
        let phi = view.block(point, k);
        row.fill(C::ZERO);
        for mu in 0..n {
            let value = phi[mu * width];
            if value == C::ZERO {
                continue;
            }
            let elements = &p.as_slice()[mu * n..(mu + 1) * n];
            for (slot, &element) in row.iter_mut().zip(elements) {
                *slot += value * element;
            }
        }
        let mut acc = C::ZERO;
        for (nu, &t) in row.iter().enumerate() {
            acc += t * phi[nu * width].conj();
        }
        rho += acc.re;
        imaginary += acc.im;
        if width == 4 {
            for (axis, slot) in gradient.iter_mut().enumerate() {
                let mut acc = 0.0;
                for (nu, &t) in row.iter().enumerate() {
                    let d = phi[nu * 4 + 1 + axis];
                    acc += t.re * d.re + t.im * d.im;
                }
                *slot += 2.0 * acc;
            }
        }
    }
    let scale = 1.0 / sampled.nk as f64;
    (rho * scale, gradient.map(|g| g * scale), imaginary * scale)
}

/// `(ρ, ∇ρ, Im ρ)` at the points of `view`, into their slots.
fn view_density(
    ctx: &Ctx,
    sampled: &Sampled,
    view: &View<'_>,
    densities: &[CMatrix],
    slots: &mut [(f64, [f64; 3], f64)],
) -> Result<()> {
    slots
        .par_chunks_mut(POINT_CHUNK)
        .enumerate()
        .try_for_each(|(chunk, slots)| -> Result<()> {
            ctx.check_cancelled()?;
            let mut row = vec![C::ZERO; sampled.nbf];
            for (offset, slot) in slots.iter_mut().enumerate() {
                let point = view.first + chunk * POINT_CHUNK + offset;
                *slot = point_density(sampled, view, point, densities, &mut row);
            }
            Ok(())
        })
}

/// The density on the grid from the slots of [`view_density`].
fn on_grid(sampled: &Sampled, slots: &[(f64, [f64; 3], f64)]) -> OnGrid {
    let np = slots.len();
    let mut out = OnGrid {
        density: Vec::with_capacity(np),
        gradient: Vec::with_capacity(if sampled.gradients() { np } else { 0 }),
        imaginary: 0.0,
    };
    for &(rho, gradient, imaginary) in slots {
        out.density.push(rho);
        if sampled.gradients() {
            out.gradient.push(gradient);
        }
        out.imaginary = out.imaginary.max(imaginary.abs());
    }
    out
}

/// Evaluate `ρ`, and `∇ρ` when gradients were sampled, at every grid point.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for densities that are not one Hermitian
/// matrix per k-point over the sampled basis, and propagates cancellation.
pub fn density(ctx: &Ctx, sampled: &Sampled, densities: &[CMatrix]) -> Result<OnGrid> {
    check_densities(sampled, densities)?;
    let mut slots = vec![(0.0, [0.0; 3], 0.0); sampled.points()];
    sampled.batches(ctx, |view| {
        view_density(ctx, sampled, view, densities, &mut slots[view.points()])
    })?;
    Ok(on_grid(sampled, &slots))
}

/// An exchange–correlation energy with its matrices.
#[derive(Debug, Clone)]
pub struct XcValue {
    /// `E_xc` per cell, in Hartree.
    pub energy: f64,
    /// `Σ_g w_g ρ_g`: the electrons per cell the quadrature recovers.
    pub electrons: f64,
    /// `V(k)`, Hermitian, one per k-point, in Hartree.
    pub potential: Vec<CMatrix>,
    /// Largest `|Im ρ|` over the points before it was dropped.
    pub imaginary: f64,
    /// Points whose density is above the functional layer's floor.
    pub active: usize,
}

/// What the functional returned at one point, weighted.
#[derive(Debug, Clone, Copy, Default)]
struct Term {
    /// `w v_ρ`.
    scale: f64,
    /// `w (2 v_σαα + v_σαβ) ½∇ρ`.
    vector: [f64; 3],
    energy: f64,
    active: bool,
}

fn point_term(
    functional: &dyn Functional,
    weight: f64,
    rho: f64,
    gradient: [f64; 3],
) -> Result<Term> {
    if !(rho.is_finite() && gradient.iter().all(|g| g.is_finite())) {
        return Err(QError::Numeric {
            operation: "gbloch::xc".into(),
            message: "the density or its gradient is not finite at a grid point".into(),
        });
    }
    if rho < DENSITY_CUTOFF {
        return Ok(Term::default());
    }
    let half = gradient.map(|g| 0.5 * g);
    let sigma = half[0] * half[0] + half[1] * half[1] + half[2] * half[2];
    let value = functional.evaluate(&Density {
        rho_alpha: 0.5 * rho,
        rho_beta: 0.5 * rho,
        sigma_aa: sigma,
        sigma_ab: sigma,
        sigma_bb: sigma,
    });
    let finite = [
        value.e,
        value.v_rho_alpha,
        value.v_sigma_aa,
        value.v_sigma_ab,
    ]
    .iter()
    .all(|v| v.is_finite());
    if !finite {
        return Err(QError::Numeric {
            operation: "gbloch::xc".into(),
            message: format!(
                "{} returned a value that is not finite at density {rho:e}",
                functional.name()
            ),
        });
    }
    let factor = weight * (2.0 * value.v_sigma_aa + value.v_sigma_ab);
    Ok(Term {
        scale: weight * value.v_rho_alpha,
        vector: half.map(|g| factor * g),
        energy: weight * value.e,
        active: true,
    })
}

/// Add the points of `view` to `M(k)` of every k-point: `M_μν = Σ_g φ*_μ a_ν`
/// with `a_ν = ½ w v_ρ φ_ν + vector · ∇φ_ν`, in `data` as one row-major
/// `N × N` block per k-point. `terms` are the weighted point terms of the
/// view's points, in their order. Each element is advanced over the points in
/// order by the task that owns its row, so views handed over in point order
/// leave the sum of the whole grid in point order.
fn accumulate(
    ctx: &Ctx,
    sampled: &Sampled,
    view: &View<'_>,
    terms: &[Term],
    data: &mut [C],
) -> Result<()> {
    let (n, width) = (sampled.nbf, sampled.width);
    data.par_chunks_mut(n * n)
        .enumerate()
        .try_for_each(|(k, matrix)| -> Result<()> {
            matrix
                .par_chunks_mut(ROW_BLOCK * n)
                .enumerate()
                .try_for_each(|(block, rows)| -> Result<()> {
                    ctx.check_cancelled()?;
                    let first = block * ROW_BLOCK;
                    let mut a = vec![C::ZERO; n];
                    for (point, term) in view.points().zip(terms) {
                        if !term.active {
                            continue;
                        }
                        let phi = view.block(point, k);
                        let local = 0.5 * term.scale;
                        for (nu, slot) in a.iter_mut().enumerate() {
                            let mut value = phi[nu * width].scale(local);
                            if width == 4 {
                                for (axis, &v) in term.vector.iter().enumerate() {
                                    value += phi[nu * 4 + 1 + axis].scale(v);
                                }
                            }
                            *slot = value;
                        }
                        for (offset, row) in rows.chunks_mut(n).enumerate() {
                            let left = phi[(first + offset) * width].conj();
                            if left == C::ZERO {
                                continue;
                            }
                            for (slot, &right) in row.iter_mut().zip(&a) {
                                *slot += left * right;
                            }
                        }
                    }
                    Ok(())
                })
        })
}

/// `V(k)` for every k-point from the sums of [`accumulate`]: `V = M + M†`,
/// which is the whole symmetric expression.
fn assemble(data: &[C], n: usize) -> Vec<CMatrix> {
    data.chunks(n * n)
        .map(|m| {
            let mut out = CMatrix::zeros(n, n);
            for mu in 0..n {
                for nu in 0..=mu {
                    let value = m[mu * n + nu] + m[nu * n + mu].conj();
                    out.set(mu, nu, value);
                    out.set(nu, mu, value.conj());
                }
                let d = out.get(mu, mu);
                out.set(mu, mu, C::real(d.re));
            }
            out
        })
        .collect()
}

/// The exchange–correlation energy per cell and `V(k)` at the density `P(k)`.
///
/// # Errors
/// Returns [`QError::Unsupported`] for a functional [`admit`] refuses,
/// [`QError::InvalidInput`] for a gradient-corrected functional on a table
/// sampled without gradients and for densities [`density`] refuses,
/// [`QError::Numeric`] for a value that is not finite, and propagates memory
/// and cancellation.
pub fn run(
    ctx: &Ctx,
    functional: &dyn Functional,
    sampled: &Sampled,
    densities: &[CMatrix],
) -> Result<XcValue> {
    let ctx = ctx.child("gbloch/xc");
    admit(functional)?;
    if functional.needs_gradient() && !sampled.gradients() {
        return Err(QError::InvalidInput {
            field: "gbloch.xc.gradients".into(),
            message: format!(
                "{} reads the density gradient and the basis was sampled without gradients",
                functional.name()
            ),
        });
    }
    let (np, n, nk) = (sampled.points(), sampled.nbf, sampled.nk);
    let _memory = Reservation::new(&ctx, (np * 80 + 2 * 16 * nk * n * n) as u64)?;
    check_densities(sampled, densities)?;
    // A run of points at a time (the whole grid when the table is stored):
    // its densities, the functional at each, and its terms of every matrix.
    let mut slots = vec![(0.0, [0.0; 3], 0.0); np];
    let mut terms = vec![Term::default(); np];
    let mut data = vec![C::ZERO; nk * n * n];
    sampled.batches(&ctx, |view| {
        let points = view.points();
        view_density(&ctx, sampled, view, densities, &mut slots[points.clone()])?;
        let (slots, weights) = (&slots[points.clone()], &sampled.weights[points.clone()]);
        terms[points.clone()]
            .par_chunks_mut(POINT_CHUNK)
            .enumerate()
            .try_for_each(|(chunk, out)| -> Result<()> {
                ctx.check_cancelled()?;
                for (offset, slot) in out.iter_mut().enumerate() {
                    let at = chunk * POINT_CHUNK + offset;
                    let (rho, gradient, _) = slots[at];
                    *slot = point_term(functional, weights[at], rho, gradient)?;
                }
                Ok(())
            })?;
        accumulate(&ctx, sampled, view, &terms[points], &mut data)
    })?;
    let field = on_grid(sampled, &slots);
    let (mut energy, mut electrons, mut active) = (0.0, 0.0, 0_usize);
    for ((term, &weight), &rho) in terms.iter().zip(&sampled.weights).zip(&field.density) {
        electrons += weight * rho;
        if term.active {
            energy += term.energy;
            active += 1;
        }
    }
    Ok(XcValue {
        energy,
        electrons,
        potential: assemble(&data, n),
        imaginary: field.imaginary,
        active,
    })
}

/// A spin-polarised exchange–correlation energy with the matrices of both
/// channels.
#[derive(Debug, Clone)]
pub struct XcSpinValue {
    /// `E_xc` per cell, in Hartree.
    pub energy: f64,
    /// `Σ_g w_g (ρ_α + ρ_β)`: the electrons per cell the quadrature recovers.
    pub electrons: f64,
    /// `V_α(k)`, Hermitian, one per k-point, in Hartree.
    pub potential_alpha: Vec<CMatrix>,
    /// `V_β(k)`.
    pub potential_beta: Vec<CMatrix>,
    /// Largest `|Im ρ_σ|` over the points and channels before it was dropped.
    pub imaginary: f64,
    /// Points whose total density is above the functional layer's floor.
    pub active: usize,
}

/// `∇ρ_σ · ∇ρ_σ'`.
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// What the functional returned at one point of a polarised density, for
/// both channels, weighted: `w v_ρσ` and `w (2 v_σσσ ∇ρ_σ + v_σαβ ∇ρ_σ')`.
fn point_terms_polarized(
    functional: &dyn Functional,
    weight: f64,
    rho: [f64; 2],
    gradient: [[f64; 3]; 2],
) -> Result<[Term; 2]> {
    if !(rho.iter().all(|r| r.is_finite()) && gradient.iter().flatten().all(|g| g.is_finite())) {
        return Err(QError::Numeric {
            operation: "gbloch::xc".into(),
            message: "a spin density or its gradient is not finite at a grid point".into(),
        });
    }
    if rho[0] + rho[1] < DENSITY_CUTOFF {
        return Ok([Term::default(); 2]);
    }
    let [ga, gb] = gradient;
    let value = functional.evaluate(&Density {
        rho_alpha: rho[0],
        rho_beta: rho[1],
        sigma_aa: dot(ga, ga),
        sigma_ab: dot(ga, gb),
        sigma_bb: dot(gb, gb),
    });
    let finite = [
        value.e,
        value.v_rho_alpha,
        value.v_rho_beta,
        value.v_sigma_aa,
        value.v_sigma_ab,
        value.v_sigma_bb,
    ]
    .iter()
    .all(|v| v.is_finite());
    if !finite {
        return Err(QError::Numeric {
            operation: "gbloch::xc".into(),
            message: format!(
                "{} returned a value that is not finite at spin densities {:e}, {:e}",
                functional.name(),
                rho[0],
                rho[1]
            ),
        });
    }
    let vector = |own: [f64; 3], diagonal: f64, other: [f64; 3]| {
        [0, 1, 2].map(|c| weight * (2.0 * diagonal * own[c] + value.v_sigma_ab * other[c]))
    };
    Ok([
        Term {
            scale: weight * value.v_rho_alpha,
            vector: vector(ga, value.v_sigma_aa, gb),
            energy: weight * value.e,
            active: true,
        },
        Term {
            scale: weight * value.v_rho_beta,
            vector: vector(gb, value.v_sigma_bb, ga),
            energy: 0.0,
            active: true,
        },
    ])
}

/// The exchange–correlation energy per cell and `V_α(k)`, `V_β(k)` at the
/// spin densities `P_α(k)`, `P_β(k)`, each `Σ_i f_i C_i C_i†` without a
/// factor of two.
///
/// With `ρ_σ = (1/N_k) Σ_k Σ_μν P_σ,μν(k) φ_μk φ*_νk` the matrices are
/// `V_σ,μν(k) = Σ_g w_g [v_ρσ φ*_μk φ_νk + (2 v_σσσ ∇ρ_σ + v_σαβ ∇ρ_σ') ·
/// ∇(φ*_μk φ_νk)]`, so that `δE_xc = (1/N_k) Σ_k Σ_σ Re tr[V_σ(k) δP_σ(k)]`.
/// At `P_α = P_β = P/2` every point is the closed-shell point of [`run`] and
/// both matrices are its matrix.
///
/// # Errors
/// As [`run`], for either channel.
pub fn run_polarized(
    ctx: &Ctx,
    functional: &dyn Functional,
    sampled: &Sampled,
    alpha: &[CMatrix],
    beta: &[CMatrix],
) -> Result<XcSpinValue> {
    let ctx = ctx.child("gbloch/xc");
    admit(functional)?;
    if functional.needs_gradient() && !sampled.gradients() {
        return Err(QError::InvalidInput {
            field: "gbloch.xc.gradients".into(),
            message: format!(
                "{} reads the density gradient and the basis was sampled without gradients",
                functional.name()
            ),
        });
    }
    let (np, n, nk) = (sampled.points(), sampled.nbf, sampled.nk);
    let _memory = Reservation::new(&ctx, (np * 160 + 4 * 16 * nk * n * n) as u64)?;
    check_densities(sampled, alpha)?;
    check_densities(sampled, beta)?;
    let mut slots = [
        vec![(0.0, [0.0; 3], 0.0); np],
        vec![(0.0, [0.0; 3], 0.0); np],
    ];
    let mut terms = vec![[Term::default(); 2]; np];
    let mut data = [vec![C::ZERO; nk * n * n], vec![C::ZERO; nk * n * n]];
    sampled.batches(&ctx, |view| {
        let points = view.points();
        let [slots_alpha, slots_beta] = &mut slots;
        view_density(&ctx, sampled, view, alpha, &mut slots_alpha[points.clone()])?;
        view_density(&ctx, sampled, view, beta, &mut slots_beta[points.clone()])?;
        let (of_alpha, of_beta) = (&slots_alpha[points.clone()], &slots_beta[points.clone()]);
        let weights = &sampled.weights[points.clone()];
        terms[points.clone()]
            .par_chunks_mut(POINT_CHUNK)
            .enumerate()
            .try_for_each(|(chunk, out)| -> Result<()> {
                ctx.check_cancelled()?;
                for (offset, slot) in out.iter_mut().enumerate() {
                    let at = chunk * POINT_CHUNK + offset;
                    *slot = point_terms_polarized(
                        functional,
                        weights[at],
                        [of_alpha[at].0, of_beta[at].0],
                        [of_alpha[at].1, of_beta[at].1],
                    )?;
                }
                Ok(())
            })?;
        let [data_alpha, data_beta] = &mut data;
        let alpha_terms: Vec<Term> = terms[points.clone()].iter().map(|t| t[0]).collect();
        accumulate(&ctx, sampled, view, &alpha_terms, data_alpha)?;
        let beta_terms: Vec<Term> = terms[points].iter().map(|t| t[1]).collect();
        accumulate(&ctx, sampled, view, &beta_terms, data_beta)
    })?;
    let fields = [on_grid(sampled, &slots[0]), on_grid(sampled, &slots[1])];
    let (mut energy, mut electrons, mut active) = (0.0, 0.0, 0_usize);
    for (point, (pair, &weight)) in terms.iter().zip(&sampled.weights).enumerate() {
        electrons += weight * (fields[0].density[point] + fields[1].density[point]);
        if pair[0].active {
            energy += pair[0].energy;
            active += 1;
        }
    }
    Ok(XcSpinValue {
        energy,
        electrons,
        potential_alpha: assemble(&data[0], n),
        potential_beta: assemble(&data[1], n),
        imaginary: fields[0].imaginary.max(fields[1].imaginary),
        active,
    })
}

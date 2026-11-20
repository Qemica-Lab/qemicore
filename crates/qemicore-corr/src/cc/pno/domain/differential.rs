//! Differential overlap between functions on a quadrature grid, and the
//! orbital-domain criteria built on it and on Mulliken populations.
//!
//! # The quantity
//!
//! The differential overlap of two real functions is
//!
//! ```text
//! DOI(f, g) = ( ∫ f(r)² g(r)² dr )^{1/2} .
//! ```
//!
//! Unlike the overlap `∫ f g`, it cannot vanish by sign cancellation: it is
//! small only where the two functions do not occupy the same region of
//! space, which is what a correlation domain is meant to capture. As a domain
//! criterion it compares a localised occupied orbital `i` with each
//! normalised projected atomic orbital `μ̃`, `DOI(φ_i, μ̃/‖μ̃‖)`, against the
//! threshold `T_CutDO`; this is the criterion the DLPNO method of Riplinger
//! and Neese uses for its PAO domains (described with the sparse maps of
//! Riplinger, Pinski, Becker, Valeev and Neese, J. Chem. Phys. 144, 024109,
//! 2016).
//!
//! # The quadrature
//!
//! There is no closed form for a product of four contracted Gaussians in
//! general position that is cheaper than the grid, so the integral is a
//! quadrature,
//!
//! ```text
//! DOI(f, g)² ≈ Σ_g w_g f(r_g)² g(r_g)² ,
//! ```
//!
//! over any grid with non-negative weights. The intended grid is the DFT
//! grid of `qemicore_dft::grid::MolecularGrid` (Mura–Knowles radial shells
//! times a Gauss–Legendre product rule on the sphere, stitched by Becke's
//! partition), with the basis values of `qemicore_dft::basis_eval::evaluate`
//! at its points; [`QuadratureGrid`] takes those two arrays and nothing else,
//! so this crate does not build grids. Because the weights are non-negative
//! the sum is itself an inner product of `f²` and `g²`: symmetry,
//! non-negativity and the Cauchy–Schwarz bound
//! `DOI(f, g)² ≤ DOI(f, f)·DOI(g, g)` hold for the discrete quantity whatever
//! the grid, and the grid decides only how close the sum is to the integral.
//! The tests measure that against the closed form for s functions and report
//! the change from a coarse to a fine grid on water.
//!
//! The same pass integrates `f²` and `g²`. The functions the criterion uses
//! are normalised, so the largest departure of those sums from one is a
//! direct measure of the grid on exactly these functions; a grid that misses
//! a function by more than [`GRID_NORM_TOLERANCE`] (a grid built for another
//! geometry, say) is refused rather than used.
//!
//! # From differential overlaps to atom domains
//!
//! Domains here are sets of atoms: the PAO bases, the sparse maps and the
//! fitting domains are all built from atoms. An atom joins the domain of
//! orbital `i` when the largest differential overlap of `φ_i` with a PAO on
//! it is at least `T_CutDO`. A PAO whose squared norm is below
//! [`super::PAO_NORM_FLOOR`] is in no domain basis and is not consulted.
//! Selecting single PAOs rather than whole atoms is not done; it would need
//! domain bases over arbitrary function sets.
//!
//! # Determinism
//!
//! Points are processed in fixed chunks of [`POINT_CHUNK`], one task per
//! chunk; each chunk's partial sums are collected in order and folded
//! serially, so the result does not depend on the number of threads.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::basis::BasisValues;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::workspace::Reservation;
use rayon::prelude::*;

use super::super::super::system;
use super::PAO_NORM_FLOOR;
use super::integrals::Integrals;
use super::linear::{Flops, product, product_tn};

/// Points per task. A scheduling and memory knob only: chunk boundaries are
/// fixed, so the fold order is too.
pub const POINT_CHUNK: usize = 1024;

/// Largest departure from one of the quadrature norm of a normalised
/// localised orbital or PAO that the differential-overlap criterion
/// accepts. The DFT grids integrate an atom-centred Gaussian on water to
/// `2e-8` at their default settings and far better than this at the
/// coarsest; a departure of a hundredth means the grid does not cover the
/// functions, not that it is coarse.
pub const GRID_NORM_TOLERANCE: f64 = 1e-2;

/// Basis-function values on a quadrature grid, with its weights.
///
/// Build it from the DFT layer:
/// `let grid = qemicore_dft::grid::MolecularGrid::build(ctx, mol, settings)?;`
/// `let values = qemicore_dft::basis_eval::evaluate(ctx, basis, &grid.points, false)?;`
/// `QuadratureGrid { weights: &grid.weights, values: &values }`.
#[derive(Debug, Clone, Copy)]
pub struct QuadratureGrid<'a> {
    /// One weight per point; finite and not negative.
    pub weights: &'a [f64],
    /// `χ_μ(r_g)` at the same points, `[g·nbf + μ]`; finite.
    pub values: &'a BasisValues,
}

impl QuadratureGrid<'_> {
    /// Points on the grid.
    #[must_use]
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    /// Whether the grid has no points.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

/// Refuse a grid that does not match `nbf` basis functions or carries a
/// weight or value that is negative or not finite.
fn check_grid(grid: &QuadratureGrid<'_>, nbf: usize) -> Result<()> {
    let values = grid.values;
    if grid.weights.is_empty()
        || values.points != grid.weights.len()
        || values.nbf != nbf
        || values.points.checked_mul(nbf) != Some(values.values.len())
    {
        return Err(invalid(
            "corr.pno.domain.grid",
            format!(
                "{} weights and basis values for {} points of {} functions (stored {}); a \
                 non-empty grid over the {nbf} basis functions of the calculation is needed",
                grid.weights.len(),
                values.points,
                values.nbf,
                values.values.len()
            ),
        ));
    }
    if grid.weights.iter().any(|w| !(w.is_finite() && *w >= 0.0)) {
        return Err(invalid(
            "corr.pno.domain.grid",
            "a quadrature weight is negative or not finite; the differential overlap needs a \
             non-negative rule"
                .into(),
        ));
    }
    if values.values.iter().any(|x| !x.is_finite()) {
        return Err(invalid(
            "corr.pno.domain.grid",
            "a basis-function value on the grid is not finite".into(),
        ));
    }
    Ok(())
}

/// What one pass over the grid produced.
struct Sums {
    /// `Σ_g w_g f_p² h_q²`, `m × n`.
    cross: Vec<f64>,
    /// `Σ_g w_g f_p²`.
    left_norms: Vec<f64>,
    /// `Σ_g w_g h_q²`.
    right_norms: Vec<f64>,
}

/// Doubles one pass holds besides the caller's arrays: the packed
/// coefficients, every chunk's partial sums until the fold, and one chunk's
/// values and their weighted squares (`POINT_CHUNK·2(m + n)`). Further tasks
/// running at once hold their own chunk arrays, which are not counted, so
/// that admission does not depend on the thread count.
fn pass_elements(points: usize, nbf: usize, m: usize, n: usize) -> Option<u128> {
    let chunks = points.div_ceil(POINT_CHUNK) as u128;
    let (nbf, m, n) = (nbf as u128, m as u128, n as u128);
    let partial = m.checked_mul(n)?.checked_add(m)?.checked_add(n)?;
    nbf.checked_mul(m.checked_add(n)?)?
        .checked_add(chunks.checked_mul(partial)?)?
        .checked_add((POINT_CHUNK as u128).checked_mul(m.checked_add(n)?.checked_mul(2)?)?)
}

/// One pass: the weighted sums of squares and of products of squares of the
/// functions with coefficients `left` (`nbf × m`, `[μ][p]`) and `right`
/// (`nbf × n`, `[μ][q]`).
fn sums(
    ctx: &Ctx,
    grid: &QuadratureGrid<'_>,
    left: &[f64],
    right: &[f64],
    (m, n): (usize, usize),
    flops: &mut Flops,
) -> Result<Sums> {
    let nbf = grid.values.nbf;
    let points = grid.len();
    let bytes = pass_elements(points, nbf, m, n)
        .and_then(system::mebibytes)
        .ok_or_else(|| {
            invalid(
                "corr.pno.domain.grid",
                "workspace byte count overflow".into(),
            )
        })?;
    let _held = Reservation::new(ctx, bytes)?;
    let starts: Vec<usize> = (0..points).step_by(POINT_CHUNK).collect();
    let partials: Vec<(Sums, Flops)> = starts
        .par_iter()
        .map(|&start| -> Result<(Sums, Flops)> {
            ctx.check_cancelled()?;
            let end = (start + POINT_CHUNK).min(points);
            let len = end - start;
            let chi = &grid.values.values[start * nbf..end * nbf];
            let mut work = Flops::default();
            let mut f = product(chi, left, (len, nbf, m), &mut work);
            let mut h = product(chi, right, (len, nbf, n), &mut work);
            let mut left_norms = vec![0.0; m];
            let mut right_norms = vec![0.0; n];
            for g in 0..len {
                let w = grid.weights[start + g];
                for (p, norm) in left_norms.iter_mut().enumerate() {
                    let x = f[g * m + p];
                    let wx = w * x * x;
                    *norm += wx;
                    f[g * m + p] = wx;
                }
                for (q, norm) in right_norms.iter_mut().enumerate() {
                    let y = h[g * n + q];
                    let yy = y * y;
                    *norm += w * yy;
                    h[g * n + q] = yy;
                }
            }
            work.add(len * (m + n));
            let cross = product_tn(&f, &h, (m, len, n), &mut work);
            Ok((
                Sums {
                    cross,
                    left_norms,
                    right_norms,
                },
                work,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut total = Sums {
        cross: vec![0.0; m * n],
        left_norms: vec![0.0; m],
        right_norms: vec![0.0; n],
    };
    for (part, work) in partials {
        for (acc, x) in total.cross.iter_mut().zip(&part.cross) {
            *acc += x;
        }
        for (acc, x) in total.left_norms.iter_mut().zip(&part.left_norms) {
            *acc += x;
        }
        for (acc, x) in total.right_norms.iter_mut().zip(&part.right_norms) {
            *acc += x;
        }
        flops.merge(work);
    }
    Ok(total)
}

/// The differential overlaps `DOI(f_p, h_q)` of the functions whose
/// coefficients over the basis are the columns of `left` (`nbf × m`) and
/// `right` (`nbf × n`), as an `m × n` matrix, by quadrature on `grid`. The
/// functions are taken as given, not normalised.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for coefficients or a grid that do not
/// match the basis, a negative or non-finite weight, or a non-finite value
/// or coefficient; [`QError::MemoryExceeded`] when the pass does not fit the
/// budget; and [`QError::Cancelled`] on cancellation.
pub fn differential_overlap(
    ctx: &Ctx,
    grid: &QuadratureGrid<'_>,
    left: &Matrix<f64>,
    right: &Matrix<f64>,
) -> Result<Matrix<f64>> {
    ctx.check_cancelled()?;
    let nbf = left.rows();
    if right.rows() != nbf || !left.all_finite() || !right.all_finite() {
        return Err(invalid(
            "corr.pno.domain.coefficients",
            format!(
                "coefficients of {} and {} rows, or not finite; both over the same basis are \
                 needed",
                left.rows(),
                right.rows()
            ),
        ));
    }
    check_grid(grid, nbf)?;
    let (m, n) = (left.cols(), right.cols());
    let pack = |c: &Matrix<f64>, k: usize| {
        let mut out = vec![0.0; nbf * k];
        for mu in 0..nbf {
            for p in 0..k {
                out[mu * k + p] = c.get(mu, p);
            }
        }
        out
    };
    let mut flops = Flops::default();
    let total = sums(
        ctx,
        grid,
        &pack(left, m),
        &pack(right, n),
        (m, n),
        &mut flops,
    )?;
    let mut out = Matrix::zeros(m, n);
    for p in 0..m {
        for q in 0..n {
            out.set(p, q, total.cross[p * n + q].max(0.0).sqrt());
        }
    }
    Ok(out)
}

/// How the atoms of each localised orbital's domain are chosen.
#[derive(Debug, Clone, Copy)]
pub enum DomainCriterion<'a> {
    /// The Mulliken population of the orbital on the atom against
    /// [`super::DomainSettings::cut_mulliken`]: the criterion of
    /// [`super::run`] and [`super::run_local_fit`].
    Mulliken,
    /// The largest differential overlap of the orbital with a normalised PAO
    /// on the atom against `cut` (`T_CutDO`), by quadrature on `grid`. Under
    /// this criterion `cut_mulliken` is not read.
    DifferentialOverlap {
        /// The grid and the basis values on it.
        grid: QuadratureGrid<'a>,
        /// `T_CutDO`: finite and not negative; zero puts every atom in every
        /// domain.
        cut: f64,
    },
}

/// Which criterion a [`DomainCriterionReport`] describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DomainCriterionKind {
    /// Mulliken populations (`T_CutMKN`).
    Mulliken,
    /// Differential overlaps with PAOs (`T_CutDO`).
    DifferentialOverlap,
}

/// What the domain criterion did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DomainCriterionReport {
    /// The criterion.
    pub kind: DomainCriterionKind,
    /// Its threshold as used: `T_CutMKN` or `T_CutDO`.
    pub cut: f64,
    /// The smallest score of an atom admitted to a domain (an absolute
    /// population, or the largest differential overlap with a PAO on the
    /// atom); infinite when no orbital is correlated.
    pub smallest_included: f64,
    /// The largest score of an atom left out of a domain; zero when every
    /// domain is complete. With `smallest_included` it shows how far the
    /// threshold sits from the nearest decision.
    pub largest_excluded: f64,
    /// Points of the grid; zero for Mulliken populations.
    pub grid_points: usize,
    /// The largest departure from one of the quadrature norm of a localised
    /// orbital or a normalised PAO; zero for Mulliken populations.
    pub norm_deviation: f64,
}

/// The orbital domains, the probe domains and the report.
pub(super) struct Selection {
    pub(super) domains: Vec<Vec<usize>>,
    pub(super) probes: Vec<Vec<usize>>,
    pub(super) report: DomainCriterionReport,
}

/// Mulliken populations `|q_iA|`, `o × atoms`.
fn mulliken_scores(
    atom_of_function: &[usize],
    coefficients: &Matrix<f64>,
    overlap: &Matrix<f64>,
    columns: std::ops::Range<usize>,
    atoms: usize,
) -> Vec<Vec<f64>> {
    let nbf = coefficients.rows();
    let mut scores = Vec::with_capacity(columns.len());
    for column in columns {
        let c = coefficients.column(column);
        let mut charge = vec![0.0; atoms];
        for mu in 0..nbf {
            let mut sc = 0.0;
            for (nu, x) in c.iter().enumerate() {
                sc += overlap.get(mu, nu) * x;
            }
            charge[atom_of_function[mu]] += c[mu] * sc;
        }
        scores.push(charge.iter().map(|q| q.abs()).collect());
    }
    scores
}

/// Largest normalised-PAO differential overlap per atom, `o × atoms`, and
/// the largest quadrature-norm departure.
fn overlap_scores(
    ctx: &Ctx,
    grid: &QuadratureGrid<'_>,
    ints: &Integrals,
    atom_of_function: &[usize],
    coefficients: &Matrix<f64>,
    columns: std::ops::Range<usize>,
    atoms: usize,
    flops: &mut Flops,
) -> Result<(Vec<Vec<f64>>, f64)> {
    let nbf = ints.paos;
    check_grid(grid, nbf)?;
    let o = columns.len();
    let mut left = vec![0.0; nbf * o];
    for (p, column) in columns.enumerate() {
        for (mu, x) in coefficients.column(column).iter().enumerate() {
            left[mu * o + p] = *x;
        }
    }
    let total = sums(ctx, grid, &left, &ints.ptilde, (o, nbf), flops)?;
    let admitted: Vec<bool> = (0..nbf)
        .map(|mu| ints.metric[mu * nbf + mu] >= PAO_NORM_FLOOR)
        .collect();
    let mut deviation = 0.0_f64;
    for norm in &total.left_norms {
        deviation = deviation.max((norm - 1.0).abs());
    }
    for mu in (0..nbf).filter(|&mu| admitted[mu]) {
        deviation = deviation.max((total.right_norms[mu] / ints.metric[mu * nbf + mu] - 1.0).abs());
    }
    if deviation.is_nan() || deviation > GRID_NORM_TOLERANCE {
        return Err(invalid(
            "corr.pno.domain.grid",
            format!(
                "the grid integrates the square of a normalised localised orbital or PAO to \
                 {deviation:.3e} away from one, above {GRID_NORM_TOLERANCE:e}: it does not cover \
                 these functions (built for another geometry or basis?)"
            ),
        ));
    }
    let mut scores = vec![vec![0.0_f64; atoms]; o];
    for (p, row) in scores.iter_mut().enumerate() {
        for mu in (0..nbf).filter(|&mu| admitted[mu]) {
            let doi = (total.cross[p * nbf + mu].max(0.0) / ints.metric[mu * nbf + mu]).sqrt();
            let slot = &mut row[atom_of_function[mu]];
            *slot = (*slot).max(doi);
        }
    }
    Ok((scores, deviation))
}

/// The atoms whose score is at least `cut`, per orbital; zero takes every
/// atom.
fn threshold(
    scores: &[Vec<f64>],
    cut: f64,
    first_column: usize,
    field: &str,
    name: &str,
) -> Result<Vec<Vec<usize>>> {
    let mut domains = Vec::with_capacity(scores.len());
    for (i, row) in scores.iter().enumerate() {
        let domain: Vec<usize> = (0..row.len())
            .filter(|&a| cut == 0.0 || row[a] >= cut)
            .collect();
        if domain.is_empty() {
            let largest = row.iter().fold(0.0_f64, |m, s| m.max(*s));
            return Err(invalid(
                field,
                format!(
                    "{name} = {cut:e} leaves localised orbital {} on no atom; its largest {} is \
                     {largest:.3e}",
                    first_column + i,
                    if name == "T_CutMKN" {
                        "Mulliken population"
                    } else {
                        "differential overlap with a PAO"
                    }
                ),
            ));
        }
        domains.push(domain);
    }
    Ok(domains)
}

/// The orbital and probe domains under `criterion`, and its report.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a threshold out of range, a grid
/// that does not match the basis or cover the functions, or a threshold that
/// leaves an orbital on no atom; propagates memory refusal and cancellation.
#[allow(
    clippy::too_many_arguments,
    reason = "the inputs of both criteria, passed through once"
)]
pub(super) fn select(
    ctx: &Ctx,
    criterion: &DomainCriterion<'_>,
    cut_mulliken: f64,
    probe_factor: f64,
    ints: &Integrals,
    atom_of_function: &[usize],
    coefficients: &Matrix<f64>,
    overlap: &Matrix<f64>,
    columns: std::ops::Range<usize>,
    flops: &mut Flops,
) -> Result<Selection> {
    let atoms = atom_of_function.iter().max().map_or(0, |a| a + 1);
    let first = columns.start;
    let (scores, kind, cut, field, name, grid_points, norm_deviation) = match criterion {
        DomainCriterion::Mulliken => (
            mulliken_scores(atom_of_function, coefficients, overlap, columns, atoms),
            DomainCriterionKind::Mulliken,
            cut_mulliken,
            "corr.pno.domain.cut_mulliken",
            "T_CutMKN",
            0,
            0.0,
        ),
        DomainCriterion::DifferentialOverlap { grid, cut } => {
            check_cut(*cut)?;
            let (scores, deviation) = overlap_scores(
                ctx,
                grid,
                ints,
                atom_of_function,
                coefficients,
                columns,
                atoms,
                flops,
            )?;
            (
                scores,
                DomainCriterionKind::DifferentialOverlap,
                *cut,
                "corr.pno.domain.cut_differential_overlap",
                "T_CutDO",
                grid.len(),
                deviation,
            )
        }
    };
    let domains = threshold(&scores, cut, first, field, name)?;
    let probes = threshold(&scores, cut * probe_factor, first, field, name)?;
    let mut smallest_included = f64::INFINITY;
    let mut largest_excluded = 0.0_f64;
    for (row, domain) in scores.iter().zip(&domains) {
        for (a, s) in row.iter().enumerate() {
            if domain.binary_search(&a).is_ok() {
                smallest_included = smallest_included.min(*s);
            } else {
                largest_excluded = largest_excluded.max(*s);
            }
        }
    }
    Ok(Selection {
        domains,
        probes,
        report: DomainCriterionReport {
            kind,
            cut,
            smallest_included,
            largest_excluded,
            grid_points,
            norm_deviation,
        },
    })
}

/// Refuse a `T_CutDO` that is negative or not finite.
pub(super) fn check_cut(cut: f64) -> Result<()> {
    if cut.is_finite() && cut >= 0.0 {
        Ok(())
    } else {
        Err(invalid(
            "corr.pno.domain.cut_differential_overlap",
            format!("T_CutDO is finite and not negative; got {cut:e}"),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_admission_counts_the_partials_and_one_chunk() {
        // 2500 points: three chunks of m·n + m + n partial sums each.
        let elements = pass_elements(2500, 10, 2, 3).expect("count");
        assert_eq!(elements, 10 * 5 + 3 * (6 + 5) + 1024 * 10);
        assert!(pass_elements(usize::MAX, usize::MAX, usize::MAX, 2).is_none());
    }

    #[test]
    fn thresholds_take_every_atom_at_zero_and_refuse_an_empty_domain() {
        let scores = vec![vec![0.5, 1e-4, 0.0], vec![1e-3, 0.2, 0.0]];
        assert_eq!(
            threshold(&scores, 0.0, 1, "f", "T_CutDO").expect("zero"),
            vec![vec![0, 1, 2], vec![0, 1, 2]]
        );
        assert_eq!(
            threshold(&scores, 1e-3, 1, "f", "T_CutDO").expect("cut"),
            vec![vec![0], vec![0, 1]]
        );
        let error = threshold(&scores, 0.6, 1, "f", "T_CutDO").expect_err("empty");
        assert!(matches!(error, QError::InvalidInput { ref field, .. } if field == "f"));
        assert!(check_cut(-1e-3).is_err() && check_cut(f64::NAN).is_err());
        assert!(check_cut(0.0).is_ok());
    }
}

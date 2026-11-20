//! Dispersion along a path, and sound velocities.
//!
//! # The path
//!
//! The caller names the vertices, in reduced coordinates of the primitive
//! reciprocal lattice, and how many intervals each segment is cut into. No
//! path is derived from the lattice: which points are "high-symmetry" depends
//! on the space group, which this crate does not detect.
//!
//! At each point the frequencies are ascending. Branches are **not**
//! connected through crossings — the `ν`-th number at one point and at the
//! next belong to the same branch only where no crossing lies between them.
//!
//! # Sound velocities
//!
//! The acoustic branches leave Γ linearly, `ω = v|q|`, and `v` is taken from
//! that slope at two small wave vectors along the requested direction,
//! `|q| = h` and `2h` with `h` the fraction [`SOUND_FRACTION`] of the shortest
//! primitive reciprocal lattice vector. Since `ω/|q| = v + c|q|² + …`, the two
//! slopes are combined as `(4 s(h) − s(2h))/3`, and their difference is
//! returned as the measure of the curvature removed. Small wave vectors are
//! never commensurate with a supercell, so a sound velocity is always an
//! interpolated quantity: it is as good as the force constants are complete,
//! which [`super::force_constants::Truncation`] speaks to.

use qemicore_common::ctx::Ctx;
use qemicore_common::units::{ELECTRON_MASSES_PER_U, FS_PER_ATOMIC_TIME, METRES_PER_BOHR};
use qemicore_common::{QError, Result};
use qemicore_tensor::complex::Complex;

use super::dynamical::{self, Modes};
use super::force_constants::ForceConstants;
use super::lattice::{cartesian_wave_vector, dot, inverse, length};

/// Largest number of points on a path.
pub const MAX_PATH_POINTS: usize = 100_000;
/// The smaller of the two wave vectors a sound velocity is taken at, as a
/// fraction of the shortest primitive reciprocal lattice vector.
pub const SOUND_FRACTION: f64 = 0.01;
/// Fraction of a mode's eigenvector that must be a uniform translation of the
/// cell for it to count as acoustic at the small wave vector.
pub const ACOUSTIC_OVERLAP: f64 = 0.5;
/// Metres per second in one atomic unit of velocity (Bohr per atomic time).
pub const METRES_PER_SECOND_PER_ATOMIC_VELOCITY: f64 =
    METRES_PER_BOHR / (FS_PER_ATOMIC_TIME * 1e-15);

/// A named wave vector.
#[derive(Debug, Clone, PartialEq)]
pub struct Vertex {
    /// Label, e.g. `Γ`.
    pub label: String,
    /// Reduced coordinates of the primitive reciprocal lattice.
    pub q: [f64; 3],
}

/// A piecewise-linear path through reciprocal space.
#[derive(Debug, Clone, PartialEq)]
pub struct Path {
    /// The vertices, at least two; consecutive ones are joined.
    pub vertices: Vec<Vertex>,
    /// Intervals each segment is divided into, at least one.
    pub intervals: usize,
}

/// Frequencies along a path.
#[derive(Debug, Clone, PartialEq)]
pub struct Dispersion {
    /// Wave vectors, reduced coordinates; the vertices are among them.
    pub points: Vec<[f64; 3]>,
    /// Distance along the path to each point, Bohr⁻¹.
    pub distance: Vec<f64>,
    /// Index into `points` of each vertex, with its label.
    pub vertices: Vec<(usize, String)>,
    /// `[point][mode]`: `ħω` in Hartree, ascending at each point, imaginary
    /// frequencies negative.
    pub frequencies: Vec<Vec<f64>>,
    /// Whether each point is commensurate with the supercell, so that its
    /// frequencies are exact and not interpolated.
    pub exact: Vec<bool>,
    /// What these frequencies do not contain.
    pub omitted: Vec<String>,
}

/// The sound velocities along one direction.
#[derive(Debug, Clone, PartialEq)]
pub struct SoundVelocities {
    /// Unit Cartesian direction of propagation.
    pub direction: [f64; 3],
    /// The three velocities, ascending, in atomic units (Bohr per atomic unit
    /// of time).
    pub velocities: [f64; 3],
    /// `|ê · n̂|²` of each: one for a longitudinal wave, zero for a transverse
    /// one, between for the quasi-modes of a general direction.
    pub longitudinal: [f64; 3],
    /// `|s(h) − s(2h)|` of each, the difference of the two slopes the
    /// velocity was extrapolated from, in the units of the velocities.
    pub slope_change: [f64; 3],
    /// The smaller wave-vector length used, Bohr⁻¹.
    pub wave_vector: f64,
    /// What these velocities do not contain.
    pub omitted: Vec<String>,
}

impl SoundVelocities {
    /// The velocities in metres per second.
    #[must_use]
    pub fn metres_per_second(&self) -> [f64; 3] {
        self.velocities
            .map(|v| v * METRES_PER_SECOND_PER_ATOMIC_VELOCITY)
    }
}

/// Frequencies at every point of a path.
///
/// # Errors
/// [`QError::InvalidInput`] for fewer than two vertices, no intervals, a
/// non-finite vertex or more than [`MAX_PATH_POINTS`] points;
/// [`QError::Cancelled`]; and whatever [`dynamical::solve`] returns.
pub fn along(ctx: &Ctx, force_constants: &ForceConstants, path: &Path) -> Result<Dispersion> {
    ctx.check_cancelled()?;
    let invalid = |message: String| QError::InvalidInput {
        field: "phonons.path".into(),
        message,
    };
    if path.vertices.len() < 2 || path.intervals == 0 {
        return Err(invalid(
            "expected at least two vertices and one interval per segment".into(),
        ));
    }
    if !path.vertices.iter().flat_map(|v| v.q).all(f64::is_finite) {
        return Err(invalid("non-finite vertex".into()));
    }
    let count = (path.vertices.len() - 1)
        .checked_mul(path.intervals)
        .and_then(|n| n.checked_add(1))
        .filter(|n| *n <= MAX_PATH_POINTS)
        .ok_or_else(|| invalid(format!("more than {MAX_PATH_POINTS} points")))?;
    let to_fractional = inverse(&force_constants.supercell.primitive_lattice)
        .ok_or_else(|| invalid("singular primitive lattice".into()))?;
    let stage = ctx.stage("phonon_dispersion");
    let ctx = &*stage;

    let mut out = Dispersion {
        points: Vec::with_capacity(count),
        distance: Vec::with_capacity(count),
        vertices: vec![(0, path.vertices[0].label.clone())],
        frequencies: Vec::with_capacity(count),
        exact: Vec::with_capacity(count),
        omitted: super::omitted(),
    };
    let mut travelled = 0.0;
    let mut previous = path.vertices[0].q;
    let mut visit = |q: [f64; 3], out: &mut Dispersion| -> Result<()> {
        ctx.check_cancelled()?;
        let step = [0, 1, 2].map(|i| q[i] - previous[i]);
        travelled += length(cartesian_wave_vector(step, &to_fractional));
        previous = q;
        let solved = dynamical::solve(ctx, force_constants, q)?;
        out.points.push(q);
        out.distance.push(travelled);
        out.frequencies.push(solved.frequencies);
        out.exact.push(solved.exact);
        Ok(())
    };
    visit(path.vertices[0].q, &mut out)?;
    for segment in path.vertices.windows(2) {
        let (from, to) = (segment[0].q, segment[1].q);
        for step in 1..=path.intervals {
            // The last point of a segment is the vertex itself, bit for bit.
            let q = if step == path.intervals {
                to
            } else {
                let t = step as f64 / path.intervals as f64;
                [0, 1, 2].map(|i| from[i] + t * (to[i] - from[i]))
            };
            visit(q, &mut out)?;
        }
        out.vertices
            .push((out.points.len() - 1, segment[1].label.clone()));
    }
    Ok(out)
}

/// The three sound velocities for waves travelling along a Cartesian
/// direction, which need not be normalised.
///
/// # Errors
/// [`QError::InvalidInput`] for a direction that is zero or not finite;
/// [`QError::Unsupported`] when one of the three lowest modes at the small
/// wave vector is imaginary — the crystal is elastically unstable along this
/// direction and has no sound velocity there — or is not a uniform
/// translation of the cell to [`ACOUSTIC_OVERLAP`], as when an optical mode
/// is softer than the acoustic ones at that wave vector; and whatever
/// [`dynamical::solve`] returns.
pub fn sound(
    ctx: &Ctx,
    force_constants: &ForceConstants,
    direction: [f64; 3],
) -> Result<SoundVelocities> {
    ctx.check_cancelled()?;
    let norm = length(direction);
    if !(norm.is_finite() && norm > 0.0) {
        return Err(QError::InvalidInput {
            field: "phonons.sound_direction".into(),
            message: "expected a finite non-zero Cartesian direction".into(),
        });
    }
    let direction = direction.map(|x| x / norm);
    let lattice = &force_constants.supercell.primitive_lattice;
    let to_fractional = inverse(lattice).ok_or_else(|| QError::InvalidInput {
        field: "phonons.sound_direction".into(),
        message: "singular primitive lattice".into(),
    })?;
    let shortest = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        .map(|b| length(cartesian_wave_vector(b, &to_fractional)))
        .into_iter()
        .fold(f64::INFINITY, f64::min);
    let wave_vector = SOUND_FRACTION * shortest;
    // `q_i = (q · a_i) / 2π` are the reduced coordinates of a Cartesian `q`.
    let reduced = |magnitude: f64| {
        [0, 1, 2].map(|i| magnitude * dot(direction, lattice[i]) / std::f64::consts::TAU)
    };
    let near = dynamical::solve(ctx, force_constants, reduced(wave_vector))?;
    let far = dynamical::solve(ctx, force_constants, reduced(2.0 * wave_vector))?;

    let mut velocities = [0.0; 3];
    let mut longitudinal = [0.0; 3];
    let mut slope_change = [0.0; 3];
    for branch in 0..3 {
        if near.frequencies[branch] < 0.0 || far.frequencies[branch] < 0.0 {
            return Err(QError::Unsupported {
                what: "a sound velocity along a direction where an acoustic branch is imaginary \
                       at small wave vector: the crystal is elastically unstable there"
                    .into(),
                hint: None,
            });
        }
        let (translation, character) =
            acoustic_character(force_constants, &near, branch, direction);
        if translation < ACOUSTIC_OVERLAP {
            return Err(QError::Unsupported {
                what: format!(
                    "a sound velocity when one of the three lowest modes near the zone centre is \
                     not acoustic: only {translation:.3} of mode {branch} is a uniform \
                     translation of the cell"
                ),
                hint: None,
            });
        }
        let slope_near = near.frequencies[branch] / wave_vector;
        let slope_far = far.frequencies[branch] / (2.0 * wave_vector);
        velocities[branch] = (4.0 * slope_near - slope_far) / 3.0;
        slope_change[branch] = (slope_near - slope_far).abs();
        longitudinal[branch] = character;
    }
    Ok(SoundVelocities {
        direction,
        velocities,
        longitudinal,
        slope_change,
        wave_vector,
        omitted: super::omitted(),
    })
}

/// How much of a mode is a uniform translation of the cell, and how much of
/// that translation lies along `direction`.
///
/// In mass-weighted coordinates the translation along `β` is the unit vector
/// with components `√(m_κ/M) δ_αβ`; the overlaps with the three of them are
/// the Cartesian amplitude of the cell's centre of mass.
fn acoustic_character(
    force_constants: &ForceConstants,
    modes: &Modes,
    mode: usize,
    direction: [f64; 3],
) -> (f64, f64) {
    let masses: Vec<f64> = force_constants
        .masses
        .iter()
        .map(|m| m * ELECTRON_MASSES_PER_U)
        .collect();
    let total: f64 = masses.iter().sum();
    let mut amplitude = [Complex::ZERO; 3];
    for (atom, mass) in masses.iter().enumerate() {
        let weight = (mass / total).sqrt();
        for (axis, component) in amplitude.iter_mut().enumerate() {
            let entry = modes.eigenvectors.get(3 * atom + axis, mode);
            component.re += weight * entry.re;
            component.im += weight * entry.im;
        }
    }
    let translation: f64 = amplitude.iter().map(|c| c.re * c.re + c.im * c.im).sum();
    let along_re = dot(amplitude.map(|c| c.re), direction);
    let along_im = dot(amplitude.map(|c| c.im), direction);
    let character = if translation > 0.0 {
        (along_re * along_re + along_im * along_im) / translation
    } else {
        0.0
    };
    (translation, character)
}

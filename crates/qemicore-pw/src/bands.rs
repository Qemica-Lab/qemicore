//! Non-self-consistent bands at arbitrary k points, k paths through the
//! special points of the common Bravais lattices, and band gaps.
//!
//! The local potential of a converged ground state is held fixed — and, for a
//! functional of the kinetic-energy density, the field `v_τ` of its
//! non-multiplicative term ([`crate::kinetic`]) — and the
//! Hamiltonian is diagonalised at each requested k point with the same cutoff,
//! grid and eigensolver as the self-consistent run. Every requested band must
//! meet the eigensolver tolerance; a k point that does not is an error, not a
//! band structure with soft spots.
//!
//! # Trial bands
//!
//! The eigensolver at a requested point starts from the self-consistent bands
//! of the nearest mesh point, carried onto the point's plane waves by integer
//! vector — the periodic parts `u_nq` of neighbouring points span nearly the
//! same space — with a tenth of the seeded trial band of
//! [`davidson::start_vectors`] added to each ([`TRIAL_NOISE`]), and that
//! seeded band alone for every band requested beyond those the ground state
//! holds. The seeded part is what keeps the start generic: bands at a point
//! of high symmetry can have no component along a state of another
//! representation at the requested point, and a search space with no
//! component along an eigenvector never finds it. The start shapes the path
//! to the solution only; every band returned meets the eigensolver tolerance
//! on its own residual.
//!
//! # Hybrids
//!
//! The bands of a hybrid ground state need its exchange operator at k points
//! where it was never applied. The operator is that of the occupied states
//! of the self-consistent mesh at the requested `k` ([`crate::exchange`],
//! "Off the mesh"). At each k point and spin the bands of the semilocal part
//! are found first; then, until every residual of the true Hamiltonian
//! `H_sl + α V_x` meets the eigensolver tolerance, the full operator is
//! applied to the current bands, they are rotated to the Ritz vectors of the
//! true Hamiltonian in their span, the operator is compressed on them (ACE,
//! exact on those bands) and the eigensolver runs again from them. What is
//! returned — eigenvalues, residuals and convergence — is always measured
//! with the full operator, never its compression. At a point of the mesh
//! this reproduces the self-consistent eigenvalues; the cost is a few full
//! applications per k point ([`MAX_EXCHANGE_CYCLES`]).
//!
//! # Spinor bands
//!
//! [`run_noncollinear`] holds the potential and field of a converged
//! non-collinear ground state fixed ([`crate::noncollinear`]), with the
//! spin–orbit part of its projectors when it has one, and returns one
//! channel of spinor levels per k point, each holding one electron.
//!
//! # Special points
//!
//! [`special_points`] returns reciprocal fractional coordinates for four
//! lattices — simple cubic, face-centred cubic, body-centred cubic and
//! hexagonal — in the primitive-vector conventions of Setyawan and Curtarolo,
//! and it refuses a lattice whose vectors are not exactly those conventions
//! (to `1e-8` relative), because the coordinates mean nothing in any other
//! setting. [`standard_path`] is their recommended path. Every other lattice
//! takes caller-supplied k points.
//!
//! # Gaps
//!
//! [`gap`] reports the valence maximum, conduction minimum, indirect gap and
//! smallest direct gap **over the k points it is given**; an extremum between
//! sampled points is not found.

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_pbc::Lattice;
use qemicore_tensor::{complex::Complex, dense::Matrix, hermitian};
use rayon::prelude::*;

use crate::{
    basis::{Cell, dot, invalid, unsupported},
    davidson, exchange,
    forces::require_converged,
    hamiltonian::{self, KBlock},
    scf::Ground,
};

/// Bands along a list of k points.
#[derive(Debug, Clone, PartialEq)]
pub struct Bands {
    /// The k points as supplied, in reciprocal fractional coordinates.
    pub kpoints: Vec<[f64; 3]>,
    /// Cumulative Cartesian path length in inverse Bohr, starting at zero.
    pub distance: Vec<f64>,
    /// Eigenvalues in Hartree, `[k][spin][band]`, ascending in band.
    pub eigenvalues: Vec<Vec<Vec<f64>>>,
    /// Largest eigenpair residual norm over all k points, spins and bands.
    pub largest_residual: f64,
}

/// Lattices with tabulated special points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bravais {
    /// Simple cubic: `a (1,0,0)`, `a (0,1,0)`, `a (0,0,1)`.
    Cubic,
    /// Face-centred cubic: `(0,a/2,a/2)`, `(a/2,0,a/2)`, `(a/2,a/2,0)`.
    FaceCentredCubic,
    /// Body-centred cubic: `(−a/2,a/2,a/2)`, `(a/2,−a/2,a/2)`, `(a/2,a/2,−a/2)`.
    BodyCentredCubic,
    /// Hexagonal: `(a/2,−a√3/2,0)`, `(a/2,a√3/2,0)`, `(0,0,c)`.
    Hexagonal,
}

fn conventional(bravais: Bravais, lattice: &Lattice) -> [[f64; 3]; 3] {
    let v = lattice.vectors_bohr();
    match bravais {
        Bravais::Cubic => {
            let a = v[0][0];
            [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]
        }
        Bravais::FaceCentredCubic => {
            let h = v[0][1];
            [[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]
        }
        Bravais::BodyCentredCubic => {
            let h = v[0][1];
            [[-h, h, h], [h, -h, h], [h, h, -h]]
        }
        Bravais::Hexagonal => {
            let half = v[0][0];
            let r = half * 3.0_f64.sqrt();
            [[half, -r, 0.0], [half, r, 0.0], [0.0, 0.0, v[2][2]]]
        }
    }
}

/// Labelled special points of `bravais` for `lattice`, in reciprocal
/// fractional coordinates.
///
/// # Errors
/// Refuses a lattice whose vectors are not the stated primitive vectors of
/// that Bravais lattice.
pub fn special_points(
    lattice: &Lattice,
    bravais: Bravais,
) -> Result<Vec<(&'static str, [f64; 3])>> {
    let actual = lattice.vectors_bohr();
    let expected = conventional(bravais, lattice);
    let scale = dot(actual[0], actual[0]).sqrt();
    let matches =
        (0..3).all(|i| (0..3).all(|j| (actual[i][j] - expected[i][j]).abs() <= 1e-8 * scale));
    if !matches || !(expected[0].iter().any(|x| *x > 0.0)) {
        return Err(unsupported(
            format!(
                "special points of {bravais:?} for a lattice not in its standard primitive setting"
            ),
            "supply the k points explicitly, or use the primitive vectors documented on Bravais",
        ));
    }
    Ok(match bravais {
        Bravais::Cubic => vec![
            ("Γ", [0.0, 0.0, 0.0]),
            ("X", [0.0, 0.5, 0.0]),
            ("M", [0.5, 0.5, 0.0]),
            ("R", [0.5, 0.5, 0.5]),
        ],
        Bravais::FaceCentredCubic => vec![
            ("Γ", [0.0, 0.0, 0.0]),
            ("X", [0.5, 0.0, 0.5]),
            ("L", [0.5, 0.5, 0.5]),
            ("W", [0.5, 0.25, 0.75]),
            ("K", [0.375, 0.375, 0.75]),
            ("U", [0.625, 0.25, 0.625]),
        ],
        Bravais::BodyCentredCubic => vec![
            ("Γ", [0.0, 0.0, 0.0]),
            ("H", [0.5, -0.5, 0.5]),
            ("P", [0.25, 0.25, 0.25]),
            ("N", [0.0, 0.0, 0.5]),
        ],
        Bravais::Hexagonal => vec![
            ("Γ", [0.0, 0.0, 0.0]),
            ("A", [0.0, 0.0, 0.5]),
            ("H", [1.0 / 3.0, 1.0 / 3.0, 0.5]),
            ("K", [1.0 / 3.0, 1.0 / 3.0, 0.0]),
            ("L", [0.5, 0.0, 0.5]),
            ("M", [0.5, 0.0, 0.0]),
        ],
    })
}

/// The recommended path of Setyawan and Curtarolo as a list of continuous
/// segments, each a sequence of special-point labels.
#[must_use]
pub fn standard_path(bravais: Bravais) -> &'static [&'static [&'static str]] {
    match bravais {
        Bravais::Cubic => &[&["Γ", "X", "M", "Γ", "R", "X"], &["M", "R"]],
        Bravais::FaceCentredCubic => &[
            &["Γ", "X", "W", "K", "Γ", "L", "U", "W", "L", "K"],
            &["U", "X"],
        ],
        Bravais::BodyCentredCubic => &[&["Γ", "H", "N", "Γ", "P", "H"], &["P", "N"]],
        Bravais::Hexagonal => &[
            &["Γ", "M", "K", "Γ", "A", "L", "H", "A"],
            &["L", "M"],
            &["K", "H"],
        ],
    }
}

/// k points along the standard path: `subdivisions` equal steps between each
/// pair of consecutive special points, end points included once per segment.
///
/// # Errors
/// As [`special_points`]; also refuses zero subdivisions.
pub fn path(lattice: &Lattice, bravais: Bravais, subdivisions: usize) -> Result<Vec<[f64; 3]>> {
    if subdivisions == 0 {
        return Err(invalid(
            "pw.path",
            "at least one subdivision per leg is required",
        ));
    }
    let points = special_points(lattice, bravais)?;
    let find = |label: &str| -> [f64; 3] {
        points
            .iter()
            .find(|(name, _)| *name == label)
            .map_or([0.0; 3], |(_, k)| *k)
    };
    let mut out = Vec::new();
    for segment in standard_path(bravais) {
        for (leg, pair) in segment.windows(2).enumerate() {
            let (from, to) = (find(pair[0]), find(pair[1]));
            let first = usize::from(leg != 0);
            for step in first..=subdivisions {
                let t = step as f64 / subdivisions as f64;
                out.push(std::array::from_fn(|a| from[a] + t * (to[a] - from[a])));
            }
        }
    }
    Ok(out)
}

/// Band edges over a set of k points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gap {
    /// Highest occupied eigenvalue in Hartree and the k index it occurs at.
    pub valence_maximum: (f64, usize),
    /// Lowest unoccupied eigenvalue in Hartree and the k index it occurs at.
    pub conduction_minimum: (f64, usize),
    /// `conduction_minimum − valence_maximum`; not positive for a metal.
    pub indirect: f64,
    /// Smallest vertical gap in Hartree and the k index it occurs at.
    pub direct: (f64, usize),
}

impl Gap {
    /// Whether the bands overlap or touch on the sampled points.
    #[must_use]
    pub fn is_metal(&self) -> bool {
        self.indirect <= 0.0
    }

    /// Whether the band edges sit at different k points of the sample.
    #[must_use]
    pub fn is_indirect(&self) -> bool {
        self.valence_maximum.1 != self.conduction_minimum.1 && self.indirect < self.direct.0
    }
}

/// Band edges of one spin channel with `occupied` filled bands, over the
/// supplied k points (`eigenvalues[k][band]`).
///
/// # Errors
/// Refuses an empty sample, zero occupied bands, and a k point without an
/// unoccupied band.
pub fn gap(eigenvalues: &[Vec<f64>], occupied: usize) -> Result<Gap> {
    if eigenvalues.is_empty() || occupied == 0 || eigenvalues.iter().any(|e| e.len() <= occupied) {
        return Err(invalid(
            "pw.gap",
            "need at least one k point, one occupied band and one unoccupied band at every k point",
        ));
    }
    let mut out = Gap {
        valence_maximum: (f64::NEG_INFINITY, 0),
        conduction_minimum: (f64::INFINITY, 0),
        indirect: 0.0,
        direct: (f64::INFINITY, 0),
    };
    for (k, levels) in eigenvalues.iter().enumerate() {
        let (valence, conduction) = (levels[occupied - 1], levels[occupied]);
        if valence > out.valence_maximum.0 {
            out.valence_maximum = (valence, k);
        }
        if conduction < out.conduction_minimum.0 {
            out.conduction_minimum = (conduction, k);
        }
        if conduction - valence < out.direct.0 {
            out.direct = (conduction - valence, k);
        }
    }
    out.indirect = out.conduction_minimum.0 - out.valence_maximum.0;
    Ok(out)
}

/// The basis and projectors of `ground` at `k`, with the Hubbard columns
/// when the converged occupations carry a Hubbard term (it is part of the
/// fixed Hamiltonian).
fn band_block(ctx: &Ctx, ground: &Ground, k: [f64; 3]) -> Result<KBlock> {
    let system = &ground.system;
    let block = KBlock::new(
        ctx,
        &system.cell,
        &system.reference,
        &system.grid,
        k,
        system.cutoff,
        &system.species,
        &system.sites,
    )?;
    if ground.hubbard_potential.is_some() {
        let shells: Vec<(usize, usize)> = ground
            .hubbard
            .iter()
            .map(|o| (o.shell.site, o.shell.orbital))
            .collect();
        block.with_hubbard(ctx, &system.cell, &system.species, &system.sites, &shells)
    } else {
        Ok(block)
    }
}

/// Weight of the seeded trial band added to each band carried from the
/// ground state (the module's "Trial bands").
pub const TRIAL_NOISE: f64 = 0.1;

/// Trial bands at the k point of `block` (see the module's "Trial bands").
/// `stream` distinguishes k points and spins in the seeded part.
fn trial_bands(
    ctx: &Ctx,
    ground: &Ground,
    block: &KBlock,
    spin: usize,
    stream: u64,
    bands: usize,
) -> Result<Vec<Vec<Complex>>> {
    let sphere = block.sphere();
    let mut trial = davidson::start_vectors(ctx.seed(), stream, sphere.kinetic(), bands)?;
    // The mesh point nearest to this one, up to a reciprocal lattice vector:
    // the first of the closest, in mesh order.
    let cell = &ground.system.cell;
    let mut nearest: Option<(usize, [i32; 3], f64)> = None;
    for (index, old) in ground.blocks.iter().enumerate() {
        let q = old.sphere().k();
        let k = sphere.k();
        #[allow(clippy::cast_possible_truncation)] // Folded coordinates differ by less than two.
        let shift: [i32; 3] = std::array::from_fn(|a| (k[a] - q[a]).round() as i32);
        let step = cell.reciprocal(std::array::from_fn(|a| k[a] - q[a] - f64::from(shift[a])));
        let distance = dot(step, step);
        if nearest.is_none_or(|(_, _, best)| distance < best) {
            nearest = Some((index, shift, distance));
        }
    }
    let Some((index, shift, _)) = nearest else {
        return Ok(trial);
    };
    let Some(source) = ground.vectors.get(index).and_then(|spins| spins.get(spin)) else {
        return Ok(trial);
    };
    // The state at `q` is one at `q + shift` with its coefficients relabelled:
    // the plane wave `n` here is the plane wave `n + shift` there.
    let places: std::collections::HashMap<[i32; 3], usize> = ground.blocks[index]
        .sphere()
        .modes()
        .iter()
        .enumerate()
        .map(|(i, n)| (*n, i))
        .collect();
    let carried: Vec<Option<usize>> = sphere
        .modes()
        .iter()
        .map(|n| {
            places
                .get(&std::array::from_fn(|a| n[a] + shift[a]))
                .copied()
        })
        .collect();
    for (seeded, band) in trial.iter_mut().zip(source) {
        for (slot, place) in seeded.iter_mut().zip(&carried) {
            let noise = slot.scale(TRIAL_NOISE);
            *slot = match place {
                Some(place) => band[*place] + noise,
                None => noise,
            };
        }
    }
    Ok(trial)
}

/// Cumulative Cartesian length along `kpoints`, starting at zero.
fn path_length(cell: &Cell, kpoints: &[[f64; 3]]) -> Vec<f64> {
    let mut distance = Vec::with_capacity(kpoints.len());
    let mut travelled = 0.0;
    for (index, k) in kpoints.iter().enumerate() {
        if index > 0 {
            let previous = kpoints[index - 1];
            let step = cell.reciprocal(std::array::from_fn(|a| k[a] - previous[a]));
            travelled += dot(step, step).sqrt();
        }
        distance.push(travelled);
    }
    distance
}

/// Diagonalise the fixed-density Hamiltonian of `ground` at each k point for
/// its lowest `bands` bands.
///
/// # Errors
/// Refuses an unconverged ground state, an empty k list, more bands than the
/// smallest basis holds or than the eigensolver's ceiling, and any eigenpair
/// that misses the ground state's eigensolver tolerance (for a hybrid, with
/// the full exchange operator after at most [`MAX_EXCHANGE_CYCLES`]
/// exchange cycles); propagates memory exhaustion and cancellation.
pub fn run(ctx: &Ctx, ground: &Ground, kpoints: &[[f64; 3]], bands: usize) -> Result<Bands> {
    ctx.check_cancelled()?;
    require_converged(ground, "band structures")?;
    if kpoints.is_empty() {
        return Err(invalid("pw.kpoints", "at least one k point is required"));
    }
    let system = &ground.system;
    let controls = ground.settings.davidson;
    let spins = ground.effective.len();
    // A hybrid's exchange operator is defined by the occupied states of the
    // self-consistent mesh, built once for every requested k point.
    let fock = match &ground.exchange {
        Some(report) => Some((
            report.fraction,
            exchange::Exchange::new(report.kernel, exchange::Occupied::from_ground(ctx, ground)?),
        )),
        None => None,
    };
    // What is kept of each k point and spin: the eigenvalues and the largest
    // residual. The vectors are dropped as each solution returns, so the
    // memory of a path does not grow with its length.
    let solved: Vec<Vec<(Vec<f64>, f64)>> = kpoints
        .par_iter()
        .enumerate()
        .map(|(index, &k)| {
            let block = band_block(ctx, ground, k)?;
            (0..spins)
                .map(|s| {
                    let start =
                        trial_bands(ctx, ground, &block, s, (index * spins + s) as u64, bands)?;
                    let semilocal = |vectors: &[Vec<Complex>]| {
                        hamiltonian::apply(
                            ctx,
                            &system.grid,
                            &block,
                            &ground.effective[s],
                            ground.kinetic_potential.as_ref().map(|p| p[s].as_slice()),
                            ground.hubbard_potential.as_ref().map(|p| p[s].as_slice()),
                            vectors,
                        )
                    };
                    // Nothing is fed back from these bands, so the search
                    // space takes the cheaper collapse.
                    let solution = davidson::run_collapsing(
                        ctx,
                        &semilocal,
                        block.sphere().kinetic(),
                        start,
                        controls,
                        davidson::Collapse::Half,
                    )?;
                    let solution = match &fock {
                        Some((fraction, operator)) => hybrid(
                            ctx, ground, &block, s, *fraction, operator, &semilocal, solution,
                        )?,
                        _ => solution,
                    };
                    let worst = solution.residuals.iter().copied().fold(0.0, f64::max);
                    if solution.converged {
                        Ok((solution.eigenvalues, worst))
                    } else {
                        Err(QError::Numeric {
                            operation: "qemicore_pw::bands::run".into(),
                            message: format!(
                                "k point {index} left a residual of {worst:e} Ha after {} cycles (tolerance {:e})",
                                solution.iterations, controls.tolerance
                            ),
                        })
                    }
                })
                .collect()
        })
        .collect::<Result<_>>()?;
    let distance = path_length(&system.cell, kpoints);
    let largest_residual = solved
        .iter()
        .flatten()
        .map(|(_, worst)| *worst)
        .fold(0.0, f64::max);
    Ok(Bands {
        kpoints: kpoints.to_vec(),
        distance,
        eigenvalues: solved
            .into_iter()
            .map(|per_spin| per_spin.into_iter().map(|(levels, _)| levels).collect())
            .collect(),
        largest_residual,
    })
}

/// Diagonalise the fixed spinor Hamiltonian of a non-collinear ground state
/// ([`crate::noncollinear`]) at each k point for its lowest `bands` spinor
/// bands.
///
/// The Hamiltonian is the converged one, `T + V_nl + v + B·σ` with the
/// output potential and field of [`crate::noncollinear::Ground::potential`]
/// and, with spin–orbit coupling, the `L·σ` part of the `j`-dependent
/// projectors ([`crate::noncollinear::spinor::apply_with_orbit`]), applied on
/// vectors of length `2 N_pw` with the kinetic preconditioner on both
/// components. The trial spinors are those of the cycle (pure along the
/// run's quantisation axis, or along `z`). The returned eigenvalues hold one
/// channel, `[k][0][band]`, each spinor state holding one electron. Without
/// a field (a non-magnetic state) the bands at `k` and `−k` coincide by time
/// reversal, and with spin–orbit coupling every level at a
/// time-reversal-invariant momentum is a Kramers pair; with a field neither
/// holds in general.
///
/// # Errors
/// Refuses an unconverged ground state, an empty k list, more bands than
/// twice the smallest basis or than the eigensolver's ceiling, and any
/// eigenpair that misses the ground state's eigensolver tolerance;
/// propagates memory exhaustion and cancellation.
pub fn run_noncollinear(
    ctx: &Ctx,
    ground: &crate::noncollinear::Ground,
    kpoints: &[[f64; 3]],
    bands: usize,
) -> Result<Bands> {
    ctx.check_cancelled()?;
    if !ground.converged {
        return Err(invalid(
            "pw.ground",
            "band structures need a converged ground state; this one stopped at its iteration limit",
        ));
    }
    if kpoints.is_empty() {
        return Err(invalid("pw.kpoints", "at least one k point is required"));
    }
    let system = &ground.system;
    let controls = ground.settings().davidson;
    let axis = ground.quantisation_axis.unwrap_or([0.0, 0.0, 1.0]);
    let orbit = ground.orbit.as_ref();
    let solved: Vec<davidson::Solution> = kpoints
        .par_iter()
        .enumerate()
        .map(|(index, &k)| {
            let block = KBlock::new(
                ctx,
                &system.cell,
                &system.reference,
                &system.grid,
                k,
                system.cutoff,
                &system.species,
                &system.sites,
            )?;
            let size = block.sphere().len();
            if bands > 2 * size {
                return Err(invalid(
                    "pw.bands",
                    format!(
                        "{bands} spinor bands requested at k point {index}, which has {size} plane waves per spin"
                    ),
                ));
            }
            let kinetic: Vec<f64> = block
                .sphere()
                .kinetic()
                .iter()
                .chain(block.sphere().kinetic())
                .copied()
                .collect();
            let start = crate::noncollinear::start_spinors(
                ctx.seed(),
                index as u64,
                block.sphere().kinetic(),
                bands,
                axis,
            )?;
            let solution = davidson::run(
                ctx,
                &|vectors| {
                    crate::noncollinear::spinor::apply_with_orbit(
                        ctx,
                        &system.grid,
                        &block,
                        &ground.potential,
                        orbit,
                        vectors,
                    )
                },
                &kinetic,
                start,
                controls,
            )?;
            if solution.converged {
                Ok(solution)
            } else {
                let worst = solution.residuals.iter().copied().fold(0.0, f64::max);
                Err(QError::Numeric {
                    operation: "qemicore_pw::bands::run_noncollinear".into(),
                    message: format!(
                        "k point {index} left a residual of {worst:e} Ha after {} cycles (tolerance {:e})",
                        solution.iterations, controls.tolerance
                    ),
                })
            }
        })
        .collect::<Result<_>>()?;
    let distance = path_length(&system.cell, kpoints);
    let largest_residual = solved
        .iter()
        .flat_map(|s| s.residuals.iter().copied())
        .fold(0.0, f64::max);
    Ok(Bands {
        kpoints: kpoints.to_vec(),
        distance,
        eigenvalues: solved.into_iter().map(|s| vec![s.eigenvalues]).collect(),
        largest_residual,
    })
}

/// Largest number of exchange cycles per k point and spin of a hybrid band
/// structure. Each cycle applies the full exchange operator once to every
/// band; silicon and H2, on and off the mesh at a tolerance of `1e-8`
/// Hartree, converge in five to seven (measured).
pub const MAX_EXCHANGE_CYCLES: u32 = 30;

/// The bands of a hybrid at one k point and spin, from the converged bands
/// of the semilocal part (`start`): apply the full exchange operator of the
/// self-consistent occupied states to the current bands, rotate them to the
/// Ritz vectors of the true Hamiltonian in their span, stop when every
/// residual meets the eigensolver tolerance, and otherwise compress the
/// operator on those bands (ACE, exact on them) and run the eigensolver
/// again from them. The returned eigenpairs, residuals and convergence are
/// those of the true Hamiltonian `H_sl + α V_x`, never of its compression.
#[allow(clippy::too_many_arguments)] // The state, the target block and the two halves of the Hamiltonian.
fn hybrid(
    ctx: &Ctx,
    ground: &Ground,
    block: &KBlock,
    spin: usize,
    fraction: f64,
    operator: &exchange::Exchange,
    semilocal: &(dyn Fn(&[Vec<Complex>]) -> Result<Vec<Vec<Complex>>> + Sync),
    start: davidson::Solution,
) -> Result<davidson::Solution> {
    let system = &ground.system;
    let controls = ground.settings.davidson;
    let kernels = operator.kernels(&system.grid, &system.cell, spin, block.sphere().k())?;
    let exact = |vectors: &[Vec<Complex>]| {
        operator.apply_with(
            ctx,
            &system.grid,
            &system.cell,
            spin,
            block,
            &kernels,
            vectors,
        )
    };
    let mut current = start.vectors;
    let mut iterations = start.iterations;
    let mut applications = start.applications;
    let mut cycle = 0;
    loop {
        ctx.check_cancelled()?;
        cycle += 1;
        let images = exact(&current)?;
        let plain = semilocal(&current)?;
        applications += current.len() as u64;
        // Rayleigh–Ritz with the true Hamiltonian in the span of the bands.
        let total: Vec<Vec<Complex>> = plain
            .iter()
            .zip(&images)
            .map(|(h, v)| {
                h.iter()
                    .zip(v)
                    .map(|(a, b)| *a + b.scale(fraction))
                    .collect()
            })
            .collect();
        let (theta, [bands, total, images]) = ritz(ctx, &current, &total, &images)?;
        current = bands;
        let residuals: Vec<f64> = total
            .iter()
            .zip(&current)
            .zip(&theta)
            .map(|((h, c), &value)| {
                h.iter()
                    .zip(c)
                    .map(|(a, b)| (*a - b.scale(value)).norm_sqr())
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();
        let converged = residuals.iter().all(|r| *r < controls.tolerance);
        if converged || cycle >= MAX_EXCHANGE_CYCLES {
            return Ok(davidson::Solution {
                eigenvalues: theta,
                vectors: current,
                residuals,
                iterations,
                applications,
                converged,
            });
        }
        let compressed = exchange::Ace::build(&current, &images)?;
        let solution = davidson::run(
            ctx,
            &|vectors| {
                let mut out = semilocal(vectors)?;
                for (o, v) in out.iter_mut().zip(compressed.apply(vectors)) {
                    for (a, b) in o.iter_mut().zip(v) {
                        *a += b.scale(fraction);
                    }
                }
                Ok(out)
            },
            block.sphere().kinetic(),
            current,
            controls,
        )?;
        iterations += solution.iterations;
        applications += solution.applications;
        current = solution.vectors;
    }
}

/// Rayleigh–Ritz in the span of `bands`, `applied` being the Hamiltonian
/// applied to them: the ascending Ritz values, and the Ritz vectors,
/// `applied` and `other` rotated the same way.
fn ritz(
    ctx: &Ctx,
    bands: &[Vec<Complex>],
    applied: &[Vec<Complex>],
    other: &[Vec<Complex>],
) -> Result<(Vec<f64>, [Vec<Vec<Complex>>; 3])> {
    let size = bands.len();
    let mut projected = Matrix::<Complex>::zeros(size, size);
    for i in 0..size {
        for j in 0..=i {
            let value = (hamiltonian::inner(&bands[i], &applied[j])
                + hamiltonian::inner(&bands[j], &applied[i]).conj())
            .scale(0.5);
            if i == j {
                projected.set(i, i, Complex::real(value.re));
            } else {
                projected.set(i, j, value);
                projected.set(j, i, value.conj());
            }
        }
    }
    let (theta, weights) = hermitian::eigh(ctx, &projected)?;
    let rotate = |columns: &[Vec<Complex>]| -> Vec<Vec<Complex>> {
        (0..size)
            .map(|b| {
                let mut out = vec![Complex::ZERO; columns[0].len()];
                for (i, column) in columns.iter().enumerate() {
                    let w = weights.get(i, b);
                    for (o, c) in out.iter_mut().zip(column) {
                        *o += *c * w;
                    }
                }
                out
            })
            .collect()
    };
    Ok((theta, [rotate(bands), rotate(applied), rotate(other)]))
}

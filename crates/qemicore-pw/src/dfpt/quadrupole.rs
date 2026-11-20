//! Dynamical quadrupoles of an insulator: the second derivative in the
//! phonon wave vector of the charge that moving one sublattice induces, by
//! finite differences of finite-`q` responses.
//!
//! # The multipole expansion
//!
//! Moving atom `κ` of every cell `l` along `β` with the phase
//! `e^{iq·(R_l + τ_κ)}` induces a charge whose cell integral,
//! `ρ_κβ(q) = e^{iq·τ_κ} ∫_cell e^{−iq·r} ρ^κβ(r) d³r` with the ionic point
//! charge included, has the long-wave expansion (Royo and Stengel 2019,
//! eqs. 77–79)
//!
//! `ρ_κβ(q) = −i q_γ Z*_κ,γβ − ½ q_γ q_δ Q^γδ_κβ + O(q³)`,
//!
//! under **short-circuit electrical boundary conditions**: the macroscopic
//! (`G = 0`) Hartree potential is dropped, and with it the Coulomb tail
//! `−4πZ/q²` of the bare local potential at `K = q` (their Appendix C).
//! `Z*` is then the Born effective charge and `Q` the dynamical quadrupole,
//! symmetric in `γδ`, in elementary charges times Bohr. Royo and Stengel
//! obtain `Q` analytically by long-wave perturbation theory (the second
//! `q` derivative of the response functionals at `q = 0`). This module takes
//! the route they use as their independent check in spirit — the charge
//! response at finite `q` — but differentiates numerically: the finite-`q`
//! responses of `dfpt::phonon`, with short-circuit conditions and the
//! states at `k+q` expanded on the plane waves of `k`.
//!
//! The fixed basis matters. In [`super::phonon::run`] the states at `k+q`
//! live in their own cutoff sphere, so the response jumps whenever a plane
//! wave crosses it; on `k`'s plane waves `ρ_κβ(q)` is an analytic function of
//! `q` for an insulator, the function whose derivatives long-wave
//! perturbation theory takes at fixed basis.
//!
//! # The finite differences
//!
//! Time reversal makes `ρ_κβ(−q) = ρ_κβ(q)*`, so a single response at
//! `q = h n̂` separates the orders: `Re ρ` is even in `h` and `Im ρ` odd,
//!
//! `R(h) = −2 Re ρ(h n̂) / h² = n̂_γ n̂_δ Q^γδ + O(h²)`,
//! `B(h) = −Im ρ(h n̂) / h = n̂_γ Z*_γβ + O(h²)`.
//!
//! A diagonal component `Q^γγ` takes `n̂ = ê_γ`; an off-diagonal one the two
//! directions `(ê_γ ± ê_δ)/√2`, `Q^γδ = (R₊ − R₋)/2`, independent of the
//! diagonal ones. With [`Settings::richardson`] (the default) every
//! direction is computed at `h` and `2h` and extrapolated,
//! `X = (4 X(h) − X(2h))/3`, which removes the `O(h²)` term; the change the
//! extrapolation made is reported beside each value as an estimate of the
//! step error ([`Component::step_error`]). The Born charges of the odd part
//! come for free and are returned as a check against [`super::run`]'s.
//!
//! # Error terms
//!
//! As for every response here: converged in the ground state's k mesh and
//! cutoff and nothing else — the quadrupoles converge with the k mesh about
//! as the dielectric tensor does (Royo and Stengel 2019, Fig. 2) — the
//! responses to [`super::Settings`], and the step error estimated as above.
//! The response's own tolerance enters the second difference divided by
//! `h²`. [`OMITTED`] lists this on every [`Report`].
//!
//! # What is not here
//!
//! - **Long-wave perturbation theory proper** (the analytic `q` derivatives,
//!   the `2n+1` theorem and the first-order `d/dk` responses): every
//!   component costs two or four finite-`q` response runs here instead.
//! - **Symmetry**: every requested component and displacement is computed;
//!   nothing is reduced by the site symmetry.
//! - **Octupoles, the flexoelectric tensor** and the `q` dependence of the
//!   dielectric screening.
//! - Everything [`super::phonon::run`] refuses (metals, spin, DFT+U, slabs,
//!   reduced meshes, functionals beyond GGA).

use qemicore_common::{Result, ctx::Ctx};
use qemicore_dft::functional::Functional;

use super::{Convergence, check, phonon};
use crate::{basis::invalid, scf::Ground};

/// The default step `h`: the length of the smaller wave vector, in inverse
/// Bohr.
pub const STEP: f64 = 0.02;

/// What every [`Report`] does not contain or estimate.
pub const OMITTED: [&str; 4] = [
    "k-mesh and plane-wave cutoff incompleteness of the ground state and of the responses: the quadrupoles converge with the k mesh about as the dielectric tensor does; not estimated",
    "the step error of the finite differences in q: estimated by the change the Richardson extrapolation made, which bounds the leading term removed, not the error left after it; absent without the extrapolation",
    "incomplete self-consistency of the responses, bounded by the density tolerance and the conjugate-gradient residual reported per perturbation and amplified by 1/h^2 in the second difference; not propagated into the results",
    "octupoles and higher orders of the multipole expansion, and the site symmetry: every requested component is computed and none is imposed",
];

/// Controls of [`run`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// The step `h` in inverse Bohr: the wave vectors are `h n̂` and, with
    /// the extrapolation, `2h n̂`.
    pub step: f64,
    /// Whether every direction is computed at `h` and `2h` and the two
    /// Richardson-extrapolated.
    pub richardson: bool,
    /// The response cycles.
    pub response: super::Settings,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            step: STEP,
            richardson: true,
            response: super::Settings::default(),
        }
    }
}

/// Which components to compute.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Request {
    /// The `q`-derivative pairs `(γ, δ)`, Cartesian; `(δ, γ)` is the same
    /// component.
    pub components: Vec<(usize, usize)>,
    /// The displacements `(atom, β)`.
    pub displacements: Vec<(usize, usize)>,
}

impl Request {
    /// Every component of every displacement of a cell with `atoms` atoms.
    #[must_use]
    pub fn all(atoms: usize) -> Self {
        Self {
            components: (0..3).flat_map(|g| (g..3).map(move |d| (g, d))).collect(),
            displacements: (0..atoms)
                .flat_map(|a| (0..3).map(move |x| (a, x)))
                .collect(),
        }
    }
}

/// One component `Q^γδ_κβ`.
#[derive(Debug, Clone, PartialEq)]
pub struct Component {
    /// The moved atom `κ`.
    pub atom: usize,
    /// Its displacement axis `β`.
    pub axis: usize,
    /// The first derivative axis, `γ ≤ δ`.
    pub gamma: usize,
    /// The second derivative axis.
    pub delta: usize,
    /// `Q^γδ_κβ` in elementary charges times Bohr.
    pub value: f64,
    /// The change the Richardson extrapolation made, an estimate of the step
    /// error; `None` without the extrapolation.
    pub step_error: Option<f64>,
}

/// One Born charge `Z*_κ,γβ` from the odd part of the same responses.
#[derive(Debug, Clone, PartialEq)]
pub struct Charge {
    /// The moved atom `κ`.
    pub atom: usize,
    /// Its displacement axis `β`.
    pub axis: usize,
    /// The polarisation axis `γ`.
    pub gamma: usize,
    /// `Z*_κ,γβ` in elementary charges, averaged over the directions that
    /// gave it.
    pub value: f64,
    /// The largest change the extrapolation made to it; `None` without
    /// the extrapolation.
    pub step_error: Option<f64>,
}

/// The results of [`run`].
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// The requested components, displacements outermost, in request order.
    pub components: Vec<Component>,
    /// Born charges from the odd part, in order of first appearance.
    pub born_charges: Vec<Charge>,
    /// When every component of every displacement was requested:
    /// `Q^γδ_κβ` as `[κ][γ][δ][β]`, symmetric in `γδ` — the layout of
    /// `qemicore_opt::phonons::reciprocal`'s quadrupoles, the derivative
    /// axes before the displacement as in the Born charges `[κ][γ][β]`.
    pub tensors: Option<Vec<[[[f64; 3]; 3]; 3]>>,
    /// The step `h` used, inverse Bohr.
    pub step: f64,
    /// Whether the values are extrapolated from `h` and `2h`.
    pub richardson: bool,
    /// The wave vectors computed, reduced coordinates, in order.
    pub wave_vectors: Vec<[f64; 3]>,
    /// Every perturbation, in the order solved.
    pub convergence: Vec<Convergence>,
    /// Smallest gap between empty states at `k+q` and occupied ones at `k`
    /// over every wave vector, Hartree.
    pub gap: f64,
    /// Largest Davidson residual of the states, Hartree.
    pub state_residual: f64,
    /// What the results neither contain nor estimate ([`OMITTED`]).
    pub omitted: Vec<String>,
}

/// One direction's `R` and `B` per displacement, with their step errors.
struct Direction {
    even: Vec<(f64, Option<f64>)>,
    odd: Vec<(f64, Option<f64>)>,
}

/// `(4 X(h) − X(2h))/3` and the change it made, or `X(h)` alone.
fn extrapolate(fine: f64, coarse: Option<f64>) -> (f64, Option<f64>) {
    match coarse {
        Some(c) => {
            let value = (4.0 * fine - c) / 3.0;
            (value, Some((value - fine).abs()))
        }
        None => (fine, None),
    }
}

fn add_errors(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    a.zip(b).map(|(x, y)| 0.5 * (x + y))
}

/// Dynamical quadrupoles and Born charges of a converged insulating ground
/// state from finite-`q` charge responses under short-circuit conditions.
///
/// `functional` must be the one `ground` was computed with.
///
/// # Errors
/// Everything [`super::phonon::run`] refuses about the ground state and the
/// functional; an empty request, an axis other than 0, 1, 2, an atom outside
/// the cell, a step that is not positive and finite, and response settings
/// [`super::run`] refuses; a closed gap between `k` and `k+q`; states or
/// responses that do not converge; memory exhaustion and cancellation.
#[allow(clippy::too_many_lines)] // Checks, the directions, the responses and their combination, in order.
pub fn run(
    ctx: &Ctx,
    ground: &Ground,
    functional: &dyn Functional,
    request: &Request,
    settings: &Settings,
) -> Result<Report> {
    ctx.check_cancelled()?;
    check(ctx, ground, functional)?;
    let system = &ground.system;
    let atoms = system.sites.len();
    if request.components.is_empty() || request.displacements.is_empty() {
        return Err(invalid(
            "pw.dfpt.quadrupoles",
            "request at least one component and one displacement",
        ));
    }
    if request.components.iter().any(|&(g, d)| g >= 3 || d >= 3)
        || request
            .displacements
            .iter()
            .any(|&(atom, axis)| atom >= atoms || axis >= 3)
    {
        return Err(invalid(
            "pw.dfpt.quadrupoles",
            "a component names an axis other than 0, 1, 2 or a displacement an atom outside the cell",
        ));
    }
    if !(settings.step.is_finite() && settings.step > 0.0) {
        return Err(invalid(
            "pw.dfpt.quadrupoles.step",
            "the step must be positive and finite",
        ));
    }
    let response = &settings.response;
    if !(response.density_tolerance > 0.0 && response.solver_tolerance > 0.0)
        || response.max_iterations == 0
        || response.max_solver_iterations == 0
    {
        return Err(invalid(
            "pw.dfpt.settings",
            "tolerances must be positive and iteration limits nonzero",
        ));
    }
    // The components, normalised to γ ≤ δ and deduplicated, and the unit
    // directions they need.
    let mut components: Vec<(usize, usize)> = Vec::new();
    for &(g, d) in &request.components {
        let pair = (g.min(d), g.max(d));
        if !components.contains(&pair) {
            components.push(pair);
        }
    }
    // Distinct components need distinct directions: `ê_γ` for a diagonal
    // one, `(ê_γ ± ê_δ)/√2` for an off-diagonal one.
    let mut directions: Vec<[f64; 3]> = Vec::new();
    let mut find = |n: [f64; 3]| -> usize {
        directions.push(n);
        directions.len() - 1
    };
    let root = std::f64::consts::FRAC_1_SQRT_2;
    let plan: Vec<(usize, usize, Option<usize>)> = components
        .iter()
        .map(|&(g, d)| {
            if g == d {
                let mut n = [0.0; 3];
                n[g] = 1.0;
                (g, find(n), None)
            } else {
                let mut plus = [0.0; 3];
                plus[g] = root;
                plus[d] = root;
                let mut minus = plus;
                minus[d] = -root;
                (g, find(plus), Some(find(minus)))
            }
        })
        .collect();
    // Cartesian q to reduced: q_i = a_i·q / 2π.
    let direct = system.cell.direct();
    let reduce = |q: [f64; 3]| -> [f64; 3] {
        std::array::from_fn(|i| {
            (direct[i][0] * q[0] + direct[i][1] * q[1] + direct[i][2] * q[2])
                / std::f64::consts::TAU
        })
    };
    let steps: Vec<f64> = if settings.richardson {
        vec![settings.step, 2.0 * settings.step]
    } else {
        vec![settings.step]
    };
    let mut wave_vectors = Vec::new();
    let mut convergence = Vec::new();
    let mut gap = f64::INFINITY;
    let mut state_residual = 0.0_f64;
    let mut solved: Vec<Direction> = Vec::with_capacity(directions.len());
    // The states at `k` and the kernel serve every wave vector.
    let mut shared = phonon::long_wave(ctx, ground, functional, response)?;
    for n in &directions {
        // [step][displacement] of (R, B).
        let mut per_step: Vec<Vec<(f64, f64)>> = Vec::with_capacity(steps.len());
        for &h in &steps {
            let q = reduce(n.map(|x| h * x));
            wave_vectors.push(q);
            let charges = phonon::charges(
                ctx,
                ground,
                &mut shared,
                q,
                &request.displacements,
                response,
            )?;
            gap = gap.min(charges.gap);
            state_residual = state_residual.max(charges.state_residual);
            convergence.extend(charges.convergence);
            per_step.push(
                charges
                    .values
                    .iter()
                    .map(|z| (-2.0 * z.re / (h * h), -z.im / h))
                    .collect(),
            );
        }
        let coarse = per_step.get(1);
        let even = (0..request.displacements.len())
            .map(|i| extrapolate(per_step[0][i].0, coarse.map(|c| c[i].0)))
            .collect();
        let odd = (0..request.displacements.len())
            .map(|i| extrapolate(per_step[0][i].1, coarse.map(|c| c[i].1)))
            .collect();
        solved.push(Direction { even, odd });
    }
    // The components and the charges.
    let mut out = Vec::with_capacity(components.len() * request.displacements.len());
    // (atom, axis, gamma) -> (sum, count, largest error).
    let mut charges: Vec<((usize, usize, usize), f64, usize, Option<f64>)> = Vec::new();
    let mut record = |key: (usize, usize, usize), value: f64, error: Option<f64>| {
        if let Some(entry) = charges.iter_mut().find(|e| e.0 == key) {
            entry.1 += value;
            entry.2 += 1;
            entry.3 = entry.3.zip(error).map(|(a, b)| a.max(b));
        } else {
            charges.push((key, value, 1, error));
        }
    };
    for (i, &(atom, axis)) in request.displacements.iter().enumerate() {
        for (&(g, d), &(_, first, second)) in components.iter().zip(&plan) {
            let (value, step_error) = match second {
                None => {
                    let (r, e) = solved[first].even[i];
                    let (b, f) = solved[first].odd[i];
                    record((atom, axis, g), b, f);
                    (r, e)
                }
                Some(minus) => {
                    let (rp, ep) = solved[first].even[i];
                    let (rm, em) = solved[minus].even[i];
                    let (bp, fp) = solved[first].odd[i];
                    let (bm, fm) = solved[minus].odd[i];
                    // `Z = (B₊ ± B₋)/√2`: each extrapolation's change enters
                    // with weight 1/√2, not the 1/2 of `Q = (R₊ − R₋)/2`.
                    let born_error = fp.zip(fm).map(|(x, y)| root * (x + y));
                    record((atom, axis, g), root * (bp + bm), born_error);
                    record((atom, axis, d), root * (bp - bm), born_error);
                    (0.5 * (rp - rm), add_errors(ep, em))
                }
            };
            out.push(Component {
                atom,
                axis,
                gamma: g,
                delta: d,
                value,
                step_error,
            });
        }
    }
    let born_charges = charges
        .into_iter()
        .map(|((atom, axis, gamma), sum, count, step_error)| Charge {
            atom,
            axis,
            gamma,
            value: sum / count as f64,
            step_error,
        })
        .collect();
    let complete = components.len() == 6
        && (0..atoms).all(|a| (0..3).all(|x| request.displacements.contains(&(a, x))));
    let tensors = complete.then(|| {
        let mut t = vec![[[[0.0; 3]; 3]; 3]; atoms];
        for c in &out {
            t[c.atom][c.gamma][c.delta][c.axis] = c.value;
            t[c.atom][c.delta][c.gamma][c.axis] = c.value;
        }
        t
    });
    Ok(Report {
        components: out,
        born_charges,
        tensors,
        step: settings.step,
        richardson: settings.richardson,
        wave_vectors,
        convergence,
        gap,
        state_residual,
        omitted: OMITTED.iter().map(|s| (*s).to_owned()).collect(),
    })
}

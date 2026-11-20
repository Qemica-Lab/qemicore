//! The downfolding term of the error budget (`ε_downfolding`), as
//! far as it is the propagation of the downfolded model's *parameter*
//! uncertainties into the model's ground-state energy.
//!
//! The downfold job reports a one-band or multi-orbital model — hoppings `t`,
//! on-site `U`, and for several orbitals `U′` and `J` — and beside each a
//! measured uncertainty: the change of `U` over the last step of the band and
//! cutoff sequences of the screening, the `q → 0` spread, the mesh
//! convergence of the interaction, the hoppings the Hubbard reduction dropped.
//! Those are errors on parameters, in their own units. This module turns them
//! into an error on the energy by differentiating a model solver with respect
//! to each parameter.
//!
//! # The sensitivity
//!
//! For each parameter `p` with value `p₀` and step `h`, the solver is run at
//! `p₀ ± h` and `p₀ ± h/2` (everything else fixed) and the central
//! differences
//!
//! ```text
//! D(h) = [E(p₀ + h) − E(p₀ − h)] / 2h,     D(h/2) likewise,
//! S    = [4 D(h/2) − D(h)] / 3               (Richardson, error O(h⁴))
//! ```
//!
//! are formed, with `E` the ground-state energy **per site** in Hartree. The
//! error of the derivative is stated as `σ = |D(h/2) − D(h)|/3 + noise`: the
//! first part is the standard estimate of the truncation error of `D(h/2)`,
//! which bounds that of `S` in the asymptotic regime; the second is the
//! solver's own energy uncertainty carried through the stencil,
//! `(4 n(h/2) + n(h))/3` with `n(h) = (ε₊ + ε₋)/2h`. For exact
//! diagonalisation `ε` is the Lanczos residual `‖Hψ − Eψ‖`, which bounds the
//! distance of the reported energy from an eigenvalue. The DMFT loop reports
//! no energy uncertainty, and its energy depends on the bath it starts from
//! (its convergence test is on `G_loc`, which at `U = 0` is exact whatever
//! the bath, so there the loop stops on its first bath); so the central run
//! is repeated from its own converged bath and the change of the energy is
//! assigned to every DMFT point as `ε` — a measured indicator, not a bound,
//! and the result says so. For DMFT a third part is added: the difference of
//! `S` from the central run's `⟨n↑n↓⟩` (for `U`) or `E_kin/t` (for `t`),
//! which an exact lattice solver's derivatives would equal by
//! Hellmann–Feynman and a discrete-bath DMFT energy does not (with three bath
//! sites at `U = D = 1`, 9 % for `t` and 3 % for `U`). The curvature `C` is the Richardson combination
//! of the two second differences on the same points.
//!
//! The default step is [`DEFAULT_RELATIVE_STEP`] times the model's energy
//! scale (the largest `|t|` or `|U|`); a parameter may state its own.
//!
//! # The term
//!
//! Each parameter contributes `c_p = (|S| + σ) δp + ½ |C| δp²` — the linear
//! response with the derivative's error on the conservative side, plus the
//! second-order term, so that a parameter error large enough to leave the
//! linear regime widens the term instead of being linearised away. They are
//! combined linearly, `Σ c_p` — the default, and correct for errors that are
//! correlated, as screening errors on `U` and `U′` are — or in quadrature,
//! `√Σ c_p²`, which assumes independence and is the caller's statement. The
//! term is symmetric, [`TermKind::Downfolding`], and
//! [`ConfidenceBasis::Heuristic`]: the parameter errors it propagates are
//! measured differences and estimates, not bounds.
//!
//! **What it does not cover.** Only the parameter uncertainties it is given.
//! The error of the model *as a model* of its parent solid — the subspace
//! truncation the downfold job reports as `downfolding.total` with no number
//! — is not in this term and is not made smaller by it.
//!
//! # Solvers
//!
//! - [`Model::Cluster`]: exact diagonalisation of a finite one-band Hubbard
//!   cluster in a fixed `(N↑, N↓)` sector ([`qemicore_wannier::ed`]). A
//!   hopping parameter is a group of bonds whose amplitudes move together by
//!   a common shift — the one `t` the job reports for symmetry-equivalent
//!   bonds — and its derivative is with respect to that shift. Where the
//!   group is every bond and the amplitudes are equal, the Hellmann–Feynman
//!   value `⟨K⟩/t` is reported beside the difference, and `U`'s is
//!   `Σ_i ⟨n_i↑ n_i↓⟩` per site.
//! - [`Model::Bethe`]: single-site DMFT of the one-band Hubbard model on the
//!   Bethe lattice at half filling ([`qemicore_wannier::dmft`]), the hopping
//!   being `t = D/2`; `μ = U/2` follows `U` so the filling stays one. The
//!   central run is made twice (the second from the first's converged bath)
//!   and every displaced run starts from the central bath, so all five points
//!   continue one solution. An unconverged run is refused.
//! - [`run_kanamori`]: exact diagonalisation of a multi-orbital
//!   Hubbard–Kanamori cluster in one sector ([`qemicore_wannier::kanamori`],
//!   full Kanamori form or density–density, `U`, `U′` and `J` independent —
//!   `U′ = U − 2J` is not imposed). `U`, `U′` and `J` are differentiated each
//!   at fixed values of the other two; a caller holding `U′ = U − 2J` combines
//!   the partial derivatives (`dE/dU = ∂_U E + ∂_U′ E`, `dE/dJ = ∂_J E −
//!   2 ∂_U′ E`). The Hellmann–Feynman value is reported for every parameter,
//!   any hopping group included (`−2 Σ_b ρ_{i_b j_b}` from the exact density
//!   matrix), and a finite difference outside its stated error of it is
//!   flagged. The energy is per site (a site holds all its orbitals).
//!
//! **Refused by name:** `U′` and `J` for [`run`] (its two solvers are
//! one-band; a multi-orbital model goes to [`run_kanamori`]) and for a
//! one-orbital Kanamori model (it has no inter-orbital term), a level crossing
//! inside the stencil (the ground-state degeneracy changes between the
//! points, and the energy is not differentiable there), DMFT away from half
//! filling, and [`Combination::WorstCase`], which the schema keeps for
//! diagnosis, not reporting. **Not offered:** constrained-path AFQMC (a
//! stochastic energy differenced at a small step is noise) and a DMFT lattice
//! given as a density of states (how it depends on a hopping is not known
//! here).
//!
//! # Ceilings
//!
//! At most [`MAX_PARAMETERS`] parameters: each costs four solves beyond the
//! central one. The solvers' own ceilings (sector dimension, bath sites,
//! memory; for the Kanamori cluster sixteen orbitals in all) are theirs and
//! are passed through as their refusals.
//!
//! # A filled multi-orbital shell
//!
//! A model whose orbitals are all doubly occupied — the four bond-centred
//! valence functions of silicon with their eight electrons per cell — has one
//! state per cell, so its energy per cell is `2 Σ ε + n U + 2n(n−1) U′ −
//! n(n−1) J` for `n` orbitals (the spin-flip and pair-hopping terms vanish on
//! it) whatever the hoppings: the sensitivities are `n`, `2n(n−1)` and
//! `−n(n−1)` exactly, the same on a single cell as on the lattice, and the
//! tests hold the solver to them for `n = 4` (4, 24, −12).

use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::error_term::{Combination, ConfidenceBasis, ErrorTerm, TermKind},
};
use qemicore_wannier::{
    dmft::{self, Lattice, Settings},
    ed,
    hubbard::{Cluster, Filling},
    kanamori,
};

/// Most parameters one term differentiates.
pub const MAX_PARAMETERS: usize = 16;

/// Default finite-difference step, as a fraction of the model's energy scale.
pub const DEFAULT_RELATIVE_STEP: f64 = 1e-2;

/// A parameter whose second-order contribution exceeds this fraction of its
/// linear one is flagged: its error reaches outside the linear regime.
pub const LINEARITY_FRACTION: f64 = 0.1;

/// A derivative whose stated error exceeds this fraction of its magnitude is
/// flagged as imprecise.
pub const PRECISION_FRACTION: f64 = 0.1;

/// Which model parameter is differentiated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Parameter {
    /// A hopping amplitude. For [`Model::Cluster`], the indices into
    /// `cluster.bonds` of the bonds that share it, which move together; for
    /// [`Model::Bethe`], empty: the one hopping `t = D/2`.
    Hopping {
        /// Bond indices; empty for the Bethe lattice.
        bonds: Vec<usize>,
    },
    /// The on-site interaction `U`.
    OnSite,
    /// The inter-orbital interaction `U′` of a multi-orbital model
    /// ([`run_kanamori`] only).
    InterOrbital,
    /// The Hund's exchange `J` of a multi-orbital model ([`run_kanamori`]
    /// only).
    Exchange,
}

/// One parameter with its reported uncertainty.
#[derive(Debug, Clone, PartialEq)]
pub struct Uncertain {
    /// Which parameter.
    pub parameter: Parameter,
    /// A label for the report, e.g. `t1` or `U`.
    pub name: String,
    /// Its uncertainty `δp ≥ 0`, Hartree.
    pub uncertainty: f64,
    /// Where the uncertainty comes from, e.g. `screening.bands + screening.cutoff`.
    pub source: String,
    /// Finite-difference step `h`, Hartree; the default when absent.
    pub step: Option<f64>,
}

/// The model and the solver it is differentiated with. Energies in Hartree.
#[derive(Debug, Clone, PartialEq)]
pub enum Model {
    /// A finite one-band Hubbard cluster, solved exactly in one sector.
    Cluster {
        /// The cluster: bonds with their `t`, and `U`.
        cluster: Cluster,
        /// The sector.
        filling: Filling,
    },
    /// The one-band Hubbard model on the Bethe lattice at half filling, by
    /// single-site DMFT.
    Bethe {
        /// Half-bandwidth `D = 2t`.
        half_bandwidth: f64,
        /// DMFT controls; `u` is the model's `U` and `mu` must equal `U/2`.
        settings: Settings,
    },
}

/// The sensitivity of the energy to one parameter, and its contribution.
#[derive(Debug, Clone, PartialEq)]
pub struct Sensitivity {
    /// The label.
    pub name: String,
    /// Which parameter.
    pub parameter: Parameter,
    /// Its value: `U`, `U′`, `J`, or the mean amplitude of the group's bonds.
    pub value: f64,
    /// The step `h` used.
    pub step: f64,
    /// Central difference at `h`.
    pub coarse: f64,
    /// Central difference at `h/2`.
    pub fine: f64,
    /// Richardson's combination `S`, energy per site per unit parameter.
    pub derivative: f64,
    /// The stated error `σ` of `S`: truncation estimate plus solver noise.
    pub derivative_error: f64,
    /// The solver-noise part of [`Sensitivity::derivative_error`].
    pub noise: f64,
    /// For DMFT, `|S − hellmann_feynman|`, included in
    /// [`Sensitivity::derivative_error`]; zero for exact diagonalisation,
    /// where the two agree to the finite-difference error.
    pub inconsistency: f64,
    /// Second derivative `C` (Richardson combination).
    pub curvature: f64,
    /// The Hellmann–Feynman value: for [`Model::Cluster`], from the exact
    /// ground state, for `U` and for a hopping group of every bond with equal
    /// amplitudes; for [`Model::Bethe`], the central run's `⟨n↑n↓⟩` and
    /// `E_kin/t`, which an exact lattice solver's derivatives would equal;
    /// for [`run_kanamori`], from the exact ground state for every parameter.
    pub hellmann_feynman: Option<f64>,
    /// `δp`, Hartree.
    pub uncertainty: f64,
    /// Where `δp` comes from.
    pub source: String,
    /// `c_p = (|S| + σ) δp + ½|C| δp²`, Hartree per site.
    pub contribution: f64,
}

/// The downfolding term and how it was obtained.
#[derive(Debug, Clone, PartialEq)]
pub struct Downfolding {
    /// Ground-state energy per site at the reported parameters, Hartree.
    pub energy_per_site: f64,
    /// Sites of the cluster; one for the Bethe lattice (per site is per cell).
    pub sites: usize,
    /// One entry per parameter, in input order.
    pub sensitivities: Vec<Sensitivity>,
    /// How the contributions were combined.
    pub combination: Combination,
    /// Solver runs made.
    pub solves: usize,
    /// What a reader of the term should know: imprecise derivatives,
    /// nonlinear parameters, disagreement with Hellmann–Feynman, missing noise.
    pub warnings: Vec<String>,
    /// The term, Hartree per site.
    pub term: ErrorTerm,
}

/// One solver run: energy per site, its uncertainty bound (`None` when the
/// solver gives none, as DMFT does), the ground-state degeneracy.
struct Point {
    energy: f64,
    bound: Option<f64>,
    degeneracy: usize,
}

/// A parameter value moved by a shift.
#[derive(Clone, Copy)]
enum Shift {
    Hopping(f64),
    OnSite(f64),
    InterOrbital(f64),
    Exchange(f64),
}

/// What is differentiated: a model of [`run`], or the Kanamori cluster of
/// [`run_kanamori`].
enum Target<'a> {
    OneBand(&'a Model),
    Kanamori {
        model: &'a kanamori::Model,
        filling: Filling,
    },
}

fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: format!("materials.downfolding.{field}"),
        message: message.into(),
    }
}

fn unsupported(what: impl Into<String>, hint: impl Into<String>) -> QError {
    QError::Unsupported {
        what: what.into(),
        hint: Some(hint.into()),
    }
}

impl Model {
    fn scale(&self) -> f64 {
        match self {
            Self::Cluster { cluster, .. } => cluster
                .bonds
                .iter()
                .fold(cluster.u.abs(), |m, b| m.max(b.t.abs())),
            Self::Bethe {
                half_bandwidth,
                settings,
            } => (0.5 * half_bandwidth).max(settings.u.abs()),
        }
    }

    fn sites(&self) -> usize {
        match self {
            Self::Cluster { cluster, .. } => cluster.sites,
            Self::Bethe { .. } => 1,
        }
    }

    fn validate(&self) -> Result<()> {
        match self {
            Self::Cluster { cluster, filling } => {
                cluster.validate()?;
                cluster.check_filling(*filling)
            }
            Self::Bethe {
                half_bandwidth,
                settings,
            } => {
                Lattice::Bethe {
                    half_bandwidth: *half_bandwidth,
                }
                .validate()?;
                let tolerance = 1e-12 * (1.0 + settings.u.abs());
                let off = (settings.mu - 0.5 * settings.u).abs();
                if off.is_nan() || off > tolerance {
                    return Err(unsupported(
                        format!(
                            "DMFT sensitivity at μ = {} with U = {}",
                            settings.mu, settings.u
                        ),
                        "only half filling, μ = U/2, is differentiated: at fixed μ away from it the filling moves with the parameter, and the energy at fixed filling would need a μ search",
                    ));
                }
                Ok(())
            }
        }
    }

    /// The value of a parameter.
    fn value(&self, parameter: &Parameter) -> f64 {
        match (self, parameter) {
            (Self::Cluster { cluster, .. }, Parameter::Hopping { bonds }) => {
                bonds.iter().map(|&b| cluster.bonds[b].t).sum::<f64>() / bonds.len() as f64
            }
            (Self::Bethe { half_bandwidth, .. }, Parameter::Hopping { .. }) => 0.5 * half_bandwidth,
            (Self::Cluster { cluster, .. }, _) => cluster.u,
            (Self::Bethe { settings, .. }, _) => settings.u,
        }
    }
}

impl Target<'_> {
    fn scale(&self) -> f64 {
        match self {
            Self::OneBand(model) => model.scale(),
            Self::Kanamori { model, .. } => model
                .bonds
                .iter()
                .map(|b| b.t)
                .chain([model.u, model.u_prime, model.j])
                .fold(0.0_f64, |m, x| m.max(x.abs())),
        }
    }

    fn sites(&self) -> usize {
        match self {
            Self::OneBand(model) => model.sites(),
            Self::Kanamori { model, .. } => model.sites,
        }
    }

    fn validate(&self) -> Result<()> {
        match self {
            Self::OneBand(model) => model.validate(),
            Self::Kanamori { model, filling } => {
                model.validate()?;
                let n = model.total_orbitals();
                if filling.up > n || filling.down > n {
                    return Err(invalid(
                        "filling",
                        format!(
                            "({}, {}) electrons do not fit in {n} orbitals",
                            filling.up, filling.down
                        ),
                    ));
                }
                Ok(())
            }
        }
    }

    fn value(&self, parameter: &Parameter) -> f64 {
        match (self, parameter) {
            (Self::OneBand(model), _) => model.value(parameter),
            (Self::Kanamori { model, .. }, Parameter::Hopping { bonds }) => {
                bonds.iter().map(|&b| model.bonds[b].t).sum::<f64>() / bonds.len() as f64
            }
            (Self::Kanamori { model, .. }, Parameter::OnSite) => model.u,
            (Self::Kanamori { model, .. }, Parameter::InterOrbital) => model.u_prime,
            (Self::Kanamori { model, .. }, Parameter::Exchange) => model.j,
        }
    }

    /// Bonds a hopping parameter may name, `None` for the Bethe lattice.
    fn bond_count(&self) -> Option<usize> {
        match self {
            Self::OneBand(Model::Cluster { cluster, .. }) => Some(cluster.bonds.len()),
            Self::OneBand(Model::Bethe { .. }) => None,
            Self::Kanamori { model, .. } => Some(model.bonds.len()),
        }
    }
}

/// The uncertainty and step of one parameter.
fn check_numbers(p: &Uncertain) -> Result<()> {
    if !(p.uncertainty.is_finite() && p.uncertainty >= 0.0) {
        return Err(invalid(
            "uncertainty",
            format!(
                "{}: δp = {} must be finite and nonnegative",
                p.name, p.uncertainty
            ),
        ));
    }
    if let Some(h) = p.step
        && !(h.is_finite() && h > 0.0)
    {
        return Err(invalid(
            "step",
            format!("{}: the step {h} must be finite and positive", p.name),
        ));
    }
    Ok(())
}

/// The bonds of a cluster's hopping parameter: at least one, each existing
/// and in no other parameter.
fn check_bonds(
    p: &Uncertain,
    bonds: &[usize],
    count: usize,
    seen: &mut std::collections::BTreeSet<usize>,
) -> Result<()> {
    if bonds.is_empty() {
        return Err(invalid(
            "parameters",
            format!(
                "{}: a hopping parameter of a cluster names at least one bond",
                p.name
            ),
        ));
    }
    for &b in bonds {
        if b >= count {
            return Err(invalid(
                "parameters",
                format!(
                    "{}: bond {b} does not exist; the cluster has {count}",
                    p.name
                ),
            ));
        }
        if !seen.insert(b) {
            return Err(invalid(
                "parameters",
                format!("{}: bond {b} belongs to two hopping parameters", p.name),
            ));
        }
    }
    Ok(())
}

fn check_parameters(target: &Target<'_>, parameters: &[Uncertain]) -> Result<()> {
    if parameters.is_empty() || parameters.len() > MAX_PARAMETERS {
        return Err(invalid(
            "parameters",
            format!(
                "{} parameters; between one and {MAX_PARAMETERS} are accepted (each costs four solver runs)",
                parameters.len()
            ),
        ));
    }
    let mut seen_bonds = std::collections::BTreeSet::new();
    // The parameters that may appear once: U, U′, J and the Bethe hopping.
    let mut seen = std::collections::BTreeSet::new();
    for p in parameters {
        check_numbers(p)?;
        let symbol = match &p.parameter {
            Parameter::OnSite => "U",
            Parameter::InterOrbital => "U′",
            Parameter::Exchange => "J",
            Parameter::Hopping { .. } => "t",
        };
        match (&p.parameter, target) {
            (Parameter::InterOrbital | Parameter::Exchange, Target::OneBand(_)) => {
                return Err(unsupported(
                    format!("the sensitivity to {symbol} ({})", p.name),
                    "the model solvers of run (exact diagonalisation of a one-band Hubbard cluster, single-site DMFT) are one-band and have no inter-orbital interaction; a multi-orbital model needs a multi-orbital solver: run_kanamori, exact diagonalisation of a Hubbard-Kanamori cluster",
                ));
            }
            (Parameter::InterOrbital | Parameter::Exchange, Target::Kanamori { model, .. })
                if model.orbitals == 1 =>
            {
                return Err(invalid(
                    "parameters",
                    format!(
                        "{}: a model of one orbital per site has no {symbol} to differentiate",
                        p.name
                    ),
                ));
            }
            (Parameter::Hopping { bonds }, _) => match target.bond_count() {
                Some(count) => check_bonds(p, bonds, count, &mut seen_bonds)?,
                None if !bonds.is_empty() => {
                    return Err(invalid(
                        "parameters",
                        format!(
                            "{}: the Bethe lattice has one hopping t = D/2 and takes no bond list",
                            p.name
                        ),
                    ));
                }
                None => {
                    if !seen.insert(symbol) {
                        return Err(invalid("parameters", "t is listed twice"));
                    }
                }
            },
            _ => {
                if !seen.insert(symbol) {
                    return Err(invalid("parameters", format!("{symbol} is listed twice")));
                }
            }
        }
    }
    Ok(())
}

/// The per-site point of an exact Kanamori ground state.
fn kanamori_point(exact: &kanamori::Exact, sites: usize) -> Point {
    let n = sites as f64;
    Point {
        energy: exact.energy / n,
        bound: Some(exact.residual / n),
        degeneracy: exact.degeneracy,
    }
}

/// The per-site point of an exact ground state.
fn point(exact: &ed::Exact, sites: usize) -> Point {
    let n = sites as f64;
    Point {
        energy: exact.energy / n,
        bound: Some(exact.residual / n),
        degeneracy: exact.degeneracy,
    }
}

/// Solve the model with one parameter shifted. `start` is the converged DMFT
/// bath of the central run.
fn solve(
    ctx: &Ctx,
    target: &Target<'_>,
    parameter: &Parameter,
    shift: Option<Shift>,
    start: Option<&dmft::Dmft>,
) -> Result<(Point, Option<dmft::Dmft>)> {
    ctx.check_cancelled()?;
    let model = match target {
        Target::OneBand(model) => *model,
        Target::Kanamori { model, filling } => {
            let mut m = (*model).clone();
            match (shift, parameter) {
                (Some(Shift::Hopping(h)), Parameter::Hopping { bonds }) => {
                    for &b in bonds {
                        m.bonds[b].t += h;
                    }
                }
                (Some(Shift::OnSite(h)), _) => m.u += h,
                (Some(Shift::InterOrbital(h)), _) => m.u_prime += h,
                (Some(Shift::Exchange(h)), _) => m.j += h,
                _ => {}
            }
            let exact = kanamori::run(ctx, &m, *filling)?;
            return Ok((kanamori_point(&exact, m.sites), None));
        }
    };
    match model {
        Model::Cluster { cluster, filling } => {
            let mut c = cluster.clone();
            match (shift, parameter) {
                (Some(Shift::Hopping(h)), Parameter::Hopping { bonds }) => {
                    for &b in bonds {
                        c.bonds[b].t += h;
                    }
                }
                (Some(Shift::OnSite(h)), _) => c.u += h,
                _ => {}
            }
            let exact = ed::run(ctx, &c, *filling)?;
            Ok((point(&exact, c.sites), None))
        }
        Model::Bethe {
            half_bandwidth,
            settings,
        } => {
            let mut d = *half_bandwidth;
            let mut s = settings.clone();
            match shift {
                Some(Shift::Hopping(h)) => d += 2.0 * h,
                Some(Shift::OnSite(h)) => {
                    s.u += h;
                    s.mu = 0.5 * s.u;
                }
                Some(Shift::InterOrbital(_) | Shift::Exchange(_)) | None => {}
            }
            if let Some(base) = start {
                s.initial_bath = Some(base.bath.clone());
            }
            let lattice = Lattice::Bethe { half_bandwidth: d };
            let result = dmft::run(ctx, &lattice, &s)?;
            if !result.converged {
                return Err(QError::Numeric {
                    operation: "materials/downfolding DMFT".into(),
                    message: format!(
                        "DMFT at D = {d}, U = {} did not converge in {} iterations (last change {:e}); a derivative of an unconverged energy is refused",
                        s.u,
                        result.cost.iterations,
                        result.history.last().copied().unwrap_or(f64::NAN)
                    ),
                });
            }
            Ok((
                Point {
                    energy: result.energy_per_site,
                    bound: None,
                    degeneracy: result.degeneracy,
                },
                Some(result),
            ))
        }
    }
}

/// The Hellmann–Feynman derivative from the exact central ground state of a
/// cluster.
fn hellmann_feynman(model: &Model, parameter: &Parameter, central: &ed::Exact) -> Option<f64> {
    let Model::Cluster { cluster, .. } = model else {
        return None;
    };
    let n = cluster.sites as f64;
    match parameter {
        Parameter::OnSite => Some(central.double_occupancy),
        Parameter::Hopping { bonds } => {
            let t = cluster.bonds.first()?.t;
            let uniform = bonds.len() == cluster.bonds.len()
                && t != 0.0
                && cluster.bonds.iter().all(|b| b.t.to_bits() == t.to_bits());
            uniform.then(|| central.kinetic / t / n)
        }
        Parameter::InterOrbital | Parameter::Exchange => None,
    }
}

/// The Hellmann–Feynman derivative per site from the exact central ground
/// state of a Kanamori cluster.
fn kanamori_hellmann_feynman(
    model: &kanamori::Model,
    parameter: &Parameter,
    central: &kanamori::Exact,
) -> f64 {
    let total = match parameter {
        Parameter::OnSite => central.intra,
        Parameter::InterOrbital => central.inter,
        Parameter::Exchange => central.exchange,
        Parameter::Hopping { bonds } => central.hopping_derivative(model, bonds),
    };
    total / model.sites as f64
}

/// The expectation values of the central DMFT run that an exact lattice
/// solver's derivatives would equal: `⟨n↑n↓⟩` for `U`, `E_kin/t` for `t`.
fn dmft_expectation(model: &Model, parameter: &Parameter, central: &dmft::Dmft) -> Option<f64> {
    let Model::Bethe { half_bandwidth, .. } = model else {
        return None;
    };
    match parameter {
        Parameter::OnSite => Some(central.double_occupancy),
        Parameter::Hopping { .. } if *half_bandwidth > 0.0 => {
            Some(central.kinetic_energy / (0.5 * half_bandwidth))
        }
        _ => None,
    }
}

/// The central solution every stencil is built around.
struct Centre {
    point: Point,
    dmft: Option<dmft::Dmft>,
    exact: Option<ed::Exact>,
    kanamori: Option<kanamori::Exact>,
    /// The DMFT energy uncertainty: the change of the central energy when the
    /// loop is restarted from its own converged bath.
    restart_spread: Option<f64>,
}

/// The four displaced solves `p₀ ± h`, `p₀ ± h/2`, refused when the
/// ground-state degeneracy changes across them.
fn stencil(
    ctx: &Ctx,
    target: &Target<'_>,
    p: &Uncertain,
    centre: &Centre,
    h: f64,
    solves: &mut usize,
) -> Result<Vec<Point>> {
    let shift = |x: f64| match p.parameter {
        Parameter::Hopping { .. } => Shift::Hopping(x),
        Parameter::OnSite => Shift::OnSite(x),
        Parameter::InterOrbital => Shift::InterOrbital(x),
        Parameter::Exchange => Shift::Exchange(x),
    };
    let mut points = Vec::with_capacity(4);
    for x in [h, -h, 0.5 * h, -0.5 * h] {
        let (point, _) = solve(
            ctx,
            target,
            &p.parameter,
            Some(shift(x)),
            centre.dmft.as_ref(),
        )?;
        points.push(point);
        *solves += 1;
        ctx.progress(Some(*solves as u64), None, None);
    }
    if points
        .iter()
        .any(|q| q.degeneracy != centre.point.degeneracy)
    {
        return Err(unsupported(
            format!(
                "the sensitivity to {} at step {h:e}: the ground-state degeneracy changes across the stencil ({} at the centre, {:?} at ±h, ±h/2)",
                p.name,
                centre.point.degeneracy,
                points.iter().map(|q| q.degeneracy).collect::<Vec<_>>()
            ),
            "a level crossing lies within the step and the energy is not differentiable there; state a smaller step, or move the parameters off the crossing",
        ));
    }
    Ok(points)
}

/// The sensitivity of the energy to one parameter, its error and its
/// contribution to the term.
fn differentiate(
    ctx: &Ctx,
    target: &Target<'_>,
    p: &Uncertain,
    centre: &Centre,
    default_step: f64,
    solves: &mut usize,
    warnings: &mut Vec<String>,
) -> Result<Sensitivity> {
    let h = p.step.unwrap_or(default_step);
    let points = stencil(ctx, target, p, centre, h, solves)?;
    let e0 = centre.point.energy;
    let [ph, mh, ph2, mh2] = [0, 1, 2, 3].map(|i| points[i].energy);
    let coarse = (ph - mh) / (2.0 * h);
    let fine = (ph2 - mh2) / h;
    let derivative = (4.0 * fine - coarse) / 3.0;
    let truncation = (fine - coarse).abs() / 3.0;
    let b: Vec<f64> = points
        .iter()
        .map(|q| q.bound.or(centre.restart_spread).unwrap_or(0.0))
        .collect();
    let noise = {
        let n1 = (b[0] + b[1]) / (2.0 * h);
        let n2 = (b[2] + b[3]) / h;
        (4.0 * n2 + n1) / 3.0
    };
    // For DMFT the expectation value an exact solver's derivative would
    // equal is computed on the same central run; with a discrete bath the
    // two differ, and the difference is a property of the solver, so it
    // is added to the derivative's error.
    let expectation = match target {
        Target::OneBand(model) => centre
            .dmft
            .as_ref()
            .and_then(|c| dmft_expectation(model, &p.parameter, c)),
        Target::Kanamori { .. } => None,
    };
    let inconsistency = expectation.map_or(0.0, |x| (x - derivative).abs());
    let derivative_error = truncation + noise + inconsistency;
    let c1 = (ph - 2.0 * e0 + mh) / (h * h);
    let c2 = (ph2 - 2.0 * e0 + mh2) / (0.25 * h * h);
    let curvature = (4.0 * c2 - c1) / 3.0;
    let dp = p.uncertainty;
    let linear = (derivative.abs() + derivative_error) * dp;
    let second = 0.5 * curvature.abs() * dp * dp;
    let contribution = linear + second;
    if !(contribution.is_finite() && derivative.is_finite()) {
        return Err(QError::Numeric {
            operation: "materials/downfolding".into(),
            message: format!("the sensitivity to {} is not finite", p.name),
        });
    }
    let exact_reference = match target {
        Target::OneBand(model) => centre
            .exact
            .as_ref()
            .and_then(|c| hellmann_feynman(model, &p.parameter, c)),
        Target::Kanamori { model, .. } => centre
            .kanamori
            .as_ref()
            .map(|c| kanamori_hellmann_feynman(model, &p.parameter, c)),
    };
    let sensitivity = Sensitivity {
        name: p.name.clone(),
        parameter: p.parameter.clone(),
        value: target.value(&p.parameter),
        step: h,
        coarse,
        fine,
        derivative,
        derivative_error,
        noise,
        inconsistency,
        curvature,
        hellmann_feynman: exact_reference.or(expectation),
        uncertainty: dp,
        source: p.source.clone(),
        contribution,
    };
    flag(
        &sensitivity,
        linear,
        second,
        exact_reference.is_some(),
        target.scale(),
        warnings,
    );
    Ok(sensitivity)
}

/// The warnings one sensitivity calls for: an imprecise derivative, a
/// parameter error outside the linear regime, a DMFT derivative far from its
/// Hellmann–Feynman value, an exact-diagonalisation derivative outside its
/// stated error of the Hellmann–Feynman value.
fn flag(
    s: &Sensitivity,
    linear: f64,
    second: f64,
    exact: bool,
    scale: f64,
    warnings: &mut Vec<String>,
) {
    let (name, derivative, error, dp) = (&s.name, s.derivative, s.derivative_error, s.uncertainty);
    if error > PRECISION_FRACTION * derivative.abs() && dp > 0.0 {
        warnings.push(format!(
            "∂E/∂{name} = {derivative:.6e} carries an error {error:.2e}, more than {PRECISION_FRACTION} of itself: the step {:e} is too large for the curvature or too small for the solver's noise",
            s.step
        ));
    }
    if second > LINEARITY_FRACTION * linear && dp > 0.0 {
        warnings.push(format!(
            "{name}: the second-order part {second:.2e} Ha exceeds {LINEARITY_FRACTION} of the linear part {linear:.2e} Ha; δp = {dp:e} reaches outside the linear regime and the term includes ½|C|δp²"
        ));
    }
    match s.hellmann_feynman {
        Some(x) if !exact && s.inconsistency > PRECISION_FRACTION * derivative.abs() => {
            warnings.push(format!(
                "∂E/∂{name} = {derivative:.6e} of the DMFT energy differs from the expectation value {x:.6e} an exact solver's derivative would equal, by more than {PRECISION_FRACTION} of itself: the discrete bath makes the DMFT energy inconsistent with Hellmann–Feynman; more bath sites reduce it"
            ));
        }
        Some(hf) if exact && (hf - derivative).abs() > error + 1e-9 * scale.max(1.0) => {
            warnings.push(format!(
                "∂E/∂{name} by finite differences, {derivative:.10e}, differs from the Hellmann–Feynman value {hf:.10e} by more than its stated error {error:.2e}"
            ));
        }
        _ => {}
    }
}

/// The downfolding term of `model` for the parameter uncertainties
/// `parameters`, combined by `combination`.
///
/// # Errors
/// [`QError::InvalidInput`] for a malformed model, no parameters or more than
/// [`MAX_PARAMETERS`], a negative or nonfinite uncertainty or step, a bond
/// index out of range or in two parameters, or a parameter listed twice;
/// [`QError::Unsupported`] for `U′` or `J` (one-band solvers; see
/// [`run_kanamori`]), DMFT away from half filling,
/// [`Combination::WorstCase`], a level crossing inside the stencil, and the
/// solvers' own ceilings; [`QError::Numeric`] for an unconverged DMFT run or
/// a nonfinite result; [`QError::MemoryExceeded`] and [`QError::Cancelled`]
/// from the solvers.
pub fn run(
    ctx: &Ctx,
    model: &Model,
    parameters: &[Uncertain],
    combination: Combination,
) -> Result<Downfolding> {
    evaluate(ctx, &Target::OneBand(model), parameters, combination)
}

/// The downfolding term of a multi-orbital Hubbard–Kanamori cluster in the
/// sector `filling`, solved by exact diagonalisation
/// ([`qemicore_wannier::kanamori::run`]), for the uncertainties of its
/// hoppings, `U`, `U′` and `J`, combined by `combination`. Energies per site.
///
/// # Errors
/// As [`run`], with `U′` and `J` accepted; [`QError::InvalidInput`] for `U′`
/// or `J` of a model with one orbital per site, or a filling that does not
/// fit; the Kanamori solver's ceilings (sixteen orbitals, the sector
/// dimension, memory) as its refusals.
pub fn run_kanamori(
    ctx: &Ctx,
    model: &kanamori::Model,
    filling: Filling,
    parameters: &[Uncertain],
    combination: Combination,
) -> Result<Downfolding> {
    evaluate(
        ctx,
        &Target::Kanamori { model, filling },
        parameters,
        combination,
    )
}

/// The central solution, with the DMFT restart warning when it applies.
fn solve_centre(ctx: &Ctx, target: &Target<'_>, warnings: &mut Vec<String>) -> Result<Centre> {
    // The energy uncertainty of a DMFT point: the change of the central
    // energy when the loop is restarted from its own converged bath.
    let mut restart_spread = None;
    let mut central_kanamori = None;
    let (central, central_dmft, central_exact) = match target {
        Target::Kanamori { model, filling } => {
            let exact = kanamori::run(ctx, model, *filling)?;
            let p = kanamori_point(&exact, model.sites);
            central_kanamori = Some(exact);
            (p, None, None)
        }
        Target::OneBand(Model::Cluster { cluster, filling }) => {
            let exact = ed::run(ctx, cluster, *filling)?;
            (point(&exact, cluster.sites), None, Some(exact))
        }
        Target::OneBand(Model::Bethe { .. }) => {
            let (first, first_dmft) = solve(ctx, target, &Parameter::OnSite, None, None)?;
            let (p, d) = solve(ctx, target, &Parameter::OnSite, None, first_dmft.as_ref())?;
            let spread = (p.energy - first.energy).abs();
            warnings.push(format!(
                "the DMFT loop reports no energy uncertainty; each DMFT energy is assigned the change of the central energy when the loop is restarted from its own converged bath, {spread:.3e} Ha, which measures how far the energy depends on the starting bath and is not a bound"
            ));
            restart_spread = Some(spread);
            (p, d, None)
        }
    };
    let centre = Centre {
        point: central,
        dmft: central_dmft,
        exact: central_exact,
        kanamori: central_kanamori,
        restart_spread,
    };
    Ok(centre)
}

/// The solver, in words, for the term's source.
fn describe(target: &Target<'_>) -> String {
    match target {
        Target::Kanamori { model, filling } => format!(
            "exact diagonalisation of a {}-site, {}-orbital Hubbard-Kanamori cluster ({}) in sector ({}, {})",
            model.sites,
            model.orbitals,
            match model.form {
                kanamori::Form::Full => "full Kanamori form",
                kanamori::Form::DensityDensity => "density-density terms only",
            },
            filling.up,
            filling.down
        ),
        Target::OneBand(Model::Cluster { cluster, filling }) => format!(
            "exact diagonalisation of a {}-site Hubbard cluster in sector ({}, {})",
            cluster.sites, filling.up, filling.down
        ),
        Target::OneBand(Model::Bethe {
            half_bandwidth,
            settings,
        }) => format!(
            "single-site DMFT on the Bethe lattice (D = {half_bandwidth}, {} bath sites, β = {}) at half filling",
            settings.bath_sites, settings.beta
        ),
    }
}

fn evaluate(
    ctx: &Ctx,
    target: &Target<'_>,
    parameters: &[Uncertain],
    combination: Combination,
) -> Result<Downfolding> {
    ctx.check_cancelled()?;
    if combination == Combination::WorstCase {
        return Err(unsupported(
            "the worst-case combination for the downfolding term",
            "the largest single contribution is a diagnosis, not a term; use Linear (correlated errors) or Quadrature (independent ones)",
        ));
    }
    target.validate()?;
    check_parameters(target, parameters)?;
    let scale = target.scale();
    let default_step = DEFAULT_RELATIVE_STEP * if scale > 0.0 { scale } else { 1.0 };

    let mut warnings = Vec::new();
    let centre = solve_centre(ctx, target, &mut warnings)?;
    let mut solves = if centre.dmft.is_some() { 2 } else { 1 };
    let mut sensitivities = Vec::with_capacity(parameters.len());
    for p in parameters {
        sensitivities.push(differentiate(
            ctx,
            target,
            p,
            &centre,
            default_step,
            &mut solves,
            &mut warnings,
        )?);
    }
    let total = match combination {
        Combination::Quadrature => sensitivities
            .iter()
            .fold(0.0, |s, x| s + x.contribution * x.contribution)
            .sqrt(),
        _ => sensitivities.iter().fold(0.0, |s, x| s + x.contribution),
    };
    let mut term = ErrorTerm::symmetric(TermKind::Downfolding, total, ConfidenceBasis::Heuristic);
    let solver = describe(target);
    let parts = sensitivities
        .iter()
        .map(|s| {
            format!(
                "{}: ∂E/∂p = {:.6e} ± {:.1e}, δp = {:e} ({}), c = {:.3e}",
                s.name, s.derivative, s.derivative_error, s.uncertainty, s.source, s.contribution
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    term.source = Some(format!(
        "parameter uncertainties of the downfolded model propagated through {solver} by Richardson-extrapolated central differences, per site, combined {}: {parts}; covers only these parameter errors, not the subspace truncation of the model (downfolding.total), and rests on parameter errors that are measured differences or estimates, not bounds",
        if combination == Combination::Quadrature {
            "in quadrature (independence assumed)"
        } else {
            "linearly"
        }
    ));
    Ok(Downfolding {
        energy_per_site: centre.point.energy,
        sites: target.sites(),
        sensitivities,
        combination,
        solves,
        warnings,
        term,
    })
}

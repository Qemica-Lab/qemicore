//! The cluster–continuum thermodynamic cycles, their standard-state terms, and
//! the convergence of the answer with the number of explicit waters.
//!
//! # The assumption every cycle makes
//!
//! The solute `A` in solution is represented by the cluster `A·Wₙ` in the
//! continuum, the `n` waters having been taken out of the bulk liquid:
//!
//! ```text
//! G_aq(A, 1 M) = G_aq(A·Wₙ, 1 M) − [free energy of the n waters in the liquid]
//! ```
//!
//! That is the quasi-chemical approximation with the inner shell fixed at `n`
//! molecules. The cycles differ only in how the `n` waters are represented.
//!
//! # The monomer cycle
//!
//! The waters are `n` separate molecules of the liquid, each at its actual
//! concentration `[W]` (55.34 mol/L for water at 298.15 K):
//!
//! ```text
//! G_aq(A) = G_aq(A·Wₙ, 1 M) − n G_aq(W, [W])
//! ```
//!
//! With every species' `G_aq(X, c) = G_gas(X, p°) + ΔG°→* + ΔG*_solv(X) +
//! RT ln(c / 1 M)`, where `ΔG*_solv` is the fixed-concentration solvation free
//! energy a continuum model returns and `ΔG°→* = RT ln(1 M/c°)`, `c° = p°/RT`,
//! is the change of the gas standard state to one molar, and with
//! `ΔG*_solv(A) = G_aq(A) − G_gas(A, p°) − ΔG°→*`,
//!
//! ```text
//! ΔG*_solv(A) = ΔG°_bind + ΔG*_solv(A·Wₙ) − n ΔG*_solv(W) − n ΔG°→* − n RT ln[W]
//! ΔG°_bind    = G_gas(A·Wₙ) − G_gas(A) − n G_gas(W)              (at p°)
//! ```
//!
//! From one atmosphere at 298.15 K, `ΔG°→*` = 1.894 kcal/mol and
//! `RT ln 55.34` = 2.378 kcal/mol, so the monomer cycle carries −4.27 kcal/mol
//! per explicit water of pure bookkeeping. Omitting the `RT ln[W]` term — the
//! water treated as a 1 M solute — is the systematic error Bryantsev, Diallo
//! and Goddard (2008) identified in earlier cluster-continuum work.
//!
//! # The water-cluster cycle
//!
//! The waters leave the liquid as one cluster `Wₙ`, whose concentration, all
//! of the liquid counted as `n`-mers, is `[W]/n`:
//!
//! ```text
//! G_aq(A) = G_aq(A·Wₙ, 1 M) − G_aq(Wₙ, [W]/n)
//! ΔG*_solv(A) = ΔG°_bind,cl + ΔG*_solv(A·Wₙ) − ΔG*_solv(Wₙ) − ΔG°→* − RT ln([W]/n)
//! ΔG°_bind,cl = G_gas(A·Wₙ) − G_gas(A) − G_gas(Wₙ)                (at p°)
//! ```
//!
//! For `n = 1` the cluster is the monomer and the cycles are one formula; a
//! test pins it. For `n ≥ 2` they differ by how well the continuum describes
//! a bare water cluster against `n` waters, and the literature disagrees on
//! which to trust: Bryantsev et al. found the cluster cycle the accurate one
//! for H⁺ and Cu²⁺, because hydrogen-bonded clusters of similar size on both
//! sides cancel errors; Itkis et al. (2021) found the cycles some 14 kcal/mol
//! apart for Li⁺ and traced it to the continuum free energies of the water
//! clusters. So both are computed, and their difference is reported as a
//! **model-form error term** rather than resolved by fiat ([`Reported`]).
//!
//! Every term above is computed by [`crate::answers::solution`]'s bookkeeping
//! from the standard state each record declares — nothing is hard-coded, a
//! record at one bar or one molar is converted correctly, and a solvation free
//! energy quoted as `1 atm → 1 M` is recognised as already containing
//! `ΔG°→*`. The terms are returned separately ([`Lines`]) so the total can be
//! read rather than trusted.
//!
//! # Convergence in n
//!
//! The explicit shell is truncated at some `N`, and the answer still moves
//! with `N`. From the sequence `ΔG(n₀ = 0), ΔG(n₁), …, ΔG(N)` (`ΔG(0)` is the
//! continuum alone) the result reports every increment and an estimate of the
//! plateau with an error term, by the rule chosen in [`Extrapolation`]:
//!
//! - [`Extrapolation::LastIncrement`] (default): the estimate is `ΔG(N)` and
//!   the term is `±|ΔG(N) − ΔG(N₋₁)|`. A heuristic bound: it holds when the
//!   increments shrink at least geometrically by half, and it is reported as
//!   `Heuristic` because nothing guarantees that.
//! - [`Extrapolation::Geometric`]: with three or more equally spaced points
//!   whose last two increments have one sign and shrink, `r = δ_N/δ_{N−1}`,
//!   the tail `τ = δ_N r/(1 − r)` (Aitken's Δ²) is added and the term is
//!   `±|τ|`, so the unextrapolated value sits at the interval's edge.
//!   Otherwise it falls back to the last increment and says so.
//!
//! No fitted form is offered: three or four points cannot test a fit's
//! residual, and a function chosen for its plateau would assert the very
//! convergence the term is meant to measure.
//!
//! # Configurations
//!
//! Each `n` may carry several optimised arrangements (from
//! [`super::placement`]). [`Ensemble::Lowest`] (default) uses the lowest free
//! energy in solution; [`Ensemble::Boltzmann`] uses the
//! configurational free energy `−kT ln Σ exp(−G_i/kT)`, the single-minimum
//! assumption's correction (Tomaník, Muchová and Slavíček 2020 build a whole
//! scheme on such ensembles). The Boltzmann shift is carried as an exact
//! constant on the lowest arrangement's error sources: the arrangements share
//! a method, so their errors are taken as the lowest one's.
//!
//! # The workflow steps this consumes
//!
//! For the solute `A` (charge `q`), each `n` in `1 … N`, the water `W` and,
//! for the cluster cycle, each water cluster `Wₙ` (`n ≥ 2`):
//!
//! 1. Optimise `A`, `W` and every candidate `A·Wₙ` and `Wₙ` (in the
//!    continuum, which charged clusters need; candidates from
//!    [`super::placement`], with `W` as the solute for `Wₙ`).
//! 2. Run a frequency calculation at each optimised geometry for the thermal
//!    corrections ([`crate::thermo`]), at one temperature and gas standard
//!    state; refuse or flag candidates with an imaginary mode.
//! 3. Run a gas-phase single point and a continuum single point at each
//!    geometry; their difference is `ΔG*_solv` (fixed concentration), or take
//!    the continuum model's own solvation free energy.
//! 4. Pass each species as a [`Solvated`] record to [`run`]. Hand the result's
//!    [`ClusterContinuum::solvated`] species to [`crate::answers::acidity`] or
//!    [`crate::answers::redox`] with a named proton or electrode reference
//!    from [`crate::answers::references`].

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Combination, ConfidenceBasis, TermKind};
use qemicore_common::units::Energy;
use qemicore_uq::propagate::{Propagated, Quantity, Source, linear};

use crate::answers::solution::{Solvated, Solvation, SolvationConvention};
use crate::answers::{StandardState, State, Warning, common_temperature, invalid, kt};

/// The molarity of liquid water at 298.15 K, mol/L: `ρ/M` = 997.05 g/L over
/// 18.015 g/mol. It is temperature-dependent (about 55.5 mol/L at 0 °C,
/// 53.2 at 100 °C); set [`Settings::solvent_molarity`] for another
/// temperature or another solvent.
pub const WATER_MOLARITY: f64 = 55.34;

/// Last-increment size above which the shell is flagged as not converged in
/// `n`, kcal/mol: chemical accuracy. A warning only; it changes no number.
pub const CONVERGENCE_TOLERANCE_KCAL: f64 = 1.0;

/// How several arrangements of one cluster are combined.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Ensemble {
    /// The lowest free energy in solution.
    #[default]
    Lowest,
    /// `−kT ln Σ exp(−G_i/kT)` over the arrangements.
    Boltzmann,
}

/// Which cycle's value is reported at each `n`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Reported {
    /// The monomer cycle, with an asymmetric term reaching the cluster cycle.
    Monomer,
    /// The water-cluster cycle, with an asymmetric term reaching the monomer
    /// cycle.
    Cluster,
    /// The mean of the two, `± half` their difference: the choice that takes
    /// no side in a disagreement the literature has not settled.
    #[default]
    Midpoint,
}

/// The rule for the plateau estimate. See the module documentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Extrapolation {
    /// `ΔG(N) ± |ΔG(N) − ΔG(N₋₁)|`.
    #[default]
    LastIncrement,
    /// Aitken's Δ² tail where the increments shrink geometrically.
    Geometric,
}

/// Settings of [`run`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// The solvent's molarity, mol/L.
    pub solvent_molarity: f64,
    /// How arrangements of one cluster are combined.
    pub ensemble: Ensemble,
    /// Which cycle is reported.
    pub reported: Reported,
    /// The plateau rule.
    pub extrapolation: Extrapolation,
    /// Last-increment size flagged as unconverged, Hartree.
    pub convergence_tolerance: f64,
    /// Rule combining distinct error sources.
    pub combination: Combination,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            solvent_molarity: WATER_MOLARITY,
            ensemble: Ensemble::default(),
            reported: Reported::default(),
            extrapolation: Extrapolation::default(),
            convergence_tolerance: Energy::kcal_per_mol(CONVERGENCE_TOLERANCE_KCAL).as_hartree(),
            combination: Combination::Linear,
        }
    }
}

/// The records of one shell size.
#[derive(Debug, Clone, PartialEq)]
pub struct Shell {
    /// Number of explicit solvent molecules, `≥ 1`.
    pub n: u32,
    /// Arrangements of the cluster `A·Wₙ`, at least one.
    pub clusters: Vec<Solvated>,
    /// Arrangements of the solvent cluster `Wₙ`. Empty for `n = 1`, where the
    /// monomer is the cluster; empty for `n ≥ 2` means the cluster cycle is
    /// not available at this `n`.
    pub solvent_clusters: Vec<Solvated>,
}

/// Everything [`run`] needs.
#[derive(Debug, Clone, Copy)]
pub struct Input<'a> {
    /// The bare solute `A` with its continuum solvation free energy: the
    /// `n = 0` point.
    pub solute: &'a Solvated,
    /// One solvent molecule `W`.
    pub solvent: &'a Solvated,
    /// The shells, `n` strictly increasing.
    pub shells: &'a [Shell],
    /// Settings.
    pub settings: Settings,
}

/// The terms one cycle's value is the sum of, Hartree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lines {
    /// `Σ ν G_gas` over the records as given, the bare solute's included: the
    /// gas-phase binding free energy at the records' own standard states.
    pub gas: f64,
    /// `Σ ν ΔG_solv` as given, in each record's own convention.
    pub continuum: f64,
    /// The changes of standard state from each gas record to one molar that
    /// are not already inside a solvation free energy: `−n ΔG°→*` (monomer)
    /// or `−ΔG°→*` (cluster) from one-atmosphere records.
    pub standard_state: f64,
    /// The solvent-concentration terms: `−n RT ln[W]` or `−RT ln([W]/n)`.
    pub concentration: f64,
    /// The configurational shifts of [`Ensemble::Boltzmann`]; zero otherwise.
    pub ensemble: f64,
}

impl Lines {
    /// The sum, which is the cycle's value.
    #[must_use]
    pub fn total(&self) -> f64 {
        self.gas + self.continuum + self.standard_state + self.concentration + self.ensemble
    }
}

/// One cycle evaluated at one `n`.
#[derive(Debug, Clone, PartialEq)]
pub struct CycleValue {
    /// `ΔG*_solv(A)`, fixed-concentration, with the input error sources.
    pub solvation: Propagated,
    /// Its terms.
    pub lines: Lines,
    /// Label of the `A·Wₙ` arrangement used (the lowest one).
    pub cluster: String,
    /// Label of the `Wₙ` arrangement used, on the cluster cycle for `n ≥ 2`.
    pub solvent_cluster: Option<String>,
}

/// Both cycles at one `n`.
#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    /// Number of explicit solvent molecules.
    pub n: u32,
    /// The monomer cycle (for `n = 0`, the continuum alone).
    pub monomer: CycleValue,
    /// The water-cluster cycle, where available. Equal to the monomer cycle
    /// for `n ≤ 1`.
    pub cluster: Option<CycleValue>,
    /// Monomer minus cluster, Hartree, where both exist.
    pub cycle_difference: Option<f64>,
    /// The reported value at this `n`, with the cycle model-form term.
    pub reported: Propagated,
}

/// The cluster–continuum solvation free energy of a solute.
#[derive(Debug, Clone, PartialEq)]
pub struct ClusterContinuum {
    /// Temperature, Kelvin.
    pub temperature: f64,
    /// The solvent molarity used, mol/L.
    pub solvent_molarity: f64,
    /// `n = 0` first, then every shell.
    pub steps: Vec<Step>,
    /// `ΔG(nᵢ) − ΔG(nᵢ₋₁)` of the reported values, Hartree, one per shell.
    pub increments: Vec<f64>,
    /// The plateau rule actually applied (a geometric request may fall back).
    pub extrapolation: Extrapolation,
    /// The n-convergence half-width, Hartree.
    pub convergence_term: f64,
    /// Whether the last increment is within the tolerance.
    pub converged: bool,
    /// The estimate of `ΔG*_solv(A)`, Hartree, fixed concentration, with the
    /// input sources, the cycle term at the last `n` and the convergence term.
    pub estimate: Propagated,
    /// The estimate as a solvation free energy for [`crate::answers`].
    pub solvation: Solvation,
    /// Non-fatal findings.
    pub warnings: Vec<Warning>,
    /// The convention the estimate is stated in, for a report to print.
    pub convention: String,
}

impl ClusterContinuum {
    /// The solute's gas-phase record paired with the cluster–continuum
    /// solvation free energy: the species [`crate::answers::acidity`] and
    /// [`crate::answers::redox`] take.
    #[must_use]
    pub fn solvated(&self, gas: &State) -> Solvated {
        Solvated {
            gas: gas.clone(),
            solvation: self.solvation.clone(),
        }
    }
}

/// The free-energy change of moving an ideal gas from `standard_state` to one
/// mole per litre at `temperature`, Hartree: `ΔG°→* = RT ln(c°/1 M)`
/// computed from the gas constant, not quoted (1.894 kcal/mol from one
/// atmosphere at 298.15 K).
#[must_use]
pub fn standard_state_shift(standard_state: StandardState, temperature: f64) -> f64 {
    -kt(temperature) * standard_state.concentration(temperature).ln()
}

/// `RT ln(c / 1 M)`, Hartree: the free energy of a species at `molarity`
/// relative to one molar (2.378 kcal/mol for water at 55.34 mol/L and
/// 298.15 K).
#[must_use]
pub fn concentration_term(molarity: f64, temperature: f64) -> f64 {
    kt(temperature) * molarity.ln()
}

/// One species' contribution to a cycle.
struct Term<'a> {
    coefficient: f64,
    arrangements: &'a [Solvated],
    molarity: f64,
}

/// The cluster–continuum solvation free energy of `input.solute`.
///
/// # Errors
/// Returns [`qemicore_common::QError::InvalidInput`] for no shells, shell
/// sizes not strictly increasing from one, a shell without arrangements, a
/// solvent cluster given for `n = 1`, a missing solvent cluster where the
/// reported cycle needs one, records at different temperatures or sharing a
/// label, a non-positive molarity or tolerance, or malformed records and
/// solvation free energies; and propagates cancellation.
pub fn run(ctx: &Ctx, input: &Input<'_>) -> Result<ClusterContinuum> {
    ctx.check_cancelled()?;
    let settings = input.settings;
    validate(input)?;
    let temperature = common_temperature(
        "cluster_continuum",
        std::iter::once(&input.solute.gas)
            .chain(std::iter::once(&input.solvent.gas))
            .chain(input.shells.iter().flat_map(|s| {
                s.clusters
                    .iter()
                    .chain(s.solvent_clusters.iter())
                    .map(|x| &x.gas)
            })),
    )?;
    let label = input.solute.gas.label.clone();
    let molarity = settings.solvent_molarity;
    let steps = sequence(ctx, input, &label)?;

    let increments: Vec<f64> = steps
        .windows(2)
        .map(|w| w[1].reported.value - w[0].reported.value)
        .collect();
    let mut warnings = Vec::new();
    let (extrapolation, tail, convergence_term) =
        plateau(&steps, &increments, settings.extrapolation, &mut warnings);
    let last = increments[increments.len() - 1];
    let converged = last.abs() <= settings.convergence_tolerance;
    let final_step = &steps[steps.len() - 1];
    convergence_warnings(&increments, final_step, settings, &mut warnings);

    let mut base = final_step.reported.as_quantity()?;
    if convergence_term > 0.0 {
        base.sources.push(Source {
            id: format!("{label}: cluster-continuum n-convergence"),
            kind: TermKind::Method,
            basis: ConfidenceBasis::Heuristic,
            coverage: None,
            at_upper: convergence_term,
            at_lower: -convergence_term,
        });
    }
    let estimate = linear::run(
        ctx,
        &format!("ΔG*_solv({label}), cluster-continuum"),
        &[(1.0, &base)],
        tail,
        settings.combination,
    )?;
    let solvation = Solvation {
        free_energy: estimate.as_quantity()?,
        convention: SolvationConvention::FixedConcentration,
    };
    Ok(ClusterContinuum {
        temperature,
        solvent_molarity: molarity,
        convention: format!(
            "fixed-concentration solvation free energy (1 M gas -> 1 M solution) at {temperature} \
             K, solvent at {molarity} mol/L, {:?} cycle reported, {extrapolation:?} plateau \
             rule; an intrinsic single-ion value (no surface potential), to be paired with a \
             proton or electrode reference stated in the same convention",
            settings.reported
        ),
        steps,
        increments,
        extrapolation,
        convergence_term,
        converged,
        estimate,
        solvation,
        warnings,
    })
}

/// Both cycles at `n = 0` and at every shell.
fn sequence(ctx: &Ctx, input: &Input<'_>, label: &str) -> Result<Vec<Step>> {
    let settings = input.settings;
    let molarity = settings.solvent_molarity;
    let solvent = std::slice::from_ref(input.solvent);
    let solute = std::slice::from_ref(input.solute);

    let continuum = evaluate(
        ctx,
        input,
        &format!("ΔG*_solv({label}), n = 0"),
        &[Term {
            coefficient: 1.0,
            arrangements: solute,
            molarity: 1.0,
        }],
        false,
    )?;
    let mut steps = vec![Step {
        n: 0,
        reported: continuum.solvation.clone(),
        cluster: Some(continuum.clone()),
        monomer: continuum,
        cycle_difference: Some(0.0),
    }];

    for shell in input.shells {
        ctx.check_cancelled()?;
        let n = f64::from(shell.n);
        let monomer = evaluate(
            ctx,
            input,
            &format!("ΔG*_solv({label}), monomer cycle, n = {}", shell.n),
            &[
                Term {
                    coefficient: 1.0,
                    arrangements: &shell.clusters,
                    molarity: 1.0,
                },
                Term {
                    coefficient: -n,
                    arrangements: solvent,
                    molarity,
                },
            ],
            false,
        )?;
        let cluster = if shell.n == 1 {
            Some(monomer.clone())
        } else if shell.solvent_clusters.is_empty() {
            None
        } else {
            Some(evaluate(
                ctx,
                input,
                &format!("ΔG*_solv({label}), cluster cycle, n = {}", shell.n),
                &[
                    Term {
                        coefficient: 1.0,
                        arrangements: &shell.clusters,
                        molarity: 1.0,
                    },
                    Term {
                        coefficient: -1.0,
                        arrangements: &shell.solvent_clusters,
                        molarity: molarity / n,
                    },
                ],
                true,
            )?)
        };
        let difference = cluster
            .as_ref()
            .map(|c| monomer.solvation.value - c.solvation.value);
        let reported = report(ctx, label, shell.n, &monomer, cluster.as_ref(), settings)?;
        steps.push(Step {
            n: shell.n,
            monomer,
            cluster,
            cycle_difference: difference,
            reported,
        });
    }
    Ok(steps)
}

/// The non-fatal findings about convergence in `n` and cycle agreement.
fn convergence_warnings(
    increments: &[f64],
    final_step: &Step,
    settings: Settings,
    warnings: &mut Vec<Warning>,
) {
    let last = increments[increments.len() - 1];
    if last.abs() > settings.convergence_tolerance {
        warnings.push(Warning {
            code: "CLUSTER_N_NOT_CONVERGED",
            message: format!(
                "the last shell moved ΔG_solv by {:.2} kcal/mol, more than the {:.2} kcal/mol \
                 tolerance; add a water or read the convergence term as the dominant error",
                Energy::hartree(last).as_kcal_per_mol(),
                Energy::hartree(settings.convergence_tolerance).as_kcal_per_mol()
            ),
        });
    }
    if increments.len() >= 2 && last.abs() > increments[increments.len() - 2].abs() {
        warnings.push(Warning {
            code: "CLUSTER_N_INCREMENT_GROWING",
            message: "the last increment is larger than the one before it: the sequence is not \
                      converging, and the convergence term is not a bound"
                .into(),
        });
    }
    if increments.len() == 1 {
        warnings.push(Warning {
            code: "CLUSTER_N_SINGLE_SHELL",
            message: "one shell size only: the convergence term is the whole explicit-shell \
                      effect, an upper estimate rather than a measured increment"
                .into(),
        });
    }
    if final_step
        .cycle_difference
        .is_some_and(|d| d.abs() > settings.convergence_tolerance)
    {
        warnings.push(Warning {
            code: "CLUSTER_CYCLES_DISAGREE",
            message: format!(
                "the monomer and cluster cycles differ by {:.2} kcal/mol at n = {}; the cycle \
                 term carries it",
                Energy::hartree(final_step.cycle_difference.unwrap_or(0.0)).as_kcal_per_mol(),
                final_step.n
            ),
        });
    }
}

fn validate(input: &Input<'_>) -> Result<()> {
    let settings = input.settings;
    let field = "cluster_continuum";
    if !(settings.solvent_molarity.is_finite() && settings.solvent_molarity > 0.0) {
        return Err(invalid(
            field,
            format!(
                "the solvent molarity must be positive and finite, got {} mol/L",
                settings.solvent_molarity
            ),
        ));
    }
    if !(settings.convergence_tolerance.is_finite() && settings.convergence_tolerance > 0.0) {
        return Err(invalid(
            field,
            "the convergence tolerance must be positive and finite".into(),
        ));
    }
    if input.shells.is_empty() {
        return Err(invalid(
            field,
            "no explicit shell was given; with none this is the continuum model alone, and the \
             n-convergence term cannot be estimated"
                .into(),
        ));
    }
    let mut previous = 0;
    for shell in input.shells {
        if shell.n <= previous {
            return Err(invalid(
                field,
                format!(
                    "shell sizes must increase strictly from 1; n = {} follows n = {previous}",
                    shell.n
                ),
            ));
        }
        previous = shell.n;
        if shell.clusters.is_empty() {
            return Err(invalid(
                field,
                format!("the n = {} shell has no cluster record", shell.n),
            ));
        }
        if shell.n == 1 && !shell.solvent_clusters.is_empty() {
            return Err(invalid(
                field,
                "a solvent cluster was given for n = 1, where the cluster is the monomer; give \
                 the monomer as the solvent record instead"
                    .into(),
            ));
        }
        if shell.n >= 2
            && shell.solvent_clusters.is_empty()
            && settings.reported != Reported::Monomer
        {
            return Err(invalid(
                field,
                format!(
                    "the {:?} report needs the solvent cluster W{n} for n = {n}; supply it or \
                     report the monomer cycle",
                    settings.reported,
                    n = shell.n
                ),
            ));
        }
    }
    Ok(())
}

/// One cycle: `Σ ν G_aq(X, c_X) − G_gas(A → 1 M)`.
fn evaluate(
    ctx: &Ctx,
    input: &Input<'_>,
    label: &str,
    terms: &[Term<'_>],
    names_solvent_cluster: bool,
) -> Result<CycleValue> {
    let settings = input.settings;
    let combination = settings.combination;
    let solute_gas = &input.solute.gas;
    let temperature = solute_gas.temperature;
    let mut lines = Lines {
        gas: -solute_gas.gibbs(),
        continuum: 0.0,
        standard_state: -standard_state_shift(solute_gas.standard_state, temperature),
        concentration: 0.0,
        ensemble: 0.0,
    };
    let mut quantities = Vec::with_capacity(terms.len() + 1);
    let mut chosen = Vec::with_capacity(terms.len());
    for term in terms {
        let mut in_solution = Vec::with_capacity(term.arrangements.len());
        for record in term.arrangements {
            in_solution.push(record.in_solution(ctx, term.molarity, combination)?);
        }
        // The lowest arrangement, ties to the first: deterministic.
        let mut best = 0;
        for (i, x) in in_solution.iter().enumerate() {
            if x.free_energy.value < in_solution[best].free_energy.value {
                best = i;
            }
        }
        let lowest = in_solution[best].free_energy.value;
        let shift = match settings.ensemble {
            Ensemble::Lowest => 0.0,
            Ensemble::Boltzmann => {
                let beta = 1.0 / kt(temperature);
                let sum: f64 = in_solution
                    .iter()
                    .map(|x| (-(x.free_energy.value - lowest) * beta).exp())
                    .sum();
                -sum.ln() / beta
            }
        };
        let record = &term.arrangements[best];
        let concentration = concentration_term(term.molarity, temperature);
        lines.gas += term.coefficient * record.gas.gibbs();
        lines.continuum += term.coefficient * record.solvation.free_energy.value;
        lines.standard_state +=
            term.coefficient * (in_solution[best].standard_state_correction - concentration);
        lines.concentration += term.coefficient * concentration;
        lines.ensemble += term.coefficient * shift;
        chosen.push(record.gas.label.clone());
        quantities.push((term.coefficient, in_solution.swap_remove(best).free_energy));
    }
    let solute_at_molar = solute_gas
        .at_standard_state(StandardState::MOLAR)?
        .free_energy();
    quantities.push((-1.0, solute_at_molar));
    let pairs: Vec<(f64, &Quantity)> = quantities.iter().map(|(c, q)| (*c, q)).collect();
    let solvation = linear::run(ctx, label, &pairs, lines.ensemble, combination)?;
    let mut chosen = chosen.into_iter();
    let cluster = chosen.next().unwrap_or_default();
    Ok(CycleValue {
        solvation,
        lines,
        cluster,
        solvent_cluster: if names_solvent_cluster {
            chosen.next()
        } else {
            None
        },
    })
}

/// The reported value at one `n`, with the cycle model-form term.
fn report(
    ctx: &Ctx,
    label: &str,
    n: u32,
    monomer: &CycleValue,
    cluster: Option<&CycleValue>,
    settings: Settings,
) -> Result<Propagated> {
    let name = format!("ΔG*_solv({label}), reported, n = {n}");
    let id = format!("{label}: cluster-continuum cycle (n = {n})");
    let one_sided = |base: &Propagated, reach: f64| -> Result<Quantity> {
        let mut q = base.as_quantity()?;
        if reach != 0.0 {
            q.sources.push(Source {
                id: id.clone(),
                kind: TermKind::Method,
                basis: ConfidenceBasis::Heuristic,
                coverage: None,
                at_upper: reach.max(0.0),
                at_lower: reach.min(0.0),
            });
        }
        Ok(q)
    };
    let quantity = match (settings.reported, cluster) {
        (Reported::Monomer, None) => {
            let mut q = monomer.solvation.as_quantity()?;
            q.omitted.push(format!(
                "{label}: cluster-continuum cycle model form at n = {n} (no solvent-cluster \
                 record, so the cluster cycle was not evaluated)"
            ));
            q
        }
        (Reported::Monomer, Some(c)) => one_sided(
            &monomer.solvation,
            c.solvation.value - monomer.solvation.value,
        )?,
        (Reported::Cluster, Some(c)) => {
            one_sided(&c.solvation, monomer.solvation.value - c.solvation.value)?
        }
        (Reported::Midpoint, Some(c)) => {
            let m = monomer.solvation.as_quantity()?;
            let k = c.solvation.as_quantity()?;
            let mean = linear::run(
                ctx,
                &name,
                &[(0.5, &m), (0.5, &k)],
                0.0,
                settings.combination,
            )?;
            let half = 0.5 * (monomer.solvation.value - c.solvation.value).abs();
            let mut q = mean.as_quantity()?;
            if half > 0.0 {
                q.sources.push(Source {
                    id: id.clone(),
                    kind: TermKind::Method,
                    basis: ConfidenceBasis::Heuristic,
                    coverage: None,
                    at_upper: half,
                    at_lower: -half,
                });
            }
            q
        }
        (_, None) => {
            return Err(invalid(
                "cluster_continuum",
                format!("the cluster cycle is missing at n = {n}"),
            ));
        }
    };
    linear::run(ctx, &name, &[(1.0, &quantity)], 0.0, settings.combination)
}

/// The plateau rule: `(rule applied, tail added, convergence half-width)`.
fn plateau(
    steps: &[Step],
    increments: &[f64],
    requested: Extrapolation,
    warnings: &mut Vec<Warning>,
) -> (Extrapolation, f64, f64) {
    let last = increments[increments.len() - 1];
    if requested == Extrapolation::Geometric {
        let k = steps.len();
        let uniform = k >= 3 && {
            let spacing = steps[1].n - steps[0].n;
            steps.windows(2).all(|w| w[1].n - w[0].n == spacing)
        };
        if uniform {
            let before = increments[increments.len() - 2];
            let ratio = last / before;
            if before != 0.0 && ratio > 0.0 && ratio < 1.0 {
                let tail = last * ratio / (1.0 - ratio);
                return (Extrapolation::Geometric, tail, tail.abs());
            }
        }
        warnings.push(Warning {
            code: "CLUSTER_GEOMETRIC_NOT_APPLICABLE",
            message: "the geometric tail needs three or more equally spaced shell sizes whose \
                      last two increments share a sign and shrink; the last increment was used"
                .into(),
        });
    }
    (Extrapolation::LastIncrement, 0.0, last.abs())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::answers::ATMOSPHERE_PASCAL;
    use crate::answers::acidity::{self, Scheme};
    use crate::answers::references;
    use qemicore_common::schema::error_term::{ErrorTerm, TermKind};

    const KCAL: f64 = 1.0 / 627.509_474_063_1;
    const T: f64 = 298.15;

    /// A gas record with free energy `g` (Hartree) at one atmosphere and no
    /// thermal structure: `G = H − TS` holds trivially.
    fn gas(label: &str, g: f64) -> State {
        State {
            label: label.into(),
            temperature: T,
            standard_state: StandardState::ATMOSPHERE,
            electronic_energy: g,
            zero_point_energy: 0.0,
            enthalpy_correction: 0.0,
            gibbs_correction: 0.0,
            entropy: 0.0,
            rotational_symmetry_number: 1,
            sources: Vec::new(),
            omitted: Vec::new(),
        }
    }

    fn species(label: &str, g: f64, solv_kcal: f64) -> Solvated {
        Solvated {
            gas: gas(label, g),
            solvation: Solvation {
                free_energy: Quantity::exact(format!("ΔG_solv({label})"), solv_kcal * KCAL),
                convention: SolvationConvention::FixedConcentration,
            },
        }
    }

    /// `RT` from SI constants written here, kcal/mol.
    fn rt() -> f64 {
        8.314_462_618 * T / 4184.0
    }

    /// The synthetic system: A⁻, W, A·W, A·W₂, W₂ (energies in Hartree,
    /// solvation free energies in kcal/mol; invented, not a claim about any
    /// species).
    struct System {
        solute: Solvated,
        water: Solvated,
        shells: Vec<Shell>,
    }

    fn system() -> System {
        System {
            solute: species("A", -99.5, -70.0),
            water: species("W", -76.0, -6.3),
            shells: vec![
                Shell {
                    n: 1,
                    clusters: vec![species("A.W", -175.53, -60.0)],
                    solvent_clusters: vec![],
                },
                Shell {
                    n: 2,
                    clusters: vec![species("A.W2", -251.555, -55.0)],
                    solvent_clusters: vec![species("W2", -152.008, -9.5)],
                },
            ],
        }
    }

    fn input(s: &System, settings: Settings) -> Input<'_> {
        Input {
            solute: &s.solute,
            solvent: &s.water,
            shells: &s.shells,
            settings,
        }
    }

    /// The two bookkeeping constants from the gas constant: 1.894 and 2.378
    /// kcal/mol at 298.15 K.
    #[test]
    fn standard_state_and_concentration_terms_from_constants() {
        let shift = standard_state_shift(StandardState::ATMOSPHERE, T) / KCAL;
        let by_hand = rt() * (rt() * 4184.0 / ATMOSPHERE_PASCAL * 1000.0).ln();
        assert!((shift - by_hand).abs() < 1e-6, "{shift} vs {by_hand}");
        assert!((shift - 1.894).abs() < 1e-3);
        let water = concentration_term(WATER_MOLARITY, T) / KCAL;
        assert!((water - rt() * 55.34_f64.ln()).abs() < 1e-6);
        assert!((water - 2.378).abs() < 1e-3);
        assert!(standard_state_shift(StandardState::MOLAR, T).abs() < 1e-18);
        // 55.34 mol/L is the density over the molar mass at 298.15 K.
        assert!((997.05 / 18.015 - WATER_MOLARITY).abs() < 0.01);
    }

    /// Both cycles against their closed forms, term by term.
    #[test]
    fn cycles_match_their_closed_forms() {
        let s = system();
        let r = run(&Ctx::new(), &input(&s, Settings::default())).unwrap();
        let ss = rt() * (rt() * 4184.0 / ATMOSPHERE_PASCAL * 1000.0).ln();
        let lnw = rt() * WATER_MOLARITY.ln();

        // n = 0: the continuum value itself.
        assert!((r.steps[0].reported.value / KCAL + 70.0).abs() < 1e-9);

        // n = 1: one formula for both cycles.
        let bind1 = (-175.53 + 99.5 + 76.0) / KCAL;
        let want1 = bind1 + (-60.0) - (-6.3) - ss - lnw;
        let step1 = &r.steps[1];
        assert!((step1.monomer.solvation.value / KCAL - want1).abs() < 1e-6);
        let c1 = step1.cluster.as_ref().unwrap();
        assert_eq!(
            c1.solvation.value.to_bits(),
            step1.monomer.solvation.value.to_bits()
        );

        // n = 2, monomer: −2ΔG°→* − 2RT ln[W].
        let bind2 = (-251.555 + 99.5 + 2.0 * 76.0) / KCAL;
        let mono2 = bind2 + (-55.0) - 2.0 * (-6.3) - 2.0 * ss - 2.0 * lnw;
        let step2 = &r.steps[2];
        assert!((step2.monomer.solvation.value / KCAL - mono2).abs() < 1e-6);
        let lines = step2.monomer.lines;
        assert!((lines.standard_state / KCAL + 2.0 * ss).abs() < 1e-6);
        assert!((lines.concentration / KCAL + 2.0 * lnw).abs() < 1e-6);
        assert!((lines.total() - step2.monomer.solvation.value).abs() < 1e-12);

        // n = 2, cluster: −ΔG°→* − RT ln([W]/2).
        let bindc = (-251.555 + 99.5 + 152.008) / KCAL;
        let clus2 = bindc + (-55.0) - (-9.5) - ss - rt() * (WATER_MOLARITY / 2.0).ln();
        let c2 = step2.cluster.as_ref().unwrap();
        assert!((c2.solvation.value / KCAL - clus2).abs() < 1e-6);
        assert!((c2.lines.total() - c2.solvation.value).abs() < 1e-12);
        assert_eq!(c2.solvent_cluster.as_deref(), Some("W2"));

        // Midpoint ± half the difference.
        let d = mono2 - clus2;
        assert!((step2.cycle_difference.unwrap() / KCAL - d).abs() < 1e-6);
        assert!((step2.reported.value / KCAL - 0.5 * (mono2 + clus2)).abs() < 1e-6);
        assert!((step2.reported.plus / KCAL - 0.5 * d.abs()).abs() < 1e-6);
        assert!((step2.reported.minus / KCAL - 0.5 * d.abs()).abs() < 1e-6);
    }

    /// The n-convergence term is the last increment, and enters the estimate
    /// with the cycle term at the last n.
    #[test]
    fn last_increment_rule_and_estimate_budget() {
        let s = system();
        let r = run(&Ctx::new(), &input(&s, Settings::default())).unwrap();
        assert_eq!(r.increments.len(), 2);
        let last = r.steps[2].reported.value - r.steps[1].reported.value;
        assert!((r.increments[1] - last).abs() < 1e-15);
        assert!((r.convergence_term - last.abs()).abs() < 1e-15);
        assert_eq!(r.extrapolation, Extrapolation::LastIncrement);
        assert!((r.estimate.value - r.steps[2].reported.value).abs() < 1e-15);
        let half = 0.5 * r.steps[2].cycle_difference.unwrap().abs();
        // Linear combination of the two heuristic terms.
        assert!((r.estimate.plus - (half + last.abs())).abs() < 1e-12);
        assert_eq!(r.estimate.basis, Some(ConfidenceBasis::Heuristic));
        assert_eq!(
            r.solvation.convention,
            SolvationConvention::FixedConcentration
        );
        assert!(r.convention.contains("intrinsic"));
    }

    /// Aitken's tail recovers the limit of an exactly geometric sequence.
    #[test]
    fn geometric_tail_is_exact_for_a_geometric_sequence() {
        // ΔG(n) = L + a r^n with L = −80, a = 10, r = 0.5 (kcal/mol), built
        // by choosing each cluster's gas free energy to hit it on the
        // monomer cycle.
        let (limit, a, ratio): (f64, f64, f64) = (-80.0, 10.0, 0.5);
        let ss = rt() * (rt() * 4184.0 / ATMOSPHERE_PASCAL * 1000.0).ln();
        let lnw = rt() * WATER_MOLARITY.ln();
        let solute = species("A", -99.5, limit + a);
        let water = species("W", -76.0, -6.3);
        let shells: Vec<Shell> = (1..=3_u32)
            .map(|n| {
                let nf = f64::from(n);
                let target = limit + a * ratio.powf(nf);
                // target = (G_c − G_A − nG_W)/KCAL + s_c − n s_W − n ss − n lnw
                let s_c = -50.0;
                let bind = target - s_c + nf * (-6.3) + nf * ss + nf * lnw;
                Shell {
                    n,
                    clusters: vec![species(
                        &format!("A.W{n}"),
                        bind * KCAL - 99.5 - nf * 76.0,
                        s_c,
                    )],
                    solvent_clusters: vec![],
                }
            })
            .collect();
        let settings = Settings {
            reported: Reported::Monomer,
            extrapolation: Extrapolation::Geometric,
            ..Settings::default()
        };
        let r = run(
            &Ctx::new(),
            &Input {
                solute: &solute,
                solvent: &water,
                shells: &shells,
                settings,
            },
        )
        .unwrap();
        assert_eq!(r.extrapolation, Extrapolation::Geometric);
        assert!((r.estimate.value / KCAL - limit).abs() < 1e-8);
        // The tail from n = 3 is δ₃ r/(1 − r) = −a r³ = −1.25 kcal/mol.
        assert!((r.convergence_term / KCAL - a * ratio.powi(3)).abs() < 1e-8);
        // No solvent clusters for n = 2, 3: the cycle term is not estimated,
        // so the budget is incomplete and says so.
        assert!(!r.estimate.is_complete());
        assert!(r.estimate.minus.is_nan());
    }

    /// A geometric request on a non-shrinking sequence falls back and warns.
    #[test]
    fn geometric_request_falls_back_with_a_warning() {
        let settings = Settings {
            extrapolation: Extrapolation::Geometric,
            ..Settings::default()
        };
        // The synthetic system's increments shrink (ratio about 0.79): the
        // tail applies.
        let r = run(&Ctx::new(), &input(&system(), settings)).unwrap();
        let ratio = r.increments[1] / r.increments[0];
        assert!(ratio > 0.0 && ratio < 1.0, "{ratio}");
        assert_eq!(r.extrapolation, Extrapolation::Geometric);
        let tail = r.increments[1] * ratio / (1.0 - ratio);
        assert!((r.estimate.value - r.steps[2].reported.value - tail).abs() < 1e-12);
        assert!((r.convergence_term - tail.abs()).abs() < 1e-15);

        // A more strongly bound A·W₂ makes the last increment the larger one:
        // no geometric tail, the last increment instead, and a warning.
        let mut growing = system();
        growing.shells[1].clusters[0].gas.electronic_energy -= 0.03;
        let r = run(&Ctx::new(), &input(&growing, settings)).unwrap();
        assert!(r.increments[1].abs() > r.increments[0].abs());
        assert_eq!(r.extrapolation, Extrapolation::LastIncrement);
        assert!((r.convergence_term - r.increments[1].abs()).abs() < 1e-15);
        for code in [
            "CLUSTER_GEOMETRIC_NOT_APPLICABLE",
            "CLUSTER_N_INCREMENT_GROWING",
            "CLUSTER_N_NOT_CONVERGED",
        ] {
            assert!(r.warnings.iter().any(|w| w.code == code), "{code}");
        }
    }

    /// A water solvation free energy quoted 1 atm → 1 M gives the same answer
    /// as the fixed-concentration one, because the bookkeeping recognises the
    /// ΔG°→* inside it.
    #[test]
    fn a_gas_to_solution_quote_gives_the_same_answer() {
        let s = system();
        let ctx = Ctx::new();
        let reference = run(&ctx, &input(&s, Settings::default())).unwrap();
        let ss = standard_state_shift(StandardState::ATMOSPHERE, T);
        let mut quoted = system();
        quoted.water.solvation = Solvation {
            free_energy: Quantity::exact("ΔG_solv(W)", -6.3 * KCAL + ss),
            convention: SolvationConvention::GasToSolution {
                pressure: ATMOSPHERE_PASCAL,
                molarity: 1.0,
            },
        };
        let r = run(&ctx, &input(&quoted, Settings::default())).unwrap();
        assert!((r.estimate.value - reference.estimate.value).abs() < 1e-12);
        // The 1.89 moved from the standard-state line into the continuum line.
        let (a, b) = (reference.steps[1].monomer.lines, r.steps[1].monomer.lines);
        assert!((b.standard_state - a.standard_state - ss).abs() < 1e-12);
        assert!((b.continuum - a.continuum + ss).abs() < 1e-12);
    }

    /// Two identical arrangements: the Boltzmann shift is −kT ln 2.
    #[test]
    fn boltzmann_over_identical_arrangements() {
        let mut s = system();
        let twin = species("A.W2'", -251.555, -55.0);
        s.shells[1].clusters.push(twin);
        let settings = Settings {
            ensemble: Ensemble::Boltzmann,
            ..Settings::default()
        };
        let ctx = Ctx::new();
        let lowest = run(&ctx, &input(&system(), Settings::default())).unwrap();
        let r = run(&ctx, &input(&s, settings)).unwrap();
        let shift = -kt(T) * 2.0_f64.ln();
        let m = &r.steps[2].monomer;
        assert!((m.lines.ensemble - shift).abs() < 1e-15);
        assert!(
            (m.solvation.value - lowest.steps[2].monomer.solvation.value - shift).abs() < 1e-12
        );
        assert_eq!(m.cluster, "A.W2");
    }

    /// Shared error sources cancel through the cycle; distinct ones add.
    #[test]
    fn shared_method_errors_cancel_in_the_binding_free_energy() {
        let mut s = system();
        let term = ErrorTerm::symmetric(TermKind::Method, KCAL, ConfidenceBasis::Heuristic);
        for record in std::iter::once(&mut s.solute)
            .chain(std::iter::once(&mut s.water))
            .chain(
                s.shells
                    .iter_mut()
                    .flat_map(|sh| sh.clusters.iter_mut().chain(sh.solvent_clusters.iter_mut())),
            )
        {
            record.gas.sources = vec![Source::from_term("method", &term)];
        }
        let r = run(
            &Ctx::new(),
            &input(
                &s,
                Settings {
                    reported: Reported::Cluster,
                    ..Settings::default()
                },
            ),
        )
        .unwrap();
        // Cluster cycle n = 2: +1 (A·W₂) −1 (A) −1 (W₂): net coefficient −1.
        let c = r.steps[2].cluster.as_ref().unwrap();
        assert!((c.solvation.plus - KCAL).abs() < 1e-12);
        // Monomer cycle n = 2: +1 −1 −2 = −2.
        assert!((r.steps[2].monomer.solvation.plus - 2.0 * KCAL).abs() < 1e-12);
    }

    /// The result enters the pKa relation unchanged: HA → A⁻ + H⁺ with the
    /// base solvated by the cluster–continuum estimate and the proton named.
    #[test]
    fn a_cluster_continuum_base_enters_the_pka_cycle() {
        let ctx = Ctx::new();
        let s = system();
        let r = run(
            &ctx,
            &input(
                &s,
                Settings {
                    reported: Reported::Cluster,
                    ..Settings::default()
                },
            ),
        )
        .unwrap();
        let base = r.solvated(&s.solute.gas);
        let acid = species("HA", -100.05, -8.0);
        let named = references::proton("tissandier1998").unwrap();
        let proton_gas = acidity::proton_gas(T, named.gas_pressure).unwrap();
        let proton = Solvated {
            gas: proton_gas.clone(),
            solvation: Solvation {
                free_energy: Quantity::with_terms(
                    "ΔG_solv(H+)",
                    named.solvation_free_energy,
                    [("proton reference", named.term.clone())],
                ),
                convention: SolvationConvention::FixedConcentration,
            },
        };
        let pka = acidity::run(
            &ctx,
            &acidity::Input {
                scheme: Scheme::Direct {
                    acid: &acid,
                    base: &base,
                    proton: &proton,
                },
                combination: Combination::Linear,
            },
        )
        .unwrap();
        let ss = standard_state_shift(StandardState::ATMOSPHERE, T);
        let g = |x: &State| x.gibbs() + ss;
        let by_hand = (g(&s.solute.gas) + r.estimate.value)
            + (g(&proton_gas) + named.solvation_free_energy)
            - (g(&acid.gas) - 8.0 * KCAL);
        let want = by_hand / (kt(T) * std::f64::consts::LN_10);
        assert!(
            (pka.pka.value - want).abs() < 1e-9,
            "{} vs {want}",
            pka.pka.value
        );
        assert!(
            pka.pka
                .contributions
                .iter()
                .any(|c| c.source.id.contains("n-convergence"))
        );
    }

    #[test]
    fn malformed_inputs_are_refused() {
        let ctx = Ctx::new();
        let s = system();
        let none = Input {
            shells: &[],
            ..input(&s, Settings::default())
        };
        assert!(run(&ctx, &none).is_err());

        let mut unordered = system();
        unordered.shells.swap(0, 1);
        assert!(run(&ctx, &input(&unordered, Settings::default())).is_err());

        let mut missing = system();
        missing.shells[1].solvent_clusters.clear();
        assert!(run(&ctx, &input(&missing, Settings::default())).is_err());
        let monomer = Settings {
            reported: Reported::Monomer,
            ..Settings::default()
        };
        let r = run(&ctx, &input(&missing, monomer)).unwrap();
        assert!(!r.estimate.is_complete());

        let mut hot = system();
        hot.water.gas.temperature = 310.0;
        assert!(run(&ctx, &input(&hot, Settings::default())).is_err());

        let mut twice = system();
        twice.shells[1].solvent_clusters[0].gas.label = "W".into();
        assert!(run(&ctx, &input(&twice, Settings::default())).is_err());

        let mut monomer_cluster = system();
        monomer_cluster.shells[0]
            .solvent_clusters
            .push(species("W1", -76.0, -6.3));
        assert!(run(&ctx, &input(&monomer_cluster, Settings::default())).is_err());

        let bad = Settings {
            solvent_molarity: 0.0,
            ..Settings::default()
        };
        assert!(run(&ctx, &input(&s, bad)).is_err());
    }
}

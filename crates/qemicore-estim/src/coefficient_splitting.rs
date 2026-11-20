//! Coefficient splitting: one Pauli string measured by several settings,
//! its coefficient divided among them to lower the variance of an energy.
//!
//! # What is split
//!
//! The grouped estimator of [`crate::pauli_estimation`] puts each string of
//! an observable `O = Σ_k c_k P_k` in exactly one group. A string that is
//! compatible with several groups can be read from the shots of each of
//! them, and nothing forces its whole coefficient onto one:
//!
//! ```text
//! c_k = Σ_{g ∋ k} c_k^(g),        O_g = Σ_{k ∈ g} c_k^(g) P_k,        O = Σ_g O_g.
//! ```
//!
//! The estimate is still the sum over groups of the sample means of `O_g`,
//! and it is unbiased for every choice of the shares, because the shares of
//! a string sum to its coefficient. Its variance is not the same for every
//! choice: with a fraction `f_g` of the shots on group `g`,
//!
//! ```text
//! N·Var(Ô) = Σ_g σ_g² / f_g,      σ_g² = Σ_{j,k ∈ g} c_j^(g) c_k^(g) Cov(P_j, P_k),
//! ```
//!
//! and the covariances inside a group let a share of one string cancel the
//! fluctuation of another. This module chooses the shares and the fractions
//! that minimise that expression for a state that is known classically — a
//! *proxy* for the state that will be measured.
//!
//! # The groups
//!
//! The sorted-insertion partition of [`crate::grouping`] is extended to
//! overlapping groups ([`Overlap`]): each group, in the order it was opened,
//! admits further strings that are compatible with every member it has by
//! then. The candidates are the strings of the groups opened before it, in
//! the order those groups hold them ([`Overlap::Earlier`], the construction
//! of Yen, Ganeshram and Izmaylov). Strings of later groups need not be
//! offered: the sorted insertion put each string in the first group that
//! admitted it, so every group opened before a string's own refused it
//! when it had fewer members than it has now. A group's circuit is rebuilt
//! for its enlarged membership, and every member's image under it is
//! re-derived by conjugation before the plan is returned.
//!
//! # The optimisation
//!
//! The objective `J(c, f) = Σ_g σ_g²(c)/f_g` is convex in the shares for
//! fixed fractions and is minimised over the fractions, for fixed shares,
//! by `f_g ∝ σ_g`, where it equals `(Σ_g σ_g)²`. The two are alternated.
//! One sweep visits every shared string once and replaces its shares by
//! the exact minimiser of `J` with every other share held: for string `k`
//! with shares `x_g` in the groups `g ∋ k`,
//!
//! ```text
//! x_g = (μ f_g − b_g)/v_k,    b_g = Σ_{j ∈ g, j ≠ k} c_j^(g) Cov(P_k, P_j),
//! μ = (c_k v_k + Σ_g b_g) / Σ_g f_g,       v_k = Var(P_k),
//! ```
//!
//! the stationary point of the Lagrangian of `Σ_g (v_k x_g² + 2 b_g x_g)/f_g`
//! under `Σ_g x_g = c_k`. Then the fractions are reset to `f_g ∝ σ_g`. Each
//! of the two steps minimises `J` over its own block, so `J` never rises;
//! the sweeps stop when it falls by less than [`Options::tolerance`] of
//! itself. Yen et al. solve the linear system of all shares at once between
//! reallocations; the block-coordinate sweep here reaches the same
//! stationary points without forming that system.
//!
//! `Cov(P_k, P_j)` is never tabulated. In a group's measurement basis the
//! partial observable is a function `v_g(b)` of the outcome, and
//! `Σ_j c_j Cov(P_k, P_j)` is the covariance of `P_k`'s reading with
//! `v_g(b)` under the proxy's outcome distribution: one pass over the
//! outcomes a string and group, and one table of outcomes a group.
//!
//! # The proxy, and what is promised
//!
//! The shares are optimal for the proxy, not for the state measured. The
//! estimate is unbiased whatever the proxy; only its variance depends on
//! how good the proxy is, and [`variance_factor`] evaluates it for any
//! state. A proxy can hide a variance entirely — a Hartree–Fock determinant
//! gives every `Z` string variance zero — and an allocation that follows it
//! would starve a group. [`Options::regularisation`] `η` mixes the proxy's
//! covariance with that of the maximally mixed state, which is the
//! identity: `C = (1 − η) C_proxy + η·1`. With `η > 0` every group that
//! carries a coefficient has a positive variance and a positive fraction.
//! With `η = 0` a group of zero proxy variance is refused, not starved.
//!
//! A share is not confined to `[0, c_k]`: shares of opposite sign in two
//! groups are allowed and are sometimes optimal. The half-ranges of the
//! parts, and with them the Hoeffding count of
//! [`crate::pauli_estimation::sample_complexity`], can therefore be larger
//! than for the partition; the split is aimed at the variance, not at the
//! worst-case bound.
//!
//! # Determinism
//!
//! The optimisation is serial and uses no random number; the plan is a
//! function of the observable, the proxy and the options.

use std::collections::BTreeMap;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::PauliString;
use qemicore_sim::statevector::Statevector;
use qemicore_tensor::workspace::Reservation;

use crate::clifford;
use crate::grouping::{self, Commutation, Coverage, Group};
use crate::measure;
use crate::observable::Observable;
use crate::pauli_estimation::{self, Part, Plan};

/// Largest regularisation: at one the proxy is ignored altogether.
pub const MAX_REGULARISATION: f64 = 1.0;

/// How far the shares of one string may sum from its coefficient, relative
/// to the coefficient's magnitude, before the plan is refused.
pub const SHARE_TOLERANCE: f64 = 1e-12;

/// A string whose variance under the regularised proxy is at or below this
/// is not re-split: the minimiser of its shares divides by that variance.
pub const VARIANCE_FLOOR: f64 = 1e-8;

/// Which strings a group is offered beyond its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Overlap {
    /// None: the partition of [`crate::grouping`]. Nothing is shared, so
    /// only the fractions are optimised.
    None,
    /// The strings of the groups opened before it, in the order those
    /// groups hold them.
    #[default]
    Earlier,
}

/// How to split.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// The compatibility relation of the groups.
    pub grouping: grouping::Options,
    /// How the groups are made to overlap.
    pub overlap: Overlap,
    /// `η`: the weight of the maximally mixed state's covariance beside
    /// the proxy's, in `[0, 1]`.
    pub regularisation: f64,
    /// Most sweeps over the shared strings.
    pub max_sweeps: usize,
    /// A sweep that lowers the objective by less than this fraction of
    /// itself ends the optimisation.
    pub tolerance: f64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            grouping: grouping::Options::default(),
            overlap: Overlap::default(),
            regularisation: 0.01,
            max_sweeps: 1000,
            tolerance: 1e-7,
        }
    }
}

/// A split plan and what the optimisation did.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    /// The overlapping groups and the shares, in the shape the estimator of
    /// [`crate::pauli_estimation`] samples: `estimate`, `exact_variances`
    /// and `sample_complexity` take it as they take a partition's plan. A
    /// string measured by several groups appears once a group in
    /// `Sample::strings`.
    pub plan: Plan,
    /// `f_g ∝ σ_g` under the regularised proxy: the allocation the shares
    /// were optimised with, for `Allocation::Fractions`.
    pub fractions: Vec<f64>,
    /// The partition the split started from, with its own optimal
    /// fractions under the same regularised proxy.
    pub partition: Plan,
    /// The partition's `f_g ∝ σ_g`.
    pub partition_fractions: Vec<f64>,
    /// `(Σ_g σ_g)²` of the partition under the regularised proxy: `N` times
    /// the variance at its optimal allocation.
    pub partition_factor: f64,
    /// The same for the split plan; never above `partition_factor`.
    pub split_factor: f64,
    /// Distinct strings.
    pub strings: usize,
    /// Memberships: the sum of the group sizes.
    pub memberships: usize,
    /// Strings held by more than one group.
    pub shared: usize,
    /// Sweeps taken.
    pub sweeps: usize,
    /// Whether the last sweep changed the objective by less than the
    /// tolerance.
    pub converged: bool,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: format!("coefficient_splitting.{field}"),
        message,
    }
}

fn internal(message: String) -> QError {
    QError::Internal {
        location: "qemicore_estim::coefficient_splitting".into(),
        message,
    }
}

fn check(options: &Options) -> Result<()> {
    if !(options.regularisation >= 0.0 && options.regularisation <= MAX_REGULARISATION) {
        return Err(invalid(
            "regularisation",
            format!(
                "{} is outside [0, {MAX_REGULARISATION}]",
                options.regularisation
            ),
        ));
    }
    if options.max_sweeps == 0 {
        return Err(invalid("max_sweeps", "at least one sweep is needed".into()));
    }
    if !(options.tolerance.is_finite() && options.tolerance >= 0.0) {
        return Err(invalid(
            "tolerance",
            format!("{} is not a non-negative number", options.tolerance),
        ));
    }
    Ok(())
}

/// Whether `string` agrees with `basis` wherever both act.
fn fits_basis(basis: PauliString, string: PauliString) -> bool {
    let common = (basis.x | basis.z) & (string.x | string.z);
    (basis.x ^ string.x) & common == 0 && (basis.z ^ string.z) & common == 0
}

fn admits(commutation: Commutation, members: &[(PauliString, f64)], string: PauliString) -> bool {
    match commutation {
        Commutation::QubitWise => {
            let mut basis = PauliString::IDENTITY;
            for (member, _) in members {
                basis.x |= member.x;
                basis.z |= member.z;
            }
            fits_basis(basis, string)
        }
        Commutation::General => members.iter().all(|(m, _)| m.commutes(&string)),
    }
}

/// The membership of every group after the extension, the group's own
/// strings first.
fn extend(
    ctx: &Ctx,
    partition: &grouping::Output,
    overlap: Overlap,
) -> Result<Vec<Vec<(PauliString, f64)>>> {
    let own: Vec<Vec<(PauliString, f64)>> = partition
        .groups
        .iter()
        .map(|g| g.members.iter().map(|m| (m.string, m.weight)).collect())
        .collect();
    let mut out = Vec::with_capacity(own.len());
    // The strings of the groups already passed, in the order they joined.
    let mut earlier: Vec<(PauliString, f64)> = Vec::new();
    for (g, members) in own.iter().enumerate() {
        ctx.check_cancelled()?;
        let mut members = members.clone();
        if overlap == Overlap::Earlier {
            for &(string, weight) in &earlier {
                if admits(partition.commutation, &members, string) {
                    members.push((string, weight));
                }
            }
        }
        earlier.extend(own[g].iter().copied());
        out.push(members);
    }
    Ok(out)
}

/// One group as the optimiser sees it.
struct Work {
    /// Index of each member in the sorted string list.
    strings: Vec<usize>,
    /// `±1` of each member's image.
    signs: Vec<f64>,
    /// The `Z` mask of each member's image.
    masks: Vec<u64>,
    /// The share of each member.
    shares: Vec<f64>,
    /// `⟨P_k⟩` of each member in the proxy.
    means: Vec<f64>,
    /// Outcomes of positive probability and their probabilities.
    support: Vec<(usize, f64)>,
    /// `v_g(b)` on the support.
    values: Vec<f64>,
}

impl Work {
    fn new(
        ctx: &Ctx,
        proxy: &Statevector,
        group: &Group,
        index: &BTreeMap<PauliString, usize>,
    ) -> Result<Self> {
        let distribution = measure::distribution_after(ctx, proxy, &group.circuit)?;
        let support: Vec<(usize, f64)> = distribution
            .into_iter()
            .enumerate()
            .filter(|(_, p)| *p > 0.0)
            .collect();
        let mut strings = Vec::with_capacity(group.members.len());
        let mut signs = Vec::with_capacity(group.members.len());
        let mut masks = Vec::with_capacity(group.members.len());
        let mut means = Vec::with_capacity(group.members.len());
        for member in &group.members {
            let at = *index
                .get(&member.string)
                .ok_or_else(|| internal("a grouped string is not in the observable".into()))?;
            let sign = member.image.sign();
            let mean = sign
                * support.iter().fold(0.0, |acc, &(b, p)| {
                    acc + p * measure::character(b, member.image.mask)
                });
            strings.push(at);
            signs.push(sign);
            masks.push(member.image.mask);
            means.push(mean);
        }
        Ok(Self {
            shares: vec![0.0; strings.len()],
            values: vec![0.0; support.len()],
            strings,
            signs,
            masks,
            means,
            support,
        })
    }

    /// Add `delta` to the share of member `m` and to the outcome values.
    fn shift(&mut self, m: usize, delta: f64) {
        self.shares[m] += delta;
        let (sign, mask) = (self.signs[m], self.masks[m]);
        for (value, &(b, _)) in self.values.iter_mut().zip(&self.support) {
            *value += delta * sign * measure::character(b, mask);
        }
    }

    /// `Σ_b p_b v_g(b)`.
    fn mean(&self) -> f64 {
        self.support
            .iter()
            .zip(&self.values)
            .fold(0.0, |acc, (&(_, p), v)| acc + p * v)
    }

    /// `Cov(P_m, v_g)` under the proxy.
    fn covariance(&self, m: usize, mean: f64) -> f64 {
        let (sign, mask) = (self.signs[m], self.masks[m]);
        let joint = self
            .support
            .iter()
            .zip(&self.values)
            .fold(0.0, |acc, (&(b, p), v)| {
                acc + p * v * measure::character(b, mask)
            });
        sign.mul_add(joint, -(self.means[m] * mean))
    }

    /// `σ_g²` under the regularised covariance.
    fn variance(&self, eta: f64) -> f64 {
        let mean = self.mean();
        let second = self
            .support
            .iter()
            .zip(&self.values)
            .fold(0.0, |acc, (&(_, p), v)| acc + p * v * v);
        let proxy = mean.mul_add(-mean, second).max(0.0);
        let flat = self.shares.iter().fold(0.0, |acc, x| acc + x * x);
        (1.0 - eta).mul_add(proxy, eta * flat)
    }
}

/// `f_g ∝ σ_g` and `(Σ_g σ_g)²`.
fn allocation(work: &[Work], eta: f64) -> Result<(Vec<f64>, f64)> {
    let sigma: Vec<f64> = work.iter().map(|w| w.variance(eta).sqrt()).collect();
    if let Some(g) = sigma.iter().position(|s| !(s.is_finite() && *s > 0.0)) {
        return Err(invalid(
            "regularisation",
            format!(
                "group {g} has variance {} in the proxy state; an allocation that follows the \
                 proxy would leave it unsampled. Use a positive regularisation or a proxy \
                 closer to the state that will be measured",
                sigma[g] * sigma[g]
            ),
        ));
    }
    let total = sigma.iter().fold(0.0, |acc, s| acc + s);
    Ok((sigma.iter().map(|s| s / total).collect(), total * total))
}

/// The plan of `groups` with the shares held in `work`.
fn assemble(
    qubits: usize,
    commutation: Commutation,
    groups: Vec<Group>,
    work: &[Work],
    constant: f64,
    requested: usize,
) -> Plan {
    let parts = work
        .iter()
        .map(|w| {
            let terms = w
                .masks
                .iter()
                .zip(w.shares.iter().zip(&w.signs))
                .map(|(&mask, (&share, &sign))| (mask, share * sign))
                .collect();
            vec![Part::from_terms(0, terms)]
        })
        .collect();
    let coverage = Coverage {
        requested,
        covered: requested,
        groups: groups.len(),
    };
    Plan {
        qubits,
        grouping: grouping::Output::overlapping(qubits, commutation, groups, coverage),
        parts,
        constants: vec![constant],
    }
}

/// Re-derive the cover from the groups as built: every member mapped to
/// its stored image by its group's circuit, every string in at least one
/// group, and the shares of each string summing to its coefficient.
fn verify(
    qubits: usize,
    groups: &[Group],
    work: &[Work],
    strings: &[PauliString],
    coefficients: &[f64],
) -> Result<()> {
    let mut totals = vec![0.0; strings.len()];
    let mut seen = vec![false; strings.len()];
    for (group, w) in groups.iter().zip(work) {
        for (m, member) in group.members.iter().enumerate() {
            if clifford::diagonal_image(&group.circuit, member.string)? != Some(member.image) {
                return Err(internal(format!(
                    "the circuit of a group does not map {} to its stored image",
                    member.string.label(qubits)
                )));
            }
            totals[w.strings[m]] += w.shares[m];
            seen[w.strings[m]] = true;
        }
    }
    for (k, string) in strings.iter().enumerate() {
        if !seen[k] {
            return Err(internal(format!(
                "{} is measured by no group",
                string.label(qubits)
            )));
        }
        if (totals[k] - coefficients[k]).abs() > SHARE_TOLERANCE * coefficients[k].abs() {
            return Err(internal(format!(
                "the shares of {} sum to {}, not to its coefficient {}",
                string.label(qubits),
                totals[k],
                coefficients[k]
            )));
        }
    }
    Ok(())
}

/// Split the coefficients of `observable` over overlapping groups so as to
/// minimise the variance of its estimate in the state `proxy`.
///
/// # Errors
/// [`QError::InvalidInput`] for options outside their ranges, a proxy on
/// another register, an observable with no string to measure, or — at zero
/// regularisation — a group whose variance in the proxy is zero; the
/// refusals of [`crate::grouping::run`] and of the simulator behind
/// [`measure::distribution_after`], among them [`QError::Unsupported`]
/// above [`measure::MAX_QUBITS`] qubits; [`QError::MemoryExceeded`];
/// [`QError::Cancelled`]; [`QError::Internal`] if the cover fails its
/// proof.
#[allow(
    clippy::too_many_lines,
    reason = "one optimisation: the partition, the overlapping groups and the sweeps"
)]
pub fn run(
    ctx: &Ctx,
    observable: &Observable,
    proxy: &Statevector,
    options: &Options,
) -> Result<Output> {
    ctx.check_cancelled()?;
    check(options)?;
    measure::check_register(proxy, observable.qubits())?;
    let qubits = observable.qubits();
    let terms = observable.terms();
    if terms.is_empty() {
        return Err(invalid(
            "observable",
            "the observable is a constant: there is nothing to measure".into(),
        ));
    }
    let strings: Vec<PauliString> = terms.iter().map(|(s, _)| *s).collect();
    let coefficients: Vec<f64> = terms.iter().map(|(_, c)| *c).collect();
    let index: BTreeMap<PauliString, usize> =
        strings.iter().enumerate().map(|(k, s)| (*s, k)).collect();
    let weighted: Vec<(PauliString, f64)> = terms.iter().map(|(s, c)| (*s, c.abs())).collect();
    let partition = grouping::run(ctx, qubits, &weighted, &options.grouping)?;
    let commutation = options.grouping.commutation;
    let eta = options.regularisation;

    let memberships = extend(ctx, &partition, options.overlap)?;
    let total: usize = memberships.iter().map(Vec::len).sum();
    // One outcome table a group and a few words a membership.
    let _memory = Reservation::new(
        ctx,
        (partition.groups.len() as u64)
            .saturating_mul(measure::copy_bytes(qubits) * 2)
            .saturating_add(64 * total as u64),
    )?;

    // The partition first: its own groups, whole coefficients.
    let mut base = Vec::with_capacity(partition.groups.len());
    for group in &partition.groups {
        ctx.check_cancelled()?;
        let mut w = Work::new(ctx, proxy, group, &index)?;
        for m in 0..w.strings.len() {
            w.shift(m, coefficients[w.strings[m]]);
        }
        base.push(w);
    }
    let (partition_fractions, partition_factor) = allocation(&base, eta)?;
    let partition_plan = assemble(
        qubits,
        commutation,
        partition.groups.clone(),
        &base,
        observable.constant(),
        strings.len(),
    );
    drop(base);

    // The overlapping groups, starting from the same shares: a group's own
    // strings carry their whole coefficient and the admitted ones nothing.
    let mut groups = Vec::with_capacity(memberships.len());
    let mut work = Vec::with_capacity(memberships.len());
    for (g, members) in memberships.into_iter().enumerate() {
        ctx.check_cancelled()?;
        let own = partition.groups[g].members.len();
        let group = grouping::close_members(qubits, commutation, members)?;
        let mut w = Work::new(ctx, proxy, &group, &index)?;
        for m in 0..own {
            w.shift(m, coefficients[w.strings[m]]);
        }
        groups.push(group);
        work.push(w);
    }
    // Where each string is held: (group, member).
    let mut holders: Vec<Vec<(usize, usize)>> = vec![Vec::new(); strings.len()];
    for (g, w) in work.iter().enumerate() {
        for (m, &k) in w.strings.iter().enumerate() {
            holders[k].push((g, m));
        }
    }
    let shared = holders.iter().filter(|h| h.len() > 1).count();

    let (mut fractions, mut factor) = allocation(&work, eta)?;
    let mut sweeps = 0;
    let mut converged = shared == 0;
    while !converged && sweeps < options.max_sweeps {
        ctx.check_cancelled()?;
        sweeps += 1;
        let saved: Vec<(Vec<f64>, Vec<f64>)> = work
            .iter()
            .map(|w| (w.shares.clone(), w.values.clone()))
            .collect();
        for (k, held) in holders.iter().enumerate() {
            if held.len() < 2 {
                continue;
            }
            // Var(P_k) is a property of the state; the groups agree on it
            // to rounding and the first is taken.
            let (g0, m0) = held[0];
            let mean = work[g0].means[m0];
            let own = mean.mul_add(-mean, 1.0).max(0.0);
            let diagonal = (1.0 - eta).mul_add(own, eta);
            if diagonal <= VARIANCE_FLOOR {
                // The proxy all but fixes this string's value: its shares
                // barely enter the objective, their minimiser divides by
                // this variance, and they are left where they are.
                continue;
            }
            let mut rest = Vec::with_capacity(held.len());
            let (mut sum_rest, mut sum_fraction) = (0.0, 0.0);
            for &(g, m) in held {
                let w = &work[g];
                let b = (1.0 - eta) * own.mul_add(-w.shares[m], w.covariance(m, w.mean()));
                rest.push(b);
                sum_rest += b;
                sum_fraction += fractions[g];
            }
            let multiplier = coefficients[k].mul_add(diagonal, sum_rest) / sum_fraction;
            let mut assigned = 0.0;
            for (slot, &(g, m)) in held.iter().enumerate() {
                let share = if slot + 1 == held.len() {
                    // The last share closes the sum on the coefficient.
                    coefficients[k] - assigned
                } else {
                    multiplier.mul_add(fractions[g], -rest[slot]) / diagonal
                };
                assigned += share;
                let delta = share - work[g].shares[m];
                work[g].shift(m, delta);
            }
        }
        let (next_fractions, next_factor) = allocation(&work, eta)?;
        converged = (factor - next_factor).abs() <= options.tolerance * factor;
        if next_factor > factor {
            // In exact arithmetic a sweep cannot raise the objective. One
            // that did was rounding: it is undone and the sweeps end.
            for (w, (shares, values)) in work.iter_mut().zip(saved) {
                w.shares = shares;
                w.values = values;
            }
            break;
        }
        fractions = next_fractions;
        factor = next_factor;
    }

    verify(qubits, &groups, &work, &strings, &coefficients)?;
    let plan = assemble(
        qubits,
        commutation,
        groups,
        &work,
        observable.constant(),
        strings.len(),
    );
    Ok(Output {
        plan,
        fractions,
        partition: partition_plan,
        partition_fractions,
        partition_factor,
        split_factor: factor,
        strings: strings.len(),
        memberships: total,
        shared,
        sweeps,
        converged,
    })
}

/// `N·Var(Ô) = Σ_g σ_g² / f_g` of the single observable of `plan` in
/// `state`, with the exact variances of that state: the figure of merit of
/// a plan and an allocation, for any plan of
/// [`crate::pauli_estimation`]. With `fractions` of `None` the allocation
/// is the one optimal for `state` itself, `f_g ∝ σ_g`, and the value is
/// `(Σ_g σ_g)²` — the quantity tabulated by Yen, Ganeshram and Izmaylov.
///
/// # Errors
/// [`QError::InvalidInput`] for a plan of more or fewer than one
/// observable, fractions of the wrong length or not positive, and the
/// refusals of [`pauli_estimation::exact_variances`].
pub fn variance_factor(
    ctx: &Ctx,
    state: &Statevector,
    plan: &Plan,
    fractions: Option<&[f64]>,
) -> Result<f64> {
    if plan.observables() != 1 {
        return Err(invalid(
            "plan",
            format!(
                "the plan holds {} observables; the factor is that of one",
                plan.observables()
            ),
        ));
    }
    let variances = pauli_estimation::exact_variances(ctx, state, plan)?;
    let sigma2: Vec<f64> = variances
        .values
        .iter()
        .map(|row| row.first().copied().unwrap_or(0.0))
        .collect();
    match fractions {
        None => {
            let total = sigma2.iter().fold(0.0, |acc, v| acc + v.sqrt());
            Ok(total * total)
        }
        Some(fractions) => {
            if fractions.len() != sigma2.len()
                || fractions.iter().any(|f| !(f.is_finite() && *f > 0.0))
            {
                return Err(invalid(
                    "fractions",
                    "one positive fraction per group is required".into(),
                ));
            }
            Ok(sigma2
                .iter()
                .zip(fractions)
                .fold(0.0, |acc, (v, f)| acc + v / f))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_outside_their_ranges_are_refused() {
        let bad = |options: Options| matches!(check(&options), Err(QError::InvalidInput { .. }));
        assert!(check(&Options::default()).is_ok());
        assert!(bad(Options {
            regularisation: -0.1,
            ..Options::default()
        }));
        assert!(bad(Options {
            regularisation: 1.5,
            ..Options::default()
        }));
        assert!(bad(Options {
            regularisation: f64::NAN,
            ..Options::default()
        }));
        assert!(bad(Options {
            max_sweeps: 0,
            ..Options::default()
        }));
        assert!(bad(Options {
            tolerance: -1.0,
            ..Options::default()
        }));
    }
}

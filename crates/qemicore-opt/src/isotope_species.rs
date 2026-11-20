//! Complete isotope-label orbits under a borrowed native proper geometric action.
//!
//! Every original assignment remains in the borrowed mixture. This adds explicit
//! orbit membership, maps to canonical representatives, full stabilizers and
//! summed probabilities; it does not merge spectral lines or calculate entropy.
//! A geometric action alone does not certify electronic-model equivalence or
//! authorize a rotational partition-function divisor.

use crate::proper_symmetry::{self, Group};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_mol::isotope::mixture::{self, Mixture};
use qemicore_tensor::reduce;

#[cfg(test)]
mod tests;

/// Versioned complete tuple action, explicit stabilizers and unrenormalized sums.
pub const METHOD: &str = "native-complete-isotope-assignment-orbits/1";

/// Complete-work admission; does not select a probability cutoff or subgroup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Settings {
    /// Positive ceiling on the exact number K*G of assignment/operation pairs.
    pub max_action_applications: u64,
}

/// Additional storage and action work, excluding the already-live parents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Quote {
    /// Number of original sites.
    pub atoms: usize,
    /// Complete original ordered isotope assignment count K.
    pub assignments: usize,
    /// Full geometric proper-permutation order G used for this quote.
    pub group_order: usize,
    /// Exact K*G applications, each with bounded transport and tuple lookup work.
    pub action_applications: u64,
    /// Added conservative parent quota retained through result drop, not RSS.
    pub required_bytes: u64,
}

/// Evidence for one original assignment, in unchanged mixture order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Assignment {
    /// Index in [`Partition::orbits`].
    pub orbit: usize,
    /// First operation in the parent's lexicographic ordering that transports
    /// this assignment to its orbit representative: `target[p[i]] = source[i]`.
    pub operation_to_representative: usize,
    /// Every parent operation fixing this exact isotope assignment, in order.
    /// These are geometric stabilizers, not automatically a thermal divisor.
    pub stabilizer_operations: Vec<usize>,
}

/// One complete proper-rotation orbit, not an equilibrated isotope species model.
#[derive(Debug, Clone, PartialEq)]
pub struct Orbit {
    /// Least original assignment index in this orbit.
    pub representative: usize,
    /// Every original assignment in ascending order; no discarded rare members.
    pub members: Vec<usize>,
    /// Deterministic compensated sum of the original member probabilities.
    pub probability: f64,
}

/// Immutable complete partition borrowing both independently admitted sources.
#[derive(Debug)]
pub struct Partition<'a> {
    group: &'a Group,
    mixture: &'a Mixture,
    settings: Settings,
    assignments: Vec<Assignment>,
    orbits: Vec<Orbit>,
    total_probability: f64,
    quote: Quote,
    _memory: Ctx,
}

impl Partition<'_> {
    /// Original full action, geometry, tolerances and search/closure evidence.
    pub fn group(&self) -> &Group {
        self.group
    }
    /// Original ordered assignments, actual masses and source composition model.
    pub fn mixture(&self) -> &Mixture {
        self.mixture
    }
    /// Explicit complete-action ceiling.
    pub fn settings(&self) -> Settings {
        self.settings
    }
    /// One mapping/stabilizer record per original assignment, in source order.
    pub fn assignments(&self) -> &[Assignment] {
        &self.assignments
    }
    /// Complete orbits in ascending representative order.
    pub fn orbits(&self) -> &[Orbit] {
        &self.orbits
    }
    /// Deterministic sum of orbit probabilities; no second normalization.
    pub fn total_probability(&self) -> f64 {
        self.total_probability
    }
    /// Grouped total minus the original source total: floating summation evidence,
    /// not uncertainty or a correction applied to either set of probabilities.
    pub fn probability_sum_difference(&self) -> f64 {
        self.total_probability - self.mixture.total_probability()
    }
    /// Added retained quota and exact complete action count.
    pub fn quote(&self) -> Quote {
        self.quote
    }
}

/// Validate correspondence and quote the complete added action before allocation.
///
/// # Errors
/// Refuses mismatched element/site order, invalid or exceeded action ceilings,
/// or unaddressable storage. Does not re-admit either borrowed source.
pub fn quote(group: &Group, mixture: &Mixture, settings: Settings) -> Result<Quote> {
    if mixture
        .elements()
        .iter()
        .copied()
        .ne(group.molecule().atoms.iter().map(|a| a.z))
    {
        return Err(invalid(
            "mixture and group must have exactly matching element/site order",
        ));
    }
    quote_counts(
        mixture.elements().len(),
        mixture.isotopologues().len(),
        group.operations().len(),
        settings,
    )
}

/// Shape-only admission before constructing the mixture or electronic data.
///
/// `group_order` may be an already determined actual order or a conservative
/// upper bound. This does not certify that such a geometric action exists.
///
/// # Errors
/// Inherits native complete isotope-source refusals and the full-action/storage
/// checks. A quoted group upper bound must fit the declared action ceiling.
pub fn quote_request(
    elements: &[u32],
    max_isotopologues: usize,
    group_order: usize,
    settings: Settings,
) -> Result<Quote> {
    let composition = mixture::quote(elements, max_isotopologues)?;
    quote_counts(
        elements.len(),
        composition.isotopologues,
        group_order,
        settings,
    )
}

fn quote_counts(
    atoms: usize,
    assignments: usize,
    group_order: usize,
    settings: Settings,
) -> Result<Quote> {
    if settings.max_action_applications == 0
        || !(1..=proper_symmetry::MAX_GROUP_ORDER).contains(&group_order)
    {
        return Err(invalid(
            "require a positive action ceiling and group order in 1..=65536",
        ));
    }
    // Both parent types have private construction and enforce N<=128,K<=65536.
    let action_applications = assignments as u64 * group_order as u64;
    if action_applications > settings.max_action_applications {
        return Err(QError::TargetUnreachable {
            target: format!(
                "complete isotope action within {} applications",
                settings.max_action_applications
            ),
            achieved: format!("{action_applications} required; no partial partition"),
        });
    }
    // Includes K stabilizer Vecs preallocated at G, every membership/map,
    // worst-case orbit/member capacities, label transport and reduction scratch.
    let required_bytes =
        (1 << 20) + 16 * atoms as u64 + 256 * assignments as u64 + 16 * action_applications;
    isize::try_from(required_bytes).map_err(|_| invalid("unaddressable isotope action storage"))?;
    Ok(Quote {
        atoms,
        assignments,
        group_order,
        action_applications,
        required_bytes,
    })
}

/// Apply every proper permutation to every original assignment and retain all evidence.
///
/// Actual isotope masses and source probabilities must be exactly invariant
/// under the action. Borrowing prevents later mutation of either certified
/// parent. Every spectral assignment stays intact; isotope-created enantiomers
/// are not merged by improper operations. Hamiltonian correspondence, entropy,
/// nuclear-spin statistics and isotope exchange are outside this API.
///
/// # Errors
/// Refuses mismatched sources, work/memory exhaustion, action/source invariant
/// failures, nonfinite probability sums or cancellation; no partial partition.
pub fn run<'a>(
    ctx: &Ctx,
    group: &'a Group,
    mixture: &'a Mixture,
    settings: Settings,
) -> Result<Partition<'a>> {
    ctx.check_cancelled()?;
    let quote = quote(group, mixture, settings)?;
    let memory = ctx
        .reserve_memory(quote.required_bytes)?
        .child("isotope-species");
    let action = memory.child("action");
    let mut assignments: Vec<Assignment> = Vec::with_capacity(quote.assignments);
    let mut orbits: Vec<Orbit> = Vec::with_capacity(quote.assignments);
    let mut transported = vec![0; quote.atoms];
    for index in 0..quote.assignments {
        memory.progress(Some(index as u64), None, None);
        memory.check_cancelled()?;
        let (representative, mapping, stabilizers) =
            assignment(&action, group, mixture, index, &mut transported)?;
        let orbit = if representative == index {
            orbits.push(Orbit {
                representative,
                members: Vec::new(),
                probability: 0.,
            });
            orbits.len() - 1
        } else {
            assignments
                .get(representative)
                .ok_or_else(inconsistent)?
                .orbit
        };
        if orbits[orbit].representative != representative {
            return Err(inconsistent());
        }
        orbits[orbit].members.push(index);
        assignments.push(Assignment {
            orbit,
            operation_to_representative: mapping,
            stabilizer_operations: stabilizers,
        });
    }
    let total_probability = probabilities(
        &memory,
        mixture,
        quote.group_order,
        &assignments,
        &mut orbits,
    )?;
    memory.progress(Some(quote.assignments as u64), None, Some(1.0));
    memory.check_cancelled()?;
    Ok(Partition {
        group,
        mixture,
        settings,
        assignments,
        orbits,
        total_probability,
        quote,
        _memory: memory,
    })
}

fn assignment(
    ctx: &Ctx,
    group: &Group,
    mixture: &Mixture,
    index: usize,
    transported: &mut [u16],
) -> Result<(usize, usize, Vec<usize>)> {
    let members = mixture.isotopologues();
    let source = &members[index];
    let mut representative = index;
    let mut mapping = 0; // The parent's lexicographically first operation is identity.
    let mut stabilizers = Vec::with_capacity(group.operations().len());
    for (operation_index, op) in group.operations().iter().enumerate() {
        let application_index =
            index as u64 * group.operations().len() as u64 + operation_index as u64;
        if application_index.is_multiple_of(1024) {
            ctx.progress(Some(application_index), None, None);
        }
        ctx.check_cancelled()?;
        for (i, &j) in op.permutation.iter().enumerate() {
            transported[j] = source.mass_numbers[i];
        }
        let target = members
            .binary_search_by(|member| member.mass_numbers.as_slice().cmp(transported))
            .map_err(|_| inconsistent())?;
        let image = &members[target];
        if image.probability.to_bits() != source.probability.to_bits()
            || op
                .permutation
                .iter()
                .enumerate()
                .any(|(i, &j)| image.masses_u[j].to_bits() != source.masses_u[i].to_bits())
        {
            return Err(inconsistent());
        }
        if target == index {
            stabilizers.push(operation_index);
        }
        if target < representative {
            representative = target;
            mapping = operation_index;
        }
    }
    Ok((representative, mapping, stabilizers))
}

fn probabilities(
    ctx: &Ctx,
    mixture: &Mixture,
    group_order: usize,
    assignments: &[Assignment],
    orbits: &mut [Orbit],
) -> Result<f64> {
    let ctx = ctx.child("orbit-weights");
    let mut weights = Vec::new();
    let mut orbit_weights = Vec::with_capacity(orbits.len());
    for (index, orbit) in orbits.iter_mut().enumerate() {
        ctx.progress(Some(index as u64), None, None);
        ctx.check_cancelled()?;
        weights.clear();
        for &member in &orbit.members {
            ctx.check_cancelled()?;
            if orbit.members.len() as u64 * assignments[member].stabilizer_operations.len() as u64
                != group_order as u64
            {
                return Err(inconsistent());
            }
            weights.push(mixture.isotopologues()[member].probability);
        }
        orbit.probability = reduce::sum(&weights);
        if !orbit.probability.is_finite() || orbit.probability <= 0. {
            return Err(numeric());
        }
        orbit_weights.push(orbit.probability);
    }
    let total = reduce::sum(&orbit_weights);
    if !total.is_finite() || total <= 0. {
        return Err(numeric());
    }
    Ok(total)
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "isotope_species".into(),
        message: message.into(),
    }
}
fn inconsistent() -> QError {
    QError::Internal {
        location: METHOD.into(),
        message: "complete native isotope action/source invariant violated".into(),
    }
}
fn numeric() -> QError {
    QError::Numeric {
        operation: METHOD.into(),
        message: "unrepresentable orbit probability sum".into(),
    }
}

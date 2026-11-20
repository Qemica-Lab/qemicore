//! Complete independent-site isotope assignments from embedded source data.
//!
//! Opting into [`run`] selects element-sum normalization of NUBASE2020 central
//! percentages and AME2020 neutral-atom masses. Raw source entries are retained.
//! This representative composition model is not a universal natural sample,
//! propagated uncertainty, a spectrum, a spin weight or an average-mass model.
//! Every ordered assignment is retained, including rare and symmetry-related
//! assignments. Work exhaustion refuses the whole request; nothing is truncated.

use super::{Isotope, abundance};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::reduce;

#[cfg(test)]
mod tests;

/// Explicit probability normalization, distinct from the raw source lookup.
pub const NORMALIZATION: &str = "per-element-source-percentage-sum/1";
/// Maximum number of ordered atom sites.
pub const MAX_ATOMS: usize = 128;
/// Hard ceiling on the caller's explicit complete-enumeration work limit.
pub const MAX_ISOTOPOLOGUES: usize = 65_536;

/// One source choice and its explicitly normalized central probability.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Choice {
    /// Unchanged NUBASE source percentage, marginal uncertainty and page.
    pub abundance: abundance::Abundance,
    /// Corresponding AME neutral-atom mass, marginal uncertainty and page.
    pub mass: Isotope,
    /// Central source percentage divided by the retained element sum.
    pub probability: f64,
}

/// Retained raw and normalized composition model for one requested element.
#[derive(Debug, Clone, PartialEq)]
pub struct ElementDistribution {
    /// Atomic number of every choice in this distribution.
    pub atomic_number: u32,
    /// Deterministic sum of raw percentages; need not be exactly 100.
    pub source_sum_percent: f64,
    /// Complete selected source choices in increasing mass-number order.
    pub choices: Vec<Choice>,
}

/// A single ordered assignment; permutations of sites are not coalesced.
#[derive(Debug, Clone, PartialEq)]
pub struct Isotopologue {
    /// Nuclide mass numbers, one per original input atom.
    pub mass_numbers: Vec<u16>,
    /// Actual AME masses in u, not mass numbers or mean masses.
    pub masses_u: Vec<f64>,
    /// Product of site probabilities, multiplied in canonical `(Z,A)` order.
    pub probability: f64,
}

/// Preallocation quote for the complete request, never a truncated prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Quote {
    /// Input site count.
    pub atoms: usize,
    /// Exact complete Cartesian-product cardinality.
    pub isotopologues: usize,
    /// Conservative output/construction envelope retained until result drop.
    /// Caller-owned input and copies made by the caller are not included.
    pub bytes: u64,
}

/// Complete distribution with its parent-funded storage still admitted.
#[derive(Debug)]
pub struct Mixture {
    elements: Vec<u32>,
    distributions: Vec<ElementDistribution>,
    isotopologues: Vec<Isotopologue>,
    total_probability: f64,
    quote: Quote,
    _memory: Ctx,
}

impl Mixture {
    /// Original atomic-number order; paired with each assignment's masses.
    pub fn elements(&self) -> &[u32] {
        &self.elements
    }
    /// Complete source distributions for requested elements in increasing Z.
    pub fn distributions(&self) -> &[ElementDistribution] {
        &self.distributions
    }
    /// All assignments in lexicographic mass-number order, last atom fastest.
    pub fn isotopologues(&self) -> &[Isotopologue] {
        &self.isotopologues
    }
    /// Deterministic compensated sum; no second global normalization is applied.
    pub fn total_probability(&self) -> f64 {
        self.total_probability
    }
    /// Original exact cardinality and owned storage quote.
    pub fn quote(&self) -> Quote {
        self.quote
    }
}

/// Quote complete enumeration before allocating any output.
///
/// # Errors
/// Refuses empty/unsupported elements, more than 128 sites, limits outside
/// 1..=65,536, work exhaustion or malformed embedded source data. Every input
/// element is checked before cardinality admission; no source entry is omitted.
pub fn quote(elements: &[u32], limit: usize) -> Result<Quote> {
    validate(elements, limit)?;
    let table = abundance::entries()?;
    quote_table(elements, limit, &table)
}

/// Enumerate the complete normalized independent-site composition model.
///
/// Raw source percentages/uncertainties and per-element sums are retained.
/// Arithmetic never depends on worker count; equal compositions have identical
/// weight bits under atom permutation. No symmetry multiplicity is inferred.
///
/// # Errors
/// Propagates [`quote`] refusals, source inconsistencies, exact parent-memory
/// admission and cancellation. Nonfinite/underflowed probabilities are errors.
/// No partial result is returned and owned reservations release on every error.
pub fn run(ctx: &Ctx, elements: &[u32], limit: usize) -> Result<Mixture> {
    ctx.check_cancelled()?;
    validate(elements, limit)?;
    let table = abundance::entries()?;
    let quote = quote_table(elements, limit, &table)?;
    let memory = ctx.reserve_memory(quote.bytes)?;
    let ctx = ctx.child("isotope-mixture");
    let masses = super::entries()?;
    let mut distributions = Vec::with_capacity(18);
    let mut ranges = [(0_usize, 0_usize); 19];
    let mut probabilities = [0.0; abundance::ENTRY_COUNT];
    let mut source_masses = [0.0; abundance::ENTRY_COUNT];
    for z in 1..=18_u32 {
        if !elements.contains(&z) {
            continue;
        }
        ctx.check_cancelled()?;
        let start = table
            .iter()
            .position(|a| a.atomic_number == z)
            .ok_or_else(source_error)?;
        let count = table.iter().filter(|a| a.atomic_number == z).count();
        ranges[z as usize] = (start, count);
        let mut values = [0.0; 4];
        for (value, a) in values.iter_mut().zip(&table[start..start + count]) {
            *value = a.percent;
        }
        let source_sum_percent = reduce::sum(&values[..count]);
        let mut choices = Vec::with_capacity(count);
        for (offset, &a) in table[start..start + count].iter().enumerate() {
            let mass = masses
                .iter()
                .find(|m| (m.atomic_number, m.mass_number) == (z, a.mass_number))
                .copied()
                .ok_or_else(source_error)?;
            let probability = a.percent / source_sum_percent;
            probabilities[start + offset] = probability;
            source_masses[start + offset] = mass.mass_u;
            choices.push(Choice {
                abundance: a,
                mass,
                probability,
            });
        }
        distributions.push(ElementDistribution {
            atomic_number: z,
            source_sum_percent,
            choices,
        });
    }
    let mut isotopologues = Vec::with_capacity(quote.isotopologues);
    let mut weights = Vec::with_capacity(quote.isotopologues);
    for ordinal in 0..quote.isotopologues {
        if ordinal % 1024 == 0 {
            ctx.progress(
                Some(ordinal as u64),
                None,
                Some(ordinal as f64 / quote.isotopologues as f64),
            );
        }
        ctx.check_cancelled()?;
        let member = assignment(
            elements,
            ordinal,
            &table,
            &ranges,
            &probabilities,
            &source_masses,
        )?;
        weights.push(member.probability);
        isotopologues.push(member);
    }
    let total_probability = reduce::sum(&weights);
    ctx.progress(Some(quote.isotopologues as u64), None, Some(1.0));
    ctx.check_cancelled()?;
    Ok(Mixture {
        elements: elements.to_vec(),
        distributions,
        isotopologues,
        total_probability,
        quote,
        _memory: memory,
    })
}

fn assignment(
    elements: &[u32],
    mut ordinal: usize,
    table: &[abundance::Abundance; abundance::ENTRY_COUNT],
    ranges: &[(usize, usize); 19],
    probabilities: &[f64; abundance::ENTRY_COUNT],
    masses: &[f64; abundance::ENTRY_COUNT],
) -> Result<Isotopologue> {
    let mut indices = [0; MAX_ATOMS];
    let mut counts = [0; abundance::ENTRY_COUNT];
    for (i, &z) in elements.iter().enumerate().rev() {
        let (start, count) = ranges[z as usize];
        let index = start + ordinal % count;
        ordinal /= count;
        indices[i] = index;
        counts[index] += 1;
    }
    let mut probability = 1.0;
    for (index, count) in counts.into_iter().enumerate() {
        for _ in 0..count {
            probability *= probabilities[index];
        }
    }
    if !probability.is_finite() || probability <= 0.0 {
        return Err(source_error());
    }
    let indices = &indices[..elements.len()];
    Ok(Isotopologue {
        mass_numbers: indices.iter().map(|&i| table[i].mass_number).collect(),
        masses_u: indices.iter().map(|&i| masses[i]).collect(),
        probability,
    })
}

fn validate(elements: &[u32], limit: usize) -> Result<()> {
    for &z in elements {
        super::refuse_beyond_argon(z, "isotope.mixture")?;
    }
    if elements.is_empty()
        || elements.len() > MAX_ATOMS
        || elements.iter().any(|&z| !(1..=18).contains(&z))
        || !(1..=MAX_ISOTOPOLOGUES).contains(&limit)
    {
        return Err(QError::InvalidInput {
            field: "isotope.mixture".into(),
            message: "expected 1..=128 H-Ar atoms and an explicit limit of 1..=65536 assignments"
                .into(),
        });
    }
    Ok(())
}

fn quote_table(
    elements: &[u32],
    limit: usize,
    table: &[abundance::Abundance; abundance::ENTRY_COUNT],
) -> Result<Quote> {
    let mut count = 1_usize;
    for &z in elements {
        // At most four positive entries per supported element; the previous
        // product is <=65536, so this multiplication cannot overflow usize.
        count *= table.iter().filter(|a| a.atomic_number == z).count();
        if count > limit {
            return Err(QError::TargetUnreachable {
                target: format!("complete isotope enumeration within {limit} assignments"),
                achieved: format!("at least {count} assignments required; no truncation"),
            });
        }
    }
    // Includes both per-member Vec headers/data, temporary weights/reduction
    // slots, input copy, 18 source distributions and fixed construction scratch.
    // The domain bounds this arithmetic far below u64/isize limits.
    let bytes = (1 << 20) + count as u64 * (128 + 16 * elements.len() as u64);
    Ok(Quote {
        atoms: elements.len(),
        isotopologues: count,
        bytes,
    })
}

fn source_error() -> QError {
    QError::Internal {
        location: "isotope::mixture".into(),
        message: "inconsistent bundled source or nonpositive/nonfinite assignment probability"
            .into(),
    }
}

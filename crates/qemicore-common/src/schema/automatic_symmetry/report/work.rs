//! Actual work records. Subset counters must not be added again to their totals.
use serde::{Deserialize, Serialize};

/// Complete actual six-stage work, with nested counters retained separately.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Work {
    /// Stage 1: translation discovery (rotation counters are zero).
    pub translations: ActionWork,
    /// Stage 2: exact frame-resolution products.
    pub frame_products: u64,
    /// Stage 3: aggregate primitive action/group discovery over every frame.
    pub searches: ActionWork,
    /// Stage 4: original-source fitting, including unresolved attempts.
    pub fitting: FitWork,
    /// Stage 5: complete donor-by-target evidence.
    pub cross_validation: CrossWork,
    /// Stage 6: canonical preparation and ordered containment matrix.
    pub selection: SelectionWork,
}

macro_rules! counters {
    ($(#[$doc:meta])* $name:ident { $($(#[$field_doc:meta])* $field:ident),* $(,)? }) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
        #[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
        pub struct $name { $($(#[$field_doc])* pub $field: u64),* }
    };
}

counters! {
    /// Actual guarded action/group discovery work.
    ActionWork {
        /// Integer-vector visits, including rejected vectors.
        vector_trials,
        /// Candidate rotation triples, including rejected triples.
        rotation_trials,
        /// Ordered site-pair visits.
        site_pairs,
        /// Integer-image box visits.
        image_trials,
        /// Retrieved assignment edges, including used-target rejections.
        bijection_trials,
        /// Subgroup/action visits, including existing generators.
        extension_trials,
        /// Weighted ordered-product work, including rejected products.
        product_work,
    }
}
counters! {
    /// Original-source family work; product breakdown fields are subsets of products.
    FitWork {
        /// All lifted-resolution products over the family.
        products,
        /// Initial resolver products; already included in products.
        classification_products,
        /// Canonicalization products; already included in products.
        canonical_products,
        /// Numerical-attempt resolver products; already included in products.
        fitting_products,
        /// Canonical operation-pair separation tests.
        pair_tests,
        /// Generated scalar equations, including zero/dependent equations.
        rows,
        /// Nonzero exact pivot eliminations.
        reductions,
        /// Affine candidates checked, including exhausted attempts.
        iterations,
    }
}
counters! {
    /// Complete cross-validation work, including rejected donor checks.
    CrossWork {
        /// All donor-by-faithful-target checks.
        checks,
        /// Total canonicalization and validation resolver work.
        products,
        /// Canonical resolver products, included in products.
        canonical_products,
        /// Validation resolver products, included in products.
        validation_products,
        /// Canonical operation-pair checks over targets.
        pair_tests,
    }
}

/// Canonical preparation and all ordered comparisons, not just frontier pairs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SelectionWork {
    /// Canonical resolver products across faithful candidates.
    pub products: u64,
    /// Canonical operation-separation pairs.
    pub pair_tests: u64,
    /// Complete ordered containment comparisons, including the diagonal.
    pub comparisons: u64,
    /// Componentwise sum of comparison work, not a shared per-comparison limit.
    pub containment: ContainmentWork,
}

counters! {
    /// Actual exact containment work, either individual or componentwise aggregate.
    ContainmentWork {
        /// Source/target point-rotation comparisons visited.
        rotation_tests,
        /// Generated integer translation-coset candidates.
        coset_generations,
        /// Existing-coset membership comparisons.
        coset_pair_tests,
        /// Emitted matched-point/coset operations.
        expanded_operations,
        /// Nested exact origin candidates (zero for earlier exclusions).
        origin_candidates,
        /// Nested input-separation and exact matching pairs.
        origin_pair_tests,
    }
}
counters! {
    /// Actual per-group canonicalization work.
    CanonicalWork {
        /// Exact resolver products.
        products,
        /// Operation-pair separation checks.
        pair_tests,
    }
}
counters! {
    /// Actual per-group constraint construction work.
    ConstraintWork {
        /// Generated scalar equations, including zero/dependent rows.
        rows,
        /// Nonzero exact pivot eliminations.
        reductions,
    }
}
counters! {
    /// Complete discovery output sizes before fitting, not only selected groups.
    DiscoveryCounts {
        /// Stage-1 retained identity-rotation actions.
        translation_actions,
        /// Stage-1 retained translation groups, including nonmaximal groups.
        translation_groups,
        /// Stage-3 aggregate primitive-frame actions.
        primitive_actions,
        /// Stage-3 aggregate primitive-frame groups, including nonmaximal groups.
        primitive_groups,
    }
}

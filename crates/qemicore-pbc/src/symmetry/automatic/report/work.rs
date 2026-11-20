//! Field-by-field work copies. Never add subset counters a second time.
use crate::symmetry::{action_groups, affine_canonical, joint_fit::source::family};
use qemicore_common::schema::automatic_symmetry::report as wire;

macro_rules! copy_work {
    ($function:ident, $input:ty, $output:ident, $($field:ident),+ $(,)?) => {
        pub(super) fn $function(value: $input) -> wire::$output {
            wire::$output { $($field: value.$field),+ }
        }
    };
}

copy_work!(
    action,
    action_groups::Work,
    ActionWork,
    vector_trials,
    rotation_trials,
    site_pairs,
    image_trials,
    bijection_trials,
    extension_trials,
    product_work
);
copy_work!(
    fitting,
    family::Work,
    FitWork,
    products,
    classification_products,
    canonical_products,
    fitting_products,
    pair_tests,
    rows,
    reductions,
    iterations
);
copy_work!(
    cross,
    family::cross::Work,
    CrossWork,
    checks,
    products,
    canonical_products,
    validation_products,
    pair_tests
);
copy_work!(
    containment,
    affine_canonical::containment::Work,
    ContainmentWork,
    rotation_tests,
    coset_generations,
    coset_pair_tests,
    expanded_operations,
    origin_candidates,
    origin_pair_tests
);
copy_work!(
    canonical,
    affine_canonical::Work,
    CanonicalWork,
    products,
    pair_tests
);
copy_work!(
    constraints,
    affine_canonical::constraints::Work,
    ConstraintWork,
    rows,
    reductions
);

pub(super) fn selection(value: family::selection::Work) -> wire::SelectionWork {
    wire::SelectionWork {
        products: value.products,
        pair_tests: value.pair_tests,
        comparisons: value.comparisons,
        containment: containment(value.containment),
    }
}

use super::{Result, RotorCountingSpec, axial_symmetry, equivariance, invalid};
use qemicore_common::schema::rotor::scan::counting::{
    RotorAngularAction, RotorAxialFragment, RotorAxialSymmetry, RotorCountingBlock,
    RotorCountingModel, RotorCyclicGroup, RotorCyclicTrial, RotorGroupEvidence, RotorGroupOrders,
    RotorModelCheck, RotorModelOperation, RotorProperOperation,
};

pub(super) fn convert(
    settings: RotorCountingSpec,
    analysis: equivariance::Analysis,
    previous_external_order: u32,
    external_entropy_adjustment_hartree_per_kelvin: f64,
    internal_entropy_adjustment_hartree_per_kelvin: f64,
) -> Result<RotorCountingBlock> {
    let count = analysis.counting;
    let orders = RotorGroupOrders {
        external: count.orders.external,
        joint: count.orders.joint,
        internal_index: count.orders.internal_index,
    };
    let group = RotorGroupEvidence {
        external_operations: count
            .external_operations
            .into_iter()
            .map(|p| RotorProperOperation {
                permutation: p.permutation,
                rms_error_bohr: p.rms_error_bohr,
                maximum_error_bohr: p.maximum_error_bohr,
            })
            .collect(),
        augmented_fragments: count.augmented_fragments,
        model_operations: count
            .model_operations
            .into_iter()
            .map(|p| RotorModelOperation {
                permutation: p.permutation,
                fragment_errors_bohr: p
                    .fragment_fits
                    .into_iter()
                    .map(|f| [f.rms_error_bohr, f.maximum_error_bohr])
                    .collect(),
            })
            .collect(),
        axial_symmetries: count
            .axial_symmetries
            .into_iter()
            .map(axial)
            .collect::<Result<_>>()?,
        tangent_eigenvalues: count.tangent_eigenvalues,
        generators: count.generators,
        compound_generators: count.compound_generators,
        permutations: count.permutations,
        orders,
        external_search_nodes: count.external_search_nodes,
        model_search_nodes: count.model_search_nodes,
        group_products: count.group_products,
    };
    Ok(RotorCountingBlock {
        settings,
        axes: count.axes,
        group,
        models: analysis
            .models
            .into_iter()
            .map(|m| RotorCountingModel {
                axis: m.axis,
                potential_offset_hartree: m.potential_offset_hartree,
                potential_coefficients_hartree: m.potential_coefficients_hartree,
                inertia_mean_au: m.inertia_mean_au,
                inertia_coefficients_au: m.inertia_coefficients_au,
            })
            .collect(),
        charts: analysis.charts,
        actions: analysis
            .actions
            .into_iter()
            .map(|a| RotorAngularAction {
                axis_map: a.axis_map,
                phases_radians: a.phases_radians,
            })
            .collect(),
        maximum_composition_error_radians: analysis.maximum_composition_error_radians,
        action_products: analysis.action_products,
        checks: analysis
            .checks
            .into_iter()
            .map(|c| RotorModelCheck {
                potential_errors_hartree: c.potential_errors_hartree,
                total_potential_error_hartree: c.total_potential_error_hartree,
                relative_inertia_errors: c.relative_inertia_errors,
                accepted: c.accepted,
            })
            .collect(),
        model_comparisons: analysis.model_comparisons,
        previous_external_order,
        external_entropy_adjustment_hartree_per_kelvin,
        internal_entropy_adjustment_hartree_per_kelvin,
    })
}

fn axial(a: axial_symmetry::AxialSymmetry) -> Result<RotorAxialSymmetry> {
    let [first, second] = a.fragments;
    Ok(RotorAxialSymmetry {
        axis: a.axis,
        fragments: [fragment(first)?, fragment(second)?],
        relative_repeat_order: a
            .relative_repeat_order
            .ok_or_else(|| invalid("unresolved relative repeat in accepted counting"))?,
        search_nodes: a.search_nodes,
    })
}
fn fragment(f: axial_symmetry::Fragment) -> Result<RotorAxialFragment> {
    let axial_symmetry::Status::Resolved(order) = f.status else {
        return Err(invalid("unresolved fragment in accepted counting"));
    };
    Ok(RotorAxialFragment {
        atoms: f.atoms,
        radial_extent_bohr: f.radial_extent_bohr,
        order,
        trials: f
            .trials
            .into_iter()
            .map(|t| RotorCyclicTrial {
                order: t.order,
                group: t.group.map(|g| RotorCyclicGroup {
                    order: g.order,
                    generator: g.generator,
                    power_errors_bohr: g.power_errors_bohr,
                }),
            })
            .collect(),
    })
}

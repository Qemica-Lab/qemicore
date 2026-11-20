use qemicore_common::schema::rotor::scan::counting::RotorCountingBlock;

/// Bound all variable-size persisted evidence before full native replay/encoding.
pub(crate) fn bounded(b: &RotorCountingBlock, atoms: usize, axes: usize, cap: u32) -> bool {
    let cap = cap as usize;
    let g = &b.group;
    b.axes.len() == axes
        && b.models.len() == axes
        && b.charts.len() == axes
        && g.external_operations.len() <= cap
        && g.external_operations
            .iter()
            .all(|p| p.permutation.len() == atoms)
        && g.augmented_fragments.len() == axes + 1
        && g.augmented_fragments.iter().all(|f| f.len() <= atoms)
        && g.model_operations.len() <= cap
        && g.model_operations
            .iter()
            .all(|p| p.permutation.len() == atoms && p.fragment_errors_bohr.len() == axes + 1)
        && g.axial_symmetries.len() == axes
        && g.axial_symmetries.iter().all(|a| {
            a.fragments.iter().all(|f| {
                f.atoms.len() <= atoms
                    && f.trials.len() < atoms
                    && f.trials.iter().all(|t| {
                        t.group.as_ref().is_none_or(|g| {
                            g.generator.len() <= atoms && g.power_errors_bohr.len() < atoms
                        })
                    })
            })
        })
        && g.tangent_eigenvalues.len() == axes
        && [&g.generators, &g.compound_generators, &g.permutations]
            .into_iter()
            .all(|set| set.len() <= cap && set.iter().all(|p| p.len() == atoms))
        && b.models.iter().all(|m| {
            m.potential_coefficients_hartree.len() <= 64 && m.inertia_coefficients_au.len() <= 64
        })
        && b.actions.len() <= cap
        && b.actions
            .iter()
            .all(|a| a.axis_map.len() == axes && a.phases_radians.len() == axes)
        && b.checks.len() <= cap
        && b.checks.iter().all(|c| {
            c.potential_errors_hartree.len() == axes && c.relative_inertia_errors.len() == axes
        })
}

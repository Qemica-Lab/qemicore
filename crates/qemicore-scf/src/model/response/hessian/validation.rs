use super::{Result, analytic, invalid, mixed};

/// Exact same-Hamiltonian/mesh comparison before any mixed contraction.
pub(in crate::model) fn identity(
    expected: &analytic::Terms,
    actual: &mixed::Terms,
    first: [&[analytic::Refinement]; 2],
) -> Result<()> {
    let a = &expected.hamiltonian;
    let b = &actual.hamiltonian.hamiltonian;
    if a.attraction.rows() != b.attraction.rows()
        || a.attraction.cols() != b.attraction.cols()
        || a.attraction
            .as_slice()
            .iter()
            .zip(b.attraction.as_slice())
            .any(|(a, b)| a.to_bits() != b.to_bits())
        || a.nuclear_repulsion.to_bits() != b.nuclear_repulsion.to_bits()
        || a.effective_charges != b.effective_charges
        || a.removed_core_electrons != b.removed_core_electrons
        || a.occupation.alpha != b.occupation.alpha
        || a.occupation.beta != b.occupation.beta
        || expected.refinement.len() != actual.refinement.len()
        || first.iter().any(|f| f.len() != actual.refinement.len())
    {
        return Err(invalid(
            "mixed model values/core/occupation/report count differ from the reference",
        ));
    }
    for (index, (a, b)) in expected
        .refinement
        .iter()
        .zip(&actual.refinement)
        .enumerate()
    {
        if a.atom != b.atom
            || a.radial_order != b.radial_order
            || a.comparison_order != b.comparison_order
            || a.value != b.value
            || a.derivative.is_some()
        {
            return Err(invalid(
                "mixed model value reports differ from the reference",
            ));
        }
        for (channel, first) in first.iter().enumerate() {
            let f = &first[index];
            if f.atom != b.atom
                || f.radial_order != b.radial_order
                || f.comparison_order != b.comparison_order
                || f.value != b.value
                || f.derivative.as_ref() != Some(&b.first[channel])
            {
                return Err(invalid(
                    "mixed model first reports differ from the response directions",
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_ints::relativistic::ecp;
    use qemicore_mol::Occupation;
    use qemicore_tensor::dense::Matrix;

    // Deliberately algebra-only bundles: this tests identity, not quadrature.
    fn fixture() -> (
        analytic::Terms,
        mixed::Terms,
        [Vec<analytic::Refinement>; 2],
    ) {
        let change = analytic::Changes {
            net: 0.,
            term_sum: 0.,
            terms: vec![analytic::TermChange {
                l: 0,
                term_index: 0,
                change: 0.,
            }],
        };
        let report = analytic::Refinement {
            atom: 0,
            radial_order: 24,
            comparison_order: 20,
            value: change.clone(),
            derivative: None,
        };
        let h = ecp::LocalTerms {
            attraction: Matrix::identity(2),
            nuclear_repulsion: 0.5,
            effective_charges: vec![1, 1],
            removed_core_electrons: 10,
            occupation: Occupation { alpha: 1, beta: 1 },
        };
        let expected = analytic::Terms {
            hamiltonian: h.clone(),
            refinement: vec![report.clone()],
        };
        let actual = mixed::Terms {
            hamiltonian: ecp::mixed::Terms {
                hamiltonian: h,
                attraction_first: [Matrix::square(2), Matrix::square(2)],
                attraction_mixed: Matrix::square(2),
                nuclear_repulsion_first: [0., 0.],
                nuclear_repulsion_mixed: 0.,
            },
            refinement: vec![mixed::Refinement {
                atom: 0,
                radial_order: 24,
                comparison_order: 20,
                value: change.clone(),
                first: [change.clone(), change.clone()],
                mixed: change.clone(),
            }],
        };
        let mut first = report;
        first.derivative = Some(change);
        (expected, actual, [vec![first.clone()], vec![first]])
    }

    #[test]
    fn forged_mixed_values_occupations_mesh_and_first_reports_are_refused() {
        for case in 0..13 {
            let (expected, mut actual, mut first) = fixture();
            identity(&expected, &actual, [&first[0], &first[1]]).unwrap();
            match case {
                0 => actual.hamiltonian.hamiltonian.attraction.set(0, 0, 2.),
                1 => actual.hamiltonian.hamiltonian.nuclear_repulsion = 0.6,
                2 => actual.hamiltonian.hamiltonian.effective_charges[0] = 2,
                3 => actual.hamiltonian.hamiltonian.removed_core_electrons = 0,
                4 => actual.hamiltonian.hamiltonian.occupation.beta = 0,
                5 => actual.refinement.clear(),
                6 => actual.refinement[0].radial_order = 16,
                7 => actual.refinement[0].value.terms[0].change = 1e-12,
                8 => actual.refinement[0].first[0].term_sum = 1e-12,
                9 => actual.refinement[0].first[1].terms[0].term_index = 1,
                10 => first[0][0].derivative = None,
                11 => first[1][0].comparison_order = 12,
                _ => first[1].clear(),
            }
            assert_eq!(
                identity(&expected, &actual, [&first[0], &first[1]])
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
    }
}

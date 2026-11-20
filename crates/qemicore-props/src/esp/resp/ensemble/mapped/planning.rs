//! Canonical mapped controls and native fitting admission, without samples/SCF.
use super::{
    Ctx, MAPPING_BYTES, Molecule, Reservation, Result, Settings, canonical, empty_settings, solve,
    solve_workspace,
};

/// Input/admission metadata, not a solved fit or a conditioning certificate.
///
/// Returned canonical lists are caller-owned. The planning call reserves its
/// temporary/canonicalization storage, then releases it on return.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    /// Sorted same-element sharing classes and selected second-stage sites.
    pub settings: Settings,
    /// Independent charge-variable counts for stages one and two.
    pub variables: [usize; 2],
    /// Native simultaneous reservations during supplied-sample fitting.
    /// Excludes caller-owned input samples and storage retained after return.
    pub sample_workspace_bytes: u64,
    /// Native simultaneous reservations during supplied-density fitting.
    /// Includes generated surfaces and nested mapping/solve work; excludes
    /// caller-owned densities/bases, SCF work and returned-data retention.
    pub density_workspace_bytes: u64,
}

/// Validate mapped charge layout and quote the existing native fit reservations.
///
/// Does not inspect samples, generate surfaces, run SCF or establish numerical
/// charge-constraint consistency after stage one. Weight validity and actual
/// native density/sample validation remain the responsibility of the fit API.
/// Input order asserts atom/conformer correspondence; no chemistry is inferred.
///
/// # Errors
/// Refuses invalid/mismatched geometries, malformed sharing/free lists and
/// excess conformers, atoms or variables. Propagates memory and cancellation.
pub fn plan(ctx: &Ctx, molecules: &[&Molecule], settings: &Settings) -> Result<Plan> {
    ctx.check_cancelled()?;
    let _mapping = Reservation::new(ctx, MAPPING_BYTES)?;
    let (_, weights) = super::super::validate(
        molecules.iter().map(|&m| (m, 1.0)),
        molecules.len(),
        &empty_settings(),
    )?;
    let settings = canonical(molecules, settings)?;
    let first = solve::Layout::new(molecules, &weights, None, &settings.stage_one_equivalences)?;
    let second = solve::Layout::new(
        molecules,
        &weights,
        Some(&settings.stage_two_free),
        &settings.stage_two_equivalences,
    )?;
    let variables = [first.variables(), second.variables()];
    let atoms = molecules[0].atoms.len();
    let count = molecules.len();
    let sample_workspace_bytes =
        MAPPING_BYTES + solve_workspace(atoms, count, variables[0].max(variables[1]));
    Ok(Plan {
        settings,
        variables,
        sample_workspace_bytes,
        density_workspace_bytes: MAPPING_BYTES
            + super::resp::workspace::surface_bytes(atoms, count)?
            + sample_workspace_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::esp::resp::ensemble::{
        Density, Samples,
        mapped::{self, Site},
    };
    use qemicore_basis::BasisSet;
    use qemicore_mol::{Atom, Point};
    use qemicore_tensor::dense::Matrix;

    fn molecule() -> Molecule {
        Molecule::new(
            vec![
                Atom::new("H", Point::bohr(-1., 0., 0.)).unwrap(),
                Atom::new("H", Point::bohr(1., 0., 0.)).unwrap(),
            ],
            0,
            1,
        )
        .unwrap()
    }

    fn settings() -> Settings {
        Settings {
            stage_one_equivalences: vec![],
            stage_two_equivalences: vec![],
            stage_two_free: vec![
                Site {
                    conformer: 0,
                    atom: 1,
                },
                Site {
                    conformer: 0,
                    atom: 0,
                },
            ],
        }
    }

    #[test]
    fn canonical_plan_quotes_actual_sample_and_density_admission_without_fitting() {
        let mol = molecule();
        let ctx = Ctx::new().with_memory_limit(MAPPING_BYTES);
        let plan = plan(&ctx, &[&mol], &settings()).unwrap();
        assert_eq!(plan.variables, [2, 2]);
        assert_eq!(
            plan.settings.stage_two_free[0],
            Site {
                conformer: 0,
                atom: 0
            }
        );
        assert_eq!(ctx.memory().used(), 0);
        let points = [[0., 2., 0.], [-3., 1., 0.], [3., 1., 0.]];
        let samples = [Samples {
            molecule: &mol,
            points: &points,
            potential: &[0.; 3],
            weight: 1.,
        }];
        let exact = Ctx::new().with_memory_limit(plan.sample_workspace_bytes);
        mapped::fit_samples(&exact, &samples, &plan.settings).unwrap();
        assert_eq!(exact.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(plan.sample_workspace_bytes - 1);
        assert_eq!(
            mapped::fit_samples(&short, &samples, &plan.settings)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let density = Matrix::identity(2);
        let densities = [Density {
            molecule: &mol,
            basis: &basis,
            density: &density,
            weight: 1.,
        }];
        let exact = Ctx::new().with_memory_limit(plan.density_workspace_bytes);
        mapped::fit_densities(&exact, &densities, &plan.settings).unwrap();
        assert_eq!(exact.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(plan.density_workspace_bytes - 1);
        assert_eq!(
            mapped::fit_densities(&short, &densities, &plan.settings)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
    }

    #[test]
    fn planning_admits_the_larger_stage_and_skipped_stage_without_inheriting_ties() {
        let mol = molecule();
        let site = |conformer, atom| Site { conformer, atom };
        let mut controls = Settings {
            stage_one_equivalences: vec![
                vec![site(1, 1), site(0, 1)],
                vec![site(1, 0), site(0, 0)],
            ],
            stage_two_free: vec![site(1, 1), site(0, 1), site(1, 0), site(0, 0)],
            stage_two_equivalences: vec![],
        };
        let ctx = Ctx::new().with_memory_limit(MAPPING_BYTES);
        let points = [[0., 2., 0.], [-3., 1., 0.], [3., 1., 0.]];
        let samples = [Samples {
            molecule: &mol,
            points: &points,
            potential: &[0.; 3],
            weight: 1.,
        }; 2];
        for (skipped, variables) in [(false, [2, 4]), (true, [2, 0])] {
            if skipped {
                controls.stage_two_free.clear();
            }
            let planned = plan(&ctx, &[&mol; 2], &controls).unwrap();
            assert_eq!(planned.variables, variables);
            assert_eq!(plan(&ctx, &[&mol; 2], &planned.settings).unwrap(), planned);
            // Independent quote: four atom occurrences, two charge equations.
            let dimension = if skipped { 4_u64 } else { 6_u64 };
            let expected = (5 << 20) + 192 * dimension.pow(2) + 128 * 4 + 16 * 4;
            assert_eq!(planned.sample_workspace_bytes, expected);
            assert_eq!(
                planned.density_workspace_bytes,
                (20 << 20) + 64 * 4096 * 4 + expected
            );
            let exact = Ctx::new().with_memory_limit(expected);
            let fit = mapped::fit_samples(&exact, &samples, &controls).unwrap();
            assert_eq!(
                [fit.stage_one.variables, fit.stage_two.variables],
                variables
            );
            assert_eq!(fit.stage_two_skipped, skipped);
            assert_eq!(exact.memory().used(), 0);
            // The tensor scratch guard ignores sub-threshold allocations;
            // the exact owner accounts even a single byte.
            let occupied = exact.reserve_memory(1).unwrap();
            assert_eq!(
                mapped::fit_samples(&exact, &samples, &controls)
                    .unwrap_err()
                    .code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(exact.memory().used(), 1);
            drop(occupied);
            assert_eq!(exact.memory().used(), 0);
        }
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn planning_enforces_the_variable_limit_in_each_stage_before_dense_admission() {
        let mol = Molecule::new(
            (0..256)
                .map(|i| Atom::new("H", Point::bohr(f64::from(i), 0., 0.)).unwrap())
                .collect(),
            0,
            1,
        )
        .unwrap();
        let ctx = Ctx::new().with_memory_limit(MAPPING_BYTES);
        let controls = |count| Settings {
            stage_one_equivalences: (0..256)
                .map(|atom| {
                    (0..count)
                        .map(|conformer| Site { conformer, atom })
                        .collect()
                })
                .collect(),
            stage_two_free: (0..count)
                .flat_map(|conformer| (0..256).map(move |atom| Site { conformer, atom }))
                .collect(),
            stage_two_equivalences: vec![],
        };
        let accepted = plan(&ctx, &[&mol; 2], &controls(2)).unwrap();
        assert_eq!(accepted.variables, [256, 512]);
        assert_eq!(
            accepted.sample_workspace_bytes,
            (5 << 20) + 192 * 514_u64.pow(2) + 128 * 512 + 16 * 256_u64.pow(2)
        );
        // Stage one is bounded, but stage two would expand to 768 variables.
        assert!(plan(&ctx, &[&mol; 3], &controls(3)).is_err());
        let mut independent = controls(3);
        independent.stage_one_equivalences.clear();
        independent.stage_two_free.clear();
        assert!(plan(&ctx, &[&mol; 3], &independent).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn planning_refuses_invalid_molecules_classes_memory_and_cancellation() {
        let mol = molecule();
        let ctx = Ctx::new();
        assert!(plan(&ctx, &[], &settings()).is_err());
        assert!(plan(&ctx, &[&mol; 65], &settings()).is_err());
        let mut other = mol.clone();
        other.multiplicity = 3;
        assert!(plan(&ctx, &[&mol, &other], &settings()).is_err());
        let mut invalid = settings();
        invalid.stage_two_free.push(invalid.stage_two_free[0]);
        assert!(plan(&ctx, &[&mol], &invalid).is_err());
        let short = Ctx::new().with_memory_limit(MAPPING_BYTES - 1);
        assert_eq!(
            plan(&short, &[&mol], &settings()).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        ctx.cancel_token().cancel();
        assert_eq!(
            plan(&ctx, &[&mol], &settings()).unwrap_err().code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

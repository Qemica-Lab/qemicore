//! Bath truncation in one-shot DMET: nothing changes below the smallest
//! singular value, and the discarded weight of a truncated bath is the
//! closed form of a Schmidt pair.

mod support;

use qemicore_common::ctx::Ctx;
use qemicore_embed::Solver;
use qemicore_embed::dmet::{self, DmetResult, DmetSettings};
use support::{hartree_fock, hydrogen_chain};

/// Hydrogen atoms along z at the given successive spacings, in bohr.
fn spaced(spacings: &[f64]) -> Vec<(&'static str, [f64; 3])> {
    let mut z = 0.0;
    let mut atoms = vec![("H", [0.0, 0.0, 0.0])];
    for spacing in spacings {
        z += spacing;
        atoms.push(("H", [0.0, 0.0, z]));
    }
    atoms
}

fn bits(result: &DmetResult) -> Vec<u64> {
    let mut out = vec![
        result.energy_total.to_bits(),
        result.chemical_potential.to_bits(),
        u64::from(result.potential_evaluations),
    ];
    for fragment in &result.fragments {
        out.push(fragment.energy.to_bits());
        out.push(fragment.electrons.to_bits());
        out.extend(fragment.singular_values.iter().map(|s| s.to_bits()));
    }
    out
}

/// A truncation threshold of zero, or anywhere below the smallest kept
/// singular value (here `0.224`, so up to the ceiling of `0.1`), discards
/// nothing and changes no bit of the result.
#[test]
fn a_threshold_below_every_singular_value_changes_no_bit() {
    let ctx = Ctx::new();
    let chain = hartree_fock(&ctx, &hydrogen_chain(6, 1.4), "STO-3G");
    let fragments = [vec![0, 1], vec![2, 3], vec![4, 5]];
    for solver in [Solver::Casci, Solver::MeanField, Solver::Ccsd] {
        let plain = DmetSettings {
            solver,
            ..DmetSettings::default()
        };
        let reference =
            dmet::run(&ctx, &chain.reference(), &fragments, plain).expect("untruncated");
        let smallest = reference
            .fragments
            .iter()
            .flat_map(|f| f.singular_values.iter().copied())
            .fold(f64::INFINITY, f64::min);
        assert!(smallest > 0.1, "{smallest}");
        for truncation in [0.0, 0.05, 0.1] {
            let truncated = dmet::run(
                &ctx,
                &chain.reference(),
                &fragments,
                DmetSettings {
                    bath_truncation: truncation,
                    ..plain
                },
            )
            .expect("truncated");
            assert_eq!(bits(&reference), bits(&truncated), "{}", solver.name());
            assert!(truncated.fragments.iter().all(|f| {
                f.truncated_singular_values.is_empty() && f.discarded_weight.to_bits() == 0
            }));
        }
    }
}

/// Three H2 molecules 4 bohr apart, a molecule per fragment: the outer
/// fragments' two bath orbitals have singular values near 0.028 and are
/// discarded at a threshold of 0.03; the middle fragment's are larger and
/// kept. Each discarded bath orbital shares one electron per spin with its
/// fragment partner, the smaller occupation being `½ − (¼ − σ²)^½`, and the
/// reported weight — measured from the rounded environment's eigenvalues —
/// is the sum of those over the discarded values.
///
/// Measured, STO-3G, Eh: the exact solver's error against full CI goes from
/// `-1.5e-4` untruncated to `+3.2e-3`; the mean-field solver, exact before,
/// lies `3.65e-3` above Hartree–Fock, its electron count conserved by the
/// fitted chemical potential.
#[test]
fn a_truncated_bath_reports_what_it_kept_and_the_weight_it_discarded() {
    let ctx = Ctx::new();
    let mol = hartree_fock(&ctx, &spaced(&[1.4, 4.0, 1.4, 4.0, 1.4]), "STO-3G");
    let full_ci = mol.full_ci_total(&ctx);
    let fragments = [vec![0, 1], vec![2, 3], vec![4, 5]];
    for solver in [Solver::Casci, Solver::MeanField] {
        let settings = DmetSettings {
            solver,
            ..DmetSettings::default()
        };
        let whole = dmet::run(&ctx, &mol.reference(), &fragments, settings).expect("whole");
        let cut = dmet::run(
            &ctx,
            &mol.reference(),
            &fragments,
            DmetSettings {
                bath_truncation: 0.03,
                ..settings
            },
        )
        .expect("truncated");
        println!(
            "{}: untruncated E-FCI {:+.3e} E-HF {:+.3e}; truncated E-FCI {:+.3e} E-HF {:+.3e} mu {:+.3e}",
            solver.name(),
            whole.energy_total - full_ci,
            whole.energy_total - mol.scf_total,
            cut.energy_total - full_ci,
            cut.energy_total - mol.scf_total,
            cut.chemical_potential
        );
        for (index, (before, after)) in whole.fragments.iter().zip(&cut.fragments).enumerate() {
            if index == 1 {
                assert_eq!(after.bath_orbitals, 2);
                assert!(after.truncated_singular_values.is_empty());
                continue;
            }
            assert_eq!(after.bath_orbitals, 0);
            assert_eq!(after.truncated_singular_values, before.singular_values);
            let closed: f64 = after
                .truncated_singular_values
                .iter()
                .map(|s| 0.5 - (0.25 - s * s).sqrt())
                .sum();
            assert!(
                (after.discarded_weight - closed).abs() < 1e-10,
                "{} vs {closed}",
                after.discarded_weight
            );
            assert_eq!(after.cluster_electrons, 2);
        }
        assert!(cut.electron_error.abs() <= 1e-8);
        assert!(cut.embedding_error.is_none());
        let shift = match solver {
            Solver::MeanField => cut.energy_total - mol.scf_total,
            _ => cut.energy_total - full_ci,
        };
        assert!(shift > 1e-3 && shift < 1e-2, "{shift}");
    }
}

/// Thresholds outside `[0, 0.1]` are refused.
#[test]
fn a_truncation_threshold_out_of_range_is_refused() {
    let ctx = Ctx::new();
    let chain = hartree_fock(&ctx, &hydrogen_chain(4, 1.8), "STO-3G");
    for bad in [-1e-3, 0.2, f64::NAN, f64::INFINITY] {
        let error = dmet::run(
            &ctx,
            &chain.reference(),
            &[vec![0, 1], vec![2, 3]],
            DmetSettings {
                bath_truncation: bad,
                ..DmetSettings::default()
            },
        )
        .unwrap_err();
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(error.to_string().contains("truncation"), "{error}");
    }
}

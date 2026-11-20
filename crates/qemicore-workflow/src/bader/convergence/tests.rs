use super::{Sample, Settings, assess, plan};
use qemicore_common::{ctx::Ctx, schema::bader::BaderSpec, units::Length};

fn settings() -> Settings {
    Settings {
        initial: BaderSpec {
            spacing: Length::bohr(0.5),
            padding: Length::bohr(1.),
            association_radius: Length::bohr(0.5),
        },
        population_tolerance: 1e-3,
        count_tolerance: 1e-4,
        expansion_cells: 2,
        max_rounds: 8,
        consecutive_rounds: 2,
    }
}

fn sample(charges: [f64; 2]) -> Sample {
    Sample {
        bounds_bohr: [[-2.; 3], [2.; 3]],
        spacing_bohr: 0.5,
        counts: [8; 3],
        charges: charges.into_iter().map(Some).collect(),
        spin: None,
        electron_difference: 0.,
        spin_difference: None,
        partition_difference: 0.,
        unassigned_electrons: 0.,
        unassigned_basins: 0,
        boundary_electrons: 0.,
    }
}

#[test]
fn independent_comparisons_reject_diagonal_cancellation_and_conserved_total_counts() {
    let a = sample([0., 0.]);
    let b = sample([0.1, -0.1]);
    let c = sample([-0.1, 0.1]);
    let round = assess([a.clone(), b, c, a.clone()], settings());
    assert!(!round.passed);
    let changes = round.charge_changes.unwrap();
    assert!((changes.spacing - 0.1).abs() < 1e-15);
    assert!((changes.extent - 0.1).abs() < 1e-15);
    // No change at either spacing is not sufficient when the box changes.
    let b = sample([0.1, -0.1]);
    let round = assess([a.clone(), a, b.clone(), b], settings());
    assert!(!round.passed);
    assert_eq!(
        round.charge_changes.unwrap().spacing.to_bits(),
        0.0_f64.to_bits()
    );
}

#[test]
fn unresolved_association_raw_counts_and_spin_independently_prevent_convergence() {
    let base = [
        sample([0., 0.]),
        sample([0.; 2]),
        sample([0.; 2]),
        sample([0.; 2]),
    ];
    assert!(assess(base.clone(), settings()).passed);
    for fault in 0..8 {
        let mut samples = base.clone();
        match fault {
            0 => samples[0].charges[0] = None,
            1 => samples[1].electron_difference = 0.01,
            2 => samples[2].partition_difference = 0.01,
            3 => samples[3].unassigned_electrons = 0.01,
            4 => samples[0].charges[0] = Some(f64::NAN),
            5 => samples[1].electron_difference = f64::INFINITY,
            6 => samples[2].unassigned_basins = 1,
            _ => {
                let _ = samples[2].charges.pop();
            }
        }
        assert!(!assess(samples, settings()).passed, "fault {fault}");
    }
    let mut samples = base;
    for s in &mut samples {
        s.spin = Some(vec![Some(0.5), Some(-0.5)]);
        s.spin_difference = Some(0.);
    }
    assert!(assess(samples.clone(), settings()).passed);
    samples[1].spin = Some(vec![Some(0.6), Some(-0.6)]);
    assert!(!assess(samples.clone(), settings()).passed);
    samples[1].spin = samples[0].spin.clone();
    samples[2].spin_difference = Some(0.01);
    assert!(!assess(samples.clone(), settings()).passed);
    samples[2].spin_difference = Some(0.);
    samples[3].spin = None;
    assert!(!assess(samples, settings()).passed);
}

#[test]
fn schedule_keeps_boxes_independent_and_expands_by_fixed_physical_distance() {
    let ctx = Ctx::new();
    let mol = qemicore_mol::io::xyz::parse("He 0 0 0", 0, 1).unwrap();
    let plan = plan(&ctx, &mol, settings()).unwrap();
    assert!(plan.limit.is_some());
    assert!(!plan.rounds.is_empty() && plan.rounds.len() < 8);
    for (index, grids) in plan.rounds.iter().enumerate() {
        assert_eq!(grids[0].cell_bounds(), grids[1].cell_bounds());
        assert_eq!(grids[2].cell_bounds(), grids[3].cell_bounds());
        assert_eq!(grids[0].spacing(), grids[2].spacing());
        assert_eq!(grids[1].spacing(), grids[3].spacing());
        let small = grids[0].cell_bounds();
        let large = grids[2].cell_bounds();
        for axis in 0..3 {
            assert!((small[0][axis].as_bohr() - large[0][axis].as_bohr() - 1.).abs() < 1e-15);
            assert!((large[1][axis].as_bohr() - small[1][axis].as_bohr() - 1.).abs() < 1e-15);
        }
        if index > 0 {
            assert_eq!(
                grids[0].cell_bounds(),
                plan.rounds[index - 1][3].cell_bounds()
            );
            assert_eq!(grids[0].counts(), plan.rounds[index - 1][3].counts());
        }
    }
}

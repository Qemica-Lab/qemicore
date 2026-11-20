use super::*;
use qemicore_mol::Atom;

#[test]
fn polarizability_derivatives_obey_the_sum_rule_and_converge_with_the_step() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.1, -0.2, 0.2217)).unwrap(),
            Atom::new("H", Point::bohr(0.15, 1.4309, -0.8867)).unwrap(),
            Atom::new("H", Point::bohr(-0.1, -1.3309, -0.7867)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let coarse = polarizability_derivatives(&ctx, &mol, &basis, 2.0 * STEP).unwrap();
    let fine = polarizability_derivatives(&ctx, &mol, &basis, STEP).unwrap();
    assert!(fine.asymmetry < 1e-7, "{}", fine.asymmetry);
    assert!(fine.polarizability[0][0] > 0.0 && fine.polarizability[2][2] > 0.0);
    let mut largest = 0.0_f64;
    let mut change = 0.0_f64;
    for b in 0..9 {
        for k in 0..3 {
            for l in 0..3 {
                largest = largest.max(fine.derivative[b][k][l].abs());
                change = change.max((fine.derivative[b][k][l] - coarse.derivative[b][k][l]).abs());
            }
        }
    }
    eprintln!(
        "dα/dR: largest {largest:.3}, step-halving change {change:.1e}, sum rule {:.1e}",
        fine.sum_rule
    );
    // O(h²): halving the step moves the derivative by 3/4 of the coarse
    // truncation error, small against the derivative itself.
    assert!(change < 1e-4 * largest.max(1.0), "{change}");
    assert!(fine.sum_rule < 1e-5, "{}", fine.sum_rule);
}

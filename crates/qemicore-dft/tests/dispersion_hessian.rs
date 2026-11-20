//! The dispersion Hessian: central differences of the analytic D3(BJ) and
//! D4 gradients, and the properties a Hessian must have.
//!
//! - **Step error.** The `h = 1e-4` Bohr stencil against a Richardson
//!   extrapolation of the `h` and `h/2` stencils (`(4 H(h/2) − H(h)) / 3`,
//!   whose own error is `O(h⁴)`): the difference is the stencil's error.
//! - **Second differences of the energy.** The diagonal against
//!   `(E(+δ) − 2E + E(−δ)) / δ²` at `δ = 1e-3` Bohr, an independent route
//!   through the energy alone.
//! - **Symmetry and invariance.** Exactly symmetric; every row sums to zero
//!   along each axis (translation), to the stencil's error.

// The step is an exact contract; the PySCF values are Python `repr` verbatim.
#![allow(clippy::float_cmp, clippy::excessive_precision)]

mod dispersion_crosscheck_support;

use dispersion_crosscheck_support as fixtures;
use qemicore_common::ctx::Ctx;
use qemicore_dft::dispersion::d3::{self, Cutoffs, Derivatives, Parameters};
use qemicore_dft::dispersion::d4;
use qemicore_dft::dispersion::hessian::{self, Hessian, STEP};
use qemicore_mol::{Atom, Point};

fn atoms(list: &[(u32, [f64; 3])]) -> Vec<Atom> {
    list.iter()
        .map(|&(z, r)| Atom {
            z,
            position: Point::bohr(r[0], r[1], r[2]),
        })
        .collect()
}

/// Water, Bohr.
fn water() -> Vec<Atom> {
    atoms(&[
        (8, [0.0, 0.0, 0.221_103_6]),
        (1, [0.0, 1.430_522_5, -0.882_525_7]),
        (1, [0.0, -1.430_522_5, -0.882_525_7]),
    ])
}

enum Model {
    D3Atm,
    D4,
}

fn hessian_of(model: &Model, mol: &[Atom], step: f64) -> Hessian {
    let ctx = Ctx::new();
    match model {
        Model::D3Atm => d3::hessian(
            &ctx,
            mol,
            &Parameters::for_functional("B3LYP")
                .and_then(Parameters::with_three_body)
                .unwrap(),
            Cutoffs::default(),
            step,
        ),
        Model::D4 => d4::hessian(
            &ctx,
            mol,
            0,
            &d4::parameters_for_functional("B3LYP").unwrap(),
            d4::default_cutoffs(),
            step,
        ),
    }
    .unwrap()
}

fn energy_of(model: &Model, mol: &[Atom]) -> f64 {
    let ctx = Ctx::new();
    match model {
        Model::D3Atm => d3::run(
            &ctx,
            mol,
            &Parameters::for_functional("B3LYP")
                .and_then(Parameters::with_three_body)
                .unwrap(),
            Cutoffs::default(),
            Derivatives::Energy,
        ),
        Model::D4 => d4::run(
            &ctx,
            mol,
            0,
            &d4::parameters_for_functional("B3LYP").unwrap(),
            d4::default_cutoffs(),
            Derivatives::Energy,
        ),
    }
    .unwrap()
    .energy
}

fn systems() -> Vec<(&'static str, Vec<Atom>)> {
    vec![
        ("water", water()),
        ("water dimer", atoms(&fixtures::WATER_DIMER)),
        ("benzene", atoms(&fixtures::BENZENE)),
    ]
}

#[test]
fn the_default_step_is_converged_against_richardson_extrapolation() {
    for model in [Model::D3Atm, Model::D4] {
        for (name, mol) in systems() {
            let h = hessian_of(&model, &mol, STEP);
            let half = hessian_of(&model, &mol, STEP / 2.0);
            let n = 3 * mol.len();
            let mut error = 0.0_f64;
            let mut largest = 0.0_f64;
            for i in 0..n {
                for j in 0..n {
                    let richardson = (4.0 * half.matrix.get(i, j) - h.matrix.get(i, j)) / 3.0;
                    error = error.max((h.matrix.get(i, j) - richardson).abs());
                    largest = largest.max(h.matrix.get(i, j).abs());
                }
            }
            println!(
                "{name}: step error {error:.2e} Eh/bohr^2 against a largest element {largest:.2e}; \
                 asymmetry {:.2e}",
                h.asymmetry
            );
            assert_eq!(h.step, STEP);
            assert_eq!(h.gradient_evaluations, 6 * mol.len());
            assert!(error < 2e-10, "{name}: {error}");
            assert!(h.asymmetry < 1e-9, "{name}: {}", h.asymmetry);
        }
    }
}

#[test]
fn the_diagonal_is_the_second_difference_of_the_energy() {
    let delta = 1e-3;
    for model in [Model::D3Atm, Model::D4] {
        let mol = atoms(&fixtures::WATER_DIMER);
        let h = hessian_of(&model, &mol, STEP);
        let centre = energy_of(&model, &mol);
        let mut worst = 0.0_f64;
        for coordinate in 0..3 * mol.len() {
            let shifted = |by: f64| {
                let mut m = mol.clone();
                let p = &mut m[coordinate / 3].position;
                match coordinate % 3 {
                    0 => p.x += by,
                    1 => p.y += by,
                    _ => p.z += by,
                }
                energy_of(&model, &m)
            };
            let second = (shifted(delta) - 2.0 * centre + shifted(-delta)) / (delta * delta);
            worst = worst.max((second - h.matrix.get(coordinate, coordinate)).abs());
        }
        println!("diagonal against the energy's second difference: {worst:.2e}");
        // The energy route's own error: O(δ²) truncation plus ε E / δ² round-off.
        assert!(worst < 1e-7, "{worst}");
    }
}

#[test]
fn the_hessian_is_symmetric_and_translation_invariant() {
    for model in [Model::D3Atm, Model::D4] {
        for (name, mol) in systems() {
            let h = hessian_of(&model, &mol, STEP);
            let n = 3 * mol.len();
            let mut translation = 0.0_f64;
            for i in 0..n {
                for j in 0..n {
                    assert_eq!(
                        h.matrix.get(i, j).to_bits(),
                        h.matrix.get(j, i).to_bits(),
                        "{name} ({i}, {j})"
                    );
                }
                for axis in 0..3 {
                    let sum: f64 = (0..mol.len()).map(|b| h.matrix.get(i, 3 * b + axis)).sum();
                    translation = translation.max(sum.abs());
                }
            }
            println!("{name}: translational residual {translation:.2e}");
            assert!(translation < 1e-10, "{name}: {translation}");
        }
    }
}

#[test]
fn the_sum_with_an_electronic_hessian_is_element_by_element_and_bad_inputs_are_refused() {
    let mol = water();
    let h = hessian_of(&Model::D3Atm, &mol, STEP);
    let mut electronic = qemicore_tensor::dense::Matrix::zeros(9, 9);
    for i in 0..9 {
        for j in 0..9 {
            electronic.set(i, j, 0.1 * (i + j) as f64);
        }
    }
    let sum = h.add_to(&electronic).unwrap();
    for i in 0..9 {
        for j in 0..9 {
            assert_eq!(
                sum.get(i, j).to_bits(),
                (electronic.get(i, j) + h.matrix.get(i, j)).to_bits()
            );
        }
    }
    assert!(
        h.add_to(&qemicore_tensor::dense::Matrix::zeros(6, 6))
            .is_err()
    );
    let ctx = Ctx::new();
    let grad = |_: &Ctx, a: &[Atom]| Ok(vec![[0.0; 3]; a.len()]);
    assert!(hessian::finite_difference(&ctx, &[], STEP, grad).is_err());
    assert!(hessian::finite_difference(&ctx, &mol, 0.0, grad).is_err());
    assert!(hessian::finite_difference(&ctx, &mol, f64::NAN, grad).is_err());
    let short = |_: &Ctx, _: &[Atom]| Ok(vec![[0.0; 3]; 1]);
    assert!(hessian::finite_difference(&ctx, &mol, STEP, short).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

/// **PySCF's procedure, run independently.** PySCF 2.13's
/// `pyscf/hessian/dispersion.py` builds the D3 Hessian the same way —
/// central differences of simple-dftd3's analytic gradient, at
/// `eps = 1e-5` Bohr. That procedure, run with dftd3 1.4.0's Python
/// interface (`RationalDampingParam(method="b3lyp", atm=False)`) on PySCF's
/// water geometry (`O 0 0 0.117; H 0 ±0.757 −0.467` Å, converted by PySCF),
/// gave the diagonal and first row below (Hartree/Bohr², Python `repr`).
/// Measured here: agreement to `3.5e-12`, the two stencils' own error.
#[test]
fn the_hessian_reproduces_pyscfs_finite_difference_procedure() {
    let mol = atoms(&[
        (8, [0.0, 0.0, 0.221_097_956_574_112_24]),
        (1, [0.0, 1.430_522_676_295_752, -0.882_502_100_171_883_9]),
        (1, [0.0, -1.430_522_676_295_752, -0.882_502_100_171_883_9]),
    ]);
    let diagonal = [
        -2.028_772_367_928_515e-6,
        -2.887_032_196_494_268e-5,
        -1.839_269_314_983_777e-5,
        -4.686_341_445_834_349e-8,
        -8.719_559_754_186_625e-6,
        -8.131_599_613_085_343e-6,
        -4.686_341_445_834_381e-8,
        -8.719_559_754_186_625e-6,
        -8.131_599_613_085_343e-6,
    ];
    let first_row = [
        -2.028_772_367_928_515_2e-6,
        0.0,
        0.0,
        1.014_386_183_964_257_6e-6,
        0.0,
        0.0,
        1.014_386_183_964_257_6e-6,
        0.0,
        0.0,
    ];
    let h = d3::hessian(
        &Ctx::new(),
        &mol,
        &Parameters::for_functional("B3LYP").unwrap(),
        Cutoffs::default(),
        STEP,
    )
    .unwrap();
    let mut worst = 0.0_f64;
    for k in 0..9 {
        worst = worst.max((h.matrix.get(k, k) - diagonal[k]).abs());
        worst = worst.max((h.matrix.get(0, k) - first_row[k]).abs());
    }
    println!("against PySCF's procedure: {worst:.2e} Eh/bohr^2");
    assert!(worst < 1e-11, "{worst}");
}

//! Derived basis sets: a `.qbas` document that is not vendored becomes
//! reachable under the name its content determines, and under no other.

use qemicore_basis::BasisSet;
use qemicore_basis::auto::adapt::Plan;
use qemicore_basis::format::render;
use qemicore_basis::library::{self, DERIVED_PREFIX};
use qemicore_mol::{Atom, Molecule, Point};

fn water() -> Molecule {
    let atom = |s: &str, c: [f64; 3]| Atom::new(s, Point::angstrom(c[0], c[1], c[2])).unwrap();
    Molecule::new(
        vec![
            atom("O", [0.0, 0.0, 0.117]),
            atom("H", [0.0, 0.757, -0.467]),
            atom("H", [0.0, -0.757, -0.467]),
        ],
        0,
        1,
    )
    .unwrap()
}

/// The vendored STO-3G with one coefficient moved, re-stamped: a set that is
/// not in the library.
fn edited() -> String {
    let mut file = qemicore_basis::loader::builtin_sto3g().unwrap();
    file.name = "STO-3G edited".into();
    file.elements[0].shells[0].coefficients[0] *= 1.01;
    file.provenance.recorded_hash = file.stamp().unwrap();
    render(&file)
}

#[test]
fn a_document_is_reachable_by_the_name_its_content_determines() {
    let text = edited();
    let name = library::derived_name(&text).unwrap();
    assert!(name.starts_with(DERIVED_PREFIX));
    assert_eq!(name.len(), DERIVED_PREFIX.len() + 16);
    assert!(library::is_derived_name(&name));
    assert!(!library::is_derived_name("STO-3G"));

    // Before it is registered the name stands for nothing, and says how to
    // give it a meaning.
    let unknown = format!("{DERIVED_PREFIX}0123456789abcdef");
    let refusal = BasisSet::build(&unknown, &water()).unwrap_err().to_string();
    assert!(refusal.contains("basis_definition"), "{refusal}");

    assert_eq!(library::register_derived(&text).unwrap(), name);
    // Idempotent: the same content is the same name, once.
    assert_eq!(library::register_derived(&text).unwrap(), name);
    let basis = BasisSet::build(&name, &water()).unwrap();
    assert_eq!(basis.n_functions(), 7);
    // The set is known by its derived name, which is what a later lookup needs.
    assert_eq!(basis.name, name);
    assert_eq!(library::canonical_name(&name).unwrap(), name);
    assert!(library::covered_elements(&name).unwrap().contains(&8));
    // Spelling is folded as for any set.
    assert!(BasisSet::build(&name.to_uppercase(), &water()).is_ok());
    // The vendored sets are what they were, and a derived set is not offered
    // among them.
    assert!(!library::available_bases().contains(&name.as_str()));
    assert_eq!(
        BasisSet::build("STO-3G", &water()).unwrap().n_functions(),
        7
    );
}

#[test]
fn a_tampered_document_is_not_registered() {
    let tampered = edited().replacen("3.42525091", "3.52525091", 1);
    assert_ne!(
        tampered,
        edited(),
        "the fixture holds the digit that is changed"
    );
    assert!(library::derived_name(&tampered).is_err());
    assert!(library::register_derived(&tampered).is_err());
    assert!(library::register_derived("not a basis file").is_err());
}

#[test]
fn a_plan_expands_a_set_into_its_primitives_block_by_block() {
    let mol = water();
    let plan = Plan::new("STO-3G", &mol).unwrap();
    assert_eq!(plan.contracted_functions(), 7);
    // O: six s and three p primitives; each H: three s.
    assert_eq!(plan.primitive().n_functions(), 6 + 9 + 3 + 3);
    assert!(library::is_derived_name(plan.primitive_name()));
    assert_eq!(plan.primitive().name, plan.primitive_name());
    let blocks = plan.blocks();
    assert_eq!(
        blocks
            .iter()
            .map(|b| (b.z, b.l, b.primitives, b.functions, b.adapted))
            .collect::<Vec<_>>(),
        [(1, 0, 3, 1, true), (8, 0, 6, 2, true), (8, 1, 3, 1, true)]
    );
    assert_eq!(plan.adaptable_blocks(), 3);

    // A set whose polarisation shells are single primitives and Cartesian:
    // those blocks are carried over as published.
    let star = Plan::new("6-31G*", &mol).unwrap();
    let d = star.blocks().into_iter().find(|b| b.l == 2).unwrap();
    assert_eq!((d.primitives, d.functions, d.adapted), (1, 1, false));
    assert!(star.adaptable_blocks() > 0);
}

#[test]
fn a_plan_carries_a_set_to_other_exponents() {
    let mol = water();
    let plan = Plan::new("STO-3G", &mol).unwrap();
    let exponents = plan.exponents();
    assert_eq!(
        exponents.iter().map(Vec::len).collect::<Vec<_>>(),
        [3, 6, 3]
    );

    // The closed-form metric: unit diagonal, symmetric, and the textbook
    // value for two s primitives.
    let metrics = plan.analytic_metrics(&exponents).unwrap();
    for (block, given) in metrics.iter().zip(&exponents) {
        for (i, row) in block.iter().enumerate() {
            assert!((row[i] - 1.0).abs() < 1e-15);
            for (j, &value) in row.iter().enumerate() {
                assert!((value - block[j][i]).abs() < 1e-15);
                assert!(value > 0.0 && value <= 1.0 + 1e-15);
            }
        }
        let (a, b) = (given[0], given[1]);
        let l = if block.len() == 3 && given == &exponents[2] {
            1.0
        } else {
            0.0
        };
        assert!((block[0][1] - (2.0 * (a * b).sqrt() / (a + b)).powf(l + 1.5)).abs() < 1e-15);
    }

    // Carried to the same exponents, the functions span what they spanned:
    // the file is the same set, so it has the same derived name.
    let ctx = qemicore_common::ctx::Ctx::new();
    let start = plan
        .orthonormalised(&plan.published(&metrics).unwrap(), &metrics)
        .unwrap();
    let same = plan.refit(&ctx, &start, &exponents).unwrap();
    let (again, before) = (
        plan.file(&same, "note").unwrap().file,
        plan.file(&start, "note").unwrap().file,
    );
    // A coefficient that is exactly zero is not written, so the two files
    // are compared exponent by exponent, an absent one being zero.
    let weight = |shell: &qemicore_basis::format::ShellSpec, exponent: f64| -> f64 {
        shell
            .exponents
            .iter()
            .zip(&shell.coefficients)
            .find(|(e, _)| e.to_bits() == exponent.to_bits())
            .map_or(0.0, |(_, c)| *c)
    };
    for (a, b) in again.elements.iter().zip(&before.elements) {
        assert_eq!(a.shells.len(), b.shells.len());
        for (x, y) in a.shells.iter().zip(&b.shells) {
            for &exponent in x.exponents.iter().chain(&y.exponents) {
                let (p, q) = (weight(x, exponent), weight(y, exponent));
                assert!((p - q).abs() < 1e-12, "{p} against {q} at {exponent}");
            }
        }
    }

    // Other exponents: the same shape, another primitive basis, another file.
    let moved: Vec<Vec<f64>> = exponents
        .iter()
        .map(|block| block.iter().map(|e| e * 1.1).collect())
        .collect();
    let other = plan.with_exponents(&mol, &moved).unwrap();
    assert_eq!(other.exponents(), moved);
    assert_eq!(
        other.primitive().n_functions(),
        plan.primitive().n_functions()
    );
    assert_ne!(other.primitive_name(), plan.primitive_name());
    assert_eq!(other.blocks(), plan.blocks());
    let carried = plan.refit(&ctx, &start, &moved).unwrap();
    let trial = plan.file_at(&carried, &moved, "note").unwrap();
    assert_ne!(trial.text, plan.file(&start, "note").unwrap().text);
    assert_eq!(
        BasisSet::build(&library::register_derived(&trial.text).unwrap(), &mol)
            .unwrap()
            .n_functions(),
        7
    );

    // Malformed exponents are refused.
    assert!(plan.with_exponents(&mol, &moved[..2]).is_err());
    let mut negative = moved.clone();
    negative[0][0] = -1.0;
    assert!(plan.with_exponents(&mol, &negative).is_err());
    assert!(plan.analytic_metrics(&negative).is_err());
}

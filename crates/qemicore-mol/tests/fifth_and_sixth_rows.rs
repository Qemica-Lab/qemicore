//! Rb-Rn identity, default masses and radii, and the isotope data that stay H-Ar.
use qemicore_mol::{Atom, Molecule, Point, element, io, isotope, molecule, radii, validate};

#[test]
fn rubidium_to_radon_identity_round_trips() {
    let symbols = [
        "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb",
        "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy",
        "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl",
        "Pb", "Bi", "Po", "At", "Rn",
    ];
    for (z, symbol) in (37..=86).zip(symbols) {
        assert_eq!(element::atomic_number(symbol).unwrap(), z, "{symbol}");
        assert_eq!(element::symbol(z).unwrap(), symbol);
        assert!(element::mass(z).is_ok(), "{symbol}");
    }
    let mol = io::parse("I 0 0 0\nI 0 0 2.67", io::Format::Xyz, 0, 1).unwrap();
    assert_eq!(mol.n_electrons().unwrap(), 106);
    assert_eq!(mol.formula(), "I2");
    for symbol in ["Fr", "Ra", "Ac", "U"] {
        let error = element::atomic_number(symbol).unwrap_err();
        assert!(format!("{error}").contains("H-Rn"), "{error}");
    }
}

#[test]
fn heavy_default_masses_are_not_isotope_registrations() {
    let mol = Molecule::new(
        vec![Atom::new("Au", Point::bohr(0., 0., 0.)).unwrap()],
        0,
        2,
    )
    .unwrap();
    assert!((element::mass(79).unwrap() - 196.966_568_7).abs() < 1e-12);
    assert_eq!(
        molecule::masses_u(&mol, None).unwrap(),
        [element::mass(79).unwrap()]
    );
    for error in [
        isotope::named("Au-197").unwrap_err(),
        isotope::lookup(79, 197).unwrap_err(),
    ] {
        assert!(
            format!("{error}").contains("Au (Z = 79): isotope data beyond Ar not vendored"),
            "{error}"
        );
    }
    assert_eq!(molecule::masses_u(&mol, Some(&[197.])).unwrap(), [197.]);
}

#[test]
fn heavy_radii_feed_the_geometry_checks_and_promethium_has_no_contact_radius() {
    let mol = io::parse("I 0 0 0\nH 0 0 1.61", io::Format::Xyz, 0, 1).unwrap();
    let table = radii::cordero();
    assert!(table.get(53).is_some() && radii::van_der_waals(53).is_some());
    let findings = validate::check(&mol, &table, &validate::Policy::default());
    assert!(
        findings.is_empty(),
        "an ordinary H-I bond is not a finding: {findings:?}"
    );
    assert!(table.get(61).is_some(), "Pm has a Cordero covalent radius");
    assert!(radii::van_der_waals(61).is_none(), "no source prints Pm's");
    for z in (37..=86).filter(|&z| z != 61) {
        assert!(radii::van_der_waals(z).is_some(), "Z = {z}");
    }
}

//! K-Kr identity, default masses and radii, and the isotope data that stay H-Ar.
use qemicore_mol::{Atom, Molecule, Point, element, io, isotope, molecule, radii, validate};

#[test]
fn fourth_row_xyz_identity_round_trips_without_altering_physical_electrons() {
    let mol = io::parse("Fe 0 0 0\nCl 0 0 2.38", io::Format::Xyz, 0, 6).unwrap();
    assert_eq!(mol.atoms[0].symbol().unwrap(), "Fe");
    assert_eq!(mol.n_electrons().unwrap(), 43);
    assert_eq!(mol.formula(), "ClFe");
    assert_eq!(mol.occupation().unwrap().alpha, 24);
    assert_eq!(mol.occupation().unwrap().beta, 19);
    for (z, symbol) in (19..=36).zip([
        "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As",
        "Se", "Br", "Kr",
    ]) {
        assert_eq!(element::atomic_number(symbol).unwrap(), z, "{symbol}");
        assert_eq!(element::symbol(z).unwrap(), symbol);
    }
    for symbol in ["Fr", "X", ""] {
        assert!(element::atomic_number(symbol).is_err(), "{symbol}");
    }
    for z in [0, 87, u32::MAX] {
        assert!(element::symbol(z).is_err(), "{z}");
    }
}

#[test]
fn default_masses_reach_krypton_and_isotopes_stay_at_argon() {
    let mol = Molecule::new(
        vec![Atom::new("Fe", Point::bohr(0., 0., 0.)).unwrap()],
        0,
        5,
    )
    .unwrap();
    assert!((element::mass(26).unwrap() - 55.934_937_5).abs() < 1e-12);
    assert_eq!(
        molecule::masses_u(&mol, None).unwrap(),
        [element::mass(26).unwrap()]
    );
    // The default mass is not an isotope registration.
    for error in [
        isotope::named("Fe-56").unwrap_err(),
        isotope::lookup(26, 56).unwrap_err(),
    ] {
        assert!(
            format!("{error}").contains("isotope data beyond Ar not vendored"),
            "{error}"
        );
    }
    // A caller-supplied synthetic mass is still permitted and still validated.
    assert_eq!(molecule::masses_u(&mol, Some(&[50.])).unwrap(), [50.]);
    assert!(molecule::masses_u(&mol, Some(&[f64::NAN])).is_err());
}

#[test]
fn fourth_row_radii_feed_the_geometry_checks() {
    let mol = io::parse("Fe 0 0 0\nCl 0 0 2.19", io::Format::Xyz, 0, 6).unwrap();
    let table = radii::cordero();
    assert!(table.get(26).is_some());
    assert!(radii::van_der_waals(26).is_some());
    let findings = validate::check(&mol, &table, &validate::Policy::default());
    assert!(
        findings.is_empty(),
        "an ordinary Fe-Cl bond is not a finding: {findings:?}"
    );
    assert!(qemicore_mol::topology::Topology::new(&mol, &[], &[], &[]).is_ok());
    let francium = Molecule::new(
        vec![Atom {
            z: 87,
            position: Point::bohr(0., 0., 0.),
        }],
        0,
        2,
    )
    .unwrap();
    assert!(
        validate::check(&francium, &table, &validate::Policy::default())
            .iter()
            .any(|f| matches!(f, validate::Finding::RadiusUnavailable { z: 87, .. }))
    );
}

use super::*;
use qemicore_mol::{Atom, Point};

#[test]
fn composite_keeps_physical_atoms_and_exact_embedded_light_shells() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(1., 2., 3.)).unwrap(),
            Atom::new("Cl", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("He", Point::bohr(-1., 2., 3.)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let pair = build(&ctx, " lanl2dz+6-31g ", &mol).unwrap();
    assert_eq!(pair.molecule(), &mol);
    assert_eq!(pair.removed_core_electrons(), 10);
    assert_eq!(pair.occupation(), Occupation { alpha: 5, beta: 5 });
    assert_eq!(pair.basis().n_functions(), 12);
    assert_eq!(pair.entry().name, "LANL2DZ+6-31G");
    assert_eq!(pair.entry().elements, [1, 2, 11, 17, 26]);
    assert_ne!(pair.entry().data_hash, entries()[0].data_hash);
    for (index, start) in [(0, 0), (2, 6)] {
        let atom = &mol.atoms[index];
        let single = Molecule::new(vec![atom.clone()], 0, if atom.z == 1 { 2 } else { 1 }).unwrap();
        let basis = BasisSet::build("6-31G", &single).unwrap();
        for (actual, expected) in pair.basis().shells[start..start + 2]
            .iter()
            .zip(basis.shells)
        {
            assert_eq!(actual.atom, index);
            assert_eq!(actual.center, expected.center);
            assert_eq!(actual.exponents, expected.exponents);
            assert_eq!(actual.coefficients, expected.coefficients);
            assert_eq!(actual.pure, expected.pure);
        }
        let potential = &pair.potentials()[index];
        assert_eq!(potential.local().core_electrons(), 0);
        assert_eq!(potential.local().effective_charge(), atom.z);
        assert!(potential.local().terms().is_empty());
        assert!(potential.channels().is_empty());
    }
    assert_eq!(pair.potentials()[1].local().effective_charge(), 7);
    assert_eq!(pair.entry().license, "BSD-3-Clause");
    assert!(pair.entry().citations.contains(&"doi:10.1063/1.1674902"));
    assert!(BasisSet::build(pair.entry().name, &mol).is_err());
}

#[test]
fn composite_preserves_every_legacy_heavy_shell_and_potential() {
    let ctx = Ctx::new();
    for (symbol, mult) in [("Na", 2), ("Cl", 2), ("Fe", 5)] {
        let mol = Molecule::new(
            vec![Atom::new(symbol, Point::bohr(1., -1., 2.)).unwrap()],
            0,
            mult,
        )
        .unwrap();
        let old = build(&ctx, "LANL2DZ", &mol).unwrap();
        let new = build(&ctx, "LANL2DZ+6-31G", &mol).unwrap();
        assert_eq!(old.potentials(), new.potentials());
        assert_eq!(old.occupation(), new.occupation());
        assert_eq!(old.basis().shells.len(), new.basis().shells.len());
        for (a, b) in old.basis().shells.iter().zip(&new.basis().shells) {
            assert_eq!(
                (a.l, a.atom, a.center, a.pure),
                (b.l, b.atom, b.center, b.pure)
            );
            assert_eq!(a.exponents, b.exponents);
            assert_eq!(a.coefficients, b.coefficients);
        }
    }
}

#[test]
fn composite_constructor_budget_refunds_and_refuses_implicit_substitutions() {
    let name = "LANL2DZ+6-31G";
    let mol = Molecule::new(
        vec![
            Atom::new("Na", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(0., 0., 3.)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let bytes = workspace_bytes(&Ctx::new(), name, 2).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let child = ctx.reserve_memory(bytes).unwrap();
    let pair = build(&child, name, &mol).unwrap();
    drop(child);
    assert_eq!(ctx.memory().used(), bytes);
    drop(pair);
    assert_eq!(ctx.memory().used(), 0);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(build(&ctx, name, &mol).unwrap_err().code(), "MEM_EXCEEDED");
    drop(held);
    assert_eq!(
        build(&Ctx::new().with_memory_limit(bytes - 1), name, &mol)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(
        build(&ctx, "LANL2DZ", &mol).unwrap_err().code(),
        "UNSUPPORTED"
    );
    let mut unsupported = mol.clone();
    unsupported.atoms[1] = Atom::new("Li", Point::bohr(0., 0., 3.)).unwrap();
    assert_eq!(
        build(&ctx, name, &unsupported).unwrap_err().code(),
        "UNSUPPORTED"
    );
    ctx.cancel_token().cancel();
    assert_eq!(build(&ctx, name, &mol).unwrap_err().code(), "CANCELLED");
    assert_eq!(ctx.memory().used(), 0);
}

fn molecule() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("Na", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("Cl", Point::bohr(0., 0., 4.5)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap()
}

#[test]
fn complete_raw_pair_is_stamped_with_provenance_and_conventions() {
    assert_eq!(data_hash().unwrap(), DATA_HASH);
    verify_data().unwrap();
    let entry = &entries()[0];
    assert_eq!(entry.elements, [11, 17, 26]);
    assert_eq!(entry.upstream_revision, REVISION);
    assert!(entry.citations.contains(&"doi:10.1063/1.448800"));
    assert!(entry.citations.contains(&"doi:10.1063/1.448975"));
    assert_eq!(entry.license, "BSD-3-Clause");
    assert!(license().contains("Copyright (c) 2020"));
    assert!(license().contains("POSSIBILITY OF SUCH DAMAGE."));
    assert_eq!(entry.data_hash.len(), 64);
}

#[test]
fn variable_contractions_preserve_the_complete_legacy_nacl_hash() {
    let citations: Vec<_> = CITATIONS
        .iter()
        .filter(|&&s| s != "doi:10.1063/1.448975")
        .collect();
    let legacy = content_hash(&(
        "LANL2DZ", "Basis Set Exchange", "0", REVISION, "BSD-3-Clause", citations,
        "spherical; normalized orbital primitives; local d; actual powers; s/p delta-from-local; raw ECP coefficients",
        &lanl2dz::DATA[..2],
    ), "embedded-ecp-pair/1").unwrap().to_string();
    assert_eq!(
        legacy,
        "0c42beac562c5bd77c7632e39f4af5601d67bf65741682bd6586ce4c2d3df1e6"
    );
    assert_ne!(legacy, DATA_HASH);
}

#[test]
fn iron_general_contractions_fit_the_owned_budget_and_keep_valence_identity() {
    let mol = Molecule::new(
        vec![Atom::new("Fe", Point::bohr(1., -2., 3.)).unwrap()],
        0,
        5,
    )
    .unwrap();
    let bytes = workspace_bytes(&Ctx::new(), "LANL2DZ", 1).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let pair = build(&ctx, "LANL2DZ", &mol).unwrap();
    assert_eq!(pair.molecule(), &mol);
    assert_eq!(pair.molecule().n_electrons().unwrap(), 26);
    assert_eq!(pair.removed_core_electrons(), 10);
    assert_eq!(pair.occupation(), Occupation { alpha: 10, beta: 6 });
    assert_eq!(pair.basis().n_functions(), 22);
    assert_eq!(
        pair.basis().shells.iter().map(|s| s.l).collect::<Vec<_>>(),
        [0, 0, 0, 1, 1, 1, 2, 2]
    );
    assert!(
        pair.basis()
            .shells
            .iter()
            .all(|s| s.pure && s.exponents.len() == 5 && s.center == mol.atoms[0].position)
    );
    assert_eq!(pair.potentials()[0].local().effective_charge(), 16);
    assert_eq!(ctx.memory().used(), bytes);
    drop(pair);
    assert_eq!(ctx.memory().used(), 0);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        build(&ctx, "LANL2DZ", &mol).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    assert!(BasisSet::build("LANL2DZ", &mol).is_err());
}

#[test]
fn physical_identity_and_valence_occupations_remain_distinct() {
    let ctx = Ctx::new();
    let mol = molecule();
    for name in ["LANL2DZ", "lanl2dz", " LANL2DZ "] {
        let pair = build(&ctx, name, &mol).unwrap();
        assert_eq!(pair.molecule().atoms, mol.atoms);
        assert_eq!(pair.molecule().charge, 0);
        assert_eq!(pair.molecule().n_electrons().unwrap(), 28);
        assert_eq!(pair.removed_core_electrons(), 20);
        assert_eq!(pair.occupation(), Occupation { alpha: 4, beta: 4 });
        assert_eq!(pair.basis().n_functions(), 16);
        assert_eq!(pair.basis().shells.len(), 8);
        let charges: Vec<_> = pair
            .potentials()
            .iter()
            .map(|p| p.local().effective_charge())
            .collect();
        assert_eq!(charges, [1, 7]);
        assert_eq!(pair.entry().data_hash, DATA_HASH);
        drop(pair);
        assert_eq!(ctx.memory().used(), 0);
    }
    assert!(BasisSet::build("LANL2DZ", &mol).is_err());
    assert!(BasisSet::build("LANL2DZ (paired Na/Cl valence)", &mol).is_err());
}

#[test]
fn pairing_tracks_reordered_and_moved_physical_atoms() {
    let ctx = Ctx::new();
    let a = build(&ctx, "LANL2DZ", &molecule()).unwrap();
    let mut mol = molecule();
    mol.atoms.reverse();
    for atom in &mut mol.atoms {
        atom.position.x += 1.;
        atom.position.y -= 2.;
    }
    let b = build(&ctx, "LANL2DZ", &mol).unwrap();
    for (index, atom) in mol.atoms.iter().enumerate() {
        assert_eq!(b.potentials()[index].local().atomic_number(), atom.z);
        assert_eq!(b.potentials()[index], a.potentials()[1 - index]);
        for (shell, old) in b.basis().shells[4 * index..4 * index + 4]
            .iter()
            .zip(&a.basis().shells[4 * (1 - index)..4 * (1 - index) + 4])
        {
            assert_eq!(shell.atom, index);
            assert_eq!(shell.center, atom.position);
            assert_eq!(shell.l, old.l);
            assert_eq!(shell.exponents, old.exponents);
            assert_eq!(shell.coefficients, old.coefficients);
            assert!(shell.pure);
        }
    }
}

#[test]
fn exact_short_live_and_ancestor_budgets_have_owned_lifetimes() {
    let mol = molecule();
    let bytes = workspace_bytes(&Ctx::new(), "LANL2DZ", mol.len()).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let pair = build(&ctx, "LANL2DZ", &mol).unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    assert_eq!(
        build(&ctx, "LANL2DZ", &mol).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(pair);
    assert_eq!(ctx.memory().used(), 0);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        build(&ctx, "LANL2DZ", &mol).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 1);
    drop(held);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        build(&short, "LANL2DZ", &mol).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let child = ctx.reserve_memory(bytes).unwrap();
    let pair = build(&child, "LANL2DZ", &mol).unwrap();
    drop(child);
    assert_eq!(ctx.memory().used(), bytes);
    drop(pair);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn unsupported_elements_and_malformed_molecules_never_fall_back() {
    let ctx = Ctx::new();
    let hydrogen =
        Molecule::new(vec![Atom::new("H", Point::bohr(0., 0., 0.)).unwrap()], 0, 2).unwrap();
    assert_eq!(
        build(&ctx, "LANL2DZ", &hydrogen).unwrap_err().code(),
        "UNSUPPORTED"
    );
    assert_eq!(
        build(&ctx, "STO-3G", &hydrogen).unwrap_err().code(),
        "UNSUPPORTED"
    );
    let mut mixed = molecule();
    mixed.atoms[0] = Atom::new("H", Point::bohr(0., 0., 0.)).unwrap();
    assert_eq!(
        build(&ctx, "LANL2DZ", &mixed).unwrap_err().code(),
        "UNSUPPORTED"
    );
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for axis in 0..3 {
            let mut invalid = molecule();
            match axis {
                0 => invalid.atoms[0].position.x = value,
                1 => invalid.atoms[0].position.y = value,
                _ => invalid.atoms[0].position.z = value,
            }
            assert!(build(&ctx, "LANL2DZ", &invalid).is_err());
            assert_eq!(ctx.memory().used(), 0);
        }
    }
    let mut invalid = molecule();
    invalid.multiplicity = 0;
    assert!(build(&ctx, "LANL2DZ", &invalid).is_err());
    for count in [0, MAX_ATOMS + 1, usize::MAX] {
        assert!(workspace_bytes(&ctx, "LANL2DZ", count).is_err());
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn impossible_valence_occupations_refund_after_construction() {
    let ctx = Ctx::new();
    let atom = Atom::new("Na", Point::bohr(0., 0., 0.)).unwrap();
    for (charge, mult) in [(2, 2), (1, 1), (0, 4)] {
        let mol = Molecule::new(vec![atom.clone()], charge, mult).unwrap();
        assert!(build(&ctx, "LANL2DZ", &mol).is_err(), "{charge}/{mult}");
        assert_eq!(ctx.memory().used(), 0);
    }
    let overfilled = Molecule::new(
        vec![Atom::new("Cl", Point::bohr(0., 0., 0.)).unwrap()],
        -10,
        2,
    )
    .unwrap();
    assert!(build(&ctx, "LANL2DZ", &overfilled).is_err());
    assert_eq!(ctx.memory().used(), 0);
    for (charge, mult, alpha, beta) in [(0, 2, 1, 0), (-1, 1, 1, 1)] {
        let mol = Molecule::new(vec![atom.clone()], charge, mult).unwrap();
        let pair = build(&ctx, "LANL2DZ", &mol).unwrap();
        assert_eq!(pair.occupation(), Occupation { alpha, beta });
        assert_eq!(pair.molecule().charge, charge);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn cancellation_is_refused_without_publication_or_retained_storage() {
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert_eq!(
        workspace_bytes(&ctx, "LANL2DZ", 2).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(
        build(&ctx, "LANL2DZ", &molecule()).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

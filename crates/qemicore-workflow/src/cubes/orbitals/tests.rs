//! Spelling rules against a written-out table, and column selection against an
//! analytic Gaussian: neither reference is the resolver itself.
use super::super::{CubeGrid, SpinDensity, render_with_orbitals};
use super::*;
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_mol::Molecule;

const ALPHA_HOMO: Field = Field::SpinOrbital(Spin::Alpha, Which::Homo);
const ALPHA_LUMO: Field = Field::SpinOrbital(Spin::Alpha, Which::Lumo);
const BETA_HOMO: Field = Field::SpinOrbital(Spin::Beta, Which::Homo);
const BETA_LUMO: Field = Field::SpinOrbital(Spin::Beta, Which::Lumo);

fn message(error: &QError) -> String {
    assert_eq!(error.code(), "INVALID_INPUT");
    error.to_string()
}

#[test]
fn every_spelling_parses_to_one_canonical_name_and_one_file() {
    for (written, field, name, file) in [
        (" ALPHA-HOMO ", ALPHA_HOMO, "alpha-homo", "alpha-homo.cube"),
        ("alpha-lumo", ALPHA_LUMO, "alpha-lumo", "alpha-lumo.cube"),
        ("Beta-Homo", BETA_HOMO, "beta-homo", "beta-homo.cube"),
        ("beta-lumo", BETA_LUMO, "beta-lumo", "beta-lumo.cube"),
        (
            "Alpha:5",
            Field::SpinOrbital(Spin::Alpha, Which::Index(5)),
            "alpha:5",
            "alpha-5.cube",
        ),
        (
            "beta:12",
            Field::SpinOrbital(Spin::Beta, Which::Index(12)),
            "beta:12",
            "beta-12.cube",
        ),
    ] {
        let parsed = Field::parse(written).unwrap();
        assert_eq!(parsed, field);
        assert_eq!(parsed.name(), name);
        assert_eq!(parsed.file_name(), file);
        assert!(parsed.needs_orbitals());
        // The canonical name is a fixed point, which is what lets it be hashed.
        assert_eq!(Field::parse(&parsed.name()).unwrap(), parsed);
        assert!(parsed.name().len() <= 32);
    }
    for written in [
        "alpha:0",
        "beta:0",
        "alpha:x",
        "beta:",
        "alpha:-1",
        "alpha",
        "beta-",
        "alpha-mo",
        "alphahomo",
        "gamma-homo",
        "alpha-homo-1",
        "alpha:1:2",
    ] {
        message(&Field::parse(written).unwrap_err());
    }
    let unknown = message(&Field::parse("up-homo").unwrap_err());
    for spelling in ["alpha-homo", "beta-lumo", "alpha:<n>", "beta:<n>", "mo:<n>"] {
        assert!(unknown.contains(spelling), "{unknown}");
    }
}

/// The table the module documentation states, written out cell by cell.
#[test]
fn each_reference_accepts_exactly_its_own_spellings_before_any_orbitals_exist() {
    let plain = [Field::Homo, Field::Lumo, Field::Orbital(2)];
    let frontier = [ALPHA_HOMO, ALPHA_LUMO, BETA_HOMO, BETA_LUMO];
    let indexed = [
        Field::SpinOrbital(Spin::Alpha, Which::Index(2)),
        Field::SpinOrbital(Spin::Beta, Which::Index(2)),
    ];
    let densities = [Field::Density, Field::SpinDensity, Field::Potential];
    let accepted = |reference, field| admit(&[field], reference, [3, 2]).is_ok();
    for field in densities {
        for reference in [
            Reference::ClosedShell,
            Reference::Unrestricted,
            Reference::RestrictedOpen,
        ] {
            assert!(accepted(reference, field), "{reference:?} {field:?}");
        }
    }
    for field in plain {
        assert!(accepted(Reference::ClosedShell, field));
        assert!(!accepted(Reference::Unrestricted, field));
    }
    for field in frontier {
        assert!(!accepted(Reference::ClosedShell, field));
        assert!(accepted(Reference::Unrestricted, field));
        assert!(accepted(Reference::RestrictedOpen, field));
    }
    for field in indexed {
        assert!(!accepted(Reference::ClosedShell, field));
        assert!(accepted(Reference::Unrestricted, field));
        assert!(!accepted(Reference::RestrictedOpen, field));
    }
    // ROHF: one shared set by index, the frontier by spin.
    assert!(accepted(Reference::RestrictedOpen, Field::Orbital(2)));
    assert!(!accepted(Reference::RestrictedOpen, Field::Homo));
    assert!(!accepted(Reference::RestrictedOpen, Field::Lumo));

    // Each refusal names the spelling that would have been accepted.
    let named = |reference, field: Field| message(&admit(&[field], reference, [3, 2]).unwrap_err());
    assert!(named(Reference::Unrestricted, Field::Homo).contains("\"alpha-homo\""));
    assert!(named(Reference::Unrestricted, Field::Orbital(2)).contains("\"beta:<n>\""));
    assert!(named(Reference::RestrictedOpen, Field::Lumo).contains("\"beta-lumo\""));
    assert!(named(Reference::RestrictedOpen, indexed[1]).contains("\"mo:2\""));
    assert!(named(Reference::ClosedShell, ALPHA_HOMO).contains("\"homo\""));
    assert!(named(Reference::ClosedShell, BETA_LUMO).contains("\"lumo\""));
    assert!(named(Reference::ClosedShell, indexed[0]).contains("\"mo:2\""));

    // One refused field refuses the request, wherever it sits in the list.
    assert!(
        admit(
            &[Field::Density, ALPHA_HOMO, Field::Homo],
            Reference::Unrestricted,
            [3, 2]
        )
        .is_err()
    );
    // A spin with no electrons has no HOMO, and that is known before the SCF.
    for reference in [Reference::Unrestricted, Reference::RestrictedOpen] {
        assert!(admit(&[ALPHA_HOMO, BETA_LUMO], reference, [1, 0]).is_ok());
        let refused = message(&admit(&[BETA_HOMO], reference, [1, 0]).unwrap_err());
        assert!(refused.contains("no beta electrons"), "{refused}");
    }
    assert!(admit(&[Field::Homo], Reference::ClosedShell, [0, 0]).is_err());
    assert!(admit(&[ALPHA_HOMO], Reference::Unrestricted, [0, 0]).is_err());
    assert_eq!(
        Reference::from(crate::execute::Flavour::Rhf),
        Reference::ClosedShell
    );
    assert_eq!(
        Reference::from(crate::execute::Flavour::Uhf),
        Reference::Unrestricted
    );
    assert_eq!(
        Reference::from(crate::execute::Flavour::Rohf),
        Reference::RestrictedOpen
    );
}

/// **What the function count settles is refused from the count.**
///
/// The table is written out against the one fact it rests on: a set has at
/// most as many orbitals as the basis has functions. With six functions and
/// five alpha and four beta electrons, orbital six exists and seven does not,
/// and both spins have a virtual; fill a spin and its LUMO is gone while the
/// other spin's is not.
#[test]
fn an_index_or_a_lumo_the_basis_cannot_hold_is_refused_from_the_function_count() {
    let index = |spin, n| Field::SpinOrbital(spin, Which::Index(n));
    let columns = |reference, field, occupied, functions| {
        admit_in_basis(&[Field::Density, field], reference, occupied, functions)
    };
    // The last orbital the basis can hold is accepted; the next is refused.
    for (reference, last, next) in [
        (Reference::ClosedShell, Field::Orbital(6), Field::Orbital(7)),
        (
            Reference::RestrictedOpen,
            Field::Orbital(6),
            Field::Orbital(7),
        ),
        (
            Reference::Unrestricted,
            index(Spin::Alpha, 6),
            index(Spin::Alpha, 7),
        ),
        (
            Reference::Unrestricted,
            index(Spin::Beta, 6),
            index(Spin::Beta, 7),
        ),
    ] {
        assert!(columns(reference, last, [5, 4], 6).is_ok(), "{last:?}");
        let refused = message(&columns(reference, next, [5, 4], 6).unwrap_err());
        assert_eq!(
            refused,
            message(&QError::InvalidInput {
                field: "task.cubes".into(),
                message: "orbital 7 was asked for and this basis has 6".into(),
            }),
        );
    }
    // A LUMO needs one function more than that spin has electrons.
    for reference in [Reference::Unrestricted, Reference::RestrictedOpen] {
        for (occupied, functions, alpha, beta) in [
            ([5, 4], 6, true, true),
            ([5, 4], 5, false, true),
            ([4, 4], 4, false, false),
            ([1, 0], 1, false, true),
            ([3, 0], 3, false, true),
        ] {
            assert_eq!(
                columns(reference, ALPHA_LUMO, occupied, functions).is_ok(),
                alpha,
                "{reference:?} alpha-lumo {occupied:?} in {functions}"
            );
            assert_eq!(
                columns(reference, BETA_LUMO, occupied, functions).is_ok(),
                beta,
                "{reference:?} beta-lumo {occupied:?} in {functions}"
            );
            // A HOMO is settled by the electron count alone, whatever the
            // basis: there is an alpha one in every row and a beta one only
            // where there are beta electrons. A density needs no orbital.
            for field in [ALPHA_HOMO, Field::SpinDensity] {
                assert!(columns(reference, field, occupied, functions).is_ok());
            }
            assert_eq!(
                columns(reference, BETA_HOMO, occupied, functions).is_ok(),
                occupied[1] > 0
            );
        }
        let refused = message(&columns(reference, ALPHA_LUMO, [5, 4], 5).unwrap_err());
        assert!(
            refused.contains("5 alpha orbitals is occupied") && refused.contains("no alpha LUMO"),
            "{refused}"
        );
    }
    assert!(columns(Reference::ClosedShell, Field::Lumo, [5, 5], 6).is_ok());
    let refused = message(&columns(Reference::ClosedShell, Field::Lumo, [1, 1], 1).unwrap_err());
    assert!(refused.contains("orbital 2 was asked for and this basis has 1"));
    assert!(columns(Reference::ClosedShell, Field::Homo, [1, 1], 1).is_ok());
    // It is the whole pre-SCF refusal: the spin-label rule comes with it.
    for (reference, field) in [
        (Reference::Unrestricted, Field::Homo),
        (Reference::ClosedShell, ALPHA_HOMO),
        (Reference::RestrictedOpen, index(Spin::Alpha, 2)),
    ] {
        assert_eq!(
            message(&columns(reference, field, [5, 4], 6).unwrap_err()),
            message(&admit(&[field], reference, [5, 4]).unwrap_err()),
        );
    }
}

/// **The early refusal is the late one, moved forward.**
///
/// The resolver, handed orbitals of exactly the shape the counts describe,
/// refuses the same fields in the same words, and draws the ones the count
/// lets through.
#[test]
fn the_function_count_refuses_what_the_resolver_would_and_in_its_words() {
    let index = |spin, n| Field::SpinOrbital(spin, Which::Index(n));
    let columns = |reference, field, occupied, functions| {
        admit_in_basis(&[Field::Density, field], reference, occupied, functions)
    };
    let c = Matrix::<f64>::identity(2);
    let e = [-1., 0.5];
    let set = |occupied| Orbitals {
        coefficients: &c,
        energies: &e,
        occupied,
    };
    let full = OrbitalSource::Unrestricted {
        alpha: set(2),
        beta: set(1),
    };
    for field in [ALPHA_LUMO, index(Spin::Beta, 3)] {
        assert_eq!(
            message(&columns(Reference::Unrestricted, field, [2, 1], 2).unwrap_err()),
            message(&locate(field, full, 2).unwrap_err()),
            "{field:?}"
        );
    }
    assert!(locate(BETA_LUMO, full, 2).is_ok());
    assert!(columns(Reference::Unrestricted, BETA_LUMO, [2, 1], 2).is_ok());
    let closed = OrbitalSource::Restricted(set(2));
    for field in [Field::Lumo, Field::Orbital(3)] {
        assert_eq!(
            message(&columns(Reference::ClosedShell, field, [2, 2], 2).unwrap_err()),
            message(&locate(field, closed, 2).unwrap_err()),
            "{field:?}"
        );
    }
    let shared = OrbitalSource::RestrictedOpen {
        coefficients: &c,
        energies: &e,
        alpha: 2,
        beta: 1,
    };
    for field in [ALPHA_LUMO, Field::Orbital(3)] {
        assert_eq!(
            message(&columns(Reference::RestrictedOpen, field, [2, 1], 2).unwrap_err()),
            message(&locate(field, shared, 2).unwrap_err()),
            "{field:?}"
        );
    }
}

#[test]
fn occupation_rows_decide_the_reference_or_are_refused() {
    fn from_rows<'a>(
        orbitals: (&'a Matrix<f64>, &'a [f64]),
        closed: Option<usize>,
        rows: &[&'a [f64]],
    ) -> Result<OrbitalSource<'a>> {
        let sets: Vec<OccupiedSet<'a>> = rows
            .iter()
            .map(|row| (orbitals.0, orbitals.1, *row))
            .collect();
        OrbitalSource::from_sets(closed, &sets)
    }
    let c = Matrix::<f64>::identity(4);
    let e = [-1., -0.5, 0.2, 0.9];
    let set = (&c, &e[..]);
    match from_rows(set, Some(2), &[&[2., 2., 0., 0.]]).unwrap() {
        OrbitalSource::Restricted(set) => assert_eq!(set.occupied, 2),
        other => panic!("{other:?}"),
    }
    match from_rows(set, None, &[&[1., 1., 1., 0.], &[1., 0., 0., 0.]]).unwrap() {
        OrbitalSource::Unrestricted { alpha, beta } => {
            assert_eq!((alpha.occupied, beta.occupied), (3, 1));
        }
        other => panic!("{other:?}"),
    }
    // No beta electrons at all is a legitimate unrestricted reference.
    match from_rows(set, None, &[&[1., 0., 0., 0.], &[0., 0., 0., 0.]]).unwrap() {
        OrbitalSource::Unrestricted { alpha, beta } => {
            assert_eq!((alpha.occupied, beta.occupied), (1, 0));
        }
        other => panic!("{other:?}"),
    }
    for (row, counts) in [
        ([2., 1., 1., 0.], (3, 1)),
        ([1., 1., 0., 0.], (2, 0)),
        ([2., 2., 0., 0.], (2, 2)),
        ([2., 2., 2., 2.], (4, 4)),
    ] {
        match from_rows(set, None, &[&row]).unwrap() {
            OrbitalSource::RestrictedOpen { alpha, beta, .. } => {
                assert_eq!((alpha, beta), counts);
            }
            other => panic!("{other:?}"),
        }
    }
    // Not an occupied prefix of exact values: refused, never rounded.
    for rows in [
        vec![&[1., 2., 0., 0.][..]],
        vec![&[2., 0., 1., 0.][..]],
        vec![&[2., 1.5, 0., 0.][..]],
        vec![&[2., 1., 0., f64::NAN][..]],
        vec![&[1., 0., 1., 0.][..], &[1., 0., 0., 0.][..]],
        vec![&[1., 1., 0., 0.][..], &[2., 0., 0., 0.][..]],
        vec![&[1., 1., 0., 0.][..], &[0.5, 0., 0., 0.][..]],
        vec![],
        vec![&[1., 0., 0., 0.][..]; 3],
    ] {
        message(&from_rows(set, None, &rows).unwrap_err());
    }
    message(&from_rows(set, Some(1), &[&[1., 0., 0., 0.], &[1., 0., 0., 0.]]).unwrap_err());
    message(&from_rows(set, Some(1), &[]).unwrap_err());
}

fn helium() -> (Molecule, BasisSet) {
    let mol = qemicore_mol::io::xyz::parse("1\nhelium\nHe 0 0 0\n", 0, 1).unwrap();
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    assert_eq!(basis.n_functions(), 2);
    (mol, basis)
}

/// The values of a cube, read back from its text.
fn values(text: &str) -> Vec<f64> {
    // Two comment lines, the atom count and origin, three axes and one atom.
    text.lines()
        .skip(7)
        .flat_map(str::split_whitespace)
        .map(|token| token.parse().unwrap())
        .collect()
}

/// A normalized contracted s shell on the origin, from its primitives alone.
fn shell_amplitude(basis: &BasisSet, shell: usize, r2: f64) -> f64 {
    let shell = &basis.shells[shell];
    assert_eq!(shell.l, 0);
    let pairs = || shell.exponents.iter().zip(&shell.coefficients);
    let mut overlap = 0.;
    for (&a, &ca) in pairs() {
        for (&b, &cb) in pairs() {
            overlap += ca * cb * (std::f64::consts::PI / (a + b)).powf(1.5);
        }
    }
    pairs().map(|(&a, &c)| c * (-a * r2).exp()).sum::<f64>() / overlap.sqrt()
}

/// **The spin in the name selects the matrix, and the name selects the column.**
///
/// The alpha coefficients are the identity and the beta ones are the identity
/// with its columns exchanged, so which analytic shell each field must show is
/// known without resolving anything: `alpha:1` and `beta:2` are the contracted
/// shell, `alpha:2` and `beta:1` the single diffuse primitive. A resolver that
/// read the other spin's matrix, or was off by one column, shows the other
/// shell, whose amplitude differs at every point of this grid.
#[test]
#[allow(clippy::too_many_lines)] // One fixture, every reference kind against the same two analytic shells.
fn the_named_spin_and_column_show_the_analytic_shell_they_should() {
    let (mol, basis) = helium();
    let alpha_c = Matrix::<f64>::identity(2);
    let mut beta_c = Matrix::<f64>::zeros(2, 2);
    beta_c.set(0, 1, 1.);
    beta_c.set(1, 0, 1.);
    let alpha_e = [-0.9, 1.4];
    let beta_e = [-0.7, 1.1];
    let density = Matrix::<f64>::identity(2);
    let grid = CubeGrid::around(&mol, 0.5, 1.).unwrap();
    let ctx = Ctx::new();
    let shell = |index: usize| -> Vec<f64> {
        grid.points()
            .iter()
            .map(|p| shell_amplitude(&basis, index, p[0] * p[0] + p[1] * p[1] + p[2] * p[2]))
            .collect()
    };
    let (contracted, diffuse) = (shell(0), shell(1));
    // The two shells must be told apart everywhere for the comparison to mean
    // anything, at well above the file's six printed digits.
    assert!(
        contracted
            .iter()
            .zip(&diffuse)
            .all(|(a, b)| (a - b).abs() > 1e-3 * a.abs().max(b.abs()))
    );
    let shows = |text: &str, expected: &[f64]| {
        let written = values(text);
        assert_eq!(written.len(), expected.len());
        // `{:12.5E}` keeps six significant digits: half a unit in the last.
        written
            .iter()
            .zip(expected)
            .all(|(w, e)| (w - e).abs() <= 5.1e-6 * e.abs())
    };
    let draw = |source, fields: &[Field]| {
        render_with_orbitals(
            &ctx,
            &mol,
            &basis,
            &density,
            Some(SpinDensity::ClosedShell),
            Some(source),
            fields,
            &grid,
        )
    };
    let index = |spin, n| Field::SpinOrbital(spin, Which::Index(n));

    // Unrestricted: one alpha electron, no beta electrons.
    let unrestricted = OrbitalSource::Unrestricted {
        alpha: Orbitals {
            coefficients: &alpha_c,
            energies: &alpha_e,
            occupied: 1,
        },
        beta: Orbitals {
            coefficients: &beta_c,
            energies: &beta_e,
            occupied: 0,
        },
    };
    let fields = [
        index(Spin::Alpha, 1),
        index(Spin::Alpha, 2),
        index(Spin::Beta, 1),
        index(Spin::Beta, 2),
        ALPHA_HOMO,
        ALPHA_LUMO,
        BETA_LUMO,
    ];
    let files = draw(unrestricted, &fields).unwrap();
    for (file, (expected, subtitle)) in files.iter().zip([
        (
            &contracted,
            "alpha molecular orbital 1 (occupied), energy -0.900000 Eh",
        ),
        (
            &diffuse,
            "alpha molecular orbital 2 (virtual), energy 1.400000 Eh",
        ),
        (
            &diffuse,
            "beta molecular orbital 1 (virtual), energy -0.700000 Eh",
        ),
        (
            &contracted,
            "beta molecular orbital 2 (virtual), energy 1.100000 Eh",
        ),
        (
            &contracted,
            "alpha molecular orbital 1 (occupied), energy -0.900000 Eh",
        ),
        (
            &diffuse,
            "alpha molecular orbital 2 (virtual), energy 1.400000 Eh",
        ),
        (
            &diffuse,
            "beta molecular orbital 1 (virtual), energy -0.700000 Eh",
        ),
    ]) {
        assert!(shows(&file.contents, expected), "{}", file.name);
        assert_eq!(file.contents.lines().nth(1).unwrap(), subtitle);
        // Exactly one of the two shells, so a match is not a loose bound.
        assert_ne!(
            shows(&file.contents, &contracted),
            shows(&file.contents, &diffuse),
            "{} must show one shell and not the other",
            file.name
        );
    }
    assert_eq!(
        files.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(),
        [
            "alpha-1.cube",
            "alpha-2.cube",
            "beta-1.cube",
            "beta-2.cube",
            "alpha-homo.cube",
            "alpha-lumo.cube",
            "beta-lumo.cube"
        ]
    );
    assert!(files[0].contents.starts_with("alpha:1 in 6-31G, "));
    let no_beta = message(&draw(unrestricted, &[BETA_HOMO]).unwrap_err());
    assert!(no_beta.contains("no beta electrons"), "{no_beta}");
    for refused in [
        Field::Homo,
        Field::Lumo,
        Field::Orbital(1),
        index(Spin::Alpha, 3),
        index(Spin::Beta, 0),
    ] {
        message(&draw(unrestricted, &[refused]).unwrap_err());
    }
    // Every alpha column occupied: there is no alpha LUMO to draw.
    let full = OrbitalSource::Unrestricted {
        alpha: Orbitals {
            coefficients: &alpha_c,
            energies: &alpha_e,
            occupied: 2,
        },
        beta: Orbitals {
            coefficients: &beta_c,
            energies: &beta_e,
            occupied: 1,
        },
    };
    let no_lumo = message(&draw(full, &[ALPHA_LUMO]).unwrap_err());
    assert!(no_lumo.contains("no alpha LUMO"), "{no_lumo}");
    assert!(shows(
        &draw(full, &[BETA_HOMO]).unwrap()[0].contents,
        &diffuse
    ));
    assert!(shows(
        &draw(full, &[BETA_LUMO]).unwrap()[0].contents,
        &contracted
    ));

    // Restricted open shell: the shared set is the permuted one, with the
    // diffuse shell doubly occupied and the contracted shell singly occupied.
    let shared = OrbitalSource::RestrictedOpen {
        coefficients: &beta_c,
        energies: &beta_e,
        alpha: 2,
        beta: 1,
    };
    let fields = [
        Field::Orbital(1),
        Field::Orbital(2),
        ALPHA_HOMO,
        BETA_HOMO,
        BETA_LUMO,
    ];
    let files = draw(shared, &fields).unwrap();
    for (file, (expected, subtitle)) in files.iter().zip([
        (
            &diffuse,
            "ROHF spatial orbital 1 (doubly occupied), shared by both spins; energy \
             -0.700000 Eh and the mixing within its occupation block depend on the ROHF \
             canonicalization",
        ),
        (
            &contracted,
            "ROHF spatial orbital 2 (singly occupied), shared by both spins; energy \
             1.100000 Eh and the mixing within its occupation block depend on the ROHF \
             canonicalization",
        ),
        (
            &contracted,
            "alpha HOMO: ROHF spatial orbital 2 (singly occupied), shared by both spins; \
             energy 1.100000 Eh and the mixing within its occupation block depend on the \
             ROHF canonicalization",
        ),
        (
            &diffuse,
            "beta HOMO: ROHF spatial orbital 1 (doubly occupied), shared by both spins; \
             energy -0.700000 Eh and the mixing within its occupation block depend on the \
             ROHF canonicalization",
        ),
        (
            &contracted,
            "beta LUMO: ROHF spatial orbital 2 (singly occupied), shared by both spins; \
             energy 1.100000 Eh and the mixing within its occupation block depend on the \
             ROHF canonicalization",
        ),
    ]) {
        assert!(shows(&file.contents, expected), "{}", file.name);
        assert_eq!(file.contents.lines().nth(1).unwrap(), subtitle);
    }
    let no_lumo = message(&draw(shared, &[ALPHA_LUMO]).unwrap_err());
    assert!(no_lumo.contains("no alpha LUMO"), "{no_lumo}");
    for refused in [
        Field::Homo,
        Field::Lumo,
        index(Spin::Alpha, 1),
        Field::Orbital(3),
    ] {
        message(&draw(shared, &[refused]).unwrap_err());
    }

    // Closed shell: the plain names, with the line they have always carried.
    let restricted = OrbitalSource::Restricted(Orbitals {
        coefficients: &alpha_c,
        energies: &alpha_e,
        occupied: 1,
    });
    let files = draw(restricted, &[Field::Homo, Field::Lumo]).unwrap();
    assert!(shows(&files[0].contents, &contracted));
    assert!(shows(&files[1].contents, &diffuse));
    assert_eq!(
        files[0].contents.lines().nth(1).unwrap(),
        "molecular orbital 1 (occupied), energy -0.900000 Eh"
    );
    for refused in [ALPHA_HOMO, BETA_LUMO, index(Spin::Beta, 1)] {
        message(&draw(restricted, &[refused]).unwrap_err());
    }
    // With no orbitals at all the refusal says what to supply and how to ask.
    let none = render_with_orbitals(
        &ctx,
        &mol,
        &basis,
        &density,
        None,
        None,
        &[ALPHA_HOMO],
        &grid,
    );
    let none = message(&none.unwrap_err());
    assert!(
        none.contains("restricted") && none.contains("\"alpha-homo\""),
        "{none}"
    );
    assert_eq!(ctx.memory().used(), 0);
}

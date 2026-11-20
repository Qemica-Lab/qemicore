//! Output and transient-storage inventory for the existing Molden writer.
use super::OrbitalSet;
use qemicore_basis::{BasisSet, view::GaussianBasis};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_mol::Molecule;

/// Conservative output, growth and scratch bytes for [`super::write`].
///
/// Includes all orbital sets, primitive rows, extreme fixed-decimal f64 fields,
/// UTF-8 labels, formula construction and AO permutation/scale arrays. Caller
/// input storage is additional. Does not render text, reserve memory, change
/// the writer's admission policy or certify numerical/physical validity. A
/// caller must retain an owner through rendering and returned-text ownership.
/// This is a logical storage bound, not an allocator-metadata/process-RSS bound.
///
/// # Errors
/// Refuses malformed/nonfinite inputs, incompatible orbital shapes, unsupported
/// format conventions, checked size overflow and cancellation.
pub fn workspace_bytes(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sets: &[OrbitalSet<'_>],
) -> Result<u64> {
    let profile = profile(ctx, mol, basis)?;
    let nbf = profile.nbf;
    let mut orbitals = 0;
    for set in sets {
        ctx.check_cancelled()?;
        let nmo = set.coefficients.cols();
        if set.coefficients.rows() != nbf
            || set.energies.len() != nmo
            || set.occupations.len() != nmo
        {
            return Err(invalid());
        }
        for values in [set.coefficients.as_slice(), set.energies, set.occupations] {
            for chunk in values.chunks(256) {
                ctx.check_cancelled()?;
                if chunk.iter().any(|v| !v.is_finite()) {
                    return Err(invalid());
                }
            }
        }
        orbitals = add(
            orbitals,
            orbital_bytes(number(nbf)?, number(nmo)?, number(set.spin.len())?)?,
        )?;
    }
    let bytes = profile.quote(orbitals)?;
    ctx.check_cancelled()?;
    Ok(bytes)
}

/// Plan text/mapping storage before orbital arrays exist.
///
/// `orbitals` must bound the sum of columns in all actual orbital sets, and
/// `max_spin_bytes` must bound the longest original UTF-8 spin label. A native
/// full-basis one-/two-spin calculation can use `nbf`/`2 * nbf` columns and
/// five bytes for its `Alpha`/`Beta` labels. No dummy matrices, SCF or formatted
/// text are produced. Actual arrays still require [`workspace_bytes`] validation
/// when available; this shape quote cannot establish their numerical validity.
///
/// # Errors
/// Refuses invalid basis/geometry/format conventions, overflow and cancellation.
pub fn workspace_bytes_for_orbitals(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    orbitals: usize,
    max_spin_bytes: usize,
) -> Result<u64> {
    let profile = profile(ctx, mol, basis)?;
    let bytes = profile.quote(orbital_bytes(
        number(profile.nbf)?,
        number(orbitals)?,
        number(max_spin_bytes)?,
    )?)?;
    ctx.check_cancelled()?;
    Ok(bytes)
}

struct Profile {
    atoms: usize,
    shells: usize,
    primitives: u64,
    nbf: usize,
    name: usize,
}

impl Profile {
    fn quote(&self, orbitals: u64) -> Result<u64> {
        layout(
            number(self.atoms)?,
            number(self.shells)?,
            self.primitives,
            number(self.nbf)?,
            number(self.name)?,
            orbitals,
        )
    }
}

fn profile(ctx: &Ctx, mol: &Molecule, basis: &BasisSet) -> Result<Profile> {
    let view = GaussianBasis::new(ctx, basis)?;
    super::purity_by_l(basis)?;
    for atom in &mol.atoms {
        ctx.check_cancelled()?;
        if [atom.position.x, atom.position.y, atom.position.z]
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err(invalid());
        }
        qemicore_mol::element::symbol(atom.z)?;
    }
    let mut primitives = 0;
    for shell in view.shells() {
        ctx.check_cancelled()?;
        if shell.atom >= mol.atoms.len() {
            return Err(invalid());
        }
        if shell.center != mol.atoms[shell.atom].position {
            return Err(QError::Unsupported {
                what: "Molden export of a shell displaced from its assigned atom".into(),
                hint: Some("GTO shell positions come from the atom table; refusing to recenter the wavefunction".into()),
            });
        }
        primitives = add(primitives, number(shell.exponents.len())?)?;
    }
    Ok(Profile {
        atoms: mol.atoms.len(),
        shells: view.shells().len(),
        primitives,
        nbf: view.dimension(),
        name: basis.name.len(),
    })
}

fn orbital_bytes(nbf: u64, orbitals: u64, spin: u64) -> Result<u64> {
    // Fixed .10 energy and .6 occupation each fit in 328 bytes. A coefficient
    // row needs at most a 20-digit index, separator, 18-byte .10E and newline.
    multiply(orbitals, add(add(1024, spin)?, multiply(64, nbf)?)?)
}

fn layout(
    atoms: u64,
    shells: u64,
    primitives: u64,
    nbf: u64,
    name: u64,
    orbitals: u64,
) -> Result<u64> {
    // Atom rows: three fixed .10 coordinates (<328 bytes each), symbol/index/
    // charge and separators. Primitive rows are two .10E fields plus separators.
    // The title's formula adds at most 32 bytes per atom before growth.
    let mut text = add(4096, name)?;
    for (count, width) in [(atoms, 1056), (shells, 64), (primitives, 64)] {
        text = add(text, multiply(count, width)?)?;
    }
    text = add(text, orbitals)?;
    let mut peak = add(multiply(3, text)?, 4096)?;
    // Formula BTreeMap/ordered list/string growth, shell offsets/order, AO map/scale
    // vectors and their small Cartesian component lists. Pure mapping is just
    // an index permutation; the writer does not build a full basis transform.
    for (count, width) in [(atoms, 512), (shells, 64), (nbf, 256)] {
        peak = add(peak, multiply(count, width)?)?;
    }
    isize::try_from(peak).map_err(|_| invalid())?;
    Ok(peak)
}

fn number(value: usize) -> Result<u64> {
    u64::try_from(value).map_err(|_| invalid())
}
fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b).ok_or_else(invalid)
}
fn multiply(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b).ok_or_else(invalid)
}
fn invalid() -> QError {
    QError::InvalidInput {
        field: "molden.text_workspace".into(),
        message: "invalid geometry/orbitals or overflowing Molden text workspace".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_basis::Shell;
    use qemicore_mol::{Atom, Point};
    use qemicore_tensor::dense::Matrix;

    fn fixture() -> (Molecule, BasisSet) {
        let p = Point::bohr(0., 0., 0.);
        let mol = Molecule::new(vec![Atom::new("He", p).unwrap()], 0, 1).unwrap();
        let basis = BasisSet {
            name: "native α basis".into(),
            shells: vec![
                Shell::new_pure(2, vec![0.7], &[1.], p, 0).unwrap(),
                Shell::new(1, vec![0.8], &[1.], p, 0).unwrap(),
            ],
        };
        (mol, basis)
    }

    #[test]
    fn planned_full_basis_one_and_two_spin_quotes_bound_actual_rectangular_sets() {
        let (mol, basis) = fixture();
        let n = basis.n_functions();
        let ctx = Ctx::new();
        for columns in [0, n - 1, n] {
            let coefficients = Matrix::zeros(n, columns);
            let values = vec![0.; columns];
            let alpha = OrbitalSet {
                spin: "Alpha",
                coefficients: &coefficients,
                energies: &values,
                occupations: &values,
            };
            let beta = OrbitalSet {
                spin: "Beta",
                ..alpha
            };
            for sets in [&[alpha][..], &[alpha, beta][..]] {
                let actual = workspace_bytes(&ctx, &mol, &basis, sets).unwrap();
                let plan =
                    workspace_bytes_for_orbitals(&ctx, &mol, &basis, n * sets.len(), 5).unwrap();
                assert!(plan >= actual);
                if columns == n && sets.len() == 1 {
                    assert_eq!(plan, actual);
                }
            }
            assert_eq!(
                workspace_bytes_for_orbitals(&ctx, &mol, &basis, 2 * columns, 5).unwrap(),
                workspace_bytes(&ctx, &mol, &basis, &[alpha, alpha]).unwrap()
            );
        }
        assert_eq!(
            workspace_bytes_for_orbitals(&ctx, &mol, &basis, 0, 0).unwrap(),
            workspace_bytes(&ctx, &mol, &basis, &[]).unwrap()
        );
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn planned_label_bytes_match_materialized_quotes_without_validating_absent_arrays() {
        let (mol, basis) = fixture();
        let n = basis.n_functions();
        let coefficients = Matrix::identity(n);
        let values = vec![0.; n];
        let ctx = Ctx::new();
        let mut set = OrbitalSet {
            spin: "Alphaβ",
            coefficients: &coefficients,
            energies: &values,
            occupations: &values,
        };
        let planned = workspace_bytes_for_orbitals(&ctx, &mol, &basis, n, set.spin.len()).unwrap();
        assert_eq!(
            planned,
            workspace_bytes(&ctx, &mol, &basis, &[set]).unwrap()
        );
        set.energies = &[];
        assert_eq!(
            workspace_bytes(&ctx, &mol, &basis, &[set])
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(
            planned,
            workspace_bytes_for_orbitals(&ctx, &mol, &basis, n, 7).unwrap()
        );
    }

    #[test]
    fn planning_refuses_invalid_basis_geometry_overflow_and_cancellation() {
        let (mut mol, mut basis) = fixture();
        let ctx = Ctx::new();
        assert!(workspace_bytes_for_orbitals(&ctx, &mol, &basis, usize::MAX, 5).is_err());
        assert!(workspace_bytes_for_orbitals(&ctx, &mol, &basis, 1, usize::MAX).is_err());
        mol.atoms[0].position.x = f64::NAN;
        assert_eq!(
            workspace_bytes_for_orbitals(&ctx, &mol, &basis, 1, 5)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        mol.atoms[0].position.x = 0.1;
        assert_eq!(
            workspace_bytes_for_orbitals(&ctx, &mol, &basis, 1, 5)
                .unwrap_err()
                .code(),
            "UNSUPPORTED"
        );
        mol.atoms[0].position.x = 0.;
        basis.shells[0].coefficients.clear();
        assert_eq!(
            workspace_bytes_for_orbitals(&ctx, &mol, &basis, 1, 5)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        ctx.cancel_token().cancel();
        assert_eq!(
            workspace_bytes_for_orbitals(&ctx, &mol, &basis, 1, 5)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn ordinary_and_extreme_native_text_fits_the_quote_for_both_spins() {
        let (mut mol, mut basis) = fixture();
        let n = basis.n_functions();
        let coefficients = Matrix::identity(n);
        let mut energies = vec![-1.; n];
        let occupations = vec![1.; n];
        for extreme in [false, true] {
            if extreme {
                mol.atoms[0].position = Point::bohr(f64::MAX, -f64::MAX, -0.);
                for shell in &mut basis.shells {
                    shell.center = mol.atoms[0].position;
                }
                energies[0] = -f64::MAX;
                energies[1] = f64::MAX;
            }
            let alpha = OrbitalSet {
                spin: "Alpha",
                coefficients: &coefficients,
                energies: &energies,
                occupations: &occupations,
            };
            let beta = OrbitalSet {
                spin: "Beta",
                ..alpha
            };
            for sets in [&[alpha][..], &[alpha, beta][..]] {
                let quote = workspace_bytes(&Ctx::new(), &mol, &basis, sets).unwrap();
                let text = super::super::write(&mol, &basis, sets).unwrap();
                assert!(number(text.capacity()).unwrap() <= quote);
                assert!(number(text.len()).unwrap() * 3 <= quote);
            }
        }
    }

    #[test]
    fn quote_tracks_all_rows_labels_and_mapping_without_rendering() {
        let (mol, mut basis) = fixture();
        let n = basis.n_functions();
        let coefficients = Matrix::identity(n);
        let values = vec![0.; n];
        let alpha = OrbitalSet {
            spin: "Alpha",
            coefficients: &coefficients,
            energies: &values,
            occupations: &values,
        };
        let ctx = Ctx::new();
        let single = workspace_bytes(&ctx, &mol, &basis, &[alpha]).unwrap();
        let double = workspace_bytes(&ctx, &mol, &basis, &[alpha, alpha]).unwrap();
        assert_eq!(
            double - single,
            3 * orbital_bytes(number(n).unwrap(), number(n).unwrap(), 5).unwrap()
        );
        basis.name.push('α');
        assert_eq!(
            workspace_bytes(&ctx, &mol, &basis, &[alpha]).unwrap() - single,
            6
        );
        let labelled = OrbitalSet {
            spin: "Alphaβ",
            ..alpha
        };
        assert_eq!(
            workspace_bytes(&ctx, &mol, &basis, &[labelled]).unwrap() - single,
            6 + 6 * number(n).unwrap()
        );
        assert_eq!(ctx.memory().used(), 0, "a quote is not a reservation");
    }

    #[test]
    fn invalid_shapes_conventions_overflow_and_cancellation_are_explicit() {
        let (mol, mut basis) = fixture();
        let n = basis.n_functions();
        let coefficients = Matrix::identity(n);
        let values = vec![0.; n];
        let mut set = OrbitalSet {
            spin: "Alpha",
            coefficients: &coefficients,
            energies: &values,
            occupations: &values,
        };
        let ctx = Ctx::new();
        set.energies = &[];
        assert_eq!(
            workspace_bytes(&ctx, &mol, &basis, &[set])
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        set.energies = &values;
        let nonfinite = vec![f64::NAN; n];
        set.occupations = &nonfinite;
        assert!(workspace_bytes(&ctx, &mol, &basis, &[set]).is_err());
        set.occupations = &values;
        basis.shells[0].atom = mol.atoms.len();
        assert!(workspace_bytes(&ctx, &mol, &basis, &[set]).is_err());
        basis.shells[0].atom = 0;
        basis
            .shells
            .push(Shell::new(2, vec![0.7], &[1.], Point::bohr(0., 0., 0.), 0).unwrap());
        assert_eq!(
            workspace_bytes(&ctx, &mol, &basis, &[]).unwrap_err().code(),
            "UNSUPPORTED"
        );
        assert!(orbital_bytes(u64::MAX, 1, 1).is_err());
        assert!(orbital_bytes(1, u64::MAX, 1).is_err());
        assert!(layout(u64::MAX, 1, 1, 1, 1, 1).is_err());
        assert!(layout(1, 1, 1, 1, u64::MAX, 1).is_err());
        ctx.cancel_token().cancel();
        assert_eq!(
            workspace_bytes(&ctx, &mol, &basis, &[]).unwrap_err().code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

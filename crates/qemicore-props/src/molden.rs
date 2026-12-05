//! Orbitals in the molden format.
//!
//! A cube file is a picture of one field; a molden file is the *wavefunction* —
//! the basis, every orbital's coefficients, energies and occupations — in the
//! form every orbital viewer and most analysis programs read. It is what lets a
//! result computed here be inspected somewhere else, which is the check nothing
//! inside one code can perform on itself.
//!
//! # Three conventions that differ from this engine's
//!
//! [`qemicore_basis::ordering`] states the rule: every external boundary
//! converts *explicitly*. This module is one such boundary, and it converts
//! three things on the way out.
//!
//! **Contraction coefficients.** [`qemicore_basis::Shell::coefficients`] carry
//! the primitive normalization `N_l(a)` folded in. Molden's `[GTO]` section
//! expects coefficients against *normalized* primitives — the library
//! convention — with the contracted function normalized by the reader. So each
//! coefficient is written divided by `N_l(a)`. What is written differs from the
//! library's own numbers by one constant per shell (the contraction scaling
//! this engine applied and cannot un-apply), which is exactly the constant a
//! reader's normalization absorbs.
//!
//! **Pure functions are permuted.** This engine orders the `2l+1` real solid
//! harmonics by ascending `m`; molden orders them `0, +1, −1, +2, −2, …`. A
//! permutation only — the functions themselves agree, which is the claim the
//! test in `tests/molden.rs` makes independently by evaluating the written
//! orbitals with its own reader.
//!
//! **Cartesian functions are rescaled.** This engine normalizes every Cartesian
//! component individually, so `d_xy` has unit norm. Molden, following Gaussian,
//! gives every component of a shell the *same* normalization — the one that
//! makes `d_xx` unit — so `d_xy` there has norm `1/√3`. A coefficient on `d_xy`
//! is therefore multiplied by `√3` on the way out (`√5` and `√15` for the `f`
//! components), and the components are reordered to molden's `xx, yy, zz, xy,
//! xz, yz`.
//!
//! # What is refused
//!
//! A basis with pure and Cartesian shells of the *same* `l` — molden's `[5D]`
//! flag is per file, so it cannot be expressed. No vendored set does this.
//! Angular momentum past `g`, which is where molden's own ordering keywords
//! stop. A shell whose center differs from its assigned atom is also refused:
//! the GTO format has no separate coordinate for that shell.

use std::fmt::Write as _;

use qemicore_basis::ordering::cartesian_components;
use qemicore_basis::shell::double_factorial_odd;
use qemicore_basis::{BasisSet, view::GaussianBasis};
use qemicore_common::error::QError;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_mol::Molecule;
use qemicore_mol::element::symbol;
use qemicore_tensor::dense::Matrix;

mod text;
pub use text::workspace_bytes as text_workspace_bytes;
pub use text::workspace_bytes_for_orbitals as text_workspace_bytes_for_orbitals;
mod owned;
pub use owned::{OwnedMolden, write_owned};

/// One set of orbitals: all of them for a restricted reference, one spin's
/// worth for an unrestricted one.
#[derive(Debug, Clone, Copy)]
pub struct OrbitalSet<'a> {
    /// `"Alpha"` or `"Beta"`. A restricted reference writes `"Alpha"` once with
    /// doubled occupations, which is the format's own convention for it.
    pub spin: &'a str,
    /// Coefficients, `nbf × nmo`, columns in ascending energy.
    pub coefficients: &'a Matrix<f64>,
    /// Orbital energies, in Hartree, ascending.
    pub energies: &'a [f64],
    /// Occupation of each orbital: `2`, `1` or `0`, or a natural occupation
    /// number for the one set of a multireference job.
    pub occupations: &'a [f64],
}

/// Render a molecule, its basis and its orbitals as a molden file.
///
/// # Errors
/// Returns [`QError::Unsupported`] for a basis molden cannot express (mixed
/// pure and Cartesian shells at one `l`, or `l > 4`), and [`QError::Numeric`]
/// if an orbital set's dimensions do not match the basis.
/// Malformed/nonfinite inputs and unrepresentable shell centers are refused,
/// as are nonfinite primitive-normalization or coefficient conversions.
pub fn write(mol: &Molecule, basis: &BasisSet, sets: &[OrbitalSet<'_>]) -> Result<String> {
    write_with(&Ctx::new(), mol, basis, sets)
}

fn write_with(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sets: &[OrbitalSet<'_>],
) -> Result<String> {
    let purity = purity_by_l(basis)?;
    let nbf = GaussianBasis::new(ctx, basis)?.dimension();
    for set in sets {
        if set.coefficients.rows() != nbf {
            return Err(QError::Numeric {
                operation: "props::molden".into(),
                message: format!(
                    "the {} coefficients have {} rows but the basis has {nbf} functions",
                    set.spin,
                    set.coefficients.rows()
                ),
            });
        }
        let nmo = set.coefficients.cols();
        if set.energies.len() != nmo || set.occupations.len() != nmo {
            return Err(QError::Numeric {
                operation: "props::molden".into(),
                message: format!(
                    "the {} set has {nmo} orbitals, {} energies and {} occupations",
                    set.spin,
                    set.energies.len(),
                    set.occupations.len()
                ),
            });
        }
    }
    // The unowned API uses the same validation, but retains caller-owned text.
    // Quoting does not reserve memory or change the legacy admission policy.
    text_workspace_bytes(ctx, mol, basis, sets)?;
    owned::converted_values(ctx, basis, sets)?;

    let mut out = String::new();
    out.push_str("[Molden Format]\n");
    let _ = writeln!(out, "[Title]\n{} in {}", formula(mol), basis.name);

    // Coordinates in Bohr, flagged as such: the alternative is Angstrom by
    // default, and a file that relies on a default is a file that is read
    // wrong by whichever program has the other one.
    out.push_str("[Atoms] AU\n");
    for (i, atom) in mol.atoms.iter().enumerate() {
        let _ = writeln!(
            out,
            "{:<2} {:5} {:4} {:16.10} {:16.10} {:16.10}",
            symbol(atom.z)?,
            i + 1,
            atom.z,
            atom.position.x,
            atom.position.y,
            atom.position.z
        );
    }

    // The basis, atom by atom. Shells are written in the order the basis
    // holds them within each atom. The AO map below applies this same stable
    // atom grouping while retaining the original coefficient-row indices.
    out.push_str("[GTO]\n");
    for (i, _) in mol.atoms.iter().enumerate() {
        let _ = writeln!(out, "{:3} 0", i + 1);
        for shell in basis.shells.iter().filter(|s| s.atom == i) {
            let _ = writeln!(
                out,
                " {} {:4} 1.00",
                shell_letter(shell.l)?,
                shell.exponents.len()
            );
            for (&a, &c) in shell.exponents.iter().zip(&shell.coefficients) {
                let _ = writeln!(
                    out,
                    "{:20.10E} {:20.10E}",
                    a,
                    c / primitive_norm(shell.l, a)
                );
            }
        }
        out.push('\n');
    }

    // The ordering keywords. Written only for the pure case: their absence is
    // the format's spelling of Cartesian, and every reader agrees on that.
    write_purity(&mut out, &purity);

    out.push_str("[MO]\n");
    let (permutation, scale) = ao_map(basis);
    for set in sets {
        for mo in 0..set.coefficients.cols() {
            let _ = writeln!(out, " Sym= A\n Ene= {:18.10}", set.energies[mo]);
            let _ = writeln!(
                out,
                " Spin= {}\n Occup= {:.6}",
                set.spin, set.occupations[mo]
            );
            for (row, (&source, &factor)) in permutation.iter().zip(&scale).enumerate() {
                let _ = writeln!(
                    out,
                    "{:5} {:18.10E}",
                    row + 1,
                    set.coefficients.get(source, mo) * factor
                );
            }
        }
    }
    Ok(out)
}

fn write_purity(out: &mut String, purity: &[Option<bool>]) {
    if purity.contains(&Some(true)) && !purity.contains(&Some(false)) {
        // Preserve the existing valid uniform-spherical spelling, including
        // harmless flags for angular momenta absent from the basis.
        out.push_str("[5D]\n[7F]\n[9G]\n");
        return;
    }
    match (purity[2] == Some(true), purity[3] == Some(true)) {
        (true, true) => out.push_str("[5D7F]\n"),
        (true, false) => out.push_str("[5D10F]\n"),
        (false, true) => out.push_str("[7F]\n"),
        (false, false) => {}
    }
    if purity[4] == Some(true) {
        out.push_str("[9G]\n");
    }
}

/// Whether every shell at each `l` is pure (`Some(true)`), Cartesian
/// (`Some(false)`) or absent (`None`), refusing a mix.
fn purity_by_l(basis: &BasisSet) -> Result<Vec<Option<bool>>> {
    let mut purity = vec![None; 5];
    for shell in &basis.shells {
        let l = shell.l as usize;
        if l >= purity.len() {
            return Err(QError::Unsupported {
                what: format!("molden export of an l = {} shell", shell.l),
                hint: Some(
                    "molden's ordering keywords stop at g; a basis with h functions has no \
                     molden spelling this build will guess at"
                        .into(),
                ),
            });
        }
        // `s` and `p` are the same functions either way, so their flag is not
        // a constraint.
        if l < 2 {
            continue;
        }
        match purity[l] {
            None => purity[l] = Some(shell.pure),
            Some(seen) if seen != shell.pure => {
                return Err(QError::Unsupported {
                    what: format!(
                        "molden export of a basis with both pure and Cartesian {} shells",
                        shell_letter(shell.l)?
                    ),
                    hint: Some(
                        "molden's [5D]/[7F] flags apply to the whole file, so the two \
                         conventions cannot share one"
                            .into(),
                    ),
                });
            }
            Some(_) => {}
        }
    }
    Ok(purity)
}

/// For each molden AO row, which engine AO it comes from and what to multiply
/// the coefficient by.
///
/// Shells follow the writer's stable atom grouping; each shell then applies
/// its own component permutation and normalization conversion.
fn ao_map(basis: &BasisSet) -> (Vec<usize>, Vec<f64>) {
    let offsets = basis.shell_offsets();
    let mut order: Vec<_> = (0..basis.shells.len()).collect();
    order.sort_unstable_by_key(|&index| (basis.shells[index].atom, index));
    let mut permutation = Vec::with_capacity(basis.n_functions());
    let mut scale = Vec::with_capacity(basis.n_functions());
    for index in order {
        let shell = &basis.shells[index];
        let offset = offsets[index];
        if shell.pure && shell.l >= 2 {
            // Engine: m = -l, …, +l. Molden: 0, +1, -1, +2, -2, ….
            //
            // Only from `d` up. Below that the two conventions name the same
            // functions in the same order — `p` is `x, y, z` in both, and
            // `cart_to_pure` is the identity there for exactly that reason — so
            // applying the `m` rule to a `p` shell would turn `x, y, z` into
            // `y, z, x`. It did, on the first run of the round-trip test: every
            // `s`, `p` and `d` *function* read back identical and every orbital
            // came back wrong, which is how a permutation of coefficients looks.
            let l = shell.l as usize;
            for k in 0..shell.size() {
                let m_index = if k == 0 {
                    l
                } else if k % 2 == 1 {
                    l + k.div_ceil(2)
                } else {
                    l - k / 2
                };
                permutation.push(offset + m_index);
                scale.push(1.0);
            }
        } else {
            // Engine: decreasing x power, then y. Molden: its own list per l,
            // with every component sharing the (l,0,0) normalization. For `s`
            // and `p` this is the identity with unit scale, which is what a
            // pure `p` shell wants too.
            let engine = cartesian_components(shell.l);
            for target in molden_cartesian_order(shell.l) {
                let position = engine
                    .iter()
                    .position(|c| *c == target)
                    .expect("every molden component is an engine component");
                permutation.push(offset + position);
                scale.push(shell.component_norm(target.0, target.1, target.2));
            }
        }
    }
    (permutation, scale)
}

/// Molden's Cartesian component order for shell `l`, as `(x, y, z)` powers.
///
/// `d` and `f` are the published lists. `g` follows the same pattern molden
/// documents; `s` and `p` are trivial.
fn molden_cartesian_order(l: u32) -> Vec<(u32, u32, u32)> {
    match l {
        0 => vec![(0, 0, 0)],
        1 => vec![(1, 0, 0), (0, 1, 0), (0, 0, 1)],
        2 => vec![
            (2, 0, 0),
            (0, 2, 0),
            (0, 0, 2),
            (1, 1, 0),
            (1, 0, 1),
            (0, 1, 1),
        ],
        3 => vec![
            (3, 0, 0),
            (0, 3, 0),
            (0, 0, 3),
            (1, 2, 0),
            (2, 1, 0),
            (2, 0, 1),
            (1, 0, 2),
            (0, 1, 2),
            (0, 2, 1),
            (1, 1, 1),
        ],
        4 => vec![
            (4, 0, 0),
            (0, 4, 0),
            (0, 0, 4),
            (3, 1, 0),
            (3, 0, 1),
            (1, 3, 0),
            (0, 3, 1),
            (1, 0, 3),
            (0, 1, 3),
            (2, 2, 0),
            (2, 0, 2),
            (0, 2, 2),
            (2, 1, 1),
            (1, 2, 1),
            (1, 1, 2),
        ],
        _ => unreachable!("purity_by_l refuses l > 4 before this is reached"),
    }
}

/// `N_l(a)`, the normalization of a primitive `x^l e^{-a r²}` — the factor
/// [`qemicore_basis::Shell::new`] folds into each coefficient and this module
/// takes back out.
fn primitive_norm(l: u32, a: f64) -> f64 {
    (2.0 * a / std::f64::consts::PI).powf(0.75)
        * ((4.0 * a).powf(f64::from(l) / 2.0) / double_factorial_odd(l).sqrt())
}

fn shell_letter(l: u32) -> Result<&'static str> {
    Ok(match l {
        0 => "s",
        1 => "p",
        2 => "d",
        3 => "f",
        4 => "g",
        _ => {
            return Err(QError::Unsupported {
                what: format!("molden export of an l = {l} shell"),
                hint: None,
            });
        }
    })
}

/// A formula for the title line, in Hill order.
fn formula(mol: &Molecule) -> String {
    let mut counts = std::collections::BTreeMap::new();
    for atom in &mol.atoms {
        *counts.entry(atom.z).or_insert(0usize) += 1;
    }
    let mut out = String::new();
    let mut part = |z: u32, n: usize| {
        if let Ok(s) = symbol(z) {
            out.push_str(s);
            if n > 1 {
                let _ = write!(out, "{n}");
            }
        }
    };
    // Carbon, then hydrogen, then the rest alphabetically by symbol — Hill's
    // rule, which every database and viewer prints a formula in.
    if let Some(&n) = counts.get(&6) {
        part(6, n);
        if let Some(&h) = counts.get(&1) {
            part(1, h);
        }
    }
    let mut rest: Vec<(u32, usize)> = counts
        .iter()
        .filter(|(z, _)| **z != 6 && (**z != 1 || !counts.contains_key(&6)))
        .map(|(z, n)| (*z, *n))
        .collect();
    rest.sort_by_key(|(z, _)| symbol(*z).unwrap_or(""));
    for (z, n) in rest {
        part(z, n);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pure permutation is the documented one, and it is a permutation.
    #[test]
    fn the_pure_order_is_zero_then_alternating_signs() {
        // For d: molden slots 0..5 read engine indices for m = 0, +1, -1, +2, -2,
        // and the engine stores m ascending from -2 at index 0.
        let l = 2usize;
        let expected = [2, 3, 1, 4, 0];
        for (k, want) in expected.iter().enumerate() {
            let got = if k == 0 {
                l
            } else if k % 2 == 1 {
                l + k.div_ceil(2)
            } else {
                l - k / 2
            };
            assert_eq!(got, *want, "slot {k}");
        }
        // f: m = 0, +1, -1, +2, -2, +3, -3 -> indices 3, 4, 2, 5, 1, 6, 0.
        let l = 3usize;
        let mut seen = Vec::new();
        for k in 0..7usize {
            seen.push(if k == 0 {
                l
            } else if k % 2 == 1 {
                l + k.div_ceil(2)
            } else {
                l - k / 2
            });
        }
        assert_eq!(seen, [3, 4, 2, 5, 1, 6, 0]);
    }

    /// Every molden Cartesian list is a permutation of the engine's, so the
    /// lookup in `ao_map` can never miss.
    #[test]
    fn the_cartesian_lists_are_permutations_of_the_engines() {
        for l in 0..=4 {
            let mut molden = molden_cartesian_order(l);
            let mut engine = cartesian_components(l);
            molden.sort_unstable();
            engine.sort_unstable();
            assert_eq!(molden, engine, "l = {l}");
        }
    }

    /// The primitive normalization written out is the one `Shell::new` folded
    /// in: for a single-primitive shell the written coefficient is the
    /// contraction scaling alone, and for `s` that scaling is exactly one.
    #[test]
    fn a_single_s_primitive_writes_a_unit_coefficient() {
        use qemicore_basis::Shell;
        use qemicore_mol::geometry::Point;
        let shell = Shell::new(0, vec![0.7], &[1.0], Point::bohr(0.0, 0.0, 0.0), 0).expect("shell");
        let written = shell.coefficients[0] / primitive_norm(0, 0.7);
        assert!((written - 1.0).abs() < 1e-12, "wrote {written}");
    }

    /// Hill order: carbon first, hydrogen second, the rest alphabetical;
    /// without carbon, everything alphabetical.
    #[test]
    fn the_title_formula_is_in_hill_order() {
        use qemicore_mol::{Atom, geometry::Point};
        let at = |s: &str| Atom::new(s, Point::bohr(0.0, 0.0, 0.0)).expect("atom");
        let ethanol = Molecule {
            atoms: vec![
                at("O"),
                at("C"),
                at("C"),
                at("H"),
                at("H"),
                at("H"),
                at("H"),
                at("H"),
                at("H"),
            ],
            charge: 0,
            multiplicity: 1,
        };
        assert_eq!(formula(&ethanol), "C2H6O");
        let water = Molecule {
            atoms: vec![at("H"), at("H"), at("O")],
            charge: 0,
            multiplicity: 1,
        };
        assert_eq!(formula(&water), "H2O");
    }
}

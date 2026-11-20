//! Formatted checkpoint files (`.fchk`): a wavefunction written out for the
//! analysis tools that read Gaussian's.
//!
//! # Conventions
//!
//! The file is fixed-width text. Two header lines — a title, then job type,
//! method and basis in the Fortran layout `A10,A30,A30` — are followed by
//! named entries:
//!
//! ```text
//! Number of atoms                            I                2
//! Total Energy                               R     -1.116714000000000E+00
//! Atomic numbers                             I   N=           2
//!            1           1
//! Current cartesian coordinates              R   N=           6
//!   0.00000000E+00  0.00000000E+00  0.00000000E+00  0.00000000E+00  0.00000000E+00
//!   1.40000000E+00
//! ```
//!
//! A scalar is `A40,3X,A1,5X` and then `I12` or `1PE22.15`; an array is
//! `A40,3X,A1,3X,'N=',I12` and then its values, integers six to a line as
//! `6I12` and reals five to a line as `5(1PE16.8)`. Coordinates are in bohr
//! and energies in hartree.
//!
//! [`run`] writes, in this order: the atom and electron counts, `Atomic
//! numbers`, `Nuclear charges`, `Current cartesian coordinates`; when a basis
//! is given, the shell counts, `Shell types`, `Number of primitives per
//! shell`, `Shell to atom map`, `Primitive exponents`, `Contraction
//! coefficients`, `Coordinates of each shell`; `Total Energy`; and when
//! orbitals are given, `Alpha Orbital Energies` and `Alpha MO coefficients`
//! (and the `Beta` pair for an unrestricted wavefunction). MO coefficients
//! are stored orbital by orbital: all basis-function coefficients of the
//! first orbital, then of the second.
//!
//! # Shells, and the order of the functions in them
//!
//! A shell type is `0` for `s`, `1` for `p`, `2` for six Cartesian `d`
//! functions, `-2` for five pure ones, `3` for ten Cartesian `f` functions
//! and `-3` for seven pure ones. Within a shell the functions are in
//! Gaussian's order, which is the order every number indexed by basis
//! function in the file — the MO coefficients here — is in:
//!
//! | shell | functions, in order |
//! |---|---|
//! | `p` | `X, Y, Z` |
//! | Cartesian `d` | `XX, YY, ZZ, XY, XZ, YZ` |
//! | Cartesian `f` | `XXX, YYY, ZZZ, XYY, XXY, XXZ, XZZ, YZZ, YYZ, XYZ` |
//! | pure `d` | `3ZZ-RR, XZ, YZ, XX-YY, XY` — `m = 0, +1, −1, +2, −2` |
//! | pure `f` | `ZZZ-ZRR, XZZ-XRR, YZZ-YRR, XXZ-YYZ, XYZ, XXX-XYY, XXY-YYY` — `m = 0, +1, −1, +2, −2, +3, −3` |
//!
//! [`FchkData`] holds a wavefunction **in these conventions**. This
//! workspace orders its functions differently — Cartesian components by
//! decreasing power of `x`, then `y`; pure components by ascending `m`
//! (`qemicore_basis::ordering`) — so two functions carry a native basis and
//! native orbitals across: [`shell_from_native`] turns a native shell into a
//! shell of the file, and [`function_map`] gives, for each function of the
//! file, the native function it is and the sign it takes. The sign is `+1`
//! for every Cartesian function and is read off the native
//! Cartesian-to-pure transformation for a pure one, so that the file's
//! function has a positive coefficient on the monomial its name leads with
//! (`ZZ` in `3ZZ-RR`, `XXX` in `XXX-XYY`).
//!
//! **What the documentation fixes and what it does not.** The order above
//! and the shell-type codes are in the format's description. The
//! normalisation of the individual functions is not: the description says
//! only that the contraction coefficients are those "of each normalized
//! primitive shell". This writer takes every basis function — each
//! Cartesian component and each pure function — to be normalised to one,
//! which is how this workspace normalises its own, and writes MO
//! coefficients on that footing. The tests hold the consequence that needs
//! no other program: the overlap matrix rebuilt from the text of a written
//! file, with the functions in the order above, is the native overlap
//! matrix carried through [`function_map`], and the written orbitals are
//! orthonormal in it. Whether Gaussian normalises `XY` and `XX` alike was
//! not verified against a file it wrote.
//!
//! # What is refused
//!
//! **Shells of `g` and above.** The description gives codes and an order
//! through `f` only. Combined `sp` shells (type `-1`) are not written
//! either; give the `s` and the `p` part as two shells.
//!
//! **Numbers the format cannot hold.** `1PE16.8` has a two-digit exponent, so
//! a non-zero magnitude outside `1e-99 … 9.99e99` is refused, not written in
//! the three-digit form only Fortran reads back. Arrays carry nine
//! significant digits and scalars sixteen: this is an export for analysis,
//! and not a round trip.
//!
//! The total SCF density is not written; a reader that needs it and does not
//! build it from the orbitals will not accept the file. Neither are the
//! `Pure/Cartesian d shells` and `Pure/Cartesian f shells` entries, whose
//! values the description shows in an example and does not define.
//!
//! # Checked against the format's description
//!
//! Read on 2026-10-14: "Interfacing to Gaussian 16" at
//! gaussian.com/interfacing, section "Structure of the Formatted Checkpoint
//! File". The two header lines (`A10,A30,A30` for type, method, basis), the
//! scalar layouts `A40,3X,A1,5X,I12` and `E22.15`, the array header
//! `A40,3X,A1,3X,'N=',I12` with `6I12` and `5E16.8` bodies, atomic units
//! throughout, the entry names written here, the shell-type codes
//! ("0=s, 1=p, -1=sp, 2=6d, -2=5d, 3=10f, -3=7f"), the one-based shell to
//! atom map and the two function orders are all as that section gives them.
//! An earlier version of this module wrote the same layout from memory and
//! stopped at `p` because the function order had not been verified; nothing
//! in the layout had to change.
//!
//! Not checked: no file written by Gaussian was compared with one written
//! here, and no reader of the format (a visualiser, `unfchk`) was run on
//! one.
//!
//! # The bridge from a result
//!
//! This crate sits above the basis library and below the engines, so it
//! cannot take a result apart itself. What a caller with a converged
//! wavefunction does is: [`shell_from_native`] on each shell of its
//! `BasisSet`, [`function_map`] on those, [`FunctionMap::orbitals`] on each
//! spin block of coefficients laid out orbital by orbital, and [`run`] on
//! the [`FchkData`] they make. Molden and cube files are written by
//! `qemicore_props::molden` and `qemicore_props::cube`, which sit below
//! this crate and take the same native basis and coefficients directly;
//! they are not duplicated here.

use std::fmt::Write as _;

use qemicore_basis::ordering::{cart_to_pure, cartesian_components, pure_components};
use qemicore_basis::shell::{Shell, double_factorial_odd};
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

const FORMAT: &str = "fchk";

/// Highest angular momentum a shell may have: the format's description
/// gives shell types and a function order through `f`.
pub const MAX_ANGULAR_MOMENTUM: u32 = 3;

/// Most basis functions a file may hold.
///
/// The MO coefficients are a dense `n × n` block of sixteen-byte fields: at
/// 2048 functions one spin block is 64 MiB of text.
pub const MAX_BASIS_FUNCTIONS: usize = 2048;

/// Smallest non-zero magnitude `1PE16.8` writes with a two-digit exponent.
pub const MIN_MAGNITUDE: f64 = 1e-99;

/// Largest magnitude `1PE16.8` writes with a two-digit exponent.
pub const MAX_MAGNITUDE: f64 = 9.99e99;

/// One atom of the structure.
#[derive(Debug, Clone, PartialEq)]
pub struct FchkAtom {
    /// Atomic number.
    pub atomic_number: u32,
    /// Position in bohr.
    pub position: [f64; 3],
}

/// One contracted shell.
#[derive(Debug, Clone, PartialEq)]
pub struct FchkShell {
    /// Index of the atom the shell sits on, counted from zero.
    pub atom: usize,
    /// Angular momentum, `0` for `s` to `3` for `f`; higher is refused.
    pub angular_momentum: u32,
    /// Whether a `d` or `f` shell holds the `2l + 1` pure functions and not
    /// the Cartesian ones. Without meaning for `s` and `p`, whose functions
    /// are the same either way.
    pub pure: bool,
    /// Primitive exponents, in bohr⁻².
    pub exponents: Vec<f64>,
    /// Contraction coefficients of the **normalised** primitives, one per
    /// exponent, as basis-set libraries tabulate them.
    pub coefficients: Vec<f64>,
}

/// One spin block of molecular orbitals.
#[derive(Debug, Clone, PartialEq)]
pub struct FchkOrbitals {
    /// Orbital energies in hartree, one per orbital.
    pub energies: Vec<f64>,
    /// Coefficients over the normalised contracted basis functions, orbital
    /// by orbital: `coefficients[i * n + μ]` is basis function `μ` of orbital
    /// `i`, with `n` basis functions in shell order and, within a shell, in
    /// the order of the file (see the module documentation).
    /// [`FunctionMap::orbitals`] puts native coefficients in that order.
    pub coefficients: Vec<f64>,
}

/// What a formatted checkpoint file is written from.
#[derive(Debug, Clone, PartialEq)]
pub struct FchkData {
    /// First line of the file; at most 72 characters, on one line.
    pub title: String,
    /// Job type, such as `SP`; at most 10 characters.
    pub job_type: String,
    /// Method, such as `RHF`; at most 30 characters.
    pub method: String,
    /// Basis-set name; at most 30 characters.
    pub basis_name: String,
    /// The atoms.
    pub atoms: Vec<FchkAtom>,
    /// Total charge.
    pub charge: i32,
    /// Spin multiplicity `2S + 1`.
    pub multiplicity: u32,
    /// The basis, or empty to write a file with no basis and no orbitals.
    pub shells: Vec<FchkShell>,
    /// Total energy in hartree.
    pub total_energy: f64,
    /// The α orbitals, or the orbitals of a restricted wavefunction.
    pub alpha: Option<FchkOrbitals>,
    /// The β orbitals of an unrestricted wavefunction.
    pub beta: Option<FchkOrbitals>,
}

impl FchkShell {
    /// Number of basis functions the shell holds.
    #[must_use]
    pub fn functions(&self) -> usize {
        let l = self.angular_momentum as usize;
        if self.pure && l >= 2 {
            2 * l + 1
        } else {
            (l + 1) * (l + 2) / 2
        }
    }

    /// The shell-type code of the file: `l`, or `-l` for a pure `d` or `f`.
    #[must_use]
    pub fn shell_type(&self) -> i64 {
        let l = i64::from(self.angular_momentum);
        if self.pure && l >= 2 { -l } else { l }
    }
}

/// Gaussian's order of the Cartesian functions of a shell, as the powers of
/// `x`, `y` and `z`: `XX, YY, ZZ, XY, XZ, YZ` for `d`.
const fn gaussian_cartesian(l: u32) -> Option<&'static [(u32, u32, u32)]> {
    Some(match l {
        0 => &[(0, 0, 0)],
        1 => &[(1, 0, 0), (0, 1, 0), (0, 0, 1)],
        2 => &[
            (2, 0, 0),
            (0, 2, 0),
            (0, 0, 2),
            (1, 1, 0),
            (1, 0, 1),
            (0, 1, 1),
        ],
        3 => &[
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
        _ => return None,
    })
}

/// Gaussian's order of the pure functions of a shell: each `m`, and the
/// monomial its name leads with, whose coefficient is positive.
const fn gaussian_pure(l: u32) -> Option<&'static [(i32, (u32, u32, u32))]> {
    Some(match l {
        // 3ZZ-RR, XZ, YZ, XX-YY, XY
        2 => &[
            (0, (0, 0, 2)),
            (1, (1, 0, 1)),
            (-1, (0, 1, 1)),
            (2, (2, 0, 0)),
            (-2, (1, 1, 0)),
        ],
        // ZZZ-ZRR, XZZ-XRR, YZZ-YRR, XXZ-YYZ, XYZ, XXX-XYY, XXY-YYY
        3 => &[
            (0, (0, 0, 3)),
            (1, (1, 0, 2)),
            (-1, (0, 1, 2)),
            (2, (2, 0, 1)),
            (-2, (1, 1, 1)),
            (3, (3, 0, 0)),
            (-3, (2, 1, 0)),
        ],
        _ => return None,
    })
}

fn unordered(index: usize, shell: &FchkShell) -> QError {
    QError::Unsupported {
        what: format!(
            "{FORMAT}: shell {index} has angular momentum {}",
            shell.angular_momentum
        ),
        hint: Some(format!(
            "shells are written through angular momentum {MAX_ANGULAR_MOMENTUM} (f): the              format's description gives no shell type and no function order beyond it"
        )),
    }
}

fn internal(message: String) -> QError {
    QError::Internal {
        location: FORMAT.into(),
        message,
    }
}

/// For each basis function of the file, the native function it is and the
/// sign it takes.
#[derive(Debug, Clone, PartialEq)]
pub struct FunctionMap {
    /// `source[μ]` is the index, in this workspace's function order, of the
    /// file's basis function `μ`.
    pub source: Vec<usize>,
    /// `sign[μ]` is `+1.0` or `-1.0`: the file's function `μ` is that sign
    /// times the native function `source[μ]`.
    pub sign: Vec<f64>,
}

impl FunctionMap {
    /// Number of basis functions.
    #[must_use]
    pub fn len(&self) -> usize {
        self.source.len()
    }

    /// Whether the basis is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.source.is_empty()
    }

    /// Native orbital coefficients in the order and signs of the file.
    ///
    /// `native[i * n + ν]` is native basis function `ν` of orbital `i`, with
    /// `n = self.len()`; the result is laid out the same way over the file's
    /// functions, as [`FchkOrbitals::coefficients`] wants it.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when the length of `native` is not a
    /// multiple of the number of basis functions.
    pub fn orbitals(&self, native: &[f64]) -> Result<Vec<f64>> {
        let n = self.len();
        if n == 0 || !native.len().is_multiple_of(n) {
            return Err(bad(
                "orbitals",
                format!(
                    "{} coefficients are not whole orbitals over {n} basis functions",
                    native.len()
                ),
            ));
        }
        let mut out = Vec::with_capacity(native.len());
        for orbital in native.chunks_exact(n) {
            for (source, sign) in self.source.iter().zip(&self.sign) {
                let value = orbital.get(*source).ok_or_else(|| {
                    internal(format!("function {source} is outside {n} functions"))
                })?;
                out.push(sign * value);
            }
        }
        Ok(out)
    }
}

/// Where each basis function of the file sits in this workspace's order, and
/// with what sign, for a basis given as the file's shells.
///
/// # Errors
/// [`QError::Unsupported`] for a shell above [`MAX_ANGULAR_MOMENTUM`].
pub fn function_map(shells: &[FchkShell]) -> Result<FunctionMap> {
    let mut map = FunctionMap {
        source: Vec::new(),
        sign: Vec::new(),
    };
    let mut offset = 0_usize;
    for (index, shell) in shells.iter().enumerate() {
        let l = shell.angular_momentum;
        let native_cartesian = cartesian_components(l.min(MAX_ANGULAR_MOMENTUM));
        let position = |powers: &(u32, u32, u32)| {
            native_cartesian
                .iter()
                .position(|native| native == powers)
                .ok_or_else(|| internal(format!("no native component {powers:?} for l = {l}")))
        };
        if shell.pure && l >= 2 {
            let order = gaussian_pure(l).ok_or_else(|| unordered(index, shell))?;
            let native_m = pure_components(l);
            let transform = cart_to_pure(l);
            let columns = native_m.len();
            for (m, leading) in order {
                let column = native_m
                    .iter()
                    .position(|native| native == m)
                    .ok_or_else(|| internal(format!("no native m = {m} for l = {l}")))?;
                let weight = transform
                    .get(position(leading)? * columns + column)
                    .copied()
                    .unwrap_or(0.0);
                if weight == 0.0 {
                    return Err(internal(format!(
                        "the native harmonic l = {l}, m = {m} has no {leading:?} term"
                    )));
                }
                map.source.push(offset + column);
                map.sign.push(weight.signum());
            }
        } else {
            let order = gaussian_cartesian(l).ok_or_else(|| unordered(index, shell))?;
            for powers in order {
                map.source.push(offset + position(powers)?);
                map.sign.push(1.0);
            }
        }
        offset += shell.functions();
    }
    Ok(map)
}

/// A shell of this workspace's basis as a shell of the file.
///
/// The native coefficients carry the normalisation of each primitive and of
/// the contraction; the file wants coefficients of normalised primitives, so
/// each is divided by its primitive's norm
/// `N_l(α) = (2α/π)^{3/4} · √((4α)^l / (2l−1)!!)`. What is left includes the
/// factor that normalises the contraction, which is one for a basis set
/// tabulated normalised.
///
/// # Errors
/// [`QError::Unsupported`] above [`MAX_ANGULAR_MOMENTUM`];
/// [`QError::InvalidInput`] for a shell whose exponents and coefficients
/// disagree in number.
pub fn shell_from_native(shell: &Shell) -> Result<FchkShell> {
    let converted = FchkShell {
        atom: shell.atom,
        angular_momentum: shell.l,
        pure: shell.pure && shell.l >= 2,
        exponents: shell.exponents.clone(),
        coefficients: Vec::new(),
    };
    if shell.l > MAX_ANGULAR_MOMENTUM {
        return Err(unordered(shell.atom, &converted));
    }
    if shell.exponents.len() != shell.coefficients.len() {
        return Err(bad(
            "shells",
            format!(
                "a native shell has {} exponents and {} coefficients",
                shell.exponents.len(),
                shell.coefficients.len()
            ),
        ));
    }
    let l = f64::from(shell.l);
    let coefficients = shell
        .exponents
        .iter()
        .zip(&shell.coefficients)
        .map(|(alpha, coefficient)| {
            let norm = (2.0 * alpha / std::f64::consts::PI).powf(0.75)
                * ((4.0 * alpha).powf(l) / double_factorial_odd(shell.l)).sqrt();
            coefficient / norm
        })
        .collect();
    Ok(FchkShell {
        coefficients,
        ..converted
    })
}

fn bad(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: format!("{FORMAT}.{field}"),
        message,
    }
}

/// A real in Fortran `1PEw.d`: one digit before the point, `d` after, and a
/// signed two-digit exponent.
fn real(value: f64, width: usize, decimals: usize, what: &str) -> Result<String> {
    if !value.is_finite() {
        return Err(bad(what, "a value is not finite".into()));
    }
    let magnitude = value.abs();
    if magnitude != 0.0 && !(MIN_MAGNITUDE..=MAX_MAGNITUDE).contains(&magnitude) {
        return Err(QError::Unsupported {
            what: format!("{FORMAT}: the value {value:e} in `{what}`"),
            hint: Some(
                "the format's two-digit exponent stops at 1e-99 and 9.99e99; zero the value \
                 knowingly or rescale it"
                    .into(),
            ),
        });
    }
    let scientific = format!("{value:.decimals$E}");
    let (mantissa, exponent) = scientific.split_once('E').ok_or_else(|| QError::Internal {
        location: FORMAT.into(),
        message: format!("`{scientific}` has no exponent"),
    })?;
    let exponent: i32 = exponent.parse().map_err(|_| QError::Internal {
        location: FORMAT.into(),
        message: format!("`{scientific}` has a malformed exponent"),
    })?;
    let sign = if exponent < 0 { '-' } else { '+' };
    let field = format!("{mantissa}E{sign}{:02}", exponent.abs());
    Ok(format!("{field:>width$}"))
}

fn integer_scalar(out: &mut String, name: &str, value: impl std::fmt::Display) {
    let _ = writeln!(out, "{name:<40}   I     {value:>12}");
}

fn real_scalar(out: &mut String, name: &str, value: f64) -> Result<()> {
    let _ = writeln!(out, "{name:<40}   R     {}", real(value, 22, 15, name)?);
    Ok(())
}

fn integer_array<T: std::fmt::Display>(out: &mut String, name: &str, values: &[T]) {
    let _ = writeln!(out, "{name:<40}   I   N={:>12}", values.len());
    for line in values.chunks(6) {
        for value in line {
            let _ = write!(out, "{value:>12}");
        }
        out.push('\n');
    }
}

fn real_array(ctx: &Ctx, out: &mut String, name: &str, values: &[f64]) -> Result<()> {
    let _ = writeln!(out, "{name:<40}   R   N={:>12}", values.len());
    for (index, line) in values.chunks(5).enumerate() {
        if index.is_multiple_of(4096) {
            ctx.check_cancelled()?;
        }
        for value in line {
            out.push_str(&real(*value, 16, 8, name)?);
        }
        out.push('\n');
    }
    Ok(())
}

/// A header field: one line, within its width.
fn header_field<'a>(name: &str, value: &'a str, width: usize) -> Result<&'a str> {
    if value.chars().count() > width || value.contains(['\n', '\r']) {
        return Err(bad(
            name,
            format!("must be one line of at most {width} characters"),
        ));
    }
    Ok(value)
}

/// Number of basis functions, after checking every shell.
fn check_shells(data: &FchkData) -> Result<usize> {
    let mut functions = 0_usize;
    for (index, shell) in data.shells.iter().enumerate() {
        if shell.angular_momentum > MAX_ANGULAR_MOMENTUM {
            return Err(unordered(index, shell));
        }
        if shell.atom >= data.atoms.len() {
            return Err(bad(
                "shells",
                format!(
                    "shell {index} sits on atom {}, which does not exist",
                    shell.atom
                ),
            ));
        }
        if shell.exponents.is_empty() || shell.exponents.len() != shell.coefficients.len() {
            return Err(bad(
                "shells",
                format!(
                    "shell {index} has {} exponents and {} coefficients",
                    shell.exponents.len(),
                    shell.coefficients.len()
                ),
            ));
        }
        if shell.exponents.iter().any(|e| !(e.is_finite() && *e > 0.0)) {
            return Err(bad(
                "shells",
                format!("shell {index} has an exponent that is not positive and finite"),
            ));
        }
        functions += shell.functions();
    }
    if functions > MAX_BASIS_FUNCTIONS {
        return Err(QError::Unsupported {
            what: format!("{FORMAT}: {functions} basis functions"),
            hint: Some(format!(
                "files stop at {MAX_BASIS_FUNCTIONS} basis functions"
            )),
        });
    }
    Ok(functions)
}

fn check_orbitals(name: &str, orbitals: &FchkOrbitals, functions: usize) -> Result<()> {
    let count = orbitals.energies.len();
    if count == 0 || count > functions {
        return Err(bad(
            name,
            format!("{count} orbitals for {functions} basis functions"),
        ));
    }
    if orbitals.coefficients.len() != count * functions {
        return Err(bad(
            name,
            format!(
                "{} coefficients, not {count} orbitals x {functions} basis functions",
                orbitals.coefficients.len()
            ),
        ));
    }
    Ok(())
}

/// The α and β electron counts of the structure.
fn electrons(data: &FchkData) -> Result<(u64, u64)> {
    let nuclear: i64 = data.atoms.iter().map(|a| i64::from(a.atomic_number)).sum();
    let total = nuclear - i64::from(data.charge);
    let unpaired = i64::from(data.multiplicity) - 1;
    if data.multiplicity == 0 || total < 0 || unpaired > total || (total - unpaired) % 2 != 0 {
        return Err(bad(
            "multiplicity",
            format!(
                "charge {} and multiplicity {} do not fit {nuclear} protons",
                data.charge, data.multiplicity
            ),
        ));
    }
    let beta = u64::try_from((total - unpaired) / 2).unwrap_or(0);
    let alpha = beta + u64::try_from(unpaired).unwrap_or(0);
    Ok((alpha, beta))
}

fn basis_section(ctx: &Ctx, out: &mut String, data: &FchkData) -> Result<()> {
    let shells = &data.shells;
    let primitives: usize = shells.iter().map(|s| s.exponents.len()).sum();
    let highest = shells.iter().map(|s| s.angular_momentum).max().unwrap_or(0);
    let largest = shells.iter().map(|s| s.exponents.len()).max().unwrap_or(0);
    integer_scalar(out, "Number of contracted shells", shells.len());
    integer_scalar(out, "Number of primitive shells", primitives);
    integer_scalar(out, "Highest angular momentum", highest);
    integer_scalar(out, "Largest degree of contraction", largest);
    let types: Vec<i64> = shells.iter().map(FchkShell::shell_type).collect();
    integer_array(out, "Shell types", &types);
    let counts: Vec<usize> = shells.iter().map(|s| s.exponents.len()).collect();
    integer_array(out, "Number of primitives per shell", &counts);
    // Atoms are counted from one in the file.
    let map: Vec<usize> = shells.iter().map(|s| s.atom + 1).collect();
    integer_array(out, "Shell to atom map", &map);
    let exponents: Vec<f64> = shells
        .iter()
        .flat_map(|s| s.exponents.iter().copied())
        .collect();
    real_array(ctx, out, "Primitive exponents", &exponents)?;
    let coefficients: Vec<f64> = shells
        .iter()
        .flat_map(|s| s.coefficients.iter().copied())
        .collect();
    real_array(ctx, out, "Contraction coefficients", &coefficients)?;
    let centres: Vec<f64> = shells
        .iter()
        .flat_map(|s| data.atoms[s.atom].position)
        .collect();
    real_array(ctx, out, "Coordinates of each shell", &centres)
}

/// Write a formatted checkpoint file.
///
/// # Errors
/// [`QError::Unsupported`] for a shell above [`MAX_ANGULAR_MOMENTUM`], for
/// more than [`MAX_BASIS_FUNCTIONS`] basis functions, and for a non-zero
/// value outside [`MIN_MAGNITUDE`]`…`[`MAX_MAGNITUDE`].
/// [`QError::InvalidInput`] for no atoms, an atomic number of zero, a header
/// field that is too long or spans lines, a charge and multiplicity the
/// protons cannot have, a non-finite value, a malformed shell, orbitals
/// without a basis or of the wrong size, or β orbitals without α.
/// [`QError::MemoryExceeded`] when the text does not fit the budget of `ctx`,
/// and [`QError::Cancelled`].
pub fn run(ctx: &Ctx, data: &FchkData) -> Result<String> {
    ctx.check_cancelled()?;
    if data.atoms.is_empty() || data.atoms.iter().any(|a| a.atomic_number == 0) {
        return Err(bad(
            "atoms",
            "a file needs at least one atom, each with a positive atomic number".into(),
        ));
    }
    let (alpha, beta) = electrons(data)?;
    let functions = check_shells(data)?;
    for (name, orbitals) in [("alpha", &data.alpha), ("beta", &data.beta)] {
        if let Some(orbitals) = orbitals {
            if functions == 0 {
                return Err(bad(name, "orbitals are given without a basis".into()));
            }
            check_orbitals(name, orbitals, functions)?;
        }
    }
    if data.beta.is_some() && data.alpha.is_none() {
        return Err(bad("beta", "beta orbitals are given without alpha".into()));
    }

    // Sixteen bytes a real, and the fixed entries; checked, since the text is returned.
    let reals = [&data.alpha, &data.beta]
        .iter()
        .filter_map(|o| o.as_ref())
        .map(|o| o.coefficients.len() + o.energies.len())
        .sum::<usize>()
        + 8 * data.atoms.len()
        + 5 * data.shells.iter().map(|s| s.exponents.len()).sum::<usize>();
    let bytes = u64::try_from(reals).unwrap_or(u64::MAX).saturating_mul(17);
    ctx.memory().check(bytes.saturating_add(4096))?;

    let mut out = String::new();
    let _ = writeln!(out, "{}", header_field("title", &data.title, 72)?);
    let _ = writeln!(
        out,
        "{:<10}{:<30}{:<30}",
        header_field("job_type", &data.job_type, 10)?,
        header_field("method", &data.method, 30)?,
        header_field("basis_name", &data.basis_name, 30)?,
    );
    integer_scalar(&mut out, "Number of atoms", data.atoms.len());
    integer_scalar(&mut out, "Charge", data.charge);
    integer_scalar(&mut out, "Multiplicity", data.multiplicity);
    integer_scalar(&mut out, "Number of electrons", alpha + beta);
    integer_scalar(&mut out, "Number of alpha electrons", alpha);
    integer_scalar(&mut out, "Number of beta electrons", beta);
    if functions > 0 {
        integer_scalar(&mut out, "Number of basis functions", functions);
    }
    let numbers: Vec<u32> = data.atoms.iter().map(|a| a.atomic_number).collect();
    integer_array(&mut out, "Atomic numbers", &numbers);
    let charges: Vec<f64> = numbers.iter().map(|z| f64::from(*z)).collect();
    real_array(ctx, &mut out, "Nuclear charges", &charges)?;
    let coordinates: Vec<f64> = data.atoms.iter().flat_map(|a| a.position).collect();
    real_array(ctx, &mut out, "Current cartesian coordinates", &coordinates)?;
    if functions > 0 {
        basis_section(ctx, &mut out, data)?;
    }
    real_scalar(&mut out, "Total Energy", data.total_energy)?;
    for (spin, orbitals) in [("Alpha", &data.alpha), ("Beta", &data.beta)] {
        if let Some(orbitals) = orbitals {
            real_array(
                ctx,
                &mut out,
                &format!("{spin} Orbital Energies"),
                &orbitals.energies,
            )?;
            real_array(
                ctx,
                &mut out,
                &format!("{spin} MO coefficients"),
                &orbitals.coefficients,
            )?;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reals_are_written_as_fortran_writes_them() {
        // 1PE16.8 and 1PE22.15 of values worked by hand.
        assert_eq!(real(0.0, 16, 8, "x").unwrap(), "  0.00000000E+00");
        assert_eq!(real(-0.0, 16, 8, "x").unwrap(), " -0.00000000E+00");
        assert_eq!(real(1.4, 16, 8, "x").unwrap(), "  1.40000000E+00");
        assert_eq!(
            real(-76.408_953_326_3, 16, 8, "x").unwrap(),
            " -7.64089533E+01"
        );
        assert_eq!(
            real(0.000_123_456_789, 16, 8, "x").unwrap(),
            "  1.23456789E-04"
        );
        assert_eq!(real(1e-99, 16, 8, "x").unwrap(), "  1.00000000E-99");
        assert_eq!(real(-9.99e99, 16, 8, "x").unwrap(), " -9.99000000E+99");
        assert_eq!(real(-76.5, 22, 15, "x").unwrap(), "-7.650000000000000E+01");
        assert_eq!(real(0.1, 22, 15, "x").unwrap(), " 1.000000000000000E-01");
        // Rounding that carries into the exponent keeps one digit before the point.
        assert_eq!(real(9.999_999_999, 16, 8, "x").unwrap(), "  1.00000000E+01");
        assert!(matches!(
            real(1e-100, 16, 8, "x"),
            Err(QError::Unsupported { .. })
        ));
        assert!(matches!(
            real(1e100, 16, 8, "x"),
            Err(QError::Unsupported { .. })
        ));
        assert!(matches!(
            real(f64::NAN, 16, 8, "x"),
            Err(QError::InvalidInput { .. })
        ));
        assert!(real(f64::INFINITY, 16, 8, "x").is_err());
    }
}

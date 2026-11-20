//! **Research track**: one small learned
//! result, promised as a result and not as a production feature.
//!
//! - [`basis`]: **learned basis functions.** STO-3G with one exponent scale
//!   per shell per atom, the scales predicted from the atom's surroundings by
//!   a Gaussian process trained on per-molecule variational optima. The
//!   number of functions never changes; only where they sit radially.
//!
//! In one line (committed weights, 2026-10-19; the module docs carry the
//! tables): the learned exponents lower held-out family molecules 18.2 mHa
//! below STO-3G, 99% of the form's own optimum but 1.8% of the gap to
//! 6-31G, and molecules of no training family 3.7 mHa (CO is raised).
//!
//! A second result, AI-generated starting orbitals from a learned
//! Slater–Koster correction to the SAD Fock matrix, saved 0.2 SCF
//! iterations beyond the SAD-Fock orbitals and was removed on 2026-11-18.
//!
//! The model is trained on small molecules of H, C, N and O
//! ([`training_molecules`]) at several bond-length scalings, measured on the
//! same molecules at *other* scalings and on four molecules none of the
//! training families contains ([`unseen_molecules`]), and reports what it
//! measured without rounding it up. It is not selected by any job: the
//! facade does not register it, and a job cannot name it.
//!
//! # What is not here
//!
//! - **A chemistry foundation model** and **quantum dynamics / response
//!   properties** — the other research lines considered — are
//!   not pursued (decided 2026-10-19). F12 explicit correlation lives in
//!   `qemicore-corr`.
//! - **Anything beyond STO-3G and H, C, N, O.** The model refuses another
//!   basis, another element, a charged or an open-shell molecule.

pub mod basis;

use qemicore_common::Result;
use qemicore_mol::{Atom, Molecule, Point};

/// Atomic numbers the research model is trained on: H, C, N, O.
pub const ELEMENTS: [u32; 4] = [1, 6, 7, 8];
/// The one basis the research model is trained for.
pub const BASIS: &str = "STO-3G";
/// Decay length of the environment features, bohr.
pub const WIDTH: f64 = 2.0;
/// Bond-length scalings of the training molecules.
pub const TRAINING_SCALES: [f64; 4] = [0.90, 1.00, 1.10, 1.25];
/// Bond-length scalings of the held-out molecules of the training families.
pub const BENCHMARK_SCALES: [f64; 3] = [0.95, 1.05, 1.18];
/// The training families, as [`training_molecules`] names them.
pub const FAMILIES: [&str; 11] = [
    "H2", "CH4", "NH3", "H2O", "HCN", "H2CO", "C2H2", "H2O2", "C2H6", "CH3CN", "HCOOH",
];
/// The held-out molecules of no training family, as [`unseen_molecules`]
/// names them.
pub const UNSEEN: [&str; 4] = ["CO", "N2", "C2H4", "CH3OH"];
/// Resolution features are rounded to, so that symmetry-equivalent atoms
/// give bit-identical features and are merged by the regressor.
pub const FEATURE_RESOLUTION: f64 = 1e-9;

/// A feature rounded to [`FEATURE_RESOLUTION`].
#[must_use]
pub fn rounded(x: f64) -> f64 {
    (x / FEATURE_RESOLUTION).round() * FEATURE_RESOLUTION
}

/// The surroundings of atom `a`: `Σ_B Z_B e^{−r_AB/w}` and `Σ_B e^{−r_AB/w}`
/// over the other atoms, `w` = [`WIDTH`], rounded.
#[must_use]
pub fn environment(mol: &Molecule, a: usize) -> [f64; 2] {
    let p = mol.atoms[a].position;
    let (mut charge, mut count) = (0.0, 0.0);
    for (b, atom) in mol.atoms.iter().enumerate() {
        if b == a {
            continue;
        }
        let weight = (-p.distance(&atom.position) / WIDTH).exp();
        charge += f64::from(atom.z) * weight;
        count += weight;
    }
    [rounded(charge), rounded(count)]
}

/// The nearest other atom of atom `a`: its distance (rounded) and its `Z`,
/// the larger `Z` on a tie; `(0, 0)` for a lone atom.
#[must_use]
pub fn nearest(mol: &Molecule, a: usize) -> [f64; 2] {
    let p = mol.atoms[a].position;
    let mut best: Option<(f64, u32)> = None;
    for (b, atom) in mol.atoms.iter().enumerate() {
        if b == a {
            continue;
        }
        let r = rounded(p.distance(&atom.position));
        best = match best {
            Some((d, z)) if d < r || (d.to_bits() == r.to_bits() && z >= atom.z) => Some((d, z)),
            _ => Some((r, atom.z)),
        };
    }
    best.map_or([0.0, 0.0], |(r, z)| [r, f64::from(z)])
}

/// Refuse a molecule outside the research model's domain: an element other
/// than H, C, N, O, a charge, or an open shell.
pub(crate) fn check_domain(mol: &Molecule, what: &str) -> Result<()> {
    if mol.charge != 0 || mol.multiplicity != 1 {
        return Err(crate::model::out_of_distribution(format!(
            "the research {what} model was trained on neutral closed-shell molecules"
        )));
    }
    if let Some(atom) = mol.atoms.iter().find(|a| !ELEMENTS.contains(&a.z)) {
        return Err(crate::model::out_of_distribution(format!(
            "element Z = {} is not in the research {what} model's training set {ELEMENTS:?}",
            atom.z
        )));
    }
    Ok(())
}

/// Refuse a basis other than [`BASIS`].
pub(crate) fn check_basis(name: &str, what: &str) -> Result<()> {
    if name.eq_ignore_ascii_case(BASIS) {
        Ok(())
    } else {
        Err(crate::model::out_of_distribution(format!(
            "the research {what} model was trained for {BASIS} only, not {name:?}"
        )))
    }
}

fn atom(symbol: &str, x: f64, y: f64, z: f64, scale: f64) -> Result<Atom> {
    Atom::new(symbol, Point::bohr(x * scale, y * scale, z * scale))
}

/// A molecule from `(symbol, x, y, z)` rows in bohr, every coordinate
/// multiplied by `scale` (so every distance is).
fn build(rows: &[(&str, f64, f64, f64)], scale: f64) -> Result<Molecule> {
    let atoms = rows
        .iter()
        .map(|&(s, x, y, z)| atom(s, x, y, z, scale))
        .collect::<Result<Vec<_>>>()?;
    Molecule::new(atoms, 0, 1)
}

/// `(sin θ, cos θ)` of an angle in degrees.
fn sc(degrees: f64) -> (f64, f64) {
    degrees.to_radians().sin_cos()
}

/// The eleven training families at `scale` times approximate equilibrium
/// geometries: H2, CH4, NH3, H2O, HCN, H2CO, C2H2, H2O2, C2H6, CH3CN and
/// HCOOH. The geometries are
/// entered from memory and serve only as sampling points, never as
/// reference data. Names are `family@scale`.
///
/// # Errors
/// Only if an element symbol or a molecule is refused, which these are not.
#[allow(
    clippy::too_many_lines,
    reason = "a geometry table: eleven molecules, one block each"
)]
pub fn training_molecules(scale: f64) -> Result<Vec<(String, Molecule)>> {
    let mut out = Vec::new();
    let mut push = |name: &str, rows: &[(&str, f64, f64, f64)]| -> Result<()> {
        out.push((format!("{name}@{scale}"), build(rows, scale)?));
        Ok(())
    };
    push("H2", &[("H", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, 1.40)])?;
    {
        let r = 2.05 / 3.0_f64.sqrt();
        push(
            "CH4",
            &[
                ("C", 0.0, 0.0, 0.0),
                ("H", r, r, r),
                ("H", r, -r, -r),
                ("H", -r, r, -r),
                ("H", -r, -r, r),
            ],
        )?;
    }
    {
        let r = 1.91;
        let cos_hnh = 106.7_f64.to_radians().cos();
        let sin_a = ((2.0 / 3.0) * (1.0 - cos_hnh)).sqrt();
        let cos_a = (1.0 - sin_a * sin_a).sqrt();
        let mut rows = vec![("N", 0.0, 0.0, 0.0)];
        for k in 0..3 {
            let phi = 2.0 * std::f64::consts::PI * f64::from(k) / 3.0;
            rows.push(("H", r * sin_a * phi.cos(), r * sin_a * phi.sin(), r * cos_a));
        }
        push("NH3", &rows)?;
    }
    {
        let (s, c) = sc(104.5 / 2.0);
        let r = 1.81;
        push(
            "H2O",
            &[
                ("O", 0.0, 0.0, 0.0),
                ("H", r * s, 0.0, r * c),
                ("H", -r * s, 0.0, r * c),
            ],
        )?;
    }
    push(
        "HCN",
        &[
            ("C", 0.0, 0.0, 0.0),
            ("N", 0.0, 0.0, 2.18),
            ("H", 0.0, 0.0, -2.01),
        ],
    )?;
    {
        // H–C–O angle 121.75 degrees.
        let (s, c) = sc(180.0 - 121.75);
        let r = 2.08;
        push(
            "H2CO",
            &[
                ("C", 0.0, 0.0, 0.0),
                ("O", 0.0, 0.0, 2.28),
                ("H", r * s, 0.0, -r * c),
                ("H", -r * s, 0.0, -r * c),
            ],
        )?;
    }
    push(
        "C2H2",
        &[
            ("C", 0.0, 0.0, -1.135),
            ("C", 0.0, 0.0, 1.135),
            ("H", 0.0, 0.0, -3.135),
            ("H", 0.0, 0.0, 3.135),
        ],
    )?;
    {
        // O–O 2.74, O–H 1.83, O–O–H 100 degrees, dihedral 112 degrees.
        let (s, c) = sc(100.0);
        let r = 1.83;
        let (s1, c1) = sc(-56.0);
        let (s2, c2) = sc(56.0);
        push(
            "H2O2",
            &[
                ("O", 0.0, 0.0, -1.37),
                ("O", 0.0, 0.0, 1.37),
                ("H", r * s * c1, r * s * s1, -1.37 + r * c),
                ("H", r * s * c2, r * s * s2, 1.37 - r * c),
            ],
        )?;
    }
    {
        // C–C 2.91, C–H 2.06, H–C–C 111 degrees, staggered.
        let (s, c) = sc(111.0);
        let (r, h) = (2.06, 1.455);
        let mut rows = vec![("C", 0.0, 0.0, -h), ("C", 0.0, 0.0, h)];
        for phi in [0.0_f64, 120.0, 240.0] {
            let (sp, cp) = sc(phi);
            rows.push(("H", r * s * cp, r * s * sp, -h + r * c));
        }
        for phi in [60.0_f64, 180.0, 300.0] {
            let (sp, cp) = sc(phi);
            rows.push(("H", r * s * cp, r * s * sp, h - r * c));
        }
        push("C2H6", &rows)?;
    }
    {
        // C–C 2.76, C≡N 2.19, C–H 2.06, H–C–C 110 degrees.
        let (s, c) = sc(110.0);
        let r = 2.06;
        let mut rows = vec![
            ("C", 0.0, 0.0, 0.0),
            ("C", 0.0, 0.0, 2.76),
            ("N", 0.0, 0.0, 4.95),
        ];
        for phi in [0.0_f64, 120.0, 240.0] {
            let (sp, cp) = sc(phi);
            rows.push(("H", r * s * cp, r * s * sp, r * c));
        }
        push("CH3CN", &rows)?;
    }
    {
        // Planar: C=O 2.28, C–O 2.55, C–H 2.07, O–H 1.84; O=C–O 125,
        // O=C–H 124 and C–O–H 107 degrees.
        let o2 = (2.55 * sc(125.0).0, 2.55 * sc(125.0).1);
        let h1 = (2.07 * sc(-124.0).0, 2.07 * sc(-124.0).1);
        // From O2, the direction to C turned by 107 degrees away from C=O.
        let to_c = (-o2.0).atan2(-o2.1).to_degrees();
        let (sh, ch) = sc(to_c + 107.0);
        push(
            "HCOOH",
            &[
                ("C", 0.0, 0.0, 0.0),
                ("O", 0.0, 0.0, 2.28),
                ("O", o2.0, 0.0, o2.1),
                ("H", h1.0, 0.0, h1.1),
                ("H", o2.0 + 1.84 * sh, 0.0, o2.1 + 1.84 * ch),
            ],
        )?;
    }
    Ok(out)
}

/// Four molecules of H, C, N, O none of the training families contains, at
/// approximate equilibrium (entered from memory; sampling points only): CO,
/// N2, C2H4, CH3OH.
///
/// # Errors
/// Only if an element symbol or a molecule is refused, which these are not.
pub fn unseen_molecules() -> Result<Vec<(String, Molecule)>> {
    let mut out = Vec::new();
    out.push((
        "CO".to_owned(),
        build(&[("C", 0.0, 0.0, 0.0), ("O", 0.0, 0.0, 2.13)], 1.0)?,
    ));
    out.push((
        "N2".to_owned(),
        build(&[("N", 0.0, 0.0, 0.0), ("N", 0.0, 0.0, 2.07)], 1.0)?,
    ));
    {
        // C=C 2.53, C–H 2.05, H–C–H 117.4 degrees, planar.
        let (s, c) = sc(117.4 / 2.0);
        let (r, h) = (2.05, 1.265);
        out.push((
            "C2H4".to_owned(),
            build(
                &[
                    ("C", 0.0, 0.0, -h),
                    ("C", 0.0, 0.0, h),
                    ("H", r * s, 0.0, -h - r * c),
                    ("H", -r * s, 0.0, -h - r * c),
                    ("H", r * s, 0.0, h + r * c),
                    ("H", -r * s, 0.0, h + r * c),
                ],
                1.0,
            )?,
        ));
    }
    {
        // C–O 2.70, C–H 2.06, O–H 1.81, C–O–H 108.5, O–C–H 109.5, staggered.
        let (so, co) = sc(108.5);
        let (sh, ch) = sc(109.5);
        let (r_ch, r_oh, r_co) = (2.06, 1.81, 2.70);
        let mut rows = vec![
            ("C", 0.0, 0.0, 0.0),
            ("O", 0.0, 0.0, r_co),
            ("H", r_oh * so, 0.0, r_co - r_oh * co),
        ];
        for phi in [60.0_f64, 180.0, 300.0] {
            let (sp, cp) = sc(phi);
            rows.push(("H", r_ch * sh * cp, r_ch * sh * sp, r_ch * ch));
        }
        out.push(("CH3OH".to_owned(), build(&rows, 1.0)?));
    }
    Ok(out)
}

/// Molecules the model must refuse: an element outside the set (HF, LiH)
/// and a cation (H3O+).
///
/// # Errors
/// Only if an element symbol or a molecule is refused, which these are not.
pub fn refused_molecules() -> Result<Vec<(String, Molecule)>> {
    let (s, c) = sc(113.0);
    Ok(vec![
        (
            "HF".to_owned(),
            build(&[("F", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, 1.73)], 1.0)?,
        ),
        (
            "LiH".to_owned(),
            build(&[("Li", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, 3.02)], 1.0)?,
        ),
        ("H3O+".to_owned(), {
            let r = 1.84;
            let atoms = [0.0_f64, 120.0, 240.0]
                .iter()
                .map(|&phi| {
                    let (sp, cp) = sc(phi);
                    Atom::new("H", Point::bohr(r * s * cp, r * s * sp, -r * c))
                })
                .chain(std::iter::once(Atom::new("O", Point::bohr(0.0, 0.0, 0.0))))
                .collect::<Result<Vec<_>>>()?;
            Molecule::new(atoms, 1, 1)?
        }),
    ])
}

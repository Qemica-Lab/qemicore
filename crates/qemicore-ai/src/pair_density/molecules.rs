//! The molecules the pair-density model is trained and measured on.
//!
//! Every geometry is built by formula from approximate equilibrium bond
//! lengths and angles (bohr and degrees, entered from memory): sampling
//! points only, never reference data. Three classes, by charge and
//! multiplicity: neutral closed-shell molecules, closed-shell ions, and
//! neutral radicals and triplets (named with their multiplicity in
//! brackets, `OH[2]`).

use qemicore_common::Result;
use qemicore_mol::{Atom, Molecule, Point};

use crate::training;

type Atoms = Vec<(&'static str, f64, f64, f64)>;
/// A substituent: symbol, bond length, angle to the axis, azimuth.
type Arm = (&'static str, f64, f64, f64);

/// A coordinate to the micro-bohr: the geometries are sampling points, and
/// a record stores its positions.
fn micro(x: f64) -> f64 {
    (x * 1e6).round() / 1e6
}

fn build(atoms: &[(&str, f64, f64, f64)], scale: f64, charge: i32, mult: u32) -> Result<Molecule> {
    let atoms = atoms
        .iter()
        .map(|&(s, x, y, z)| {
            Atom::new(
                s,
                Point::bohr(micro(x * scale), micro(y * scale), micro(z * scale)),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    Molecule::new(atoms, charge, mult)
}

/// [`training::molecules`] with every coordinate to the micro-bohr.
fn first_six(scale: f64) -> Result<Vec<(String, Molecule)>> {
    training::molecules(scale)?
        .into_iter()
        .map(|(name, mol)| {
            let atoms = mol
                .atoms
                .iter()
                .map(|a| Atom {
                    z: a.z,
                    position: Point::bohr(
                        micro(a.position.x),
                        micro(a.position.y),
                        micro(a.position.z),
                    ),
                })
                .collect();
            Ok((name, Molecule::new(atoms, mol.charge, mol.multiplicity)?))
        })
        .collect()
}

fn di(a: &'static str, b: &'static str, r: f64) -> Atoms {
    vec![(a, 0.0, 0.0, 0.0), (b, 0.0, 0.0, r)]
}

/// Atoms on the z axis.
fn lin(atoms: &[(&'static str, f64)]) -> Atoms {
    atoms.iter().map(|&(s, z)| (s, 0.0, 0.0, z)).collect()
}

/// `a` with two `x` at `r` and the angle `x–a–x`.
fn bent(a: &'static str, x: &'static str, r: f64, angle: f64) -> Atoms {
    let half = (angle / 2.0).to_radians();
    vec![
        (a, 0.0, 0.0, 0.0),
        (x, r * half.sin(), 0.0, r * half.cos()),
        (x, -r * half.sin(), 0.0, r * half.cos()),
    ]
}

/// `a` with three `x` at `r` and the angle `x–a–x`, a pyramid about z.
fn pyr(a: &'static str, x: &'static str, r: f64, angle: f64) -> Atoms {
    let sin_alpha = ((2.0 / 3.0) * (1.0 - angle.to_radians().cos())).sqrt();
    let cos_alpha = (1.0 - sin_alpha * sin_alpha).max(0.0).sqrt();
    let mut out = vec![(a, 0.0, 0.0, 0.0)];
    for k in 0..3 {
        let phi = (120.0 * f64::from(k)).to_radians();
        out.push((
            x,
            r * sin_alpha * phi.cos(),
            r * sin_alpha * phi.sin(),
            r * cos_alpha,
        ));
    }
    out
}

/// `a` with three `x` at `r` in a plane.
fn plan(a: &'static str, x: &'static str, r: f64) -> Atoms {
    pyr(a, x, r, 120.0)
}

/// `a` with four `x` at `r`, tetrahedral.
fn tet(a: &'static str, x: &'static str, r: f64) -> Atoms {
    let d = r / 3.0_f64.sqrt();
    let mut out = vec![(a, 0.0, 0.0, 0.0)];
    for (i, j, k) in [
        (1.0, 1.0, 1.0),
        (1.0, -1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
    ] {
        out.push((x, d * i, d * j, d * k));
    }
    out
}

/// The same substituent at several azimuths.
fn fan(x: &'static str, r: f64, angle: f64, azimuths: &[f64]) -> Vec<Arm> {
    azimuths.iter().map(|&phi| (x, r, angle, phi)).collect()
}

/// Three hydrogens of a methyl-like group.
fn h3(r: f64, angle: f64) -> Vec<Arm> {
    fan("H", r, angle, &[0.0, 120.0, 240.0])
}

/// `a` at the origin and `b` at `r` up z; `lower` on `a` and `upper` on
/// `b`, each at its bond length, its angle to the `a–b` bond and its
/// azimuth.
fn two(a: &'static str, b: &'static str, r: f64, lower: &[Arm], upper: &[Arm]) -> Atoms {
    let mut out = vec![(a, 0.0, 0.0, 0.0), (b, 0.0, 0.0, r)];
    for &(x, d, angle, phi) in lower {
        let (t, p) = (angle.to_radians(), phi.to_radians());
        out.push((x, d * t.sin() * p.cos(), d * t.sin() * p.sin(), d * t.cos()));
    }
    for &(x, d, angle, phi) in upper {
        let (t, p) = (angle.to_radians(), phi.to_radians());
        out.push((
            x,
            d * t.sin() * p.cos(),
            d * t.sin() * p.sin(),
            r - d * t.cos(),
        ));
    }
    out
}

fn with(mut atoms: Atoms, more: &[(&'static str, f64, f64, f64)]) -> Atoms {
    atoms.extend_from_slice(more);
    atoms
}

type Entry = (&'static str, i32, u32, Atoms);

fn named(entries: Vec<Entry>, scale: f64) -> Result<Vec<(String, Molecule)>> {
    entries
        .into_iter()
        .map(|(name, charge, mult, atoms)| {
            Ok((
                format!("{name}@{scale}"),
                build(&atoms, scale, charge, mult)?,
            ))
        })
        .collect()
}

/// The neutral closed-shell training molecules beyond the six of
/// [`training::molecules`].
#[allow(
    clippy::too_many_lines,
    reason = "a table of molecules, one line of geometry each"
)]
fn neutral() -> Vec<Entry> {
    let n = |name, atoms| (name, 0, 1, atoms);
    let ch3 = || h3(2.06, 110.0);
    let mut ethane = vec![("C", 0.0, 0.0, -1.445), ("C", 0.0, 0.0, 1.445)];
    for (phase, sign) in [(0.0_f64, 1.0), (60.0, -1.0)] {
        let (rho, z) = (
            2.06 * 68.8_f64.to_radians().sin(),
            -2.06 * 68.8_f64.to_radians().cos(),
        );
        for k in 0..3 {
            let phi = (phase + 120.0 * f64::from(k)).to_radians();
            ethane.push(("H", rho * phi.cos(), rho * phi.sin(), sign * (z - 1.445)));
        }
    }
    vec![
        // More than one heavy atom, first row (the version-2 set).
        n("N2", di("N", "N", 2.07)),
        n("CO", di("C", "O", 2.13)),
        n(
            "C2H2",
            lin(&[("C", -1.135), ("C", 1.135), ("H", -3.135), ("H", 3.135)]),
        ),
        n("HCN", lin(&[("C", 0.0), ("N", 2.18), ("H", -2.01)])),
        n(
            "H2CO",
            vec![
                ("C", 0.0, 0.0, 0.0),
                ("O", 0.0, 0.0, 2.27),
                ("H", 1.768, 0.0, -1.096),
                ("H", -1.768, 0.0, -1.096),
            ],
        ),
        n(
            "C2H4",
            vec![
                ("C", 0.0, 0.0, -1.265),
                ("C", 0.0, 0.0, 1.265),
                ("H", 1.751, 0.0, -2.330),
                ("H", -1.751, 0.0, -2.330),
                ("H", 1.751, 0.0, 2.330),
                ("H", -1.751, 0.0, 2.330),
            ],
        ),
        n("C2H6", ethane),
        // Hydrides.
        n("BeH2", lin(&[("Be", 0.0), ("H", 2.51), ("H", -2.51)])),
        n("BH3", plan("B", "H", 2.25)),
        n("NaH", di("Na", "H", 3.57)),
        n("MgH2", lin(&[("Mg", 0.0), ("H", 3.23), ("H", -3.23)])),
        n("AlH3", plan("Al", "H", 2.98)),
        n("SiH4", tet("Si", "H", 2.80)),
        n("PH3", pyr("P", "H", 2.68, 93.3)),
        n("H2S", bent("S", "H", 2.53, 92.1)),
        n("HCl", di("Cl", "H", 2.41)),
        // Lithium, sodium, beryllium, magnesium, aluminium.
        n("LiF", di("Li", "F", 2.96)),
        n("LiCl", di("Li", "Cl", 3.82)),
        n("NaF", di("Na", "F", 3.64)),
        n("NaCl", di("Na", "Cl", 4.46)),
        n("Li2", di("Li", "Li", 5.05)),
        n("LiOH", lin(&[("Li", -3.00), ("O", 0.0), ("H", 1.80)])),
        n("NaOH", lin(&[("Na", -3.68), ("O", 0.0), ("H", 1.80)])),
        n("BeF2", lin(&[("Be", 0.0), ("F", 2.60), ("F", -2.60)])),
        n("MgF2", lin(&[("Mg", 0.0), ("F", 3.34), ("F", -3.34)])),
        n("BeCl2", lin(&[("Be", 0.0), ("Cl", 3.40), ("Cl", -3.40)])),
        n("MgCl2", lin(&[("Mg", 0.0), ("Cl", 4.12), ("Cl", -4.12)])),
        n("AlF", di("Al", "F", 3.13)),
        n("AlCl", di("Al", "Cl", 4.03)),
        n(
            "LiNH2",
            two("N", "Li", 3.30, &fan("H", 1.92, 127.5, &[0.0, 180.0]), &[]),
        ),
        n("LiCH3", two("C", "Li", 3.78, &h3(2.07, 112.0), &[])),
        n("AlOH", lin(&[("Al", -3.19), ("O", 0.0), ("H", 1.80)])),
        // Boron.
        n("BF", di("B", "F", 2.39)),
        n("HBO", lin(&[("H", -2.20), ("B", 0.0), ("O", 2.27)])),
        n(
            "H2BNH2",
            two(
                "B",
                "N",
                2.63,
                &fan("H", 2.25, 119.0, &[0.0, 180.0]),
                &fan("H", 1.90, 123.0, &[0.0, 180.0]),
            ),
        ),
        n(
            "BH2Cl",
            two("B", "Cl", 3.28, &fan("H", 2.24, 120.0, &[0.0, 180.0]), &[]),
        ),
        n(
            "CH3BH2",
            two(
                "C",
                "B",
                2.95,
                &h3(2.07, 111.0),
                &fan("H", 2.25, 120.0, &[90.0, 270.0]),
            ),
        ),
        // Carbon with a second heavy atom.
        n("CH3F", two("C", "F", 2.61, &h3(2.06, 109.0), &[])),
        n("CH3Cl", two("C", "Cl", 3.37, &h3(2.06, 108.5), &[])),
        n(
            "CH3OH",
            two("C", "O", 2.70, &ch3(), &[("H", 1.81, 108.5, 180.0)]),
        ),
        n(
            "CH3NH2",
            two(
                "C",
                "N",
                2.78,
                &h3(2.07, 110.0),
                &fan("H", 1.91, 110.3, &[60.0, 180.0]),
            ),
        ),
        n("CO2", lin(&[("C", 0.0), ("O", 2.20), ("O", -2.20)])),
        n("CS", di("C", "S", 2.90)),
        n(
            "H2CS",
            two("C", "S", 3.04, &fan("H", 2.06, 121.9, &[0.0, 180.0]), &[]),
        ),
        n("CS2", lin(&[("C", 0.0), ("S", 2.93), ("S", -2.93)])),
        n("OCS", lin(&[("O", -2.19), ("C", 0.0), ("S", 2.95)])),
        n(
            "CH3SH",
            two("C", "S", 3.43, &ch3(), &[("H", 2.53, 96.5, 180.0)]),
        ),
        n(
            "CH3SiH3",
            two(
                "C",
                "Si",
                3.53,
                &h3(2.07, 110.9),
                &fan("H", 2.80, 110.5, &[60.0, 180.0, 300.0]),
            ),
        ),
        n(
            "CH3PH2",
            two(
                "C",
                "P",
                3.52,
                &h3(2.07, 110.0),
                &fan("H", 2.68, 97.5, &[73.0, 167.0]),
            ),
        ),
        // Nitrogen.
        n(
            "N2H4",
            two(
                "N",
                "N",
                2.74,
                &fan("H", 1.92, 108.0, &[30.0, 150.0]),
                &fan("H", 1.92, 108.0, &[120.0, 240.0]),
            ),
        ),
        n(
            "NH2OH",
            two(
                "N",
                "O",
                2.74,
                &fan("H", 1.92, 104.0, &[124.0, 236.0]),
                &[("H", 1.82, 102.0, 0.0)],
            ),
        ),
        n("NF3", pyr("N", "F", 2.59, 102.4)),
        n(
            "NH2Cl",
            two("N", "Cl", 3.31, &fan("H", 1.92, 103.0, &[-54.0, 54.0]), &[]),
        ),
        n("HNO", two("N", "O", 2.29, &[("H", 2.00, 108.6, 0.0)], &[])),
        n("N2O", lin(&[("N", -2.13), ("N", 0.0), ("O", 2.24)])),
        n("PN", di("P", "N", 2.82)),
        // Oxygen.
        n(
            "H2O2",
            two(
                "O",
                "O",
                2.75,
                &[("H", 1.80, 99.4, 0.0)],
                &[("H", 1.80, 99.4, 111.0)],
            ),
        ),
        n("HOF", two("O", "F", 2.72, &[("H", 1.82, 97.2, 0.0)], &[])),
        n("OF2", bent("O", "F", 2.65, 103.1)),
        n(
            "HOCl",
            two("O", "Cl", 3.20, &[("H", 1.82, 102.5, 0.0)], &[]),
        ),
        n("SiO", di("Si", "O", 2.85)),
        n("SO2", bent("S", "O", 2.70, 119.5)),
        n(
            "H3SiOH",
            two(
                "Si",
                "O",
                3.11,
                &h3(2.79, 109.0),
                &[("H", 1.81, 119.0, 180.0)],
            ),
        ),
        n("HPO", two("P", "O", 2.80, &[("H", 2.75, 104.7, 0.0)], &[])),
        // Fluorine and chlorine.
        n("F2", di("F", "F", 2.67)),
        n("ClF", di("Cl", "F", 3.08)),
        n("SiH3F", two("Si", "F", 3.01, &h3(2.78, 108.5), &[])),
        n(
            "PH2F",
            two("P", "F", 3.00, &fan("H", 2.68, 98.0, &[-47.0, 47.0]), &[]),
        ),
        n("SF2", bent("S", "F", 3.00, 98.2)),
        n("Cl2", di("Cl", "Cl", 3.76)),
        n("SiH3Cl", two("Si", "Cl", 3.87, &h3(2.79, 108.7), &[])),
        n(
            "PH2Cl",
            two("P", "Cl", 3.90, &fan("H", 2.68, 97.0, &[-47.0, 47.0]), &[]),
        ),
        n("HSCl", two("S", "Cl", 3.88, &[("H", 2.53, 96.0, 0.0)], &[])),
        // Two second-row atoms.
        n(
            "Si2H6",
            two(
                "Si",
                "Si",
                4.42,
                &h3(2.80, 110.3),
                &fan("H", 2.80, 110.3, &[60.0, 180.0, 300.0]),
            ),
        ),
        n("P2", di("P", "P", 3.58)),
        n(
            "H2S2",
            two(
                "S",
                "S",
                3.89,
                &[("H", 2.54, 98.0, 0.0)],
                &[("H", 2.54, 98.0, 90.0)],
            ),
        ),
    ]
}

/// The closed-shell ions trained on.
fn ions() -> Vec<Entry> {
    let c = |name, atoms| (name, 1, 1, atoms);
    let a = |name, atoms| (name, -1, 1, atoms);
    vec![
        c("H3O+", pyr("O", "H", 1.85, 111.3)),
        c("NH4+", tet("N", "H", 1.93)),
        c("NO+", di("N", "O", 2.03)),
        c("HCO+", lin(&[("H", -2.07), ("C", 0.0), ("O", 2.09)])),
        c("CH3+", plan("C", "H", 2.06)),
        c(
            "H3+",
            vec![
                ("H", 0.953, 0.0, 0.0),
                ("H", -0.4765, 0.8253, 0.0),
                ("H", -0.4765, -0.8253, 0.0),
            ],
        ),
        c("N2H+", lin(&[("H", -1.95), ("N", 0.0), ("N", 2.07)])),
        c("H2F+", bent("F", "H", 1.81, 113.0)),
        c("PH4+", tet("P", "H", 2.63)),
        c("H3S+", pyr("S", "H", 2.55, 94.2)),
        c(
            "LiOH2+",
            with(bent("O", "H", 1.81, 104.5), &[("Li", 0.0, 0.0, -3.50)]),
        ),
        c(
            "NaOH2+",
            with(bent("O", "H", 1.81, 104.5), &[("Na", 0.0, 0.0, -4.20)]),
        ),
        c("SiH3+", plan("Si", "H", 2.76)),
        a("OH-", di("O", "H", 1.83)),
        a("CN-", di("C", "N", 2.22)),
        a("NH2-", bent("N", "H", 1.94, 102.0)),
        a("SH-", di("S", "H", 2.54)),
        a("FHF-", lin(&[("F", -2.16), ("H", 0.0), ("F", 2.16)])),
        a("BH4-", tet("B", "H", 2.34)),
        a("AlH4-", tet("Al", "H", 3.06)),
        a("CCH-", lin(&[("H", -2.02), ("C", 0.0), ("C", 2.36)])),
        a("N3-", lin(&[("N", -2.24), ("N", 0.0), ("N", 2.24)])),
        a("OCN-", lin(&[("O", -2.33), ("C", 0.0), ("N", 2.25)])),
        a("PH2-", bent("P", "H", 2.70, 92.0)),
        a("SiH3-", pyr("Si", "H", 2.90, 95.0)),
        a("NO2-", bent("N", "O", 2.38, 115.0)),
        a("ClO-", di("Cl", "O", 3.20)),
    ]
}

/// The neutral radicals (doublets) and triplets trained on.
fn open() -> Vec<Entry> {
    let d = |name, atoms| (name, 0, 2, atoms);
    let t = |name, atoms| (name, 0, 3, atoms);
    vec![
        d("OH[2]", di("O", "H", 1.83)),
        d("CH3[2]", plan("C", "H", 2.04)),
        d("NH2[2]", bent("N", "H", 1.93, 103.0)),
        d("CH[2]", di("C", "H", 2.12)),
        d("BH2[2]", bent("B", "H", 2.24, 131.0)),
        d("SH[2]", di("S", "H", 2.53)),
        d("SiH3[2]", pyr("Si", "H", 2.80, 111.0)),
        d("PH2[2]", bent("P", "H", 2.68, 92.0)),
        d(
            "HCO[2]",
            two("C", "O", 2.22, &[("H", 2.12, 125.0, 0.0)], &[]),
        ),
        d(
            "HO2[2]",
            two("O", "O", 2.51, &[("H", 1.83, 104.0, 0.0)], &[]),
        ),
        d("NO[2]", di("N", "O", 2.17)),
        d("CN[2]", di("C", "N", 2.21)),
        d("NO2[2]", bent("N", "O", 2.26, 134.0)),
        d("ClO[2]", di("Cl", "O", 2.97)),
        d("BO[2]", di("B", "O", 2.28)),
        d("CF[2]", di("C", "F", 2.40)),
        d("BeH[2]", di("Be", "H", 2.54)),
        d("MgH[2]", di("Mg", "H", 3.27)),
        d("AlH2[2]", bent("Al", "H", 2.99, 118.0)),
        d("NF2[2]", bent("N", "F", 2.55, 103.0)),
        t("CH2[3]", bent("C", "H", 2.03, 134.0)),
        t("NH[3]", di("N", "H", 1.96)),
        t("O2[3]", di("O", "O", 2.28)),
        t("SO[3]", di("S", "O", 2.80)),
        t("S2[3]", di("S", "S", 3.57)),
        t("PH[3]", di("P", "H", 2.69)),
        t("SiH2[3]", bent("Si", "H", 2.79, 118.0)),
        t("NF[3]", di("N", "F", 2.49)),
    ]
}

/// The training molecules of every class at `scale` times their
/// approximate equilibrium geometries, to the micro-bohr: the six of
/// [`training::molecules`], 76 further neutral closed-shell molecules of
/// H–Cl (hydrides, and molecules of two heavy atoms so that bonded element
/// pairs are seen), 27 closed-shell ions and 28 radicals and triplets.
///
/// # Errors
/// Only if an element symbol or a molecule is refused, which these are not.
pub fn molecules(scale: f64) -> Result<Vec<(String, Molecule)>> {
    let mut out = first_six(scale)?;
    out.extend(named(neutral(), scale)?);
    out.extend(named(ions(), scale)?);
    out.extend(named(open(), scale)?);
    Ok(out)
}

/// The held-out molecules, none of them in training, every bonded element
/// pair of them in training: 16 neutral closed-shell molecules, 8
/// closed-shell ions and 7 radicals and triplets.
///
/// # Errors
/// Only if an element symbol or a molecule is refused, which these are not.
#[allow(
    clippy::too_many_lines,
    reason = "a table of molecules, one line of geometry each"
)]
pub fn held_out_molecules(scale: f64) -> Result<Vec<(String, Molecule)>> {
    let n = |name, atoms| (name, 0, 1, atoms);
    let methyl = |phase: f64| -> Vec<(&'static str, f64, f64, f64)> {
        let (rho, z) = (
            2.06 * 69.4_f64.to_radians().sin(),
            -2.06 * 69.4_f64.to_radians().cos(),
        );
        (0..3)
            .map(|k| {
                let phi = (phase + 120.0 * f64::from(k)).to_radians();
                ("H", rho * phi.cos(), rho * phi.sin(), z)
            })
            .collect()
    };
    let propyne = with(
        lin(&[("C", 0.0), ("C", 2.76), ("C", 5.03), ("H", 7.03)]),
        &methyl(0.0),
    );
    let acetonitrile = with(lin(&[("C", 0.0), ("C", 2.76), ("N", 4.95)]), &methyl(0.0));
    let acetaldehyde = with(
        vec![
            ("C", 0.0, 0.0, 0.0),
            ("C", 0.0, 0.0, 2.85),
            ("O", 1.890, 0.0, 4.125),
            ("H", -1.894, 0.0, 3.733),
        ],
        &methyl(60.0),
    );
    let entries = vec![
        n("CH3CCH", propyne),
        n("CH3CN", acetonitrile),
        n("CH3CHO", acetaldehyde),
        n(
            "CH2F2",
            two(
                "C",
                "F",
                2.57,
                &[
                    ("F", 2.57, 108.3, 0.0),
                    ("H", 2.06, 108.6, 120.0),
                    ("H", 2.06, 108.6, 240.0),
                ],
                &[],
            ),
        ),
        n(
            "CH2Cl2",
            two(
                "C",
                "Cl",
                3.34,
                &[
                    ("Cl", 3.34, 111.8, 0.0),
                    ("H", 2.05, 108.0, 120.0),
                    ("H", 2.05, 108.0, 240.0),
                ],
                &[],
            ),
        ),
        n("FCN", lin(&[("F", -2.39), ("C", 0.0), ("N", 2.19)])),
        n("ClCN", lin(&[("Cl", -3.08), ("C", 0.0), ("N", 2.19)])),
        n(
            "SiH2F2",
            two(
                "Si",
                "F",
                2.98,
                &[
                    ("F", 2.98, 107.9, 0.0),
                    ("H", 2.78, 109.0, 120.0),
                    ("H", 2.78, 109.0, 240.0),
                ],
                &[],
            ),
        ),
        n(
            "NH2F",
            two("N", "F", 2.71, &fan("H", 1.93, 101.0, &[-53.0, 53.0]), &[]),
        ),
        n("SCl2", bent("S", "Cl", 3.80, 102.7)),
        n(
            "PH2OH",
            two(
                "P",
                "O",
                3.13,
                &fan("H", 2.68, 98.0, &[-47.0, 47.0]),
                &[("H", 1.81, 112.0, 180.0)],
            ),
        ),
        n(
            "AlH2F",
            two("Al", "F", 3.12, &fan("H", 2.97, 121.5, &[0.0, 180.0]), &[]),
        ),
        n("HMgCl", lin(&[("H", -3.20), ("Mg", 0.0), ("Cl", 4.10)])),
        n("HBeF", lin(&[("H", -2.50), ("Be", 0.0), ("F", 2.60)])),
        n(
            "BH2OH",
            two(
                "B",
                "O",
                2.56,
                &fan("H", 2.25, 120.0, &[0.0, 180.0]),
                &[("H", 1.81, 112.0, 0.0)],
            ),
        ),
        n(
            "ClNO",
            two("N", "O", 2.15, &[("Cl", 3.73, 113.3, 0.0)], &[]),
        ),
        // Closed-shell ions.
        (
            "CH3NH3+",
            1,
            1,
            two(
                "C",
                "N",
                2.86,
                &h3(2.06, 108.5),
                &fan("H", 1.93, 111.0, &[60.0, 180.0, 300.0]),
            ),
        ),
        (
            "CH3OH2+",
            1,
            1,
            two(
                "C",
                "O",
                2.87,
                &h3(2.06, 107.0),
                &fan("H", 1.85, 115.0, &[60.0, 180.0]),
            ),
        ),
        ("LiNH3+", 1, 1, two("N", "Li", 3.75, &h3(1.92, 113.0), &[])),
        ("H2Cl+", 1, 1, bent("Cl", "H", 2.47, 94.2)),
        (
            "HCNH+",
            1,
            1,
            lin(&[("H", -2.03), ("C", 0.0), ("N", 2.15), ("H", 4.07)]),
        ),
        (
            "HCOO-",
            -1,
            1,
            two(
                "C",
                "O",
                2.37,
                &[("O", 2.37, 130.0, 0.0), ("H", 2.13, 115.0, 180.0)],
                &[],
            ),
        ),
        ("CH3O-", -1, 1, two("C", "O", 2.50, &h3(2.12, 115.0), &[])),
        ("CH3S-", -1, 1, two("C", "S", 3.45, &h3(2.07, 111.0), &[])),
        // Radicals and a triplet.
        (
            "C2H5[2]",
            0,
            2,
            two(
                "C",
                "C",
                2.81,
                &h3(2.07, 111.0),
                &fan("H", 2.04, 120.5, &[90.0, 270.0]),
            ),
        ),
        (
            "CH2OH[2]",
            0,
            2,
            two(
                "C",
                "O",
                2.58,
                &fan("H", 2.04, 118.0, &[90.0, 270.0]),
                &[("H", 1.81, 109.0, 0.0)],
            ),
        ),
        (
            "CH3NH[2]",
            0,
            2,
            two(
                "C",
                "N",
                2.74,
                &h3(2.07, 110.0),
                &[("H", 1.93, 107.0, 180.0)],
            ),
        ),
        (
            "H2CN[2]",
            0,
            2,
            two("C", "N", 2.35, &fan("H", 2.07, 121.0, &[0.0, 180.0]), &[]),
        ),
        ("CH3N[3]", 0, 3, two("C", "N", 2.71, &h3(2.07, 110.0), &[])),
        (
            "CH2SH[2]",
            0,
            2,
            two(
                "C",
                "S",
                3.27,
                &fan("H", 2.04, 119.0, &[90.0, 270.0]),
                &[("H", 2.53, 97.0, 0.0)],
            ),
        ),
        (
            "CH2F[2]",
            0,
            2,
            two("C", "F", 2.52, &fan("H", 2.04, 114.0, &[90.0, 270.0]), &[]),
        ),
    ];
    named(entries, scale)
}

/// The molecules the provider should refuse or keep, outside its training:
/// an element it never saw (`Ne2`), an element pair it never saw bonded
/// (`MgO`), water compressed to 0.7 and stretched to twice its bond
/// lengths, a charged radical (`H2O+[2]`), a dication (`CO2+`) and a
/// quartet (`CH[4]`).
pub(super) fn probes() -> Result<Vec<(String, Molecule)>> {
    let mut out = vec![
        ("Ne2".to_owned(), build(&di("Ne", "Ne", 5.8), 1.0, 0, 1)?),
        ("MgO".to_owned(), build(&di("Mg", "O", 3.30), 1.0, 0, 1)?),
    ];
    for (name, mol) in first_six(0.7)?.into_iter().chain(first_six(2.0)?) {
        if name.starts_with("H2O") {
            out.push((name, mol));
        }
    }
    let water = bent("O", "H", 1.81, 104.5);
    out.push(("H2O+[2]".to_owned(), build(&water, 1.0, 1, 2)?));
    out.push(("CO2+".to_owned(), build(&di("C", "O", 2.13), 1.0, 2, 1)?));
    out.push(("CH[4]".to_owned(), build(&di("C", "H", 2.12), 1.0, 0, 4)?));
    Ok(out)
}

//! The vendored DFT-D3 reference tables, parsed once from the binary.
//!
//! Two native text files under `data/dispersion/` are embedded at compile
//! time: `d3-reference.txt` (per-element reference coordination numbers,
//! `⟨r⁴⟩/⟨r²⟩` expectation values and covalent radii, the reference `C₆`
//! table, and the pairwise van der Waals radii the three-body damping uses)
//! and `d3bj-parameters.txt` (the Becke–Johnson damping rows of the curated
//! functionals and of Hartree–Fock). Both were converted mechanically from the LGPL-3.0-or-later
//! simple-dftd3 v1.6.0 and dftd4 v4.3.0 releases; `data/dispersion/README.md`
//! names the repositories, tags, commits and member paths, and
//! `manifest.json` records the BLAKE3 hash of every upstream member and every
//! native file. A test holds the manifest to the files.
//!
//! Two further files, `d3bj-parameters-extended.txt` and
//! `d4bj-parameters-extended.txt`, hold the damping rows beyond the curated
//! six ([`bj_extended_table`], [`d4_bj_extended_table`]): more GGAs,
//! meta-GGAs and hybrids, the D3(BJ)/D4 refits of the VV10 functionals, and
//! double hybrids, whose rows carry their own `s6`. They were extracted from
//! the same two `parameters.toml` files by script, decimals verbatim. The
//! curated rows were also cross-checked by running the upstream libraries;
//! the extended rows were not, and the revDSD/revDOD ones were compared with
//! the tables of the paper that published them.
//!
//! Decimal strings are the upstream literals verbatim, so parsing them here
//! gives the same binary64 values the Fortran compiler gives the `_wp`
//! literals. Units are the upstream ones: `C₆` in Hartree·Bohr⁶, radii in
//! Ångström (converted by the caller), `⟨r⁴⟩/⟨r²⟩` dimensionless as tabulated.
//!
//! The table covers elements 1 to 103, but [`MAX_ELEMENT`] is 94. From
//! americium on the upstream data has features that the method cannot be
//! vouched for under: curium carries a seventh reference coordination number
//! and seventh row of `C₆` values beyond the six references its count
//! declares, and mendelevium has zero `C₆` entries inside its declared
//! references. Elements 95 to 103 are parsed (the file is converted whole)
//! but refused by every consumer.

use qemicore_common::{QError, Result};
use std::sync::OnceLock;

/// The heaviest element the D3 consumers accept (plutonium). See the module
/// documentation for why the table's actinides beyond it are refused.
pub const MAX_ELEMENT: u32 = 94;

/// Most reference systems any element has in the table.
pub const MAX_REFERENCES: usize = 7;

const REFERENCE_TEXT: &str = include_str!("../../../../data/dispersion/d3-reference.txt");
const PARAMETER_TEXT: &str = include_str!("../../../../data/dispersion/d3bj-parameters.txt");

/// Elements in the converted table.
const TABLE_ELEMENTS: usize = 103;

/// One element's per-atom reference data.
#[derive(Debug, Clone, PartialEq)]
pub struct Element {
    /// Reference coordination numbers, one per reference system.
    pub reference_cn: Vec<f64>,
    /// The tabulated `⟨r⁴⟩/⟨r²⟩` value (before the `√(½·x·√Z)` transform).
    pub r4_over_r2: f64,
    /// The Pyykkö–Atsumi (2009) covalent radius in Ångström as tabulated
    /// (metals already reduced by 10 % upstream); the D3 coordination number
    /// uses `4/3` of it.
    pub covalent_radius_angstrom: f64,
}

/// The parsed DFT-D3 reference table.
#[derive(Debug)]
pub struct Reference {
    elements: Vec<Element>,
    /// Per element pair `zi ≥ zj`, `n_i × n_j` values, reference of `zi` outer.
    c6: Vec<Vec<f64>>,
    /// Per element pair `zi ≥ zj`, Ångström.
    vdw: Vec<f64>,
}

fn pair_index(zi: usize, zj: usize) -> usize {
    let (hi, lo) = if zi >= zj { (zi, zj) } else { (zj, zi) };
    hi * (hi - 1) / 2 + (lo - 1)
}

impl Reference {
    /// The element record for atomic number `z` (1-based).
    ///
    /// # Errors
    /// [`QError::Unsupported`] for `z` outside `1..=MAX_ELEMENT`.
    pub fn element(&self, z: u32) -> Result<&Element> {
        supported(z)?;
        Ok(&self.elements[z as usize - 1])
    }

    /// Reference `C₆` (Hartree·Bohr⁶) between reference `a` of element `zi`
    /// and reference `b` of element `zj`.
    ///
    /// # Errors
    /// [`QError::Unsupported`] for an element outside the supported range and
    /// [`QError::InvalidInput`] for a reference index the element lacks.
    pub fn reference_c6(&self, zi: u32, a: usize, zj: u32, b: usize) -> Result<f64> {
        let ni = self.element(zi)?.reference_cn.len();
        let nj = self.element(zj)?.reference_cn.len();
        if a >= ni || b >= nj {
            return Err(QError::InvalidInput {
                field: "dispersion.d3.reference".into(),
                message: format!(
                    "reference ({a}, {b}) outside the ({ni}, {nj}) references of elements ({zi}, {zj})"
                ),
            });
        }
        Ok(self.c6_unchecked(zi as usize, a, zj as usize, b))
    }

    /// Reference coordination numbers of an element already validated by the
    /// caller through [`Self::element`].
    pub(crate) fn elements_cn(&self, z: usize) -> &[f64] {
        &self.elements[z - 1].reference_cn
    }

    /// Reference `C₆` with indices already validated by the caller.
    pub(crate) fn c6_unchecked(&self, zi: usize, a: usize, zj: usize, b: usize) -> f64 {
        let block = &self.c6[pair_index(zi, zj)];
        if zi >= zj {
            block[a * self.elements[zj - 1].reference_cn.len() + b]
        } else {
            block[b * self.elements[zi - 1].reference_cn.len() + a]
        }
    }

    /// Pairwise van der Waals radius in Ångström, as tabulated.
    ///
    /// # Errors
    /// [`QError::Unsupported`] for an element outside the supported range.
    pub fn vdw_radius_angstrom(&self, zi: u32, zj: u32) -> Result<f64> {
        supported(zi)?;
        supported(zj)?;
        Ok(self.vdw[pair_index(zi as usize, zj as usize)])
    }
}

/// Refuse an element outside `1..=MAX_ELEMENT`.
///
/// # Errors
/// [`QError::Unsupported`] naming the element and the reason.
pub fn supported(z: u32) -> Result<()> {
    if z == 0 || z > MAX_ELEMENT {
        return Err(QError::Unsupported {
            what: format!("DFT-D3 for atomic number {z}"),
            hint: Some(format!(
                "the vendored D3 reference covers Z = 1..={MAX_ELEMENT}; the upstream table's \
                 entries from Z = 95 on are inconsistent (extra or zero reference C6 values) and are refused"
            )),
        });
    }
    Ok(())
}

/// One vendored Becke–Johnson damping row.
#[derive(Debug, Clone, PartialEq)]
pub struct BjRow {
    /// Upstream functional key (lower case, as in `parameters.toml`).
    pub key: String,
    /// 1-based line of the row in the upstream `assets/parameters.toml`.
    pub upstream_line: u32,
    /// Becke–Johnson `a1`, dimensionless.
    pub a1: f64,
    /// `C₈` scale `s8`.
    pub s8: f64,
    /// Becke–Johnson `a2`, in Bohr.
    pub a2: f64,
    /// The DOI the upstream file attaches to the row.
    pub doi: String,
}

/// The vendored damping table: the upstream defaults and the curated rows.
#[derive(Debug, Clone, PartialEq)]
pub struct BjTable {
    /// Default `s6` for the `d3.bj` family.
    pub s6: f64,
    /// The upstream library's default `s9` for `d3.bj` (it switches the
    /// three-body term on; this crate does not by default — see
    /// [`super::d3`]).
    pub s9: f64,
    /// Default `alp`; the three-body damping uses `alp + 2`.
    pub alp: f64,
    /// 1-based line of the default row upstream.
    pub default_line: u32,
    /// The curated functionals' rows.
    pub rows: Vec<BjRow>,
}

fn corrupt(file: &str, message: impl Into<String>) -> String {
    format!("{file}: {}", message.into())
}

fn number(file: &str, token: Option<&str>, what: &str) -> std::result::Result<f64, String> {
    let token = token.ok_or_else(|| corrupt(file, format!("missing {what}")))?;
    let value: f64 = token
        .parse()
        .map_err(|_| corrupt(file, format!("{what} `{token}` is not a number")))?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(corrupt(file, format!("{what} `{token}` is not finite")))
    }
}

fn integer(file: &str, token: Option<&str>, what: &str) -> std::result::Result<usize, String> {
    let token = token.ok_or_else(|| corrupt(file, format!("missing {what}")))?;
    token
        .parse()
        .map_err(|_| corrupt(file, format!("{what} `{token}` is not an integer")))
}

fn expect(file: &str, token: Option<&str>, keyword: &str) -> std::result::Result<(), String> {
    match token {
        Some(t) if t == keyword => Ok(()),
        other => Err(corrupt(
            file,
            format!("expected `{keyword}`, found {other:?}"),
        )),
    }
}

#[allow(clippy::too_many_lines)] // One record grammar, read top to bottom.
fn parse_reference(text: &str) -> std::result::Result<Reference, String> {
    const FILE: &str = "data/dispersion/d3-reference.txt";
    let mut lines = text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty());
    if lines.next() != Some("format qemicore.d3-reference/1") {
        return Err(corrupt(FILE, "missing or unknown format line"));
    }
    if lines.next() != Some("elements 103") {
        return Err(corrupt(FILE, "expected `elements 103`"));
    }
    let mut elements = Vec::with_capacity(TABLE_ELEMENTS);
    let mut c6 = Vec::new();
    let mut vdw = Vec::new();
    for line in lines {
        let mut t = line.split_ascii_whitespace();
        match t.next() {
            Some("element") => {
                let z = integer(FILE, t.next(), "element number")?;
                if z != elements.len() + 1 {
                    return Err(corrupt(FILE, format!("element {z} out of order")));
                }
                expect(FILE, t.next(), "refs")?;
                let n = integer(FILE, t.next(), "reference count")?;
                if n == 0 || n > MAX_REFERENCES {
                    return Err(corrupt(FILE, format!("element {z}: {n} references")));
                }
                expect(FILE, t.next(), "cn")?;
                let mut reference_cn = Vec::with_capacity(n);
                for _ in 0..n {
                    reference_cn.push(number(FILE, t.next(), "reference CN")?);
                }
                expect(FILE, t.next(), "r4r2")?;
                let r4_over_r2 = number(FILE, t.next(), "r4r2")?;
                expect(FILE, t.next(), "rcov")?;
                let covalent_radius_angstrom = number(FILE, t.next(), "rcov")?;
                if t.next().is_some() {
                    return Err(corrupt(FILE, format!("element {z}: trailing fields")));
                }
                elements.push(Element {
                    reference_cn,
                    r4_over_r2,
                    covalent_radius_angstrom,
                });
            }
            Some("c6") => {
                let zi = integer(FILE, t.next(), "c6 element")?;
                let zj = integer(FILE, t.next(), "c6 element")?;
                if elements.len() != TABLE_ELEMENTS
                    || zi < zj
                    || zj == 0
                    || zi > TABLE_ELEMENTS
                    || pair_index(zi, zj) != c6.len()
                {
                    return Err(corrupt(FILE, format!("c6 pair ({zi}, {zj}) out of order")));
                }
                let count =
                    elements[zi - 1].reference_cn.len() * elements[zj - 1].reference_cn.len();
                let block = t
                    .map(|v| number(FILE, Some(v), "reference C6"))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                if block.len() != count {
                    return Err(corrupt(
                        FILE,
                        format!(
                            "c6 pair ({zi}, {zj}): {} values, expected {count}",
                            block.len()
                        ),
                    ));
                }
                c6.push(block);
            }
            Some("vdw") => {
                let zi = integer(FILE, t.next(), "vdw element")?;
                if c6.len() != TABLE_ELEMENTS * (TABLE_ELEMENTS + 1) / 2
                    || zi == 0
                    || zi > TABLE_ELEMENTS
                    || vdw.len() != zi * (zi - 1) / 2
                {
                    return Err(corrupt(FILE, format!("vdw row {zi} out of order")));
                }
                let row = t
                    .map(|v| number(FILE, Some(v), "vdW radius"))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                if row.len() != zi {
                    return Err(corrupt(FILE, format!("vdw row {zi}: {} values", row.len())));
                }
                vdw.extend(row);
            }
            other => return Err(corrupt(FILE, format!("unknown record {other:?}"))),
        }
    }
    if vdw.len() != TABLE_ELEMENTS * (TABLE_ELEMENTS + 1) / 2 {
        return Err(corrupt(FILE, "incomplete van der Waals radii"));
    }
    let table = Reference { elements, c6, vdw };
    // The supported range must have strictly positive reference C6 values,
    // radii and r4/r2: the three-body term takes square roots and divides by
    // pair C6, and a zero there would be a silent wrong energy.
    for zi in 1..=MAX_ELEMENT as usize {
        let e = &table.elements[zi - 1];
        if e.r4_over_r2 <= 0.0 || e.covalent_radius_angstrom <= 0.0 {
            return Err(corrupt(
                FILE,
                format!("element {zi}: non-positive radius data"),
            ));
        }
        for zj in 1..=zi {
            if table.c6[pair_index(zi, zj)].iter().any(|&v| v <= 0.0)
                || table.vdw[pair_index(zi, zj)] <= 0.0
            {
                return Err(corrupt(
                    FILE,
                    format!("pair ({zi}, {zj}): non-positive entry"),
                ));
            }
        }
    }
    Ok(table)
}

fn parse_parameters(text: &str) -> std::result::Result<BjTable, String> {
    parse_bj_table(
        text,
        "data/dispersion/d3bj-parameters.txt",
        "format qemicore.d3bj-parameters/1",
    )
}

fn parse_bj_table(
    text: &str,
    file: &'static str,
    format: &str,
) -> std::result::Result<BjTable, String> {
    let mut lines = text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty());
    if lines.next() != Some(format) {
        return Err(corrupt(file, "missing or unknown format line"));
    }
    let default = lines
        .next()
        .ok_or_else(|| corrupt(file, "missing default row"))?;
    let mut t = default.split_ascii_whitespace();
    expect(file, t.next(), "default")?;
    expect(file, t.next(), "line")?;
    let default_line = u32::try_from(integer(file, t.next(), "line")?)
        .map_err(|_| corrupt(file, "line out of range"))?;
    expect(file, t.next(), "s6")?;
    let s6 = number(file, t.next(), "s6")?;
    expect(file, t.next(), "s9")?;
    let s9 = number(file, t.next(), "s9")?;
    expect(file, t.next(), "alp")?;
    let alp = number(file, t.next(), "alp")?;
    let mut rows = Vec::new();
    for line in lines {
        let mut t = line.split_ascii_whitespace();
        expect(file, t.next(), "functional")?;
        let key = t
            .next()
            .ok_or_else(|| corrupt(file, "missing functional key"))?
            .to_owned();
        expect(file, t.next(), "line")?;
        let upstream_line = u32::try_from(integer(file, t.next(), "line")?)
            .map_err(|_| corrupt(file, "line out of range"))?;
        expect(file, t.next(), "a1")?;
        let a1 = number(file, t.next(), "a1")?;
        expect(file, t.next(), "s8")?;
        let s8 = number(file, t.next(), "s8")?;
        expect(file, t.next(), "a2")?;
        let a2 = number(file, t.next(), "a2")?;
        expect(file, t.next(), "doi")?;
        let doi = t
            .next()
            .ok_or_else(|| corrupt(file, "missing doi"))?
            .to_owned();
        rows.push(BjRow {
            key,
            upstream_line,
            a1,
            s8,
            a2,
            doi,
        });
    }
    Ok(BjTable {
        s6,
        s9,
        alp,
        default_line,
        rows,
    })
}

fn internal(message: &str) -> QError {
    QError::Internal {
        location: "qemicore_dft::dispersion::data".into(),
        message: message.into(),
    }
}

/// The embedded D3 reference table, parsed on first use.
///
/// # Errors
/// [`QError::Internal`] if the embedded file does not parse — a build that
/// shipped a damaged table, never a user error.
pub fn reference() -> Result<&'static Reference> {
    static TABLE: OnceLock<std::result::Result<Reference, String>> = OnceLock::new();
    TABLE
        .get_or_init(|| parse_reference(REFERENCE_TEXT))
        .as_ref()
        .map_err(|m| internal(m))
}

/// The embedded Becke–Johnson damping table, parsed on first use.
///
/// # Errors
/// [`QError::Internal`] if the embedded file does not parse.
pub fn bj_table() -> Result<&'static BjTable> {
    static TABLE: OnceLock<std::result::Result<BjTable, String>> = OnceLock::new();
    TABLE
        .get_or_init(|| parse_parameters(PARAMETER_TEXT))
        .as_ref()
        .map_err(|m| internal(m))
}

// ─── DFT-D4 and EEQ-2019 ───────────────────────────────────────────────────

/// The heaviest element the D4 consumer accepts (radon). The vendored D4 and
/// EEQ tables are converted for elements 1 to 86 only.
pub const MAX_ELEMENT_D4: u32 = 86;

/// Frequencies of the D4 dynamic polarizabilities (imaginary axis, a.u.).
pub const D4_FREQUENCIES: usize = 23;

const D4_TEXT: &str = include_str!("../../../../data/dispersion/d4-reference.txt");
const EEQ_TEXT: &str = include_str!("../../../../data/dispersion/eeq2019.txt");
const D4_PARAMETER_TEXT: &str = include_str!("../../../../data/dispersion/d4bj-parameters.txt");

/// One D4 reference system of an element.
#[derive(Debug, Clone, PartialEq)]
pub struct D4Reference {
    /// Reference coordination number used in the Gaussian weights.
    pub covcn: f64,
    /// Coordination number used to count the Gaussians per reference.
    pub cn: f64,
    /// Reference EEQ charge.
    pub q: f64,
    /// Charge of the hydrogen-like secondary system.
    pub h: f64,
    /// Number of secondary systems subtracted.
    pub hcount: f64,
    /// Scale on the reference polarizability.
    pub ascale: f64,
    /// Secondary system index (an atomic number; 0 means none).
    pub sys: usize,
    /// Dynamic polarizability at the 23 frequencies.
    pub alpha: [f64; D4_FREQUENCIES],
}

/// One element's D4 data.
#[derive(Debug, Clone, PartialEq)]
pub struct D4Element {
    /// Its reference systems.
    pub references: Vec<D4Reference>,
    /// Effective nuclear charge.
    pub zeff: f64,
    /// Chemical hardness.
    pub hardness: f64,
    /// Pauling electronegativity as tabulated by dftd4.
    pub en: f64,
    /// `⟨r⁴⟩/⟨r²⟩` as tabulated.
    pub r4_over_r2: f64,
    /// Pyykkö–Atsumi covalent radius, Ångström.
    pub covalent_radius_angstrom: f64,
}

/// One EEQ-2019 parameter row.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EeqElement {
    /// Electronegativity `χ`.
    pub chi: f64,
    /// Hardness `η`.
    pub eta: f64,
    /// CN scale of the electronegativity.
    pub kcnchi: f64,
    /// Charge width, Bohr.
    pub rad: f64,
}

/// The parsed D4 and EEQ tables.
#[derive(Debug)]
pub struct D4Tables {
    elements: Vec<D4Element>,
    secondary: Vec<Option<(f64, [f64; D4_FREQUENCIES])>>,
    eeq: Vec<EeqElement>,
}

/// Refuse an element outside `1..=MAX_ELEMENT_D4`.
///
/// # Errors
/// [`QError::Unsupported`] naming the element.
pub fn supported_d4(z: u32) -> Result<()> {
    if z == 0 || z > MAX_ELEMENT_D4 {
        return Err(QError::Unsupported {
            what: format!("DFT-D4 for atomic number {z}"),
            hint: Some(format!(
                "the vendored D4 and EEQ tables cover Z = 1..={MAX_ELEMENT_D4}"
            )),
        });
    }
    Ok(())
}

impl D4Tables {
    /// The D4 record of an element.
    ///
    /// # Errors
    /// [`QError::Unsupported`] outside `1..=MAX_ELEMENT_D4`.
    pub fn element(&self, z: u32) -> Result<&D4Element> {
        supported_d4(z)?;
        Ok(&self.elements[z as usize - 1])
    }

    /// The EEQ-2019 parameters of an element.
    ///
    /// # Errors
    /// [`QError::Unsupported`] outside `1..=MAX_ELEMENT_D4`.
    pub fn eeq(&self, z: u32) -> Result<EeqElement> {
        supported_d4(z)?;
        Ok(self.eeq[z as usize - 1])
    }

    /// Scale and polarizability of secondary system `k`, if it has data.
    pub fn secondary(&self, k: usize) -> Option<&(f64, [f64; D4_FREQUENCIES])> {
        self.secondary.get(k).and_then(Option::as_ref)
    }
}

fn numbers<const N: usize>(
    file: &str,
    t: &mut std::str::SplitAsciiWhitespace<'_>,
    what: &str,
) -> std::result::Result<[f64; N], String> {
    let mut out = [0.0; N];
    for v in &mut out {
        *v = number(file, t.next(), what)?;
    }
    Ok(out)
}

fn keyed(
    file: &str,
    t: &mut std::str::SplitAsciiWhitespace<'_>,
    key: &str,
) -> std::result::Result<f64, String> {
    expect(file, t.next(), key)?;
    number(file, t.next(), key)
}

#[allow(clippy::too_many_lines)] // One record grammar per file, read top to bottom.
fn parse_d4(d4: &str, eeq: &str) -> std::result::Result<D4Tables, String> {
    const FILE: &str = "data/dispersion/d4-reference.txt";
    const EFILE: &str = "data/dispersion/eeq2019.txt";
    let mut lines = d4
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty());
    if lines.next() != Some("format qemicore.d4-reference/1") {
        return Err(corrupt(FILE, "missing or unknown format line"));
    }
    if lines.next() != Some("elements 86") {
        return Err(corrupt(FILE, "expected `elements 86`"));
    }
    let mut elements: Vec<D4Element> = Vec::new();
    let mut declared: Vec<usize> = Vec::new();
    let mut secondary: Vec<Option<(f64, [f64; D4_FREQUENCIES])>> = vec![None; 119];
    for line in lines {
        let mut t = line.split_ascii_whitespace();
        match t.next() {
            Some("secondary") => {
                let k = integer(FILE, t.next(), "secondary index")?;
                if k == 0 || k > 118 || secondary[k].is_some() {
                    return Err(corrupt(FILE, format!("secondary {k} invalid or repeated")));
                }
                let sscale = keyed(FILE, &mut t, "sscale")?;
                expect(FILE, t.next(), "aiw")?;
                let aiw = numbers::<D4_FREQUENCIES>(FILE, &mut t, "secondary aiw")?;
                if t.next().is_some() {
                    return Err(corrupt(FILE, format!("secondary {k}: trailing fields")));
                }
                secondary[k] = Some((sscale, aiw));
            }
            Some("element") => {
                let z = integer(FILE, t.next(), "element number")?;
                if z != elements.len() + 1
                    || declared.len() != elements.len()
                    || elements
                        .last()
                        .is_some_and(|e| e.references.len() != *declared.last().unwrap_or(&0))
                {
                    return Err(corrupt(FILE, format!("element {z} out of order")));
                }
                expect(FILE, t.next(), "refs")?;
                let n = integer(FILE, t.next(), "reference count")?;
                if n == 0 || n > MAX_REFERENCES {
                    return Err(corrupt(FILE, format!("element {z}: {n} references")));
                }
                let zeff = keyed(FILE, &mut t, "zeff")?;
                let hardness = keyed(FILE, &mut t, "hardness")?;
                let en = keyed(FILE, &mut t, "en")?;
                let r4_over_r2 = keyed(FILE, &mut t, "r4r2")?;
                let covalent_radius_angstrom = keyed(FILE, &mut t, "rcov")?;
                if t.next().is_some() {
                    return Err(corrupt(FILE, format!("element {z}: trailing fields")));
                }
                declared.push(n);
                elements.push(D4Element {
                    references: Vec::with_capacity(n),
                    zeff,
                    hardness,
                    en,
                    r4_over_r2,
                    covalent_radius_angstrom,
                });
            }
            Some("reference") => {
                let z = integer(FILE, t.next(), "reference element")?;
                let a = integer(FILE, t.next(), "reference index")?;
                let count = elements.len();
                let Some(element) = elements.last_mut() else {
                    return Err(corrupt(FILE, "reference before any element"));
                };
                if z != count || a != element.references.len() + 1 || a > declared[z - 1] {
                    return Err(corrupt(FILE, format!("reference ({z}, {a}) out of order")));
                }
                let covcn = keyed(FILE, &mut t, "covcn")?;
                let cn = keyed(FILE, &mut t, "cn")?;
                let q = keyed(FILE, &mut t, "q")?;
                let h = keyed(FILE, &mut t, "h")?;
                let hcount = keyed(FILE, &mut t, "hcount")?;
                let ascale = keyed(FILE, &mut t, "ascale")?;
                expect(FILE, t.next(), "sys")?;
                let sys = integer(FILE, t.next(), "sys")?;
                expect(FILE, t.next(), "aiw")?;
                let alpha = numbers::<D4_FREQUENCIES>(FILE, &mut t, "reference aiw")?;
                if t.next().is_some() {
                    return Err(corrupt(
                        FILE,
                        format!("reference ({z}, {a}): trailing fields"),
                    ));
                }
                element.references.push(D4Reference {
                    covcn,
                    cn,
                    q,
                    h,
                    hcount,
                    ascale,
                    sys,
                    alpha,
                });
            }
            other => return Err(corrupt(FILE, format!("unknown record {other:?}"))),
        }
    }
    if elements.len() != MAX_ELEMENT_D4 as usize
        || elements
            .iter()
            .zip(&declared)
            .any(|(e, &n)| e.references.len() != n)
    {
        return Err(corrupt(FILE, "incomplete element or reference records"));
    }
    for (z, e) in elements.iter().enumerate() {
        for r in &e.references {
            if r.sys != 0 && (r.sys > MAX_ELEMENT_D4 as usize || secondary[r.sys].is_none()) {
                return Err(corrupt(
                    FILE,
                    format!("element {}: secondary system {} has no data", z + 1, r.sys),
                ));
            }
        }
        if e.r4_over_r2 <= 0.0 || e.covalent_radius_angstrom <= 0.0 || e.zeff <= 0.0 {
            return Err(corrupt(
                FILE,
                format!("element {}: non-positive data", z + 1),
            ));
        }
    }
    let mut lines = eeq
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty());
    if lines.next() != Some("format qemicore.eeq2019/1") || lines.next() != Some("elements 86") {
        return Err(corrupt(EFILE, "missing or unknown header"));
    }
    let mut rows = Vec::with_capacity(MAX_ELEMENT_D4 as usize);
    for line in lines {
        let mut t = line.split_ascii_whitespace();
        expect(EFILE, t.next(), "eeq")?;
        let z = integer(EFILE, t.next(), "element")?;
        if z != rows.len() + 1 {
            return Err(corrupt(EFILE, format!("element {z} out of order")));
        }
        let row = EeqElement {
            chi: keyed(EFILE, &mut t, "chi")?,
            eta: keyed(EFILE, &mut t, "eta")?,
            kcnchi: keyed(EFILE, &mut t, "kcnchi")?,
            rad: keyed(EFILE, &mut t, "rad")?,
        };
        if row.rad <= 0.0 || t.next().is_some() {
            return Err(corrupt(EFILE, format!("element {z}: bad row")));
        }
        rows.push(row);
    }
    if rows.len() != MAX_ELEMENT_D4 as usize {
        return Err(corrupt(EFILE, "incomplete"));
    }
    Ok(D4Tables {
        elements,
        secondary,
        eeq: rows,
    })
}

/// The embedded D4 and EEQ tables, parsed on first use.
///
/// # Errors
/// [`QError::Internal`] if an embedded file does not parse.
pub fn d4_tables() -> Result<&'static D4Tables> {
    static TABLE: OnceLock<std::result::Result<D4Tables, String>> = OnceLock::new();
    TABLE
        .get_or_init(|| parse_d4(D4_TEXT, EEQ_TEXT))
        .as_ref()
        .map_err(|m| internal(m))
}

/// The embedded D4 damping table (the `d4.bj-eeq-atm` rows), parsed on
/// first use.
///
/// # Errors
/// [`QError::Internal`] if the embedded file does not parse.
pub fn d4_bj_table() -> Result<&'static BjTable> {
    static TABLE: OnceLock<std::result::Result<BjTable, String>> = OnceLock::new();
    TABLE
        .get_or_init(|| {
            parse_bj_table(
                D4_PARAMETER_TEXT,
                "data/dispersion/d4bj-parameters.txt",
                "format qemicore.d4bj-parameters/1",
            )
        })
        .as_ref()
        .map_err(|m| internal(m))
}

// ─── Extended damping rows ─────────────────────────────────────────────────

const EXTENDED_D3_TEXT: &str =
    include_str!("../../../../data/dispersion/d3bj-parameters-extended.txt");
const EXTENDED_D4_TEXT: &str =
    include_str!("../../../../data/dispersion/d4bj-parameters-extended.txt");

/// One vendored damping row of the extended set.
///
/// Unlike a curated [`BjRow`] it may carry its own `s6`: the double-hybrid
/// rows scale the `C₆` term because part of the long-range correlation is
/// already in their perturbative term.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtendedRow {
    /// Upstream functional key (lower case, as in `parameters.toml`).
    pub key: String,
    /// 1-based line of the row in the upstream `assets/parameters.toml`.
    pub upstream_line: u32,
    /// The row's own `C₆` scale; `None` when upstream gives none and the
    /// table default applies.
    pub s6: Option<f64>,
    /// Becke–Johnson `a1`, dimensionless.
    pub a1: f64,
    /// `C₈` scale `s8`.
    pub s8: f64,
    /// Becke–Johnson `a2`, in Bohr.
    pub a2: f64,
    /// The DOI the upstream file attaches to the row; `None` when it
    /// attaches none.
    pub doi: Option<String>,
}

/// An extended damping table: the upstream defaults and the rows beyond the
/// curated six of [`BjTable`].
#[derive(Debug, Clone, PartialEq)]
pub struct ExtendedTable {
    /// Default `s6` of the damping family.
    pub s6: f64,
    /// The upstream default `s9` of the damping family.
    pub s9: f64,
    /// Default `alp`.
    pub alp: f64,
    /// 1-based line of the default row upstream.
    pub default_line: u32,
    /// The rows, in file order.
    pub rows: Vec<ExtendedRow>,
}

impl ExtendedTable {
    /// The row of an upstream key.
    #[must_use]
    pub fn row(&self, key: &str) -> Option<&ExtendedRow> {
        self.rows.iter().find(|r| r.key == key)
    }
}

fn parse_extended(
    text: &str,
    file: &'static str,
    format: &str,
) -> std::result::Result<ExtendedTable, String> {
    let mut lines = text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty());
    if lines.next() != Some(format) {
        return Err(corrupt(file, "missing or unknown format line"));
    }
    let default = lines
        .next()
        .ok_or_else(|| corrupt(file, "missing default row"))?;
    let mut t = default.split_ascii_whitespace();
    expect(file, t.next(), "default")?;
    expect(file, t.next(), "line")?;
    let default_line = u32::try_from(integer(file, t.next(), "line")?)
        .map_err(|_| corrupt(file, "line out of range"))?;
    expect(file, t.next(), "s6")?;
    let s6 = number(file, t.next(), "s6")?;
    expect(file, t.next(), "s9")?;
    let s9 = number(file, t.next(), "s9")?;
    expect(file, t.next(), "alp")?;
    let alp = number(file, t.next(), "alp")?;
    let mut rows: Vec<ExtendedRow> = Vec::new();
    for line in lines {
        let mut t = line.split_ascii_whitespace();
        expect(file, t.next(), "functional")?;
        let key = t
            .next()
            .ok_or_else(|| corrupt(file, "missing functional key"))?
            .to_owned();
        if rows.iter().any(|r| r.key == key) {
            return Err(corrupt(file, format!("functional `{key}` listed twice")));
        }
        expect(file, t.next(), "line")?;
        let upstream_line = u32::try_from(integer(file, t.next(), "line")?)
            .map_err(|_| corrupt(file, "line out of range"))?;
        expect(file, t.next(), "s6")?;
        let own_s6 = match t.next() {
            Some("default") => None,
            token => Some(number(file, token, "s6")?),
        };
        expect(file, t.next(), "a1")?;
        let a1 = number(file, t.next(), "a1")?;
        expect(file, t.next(), "s8")?;
        let s8 = number(file, t.next(), "s8")?;
        expect(file, t.next(), "a2")?;
        let a2 = number(file, t.next(), "a2")?;
        expect(file, t.next(), "doi")?;
        let doi = match t.next() {
            None => return Err(corrupt(file, "missing doi")),
            Some("none") => None,
            Some(doi) => Some(doi.to_owned()),
        };
        if t.next().is_some() {
            return Err(corrupt(file, format!("trailing text after `{key}`")));
        }
        rows.push(ExtendedRow {
            key,
            upstream_line,
            s6: own_s6,
            a1,
            s8,
            a2,
            doi,
        });
    }
    Ok(ExtendedTable {
        s6,
        s9,
        alp,
        default_line,
        rows,
    })
}

/// The embedded extended D3(BJ) damping table (the `d3.bj` rows beyond the
/// curated six), parsed on first use.
///
/// # Errors
/// [`QError::Internal`] if the embedded file does not parse.
pub fn bj_extended_table() -> Result<&'static ExtendedTable> {
    static TABLE: OnceLock<std::result::Result<ExtendedTable, String>> = OnceLock::new();
    TABLE
        .get_or_init(|| {
            parse_extended(
                EXTENDED_D3_TEXT,
                "data/dispersion/d3bj-parameters-extended.txt",
                "format qemicore.d3bj-parameters-extended/1",
            )
        })
        .as_ref()
        .map_err(|m| internal(m))
}

/// The embedded extended D4 damping table (the `d4.bj-eeq-atm` rows beyond
/// the curated six), parsed on first use.
///
/// # Errors
/// [`QError::Internal`] if the embedded file does not parse.
pub fn d4_bj_extended_table() -> Result<&'static ExtendedTable> {
    static TABLE: OnceLock<std::result::Result<ExtendedTable, String>> = OnceLock::new();
    TABLE
        .get_or_init(|| {
            parse_extended(
                EXTENDED_D4_TEXT,
                "data/dispersion/d4bj-parameters-extended.txt",
                "format qemicore.d4bj-parameters-extended/1",
            )
        })
        .as_ref()
        .map_err(|m| internal(m))
}

#[cfg(test)]
#[allow(clippy::float_cmp)] // Parsed values must equal the upstream decimal literals exactly.
mod tests {
    use super::*;

    #[test]
    fn the_embedded_tables_parse_and_keep_upstream_values() {
        let table = reference().unwrap();
        // Spot values read off the upstream sources by eye, not from the
        // converter: reference.f90 opens with the H–H block 3.0267, 4.7379,
        // 4.7379, 7.5916 and gives hydrogen the reference CNs 0.9118 and 0.
        let h = table.element(1).unwrap();
        assert_eq!(h.reference_cn, vec![0.9118, 0.0]);
        assert_eq!(table.reference_c6(1, 0, 1, 0).unwrap(), 3.0267);
        assert_eq!(table.reference_c6(1, 0, 1, 1).unwrap(), 4.7379);
        assert_eq!(table.reference_c6(1, 1, 1, 0).unwrap(), 4.7379);
        assert_eq!(table.reference_c6(1, 1, 1, 1).unwrap(), 7.5916);
        // r4r2.f90: H 8.0589, C 7.8715; covrad.f90: H 0.32, C 0.75 Å.
        assert_eq!(h.r4_over_r2, 8.0589);
        assert_eq!(h.covalent_radius_angstrom, 0.32);
        let c = table.element(6).unwrap();
        assert_eq!(c.r4_over_r2, 7.8715);
        assert_eq!(c.covalent_radius_angstrom, 0.75);
        assert_eq!(c.reference_cn.len(), 5);
        // vdwrad.f90 opens with 2.1823 (H–H), 1.8547 (He–H), 1.7347 (He–He).
        assert_eq!(table.vdw_radius_angstrom(1, 1).unwrap(), 2.1823);
        assert_eq!(table.vdw_radius_angstrom(1, 2).unwrap(), 1.8547);
        assert_eq!(table.vdw_radius_angstrom(2, 2).unwrap(), 1.7347);
    }

    #[test]
    fn the_table_is_symmetric_in_its_element_pair() {
        let table = reference().unwrap();
        for (zi, zj) in [(6, 1), (8, 7), (17, 6), (53, 1), (94, 1)] {
            let ni = table.element(zi).unwrap().reference_cn.len();
            let nj = table.element(zj).unwrap().reference_cn.len();
            for a in 0..ni {
                for b in 0..nj {
                    assert_eq!(
                        table.reference_c6(zi, a, zj, b).unwrap(),
                        table.reference_c6(zj, b, zi, a).unwrap()
                    );
                }
            }
        }
    }

    #[test]
    fn elements_past_plutonium_and_bad_indices_are_refused() {
        let table = reference().unwrap();
        for z in [0, 95, 101, 103, 104] {
            assert!(matches!(table.element(z), Err(QError::Unsupported { .. })));
        }
        assert!(matches!(
            table.reference_c6(1, 2, 1, 0),
            Err(QError::InvalidInput { .. })
        ));
    }

    #[test]
    fn the_damping_table_carries_the_six_curated_rows() {
        let t = bj_table().unwrap();
        assert_eq!((t.s6, t.s9, t.alp, t.default_line), (1.0, 1.0, 14.0, 5));
        let keys: Vec<&str> = t.rows.iter().map(|r| r.key.as_str()).collect();
        assert_eq!(keys, ["pbe", "pbe0", "b3lyp", "scan", "blyp", "hf"]);
        let keys: Vec<&str> = d4_bj_table()
            .unwrap()
            .rows
            .iter()
            .map(|r| r.key.as_str())
            .collect();
        assert_eq!(keys, ["pbe", "pbe0", "b3lyp", "scan", "blyp", "hf"]);
        // parameters.toml line 51: d3.bj = {a1=0.4289, s8=0.7875, a2=4.4407}.
        let pbe = &t.rows[0];
        assert_eq!(
            (pbe.a1, pbe.s8, pbe.a2, pbe.upstream_line),
            (0.4289, 0.7875, 4.4407, 51)
        );
    }

    #[test]
    fn damaged_text_is_refused_not_guessed() {
        assert!(parse_reference("format qemicore.d3-reference/2\n").is_err());
        assert!(parse_reference("format qemicore.d3-reference/1\nelements 103\nelement 2 refs 1 cn 0 r4r2 1 rcov 1\n").is_err());
        assert!(
            parse_parameters(
                "format qemicore.d3bj-parameters/1\ndefault line 5 s6 x s9 1 alp 14\n"
            )
            .is_err()
        );
        let truncated: String = REFERENCE_TEXT
            .lines()
            .take(200)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(parse_reference(&truncated).is_err());
    }

    #[test]
    fn the_d4_tables_parse_and_keep_upstream_values() {
        let t = d4_tables().unwrap();
        // reference.inc: hydrogen has two references; the second has
        // refcovcn 0.89422436546040, ascale 0.5, refsys 1.
        let h = t.element(1).unwrap();
        assert_eq!(h.references.len(), 2);
        assert_eq!(h.references[1].covcn, 0.894_224_365_460_4);
        assert_eq!(h.references[1].ascale, 0.5);
        assert_eq!(h.references[1].sys, 1);
        // Carbon: seven references, zeff 6, hardness 0.42195412, EN 2.55.
        let c = t.element(6).unwrap();
        assert_eq!(
            (c.references.len(), c.zeff, c.hardness, c.en),
            (7, 6.0, 0.421_954_12, 2.55)
        );
        // eeq2019.f90 opens with chi(H) = 1.23695041, eta(H) = -0.35015861.
        let e = t.eeq(1).unwrap();
        assert_eq!((e.chi, e.eta), (1.236_950_41, -0.350_158_61));
        assert!(t.secondary(1).is_some());
        assert!(matches!(t.element(87), Err(QError::Unsupported { .. })));
        let p = d4_bj_table().unwrap();
        assert_eq!((p.s6, p.s9, p.alp), (1.0, 1.0, 16.0));
        assert_eq!(p.rows[0].key, "pbe");
        assert_eq!(p.rows[0].a1, 0.385_749_91);
    }

    #[test]
    fn the_extended_tables_parse_and_keep_upstream_values() {
        let d3 = bj_extended_table().unwrap();
        assert_eq!((d3.s6, d3.s9, d3.alp, d3.default_line), (1.0, 1.0, 14.0, 5));
        assert_eq!(d3.rows.len(), 21);
        // simple-dftd3 parameters.toml line 31:
        // d3.bj = {a1=0.5238, s8=2.3550, a2=3.5016, doi="10.1002/jcc.21759"}.
        let revpbe = d3.row("revpbe").unwrap();
        assert_eq!(
            (
                revpbe.s6,
                revpbe.a1,
                revpbe.s8,
                revpbe.a2,
                revpbe.upstream_line
            ),
            (None, 0.5238, 2.3550, 3.5016, 31)
        );
        assert_eq!(revpbe.doi.as_deref(), Some("10.1002/jcc.21759"));
        // Line 106: b2plyp carries its own s6 = 0.64.
        assert_eq!(d3.row("b2plyp").unwrap().s6, Some(0.64));
        // Line 293: the wb97x row has no DOI upstream.
        assert_eq!(d3.row("wb97x").unwrap().doi, None);
        // Line 300: b97m has a negative a1.
        assert_eq!(d3.row("b97m").unwrap().a1, -0.0780);
        // Santra, Sylvetsky and Martin (2019), Table 3: revDSD-PBEP86-D3(BJ)
        // s6 = 0.4377, a1 = 0, a2 = 5.5 (s8 = 0).
        let rev = d3.row("revdsdpbep86").unwrap();
        assert_eq!(
            (rev.s6, rev.a1, rev.s8, rev.a2),
            (Some(0.4377), 0.0, 0.0, 5.5)
        );

        let d4 = d4_bj_extended_table().unwrap();
        assert_eq!((d4.s6, d4.s9, d4.alp, d4.default_line), (1.0, 1.0, 16.0, 6));
        assert_eq!(d4.rows.len(), 20);
        // dftd4 parameters.toml line 365:
        // d4.bj-eeq-atm = { s8=0.60187490, a1=0.51559235, a2=5.77342911, ... }.
        let r2scan = d4.row("r2scan").unwrap();
        assert_eq!(
            (
                r2scan.s6,
                r2scan.a1,
                r2scan.s8,
                r2scan.a2,
                r2scan.upstream_line
            ),
            (None, 0.515_592_35, 0.601_874_90, 5.773_429_11, 365)
        );
        // Santra, Sylvetsky and Martin (2019), Table 4: revDSD-PBEP86-D4
        // s6 = 0.5132, s8 = 0, a1 = 0.44, a2 = 3.60.
        let rev = d4.row("revdsdpbep86").unwrap();
        assert_eq!(
            (rev.s6, rev.a1, rev.s8, rev.a2),
            (Some(0.5132), 0.44, 0.0, 3.60)
        );
        // No extended key repeats a curated one.
        for (extended, curated) in [(d3, bj_table().unwrap()), (d4, d4_bj_table().unwrap())] {
            for row in &extended.rows {
                assert!(curated.rows.iter().all(|c| c.key != row.key), "{}", row.key);
            }
        }
    }

    #[test]
    fn damaged_extended_text_is_refused_not_guessed() {
        const FORMAT: &str = "format qemicore.d3bj-parameters-extended/1";
        let parse = |body: &str| parse_extended(body, "test", FORMAT);
        let head = format!("{FORMAT}\ndefault line 5 s6 1.0 s9 1.0 alp 14.0\n");
        assert!(parse(&head).unwrap().rows.is_empty());
        assert!(parse("format qemicore.d3bj-parameters/1\n").is_err());
        for row in [
            "functional x line 1 a1 0.1 s8 0.2 a2 0.3 doi none",
            "functional x line 1 s6 nan a1 0.1 s8 0.2 a2 0.3 doi none",
            "functional x line 1 s6 default a1 0.1 s8 0.2 a2 0.3",
            "functional x line 1 s6 default a1 0.1 s8 0.2 a2 0.3 doi none extra",
            "functional x line 1 s6 default a1 0.1 s8 0.2 a2 0.3 doi none\n\
             functional x line 2 s6 default a1 0.1 s8 0.2 a2 0.3 doi none",
        ] {
            assert!(parse(&format!("{head}{row}\n")).is_err(), "{row}");
        }
    }
}

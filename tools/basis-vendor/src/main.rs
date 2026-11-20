//! Convert a Basis Set Exchange JSON export into a stamped `.qbas` file.
//!
//! `data/basis/manifest.toml` says nobody should type basis-set exponents by
//! hand. This is the tool that makes that instruction followable.
//!
//! ```text
//! basis-vendor cc-pvdz.json --out data/basis/cc-pvdz.qbas \
//!     --retrieved 2026-08-13 --citation doi:10.1063/1.456153
//! ```
//!
//! # What it will not do for you
//!
//! Everything the file's identity depends on is either read from the JSON or
//! demanded on the command line; nothing is defaulted. In particular:
//!
//! - **The harmonic convention is read from the data, never assumed.** BSE tags
//!   each shell `gto`, `gto_cartesian` or `gto_spherical`, and that tag is the
//!   only record of whether a `d` shell means five functions or six. A file
//!   mixing the two conventions is refused rather than resolved, because
//!   [`qemicore_basis::format`] represents one convention per file and picking
//!   one for a mixed set would be a guess with an energy attached.
//! - **The citation is required.** BSE ships references per element; assembling
//!   a single citation string from them is an editorial act, so it is a human's.
//!
//! # Traps this tool exists to absorb
//!
//! Each of these is a real way to corrupt a basis set, listed in the format
//! module's converter notes and handled here so nobody meets them twice:
//!
//! - **General contractions.** BSE writes one shell block with N coefficient
//!   *columns* over a shared exponent list. The `.qbas` format is one
//!   contraction per shell, so a block with three columns becomes three shells.
//! - **Fused SP shells.** Pople sets write `angular_momentum: [0, 1]` with two
//!   columns — one shell block holding an s and a p. These become two shells,
//!   in that order, which is what puts `2s` before `2p` in the AO ordering.
//! - **Fortran exponents.** `1.0D+03` is refused by the format parser. BSE's
//!   JSON uses `E`, but a hand-edited input might not, so `D` is translated
//!   here rather than producing a confusing parse error two steps later.
//! - **Element coverage.** A basis file may legitimately cover elements this
//!   build cannot compute on, so `--elements` selects rather than the tool
//!   silently dropping what it cannot use.
//! - **Effective core potentials.** An element whose export carries
//!   `ecp_electrons`/`ecp_potentials` has a valence-only basis. Without
//!   `--ecp-out` it is refused, because writing its orbitals alone would make
//!   an all-electron Hamiltonian on a valence basis. With `--ecp-out` the
//!   export is split: orbitals to the `.qbas`, potentials to a multi-element
//!   `.qecp` set bound to that `.qbas` by content hash, and then EVERY selected
//!   element must carry an ECP, so one file never mixes all-electron and
//!   valence-only elements. BSE writes the highest-l potential as the local
//!   part and the others as `U_l - U_local`, with the shifted radial exponent
//!   `n` of `r^(n-2)`; the set records actual powers (`n - 2`) and the same
//!   delta convention. Spin-orbit terms, and projectors the native semilocal
//!   model does not hold (the lanthanide def2 ECP's g projector), are refused
//!   with the element named.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;

use qemicore_basis::ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp};
use qemicore_basis::ecp_format::{self, EcpSet};
use qemicore_basis::format::{self, BasisFile, ElementBlock, Harmonic, Provenance, ShellSpec};
use qemicore_common::{QError, Result};
use serde_json::Value;

fn main() -> ExitCode {
    match run() {
        Ok(message) => {
            println!("{message}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("basis-vendor: {error}");
            // Same convention as the engine: 2 is a refused input.
            ExitCode::from(2)
        }
    }
}

/// Command-line shape.
struct Args {
    input: PathBuf,
    output: PathBuf,
    retrieved: String,
    citation: String,
    /// Inclusive atomic-number ranges to keep, or every element in the file.
    ///
    /// A list because coverage is not always contiguous: 6-31G* is vendored for
    /// K, Ca and Ga-Kr but not Sc-Zn, whose 6d-with-7f shells no single-
    /// convention file can carry.
    elements: Option<Vec<(u32, u32)>>,
    /// Where to write the paired ECP set, and its identity, if the export's
    /// selected elements carry effective core potentials.
    ecp: Option<EcpArgs>,
}

/// `--ecp-out` and the identity it demands: nothing about an ECP set is defaulted.
struct EcpArgs {
    output: PathBuf,
    name: String,
    citation: String,
    license: String,
}

const USAGE: &str = "\
usage: basis-vendor <bse.json> --out <file.qbas> --retrieved <date> --citation <text>
                    [--elements <lo>-<hi>[,<lo>-<hi>...]]
                    [--ecp-out <file.qecp> --ecp-name <name> --ecp-citation <text>
                     --ecp-license <text>]

  <bse.json>     a Basis Set Exchange JSON export (`format/json`)
  --out          where to write the .qbas file
  --retrieved    the date this export was fetched, e.g. 2026-08-13
  --citation     citation for the basis set itself, ideally a DOI
  --elements     inclusive atomic-number ranges to keep, comma-separated;
                 a single number keeps one element (default: all)
  --ecp-out      split an ECP export: valence orbitals to --out, potentials to
                 this multi-element .qecp set; every selected element must
                 carry an ECP (vendor all-electron elements separately)
  --ecp-name     name of the potential set, e.g. def2-ECP
  --ecp-citation citation for the potentials themselves
  --ecp-license  licence statement for the potential data";

fn run() -> Result<String> {
    let args = parse_args()?;
    let text = std::fs::read_to_string(&args.input).map_err(|e| QError::InvalidInput {
        field: "basis-vendor.input".into(),
        message: format!("cannot read {}: {e}", args.input.display()),
    })?;
    let json: Value = serde_json::from_str(&text).map_err(|e| QError::InvalidInput {
        field: "basis-vendor.input".into(),
        message: format!("{} is not valid JSON: {e}", args.input.display()),
    })?;

    let (file, models) = convert(&json, &args)?;
    let stamped = BasisFile {
        provenance: Provenance {
            recorded_hash: file.stamp()?,
            ..file.provenance.clone()
        },
        ..file
    };
    // Render from the stamped document, then parse the rendered text back and
    // verify it. A converter that writes a file its own parser rejects is the
    // one failure mode that would waste the most time downstream, so it is
    // caught here rather than at first use.
    let rendered = format::render(&stamped);
    let reparsed = format::parse_unverified("<rendered>", &rendered)?;
    reparsed.verify("<rendered>")?;
    if reparsed != stamped {
        return Err(QError::Internal {
            location: "basis-vendor::run".into(),
            message: "the rendered file does not parse back to the document it was rendered from"
                .into(),
        });
    }

    let ecp = match &args.ecp {
        Some(ecp) => Some((ecp, ecp_set(ecp, &stamped, models)?)),
        None => None,
    };
    let rendered = match &ecp {
        // Comments are not part of the document or its hash; this one is for
        // the human who opens a valence-only file and would otherwise take it
        // for an all-electron one.
        Some((args, _)) => format!(
            "# VALENCE-ONLY orbitals: every element here has an effective core\n\
             # potential in {}, bound to this file by content hash. Never\n\
             # instantiate this file as an all-electron basis.\n{rendered}",
            args.output.display()
        ),
        None => rendered,
    };
    write(&args.output, &rendered)?;
    let ecp_line = match &ecp {
        Some((args, (set, text))) => {
            write(&args.output, text)?;
            format!(
                "\n  wrote {} — {} for Z {:?}\n  {}",
                args.output.display(),
                set.name(),
                set.covered_elements(),
                set.stamp()?
            )
        }
        None => String::new(),
    };

    let elements = stamped.covered_elements();
    let shells: usize = stamped.elements.iter().map(|e| e.shells.len()).sum();
    Ok(format!(
        "wrote {} — {} ({}), {} elements (Z {}-{}), {} shells\n  {}{ecp_line}",
        args.output.display(),
        stamped.name,
        stamped.harmonic.as_str(),
        elements.len(),
        elements.first().copied().unwrap_or(0),
        elements.last().copied().unwrap_or(0),
        shells,
        stamped.provenance.recorded_hash,
    ))
}

fn write(path: &std::path::Path, text: &str) -> Result<()> {
    std::fs::write(path, text).map_err(|e| QError::InvalidInput {
        field: "basis-vendor.out".into(),
        message: format!("cannot write {}: {e}", path.display()),
    })
}

/// Bind the converted potentials to the stamped valence basis, render, and
/// read the result back exactly as the library will before anything is written.
fn ecp_set(
    args: &EcpArgs,
    basis: &BasisFile,
    models: Vec<SemilocalEcp>,
) -> Result<(EcpSet, String)> {
    let set = EcpSet::new(
        args.name.clone(),
        ecp_format::Provenance {
            upstream: basis.provenance.upstream.clone(),
            upstream_version: basis.provenance.upstream_version.clone(),
            citation: args.citation.clone(),
            license: args.license.clone(),
        },
        models,
        basis,
    )?;
    let text = set.render()?;
    let reparsed = ecp_format::load_set_str("<rendered ECP set>", &text)?;
    reparsed.verify_basis("<rendered basis>", basis)?;
    if reparsed != set {
        return Err(QError::Internal {
            location: "basis-vendor::ecp_set".into(),
            message: "the rendered ECP set does not parse back to the set it was rendered from"
                .into(),
        });
    }
    Ok((set, text))
}

/// Turn the parsed JSON into a document, without a hash, plus the selected
/// elements' potentials (in ascending Z) when `--ecp-out` asked for them.
fn convert(json: &Value, args: &Args) -> Result<(BasisFile, Vec<SemilocalEcp>)> {
    let name = string_field(json, "name")?;
    let version = string_field(json, "version")?;
    let revision = string_field(json, "revision_date")?;

    let raw = json
        .get("elements")
        .and_then(Value::as_object)
        .ok_or_else(|| bad("the export has no `elements` object"))?;

    let mut selected: Vec<(u32, &Value)> = Vec::new();
    for (key, block) in raw {
        let z: u32 = key
            .parse()
            .map_err(|_| bad(format!("element key {key:?} is not an atomic number")))?;
        if let Some(ranges) = &args.elements
            && !ranges.iter().any(|&(lo, hi)| (lo..=hi).contains(&z))
        {
            continue;
        }
        selected.push((z, block));
    }
    let harmonic = harmonic_of(&selected, &name)?;
    let mut elements: Vec<ElementBlock> = Vec::new();
    let mut models: Vec<SemilocalEcp> = Vec::new();
    for &(z, block) in &selected {
        if args.ecp.is_none() {
            elements.push(element_block(z, block)?);
            continue;
        }
        if !has_ecp(block) {
            return Err(bad(format!(
                "element {z} is all-electron, but --ecp-out writes a valence-only \
                 file in which every element carries a potential; vendor the \
                 all-electron elements into a separate file (narrow --elements)"
            )));
        }
        elements.push(orbital_block(z, block)?);
        models.push(ecp_model(z, block)?);
    }
    models.sort_by_key(|m| m.local().atomic_number());
    // Sort by atomic number, which the JSON's own key order does not give: BSE
    // keys elements by *string*, so a 1-18 export arrives as 1, 10, 11 ... 18,
    // 2, 3. `BasisFile::elements` documents exactly this trap — the hash and the
    // renderer both order internally, so an unsorted vector still stamps and
    // still verifies, and only shows up as a document that does not equal its
    // own re-parse. The round-trip check in `run` is what catches it; this line
    // is what makes it not happen.
    elements.sort_by_key(|e| e.z);
    if elements.is_empty() {
        return Err(bad(match &args.elements {
            Some(ranges) => format!(
                "no elements in Z {}; the export covers none of them",
                show_ranges(ranges)
            ),
            None => "the export declares no elements".to_string(),
        }));
    }

    Ok((
        BasisFile {
            name,
            harmonic,
            provenance: Provenance {
                upstream: "Basis Set Exchange".into(),
                upstream_version: format!(
                    "BSE data version {version}, revised {revision}, retrieved {}",
                    args.retrieved
                ),
                citation: args.citation.clone(),
                // Filled in by the caller; a document is not stampable until it is
                // complete, and everything above is part of what gets hashed.
                recorded_hash: String::new(),
            },
            elements,
        },
        models,
    ))
}

/// Which angular functions the *selected* elements were fitted against.
///
/// Read from the per-shell tags rather than from the family name, because the
/// name is a convention and the tag is the record. `gto` alone means a shell at
/// `l <= 1`, where the two conventions are the same space; a selection with
/// nothing else is recorded as Cartesian, the Pople family's published
/// convention.
///
/// Per selected element, not from the export's top-level `function_types`
/// list: that list is the union over every element in the export, so a 6-31G*
/// export reaching Kr reports `gto_spherical` because of the 7f shells on
/// Sc-Zn, even when only K, Ca and Ga-Kr are being written.
fn harmonic_of(blocks: &[(u32, &Value)], name: &str) -> Result<Harmonic> {
    let mut types: Vec<&str> = Vec::new();
    let mut max_l = 0_u64;
    for &(z, block) in blocks {
        let shells = block
            .get("electron_shells")
            .and_then(Value::as_array)
            .ok_or_else(|| bad(format!("element {z} has no `electron_shells`")))?;
        for (index, shell) in shells.iter().enumerate() {
            let tag = shell
                .get("function_type")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    bad(format!(
                        "element {z}, shell block {index}: no `function_type`, so \
                         the export does not say which convention it uses"
                    ))
                })?;
            if !types.contains(&tag) {
                types.push(tag);
            }
            let block_l = shell
                .get("angular_momentum")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_u64)
                .max()
                .unwrap_or(0);
            max_l = max_l.max(block_l);
        }
    }
    types.sort_unstable();

    let spherical = types.contains(&"gto_spherical");
    let cartesian = types.contains(&"gto_cartesian");
    match (spherical, cartesian) {
        (true, true) => Err(bad(format!(
            "{name} mixes spherical and Cartesian shells ({}); the .qbas format \
             records one convention per file, and choosing one here would be a \
             guess that changes the energy. Exclude the mixed elements with \
             --elements (Pople 6-31G* on Sc-Zn is 6d with 7f), or extend the \
             format",
            types.join(", ")
        ))),
        (true, false) => Ok(Harmonic::Spherical),
        (false, true) => Ok(Harmonic::Cartesian),
        (false, false) => {
            // Nothing above l = 1, so the conventions coincide exactly. Recorded
            // as Cartesian because that is what the sets in this position (the
            // Pople family) are published as, and because it keeps the flag
            // meaning "what the source says" rather than "what we assumed".
            if max_l > 1 {
                return Err(bad(format!(
                    "{name} has l = {max_l} shells but tags none of them \
                     `gto_spherical` or `gto_cartesian`, so the export does not \
                     say which convention its coefficients were fitted for"
                )));
            }
            Ok(Harmonic::Cartesian)
        }
    }
}

/// Whether an element's export carries any ECP data at all (malformed counts).
fn has_ecp(block: &Value) -> bool {
    let has_core = block
        .get("ecp_electrons")
        .is_some_and(|v| v.as_u64() != Some(0));
    let has_potential = block
        .get("ecp_potentials")
        .is_some_and(|v| v.as_array().is_none_or(|terms| !terms.is_empty()));
    has_core || has_potential
}

/// One all-electron element's shells, in file order.
fn element_block(z: u32, block: &Value) -> Result<ElementBlock> {
    // A valence-only basis is not an all-electron basis: dropping this
    // metadata would silently produce the wrong Hamiltonian and electron
    // count. The split path (`--ecp-out`) is the only way such an export
    // becomes a file.
    if has_ecp(block) {
        return Err(bad(format!(
            "element {z} requires an effective core potential; converting its \
             orbitals alone would lose part of its Hamiltonian. Pass --ecp-out \
             (with --ecp-name, --ecp-citation, --ecp-license) to split it into a \
             valence .qbas and its bound .qecp set"
        )));
    }
    orbital_block(z, block)
}

/// The scalar potential of one ECP element, in the `.qecp` conventions.
///
/// BSE lists one potential per angular momentum. The highest is the local part
/// `U_L`, applied to every angular momentum; each lower `l` is already the
/// difference `U_l - U_L`, which is the `delta-from-local` convention the
/// native model and format use. Radial exponents are BSE's shifted `n` of
/// `r^(n-2)`, recorded as the actual power. Everything else is refused with
/// the element named rather than approximated.
fn ecp_model(z: u32, block: &Value) -> Result<SemilocalEcp> {
    let core = block
        .get("ecp_electrons")
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| bad(format!("element {z}: `ecp_electrons` is not a count")))?;
    let potentials = block
        .get("ecp_potentials")
        .and_then(Value::as_array)
        .filter(|p| !p.is_empty())
        .ok_or_else(|| {
            bad(format!(
                "element {z}: `ecp_potentials` is not a non-empty array"
            ))
        })?;
    let mut by_l: BTreeMap<u32, Vec<GaussianTerm>> = BTreeMap::new();
    for (index, potential) in potentials.iter().enumerate() {
        let where_ = format!("element {z}, ECP potential {index}");
        let kind = potential.get("ecp_type").and_then(Value::as_str);
        if kind != Some("scalar_ecp") {
            return Err(bad(format!(
                "{where_}: ecp_type {kind:?}; only scalar (spin-free) potentials are \
                 representable, and dropping a spin-orbit term would change the operator"
            )));
        }
        let l = match potential.get("angular_momentum").and_then(Value::as_array) {
            Some(momenta) if momenta.len() == 1 => momenta[0]
                .as_u64()
                .and_then(|l| u32::try_from(l).ok())
                .ok_or_else(|| bad(format!("{where_}: angular momentum is not an integer")))?,
            _ => {
                return Err(bad(format!(
                    "{where_}: expected exactly one angular momentum per potential"
                )));
            }
        };
        let powers: Vec<i64> = potential
            .get("r_exponents")
            .and_then(Value::as_array)
            .ok_or_else(|| bad(format!("{where_}: no `r_exponents`")))?
            .iter()
            .map(|n| {
                n.as_i64()
                    .ok_or_else(|| bad(format!("{where_}: r exponent {n} is not an integer")))
            })
            .collect::<Result<_>>()?;
        let exponents = number_list(potential.get("gaussian_exponents"), &where_, "exponents")?;
        let columns = potential
            .get("coefficients")
            .and_then(Value::as_array)
            .filter(|c| c.len() == 1)
            .ok_or_else(|| bad(format!("{where_}: expected exactly one coefficient column")))?;
        let coefficients = number_list(Some(&columns[0]), &where_, "coefficients")?;
        if powers.len() != exponents.len() || coefficients.len() != exponents.len() {
            return Err(bad(format!(
                "{where_}: {} r exponents, {} Gaussian exponents and {} coefficients",
                powers.len(),
                exponents.len(),
                coefficients.len()
            )));
        }
        let terms = powers
            .iter()
            .zip(exponents.iter().zip(&coefficients))
            .map(|(&n, (&a, &c))| {
                let power = i32::try_from(n - 2).unwrap_or(i32::MAX);
                GaussianTerm::new(power, a, c).map_err(|e| {
                    bad(format!(
                        "{where_}: r^{n}-2 term refused by the native model: {e}"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if by_l.insert(l, terms).is_some() {
            return Err(bad(format!("{where_}: a second potential for l = {l}")));
        }
    }
    let (&local_l, _) = by_l.last_key_value().expect("non-empty");
    let local = by_l.remove(&local_l).expect("present");
    let highest = by_l.keys().next_back().copied();
    let local = LocalEcp::new(z, core, local)
        .map_err(|e| bad(format!("element {z}: core or local part refused: {e}")))?;
    // The native model owns the projector ceiling; whatever it refuses is
    // refused here with the element and its highest projector named.
    let refused = |e: QError| {
        bad(format!(
            "element {z}: its ECP has semilocal projectors up to l = {} (local part \
             l = {local_l}), which the native ECP model refuses ({e}); exclude this \
             element with --elements",
            highest.unwrap_or(0)
        ))
    };
    let channels = by_l
        .into_iter()
        .map(|(l, terms)| ProjectorChannel::new(l, terms))
        .collect::<Result<Vec<_>>>()
        .map_err(refused)?;
    SemilocalEcp::new(local, channels).map_err(refused)
}

/// One element's orbital shells, in file order, with no ECP check.
fn orbital_block(z: u32, block: &Value) -> Result<ElementBlock> {
    // A basis file may legitimately cover elements this build has no data for.
    // The format cross-checks symbol against Z only where it knows the element,
    // so an element outside the table would have to be written under a symbol
    // this tool would be inventing. Refuse instead: `--elements` exists to
    // select the range that can be written honestly.
    let symbol = qemicore_mol::element::symbol(z)
        .map_err(|_| {
            bad(format!(
                "element Z = {z} is outside this build's element table, so its \
                 symbol cannot be written; restrict the conversion with \
                 --elements, or extend qemicore-mol::element first"
            ))
        })?
        .to_string();

    let shells_json = block
        .get("electron_shells")
        .and_then(Value::as_array)
        .ok_or_else(|| bad(format!("element {z} has no `electron_shells`")))?;

    let mut shells = Vec::new();
    for (index, shell) in shells_json.iter().enumerate() {
        shells.extend(split_shell(z, index, shell)?);
    }
    if shells.is_empty() {
        return Err(bad(format!("element {z} has no shells")));
    }
    Ok(ElementBlock { symbol, z, shells })
}

/// Expand one BSE shell block into one `.qbas` shell per contraction.
///
/// Two shapes arrive here and both flatten the same way. A general contraction
/// is `angular_momentum: [l]` with N coefficient columns, and becomes N shells
/// of the same `l`. A fused SP shell is `angular_momentum: [0, 1]` with two
/// columns, and becomes one shell per momentum, paired by position.
fn split_shell(z: u32, index: usize, shell: &Value) -> Result<Vec<ShellSpec>> {
    let where_ = || format!("element {z}, shell block {index}");
    let momenta: Vec<u32> = shell
        .get("angular_momentum")
        .and_then(Value::as_array)
        .ok_or_else(|| bad(format!("{}: no `angular_momentum`", where_())))?
        .iter()
        .map(|entry| {
            // Refused, not skipped: `[0, "1"]` read as `[0]` would turn a fused
            // SP shell into two s shells with nothing downstream to notice.
            entry
                .as_u64()
                .and_then(|l| u32::try_from(l).ok())
                .ok_or_else(|| {
                    bad(format!(
                        "{}: `angular_momentum` holds {entry}, which is not an \
                         angular momentum",
                        where_()
                    ))
                })
        })
        .collect::<Result<Vec<u32>>>()?;
    // The format's shell letters stop at `i` (l = 6), and so does the integral
    // engine. Refused here with the element named, rather than as an
    // unparseable `l=7?` line when the rendered file is read back. cc-pVQZ-RIFIT
    // carries k functions (l = 7) on Sc-Zn, which is where this first bit.
    if let Some(&l) = momenta.iter().find(|&&l| l > 6) {
        return Err(bad(format!(
            "{}: angular momentum {l} is beyond the .qbas format's ceiling of \
             l = 6 (i functions); exclude this element with --elements",
            where_()
        )));
    }

    let exponents = number_list(shell.get("exponents"), &where_(), "exponents")?;
    let columns_json = shell
        .get("coefficients")
        .and_then(Value::as_array)
        .ok_or_else(|| bad(format!("{}: no `coefficients`", where_())))?;

    let mut columns = Vec::new();
    for (n, column) in columns_json.iter().enumerate() {
        let values = number_list(Some(column), &where_(), &format!("coefficient column {n}"))?;
        if values.len() != exponents.len() {
            return Err(bad(format!(
                "{}: coefficient column {n} has {} entries against {} exponents",
                where_(),
                values.len(),
                exponents.len()
            )));
        }
        columns.push(values);
    }

    // The two shapes, and nothing else. A block with three momenta and five
    // columns has no reading this tool can defend, so it is refused.
    let momenta: Vec<u32> = if momenta.len() == 1 {
        vec![momenta[0]; columns.len()]
    } else if momenta.len() == columns.len() {
        momenta
    } else {
        return Err(bad(format!(
            "{}: {} angular momenta against {} coefficient columns; expected \
             either one momentum (a general contraction) or one per column (a \
             fused SP shell)",
            where_(),
            momenta.len(),
            columns.len()
        )));
    };

    Ok(momenta
        .into_iter()
        .zip(columns)
        .map(|(l, coefficients)| ShellSpec {
            l,
            exponents: exponents.clone(),
            coefficients,
        })
        .collect())
}

/// BSE writes numbers as strings; parse them, translating Fortran exponents.
fn number_list(value: Option<&Value>, where_: &str, what: &str) -> Result<Vec<f64>> {
    let array = value
        .and_then(Value::as_array)
        .ok_or_else(|| bad(format!("{where_}: {what} is not an array")))?;
    array
        .iter()
        .map(|entry| {
            let text = match entry {
                Value::String(s) => s.clone(),
                Value::Number(n) => n.to_string(),
                other => return Err(bad(format!("{where_}: {what} holds {other}"))),
            };
            // `1.0D+03` is Fortran for `1.0E+03`, and the format parser refuses
            // it by design. Translating here keeps a hand-edited input working
            // without teaching the format a dialect it never tested.
            let text = text.replace(['D', 'd'], "E");
            let parsed: f64 = text.trim().parse().map_err(|_| {
                bad(format!(
                    "{where_}: {what} holds {text:?}, which is not a number"
                ))
            })?;
            if !parsed.is_finite() {
                return Err(bad(format!("{where_}: {what} holds {text:?}")));
            }
            Ok(parsed)
        })
        .collect()
}

fn string_field(json: &Value, key: &str) -> Result<String> {
    json.get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| bad(format!("the export has no string field {key:?}")))
}

fn bad(message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: "basis-vendor.input".into(),
        message: message.into(),
    }
}

fn parse_args() -> Result<Args> {
    let mut positional: Vec<String> = Vec::new();
    let mut flags: BTreeMap<String, String> = BTreeMap::new();
    let mut argv = std::env::args().skip(1);

    while let Some(arg) = argv.next() {
        if let Some(key) = arg.strip_prefix("--") {
            let value = argv
                .next()
                .ok_or_else(|| bad(format!("--{key} needs a value\n\n{USAGE}")))?;
            if value.starts_with("--") {
                // A missing value would otherwise swallow the next flag and
                // fail somewhere unrelated.
                return Err(bad(format!(
                    "--{key} was given {value:?}, which looks like a flag\n\n{USAGE}"
                )));
            }
            if flags.insert(key.to_string(), value).is_some() {
                return Err(bad(format!("--{key} given twice\n\n{USAGE}")));
            }
        } else {
            positional.push(arg);
        }
    }

    let [input] = positional.as_slice() else {
        return Err(bad(format!(
            "expected exactly one input file, got {}\n\n{USAGE}",
            positional.len()
        )));
    };
    let mut want = |key: &str| {
        flags
            .remove(key)
            .ok_or_else(|| bad(format!("--{key} is required\n\n{USAGE}")))
    };
    let output = want("out")?;
    let retrieved = want("retrieved")?;
    let citation = want("citation")?;
    let elements = flags
        .remove("elements")
        .map(|r| parse_ranges(&r))
        .transpose()?;
    let ecp = match flags.remove("ecp-out") {
        Some(path) => {
            let mut want = |key: &str| {
                flags
                    .remove(key)
                    .ok_or_else(|| bad(format!("--ecp-out needs --{key}\n\n{USAGE}")))
            };
            Some(EcpArgs {
                output: PathBuf::from(path),
                name: want("ecp-name")?,
                citation: want("ecp-citation")?,
                license: want("ecp-license")?,
            })
        }
        None => None,
    };

    if let Some((key, _)) = flags.pop_first() {
        return Err(bad(format!("unknown flag --{key}\n\n{USAGE}")));
    }
    Ok(Args {
        input: PathBuf::from(input),
        output: PathBuf::from(output),
        retrieved,
        citation,
        elements,
        ecp,
    })
}

/// `1-18`, or `19-20,31-36`: inclusive ranges, comma-separated, ascending and
/// disjoint. A bare number is a range of one.
///
/// Ascending and disjoint because an overlapping or shuffled list is almost
/// certainly a typo, and the cost of reading one charitably is a file that
/// covers elements nobody meant to vendor.
fn parse_ranges(text: &str) -> Result<Vec<(u32, u32)>> {
    let mut ranges: Vec<(u32, u32)> = Vec::new();
    for part in text.split(',') {
        let (lo, hi) = match part.split_once('-') {
            Some((lo, hi)) => (lo, hi),
            None => (part, part),
        };
        let number = |s: &str| {
            s.trim()
                .parse::<u32>()
                .map_err(|_| bad(format!("--elements {text:?}: {s:?} is not a number")))
        };
        let (lo, hi) = (number(lo)?, number(hi)?);
        if lo == 0 || lo > hi {
            return Err(bad(format!(
                "--elements {text:?}: {part:?} is not an ascending range from 1"
            )));
        }
        if let Some(&(_, previous)) = ranges.last()
            && lo <= previous
        {
            return Err(bad(format!(
                "--elements {text:?}: {part:?} overlaps or precedes the range before \
                 it; list ranges ascending and disjoint"
            )));
        }
        ranges.push((lo, hi));
    }
    Ok(ranges)
}

/// The inverse of [`parse_ranges`], for messages.
fn show_ranges(ranges: &[(u32, u32)]) -> String {
    ranges
        .iter()
        .map(|&(lo, hi)| {
            if lo == hi {
                lo.to_string()
            } else {
                format!("{lo}-{hi}")
            }
        })
        .collect::<Vec<_>>()
        .join(",")
}

#[cfg(test)]
mod range_tests {
    use super::*;

    #[test]
    fn element_ranges_accept_lists_and_single_elements() {
        assert_eq!(parse_ranges("1-18").unwrap(), vec![(1, 18)]);
        assert_eq!(
            parse_ranges("19-20,31-36").unwrap(),
            vec![(19, 20), (31, 36)]
        );
        assert_eq!(parse_ranges("26").unwrap(), vec![(26, 26)]);
        assert_eq!(
            show_ranges(&parse_ranges("19-20,26,31-36").unwrap()),
            "19-20,26,31-36"
        );
    }

    /// The convention is read from the elements being written, not from the
    /// export's union: a 6-31G*-shaped export whose transition metals carry 7f
    /// shells still converts for the main-group elements, and refuses the
    /// metals by name.
    #[test]
    fn the_convention_is_read_from_the_selected_elements_only() {
        let shell = |tag: &str, l: u64| {
            serde_json::json!({"function_type": tag, "angular_momentum": [l],
                               "exponents": ["1.0"], "coefficients": [["1.0"]]})
        };
        let main_group =
            serde_json::json!({"electron_shells": [shell("gto", 0), shell("gto_cartesian", 2)]});
        let metal = serde_json::json!({"electron_shells": [
            shell("gto", 0), shell("gto_cartesian", 2), shell("gto_spherical", 3)
        ]});
        let neutral = serde_json::json!({"electron_shells": [shell("gto", 0), shell("gto", 1)]});

        assert_eq!(
            harmonic_of(&[(19, &main_group), (31, &main_group)], "6-31G*").unwrap(),
            Harmonic::Cartesian
        );
        let error = harmonic_of(&[(19, &main_group), (26, &metal)], "6-31G*")
            .expect_err("6d with 7f must be refused");
        assert!(error.to_string().contains("mixes spherical and Cartesian"));
        assert_eq!(
            harmonic_of(&[(19, &neutral)], "STO-3G").unwrap(),
            Harmonic::Cartesian
        );
        let untagged = serde_json::json!({"electron_shells": [shell("gto", 2)]});
        assert!(harmonic_of(&[(21, &untagged)], "x").is_err());
    }

    #[test]
    fn angular_momentum_past_the_format_ceiling_is_refused_by_element() {
        let block = serde_json::json!({"electron_shells": [{
            "function_type": "gto_spherical", "angular_momentum": [7],
            "exponents": ["1.0"], "coefficients": [["1.0"]]
        }]});
        let error = element_block(26, &block).expect_err("k functions must be refused");
        assert!(error.to_string().contains("element 26"), "{error}");
        assert!(error.to_string().contains("ceiling"), "{error}");
    }

    #[test]
    fn element_ranges_refuse_what_is_probably_a_typo() {
        for text in [
            "0-18",
            "18-1",
            "1-18,10-20",
            "31-36,19-20",
            "1-x",
            "",
            "1-18,",
        ] {
            assert!(parse_ranges(text).is_err(), "{text:?} must be refused");
        }
    }
}

#[cfg(test)]
mod ecp_tests {
    use super::*;

    fn all_electron() -> Value {
        serde_json::json!({"electron_shells": [{
            "angular_momentum": [0], "exponents": ["1.0"], "coefficients": [["1.0"]]
        }]})
    }

    #[test]
    fn an_ecp_is_never_silently_dropped() {
        for (key, value) in [
            ("ecp_electrons", serde_json::json!(2)),
            ("ecp_potentials", serde_json::json!([{}])),
            ("ecp_electrons", serde_json::json!("malformed")),
            ("ecp_potentials", serde_json::json!(null)),
        ] {
            let mut block = all_electron();
            block[key] = value;
            let error = element_block(3, &block).expect_err("ECP export must be refused");
            assert!(error.to_string().contains("effective core potential"));
        }
    }

    #[test]
    fn all_electron_exports_remain_usable() {
        let mut block = all_electron();
        assert_eq!(
            element_block(1, &block).expect("all electron").shells.len(),
            1
        );
        block["ecp_electrons"] = serde_json::json!(0);
        block["ecp_potentials"] = serde_json::json!([]);
        assert!(element_block(1, &block).is_ok());
    }

    fn potential(l: u64, n: i64, a: &str, c: &str) -> Value {
        serde_json::json!({"ecp_type": "scalar_ecp", "angular_momentum": [l],
                           "r_exponents": [n], "gaussian_exponents": [a],
                           "coefficients": [[c]]})
    }

    fn ecp_element(potentials: Vec<Value>, core: u64) -> Value {
        let mut block = all_electron();
        block["ecp_electrons"] = serde_json::json!(core);
        block["ecp_potentials"] = Value::Array(potentials);
        block
    }

    /// BSE's highest-l potential is the local part, the others are deltas, and
    /// `r^(n-2)` becomes the actual power `n - 2`; numbers pass through bitwise.
    #[test]
    fn a_bse_potential_becomes_local_plus_delta_channels_with_actual_powers() {
        let block = ecp_element(
            vec![
                potential(3, 2, "1.0", "-0.5"),
                potential(0, 2, "21.35226700", "574.37098000"),
                potential(2, 1, "14.494103", "138.670627"),
                potential(1, 0, "16.119265", "280.94644"),
            ],
            28,
        );
        let model = ecp_model(53, &block).expect("I-shaped ECP converts");
        assert_eq!(model.local().core_electrons(), 28);
        assert_eq!(model.local().effective_charge(), 25);
        let local = model.local().terms()[0];
        assert_eq!((local.power(), local.coefficient()), (0, -0.5));
        let channels: Vec<_> = model
            .channels()
            .iter()
            .map(|c| (c.l(), c.corrections()[0].power()))
            .collect();
        assert_eq!(channels, [(0, 0), (1, -2), (2, -1)]);
        assert_eq!(
            model.channels()[0].corrections()[0].exponent().to_bits(),
            21.352_267_f64.to_bits()
        );
    }

    /// What the native model cannot hold is refused with the element named:
    /// lanthanide-style g projectors, spin-orbit terms, unsupported powers,
    /// malformed shapes.
    #[test]
    fn potentials_the_format_cannot_carry_are_refused_by_element() {
        let g_projector = ecp_element((0..=5).map(|l| potential(l, 2, "1.0", "1.0")).collect(), 28);
        let error = ecp_model(60, &g_projector).unwrap_err().to_string();
        assert!(
            error.contains("element 60") && error.contains("l = 4"),
            "{error}"
        );
        let mut spin_orbit = potential(1, 2, "1.0", "1.0");
        spin_orbit["ecp_type"] = serde_json::json!("spinorbit_ecp");
        let block = ecp_element(vec![potential(2, 2, "1.0", "1.0"), spin_orbit], 28);
        assert!(
            ecp_model(53, &block)
                .unwrap_err()
                .to_string()
                .contains("spin")
        );
        for bad_block in [
            ecp_element(
                vec![potential(1, 5, "1.0", "1.0"), potential(0, 2, "1.0", "1.0")],
                28,
            ),
            ecp_element(
                vec![potential(1, 2, "1.0", "1.0"), potential(1, 2, "1.0", "1.0")],
                28,
            ),
            ecp_element(vec![potential(1, 2, "-1.0", "1.0")], 28),
            ecp_element(vec![potential(1, 2, "1.0", "1.0")], 27),
            ecp_element(vec![], 28),
        ] {
            let error = ecp_model(53, &bad_block).unwrap_err().to_string();
            assert!(error.contains("element 53"), "{error}");
        }
    }

    #[test]
    fn with_ecp_out_an_all_electron_element_is_refused_and_without_it_an_ecp_element_is() {
        let ecp = ecp_element(vec![potential(1, 2, "1.0", "1.0")], 10);
        let tagged = |mut block: Value| {
            block["electron_shells"][0]["function_type"] = serde_json::json!("gto");
            block
        };
        let json = |block: &Value| {
            serde_json::json!({"name": "def2-SVP", "version": "1", "revision_date": "2018-09-07",
                               "elements": {"1": tagged(all_electron()), "17": tagged(block.clone())}})
        };
        let mut args = Args {
            input: PathBuf::new(),
            output: PathBuf::new(),
            retrieved: "2026-10-25".into(),
            citation: "x".into(),
            elements: None,
            ecp: None,
        };
        assert!(convert(&json(&ecp), &args).is_err());
        args.elements = Some(vec![(1, 1)]);
        assert!(convert(&json(&ecp), &args).unwrap().1.is_empty());
        args.ecp = Some(EcpArgs {
            output: PathBuf::new(),
            name: "def2-ECP".into(),
            citation: "y".into(),
            license: "BSD-3-Clause".into(),
        });
        let error = convert(&json(&ecp), &args).unwrap_err().to_string();
        assert!(error.contains("element 1 is all-electron"), "{error}");
        args.elements = None;
        assert!(convert(&json(&ecp), &args).is_err());
        args.elements = Some(vec![(17, 17)]);
        let (file, models) = convert(&json(&ecp), &args).unwrap();
        assert_eq!(file.covered_elements(), [17]);
        assert_eq!(models.len(), 1);
    }

    #[test]
    fn a_non_integer_angular_momentum_is_refused_not_dropped() {
        for momenta in [
            serde_json::json!([0, "1"]),
            serde_json::json!([0, 1.0]),
            serde_json::json!([0, 4_294_967_296_u64]),
        ] {
            let block = serde_json::json!({"electron_shells": [{
                "angular_momentum": momenta,
                "exponents": ["1.0"],
                "coefficients": [["1.0"], ["1.0"]]
            }]});
            let error = element_block(6, &block).expect_err("the block must be refused");
            assert!(error.to_string().contains("`angular_momentum` holds"));
        }
    }
}

//! The native basis-set file format (`.qbas`) and its parser.
//!
//! # Why a native format at all
//!
//! Basis sets are the one input a user almost never inspects and always trusts.
//! A wrong exponent does not crash; it produces a converged energy that is
//! wrong by an amount nobody can distinguish from a method error. So the file
//! format's job is not convenience — it is *making corruption impossible to
//! miss*. Every decision below follows from that.
//!
//! # The format, by example
//!
//! ```text
//! # Comments are lines whose first non-blank character is '#'.
//! format            qemicore-basis/0.2
//! name              STO-3G
//! harmonic          cartesian
//! upstream          Basis Set Exchange
//! upstream_version  1.dev, retrieved 2026-01-01
//! citation          doi:10.1063/1.1672392
//! content_hash      blake3:0f1e...  (64 lowercase hex)
//!
//! element H 1
//!   shell s 3
//!             3.42525091          0.15432897
//!             0.62391373          0.53532814
//!              0.1688554          0.44463454
//! ```
//!
//! A header of `key value` lines, then one block per element, then one block
//! per shell holding exactly the declared number of `exponent coefficient`
//! rows. Indentation is decorative; the parser ignores it.
//!
//! # Decisions, and what each one buys
//!
//! **Line-oriented text, not TOML or JSON.** A basis set is a table; TOML's
//! array-of-tables encoding of a 4000-line def2 basis is unreadable and
//! undiffable, and JSON cannot carry comments at all. More importantly, a
//! hand-written parser is the only way every error can name a *line*, and it
//! keeps a third-party number parser out of the trust chain for the most
//! safety-critical data in the repository. The cost is this module; the
//! alternative cost is a new dependency that formats floats its own way.
//!
//! **The hash covers the parsed content, not the file bytes.** Hashing bytes
//! would make identity depend on whitespace, comments and line endings — a
//! Windows checkout with CRLF would fail verification on a file nobody
//! touched, and the first person to hit that would learn to bypass the check.
//! Hashing the parsed numbers through [`qemicore_common::hash::content_hash`]
//! means reformatting is free, adding a comment is free, and changing a single
//! digit is fatal. That is exactly the sensitivity we want.
//!
//! **Provenance is inside the hash.** Name, upstream, upstream version and
//! citation hash together with the numbers, so relabelling STO-3G data as
//! def2-SVP changes the identity. The price is that fixing a typo in a
//! citation requires re-stamping the file; that is a deliberate, visible act,
//! and the mismatch error prints the value to paste.
//!
//! **The harmonic convention is recorded, and it is a property of the file.**
//! A basis set is *defined* against either Cartesian or spherical (pure)
//! angular functions, and above `l = 1` the two are different function spaces —
//! six Cartesian d functions span an extra `r²`-like s function that five pure
//! d functions do not. Running cc-pVDZ, which is published as spherical, in
//! Cartesian d gives a converged energy below every reference value, with
//! nothing anywhere to say why. The exponents and coefficients are identical in
//! both conventions, which is exactly what makes the mistake invisible in the
//! data; only a recorded flag can catch it.
//!
//! This reverses an earlier instruction in `data/basis/manifest.toml`, which
//! told converter authors that the choice "belongs to the integral layer, do
//! not try to encode it here". That was wrong in a way worth naming: the
//! integral layer can *implement* either convention, but only the source can
//! say which one the numbers were fitted for, and a fact that only the source
//! knows has to travel in the file.
//!
//! One key for the whole file rather than a flag per shell, because that is how
//! basis sets are published — cc-pVDZ is spherical throughout, 6-31G* Cartesian
//! throughout — and a per-shell flag would make `s` and `p` shells, where the
//! two conventions coincide exactly, carry a distinction without a difference
//! and hash to different identities for the same basis. Mixed conventions
//! within one basis (6d with 5f) exist in the wild and are *not* representable
//! here; that is what [`FORMAT_VERSION`] is for.
//!
//! **Shared-exponent SP shells are written as two shells.** STO-3G's 2s and 2p
//! share exponents but not coefficients. Fusing them would need a shell type
//! with two coefficient columns, and every consumer would have to know about
//! it; the sharing is an integral-engine optimization, not a data model. This
//! matches the decision already recorded in [`crate::library`].
//!
//! **Elements carry both symbol and atomic number.** The redundancy is the
//! point: they are cross-checked on parse, so a transcription slip that moves
//! oxygen's exponents under nitrogen's symbol is caught. The atomic number is
//! authoritative, which is what lets a file cover elements this build cannot
//! yet compute on — parsing is a question of syntax, support is a question of
//! capability, and they fail at different layers.
//!
//! # Traps for whoever writes a converter
//!
//! - Fortran-style exponents (`1.0D+03`) are **rejected**: Rust's float parser
//!   does not accept `D`, and silently mapping it would mean accepting a
//!   dialect we never tested. Translate `D` to `E` in the converter.
//! - `inf` and `nan` parse successfully as floats and are rejected explicitly
//!   here. Without that check a truncated download becomes a basis set.
//! - Numbers are written with Rust's shortest round-tripping representation, so
//!   text → `f64` → text is bitwise stable. Do not "tidy" the digits.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use qemicore_common::hash::{ContentHash, content_hash};
use qemicore_common::{QError, Result};
use serde::Serialize;

/// Value of the `format` header key this parser implements.
///
/// A file naming any other version is refused rather than parsed on a guess: a
/// future version might reinterpret a column, and reading it under the old
/// rules would be silent corruption of exactly the kind this module exists to
/// prevent.
pub const FORMAT_VERSION: &str = "qemicore-basis/0.2";

/// Schema version mixed into the content hash.
///
/// Separate from [`FORMAT_VERSION`] because the two can move independently: a
/// purely cosmetic change to the text format leaves identities intact, while a
/// change to *what* is hashed must invalidate every recorded hash. It lives
/// here rather than in `qemicore_common::schema::version` only because that
/// file belongs to the job/result schemas; move it there when the two families
/// are unified.
pub const HASH_SCHEMA: &str = "basis-file/0.2";

/// Prefix on the recorded hash, naming the algorithm.
///
/// Recorded rather than assumed so that changing the hash function is a visible
/// file change instead of a silent reinterpretation of 64 hex characters.
pub const HASH_PREFIX: &str = "blake3:";

/// Spectroscopic shell letters, indexed by angular momentum.
///
/// Stops at `i` (l = 6) deliberately. The conventional sequence continues `k`,
/// `l`, `m` — skipping `j` — and that skip is exactly the kind of detail worth
/// getting from a source rather than from memory. Nothing in this workspace
/// uses l > 6, so the sequence is refused past the point where it is certain.
const SHELL_LETTERS: [char; 7] = ['s', 'p', 'd', 'f', 'g', 'h', 'i'];

/// Header keys, in render order. Every one is required.
///
/// There are no optional keys: a basis file with no citation is a basis file
/// nobody can trace, and accepting one makes it the norm.
const HEADER_KEYS: [&str; 7] = [
    "format",
    "name",
    "harmonic",
    "upstream",
    "upstream_version",
    "citation",
    "content_hash",
];

/// Which angular functions a basis set was fitted against.
///
/// Above `l = 1` these are different function spaces, not different spellings of
/// one: the six Cartesian `d` monomials span the five pure `d` harmonics *plus*
/// an `r²`-shaped s function. A basis published as spherical, run in Cartesian,
/// therefore has a slightly larger space than its authors fitted, converges, and
/// lands below every published reference — the exact silent-wrong-number failure
/// this format exists to make impossible. At `l ≤ 1` the two coincide exactly
/// (one s function, three p functions either way), which is why every basis set
/// this build can currently *compute* with is unaffected by the distinction and
/// why it has gone unrecorded until now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Harmonic {
    /// Cartesian monomials: `(l+1)(l+2)/2` functions per shell.
    ///
    /// The convention for the Pople family (STO-3G, 6-31G, 6-31G*), which is
    /// what "6d" means in those basis sets' names.
    Cartesian,
    /// Real solid harmonics: `2l+1` functions per shell.
    ///
    /// The convention for the correlation-consistent (cc-pVxZ) and Karlsruhe
    /// (def2-\*) families, and for essentially everything published since.
    Spherical,
}

impl Harmonic {
    /// The word as it appears in a file.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cartesian => "cartesian",
            Self::Spherical => "spherical",
        }
    }

    /// Parse the file spelling. Case-sensitive, like every other token here.
    ///
    /// Deliberately not `FromStr`: that trait's `Err` would have to be a type,
    /// and the only useful error here is the one [`parse_unverified`] builds,
    /// which needs the file name and cannot be reached from a trait impl.
    #[must_use]
    pub fn from_word(text: &str) -> Option<Self> {
        match text {
            "cartesian" => Some(Self::Cartesian),
            "spherical" => Some(Self::Spherical),
            _ => None,
        }
    }
}

/// Where a basis file came from, and what it hashed to when it was written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Provenance {
    /// Upstream project or publication the data was taken from.
    pub upstream: String,
    /// Upstream version or retrieval date — whatever identifies *which* copy.
    pub upstream_version: String,
    /// Citation for the basis set itself, ideally a DOI.
    pub citation: String,
    /// The hash recorded in the file, including the [`HASH_PREFIX`].
    pub recorded_hash: String,
}

/// One shell: an angular momentum and a contraction over primitives.
///
/// Coefficients are the published values, defined against *normalized*
/// primitives; [`crate::shell::Shell::new`] applies normalization. Storing
/// pre-normalized coefficients in the file would make it unreviewable against
/// the upstream table.
#[derive(Debug, Clone, PartialEq)]
pub struct ShellSpec {
    /// Angular momentum: 0 = s, 1 = p, ...
    pub l: u32,
    /// Primitive exponents, in Bohr^-2.
    pub exponents: Vec<f64>,
    /// Raw contraction coefficients, one per exponent.
    pub coefficients: Vec<f64>,
}

/// Every shell of one element, in the order the file lists them.
///
/// Shell order is significant — it fixes basis-function ordering and therefore
/// every matrix index downstream — so it is preserved exactly and hashed in
/// order.
#[derive(Debug, Clone, PartialEq)]
pub struct ElementBlock {
    /// Element symbol, normalized to `He` casing.
    pub symbol: String,
    /// Atomic number. Authoritative; the symbol is a cross-check.
    pub z: u32,
    /// Shells, in file order.
    pub shells: Vec<ShellSpec>,
}

/// A parsed basis file.
///
/// Obtained from [`parse_unverified`], which does *not* check the content hash.
/// Prefer [`crate::loader::load_path`] or [`crate::loader::load_str`], which
/// verify before returning.
#[derive(Debug, Clone, PartialEq)]
pub struct BasisFile {
    /// Basis-set name as published, e.g. `STO-3G`.
    pub name: String,
    /// Which angular functions the coefficients were fitted against.
    ///
    /// Inside the content hash, so relabelling a spherical basis as Cartesian
    /// changes its identity rather than silently changing its answers.
    pub harmonic: Harmonic,
    /// Upstream identity and recorded hash.
    pub provenance: Provenance,
    /// Element blocks. [`parse_unverified`] returns them sorted by atomic
    /// number and unique in it, but nothing here *depends* on that: the hash,
    /// the renderer and the lookup all order by atomic number themselves.
    ///
    /// That is not defensive programming, it closes a real trap. A converter
    /// that assembles a [`BasisFile`] in whatever order its input arrived,
    /// stamps it, and renders it would otherwise produce a file that parses
    /// into a *differently ordered* vector and therefore hashes to something
    /// other than the stamp it just wrote — a corrupt file at first read, from
    /// code that did nothing wrong.
    ///
    /// Order of shells *within* a block is a different matter: it fixes
    /// basis-function ordering and is part of the identity.
    pub elements: Vec<ElementBlock>,
}

/// The projection of a [`BasisFile`] that the content hash is taken over.
///
/// Written as an explicit struct rather than by deriving `Serialize` on
/// [`BasisFile`] so that adding a field to the public type — a cache of
/// normalized coefficients, say — cannot silently invalidate every hash on
/// disk. Anything added here must be treated as a breaking change to
/// [`HASH_SCHEMA`]. Note that `recorded_hash` is absent, which is what makes
/// the hash well defined at all.
#[derive(Serialize)]
struct HashedBasis<'a> {
    name: &'a str,
    harmonic: &'a str,
    upstream: &'a str,
    upstream_version: &'a str,
    citation: &'a str,
    elements: Vec<HashedElement<'a>>,
}

#[derive(Serialize)]
struct HashedElement<'a> {
    symbol: &'a str,
    z: u32,
    shells: Vec<HashedShell<'a>>,
}

#[derive(Serialize)]
struct HashedShell<'a> {
    l: u32,
    exponents: &'a [f64],
    coefficients: &'a [f64],
}

impl BasisFile {
    /// Content hash of the basis data and its provenance.
    ///
    /// # Errors
    /// Returns [`QError::Internal`] if the canonical serialization fails, which
    /// it cannot for this shape.
    pub fn content_hash(&self) -> Result<ContentHash> {
        let hashed = HashedBasis {
            name: &self.name,
            harmonic: self.harmonic.as_str(),
            upstream: &self.provenance.upstream,
            upstream_version: &self.provenance.upstream_version,
            citation: &self.provenance.citation,
            elements: self
                .ordered_elements()
                .into_iter()
                .map(|e| HashedElement {
                    symbol: &e.symbol,
                    z: e.z,
                    shells: e
                        .shells
                        .iter()
                        .map(|s| HashedShell {
                            l: s.l,
                            exponents: &s.exponents,
                            coefficients: &s.coefficients,
                        })
                        .collect(),
                })
                .collect(),
        };
        content_hash(&hashed, HASH_SCHEMA)
    }

    /// The hash string as it must appear in the file.
    ///
    /// # Errors
    /// Propagates [`BasisFile::content_hash`].
    pub fn stamp(&self) -> Result<String> {
        Ok(format!("{HASH_PREFIX}{}", self.content_hash()?.to_hex()))
    }

    /// Check the recorded hash against the content.
    ///
    /// This is the one guard between a corrupted or edited basis file and a
    /// plausible wrong answer, so it is a hard failure with no override. The
    /// message carries the computed value: re-stamping an intentionally edited
    /// file is a copy-paste, which is deliberately easier than working around
    /// the check.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] if the hashes differ.
    pub fn verify(&self, source: &str) -> Result<()> {
        let computed = self.stamp()?;
        if computed != self.provenance.recorded_hash {
            return Err(QError::InvalidInput {
                field: "basis.file".into(),
                message: format!(
                    "{source}: content hash mismatch for basis {:?}: file records {}, \
                     content hashes to {computed}. The data and its recorded identity \
                     disagree, so the file is refused. If the edit was intended, \
                     replace the content_hash line with the computed value",
                    self.name, self.provenance.recorded_hash
                ),
            });
        }
        Ok(())
    }

    /// The block for atomic number `z`, if the file covers it.
    ///
    /// A linear scan rather than a binary search, because that would need the
    /// vector to be sorted and [`BasisFile::elements`] does not promise it. At
    /// 118 elements the difference is unmeasurable, and it is called once per
    /// atom per job.
    #[must_use]
    pub fn element(&self, z: u32) -> Option<&ElementBlock> {
        self.elements.iter().find(|e| e.z == z)
    }

    /// Elements covered, ascending.
    #[must_use]
    pub fn covered_elements(&self) -> Vec<u32> {
        let mut zs: Vec<u32> = self.elements.iter().map(|e| e.z).collect();
        zs.sort_unstable();
        zs
    }

    /// Element blocks by ascending atomic number.
    ///
    /// The single place the canonical order is decided, so the hash and the
    /// renderer cannot disagree about it. A stable sort keeps duplicate blocks
    /// — which [`parse_unverified`] refuses but an in-memory construction could
    /// hold — in their original order, matching what [`BasisFile::element`]
    /// would pick.
    fn ordered_elements(&self) -> Vec<&ElementBlock> {
        let mut ordered: Vec<&ElementBlock> = self.elements.iter().collect();
        ordered.sort_by_key(|e| e.z);
        ordered
    }
}

/// Parse a basis file **without** verifying its content hash.
///
/// Exposed under a name that says so because the unverified path exists only
/// for tooling that must read a file in order to stamp it. Every consumer that
/// intends to *compute* with the result wants [`crate::loader::load_str`].
///
/// `source` names the file in error messages; pass the path.
///
/// # Errors
/// Returns [`QError::Unsupported`] for an unknown format version, and
/// [`QError::InvalidInput`], quoting `source` and the line number, for every
/// other structural problem.
pub fn parse_unverified(source: &str, text: &str) -> Result<BasisFile> {
    let mut header: BTreeMap<String, String> = BTreeMap::new();
    let mut elements: Vec<ElementBlock> = Vec::new();
    let mut pending: Option<PendingShell> = None;
    let mut in_body = false;

    for (index, raw) in text.lines().enumerate() {
        let line_no = index + 1;
        let line = raw.trim();
        // A comment is a line that *starts* with '#'. A trailing '#' is not a
        // comment marker, because DOIs and URLs contain them and a citation
        // silently truncated at a '#' is a provenance record that lies.
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (keyword, rest) = split_first_word(line);

        match keyword {
            "element" => {
                close_shell(&mut pending, &mut elements, source, line_no)?;
                if !in_body {
                    check_header(&header, source)?;
                    in_body = true;
                }
                elements.push(parse_element(source, line_no, rest)?);
            }
            "shell" => {
                close_shell(&mut pending, &mut elements, source, line_no)?;
                if elements.is_empty() {
                    return Err(at(
                        source,
                        line_no,
                        "`shell` before any `element` block; every shell belongs to an element",
                    ));
                }
                pending = Some(parse_shell_header(source, line_no, rest)?);
            }
            _ if in_body => {
                let shell = pending.as_mut().ok_or_else(|| {
                    at(
                        source,
                        line_no,
                        format!(
                            "expected `element` or `shell`, found {keyword:?}; \
                             a primitive row may only follow a `shell` line"
                        ),
                    )
                })?;
                read_primitive_row(shell, source, line_no, line)?;
            }
            key => read_header_line(&mut header, source, line_no, key, rest)?,
        }
    }

    close_shell(
        &mut pending,
        &mut elements,
        source,
        text.lines().count() + 1,
    )?;
    if !in_body {
        // A file that never reached a body still has to account for its
        // header, or "no elements" would mask a missing citation.
        check_header(&header, source)?;
    }
    assemble(source, header, elements)
}

/// Turn a header map and the element blocks into a document, after the checks
/// that need the whole file in hand.
fn assemble(
    source: &str,
    mut header: BTreeMap<String, String>,
    mut elements: Vec<ElementBlock>,
) -> Result<BasisFile> {
    if elements.is_empty() {
        return Err(whole_file(source, "file declares no elements"));
    }
    for block in &elements {
        if block.shells.is_empty() {
            return Err(whole_file(
                source,
                format!(
                    "element {} has no shells; an element present but empty would \
                     silently produce a basis with no functions on that atom",
                    block.symbol
                ),
            ));
        }
    }

    // Sorting here — rather than requiring ascending order in the file — keeps
    // block order out of the file's identity, and a stable sort leaves any
    // duplicates adjacent for the check below.
    elements.sort_by_key(|e| e.z);
    if let Some(pair) = elements.windows(2).find(|w| w[0].z == w[1].z) {
        return Err(whole_file(
            source,
            format!(
                "element {} appears more than once; merging or last-wins would \
                 both be guesses about which block the author meant",
                pair[0].symbol
            ),
        ));
    }

    // Every key is present — `check_header` ran before the first element block.
    // Removing rather than cloning also means a key can only be consumed once,
    // so a copy-paste in the struct literal below would show up as an empty
    // field rather than as a duplicated value.
    let mut take = |key: &str| header.remove(key).unwrap_or_default();
    let version = take("format");
    if version != FORMAT_VERSION {
        return Err(QError::Unsupported {
            what: format!("basis file format {version:?} in {source}"),
            hint: Some(format!(
                "this build reads {FORMAT_VERSION}; a newer format may assign \
                 different meaning to the same columns, so it is refused rather \
                 than guessed at"
            )),
        });
    }
    let recorded_hash = take("content_hash");
    check_hash_syntax(source, &recorded_hash)?;

    let harmonic_text = take("harmonic");
    let harmonic = Harmonic::from_word(&harmonic_text).ok_or_else(|| {
        whole_file(
            source,
            format!(
                "harmonic {harmonic_text:?} is neither \"cartesian\" nor \
                 \"spherical\"; the two are different function spaces above \
                 l = 1 and a basis run in the wrong one converges to a wrong \
                 energy with no other symptom, so there is no default"
            ),
        )
    })?;

    Ok(BasisFile {
        name: take("name"),
        harmonic,
        provenance: Provenance {
            upstream: take("upstream"),
            upstream_version: take("upstream_version"),
            citation: take("citation"),
            recorded_hash,
        },
        elements,
    })
}

/// One `key value` line of the header.
fn read_header_line(
    header: &mut BTreeMap<String, String>,
    source: &str,
    line: usize,
    key: &str,
    value: &str,
) -> Result<()> {
    if !HEADER_KEYS.contains(&key) {
        return Err(at(
            source,
            line,
            format!(
                "unknown header key {key:?}; expected one of {}",
                HEADER_KEYS.join(", ")
            ),
        ));
    }
    if value.is_empty() {
        return Err(at(source, line, format!("header key {key:?} has no value")));
    }
    if header.insert(key.to_string(), value.to_string()).is_some() {
        // Last-wins would let an appended line quietly override a citation or a
        // hash, which is the whole attack surface of a provenance header.
        return Err(at(source, line, format!("duplicate header key {key:?}")));
    }
    Ok(())
}

/// One `exponent coefficient` row of an open shell.
fn read_primitive_row(
    shell: &mut PendingShell,
    source: &str,
    line: usize,
    text: &str,
) -> Result<()> {
    if shell.exponents.len() == shell.declared {
        return Err(at(
            source,
            line,
            format!(
                "shell declared on line {} has all {} primitives already; this row is extra",
                shell.line, shell.declared
            ),
        ));
    }
    let (exponent, coefficient) = parse_primitive(source, line, text)?;
    shell.exponents.push(exponent);
    shell.coefficients.push(coefficient);
    Ok(())
}

/// Render a basis file in canonical form.
///
/// Round-trips: `parse_unverified(render(f)) == f`, bitwise on every float,
/// because floats are written with Rust's shortest round-tripping
/// representation. This is the intended way to produce a `.qbas` file — write a
/// converter that builds a [`BasisFile`], render it, and paste the hash from
/// [`BasisFile::stamp`] — rather than formatting the text by hand.
///
/// Comments are not preserved: they are not part of the document, only of the
/// file.
#[must_use]
pub fn render(file: &BasisFile) -> String {
    let mut out = String::new();
    let width = HEADER_KEYS.iter().map(|k| k.len()).max().unwrap_or(0) + 2;
    let mut header = |key: &str, value: &str| {
        let _ = writeln!(out, "{key:<width$}{value}");
    };
    header("format", FORMAT_VERSION);
    header("name", &file.name);
    header("harmonic", file.harmonic.as_str());
    header("upstream", &file.provenance.upstream);
    header("upstream_version", &file.provenance.upstream_version);
    header("citation", &file.provenance.citation);
    header("content_hash", &file.provenance.recorded_hash);

    for block in file.ordered_elements() {
        let _ = writeln!(out, "\nelement {} {}", block.symbol, block.z);
        for shell in &block.shells {
            let letter = SHELL_LETTERS
                .get(shell.l as usize)
                .copied()
                // Only reachable for a shell built in memory with l > 6, which
                // `parse_unverified` cannot produce; `?` keeps the number
                // visible instead of panicking.
                .map_or_else(|| format!("l={}?", shell.l), String::from);
            let _ = writeln!(out, "  shell {letter} {}", shell.exponents.len());
            for (e, c) in shell.exponents.iter().zip(&shell.coefficients) {
                let _ = writeln!(out, "    {e:>18}  {c:>18}");
            }
        }
    }
    out
}

/// A shell whose header has been read and whose rows are still arriving.
struct PendingShell {
    line: usize,
    l: u32,
    declared: usize,
    exponents: Vec<f64>,
    coefficients: Vec<f64>,
}

/// Attach a finished shell to the element it belongs to.
///
/// `line` is where the shell *ended* — the directive that closed it, or one
/// past the last line of the file — which is what makes the "declared 3, found
/// 2" message point somewhere useful.
fn close_shell(
    pending: &mut Option<PendingShell>,
    elements: &mut [ElementBlock],
    source: &str,
    line: usize,
) -> Result<()> {
    let Some(shell) = pending.take() else {
        return Ok(());
    };
    if shell.exponents.len() != shell.declared {
        return Err(at(
            source,
            line,
            format!(
                "shell declared on line {} promised {} primitives but {} rows follow",
                shell.line,
                shell.declared,
                shell.exponents.len()
            ),
        ));
    }
    let block = elements
        .last_mut()
        .ok_or_else(|| at(source, shell.line, "shell outside any element block"))?;
    block.shells.push(ShellSpec {
        l: shell.l,
        exponents: shell.exponents,
        coefficients: shell.coefficients,
    });
    Ok(())
}

/// `element Ne 10`.
fn parse_element(source: &str, line: usize, rest: &str) -> Result<ElementBlock> {
    let mut parts = rest.split_whitespace();
    let (Some(symbol), Some(z_text), None) = (parts.next(), parts.next(), parts.next()) else {
        return Err(at(
            source,
            line,
            format!("expected `element <symbol> <atomic-number>`, found {rest:?}"),
        ));
    };
    let z: u32 = z_text.parse().map_err(|_| {
        at(
            source,
            line,
            format!("atomic number {z_text:?} is not an integer"),
        )
    })?;
    if z == 0 || z > 118 {
        return Err(at(
            source,
            line,
            format!("atomic number {z} is outside 1-118"),
        ));
    }
    let symbol = normalize_symbol(symbol);
    // Cross-check against the element table where it reaches. Outside that
    // range the atomic number stands alone: a basis file may legitimately cover
    // elements this build cannot yet compute on, and refusing to *parse* it
    // would make vendoring a full-periodic-table basis impossible until the
    // element table caught up. Capability is checked later, at instantiation.
    if let Ok(expected) = qemicore_mol::element::symbol(z)
        && expected != symbol
    {
        return Err(at(
            source,
            line,
            format!("symbol {symbol:?} does not match atomic number {z} (that is {expected})"),
        ));
    }
    Ok(ElementBlock {
        symbol,
        z,
        shells: Vec::new(),
    })
}

/// `shell s 3`.
fn parse_shell_header(source: &str, line: usize, rest: &str) -> Result<PendingShell> {
    let mut parts = rest.split_whitespace();
    let (Some(letter), Some(count_text), None) = (parts.next(), parts.next(), parts.next()) else {
        return Err(at(
            source,
            line,
            format!("expected `shell <letter> <n-primitives>`, found {rest:?}"),
        ));
    };
    let l = angular_momentum(letter).ok_or_else(|| {
        at(
            source,
            line,
            format!(
                "unknown shell letter {letter:?}; this build reads {} \
                 (the conventional sequence continues k, l, m — skipping j — \
                 and is not implemented until something needs it)",
                SHELL_LETTERS.iter().collect::<String>()
            ),
        )
    })?;
    let declared: usize = count_text.parse().map_err(|_| {
        at(
            source,
            line,
            format!("primitive count {count_text:?} is not an integer"),
        )
    })?;
    if declared == 0 {
        return Err(at(
            source,
            line,
            "a shell with zero primitives is not a shell",
        ));
    }
    Ok(PendingShell {
        line,
        l,
        declared,
        // Counts are untrusted input, not an allocation request. Grow only
        // for primitive rows actually present; close_shell checks the count.
        exponents: Vec::new(),
        coefficients: Vec::new(),
    })
}

/// `  3.42525091  0.15432897`.
fn parse_primitive(source: &str, line: usize, text: &str) -> Result<(f64, f64)> {
    let mut parts = text.split_whitespace();
    let (Some(e_text), Some(c_text), None) = (parts.next(), parts.next(), parts.next()) else {
        return Err(at(
            source,
            line,
            format!("expected `<exponent> <coefficient>`, found {text:?}"),
        ));
    };
    let exponent = parse_float(source, line, "exponent", e_text)?;
    let coefficient = parse_float(source, line, "coefficient", c_text)?;
    if exponent <= 0.0 {
        return Err(at(
            source,
            line,
            format!(
                "exponent {exponent} must be positive; a Gaussian with a \
                     non-positive exponent does not decay and every integral over it diverges"
            ),
        ));
    }
    Ok((exponent, coefficient))
}

fn parse_float(source: &str, line: usize, what: &str, text: &str) -> Result<f64> {
    let value: f64 = text.parse().map_err(|_| {
        at(
            source,
            line,
            format!(
                "{what} {text:?} is not a number\
                 {}",
                if text.contains(['d', 'D']) {
                    " (Fortran `D` exponents are not accepted; translate D to E)"
                } else {
                    ""
                }
            ),
        )
    })?;
    // `"inf"` and `"nan"` parse happily. A truncated or corrupted download that
    // produced either would otherwise become a basis set.
    if !value.is_finite() {
        return Err(at(source, line, format!("{what} {text:?} is not finite")));
    }
    Ok(value)
}

/// Every required key present, before the first element block.
fn check_header(header: &BTreeMap<String, String>, source: &str) -> Result<()> {
    let missing: Vec<&str> = HEADER_KEYS
        .iter()
        .copied()
        .filter(|k| !header.contains_key(*k))
        .collect();
    if !missing.is_empty() {
        return Err(whole_file(
            source,
            format!("missing required header key(s): {}", missing.join(", ")),
        ));
    }
    Ok(())
}

/// The recorded hash must be syntactically a hash before it is compared to one.
///
/// Without this, `content_hash blake3:TODO` would fail verification with a
/// confusing mismatch message instead of saying that the file was never
/// stamped.
fn check_hash_syntax(source: &str, recorded: &str) -> Result<()> {
    let Some(hex) = recorded.strip_prefix(HASH_PREFIX) else {
        return Err(whole_file(
            source,
            format!("content_hash {recorded:?} does not start with {HASH_PREFIX:?}"),
        ));
    };
    // Lowercase only, so that two spellings of the same hash cannot both be
    // "the" recorded value.
    if hex.len() != 64 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(whole_file(
            source,
            format!("content_hash {recorded:?} is not 64 lowercase hex characters"),
        ));
    }
    Ok(())
}

fn angular_momentum(letter: &str) -> Option<u32> {
    let mut chars = letter.chars();
    let (Some(c), None) = (chars.next(), chars.next()) else {
        return None;
    };
    let c = c.to_ascii_lowercase();
    SHELL_LETTERS
        .iter()
        .position(|l| *l == c)
        .and_then(|i| u32::try_from(i).ok())
}

/// `"he"`, `"HE"` and `"He"` all become `"He"`.
fn normalize_symbol(symbol: &str) -> String {
    let mut chars = symbol.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + &chars.as_str().to_lowercase(),
        None => String::new(),
    }
}

fn split_first_word(line: &str) -> (&str, &str) {
    match line.split_once(char::is_whitespace) {
        Some((first, rest)) => (first, rest.trim()),
        None => (line, ""),
    }
}

/// An error naming the file and the line.
fn at(source: &str, line: usize, message: impl std::fmt::Display) -> QError {
    QError::InvalidInput {
        field: "basis.file".into(),
        message: format!("{source}:{line}: {message}"),
    }
}

/// An error about the file as a whole, where no single line is at fault.
fn whole_file(source: &str, message: impl std::fmt::Display) -> QError {
    QError::InvalidInput {
        field: "basis.file".into(),
        message: format!("{source}: {message}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal but complete file: two elements, one with two shells, one
    /// coefficient negative.
    const SAMPLE: &str = "\
# a comment
format            qemicore-basis/0.2
name              TEST-1G
harmonic          cartesian
upstream          hand-written test fixture
upstream_version  n/a
citation          none
content_hash      blake3:0000000000000000000000000000000000000000000000000000000000000000

element H 1
  shell s 1
    1.25  1.0

element Li 3
  shell s 2
    16.0   0.15
     2.5   0.53
  shell p 2
     0.6  -0.25
     0.15  0.7
";

    fn sample() -> BasisFile {
        parse_unverified("sample.qbas", SAMPLE).expect("sample parses")
    }

    /// Replace one line of [`SAMPLE`], selected by a substring, to build a
    /// mutant. Panics if the substring is absent, so a test cannot silently
    /// mutate nothing — the failure mode that makes negative controls fake.
    fn mutate(needle: &str, replacement: &str) -> String {
        assert!(SAMPLE.contains(needle), "fixture drift: {needle:?} absent");
        SAMPLE.replacen(needle, replacement, 1)
    }

    #[test]
    fn declared_primitive_counts_do_not_control_allocation() {
        let header = format!("s {}", usize::MAX);
        let shell = parse_shell_header("untrusted", 1, &header).unwrap();
        assert_eq!(shell.exponents.capacity(), 0);
        assert_eq!(shell.coefficients.capacity(), 0);
        let text = mutate("shell s 1", &format!("shell {header}"));
        assert!(parse_unverified("untrusted", &text).is_err());
    }

    #[test]
    fn parses_the_shape_of_the_document() {
        let file = sample();
        assert_eq!(file.name, "TEST-1G");
        assert_eq!(file.provenance.upstream, "hand-written test fixture");
        assert_eq!(file.covered_elements(), vec![1, 3]);
        let li = file.element(3).expect("Li present");
        assert_eq!(li.shells.len(), 2);
        assert_eq!(li.shells[0].l, 0);
        assert_eq!(li.shells[1].l, 1);
        // Bitwise: the file says -0.25 and the parser must not have rounded it,
        // and the sign is what a second-row 2s contraction lives or dies by.
        assert_eq!(
            li.shells[1].coefficients[0].to_bits(),
            (-0.25_f64).to_bits()
        );
        assert!(file.element(2).is_none(), "He is not in this file");
    }

    /// Render → parse must return the identical document, floats included.
    /// This is what makes `render` usable as the canonicalizer that produces
    /// vendored files: if it lost a digit, the file it wrote would not hash to
    /// the value it printed.
    #[test]
    fn render_round_trips_exactly() {
        let file = sample();
        let text = render(&file);
        let back = parse_unverified("rendered", &text).expect("rendered text parses");
        assert_eq!(file, back);
        for (a, b) in file.elements.iter().zip(&back.elements) {
            for (sa, sb) in a.shells.iter().zip(&b.shells) {
                for (x, y) in sa.exponents.iter().zip(&sb.exponents) {
                    assert_eq!(x.to_bits(), y.to_bits(), "exponent lost bits in round trip");
                }
                for (x, y) in sa.coefficients.iter().zip(&sb.coefficients) {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "coefficient lost bits in round trip"
                    );
                }
            }
        }
    }

    /// Identity must be insensitive to layout and comments — otherwise a CRLF
    /// checkout or an added note would fail verification on data nobody
    /// touched, and people would learn to bypass the check.
    #[test]
    fn formatting_does_not_change_identity() {
        let original = sample().content_hash().expect("hash");
        let reflowed = SAMPLE
            .replace('\n', "\r\n")
            .replace("  shell", "\t\t\t# note\n\t\t\tshell")
            .replace("    1.25  1.0", "        1.25        1.0");
        let reflowed = parse_unverified("reflowed", &reflowed).expect("reflowed parses");
        assert_eq!(reflowed.content_hash().expect("hash"), original);
    }

    /// ...and the same test would be worthless without this one: the hash must
    /// be sensitive to the last representable digit of any number in the file,
    /// and to every provenance field.
    ///
    /// The float replacements are one ulp away from the originals, which is the
    /// smallest change the format can express at all — anything coarser would
    /// leave room for a corruption the hash cannot see.
    #[test]
    fn a_single_digit_changes_identity() {
        let original = sample().content_hash().expect("hash");
        for (needle, replacement) in [
            ("1.25  1.0", "1.2500000000000002  1.0"),
            ("1.25  1.0", "1.25  1.0000000000000002"),
            ("0.15  0.7", "0.15  0.7000000000000002"),
            ("element Li 3", "element Be 4"),
            ("name              TEST-1G", "name              TEST-2G"),
            ("citation          none", "citation          doi:10.0/x"),
            ("upstream          hand", "upstream          Hand"),
            ("upstream_version  n/a", "upstream_version  1.0"),
            ("shell p 2", "shell d 2"),
        ] {
            let mutant = parse_unverified("mutant", &mutate(needle, replacement))
                .unwrap_or_else(|e| panic!("{needle:?} -> {replacement:?} must still parse: {e}"));
            assert_ne!(
                mutant.content_hash().expect("hash"),
                original,
                "{needle:?} -> {replacement:?} did not change the identity"
            );
        }
    }

    /// Shell order inside an element is significant (it fixes AO indexing);
    /// element block order is not (lookup is by atomic number).
    ///
    /// The element half is not cosmetic. It is asserted on an *in-memory*
    /// reordering, not on a reordered file, because that is the case that
    /// bites: a converter builds a `BasisFile` in input order, stamps it, and
    /// renders it; the rendered file parses back in sorted order. If the hash
    /// depended on vector order, the file would fail verification on its first
    /// read. It failed exactly that way when written.
    #[test]
    fn shell_order_matters_and_element_order_does_not() {
        let mut swapped = sample();
        swapped.elements.swap(0, 1);
        assert_eq!(
            swapped.content_hash().expect("hash"),
            sample().content_hash().expect("hash"),
            "identity must not depend on the order blocks happen to sit in"
        );
        assert_eq!(
            render(&swapped),
            render(&sample()),
            "and neither must the rendered text"
        );

        let mut reordered = sample();
        reordered.elements[1].shells.swap(0, 1);
        assert_ne!(
            reordered.content_hash().expect("hash"),
            sample().content_hash().expect("hash"),
            "shell order fixes basis-function order and must be part of identity"
        );
    }

    /// Assert that each mutation of the fixture is refused with the given error
    /// code and a message containing every listed fragment.
    ///
    /// The fragments always include the line number where one applies: a parser
    /// that says only "invalid basis file" teaches people to give up on
    /// vendoring, and hand-edited unverified data is what comes next.
    fn assert_refused(cases: &[(String, &str, &[&str])]) {
        for (text, code, fragments) in cases {
            let err = parse_unverified("t.qbas", text)
                .err()
                .unwrap_or_else(|| panic!("must be refused:\n{text}"));
            assert_eq!(err.code(), *code, "{err}");
            let message = err.to_string();
            for fragment in *fragments {
                assert!(
                    message.contains(fragment),
                    "message must mention {fragment:?}: {message}"
                );
            }
        }
    }

    /// Header problems: a missing, misspelled, empty, duplicated or
    /// unreadable-version key.
    #[test]
    fn malformed_headers_name_the_problem() {
        assert_refused(&[
            (
                mutate("citation          none\n", ""),
                "INVALID_INPUT",
                &["missing", "citation"],
            ),
            (
                mutate("citation ", "citatoin "),
                "INVALID_INPUT",
                &[":7:", "citatoin"],
            ),
            (
                mutate("name              TEST-1G", "name"),
                "INVALID_INPUT",
                // `name` sits above the new `harmonic` line, so this is one of
                // the two assertions the fixture change did *not* move.
                &[":3:", "no value"],
            ),
            (
                mutate("upstream          hand", "citation          hand"),
                "INVALID_INPUT",
                &["duplicate", "citation"],
            ),
            (
                mutate(
                    "format            qemicore-basis/0.2",
                    "format            qbas/9.9",
                ),
                "UNSUPPORTED",
                &["qbas/9.9", FORMAT_VERSION],
            ),
            (
                mutate(
                    "blake3:0000000000000000000000000000000000000000000000000000000000000000",
                    "blake3:TODO",
                ),
                "INVALID_INPUT",
                &["64 lowercase hex"],
            ),
            (
                mutate(
                    "blake3:0000000000000000000000000000000000000000000000000000000000000000",
                    "0000000000000000000000000000000000000000000000000000000000000000",
                ),
                "INVALID_INPUT",
                &["does not start with", "blake3:"],
            ),
        ]);
    }

    /// Body problems: a bad shell letter, a miscounted contraction, a number
    /// that is not one, and every way an element block can be malformed.
    #[test]
    fn malformed_bodies_name_the_problem() {
        assert_refused(&[
            (
                mutate("shell p 2", "shell x 2"),
                "INVALID_INPUT",
                &[":18:", "\"x\""],
            ),
            (
                mutate("shell s 2", "shell s 3"),
                "INVALID_INPUT",
                &["line 15 promised 3", "2 rows"],
            ),
            (
                mutate("shell s 2", "shell s 1"),
                "INVALID_INPUT",
                &[":17:", "extra"],
            ),
            (
                mutate("     2.5   0.53", "     2.5D0 0.53"),
                "INVALID_INPUT",
                &[":17:", "Fortran", "D to E"],
            ),
            (
                mutate("     2.5   0.53", "     inf   0.53"),
                "INVALID_INPUT",
                &[":17:", "not finite"],
            ),
            (
                mutate("     2.5   0.53", "    -2.5   0.53"),
                "INVALID_INPUT",
                &[":17:", "must be positive"],
            ),
            (
                mutate("     2.5   0.53", "     2.5"),
                "INVALID_INPUT",
                &[":17:", "expected `<exponent> <coefficient>`"],
            ),
            (
                mutate("element Li 3", "element Li 4"),
                "INVALID_INPUT",
                &[":14:", "does not match", "Be"],
            ),
            (
                mutate("element Li 3", "element H 1"),
                "INVALID_INPUT",
                &["more than once"],
            ),
            (
                mutate("element Li 3", "element Li"),
                "INVALID_INPUT",
                &[":14:", "expected `element <symbol> <atomic-number>`"],
            ),
            (
                mutate("element Li 3", "element Uuu 0"),
                "INVALID_INPUT",
                &["outside 1-118"],
            ),
            (
                mutate("element H 1\n", ""),
                "INVALID_INPUT",
                &[":10:", "before any `element`"],
            ),
            (
                mutate("  shell s 1\n    1.25  1.0\n", ""),
                "INVALID_INPUT",
                &["H has no shells"],
            ),
        ]);
    }

    /// The positive control for the table above: the unmutated fixture parses.
    /// Without it, a parser that rejected everything would pass every case.
    #[test]
    fn the_fixture_itself_is_accepted() {
        parse_unverified("sample.qbas", SAMPLE).expect("unmutated fixture must parse");
    }

    /// A file with no elements is refused rather than yielding an empty basis
    /// that would silently produce a zero-function calculation.
    #[test]
    fn an_empty_file_is_refused() {
        let header_only = SAMPLE
            .split("\nelement")
            .next()
            .expect("header")
            .to_string();
        let err = parse_unverified("t.qbas", &header_only).expect_err("must be refused");
        assert!(err.to_string().contains("no elements"), "{err}");
    }

    /// `verify` must accept a correctly stamped file and refuse a tampered one.
    #[test]
    fn verify_accepts_a_stamped_file_and_refuses_a_tampered_one() {
        let mut file = sample();
        file.provenance.recorded_hash = file.stamp().expect("stamp");
        file.verify("t.qbas")
            .expect("a freshly stamped file verifies");

        // Flip one exponent by one ulp and keep the stamp.
        file.elements[0].shells[0].exponents[0] =
            f64::from_bits(file.elements[0].shells[0].exponents[0].to_bits() + 1);
        let err = file.verify("t.qbas").expect_err("one ulp must be fatal");
        assert_eq!(err.code(), "INVALID_INPUT");
        let message = err.to_string();
        assert!(message.contains("content hash mismatch"), "{message}");
        assert!(
            message.contains(&file.stamp().expect("stamp")),
            "the message must carry the computed hash so re-stamping is a paste: {message}"
        );
    }
}

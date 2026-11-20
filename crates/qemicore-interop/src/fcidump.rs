//! FCIDUMP: the Knowles–Handy integral file, read and written.
//!
//! # Conventions
//!
//! The file is a Fortran namelist `&FCI NORB=…,NELEC=…,MS2=…,ORBSYM=…,ISYM=…`
//! closed by `&END` or `/`, then one record per line, `value i j k l`, with
//! orbitals counted from one:
//!
//! | indices            | record                                   |
//! |--------------------|------------------------------------------|
//! | `i j k l`, all > 0 | two-electron integral `(ij\|kl)`          |
//! | `i j 0 0`          | one-electron integral `h_ij`             |
//! | `i 0 0 0`          | orbital energy `ε_i`                     |
//! | `0 0 0 0`          | core energy (nuclear repulsion and any frozen core) |
//!
//! The two-electron integrals are over real spatial orbitals in **chemists'
//! notation**, `(ij|kl) = ∫∫ φ_i(1) φ_j(1) r₁₂⁻¹ φ_k(2) φ_l(2)`, and a file
//! lists one member of each class of eight
//! `(ij|kl) = (ji|kl) = (ij|lk) = (ji|lk) = (kl|ij) = (lk|ij) = (kl|ji) = (lk|ji)`.
//! [`run`] expands every record into all eight slots of the flat array the
//! rest of the workspace reads, `two_body[((p·n + q)·n + r)·n + s] = (pq|rs)`
//! with orbitals counted from zero — the layout of
//! `qemicore_ops::jordan_wigner::hamiltonian` and of
//! `qemicore_corr::casci`, so a dump goes to either without a transpose. A
//! record that is absent is zero, which is what every writer means by
//! leaving it out.
//!
//! `MS2` is `2·S_z = N_α − N_β`, not the multiplicity.
//!
//! # What is refused
//!
//! A file that lists a symmetry-equivalent integral twice with two different
//! values has no single meaning and is refused; the same value twice is
//! accepted, and so are two values within [`DUPLICATE_TOLERANCE`] of each
//! other — rounding, which is what `PySCF`'s files carry — of which the first
//! is kept. A file with no core-energy record is refused: it is the last
//! line most writers emit, so its absence is what truncation looks like. The
//! unrestricted variants — `UHF=.TRUE.` in the header, or a second
//! `0 0 0 0` record, which is how that layout separates its spin blocks —
//! are refused by name, because read as one spin block they are a different
//! Hamiltonian. So are six-field records, which carry complex integrals with
//! four-fold symmetry.
//!
//! # Checked against published descriptions
//!
//! Read on 2026-10-14. The format has no specification beyond the paper that
//! introduced it; two programs document what they read and write:
//!
//! - **HANDE's manual**, "Generating integrals", section "FCIDUMP format"
//!   (`documentation/manual/integrals.rst` in the `hande-qmc/hande`
//!   repository): the `&FCI` namelist ended by `/` or by `&END`; the keys
//!   `NORB`, `NELEC`, `MS2`, `ORBSYM`, `UHF`, `ISYM`; a record
//!   `x i a j b` with all four indices zero for the core energy, `i` alone
//!   for the eigenvalue of orbital `i`, `i a` for the one-body element, and
//!   otherwise the Coulomb integral between the `i a` and `j b`
//!   co-densities, "given in Chemists' notation". That is the table above,
//!   line for line. Its `UHF` variant indexes spin orbitals, which is a
//!   different unrestricted layout from the one with repeated `0 0 0 0`
//!   separators; both are refused here.
//! - **`PySCF`'s `pyscf/tools/fcidump.py`**: the header it writes
//!   (`&FCI NORB=…,NELEC=…,MS2=…,` then `ORBSYM=…`, `ISYM=1,`, `&END`), the
//!   record `value i j k l` with indices from one, `h` as `i j 0 0` and the
//!   core energy as the last record. Its reader takes any record whose last
//!   three indices are zero for the core energy and keeps the last one it
//!   meets, so it has no orbital energies and would mistake one written
//!   *after* the core energy for it. [`write()`] puts the orbital energies
//!   before the core energy, which that reader then reads correctly.
//!
//! # Checked against `PySCF` itself
//!
//! On 2026-10-15 `PySCF` 2.13.0 wrote FCIDUMP files for water in STO-3G —
//! the full space from `from_scf` and a four-in-four active space from
//! `from_mcscf` — and printed its integral arrays beside them; it also read
//! a file from [`write()`] (`tests/pyscf_files.rs`, fixtures and generator
//! script under `tests/fixtures/pyscf/`). [`run`] reproduces every one- and
//! two-electron slot and the core energy to the sixteen digits `PySCF`
//! prints, and a native CI on the import gives `PySCF`'s FCI and CASCI
//! energies to 3e-14 Eh. That run found that those writers emit the
//! *four-fold* array — `(ij|kl)` and `(kl|ij)` both, differing in the last
//! digit — which the reading of the source above had missed and which this
//! reader refused until [`DUPLICATE_TOLERANCE`] was introduced. `PySCF`'s
//! reader takes [`write()`]'s header, keeps its core energy past the
//! orbital-energy records, and its FCI on the file agrees with its own on
//! its own integrals to 2.5e-8 Eh, the size of the difference between the
//! two STO-3G data sets. Not checked: the Knowles–Handy paper itself, and no
//! file written by Molpro, Psi4 or any other program was read.

use std::fmt::Write as _;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::workspace::Reservation;

use crate::text::{self, fortran_decimal, invalid, invalid_whole, unsupported};

const FORMAT: &str = "fcidump";

/// Most orbitals a dump may declare.
///
/// The two-electron array is dense and `n⁴`: at 64 orbitals it is 128 MiB of
/// doubles, and the next doubling is 2 GiB. A larger active space wants a
/// factorised or sparse representation, which this module does not provide.
pub const MAX_ORBITALS: usize = 64;

/// Largest disagreement between symmetry-equivalent integrals that
/// [`write()`] accepts, relative to the largest integral or to one, whichever
/// is greater.
///
/// Integrals out of a transformation are symmetric to rounding, not to the
/// bit. The writer emits one member of each class, so anything above this is
/// information it would discard, and it refuses instead.
pub const SYMMETRY_TOLERANCE: f64 = 1e-10;

/// Largest disagreement between two records of one symmetry class that
/// [`run`] accepts, relative to the larger of one and either value. The
/// record read first is kept.
///
/// `PySCF`'s `tools.fcidump.from_scf`, `from_mo` and `from_mcscf` write the
/// four-fold array its transformation returns, so `(ij|kl)` and `(kl|ij)`
/// both appear, and they differ in the sixteenth digit. Requiring them to
/// agree to the bit refused every such file; the same bound as
/// [`SYMMETRY_TOLERANCE`] accepts them and still refuses two values that
/// are different numbers.
pub const DUPLICATE_TOLERANCE: f64 = SYMMETRY_TOLERANCE;

/// Bytes the reader builds per byte of source: none. The body is read a line
/// at a time, the header is bounded by [`MAX_HEADER_TOKENS`], and the dense
/// arrays are admitted from `NORB`.
const BYTES_PER_SOURCE_BYTE: u64 = 0;

/// Most tokens the namelist may hold before its terminator. `ORBSYM` has one
/// per orbital, so a real header has under a hundred; the ceiling is what
/// stops a file with no terminator from being read whole as a header.
const MAX_HEADER_TOKENS: usize = 4096;

/// The contents of an FCIDUMP.
#[derive(Debug, Clone, PartialEq)]
pub struct Fcidump {
    /// `NORB`: number of spatial orbitals `n`.
    pub orbitals: usize,
    /// `NELEC`: number of electrons in those orbitals.
    pub electrons: usize,
    /// `MS2`: `2·S_z = N_α − N_β`.
    pub ms2: i32,
    /// `ORBSYM`: the irreducible representation of each orbital, as the
    /// writer numbered them; empty when the header gives none.
    pub orbital_symmetry: Vec<u32>,
    /// `ISYM`: the symmetry of the target state; 1 when the header gives none.
    pub state_symmetry: u32,
    /// `h[p][q]`, symmetric, `n × n`.
    pub one_body: Matrix<f64>,
    /// `(pq|rs)` at `((p·n + q)·n + r)·n + s`, with all eight symmetry
    /// partners filled.
    pub two_body: Vec<f64>,
    /// The `0 0 0 0` record: the constant added to every eigenvalue.
    pub core_energy: f64,
    /// The `i 0 0 0` records, when the file has them. An orbital the file
    /// does not list is zero, like any other absent record.
    pub orbital_energies: Option<Vec<f64>>,
    /// Header keys this reader does not interpret, in file order, each with
    /// its values joined by commas. Kept so that nothing in a header is
    /// dropped without a trace; [`write()`] does not emit them.
    pub other_keys: Vec<(String, String)>,
}

impl Fcidump {
    /// Number of α electrons, `(NELEC + MS2) / 2`.
    #[must_use]
    pub fn alpha(&self) -> usize {
        let ms2 = i64::from(self.ms2);
        let electrons = i64::try_from(self.electrons).unwrap_or(i64::MAX);
        usize::try_from(electrons.saturating_add(ms2) / 2).unwrap_or(0)
    }

    /// Number of β electrons, `(NELEC − MS2) / 2`.
    #[must_use]
    pub fn beta(&self) -> usize {
        self.electrons.saturating_sub(self.alpha())
    }

    /// `(pq|rs)`, orbitals counted from zero.
    ///
    /// # Panics
    /// If an index is not below [`Fcidump::orbitals`].
    #[must_use]
    pub fn eri(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        let n = self.orbitals;
        assert!(
            p < n && q < n && r < n && s < n,
            "orbital index out of range"
        );
        self.two_body[((p * n + q) * n + r) * n + s]
    }
}

// ───────────────────────────── header ─────────────────────────────

#[derive(Debug, Default)]
struct Header {
    orbitals: Option<usize>,
    electrons: Option<usize>,
    ms2: Option<i32>,
    orbital_symmetry: Option<Vec<u32>>,
    state_symmetry: Option<u32>,
    other_keys: Vec<(String, String)>,
}

fn integer<T: std::str::FromStr>(key: &str, values: &[String], line: usize) -> Result<T> {
    match values {
        [one] => one.parse::<T>().map_err(|_| {
            invalid(
                FORMAT,
                line,
                format!("{key}={one} is not an integer in range"),
            )
        }),
        _ => Err(invalid(
            FORMAT,
            line,
            format!("{key} takes one value, {} given", values.len()),
        )),
    }
}

fn set_once<T>(slot: &mut Option<T>, value: T, key: &str, line: usize) -> Result<()> {
    if slot.is_some() {
        return Err(invalid(FORMAT, line, format!("{key} is given twice")));
    }
    *slot = Some(value);
    Ok(())
}

fn is_true(value: &str) -> bool {
    matches!(
        value.to_ascii_uppercase().as_str(),
        ".TRUE." | "T" | ".T." | "TRUE"
    )
}

impl Header {
    fn assign(&mut self, key: &str, values: &[String], line: usize) -> Result<()> {
        match key {
            "NORB" => set_once(&mut self.orbitals, integer(key, values, line)?, key, line),
            "NELEC" => set_once(&mut self.electrons, integer(key, values, line)?, key, line),
            "MS2" => set_once(&mut self.ms2, integer(key, values, line)?, key, line),
            "ISYM" => set_once(
                &mut self.state_symmetry,
                integer(key, values, line)?,
                key,
                line,
            ),
            "ORBSYM" => {
                let labels = values
                    .iter()
                    .map(|v| {
                        v.parse::<u32>().map_err(|_| {
                            invalid(FORMAT, line, format!("ORBSYM entry {v:?} is not a label"))
                        })
                    })
                    .collect::<Result<Vec<u32>>>()?;
                set_once(&mut self.orbital_symmetry, labels, key, line)
            }
            "UHF" | "IUHF" => {
                let unrestricted = match values {
                    [one] if key == "UHF" => is_true(one),
                    [one] => one != "0",
                    _ => true,
                };
                if unrestricted {
                    return Err(unsupported(
                        FORMAT,
                        line,
                        &format!("an unrestricted dump ({key}={})", values.join(",")),
                        "separate α and β integral blocks are not read; the arrays here are \
                         over spatial orbitals",
                    ));
                }
                self.other_keys.push((key.to_owned(), values.join(",")));
                Ok(())
            }
            _ => {
                self.other_keys.push((key.to_owned(), values.join(",")));
                Ok(())
            }
        }
    }
}

/// Read the namelist. Returns the header and the index of the first line
/// after its terminator.
fn header<'a>(lines: impl Iterator<Item = &'a str>) -> Result<(Header, usize)> {
    // Tokens of the namelist with the line each came from; `=` is its own
    // token so `NORB=2`, `NORB = 2` and `NORB= 2` are one spelling.
    let mut tokens: Vec<(String, usize)> = Vec::new();
    let mut opened = false;
    let mut body_start = None;
    'lines: for (index, raw) in lines.enumerate() {
        let line = index + 1;
        if tokens.len() > MAX_HEADER_TOKENS {
            return Err(invalid(
                FORMAT,
                line,
                format!("the `&FCI` namelist is not closed within {MAX_HEADER_TOKENS} tokens"),
            ));
        }
        let spaced = raw.replace('=', " = ").replace(',', " ");
        for word in spaced.split_whitespace() {
            let upper = word.to_ascii_uppercase();
            if !opened {
                if upper == "&FCI" || upper == "$FCI" {
                    opened = true;
                    continue;
                }
                return Err(invalid(
                    FORMAT,
                    line,
                    format!("expected the namelist `&FCI`, found {word:?}"),
                ));
            }
            if matches!(upper.as_str(), "&END" | "$END" | "/") {
                body_start = Some(index + 1);
                break 'lines;
            }
            tokens.push((word.to_owned(), line));
        }
    }
    let Some(body_start) = body_start else {
        return Err(invalid_whole(
            FORMAT,
            if opened {
                "the `&FCI` namelist is never closed by `&END` or `/`"
            } else {
                "no `&FCI` namelist: this is not an FCIDUMP"
            },
        ));
    };

    let mut parsed = Header::default();
    let mut at = 0;
    while at < tokens.len() {
        let (key, line) = &tokens[at];
        if tokens.get(at + 1).map(|(t, _)| t.as_str()) != Some("=") {
            return Err(invalid(
                FORMAT,
                *line,
                format!("expected `KEY=value` in the namelist, found {key:?}"),
            ));
        }
        let mut end = at + 2;
        while end < tokens.len() && tokens.get(end + 1).map(|(t, _)| t.as_str()) != Some("=") {
            if tokens[end].0 == "=" {
                return Err(invalid(
                    FORMAT,
                    tokens[end].1,
                    "a stray `=` in the namelist",
                ));
            }
            end += 1;
        }
        let values: Vec<String> = tokens[at + 2..end].iter().map(|(t, _)| t.clone()).collect();
        parsed.assign(&key.to_ascii_uppercase(), &values, *line)?;
        at = end;
    }
    Ok((parsed, body_start))
}

// ───────────────────────────── records ─────────────────────────────

/// The eight index orders one two-electron record stands for.
fn partners(i: usize, j: usize, k: usize, l: usize) -> [[usize; 4]; 8] {
    [
        [i, j, k, l],
        [j, i, k, l],
        [i, j, l, k],
        [j, i, l, k],
        [k, l, i, j],
        [l, k, i, j],
        [k, l, j, i],
        [l, k, j, i],
    ]
}

fn duplicate(line: usize, what: &str, old: f64, new: f64) -> QError {
    invalid(
        FORMAT,
        line,
        format!(
            "{what} is given again with a different value ({new:e} after {old:e}); \
             symmetry-equivalent records must agree"
        ),
    )
}

/// Store `value` in `slot`, or check it against what an earlier record put
/// there; within [`DUPLICATE_TOLERANCE`] the earlier value is kept.
fn store(
    slot: &mut f64,
    seen: &mut bool,
    value: f64,
    line: usize,
    what: &dyn Fn() -> String,
) -> Result<()> {
    if *seen {
        let scale = slot.abs().max(value.abs()).max(1.0);
        if (*slot - value).abs() > DUPLICATE_TOLERANCE * scale {
            return Err(duplicate(line, &what(), *slot, value));
        }
    } else {
        *slot = value;
        *seen = true;
    }
    Ok(())
}

struct Records {
    n: usize,
    one_body: Vec<f64>,
    one_seen: Vec<bool>,
    two_body: Vec<f64>,
    two_seen: Vec<bool>,
    core: Option<f64>,
    energies: Vec<f64>,
    energies_seen: Vec<bool>,
}

impl Records {
    fn record(&mut self, value: f64, index: [usize; 4], line: usize) -> Result<()> {
        let n = self.n;
        match index {
            [0, 0, 0, 0] => {
                if self.core.is_some() {
                    return Err(unsupported(
                        FORMAT,
                        line,
                        "a second `0 0 0 0` record",
                        "that is the block separator of an unrestricted dump, which is not read",
                    ));
                }
                self.core = Some(value);
            }
            [i, 0, 0, 0] => {
                let what = || format!("the orbital energy {i}");
                store(
                    &mut self.energies[i - 1],
                    &mut self.energies_seen[i - 1],
                    value,
                    line,
                    &what,
                )?;
            }
            [i, j, 0, 0] if i > 0 && j > 0 => {
                let what = || format!("h({i},{j})");
                for (p, q) in [(i - 1, j - 1), (j - 1, i - 1)] {
                    let at = p * n + q;
                    store(
                        &mut self.one_body[at],
                        &mut self.one_seen[at],
                        value,
                        line,
                        &what,
                    )?;
                }
            }
            [i, j, k, l] if i > 0 && j > 0 && k > 0 && l > 0 => {
                let what = || format!("({i} {j}|{k} {l})");
                for [p, q, r, s] in partners(i - 1, j - 1, k - 1, l - 1) {
                    let at = ((p * n + q) * n + r) * n + s;
                    store(
                        &mut self.two_body[at],
                        &mut self.two_seen[at],
                        value,
                        line,
                        &what,
                    )?;
                }
            }
            [i, j, k, l] => {
                return Err(invalid(
                    FORMAT,
                    line,
                    format!("indices {i} {j} {k} {l} are no FCIDUMP record: zeros may only trail"),
                ));
            }
        }
        Ok(())
    }
}

fn parse_record(raw: &str, n: usize, line: usize) -> Result<(f64, [usize; 4])> {
    let fields: Vec<&str> = raw.split_whitespace().collect();
    if fields.len() == 6 {
        return Err(unsupported(
            FORMAT,
            line,
            "a six-field record",
            "complex integrals with four-fold symmetry are not read",
        ));
    }
    if fields.len() != 5 {
        return Err(invalid(
            FORMAT,
            line,
            format!("expected `value i j k l`, found {} field(s)", fields.len()),
        ));
    }
    let value = fortran_decimal(fields[0]).ok_or_else(|| {
        invalid(
            FORMAT,
            line,
            format!("{:?} is not a finite number", fields[0]),
        )
    })?;
    let mut index = [0usize; 4];
    for (slot, field) in index.iter_mut().zip(&fields[1..]) {
        *slot = field
            .parse::<usize>()
            .ok()
            .filter(|v| *v <= n)
            .ok_or_else(|| {
                invalid(
                    FORMAT,
                    line,
                    format!("index {field:?} is not an orbital of 1..={n} or zero"),
                )
            })?;
    }
    Ok((value, index))
}

fn dense_bytes(n: usize, per_entry: u64) -> u64 {
    let n = u64::try_from(n).unwrap_or(u64::MAX);
    n.saturating_pow(4).saturating_mul(per_entry)
}

fn check_counts(header: &Header) -> Result<(usize, usize, i32)> {
    let orbitals = header
        .orbitals
        .ok_or_else(|| invalid_whole(FORMAT, "the namelist has no NORB"))?;
    let electrons = header
        .electrons
        .ok_or_else(|| invalid_whole(FORMAT, "the namelist has no NELEC"))?;
    let ms2 = header.ms2.unwrap_or(0);
    if orbitals == 0 {
        return Err(invalid_whole(FORMAT, "NORB is zero"));
    }
    if orbitals > MAX_ORBITALS {
        return Err(QError::Unsupported {
            what: format!("{FORMAT}: NORB={orbitals}"),
            hint: Some(format!(
                "the dense (pq|rs) array stops at {MAX_ORBITALS} orbitals"
            )),
        });
    }
    let spin = usize::try_from(ms2.unsigned_abs()).unwrap_or(usize::MAX);
    if electrons > 2 * orbitals
        || spin > electrons
        || (electrons - spin) % 2 != 0
        || electrons.midpoint(spin) > orbitals
    {
        return Err(invalid_whole(
            FORMAT,
            format!(
                "NELEC={electrons} with MS2={ms2} does not fit NORB={orbitals}: the α and β \
                 counts (NELEC ± MS2)/2 must be whole and at most NORB"
            ),
        ));
    }
    if let Some(labels) = &header.orbital_symmetry
        && labels.len() != orbitals
    {
        return Err(invalid_whole(
            FORMAT,
            format!("ORBSYM has {} entries for NORB={orbitals}", labels.len()),
        ));
    }
    Ok((orbitals, electrons, ms2))
}

/// Read an FCIDUMP.
///
/// Both namelist terminators, either letter case, a header on one line or
/// several, and Fortran `D` exponents are read. The arrays come back with
/// every symmetry partner filled; see the module documentation for the
/// layout.
///
/// # Errors
/// [`QError::InvalidInput`], with a line number where one line is at fault,
/// for a missing or malformed namelist, a record that is not
/// `value i j k l`, a non-finite value, an index outside `0..=NORB`, an index
/// pattern that is no record, symmetry-equivalent records that disagree,
/// electron and spin counts that do not fit the orbitals, and a file with no
/// core-energy record. [`QError::Unsupported`] for an unrestricted or complex
/// dump, for `NORB` above [`MAX_ORBITALS`], and for a source above
/// [`MAX_SOURCE_BYTES`](crate::text::MAX_SOURCE_BYTES).
/// [`QError::MemoryExceeded`] when the dense arrays do not fit the budget of
/// `ctx`, and [`QError::Cancelled`].
pub fn run(ctx: &Ctx, text: &str) -> Result<Fcidump> {
    text::admit(ctx, FORMAT, text, BYTES_PER_SOURCE_BYTE)?;
    let (header, body_start) = header(text.lines())?;
    let (n, electrons, ms2) = check_counts(&header)?;

    // The returned array is admitted; the one-byte-per-entry mask of which
    // slots a record has set lives only for this call and is reserved.
    ctx.memory().check(dense_bytes(n, 8))?;
    let _mask = Reservation::new(ctx, dense_bytes(n, 1))?;
    let mut body = Records {
        n,
        one_body: vec![0.0; n * n],
        one_seen: vec![false; n * n],
        two_body: vec![0.0; n.pow(4)],
        two_seen: vec![false; n.pow(4)],
        core: None,
        energies: vec![0.0; n],
        energies_seen: vec![false; n],
    };
    for (offset, raw) in text.lines().enumerate().skip(body_start) {
        if offset.is_multiple_of(text::CANCEL_STRIDE) {
            ctx.check_cancelled()?;
        }
        if raw.trim().is_empty() {
            continue;
        }
        let line = offset + 1;
        let (value, index) = parse_record(raw, n, line)?;
        body.record(value, index, line)?;
    }
    let Some(core_energy) = body.core else {
        return Err(invalid_whole(
            FORMAT,
            "no `0 0 0 0` core-energy record: the file is truncated, or is not an FCIDUMP",
        ));
    };

    let mut one_body = Matrix::zeros(n, n);
    for p in 0..n {
        for q in 0..n {
            one_body.set(p, q, body.one_body[p * n + q]);
        }
    }
    Ok(Fcidump {
        orbitals: n,
        electrons,
        ms2,
        orbital_symmetry: header.orbital_symmetry.unwrap_or_default(),
        state_symmetry: header.state_symmetry.unwrap_or(1),
        one_body,
        two_body: body.two_body,
        core_energy,
        orbital_energies: body
            .energies_seen
            .iter()
            .any(|seen| *seen)
            .then_some(body.energies),
        other_keys: header.other_keys,
    })
}

// ───────────────────────────── writer ─────────────────────────────

fn shape(what: &str, message: String) -> QError {
    QError::InvalidInput {
        field: format!("{FORMAT}.{what}"),
        message,
    }
}

/// Check shapes, finiteness and symmetry; returns nothing a caller needs but
/// the refusal.
fn validate(dump: &Fcidump) -> Result<()> {
    let n = dump.orbitals;
    if n == 0 || n > MAX_ORBITALS {
        return Err(shape(
            "orbitals",
            format!("{n} orbitals; a dump holds 1 to {MAX_ORBITALS}"),
        ));
    }
    if dump.one_body.rows() != n || dump.one_body.cols() != n {
        return Err(shape(
            "one_body",
            format!(
                "the matrix is {}x{} for {n} orbitals",
                dump.one_body.rows(),
                dump.one_body.cols()
            ),
        ));
    }
    if dump.two_body.len() != n.pow(4) {
        return Err(shape(
            "two_body",
            format!("{} entries, not {n}^4", dump.two_body.len()),
        ));
    }
    if !dump.orbital_symmetry.is_empty() && dump.orbital_symmetry.len() != n {
        return Err(shape(
            "orbital_symmetry",
            format!("{} labels for {n} orbitals", dump.orbital_symmetry.len()),
        ));
    }
    if dump.orbital_energies.as_ref().is_some_and(|e| e.len() != n) {
        return Err(shape("orbital_energies", format!("not {n} energies")));
    }
    let energies = dump.orbital_energies.iter().flatten();
    let all = dump
        .one_body
        .as_slice()
        .iter()
        .chain(&dump.two_body)
        .chain(energies)
        .chain(std::iter::once(&dump.core_energy));
    let mut scale = 1.0_f64;
    for value in all {
        if !value.is_finite() {
            return Err(shape("values", "a value is not finite".into()));
        }
        scale = scale.max(value.abs());
    }
    let allowed = SYMMETRY_TOLERANCE * scale;
    for p in 0..n {
        for q in 0..p {
            if (dump.one_body.get(p, q) - dump.one_body.get(q, p)).abs() > allowed {
                return Err(shape(
                    "one_body",
                    format!("h({p},{q}) and h({q},{p}) differ by more than {allowed:e}"),
                ));
            }
        }
    }
    for p in 0..n {
        for q in 0..=p {
            for r in 0..=p {
                for s in 0..=r {
                    let reference = dump.eri(p, q, r, s);
                    for [a, b, c, d] in partners(p, q, r, s) {
                        if (dump.eri(a, b, c, d) - reference).abs() > allowed {
                            return Err(shape(
                                "two_body",
                                format!(
                                    "({p}{q}|{r}{s}) and ({a}{b}|{c}{d}) differ by more than \
                                     {allowed:e}: the array does not have eight-fold symmetry"
                                ),
                            ));
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn record(out: &mut String, value: f64, index: [usize; 4]) {
    // Exact +0.0 is what an absent record means, so it is left out; -0.0 is
    // written, which is what keeps the round trip an identity on the bits.
    if value.to_bits() == 0 && index != [0; 4] {
        return;
    }
    // Sixteen digits after the point in scientific form is seventeen
    // significant digits, which is enough to identify any double.
    let _ = writeln!(
        out,
        "{value:>23.16E} {:>4} {:>4} {:>4} {:>4}",
        index[0], index[1], index[2], index[3]
    );
}

/// Write an FCIDUMP.
///
/// One record is written for each class of symmetry-equivalent integrals —
/// `i ≥ j`, `k ≥ l`, `(ij) ≥ (kl)` for the two-electron part and `i ≥ j` for
/// the one-electron part — with seventeen significant digits, so a value
/// reads back to the same bits. Records that are exactly zero are omitted,
/// except the core energy, which is always written. [`run`] reads the result
/// back to an equal [`Fcidump`] when the arrays are symmetric to the bit;
/// `other_keys` are not written.
///
/// # Errors
/// [`QError::InvalidInput`] when the shapes disagree with
/// [`Fcidump::orbitals`], a value is not finite, the orbital count is zero or
/// above [`MAX_ORBITALS`], the electron and spin counts do not fit, or
/// symmetry-equivalent entries differ by more than [`SYMMETRY_TOLERANCE`].
pub fn write(dump: &Fcidump) -> Result<String> {
    validate(dump)?;
    let header = Header {
        orbitals: Some(dump.orbitals),
        electrons: Some(dump.electrons),
        ms2: Some(dump.ms2),
        ..Header::default()
    };
    check_counts(&header)?;

    let n = dump.orbitals;
    let mut out = format!(
        " &FCI NORB={:>3},NELEC={:>3},MS2={:>3},\n",
        n, dump.electrons, dump.ms2
    );
    if !dump.orbital_symmetry.is_empty() {
        out.push_str("  ORBSYM=");
        for label in &dump.orbital_symmetry {
            let _ = write!(out, "{label},");
        }
        out.push('\n');
    }
    let _ = writeln!(out, "  ISYM={},\n &END", dump.state_symmetry);

    for i in 0..n {
        for j in 0..=i {
            for k in 0..=i {
                let last = if k == i { j } else { k };
                for l in 0..=last {
                    record(&mut out, dump.eri(i, j, k, l), [i + 1, j + 1, k + 1, l + 1]);
                }
            }
        }
    }
    for i in 0..n {
        for j in 0..=i {
            record(&mut out, dump.one_body.get(i, j), [i + 1, j + 1, 0, 0]);
        }
    }
    if let Some(energies) = &dump.orbital_energies {
        for (i, energy) in energies.iter().enumerate() {
            record(&mut out, *energy, [i + 1, 0, 0, 0]);
        }
    }
    record(&mut out, dump.core_energy, [0; 4]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_eight_partners_are_the_eight_index_orders() {
        // Distinct indices give eight distinct slots, and each is reached by
        // swapping within a pair or swapping the pairs — checked by hand here
        // rather than by the function that generates them.
        let mut got = partners(0, 1, 2, 3).to_vec();
        got.sort_unstable();
        let mut want = vec![
            [0, 1, 2, 3],
            [1, 0, 2, 3],
            [0, 1, 3, 2],
            [1, 0, 3, 2],
            [2, 3, 0, 1],
            [3, 2, 0, 1],
            [2, 3, 1, 0],
            [3, 2, 1, 0],
        ];
        want.sort_unstable();
        assert_eq!(got, want);
    }

    #[test]
    fn the_writer_visits_each_symmetry_class_once() {
        // n(n+1)/2 pairs, and pairs of pairs with order ignored:
        // for n = 4 that is 10·11/2 = 55 classes.
        let n = 4;
        let mut classes = std::collections::BTreeSet::new();
        let mut visited = 0;
        for i in 0..n {
            for j in 0..=i {
                for k in 0..=i {
                    let last = if k == i { j } else { k };
                    for l in 0..=last {
                        visited += 1;
                        let mut class = partners(i, j, k, l);
                        class.sort_unstable();
                        classes.insert(class[0]);
                    }
                }
            }
        }
        assert_eq!(visited, 55);
        assert_eq!(classes.len(), 55);
    }

    #[test]
    fn the_namelist_reads_in_every_spelling() {
        let one = ["&FCI NORB=2,NELEC=2,MS2=0,ORBSYM=1,5,ISYM=1,&END"];
        let (a, start) = header(one.into_iter()).unwrap();
        assert_eq!(
            (a.orbitals, a.electrons, a.ms2),
            (Some(2), Some(2), Some(0))
        );
        assert_eq!(a.orbital_symmetry, Some(vec![1, 5]));
        assert_eq!(start, 1);
        let spread = [
            " &fci norb = 2 ,",
            "  nelec= 2,",
            "  orbsym=1,",
            "    5,",
            " isym=1",
            " /",
        ];
        let (b, start) = header(spread.into_iter()).unwrap();
        assert_eq!((b.orbitals, b.electrons), (Some(2), Some(2)));
        assert_eq!(b.orbital_symmetry, Some(vec![1, 5]));
        assert_eq!(start, 6);
        assert!(header(["&FCI NORB=2,"].into_iter()).is_err());
        assert!(header(["1.0 1 1 1 1"].into_iter()).is_err());
        assert!(header(["&FCI NORB=2,NORB=3,&END"].into_iter()).is_err());
        assert!(header(["&FCI NORB,&END"].into_iter()).is_err());
        assert!(header(["&FCI NORB==2,&END"].into_iter()).is_err());
    }
}

//! A foreign deck translated into a native job definition, with a report of
//! everything the translation did and did not carry.
//!
//! # Conventions
//!
//! [`run`] takes the [`ForeignJob`] a deck reader returned and produces a
//! [`JobSpec`] for the part of it the native engine implements, and a
//! [`Report`] in five lists:
//!
//! - **mapped** — a keyword of the deck and the field of the job it became;
//! - **ignored** — a keyword that changes no number the job reports, with the
//!   reason (`%nprocshared`, a print level);
//! - **defaults** — a default of the *program*, which the deck does not
//!   state and the native engine does not share, written into the job so
//!   that the job is the calculation the deck describes (the frozen core of
//!   a correlated method);
//! - **differences** — where the two programs differ and the job has no
//!   field that could close the gap: integration grid, convergence criteria,
//!   density-fitting defaults, pure against Cartesian `d` functions. Each is
//!   a reason the two energies may differ in their digits, and for the last
//!   by more than digits;
//! - **blocking** — a keyword the translation cannot carry. While this list
//!   is non-empty there is no job: [`Translation::job`] is `None` and
//!   [`Translation::into_job`] is the refusal that names every entry. This
//!   is the discipline of [`ForeignJob::unmapped`], one level up.
//!
//! **A name is translated only when it names the same thing.** The method,
//! functional and basis of a [`ForeignJob`] are the deck's own names, and
//! the same name is not the same functional everywhere. The tables below map
//! a name of one program to a native name only where the definitions agree,
//! and refuse with the difference where they do not:
//!
//! | deck | native | why |
//! |---|---|---|
//! | Gaussian `B3LYP` | refused | VWN functional III for the local correlation; the native `B3LYP` uses VWN5 |
//! | ORCA `B3LYP` | `B3LYP` | VWN5, as the native one |
//! | ORCA `B3LYP/G` | refused | VWN3 |
//! | `PySCF` `b3lyp`, `b3lypg` | refused | VWN-RPA (III) in the current package, VWN5 in older ones and under its `B3LYP_WITH_VWN5` setting |
//! | `PySCF` `b3lyp5` | `B3LYP` | spelled out in the package as the VWN5 form with the native coefficients |
//! | Gaussian `SVWN`, `LSDA` | refused | VWN functional III; the native `SVWN` uses VWN5 |
//! | Gaussian `SVWN5` | `SVWN` | VWN functional V |
//! | `PySCF` `lda,vwn`, `svwn` | `SVWN` | Slater exchange and VWN5 |
//! | `PySCF` `lda` | refused | Slater exchange alone; the native `LDA` is `SVWN` |
//! | ORCA `LDA`, `LSD` | refused | described in the manual as the "VWN-5A form", which was not established to be VWN5 |
//! | Gaussian `PBEPBE`, ORCA `PBE`, `PySCF` `pbe` | `PBE` | |
//! | Gaussian `PBE1PBE`, ORCA `PBE0`, `PySCF` `pbe0` | `PBE0` | 25 % exact exchange |
//! | `BLYP` in all three | `BLYP` | Becke 1988 exchange and LYP |
//!
//! Methods are `HF` with its three spin restrictions, a functional on a
//! restricted or unrestricted reference, and `MP2`, `CCSD` and `CCSD(T)`.
//! The translation maps names; which combinations of method, task and basis
//! the engine runs is the native planner's to decide, and it refuses by name
//! what it does not.
//!
//! **The geometry** is written as `mol.geom` in the `xyz` format, in
//! ångström, each coordinate in the shortest decimal form of the value the
//! reader stored. The reader stores bohr, so a coordinate can differ from
//! the deck's in its last bit.
//!
//! # Checked against the manuals
//!
//! Read on 2026-10-14. Gaussian 16 Users Reference at gaussian.com: "DFT
//! Methods" (`/dft/`) for "B3LYP uses ... VWN functional III for local
//! correlation (not functional V)", `VWN` as functional III and `VWN5` as
//! functional V, `PBE1PBE` with 25 % exact exchange, and the `UltraFine`
//! default grid; "HF" (`/hf/`) for "RHF is used for singlets and UHF for
//! higher multiplicities"; "Basis Sets" (`/basissets/`, "Pure vs.
//! Cartesian") for the sets that use Cartesian `d` functions — 3-21G,
//! 6-21G, 4-31G, 6-31G and its relatives, CEP-31G, D95, D95V — every other
//! built-in set and every `f` function being pure, and for the keywords
//! `5D`, `6D`, `7F`, `10F`; "FC, Full" (`/frozencore/`) for the frozen core
//! as "the default calculation mode", the largest noble-gas core outside
//! the 6-31G and 6-311G families and the G2 convention inside them, which
//! agree from H to Ar; "SCF" (`/scf/`) for `SCF=Tight` as the default.
//! Re-read 2026-10-20 for K to Kr: FC "is equivalent to FreezeG2 for the
//! 6-31G and 6-311G basis sets and to FreezeNobleGasCore for all other basis
//! sets, except that the outer s and p core orbitals of 3rd row and later
//! alkali and alkaline earth atoms are not frozen", with FreezeG2 freezing
//! "d orbitals of main group elements". So K and Ca freeze ten electrons in
//! both families; Sc to Kr freeze the argon core (18) outside the 6-31G
//! families; Ga to Kr freeze 28 (argon core and 3d) inside them; and Sc to
//! Zn inside them are not stated by the page, so they are refused.
//! Re-read 2026-10-25 for Rb to Rn, the same two sentences and
//! FreezeNobleGasCore's "the largest noble gas core is frozen". Outside the
//! 6-31G families: Rb and Sr freeze the krypton core less its 4s and 4p (28),
//! Y to Xe the krypton core (36), Cs and Ba the xenon core less its 5s and 5p
//! (46), La to Rn the xenon core (54). Inside them: Rb, Sr, Cs and Ba as
//! outside, In to Xe the krypton core and 4d (46); the transition metals and
//! lanthanides (Y to Cd, La to Hg) are not main-group elements and the page
//! states no G2 core for them, and for Tl to Rn it names the d orbitals but
//! not the 4f below them, so all of those are refused.
//!
//! ORCA 6.0 manual at faccts.de: chapter 4 "General Structure of the Input
//! File" for the keywords, for "COSX ... is now the default for DFT,
//! whenever HF exchange is needed", for `DEFGRID2` as the default grid and
//! for the switch to UHF on an open shell; §7.4.2.1 "Choice of Functional"
//! for "In ORCA, VWN5 is chosen for the local correlation part of B3LYP"
//! and `B3LYP_G` as the VWN3 form "consistent with Gaussian"; §7.12 "Frozen
//! Core Options", Table 7.15, for the default number of frozen core
//! electrons per element (none for H to Be, two for B to Mg, ten for Al to
//! Zn, eighteen for Ga to Sr, 28 for Y to Cd, 36 for In to Ba and La to Yb,
//! 46 for Lu to Hg, 68 for Tl to Rn; the K-Kr row re-read 2026-10-20, the
//! Rb-Rn rows and the lanthanide row on 2026-10-25) and for "If ECPs are used,
//! the number for NewNCore has to include the electrons represented by the
//! ECPs as well"; §7.13 on the MP2 module for "By
//! default, core orbitals are frozen in the MP2 module"; §7.5 "Choice of
//! Basis Set" for "ORCA uses pure d and f functions ... for all basis sets".
//!
//! `PySCF`: `pyscf/dft/libxc.py` in the package's repository for the
//! aliases `B3LYP` and `B3LYPG` (libxc 402), `B3LYP5`
//! (`.2*HF + .08*SLATER + .72*B88, .81*LYP + .19*VWN`), `LDA` (Slater
//! exchange), `VWN5` and `VWN`, `SVWN`, `PBE`, `PBE0` and `BLYP`, and for the
//! `B3LYP_WITH_VWN5` setting.
//!
//! # Frozen cores and effective core potentials
//!
//! Both tables count a core **including** any electrons an ECP replaces:
//! ORCA's manual says so of `NewNCore` (above), and a program's frozen core
//! is a statement about the physical atom. A native job's
//! `method.frozen_core` count is different: it is a number of the job's own
//! occupied orbitals, and with a paired ECP those are the explicit electrons
//! only (`qemicore_basis::ecp_library::PairedBasis::occupation`, after the
//! per-atom `SemilocalEcp::core_electrons` of `PairedBasis::potentials` are
//! removed). So the rule written here is, per atom,
//!
//! ```text
//! frozen explicit electrons = table core − ECP core electrons,
//! ```
//!
//! halved over the molecule for the count. Where the ECP replaces more
//! electrons than the table core (ORCA's 18 for Rb against a 28-electron
//! ECP), neither manual says what is frozen, and the translation refuses
//! rather than guess zero. Gaussian's FC page says nothing about ECPs, so a
//! Gaussian frozen core with an ECP is refused outright.
//!
//! Today every ECP core is zero on the translated route: the translation maps
//! a deck's basis through the all-electron registry
//! (`qemicore_basis::library::BasisSet::build`), which refuses a paired ECP
//! set by name, and the native correlated methods take no ECP. The rule is
//! implemented and tested (`frozen_explicit_electrons`) so that the route
//! that maps an ECP deck passes its per-atom ECP cores to it rather than
//! re-deriving the arithmetic.
//!
//! # Checked against `PySCF` itself
//!
//! On 2026-10-15 `PySCF` 2.13.0 ran six scripts written in the shape of its
//! examples and recorded what it built (`tests/pyscf_files.rs`): every job
//! translated from them has `PySCF`'s atoms, charge, multiplicity, basis
//! name and reference to 1e-9 bohr (the two programs' bohr differ by
//! 3·10⁻¹¹ relatively), the native RHF on the translated water job gives
//! `PySCF`'s energy to 1e-7 Eh, and the `d functions` difference appears
//! exactly where `PySCF` made a set spherical that is Cartesian natively.
//! The `PySCF` rows of the table were held to the libxc decomposition that
//! `PySCF` itself returned: `b3lyp` and `b3lypg` are the same libxc
//! functional with `B3LYP_WITH_VWN5` off, `b3lyp5` and `lda,vwn` carry
//! libxc's VWN5, and a bare `lda` is Slater exchange alone.
//!
//! # Checked against ORCA itself
//!
//! On 2026-10-15 ORCA 6.1.1 ran five decks (`tests/orca_files.rs`). The
//! translated jobs carry ORCA's charge, multiplicity, atoms, basis and spin
//! treatment; ORCA froze two core electrons in the MP2 job, the default the
//! translation writes; and ORCA printed its `B3LYP` as Slater and Becke 88
//! exchange with LYP over VWN-5 and the coefficients 0.20, 0.72, 0.81 — the
//! native `B3LYP`, which is what the table maps it to. The same run showed
//! RI-J (def2/J) and COSX on for that B3LYP deck. Native RHF/STO-3G and
//! RHF/6-31G water and UHF/6-31G hydroxyl on the translated jobs give
//! ORCA's energies, and the frozen-core MP2 correlation energy ORCA's
//! correlation energy, within the rounding of ORCA's basis-set exponents:
//! ORCA's STO-3G and 6-31G exponents for H and O are the vendored ones
//! rounded to fewer digits, and that rounding is the size of the
//! differences.
//!
//! Not checked: no Gaussian deck was run through Gaussian, and the Gaussian
//! rows are held to the text of the manual alone.

use std::fmt::Write as _;

use qemicore_basis::library::{BasisSet, canonical_name};
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::{FrozenCoreSpec, JobSpec};
use qemicore_common::units::Length;
use qemicore_common::{QError, Result};

use crate::chem::{ForeignJob, Program, Reference, Task};
use crate::text::{decimal, shortest};

const FORMAT: &str = "translate";

/// One line of a [`Report`]: a keyword of the deck, or the name of a
/// setting, and what the translation says about it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// The keyword as the deck wrote it, or the setting concerned.
    pub keyword: String,
    /// What it was mapped to, why it was ignored, what differs, or why it
    /// blocks.
    pub note: String,
}

/// What a translation did with every part of a deck.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Report {
    /// Keywords carried into the job, each with the field it became.
    pub mapped: Vec<Entry>,
    /// Keywords that change no number the job reports, each with the reason.
    pub ignored: Vec<Entry>,
    /// Defaults of the deck's program that the native engine does not
    /// share, written into the job.
    pub defaults: Vec<Entry>,
    /// Differences between the two programs that the job cannot close and
    /// that may change the digits of a result.
    pub differences: Vec<Entry>,
    /// Keywords the translation cannot carry. Non-empty means no job.
    pub blocking: Vec<Entry>,
}

/// A translated deck: the job, when nothing blocks it, and the report.
#[derive(Debug, Clone, PartialEq)]
pub struct Translation {
    /// The native job, or `None` when [`Report::blocking`] is not empty.
    pub job: Option<JobSpec>,
    /// What was mapped, ignored, defaulted, different and blocking.
    pub report: Report,
}

impl Translation {
    /// The job, or the refusal that names every blocking keyword.
    ///
    /// # Errors
    /// [`QError::Unsupported`] when the report has blocking entries; the
    /// message lists each keyword with its reason.
    pub fn into_job(self) -> Result<JobSpec> {
        match self.job {
            Some(job) if self.report.blocking.is_empty() => Ok(job),
            _ => {
                let list: Vec<String> = self
                    .report
                    .blocking
                    .iter()
                    .map(|entry| format!("`{}`: {}", entry.keyword, entry.note))
                    .collect();
                Err(QError::Unsupported {
                    what: format!(
                        "{FORMAT}: {} part(s) of the deck block its translation: {}",
                        list.len(),
                        list.join("; ")
                    ),
                    hint: Some(
                        "a job that left these out would be a different calculation from the \
                         deck; remove them from the deck knowingly, or run the deck in its own \
                         program"
                            .into(),
                    ),
                })
            }
        }
    }
}

fn entry(keyword: impl Into<String>, note: impl Into<String>) -> Entry {
    Entry {
        keyword: keyword.into(),
        note: note.into(),
    }
}

const fn program_name(program: Program) -> &'static str {
    match program {
        Program::Gaussian => "Gaussian",
        Program::Orca => "ORCA",
        Program::Pyscf => "PySCF",
    }
}

/// What a method name of a deck is, once its program is known.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Level {
    /// Hartree–Fock.
    HartreeFock,
    /// A density functional, by its native name.
    Functional(&'static str),
    /// A correlated method on a Hartree–Fock reference, by its native name.
    Correlated(&'static str),
}

/// A density functional of `program` as a native functional, or the reason
/// it is not one. `None` for a name that is not in the table at all.
fn functional(program: Program, name: &str) -> Option<std::result::Result<&'static str, String>> {
    const VWN3: &str = "local correlation is VWN functional III (the RPA fit); the native \
                        functional of this name uses VWN5, and the two differ by millihartree";
    let found = match (program, name) {
        (Program::Gaussian, "svwn5") => Ok("SVWN"),
        (Program::Gaussian, "pbepbe")
        | (Program::Orca | Program::Pyscf, "pbe")
        | (Program::Pyscf, "pbe,pbe") => Ok("PBE"),
        (Program::Gaussian | Program::Pyscf, "pbe1pbe")
        | (Program::Orca | Program::Pyscf, "pbe0") => Ok("PBE0"),
        (_, "blyp") | (Program::Pyscf, "b88,lyp") => Ok("BLYP"),
        (Program::Orca, "b3lyp") | (Program::Pyscf, "b3lyp5") => Ok("B3LYP"),
        (Program::Pyscf, "lda,vwn" | "svwn" | "slater,vwn" | "lda,vwn5" | "slater,vwn5") => {
            Ok("SVWN")
        }
        (Program::Gaussian, "b3lyp") => Err(format!("Gaussian's B3LYP: its {VWN3}")),
        (Program::Gaussian, "svwn" | "lsda") => Err(format!("Gaussian's {name}: its {VWN3}")),
        (Program::Orca, "b3lyp/g") => Err(format!("ORCA's B3LYP/G: its {VWN3}")),
        (Program::Pyscf, "b3lyp" | "b3lypg") => Err(
            "PySCF's b3lyp is the VWN-RPA (functional III) form in the current package and the \
             VWN5 form in older ones and under its B3LYP_WITH_VWN5 setting; the native B3LYP \
             uses VWN5. Write `b3lyp5` in the script if that is the functional meant"
                .to_owned(),
        ),
        (Program::Pyscf, "lda" | "slater") => Err(
            "PySCF's `lda` is Slater exchange with no correlation; the native `LDA` is SVWN \
             (Slater exchange and VWN5 correlation)"
                .to_owned(),
        ),
        (Program::Orca, "lda" | "lsd" | "lsda" | "svwn" | "svwn5") => Err(
            "ORCA's manual describes its local-density keyword as the \"VWN-5A form\", which \
             was not established to be the VWN5 of the native SVWN"
                .to_owned(),
        ),
        _ => return None,
    };
    Some(found)
}

/// A deck's method name split into its name and its parenthesised or
/// `=`-joined options: `mp2(full)` is `("mp2", ["full"])`, `ccsd(t,fc)` is
/// `("ccsd(t)", ["fc"])`.
fn method_and_options(written: &str) -> (String, Vec<String>) {
    let lower = written.to_ascii_lowercase();
    let (head, tail) = match lower.find(['(', '=']) {
        Some(at) => lower.split_at(at),
        None => (lower.as_str(), ""),
    };
    let inner = tail
        .trim_start_matches('=')
        .trim_start_matches('(')
        .trim_end_matches(')');
    let mut options: Vec<String> = inner
        .split(',')
        .map(str::trim)
        .filter(|o| !o.is_empty())
        .map(str::to_owned)
        .collect();
    let mut name = head.to_owned();
    if name == "ccsd" && options.first().is_some_and(|o| o == "t") {
        "ccsd(t)".clone_into(&mut name);
        options.remove(0);
    }
    (name, options)
}

/// The level of theory a method name stands for in `program`.
fn level(program: Program, name: &str) -> std::result::Result<Level, String> {
    match name {
        "hf" => return Ok(Level::HartreeFock),
        "mp2" => return Ok(Level::Correlated("MP2")),
        "ccsd" => return Ok(Level::Correlated("CCSD")),
        "ccsd(t)" => return Ok(Level::Correlated("CCSD(T)")),
        _ => {}
    }
    match functional(program, name) {
        Some(Ok(native)) => Ok(Level::Functional(native)),
        Some(Err(why)) => Err(why),
        None => Err(format!(
            "`{name}` is not a method this translation maps from {}: it maps HF, MP2, CCSD, \
             CCSD(T) and the functionals whose definition in that program is a native \
             functional's (SVWN, PBE, PBE0, BLYP, B3LYP with VWN5)",
            program_name(program)
        )),
    }
}

/// Frozen core electrons ORCA assigns an element by default, from Table
/// 7.15 of its manual, counting any ECP core among them; `None` for an
/// element the table was not read for (past Rn, the element table's end).
const fn orca_core_electrons(z: u32) -> Option<u32> {
    Some(match z {
        1..=4 => 0,
        5..=12 => 2,
        13..=30 => 10,
        31..=38 => 18,
        39..=48 => 28,
        49..=70 => 36,
        71..=80 => 46,
        81..=86 => 68,
        _ => return None,
    })
}

/// Frozen core electrons Gaussian's default `FC` gives an element, from its
/// "FC, Full" page (module docs): the G2 convention for the 6-31G and 6-311G
/// families (`g2`), the largest noble-gas core otherwise, and in both the
/// outer s and p core of the alkali and alkaline-earth atoms from K on left
/// active. `None` where the page does not state the count: under the G2
/// convention the transition metals and lanthanides (Sc to Zn, Y to Cd, La to
/// Hg) and Tl to Rn, whose 4f the page does not mention; anything past Rn.
const fn gaussian_core_electrons(z: u32, g2: bool) -> Option<u32> {
    Some(match z {
        1..=2 => 0,
        3..=10 => 2,
        11..=20 => 10,
        21..=30 if !g2 => 18,
        31..=36 if g2 => 28,
        31..=36 => 18,
        37..=38 => 28,
        39..=48 if !g2 => 36,
        49..=54 if g2 => 46,
        49..=54 => 36,
        55..=56 => 46,
        57..=86 if !g2 => 54,
        _ => return None,
    })
}

/// The electrons of one atom a program's frozen core leaves frozen among the
/// explicit electrons: its table core less the electrons its ECP replaces
/// (module docs). `None` when the ECP replaces more than the table core,
/// which neither manual covers.
const fn frozen_explicit_electrons(table_core: u32, ecp_core: u32) -> Option<u32> {
    table_core.checked_sub(ecp_core)
}

/// Whether Gaussian treats a basis of this native name as one of the 6-31G
/// and 6-311G families, for which `FC` means the G2 convention.
fn gaussian_g2_family(native: &str) -> bool {
    native.starts_with("6-31")
}

/// Whether `program` gives the shells of a basis of this (native display)
/// name pure functions by default, for angular momentum `l >= 2`.
fn program_is_pure(program: Program, basis: &str, l: u32) -> bool {
    match program {
        // "Most also use pure d functions; the exceptions are 3-21G, 6-21G,
        // 4-31G, 6-31G, ..." and "all of the built-in basis sets use pure f
        // functions".
        Program::Gaussian => l >= 3 || !basis.starts_with("6-31G"),
        Program::Orca | Program::Pyscf => true,
    }
}

struct Translator<'a> {
    job: &'a ForeignJob,
    report: Report,
    /// Gaussian's `5D`/`6D` and `7F`/`10F`: `Some(true)` for pure.
    pure_d: Option<bool>,
    pure_f: Option<bool>,
    /// `Some(true)` for an explicit frozen core, `Some(false)` for none.
    frozen: Option<bool>,
    /// ORCA `NORI` or `NOCOSX` was given.
    exact_fock: bool,
    /// Dielectric constant of an ORCA `%cpcm` block.
    dielectric: Option<f64>,
    cpcm_keyword: bool,
}

impl Translator<'_> {
    fn block(&mut self, keyword: impl Into<String>, note: impl Into<String>) {
        self.report.blocking.push(entry(keyword, note));
    }

    fn ignore(&mut self, keyword: impl Into<String>, note: impl Into<String>) {
        self.report.ignored.push(entry(keyword, note));
    }

    fn differ(&mut self, keyword: impl Into<String>, note: impl Into<String>) {
        self.report.differences.push(entry(keyword, note));
    }

    fn map(&mut self, keyword: impl Into<String>, note: impl Into<String>) {
        self.report.mapped.push(entry(keyword, note));
    }

    /// One keyword the deck reader could not place.
    fn unmapped(&mut self, written: &str) {
        let lower = written.to_ascii_lowercase();
        match self.job.program {
            Program::Gaussian => self.gaussian_keyword(written, &lower),
            Program::Orca => self.orca_keyword(written, &lower),
            Program::Pyscf => self.pyscf_statement(written, &lower),
        }
    }

    fn gaussian_keyword(&mut self, written: &str, lower: &str) {
        const CONVERGENCE: &str = "an SCF convergence setting of the deck's program; the native \
                                   SCF converges to its own criterion (engine.convergence)";
        const GRID: &str = "an integration grid of the deck's program; the native grid is \
                            engine.grid";
        match lower {
            "5d" => self.pure_d = Some(true),
            "6d" => self.pure_d = Some(false),
            "7f" => self.pure_f = Some(true),
            "10f" => self.pure_f = Some(false),
            "nosymm" | "nosymmetry" | "symmetry=none" => self.ignore(
                written,
                "controls the orientation and the use of point-group symmetry, not the energy",
            ),
            "gfinput" | "gfprint" | "gfoldprint" | "test" | "pop=none" | "pop=minimal"
            | "pop=regular" | "pop=full" => {
                self.ignore(written, "controls what is printed or archived");
            }
            "scf=tight" | "scf=verytight" | "scf=vtight" => self.differ(written, CONVERGENCE),
            "int=ultrafine"
            | "integral=ultrafine"
            | "int=(grid=ultrafine)"
            | "integral=(grid=ultrafine)"
            | "int=fine"
            | "integral=fine"
            | "int=superfine"
            | "integral=superfine" => self.differ(written, GRID),
            _ if lower.starts_with("scrf") => self.block(
                written,
                "a solvent named in the route stands for a dielectric constant from Gaussian's \
                 table and its default model is IEFPCM; the native job takes a CPCM or COSMO \
                 model with an explicit dielectric constant (method.solvent, method.dielectric)",
            ),
            _ if lower.starts_with("freeze code") => self.block(
                written,
                "an atom frozen during optimisation; constraints are not translated",
            ),
            _ if lower.starts_with("section at line") => self.block(
                written,
                "an input section after the molecule specification, which the reader does not \
                 read",
            ),
            _ if lower.starts_with("density-fitting basis") => self.block(
                written,
                "density fitting with a named auxiliary basis is not translated",
            ),
            _ => self.block(written, "not a keyword this translation maps"),
        }
    }

    fn orca_keyword(&mut self, written: &str, lower: &str) {
        match lower {
            "frozencore" => self.frozen = Some(true),
            "nofrozencore" => self.frozen = Some(false),
            "nori" | "nocosx" => {
                self.exact_fock = true;
                self.map(
                    written,
                    "exact two-electron integrals, which is what the native Fock build uses",
                );
            }
            "cpcm" => self.cpcm_keyword = true,
            "normalscf" | "tightscf" | "verytightscf" | "strongscf" | "loosescf" | "sloppyscf"
            | "extremescf" => self.differ(
                written,
                "an SCF convergence setting of the deck's program; the native SCF converges to \
                 its own criterion (engine.convergence)",
            ),
            "defgrid1" | "defgrid2" | "defgrid3" => self.differ(
                written,
                "an integration grid of the deck's program; the native grid is engine.grid",
            ),
            "miniprint" | "smallprint" | "normalprint" | "largeprint" | "printbasis"
            | "printmos" | "noprintmos" | "nousesym" => {
                self.ignore(written, "controls what is printed, or restates a default");
            }
            "%cpcm block" => {}
            _ if lower.starts_with("cpcm(") || lower.starts_with("smd") => self.block(
                written,
                "a solvent named in the deck stands for a dielectric constant from ORCA's \
                 table; the native job takes an explicit one (give it as `%cpcm epsilon … end`)",
            ),
            _ if lower.ends_with(" block") => {
                self.block(written, "an input block; nothing in it is translated");
            }
            _ => self.block(written, "not a keyword this translation maps"),
        }
    }

    fn pyscf_statement(&mut self, written: &str, lower: &str) {
        let compact: String = lower.chars().filter(|c| !c.is_whitespace()).collect();
        if compact.starts_with("print(")
            || compact.contains(".verbose=")
            || compact.starts_with("moleculesetting`verbose`")
        {
            self.ignore(written, "controls what is printed");
        } else if compact.contains(".conv_tol=") || compact.contains(".max_cycle=") {
            self.differ(
                written,
                "an SCF convergence setting of the script; the native SCF converges to its own \
                 criterion (engine.convergence, engine.max_iterations)",
            );
        } else if compact.contains(".grids.") {
            self.differ(
                written,
                "an integration grid of the script; the native grid is engine.grid",
            );
        } else {
            self.block(written, "not a statement this translation maps");
        }
    }

    /// The dielectric constant of an ORCA `%cpcm` block that holds exactly
    /// `epsilon <number>`.
    fn orca_cpcm(&mut self, body: &str) {
        let words: Vec<&str> = body.split_whitespace().collect();
        match words.as_slice() {
            [key, value] if key.eq_ignore_ascii_case("epsilon") => {
                match decimal(value).filter(|eps| *eps >= 1.0) {
                    Some(eps) => self.dielectric = Some(eps),
                    None => self.block(
                        "%cpcm",
                        format!("`epsilon {value}` is not a dielectric constant of at least 1"),
                    ),
                }
            }
            _ => self.block(
                "%cpcm",
                "only a block holding `epsilon <value>` is translated; every other setting of \
                 the solvation model would be dropped",
            ),
        }
    }

    /// The basis by its native name, when the library has it for these atoms.
    fn basis(&mut self) -> Option<(&'static str, BasisSet)> {
        let Some(written) = self.job.basis.as_deref() else {
            if self.job.program == Program::Gaussian {
                self.block(
                    "basis set",
                    "the route names none; Gaussian's default is STO-3G, which the deck should \
                     state",
                );
            } else {
                self.block("basis set", "the deck names none");
            }
            return None;
        };
        let native = match canonical_name(written) {
            Ok(native) => native,
            Err(error) => {
                self.block(written, format!("{error}"));
                return None;
            }
        };
        let upper = native.to_ascii_uppercase();
        if upper.ends_with("FIT") {
            self.block(
                written,
                format!("{native} is an auxiliary fitting set, not an orbital basis"),
            );
            return None;
        }
        match BasisSet::build(native, &self.job.molecule) {
            Ok(set) => {
                self.map(written, format!("method.basis = \"{native}\""));
                Some((native, set))
            }
            Err(error) => {
                self.block(written, format!("{error}"));
                None
            }
        }
    }

    /// Compare the function kind of every shell with `l >= 2` between the
    /// native basis and the deck's program.
    fn harmonics(&mut self, native: &str, set: &BasisSet) {
        let program = self.job.program;
        for (l, letter, explicit) in [(2, 'd', self.pure_d), (3, 'f', self.pure_f)] {
            let mut kinds = set
                .shells
                .iter()
                .filter(|shell| if l == 3 { shell.l >= 3 } else { shell.l == 2 })
                .map(|shell| shell.pure);
            let Some(native_pure) = kinds.next() else {
                if let Some(pure) = explicit {
                    let keyword = match (l, pure) {
                        (2, true) => "5D",
                        (2, false) => "6D",
                        (_, true) => "7F",
                        (_, false) => "10F",
                    };
                    self.ignore(
                        keyword,
                        format!("the basis has no {letter} function on these atoms"),
                    );
                }
                continue;
            };
            let word = |pure: bool| if pure { "pure" } else { "Cartesian" };
            let keyword = format!("{letter} functions");
            match explicit {
                Some(wanted) if wanted == native_pure => self.map(
                    keyword,
                    format!(
                        "{} {letter} functions, as the native {native} has them",
                        word(wanted)
                    ),
                ),
                Some(wanted) => self.block(
                    keyword,
                    format!(
                        "the deck asks for {} {letter} functions and the native {native} is \
                         vendored with {} ones: a different basis",
                        word(wanted),
                        word(native_pure)
                    ),
                ),
                None if program_is_pure(program, native, l) == native_pure => {}
                None => self.differ(
                    keyword,
                    format!(
                        "{} uses {} {letter} functions for this basis and the native {native} \
                         has {} ones: the two are different basis sets and the energies differ \
                         by more than rounding",
                        program_name(program),
                        word(!native_pure),
                        word(native_pure)
                    ),
                ),
            }
        }
    }

    /// The frozen core of a correlated method, as the deck's program would
    /// choose it.
    fn frozen_core(&mut self, options: &[String]) -> Option<FrozenCoreSpec> {
        let program = self.job.program;
        let mut explicit = self.frozen;
        for option in options {
            match (program, option.as_str()) {
                (Program::Gaussian, "fc") => explicit = Some(true),
                (Program::Gaussian, "full") => explicit = Some(false),
                _ => self.block(
                    option.as_str(),
                    "an option of the correlated method that is not translated",
                ),
            }
        }
        let stated = explicit.is_some();
        let freeze = match program {
            // Both freeze the core unless told otherwise; PySCF does not.
            Program::Gaussian | Program::Orca => explicit.unwrap_or(true),
            Program::Pyscf => explicit.unwrap_or(false),
        };
        if !freeze {
            if stated {
                self.map(
                    "frozen core",
                    "all electrons correlated, which is the native default",
                );
            }
            return None;
        }
        let atoms = &self.job.molecule.atoms;
        let ecp_cores = self.ecp_cores();
        let (spec, note) = match program {
            Program::Gaussian if ecp_cores.iter().any(|&core| core > 0) => {
                self.block(
                    "frozen core",
                    "Gaussian's FC page does not state which orbitals it freezes on an atom \
                     carrying an ECP",
                );
                return None;
            }
            Program::Gaussian if atoms.iter().all(|atom| atom.z <= 18) => (
                FrozenCoreSpec::Named("conventional".to_owned()),
                "method.frozen_core = \"conventional\": the largest noble-gas core, which \
                 is Gaussian's frozen core from H to Ar"
                    .to_owned(),
            ),
            Program::Gaussian => self.gaussian_core_past_argon()?,
            Program::Orca | Program::Pyscf => {
                let mut electrons = 0_u32;
                for (atom, &ecp) in atoms.iter().zip(&ecp_cores) {
                    let Some(table) = orca_core_electrons(atom.z) else {
                        self.block(
                            "frozen core",
                            format!(
                                "ORCA's default core for element {} was not read from its manual",
                                atom.z
                            ),
                        );
                        return None;
                    };
                    let Some(core) = frozen_explicit_electrons(table, ecp) else {
                        self.block(
                            "frozen core",
                            format!(
                                "ORCA's manual does not state its default frozen core for element \
                                 {} when an ECP replaces {ecp} electrons, more than the {table} of \
                                 its Table 7.15",
                                atom.z
                            ),
                        );
                        return None;
                    };
                    electrons = electrons.saturating_add(core);
                }
                (
                    FrozenCoreSpec::Count(electrons / 2),
                    format!(
                        "method.frozen_core = {}: ORCA's default of {electrons} core electrons \
                         for these atoms (Table 7.15: none for H to Be, two for B to Mg, ten for \
                         Al to Zn, 18 for Ga to Sr, 28 for Y to Cd, 36 for In to Ba and La to Yb, \
                         46 for Lu to Hg, 68 for Tl to Rn)",
                        electrons / 2
                    ),
                )
            }
        };
        if stated {
            self.map("frozen core", note);
        } else {
            self.report.defaults.push(entry("frozen core", note));
        }
        Some(spec)
    }

    /// Gaussian's default frozen core for a molecule with a K-Rn atom. Past
    /// argon the count depends on the basis family, and the native
    /// `conventional` rule (H to Ar) does not state it, so the count Gaussian
    /// would freeze is written out.
    fn gaussian_core_past_argon(&mut self) -> Option<(FrozenCoreSpec, String)> {
        let Some(native) = self
            .job
            .basis
            .as_deref()
            .and_then(|written| canonical_name(written).ok())
        else {
            self.block(
                "frozen core",
                "Gaussian's frozen core beyond argon depends on the basis family, and the deck \
                 names no basis this translation recognises",
            );
            return None;
        };
        let g2 = gaussian_g2_family(native);
        let mut electrons = 0_u32;
        for atom in &self.job.molecule.atoms {
            let Some(core) = gaussian_core_electrons(atom.z, g2) else {
                self.block(
                    "frozen core",
                    format!(
                        "Gaussian's G2 frozen core for element {} with {native} is not stated by \
                         its manual",
                        atom.z
                    ),
                );
                return None;
            };
            electrons = electrons.saturating_add(core);
        }
        let rule = if g2 {
            "the G2 convention of the 6-31G families (ten for K and Ca, 28 for Ga to Sr, 46 for \
             In to Ba)"
        } else {
            "the largest noble-gas core (ten for K and Ca, 28 for Rb and Sr, 46 for Cs and Ba, \
             whose outer s and p core stay active; eighteen for Sc to Kr, 36 for Y to Xe, 54 \
             for La to Rn)"
        };
        Some((
            FrozenCoreSpec::Count(electrons / 2),
            format!(
                "method.frozen_core = {}: Gaussian's default of {electrons} core electrons for \
                 these atoms with {native}, by {rule}",
                electrons / 2
            ),
        ))
    }

    /// Electrons an ECP replaces on each atom of the translated job, in atom
    /// order: none, because the translation maps all-electron basis sets only
    /// and refuses a paired ECP set at the basis step (module docs). The
    /// frozen-core rule takes them per atom so that an ECP route fills this in
    /// from `PairedBasis::potentials` and nothing else changes.
    fn ecp_cores(&self) -> Vec<u32> {
        vec![0; self.job.molecule.atoms.len()]
    }

    /// The differences every translated job carries, by task and level.
    fn standing_differences(&mut self, level: Level, basis: Option<&str>) {
        let program = program_name(self.job.program);
        if matches!(level, Level::Functional(_)) {
            let grid = match self.job.program {
                Program::Gaussian => "Gaussian 16's default grid is UltraFine",
                Program::Orca => "ORCA's default grid is DEFGRID2",
                Program::Pyscf => "PySCF integrates on its own default grid",
            };
            self.differ(
                "integration grid",
                format!(
                    "{grid}; the native job integrates on the native default (engine.grid). \
                     Total energies of the two agree only as far as both grids are converged"
                ),
            );
            if self.job.program == Program::Orca && !self.exact_fock {
                self.differ(
                    "density fitting",
                    "ORCA's manual makes the COSX approximation the default for DFT whenever \
                     exact exchange is needed, and the deck does not turn it off (NOCOSX, \
                     NORI); ORCA 6.1.1 ran a B3LYP deck of this kind with RI-J (def2/J) and \
                     COSX both on, other functionals were not run. The native Fock build is \
                     exact",
                );
            }
        }
        self.differ(
            "SCF convergence",
            format!(
                "{program} stops its SCF by its own criteria and the native SCF by \
                 engine.convergence; the two energies agree to the looser of the two"
            ),
        );
        if let Some(native) = basis {
            self.differ(
                "basis-set data",
                format!(
                    "{native} is taken from the vendored library (Basis Set Exchange data); \
                     {program}'s built-in set of that name was not compared with it"
                ),
            );
        }
        match self.job.task {
            Task::SinglePoint => {}
            Task::Gradient => self.differ(
                "gradient",
                "how the native gradient is evaluated, analytically or by finite differences \
                 (task.step), is the native engine's choice and not the deck's",
            ),
            Task::Optimize | Task::OptimizeThenFrequencies => self.differ(
                "optimisation",
                "the optimiser, its coordinates and its convergence criteria are the native \
                 ones (engine.opt); the two programs stop at slightly different geometries",
            ),
            Task::Frequencies => self.differ(
                "frequencies",
                "the native Hessian is numerical unless engine.hessian_response asks for the \
                 analytic one; frequencies agree to the accuracy of that differentiation",
            ),
        }
    }

    /// The native method name for a level and the deck's spin restriction.
    fn method(&mut self, level: Level) -> Option<&'static str> {
        let open_shell = self.job.multiplicity != 1;
        match (level, self.job.reference) {
            (Level::Correlated(name), None | Some(Reference::Restricted)) if !open_shell => {
                Some(name)
            }
            (Level::Correlated("MP2"), None | Some(Reference::Unrestricted)) if open_shell => {
                Some("MP2")
            }
            (Level::Correlated(name), reference) => {
                self.block(
                    name,
                    format!(
                        "{name} at multiplicity {} with {} is not a combination this \
                         translation maps: the native {name} takes a closed-shell RHF \
                         reference{}",
                        self.job.multiplicity,
                        match reference {
                            None => "the program's default reference",
                            Some(Reference::Restricted) => "a restricted reference",
                            Some(Reference::Unrestricted) => "an unrestricted reference",
                            Some(Reference::RestrictedOpen) => {
                                "a restricted open-shell reference"
                            }
                        },
                        if name == "MP2" {
                            ", or a UHF one on an open shell"
                        } else {
                            ""
                        }
                    ),
                );
                None
            }
            (Level::Functional(_), Some(Reference::RestrictedOpen)) => {
                self.block(
                    "restricted open-shell Kohn-Sham",
                    "the native ROHF takes no functional",
                );
                None
            }
            (_, None) => Some("HF"),
            (_, Some(Reference::Restricted)) => Some("RHF"),
            (_, Some(Reference::Unrestricted)) => Some("UHF"),
            (_, Some(Reference::RestrictedOpen)) => Some("ROHF"),
        }
    }
}

/// The geometry as headerless `xyz` text, in ångström.
fn geometry(job: &ForeignJob) -> Result<String> {
    let mut text = String::new();
    for atom in &job.molecule.atoms {
        let [x, y, z] = [atom.position.x, atom.position.y, atom.position.z]
            .map(|bohr| shortest(Length::bohr(bohr).as_angstrom()));
        let _ = writeln!(text, "{} {x} {y} {z}", atom.symbol()?);
    }
    Ok(text)
}

/// A method written with options that the Gaussian reader left unmapped
/// because it stood alone in the route: `MP2(Full)`, `CCSD(T,FC)`.
fn stray_method(job: &ForeignJob) -> Option<(usize, String)> {
    if job.program != Program::Gaussian || job.method.is_some() {
        return None;
    }
    let mut found = job
        .unmapped
        .iter()
        .enumerate()
        .filter_map(|(index, written)| {
            let (name, options) = method_and_options(written);
            (!options.is_empty() && matches!(name.as_str(), "mp2" | "ccsd" | "ccsd(t)"))
                .then(|| (index, written.clone()))
        });
    let first = found.next()?;
    found.next().is_none().then_some(first)
}

/// Translate a deck that was read into a native job definition.
///
/// The job is present exactly when the report's `blocking` list is empty;
/// see the module documentation for what each list holds and for the tables
/// the names are translated by.
///
/// # Errors
/// [`QError::Cancelled`] from the context, and [`QError::Internal`] if the
/// job document cannot be built. A deck that cannot be translated is not an
/// error of this function: it is a [`Translation`] with no job and a report
/// that says why, and [`Translation::into_job`] is where it becomes one.
#[allow(
    clippy::too_many_lines,
    reason = "one pass over the parts of a deck, in order"
)]
pub fn run(ctx: &Ctx, job: &ForeignJob) -> Result<Translation> {
    ctx.check_cancelled()?;
    let program = job.program;
    let mut t = Translator {
        job,
        report: Report::default(),
        pure_d: None,
        pure_f: None,
        frozen: None,
        exact_fock: false,
        dielectric: None,
        cpcm_keyword: false,
    };

    for (key, value) in &job.resources {
        t.ignore(
            if value.is_empty() {
                format!("%{key}")
            } else {
                format!("%{key}={value}")
            },
            "a resource or file directive; the native engine takes its threads, memory and \
             file names from its own configuration",
        );
    }
    let stray = stray_method(job);
    for (index, written) in job.unmapped.iter().enumerate() {
        if index.is_multiple_of(crate::text::CANCEL_STRIDE) {
            ctx.check_cancelled()?;
        }
        if stray.as_ref().is_some_and(|(at, _)| *at == index) {
            continue;
        }
        t.unmapped(written);
    }
    for (name, body) in &job.blocks {
        if program == Program::Orca && name == "cpcm" {
            t.orca_cpcm(body);
        }
    }

    // Method, with Gaussian's documented default and options on the name.
    let written_method = stray
        .map(|(_, written)| written)
        .or_else(|| job.method.clone())
        .map(|written| match program {
            // An `xc` string may be spaced: `lda, vwn`.
            Program::Pyscf => written.chars().filter(|c| !c.is_whitespace()).collect(),
            Program::Gaussian | Program::Orca => written,
        });
    let (name, options) = match &written_method {
        Some(written) => method_and_options(written),
        None if program == Program::Gaussian => {
            t.report.defaults.push(entry(
                "method",
                "the route names none; Gaussian's default is Hartree-Fock",
            ));
            ("hf".to_owned(), Vec::new())
        }
        None => {
            t.block("method", "the deck names none");
            (String::new(), Vec::new())
        }
    };
    let level = if name.is_empty() {
        None
    } else {
        match level(program, &name) {
            Ok(level) => Some(level),
            Err(why) => {
                t.block(written_method.as_deref().unwrap_or(&name), why);
                None
            }
        }
    };
    let method = level.and_then(|level| t.method(level));
    let frozen_core = if let Some(Level::Correlated(_)) = level {
        t.frozen_core(&options)
    } else {
        for option in &options {
            t.block(
                option.as_str(),
                "an option on a method that takes none here",
            );
        }
        if let Some(freeze) = t.frozen {
            t.block(
                if freeze { "FrozenCore" } else { "NoFrozenCore" },
                "a frozen-core keyword on a method with no correlation treatment",
            );
        }
        None
    };
    if let (Some(level), Some(method)) = (level, method) {
        let functional = match level {
            Level::Functional(native) => format!(", method.functional = \"{native}\""),
            _ => String::new(),
        };
        t.map(
            written_method.as_deref().unwrap_or("hf"),
            format!("method.method = \"{method}\"{functional}"),
        );
    }

    let basis = t.basis();
    if let Some((native, set)) = &basis {
        t.harmonics(native, set);
    }

    // Solvent: an explicit dielectric and nothing else.
    let solvent = match (t.cpcm_keyword, t.dielectric) {
        (_, Some(eps)) => {
            if matches!(level, Some(Level::Correlated(_)))
                || job.reference == Some(Reference::RestrictedOpen)
            {
                t.block(
                    "%cpcm",
                    "the native solvent models run with RHF, UHF and Kohn-Sham only",
                );
            }
            t.map(
                "%cpcm epsilon",
                format!(
                    "method.solvent = \"cpcm\", method.dielectric = {}",
                    shortest(eps)
                ),
            );
            t.differ(
                "solvent cavity",
                "ORCA builds its cavity and discretises its surface in its own way; the native \
                 cavity is scaled van der Waals spheres (method.cavity). Solvation energies of \
                 the two agree to the accuracy of the model, not to digits",
            );
            Some(eps)
        }
        (true, None) => {
            t.block(
                "CPCM",
                "the deck asks for CPCM without an explicit dielectric constant (`%cpcm epsilon \
                 … end`)",
            );
            None
        }
        (false, None) => None,
    };

    let prop = match job.task {
        Task::SinglePoint => "energy",
        Task::Gradient => "gradient",
        Task::Optimize => "optimize",
        Task::Frequencies => "frequencies",
        Task::OptimizeThenFrequencies => {
            t.block(
                "optimisation followed by frequencies",
                "a native job has one task; run the optimisation, then a frequencies job at the \
                 geometry it returns",
            );
            "optimize"
        }
    };
    t.map(
        match job.task {
            Task::SinglePoint => "single point",
            Task::Gradient => "gradient",
            Task::Optimize | Task::OptimizeThenFrequencies => "optimisation",
            Task::Frequencies => "frequencies",
        },
        format!("task.prop = \"{prop}\""),
    );
    t.map(
        "charge and multiplicity",
        format!(
            "mol.charge = {}, mol.mult = {}",
            job.charge, job.multiplicity
        ),
    );
    if let Some(level) = level {
        t.standing_differences(level, basis.as_ref().map(|(native, _)| *native));
    }
    t.differ(
        "coordinates",
        "written in ångström from the bohr values the reader stored; a coordinate can differ \
         from the deck's in its last bit",
    );

    let mut report = t.report;
    let built = match (method, level, &basis) {
        (Some(method), Some(level), Some((native, _))) if report.blocking.is_empty() => {
            let document = serde_json::json!({
                "mol": {
                    "geom": geometry(job)?,
                    "charge": job.charge,
                    "mult": job.multiplicity,
                    "format": "xyz",
                },
            });
            let mut spec: JobSpec =
                serde_json::from_value(document).map_err(|error| QError::Internal {
                    location: FORMAT.into(),
                    message: format!("the job document does not parse: {error}"),
                })?;
            prop.clone_into(&mut spec.task.prop);
            method.clone_into(&mut spec.method.method);
            (*native).clone_into(&mut spec.method.basis);
            if let Level::Functional(functional) = level {
                functional.clone_into(&mut spec.method.functional);
            }
            spec.method.frozen_core = frozen_core;
            if let Some(eps) = solvent {
                "cpcm".clone_into(&mut spec.method.solvent);
                spec.method.dielectric = Some(eps);
            }
            Some(spec)
        }
        _ => None,
    };
    if built.is_none() && report.blocking.is_empty() {
        report.blocking.push(entry(
            "deck",
            "no method, level or basis could be established",
        ));
    }
    Ok(Translation { job: built, report })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_come_off_a_method_name_and_the_triples_stay_on() {
        let parsed = |s: &str| method_and_options(s);
        assert_eq!(parsed("MP2"), ("mp2".into(), vec![]));
        assert_eq!(parsed("MP2(Full)"), ("mp2".into(), vec!["full".into()]));
        assert_eq!(parsed("mp2=fc"), ("mp2".into(), vec!["fc".into()]));
        assert_eq!(parsed("CCSD(T)"), ("ccsd(t)".into(), vec![]));
        assert_eq!(
            parsed("ccsd(t,full)"),
            ("ccsd(t)".into(), vec!["full".into()])
        );
        assert_eq!(parsed("ccsd(fc)"), ("ccsd".into(), vec!["fc".into()]));
        assert_eq!(parsed("b3lyp/g"), ("b3lyp/g".into(), vec![]));
    }

    #[test]
    fn a_functional_is_native_only_where_its_definition_is() {
        let of = |program, name| functional(program, name);
        // The VWN ambiguity, program by program.
        assert!(matches!(of(Program::Gaussian, "b3lyp"), Some(Err(_))));
        assert_eq!(of(Program::Orca, "b3lyp"), Some(Ok("B3LYP")));
        assert!(matches!(of(Program::Orca, "b3lyp/g"), Some(Err(_))));
        assert!(matches!(of(Program::Pyscf, "b3lyp"), Some(Err(_))));
        assert_eq!(of(Program::Pyscf, "b3lyp5"), Some(Ok("B3LYP")));
        assert!(matches!(of(Program::Gaussian, "svwn"), Some(Err(_))));
        assert_eq!(of(Program::Gaussian, "svwn5"), Some(Ok("SVWN")));
        assert_eq!(of(Program::Pyscf, "lda,vwn"), Some(Ok("SVWN")));
        assert!(matches!(of(Program::Pyscf, "lda"), Some(Err(_))));
        assert!(matches!(of(Program::Orca, "lda"), Some(Err(_))));
        // One program's spelling is not another's.
        assert_eq!(of(Program::Gaussian, "pbepbe"), Some(Ok("PBE")));
        assert_eq!(of(Program::Gaussian, "pbe"), None);
        assert_eq!(of(Program::Gaussian, "pbe0"), None);
        assert_eq!(of(Program::Orca, "pbe0"), Some(Ok("PBE0")));
        assert_eq!(of(Program::Orca, "pbepbe"), None);
        for program in [Program::Gaussian, Program::Orca, Program::Pyscf] {
            assert_eq!(of(program, "blyp"), Some(Ok("BLYP")));
            assert_eq!(of(program, "m062x"), None);
        }
    }

    #[test]
    fn the_orca_core_table_is_the_manuals() {
        // Table 7.15, read as the periodic table it prints, row by row: H, He
        // 0; Li, Be 0; B-Ne 2; Na, Mg 2; Al-Ar 10; K-Zn 10; Ga-Kr 18; Rb, Sr
        // 18; Y-Cd 28; In-Xe 36; Cs, Ba 36; Lu-Hg 46; Tl-Rn 68; and the
        // lanthanide row La-Yb 36 (Lu sits in the sixth row's group 3).
        let mut expected = vec![0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 10, 10, 10, 10, 10, 10];
        for (count, core) in [
            (12, 10), // K-Zn
            (8, 18),  // Ga-Sr
            (10, 28), // Y-Cd
            (8, 36),  // In-Ba
            (14, 36), // La-Yb
            (10, 46), // Lu-Hg
            (6, 68),  // Tl-Rn
        ] {
            expected.extend(std::iter::repeat_n(core, count));
        }
        assert_eq!(expected.len(), 86);
        for (z, want) in (1..=86).zip(expected) {
            assert_eq!(orca_core_electrons(z), Some(want), "Z = {z}");
        }
        // Fr is 68 in the table, but the element table stops at Rn.
        assert_eq!(orca_core_electrons(87), None);
        assert_eq!(orca_core_electrons(0), None);
    }

    /// Gaussian's `FC` from its "FC, Full" page: the two conventions agree
    /// through Ca and on the alkali and alkaline-earth atoms, and part at the
    /// transition metals, lanthanides and the p-block from Ga on.
    #[test]
    fn the_gaussian_core_rule_is_the_manuals() {
        for g2 in [false, true] {
            assert_eq!(gaussian_core_electrons(1, g2), Some(0));
            assert_eq!(gaussian_core_electrons(3, g2), Some(2));
            assert_eq!(gaussian_core_electrons(11, g2), Some(10));
            assert_eq!(gaussian_core_electrons(18, g2), Some(10));
            // "the outer s and p core orbitals of 3rd row and later alkali
            // and alkaline earth atoms are not frozen": the largest noble-gas
            // core less its outermost s and p shells.
            assert_eq!(gaussian_core_electrons(19, g2), Some(10));
            assert_eq!(gaussian_core_electrons(20, g2), Some(10));
            assert_eq!(gaussian_core_electrons(37, g2), Some(28));
            assert_eq!(gaussian_core_electrons(38, g2), Some(28));
            assert_eq!(gaussian_core_electrons(55, g2), Some(46));
            assert_eq!(gaussian_core_electrons(56, g2), Some(46));
            assert_eq!(gaussian_core_electrons(87, g2), None);
        }
        // FreezeNobleGasCore: the largest noble-gas core below the atom.
        for (z, core) in [
            (26, 18),
            (35, 18),
            (36, 18),
            (39, 36),
            (53, 36),
            (54, 36),
            (57, 54),
            (79, 54),
            (86, 54),
        ] {
            assert_eq!(gaussian_core_electrons(z, false), Some(core), "Z = {z}");
        }
        // FreezeG2: "d orbitals of main group elements are frozen".
        assert_eq!(gaussian_core_electrons(35, true), Some(28));
        assert_eq!(gaussian_core_electrons(53, true), Some(46));
        // Not stated: transition metals, lanthanides, and Tl-Rn's 4f.
        for z in [26, 39, 48, 57, 64, 71, 79, 81, 86] {
            assert_eq!(gaussian_core_electrons(z, true), None, "Z = {z}");
        }
        assert!(gaussian_g2_family("6-31G*"));
        assert!(gaussian_g2_family("6-311G**"));
        assert!(!gaussian_g2_family("cc-pVDZ"));
        assert!(!gaussian_g2_family("STO-3G"));
    }

    /// With an ECP the table core counts the replaced electrons, so what is
    /// frozen among the explicit ones is the difference: ORCA's 68 for Tl
    /// over a 60-electron ECP leaves 8, its 28 for Ag over a 28-electron ECP
    /// leaves none, and its 18 for Rb under a 28-electron ECP is a case the
    /// manual does not cover.
    #[test]
    fn an_ecp_core_is_taken_off_the_frozen_core() {
        assert_eq!(frozen_explicit_electrons(68, 60), Some(8));
        assert_eq!(frozen_explicit_electrons(28, 28), Some(0));
        assert_eq!(frozen_explicit_electrons(18, 28), None);
        assert_eq!(frozen_explicit_electrons(10, 0), Some(10));
        // ORCA's own example: 60 in the ECP and 8 more frozen is NewNCore 68.
        assert_eq!(
            frozen_explicit_electrons(orca_core_electrons(83).unwrap(), 60),
            Some(8)
        );
    }

    #[test]
    fn the_programs_defaults_for_d_and_f_functions() {
        assert!(!program_is_pure(Program::Gaussian, "6-31G*", 2));
        assert!(!program_is_pure(Program::Gaussian, "6-31G**", 2));
        assert!(program_is_pure(Program::Gaussian, "6-31G*", 3));
        assert!(program_is_pure(Program::Gaussian, "cc-pVDZ", 2));
        assert!(program_is_pure(Program::Gaussian, "STO-3G", 2));
        assert!(program_is_pure(Program::Orca, "6-31G*", 2));
        assert!(program_is_pure(Program::Pyscf, "6-31G*", 2));
    }
}

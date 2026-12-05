//! `calibrate`: measure the accuracy contract's ladder and write the calibration.
//!
//! # What it measures, and against what
//!
//! Every rung of [`qemicore_workflow::contract::WAVEFUNCTION_LADDER`] is run on a fixed set
//! of closed-shell reactions, and each cheaper rung's reaction energies are
//! compared with the **top rung's**. Native empirical median/score fitting
//! produces benchmark intervals at a nominal coverage; the same observations
//! fit both quantities, so these are not split-conformal predictive certificates.
//! The separate `--set dft-ladder` mode measures five functionals against actual
//! native `MP2/cc-pV[DT]Z` jobs and records every canonical request.
//!
//! The reference is the top of the ladder because it is the best this build can
//! do. That bounds what the calibration can honestly say — see
//! `qemicore_uq::calibration` — and it is why the top rung itself is *not* in
//! the output: its own error against CCSD(T) or experiment is a number this
//! engine cannot measure, and writing one down would be inventing it.
//!
//! # Fixed geometries and the scope of the comparison
//!
//! Every species uses one geometry at every level. The residual of a rung is
//! therefore a *level-versus-level* difference at a common structure, and the
//! geometry is held fixed. This does not establish cancellation of geometry
//! error or transfer to other geometries; these structures define the benchmark,
//! not independently validated equilibrium-geometry references.
//!
//! # The reserved design had the fitting in Python
//!
//! `tools/calibrate/README.md` anticipated a Python fitting stack outside the
//! Rust core. The fit turned out to be twenty lines of order statistics, and
//! keeping it in `qemicore-uq` means the contract consumes it without a Python
//! dependency and CI tests it. That is a deliberate departure, recorded here.
//!
//! # The ladder rung is derived, and the derivation is proved
//!
//! `cc-pV[DT]Z` means cc-pVDZ and cc-pVTZ run again and extrapolated. Running
//! it directly would repeat the two most expensive rungs of this calibration
//! for no new information, so [`derive_ladder`] applies the workflow's own
//! extrapolation to the component energies already in hand — and then runs the
//! real ladder job on the species in [`VERIFY`] and refuses to write a
//! calibration if the two disagree beyond [`LADDER_TOLERANCE`].
//!
//! # Memory ceiling
//!
//! This engine's SCF holds the dense `n⁴` integral tensor, and a species that
//! needs more of it than the machine can spare turns a minutes-long run into a
//! stalled one. The first attempt at this calibration spent an hour faulting
//! SiF4's 4.5 GB cc-pVTZ tensor in page by page on a full laptop; the second,
//! without SiF4, spent eighteen minutes on CH3Cl's 1 GB one and had five
//! larger species still to go. So the context is given [`MEMORY_LIMIT`], the
//! preflight refuses any species/basis pair whose dense tensor exceeds it
//! *before* any SCF runs, and the species are small by construction: BH2F,
//! PH2F and SiO stand where BF3, PF3 and SiF4 would, and the two-carbon and
//! six-atom species are out. The set grows when the engine stops holding
//! `n⁴` integrals in memory, not before.
//!
//! # Usage
//!
//! ```text
//! cargo run --release -p calibrate                # writes data/benchmarks/ladder-reactions.json
//! cargo run --release -p calibrate -- --dry-run   # preflight only: every species at every basis
//! cargo run --release -p calibrate -- --coverage 0.95
//! calibrate split source.json plan.json new-artifact.json
//! calibrate verify-split new-artifact.json
//! calibrate estimate-split new-artifact.json request.json new-estimate.json
//! calibrate measure-split molecular-request.json new-measurements.json
//! calibrate ingest-set my-benchmark.json new-calibration.json   # a benchmark/0.1 file you hold
//! calibrate geometry-envelope [--check]   # data/benchmarks/geometry-envelopes.json, no SCF
//! calibrate --set w4-11-classes [--check] # data/benchmarks/w4-11-spin-classes.json, no SCF
//! calibrate --set w4-11-rows [--check]    # data/benchmarks/w4-11-row-classes.json, no SCF
//! calibrate --set w4-11-reference-classes [--check] [--limit N]
//!                                         # data/benchmarks/w4-11-reference-classes.json;
//!                                         # reruns the set unless --check
//! calibrate --set w4-11-composite [--limit N]
//!                                         # the contract's coupled-cluster composite on the
//!                                         # closed-shell species:
//!                                         # data/benchmarks/w4-11-composite-hydrogenation-calibration.json
//! calibrate --set w4-11-composite-rows [--check]
//!                                         # data/benchmarks/w4-11-composite-row-classes.json, no SCF
//! ```

mod dft;
mod envelope;
mod fci;
mod ingest;
mod measure;
mod split;
mod w4;

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::time::Instant;

use qemicore_basis::BasisSet;
use qemicore_basis::auto::ladder;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::units::Energy;
use qemicore_common::{QError, Result};
use qemicore_mol::io::{self, Format};
use qemicore_uq::calibration::{Calibration, ErrorModel, SCHEMA};
use qemicore_workflow::contract::{Rung, WAVEFUNCTION_LADDER as LADDER};

/// Where the calibration is written, relative to the workspace root.
const OUTPUT: &str = "data/benchmarks/ladder-reactions.json";

/// Default coverage of the recorded intervals.
const COVERAGE: f64 = 0.90;

/// The largest single allocation any species may ask for, so a calibration
/// fits on a busy laptop rather than on an empty workstation. The preflight
/// applies it to the dense integral tensor, which is the biggest thing an SCF
/// here allocates; see the module note for what larger tensors cost in practice.
const MEMORY_LIMIT: u64 = 1 << 30;

/// Species whose ladder rung is also run for real, to prove the derivation.
/// Cheap ones, because each is a full extra ladder job; varied ones, because
/// the check should see more than one element and one bond.
const VERIFY: &[&str] = &["H2", "HF", "H2O", "NH3"];

/// How far a derived ladder energy may sit from the workflow's own, Hartree.
/// Both apply the same extrapolation to the same numbers, so the honest
/// tolerance is round-off, not chemistry.
const LADDER_TOLERANCE: f64 = 1e-8;

/// A closed-shell species at a fixed geometry, Angstrom.
struct Species {
    name: &'static str,
    xyz: &'static str,
}

/// A balanced reaction: negative coefficients are reactants.
struct Reaction {
    name: &'static str,
    terms: &'static [(i32, &'static str)],
}

/// Geometries are near the experimental ones and fixed at every level; see the
/// module note on why their accuracy does not matter to a level-vs-level
/// residual. Every species is a closed-shell singlet, because MP2 here is.
const SPECIES: &[Species] = &[
    Species {
        name: "H2",
        xyz: "H 0 0 0\nH 0 0 0.741",
    },
    Species {
        name: "N2",
        xyz: "N 0 0 0\nN 0 0 1.098",
    },
    Species {
        name: "F2",
        xyz: "F 0 0 0\nF 0 0 1.412",
    },
    Species {
        name: "Cl2",
        xyz: "Cl 0 0 0\nCl 0 0 1.988",
    },
    Species {
        name: "HF",
        xyz: "H 0 0 0\nF 0 0 0.917",
    },
    Species {
        name: "HCl",
        xyz: "H 0 0 0\nCl 0 0 1.275",
    },
    Species {
        name: "ClF",
        xyz: "Cl 0 0 0\nF 0 0 1.628",
    },
    Species {
        name: "CO",
        xyz: "C 0 0 0\nO 0 0 1.128",
    },
    Species {
        name: "CS",
        xyz: "C 0 0 0\nS 0 0 1.535",
    },
    Species {
        name: "LiH",
        xyz: "Li 0 0 0\nH 0 0 1.596",
    },
    Species {
        name: "LiF",
        xyz: "Li 0 0 0\nF 0 0 1.564",
    },
    Species {
        name: "LiCl",
        xyz: "Li 0 0 0\nCl 0 0 2.021",
    },
    Species {
        name: "NaH",
        xyz: "Na 0 0 0\nH 0 0 1.887",
    },
    Species {
        name: "NaF",
        xyz: "Na 0 0 0\nF 0 0 1.926",
    },
    Species {
        name: "NaCl",
        xyz: "Na 0 0 0\nCl 0 0 2.361",
    },
    Species {
        name: "H2O",
        xyz: "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692",
    },
    Species {
        name: "H2S",
        xyz: "S 0 0 0.1030\nH 0 0.9616 -0.8233\nH 0 -0.9616 -0.8233",
    },
    Species {
        name: "NH3",
        xyz: "N 0 0 0.1128\nH 0 0.9379 -0.2632\nH 0.8123 -0.4690 -0.2632\nH -0.8123 -0.4690 -0.2632",
    },
    Species {
        name: "PH3",
        xyz: "P 0 0 0.1268\nH 0 1.1932 -0.5913\nH 1.0334 -0.5966 -0.5913\nH -1.0334 -0.5966 -0.5913",
    },
    Species {
        name: "CH4",
        xyz: "C 0 0 0\nH 0.6276 0.6276 0.6276\nH -0.6276 -0.6276 0.6276\nH -0.6276 0.6276 -0.6276\nH 0.6276 -0.6276 -0.6276",
    },
    Species {
        name: "SiH4",
        xyz: "Si 0 0 0\nH 0.8544 0.8544 0.8544\nH -0.8544 -0.8544 0.8544\nH -0.8544 0.8544 -0.8544\nH 0.8544 -0.8544 -0.8544",
    },
    Species {
        name: "CO2",
        xyz: "C 0 0 0\nO 0 0 1.160\nO 0 0 -1.160",
    },
    Species {
        name: "OCS",
        xyz: "C 0 0 0\nO 0 0 1.156\nS 0 0 -1.561",
    },
    Species {
        name: "SO2",
        xyz: "S 0 0 0.3704\nO 0 1.2376 -0.3704\nO 0 -1.2376 -0.3704",
    },
    Species {
        name: "HCN",
        xyz: "H 0 0 0\nC 0 0 1.066\nN 0 0 2.219",
    },
    Species {
        name: "HOCl",
        xyz: "O 0 0 0\nH 0.9413 0.2085 0\nCl -0.3660 1.6499 0",
    },
    Species {
        name: "C2H2",
        xyz: "C 0 0 0.6015\nC 0 0 -0.6015\nH 0 0 1.6645\nH 0 0 -1.6645",
    },
    Species {
        name: "H2CO",
        xyz: "C 0 0 0\nO 0 0 1.205\nH 0 0.9441 -0.5884\nH 0 -0.9441 -0.5884",
    },
    Species {
        name: "BH3",
        xyz: "B 0 0 0\nH 0 1.190 0\nH 1.0306 -0.595 0\nH -1.0306 -0.595 0",
    },
    // The monofluorides stand in for BF3, PF3 and SiF4, whose cc-pVTZ dense
    // tensors are 1.7 to 4.5 GB; see the module note. Each keeps the bond the
    // trifluoride would have brought, at 88 to 92 functions.
    Species {
        name: "BH2F",
        xyz: "B 0 0 0\nF 0 0 1.321\nH 1.0200 0 -0.6129\nH -1.0200 0 -0.6129",
    },
    Species {
        name: "PH2F",
        xyz: "P 0 0 0\nF 0 0 1.600\nH 0.9710 1.0215 -0.1731\nH 0.9710 -1.0215 -0.1731",
    },
    Species {
        name: "SiO",
        xyz: "Si 0 0 0\nO 0 0 1.510",
    },
];

/// Balanced, closed-shell, over the species above. Hydrogenations, halogen
/// exchanges and salt metatheses — the kinds of reaction the contract's
/// "relative energy" claim is about.
const REACTIONS: &[Reaction] = &[
    Reaction {
        name: "N2 + 3 H2 -> 2 NH3",
        terms: &[(-1, "N2"), (-3, "H2"), (2, "NH3")],
    },
    Reaction {
        name: "F2 + H2 -> 2 HF",
        terms: &[(-1, "F2"), (-1, "H2"), (2, "HF")],
    },
    Reaction {
        name: "Cl2 + H2 -> 2 HCl",
        terms: &[(-1, "Cl2"), (-1, "H2"), (2, "HCl")],
    },
    Reaction {
        name: "F2 + Cl2 -> 2 ClF",
        terms: &[(-1, "F2"), (-1, "Cl2"), (2, "ClF")],
    },
    Reaction {
        name: "CO + H2 -> H2CO",
        terms: &[(-1, "CO"), (-1, "H2"), (1, "H2CO")],
    },
    Reaction {
        name: "CO + H2O -> CO2 + H2",
        terms: &[(-1, "CO"), (-1, "H2O"), (1, "CO2"), (1, "H2")],
    },
    Reaction {
        name: "CO + 3 H2 -> CH4 + H2O",
        terms: &[(-1, "CO"), (-3, "H2"), (1, "CH4"), (1, "H2O")],
    },
    Reaction {
        name: "CO2 + 4 H2 -> CH4 + 2 H2O",
        terms: &[(-1, "CO2"), (-4, "H2"), (1, "CH4"), (2, "H2O")],
    },
    Reaction {
        name: "C2H2 + 3 H2 -> 2 CH4",
        terms: &[(-1, "C2H2"), (-3, "H2"), (2, "CH4")],
    },
    Reaction {
        name: "HCN + 3 H2 -> CH4 + NH3",
        terms: &[(-1, "HCN"), (-3, "H2"), (1, "CH4"), (1, "NH3")],
    },
    Reaction {
        name: "CS + 3 H2 -> CH4 + H2S",
        terms: &[(-1, "CS"), (-3, "H2"), (1, "CH4"), (1, "H2S")],
    },
    Reaction {
        name: "OCS + H2 -> CO + H2S",
        terms: &[(-1, "OCS"), (-1, "H2"), (1, "CO"), (1, "H2S")],
    },
    Reaction {
        name: "SO2 + 3 H2 -> H2S + 2 H2O",
        terms: &[(-1, "SO2"), (-3, "H2"), (1, "H2S"), (2, "H2O")],
    },
    Reaction {
        name: "HOCl + H2 -> H2O + HCl",
        terms: &[(-1, "HOCl"), (-1, "H2"), (1, "H2O"), (1, "HCl")],
    },
    Reaction {
        name: "SiO + 3 H2 -> SiH4 + H2O",
        terms: &[(-1, "SiO"), (-3, "H2"), (1, "SiH4"), (1, "H2O")],
    },
    Reaction {
        name: "PH3 + HF -> PH2F + H2",
        terms: &[(-1, "PH3"), (-1, "HF"), (1, "PH2F"), (1, "H2")],
    },
    Reaction {
        name: "BH3 + HF -> BH2F + H2",
        terms: &[(-1, "BH3"), (-1, "HF"), (1, "BH2F"), (1, "H2")],
    },
    Reaction {
        name: "LiH + HF -> LiF + H2",
        terms: &[(-1, "LiH"), (-1, "HF"), (1, "LiF"), (1, "H2")],
    },
    Reaction {
        name: "LiF + HCl -> LiCl + HF",
        terms: &[(-1, "LiF"), (-1, "HCl"), (1, "LiCl"), (1, "HF")],
    },
    Reaction {
        name: "NaH + HCl -> NaCl + H2",
        terms: &[(-1, "NaH"), (-1, "HCl"), (1, "NaCl"), (1, "H2")],
    },
    Reaction {
        name: "NaCl + HF -> NaF + HCl",
        terms: &[(-1, "NaCl"), (-1, "HF"), (1, "NaF"), (1, "HCl")],
    },
];

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let outcome = if args.first().is_some_and(|arg| arg == "measure-split") {
        measure::dispatch(&args)
    } else if args.first().is_some_and(|arg| arg == "ingest-set") {
        ingest::dispatch(&args)
    } else if args.first().is_some_and(|arg| arg == "geometry-envelope") {
        envelope::dispatch(&args)
    } else if matches!(
        args.first().map(String::as_str),
        Some("split" | "verify-split" | "estimate-split")
    ) {
        split::dispatch(&args)
    } else {
        Options::parse(&args).and_then(|options| match options.set.as_deref() {
            None => run(options.dry_run, options.coverage),
            Some("w4-11") => {
                workspace_root().and_then(|root| w4::run(&root, options.coverage, options.limit))
            }
            Some("w4-11-classes") => workspace_root()
                .and_then(|root| w4::classes::run(&root, options.coverage, options.check)),
            Some("w4-11-rows") => workspace_root()
                .and_then(|root| w4::rows::run(&root, options.coverage, options.check)),
            Some("w4-11-reference-classes") => workspace_root().and_then(|root| {
                w4::reference::run(&root, options.coverage, options.check, options.limit)
            }),
            Some("w4-11-composite") => workspace_root()
                .and_then(|root| w4::composite::run(&root, options.coverage, options.limit)),
            Some("w4-11-composite-rows") => workspace_root()
                .and_then(|root| w4::composite::run_rows(&root, options.coverage, options.check)),
            Some("fci") => workspace_root().and_then(|root| fci::run(&root, options.coverage)),
            Some("dft-ladder") => workspace_root()
                .and_then(|root| dft::run(&root, options.coverage, options.dry_run, options.limit)),
            _ => unreachable!("validated by Options::parse"),
        })
    };
    if let Err(error) = outcome {
        eprintln!("calibrate: {error}");
        std::process::exit(1);
    }
}

/// Every value `--set` takes.
const SETS: [&str; 8] = [
    "w4-11",
    "w4-11-classes",
    "w4-11-rows",
    "w4-11-reference-classes",
    "w4-11-composite",
    "w4-11-composite-rows",
    "fci",
    "dft-ladder",
];

/// The sets `--dry-run` does not support.
const NO_DRY_RUN: [&str; 7] = [
    "w4-11",
    "w4-11-classes",
    "w4-11-rows",
    "w4-11-reference-classes",
    "w4-11-composite",
    "w4-11-composite-rows",
    "fci",
];
/// The sets `--check` applies to: those derived without running a species.
const CHECKED: [&str; 4] = [
    "w4-11-classes",
    "w4-11-rows",
    "w4-11-reference-classes",
    "w4-11-composite-rows",
];
/// The sets `--limit` applies to.
const LIMITED: [&str; 4] = [
    "w4-11",
    "w4-11-reference-classes",
    "w4-11-composite",
    "dft-ladder",
];

/// Parse and validate everything before dispatch: a misspelled option must
/// never silently start a calibration that writes committed benchmark data.
#[derive(Debug)]
struct Options {
    dry_run: bool,
    /// Derive and compare with the vendored file; write nothing.
    check: bool,
    coverage: f64,
    set: Option<String>,
    limit: Option<usize>,
}

impl Options {
    fn parse(args: &[String]) -> Result<Self> {
        let invalid = |message: String| QError::InvalidInput {
            field: "argv".into(),
            message,
        };
        let mut options = Self {
            dry_run: false,
            check: false,
            coverage: COVERAGE,
            set: None,
            limit: None,
        };
        let mut seen = std::collections::BTreeSet::new();
        let mut args = args.iter();
        while let Some(flag) = args.next() {
            if !seen.insert(flag) {
                return Err(invalid(format!("duplicate option {flag}")));
            }
            if flag == "--dry-run" {
                options.dry_run = true;
                continue;
            }
            if flag == "--check" {
                options.check = true;
                continue;
            }
            if !["--coverage", "--set", "--limit"].contains(&flag.as_str()) {
                return Err(invalid(format!("unknown option {flag:?}")));
            }
            let value = args
                .next()
                .filter(|v| !v.starts_with("--"))
                .ok_or_else(|| invalid(format!("{flag} requires a value")))?;
            match flag.as_str() {
                "--coverage" => options.coverage = parse_coverage(value)?,
                "--set" => {
                    if !SETS.contains(&value.as_str()) {
                        return Err(invalid(format!(
                            "unknown set {value:?}; expected one of {}",
                            SETS.join(", ")
                        )));
                    }
                    options.set = Some(value.clone());
                }
                "--limit" => {
                    let limit = value
                        .parse()
                        .map_err(|_| invalid("limit must be a positive integer".into()))?;
                    if limit == 0 {
                        return Err(invalid("limit must be a positive integer".into()));
                    }
                    options.limit = Some(limit);
                }
                _ => unreachable!(),
            }
        }
        let set_in = |sets: &[&str]| {
            options
                .set
                .as_deref()
                .is_some_and(|set| sets.contains(&set))
        };
        if options.dry_run && set_in(&NO_DRY_RUN) {
            return Err(invalid("--dry-run currently supports only the default ladder dataset; no calculations were run and no files were written".into()));
        }
        if options.check && !set_in(&CHECKED) {
            return Err(invalid(
                "--check applies only to --set w4-11-classes, w4-11-rows, \
                 w4-11-reference-classes or w4-11-composite-rows; no calculations were run and \
                 no files were written"
                    .into(),
            ));
        }
        if options.limit.is_some() && !set_in(&LIMITED) {
            return Err(invalid(
                "--limit applies only to --set w4-11, w4-11-reference-classes, w4-11-composite \
                 or dft-ladder"
                    .into(),
            ));
        }
        if options.check && options.limit.is_some() {
            return Err(invalid(
                "--check runs no species, so --limit has nothing to limit; no calculations were \
                 run and no files were written"
                    .into(),
            ));
        }
        Ok(options)
    }
}

/// A nominal coverage from the command line, for every mode that takes one:
/// finite and strictly inside (0, 1), or nothing is dispatched.
fn parse_coverage(value: &str) -> Result<f64> {
    let invalid = |message: &str| QError::InvalidInput {
        field: "argv".into(),
        message: message.into(),
    };
    let coverage: f64 = value.parse().map_err(|_| invalid("invalid coverage"))?;
    if !coverage.is_finite() || coverage <= 0.0 || coverage >= 1.0 {
        return Err(invalid(
            "coverage must be finite and strictly between 0 and 1",
        ));
    }
    Ok(coverage)
}

fn run(dry_run: bool, coverage: f64) -> Result<()> {
    let root = workspace_root()?;
    let ctx = Ctx::new().with_memory_limit(MEMORY_LIMIT);
    check_reactions_balance()?;
    preflight()?;
    if dry_run {
        return Ok(());
    }
    let energies = measure(&ctx)?;
    let calibration = fit(&energies, coverage)?;
    let path = root.join(OUTPUT);
    std::fs::write(&path, calibration.to_json()? + "\n")
        .map_err(|e| QError::io(path.display().to_string(), &e))?;
    eprintln!("calibrate: wrote {}", path.display());
    Ok(())
}

/// Every species at every basis the ladder names, BEFORE any SCF.
///
/// An unsupported element fails in milliseconds here and would fail ten
/// minutes in otherwise. A ladder rung like `cc-pV[DT]Z` names two bases.
fn preflight() -> Result<()> {
    // An unsupported element fails in milliseconds here and would fail ten
    // minutes in otherwise. A ladder rung like `cc-pV[DT]Z` names two bases.
    let mut bases: Vec<&str> = Vec::new();
    for rung in &LADDER {
        match qemicore_basis::auto::ladder::parse(rung.basis)? {
            Some(rungs) => bases.extend(rungs.iter().map(|r| r.basis)),
            None => bases.push(rung.basis),
        }
    }
    bases.sort_unstable();
    bases.dedup();
    let mut missing = Vec::new();
    let mut too_large = Vec::new();
    let mut largest = (0usize, String::new());
    for species in SPECIES {
        let mol = io::parse(&xyz_block(species), Format::Xyz, 0, 1)?;
        for basis in &bases {
            match BasisSet::build(basis, &mol) {
                Err(error) => missing.push(format!("{}/{basis}: {error}", species.name)),
                Ok(set) => {
                    let n = set.n_functions();
                    let gib = dense_gib(n);
                    if dense_bytes(n) > MEMORY_LIMIT {
                        too_large.push(format!(
                            "{}/{basis}: {n} functions, {gib:.2} GiB dense",
                            species.name
                        ));
                    }
                    if n > largest.0 {
                        largest = (n, format!("{}/{basis}", species.name));
                    }
                }
            }
        }
    }
    if !missing.is_empty() {
        return Err(QError::Unsupported {
            what: format!("{} species/basis pairs", missing.len()),
            hint: Some(missing.join("\n  ")),
        });
    }
    if !too_large.is_empty() {
        return Err(QError::Unsupported {
            what: format!(
                "{} species/basis pairs over the {:.0} GiB ceiling",
                too_large.len(),
                MEMORY_LIMIT as f64 / f64::from(1u32 << 30)
            ),
            hint: Some(too_large.join("\n  ")),
        });
    }
    eprintln!(
        "calibrate: preflight ok — {} species, {} reactions, {} rungs, bases {:?}; \
         largest {} at {} functions, {:.2} GiB dense",
        SPECIES.len(),
        REACTIONS.len(),
        LADDER.len(),
        bases,
        largest.1,
        largest.0,
        dense_gib(largest.0)
    );
    Ok(())
}

/// Bytes of the dense `n⁴` integral tensor, which is the allocation
/// `MEMORY_LIMIT` exists to bound.
fn dense_bytes(n: usize) -> u64 {
    (n as u64).pow(4) * std::mem::size_of::<f64>() as u64
}

fn dense_gib(n: usize) -> f64 {
    dense_bytes(n) as f64 / f64::from(1u32 << 30)
}

/// What one single point yields — enough to compose a ladder rung from.
#[derive(Clone, Copy)]
struct Point {
    total: f64,
    scf: f64,
    correlation: Option<f64>,
}

type Table = BTreeMap<(String, &'static str), Point>;

fn is_ladder(basis: &str) -> bool {
    matches!(ladder::parse(basis), Ok(Some(_)))
}

fn single_point(ctx: &Ctx, species: &Species, method: &str, basis: &str) -> Result<Point> {
    let spec = JobSpec::from_json(&format!(
        r#"{{"mol":{{"geom":{:?}}},"method":{{"method":{:?},"basis":{:?}}}}}"#,
        xyz_block(species),
        method,
        basis
    ))?;
    let result = qemicore_workflow::execute(ctx, &spec)?;
    if let Some(error) = result.error {
        return Err(error);
    }
    Ok(Point {
        total: result.energy.total,
        scf: result.energy.scf,
        correlation: result.energy.correlation,
    })
}

/// Species energies, one run per (species, plain rung), keyed by level and
/// name; ladder rungs are then derived from them, see [`derive_ladder`].
fn measure(ctx: &Ctx) -> Result<Table> {
    let started = Instant::now();
    let mut energies = Table::new();
    let plain: Vec<&Rung> = LADDER.iter().filter(|r| !is_ladder(r.basis)).collect();
    let total = SPECIES.len() * plain.len();
    let mut done = 0;
    for rung in plain {
        let level = Calibration::key(rung.method, rung.basis);
        for species in SPECIES {
            let point = single_point(ctx, species, rung.method, rung.basis)?;
            energies.insert((level.clone(), species.name), point);
            done += 1;
            eprintln!(
                "calibrate: {done}/{total}  {level:<14} {:<6} {:6.0}s",
                species.name,
                started.elapsed().as_secs_f64()
            );
        }
    }
    for rung in LADDER.iter().filter(|r| is_ladder(r.basis)) {
        derive_ladder(ctx, &mut energies, rung, started)?;
    }
    eprintln!(
        "calibrate: {total} single points plus {} ladder verifications in {:.0}s",
        VERIFY.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(energies)
}

/// A ladder rung's energies from the constituent rungs already measured,
/// composed the way `qemicore_workflow` composes them, then checked against the
/// real thing on the species in [`VERIFY`].
///
/// The workflow extrapolates the reference and correlation energies separately
/// (`extrapolate_reference`, `extrapolate_correlation`) and adds them; this does
/// the same to the same numbers. The check is what makes that a fact rather
/// than an assumption: the real ladder job runs its lower rungs with settings
/// of its own, and if those ever diverged from a plain run this is where it
/// would show.
fn derive_ladder(ctx: &Ctx, energies: &mut Table, rung: &Rung, started: Instant) -> Result<()> {
    let level = Calibration::key(rung.method, rung.basis);
    let rungs = ladder::parse(rung.basis)?.expect("derive_ladder is called for ladder bases only");
    for species in SPECIES {
        let mut reference = Vec::new();
        let mut correlated = Vec::new();
        for constituent in &rungs {
            let key = (
                Calibration::key(rung.method, constituent.basis),
                species.name,
            );
            let point = energies
                .get(&key)
                .copied()
                .ok_or_else(|| QError::InvalidInput {
                    field: "LADDER".into(),
                    message: format!(
                        "{level} needs {}/{} measured before it; list the constituent rungs \
                         earlier in the ladder",
                        rung.method, constituent.basis
                    ),
                })?;
            reference.push((constituent.cardinal, point.scf));
            if let Some(correlation) = point.correlation {
                correlated.push((constituent.cardinal, correlation));
            }
        }
        let scf = ladder::extrapolate_reference(&reference)?.value;
        let correlation = if correlated.len() == reference.len() {
            Some(ladder::extrapolate_correlation(&correlated)?.value)
        } else {
            None
        };
        let derived = Point {
            total: scf + correlation.unwrap_or(0.0),
            scf,
            correlation,
        };
        if VERIFY.contains(&species.name) {
            let real = single_point(ctx, species, rung.method, rung.basis)?;
            let gap = (real.total - derived.total).abs();
            if gap > LADDER_TOLERANCE {
                return Err(QError::Numeric {
                    operation: "derive_ladder".into(),
                    message: format!(
                        "{level} on {}: derived {:.10} Ha, the workflow's own ladder {:.10} Ha, \
                         {gap:.2e} Ha apart; the shortcut is not faithful and no calibration \
                         is written from it",
                        species.name, derived.total, real.total
                    ),
                });
            }
            eprintln!(
                "calibrate: verified {level} on {:<6} derived vs run {gap:.1e} Ha  {:6.0}s",
                species.name,
                started.elapsed().as_secs_f64()
            );
        }
        energies.insert((level.clone(), species.name), derived);
    }
    Ok(())
}

/// Reaction energies per rung, residuals against the reference rung, models.
fn fit(energies: &Table, coverage: f64) -> Result<Calibration> {
    let reference = LADDER.last().expect("the ladder is not empty");
    let reference_key = Calibration::key(reference.method, reference.basis);
    let reaction_energy = |level: &str, reaction: &Reaction| -> f64 {
        reaction
            .terms
            .iter()
            .map(|(coefficient, name)| {
                f64::from(*coefficient) * energies[&(level.to_string(), *name)].total
            })
            .sum()
    };

    let mut models = BTreeMap::new();
    let mut table = String::new();
    for rung in LADDER.iter().take(LADDER.len() - 1) {
        let level = Calibration::key(rung.method, rung.basis);
        let residuals: Vec<f64> = REACTIONS
            .iter()
            .map(|r| reaction_energy(&level, r) - reaction_energy(&reference_key, r))
            .collect();
        let model = ErrorModel::fit(
            rung.method,
            rung.basis,
            &reference_key,
            "reaction energy",
            residuals,
            coverage,
        )?;
        eprintln!(
            "calibrate: {level:<16} median {:+8.3} kcal/mol, ±{:7.3} at {:.0}% ({} reactions)",
            Energy::hartree(model.median).as_kcal_per_mol(),
            model.half_width_kcal(),
            100.0 * coverage,
            model.residuals.len()
        );
        models.insert(level, model);
    }
    for reaction in REACTIONS {
        let _ = write!(table, "{:<28}", reaction.name);
        for rung in &LADDER {
            let level = Calibration::key(rung.method, rung.basis);
            let _ = write!(
                table,
                " {:9.2}",
                Energy::hartree(reaction_energy(&level, reaction)).as_kcal_per_mol()
            );
        }
        table.push('\n');
    }
    eprintln!("calibrate: reaction energies, kcal/mol, cheapest rung first:\n{table}");

    Ok(Calibration {
        schema: SCHEMA.into(),
        engine: env!("CARGO_PKG_VERSION").into(),
        reference: reference_key.clone(),
        reference_note: format!(
            "the top of the accuracy contract's ladder, which is the best level this build \
             can compute. Every model here is relative to it, not to CCSD(T) or experiment, \
             so a Calibrated interval answers how far a rung is from the best this engine \
             can do. {} closed-shell reactions at fixed near-experimental geometries; the \
             geometry error cancels in a level-versus-level residual.",
            REACTIONS.len()
        ),
        reactions: REACTIONS.iter().map(|r| r.name.to_string()).collect(),
        models,
    })
}

/// Every reaction conserves every element — checked, because a typo in a
/// coefficient produces a residual that is enormous and entirely fictional.
fn check_reactions_balance() -> Result<()> {
    let composition = |name: &str| -> Result<BTreeMap<String, i32>> {
        let species =
            SPECIES
                .iter()
                .find(|s| s.name == name)
                .ok_or_else(|| QError::InvalidInput {
                    field: "reactions".into(),
                    message: format!("unknown species {name:?}"),
                })?;
        let mut counts = BTreeMap::new();
        for line in species.xyz.lines() {
            let symbol = line.split_whitespace().next().unwrap_or("");
            *counts.entry(symbol.to_string()).or_insert(0) += 1;
        }
        Ok(counts)
    };
    for reaction in REACTIONS {
        let mut net: BTreeMap<String, i32> = BTreeMap::new();
        for (coefficient, name) in reaction.terms {
            for (element, count) in composition(name)? {
                *net.entry(element).or_insert(0) += coefficient * count;
            }
        }
        if net.values().any(|n| *n != 0) {
            return Err(QError::InvalidInput {
                field: "reactions".into(),
                message: format!("{} is not balanced: {net:?}", reaction.name),
            });
        }
    }
    Ok(())
}

fn xyz_block(species: &Species) -> String {
    let atoms = species.xyz.lines().count();
    format!("{atoms}\n{}\n{}\n", species.name, species.xyz)
}

fn workspace_root() -> Result<std::path::PathBuf> {
    let mut dir = std::env::current_dir().map_err(|e| QError::io(".", &e))?;
    loop {
        if dir.join("Cargo.toml").is_file() && dir.join("data/basis").is_dir() {
            return Ok(dir);
        }
        if !dir.pop() {
            return Err(QError::Io {
                path: ".".into(),
                message: "run from inside the qemicore workspace".into(),
            });
        }
    }
}

#[cfg(test)]
mod argument_tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Options> {
        Options::parse(
            &args
                .iter()
                .map(|arg| (*arg).to_string())
                .collect::<Vec<_>>(),
        )
    }

    #[test]
    fn malformed_options_never_dispatch() {
        for args in [
            vec!["--dryrun"],
            vec!["--coverage"],
            vec!["--set"],
            vec!["--coverage", "NaN"],
            vec!["--coverage", "1"],
            vec!["--coverage", "0"],
            vec!["--coverage", "no"],
            vec!["--limit", "0"],
            vec!["--limit", "10"],
            vec!["--set", "other"],
            vec!["--set", "--dry-run"],
            vec!["--dry-run", "--dry-run"],
            vec!["--set", "fci", "--limit", "2"],
            vec!["--set", "fci", "--check"],
            vec!["--set", "w4-11", "--check"],
            vec!["--set", "w4-11-classes", "--limit", "2"],
            vec!["--set", "w4-11-reference-classes", "--dry-run"],
            vec![
                "--set",
                "w4-11-reference-classes",
                "--check",
                "--limit",
                "2",
            ],
        ] {
            assert!(parse(&args).is_err(), "{args:?}");
        }
    }

    #[test]
    fn dry_run_cannot_launch_a_set_that_ignores_it() {
        for set in ["w4-11", "fci"] {
            let error = parse(&["--set", set, "--dry-run"]).expect_err("refused before dispatch");
            assert!(error.to_string().contains("no files were written"));
        }
        assert!(parse(&["--dry-run"]).expect("ladder preflight").dry_run);
    }

    #[test]
    fn valid_options_retain_their_values() {
        let options =
            parse(&["--set", "w4-11", "--limit", "2", "--coverage", "0.95"]).expect("options");
        assert_eq!(options.set.as_deref(), Some("w4-11"));
        assert_eq!(options.limit, Some(2));
        assert!((options.coverage - 0.95).abs() < f64::EPSILON);
        for arguments in [
            &["--set", "w4-11-reference-classes"][..],
            &["--set", "w4-11-reference-classes", "--check"],
            &["--set", "w4-11-reference-classes", "--limit", "3"],
        ] {
            let options = parse(arguments).expect("options");
            assert_eq!(options.set.as_deref(), Some("w4-11-reference-classes"));
            assert_eq!(options.check, arguments.contains(&"--check"));
            assert_eq!(options.limit.is_some(), arguments.contains(&"--limit"));
        }
    }
}

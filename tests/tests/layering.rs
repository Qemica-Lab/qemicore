//! Enforces the workspace's dependency DAG.
//!
//! Written with the second crate rather than the twentieth:
//! a layering rule that is only prose gets violated within a month, and the
//! violation is invisible until someone tries to extract a crate.
//!
//! Reads the manifests as text rather than invoking `cargo metadata`, so the
//! check runs offline and in a fraction of a second.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Rank per crate. **Every** internal edge must point to a strictly lower rank.
///
/// The layout draws several crates as siblings on one layer, but the
/// siblings turn out to have an order in practice, and twice now in the same
/// direction:
///
/// - `tensor` needs `Ctx` for cancellation inside long contractions and
///   `MemoryBudget` for budgeted allocation, both of which live in `common` (P5).
/// - `basis` builds shells *for a molecule*, so it needs `mol`.
///
/// Encoding those as same-layer exceptions would mean a growing exception list
/// that quietly becomes the real architecture. A strict total order says the
/// same thing with no exception mechanism at all — and a rule with no escape
/// hatch is one that stays true. The layer *bands* in the document remain the
/// conceptual grouping; this is their refinement.
fn layers() -> BTreeMap<&'static str, u8> {
    BTreeMap::from([
        // band L0: foundation
        ("qemicore-common", 0),
        ("qemicore-tensor", 1),
        // band L1: chemistry foundation
        ("qemicore-mol", 2),
        ("qemicore-basis", 3),
        ("qemicore-pbc", 4),
        // band L2: integrals
        ("qemicore-libcint-sys", 5),
        ("qemicore-ints", 6),
        // band L3: mean field. `dft` sits above `scf` because it *implements*
        // `FockContribution` — the driver must not know about grids or
        // functionals.
        ("qemicore-scf", 7),
        ("qemicore-dft", 8),
        // `solv` implements `FockContribution` for a reaction field, as `dft`
        // does for a functional: the driver knows neither.
        ("qemicore-solv", 9),
        // `pw` shares `dft`'s functional layer and is not an SCF backend: it
        // never names `scf`, and `scf` never names it.
        ("qemicore-pw", 10),
        // `gbloch` is the Gaussian route to a periodic mean field: lattice
        // sums of the molecular engine's own integrals. It is the one crate
        // that names both `ints` and `pbc`, which is why it is a crate — the
        // molecular stack still carries no lattice.
        ("qemicore-gbloch", 11),
        // band L4: correlation. Above `dft` rather than beside `scf`, because a
        // correlated method consumes converged orbitals and must be able to take
        // them from either a Hartree-Fock or a Kohn-Sham reference.
        ("qemicore-corr", 12),
        // `wannier` reads the periodic engines and is read by `embed` and the
        // Hamiltonian layer; it never names the quantum stack.
        ("qemicore-wannier", 13),
        // `embed` partitions a system and hands each fragment to a solver in
        // `corr`; it reads the mean field and the correlation layer and is
        // read by nothing below the quantum stack.
        ("qemicore-embed", 14),
        // band L5: properties. Above `corr` because a property may be computed
        // from a correlated density, and *below* `workflow` because
        // the layering requires it: properties must not live inside `scf`,
        // or every property addition would touch the SCF driver, and they must
        // not depend on `workflow`, or the orchestration layer becomes a
        // dependency of the chemistry.
        ("qemicore-props", 15),
        // band L6: quantum. `ops` is the shared operator algebra:
        // Pauli strings, the Jordan–Wigner mapping, exact Fock-space
        // matrices. Below `resource` because a resource estimate is made
        // *over* the qubit Hamiltonian `ops` produces; above `props` and
        // `corr` because it reads the MO integrals the correlation layer
        // transforms and nothing molecular reads it back.
        ("qemicore-ops", 16),
        // `qir` is the program IR: it is written over the operator algebra
        // (a block encoding encodes a Pauli sum) and read by everything that
        // executes, costs or exports a circuit. `sim` executes it and reads
        // nothing above it.
        ("qemicore-qir", 17),
        ("qemicore-sim", 18),
        // `stateprep` and `estim` stand on either side of an execution: one
        // builds the state a program starts from, the other reads properties
        // off the state it ends in. Both run on `sim`; neither reads the other.
        ("qemicore-stateprep", 19),
        ("qemicore-estim", 20),
        // Above `corr` because a resource estimate is made for a
        // *correlated* Hamiltonian — the factorization rank and the one-norm
        // both come from integrals the correlation layer transforms.
        ("qemicore-resource", 21),
        // `interop` translates what the layers below define — circuits,
        // operators, molecules — and defines nothing they read back.
        ("qemicore-interop", 22),
        // band L7: orchestration. `opt` is here rather than beside the
        // chemistry crates because it *drives* repeated energy evaluations
        // rather than computing one — and it sits below `workflow` because
        // `workflow` is what supplies it the closure. Its own dependencies
        // reach no higher than `mol` on the chemistry side, so the rank is a
        // statement about the architecture rather than a constraint the code
        // imposes; it reads `uq`, below it here, to carry an interval through
        // the relations in `opt::answers`.
        // `uq` turns benchmark residuals into calibrated intervals. It
        // uses `common` plus admitted numeric workspace in `tensor`, and it
        // sits here rather than beside the chemistry because its consumer is
        // the accuracy contract in `workflow`, which reads it, not the methods,
        // which are what it measures.
        ("qemicore-uq", 23),
        ("qemicore-opt", 24),
        // `dist` spreads one calculation over worker processes; `workflow`
        // decides when to, so it sits below it.
        ("qemicore-dist", 25),
        // `workflow` drives the domain crates rather than being driven by
        // them, and it sits *below* the facade so the facade can re-export it
        // — which is what makes running a job something a library user can do.
        ("qemicore-workflow", 26),
        // `ai` implements `WorkflowPlanner`, which lives in `workflow`, so it
        // sits above it; nothing below may depend on a learned provider.
        ("qemicore-ai", 27),
        // band L8: facade
        ("qemicore", 28),
        ("qemicore-cli", 29),
    ])
}

fn manifest_paths(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for dir in ["crates", "cli"] {
        let Ok(entries) = std::fs::read_dir(root.join(dir)) else {
            continue;
        };
        for entry in entries.flatten() {
            let manifest = entry.path().join("Cargo.toml");
            if manifest.is_file() {
                out.push(manifest);
            }
        }
    }
    out.sort();
    out
}

/// Internal dependencies declared by a manifest, by name.
fn internal_deps(text: &str) -> Vec<String> {
    let mut deps = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        // `qemicore-mol.workspace = true` or `qemicore-libcint-sys = { ... }`
        if line.starts_with("qemicore") {
            let name = line
                .split(['.', ' ', '='])
                .next()
                .unwrap_or_default()
                .trim();
            if !name.is_empty() {
                deps.push(name.to_string());
            }
        }
        // `[dependencies.qemicore-mol]` — the TOML table spelling, which the
        // line-based scan above cannot see. A layering gate that a syntax
        // choice can walk around gates nothing.
        if let Some(rest) = line
            .strip_prefix("[dependencies.qemicore")
            .or_else(|| line.strip_prefix("[dev-dependencies.qemicore"))
            .or_else(|| line.strip_prefix("[build-dependencies.qemicore"))
            && let Some(name) = rest.strip_suffix(']')
        {
            deps.push(format!("qemicore{name}"));
        }
        // `anything = { package = "qemicore-mol", ... }` — a renamed
        // dependency is still an edge.
        if let Some(index) = line.find("package = \"qemicore") {
            let rest = &line[index + "package = \"".len()..];
            if let Some(end) = rest.find('"') {
                deps.push(rest[..end].to_string());
            }
        }
    }
    deps
}

#[test]
fn periodic_foundations_depend_only_on_molecular_and_numeric_foundations() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let pbc = std::fs::read_to_string(root.join("crates/qemicore-pbc/Cargo.toml")).unwrap();
    let allowed = ["qemicore-common", "qemicore-tensor", "qemicore-mol"];
    for dependency in internal_deps(&pbc) {
        assert!(
            allowed.contains(&dependency.as_str()),
            "unexpected periodic foundation dependency: {dependency}"
        );
    }
    // Molecular structure/basis/electronic engines stay independent. Properties
    // now also analyze supplied periodic densities, reusing native cell geometry.
    for name in ["mol", "basis", "ints", "scf", "dft", "corr"] {
        let manifest =
            std::fs::read_to_string(root.join(format!("crates/qemicore-{name}/Cargo.toml")))
                .unwrap();
        assert!(!internal_deps(&manifest).iter().any(|d| d == "qemicore-pbc"));
    }
    let props = std::fs::read_to_string(root.join("crates/qemicore-props/Cargo.toml")).unwrap();
    assert!(internal_deps(&props).iter().any(|d| d == "qemicore-pbc"));
    assert!(layers()["qemicore-props"] > layers()["qemicore-pbc"]);
}

#[test]
fn dependency_edges_point_downward() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root");
    let layers = layers();
    let mut checked = 0usize;
    let mut violations = Vec::new();

    for manifest in manifest_paths(root) {
        let text = std::fs::read_to_string(&manifest).expect("read manifest");
        let from = manifest
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .expect("crate dir name")
            .to_string();
        let Some(&from_layer) = layers.get(from.as_str()) else {
            continue;
        };

        for to in internal_deps(&text) {
            if to == from {
                continue;
            }
            let Some(&to_layer) = layers.get(to.as_str()) else {
                violations.push(format!("{from} depends on unknown crate {to}"));
                continue;
            };
            checked += 1;
            assert!(
                to_layer < from_layer,
                "illegal edge {from} (rank {from_layer}) -> {to} (rank {to_layer}): \
                 every internal dependency must point to a strictly lower rank. If the edge is genuinely intended, the fix is \
                 to reconsider the ranking — not to add an exception."
            );
        }
    }

    assert!(
        checked > 0,
        "no internal dependency edges found — is the parser broken?"
    );
    assert!(violations.is_empty(), "{violations:#?}");
}

/// `qemicore-ai` must never be a dependency of a domain crate: it *implements*
/// traits those crates define. Enforced now so the rule survives the
/// crate actually appearing.
///
/// The composition roots above it are the exception, since naming a learned
/// provider is what they are for: the facade holds the registry that maps
/// `learned:<version>` to the providers (2026-10-18), and the CLI
/// sits above the facade. A domain crate still may not reach it.
#[test]
fn ai_is_a_dependency_of_no_domain_crate() {
    // Directories under `crates/` and `cli/`, which is what `manifest_paths` scans.
    const COMPOSITION_ROOTS: [&str; 2] = ["qemicore", "qemicore-cli"];
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root");
    for manifest in manifest_paths(root) {
        let text = std::fs::read_to_string(&manifest).expect("read manifest");
        let dir = manifest
            .parent()
            .and_then(Path::file_name)
            .and_then(|name| name.to_str())
            .unwrap_or_default();
        if COMPOSITION_ROOTS.contains(&dir) {
            continue;
        }
        assert!(
            !internal_deps(&text).iter().any(|d| d == "qemicore-ai"),
            "{} depends on qemicore-ai; the AI layer implements domain traits \
             and is never depended upon",
            manifest.display()
        );
    }
}

/// Only the `-sys` crates may opt out of `unsafe_code = "forbid"`.
#[test]
fn only_sys_crates_permit_unsafe() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root");
    for manifest in manifest_paths(root) {
        let text = std::fs::read_to_string(&manifest).expect("read manifest");
        let name = manifest
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        // Normalized because an `autocrlf=true` checkout turns the manifest's
        // newlines into `\r\n`, and this containment check would then flag
        // every non-sys crate on that platform for a reason unrelated to lints.
        let text = text.replace("\r\n", "\n");
        let opts_out = !text.contains("[lints]\nworkspace = true");
        if opts_out {
            assert!(
                name.ends_with("-sys"),
                "{name} does not inherit workspace lints but is not a -sys crate; \
                 unsafe FFI is confined to -sys crates"
            );
        }
    }
}

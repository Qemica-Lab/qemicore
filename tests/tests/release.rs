//! Release artifacts, and the things that quietly break between releases.
//!
//! The error-code list must ship as a versioned artifact from the first
//! release, and the builds must be reproducible with an honest
//! supply-chain story. These are the parts of that which a test can hold.
//!
//! The release workflow itself cannot be tested here — it needs a GitHub remote
//! this repository does not have. What *can* be tested is everything the
//! workflow packages, which is the majority of the risk: a tag with a stale
//! artifact in it is worse than no tag.

use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "release/cm5.rs"]
mod cm5;

fn root() -> PathBuf {
    // `CARGO_MANIFEST_DIR` is `tests/`; the workspace root is its parent.
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn binary() -> Option<PathBuf> {
    let mut dir = std::env::current_exe().ok()?;
    dir.pop();
    dir.pop();
    let path = dir.join(format!("qemicore{}", std::env::consts::EXE_SUFFIX));
    path.is_file().then_some(path)
}

/// **The committed error-code artifact matches the code.**
///
/// Qemica maps codes to remediation policy, so the list
/// ships as a file a GUI build can be written against. A committed artifact
/// that has drifted from the binary is worse than none — it is a contract the
/// engine no longer honours, stated with a version number on it.
#[test]
fn the_published_error_codes_are_up_to_date() {
    let Some(bin) = binary() else { return };
    let artifact = root().join("doc/error-codes.json");
    let out = Command::new(bin)
        .args(["codes", "--check"])
        .arg(&artifact)
        .output()
        .expect("spawn");
    assert!(
        out.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// The artifact carries nothing that changes without anyone editing a code.
///
/// This is the rule `manual-gen` states in its own header and the reason its
/// gate has survived: nothing volatile may enter a generated file, or `--check`
/// fails on the next commit for a reason nobody caused, and the gate is
/// switched off within a week. The package version is the tempting one, and it
/// is excluded — the artifact is versioned by its `schema` field and by the
/// release asset's filename instead.
#[test]
fn the_error_code_artifact_carries_nothing_volatile() {
    let text = std::fs::read_to_string(root().join("doc/error-codes.json")).expect("artifact");
    let version = env!("CARGO_PKG_VERSION");
    assert!(
        !text.contains(version),
        "the package version is in the artifact body; it will fail --check on \
         every release bump"
    );
    for forbidden in ["/Users/", "/home/", "commit", "generated at", "timestamp"] {
        assert!(
            !text.contains(forbidden),
            "artifact contains {forbidden:?}, which changes without a code changing"
        );
    }
    // An ISO date, checked by shape rather than by a substring. The first draft
    // of this test forbade the literal "20" as a stand-in for a year and failed
    // on `"exit_code": 20` — a heuristic loose enough to catch the artifact
    // being correct.
    let bytes: Vec<char> = text.chars().collect();
    for window in bytes.windows(10) {
        let looks_like_a_date = window[0] == '2'
            && window[1] == '0'
            && window[2..4].iter().all(char::is_ascii_digit)
            && window[4] == '-'
            && window[5..7].iter().all(char::is_ascii_digit)
            && window[7] == '-';
        assert!(
            !looks_like_a_date,
            "artifact contains a date: {}",
            window.iter().collect::<String>()
        );
    }

    // The strongest available check that nothing varies: render it twice and
    // require the bytes to match. A field that changes per invocation fails
    // here even if this test never learned its name.
    if let Some(bin) = binary() {
        let once = Command::new(&bin).args(["codes", "--json"]).output();
        let twice = Command::new(&bin).args(["codes", "--json"]).output();
        if let (Ok(a), Ok(b)) = (once, twice) {
            assert_eq!(a.stdout, b.stdout, "the artifact is not byte-stable");
        }
    }
}

/// Every published exit code fits in a `u8`.
///
/// A process exit status is one byte. A code above 255 would be truncated by
/// the OS, and the CLI's `u8::try_from(..).unwrap_or(70)` fallback would report
/// an unrelated failure class to a GUI branching on it.
#[test]
fn every_exit_code_fits_a_process_status() {
    let text = std::fs::read_to_string(root().join("doc/error-codes.json")).expect("artifact");
    let document: serde_json::Value = serde_json::from_str(&text).expect("parse");
    let codes = document["codes"].as_array().expect("codes array");
    assert!(!codes.is_empty(), "the artifact is empty");
    for entry in codes {
        let exit = entry["exit_code"].as_i64().expect("exit_code");
        assert!(
            (0..=255).contains(&exit),
            "{} has exit code {exit}, which a process status cannot carry",
            entry["code"]
        );
    }
}

/// **Internal dependency pins agree with the workspace version.**
///
/// Cargo has no `version.workspace = true` inside `[workspace.dependencies]`,
/// so the internal path dependencies restate the version by hand. Bumping
/// `workspace.package.version` without them fails the build with a message
/// about "candidate versions" that names neither file, which is a bad five
/// minutes at exactly the moment someone is cutting a release.
#[test]
fn internal_dependency_versions_track_the_workspace_version() {
    let manifest = std::fs::read_to_string(root().join("Cargo.toml")).expect("root manifest");
    let workspace_version = manifest
        .lines()
        .skip_while(|l| !l.starts_with("[workspace.package]"))
        .find_map(|l| l.strip_prefix("version = "))
        .map(|v| v.trim().trim_matches('"').to_string())
        .expect("workspace.package.version");
    assert_eq!(
        workspace_version,
        env!("CARGO_PKG_VERSION"),
        "the manifest and the compiled version disagree"
    );

    // Every path dependency is internal, `tools/card-check` as much as `crates/`.
    for line in manifest.lines().filter(|l| l.contains("path = \"")) {
        assert!(
            line.contains(&format!("version = \"{workspace_version}\"")),
            "internal pin is not at {workspace_version}: {line}"
        );
    }
}

/// The changelog names the version being built.
///
/// The single most common release mistake is tagging without bumping, or
/// bumping without writing anything down. No compile-time check can see either.
#[test]
fn the_changelog_covers_this_version() {
    let changelog = std::fs::read_to_string(root().join("CHANGELOG.md")).expect("CHANGELOG.md");
    let version = env!("CARGO_PKG_VERSION");
    assert!(
        changelog.contains(&format!("[{version}]")),
        "CHANGELOG.md has no entry for {version}"
    );
}

/// The release workflow exists and targets all three platforms.
///
/// It runs only when a release is tagged, so this asserts the parts
/// that are checkable statically: that it exists, that it is tag-triggered
/// rather than push-triggered, and that it names the three platforms the engine
/// commits to. A release workflow quietly covering two of three is the failure
/// that surfaces as a bug report from the platform nobody tested.
#[test]
fn the_release_workflow_covers_the_three_platforms() {
    let path = root().join(".github/workflows/release.yml");
    let Ok(workflow) = std::fs::read_to_string(&path) else {
        panic!("{} is missing", path.display())
    };
    assert!(
        workflow.contains("tags:"),
        "the release workflow must be tag-triggered, not run on every push"
    );
    for target in [
        "x86_64-unknown-linux-musl",
        "apple-darwin",
        "x86_64-pc-windows-msvc",
    ] {
        assert!(
            workflow.contains(target),
            "no {target} target in release.yml"
        );
    }
    // musl rather than gnu is deliberate and worth pinning: a `-gnu` binary
    // built on the runner image carries that image's glibc symbol versions and
    // fails on older distributions, which is how a "single binary" claim
    // quietly stops being true.
    assert!(
        !workflow.contains("x86_64-unknown-linux-gnu"),
        "a glibc-linked Linux binary is not the portable single binary the engine promises"
    );
}

/// The workflow packages the error-code artifact, not just the binary.
///
/// The code list must ship *from the first release*. A release
/// containing only an executable satisfies nobody writing a GUI against it.
#[test]
fn the_release_packages_the_error_code_artifact() {
    let workflow =
        std::fs::read_to_string(root().join(".github/workflows/release.yml")).expect("release.yml");
    assert!(workflow.contains("error-codes.json"), "{workflow}");
    assert!(
        workflow.contains("LICENSE"),
        "an Apache-2.0 release must ship its license"
    );
}

/// The doc directory the workflow packages actually contains what it names.
///
/// The isotope adaptation is licensed independently of the executable code.
#[test]
fn the_packaged_paths_exist() {
    for relative in [
        "doc/error-codes.json",
        "CHANGELOG.md",
        "README.md",
        "LICENSE",
        "data/isotopes/ame2020-h-ar.csv",
        "data/isotopes/manifest.json",
        "data/isotopes/README.md",
        "data/isotopes/LICENSE-CC-BY-3.0.txt",
        "data/isotopes/nubase2020-h-ar-abundances.csv",
        "data/isotopes/abundance-manifest.json",
        "data/isotopes/ABUNDANCES.md",
        "data/symmetry/hall-v1.tsv",
        "data/symmetry/wyckoff-v1.tsv",
        "data/symmetry/manifest.json",
        "data/symmetry/wyckoff-manifest.json",
        "data/symmetry/README.md",
        "data/symmetry/LICENSE.spglib",
        "data/pseudo/manifest.json",
        "data/pseudo/manifest-fr.json",
        "data/pseudo/manifest-semicore.json",
        "data/pseudo/manifest-refit.json",
        "data/pseudo/README.md",
        "data/pseudo/LICENSE-CC-BY-4.0.txt",
        "data/basis/manifest.toml",
        "data/basis/README.md",
        "data/basis/LICENSE.BSE",
        "data/cm5/parameters.json",
        "data/cm5/manifest.json",
        "data/cm5/README.md",
        "data/cm5/LICENSE-CM5PAC.txt",
        "NOTICE",
        "data/dispersion/d3-reference.txt",
        "data/dispersion/d3bj-parameters.txt",
        "data/dispersion/d3bj-parameters-extended.txt",
        "data/dispersion/d4-reference.txt",
        "data/dispersion/d4bj-parameters.txt",
        "data/dispersion/d4bj-parameters-extended.txt",
        "data/dispersion/eeq2019.txt",
        "data/dispersion/manifest.json",
        "data/dispersion/README.md",
        "data/dispersion/LICENSE-LGPL-3.0.txt",
        "data/dispersion/LICENSE-GPL-3.0.txt",
        "data/dispersion/LICENSE-Apache-2.0-multicharge.txt",
        "data/acwf/manifest.json",
        "data/acwf/README.md",
        "data/acwf/LICENSE-MIT.txt",
        "data/acwf/calibration/pw-pd04-unaries.json",
        "data/solvation/minnesota-solvents.tsv",
        "data/solvation/README.md",
    ] {
        let path: &Path = &root().join(relative);
        assert!(path.is_file(), "{} is packaged but missing", path.display());
    }
}

/// The staging commands of the data sets added after CM5: dispersion (LGPL
/// tables, so the licence texts must travel with a binary), ACWF and the
/// solvent descriptors.
fn later_notices() -> Vec<String> {
    let mut expected: Vec<String> = Vec::new();
    expected.push("mkdir -p \"$STAGE/data/dispersion\"".into());
    expected.extend(
        [
            "d3-reference.txt",
            "d3bj-parameters.txt",
            "d3bj-parameters-extended.txt",
            "d4-reference.txt",
            "d4bj-parameters.txt",
            "d4bj-parameters-extended.txt",
            "eeq2019.txt",
            "manifest.json",
            "README.md",
            "LICENSE-LGPL-3.0.txt",
            "LICENSE-GPL-3.0.txt",
            "LICENSE-Apache-2.0-multicharge.txt",
        ]
        .map(|file| format!("cp data/dispersion/{file} \"$STAGE/data/dispersion/\"")),
    );
    expected.push("mkdir -p \"$STAGE/data/acwf\"".into());
    expected.extend(
        ["manifest.json", "README.md", "LICENSE-MIT.txt"]
            .map(|file| format!("cp data/acwf/{file} \"$STAGE/data/acwf/\"")),
    );
    expected.push("cp -R data/acwf/calibration \"$STAGE/data/acwf/\"".into());
    expected.push("mkdir -p \"$STAGE/data/solvation\"".into());
    expected.extend(
        ["minnesota-solvents.tsv", "README.md"]
            .map(|file| format!("cp data/solvation/{file} \"$STAGE/data/solvation/\"")),
    );
    expected
}

/// Pin the common staging recipe, before either archive branch. This checks
/// the recipe, not an executed cross-platform build or published archive.
#[test]
fn embedded_data_notices_are_staged_before_both_archive_formats() {
    let workflow =
        std::fs::read_to_string(root().join(".github/workflows/release.yml")).expect("release.yml");
    let package = workflow
        .split_once("      - name: package\n")
        .expect("package step")
        .1
        .split_once("      - name: SBOM\n")
        .expect("end of package step")
        .0;
    let staging = package
        .split_once("          if [ \"${{ matrix.archive }}\" = \"zip\" ]; then")
        .expect("archive selection")
        .0;
    let notices = staging
        .split_once("          mkdir -p \"$STAGE/data/isotopes\"\n")
        .expect("isotope notice directory")
        .1;
    let mut expected: Vec<String> = [
        "ame2020-h-ar.csv",
        "manifest.json",
        "README.md",
        "LICENSE-CC-BY-3.0.txt",
        "nubase2020-h-ar-abundances.csv",
        "abundance-manifest.json",
        "ABUNDANCES.md",
    ]
    .map(|file| format!("cp data/isotopes/{file} \"$STAGE/data/isotopes/\""))
    .into();
    expected.push("mkdir -p \"$STAGE/data/symmetry\"".into());
    expected.extend(
        [
            "hall-v1.tsv",
            "wyckoff-v1.tsv",
            "manifest.json",
            "wyckoff-manifest.json",
            "README.md",
            "LICENSE.spglib",
        ]
        .map(|file| format!("cp data/symmetry/{file} \"$STAGE/data/symmetry/\"")),
    );
    expected.push("mkdir -p \"$STAGE/data/pseudo\"".into());
    expected.extend(
        ["manifest.json", "README.md", "LICENSE-CC-BY-4.0.txt"]
            .map(|file| format!("cp data/pseudo/{file} \"$STAGE/data/pseudo/\"")),
    );
    expected.extend(
        ["pd04-pbe-sr-standard", "provenance"]
            .map(|dir| format!("cp -R data/pseudo/{dir} \"$STAGE/data/pseudo/\"")),
    );
    // The fully relativistic set (spin-orbit coupling) and the opt-in
    // semicore and refitted-model-core sets, each with its own manifest.
    for (suffix, collection) in [
        ("fr", "pd04-pbe-fr-standard"),
        ("semicore", "pd04-pbe-sr-semicore"),
        ("refit", "pd04-pbe-sr-refit"),
    ] {
        expected.push(format!(
            "cp data/pseudo/manifest-{suffix}.json \"$STAGE/data/pseudo/\""
        ));
        for dir in [collection.to_owned(), format!("provenance-{suffix}")] {
            expected.push(format!("cp -R data/pseudo/{dir} \"$STAGE/data/pseudo/\""));
        }
    }
    expected.push("mkdir -p \"$STAGE/data/basis\"".into());
    expected.extend(
        ["manifest.toml", "README.md", "LICENSE.BSE"]
            .map(|file| format!("cp data/basis/{file} \"$STAGE/data/basis/\"")),
    );
    expected.extend(
        qemicore_basis::library::vendored_files()
            .iter()
            .map(|(file, _)| format!("cp {file} \"$STAGE/data/basis/\"")),
    );
    // The def2 valence/ECP pairs, which the all-electron registry never lists.
    expected.push("mkdir -p \"$STAGE/data/ecp\"".into());
    expected.extend(
        ["manifest.toml", "README.md"]
            .map(|file| format!("cp data/ecp/{file} \"$STAGE/data/ecp/\"")),
    );
    expected.extend(
        qemicore_basis::ecp_library::embedded_files()
            .iter()
            .map(|(file, _)| format!("cp {file} \"$STAGE/data/ecp/\"")),
    );
    expected.push("mkdir -p \"$STAGE/data/cm5\"".into());
    expected.extend(
        [
            "parameters.json",
            "manifest.json",
            "README.md",
            "LICENSE-CM5PAC.txt",
        ]
        .map(|file| format!("cp data/cm5/{file} \"$STAGE/data/cm5/\"")),
    );
    expected.extend(later_notices());
    let commands: Vec<_> = notices
        .lines()
        .map(str::trim)
        .filter(|line| !line.starts_with('#'))
        .collect();
    // Exact commands also prevent accidentally making the notices conditional
    // on a particular platform, or copying them outside the archived tree.
    assert_eq!(commands, expected);
    assert!(package.contains("7z a \"$STAGE.zip\" \"$STAGE\""));
    assert!(package.contains("tar czf \"$STAGE.tar.gz\" \"$STAGE\""));
}

/// Every distributed basis file is exactly the embedded, hash-verified table;
/// its scientific citations remain alongside the scoped repository notice.
#[test]
fn packaged_basis_notices_cover_the_embedded_registry() {
    let dir = root().join("data/basis");
    let license = std::fs::read_to_string(dir.join("LICENSE.BSE")).unwrap();
    for required in [
        "Copyright (c) 2020 The Molecular Sciences Software Institute, Virginia Tech",
        "1. Redistributions of source code",
        "2. Redistributions in binary form",
        "3. Neither the name of the copyright holder",
        "POSSIBILITY OF SUCH DAMAGE.",
    ] {
        assert!(license.contains(required));
    }
    let notice = std::fs::read_to_string(dir.join("README.md")).unwrap();
    assert!(notice.contains("4adaf1372c7101620ca1a9f3130be9ae97fb8f30"));
    assert!(notice.contains("LICENSE.BSE"));
    assert!(notice.contains("not the origin revision"));
    let manifest = std::fs::read_to_string(dir.join("manifest.toml")).unwrap();
    let files = qemicore_basis::library::vendored_files();
    // Fourteen families as an H-Ar file and a K-Kr `-row4` file, 6-311G**
    // and 6-311++G** as H-Ne, Na-Ar (`-row3`) and `-row4` files, four
    // def2 orbital families, each one H-Kr file, and cc-pV5Z with its
    // cc-pV5Z-RIFIT, each one H-Ar file.
    assert_eq!(files.len(), 40);
    for (relative, embedded) in files {
        assert_eq!(Path::new(relative).parent(), Some(Path::new("data/basis")));
        let text = std::fs::read_to_string(root().join(relative)).unwrap();
        assert_eq!(text, embedded);
        let file = qemicore_basis::loader::load_str(relative, &text).unwrap();
        assert_eq!(file.provenance.upstream, "Basis Set Exchange");
        assert!(!file.provenance.citation.is_empty());
        assert!(!file.provenance.upstream_version.is_empty());
        assert!(manifest.contains(&file.provenance.recorded_hash));
        assert!(manifest.contains(Path::new(relative).file_name().unwrap().to_str().unwrap()));
    }
}

/// Every distributed def2 valence-orbital and ECP-set file is exactly the
/// embedded, hash-bound table, listed in its manifest, under the same BSE
/// notice as the all-electron files.
#[test]
fn packaged_ecp_files_are_the_embedded_pairs() {
    let dir = root().join("data/ecp");
    let manifest = std::fs::read_to_string(dir.join("manifest.toml")).unwrap();
    let notice = std::fs::read_to_string(dir.join("README.md")).unwrap();
    assert!(
        notice.contains("LICENSE.BSE"),
        "the ECP notice names its licence"
    );
    let files = qemicore_basis::ecp_library::embedded_files();
    // def2-SVP and def2-TZVP, each a valence `.qbas` and its `.qecp` set.
    assert_eq!(files.len(), 4);
    for (relative, embedded) in files {
        assert_eq!(Path::new(relative).parent(), Some(Path::new("data/ecp")));
        let text = std::fs::read_to_string(root().join(relative)).unwrap();
        assert_eq!(text, embedded, "{relative}");
        let name = Path::new(relative).file_name().unwrap().to_str().unwrap();
        assert!(
            manifest.contains(name),
            "{name} not in data/ecp/manifest.toml"
        );
        let stamp = text
            .lines()
            .find_map(|l| l.strip_prefix("content_hash"))
            .map(str::trim)
            .expect("content hash line");
        assert!(
            manifest.contains(stamp),
            "{name}: {stamp} not in the manifest"
        );
    }
}

/// Original potential notices and all per-element provenance travel with the
/// data license, without bundling the separately licensed Python software.
#[test]
fn packaged_pseudopotential_notices_match_all_embedded_potentials() {
    use qemicore_common::ctx::Ctx;
    use qemicore_pbc::pseudo::library;
    let dir = root().join("data/pseudo");
    for (file, embedded) in [
        ("manifest.json", library::MANIFEST),
        ("manifest-fr.json", library::FR_MANIFEST),
        ("manifest-semicore.json", library::SEMICORE_MANIFEST),
        ("manifest-refit.json", library::REFIT_MANIFEST),
        ("README.md", library::NOTICE),
        ("LICENSE-CC-BY-4.0.txt", library::LICENSE),
    ] {
        assert_eq!(std::fs::read_to_string(dir.join(file)).unwrap(), embedded);
    }
    assert!(library::LICENSE.contains("worldwide, royalty-free"));
    assert!(library::LICENSE.contains("Section 3 -- License Conditions."));
    assert!(library::LICENSE.contains("Section 8 -- Interpretation."));
    assert!(library::NOTICE.contains("Rydberg to Hartree"));
    assert!(library::NOTICE.contains("LICENSE-CC-BY-4.0.txt"));
    let ctx = Ctx::new();
    // Every set: the scalar-relativistic one, the fully relativistic one
    // spin-orbit jobs load and the opt-in semicore and refitted-model-core
    // ones, each with its own provenance directory.
    for (collection, provenance_dir, symbols) in [
        (library::COLLECTION, "provenance", &library::SYMBOLS[..]),
        (
            library::FR_COLLECTION,
            "provenance-fr",
            &library::SYMBOLS[..],
        ),
        (
            library::SEMICORE_COLLECTION,
            "provenance-semicore",
            &library::SEMICORE_SYMBOLS[..],
        ),
        (
            library::REFIT_COLLECTION,
            "provenance-refit",
            &library::REFIT_SYMBOLS[..],
        ),
    ] {
        for &symbol in symbols {
            let loaded = library::load(&ctx, collection, symbol).unwrap();
            let file = dir.join(collection).join(format!("{symbol}.qpp"));
            let packaged: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
            assert_eq!(packaged, serde_json::to_value(loaded.document()).unwrap());
            let file = dir.join(provenance_dir).join(format!("{symbol}.json"));
            let provenance: qemicore_pbc::pseudo::Provenance =
                serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
            assert_eq!(
                serde_json::to_value(&provenance).unwrap(),
                packaged["payload"]["provenance"]
            );
            assert_eq!(provenance.license, "CC-BY-4.0");
            assert_eq!(provenance.collection, collection);
            assert!(!packaged["payload"]["info"].as_str().unwrap().is_empty());
        }
    }
    // Recursive copy remains confined to the declared data/provenance files.
    for (folder, extension, symbols) in [
        (library::COLLECTION, "qpp", &library::SYMBOLS[..]),
        ("provenance", "json", &library::SYMBOLS[..]),
        (library::FR_COLLECTION, "qpp", &library::SYMBOLS[..]),
        ("provenance-fr", "json", &library::SYMBOLS[..]),
        (
            library::SEMICORE_COLLECTION,
            "qpp",
            &library::SEMICORE_SYMBOLS[..],
        ),
        (
            "provenance-semicore",
            "json",
            &library::SEMICORE_SYMBOLS[..],
        ),
        (
            library::REFIT_COLLECTION,
            "qpp",
            &library::REFIT_SYMBOLS[..],
        ),
        ("provenance-refit", "json", &library::REFIT_SYMBOLS[..]),
    ] {
        let mut actual: Vec<_> = std::fs::read_dir(dir.join(folder))
            .unwrap()
            .map(|entry| {
                let entry = entry.unwrap();
                assert!(entry.file_type().unwrap().is_file());
                entry.file_name().into_string().unwrap()
            })
            .collect();
        let mut expected: Vec<_> = symbols
            .iter()
            .map(|symbol| format!("{symbol}.{extension}"))
            .collect();
        actual.sort();
        expected.sort();
        assert_eq!(actual, expected);
    }
}

/// Both source-header copyrights must accompany the shared project license.
#[test]
fn packaged_symmetry_notices_match_the_embedded_catalogues() {
    use qemicore_pbc::{hall, wyckoff};

    let dir = root().join("data/symmetry");
    let license = std::fs::read_to_string(dir.join("LICENSE.spglib")).unwrap();
    assert_eq!(license, hall::LICENSE);
    assert_eq!(license, wyckoff::LICENSE);
    let notice = std::fs::read_to_string(dir.join("README.md")).unwrap();
    for (name, embedded, dataset, copyright) in [
        (
            "manifest.json",
            hall::MANIFEST,
            "hall-v1.tsv",
            "Copyright (C) 2010 Atsushi Togo",
        ),
        (
            "wyckoff-manifest.json",
            wyckoff::MANIFEST,
            "wyckoff-v1.tsv",
            "Copyright (C) 2011 Atsushi Togo",
        ),
    ] {
        let text = std::fs::read_to_string(dir.join(name)).unwrap();
        assert_eq!(text, embedded);
        let manifest: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(manifest["dataset"], dataset);
        assert_eq!(manifest["license"]["spdx"], "BSD-3-Clause");
        assert_eq!(manifest["license"]["file"], "LICENSE.spglib");
        assert!(notice.contains(copyright));
        assert!(
            manifest["license"]["copyright"]
                .as_array()
                .unwrap()
                .iter()
                .any(|entry| entry == copyright)
        );
    }
}

/// The distributed manifest's relative attribution/license references resolve
/// to the same complete notices that the standalone native API embeds.
#[test]
fn packaged_isotope_notices_match_the_embedded_dataset() {
    use qemicore_mol::isotope;

    let dir = root().join("data/isotopes");
    let text = std::fs::read_to_string(dir.join("manifest.json")).expect("isotope manifest");
    assert_eq!(text, isotope::MANIFEST);
    let manifest: serde_json::Value = serde_json::from_str(&text).expect("manifest JSON");
    assert_eq!(manifest["dataset"], isotope::DATASET);
    assert_eq!(manifest["license"], "CC-BY-3.0");
    assert_eq!(manifest["file"], "ame2020-h-ar.csv");
    assert_eq!(manifest["notice"], "README.md");
    assert_eq!(manifest["license_file"], "LICENSE-CC-BY-3.0.txt");
    for (field, embedded) in [
        ("notice", isotope::NOTICE),
        ("license_file", isotope::LICENSE),
    ] {
        let file = manifest[field].as_str().expect("relative notice path");
        assert_eq!(
            std::fs::read_to_string(dir.join(file)).expect(file),
            embedded
        );
    }
}

/// Abundance and mass sources have separate manifests/attribution, with the
/// complete common license shipped once at its referenced relative path.
#[test]
fn packaged_abundance_notices_match_the_embedded_dataset() {
    use qemicore_mol::isotope::abundance;

    let dir = root().join("data/isotopes");
    let text = std::fs::read_to_string(dir.join("abundance-manifest.json")).unwrap();
    assert_eq!(text, abundance::MANIFEST);
    let manifest: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(manifest["dataset"], abundance::DATASET);
    assert_eq!(manifest["rows"], abundance::ENTRY_COUNT);
    assert_eq!(manifest["license"], "CC-BY-3.0");
    assert_eq!(manifest["file"], "nubase2020-h-ar-abundances.csv");
    assert_eq!(manifest["notice"], "ABUNDANCES.md");
    assert_eq!(manifest["license_file"], "LICENSE-CC-BY-3.0.txt");
    assert_eq!(manifest["source"]["doi"], "10.1088/1674-1137/abddae");
    assert_eq!(manifest["extraction"]["default_mass_table_changed"], false);
    assert_eq!(
        manifest["extraction"]["ordinary_mixture_jobs_connected"],
        false
    );
    for (field, embedded) in [
        ("notice", abundance::NOTICE),
        ("license_file", abundance::LICENSE),
    ] {
        let file = manifest[field].as_str().unwrap();
        assert_eq!(std::fs::read_to_string(dir.join(file)).unwrap(), embedded);
    }
}

/// **`LICENSE` is the published Apache-2.0 text, whole.**
///
/// Every manifest in the workspace declares `license = "Apache-2.0"`, and a
/// declaration with no file behind it is a claim nobody can check. The file was
/// fetched from apache.org rather than written out, for the reason the engine refuses
/// a remembered Toffoli count: there is no way to verify eleven kilobytes of
/// recalled legal text, and a transcription error in a license is a legal
/// problem rather than a typo.
///
/// So this checks the *shape of the whole document*, not that some file exists:
/// its exact byte length, all nine numbered sections in order, the terminator,
/// and the appendix. A paraphrase, a truncation, or a plausible-looking
/// reconstruction fails. The Apache-2.0 text has been frozen since January 2004,
/// which is what makes an exact length a fair thing to assert.
#[test]
fn the_license_is_the_published_apache_text() {
    let text = std::fs::read_to_string(root().join("LICENSE")).expect("LICENSE");
    assert_eq!(
        text.len(),
        11_358,
        "LICENSE is not the published Apache-2.0 text, which is 11358 bytes"
    );
    assert!(text.starts_with("\n                                 Apache License\n"));
    assert!(text.contains("Version 2.0, January 2004"));

    let sections = [
        "   1. Definitions.",
        "   2. Grant of Copyright License.",
        "   3. Grant of Patent License.",
        "   4. Redistribution.",
        "   5. Submission of Contributions.",
        "   6. Trademarks.",
        "   7. Disclaimer of Warranty.",
        "   8. Limitation of Liability.",
        "   9. Accepting Warranty or Additional Liability.",
        "   END OF TERMS AND CONDITIONS",
        "   APPENDIX: How to apply the Apache License to your work.",
    ];
    let mut from = 0;
    for section in sections {
        let at = text[from..]
            .find(section)
            .unwrap_or_else(|| panic!("LICENSE is missing {section:?}, or has it out of order"));
        from += at + section.len();
    }
}

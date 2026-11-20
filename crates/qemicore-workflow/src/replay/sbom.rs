//! The software bill of materials of this build, as CycloneDX 1.5 JSON.
//!
//! Every release artifact is to be archived with its SBOM. This
//! generator is native and compiled into the engine: the binary carries the
//! lock file it was built from ([`super::release`]) and prints its own bill
//! of materials, with no tool to install in the workflow whose output has to
//! be trusted and no source tree needed beside a ten-year-old binary.
//!
//! # The format, and why this one
//!
//! CycloneDX 1.5, JSON (OWASP CycloneDX Specification v1.5, JSON schema
//! `bom-1.5.schema.json`, <https://cyclonedx.org/docs/1.5/json/>). Its
//! required members can all be filled truthfully from an offline checkout:
//!
//! - the root object requires `bomFormat` (`"CycloneDX"`), `specVersion` and
//!   `version` (an integer, at least 1);
//! - `definitions/component` requires `type` and `name`;
//! - `definitions/hash` requires `alg` and `content`, the content a hex
//!   string of 32, 40, 64, 96 or 128 digits;
//! - `definitions/dependency` requires `ref`;
//! - `definitions/license` is exactly one of `id` (an SPDX identifier) or
//!   `name`.
//!
//! `metadata.timestamp` and `serialNumber` are optional there. SPDX 2.3 was
//! the alternative and was not chosen because it *requires* a creation time
//! and a unique document namespace (SPDX 2.3 §6.9 `created`, §6.5
//! `documentNamespace`): an SBOM that must carry the clock cannot be
//! byte-identical across two runs, and "regenerate it and compare" is the
//! check that keeps a generated artifact honest. Here a timestamp is written
//! only when the caller supplies one, and no serial number is written at
//! all — RFC 4122 identifiers are random or name-based, and this document's
//! identity is its content.
//!
//! # What it lists
//!
//! - **Every package of the lock file in scope**, once: the root (the
//!   `qemicore-cli` package, whose binary is the artifact) as
//!   `metadata.component`, the rest as `components`. A registry package has
//!   its package URL (`pkg:cargo/<name>@<version>`, package-url
//!   specification, type `cargo`, whose default repository is crates.io) and
//!   the registry's SHA-256 from the lock file as its hash.
//! - **The dependency graph**, edge for edge as the lock file records it.
//! - **The vendored data sets** compiled into the engine, as components of
//!   type `data`, each with its manifest's path and BLAKE3 digest.
//!
//! [`Scope::Binary`] lists what the lock file makes reachable from the root;
//! [`Scope::Workspace`] lists every package in the lock file. The lock file
//! does not distinguish build-time, development and platform-specific edges,
//! so "reachable" is a superset of what is linked into any one binary; it is
//! never a subset.
//!
//! # Licences: stated where known, not guessed where not
//!
//! A lock file does not record licences. For **workspace members** the
//! licence is the workspace's own (`[workspace.package] license`, which every
//! member inherits — a test holds that) and is written as an SPDX `id`. For
//! **third-party packages** no licence member is written, and each carries
//! the property `qemicore:license = NOASSERTION`: the policy they were
//! admitted under is the allow-list of `deny.toml`, recorded once in
//! `metadata.properties`, and an allow-list is a statement about the set, not
//! about any member. A **data set** has the licence its own manifest states,
//! and the generator refuses to run if the manifest compiled in beside it no
//! longer contains that identifier. The benchmark sets carry several terms,
//! one per set, in their manifest; they get no licence member and the same
//! `NOASSERTION` property, with the manifest named.
//!
//! The effective-core-potential definitions live in source
//! (`qemicore_basis::ecp_library`) under the basis notice, not in a data
//! file, and so are covered by the `qemicore-basis` component.

use std::collections::{BTreeMap, BTreeSet};

use qemicore_common::{QError, Result};
use serde::Serialize;

use super::lock::{self, Package};
use super::release::{self, Release};

/// The CycloneDX specification version written.
pub const SPEC_VERSION: &str = "1.5";
/// The lock-file package whose binary is the artifact.
pub const ROOT_PACKAGE: &str = "qemicore-cli";
/// The only registry `deny.toml` admits, and the one `pkg:cargo` means.
const CRATES_IO: &str = "registry+https://github.com/rust-lang/crates.io-index";
/// The licence policy file compiled in beside the lock file.
const DENY: &str = include_str!("../../../../deny.toml");

/// Which packages of the lock file an SBOM lists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    /// The root package and everything the lock file makes reachable from
    /// it: the shipped binary, as a superset.
    Binary,
    /// Every package in the lock file: tools, test crates and all.
    Workspace,
}

impl Scope {
    /// The name the CLI and the document use.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Binary => "binary",
            Self::Workspace => "workspace",
        }
    }
}

/// A vendored data set compiled into the engine.
#[derive(Debug, Clone, Copy)]
pub struct DataSet {
    /// Component name.
    pub name: &'static str,
    /// Path of its manifest in the source tree.
    pub manifest_path: &'static str,
    /// The manifest, as compiled in.
    pub manifest: &'static str,
    /// The SPDX identifier the manifest states, which must appear in it
    /// verbatim; `None` where the manifest states terms per entry.
    pub licence: Option<&'static str>,
}

/// The data sets of this build. Each licence is checked against the manifest
/// text at generation time, so the table cannot outlive what it describes.
pub const DATA_SETS: [DataSet; 11] = [
    DataSet {
        name: "qemicore-data-basis",
        manifest_path: "data/basis/manifest.toml",
        manifest: include_str!("../../../../data/basis/manifest.toml"),
        licence: Some("BSD-3-Clause"),
    },
    DataSet {
        name: "qemicore-data-benchmarks",
        manifest_path: "data/benchmarks/manifest.toml",
        manifest: include_str!("../../../../data/benchmarks/manifest.toml"),
        licence: None,
    },
    DataSet {
        name: "qemicore-data-cm5",
        manifest_path: "data/cm5/manifest.json",
        manifest: include_str!("../../../../data/cm5/manifest.json"),
        licence: Some("Apache-2.0"),
    },
    DataSet {
        name: "qemicore-data-isotope-abundances",
        manifest_path: "data/isotopes/abundance-manifest.json",
        manifest: include_str!("../../../../data/isotopes/abundance-manifest.json"),
        licence: Some("CC-BY-3.0"),
    },
    DataSet {
        name: "qemicore-data-isotope-masses",
        manifest_path: "data/isotopes/manifest.json",
        manifest: include_str!("../../../../data/isotopes/manifest.json"),
        licence: Some("CC-BY-3.0"),
    },
    DataSet {
        name: "qemicore-data-pseudopotentials",
        manifest_path: "data/pseudo/manifest.json",
        manifest: include_str!("../../../../data/pseudo/manifest.json"),
        licence: Some("CC-BY-4.0"),
    },
    DataSet {
        name: "qemicore-data-pseudopotentials-fr",
        manifest_path: "data/pseudo/manifest-fr.json",
        manifest: include_str!("../../../../data/pseudo/manifest-fr.json"),
        licence: Some("CC-BY-4.0"),
    },
    DataSet {
        name: "qemicore-data-pseudopotentials-refit",
        manifest_path: "data/pseudo/manifest-refit.json",
        manifest: include_str!("../../../../data/pseudo/manifest-refit.json"),
        licence: Some("CC-BY-4.0"),
    },
    DataSet {
        name: "qemicore-data-pseudopotentials-semicore",
        manifest_path: "data/pseudo/manifest-semicore.json",
        manifest: include_str!("../../../../data/pseudo/manifest-semicore.json"),
        licence: Some("CC-BY-4.0"),
    },
    DataSet {
        name: "qemicore-data-symmetry-hall",
        manifest_path: "data/symmetry/manifest.json",
        manifest: include_str!("../../../../data/symmetry/manifest.json"),
        licence: Some("BSD-3-Clause"),
    },
    DataSet {
        name: "qemicore-data-symmetry-wyckoff",
        manifest_path: "data/symmetry/wyckoff-manifest.json",
        manifest: include_str!("../../../../data/symmetry/wyckoff-manifest.json"),
        licence: Some("BSD-3-Clause"),
    },
];

/// Everything an SBOM is assembled from.
#[derive(Debug, Clone)]
pub struct Inputs<'a> {
    /// `Cargo.lock`.
    pub lock: &'a str,
    /// `deny.toml`, for the licence allow-list.
    pub deny: &'a str,
    /// The licence every workspace member inherits, as an SPDX identifier.
    pub workspace_licence: &'a str,
    /// The lock-file package the artifact is built from.
    pub root: &'a str,
    /// The data sets compiled in.
    pub data: &'a [DataSet],
    /// The release the document describes.
    pub release: &'a Release,
    /// Which packages to list.
    pub scope: Scope,
    /// `metadata.timestamp`, RFC 3339 in UTC, when the caller wants one. It
    /// never comes from the clock.
    pub timestamp: Option<&'a str>,
}

#[derive(Serialize)]
struct Bom {
    #[serde(rename = "bomFormat")]
    format: &'static str,
    #[serde(rename = "specVersion")]
    spec_version: &'static str,
    version: u32,
    metadata: Metadata,
    components: Vec<Component>,
    dependencies: Vec<Dependency>,
}

#[derive(Serialize)]
struct Metadata {
    #[serde(skip_serializing_if = "Option::is_none")]
    timestamp: Option<String>,
    component: Component,
    properties: Vec<Property>,
}

#[derive(Serialize)]
struct Component {
    #[serde(rename = "type")]
    kind: &'static str,
    #[serde(rename = "bom-ref")]
    bom_ref: String,
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    version: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    hashes: Vec<Hash>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    licenses: Vec<LicenseChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    purl: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    properties: Vec<Property>,
}

#[derive(Serialize)]
struct Hash {
    alg: &'static str,
    content: String,
}

#[derive(Serialize)]
struct LicenseChoice {
    license: License,
}

#[derive(Serialize)]
struct License {
    id: String,
}

#[derive(Serialize)]
struct Property {
    name: &'static str,
    value: String,
}

#[derive(Serialize)]
struct Dependency {
    #[serde(rename = "ref")]
    reference: String,
    #[serde(rename = "dependsOn")]
    depends_on: Vec<String>,
}

fn refuse(message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: "sbom".into(),
        message: message.into(),
    }
}

fn property(name: &'static str, value: impl Into<String>) -> Property {
    Property {
        name,
        value: value.into(),
    }
}

/// Percent-encode a package-URL component: the unreserved characters of RFC
/// 3986 pass, everything else is `%XX`. A version with build metadata
/// (`1.0.0+wasi`) is the case that needs it.
fn purl_encode(text: &str) -> String {
    let mut encoded = String::with_capacity(text.len());
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_' | b'~') {
            encoded.push(char::from(byte));
        } else {
            use std::fmt::Write as _;
            let _ = write!(encoded, "%{byte:02X}");
        }
    }
    encoded
}

/// The reference a package is known by inside the document. A registry
/// package's is its package URL; a workspace member has no registry and so
/// no package URL, and is named under a `qemicore:` scheme instead.
fn reference(package: &Package) -> String {
    if package.is_workspace_member() {
        format!("qemicore:workspace/{}@{}", package.name, package.version)
    } else {
        format!(
            "pkg:cargo/{}@{}",
            purl_encode(&package.name),
            purl_encode(&package.version)
        )
    }
}

fn package_component(
    package: &Package,
    inputs: &Inputs<'_>,
    kind: &'static str,
) -> Result<Component> {
    if package.is_workspace_member() {
        return Ok(Component {
            kind,
            bom_ref: reference(package),
            name: package.name.clone(),
            version: Some(package.version.clone()),
            hashes: Vec::new(),
            licenses: vec![LicenseChoice {
                license: License {
                    id: inputs.workspace_licence.to_string(),
                },
            }],
            purl: None,
            properties: Vec::new(),
        });
    }
    if package.source.as_deref() != Some(CRATES_IO) {
        return Err(refuse(format!(
            "{} {} comes from {:?}; only crates.io packages have the package URL written here, \
             and deny.toml admits no other source",
            package.name,
            package.version,
            package.source.as_deref().unwrap_or_default()
        )));
    }
    let checksum = package.checksum.as_deref().unwrap_or_default();
    if checksum.len() != 64 || !checksum.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(refuse(format!(
            "{} {} has no SHA-256 registry checksum in the lock file (found {checksum:?})",
            package.name, package.version
        )));
    }
    Ok(Component {
        kind,
        bom_ref: reference(package),
        name: package.name.clone(),
        version: Some(package.version.clone()),
        hashes: vec![Hash {
            alg: "SHA-256",
            content: checksum.to_ascii_lowercase(),
        }],
        licenses: Vec::new(),
        purl: Some(reference(package)),
        properties: vec![property("qemicore:license", "NOASSERTION")],
    })
}

fn data_component(set: &DataSet) -> Result<Component> {
    let mut properties = vec![
        property("qemicore:manifest", set.manifest_path),
        property(
            "qemicore:manifest-blake3",
            blake3::hash(set.manifest.replace("\r\n", "\n").as_bytes())
                .to_hex()
                .to_string(),
        ),
    ];
    let licenses = if let Some(id) = set.licence {
        if !set.manifest.contains(id) {
            return Err(refuse(format!(
                "{} no longer states the licence {id} this build lists for {}",
                set.manifest_path, set.name
            )));
        }
        vec![LicenseChoice {
            license: License { id: id.to_string() },
        }]
    } else {
        properties.push(property("qemicore:license", "NOASSERTION"));
        Vec::new()
    };
    Ok(Component {
        kind: "data",
        bom_ref: format!("qemicore:data/{}", set.name),
        name: set.name.to_string(),
        version: None,
        hashes: Vec::new(),
        licenses,
        purl: None,
        properties,
    })
}

/// The identifiers of the `allow = [...]` list of a `deny.toml`.
fn allow_list(deny: &str) -> Result<Vec<String>> {
    let mut allowed = Vec::new();
    let mut inside = false;
    for line in deny.lines() {
        let line = line.split('#').next().unwrap_or_default().trim();
        if !inside {
            inside = line.replace(' ', "") == "allow=[";
            continue;
        }
        if line == "]" {
            return Ok(allowed);
        }
        if line.is_empty() {
            continue;
        }
        let id = line
            .trim_end_matches(',')
            .strip_prefix('"')
            .and_then(|rest| rest.strip_suffix('"'))
            .ok_or_else(|| {
                refuse(format!(
                    "deny.toml allow-list entry {line:?} is not a string"
                ))
            })?;
        allowed.push(id.to_string());
    }
    Err(refuse(
        "deny.toml has no `allow = [` list to record as the licence policy",
    ))
}

/// Whether `text` has the shape `YYYY-MM-DDThh:mm:ssZ`.
fn is_utc_timestamp(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.len() == 20
        && bytes.iter().enumerate().all(|(index, &byte)| match index {
            4 | 7 => byte == b'-',
            10 => byte == b'T',
            13 | 16 => byte == b':',
            19 => byte == b'Z',
            _ => byte.is_ascii_digit(),
        })
}

/// The RFC 3339 UTC timestamp of a count of seconds since the Unix epoch:
/// what `SOURCE_DATE_EPOCH` holds, in the form `metadata.timestamp` takes.
///
/// The civil date is computed by the days-from-civil inverse of Howard
/// Hinnant's `chrono`-compatible algorithms (proleptic Gregorian calendar,
/// 400-year eras of 146 097 days).
#[must_use]
pub fn timestamp_from_epoch(seconds: u64) -> String {
    let days = seconds / 86_400;
    let rest = seconds % 86_400;
    // Shift the epoch to 0000-03-01, so a leap day is the last of its year.
    let z = days + 719_468;
    let era = z / 146_097;
    let day_of_era = z % 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * shifted_month + 2) / 5 + 1;
    let month = if shifted_month < 10 {
        shifted_month + 3
    } else {
        shifted_month - 9
    };
    let year = year_of_era + era * 400 + u64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rest / 3_600,
        rest % 3_600 / 60,
        rest % 60
    )
}

/// The lock file as a graph: its packages, the root's index, each package's
/// resolved dependencies, and the indices in scope.
struct Graph {
    packages: Vec<Package>,
    root: usize,
    edges: Vec<Vec<usize>>,
    included: BTreeSet<usize>,
}

fn graph(inputs: &Inputs<'_>) -> Result<Graph> {
    let packages = lock::parse(inputs.lock)?;
    let root = packages
        .iter()
        .position(|p| p.name == inputs.root && p.is_workspace_member())
        .ok_or_else(|| {
            refuse(format!(
                "the lock file has no workspace package named {:?}",
                inputs.root
            ))
        })?;
    // Edges, resolved once: a dependency string that names no package or two
    // is a lock file this build should not describe.
    let mut edges: Vec<Vec<usize>> = Vec::with_capacity(packages.len());
    for package in &packages {
        let mut targets = BTreeSet::new();
        for dependency in &package.dependencies {
            targets.insert(lock::resolve(&packages, dependency)?);
        }
        edges.push(targets.into_iter().collect());
    }
    let included: BTreeSet<usize> = match inputs.scope {
        Scope::Workspace => (0..packages.len()).collect(),
        Scope::Binary => {
            let mut seen = BTreeSet::from([root]);
            let mut frontier = vec![root];
            while let Some(index) = frontier.pop() {
                for &target in &edges[index] {
                    if seen.insert(target) {
                        frontier.push(target);
                    }
                }
            }
            seen
        }
    };

    let mut seen_references = BTreeMap::new();
    for &index in &included {
        let reference = reference(&packages[index]);
        if let Some(previous) = seen_references.insert(reference.clone(), index) {
            return Err(refuse(format!(
                "the lock file lists {reference} twice (packages {previous} and {index})"
            )));
        }
    }
    Ok(Graph {
        packages,
        root,
        edges,
        included,
    })
}

/// Assemble an SBOM.
///
/// The output is a function of `inputs` alone: members in a fixed order,
/// components and dependencies sorted by reference, a trailing newline.
///
/// # Errors
/// [`QError::InvalidInput`] under `sbom` or `lock` when the lock file does
/// not parse or is not self-consistent, the root package is not in it, a
/// registry package is not from crates.io or has no SHA-256 checksum, a data
/// manifest no longer states its listed licence, the allow-list cannot be
/// read, or the timestamp is not `YYYY-MM-DDThh:mm:ssZ`.
pub fn cyclonedx(inputs: &Inputs<'_>) -> Result<String> {
    if let Some(timestamp) = inputs.timestamp
        && !is_utc_timestamp(timestamp)
    {
        return Err(refuse(format!(
            "timestamp {timestamp:?} is not RFC 3339 in UTC (YYYY-MM-DDThh:mm:ssZ)"
        )));
    }
    let Graph {
        packages,
        root,
        edges,
        included,
    } = graph(inputs)?;

    let mut components = Vec::new();
    for &index in &included {
        if index != root {
            components.push(package_component(&packages[index], inputs, "library")?);
        }
    }
    for set in inputs.data {
        components.push(data_component(set)?);
    }
    components.sort_by(|a, b| a.bom_ref.cmp(&b.bom_ref));

    let mut dependencies: Vec<Dependency> = included
        .iter()
        .map(|&index| {
            let mut depends_on: Vec<String> = edges[index]
                .iter()
                .map(|&target| reference(&packages[target]))
                .collect();
            if index == root {
                depends_on.extend(
                    inputs
                        .data
                        .iter()
                        .map(|set| format!("qemicore:data/{}", set.name)),
                );
            }
            depends_on.sort();
            Dependency {
                reference: reference(&packages[index]),
                depends_on,
            }
        })
        .collect();
    dependencies.sort_by(|a, b| a.reference.cmp(&b.reference));

    let bom = Bom {
        format: "CycloneDX",
        spec_version: SPEC_VERSION,
        version: 1,
        metadata: Metadata {
            timestamp: inputs.timestamp.map(str::to_owned),
            component: package_component(&packages[root], inputs, "application")?,
            properties: vec![
                property("qemicore:release", inputs.release.identity.clone()),
                property("qemicore:toolchain", inputs.release.toolchain.clone()),
                property(
                    "qemicore:numerical-convention",
                    inputs.release.numerical_convention.clone(),
                ),
                property(
                    "qemicore:dependencies-blake3",
                    inputs.release.dependencies.clone(),
                ),
                property("qemicore:sbom-scope", inputs.scope.as_str()),
                property("qemicore:license-policy", "deny.toml allow-list"),
                property(
                    "qemicore:license-policy-allow",
                    allow_list(inputs.deny)?.join(", "),
                ),
            ],
        },
        components,
        dependencies,
    };
    serde_json::to_string_pretty(&bom)
        .map(|text| format!("{text}\n"))
        .map_err(|e| QError::Internal {
            location: "replay::sbom::cyclonedx".into(),
            message: e.to_string(),
        })
}

/// The SBOM of the running build, from the lock file, policy and data
/// manifests compiled into it.
///
/// # Errors
/// As [`cyclonedx`]; with compiled-in inputs any of them is a defect of the
/// build.
pub fn of_this_build(scope: Scope, timestamp: Option<&str>) -> Result<String> {
    cyclonedx(&Inputs {
        lock: release::LOCK,
        deny: DENY,
        workspace_licence: env!("CARGO_PKG_LICENSE"),
        root: ROOT_PACKAGE,
        data: &DATA_SETS,
        release: &release::running()?,
        scope,
        timestamp,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn parsed(scope: Scope) -> Value {
        serde_json::from_str(&of_this_build(scope, None).unwrap()).unwrap()
    }

    fn references(document: &Value) -> Vec<String> {
        std::iter::once(&document["metadata"]["component"])
            .chain(document["components"].as_array().unwrap())
            .map(|c| c["bom-ref"].as_str().unwrap().to_string())
            .collect()
    }

    /// Every package of the lock file, exactly once, counted against the
    /// lock file read a second way: by counting its `[[package]]` headers
    /// and pairing each `name` line with the `version` line after it.
    #[test]
    fn the_workspace_sbom_lists_every_locked_package_exactly_once() {
        let document = parsed(Scope::Workspace);
        let listed: Vec<String> = references(&document)
            .into_iter()
            .filter(|r| !r.starts_with("qemicore:data/"))
            .collect();
        let headers = release::LOCK
            .lines()
            .filter(|l| l.trim() == "[[package]]")
            .count();
        assert!(headers > 50, "the lock file has {headers} packages");
        assert_eq!(listed.len(), headers);
        assert_eq!(
            listed.iter().collect::<BTreeSet<_>>().len(),
            headers,
            "a duplicate"
        );

        let lines: Vec<&str> = release::LOCK.lines().collect();
        for (index, line) in lines.iter().enumerate() {
            let Some(name) = line
                .strip_prefix("name = \"")
                .and_then(|r| r.strip_suffix('"'))
            else {
                continue;
            };
            let version = lines[index + 1]
                .strip_prefix("version = \"")
                .and_then(|r| r.strip_suffix('"'))
                .expect("a version follows a name");
            let registry = lines
                .get(index + 2)
                .is_some_and(|l| l.starts_with("source = "));
            let wanted = if registry {
                format!("pkg:cargo/{name}@{}", version.replace('+', "%2B"))
            } else {
                format!("qemicore:workspace/{name}@{version}")
            };
            assert_eq!(
                listed.iter().filter(|r| **r == wanted).count(),
                1,
                "{wanted} is not listed exactly once"
            );
        }
    }

    /// The members CycloneDX 1.5 requires, by the schema's own lists.
    #[test]
    fn required_members_are_present_and_well_formed() {
        let document = parsed(Scope::Workspace);
        assert_eq!(document["bomFormat"], "CycloneDX");
        assert_eq!(document["specVersion"], "1.5");
        assert_eq!(document["version"], 1);
        assert!(document.get("serialNumber").is_none());
        assert!(document["metadata"].get("timestamp").is_none());
        assert_eq!(document["metadata"]["component"]["type"], "application");
        assert_eq!(document["metadata"]["component"]["name"], ROOT_PACKAGE);
        let kinds = ["application", "library", "data"];
        let mut third_party = 0;
        for component in std::iter::once(&document["metadata"]["component"])
            .chain(document["components"].as_array().unwrap())
        {
            let name = component["name"].as_str().expect("name");
            assert!(!name.is_empty());
            assert!(
                kinds.contains(&component["type"].as_str().expect("type")),
                "{name}"
            );
            for hash in component["hashes"].as_array().into_iter().flatten() {
                assert_eq!(hash["alg"], "SHA-256");
                let content = hash["content"].as_str().unwrap();
                assert!(content.len() == 64 && content.bytes().all(|b| b.is_ascii_hexdigit()));
            }
            for choice in component["licenses"].as_array().into_iter().flatten() {
                let license = choice["license"].as_object().unwrap();
                assert_eq!(license.len(), 1, "exactly one of id or name: {name}");
                assert!(license["id"].is_string());
            }
            if let Some(purl) = component["purl"].as_str() {
                third_party += 1;
                assert_eq!(purl, component["bom-ref"]);
                assert!(purl.starts_with("pkg:cargo/") && purl.contains('@'));
                assert_eq!(component["hashes"].as_array().unwrap().len(), 1);
                // No licence is asserted for a package the lock file states none for.
                assert!(component.get("licenses").is_none(), "{name}");
                assert_eq!(component["properties"][0]["name"], "qemicore:license");
                assert_eq!(component["properties"][0]["value"], "NOASSERTION");
            } else if component["type"] != "data" {
                assert_eq!(
                    component["licenses"][0]["license"]["id"], "Apache-2.0",
                    "{name}"
                );
            }
        }
        assert!(third_party > 20);
        // Every dependency reference is a listed component, and every listed
        // package has a dependency entry.
        let known: BTreeSet<String> = references(&document).into_iter().collect();
        let mut with_entry = BTreeSet::new();
        for dependency in document["dependencies"].as_array().unwrap() {
            let reference = dependency["ref"].as_str().expect("ref");
            assert!(known.contains(reference), "{reference}");
            assert!(with_entry.insert(reference.to_string()));
            let targets = dependency["dependsOn"].as_array().unwrap();
            let unique: BTreeSet<&str> = targets.iter().map(|t| t.as_str().unwrap()).collect();
            assert_eq!(unique.len(), targets.len(), "dependsOn must be unique");
            for target in unique {
                assert!(known.contains(target), "{reference} -> {target}");
            }
        }
        for reference in known.iter().filter(|r| !r.starts_with("qemicore:data/")) {
            assert!(
                with_entry.contains(reference),
                "{reference} has no dependency entry"
            );
        }
    }

    #[test]
    fn the_binary_scope_is_the_reachable_closure_and_nothing_else() {
        let binary: BTreeSet<String> = references(&parsed(Scope::Binary)).into_iter().collect();
        let workspace: BTreeSet<String> =
            references(&parsed(Scope::Workspace)).into_iter().collect();
        assert!(binary.is_subset(&workspace));
        assert!(binary.len() < workspace.len());
        let has = |set: &BTreeSet<String>, name: &str| {
            set.iter().any(|r| r.contains(&format!("/{name}@")))
        };
        for shipped in [
            "qemicore-cli",
            "qemicore-workflow",
            "qemicore-common",
            "serde_json",
            "blake3",
            "rayon",
            "rusqlite",
        ] {
            assert!(has(&binary, shipped), "{shipped} is in the binary");
        }
        for unshipped in ["card-check", "manual-gen", "qemicore-tests"] {
            assert!(
                has(&workspace, unshipped),
                "{unshipped} is in the workspace"
            );
            assert!(!has(&binary, unshipped), "{unshipped} is not in the binary");
        }
        // Closed under the document's own edges: nothing reachable is missing.
        let document = parsed(Scope::Binary);
        for dependency in document["dependencies"].as_array().unwrap() {
            for target in dependency["dependsOn"].as_array().unwrap() {
                assert!(binary.contains(target.as_str().unwrap()));
            }
        }
    }

    #[test]
    fn data_sets_carry_their_manifest_licences_and_digests() {
        let document = parsed(Scope::Binary);
        let data: Vec<&Value> = document["components"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|c| c["type"] == "data")
            .collect();
        assert_eq!(data.len(), DATA_SETS.len());
        for (component, set) in data.iter().zip(&DATA_SETS) {
            assert_eq!(component["name"], set.name);
            assert_eq!(component["properties"][0]["value"], set.manifest_path);
            assert_eq!(
                component["properties"][1]["value"],
                blake3::hash(set.manifest.as_bytes()).to_hex().as_str()
            );
            if let Some(id) = set.licence {
                assert_eq!(component["licenses"][0]["license"]["id"], id);
                assert!(set.manifest.contains(id));
            } else {
                assert!(component.get("licenses").is_none());
                assert_eq!(component["properties"][2]["value"], "NOASSERTION");
            }
        }
        // A table entry that has outlived its manifest is refused, not written.
        let stale = [DataSet {
            licence: Some("MIT"),
            ..DATA_SETS[0]
        }];
        let release = release::running().unwrap();
        let error = cyclonedx(&Inputs {
            lock: release::LOCK,
            deny: DENY,
            workspace_licence: "Apache-2.0",
            root: ROOT_PACKAGE,
            data: &stale,
            release: &release,
            scope: Scope::Binary,
            timestamp: None,
        })
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("no longer states the licence MIT"),
            "{error}"
        );
    }

    #[test]
    fn output_is_byte_identical_and_carries_no_clock_unless_given_one() {
        for scope in [Scope::Binary, Scope::Workspace] {
            let once = of_this_build(scope, None).unwrap();
            assert_eq!(once, of_this_build(scope, None).unwrap());
            assert!(once.ends_with("}\n"));
            assert!(!once.contains("timestamp"));
        }
        let stamped = of_this_build(Scope::Binary, Some("2026-10-14T00:00:00Z")).unwrap();
        let document: Value = serde_json::from_str(&stamped).unwrap();
        assert_eq!(document["metadata"]["timestamp"], "2026-10-14T00:00:00Z");
        for bad in [
            "2026-10-14",
            "2026-10-14 00:00:00Z",
            "2026-10-14T00:00:00+09:00",
            "now",
        ] {
            assert!(of_this_build(Scope::Binary, Some(bad)).is_err(), "{bad}");
        }
        let policy = &document["metadata"]["properties"];
        let allow = policy
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["name"] == "qemicore:license-policy-allow")
            .unwrap();
        let allowed = allow["value"].as_str().unwrap();
        assert!(
            allowed.starts_with("Apache-2.0, ") && allowed.ends_with("Unlicense"),
            "{allowed}"
        );
        for id in [
            "MIT",
            "MPL-2.0",
            "CC0-1.0",
            "Apache-2.0 WITH LLVM-exception",
        ] {
            assert!(
                allowed.split(", ").any(|a| a == id),
                "{id} is in the allow-list"
            );
        }
        assert!(!allowed.contains('#') && !allowed.contains('"'));
    }

    /// The epoch conversion against dates known independently of it.
    #[test]
    fn epoch_seconds_become_the_civil_date() {
        assert_eq!(timestamp_from_epoch(0), "1970-01-01T00:00:00Z");
        assert_eq!(timestamp_from_epoch(86_399), "1970-01-01T23:59:59Z");
        // 2000-02-29 and the day after: a leap day in a century year that is one.
        assert_eq!(timestamp_from_epoch(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(timestamp_from_epoch(951_868_800), "2000-03-01T00:00:00Z");
        // The 32-bit rollover, and one billion seconds.
        assert_eq!(timestamp_from_epoch(2_147_483_647), "2038-01-19T03:14:07Z");
        assert_eq!(timestamp_from_epoch(1_000_000_000), "2001-09-09T01:46:40Z");
        // 2100 is not a leap year: 28 February is followed by 1 March.
        assert_eq!(timestamp_from_epoch(4_107_456_000), "2100-02-28T00:00:00Z");
        assert_eq!(timestamp_from_epoch(4_107_542_400), "2100-03-01T00:00:00Z");
        assert!(is_utc_timestamp(&timestamp_from_epoch(1_800_000_000)));
    }

    #[test]
    fn unusable_lock_files_are_refused_by_name() {
        let release = release::running().unwrap();
        let run = |lock: &str, root: &str| {
            cyclonedx(&Inputs {
                lock,
                deny: DENY,
                workspace_licence: "Apache-2.0",
                root,
                data: &[],
                release: &release,
                scope: Scope::Workspace,
                timestamp: None,
            })
        };
        let head = "version = 4\n\n[[package]]\nname = \"app\"\nversion = \"0.1.0\"\ndependencies = [\n \"dep\",\n]\n\n";
        let registry = "source = \"registry+https://github.com/rust-lang/crates.io-index\"\n";
        let good = format!(
            "{head}[[package]]\nname = \"dep\"\nversion = \"1.0.0+meta\"\n{registry}checksum = \"{}\"\n",
            "ab".repeat(32)
        );
        let document: Value = serde_json::from_str(&run(&good, "app").unwrap()).unwrap();
        assert_eq!(
            document["components"][0]["purl"],
            "pkg:cargo/dep@1.0.0%2Bmeta"
        );
        assert_eq!(
            document["dependencies"][1]["dependsOn"][0],
            "pkg:cargo/dep@1.0.0%2Bmeta"
        );

        let cases = [
            (good.clone(), "absent", "no workspace package named"),
            (
                good.replace(&"ab".repeat(32), "abcd"),
                "app",
                "no SHA-256 registry checksum",
            ),
            (
                good.replace(
                    "registry+https://github.com/rust-lang/crates.io-index",
                    "git+https://example.org/dep",
                ),
                "app",
                "only crates.io",
            ),
            (head.to_string(), "app", "no package for"),
        ];
        for (lock, root, wanted) in cases {
            let error = run(&lock, root).unwrap_err().to_string();
            assert!(error.contains(wanted), "{wanted}: {error}");
        }
        let error = cyclonedx(&Inputs {
            lock: &good,
            deny: "[licenses]\n",
            workspace_licence: "Apache-2.0",
            root: "app",
            data: &[],
            release: &release,
            scope: Scope::Workspace,
            timestamp: None,
        })
        .unwrap_err();
        assert!(error.to_string().contains("allow"), "{error}");
    }
}

//! The release identity: which build produced a number.
//!
//! "Same input, same answer, ten years later" is a claim about a
//! pair — an input and a build — and a record that names only the input
//! cannot be checked against it. This module names the build.
//!
//! # What the identity is made of, and why only this
//!
//! Four things, all of them available in an offline checkout with no remote
//! and no build script, and all of them compiled into the binary so that it
//! can state its own identity with no source tree beside it:
//!
//! - the **package version** (`CARGO_PKG_VERSION`), which is what a release
//!   tag names and what every result already carries as `run.version`;
//! - the **numerical convention** ([`mod@crate::execute`]'s constant, already
//!   carried as `run.numerical_convention`), the house rule for a change of
//!   numerical output inside one version;
//! - the **toolchain channel** pinned in `rust-toolchain.toml`, which that
//!   file's own header calls part of the reproducibility envelope;
//! - a digest of the **third-party dependency closure** recorded in
//!   `Cargo.lock`: every registry package's name, version and registry
//!   checksum.
//!
//! Workspace members are left out of that digest on purpose. Their lock
//! entries carry only names and internal edges, so including them would move
//! the identity whenever a crate is added or an internal dependency is drawn
//! — a change of bookkeeping — while saying nothing about their *source*,
//! which the lock file does not hash.
//!
//! # What it is not
//!
//! **It is not a source hash.** Two different commits with the same version,
//! convention, toolchain and third-party closure share one identity. A git
//! commit is not reliably available at build time without a build script
//! that shells out to git, which would fail outside a checkout and tie the
//! build to the state of a directory; a hash of the sources would need the
//! same script. Neither is done. The consequence is stated where it bites,
//! in [`crate::replay::capsule`]: a development sample for an identity may be
//! regenerated, a released one may not, and the bitwise gate is what notices
//! when the numbers moved under an unchanged identity.
//!
//! **It is not the platform.** The target a binary was built for is recorded
//! beside the identity ([`platform`]), not inside it: one release has several
//! artifacts, and transcendental functions come from the platform's maths
//! library, so "the same release on another platform" is a comparison worth
//! being able to name.

use qemicore_common::{QError, Result};
use serde::{Deserialize, Serialize};

use super::lock;

/// The lock file this binary was built from.
pub(crate) const LOCK: &str = include_str!("../../../../Cargo.lock");
/// The toolchain pin this binary was built under.
const TOOLCHAIN: &str = include_str!("../../../../rust-toolchain.toml");
/// Domain separation for the two digests, versioned so a change of
/// construction is a different identity and not a silent one.
const DEPENDENCIES_DOMAIN: &[u8] = b"qemicore/release-dependencies/1\0";
const IDENTITY_DOMAIN: &[u8] = b"qemicore/release-identity/1\0";

/// A build, named by what determines its numbers as far as an offline
/// checkout can state them. See the module documentation for the limits.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Release {
    /// `qemicore-<version>-<16 hex digits>`: the version, readable, and a
    /// digest of all four components. Safe as a directory name.
    pub identity: String,
    /// Package version; equal to a result's `run.version`.
    pub version: String,
    /// Numerical-output convention; equal to a result's
    /// `run.numerical_convention`.
    pub numerical_convention: String,
    /// The `channel` of `rust-toolchain.toml`.
    pub toolchain: String,
    /// BLAKE3, in hex, over every registry package of `Cargo.lock` as
    /// `name version checksum`, one per line, sorted.
    pub dependencies: String,
}

impl Release {
    /// The identity of a build with these four inputs.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when the toolchain file names no channel or
    /// the lock file does not parse, or a registry package has no checksum.
    pub fn of(
        version: &str,
        numerical_convention: &str,
        toolchain_file: &str,
        lock_file: &str,
    ) -> Result<Self> {
        let toolchain = channel(toolchain_file)?;
        let dependencies = dependencies_digest(lock_file)?;
        Ok(Self {
            identity: identity(version, numerical_convention, &toolchain, &dependencies),
            version: version.to_string(),
            numerical_convention: numerical_convention.to_string(),
            toolchain,
            dependencies,
        })
    }

    /// The components in which `other` differs from this release, by field
    /// name: what to say when two identities are not the same.
    #[must_use]
    pub fn differs_in(&self, other: &Self) -> Vec<&'static str> {
        [
            ("version", self.version != other.version),
            (
                "numerical_convention",
                self.numerical_convention != other.numerical_convention,
            ),
            ("toolchain", self.toolchain != other.toolchain),
            ("dependencies", self.dependencies != other.dependencies),
        ]
        .into_iter()
        .filter_map(|(name, differs)| differs.then_some(name))
        .collect()
    }

    /// Whether the identity string is the one its components give: a record
    /// whose release block was edited in one place and not the other is
    /// refused, since nothing could say which half to believe.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] naming both strings.
    pub fn check_consistent(&self) -> Result<()> {
        let expected = identity(
            &self.version,
            &self.numerical_convention,
            &self.toolchain,
            &self.dependencies,
        );
        if expected == self.identity {
            Ok(())
        } else {
            Err(QError::InvalidInput {
                field: "replay.release".into(),
                message: format!(
                    "the release block names identity {:?} but its components give {expected:?}; \
                     the block was edited",
                    self.identity
                ),
            })
        }
    }
}

/// The identity string of four components: each is length-prefixed into the
/// digest, so no two different quadruples share a preimage.
fn identity(
    version: &str,
    numerical_convention: &str,
    toolchain: &str,
    dependencies: &str,
) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(IDENTITY_DOMAIN);
    for part in [version, numerical_convention, toolchain, dependencies] {
        hasher.update(&(part.len() as u64).to_le_bytes());
        hasher.update(part.as_bytes());
    }
    format!("qemicore-{version}-{}", &hasher.finalize().to_hex()[..16])
}

/// The identity of the running build.
///
/// # Errors
/// [`QError::Internal`] if the compiled-in lock file or toolchain pin does
/// not parse, which would be a defect of the build and not of any input.
pub fn running() -> Result<Release> {
    Release::of(
        env!("CARGO_PKG_VERSION"),
        crate::execute::NUMERICAL_CONVENTION,
        TOOLCHAIN,
        LOCK,
    )
    .map_err(|error| QError::Internal {
        location: "replay::release::running".into(),
        message: format!("the compiled-in build inputs do not parse: {error}"),
    })
}

/// The platform class this binary was compiled for: architecture, operating
/// system and, where one is distinguished, the C environment — for example
/// `aarch64-macos`, `x86_64-linux-musl`, `x86_64-windows-msvc`.
///
/// Recorded beside a release identity and never inside it. See the module
/// documentation.
#[must_use]
pub fn platform() -> String {
    let environment = if cfg!(target_env = "musl") {
        "-musl"
    } else if cfg!(target_env = "gnu") {
        "-gnu"
    } else if cfg!(target_env = "msvc") {
        "-msvc"
    } else {
        ""
    };
    format!(
        "{}-{}{environment}",
        std::env::consts::ARCH,
        std::env::consts::OS
    )
}

/// The `channel` value of a `rust-toolchain.toml`.
fn channel(toolchain_file: &str) -> Result<String> {
    toolchain_file
        .lines()
        .filter_map(|line| {
            let (key, value) = line.split_once('=')?;
            (key.trim() == "channel").then(|| value.trim().trim_matches('"').to_string())
        })
        .find(|value| !value.is_empty())
        .ok_or_else(|| QError::InvalidInput {
            field: "release.toolchain".into(),
            message: "rust-toolchain.toml names no channel".into(),
        })
}

/// The digest of the third-party closure of a lock file.
fn dependencies_digest(lock_file: &str) -> Result<String> {
    let mut lines = Vec::new();
    for package in lock::parse(lock_file)? {
        if package.is_workspace_member() {
            continue;
        }
        let checksum = package
            .checksum
            .as_deref()
            .ok_or_else(|| QError::InvalidInput {
                field: "lock".into(),
                message: format!(
                    "Cargo.lock records no checksum for {} {}; a dependency without one cannot be \
                 named in a release identity",
                    package.name, package.version
                ),
            })?;
        lines.push(format!("{} {} {checksum}\n", package.name, package.version));
    }
    lines.sort();
    let mut hasher = blake3::Hasher::new();
    hasher.update(DEPENDENCIES_DOMAIN);
    for line in &lines {
        hasher.update(line.as_bytes());
    }
    Ok(hasher.finalize().to_hex().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOOLCHAIN_A: &str = "[toolchain]\nchannel    = \"1.97.1\"\nprofile = \"minimal\"\n";
    const LOCK_A: &str = "version = 4\n\n[[package]]\nname = \"app\"\nversion = \"0.1.0\"\n\
        dependencies = [\n \"dep\",\n]\n\n[[package]]\nname = \"dep\"\nversion = \"1.0.0\"\n\
        source = \"registry+https://github.com/rust-lang/crates.io-index\"\nchecksum = \"aa\"\n";

    #[test]
    fn the_running_identity_is_stable_and_names_its_parts() {
        let release = running().unwrap();
        assert_eq!(release, running().unwrap());
        assert_eq!(release.version, env!("CARGO_PKG_VERSION"));
        assert_eq!(
            release.numerical_convention,
            crate::execute::NUMERICAL_CONVENTION
        );
        assert_eq!(release.toolchain, "1.97.1");
        assert_eq!(release.dependencies.len(), 64);
        let prefix = format!("qemicore-{}-", release.version);
        let digest = release.identity.strip_prefix(&prefix).expect("prefix");
        assert_eq!(digest.len(), 16);
        assert!(digest.bytes().all(|b| b.is_ascii_hexdigit()));
        // A directory name on every platform the release targets.
        assert!(!release.identity.contains(['/', '\\', ':', ' ', '+']));
        release.check_consistent().unwrap();
        assert!(!platform().is_empty() && platform().contains('-'));
    }

    /// Each component moves the identity, and `differs_in` names it; a
    /// workspace-only change of the lock file does not.
    #[test]
    fn each_component_moves_the_identity_and_workspace_bookkeeping_does_not() {
        let base = Release::of("0.1.0", "conv/1", TOOLCHAIN_A, LOCK_A).unwrap();
        let cases = [
            (
                Release::of("0.2.0", "conv/1", TOOLCHAIN_A, LOCK_A),
                "version",
            ),
            (
                Release::of("0.1.0", "conv/2", TOOLCHAIN_A, LOCK_A),
                "numerical_convention",
            ),
            (
                Release::of(
                    "0.1.0",
                    "conv/1",
                    &TOOLCHAIN_A.replace("1.97.1", "1.98.0"),
                    LOCK_A,
                ),
                "toolchain",
            ),
            (
                Release::of(
                    "0.1.0",
                    "conv/1",
                    TOOLCHAIN_A,
                    &LOCK_A.replace("\"aa\"", "\"ab\""),
                ),
                "dependencies",
            ),
        ];
        for (other, component) in cases {
            let other = other.unwrap();
            assert_ne!(other.identity, base.identity, "{component}");
            assert_eq!(base.differs_in(&other), [component]);
            other.check_consistent().unwrap();
        }
        // A new workspace member and a new internal edge: same identity.
        let grown = LOCK_A.replace(
            "[[package]]\nname = \"dep\"",
            "[[package]]\nname = \"app-tool\"\nversion = \"0.1.0\"\ndependencies = [\n \"app\",\n]\n\n\
             [[package]]\nname = \"dep\"",
        );
        assert_eq!(
            Release::of("0.1.0", "conv/1", TOOLCHAIN_A, &grown).unwrap(),
            base
        );
        assert!(base.differs_in(&base).is_empty());
    }

    #[test]
    fn an_edited_release_block_and_unusable_inputs_are_refused() {
        let mut release = Release::of("0.1.0", "conv/1", TOOLCHAIN_A, LOCK_A).unwrap();
        release.toolchain = "1.0.0".into();
        assert!(
            release
                .check_consistent()
                .unwrap_err()
                .to_string()
                .contains("edited")
        );
        assert!(Release::of("0.1.0", "c", "[toolchain]\n", LOCK_A).is_err());
        let unchecked = LOCK_A.replace("checksum = \"aa\"\n", "");
        let error = Release::of("0.1.0", "c", TOOLCHAIN_A, &unchecked).unwrap_err();
        assert!(
            error.to_string().contains("no checksum for dep 1.0.0"),
            "{error}"
        );
    }
}

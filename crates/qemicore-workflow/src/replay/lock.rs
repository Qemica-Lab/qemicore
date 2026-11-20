//! Reading `Cargo.lock`, the one file that names every package in a build.
//!
//! The release identity and the SBOM are both statements about the dependency
//! closure, and the lock file is where Cargo records it: one `[[package]]`
//! table per package with its name, version, registry source, registry
//! checksum and the packages it depends on.
//!
//! The reader is line-based and strict, and that is deliberate. The file is
//! written by Cargo, never by hand, so its shape is regular — and a general
//! TOML parser here would be a dependency of the engine's run-time path for
//! the sake of six line shapes. Anything that is not one of those six is
//! refused with its line number: an SBOM assembled from a lock file this
//! reader only half understood would list a closure that is not the build's.

use qemicore_common::{QError, Result};

/// One `[[package]]` table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Package {
    /// Crate name.
    pub name: String,
    /// Exact version.
    pub version: String,
    /// Where it came from; absent for a workspace member, which has no
    /// registry.
    pub source: Option<String>,
    /// The registry's SHA-256 of the crate archive, in hex; absent for a
    /// workspace member.
    pub checksum: Option<String>,
    /// Dependencies as Cargo wrote them: `name`, `name version`, or
    /// `name version (source)` when a bare name would be ambiguous.
    pub dependencies: Vec<String>,
}

impl Package {
    /// Whether this package is a member of the workspace and not a
    /// third-party crate: Cargo records no source for a path package.
    #[must_use]
    pub fn is_workspace_member(&self) -> bool {
        self.source.is_none()
    }
}

fn refuse(line: usize, message: impl std::fmt::Display) -> QError {
    QError::InvalidInput {
        field: "lock".into(),
        message: format!("Cargo.lock line {line}: {message}"),
    }
}

/// The text between the quotes of `key = "value"`.
fn quoted(line: usize, text: &str) -> Result<String> {
    let inner = text
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
        .ok_or_else(|| refuse(line, format!("expected a quoted string, found {text:?}")))?;
    if inner.contains(['"', '\\']) {
        return Err(refuse(
            line,
            "a quoted string with an escape or an inner quote, which Cargo does not write",
        ));
    }
    Ok(inner.to_string())
}

/// Parse a lock file into its packages, in file order (Cargo sorts them by
/// name, then version).
///
/// Line endings are normalized first, so a checkout that converts them reads
/// the same packages.
///
/// # Errors
/// [`QError::InvalidInput`] naming the line for any shape Cargo's lock
/// formats 3 and 4 do not have, a package without a name or version, or a
/// lock format version other than 3 or 4.
pub fn parse(text: &str) -> Result<Vec<Package>> {
    let mut packages: Vec<Package> = Vec::new();
    let mut in_package = false;
    let mut in_dependencies = false;
    for (index, raw) in text.replace("\r\n", "\n").lines().enumerate() {
        let number = index + 1;
        let line = raw.trim();
        if in_dependencies {
            if line == "]" {
                in_dependencies = false;
                continue;
            }
            let item = line
                .strip_suffix(',')
                .ok_or_else(|| refuse(number, "a dependency entry without its trailing comma"))?;
            let name = quoted(number, item)?;
            packages
                .last_mut()
                .ok_or_else(|| refuse(number, "a dependency outside a package"))?
                .dependencies
                .push(name);
            continue;
        }
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "[[package]]" {
            packages.push(Package {
                name: String::new(),
                version: String::new(),
                source: None,
                checksum: None,
                dependencies: Vec::new(),
            });
            in_package = true;
            continue;
        }
        let Some((key, value)) = line.split_once(" = ") else {
            return Err(refuse(number, format!("unrecognized line {line:?}")));
        };
        if !in_package {
            if key == "version" && matches!(value, "3" | "4") {
                continue;
            }
            return Err(refuse(
                number,
                format!(
                    "`{key} = {value}` before the first package; lock formats 3 and 4 are read"
                ),
            ));
        }
        let package = packages
            .last_mut()
            .ok_or_else(|| refuse(number, "a key outside a package"))?;
        match key {
            "name" => package.name = quoted(number, value)?,
            "version" => package.version = quoted(number, value)?,
            "source" => package.source = Some(quoted(number, value)?),
            "checksum" => package.checksum = Some(quoted(number, value)?),
            "dependencies" if value == "[" => in_dependencies = true,
            other => {
                return Err(refuse(
                    number,
                    format!("unrecognized package key {other:?}"),
                ));
            }
        }
    }
    if in_dependencies {
        return Err(refuse(
            text.lines().count(),
            "an unterminated dependency list",
        ));
    }
    for package in &packages {
        if package.name.is_empty() || package.version.is_empty() {
            return Err(QError::InvalidInput {
                field: "lock".into(),
                message: format!(
                    "Cargo.lock has a package without a name or a version (name {:?}, version {:?})",
                    package.name, package.version
                ),
            });
        }
    }
    Ok(packages)
}

/// The index in `packages` of the package a dependency string names.
///
/// # Errors
/// [`QError::InvalidInput`] when the string names no package or more than
/// one, either of which means the lock file is not self-consistent.
pub fn resolve(packages: &[Package], dependency: &str) -> Result<usize> {
    let mut parts = dependency.splitn(3, ' ');
    let name = parts.next().unwrap_or_default();
    let version = parts.next();
    let source = parts
        .next()
        .map(|text| text.trim_start_matches('(').trim_end_matches(')'));
    let mut found = packages.iter().enumerate().filter(|(_, package)| {
        package.name == name
            && version.is_none_or(|v| package.version == v)
            && source.is_none_or(|s| package.source.as_deref() == Some(s))
    });
    match (found.next(), found.next()) {
        (Some((index, _)), None) => Ok(index),
        (None, _) => Err(QError::InvalidInput {
            field: "lock".into(),
            message: format!("Cargo.lock names a dependency {dependency:?} it has no package for"),
        }),
        (Some(_), Some(_)) => Err(QError::InvalidInput {
            field: "lock".into(),
            message: format!("Cargo.lock dependency {dependency:?} matches more than one package"),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SMALL: &str = "# This file is automatically @generated by Cargo.\n\
        version = 4\n\n\
        [[package]]\nname = \"app\"\nversion = \"0.1.0\"\ndependencies = [\n \"dep 1.0.0\",\n \"solo\",\n]\n\n\
        [[package]]\nname = \"dep\"\nversion = \"1.0.0\"\n\
        source = \"registry+https://github.com/rust-lang/crates.io-index\"\n\
        checksum = \"aa\"\n\n\
        [[package]]\nname = \"dep\"\nversion = \"2.0.0\"\n\
        source = \"registry+https://github.com/rust-lang/crates.io-index\"\n\
        checksum = \"bb\"\n\n\
        [[package]]\nname = \"solo\"\nversion = \"3.1.4\"\n\
        source = \"registry+https://github.com/rust-lang/crates.io-index\"\n\
        checksum = \"cc\"\n";

    #[test]
    fn packages_sources_checksums_and_edges_are_read() {
        let packages = parse(SMALL).unwrap();
        assert_eq!(packages.len(), 4);
        assert!(packages[0].is_workspace_member());
        assert_eq!(packages[0].dependencies, ["dep 1.0.0", "solo"]);
        assert_eq!(packages[1].checksum.as_deref(), Some("aa"));
        assert_eq!(resolve(&packages, "dep 1.0.0").unwrap(), 1);
        assert_eq!(resolve(&packages, "dep 2.0.0").unwrap(), 2);
        assert_eq!(resolve(&packages, "solo").unwrap(), 3);
        assert_eq!(
            resolve(
                &packages,
                "solo 3.1.4 (registry+https://github.com/rust-lang/crates.io-index)"
            )
            .unwrap(),
            3
        );
        // Windows line endings read as the same packages.
        assert_eq!(parse(&SMALL.replace('\n', "\r\n")).unwrap(), packages);
    }

    #[test]
    fn ambiguous_missing_and_malformed_input_is_refused_by_line() {
        let packages = parse(SMALL).unwrap();
        assert!(
            resolve(&packages, "dep")
                .unwrap_err()
                .to_string()
                .contains("more than one")
        );
        assert!(
            resolve(&packages, "absent")
                .unwrap_err()
                .to_string()
                .contains("no package")
        );
        for (text, wanted) in [
            ("version = 9\n", "line 1"),
            ("[[package]]\nname = \"a\"\n", "without a name or a version"),
            (
                "[[package]]\nname = \"a\"\nversion = \"1\"\nreplace = \"x\"\n",
                "line 4",
            ),
            ("[[package]]\nname = a\n", "line 2"),
            (
                "[[package]]\nname = \"a\"\nversion = \"1\"\ndependencies = [\n \"b\",\n",
                "unterminated",
            ),
            ("[metadata]\n", "line 1"),
        ] {
            let error = parse(text).unwrap_err().to_string();
            assert!(error.contains(wanted), "{text:?}: {error}");
        }
    }
}

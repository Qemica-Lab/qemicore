//! Build script for libcint.
//!
//! TODO(phase-0): under `bundled`, compile the vendored sources; otherwise probe
//! for a system copy and emit the link directives. Must fail loudly rather than
//! silently producing a crate with no symbols.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
}

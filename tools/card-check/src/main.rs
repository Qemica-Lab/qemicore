//! The method-card gate as a command.
//!
//! Everything of substance is in the library beside this, because `manual-gen`
//! reads the same cards through the same schema. Two parsers for one document
//! format is the drift this whole tool exists to prevent, and it would be a
//! particularly embarrassing place to have it.

use std::path::PathBuf;
use std::process::ExitCode;

use card_check::{check, default_root};

fn main() -> ExitCode {
    let root = std::env::args()
        .nth(1)
        .map_or_else(default_root, PathBuf::from);
    match check(&root) {
        Ok(count) => {
            println!("card-check: {count} method modules, every card complete and consistent");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("card-check: {}: {err}", err.code());
            ExitCode::from(u8::try_from(err.exit_code()).unwrap_or(1))
        }
    }
}

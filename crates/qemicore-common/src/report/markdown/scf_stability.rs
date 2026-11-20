//! The opt-in orbital-Hessian evidence of an X2C or paired-ECP Hartree–Fock
//! reference, as one paragraph of the report.
//!
//! The route's standing text still says that stability is not validated or
//! calibrated, and that stays true next to this paragraph: what is printed
//! here is curvature at one determinant for the classes named, and the
//! wording says so instead of contradicting it.

use crate::schema::x2c::ScfStability;
use std::fmt::Write as _;

pub(super) fn render(out: &mut String, route: &str, block: &ScfStability) {
    let checked = block
        .checked
        .iter()
        .map(|c| match c.lowest_eigenvalue {
            Some(value) => format!("`{}` `{value:.4e}`", c.class),
            None => format!("`{}` (no rotation parameter)", c.class),
        })
        .collect::<Vec<_>>()
        .join(", ");
    let not_checked = if block.not_checked.is_empty() {
        "none".to_owned()
    } else {
        format!("`{}`", block.not_checked.join("`, `"))
    };
    let closed_shell = if block.family == "rhf" {
        " On an RHF reference `spin-flip` is the imaginary triplet alone; the non-collinear question is answered by `spin` and `spin-flip` together."
    } else {
        ""
    };
    let _ = writeln!(
        out,
        "Orbital-Hessian evidence (`{route}.stability`, `{}`, `{}` reference): status `{}`, which speaks for the examined classes only. Lowest eigenvalue per examined class (Eh per squared radian): {checked}. Not examined: {not_checked}. Threshold `{:.1e}`; Davidson tolerance `{:.1e}`, at most `{}` iterations, converged `{}`.{closed_shell} This is curvature evidence at the returned determinant inside this model, not a certificate: nothing was followed, and the ground state, other SCF roots and physical accuracy are not established.\n",
        block.convention,
        block.family,
        block.status,
        block.threshold,
        block.tolerance,
        block.max_iterations,
        block.converged
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::x2c::ScfStabilityClass;

    fn block(family: &str, status: &str) -> ScfStability {
        ScfStability {
            convention: "hf-orbital-hessian-davidson/1".into(),
            family: family.into(),
            status: status.into(),
            threshold: 1e-6,
            tolerance: 1e-5,
            max_iterations: 40,
            converged: true,
            checked: vec![
                ScfStabilityClass {
                    class: "real".into(),
                    lowest_eigenvalue: Some(0.25),
                },
                ScfStabilityClass {
                    class: "spin-flip".into(),
                    lowest_eigenvalue: None,
                },
            ],
            not_checked: vec!["spin".into(), "complex".into()],
        }
    }

    /// Every number and name of the block is on the line, an empty class is
    /// not printed as a number, and the line never reads as a certificate.
    #[test]
    fn the_paragraph_carries_the_block_and_disclaims_a_certificate() {
        let mut out = String::new();
        render(&mut out, "ecp", &block("uhf", "stable"));
        for needle in [
            "`ecp.stability`",
            "`hf-orbital-hessian-davidson/1`",
            "`uhf` reference",
            "status `stable`, which speaks for the examined classes only",
            "`real` `2.5000e-1`",
            "`spin-flip` (no rotation parameter)",
            "Not examined: `spin`, `complex`.",
            "Threshold `1.0e-6`; Davidson tolerance `1.0e-5`, at most `40` iterations, converged `true`.",
            "not a certificate",
        ] {
            assert!(out.contains(needle), "{needle}: {out}");
        }
        assert!(!out.contains("imaginary triplet"));
        assert!(out.ends_with("\n\n"));
    }

    /// A closed-shell block says what its `spin-flip` is, and a block with
    /// nothing left out says so.
    #[test]
    fn a_closed_shell_block_qualifies_spin_flip() {
        let mut full = block("rhf", "unstable");
        full.not_checked.clear();
        let mut out = String::new();
        render(&mut out, "x2c", &full);
        assert!(out.contains("`x2c.stability`"));
        assert!(out.contains("status `unstable`"));
        assert!(out.contains("Not examined: none."));
        assert!(out.contains("answered by `spin` and `spin-flip` together"));
    }
}

//! What a stability report says in words, and how loudly.
//!
//! The analysis ([`qemicore_scf::stability`]) reports the lowest eigenvalue of
//! each class of orbital Hessian. A negative one is not always a defect of the
//! solution the caller asked for, and a warning that fires where it carries no
//! information teaches the reader to ignore the one that does. Three cases are
//! told apart here.
//!
//! **A saddle point of the method requested** — a real instability of any
//! reference, the spin (triplet) instability of a restricted closed shell, a
//! complex one — is `SCF_UNSTABLE`, a warning, with the way through where one
//! exists.
//!
//! **Only the spin-flip class, on an open shell** (`SCF_SPIN_FLIP_LOWER`,
//! informational). The spin-flip rotations take α-occupied orbitals into the
//! β-virtual space, which leaves the determinants of the requested kind:
//!
//! - A restricted open-shell determinant is not stationary for the
//!   unrestricted energy, and rotating the spin axis carries that slope into
//!   the spin-flip block, so the class is negative for **every** ROHF state
//!   that differs from its UHF one (OH: −8.8e-3 with `E(ROHF) − E(UHF)` =
//!   1.1e-3 Eh; the nitrogen atom, where the two coincide: +6e-17). It is the
//!   restriction the method asks for.
//! - The same rotations lower the spin projection, so the class is negative
//!   whenever a determinant of lower `M_s` lies below — a triplet H₂ at its
//!   singlet's bond length, −1.2. That is the multiplicity the caller chose.
//!
//! Neither is a non-collinear solution of the state requested, and the old
//! wording ("a non-collinear (GHF) solution lies lower … the reported energy
//! is above the true Hartree-Fock minimum") claimed one.
//!
//! **The reference of a multireference job** (`SCF_REFERENCE_UNSTABLE`,
//! informational). CASSCF, NEVPT2, CASPT2 and selected CI optimise or
//! diagonalise beyond the determinant; its instability is a sign that the
//! active space matters, not a caveat on the energy reported.

use qemicore_common::error::{Severity, Warning};
use qemicore_scf::stability::Report;

/// The kind of job the report belongs to.
#[derive(Debug, Clone, Copy)]
pub(super) struct Context<'a> {
    /// `mol.mult > 1`.
    pub(super) open_shell: bool,
    /// The reference is restricted open-shell.
    pub(super) restricted_open: bool,
    /// The multireference method the determinant is the reference of.
    pub(super) multireference: Option<&'a str>,
}

/// The warning a report raises, if any.
pub(super) fn warning(report: &Report, threshold: f64, context: Context<'_>) -> Option<Warning> {
    if !report.is_unstable(threshold) {
        return (report.follows > 0).then(|| Warning {
            code: "SCF_FOLLOWED_INSTABILITY".into(),
            severity: Severity::Info,
            stage: "scf".into(),
            message: format!(
                "stability analysis found and descended past {} unstable solution(s); this \
                 energy is below the one a plain SCF would have reported",
                report.follows
            ),
        });
    }
    let (class, lowest) = report.worst();
    if let Some(method) = context.multireference {
        return Some(Warning {
            code: "SCF_REFERENCE_UNSTABLE".into(),
            severity: Severity::Info,
            stage: "scf".into(),
            message: format!(
                "the Hartree-Fock reference of this {method} job is a saddle point (lowest \
                 {class} Hessian eigenvalue {lowest:.4e}). The {method} energy does not rest on \
                 the reference's stability: the method goes beyond the determinant. A reference \
                 this unstable is a sign that the active space matters"
            ),
        });
    }
    // An open shell whose every other class is stable: the spin-flip
    // rotations leave the determinants of the kind requested.
    let others_stable = report
        .eigenvalues()
        .iter()
        .all(|(name, value)| *name == "spin-flip" || *value >= -threshold);
    if context.open_shell && class == "spin-flip" && others_stable {
        let reading = if context.restricted_open {
            "For a restricted open-shell reference the class is negative whenever its \
             unrestricted (UHF) energy is lower, which is the restriction the method asks for; \
             otherwise it means a determinant of lower spin projection lies below"
        } else {
            "It means a determinant of lower spin projection — a state of lower multiplicity — \
             or a non-collinear one lies below the state requested"
        };
        return Some(Warning {
            code: "SCF_SPIN_FLIP_LOWER".into(),
            severity: Severity::Info,
            stage: "scf".into(),
            message: format!(
                "the solution is a minimum among determinants of the kind requested; the \
                 spin-flip Hessian, whose rotations leave them, has the eigenvalue \
                 {lowest:.4e}. {reading}. The reported energy is the requested state's"
            ),
        });
    }
    // The remedy is chosen by class, because the classes differ in whether
    // anything can be done. Two of the four name a solution this engine
    // cannot reach, and saying so is more use than a suggestion that leads
    // nowhere.
    let remedy = match class {
        "spin" => {
            "spin symmetry wants to break, which a restricted method cannot follow: rerun as \
             UHF"
        }
        "complex" => {
            "complex orbitals lie lower; this engine carries real orbitals only, so the \
             reported energy is above the true Hartree-Fock minimum"
        }
        "spin-flip" => {
            "a non-collinear (GHF) solution, or a determinant of another spin projection, lies \
             lower; this engine carries collinear spins at the requested multiplicity only"
        }
        _ => "rerun with --stability follow to descend to the lower solution",
    };
    Some(Warning {
        code: "SCF_UNSTABLE".into(),
        severity: Severity::Warning,
        stage: "scf".into(),
        message: format!(
            "the converged solution is a saddle point, not a minimum: the lowest {class} \
             Hessian eigenvalue is {lowest:.4e} — {remedy}"
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_scf::stability::Search;

    fn report(internal: f64, spin: Option<f64>, complex: Option<f64>, flip: Option<f64>) -> Report {
        Report {
            internal,
            spin,
            complex,
            spin_flip: flip,
            converged: true,
            search: Search {
                starts: 1,
                supplied_starts: 0,
                roots: 1,
                roots_converged: 1,
                products: 1,
                restarts: 0,
                exhaustive: true,
            },
            follows: 0,
        }
    }

    const CLOSED: Context<'_> = Context {
        open_shell: false,
        restricted_open: false,
        multireference: None,
    };
    const ROHF: Context<'_> = Context {
        open_shell: true,
        restricted_open: true,
        multireference: None,
    };
    const UHF: Context<'_> = Context {
        open_shell: true,
        restricted_open: false,
        multireference: None,
    };

    #[test]
    fn a_stable_solution_says_nothing_and_a_followed_one_says_so() {
        let stable = report(0.3, Some(0.7), Some(1.7), Some(0.9));
        assert!(warning(&stable, 1e-6, CLOSED).is_none());
        let followed = Report {
            follows: 2,
            ..stable
        };
        let note = warning(&followed, 1e-6, CLOSED).expect("a note");
        assert_eq!(note.code, "SCF_FOLLOWED_INSTABILITY");
        assert_eq!(note.severity, Severity::Info);
    }

    #[test]
    fn the_useful_warning_is_unchanged() {
        // Stretched H2: the restricted closed shell wants to break spin.
        let found = warning(
            &report(0.4, Some(-0.80), Some(0.47), Some(0.24)),
            1e-6,
            CLOSED,
        )
        .expect("a warning");
        assert_eq!(found.code, "SCF_UNSTABLE");
        assert_eq!(found.severity, Severity::Warning);
        assert!(found.message.contains("rerun as UHF"), "{}", found.message);
        // A real instability of an open shell is one too, whatever spin-flip is.
        let real =
            warning(&report(-0.066, None, Some(0.1), Some(-0.007)), 1e-6, ROHF).expect("a warning");
        assert_eq!(real.code, "SCF_UNSTABLE");
        assert!(
            real.message.contains("--stability follow"),
            "{}",
            real.message
        );
    }

    #[test]
    fn spin_flip_alone_on_an_open_shell_is_a_note() {
        // OH, ROHF: −8.8e-3, every other class at zero or above.
        let oh = warning(
            &report(-4.4e-16, None, Some(-4.4e-16), Some(-8.8e-3)),
            1e-6,
            ROHF,
        )
        .expect("a note");
        assert_eq!(oh.code, "SCF_SPIN_FLIP_LOWER");
        assert_eq!(oh.severity, Severity::Info);
        assert!(
            oh.message.contains("unrestricted (UHF) energy is lower"),
            "{}",
            oh.message
        );
        assert!(!oh.message.contains("GHF"));
        // Triplet H2, UHF: the singlet lies below.
        let h2 = warning(
            &report(f64::INFINITY, None, Some(f64::INFINITY), Some(-1.213)),
            1e-6,
            UHF,
        )
        .expect("a note");
        assert_eq!(h2.code, "SCF_SPIN_FLIP_LOWER");
        assert!(h2.message.contains("lower multiplicity"), "{}", h2.message);
        // A closed shell with a negative spin-flip class is still a warning.
        let closed = warning(&report(0.1, Some(0.2), Some(0.3), Some(-0.1)), 1e-6, CLOSED)
            .expect("a warning");
        assert_eq!(closed.code, "SCF_UNSTABLE");
    }

    #[test]
    fn the_reference_of_a_multireference_job_is_a_note() {
        let c2 = warning(
            &report(0.1, Some(-0.476), Some(-0.256), Some(-0.128)),
            1e-6,
            Context {
                multireference: Some("CASSCF"),
                ..CLOSED
            },
        )
        .expect("a note");
        assert_eq!(c2.code, "SCF_REFERENCE_UNSTABLE");
        assert_eq!(c2.severity, Severity::Info);
        assert!(c2.message.contains("CASSCF"), "{}", c2.message);
        assert!(!c2.message.contains("rerun as UHF"));
    }
}

//! Parent-funded Molden conversion and returned-text ownership.
use super::{BasisSet, Molecule, OrbitalSet};
use qemicore_common::{QError, Result, ctx::Ctx};

/// Molden text with its output/conversion allowance still parent-funded.
///
/// Borrow with [`Self::as_str`] or explicitly transfer the text into caller-owned
/// storage with [`Self::into_text`]. This type is not `Clone`; duplicating a large
/// string must not silently share one reservation.
#[derive(Debug)]
pub struct OwnedMolden {
    text: String,
    // Fields drop in declaration order: text before its quota.
    _memory: Ctx,
}

impl OwnedMolden {
    /// Borrow the text while keeping its reservation live.
    pub fn as_str(&self) -> &str {
        &self.text
    }

    /// Transfer text to caller-owned storage and release its quota.
    /// The caller assumes responsibility for storage after this boundary.
    pub fn into_text(self) -> String {
        self.text
    }
}

/// Render through the existing writer with complete text/conversion ownership.
///
/// Input buffers remain borrowed and need their own caller admission. No SCF,
/// orbital selection or density reconstruction is performed. Cancellation is
/// checked during conversion validation and before/after formatting; the legacy
/// writer's byte formatting remains unchanged. Its ordinary API is not migrated.
///
/// # Errors
/// Propagates source quote/input errors, memory exhaustion and cancellation.
/// Nonfinite primitive or Cartesian coefficient conversions are numeric errors;
/// no partial text is returned on any failure.
pub fn write_owned(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sets: &[OrbitalSet<'_>],
) -> Result<OwnedMolden> {
    let bytes = super::text_workspace_bytes(ctx, mol, basis, sets)?;
    let work = ctx.reserve_memory(bytes)?;
    let stage = work.stage("exports/molden");
    stage.check_cancelled()?;
    let text = super::write_with(&stage, mol, basis, sets)?;
    stage.check_cancelled()?;
    drop(stage);
    Ok(OwnedMolden {
        text,
        _memory: work,
    })
}

pub(super) fn converted_values(ctx: &Ctx, basis: &BasisSet, sets: &[OrbitalSet<'_>]) -> Result<()> {
    ctx.check_cancelled()?;
    for shell in &basis.shells {
        for (index, (&a, &c)) in shell.exponents.iter().zip(&shell.coefficients).enumerate() {
            if index.is_multiple_of(256) {
                ctx.check_cancelled()?;
            }
            let normalization = super::primitive_norm(shell.l, a);
            finite(normalization)?;
            finite(c / normalization)?;
        }
    }
    // Validate the exact permutation/rescaling used by the writer. These arrays
    // are dropped before formatting rebuilds them, so their peaks do not add.
    let (permutation, scale) = super::ao_map(basis);
    for set in sets {
        for mo in 0..set.coefficients.cols() {
            for (row, (&source, &factor)) in permutation.iter().zip(&scale).enumerate() {
                if row.is_multiple_of(256) {
                    ctx.check_cancelled()?;
                }
                finite(set.coefficients.get(source, mo) * factor)?;
            }
        }
    }
    ctx.check_cancelled()
}

fn finite(value: f64) -> Result<()> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(QError::Numeric {
            operation: "molden export".into(),
            message: "nonfinite normalized primitive or rescaled orbital coefficient".into(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_basis::Shell;
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use qemicore_mol::{Atom, Point};
    use qemicore_tensor::dense::Matrix;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    fn fixture() -> (Molecule, BasisSet) {
        let p = Point::bohr(0., 0., 0.);
        (
            Molecule::new(vec![Atom::new("He", p).unwrap()], 0, 1).unwrap(),
            BasisSet {
                name: "Cartesian d and pure f".into(),
                shells: vec![
                    Shell::new(2, vec![0.7], &[1.], p, 0).unwrap(),
                    Shell::new_pure(3, vec![0.8], &[1.], p, 0).unwrap(),
                ],
            },
        )
    }

    #[test]
    fn one_and_two_spin_text_preserves_bytes_under_exact_short_and_held_owners() {
        let (mol, basis) = fixture();
        let n = basis.n_functions();
        let coefficients = Matrix::identity(n);
        let energies = vec![-0.5; n];
        let occupations = vec![1.; n];
        let alpha = OrbitalSet {
            spin: "Alpha",
            coefficients: &coefficients,
            energies: &energies,
            occupations: &occupations,
        };
        let beta = OrbitalSet {
            spin: "Beta",
            ..alpha
        };
        for sets in [&[alpha][..], &[alpha, beta][..]] {
            let expected = super::super::write(&mol, &basis, sets).unwrap();
            let quote =
                super::super::text_workspace_bytes(&Ctx::new(), &mol, &basis, sets).unwrap();
            let short = Ctx::new().with_memory_limit(quote - 1);
            assert_eq!(
                write_owned(&short, &mol, &basis, sets).unwrap_err().code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(short.memory().used(), 0);
            let root = Ctx::new().with_memory_limit(quote);
            let held = root.reserve_memory(1).unwrap();
            assert_eq!(
                write_owned(&root, &mol, &basis, sets).unwrap_err().code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(root.memory().used(), 1);
            drop(held);
            let owned = write_owned(&root, &mol, &basis, sets).unwrap();
            assert_eq!(owned.as_str(), expected);
            assert_eq!(root.memory().used(), quote);
            let text = owned.into_text();
            assert_eq!(root.memory().used(), 0);
            assert_eq!(text, expected);
        }
    }

    #[test]
    fn finite_inputs_that_overflow_format_conversions_leave_no_partial_output() {
        let (mol, mut basis) = fixture();
        let n = basis.n_functions();
        let mut coefficients = Matrix::identity(n);
        let values = vec![0.; n];
        let ctx = Ctx::new();
        let original = basis.shells[0].exponents[0];
        basis.shells[0].exponents[0] = f64::from_bits(1);
        assert_eq!(
            write_owned(
                &ctx,
                &mol,
                &basis,
                &[OrbitalSet {
                    spin: "Alpha",
                    coefficients: &coefficients,
                    energies: &values,
                    occupations: &values,
                }]
            )
            .unwrap_err()
            .code(),
            "NUMERIC"
        );
        assert_eq!(ctx.memory().used(), 0);
        basis.shells[0].exponents[0] = original;
        let (permutation, scale) = super::super::ao_map(&basis);
        let row = scale.iter().position(|&s| s > 1.).unwrap();
        coefficients.set(permutation[row], 0, f64::MAX);
        assert_eq!(
            write_owned(
                &ctx,
                &mol,
                &basis,
                &[OrbitalSet {
                    spin: "Alpha",
                    coefficients: &coefficients,
                    energies: &values,
                    occupations: &values,
                }]
            )
            .unwrap_err()
            .code(),
            "NUMERIC"
        );
        assert_eq!(ctx.memory().used(), 0);
    }

    struct CancelAtEntry {
        root: Ctx,
        bytes: u64,
        seen: AtomicBool,
    }
    impl ProgressSink for CancelAtEntry {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("exports/molden") && matches!(p.detail, Detail::Enter) {
                assert_eq!(self.root.memory().used(), self.bytes);
                self.seen.store(true, Ordering::SeqCst);
                self.root.cancel_token().cancel();
            }
        }
    }

    #[test]
    fn live_cancellation_releases_work_but_not_already_returned_text() {
        let (mol, basis) = fixture();
        let n = basis.n_functions();
        let coefficients = Matrix::identity(n);
        let values = vec![0.; n];
        let sets = [OrbitalSet {
            spin: "Alpha",
            coefficients: &coefficients,
            energies: &values,
            occupations: &values,
        }];
        let bytes = super::super::text_workspace_bytes(&Ctx::new(), &mol, &basis, &sets).unwrap();
        let root = Ctx::new().with_memory_limit(bytes);
        let sink = Arc::new(CancelAtEntry {
            root: root.clone(),
            bytes,
            seen: AtomicBool::new(false),
        });
        let work = root.clone().with_progress(sink.clone());
        assert_eq!(
            write_owned(&work, &mol, &basis, &sets).unwrap_err().code(),
            "CANCELLED"
        );
        assert!(sink.seen.load(Ordering::SeqCst));
        assert_eq!(root.memory().used(), 0);
        let root = Ctx::new().with_memory_limit(bytes);
        let owned = write_owned(&root, &mol, &basis, &sets).unwrap();
        root.cancel_token().cancel();
        assert_eq!(root.memory().used(), bytes);
        assert!(!owned.as_str().is_empty());
        drop(owned);
        assert_eq!(root.memory().used(), 0);
    }
}

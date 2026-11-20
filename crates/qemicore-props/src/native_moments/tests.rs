use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn fixture() -> (Molecule, BasisSet, Matrix<f64>) {
    let mol = qemicore_mol::io::xyz::parse("1\nHe\nHe 0.1 -0.2 0.3\n", 0, 1).unwrap();
    let basis = BasisSet::build("6-31G*", &mol).unwrap();
    let density = Matrix::identity(basis.n_functions());
    (mol, basis, density)
}

fn values(
    rank: u8,
    native: bool,
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    p: &Matrix<f64>,
) -> Result<Vec<f64>> {
    Ok(match rank {
        1 => {
            let v = if native {
                dipole(ctx, mol, basis, p)?
            } else {
                crate::dipole(ctx, &MdEngine, mol, basis, p)?
            };
            v.au.into_iter().chain(v.origin).collect()
        }
        2 => {
            let v = if native {
                quadrupole(ctx, mol, basis, p)?
            } else {
                crate::quadrupole(ctx, &MdEngine, mol, basis, p)?
            };
            v.traceless_au
                .into_iter()
                .flatten()
                .chain(v.origin)
                .collect()
        }
        3 => {
            let v = if native {
                octupole(ctx, mol, basis, p)?
            } else {
                crate::octupole(ctx, &MdEngine, mol, basis, p)?
            };
            v.traceless_au
                .into_iter()
                .flatten()
                .flatten()
                .chain(v.origin)
                .collect()
        }
        4 => {
            let v = if native {
                hexadecapole(ctx, mol, basis, p)?
            } else {
                crate::hexadecapole(ctx, &MdEngine, mol, basis, p)?
            };
            v.traceless_au
                .into_iter()
                .flatten()
                .flatten()
                .flatten()
                .chain(v.origin)
                .collect()
        }
        _ => unreachable!(),
    })
}

#[test]
fn exact_short_held_admission_and_all_legacy_bits() {
    let (mol, basis, p) = fixture();
    let bytes = workspace_bytes(&Ctx::new(), &mol, &basis).unwrap();
    for rank in 1..=4 {
        let expected = values(rank, false, &Ctx::new(), &mol, &basis, &p).unwrap();
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            values(rank, true, &short, &mol, &basis, &p)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        let exact = Ctx::new().with_memory_limit(bytes);
        let held = exact.reserve_memory(1).unwrap();
        assert_eq!(
            values(rank, true, &exact, &mol, &basis, &p)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(exact.memory().used(), 1);
        drop(held);
        let actual = values(rank, true, &exact, &mol, &basis, &p).unwrap();
        assert_eq!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(exact.memory().used(), 0);
    }
}

struct Watch {
    root: Ctx,
    bytes: u64,
    cancel_leave: Option<bool>,
    seen: AtomicUsize,
}
impl ProgressSink for Watch {
    fn emit(&self, p: &Progress) {
        if !p.stage.contains("native-moments/") {
            return;
        }
        let leave = match p.detail {
            Detail::Enter => false,
            Detail::Leave { .. } => true,
            _ => return,
        };
        assert_eq!(self.root.memory().used(), self.bytes);
        self.seen.fetch_add(1, Ordering::SeqCst);
        if self.cancel_leave == Some(leave) {
            self.root.cancel_token().cancel();
        }
    }
}

#[test]
fn admission_spans_every_stage_and_cancellation_at_entry_or_return_refunds() {
    let (mol, basis, p) = fixture();
    let bytes = workspace_bytes(&Ctx::new(), &mol, &basis).unwrap();
    for rank in 1..=4 {
        for cancel_leave in [None, Some(false), Some(true)] {
            let root = Ctx::new().with_memory_limit(bytes);
            let watch = Arc::new(Watch {
                root: root.clone(),
                bytes,
                cancel_leave,
                seen: AtomicUsize::new(0),
            });
            let result = values(
                rank,
                true,
                &root.clone().with_progress(watch.clone()),
                &mol,
                &basis,
                &p,
            );
            if cancel_leave.is_some() {
                assert_eq!(result.unwrap_err().code(), "CANCELLED");
            } else {
                result.unwrap();
            }
            assert!(watch.seen.load(Ordering::SeqCst) >= 2);
            assert_eq!(root.memory().used(), 0);
        }
    }
}

#[test]
fn copies_are_priced_and_bad_input_or_arithmetic_refunds_the_native_allowance() {
    let (mol, mut basis, p) = fixture();
    let ctx = Ctx::new();
    let bytes = workspace_bytes(&ctx, &mol, &basis).unwrap();
    basis.shells[0].exponents.push(0.2);
    basis.shells[0].coefficients.push(0.1);
    assert_eq!(workspace_bytes(&ctx, &mol, &basis).unwrap(), bytes + 16);
    for rank in 1..=4 {
        assert!(values(rank, true, &ctx, &mol, &basis, &Matrix::zeros(0, 0)).is_err());
        let mut large = mol.clone();
        large.atoms[0].position.x = f64::MAX;
        assert!(values(rank, true, &ctx, &large, &basis, &p).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    assert!(add(u64::MAX, 1).is_err());
    basis.shells[0].l = u32::MAX;
    assert_eq!(
        workspace_bytes(&ctx, &mol, &basis).unwrap_err().code(),
        "INVALID_INPUT"
    );
    ctx.cancel_token().cancel();
    assert_eq!(
        workspace_bytes(&ctx, &mol, &basis).unwrap_err().code(),
        "CANCELLED"
    );
}

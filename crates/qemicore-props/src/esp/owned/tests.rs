use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

const SCHEMES: [Scheme; 3] = [Scheme::Chelpg, Scheme::MerzKollman, Scheme::Resp];

fn fixture() -> (Molecule, BasisSet, Matrix<f64>) {
    let mol = qemicore_mol::io::xyz::parse("2\nHeH+\nHe 0 0 0\nH 0 0 0.77\n", 1, 1).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (mol, basis, Matrix::identity(2))
}

fn bits(fit: &Esp) -> Vec<u64> {
    fit.charges
        .iter()
        .copied()
        .chain([fit.rms, fit.relative_rms, fit.conditioning])
        .chain(fit.dipole_au)
        .map(f64::to_bits)
        .collect()
}

#[test]
fn exact_short_held_and_ancestor_lifetimes_preserve_all_legacy_fit_bits() {
    let (mol, basis, density) = fixture();
    for scheme in SCHEMES {
        let bytes = crate::esp::workspace_bytes(&mol, scheme).unwrap();
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            fit(&short, &mol, &basis, &density, scheme)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        let root = Ctx::new().with_memory_limit(bytes);
        let held = root.reserve_memory(1).unwrap();
        assert_eq!(
            fit(&root, &mol, &basis, &density, scheme)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(root.memory().used(), 1);
        drop(held);
        let parent = root.reserve_memory(bytes).unwrap();
        let actual = fit(&parent, &mol, &basis, &density, scheme).unwrap();
        drop(parent);
        assert_eq!(root.memory().used(), bytes);
        let expected = crate::esp::esp(&Ctx::new(), &mol, &basis, &density, scheme).unwrap();
        assert_eq!(actual.value().scheme, expected.scheme);
        assert_eq!(actual.value().points, expected.points);
        assert_eq!(bits(actual.value()), bits(&expected));
        assert_eq!(bits(&actual.into_value()), bits(&expected));
        assert_eq!(root.memory().used(), 0);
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
        if !p.stage.contains("/esp-owned/") {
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
fn stage_entry_and_return_cancellation_release_all_fit_storage() {
    let (mol, basis, density) = fixture();
    for scheme in SCHEMES {
        let bytes = crate::esp::workspace_bytes(&mol, scheme).unwrap();
        for cancel_leave in [None, Some(false), Some(true)] {
            let root = Ctx::new().with_memory_limit(bytes);
            let watch = Arc::new(Watch {
                root: root.clone(),
                bytes,
                cancel_leave,
                seen: AtomicUsize::new(0),
            });
            let result = fit(
                &root.clone().with_progress(watch.clone()),
                &mol,
                &basis,
                &density,
                scheme,
            );
            if cancel_leave.is_some() {
                assert_eq!(result.unwrap_err().code(), "CANCELLED");
            } else {
                assert_eq!(root.memory().used(), bytes);
                drop(result.unwrap());
            }
            assert!(watch.seen.load(Ordering::SeqCst) >= 2);
            assert_eq!(root.memory().used(), 0);
        }
    }
}

#[test]
fn invalid_and_singular_fits_refund_without_exposing_a_partial_result() {
    let (mut mol, mut basis, density) = fixture();
    let root = Ctx::new();
    for scheme in SCHEMES {
        assert!(fit(&root, &mol, &basis, &Matrix::zeros(0, 0), scheme).is_err());
        assert_eq!(root.memory().used(), 0);
    }
    mol.atoms[1].position = mol.atoms[0].position;
    basis.shells[1].center = basis.shells[0].center;
    assert_eq!(
        fit(&root, &mol, &basis, &density, Scheme::Chelpg)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(root.memory().used(), 0);
    basis.shells[0].l = u32::MAX;
    assert_eq!(
        fit(&root, &mol, &basis, &density, Scheme::Chelpg)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(root.memory().used(), 0);
}

#[test]
fn fixed_native_headroom_bounds_all_supported_angular_pairs_and_shell_counts() {
    use qemicore_basis::Shell;
    use qemicore_mol::Point;
    let shell = |l| Shell::new_pure(l, vec![1.0], &[1.0], Point::bohr(0.0, 0.0, 0.0), 0).unwrap();
    // Relax the 4096-AO bound to 4096 shells, then include every angular pair.
    // This also bounds Cartesian shells: the native quote prices Cartesian
    // chunks and both transforms for every shell pair, regardless of purity.
    let mut basis = BasisSet {
        name: "inventory".into(),
        shells: vec![shell(0); 4096],
    };
    let points = 1 << 20;
    for l in 0..=6 {
        for m in 0..=6 {
            basis.shells[4094] = shell(l);
            basis.shells[4095] = shell(m);
            let quote = qemicore_ints::esp::workspace_bytes(&Ctx::new(), &basis, points).unwrap();
            // Electronic output is already in the per-point surface budget.
            assert!(quote - 8 * points as u64 <= 16 << 20, "l={l}, m={m}");
        }
    }
}

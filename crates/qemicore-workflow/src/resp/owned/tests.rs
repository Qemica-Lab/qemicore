use super::*;
use qemicore_basis::BasisSet;
use qemicore_common::{
    ctx::{Detail, Progress, ProgressSink},
    schema::result::RespConformerScf,
};
use qemicore_tensor::dense::Matrix;
use serde_json::json;
use std::sync::Arc;

fn fixture(kind: usize) -> (Molecule, BasisSet, TaskSpec) {
    let mol = qemicore_mol::io::xyz::parse("H 0 0 0\nH 0 0 0.74", 0, 1).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let mut task = json!({"charges":"resp-two-stage","resp":{"stage_two_free":[0,1]}});
    if kind == 1 || kind == 3 {
        task.as_object_mut().unwrap().remove("resp");
        task["resp_topology"] = json!({"bonds":[[0,1,1]]});
    }
    if kind >= 2 {
        task["resp_ensemble"] =
            json!({"conformers":[{"geom":"H 0 0 0\nH 0 0 0.8"}],"weights":[1.0,3.0]});
    }
    if kind == 4 {
        task.as_object_mut().unwrap().remove("resp");
        task["resp_ensemble"]["variables"] = json!({"stage_one_equivalences":[],"stage_two_equivalences":[],"stage_two_free":[
            {"conformer":0,"atom":0},{"conformer":0,"atom":1},
            {"conformer":1,"atom":0},{"conformer":1,"atom":1}]});
    }
    (mol, basis, serde_json::from_value(task).unwrap())
}

fn plain(ctx: &Ctx, mol: &Molecule, basis: &BasisSet, task: &TaskSpec) -> RespResult {
    let density = Matrix::identity(basis.n_functions());
    if task.resp_ensemble.is_some() {
        super::super::ensemble::analyze(ctx, mol, basis, &density, task, |geometry| {
            Ok(super::super::ensemble::Reference {
                basis: BasisSet::build("STO-3G", geometry)?,
                density: Matrix::identity(basis.n_functions()),
                scf: RespConformerScf {
                    energy_hartree: -1.,
                    iterations: 1,
                    residual: 0.,
                    stability: "unchecked".into(),
                },
            })
        })
    } else {
        super::super::requested(ctx, mol, basis, &density, task).unwrap()
    }
}

#[test]
fn all_five_manual_topological_shared_and_mapped_paths_keep_native_bits_and_only_output() {
    for kind in 0..5 {
        let (mol, basis, task) = fixture(kind);
        let ctx = Ctx::new();
        let legacy = plain(&ctx, &mol, &basis, &task);
        assert!(
            !matches!(legacy, RespResult::Unavailable { .. }),
            "{legacy:?}"
        );
        let (value, memory) = analyze(&ctx, &mol, basis.n_functions(), &task, |work| {
            plain(work, &mol, &basis, &task)
        })
        .unwrap();
        assert_eq!(
            serde_json::to_vec(&legacy).unwrap(),
            serde_json::to_vec(&value).unwrap()
        );
        assert_eq!(ctx.memory().used(), OUTPUT_BYTES);
        assert!(memory.is_some());
        drop(value);
        drop(memory);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn exact_short_occupied_and_ancestor_admission_cover_every_resp_variant() {
    for kind in 0..5 {
        let (mol, basis, task) = fixture(kind);
        let peak =
            workspace_bytes(&Ctx::new(), &mol, basis.n_functions(), &task).unwrap() + OUTPUT_BYTES;
        for held in [0, 1 << 20] {
            let short = Ctx::new().with_memory_limit(peak + held - 1);
            let prior = (held > 0).then(|| short.reserve_memory(held).unwrap());
            let error = analyze(&short, &mol, basis.n_functions(), &task, |_| {
                panic!("producer before admission")
            })
            .unwrap_err();
            assert_eq!(error.code(), "MEM_EXCEEDED");
            assert_eq!(short.memory().used(), held);
            drop(prior);
            let ctx = Ctx::new().with_memory_limit(peak + held);
            let prior = (held > 0).then(|| ctx.reserve_memory(held).unwrap());
            let (value, memory) = analyze(&ctx, &mol, basis.n_functions(), &task, |work| {
                plain(work, &mol, &basis, &task)
            })
            .unwrap();
            assert!(memory.is_some(), "{value:?}");
            assert_eq!(ctx.memory().used(), held + OUTPUT_BYTES);
            assert_eq!(
                analyze(&ctx, &mol, basis.n_functions(), &task, |_| panic!(
                    "held output"
                ))
                .unwrap_err()
                .code(),
                "MEM_EXCEEDED"
            );
            drop(value);
            drop(memory);
            drop(prior);
            assert_eq!(ctx.memory().used(), 0);
        }
        let root = Ctx::new().with_memory_limit(peak);
        let child = root.reserve_memory(peak).unwrap();
        let (value, memory) = analyze(&child, &mol, basis.n_functions(), &task, |work| {
            plain(work, &mol, &basis, &task)
        })
        .unwrap();
        drop(child);
        assert_eq!(root.memory().used(), peak);
        drop(value);
        drop(memory);
        assert_eq!(root.memory().used(), 0);
    }
}

struct Cancel {
    root: Ctx,
    leave: bool,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("properties/resp-owned")
            && matches!(
                (&p.detail, self.leave),
                (Detail::Enter, false) | (Detail::Leave { .. }, true)
            )
        {
            assert!(self.root.memory().used() >= OUTPUT_BYTES);
            self.root.cancel_token().cancel();
        }
    }
}

#[test]
fn each_resp_owner_stage_entry_and_exit_cancels_and_refunds() {
    for kind in 0..5 {
        let (mol, basis, task) = fixture(kind);
        for leave in [false, true] {
            let root = Ctx::new();
            let ctx = root.clone().with_progress(Arc::new(Cancel {
                root: root.clone(),
                leave,
            }));
            assert_eq!(
                analyze(&ctx, &mol, basis.n_functions(), &task, |work| plain(
                    work, &mol, &basis, &task
                ))
                .unwrap_err()
                .code(),
                "CANCELLED"
            );
            assert_eq!(root.memory().used(), 0);
        }
    }
}

#[test]
fn scientific_unavailability_is_distinct_from_resource_failure_and_invalid_quotes_refund() {
    let (mol, basis, task) = fixture(0);
    let ctx = Ctx::new();
    for resource in [false, true] {
        let result = analyze(&ctx, &mol, basis.n_functions(), &task, |_| {
            RespResult::Unavailable {
                error: if resource {
                    QError::Cancelled {
                        stage: "test".into(),
                    }
                } else {
                    super::super::invalid("scientific refusal")
                },
            }
        });
        if resource {
            assert_eq!(result.unwrap_err().code(), "CANCELLED");
        } else {
            let (value, memory) = result.unwrap();
            assert!(matches!(value, RespResult::Unavailable { .. }));
            assert!(memory.is_none());
        }
        assert_eq!(ctx.memory().used(), 0);
    }
    for functions in [0, usize::MAX] {
        assert!(workspace_bytes(&ctx, &mol, functions, &task).is_err());
        let (value, memory) =
            analyze(&ctx, &mol, functions, &task, |_| panic!("invalid quote")).unwrap();
        assert!(matches!(value, RespResult::Unavailable { .. }));
        assert!(memory.is_none());
        assert_eq!(ctx.memory().used(), 0);
    }
    let (_, _, mut task) = fixture(2);
    task.resp_ensemble.as_mut().unwrap().weights.pop();
    assert!(workspace_bytes(&ctx, &mol, basis.n_functions(), &task).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

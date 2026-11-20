use super::*;
use crate::execute::{Evaluator, Flavour, population_analysis};
use qemicore_common::schema::job::JobSpec;
use qemicore_tensor::dense::Matrix;

mod bader;
mod becke;
mod ionic;
mod irreps;
mod localization;
mod resp;
mod stockholder;

#[test]
fn esp_admission_is_complete_and_return_cancellation_is_not_an_absent_diagnostic() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::Arc;
    struct Watch {
        root: Ctx,
        peak: u64,
    }
    impl ProgressSink for Watch {
        fn emit(&self, p: &Progress) {
            if p.stage.contains("/esp-owned/") {
                assert_eq!(self.root.memory().used(), self.peak);
                if matches!(p.detail, Detail::Leave { .. }) {
                    self.root.cancel_token().cancel();
                }
            }
        }
    }
    let (mut resolved, mol, basis) = fixture();
    for scheme in [
        qemicore_props::esp::Scheme::Chelpg,
        qemicore_props::esp::Scheme::MerzKollman,
        qemicore_props::esp::Scheme::Resp,
    ] {
        resolved.charges = Some(crate::settings::ChargeScheme::Esp(scheme));
        let output = output_bytes(mol.len()).unwrap();
        let (stage, peak) = later_stage(
            &mol,
            &basis,
            qemicore_props::esp::workspace_bytes(&mol, scheme).unwrap(),
        );
        // The fit dominates this atom's run, and the plan prices exactly it.
        assert_eq!(stage, peak);
        assert_eq!(
            workspace_bytes(&Ctx::new(), &mol, &basis, None, false, Some(scheme), false).unwrap(),
            peak + output
        );
        let p = Matrix::identity(1);
        let short = Ctx::new().with_memory_limit(peak - 1);
        assert_eq!(
            analyze(&short, &resolved, &mol, &basis, &p)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        let root = Ctx::new().with_memory_limit(peak);
        let (props, owner) = analyze(&root, &resolved, &mol, &basis, &p).unwrap();
        assert!(props.esp.is_some());
        assert_eq!(root.memory().used(), output);
        assert_eq!(
            analyze(&root, &resolved, &mol, &basis, &p)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(root.memory().used(), output);
        drop(props);
        drop(owner);
        assert_eq!(root.memory().used(), 0);
        let live = root.clone().with_progress(Arc::new(Watch {
            root: root.clone(),
            peak,
        }));
        assert_eq!(
            analyze(&live, &resolved, &mol, &basis, &p)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(root.memory().used(), 0);
    }
}

#[test]
fn unsupported_esp_sampling_remains_an_optional_scientific_diagnostic_in_planning() {
    let (_, mut mol, basis) = fixture();
    mol.atoms[0].position.x = 1e30;
    assert!(
        qemicore_props::esp::workspace_bytes(&mol, qemicore_props::esp::Scheme::Chelpg).is_err()
    );
    let ctx = Ctx::new();
    assert_eq!(
        workspace_bytes(&ctx, &mol, &basis, None, false, None, false).unwrap(),
        workspace_bytes(
            &ctx,
            &mol,
            &basis,
            None,
            false,
            Some(qemicore_props::esp::Scheme::Chelpg),
            false
        )
        .unwrap()
    );
}

#[test]
fn native_moments_keep_full_admission_and_optional_rank_four_cancellation_propagates() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Watch {
        root: Ctx,
        peak: u64,
        cancel: bool,
        seen: AtomicUsize,
    }
    impl ProgressSink for Watch {
        fn emit(&self, p: &Progress) {
            if !p.stage.contains("native-moments/") {
                return;
            }
            assert_eq!(self.root.memory().used(), self.peak);
            if matches!(p.detail, Detail::Enter) {
                self.seen.fetch_add(1, Ordering::SeqCst);
            }
            if self.cancel
                && p.stage.ends_with("/hexadecapole")
                && matches!(p.detail, Detail::Leave { .. })
            {
                self.root.cancel_token().cancel();
            }
        }
    }
    let (resolved, mol, basis) = fixture();
    let output = output_bytes(mol.len()).unwrap();
    let (peak, limit) = later_stage(
        &mol,
        &basis,
        qemicore_props::native_moments::workspace_bytes(&Ctx::new(), &mol, &basis).unwrap(),
    );
    // The moments, not the Lowdin contraction, set this atom's peak.
    assert_eq!(peak, limit);
    for cancel in [false, true] {
        let root = Ctx::new().with_memory_limit(limit);
        let watch = Arc::new(Watch {
            root: root.clone(),
            peak,
            cancel,
            seen: AtomicUsize::new(0),
        });
        let result = analyze(
            &root.clone().with_progress(watch.clone()),
            &resolved,
            &mol,
            &basis,
            &Matrix::identity(basis.n_functions()),
        );
        assert_eq!(watch.seen.load(Ordering::SeqCst), 4);
        if cancel {
            assert_eq!(result.unwrap_err().code(), "CANCELLED");
        } else {
            let (properties, owner) = result.unwrap();
            assert!(properties.hexadecapole.is_some());
            assert_eq!(root.memory().used(), output);
            drop(properties);
            drop(owner);
        }
        assert_eq!(root.memory().used(), 0);
    }
}

#[test]
fn the_overlap_workspace_is_returned_before_the_moments_and_the_quote_is_the_larger_stage() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{Arc, Mutex};
    struct Watch {
        root: Ctx,
        seen: Mutex<Vec<(String, u64)>>,
    }
    impl ProgressSink for Watch {
        fn emit(&self, p: &Progress) {
            if matches!(p.detail, Detail::Enter) {
                self.seen
                    .lock()
                    .unwrap()
                    .push((p.stage.clone(), self.root.memory().used()));
            }
        }
    }
    let spec = JobSpec::from_json(
        r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"6-31G"}}"#,
    )
    .unwrap();
    let resolved = crate::settings::resolve(&spec).unwrap();
    let mol = crate::settings::molecule_of(&resolved.spec).unwrap();
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    let n = basis.n_functions();
    let ctx = Ctx::new();
    let output = output_bytes(mol.len()).unwrap();
    let overlap = MdEngine::core_one_electron_workspace_bytes(&ctx, &basis, 0).unwrap();
    let moments = qemicore_props::native_moments::workspace_bytes(&ctx, &mol, &basis).unwrap();
    let matrix = 8 * (n * n) as u64;
    assert_eq!(overlap_matrix_bytes(n).unwrap(), matrix);
    assert!(overlap_matrix_bytes(usize::MAX).is_err());
    let scheme = |scheme| owned::workspace_bytes(scheme, &basis, &mol).unwrap();
    let contracted = overlap + scheme(Scheme::Lowdin);
    let later = matrix + moments;
    let peak = output + contracted.max(later);
    // The planner prices the stage at that peak, and a second output set for
    // the result a replaced accuracy-contract rung still holds.
    let quote = workspace_bytes(&ctx, &mol, &basis, None, false, None, false).unwrap();
    assert_eq!(quote, peak + output);
    // Strictly below the two parts' requests added together, which is what
    // the planner priced while the workspace was held across the moments.
    assert!(overlap > matrix && moments > scheme(Scheme::Lowdin));
    assert!(quote < overlap + moments + 2 * output);

    let density = Matrix::identity(n);
    let root = Ctx::new().with_memory_limit(peak);
    let watch = Arc::new(Watch {
        root: root.clone(),
        seen: Mutex::new(Vec::new()),
    });
    let (properties, owner) = analyze(
        &root.clone().with_progress(watch.clone()),
        &resolved,
        &mol,
        &basis,
        &density,
    )
    .unwrap();
    assert_eq!(root.memory().used(), output);
    let seen = watch.seen.lock().unwrap();
    let used = |suffix: &str| -> Vec<u64> {
        seen.iter()
            .filter(|(stage, _)| stage.ends_with(suffix))
            .map(|&(_, bytes)| bytes)
            .collect()
    };
    assert_eq!(
        used("population/mulliken"),
        [output + overlap + scheme(Scheme::Mulliken)]
    );
    assert_eq!(used("population/lowdin"), [output + contracted]);
    for rank in ["dipole", "quadrupole", "octupole", "hexadecapole"] {
        assert_eq!(
            used(&format!("native-moments/{rank}")),
            [output + later],
            "{rank}"
        );
    }
    drop(seen);
    drop(properties);
    drop(owner);
    assert_eq!(root.memory().used(), 0);
    // One byte under the larger stage refuses, whichever stage that is.
    let short = Ctx::new().with_memory_limit(peak - 1);
    assert_eq!(
        analyze(&short, &resolved, &mol, &basis, &density)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
}

#[test]
fn a_larger_option_is_priced_by_its_excess_over_the_ordinary_scratch() {
    let spec = JobSpec::from_json(
        r#"{"mol":{"geom":"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"},
            "method":{"method":"RHF","basis":"STO-3G"},"engine":{"stability":{"mode":"off"}}}"#,
    )
    .unwrap();
    let mut resolved = crate::settings::resolve(&spec).unwrap();
    let mol = crate::settings::molecule_of(&resolved.spec).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let n = basis.n_functions();
    let ctx = Ctx::new();
    let atomic = output_bytes(mol.len()).unwrap();
    let overlap = MdEngine::core_one_electron_workspace_bytes(&ctx, &basis, 0).unwrap();
    let lowdin = owned::workspace_bytes(Scheme::Lowdin, &basis, &mol).unwrap();
    let moments = qemicore_props::native_moments::workspace_bytes(&ctx, &mol, &basis).unwrap();
    let matrix = overlap_matrix_bytes(n).unwrap();
    // On this molecule the contractions, not the moments, set the ordinary
    // peak, and by this much. The ordinary quote is that peak.
    let lead = overlap + lowdin - (matrix + moments);
    assert_eq!(lead, 938);
    let ordinary = workspace_bytes(&ctx, &mol, &basis, None, false, None, false).unwrap();
    assert_eq!(ordinary, overlap + lowdin + 2 * atomic);

    let density = qemicore_scf::rhf::run(&ctx, &mol, &basis, &MdEngine, resolved.scf)
        .unwrap()
        .density;
    for bonds in [true, false] {
        resolved.spec.task.bond_orders = bonds;
        resolved.spec.task.multipoles =
            (!bonds).then(|| qemicore_common::schema::job::MultipoleSpec {
                ranks: vec![12],
                origin_bohr: None,
            });
        let request = resolved.spec.task.multipoles.as_ref();
        let (option, retained) = match request {
            Some(request) => (
                crate::multipoles::workspace_bytes(&ctx, &mol, &basis, request).unwrap(),
                crate::multipoles::OUTPUT_BYTES,
            ),
            None => (
                crate::bond_orders::workspace_bytes(n, mol.len()).unwrap(),
                crate::bond_orders::output_bytes(mol.len()).unwrap(),
            ),
        };
        assert!(option > moments, "bonds={bonds}");
        let output = atomic + retained;
        // The option replaces the moments' scratch and the quote grows by the
        // difference, with its own two retained documents.
        let quote = workspace_bytes(&ctx, &mol, &basis, request, bonds, None, false).unwrap();
        assert_eq!(
            quote,
            ordinary + (option - moments) + 2 * retained,
            "bonds={bonds}"
        );
        // The option itself runs beside the retained matrix alone, so the quote
        // lies above its stage by the lead and the second output set, and the
        // run fits a ceiling equal to that stage.
        let stage = output + matrix + option;
        assert!(stage >= atomic + overlap + lowdin, "bonds={bonds}");
        assert_eq!(quote, stage + lead + output, "bonds={bonds}");
        let root = Ctx::new().with_memory_limit(stage);
        let (properties, owner) = analyze(&root, &resolved, &mol, &basis, &density).unwrap();
        assert_eq!(
            properties.multipoles.is_some(),
            request.is_some(),
            "bonds={bonds}"
        );
        assert_eq!(
            matches!(
                properties.bond_orders,
                Some(qemicore_common::schema::bond_order::BondOrderResult::Computed { .. })
            ),
            bonds
        );
        assert_eq!(root.memory().used(), output, "bonds={bonds}");
        drop(properties);
        drop(owner);
        assert_eq!(root.memory().used(), 0, "bonds={bonds}");
    }
}

/// A later stage reserving `native` coexists with the retained overlap matrix,
/// not with the integral workspace that produced it. Returns the bytes in use
/// at that stage and the run's peak, which the earlier Lowdin contraction sets
/// instead when it is the larger of the two.
fn later_stage(mol: &Molecule, basis: &BasisSet, native: u64) -> (u64, u64) {
    let output = output_bytes(mol.len()).unwrap();
    let functions = basis.n_functions() as u64;
    let stage = output + 8 * functions * functions + native;
    let contracted = output
        + MdEngine::core_one_electron_workspace_bytes(&Ctx::new(), basis, 0).unwrap()
        + owned::workspace_bytes(Scheme::Lowdin, basis, mol).unwrap();
    (stage, stage.max(contracted))
}

fn fixture() -> (crate::settings::Resolved, Molecule, BasisSet) {
    let spec = JobSpec::from_json(
        r#"{"mol":{"geom":"He 0 0 0"},"method":{"method":"RHF","basis":"STO-3G"}}"#,
    )
    .unwrap();
    let resolved = crate::settings::resolve(&spec).unwrap();
    let mol = qemicore_mol::io::xyz::parse("1\nHe\nHe 0 0 0\n", 0, 1).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (resolved, mol, basis)
}

fn analyze(
    ctx: &Ctx,
    resolved: &crate::settings::Resolved,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
) -> Result<(Properties, OutputMemory)> {
    population_analysis(
        ctx,
        MdEngine,
        mol,
        basis,
        density,
        None,
        resolved.charges,
        resolved.charge_grid.unwrap_or_default(),
        Evaluator {
            spec: &resolved.spec,
            settings: resolved.scf,
            grid: resolved.grid,
            flavour: Flavour::Rhf,
            step: None,
            engine: MdEngine,
        },
    )
}

#[test]
fn complete_ordinary_population_admission_exact_short_and_held() {
    let (resolved, mol, basis) = fixture();
    let output = output_bytes(mol.len()).unwrap();
    let (stage, peak) = later_stage(
        &mol,
        &basis,
        qemicore_props::native_moments::workspace_bytes(&Ctx::new(), &mol, &basis).unwrap(),
    );
    assert_eq!(stage, peak);
    let density = Matrix::identity(1);
    let short = Ctx::new().with_memory_limit(peak - 1);
    assert_eq!(
        analyze(&short, &resolved, &mol, &basis, &density)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(peak);
    let (properties, owner) = analyze(&exact, &resolved, &mol, &basis, &density).unwrap();
    assert_eq!(exact.memory().used(), output);
    assert_eq!(
        analyze(&exact, &resolved, &mol, &basis, &density)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(exact.memory().used(), output);
    assert_eq!(properties.mulliken.len(), 1);
    drop(properties);
    drop(owner);
    assert_eq!(exact.memory().used(), 0);
    assert!(output_bytes(usize::MAX).is_err());
}

#[test]
fn escalation_keeps_both_results_and_releases_obsolete_rungs() {
    escalation(false, false, None);
}

#[test]
fn compact_multipole_escalation_retains_both_complete_documents() {
    escalation(true, false, None);
}

#[test]
fn bond_indices_and_compact_multipoles_retain_both_escalation_documents() {
    escalation(true, true, None);
}

#[test]
fn esp_output_coexists_with_all_diagnostics_and_both_escalation_results() {
    for scheme in [
        qemicore_props::esp::Scheme::Chelpg,
        qemicore_props::esp::Scheme::MerzKollman,
        qemicore_props::esp::Scheme::Resp,
    ] {
        escalation(true, true, Some(scheme));
    }
}

fn escalation(compact: bool, bonds: bool, esp: Option<qemicore_props::esp::Scheme>) {
    let (mut resolved, mol, basis) = fixture();
    resolved.charges = esp.map(crate::settings::ChargeScheme::Esp);
    resolved.spec.task.bond_orders = bonds;
    if compact {
        resolved.spec.task.multipoles = Some(qemicore_common::schema::job::MultipoleSpec {
            ranks: (1..=12).collect(),
            origin_bohr: None,
        });
    }
    let request = resolved.spec.task.multipoles.as_ref();
    let output = output_bytes(mol.len()).unwrap()
        + if bonds {
            crate::bond_orders::output_bytes(mol.len()).unwrap()
        } else {
            0
        }
        + if compact {
            crate::multipoles::OUTPUT_BYTES
        } else {
            0
        };
    let ctx = Ctx::new().with_memory_limit(
        workspace_bytes(&Ctx::new(), &mol, &basis, request, bonds, esp, false).unwrap(),
    );
    let mut owners = Memory::default();
    let mut previous = None;
    for rung in 0..4 {
        owners.begin();
        assert_eq!(ctx.memory().used(), if rung == 0 { 0 } else { output });
        let result = owners
            .accept(analyze(&ctx, &resolved, &mol, &basis, &Matrix::identity(1)))
            .unwrap();
        assert_eq!(
            ctx.memory().used(),
            if rung == 0 { output } else { 2 * output }
        );
        assert!(result.is_some());
        if esp.is_some() {
            assert!(result.as_ref().unwrap().esp.is_some());
        }
        if bonds {
            assert!(matches!(
                result.as_ref().unwrap().bond_orders,
                Some(qemicore_common::schema::bond_order::BondOrderResult::Computed { .. })
            ));
        }
        // The old payload is still live until this assignment, just as in the
        // outer accuracy-contract loop. Its quota must not be released early.
        previous = result;
    }
    assert!(previous.is_some());
    drop(previous);
    drop(owners);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn optional_scientific_failure_is_not_cancellation_or_memory_exhaustion() {
    let (resolved, mol, basis) = fixture();
    let ctx = Ctx::new();
    let mut owners = Memory::default();
    assert!(
        owners
            .accept(analyze(&ctx, &resolved, &mol, &basis, &Matrix::zeros(1, 2)))
            .unwrap()
            .is_none()
    );
    assert_eq!(ctx.memory().used(), 0);
    let small = Ctx::new().with_memory_limit(1);
    assert_eq!(
        owners
            .accept(analyze(
                &small,
                &resolved,
                &mol,
                &basis,
                &Matrix::identity(1)
            ))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(small.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        owners
            .accept(analyze(&ctx, &resolved, &mol, &basis, &Matrix::identity(1)))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

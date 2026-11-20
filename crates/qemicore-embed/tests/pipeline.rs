//! Fragment → active space → quantum region: the object handed on, its
//! energy contract, and what the `ε_embedding` term rests on.

mod support;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore_corr::active::{self, ActiveHamiltonian};
use qemicore_corr::ao2mo;
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::cc::CcsdSettings;
use qemicore_embed::pipeline::{self, Embedding, PipelineSettings, QuantumRegion, Window};
use qemicore_embed::projection::{self, HighLevel, ProjectionSettings};
use qemicore_embed::{ScfSettings, Solver};
use support::{
    METHANOL_OH, Molecular, hartree_fock, hydrogen_chain, in_pool, methanol, molecular, molecule,
    pbe,
};

const DMET: Embedding<'static> = Embedding::Dmet {
    bath_threshold: 1e-6,
};

fn settings(embedding: Embedding<'_>, solver: Solver) -> PipelineSettings<'_> {
    PipelineSettings {
        embedding,
        window: None,
        solver,
        scf: ScfSettings {
            convergence: 1e-9,
            ..ScfSettings::default()
        },
        ccsd: CcsdSettings {
            energy_tolerance: 1e-11,
            residual_tolerance: 1e-9,
            ..CcsdSettings::default()
        },
    }
}

/// The contract a consumer relies on, checked without the pipeline's own
/// solver path: the ground-state energy of the region's Hamiltonian in its
/// sector, by `casci` directly, plus `core_energy` plus `classical_energy`.
fn contract_energy(ctx: &Ctx, region: &QuantumRegion) -> f64 {
    let bare = ActiveHamiltonian {
        core_energy: 0.0,
        ..region.hamiltonian.clone()
    };
    let exact = casci::run(
        ctx,
        &bare,
        Sector {
            alpha: region.alpha,
            beta: region.beta,
        },
    )
    .expect("region ground state");
    exact.active_energy + region.hamiltonian.core_energy + region.classical_energy
}

/// The region's orbitals are orthonormal in the molecule's overlap and its
/// two-body term is the molecule's own integrals in those orbitals.
fn check_orbitals(ctx: &Ctx, mol: &Molecular, region: &QuantumRegion) {
    let c = &region.orbitals;
    let m = c.cols();
    let csc = c
        .transpose()
        .matmul(&mol.overlap.matmul(c).expect("sc"))
        .expect("csc");
    for p in 0..m {
        for q in 0..m {
            let target = if p == q { 1.0 } else { 0.0 };
            assert!((csc.get(p, q) - target).abs() < 1e-9);
        }
    }
    let transformed = ao2mo::full(ctx, &mol.eri, c).expect("integrals");
    for (a, b) in transformed.iter().zip(&region.hamiltonian.two_body) {
        assert!((a - b).abs() < 1e-9);
    }
    assert_eq!(region.hamiltonian.one_body.rows(), m);
}

/// A DMET region grown along a hydrogen chain, with the exact solver.
///
/// Each region is the fragment and its bath with the core determinant
/// frozen, so its energy is a variational energy of the molecule: above
/// full CI, below Hartree–Fock, and falling as the fragment grows. Three
/// atoms and their three bath orbitals are the whole space and give full CI.
/// The energy contract is checked by an independent solve of each region,
/// and the `ε_embedding` term against what it claims to be.
///
/// Measured, six hydrogens 1.8 bohr apart, STO-3G, Eh above full CI: one
/// atom `6.5e-2`, two atoms `3.5e-2`, three atoms `0` — against a
/// correlation energy of `9.2e-2`, so a region at the end of a chain is a
/// poor model of the chain, which is what a single region costs. The
/// heuristic term for the two-atom region is the change from one atom,
/// `3.0e-2`, against a true remaining error of `3.5e-2`: here it is the
/// right size and an underestimate, and nothing asserts that it must be
/// either.
#[test]
fn a_dmet_region_grown_along_a_chain_converges_to_full_ci() {
    let ctx = Ctx::new();
    let chain = hartree_fock(&ctx, &hydrogen_chain(6, 1.8), "STO-3G");
    let full_ci = chain.full_ci_total(&ctx);
    let exact = settings(DMET, Solver::Casci);

    let grown = pipeline::run(
        &ctx,
        &chain.reference(),
        &[vec![0], vec![1, 0], vec![0, 1, 2]],
        exact,
    )
    .expect("pipeline");
    let mut previous = chain.scf_total;
    for (step, orbitals) in grown.steps.iter().zip([2, 4, 6]) {
        let region = &step.region;
        println!(
            "atoms {:?}: {} orbitals, {} frozen, E - FCI {:+.3e}, change {:?}",
            step.atoms,
            region.orbitals.cols(),
            region.frozen_orbitals,
            step.energy - full_ci,
            step.change
        );
        assert_eq!(region.orbitals.cols(), orbitals);
        assert_eq!(region.alpha + region.frozen_orbitals, 3);
        assert_eq!(region.alpha, region.beta);
        assert!((contract_energy(&ctx, region) - step.energy).abs() < 1e-9);
        check_orbitals(&ctx, &chain, region);
        // The region's determinant is the molecule's Hartree–Fock one.
        assert!((region.mean_field_energy - chain.scf_total).abs() < 1e-8);
        assert!((region.classical_energy - chain.nuclear).abs() < 1e-12);
        assert!(step.energy > full_ci - 1e-9 && step.energy < previous + 1e-9);
        assert!(region.window.is_none());
        previous = step.energy;
    }
    assert_eq!(grown.steps[1].atoms, [0, 1]);
    assert!((grown.steps[2].energy - full_ci).abs() < 1e-9);
    assert!(grown.steps[0].change.is_none());
    assert!(
        (grown.steps[1].change.expect("change") - (grown.steps[1].energy - grown.steps[0].energy))
            .abs()
            < 1e-14
    );

    // The term for a sequence that stops short of the molecule: the last
    // change, labelled a heuristic.
    let short =
        pipeline::run(&ctx, &chain.reference(), &[vec![0], vec![0, 1]], exact).expect("pipeline");
    let term = short.embedding_error.expect("measured");
    let last = &short.steps[1];
    println!(
        "heuristic {:.3e} against a true remaining error of {:.3e}",
        term.magnitude(),
        last.energy - full_ci
    );
    assert_eq!(term.kind, TermKind::Embedding);
    assert_eq!(term.basis, ConfidenceBasis::Heuristic);
    assert!((term.magnitude() - last.change.expect("change").abs()).abs() < 1e-14);
    assert!(short.embedding_error_basis.contains("not a bound"));
    assert_eq!(
        term.source.as_deref(),
        Some(short.embedding_error_basis.as_str())
    );

    // One size alone measures nothing, and says so.
    let alone = pipeline::run(&ctx, &chain.reference(), &[vec![2, 3]], exact).expect("pipeline");
    assert!(alone.embedding_error.is_none());
    assert!(alone.embedding_error_basis.contains("enlargement sequence"));

    // The whole molecule is exact, as a bound.
    let whole = pipeline::run(
        &ctx,
        &chain.reference(),
        &[vec![0, 1], (0..6).collect()],
        exact,
    )
    .expect("pipeline");
    let bound = whole.embedding_error.expect("exact");
    assert_eq!(bound.basis, ConfidenceBasis::Bound);
    assert_eq!(bound.magnitude().to_bits(), 0.0_f64.to_bits());
    assert!((whole.steps[1].energy - full_ci).abs() < 1e-9);
    assert_eq!(ctx.memory().used(), 0);
}

/// With the mean-field solver every DMET region returns the molecule's
/// Hartree–Fock energy, whatever the fragment: the embedding is exact at
/// that level, so a change between steps there would be an error of the
/// construction, not of the method.
#[test]
fn every_dmet_region_has_the_hartree_fock_energy_at_the_mean_field_level() {
    let ctx = Ctx::new();
    let methanol = hartree_fock(&ctx, &methanol(METHANOL_OH), "STO-3G");
    let result = pipeline::run(
        &ctx,
        &methanol.reference(),
        &[vec![1], vec![1, 2], vec![0, 1, 2]],
        settings(DMET, Solver::MeanField),
    )
    .expect("pipeline");
    for step in &result.steps {
        println!(
            "atoms {:?}: {} orbitals, {} frozen, E - E_HF {:+.2e}",
            step.atoms,
            step.region.orbitals.cols(),
            step.region.frozen_orbitals,
            step.energy - methanol.scf_total
        );
        assert!((step.energy - methanol.scf_total).abs() < 1e-8);
        assert_eq!(step.region.alpha + step.region.frozen_orbitals, 9);
        check_orbitals(&ctx, &methanol, &step.region);
    }
    // Three equal energies measure nothing about the boundary, and a zero
    // is not reported as if they did.
    assert!(result.embedding_error.is_none());
    assert!(result.embedding_error_basis.contains("mean-field solver"));
}

/// A window inside a region. For the region that is the whole molecule, a
/// window is an ordinary complete active space in the canonical orbitals,
/// and must equal one built by the active-space module directly. For a
/// fragment region it freezes and discards cluster orbitals, reports what
/// it left outside, and keeps the energy contract.
#[test]
fn a_window_inside_a_region_is_an_active_space_of_that_region() {
    let ctx = Ctx::new();
    let methanol = hartree_fock(&ctx, &methanol(METHANOL_OH), "STO-3G");
    let window = Window {
        electrons: 4,
        orbitals: 4,
    };
    let windowed = PipelineSettings {
        window: Some(window),
        ..settings(DMET, Solver::Casci)
    };
    let result = pipeline::run(
        &ctx,
        &methanol.reference(),
        &[vec![1, 2], (0..6).collect()],
        windowed,
    )
    .expect("pipeline");

    // The whole molecule: CAS(4,4) around the Fermi level, independently.
    let space = active::window(methanol.occupied, methanol.nmo(), 4, 4).expect("window");
    let h = active::hamiltonian(
        &ctx,
        &methanol.core,
        &methanol.eri,
        &methanol.coefficients,
        &space,
    )
    .expect("active Hamiltonian");
    let direct = casci::run(&ctx, &h, Sector { alpha: 2, beta: 2 })
        .expect("cas")
        .energy
        + methanol.nuclear;
    let whole = &result.steps[1];
    println!(
        "CAS(4,4) {direct:.10}  windowed whole-molecule region {:.10}",
        whole.energy
    );
    assert!((whole.energy - direct).abs() < 1e-8);
    assert_eq!(whole.region.frozen_orbitals, 7);

    for step in &result.steps {
        let region = &step.region;
        let report = region.window.as_ref().expect("window report");
        println!(
            "atoms {:?}: frozen {} discarded {} MP2 outside {:.6}",
            step.atoms, report.frozen_occupied, report.discarded_virtuals, report.mp2_outside
        );
        assert_eq!(
            (region.orbitals.cols(), region.alpha, region.beta),
            (4, 2, 2)
        );
        assert!((contract_energy(&ctx, region) - step.energy).abs() < 1e-9);
        check_orbitals(&ctx, &methanol, region);
        assert!(report.mp2_outside < 0.0);
        assert_eq!(report.error.kind, TermKind::ActiveSpace);
        assert_eq!(report.error.basis, ConfidenceBasis::Heuristic);
        assert!((report.error.magnitude() - report.mp2_outside.abs()).abs() < 1e-15);
        // Nine pairs in all: two active, the rest frozen in the DMET core
        // or below the window.
        assert_eq!(region.frozen_orbitals, 7);
        assert!(step.energy < methanol.scf_total);
    }
    // The fragment region is eleven orbitals of fourteen before the window.
    let fragment = result.steps[0].region.window.as_ref().expect("report");
    assert_eq!(
        fragment.frozen_occupied + fragment.discarded_virtuals,
        11 - 4
    );
    // The whole molecule being last makes the *embedding* exact; what the
    // window costs is the active-space term, reported apart.
    assert_eq!(
        result.embedding_error.expect("exact").basis,
        ConfidenceBasis::Bound
    );

    // A window that does not fit the region is refused, not padded.
    for bad in [
        Window {
            electrons: 3,
            orbitals: 4,
        },
        Window {
            electrons: 20,
            orbitals: 12,
        },
        Window {
            electrons: 4,
            orbitals: 40,
        },
    ] {
        let error = pipeline::run(
            &ctx,
            &methanol.reference(),
            &[vec![1, 2]],
            PipelineSettings {
                window: Some(bad),
                ..windowed
            },
        )
        .unwrap_err();
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(error.to_string().contains("the region has"), "{error}");
    }
}

/// The projection-embedded region. Its CCSD(T) energy is the embedding
/// module's own CCSD(T)-in-PBE energy — the region drops the environment's
/// level-shifted orbitals, whose amplitudes are of order one over the
/// shift, and the two agree to `2.5e-9` Eh measured, `1e-7` asserted — and
/// the whole molecule is plain
/// CCSD(T). In a density-functional environment no error term is derived
/// from total energies; in a Hartree–Fock one the last change is.
///
/// Measured, methanol: moving the carbon atom into the subsystem changes
/// the PBE-embedded total energy by `+0.134` Eh — the functional's energy
/// for the methyl group replaced by the wavefunction method's — and the
/// Hartree–Fock-embedded one by `-0.065` Eh, the correlation energy gained.
#[test]
fn a_projection_region_reproduces_the_embedding_energy() {
    let ctx = Ctx::new();
    let mol = molecule(&methanol(METHANOL_OH));
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let hf = molecular(&ctx, &mol, &basis, None);
    let xc = pbe(&ctx, &mol, &basis);
    let ks = molecular(&ctx, &mol, &basis, Some(&xc));
    let sequence = [vec![1, 2], vec![0, 1, 2]];

    let in_pbe = Embedding::Projection {
        low_level: Some(&xc),
        level_shift: 1e6,
    };
    let coupled = settings(in_pbe, Solver::CcsdT);
    let result = pipeline::run(&ctx, &ks.reference(), &sequence, coupled).expect("pipeline");
    let direct = projection::run(
        &ctx,
        &ks.reference(),
        Some(&xc),
        &[1, 2],
        ProjectionSettings {
            high_level: HighLevel::Wavefunction(Solver::CcsdT),
            level_shift: 1e6,
            scf: coupled.scf,
            ccsd: coupled.ccsd,
        },
    )
    .expect("embedding");
    let hydroxyl = &result.steps[0];
    println!(
        "region {:.10}  embedding {:.10}  difference {:+.2e}  change to next {:+.6}",
        hydroxyl.energy,
        direct.energy_total,
        hydroxyl.energy - direct.energy_total,
        result.steps[1].change.expect("change")
    );
    assert!((hydroxyl.energy - direct.energy_total).abs() < 1e-7);
    // Fourteen orbitals less the environment's four shifted ones.
    assert_eq!(
        (
            hydroxyl.region.orbitals.cols(),
            hydroxyl.region.alpha,
            hydroxyl.region.frozen_orbitals
        ),
        (10, 5, 0)
    );
    check_orbitals(&ctx, &ks, &hydroxyl.region);
    assert!(result.embedding_error.is_none());
    assert!(result.embedding_error_basis.contains("energy difference"));
    assert_eq!(
        format!("{in_pbe:?}"),
        "Projection { low_level: Some(\"PBE\"), level_shift: 1000000.0 }"
    );

    // Carbon's localised orbitals follow it, the C–H bonds included: the
    // second subsystem holds every occupied orbital and is the molecule.
    let everything = &result.steps[1];
    assert_eq!(everything.region.alpha, 9);

    let in_hf = Embedding::Projection {
        low_level: None,
        level_shift: 1e6,
    };
    let measured = pipeline::run(
        &ctx,
        &hf.reference(),
        &sequence,
        settings(in_hf, Solver::CcsdT),
    )
    .expect("pipeline");
    let term = measured.embedding_error.expect("measured");
    println!(
        "Hartree-Fock environment: change {:+.6}",
        measured.steps[1].change.expect("change")
    );
    assert_eq!(term.basis, ConfidenceBasis::Heuristic);
    assert!(measured.steps[1].change.expect("change") < 0.0);
    // Both sequences end at the same plain CCSD(T) energy.
    assert!((measured.steps[1].energy - everything.energy).abs() < 1e-7);
}

/// One, two and eight workers produce the same region and the same energy,
/// bit for bit.
#[test]
fn the_worker_count_does_not_change_a_bit() {
    let ctx = Ctx::new();
    let chain = hartree_fock(&ctx, &hydrogen_chain(6, 1.8), "STO-3G");
    let bits = |threads| {
        in_pool(threads, || {
            let result = pipeline::run(
                &Ctx::new(),
                &chain.reference(),
                &[vec![2, 3], vec![2, 3, 4]],
                PipelineSettings {
                    window: Some(Window {
                        electrons: 2,
                        orbitals: 3,
                    }),
                    ..settings(DMET, Solver::Ccsd)
                },
            )
            .expect("pipeline");
            let mut out = Vec::new();
            for step in &result.steps {
                out.push(step.energy.to_bits());
                out.push(step.region.hamiltonian.core_energy.to_bits());
                out.extend(step.region.hamiltonian.two_body.iter().map(|x| x.to_bits()));
                out.extend(step.region.orbitals.as_slice().iter().map(|x| x.to_bits()));
            }
            out
        })
    };
    let one = bits(1);
    assert_eq!(one, bits(2));
    assert_eq!(one, bits(8));
}

/// Requests that cannot be honoured, a budget too small and a cancelled
/// context.
#[test]
fn malformed_requests_memory_and_cancellation_are_refused() {
    let ctx = Ctx::new();
    let chain = hartree_fock(&ctx, &hydrogen_chain(4, 1.8), "STO-3G");
    let reference = chain.reference();
    let exact = settings(DMET, Solver::Casci);
    for (sequence, needle) in [
        (vec![], "no atom set"),
        (vec![vec![]], "has no atoms"),
        (vec![vec![0, 0]], "twice"),
        (vec![vec![5]], "names atom 5"),
        (vec![vec![0, 1], vec![0, 1]], "does not enlarge"),
        (vec![vec![0, 1], vec![1, 2, 3]], "does not enlarge"),
        (vec![vec![0, 1], vec![0]], "does not enlarge"),
    ] {
        let error = pipeline::run(&ctx, &reference, &sequence, exact).unwrap_err();
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(error.to_string().contains(needle), "{error}");
    }
    let frozen = PipelineSettings {
        ccsd: CcsdSettings {
            frozen_core: Some(1),
            ..CcsdSettings::default()
        },
        ..exact
    };
    let error = pipeline::run(&ctx, &reference, &[vec![0]], frozen).unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    let loose = settings(
        Embedding::Dmet {
            bath_threshold: 1.0,
        },
        Solver::Casci,
    );
    let error = pipeline::run(&ctx, &reference, &[vec![0]], loose).unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    let mut open = reference;
    open.beta = 1;
    let error = pipeline::run(&ctx, &open, &[vec![0]], exact).unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(error.to_string().contains("open-shell"), "{error}");

    let bytes = pipeline::workspace_bytes(4).expect("bytes");
    assert!(pipeline::workspace_bytes(usize::MAX).is_err());
    let short = Ctx::new().with_memory_limit(bytes - 1);
    let error = pipeline::run(&short, &reference, &[vec![0]], exact).unwrap_err();
    assert_eq!(error.code(), "MEM_EXCEEDED", "{error}");
    assert_eq!(short.memory().used(), 0);
    let roomy = Ctx::new().with_memory_limit(bytes + (64 << 20));
    pipeline::run(&roomy, &reference, &[vec![0]], exact).expect("fits");
    assert_eq!(roomy.memory().used(), 0);

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error = pipeline::run(&cancelled, &reference, &[vec![0]], exact).unwrap_err();
    assert_eq!(error.code(), "CANCELLED", "{error}");
    assert_eq!(cancelled.memory().used(), 0);
}

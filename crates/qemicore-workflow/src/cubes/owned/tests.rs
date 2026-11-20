use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

fn fixture() -> (
    Molecule,
    BasisSet,
    Matrix<f64>,
    Matrix<f64>,
    Vec<f64>,
    CubeGrid,
) {
    let mol = qemicore_mol::io::xyz::parse("1\nhelium\nHe 0 0 0\n", 0, 1).unwrap();
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    let n = basis.n_functions();
    assert!(n >= 2);
    let grid = CubeGrid::around(&mol, 1., 1.).unwrap();
    (
        mol,
        basis,
        Matrix::identity(n),
        Matrix::identity(n),
        vec![-0.5; n],
        grid,
    )
}

#[test]
fn exact_short_held_and_threaded_rendering_keep_text_and_output_ownership() {
    let (mol, basis, density, coefficients, energies, grid) = fixture();
    let orbitals = Some(Orbitals {
        coefficients: &coefficients,
        energies: &energies,
        occupied: 1,
    });
    let fields = [
        Field::Density,
        Field::Potential,
        Field::Homo,
        Field::Lumo,
        Field::Orbital(1),
    ];
    let expected = super::super::render(
        &Ctx::new(),
        &mol,
        &basis,
        &density,
        orbitals,
        &fields,
        &grid,
    )
    .unwrap();
    let quote = workspace_bytes(&Ctx::new(), &mol, &basis, &fields, &grid).unwrap();
    let short = Ctx::new().with_memory_limit(quote - 1);
    assert_eq!(
        render_owned(&short, &mol, &basis, &density, orbitals, &fields, &grid)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    for threads in [1, 2, 8] {
        let root = Ctx::new().with_memory_limit(quote);
        let held = root.reserve_memory(1).unwrap();
        assert_eq!(
            render_owned(&root, &mol, &basis, &density, orbitals, &fields, &grid)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(root.memory().used(), 1);
        drop(held);
        let owned = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| render_owned(&root, &mol, &basis, &density, orbitals, &fields, &grid))
            .unwrap();
        assert_eq!(owned.files(), expected);
        assert_eq!(root.memory().used(), quote, "returned text stays funded");
        let files = owned.into_files();
        assert_eq!(
            root.memory().used(),
            0,
            "explicit handoff releases the quota"
        );
        assert_eq!(files, expected);
    }
}

#[test]
fn quote_adds_every_text_and_native_peak_before_grid_allocation() {
    let (mol, basis, _, _, _, grid) = fixture();
    let ctx = Ctx::new();
    let text = qemicore_props::cube::text_workspace_bytes_with_lengths(
        &mol,
        &grid,
        basis.name.len() + 128,
        SUBTITLE_BYTES,
    )
    .unwrap();
    let one = workspace_bytes(&ctx, &mol, &basis, &[Field::Density], &grid).unwrap();
    let two =
        workspace_bytes(&ctx, &mol, &basis, &[Field::Density, Field::Density], &grid).unwrap();
    assert!(two - one > text, "names/original comments are additional");
    assert!(
        one > text
            + qemicore_props::field::workspace_bytes::<f64>(basis.n_functions()).unwrap()
            + qemicore_dft::basis_eval::workspace_bytes(&ctx, &basis, 1, false).unwrap()
    );
    let esp = workspace_bytes(&ctx, &mol, &basis, &[Field::Potential], &grid).unwrap();
    assert!(
        esp >= text
            + 32 * number(grid.len()).unwrap()
            + qemicore_ints::esp::workspace_bytes(&ctx, &basis, grid.len()).unwrap()
    );
    let invalid_grid = CubeGrid {
        counts: [usize::MAX; 3],
        ..grid.clone()
    };
    assert!(workspace_bytes(&ctx, &mol, &basis, &[Field::Potential], &invalid_grid).is_err());
    assert!(add(u64::MAX, 1).is_err());
    assert!(multiply(u64::MAX, 2).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn invalid_inputs_and_empty_requests_never_retain_a_quota() {
    let (mol, basis, mut density, coefficients, energies, grid) = fixture();
    let ctx = Ctx::new();
    assert!(render_owned(&ctx, &mol, &basis, &density, None, &[Field::Homo], &grid).is_err());
    let bad = Orbitals {
        coefficients: &coefficients,
        energies: &[],
        occupied: 1,
    };
    assert!(
        render_owned(
            &ctx,
            &mol,
            &basis,
            &density,
            Some(bad),
            &[Field::Homo],
            &grid
        )
        .is_err()
    );
    let bad = Orbitals {
        coefficients: &coefficients,
        energies: &energies,
        occupied: coefficients.cols() + 1,
    };
    assert!(
        render_owned(
            &ctx,
            &mol,
            &basis,
            &density,
            Some(bad),
            &[Field::Homo],
            &grid
        )
        .is_err()
    );
    density.set(0, 0, f64::NAN);
    assert!(
        render_owned(
            &ctx,
            &mol,
            &basis,
            &density,
            None,
            &[Field::Potential],
            &grid
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
    let empty = render_owned(&ctx, &mol, &basis, &density, None, &[], &grid).unwrap();
    assert!(empty.files().is_empty());
    assert_eq!(workspace_bytes(&ctx, &mol, &basis, &[], &grid).unwrap(), 0);
    drop(empty);
    assert_eq!(ctx.memory().used(), 0);
}

struct CancelWithLiveOutput {
    root: Ctx,
    bytes: u64,
    seen: AtomicBool,
}
impl ProgressSink for CancelWithLiveOutput {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("exports/cubes")
            && p.iteration == Some(1)
            && matches!(p.detail, Detail::None)
        {
            assert_eq!(self.root.memory().used(), self.bytes);
            self.seen.store(true, Ordering::SeqCst);
            self.root.cancel_token().cancel();
        }
    }
}

#[test]
fn cancellation_with_a_previous_cube_and_numeric_failure_drop_all_output() {
    let (mol, basis, mut density, coefficients, energies, grid) = fixture();
    let fields = [Field::Density, Field::Potential];
    let bytes = workspace_bytes(&Ctx::new(), &mol, &basis, &fields, &grid).unwrap();
    let root = Ctx::new().with_memory_limit(bytes);
    let sink = Arc::new(CancelWithLiveOutput {
        root: root.clone(),
        bytes,
        seen: AtomicBool::new(false),
    });
    let work = root.clone().with_progress(sink.clone());
    assert_eq!(
        render_owned(&work, &mol, &basis, &density, None, &fields, &grid)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert!(sink.seen.load(Ordering::SeqCst));
    assert_eq!(root.memory().used(), 0);
    // First orbital is finite; the later potential overflows for this finite
    // density at the nuclear probe. Neither file may escape on failure.
    let fields = [Field::Orbital(1), Field::Potential];
    let bytes = workspace_bytes(&Ctx::new(), &mol, &basis, &fields, &grid).unwrap();
    let root = Ctx::new().with_memory_limit(bytes);
    for i in 0..density.rows() {
        for j in 0..density.cols() {
            density.set(i, j, f64::MAX);
        }
    }
    let orbitals = Some(Orbitals {
        coefficients: &coefficients,
        energies: &energies,
        occupied: 1,
    });
    assert_eq!(
        render_owned(&root, &mol, &basis, &density, orbitals, &fields, &grid)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(root.memory().used(), 0);
}

/// Open-shell orbital sources are borrowed, so they are priced as plain fields
/// and funded, refused and released exactly as the restricted ones are.
#[test]
#[allow(clippy::too_many_lines)] // Both open-shell source kinds through one admission ladder.
fn spin_labelled_sources_keep_the_plain_quote_exact_admission_and_thread_identity() {
    use super::super::{OrbitalSource, Spin, render_with_orbitals};
    let (mol, basis, density, alpha_c, alpha_e, grid) = fixture();
    let n = basis.n_functions();
    // A different beta set, so a rendering that read the wrong spin differs.
    let mut beta_c = Matrix::<f64>::zeros(n, n);
    for i in 0..n {
        beta_c.set(i, n - 1 - i, 1.);
    }
    let beta_e = vec![-0.25; n];
    let unrestricted = OrbitalSource::Unrestricted {
        alpha: Orbitals {
            coefficients: &alpha_c,
            energies: &alpha_e,
            occupied: 1,
        },
        beta: Orbitals {
            coefficients: &beta_c,
            energies: &beta_e,
            occupied: 1,
        },
    };
    let shared = OrbitalSource::RestrictedOpen {
        coefficients: &beta_c,
        energies: &beta_e,
        alpha: 2,
        beta: 1,
    };
    let spin = |spin, which| Field::SpinOrbital(spin, which);
    let unrestricted_fields = [
        Field::Density,
        spin(Spin::Alpha, Which::Homo),
        spin(Spin::Beta, Which::Homo),
        spin(Spin::Beta, Which::Lumo),
        spin(Spin::Alpha, Which::Index(2)),
        spin(Spin::Beta, Which::Index(1)),
    ];
    let shared_fields = [
        Field::Density,
        spin(Spin::Alpha, Which::Homo),
        spin(Spin::Beta, Which::Homo),
        spin(Spin::Beta, Which::Lumo),
        Field::Orbital(2),
        Field::Orbital(1),
    ];
    // Six fields of one sampling class each: the quote cannot tell them apart.
    let plain = [
        Field::Density,
        Field::Homo,
        Field::Lumo,
        Field::Orbital(1),
        Field::Orbital(2),
        Field::Orbital(1),
    ];
    let plain_quote = workspace_bytes(&Ctx::new(), &mol, &basis, &plain, &grid).unwrap();
    for (source, fields) in [
        (unrestricted, &unrestricted_fields),
        (shared, &shared_fields),
    ] {
        let expected = render_with_orbitals(
            &Ctx::new(),
            &mol,
            &basis,
            &density,
            None,
            Some(source),
            fields,
            &grid,
        )
        .unwrap();
        let quote = workspace_bytes(&Ctx::new(), &mol, &basis, fields, &grid).unwrap();
        assert_eq!(quote, plain_quote, "borrowed spin sets add no storage");
        let draw = |ctx: &Ctx| {
            render_owned_with_orbitals(
                ctx,
                &mol,
                &basis,
                &density,
                None,
                Some(source),
                fields,
                &grid,
            )
        };
        let short = Ctx::new().with_memory_limit(quote - 1);
        assert_eq!(draw(&short).unwrap_err().code(), "MEM_EXCEEDED");
        assert_eq!(short.memory().used(), 0);
        for threads in [1, 2, 8] {
            let root = Ctx::new().with_memory_limit(quote);
            let held = root.reserve_memory(1).unwrap();
            assert_eq!(draw(&root).unwrap_err().code(), "MEM_EXCEEDED");
            drop(held);
            let owned = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| draw(&root))
                .unwrap();
            assert_eq!(owned.files(), expected);
            assert_eq!(root.memory().used(), quote);
            assert_eq!(owned.into_files(), expected);
            assert_eq!(root.memory().used(), 0);
        }
    }
    // The two beta columns are the two alpha columns exchanged.
    let files = render_owned_with_orbitals(
        &Ctx::new(),
        &mol,
        &basis,
        &density,
        None,
        Some(unrestricted),
        &unrestricted_fields,
        &grid,
    )
    .unwrap()
    .into_files();
    let body = |file: &CubeFile| file.contents.lines().skip(2).collect::<Vec<_>>().join("\n");
    assert_eq!(
        body(&files[2]),
        body(&files[4]),
        "beta-homo is beta:1 is alpha:2"
    );
    assert_eq!(body(&files[2]), body(&files[5]));
    assert_eq!(
        body(&files[3]),
        body(&files[1]),
        "beta-lumo is beta:2 is alpha:1"
    );
    assert_ne!(body(&files[1]), body(&files[2]));

    // Refusals happen before the quota exists.
    let ctx = Ctx::new();
    let refused = |source, field| {
        render_owned_with_orbitals(&ctx, &mol, &basis, &density, None, source, &[field], &grid)
            .unwrap_err()
            .code()
    };
    let alpha_homo = spin(Spin::Alpha, Which::Homo);
    assert_eq!(refused(None, alpha_homo), "INVALID_INPUT");
    assert_eq!(refused(Some(unrestricted), Field::Homo), "INVALID_INPUT");
    assert_eq!(refused(Some(shared), Field::Lumo), "INVALID_INPUT");
    assert_eq!(
        refused(Some(shared), spin(Spin::Beta, Which::Index(1))),
        "INVALID_INPUT"
    );
    assert_eq!(
        refused(Some(unrestricted), spin(Spin::Alpha, Which::Index(0))),
        "INVALID_INPUT"
    );
    assert_eq!(
        refused(Some(unrestricted), spin(Spin::Beta, Which::Index(n + 1))),
        "INVALID_INPUT"
    );
    let inverted = OrbitalSource::RestrictedOpen {
        coefficients: &beta_c,
        energies: &beta_e,
        alpha: 1,
        beta: 2,
    };
    assert_eq!(refused(Some(inverted), alpha_homo), "INVALID_INPUT");
    // A broken beta set is refused even when only an alpha orbital is drawn:
    // the reference handed over is not the reference it claims to be.
    let mut broken = beta_c.clone();
    broken.set(0, 0, f64::NAN);
    for (coefficients, energies, occupied) in [
        (&broken, &beta_e[..], 1),
        (&beta_c, &beta_e[..1], 1),
        (&beta_c, &beta_e[..], n + 1),
    ] {
        let source = OrbitalSource::Unrestricted {
            alpha: Orbitals {
                coefficients: &alpha_c,
                energies: &alpha_e,
                occupied: 1,
            },
            beta: Orbitals {
                coefficients,
                energies,
                occupied,
            },
        };
        assert_eq!(refused(Some(source), alpha_homo), "INVALID_INPUT");
    }
    assert_eq!(ctx.memory().used(), 0);
}

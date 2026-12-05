//! What a periodic Kohn–Sham answer must not depend on, what it must order
//! correctly, its measured quadrature term, and every refusal.

mod common;

use common::*;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::lda::Svwn;
use qemicore_dft::functional::pbe::{Pbe, Pbe0};
use qemicore_dft::functional::scan::Scan;
use qemicore_dft::functional::wb97m_v::Wb97mV;
use qemicore_dft::grid::GridSettings;
use qemicore_gbloch::rks::{self, KsSettings, RksResult};
use qemicore_gbloch::{Cell, KPoints, Settings, grid, rhf, xc};

fn loose() -> Settings {
    Settings {
        pair_threshold: 1e-6,
        short_range_threshold: 1e-6,
        reciprocal_threshold: 1e-8,
        convergence: 1e-8,
        ..Settings::default()
    }
}

fn level(radial: usize, degree: u32) -> KsSettings {
    KsSettings {
        grid: coarse_grid(radial, degree),
        value_threshold: 1e-8,
        ..KsSettings::default()
    }
}

/// One functional on the triclinic H2 + He cell.
fn solve(
    vectors: [[f64; 3]; 3],
    atoms: &[(u32, [f64; 3])],
    divisions: [u32; 3],
    functional: &dyn Functional,
    ks: &KsSettings,
) -> RksResult {
    let ctx = Ctx::new();
    let crystal = crystal(vectors, atoms);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh(divisions)).expect("mesh");
    rks::run(&ctx, &cell, &kpoints, functional, &loose(), ks).expect("Kohn-Sham")
}

fn code<T>(result: qemicore_common::Result<T>) -> (String, String) {
    let error = result.err().expect("a refusal");
    (error.code().to_string(), error.to_string())
}

/// The gap of an insulator opens with the fraction of exact exchange:
/// PBE below PBE0 below Hartree–Fock, on a mesh, for the molecular crystal
/// and for rock-salt LiH. Energies are printed, not asserted: a brief search
/// found no published periodic all-electron Kohn–Sham number fully specified
/// in a basis this workspace vendors.
#[test]
fn the_gap_opens_with_the_fraction_of_exact_exchange() {
    let ctx = Ctx::new();
    let ks = level(30, 17);
    let settings = loose();
    {
        let crystal = crystal(SKEW, &h2_he());
        let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
        let kpoints = KPoints::new(&ctx, &cell, mesh([2, 1, 1])).expect("mesh");
        let prepared = rks::prepare(&ctx, &cell, &kpoints, &Pbe, &settings, &ks).expect("prepare");
        let run = |f: &dyn Functional| {
            rks::solve(&ctx, &cell, &kpoints, f, &prepared, &settings).expect("solve")
        };
        let (lda, pbe, pbe0) = (run(&Svwn), run(&Pbe), run(&Pbe0));
        let hf = rhf::solve(
            &ctx,
            &cell,
            &kpoints,
            &prepared.one_electron,
            &prepared.fitted,
            &settings,
        )
        .expect("RHF");
        println!(
            "H2 + He, 2×1×1: gap SVWN {:.4}, PBE {:.4}, PBE0 {:.4}, HF {:.4} Hartree; energy \
             SVWN {:.6}, PBE {:.6}, PBE0 {:.6}, HF {:.6}",
            lda.state.gap,
            pbe.state.gap,
            pbe0.state.gap,
            hf.gap,
            lda.state.energy_total,
            pbe.state.energy_total,
            pbe0.state.energy_total,
            hf.energy_total
        );
        assert!(pbe.state.gap < pbe0.state.gap && pbe0.state.gap < hf.gap);
        assert!(lda.state.gap < pbe0.state.gap);
        // A quarter of the exchange opens roughly a quarter of the way.
        let fraction = (pbe0.state.gap - pbe.state.gap) / (hf.gap - pbe.state.gap);
        assert!(fraction > 0.15 && fraction < 0.4, "{fraction}");
    }
    {
        let (vectors, atoms) = lih(7.716);
        let crystal = crystal(vectors, &atoms);
        let cell = Cell::from_basis_sets(
            &ctx,
            &crystal,
            0,
            lih_compact_basis(&atoms),
            compact_auxiliary(&atoms),
        )
        .expect("cell");
        let kpoints = KPoints::new(&ctx, &cell, mesh([2, 1, 1])).expect("mesh");
        let settings = Settings {
            pair_threshold: 1e-5,
            short_range_threshold: 1e-5,
            reciprocal_threshold: 1e-7,
            ..loose()
        };
        let ks = level(50, 29);
        let prepared = rks::prepare(&ctx, &cell, &kpoints, &Pbe, &settings, &ks).expect("prepare");
        let run = |f: &dyn Functional| {
            rks::solve(&ctx, &cell, &kpoints, f, &prepared, &settings).expect("solve")
        };
        let (pbe, pbe0) = (run(&Pbe), run(&Pbe0));
        let hf = rhf::solve(
            &ctx,
            &cell,
            &kpoints,
            &prepared.one_electron,
            &prepared.fitted,
            &settings,
        )
        .expect("RHF");
        println!(
            "LiH, 2×1×1, compact basis: gap PBE {:.4}, PBE0 {:.4}, HF {:.4} Hartree; energy \
             PBE {:.6}, PBE0 {:.6}, HF {:.6}; electrons on the grid {:+.1e}",
            pbe.state.gap,
            pbe0.state.gap,
            hf.gap,
            pbe.state.energy_total,
            pbe0.state.energy_total,
            hf.energy_total,
            pbe.electrons_on_grid - 4.0
        );
        assert!(pbe.state.gap < pbe0.state.gap && pbe0.state.gap < hf.gap);
        assert!(pbe.state.history.len() > 2);
    }
}

/// Moving every atom by a vector incommensurate with the lattice moves the
/// grid with the atoms and changes nothing but rounding; so does another
/// choice of cell vectors with the atoms moved by lattice translations.
/// Rotating the crystal, which the grid does not follow, changes the energy
/// by the quadrature error, and that falls with the grid.
#[test]
fn the_energy_is_invariant_to_translation_and_to_the_choice_of_cell() {
    let ks = level(40, 23);
    let reference = solve(SKEW, &h2_he(), [1, 1, 1], &Pbe, &ks);
    let shift = [0.731, -1.213, 2.057];
    let moved: Vec<(u32, [f64; 3])> = h2_he()
        .iter()
        .map(|&(z, r)| (z, [r[0] + shift[0], r[1] + shift[1], r[2] + shift[2]]))
        .collect();
    let translated = solve(SKEW, &moved, [1, 1, 1], &Pbe, &ks);
    let d = translated.state.energy_total - reference.state.energy_total;
    println!("translation: {d:+.2e} ({} points)", reference.grid_points);
    assert!(d.abs() < 1e-9);

    let add =
        |x: [f64; 3], y: [f64; 3], s: f64| [x[0] + s * y[0], x[1] + s * y[1], x[2] + s * y[2]];
    let other = [
        add(SKEW[0], SKEW[1], 1.0),
        SKEW[1],
        add(SKEW[2], SKEW[0], -1.0),
    ];
    let mut atoms = h2_he();
    atoms[2].1 = add(atoms[2].1, SKEW[1], 1.0);
    atoms[0].1 = add(atoms[0].1, SKEW[0], -2.0);
    atoms[1].1 = add(atoms[1].1, SKEW[0], -2.0);
    let equivalent = solve(other, &atoms, [1, 1, 1], &Pbe, &ks);
    let d = equivalent.state.energy_total - reference.state.energy_total;
    println!(
        "equivalent cell: {d:+.2e} ({} against {} points)",
        equivalent.grid_points, reference.grid_points
    );
    assert!(d.abs() < 1e-9);

    // The crystal turned by 0.4 rad about z and then 0.3 rad about x: the
    // same crystal, on a grid whose angular rule is fixed in space.
    let turn = |v: [f64; 3]| {
        let (c, s) = (0.4_f64.cos(), 0.4_f64.sin());
        let a = [c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]];
        let (c, s) = (0.3_f64.cos(), 0.3_f64.sin());
        [a[0], c * a[1] - s * a[2], s * a[1] + c * a[2]]
    };
    let turned_atoms: Vec<(u32, [f64; 3])> = h2_he().iter().map(|&(z, r)| (z, turn(r))).collect();
    let mut changes = Vec::new();
    for degree in [17, 29] {
        let ks = level(40, degree);
        let a = solve(SKEW, &h2_he(), [1, 1, 1], &Pbe, &ks);
        let b = solve(SKEW.map(turn), &turned_atoms, [1, 1, 1], &Pbe, &ks);
        let d = b.state.energy_total - a.state.energy_total;
        println!("rotation at degree {degree}: {d:+.2e}");
        changes.push(d.abs());
    }
    assert!(changes[0] < 2e-4 && changes[1] < 3e-5, "{changes:?}");
}

/// The grid convergence of a crystal's energy, and the measured term of the
/// budget: the change of the semilocal energy of the converged density on a
/// second grid, which is what the three self-consistent energies differ by.
#[test]
fn the_quadrature_error_is_measured_and_reported_in_the_budget() {
    let mut rows = Vec::new();
    for degree in [17, 29, 41] {
        let ks = KsSettings {
            reference_grid: (degree == 29).then(|| coarse_grid(40, 41)),
            ..level(40, degree)
        };
        let result = solve(SKEW, &h2_he(), [1, 1, 1], &Pbe, &ks);
        println!(
            "degree {degree}: {:6} points, E {:.9}, E_xc {:.9}, electrons on the grid {:+.2e}",
            result.grid_points,
            result.state.energy_total,
            result.energy_xc,
            result.electrons_on_grid - 4.0
        );
        rows.push(result);
    }
    let coarse_step = (rows[1].state.energy_total - rows[0].state.energy_total).abs();
    let fine_step = rows[2].state.energy_total - rows[1].state.energy_total;
    assert!(coarse_step < 2e-4 && fine_step.abs() < 5e-5);

    // Without a second grid the budget says the quadrature is not covered.
    let plain = &rows[0];
    assert!(plain.quadrature.is_none());
    assert_eq!(plain.budget.terms.len(), 1);
    assert!(
        plain
            .budget
            .omitted
            .iter()
            .any(|o| o.contains("quadrature"))
    );
    assert!(plain.budget.omitted.iter().any(|o| o.contains("auxiliary")));
    assert!(
        plain.budget.total().0.is_nan(),
        "a partial budget has no total"
    );

    let measured = rows[1].quadrature.expect("measured");
    let term = &rows[1].budget.terms[1];
    println!(
        "measured term {:+.3e} on {} points; self-consistent step {fine_step:+.3e}; source: {}",
        measured.energy_change,
        measured.points,
        term.source.as_deref().unwrap_or("")
    );
    assert_eq!(measured.points, rows[2].grid_points);
    assert_eq!(term.kind, TermKind::Numeric);
    assert_eq!(term.basis, ConfidenceBasis::Heuristic);
    assert_eq!(term.plus.to_bits(), measured.energy_change.abs().to_bits());
    assert!(
        term.source
            .as_deref()
            .is_some_and(|s| s.starts_with("measured:"))
    );
    assert!(
        !rows[1]
            .budget
            .omitted
            .iter()
            .any(|o| o.contains("quadrature"))
    );
    // The measured change at a fixed density is the self-consistent step to
    // second order in the change of the density.
    assert!(measured.energy_change.abs() > 1e-8);
    assert!((measured.energy_change - fine_step).abs() < 0.05 * fine_step.abs() + 1e-8);
    // The lattice-sum term is an estimate and says so. At these loose
    // thresholds it is 1.9e-3: the fit's part of it is the remainder of its
    // short-range sums added over the translations of each orbital pair
    // (5.5e-5 per integral, against a measured 2.5e-5 in the nuclear
    // attraction), weighted by the electron count as the engine weights it.
    let lattice = &rows[1].budget.terms[0];
    assert!(lattice.plus > 0.0 && lattice.plus < 1e-2);
    assert!(
        lattice
            .source
            .as_deref()
            .is_some_and(|s| s.starts_with("estimate"))
    );
}

/// `F(−k) = F(k)*` and even bands with a functional in the Fock matrix; one,
/// two and eight threads give the same bits.
#[test]
fn time_reversal_holds_and_results_do_not_depend_on_the_thread_count() {
    let ks = level(20, 11);
    let result = solve(SKEW, &h2_he(), [3, 1, 1], &Pbe0, &ks);
    let (plus, minus) = (&result.state.fock[1], &result.state.fock[2]);
    let mut worst = 0.0_f64;
    for (a, b) in plus.as_slice().iter().zip(minus.as_slice()) {
        worst = worst.max((*a - b.conj()).abs());
    }
    assert!(worst < 1e-8, "F(−k) differs from F(k)* by {worst:e}");
    assert!(plus.as_slice().iter().any(|v| v.im.abs() > 1e-3));
    for (a, b) in result.state.orbital_energies[1]
        .iter()
        .zip(&result.state.orbital_energies[2])
    {
        assert!((a - b).abs() < 1e-8);
    }
    assert!(result.density_imaginary < 1e-14);

    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| solve(SKEW, &h2_he(), [2, 1, 1], &Pbe0, &ks))
    };
    let one = run(1);
    for threads in [2, 8] {
        let many = run(threads);
        assert_eq!(
            one.state.energy_total.to_bits(),
            many.state.energy_total.to_bits(),
            "{threads} threads"
        );
        assert_eq!(one.energy_xc.to_bits(), many.energy_xc.to_bits());
        assert_eq!(one.state.history.len(), many.state.history.len());
        for (a, b) in one.state.fock.iter().zip(&many.state.fock) {
            let same =
                a.as_slice().iter().zip(b.as_slice()).all(|(x, y)| {
                    x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == y.im.to_bits()
                });
            assert!(same, "{threads} threads changed the Fock matrix");
        }
    }
}

/// What the route does not do, it says by name before computing anything.
#[test]
fn unsupported_functionals_cells_and_inputs_are_refused_by_name() {
    let ctx = Ctx::new();
    let crystal = crystal(SKEW, &h2_he());
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let gamma = KPoints::gamma(&ctx, &cell).expect("gamma");
    let settings = loose();
    let ks = level(16, 9);

    // A meta-GGA, and a range-separated hybrid with nonlocal correlation.
    let (kind, message) = code(rks::run(&ctx, &cell, &gamma, &Scan, &settings, &ks));
    assert_eq!(kind, "UNSUPPORTED");
    assert!(message.contains("meta-GGA SCAN"), "{message}");
    let (kind, message) = code(rks::run(&ctx, &cell, &gamma, &Wb97mV, &settings, &ks));
    assert_eq!(kind, "UNSUPPORTED");
    assert!(message.contains("wB97M-V"), "{message}");
    assert!(xc::admit(&Pbe0).is_ok() && xc::admit(&Svwn).is_ok());
    let (kind, message) = code(xc::admit(&Nothing(1.5)));
    assert_eq!(kind, "UNSUPPORTED");
    assert!(
        message.contains("exact-exchange fraction of 1.5"),
        "{message}"
    );

    // Charged cells, open shells and slabs never reach the functional: the
    // cell refuses them.
    let (kind, message) = code(Cell::new(&ctx, &crystal, 1, "STO-3G", JKFIT));
    assert_eq!(kind, "UNSUPPORTED");
    assert!(message.contains("net charge 1"), "{message}");
    let lone = common::crystal(SKEW, &[(1, [0.0; 3])]);
    let (kind, message) = code(Cell::new(&ctx, &lone, 0, "STO-3G", JKFIT));
    assert_eq!(kind, "UNSUPPORTED");
    assert!(message.contains("1 electrons per cell"), "{message}");

    // A metal, by the same gap floor as Hartree-Fock.
    let metallic = Settings {
        minimum_gap: 5.0,
        ..settings
    };
    let (kind, message) = code(rks::run(&ctx, &cell, &gamma, &Pbe, &metallic, &ks));
    assert_eq!(kind, "UNSUPPORTED");
    assert!(message.contains("metallic or nearly gapless"), "{message}");

    // Settings out of range.
    let bad = KsSettings {
        value_threshold: 1.0,
        ..ks
    };
    let (kind, _) = code(rks::run(&ctx, &cell, &gamma, &Pbe, &settings, &bad));
    assert_eq!(kind, "INVALID_INPUT");
    let bad = KsSettings {
        grid: GridSettings {
            radial: 0,
            ..ks.grid
        },
        ..ks
    };
    let (kind, _) = code(rks::run(&ctx, &cell, &gamma, &Pbe, &settings, &bad));
    assert_eq!(kind, "INVALID_INPUT");

    // A gradient-corrected functional on values sampled without gradients,
    // densities of another shape, and a grid of another cell.
    let mut prepared = rks::prepare(&ctx, &cell, &gamma, &Svwn, &settings, &ks).expect("LDA");
    assert!(!prepared.sampled.gradients());
    let (kind, message) = code(rks::solve(&ctx, &cell, &gamma, &Pbe, &prepared, &settings));
    assert_eq!(kind, "INVALID_INPUT");
    assert!(message.contains("sampled without gradients"), "{message}");
    let state = rks::solve(&ctx, &cell, &gamma, &Svwn, &prepared, &settings).expect("LDA");
    let (kind, _) = code(xc::run(&ctx, &Pbe, &prepared.sampled, &state.state.density));
    assert_eq!(kind, "INVALID_INPUT");
    let (kind, _) = code(xc::run(&ctx, &Svwn, &prepared.sampled, &[]));
    assert_eq!(kind, "INVALID_INPUT");
    let mut skewed = state.state.density.clone();
    skewed[0].set(0, 1, qemicore_gbloch::C::new(0.3, 0.1));
    let (kind, message) = code(xc::run(&ctx, &Svwn, &prepared.sampled, &skewed));
    assert_eq!(kind, "INVALID_INPUT");
    assert!(message.contains("not Hermitian"), "{message}");
    prepared.grid.atoms = 7;
    let (kind, _) = code(xc::sample(&ctx, &cell, &gamma, &prepared.grid, false, 1e-8));
    assert_eq!(kind, "INVALID_INPUT");
}

/// Memory admission of the table of basis values, cancellation, and a cycle
/// cut short with its history.
#[test]
fn budgets_cancellation_and_non_convergence_are_reported() {
    let ctx = Ctx::new();
    let crystal = crystal(SKEW, &h2_he());
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([2, 1, 1])).expect("mesh");
    let settings = loose();
    let ks = level(60, 29);

    // The table is 16 bytes × points × k-points × functions, four times that
    // with gradients; here it is above the megabyte the budget counts from
    // and above everything admitted before it.
    let points = grid::run(&ctx, &cell, ks.grid).expect("grid").len();
    let bytes = xc::table_bytes(points, 2, 3, true).expect("bytes");
    assert_eq!(bytes, 16 * 4 * 2 * 3 * points as u64);
    assert_eq!(
        xc::table_bytes(points, 2, 3, false).expect("bytes") * 4,
        bytes
    );
    assert!(bytes > 4 << 20);
    // A budget the table does not fit refuses nothing: the values are
    // recomputed a batch of points at a time, and the cycle is the stored
    // one to the bit, iteration by iteration.
    let small = Ctx::new().with_memory_limit(bytes - 1);
    let direct = rks::attempt(&small, &cell, &kpoints, &Pbe, &settings, &ks).expect("direct");
    let stored = rks::attempt(&ctx, &cell, &kpoints, &Pbe, &settings, &ks).expect("stored");
    assert_eq!(
        direct.state.energy_total.to_bits(),
        stored.state.energy_total.to_bits()
    );
    assert_eq!(direct.energy_xc.to_bits(), stored.energy_xc.to_bits());
    assert_eq!(
        direct.electrons_on_grid.to_bits(),
        stored.electrons_on_grid.to_bits()
    );
    assert_eq!(direct.state.history.len(), stored.state.history.len());
    assert_eq!(direct.state.orbital_energies, stored.state.orbital_energies);
    assert_eq!(small.memory().used(), 0);
    // Without gradients the same budget admits the table.
    assert!(rks::prepare(&small, &cell, &kpoints, &Svwn, &settings, &ks).is_ok());

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let (kind, _) = code(rks::run(&cancelled, &cell, &kpoints, &Pbe, &settings, &ks));
    assert_eq!(kind, "CANCELLED");

    let short = Settings {
        max_iterations: 2,
        ..settings
    };
    let ks = level(16, 9);
    let state = rks::attempt(&ctx, &cell, &kpoints, &Pbe, &short, &ks).expect("state");
    assert!(!state.state.converged);
    assert_eq!(state.state.history.len(), 2);
    assert!(state.state.history[1].residual < state.state.history[0].residual);
    let (kind, message) = code(rks::run(&ctx, &cell, &kpoints, &Pbe, &short, &ks));
    assert_eq!(kind, "SCF_NO_CONV");
    assert!(message.contains("2 iterations"), "{message}");
}

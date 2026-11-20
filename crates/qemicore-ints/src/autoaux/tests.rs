use super::*;
use crate::backend::native::two_centre_block;
use crate::{Derivative, IntegralEngine, MdEngine, Screening, df};
use qemicore_mol::{Atom, Point};

fn molecule(atoms: &[(&str, [f64; 3])]) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(s, p)| Atom::new(s, Point::bohr(p[0], p[1], p[2])).expect("atom"))
            .collect(),
        0,
        1,
    )
    .expect("molecule")
}

fn h2() -> Molecule {
    molecule(&[("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.4])])
}

fn lih() -> Molecule {
    molecule(&[("Li", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 3.015])])
}

fn water() -> Molecule {
    molecule(&[
        ("O", [0.0, 0.0, 0.0]),
        ("H", [0.0, 1.43, 1.11]),
        ("H", [0.0, -1.43, 1.11]),
    ])
}

fn with_threshold(threshold: f64) -> Options {
    Options {
        threshold,
        ..Options::default()
    }
}

fn exact_integrals(basis: &BasisSet) -> Vec<f64> {
    MdEngine::new()
        .eri_dense(&Ctx::new(), basis, Screening::default(), Derivative::Value)
        .expect("eri")
}

/// Worst error of a fitted integral `(ij|kl)`, and the summed shortfall of
/// the fitted diagonal integrals `(ij|ij)`, against the exact values.
fn fit_errors(basis: &BasisSet, auxiliary: &BasisSet, exact: &[f64]) -> (f64, f64) {
    let fitted = df::fit(&Ctx::new(), basis, auxiliary).expect("fit");
    let n2 = basis.n_functions() * basis.n_functions();
    let (mut worst, mut shortfall) = (0.0_f64, 0.0_f64);
    for a in 0..n2 {
        for b in 0..=a {
            let mut value = 0.0;
            for q in 0..fitted.naux {
                value += fitted.b[q * n2 + a] * fitted.b[q * n2 + b];
            }
            worst = worst.max((value - exact[a * n2 + b]).abs());
            if a == b {
                shortfall += exact[a * n2 + b] - value;
            }
        }
    }
    (worst, shortfall)
}

fn bits(basis: &BasisSet) -> Vec<u64> {
    basis
        .shells
        .iter()
        .flat_map(|s| {
            [u64::from(s.l), s.atom as u64, u64::from(s.pure)]
                .into_iter()
                .chain(s.exponents.iter().map(|e| e.to_bits()))
                .chain(s.coefficients.iter().map(|c| c.to_bits()))
        })
        .collect()
}

/// The closed form the selection decomposes is the native kernel's two-centre
/// integral between normalized spherical shells on one centre.
#[test]
fn the_closed_form_metric_is_the_two_centre_kernel() {
    let origin = Point::bohr(0.3, -0.2, 0.9);
    for l in 0..=MAX_AUXILIARY_L {
        for (a, b) in [(0.37, 0.37), (12.5, 0.08), (3.1, 2.9), (4000.0, 1.3)] {
            let sa = Shell::new_pure(l, vec![a], &[1.0], origin, 0).expect("a");
            let sb = Shell::new_pure(l, vec![b], &[1.0], origin, 0).expect("b");
            let size = sa.size();
            let (ab, aa, bb) = (
                two_centre_block(&sa, &sb),
                two_centre_block(&sa, &sa),
                two_centre_block(&sb, &sb),
            );
            for m in 0..size {
                let kernel = ab[m * size + m] / (aa[m * size + m] * bb[m * size + m]).sqrt();
                let closed = coulomb_overlap(l, a, b);
                assert!(
                    (kernel - closed).abs() < 1e-12,
                    "l = {l}, exponents {a} and {b}, component {m}: {kernel} against {closed}"
                );
            }
        }
    }
}

/// `⟨r⟩` over the square of the radial function, by quadrature, is the same
/// for a product and for its candidate at every `L`; and the factor has the
/// value the paper quotes for two `g` shells coupled to `L = 0`.
#[test]
fn the_candidate_matches_the_products_mean_radius() {
    let mean_radius = |power: u32, exponent: f64| {
        let (mut top, mut bottom) = (0.0_f64, 0.0_f64);
        let step = 1e-4;
        for k in 1..400_000 {
            let r = f64::from(k) * step;
            let weight = r.powi(2 * i32::try_from(power).expect("small") + 2)
                * (-2.0 * exponent * r * r).exp();
            top += r * weight;
            bottom += weight;
        }
        top / bottom
    };
    for (n, sum) in [(2_u32, 1.7), (4, 0.9), (8, 2.3)] {
        for l in (0..=n).step_by(2) {
            let candidate = effective_exponent_factor(l, n) * sum;
            let (want, got) = (mean_radius(n, sum), mean_radius(l, candidate));
            assert!(
                (want - got).abs() < 1e-9,
                "n = {n}, L = {l}: {want} against {got}"
            );
        }
    }
    assert_eq!(effective_exponent_factor(3, 3).to_bits(), 1.0_f64.to_bits());
    // Lehtola (2021): "about 0.1375" for g x g at L = 0.
    assert!((effective_exponent_factor(0, 8) - 0.1375).abs() < 2e-4);
}

/// Candidates follow the triangle and parity rules, and a Cartesian shell
/// contributes its lower angular parts with the shell's radial power.
#[test]
fn candidates_follow_the_coupling_rules() {
    let primitive = |n, pure, exponent| Primitive { n, pure, exponent };
    // s and p: s x s -> 0; s x p -> 1; p x p -> 0 and 2, never 1.
    let lists = candidates(&[primitive(0, true, 2.0), primitive(1, true, 0.5)], 2);
    assert_eq!(lists[0], vec![4.0, effective_exponent_factor(0, 2) * 1.0]);
    assert_eq!(lists[1], vec![2.5]);
    assert_eq!(lists[2], vec![1.0]);
    // A spherical d with itself reaches 0, 2 and 4; with an s only 2.
    let lists = candidates(&[primitive(0, true, 1.0), primitive(2, true, 1.0)], 4);
    assert_eq!(
        lists.iter().map(Vec::len).collect::<Vec<_>>(),
        [2, 0, 2, 0, 1]
    );
    // A Cartesian d carries an r^2 s part, so with an s it reaches 0 as well,
    // at the exponent of a radial power of 2.
    let lists = candidates(&[primitive(0, true, 1.0), primitive(2, false, 1.0)], 4);
    assert_eq!(
        lists.iter().map(Vec::len).collect::<Vec<_>>(),
        [3, 0, 2, 0, 1]
    );
    assert!(lists[0].contains(&(effective_exponent_factor(0, 2) * 2.0)));
    // A cap removes the lists above it and nothing below.
    let capped = candidates(&[primitive(0, true, 1.0), primitive(2, false, 1.0)], 2);
    assert_eq!(capped.len(), 3);
    assert_eq!(capped[..], lists[..3]);
}

/// The pivot sequence does not depend on the threshold, so a tighter
/// threshold selects a superset; near-duplicates are not selected twice; and
/// what is left out is represented to the threshold by what is kept.
#[test]
fn selection_is_nested_and_meets_its_threshold() {
    let exponents: Vec<f64> = (0..40).map(|k| 900.0 * 0.72_f64.powi(k)).collect();
    let mut previous: Vec<f64> = Vec::new();
    for power in 1..=9 {
        let threshold = 10.0_f64.powi(-power);
        let chosen = select(1, &exponents, threshold);
        assert!(
            previous.iter().all(|e| chosen.contains(e)),
            "the selection at {threshold:e} dropped a function a looser one kept"
        );
        assert!(chosen.len() >= previous.len());
        assert!(chosen.windows(2).all(|w| w[0] > w[1]), "descending");
        previous = chosen;
    }
    assert!(previous.len() < exponents.len(), "nothing was discarded");
    assert!(select(2, &[], 1e-7).is_empty());
    assert_eq!(select(0, &[3.0], 1e-7), [3.0]);
    // Two functions that differ in the last digits are one function.
    assert_eq!(select(0, &[3.0, 3.0 * (1.0 + 1e-9)], 1e-7).len(), 1);

    // Residual of every candidate after projection on the selected ones, by
    // an unpivoted Cholesky of the selected block.
    let threshold = 1e-5;
    let chosen = select(1, &exponents, threshold);
    let k = chosen.len();
    let mut factor = vec![0.0_f64; k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut value = coulomb_overlap(1, chosen[i], chosen[j]);
            for m in 0..j {
                value -= factor[i * k + m] * factor[j * k + m];
            }
            factor[i * k + j] = if i == j {
                value.sqrt()
            } else {
                value / factor[j * k + j]
            };
        }
    }
    for &candidate in &exponents {
        let mut residual = 1.0_f64;
        let mut solved = vec![0.0_f64; k];
        for i in 0..k {
            let mut value = coulomb_overlap(1, chosen[i], candidate);
            for m in 0..i {
                value -= factor[i * k + m] * solved[m];
            }
            solved[i] = value / factor[i * k + i];
            residual -= solved[i] * solved[i];
        }
        assert!(
            residual <= threshold * (1.0 + 1e-6) + 1e-12,
            "candidate {candidate} is left with {residual}"
        );
    }
}

/// The measurement the generator exists for, at the integral level, as the
/// threshold tightens. The sets are nested and the fit is a projection in
/// the Coulomb metric, so the summed shortfall of the diagonal integrals
/// `(ij|ij)` cannot grow and stays non-negative; that is asserted. The worst
/// single integral is held to ceilings twice what
/// `examples/autoaux_errors.rs` measured at the default threshold.
#[test]
fn the_fit_error_falls_with_the_threshold() {
    let ctx = Ctx::new();
    for (label, mol, name, ceiling) in [
        ("H2", h2(), "STO-3G", 6.0e-3),
        ("H2", h2(), "cc-pVDZ", 3.2e-3),
        ("LiH", lih(), "6-31G", 2.5e-3),
        ("H2O", water(), "STO-3G", 1.3e-3),
        ("H2O", water(), "6-31G", 5.0e-3),
    ] {
        let basis = BasisSet::build(name, &mol).expect("basis");
        let exact = exact_integrals(&basis);
        let mut last_shortfall = f64::INFINITY;
        let mut last_size = 0;
        let mut worst_at_default = f64::NAN;
        for power in [1, 3, 5, 7] {
            let generated =
                generate(&ctx, &mol, &basis, &with_threshold(10.0_f64.powi(-power))).expect("set");
            let size = generated.basis.n_functions();
            let (worst, shortfall) = fit_errors(&basis, &generated.basis, &exact);
            assert!(size >= last_size, "{label}/{name}: the set shrank");
            assert!(
                shortfall <= last_shortfall + 1e-9 && shortfall > -1e-9,
                "{label}/{name} at 1e-{power}: shortfall {shortfall:e} after {last_shortfall:e}"
            );
            last_shortfall = shortfall;
            last_size = size;
            worst_at_default = worst;
        }
        assert!(
            worst_at_default < ceiling,
            "{label}/{name}: worst fitted integral off by {worst_at_default:e} at the default \
             threshold, ceiling {ceiling:e}"
        );
    }
}

/// Against the tabulated set a Fock build would otherwise use. With a
/// polarized orbital basis (LiH, cc-pVDZ) the generated set reproduces every
/// integral better than def2-universal-JKFIT and is larger. With an
/// unpolarized one (water, 6-31G) it does not, at any threshold: products of
/// functions on two centres need auxiliary angular momentum that the
/// products on one centre of an s-and-p basis do not contain, and the
/// tabulated set carries it. The module documentation states this limit;
/// this pins it.
#[test]
fn the_generated_set_against_the_tabulated_one() {
    let ctx = Ctx::new();
    let mol = lih();
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    let exact = exact_integrals(&basis);
    let tabulated = BasisSet::build("def2-universal-JKFIT", &mol).expect("jkfit");
    let generated = generate(&ctx, &mol, &basis, &Options::default()).expect("set");
    let (worst_generated, _) = fit_errors(&basis, &generated.basis, &exact);
    let (worst_tabulated, _) = fit_errors(&basis, &tabulated, &exact);
    // Measured 3.2e-4 against 1.7e-2.
    assert!(
        worst_generated < 0.1 * worst_tabulated,
        "generated {worst_generated:e}, tabulated {worst_tabulated:e}"
    );
    assert!(generated.basis.n_functions() > tabulated.n_functions());
    assert!(generated.basis.shells.iter().all(|s| s.pure));

    let mol = water();
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let exact = exact_integrals(&basis);
    let tabulated = BasisSet::build("def2-universal-JKFIT", &mol).expect("jkfit");
    let generated = generate(&ctx, &mol, &basis, &with_threshold(1e-9)).expect("set");
    assert_eq!(generated.basis.shells.iter().map(|s| s.l).max(), Some(2));
    let (worst_generated, _) = fit_errors(&basis, &generated.basis, &exact);
    let (worst_tabulated, _) = fit_errors(&basis, &tabulated, &exact);
    // Measured 2.5e-3 against 8.0e-4.
    assert!(
        worst_generated > worst_tabulated && worst_generated > 1e-3,
        "generated {worst_generated:e}, tabulated {worst_tabulated:e}"
    );
}

/// Pruning and contraction shrink the set, and the report says by how much.
#[test]
fn pruning_and_contraction_reduce_the_set() {
    let ctx = Ctx::new();
    let mol = water();
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    let full = generate(&ctx, &mol, &basis, &Options::default()).expect("full");
    // Oxygen: d orbital shells, so products reach g; hydrogen: p, so d.
    assert_eq!(full.atoms.len(), 3);
    assert_eq!((full.atoms[0].z, full.atoms[0].l_product), (8, 4));
    assert_eq!(full.atoms[0].primitives.len(), 5);
    assert_eq!((full.atoms[1].z, full.atoms[1].l_product), (1, 2));
    assert_eq!(
        full.atoms[1],
        AtomReport {
            atom: 1,
            ..full.atoms[2].clone()
        }
    );
    for atom in &full.atoms {
        assert_eq!(atom.primitives, atom.shells);
        assert!(
            atom.primitives
                .iter()
                .zip(&atom.candidates)
                .all(|(p, c)| p <= c)
        );
    }

    // l_inc = 0: oxygen keeps max(2, 1 + 2 + 0) = 3, hydrogen max(0, 0 + 1) = 1.
    let pruned = generate(
        &ctx,
        &mol,
        &basis,
        &Options {
            l_increment: Some(0),
            ..Options::default()
        },
    )
    .expect("pruned");
    assert_eq!(
        pruned.atoms[0].primitives[..],
        full.atoms[0].primitives[..4]
    );
    assert_eq!(
        pruned.atoms[1].primitives[..],
        full.atoms[1].primitives[..2]
    );
    let capped = generate(
        &ctx,
        &mol,
        &basis,
        &Options {
            l_cap: Some(0),
            ..Options::default()
        },
    )
    .expect("capped");
    assert!(capped.basis.shells.iter().all(|s| s.l == 0));

    let large = generate(&ctx, &mol, &basis, &Options::large()).expect("large");
    let pruned_large = generate(
        &ctx,
        &mol,
        &basis,
        &Options {
            contraction: None,
            ..Options::large()
        },
    )
    .expect("uncontracted");
    for (contracted, primitive) in large.atoms.iter().zip(&pruned_large.atoms) {
        assert_eq!(contracted.primitives, primitive.primitives);
        assert!(
            contracted
                .shells
                .iter()
                .zip(&contracted.primitives)
                .all(|(s, p)| s <= p)
        );
    }
    assert!(large.basis.n_functions() < pruned_large.basis.n_functions());
    let small = generate(&ctx, &mol, &basis, &Options::small()).expect("small");
    assert!(small.basis.n_functions() < large.basis.n_functions());
    // Each contraction spans every primitive of its angular momentum.
    let oxygen_s = large.atoms[0].primitives[0];
    let first = &large.basis.shells[0];
    assert_eq!(
        (first.l, first.atom, first.exponents.len()),
        (0, 0, oxygen_s)
    );
    for shell in &large.basis.shells {
        let primitives = large.atoms[shell.atom].primitives[shell.l as usize];
        assert_eq!(shell.exponents.len(), primitives);
        assert!(shell.pure);
    }
}

/// A contracted set still fits: LiH in cc-pVDZ at the three published
/// settings, each no smaller than the one below it, the worst integral within
/// twice what `examples/autoaux_errors.rs` measured (5.7e-2, 3.8e-4, 3.8e-4).
#[test]
fn contracted_sets_fit_within_their_ceilings() {
    let ctx = Ctx::new();
    let mol = lih();
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    let exact = exact_integrals(&basis);
    let mut sizes = Vec::new();
    for (options, ceiling) in [
        (Options::small(), 1.2e-1),
        (Options::large(), 8e-4),
        (Options::very_large(), 8e-4),
    ] {
        let generated = generate(&ctx, &mol, &basis, &options).expect("set");
        let (worst, shortfall) = fit_errors(&basis, &generated.basis, &exact);
        assert!(worst < ceiling, "{options:?}: {worst:e} above {ceiling:e}");
        assert!(shortfall > -1e-9);
        sizes.push(generated.basis.n_functions());
    }
    assert!(sizes[0] < sizes[1] && sizes[1] <= sizes[2], "{sizes:?}");
}

/// The set is a function of the orbital basis and the options: not of the
/// thread count, not of the order the atom's shells are listed in, not of
/// where the molecule sits.
#[test]
fn the_set_does_not_depend_on_threads_or_shell_order() {
    let mol = water();
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    for options in [Options::default(), Options::large()] {
        let reference = generate(&Ctx::new(), &mol, &basis, &options).expect("set");
        let again = generate(&Ctx::new(), &mol, &basis, &options).expect("again");
        assert_eq!(bits(&reference.basis), bits(&again.basis));
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("pool")
            .install(|| generate(&Ctx::new(), &mol, &basis, &options).expect("one thread"));
        assert_eq!(bits(&reference.basis), bits(&one.basis), "thread count");
        assert_eq!(reference.atoms, one.atoms);
        assert_eq!(reference.basis.name, one.basis.name);
    }
    // Primitive sets: the shells reversed give the same set to the bit.
    let mut reversed = basis.clone();
    reversed.shells.reverse();
    let reference = generate(&Ctx::new(), &mol, &basis, &Options::default()).expect("set");
    let shuffled = generate(&Ctx::new(), &mol, &reversed, &Options::default()).expect("reversed");
    assert_eq!(bits(&reference.basis), bits(&shuffled.basis));
    assert_eq!(
        reference.basis.name,
        format!("autoaux(cholesky 1e-7) of {}", basis.name)
    );
}

/// What cannot be done is refused by a typed error, before any integral.
#[test]
fn unsupported_requests_are_refused() {
    let ctx = Ctx::new();
    let mol = h2();
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    for threshold in [0.0, -1e-7, 1.0, 3.0, f64::NAN, f64::INFINITY] {
        let error = generate(&ctx, &mol, &basis, &with_threshold(threshold)).expect_err("bad");
        assert_eq!(error.code(), "INVALID_INPUT", "threshold {threshold}");
    }
    for epsilon in [0.0, -1.0, f64::NAN] {
        let options = Options {
            contraction: Some(epsilon),
            ..Options::default()
        };
        let error = generate(&ctx, &mol, &basis, &options).expect_err("bad");
        assert_eq!(error.code(), "INVALID_INPUT", "epsilon {epsilon}");
    }

    // g orbital shells: the products reach l = 8, above the kernel's ceiling
    // for an auxiliary shell.
    let mut high = basis.clone();
    high.shells[0].l = 4;
    high.shells[0].pure = true;
    let error = generate(&ctx, &mol, &high, &Options::default()).expect_err("l = 8");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("l = 8"), "{error}");
    // Hydrogen with g shells and l_inc = 1 keeps max(0, 0 + 4 + 1) = 5.
    let pruned = generate(&ctx, &mol, &high, &Options::large()).expect("pruned");
    assert_eq!(pruned.basis.shells.iter().map(|s| s.l).max(), Some(5));
    let capped = generate(
        &ctx,
        &mol,
        &high,
        &Options {
            l_cap: Some(MAX_AUXILIARY_L),
            ..Options::default()
        },
    )
    .expect("capped");
    assert_eq!(
        capped.basis.shells.iter().map(|s| s.l).max(),
        Some(MAX_AUXILIARY_L)
    );
    // An orbital shell above the kernel's own ceiling is the kernel's refusal.
    let mut beyond = basis.clone();
    beyond.shells[0].l = MAX_AUXILIARY_L + 1;
    let error = generate(&ctx, &mol, &beyond, &Options::small()).expect_err("orbital");
    assert_eq!(error.code(), "UNSUPPORTED");

    let empty = BasisSet {
        shells: Vec::new(),
        name: "empty".into(),
    };
    let error = generate(&ctx, &mol, &empty, &Options::default()).expect_err("empty");
    assert_eq!(error.code(), "NUMERIC");
    let mut stray = basis.clone();
    stray.shells[0].atom = 7;
    let error = generate(&ctx, &mol, &stray, &Options::default()).expect_err("stray");
    assert_eq!(error.code(), "INVALID_INPUT");
}

/// An atom without orbital shells gets no auxiliary shells and no report;
/// the pruning ranges are the published ones.
#[test]
fn atoms_without_shells_and_the_occupied_ranges() {
    let mol = lih();
    let mut basis = BasisSet::build("STO-3G", &mol).expect("basis");
    basis.shells.retain(|s| s.atom == 1);
    let generated = generate(&Ctx::new(), &mol, &basis, &Options::default()).expect("set");
    assert_eq!(generated.atoms.len(), 1);
    assert_eq!(generated.atoms[0].atom, 1);
    assert!(generated.basis.shells.iter().all(|s| s.atom == 1));
    for (z, l) in [
        (1, 0),
        (2, 0),
        (3, 1),
        (18, 1),
        (19, 2),
        (20, 2),
        (54, 2),
        (55, 3),
        (86, 3),
    ] {
        assert_eq!(occupied_l(z), l, "Z = {z}");
    }
}

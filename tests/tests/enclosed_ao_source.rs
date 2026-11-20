//! The enclosed s-type AO integrals against two engines that owe nothing to
//! them.
//!
//! `active_subspace::gaussian::run` takes the stored exponents, contraction
//! coefficients, centres and nuclear charges of an s-only basis as exact
//! binary64 values and returns lower and upper endpoints of S, T, V and every
//! ERI. The closed-form engine and the McMurchie-Davidson engine evaluate the
//! same integrals in rounded binary64, by different algebra, with the library
//! exponential and a tabulated Boys function. On H2, HeH+, H3+, He and H4 in
//! STO-3G and 6-31G this file holds, for every integral of both engines:
//!
//! * its distance to the enclosure is within a stated engine tolerance. It is
//!   not required to lie inside: an engine value is a rounded number, and
//!   nothing makes a rounded number land between two endpoints a few units in
//!   the last place apart;
//! * the enclosure is narrow enough for that to mean something, relative to
//!   the integral for S, V and the ERIs and absolutely for T, whose elements
//!   can cancel to nothing.
//!
//! and, for the engine's arrays in the converged Hartree-Fock frame, that the
//! reported operator-norm bound covers the change of the lowest energy and of
//! the whole Fock-space operator when one integral is deliberately offset.
//!
//! What this does not establish: anything about the stored numbers themselves.
//! A basis-set file with a wrong exponent gives a tight enclosure of the wrong
//! integral, and both engines agree with it.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator, SOnlyEngine, Screening,
};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_ops::fock::ground_state_in_sector;
use qemicore_ops::jordan_wigner;
use qemicore_resource::budget::active_subspace::determinants::transformed::comparison::Source;
use qemicore_resource::budget::active_subspace::gaussian::{self, Integrals, Nucleus, Shell};
use qemicore_scf::{ScfSettings, rhf};
use qemicore_tensor::{dense::Matrix, linalg};

/// What a rounded engine integral is allowed to miss the enclosure by, as a
/// fraction of the largest entry of its block.
///
/// The Boys function is certified to 1e-14 of its value below the asymptotic
/// switch (`qemicore_ints::boys::BOYS_CERTIFICATE`) and to 2e-15 absolutely
/// above it, where the engines drop the complementary error function. Each
/// primitive term adds about ten rounded operations and the library
/// exponential, and at most 81 terms of one sign are summed here, whose
/// worst-case accumulation is 80 half-units in the last place, 9e-15. The sum
/// of those is the figure. The kinetic terms are not of one sign, which is why
/// the scale is the block's largest entry and not the entry itself.
const ENGINE_TOLERANCE: f64 = 2e-14;

/// The widest an endpoint pair may be, as a fraction of the integral for S, V
/// and the ERIs and of the block's largest entry for T. About seventy times
/// the 1.4e-13 that was measured.
const WIDTH: f64 = 1e-11;

/// What the dense eigensolver and two binary64 integral transforms are trusted
/// to, in Hartree.
const REFERENCE_TOLERANCE: f64 = 1e-10;

struct Member {
    name: &'static str,
    atoms: &'static [(&'static str, [f64; 3])],
    charge: i32,
}

/// Positions in Bohr. The four-atom member is planar and without symmetry.
const MEMBERS: &[Member] = &[
    Member {
        name: "H2",
        atoms: &[("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.4])],
        charge: 0,
    },
    Member {
        name: "HeH+",
        atoms: &[("He", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.4632])],
        charge: 1,
    },
    Member {
        name: "H3+",
        atoms: &[
            ("H", [0.0, 0.0, 0.0]),
            ("H", [1.65, 0.0, 0.0]),
            ("H", [0.825, 1.428_941_916_22, 0.0]),
        ],
        charge: 1,
    },
    Member {
        name: "He",
        atoms: &[("He", [0.3, -0.1, 0.7])],
        charge: 0,
    },
    Member {
        name: "H4",
        atoms: &[
            ("H", [0.0, 0.0, 0.0]),
            ("H", [1.43, 0.11, 0.0]),
            ("H", [1.9, 2.05, 0.0]),
            ("H", [-0.37, 2.6, 0.0]),
        ],
        charge: 0,
    },
];

const BASES: [&str; 2] = ["STO-3G", "6-31G"];

fn molecule(member: &Member) -> Molecule {
    let atoms = member
        .atoms
        .iter()
        .map(|&(symbol, [x, y, z])| Atom::new(symbol, Point::bohr(x, y, z)).expect("atom"))
        .collect();
    Molecule::new(atoms, member.charge, 1).expect("molecule")
}

fn point(p: &Point) -> [f64; 3] {
    [p.x, p.y, p.z]
}

/// The stored basis and nuclei handed to the enclosure exactly as the engines
/// read them: the shell's own exponents, coefficients and centre.
fn enclosed(ctx: &Ctx, mol: &Molecule, basis: &BasisSet) -> qemicore_common::Result<Integrals> {
    let shells: Vec<Shell<'_>> = basis
        .shells
        .iter()
        .map(|s| Shell {
            angular_momentum: s.l,
            center: point(&s.center),
            exponents: &s.exponents,
            coefficients: &s.coefficients,
        })
        .collect();
    let nuclei: Vec<Nucleus> = mol
        .atoms
        .iter()
        .map(|a| Nucleus {
            charge: f64::from(a.z),
            center: point(&a.position),
        })
        .collect();
    gaussian::run(ctx, &shells, &nuclei)
}

struct Arrays {
    overlap: Matrix<f64>,
    kinetic: Matrix<f64>,
    nuclear: Matrix<f64>,
    eri: Vec<f64>,
}

/// One engine's integrals, with screening switched off: the enclosure is of
/// the unscreened integral, and a screened zero is not a rounding of it.
fn arrays(ctx: &Ctx, engine: &dyn IntegralEngine, mol: &Molecule, basis: &BasisSet) -> Arrays {
    let one = |operator| {
        engine
            .one_electron(ctx, mol, basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    Arrays {
        overlap: one(OneElectronOperator::Overlap),
        kinetic: one(OneElectronOperator::Kinetic),
        nuclear: one(OneElectronOperator::NuclearAttraction),
        eri: engine
            .eri_dense(ctx, basis, Screening { threshold: 0.0 }, Derivative::Value)
            .expect("eri"),
    }
}

/// How far a value sits outside `[lo, hi]`; zero inside.
fn outside(value: f64, lo: f64, hi: f64) -> f64 {
    (lo - value).max(value - hi).max(0.0)
}

/// The largest miss of one block as a fraction of its largest entry.
fn miss(values: &[f64], lower: &[f64], upper: &[f64]) -> f64 {
    assert_eq!(values.len(), lower.len());
    let scale = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(scale > 0.0, "an empty block checks nothing");
    values
        .iter()
        .zip(lower.iter().zip(upper))
        .fold(0.0_f64, |m, (&v, (&lo, &hi))| m.max(outside(v, lo, hi)))
        / scale
}

/// The largest miss and the largest width of one block, each as a fraction of
/// the scale the constants above name, and how many values sit outside their
/// endpoints at all. `relative` selects the entry itself as the width's scale;
/// otherwise it is the block's largest entry.
fn block(
    what: &str,
    values: &[f64],
    lower: &[f64],
    upper: &[f64],
    relative: bool,
) -> (f64, f64, usize) {
    let scale = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let miss = miss(values, lower, upper);
    let (mut width, mut beyond) = (0.0_f64, 0_usize);
    for ((&value, &lo), &hi) in values.iter().zip(lower).zip(upper) {
        assert!(lo <= hi && lo.is_finite() && hi.is_finite(), "{what}");
        beyond += usize::from(outside(value, lo, hi) > 0.0);
        let against = if relative { value.abs() } else { scale };
        // Every integral here is far above binary64's smallest: a relative
        // width against a vanishing entry would be a division by nothing.
        assert!(
            against > 1e-9,
            "{what}: entry {value:e} has no relative width"
        );
        width = width.max((hi - lo) / against);
    }
    assert!(
        miss <= ENGINE_TOLERANCE,
        "{what}: an engine value misses the enclosure by {miss:e} of the block"
    );
    assert!(width < WIDTH, "{what}: width {width:e}");
    (miss, width, beyond)
}

#[test]
fn both_engines_sit_within_tolerance_of_narrow_enclosures() {
    let ctx = Ctx::new();
    let (mut worst_miss, mut worst_width) = (0.0_f64, 0.0_f64);
    let (mut outside_count, mut checked) = (0_usize, 0_usize);
    let mut widest = String::new();
    for member in MEMBERS {
        let mol = molecule(member);
        for name in BASES {
            let basis = BasisSet::build(name, &mol).expect("basis");
            let v = enclosed(&ctx, &mol, &basis).expect("enclosure");
            let e = v.evidence();
            assert_eq!(e.ao_functions(), basis.n_functions());
            assert_eq!(e.nuclei(), mol.atoms.len());
            let engines: [(&str, &dyn IntegralEngine); 2] = [
                ("closed-form", &SOnlyEngine::new()),
                ("McMurchie-Davidson", &MdEngine::new()),
            ];
            for (label, engine) in engines {
                let a = arrays(&ctx, engine, &mol, &basis);
                let what = |part: &str| format!("{} {name} {label} {part}", member.name);
                let blocks = [
                    block(
                        &what("S"),
                        a.overlap.as_slice(),
                        v.overlap().0.as_slice(),
                        v.overlap().1.as_slice(),
                        true,
                    ),
                    block(
                        &what("T"),
                        a.kinetic.as_slice(),
                        v.kinetic().0.as_slice(),
                        v.kinetic().1.as_slice(),
                        false,
                    ),
                    block(
                        &what("V"),
                        a.nuclear.as_slice(),
                        v.nuclear().0.as_slice(),
                        v.nuclear().1.as_slice(),
                        true,
                    ),
                    block(&what("ERI"), &a.eri, v.repulsion().0, v.repulsion().1, true),
                ];
                for ((miss, width, beyond), part) in blocks.into_iter().zip(["S", "T", "V", "ERI"])
                {
                    worst_miss = worst_miss.max(miss);
                    if width > worst_width {
                        worst_width = width;
                        widest = what(part);
                    }
                    outside_count += beyond;
                    checked += 1;
                }
            }
            // The reported widths are the largest endpoint differences.
            let span =
                |lo: &[f64], hi: &[f64]| lo.iter().zip(hi).fold(0.0_f64, |m, (l, h)| m.max(h - l));
            assert!(
                e.overlap_width_upper() >= span(v.overlap().0.as_slice(), v.overlap().1.as_slice())
            );
            assert!(
                e.kinetic_width_upper_ha()
                    >= span(v.kinetic().0.as_slice(), v.kinetic().1.as_slice())
            );
            assert!(
                e.nuclear_width_upper_ha()
                    >= span(v.nuclear().0.as_slice(), v.nuclear().1.as_slice())
            );
            assert!(e.repulsion_width_upper_ha() >= span(v.repulsion().0, v.repulsion().1));
            assert!(e.repulsion_width_upper_ha() > 0.0 && e.repulsion_width_upper_ha() < 1e-11);
        }
    }
    println!(
        "largest engine miss {worst_miss:.3e} of a block (allowed {ENGINE_TOLERANCE:e}); \
         largest width {worst_width:.3e} in {widest} (allowed {WIDTH:e}); \
         {outside_count} engine integrals outside their endpoints in {checked} blocks"
    );
    assert_eq!(checked, MEMBERS.len() * BASES.len() * 2 * 4);
}

/// The check above discriminates: the engine's integrals for a nucleus moved
/// by a billionth of a Bohr are far outside the tolerance of the enclosure of
/// the unmoved one.
#[test]
fn a_nucleus_displaced_by_a_billionth_of_a_bohr_is_outside_the_tolerance() {
    let ctx = Ctx::new();
    let mol = molecule(&MEMBERS[0]);
    let moved = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H"),
            Atom::new("H", Point::bohr(0.0, 0.0, 1.4 + 1e-9)).expect("H"),
        ],
        0,
        1,
    )
    .expect("moved");
    for name in BASES {
        let v = enclosed(&ctx, &mol, &BasisSet::build(name, &mol).expect("basis")).expect("v");
        let basis = BasisSet::build(name, &moved).expect("basis");
        for engine in [&SOnlyEngine::new() as &dyn IntegralEngine, &MdEngine::new()] {
            let a = arrays(&ctx, engine, &moved, &basis);
            let misses = [
                miss(
                    a.overlap.as_slice(),
                    v.overlap().0.as_slice(),
                    v.overlap().1.as_slice(),
                ),
                miss(
                    a.kinetic.as_slice(),
                    v.kinetic().0.as_slice(),
                    v.kinetic().1.as_slice(),
                ),
                miss(
                    a.nuclear.as_slice(),
                    v.nuclear().0.as_slice(),
                    v.nuclear().1.as_slice(),
                ),
                miss(&a.eri, v.repulsion().0, v.repulsion().1),
            ];
            for found in misses {
                assert!(found > 1e3 * ENGINE_TOLERANCE, "{name}: {found:e}");
            }
        }
    }
}

/// `Cᵀ h C` and the four-index transform, in plain binary64.
fn transformed(h: &Matrix<f64>, eri: &[f64], c: &Matrix<f64>) -> (Matrix<f64>, Vec<f64>) {
    let (a, n) = (c.rows(), c.cols());
    let one = c
        .transpose()
        .matmul(h)
        .and_then(|m| m.matmul(c))
        .expect("h");
    let mut current = eri.to_vec();
    let mut dims = [a; 4];
    for axis in 0..4 {
        let stride: usize = dims[axis + 1..].iter().product();
        let outer: usize = dims[..axis].iter().product();
        let mut next = vec![0.0; outer * n * stride];
        for o in 0..outer {
            for p in 0..n {
                for t in 0..stride {
                    let mut sum = 0.0;
                    for mu in 0..a {
                        sum += current[(o * a + mu) * stride + t] * c.get(mu, p);
                    }
                    next[(o * n + p) * stride + t] = sum;
                }
            }
        }
        dims[axis] = n;
        current = next;
    }
    (one, current)
}

/// The lowest closed-shell energy and the dense Fock-space matrix of the
/// operator that reads the frame as orthonormal, by another crate.
fn spectrum(
    ctx: &Ctx,
    h: &Matrix<f64>,
    eri: &[f64],
    c: &Matrix<f64>,
    electrons: usize,
) -> (f64, Matrix<f64>) {
    let (one, two) = transformed(h, eri, c);
    let mapped = jordan_wigner::hamiltonian(&one, &two).expect("jw");
    let (energy, _) = ground_state_in_sector(ctx, &mapped, electrons, 0).expect("ground state");
    (energy, mapped.to_matrix().expect("dense operator"))
}

#[test]
fn the_source_discrepancy_bound_covers_a_deliberate_offset() {
    let ctx = Ctx::new();
    for (member, name) in [
        (&MEMBERS[0], "STO-3G"),
        (&MEMBERS[1], "6-31G"),
        (&MEMBERS[2], "STO-3G"),
    ] {
        let mol = molecule(member);
        let basis = BasisSet::build(name, &mol).expect("basis");
        let engine = MdEngine::new();
        let a = arrays(&ctx, &engine, &mol, &basis);
        let h = a.kinetic.axpy(1.0, &a.nuclear).expect("h");
        let scf = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).expect("rhf");
        let c = &scf.coefficients;
        let v = enclosed(&ctx, &mol, &basis).expect("enclosure");
        let evidence = |h: &Matrix<f64>, eri: &[f64]| {
            let source = Source {
                one_body: h,
                two_body: eri,
                coefficients: c,
            };
            v.discrepancy(&ctx, &a.overlap, source)
                .expect("discrepancy")
        };
        // The engine's own arrays: nothing but rounding and endpoint width.
        let quiet = evidence(&h, &a.eri);
        assert!(quiet.operator_norm_upper_ha() > 0.0 && quiet.operator_norm_upper_ha() < 1e-9);
        assert!(quiet.overlap_maximum_upper() < 1e-12 && quiet.overlap_weighted_upper() < 1e-10);
        let term = quiet.term();
        assert_eq!(term.kind, TermKind::Numeric);
        assert_eq!(term.basis, ConfidenceBasis::Bound);
        assert_eq!(
            term.minus.to_bits(),
            quiet.operator_norm_upper_ha().to_bits()
        );
        // A symmetric offset on one AO pair of h and on one ERI orbit.
        let offset = 1.0 / 1_048_576.0;
        let mut shifted = h.clone();
        let last = h.rows() - 1;
        for (p, q) in [(0, last), (last, 0)] {
            shifted.set(p, q, h.get(p, q) + offset);
        }
        let mut repelled = a.eri.clone();
        repelled[0] -= 3.0 * offset;
        let loud = evidence(&shifted, &repelled);
        assert!(loud.one_body_maximum_upper_ha() >= offset);
        assert!(loud.two_body_maximum_upper_ha() >= 3.0 * offset);
        let electrons = mol.atoms.iter().map(|a| a.z as usize).sum::<usize>()
            - usize::try_from(member.charge).expect("cation or neutral");
        let (e0, dense0) = spectrum(&ctx, &h, &a.eri, c, electrons);
        let (e1, dense1) = spectrum(&ctx, &shifted, &repelled, c, electrons);
        // Both operators are within their own bound of the stored-basis one.
        let bound = loud.operator_norm_upper_ha() + quiet.operator_norm_upper_ha();
        let shift = (e1 - e0).abs();
        let norm = linalg::eigh(&ctx, &dense1.axpy(-1.0, &dense0).expect("difference"))
            .expect("difference spectrum")
            .0
            .iter()
            .fold(0.0_f64, |m, x| m.max(x.abs()));
        assert!(shift > 1e-8, "{}: the offset moves nothing", member.name);
        assert!(shift <= norm + REFERENCE_TOLERANCE);
        assert!(
            norm <= bound + REFERENCE_TOLERANCE,
            "{} {name}: operator difference {norm:e} above the bound {bound:e}",
            member.name
        );
        println!(
            "{} {name}: accurate arrays bound {:.3e} Ha; offset energy shift {shift:.3e}, \
             operator norm {norm:.3e}, bound {bound:.3e} ({:.1} times the norm)",
            member.name,
            quiet.operator_norm_upper_ha(),
            bound / norm
        );
    }
}

#[test]
fn a_basis_with_a_p_shell_is_refused_by_name() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("Li", Point::bohr(0.0, 0.0, 0.0)).expect("Li"),
            Atom::new("H", Point::bohr(0.0, 0.0, 3.0)).expect("H"),
        ],
        0,
        1,
    )
    .expect("LiH");
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    assert!(basis.shells.iter().any(|s| s.l == 1));
    let error = enclosed(&ctx, &mol, &basis).expect_err("p shell");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(
        error.to_string().contains("angular momentum l = 1"),
        "{error}"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn the_same_endpoints_at_one_two_and_eight_workers() {
    let mol = molecule(&MEMBERS[4]);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let bits = || {
        let v = enclosed(&Ctx::new(), &mol, &basis).expect("enclosure");
        let mut all = Vec::new();
        for (lo, hi) in [v.overlap(), v.kinetic(), v.nuclear()] {
            all.extend(
                lo.as_slice()
                    .iter()
                    .chain(hi.as_slice())
                    .map(|x| x.to_bits()),
            );
        }
        all.extend(
            v.repulsion()
                .0
                .iter()
                .chain(v.repulsion().1)
                .map(|x| x.to_bits()),
        );
        all
    };
    let expected = bits();
    assert_eq!(expected.len(), 6 * 64 + 2 * 4096);
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .expect("pool");
        assert_eq!(pool.install(bits), expected, "{workers} workers");
    }
}

#[test]
fn capabilities_name_the_native_scope_and_claim_no_job_binding() {
    let caps = qemicore_workflow::capabilities::capabilities_document().expect("capabilities");
    let entry = &caps["resource_budget"]["native_ao_source_enclosure"];
    assert_eq!(entry["method"], gaussian::METHOD);
    assert_eq!(
        entry["api"],
        "qemicore_resource::budget::active_subspace::gaussian::run"
    );
    assert_eq!(entry["job_binding"], false);
    assert_eq!(entry["physical_accuracy_certified"], false);
    assert_eq!(entry["max_ao"], gaussian::MAX_AO);
    assert_eq!(
        entry["max_primitives_per_function"],
        gaussian::MAX_PRIMITIVES
    );
    assert_eq!(entry["max_nuclei"], gaussian::MAX_NUCLEI);
    let scope = entry["scope"].as_str().expect("scope");
    assert!(scope.contains("no job field reaches it") && scope.contains("from no job"));
    let unsupported = entry["unsupported"].as_array().expect("unsupported");
    assert!(unsupported.iter().any(|v| v == "p and higher shells"));
}

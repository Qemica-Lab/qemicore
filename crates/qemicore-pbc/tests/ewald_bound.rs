//! The bulk Ewald truncation bound must bound: against published lattice
//! constants, converged sums and brute-force recomputation of the omitted terms.
use qemicore_common::{
    ctx::Ctx,
    units::{Charge, Energy, Length},
};
use qemicore_pbc::{
    Crystal, Lattice, Site,
    ewald::{self, Calculation, ChargePolicy, Settings, TruncationBound},
};
use qemicore_tensor::special::erfc;
use std::f64::consts::TAU;

fn cell(v: [[f64; 3]; 3]) -> Lattice {
    Lattice::new(v.map(|r| r.map(Length::bohr))).unwrap()
}
fn cube() -> Lattice {
    cell([[2., 0., 0.], [0., 2., 0.], [0., 0., 2.]])
}
fn crystal(lattice: Lattice, p: &[[f64; 3]], periodic: [bool; 3]) -> Crystal {
    Crystal::new(
        &Ctx::new(),
        lattice,
        periodic,
        p.iter()
            .map(|&fractional| Site { z: 1, fractional })
            .collect(),
    )
    .unwrap()
}
fn controls(width: f64, real: f64, reciprocal: f64, policy: ChargePolicy) -> Settings {
    Settings {
        screening_length: Length::bohr(width),
        real_cutoff: Length::bohr(real),
        reciprocal_cutoff: Energy::hartree(reciprocal),
        charge_policy: policy,
        max_real_trials: 100_000_000,
        max_reciprocal_trials: 100_000_000,
    }
}
fn charges(q: &[f64]) -> Vec<Charge> {
    q.iter().copied().map(Charge::elementary).collect()
}
fn run(c: &Crystal, q: &[f64], s: Settings) -> Calculation {
    ewald::compute(&Ctx::new(), c, &charges(q), s).unwrap()
}
fn energy(r: &Calculation) -> f64 {
    r.components().total.as_hartree()
}
fn bound(c: &Crystal, q: &[f64], s: Settings) -> TruncationBound {
    ewald::truncation_bound(&Ctx::new(), c, &charges(q), s).unwrap()
}

/// One reference system: crystal, charges, policy and its exact energy.
struct Member {
    name: &'static str,
    crystal: Crystal,
    q: Vec<f64>,
    policy: ChargePolicy,
    exact: f64,
}

// Published references, as in `tests/ewald.rs`: the NaCl and CsCl Madelung
// constants of PTP 113 (2005) 327, doi:10.1143/PTP.113.327, and the cubic
// one-component-plasma energy of Phys. Rev. C 85, 015807 (ten digits).
fn members() -> Vec<Member> {
    let mut p = Vec::new();
    let mut q = Vec::new();
    for x in 0..2 {
        for y in 0..2 {
            for z in 0..2 {
                p.push([x, y, z].map(|n| f64::from(n) / 2.));
                q.push(if (x + y + z) % 2 == 0 { 1. } else { -1. });
            }
        }
    }
    vec![
        Member {
            name: "NaCl",
            crystal: crystal(cube(), &p, [true; 3]),
            q,
            policy: ChargePolicy::RequireNeutral,
            exact: -4. * 1.747_564_594_633_182_2,
        },
        Member {
            name: "CsCl",
            crystal: crystal(cube(), &[[0.; 3], [0.5; 3]], [true; 3]),
            q: vec![1., -1.],
            policy: ChargePolicy::RequireNeutral,
            exact: -1.762_674_773_070_988_4 / 3.0_f64.sqrt(),
        },
        Member {
            name: "plasma",
            crystal: crystal(cube(), &[[0.37, 0.21, 0.13]], [true; 3]),
            q: vec![1.],
            policy: ChargePolicy::UniformBackground,
            exact: -2.837_297_479 / 4.,
        },
    ]
}

// Uncertainty of the references above as used here: ten published plasma
// digits, and the 2e-10 to which the converged sums reproduce all three.
const REFERENCE: f64 = 3e-10;

fn triclinic() -> (Lattice, Vec<[f64; 3]>, Vec<f64>) {
    (
        cell([[4., 0., 0.], [1.1, 3.7, 0.], [0.4, 0.7, 4.3]]),
        vec![
            [0.125, 0.25, 0.375],
            [0.63, 0.42, 0.31],
            [0.29, 0.83, 0.71],
            [0.81, 0.07, 0.56],
            [0.44, 0.61, 0.93],
        ],
        vec![1., -0.5, -0.5, 0.75, -0.75],
    )
}

// A rung's energy difference from the references is asserted strictly when its
// bound is at least this many times the reference uncertainty. Below that the
// difference is limited by the digits of the reference and by rounding of the
// retained sums, which the bound does not cover, so the reference uncertainty
// is allowed on the other side instead. The brute-force omitted terms have no
// such limit and are asserted, with margin, on every rung.
const STRICT: f64 = 1e3;
// An energy difference from the published value counts as resolved, for the
// looseness figures only, from this size.
const RESOLVED: f64 = 1e-8;

// Not vacuous, and how loose. `looseness` holds, for each rung of one member
// with a resolved error, the bound over that error and the omitted reciprocal
// terms at their largest magnitude over their actual sum. Measured, the bound
// exceeds the resolved error by 6.9 to 730 for the plasma (median 18), by 16 to
// 1.4e4 for CsCl (median 38, one rung of 44 above 1e3) and by 43 to 2.4e7 for
// NaCl (median 280, 14 rungs of 46 above 1e3). The plasma has one charge: every
// omitted term has the same sign and every structure factor full magnitude. In
// these salt cells the structure factor vanishes for half of the reciprocal
// vectors (CsCl) and for seven in eight (NaCl), which the bound cannot know: on
// the loosest rung of each salt the omitted reciprocal terms taken at their
// largest magnitude are 580 (CsCl) and 1.5e5 (NaCl) times what they actually
// sum to, and for the plasma the two are the same number.
fn assert_looseness(name: &str, mut looseness: Vec<(f64, f64)>) {
    looseness.sort_by(|x, y| x.0.total_cmp(&y.0));
    let count = looseness.len();
    let (loosest, typical, hidden) = match name {
        "plasma" => (1e3, 50., 1.),
        "CsCl" => (1e5, 100., 500.),
        _ => (1e8, 1e3, 1e5),
    };
    assert!(count >= 40, "{name}: {count} resolved rungs");
    assert!(looseness[0].0 >= 4., "{name}: {looseness:?}");
    assert!(
        looseness[count - 1].0 <= loosest && looseness[count / 2].0 <= typical,
        "{name}: {looseness:?}"
    );
    let cancelled = looseness[count - 1].1;
    assert!(cancelled >= hidden, "{name}: {cancelled}");
    if name == "plasma" {
        assert!((cancelled - 1.).abs() < 1e-9, "{cancelled}");
    }
}

#[test]
fn bound_holds_on_every_rung_against_published_and_converged_references() {
    let reals = [1.5, 2.5, 4.0, 6.0];
    let reciprocals = [2., 8., 30., 80.];
    for member in members() {
        let lattice = *member.crystal.lattice();
        let sites: Vec<[f64; 3]> = member
            .crystal
            .sites()
            .iter()
            .map(|site| site.fractional)
            .collect();
        // Converged sums at two screening lengths agree with each other and
        // with the published value far below every strictly asserted bound.
        let tight = [(1.0, 9., 200.), (1.2, 11., 250.)].map(|(width, real, reciprocal)| {
            energy(&run(
                &member.crystal,
                &member.q,
                controls(width, real, reciprocal, member.policy),
            ))
        });
        assert!((tight[0] - tight[1]).abs() < 1e-10, "{}", member.name);
        assert!(
            (tight[0] - member.exact).abs() < REFERENCE,
            "{}",
            member.name
        );
        let (mut strict, mut on_sphere) = (0, 0);
        // (bound / resolved error, omitted reciprocal terms at their largest
        // magnitude / as they are), one entry per rung with a resolved error.
        let mut looseness: Vec<(f64, f64)> = Vec::new();
        for width in [0.6, 1.0, 1.5] {
            // What a cutoff omits depends on that cutoff and the screening
            // length only, so it is recomputed once per cutoff, not per rung.
            let lost_real = reals.map(|real| omitted_real(lattice, &sites, &member.q, width, real));
            let lost_reciprocal = reciprocals.map(|reciprocal| {
                omitted_reciprocal(lattice, &sites, &member.q, width, reciprocal)
            });
            for (real, lost_real) in reals.into_iter().zip(lost_real) {
                for (reciprocal, lost_reciprocal) in reciprocals.into_iter().zip(lost_reciprocal) {
                    let s = controls(width, real, reciprocal, member.policy);
                    let calculation = run(&member.crystal, &member.q, s);
                    let b = calculation.truncation_bound().expect("bulk bound");
                    assert_eq!(b, bound(&member.crystal, &member.q, s));
                    let total = b.total.as_hartree();
                    let at = format!(
                        "{} width={width} real={real} reciprocal={reciprocal}",
                        member.name
                    );
                    for reference in [member.exact, tight[0], tight[1]] {
                        let error = (energy(&calculation) - reference).abs();
                        if total >= STRICT * REFERENCE {
                            assert!(error + REFERENCE <= total, "{at}: {error:e} > {total:e}");
                            // Observed margin, not part of the theorem: no rung
                            // of this ladder comes within a factor of four.
                            assert!(4. * error <= total, "{at}: {error:e} vs {total:e}");
                        } else {
                            assert!(error <= total + REFERENCE, "{at}: {error:e} > {total:e}");
                        }
                    }
                    strict += usize::from(total >= STRICT * REFERENCE);
                    // Resolved: thirty times the uncertainty of the reference.
                    let resolved = (energy(&calculation) - member.exact).abs();
                    if resolved >= RESOLVED {
                        looseness.push((
                            total / resolved,
                            lost_reciprocal.worst / lost_reciprocal.actual,
                        ));
                    }
                    // Every rung, converged or not. The recomputed omitted terms
                    // are what the truncated sum lacks: adding them back gives
                    // the published energy, up to the terms on a cutoff sphere,
                    // which rounding may have put on either side of it.
                    let edge = lost_real.edge + lost_reciprocal.edge;
                    let lost = lost_real.actual + lost_reciprocal.actual;
                    let restored = energy(&calculation) + lost;
                    assert!(
                        (restored - member.exact).abs() <= REFERENCE + edge,
                        "{at}: {restored} {} {edge:e}",
                        member.exact
                    );
                    on_sphere += usize::from(edge > 0.);
                    // Each part of the bound lies above its omitted terms taken
                    // at their largest magnitude, those on the sphere included.
                    // These sums hold to relative precision, so the comparison
                    // is as sharp at 1e-40 Hartree as at 1e-2. The factor of
                    // four is the margin observed on this ladder (the smallest
                    // ratios are 6.9 reciprocal and 6.5 real), not the theorem.
                    let (real_worst, reciprocal_worst) = (
                        lost_real.worst + lost_real.edge,
                        lost_reciprocal.worst + lost_reciprocal.edge,
                    );
                    assert!(lost_real.actual.abs() <= lost_real.worst, "{at}");
                    assert!(lost_reciprocal.actual <= lost_reciprocal.worst, "{at}");
                    assert!(
                        real_worst > 0. && 4. * real_worst <= b.real.as_hartree(),
                        "{at}: {real_worst:e} vs {:e}",
                        b.real.as_hartree()
                    );
                    assert!(
                        reciprocal_worst > 0. && 4. * reciprocal_worst <= b.reciprocal.as_hartree(),
                        "{at}: {reciprocal_worst:e} vs {:e}",
                        b.reciprocal.as_hartree()
                    );
                    // Hence the truncation error itself, in exact arithmetic
                    // and whichever way the sphere terms fell.
                    assert!(4. * (lost.abs() + edge) <= total, "{at}");
                }
            }
        }
        assert!(strict >= 40, "{}: {strict} of 48 rungs strict", member.name);
        assert_looseness(member.name, looseness);
        // The cube of edge 2 has lattice vectors of length exactly 4 and 6, so
        // the ladder does exercise terms on a cutoff sphere.
        assert!(on_sphere >= 8, "{}: {on_sphere}", member.name);
        // Where both cutoffs are converged the bound falls far below the
        // resolution of the sum itself. What remains is rounding, outside it.
        let converged = run(
            &member.crystal,
            &member.q,
            controls(1.0, 9., 200., member.policy),
        );
        assert!(converged.truncation_bound().unwrap().total.as_hartree() < 1e-30);
    }
}

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}
// Half-width of an index box reaching `x` lattice steps, with one to spare.
fn steps(x: f64) -> i32 {
    assert!((0.0..1e4).contains(&x), "{x}");
    #[allow(clippy::cast_possible_truncation)] // Checked small and nonnegative.
    let whole = x.ceil() as i32;
    whole + 1
}

// Relative half-width of the shell around a cutoff sphere inside which a term
// counts as on the sphere. Rounding of the distance decides whether the finite
// sum retained such a term, so the reference claims neither and reports it
// separately. Far above f64 rounding of a distance in these well-conditioned
// cells, far below the 1e-6 radius margin with which the bound covers it.
const ON_SPHERE: f64 = 1e-9;

/// Brute-force recomputation of what one cutoff omits, sharing nothing with the
/// code under test but the native erfc. Every sum is over terms of one sign or
/// is dominated by its first shell, so each holds to relative precision however
/// small it is: unlike a difference of two energies it resolves an omitted
/// energy of 1e-40 Hartree as well as one of 1e-2.
#[derive(Debug, Clone, Copy, Default)]
struct Lost {
    /// Terms beyond the sphere as they enter the energy: signed charge products
    /// in real space, actual structure factors in reciprocal space.
    actual: f64,
    /// The same terms at their largest magnitude: every charge product positive,
    /// or the squared sum of charge magnitudes in place of the structure factor.
    worst: f64,
    /// Largest-magnitude sum of the terms on the sphere to within `ON_SPHERE`.
    edge: f64,
}

impl Lost {
    fn add(&mut self, radius: f64, cutoff: f64, actual: f64, worst: f64) {
        if radius > cutoff * (1. + ON_SPHERE) {
            self.actual += actual;
            self.worst += worst;
        } else if radius >= cutoff * (1. - ON_SPHERE) {
            self.edge += worst;
        }
    }
}

// Omitted real-space pair terms of a general cell.
fn omitted_real(lattice: Lattice, p: &[[f64; 3]], q: &[f64], width: f64, cutoff: f64) -> Lost {
    let a = lattice.vectors_bohr();
    let b = lattice.reciprocal_vectors();
    let mut lost = Lost::default();
    // Beyond cutoff + 6 widths the kernel is below erfc(6) = 2e-17 of its
    // value at the cutoff.
    let reach = cutoff + 6. * width;
    let images = b.map(|g| steps(reach * norm(g) / TAU));
    for i in 0..q.len() {
        for j in 0..q.len() {
            for x in -images[0]..=images[0] {
                for y in -images[1]..=images[1] {
                    for z in -images[2]..=images[2] {
                        let f: [f64; 3] =
                            std::array::from_fn(|k| p[i][k] - p[j][k] + f64::from([x, y, z][k]));
                        let r: [f64; 3] = std::array::from_fn(|axis| {
                            f[0] * a[0][axis] + f[1] * a[1][axis] + f[2] * a[2][axis]
                        });
                        let distance = norm(r);
                        if distance < cutoff * (1. - ON_SPHERE) || distance > reach {
                            continue;
                        }
                        let term = 0.5 * erfc(distance / width) / distance;
                        let pair = q[i] * q[j];
                        lost.add(distance, cutoff, pair * term, pair.abs() * term);
                    }
                }
            }
        }
    }
    lost
}

// Omitted reciprocal terms of a general cell; `cutoff` is the kinetic energy.
fn omitted_reciprocal(
    lattice: Lattice,
    p: &[[f64; 3]],
    q: &[f64],
    width: f64,
    cutoff: f64,
) -> Lost {
    let a = lattice.vectors_bohr();
    let b = lattice.reciprocal_vectors();
    let mut lost = Lost::default();
    // At G^2 = K^2 + (13 / width)^2 the Gaussian is e^{-42.25} = 5e-19 of its
    // value on the cutoff sphere of radius K.
    let limit = (2. * cutoff).sqrt();
    let reach = limit.hypot(13. / width);
    let modes = a.map(|v| steps(reach * norm(v) / TAU));
    let magnitude: f64 = q.iter().map(|x| x.abs()).sum();
    for x in -modes[0]..=modes[0] {
        for y in -modes[1]..=modes[1] {
            for z in -modes[2]..=modes[2] {
                let n = [x, y, z].map(f64::from);
                let g: [f64; 3] = std::array::from_fn(|axis| {
                    n[0] * b[0][axis] + n[1] * b[1][axis] + n[2] * b[2][axis]
                });
                let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
                if g2.sqrt() < limit * (1. - ON_SPHERE) {
                    continue;
                }
                let (mut re, mut im) = (0., 0.);
                for (site, charge) in p.iter().zip(q) {
                    let phase = TAU * (n[0] * site[0] + n[1] * site[1] + n[2] * site[2]);
                    re += charge * phase.cos();
                    im += charge * phase.sin();
                }
                let kernel = TAU / lattice.volume_bohr3() * (-0.25 * width * width * g2).exp() / g2;
                lost.add(
                    g2.sqrt(),
                    limit,
                    kernel * (re * re + im * im),
                    kernel * magnitude * magnitude,
                );
            }
        }
    }
    lost
}

#[test]
fn each_part_bounds_the_brute_force_omitted_terms_of_a_triclinic_five_site_cell() {
    let (lattice, p, q) = triclinic();
    let c = crystal(lattice, &p, [true; 3]);
    let policy = ChargePolicy::RequireNeutral;
    let tight = [(1.0, 11., 250.), (1.2, 13., 250.)].map(|(width, real, reciprocal)| {
        energy(&run(&c, &q, controls(width, real, reciprocal, policy)))
    });
    assert!((tight[0] - tight[1]).abs() < 1e-11, "{tight:?}");
    for (width, real, reciprocal) in [
        (0.7, 2.0, 6.),
        (0.7, 3.5, 25.),
        (1.0, 2.5, 3.),
        (1.0, 4.0, 10.),
        (1.0, 6.0, 20.),
        (1.4, 3.0, 2.),
        (1.4, 5.5, 6.),
        (1.4, 8.0, 12.),
    ] {
        let s = controls(width, real, reciprocal, policy);
        let at = format!("width={width} real={real} reciprocal={reciprocal}");
        let calculation = run(&c, &q, s);
        let b = bound(&c, &q, s);
        let lost_real = omitted_real(lattice, &p, &q, width, real);
        let lost_reciprocal = omitted_reciprocal(lattice, &p, &q, width, reciprocal);
        // Only multiples of the first lattice vector, of length exactly 4, lie
        // on a cutoff sphere, on the two rungs that cut at 4 and 8; no
        // reciprocal vector does.
        let edge = lost_real.edge;
        assert_eq!(edge > 0., [4.0_f64, 8.].contains(&real), "{at}");
        assert_eq!(lost_reciprocal.edge.to_bits(), 0.0_f64.to_bits(), "{at}");
        // The recomputed omitted terms are exactly what the truncated sum lacks,
        // so they are an independent decomposition of its error (up to the
        // terms on the sphere, which rounding may put on either side).
        let restored = energy(&calculation) + lost_real.actual + lost_reciprocal.actual;
        assert!(
            (restored - tight[0]).abs() < 1e-10 + edge,
            "{at}: {restored} {}",
            tight[0]
        );
        // Each part of the bound lies above the corresponding omitted terms
        // taken at their largest magnitude, which is what the derivation bounds.
        assert!(lost_real.actual.abs() <= lost_real.worst);
        assert!(lost_real.worst + edge <= b.real.as_hartree(), "{at}");
        assert!(lost_reciprocal.actual <= lost_reciprocal.worst);
        assert!(lost_reciprocal.worst <= b.reciprocal.as_hartree(), "{at}");
        // And not vacuously: within stated factors of those magnitudes, and
        // of the actual error of this cell, on every rung of this ladder. The
        // real factor is the larger because the cell diagonal exceeds the
        // cutoff on the first rung.
        assert!(b.real.as_hartree() <= 5e3 * lost_real.worst, "{at}");
        assert!(
            b.reciprocal.as_hartree() <= 30. * lost_reciprocal.worst,
            "{at}"
        );
        let error = (energy(&calculation) - tight[0]).abs();
        assert!(error + 1e-10 <= b.total.as_hartree(), "{at}: {error:e}");
        assert!(b.total.as_hartree() <= 100. * error, "{at}: {error:e}");
        assert_eq!(
            b.total.as_hartree().to_bits(),
            (b.real.as_hartree() + b.reciprocal.as_hartree()).to_bits()
        );
    }
}

// counts[m]: number of integer triples with i^2 + j^2 + k^2 = m, for m up to
// reach^2. Integer arithmetic only, so a simple cubic lattice sum over millions
// of points costs one kernel evaluation per shell.
fn shell_counts(reach: i32) -> Vec<f64> {
    let top = usize::try_from(reach * reach).unwrap();
    let mut counts = vec![0.0_f64; top + 1];
    // One octant: a triple with z nonzero entries stands for its 2^z sign choices.
    for i in 0..=reach {
        for j in 0..=reach {
            for k in 0..=reach {
                let m = usize::try_from(i * i + j * j + k * k).unwrap();
                if m <= top {
                    let nonzero = [i, j, k].iter().filter(|&&n| n != 0).count();
                    counts[m] += [1., 2., 4., 8.][nonzero];
                }
            }
        }
    }
    counts
}

// What the cutoff at `radius` omits of sum over nonzero n of term(step |n|) on
// a simple cubic lattice of spacing `step`, complete out to `reach`. Smallest
// terms first.
fn cubic_tail(step: f64, radius: f64, reach: f64, term: impl Fn(f64) -> f64) -> Lost {
    let mut lost = Lost::default();
    for (m, count) in shell_counts(steps(reach / step)).iter().enumerate().rev() {
        #[allow(clippy::cast_precision_loss)] // Shell indices are far below 2^53.
        let length = step * (m as f64).sqrt();
        if m > 0 && *count > 0. && length <= reach {
            lost.add(length, radius, count * term(length), count * term(length));
        }
    }
    lost
}

#[test]
fn each_part_is_within_a_factor_of_1_6_of_the_omitted_sum_where_the_comparison_is_sharp() {
    // One unit charge in a cube with a uniform background. Every omitted term
    // is positive and every structure factor has full magnitude, so the sum of
    // charge magnitudes loses nothing. When the cell diagonal is also far below
    // the scale on which the kernel varies at the cutoff, the comparison of the
    // lattice sum with an integral is nearly an equality. What is left is the
    // closed erfc bound, at most 1.2534, the Gaussian-tail inequalities and
    // the cutoff shell. The bound must then lie above the brute-force omitted
    // sum and within a small stated factor of it. The ladders above leave a
    // factor of six or more on the low side; here each part as a whole,
    // prefactor included, is held to 1.47 times the omitted sum inside a window
    // of 1 to 1.6, so a part scaled by less than 0.68 or by more than 1.09
    // fails. That window alone would pass a single term wrong by a factor of
    // two; the terms and the prefactors are held to a few per cent, one at a
    // time, by the quadrature unit tests of `ewald/bound.rs`.
    let site = [[0.37, 0.21, 0.13]];
    let policy = ChargePolicy::UniformBackground;
    // Published cubic one-component-plasma energy for edge L, as in `members`.
    let exact = |edge: f64| -2.837_297_479 / (2. * edge);

    // Real part: edge 0.04 Bohr against a screening length of 1 and a cutoff of
    // 2.003 (the nearest lattice vectors, of squared index 2507 and 2508, are
    // 1e-4 of the radius away on either side). About 33 million lattice points
    // lie between the cutoff and the reach of the reference.
    let (edge, width, cutoff) = (0.04, 1.0, 2.003);
    let c = crystal(
        cell([[edge, 0., 0.], [0., edge, 0.], [0., 0., edge]]),
        &site,
        [true; 3],
    );
    let s = controls(width, cutoff, 2., policy);
    let lost = cubic_tail(edge, cutoff, cutoff + 6. * width, |r| {
        0.5 * erfc(r / width) / r
    });
    assert_eq!(lost.edge.to_bits(), 0.0_f64.to_bits());
    // The reciprocal sum of this cell is empty and omits nothing f64 can hold
    // (the shortest vector has width * G / 2 = 78.5), so the omitted real terms
    // alone restore the published energy. Its ten digits are 6e-9 here, and the
    // retained sums cancel from 2.5e4.
    let restored = energy(&run(&c, &[1.], s)) + lost.actual;
    assert!((restored - exact(edge)).abs() < 2e-8, "{restored}");
    let part = bound(&c, &[1.], s).real.as_hartree();
    assert!(lost.worst > 100., "{:e}", lost.worst);
    assert!(lost.worst <= part, "{:e} > {part:e}", lost.worst);
    assert!(part <= 1.6 * lost.worst, "{part:e} vs {:e}", lost.worst);

    // Reciprocal part: edge 48 Bohr, so the reciprocal spacing is 0.13 against
    // a cutoff sphere of radius 2 (2 Hartree) and a Gaussian of width 2.
    let (edge, width, cutoff) = (48., 1.0, 2.);
    let c = crystal(
        cell([[edge, 0., 0.], [0., edge, 0.], [0., 0., edge]]),
        &site,
        [true; 3],
    );
    let s = controls(width, 6., cutoff, policy);
    let limit = (2.0_f64 * cutoff).sqrt();
    let lost = cubic_tail(TAU / edge, limit, limit.hypot(13. / width), |g| {
        TAU / edge.powi(3) * (-0.25 * width * width * g * g).exp() / (g * g)
    });
    assert_eq!(lost.edge.to_bits(), 0.0_f64.to_bits());
    // No image lies within the real cutoff, and erfc(48) is zero in f64: the
    // omitted reciprocal terms alone restore the published energy.
    let restored = energy(&run(&c, &[1.], s)) + lost.actual;
    assert!((restored - exact(edge)).abs() < REFERENCE, "{restored}");
    let part = bound(&c, &[1.], s).reciprocal.as_hartree();
    assert!(lost.worst > 0.05, "{:e}", lost.worst);
    assert!(lost.worst <= part, "{:e} > {part:e}", lost.worst);
    assert!(part <= 1.6 * lost.worst, "{part:e} vs {:e}", lost.worst);
}

#[test]
fn bound_falls_with_each_cutoff_and_scales_with_charge_and_length() {
    let (lattice, p, q) = triclinic();
    let c = crystal(lattice, &p, [true; 3]);
    let policy = ChargePolicy::RequireNeutral;
    let part = |width: f64, real: f64, reciprocal: f64| {
        bound(&c, &q, controls(width, real, reciprocal, policy))
    };
    for width in [0.7, 1.0, 1.6] {
        // The real part depends on the real cutoff only, the reciprocal part on
        // the reciprocal cutoff only, and each falls strictly as its cutoff
        // grows. The real ladder starts at one screening length: below about
        // half of one the real part is not monotone, and no such claim is made.
        let mut previous = f64::INFINITY;
        for step in 0..60 {
            let real = width * (1. + 0.15 * f64::from(step));
            let b = part(width, real, 7.);
            assert_eq!(b.reciprocal, part(width, 2. * real, 7.).reciprocal);
            assert!(b.real.as_hartree() < previous, "width={width} real={real}");
            previous = b.real.as_hartree();
        }
        let mut previous = f64::INFINITY;
        for step in 0..40 {
            let reciprocal = 0.05 * 1.25_f64.powi(step);
            let b = part(width, 5., reciprocal);
            assert_eq!(b.real, part(width, 5., 3. * reciprocal).real);
            assert!(
                b.reciprocal.as_hartree() < previous,
                "width={width} {reciprocal}"
            );
            previous = b.reciprocal.as_hartree();
        }
    }
    let s = controls(1.1, 4., 9., policy);
    let base = bound(&c, &q, s);
    let relative = |x: f64, y: f64| (x - y).abs() <= 1e-12 * y.abs();
    // Charge squared, whatever the signs.
    let scaled = bound(&c, &q.iter().map(|x| -3. * x).collect::<Vec<_>>(), s);
    assert!(relative(
        scaled.real.as_hartree(),
        9. * base.real.as_hartree()
    ));
    assert!(relative(
        scaled.reciprocal.as_hartree(),
        9. * base.reciprocal.as_hartree()
    ));
    assert!(relative(
        scaled.total.as_hartree(),
        9. * base.total.as_hartree()
    ));
    // Site order.
    let (mut reversed_p, mut reversed_q) = (p.clone(), q.clone());
    reversed_p.reverse();
    reversed_q.reverse();
    let permuted = bound(&crystal(lattice, &reversed_p, [true; 3]), &reversed_q, s);
    assert!(relative(
        permuted.total.as_hartree(),
        base.total.as_hartree()
    ));
    // Site positions do not enter at all: only the lattice and the magnitudes.
    let moved: Vec<[f64; 3]> = p.iter().map(|f| f.map(|x| (x + 0.37) % 1.)).collect();
    assert_eq!(bound(&crystal(lattice, &moved, [true; 3]), &q, s), base);
    // An energy: all lengths doubled, cutoff energy quartered, halves it.
    let doubled = cell(lattice.vectors_bohr().map(|v| v.map(|x| 2. * x)));
    let wide = bound(
        &crystal(doubled, &p, [true; 3]),
        &q,
        controls(2.2, 8., 2.25, policy),
    );
    assert!(relative(
        2. * wide.real.as_hartree(),
        base.real.as_hartree()
    ));
    assert!(relative(
        2. * wide.reciprocal.as_hartree(),
        base.reciprocal.as_hartree()
    ));
    // The background policy changes a closed-form term, not what is omitted.
    assert_eq!(
        bound(
            &c,
            &q,
            controls(1.1, 4., 9., ChargePolicy::UniformBackground)
        ),
        base
    );
    // No charge, nothing omitted: exactly zero, not the underflow floor.
    let none = bound(&c, &[0.; 5], s);
    assert_eq!(none.total.as_hartree().to_bits(), 0.0_f64.to_bits());
    assert_eq!(none.method, ewald::BOUND_METHOD);
    // A part that underflows is reported as the smallest positive normal
    // number, never as zero.
    let far = bound(&c, &q, controls(1.0, 40., 9., policy));
    assert_eq!(far.real.as_hartree().to_bits(), f64::MIN_POSITIVE.to_bits());
    assert!(far.total.as_hartree() > 0.);
}

#[test]
fn bound_is_deterministic_and_stays_out_of_the_result_document() {
    let ctx = Ctx::new();
    let (lattice, p, q) = triclinic();
    let c = crystal(lattice, &p, [true; 3]);
    let s = controls(1.0, 5., 14., ChargePolicy::RequireNeutral);
    let expected = bound(&c, &q, s);
    for n in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap();
        let (direct, carried) =
            pool.install(|| (bound(&c, &q, s), run(&c, &q, s).truncation_bound()));
        for b in [direct, carried.unwrap()] {
            assert_eq!(
                b.total.as_hartree().to_bits(),
                expected.total.as_hartree().to_bits()
            );
            assert_eq!(
                b.real.as_hartree().to_bits(),
                expected.real.as_hartree().to_bits()
            );
            assert_eq!(
                b.reciprocal.as_hartree().to_bits(),
                expected.reciprocal.as_hartree().to_bits()
            );
        }
    }
    // The bound travels beside the document. The `ewald/0.1` text and identity
    // are those of the sum alone (their field order is pinned in `ewald.rs`).
    let calculation = run(&c, &q, s);
    let json = calculation.to_json(&ctx).unwrap();
    assert!(!json.contains("truncation") && !json.contains(ewald::BOUND_METHOD));
    let value: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(
        qemicore_common::hash::content_hash(&value, "ewald/0.1").unwrap(),
        calculation.content_hash(&ctx).unwrap()
    );
    // Its own serialization names the method and carries explicit units.
    let text = serde_json::to_string(&expected).unwrap();
    assert!(
        text.starts_with(r#"{"method":"native-ewald-cell-comparison-bound-v1","real_hartree":"#)
    );
    assert!(text.contains("\"reciprocal_hartree\":") && text.contains("\"total_hartree\":"));
    // Evaluating it reserves nothing that outlives the call and is cancellable.
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        ewald::truncation_bound(&ctx, &c, &charges(&q), s)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}

#[test]
fn slab_wire_unresolved_cells_and_invalid_inputs_get_no_bound() {
    let ctx = Ctx::new();
    let neutral = ChargePolicy::RequireNeutral;
    let pair = charges(&[1., -1.]);
    // The slab sum is computed, and carries no bound: the bulk derivation does
    // not apply to it, and the refusal says so by name.
    let sheet = crystal(
        cell([[2., 0., 0.], [0., 2., 0.], [0., 0., 9.]]),
        &[[0., 0., 0.5], [0.5, 0.5, 0.5]],
        [true, true, false],
    );
    let s = controls(1.0, 8., 40., neutral);
    let slab = ewald::compute(&ctx, &sheet, &pair, s).unwrap();
    assert_eq!(slab.boundary(), ewald::Boundary::Slab);
    assert!(slab.truncation_bound().is_none());
    let refusal = ewald::truncation_bound(&ctx, &sheet, &pair, s).unwrap_err();
    assert_eq!(refusal.code(), "UNSUPPORTED");
    let text = refusal.to_string();
    assert!(
        text.contains("2d_vacuum") && text.contains("3d_tin_foil"),
        "{text}"
    );
    // The completed slab sum keeps that reason, word for word.
    let reason = slab.truncation_bound_refusal().expect("slab reason");
    assert!(text.ends_with(reason), "{text} / {reason}");
    // The same sites declared fully periodic do get one, and then no reason.
    let bulk = crystal(
        cell([[2., 0., 0.], [0., 2., 0.], [0., 0., 9.]]),
        &[[0., 0., 0.5], [0.5, 0.5, 0.5]],
        [true; 3],
    );
    let bounded = ewald::compute(&ctx, &bulk, &pair, s).unwrap();
    assert!(bounded.truncation_bound().is_some());
    assert!(bounded.truncation_bound_refusal().is_none());
    // A wire is refused by name as the slab is, an isolated cell by the
    // boundary refusal of the sum itself.
    for flags in [[true, false, false], [false; 3]] {
        let wire = crystal(cube(), &[[0.; 3], [0.5; 3]], flags);
        let text = ewald::truncation_bound(&ctx, &wire, &pair, s)
            .unwrap_err()
            .to_string();
        assert!(text.contains("wire"), "{text}");
    }
    // Every refusal of the sum's own validation comes first and unchanged.
    let salt = crystal(cube(), &[[0.; 3], [0.5; 3]], [true; 3]);
    for (q, s) in [
        (charges(&[1., -0.5]), s),
        (charges(&[1.]), s),
        (
            pair.clone(),
            Settings {
                max_real_trials: 1,
                ..s
            },
        ),
        (pair.clone(), controls(0., 8., 40., neutral)),
    ] {
        assert_eq!(
            ewald::truncation_bound(&ctx, &salt, &q, s)
                .unwrap_err()
                .to_string(),
            ewald::work_plan(&ctx, &salt, &q, s)
                .unwrap_err()
                .to_string()
        );
    }
    // A nearly coplanar cell (unit-direction determinant 1e-4) does not resolve
    // which lattice points lie inside a cutoff sphere to the bound's radius
    // margin. The sum is still defined; the bound is refused, not loosened.
    let flat = crystal(
        cell([[1., 0., 0.], [1., 1e-4, 0.], [0., 0., 1.]]),
        &[[0.; 3], [0.5; 3]],
        [true; 3],
    );
    let open = Settings {
        max_real_trials: u64::MAX,
        max_reciprocal_trials: u64::MAX,
        ..controls(1.0, 1., 2., neutral)
    };
    ewald::work_plan(&ctx, &flat, &pair, open).unwrap();
    let refusal = ewald::truncation_bound(&ctx, &flat, &pair, open).unwrap_err();
    assert_eq!(refusal.code(), "UNSUPPORTED");
    assert!(refusal.to_string().contains("truncation bound refused"));
    // A moderately skewed cell is within the margin.
    let skew = crystal(
        cell([[1., 0., 0.], [1., 0.05, 0.], [0., 0., 1.]]),
        &[[0.; 3], [0.5; 3]],
        [true; 3],
    );
    assert!(ewald::truncation_bound(&ctx, &skew, &pair, open).is_ok());
    // So does a real cutoff eight orders below the cell size: the completed sum
    // then reports no bound instead of one it cannot stand behind.
    let large = crystal(
        cell([[100., 0., 0.], [0., 100., 0.], [0., 0., 100.]]),
        &[[0.; 3], [0.5; 3]],
        [true; 3],
    );
    let tiny = controls(1.0, 1e-6, 0.01, neutral);
    let refusal = ewald::truncation_bound(&ctx, &large, &pair, tiny).unwrap_err();
    assert!(refusal.to_string().contains("truncation bound refused"));
    let summed = ewald::compute(&ctx, &large, &pair, tiny).unwrap();
    assert!(summed.truncation_bound().is_none());
    assert!(summed.components().total.as_hartree().is_finite());
    // It says why, with the text of the refusal above, and that text is not
    // the slab one: a refused bulk bound is distinguishable from no derivation.
    let reason = summed.truncation_bound_refusal().expect("bulk reason");
    assert!(reason.starts_with("energy truncation bound refused:"));
    assert!(refusal.to_string().ends_with(reason), "{refusal}");
    assert_ne!(Some(reason), slab.truncation_bound_refusal());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn accepted_skew_cell_classifies_lattice_points_within_the_radius_margin() {
    // The bound subtracts a 1e-6 radius margin so that a lattice point which
    // rounding put on the wrong side of a cutoff sphere is still covered, and
    // refuses a cell too ill-conditioned for that margin. Here the accepted
    // side of that refusal is checked: for a cell just inside the threshold,
    // the terms the sums actually retained are counted against a recount in a
    // well-conditioned basis of the same lattice at the two margin radii.
    //
    // Rows (1,0,0), (1,d,0), (0,0,1) span the same lattice as the orthogonal
    // rows (1,0,0), (0,d,0), (0,0,1): the second minus the first is (0,d,0).
    // The refusal sets in where 3 (|a||b||c|/V)^2 exceeds 1e-6 / (256 eps),
    // which for this family is d below 4.13e-4.
    let ctx = Ctx::new();
    let p = [[0.1, 0.2, 0.3], [0.47, 0.83, 0.12]];
    let pair = charges(&[1., -1.]);
    let skew = |d: f64| {
        crystal(
            cell([[1., 0., 0.], [1., d, 0.], [0., 0., 1.]]),
            &p,
            [true; 3],
        )
    };
    let refused = controls(1.0, 0.1, 5000., ChargePolicy::RequireNeutral);
    let text = ewald::truncation_bound(&ctx, &skew(4.0e-4), &pair, refused)
        .unwrap_err()
        .to_string();
    assert!(text.contains("truncation bound refused"), "{text}");
    // Generic radii first, then both cutoff spheres through lattice points:
    // 200 steps of 5e-4 along the short direction, and reciprocal vectors of
    // index length 5 (3-4-5 triples included) under a cutoff of (10 pi)^2 / 2.
    for (d, radius, kinetic) in [
        (4.2e-4, 0.1, 5000.),
        (5.0e-4, 0.1, 50. * std::f64::consts::PI.powi(2)),
    ] {
        let s = controls(1.0, radius, kinetic, ChargePolicy::RequireNeutral);
        let c = skew(d);
        assert!(ewald::truncation_bound(&ctx, &c, &pair, s).is_ok(), "{d}");
        let calculation = ewald::compute(&ctx, &c, &pair, s).unwrap();
        assert!(calculation.truncation_bound().is_some());
        let work = calculation.work();
        // Cartesian separation of the two sites: fractional (f0, f1, f2) in
        // the skew rows is (f0 + f1, f1 d, f2).
        let f: [f64; 3] = std::array::from_fn(|k| p[0][k] - p[1][k]);
        let delta = [f[0] + f[1], f[1] * d, f[2]];
        // Retained real terms as the sum counts them: every nonzero lattice
        // vector within the radius once for each of the two self pairs, and
        // every image of the unlike pair once.
        let real_terms = |r: f64| {
            let reach = i64::from(steps(r / d));
            let mut count = 0_u64;
            for i in -3..=3_i64 {
                for j in -reach..=reach {
                    for k in -3..=3_i64 {
                        #[allow(clippy::cast_precision_loss)] // Small indices.
                        let v = [i as f64, j as f64 * d, k as f64];
                        if (i, j, k) != (0, 0, 0) && norm(v) <= r {
                            count += 2;
                        }
                        if norm(std::array::from_fn(|axis| delta[axis] + v[axis])) <= r {
                            count += 1;
                        }
                    }
                }
            }
            count
        };
        // Nonzero reciprocal vectors 2 pi (i, j/d, k) within the sphere.
        let limit = (2.0_f64 * kinetic).sqrt();
        let reciprocal_vectors = |k: f64| {
            let reach = i64::from(steps(k / TAU));
            let mut count = 0_u64;
            for i in -reach..=reach {
                for j in -1..=1_i64 {
                    for l in -reach..=reach {
                        #[allow(clippy::cast_precision_loss)] // Small indices.
                        let g = [TAU * i as f64, TAU * j as f64 / d, TAU * l as f64];
                        if (i, j, l) != (0, 0, 0) && norm(g) <= k {
                            count += 1;
                        }
                    }
                }
            }
            count
        };
        let margin = 1e-6;
        let (inner, outer) = (
            real_terms(radius * (1. - margin)),
            real_terms(radius * (1. + margin)),
        );
        assert!(
            inner <= work.real_terms && work.real_terms <= outer,
            "d={d}: {} outside {inner}..={outer}",
            work.real_terms
        );
        // The bracket is tight: hundreds of terms, at most four in the shell.
        assert!(inner >= 700 && outer - inner <= 4, "d={d}: {inner} {outer}");
        let (inner, outer) = (
            reciprocal_vectors(limit * (1. - margin)),
            reciprocal_vectors(limit * (1. + margin)),
        );
        assert!(
            inner <= work.reciprocal_vectors && work.reciprocal_vectors <= outer,
            "d={d}: {} outside {inner}..={outer}",
            work.reciprocal_vectors
        );
        assert!(inner >= 60 && outer - inner <= 12, "d={d}: {inner} {outer}");
    }
}

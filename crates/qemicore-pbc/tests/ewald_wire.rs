//! Native one-dimensional (wire) Ewald sums against independent references: the
//! exact Madelung constant of the alternating chain, brute-force image sums over
//! whole neutral cells with their stated convergence laws, and the logarithmic
//! interaction of distant line charges.
use qemicore_common::{
    ctx::Ctx,
    hash::content_hash,
    units::{Charge, Energy, Length},
};
use qemicore_mol::Point;
use qemicore_pbc::{
    Crystal, Lattice, Site,
    ewald::{self, Boundary, Calculation, ChargePolicy, Settings},
};

const WIRE: [bool; 3] = [true, false, false];

fn cell(v: [[f64; 3]; 3]) -> Lattice {
    Lattice::new(v.map(|r| r.map(Length::bohr))).unwrap()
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
fn settings() -> Settings {
    Settings {
        screening_length: Length::bohr(1.),
        real_cutoff: Length::bohr(9.),
        reciprocal_cutoff: Energy::hartree(200.),
        charge_policy: ChargePolicy::RequireNeutral,
        max_real_trials: 10_000_000,
        max_reciprocal_trials: 10_000_000,
    }
}
/// Converged controls at a given screening length: nine screening lengths in
/// real space and (k s/2)^2 up to 40 in reciprocal space.
fn converged(width: f64) -> Settings {
    Settings {
        screening_length: Length::bohr(width),
        real_cutoff: Length::bohr(9. * width),
        reciprocal_cutoff: Energy::hartree(80. / (width * width)),
        ..settings()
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
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} != {b} (tol {tol})");
}
fn close_forces(a: &[[f64; 3]], b: &[[f64; 3]], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().flatten().zip(b.iter().flatten()) {
        close(*a, *b, tol);
    }
}
fn fractional(lattice: &Lattice, cartesian: &[[f64; 3]]) -> Vec<[f64; 3]> {
    cartesian
        .iter()
        .map(|r| lattice.fractional(Point::bohr(r[0], r[1], r[2])).unwrap())
        .collect()
}
fn cartesian(lattice: &Lattice, p: &[[f64; 3]]) -> Vec<[f64; 3]> {
    p.iter()
        .map(|&f| {
            let r = lattice.cartesian(f).unwrap();
            [r.x, r.y, r.z]
        })
        .collect()
}
/// Period 3 Bohr along x, with both open vectors leaning along the axis.
fn frame() -> Lattice {
    cell([[3., 0., 0.], [0.4, 3.7, 0.], [0.6, 0.7, 4.3]])
}
/// Four sites off any common axis, with a dipole both along and across the wire.
fn irregular() -> (Lattice, Vec<[f64; 3]>, Vec<f64>) {
    let lattice = frame();
    let r = [
        [0.2, 0.1, -0.3],
        [1.4, 0.9, 0.5],
        [2.3, -0.7, 0.2],
        [0.9, -0.4, 1.1],
    ];
    (lattice, fractional(&lattice, &r), vec![1., -1., 0.5, -0.5])
}

/// Compensated accumulator for the long brute-force reference sums.
#[derive(Default, Clone, Copy)]
struct Neumaier {
    sum: f64,
    carry: f64,
}
impl Neumaier {
    fn add(&mut self, x: f64) {
        let t = self.sum + x;
        self.carry += if self.sum.abs() >= x.abs() {
            (self.sum - t) + x
        } else {
            (x - t) + self.sum
        };
        self.sum = t;
    }
    fn value(self) -> f64 {
        self.sum + self.carry
    }
}

/// Bare Coulomb energy and forces of one cell with the `cells` whole image
/// cells on either side of it along the periodic vector `a`. No screening, no
/// reciprocal space, no special function: an implementation-independent
/// reference.
///
/// Convergence condition. Summed cell by cell, a neutral cell interacts with
/// its n-th image at least as weakly as dipole-dipole, |n|^-3, and there are
/// only two images at each distance, so the one-dimensional image sum converges
/// absolutely for every neutral cell and has no shape-dependent term. With a
/// dipole the error of stopping at N cells is c/N^2 (1 + O(1/N)). With zero
/// dipole the leading interaction is quadrupole-quadrupole, |n|^-5: the
/// dipole-quadrupole term |n|^-4 is odd in n and cancels between +n and -n, so
/// the error is c/N^4 (1 + O(1/N)). The forces follow the same two laws.
/// Charges are grouped by cell; a sharp cutoff on pair distances would cut
/// cells apart and does not converge this way. A cell with a net charge has no
/// sum at all: its energy grows like ln N.
fn direct(a: [f64; 3], r: &[[f64; 3]], q: &[f64], cells: i32) -> (f64, Vec<[f64; 3]>) {
    let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let mut total = Neumaier::default();
    let mut force = vec![[Neumaier::default(); 3]; q.len()];
    for n in -cells..=cells {
        let shift = a.map(|x| f64::from(n) * x);
        let mut cell_energy = 0.;
        for i in 0..q.len() {
            let mut pull = [0.; 3];
            for j in 0..q.len() {
                if n == 0 && i == j {
                    continue;
                }
                let d: [f64; 3] = std::array::from_fn(|k| r[i][k] - r[j][k] + shift[k]);
                let distance = norm(d);
                cell_energy += 0.5 * q[i] * q[j] / distance;
                for k in 0..3 {
                    pull[k] += q[i] * q[j] * d[k] / distance.powi(3);
                }
            }
            for k in 0..3 {
                force[i][k].add(pull[k]);
            }
        }
        total.add(cell_energy);
    }
    (
        total.value(),
        force.iter().map(|f| f.map(Neumaier::value)).collect(),
    )
}

/// Limit of two image sums of N and 2N cells whose error falls like N^-order.
fn extrapolate(
    near: &(f64, Vec<[f64; 3]>),
    far: &(f64, Vec<[f64; 3]>),
    order: i32,
) -> (f64, f64, Vec<[f64; 3]>) {
    let weight = 1. / (2.0_f64.powi(order) - 1.);
    let tail = (far.0 - near.0) * weight;
    let forces = far
        .1
        .iter()
        .zip(&near.1)
        .map(|(f, n)| std::array::from_fn(|k| f[k] + (f[k] - n[k]) * weight))
        .collect();
    (far.0 + tail, tail, forces)
}

#[test]
fn alternating_chain_madelung_constant_fixes_pair_factors_and_signs() {
    // Unit charges of alternating sign one Bohr apart on a line: the potential
    // at a site is the sum of 2 (-1)^n / n = -2 ln 2, the Madelung constant of
    // the linear chain, so the two-site cell has energy -2 ln 2.
    let madelung = 2. * 2.0_f64.ln();
    // Two-site cell along x; the open vectors are oblique on purpose.
    let straight = crystal(
        cell([[2., 0., 0.], [0.3, 5., 0.], [-0.2, 0.4, 7.]]),
        &[[0.1, 0.3, 0.2], [0.6, 0.3, 0.2]],
        WIRE,
    );
    // The same chain with the periodic vector listed second and pointing
    // along no Cartesian axis.
    let oblique = crystal(
        cell([[0.3, 4., 0.2], [1.2, 0., 1.6], [5., 0.1, 0.]]),
        &[[0.2, 0., 0.1], [0.2, 0.5, 0.1]],
        [false, true, false],
    );
    // A doubled four-site cell with the periodic vector listed last.
    let doubled = crystal(
        cell([[0., 6., 0.], [0., 0.5, 6.], [4., 0., 0.]]),
        &[[0., 0., 0.], [0., 0., 0.25], [0., 0., 0.5], [0., 0., 0.75]],
        [false, false, true],
    );
    // From a screening length one hundredth of the period, where the
    // reciprocal part runs over two hundred wavevectors and almost all of the
    // energy is the difference of the reciprocal and self terms, to one longer
    // than the period, where the real sum carries it. Thinner still follows.
    for width in [0.02, 0.1, 0.5, 1., 2.5] {
        let s = converged(width);
        // The two large terms cancel to this energy, so their rounding scales
        // with the self energy 2/(s sqrt(pi)).
        let tol = 2e-14 * (1. + 1. / width);
        for chain in [&straight, &oblique] {
            let a = run(chain, &[1., -1.], s);
            close(energy(&a), -madelung, tol);
            assert!(a.forces().iter().flatten().all(|f| f.abs() < 2e-12));
            close(a.components().background.as_hartree(), 0., 0.);
        }
        let b = run(&doubled, &[1., -1., 1., -1.], s);
        close(energy(&b), -2. * madelung, 2. * tol);
        assert!(b.forces().iter().flatten().all(|f| f.abs() < 2e-12));
    }
    // Far into the regime of a screening length well below the period: one
    // thousandth and one ten-thousandth of it, where the first kernel argument
    // is 1e-5 and 1e-7, the reciprocal part runs over two and twenty thousand
    // wavevectors, and the energy is what is left of two terms of 560 and 5600
    // Hartree. The energy tolerance is the same law as above. The axial force
    // terms carry the wavevector, up to sqrt(160)/s, and their sines at the
    // half period are rounding errors rather than zeros, so the force that
    // should vanish is a rounding of size 1/s^2: 1e-16/s^2 is allowed.
    for (width, vectors) in [(0.002, 4026), (0.0002, 40262)] {
        let a = run(&straight, &[1., -1.], converged(width));
        assert_eq!(a.work().reciprocal_vectors, vectors);
        assert_eq!(a.work().real_terms, 0);
        close(energy(&a), -madelung, 2e-14 * (1. + 1. / width));
        assert!(a.components().reciprocal.as_hartree() > 1. / width);
        let allowed = 1e-16 / (width * width);
        assert!(a.forces().iter().flatten().all(|f| f.abs() < allowed));
    }
    // The weight moves between the terms as stated.
    let fine = run(&straight, &[1., -1.], converged(0.02));
    let coarse = run(&straight, &[1., -1.], converged(2.5));
    assert!(fine.components().real.as_hartree().abs() < 1e-12);
    assert!(fine.components().reciprocal.as_hartree() > 50.);
    assert!(coarse.components().reciprocal.as_hartree().abs() < 1e-5);
    assert!(coarse.components().real.as_hartree() < -0.9);
}

#[test]
fn dipolar_cell_matches_brute_force_image_sum_at_long_and_short_screening() {
    let (lattice, p, q) = irregular();
    let r = cartesian(&lattice, &p);
    let a = lattice.vectors_bohr()[0];
    let dipole: [f64; 3] = std::array::from_fn(|k| (0..4).map(|i| q[i] * r[i][k]).sum());
    assert!(dipole[0].abs() > 0.3 && dipole[1].abs() > 0.3);
    // The N^-2 law stated on `direct`: doubling N removes three quarters of
    // the truncation error. Gates were fixed from that law before the
    // comparison, not fitted to it.
    let (limit, tail, forces) = extrapolate(&direct(a, &r, &q, 2000), &direct(a, &r, &q, 4000), 2);
    assert!(tail.abs() < 1e-8 && tail.abs() > 1e-10, "tail {tail}");
    // A third of the period, and a fortieth of it: the ordinary regime in
    // which the first kernel argument is far below one.
    for width in [1., 0.075] {
        let wire = run(&crystal(lattice, &p, WIRE), &q, converged(width));
        close(energy(&wire), limit - tail, 2. * tail.abs());
        close(energy(&wire), limit, 0.05 * tail.abs() + 1e-11);
        close_forces(wire.forces(), &forces, 2e-11);
        for axis in 0..3 {
            close(wire.forces().iter().map(|f| f[axis]).sum(), 0., 5e-12);
        }
    }
}

#[test]
fn thin_screening_off_the_axis_matches_brute_force_image_sum() {
    // The chain above reaches a screening length far below the period only
    // with every site on one axis, where the second kernel argument is zero.
    // Here the dipolar cell is summed at 1/1500 and 1/5000 of the period: the
    // first kernel argument starts at 4e-6 and 4e-7, the second is the squared
    // distance of a pair across the axis in screening lengths, between 2e4 and
    // 1e7, and the low wavevectors still carry energy between such pairs. The
    // reference and the gates are those of the dipolar test above.
    let (lattice, p, q) = irregular();
    let r = cartesian(&lattice, &p);
    let a = lattice.vectors_bohr()[0];
    let (limit, tail, forces) = extrapolate(&direct(a, &r, &q, 2000), &direct(a, &r, &q, 4000), 2);
    assert!(tail.abs() < 1e-8 && tail.abs() > 1e-10, "tail {tail}");
    let mut across = Vec::new();
    for i in 0..4 {
        for j in 0..i {
            across.push((r[i][1] - r[j][1]).hypot(r[i][2] - r[j][2]));
        }
    }
    for (width, vectors) in [(0.002, 6038), (0.0006, 20130)] {
        for rho in &across {
            let y = (rho / width).powi(2);
            assert!((2e4..1e7).contains(&y), "{y}");
        }
        let wire = run(&crystal(lattice, &p, WIRE), &q, converged(width));
        assert_eq!(wire.work().reciprocal_vectors, vectors);
        assert_eq!(wire.work().real_terms, 0);
        // What is left of a reciprocal and a self term of 705 and 2350 Hartree.
        assert!(wire.components().reciprocal.as_hartree() > 1.4 / width);
        close(energy(&wire), limit - tail, 2. * tail.abs());
        close(energy(&wire), limit, 0.05 * tail.abs() + 1e-11);
        close_forces(wire.forces(), &forces, 2e-11);
        for axis in 0..3 {
            close(wire.forces().iter().map(|f| f[axis]).sum(), 0., 5e-12);
        }
    }
}

#[test]
fn zero_dipole_cell_matches_brute_force_image_sum_with_its_faster_law() {
    // Alternating charges on the corners of a non-planar parallelogram: zero
    // dipole, nonzero quadrupole, and pairs at four distinct offsets from the
    // axis of each other.
    let r = [
        [0.5, 0.4, 0.0],
        [2.3, 1.1, 0.9],
        [3.0, 3.3, 0.3],
        [1.2, 2.6, -0.6],
    ];
    let q = [1., -1., 1., -1.];
    let dipole: [f64; 3] = std::array::from_fn(|k| (0..4).map(|i| q[i] * r[i][k]).sum());
    assert!(dipole.iter().all(|m| m.abs() <= 1e-15), "{dipole:?}");
    let lattice = frame();
    let a = lattice.vectors_bohr()[0];
    let wire = run(
        &crystal(lattice, &fractional(&lattice, &r), WIRE),
        &q,
        settings(),
    );
    // The N^-4 law stated on `direct`: doubling N removes fifteen sixteenths
    // of the truncation error.
    let near = direct(a, &r, &q, 100);
    let far = direct(a, &r, &q, 200);
    let (limit, tail, forces) = extrapolate(&near, &far, 4);
    assert!(tail.abs() < 1e-8 && tail.abs() > 1e-11, "tail {tail}");
    close(energy(&wire), far.0, 2. * tail.abs());
    close(energy(&wire), limit, 0.05 * tail.abs() + 1e-11);
    close_forces(wire.forces(), &forces, 2e-11);
    // Were the error to fall like N^-2 instead, the same two sums would put
    // the limit five times further from the last sum than it is.
    let wrong = extrapolate(&near, &far, 2).0;
    assert!((energy(&wire) - wrong).abs() > 3. * tail.abs());
}

#[test]
fn distant_opposite_charges_attract_as_line_charges_and_open_coordinates_are_never_wrapped() {
    // Opposite unit charges 8 and 10 Bohr apart across a wire of period 2 are
    // far beyond their axial structure (e^{-2 pi 8/2} ~ 1e-11), so each sees
    // the other as a line of charge 1/L per Bohr: the potential is
    // -(2/L) ln(rho), the energy grows by (2/L) ln(10/8), and the force on
    // each is 2/(L rho) towards the other. This is the k = 0 term alone, at
    // arguments where the kernel has vanished. The separations are whole open
    // lattice vectors: such sites are distinct, not a collision.
    let stacked = |layers: f64| {
        let c = crystal(
            cell([[2., 0., 0.], [0., 2., 0.], [0., 0., 2.]]),
            &[[0.; 3], [0., 0., layers]],
            WIRE,
        );
        run(&c, &[1., -1.], settings())
    };
    let (near, far) = (stacked(4.), stacked(5.));
    close(energy(&far) - energy(&near), 1.25_f64.ln(), 2e-10);
    for (pair, rho) in [(&near, 8.), (&far, 10.)] {
        close(pair.forces()[0][2], 1. / rho, 2e-10);
        close(pair.forces()[1][2], -1. / rho, 2e-10);
        assert!(
            pair.forces()
                .iter()
                .all(|f| f[0].abs() < 1e-10 && f[1].abs() < 1e-10)
        );
    }
    // One whole open lattice vector is a physical displacement for a wire,
    // along either open vector, whereas the bulk sum of the same cell cannot
    // see it.
    let (l, p, q) = irregular();
    let a = run(&crystal(l, &p, WIRE), &q, settings());
    let bulk = run(&crystal(l, &p, [true; 3]), &q, settings());
    let v = l.vectors_bohr();
    for open in [1, 2] {
        let mut lifted = p.clone();
        lifted[1][open] += 1.;
        let b = run(&crystal(l, &lifted, WIRE), &q, settings());
        assert!((energy(&a) - energy(&b)).abs() > 1e-3);
        let bulk_lifted = run(&crystal(l, &lifted, [true; 3]), &q, settings());
        close(energy(&bulk), energy(&bulk_lifted), 2e-11);
        // The lifted wire equals the same Cartesian sites in a cell whose open
        // vector is twice as long.
        let mut longer = v;
        longer[open] = v[open].map(|x| 2. * x);
        let tall = cell(longer);
        let c = run(
            &crystal(tall, &fractional(&tall, &cartesian(&l, &lifted)), WIRE),
            &q,
            settings(),
        );
        close(energy(&b), energy(&c), 2e-11);
        close_forces(b.forces(), c.forces(), 2e-11);
    }
}

#[test]
fn forces_match_cartesian_finite_differences_and_sum_to_zero() {
    let (l, p, q) = irregular();
    // At a third and at a fortieth of the period: the derivative of the kernel
    // is exercised with and without the long plateau of its integrand.
    for width in [1., 0.075] {
        let s = converged(width);
        let r = run(&crystal(l, &p, WIRE), &q, s);
        let h = 1e-5;
        for atom in 0..p.len() {
            for axis in 0..3 {
                let mut d = [0.; 3];
                d[axis] = h;
                let df = l.fractional(Point::bohr(d[0], d[1], d[2])).unwrap();
                let mut plus = p.clone();
                let mut minus = p.clone();
                for i in 0..3 {
                    plus[atom][i] += df[i];
                    minus[atom][i] -= df[i];
                }
                let ep = energy(&run(&crystal(l, &plus, WIRE), &q, s));
                let em = energy(&run(&crystal(l, &minus, WIRE), &q, s));
                close(r.forces()[atom][axis], -(ep - em) / (2. * h), 5e-9);
            }
        }
        for axis in 0..3 {
            close(r.forces().iter().map(|f| f[axis]).sum(), 0., 5e-12);
        }
        // Forces along and across the axis are both real here.
        assert!(r.forces().iter().any(|f| f[0].abs() > 1e-2));
        assert!(r.forces().iter().any(|f| f[2].abs() > 1e-2));
    }
}

#[test]
fn screening_and_cutoff_refinement_do_not_change_converged_results() {
    // The terms trade weight as the width changes over a factor of four
    // hundred, so this fixes their relative prefactors, including the
    // zero-wavevector line term.
    let (l, p, q) = irregular();
    let c = crystal(l, &p, WIRE);
    let a = run(&c, &q, settings());
    for (width, real, reciprocal) in [
        (1.3, 12., 120.),
        (0.6, 6., 500.),
        (0.075, 0.9, 15_000.),
        (0.02, 0.2, 200_000.),
    ] {
        let b = run(
            &c,
            &q,
            Settings {
                screening_length: Length::bohr(width),
                real_cutoff: Length::bohr(real),
                reciprocal_cutoff: Energy::hartree(reciprocal),
                ..settings()
            },
        );
        let tol = 5e-14 * (1. + 1. / width);
        close(energy(&a), energy(&b), tol);
        close_forces(a.forces(), b.forces(), tol);
        assert!(
            (a.components().reciprocal.as_hartree() - b.components().reciprocal.as_hartree()).abs()
                > 1e-3
        );
    }
    // A screening length ten times the period, with a reciprocal cutoff below
    // the first wavevector: no kernel is evaluated at all, and the energy is
    // the real sum over ninety images, the line term and the self energy.
    let long = run(
        &c,
        &q,
        Settings {
            screening_length: Length::bohr(30.),
            real_cutoff: Length::bohr(270.),
            reciprocal_cutoff: Energy::hartree(1.),
            ..settings()
        },
    );
    assert_eq!(long.work().reciprocal_vectors, 0);
    close(energy(&a), energy(&long), 2e-12);
    close_forces(a.forces(), long.forces(), 2e-12);
    let rough = run(
        &c,
        &q,
        Settings {
            real_cutoff: Length::bohr(1.),
            reciprocal_cutoff: Energy::hartree(3.),
            ..settings()
        },
    );
    assert!((energy(&a) - energy(&rough)).abs() > 1e-4);
}

#[test]
fn wrapping_translation_permutation_and_axis_relabelling_preserve_physics() {
    let (l, p, q) = irregular();
    let a = run(&crystal(l, &p, WIRE), &q, settings());

    // Axial integer wraps and site order.
    let mut wrapped = p.clone();
    for (index, f) in wrapped.iter_mut().enumerate() {
        f[0] += if index % 2 == 0 { 2. } else { -3. };
    }
    wrapped.reverse();
    let reversed: Vec<f64> = q.iter().rev().copied().collect();
    let b = run(&crystal(l, &wrapped, WIRE), &reversed, settings());
    close(energy(&a), energy(&b), 2e-11);
    let back: Vec<[f64; 3]> = b.forces().iter().rev().copied().collect();
    close_forces(a.forces(), &back, 2e-11);

    // A rigid translation in any direction, along and across the axis.
    let shift = l.fractional(Point::bohr(0.37, -0.21, 0.55)).unwrap();
    let moved: Vec<[f64; 3]> = p
        .iter()
        .map(|f| std::array::from_fn(|k| f[k] + shift[k]))
        .collect();
    let b = run(&crystal(l, &moved, WIRE), &q, settings());
    close(energy(&a), energy(&b), 2e-11);
    close_forces(a.forces(), b.forces(), 2e-11);

    // Any position of the periodic vector in the list, including a
    // left-handed listing.
    let v = l.vectors_bohr();
    for (order, flags) in [
        ([1, 0, 2], [false, true, false]),
        ([2, 1, 0], [false, false, true]),
        ([1, 2, 0], [false, false, true]),
    ] {
        let relabelled: Vec<[f64; 3]> = p.iter().map(|f| order.map(|k| f[k])).collect();
        let b = run(
            &crystal(cell(order.map(|k| v[k])), &relabelled, flags),
            &q,
            settings(),
        );
        close(energy(&a), energy(&b), 2e-11);
        close_forces(a.forces(), b.forces(), 2e-11);
    }

    // The open vectors only locate sites: the same Cartesian sites described
    // with longer, differently tilted open vectors give the same sum.
    let positions = cartesian(&l, &p);
    let other = cell([v[0], [-1.3, 5.9, 0.8], [2.1, -0.6, 11.]]);
    let b = run(
        &crystal(other, &fractional(&other, &positions), WIRE),
        &q,
        settings(),
    );
    close(energy(&a), energy(&b), 2e-11);
    close_forces(a.forces(), b.forces(), 2e-11);

    // A rigid rotation of cell and sites rotates the forces. The rotation is
    // by the angle with cosine 3/5 about z, then the same about x.
    let rotate = |r: [f64; 3]| {
        let once = [0.6 * r[0] - 0.8 * r[1], 0.8 * r[0] + 0.6 * r[1], r[2]];
        [
            once[0],
            0.6 * once[1] - 0.8 * once[2],
            0.8 * once[1] + 0.6 * once[2],
        ]
    };
    let b = run(&crystal(cell(v.map(rotate)), &p, WIRE), &q, settings());
    close(energy(&a), energy(&b), 2e-11);
    let turned: Vec<[f64; 3]> = a.forces().iter().copied().map(rotate).collect();
    close_forces(&turned, b.forces(), 2e-11);
}

#[test]
fn length_and_charge_scaling_have_correct_dimensions() {
    let (l, p, q) = irregular();
    let a = run(&crystal(l, &p, WIRE), &q, settings());
    let big = cell(l.vectors_bohr().map(|v| v.map(|x| 2. * x)));
    let s = Settings {
        screening_length: Length::bohr(2.),
        real_cutoff: Length::bohr(18.),
        reciprocal_cutoff: Energy::hartree(50.),
        ..settings()
    };
    let b = run(&crystal(big, &p, WIRE), &q, s);
    close(energy(&a), 2. * energy(&b), 2e-11);
    for (a, b) in a.forces().iter().flatten().zip(b.forces().iter().flatten()) {
        close(*a, 4. * b, 2e-11);
    }
    let scaled: Vec<f64> = q.iter().map(|x| -2. * x).collect();
    let c = run(&crystal(l, &p, WIRE), &scaled, settings());
    close(energy(&c), 4. * energy(&a), 2e-11);
    for (a, c) in a.forces().iter().flatten().zip(c.forces().iter().flatten()) {
        close(4. * a, *c, 2e-11);
    }
    let zero = run(&crystal(l, &p, WIRE), &[0.; 4], settings());
    close(energy(&zero), 0., 0.);
    assert!(zero.forces().iter().flatten().all(|f| f.abs() == 0.));
}

#[test]
fn net_charge_background_policy_and_isolated_cells_are_refused() {
    let ctx = Ctx::new();
    let (l, p, q) = irregular();
    let c = crystal(l, &p, WIRE);
    let charged = vec![1., -1., 0.5, -0.25];
    // No background convention exists for a wire: the policy is refused even
    // for a neutral cell, and a net charge is refused under the neutral policy.
    let background = Settings {
        charge_policy: ChargePolicy::UniformBackground,
        ..settings()
    };
    for charge in [q.clone(), charged.clone()] {
        let error = ewald::compute(&ctx, &c, &charges(&charge), background).unwrap_err();
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(error.to_string().contains("ewald.charge_policy"), "{error}");
        assert!(error.to_string().contains("require_neutral"));
        assert_eq!(
            ewald::work_plan(&ctx, &c, &charges(&charge), background)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    let error = ewald::compute(&ctx, &c, &charges(&charged), settings()).unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("ewald.charges"), "{error}");
    assert!(error.to_string().contains("1d_vacuum"));
    // The same net charge is accepted by the bulk sum with its explicit background.
    assert!(
        ewald::compute(
            &ctx,
            &crystal(l, &p, [true; 3]),
            &charges(&charged),
            background
        )
        .is_ok()
    );
    // Any single periodic axis is a wire; a cell with none stays refused, and
    // the refusal names the three supported boundaries.
    for flags in [WIRE, [false, true, false], [false, false, true]] {
        assert_eq!(ewald::boundary(flags).unwrap(), Boundary::Wire);
    }
    let isolated = crystal(l, &p, [false; 3]);
    for refusal in [
        ewald::compute(&ctx, &isolated, &charges(&q), settings()).err(),
        ewald::work_plan(&ctx, &isolated, &charges(&q), settings()).err(),
        ewald::boundary([false; 3]).err(),
    ] {
        let error = refusal.expect("isolated cells are refused");
        assert_eq!(error.code(), "UNSUPPORTED");
        let text = error.to_string();
        for named in ["3D tin-foil", "2D vacuum", "1D vacuum", "isolated"] {
            assert!(text.contains(named), "{text}");
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn settings_outside_the_validated_kernel_range_are_refused_by_name() {
    let ctx = Ctx::new();
    let (l, p, q) = irregular();
    let c = crystal(l, &p, WIRE);
    let q = charges(&q);
    let refused = |c: &Crystal, s: Settings, field: &str, text: &str| {
        let planned = ewald::work_plan(&ctx, c, &q, s).unwrap_err();
        let computed = ewald::compute(&ctx, c, &q, s).unwrap_err();
        assert_eq!(planned.to_string(), computed.to_string());
        assert_eq!(planned.code(), "INVALID_INPUT");
        assert!(planned.to_string().contains(field), "{planned}");
        assert!(planned.to_string().contains(text), "{planned}");
        assert!(planned.to_string().contains("1d_vacuum"), "{planned}");
    };
    // (k s/2)^2 above 700 for the last wavevector inside the cutoff. With
    // period 3 and screening length 3 the ninth wavevector gives 799 and the
    // eighth 632: a cutoff that admits the ninth is refused, one that stops at
    // the eighth is summed.
    let wide = |reciprocal: f64| Settings {
        screening_length: Length::bohr(3.),
        real_cutoff: Length::bohr(27.),
        reciprocal_cutoff: Energy::hartree(reciprocal),
        ..settings()
    };
    refused(
        &c,
        wide(200.),
        "ewald.controls",
        "lower the reciprocal cutoff",
    );
    let reference = run(&c, &irregular().2, settings());
    let admitted = ewald::compute(&ctx, &c, &q, wide(150.)).unwrap();
    assert_eq!(admitted.work().reciprocal_vectors, 16);
    close(energy(&admitted), energy(&reference), 2e-11);
    // (pi s/L)^2 below 1e-12: a screening length under 3.2e-7 of the period.
    let long = cell([[100., 0., 0.], [0., 5., 0.], [0., 0., 5.]]);
    let chain = crystal(
        long,
        &[[0., 0., 0.], [0.5, 0.1, 0.], [0.25, 0., 0.1], [0.7, 0., 0.]],
        WIRE,
    );
    let thin = |width: f64| Settings {
        screening_length: Length::bohr(width),
        real_cutoff: Length::bohr(1.),
        reciprocal_cutoff: Energy::hartree(1.),
        ..settings()
    };
    refused(&chain, thin(3e-5), "ewald.lengths", "screening length");
    assert!(ewald::work_plan(&ctx, &chain, &q, thin(3.3e-5)).is_ok());
    // Both refusals are decided before the wavevector box is sized, so they
    // name the setting at fault even where that box would also exceed the
    // image limit: a converged cutoff at the refused screening length needs
    // seven million wavevectors, and a cutoff of 1e12 Hartree at a screening
    // length of one Bohr twenty million.
    refused(&chain, converged(3e-5), "ewald.lengths", "screening length");
    let enormous = Settings {
        reciprocal_cutoff: Energy::hartree(1e12),
        ..converged(1.)
    };
    refused(
        &chain,
        enormous,
        "ewald.controls",
        "lower the reciprocal cutoff",
    );
    // Inside the kernel range the image limit decides: at a screening length
    // 1e-6 of the period the first argument is 9.9e-12, and the converged
    // cutoff asks for two million wavevectors. It also decides where the
    // range ends beyond the limit, here at wavevector 8.4 million.
    let beyond = Settings {
        reciprocal_cutoff: Energy::hartree(1e12),
        ..converged(1e-4)
    };
    for refusal in [
        ewald::work_plan(&ctx, &chain, &q, converged(1e-4)).unwrap_err(),
        ewald::compute(&ctx, &chain, &q, converged(1e-4)).unwrap_err(),
        ewald::work_plan(&ctx, &chain, &q, beyond).unwrap_err(),
        ewald::compute(&ctx, &chain, &q, beyond).unwrap_err(),
    ] {
        assert_eq!(refusal.code(), "UNSUPPORTED");
        assert!(
            refusal.to_string().contains("integer image bounds"),
            "{refusal}"
        );
    }
    // Neither refusal applies when no wavevector lies inside the cutoff.
    let none = Settings {
        reciprocal_cutoff: Energy::hartree(1e-4),
        ..thin(3e-5)
    };
    assert!(ewald::work_plan(&ctx, &chain, &q, none).is_ok());
    // The bulk and slab sums of the same cell have no such range.
    for flags in [[true; 3], [true, true, false]] {
        assert!(ewald::work_plan(&ctx, &crystal(l, &p, flags), &q, wide(200.)).is_ok());
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn invalid_controls_and_colliding_sites_are_refused() {
    let ctx = Ctx::new();
    let (l, p, q) = irregular();
    let c = crystal(l, &p, WIRE);
    let valid = charges(&q);
    assert!(ewald::compute(&ctx, &c, &valid[..2], settings()).is_err());
    for value in [f64::NAN, f64::INFINITY, 1e7] {
        let mut bad = valid.clone();
        bad[0] = Charge::elementary(value);
        assert!(ewald::compute(&ctx, &c, &bad, settings()).is_err());
    }
    for s in [
        Settings {
            screening_length: Length::bohr(0.),
            ..settings()
        },
        Settings {
            real_cutoff: Length::bohr(f64::NAN),
            ..settings()
        },
        Settings {
            reciprocal_cutoff: Energy::hartree(0.),
            ..settings()
        },
        Settings {
            max_reciprocal_trials: 0,
            ..settings()
        },
    ] {
        assert!(ewald::compute(&ctx, &c, &valid, s).is_err());
    }
    // An axial lattice translation of a site is the same site.
    let mut same = p.clone();
    same[1] = [p[0][0] - 2., p[0][1], p[0][2]];
    let error = ewald::compute(&ctx, &crystal(l, &same, WIRE), &valid, settings()).unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("coincident"), "{error}");
    // An open lattice translation is not: the sum is defined.
    let mut apart = p.clone();
    apart[1] = [p[0][0], p[0][1] + 1., p[0][2]];
    assert!(ewald::compute(&ctx, &crystal(l, &apart, WIRE), &valid, settings()).is_ok());
    // Periodic coordinates too large to resolve are refused, as in bulk, and
    // so is an open coordinate whose lean along the axis is.
    let mut lost = p.clone();
    lost[1][0] = 4_503_599_627_370_496.;
    assert!(ewald::compute(&ctx, &crystal(l, &lost, WIRE), &valid, settings()).is_err());
    let mut lost = p.clone();
    lost[1][2] = 1e17;
    let error = ewald::compute(&ctx, &crystal(l, &lost, WIRE), &valid, settings()).unwrap_err();
    assert!(
        error.to_string().contains("axial wire coordinate"),
        "{error}"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn trial_ceilings_refuse_partial_sums_and_exact_limits_reproduce() {
    let ctx = Ctx::new();
    let (l, p, q) = irregular();
    let c = crystal(l, &p, WIRE);
    let q = charges(&q);
    let a = ewald::compute(&ctx, &c, &q, settings()).unwrap();
    let planned = ewald::work_plan(&ctx, &c, &q, settings()).unwrap();
    assert_eq!(planned.real_trials, a.work().real_trials);
    assert_eq!(planned.reciprocal_trials, a.work().reciprocal_trials);
    assert_eq!((planned.real_terms, planned.reciprocal_vectors), (0, 0));
    // Four sites: ten unordered pairs including self share every image box.
    // Period 3 and cutoff 9: four images either side; wavevectors up to 20:
    // the box holds ten either side, of which nine lie inside the cutoff.
    assert_eq!(a.work().real_trials, 9 * 10);
    assert_eq!(a.work().reciprocal_trials, 21 * 10);
    assert_eq!(a.work().reciprocal_vectors, 18);
    assert!(a.work().real_terms > 0 && a.work().real_terms <= a.work().real_trials);
    let s = Settings {
        max_real_trials: a.work().real_trials,
        max_reciprocal_trials: a.work().reciprocal_trials,
        ..settings()
    };
    let b = ewald::compute(&ctx, &c, &q, s).unwrap();
    assert_eq!(a.components(), b.components());
    assert_eq!(a.forces(), b.forces());
    for s in [
        Settings {
            max_real_trials: s.max_real_trials - 1,
            ..s
        },
        Settings {
            max_reciprocal_trials: s.max_reciprocal_trials - 1,
            ..s
        },
    ] {
        assert_eq!(
            ewald::compute(&ctx, &c, &q, s).unwrap_err().code(),
            "UNSUPPORTED"
        );
        assert_eq!(
            ewald::work_plan(&ctx, &c, &q, s).unwrap_err().code(),
            "UNSUPPORTED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn admission_and_cancellation_precede_expensive_sums() {
    let ctx = Ctx::new().with_memory_limit(1 << 20);
    let lattice = cell([[2., 0., 0.], [0., 2., 0.], [0., 0., 2.]]);
    let c = crystal(lattice, &vec![[0.; 3]; 3000], WIRE);
    let q = vec![Charge::elementary(0.); 3000];
    let s = Settings {
        max_real_trials: u64::MAX,
        max_reciprocal_trials: u64::MAX,
        ..settings()
    };
    assert_eq!(
        ewald::compute(&ctx, &c, &q, s).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        ewald::compute(&ctx, &c, &q, s).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(
        ewald::work_plan(&ctx, &c, &q, s).unwrap_err().code(),
        "CANCELLED"
    );
}

// Every object key of a compact JSON text, at all depths, in emission order.
// No string of an Ewald document contains a quote or an escape.
fn serialized_keys(json: &str) -> Vec<&str> {
    let mut keys = Vec::new();
    let mut rest = json;
    while let Some(open) = rest.find('"') {
        let tail = &rest[open + 1..];
        let close = tail.find('"').expect("closed string");
        if tail[close + 1..].starts_with(':') {
            keys.push(&tail[..close]);
        }
        rest = &tail[close + 1..];
    }
    keys
}

#[test]
fn provenance_names_the_boundary_omits_stress_and_bound_and_repeats_bitwise() {
    let ctx = Ctx::new();
    let (l, p, q) = irregular();
    let c = crystal(l, &p, WIRE);
    let a = run(&c, &q, settings());
    assert_eq!(a.boundary(), Boundary::Wire);
    assert_eq!(a.boundary().as_str(), "1d_vacuum");
    assert!(a.stress().is_none());
    let json = a.to_json(&ctx).unwrap();
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(v["schema"], "ewald/0.3");
    assert_eq!(v["boundary"], "1d_vacuum");
    assert!(v.get("stress").is_none());
    assert_eq!(v["settings"]["charge_policy"], "require_neutral");
    assert_eq!(v["components_hartree"]["background"], 0.);
    assert_eq!(v["forces_hartree_per_bohr"].as_array().unwrap().len(), 4);
    assert_eq!(v["crystal_hash"], c.content_hash(&ctx).unwrap().to_string());
    let expected = a.content_hash(&ctx).unwrap();
    // Identity pins, not physics references: the slab field order, hashed
    // under the wire's own domain.
    assert_eq!(
        serialized_keys(&json),
        [
            "schema",
            "boundary",
            "crystal_hash",
            "charges_e",
            "settings",
            "screening_length_bohr",
            "real_cutoff_bohr",
            "reciprocal_cutoff_hartree",
            "charge_policy",
            "max_real_trials",
            "max_reciprocal_trials",
            "components_hartree",
            "real",
            "reciprocal",
            "self_correction",
            "background",
            "total",
            "forces_hartree_per_bohr",
            "work",
            "real_trials",
            "reciprocal_trials",
            "real_terms",
            "reciprocal_vectors",
        ]
    );
    assert_eq!(content_hash(&v, "ewald/0.3").unwrap(), expected);
    for other in ["ewald/0.1", "ewald/0.2"] {
        assert_ne!(content_hash(&v, other).unwrap(), expected);
    }
    // Regression value for the parts that do not pass through exp, ln, sin or
    // cos (see the bulk test): energies and forces are masked.
    let mut masked = v.clone();
    masked["components_hartree"] = serde_json::Value::Null;
    masked["forces_hartree_per_bohr"] = serde_json::Value::Null;
    assert_eq!(
        content_hash(&masked, "ewald/0.3").unwrap().to_string(),
        "e5a2c40054c073085bc139984d11ae11c1e9569adadc9494308de3e31961751a"
    );
    for n in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap();
        let again = pool.install(|| run(&c, &q, settings()));
        assert_eq!(again.content_hash(&ctx).unwrap(), expected);
        assert_eq!(again.to_json(&ctx).unwrap(), json);
    }
    // The bulk and slab sums of the same cell are different documents.
    for flags in [[true; 3], [true, true, false]] {
        let other = run(&crystal(l, &p, flags), &q, settings());
        assert_ne!(other.content_hash(&ctx).unwrap(), expected);
        assert_ne!(other.boundary(), Boundary::Wire);
        assert!((energy(&other) - energy(&a)).abs() > 1e-3);
    }
    // No truncation bound is derived for this boundary: the sum carries none
    // and says why, the public entry refuses by name with the same text, and
    // that text is neither the slab's nor a refused bulk bound's.
    assert!(a.truncation_bound().is_none());
    let reason = a.truncation_bound_refusal().expect("wire reason");
    assert!(reason.contains("1d_vacuum (wire)") && reason.contains("3d_tin_foil"));
    let refusal = ewald::truncation_bound(&ctx, &c, &charges(&q), settings()).unwrap_err();
    assert_eq!(refusal.code(), "UNSUPPORTED");
    assert!(refusal.to_string().ends_with(reason), "{refusal}");
    let slab = run(&crystal(l, &p, [true, true, false]), &q, settings());
    assert_ne!(slab.truncation_bound_refusal(), Some(reason));
    assert!(!json.contains("truncation"));
    ctx.cancel_token().cancel();
    assert_eq!(a.to_json(&ctx).unwrap_err().code(), "CANCELLED");
    assert_eq!(a.content_hash(&ctx).unwrap_err().code(), "CANCELLED");
}

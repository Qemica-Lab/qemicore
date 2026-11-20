//! Native two-dimensional (slab) Ewald sums against independent references: the
//! exact square-lattice Madelung constant, a brute-force image sum over whole
//! neutral cells, and the verified bulk sum in the vacuum limit.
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

const SLAB: [bool; 3] = [true, true, false];
/// Site potential of the planar square lattice of alternating unit charges, in
/// units of the inverse nearest-neighbour distance: the lattice sum of
/// (-1)^(m+n)/sqrt(m^2+n^2) = 4 (sqrt(2) - 1) zeta(1/2) beta(1/2). See Borwein,
/// Glasser, McPhedran, Wan and Zucker, Lattice Sums Then and Now (2013).
const SQUARE_MADELUNG: f64 = -1.615_542_626_712_8;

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
/// Skew in-plane vectors with an open vector that is not normal to the plane.
fn irregular() -> (Lattice, Vec<[f64; 3]>, Vec<f64>) {
    (
        cell([[4., 0., 0.], [1.1, 3.7, 0.], [0.4, 0.7, 4.3]]),
        vec![[0.125, 0.25, 0.375], [0.63, 0.42, 0.31], [0.29, 0.83, 0.71]],
        vec![1., -0.5, -0.5],
    )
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

/// Bare Coulomb energy and forces of one cell with every whole image cell whose
/// in-plane lattice vector is no longer than `radius`. No screening, no
/// reciprocal space: an implementation-independent reference.
///
/// Convergence condition. Summed cell by cell, a neutral cell interacts with a
/// distant image at least as weakly as dipole-dipole, R^-3, while the number of
/// images grows as R dR, so the two-dimensional image sum converges absolutely
/// for every neutral cell and has no shape-dependent term (unlike three
/// dimensions, where R^-3 against R^2 dR is conditional). The truncation error
/// is O(1/radius) while the cell has a dipole in any direction, including along
/// the normal. With zero dipole the leading interaction is quadrupole-quadrupole,
/// R^-5, so the error is c/radius^3; the next term, quadrupole-octupole R^-6, is
/// odd in R and cancels between +R and -R, which leaves O(radius^-5) after it.
/// Charges are grouped by cell; a sharp cutoff on pair distances would cut cells
/// apart and does not converge this way.
fn direct(a: [[f64; 3]; 2], r: &[[f64; 3]], q: &[f64], radius: f64) -> (f64, Vec<[f64; 3]>) {
    let cross = [
        a[0][1] * a[1][2] - a[0][2] * a[1][1],
        a[0][2] * a[1][0] - a[0][0] * a[1][2],
        a[0][0] * a[1][1] - a[0][1] * a[1][0],
    ];
    let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let area = norm(cross);
    #[allow(clippy::cast_possible_truncation)] // Small positive test bounds.
    let bounds = [
        (radius * norm(a[1]) / area).ceil() as i32,
        (radius * norm(a[0]) / area).ceil() as i32,
    ];
    let mut total = Neumaier::default();
    let mut force = vec![[Neumaier::default(); 3]; q.len()];
    for n0 in -bounds[0]..=bounds[0] {
        for n1 in -bounds[1]..=bounds[1] {
            let shift: [f64; 3] =
                std::array::from_fn(|k| f64::from(n0) * a[0][k] + f64::from(n1) * a[1][k]);
            if norm(shift) > radius {
                continue;
            }
            let home = [n0, n1] == [0; 2];
            let mut cell_energy = 0.;
            for i in 0..q.len() {
                let mut pull = [0.; 3];
                for j in 0..q.len() {
                    if home && i == j {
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
    }
    (
        total.value(),
        force.iter().map(|f| f.map(Neumaier::value)).collect(),
    )
}

#[test]
fn square_lattice_madelung_constant_fixes_pair_factors_and_signs() {
    // Conventional 2 x 2 cell, four sites, nearest neighbours 1 Bohr apart: the
    // energy per cell is 4 * M / 2. The open vector is oblique on purpose.
    let mut p = Vec::new();
    let mut q = Vec::new();
    for x in 0..2 {
        for y in 0..2 {
            p.push([f64::from(x) / 2., f64::from(y) / 2., 0.3]);
            q.push(if (x + y) % 2 == 0 { 1. } else { -1. });
        }
    }
    let conventional = crystal(
        cell([[2., 0., 0.], [0., 2., 0.], [0.3, -0.2, 7.]]),
        &p,
        SLAB,
    );
    // Primitive two-site cell on the diagonals: the energy per cell is M.
    let primitive = crystal(
        cell([[1., 1., 0.], [1., -1., 0.], [0., 0., 5.]]),
        &[[0., 0., 0.1], [0.5, 0.5, 0.1]],
        SLAB,
    );
    // The same primitive sheet with the open vector listed first.
    let relabelled = crystal(
        cell([[0., 0., 5.], [1., 1., 0.], [1., -1., 0.]]),
        &[[0.1, 0., 0.], [0.1, 0.5, 0.5]],
        [false, true, true],
    );
    for width in [0.6, 1., 1.2] {
        let s = Settings {
            screening_length: Length::bohr(width),
            ..settings()
        };
        let a = run(&conventional, &q, s);
        close(energy(&a), 2. * SQUARE_MADELUNG, 2e-10);
        assert!(a.forces().iter().flatten().all(|f| f.abs() < 2e-10));
        for sheet in [&primitive, &relabelled] {
            let b = run(sheet, &[1., -1.], s);
            close(energy(&b), SQUARE_MADELUNG, 2e-10);
            assert!(b.forces().iter().flatten().all(|f| f.abs() < 2e-10));
            close(b.components().background.as_hartree(), 0., 0.);
        }
    }
}

#[test]
fn buckled_neutral_cell_matches_brute_force_image_sum() {
    // Alternating charges on the corners of a non-planar parallelogram: zero
    // dipole, nonzero quadrupole, and pairs at four distinct heights.
    let r = [
        [0.5, 0.4, 0.0],
        [2.3, 1.1, 0.9],
        [3.0, 3.3, 0.3],
        [1.2, 2.6, -0.6],
    ];
    let q = [1., -1., 1., -1.];
    let dipole: [f64; 3] = std::array::from_fn(|k| (0..4).map(|i| q[i] * r[i][k]).sum());
    assert!(dipole.iter().all(|m| m.abs() <= 1e-15), "{dipole:?}");
    let (lattice, _, _) = irregular();
    let v = lattice.vectors_bohr();
    let slab = run(
        &crystal(lattice, &fractional(&lattice, &r), SLAB),
        &q,
        settings(),
    );

    let (near, _) = direct([v[0], v[1]], &r, &q, 400.);
    let (far, forces) = direct([v[0], v[1]], &r, &q, 800.);
    // The radius^-3 tail law stated on `direct`: doubling the radius removes
    // seven eighths of the truncation error. Gates were fixed from that law
    // before the comparison, not fitted to it.
    let tail = (far - near) / 7.;
    assert!(tail.abs() < 1e-7 && tail.abs() > 1e-11, "tail {tail}");
    close(energy(&slab), far, 2. * tail.abs());
    close(energy(&slab), far + tail, 0.05 * tail.abs() + 1e-11);
    close_forces(slab.forces(), &forces, 2e-8);
    for axis in 0..3 {
        close(slab.forces().iter().map(|f| f[axis]).sum(), 0., 2e-12);
    }
}

#[test]
fn dipolar_slab_matches_bulk_sum_in_the_vacuum_limit_with_the_dipole_correction() {
    // A slab with a dipole both in the plane and along the normal. The bulk
    // tin-foil sum of slabs repeated every L along z, plus the Yeh-Berkowitz
    // term 2 pi M_z^2 / V, equals the isolated slab up to interactions that
    // decay exponentially with the vacuum gap.
    let r = [[0.5, 0.4, 1.0], [2.3, 1.1, 2.3], [1.2, 2.6, 3.1]];
    let q = [1., -0.5, -0.5];
    let moment: f64 = (0..3).map(|i| q[i] * r[i][2]).sum();
    assert!(moment.abs() > 1.);
    let mut previous = f64::INFINITY;
    for height in [24., 36.] {
        let lattice = cell([[4., 0., 0.], [1.1, 3.7, 0.], [0., 0., height]]);
        let p = fractional(&lattice, &r);
        let bulk = run(&crystal(lattice, &p, [true; 3]), &q, settings());
        let slab = run(&crystal(lattice, &p, SLAB), &q, settings());
        let volume = lattice.volume_bohr3();
        let corrected = energy(&bulk) + std::f64::consts::TAU * moment * moment / volume;
        close(energy(&slab), corrected, 2e-10);
        for (i, charge) in q.iter().enumerate() {
            let mut expected = bulk.forces()[i];
            expected[2] -= 2. * std::f64::consts::TAU * moment * charge / volume;
            close_forces(&[slab.forces()[i]], &[expected], 2e-10);
        }
        // Without the correction the bulk number is a different quantity.
        assert!((energy(&slab) - energy(&bulk)).abs() > 1e-3);
        // The slab itself does not depend on the length of the open vector.
        if previous.is_finite() {
            close(energy(&slab), previous, 2e-11);
        }
        previous = energy(&slab);
    }
}

#[test]
fn forces_match_cartesian_finite_differences_and_sum_to_zero() {
    let (l, p, q) = irregular();
    let r = run(&crystal(l, &p, SLAB), &q, settings());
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
            let ep = energy(&run(&crystal(l, &plus, SLAB), &q, settings()));
            let em = energy(&run(&crystal(l, &minus, SLAB), &q, settings()));
            close(r.forces()[atom][axis], -(ep - em) / (2. * h), 2e-8);
        }
    }
    for axis in 0..3 {
        close(r.forces().iter().map(|f| f[axis]).sum(), 0., 2e-12);
    }
    // The normal component is a real force here, not a zero by symmetry.
    assert!(r.forces().iter().any(|f| f[2].abs() > 1e-3));
}

#[test]
fn screening_and_cutoff_refinement_do_not_change_converged_results() {
    // The four terms trade weight as the width changes, so this fixes their
    // relative prefactors, including the zero-wavevector planar term.
    let (l, p, q) = irregular();
    let c = crystal(l, &p, SLAB);
    let a = run(&c, &q, settings());
    for (width, real, reciprocal) in [(1.2, 11., 250.), (0.7, 9., 420.)] {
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
        close(energy(&a), energy(&b), 2e-11);
        close_forces(a.forces(), b.forces(), 2e-11);
        assert!(
            (a.components().reciprocal.as_hartree() - b.components().reciprocal.as_hartree()).abs()
                > 1e-3
        );
    }
    let rough = run(
        &c,
        &q,
        Settings {
            real_cutoff: Length::bohr(1.),
            reciprocal_cutoff: Energy::hartree(1.),
            ..settings()
        },
    );
    assert!((energy(&a) - energy(&rough)).abs() > 1e-4);
}

#[test]
fn wrapping_translation_permutation_and_axis_relabelling_preserve_physics() {
    let (l, p, q) = irregular();
    let a = run(&crystal(l, &p, SLAB), &q, settings());

    // In-plane integer wraps and site order.
    let mut wrapped = p.clone();
    for f in &mut wrapped {
        f[0] += 2.;
        f[1] -= 3.;
    }
    wrapped.reverse();
    let reversed: Vec<f64> = q.iter().rev().copied().collect();
    let b = run(&crystal(l, &wrapped, SLAB), &reversed, settings());
    close(energy(&a), energy(&b), 2e-11);
    let back: Vec<[f64; 3]> = b.forces().iter().rev().copied().collect();
    close_forces(a.forces(), &back, 2e-11);

    // A rigid translation in any direction, including along the normal.
    let shift = l.fractional(Point::bohr(0.37, -0.21, 0.55)).unwrap();
    let moved: Vec<[f64; 3]> = p
        .iter()
        .map(|f| std::array::from_fn(|k| f[k] + shift[k]))
        .collect();
    let b = run(&crystal(l, &moved, SLAB), &q, settings());
    close(energy(&a), energy(&b), 2e-11);
    close_forces(a.forces(), b.forces(), 2e-11);

    // Either choice of the two periodic axes, including a left-handed listing.
    let v = l.vectors_bohr();
    for (order, flags) in [
        ([2, 0, 1], [false, true, true]),
        ([0, 2, 1], [true, false, true]),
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

    // The open vector only locates sites: the same Cartesian sites described
    // with a longer, differently tilted open vector give the same sum.
    let positions = cartesian(&l, &p);
    let other = cell([v[0], v[1], [-1.3, 0.9, 11.]]);
    let b = run(
        &crystal(other, &fractional(&other, &positions), SLAB),
        &q,
        settings(),
    );
    close(energy(&a), energy(&b), 2e-11);
    close_forces(a.forces(), b.forces(), 2e-11);
}

#[test]
fn open_coordinate_is_never_wrapped() {
    let (l, p, q) = irregular();
    let a = run(&crystal(l, &p, SLAB), &q, settings());
    // One whole open lattice vector is a physical displacement for a slab,
    // whereas the bulk sum of the same cell cannot see it.
    let mut lifted = p.clone();
    lifted[1][2] += 1.;
    let b = run(&crystal(l, &lifted, SLAB), &q, settings());
    assert!((energy(&a) - energy(&b)).abs() > 1e-3);
    let bulk = run(&crystal(l, &p, [true; 3]), &q, settings());
    let bulk_lifted = run(&crystal(l, &lifted, [true; 3]), &q, settings());
    close(energy(&bulk), energy(&bulk_lifted), 2e-11);
    // The lifted slab equals the same Cartesian sites in a cell whose open
    // vector is twice as long.
    let v = l.vectors_bohr();
    let tall = cell([v[0], v[1], v[2].map(|x| 2. * x)]);
    let c = run(
        &crystal(tall, &fractional(&tall, &cartesian(&l, &lifted)), SLAB),
        &q,
        settings(),
    );
    close(energy(&b), energy(&c), 2e-11);
    close_forces(b.forces(), c.forces(), 2e-11);
    // Sites whole open vectors apart are distinct, not a collision. Opposite
    // charges stacked 8 and 10 Bohr apart on a 2 Bohr square lattice are two
    // sheets far beyond their lateral structure (e^{-2 pi 8/2} ~ 1e-11), so
    // they attract with the uniform capacitor field: the energy grows by
    // 2 pi q^2 / A per Bohr and the force on each charge is 2 pi q^2 / A.
    let stacked = |layers: f64| {
        let c = crystal(
            cell([[2., 0., 0.], [0., 2., 0.], [0., 0., 2.]]),
            &[[0.; 3], [0., 0., layers]],
            SLAB,
        );
        run(&c, &[1., -1.], settings())
    };
    let (near, far) = (stacked(4.), stacked(5.));
    let field = std::f64::consts::TAU / 4.;
    close(energy(&far) - energy(&near), 2. * field, 5e-10);
    for sheet in [&near, &far] {
        close(sheet.forces()[0][2], field, 5e-10);
        close(sheet.forces()[1][2], -field, 5e-10);
        assert!(
            sheet
                .forces()
                .iter()
                .all(|f| f[0].abs() < 1e-10 && f[1].abs() < 1e-10)
        );
    }
}

#[test]
fn length_and_charge_scaling_have_correct_dimensions() {
    let (l, p, q) = irregular();
    let a = run(&crystal(l, &p, SLAB), &q, settings());
    let big = cell(l.vectors_bohr().map(|v| v.map(|x| 2. * x)));
    let s = Settings {
        screening_length: Length::bohr(2.),
        real_cutoff: Length::bohr(18.),
        reciprocal_cutoff: Energy::hartree(50.),
        ..settings()
    };
    let b = run(&crystal(big, &p, SLAB), &q, s);
    close(energy(&a), 2. * energy(&b), 2e-11);
    for (a, b) in a.forces().iter().flatten().zip(b.forces().iter().flatten()) {
        close(*a, 4. * b, 2e-11);
    }
    let scaled: Vec<f64> = q.iter().map(|x| -2. * x).collect();
    let c = run(&crystal(l, &p, SLAB), &scaled, settings());
    close(energy(&c), 4. * energy(&a), 2e-11);
    for (a, c) in a.forces().iter().flatten().zip(c.forces().iter().flatten()) {
        close(4. * a, *c, 2e-11);
    }
    let zero = run(&crystal(l, &p, SLAB), &[0.; 3], settings());
    close(energy(&zero), 0., 0.);
    assert!(zero.forces().iter().flatten().all(|f| f.abs() == 0.));
}

#[test]
fn net_charge_background_policy_and_other_periodicities_are_refused() {
    let ctx = Ctx::new();
    let (l, p, q) = irregular();
    let c = crystal(l, &p, SLAB);
    // No background convention exists for a slab: the policy is refused even
    // for a neutral cell, and a net charge is refused under the neutral policy.
    let background = Settings {
        charge_policy: ChargePolicy::UniformBackground,
        ..settings()
    };
    for charge in [q.clone(), vec![1., -0.5, 0.25]] {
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
    let error = ewald::compute(&ctx, &c, &charges(&[1., -0.5, 0.25]), settings()).unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("ewald.charges"), "{error}");
    assert!(error.to_string().contains("2d_vacuum"));
    // The same net charge is accepted by the bulk sum with its explicit background.
    assert!(
        ewald::compute(
            &ctx,
            &crystal(l, &p, [true; 3]),
            &charges(&[1., -0.5, 0.25]),
            background
        )
        .is_ok()
    );
    // Isolated cells stay refused, naming what is supported. One periodic
    // axis is the wire sum (tests/ewald_wire.rs), not a slab.
    let error =
        ewald::compute(&ctx, &crystal(l, &p, [false; 3]), &charges(&q), settings()).unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("exactly two periodic axes"));
    for flags in [[true, false, false], [false, false, true]] {
        let wire = ewald::compute(&ctx, &crystal(l, &p, flags), &charges(&q), settings()).unwrap();
        assert_eq!(wire.boundary(), Boundary::Wire);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn invalid_controls_and_colliding_sites_are_refused() {
    let ctx = Ctx::new();
    let (l, p, q) = irregular();
    let c = crystal(l, &p, SLAB);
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
    // An in-plane lattice translation of a site is the same site.
    let mut same = p.clone();
    same[1] = [p[0][0] + 1., p[0][1] - 2., p[0][2]];
    let error = ewald::compute(&ctx, &crystal(l, &same, SLAB), &valid, settings()).unwrap_err();
    assert!(error.to_string().contains("coincident"), "{error}");
    // Periodic coordinates too large to resolve are refused, as in bulk.
    let mut lost = p.clone();
    lost[1][0] = 4_503_599_627_370_496.;
    assert!(ewald::compute(&ctx, &crystal(l, &lost, SLAB), &valid, settings()).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn trial_ceilings_refuse_partial_sums_and_exact_limits_reproduce() {
    let ctx = Ctx::new();
    let (l, p, q) = irregular();
    let c = crystal(l, &p, SLAB);
    let q = charges(&q);
    let a = ewald::compute(&ctx, &c, &q, settings()).unwrap();
    let planned = ewald::work_plan(&ctx, &c, &q, settings()).unwrap();
    assert_eq!(planned.real_trials, a.work().real_trials);
    assert_eq!(planned.reciprocal_trials, a.work().reciprocal_trials);
    assert_eq!((planned.real_terms, planned.reciprocal_vectors), (0, 0));
    // Three sites: six unordered pairs including self share every image box.
    assert_eq!(a.work().real_trials % 6, 0);
    assert_eq!(a.work().reciprocal_trials % 6, 0);
    assert!(a.work().reciprocal_vectors > 0 && a.work().reciprocal_vectors.is_multiple_of(2));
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
    let c = crystal(lattice, &vec![[0.; 3]; 3000], SLAB);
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
fn provenance_names_the_boundary_omits_stress_and_repeats_bitwise() {
    let ctx = Ctx::new();
    let (l, p, q) = irregular();
    let c = crystal(l, &p, SLAB);
    let a = run(&c, &q, settings());
    assert_eq!(a.boundary(), Boundary::Slab);
    assert_eq!(ewald::boundary(SLAB).unwrap(), Boundary::Slab);
    assert!(a.stress().is_none());
    let json = a.to_json(&ctx).unwrap();
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(v["schema"], "ewald/0.2");
    assert_eq!(v["boundary"], "2d_vacuum");
    assert!(v.get("stress").is_none());
    assert_eq!(v["settings"]["charge_policy"], "require_neutral");
    assert_eq!(v["components_hartree"]["background"], 0.);
    assert_eq!(v["forces_hartree_per_bohr"].as_array().unwrap().len(), 3);
    assert_eq!(v["crystal_hash"], c.content_hash(&ctx).unwrap().to_string());
    let expected = a.content_hash(&ctx).unwrap();
    // Identity pins, not physics references: the bulk field order without the
    // stress block, hashed under the slab's own domain.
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
    assert_eq!(content_hash(&v, "ewald/0.2").unwrap(), expected);
    assert_ne!(content_hash(&v, "ewald/0.1").unwrap(), expected);
    // Regression value for the parts that do not pass through exp, sin or cos
    // (see the bulk test): energies and forces are masked.
    let mut masked = v.clone();
    masked["components_hartree"] = serde_json::Value::Null;
    masked["forces_hartree_per_bohr"] = serde_json::Value::Null;
    assert_eq!(
        content_hash(&masked, "ewald/0.2").unwrap().to_string(),
        "a7389b74381a223ad9c6f22cbe6b5419cc09855ff29e45fcb9fd329bcbbe9772"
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
    // The bulk sum of the same cell is a different document and identity.
    let bulk = run(&crystal(l, &p, [true; 3]), &q, settings());
    assert_ne!(bulk.content_hash(&ctx).unwrap(), expected);
    assert!(bulk.stress().is_some());
    ctx.cancel_token().cancel();
    assert_eq!(a.to_json(&ctx).unwrap_err().code(), "CANCELLED");
    assert_eq!(a.content_hash(&ctx).unwrap_err().code(), "CANCELLED");
}

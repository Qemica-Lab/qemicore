use super::*;

fn points(rows: [[f64; 3]; 3]) -> [[Interval; 3]; 3] {
    rows.map(|r| r.map(|v| Interval::point(v).unwrap()))
}

#[test]
fn enclosed_point_frame_preserves_all_original_endpoint_bits() {
    for hand in [-1., 1.] {
        for shear in [-5., 0., 5.] {
            let basis = [[3. * hand, shear, 0.], [0., 4., 0.], [0., 0., 5.]];
            let old = Frame::new(basis).unwrap();
            let enclosed = Frame::from_enclosed(points(basis)).unwrap();
            for (a, b) in old
                .basis
                .iter()
                .flatten()
                .chain(old.dual_lengths.iter())
                .zip(
                    enclosed
                        .basis
                        .iter()
                        .flatten()
                        .chain(enclosed.dual_lengths.iter()),
                )
            {
                assert_eq!(a.lo.to_bits(), b.lo.to_bits());
                assert_eq!(a.hi.to_bits(), b.hi.to_bits());
            }
        }
    }
}

#[test]
fn inverse_enclosure_retains_the_entire_basis_uncertainty() {
    for hand in [-1., 1.] {
        let mut basis = points([[hand, 0., 0.], [0., 4., 0.], [0., 0., 8.]]);
        basis[0][0] = if hand > 0. {
            Interval { lo: 1., hi: 2. }
        } else {
            Interval { lo: -2., hi: -1. }
        };
        let frame = Frame::from_enclosed(basis).unwrap();
        // The exact x dual length ranges from 1/2 to 1, not just 2/3
        // obtained by inverting the midpoint lattice.
        assert!(frame.dual_lengths[0].lo <= 0.5);
        assert!(frame.dual_lengths[0].hi >= 1.);
        let cart = frame
            .cartesian([Interval::ONE, Interval::ZERO, Interval::ZERO])
            .unwrap();
        assert!(cart[0].lo <= basis[0][0].lo);
        assert!(cart[0].hi >= basis[0][0].hi);
    }
}

#[test]
fn invalid_endpoints_and_unresolved_determinants_refuse_the_whole_frame() {
    for invalid in [
        Interval {
            lo: f64::NAN,
            hi: 1.,
        },
        Interval {
            lo: 1.,
            hi: f64::NAN,
        },
        Interval {
            lo: f64::NEG_INFINITY,
            hi: 1.,
        },
        Interval {
            lo: 1.,
            hi: f64::INFINITY,
        },
        Interval { lo: 2., hi: 1. },
        Interval { lo: -1., hi: 1. },
    ] {
        let mut basis = points([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]);
        basis[0][0] = invalid;
        assert!(Frame::from_enclosed(basis).is_err());
    }
}

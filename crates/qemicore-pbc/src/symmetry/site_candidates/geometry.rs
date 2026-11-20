use super::{Input, Settings, refused};
use crate::{
    Crystal,
    symmetry::{
        enclosure::{self, Frame, Interval},
        lifted,
    },
};
use qemicore_common::{Result, ctx::Ctx};

#[derive(Clone, Copy)]
pub(in crate::symmetry) struct GaugedSite {
    fractional: [Interval; 3],
    gauge: [i64; 3],
}

impl GaugedSite {
    pub(in crate::symmetry) fn prepare(ctx: &Ctx, crystal: &Crystal) -> Result<Vec<Self>> {
        let mut out = Vec::with_capacity(crystal.sites().len());
        for site in crystal.sites() {
            ctx.check_cancelled()?;
            let mut fractional = [Interval::ZERO; 3];
            for (to, from) in fractional.iter_mut().zip(site.fractional) {
                *to = Interval::point(from)?;
            }
            out.push(Self::from_enclosed(fractional, crystal.periodic())?);
        }
        Ok(out)
    }

    /// Choose a representable gauge, not an asserted floor of an unknown point.
    /// The full remainder may cross 0 or 1 and must not be wrapped or clamped.
    pub(in crate::symmetry) fn from_enclosed(
        mut fractional: [Interval; 3],
        periodic: [bool; 3],
    ) -> Result<Self> {
        let mut gauge = [0; 3];
        for axis in 0..3 {
            let value = fractional[axis].validate()?;
            if periodic[axis] {
                if value.lo.abs().max(value.hi.abs()) >= 4_503_599_627_370_496.0 {
                    return Err(refused("periodic coordinate magnitude must be below 2^52"));
                }
                let floor = value.lo.floor();
                gauge[axis] = integer(floor)?;
                fractional[axis] = value.minus(Interval::point(floor)?)?;
            }
        }
        Ok(Self { fractional, gauge })
    }
}

pub(super) struct Geometry {
    settings: Settings,
    frame: Frame,
    radius: f64,
    reach: [f64; 3],
}

pub(super) struct Pair {
    center: [Interval; 3],
    gauge: [i64; 3],
    pub bounds: [[i32; 2]; 3],
}

impl Pair {
    pub(super) fn trials(&self) -> Result<u64> {
        self.bounds.iter().try_fold(1_u64, |count, &[lo, hi]| {
            let width = u64::try_from(i64::from(hi) - i64::from(lo) + 1)
                .map_err(|_| refused("invalid image box"))?;
            count
                .checked_mul(width)
                .ok_or_else(|| refused("image box size overflow"))
        })
    }
}

impl Geometry {
    pub(super) fn from_frame(frame: Frame, settings: Settings) -> Result<Self> {
        let d = settings.max_site_displacement.as_bohr();
        let radius = if d == 0. {
            Interval::ZERO
        } else {
            Interval::point(4.)?
                .times(Interval::point(d)?)?
                .over(Interval::ONE.minus(Interval::point(settings.max_principal_strain)?)?)?
        };
        let mut reach = [0.; 3];
        for (value, dual) in reach.iter_mut().zip(frame.dual_lengths) {
            *value = dual.times(radius)?.hi;
        }
        Ok(Self {
            settings,
            frame,
            radius: radius.hi,
            reach,
        })
    }

    pub(super) fn radius_upper(&self) -> f64 {
        self.radius
    }

    pub(super) fn pair(
        &self,
        input: Input<'_>,
        sites: &[GaugedSite],
        i: usize,
        j: usize,
    ) -> Result<Option<Pair>> {
        let [a, b] = self.settings.anchor;
        if input.species(i) != input.species(j) || (i == a) != (j == b) {
            return Ok(None);
        }
        if i == a {
            return Ok(Some(Pair {
                center: [Interval::ZERO; 3],
                gauge: [0; 3],
                bounds: [[0; 2]; 3],
            }));
        }
        let mut difference = [Interval::ZERO; 3];
        let mut gauge_difference = [0; 3];
        for axis in 0..3 {
            difference[axis] = sites[i].fractional[axis].minus(sites[a].fractional[axis])?;
            gauge_difference[axis] = sites[i].gauge[axis]
                .checked_sub(sites[a].gauge[axis])
                .ok_or_else(|| refused("source gauge subtraction overflow"))?;
        }
        let gauge = lifted::carry(
            self.settings.rotation,
            sites[b].gauge,
            gauge_difference,
            sites[j].gauge,
        )?;
        let mut center = [Interval::ZERO; 3];
        let mut bounds = [[0; 2]; 3];
        for axis in 0..3 {
            let mut row = [Interval::ZERO; 3];
            for (value, coefficient) in row.iter_mut().zip(self.settings.rotation[axis]) {
                *value = Interval::point(f64::from(coefficient))?;
            }
            center[axis] = enclosure::dot(row, difference)?
                .plus(sites[b].fractional[axis])?
                .minus(sites[j].fractional[axis])?;
            let span = center[axis].plus(Interval {
                lo: -self.reach[axis],
                hi: self.reach[axis],
            })?;
            if input.periodic()[axis] {
                let lo = span.lo.ceil();
                let hi = span.hi.floor();
                if lo > hi {
                    return Ok(None);
                }
                bounds[axis] = [bounded_image(lo)?, bounded_image(hi)?];
            } else if span.lo > 0. || span.hi < 0. {
                return Ok(None);
            }
            // Refuse the whole possible box rather than dropping unsupported
            // original-coordinate lifts after geometric filtering.
            for bound in bounds[axis] {
                transport(bound, gauge[axis])?;
            }
        }
        Ok(Some(Pair {
            center,
            gauge,
            bounds,
        }))
    }

    pub(super) fn image(&self, pair: &Pair, image: [i32; 3]) -> Result<Option<[i32; 3]>> {
        let mut residual = [Interval::ZERO; 3];
        for axis in 0..3 {
            residual[axis] = pair.center[axis].minus(Interval::point(f64::from(image[axis]))?)?;
        }
        if enclosure::norm(self.frame.cartesian(residual)?)?.lo > self.radius {
            return Ok(None);
        }
        let mut shift = [0; 3];
        for axis in 0..3 {
            shift[axis] = transport(image[axis], pair.gauge[axis])?;
        }
        Ok(Some(shift))
    }
}

fn transport(image: i32, gauge: i64) -> Result<i32> {
    gauge
        .checked_add(i64::from(image))
        .and_then(|v| i32::try_from(v).ok())
        .ok_or_else(|| refused("transported image box exceeds i32"))
}

fn bounded_image(value: f64) -> Result<i32> {
    i32::try_from(integer(value)?).map_err(|_| refused("image box exceeds i32"))
}

// Exact decoding of an integral binary64 value in [-2^52,2^52]. No saturating
// float-to-integer conversion, and no rounded i64-to-float round trip.
fn integer(value: f64) -> Result<i64> {
    if !value.is_finite() || value.abs() > 4_503_599_627_370_496.0 || value.fract() != 0. {
        return Err(refused("unresolved exact integer conversion"));
    }
    if value == 0. {
        return Ok(0);
    }
    let bits = value.to_bits();
    let exponent = (bits >> 52) & 2047;
    let shift = u32::try_from(
        1075_u64
            .checked_sub(exponent)
            .ok_or_else(|| refused("integer exponent overflow"))?,
    )
    .map_err(|_| refused("integer exponent exceeds platform"))?;
    let magnitude = ((bits & ((1_u64 << 52) - 1)) | (1_u64 << 52)) >> shift;
    let magnitude = i64::try_from(magnitude).map_err(|_| refused("integer magnitude overflow"))?;
    Ok(if value.is_sign_negative() {
        -magnitude
    } else {
        magnitude
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enclosed_point_gauges_keep_original_arithmetic_bits() {
        for value in [-5., -2.0_f64.powi(-54), -0., 0., 0.25, 5.75] {
            for periodic in [[true; 3], [false; 3], [true, false, true]] {
                let point = Interval::point(value).unwrap();
                let out = GaugedSite::from_enclosed([point; 3], periodic).unwrap();
                for (axis, periodic) in periodic.into_iter().enumerate() {
                    let expected = if periodic {
                        point
                            .minus(Interval::point(value.floor()).unwrap())
                            .unwrap()
                    } else {
                        point
                    };
                    assert_eq!(out.fractional[axis].lo.to_bits(), expected.lo.to_bits());
                    assert_eq!(out.fractional[axis].hi.to_bits(), expected.hi.to_bits());
                    assert_eq!(
                        out.gauge[axis],
                        if periodic {
                            integer(value.floor()).unwrap()
                        } else {
                            0
                        }
                    );
                }
            }
        }
    }

    #[test]
    fn face_crossing_enclosures_keep_noncanonical_remainders() {
        for boundary in [-1_f64, 0., 1.] {
            let original = Interval {
                lo: boundary.next_down(),
                hi: boundary.next_up(),
            };
            let out = GaugedSite::from_enclosed([original; 3], [true; 3]).unwrap();
            let expected_gauge = integer(original.lo.floor()).unwrap();
            assert_eq!(out.gauge, [expected_gauge; 3]);
            for remainder in out.fractional {
                assert!(remainder.hi > 1.);
                let recovered = remainder
                    .plus(Interval::point(original.lo.floor()).unwrap())
                    .unwrap();
                assert!(recovered.lo <= original.lo && recovered.hi >= original.hi);
            }
        }
    }

    #[test]
    fn enclosed_gauges_refuse_invalid_or_unsupported_endpoints() {
        for value in [
            Interval {
                lo: 0.,
                hi: f64::NAN,
            },
            Interval {
                lo: f64::NEG_INFINITY,
                hi: 0.,
            },
            Interval { lo: 1., hi: 0. },
        ] {
            for periodic in [[true; 3], [false; 3]] {
                assert!(GaugedSite::from_enclosed([value; 3], periodic).is_err());
            }
        }
        for value in [
            Interval {
                lo: 0.,
                hi: 4_503_599_627_370_496.,
            },
            Interval {
                lo: -4_503_599_627_370_496.,
                hi: 0.,
            },
        ] {
            assert!(GaugedSite::from_enclosed([value; 3], [true; 3]).is_err());
            assert!(GaugedSite::from_enclosed([value; 3], [false; 3]).is_ok());
        }
    }

    #[test]
    fn uncertain_anchor_across_a_face_keeps_the_original_image_branch() {
        use crate::{Lattice, Site};
        use qemicore_common::units::Length;
        let ctx = Ctx::new();
        let crystal = Crystal::new(
            &ctx,
            Lattice::new([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]].map(|r| r.map(Length::bohr)))
                .unwrap(),
            [true; 3],
            vec![
                Site {
                    z: 1,
                    fractional: [1., 0., 0.],
                },
                Site {
                    z: 1,
                    fractional: [0.5, 0., 0.],
                },
            ],
        )
        .unwrap();
        let anchor = GaugedSite::from_enclosed(
            [
                Interval {
                    lo: 1_f64.next_down(),
                    hi: 1_f64.next_up(),
                },
                Interval::ZERO,
                Interval::ZERO,
            ],
            [true; 3],
        )
        .unwrap();
        let target = GaugedSite::from_enclosed(
            [
                Interval::point(0.5).unwrap(),
                Interval::ZERO,
                Interval::ZERO,
            ],
            [true; 3],
        )
        .unwrap();
        let geometry = Geometry::from_frame(
            Frame::new(crystal.lattice().vectors_bohr()).unwrap(),
            Settings {
                rotation: [[-1, 0, 0], [0, -1, 0], [0, 0, -1]],
                anchor: [0, 0],
                max_principal_strain: 0.,
                max_site_displacement: Length::bohr(0.),
            },
        )
        .unwrap();
        let pair = geometry
            .pair(Input::Stored(&crystal), &[anchor, target], 1, 1)
            .unwrap()
            .unwrap();
        assert_eq!(geometry.image(&pair, [1, 0, 0]).unwrap(), Some([1, 0, 0]));
    }

    #[test]
    fn exact_integer_decoding_and_image_transport_never_saturate() {
        for (value, expected) in [
            (0., 0),
            (-0., 0),
            (1., 1),
            (-1., -1),
            (4_503_599_627_370_496., 1_i64 << 52),
            (-4_503_599_627_370_496., -(1_i64 << 52)),
            (2_147_483_647., i64::from(i32::MAX)),
            (-2_147_483_648., i64::from(i32::MIN)),
        ] {
            assert_eq!(integer(value).unwrap(), expected);
        }
        for value in [
            f64::NAN,
            f64::INFINITY,
            0.5,
            -0.5,
            f64::from_bits(1),
            4_503_599_627_370_497.,
        ] {
            assert!(integer(value).is_err());
        }
        assert_eq!(transport(i32::MIN, 4_294_967_295).unwrap(), i32::MAX);
        assert!(transport(i32::MAX, 1).is_err());
        assert!(transport(i32::MIN, -1).is_err());
        assert!(transport(1, i64::MAX).is_err());
        assert!(bounded_image(2_147_483_648.).is_err());
        let pair = Pair {
            center: [Interval::ZERO; 3],
            gauge: [0; 3],
            bounds: [[i32::MIN, i32::MAX]; 3],
        };
        assert!(pair.trials().is_err());
    }
}

//! The one pseudo-random generator the simulators draw from.
//!
//! Measurement is the only place a noiseless simulator needs randomness, and
//! the determinism contract requires that the same job with the same seed produce the same
//! outcomes on every machine and at every thread count. A generator from the
//! operating system or from a dependency whose stream may change between
//! versions cannot promise that, so the generator is written here.
//!
//! # The generator
//!
//! [`SplitMix64`] is the SplitMix64 mixer of Steele, Lea and Flood (OOPSLA
//! 2014, "Fast splittable pseudorandom number generators"): a 64-bit counter
//! advanced by the odd constant `0x9E37_79B9_7F4A_7C15` and passed through a
//! bijective finaliser. Its period is `2^64` and output `k` is a function of
//! `seed + (k + 1)·γ` alone, which is what "counter-based" means in
//! `Ctx::seed`'s documentation: draw `k` of a stream can be recomputed without
//! the draws before it. It is not a cryptographic generator and is not used as
//! one.
//!
//! # The draw discipline
//!
//! Every `Measure` and every `Reset` of a circuit consumes exactly one draw,
//! in instruction order, **whether or not the outcome was random**. The draw
//! an instruction sees is therefore a function of the seed and of how many
//! measurements and resets precede it, and of nothing the state did. That is
//! what lets the statevector, stabilizer and matrix-product backends be
//! compared outcome for outcome on one seed instead of only in distribution.

/// The increment of the SplitMix64 counter: `2^64 / φ`, rounded to odd.
const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// SplitMix64: a 64-bit counter and a bijective output mix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// A stream started from `seed`. Every seed, zero included, is valid.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// The next 64 uniformly distributed bits.
    pub const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(GAMMA);
        mix(self.state)
    }

    /// The next uniform real in `[0, 1)`: the top 53 bits of a draw, scaled by
    /// `2^-53`, so every value is an exact multiple of `2^-53` and `1.0` is
    /// never returned.
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / 9_007_199_254_740_992.0;
        (self.next_u64() >> 11) as f64 * SCALE
    }
}

/// The SplitMix64 finaliser (Stafford's "Mix13" variant of the MurmurHash3
/// 64-bit finaliser), a bijection of `u64`.
const fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first five outputs for seed 1234567: the test vector commonly
    /// published for the generator, which the public-domain reference
    /// implementation (`splitmix64.c`, S. Vigna) produces.
    #[test]
    fn the_stream_matches_the_reference_implementation() {
        let mut rng = SplitMix64::new(1_234_567);
        let expected = [
            6_457_827_717_110_365_317_u64,
            3_203_168_211_198_807_973,
            9_817_491_932_198_370_423,
            4_593_380_528_125_082_431,
            16_408_922_859_458_223_821,
        ];
        for value in expected {
            assert_eq!(rng.next_u64(), value);
        }
    }

    #[test]
    fn reals_are_in_the_half_open_unit_interval_and_look_uniform() {
        let mut rng = SplitMix64::new(7);
        let draws = 200_000;
        let mut bins = [0u32; 10];
        let mut mean = 0.0;
        for _ in 0..draws {
            let x = rng.next_f64();
            assert!((0.0..1.0).contains(&x));
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "x is in [0, 1), so 10x floors to 0..=9"
            )]
            let bin = (x * 10.0) as usize;
            bins[bin] += 1;
            mean += x;
        }
        mean /= f64::from(draws);
        // The mean of n uniforms has standard deviation 1/sqrt(12 n) = 6.5e-4;
        // a bin count has standard deviation sqrt(n·0.1·0.9) = 134.
        assert!((mean - 0.5).abs() < 5.0 * 6.5e-4, "mean {mean}");
        for count in bins {
            assert!(
                (f64::from(count) - 20_000.0).abs() < 5.0 * 134.2,
                "{bins:?}"
            );
        }
    }
}

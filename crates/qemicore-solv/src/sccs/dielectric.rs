//! The density-dependent dielectric of the self-consistent continuum
//! (SCCS) and the quantum surface and volume built from the same switch.
//!
//! Everything here is a pointwise function of one electron density value.
//! Nothing knows about plane waves, grids or cells, which is why it lives
//! here, below both engines: the plane-wave continuum
//! (`qemicore_pw::solvation`, which re-exports this module as its
//! `dielectric`) and the Gaussian-basis one on a free-space grid
//! (`super::molecular`) evaluate the same switch on their own densities.
//! The grid-dependent parts — gradients, the Poisson inverse, the boundary
//! conditions — stay with each engine.
//!
//! # The switch
//!
//! Andreussi, Dabo and Marzari (2012), eqs. 38–43, with `x = ln ρ`,
//! `D = ln ρ_max − ln ρ_min` and `θ = 2π (ln ρ_max − x)/D ∈ [0, 2π]`:
//!
//! `h(ρ) = (θ − sin θ)/2π`, which is `0` for `ρ ≥ ρ_max` (inside the
//! solute) and `1` for `ρ ≤ ρ_min` (bulk solvent), and
//!
//! `ε(ρ) = exp(h(ρ) ln ε₀)`,
//!
//! the paper's `exp(t(ln ρ))` with `t = h ln ε₀`. Its derivative
//! `dh/dρ = −(1 − cos θ)/(D ρ)` vanishes at both ends of the window, so `ε`
//! has a continuous first derivative and is exactly flat outside
//! `[ρ_min, ρ_max]`: the generalised Poisson operator then differs from the
//! vacuum one only in a shell, which is what keeps the iterative solve
//! cheap.
//!
//! # Surface and volume
//!
//! The paper's eq. 64 turns the dielectric into a solute indicator,
//! `ϑ(ρ) = (ε₀ − ε(ρ))/(ε₀ − 1)`, `1` inside and `0` outside. The quantum
//! volume is `V = ∫ϑ(ρ)` (eq. 65) and the quantum surface is the
//! finite-difference shell of eq. 63,
//!
//! `S = ∫ f(ρ) |∇ρ|`, `f(ρ) = [ϑ(ρ + Δ/2) − ϑ(ρ − Δ/2)]/Δ`,
//!
//! written here with the sign that makes `S` positive for a `ϑ` that rises
//! with the density. For `ε₀ = 1` eq. 64 is `0/0`; its limit is `1 − h`,
//! which is used there, so the non-electrostatic terms remain defined (and
//! continuous in `ε₀`) when the electrostatics is switched off.

/// Smallest `ln ε₀` below which the solute indicator uses its `ε₀ → 1`
/// limit `1 − h` instead of eq. 64, whose numerator and denominator then
/// cancel to rounding.
pub const LIMIT_LOG_PERMITTIVITY: f64 = 1e-8;

/// The SCCS switching function between two density thresholds, with the
/// bulk permittivity it interpolates to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Switch {
    /// Density at and below which the medium is bulk solvent, in electrons/Bohr³.
    pub rho_min: f64,
    /// Density at and above which the medium is vacuum (solute), in electrons/Bohr³.
    pub rho_max: f64,
    /// Bulk static permittivity `ε₀ ≥ 1`.
    pub permittivity: f64,
}

/// The value and density derivative of a pointwise function.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Value {
    /// The function.
    pub value: f64,
    /// Its derivative with respect to the density, per electron/Bohr³.
    pub slope: f64,
}

impl Switch {
    /// Whether the thresholds and permittivity describe a usable switch:
    /// `0 < ρ_min < ρ_max`, both finite, and `ε₀ ≥ 1` finite.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.rho_min > 0.0
            && self.rho_max > self.rho_min
            && self.rho_max.is_finite()
            && self.permittivity >= 1.0
            && self.permittivity.is_finite()
    }

    /// `h(ρ)` and `dh/dρ`: `0` in the solute, `1` in the solvent.
    #[must_use]
    pub fn switch(&self, rho: f64) -> Value {
        if rho >= self.rho_max {
            return Value {
                value: 0.0,
                slope: 0.0,
            };
        }
        if rho <= self.rho_min {
            return Value {
                value: 1.0,
                slope: 0.0,
            };
        }
        let width = self.rho_max.ln() - self.rho_min.ln();
        let theta = std::f64::consts::TAU * (self.rho_max.ln() - rho.ln()) / width;
        Value {
            value: (theta - theta.sin()) / std::f64::consts::TAU,
            slope: -(1.0 - theta.cos()) / (width * rho),
        }
    }

    /// `ε(ρ) = exp(h(ρ) ln ε₀)` and `dε/dρ`.
    #[must_use]
    pub fn permittivity(&self, rho: f64) -> Value {
        let log = self.permittivity.ln();
        let h = self.switch(rho);
        // Exactly one in the solute and exactly ε₀ in the bulk solvent (not
        // exp∘ln of it), and exactly one everywhere when ε₀ = 1.
        let value = if rho >= self.rho_max || log == 0.0 {
            1.0
        } else if rho <= self.rho_min {
            self.permittivity
        } else {
            (h.value * log).exp()
        };
        Value {
            value,
            slope: value * log * h.slope,
        }
    }

    /// The solute indicator `ϑ(ρ)` of eq. 64 (its `ε₀ → 1` limit `1 − h`
    /// when `ln ε₀` is below [`LIMIT_LOG_PERMITTIVITY`]) and `dϑ/dρ`.
    #[must_use]
    pub fn solute(&self, rho: f64) -> Value {
        if self.permittivity.ln() < LIMIT_LOG_PERMITTIVITY {
            let h = self.switch(rho);
            return Value {
                value: 1.0 - h.value,
                slope: -h.slope,
            };
        }
        let e = self.permittivity(rho);
        let span = self.permittivity - 1.0;
        Value {
            value: (self.permittivity - e.value) / span,
            slope: -e.slope / span,
        }
    }

    /// The quantum-surface weight `f(ρ) = [ϑ(ρ + Δ/2) − ϑ(ρ − Δ/2)]/Δ` and
    /// `df/dρ`, for the finite-difference width `delta`.
    #[must_use]
    pub fn surface_weight(&self, rho: f64, delta: f64) -> Value {
        let upper = self.solute(rho + 0.5 * delta);
        let lower = self.solute(rho - 0.5 * delta);
        Value {
            value: (upper.value - lower.value) / delta,
            slope: (upper.slope - lower.slope) / delta,
        }
    }

    /// The interval of densities outside which every function of this
    /// switch is flat: `[ρ_min − Δ/2, ρ_max + Δ/2]` for the surface weight.
    #[must_use]
    pub fn window(&self, delta: f64) -> (f64, f64) {
        (self.rho_min - 0.5 * delta, self.rho_max + 0.5 * delta)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp, reason = "the flat regions are exact")]

    use super::*;

    const WATER: Switch = Switch {
        rho_min: 1e-4,
        rho_max: 5e-3,
        permittivity: 78.3,
    };

    fn derivative(f: impl Fn(f64) -> f64, x: f64) -> f64 {
        let h = 1e-6 * x;
        (8.0 * (f(x + h) - f(x - h)) - (f(x + 2.0 * h) - f(x - 2.0 * h))) / (12.0 * h)
    }

    #[test]
    fn the_permittivity_runs_from_one_in_the_solute_to_the_bulk_value_in_the_solvent() {
        assert_eq!(WATER.permittivity(1e-2).value, 1.0);
        assert_eq!(WATER.permittivity(5e-3).value, 1.0);
        assert_eq!(WATER.permittivity(1e-4).value, 78.3);
        assert_eq!(WATER.permittivity(-1e-6).value, 78.3);
        assert_eq!(WATER.permittivity(1e-2).slope, 0.0);
        let mut last = 1.0;
        for k in 1..100 {
            let rho = 5e-3 * (1e-4_f64 / 5e-3).powf(f64::from(k) / 100.0);
            let e = WATER.permittivity(rho).value;
            assert!(e > last, "monotone in the window");
            last = e;
        }
    }

    #[test]
    fn every_slope_is_the_derivative_of_its_value() {
        for rho in [1.2e-4, 3e-4, 1e-3, 2.5e-3, 4.9e-3] {
            let e = WATER.permittivity(rho);
            let numeric = derivative(|r| WATER.permittivity(r).value, rho);
            assert!((e.slope - numeric).abs() < 1e-6 * numeric.abs(), "{rho}");
            let s = WATER.solute(rho);
            let numeric = derivative(|r| WATER.solute(r).value, rho);
            assert!((s.slope - numeric).abs() < 1e-6 * numeric.abs(), "{rho}");
            let f = WATER.surface_weight(rho, 1e-4);
            let numeric = derivative(|r| WATER.surface_weight(r, 1e-4).value, rho);
            assert!((f.slope - numeric).abs() < 1e-5 * numeric.abs(), "{rho}");
        }
    }

    #[test]
    fn the_slope_vanishes_at_both_thresholds_so_the_switch_is_smooth() {
        let near_max = WATER.permittivity(5e-3 * (1.0 - 1e-9)).slope;
        let near_min = WATER.permittivity(1e-4 * (1.0 + 1e-9)).slope;
        assert!(near_max.abs() < 1e-12 && near_min.abs() < 1e-8);
    }

    #[test]
    fn unit_permittivity_is_exactly_vacuum_and_keeps_a_finite_cavity() {
        let vacuum = Switch {
            permittivity: 1.0,
            ..WATER
        };
        for rho in [1e-5, 1e-4, 1e-3, 5e-3, 1e-2] {
            assert_eq!(vacuum.permittivity(rho).value, 1.0);
            assert_eq!(vacuum.permittivity(rho).slope, 0.0);
        }
        let limit = vacuum.solute(1e-3).value;
        let near = Switch {
            permittivity: 1.0 + 1e-5,
            ..WATER
        }
        .solute(1e-3)
        .value;
        assert!((limit - near).abs() < 1e-5, "{limit} {near}");
        assert!((0.0..1.0).contains(&limit));
    }
}

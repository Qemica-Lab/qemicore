//! Shared, parent-funded Bravais geometry and allocation-free uniform regridding.
use super::{Ctx, Grid, Length, MAX_POINTS, Result, invalid};
use qemicore_pbc::{
    Lattice,
    voronoi::{self, Cell},
};
use std::sync::Arc;

/// Retained allowance for immutable sample/period geometry, weights and ownership.
pub const BRAVAIS_RETAINED_BYTES: u64 = 4096;
/// Construction peak, including the retained geometry and native face workspace.
pub const BRAVAIS_WORKSPACE_BYTES: u64 = BRAVAIS_RETAINED_BYTES + voronoi::WORKSPACE_BYTES;

#[derive(Debug)]
pub(super) struct Geometry {
    pub sample: Cell,
    pub period: Cell,
    pub weights: [f64; voronoi::MAX_FACES],
    _memory: Ctx,
}

impl Grid {
    /// Construct a fully periodic regular Bravais sample grid, with no endpoints repeated.
    /// Ordered steps are Cartesian vectors; the period vectors are steps times counts.
    /// Uses native Voronoi faces, never a six-neighbor approximation to a skew metric.
    /// The caller-owned geometry remains charged to `ctx` until its last clone drops;
    /// partition/population workspace quotes exclude this separately owned storage.
    /// # Errors
    /// Refuses invalid counts/coordinates/lattices, unresolved or excessive native
    /// face work, nonrepresentable positive flux weights, memory exhaustion or cancellation.
    pub fn bravais(
        ctx: &Ctx,
        origin: [Length; 3],
        steps: [[Length; 3]; 3],
        counts: [usize; 3],
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        let len = count(counts)?;
        let lattice = Lattice::new(steps)?;
        let period = Lattice::new(std::array::from_fn(|a| {
            steps[a].map(|x| Length::bohr(x.as_bohr() * counts[a] as f64))
        }))?;
        let memory = ctx.reserve_memory(BRAVAIS_RETAINED_BYTES)?;
        let sample = voronoi::build(ctx, &lattice)?;
        let period = voronoi::build(ctx, &period)?;
        let mut weights = [0.; voronoi::MAX_FACES];
        let max = sample
            .faces()
            .iter()
            .map(|f| f.area_bohr2 / f.distance_bohr)
            .fold(0., f64::max);
        for (w, f) in weights.iter_mut().zip(sample.faces()) {
            *w = (f.area_bohr2 / f.distance_bohr) / max;
            if !w.is_finite() || *w <= 0. {
                return Err(invalid("Bravais face flux is not representable"));
            }
        }
        let grid = Self {
            origin: origin.map(Length::as_bohr),
            spacing: steps.map(|v| v.into_iter().fold(0_f64, |r, x| r.hypot(x.as_bohr()))),
            counts,
            len,
            volume: lattice.volume_bohr3(),
            metric: [0.; 3],
            periodic: true,
            bravais: Some(Arc::new(Geometry {
                sample,
                period,
                weights,
                _memory: memory,
            })),
            sample_scale: 1.,
        };
        grid.validate_bravais()?;
        ctx.check_cancelled()?;
        Ok(grid)
    }

    /// Actual partition convention, including explicit Bravais versus legacy geometry.
    #[must_use]
    pub fn method(&self) -> &'static str {
        if self.bravais.is_some() {
            super::BRAVAIS_METHOD
        } else if self.periodic {
            super::PERIODIC_METHOD
        } else {
            super::METHOD
        }
    }

    /// Whether native Bravais Voronoi geometry was explicitly requested.
    #[must_use]
    pub fn is_bravais(&self) -> bool {
        self.bravais.is_some()
    }

    /// Ordered Cartesian step vectors in Bohr, without axis fitting or rotation.
    #[must_use]
    pub fn steps_bohr(&self) -> [[f64; 3]; 3] {
        self.bravais.as_ref().map_or_else(
            || {
                std::array::from_fn(|a| {
                    std::array::from_fn(|b| if a == b { self.spacing[a] } else { 0. })
                })
            },
            |g| {
                g.sample
                    .lattice()
                    .vectors_bohr()
                    .map(|v| v.map(|x| x * self.sample_scale))
            },
        )
    }

    /// Actual ordered period vectors for Bravais grids; legacy geometry is implicit.
    #[must_use]
    pub fn bravais_cell(&self) -> Option<&Cell> {
        self.bravais.as_ref().map(|g| &g.period)
    }

    /// Resolved sample Voronoi geometry, uniformly scaled to this grid's spacing.
    /// # Errors
    /// Refuses scaled geometry outside the native lattice or diagnostic domain.
    pub fn sample_cell(&self) -> Result<Option<Cell>> {
        self.bravais
            .as_ref()
            .map(|g| g.sample.scaled(self.sample_scale))
            .transpose()
    }

    /// Subdivide with explicit funding for any changed Bravais aspect ratio.
    /// Uniform subdivision and legacy grids allocate no new geometry.
    /// # Errors
    /// Uses the same domain/refusal rules as `subdivide` and `bravais`.
    pub fn subdivide_with_ctx(&self, ctx: &Ctx, divisions: [usize; 3]) -> Result<Self> {
        ctx.check_cancelled()?;
        if !self.is_bravais() || divisions == [divisions[0]; 3] {
            return self.subdivide(divisions);
        }
        let counts = self.divided_counts(divisions)?;
        let old = self.steps_bohr();
        let steps = std::array::from_fn::<_, 3, _>(|a| old[a].map(|x| x / divisions[a] as f64));
        let mut origin = self.origin;
        for a in 0..3 {
            for (b, o) in origin.iter_mut().enumerate() {
                *o += 0.5 * (steps[a][b] - old[a][b]);
            }
        }
        Self::bravais(
            ctx,
            origin.map(Length::bohr),
            steps.map(|v| v.map(Length::bohr)),
            counts,
        )
    }

    pub(super) fn subdivide_bravais(&self, divisions: [usize; 3]) -> Result<Self> {
        if divisions != [divisions[0]; 3] {
            return Err(invalid(
                "anisotropic Bravais subdivision requires subdivide_with_ctx",
            ));
        }
        let mut grid = self.uniform_refine(divisions[0])?;
        if divisions[0] != 1 {
            let old = self.steps_bohr();
            let new = grid.steps_bohr();
            for a in 0..3 {
                for b in 0..3 {
                    grid.origin[b] += 0.5 * (new[a][b] - old[a][b]);
                }
            }
            grid.validate_bravais()?;
        }
        Ok(grid)
    }

    fn divided_counts(&self, divisions: [usize; 3]) -> Result<[usize; 3]> {
        let mut counts = self.counts;
        for a in 0..3 {
            counts[a] = counts[a]
                .checked_mul(divisions[a])
                .ok_or_else(|| invalid("grid subdivision overflow"))?;
        }
        count(counts)?;
        Ok(counts)
    }

    fn uniform_refine(&self, division: usize) -> Result<Self> {
        let mut grid = self.clone();
        grid.counts = self.divided_counts([division; 3])?;
        grid.len = count(grid.counts)?;
        grid.sample_scale /= division as f64;
        grid.spacing = grid.spacing.map(|h| h / division as f64);
        let cell = grid.sample_cell()?.expect("Bravais geometry");
        grid.volume = cell.lattice().volume_bohr3();
        grid.validate_bravais()?;
        Ok(grid)
    }

    pub(super) fn refine_periodic(&self) -> Result<Self> {
        if self.is_bravais() {
            return self.uniform_refine(2);
        }
        Self::periodic(
            self.origin.map(Length::bohr),
            self.spacing.map(|h| Length::bohr(h / 2.)),
            self.counts.map(|n| n.saturating_mul(2)),
        )
    }

    pub(super) fn phase_periodic(&self, mask: usize) -> Result<Self> {
        let mut origin = self.origin;
        if !self.is_bravais() {
            for (a, o) in origin.iter_mut().enumerate() {
                if mask & (1 << a) != 0 {
                    let shifted = *o + self.spacing[a] / 2.;
                    if shifted <= *o {
                        return Err(invalid("periodic half-step phase is not representable"));
                    }
                    *o = shifted;
                }
            }
            return Self::periodic(origin.map(Length::bohr), self.spacing(), self.counts);
        }
        for (a, step) in self.steps_bohr().iter().enumerate() {
            if mask & (1 << a) != 0 {
                for b in 0..3 {
                    origin[b] += step[b] / 2.;
                }
            }
        }
        let mut grid = self.clone();
        grid.origin = origin;
        grid.validate_bravais()?;
        Ok(grid)
    }

    pub(super) fn bravais_bounds(&self) -> [[Length; 3]; 2] {
        let steps = self.steps_bohr();
        std::array::from_fn(|end| {
            std::array::from_fn(|b| {
                let mut x = self.origin[b];
                for (a, step) in steps.iter().enumerate() {
                    let p = -0.5 * step[b];
                    let q = (self.counts[a] as f64 - 0.5) * step[b];
                    x += if end == 0 { p.min(q) } else { p.max(q) };
                }
                Length::bohr(x)
            })
        })
    }

    fn validate_bravais(&self) -> Result<()> {
        let steps = self.steps_bohr();
        let bounds: [f64; 3] = std::array::from_fn(|b| {
            self.origin[b].abs()
                + (0..3)
                    .map(|a| self.counts[a] as f64 * steps[a][b].abs())
                    .sum::<f64>()
        });
        if bounds.iter().any(|x| !x.is_finite())
            || !self.volume.is_finite()
            || self.volume <= 0.
            || steps
                .iter()
                .any(|v| !(0..3).any(|b| bounds[b] + v[b].abs() / 2. > bounds[b]))
        {
            return Err(invalid(
                "Bravais coordinates or half steps are not representable",
            ));
        }
        Ok(())
    }
}

fn count(counts: [usize; 3]) -> Result<usize> {
    counts.into_iter().try_fold(1usize, |n, c| {
        n.checked_mul(c)
            .filter(|&p| c >= 2 && p <= MAX_POINTS)
            .ok_or_else(|| invalid("grid counts outside the native domain"))
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn fixed_metadata_fits_retained_and_stack_allowances() {
        assert!(
            u64::try_from(size_of::<super::Geometry>() + 256).unwrap()
                <= super::BRAVAIS_RETAINED_BYTES
        );
        assert!(size_of::<super::Grid>() <= 160);
    }
}

use super::{
    math::{Block, Mat3, sum, vector},
    unresolved,
};
use crate::{Crystal, symmetry::lifted::SiteImage};
use qemicore_common::{Result, ctx::Ctx};

/// Additional unwrapped observation of a fitted variable site, in the source lattice.
#[derive(Debug, Clone, Copy)]
pub struct Observation {
    /// Existing source-crystal site whose fitted coordinate is shared.
    pub site: usize,
    /// Original fractional observation; retained separately, never averaged away.
    pub fractional: [f64; 3],
}

pub(super) struct Layout<'a> {
    pub original: &'a [Observation],
    pub weights: Vec<u32>,
    pub count: u32,
    transformed: Vec<[f64; 3]>,
    offsets: Vec<usize>,
    order: Vec<usize>,
}

impl<'a> Layout<'a> {
    pub(super) fn new(
        ctx: &Ctx,
        crystal: &Crystal,
        images: &[SiteImage],
        transform: Mat3,
        original: &'a [Observation],
    ) -> Result<Self> {
        let n = crystal.sites().len();
        let count = n
            .checked_add(original.len())
            .and_then(|v| u32::try_from(v).ok())
            .filter(|v| v.checked_add(2).is_some())
            .ok_or_else(|| unresolved("observation count domain"))?;
        let mut weights = vec![1_u32; n];
        let mut transformed = Vec::with_capacity(original.len());
        for observation in original {
            ctx.check_cancelled()?;
            if observation.site >= n || observation.fractional.iter().any(|v| !v.is_finite()) {
                return Err(unresolved("invalid additional observation"));
            }
            crystal.lattice().cartesian(observation.fractional)?;
            weights[observation.site] = weights[observation.site]
                .checked_add(1)
                .ok_or_else(|| unresolved("observation weight overflow"))?;
            let point = vector(transform, observation.fractional);
            if point.iter().any(|v| !v.is_finite()) {
                return Err(unresolved("observation frame overflow"));
            }
            transformed.push(point);
        }
        for block in images.chunks(n) {
            for (i, image) in block.iter().enumerate() {
                ctx.check_cancelled()?;
                if weights[i] != weights[image.target] {
                    return Err(unresolved(
                        "observation weights are not invariant under the action",
                    ));
                }
            }
        }
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0_usize);
        for &weight in &weights {
            ctx.check_cancelled()?;
            let next = offsets
                .last()
                .copied()
                .unwrap()
                .checked_add(weight as usize)
                .ok_or_else(|| unresolved("observation index overflow"))?;
            offsets.push(next);
        }
        let mut order = vec![0; count as usize];
        let mut cursors = offsets[..n].to_vec();
        for (site, cursor) in cursors.iter_mut().enumerate() {
            ctx.check_cancelled()?;
            order[*cursor] = site;
            *cursor += 1;
        }
        for (i, observation) in original.iter().enumerate() {
            ctx.check_cancelled()?;
            let cursor = &mut cursors[observation.site];
            order[*cursor] = n + i;
            *cursor += 1;
        }
        Ok(Self {
            original,
            weights,
            count,
            transformed,
            offsets,
            order,
        })
    }

    pub(super) fn point(&self, source: &[[f64; 3]], index: usize) -> (usize, [f64; 3]) {
        if index < source.len() {
            (index, source[index])
        } else {
            let extra = index - source.len();
            (self.original[extra].site, self.transformed[extra])
        }
    }

    pub(super) fn wanted(
        &self,
        ctx: &Ctx,
        source: &[[f64; 3]],
        input: &[Block],
        scale: f64,
    ) -> Result<Vec<[f64; 3]>> {
        let mut wanted = vec![[0.; 3]; source.len()];
        for (site, point) in wanted.iter_mut().enumerate() {
            let indices = &self.order[self.offsets[site]..self.offsets[site + 1]];
            for (axis, value) in point.iter_mut().enumerate() {
                let raw = |index: usize| -> Result<f64> {
                    ctx.check_cancelled()?;
                    let (_, original) = self.point(source, index);
                    Ok(original[axis]
                        + (0.5 * input[index + 2][axis][3] + 0.5 * input[index + 2][3][axis])
                            / scale)
                };
                *value = if indices.len() == 1 {
                    raw(indices[0])?
                } else {
                    sum(indices.iter().map(|&index| raw(index)))? / f64::from(self.weights[site])
                };
            }
        }
        Ok(wanted)
    }
}

//! Stream complete candidate origins with global work accounting.
use super::{Limits, Op, Origin, System, math, unresolved};
use qemicore_common::{Result, ctx::Ctx};

pub(super) struct Work<'a> {
    pub(super) ctx: &'a Ctx,
    pub(super) denominator: i128,
    pub(super) candidates: u64,
    pub(super) pair_tests: u64,
    limits: Limits,
    pairs: Ctx,
    origins: Ctx,
    inclusion: bool,
}

impl<'a> Work<'a> {
    pub(super) fn new(ctx: &'a Ctx, limits: Limits, denominator: i128) -> Self {
        Self {
            ctx,
            limits,
            denominator,
            candidates: 0,
            pair_tests: 0,
            pairs: ctx.child("pairs"),
            origins: ctx.child("candidates"),
            inclusion: false,
        }
    }

    pub(super) fn for_inclusion(ctx: &'a Ctx, limits: Limits, denominator: i128) -> Self {
        Self {
            inclusion: true,
            ..Self::new(ctx, limits, denominator)
        }
    }

    pub(super) fn pair(&mut self) -> Result<()> {
        self.ctx.check_cancelled()?;
        if self.pair_tests == self.limits.max_pair_tests {
            return Err(unresolved("operation-pair comparison ceiling reached"));
        }
        self.pair_tests += 1;
        self.pairs.progress(Some(self.pair_tests), None, None);
        self.ctx.check_cancelled()
    }

    pub(super) fn test(
        &mut self,
        source: &[Op],
        target: &[Op],
        origin: [i128; 3],
        factor: i128,
    ) -> Result<Option<Origin>> {
        self.ctx.check_cancelled()?;
        if self.candidates == self.limits.max_candidates {
            return Err(unresolved("candidate-origin ceiling reached"));
        }
        self.candidates += 1;
        self.origins.progress(Some(self.candidates), None, None);
        self.ctx.check_cancelled()?;
        let denominator = math::mul(self.denominator, factor)?;
        let mut used = [false; 384];
        for op in source {
            self.ctx.check_cancelled()?;
            let mut shifted = [0; 3];
            for (axis, t) in shifted.iter_mut().enumerate() {
                *t = math::mul(op.translation[axis], factor)?;
                for (j, &coordinate) in origin.iter().enumerate() {
                    let coefficient =
                        math::sub(i128::from(op.rotation[axis][j]), i128::from(axis == j))?;
                    *t = math::add(*t, math::mul(coefficient, coordinate)?)?;
                }
                *t = t.rem_euclid(denominator);
            }
            let mut found = false;
            for (j, reference) in target.iter().enumerate() {
                self.pair()?;
                // Canonicalization rejects duplicate affine operations. A fixed
                // origin shift is injective, so inclusion needs only membership.
                // Keep the legacy mask and visit order unchanged for equality.
                if (!self.inclusion && used[j]) || op.rotation != reference.rotation {
                    continue;
                }
                let mut equal = true;
                for (axis, &t) in shifted.iter().enumerate() {
                    if t != math::mul(reference.translation[axis], factor)? {
                        equal = false;
                        break;
                    }
                }
                if equal {
                    if !self.inclusion {
                        used[j] = true;
                    }
                    found = true;
                    break;
                }
            }
            if !found {
                return Ok(None);
            }
        }
        Ok(Some(math::reduced(origin, denominator)))
    }

    pub(super) fn enumerate(
        &mut self,
        source: &[Op],
        target: &[Op],
        system: &System,
        rhs: &mut [i128; 3],
        depth: usize,
    ) -> Result<Option<Origin>> {
        self.ctx.check_cancelled()?;
        if depth == system.rank() {
            let (origin, factor) = math::solve(system, *rhs, self.denominator)?;
            return self.test(source, target, origin, factor);
        }
        let constraint = system.constraints[depth];
        let mut low = -1;
        let mut high = 1;
        for coefficient in constraint.row {
            if coefficient < 0 {
                low = math::add(low, i128::from(coefficient))?;
            } else {
                high = math::add(high, i128::from(coefficient))?;
            }
        }
        for reference in target {
            self.ctx.check_cancelled()?;
            if reference.rotation != source[constraint.operation].rotation {
                continue;
            }
            let delta = math::sub(
                reference.translation[constraint.axis],
                source[constraint.operation].translation[constraint.axis],
            )?;
            for image in low..=high {
                self.ctx.check_cancelled()?;
                rhs[depth] = math::add(delta, math::mul(image, self.denominator)?)?;
                if let Some(origin) = self.enumerate(source, target, system, rhs, depth + 1)? {
                    return Ok(Some(origin));
                }
            }
        }
        Ok(None)
    }
}

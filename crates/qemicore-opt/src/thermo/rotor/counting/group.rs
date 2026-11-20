use super::{Ctx, ModelOperation, ProperOperation, Result, invalid, unreachable};
use std::collections::BTreeSet;

pub(super) struct Budget {
    maximum: u64,
    used: u64,
}
impl Budget {
    pub(super) fn new(maximum: u64) -> Self {
        Self { maximum, used: 0 }
    }
    pub(super) fn used(&self) -> u64 {
        self.used
    }
    fn visit(&mut self, ctx: &Ctx) -> Result<()> {
        ctx.check_cancelled()?;
        if self.used == self.maximum {
            return Err(unreachable(
                "complete permutation closure within composition ceiling",
                format!("{} products; no partial count", self.used),
            ));
        }
        self.used += 1;
        Ok(())
    }
}

pub(super) fn check_external(
    ctx: &Ctx,
    operations: &[ProperOperation],
    budget: &mut Budget,
) -> Result<()> {
    let admitted: BTreeSet<_> = operations
        .iter()
        .map(|op| op.permutation.as_slice())
        .collect();
    for (i, a) in operations.iter().enumerate() {
        for b in operations {
            budget.visit(ctx)?;
            let product: Vec<_> = b.permutation.iter().map(|&j| a.permutation[j]).collect();
            if !admitted.contains(product.as_slice()) {
                return Err(invalid(
                    "admitted proper permutations are not closed; no smaller subgroup is selected",
                ));
            }
        }
        ctx.progress(Some(i as u64), None, None);
        ctx.check_cancelled()?;
    }
    Ok(())
}

pub(super) fn check_axes(axes: &[[usize; 2]], generators: &[Vec<usize>]) -> Result<()> {
    for generator in generators {
        for axis in axes {
            let mut image = axis.map(|i| generator[i]);
            image.sort_unstable();
            if axes.binary_search(&image).is_err() {
                return Err(invalid(
                    "a motion exchanges a selected axis with a frozen axis; select a closed coordinate family",
                ));
            }
        }
    }
    Ok(())
}

pub(super) fn complete(
    ctx: &Ctx,
    atoms: usize,
    generators: &mut Vec<Vec<usize>>,
    operations: &[ModelOperation],
    budget: &mut Budget,
) -> Result<(Vec<Vec<usize>>, Vec<Vec<usize>>)> {
    let admitted: BTreeSet<_> = operations
        .iter()
        .map(|op| op.permutation.as_slice())
        .collect();
    let identity: Vec<_> = (0..atoms).collect();
    if !admitted.contains(identity.as_slice())
        || generators.iter().any(|p| !admitted.contains(p.as_slice()))
    {
        return Err(invalid(
            "reference generators must belong to the complete admitted model set",
        ));
    }
    let mut compound = Vec::new();
    loop {
        let generated = generate(ctx, atoms, generators, &admitted, budget)?;
        let missing = operations
            .iter()
            .find(|op| generated.binary_search(&op.permutation).is_err());
        let Some(missing) = missing else {
            generators.sort();
            compound.sort();
            return Ok((generated, compound));
        };
        generators.push(missing.permutation.clone());
        compound.push(missing.permutation.clone());
    }
}

fn generate(
    ctx: &Ctx,
    atoms: usize,
    generators: &[Vec<usize>],
    admitted: &BTreeSet<&[usize]>,
    budget: &mut Budget,
) -> Result<Vec<Vec<usize>>> {
    let identity: Vec<_> = (0..atoms).collect();
    let mut elements = vec![identity.clone()];
    let mut seen = BTreeSet::from([identity]);
    let mut cursor = 0;
    while cursor < elements.len() {
        ctx.check_cancelled()?;
        for generator in generators {
            budget.visit(ctx)?;
            let product: Vec<_> = elements[cursor].iter().map(|&i| generator[i]).collect();
            if !admitted.contains(product.as_slice()) {
                return Err(invalid(
                    "admitted model permutations are not closed; no subgroup is selected or enlarged",
                ));
            }
            if !seen.contains(&product) {
                seen.insert(product.clone());
                elements.push(product);
            }
        }
        ctx.progress(Some(cursor as u64), None, None);
        ctx.check_cancelled()?;
        cursor += 1;
    }
    elements.sort();
    Ok(elements)
}

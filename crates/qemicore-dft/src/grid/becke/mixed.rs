//! Mixed nuclear derivatives of atom-attached Becke partition weights.
//!
//! Both nuclear directions are affine, in Bohr per dimensionless parameter.
//! A sample point follows its owner in both directions. Atomic sizes and the
//! partition topology stay fixed. This differentiates the partition only, not
//! radial/angular rules, pruning, an XC energy or a relaxed KS reference.

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_mol::Point;
use qemicore_tensor::{dual::HyperDual, scalar::Scalar, workspace::Reservation};

use super::{Partition, distance_generic, partition_weight};

/// Bounded atom count for the streamed second-order partition kernel.
pub const MAX_ATOMS: usize = 256;

/// Prepared two-direction geometry and reusable point scratch.
///
/// All allocated arrays remain reserved until drop. The borrowed partition and
/// input directions are caller-owned; the latter are copied into the seeds.
/// Evaluation uses the existing scalar-generic Becke kernel in its fixed order.
pub struct Direction<'a> {
    ctx: &'a Ctx,
    partition: &'a Partition,
    centers: Vec<[HyperDual; 3]>,
    inverse: Vec<HyperDual>,
    distances: Vec<HyperDual>,
    cells: Vec<HyperDual>,
    _memory: Reservation<'a>,
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "becke.mixed".into(),
        message: message.into(),
    }
}

fn finite(x: HyperDual) -> bool {
    [
        x.value.value,
        x.value.derivative,
        x.derivative.value,
        x.derivative.derivative,
    ]
    .iter()
    .all(|x| x.is_finite())
}

fn numeric() -> QError {
    QError::Numeric {
        operation: "becke.mixed".into(),
        message: "nonfinite mixed partition derivative".into(),
    }
}

/// Combined prepared geometry and reusable scratch, rounded to whole MiB.
///
/// # Errors
/// Refuses zero atoms or more than [`MAX_ATOMS`]. The bound limits the
/// uncancellable inner partition traversal; preparation checks every row.
pub fn workspace_bytes(atoms: usize) -> Result<u64> {
    if !(1..=MAX_ATOMS).contains(&atoms) {
        return Err(invalid("requires 1..=256 distinct nuclei"));
    }
    let bytes = ((atoms * atoms + 5 * atoms) * std::mem::size_of::<HyperDual>()) as u64;
    Ok(bytes.div_ceil(1 << 20) * (1 << 20))
}

impl<'a> Direction<'a> {
    /// Prepare fixed affine directions over the partition's ordered nuclei.
    ///
    /// # Errors
    /// Refuses invalid sizes, nonfinite directions/geometry, coincident nuclei,
    /// nonfinite seeded inverse distances, memory exhaustion and cancellation.
    pub fn new(
        ctx: &'a Ctx,
        partition: &'a Partition,
        first: &[[f64; 3]],
        second: &[[f64; 3]],
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        let n = partition.centers().len();
        let bytes = workspace_bytes(n)?;
        if first.len() != n
            || second.len() != n
            || first.iter().chain(second).flatten().any(|x| !x.is_finite())
            || partition
                .centers()
                .iter()
                .any(|p| ![p.x, p.y, p.z].iter().all(|x| x.is_finite()))
        {
            return Err(invalid(
                "finite centres and two matching finite nuclear directions required",
            ));
        }
        let memory = Reservation::new(ctx, bytes)?;
        let stage = ctx.stage("becke-mixed-prepare");
        stage.check_cancelled()?;
        let centers: Vec<[HyperDual; 3]> = partition
            .centers()
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let xyz = [p.x, p.y, p.z];
                std::array::from_fn(|a| HyperDual::directions(xyz[a], first[i][a], second[i][a]))
            })
            .collect();
        let mut inverse = vec![HyperDual::ZERO; n * n];
        for i in 0..n {
            stage.check_cancelled()?;
            for j in 0..n {
                if i == j {
                    continue;
                }
                let distance = distance_generic(centers[i], centers[j]);
                if distance.value.value <= 0.0 || !distance.value.value.is_finite() {
                    return Err(invalid("nuclei must have finite positive pair distances"));
                }
                let value = HyperDual::ONE / distance;
                if !finite(value) {
                    return Err(numeric());
                }
                inverse[i * n + j] = value;
            }
        }
        stage.check_cancelled()?;
        Ok(Self {
            ctx,
            partition,
            centers,
            inverse,
            distances: vec![HyperDual::ZERO; n],
            cells: vec![HyperDual::ZERO; n],
            _memory: memory,
        })
    }

    /// Weight and both first derivatives and the mixed second derivative.
    ///
    /// Channels follow [`HyperDual`], with no factorial in the mixed channel.
    /// At a nucleus the thrice-smoothed partition is flat through second order,
    /// so its limiting constant is returned without differentiating `sqrt(0)`.
    /// Each call overwrites all scratch; an error does not poison later calls.
    ///
    /// # Errors
    /// Refuses invalid owners/nonfinite points, nonfinite output and cancellation.
    pub fn weight(&mut self, owner: usize, point: Point) -> Result<HyperDual> {
        self.ctx.check_cancelled()?;
        if owner >= self.centers.len() || ![point.x, point.y, point.z].iter().all(|x| x.is_finite())
        {
            return Err(invalid("finite point and valid owner required"));
        }
        if self.centers.len() == 1 {
            return Ok(HyperDual::ONE);
        }
        if let Some(atom) = self.partition.centers().iter().position(|c| *c == point) {
            return Ok(if atom == owner {
                HyperDual::ONE
            } else {
                HyperDual::ZERO
            });
        }
        let xyz = [point.x, point.y, point.z];
        let p = std::array::from_fn(|a| {
            HyperDual::directions(
                xyz[a],
                self.centers[owner][a].value.derivative,
                self.centers[owner][a].derivative.value,
            )
        });
        let result = partition_weight(
            &self.centers,
            &self.inverse,
            &self.partition.adjustment,
            owner,
            p,
            &mut self.distances,
            &mut self.cells,
        );
        self.ctx.check_cancelled()?;
        // The value kernel's zero-total fallback must not hide overflow/NaNs
        // in distances or raw cells during a differentiated evaluation.
        if !finite(result)
            || self
                .distances
                .iter()
                .chain(&self.cells)
                .any(|&x| !finite(x))
        {
            return Err(numeric());
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests;

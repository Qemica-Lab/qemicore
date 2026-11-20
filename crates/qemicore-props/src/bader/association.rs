//! Explicit geometric site labels for existing periodic basins.
//!
//! Every maximum-plateau sample must name the same unique site within a supplied
//! minimum-image radius. No basin population, nuclear charge, valence convention,
//! chemical topology or physical accuracy is inferred or modified.

use super::{Ctx, Grid, Length, MAX_POINTS, Partition, Reservation, Result, finite, invalid};

/// Structural bound on ordered supplied sites, not an accuracy parameter.
pub const MAX_SITES: usize = 128;
/// Versioned orthogonal minimum-image and all-maximum-sample convention.
pub const METHOD: &str = "periodic-orthogonal-all-maxima-unique-radius/1";
/// Versioned native Bravais image and all-maximum-sample convention.
pub const BRAVAIS_METHOD: &str = "periodic-bravais-all-maxima-unique-radius/1";

/// Evidence for a single basin, in the partition's original basin order.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Assignment {
    /// Smallest flat index in this maximum plateau.
    pub representative: usize,
    /// Unique site index only after every gate passes.
    pub site: Option<usize>,
    /// Number of maximum samples checked, including rejected samples.
    pub checked_points: usize,
    /// Samples falling outside every supplied site's radius.
    pub outside_points: usize,
    /// Samples falling inside at least two distinct sites' radii.
    pub overlapping_points: usize,
    /// Individually unique samples disagree on the site index.
    pub inconsistent_sites: bool,
    /// Two or more otherwise accepted basins select this same site.
    pub multiple_maxima: bool,
}

impl Assignment {
    fn locally_unique(self) -> bool {
        self.checked_points > 0
            && self.outside_points == 0
            && self.overlapping_points == 0
            && !self.inconsistent_sites
    }
}

/// Ordered association evidence with storage charged until this value is dropped.
/// The supplied partition and any population/field arrays have separate owners.
#[derive(Debug)]
pub struct Association<'ctx> {
    /// Original ordered site positions, not silently replaced by wrapped copies.
    pub sites: Vec<[Length; 3]>,
    /// Explicit requested closed-ball radius.
    pub radius: Length,
    /// Ordered period-vector lengths (Cartesian directions for legacy grids).
    pub cell_lengths: [Length; 3],
    /// Actual ordered Bravais period vectors; absent for legacy orthogonal geometry.
    pub cell_vectors: Option<[[Length; 3]; 3]>,
    /// All basins, including every nonassigned maximum plateau.
    pub basins: Vec<Assignment>,
    /// Unique basin index per site, absent for missing or conflicting assignments.
    pub site_basins: Vec<Option<usize>>,
    _memory: Reservation<'ctx>,
}

impl Association<'_> {
    /// Actual minimum-image geometry and assignment convention.
    #[must_use]
    pub fn method(&self) -> &'static str {
        if self.cell_vectors.is_some() {
            BRAVAIS_METHOD
        } else {
            METHOD
        }
    }
}

/// Additional retained/scratch peak; the existing partition is not included.
///
/// # Errors
/// Refuses zero/excessive basin/site counts and allocation-size overflow.
pub fn workspace_bytes(basins: usize, sites: usize) -> Result<u64> {
    if !(1..=MAX_POINTS).contains(&basins) || !(1..=MAX_SITES).contains(&sites) {
        return Err(invalid(
            "association requires native basin bounds and 1..=128 sites",
        ));
    }
    // Results, temporary basin candidates, original/wrapped site coordinates,
    // site match counts, reverse mapping, container overhead and MiB rounding.
    let basin_width = size_of::<Assignment>() + size_of::<Option<usize>>();
    let site_width = size_of::<[Length; 3]>()
        + size_of::<[f64; 3]>()
        + size_of::<usize>()
        + size_of::<Option<usize>>();
    basins
        .checked_mul(basin_width)
        .and_then(|n| n.checked_add(sites.checked_mul(site_width)?))
        .filter(|&n| isize::try_from(n).is_ok())
        .and_then(|n| n.checked_add(4096 + (1 << 20) - 1))
        .and_then(|n| u64::try_from((n >> 20) << 20).ok())
        .ok_or_else(|| invalid("periodic association workspace overflow"))
}

fn validate(
    ctx: &Ctx,
    partition: &Partition<'_, '_>,
    sites: &[[Length; 3]],
    radius: Length,
) -> Result<([f64; 3], u64)> {
    if !partition.grid.periodic || !std::ptr::eq(ctx.memory(), partition.ctx.memory()) {
        return Err(invalid(
            "association needs a fully periodic partition and its memory budget",
        ));
    }
    let bytes = workspace_bytes(partition.basins.len(), sites.len())?;
    if !radius.as_bohr().is_finite() || radius.as_bohr() <= 0. {
        return Err(invalid("association radius must be finite and positive"));
    }
    let lengths = partition.grid.bravais_cell().map_or_else(
        || std::array::from_fn(|a| partition.grid.spacing[a] * partition.grid.counts[a] as f64),
        |c| {
            c.lattice()
                .vectors_bohr()
                .map(|v| v.into_iter().fold(0_f64, f64::hypot))
        },
    );
    if lengths.iter().any(|x| !x.is_finite() || *x <= 0.) {
        return Err(invalid("periodic cell lengths are not representable"));
    }
    for site in sites {
        canonical(&partition.grid, lengths, *site)?;
    }
    Ok((lengths, bytes))
}

fn canonical(grid: &Grid, lengths: [f64; 3], point: [Length; 3]) -> Result<[f64; 3]> {
    if let Some(cell) = grid.bravais_cell() {
        let p = std::array::from_fn::<_, 3, _>(|a| point[a].as_bohr() - grid.origin[a]);
        let fractional = cell
            .lattice()
            .fractional(qemicore_mol::Point::bohr(p[0], p[1], p[2]))?;
        let wrapped = qemicore_pbc::Lattice::wrap(fractional, [true; 3])?;
        let p = cell.lattice().cartesian(wrapped)?;
        return Ok([p.x, p.y, p.z]);
    }
    let mut result = [0.; 3];
    for a in 0..3 {
        let value = point[a].as_bohr();
        if !value.is_finite() {
            return Err(invalid("site positions must be finite"));
        }
        let remainder = finite(value - grid.origin[a])?.rem_euclid(lengths[a]);
        // rem_euclid can round a tiny negative remainder up to the divisor.
        result[a] = if remainder >= lengths[a] {
            0.
        } else {
            remainder
        };
    }
    Ok(result)
}

struct Images<'a> {
    ctx: &'a Ctx,
    grid: &'a Grid,
    lengths: [f64; 3],
}

impl Images<'_> {
    fn distance(&self, a: [f64; 3], b: [f64; 3]) -> Result<f64> {
        if let Some(cell) = self.grid.bravais_cell() {
            let delta = std::array::from_fn(|i| Length::bohr(a[i] - b[i]));
            let d = cell.minimum_image(self.ctx, delta)?.map(Length::as_bohr);
            return finite(d[0].hypot(d[1]).hypot(d[2]));
        }
        let d: [f64; 3] = std::array::from_fn(|i| {
            let delta = (a[i] - b[i]).abs();
            delta.min(self.lengths[i] - delta)
        });
        finite(d[0].hypot(d[1]).hypot(d[2]))
    }
}

/// Label an existing periodic partition by explicit minimum-image site balls.
/// Every maximum sample is checked, even after an earlier sample fails. Multiple
/// images of one site count once; distinct supplied site indices remain distinct.
/// No nearest-site choice or modification of basin integrals occurs.
///
/// # Errors
/// Refuses nonperiodic partitions, mismatched budgets, malformed sites/radius,
/// nonrepresentable arithmetic, memory exhaustion or cancellation. Returns no
/// partial association; the input partition remains intact on every exit.
pub fn run<'ctx>(
    ctx: &'ctx Ctx,
    partition: &Partition<'_, '_>,
    sites: &[[Length; 3]],
    radius: Length,
) -> Result<Association<'ctx>> {
    ctx.check_cancelled()?;
    let (lengths, bytes) = validate(ctx, partition, sites, radius)?;
    let memory = Reservation::new(ctx, bytes)?;
    let images = Images {
        ctx,
        grid: &partition.grid,
        lengths,
    };
    let wrapped = sites
        .iter()
        .map(|p| canonical(&partition.grid, lengths, *p))
        .collect::<Result<Vec<_>>>()?;
    let mut basins: Vec<_> = partition
        .basins
        .iter()
        .map(|b| Assignment {
            representative: b.representative,
            ..Assignment::default()
        })
        .collect();
    let mut candidates = vec![None; basins.len()];
    let stage = ctx.child("bader_association");
    for i in 0..partition.grid.len {
        if i.is_multiple_of(256) {
            stage.progress(
                Some(i as u64),
                None,
                Some(i as f64 / partition.grid.len as f64),
            );
            stage.check_cancelled()?;
        }
        if let Some(basin) = partition.maximum_basin(i) {
            let point = partition
                .grid
                .point(i)
                .ok_or_else(|| invalid("invalid maximum index"))?;
            inspect(
                &mut basins[basin],
                &mut candidates[basin],
                canonical(&partition.grid, lengths, point)?,
                &wrapped,
                &images,
                radius.as_bohr(),
            )?;
        }
    }
    let site_basins = resolve(&mut basins, &candidates, sites.len());
    stage.progress(Some(partition.grid.len as u64), None, Some(1.));
    stage.check_cancelled()?;
    Ok(Association {
        sites: sites.to_vec(),
        radius,
        cell_lengths: lengths.map(Length::bohr),
        cell_vectors: partition
            .grid
            .bravais_cell()
            .map(|c| c.lattice().vectors_bohr().map(|v| v.map(Length::bohr))),
        basins,
        site_basins,
        _memory: memory,
    })
}

fn inspect(
    record: &mut Assignment,
    previous: &mut Option<usize>,
    point: [f64; 3],
    sites: &[[f64; 3]],
    images: &Images<'_>,
    radius: f64,
) -> Result<()> {
    let mut count = 0;
    let mut candidate = None;
    for (index, &site) in sites.iter().enumerate() {
        if images.distance(point, site)? <= radius {
            count += 1;
            candidate = Some(index);
        }
    }
    record.checked_points += 1;
    match count {
        0 => record.outside_points += 1,
        1 => {
            record.inconsistent_sites |= previous.is_some() && *previous != candidate;
            if previous.is_none() {
                *previous = candidate;
            }
        }
        _ => record.overlapping_points += 1,
    }
    Ok(())
}

fn resolve(
    records: &mut [Assignment],
    candidates: &[Option<usize>],
    sites: usize,
) -> Vec<Option<usize>> {
    let mut counts = vec![0; sites];
    for (r, &candidate) in records.iter().zip(candidates) {
        if r.locally_unique()
            && let Some(a) = candidate
        {
            counts[a] += 1;
        }
    }
    let mut site_basins = vec![None; sites];
    for (b, (r, &candidate)) in records.iter_mut().zip(candidates).enumerate() {
        if r.locally_unique()
            && let Some(a) = candidate
        {
            r.multiple_maxima = counts[a] > 1;
            if !r.multiple_maxima {
                r.site = Some(a);
                site_basins[a] = Some(b);
            }
        }
    }
    site_basins
}

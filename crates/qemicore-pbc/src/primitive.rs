//! Native primitive-cell reduction from the complete translation subgroup.
//!
//! If the input cell contains m primitive cells, every pure fractional translation
//! has denominator dividing m. Integer row reduction of m I and those scaled
//! translations gives a lattice basis H with det H = m². The primitive vectors
//! are H/m times the ordered input vectors. No centering-type table is needed.
//! Translation subgroups and change-of-basis conventions are described in
//! <https://it.iucr.org/Ab/ch8o1v0001/ch8o1.pdf> and
//! <https://spglib.readthedocs.io/en/stable/definition.html>.
//!
//! The basis is an input-relative row Hermite basis, not a conventional, Niggli
//! or space-group-standardized setting. Sites retain the first representative in
//! input order; no averaging, Cartesian rotation or origin shift is performed.
//! A second native search verifies that the reduced motif has no further pure
//! translations within the same tolerance. No external code or data is loaded.

use crate::{
    Crystal, Lattice, Site,
    crystal::admit,
    lattice::invalid,
    spacegroup::{self, Detection, SearchLimits},
    symmetry::{self, Operation},
};
use qemicore_common::{Result, ctx::Ctx, units::Length};
use qemicore_tensor::workspace::Reservation;

/// Version of the native translation-lattice and site-orbit reduction.
pub const METHOD: &str = "native-primitive-cell/1";

/// Primitive representation and its explicit relation to the supplied crystal.
#[derive(Debug)]
pub struct Reduction<'a> {
    crystal: Crystal,
    numerator: [[i64; 3]; 3],
    multiplicity: u32,
    mapping: Vec<usize>,
    representatives: Vec<usize>,
    max_site_residual: Length,
    symmetry: Detection,
    _storage: Reservation<'a>,
    _group_storage: Reservation<'a>,
}

impl Reduction<'_> {
    /// Reduced crystal; its representation hash is intentionally a new identity.
    pub fn crystal(&self) -> &Crystal {
        &self.crystal
    }
    /// Integer rows `H`: `new_vector[i] = sum_j H[i][j] old_vector[j] / multiplicity`.
    pub fn numerator(&self) -> [[i64; 3]; 3] {
        self.numerator
    }
    /// Input volume/site-count divided by primitive volume/site-count.
    pub fn multiplicity(&self) -> u32 {
        self.multiplicity
    }
    /// Primitive site index for every input site, preserving input order.
    pub fn mapping(&self) -> &[usize] {
        &self.mapping
    }
    /// First input-site index retained for each primitive site.
    pub fn representatives(&self) -> &[usize] {
        &self.representatives
    }
    /// Largest measured source-to-representative distance modulo the new lattice.
    /// This is a geometric residual, not a physical-accuracy certificate.
    pub fn max_site_residual(&self) -> Length {
        self.max_site_residual
    }
    /// Completed detection in the primitive basis, including newly visible rotations.
    pub fn symmetry(&self) -> &Detection {
        &self.symmetry
    }
}

/// Reduce a bulk crystal through its natively detected translation subgroup.
///
/// Both input and reduced searches use the same explicit limits and tolerance.
/// Numerical symmetry domains and the 384-operation ceiling are inherited from
/// `spacegroup::detect`. Ambiguous or inconsistent site orbits are refused rather
/// than averaged or silently merged. Returned storage remains admitted until drop.
///
/// ```
/// use qemicore_common::{ctx::Ctx, units::Length};
/// use qemicore_pbc::{Crystal, Lattice, Site, point_group, primitive, spacegroup::SearchLimits};
/// # fn main() -> qemicore_common::Result<()> {
/// let ctx = Ctx::new();
/// let lattice = Lattice::new([
///     [2., 0., 0.], [0., 2., 0.], [0., 0., 2.],
/// ].map(|row| row.map(Length::bohr)))?;
/// let crystal = Crystal::new(&ctx, lattice, [true; 3], vec![
///     Site { z: 14, fractional: [0.; 3] },
///     Site { z: 14, fractional: [0.5; 3] },
/// ])?;
/// let reduced = primitive::run(&ctx, &crystal, Length::bohr(1e-7), SearchLimits::default())?;
/// assert_eq!(reduced.multiplicity(), 2);
/// assert_eq!(reduced.mapping(), &[0, 0]);
/// assert_eq!(reduced.crystal().sites().len(), 1);
/// assert_eq!(point_group::from_detection(&ctx, reduced.symmetry())?.symbol, "m-3m");
/// # Ok(())
/// # }
/// ```
///
/// # Errors
/// Refuses partial periodicity, failed searches, nonrational/inconsistent
/// translations, ambiguous or unequal site orbits, invalid transformed geometry,
/// integer overflow, memory exhaustion and cancellation. No partial reduction is
/// returned. A found cell is not a standard setting or a space-group assignment.
pub fn run<'a>(
    ctx: &'a Ctx,
    crystal: &Crystal,
    tolerance: Length,
    limits: SearchLimits,
) -> Result<Reduction<'a>> {
    ctx.check_cancelled()?;
    if crystal.periodic() != [true; 3] {
        return Err(invalid(
            "primitive.periodic",
            "primitive reduction requires bulk periodicity",
        ));
    }
    let storage = admit(ctx, crystal.sites().len(), 256)?;
    let group_storage = admit(ctx, 384, 1024)?;
    let detected = spacegroup::detect(ctx, crystal, tolerance, limits)?;
    let translations: Vec<_> = detected
        .operations()
        .iter()
        .filter(|op| op.rotation == Operation::IDENTITY.rotation)
        .copied()
        .collect();
    let multiplicity = u32::try_from(translations.len())
        .map_err(|_| invalid("primitive.translations", "translation count overflow"))?;
    if multiplicity == 0 || !crystal.sites().len().is_multiple_of(translations.len()) {
        return Err(invalid(
            "primitive.sites",
            "translation order must divide the site count",
        ));
    }
    let mut generators =
        integer_translations(ctx, crystal, &translations, multiplicity, tolerance)?;
    let numerator = hermite(ctx, &mut generators)?;
    let m = i64::from(multiplicity);
    let determinant = numerator[0][0]
        .checked_mul(numerator[1][1])
        .and_then(|v| v.checked_mul(numerator[2][2]))
        .ok_or_else(integer_overflow)?;
    if determinant != m * m {
        return Err(invalid(
            "primitive.translations",
            "translation lattice has inconsistent index",
        ));
    }
    let old = crystal.lattice().vectors_bohr();
    let vectors = numerator.map(|row| {
        std::array::from_fn(|axis| {
            ((row[0] as f64 * old[0][axis] + row[1] as f64 * old[1][axis])
                + row[2] as f64 * old[2][axis])
                / f64::from(multiplicity)
        })
    });
    let lattice = Lattice::new(vectors.map(|row| row.map(Length::bohr)))?;
    let (reduced, mapping, representatives, residual) =
        reduce_sites(ctx, crystal, lattice, multiplicity, tolerance)?;
    let symmetry = spacegroup::detect(ctx, &reduced, tolerance, limits)?;
    if symmetry
        .operations()
        .iter()
        .filter(|op| op.rotation == Operation::IDENTITY.rotation)
        .count()
        != 1
    {
        return Err(invalid(
            "primitive.sites",
            "reduced representatives retain additional translations",
        ));
    }
    ctx.check_cancelled()?;
    Ok(Reduction {
        crystal: reduced,
        numerator,
        multiplicity,
        mapping,
        representatives,
        max_site_residual: Length::bohr(residual),
        symmetry,
        _storage: storage,
        _group_storage: group_storage,
    })
}

fn integer_translations(
    ctx: &Ctx,
    crystal: &Crystal,
    translations: &[Operation],
    m: u32,
    tolerance: Length,
) -> Result<Vec<[i64; 3]>> {
    let mut rows = vec![
        [i64::from(m), 0, 0],
        [0, i64::from(m), 0],
        [0, 0, i64::from(m)],
    ];
    let mut rational = Vec::with_capacity(translations.len());
    for op in translations {
        ctx.check_cancelled()?;
        let mut row = [0; 3];
        for (axis, integer) in row.iter_mut().enumerate() {
            *integer = i64::from(
                (0..m)
                    .find(|&n| {
                        let delta = op.translation[axis] - f64::from(n) / f64::from(m);
                        (delta - delta.round()).abs() <= 1e-12
                    })
                    .ok_or_else(|| {
                        invalid(
                            "primitive.translations",
                            "translation does not resolve on its finite-group denominator",
                        )
                    })?,
            );
        }
        if rows[3..].contains(&row) {
            return Err(invalid(
                "primitive.translations",
                "distinct translations have the same rational representative",
            ));
        }
        let translation = row.map(|n| n as f64 / f64::from(m));
        let delta = std::array::from_fn(|i| {
            let d = translation[i] - op.translation[i];
            d - d.round()
        });
        let p = crystal.lattice().cartesian(delta)?;
        if p.x.hypot(p.y).hypot(p.z) > tolerance.as_bohr() {
            return Err(invalid(
                "primitive.translations",
                "rational translation exceeds the site tolerance",
            ));
        }
        rational.push(Operation {
            translation,
            ..Operation::IDENTITY
        });
        rows.push(row);
    }
    // Revalidate the rationalized complete subgroup against the original motif.
    symmetry::validate_group(ctx, crystal, &rational, tolerance)?;
    Ok(rows)
}

// Unimodular integer row operations, never floating-point pivot selection.
// Positive pivots and 0 <= entry_above_pivot < pivot give the row Hermite form.
pub(crate) fn hermite(ctx: &Ctx, rows: &mut [[i64; 3]]) -> Result<[[i64; 3]; 3]> {
    for column in 0..3 {
        let pivot = (column..rows.len())
            .find(|&r| rows[r][column] != 0)
            .ok_or_else(|| invalid("primitive.basis", "translation lattice is not full rank"))?;
        rows.swap(column, pivot);
        for r in column + 1..rows.len() {
            while rows[r][column] != 0 {
                ctx.check_cancelled()?;
                let quotient = rows[column][column]
                    .checked_div(rows[r][column])
                    .ok_or_else(integer_overflow)?;
                rows[column] = subtract(rows[column], rows[r], quotient)?;
                rows.swap(column, r);
            }
        }
        if rows[column][column] < 0 {
            rows[column] = subtract([0; 3], rows[column], 1)?;
        }
        for r in 0..column {
            let quotient = rows[r][column].div_euclid(rows[column][column]);
            rows[r] = subtract(rows[r], rows[column], quotient)?;
        }
    }
    Ok([rows[0], rows[1], rows[2]])
}

fn subtract(a: [i64; 3], b: [i64; 3], scale: i64) -> Result<[i64; 3]> {
    let mut result = [0; 3];
    for i in 0..3 {
        result[i] = b[i]
            .checked_mul(scale)
            .and_then(|x| a[i].checked_sub(x))
            .ok_or_else(integer_overflow)?;
    }
    Ok(result)
}

fn integer_overflow() -> qemicore_common::QError {
    invalid("primitive.basis", "integer row reduction overflow")
}

type SiteReduction = (Crystal, Vec<usize>, Vec<usize>, f64);

fn reduce_sites(
    ctx: &Ctx,
    crystal: &Crystal,
    lattice: Lattice,
    multiplicity: u32,
    tolerance: Length,
) -> Result<SiteReduction> {
    let transformed = crystal
        .sites()
        .iter()
        .map(|site| {
            ctx.check_cancelled()?;
            let position = crystal
                .lattice()
                .cartesian(Lattice::wrap(site.fractional, [true; 3])?)?;
            Ok(Site {
                z: site.z,
                fractional: Lattice::wrap(lattice.fractional(position)?, [true; 3])?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let transformed = Crystal::new(ctx, lattice, [true; 3], transformed)?;
    // Establish the unique-nearby-periodic-image domain before rounding distances.
    symmetry::validate_group(ctx, &transformed, &[], tolerance)?;
    let mut representatives = Vec::<usize>::new();
    let mut mapping = Vec::with_capacity(crystal.sites().len());
    let mut populations = Vec::new();
    let mut residual = 0.0_f64;
    for (i, site) in transformed.sites().iter().enumerate() {
        ctx.check_cancelled()?;
        let mut matched = None;
        for (p, &source) in representatives.iter().enumerate() {
            ctx.check_cancelled()?;
            let target = transformed.sites()[source];
            let distance = site_distance(&lattice, site.fractional, target.fractional)?;
            if distance <= tolerance.as_bohr() {
                if site.z != target.z || matched.is_some() {
                    return Err(invalid(
                        "primitive.sites",
                        "ambiguous or mixed-element primitive site orbit",
                    ));
                }
                matched = Some(p);
                residual = residual.max(distance);
            }
        }
        let index = matched.unwrap_or_else(|| {
            representatives.push(i);
            populations.push(0_usize);
            representatives.len() - 1
        });
        mapping.push(index);
        populations[index] += 1;
    }
    if populations.iter().any(|&n| n != multiplicity as usize) {
        return Err(invalid(
            "primitive.sites",
            "every primitive site must have exactly one full translation orbit",
        ));
    }
    let sites = representatives
        .iter()
        .map(|&i| transformed.sites()[i])
        .collect();
    let reduced = Crystal::new(ctx, lattice, [true; 3], sites)?;
    Ok((reduced, mapping, representatives, residual))
}

fn site_distance(lattice: &Lattice, a: [f64; 3], b: [f64; 3]) -> Result<f64> {
    let delta = std::array::from_fn(|i| {
        let d = a[i] - b[i];
        d - d.round()
    });
    let p = lattice.cartesian(delta)?;
    Ok(p.x.hypot(p.y).hypot(p.z))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn determinant(a: [i64; 3], b: [i64; 3], c: [i64; 3]) -> i64 {
        a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
    }

    fn gcd(mut a: i64, mut b: i64) -> i64 {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a.abs()
    }

    #[test]
    fn hermite_matches_independent_minor_gcd_index_and_integer_containment() {
        let ctx = Ctx::new();
        for m in 1_i64..=31 {
            for seed in 0_i64..4 {
                let mut rows = vec![
                    [m, 0, 0],
                    [0, m, 0],
                    [0, 0, m],
                    [seed - 3, 2 * m + 1, m - seed],
                    [m + seed, -m - 2, 2 * seed - 3],
                ];
                let original = rows.clone();
                let h = hermite(&ctx, &mut rows).unwrap();
                let mut index = 0;
                for i in 0..original.len() {
                    for j in i + 1..original.len() {
                        for k in j + 1..original.len() {
                            index = gcd(index, determinant(original[i], original[j], original[k]));
                        }
                    }
                }
                assert_eq!(determinant(h[0], h[1], h[2]), index);
                for mut row in original.iter().copied() {
                    for i in 0..3 {
                        assert_eq!(row[i] % h[i][i], 0);
                        let quotient = row[i] / h[i][i];
                        for j in 0..3 {
                            row[j] -= quotient * h[i][j];
                        }
                    }
                    assert_eq!(row, [0; 3]);
                }
                let mut reversed = original.into_iter().rev().collect::<Vec<_>>();
                assert_eq!(hermite(&ctx, &mut reversed).unwrap(), h);
            }
        }
    }

    #[test]
    fn integer_overflow_rank_failure_and_cancellation_are_explicit() {
        assert!(subtract([i64::MIN, 0, 0], [1, 0, 0], 1).is_err());
        assert!(subtract([0; 3], [i64::MAX, 0, 0], 2).is_err());
        let ctx = Ctx::new();
        assert!(hermite(&ctx, &mut [[0; 3]; 3]).is_err());
        ctx.cancel_token().cancel();
        assert_eq!(
            hermite(&ctx, &mut [[1, 0, 0], [1, 1, 0], [0, 0, 1]])
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
    }
}

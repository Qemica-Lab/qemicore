//! Source-owned bound for the dense f64 value path, not a numerical algorithm.
use super::{BasisSet, Component, Ctx, PairData, QError, Result};
use qemicore_basis::view::GaussianBasis;

pub(super) mod one_electron;

#[derive(Default)]
struct Profile {
    functions: u64,
    shells: u64,
    cart: u64,
    cart_squared: u64,
    counts: [u64; 7],
    primitives: [u64; 7],
    cart_by_l: [u64; 7],
}

impl Profile {
    fn new(ctx: &Ctx, basis: &BasisSet) -> Result<Self> {
        let view = GaussianBasis::new(ctx, basis)?;
        let mut out = Self {
            functions: number(view.dimension())?,
            shells: number(view.shells().len())?,
            ..Self::default()
        };
        for shell in view.shells() {
            ctx.check_cancelled()?;
            let l = usize::try_from(shell.l).map_err(|_| overflow())?;
            let cart = number(shell.cart_size())?;
            out.cart = add(out.cart, cart)?;
            out.cart_squared = add(out.cart_squared, power(cart, 2)?)?;
            out.counts[l] = add(out.counts[l], 1)?;
            out.primitives[l] = add(out.primitives[l], number(shell.n_primitives())?)?;
            out.cart_by_l[l] = add(out.cart_by_l[l], cart)?;
        }
        Ok(out)
    }
}

pub(super) fn bytes(ctx: &Ctx, basis: &BasisSet) -> Result<u64> {
    let profile = Profile::new(ctx, basis)?;
    let total = total(&profile)?;
    ctx.check_cancelled()?;
    Ok(total)
}

/// Execution-aware peak of the dense value path on a pool of `workers` threads.
///
/// [`bytes`] prices the kernel scratch of every ordered quartet as live at
/// once. The value path does not hold it that way: each quartet's kernel
/// builds its pair data, Hermite tables and transforms, returns one block and
/// frees the rest, and the kernels of a batch run on at most one rayon worker
/// each (they spawn no nested parallel work). What is simultaneously live is
/// the returned array, the quartet list and batch bookkeeping, the blocks of
/// one batch (packed to `QUARTET_SCRATCH_BYTES`, or one block beyond it), and
/// one quartet kernel per worker. That kernel is priced for a hypothetical
/// quartet dominating every actual one in angular momentum, Cartesian size and
/// primitive count, with the per-quartet terms [`bytes`] itself uses.
///
/// Since 2026-10-31 the value path evaluates shell families together
/// (`super::family`): it holds every family pair's primitive data for the
/// whole build, and a worker's kernel holds the blocks and Hermite
/// intermediates of every member quartet of one family quartet. Both are
/// priced here ([`family_pair_data`], [`family_kernel`]); the per-worker
/// kernel is the larger of that and the single-quartet figure. The ceiling
/// still dominates: it prices every ordered quartet's own pair data and
/// kernel as live at once.
///
/// Never above [`bytes`]: the all-quartet figure stays a ceiling of this one.
/// For an atom in a quadruple-zeta basis the difference is the whole
/// estimate — oxygen in cc-pVQZ (15 shells, 70 Cartesian functions) is ~20 GiB
/// by [`bytes`] against well under 1 GiB here, beside a 73 MB array.
pub(super) fn execution_bytes(ctx: &Ctx, basis: &BasisSet, workers: usize) -> Result<u64> {
    let n = number(basis.n_functions())?;
    execution_bytes_with(ctx, basis, workers, product(&[power(n, 4)?, 8])?, true)
}

/// [`execution_bytes`] for the packed value path (`eri_packed_with`): the
/// same quartet list, family-pair data and per-worker kernels, with the
/// returned array priced at its `m(m+1)/2` values for `m = n(n+1)/2` pairs
/// and no batch of retained blocks — the packed writer stores each family
/// quartet's blocks as soon as they are computed, and those blocks are
/// already in the per-worker family kernel. The per-family slice table and
/// work lists are covered by the per-shell and per-quartet metadata terms.
pub(super) fn packed_execution_bytes(ctx: &Ctx, basis: &BasisSet, workers: usize) -> Result<u64> {
    let n = number(basis.n_functions())?;
    let pairs = product(&[n, add(n, 1)?])? / 2;
    let values = product(&[pairs, add(pairs, 1)?])? / 2;
    execution_bytes_with(ctx, basis, workers, product(&[values, 8])?, false)
}

/// The execution-aware peak with the returned array priced at `array` bytes,
/// and with the dense writer's batch of retained blocks when `batched`.
fn execution_bytes_with(
    ctx: &Ctx,
    basis: &BasisSet,
    workers: usize,
    array: u64,
    batched: bool,
) -> Result<u64> {
    let p = Profile::new(ctx, basis)?;
    let ceiling = total(&p)?;
    let view = GaussianBasis::new(ctx, basis)?;
    let (mut l, mut cart, mut primitives) = (0_u64, 0_u64, 0_u64);
    for shell in view.shells() {
        l = l.max(u64::from(shell.l));
        cart = cart.max(number(shell.cart_size())?);
        primitives = primitives.max(number(shell.n_primitives())?);
    }
    let one = quartet([l; 4], [cart; 4], [primitives; 4])?.max(family_kernel(basis)?);
    let ordered = power(p.shells, 4)?;
    let concurrent = number(workers.max(1))?.min(ordered);
    let pairs = product(&[p.shells, add(p.shells, 1)?])? / 2;
    let quartets = product(&[pairs, add(pairs, 1)?])? / 2;
    let metadata = sum(&[
        product(&[quartets, 512])?,
        product(&[pairs, 128])?,
        product(&[p.shells, 256])?,
        product(&[power(p.shells, 2)?, 16])?,
    ])?;
    // Retained blocks of one batch: every canonical block together, or one
    // batch's packing target plus the single block that may overrun it.
    let batch = if batched {
        product(&[8, power(p.cart, 4)?])?.min(add(
            number(super::QUARTET_SCRATCH_BYTES)?,
            product(&[8, power(cart, 4)?])?,
        )?)
    } else {
        0
    };
    let value = sum(&[
        array,
        metadata,
        batch,
        product(&[concurrent, one])?,
        family_pair_data(basis)?,
        1 << 20,
    ])?;
    isize::try_from(value).map_err(|_| overflow())?;
    ctx.check_cancelled()?;
    Ok(value.min(ceiling))
}

/// Kernel scratch of one ordered quartet with angular momenta `l`, Cartesian
/// sizes `cart` and primitive counts `prim`: the per-quartet terms whose sum
/// over all ordered quartets is [`kernels`].
fn quartet(l: [u64; 4], cart: [u64; 4], prim: [u64; 4]) -> Result<u64> {
    let [a, b, c, d] = l;
    let [i, j, k, m] = cart;
    let pair = |x: u64, y: u64, p: u64, q: u64| -> Result<u64> {
        product(&[
            p,
            q,
            add(
                number(size_of::<PairData>())?,
                product(&[24, x + 1, y + 1, x + y + 2])?,
            )?,
        ])
    };
    let dim = a + b + c + d + 1;
    let tuple = number(size_of::<(usize, usize, usize, f64)>())?;
    let list = number(size_of::<Vec<(usize, usize, usize, f64)>>())?;
    let component = number(size_of::<Component>() + size_of::<(u32, u32, u32)>())?;
    sum(&[
        product(&[32, i, j, k, m])?,
        pair(a, b, prim[0], prim[1])?,
        pair(c, d, prim[2], prim[3])?,
        product(&[8, add(power(dim, 4)?, dim)?])?,
        product(&[8, k, m, power(a + b + 1, 3)?])?,
        product(&[
            k,
            m,
            add(product(&[2, tuple, add(power(c + d + 1, 3)?, 4)?])?, list)?,
        ])?,
        product(&[4, sum(&[i, j, k, m])?, component])?,
        product(&[
            16,
            sum(&[power(i, 2)?, power(j, 2)?, power(k, 2)?, power(m, 2)?])?,
        ])?,
    ])
}

pub(super) fn stream_bytes(ctx: &Ctx, basis: &BasisSet) -> Result<u64> {
    let actual = Profile::new(ctx, basis)?;
    if actual.functions > 32 {
        return Err(QError::InvalidInput {
            field: "integrals.canonical_eri".into(),
            message: "canonical source supports at most 32 AO functions".into(),
        });
    }
    let l = basis.shells.iter().map(|s| s.l as usize).max().unwrap_or(0);
    let cart = basis
        .shells
        .iter()
        .map(qemicore_basis::Shell::cart_size)
        .max()
        .unwrap_or(0);
    let primitives = basis
        .shells
        .iter()
        .map(qemicore_basis::Shell::n_primitives)
        .max()
        .unwrap_or(0);
    // Four hypothetical shells, each dominating every actual shell in angular
    // momentum, Cartesian size and primitive count. The existing all-ordered
    // kernel quote for these four dominates one serial quartet and retained
    // output, including the serial Schwarz self-pair phase. No real tensor or
    // synthetic shell data is allocated. This is deliberately not a tight quote.
    let mut worst = Profile {
        shells: 4,
        cart: product(&[4, number(cart)?])?,
        cart_squared: product(&[4, power(number(cart)?, 2)?])?,
        ..Profile::default()
    };
    worst.counts[l] = 4;
    worst.primitives[l] = product(&[4, number(primitives)?])?;
    worst.cart_by_l[l] = worst.cart;
    let bytes = sum(&[
        kernels(&worst)?,
        product(&[8, power(actual.shells, 2)?])?,
        product(&[64, actual.functions])?,
        1 << 20,
    ])?;
    isize::try_from(bytes).map_err(|_| overflow())?;
    ctx.check_cancelled()?;
    Ok(bytes)
}

fn total(p: &Profile) -> Result<u64> {
    let pairs = product(&[p.shells, add(p.shells, 1)?])? / 2;
    let quartets = product(&[pairs, add(pairs, 1)?])? / 2;
    // Growing quartet list (including stable-sort scratch), batches, returned
    // block headers/parallel collection, and per-shell touching lists. The
    // latter hold at most four entries per quartet, with capacity growth.
    // Schwarz pair lists/bounds and shell offsets/row views are additional.
    let metadata = sum(&[
        product(&[quartets, 512])?,
        product(&[pairs, 128])?,
        product(&[p.shells, 256])?,
        product(&[power(p.shells, 2)?, 16])?,
    ])?;
    let value = sum(&[
        product(&[power(p.functions, 4)?, 8])?,
        metadata,
        kernels(p)?,
        // Includes cold initialization of the shared ~160 KiB Boys table and
        // small fixed bookkeeping. Not a process allocator/worker-stack bound.
        1 << 20,
    ])?;
    isize::try_from(value).map_err(|_| overflow())?;
    Ok(value)
}

/// Primitive-pair data of every ordered shell pair: three E tables with one
/// slot of recurrence headroom per axis, plus PairData's scalar fields and
/// Vec headers, per primitive pair.
fn pair_data(p: &Profile) -> Result<u64> {
    let mut bytes = 0;
    for l in 0..7 {
        for m in 0..7 {
            let (a, b) = (number(l)?, number(m)?);
            let entry = add(
                number(size_of::<PairData>())?,
                product(&[24, a + 1, b + 1, a + b + 2])?,
            )?;
            bytes = add(bytes, product(&[p.primitives[l], p.primitives[m], entry])?)?;
        }
    }
    Ok(bytes)
}

/// Shape of one family pair, for [`family_kernel`]: member pairs, angular
/// momenta, Cartesian sizes and primitive counts of the two families.
struct FamilyShape {
    members: u64,
    l: [u64; 2],
    cart: [u64; 2],
    primitives: [u64; 2],
}

fn family_shapes(basis: &BasisSet) -> Result<Vec<FamilyShape>> {
    let families = super::family::families(&basis.shells);
    let mut out = Vec::new();
    for (a, first) in families.iter().enumerate() {
        for second in &families[..=a] {
            let (si, sj) = (&basis.shells[first[0]], &basis.shells[second[0]]);
            let members = if std::ptr::eq(first, second) {
                product(&[number(first.len())?, number(first.len() + 1)?])? / 2
            } else {
                product(&[number(first.len())?, number(second.len())?])?
            };
            out.push(FamilyShape {
                members,
                l: [u64::from(si.l), u64::from(sj.l)],
                cart: [number(si.cart_size())?, number(sj.cart_size())?],
                primitives: [number(si.n_primitives())?, number(sj.n_primitives())?],
            });
        }
    }
    Ok(out)
}

/// Every family pair's primitive data, held for the whole dense build: per
/// primitive pair the shared E tables and PairData fields, and one optional
/// weight per member pair; per family pair its member list.
fn family_pair_data(basis: &BasisSet) -> Result<u64> {
    let mut bytes = 0;
    for f in family_shapes(basis)? {
        let [a, b] = f.l;
        let entry = sum(&[
            number(size_of::<super::family::FamilyPrimitive>())?,
            product(&[24, a + 1, b + 1, a + b + 2])?,
            product(&[f.members, number(size_of::<Option<f64>>())?])?,
        ])?;
        bytes = sum(&[
            bytes,
            product(&[f.primitives[0], f.primitives[1], entry])?,
            product(&[f.members, 16])?,
            number(size_of::<super::family::FamilyPair>())?,
        ])?;
    }
    Ok(bytes)
}

/// Scratch of one worker's family-quartet kernel (`family::family_quartet`),
/// bounded over every bra and ket family pair by the product of per-pair
/// maxima, so the quote is `O(families²)` rather than a walk over quartets.
///
/// Per member combination it holds a Cartesian block (priced with the
/// transform temporaries at 40 bytes per element) and a Hermite intermediate
/// `g`; shared across combinations, one ket-contracted sum array, the R table
/// with its Boys ladder, the ket factor lists of every ket primitive pair and
/// the component tables.
fn family_kernel(basis: &BasisSet) -> Result<u64> {
    let shapes = family_shapes(basis)?;
    let tuple = number(size_of::<(usize, usize, usize, f64)>())?;
    let list = number(size_of::<Vec<(usize, usize, usize, f64)>>())?;
    // A family pair's member pairs times its Cartesian pair size, which bounds
    // the bra and the ket factor of every combination count and block.
    let (mut block, mut bra_g, mut cube, mut ket_cart) = (0, 0, 0, 0);
    let (mut lists, mut l_sum, mut cart) = (0, 0, 0);
    for f in &shapes {
        let [a, b] = f.l;
        let [i, j] = f.cart;
        let pair_cart = product(&[i, j])?;
        block = block.max(product(&[f.members, pair_cart])?);
        bra_g = bra_g.max(product(&[f.members, power(a + b + 1, 3)?])?);
        cube = cube.max(power(a + b + 1, 3)?);
        ket_cart = ket_cart.max(pair_cart);
        // One set of ket factor lists per ket primitive pair, for the whole
        // family quartet.
        lists = lists.max(product(&[
            f.primitives[0],
            f.primitives[1],
            add(
                product(&[
                    pair_cart,
                    add(product(&[2, tuple, add(power(a + b + 1, 3)?, 4)?])?, list)?,
                ])?,
                list,
            )?,
        ])?);
        l_sum = l_sum.max(a + b);
        cart = cart.max(i.max(j));
    }
    let dim = 2 * l_sum + 1;
    let component = number(size_of::<Component>() + size_of::<(u32, u32, u32)>())?;
    sum(&[
        product(&[40, block, block])?,
        product(&[8, bra_g, block])?,
        // Per combination: its bra weight and its returned block's header.
        product(&[48, block, block])?,
        product(&[8, cube, ket_cart])?,
        product(&[8, add(power(dim, 4)?, dim)?])?,
        lists,
        product(&[4, 4, cart, component])?,
    ])
}

/// One worker's kernel scratch and block buffer in an integral-direct build
/// (`crate::direct`): the family kernel's intermediates ([`family_kernel`]),
/// the blocks of one bra family pair's member quartets against every ket led
/// by one family — held until each bra has digested them in canonical order
/// — and the three lists that bundle those kets and find each block again.
///
/// The block buffer is bounded by the largest member-weighted bra pair
/// (Cartesian sizes, which dominate the pure ones the buffer holds) times the
/// largest family's functions times every function of the basis.
pub(super) fn direct_worker_bytes(ctx: &Ctx, basis: &BasisSet) -> Result<u64> {
    let shapes = family_shapes(basis)?;
    let (mut bra, mut members) = (0, 0);
    for f in &shapes {
        bra = bra.max(product(&[f.members, f.cart[0], f.cart[1]])?);
        members = members.max(f.members);
    }
    let (mut lead, mut longest) = (0, 0);
    for family in super::family::families(&basis.shells) {
        let cart = number(basis.shells[family[0]].cart_size())?;
        lead = lead.max(product(&[number(family.len())?, cart])?);
        longest = longest.max(number(family.len())?);
    }
    let functions = number(basis.n_functions())?;
    let shells = number(basis.n_shells())?;
    let value = sum(&[
        family_kernel(basis)?,
        product(&[8, bra, lead, functions])?,
        // Per held block: its bundle entry, its member combination and its
        // position in the buffer.
        product(&[48, members, longest, shells])?,
    ])?;
    ctx.check_cancelled()?;
    Ok(value)
}

/// The integral-direct route's logical-buffer peak for one build over
/// `densities` densities on `workers` threads, with the handle it runs
/// through: see [`super::MdEngine::direct_execution_bytes`].
pub(super) fn direct_bytes(
    ctx: &Ctx,
    basis: &BasisSet,
    densities: usize,
    workers: usize,
) -> Result<u64> {
    let n = number(basis.n_functions())?;
    let shells = number(basis.n_shells())?;
    let pairs = product(&[shells, add(shells, 1)?])? / 2;
    let nd = number(densities)?;
    let cart = number(
        basis
            .shells
            .iter()
            .map(qemicore_basis::Shell::cart_size)
            .max()
            .unwrap_or(1),
    )?;
    let members = family_shapes(basis)?
        .iter()
        .map(|f| f.members)
        .max()
        .unwrap_or(1);
    // The handle: Schwarz bounds, and per canonical pair its prefix maximum,
    // its shells and its entry in the sorted ket list; shell offsets and
    // family tables; every family pair's primitive data.
    let handle = sum(&[
        product(&[8, power(shells, 2)?])?,
        product(&[40, pairs])?,
        product(&[64, shells])?,
        family_pair_data(basis)?,
    ])?;
    // One build: per density a row-major copy, two accumulators and two
    // returned matrices, and two accumulators per task of a group.
    let group = number(crate::direct::GROUP)?.min(pairs);
    let matrices = product(&[8, power(n, 2)?, nd, add(5, product(&[2, group])?)?])?;
    let worker = sum(&[
        direct_worker_bytes(ctx, basis)?,
        // Digestion sub-blocks: four sets of eight images per density.
        product(&[256, nd, power(cart, 2)?])?,
        // The kept-ket lists of one unit's member tasks, and the list a ket
        // walk fills.
        product(&[add(product(&[16, members])?, 8)?, pairs])?,
    ])?;
    let value = sum(&[
        handle,
        matrices,
        product(&[number(workers.max(1))?, worker])?,
        1 << 20,
    ])?;
    isize::try_from(value).map_err(|_| overflow())?;
    ctx.check_cancelled()?;
    Ok(value)
}

fn kernels(p: &Profile) -> Result<u64> {
    let pair_data = pair_data(p)?;
    let mut bra_cube = 0;
    let mut ket_lists = 0;
    for l in 0..7 {
        for m in 0..7 {
            let (a, b) = (number(l)?, number(m)?);
            let cube = power(a + b + 1, 3)?;
            bra_cube = add(bra_cube, product(&[p.counts[l], p.counts[m], cube])?)?;
            // Every ket component has at most (l+m+1)^3 terms. Twice that
            // count plus minimum-capacity slack covers growing tuple vectors.
            let list = add(
                product(&[
                    2,
                    cube + 4,
                    number(size_of::<(usize, usize, usize, f64)>())?,
                ])?,
                number(size_of::<Vec<(usize, usize, usize, f64)>>())?,
            )?;
            ket_lists = add(ket_lists, product(&[p.cart_by_l[l], p.cart_by_l[m], list])?)?;
        }
    }
    // Counting all ordered quartets dominates every screened canonical batch
    // and the Schwarz self-pair phase. Factored sums and a small angular
    // histogram keep the quote O(shells), rather than enumerating O(shells^4).
    sum(&[
        product(&[32, power(p.cart, 4)?])?, // source/current/next/output blocks
        product(&[2, power(p.shells, 2)?, pair_data])?,
        radial_tables(&p.counts)?,
        product(&[8, power(p.cart, 2)?, bra_cube])?,
        product(&[power(p.shells, 2)?, ket_lists])?,
        product(&[
            16,
            power(p.shells, 3)?,
            p.cart,
            number(size_of::<Component>() + size_of::<(u32, u32, u32)>())?,
        ])?,
        // cart_to_pure also builds its Cartesian overlap for normalization;
        // price two matrices per axis, not just the returned transform.
        product(&[64, power(p.shells, 3)?, p.cart_squared])?,
    ])
}

fn radial_tables(counts: &[u64; 7]) -> Result<u64> {
    let mut histogram = [0_u64; 25];
    histogram[0] = 1;
    for order in 0..4 {
        let mut next = [0_u64; 25];
        for (t, &count) in histogram.iter().enumerate().take(6 * order + 1) {
            for (l, &shells) in counts.iter().enumerate() {
                next[t + l] = add(next[t + l], product(&[count, shells])?)?;
            }
        }
        histogram = next;
    }
    histogram
        .iter()
        .enumerate()
        .try_fold(0, |bytes, (t, &count)| {
            let dim = number(t + 1)?;
            add(bytes, product(&[count, 8, add(power(dim, 4)?, dim)?])?)
        })
}

fn number(n: usize) -> Result<u64> {
    u64::try_from(n).map_err(|_| overflow())
}
fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b).ok_or_else(overflow)
}
fn product(values: &[u64]) -> Result<u64> {
    values
        .iter()
        .try_fold(1_u64, |a, &b| a.checked_mul(b).ok_or_else(overflow))
}
fn sum(values: &[u64]) -> Result<u64> {
    values.iter().try_fold(0, |a, &b| add(a, b))
}
fn power(n: u64, p: u32) -> Result<u64> {
    n.checked_pow(p).ok_or_else(overflow)
}
fn overflow() -> QError {
    QError::InvalidInput {
        field: "integrals.native_dense_workspace".into(),
        message: "native dense-value workspace size overflow".into(),
    }
}

#[cfg(test)]
mod tests;

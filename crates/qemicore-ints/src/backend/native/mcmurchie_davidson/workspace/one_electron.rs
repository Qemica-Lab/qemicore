//! Storage accounting for the three core one-electron value kernels.
use super::{BasisSet, Component, Ctx, Profile, QError, Result};

pub(in super::super) fn bytes(ctx: &Ctx, basis: &BasisSet, nuclei: usize) -> Result<u64> {
    let profile = Profile::new(ctx, basis)?;
    let total = total(&profile, number(nuclei)?)?;
    ctx.check_cancelled()?;
    Ok(total)
}

pub(in super::super) fn potential_bytes(ctx: &Ctx, basis: &BasisSet, points: usize) -> Result<u64> {
    let profile = Profile::new(ctx, basis)?;
    let bytes = potential_total(&profile, number(points)?)?;
    ctx.check_cancelled()?;
    Ok(bytes)
}

fn potential_total(p: &Profile, points: u64) -> Result<u64> {
    let chunk = points.min(number(crate::esp::CHUNK)?);
    let mut peak = 0;
    if chunk != 0 {
        for l in 0..7 {
            for m in 0..7 {
                if p.counts[l] == 0 || p.counts[m] == 0 {
                    continue;
                }
                let (l, m) = (number(l)?, number(m)?);
                let (i, j) = ((l + 1) * (l + 2) / 2, (m + 1) * (m + 2) / 2);
                // `potential_blocks` keeps Cartesian and transformed chunks
                // simultaneously. The core quote additionally covers the
                // single-point copy/half/output, transforms, E/R/Boys tables
                // and component lists. Its taller kinetic E tables dominate
                // this kernel's E tables. Primitive pairs run serially.
                peak = peak.max(add(product(&[16, chunk, i, j])?, pair_bytes(l, m, 0)?)?);
            }
        }
    }
    let bytes = sum(&[
        product(&[8, points])?,     // electronic potential returned to caller
        product(&[256, p.shells])?, // offsets and shell bookkeeping
        peak,
        1 << 20, // cold Boys table and fixed bookkeeping, not process RSS
    ])?;
    isize::try_from(bytes).map_err(|_| overflow())?;
    Ok(bytes)
}

fn total(p: &Profile, nuclei: u64) -> Result<u64> {
    let mut kernels = 0;
    for l in 0..7 {
        for m in 0..7 {
            let count = product(&[p.counts[l], p.counts[m]])?;
            let pair = pair_bytes(number(l)?, number(m)?, nuclei)?;
            kernels = add(kernels, product(&[count, pair])?)?;
        }
    }
    let bytes = sum(&[
        product(&[8, p.functions, p.functions])?, // returned matrix
        product(&[256, p.shells])?,               // offsets and shell bookkeeping
        kernels,
        1 << 20, // cold Boys table and fixed bookkeeping, not worker stacks
    ])?;
    isize::try_from(bytes).map_err(|_| overflow())?;
    Ok(bytes)
}

fn pair_bytes(l: u64, m: u64, nuclei: u64) -> Result<u64> {
    let i = (l + 1) * (l + 2) / 2;
    let j = (m + 1) * (m + 2) / 2;
    let dim = l + m + 1;
    sum(&[
        // Two Cartesian arrays, the first pure result, and the second transform's
        // half/output arrays: six blocks conservatively cover their overlap.
        product(&[48, i, j])?,
        // Kinetic builds E(li, lj+2): taller than overlap/nuclear E tables.
        product(&[24, l + 1, m + 3, l + m + 4])?,
        // Nuclear R and growing Boys ladder (including minimum-capacity slack).
        product(&[8, dim.pow(4) + 2 * dim + 8])?,
        // Both transforms and their Cartesian-overlap normalization matrices.
        product(&[16, i * i + j * j])?,
        // Component arrays and growing intermediate Cartesian power lists.
        product(&[
            4,
            i + j,
            number(size_of::<Component>() + size_of::<(u32, u32, u32)>())?,
        ])?,
        product(&[number(size_of::<(f64, [f64; 3])>())?, nuclei])?,
    ])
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
fn overflow() -> QError {
    QError::InvalidInput {
        field: "integrals.native_core_workspace".into(),
        message: "native core one-electron workspace size overflow".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
    use qemicore_basis::Shell;
    use qemicore_mol::{Atom, Molecule, Point};
    use qemicore_tensor::workspace::Reservation;

    #[test]
    fn moment_quote_dominates_all_supported_rank_recurrences_through_i() {
        for l in 0..=6_u64 {
            for m in 0..=6_u64 {
                let i = (l + 1) * (l + 2) / 2;
                let j = (m + 1) * (m + 2) / 2;
                for rank in 1..=u64::from(crate::MAX_CARTESIAN_MOMENT_RANK) {
                    // Three unraised E tables plus the two width=(rank+1)
                    // moment/next vectors. Axes and primitive pairs are serial.
                    let inventory = 24 * (l + 1) * (m + 1) * (l + m + 2)
                        + 16 * (rank + 1)
                        + 48 * i * j
                        + 16 * (i * i + j * j)
                        + 4 * (i + j)
                            * number(size_of::<Component>() + size_of::<(u32, u32, u32)>())
                                .unwrap();
                    assert!(pair_bytes(l, m, 0).unwrap() >= inventory);
                }
            }
        }
    }

    #[test]
    fn funded_moment_quote_preserves_native_matrix_bits_for_every_rank() {
        let ctx = Ctx::new();
        let basis = super::super::tests::basis();
        let mol = Molecule::new(
            basis
                .shells
                .iter()
                .map(|s| Atom::new("H", s.center).unwrap())
                .collect(),
            0,
            2,
        )
        .unwrap();
        let bytes = MdEngine::moment_workspace_bytes(&ctx, &basis).unwrap();
        assert_eq!(
            bytes,
            MdEngine::dipole_workspace_bytes(&ctx, &basis).unwrap()
        );
        for rank in 1..=crate::MAX_CARTESIAN_MOMENT_RANK {
            let operator = OneElectronOperator::CartesianMoment([rank, 0, 0]);
            let expected = MdEngine
                .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
                .unwrap();
            let root = Ctx::new().with_memory_limit(bytes);
            let work = root.reserve_memory(bytes).unwrap();
            let actual = MdEngine
                .one_electron(&work, &mol, &basis, operator, Derivative::Value)
                .unwrap();
            assert_eq!(root.memory().used(), bytes);
            assert_eq!(
                actual
                    .as_slice()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .as_slice()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            drop(actual);
            drop(work);
            assert_eq!(root.memory().used(), 0);
        }
    }

    #[test]
    fn shell_histogram_matches_explicit_pairs_through_i() {
        let shells = (0..=6)
            .map(|l| Shell::new_pure(l, vec![1.], &[1.], Point::bohr(0., 0., 0.), 0).unwrap())
            .collect();
        let basis = BasisSet {
            name: "synthetic".into(),
            shells,
        };
        let p = Profile::new(&Ctx::new(), &basis).unwrap();
        let mut expected = 8 * p.functions.pow(2) + 256 * p.shells + (1 << 20);
        for a in &basis.shells {
            for b in &basis.shells {
                let l = u64::from(a.l);
                let m = u64::from(b.l);
                let i = number(a.cart_size()).unwrap();
                let j = number(b.cart_size()).unwrap();
                let dim = l + m + 1;
                expected += 48 * i * j
                    + 24 * (l + 1) * (m + 3) * (l + m + 4)
                    + 8 * (dim.pow(4) + 2 * dim + 8)
                    + 16 * (i * i + j * j)
                    + 4 * (i + j)
                        * number(size_of::<Component>() + size_of::<(u32, u32, u32)>()).unwrap()
                    + 3 * number(size_of::<(f64, [f64; 3])>()).unwrap();
            }
        }
        assert_eq!(bytes(&Ctx::new(), &basis, 3).unwrap(), expected);
    }

    #[test]
    fn native_core_matrices_preserve_bits_under_exact_quote() {
        let basis = super::super::tests::basis();
        let mol = Molecule::new(
            basis
                .shells
                .iter()
                .map(|s| Atom::new("H", s.center).unwrap())
                .collect(),
            0,
            2,
        )
        .unwrap();
        let quote =
            MdEngine::core_one_electron_workspace_bytes(&Ctx::new(), &basis, mol.len()).unwrap();
        for operator in [
            OneElectronOperator::Overlap,
            OneElectronOperator::Kinetic,
            OneElectronOperator::NuclearAttraction,
        ] {
            let expected = MdEngine
                .one_electron(&Ctx::new(), &mol, &basis, operator, Derivative::Value)
                .unwrap();
            for threads in [1, 2, 8] {
                let root = Ctx::new().with_memory_limit(quote);
                let held = Reservation::new(&root, quote).unwrap();
                assert_eq!(root.memory().used(), quote);
                let work = root.child("core-quote").with_memory_limit(quote);
                let actual = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| {
                        MdEngine.one_electron(&work, &mol, &basis, operator, Derivative::Value)
                    })
                    .unwrap();
                assert_eq!(
                    actual
                        .as_slice()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    expected
                        .as_slice()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
                drop(held);
                assert_eq!(root.memory().used(), 0);
            }
        }
    }

    #[test]
    fn storage_tracks_nuclei_cartesian_output_and_serial_primitives() {
        let ctx = Ctx::new();
        let mut basis = super::super::tests::basis();
        let quote = bytes(&ctx, &basis, 1).unwrap();
        assert_eq!(
            bytes(&ctx, &basis, 2).unwrap() - quote,
            number(basis.shells.len().pow(2) * size_of::<(f64, [f64; 3])>()).unwrap()
        );
        basis.shells.reverse();
        assert_eq!(bytes(&ctx, &basis, 1).unwrap(), quote);
        basis.shells[0].exponents.push(0.2);
        basis.shells[0].coefficients.push(0.1);
        assert_eq!(bytes(&ctx, &basis, 1).unwrap(), quote);
        basis.shells[0].pure = false;
        assert_eq!(bytes(&ctx, &basis, 1).unwrap() - quote, 8 * (100 - 81));
    }

    #[test]
    fn dipole_quote_bounds_native_tables_and_transforms_through_i() {
        let ctx = Ctx::new();
        let mut basis = BasisSet {
            name: "dipole inventory".into(),
            shells: (0..=6)
                .map(|l| Shell::new_pure(l, vec![1.], &[1.], Point::bohr(0., 0., 0.), 0).unwrap())
                .collect(),
        };
        let quote = MdEngine::dipole_workspace_bytes(&ctx, &basis).unwrap();
        let mut inventory = 8 * number(basis.n_functions().pow(2)).unwrap()
            + 256 * number(basis.shells.len()).unwrap()
            + (1 << 20);
        for a in &basis.shells {
            for b in &basis.shells {
                let (l, m) = (u64::from(a.l), u64::from(b.l));
                let (i, j) = (
                    number(a.cart_size()).unwrap(),
                    number(b.cart_size()).unwrap(),
                );
                // dipole_at uses three unraised E tables, one Cartesian block,
                // component lists and the same pure transforms as the core.
                let dipole = 24 * (l + 1) * (m + 1) * (l + m + 2)
                    + 48 * i * j
                    + 16 * (i * i + j * j)
                    + 4 * (i + j)
                        * number(size_of::<Component>() + size_of::<(u32, u32, u32)>()).unwrap();
                assert!(pair_bytes(l, m, 0).unwrap() >= dipole);
                inventory += dipole;
            }
        }
        assert!(quote >= inventory);
        assert_eq!(quote, bytes(&ctx, &basis, 0).unwrap());
        basis.shells.reverse();
        assert_eq!(
            MdEngine::dipole_workspace_bytes(&ctx, &basis).unwrap(),
            quote
        );
        basis.shells[0].exponents.push(0.2);
        basis.shells[0].coefficients.push(0.1);
        assert_eq!(
            MdEngine::dipole_workspace_bytes(&ctx, &basis).unwrap(),
            quote
        );
        basis.shells[0].pure = false;
        let growth = 8 * (basis.n_functions().pow(2) - 49_usize.pow(2));
        assert_eq!(
            MdEngine::dipole_workspace_bytes(&ctx, &basis).unwrap() - quote,
            number(growth).unwrap()
        );
        assert_eq!(ctx.memory().used(), 0, "a quote does not reserve");
    }

    #[test]
    fn dipole_quote_preserves_axis_bits_with_exact_short_and_held_admission() {
        let basis = super::super::tests::basis();
        let mol = Molecule::new(
            basis
                .shells
                .iter()
                .map(|s| Atom::new("H", s.center).unwrap())
                .collect(),
            0,
            2,
        )
        .unwrap();
        let quote = MdEngine::dipole_workspace_bytes(&Ctx::new(), &basis).unwrap();
        let short = Ctx::new().with_memory_limit(quote - 1);
        assert_eq!(
            Reservation::new(&short, quote).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        for axis in [crate::Axis::X, crate::Axis::Y, crate::Axis::Z] {
            let operator = OneElectronOperator::Dipole(axis);
            let expected = MdEngine
                .one_electron(&Ctx::new(), &mol, &basis, operator, Derivative::Value)
                .unwrap();
            for threads in [1, 2, 8] {
                let root = Ctx::new().with_memory_limit(quote);
                let byte = root.reserve_memory(1).unwrap();
                assert_eq!(root.memory().used(), 1);
                assert_eq!(
                    Reservation::new(&root, quote).unwrap_err().code(),
                    "MEM_EXCEEDED"
                );
                assert_eq!(root.memory().used(), 1);
                drop(byte);
                assert_eq!(root.memory().used(), 0);
                let held = Reservation::new(&root, quote).unwrap();
                let work = root.child("dipole-quote").with_memory_limit(quote);
                let actual = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| {
                        MdEngine.one_electron(&work, &mol, &basis, operator, Derivative::Value)
                    })
                    .unwrap();
                assert_eq!(
                    actual
                        .as_slice()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    expected
                        .as_slice()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
                assert_eq!(root.memory().used(), quote);
                drop(actual);
                drop(held);
                assert_eq!(root.memory().used(), 0);
            }
        }
    }

    #[test]
    fn dipole_quote_refuses_malformed_basis_and_cancellation() {
        let ctx = Ctx::new();
        let mut basis = super::super::tests::basis();
        basis.shells[0].coefficients.clear();
        assert_eq!(
            MdEngine::dipole_workspace_bytes(&ctx, &basis)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        ctx.cancel_token().cancel();
        assert_eq!(
            MdEngine::dipole_workspace_bytes(&ctx, &super::super::tests::basis())
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn potential_quote_covers_serial_chunks_and_core_scratch_through_i() {
        let ctx = Ctx::new();
        let basis = BasisSet {
            name: "potential inventory".into(),
            shells: (0..=6)
                .map(|l| Shell::new_pure(l, vec![1.], &[1.], Point::bohr(0., 0., 0.), 0).unwrap())
                .collect(),
        };
        for points in [0, 1, 255, 256, 257, 513] {
            let mut peak = 0;
            for a in &basis.shells {
                for b in &basis.shells {
                    let (l, m) = (u64::from(a.l), u64::from(b.l));
                    let (i, j) = (
                        number(a.cart_size()).unwrap(),
                        number(b.cart_size()).unwrap(),
                    );
                    let dim = l + m + 1;
                    let kernel = 16 * number(points.min(256)).unwrap() * i * j
                        + 48 * i * j
                        + 24 * (l + 1) * (m + 3) * (l + m + 4)
                        + 8 * (dim.pow(4) + 2 * dim + 8)
                        + 16 * (i * i + j * j)
                        + 4 * (i + j)
                            * number(size_of::<Component>() + size_of::<(u32, u32, u32)>())
                                .unwrap();
                    peak = peak.max(kernel);
                }
            }
            let expected = 8 * number(points).unwrap()
                + 256 * 7
                + (1 << 20)
                + if points == 0 { 0 } else { peak };
            assert_eq!(potential_bytes(&ctx, &basis, points).unwrap(), expected);
        }
        assert_eq!(ctx.memory().used(), 0, "a quote does not reserve");
    }

    #[test]
    fn potential_quote_tracks_output_not_serial_primitive_or_pair_count() {
        let ctx = Ctx::new();
        let mut basis = super::super::tests::basis();
        let quote = potential_bytes(&ctx, &basis, 256).unwrap();
        assert_eq!(potential_bytes(&ctx, &basis, 257).unwrap() - quote, 8);
        basis.shells.reverse();
        assert_eq!(potential_bytes(&ctx, &basis, 256).unwrap(), quote);
        basis.shells[0].exponents.push(0.2);
        basis.shells[0].coefficients.push(0.1);
        assert_eq!(potential_bytes(&ctx, &basis, 256).unwrap(), quote);
        basis.shells.push(basis.shells[0].clone());
        assert_eq!(potential_bytes(&ctx, &basis, 256).unwrap() - quote, 256);
    }

    #[test]
    fn potential_quote_refuses_invalid_overflow_and_cancellation_without_work() {
        let ctx = Ctx::new();
        let mut basis = super::super::tests::basis();
        assert!(potential_bytes(&ctx, &basis, usize::MAX).is_err());
        assert!(potential_total(&Profile::default(), u64::MAX).is_err());
        assert!(
            potential_total(
                &Profile {
                    shells: u64::MAX,
                    ..Profile::default()
                },
                1
            )
            .is_err()
        );
        basis.shells[0].coefficients.clear();
        assert_eq!(
            potential_bytes(&ctx, &basis, 1).unwrap_err().code(),
            "INVALID_INPUT"
        );
        ctx.cancel_token().cancel();
        assert_eq!(
            potential_bytes(&ctx, &super::super::tests::basis(), 1)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn invalid_overflow_and_cancelled_quotes_do_no_integral_work() {
        let ctx = Ctx::new();
        let mut basis = super::super::tests::basis();
        assert!(bytes(&ctx, &basis, usize::MAX).is_err());
        assert!(
            total(
                &Profile {
                    functions: u64::MAX,
                    ..Profile::default()
                },
                1
            )
            .is_err()
        );
        assert!(
            total(
                &Profile {
                    counts: [u64::MAX; 7],
                    ..Profile::default()
                },
                1
            )
            .is_err()
        );
        basis.shells[0].coefficients.clear();
        assert_eq!(bytes(&ctx, &basis, 1).unwrap_err().code(), "INVALID_INPUT");
        ctx.cancel_token().cancel();
        assert_eq!(
            bytes(&ctx, &super::super::tests::basis(), 1)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

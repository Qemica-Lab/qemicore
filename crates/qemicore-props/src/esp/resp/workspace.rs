//! Source-owned quotes for the existing two-stage surface/solve reservations.
//! Caller inputs and storage retained after return are additional.
use qemicore_common::Result;

fn dimensions(atoms: usize, conformers: usize) -> Result<u64> {
    if !(1..=super::MAX_ATOMS).contains(&atoms)
        || !(1..=super::ensemble::MAX_CONFORMERS).contains(&conformers)
    {
        return Err(super::invalid(
            "workspace",
            "requires 1–256 atoms and 1–64 conformers",
        ));
    }
    Ok(atoms as u64)
}

pub(super) fn surface_bytes(atoms: usize, conformers: usize) -> Result<u64> {
    let n = dimensions(atoms, conformers)?;
    Ok((16 << 20) + 64 * 4096 * n * conformers as u64)
}

/// Native single-geometry borrowed-sample fit reservation.
/// # Errors
/// Refuses atom counts outside 1–256; no sample or chemical validation is implied.
pub fn sample_bytes(atoms: usize) -> Result<u64> {
    let n = dimensions(atoms, 1)?;
    Ok((1 << 20) + 128 * (n + 1).pow(2))
}

/// Native single-geometry surface plus nested fit reservation.
/// # Errors
/// Refuses atom counts outside 1–256. Density/basis validation remains in fitting.
pub fn density_bytes(atoms: usize) -> Result<u64> {
    Ok(surface_bytes(atoms, 1)? + sample_bytes(atoms)?)
}

/// Native shared-charge ensemble borrowed-sample reservation.
/// # Errors
/// Refuses counts outside 1–256 atoms and 1–64 conformers.
pub fn shared_sample_bytes(atoms: usize, conformers: usize) -> Result<u64> {
    let n = dimensions(atoms, conformers)?;
    Ok((1 << 20) + 160 * (n + 1).pow(2))
}

/// Native shared-charge ensemble surfaces plus nested solve reservation.
/// # Errors
/// Refuses counts outside 1–256 atoms and 1–64 conformers.
pub fn shared_density_bytes(atoms: usize, conformers: usize) -> Result<u64> {
    Ok(surface_bytes(atoms, conformers)? + shared_sample_bytes(atoms, conformers)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quotes_preserve_existing_reservations_and_refuse_unbounded_dimensions() {
        for atoms in [1, 3, 256] {
            let n = atoms as u64;
            assert_eq!(
                sample_bytes(atoms).unwrap(),
                (1 << 20) + 128 * (n + 1).pow(2)
            );
            assert_eq!(
                density_bytes(atoms).unwrap(),
                (17 << 20) + 64 * 4096 * n + 128 * (n + 1).pow(2)
            );
            for count in [1, 2, 64] {
                assert_eq!(
                    shared_density_bytes(atoms, count).unwrap(),
                    (17 << 20) + 64 * 4096 * n * count as u64 + 160 * (n + 1).pow(2)
                );
            }
        }
        for atoms in [0, 257, usize::MAX] {
            assert!(sample_bytes(atoms).is_err());
            assert!(density_bytes(atoms).is_err());
            assert!(shared_sample_bytes(atoms, 1).is_err());
            assert!(shared_density_bytes(atoms, 1).is_err());
        }
        for count in [0, 65, usize::MAX] {
            assert!(shared_sample_bytes(1, count).is_err());
            assert!(shared_density_bytes(1, count).is_err());
        }
    }
}

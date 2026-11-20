//! Lossless wire provenance for the initial fixed primitive chart.
use qemicore_common::{
    Result,
    schema::result::{InternalPrimitiveInfo as Wire, LinearBendOptimizationInfo},
};
use qemicore_opt::internal::{Coordinates, LINEAR_FRAME_ALGORITHM, Linearization, Primitive};

pub(super) fn info(
    coordinates: &Coordinates,
    frame: &Linearization<'_>,
) -> Result<LinearBendOptimizationInfo> {
    Ok(LinearBendOptimizationInfo {
        algorithm: LINEAR_FRAME_ALGORITHM.into(),
        coordinates: primitives(coordinates)?,
        initial_non_rigid: frame.non_rigid_degrees(),
        final_non_rigid: frame.non_rigid_degrees(),
        initial_rotational_gauge: frame.rotational_gauge(),
        final_rotational_gauge: frame.rotational_gauge(),
    })
}

pub(super) fn primitives(coordinates: &Coordinates) -> Result<Vec<Wire>> {
    coordinates
        .primitives()
        .iter()
        .map(|p| {
            Ok(match *p {
                Primitive::Bond(atoms) => Wire::Bond {
                    atoms: indices(atoms)?,
                },
                Primitive::Angle(atoms) => Wire::Angle {
                    atoms: indices(atoms)?,
                },
                Primitive::Dihedral(atoms) => Wire::Dihedral {
                    atoms: indices(atoms)?,
                },
                Primitive::ReferencedBend { atoms, component } => Wire::ReferencedBend {
                    atoms: indices(atoms)?,
                    component,
                },
                Primitive::AxialBend {
                    atoms,
                    axis,
                    component,
                } => Wire::AxialBend {
                    atoms: indices(atoms)?,
                    axis,
                    component,
                },
                Primitive::Direction { atoms, axis } => Wire::Direction {
                    atoms: indices(atoms)?,
                    axis,
                },
            })
        })
        .collect()
}

fn indices<const N: usize>(atoms: [usize; N]) -> Result<[u32; N]> {
    let mut result = [0; N];
    for (out, atom) in result.iter_mut().zip(atoms) {
        *out = atom
            .checked_add(1)
            .and_then(|a| u32::try_from(a).ok())
            .ok_or_else(|| super::invalid("frame atom index exceeds the schema range"))?;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_common::ctx::Ctx;
    use qemicore_mol::{Atom, Molecule, Point};

    #[test]
    fn wire_primitives_preserve_atom_order_references_axes_and_components() {
        let ctx = Ctx::new();
        let mol = Molecule::new(
            [[0., 0., -2.], [0., 0., 0.], [0.02, 0., 2.], [1., 1., 0.]]
                .map(|p| Atom::new("H", Point::bohr(p[0], p[1], p[2])).unwrap())
                .to_vec(),
            0,
            1,
        )
        .unwrap();
        let primitives = vec![
            Primitive::Bond([0, 1]),
            Primitive::Angle([0, 1, 3]),
            Primitive::Dihedral([0, 1, 3, 2]),
            Primitive::ReferencedBend {
                atoms: [0, 1, 2, 3],
                component: 1,
            },
            Primitive::AxialBend {
                atoms: [0, 1, 2],
                axis: 1,
                component: 0,
            },
            Primitive::Direction {
                atoms: [2, 0],
                axis: 2,
            },
        ];
        let coordinates = Coordinates::new(&ctx, &mol, primitives).unwrap();
        let frame = coordinates.linearize(&ctx, &mol).unwrap();
        let wire = info(&coordinates, &frame).unwrap();
        assert_eq!(
            wire.coordinates,
            vec![
                Wire::Bond { atoms: [1, 2] },
                Wire::Angle { atoms: [1, 2, 4] },
                Wire::Dihedral {
                    atoms: [1, 2, 4, 3]
                },
                Wire::ReferencedBend {
                    atoms: [1, 2, 3, 4],
                    component: 1
                },
                Wire::AxialBend {
                    atoms: [1, 2, 3],
                    axis: 1,
                    component: 0
                },
                Wire::Direction {
                    atoms: [3, 1],
                    axis: 2
                },
            ]
        );
        let roundtrip: LinearBendOptimizationInfo =
            serde_json::from_value(serde_json::to_value(&wire).unwrap()).unwrap();
        assert_eq!(roundtrip, wire);
        assert!(indices([usize::MAX]).is_err());
    }
}

# PySCF trajectories for the MD cross-check

`md-reference.json` holds two microcanonical trajectories of water in
def2-SVP written by PySCF 2.13.0's `pyscf.md.NVE` (velocity Verlet) on
2026-11-23 with `generate.py`: restricted Hartree–Fock and PBE (grid level 5,
the quadrature's own derivative included in the forces —
`grid_response = True`, which PySCF leaves off by default). Both start from
the same stated positions and velocities, step 0.5 fs, and record 21 frames
(the start and 20 steps): positions in bohr, velocities in bohr per atomic
unit of time, potential and kinetic energy in Hartree. `masses_au` are the
masses PySCF used (most abundant isotope), in electron masses.

Run with `python -I generate.py > /dev/null`; the script writes the file
beside itself. No test runs PySCF.

Used by `tests/tests/md_pyscf_reference.rs`: a qemicore MD job from the same
start follows the Hartree–Fock trajectory to 1e-7 bohr and 1e-8 Eh over all
20 steps (measured: 9e-9 bohr, 1e-10 Eh), and the PBE one over its first 8
steps on the `fine` grid to 5e-6 bohr and 1e-7 Eh. The PBE agreement is the
quadratures': on qemicore's default grid the 20-step trajectories are 5e-5
bohr and 2.5e-6 Eh apart, on `fine` 2e-6 bohr and 3e-8 Eh.

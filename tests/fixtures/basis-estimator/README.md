# Rung energies for the basis-set error estimate of a ladder

`rungs.json` holds energies in Hartree under the keys `<molecule>|<cardinal>`
(cardinal 2 to 6 for cc-pVDZ to cc-pV6Z):

- `hf`: the RHF total energy;
- `mp2_ae`, `mp2_fc`: the MP2 correlation energy, all electrons correlated and
  with the conventional core frozen (1s for B–Ne, 1s2s2p for Cl and Ar);
- `ccsdt_fc`: the frozen-core CCSD(T) correlation energy (Ne, HF, H₂O, to
  cc-pV5Z only).

| Rows | Molecules | Program | Script |
|---|---|---|---|
| cc-pVDZ to cc-pV5Z | H₂, Ne, HF, H₂O, NH₃, N₂, CO | PySCF 2.13.0 | `calib.py` |
| cc-pVDZ to cc-pV5Z | He, BH, F₂, HCl, Ar | PySCF 2.13.0 | `calib_more.py` |
| cc-pV6Z (`hf`, `mp2_ae`, `mp2_fc`) | H₂, Ne, HF, H₂O | ORCA 6.1.1 | `calib6.py` |
| cc-pV6Z (`hf`, `mp2_fc`) | He, BH, Ar, HCl, N₂, CO, F₂ | ORCA 6.1.1 | `calib6_more.py` |

All written once on 2026-11-22; geometries are in the scripts, in ångström.
PySCF 2.13 has no cc-pV6Z, which is why those rows are ORCA's (conventional
MP2, serial). ORCA's neon cc-pV5Z energies equal PySCF's to 2e-10 Eh,
Hartree–Fock and both MP2 energies. No test runs PySCF or ORCA.

Used by `tests/tests/basis_auto_jobs.rs`:

- to hold the claims documented on
  `qemicore_basis::auto::select::ladder_estimate` — the estimate of a
  `cc-pV[DT]Z`, `cc-pV[TQ]Z` and `cc-pV[Q5]Z` ladder is at or above its
  error, in each regime of convergence it is offered in, the reference being
  the largest recorded rung's Hartree–Fock energy with its geometric tail
  and the two-point correlation limit of the two largest rungs;
- `H2|5` is what the vendored cc-pV5Z is checked against.

cc-pV6Z is not vendored in qemicore; that reference is external.

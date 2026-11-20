# Committed weights of the learned providers

Each file is `{schema, hash, model}`: `hash` is the blake3 content hash of
`model` under `schema` (`qemicore_ai::model::seal`), checked on every load,
and every regressor's conformal calibration is replayed bit for bit on load.
Native Gaussian-process models only (decided 2026-10-18): no candle,
burn or safetensors. Each `model` stores its own training examples, so the
fast tests refit every regressor from them and require identical bits.

Generated 2026-10-18 by engine 0.1.0 on a laptop (aarch64 macOS),
release build, with

```text
QEMICORE_AI_WRITE=1 cargo test --release --offline -p qemicore-ai --test train overlap -- --ignored
QEMICORE_AI_WRITE=1 cargo test --release --offline -p qemicore-ai --test train planner
```

`pair-density.json` (the version-3 guess, `learned:v3`) was generated
2026-11-18 the same way, in a release build
(`QEMICORE_AI_WRITE=1 cargo test --release --offline -p qemicore-ai --test train pair_density -- --ignored`;
3 min 57 s for the engine runs, cross-validation and benchmark of five bases,
after the build). It replaces the version-2 file (`qemicore.ai.pair-density/1`,
s and p shells, H Li C N O F, STO-3G and 6-31G), which this build no longer
reads: there is no compatibility loader, and a version-2 file is refused by
name.

What the file holds, per basis: the training records (each converged
`P − P_SAD`, and `P_α − P_β` of an open shell, as the model sees it — every
atom's own block, every atom pair's cylindrical components — in thousandths
of an electron, with the geometry to the micro-bohr), the cross-validation
of the ridge, a content hash of the weights the records give, the held-out
benchmark, and the classes that benchmark admitted. **The weights are not in
the file.** The first use of a basis refits them from its records and
requires the stored hash bit for bit (`PairDensityModel::groups`;
`PairDensityModel::verify` does every basis and the fast tests call it).
Loading the file checks its content hash and that the admissions are what
the benchmark gives; measured in a release build, loading takes 0.07 s and
the first use of a basis 0.06 s (STO-3G), 0.12 s (6-31G), 0.17 s (6-31G*),
0.22 s (def2-SVP) or 0.20 s (cc-pVDZ) for the density, and about as much
again for the spin density the first time an open shell asks. Refitting
every basis at load, as version 2 did, would take 1.6 s.

Trained on 82 neutral closed-shell molecules, 27 closed-shell ions and 28
radicals and triplets of H, Li, Be, B, C, N, O, F, Na, Mg, Al, Si, P, S, Cl
at four bond-length scalings (0.90, 1.00, 1.10, 1.25), all built by formula
in `qemicore_ai::pair_density::molecules`; the density is fitted on the
neutral and ion records together (ridge λ = 1, 3, 3, 3, 1 for STO-3G, 6-31G,
6-31G*, def2-SVP, cc-pVDZ, by leave-one-family-out cross-validation on the
training records), the spin density on every record (λ = 0.01 in each).

Its benchmark: one plain DIIS loop (RHF, or UHF for the open shells) to
`‖FPS − SPF‖ < 1e-8`, mean Fock builds (mean starting error
`‖(P₀ − P)S‖_F`), on held-out geometries (every training molecule at the
scalings 0.95, 1.05, 1.18) and held-out molecules (16 neutral, 8 ions, 7
open shells, none in training, at 1.00 and 1.10). The last column counts the
cases where `learned:v3` took fewer / as many / more Fock builds than SAD,
and those where it failed (did not converge, or converged to another state);
a bracket is how many starts of that guess converged when not all did.

| basis | class | held out | SAD | GWH | core | learned:v3 | fewer/equal/more/failed |
|---|---|---|---|---|---|---|---|
| STO-3G | neutral closed shell | 246 geometries | 10.48 (2.05) | 10.52 (1.70) | 11.47 (3.76) | 9.32 (0.28) | 212/34/0/0 |
| STO-3G | neutral closed shell | 32 molecules | 12.47 (2.41) | 12.41 (1.85) | 14.44 (4.44) | 11.72 (0.59) | 20/12/0/0 |
| STO-3G | closed-shell ions | 81 geometries | 8.98 (1.94) | 8.70 (1.40) | 10.15 (3.55) | 7.98 (0.33) | 70/10/1/0 |
| STO-3G | closed-shell ions | 16 molecules | 11.12 (2.29) | 11.44 (1.55) | 12.62 (4.30) | 10.38 (0.54) | 11/5/0/0 |
| STO-3G | neutral open shell | 77 geometries | 13.68 (1.54) | 13.11 (1.53) [75/77] | 14.04 (3.10) | 13.78 (0.36) [76/77] | 61/10/5/1 |
| STO-3G | neutral open shell | 14 molecules | 16.93 (2.18) | 17.43 (1.68) | 18.64 (4.51) | 16.21 (0.62) | 6/7/1/0 |
| 6-31G | neutral closed shell | 246 geometries | 12.50 (2.54) | 12.54 (2.06) | 14.30 (5.94) | 11.46 (0.50) | 212/34/0/0 |
| 6-31G | neutral closed shell | 32 molecules | 14.62 (3.06) | 14.41 (2.53) | 18.34 (7.07) | 13.88 (1.01) | 24/8/0/0 |
| 6-31G | closed-shell ions | 81 geometries | 11.54 (2.46) | 11.11 (1.94) | 13.14 (5.37) | 10.52 (0.63) | 70/11/0/0 |
| 6-31G | closed-shell ions | 16 molecules | 13.00 (3.16) | 13.19 (2.18) | 14.62 (6.35) | 12.12 (1.01) | 14/2/0/0 |
| 6-31G | neutral open shell | 80 geometries | 16.88 (1.93) | 16.20 (1.74) [79/80] | 17.76 (4.77) | 15.64 (0.53) | 69/8/3/0 |
| 6-31G | neutral open shell | 13 molecules | 20.31 (2.96) | 19.85 (2.21) | 24.31 (6.27) | 19.15 (0.81) | 8/4/1/0 |
| 6-31G* | neutral closed shell | 246 geometries | 13.38 (2.79) | 13.75 (3.13) | 15.30 (10.15) | 12.21 (0.50) | 221/25/0/0 |
| 6-31G* | neutral closed shell | 32 molecules | 15.44 (3.34) | 16.25 (3.75) | 18.81 (11.38) | 14.59 (0.95) | 22/10/0/0 |
| 6-31G* | closed-shell ions | 81 geometries | 12.16 (2.66) | 12.23 (2.65) | 13.43 (8.40) | 11.12 (0.64) | 72/9/0/0 |
| 6-31G* | closed-shell ions | 16 molecules | 14.00 (3.45) | 14.62 (3.22) | 15.81 (8.24) | 12.94 (1.03) | 15/1/0/0 |
| 6-31G* | neutral open shell | 81 geometries | 19.16 (2.12) | 17.76 (2.49) [80/81] | 19.15 (8.52) | 16.48 (0.53) [80/81] | 70/9/1/1 |
| 6-31G* | neutral open shell | 13 molecules | 20.85 (3.25) | 22.23 (3.26) | 22.92 (8.07) | 19.92 (0.79) | 10/3/0/0 |
| def2-SVP | neutral closed shell | 246 geometries | 13.46 (2.58) | 14.02 (2.97) | 15.35 (6.72) | 12.26 (0.47) | 221/25/0/0 |
| def2-SVP | neutral closed shell | 32 molecules | 15.47 (3.06) | 16.38 (3.45) | 18.19 (8.12) | 14.56 (0.90) | 24/7/1/0 |
| def2-SVP | closed-shell ions | 81 geometries | 12.32 (2.54) | 12.54 (2.39) | 13.80 (6.07) | 11.26 (0.60) | 71/10/0/0 |
| def2-SVP | closed-shell ions | 16 molecules | 14.19 (3.26) | 14.81 (2.94) | 15.88 (7.15) | 13.38 (0.94) | 10/6/0/0 |
| def2-SVP | neutral open shell | 79 geometries | 17.67 (1.95) | 17.77 (2.24) [78/79] | 18.64 (5.30) [78/79] | 16.49 (0.62) | 69/7/3/0 |
| def2-SVP | neutral open shell | 13 molecules | 20.92 (3.18) | 21.31 (2.84) | 22.38 (7.03) | 20.00 (0.77) | 10/3/0/0 |
| cc-pVDZ | neutral closed shell | 246 geometries | 13.45 (3.59) | 13.55 (5.11) | 15.70 (10.04) | 12.12 (0.54) | 230/16/0/0 |
| cc-pVDZ | neutral closed shell | 32 molecules | 15.44 (4.21) | 16.06 (6.24) | 18.56 (11.31) | 14.62 (1.11) | 22/10/0/0 |
| cc-pVDZ | closed-shell ions | 81 geometries | 12.26 (3.44) | 12.31 (4.61) | 14.19 (9.24) | 11.19 (0.78) | 71/10/0/0 |
| cc-pVDZ | closed-shell ions | 16 molecules | 14.12 (4.52) | 14.69 (6.09) | 16.75 (10.69) | 13.06 (1.20) | 14/2/0/0 |
| cc-pVDZ | neutral open shell | 80 geometries | 17.75 (2.74) | 17.43 (4.08) | 19.39 (8.14) [79/80] | 16.43 (0.70) | 67/10/3/0 |
| cc-pVDZ | neutral open shell | 13 molecules | 21.00 (4.58) | 22.38 (6.21) | 23.62 (10.61) | 19.85 (0.99) | 10/3/0/0 |

**The envelope.** A class is admitted in a basis only if, over all its
held-out cases there (geometries and molecules together), `learned:v3` never
took more Fock builds than SAD, never failed, and took fewer on average.
Admitted (8 of 15): neutral closed shells in STO-3G, 6-31G, 6-31G* and
cc-pVDZ; closed-shell ions (charge −1 to +1) in 6-31G, 6-31G*, def2-SVP and
cc-pVDZ. Refused, so SAD runs:

- closed-shell ions in STO-3G: one case of 97 above SAD (`N3-` at 1.05, ten
  Fock builds against nine);
- neutral closed shells in def2-SVP: one case of 278 above SAD (the held-out
  `CH2F2` at 1.00, fifteen against fourteen);
- open shells in every basis: 6, 4, 1, 3 and 3 cases above SAD (STO-3G to
  cc-pVDZ) and two starts that did not converge (`NF` triplet at 1.18 in
  STO-3G; `CN` at 1.05 in 6-31G*). No start converged to another UHF
  solution; on average the start takes 6–7% fewer Fock builds than SAD in
  four bases and more in STO-3G (13.87 → 14.16).

Every converged energy of an admitted class is SAD's. The measuring loop did
not converge from SAD for some radicals at some scalings (`CN`, `BO`, `NO2`,
`NF`, `HCO`, `NO`, `HO2`, `ClO`, `H2CN`; two to four training records and
three to six benchmark cases per basis) and they gave no record and no
comparison; triplet `O2` at 0.95 is outside the records' cover. The file
lists each (`skipped`).

Three choices were made by looking at this benchmark, so the figures do not
hold out from them: the idempotent final step (kept from version 2, which
chose it on its own benchmark), fitting one density model on the neutral and
ion records together (of four candidate sets of classes, measured in STO-3G
and 6-31G), and the spin-density start for open shells over filling the
natural orbitals of the spin-summed prediction (measured in the same two
bases; neither passes). `qemicore_ai::pair_density` gives the candidates'
figures.

A locally retrained file (`qemicore_ai::flywheel`, version `v3-local` by
default) has the same schema; it is written where the user says, never
here, and its card names the store it was trained on. It keeps its base's
ridges and admissions until `qemicore train --benchmark` measures its own.

Without `QEMICORE_AI_WRITE=1` the same commands retrain and require the
committed bytes. Every training input is generated by this engine (RHF and UHF,
exact sector diagonalisation) or read from the
vendored ladder calibrations in `data/benchmarks/`; nothing comes from another
program.

| file | schema | content hash (blake3) | size | trained on |
|---|---|---|---|---|
| `overlap.json` | `qemicore.ai.overlap/1` | `8efd867da2ee8e9a07401bb3cff0605ef0e06625fc19721fdbdb4d2c2fe5703a` | 28 KB | exact overlaps of Hubbard chains/rings (4, 6 sites) and H4/STO-3G |
| `pair-density.json` | `qemicore.ai.pair-density/2` | `cdf5efff55d91606a14b7387479ce50f45f25f9d73f976a577d8ed673dcc2d58` | 3.6 MB | converged RHF and UHF densities less SAD of 137 molecules of H–Cl (82 neutral closed shell, 27 closed-shell ions, 28 open shell) at four scalings, in STO-3G, 6-31G, 6-31G*, def2-SVP and cc-pVDZ (stored as records; weights refitted on first use of a basis and held to a stored hash) |
| `planner.json` | `qemicore.ai.planner/1` | `5839b0ccd2ddfe0936bada720ecc84bfe83b3012533ecb6b284730c1ee2244db` | 84 KB | per-reaction ladder residuals of `data/benchmarks/ladder-reactions.json` and `dft-ladder-reactions.json` |

A file regenerated on another platform may differ in the last bit of a
kernel exponential; the regeneration test then fails, which is the intended
direction of failure.

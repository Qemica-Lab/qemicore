# Committed weights of the research track

A research result, not a provider a job can select (`qemicore_ai::research`).
Same sealing as the files one directory up: `{schema, hash, model}`, `hash`
the blake3 content hash of `model` under `schema`, checked on every load, and
every regressor's conformal calibration replayed bit for bit on load. Native
Gaussian-process models only (decided 2026-10-18). The `model` stores
its own training examples, so the fast tests refit every regressor from them
and require identical bits.

Generated 2026-10-19 by engine 0.1.0 on a laptop (aarch64 macOS),
release build, with

```text
QEMICORE_AI_WRITE=1 cargo test --release --offline -p qemicore-ai --test research_train -- --ignored
```

(about three minutes, nearly all of it the exponent optimisations). Without
`QEMICORE_AI_WRITE=1` the same command retrains and requires the committed
bytes. Every training input is an RHF calculation of this engine on
geometries generated in `research/mod.rs` (approximate, entered from memory,
sampling points only); nothing comes from another program.

| file | schema | content hash (blake3) | size | trained on |
|---|---|---|---|---|
| `basis.json` | `qemicore.ai.research.basis/1` | `84b4d8406417a3d82444bc040051484c43ee0d9814479717786ab510d836ec19` | 216 KB | per-molecule optimal STO-3G exponent scales of H2, CH4, NH3, H2O, HCN, H2CO, C2H2, H2O2, C2H6, CH3CN, HCOOH at four scalings |

`orbitals.json`, the AI-generated starting orbitals, saved 0.2 SCF iterations
beyond the SAD-Fock orbitals and was removed on 2026-11-18.

A file regenerated on another platform may differ in the last bit of a
kernel exponential; the regeneration test then fails, which is the intended
direction of failure.

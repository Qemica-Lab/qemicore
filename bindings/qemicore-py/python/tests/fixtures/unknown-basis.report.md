+++
qemicore = "0.1.0"
run      = "ae5c51e7"
schema   = "result/0.1"
status   = "fail"
formula  = ""
+++

#  — 

run `ae5c51e7` · engine `native-md` · det `strong/fp64`

## Status — fail

`UNSUPPORTED` — unsupported: basis set "no-such-basis" (this build vendors STO-3G, 6-31G, 6-31G*, 6-31G**, cc-pVDZ, cc-pVTZ, aug-cc-pVDZ, cc-pVQZ, cc-pVDZ-RIFIT, cc-pVTZ-RIFIT, cc-pVQZ-RIFIT, def2-universal-JKFIT. Basis sets are vendored, not downloaded: see data/basis/manifest.toml for how to add one)

Exit code `3`. Replay: `qemicore rerun ae5c51e7`

## Data

```json qemicore-result
{
  "schema": "result/0.1",
  "status": "fail",
  "run": {
    "id": "ae5c51e7",
    "version": "0.1.0",
    "numerical_convention": "native-occupied-frame/1",
    "engine": "native-md",
    "wall_seconds": 0.001429792,
    "determinism": "strong/fp64",
    "memory_limit_bytes": 4294967296
  },
  "formula": "",
  "plan": {
    "level": "",
    "rationale": ""
  },
  "energy": {
    "total": null,
    "scf": null,
    "nuclear": null
  },
  "unc": {
    "terms": [],
    "combination": "linear"
  },
  "diag": {
    "converged": false,
    "iterations": 0,
    "residual": null
  },
  "warnings": [],
  "error": {
    "code": "UNSUPPORTED",
    "what": "basis set \"no-such-basis\"",
    "hint": "this build vendors STO-3G, 6-31G, 6-31G*, 6-31G**, cc-pVDZ, cc-pVTZ, aug-cc-pVDZ, cc-pVQZ, cc-pVDZ-RIFIT, cc-pVTZ-RIFIT, cc-pVQZ-RIFIT, def2-universal-JKFIT. Basis sets are vendored, not downloaded: see data/basis/manifest.toml for how to add one"
  }
}
```

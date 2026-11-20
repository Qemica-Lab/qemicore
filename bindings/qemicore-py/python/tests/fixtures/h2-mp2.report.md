+++
qemicore = "0.1.0"
run      = "88f57e87"
schema   = "result/0.1"
status   = "ok"
formula  = "H2"
e_total  = -1.1441365714
unc      = 0.0049572717
unit     = "Eh"
+++

# H2 — MP2/6-31G

run `88f57e87` · engine `native-md` · det `strong/fp64`

## Result

| quantity | value | unit | ± |
|---|---:|---|---:|
| **E** | `-1.1441365714` | Eh | `4.96e-3` |
| E(scf) | `-1.1267553135` | Eh | |
| E(nuc) | `0.7151043391` | Eh | |
| E(corr) | `-0.0173812579` | Eh | |

Dipole moment `0.0000` D (`0.0000`, `0.0000`, `-0.0000` D), about the centre of nuclear charge.

Quadrupole moment (traceless, Buckingham) about the centre of nuclear charge, D·Å: `xx -0.2121`, `yy -0.2121`, `zz 0.4242`, `xy 0.0000`, `xz 0.0000`, `yz 0.0000`.

Octupole moment (traceless, Buckingham) about the centre of nuclear charge, D·Å²: `xxx 0.0000`, `yyy 0.0000`, `zzz -0.0000`, `xxy 0.0000`, `xxz 0.0000`, `xyy 0.0000`, `yyz 0.0000`, `xzz 0.0000`, `yzz 0.0000`, `xyz 0.0000`.

Hexadecapole moment (traceless, Buckingham) about the centre of nuclear charge, D·Å³:
 `xxxx 0.0248` `xxxy 0.0000` `xxxz 0.0000` `xxyy 0.0083` `xxyz 0.0000` `xxzz -0.0331` `xyyy 0.0000` `xyyz 0.0000` `xyzz 0.0000` `xzzz 0.0000` `yyyy 0.0248` `yyyz 0.0000` `yyzz -0.0331` `yzzz 0.0000` `zzzz 0.0662`.

Correlation: 0 frozen core orbitals; same-spin `-0.00000000` Eh, opposite-spin `-0.01738126` Eh; smallest orbital-energy denominator `1.6686` Eh.

**±3.111 kcal/mol** — weakest basis `heur`.

## Plan

`MP2/6-31G` — pinned.

## Uncertainty

| term | ± kcal/mol | basis | |
|---|---:|---|---|
| Numeric | `0.0000` | bnd |  |
| Method | `12.2761` | heur | **dominant** |

Combined by `Linear`.


Estimator `native-empirical-interval/1`; model `5f34a578dff06239f02ea24cc22385eb1f3e988be945438fbe39d2766d08b4c4`; request `a19d103e3671ffae3827321041a66bad5a0e859610e11806f41cd3c70e360d70`; declared class `fci-single-reference-benchmark`; residual units `dimensionless`; Hartree scale `Some(0.017381257935438946)`. These identities do not certify job applicability.

Calibration applicability: `Unverified` for `MP2/any`; 11 samples of the miss as a multiple of MP2's own correlation energy against full CI in the same basis. Nominal benchmark coverage `90%` is not certified coverage for this job. geometry transfer and single-reference dominance have not been validated; SCF convergence alone does not establish either; bonded-distance screen (mst-covalent-ratio/1, cordero-2008 radii): all 1 spanning-tree edge ratios of this geometry, 1.193548 to 1.193548, lie in the measured range 1.006289 to 1.403167 of the full CI population's 5 molecules (at most 3 atoms each). Only that necessary condition on bonded distances was checked: it does not validate the geometry, its angles or rings, its electronic character or single-reference dominance, and the status is not raised

## Diagnostics

converged `true` in `5` iterations, residual `4.77e-9`.

HOMO `-0.595817` Eh · LUMO `0.238473` Eh · gap `0.834290` Eh

## Warnings

| code | stage | detail |
|---|---|---|
| `CALIBRATION_UNVERIFIED` | `calibration` | Benchmark statistics are unverified for this request. Nominal benchmark coverage is not certified job coverage; transferred widths are heuristics. See each term's calibration record for measured scope and reasons. |

## Data

```json qemicore-result
{
  "schema": "result/0.1",
  "status": "ok",
  "run": {
    "id": "88f57e87",
    "version": "0.1.0",
    "numerical_convention": "native-occupied-frame/1",
    "engine": "native-md",
    "wall_seconds": 0.06610175,
    "determinism": "strong/fp64",
    "memory_limit_bytes": 4294967296
  },
  "formula": "H2",
  "plan": {
    "level": "MP2/6-31G",
    "rationale": "pinned"
  },
  "energy": {
    "total": -1.1441365713923062,
    "scf": -1.1267553134568673,
    "nuclear": 0.7151043390581081,
    "correlation": -0.017381257935438946
  },
  "unc": {
    "terms": [
      {
        "kind": "numeric",
        "minus": 1e-8,
        "plus": 1e-8,
        "basis": "bound",
        "coverage": null,
        "source": "SCF convergence residue"
      },
      {
        "kind": "method",
        "minus": 0.01956325429195371,
        "plus": 0.004957261738242197,
        "basis": "heuristic",
        "coverage": null,
        "source": "native empirical interval over 11 MP2-against-full-CI residuals, each the miss as a multiple of MP2's own correlation energy, times this job's; single-reference systems within twelve qubits, so a job whose reference is not dominant is outside this distribution (see the calibration's note, which names the multireference case and what it misses by)",
        "calibration": {
          "estimator": {
            "implementation": "native-empirical-interval/1",
            "model_hash": "5f34a578dff06239f02ea24cc22385eb1f3e988be945438fbe39d2766d08b4c4",
            "request_hash": "a19d103e3671ffae3827321041a66bad5a0e859610e11806f41cd3c70e360d70",
            "system_class": "fci-single-reference-benchmark",
            "residual_units": "dimensionless",
            "requested_coverage": 0.9,
            "scale_hartree": 0.017381257935438946
          },
          "dataset": "data/benchmarks/fci-mp2-calibration.json",
          "model": "MP2/any",
          "reference": "full CI in the same basis",
          "quantity": "the miss as a multiple of MP2's own correlation energy",
          "sample_count": 11,
          "nominal_coverage": 0.9,
          "status": "unverified",
          "reasons": [
            "geometry transfer and single-reference dominance have not been validated; SCF convergence alone does not establish either",
            "bonded-distance screen (mst-covalent-ratio/1, cordero-2008 radii): all 1 spanning-tree edge ratios of this geometry, 1.193548 to 1.193548, lie in the measured range 1.006289 to 1.403167 of the full CI population's 5 molecules (at most 3 atoms each). Only that necessary condition on bonded distances was checked: it does not validate the geometry, its angles or rings, its electronic character or single-reference dominance, and the status is not raised"
          ]
        }
      }
    ],
    "combination": "linear"
  },
  "diag": {
    "converged": true,
    "iterations": 5,
    "residual": 4.7661102171529365e-9,
    "homo": -0.5958173116282117,
    "lumo": 0.2384727560287973,
    "stability": {
      "converged": true,
      "lowest_eigenvalue": 0.534713389809397,
      "lowest_class": "spin",
      "threshold": 1e-6,
      "follows": 0,
      "search": {
        "starts": 12,
        "supplied_starts": 0,
        "roots": 12,
        "roots_converged": 12,
        "products": 12,
        "restarts": 0,
        "exhaustive": true
      }
    }
  },
  "correlation": {
    "frozen_core": 0,
    "same_spin": -1.0477430150563719e-32,
    "opposite_spin": -0.017381257935438946,
    "smallest_denominator": 1.6685801353140182
  },
  "symmetry": {
    "point_group": "Dinfh",
    "tolerance": 1e-6
  },
  "props": {
    "mulliken": [
      -6.661338147750939e-16,
      -2.220446049250313e-16
    ],
    "lowdin": [
      -1.7763568394002505e-15,
      -8.881784197001252e-16
    ],
    "dipole": {
      "au": [
        0.0,
        0.0,
        -6.661338147750939e-16
      ],
      "debye": [
        0.0,
        0.0,
        -1.6931432742506302e-15
      ],
      "magnitude_debye": 1.6931432742506302e-15,
      "origin_bohr": [
        0.0,
        0.0,
        0.6991986661115349
      ]
    },
    "quadrupole": {
      "au": [
        [
          -0.15768661118221683,
          0.0,
          0.0
        ],
        [
          0.0,
          -0.15768661118221683,
          0.0
        ],
        [
          0.0,
          0.0,
          0.31537322236443477
        ]
      ],
      "debye_angstrom": [
        [
          -0.21209390217383686,
          0.0,
          0.0
        ],
        [
          0.0,
          -0.21209390217383686,
          0.0
        ],
        [
          0.0,
          0.0,
          0.4241878043476752
        ]
      ],
      "origin_bohr": [
        0.0,
        0.0,
        0.6991986661115349
      ]
    },
    "octupole": {
      "au": [
        [
          [
            0.0,
            0.0,
            9.325772345724454e-16
          ],
          [
            0.0,
            0.0,
            0.0
          ],
          [
            9.325772345724454e-16,
            0.0,
            0.0
          ]
        ],
        [
          [
            0.0,
            0.0,
            0.0
          ],
          [
            0.0,
            0.0,
            1.4876887468850237e-15
          ],
          [
            0.0,
            1.4876887468850237e-15,
            0.0
          ]
        ],
        [
          [
            9.325772345724454e-16,
            0.0,
            0.0
          ],
          [
            0.0,
            1.4876887468850237e-15,
            0.0
          ],
          [
            0.0,
            0.0,
            -2.4202659814574695e-15
          ]
        ]
      ],
      "debye_angstrom_squared": [
        [
          [
            0.0,
            0.0,
            6.637725754667631e-16
          ],
          [
            0.0,
            0.0,
            0.0
          ],
          [
            6.637725754667631e-16,
            0.0,
            0.0
          ]
        ],
        [
          [
            0.0,
            0.0,
            0.0
          ],
          [
            0.0,
            0.0,
            1.0588795805910087e-15
          ],
          [
            0.0,
            1.0588795805910087e-15,
            0.0
          ]
        ],
        [
          [
            6.637725754667631e-16,
            0.0,
            0.0
          ],
          [
            0.0,
            1.0588795805910087e-15,
            0.0
          ],
          [
            0.0,
            0.0,
            -1.722652156057772e-15
          ]
        ]
      ],
      "origin_bohr": [
        0.0,
        0.0,
        0.6991986661115349
      ]
    },
    "hexadecapole": {
      "au": [
        [
          [
            [
              0.06589228594431695,
              0.0,
              0.0
            ],
            [
              0.0,
              0.02196409531477128,
              0.0
            ],
            [
              0.0,
              0.0,
              -0.08785638125908823
            ]
          ],
          [
            [
              0.0,
              0.02196409531477128,
              0.0
            ],
            [
              0.02196409531477128,
              0.0,
              0.0
            ],
            [
              0.0,
              0.0,
              0.0
            ]
          ],
          [
            [
              0.0,
              0.0,
              -0.08785638125908823
            ],
            [
              0.0,
              0.0,
              0.0
            ],
            [
              -0.08785638125908823,
              0.0,
              0.0
            ]
          ]
        ],
        [
          [
            [
              0.0,
              0.02196409531477128,
              0.0
            ],
            [
              0.02196409531477128,
              0.0,
              0.0
            ],
            [
              0.0,
              0.0,
              0.0
            ]
          ],
          [
            [
              0.02196409531477128,
              0.0,
              0.0
            ],
            [
              0.0,
              0.06589228594431695,
              0.0
            ],
            [
              0.0,
              0.0,
              -0.08785638125908646
            ]
          ],
          [
            [
              0.0,
              0.0,
              0.0
            ],
            [
              0.0,
              0.0,
              -0.08785638125908646
            ],
            [
              0.0,
              -0.08785638125908646,
              0.0
            ]
          ]
        ],
        [
          [
            [
              0.0,
              0.0,
              -0.08785638125908823
            ],
            [
              0.0,
              0.0,
              0.0
            ],
            [
              -0.08785638125908823,
              0.0,
              0.0
            ]
          ],
          [
            [
              0.0,
              0.0,
              0.0
            ],
            [
              0.0,
              0.0,
              -0.08785638125908646
            ],
            [
              0.0,
              -0.08785638125908646,
              0.0
            ]
          ],
          [
            [
              -0.08785638125908823,
              0.0,
              0.0
            ],
            [
              0.0,
              -0.08785638125908646,
              0.0
            ],
            [
              0.0,
              0.0,
              0.17571276251816847
            ]
          ]
        ]
      ],
      "debye_angstrom_cubed": [
        [
          [
            [
              0.02481819559046518,
              0.0,
              0.0
            ],
            [
              0.0,
              0.008272731863488004,
              0.0
            ],
            [
              0.0,
              0.0,
              -0.03309092745395319
            ]
          ],
          [
            [
              0.0,
              0.008272731863488004,
              0.0
            ],
            [
              0.008272731863488004,
              0.0,
              0.0
            ],
            [
              0.0,
              0.0,
              0.0
            ]
          ],
          [
            [
              0.0,
              0.0,
              -0.03309092745395319
            ],
            [
              0.0,
              0.0,
              0.0
            ],
            [
              -0.03309092745395319,
              0.0,
              0.0
            ]
          ]
        ],
        [
          [
            [
              0.0,
              0.008272731863488004,
              0.0
            ],
            [
              0.008272731863488004,
              0.0,
              0.0
            ],
            [
              0.0,
              0.0,
              0.0
            ]
          ],
          [
            [
              0.008272731863488004,
              0.0,
              0.0
            ],
            [
              0.0,
              0.02481819559046518,
              0.0
            ],
            [
              0.0,
              0.0,
              -0.033090927453952514
            ]
          ],
          [
            [
              0.0,
              0.0,
              0.0
            ],
            [
              0.0,
              0.0,
              -0.033090927453952514
            ],
            [
              0.0,
              -0.033090927453952514,
              0.0
            ]
          ]
        ],
        [
          [
            [
              0.0,
              0.0,
              -0.03309092745395319
            ],
            [
              0.0,
              0.0,
              0.0
            ],
            [
              -0.03309092745395319,
              0.0,
              0.0
            ]
          ],
          [
            [
              0.0,
              0.0,
              0.0
            ],
            [
              0.0,
              0.0,
              -0.033090927453952514
            ],
            [
              0.0,
              -0.033090927453952514,
              0.0
            ]
          ],
          [
            [
              -0.03309092745395319,
              0.0,
              0.0
            ],
            [
              0.0,
              -0.033090927453952514,
              0.0
            ],
            [
              0.0,
              0.0,
              0.06618185490790336
            ]
          ]
        ]
      ],
      "origin_bohr": [
        0.0,
        0.0,
        0.6991986661115349
      ]
    }
  },
  "warnings": [
    {
      "code": "CALIBRATION_UNVERIFIED",
      "severity": "warning",
      "stage": "calibration",
      "message": "Benchmark statistics are unverified for this request. Nominal benchmark coverage is not certified job coverage; transferred widths are heuristics. See each term's calibration record for measured scope and reasons."
    }
  ]
}
```

+++
qemicore = "0.1.0"
run      = "40142f09"
schema   = "result/0.1"
status   = "warn"
formula  = "H2O"
e_total  = -74.9630631541
unc      = 0.0000000100
unit     = "Eh"
+++

# H2O — RHF/STO-3G

run `40142f09` · engine `native-md` · det `strong/fp64`

## Result

| quantity | value | unit | ± |
|---|---:|---|---:|
| **E** | `-74.9630631541` | Eh | `1.00e-8` |
| E(scf) | `-74.9630631541` | Eh | |
| E(nuc) | `9.1882584175` | Eh | |

Dipole moment `1.7255` D (`0.0000`, `0.0000`, `1.7255` D), about the centre of nuclear charge.

Quadrupole moment (traceless, Buckingham) about the centre of nuclear charge, D·Å: `xx -1.2186`, `yy 1.3833`, `zz -0.1647`, `xy 0.0000`, `xz 0.0000`, `yz 0.0000`.

Octupole moment (traceless, Buckingham) about the centre of nuclear charge, D·Å²: `xxx 0.0000`, `yyy 0.0000`, `zzz -0.6286`, `xxy -0.0000`, `xxz -0.3698`, `xyy 0.0000`, `yyz 0.9983`, `xzz 0.0000`, `yzz 0.0000`, `xyz 0.0000`.

Hexadecapole moment (traceless, Buckingham) about the centre of nuclear charge, D·Å³:
 `xxxx 0.7194` `xxxy 0.0000` `xxxz 0.0000` `xxyy -0.5785` `xxyz -0.0000` `xxzz -0.1409` `xyyy 0.0000` `xyyz 0.0000` `xyzz 0.0000` `xzzz 0.0000` `yyyy -0.2036` `yyyz 0.0000` `yyzz 0.7821` `yzzz -0.0000` `zzzz -0.6412`.


### Native bond indices

Method `native-mayer-lowdin-wiberg/1`; density `scf-reference-spin-summed`.

Dimensionless, basis-dependent population indices, not observables or bond classifications. Mayer includes the spin-difference density term; Lowdin-Wiberg uses total density only (not NBO/NAO). All unordered zero-based atom pairs are retained, including zeros and negative Mayer indices. MP2 jobs use the SCF reference density, not a correlated density. No physical error certificate, overlap-root derivative, ECP core reconstruction or relativistic picture change is supplied.

Electron count `10.000000000`; overlap-root residual `4.218847e-15` (not an index-error bound).

| atoms (zero-based) | Mayer | Mayer spin term | Lowdin-Wiberg |
|---|---:|---:|---:|
| `0, 1` | `0.954200618` | `0.000000000` | `0.983360052` |
| `0, 2` | `0.954200618` | `0.000000000` | `0.983360052` |
| `1, 2` | `0.012400024` | `0.000000000` | `0.000654275` |

Electrostatic-potential charges (chelpg), fitted at 4344 points: `-0.6199`, `+0.3100`, `+0.3100`. Residual `1.17e-3` Eh, `5.90%` of the potential; conditioning `1.2e5`.

Localized orbitals (boys), 14 sweeps, functional `3.0431` from `0.3768`:

| # | centroid (bohr) | spread (bohr²) | atoms (population ≥ 0.1) |
|---:|---|---:|---|
| 1 | (-0.000, -0.000, 0.001) | 0.055 | 0: 1.00 |
| 2 | (-0.000, 0.855, 0.675) | 1.777 | 0: 0.57, 1: 0.44 |
| 3 | (-0.000, -0.855, 0.675) | 1.777 | 0: 0.57, 2: 0.44 |
| 4 | (-0.499, 0.000, -0.291) | 1.183 | 0: 1.02 |
| 5 | (0.499, -0.000, -0.291) | 1.183 | 0: 1.02 |

**±0.000 kcal/mol** — weakest basis `bnd`.

## Plan

`RHF/STO-3G` — pinned.

## Uncertainty

| term | ± kcal/mol | basis | |
|---|---:|---|---|
| Numeric | `0.0000` | bnd | **dominant** |

Combined by `Linear`.

## Diagnostics

converged `true` in `8` iterations, residual `1.10e-9`.

HOMO `-0.391274` Eh · LUMO `0.605136` Eh · gap `0.996410` Eh

## Frequencies

`0` imaginary non-rigid modes.

Mode signs alone do not establish stationarity, a minimum or a transition state. Interpret harmonic modes only at a stationary geometry with resolved nonzero curvatures; empty or zero-mode spectra do not certify minimum character. Inspect the primary gradient and warnings.

Hessian asymmetry, translation residuals and rigid-mode magnitudes are consistency diagnostics, not total numerical-error bounds or physical-accuracy certificates. Symmetric truncation or electronic errors can evade these checks.

Zero-point energy `0.025790` Eh, over the real modes.

| mode | cm-1 |
|---:|---:|
| 1 | `2044.7` |
| 2 | `4487.1` |
| 3 | `4788.7` |

| check | value | should be |
|---|---:|---:|
| largest rigid-body mode | `901.00` cm-1 | `0` |
| Hessian asymmetry | `9.02e-6` Eh/a0^2 | `0` |
| translational residual | `1.46e-6` Eh/a0^2 | `0` |
| displacement | `5.0e-3` a0 | |

Normal-mode vectors are in `freq.normal_modes` in the embedded JSON, in the same order as the frequencies. Cartesian patterns have unit sum of squares and follow the supplied atom order and frame; multiply by an amplitude in bohr to displace the included reference geometry. These are directions, not thermal amplitudes. Degenerate modes should be compared as a subspace.

| mode | effective mass / u |
|---:|---:|
| `1` | `1.081425` |
| `2` | `1.046336` |
| `3` | `1.081775` |

## Thermochemistry

Rigid rotor / harmonic oscillator at `298.15` K and `100000` Pa. nonlinear molecule, symmetry number `2`.

| quantity | Eh | kcal/mol |
|---|---:|---:|
| E(elec) | `-74.96306315` | |
| ZPE | `0.02578990` | `16.183` |
| U - E(elec) | `0.02862294` | `17.961` |
| H - E(elec) | `0.02956712` | `18.554` |
| G - E(elec) | `0.00814499` | `5.111` |
| **G total** | `-74.95491817` | |

| entropy | cal/(mol K) |
|---|---:|
| translational | `34.634` |
| rotational | `10.451` |
| vibrational | `0.001` |
| electronic | `0.000` |
| **total** | `45.087` |

## Warnings

| code | stage | detail |
|---|---|---|
| `FREQ_NOT_STATIONARY` | `frequencies` | the largest gradient component here is 6.101e-2 Ha/bohr, above                  the 4.5e-4 a converged optimization leaves. Harmonic frequencies are                  defined at a stationary point; away from one the rigid-body modes are                  not zero and the numbers are not vibrations. Optimize first                  (task.prop = "optimize") and run this at the structure it reports |

## Data

```json qemicore-result
{
  "schema": "result/0.1",
  "status": "warn",
  "run": {
    "id": "40142f09",
    "version": "0.1.0",
    "numerical_convention": "native-occupied-frame/1",
    "engine": "native-md",
    "wall_seconds": 1.031037541,
    "determinism": "strong/fp64",
    "memory_limit_bytes": 4294967296
  },
  "formula": "H2O",
  "plan": {
    "level": "RHF/STO-3G",
    "rationale": "pinned"
  },
  "energy": {
    "total": -74.96306315413774,
    "scf": -74.96306315413774,
    "nuclear": 9.188258417450937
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
      }
    ],
    "combination": "linear"
  },
  "diag": {
    "converged": true,
    "iterations": 8,
    "residual": 1.1037670532969913e-9,
    "homo": -0.39127424655979515,
    "lumo": 0.6051359600564445,
    "stability": {
      "converged": true,
      "lowest_eigenvalue": 0.7248789695701459,
      "lowest_class": "spin",
      "threshold": 1e-6,
      "follows": 0,
      "search": {
        "starts": 40,
        "supplied_starts": 0,
        "roots": 16,
        "roots_converged": 16,
        "products": 40,
        "restarts": 0,
        "exhaustive": true
      }
    }
  },
  "symmetry": {
    "point_group": "C2v",
    "order": 4,
    "tolerance": 1e-6
  },
  "freq": {
    "wavenumbers": [
      2044.671415373942,
      4487.07097741214,
      4788.714705995248
    ],
    "normal_modes": {
      "symbols": [
        "O",
        "H",
        "H"
      ],
      "geometry_bohr": [
        [
          0.0,
          0.0,
          0.0
        ],
        [
          0.0,
          1.430522676341708,
          1.109269235155327
        ],
        [
          0.0,
          -1.430522676341708,
          1.109269235155327
        ]
      ],
      "masses_u": [
        15.99491462,
        1.007825032,
        1.007825032
      ],
      "modes": [
        {
          "displacements": [
            [
              0.0,
              -3.844921631612945e-14,
              -0.0700776195218653
            ],
            [
              0.0,
              -0.43394353022563603,
              0.5560913379979848
            ],
            [
              0.0,
              0.43394353022614823,
              0.5560913379975813
            ]
          ],
          "reduced_mass_u": 1.081424721977185
        },
        {
          "displacements": [
            [
              -0.0,
              -4.588803969387588e-13,
              -0.05069102487804232
            ],
            [
              -0.0,
              0.5804384547702236,
              0.4022516752343746
            ],
            [
              -0.0,
              -0.5804384547629405,
              0.40225167522872773
            ]
          ],
          "reduced_mass_u": 1.0463355577112865
        },
        {
          "displacements": [
            [
              0.0,
              -0.07024396645915915,
              3.751920211098133e-13
            ],
            [
              0.0,
              0.557411361299122,
              0.432233116357348
            ],
            [
              0.0,
              0.557411361306555,
              -0.43223311636330275
            ]
          ],
          "reduced_mass_u": 1.0817745516124582
        }
      ]
    },
    "imaginary": 0,
    "zero_point_energy": 0.02578989887912728,
    "step": 0.005,
    "asymmetry": 9.020262135839285e-6,
    "translational_residual": 1.4599531694692303e-6,
    "rigid": [
      0.00006001993397940052,
      0.0003749496856336904,
      -0.0004774044331984358,
      -751.4887133650788,
      -900.9961065051535,
      -657.5207299161378
    ]
  },
  "thermo": {
    "temperature": 298.15,
    "pressure": 100000.0,
    "shape": "nonlinear",
    "symmetry_number": 2,
    "entropy_model": "harmonic",
    "zero_point_energy": 0.02578989887912728,
    "thermal_energy": 0.028622936669936545,
    "enthalpy": 0.029567121537444997,
    "gibbs": 0.008144986770281165,
    "entropy": 0.00007185019207500866,
    "entropy_translational": 0.000055193478422587284,
    "entropy_rotational": 0.00001665492878937237,
    "entropy_vibrational": 1.7848630489933643e-9,
    "entropy_electronic": 0.0
  },
  "props": {
    "bond_orders": {
      "status": "computed",
      "method": "native-mayer-lowdin-wiberg/1",
      "density": "scf-reference-spin-summed",
      "unit": "dimensionless",
      "atoms": 3,
      "functions": 7,
      "electrons": 10.000000000000002,
      "overlap_root_residual": 4.218847493575595e-15,
      "pairs": [
        {
          "atoms": [
            0,
            1
          ],
          "mayer": 0.954200617539776,
          "mayer_spin": 0.0,
          "wiberg_lowdin": 0.9833600519747604
        },
        {
          "atoms": [
            0,
            2
          ],
          "mayer": 0.9542006175397775,
          "mayer_spin": 0.0,
          "wiberg_lowdin": 0.9833600519747621
        },
        {
          "atoms": [
            1,
            2
          ],
          "mayer": 0.01240002407807751,
          "mayer_spin": 0.0,
          "wiberg_lowdin": 0.0006542753682539605
        }
      ],
      "model": "Dimensionless, basis-dependent population indices, not observables or bond classifications. Mayer includes the spin-difference density term; Lowdin-Wiberg uses total density only (not NBO/NAO). All unordered zero-based atom pairs are retained, including zeros and negative Mayer indices. MP2 jobs use the SCF reference density, not a correlated density. No physical error certificate, overlap-root derivative, ECP core reconstruction or relativistic picture change is supplied."
    },
    "mulliken": [
      -0.36550982685639255,
      0.18275491342819594,
      0.1827549134281926
    ],
    "lowdin": [
      -0.2528689198537055,
      0.126434459926841,
      0.12643445992683755
    ],
    "dipole": {
      "au": [
        0.0,
        4.773959005888173e-15,
        0.6788694218260778
      ],
      "debye": [
        0.0,
        1.213419346546285e-14,
        1.7255139585539823
      ],
      "magnitude_debye": 1.7255139585539823,
      "origin_bohr": [
        0.0,
        0.0,
        0.22185384703106542
      ]
    },
    "quadrupole": {
      "au": [
        [
          -0.9060186613725358,
          0.0,
          0.0
        ],
        [
          0.0,
          1.0284419662046904,
          5.905323659682468e-15
        ],
        [
          0.0,
          5.905323659682468e-15,
          -0.12242330483215547
        ]
      ],
      "debye_angstrom": [
        [
          -1.2186261845069588,
          0.0,
          0.0
        ],
        [
          0.0,
          1.3832897297769142,
          7.94286293041211e-15
        ],
        [
          0.0,
          7.94286293041211e-15,
          -0.16466354526995652
        ]
      ],
      "origin_bohr": [
        0.0,
        0.0,
        0.22185384703106542
      ]
    },
    "octupole": {
      "au": [
        [
          [
            0.0,
            -8.112931234218242e-15,
            -0.5195286152632614
          ],
          [
            -8.112931234218242e-15,
            0.0,
            0.0
          ],
          [
            -0.5195286152632614,
            0.0,
            0.0
          ]
        ],
        [
          [
            -8.112931234218242e-15,
            0.0,
            0.0
          ],
          [
            0.0,
            4.804560693755634e-15,
            1.4026410000182647
          ],
          [
            0.0,
            1.4026410000182647,
            3.308370540462601e-15
          ]
        ],
        [
          [
            -0.5195286152632614,
            0.0,
            0.0
          ],
          [
            0.0,
            1.4026410000182647,
            3.308370540462601e-15
          ],
          [
            0.0,
            3.308370540462601e-15,
            -0.8831123847550032
          ]
        ]
      ],
      "debye_angstrom_squared": [
        [
          [
            0.0,
            -5.774472140520018e-15,
            -0.36978046878881565
          ],
          [
            -5.774472140520018e-15,
            0.0,
            0.0
          ],
          [
            -0.36978046878881565,
            0.0,
            0.0
          ]
        ],
        [
          [
            -5.774472140520018e-15,
            0.0,
            0.0
          ],
          [
            0.0,
            3.4197013474628345e-15,
            0.9983458683336262
          ],
          [
            0.0,
            0.9983458683336262,
            2.354770793057179e-15
          ]
        ],
        [
          [
            -0.36978046878881565,
            0.0,
            0.0
          ],
          [
            0.0,
            0.9983458683336262,
            2.354770793057179e-15
          ],
          [
            0.0,
            2.354770793057179e-15,
            -0.6285653995448104
          ]
        ]
      ],
      "origin_bohr": [
        0.0,
        0.0,
        0.22185384703106542
      ]
    },
    "hexadecapole": {
      "au": [
        [
          [
            [
              1.9099785421438256,
              0.0,
              0.0
            ],
            [
              0.0,
              -1.5359094780191498,
              -7.91033905045424e-15
            ],
            [
              0.0,
              -7.91033905045424e-15,
              -0.3740690641246758
            ]
          ],
          [
            [
              0.0,
              -1.5359094780191498,
              -7.91033905045424e-15
            ],
            [
              -1.5359094780191498,
              0.0,
              0.0
            ],
            [
              -7.91033905045424e-15,
              0.0,
              0.0
            ]
          ],
          [
            [
              0.0,
              -7.91033905045424e-15,
              -0.3740690641246758
            ],
            [
              -7.91033905045424e-15,
              0.0,
              0.0
            ],
            [
              -0.3740690641246758,
              0.0,
              0.0
            ]
          ]
        ],
        [
          [
            [
              0.0,
              -1.5359094780191498,
              -7.91033905045424e-15
            ],
            [
              -1.5359094780191498,
              0.0,
              0.0
            ],
            [
              -7.91033905045424e-15,
              0.0,
              0.0
            ]
          ],
          [
            [
              -1.5359094780191498,
              0.0,
              0.0
            ],
            [
              0.0,
              -0.5405775276127542,
              1.7555401576885288e-14
            ],
            [
              0.0,
              1.7555401576885288e-14,
              2.076487005631904
            ]
          ],
          [
            [
              -7.91033905045424e-15,
              0.0,
              0.0
            ],
            [
              0.0,
              1.7555401576885288e-14,
              2.076487005631904
            ],
            [
              0.0,
              2.076487005631904,
              -9.645062526431047e-15
            ]
          ]
        ],
        [
          [
            [
              0.0,
              -7.91033905045424e-15,
              -0.3740690641246758
            ],
            [
              -7.91033905045424e-15,
              0.0,
              0.0
            ],
            [
              -0.3740690641246758,
              0.0,
              0.0
            ]
          ],
          [
            [
              -7.91033905045424e-15,
              0.0,
              0.0
            ],
            [
              0.0,
              1.7555401576885288e-14,
              2.076487005631904
            ],
            [
              0.0,
              2.076487005631904,
              -9.645062526431047e-15
            ]
          ],
          [
            [
              -0.3740690641246758,
              0.0,
              0.0
            ],
            [
              0.0,
              2.076487005631904,
              -9.645062526431047e-15
            ],
            [
              0.0,
              -9.645062526431047e-15,
              -1.7024179415072282
            ]
          ]
        ]
      ],
      "debye_angstrom_cubed": [
        [
          [
            [
              0.7193895363195444,
              0.0,
              0.0
            ],
            [
              0.0,
              -0.578497183523744,
              -2.9794131274633687e-15
            ],
            [
              0.0,
              -2.9794131274633687e-15,
              -0.14089235279580042
            ]
          ],
          [
            [
              0.0,
              -0.578497183523744,
              -2.9794131274633687e-15
            ],
            [
              -0.578497183523744,
              0.0,
              0.0
            ],
            [
              -2.9794131274633687e-15,
              0.0,
              0.0
            ]
          ],
          [
            [
              0.0,
              -2.9794131274633687e-15,
              -0.14089235279580042
            ],
            [
              -2.9794131274633687e-15,
              0.0,
              0.0
            ],
            [
              -0.14089235279580042,
              0.0,
              0.0
            ]
          ]
        ],
        [
          [
            [
              0.0,
              -0.578497183523744,
              -2.9794131274633687e-15
            ],
            [
              -0.578497183523744,
              0.0,
              0.0
            ],
            [
              -2.9794131274633687e-15,
              0.0,
              0.0
            ]
          ],
          [
            [
              -0.578497183523744,
              0.0,
              0.0
            ],
            [
              0.0,
              -0.20360742717957772,
              6.61220632673888e-15
            ],
            [
              0.0,
              6.61220632673888e-15,
              0.7821046107033217
            ]
          ],
          [
            [
              -2.9794131274633687e-15,
              0.0,
              0.0
            ],
            [
              0.0,
              6.61220632673888e-15,
              0.7821046107033217
            ],
            [
              0.0,
              0.7821046107033217,
              -3.632793199275511e-15
            ]
          ]
        ],
        [
          [
            [
              0.0,
              -2.9794131274633687e-15,
              -0.14089235279580042
            ],
            [
              -2.9794131274633687e-15,
              0.0,
              0.0
            ],
            [
              -0.14089235279580042,
              0.0,
              0.0
            ]
          ],
          [
            [
              -2.9794131274633687e-15,
              0.0,
              0.0
            ],
            [
              0.0,
              6.61220632673888e-15,
              0.7821046107033217
            ],
            [
              0.0,
              0.7821046107033217,
              -3.632793199275511e-15
            ]
          ],
          [
            [
              -0.14089235279580042,
              0.0,
              0.0
            ],
            [
              0.0,
              0.7821046107033217,
              -3.632793199275511e-15
            ],
            [
              0.0,
              -3.632793199275511e-15,
              -0.6412122579075213
            ]
          ]
        ]
      ],
      "origin_bohr": [
        0.0,
        0.0,
        0.22185384703106542
      ]
    },
    "esp": {
      "scheme": "chelpg",
      "charges": [
        -0.6199226888909657,
        0.30996134444548856,
        0.30996134444547735
      ],
      "points": 4344,
      "rms": 0.0011655053781584302,
      "relative_rms": 0.059008106639647534,
      "conditioning": 119504.39588744896,
      "dipole_au": [
        0.0,
        1.6042722705833512e-14,
        0.6876611669615156
      ]
    },
    "localized": {
      "scheme": "boys",
      "functional_before": 0.37683871806006564,
      "functional_after": 3.0431103259769414,
      "sweeps": 14,
      "orbitals": [
        {
          "centroid_bohr": [
            -1.8752752671648374e-11,
            -3.100447246758963e-12,
            0.0007432438508118139
          ],
          "spread_bohr2": 0.055463253046846704,
          "populations": [
            1.0001923788522928,
            -0.00009618942416293814,
            -0.0000961894281286321
          ]
        },
        {
          "centroid_bohr": [
            -1.31807745686824e-10,
            0.8553623902083312,
            0.6752834022956727
          ],
          "spread_bohr2": 1.776689334676439,
          "populations": [
            0.5743982477528102,
            0.4368531560972721,
            -0.011251403850081738
          ]
        },
        {
          "centroid_bohr": [
            -5.718808461793589e-10,
            -0.8553623904259089,
            0.6752834015199565
          ],
          "spread_bohr2": 1.7766893361180374,
          "populations": [
            0.5743982476357221,
            -0.01125140378694939,
            0.4368531561512282
          ]
        },
        {
          "centroid_bohr": [
            -0.49937355616091333,
            2.4999015531268487e-10,
            -0.290737762348348
          ],
          "spread_bohr2": 1.1827891197336917,
          "populations": [
            1.0168830197827394,
            -0.008441509898812746,
            -0.00844150988392503
          ]
        },
        {
          "centroid_bohr": [
            0.4993735568833546,
            -2.931449527565633e-11,
            -0.29073776136004215
          ],
          "spread_bohr2": 1.182789118833814,
          "populations": [
            1.0168830198283505,
            -0.00844150991330133,
            -0.008441509915047182
          ]
        }
      ]
    }
  },
  "warnings": [
    {
      "code": "FREQ_NOT_STATIONARY",
      "severity": "warning",
      "stage": "frequencies",
      "message": "the largest gradient component here is 6.101e-2 Ha/bohr, above                  the 4.5e-4 a converged optimization leaves. Harmonic frequencies are                  defined at a stationary point; away from one the rigid-body modes are                  not zero and the numbers are not vibrations. Optimize first                  (task.prop = \"optimize\") and run this at the structure it reports"
    }
  ]
}
```

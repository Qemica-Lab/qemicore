# Workflow graph `76d2bf06`

Status **ok**: `8` step(s), `0` served from the store, `8` computed; engine `0.1.0`.

## Steps

| step | property | status | run id | from store | reads |
|---|---|---|---|---|---|
| `HCN.opt` | optimize | ok | `6a320a05` | no | — |
| `HCN.freq` | frequencies | ok | `a40a4b37` | no | HCN.opt |
| `HNC.opt` | optimize | ok | `3a101717` | no | — |
| `HNC.freq` | frequencies | ok | `904cbe50` | no | HNC.opt |
| `TS.opt` | saddle | ok | `c1c14b81` | no | — |
| `TS.freq` | frequencies | ok | `e595bc7b` | no | TS.opt |
| `isomerisation.equilibrium` | equilibrium | ok | `70a15cee` | no | HCN.freq, HNC.freq |
| `isomerisation.rate` | rate | ok | `dfc7cc6e` | no | HCN.freq, HNC.freq, TS.freq |

## Reaction network

Every error term keeps one identity across the network. A species that appears in several reactions carries the same sources in each — it is one calculation with one run id — so its error cancels wherever it stands on both sides. Between different species a term is one source only for the kinds the request lists in error_sharing (none), and only where the two species' energies come from steps whose resolved method and engine blocks are identical; listing a kind is the request's statement that such a level's error is common to them. Every other term is its species' own. Distinct sources are combined by the linear rule.


| species | level | E / Ha | H / Ha | G / Ha |
|---|---|---|---|---|
| HCN | RHF/STO-3G | `-91.67520899` | `-91.65276501` | `-91.67551086` |
| HNC | RHF/STO-3G | `-91.64443723` | `-91.62252537` | `-91.64543672` |
| TS (saddle) | RHF/STO-3G | `-91.56485103` | `-91.54927998` | `-91.57413858` |

Energies in kcal/mol, each with its interval.

| reaction | ΔE | ΔH° | ΔG° | K | k(T) |
|---|---|---|---|---|---|
| isomerisation: HCN -> HNC | `19.310` (−`0.000` / +`0.000`) | `18.976` (−`0.000` / +`0.000`) | `18.872` (−`0.000` / +`0.000`) | `1.4685e-14` (−`3.11e-19` / +`3.11e-19`) dimensionless | `1.4632e-34` (−`3.10e-39` / +`3.10e-39`) s^-1 |

Mechanism `path`: the rate-limiting step is `isomerisation` (saddle TS above HCN), a span of `63.612` (−`0.000` / +`0.000`) kcal/mol; the error budget separates it from the next. The rate-limiting saddle is the one lying highest in free energy above the most stable state that precedes it in the sequence (the energetic span of one pass through a linear mechanism; Kozuch and Shaik, Acc. Chem. Res. 44, 101 (2011)), each species at the standard state of its own record


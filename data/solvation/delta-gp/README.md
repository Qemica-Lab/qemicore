# SMD residual model on FreeSolv (RHF/6-31G*, water)

A Gaussian-process correction of SMD hydration free energies against
experiment, with split-conformal intervals calibrated on held-out
functional-group families (`qemicore_uq::learned::residual`, features from
`qemicore_solv::residual_features`). Qemicore's own measurement; the
experimental references are FreeSolv's (`../freesolv/`, CC BY 4.0).

| File | Content |
|---|---|
| `smd-hf-631gs-water-features.jsonl` | One line per FreeSolv molecule computed: id, name, first checkmol group, experimental ΔG and uncertainty (kcal/mol), heavy-atom count, the 25 features and the SMD ΔG_S (Hartree), or the error if the calculation failed, and the wall time. |
| `smd-hf-631gs-water-model.json` | The trained model (fold 0 of five group folds): stamp, settings, kernel trials, standardisation, ranges, the training and calibration records it is rebuilt from, the calibrated interval and envelope, the base model's interval, and the test-fold metrics. |
| `smd-hf-631gs-water-report.json` | Every metric of the training run below (all folds, both conformity scores, the bromine hold-out) and the text report. |

## Validity: this level and these settings only

The trained parameters are a property of SMD at **exactly** this stamp:

- quantity: hydration free energy, 1 M ideal gas to 1 M aqueous solution;
- model: `smd(electrostatics=iefpcm,frequency=4,areas.slices=2000,solvent=water(epsilon=78.36),ief=Options { solver: Automatic(KrylovSettings { tolerance: 1e-10, max_iterations: 2000, restart: 60 }), diagonal: RowSum })`
  (SMD, IEF-PCM, cavity frequency 4, CDS area slices default, water at
  ε = 78.36, IEF-PCM options: dense below 2048 elements, Krylov above,
  row-sum diagonal);
- level: RHF/6-31G* (Cartesian d, the basis library's `6-31G*`);
- engine: `qemicore 0.1.0`;
- features: `qemicore.solv.residual-features/1`, 25 names in order.

`Model::from_json` and `Model::apply` refuse any other stamp with
`Unsupported`. A workflow must build the stamp from the job's actual
settings and must not apply the model to another functional, basis,
solvent, solver option, cavity frequency, engine version or feature list —
not even with a warning. Ions are outside the training population (all
records neutral); a charged solute fails the `net_charge` range check and
gets the uncorrected SMD value with an out-of-domain interval.

## How it was made

Driver: `crates/qemicore-uq/examples/freesolv_delta_gp.rs`, release build,
on 2026-11-09/10 (this laptop, four Rayon threads, three other agents
building alongside):

```text
cargo run --release --offline -p qemicore-uq \
    --example freesolv_delta_gp -- compute data/solvation/freesolv \
    data/solvation/delta-gp/smd-hf-631gs-water-features.jsonl --max-heavy 10
cargo run --release --offline -p qemicore-uq \
    --example freesolv_delta_gp -- train \
    data/solvation/delta-gp/smd-hf-631gs-water-features.jsonl \
    data/solvation/delta-gp/smd-hf-631gs-water-model.json \
    data/solvation/delta-gp/smd-hf-631gs-water-report.json 2026-11-10
```

(Run with `--features solv-gp` while that temporary gate existed.)

- **Subset**: every FreeSolv compound of SMD's elements with at most 10
  heavy atoms: 477 molecules (H 469, C 474, N 116, O 232, F 22, P 1, S 22,
  Cl 69, Br 24 contain the element), 46 groups. None failed. 41 molecules
  exceeded 2048 IEF-PCM surface elements and took the Krylov path; their
  average was ~50 s against ~6 s for the rest; total wall time 1.71 h.
- **Per molecule**: gas-phase RHF/6-31G* and RHF/6-31G* in SMD water at the
  FreeSolv geometry (no optimisation), default SCF settings, then the 25
  features of `qemicore_solv::residual_features` (one extra reaction-field
  evaluation on the gas density and one conductor solve on the solvated
  density).
- **Groups**: the first checkmol group of FreeSolv's `groups.txt` (e.g.
  `aromatic`, `carboxylic acid ester`, `alkyl chloride`; `no functional
  group` when none), so whole functional-group families are held out.
- **Folds**: five group folds (`residual::folds`, seed 0); partition *i*
  tests fold *i*, calibrates on fold *i+1* and trains on the other three
  (≈ 290 / 95 / 95 molecules).
- **Model**: all 25 features standardised; Matérn-5/2 and squared
  exponential each fitted by maximised profiled marginal likelihood on the
  training groups, the larger kept (Matérn-5/2 in every fold, by 1–3 log
  units); interval at nominal 0.90, envelope keep 0.95, absolute score.
- **Vendored model** (fold 0): Matérn-5/2, ℓ = 9.50 (standardised units),
  η = 6.26e-3; 299 training and 85 calibration molecules; bias
  +0.02 kcal/mol, conformal half-width **1.21 kcal/mol**; envelope threshold
  0.070; base (uncorrected SMD) interval median −0.41, half-width
  2.34 kcal/mol. Content hash `8b5fa8565240dc7c011764270699c8f2adcd5744104f1139c4f6ef99f0c8a758`.

### Held-out-group results (kcal/mol, errors are value − experiment)

| Set | n (groups) | SMD MAE / RMSE / MSE | corrected MAE / RMSE / MSE | in domain | coverage (nominal 0.90) | groups fully covered | mean half-width |
|---|---|---|---|---|---|---|---|
| fold 0 test (the vendored model) | 93 (11) | 1.57 / 2.05 / −1.54 | **0.43 / 0.58 / −0.15** | 92 | 0.946 | 0.909 | 1.22 |
| five folds pooled, absolute score | 477 (46) | 1.28 / 1.89 / −0.98 | **0.70 / 1.01 / −0.19** | 440 | **0.939** (in domain 0.943) | 0.761 | 1.81 |
| five folds pooled, normalised score | 477 (46) | same | 0.70 / 1.01 / −0.20 | 440 | 0.885 (in domain 0.884) | 0.674 | 1.63 |
| physics features only (no element counts), pooled | 477 (46) | same | 1.06 / 1.61 / −0.20 | 454 | 0.920 | 0.652 | 3.02 |
| bromine held out (all 24 Br compounds as the test group) | 24 (1) | 0.88 / 0.98 / −0.86 | 0.88 / 0.98 / −0.86 (withheld) | 0 | 1.000 (base interval) | 1.000 | 2.46 |

Per-fold coverage with the absolute score: 0.946, 0.988, 0.952, 0.981,
0.818; with the normalised score: 0.839, 0.976, 0.962, 0.953, 0.670.
Per-fold corrected MAE: 0.43, 0.78, 0.59, 0.60, 1.17 (SMD: 1.57, 1.02,
1.04, 1.05, 1.78). All numbers are in `smd-hf-631gs-water-report.json`.

Reading them:

- The correction roughly halves the error on functional-group families the
  model never saw (MAE 1.28 → 0.70, RMSE 1.89 → 1.01), and removes most of
  SMD's systematic over-solvation at this level (MSE −0.98 → −0.19). For
  scale: ML-PCM reported MUE 0.40–0.53 on MNSol with a neural network and
  random-style splits; SMD (M05-2X/6-31G(d)) is quoted at 0.88 for aqueous
  solutes in the same literature (see the research notes). The FreeSolv
  experimental uncertainties are 0.2–0.6 kcal/mol, so the best fold is at
  the noise floor.
- Coverage is marginal over records. Pooled it meets the nominal 0.90 with
  the absolute score (0.939) and falls just short with the normalised one
  (0.885); one fold (fold 4) is under-covered by both (0.82 / 0.67), the
  group-shift failure the literature warns of. **Whole groups are covered
  less often** (0.76 of groups have every member covered), so the interval
  is not a per-family guarantee. The absolute score was made the default
  after this comparison; that choice used the test folds and is stated as
  such.
- Element counts matter: without them the corrected MAE is 1.06.
- Bromine held out: every Br compound is flagged (unseen element), the
  correction is withheld, and the base interval (half-width 2.46) covers all
  24. ML-PCM's MUE rose from 0.4 to 1.46 kcal/mol when Br was held out; here
  the model does not try.
- The model is valid for neutral solutes ≤ 10 heavy atoms of the elements
  above; phosphorus appears once in the whole set, silicon never, and the
  range checks flag molecules larger than the training range.

## Hashes (BLAKE3)

| File | BLAKE3 |
|---|---|
| `smd-hf-631gs-water-features.jsonl` | `2633435abb52bff39b367d9cab943d675b5b14f9354ce0725698abc209a0437b` |
| `smd-hf-631gs-water-model.json` | `4e805d7ac66c78a060caf84fa633383e923a42f7dcab734242282a680df00370` |
| `smd-hf-631gs-water-report.json` | `a8f30103ec7939670f253194e1b33d89eab4653e6fd42ffa569ff27040932691` |

The model file is also verified on every load: `Model::from_json` refits the
process from the stored records with the stored hyperparameters and refuses
the file unless the marginal likelihood, interval, envelope and base
interval come out bit for bit as stored.

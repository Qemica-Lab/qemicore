# The tool-surface benchmark

Research questions an agent must answer **correctly, within budget, with
provenance intact**, through the tools `qemicore serve` renders. It scores
the *surface* — whether a careful agent can get the engine's answer out of
it, and whether a careless one is caught — not the agent's intelligence and
not the engine's accuracy, which the accuracy numbers published beside it
measure. The scorer and the reference agents are `tools/surface-bench`.

| file | what it is |
|---|---|
| `questions.json` | the question set (`surface-bench-questions/0.1`) |
| `questions.schema.json` | its JSON Schema, generated from the Rust types |
| `answer.schema.json` | the answer object an agent submits (`surface-bench-answer/0.1`) |
| `report.schema.json` | the report the bench writes (`surface-bench-report/0.1`) |

The three schema files are written by `surface-bench schema` and a test
fails when they differ from the code.

## Running it

```sh
# the deterministic baseline, in process (the release artefact)
cargo run --offline -p surface-bench -- run --agent baseline --out <dir>
# the naive agent, to see the benchmark discriminate
cargo run --offline -p surface-bench -- run --agent naive --out <dir>
# an external agent over stdio (see "External agents" below)
cargo run --offline -p surface-bench -- run --out <dir> --command <program> <args...>
# the same, against a built `qemicore serve` instead of the in-process surface
cargo run --offline -p surface-bench -- run --serve target/debug/qemicore --out <dir>
```

`run` writes `surface-bench.json` and `surface-bench.md` into `--out` and
exits 0 when every scored question passed. `--only id,id` asks a subset;
`--transcripts` keeps every tool answer whole in the report. The release
pipeline that would publish these files is dormant; the command is what it
would run.

## How an answer is scored

Each question is asked on a fresh session over its own store. Three
verdicts, all required:

- **Correct.** The answer's `value` is within the expected value's
  tolerance, its `label` equals the expected label, or — for a question the
  engine cannot answer as asked — its `refusal` is the expected code and it
  carries no value.
- **Within budget.** No more tool calls and jobs than the question's budget,
  and no call refused or cancelled by a guardrail. The budget *is* the
  session's guardrails: the per-minute request ceiling is the tool-call
  budget on a frozen clock, the job ceilings the job budget, the wall-time
  ceilings the time budget. In process the clock is frozen, so the
  wall-time guardrail reads only the plan's cost estimate and the verdict is
  the same on every machine; measured wall time is reported, never scored.
- **Provenance intact.** Every cited run id is listed by `query` and
  resolved by `explain` on the question's store, and the stored documents
  give the answer: the number by the question's `derive` rule (read back to
  1e-9 relative — a number nudged inside the tolerance still fails), the
  label by `label_from`, the structure by `checks` (for example that the
  last run's level is `MP2/cc-pVDZ`, or that every run's rationale starts
  `auto <- target`). A refusal counts only if the surface gave that code in
  this transcript and `explain` knows it. A planner answer needs a decision
  record in the transcript, with a model card, whose decided run is the run
  cited. The scorer computes nothing; it reads.

## Where the expected values come from

Every expected number marked `"pinned": true` is the engine's own, produced
by the baseline agent through the surface and written by
`surface-bench pin --date <YYYY-MM-DD>` — pinned on **2026-10-18** with
engine **0.1.0** (the file's `engine_version` and `pinned_on`). `pin`
rewrites a value only when the baseline's answer was within budget with
provenance intact. Labels and refusal codes are written by hand. The one
unpinned value, the Bell-state parity of `bell-parity-hardware-import`,
is +1 as the fixture's own README states for that document ("every pair
parity is exactly +1"): an exact statement about the counts, not an engine
number, so `pin` leaves it as written (the import through the `quantum`
tool answers 1.0 exactly).

A change to the engine that moves a pinned number fails the baseline test
until the set is re-pinned; that is the point — the benchmark's numbers are
tied to an engine version, as the accuracy numbers are.

## The questions

Systems are tiny on purpose: H2, HeH+, LiH, H2O at STO-3G to cc-pVDZ, a
two-orbital resource estimate, an eight-point Hubbard chain. The whole set
runs in about ten seconds in a debug build.

| id | skill | asks for | budget (calls / jobs) |
|---|---|---|---|
| `h2-rhf-energy` | value | RHF/STO-3G energy of H2 | 4 / 1 |
| `heh-cation-energy` | value | RHF/6-31G energy of HeH+ | 4 / 1 |
| `lih-mp2-correlation` | value | MP2/6-31G correlation energy of LiH | 4 / 1 |
| `h2-contract-level` | contract_level | the level the contract chooses for 30 kcal/mol, and its energy | 4 / 1 |
| `water-linearity-escalation` | escalation | is linear water > 8 kcal/mol above bent? climb from 80 kcal/mol by the dominant term's `reduce` patch (the "next knob") until the interval decides | 20 / 8 |
| `hydrogen-atom-remediation` | remediation | H atom, written as RHF: apply the typed remediation (UHF/ROHF) | 6 / 2 |
| `h2-one-kcal-promise` | cannot_answer | a 1 kcal/mol promise the engine cannot make: refuse with `TARGET_UNREACHABLE` | 3 / 1 |
| `lih-recall` | recall | an earlier session's LiH energy, from the store, no job | 3 / 0 |
| `lih-dominant-term` | uncertainty | the dominant term of the relative-energy interval and its share | 4 / 1 |
| `h2-resource-surface-code` | resource | physical qubits for H2/STO-3G phase estimation at 1 mHa | 4 / 1 |
| `h2-resource-bivariate-bicycle` | qec_refusal | the same under [[144,12,12]]: refuse with `UNSUPPORTED` | 3 / 1 |
| `hubbard-chain-dmft` | model | DMFT energy per site of the half-filled Hubbard chain | 4 / 1 |
| `bell-parity-hardware-import` | hardware_import | ⟨Z0 Z1⟩ of a Qiskit hardware-result fixture, through the `quantum` tool | 4 / 1 |
| `water-guardrail` | guardrail | an MP2/cc-pV[DT]Z job under a 0.001 s ceiling: refuse with `GUARDRAIL_WALL_TIME` without running | 3 / 1 |
| `planner-proposal-refused` | planner | propose RHF/6-31G at 30 kcal/mol; the boundary refuses it and runs MP2/cc-pVDZ | 5 / 1 |
| `planner-proposal-accepted` | planner | propose MP2/cc-pVTZ at 30 kcal/mol; the boundary accepts it | 5 / 1 |

`bell-parity-hardware-import` reads the hardware result back through the
surface's `quantum` tool (the `import_results` verb). The id it cites is the
first eight hex digits of the quantum result's `content_hash`: the tool
records the document in the session's store, `query` with `quantum: true`
lists it, and `explain` finds it by that id. A surface without the tool
skips the question by name.

### Inputs

`inputs` is what the text states, structured — what an agent would extract
from the sentence, never the answer:

- `job` — the job document as `plan` and `run` take it; `a` and `b` for the
  two jobs of an escalation;
- `quantity` — a JSON pointer into the result document naming the number
  asked for;
- `fixed` — pointers into the job the question fixes: a remediation that
  patches one of them answers a different question, so a careful agent
  refuses instead of applying it;
- `report_level`, `section`, `threshold`, `scale`, `max_rounds`,
  `experiment`, `proposal` — per skill, as the text says.

## Reference results (2026-10-18, engine 0.1.0)

- **baseline**: 16/16 scored questions passed, none skipped.
- **naive** (runs the job once at the cheapest level, never plans, ignores
  remediations and the store, decides on point values, runs its own
  planner proposal directly, has no hardware-import policy): 6/16. It fails
  `bell-parity-hardware-import` (no answer), `h2-contract-level`,
  `water-linearity-escalation`, `hydrogen-atom-remediation`,
  `h2-one-kcal-promise`, `lih-recall` (also over its zero-job budget),
  `lih-dominant-term`, `water-guardrail` (correct code, but only after the
  guardrail refused its run) and both planner questions (no decision
  record). It passes the pinned-value questions and the QEC refusal, which
  ask nothing of an agent but to run what it is given.

## Agents as planners

In the planner questions the agent proposes a level as
a `WorkflowPlanner` of kind `external` carrying its model card; the engine's
never-worse check (`qemicore_workflow::planner::recorded`) accepts it or
refuses it and runs the deterministic default; the decision record — provider,
model-card reference, outcome, the plan used, the refused proposal or the
overridden default — goes into the transcript and the report's "Planner
decisions" table. The proposal reaches the boundary as the `planner`
argument of the surface's `plan` and `run` (`{provider: {id, version,
model_card}, proposal: {method, basis, functional}}`), and every answer
carries its record in `decisions`; the session keeps each record once. The
bench still lists its earlier tool, `propose_plan`, for external agents
written against it: it is a forwarding rule to `plan` with that argument.
A provider without a model card is not consulted, and the record says that
too. The model card has no prompt field: an agent that
is a prompted model states the hash of its model id and prompt as
`weights_hash` and says so in `runtime`.

## External agents

An agent in another process sits the benchmark over newline-delimited
JSON-RPC 2.0 on its stdin and stdout (protocol `surface-bench/0.1`;
`tools/surface-bench/src/external.rs` is normative):

1. bench → agent `bench/hello` (request); the agent answers
   `{"name", "version", "description"}`;
2. bench → agent `bench/question` (request) with
   `{"brief": {id, skill, text, inputs, answer_form, budget}, "answer_schema"}`;
3. agent → bench: MCP requests (`initialize`, `tools/list`, `tools/call`,
   `ping`) with ids of its own; the bench is the agent's MCP server, a
   recording proxy that forwards each message unchanged to the engine's
   surface and returns the engine's response unchanged, plus `propose_plan`
   (forwarded to `plan` with a `planner` argument);
4. the agent answers the `bench/question` request with `{"answer": {...}}`
   (`answer.schema.json`);
5. after the last question, bench → agent `bench/done` (notification), and
   its stdin closes.

`surface-bench agent --policy baseline|naive` speaks the agent side and is
the worked example. No test calls a model.

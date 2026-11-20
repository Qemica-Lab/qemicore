# Scheduler listing fixtures

Text in the layout `qemicore jobs status` reads, for `scheduler/tests.rs`.
Written by hand on 2026-10-18 from the documented output formats — not
captured from a live cluster:

- `squeue.txt`: `squeue --noheader --format=%i|%j|%T|%M|%D|%R` (the format
  `qemicore_workflow::scheduler::SQUEUE_FORMAT` asks for).
- `qstat.txt`: PBS Professional's default `qstat` table (header, rule, one
  row per job: id, name, user, time used, state letter, queue).
- `sbatch.txt`, `qsub.txt`: what `sbatch` and `qsub` print on success.

//! Learned providers behind the AI-facing traits.
//!
//! Each provider module implements one of the traits the domain crates
//! expose, with a native kernel model, a model card and committed
//! weights:
//!
//! * [`overlap`]: `OverlapEstimator` — a Gaussian-process estimate of a trial
//!   state's ground-state overlap with a conformal interval.
//! * [`planner`]: `WorkflowPlanner` — a "next knob" planner over the accuracy
//!   ladder with a learned system-specific error model, and inverse-mode
//!   allocation as a recommendation report.
//! * [`pair_density`]: `InitialGuessProvider`, version 3 — the converged
//!   density's departure from SAD predicted block by block in each atom
//!   pair's bond frame, for any angular momentum (`learned:v3`).
//! * [`flywheel`]: the local-first provenance flywheel — reads a
//!   user's own store, deduplicates its runs by run id and retrains every
//!   provider into a versioned weights file whose card names the store: the
//!   pair-density guess (densities recomputed from stored geometries), the
//!   overlap estimate (exact overlaps of stored prepare documents) and the
//!   planner (hydrogenation residuals formed across stored rungs).
//! * [`research`]: a research-track result, not a provider a job selects —
//!   learned basis-function exponent scales, STO-3G and H/C/N/O only.
//!
//! Every provider is trained by a `train` function on data this engine
//! generates itself, deterministically, and its weights are committed under
//! `models/` with a README naming the generating command. [`model`] holds
//! what they share: the regressor, its conformal interval and envelope, the
//! sealed weights file and the card; [`training`] the measuring RHF and UHF
//! loops and the small molecules the guess and the research model are
//! trained with.
//!
//! # What was measured (committed weights, 2026-10-18; the guess 2026-11-18)
//!
//! Each card carries its own figures; in one place, and without rounding
//! them up:
//!
//! - **Guess, version 3** ([`pair_density`], 2026-11-18). Five bases
//!   (STO-3G, 6-31G, 6-31G*, def2-SVP, cc-pVDZ), fifteen elements of H–Cl,
//!   three classes of molecule, each admitted in a basis only if on no
//!   held-out case of that class and basis the guess took more Fock builds
//!   than SAD, and fewer on average. Eight of the fifteen combinations
//!   passed: neutral closed shells in STO-3G, 6-31G, 6-31G* and cc-pVDZ
//!   (278 held-out cases each; mean Fock builds 10.71 → 9.59, 12.74 →
//!   11.74, 13.62 → 12.48, 13.68 → 12.41) and closed-shell ions in 6-31G,
//!   6-31G*, def2-SVP and cc-pVDZ (97 cases each; 11.78 → 10.78, 12.46 →
//!   11.42, 12.63 → 11.61, 12.57 → 11.49). That is 8–10% fewer Fock
//!   builds, not the 2–3× the design allows. Refused, and so SAD's: neutral
//!   closed shells in def2-SVP and ions in STO-3G (one held-out case above
//!   SAD each, of 278 and 97), and open shells in every basis (one to six
//!   cases above SAD, two starts that did not converge).
//! - **Overlap.** On 20 held-out models the conformal interval in `−ln p₀`
//!   has half-width 0.87 (a factor of 2.4 on `p₀`) and covers 19; the mean
//!   error is 0.36 in `−ln p₀`. Two of three probes outside the training
//!   families are refused.
//! - **Planner.** The learned error intervals cover all six held-out
//!   reactions for every rung, but on 27 surveyed jobs (nine molecules,
//!   three targets) it chose the contract's own rung every time: the
//!   contract's pooled errors are already more conservative than the
//!   learned upper ends, and the planner may only escalate.
//!
//! The version-1 guess (learned atomic populations), the learned
//! active-space selector and the research orbital model were measured not to
//! beat their defaults — SAD's iteration count, the natural-orbital rule's
//! CASCI energy and the SAD-Fock start — and were removed on 2026-11-18.
//!
//! # What is not here
//!
//! - **Selection by name lives above this crate.** Jobs name these providers
//!   (`task.providers`, e.g. `initial_guess = "learned:v3"`) through the
//!   registry in the `qemicore` facade, and the workflow stores each
//!   decision record in the result's `decisions` block; this crate only
//!   implements the providers.

pub mod flywheel;
pub mod model;
pub mod overlap;
pub mod pair_density;
pub mod planner;
pub mod research;
pub mod training;

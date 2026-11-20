//! The JSONL progress wire format.
//!
//! # Why this is in the library rather than in the CLI
//!
//! It was in the CLI, hand-built inside `JsonlProgress::emit`, and that put the
//! Qemica engine contract in the one crate the workspace test suite does not
//! link. The format was therefore the only part of that contract with **no test at all**
//! — the termination and cancellation tests read stderr for error text and never
//! looked at a progress line. A contract with a GUI on the other side of it
//! deserves better than that, and the bindings need the same format anyway.
//!
//! # Why it is hand-built rather than `serde_json`
//!
//! Inherited from the CLI, and worth keeping: [`line()`] cannot fail. A progress
//! event that returned a `Result` would have to be either ignored or propagated
//! mid-calculation, and both are wrong — the first silently loses the stream, the
//! second fails a converged calculation because its telemetry did not serialize.
//! Non-finite floats are the one real hazard (`NaN` is not JSON), and they are
//! omitted rather than escalated: a missing field is a stream a parser survives.
//!
//! # The default line is byte-identical to the one before partial results
//!
//! `detail: false` renders exactly the four original keys in their original
//! order, so a Qemica build predating this module reads the stream unchanged.
//! Partial results are opt-in for that reason and no other.

use crate::ctx::{Detail, Progress};
use std::fmt::Write as _;

/// Render one progress event as a single JSON object, without its newline.
///
/// With `detail` false, only the original `stage`/`iteration`/`value`/`fraction`
/// keys appear. With it true, a typed payload is added under `partial` for a
/// partial result, or `event` for a stage edge.
///
/// # Why this returns an `Option`
///
/// A stage edge has **no representation** in summary mode. Rendering one anyway
/// produces `{"stage":"root/scf/integrals"}` — a line with no content, emitted
/// twice per stage, in the stream a shipped Qemica build is parsing. The first
/// version of this function returned a bare `String` and did exactly that,
/// silently breaking the compatibility guarantee its own test claimed to check;
/// the test only covered [`Detail::None`], so it passed. `None` means "this
/// event is not part of this stream", which is a thing the type should be able
/// to say.
#[must_use]
pub fn line(progress: &Progress, detail: bool) -> Option<String> {
    if !detail && matches!(progress.detail, Detail::Enter | Detail::Leave { .. }) {
        return None;
    }
    let mut out = String::with_capacity(96);
    out.push_str(r#"{"stage":""#);
    escape_into(&mut out, &progress.stage);
    out.push('"');

    if let Some(i) = progress.iteration {
        let _ = write!(out, r#","iteration":{i}"#);
    }
    number(&mut out, "value", progress.value);
    number(&mut out, "fraction", progress.fraction);

    if detail {
        payload(&mut out, &progress.detail);
    }

    out.push('}');
    Some(out)
}

fn payload(out: &mut String, detail: &Detail) {
    match detail {
        Detail::None => {}
        Detail::ScfIteration { energy, residual } => {
            out.push_str(r#","partial":{"kind":"scf_iteration""#);
            number(out, "energy", Some(*energy));
            number(out, "residual", Some(*residual));
            out.push('}');
        }
        Detail::GradientComponent { atom, axis, value } => {
            let _ = write!(
                out,
                r#","partial":{{"kind":"gradient_component","atom":{atom},"axis":{axis}"#
            );
            number(out, "value", Some(*value));
            out.push('}');
        }
        Detail::OptCycle {
            energy,
            max_force,
            max_displacement,
        } => {
            out.push_str(r#","partial":{"kind":"opt_cycle""#);
            number(out, "energy", Some(*energy));
            number(out, "max_force", Some(*max_force));
            number(out, "max_displacement", Some(*max_displacement));
            out.push('}');
        }
        Detail::LadderRung {
            cardinal,
            reference,
            correlation,
        } => {
            let _ = write!(
                out,
                r#","partial":{{"kind":"ladder_rung","cardinal":{cardinal}"#
            );
            number(out, "reference", Some(*reference));
            number(out, "correlation", Some(*correlation));
            out.push('}');
        }
        Detail::Enter => out.push_str(r#","event":"enter""#),
        Detail::Leave { micros } => {
            let _ = write!(out, r#","event":"leave","micros":{micros}"#);
        }
    }
}

/// Write `,"key":value` for a finite float, and nothing at all otherwise.
///
/// A `NaN` or infinity formats as `NaN`/`inf`, which no JSON parser accepts, so
/// emitting one would break the *rest* of the stream for a consumer reading line
/// by line into a strict parser. Dropping the key loses one number; emitting it
/// loses the channel.
fn number(out: &mut String, key: &str, value: Option<f64>) {
    if let Some(v) = value
        && v.is_finite()
    {
        let _ = write!(out, r#","{key}":{v}"#);
    }
}

/// Escape a string into a JSON string body.
///
/// Scope paths are assembled from compiled-in stage names today, so nothing
/// currently needs escaping — which is exactly why the previous version
/// interpolated them raw and why that was worth fixing before a stage name ever
/// comes from a molecule label or a file path. Control characters are the case
/// that matters: an unescaped newline splits one JSONL record into two, and the
/// second one is not JSON.
fn escape_into(out: &mut String, text: &str) {
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(detail: Detail) -> Progress {
        Progress {
            stage: "root/scf".into(),
            iteration: Some(3),
            value: Some(-76.02),
            fraction: None,
            detail,
        }
    }

    /// **The compatibility test.** The default line is byte-for-byte what the
    /// CLI emitted before partial results existed.
    ///
    /// The Qemica GUI parses this stream, and a field appearing or
    /// reordering is exactly the kind of change that passes every test in the
    /// workspace and breaks the app. Pinning the literal bytes is the only check
    /// that sees it.
    #[test]
    fn the_default_line_is_the_original_wire_format() {
        let got = line(&event(Detail::None), false).expect("a plain event renders");
        assert_eq!(got, r#"{"stage":"root/scf","iteration":3,"value":-76.02}"#);
    }

    /// Turning detail on does not disturb the original keys — it appends.
    #[test]
    fn detail_is_additive_not_a_rewrite() {
        let progress = event(Detail::ScfIteration {
            energy: -76.02,
            residual: 1e-6,
        });
        let plain = line(&progress, false).expect("renders");
        let rich = line(&progress, true).expect("renders");
        let head = plain.trim_end_matches('}');
        assert!(
            rich.starts_with(head),
            "detail must append to the original prefix\n plain: {plain}\n  rich: {rich}"
        );
        assert!(rich.contains(r#""kind":"scf_iteration""#), "{rich}");
        assert!(rich.contains(r#""residual":0.000001"#), "{rich}");
    }

    /// A non-finite float is dropped rather than emitted.
    ///
    /// `NaN` formats as `NaN`, which is not JSON. One line carrying it would
    /// break a strict line-by-line parser for the *rest* of the run, so the
    /// failure is far larger than the missing number.
    #[test]
    fn a_non_finite_value_is_omitted_not_emitted() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let progress = Progress {
                stage: "root".into(),
                iteration: None,
                value: Some(bad),
                fraction: None,
                detail: Detail::ScfIteration {
                    energy: bad,
                    residual: bad,
                },
            };
            let rendered = line(&progress, true).expect("renders");
            assert!(!rendered.contains("NaN"), "{rendered}");
            assert!(!rendered.contains("inf"), "{rendered}");
            assert!(!rendered.contains("value"), "{rendered}");
        }
    }

    /// A stage name with a quote or a newline cannot break the record.
    ///
    /// The newline case is the serious one: JSONL is one record per line, so an
    /// unescaped newline turns one event into two lines, of which the second is
    /// not valid JSON.
    #[test]
    fn a_hostile_stage_name_cannot_break_the_record() {
        let progress = Progress {
            stage: "root/\"we\\ird\nname\t".into(),
            iteration: None,
            value: None,
            fraction: None,
            detail: Detail::None,
        };
        let rendered = line(&progress, false).expect("renders");
        assert!(!rendered.contains('\n'), "a newline would split the record");
        assert_eq!(
            rendered, r#"{"stage":"root/\"we\\ird\nname\t"}"#,
            "got {rendered}"
        );
    }

    /// Stage edges render as `event`, distinct from `partial`.
    ///
    /// They are different things — a span boundary is not a result — and a
    /// consumer bridging to tracing wants to switch on one key, not to
    /// discriminate six variants under a shared one.
    #[test]
    fn stage_edges_are_a_separate_key_from_partial_results() {
        let enter = line(&event(Detail::Enter), true).expect("renders in detail mode");
        let leave = line(&event(Detail::Leave { micros: 1234 }), true).expect("renders");
        assert!(enter.contains(r#""event":"enter""#), "{enter}");
        assert!(
            leave.contains(r#""event":"leave","micros":1234"#),
            "{leave}"
        );
        assert!(!enter.contains("partial"), "{enter}");
        assert!(!leave.contains("partial"), "{leave}");
    }

    /// **Stage edges are absent from the summary stream entirely.**
    ///
    /// The regression this pins: rendering them anyway gave
    /// `{"stage":"root/scf/integrals"}` twice per stage — content-free lines
    /// injected into the stream a shipped Qemica build parses. It was caught by
    /// running the binary, not by the compatibility test above, because that
    /// test only exercised `Detail::None`. A guarantee about a stream needs a
    /// case per variant that could appear in it.
    #[test]
    fn a_stage_edge_is_not_in_the_summary_stream() {
        assert!(line(&event(Detail::Enter), false).is_none());
        assert!(line(&event(Detail::Leave { micros: 1 }), false).is_none());
        // ...and a partial result still is, degraded to its headline number,
        // because it has a faithful summary form and a stage edge does not.
        let scf = line(
            &event(Detail::ScfIteration {
                energy: -76.0,
                residual: 1e-9,
            }),
            false,
        )
        .expect("a partial result still renders in summary mode");
        assert_eq!(scf, r#"{"stage":"root/scf","iteration":3,"value":-76.02}"#);
    }

    /// Every variant renders, and renders parseably.
    ///
    /// A cheap guard against a new `Detail` variant being added with no arm in
    /// [`payload`] — the enum is `non_exhaustive` to outside crates but the
    /// match here is inside, so a missing arm is a compile error; this catches
    /// the other half, an arm that produces malformed output.
    #[test]
    fn every_variant_renders_balanced_json() {
        let all = [
            Detail::None,
            Detail::ScfIteration {
                energy: -1.0,
                residual: 1e-9,
            },
            Detail::GradientComponent {
                atom: 2,
                axis: 1,
                value: -0.5,
            },
            Detail::LadderRung {
                cardinal: 3,
                reference: -76.0,
                correlation: -0.2,
            },
            Detail::OptCycle {
                energy: -76.0,
                max_force: 3e-4,
                max_displacement: 1e-3,
            },
            Detail::Enter,
            Detail::Leave { micros: 0 },
        ];
        for detail in all {
            let rendered = line(&event(detail.clone()), true).expect("renders in detail mode");
            let opens = rendered.matches('{').count();
            let closes = rendered.matches('}').count();
            assert_eq!(opens, closes, "unbalanced for {detail:?}: {rendered}");
            assert!(
                rendered.starts_with('{') && rendered.ends_with('}'),
                "{rendered}"
            );
        }
    }
}

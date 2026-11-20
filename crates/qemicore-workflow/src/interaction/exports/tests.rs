//! Native adapter tests; public request/CLI boundaries have separate regressions.
use super::super::{evaluate, family_evaluation, initial_result, load, reference, with_provider};
use super::*;
use crate::cubes::{Field, OrbitalSource, Orbitals, Spin, Which};
use qemicore_common::{
    ctx::{Detail, Progress, ProgressSink},
    schema::job::JobSpec,
};
use serde_json::json;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

fn request(method: &str, provider: usize) -> JobSpec {
    let open = method != "RHF";
    JobSpec::from_json(&json!({
        "mol":{"geom":if open {"H 0 0 0\nH 0 0 0.85\nH 0 0 1.8"} else {"He 0 0 0\nH 0 0 0.77"},
            "charge":i32::from(!open),"mult":if open {2} else {1}},
        "method":{"method":method,"basis":"STO-3G"},
        "engine":{"interaction":if provider == 0 {
            json!({"kind":"spectral","cholesky_threshold":1e-12,"spectral_threshold":0.02})
        } else {
            json!({"kind":"thc","cholesky_threshold":1e-12,"rank":if open {6} else {3},"max_iterations":0})
        },"convergence":1e-10,"max_iterations":256,"stability":{"mode":"off"}}
    }).to_string()).unwrap()
}

fn enable(ctx: &Ctx, input: &mut Input<'_>, fields: Vec<Field>, molden: bool) {
    input.resolved.cubes = fields;
    input.resolved.molden = molden;
    input.spec.task.cubes = input.resolved.cubes.iter().map(|f| f.name()).collect();
    input.spec.task.molden = molden;
    input
        .resolved
        .spec
        .task
        .cubes
        .clone_from(&input.spec.task.cubes);
    input.resolved.spec.task.molden = molden;
    let flavour = crate::execute::flavour_for(
        &input.spec.method.method,
        input.spec.mol.mult,
        &input.mol.occupation().unwrap(),
    )
    .unwrap();
    input.exports = plan(ctx, &input.resolved, &input.mol, &input.basis, flavour).unwrap();
}

/// Independent ordinary-writer convention, borrowing the actual native state.
#[allow(clippy::too_many_lines)] // Keep the three comparison conventions independent of the adapter.
fn expected(ctx: &Ctx, input: &Input<'_>, state: &State) -> Exports {
    let spin = match state {
        State::Restricted(_) => None,
        State::Unrestricted(s) => Some(s.alpha.density.axpy(-1., &s.beta.density).unwrap()),
        State::Rohf(s) => Some(s.density_alpha.axpy(-1., &s.density_beta).unwrap()),
    };
    let spin_source = Some(spin.as_ref().map_or(
        crate::cubes::SpinDensity::ClosedShell,
        crate::cubes::SpinDensity::Difference,
    ));
    let mut owned_density = None;
    let mut occupation_rows = Vec::new();
    let (density, orbitals, sets) = match state {
        State::Restricted(s) => {
            occupation_rows.push(
                (0..s.coefficients.cols())
                    .map(|i| if i < s.n_occupied { 2. } else { 0. })
                    .collect::<Vec<_>>(),
            );
            (
                &s.density,
                OrbitalSource::Restricted(Orbitals {
                    coefficients: &s.coefficients,
                    energies: &s.orbital_energies,
                    occupied: s.n_occupied,
                }),
                vec![molden::OrbitalSet {
                    spin: "Alpha",
                    coefficients: &s.coefficients,
                    energies: &s.orbital_energies,
                    occupations: &occupation_rows[0],
                }],
            )
        }
        State::Unrestricted(s) => {
            owned_density = Some(s.alpha.density.axpy(1., &s.beta.density).unwrap());
            for channel in [&s.alpha, &s.beta] {
                occupation_rows.push(
                    (0..channel.coefficients.cols())
                        .map(|i| if i < channel.n_occupied { 1. } else { 0. })
                        .collect::<Vec<_>>(),
                );
            }
            (
                owned_density.as_ref().unwrap(),
                OrbitalSource::Unrestricted {
                    alpha: Orbitals {
                        coefficients: &s.alpha.coefficients,
                        energies: &s.alpha.orbital_energies,
                        occupied: s.alpha.n_occupied,
                    },
                    beta: Orbitals {
                        coefficients: &s.beta.coefficients,
                        energies: &s.beta.orbital_energies,
                        occupied: s.beta.n_occupied,
                    },
                },
                vec![
                    molden::OrbitalSet {
                        spin: "Alpha",
                        coefficients: &s.alpha.coefficients,
                        energies: &s.alpha.orbital_energies,
                        occupations: &occupation_rows[0],
                    },
                    molden::OrbitalSet {
                        spin: "Beta",
                        coefficients: &s.beta.coefficients,
                        energies: &s.beta.orbital_energies,
                        occupations: &occupation_rows[1],
                    },
                ],
            )
        }
        State::Rohf(s) => {
            owned_density = Some(s.density_alpha.axpy(1., &s.density_beta).unwrap());
            occupation_rows.push(
                (0..s.coefficients.cols())
                    .map(|i| {
                        if i < s.occupation.beta {
                            2.
                        } else if i < s.occupation.alpha {
                            1.
                        } else {
                            0.
                        }
                    })
                    .collect::<Vec<_>>(),
            );
            (
                owned_density.as_ref().unwrap(),
                OrbitalSource::RestrictedOpen {
                    coefficients: &s.coefficients,
                    energies: &s.orbital_energies,
                    alpha: s.occupation.alpha,
                    beta: s.occupation.beta,
                },
                vec![molden::OrbitalSet {
                    spin: "Alpha",
                    coefficients: &s.coefficients,
                    energies: &s.orbital_energies,
                    occupations: &occupation_rows[0],
                }],
            )
        }
    };
    let cubes = input
        .exports
        .grid
        .as_ref()
        .map(|grid| {
            crate::cubes::render_with_orbitals(
                ctx,
                &input.mol,
                &input.basis,
                density,
                spin_source,
                Some(orbitals),
                &input.resolved.cubes,
                grid,
            )
            .unwrap()
        })
        .unwrap_or_default();
    let molden = input
        .resolved
        .molden
        .then(|| molden::write(&input.mol, &input.basis, &sets).unwrap());
    // Keep any spin-summed buffer alive through both borrowed writer calls.
    drop(sets);
    drop(owned_density);
    Exports {
        cubes,
        molden,
        fcidump: None,
        ..Exports::default()
    }
}

/// The values of a three-atom cube, read back from its text.
fn values(cube: &crate::cubes::CubeFile) -> Vec<f64> {
    cube.contents
        .lines()
        .skip(9)
        .flat_map(str::split_whitespace)
        .map(|token| token.parse().unwrap())
        .collect()
}

/// **The retained adapter hands each spin its own orbitals.**
///
/// The byte comparison above shares the resolver with the adapter, so it cannot
/// see two spin sets passed in the wrong order. This can: the spin-density cube
/// is contracted from the retained alpha-minus-beta density matrix and never
/// reads an orbital, and for two alpha electrons and one beta electron it must
/// equal `alpha:1² + alpha:2² − beta:1²` (UHF) or the one singly occupied
/// orbital squared (ROHF). Exchanging the spins changes the sign.
///
/// The bound is the file's own: `{:12.5E}` rounds each value by at most
/// `u = 5e-6` of itself, so a square carries `2u + u²` and the printed spin
/// density `u`, each relative to the printed value it came from.
fn assert_spin_assignment(method: &str, cubes: &[crate::cubes::CubeFile]) {
    let spin_density = values(&cubes[1]);
    let squares =
        |index: usize| -> Vec<f64> { values(&cubes[index]).iter().map(|v| v * v).collect() };
    // Fields follow density, spin-density and esp in the order requested.
    let (plus, minus): (Vec<Vec<f64>>, Vec<Vec<f64>>) = if method == "UHF" {
        assert_eq!(cubes[3].name, "alpha-1.cube");
        assert_eq!(cubes[5].name, "beta-1.cube");
        (vec![squares(3), squares(4)], vec![squares(5)])
    } else {
        assert_eq!(cubes[5].name, "alpha-homo.cube");
        assert_eq!(cubes[4].name, "mo-2.cube");
        // The alpha HOMO and the beta LUMO are the same singly occupied orbital.
        assert_eq!(values(&cubes[5]), values(&cubes[4]));
        assert_eq!(values(&cubes[8]), values(&cubes[4]));
        assert_eq!(values(&cubes[7]), values(&cubes[3]), "beta-homo is mo:1");
        (vec![squares(5)], Vec::new())
    };
    let u = 5e-6_f64;
    let square = (2. * u + u * u) / ((1. - u) * (1. - u));
    let mut worst = 0_f64;
    let mut reversed = 0_f64;
    for (point, &written) in spin_density.iter().enumerate() {
        let up: f64 = plus.iter().map(|cube| cube[point]).sum();
        let down: f64 = minus.iter().map(|cube| cube[point]).sum();
        let bound = square * (up + down) + u / (1. - u) * written.abs() + 1e-13;
        assert!(
            (up - down - written).abs() <= bound,
            "{method} voxel {point}: {} against {written}",
            up - down
        );
        worst = worst.max((up - down - written).abs() / bound);
        reversed = reversed.max((down - up - written).abs() / bound);
    }
    assert!(
        reversed > 1e3,
        "{method}: the reversed spin assignment must fail this bound, at {reversed:.1} of it"
    );
    eprintln!("{method} retained spin identity: {worst:.3} of the printed-precision bound");
}

#[test]
fn actual_rhf_uhf_and_both_rohf_conventions_preserve_all_native_export_bytes() {
    for (method, convention) in [
        ("RHF", None),
        ("UHF", None),
        ("ROHF", Some("roothaan")),
        ("ROHF", Some("davidson")),
    ] {
        for provider in 0..2 {
            let ctx = Ctx::new();
            let mut spec = request(method, provider);
            spec.engine.rohf_convention = convention.map(str::to_owned);
            let mut input = load(&ctx, &spec).unwrap();
            let mut fields = vec![Field::Density, Field::SpinDensity, Field::Potential];
            let spin = |spin, which| Field::SpinOrbital(spin, which);
            // The open-shell request is three hydrogens: two alpha electrons,
            // one beta electron, three orbitals in each set.
            match method {
                "RHF" => fields.extend([Field::Homo, Field::Lumo]),
                "UHF" => fields.extend([
                    spin(Spin::Alpha, Which::Index(1)),
                    spin(Spin::Alpha, Which::Index(2)),
                    spin(Spin::Beta, Which::Index(1)),
                    spin(Spin::Alpha, Which::Homo),
                    spin(Spin::Alpha, Which::Lumo),
                    spin(Spin::Beta, Which::Homo),
                    spin(Spin::Beta, Which::Lumo),
                ]),
                _ => fields.extend([
                    Field::Orbital(1),
                    Field::Orbital(2),
                    spin(Spin::Alpha, Which::Homo),
                    spin(Spin::Alpha, Which::Lumo),
                    spin(Spin::Beta, Which::Homo),
                    spin(Spin::Beta, Which::Lumo),
                ]),
            }
            enable(&ctx, &mut input, fields, true);
            with_provider(&ctx, &input, |work, model, bytes, _| {
                let state = reference::run(work, &input, model.provider(), bytes)?.state;
                let expected = expected(work, &input, &state);
                let output = Ctx::new().with_memory_limit(input.exports.bytes);
                let owned = render(&output, &input, &state)?;
                assert_eq!(output.memory().used(), input.exports.bytes);
                let exports = owned.into_exports();
                assert_eq!(exports, expected);
                assert_eq!(output.memory().used(), 0);
                if method != "RHF" {
                    assert_spin_assignment(method, &exports.cubes);
                }
                Ok(())
            })
            .unwrap();
        }
    }
}

#[test]
fn exact_short_held_and_post_provider_lifetime_use_the_outer_export_owner() {
    let ctx = Ctx::new();
    let mut input = load(&ctx, &request("RHF", 0)).unwrap();
    let native_bytes = input.bytes;
    let baseline = ctx.memory().used();
    enable(&ctx, &mut input, vec![Field::Density, Field::Homo], true);
    let bytes = input.exports.bytes;
    assert_eq!(
        input.total_bytes().unwrap(),
        native_bytes + bytes + crate::execute::population::output_bytes(input.mol.len()).unwrap()
    );
    with_provider(&ctx, &input, |work, model, provider_bytes, _| {
        let state = reference::run(work, &input, model.provider(), provider_bytes)?.state;
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            render(&short, &input, &state).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        let exact = Ctx::new().with_memory_limit(bytes);
        let held = exact.reserve_memory(1)?;
        assert_eq!(
            render(&exact, &input, &state).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(exact.memory().used(), 1);
        drop(held);
        drop(render(&exact, &input, &state)?);
        assert_eq!(exact.memory().used(), 0);
        Ok(())
    })
    .unwrap();
    let mut result = initial_result(&ctx, &input).unwrap();
    let owned = with_provider(&ctx, &input, |work, model, provider_bytes, report| {
        evaluate(
            work,
            &input,
            model,
            provider_bytes,
            report,
            &mut result,
            &ctx,
        )
    })
    .unwrap();
    // The provider's lexical reservation is gone; the root-funded export is not.
    assert_eq!(ctx.memory().used(), baseline + bytes);
    let files = owned.into_exports();
    assert_eq!(files.cubes.len(), 2);
    assert!(files.molden.is_some());
    assert_eq!(ctx.memory().used(), baseline);
}

struct CancelMolden {
    root: Ctx,
    bytes: u64,
    seen: AtomicBool,
}
impl ProgressSink for CancelMolden {
    fn emit(&self, progress: &Progress) {
        if progress.stage.ends_with("exports/molden") && matches!(progress.detail, Detail::Enter) {
            assert_eq!(self.root.memory().used(), self.bytes);
            self.seen.store(true, Ordering::SeqCst);
            self.root.cancel_token().cancel();
        }
    }
}

#[test]
fn later_molden_failure_and_cancellation_drop_previously_rendered_cubes() {
    let ctx = Ctx::new();
    let mut input = load(&ctx, &request("RHF", 0)).unwrap();
    enable(&ctx, &mut input, vec![Field::Density], true);
    with_provider(&ctx, &input, |work, model, bytes, _| {
        let mut state = reference::run(work, &input, model.provider(), bytes)?.state;
        let root = Ctx::new().with_memory_limit(input.exports.bytes);
        let sink = Arc::new(CancelMolden {
            root: root.clone(),
            bytes: input.exports.bytes,
            seen: AtomicBool::new(false),
        });
        let output = root.clone().with_progress(sink.clone());
        assert_eq!(
            render(&output, &input, &state).unwrap_err().code(),
            "CANCELLED"
        );
        assert!(sink.seen.load(Ordering::SeqCst));
        assert_eq!(root.memory().used(), 0);
        let State::Restricted(s) = &mut state else {
            unreachable!()
        };
        s.orbital_energies[0] = f64::NAN;
        let output = Ctx::new().with_memory_limit(input.exports.bytes);
        assert_eq!(
            render(&output, &input, &state).unwrap_err().code(),
            "INVALID_INPUT"
        );
        assert_eq!(output.memory().used(), 0);
        Ok(())
    })
    .unwrap();
}

#[test]
fn absent_exports_preserve_native_prices_and_open_orbital_requests_are_refused() {
    let ctx = Ctx::new();
    let mut input = load(&ctx, &request("UHF", 0)).unwrap();
    assert_eq!(input.exports.bytes, 0);
    assert_eq!(
        input.total_bytes().unwrap(),
        input.bytes + crate::execute::population::output_bytes(input.mol.len()).unwrap()
    );
    // Three hydrogens: two alpha electrons, one beta electron, three AOs.
    let spin = |spin, which| Field::SpinOrbital(spin, which);
    let mut planned = |field: Field, flavour: Flavour| {
        input.resolved.cubes = vec![field];
        plan(&ctx, &input.resolved, &input.mol, &input.basis, flavour).map(|plan| plan.bytes)
    };
    // A plain name does not say which spin, and no spin is picked for it.
    for flavour in [Flavour::Uhf, Flavour::Rohf] {
        for field in [Field::Homo, Field::Lumo] {
            assert_eq!(planned(field, flavour).unwrap_err().code(), "INVALID_INPUT");
        }
    }
    assert_eq!(
        planned(Field::Orbital(1), Flavour::Uhf).unwrap_err().code(),
        "INVALID_INPUT"
    );
    // The spin-labelled names are planned at exactly the price of a plain one.
    let plain = planned(Field::Homo, Flavour::Rhf).unwrap();
    for flavour in [Flavour::Uhf, Flavour::Rohf] {
        for which in [Which::Homo, Which::Lumo] {
            for label in [Spin::Alpha, Spin::Beta] {
                assert_eq!(planned(spin(label, which), flavour).unwrap(), plain);
            }
        }
    }
    assert_eq!(
        planned(spin(Spin::Beta, Which::Index(3)), Flavour::Uhf).unwrap(),
        plain
    );
    assert_eq!(planned(Field::Orbital(3), Flavour::Rohf).unwrap(), plain);
    // One family of names per reference: each of these belongs to another.
    for (field, flavour) in [
        (spin(Spin::Alpha, Which::Homo), Flavour::Rhf),
        (spin(Spin::Beta, Which::Index(1)), Flavour::Rhf),
        (spin(Spin::Alpha, Which::Index(1)), Flavour::Rohf),
        (spin(Spin::Beta, Which::Index(4)), Flavour::Uhf),
        (spin(Spin::Alpha, Which::Index(0)), Flavour::Uhf),
        (Field::Orbital(4), Flavour::Rohf),
    ] {
        assert_eq!(planned(field, flavour).unwrap_err().code(), "INVALID_INPUT");
    }
    // A quartet fills all three functions with alpha electrons: there is no
    // alpha virtual to draw, and the plan says so before the retained SCF.
    // The empty beta set still has its LUMO, at the price of any other field.
    let mut quartet = request("UHF", 0);
    quartet.mol.mult = 4;
    let mut filled = load(&ctx, &quartet).unwrap();
    let occupation = filled.mol.occupation().unwrap();
    assert_eq!(
        (
            occupation.alpha,
            occupation.beta,
            filled.basis.n_functions()
        ),
        (3, 0, 3)
    );
    for flavour in [Flavour::Uhf, Flavour::Rohf] {
        let mut planned = |field: Field| {
            filled.resolved.cubes = vec![field];
            plan(&ctx, &filled.resolved, &filled.mol, &filled.basis, flavour).map(|p| p.bytes)
        };
        let refused = planned(spin(Spin::Alpha, Which::Lumo)).unwrap_err();
        assert_eq!(refused.code(), "INVALID_INPUT");
        assert!(refused.to_string().contains("no alpha LUMO"), "{refused}");
        assert_eq!(planned(spin(Spin::Beta, Which::Lumo)).unwrap(), plain);
    }
    assert!(add(u64::MAX, 1).is_err());
    let mut public = request("RHF", 0);
    public.task.molden = true;
    assert!(super::super::canonical(&public).unwrap().task.molden);
    // The public cache boundary must never mistake documents for artifacts.
    assert!(
        super::super::replay_native(&ctx, &public, None, |_, _, _| panic!(
            "export cache callback"
        ))
        .is_err()
    );
    let family = family_evaluation::controls(2, "factors");
    input.spec.engine.interaction = Some(super::super::InteractionSpec::Automatic {
        family: family.spec().clone(),
    });
    input.exports.bytes = 37;
    assert_eq!(input.total_bytes().unwrap(), input.bytes + 74);
}

#[test]
fn native_family_transfers_the_actual_winning_files_and_releases_other_output_owners() {
    use super::super::{automatic, family_history, family_provider, selection};
    let ctx = Ctx::new();
    let controls = family_evaluation::controls(2, "factors");
    let mut spec = family_evaluation::job("RHF", "H 0 0 0\nH 0 0 0.74", 1);
    spec.engine.interaction = Some(super::super::InteractionSpec::Automatic {
        family: controls.spec().clone(),
    });
    let mut input = load(&ctx, &spec).unwrap();
    let baseline = ctx.memory().used();
    enable(&ctx, &mut input, vec![Field::Density, Field::Homo], true);
    assert_eq!(
        input.total_bytes().unwrap(),
        input.bytes + 2 * input.exports.bytes
    );
    let selected = automatic::calculate(&ctx, &input).unwrap();
    let winner = selected.report().selected_candidate;
    let held = ctx.memory().used();
    // Removing the output request changes only the independent output owner,
    // not the native candidate/result/history allowance.
    let bare = load(&ctx, &spec).unwrap();
    let bare_baseline = ctx.memory().used();
    let without_files = automatic::calculate(&ctx, &bare).unwrap();
    assert_eq!(without_files.report().selected_candidate, winner);
    let native_retained = ctx.memory().used() - bare_baseline;
    assert!(native_retained > family_history::workspace_bytes(3).unwrap());
    drop(without_files);
    assert_eq!(held, baseline + native_retained + input.exports.bytes);
    // Independent replay of only the chosen canonical provider supplies the
    // comparison bytes via the legacy writers, not the new adapter.
    let (_, vectors) = family_evaluation::source(&ctx, &input);
    let overlap = family_evaluation::one(&ctx, &input, qemicore_ints::OneElectronOperator::Overlap);
    let frame = selection::frame::build(
        &ctx,
        &overlap,
        &vectors,
        input.resolved.scf.linear_dependency_threshold,
    )
    .unwrap();
    let expected = family_provider::with_provider(&ctx, &frame, &controls, winner, |candidate| {
        let state = reference::run(
            &ctx,
            &input,
            candidate.provider.operator(),
            candidate.provider.mean_field_workspace_bytes()?,
        )?
        .state;
        Ok(expected(&ctx, &input, &state))
    })
    .unwrap();
    drop(frame);
    drop(bare);
    assert_eq!(ctx.memory().used(), held);
    let files = selected
        .with_attachment(&ctx, |result, files| {
            assert_eq!(ctx.memory().used(), held);
            assert_eq!(
                super::super::family_result::history(&result)
                    .unwrap()
                    .selected_candidate,
                winner
            );
            Ok(files)
        })
        .unwrap();
    assert_eq!(ctx.memory().used(), baseline + input.exports.bytes);
    assert_eq!(files.into_exports(), expected);
    assert_eq!(ctx.memory().used(), baseline);
}

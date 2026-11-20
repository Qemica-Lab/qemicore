//! `task.prop = "downfold"`: from the ground state of a cell to a model in a
//! Wannier basis, through `qemicore-wannier` and nothing else.
//!
//! ```text
//! ground state ─ bloch::run ─▶ states on the full mesh
//!    ├─ isolated group ─ overlaps::run ──────────────────▶ mlwf::run
//!    └─ entangled ─ overlaps::run ─ disentangle::run ───▶ mlwf::run
//! interpolate::run   H(R)
//! interactions::run | crpa::run   bare or statically screened U, U′, J, V
//! model::reference   first-principles bands on the reference path
//! model::run         the model, its Hubbard reduction and its error terms
//! ```
//!
//! Every refusal of those functions reaches the result unchanged, and so do
//! the model's warnings. A screened interaction of these states — which carry
//! their Hamiltonian — has its `Q = 0` term screened by the k·p limit
//! `q → 0` of the constrained polarisation (`qemicore_wannier::head`), and
//! the result records it (`q0_treatment = "kp_head"`, `long_wavelength`); a
//! smeared metal that conducts in three directions has it screened
//! completely by its static (Thomas–Fermi) limit, recorded as
//! `q0_treatment = "thomas_fermi"` with `thomas_fermi` (`D`, `D_eff`, `k_TF`,
//! the plasma eigenvalues, the shift, the cell term `1/(D_eff Ω_sc)` and the
//! spread); an entangled subspace is screened by the weighted scheme and
//! records `projected`. Three of the engine's warnings about that term carry
//! codes of their own ([`warning_code`]): a spread of the `Q = 0` term above
//! a tenth of the screening effect, screening that raised the term (a
//! negative Madelung constant), and a metal's cell term above a tenth of the
//! screening effect. With
//! `cell.downfold.coarser_mesh` the same functions and interactions are built
//! a second time on that mesh, which is what the model's
//! `interaction.mesh_convergence` term is measured from.
//!
//! With `cell.downfold.frequencies` the screened interaction is computed
//! again on that imaginary-frequency grid (`qemicore_wannier::frequency`),
//! on the main mesh, with the static model's screening, cutoff and shells and
//! the band count `cell.downfold.frequency_bands` (the static one when
//! absent): per frequency `U`, `U′`, `J` and `V` with their screening record,
//! the odd part discarded, and the measured analytic properties
//! (`frequency.analytic`). The static model is not changed by it. The
//! engine's statements about the grid carry codes of their own: an on-site
//! `U` that falls between frequencies, a grid that does not reach the `ω⁻²`
//! tail, and the unscreened `Q = 0` term of a metal; and a band count equal
//! to the whole Bloch set, which the multiplet check cannot see past, is
//! stated with the odd part it left.
//!
//! With `cell.downfold.real_frequencies` and `cell.downfold.broadening_ha`
//! the screened interaction is computed just above the real axis,
//! `ω + iη` (`qemicore_wannier::spectral::run` on [`Axis::Real`]), with the
//! static model's screening, cutoff and shells and the band count
//! `frequency_bands`: per frequency the real and imaginary parts of `U`,
//! `U′`, `J` (both orders) and `V`, how the `Q = 0` term was screened
//! (`dielectric`), and per run the measured analytic properties, the Drude
//! limit and the crossover `v_F q_min` (`real_axis`). There is no analytic
//! continuation in either direction.
//!
//! A smeared ground state reaches the engine with its occupation function
//! (Fermi–Dirac or Gaussian): a metal whose Fermi surface lies inside the
//! target is screened by the k·p limit; the static limit `q → 0` of a metal
//! — a full RPA, or a Fermi surface outside the target — is its Thomas–Fermi
//! limit for a metal that conducts in three directions, and is refused by
//! the engine, by name, for one that conducts in fewer.
//! `frequency::run` screens such a metal at `ω = 0` only and refuses every
//! `ω > 0` by a message beginning with [`crpa::METAL_LIMIT`]; the job then
//! computes `cell.downfold.frequencies` by `spectral::run` on
//! [`Axis::Imaginary`] with the metal's Drude limit (`imaginary_axis`, in
//! place of `frequency`), beside the static model. **A full RPA of a smeared
//! lower-dimensional metal with frequencies** is not refused either: the
//! engine's static refusal is recorded (`static_refusal`, the static model
//! then carries no interactions) and the dynamic interaction is computed with
//! the Drude limit the same way, `real_frequencies` as above. At `ω = 0` the
//! Drude head screens the `Q = 0` term completely only for a metal that
//! conducts in three directions; one that does not is refused there by the
//! engine, by name.
//!
//! With `cell.downfold.coulomb = "slab"` the static interactions — bare,
//! constrained or full RPA, and those of the coarser mesh — are computed
//! with the slab-truncated interaction of an isolated sheet
//! (`interactions::run_with`, `crpa::run_with` with [`Coulomb::Slab`]): the
//! result records `coulomb = "slab"` and the largest density fraction beyond
//! a quarter of the cell height (`confinement`); `madelung_ha` is then the
//! sheet's two-dimensional constant and `long_wavelength` the head averaged
//! over the `q = 0` cell, its `spread_ha` how much that average differs from
//! the limit `q → 0`. Resolution refuses it with frequencies.
//!
//! The files are text beside the result: the model's `H(R)`, centres and
//! spreads as the crate's own JSON, and `H(R)` in electron-volts through
//! `qemicore_interop::materials::wannier90::hr`, whose reader reads it back.

use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::cell::{
        DownfoldAnalytic, DownfoldDielectric, DownfoldDrude, DownfoldErrorTerm, DownfoldFrequency,
        DownfoldFrequencyPoint, DownfoldHubbard, DownfoldImaginary, DownfoldInteractions,
        DownfoldIntersite, DownfoldLongWavelength, DownfoldProjected, DownfoldResult,
        DownfoldScreening, DownfoldSpec, DownfoldSpectral, DownfoldSpectralAnalytic,
        DownfoldSpectralPoint, DownfoldThomasFermi, WannierDecay, WannierDisentanglement,
        WannierLocalisation, WannierSpec, WannierSpread, WannierTrialSpec,
    },
    units::HARTREE_PER_EV,
};
use qemicore_interop::materials::wannier90::hr;
use qemicore_pw::scf::Ground;
use qemicore_wannier::{
    bloch::{self, Bloch},
    crpa,
    disentangle::{self, Windows},
    frequency::{self, Dynamic},
    head::Velocities,
    interactions::{self, Coulomb, ImaginaryParts, Interactions, Kind},
    interpolate::{self, TightBinding},
    mlwf::{self, Wannier},
    model::{self, Basis, Inputs, Subspace},
    overlaps::{self, Trial},
    polarisation::{Axis, Elements},
    spectral::{self, Spectrum, Treatment},
};

use super::{Resolved, report};

/// A downfolded model and the files asked for beside it.
pub(super) struct Built {
    /// The result block.
    pub result: DownfoldResult,
    /// The model as JSON, when asked for.
    pub model_json: Option<String>,
    /// `H(R)` in the `_hr.dat` layout, when asked for.
    pub hr_dat: Option<String>,
    /// The model's `H(R)`, for the downfolding term of the budget.
    pub tight_binding: TightBinding,
}

fn trials(spec: &WannierSpec) -> Vec<Trial> {
    let mut out = Vec::new();
    for trial in &spec.trials {
        match *trial {
            WannierTrialSpec::Gaussian {
                centre,
                l,
                m,
                width_bohr,
            } => out.push(Trial::gaussian(centre, l as usize, m as usize, width_bohr)),
            WannierTrialSpec::Atomic { site, orbital, m } => {
                out.push(Trial::atomic(site as usize, orbital as usize, m as usize));
            }
            WannierTrialSpec::Sp3 {
                centre,
                width_bohr,
                orientation,
            } => out.extend(Trial::sp3(centre, width_bohr, orientation)),
        }
    }
    out
}

/// The Wannier functions of one mesh, and how the subspace was reached.
struct Localised {
    bloch: Bloch,
    wannier: Wannier,
    subspace: Subspace,
    disentanglement: Option<WannierDisentanglement>,
}

fn localise(ctx: &Ctx, ground: &Ground, spec: &WannierSpec, mesh: [u32; 3]) -> Result<Localised> {
    let bloch = bloch::run(
        ctx,
        ground,
        &bloch::Controls {
            mesh: mesh.map(|n| n as usize),
            bands: spec.bands as usize,
            davidson: None,
        },
    )?;
    let trials = trials(spec);
    let defaults = mlwf::Controls::default();
    let supplied = spec.localise.as_ref();
    let controls = mlwf::Controls {
        max_iterations: supplied
            .and_then(|l| l.max_iterations)
            .unwrap_or(defaults.max_iterations),
        tolerance: supplied
            .and_then(|l| l.tolerance_bohr2)
            .unwrap_or(defaults.tolerance),
        step: supplied.and_then(|l| l.step).unwrap_or(defaults.step),
        method: if supplied.and_then(|l| l.method.as_deref()) == Some("steepest_descent") {
            mlwf::Method::SteepestDescent
        } else {
            mlwf::Method::ConjugateGradient
        },
        reality_check: supplied
            .and_then(|l| l.reality_check)
            .unwrap_or(defaults.reality_check),
    };
    if let Some(group) = spec.group {
        let range = group[0] as usize..group[1] as usize;
        let overlaps = overlaps::run(ctx, &bloch, range.clone(), &trials)?;
        let wannier = mlwf::run(ctx, &bloch, &overlaps, &controls)?;
        return Ok(Localised {
            bloch,
            wannier,
            subspace: Subspace::Isolated(range),
            disentanglement: None,
        });
    }
    let outer = spec
        .outer_window_ha
        .expect("resolution requires a group or an outer window");
    let windows = Windows {
        outer: (outer.min, outer.max.unwrap_or(f64::INFINITY)),
        frozen: spec.frozen_window_ha.map(|f| (f[0], f[1])),
    };
    let defaults = disentangle::Controls::default();
    let supplied = spec.disentangle;
    let overlaps = overlaps::run(ctx, &bloch, 0..spec.bands as usize, &trials)?;
    let subspace = disentangle::run(
        ctx,
        &bloch,
        &overlaps,
        &windows,
        &disentangle::Controls {
            max_iterations: supplied
                .and_then(|d| d.max_iterations)
                .unwrap_or(defaults.max_iterations),
            tolerance: supplied
                .and_then(|d| d.tolerance_bohr2)
                .unwrap_or(defaults.tolerance),
            mixing: supplied.and_then(|d| d.mixing).unwrap_or(defaults.mixing),
        },
    )?;
    let wannier = mlwf::run(ctx, &bloch, &subspace.overlaps, &controls)?;
    Ok(Localised {
        bloch,
        wannier,
        subspace: Subspace::Entangled(windows),
        disentanglement: Some(WannierDisentanglement {
            converged: subspace.converged,
            iterations: subspace.history.len().saturating_sub(1),
            invariant_spread_bohr2: subspace.invariant_spread,
            orthonormality: subspace.orthonormality,
        }),
    })
}

/// Shells and exchange of the interactions, as the job set them.
fn interaction_controls(spec: &DownfoldSpec) -> interactions::Controls {
    let defaults = interactions::Controls::default();
    interactions::Controls {
        shells: spec.shells.map_or(defaults.shells, |s| s as usize),
        exchange: spec.exchange.unwrap_or(defaults.exchange),
    }
}

/// How the matrix elements of the polarisation are obtained.
fn elements(name: Option<&str>) -> Elements {
    match name {
        Some("transform") => Elements::Transform,
        Some("coefficients") => Elements::Coefficients,
        _ => Elements::Automatic,
    }
}

fn interact(ctx: &Ctx, localised: &Localised, spec: &DownfoldSpec) -> Result<Option<Interactions>> {
    let kind = spec.interactions.as_deref().unwrap_or("bare");
    if kind == "none" {
        return Ok(None);
    }
    let controls = interaction_controls(spec);
    let coulomb = match spec.coulomb.as_deref() {
        Some("slab") => Coulomb::Slab,
        _ => Coulomb::Periodic,
    };
    if kind == "bare" {
        return interactions::run_with(
            ctx,
            &localised.bloch,
            &localised.wannier,
            &controls,
            coulomb,
        )
        .map(Some);
    }
    let screening = spec
        .screening
        .as_ref()
        .expect("resolution requires screening controls for a screened interaction");
    let screened = crpa::run_with(
        ctx,
        &localised.bloch,
        &localised.wannier,
        &crpa::Controls {
            screening: if kind == "rpa" {
                crpa::Screening::Full
            } else {
                crpa::Screening::Constrained
            },
            bands: screening.bands as usize,
            cutoff: screening.cutoff_ha,
            band_step: screening.band_step as usize,
            cutoff_step: screening.cutoff_step_ha,
            elements: elements(screening.elements.as_deref()),
            interactions: controls,
        },
        coulomb,
    )?;
    Ok(Some(screened.interactions))
}

/// The screened interaction on the job's imaginary-frequency grid, when it
/// has one: `frequency::run` with the static model's screening, cutoff,
/// elements and shells, at `cell.downfold.frequency_bands` bands.
fn dynamic(ctx: &Ctx, localised: &Localised, spec: &DownfoldSpec) -> Result<Option<Dynamic>> {
    let Some(frequencies) = &spec.frequencies else {
        return Ok(None);
    };
    let screening = spec
        .screening
        .as_ref()
        .expect("resolution requires screening controls for imaginary frequencies");
    frequency::run(
        ctx,
        &localised.bloch,
        &localised.wannier,
        &frequency::Controls {
            screening: if spec.interactions.as_deref() == Some("rpa") {
                crpa::Screening::Full
            } else {
                crpa::Screening::Constrained
            },
            bands: spec.frequency_bands.unwrap_or(screening.bands) as usize,
            cutoff: screening.cutoff_ha,
            frequencies: frequencies.clone(),
            elements: elements(screening.elements.as_deref()),
            interactions: interaction_controls(spec),
        },
    )
    .map(Some)
}

/// Whether `error` is one of the engine's refusals of a metal's limit
/// `q → 0` (a message beginning with [`crpa::METAL_LIMIT`]).
fn is_metal_limit(error: &QError) -> bool {
    matches!(error, QError::Unsupported { what, .. } if what.starts_with(crpa::METAL_LIMIT))
}

/// Whether `error` is the engine's refusal of a smeared metal's static limit
/// `q → 0`, which a full-RPA job with frequencies goes on past.
fn refuses_metal_limit(error: &QError, spec: &DownfoldSpec) -> bool {
    let dynamic = spec.frequencies.is_some() || spec.real_frequencies.is_some();
    spec.interactions.as_deref() == Some("rpa") && dynamic && is_metal_limit(error)
}

/// The job's imaginary-frequency grid: `frequency::run`, or — for a metal
/// whose static limit the engine refused, or whose `Q = 0` term
/// `frequency::run` refuses at `ω > 0` (a metal conducting in three
/// directions, screened statically by its Thomas–Fermi limit) —
/// `spectral::run` on [`Axis::Imaginary`] with the metal's Drude limit.
fn imaginary_grid(
    ctx: &Ctx,
    localised: &Localised,
    spec: &DownfoldSpec,
    static_refusal: Option<&String>,
) -> Result<(Option<Dynamic>, Option<Spectrum>)> {
    let Some(frequencies) = &spec.frequencies else {
        return Ok((None, None));
    };
    if static_refusal.is_none() {
        match dynamic(ctx, localised, spec) {
            Ok(dynamic) => return Ok((dynamic, None)),
            Err(error) if is_metal_limit(&error) => {}
            Err(error) => return Err(error),
        }
    }
    let metal = spectrum(ctx, localised, spec, Axis::Imaginary, frequencies)?;
    Ok((None, Some(metal)))
}

/// The static interactions, or the engine's refusal of a smeared metal's
/// static limit when the job goes on to its dynamic interaction.
fn interact_or_record(
    ctx: &Ctx,
    localised: &Localised,
    spec: &DownfoldSpec,
) -> Result<(Option<Interactions>, Option<String>)> {
    match interact(ctx, localised, spec) {
        Ok(interactions) => Ok((interactions, None)),
        Err(error) if refuses_metal_limit(&error, spec) => Ok((None, Some(error.to_string()))),
        Err(error) => Err(error),
    }
}

/// `spectral::run` on `axis` at `frequencies`, with the static model's
/// screening, cutoff, elements and shells, at `cell.downfold.frequency_bands`
/// bands, the `Q = 0` term screened by the limit `q → 0` of these states.
fn spectrum(
    ctx: &Ctx,
    localised: &Localised,
    spec: &DownfoldSpec,
    axis: Axis,
    frequencies: &[f64],
) -> Result<Spectrum> {
    let screening = spec
        .screening
        .as_ref()
        .expect("resolution requires screening controls for frequencies");
    spectral::run(
        ctx,
        &localised.bloch,
        &localised.wannier,
        &spectral::Controls {
            screening: if spec.interactions.as_deref() == Some("rpa") {
                crpa::Screening::Full
            } else {
                crpa::Screening::Constrained
            },
            bands: spec.frequency_bands.unwrap_or(screening.bands) as usize,
            cutoff: screening.cutoff_ha,
            axis,
            frequencies: frequencies.to_vec(),
            velocities: localised.bloch.atoms().map(|_| Velocities::Pseudopotential),
            elements: elements(screening.elements.as_deref()),
            interactions: interaction_controls(spec),
        },
    )
}

/// The name a result gives a treatment of the `Q = 0` term.
fn treatment_name(treatment: Treatment) -> (&'static str, Option<f64>) {
    match treatment {
        Treatment::Bare => ("bare", None),
        Treatment::RealTensor => ("real_tensor", None),
        Treatment::Isotropic { anisotropy } => ("isotropic", Some(anisotropy)),
        Treatment::ScreenedCompletely => ("screened_completely", None),
    }
}

fn imaginary_block(parts: &ImaginaryParts) -> DownfoldImaginary {
    DownfoldImaginary {
        density_ha: parts.density.clone(),
        exchange_ha: parts.exchange.clone(),
        intersite: parts
            .intersite
            .iter()
            .map(|v| DownfoldIntersite {
                vector: v.vector,
                values_ha: v.values.clone(),
            })
            .collect(),
    }
}

/// The spectral block of a result: every point's real and imaginary parts,
/// its dielectric treatment and screening record, and the run's analytic
/// properties, Drude limit and crossover.
fn spectral_block(spectrum: &Spectrum, spec: &DownfoldSpec) -> DownfoldSpectral {
    let rpa = spec.interactions.as_deref() == Some("rpa");
    let (axis, broadening, kind) = match spectrum.axis {
        Axis::Real { broadening } => (
            "real",
            Some(broadening),
            if rpa { "rpa_real" } else { "crpa_real" },
        ),
        Axis::Imaginary => (
            "imaginary",
            None,
            if rpa {
                "rpa_imaginary"
            } else {
                "crpa_imaginary"
            },
        ),
    };
    let first = spectrum
        .points
        .first()
        .and_then(|p| p.interactions.screening.as_ref());
    let tensor = |t: Option<[[qemicore_tensor::complex::Complex; 3]; 3]>| {
        t.map(|m| m.map(|row| row.map(|z| [z.re, z.im])))
    };
    let a = &spectrum.analytic;
    DownfoldSpectral {
        axis: axis.into(),
        broadening_ha: broadening,
        kind: kind.into(),
        bands: first.map_or(0, |s| s.bands),
        cutoff_ha: first.map_or(f64::NAN, |s| s.cutoff),
        points: spectrum
            .points
            .iter()
            .map(|point| {
                let mut interactions = interactions_block(&point.interactions);
                interactions.kind = kind.into();
                let d = &point.dielectric;
                let (treatment, anisotropy) = treatment_name(d.treatment);
                DownfoldSpectralPoint {
                    frequency_ha: point.frequency,
                    odd: point.odd,
                    interactions,
                    imaginary: imaginary_block(&point.imaginary),
                    dielectric: DownfoldDielectric {
                        treatment: treatment.into(),
                        anisotropy,
                        tensor: tensor(d.tensor),
                        without_local_fields: tensor(d.without_local_fields),
                        madelung_ha: [d.madelung.re, d.madelung.im],
                        shift_ha: [d.shift.re, d.shift.im],
                    },
                    warnings: point
                        .interactions
                        .screening
                        .as_ref()
                        .map(|s| s.warnings.clone())
                        .unwrap_or_default(),
                }
            })
            .collect(),
        analytic: DownfoldSpectralAnalytic {
            odd: a.odd,
            absorption_ha: a.absorption,
            reality_ha: a.reality,
            asymmetry_ha: a.asymmetry,
        },
        drude: spectrum.drude.as_ref().map(|d| DownfoldDrude {
            plasma_ha2: d.plasma,
            principal_ha2: d.principal,
            states: d.states,
            density_of_states: d.density_of_states,
            multiplet_velocity: d.multiplet_velocity,
        }),
        crossover_ha: spectrum.crossover,
        warnings: spectrum.warnings.clone(),
    }
}

/// The label of an interaction screened at an imaginary frequency, from the
/// screening the job asked for: the engine keeps the static names on every
/// point, and the result says where on the axis.
fn imaginary_kind(spec: &DownfoldSpec) -> &'static str {
    if spec.interactions.as_deref() == Some("rpa") {
        "rpa_imaginary"
    } else {
        "crpa_imaginary"
    }
}

/// The frequency block of a result, and the statement a band count equal to
/// the whole Bloch set needs.
fn frequency_block(dynamic: &Dynamic, spec: &DownfoldSpec, bloch: &Bloch) -> DownfoldFrequency {
    let kind = imaginary_kind(spec);
    let bands = spec
        .frequency_bands
        .or(spec.screening.as_ref().map(|s| s.bands))
        .unwrap_or_default() as usize;
    let cutoff = dynamic
        .points
        .first()
        .and_then(|p| p.interactions.screening.as_ref())
        .map_or(f64::NAN, |s| s.cutoff);
    let mut warnings = dynamic.warnings.clone();
    if bands == bloch.bands() {
        warnings.push(format!(
            "{ODD_PART_STATEMENT} The largest odd part was {:e} of the halves it is the difference of, at or below the engine's tolerance {:e}, and was discarded.",
            dynamic.analytic.odd,
            frequency::ODD_TOLERANCE
        ));
    }
    let a = &dynamic.analytic;
    DownfoldFrequency {
        kind: kind.into(),
        bands,
        cutoff_ha: cutoff,
        points: dynamic
            .points
            .iter()
            .map(|point| {
                let mut interactions = interactions_block(&point.interactions);
                interactions.kind = kind.into();
                DownfoldFrequencyPoint {
                    frequency_ha: point.frequency,
                    odd: point.odd,
                    interactions,
                    warnings: point
                        .interactions
                        .screening
                        .as_ref()
                        .map(|s| s.warnings.clone())
                        .unwrap_or_default(),
                }
            })
            .collect(),
        analytic: DownfoldAnalytic {
            imaginary_ha: a.imaginary,
            odd: a.odd,
            largest_fall_ha: a.largest_fall,
            remaining_ha: a.remaining.clone(),
            tail_ha3: a.tail.clone(),
            tail_change: a.tail_change,
        },
        warnings,
    }
}

fn interactions_block(interactions: &Interactions) -> DownfoldInteractions {
    DownfoldInteractions {
        kind: match interactions.kind {
            Kind::Bare => "bare",
            Kind::CrpaStatic => "crpa_static",
            Kind::RpaStatic => "rpa_static",
        }
        .into(),
        density_ha: interactions.density.clone(),
        density_finite_size_ha: interactions.density_finite_size.clone(),
        exchange_ha: interactions.exchange.clone(),
        intersite: interactions
            .intersite
            .iter()
            .map(|v| DownfoldIntersite {
                vector: v.vector,
                values_ha: v.values.clone(),
            })
            .collect(),
        madelung_ha: interactions.madelung,
        screening: interactions.screening.as_ref().map(|s| DownfoldScreening {
            bands: s.bands,
            cutoff_ha: s.cutoff,
            target: s.target.clone(),
            equals_rpa: s.equals_rpa,
            bare_onsite_ha: s.bare_onsite.clone(),
            band_sequence: s
                .band_sequence
                .iter()
                .map(|r| (r.bands, r.onsite.clone()))
                .collect(),
            cutoff_sequence: s
                .cutoff_sequence
                .iter()
                .map(|r| (r.cutoff, r.onsite.clone()))
                .collect(),
            head_inverse_dielectric: s.head.as_ref().map(|h| h.inverse_dielectric),
            head_excess_ha: s.head.as_ref().map(|h| h.excess),
            q0_treatment: Some(
                if s.long_wavelength.is_some() {
                    "kp_head"
                } else if s.thomas_fermi.is_some() {
                    "thomas_fermi"
                } else {
                    "unscreened"
                }
                .into(),
            ),
            long_wavelength: s.long_wavelength.as_ref().map(|limit| {
                let m = &limit.macroscopic;
                DownfoldLongWavelength {
                    velocities: velocity_name(limit.velocities).into(),
                    tensor: m.tensor,
                    tensor_without_local_fields: m.without_local_fields,
                    principal: m.principal,
                    principal_without_local_fields: m.principal_without_local_fields,
                    madelung_ha: interactions.madelung,
                    screened_madelung_ha: limit.madelung,
                    shift_ha: limit.shift,
                    spread_ha: limit.spread,
                }
            }),
            thomas_fermi: s.thomas_fermi.as_ref().map(|metal| DownfoldThomasFermi {
                velocities: velocity_name(metal.velocities).into(),
                plasma_principal_ha2: metal.plasma_principal,
                states: metal.states,
                density_of_states: metal.density_of_states,
                effective_density_of_states: metal.effective_density_of_states,
                wavevector_per_bohr: metal.wavevector,
                shift_ha: metal.shift,
                cell_term_ha: metal.cell_term,
                spread_ha: metal.spread,
            }),
            projected: s.projected.as_ref().map(|p| DownfoldProjected {
                bands: p.bands.clone(),
                mixed_states: p.mixed_states,
                reduced_transitions: p.reduced_transitions,
            }),
        }),
        coulomb: (interactions.coulomb == Coulomb::Slab).then(|| "slab".into()),
        confinement: interactions.confinement,
    }
}

/// The name a result gives a velocity operator.
pub(super) fn velocity_name(velocities: Velocities) -> &'static str {
    match velocities {
        Velocities::Pseudopotential => "pseudopotential",
        Velocities::Local => "local",
    }
}

/// Warning code of the spread of the `Q = 0` term above a tenth of the
/// screening effect.
pub(super) const Q0_SPREAD_WARNING: &str = "DOWNFOLD_Q0_SPREAD";
/// Warning code of a `Q = 0` term that screening raised.
pub(super) const Q0_RAISED_WARNING: &str = "DOWNFOLD_Q0_SCREENING_RAISED";
/// Warning code of every other warning of the model.
pub(super) const MODEL_WARNING: &str = "DOWNFOLD_MODEL_WARNING";
/// Warning code of the bare `Q = 0` term of a metal
/// (`qemicore_wannier::crpa::METAL_WARNING`).
pub(super) const METAL_WARNING: &str = "DOWNFOLD_METAL_Q0_UNSCREENED";
/// Warning code of an on-site `U(iω)` that falls between neighbouring
/// frequencies.
pub(super) const FREQUENCY_FALL_WARNING: &str = "DOWNFOLD_FREQUENCY_NOT_MONOTONE";
/// Warning code of a frequency grid that does not reach the `ω⁻²` tail.
pub(super) const FREQUENCY_TAIL_WARNING: &str = "DOWNFOLD_FREQUENCY_TAIL";
/// Warning code of a band count at imaginary frequencies equal to the whole
/// Bloch set, whose odd part was measured but whose multiplets could not be
/// checked.
pub(super) const FREQUENCY_ODD_WARNING: &str = "DOWNFOLD_FREQUENCY_ODD_PART";
/// Warning code of an on-site `U(ω)` with a positive imaginary part on the
/// real axis (`qemicore_wannier::spectral`).
pub(super) const SPECTRAL_ABSORPTION_WARNING: &str = "DOWNFOLD_SPECTRAL_ABSORPTION";
/// Warning code of frequencies of a metal below a multiple of the crossover
/// `v_F q_min`, where the Drude limit at fixed `ω` stops describing the `Γ`
/// cell (`qemicore_wannier::spectral`).
pub(super) const SPECTRAL_CROSSOVER_WARNING: &str = "DOWNFOLD_SPECTRAL_CROSSOVER";
/// Warning code of a full-RPA metal whose static interaction the engine
/// refused while its dynamic one was computed.
pub(super) const METAL_STATIC_WARNING: &str = "DOWNFOLD_METAL_STATIC_REFUSED";

/// Warning code of the `Q = 0` term of a metal screened completely by its
/// Thomas–Fermi limit, whose finite-mesh error `1/(D_eff Ω_sc)` exceeds a
/// tenth of the screening effect (`qemicore_wannier::crpa`).
pub(super) const THOMAS_FERMI_WARNING: &str = "DOWNFOLD_THOMAS_FERMI_CELL_TERM";

/// How [`THOMAS_FERMI_WARNING`]'s message begins.
const THOMAS_FERMI_STATEMENT: &str = "the Q = 0 term of this metal was screened completely";

/// How [`METAL_STATIC_WARNING`]'s message begins.
pub(super) const METAL_STATIC_STATEMENT: &str = "the static full-RPA interaction of this smeared metal was refused by the engine, so the static model carries no interactions and the screened interaction is reported at the requested frequencies only:";

/// How [`FREQUENCY_ODD_WARNING`]'s message begins.
const ODD_PART_STATEMENT: &str = "the polarisation at imaginary frequencies sums every band of the Bloch set, so whether its last band splits a degenerate multiplet could not be checked (one more band in cell.wannier.bands lets the check run); a split multiplet shows as a part of the polarisation odd in ω, which only time-reversal-broken states have.";

/// The warning code of one of the model's or the frequency grid's
/// warnings: the engine's statements about the screened `Q = 0` term, a
/// metal's bare one and the frequency grid carry codes of their own, read
/// from the engine's words.
pub(super) fn warning_code(message: &str) -> &'static str {
    if message.starts_with("screening the Q = 0 term raised") {
        Q0_RAISED_WARNING
    } else if message.contains("the mesh does not resolve how the screening varies near q = 0") {
        Q0_SPREAD_WARNING
    } else if message == crpa::METAL_WARNING {
        METAL_WARNING
    } else if message.starts_with("an on-site U falls by") {
        FREQUENCY_FALL_WARNING
    } else if message.starts_with("the largest frequency does not reach the ω⁻² regime") {
        FREQUENCY_TAIL_WARNING
    } else if message.starts_with(ODD_PART_STATEMENT) {
        FREQUENCY_ODD_WARNING
    } else if message.starts_with("an on-site U has a positive imaginary part") {
        SPECTRAL_ABSORPTION_WARNING
    } else if message.starts_with("frequencies below") && message.contains("v_F q_min") {
        SPECTRAL_CROSSOVER_WARNING
    } else if message.starts_with(METAL_STATIC_STATEMENT) {
        METAL_STATIC_WARNING
    } else if message.starts_with(THOMAS_FERMI_STATEMENT) {
        THOMAS_FERMI_WARNING
    } else {
        MODEL_WARNING
    }
}

/// `H(R)` of a model in the Wannier90 layout, in electron-volts.
fn hr_text(model: &TightBinding, run_id: &str) -> Result<String> {
    hr::export(&hr::Hr {
        comment: format!(
            " written by qemicore run {run_id}: H(R) in eV, not divided by the degeneracies"
        ),
        num_wann: model.wannier,
        vectors: model.vectors.clone(),
        degeneracy: model.degeneracy.clone(),
        hoppings_ev: model
            .hoppings
            .iter()
            .map(|matrix| {
                matrix
                    .iter()
                    .map(|z| [z[0] / HARTREE_PER_EV, z[1] / HARTREE_PER_EV])
                    .collect()
            })
            .collect(),
    })
}

/// Build the downfolded model of a converged ground state.
///
/// # Errors
/// Everything the `qemicore-wannier` pipeline refuses, verbatim, and
/// cancellation.
#[allow(clippy::too_many_lines)] // The pipeline in order, then one line per member of the block.
pub(super) fn build(
    ctx: &Ctx,
    ground: &Ground,
    resolved: &Resolved,
    run_id: &str,
) -> Result<Built> {
    let cell = resolved.cell();
    let wannier_spec = cell
        .wannier
        .as_ref()
        .expect("resolution requires cell.wannier for task.prop = downfold");
    let spec = cell
        .downfold
        .as_ref()
        .expect("resolution writes cell.downfold for task.prop = downfold");
    let localised = localise(ctx, ground, wannier_spec, wannier_spec.mesh)?;
    let tight_binding = interpolate::run(ctx, &localised.bloch, &localised.wannier)?;
    let (interactions, static_refusal) = interact_or_record(ctx, &localised, spec)?;
    let reference = match &spec.reference_path {
        Some(path) => {
            let (points, _) = report::path(&ground.system().cell().lattice(), path)?;
            Some(model::reference(
                ctx,
                ground,
                &points,
                path.bands.map_or(wannier_spec.bands, |n| n) as usize,
            )?)
        }
        None => None,
    };
    // A metal whose static limit was refused, or whose ω > 0 the frequency
    // module refuses, has its imaginary frequencies screened with its Drude
    // limit, by the spectral module.
    let (dynamic, metal_axis) = imaginary_grid(ctx, &localised, spec, static_refusal.as_ref())?;
    let real_axis = match (&spec.real_frequencies, spec.broadening_ha) {
        (Some(frequencies), Some(broadening)) => Some(spectrum(
            ctx,
            &localised,
            spec,
            Axis::Real { broadening },
            frequencies,
        )?),
        _ => None,
    };
    let coarser = match spec.coarser_mesh {
        Some(mesh) if static_refusal.is_none() => {
            let coarse = localise(ctx, ground, wannier_spec, mesh)?;
            interact(ctx, &coarse, spec)?
        }
        _ => None,
    };
    let model = model::run(
        ctx,
        &Inputs {
            bloch: &localised.bloch,
            wannier: &localised.wannier,
            tight_binding: &tight_binding,
            interactions: interactions.as_ref(),
            subspace: &localised.subspace,
            reference: reference.as_ref(),
            coarser: coarser.as_ref(),
        },
    )?;
    let exports = spec.export.clone().unwrap_or_default();
    let wants = |name: &str| exports.iter().any(|e| e == name);
    let model_json = wants("json")
        .then(|| model.tight_binding.to_json())
        .transpose()?;
    let hr_dat = wants("hr_dat")
        .then(|| hr_text(&model.tight_binding, run_id))
        .transpose()?;
    let wannier = &localised.wannier;
    let result = DownfoldResult {
        mesh: localised.bloch.mesh(),
        bands: localised.bloch.bands(),
        subspace: match localised.subspace {
            Subspace::Isolated(_) => "isolated",
            Subspace::Entangled(_) => "entangled",
        }
        .into(),
        wannier: model.tight_binding.wannier,
        filling: model.filling,
        bloch_residual_ha: localised.bloch.largest_residual(),
        centres_bohr: model.centres.clone(),
        spreads_bohr2: model.spreads.clone(),
        spread: WannierSpread {
            invariant: wannier.spread.invariant,
            off_diagonal: wannier.spread.off_diagonal,
            diagonal: wannier.spread.diagonal,
            total: wannier.spread.total,
        },
        localisation: WannierLocalisation {
            converged: wannier.converged,
            steps: wannier.history.len().saturating_sub(1),
            initial_spread_bohr2: wannier.history.first().map_or(f64::NAN, |s| s.total),
            final_spread_bohr2: wannier.spread.total,
            gradient_norm: wannier.gradient_norm,
            reality: wannier.reality.clone(),
        },
        disentanglement: localised.disentanglement,
        lattice_vectors: model.tight_binding.vectors.len(),
        hermiticity_ha: model.tight_binding.hermiticity,
        decay: model
            .tight_binding
            .decay
            .iter()
            .map(|shell| WannierDecay {
                distance_bohr: shell.distance,
                largest_ha: shell.largest,
            })
            .collect(),
        reference_kpoints: reference.as_ref().map_or(0, |r| r.kpoints.len()),
        interactions: model.interactions.as_ref().map(interactions_block),
        hubbard: DownfoldHubbard {
            energies_ha: model.hubbard.energies.clone(),
            u_ha: model.hubbard.u.clone(),
            nearest_distance_bohr: model.hubbard.nearest_distance,
            kept_hoppings: model.hubbard.kept_hoppings,
            dropped_hopping_norm_ha: model.hubbard.dropped_hopping_norm,
            dropped_hopping_max_ha: model.hubbard.dropped_hopping_max,
            dropped_interaction_max_ha: model.hubbard.dropped_interaction_max,
            band_deviation_ha: model.hubbard.band_deviation,
        },
        errors: model
            .errors
            .iter()
            .map(|term| DownfoldErrorTerm {
                name: term.name.into(),
                value: term.value,
                unit: term.unit.into(),
                basis: match term.basis {
                    Basis::Measured => "measured",
                    Basis::Bound => "bound",
                    Basis::Heuristic => "heuristic",
                }
                .into(),
                detail: term.detail.clone(),
            })
            .collect(),
        warnings: model.warnings.clone(),
        exports,
        frequency: dynamic
            .as_ref()
            .map(|d| frequency_block(d, spec, &localised.bloch)),
        real_axis: real_axis.as_ref().map(|s| spectral_block(s, spec)),
        imaginary_axis: metal_axis.as_ref().map(|s| spectral_block(s, spec)),
        static_refusal,
    };
    Ok(Built {
        result,
        model_json,
        hr_dat,
        tight_binding: model.tight_binding,
    })
}

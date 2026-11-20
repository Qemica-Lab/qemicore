//! `cell.phonons.method = "dfpt"`: phonons by density-functional
//! perturbation theory at finite wave vector instead of displaced
//! supercells.
//!
//! # What runs
//!
//! On the primitive cell's converged ground state, the dynamical matrices
//! `C(q)` at every wave vector of the commensurate `q_grid`
//! (`qemicore_pw::dfpt::phonon::on_grid`, a wave vector whose negative was
//! computed taken as its conjugate) become [`Sample`]s of
//! `qemicore_opt::phonons::reciprocal::run`, which transforms them to the
//! force constants of the `n₁ × n₂ × n₃` supercell, the acoustic sum rule
//! imposed on the zone-centre sample when `acoustic_sum_rule` is (the
//! default). A cell of more than one element is treated as polar: the Born
//! charges and `ε∞` of the zone-centre field response (`dfpt::run`, recorded
//! as `plane_wave.dfpt`) are handed to the transform as
//! `reciprocal::Settings::dielectric`, so the dipole–dipole term is
//! separated before it and restored by `reciprocal::solve` and
//! `reciprocal::along` — the zone-centre modes (analytic) and the
//! dispersion. The mesh, density of states and thermodynamics are taken from
//! the force constants (`mesh::sample`, `dos::broaden`, `thermo::harmonic`)
//! only when there are no charges: with them the force constants hold the
//! short-ranged part alone, and the result says why the three are absent
//! (`mesh_omitted`).
//!
//! # Dynamical quadrupoles
//!
//! With `cell.phonons.quadrupoles` (opt-in; absent, the job and its identity
//! are those from before the block existed) the quadrupoles of the same
//! ground state come from finite differences of finite-`q` charge responses
//! (`qemicore_pw::dfpt::quadrupole::run`, every component of every
//! displacement, at `step_per_bohr` and with `richardson` as asked) and are
//! handed to `reciprocal::run_with_quadrupoles`, so the long-range term
//! separated and restored holds the dipole–quadrupole and
//! quadrupole–quadrupole parts beside the dipole–dipole one. The tensors,
//! each component's step error, and the largest difference between the Born
//! charges of the odd part and those of the field response are recorded as
//! `dfpt_phonons.quadrupoles`. A cell of one element has no long-range model
//! here, and the block is refused on it, as on finite displacement (whose
//! non-analytic term is the dipole one of `non_analytic`).
//!
//! # What is refused
//!
//! By name, before anything runs: every ground state the response does not
//! treat (`super::super::dfpt::admit`), and every member of the
//! finite-displacement route — `supercell`, `step_bohr`, `symmetry`,
//! `sound_directions` and the non-analytic inputs (`born`, `born_charges`,
//! `epsilon_infinity`, `nac_directions`), the charges of a polar crystal
//! being computed here. A grid above [`MAX_Q_POINTS`] wave vectors is
//! refused.

use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::cell::{
        CellPhononQuadrupolesSpec, CellPhononSpec, DfptPhononDipoles, DfptPhononPoint,
        DfptPhononQuadrupoles, DfptPhononResult,
    },
};
use qemicore_opt::phonons::{dos, mesh, non_analytic, reciprocal, thermo};
use qemicore_pbc::Crystal;
use qemicore_pw::{
    dfpt::{phonon, quadrupole},
    scf::Ground,
};

use super::super::{Resolved, invalid};
use super::limits;

/// Most wave vectors a DFPT phonon grid may hold: each is a full set of
/// `3 N` linear responses.
pub(crate) const MAX_Q_POINTS: u32 = 64;

/// The level of theory a result states.
pub(crate) const THEORY: &str = "Density-functional perturbation theory at finite phonon wave vector for an insulator: the dynamical matrices on a commensurate grid (qemicore_pw::dfpt::phonon, Baroni et al. 2001), transformed to interatomic force constants with the dipole-dipole term of a polar crystal separated out and restored (qemicore_opt::phonons::reciprocal, Gonze and Lee 1997)";

/// What the level of theory adds when the quadrupoles are in the long-range
/// term.
pub(crate) const QUADRUPOLE_THEORY: &str = "; the dynamical quadrupoles of the same ground state, by finite differences of finite-q charge responses under short-circuit conditions (qemicore_pw::dfpt::quadrupole, Royo and Stengel 2019), in the long-range term beside the dipoles";

/// Smallest quadrupole step, inverse Bohr: below it the response tolerance,
/// amplified by `1/h²` in the second difference, outweighs the quadrupole
/// term.
pub(crate) const MIN_QUADRUPOLE_STEP: f64 = 1e-3;

/// Largest quadrupole step, inverse Bohr: `2h` (with the extrapolation)
/// then stays a small fraction of the zone of an ordinary crystal, where
/// the `O(q⁴)` remainder of the long-wave expansion is still small beside
/// the quadrupole term.
pub(crate) const MAX_QUADRUPOLE_STEP: f64 = 0.1;

/// Finite-`q` responses the quadrupoles of `atoms` atoms cost: three
/// diagonal and six off-diagonal directions, each at `h` and, with the
/// extrapolation, `2h`, for each of the `3 atoms` displacements.
pub(crate) fn quadrupole_responses(atoms: usize, richardson: bool) -> usize {
    9 * if richardson { 2 } else { 1 } * 3 * atoms
}

/// Why the mesh, density of states and thermodynamics of a polar crystal are
/// absent.
pub(crate) const MESH_OMITTED: &str = "the crystal is treated as polar (more than one element): the force constants hold the short-ranged part only, and a mesh, density of states or thermodynamics taken from them would miss the dipole-dipole term entirely; only the zone-centre modes and the dispersion restore it";

/// Whether a resolved phonon block asks for DFPT.
pub(crate) fn requested(block: &CellPhononSpec) -> bool {
    block.method.as_deref() == Some(super::super::dfpt::DFPT)
}

/// Validate a DFPT phonon block and write its canonical spelling.
///
/// # Errors
/// `UNSUPPORTED` for a ground state the response does not treat;
/// `INVALID_INPUT` naming a finite-displacement member, a missing or
/// out-of-range grid, and the shared members' errors.
pub(super) fn resolve(resolved: &mut Resolved, block: &CellPhononSpec) -> Result<()> {
    super::super::dfpt::admit(
        resolved,
        "phonons at finite wave vector (cell.phonons.method = \"dfpt\")",
    )?;
    for (member, present) in [
        ("supercell", block.supercell != [0; 3]),
        ("step_bohr", block.step_bohr.is_some()),
        ("symmetry", block.symmetry.is_some()),
        ("sound_directions", block.sound_directions.is_some()),
        ("born", block.born.is_some()),
        ("born_charges", block.born_charges.is_some()),
        ("epsilon_infinity", block.epsilon_infinity.is_some()),
        ("nac_directions", block.nac_directions.is_some()),
    ] {
        if present {
            return Err(invalid(
                &format!("cell.phonons.{member}"),
                "read by finite displacement; with method = \"dfpt\" the force constants come from the dynamical matrices on cell.phonons.q_grid, and the Born charges and ε∞ of a polar crystal from the zone-centre field response the job computes. Remove it",
            ));
        }
    }
    let Some(grid) = block.q_grid else {
        return Err(invalid(
            "cell.phonons.q_grid",
            "method = \"dfpt\" needs the commensurate wave-vector grid [n1, n2, n3]; none is assumed",
        ));
    };
    let points = grid.iter().map(|n| u64::from(*n)).product::<u64>();
    if grid.contains(&0)
        || grid
            .iter()
            .any(|n| i32::try_from(*n).map_or(true, |n| n > limits::MAX_ENTRY))
        || points > u64::from(MAX_Q_POINTS)
    {
        return Err(invalid(
            "cell.phonons.q_grid",
            &format!(
                "each division at least 1 and at most {}, and at most {MAX_Q_POINTS} wave vectors in all",
                limits::MAX_ENTRY
            ),
        ));
    }
    super::check_mesh(block)?;
    let temperatures = super::temperatures_and_path(block)?;
    super::check_masses(block)?;
    let quadrupoles = block
        .quadrupoles
        .as_ref()
        .map(resolve_quadrupoles)
        .transpose()?;
    let canonical = CellPhononSpec {
        supercell: [0; 3],
        mesh: block.mesh,
        broadening_ha: block.broadening_ha,
        step_bohr: None,
        acoustic_sum_rule: Some(block.acoustic_sum_rule.unwrap_or(true)),
        temperatures_k: Some(temperatures),
        path: block.path.clone(),
        sound_directions: None,
        masses_u: block.masses_u.clone(),
        symmetry: None,
        born: None,
        born_charges: None,
        epsilon_infinity: None,
        nac_directions: None,
        method: Some(super::super::dfpt::DFPT.to_owned()),
        q_grid: Some(grid),
        regression: None,
        invariance: None,
        convergence: None,
        qha: None,
        tdep: None,
        conductivity: None,
        quadrupoles,
    };
    resolved
        .spec
        .cell
        .as_mut()
        .expect("a resolved plane-wave job has a cell")
        .phonons = Some(canonical);
    Ok(())
}

/// The quadrupole block with every default spelled out.
fn resolve_quadrupoles(block: &CellPhononQuadrupolesSpec) -> Result<CellPhononQuadrupolesSpec> {
    let step = block.step_per_bohr.unwrap_or(quadrupole::STEP);
    if !(step.is_finite() && (MIN_QUADRUPOLE_STEP..=MAX_QUADRUPOLE_STEP).contains(&step)) {
        return Err(invalid(
            "cell.phonons.quadrupoles.step_per_bohr",
            &format!(
                "a step in the wave vector between {MIN_QUADRUPOLE_STEP} and {MAX_QUADRUPOLE_STEP} inverse Bohr: below it the response tolerance, amplified by 1/h^2, outweighs the quadrupole term; above it the long-wave expansion's remainder does; got {step:e}"
            ),
        ));
    }
    Ok(CellPhononQuadrupolesSpec {
        step_per_bohr: Some(step),
        richardson: Some(block.richardson.unwrap_or(true)),
    })
}

/// The library settings a resolved quadrupole block stands for.
fn quadrupole_settings(block: &CellPhononQuadrupolesSpec) -> quadrupole::Settings {
    quadrupole::Settings {
        step: block.step_per_bohr.unwrap_or(quadrupole::STEP),
        richardson: block.richardson.unwrap_or(true),
        response: qemicore_pw::dfpt::Settings::default(),
    }
}

/// The quadrupoles of `ground` and their record, the odd part's Born
/// charges compared with `charges` (the field response's, one tensor per
/// atom of the cell).
///
/// # Errors
/// Everything `quadrupole::run` refuses, and an incomplete tensor set.
pub(crate) fn quadrupoles(
    ctx: &Ctx,
    ground: &Ground,
    resolved: &Resolved,
    block: &CellPhononQuadrupolesSpec,
    charges: &non_analytic::Dielectric,
) -> Result<(reciprocal::Quadrupoles, DfptPhononQuadrupoles)> {
    let atoms = charges.born_charges.len();
    let report = quadrupole::run(
        ctx,
        ground,
        resolved.functional.as_ref(),
        &quadrupole::Request::all(atoms),
        &quadrupole_settings(block),
    )?;
    let tensors = report.tensors.clone().ok_or_else(|| QError::Internal {
        location: "plane_wave::phonons::dfpt::quadrupoles".into(),
        message:
            "every component of every displacement was requested, but the tensors are incomplete"
                .into(),
    })?;
    let step_errors = report.richardson.then(|| {
        let mut errors = vec![[[[0.0; 3]; 3]; 3]; atoms];
        for c in &report.components {
            let e = c.step_error.unwrap_or(0.0);
            errors[c.atom][c.gamma][c.delta][c.axis] = e;
            errors[c.atom][c.delta][c.gamma][c.axis] = e;
        }
        errors
    });
    let largest_step_error = report
        .components
        .iter()
        .filter_map(|c| c.step_error)
        .reduce(f64::max);
    let born_charge_deviation = report
        .born_charges
        .iter()
        .map(|c| (c.value - charges.born_charges[c.atom][c.gamma][c.axis]).abs())
        .fold(0.0, f64::max);
    let record = DfptPhononQuadrupoles {
        tensors: tensors.clone(),
        step_errors,
        largest_step_error,
        step_per_bohr: report.step,
        richardson: report.richardson,
        wave_vectors: report.wave_vectors.len(),
        responses: report.convergence.len(),
        max_density_residual: report
            .convergence
            .iter()
            .map(|c| c.density_residual)
            .fold(0.0, f64::max),
        born_charge_deviation,
        gap_ha: report.gap,
        state_residual_ha: report.state_residual,
        omitted: report.omitted,
    };
    Ok((reciprocal::Quadrupoles { tensors }, record))
}

/// The neutrality and tensor checks of the long-range term
/// (`reciprocal::run_with_quadrupoles` makes them through
/// `non_analytic::run_gamma` on placeholder force constants), with their
/// errors.
///
/// # Errors
/// What `non_analytic::run_gamma` refuses about the charges and the tensor.
fn check_charges(
    ctx: &Ctx,
    crystal: &Crystal,
    dielectric: &non_analytic::Dielectric,
) -> Result<()> {
    let primitive = super::primitive(crystal);
    let atoms = primitive.fractional.len();
    non_analytic::run_gamma(
        ctx,
        &non_analytic::GammaForceConstants {
            lattice: primitive.lattice,
            masses: vec![1.0; atoms],
            matrix: vec![0.0; 9 * atoms * atoms],
        },
        dielectric,
        [0.0, 0.0, 1.0],
        &non_analytic::Settings::default(),
    )
    .map(|_| ())
}

/// Whether the crystal is treated as polar: more than one element.
pub(crate) fn polar(crystal: &Crystal) -> bool {
    let mut elements: Vec<u32> = crystal.sites().iter().map(|s| s.z).collect();
    elements.sort_unstable();
    elements.dedup();
    elements.len() > 1
}

/// The phonons of `crystal` from its ground state by DFPT on the grid, with
/// the dipole–dipole term of `charges` when given.
///
/// # Errors
/// Everything `phonon::on_grid` and `reciprocal::run` refuse — a closed gap,
/// unconverged responses, samples too far from Hermitian — the masses'
/// refusals, and cancellation.
#[allow(clippy::too_many_lines)] // The grid, the transform, then one line per member of the record.
pub(crate) fn run(
    ctx: &Ctx,
    ground: &Ground,
    crystal: &Crystal,
    resolved: &Resolved,
    block: &CellPhononSpec,
    charges: Option<non_analytic::Dielectric>,
) -> Result<DfptPhononResult> {
    let grid = block.q_grid.ok_or_else(|| QError::Internal {
        location: "plane_wave::phonons::dfpt".into(),
        message: "a DFPT phonon job was resolved without its grid".into(),
    })?;
    let (masses, masses_source) = super::masses(crystal, block)?;
    // Charges the long-range term would refuse are refused before the
    // quadrupoles (54 responses per atom) and the grid are paid for: the
    // check the transform makes, made first, with its error.
    if block.quadrupoles.is_some()
        && let Some(dielectric) = &charges
    {
        check_charges(ctx, crystal, dielectric)?;
    }
    let matrices = phonon::on_grid(
        ctx,
        ground,
        resolved.functional.as_ref(),
        grid,
        &qemicore_pw::dfpt::Settings::default(),
    )?;
    let mut samples = Vec::with_capacity(matrices.len());
    for d in &matrices {
        let matrix = d.matrix.clone().ok_or_else(|| QError::Internal {
            location: "plane_wave::phonons::dfpt".into(),
            message: format!("the grid matrix at q = {:?} is incomplete", d.q),
        })?;
        samples.push(reciprocal::Sample { q: d.q, matrix });
    }
    // The quadrupoles of the same ground state, when asked; resolution and
    // admission refused them on a cell without charges.
    let multipoles = match (&block.quadrupoles, &charges) {
        (None, _) => None,
        (Some(asked), Some(dielectric)) => {
            Some(quadrupoles(ctx, ground, resolved, asked, dielectric)?)
        }
        (Some(_), None) => {
            return Err(QError::Internal {
                location: "plane_wave::phonons::dfpt".into(),
                message: "quadrupoles reached a crystal without Born charges".into(),
            });
        }
    };
    let settings = reciprocal::Settings {
        grid,
        correct_acoustic_sum: block.acoustic_sum_rule.unwrap_or(true),
        dielectric: charges,
        neutrality: non_analytic::Settings::default(),
    };
    let interpolation = reciprocal::run_with_quadrupoles(
        ctx,
        &super::primitive(crystal),
        &masses,
        &samples,
        &settings,
        multipoles.as_ref().map(|(q, _)| q),
    )?;
    let fc = &interpolation.force_constants;
    let gamma = reciprocal::solve(ctx, &interpolation, [0.0; 3], None)?;
    let dispersion = block
        .path
        .as_ref()
        .map(|p| reciprocal::along(ctx, &interpolation, &super::path(p)))
        .transpose()?;
    let mut warnings: Vec<String> = fc.truncation.warning().into_iter().collect();
    let (mesh_block, dos_block, dos_omitted, thermodynamics, mesh_omitted) = if interpolation
        .dipoles
        .is_some()
    {
        (None, None, None, None, Some(MESH_OMITTED.to_owned()))
    } else {
        let sampled = mesh::sample(ctx, fc, block.mesh.map(|n| n as usize))?;
        let density = dos::broaden(ctx, &sampled, block.broadening_ha)?;
        let temperatures = block.temperatures_k.clone().unwrap_or_default();
        let functions = thermo::harmonic(ctx, &sampled, &temperatures, thermo::ZERO_WAVENUMBER)?;
        if let Some(error) = functions.unstable() {
            warnings.push(format!(
                    "{error}; they are excluded from the thermodynamic functions, which are those of the remaining modes"
                ));
        }
        let (dos_block, dos_omitted) = super::dos_record(&density);
        (
            Some(super::mesh_record(&sampled)),
            dos_block,
            dos_omitted,
            Some(super::thermo_record(&functions)),
            None,
        )
    };
    let mut omitted = interpolation.omitted.clone();
    for entry in phonon::OMITTED {
        if !omitted.iter().any(|o| o == entry) {
            omitted.push(entry.to_owned());
        }
    }
    Ok(DfptPhononResult {
        theory: if multipoles.is_some() {
            format!("{THEORY}{QUADRUPOLE_THEORY}")
        } else {
            THEORY.into()
        },
        q_grid: grid,
        points: matrices
            .iter()
            .map(|d| DfptPhononPoint {
                q: d.q,
                time_reversed: d.time_reversed,
                commensurate: d.commensurate,
                hermitian_defect: d.hermitian_defect,
                acoustic_defect: d.acoustic_defect,
                gap_ha: d.gap,
                state_residual_ha: d.state_residual,
            })
            .collect(),
        masses_u: masses,
        masses_source,
        force_constants: super::force_constant_record(fc),
        hermitian_defect: interpolation.hermitian_defect,
        time_reversal_defect: interpolation.time_reversal_defect,
        imaginary_residual: interpolation.imaginary_residual,
        dipoles: interpolation.dipoles.as_ref().map(|d| DfptPhononDipoles {
            born_charges: d.born_charges.clone(),
            epsilon_infinity: d.epsilon_infinity,
            neutrality_defect: d.neutrality_defect,
            neutrality_correction: d.neutrality_correction,
            splitting_per_bohr: d.splitting,
        }),
        quadrupoles: multipoles.map(|(_, record)| record),
        gamma: super::modes(&gamma),
        dispersion: dispersion.as_ref().map(super::dispersion_record),
        mesh: mesh_block,
        dos: dos_block,
        dos_omitted,
        thermodynamics,
        mesh_omitted,
        warnings,
        omitted,
    })
}

#[cfg(test)]
mod tests {
    use qemicore_common::schema::job::JobSpec;
    use qemicore_opt::phonons::{non_analytic::Dielectric, reciprocal};
    use qemicore_pw::dfpt::{phonon, quadrupole};

    use super::run;

    /// AlP (zinc blende) at a = 10.3 Bohr on the single k point L, the
    /// DFPT phonon block with the quadrupoles of `quadrupoles` when given.
    fn job(quadrupoles: Option<serde_json::Value>) -> JobSpec {
        let geometry = "AlP\n0.529177210903\n0 5.15 5.15\n5.15 0 5.15\n5.15 5.15 0\nAl P\n1 1\nDirect\n0 0 0\n0.25 0.25 0.25\n";
        let mut phonons = serde_json::json!({"method": "dfpt", "q_grid": [1, 1, 1],
            "mesh": [2, 2, 2], "broadening_ha": 1e-4,
            "path": {"vertices": [{"label": "G", "q": [0.0, 0.0, 0.0]},
                {"label": "X", "q": [0.5, 0.0, 0.5]}], "intervals": 2}});
        if let Some(q) = quadrupoles {
            phonons["quadrupoles"] = q;
        }
        let document = serde_json::json!({
            "mol": {"geom": geometry, "format": "poscar"},
            "method": {"method": "PW-DFT", "functional": "PBE"},
            "cell": {"periodic": [true, true, true], "phonons": phonons, "plane_wave": {
                "cutoff_ha": 2.5, "kmesh": {"divisions": [1, 1, 1], "half_shift": [true, true, true]},
                "allow_low_cutoff": true, "extra_bands": 1, "energy_tolerance_ha": 1e-9,
                "density_tolerance": 1e-7
            }},
            "task": {"prop": "phonons"}
        });
        JobSpec::from_json(&document.to_string()).expect("a job")
    }

    fn diagonal(x: f64) -> [[f64; 3]; 3] {
        [[x, 0.0, 0.0], [0.0, x, 0.0], [0.0, 0.0, x]]
    }

    /// The job's quadrupole stage is `quadrupole::run` and
    /// `reciprocal::run_with_quadrupoles` called directly, to the bit. The
    /// computed charges of any affordable mesh are refused by the long-range
    /// term's neutrality check (a sum of several e at one k point), so the
    /// stage is driven with neutral charges of the right sign; what it
    /// checks is the wiring — the request, the settings, the record and the
    /// interpolation — not the charges. Without the extrapolation: 54
    /// finite-q responses at one k point.
    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one job, the direct calls and the comparison, read top to bottom"
    )]
    #[ignore = "about three minutes in a debug build (195 s, 2026-11-09): an AlP ground state, its grid and 54 finite-q responses; run with --ignored"]
    fn the_quadrupole_stage_is_the_library_called_directly() {
        let ctx = qemicore_common::ctx::Ctx::new();
        let spec = job(Some(serde_json::json!({"richardson": false})));
        let resolved = crate::periodic::plane_wave::resolved(&spec).expect("resolved");
        let (crystal, _) = crate::periodic::load(&ctx, &resolved.spec).expect("a crystal");
        let functional = resolved.functional.as_ref();
        let ground =
            qemicore_pw::scf::run(&ctx, &crystal, functional, &resolved.settings).expect("ground");
        let block = super::super::block(&resolved).expect("phonons");
        let asked = block.quadrupoles.clone().expect("written back");
        assert_eq!(asked.step_per_bohr, Some(quadrupole::STEP));
        assert_eq!(asked.richardson, Some(false));
        let charges = Dielectric {
            born_charges: vec![diagonal(2.0), diagonal(-2.0)],
            epsilon_infinity: diagonal(8.0),
        };
        let got = run(
            &ctx,
            &ground,
            &crystal,
            &resolved,
            block,
            Some(charges.clone()),
        )
        .expect("the DFPT phonons");
        let record = got.quadrupoles.as_ref().expect("the quadrupole record");

        let report = quadrupole::run(
            &ctx,
            &ground,
            functional,
            &quadrupole::Request::all(2),
            &quadrupole::Settings {
                step: quadrupole::STEP,
                richardson: false,
                response: qemicore_pw::dfpt::Settings::default(),
            },
        )
        .expect("quadrupoles");
        let tensors = report.tensors.clone().expect("complete");
        let bits = |t: &[[[[f64; 3]; 3]; 3]]| -> Vec<u64> {
            t.iter()
                .flatten()
                .flatten()
                .flatten()
                .map(|x| x.to_bits())
                .collect()
        };
        assert_eq!(bits(&record.tensors), bits(&tensors));
        assert!(record.step_errors.is_none() && record.largest_step_error.is_none());
        assert!(!record.richardson);
        assert_eq!(record.wave_vectors, 9);
        assert_eq!(record.responses, 54);
        assert_eq!(record.responses, report.convergence.len());
        assert_eq!(record.gap_ha.to_bits(), report.gap.to_bits());
        let deviation = report
            .born_charges
            .iter()
            .map(|c| (c.value - charges.born_charges[c.atom][c.gamma][c.axis]).abs())
            .fold(0.0, f64::max);
        assert_eq!(record.born_charge_deviation.to_bits(), deviation.to_bits());

        let grid = phonon::on_grid(
            &ctx,
            &ground,
            functional,
            [1, 1, 1],
            &qemicore_pw::dfpt::Settings::default(),
        )
        .expect("grid");
        let samples: Vec<reciprocal::Sample> = grid
            .iter()
            .map(|d| reciprocal::Sample {
                q: d.q,
                matrix: d.matrix.clone().expect("complete"),
            })
            .collect();
        let settings = reciprocal::Settings {
            grid: [1, 1, 1],
            correct_acoustic_sum: true,
            dielectric: Some(charges.clone()),
            neutrality: qemicore_opt::phonons::non_analytic::Settings::default(),
        };
        let interpolation = reciprocal::run_with_quadrupoles(
            &ctx,
            &super::super::primitive(&crystal),
            &got.masses_u,
            &samples,
            &settings,
            Some(&reciprocal::Quadrupoles { tensors }),
        )
        .expect("interpolation");
        let path = super::super::path(block.path.as_ref().expect("a path"));
        let direct = reciprocal::along(&ctx, &interpolation, &path).expect("dispersion");
        let dispersion = got.dispersion.as_ref().expect("a dispersion");
        assert_eq!(
            dispersion
                .frequencies_ha
                .iter()
                .flatten()
                .map(|w| w.to_bits())
                .collect::<Vec<_>>(),
            direct
                .frequencies
                .iter()
                .flatten()
                .map(|w| w.to_bits())
                .collect::<Vec<_>>()
        );
        assert!(got.theory.ends_with(super::QUADRUPOLE_THEORY));

        // Without the block: the dipole term alone, another dispersion off Γ.
        let plain = job(None);
        let resolved = crate::periodic::plane_wave::resolved(&plain).expect("resolved");
        let block = super::super::block(&resolved).expect("phonons");
        let without = run(&ctx, &ground, &crystal, &resolved, block, Some(charges))
            .expect("the DFPT phonons");
        assert!(without.quadrupoles.is_none());
        assert_eq!(without.theory, super::THEORY);
        assert_ne!(
            without
                .dispersion
                .as_ref()
                .expect("a dispersion")
                .frequencies_ha,
            dispersion.frequencies_ha
        );
        println!(
            "AlP (one k point) Q^xy_z: Al {:.4}, P {:.4} e·Bohr",
            record.tensors[0][0][1][2], record.tensors[1][0][1][2]
        );
    }
}

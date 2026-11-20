//! Shape/finite/source checks and a bounded payload binding; audit recomputes.
use super::{
    CONVENTION, CalcResult, Ctx, InteractionInfo, InteractionProperties,
    InteractionPropertyFailure, JobSpec, Properties, QError, Reservation, Severity, WARNING,
    report_hash,
};

const NAMES: [&str; 15] = [
    "mulliken",
    "lowdin",
    "spin",
    "dipole",
    "quadrupole",
    "octupole",
    "hexadecapole",
    "esp",
    "resp",
    "becke",
    "bader",
    "localized",
    "hirshfeld",
    "cm5",
    "hirshfeld-i",
];

pub(in crate::interaction) fn current(
    ctx: &Ctx,
    result: &CalcResult,
    spec: &JobSpec,
    source: &InteractionInfo,
) -> bool {
    let (Some(binding), Some(props)) = (&source.properties, &result.props) else {
        return false;
    };
    let reference = if spec.method.method == "ROHF" {
        "rohf"
    } else if spec.method.method == "UHF" || spec.mol.mult != 1 {
        "unrestricted"
    } else {
        "restricted"
    };
    let mut model = super::stockholder::model(&spec.task);
    if spec.task.localize.is_some() {
        model.push_str(super::localization::LIMITS);
    }
    if binding.convention != CONVENTION
        || binding.model != model
        || binding.reference != reference
        || !(1..=128).contains(&binding.atoms)
        || binding.failures.len() > NAMES.len()
        || [
            &binding.request_hash,
            &binding.density_hash,
            &binding.report_hash,
        ]
        .iter()
        .any(|s| s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()))
        || !spec
            .content_hash()
            .is_ok_and(|h| h.to_string() == binding.request_hash)
        || !valid(props, binding)
    {
        return false;
    }
    let Ok(_scratch) = Reservation::new(ctx, 32 << 20) else {
        return false;
    };
    let Ok(mol) = crate::settings::molecule_of(spec) else {
        return false;
    };
    if mol.len() != binding.atoms
        || !origins(props, &mol)
        || !super::charges::current(
            ctx,
            props,
            &spec.task,
            &mol,
            &spec.method.basis,
            &binding.failures,
        )
        || !super::partitions::current(ctx, result, spec, &mol, &binding.failures)
        || !super::stockholder::current(props, &spec.task, &mol, &binding.failures)
        || !super::ionic::current(result, spec, &mol, &binding.failures)
        || !super::localization::current(props, binding, spec, &mol)
    {
        return false;
    }
    if !report_hash(ctx, source, binding, props).is_ok_and(|h| h == binding.report_hash) {
        return false;
    }
    // The typed digest is bounded before formatting native errors for warnings.
    result.warnings.iter().filter(|w| w.code == WARNING).count() == binding.failures.len()
        && binding.failures.iter().all(|f| {
            result.warnings.iter().any(|w| {
                w.code == WARNING
                    && w.severity == Severity::Warning
                    && w.stage == "properties/reference"
                    && w.message
                        == format!(
                            "Retained SCF-reference {} is unavailable: {}",
                            f.property, f.error
                        )
            })
        })
}

fn origins(props: &Properties, mol: &qemicore_mol::Molecule) -> bool {
    let charge: f64 = mol.atoms.iter().map(|a| f64::from(a.z)).sum();
    let mut raw = [0.0; 3];
    let mut weighted = [0.0; 3];
    for a in &mol.atoms {
        let r = [a.position.x, a.position.y, a.position.z];
        for k in 0..3 {
            raw[k] += f64::from(a.z) * r[k];
            weighted[k] += (f64::from(a.z) / charge) * r[k];
        }
    }
    let ordinary = raw.map(|v| v / charge.max(f64::MIN_POSITIVE));
    let same = |a: [f64; 3], b: [f64; 3]| {
        a.into_iter()
            .zip(b)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    };
    props
        .dipole
        .as_ref()
        .is_none_or(|v| same(v.origin_bohr, ordinary))
        && props
            .quadrupole
            .as_ref()
            .is_none_or(|v| same(v.origin_bohr, ordinary))
        && props
            .octupole
            .as_ref()
            .is_none_or(|v| same(v.origin_bohr, ordinary))
        && props
            .hexadecapole
            .as_ref()
            .is_none_or(|v| same(v.origin_bohr, weighted))
}

fn finite(values: impl IntoIterator<Item = f64>) -> bool {
    values.into_iter().all(f64::is_finite)
}

fn fields(p: &Properties) -> [bool; 7] {
    [
        finite(p.mulliken.iter().copied()),
        finite(p.lowdin.iter().copied()),
        p.spin.as_ref().is_none_or(|v| finite(v.iter().copied())),
        p.dipole.as_ref().is_none_or(|v| {
            finite(v.au)
                && finite(v.debye)
                && v.magnitude_debye.is_finite()
                && v.magnitude_debye >= 0.
                && finite(v.origin_bohr)
        }),
        p.quadrupole.as_ref().is_none_or(|v| {
            finite(v.au.into_iter().flatten())
                && finite(v.debye_angstrom.into_iter().flatten())
                && finite(v.origin_bohr)
        }),
        p.octupole.as_ref().is_none_or(|v| {
            finite(v.au.into_iter().flatten().flatten())
                && finite(v.debye_angstrom_squared.into_iter().flatten().flatten())
                && finite(v.origin_bohr)
        }),
        p.hexadecapole.as_ref().is_none_or(|v| {
            finite(v.au.into_iter().flatten().flatten().flatten())
                && finite(
                    v.debye_angstrom_cubed
                        .into_iter()
                        .flatten()
                        .flatten()
                        .flatten(),
                )
                && finite(v.origin_bohr)
        }),
    ]
}

pub(super) fn sanitize(props: &mut Properties, failures: &mut Vec<InteractionPropertyFailure>) {
    for (i, good) in fields(props).into_iter().enumerate() {
        if good {
            continue;
        }
        match i {
            0 => props.mulliken.clear(),
            1 => props.lowdin.clear(),
            2 => props.spin = None,
            3 => props.dipole = None,
            4 => props.quadrupole = None,
            5 => props.octupole = None,
            6 => props.hexadecapole = None,
            _ => unreachable!(),
        }
        failures.push(InteractionPropertyFailure {
            property: NAMES[i].into(),
            error: QError::Numeric {
                operation: "retained reference properties".into(),
                message: "nonfinite native diagnostic or unit conversion".into(),
            },
        });
    }
}

fn valid(p: &Properties, binding: &InteractionProperties) -> bool {
    let mut failed = [false; NAMES.len()];
    for f in &binding.failures {
        let Some(i) = NAMES.iter().position(|n| *n == f.property) else {
            return false;
        };
        if failed[i]
            || matches!(
                f.error,
                QError::Cancelled { .. } | QError::MemoryExceeded { .. }
            )
        {
            return false;
        }
        failed[i] = true;
    }
    let n = binding.atoms;
    fields(p).into_iter().all(|v| v)
        && p.mulliken.len() == if failed[0] { 0 } else { n }
        && p.lowdin.len() == if failed[1] { 0 } else { n }
        && if binding.reference == "restricted" {
            p.spin.is_none() && !failed[2]
        } else {
            p.spin.as_ref().is_some_and(|v| v.len() == n) != failed[2]
                && p.spin.as_ref().is_none_or(|v| v.len() == n)
        }
        && p.dipole.is_some() != failed[3]
        && p.quadrupole.is_some() != failed[4]
        && p.octupole.is_some() != failed[5]
        && p.hexadecapole.is_some() != failed[6]
        && p.bond_orders.is_none()
        && p.multipoles.is_none()
        && p.irreps.is_none()
}

//! Analytic nuclear-gradient output, provenance and structural cache guards.
use qemicore_common::{
    QError, Result,
    error::{Severity, Warning},
    schema::{
        result::{CalcResult, GradientBlock},
        x2c::X2cGradient,
    },
};
use qemicore_scf::x2c::gradient::{CONVENTION, Gradient};

const INTERPRETATION: &str = "analytic-stationary-energy-derivative";
const WARNING: &str = "X2C_GRADIENT_ACCURACY_UNVALIDATED";
const OMISSION: &str = "Native stationary X2C HF gradient includes one-electron decoupling and Pulay response with fixed contractions/nuclear radii and ordinary two-electron derivatives; no spin-orbit/two-electron picture change, physical gradient error bound or SCF stability certificate. The energy budget does not bound the gradient.";
const KS_OMISSION: &str = "Native stationary X2C KS gradient includes one-electron decoupling, scaled exact exchange, auxiliary-AO-density XC basis/grid response and KS Pulay terms with fixed contractions/nuclear radii; no density/XC, spin-orbit or two-electron picture change, physical gradient error bound or SCF stability certificate. Grid membership and the stationary branch must remain smooth. The energy budget does not bound the gradient.";

fn profile(result: &CalcResult) -> (&'static str, &'static str) {
    if result.x2c.as_ref().is_some_and(|x| x.ks.is_some()) {
        (qemicore_scf::x2c::gradient::KS_CONVENTION, KS_OMISSION)
    } else {
        (CONVENTION, OMISSION)
    }
}

pub(super) fn record(result: &mut CalcResult, got: Gradient) -> Result<()> {
    let (convention, omission) = profile(result);
    let (max_component, net) = summaries(&got.components);
    if !max_component.is_finite() || net.iter().any(|x| !x.is_finite()) {
        return Err(QError::Numeric {
            operation: "X2C gradient summaries".into(),
            message: "nonfinite gradient summary; no gradient recorded".into(),
        });
    }
    result.gradient = Some(GradientBlock {
        charges: None,
        learned: None,
        retained: None,
        components: got.components,
        method: "analytic".into(),
        step: None,
        max_component,
        net,
    });
    result
        .x2c
        .as_mut()
        .expect("X2C reference diagnostics recorded")
        .gradient = Some(X2cGradient {
        convention: convention.into(),
        interpretation: INTERPRETATION.into(),
        energy_consistency: got.energy_consistency,
        metric_residual: got.metric_residual,
    });
    result.unc.omitted.push(omission.into());
    result.warnings.push(Warning {
        code: WARNING.into(),
        severity: Severity::Warning,
        stage: "x2c_gradient".into(),
        message: omission.into(),
    });
    Ok(())
}

fn summaries(components: &[[f64; 3]]) -> (f64, [f64; 3]) {
    let mut max = 0_f64;
    let mut net = [0.; 3];
    for g in components {
        for (sum, &x) in net.iter_mut().zip(g) {
            *sum += x;
            max = max.max(x.abs());
        }
    }
    (max, net)
}

pub(super) fn valid_result(result: &CalcResult, atoms: Option<usize>) -> bool {
    let (convention, omission) = profile(result);
    let meta = result.x2c.as_ref().and_then(|x| x.gradient.as_ref());
    let Some(atoms) = atoms else {
        return meta.is_none() && result.gradient.is_none();
    };
    let (Some(meta), Some(g)) = (meta, &result.gradient) else {
        return false;
    };
    let (max, net) = summaries(&g.components);
    meta.convention == convention
        && meta.interpretation == INTERPRETATION
        && meta.energy_consistency.is_finite()
        && (0. ..=1e-7).contains(&meta.energy_consistency)
        && meta.metric_residual.is_finite()
        && (0. ..=1e-7).contains(&meta.metric_residual)
        && g.method == "analytic"
        && g.step.is_none()
        && g.components.len() == atoms
        && g.components.iter().flatten().all(|x| x.is_finite())
        && g.max_component.to_bits() == max.to_bits()
        && g.net.iter().all(|x| x.is_finite())
        && g.net.map(f64::to_bits) == net.map(f64::to_bits)
        && result.unc.omitted.iter().any(|s| s == omission)
        && result
            .warnings
            .iter()
            .any(|w| w.code == WARNING && w.message == omission)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_common::{ctx::Ctx, schema::job::JobSpec};

    fn result(property: &str) -> CalcResult {
        let mut job=JobSpec::from_json(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"X2C-RHF","basis":"STO-3G"}}"#).unwrap();
        job.task.prop = property.into();
        crate::execute(&Ctx::new(), &job).unwrap()
    }

    #[test]
    fn nonfinite_gradient_channels_and_residuals_never_pass_cache_freshness() {
        let original = result("gradient");
        assert!(valid_result(&original, Some(2)));
        let edits: &[fn(&mut CalcResult)] = &[
            |r| r.gradient.as_mut().unwrap().components[0][0] = f64::NAN,
            |r| r.gradient.as_mut().unwrap().components[0][0] = f64::INFINITY,
            |r| r.gradient.as_mut().unwrap().net[0] = f64::INFINITY,
            |r| r.gradient.as_mut().unwrap().max_component = f64::NAN,
            |r| {
                r.x2c
                    .as_mut()
                    .unwrap()
                    .gradient
                    .as_mut()
                    .unwrap()
                    .energy_consistency = f64::NAN;
            },
            |r| {
                r.x2c
                    .as_mut()
                    .unwrap()
                    .gradient
                    .as_mut()
                    .unwrap()
                    .metric_residual = f64::INFINITY;
            },
        ];
        for edit in edits {
            let mut bad = original.clone();
            edit(&mut bad);
            assert!(!valid_result(&bad, Some(2)));
        }
        assert!(!valid_result(&original, None));
    }

    #[test]
    fn summary_overflow_is_refused_before_recording_any_gradient() {
        let mut r = result("energy");
        let error = record(
            &mut r,
            Gradient {
                components: vec![[f64::MAX, 0., 0.]; 2],
                energy_consistency: 0.,
                metric_residual: 0.,
            },
        )
        .unwrap_err();
        assert!(matches!(error, QError::Numeric { .. }));
        assert!(r.gradient.is_none() && r.x2c.unwrap().gradient.is_none());
    }
}

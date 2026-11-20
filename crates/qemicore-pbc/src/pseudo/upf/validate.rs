use super::super::{Array, Payload, Provenance, SCHEMA, invalid};
use super::{attr, integer, number};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_mol::element;

/// The upstream catalog's marker for a validation value it does not report.
pub(in crate::pseudo) const NOT_AVAILABLE: &str = "na";

pub(in crate::pseudo) fn provenance(p: &Provenance) -> Result<()> {
    for text in [
        &p.collection,
        &p.source_url,
        &p.retrieved,
        &p.license,
        &p.license_url,
        &p.license_evidence_url,
        &p.attribution,
    ] {
        if text.trim().is_empty() || text.len() > 4096 {
            return Err(invalid("missing or excessive provenance field"));
        }
    }
    hash(&p.source_hash)?;
    if p.citations.is_empty()
        || p.citations.len() > 16
        || p.citations
            .iter()
            .any(|s| s.trim().is_empty() || s.len() > 1024)
    {
        return Err(invalid("one to sixteen bounded citations required"));
    }
    let date = p.retrieved.as_bytes();
    if date.len() != 10
        || date[4] != b'-'
        || date[7] != b'-'
        || date
            .iter()
            .enumerate()
            .any(|(i, b)| i != 4 && i != 7 && !b.is_ascii_digit())
    {
        return Err(invalid("retrieval date must be YYYY-MM-DD"));
    }
    if let Some(v) = &p.validation {
        if v.source_url.is_empty() || v.source_url.len() > 4096 {
            return Err(invalid("invalid validation source"));
        }
        hash(&v.source_hash)?;
        // Upstream publishes "na" where no Delta was computed (the fully
        // relativistic table); any other text must be a nonnegative number.
        for delta in [&v.delta_mev, &v.delta1_mev] {
            if delta != NOT_AVAILABLE && number(delta)? < 0.0 {
                return Err(invalid("negative upstream Delta"));
            }
        }
        if let Some(g) = &v.gbrv_percent {
            number(g)?;
        }
        if v.cutoff_hints_ha
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.0)
            || v.cutoff_hints_ha.windows(2).any(|w| w[0] > w[1])
        {
            return Err(invalid(
                "cutoff hints must be positive and ordered, in Hartree",
            ));
        }
    }
    Ok(())
}

fn hash(text: &str) -> Result<()> {
    if text.len() != 64
        || !text
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(invalid("expected lowercase full BLAKE3 hash"));
    }
    Ok(())
}

pub(in crate::pseudo) fn validate(ctx: &Ctx, p: &Payload) -> Result<()> {
    ctx.check_cancelled()?;
    provenance(&p.provenance)?;
    if p.schema != SCHEMA {
        return Err(invalid("unsupported native schema/conventions"));
    }
    if p.info.is_empty() || p.info.len() > 1_048_576 {
        return Err(invalid("missing or excessive generation info"));
    }
    attributes(&p.header)?;
    attributes(&p.mesh_attributes)?;
    let h = &p.header;
    let spin_orbit = boolean(attr(h, "has_so")?)?;
    let consistent = match attr(h, "relativistic")? {
        "full" => spin_orbit,
        "scalar" | "nonrelativistic" => !spin_orbit,
        _ => false,
    };
    if attr(h, "pseudo_type")? != "NC" || !consistent {
        return Err(invalid(
            "only norm-conserving data supported: scalar/nonrelativistic without spin-orbit labels, or fully relativistic with them",
        ));
    }
    for flag in [
        "is_ultrasoft",
        "is_paw",
        "is_coulomb",
        "has_wfc",
        "has_gipaw",
    ] {
        if boolean(attr(h, flag)?)? {
            return Err(invalid(format!("unsupported pseudopotential flag {flag}")));
        }
    }
    let z = element::atomic_number(attr(h, "element")?)?;
    let charge = number(attr(h, "z_valence")?)?;
    if charge <= 0.0 || charge > f64::from(z) {
        return Err(invalid("invalid valence charge"));
    }
    if attr(h, "functional")?.is_empty() || attr(h, "generated")?.is_empty() {
        return Err(invalid("functional and generator required"));
    }
    let mesh = integer(h, "mesh_size")?;
    let projectors = integer(h, "number_of_proj")?;
    let orbitals = integer(h, "number_of_wfc")?;
    let lmax = integer(h, "l_max")?;
    if !(2..=65_536).contains(&mesh) || projectors > 64 || orbitals > 64 || lmax > 6 {
        return Err(invalid("unsupported mesh/channel limits"));
    }
    let local: i32 = attr(h, "l_local")?
        .parse()
        .map_err(|_| invalid("invalid local channel"))?;
    if !(-1..=6).contains(&local) {
        return Err(invalid("unsupported local channel"));
    }
    let core = boolean(attr(h, "core_correction")?)?;
    let labels = if spin_orbit { projectors + orbitals } else { 0 };
    let expected = 5 + projectors + orbitals + usize::from(core) + labels;
    if p.arrays.len() != expected {
        return Err(invalid("missing or unsupported physical arrays"));
    }
    let r = array(ctx, p, "PP_R", mesh)?;
    if r.values[0] < 0.0 || r.values.windows(2).any(|w| w[0] >= w[1]) {
        return Err(invalid(
            "radial mesh must be nonnegative and strictly increasing",
        ));
    }
    if array(ctx, p, "PP_RAB", mesh)?
        .values
        .iter()
        .any(|v| *v <= 0.0)
    {
        return Err(invalid("radial integration factors must be positive"));
    }
    array(ctx, p, "PP_LOCAL", mesh)?;
    array(ctx, p, "PP_RHOATOM", mesh)?;
    if core {
        array(ctx, p, "PP_NLCC", mesh)?;
    }
    validate_projectors(ctx, p, projectors, mesh, lmax, spin_orbit)?;
    validate_orbitals(ctx, p, orbitals, mesh, spin_orbit)?;
    ctx.check_cancelled()
}

fn validate_orbitals(
    ctx: &Ctx,
    p: &Payload,
    orbitals: usize,
    mesh: usize,
    spin_orbit: bool,
) -> Result<()> {
    for index in 1..=orbitals {
        let a = array(ctx, p, &format!("PP_CHI.{index}"), mesh)?;
        let l = integer(&a.attributes, "l")?;
        if integer(&a.attributes, "index")? != index
            || l > 6
            || number(attr(&a.attributes, "occupation")?)? < 0.0
        {
            return Err(invalid(
                "invalid pseudo-orbital index/angular momentum/occupation",
            ));
        }
        if spin_orbit {
            let label = relativistic_label(p, &format!("PP_RELWFC.{index}"), index)?;
            if integer(label, "lchi")? != l || integer(label, "nn")? == 0 {
                return Err(invalid(
                    "PP_RELWFC angular momentum/principal number mismatch",
                ));
            }
            twice_j(label, "jchi", l)?;
        }
    }
    Ok(())
}

// This is format validation, not a numerical residual test: changing even one
// coupling entry by symmetrization would change the imported operator.
#[allow(clippy::float_cmp)]
fn validate_projectors(
    ctx: &Ctx,
    p: &Payload,
    projectors: usize,
    mesh: usize,
    lmax: usize,
    spin_orbit: bool,
) -> Result<()> {
    let dij = array(ctx, p, "PP_DIJ", projectors * projectors)?;
    let mut angular = Vec::with_capacity(projectors);
    let mut total = Vec::with_capacity(projectors);
    for index in 1..=projectors {
        let a = array(ctx, p, &format!("PP_BETA.{index}"), mesh)?;
        if integer(&a.attributes, "index")? != index {
            return Err(invalid("projector index mismatch"));
        }
        let l = integer(&a.attributes, "angular_momentum")?;
        if l > lmax {
            return Err(invalid("projector angular momentum exceeds l_max"));
        }
        if let Some(cutoff) = a.attributes.get("cutoff_radius_index") {
            let cutoff: usize = cutoff
                .trim()
                .parse()
                .map_err(|_| invalid("invalid cutoff index"))?;
            if cutoff == 0 || cutoff > mesh {
                return Err(invalid("cutoff index outside mesh"));
            }
        }
        angular.push(l);
        total.push(if spin_orbit {
            let label = relativistic_label(p, &format!("PP_RELBETA.{index}"), index)?;
            if integer(label, "lll")? != l {
                return Err(invalid("PP_RELBETA angular momentum mismatch"));
            }
            twice_j(label, "jjj", l)?
        } else {
            0
        });
    }
    for i in 0..projectors {
        ctx.check_cancelled()?;
        for j in 0..projectors {
            let a = dij.values[i * projectors + j];
            let b = dij.values[j * projectors + i];
            // Do not symmetrize, discard off-diagonal data or require positive D.
            let other_block = angular[i] != angular[j] || total[i] != total[j];
            if a != b || (other_block && a != 0.0) {
                return Err(invalid(
                    "D matrix must be symmetric and block diagonal in l (and in j when fully relativistic)",
                ));
            }
        }
    }
    ctx.check_cancelled()
}

/// A sample-free spin-orbit label with the expected index.
fn relativistic_label<'a>(
    p: &'a Payload,
    key: &str,
    index: usize,
) -> Result<&'a std::collections::BTreeMap<String, String>> {
    let a = p
        .arrays
        .get(key)
        .ok_or_else(|| invalid(format!("missing {key}")))?;
    attributes(&a.attributes)?;
    if !a.values.is_empty() || integer(&a.attributes, "index")? != index {
        return Err(invalid(format!(
            "{key} must be an attribute-only label with its index"
        )));
    }
    Ok(&a.attributes)
}

/// `2j` from a half-integer attribute, which must be `l ± 1/2` and positive.
fn twice_j(
    attrs: &std::collections::BTreeMap<String, String>,
    key: &str,
    l: usize,
) -> Result<usize> {
    let j = number(attr(attrs, key)?)?;
    let twice = 2.0 * j;
    #[allow(clippy::cast_precision_loss)] // l <= 6.
    let ok = twice > 0.0
        && (twice.round() - twice).abs() < 1e-9
        && ((twice - (2 * l + 1) as f64).abs() < 1e-9
            || (twice - (2 * l) as f64 + 1.0).abs() < 1e-9);
    if !ok {
        return Err(invalid(format!(
            "{key} must be l + 1/2 or l - 1/2 and positive"
        )));
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    // Checked positive and integral.
    Ok(twice.round() as usize)
}

fn boolean(value: &str) -> Result<bool> {
    match value {
        "T" | "true" | ".true." => Ok(true),
        "F" | "false" | ".false." => Ok(false),
        _ => Err(invalid("invalid UPF boolean")),
    }
}

fn attributes(attrs: &std::collections::BTreeMap<String, String>) -> Result<()> {
    if attrs.len() > 64 || attrs.iter().any(|(k, v)| k.len() > 128 || v.len() > 16_384) {
        return Err(invalid("attribute limits exceeded"));
    }
    Ok(())
}

fn array<'a>(ctx: &Ctx, p: &'a Payload, key: &str, size: usize) -> Result<&'a Array> {
    let a = p
        .arrays
        .get(key)
        .ok_or_else(|| invalid(format!("missing {key}")))?;
    attributes(&a.attributes)?;
    if a.values.len() != size
        || integer(&a.attributes, "size")? != size
        || attr(&a.attributes, "type")? != "real"
    {
        return Err(invalid(format!("{key} array shape/type mismatch")));
    }
    for chunk in a.values.chunks(256) {
        ctx.check_cancelled()?;
        if chunk.iter().any(|v| !v.is_finite()) {
            return Err(invalid("nonfinite physical array"));
        }
    }
    Ok(a)
}

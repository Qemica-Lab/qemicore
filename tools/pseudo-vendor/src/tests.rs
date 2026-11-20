use super::*;
use qemicore_pbc::pseudo::library;
use std::path::PathBuf;

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let time = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "qemicore-pseudo-vendor-{}-{time}-{id}",
            std::process::id()
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn path(&self, file: &str) -> String {
        self.0.join(file).to_str().unwrap().into()
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn args(input: &[&str]) -> Vec<String> {
    input.iter().map(|s| (*s).into()).collect()
}

fn fixture() -> String {
    let a = |name, size, attrs, values| {
        format!("<{name} type='real' size='{size}' {attrs}>{values}</{name}>")
    };
    format!(
        "<UPF version='2.0.1'><PP_INFO>synthetic test</PP_INFO><PP_HEADER generated='test' element='H' pseudo_type='NC' relativistic='scalar' is_ultrasoft='F' is_paw='F' is_coulomb='F' has_so='F' has_wfc='F' has_gipaw='F' core_correction='F' functional='PBE' z_valence='1' l_max='0' l_local='-1' mesh_size='2' number_of_proj='1' number_of_wfc='0'/><PP_MESH>{}{}</PP_MESH>{}<PP_NONLOCAL>{}{}</PP_NONLOCAL><PP_PSWFC/>{}</UPF>",
        a("PP_R", 2, "", "0 1"),
        a("PP_RAB", 2, "", "1 1"),
        a("PP_LOCAL", 2, "", "-4 -2"),
        a("PP_BETA.1", 2, "index='1' angular_momentum='0'", "0 1"),
        a("PP_DIJ", 1, "", "-2"),
        a("PP_RHOATOM", 2, "", "0 1")
    )
}

#[test]
fn import_verify_manifest_and_no_overwrite() {
    let temp = Temp::new();
    let ctx = Ctx::new();
    let source = fixture();
    let loaded = library::load(&ctx, library::COLLECTION, "H").unwrap();
    let mut provenance = loaded.document().payload.provenance.clone();
    provenance.collection = "synthetic-test".into();
    provenance.source_url = "https://example.invalid/synthetic.upf".into();
    provenance.source_hash = source_hash(&ctx, &source).unwrap();
    provenance.validation = None;
    let input = temp.path("input.upf");
    let prov = temp.path("source.json");
    let out = temp.path("output.qpp");
    let manifest = temp.path("manifest.json");
    write_new(&input, &source).unwrap();
    write_new(&prov, &serde_json::to_string(&provenance).unwrap()).unwrap();
    let import = args(&["import", &input, "--provenance", &prov, "--out", &out]);
    let hash = run(&import).unwrap();
    let before = std::fs::read(&out).unwrap();
    assert!(run(&import).is_err());
    assert_eq!(std::fs::read(&out).unwrap(), before);
    assert!(run(&args(&["verify", &out])).unwrap().contains(&hash));
    assert!(
        run(&args(&["hash", &input]))
            .unwrap()
            .contains(&provenance.source_hash)
    );
    run(&args(&["manifest", &out, "--out", &manifest])).unwrap();
    let m: serde_json::Value = serde_json::from_str(&read(&manifest, MAX_BYTES).unwrap()).unwrap();
    assert_eq!(m["elements"]["H"]["recorded_hash"], hash);
    assert!(
        run(&args(&[
            "manifest",
            &out,
            &out,
            "--out",
            &temp.path("duplicates.json")
        ]))
        .is_err()
    );
    assert!(!std::path::Path::new(&temp.path("duplicates.json")).exists());
}

#[test]
fn refuses_missing_arguments_and_invalid_files() {
    assert!(run(&[]).is_err());
    assert!(run(&args(&["import", "file"])).is_err());
    assert!(run(&args(&["download", "url"])).is_err());
    let temp = Temp::new();
    let path = temp.path("invalid.qpp");
    write_new(&path, "{}").unwrap();
    assert!(run(&args(&["verify", &path])).is_err());
    assert!(read(&path, 1).is_err());
}

#[test]
fn failed_import_does_not_create_output() {
    let temp = Temp::new();
    let source = temp.path("source.upf");
    let prov = temp.path("source.json");
    let output = temp.path("output.qpp");
    let ctx = Ctx::new();
    let loaded = library::load(&ctx, library::COLLECTION, "H").unwrap();
    write_new(&source, &fixture()).unwrap();
    write_new(
        &prov,
        &serde_json::to_string(&loaded.document().payload.provenance).unwrap(),
    )
    .unwrap();
    assert!(
        run(&args(&[
            "import",
            &source,
            "--provenance",
            &prov,
            "--out",
            &output
        ]))
        .is_err()
    );
    assert!(!std::path::Path::new(&output).exists());
}

/// A fully relativistic source (j-labelled projector) imports and verifies
/// with an upstream catalog that reports no Delta ("na"), as the PseudoDojo
/// fully relativistic table does.
#[test]
fn imports_fully_relativistic_data_with_unreported_delta() {
    let temp = Temp::new();
    let ctx = Ctx::new();
    let source = fixture()
        .replace("relativistic='scalar'", "relativistic='full'")
        .replace("has_so='F'", "has_so='T'")
        .replace(
            "</UPF>",
            "<PP_SPIN_ORB><PP_RELBETA.1 index='1' lll='0' jjj='0.5'/></PP_SPIN_ORB></UPF>",
        );
    let loaded = library::load(&ctx, library::COLLECTION, "H").unwrap();
    let mut provenance = loaded.document().payload.provenance.clone();
    provenance.collection = "synthetic-fr-test".into();
    provenance.source_hash = source_hash(&ctx, &source).unwrap();
    let validation = provenance.validation.as_mut().unwrap();
    validation.delta_mev = "na".into();
    validation.delta1_mev = "na".into();
    validation.gbrv_percent = None;
    let input = temp.path("fr.upf");
    let prov = temp.path("fr.json");
    let out = temp.path("fr.qpp");
    write_new(&input, &source).unwrap();
    write_new(&prov, &serde_json::to_string(&provenance).unwrap()).unwrap();
    let hash = run(&args(&[
        "import",
        &input,
        "--provenance",
        &prov,
        "--out",
        &out,
    ]))
    .unwrap();
    assert!(run(&args(&["verify", &out])).unwrap().contains(&hash));
    let unlabelled = temp.path("unlabelled.upf");
    let text = source.replace("<PP_RELBETA.1 index='1' lll='0' jjj='0.5'/>", "");
    write_new(&unlabelled, &text).unwrap();
    provenance.source_hash = source_hash(&ctx, &text).unwrap();
    let prov = temp.path("unlabelled.json");
    write_new(&prov, &serde_json::to_string(&provenance).unwrap()).unwrap();
    let out = temp.path("unlabelled.qpp");
    assert!(
        run(&args(&[
            "import",
            &unlabelled,
            "--provenance",
            &prov,
            "--out",
            &out
        ]))
        .is_err()
    );
    assert!(!std::path::Path::new(&out).exists());
}

//! Empty patches must report a no-op verdict.

use kalws::check::report_noop_verdict;
use kalws::surge::manifest::{DeltaFile, LoadedPatch, Manifest};

#[test]
fn empty_patch_is_noop() {
    let patch = LoadedPatch {
        manifest: Manifest {
            format: "kws-patch-2".into(),
            base_model_sha256: "x".into(),
            delta_sha256: "y".into(),
            tensors: Vec::new(),
        },
        delta: DeltaFile {
            tensors: Vec::new(),
        },
    };
    assert!(patch.is_noop());
    let (verdict, reason) = report_noop_verdict();
    assert_eq!(verdict, "noop");
    assert!(reason.contains("no weight change"));
}

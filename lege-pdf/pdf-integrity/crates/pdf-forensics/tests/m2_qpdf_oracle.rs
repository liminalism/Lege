//! Differential oracle: each revision prefix's live-object set (`N G R`) must equal `qpdf --json`'s
//! (JSON v2, qpdf 11+; developed against 12.x). Needs `qpdf` on `PATH` and fails, not skips, without it;
//! no Rust qpdf dependency on purpose. All `#[ignore]`: from `lege-pdf/pdf-integrity` run
//! `cargo test -p pdf-forensics --test m2_qpdf_oracle -- --ignored`.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "a failed unwrap is a failed test"
)]

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::Command;

use exprim::test_support::builder;
use pdf_forensics::{AuditReport, LogicalRevisionFacts, audit_bytes, open_revision};

fn audit(bytes: &[u8]) -> AuditReport {
    let report = audit_bytes(bytes, None);
    report.validate().unwrap();
    report
}

fn require_qpdf() {
    match Command::new("qpdf").arg("--version").output() {
        Ok(output) if output.status.success() => {}
        Ok(output) => panic!(
            "`qpdf --version` failed (status {}): {}; the oracle needs a working qpdf CLI on PATH",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        ),
        Err(err) => panic!(
            "the `qpdf` CLI was not found on PATH ({err}); this oracle shells out to qpdf \
             (resolved through PATH only, no Rust dependency) and never skips: \
             install it with `apt install qpdf`"
        ),
    }
}

fn work_file(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "pdf-forensics-qpdf-oracle-{}-{name}",
        std::process::id()
    ))
}

fn our_inventory(bytes: &[u8], revision: &LogicalRevisionFacts) -> BTreeSet<String> {
    let snapshot = open_revision(bytes, revision, None)
        .unwrap_or_else(|err| panic!("revision {} did not replay: {err}", revision.index));
    snapshot
        .structure()
        .xref
        .live_entries()
        .map(|entry| entry.id.to_string())
        .collect()
}

fn qpdf_objects(case: &str, index: u32, prefix: &[u8]) -> BTreeSet<String> {
    let path = work_file(&format!("{case}-rev{index}.pdf"));
    std::fs::write(&path, prefix).unwrap();
    let output = Command::new("qpdf")
        .arg("--json")
        .arg("--json-key=qpdf")
        .arg(&path)
        .output()
        .unwrap_or_else(|err| {
            panic!(
                "case {case} revision {index}: could not run `qpdf` from PATH ({err}); \
                 install it with `apt install qpdf`"
            )
        });
    let _ = std::fs::remove_file(&path);
    let stdout = String::from_utf8_lossy(&output.stdout);
    // Parsed whatever the exit status: a qpdf warning (nonzero) with valid JSON still carries the inventory.
    let json: serde_json::Value = serde_json::from_str(&stdout).unwrap_or_else(|err| {
        panic!(
            "case {case} revision {index}: `qpdf --json` output did not parse ({err}); \
             status: {}, stderr: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        )
    });
    let objects = json
        .get("qpdf")
        .and_then(|qpdf| qpdf.get(1))
        .and_then(|dict| dict.as_object())
        .unwrap_or_else(|| {
            panic!("case {case} revision {index}: unexpected `qpdf --json` shape: {json}")
        });
    objects
        .keys()
        .filter_map(|key| key.strip_prefix("obj:").map(str::to_owned))
        .collect()
}

fn assert_oracle_agrees(case: &str, bytes: &[u8]) {
    require_qpdf();
    let report = audit(bytes);
    let history = report.document.revisions.value().unwrap_or_else(|| {
        panic!("case {case}: revision history unavailable; the oracle needs grouped revisions")
    });
    assert!(
        !history.revisions.is_empty(),
        "case {case}: no revisions to compare"
    );
    for revision in &history.revisions {
        let end = revision.end.unwrap_or_else(|| {
            panic!(
                "case {case}: revision {} has no established end; the oracle needs a prefix",
                revision.index
            )
        });
        let prefix = &bytes[..end as usize];
        let ours = our_inventory(bytes, revision);
        let theirs = qpdf_objects(case, revision.index, prefix);
        let only_ours: Vec<&String> = ours.difference(&theirs).collect();
        let only_qpdf: Vec<&String> = theirs.difference(&ours).collect();
        assert!(
            only_ours.is_empty() && only_qpdf.is_empty(),
            "case {case} revision {}: object inventory differs ({} ours, {} qpdf): \
             only in pdf-forensics: {only_ours:?}; only in qpdf: {only_qpdf:?}",
            revision.index,
            ours.len(),
            theirs.len()
        );
    }
}

#[test]
#[ignore = "requires the qpdf CLI on PATH (apt install qpdf)"]
fn classic_inventory_matches_qpdf() {
    assert_oracle_agrees("classic", &builder::multipage_classic(2));
}

#[test]
#[ignore = "requires the qpdf CLI on PATH (apt install qpdf)"]
fn xref_stream_inventory_matches_qpdf() {
    assert_oracle_agrees("xref-stream", &builder::xref_stream_fixture(1));
}

#[test]
#[ignore = "requires the qpdf CLI on PATH (apt install qpdf)"]
fn hybrid_inventory_matches_qpdf() {
    assert_oracle_agrees("hybrid", &builder::hybrid_fixture(1));
}

#[test]
#[ignore = "requires the qpdf CLI on PATH (apt install qpdf)"]
fn linearized_inventory_matches_qpdf() {
    assert_oracle_agrees("linearized", &builder::linearized());
}

#[test]
#[ignore = "requires the qpdf CLI on PATH (apt install qpdf)"]
fn incremental_redefined_content_matches_qpdf() {
    assert_oracle_agrees("inc-redefined", &builder::incremental_redefined_content());
}

#[test]
#[ignore = "requires the qpdf CLI on PATH (apt install qpdf)"]
fn incremental_added_objects_matches_qpdf() {
    assert_oracle_agrees("inc-added", &builder::incremental_added_objects());
}

#[test]
#[ignore = "requires the qpdf CLI on PATH (apt install qpdf)"]
fn incremental_xref_stream_matches_qpdf() {
    assert_oracle_agrees("inc-xref-stream", &builder::incremental_xref_stream());
}

#[test]
#[ignore = "requires the qpdf CLI on PATH (apt install qpdf)"]
fn incremental_hybrid_matches_qpdf() {
    assert_oracle_agrees("inc-hybrid", &builder::incremental_hybrid());
}

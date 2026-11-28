//! M2 historical replay: revision prefixes reopen as documents.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "a failed unwrap is a failed test"
)]

use std::sync::Arc;

use exprim::document::{DocumentLimits, DocumentSnapshot, PageIndex, ParseContext};
use exprim::object::PdfObject;
use exprim::source::{OwnedBytesSource, PdfSource, PrefixSource};
use exprim::test_support::builder;
use pdf_forensics::{AuditReport, ReplayError, RevisionHistoryFacts, audit_bytes, open_revision};

fn audit(bytes: &[u8]) -> AuditReport {
    let report = audit_bytes(bytes, None);
    report.validate().unwrap();
    report
}

fn history(report: &AuditReport) -> &RevisionHistoryFacts {
    report.document.revisions.value().unwrap()
}

fn page_content_bytes(snapshot: &DocumentSnapshot, index: u32) -> Vec<u8> {
    let mut ctx = ParseContext::new();
    let page = snapshot.page(PageIndex(index)).unwrap();
    let contents = page.contents.clone().unwrap();
    let PdfObject::Reference(id) = contents else {
        panic!("fixture pages carry a single indirect content stream");
    };
    let resolved = snapshot.objects().resolve(snapshot, id, &mut ctx).unwrap();
    let PdfObject::Stream(stream) = resolved.as_ref() else {
        panic!("page content resolves to a stream");
    };
    snapshot.decode_stream_data(stream, &mut ctx).unwrap()
}

#[test]
fn revision_zero_of_edited_fixture_replays_pre_edit_content() {
    let bytes = builder::incremental_redefined_content();
    let report = audit(&bytes);

    let history = history(&report);
    assert_eq!(history.revisions.len(), 2);

    let first = &history.revisions[0];
    let snapshot = open_revision(&bytes, first, None).unwrap();
    assert_eq!(snapshot.page_count(), 1);

    let full: Arc<dyn PdfSource> = Arc::new(OwnedBytesSource::new(bytes.clone()));
    let prefix: Arc<dyn PdfSource> = Arc::new(PrefixSource::new(full, first.end.unwrap()));
    let examined = exprim::doctor::examine(prefix, DocumentLimits::default());
    assert_eq!(examined.pages.len(), 1);
    assert!(
        matches!(
            examined.pages[0].compile,
            exprim::doctor::CompileStatus::Ok { .. }
        ),
        "revision-0 page compiles cleanly: {:?}",
        examined.pages[0].compile
    );

    let content = page_content_bytes(&snapshot, 0);
    let text = String::from_utf8_lossy(&content);
    assert!(text.contains("(Page 0)"), "pre-edit text: {text}");
    assert!(!text.contains("Updated"), "no post-edit text: {text}");
}

#[test]
fn latest_revision_replays_post_edit_content() {
    let bytes = builder::incremental_redefined_content();
    let report = audit(&bytes);

    let history = history(&report);
    assert_eq!(history.revisions.len(), 2);
    let latest = &history.revisions[1];
    let snapshot = open_revision(&bytes, latest, None).unwrap();

    assert_eq!(snapshot.page_count(), 1);
    let content = page_content_bytes(&snapshot, 0);
    let text = String::from_utf8_lossy(&content);
    assert!(text.contains("(Updated page 0)"), "post-edit text: {text}");
}

#[test]
fn replay_without_an_established_end_is_refused() {
    let bytes = builder::without_startxref(builder::multipage_classic(1));
    let report = audit(&bytes);

    let history = history(&report);
    assert_eq!(history.revisions.len(), 1);
    let revision = &history.revisions[0];
    assert_eq!(revision.end, None);
    assert_eq!(
        open_revision(&bytes, revision, None).unwrap_err(),
        ReplayError::NoEstablishedEnd { index: 0 }
    );
}

//! Acceptance test for `@audit.milestone.m1-factual-audit#encrypted-mode-labelled`: an encrypted
//! document is audited, not refused, and an unreadable audit must not resemble a clean one.
#![allow(clippy::unwrap_used, reason = "a failed unwrap is a failed test")]

use exprim::test_support::builder;
use pdf_forensics::{
    AnalysisMode, Availability, Disposition, OpenState, UnavailableReason, audit_bytes,
};

#[test]
fn permissions_only_encryption_audits_in_full() {
    let report = audit_bytes(&builder::encrypted_fixture(), None);
    report.validate().unwrap();

    assert_eq!(report.analysis_mode, AnalysisMode::Full);
    assert_eq!(report.document.parse.state, OpenState::Clean);

    let encryption = report
        .document
        .encryption
        .value()
        .unwrap()
        .as_ref()
        .unwrap();
    assert_eq!(encryption.version, 2);
    assert_eq!(encryption.revision, 3);
    assert!(
        encryption.user_password_empty,
        "the empty user password validates, which is why this audits in full"
    );
    assert!(report.document.pages.is_available());
}

#[test]
fn an_unopenable_encrypted_document_is_still_audited() {
    let report = audit_bytes(&builder::aes256_encrypted_fixture(), None);
    report.validate().unwrap();

    assert_eq!(report.analysis_mode, AnalysisMode::StructureOnly);
    assert!(matches!(
        report.document.parse.state,
        OpenState::Failed { .. }
    ));

    let encryption = report
        .document
        .encryption
        .value()
        .unwrap()
        .as_ref()
        .unwrap();
    assert_eq!(encryption.version, 5);
    assert_eq!(encryption.revision, 6);

    assert!(matches!(
        report.document.pages,
        Availability::Unavailable {
            reason: UnavailableReason::Encrypted,
            ..
        }
    ));
    assert!(matches!(
        report.document.features,
        Availability::Unavailable {
            reason: UnavailableReason::Encrypted,
            ..
        }
    ));
    assert!(matches!(
        report.document.annotations,
        Availability::Unavailable {
            reason: UnavailableReason::Encrypted,
            ..
        }
    ));
    assert!(matches!(
        report.document.fonts,
        Availability::Unavailable {
            reason: UnavailableReason::Encrypted,
            ..
        }
    ));
    assert!(matches!(
        report.document.images,
        Availability::Unavailable {
            reason: UnavailableReason::Encrypted,
            ..
        }
    ));

    assert_eq!(report.disposition, Disposition::Inconclusive);
}

#[test]
fn a_structure_only_run_emits_no_finding_it_could_not_support() {
    let report = audit_bytes(&builder::aes256_encrypted_fixture(), None);
    assert_eq!(report.analysis_mode, AnalysisMode::StructureOnly);

    for finding in &report.findings {
        assert!(
            report.analysis_mode.reaches(finding.requires_mode),
            "finding {} rests on evidence a structure-only run cannot reach",
            finding.code
        );
    }
    report.validate().unwrap();
}

#[test]
fn supplying_the_user_password_upgrades_the_same_file_to_full() {
    let password = "correct-horse-battery";
    let bytes = builder::encrypted_with_user_password(password);

    let without = audit_bytes(&bytes, None);
    without.validate().unwrap();
    assert_eq!(without.analysis_mode, AnalysisMode::StructureOnly);
    assert!(matches!(
        without.document.parse.state,
        OpenState::Failed { .. }
    ));
    let encryption = without
        .document
        .encryption
        .value()
        .unwrap()
        .as_ref()
        .unwrap();
    assert_eq!(encryption.version, 2);
    assert_eq!(encryption.revision, 3);
    assert!(
        !encryption.user_password_empty,
        "a non-empty user password is required, which is why this is structure-only"
    );
    assert!(matches!(
        without.document.pages,
        Availability::Unavailable {
            reason: UnavailableReason::Encrypted,
            ..
        }
    ));
    assert_eq!(without.disposition, Disposition::Inconclusive);

    let with = audit_bytes(&bytes, Some(password));
    with.validate().unwrap();
    assert_eq!(with.analysis_mode, AnalysisMode::Full);
    assert_eq!(with.document.parse.state, OpenState::Clean);
    assert!(with.document.pages.is_available());
    assert_eq!(with.document.pages.value().unwrap().len(), 1);
}

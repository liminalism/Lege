//! The findings engine: runs the detectors, decides the disposition, exports evidence PNGs.
//! Detectors run only in `AnalysisMode::Full`; a structure-only run leaves the bundle empty and the
//! verdict follows from the pending inventory.

use std::collections::BTreeSet;
use std::path::Path;

use crate::byterange::check_signature_byte_ranges;
use crate::digest::{SIGNATURE_DIGEST_MISMATCH, check_signature_digests};
use crate::docmdp::check_post_signature_policies;
use crate::document::{DocumentFacts, PendingSection};
use crate::evidence::{EvidenceError, EvidenceRender, highlight_changed_regions, write_png};
use crate::occlusion::{OcclusionOptions, OcclusionOutcome, detect_flattened_occlusion};
use crate::overlays::{OverlayOptions, OverlayOutcome, detect_annotation_overlays};
use crate::report::{AnalysisMode, Disposition, Finding};
use crate::revision_diff::{RevisionTextDiffOptions, RevisionTextDiffOutcome, diff_revision_text};

/// Every detector outcome behind one audit: findings plus the renders the PNG evidence is exported from.
#[derive(Debug, Clone, PartialEq)]
pub struct AuditEvidence {
    /// Signature `/ByteRange` violations, in signature order.
    pub byte_ranges: Vec<Finding>,
    /// CMS digest mismatches, in signature order.
    pub digests: Vec<Finding>,
    /// Post-signature DocMDP/FieldMDP policy findings, in signature order: at most one [`POST_SIGNATURE_REVISION`](crate::docmdp::POST_SIGNATURE_REVISION) plus one [`DOCMDP_POLICY_VIOLATION`](crate::docmdp::DOCMDP_POLICY_VIOLATION) per signature.
    pub docmdp: Vec<Finding>,
    /// Semantic text comparison of every consecutive revision pair.
    pub revision_text: RevisionTextDiffOutcome,
    /// Annotations painting over existing page text.
    pub overlays: OverlayOutcome,
    /// Page-content paint covering earlier text.
    pub occlusions: OcclusionOutcome,
}

impl AuditEvidence {
    fn empty() -> Self {
        Self {
            byte_ranges: Vec::new(),
            digests: Vec::new(),
            docmdp: Vec::new(),
            revision_text: RevisionTextDiffOutcome {
                changes: Vec::new(),
                skipped: Vec::new(),
            },
            overlays: OverlayOutcome {
                overlays: Vec::new(),
                skipped: Vec::new(),
            },
            occlusions: OcclusionOutcome {
                occlusions: Vec::new(),
                skipped: Vec::new(),
            },
        }
    }

    /// Every finding in the bundle, in canonical order: byte ranges, digests, and post-signature policy first, then revision text changes, annotation overlays, and flattened occlusions.
    #[must_use]
    pub fn findings(&self) -> Vec<Finding> {
        let mut findings = Vec::new();
        findings.extend(self.byte_ranges.iter().cloned());
        findings.extend(self.digests.iter().cloned());
        findings.extend(self.docmdp.iter().cloned());
        findings.extend(
            self.revision_text
                .changes
                .iter()
                .map(|change| change.finding.clone()),
        );
        findings.extend(
            self.overlays
                .overlays
                .iter()
                .map(|overlay| overlay.finding.clone()),
        );
        findings.extend(
            self.occlusions
                .occlusions
                .iter()
                .map(|occlusion| occlusion.finding.clone()),
        );
        findings
    }
}

/// Run every detector over a full audit and bundle their outcomes.
#[must_use]
pub fn collect_evidence(
    bytes: &[u8],
    password: Option<&str>,
    facts: &DocumentFacts,
    mode: AnalysisMode,
) -> AuditEvidence {
    if mode != AnalysisMode::Full {
        return AuditEvidence::empty();
    }
    let revision_text = match facts.revisions.value() {
        Some(history) => diff_revision_text(
            bytes,
            history,
            &facts.parse,
            password,
            &RevisionTextDiffOptions::default(),
        ),
        None => RevisionTextDiffOutcome {
            changes: Vec::new(),
            skipped: Vec::new(),
        },
    };
    let overlays =
        detect_annotation_overlays(bytes, &facts.parse, password, &OverlayOptions::default());
    let occlusions =
        detect_flattened_occlusion(bytes, &facts.parse, password, &OcclusionOptions::default());
    let byte_ranges = check_signature_byte_ranges(facts);
    let digests = check_signature_digests(facts);
    let docmdp = check_post_signature_policies(bytes, password, facts);
    AuditEvidence {
        byte_ranges,
        digests,
        docmdp,
        revision_text,
        overlays,
        occlusions,
    }
}

/// Digest mismatch: IntegrityFailure; any other finding: review; else pending sections: Inconclusive; only a complete empty audit: no indicator.
#[must_use]
pub fn decide_disposition(findings: &[Finding], pending: &[PendingSection]) -> Disposition {
    if findings.is_empty() {
        if pending.is_empty() {
            Disposition::NoReviewIndicatorFound
        } else {
            Disposition::Inconclusive
        }
    } else if findings
        .iter()
        .any(|finding| finding.code == SIGNATURE_DIGEST_MISMATCH)
    {
        Disposition::IntegrityFailure
    } else {
        Disposition::ReviewRecommended
    }
}

/// Export the bundle's renders as deterministic PNGs into `dir`.
pub fn write_evidence_pngs(
    evidence: &AuditEvidence,
    dir: &Path,
) -> Result<Vec<String>, EvidenceError> {
    std::fs::create_dir_all(dir).map_err(|err| EvidenceError::PngFailed {
        error: format!("cannot create evidence directory {}: {err}", dir.display()),
    })?;
    let mut written = Vec::new();
    for change in &evidence.revision_text.changes {
        let stem = format!(
            "rev{:02}-to-rev{:02}-page-{:03}",
            change.previous_revision, change.revision, change.page
        );
        write_named(
            dir,
            &format!("{stem}-before.png"),
            &change.before,
            &mut written,
        )?;
        write_named(
            dir,
            &format!("{stem}-after.png"),
            &change.after,
            &mut written,
        )?;
        if let Some(diff) = &change.diff {
            let overlay = highlight_changed_regions(&change.after, diff)?;
            write_named(dir, &format!("{stem}-diff.png"), &overlay, &mut written)?;
        }
    }
    let mut overlay_pages = BTreeSet::new();
    for overlay in &evidence.overlays.overlays {
        if overlay_pages.insert(overlay.page) {
            let stem = format!("page-{:03}-annot", overlay.page);
            write_named(dir, &format!("{stem}-off.png"), &overlay.off, &mut written)?;
            write_named(dir, &format!("{stem}-on.png"), &overlay.on, &mut written)?;
            let diff_image = highlight_changed_regions(&overlay.on, &overlay.diff)?;
            write_named(dir, &format!("{stem}-diff.png"), &diff_image, &mut written)?;
        }
    }
    let mut occlusion_pages = BTreeSet::new();
    for occlusion in &evidence.occlusions.occlusions {
        if occlusion_pages.insert(occlusion.page) {
            write_named(
                dir,
                &format!("page-{:03}-content.png", occlusion.page),
                &occlusion.render,
                &mut written,
            )?;
        }
    }
    written.sort();
    Ok(written)
}

fn write_named(
    dir: &Path,
    name: &str,
    render: &EvidenceRender,
    written: &mut Vec<String>,
) -> Result<(), EvidenceError> {
    write_png(&dir.join(name), render)?;
    written.push(name.to_owned());
    Ok(())
}
